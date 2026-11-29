//! GPU memory plans: the device bytes a configuration allocates, worked out from the
//! model config and the safetensors headers before any weight is loaded, and the longest
//! context that fits a budget.
//!
//! Every buffer that grows with the context (the global KV caches of the target and the
//! draft) or with the prefill chunk is counted from the shapes `siphon-cuda` allocates, and
//! so is every fixed buffer of about a megabyte or more. The rest, the module images, the
//! CUDA graphs, the small scratch buffers and the allocator's slack, is one measured
//! constant, [`RUNTIME_BYTES`]. The CUDA context itself is [`CONTEXT_BYTES`].
//!
//! The constants below mirror `siphon-cuda`'s; that crate asserts at compile time that they
//! agree.

use std::{fmt, path::Path};

use anyhow::{Context as _, ensure};
use safetensors::Dtype;

use crate::{
    Checkpoint, KvFormat, LmHeadFormat, Mxfp8ExpertFormat, Nvfp4ScaleFormat, OutputProjection,
    TextConfig, VisionFormat, WeightFormat,
};

/// Device memory the CUDA context takes, rounded up: 507 MiB on an RTX 5090 with driver
/// 620, measured as `nvidia-smi`'s free memory before `siphon-serve` started less the free
/// memory it read right after creating the context. That free memory already excludes it.
pub const CONTEXT_BYTES: usize = 512 << 20;

/// Device memory a loaded model takes beyond the buffers the plan counts: the module
/// images of every kernel, the CUDA graphs of the step, the verify widths and the draft
/// rounds, scratch buffers under a megabyte, and the stream-ordered allocator's rounding.
///
/// Measured on an RTX 5090 with driver 620. A thread sampled `cuMemGetInfo` every
/// millisecond while `siphon-serve` loaded, warmed up, prefilled a prompt of 3,820 tokens
/// (more than a chunk) and generated 256 tokens speculatively. The free memory right after
/// creating the context, less the lowest sample, less the counted buffers, came to 69 to
/// 87 MiB over FP8 and BF16 weights and caches, the bundled draft and DFlash 2, and
/// capacities from 65,536 to the largest that fit. This is the largest, rounded up.
pub const RUNTIME_BYTES: usize = 128 << 20;

/// What each stream past the first adds beyond its counted buffers: the CUDA graph of one
/// more batch size and the allocator's rounding of its caches' buffers. Measured on an RTX
/// PRO 6000 Blackwell Max-Q with `siphon-serve --context 16384`: the modules and graphs
/// took 0.03 GiB at 1 stream and 0.11 GiB at 32, and the peak after a request came 48 MiB
/// under the plan without this at 1 stream and 11 to 43 MiB over it at 32.
pub const STREAM_RUNTIME_BYTES: usize = 4 << 20;

/// Free memory a plan leaves unclaimed unless `--margin` says otherwise, for other
/// processes on the GPU and the allocator's growth past the plan. Filled to their largest
/// contexts, the peak came at most 4 MiB past the plan on an RTX 4090 and stayed 44 to
/// 65 MiB under it on an RTX 5090 (`docs/engine.md`).
pub const DEFAULT_MARGIN: usize = 256 << 20;

/// Default number of prompt tokens processed in one prefill chunk.
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
/// Maximum number of prompt tokens accepted in one prefill chunk.
pub const MAX_PREFILL_CHUNK: usize = 4096;

/// What a KV pool adds beyond its pages: the page tables of every slot's reservations and
/// copies between them. On an RTX PRO 6000 Blackwell, two sequences of 300,000 positions
/// that took turns in a pool of 524,288 peaked 17 MiB past a plan without it.
pub const POOL_RUNTIME_BYTES: usize = 64 << 20;

/// Rows of the largest verify pass.
pub const VERIFY_ROWS: usize = 8;

/// Validates the candidate widths for adaptive speculative verification.
///
/// # Errors
///
/// Returns an error unless the widths are strictly ascending, fit a verify pass,
/// and include a width of at least two.
pub fn validate_verify_widths(widths: &[usize]) -> anyhow::Result<()> {
    ensure!(
        widths.windows(2).all(|w| w[0] < w[1])
            && widths.iter().all(|w| (1..=VERIFY_ROWS).contains(w))
            && widths.last().is_some_and(|&w| w >= 2),
        "expected strictly ascending widths from 1 to {VERIFY_ROWS}, with at least one width of 2 or more"
    );
    Ok(())
}

/// Rows of the largest batched step: one per stream.
pub const BATCH_ROWS: usize = 64;
/// Most total rows (`seqs * width`) one batched verify takes (`64 * 8 = 512`).
pub const BATCH_VERIFY_MAX_ROWS: usize = 512;
/// Most concurrent sequences one batched DFlash 2 speculation call handles.
pub const MAX_BATCH_SPEC_SEQS: usize = 64;
/// Adaptive batched verify widths chosen by `Speculator::choose_batch_width`.
pub const BATCH_SPEC_WIDTHS: [usize; 4] = [2, 4, 6, 8];
/// Tight padded sequence-count buckets for batched verify and batched DFlash 2 CUDA graphs.
/// Uses step 1 for `1..=8` (0% padding), step 2 for `10..=32` (at most 1 dummy slot,
/// <= 5.9% overhead for `seqs >= 17`), and step 8 for `40..=64`, bounding warmup graphs
/// while covering full `B = 1..=64` concurrency without live `cuGraphInstantiateWithFlags` stalls.
pub const BATCH_SEQ_BUCKETS: [usize; 24] = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40, 48, 56, 64,
];

/// Smallest sequence-count bucket `>= seqs`, clamped to `max_seqs` (`max_seqs >= seqs`).
/// When `seqs > 32` (e.g. a non-DFlash direct `verify_batch` with narrow width), rounds
/// up to a multiple of 8 clamped to `max_seqs`.
#[must_use]
pub fn batch_seq_bucket(seqs: usize, max_seqs: usize) -> usize {
    let cap = max_seqs.max(seqs);
    for &b in &BATCH_SEQ_BUCKETS {
        if b >= seqs {
            return b.min(cap);
        }
    }
    seqs.next_multiple_of(8).min(cap)
}

/// All padded sequence-count buckets reachable for `1..=max_seqs` (capped at
/// [`MAX_BATCH_SPEC_SEQS`]), ascending and deduplicated.
#[must_use]
pub fn batch_seq_buckets(max_seqs: usize) -> Vec<usize> {
    let cap = max_seqs.min(MAX_BATCH_SPEC_SEQS);
    if cap == 0 {
        return Vec::new();
    }
    let mut out: Vec<usize> = BATCH_SEQ_BUCKETS
        .iter()
        .copied()
        .filter(|&b| b <= cap)
        .collect();
    if out.last().copied() != Some(cap) {
        out.push(cap);
    }
    out
}

/// All `(bucket_seqs, width)` batched verify + draft CUDA graph shapes reachable for
/// `1..=max_seqs` sequences under [`BATCH_SPEC_WIDTHS`].
#[must_use]
pub fn batch_spec_graph_shapes(max_seqs: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for seqs in batch_seq_buckets(max_seqs) {
        let max_w = (BATCH_VERIFY_MAX_ROWS / seqs).min(VERIFY_ROWS);
        for w in BATCH_SPEC_WIDTHS {
            if w <= max_w {
                out.push((seqs, w));
            }
        }
    }
    out
}

/// Fixed shortlist head row capacity for `ranked` base+special tokens and `vocab` total
/// tokens. Keeping the base-logit GEMM row count fixed at this capacity avoids CUDA graph
/// invalidation as `note_tokens` appends context tokens.
#[must_use]
pub fn shortlist_capacity(ranked: usize, vocab: usize) -> usize {
    (ranked + SHORTLIST_CONTEXT_ROWS).min(vocab)
}

/// Contiguous virtual-address layout for packing all sliding rings of one slot (or one
/// prefix-cache `LocalState`) into a single VMM reservation, so mapping, zeroing, and
/// unmapping all `ring_count` rings requires one `cuMemSetAccess` / `cuMemUnmap` call
/// instead of `ring_count` separate driver calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingSlabLayout {
    /// Number of sliding rings packed into the slab.
    pub ring_count: usize,
    /// Bytes of one ring's key buffer (and equally its value buffer).
    pub buffer_bytes: usize,
    /// Stride in bytes between consecutive rings (`2 * buffer_bytes`, keys then values).
    pub ring_stride: usize,
    /// Total virtual reservation size in bytes, rounded up to whole `page_bytes`.
    pub total_bytes: usize,
    /// Physical pages of `page_bytes` backing the entire slab.
    pub pages: usize,
}

impl RingSlabLayout {
    /// Computes the contiguous slab layout for `ring_count` identical sliding rings, each
    /// with `buffer_bytes` for keys and `buffer_bytes` for values, backed by VMM pages of
    /// `page_bytes`.
    #[must_use]
    pub fn new(ring_count: usize, buffer_bytes: usize, page_bytes: usize) -> Self {
        let ring_stride = 2 * buffer_bytes;
        let raw_bytes = ring_count * ring_stride;
        let total_bytes = if raw_bytes == 0 {
            0
        } else {
            raw_bytes.next_multiple_of(page_bytes.max(1))
        };
        let pages = if raw_bytes == 0 {
            0
        } else {
            total_bytes / page_bytes.max(1)
        };
        Self {
            ring_count,
            buffer_bytes,
            ring_stride,
            total_bytes,
            pages,
        }
    }

    /// Byte offsets `(keys_offset, values_offset)` of sliding ring `index` inside the slab.
    #[must_use]
    pub fn ring_offsets(&self, index: usize) -> (usize, usize) {
        let keys = index * self.ring_stride;
        (keys, keys + self.buffer_bytes)
    }
}

/// Target position to pre-map a pooled slot up to so decoding avoids mid-round
/// `cuMemSetAccess` boundary stalls: advances past `position` by `grow_chunks` multiples
/// of `chunk`, capped at `final_position` (rounded up to `chunk`).
#[must_use]
pub fn decode_premap_target(
    position: usize,
    final_position: usize,
    chunk: usize,
    grow_chunks: usize,
) -> usize {
    let chunk = chunk.max(1);
    let desired = position.saturating_add(chunk.saturating_mul(grow_chunks.max(1)));
    desired
        .min(final_position.max(position))
        .next_multiple_of(chunk)
}
/// Draft tokens per round; a draft's capacity is the target's plus this and the anchor.
pub const DRAFT_STEPS: usize = 7;
/// Slots of the bundled draft's sliding rings: a window of 1024 and a block of 8.
pub const DRAFT_RING_SLOTS: usize = 1024 + 8;
/// Slots of DFlash 2's rings: a window of 2048 and a block of 8.
pub const DFLASH2_RING_SLOTS: usize = 2048 + 8;
/// Prompt rows whose taps the speculator keeps for a restart, twice: DFlash 2's ring.
pub const TAIL_ROWS: usize = DFLASH2_RING_SLOTS;
/// Plain steps whose taps the speculator keeps at most.
pub const PLAIN_RUN_ROWS: usize = 32;
/// Number of ranked tokens the default shortlist retains.
pub const SHORTLIST_ROWS: usize = 32768;
/// Number of additional context tokens the default shortlist can retain.
pub const SHORTLIST_CONTEXT_ROWS: usize = 16384;
/// First special token ID in the checkpoint; the shortlist retains all later IDs.
pub const FIRST_SPECIAL: usize = 199_990;
/// Number of decoder layers in the bundled draft.
pub const DRAFT_LAYERS: usize = 3;
/// Number of target-layer activations consumed by each draft token in the bundled draft.
pub const DRAFT_TAPS: usize = 4;
/// Query projection width of the bundled draft and 2DSD DFlash.
pub const DRAFT_Q_WIDTH: usize = 24 * 128;
/// MLP intermediate width of the bundled draft and 2DSD DFlash.
pub const DRAFT_MLP_WIDTH: usize = 9216;
/// Query projection width of DFlash 2.
pub const DFLASH2_Q_WIDTH: usize = 32 * 128;
/// MLP intermediate width of DFlash 2.
pub const DFLASH2_MLP_WIDTH: usize = 6912;
/// Rank of the Markov heads, the width of their fold rows.
pub const MARKOV_RANK: usize = 256;
/// Target positions one draft commit projects at once.
pub const COMMIT_ROWS: usize = 512;
/// Rows the LM head of a prefill or verify runs at once.
pub const HEAD_ROWS: usize = 32;
/// Smallest batched/invariant row count that allocates MXFP8 dense GEMM scratch.
pub const BATCH_FP8_DENSE_MIN_ROWS: usize = 16;
/// The FP8 copies of the target pad their rows to a multiple of this.
pub const FP8_ROW_PAD: usize = 32;
/// Floats of one prefill attention partial slot: 128 rows of 128 values, a maximum and a sum.
pub const PREFILL_SLOT: usize = 128 * (128 + 2);
/// Partial rows of the multi-row attention: 8 rows of 24 heads, 33 partials each.
pub const ROWS_ATTENTION_ROWS: usize = 8 * 24 * 33;
/// Slices of the prefill router's inner dimension.
pub const ROUTER_SPLITS: usize = 9;
/// Message candidates the fused depth attention weighs per slot.
pub const FUSED_MAX_CANDIDATES: usize = 6;
/// Capacities are multiples of this.
pub const CAPACITY_STEP: usize = 1024;
/// Positions of the global caches that a pooled KV cache maps at a time: the default prefill
/// chunk, at whose multiples the prefix cache saves.
pub const POOL_CHUNK: usize = 2048;
/// Bytes of a page of the KV pool: the allocation granularity of the RTX 5090 and the RTX
/// PRO 6000 Blackwell. `siphon-serve` checks it against the device's.
pub const KV_PAGE_BYTES: usize = 2 << 20;

/// Approximations of the draft that allocate copies (`siphon_cuda::draft::DraftOptions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "one flag per approximation")]
pub struct DraftApprox {
    /// Count FP8 copies of the draft block and context projections.
    pub fp8_backbone: bool,
    /// Count NVFP4 copies of the draft block and context projections.
    pub nvfp4_backbone: bool,
    /// Count an FP8 copy of the draft LM head or its shortlist rows.
    pub fp8_head: bool,
    /// Count an NVFP4 copy of the draft LM head or its shortlist rows.
    pub nvfp4_head: bool,
    /// Count an FP8 copy of the Markov fold projection when the draft has one.
    pub fp8_fold: bool,
    /// Count the draft key and value caches in E4M3.
    pub fp8_kv: bool,
    /// Limit the draft LM head and Markov fold to the shortlist's rows.
    pub shortlist: bool,
}

/// Which draft runs beside the target.
#[derive(Clone, Copy, Debug)]
pub enum DraftChoice<'a> {
    /// No draft and no verify passes: plain decode.
    None,
    /// The DSpark draft in the checkpoint's `mtp.safetensors`.
    Bundled(DraftApprox),
    /// The drafter exported to this directory: DFlash 2 or a 2DSD DFlash draft.
    Dflash(&'a Path, DraftApprox),
}

/// The vision tower of `--vision`, and the largest image a request may send.
#[derive(Clone, Copy, Debug)]
pub struct VisionInputs {
    /// Element format used by the vision encoder's weights.
    pub format: VisionFormat,
    /// Image tokens of the largest image ([`max_image_tokens`]).
    pub max_image_tokens: usize,
    /// Native patches per image token: the adapter's merge squared, 4.
    pub patches_per_token: usize,
}

/// Image tokens of the largest image the server takes when it shrinks images to at most
/// `max_pixels` pixels: a square of `max_pixels` covers `ceil(sqrt(max_pixels) / side)`
/// tokens a side, `side` being the pixels of one token (40), and one more row and column
/// leave room for the padding of images that are not square. 1,369 for 1920 x 1080.
///
/// # Panics
///
/// Panics if `side` is zero.
#[must_use]
pub fn max_image_tokens(side: usize, max_pixels: usize) -> usize {
    let tokens = max_pixels.isqrt().div_ceil(side) + 1;
    tokens * tokens
}

/// What a plan depends on.
#[derive(Clone, Copy, Debug)]
pub struct PlanInputs<'a> {
    /// Target decoder configuration used to derive layer visits and tensor shapes.
    pub config: &'a TextConfig,
    /// The target checkpoint, of which only the headers are read.
    pub checkpoint: &'a Checkpoint,
    /// Storage format used by default for the target's large projections.
    pub weights: WeightFormat,
    /// The output projection's format under [`WeightFormat::Fp8`].
    pub output: OutputProjection,
    /// Optional override for the LM head's format (`None` follows [`Self::weights`]).
    pub lm_head: Option<LmHeadFormat>,
    /// Whether opt-in `--prefill-dense fp8` is enabled. Under [`WeightFormat::Fp8`], every
    /// code path then reads the FP8 attention input projections and message-gate `down`
    /// projections (plus `W_o` when its quantized copy covers prefill too), so the BF16
    /// copies of those matrices are freed during load.
    pub prefill_dense_fp8: bool,
    /// Whether the target GPU supports block-scaled MMA (`sm_120a` Blackwell = `true`,
    /// `sm_89` Ada = `false`). Controls whether MXFP8 `W_o` runs in prefill.
    pub block_scaled_mma: bool,
    /// Storage format of NVFP4 expert block scales (`8bit` E4M3 or `4bit` per-row offsets).
    pub nvfp4_scales: Nvfp4ScaleFormat,
    /// Storage format of MXFP8 expert layers (`mxfp8`, `mxfp6`, or load-time `nvfp4`).
    pub mxfp8_experts: Mxfp8ExpertFormat,
    /// Number of decoder layers whose routed MoE expert weights and block scales are
    /// offloaded to device-mapped host RAM (`0` = all experts on GPU). Non-looped layers
    /// are offloaded first (`core_end..num_hidden_layers` descending, then `0..core_start`),
    /// followed by looped core layers only when exceeding the non-looped layer count.
    pub offload_experts: usize,
    /// Layout and element format of the target's key and value caches.
    pub kv: KvFormat,
    /// Draft model and quantization settings for speculative decoding.
    pub draft: DraftChoice<'a>,
    /// Rows of the largest prefill chunk, or 0 if nothing prefills.
    pub prefill_chunk: usize,
    /// Sequence slots, each with its own caches of the capacity, 1 to [`BATCH_ROWS`].
    /// More than one adds the batched step's buffers, sized for one row per slot.
    pub streams: usize,
    /// Whether the global caches of every slot and of the draft share one pool of pages,
    /// as `siphon-serve` runs them: the capacity is then the positions the pool holds over
    /// every sequence, and one sequence may take all of them.
    pub pooled: bool,
    /// Entries of the speculator's prefix cache, 0 for none: each copies one slot's
    /// sliding rings and conv states and the draft's rings.
    pub prefix_entries: usize,
    /// Streaming multiprocessors of the device. The prefill attention keeps two slots of
    /// split partials per SM.
    pub sms: usize,
    /// The vision tower, with `--vision`.
    pub vision: Option<VisionInputs>,
}

/// Device bytes of one configuration at one capacity, by what holds them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Positions of the global KV caches: of each slot, or with a pool, of the pool.
    pub capacity: usize,
    /// Whether the global caches share one pool of pages ([`PlanInputs::pooled`]).
    pub pooled: bool,
    /// Sequence slots, each with caches of `capacity` positions.
    pub streams: usize,
    /// The target's checkpoint tensors.
    pub weights: usize,
    /// The FP8 copies decode reads ([`WeightFormat::Fp8`]).
    pub fp8_copies: usize,
    /// The target's global KV caches, of every slot, or the pool of pages that the target's
    /// and the draft's global caches share.
    pub kv: usize,
    /// The sliding rings and the conv states of every slot, and the decode step's buffers.
    pub rings: usize,
    /// The batched step's buffers, with more than one slot.
    pub batch: usize,
    /// The prefill chunk's buffers.
    pub prefill: usize,
    /// The verify pass's buffers and the speculator's.
    pub verify: usize,
    /// The draft's weights, its copies, its rings and its buffers.
    pub draft: usize,
    /// The draft's global KV caches.
    pub draft_kv: usize,
    /// The prefix cache's copies of the rings and conv states.
    pub prefix: usize,
    /// The vision tower ([`vision_bytes`]) for the largest image, and the rows of the other
    /// images one prefill chunk overlaps.
    pub vision: usize,
    /// [`RUNTIME_BYTES`], and [`STREAM_RUNTIME_BYTES`] per stream past the first.
    pub runtime: usize,
}

impl Plan {
    /// Bytes allocated after the CUDA context: what must fit the free memory read right
    /// after creating it.
    #[must_use]
    pub fn total(&self) -> usize {
        self.weights
            + self.fp8_copies
            + self.kv
            + self.rings
            + self.batch
            + self.prefill
            + self.verify
            + self.draft
            + self.draft_kv
            + self.prefix
            + self.vision
            + self.runtime
    }
}

/// The bytes a plan may take: `free`, the free memory read right after creating the CUDA
/// context, less `margin` (siphon-serve's `--margin`, [`DEFAULT_MARGIN`] by default), and
/// with a `limit` on the process's memory at most the limit less [`CONTEXT_BYTES`].
#[must_use]
pub fn budget(free: usize, limit: Option<usize>, margin: usize) -> usize {
    let free = free.saturating_sub(margin);
    limit.map_or(free, |l| free.min(l.saturating_sub(CONTEXT_BYTES)))
}

/// Bytes as GiB with two decimals.
#[must_use]
pub fn gib(bytes: usize) -> String {
    format!("{:.2}", bytes as f64 / f64::from(1u32 << 30))
}

/// Parses a non-negative GiB value into whole bytes, discarding fractional bytes.
///
/// # Errors
///
/// Returns an error if the value is invalid, negative, or too large to represent.
pub fn parse_gib(value: &str) -> anyhow::Result<usize> {
    let gib: f64 = value.parse().context("expected a number in GiB")?;
    let bytes = gib * f64::from(1u32 << 30);
    ensure!(
        bytes >= 0.0 && bytes < usize::MAX as f64,
        "GiB value is out of range"
    );
    #[expect(clippy::cast_sign_loss, reason = "bytes is non-negative")]
    Ok(bytes as usize)
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts = [
            ("weights", self.weights),
            ("FP8 copies", self.fp8_copies),
            (if self.pooled { "KV pool" } else { "KV" }, self.kv),
            ("rings", self.rings),
            ("batch", self.batch),
            ("prefill", self.prefill),
            ("verify", self.verify),
            ("draft", self.draft),
            ("draft KV", self.draft_kv),
            ("prefix", self.prefix),
            ("vision", self.vision),
            ("runtime", self.runtime),
        ];
        let listed: Vec<String> = parts
            .iter()
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(name, bytes)| format!("{name} {}", gib(*bytes)))
            .collect();
        let streams = match (self.pooled, self.streams) {
            (true, n) => format!(" shared by up to {n} streams"),
            (false, 1) => String::new(),
            (false, n) => format!(" x {n} streams"),
        };
        write!(
            f,
            "{} GiB for {} positions{streams} ({})",
            gib(self.total()),
            self.capacity,
            listed.join(", ")
        )
    }
}

/// The plan of a configuration at any capacity.
#[derive(Clone, Debug)]
pub struct Planner {
    /// The plan at capacity 0.
    fixed: Plan,
    /// Bytes of one position in the target's and the draft's global caches.
    kv_per_position: usize,
    draft_kv_per_position: usize,
    max_positions: usize,
    /// The pool's shape, with [`PlanInputs::pooled`].
    pool: Option<PoolShape>,
}

/// What a pool holds for one sequence ([`Planner::plan`]).
#[derive(Clone, Debug)]
struct PoolShape {
    /// Bytes of one position in each key and value buffer of a slot's global caches, which
    /// differ in a mixed layout, and in each of the draft's.
    target_rows: Vec<usize>,
    draft_rows: Vec<usize>,
    /// Bytes of one sequence's rings and of a prefix cache entry's copies of them.
    rings: usize,
}

impl PoolShape {
    /// Bytes of the pages that buffers of `rows` bytes per position take for `positions`,
    /// in whole chunks of [`POOL_CHUNK`], each buffer rounded up to whole pages.
    fn pages_bytes(rows: &[usize], positions: usize) -> usize {
        let positions = positions.next_multiple_of(POOL_CHUNK);
        rows.iter()
            .map(|r| (positions * r).next_multiple_of(KV_PAGE_BYTES))
            .sum()
    }
}

/// The draft's shapes that its memory depends on.
struct DraftShape {
    /// Tensor bytes of its weights.
    weights: usize,
    taps: usize,
    layers: usize,
    global_layers: usize,
    ring_slots: usize,
    q_width: usize,
    mlp_width: usize,
    /// Whether it has a Markov head, whose fold rows a shortlist or `fp8_fold` copies.
    markov: bool,
    kind: DraftKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftKind {
    Bundled,
    Dflash,
    Dflash2,
}

impl Planner {
    /// Reads the shapes `inputs` names: the target's from its config and headers, the
    /// draft's from its headers and, for a DFlash drafter, its `config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the stream count is outside `1..=`[`BATCH_ROWS`] or the
    /// selected draft's configuration or tensor metadata cannot be read or interpreted.
    #[expect(clippy::too_many_lines, reason = "one term per buffer")]
    pub fn new(inputs: &PlanInputs<'_>) -> anyhow::Result<Self> {
        let c = inputs.config;
        let hidden = c.hidden_size;
        let kv_dims = c.num_key_value_heads * c.head_dim;
        let visits = c.visit_layers(c.loop_config.num_passes);
        let global_visits = visits.iter().filter(|&&l| !c.is_sliding(l)).count();
        let sliding_visits = visits.len() - global_visits;

        let draft = match inputs.draft {
            DraftChoice::None => None,
            DraftChoice::Bundled(approx) => Some((bundled_shape(inputs.checkpoint)?, approx)),
            DraftChoice::Dflash(dir, approx) => Some((dflash_shape(dir, hidden)?, approx)),
        };
        let taps = draft.as_ref().map_or(0, |(d, _)| d.taps);

        let streams = inputs.streams;
        ensure!(
            (1..=BATCH_ROWS).contains(&streams),
            "{streams} streams; 1 to {BATCH_ROWS} fit a batched step"
        );
        // One slot's sliding rings and conv states. With a pool, a slot's rings and an
        // entry's copies of them come from the pool while in use, and only the conv states
        // stay fixed.
        let ring_row_bytes = inputs.kv.sliding_format().row_bytes(kv_dims);
        let ring_bytes = sliding_visits * c.sliding_window_size * 2 * ring_row_bytes;
        let conv_bytes = visits.len() * (c.sconv_kernel_size - 1) * (2 * kv_dims + 2 * hidden) * 4;
        let slot_rings = ring_bytes + conv_bytes;
        let fixed_rings = if inputs.pooled {
            conv_bytes
        } else {
            slot_rings
        };
        let rings = streams * fixed_rings + c.vocab_size * 2 + c.unpadded_vocab_size * 4;
        let prefill = if inputs.prefill_chunk == 0 {
            0
        } else {
            rows_scratch(
                c,
                inputs.prefill_chunk,
                inputs.sms,
                inputs.prefill_dense_fp8,
            ) + inputs.prefill_chunk * taps * hidden * 2
                + offload_prefill_stage_bytes(
                    inputs.checkpoint,
                    c,
                    inputs.nvfp4_scales,
                    inputs.mxfp8_experts,
                    inputs.offload_experts,
                )
        };
        let lm_head = inputs.lm_head.unwrap_or(match inputs.weights {
            WeightFormat::Bf16 => LmHeadFormat::Bf16,
            WeightFormat::Fp8 => LmHeadFormat::Fp8,
        });
        let (verify, draft_bytes, draft_kv_per_position) = match &draft {
            None => (0, 0, 0),
            Some((d, approx)) => {
                let verify = invariant_rows_scratch(c, VERIFY_ROWS, inputs.sms)
                    + VERIFY_ROWS * taps * hidden * 2
                    + visits.len() * VERIFY_ROWS * (2 * kv_dims + 2 * hidden) * 2
                    // The speculator's run of plain steps (prompt tail stays in host RAM).
                    + PLAIN_RUN_ROWS * taps * hidden * 2;
                // A device copy of the BF16 LM head for the exact base logits, which the
                // target keeps in host memory whenever the LM head is quantized.
                let head_copy = if lm_head != LmHeadFormat::Bf16
                    && !approx.fp8_head
                    && !approx.nvfp4_head
                    && !approx.shortlist
                {
                    c.vocab_size * hidden * 2
                } else {
                    0
                };
                let kv_bytes = if approx.fp8_kv { 1 } else { 2 };
                (
                    verify,
                    draft_fixed_bytes(c, d, *approx) + head_copy,
                    d.global_layers * 2 * kv_dims * kv_bytes,
                )
            }
        };
        let slot_kv_per_position = c.global_cache_bytes(c.loop_config.num_passes, inputs.kv);
        let kv_per_position = if inputs.pooled {
            slot_kv_per_position
        } else {
            streams * slot_kv_per_position
        };
        let pool = inputs.pooled.then(|| PoolShape {
            // Each global cache's keys and values in its own format: a mixed layout has
            // FP8 and NVFP4 caches.
            target_rows: c
                .cache_formats(c.loop_config.num_passes, inputs.kv)
                .into_iter()
                .flatten()
                .flat_map(|f| [f.row_bytes(kv_dims); 2])
                .collect(),
            draft_rows: match &draft {
                Some((d, approx)) => {
                    vec![kv_dims * if approx.fp8_kv { 1 } else { 2 }; 2 * d.global_layers]
                }
                None => Vec::new(),
            },
            // Every active stream's sliding-ring slab. Prefix-cache entries store their
            // local sliding rings and conv states in page-locked host RAM (`LocalState`),
            // taking 0 pages from the GPU KV pool.
            rings: streams
                * RingSlabLayout::new(
                    sliding_visits,
                    c.sliding_window_size * ring_row_bytes,
                    KV_PAGE_BYTES,
                )
                .total_bytes,
        });
        // The batched step's chunk buffers for one row per stream, its state tables,
        // positions and tokens, and its rows' taps for the draft. With a DFlash 2 drafter,
        // also count batched verify scratch/backups and per-slot DFlash 2 rings + scratch.
        let batch_spec = if streams > 1
            && let Some((d, approx)) = &draft
            && d.kind == DraftKind::Dflash2
        {
            let spec_seqs = streams.min(32);
            let spec_rows = (spec_seqs * VERIFY_ROWS).min(256);
            let draft_kv_bytes = if approx.fp8_kv { 1 } else { 2 };
            let extra_draft_rings =
                (streams - 1) * d.layers * d.ring_slots * 2 * kv_dims * draft_kv_bytes;
            let verify_bufs = invariant_rows_scratch(c, spec_rows, inputs.sms)
                + spec_rows * taps * hidden * 2
                + visits.len() * spec_seqs * VERIFY_ROWS * (2 * kv_dims + 2 * hidden) * 2
                + sliding_visits * spec_seqs * VERIFY_ROWS * 2 * ring_row_bytes;
            // Batched DFlash 2 activations, adaptive split-KV partials, shortlist/vocab logits,
            // topk scratch, and optional MXFP8 dense GEMM scratch (`BatchDflash2::new`).
            let draft_scratch = batch_dflash2_scratch(c, d, *approx, spec_seqs, inputs.sms);
            extra_draft_rings + verify_bufs + draft_scratch
        } else {
            0
        };
        let batch = if streams > 1 {
            invariant_rows_scratch(c, streams, inputs.sms)
                + visits.len() * streams * 6 * 8
                + streams * 8
                + streams * taps * hidden * 2
                + batch_spec
        } else {
            0
        };
        // Prefix cache entries store local sliding rings, conv states, and draft rings in
        // page-locked host memory (`LocalState` / `DraftRings`), taking 0 device bytes.
        let _ = inputs.prefix_entries;
        let prefix = 0;
        // Prefill holds the rows of the images that overlap its chunk: the chunk's rows, and
        // at most one image on each side that runs past it. `vision_bytes` counts one
        // image's rows, its output.
        let vision = inputs.vision.map_or(0, |v| {
            let tokens = v.max_image_tokens;
            vision_bytes(v.format, tokens * v.patches_per_token)
                + (inputs.prefill_chunk + tokens) * hidden * 2
        });
        let release_bf16 = inputs.weights == WeightFormat::Fp8 && inputs.prefill_dense_fp8;
        let release_bf16_o = release_bf16
            && matches!(
                inputs.output,
                OutputProjection::Fp8 | OutputProjection::Mxfp8
            );
        let fixed = Plan {
            capacity: 0,
            pooled: inputs.pooled,
            streams,
            weights: target_weight_bytes(
                inputs.checkpoint,
                c,
                lm_head,
                release_bf16,
                release_bf16_o,
                inputs.nvfp4_scales,
                inputs.mxfp8_experts,
                inputs.offload_experts,
            ),
            fp8_copies: quantized_copy_bytes(
                c,
                inputs.weights,
                inputs.output,
                lm_head,
                inputs.prefill_dense_fp8,
                inputs.block_scaled_mma,
            ),
            kv: 0,
            rings,
            batch,
            prefill,
            verify,
            draft: draft_bytes,
            draft_kv: if inputs.pooled {
                0
            } else {
                (DRAFT_STEPS + 1) * draft_kv_per_position
            },
            prefix,
            vision,
            runtime: RUNTIME_BYTES
                + (streams - 1) * STREAM_RUNTIME_BYTES
                + if inputs.pooled { POOL_RUNTIME_BYTES } else { 0 },
        };
        Ok(Self {
            fixed,
            kv_per_position,
            draft_kv_per_position,
            max_positions: c.model_max_length,
            pool,
        })
    }

    /// The plan at `capacity` positions.
    #[must_use]
    pub fn plan(&self, capacity: usize) -> Plan {
        if let Some(pool) = &self.pool {
            return Plan {
                capacity,
                kv: self.pool_bytes(capacity, pool) + pool.rings,
                ..self.fixed
            };
        }
        Plan {
            capacity,
            kv: capacity * self.kv_per_position,
            draft_kv: self.fixed.draft_kv + capacity * self.draft_kv_per_position,
            ..self.fixed
        }
    }

    /// The global caches' part of the pool: `capacity` positions of target caches, in
    /// whole chunks, and the draft's caches for one sequence (at most
    /// [`Self::max_positions`]). Sequences map whole chunks, so several together hold up to
    /// a chunk each less than `capacity`.
    fn pool_bytes(&self, capacity: usize, pool: &PoolShape) -> usize {
        let draft_capacity = capacity.min(self.max_positions);
        PoolShape::pages_bytes(&pool.target_rows, capacity)
            + PoolShape::pages_bytes(&pool.draft_rows, draft_capacity + DRAFT_STEPS + 1)
    }

    /// Pages of [`KV_PAGE_BYTES`] in the plan's pool, 0 without one.
    #[must_use]
    pub fn pool_pages(&self, capacity: usize) -> usize {
        if self.pool.is_some() {
            self.plan(capacity).kv / KV_PAGE_BYTES
        } else {
            0
        }
    }

    /// Bytes each position adds: the target's and the draft's global KV caches.
    #[must_use]
    pub fn bytes_per_position(&self) -> usize {
        match &self.pool {
            Some(pool) => pool.target_rows.iter().chain(&pool.draft_rows).sum(),
            None => self.kv_per_position + self.draft_kv_per_position,
        }
    }

    /// The model's longest single sequence (`model_max_length`).
    #[must_use]
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// The largest total capacity this configuration can use: for a pooled multi-stream
    /// cache, up to `streams * max_positions` (each individual sequence stays capped at
    /// [`Self::max_positions`]); otherwise [`Self::max_positions`].
    #[must_use]
    pub fn max_pool_positions(&self) -> usize {
        if self.pool.is_some() {
            self.max_positions.saturating_mul(self.fixed.streams.max(1))
        } else {
            self.max_positions
        }
    }

    /// The largest capacity whose plan fits `budget` bytes: a multiple of
    /// [`CAPACITY_STEP`], at most [`Self::max_pool_positions`], or `None` if not even one
    /// step fits.
    #[must_use]
    pub fn max_capacity(&self, budget: usize) -> Option<usize> {
        let max_steps = self.max_pool_positions() / CAPACITY_STEP;
        if max_steps == 0 || self.plan(CAPACITY_STEP).total() > budget {
            return None;
        }
        let (mut lo, mut hi) = (1usize, max_steps);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.plan(mid * CAPACITY_STEP).total() <= budget {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Some(lo * CAPACITY_STEP)
    }
}

/// Tensors the target keeps in mapped host memory: the embedding table, and when the LM
/// head is quantized (`Fp8` or `Nvfp4`), the BF16 LM head.
fn host_tensor(name: &str, lm_head: LmHeadFormat) -> bool {
    name == "model.llm.embed.weight"
        || (lm_head != LmHeadFormat::Bf16 && name == "model.llm.unembed.weight")
}

/// Whether `name` is a BF16 attention input projection or message-gate `down` projection
/// freed once its FP8 copy covers every code path (`WeightFormat::Fp8` + `--prefill-dense fp8`).
fn released_bf16_input_tensor(name: &str) -> bool {
    [
        ".attn.wq_du.weight",
        ".attn.wk_dv.weight",
        ".attn.wv_dv.weight",
        ".attn.wr_du.weight",
        ".attn.gate_attn.weight",
        ".attn.attn_sink_proj.weight",
        ".attn.k_sconv.weight_proj",
        ".attn.v_sconv.weight_proj",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
        || (name.contains(".controllers.") && name.ends_with(".down_weight"))
}

/// Layer indices ordered by MoE expert offload priority:
/// 1. Non-looped postlude layers (`core_end..num_hidden_layers`, descending) — visited once
///    per token and includes the larger MXFP8 layers (`20..23`) first.
/// 2. Non-looped prelude layers (`0..core_start`, ascending) — visited once per token.
/// 3. Looped core layers (`core_start..core_end`, descending) — visited `passes` times per
///    token, offloaded only when `offload_experts` exceeds the non-looped layer count.
#[must_use]
pub fn offload_expert_layer_order(c: &TextConfig) -> Vec<usize> {
    let mut order = Vec::with_capacity(c.num_hidden_layers);
    order.extend((c.loop_config.core_end..c.num_hidden_layers).rev());
    order.extend(0..c.loop_config.core_start);
    order.extend((c.loop_config.core_start..c.loop_config.core_end).rev());
    order
}

/// Number of cold experts offloaded to device-mapped host RAM on `layer` when offloading
/// `offload_experts` layer-equivalents (`offload_experts * n_routed_experts` total experts).
///
/// Design B (hot/cold expert split): spreads the offload budget across non-looped layers
/// first so each non-looped layer keeps its hottest experts in VRAM (cutting PCIe traffic
/// 2–6x for the same VRAM savings because postlude and prelude routing is heavily skewed):
/// 1. Phase 1 (`<= 3/4` of non-looped experts): allocates 2:1 to postlude (`core_end..layers`,
///    descending so larger MXFP8 layers come first) vs prelude (`0..core_start`), capping
///    each group at `3/4 * n_routed_experts` so every non-looped layer retains its top 25%
///    ultra-hot experts in VRAM as long as possible.
/// 2. Phase 2 (`3/4..1` of non-looped experts): fills remaining prelude/postlude slots up to
///    `n_routed_experts`.
/// 3. Phase 3 (`offload_experts > non_looped`): spills remaining budget evenly across looped
///    core layers (`core_start..core_end`, descending).
#[must_use]
pub fn offload_layer_cold_experts(c: &TextConfig, layer: usize, offload_experts: usize) -> usize {
    let experts = c.n_routed_experts;
    if offload_experts == 0 || experts == 0 || layer >= c.num_hidden_layers {
        return 0;
    }
    let total_budget = offload_experts
        .min(c.num_hidden_layers)
        .saturating_mul(experts);
    let post_count = c.num_hidden_layers.saturating_sub(c.loop_config.core_end);
    let pre_count = c.loop_config.core_start.min(c.num_hidden_layers);
    let core_count = c
        .loop_config
        .core_end
        .saturating_sub(c.loop_config.core_start);
    let non_looped_cap = (post_count + pre_count) * experts;

    if layer >= c.loop_config.core_start && layer < c.loop_config.core_end {
        let core_budget = total_budget.saturating_sub(non_looped_cap);
        if core_budget == 0 || core_count == 0 {
            return 0;
        }
        // Descending order inside the looped core (`core_end - 1` down to `core_start`).
        let rank = c.loop_config.core_end - 1 - layer;
        return (core_budget / core_count + usize::from(rank < core_budget % core_count))
            .min(experts);
    }

    let nl_budget = total_budget.min(non_looped_cap);
    let hot_floor = experts / 4; // keep top 25% ultra-hot experts in VRAM until phase 2
    let phase1_per_layer = experts - hot_floor;
    let post_p1_cap = post_count * phase1_per_layer;
    let pre_p1_cap = pre_count * phase1_per_layer;
    let p1_cap = post_p1_cap + pre_p1_cap;

    let (post_tot, pre_tot) = if nl_budget <= p1_cap {
        let desired_post = (2 * nl_budget).div_ceil(3);
        let post_t = desired_post.min(post_p1_cap);
        let pre_t = (nl_budget - post_t).min(pre_p1_cap);
        let post_t = (nl_budget - pre_t).min(post_p1_cap);
        (post_t, pre_t)
    } else {
        let rem = nl_budget - p1_cap;
        let post_extra_cap = post_count * hot_floor;
        let pre_extra_cap = pre_count * hot_floor;
        let post_extra = (rem / 2).min(post_extra_cap);
        let pre_extra = (rem - post_extra).min(pre_extra_cap);
        let post_extra = (rem - pre_extra).min(post_extra_cap);
        (post_p1_cap + post_extra, pre_p1_cap + pre_extra)
    };

    if layer >= c.loop_config.core_end {
        // Postlude descending (`num_hidden_layers - 1` down to `core_end`).
        let rank = c.num_hidden_layers - 1 - layer;
        post_tot / post_count + usize::from(rank < post_tot % post_count)
    } else {
        // Prelude ascending (`0` up to `core_start - 1`).
        let rank = layer;
        pre_tot / pre_count + usize::from(rank < pre_tot % pre_count)
    }
}

/// Whether any routed experts of `layer` are offloaded to device-mapped host memory when
/// `offload_experts` layer-equivalents are offloaded.
#[must_use]
pub fn is_expert_layer_offloaded(c: &TextConfig, layer: usize, offload_experts: usize) -> bool {
    offload_layer_cold_experts(c, layer, offload_experts) > 0
}

/// Extracts the layer index from a checkpoint tensor name `model.llm.layers.<idx>...`.
fn tensor_layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let digits = rest.split('.').next()?;
    digits.parse().ok()
}

/// Whether `name` is one of the large per-layer expert payload tensors offloaded to
/// device-mapped host memory when its layer is selected by [`is_expert_layer_offloaded`].
fn expert_payload_tensor(name: &str) -> bool {
    name.contains(".mlp.experts.")
        && (name.ends_with(".w13_weight")
            || name.ends_with(".w13_weight_scale")
            || name.ends_with(".w2_weight")
            || name.ends_with(".w2_weight_scale"))
}

/// Computes the reusable single-projection device staging buffer size (`max(w) + max(s) +
/// max(hi2)`) needed by prefill when one or more expert layers are offloaded to host memory.
fn offload_prefill_stage_bytes(
    checkpoint: &Checkpoint,
    c: &TextConfig,
    nvfp4_scales: Nvfp4ScaleFormat,
    mxfp8_experts: Mxfp8ExpertFormat,
    offload_experts: usize,
) -> usize {
    if offload_experts == 0 {
        return 0;
    }
    let mut max_w = 0usize;
    let mut max_s = 0usize;
    let mut max_hi2 = 0usize;
    for (name, entry) in checkpoint.tensors() {
        let Some(layer) = tensor_layer_index(name) else {
            continue;
        };
        if !is_expert_layer_offloaded(c, layer, offload_experts) || !expert_payload_tensor(name) {
            continue;
        }
        if name.ends_with(".w13_weight") || name.ends_with(".w2_weight") {
            match entry.dtype {
                Dtype::U8 => {
                    max_w = max_w.max(entry.byte_len());
                }
                Dtype::F8_E4M3 => match mxfp8_experts {
                    Mxfp8ExpertFormat::Mxfp8 => max_w = max_w.max(entry.byte_len()),
                    Mxfp8ExpertFormat::Mxfp6 => {
                        max_w = max_w.max(entry.byte_len() / 2);
                        max_hi2 = max_hi2.max(entry.byte_len() / 4);
                    }
                    Mxfp8ExpertFormat::Nvfp4 => max_w = max_w.max(entry.byte_len() / 2),
                },
                _ => {}
            }
        } else if name.ends_with(".w13_weight_scale") || name.ends_with(".w2_weight_scale") {
            let s_bytes = match entry.dtype {
                Dtype::F8_E4M3 => {
                    if nvfp4_scales == Nvfp4ScaleFormat::Offset4 {
                        entry.byte_len() / 2
                    } else {
                        entry.byte_len()
                    }
                }
                Dtype::U8 => match mxfp8_experts {
                    Mxfp8ExpertFormat::Mxfp8 | Mxfp8ExpertFormat::Mxfp6 => entry.byte_len(),
                    Mxfp8ExpertFormat::Nvfp4 => {
                        if nvfp4_scales == Nvfp4ScaleFormat::Offset4 {
                            entry.byte_len()
                        } else {
                            entry.byte_len() * 2
                        }
                    }
                },
                _ => entry.byte_len(),
            };
            max_s = max_s.max(s_bytes);
        }
    }
    max_w + max_s + max_hi2
}

/// Device bytes of the target's text model kept on GPU: every `model.llm.` tensor except
/// those in host memory ([`host_tensor`] and offloaded expert payloads) and BF16 projections
/// freed after quantization, with the BF16 tensors the loader widens to F32 counted twice.
/// The vision tower and the draft's tensors are not the target's.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors every load option affecting GPU-resident target weight bytes"
)]
fn target_weight_bytes(
    checkpoint: &Checkpoint,
    c: &TextConfig,
    lm_head: LmHeadFormat,
    release_bf16_inputs: bool,
    release_bf16_o: bool,
    nvfp4_scales: Nvfp4ScaleFormat,
    mxfp8_experts: Mxfp8ExpertFormat,
    offload_experts: usize,
) -> usize {
    checkpoint
        .tensors()
        .filter(|(name, _)| {
            let released = (release_bf16_inputs && released_bf16_input_tensor(name))
                || (release_bf16_o && name.ends_with(".attn.wo_ud.weight"));
            name.starts_with("model.llm.") && !host_tensor(name, lm_head) && !released
        })
        .map(|(name, entry)| {
            let cold = if offload_experts > 0 && expert_payload_tensor(name) {
                tensor_layer_index(name).map_or(0, |layer| {
                    offload_layer_cold_experts(c, layer, offload_experts)
                })
            } else {
                0
            };
            let gpu_experts = c.n_routed_experts.saturating_sub(cold);
            let resident = |payload_bytes: usize| -> usize {
                if cold == 0 {
                    payload_bytes
                } else {
                    (payload_bytes / c.n_routed_experts) * gpu_experts
                }
            };
            if nvfp4_scales == Nvfp4ScaleFormat::Offset4
                && entry.dtype == Dtype::F8_E4M3
                && (name.ends_with(".w13_weight_scale") || name.ends_with(".w2_weight_scale"))
            {
                // Packed 4-bit offsets (half the bytes, split by hot/cold) plus one E4M3 base
                // byte per row (always kept on GPU).
                let rows: usize = entry
                    .shape
                    .split_last()
                    .map_or(0, |(_, prefix)| prefix.iter().product());
                return resident(entry.byte_len() / 2) + rows;
            }
            if mxfp8_experts == Mxfp8ExpertFormat::Mxfp6
                && entry.dtype == Dtype::F8_E4M3
                && (name.ends_with(".w13_weight") || name.ends_with(".w2_weight"))
            {
                // 6-bit E2M3 (lo4 = k/2, hi2 = k/4 -> 3/4 of MXFP8 weight bytes).
                return resident(entry.byte_len() * 3 / 4);
            }
            if mxfp8_experts == Mxfp8ExpertFormat::Nvfp4
                && entry.dtype == Dtype::F8_E4M3
                && (name.ends_with(".w13_weight") || name.ends_with(".w2_weight"))
            {
                // 4-bit E2M1 (half the bytes, split by hot/cold) plus one F32 global scale per
                // expert (always kept on GPU).
                let experts = entry.shape.first().copied().unwrap_or(0);
                return resident(entry.byte_len() / 2) + experts * 4;
            }
            if mxfp8_experts == Mxfp8ExpertFormat::Nvfp4
                && entry.dtype == Dtype::U8
                && (name.ends_with(".w13_weight_scale") || name.ends_with(".w2_weight_scale"))
            {
                // NVFP4 has one scale per 16 values (twice MXFP8's per-32 count): 2x bytes in
                // 8-bit E4M3, or 1x bytes plus one E4M3 base byte per row in 4-bit offset form.
                if nvfp4_scales == Nvfp4ScaleFormat::Offset4 {
                    let rows: usize = entry
                        .shape
                        .split_last()
                        .map_or(0, |(_, prefix)| prefix.iter().product());
                    return resident(entry.byte_len()) + rows;
                }
                return resident(entry.byte_len() * 2);
            }
            if cold > 0 {
                return resident(entry.byte_len());
            }
            let widened = [
                "attn_res.",
                ".mlp.gate.",
                "sconv.static_w",
                "middle_cycle_cross_pass_",
            ]
            .iter()
            .any(|p| name.contains(p));
            if widened && entry.dtype == Dtype::BF16 {
                2 * entry.byte_len()
            } else {
                entry.byte_len()
            }
        })
        .sum()
}

/// Bytes of an FP8 copy of the target, `rows` padded, with an F32 scale per padded row.
fn fp8_matrix(rows: usize, k: usize) -> usize {
    let padded = rows.next_multiple_of(FP8_ROW_PAD);
    padded * k + 4 * padded
}

/// Bytes of an MXFP8 copy of the target, `rows` padded, with one UE8M0 scale per 32 values.
fn mxfp8_matrix(rows: usize, k: usize) -> usize {
    let padded = rows.next_multiple_of(FP8_ROW_PAD);
    padded * k + padded * (k / 32)
}

/// Bytes of a draft's FP8 rows: values and an F32 scale per row.
fn fp8_rows(rows: usize, k: usize) -> usize {
    rows * k + 4 * rows
}

/// Quantized copies of the target's dense matrices: every layer's attention input
/// projections, message gates and output projection (under [`WeightFormat::Fp8`]), plus
/// the quantized LM head ([`LmHeadFormat::Fp8`] or [`LmHeadFormat::Nvfp4`]).
fn quantized_copy_bytes(
    c: &TextConfig,
    weights: WeightFormat,
    output: OutputProjection,
    lm_head: LmHeadFormat,
    prefill_dense_fp8: bool,
    block_scaled_mma: bool,
) -> usize {
    let hidden = c.hidden_size;
    let q_dims = c.num_attention_heads * c.head_dim;
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let rank = c.loop_config.gate_rank;
    let layers: usize = if weights == WeightFormat::Fp8 {
        (0..c.num_hidden_layers)
            .map(|layer| {
                let mut inputs = vec![
                    q_dims,
                    c.num_attention_heads * c.d_rel,
                    q_dims,
                    c.num_attention_heads,
                    kv_dims,
                    kv_dims,
                ];
                if !c.is_sliding(layer) {
                    inputs.extend([c.num_key_value_heads * c.sconv_kernel_size; 2]);
                }
                let looped = (c.loop_config.core_start..c.loop_config.core_end).contains(&layer);
                let gates = if looped {
                    4 * (fp8_matrix(rank, 2 * hidden) + 2 * fp8_matrix(hidden, rank))
                } else {
                    0
                };
                let out_copy = match output {
                    OutputProjection::Fp8 => fp8_matrix(hidden, q_dims),
                    OutputProjection::Mxfp8 => mxfp8_matrix(hidden, q_dims),
                    OutputProjection::Bf16 => 0,
                };
                let prefill_mxfp8 = if prefill_dense_fp8 && output != OutputProjection::Mxfp8 {
                    let _ = block_scaled_mma;
                    mxfp8_matrix(hidden, q_dims)
                } else {
                    0
                };
                inputs
                    .iter()
                    .map(|&rows| fp8_matrix(rows, hidden))
                    .sum::<usize>()
                    + out_copy
                    + prefill_mxfp8
                    + gates
            })
            .sum()
    } else {
        0
    };
    let head = match lm_head {
        LmHeadFormat::Bf16 => 0,
        LmHeadFormat::Fp8 => fp8_matrix(c.vocab_size, hidden),
        LmHeadFormat::Nvfp4 => nvfp4_matrix(c.vocab_size, hidden),
    };
    layers + head
}

#[cfg(test)]
fn fp8_copy_bytes(c: &TextConfig, output: OutputProjection) -> usize {
    quantized_copy_bytes(c, WeightFormat::Fp8, output, LmHeadFormat::Fp8, false, true)
}

/// Device bytes of the per-layer MXFP8 block-32 copies of the attention output projection
/// (`W_o`), allocated when `--output-projection mxfp8` or `--prefill-dense fp8` is enabled.
#[must_use]
pub fn mxfp8_output_bytes(c: &TextConfig) -> usize {
    let hidden = c.hidden_size;
    let q_dims = c.num_attention_heads * c.head_dim;
    c.num_hidden_layers * mxfp8_matrix(hidden, q_dims)
}

/// Rows of block states a step keeps: the block starts of the prelude, of one pass of the
/// core and of the coda.
fn max_blocks(c: &TextConfig) -> usize {
    let starts = |r: std::ops::Range<usize>| {
        r.filter(|l| l.is_multiple_of(c.n_layers_per_attn_res_block))
            .count()
    };
    let l = c.loop_config;
    starts(0..l.core_start)
        + starts(l.core_start..l.core_end)
        + starts(l.core_end..c.num_hidden_layers)
}

/// Extra device block rows needed for the message bank when the coda has fewer block
/// starts than the bank holds (`0` for Inkling 2 Mini, where the bank aliases `blocks[3]`).
fn extra_bank_blocks(c: &TextConfig) -> usize {
    let starts = |r: std::ops::Range<usize>| {
        r.filter(|l| l.is_multiple_of(c.n_layers_per_attn_res_block))
            .count()
    };
    let l = c.loop_config;
    let core_blocks = starts(l.core_start..l.core_end);
    let coda_blocks = starts(l.core_end..c.num_hidden_layers);
    let bank_blocks = core_blocks.saturating_sub(1);
    if bank_blocks <= coda_blocks {
        0
    } else {
        bank_blocks
    }
}

/// Byte size of the two-region phase-aliased transient arena inside `PrefillScratch::new`.
/// Mirrors the exact `ArenaCursor` layout in `siphon-cuda/src/model/prefill.rs`.
#[expect(
    clippy::too_many_lines,
    reason = "phase-aliased prefill scratch breakdown"
)]
fn rows_scratch_arena(c: &TextConfig, rows: usize, invariant: bool, sms: usize) -> usize {
    const ALIGN: usize = 256;
    let align_add = |off: usize, bytes: usize| off.next_multiple_of(ALIGN) + bytes.max(1);

    let hidden = c.hidden_size;
    let heads = c.num_attention_heads;
    let q_dims = heads * c.head_dim;
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let rel_dims = heads * c.d_rel;
    let bias_dims = heads * c.rel_extent;
    let dynamic = c.num_key_value_heads * c.sconv_kernel_size;
    let top_k = c.num_experts_per_tok;
    let width = c.intermediate_size;
    let rank = c.loop_config.gate_rank;

    // Region A: cross-sub-phase buffers (`qkv_in`, `q/k/v`, `residual/mlp_x`, `final/logits`).
    let a_qkv_in = (0..3).fold(0, |o, _| align_add(o, rows * hidden * 2));
    let a_qkv = align_add(
        align_add(align_add(0, rows * q_dims * 2), rows * kv_dims * 2),
        rows * kv_dims * 2,
    );
    let a_mlp = align_add(align_add(0, rows * hidden * 4), rows * hidden * 2);
    let head_logits_len = if invariant {
        rows * c.vocab_size
    } else {
        HEAD_ROWS * c.vocab_size
    };
    let a_head = align_add(align_add(0, rows * hidden * 2), head_logits_len * 2);
    let region_b = a_qkv_in.max(a_qkv).max(a_mlp).max(a_head);

    // Region B: strictly disjoint per-phase buffers.
    let b_embed = align_add(region_b, rows * hidden * 2);

    if invariant {
        let b_gate_shared = align_add(
            align_add(region_b, 3 * rows * hidden * 4),
            4 * rows * rank * 2,
        );
        let mut b_gate_a = align_add(b_gate_shared, rows * 3 * hidden * 4);
        for _ in 0..3 {
            b_gate_a = align_add(b_gate_a, rows * 2 * hidden * 2);
        }
        let b_gate_c1 = align_add(b_gate_shared, rows * hidden * 4);

        let mut b_attn = align_add(region_b, rows * q_dims * 2);
        b_attn = align_add(b_attn, rows * heads * 2);
        b_attn = align_add(b_attn, rows * rel_dims * 2);
        b_attn = align_add(b_attn, rows * bias_dims * 2);
        let b_attn_raw = align_add(
            align_add(
                align_add(align_add(b_attn, rows * q_dims * 2), rows * rel_dims * 2),
                rows * dynamic * 2,
            ),
            rows * dynamic * 2,
        );
        let b_attn_out = align_add(b_attn, rows * q_dims * 2);
        let b_attn_end = b_attn_raw.max(b_attn_out);

        let mut b_moe = align_add(region_b, rows * c.n_routed_experts * 4);
        b_moe = align_add(b_moe, rows * top_k * 4);
        b_moe = align_add(b_moe, rows * top_k * 4);
        b_moe = align_add(b_moe, rows * top_k * width * 2);
        b_moe = align_add(b_moe, rows * top_k * hidden * 2);
        b_moe = align_add(b_moe, rows * hidden * 2);

        return b_embed
            .max(b_gate_a)
            .max(b_gate_c1)
            .max(b_attn_end)
            .max(b_moe);
    }

    // Non-invariant prefill: `gate.dense`, `proj`, `k_raw`, `v_raw`, `gate.inputs[0/3]`,
    // `attention.partials`, `moe.router`, `moe.quantized`, and `moe.quantized_in` all live
    // inside Region B across strictly disjoint phases. Phase A reuses a single `gate.inputs`
    // slot sequentially and aliases `proj` (dead in Phase A).
    let dense_vals = rows * (4 * hidden).max(q_dims);
    let b_after_dense = align_add(align_add(region_b, dense_vals), (dense_vals / 32).max(1));
    let b_after_gdown = align_add(b_after_dense, 3 * rows * rank * 2);
    let b_after_proj = align_add(b_after_dense, rows * hidden * 2);

    let b_gate_a = align_add(
        align_add(b_after_gdown, rows * 3 * hidden * 2),
        rows * 2 * hidden * 2,
    );
    let b_gate_c1 = align_add(
        align_add(b_after_proj, rows * hidden * 2),
        rows * 2 * hidden * 2,
    )
    .max(b_gate_a);

    let mut b_attn = align_add(b_after_proj, rows * q_dims * 2);
    b_attn = align_add(b_attn, rows * heads * 2);
    b_attn = align_add(b_attn, rows * rel_dims * 2);
    b_attn = align_add(b_attn, rows.min(VERIFY_ROWS) * bias_dims * 2);
    let b_attn_raw = align_add(
        align_add(
            align_add(
                align_add(
                    align_add(align_add(b_attn, rows * q_dims * 2), rows * rel_dims * 2),
                    rows * kv_dims * 2,
                ),
                rows * kv_dims * 2,
            ),
            rows * dynamic * 2,
        ),
        rows * dynamic * 2,
    );
    let b_attn_exec = align_add(
        align_add(
            align_add(b_attn, 2 * sms * PREFILL_SLOT * 4),
            rows * q_dims * 2,
        ),
        rows * q_dims * 2,
    );
    let b_attn_end = b_attn_raw.max(b_attn_exec);

    let b_moe_hdr = align_add(
        align_add(
            align_add(region_b, rows * c.n_routed_experts * 4),
            rows * top_k * 4,
        ),
        rows * top_k * 4,
    );
    let b_moe_bf16 = align_add(
        align_add(b_moe_hdr, rows * top_k * width * 2),
        rows * top_k * hidden * 2,
    );
    let pairs = rows * top_k;
    let q_vals = pairs * width.max(hidden / top_k);
    let b_moe_q_buf = align_add(
        align_add(align_add(b_moe_hdr, q_vals), (q_vals / 16).max(1)),
        pairs * 4,
    );
    let b_moe_act_q = align_add(b_moe_q_buf, rows * top_k * width * 2);
    let b_moe_down_q = align_add(b_moe_q_buf, rows * top_k * hidden * 2);
    let b_moe_router = align_add(b_moe_q_buf, rows * ROUTER_SPLITS * c.n_routed_experts * 4);
    let q_in_vals = rows * hidden;
    let b_moe_q_in = align_add(
        align_add(
            align_add(b_moe_act_q.max(b_gate_c1), q_in_vals),
            (q_in_vals / 16).max(1),
        ),
        rows * 4,
    );
    let b_moe_q_end = b_moe_down_q.max(b_moe_router).max(b_moe_q_in);
    let b_moe_end = b_moe_bf16.max(b_moe_q_end);

    let b_head = align_add(region_b, HEAD_ROWS * c.unpadded_vocab_size * 4);

    b_embed
        .max(b_gate_a)
        .max(b_gate_c1)
        .max(b_attn_end)
        .max(b_moe_end)
        .max(b_head)
}

/// Persistent per-chunk buffers of `PrefillScratch::new` shared by prefill and invariant chunks.
fn rows_scratch_persistent(c: &TextConfig, rows: usize, invariant: bool) -> usize {
    let hidden = c.hidden_size;
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let top_k = c.num_experts_per_tok;
    let looped = c.loop_config.core_end - c.loop_config.core_start;
    let rank = c.loop_config.gate_rank;
    let blocks = max_blocks(c) + extra_bank_blocks(c);
    // Persistent BF16: hidden, prelude_hidden (+ blocks/bank_normed and precomputed message-half
    // down projections on non-invariant prefill, or proj, gate.inputs[3], k_raw, v_raw on
    // invariant chunks).
    let bf16_per_row = if invariant {
        5 * hidden + 2 * kv_dims
    } else {
        (2 + blocks + 1) * hidden + looped * 4 * rank
    };
    // Persistent F32: blocks (+ extra bank if needed) and bank_normed on invariant chunks only,
    // plus message_probs (1 looped slot on invariant chunks, all `looped` layers on prefill).
    let f32_per_row = if invariant {
        (blocks + 1) * hidden + 4 * FUSED_MAX_CANDIDATES
    } else {
        looped * 4 * FUSED_MAX_CANDIDATES
    };
    let pairs = rows * top_k;
    rows * (2 * bf16_per_row + 4 * f32_per_row + 4) + 4 * (1 + pairs + rows)
}

/// `PrefillScratch::new` for a non-invariant prefill chunk of `rows` rows, including the
/// phase-aliased arena (which holds `gate.dense`, `attention.partials`, `moe.router`,
/// `moe.quantized*`, and `HEAD_ROWS` of `head_logits`/`head_capped`) and small grouping metadata.
fn rows_scratch(c: &TextConfig, rows: usize, sms: usize, prefill_dense_fp8: bool) -> usize {
    let heads = c.num_attention_heads;
    let top_k = c.num_experts_per_tok;
    let experts = c.n_routed_experts;
    let pairs = rows * top_k;
    let cublas_workspace = if prefill_dense_fp8 { 0 } else { 8 << 20 };
    let prefill_only = 4 * pairs // perm
        + 16 * pairs.min(pairs / 64 + experts) // tiles
        + 4 * (rows * (heads / c.num_key_value_heads)).div_ceil(128) * c.num_key_value_heads
        + cublas_workspace;
    rows_scratch_persistent(c, rows, false) + rows_scratch_arena(c, rows, false, sms) + prefill_only
}

/// `PrefillScratch::new` for an invariant chunk (`verify`, `batch`, `batch_verify`):
/// omits prefill-only attention partials, MoE grouping/quantized scratch, and F32 `head_capped`.
fn invariant_rows_scratch(c: &TextConfig, rows: usize, sms: usize) -> usize {
    let base_rows_attn = 4 * ROWS_ATTENTION_ROWS * (c.head_dim + 2);
    rows_scratch_persistent(c, rows, true)
        + rows_scratch_arena(c, rows, true, sms)
        + base_rows_attn
        + invariant_scratch(c, rows)
}

/// What `PrefillScratch::new` adds for an invariant chunk (verify / batch / batch_verify):
/// every looped layer's message weights and normalized messages, multi-row attention partials
/// past 8 rows, wide-row sync headroom, and opt-in FP8 dense scratch at 48+ rows.
/// (`gate.out` and `head_logits` are accounted for inside `rows_scratch_arena`.)
fn invariant_scratch(c: &TextConfig, rows: usize) -> usize {
    let hidden = c.hidden_size;
    let looped = c.loop_config.core_end - c.loop_config.core_start;
    // The multi-row attention's partials and counters past the 8 rows `invariant_rows_scratch`
    // counts, for a batched step's rows.
    let attention = rows.saturating_sub(VERIFY_ROWS)
        * (ROWS_ATTENTION_ROWS / VERIFY_ROWS * (c.head_dim + 2) * 4
            + 2 * c.num_key_value_heads * 4);
    // Above 8 rows, `ExpertsRows::sync_len` adds grouped routing metadata (`ExpertRowsMeta`).
    let extra_sync = if rows > 8 {
        let base = 1 + rows * (c.num_experts_per_tok + 1);
        let pairs = rows * c.num_experts_per_tok;
        let groups = pairs.min(c.n_routed_experts) + rows;
        let wide = (2 + groups).next_multiple_of(2) + 2056 / 4 + pairs.div_ceil(2);
        wide.saturating_sub(base) * 4
    } else {
        0
    };
    // At 48+ rows, invariant chunks also allocate MXFP8 scratch for opt-in FP8 dense GEMMs.
    let dense = if rows >= BATCH_FP8_DENSE_MIN_ROWS {
        let values = rows * (3 * hidden).max(c.num_attention_heads * c.head_dim);
        values + values / 32
    } else {
        0
    };
    rows * ((looped - 1) * 4 * FUSED_MAX_CANDIDATES * 4 + 4 * looped * hidden * 2)
        + attention
        + extra_sync
        + dense
}

/// Device bytes of `BatchDflash2::new` scratch for `max_seqs` concurrent sequences.
fn batch_dflash2_scratch(
    c: &TextConfig,
    d: &DraftShape,
    approx: DraftApprox,
    max_seqs: usize,
    sms: usize,
) -> usize {
    const BLOCK: usize = DRAFT_STEPS + 1;
    const CONV_COEFFS: usize = 576;
    const TOP_K: usize = 16;
    const RANK: usize = 256;
    const MAX_SPLITS: usize = 17;
    const MAX_GROUP: usize = 4;

    let hidden = c.hidden_size;
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let max_rows = max_seqs * BLOCK;
    let max_steps = max_seqs * DRAFT_STEPS;
    let ranked = SHORTLIST_ROWS + c.unpadded_vocab_size.saturating_sub(FIRST_SPECIAL);
    let base_ld = if approx.shortlist {
        shortlist_capacity(ranked, c.vocab_size)
    } else {
        c.vocab_size
    };
    // Per-row BF16 activations (ctx_raw, ctx_normed, residual, h, conv, o, mlp, y, q, attn,
    // k, v, gate, up, act, coef_attention, coef_mlp, ctx_k/ctx_v per layer).
    let act_bf16 = max_rows
        * (8 * hidden
            + 2 * d.q_width
            + 3 * d.mlp_width
            + 2 * kv_dims
            + 2 * CONV_COEFFS
            + d.layers * 2 * kv_dims)
        * 2;
    // Per-step proposal & selector buffers (`y_steps`, `base`, `hp`, `cand`, `unary`, `q_probs`,
    // `ids`, `confidence`) plus `TopkScratch::new_for_rows` (64 blocks * 16 * 8 B/row).
    let step_bufs = max_steps
        * (hidden * 2 + base_ld * 2 + RANK * 2 + TOP_K * (4 + 4 + 4) + 8 + 64 * TOP_K * 8);
    // Adaptive split-KV attention partials (`BatchAttentionScratch::for_adaptive`): bounded by
    // `min(max_seqs * MAX_SPLITS, (2 * sms) / kv_heads + max_seqs)` slices.
    let active_slots = (2 * sms).max(c.num_key_value_heads);
    let seq_splits = (max_seqs * MAX_SPLITS)
        .min(active_slots / c.num_key_value_heads + max_seqs)
        .max(1);
    let attn_partials =
        seq_splits * c.num_key_value_heads * BLOCK * MAX_GROUP * (c.head_dim + 2) * 4;
    // Optional MXFP8 dense GEMM scratch when `max_rows >= BATCH_FP8_DENSE_MIN_ROWS`.
    let dense = if max_rows >= BATCH_FP8_DENSE_MIN_ROWS {
        let max_k = (d.taps * hidden).max(d.q_width).max(d.mlp_width);
        let vals = max_rows * max_k;
        vals + vals / 32
    } else {
        0
    };
    // Small control/race tables + 80 MiB CUDA graph, host-cache page-table, and cuBLASLt
    // workspace headroom for batched spec (`SavedState` lives in host RAM during startup).
    act_bf16 + step_bufs + attn_partials + dense + (80 << 20)
}

/// The bundled draft's shape: the checkpoint's tensors outside the text and vision models
/// are `mtp.safetensors`.
fn bundled_shape(checkpoint: &Checkpoint) -> anyhow::Result<DraftShape> {
    let weights: usize = checkpoint
        .tensors()
        .filter(|(name, _)| !name.starts_with("model."))
        .map(|(_, e)| e.byte_len())
        .sum();
    ensure!(weights > 0, "the checkpoint has no draft (mtp.safetensors)");
    Ok(DraftShape {
        weights,
        taps: DRAFT_TAPS,
        layers: DRAFT_LAYERS,
        global_layers: 1,
        ring_slots: DRAFT_RING_SLOTS,
        q_width: DRAFT_Q_WIDTH,
        mlp_width: DRAFT_MLP_WIDTH,
        markov: true,
        kind: DraftKind::Bundled,
    })
}

/// A DFlash drafter's shape, from its `config.json` and headers.
fn dflash_shape(dir: &Path, hidden: usize) -> anyhow::Result<DraftShape> {
    let path = dir.join("config.json");
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let config: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let dflash2 =
        config.pointer("/architectures/0").and_then(|v| v.as_str()) == Some("DFlash2DraftModel");
    let checkpoint = Checkpoint::open(dir)?;
    // DFlash 2 selector codebooks are loaded in device-mapped host memory (`HostMapped`),
    // taking 0 bytes of device VRAM.
    let weights = checkpoint
        .tensors()
        .filter(|(name, _)| {
            !dflash2
                || !matches!(
                    *name,
                    "candidate_selector.predecessor_codebook"
                        | "candidate_selector.successor_codebook"
                )
        })
        .map(|(_, e)| e.byte_len())
        .sum();
    let fc = checkpoint
        .get("fc.weight")
        .context("the drafter has no fc.weight")?;
    ensure!(
        fc.shape.len() == 2 && fc.shape[1].is_multiple_of(hidden),
        "fc.weight has shape {:?}",
        fc.shape
    );
    let layers = (0..checkpoint.tensors().count())
        .take_while(|l| {
            checkpoint
                .get(&format!("layers.{l}.input_layernorm.weight"))
                .is_some()
        })
        .count();
    ensure!(layers > 0, "the drafter in {} has no layers", dir.display());
    Ok(DraftShape {
        weights,
        taps: fc.shape[1] / hidden,
        layers,
        global_layers: if dflash2 { 0 } else { layers },
        ring_slots: DFLASH2_RING_SLOTS,
        q_width: if dflash2 {
            DFLASH2_Q_WIDTH
        } else {
            DRAFT_Q_WIDTH
        },
        mlp_width: if dflash2 {
            DFLASH2_MLP_WIDTH
        } else {
            DRAFT_MLP_WIDTH
        },
        markov: !dflash2,
        kind: if dflash2 {
            DraftKind::Dflash2
        } else {
            DraftKind::Dflash
        },
    })
}

/// The draft's sliding rings. DFlash 2 stores its rings in E4M3 when `fp8_kv` is set;
/// the bundled draft keeps its local rings in BF16.
fn draft_ring_bytes(c: &TextConfig, d: &DraftShape, fp8_kv: bool) -> usize {
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let elem = if fp8_kv && d.kind == DraftKind::Dflash2 {
        1
    } else {
        2
    };
    (d.layers - d.global_layers) * d.ring_slots * 2 * kv_dims * elem
}

/// Bytes of one `Nvfp4Matrix` (`[padded_rows, k / 2 + k / 16 + 4]`).
fn nvfp4_matrix(rows: usize, k: usize) -> usize {
    let padded = rows.next_multiple_of(FP8_ROW_PAD);
    padded * (k / 2 + k / 16 + 4)
}

/// The draft's bytes that do not grow with the capacity: its weights less the BF16
/// projections that FP8/NVFP4 copies replace, the bundled draft's fold, the copies its
/// approximations make, its rings and its larger buffers.
fn draft_fixed_bytes(c: &TextConfig, d: &DraftShape, approx: DraftApprox) -> usize {
    let hidden = c.hidden_size;
    let kv_dims = c.num_key_value_heads * c.head_dim;
    let vocab = c.unpadded_vocab_size;
    let padded = c.vocab_size;
    let mut bytes = d.weights;
    if approx.fp8_backbone || approx.nvfp4_backbone {
        // Every BF16 projection replaced by its quantized copy (`q, k, v, o, gate, up, down`,
        // plus `k_ctx, v_ctx` for the bundled draft, and `fc` for 4-tap DFlash / DFlash 2).
        bytes -= d.layers
            * 2
            * (2 * d.q_width * hidden + 2 * kv_dims * hidden + 3 * d.mlp_width * hidden);
        match d.kind {
            DraftKind::Bundled => {
                bytes -= d.layers * 2 * (2 * kv_dims * hidden);
            }
            DraftKind::Dflash | DraftKind::Dflash2 => {
                if d.taps == DRAFT_TAPS {
                    bytes -= 2 * hidden * (d.taps * hidden);
                }
            }
        }
    }
    bytes += match d.kind {
        // The fold, its bias, its E4M3 copy and the copy's error bounds.
        DraftKind::Bundled => {
            padded * MARKOV_RANK * 2 + padded * 2 + fp8_rows(vocab, MARKOV_RANK) + vocab * 4
        }
        // The zero bias of the vanilla Markov head.
        DraftKind::Dflash => padded * 2,
        DraftKind::Dflash2 => 0,
    };
    if approx.nvfp4_backbone {
        let per_layer = nvfp4_matrix(d.q_width, hidden)
            + 2 * nvfp4_matrix(kv_dims, hidden)
            + nvfp4_matrix(hidden, d.q_width)
            + 2 * nvfp4_matrix(d.mlp_width, hidden)
            + nvfp4_matrix(hidden, d.mlp_width);
        let context = match d.kind {
            DraftKind::Bundled => 2 * nvfp4_matrix(kv_dims, hidden),
            DraftKind::Dflash | DraftKind::Dflash2 => 0,
        };
        bytes += d.layers * (per_layer + context);
        if d.kind != DraftKind::Bundled {
            bytes += nvfp4_matrix(hidden, d.taps * hidden);
        }
    } else if approx.fp8_backbone {
        let per_layer = fp8_rows(d.q_width, hidden)
            + 2 * fp8_rows(kv_dims, hidden)
            + fp8_rows(hidden, d.q_width)
            + 2 * fp8_rows(d.mlp_width, hidden)
            + fp8_rows(hidden, d.mlp_width);
        let context = match d.kind {
            DraftKind::Bundled => 2 * fp8_rows(kv_dims, hidden),
            DraftKind::Dflash | DraftKind::Dflash2 => 0,
        };
        bytes += d.layers * (per_layer + context);
        if d.kind != DraftKind::Bundled {
            bytes += fp8_rows(hidden, d.taps * hidden);
        }
    }
    // The approximate head's copies of the LM head and fold rows.
    if approx.shortlist {
        let rows = SHORTLIST_ROWS + vocab.saturating_sub(FIRST_SPECIAL) + SHORTLIST_CONTEXT_ROWS;
        bytes += if approx.nvfp4_head {
            nvfp4_matrix(rows, hidden)
        } else if approx.fp8_head {
            fp8_rows(rows, hidden)
        } else {
            rows * hidden * 2
        };
        if d.markov {
            bytes += if approx.fp8_fold {
                fp8_rows(rows, MARKOV_RANK)
            } else {
                rows * MARKOV_RANK * 2
            } + rows * 2;
        }
        bytes += rows * 4;
    } else {
        if approx.nvfp4_head {
            bytes += nvfp4_matrix(vocab, hidden);
        } else if approx.fp8_head {
            bytes += fp8_rows(vocab, hidden);
        }
        if approx.fp8_fold && d.markov {
            bytes += fp8_rows(vocab, MARKOV_RANK);
        }
    }
    bytes += draft_ring_bytes(c, d, approx.fp8_kv);
    // Base logits, the commit's mixes and context keys and values, and a DFlash draft's
    // context rows.
    bytes += DRAFT_STEPS * padded * 2 + COMMIT_ROWS * (hidden + 2 * kv_dims) * 2;
    if d.kind != DraftKind::Bundled {
        bytes += 2 * COMMIT_ROWS * hidden * 2;
    }
    bytes
}

/// Width of the vision encoder's residual stream.
pub const VISION_DIM: usize = 1024;
/// Number of transformer layers in the vision encoder.
pub const VISION_LAYERS: usize = 23;
/// MLP intermediate width of the vision encoder.
pub const VISION_MLP: usize = 4096;
/// Number of scalar input values in one RGB patch.
pub const VISION_PATCH_VALUES: usize = 1200;
/// Number of rows in the learned image position table.
pub const VISION_POSITIONS: usize = 32 * 32;
/// Intermediate width of the vision projector.
pub const VISION_PROJECTION: usize = 4096;
/// Width of the vision projector's output in the text decoder's embedding space.
pub const VISION_OUT: usize = 2304;

/// Device bytes of the vision tower with its linear layers in `format`: the weights, plus
/// the buffers of one image of up to `max_patches` 20-pixel patches and its output
/// embeddings. The buffers live from the first encode (or `VisionTower::reserve`) until
/// `VisionTower::release`; the output lives as long as the caller keeps it.
#[must_use]
pub fn vision_bytes(format: VisionFormat, max_patches: usize) -> usize {
    vision_weight_bytes(format) + vision_buffer_bytes(format, max_patches)
}

/// Device bytes of the vision tower's weights in `format`.
#[must_use]
pub fn vision_weight_bytes(format: VisionFormat) -> usize {
    let (d, mlp) = (VISION_DIM, VISION_MLP);
    let matrix = |rows: usize, k: usize| match format {
        VisionFormat::Bf16 => 2 * rows * k,
    };
    let layer = 4 * matrix(d, d) + matrix(mlp, d) + matrix(d, mlp) + 2 * (11 * d + mlp);
    let embeddings = 2 * (d * VISION_PATCH_VALUES + VISION_POSITIONS * d + 4 * d);
    let projector = matrix(VISION_PROJECTION, 4 * d) + matrix(VISION_OUT, VISION_PROJECTION);
    embeddings + VISION_LAYERS * layer + projector
}

/// Device bytes of the vision tower's buffers for images of up to `max_patches` patches,
/// the output embeddings of one image included.
#[must_use]
pub fn vision_buffer_bytes(format: VisionFormat, max_patches: usize) -> usize {
    if max_patches == 0 {
        return 0;
    }
    let rows = max_patches + 1;
    let d = VISION_DIM;
    // The F32 residual stream, the BF16 product inputs and outputs, and the wide scratch
    // that holds q, k and v, the MLP's hidden rows and, first, the patches.
    let rows_bytes = match format {
        VisionFormat::Bf16 => rows * d * (4 + 2) + rows * VISION_MLP * 2,
    };
    let output = max_patches / 4 * VISION_OUT * 2;
    rows_bytes + output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TextConfig {
        serde_json::from_str(include_str!("../tests/fixtures/text_config.json"))
            .expect("the fixture parses")
    }

    #[test]
    fn global_kv_per_position_matches_the_known_sizes() {
        let c = config();
        let visits = c.visit_layers(c.loop_config.num_passes);
        let global = visits.iter().filter(|&&l| !c.is_sliding(l)).count();
        assert_eq!(global, 8);
        let kv_dims = c.num_key_value_heads * c.head_dim;
        assert_eq!(global * 2 * KvFormat::Bf16.row_bytes(kv_dims), 32 << 10);
        assert_eq!(global * 2 * KvFormat::Fp8.row_bytes(kv_dims), 16 << 10);
        // NVFP4: 576 bytes per buffer and position, 9 KiB per position over 8 caches.
        // NVFP4-G32: 544 bytes per buffer and position, 8.5 KiB per position (exact 8.5 GiB @ 1M).
        assert_eq!(KvFormat::Nvfp4.row_bytes(kv_dims), 576);
        assert_eq!(KvFormat::Nvfp4All.row_bytes(kv_dims), 576);
        assert_eq!(KvFormat::Nvfp4G32.row_bytes(kv_dims), 544);
        assert_eq!(KvFormat::Nvfp4G32All.row_bytes(kv_dims), 544);
        assert_eq!(KvFormat::Nvfp4.sliding_format(), KvFormat::Fp8);
        assert_eq!(KvFormat::Nvfp4All.sliding_format(), KvFormat::Nvfp4);
        assert_eq!(KvFormat::Nvfp4G32.sliding_format(), KvFormat::Fp8);
        assert_eq!(KvFormat::Nvfp4G32All.sliding_format(), KvFormat::Nvfp4G32);
        let passes = c.loop_config.num_passes;
        assert_eq!(c.global_cache_bytes(passes, KvFormat::Fp8), 16 << 10);
        assert_eq!(c.global_cache_bytes(passes, KvFormat::Nvfp4), 9 << 10);
        assert_eq!(c.global_cache_bytes(passes, KvFormat::Nvfp4All), 9 << 10);
        assert_eq!(c.global_cache_bytes(passes, KvFormat::Nvfp4G32), 8_704);
        assert_eq!(c.global_cache_bytes(passes, KvFormat::Nvfp4G32All), 8_704);
        // Mixed: visits 5 and 11 in FP8, 2 KiB each, the other 6 in NVFP4.
        assert_eq!(
            c.global_cache_bytes(passes, KvFormat::Mixed),
            2 * 2048 + 6 * 1152
        );
        let formats = c.cache_formats(passes, KvFormat::Mixed);
        assert_eq!(formats[5], Some(KvFormat::Fp8));
        assert_eq!(formats[11], Some(KvFormat::Fp8));
        assert_eq!(formats[17], Some(KvFormat::Nvfp4));
        assert_eq!(formats[47], Some(KvFormat::Nvfp4));
        let all_formats = c.cache_formats(passes, KvFormat::Nvfp4All);
        assert_eq!(all_formats[5], Some(KvFormat::Nvfp4));
        assert_eq!(all_formats[47], Some(KvFormat::Nvfp4));
    }

    #[test]
    fn fp8_copies_take_about_1_14_gb_or_0_97_without_the_output_projection() {
        let bytes = fp8_copy_bytes(&config(), OutputProjection::Fp8);
        assert!((1.13e9..1.15e9).contains(&(bytes as f64)), "{bytes}");
        // Without the copies of the 24 output projections of 2304 x 3072.
        let bf16 = fp8_copy_bytes(&config(), OutputProjection::Bf16);
        assert_eq!(bytes - bf16, 24 * (2304 * 3072 + 4 * 2304));
        let mxfp8 = fp8_copy_bytes(&config(), OutputProjection::Mxfp8);
        assert_eq!(mxfp8 - bf16, mxfp8_output_bytes(&config()));
    }

    #[test]
    fn max_capacity_fits_and_the_next_step_does_not() {
        let planner = Planner {
            fixed: Plan {
                weights: 20 << 30,
                runtime: RUNTIME_BYTES,
                draft_kv: 8 << 12,
                ..Plan::default()
            },
            kv_per_position: 16 << 10,
            draft_kv_per_position: 4 << 10,
            max_positions: 1 << 20,
            pool: None,
        };
        let budget = 30 << 30;
        let capacity = planner.max_capacity(budget).expect("something fits");
        assert_eq!(capacity % CAPACITY_STEP, 0);
        assert!(planner.plan(capacity).total() <= budget);
        assert!(planner.plan(capacity + CAPACITY_STEP).total() > budget);
        let planner = Planner {
            pool: Some(PoolShape {
                target_rows: vec![1024; 32],
                draft_rows: vec![1024; 4],
                rings: 320 << 20,
            }),
            ..planner
        };
        let budget = 30 << 30;
        let capacity = planner.max_capacity(budget).expect("something fits");
        assert_eq!(capacity % CAPACITY_STEP, 0);
        assert!(planner.plan(capacity).total() <= budget);
        assert!(planner.plan(capacity + CAPACITY_STEP).total() > budget);
        assert_eq!(planner.max_capacity(1 << 30), None);
        assert_eq!(planner.max_capacity(usize::MAX / 2), Some(1 << 20));
    }

    /// Writes `tensors` (name, dtype, shape) as `model.safetensors` in a new directory.
    fn checkpoint(name: &str, tensors: &[(&str, Dtype, &[usize])]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("siphon-memory-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("creating the test directory");
        let bytes: Vec<Vec<u8>> = tensors
            .iter()
            .map(|&(_, dtype, shape)| {
                vec![0; shape.iter().product::<usize>() * dtype.bitsize() / 8]
            })
            .collect();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .zip(&bytes)
            .map(|(&(name, dtype, shape), data)| {
                let view = safetensors::tensor::TensorView::new(dtype, shape.to_vec(), data)
                    .expect("a valid view");
                (name.to_owned(), view)
            })
            .collect();
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))
            .expect("writing");
        dir
    }

    #[test]
    fn target_weights_skip_the_vision_tower_and_host_tensors_and_count_widened_tensors_twice() {
        let dir = checkpoint(
            "target",
            &[
                ("model.llm.embed.weight", Dtype::BF16, &[100]),
                ("model.llm.unembed.weight", Dtype::BF16, &[100]),
                ("model.llm.norm.weight", Dtype::BF16, &[25]),
                ("model.llm.layers.0.mlp.gate.weight", Dtype::BF16, &[10]),
                (
                    "model.llm.layers.0.mlp.experts.w13_weight",
                    Dtype::U8,
                    &[1000],
                ),
                ("model.visual.proj_in.weight", Dtype::BF16, &[5000]),
                ("layers.0.mlp.up_proj.weight", Dtype::BF16, &[300]),
            ],
        );
        let checkpoint = Checkpoint::open(&dir).expect("opening");
        let c = config();
        assert_eq!(
            target_weight_bytes(
                &checkpoint,
                &c,
                LmHeadFormat::Bf16,
                false,
                false,
                Nvfp4ScaleFormat::E4m3,
                Mxfp8ExpertFormat::Mxfp8,
                0
            ),
            200 + 40 + 1000 + 50
        );
        assert_eq!(
            target_weight_bytes(
                &checkpoint,
                &c,
                LmHeadFormat::Fp8,
                false,
                false,
                Nvfp4ScaleFormat::E4m3,
                Mxfp8ExpertFormat::Mxfp8,
                0
            ),
            50 + 40 + 1000
        );
        assert_eq!(
            target_weight_bytes(
                &checkpoint,
                &c,
                LmHeadFormat::Nvfp4,
                false,
                false,
                Nvfp4ScaleFormat::E4m3,
                Mxfp8ExpertFormat::Mxfp8,
                0
            ),
            50 + 40 + 1000
        );
        assert_eq!(bundled_shape(&checkpoint).expect("a draft").weights, 600);
        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks BF16 release and retention across all dense FP8 matrix configurations"
    )]
    fn prefill_dense_fp8_releases_bf16_inputs_gate_down_and_quantized_output() {
        let dir = checkpoint(
            "release-bf16",
            &[
                ("model.llm.embed.weight", Dtype::BF16, &[100]),
                ("model.llm.unembed.weight", Dtype::BF16, &[100]),
                ("model.llm.layers.0.attn.wq_du.weight", Dtype::BF16, &[500]),
                ("model.llm.layers.0.attn.wk_dv.weight", Dtype::BF16, &[200]),
                ("model.llm.layers.0.attn.wv_dv.weight", Dtype::BF16, &[200]),
                ("model.llm.layers.0.attn.wr_du.weight", Dtype::BF16, &[100]),
                (
                    "model.llm.layers.0.attn.gate_attn.weight",
                    Dtype::BF16,
                    &[500],
                ),
                (
                    "model.llm.layers.0.attn.attn_sink_proj.weight",
                    Dtype::BF16,
                    &[20],
                ),
                (
                    "model.llm.layers.5.attn.k_sconv.weight_proj",
                    Dtype::BF16,
                    &[30],
                ),
                (
                    "model.llm.layers.5.attn.v_sconv.weight_proj",
                    Dtype::BF16,
                    &[30],
                ),
                ("model.llm.layers.0.attn.wo_ud.weight", Dtype::BF16, &[400]),
                (
                    "model.llm.layers.6.controllers.attn.down_weight",
                    Dtype::BF16,
                    &[80],
                ),
                (
                    "model.llm.layers.6.controllers.attn.forget_weight",
                    Dtype::BF16,
                    &[80],
                ),
                (
                    "model.llm.layers.6.controllers.attn.gain_weight",
                    Dtype::BF16,
                    &[80],
                ),
                (
                    "model.llm.layers.0.mlp.experts.w13_weight",
                    Dtype::U8,
                    &[1000],
                ),
            ],
        );
        let checkpoint = Checkpoint::open(&dir).expect("opening");
        let c = config();
        let keep_all = target_weight_bytes(
            &checkpoint,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::E4m3,
            Mxfp8ExpertFormat::Mxfp8,
            0,
        );
        let drop_inputs = target_weight_bytes(
            &checkpoint,
            &c,
            LmHeadFormat::Fp8,
            true,
            false,
            Nvfp4ScaleFormat::E4m3,
            Mxfp8ExpertFormat::Mxfp8,
            0,
        );
        let drop_inputs_and_o = target_weight_bytes(
            &checkpoint,
            &c,
            LmHeadFormat::Fp8,
            true,
            true,
            Nvfp4ScaleFormat::E4m3,
            Mxfp8ExpertFormat::Mxfp8,
            0,
        );
        // Dropped input projections + gate down = 2 * (500+200+200+100+500+20+30+30+80) = 3320 B.
        assert_eq!(keep_all - drop_inputs, 3320);
        // Dropping W_o frees an additional 2 * 400 = 800 B; forget/gain/experts stay.
        assert_eq!(drop_inputs - drop_inputs_and_o, 800);
        assert_eq!(drop_inputs_and_o, 1000 + 2 * 80 + 2 * 80);

        // 4-bit offset NVFP4 scales halve F8_E4M3 w13/w2 scale tensors plus 1 base byte per row,
        // and MXFP6 shrinks F8_E4M3 w13/w2 weights by 25% without touching NVFP4 U8 weights.
        let s4_dir = self::checkpoint(
            "nvfp4-scales-4bit",
            &[
                (
                    "model.llm.layers.0.mlp.experts.w13_weight",
                    Dtype::U8,
                    &[2, 4, 1152],
                ),
                (
                    "model.llm.layers.0.mlp.experts.w13_weight_scale",
                    Dtype::F8_E4M3,
                    &[2, 4, 144],
                ),
                (
                    "model.llm.layers.0.mlp.experts.w2_weight_scale",
                    Dtype::F8_E4M3,
                    &[2, 4, 72],
                ),
                (
                    "model.llm.layers.20.mlp.experts.w13_weight",
                    Dtype::F8_E4M3,
                    &[2, 4, 2304],
                ),
                (
                    "model.llm.layers.20.mlp.experts.w13_weight_scale",
                    Dtype::U8,
                    &[2, 4, 72],
                ),
            ],
        );
        let s4_cp = Checkpoint::open(&s4_dir).expect("opening");
        let b8 = target_weight_bytes(
            &s4_cp,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::E4m3,
            Mxfp8ExpertFormat::Mxfp8,
            0,
        );
        let b4 = target_weight_bytes(
            &s4_cp,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::Offset4,
            Mxfp8ExpertFormat::Mxfp8,
            0,
        );
        let b4_fp6 = target_weight_bytes(
            &s4_cp,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::Offset4,
            Mxfp8ExpertFormat::Mxfp6,
            0,
        );
        let b8_fp4 = target_weight_bytes(
            &s4_cp,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::E4m3,
            Mxfp8ExpertFormat::Nvfp4,
            0,
        );
        let b4_fp4 = target_weight_bytes(
            &s4_cp,
            &c,
            LmHeadFormat::Fp8,
            false,
            false,
            Nvfp4ScaleFormat::Offset4,
            Mxfp8ExpertFormat::Nvfp4,
            0,
        );
        assert_eq!(b8, 2 * 4 * (1152 + 144 + 72 + 2304 + 72));
        assert_eq!(b4, 2 * 4 * (1152 + 72 + 1 + 36 + 1 + 2304 + 72));
        assert_eq!(b4_fp6, 2 * 4 * (1152 + 72 + 1 + 36 + 1 + 1728 + 72));
        assert_eq!(b8_fp4, 2 * 4 * (1152 + 144 + 72 + 1152 + 144) + 2 * 4);
        assert_eq!(
            b4_fp4,
            2 * 4 * (1152 + 72 + 1 + 36 + 1 + 1152 + 72 + 1) + 2 * 4
        );
        std::fs::remove_dir_all(s4_dir).expect("cleaning up");

        // NVFP4 LM head replaces FP8 LM head copy (never keeps both).
        let c = config();
        let fp8_head = quantized_copy_bytes(
            &c,
            WeightFormat::Fp8,
            OutputProjection::Mxfp8,
            LmHeadFormat::Fp8,
            true,
            false,
        );
        let nvfp4_head = quantized_copy_bytes(
            &c,
            WeightFormat::Fp8,
            OutputProjection::Mxfp8,
            LmHeadFormat::Nvfp4,
            true,
            false,
        );
        assert_eq!(
            fp8_head - nvfp4_head,
            fp8_matrix(c.vocab_size, c.hidden_size) - nvfp4_matrix(c.vocab_size, c.hidden_size)
        );
        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    fn dflash2_drafters_keep_rings_and_dflash_drafters_global_caches() {
        let hidden = 16;
        let dir = checkpoint(
            "dflash",
            &[
                ("fc.weight", Dtype::BF16, &[hidden, 5 * hidden]),
                ("layers.0.input_layernorm.weight", Dtype::BF16, &[hidden]),
                ("layers.1.input_layernorm.weight", Dtype::BF16, &[hidden]),
            ],
        );
        let config = dir.join("config.json");
        std::fs::write(&config, r#"{"architectures": ["DFlash2DraftModel"]}"#).expect("writing");
        let d = dflash_shape(&dir, hidden).expect("a DFlash 2 shape");
        assert_eq!((d.taps, d.layers, d.global_layers), (5, 2, 0));
        std::fs::write(&config, r#"{"architectures": ["DFlashDraftModel"]}"#).expect("writing");
        let d = dflash_shape(&dir, hidden).expect("a DFlash shape");
        assert_eq!((d.taps, d.layers, d.global_layers), (5, 2, 2));
        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    fn vision_adds_the_tower_and_the_rows_of_one_chunk_and_two_images() {
        assert_eq!(max_image_tokens(40, 1920 * 1080), 37 * 37);
        assert_eq!(max_image_tokens(40, 1600), 4);
        let dir = checkpoint("vision", &[("model.llm.norm.weight", Dtype::BF16, &[25])]);
        let checkpoint = Checkpoint::open(&dir).expect("opening");
        let c = config();
        let plan = |vision| {
            Planner::new(&PlanInputs {
                config: &c,
                checkpoint: &checkpoint,
                weights: WeightFormat::Fp8,
                output: OutputProjection::default(),
                lm_head: None,
                prefill_dense_fp8: false,
                block_scaled_mma: true,
                nvfp4_scales: Nvfp4ScaleFormat::E4m3,
                mxfp8_experts: Mxfp8ExpertFormat::Mxfp8,
                offload_experts: 0,
                kv: KvFormat::Fp8,
                draft: DraftChoice::None,
                prefill_chunk: 2048,
                streams: 1,
                pooled: false,
                prefix_entries: 0,
                sms: 170,
                vision,
            })
            .expect("a plan")
            .plan(4096)
        };
        let off = plan(None);
        let on = plan(Some(VisionInputs {
            format: VisionFormat::Bf16,
            max_image_tokens: 100,
            patches_per_token: 4,
        }));
        assert_eq!(off.vision, 0);
        assert_eq!(on.total() - off.total(), on.vision);
        assert_eq!(
            on.vision,
            vision_bytes(VisionFormat::Bf16, 400) + (2048 + 100) * 2304 * 2
        );
        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    fn pool_pages_follow_each_caches_format() {
        let dir = checkpoint("pool", &[("model.llm.norm.weight", Dtype::BF16, &[25])]);
        let checkpoint = Checkpoint::open(&dir).expect("opening");
        let c = config();
        let pool = |kv| {
            Planner::new(&PlanInputs {
                config: &c,
                checkpoint: &checkpoint,
                weights: WeightFormat::Fp8,
                output: OutputProjection::default(),
                lm_head: None,
                prefill_dense_fp8: false,
                block_scaled_mma: true,
                nvfp4_scales: Nvfp4ScaleFormat::E4m3,
                mxfp8_experts: Mxfp8ExpertFormat::Mxfp8,
                offload_experts: 0,
                kv,
                draft: DraftChoice::None,
                prefill_chunk: 2048,
                streams: 1,
                pooled: true,
                prefix_entries: 0,
                sms: 170,
                vision: None,
            })
            .expect("a plan")
        };
        let mib = 1 << 20;
        // 8 global caches of keys and values, then one sequence's rings (prefix-cache
        // local states live in host RAM): 40 FP8 rings of 1 MiB keys and 1 MiB values,
        // and BF16 rings of a page per buffer.
        let rings = pool(KvFormat::Fp8).plan(0).kv;
        assert_eq!(rings, 80 * mib);
        assert_eq!(pool(KvFormat::Bf16).plan(0).kv, 160 * mib);
        // FP8: 1,024 bytes per position, 2 MiB per buffer and chunk of 2,048 positions.
        assert_eq!(pool(KvFormat::Fp8).plan(4096).kv - rings, 16 * 4 * mib);
        // NVFP4: 576 bytes per position and buffer; 4,096 positions take 2.25 MiB, 2 pages
        // of each buffer, 6,144 take 3.375 MiB, 2 pages, not 3.
        assert_eq!(pool(KvFormat::Nvfp4).plan(4096).kv - rings, 16 * 4 * mib);
        assert_eq!(pool(KvFormat::Nvfp4).plan(6144).kv - rings, 16 * 4 * mib);
        // Mixed: 4 FP8 buffers of 3 chunks, 12 NVFP4 buffers in 2 pages each.
        assert_eq!(
            pool(KvFormat::Mixed).plan(6144).kv - rings,
            (4 * 6 + 12 * 4) * mib
        );
        // NVFP4-all: 40 packed NVFP4 rings of 1.125 MiB each coalesce into one 23-page
        // (46 MiB) RingSlab per stream, taking 46 MiB instead of 80 MiB.
        let nvfp4_all_rings = 23 * 2 * mib;
        assert_eq!(pool(KvFormat::Nvfp4All).plan(0).kv, nvfp4_all_rings);
        assert_eq!(
            pool(KvFormat::Nvfp4All).plan(4096).kv - nvfp4_all_rings,
            16 * 4 * mib
        );
        assert_eq!(
            pool(KvFormat::Nvfp4All).plan(6144).kv - nvfp4_all_rings,
            16 * 4 * mib
        );
        assert_eq!(pool(KvFormat::Nvfp4All).bytes_per_position(), 9 << 10);
        assert_eq!(pool(KvFormat::Nvfp4).bytes_per_position(), 9 << 10);
        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    fn prefill_scratch_grows_with_the_chunk() {
        let c = config();
        let small = rows_scratch(&c, 8, 170, false);
        let large = rows_scratch(&c, 2048, 170, false);
        // With the consolidated phase-aliased arena and BF16 non-invariant prefill states
        // (blocks+bank_normed persistent in BF16, bank aliasing blocks[3], dense/partials/router/
        // quantized in Region B), prefill scratch grows by ~80-115 KB/row.
        let per_row = (large - small) / 2040;
        assert!((75_000..120_000).contains(&per_row), "{per_row}");
    }

    #[test]
    fn invariant_scratch_omits_f32_head_capped() {
        let c = config();
        // Verify (8 rows) + batch (32 rows) + batch_verify (256 rows) no longer allocate
        // F32 head_capped or prefill-only attention partials / MoE grouping buffers.
        let old_head =
            |rows: usize| rows.max(HEAD_ROWS) * (c.vocab_size * 2 + c.unpadded_vocab_size * 4);
        let new_head = |rows: usize| rows * c.vocab_size * 2;
        let saved: usize = [8usize, 32, 256]
            .into_iter()
            .map(|r| old_head(r) - new_head(r))
            .sum();
        assert!(saved > 250_000_000, "expected >250 MB saved, got {saved}");
        // Invariant scratch is strictly smaller than full prefill scratch at the same rows
        // (no 16+ MiB flash attention partials or quantized MoE buffers).
        let inv8 = invariant_rows_scratch(&c, 8, 170);
        let pre8 = rows_scratch(&c, 8, 170, false);
        assert!(inv8 < pre8, "inv8={inv8} should be < pre8={pre8}");
    }

    #[test]
    fn batch_seq_bucketing_covers_all_sizes_without_misses() {
        assert_eq!(batch_seq_buckets(0), Vec::<usize>::new());
        assert_eq!(batch_spec_graph_shapes(0), Vec::<(usize, usize)>::new());

        for max_seqs in [1, 2, 3, 4, 5, 8, 9, 10, 12, 16, 17, 20, 24, 32] {
            let buckets = batch_seq_buckets(max_seqs);
            assert!(buckets.windows(2).all(|w| w[0] < w[1]), "{buckets:?}");
            assert_eq!(buckets.first().copied(), Some(1));
            assert_eq!(buckets.last().copied(), Some(max_seqs));
            // Every live seqs in 1..=max_seqs maps into the pre-captured bucket set.
            for seqs in 1..=max_seqs {
                let padded = batch_seq_bucket(seqs, max_seqs);
                assert!(padded >= seqs && padded <= max_seqs);
                // Step 1 for 1..=8 (0 dummy), step 2 for 9..=32 (at most 1 dummy slot).
                assert!(
                    padded - seqs <= usize::from(seqs > 8),
                    "seqs={seqs} padded to {padded}"
                );
                assert!(
                    buckets.contains(&padded),
                    "seqs={seqs} (max={max_seqs}) mapped to {padded}, not in {buckets:?}"
                );
            }
            let shapes = batch_spec_graph_shapes(max_seqs);
            for seqs in 1..=max_seqs {
                let padded = batch_seq_bucket(seqs, max_seqs);
                for w in BATCH_SPEC_WIDTHS {
                    if padded * w <= BATCH_VERIFY_MAX_ROWS {
                        assert!(
                            shapes.contains(&(padded, w)),
                            "missing shape ({padded}, {w}) for seqs={seqs} max={max_seqs}"
                        );
                    }
                }
            }
        }
        // C=16: 12 tight buckets x 4 widths = 48 verify shapes for all seqs 1..=16.
        assert_eq!(
            batch_seq_buckets(16),
            vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]
        );
        assert_eq!(batch_spec_graph_shapes(16).len(), 48);
        // C=32: 20 tight buckets x 4 widths = 80 verify shapes for all seqs 1..=32.
        assert_eq!(
            batch_seq_buckets(32),
            vec![
                1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32
            ]
        );
        assert_eq!(batch_spec_graph_shapes(32).len(), 80);
    }

    #[test]
    fn ring_slab_coalesces_all_sliding_rings_without_extra_pages() {
        let mib = 1 << 20;
        // 40 FP8 sliding rings of 1 MiB K + 1 MiB V = 80 MiB = 40 pages in one slab.
        let fp8 = RingSlabLayout::new(40, mib, KV_PAGE_BYTES);
        assert_eq!(fp8.ring_stride, 2 * mib);
        assert_eq!(fp8.total_bytes, 80 * mib);
        assert_eq!(fp8.pages, 40);
        assert_eq!(fp8.ring_offsets(0), (0, mib));
        assert_eq!(fp8.ring_offsets(39), (78 * mib, 79 * mib));

        // 40 BF16 sliding rings of 2 MiB K + 2 MiB V = 160 MiB = 80 pages in one slab.
        let bf16 = RingSlabLayout::new(40, 2 * mib, KV_PAGE_BYTES);
        assert_eq!(bf16.ring_stride, 4 * mib);
        assert_eq!(bf16.total_bytes, 160 * mib);
        assert_eq!(bf16.pages, 80);
        assert_eq!(bf16.ring_offsets(1), (4 * mib, 6 * mib));

        // 40 NVFP4 sliding rings of 576 KiB K + 576 KiB V = 45 MiB = 23 pages in one slab.
        let nvfp4_buf = 1024 * KvFormat::Nvfp4All.sliding_format().row_bytes(1024);
        let nvfp4 = RingSlabLayout::new(40, nvfp4_buf, KV_PAGE_BYTES);
        assert_eq!(nvfp4.ring_stride, 2 * nvfp4_buf);
        assert_eq!(nvfp4.pages, 23);

        // Empty slab takes zero bytes and zero pages.
        let empty = RingSlabLayout::new(0, mib, KV_PAGE_BYTES);
        assert_eq!((empty.total_bytes, empty.pages), (0, 0));
    }

    #[test]
    fn shortlist_capacity_is_stable_and_capped() {
        let vocab = 200_000;
        let ranked = SHORTLIST_ROWS + (vocab - FIRST_SPECIAL);
        let cap = shortlist_capacity(ranked, vocab);
        assert_eq!(cap, ranked + SHORTLIST_CONTEXT_ROWS);
        assert!(cap < vocab);
        // Small vocabularies clamp cleanly to `vocab`.
        assert_eq!(shortlist_capacity(100, 128), 128);
        assert_eq!(shortlist_capacity(128, 128), 128);
    }

    #[test]
    fn mxfp8_output_and_batch_dense_scratch_match_shapes() {
        let c = config();
        // 24 layers x 2304 x (3072 + 96) = 175,177,728 bytes (~167 MiB).
        assert_eq!(mxfp8_output_bytes(&c), 24 * 2304 * (3072 + 96));
        // Below BATCH_FP8_DENSE_MIN_ROWS, no MXFP8 dense scratch is added.
        let below = invariant_scratch(&c, BATCH_FP8_DENSE_MIN_ROWS - 1);
        let at = invariant_scratch(&c, BATCH_FP8_DENSE_MIN_ROWS);
        let dense = BATCH_FP8_DENSE_MIN_ROWS * (3 * c.hidden_size)
            + (BATCH_FP8_DENSE_MIN_ROWS * 3 * c.hidden_size) / 32;
        assert!(at - below > dense);
    }

    #[test]
    fn pooled_multi_stream_capacity_scales_past_model_max_length() {
        let dir = checkpoint(
            "pool-multi",
            &[("model.llm.norm.weight", Dtype::BF16, &[25])],
        );
        let checkpoint = Checkpoint::open(&dir).expect("opening");
        let c = config();
        let make = |streams, pooled, kv, draft| {
            Planner::new(&PlanInputs {
                config: &c,
                checkpoint: &checkpoint,
                weights: WeightFormat::Fp8,
                output: OutputProjection::default(),
                lm_head: None,
                prefill_dense_fp8: false,
                block_scaled_mma: true,
                nvfp4_scales: Nvfp4ScaleFormat::E4m3,
                mxfp8_experts: Mxfp8ExpertFormat::Mxfp8,
                offload_experts: 0,
                kv,
                draft,
                prefill_chunk: 2048,
                streams,
                pooled,
                prefix_entries: 0,
                sms: 188,
                vision: None,
            })
            .expect("a plan")
        };

        let budget_96g = 94usize << 30;
        let single_pooled = make(1, true, KvFormat::Fp8, DraftChoice::None);
        assert_eq!(single_pooled.max_positions(), 1 << 20);
        assert_eq!(single_pooled.max_pool_positions(), 1 << 20);
        assert_eq!(single_pooled.max_capacity(budget_96g), Some(1 << 20));

        // 2 pooled streams can use up to 2 * model_max_length, fitting in 94 GiB FP8.
        let two_pooled = make(2, true, KvFormat::Fp8, DraftChoice::None);
        assert_eq!(two_pooled.max_positions(), 1 << 20);
        assert_eq!(two_pooled.max_pool_positions(), 2 << 20);
        assert_eq!(two_pooled.max_capacity(budget_96g), Some(2 << 20));

        // 32 pooled streams scale to fill the 94 GiB budget well past 1M positions.
        let many_pooled = make(32, true, KvFormat::Fp8, DraftChoice::None);
        assert_eq!(many_pooled.max_pool_positions(), 32 << 20);
        let cap32 = many_pooled.max_capacity(budget_96g).expect("fits");
        assert!(cap32 > (4 << 20), "expected >4M FP8 positions, got {cap32}");
        assert_eq!(cap32 % CAPACITY_STEP, 0);
        assert!(many_pooled.plan(cap32).total() <= budget_96g);
        assert!(many_pooled.plan(cap32 + CAPACITY_STEP).total() > budget_96g);

        // NVFP4 pooled streams reach >8M positions on a 94 GiB budget.
        let nvfp4_pooled = make(32, true, KvFormat::Nvfp4, DraftChoice::None);
        let cap_nvfp4 = nvfp4_pooled.max_capacity(budget_96g).expect("fits");
        assert!(
            cap_nvfp4 > (8 << 20),
            "expected >8M NVFP4 positions, got {cap_nvfp4}"
        );
        assert!(nvfp4_pooled.plan(cap_nvfp4).total() <= budget_96g);
        assert!(nvfp4_pooled.plan(cap_nvfp4 + CAPACITY_STEP).total() > budget_96g);

        // Unpooled multi-stream stays capped at model_max_length per stream.
        let unpooled = make(4, false, KvFormat::Fp8, DraftChoice::None);
        assert_eq!(unpooled.max_pool_positions(), 1 << 20);
        assert_eq!(unpooled.max_capacity(usize::MAX / 2), Some(1 << 20));

        // Draft global KV in a pooled multi-stream plan caps at max_positions + DRAFT_STEPS + 1.
        let draft_planner = Planner {
            fixed: Plan {
                streams: 4,
                pooled: true,
                weights: 16 << 30,
                runtime: RUNTIME_BYTES,
                ..Plan::default()
            },
            kv_per_position: 16 << 10,
            draft_kv_per_position: 2 << 10,
            max_positions: 1 << 20,
            pool: Some(PoolShape {
                target_rows: vec![1024; 16],
                draft_rows: vec![1024; 2],
                rings: 320 << 20,
            }),
        };
        let at_1m = draft_planner.plan(1 << 20).kv;
        let at_2m = draft_planner.plan(2 << 20).kv;
        // Going from 1M to 2M adds only 1M target positions (16 GiB), not draft KV.
        assert_eq!(at_2m - at_1m, 16 << 30);

        std::fs::remove_dir_all(dir).expect("cleaning up");
    }

    #[test]
    fn decode_premap_target_batches_chunks_and_caps_at_final_position() {
        // Prompt 1900 + max_tokens 512 => final 2421; 2 chunks ahead from 1900 caps at 4096.
        assert_eq!(decode_premap_target(1900, 2421, POOL_CHUNK, 2), 4096);
        // Short request prompt 200 + max_tokens 256 => final 465; maps just 1 chunk (2048).
        assert_eq!(decode_premap_target(200, 465, POOL_CHUNK, 2), 2048);
        // Long request prompt 1000 + max_tokens 16384 => pre-maps 2 chunks ahead (6144).
        assert_eq!(decode_premap_target(1000, 17384, POOL_CHUNK, 2), 6144);
    }

    #[test]
    fn offload_expert_layer_order_prioritizes_non_looped_postlude_then_prelude() {
        let c = config();
        let order = offload_expert_layer_order(&c);
        assert_eq!(
            order,
            vec![
                23, 22, 21, 20, 19, 18, 0, 1, 2, 3, 4, 5, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7,
                6
            ]
        );
        // Zero offload keeps every expert on GPU.
        for layer in 0..c.num_hidden_layers {
            assert_eq!(offload_layer_cold_experts(&c, layer, 0), 0);
            assert!(!is_expert_layer_offloaded(&c, layer, 0));
        }
        // Every offload count 0..=24 matches exact total budget N * 128 and keeps looped core
        // untouched through N = 12.
        for n in 1..=c.num_hidden_layers {
            let cold: Vec<usize> = (0..c.num_hidden_layers)
                .map(|l| offload_layer_cold_experts(&c, l, n))
                .collect();
            let sum: usize = cold.iter().sum();
            assert_eq!(sum, n * c.n_routed_experts, "n={n}: {cold:?}");
            assert!(cold.iter().all(|&x| x <= c.n_routed_experts));
            if n <= 12 {
                // Core layers 6..18 stay 100% resident until non-looped layers are full.
                for (l, &x) in cold.iter().enumerate().take(18).skip(6) {
                    assert_eq!(x, 0, "n={n} core layer {l} should have 0 cold experts");
                }
            }
            if n <= 9 {
                // Phase 1 keeps at least 25% (32) ultra-hot experts in VRAM on every non-looped
                // layer.
                for l in (0..6).chain(18..24) {
                    assert!(
                        cold[l] <= 96,
                        "n={n} non-looped layer {l} exceeded 96 cold experts ({})",
                        cold[l]
                    );
                }
            }
        }
        // At N=4 (512 cold experts): postlude gets ~2:1 share (~342 -> 57 each) vs prelude
        // (~170 -> 29/28 each), keeping 71 hot experts on postlude and 99-100 on prelude.
        let post4: usize = (18..24).map(|l| offload_layer_cold_experts(&c, l, 4)).sum();
        let pre4: usize = (0..6).map(|l| offload_layer_cold_experts(&c, l, 4)).sum();
        assert_eq!(post4 + pre4, 4 * 128);
        assert!(post4 > pre4);
        assert!(is_expert_layer_offloaded(&c, 23, 1));
        assert!(is_expert_layer_offloaded(&c, 20, 4));
        assert!(!is_expert_layer_offloaded(&c, 6, 12));
        assert!(is_expert_layer_offloaded(&c, 17, 13));
    }
}
