//! Attention scratch buffers, decode step descriptors, and KV rounding settings.

use std::sync::Arc;

use anyhow::ensure;
use cudarc::driver::{CudaSlice, CudaStream, sys::CUdevice_attribute};
use half::bf16;
use siphon::KvQuant;

use super::{
    HEAD_DIM, HEADS, KV_HEADS, KV_ROW, MAX_PREFILL_ROWS, MAX_WIDE_SPLITS, PREFILL_SLOT, ROWS_MAX,
    ROWS_PARTS, prefill_blocks,
};
use crate::{
    gpu::{ArenaBuf, ArenaSlice},
    ops::{norm::KvConvWeights, spec::BATCH_VERIFY_MAX_ROWS},
};

/// Per-split partial results of [`super::Attention::decode_attention`] and the per-KV-head
/// counts of finished splits, reused across calls and layers.
///
/// The kernel returns every count to zero, so calls must not overlap.
#[derive(Debug)]
pub struct AttentionScratch {
    pub(super) out: CudaSlice<f32>,
    pub(super) max: CudaSlice<f32>,
    pub(super) sum: CudaSlice<f32>,
    pub(super) counters: CudaSlice<u32>,
}

impl AttentionScratch {
    /// Allocates partials and counters for one decode query.
    ///
    /// # Errors
    ///
    /// Returns an error if allocating CUDA scratch fails.
    pub fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        let rows = HEADS * MAX_WIDE_SPLITS;
        Ok(Self {
            out: stream.alloc_zeros(rows * HEAD_DIM)?,
            max: stream.alloc_zeros(rows)?,
            sum: stream.alloc_zeros(rows)?,
            counters: stream.alloc_zeros(KV_HEADS)?,
        })
    }
}

/// What [`super::Attention::decode_step`] reads and writes besides the cache, the position
/// and the scratch.
pub struct DecodeStep<'a> {
    /// Key and value projections, BF16 `[1024]`.
    pub k_raw: &'a CudaSlice<bf16>,
    /// Raw value projection, BF16 `[1024]`.
    pub v_raw: &'a CudaSlice<bf16>,
    /// Key and value convolution weights for this visit.
    pub conv: KvConvWeights<'a>,
    /// Conv states, F32 `[3, 1024]`.
    pub k_state: &'a mut CudaSlice<f32>,
    /// Value convolution history, F32 `[3, 1024]`, updated in place.
    pub v_state: &'a mut CudaSlice<f32>,
    /// Query projection `[24 * 128]` and relative-position projection `[24 * 16]`, with
    /// their L2-clip scales of the same shapes.
    pub q_raw: &'a CudaSlice<bf16>,
    /// Query L2-clip scale, BF16 `[24 * 128]`.
    pub q_scale: &'a CudaSlice<bf16>,
    /// Relative-position projection, BF16 `[24 * 16]`.
    pub r_raw: &'a CudaSlice<bf16>,
    /// Relative-position L2-clip scale, BF16 `[24 * 16]`.
    pub r_scale: &'a CudaSlice<bf16>,
    /// The relative bias table `[16, extent]`.
    pub table: &'a CudaSlice<bf16>,
    /// Sink logits `[24]` and output gate projection `[24 * 128]`.
    pub sinks: &'a CudaSlice<bf16>,
    /// Output gate projection, BF16 `[24 * 128]`.
    pub gate: &'a CudaSlice<bf16>,
    /// For full attention, alpha and n_floor of the query log scaling.
    pub log_scale: Option<(f32, f32)>,
    /// L2 clipping threshold for query and key heads.
    pub qk_threshold: f32,
    /// L2 clipping threshold for relative-position heads.
    pub rel_threshold: f32,
    /// Epsilon for value-head RMS normalization.
    pub eps: f32,
    /// Receives the gated attention output `[24 * 128]`.
    pub out: &'a mut CudaSlice<bf16>,
    /// Fewest cache slots per split, [`super::MIN_SPLIT_SLOTS`] or
    /// [`super::ONE_TILE_SPLIT_SLOTS`]. The summation order depends on it.
    pub min_split_slots: usize,
    /// Whether global NVFP4 / NVFP4-G32 caches above [`super::WIDE_MIN_CAPACITY`] should
    /// dispatch to the contiguous all-8-head wide kernel (`decode_step_fp4[_g32]_wide` +
    /// combiner) instead of the single-launch short-context kernel.
    pub prefer_wide: bool,
}

/// Partial results of [`super::Attention::prefill_attention`], the counts of finished
/// segments per unit of rows, and the decode scratch of a single-row call, reused across
/// calls and layers.
///
/// The kernel runs one block per SM. Each block stores at most two partial segments, so the
/// partial buffer holds two output slots per SM, 22 MB on an RTX 5090,
/// whatever the chunk size. The kernel returns every count to zero, so calls must not
/// overlap.
#[derive(Debug)]
pub struct PrefillScratch {
    pub(super) partials: ArenaBuf<f32>,
    pub(super) counters: CudaSlice<u32>,
    /// `[max_rows, KV_ROW]` E4M3 staging pair for sliding-window FP8 prefill
    /// (`kv_pack_fp8_rows` + `input_keys == 2`), avoiding repeated per-Q-block
    /// BF16->E4M3 conversion inside `prefill_attention_fp8_mma`.
    pub(super) kv_fp8_in: (CudaSlice<u8>, CudaSlice<u8>),
    /// Blocks per launch, the device's SM count.
    pub(super) blocks: usize,
    /// Most rows per call.
    pub(super) max_rows: usize,
    /// Scratch of the decode kernel, which serves single rows.
    pub(super) decode: AttentionScratch,
}

impl PrefillScratch {
    /// Scratch for chunks of up to `max_rows` rows.
    pub fn new(stream: &Arc<CudaStream>, max_rows: usize) -> anyhow::Result<Self> {
        ensure!(
            (1..=MAX_PREFILL_ROWS).contains(&max_rows),
            "prefill takes 1 to {MAX_PREFILL_ROWS} rows, not {max_rows}"
        );
        let blocks = Self::sm_count(stream)?;
        let partials = ArenaBuf::Owned(stream.alloc_zeros(2 * blocks * PREFILL_SLOT)?);
        Self::with_partials(stream, max_rows, blocks, partials)
    }

    /// Number of SMs (launch blocks) on `stream`'s device.
    pub(crate) fn sm_count(stream: &Arc<CudaStream>) -> anyhow::Result<usize> {
        Ok(usize::try_from(stream.context().attribute(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)?)
    }

    /// Creates arena-backed prefill attention scratch from a pre-carved partials slice
    /// (`2 * blocks * PREFILL_SLOT` F32 elements).
    pub(crate) fn from_arena(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        blocks: usize,
        partials: ArenaSlice<f32>,
    ) -> anyhow::Result<Self> {
        ensure!(
            (1..=MAX_PREFILL_ROWS).contains(&max_rows),
            "prefill takes 1 to {MAX_PREFILL_ROWS} rows, not {max_rows}"
        );
        ensure!(
            partials.len() == 2 * blocks * PREFILL_SLOT,
            "prefill attention partials len {} != {}",
            partials.len(),
            2 * blocks * PREFILL_SLOT
        );
        Self::with_partials(stream, max_rows, blocks, ArenaBuf::Arena(partials))
    }

    fn with_partials(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        blocks: usize,
        partials: ArenaBuf<f32>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            partials,
            counters: stream.alloc_zeros(prefill_blocks(max_rows) * KV_HEADS)?,
            kv_fp8_in: (
                stream.alloc_zeros(max_rows * KV_ROW)?,
                stream.alloc_zeros(max_rows * KV_ROW)?,
            ),
            blocks,
            max_rows,
            decode: AttentionScratch::new(stream)?,
        })
    }
}

/// A 4-bit rounding of the global caches' keys and values, applied before they are stored,
/// to measure its cost in quality. The caches stay BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRounding {
    /// Four-bit rounding format simulated in the BF16 buffers.
    pub quant: KvQuant,
    /// Rounds each head in the Hadamard basis (see `kv_round_bf16`).
    pub rotate: bool,
    /// The visits whose writes are rounded, one bit per visit index.
    pub visits: u64,
    /// Keeps the newest positions, at least this many, rounded to E4M3 only and rounds them
    /// to 4 bits as they age, before each prefill chunk (prefill only; 0 for none).
    pub recent: usize,
    /// Rounds aged keys with one scale per channel and group of positions, as KIVI does,
    /// instead of per token. Needs `recent`.
    pub keys_per_channel: bool,
}

impl Default for KvRounding {
    fn default() -> Self {
        Self {
            quant: KvQuant::None,
            rotate: false,
            visits: u64::MAX,
            recent: 0,
            keys_per_channel: false,
        }
    }
}

impl KvRounding {
    /// Whether visit `visit`'s keys and values are rounded.
    #[must_use]
    pub fn applies(&self, visit: usize) -> bool {
        self.quant != KvQuant::None && visit < 64 && (self.visits >> visit) & 1 == 1
    }

    /// The kernel's mode for aged rows: the 4-bit format.
    pub(super) fn mode(self) -> i32 {
        match self.quant {
            KvQuant::None => 0,
            KvQuant::Nvfp4 => 1,
            KvQuant::Q4_0 => 2,
            KvQuant::Nvfp4G32 => 4,
        }
    }

    /// The kernel's mode for rows as they are written: E4M3 while they are recent, the
    /// 4-bit format otherwise.
    pub(super) fn write_mode(self) -> i32 {
        if self.recent > 0 { 3 } else { self.mode() }
    }

    /// Rows per group of [`Self::keys_per_channel`].
    #[must_use]
    pub fn channel_rows(self) -> usize {
        if self.quant == KvQuant::Nvfp4 { 16 } else { 32 }
    }
}

/// The partials of [`super::Attention::attention_rows`] and
/// [`super::Attention::attention_batch`]: per query row of up to 8 x 24, one output, max and
/// sum per block of its KV head. The counters, two per KV head and batch row, count the
/// finished blocks and combiners, and return to zero at the end of every call.
#[derive(Debug)]
pub struct RowsAttentionScratch {
    /// Rows the partials and counters serve.
    pub(super) rows: usize,
    pub(super) out: CudaSlice<f32>,
    pub(super) max: CudaSlice<f32>,
    pub(super) sum: CudaSlice<f32>,
    pub(super) counters: CudaSlice<u32>,
}

impl RowsAttentionScratch {
    /// Partials and counters for calls of up to `rows` rows: at least [`ROWS_MAX`] for
    /// [`super::Attention::attention_rows`], up to [`BATCH_VERIFY_MAX_ROWS`] for
    /// [`super::Attention::attention_batch`].
    pub fn new(stream: &Arc<CudaStream>, rows: usize) -> anyhow::Result<Self> {
        ensure!(
            (1..=BATCH_VERIFY_MAX_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {BATCH_VERIFY_MAX_ROWS}"
        );
        let rows = rows.max(ROWS_MAX);
        let queries = rows * HEADS * ROWS_PARTS;
        Ok(Self {
            rows,
            out: stream.alloc_zeros(queries * HEAD_DIM)?,
            max: stream.alloc_zeros(queries)?,
            sum: stream.alloc_zeros(queries)?,
            counters: stream.alloc_zeros(2 * KV_HEADS * rows)?,
        })
    }
}
