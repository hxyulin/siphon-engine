//! Decode, prefill, and multi-row attention with relative bias, sinks and KV caches
//! (`src/ops/attention/attention_{decode,prefill,rows}.cu`).
//!
//! Every Inkling layer has 24 query heads, 8 KV heads of width 128 and 16-wide relative
//! states. A decode step for one layer is:
//!
//! 1. [`Attention::relative_bias`] turns the relative states into the bias table row of each
//!    head.
//! 2. [`Attention::append`] writes the token's key and value into the layer's [`KvCache`].
//! 3. [`Attention::decode_attention`] attends from the token's query over the cache.
//!
//! [`Attention::decode_step`] runs a layer's whole decode step from its projections in one
//! launch: the post-processing of `Norm::attention_post`, steps 1 to 3, and the output gate.
//!
//! [`Attention::prefill_attention`] does steps 2 and 3 for a chunk of up to
//! [`MAX_PREFILL_ROWS`] consecutive tokens with tensor cores, after
//! [`Attention::relative_bias_rows`] has done step 1 for all of them.
//!
//! Append and attention read the token's position from a one-element device buffer, so a
//! captured CUDA graph can replay them at any position. The caller tracks the position on
//! the host and checks [`KvCache::holds`] before each token.
//!
//! A global cache stores BF16 or, with [`KvFormat::Fp8`], E4M3 keys and values. Each cache
//! picks its kernels when they are launched, so a captured graph holds the variant of each
//! cache and nothing branches when it replays.

mod kv_cache;
mod scratch;

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    LaunchConfig, PushKernelArg as _,
    sys::{CUdevice_attribute, CUfunction_attribute},
};
use half::bf16;

pub use kv_cache::{KvCache, KvData, RingSlab};
pub use scratch::{AttentionScratch, DecodeStep, KvRounding, PrefillScratch, RowsAttentionScratch};
pub use siphon::{KvFormat, KvQuant};

use crate::{
    gpu::{DeviceIn, DeviceOut, KernelArgs, cubin, load_module},
    ops::{
        Products, check_len,
        norm::KvConvWeights,
        spec::{BATCH_STATE_WORDS, BatchRows, PACKED_SLICE_WORDS, PackedRows},
    },
};

/// Query heads.
pub const HEADS: usize = 24;
/// Key and value heads.
pub const KV_HEADS: usize = 8;
/// Width of one query, key or value head.
pub const HEAD_DIM: usize = 128;
/// Width of one head of relative states.
pub const REL_DIM: usize = 16;
/// `HEAD_DIM^-0.5`, the softmax scale, rounded to F32 as MLX passes it.
const SCALE: f32 = 0.088_388_346;
/// Conv taps of the key and value convolutions.
const CONV_TAPS: usize = 4;
/// Keys per cache slot row: one token's `[KV_HEADS, HEAD_DIM]`.
const KV_ROW: usize = KV_HEADS * HEAD_DIM;
/// Split rows the partial buffers hold per query head, `kMaxSplits` in the kernel.
const MAX_SPLITS: usize = 64;
/// Split rows for the all-8-KV-heads contiguous NVFP4 decode kernel (`kMaxWideSplits`).
const MAX_WIDE_SPLITS: usize = 256;
/// Splits of a large cache: 8 KV heads times 40 splits is 320 blocks, two per SM on an
/// RTX 5090's 170 SMs, so one wave covers the cache.
const SPLITS: usize = 40;
/// Fewest cache slots per split by default, two 32-key tiles, so that small caches use
/// fewer blocks. [`DecodeStep::min_split_slots`] can lower it to [`ONE_TILE_SPLIT_SLOTS`].
pub const MIN_SPLIT_SLOTS: usize = 64;
/// Fewest cache slots per split of one 32-key tile: a full 1024-slot window then takes 32
/// splits of one tile each.
pub const ONE_TILE_SPLIT_SLOTS: usize = 32;
/// Threads per decode attention block.
const DECODE_BLOCK: u32 = 128;
/// Threads per all-8-KV-heads contiguous NVFP4 decode block (`kWideThreads`).
const DECODE_WIDE_BLOCK: u32 = 256;
/// Tile size (slots) of the all-8-KV-heads contiguous NVFP4 decode kernel (`kWideTile`).
const WIDE_TILE_SLOTS: usize = 32;
/// Dynamic shared memory of `decode_step_fp4_wide` and `decode_step_fp4_g32_wide`
/// (`sizeof(DecodeWideShared<F>)` with 32-key double-buffered tiles).
const WIDE_SHARED_BYTES: [u32; 2] = [80_512, 76_352];
/// Minimum global cache capacity at which NVFP4 / NVFP4-G32 can dispatch to the wide kernel.
pub const WIDE_MIN_CAPACITY: usize = 4096;
/// Minimum decode position at which `Model` switches NVFP4 / NVFP4-G32 global caches to the
/// all-8-head contiguous streaming kernel (`decode_step_fp4[_g32]_wide` + `decode_combine_wide`).
/// Below this threshold, the single-launch `decode_step_fp4[_g32]` avoids the combiner launch
/// and full-SM grid overhead.
pub const WIDE_MIN_POSITION: usize = if cfg!(sm89) { 32_768 } else { 65_536 };
/// Threads per block of the relative-bias kernel.
const BIAS_BLOCK: u32 = 256;
/// Most rows one [`Attention::prefill_attention`] call takes, `kPrefillMaxBlocks` blocks of
/// rows in the kernel.
pub const MAX_PREFILL_ROWS: usize = 4096;
/// Rows of (query row, head) pairs per prefill block: 8 warps of 16.
const PREFILL_BLOCK_ROWS: usize = 128;
/// Threads per prefill block.
const PREFILL_BLOCK: u32 = 256;
/// Threads per Blackwell warp-specialized prefill block (8 consumer + 4 producer warps).
const PREFILL_WS_BLOCK: u32 = 384;
/// Dynamic shared memory of a prefill block, checked against the kernel's layout by
/// `static_assert`s in `attention_prefill.cu`. One block fits on an SM.
const PREFILL_SHARED_BYTES: u32 = 84_432;
/// Dynamic shared memory of a warp-specialized prefill block (4-stage FP4 or 3-stage FP8
/// K/VT ring on `sm_120a`; 3-stage E4M3 K/VT ring plus 2-stage raw K/V staging on `sm_89`),
/// checked against `PrefillWsShared`'s `static_assert`s.
const PREFILL_WS_SHARED_BYTES: u32 = if cfg!(sm89) { 89_088 } else { 86_016 };
/// Maximum global `block_m` blocks across up to `BATCH_ROWS` packed slices totaling at most
/// `MAX_PREFILL_ROWS` rows (`kPrefillPackedMaxBlocks` in `attention_prefill.cu`).
pub const PREFILL_PACKED_MAX_BLOCKS: usize = 192;
/// Dynamic shared memory of a packed prefill block, checked against `PrefillPackedShared`'s
/// `static_assert`s in `attention_prefill.cu`.
const PREFILL_PACKED_SHARED_BYTES: u32 = 85_248;
/// F32 values of one prefill partial slot: 128 rows of 128 outputs, a max and a sum.
pub(crate) const PREFILL_SLOT: usize = PREFILL_BLOCK_ROWS * (HEAD_DIM + 2);
const _: () = assert!(PREFILL_SLOT == siphon::memory::PREFILL_SLOT);
/// Most rows [`Attention::attention_rows`] takes, `kRowsMax` in the kernel.
pub const ROWS_MAX: usize = 8;
/// Partials per query row of `attention_rows_*`: one from each of 32 blocks that take every
/// 32nd split of 64 slots, and one for the row's 8 nearest keys.
const ROWS_PARTS: usize = 33;
const _: () = assert!(ROWS_MAX * HEADS * ROWS_PARTS == siphon::memory::ROWS_ATTENTION_ROWS);
/// Split blocks per KV head of `attention_rows_*`, and the slots of each split.
const ROWS_SPLIT_BLOCKS: u32 = 32;
const ROWS_SPLIT_SLOTS: u32 = 64;
/// Most 8-column tiles of query rows: 3 heads x 8 rows.
const ROWS_QUERY_TILES: usize = 3;
/// Threads per block of `attention_rows_*`.
const ROWS_THREADS: u32 = 128;
/// Dynamic shared memory of `attention_rows_bf16`, `attention_rows_fp8`,
/// `attention_rows_fp4` and `attention_rows_fp4_g32`, the sizes of `RowsShared` in the kernel.
const ROWS_SHARED_BYTES: [u32; 4] = [
    32_768,
    if cfg!(sm89) { 32_768 } else { 49_152 },
    27_648,
    26_112,
];
/// Kernel symbol suffixes in [`KvData::format_idx`] order.
const FORMAT_SUFFIXES: [&str; 4] = ["bf16", "fp8", "fp4", "fp4_g32"];
/// Minimum batch sequence count at which [`BatchSplitMode::Auto`] switches from exact
/// full split-K (bit-identical to single-sequence [`Attention::attention_rows`]) to
/// adaptive SM-aware split-K. Keeps small batches (`seqs < 8`, including `B = 1..5`
/// bit-exact parity tests) bit-identical while avoiding over-splitting at `B >= 8`.
pub const BATCH_ADAPTIVE_MIN_SEQS: usize = 8;
/// Bytes of one slot of an NVFP4 key or value buffer: 8 heads of 64 bytes of E2M1 values,
/// then 8 heads of 8 E4M3 scales (`kFp4Row` in the kernel).
pub const FP4_ROW: usize = 576;
/// Bytes of one slot of a group-32 NVFP4 key or value buffer: 8 heads of 64 bytes of E2M1
/// values, then 8 heads of 4 E4M3 scales (`kFp4G32Row` in the kernel).
pub const FP4_G32_ROW: usize = 544;

/// Split-K policy for [`Attention::attention_batch`] and
/// [`Attention::attention_batch_with_mode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchSplitMode {
    /// Exact full split-K for `seqs < BATCH_ADAPTIVE_MIN_SEQS` (preserving bit-exact
    /// parity with [`Attention::attention_rows`] for small batches) and SM-aware adaptive
    /// split-K (with the fused single-block no-split fast path when `split_blocks == 1`)
    /// for `seqs >= BATCH_ADAPTIVE_MIN_SEQS`.
    ///
    /// [`Attention::load`] defaults to [`Self::Exact`] instead when
    /// `SIPHON_EXACT_BATCH_ATTN=1` is set in the environment.
    #[default]
    Auto,
    /// Always uses `slots.div_ceil(64).clamp(1, 32)` split blocks, matching
    /// [`Attention::attention_rows`] bit for bit at any batch size.
    Exact,
    /// Always uses SM-aware adaptive split-K `(2 * sms / (seqs * 8)).clamp(1, max_splits)`,
    /// dispatching to the fused single-block no-split kernel when `split_blocks == 1`.
    Adaptive,
    /// Forces a specific split count in `1..=32` (clamped to `1..=max_splits`), using the
    /// fused single-block no-split kernel when the resulting split count is `1`.
    Fixed(u32),
}

/// Exact split blocks per KV head shared by [`Attention::attention_rows`],
/// [`Attention::attention_rows_tree`], and [`BatchSplitMode::Exact`].
///
/// Caps splits so `split_blocks + 2` (splits plus the 2 recent blocks of `attention_rows`)
/// fits inside one 2-CTA/SM wave (`2 * sms`) on GPUs where `34 * 8 = 272` CTAs would spill
/// a 16-CTA tail wave (e.g. RTX 4090's 128 SMs -> `30` splits + `2` recent = `256` CTAs),
/// while staying at `32` on 170+ SM GPUs (RTX 5090 / RTX PRO 6000).
fn exact_split_blocks(sms: u32, slots: u32) -> u32 {
    let wave_cap = (2 * sms / KV_HEADS as u32).saturating_sub(2).max(1);
    let max_splits = ROWS_SPLIT_BLOCKS.min(wave_cap);
    slots.div_ceil(ROWS_SPLIT_SLOTS).clamp(1, max_splits)
}

/// Split blocks per KV head for a batched attention launch on a GPU with `sms` SMs.
///
/// Returns `1` when the fused single-block no-split kernel should run, or `2..=32` for
/// parameterized split-K.
#[must_use]
pub fn batch_split_blocks(sms: u32, seqs: usize, slots: usize, mode: BatchSplitMode) -> u32 {
    let slots = u32::try_from(slots).unwrap_or(u32::MAX);
    let max_splits = exact_split_blocks(sms, slots);
    let adaptive = || {
        let kv_heads = u32::try_from(seqs.saturating_mul(KV_HEADS)).unwrap_or(u32::MAX);
        // Target 2 blocks/SM occupancy (matching `__launch_bounds__(128, 2)` and FP8's
        // 48 KiB SMEM per block on sm_120a, or 3 blocks/SM with 32 KiB SMEM on sm_89 so
        // `splits + 1` recent fits in one wave). Floor division prevents tail-wave overflow
        // and transitions cleanly to `1` (fused single-block no-split) once
        // `seqs * 8 > sms`.
        ((2 * sms) / kv_heads.max(1)).clamp(1, max_splits)
    };
    match mode {
        BatchSplitMode::Auto => {
            if seqs < BATCH_ADAPTIVE_MIN_SEQS {
                max_splits
            } else if cfg!(sm89) && sms <= 128 {
                // On sm_89 (128 SMs), capping adaptive split-K at 2 gives exact 1.0
                // split/SM balance at B=8 (128 split + 64 recent = 192 CTAs, avoiding
                // 2.5-CTA/SM imbalance and contention with side-stream `prefetch_l2_paced`)
                // while keeping 2 splits at B=16 and fused nosplit at B>=24.
                adaptive().min(2)
            } else {
                adaptive()
            }
        }
        BatchSplitMode::Exact => max_splits,
        BatchSplitMode::Adaptive => adaptive(),
        BatchSplitMode::Fixed(n) => n.clamp(
            1,
            slots.div_ceil(ROWS_SPLIT_SLOTS).clamp(1, ROWS_SPLIT_BLOCKS),
        ),
    }
}

/// Splits of the cache slots that [`Attention::decode_attention`] launches for a cache of
/// `slots`: at most [`SPLITS`] (capped at `2 * sms / KV_HEADS` so one 2-block/SM wave covers
/// the device), or fewer so that each covers at least `min_slots`.
fn splits(sms: u32, slots: usize, min_slots: usize) -> u32 {
    let max_splits = ((2 * sms as usize) / KV_HEADS).clamp(1, SPLITS);
    let splits = slots.div_ceil(min_slots).clamp(1, max_splits);
    debug_assert!(splits <= MAX_SPLITS);
    splits as u32
}

/// Splits for the all-8-KV-heads contiguous NVFP4 decode kernel: `sms` blocks (1 CTA/SM,
/// 8 warps/SM, 2-stage pipelining), leaving headroom on every SM so `prefetch_l2_paced`
/// never stalls a block into a second wave.
fn wide_splits(sms: u32, slots: usize) -> u32 {
    let max_splits = (sms as usize).clamp(1, MAX_WIDE_SPLITS);
    let splits = slots.div_ceil(WIDE_TILE_SLOTS).clamp(1, max_splits);
    debug_assert!(splits <= MAX_WIDE_SPLITS);
    splits as u32
}

/// Prefill blocks per KV head for a chunk of `rows`.
#[must_use]
pub fn prefill_blocks(rows: usize) -> usize {
    (rows * (HEADS / KV_HEADS)).div_ceil(PREFILL_BLOCK_ROWS)
}

/// Threads per block for bulk KV append (`kv_append_rows*` and `kv_append_rows_packed*`).
const fn append_threads(format: KvFormat) -> u32 {
    match format {
        KvFormat::Nvfp4 => (KV_ROW / 16) as u32,
        KvFormat::Nvfp4G32 => (KV_ROW / 32) as u32,
        _ => (KV_ROW / 8) as u32,
    }
}

/// Width of the bias table whose `[16, extent]` or `[24, extent]` buffer has `len` elements.
fn extent(name: &str, len: usize, rows: usize) -> anyhow::Result<u32> {
    ensure!(
        len > 0 && len.is_multiple_of(rows),
        "{name} has {len} elements, not a positive multiple of {rows}"
    );
    u32::try_from(len / rows).context("bias table too wide")
}

/// Bias input to [`Attention::launch_prefill_attention`].
enum PrefillBias<'a> {
    Precomputed {
        bias: CudaView<'a, bf16>,
        extent: u32,
    },
    Fused {
        rel: CudaView<'a, bf16>,
        rel_table_t: CudaView<'a, bf16>,
        extent: u32,
    },
}

/// Tree topology and staging buffers for [`Attention::attention_rows_tree`].
struct TreeArgs<'a> {
    tree_depth: &'a CudaSlice<u32>,
    tree_attn_anc: &'a CudaSlice<i32>,
    k_stage: &'a mut CudaSlice<u8>,
    v_stage: &'a mut CudaSlice<u8>,
}

/// CUDA entry points for attention and its KV cache operations.
#[derive(Debug)]
pub struct Attention {
    relative_bias: CudaFunction,
    relative_bias_rows: CudaFunction,
    kv_append: [CudaFunction; 2],
    kv_append_rows: [CudaFunction; 4],
    kv_pack_fp8_rows: CudaFunction,
    decode: [CudaFunction; 2],
    decode_step: [CudaFunction; 4],
    decode_step_wide: [CudaFunction; 2],
    decode_combine_wide: CudaFunction,
    kv_append_rows_packed: [CudaFunction; 4],
    /// `prefill_attention_{bf16,fp8,fp4,fp4_g32}`.
    prefill: [CudaFunction; 4],
    /// `prefill_attention_{fp8,fp4,fp4_g32}_mma`.
    prefill_mma: [CudaFunction; 3],
    /// `prefill_attention_packed_{bf16,fp8,fp4,fp4_g32}`.
    prefill_packed: [CudaFunction; 4],
    prefill_packed_fp8_mma: CudaFunction,
    /// `attention_rows_{bf16,fp8,fp4,fp4_g32}_<NT>` for NT = 1 to 3.
    rows: Vec<[CudaFunction; 4]>,
    /// `attention_rows_tree_{bf16,fp8,fp4,fp4_g32}_<NT>` for NT = 1 to 3.
    rows_tree: Vec<[CudaFunction; 4]>,
    /// `attention_batch_{bf16,fp8,fp4,fp4_g32}`.
    batch: [CudaFunction; 4],
    /// `attention_batch_verify_{bf16,fp8,fp4,fp4_g32}_<NT>` for NT = 1 to 3.
    batch_verify: Vec<[CudaFunction; 4]>,
    /// `attention_batch_nosplit_{bf16,fp8,fp4,fp4_g32}_<NT>` for NT = 1 to 3.
    batch_nosplit: Vec<[CudaFunction; 4]>,
    /// Device streaming multiprocessor count, used to size adaptive split-K grids.
    sms: u32,
    /// Default split-K policy used by [`Attention::attention_batch`].
    batch_split_mode: BatchSplitMode,
    kv_round: CudaFunction,
    kv_round_channels: CudaFunction,
}

fn load_with_smem(
    module: &Arc<CudaModule>,
    name: &str,
    smem: u32,
    carveout100: bool,
) -> anyhow::Result<CudaFunction> {
    let function = module.load_function(name)?;
    if smem > 0 {
        crate::ops::set_max_dynamic_smem(&function, smem as usize)?;
    }
    if cfg!(sm89) && carveout100 {
        // On sm_89 (100 KiB SMEM/SM, 64 KiB default carveout), prefer 100% SMEM carveout
        // so 26-44 KiB/CTA kernels fit 2-3 CTAs/SM without carveout throttling.
        function.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            100,
        )?;
    }
    Ok(function)
}

fn load_format_group(
    module: &Arc<CudaModule>,
    prefix: &str,
    smems: [u32; 4],
    carveout100: bool,
) -> anyhow::Result<[CudaFunction; 4]> {
    Ok([
        load_with_smem(
            module,
            &format!("{prefix}_{}", FORMAT_SUFFIXES[0]),
            smems[0],
            carveout100,
        )?,
        load_with_smem(
            module,
            &format!("{prefix}_{}", FORMAT_SUFFIXES[1]),
            smems[1],
            carveout100,
        )?,
        load_with_smem(
            module,
            &format!("{prefix}_{}", FORMAT_SUFFIXES[2]),
            smems[2],
            carveout100,
        )?,
        load_with_smem(
            module,
            &format!("{prefix}_{}", FORMAT_SUFFIXES[3]),
            smems[3],
            carveout100,
        )?,
    ])
}

fn load_rows_table(
    module: &Arc<CudaModule>,
    prefix: &str,
) -> anyhow::Result<Vec<[CudaFunction; 4]>> {
    (1..=ROWS_QUERY_TILES)
        .map(|nt| {
            let carveout = nt == 1;
            Ok([
                load_with_smem(
                    module,
                    &format!("{prefix}_{}_{nt}", FORMAT_SUFFIXES[0]),
                    ROWS_SHARED_BYTES[0],
                    carveout,
                )?,
                load_with_smem(
                    module,
                    &format!("{prefix}_{}_{nt}", FORMAT_SUFFIXES[1]),
                    ROWS_SHARED_BYTES[1],
                    carveout,
                )?,
                load_with_smem(
                    module,
                    &format!("{prefix}_{}_{nt}", FORMAT_SUFFIXES[2]),
                    ROWS_SHARED_BYTES[2],
                    carveout,
                )?,
                load_with_smem(
                    module,
                    &format!("{prefix}_{}_{nt}", FORMAT_SUFFIXES[3]),
                    ROWS_SHARED_BYTES[3],
                    carveout,
                )?,
            ])
        })
        .collect()
}

impl Attention {
    /// Loads the attention kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the modules or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::from_modules(
            ctx,
            &load_module(ctx, "attention_decode", cubin!("attention_decode"))?,
            &load_module(ctx, "attention_prefill", cubin!("attention_prefill"))?,
            &load_module(ctx, "attention_rows", cubin!("attention_rows"))?,
        )
    }

    pub(crate) fn load_with(
        ctx: &Arc<CudaContext>,
        cubins: &crate::gpu::Cubins<'_>,
    ) -> anyhow::Result<Self> {
        Self::from_modules(
            ctx,
            &cubins.load(ctx, "attention_decode", cubin!("attention_decode"))?,
            &cubins.load(ctx, "attention_prefill", cubin!("attention_prefill"))?,
            &cubins.load(ctx, "attention_rows", cubin!("attention_rows"))?,
        )
    }

    /// Loads an externally compiled decode attention cubin for operator verification, keeping
    /// the embedded prefill and multi-row cubins.
    ///
    /// # Safety
    ///
    /// Every entry point must implement the matching attention kernel ABI, launch
    /// contract, and buffer access rules for this crate's CUDA build configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if a module or a required entry point cannot be loaded.
    pub unsafe fn load_cubin(ctx: &Arc<CudaContext>, bytes: &[u8]) -> anyhow::Result<Self> {
        Self::from_modules(
            ctx,
            &load_module(ctx, "attention_decode", bytes)?,
            &load_module(ctx, "attention_prefill", cubin!("attention_prefill"))?,
            &load_module(ctx, "attention_rows", cubin!("attention_rows"))?,
        )
    }

    fn from_modules(
        ctx: &Arc<CudaContext>,
        decode: &Arc<CudaModule>,
        prefill: &Arc<CudaModule>,
        rows: &Arc<CudaModule>,
    ) -> anyhow::Result<Self> {
        let sms = u32::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let batch_split_mode = match std::env::var("SIPHON_EXACT_BATCH_ATTN").as_deref() {
            Ok("1" | "true" | "TRUE" | "yes" | "YES") => BatchSplitMode::Exact,
            _ => BatchSplitMode::Auto,
        };
        let decode_step = [
            decode.load_function("decode_step_bf16")?,
            decode.load_function("decode_step_fp8")?,
            // On sm_89, DecodeShared<Fp4*> needs 40-44 KiB/blk; prefer 100% SMEM carveout
            // so 2 blocks/SM stay resident and co-schedule cleanly with `prefetch_l2_paced`.
            load_with_smem(decode, "decode_step_fp4", 0, true)?,
            load_with_smem(decode, "decode_step_fp4_g32", 0, true)?,
        ];
        Ok(Self {
            relative_bias: decode.load_function("relative_bias_bf16")?,
            relative_bias_rows: decode.load_function("relative_bias_rows_bf16")?,
            kv_append: [
                decode.load_function("kv_append_bf16")?,
                decode.load_function("kv_append_fp8")?,
            ],
            kv_append_rows: load_format_group(prefill, "kv_append_rows", [0; 4], false)?,
            kv_pack_fp8_rows: prefill.load_function("kv_pack_fp8_rows")?,
            decode: [
                decode.load_function("decode_attention_bf16")?,
                decode.load_function("decode_attention_fp8")?,
            ],
            decode_step,
            decode_step_wide: [
                load_with_smem(decode, "decode_step_fp4_wide", WIDE_SHARED_BYTES[0], true)?,
                load_with_smem(
                    decode,
                    "decode_step_fp4_g32_wide",
                    WIDE_SHARED_BYTES[1],
                    true,
                )?,
            ],
            decode_combine_wide: decode.load_function("decode_combine_wide")?,
            kv_append_rows_packed: load_format_group(
                prefill,
                "kv_append_rows_packed",
                [0; 4],
                false,
            )?,
            prefill: load_format_group(
                prefill,
                "prefill_attention",
                [PREFILL_SHARED_BYTES; 4],
                false,
            )?,
            prefill_mma: [
                load_with_smem(
                    prefill,
                    "prefill_attention_fp8_mma",
                    PREFILL_WS_SHARED_BYTES,
                    false,
                )?,
                load_with_smem(
                    prefill,
                    "prefill_attention_fp4_mma",
                    PREFILL_WS_SHARED_BYTES,
                    false,
                )?,
                load_with_smem(
                    prefill,
                    "prefill_attention_fp4_g32_mma",
                    PREFILL_WS_SHARED_BYTES,
                    false,
                )?,
            ],
            prefill_packed: load_format_group(
                prefill,
                "prefill_attention_packed",
                [PREFILL_PACKED_SHARED_BYTES; 4],
                false,
            )?,
            prefill_packed_fp8_mma: load_with_smem(
                prefill,
                "prefill_attention_packed_fp8_mma",
                PREFILL_PACKED_SHARED_BYTES,
                false,
            )?,
            rows: load_rows_table(rows, "attention_rows")?,
            rows_tree: load_rows_table(rows, "attention_rows_tree")?,
            batch: load_format_group(rows, "attention_batch", ROWS_SHARED_BYTES, true)?,
            batch_verify: load_rows_table(rows, "attention_batch_verify")?,
            batch_nosplit: load_rows_table(rows, "attention_batch_nosplit")?,
            sms,
            batch_split_mode,
            kv_round: decode.load_function("kv_round_bf16")?,
            kv_round_channels: decode.load_function("kv_round_channels_bf16")?,
        })
    }

    /// Streaming multiprocessor count of the context this [`Attention`] loaded on.
    #[must_use]
    pub fn sms(&self) -> u32 {
        self.sms
    }

    /// Default split-K policy used by [`Attention::attention_batch`].
    #[must_use]
    pub fn batch_split_mode(&self) -> BatchSplitMode {
        self.batch_split_mode
    }

    /// Overrides the default split-K policy used by [`Attention::attention_batch`].
    pub fn set_batch_split_mode(&mut self, mode: BatchSplitMode) {
        self.batch_split_mode = mode;
    }

    /// Rounds `rows` rows of keys `k` and values `v` (`[rows, 8, 128]`) as `rounding` writes
    /// them, in place.
    pub fn round_rows(
        &self,
        stream: &CudaStream,
        k: &mut impl DeviceOut<bf16>,
        v: &mut impl DeviceOut<bf16>,
        rows: usize,
        rounding: KvRounding,
    ) -> anyhow::Result<()> {
        let (mut k, mut v) = (k.view_mut(), v.view_mut());
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        let mut args = KernelArgs::default();
        args.ptr_mut(&mut k, stream)
            .ptr_mut(&mut v, stream)
            .u64(0)
            .u32(0)
            .i32(rounding.write_mode())
            .i32(i32::from(rounding.rotate))
            .i32(3);
        self.launch_round(stream, &args, rows)
    }

    /// Rounds the row of `cache` at the position in the device word `position` as
    /// `rounding` writes it, in place: what a decode step appended.
    pub fn round_cache_row(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        position: u64,
        rounding: KvRounding,
    ) -> anyhow::Result<()> {
        ensure!(cache.window.is_none(), "only global caches are rounded");
        let KvData::Bf16 { keys, values } = &mut *cache.data else {
            anyhow::bail!("4-bit rounding needs a BF16 cache");
        };
        let mut args = KernelArgs::default();
        args.ptr_mut(keys, stream)
            .ptr_mut(values, stream)
            .u64(position)
            .u32(0)
            .i32(rounding.write_mode())
            .i32(i32::from(rounding.rotate))
            .i32(3);
        self.launch_round(stream, &args, 1)
    }

    /// Rounds rows `first .. first + rows` of `cache` to `rounding`'s 4-bit format as they
    /// age out of its recent window: values per token, keys per token or, with
    /// [`KvRounding::keys_per_channel`], per channel over groups of
    /// [`KvRounding::channel_rows`] (`first` and `rows` multiples of it).
    pub fn age_rows(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        first: usize,
        rows: usize,
        rounding: KvRounding,
    ) -> anyhow::Result<()> {
        ensure!(first + rows <= cache.slots, "rows past the cache");
        let KvData::Bf16 { keys, values } = &mut *cache.data else {
            anyhow::bail!("4-bit rounding needs a BF16 cache");
        };
        let mut args = KernelArgs::default();
        args.ptr_mut(keys, stream)
            .ptr_mut(values, stream)
            .u64(0)
            .u32(u32::try_from(first)?)
            .i32(rounding.mode())
            .i32(i32::from(rounding.rotate))
            .i32(if rounding.keys_per_channel { 2 } else { 3 });
        self.launch_round(stream, &args, rows)?;
        if rounding.keys_per_channel {
            let group = rounding.channel_rows();
            ensure!(
                first.is_multiple_of(group) && rows.is_multiple_of(group),
                "per-channel rows come in groups of {group}"
            );
            let groups = rows / group;
            let mut args = KernelArgs::default();
            args.ptr_mut(keys, stream)
                .u32(u32::try_from(first)?)
                .u32(u32::try_from(groups)?)
                .i32(rounding.mode());
            let config = LaunchConfig {
                grid_dim: (u32::try_from((groups * KV_ROW).div_ceil(256))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `kv_round_channels_bf16(bf16*, unsigned, unsigned,
            // int)`; the groups lie inside the cache (checked above), and the kernel waits
            // for earlier kernels before reading.
            unsafe { args.launch_pdl(stream, &self.kv_round_channels, config) }?;
        }
        Ok(())
    }

    fn launch_round(
        &self,
        stream: &CudaStream,
        args: &KernelArgs,
        rows: usize,
    ) -> anyhow::Result<()> {
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 2, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match `kv_round_bf16(bf16*, bf16*, const unsigned*, unsigned,
        // int, int, int)`; every row the grid names lies inside k and v (the caller checks the
        // cache holds the position), and the kernel calls `pdl_wait()` before its first read
        // and never triggers its successor early.
        unsafe { args.launch_pdl(stream, &self.kv_round, config) }
    }

    /// The attention of the `rows` rows of a step, 1 to [`ROWS_MAX`], such as a speculative
    /// verify, at positions `start + i`: attends from each row's query (`q`
    /// `[rows, 24, 128]`) into `out` (`[rows, 24, 128]`) as `rows` pairs of
    /// [`Attention::append`] and [`Attention::decode_attention`] would, with each row's
    /// relative bias (`bias` `[rows, 24, extent]`) and sinks (`sinks` `[rows, 24]`), then
    /// appends their keys `k` and values `v` (`[rows, 8, 128]`) to `cache`. With `gate`
    /// (`[rows, 24, 128]`), `out` receives the gated output, as
    /// `Elementwise::attention_gate` computes it from the attention and the gate.
    ///
    /// Each key and value chunk streams once for all rows, on tensor cores. Each row's result
    /// depends only on its position, its query and the cache: it is the same, bit for bit,
    /// for every row count and whatever the other rows hold, so a call of one row at position
    /// `start + i` gives row `i`. It differs from [`Attention::decode_attention`]'s by
    /// summation order and by rounding the softmax weights to F16 for the value product, as
    /// prefill attention does. The caller checks [`KvCache::holds`] for the last row's
    /// position.
    #[expect(
        clippy::too_many_arguments,
        reason = "the attention inputs and outputs"
    )]
    pub fn attention_rows(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &mut KvCache,
        start: &CudaSlice<u32>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        gate: Option<&CudaView<'_, bf16>>,
        scratch: &mut RowsAttentionScratch,
        out: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        self.launch_attention_rows(
            stream,
            &q.view(),
            &k.view(),
            &v.view(),
            cache,
            start,
            rows,
            &bias.view(),
            &sinks.view(),
            gate,
            scratch,
            &mut out.view_mut(),
            None,
        )
    }

    /// Tree-verify variant of [`Self::attention_rows`]: row `r` sits at sequence position
    /// `*start + tree_depth[r]`, attends over committed prefix slots below `*start` plus
    /// its own tree ancestors `tree_attn_anc[r * 8 .. r * 8 + 8]`, and stages its native
    /// K and V into `k_stage` and `v_stage` (`[8, cache.row_bytes()]`) instead of mutating
    /// `cache`. `Spec::kv_commit_tree` commits the winning branch after acceptance.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors attention_rows plus tree topology and staging buffers"
    )]
    pub fn attention_rows_tree(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &KvCache,
        start: &CudaSlice<u32>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        gate: Option<&CudaView<'_, bf16>>,
        scratch: &mut RowsAttentionScratch,
        out: &mut impl DeviceOut<bf16>,
        tree_depth: &CudaSlice<u32>,
        tree_attn_anc: &CudaSlice<i32>,
        k_stage: &mut CudaSlice<u8>,
        v_stage: &mut CudaSlice<u8>,
    ) -> anyhow::Result<()> {
        self.launch_attention_rows(
            stream,
            &q.view(),
            &k.view(),
            &v.view(),
            cache,
            start,
            rows,
            &bias.view(),
            &sinks.view(),
            gate,
            scratch,
            &mut out.view_mut(),
            Some(TreeArgs {
                tree_depth,
                tree_attn_anc,
                k_stage,
                v_stage,
            }),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared launcher for attention_rows and attention_rows_tree"
    )]
    fn launch_attention_rows(
        &self,
        stream: &CudaStream,
        q: &CudaView<'_, bf16>,
        k: &CudaView<'_, bf16>,
        v: &CudaView<'_, bf16>,
        cache: &KvCache,
        start: &CudaSlice<u32>,
        rows: usize,
        bias: &CudaView<'_, bf16>,
        sinks: &CudaView<'_, bf16>,
        gate: Option<&CudaView<'_, bf16>>,
        scratch: &mut RowsAttentionScratch,
        out: &mut CudaViewMut<'_, bf16>,
        tree: Option<TreeArgs<'_>>,
    ) -> anyhow::Result<()> {
        if let Some(gate) = gate {
            check_len("gate", gate.len(), rows * HEADS * HEAD_DIM)?;
        }
        ensure!(
            (1..=ROWS_MAX).contains(&rows),
            "{rows} rows, expected 1 to {ROWS_MAX}"
        );
        check_len("q", q.len(), rows * HEADS * HEAD_DIM)?;
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        check_len("sinks", sinks.len(), rows * HEADS)?;
        check_len("out", out.len(), rows * HEADS * HEAD_DIM)?;
        check_len("start", start.len(), 1)?;
        if let Some(tree) = &tree {
            check_len("tree_depth", tree.tree_depth.len(), ROWS_MAX)?;
            check_len(
                "tree_attn_anc",
                tree.tree_attn_anc.len(),
                ROWS_MAX * ROWS_MAX,
            )?;
            check_len("k_stage", tree.k_stage.len(), ROWS_MAX * cache.row_bytes())?;
            check_len("v_stage", tree.v_stage.len(), ROWS_MAX * cache.row_bytes())?;
        }
        let extent = extent("bias", bias.len(), rows * HEADS)?;
        let slots = u32::try_from(cache.slots)?;
        let window = u32::try_from(cache.window.unwrap_or(0)).context("window too large")?;
        let nt_idx = (3 * rows).div_ceil(8) - 1;
        let fmt_idx = cache.data.format_idx();
        let function = if tree.is_some() {
            &self.rows_tree[nt_idx][fmt_idx]
        } else {
            &self.rows[nt_idx][fmt_idx]
        };
        let smem = ROWS_SHARED_BYTES[fmt_idx];
        let mut args = KernelArgs::default();
        args.ptr(q, stream).ptr(k, stream).ptr(v, stream);
        cache.data.push_args(&mut args, stream);
        args.ptr(bias, stream)
            .ptr(sinks, stream)
            .ptr_mut(&mut scratch.out, stream)
            .ptr_mut(&mut scratch.max, stream)
            .ptr_mut(&mut scratch.sum, stream)
            .ptr_mut(&mut scratch.counters, stream)
            .ptr_mut(out, stream)
            .opt(gate, stream)
            .ptr(start, stream)
            .i32(i32::try_from(rows)?)
            .u32(slots)
            .u32(window)
            .u32(extent)
            .f32(SCALE);
        if let Some(tree) = tree {
            args.ptr(tree.tree_depth, stream)
                .ptr(tree.tree_attn_anc, stream)
                .ptr_mut(tree.k_stage, stream)
                .ptr_mut(tree.v_stage, stream);
        }
        let min_splits = if cfg!(cluster16) {
            ((3 * rows).min(24) as u32).saturating_sub(2).max(1)
        } else {
            12
        };
        let rows_blocks = exact_split_blocks(self.sms, slots).max(min_splits) + 2;
        let config = LaunchConfig {
            grid_dim: (KV_HEADS as u32, rows_blocks, 1),
            block_dim: (ROWS_THREADS, 1, 1),
            shared_mem_bytes: smem,
        };
        // SAFETY: the arguments match `attention_rows[_tree]_{bf16,fp8,fp4,fp4_g32}_<NT>`.
        // All buffers are sized for `rows` rows and `slots` cache slots as checked above;
        // `attention_rows` takes `&mut KvCache` at its public boundary and writes slots
        // `(start + row) mod slots` after reading, while `attention_rows_tree` leaves `cache`
        // read-only and writes `k_stage`/`v_stage`. Only `start` and the caches are read
        // before `pdl_wait`.
        unsafe { args.launch_pdl(stream, function, config) }
    }

    /// [`Attention::attention_rows`] for the rows of a batched step or batched verify, each
    /// sequence attending from its queries into its own cache at its own position and
    /// appending its keys and values there. `batch` names each sequence's caches and
    /// position; `like` is any of the sequences' caches for this visit, whose format, slots
    /// and window every sequence's cache shares. Every per-row buffer is `[rows, ...]` as in
    /// [`Attention::attention_rows`].
    ///
    /// Uses [`Attention::batch_split_mode`] ([`BatchSplitMode::Auto`] by default, or
    /// [`BatchSplitMode::Exact`] when `SIPHON_EXACT_BATCH_ATTN=1` is set).
    #[expect(clippy::too_many_arguments, reason = "mirrors attention_rows")]
    pub fn attention_batch(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        like: &KvCache,
        batch: &BatchRows<'_>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        gate: Option<&CudaView<'_, bf16>>,
        scratch: &mut RowsAttentionScratch,
        out: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        self.attention_batch_with_mode(
            stream,
            q,
            k,
            v,
            like,
            batch,
            rows,
            bias,
            sinks,
            gate,
            scratch,
            out,
            self.batch_split_mode,
        )
    }

    /// [`Attention::attention_batch`] with an explicit [`BatchSplitMode`].
    ///
    /// When [`batch_split_blocks`] selects `1`, dispatches to the fused single-block
    /// no-split kernel (`attention_batch_nosplit_*`), avoiding all partial-buffer reads,
    /// writes, and atomic counters. Otherwise launches parameterized split-K with
    /// `split_blocks` split CTAs per `(seq, kv_head)` and single-block combine.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors attention_rows and selects no-split vs split-K grid layout"
    )]
    pub fn attention_batch_with_mode(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        like: &KvCache,
        batch: &BatchRows<'_>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        gate: Option<&CudaView<'_, bf16>>,
        scratch: &mut RowsAttentionScratch,
        out: &mut impl DeviceOut<bf16>,
        mode: BatchSplitMode,
    ) -> anyhow::Result<()> {
        let (q, k, v, bias, sinks) = (q.view(), k.view(), v.view(), bias.view(), sinks.view());
        let mut out = out.view_mut();
        if let Some(gate) = gate {
            check_len("gate", gate.len(), rows * HEADS * HEAD_DIM)?;
        }
        ensure!(
            (1..=scratch.rows).contains(&rows),
            "{rows} rows, the scratch holds {}",
            scratch.rows
        );
        let rows_per_seq = batch.rows_per_seq;
        ensure!(
            (1..=ROWS_MAX).contains(&rows_per_seq) && rows.is_multiple_of(rows_per_seq),
            "{rows} rows is not a multiple of rows_per_seq {rows_per_seq} (1..={ROWS_MAX})"
        );
        let seqs = rows / rows_per_seq;
        check_len("q", q.len(), rows * HEADS * HEAD_DIM)?;
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        check_len("sinks", sinks.len(), rows * HEADS)?;
        check_len("out", out.len(), rows * HEADS * HEAD_DIM)?;
        check_len("states", batch.states.len(), seqs * BATCH_STATE_WORDS)?;
        check_len("positions", batch.positions.len(), seqs)?;
        let extent = extent("bias", bias.len(), rows * HEADS)?;
        let slots = u32::try_from(like.slots)?;
        let window = u32::try_from(like.window.unwrap_or(0)).context("window too large")?;
        let split_blocks = batch_split_blocks(self.sms, seqs, like.slots, mode);
        let format_idx = like.data.format_idx();
        let smem = ROWS_SHARED_BYTES[format_idx];
        let nt_idx = (3 * rows_per_seq).div_ceil(8) - 1;
        let mut args = KernelArgs::default();
        args.ptr(&q, stream)
            .ptr(&k, stream)
            .ptr(&v, stream)
            .ptr(&batch.states, stream)
            .ptr(&bias, stream)
            .ptr(&sinks, stream);
        if split_blocks == 1 {
            args.ptr_mut(&mut out, stream)
                .opt(gate, stream)
                .ptr(&batch.positions, stream)
                .i32(i32::try_from(rows_per_seq)?)
                .u32(slots)
                .u32(window)
                .u32(extent)
                .f32(SCALE);
            let config = LaunchConfig {
                grid_dim: (KV_HEADS as u32, 1, u32::try_from(seqs)?),
                block_dim: (ROWS_THREADS, 1, 1),
                shared_mem_bytes: smem,
            };
            // SAFETY: matches `attention_batch_nosplit_{bf16,fp8,fp4,fp4_g32}_<NT>`; each CTA
            // owns one `(kv_head, seq)` pair exclusively, combines in shared memory/registers
            // without touching `scratch`, writes `out`, and appends `k`/`v`.
            return unsafe {
                args.launch_pdl(stream, &self.batch_nosplit[nt_idx][format_idx], config)
            };
        }
        args.ptr_mut(&mut scratch.out, stream)
            .ptr_mut(&mut scratch.max, stream)
            .ptr_mut(&mut scratch.sum, stream)
            .ptr_mut(&mut scratch.counters, stream)
            .ptr_mut(&mut out, stream)
            .opt(gate, stream)
            .ptr(&batch.positions, stream);
        let recent_blocks = if rows_per_seq == 1 {
            1
        } else {
            u32::try_from(rows_per_seq.div_ceil(4))?
        };
        let grid_y = split_blocks + recent_blocks;
        // Single-wave batched grids benefit from `(kv_head, seq, split)` so all sequences'
        // short recent blocks launch at `z = 0` and exit before split blocks fill the wave;
        // multi-wave grids keep `(kv_head, split, seq)` (signaled by `-split_blocks`) so
        // sequences stream contiguously in DRAM and combine early without row-buffer clashes.
        let max_wave_ctas = if cfg!(sm89) && rows_per_seq == 1 {
            3 * self.sms
        } else {
            2 * self.sms
        };
        let total_ctas = u64::from(grid_y) * (seqs as u64) * (KV_HEADS as u64);
        let split_in_z = total_ctas <= u64::from(max_wave_ctas);
        let split_arg = if split_in_z {
            split_blocks.cast_signed()
        } else {
            -split_blocks.cast_signed()
        };
        let function = if rows_per_seq == 1 {
            &self.batch[format_idx]
        } else {
            args.i32(i32::try_from(rows_per_seq)?);
            &self.batch_verify[nt_idx][format_idx]
        };
        args.u32(slots)
            .u32(window)
            .u32(extent)
            .f32(SCALE)
            .i32(split_arg);
        let grid_dim = if split_in_z {
            (KV_HEADS as u32, u32::try_from(seqs)?, grid_y)
        } else {
            (KV_HEADS as u32, grid_y, u32::try_from(seqs)?)
        };
        let config = LaunchConfig {
            grid_dim,
            block_dim: (ROWS_THREADS, 1, 1),
            shared_mem_bytes: smem,
        };
        // SAFETY: matches `attention_batch_{bf16,fp8,fp4,fp4_g32}` (when `rows_per_seq == 1`)
        // or `attention_batch_verify_{bf16,fp8,fp4,fp4_g32}_<NT>`; sequence `z` attends over
        // `rows_per_seq` rows at `positions[z]` in its own cache, uses partials within
        // `scratch.rows`, and single-block combine leaves every counter at zero without
        // spin-waiting.
        unsafe { args.launch_pdl(stream, function, config) }
    }

    /// `bias = rel @ table` for relative states `rel` `[rows, 24, 16]` and the layer's
    /// `rel_logits_proj.proj` table `[16, extent]`, written to `bias` `[rows, 24, extent]`.
    /// Decode passes one row.
    ///
    /// Bit-exact with MLX's BF16 matmul for this shape.
    pub fn relative_bias(
        &self,
        stream: &CudaStream,
        rel: &impl DeviceIn<bf16>,
        table: &CudaSlice<bf16>,
        bias: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        let (rel, mut bias) = (rel.view(), bias.view_mut());
        ensure!(
            !rel.is_empty() && rel.len().is_multiple_of(HEADS * REL_DIM),
            "rel has {} elements, not a positive multiple of {HEADS} x {REL_DIM}",
            rel.len()
        );
        let heads = rel.len() / REL_DIM;
        let extent = extent("table", table.len(), REL_DIM)?;
        check_len("bias", bias.len(), heads * extent as usize)?;
        let config = LaunchConfig {
            grid_dim: (
                extent.div_ceil(BIAS_BLOCK),
                u32::try_from(heads).context("too many rows")?,
                1,
            ),
            block_dim: (BIAS_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let extent = i32::try_from(extent).context("bias table too wide")?;
        let mut launch = stream.launch_builder(&self.relative_bias);
        launch.arg(&rel).arg(table).arg(&mut bias).arg(&extent);
        // SAFETY: the arguments match `relative_bias_bf16(const bf16*, const bf16*, bf16*, int)`.
        // The kernel takes one head per `blockIdx.y`; the checks above size `rel`, `table`
        // and `bias` for `heads` heads and `extent` columns, and the kernel skips threads past
        // `extent`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// [`Attention::relative_bias`] for a chunk: `rel` `[rows, 24, 16]` and `table`
    /// `[16, extent]` give `bias` `[rows, 24, extent]`, each value bit for bit as
    /// [`Attention::relative_bias`] computes it. One block per row keeps the table columns in
    /// registers across the 24 heads. `extent` must be a multiple of 4.
    pub fn relative_bias_rows(
        &self,
        stream: &CudaStream,
        rel: &impl DeviceIn<bf16>,
        table: &CudaSlice<bf16>,
        bias: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        let (rel, mut bias) = (rel.view(), bias.view_mut());
        ensure!(
            !rel.is_empty() && rel.len().is_multiple_of(HEADS * REL_DIM),
            "rel has {} elements, not a positive multiple of {HEADS} x {REL_DIM}",
            rel.len()
        );
        let rows = rel.len() / (HEADS * REL_DIM);
        let extent = extent("table", table.len(), REL_DIM)?;
        ensure!(
            extent.is_multiple_of(4),
            "the multi-row bias needs an extent that is a multiple of 4, not {extent}"
        );
        check_len("bias", bias.len(), rows * HEADS * extent as usize)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (BIAS_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let extent = i32::try_from(extent).context("bias table too wide")?;
        let mut launch = stream.launch_builder(&self.relative_bias_rows);
        launch.arg(&rel).arg(table).arg(&mut bias).arg(&extent);
        // SAFETY: the arguments match `relative_bias_rows_bf16(const bf16*, const bf16*, bf16*,
        // int)`. Block `i` reads row `i` of `rel` and columns below `extent` of `table`, and
        // writes row `i` of `bias`; the checks above size all three for `rows` rows and
        // `extent` columns, and `extent` is a multiple of 4 for the kernel's 4-wide accesses.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Writes one token's key `k` and value `v` (`[8, 128]` each) into `cache` at the token's
    /// position, the one value in `position`. An FP8 cache stores each value rounded to the
    /// nearest E4M3 value, ties to even.
    ///
    /// The caller checks [`KvCache::holds`] for that position first.
    pub fn append(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        position: &impl DeviceIn<u32>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
    ) -> anyhow::Result<()> {
        let (k, v, position) = (k.view(), v.view(), position.view());
        check_len("k", k.len(), KV_ROW)?;
        check_len("v", v.len(), KV_ROW)?;
        check_len("position", position.len(), 1)?;
        let slots = u32::try_from(cache.slots)?;
        let fmt_idx = cache.data.format_idx();
        ensure!(
            fmt_idx < 2,
            "NVFP4 caches append through the fused decode step"
        );
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: ((KV_ROW / 8) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.kv_append[fmt_idx]);
        launch.arg(&k).arg(&v);
        cache.data.push_launch_mut(&mut launch);
        launch.arg(&position).arg(&slots);
        // SAFETY: the arguments match `kv_append_{bf16,fp8}`. `k` and `v` hold one 1024-element
        // row, `position` the one value the kernel reads, and the kernel writes slot
        // `position % slots`, inside the `[slots, 1024]` caches.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Attention output `out` `[24, 128]` of the token at `position` (one value), whose query
    /// is `q` `[24, 128]`, over `cache` after the token's append.
    ///
    /// `bias` `[24, extent]` comes from [`Attention::relative_bias`]; a key at distance `d`
    /// gets `bias[h, d]` when `d < extent` and nothing otherwise. `sinks` `[24]` are the sink
    /// logits. An FP8 cache's E4M3 values are decoded exactly, so only the cache rounding
    /// differs from BF16. One launch: each block reads one KV head over one split of the cache for its 3
    /// query heads, and the last block of each KV head combines the splits. The kernel cuts
    /// the live slots into splits from `position`, so the launch is the same at every
    /// position.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel inputs")]
    pub fn decode_attention(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        cache: &KvCache,
        position: &impl DeviceIn<u32>,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        scratch: &mut AttentionScratch,
        out: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        let (q, position, bias, sinks, mut out) = (
            q.view(),
            position.view(),
            bias.view(),
            sinks.view(),
            out.view_mut(),
        );
        check_len("q", q.len(), HEADS * HEAD_DIM)?;
        check_len("sinks", sinks.len(), HEADS)?;
        check_len("out", out.len(), HEADS * HEAD_DIM)?;
        check_len("position", position.len(), 1)?;
        let extent = extent("bias", bias.len(), HEADS)?;
        let slots = u32::try_from(cache.slots)?;
        let window = u32::try_from(cache.window.unwrap_or(0)).context("window too large")?;
        let fmt_idx = cache.data.format_idx();
        ensure!(
            fmt_idx < 2,
            "NVFP4 caches attend through the fused decode step"
        );
        let mut launch = stream.launch_builder(&self.decode[fmt_idx]);
        launch.arg(&q);
        cache.data.push_launch(&mut launch);
        launch
            .arg(&bias)
            .arg(&sinks)
            .arg(&mut scratch.out)
            .arg(&mut scratch.max)
            .arg(&mut scratch.sum)
            .arg(&mut scratch.counters)
            .arg(&mut out)
            .arg(&position)
            .arg(&slots)
            .arg(&window)
            .arg(&extent)
            .arg(&SCALE);
        let config = LaunchConfig {
            grid_dim: (
                KV_HEADS as u32,
                splits(self.sms, cache.slots, MIN_SPLIT_SLOTS),
                1,
            ),
            block_dim: (DECODE_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match `decode_attention_{bf16,fp8}`. The kernel reads slots
        // below min(position + 1, slots) of the caches and bias columns below `extent`. It
        // writes partial rows for 24 heads x at most `MAX_SPLITS` splits and 8 counters,
        // which the scratch holds, and `out`, checked to hold 24 x 128 values.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// One layer's decode step from its projections to the input of its output projection,
    /// in one launch, with the results of these calls in sequence, bit for bit:
    /// `Norm::attention_post` (writing `k`, `v`, `q` and `r`), [`Attention::relative_bias`]
    /// of `r` with `s.table`, [`Attention::append`] of `k` and `v`,
    /// [`Attention::decode_attention`] with `q` and `s.sinks`, and
    /// `Elementwise::attention_gate` with `s.gate` into `s.out`. It updates the conv states
    /// and appends to `cache` as they do.
    ///
    /// The kernel launches with programmatic dependent launch and reads `position` before it
    /// waits for the previous kernel, so that kernel must not write it. The caller
    /// checks [`KvCache::holds`] for the position first.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the struct only bundles borrows for this call"
    )]
    #[expect(clippy::too_many_lines, reason = "one argument per kernel parameter")]
    pub fn decode_step(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        position: &CudaSlice<u32>,
        scratch: &mut AttentionScratch,
        s: DecodeStep<'_>,
    ) -> anyhow::Result<()> {
        check_len("k_raw", s.k_raw.len(), KV_ROW)?;
        check_len("v_raw", s.v_raw.len(), KV_ROW)?;
        check_len("k_state", s.k_state.len(), (CONV_TAPS - 1) * KV_ROW)?;
        check_len("v_state", s.v_state.len(), (CONV_TAPS - 1) * KV_ROW)?;
        for (name, x) in [("q_raw", s.q_raw), ("q_scale", s.q_scale), ("gate", s.gate)] {
            check_len(name, x.len(), HEADS * HEAD_DIM)?;
        }
        for (name, x) in [("r_raw", s.r_raw), ("r_scale", s.r_scale)] {
            check_len(name, x.len(), HEADS * REL_DIM)?;
        }
        check_len("sinks", s.sinks.len(), HEADS)?;
        check_len("out", s.out.len(), HEADS * HEAD_DIM)?;
        check_len("position", position.len(), 1)?;
        ensure!(
            [MIN_SPLIT_SLOTS, ONE_TILE_SPLIT_SLOTS].contains(&s.min_split_slots),
            "min_split_slots is {}, expected {MIN_SPLIT_SLOTS} or {ONE_TILE_SPLIT_SLOTS}",
            s.min_split_slots
        );
        let extent = extent("table", s.table.len(), REL_DIM)?;
        let slots = u32::try_from(cache.slots)?;
        let window = u32::try_from(cache.window.unwrap_or(0)).context("window too large")?;

        let mut args = KernelArgs::default();
        args.ptr(s.k_raw, stream).ptr(s.v_raw, stream);
        match &s.conv {
            KvConvWeights::Static { k, v } => {
                check_len("k conv weight", k.len(), KV_ROW * CONV_TAPS)?;
                check_len("v conv weight", v.len(), KV_ROW * CONV_TAPS)?;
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
                check_len("k_dynamic", k_dynamic.len(), KV_HEADS * CONV_TAPS)?;
                check_len("v_dynamic", v_dynamic.len(), KV_HEADS * CONV_TAPS)?;
                check_len("k_static", k_static.len(), CONV_TAPS * KV_ROW)?;
                check_len("v_static", v_static.len(), CONV_TAPS * KV_ROW)?;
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
        let use_wide = s.prefer_wide && cache.window.is_none() && cache.slots > WIDE_MIN_CAPACITY;
        let fmt_idx = cache.data.format_idx();
        cache.data.push_args_mut(&mut args, stream);
        let (function, wide_smem) = if use_wide && fmt_idx >= 2 {
            (
                &self.decode_step_wide[fmt_idx - 2],
                WIDE_SHARED_BYTES[fmt_idx - 2],
            )
        } else {
            (&self.decode_step[fmt_idx], 0)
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
            .i32(slots.cast_signed())
            .i32(window.cast_signed())
            .i32(extent.cast_signed())
            .i32(log_scale)
            .f32(alpha)
            .f32(n_floor)
            .f32(s.qk_threshold)
            .f32(s.rel_threshold)
            .f32(s.eps)
            .f32(SCALE);
        if wide_smem > 0 {
            let n_splits = wide_splits(self.sms, cache.slots);
            let config = LaunchConfig {
                grid_dim: (1, n_splits, 1),
                block_dim: (DECODE_WIDE_BLOCK, 1, 1),
                shared_mem_bytes: wide_smem,
            };
            // SAFETY: matches `decode_step_fp4[_g32]_wide`; writes `n_splits <= MAX_WIDE_SPLITS`
            // partials per head into `scratch` and triggers PDL for `decode_combine_wide`.
            unsafe { args.launch_pdl(stream, function, config) }?;
            let mut cargs = KernelArgs::default();
            cargs
                .ptr(&scratch.out, stream)
                .ptr(&scratch.max, stream)
                .ptr(&scratch.sum, stream)
                .ptr(s.gate, stream)
                .ptr_mut(s.out, stream)
                .ptr(position, stream)
                .u32(slots)
                .i32(n_splits.cast_signed());
            let combine_config = LaunchConfig {
                grid_dim: (HEADS as u32, 1, 1),
                block_dim: (DECODE_WIDE_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: matches `decode_combine_wide(const float*, const float*, const float*,
            // const bf16*, bf16*, const unsigned*, unsigned, int)`; waits on PDL for
            // `decode_step_fp4[_g32]_wide`, combines `used <= n_splits` partials per head,
            // writes `out`, and triggers PDL for the output projection.
            unsafe { cargs.launch_pdl(stream, &self.decode_combine_wide, combine_config) }
        } else {
            let config = LaunchConfig {
                grid_dim: (
                    KV_HEADS as u32,
                    splits(self.sms, cache.slots, s.min_split_slots),
                    1,
                ),
                block_dim: (DECODE_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `decode_step_{bf16,fp8,fp4,fp4_g32}`. Every buffer
            // has the length checked above, and before `pdl_wait` it reads only weights and
            // `position`, which the caller keeps the previous kernel from writing.
            unsafe { args.launch_pdl(stream, function, config) }
        }
    }

    /// Writes `rows` tokens' keys `k` and values `v` (`[rows, 8, 128]` each) into `cache` at
    /// positions `start + i`, as `rows` calls of [`Attention::append`] would: with more rows
    /// than slots, only the last `slots` rows, which those calls leave behind.
    fn append_rows(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        start: &impl DeviceIn<u32>,
        rows: usize,
        k: &CudaView<'_, bf16>,
        v: &CudaView<'_, bf16>,
    ) -> anyhow::Result<()> {
        let start = start.view();
        let slots = u32::try_from(cache.slots)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (append_threads(cache.format()), 1, 1),
            shared_mem_bytes: 0,
        };
        let function = &self.kv_append_rows[cache.data.format_idx()];
        let mut launch = stream.launch_builder(function);
        launch.arg(k).arg(v);
        cache.data.push_launch_mut(&mut launch);
        launch.arg(&start).arg(&slots);
        // SAFETY: the arguments match `kv_append_rows_{bf16,fp8,fp4,fp4_g32}`. The caller
        // checked that `k` and `v` hold `rows` rows of 1024 and `start` one value; block `i`
        // reads row `i` and writes slot `(start + i) % slots` of the caches, or nothing when
        // `i + slots < rows`, so no two blocks write the same slot.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Chunked prefill: appends `rows` consecutive tokens to `cache` and computes their
    /// attention, as `rows` pairs of [`Attention::append`] and
    /// [`Attention::decode_attention`] would.
    ///
    /// Row `i` is the token at position `start + i`, where `start` holds one value. Its query
    /// is row `i` of `q` `[rows, 24, 128]`, its key and value rows `i` of `k` and `v`
    /// `[rows, 8, 128]`, its bias row `i` of `bias` `[rows, 24, extent]` (as
    /// [`Attention::relative_bias_rows`] builds it) and its sink logits row `i` of `sinks`
    /// `[rows, 24]`. The output goes to row `i` of `out` `[rows, 24, 128]`. Row `i` sees the
    /// cache's earlier tokens and the chunk's rows up to and including `i`, within the
    /// sliding window for a sliding cache. A chunk may be longer than the window; the ring
    /// then keeps its last `window` rows.
    ///
    /// For a sliding cache the kernel reads the chunk's own keys from `k` and `v` and the
    /// older ones from the ring, then appends, because the chunk's append overwrites slots
    /// that its earlier rows still see. A global cache never wraps, so it appends first and
    /// reads every key from the cache; an FP8 cache thus attends over the rounded keys, as
    /// decode does.
    ///
    /// A single row runs [`Attention::append`] and [`Attention::decode_attention`].
    ///
    /// With [`Products::Fp8`], an FP8 cache's products run on the FP8 tensor cores
    /// (`prefill_attention_fp8_mma`): the queries and the softmax weights round to E4M3.
    /// With [`Products::Fp4`], an NVFP4 cache runs `Q K^T` directly on Blackwell's native
    /// NVFP4 tensor cores (`prefill_attention_fp4_mma`, `m16n8k64`) and `P V` on FP8 tensor
    /// cores (`m16n8k32`), while an FP8 cache uses `prefill_attention_fp8_mma`. A BF16 cache
    /// ignores both.
    ///
    /// `rows` is 1 to `scratch`'s row count. The caller checks [`KvCache::holds`] for
    /// position `start + rows - 1`, and `extent` must be a multiple of 8.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel inputs")]
    pub fn prefill_attention(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &mut KvCache,
        start: &impl DeviceIn<u32>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        scratch: &mut PrefillScratch,
        out: &mut impl DeviceOut<bf16>,
        products: Products,
    ) -> anyhow::Result<()> {
        let bias = bias.view();
        let extent = extent("bias", bias.len(), rows * HEADS)?;
        ensure!(
            extent.is_multiple_of(8),
            "prefill needs a bias extent that is a multiple of 8, not {extent}"
        );
        self.launch_prefill_attention(
            stream,
            &q.view(),
            &k.view(),
            &v.view(),
            cache,
            &start.view(),
            rows,
            &PrefillBias::Precomputed { bias, extent },
            &sinks.view(),
            scratch,
            &mut out.view_mut(),
            products,
        )
    }

    /// [`Self::prefill_attention`] with fused on-the-fly relative bias (`rel @ rel_table_t^T`
    /// via `mma_bf16`), eliminating `relative_bias_rows` and bias DRAM traffic.
    ///
    /// `rel` is `[rows, 24, 16]` BF16 and `rel_table_t` is `[extent, 16]` BF16 (the transpose
    /// of `rel_table`).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel inputs")]
    pub fn prefill_attention_fused_bias(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &mut KvCache,
        start: &impl DeviceIn<u32>,
        rows: usize,
        rel: &impl DeviceIn<bf16>,
        rel_table_t: &impl DeviceIn<bf16>,
        extent: usize,
        sinks: &impl DeviceIn<bf16>,
        scratch: &mut PrefillScratch,
        out: &mut impl DeviceOut<bf16>,
        products: Products,
    ) -> anyhow::Result<()> {
        let (rel, rel_table_t) = (rel.view(), rel_table_t.view());
        check_len("rel", rel.len(), rows * HEADS * REL_DIM)?;
        check_len("rel_table_t", rel_table_t.len(), extent * REL_DIM)?;
        ensure!(
            extent > 0 && extent.is_multiple_of(8),
            "prefill needs a bias extent that is a positive multiple of 8, not {extent}"
        );
        let extent = u32::try_from(extent).context("extent too large")?;
        self.launch_prefill_attention(
            stream,
            &q.view(),
            &k.view(),
            &v.view(),
            cache,
            &start.view(),
            rows,
            &PrefillBias::Fused {
                rel,
                rel_table_t,
                extent,
            },
            &sinks.view(),
            scratch,
            &mut out.view_mut(),
            products,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared launcher for prefill_attention and prefill_attention_fused_bias"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "validates prefill buffers and selects persistent/WS kernel across 4 KV formats"
    )]
    fn launch_prefill_attention(
        &self,
        stream: &CudaStream,
        q: &CudaView<'_, bf16>,
        k: &CudaView<'_, bf16>,
        v: &CudaView<'_, bf16>,
        cache: &mut KvCache,
        start: &CudaView<'_, u32>,
        rows: usize,
        bias: &PrefillBias<'_>,
        sinks: &CudaView<'_, bf16>,
        scratch: &mut PrefillScratch,
        out: &mut CudaViewMut<'_, bf16>,
        products: Products,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=scratch.max_rows).contains(&rows),
            "prefill scratch takes 1 to {} rows, not {rows}",
            scratch.max_rows
        );
        check_len("q", q.len(), rows * HEADS * HEAD_DIM)?;
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        check_len("sinks", sinks.len(), rows * HEADS)?;
        check_len("out", out.len(), rows * HEADS * HEAD_DIM)?;
        check_len("start", start.len(), 1)?;
        if let PrefillBias::Precomputed { bias: b, .. } = bias
            && rows == 1
            && !matches!(cache.format(), KvFormat::Nvfp4 | KvFormat::Nvfp4G32)
        {
            // Decode attention streams the cache faster than a block of 128 rows with 3
            // used ones, and computes the same thing.
            self.append(stream, cache, start, k, v)?;
            return self.decode_attention(
                stream,
                q,
                cache,
                start,
                b,
                sinks,
                &mut scratch.decode,
                out,
            );
        }
        let slots = u32::try_from(cache.slots)?;
        let window = u32::try_from(cache.window.unwrap_or(0)).context("window too large")?;
        let rows_u32 = u32::try_from(rows)?;
        // A sliding cache appends after attention, a global one before.
        let input_keys = u32::from(cache.window.is_some());
        ensure!(
            crate::BLOCK_SCALED_MMA
                || !matches!(
                    (&*cache.data, products),
                    (
                        KvData::Fp8 { .. } | KvData::Nvfp4 { .. } | KvData::Nvfp4G32 { .. },
                        Products::Fp4
                    )
                ),
            "{products} prefill attention needs the block-scaled MMA, which this sm_89 build lacks"
        );
        if input_keys == 0 {
            self.append_rows(stream, cache, start, rows, k, v)?;
        }
        let prepack_fp8 = input_keys == 1 && matches!(&*cache.data, KvData::Fp8 { .. });
        let kernel_input_keys = if prepack_fp8 {
            self.pack_sliding_fp8_inputs(stream, k, v, rows, scratch)?;
            2u32
        } else {
            input_keys
        };
        let (function, warp_specialized) = self.select_prefill_kernel(&cache.data, products);
        let (extent, null_table) = match &bias {
            PrefillBias::Precomputed { extent, .. } | PrefillBias::Fused { extent, .. } => {
                (*extent, 0u64)
            }
        };
        let mut launch = stream.launch_builder(function);
        launch.arg(q);
        if prepack_fp8 {
            launch.arg(&scratch.kv_fp8_in.0).arg(&scratch.kv_fp8_in.1);
        } else {
            launch.arg(k).arg(v);
        }
        cache.data.push_launch(&mut launch);
        match &bias {
            PrefillBias::Precomputed { bias, .. } => {
                launch.arg(bias);
            }
            PrefillBias::Fused { rel, .. } => {
                launch.arg(rel);
            }
        }
        launch
            .arg(sinks)
            .arg(&mut *scratch.partials)
            .arg(&mut scratch.counters)
            .arg(out)
            .arg(start)
            .arg(&rows_u32)
            .arg(&slots)
            .arg(&window)
            .arg(&extent)
            .arg(&kernel_input_keys)
            .arg(&SCALE);
        match &bias {
            PrefillBias::Precomputed { .. } => {
                launch.arg(&null_table);
            }
            PrefillBias::Fused { rel_table_t, .. } => {
                launch.arg(rel_table_t);
            }
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(scratch.blocks)?, 1, 1),
            block_dim: (
                if warp_specialized {
                    PREFILL_WS_BLOCK
                } else {
                    PREFILL_BLOCK
                },
                1,
                1,
            ),
            shared_mem_bytes: if warp_specialized {
                PREFILL_WS_SHARED_BYTES
            } else {
                PREFILL_SHARED_BYTES
            },
        };
        // SAFETY: the arguments match `prefill_attention_{bf16,fp8,fp4,fp4_g32}[_mma]` with
        // either a precomputed bias table (`rel_table_t == null`) or fused `rel` + `rel_table_t`.
        // All buffers are sized for `rows` rows and `scratch.blocks` blocks, and dynamic shared
        // memory matches the `static_assert`s in `attention_rows.cu`.
        unsafe { launch.launch(config) }?;
        if input_keys == 1 {
            self.append_rows(stream, cache, start, rows, k, v)?;
        }
        Ok(())
    }

    fn select_prefill_kernel(&self, data: &KvData, products: Products) -> (&CudaFunction, bool) {
        match (data, products) {
            (KvData::Bf16 { .. }, _) => (&self.prefill[0], false),
            (KvData::Fp8 { .. }, Products::Bf16) => (&self.prefill[1], false),
            (KvData::Fp8 { .. }, Products::Fp8 | Products::Fp4) => (&self.prefill_mma[0], true),
            // On sm_89, `prefill_attention_fp4[_g32]_mma` runs the warp-specialized kernel:
            // producer warps decode NVFP4 keys/values to E4M3 while consumer warps run Ada FP8 MMA.
            (KvData::Nvfp4 { .. }, Products::Fp8) if !crate::BLOCK_SCALED_MMA => {
                (&self.prefill_mma[1], true)
            }
            (KvData::Nvfp4G32 { .. }, Products::Fp8) if !crate::BLOCK_SCALED_MMA => {
                (&self.prefill_mma[2], true)
            }
            (KvData::Nvfp4 { .. }, Products::Bf16 | Products::Fp8) => (&self.prefill[2], false),
            (KvData::Nvfp4 { .. }, Products::Fp4) => {
                (&self.prefill_mma[1], crate::BLOCK_SCALED_MMA)
            }
            (KvData::Nvfp4G32 { .. }, Products::Bf16 | Products::Fp8) => (&self.prefill[3], false),
            (KvData::Nvfp4G32 { .. }, Products::Fp4) => {
                (&self.prefill_mma[2], crate::BLOCK_SCALED_MMA)
            }
        }
    }

    /// Packs `[rows, KV_ROW]` BF16 `k` and `v` into `scratch.kv_fp8_in` (E4M3) once before
    /// sliding-window FP8 prefill attention (`input_keys == 2`).
    fn pack_sliding_fp8_inputs(
        &self,
        stream: &CudaStream,
        k: &CudaView<'_, bf16>,
        v: &CudaView<'_, bf16>,
        rows: usize,
        scratch: &mut PrefillScratch,
    ) -> anyhow::Result<()> {
        let (k8, v8) = &mut scratch.kv_fp8_in;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: ((KV_ROW / 8) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.kv_pack_fp8_rows);
        launch.arg(k).arg(v).arg(k8).arg(v8);
        // SAFETY: matches `kv_pack_fp8_rows(const bf16*, const bf16*, uint8_t*, uint8_t*)`;
        // `k`/`v` hold `rows * KV_ROW` BF16 elements and `k8`/`v8` hold `max_rows * KV_ROW`
        // bytes (`rows <= max_rows`).
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Appends all `rows` packed tokens across `packed.num_slices` slices into each slice's
    /// own KV cache (words 0 and 1 of `packed.states`) in one launch. Every slice must share
    /// the cache `format` and `slots` of `cache`.
    pub fn append_rows_packed(
        &self,
        stream: &CudaStream,
        cache: &KvCache,
        packed: &PackedRows<'_>,
        rows: usize,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
    ) -> anyhow::Result<()> {
        let (k, v) = (k.view(), v.view());
        ensure!(rows > 0, "no rows");
        ensure!(packed.num_slices > 0, "no packed slices");
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        check_len(
            "slices",
            packed.slices.len(),
            packed.num_slices * PACKED_SLICE_WORDS,
        )?;
        ensure!(
            !packed.states.is_empty() && packed.states.len().is_multiple_of(BATCH_STATE_WORDS),
            "states has {} elements, not a positive multiple of {BATCH_STATE_WORDS}",
            packed.states.len()
        );
        let slots = u32::try_from(cache.slots)?;
        let num_slices = i32::try_from(packed.num_slices)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (append_threads(cache.format()), 1, 1),
            shared_mem_bytes: 0,
        };
        let function = &self.kv_append_rows_packed[cache.data.format_idx()];
        let mut launch = stream.launch_builder(function);
        launch
            .arg(&k)
            .arg(&v)
            .arg(&packed.states)
            .arg(&packed.slices)
            .arg(&num_slices)
            .arg(&slots);
        // SAFETY: the arguments match `kv_append_rows_packed_{bf16,fp8,fp4,fp4_g32}`. Each
        // row finds its slice in `slices`, appends into that slice's live, distinct KV caches
        // (words 0 and 1 of `states`) of `slots` slots and `cache.format()`, and skips
        // overwritten rows when `row_len > slots`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Launches ONLY the ragged packed flash prefill attention kernel (without KV append)
    /// for the global query blocks listed in `block_descs`. Use
    /// [`Attention::prefill_attention_packed`] for the standard append + attention pair, or
    /// call [`Attention::append_rows_packed`] once and this method twice when a packed FP8
    /// `Auto` batch mixes slices below and above `FP8_ATTENTION_KEYS`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel inputs")]
    pub fn prefill_attention_packed_kernel(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &KvCache,
        packed: &PackedRows<'_>,
        block_descs: &CudaView<'_, u32>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        scratch: &mut PrefillScratch,
        counters: &mut CudaSlice<u32>,
        out: &mut impl DeviceOut<bf16>,
        products: Products,
    ) -> anyhow::Result<()> {
        let (q, k, v, bias, sinks) = (q.view(), k.view(), v.view(), bias.view(), sinks.view());
        let mut out = out.view_mut();
        ensure!(
            (1..=scratch.max_rows).contains(&rows),
            "prefill scratch takes 1 to {} rows, not {rows}",
            scratch.max_rows
        );
        ensure!(packed.num_slices > 0, "no packed slices");
        let total_blocks_m = block_descs.len();
        ensure!(
            (1..=PREFILL_PACKED_MAX_BLOCKS).contains(&total_blocks_m),
            "packed prefill takes 1 to {PREFILL_PACKED_MAX_BLOCKS} query blocks, not {total_blocks_m}"
        );
        check_len("q", q.len(), rows * HEADS * HEAD_DIM)?;
        check_len("k", k.len(), rows * KV_ROW)?;
        check_len("v", v.len(), rows * KV_ROW)?;
        check_len("sinks", sinks.len(), rows * HEADS)?;
        check_len("out", out.len(), rows * HEADS * HEAD_DIM)?;
        check_len(
            "slices",
            packed.slices.len(),
            packed.num_slices * PACKED_SLICE_WORDS,
        )?;
        ensure!(
            !packed.states.is_empty() && packed.states.len().is_multiple_of(BATCH_STATE_WORDS),
            "states has {} elements, not a positive multiple of {BATCH_STATE_WORDS}",
            packed.states.len()
        );
        ensure!(
            counters.len() >= total_blocks_m * KV_HEADS,
            "packed counters has {} elements, need at least {}",
            counters.len(),
            total_blocks_m * KV_HEADS
        );
        let extent = extent("bias", bias.len(), rows * HEADS)?;
        ensure!(
            extent.is_multiple_of(8),
            "prefill needs a bias extent that is a multiple of 8, not {extent}"
        );
        let slots = u32::try_from(cache.slots)?;
        let window = u32::try_from(cache.window.unwrap_or(0)).context("window too large")?;
        let total_blocks_u32 = u32::try_from(total_blocks_m)?;
        let input_keys = u32::from(cache.window.is_some());
        let function = match (&*cache.data, products) {
            (KvData::Fp8 { .. }, Products::Fp8 | Products::Fp4) => &self.prefill_packed_fp8_mma,
            _ => &self.prefill_packed[cache.data.format_idx()],
        };
        let mut launch = stream.launch_builder(function);
        launch
            .arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&packed.states)
            .arg(&packed.slices)
            .arg(block_descs)
            .arg(&bias)
            .arg(&sinks)
            .arg(&mut *scratch.partials)
            .arg(counters)
            .arg(&mut out)
            .arg(&total_blocks_u32)
            .arg(&slots)
            .arg(&window)
            .arg(&extent)
            .arg(&input_keys)
            .arg(&SCALE);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(scratch.blocks)?, 1, 1),
            block_dim: (PREFILL_BLOCK, 1, 1),
            shared_mem_bytes: PREFILL_PACKED_SHARED_BYTES,
        };
        // SAFETY: the arguments match `prefill_attention_packed_{bf16,fp8,fp8_mma,fp4,fp4_g32}`.
        // Every per-row buffer holds `rows` rows as checked above, `block_descs` names
        // `total_blocks_m <= 192` valid `(local_block_m, slice_idx)` pairs into `slices`,
        // each slice's KV caches (words 0 and 1 of `states`) match `cache.format()` and
        // `slots`, `scratch.partials` holds two slots per SM, `counters` holds at least
        // `total_blocks_m * 8` zeroed counters, and `PREFILL_PACKED_SHARED_BYTES` matches
        // the `static_assert`s in `attention_rows.cu`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Ragged packed multi-slice form of [`Attention::prefill_attention`]: appends all `rows`
    /// tokens across `packed.num_slices` slices into their own KV caches and computes their
    /// attention in one persistent grid launch across all S slices (2 launches total: 1 KV
    /// append + 1 flash attention, independent of `S`).
    #[expect(clippy::too_many_arguments, reason = "mirrors prefill_attention")]
    pub fn prefill_attention_packed(
        &self,
        stream: &CudaStream,
        q: &impl DeviceIn<bf16>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        cache: &KvCache,
        packed: &PackedRows<'_>,
        block_descs: &CudaView<'_, u32>,
        rows: usize,
        bias: &impl DeviceIn<bf16>,
        sinks: &impl DeviceIn<bf16>,
        scratch: &mut PrefillScratch,
        counters: &mut CudaSlice<u32>,
        out: &mut impl DeviceOut<bf16>,
        products: Products,
    ) -> anyhow::Result<()> {
        let sliding = cache.window.is_some();
        if !sliding {
            self.append_rows_packed(stream, cache, packed, rows, k, v)?;
        }
        self.prefill_attention_packed_kernel(
            stream,
            q,
            k,
            v,
            cache,
            packed,
            block_descs,
            rows,
            bias,
            sinks,
            scratch,
            counters,
            out,
            products,
        )?;
        if sliding {
            self.append_rows_packed(stream, cache, packed, rows, k, v)?;
        }
        Ok(())
    }
}
