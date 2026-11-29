//! Speculative decoding helpers (`src/ops/spec/spec.cu`): the verify pass's feature taps, its
//! greedy acceptance, and the rollback of the sliding rings and conv states that rejected
//! rows changed.
//!
//! The rollback kernels address every visit's state through a table of device pointers,
//! so one launch covers all visits. The buffers they point to must stay allocated while
//! the table is in use.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg as _,
};
use half::bf16;

use crate::gpu::{Cubins, DeviceIn, DeviceOut, KernelArgs, cubin};

/// Hidden width.
pub const HIDDEN: usize = 2304;
/// Width of the key and value projections.
pub const KV_DIMS: usize = 1024;
/// Feature taps per row of the bundled draft: the partial block entering visits 5, 23 and
/// 41, and the final normed hidden state.
pub const TAPS: usize = 4;
/// Most feature taps per row that a [`TapLayout`] may ask for.
pub const MAX_TAPS: usize = 8;

/// Words per row of a batched step's state table: the device addresses of the row's key
/// cache, value cache, and key, value, post-attention and post-MLP conv states.
pub const BATCH_STATE_WORDS: usize = 6;

/// Where the rows of a batched step or batched verify keep their state in one visit: each
/// sequence's line of the visit's state table (`[seqs, BATCH_STATE_WORDS]` device
/// addresses), its starting position (`[seqs]`), and consecutive rows per sequence (`1`
/// for `step_batch`, `1..=VERIFY_ROWS` for `verify_batch`).
pub struct BatchRows<'a> {
    /// One row of device addresses per sequence, with [`BATCH_STATE_WORDS`] entries.
    pub states: CudaView<'a, u64>,
    /// Starting position of each sequence.
    pub positions: CudaView<'a, u32>,
    /// Number of consecutive rows processed for each sequence.
    pub rows_per_seq: usize,
}

/// Words per entry of the packed slice table (`PackedSlice` in `packed.cuh`):
/// `[row_start, row_len, kv_start, state_idx]`.
pub const PACKED_SLICE_WORDS: usize = 4;

/// Per-visit state pointers and slice metadata for a ragged packed prefill pass:
/// `states` holds `[num_states, BATCH_STATE_WORDS]` device addresses (same layout as
/// [`BatchRows::states`]), and `slices` holds `[num_slices, PACKED_SLICE_WORDS]`
/// (`[row_start, row_len, kv_start, state_idx]`).
pub struct PackedRows<'a> {
    /// Device-address table shared by the packed slices, laid out as in
    /// [`BatchRows::states`].
    pub states: CudaView<'a, u64>,
    /// Packed slice table with [`PACKED_SLICE_WORDS`] values per slice.
    pub slices: CudaView<'a, u32>,
    /// Number of valid entries in the packed slice table.
    pub num_slices: usize,
}

/// The hidden states a draft reads for each row: the partial block entering each visit of
/// `visits`, in order, then the final normed hidden state if `final_hidden` is set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapLayout {
    /// Visit indices whose input hidden state is recorded, in output order.
    pub visits: Vec<usize>,
    /// Whether to append the final normed hidden state.
    pub final_hidden: bool,
}

impl TapLayout {
    /// The bundled draft's taps (`target_layer_ids [5, 23, 41, 48]` of `mtp_config`).
    #[must_use]
    pub fn stock() -> Self {
        Self {
            visits: vec![5, 23, 41],
            final_hidden: true,
        }
    }

    /// Taps per row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.visits.len() + usize::from(self.final_hidden)
    }

    /// Whether the layout records nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for TapLayout {
    fn default() -> Self {
        Self::stock()
    }
}
/// Most rows one verify takes: the anchor and up to 7 drafts.
pub const VERIFY_ROWS: usize = 8;
const _: () = assert!(VERIFY_ROWS == siphon::memory::VERIFY_ROWS);
/// Most rows one batched step takes, one per sequence.
pub const BATCH_ROWS: usize = 64;
const _: () = assert!(BATCH_ROWS == siphon::memory::BATCH_ROWS);
/// Most total rows (`seqs * width`) one batched verify takes.
pub const BATCH_VERIFY_MAX_ROWS: usize = 512;
const _: () = assert!(BATCH_VERIFY_MAX_ROWS == siphon::memory::BATCH_VERIFY_MAX_ROWS);
/// Conv state rows per stream.
pub const STATE_ROWS: usize = 3;
/// Conv streams per visit: keys, values, post-attention and post-MLP.
pub const STREAMS: usize = 4;
/// One row of a visit's conv inputs: keys, values, post-attention and post-MLP.
pub const VISIT_CHANNELS: usize = 2 * KV_DIMS + 2 * HIDDEN;
/// Channels of each conv stream.
pub const STREAM_DIMS: [usize; STREAMS] = [KV_DIMS, KV_DIMS, HIDDEN, HIDDEN];
/// I32 values of an acceptance result: the accepted count, the verify tokens and the
/// argmax of each row.
pub const RESULT_LEN: usize = 1 + 2 * VERIFY_ROWS;
/// Vectorized in-place conv rollback geometry: 8 channels per thread (`uint4` + 2x `float4`),
/// 96 threads per block, 3 blocks cover `HIDDEN = 2304`.
const ROLLBACK_VEC: usize = 8;
const ROLLBACK_THREADS: u32 = 96;
const STATE_BLOCKS: u32 = 3;
const _: () = assert!(STATE_BLOCKS as usize * ROLLBACK_THREADS as usize * ROLLBACK_VEC == HIDDEN);
const _: () = assert!(KV_DIMS.is_multiple_of(ROLLBACK_VEC));
const _: () = assert!(VISIT_CHANNELS.is_multiple_of(ROLLBACK_VEC));

fn check_len(name: &str, len: usize, want: usize) -> anyhow::Result<()> {
    ensure!(len == want, "{name} has {len} elements, expected {want}");
    Ok(())
}

/// CUDA entry points for verify acceptance, feature taps, and cache rollback.
#[derive(Debug)]
pub struct Spec {
    copy_tap: CudaFunction,
    conv_rollback: CudaFunction,
    ring_backup: CudaFunction,
    ring_restore: CudaFunction,
    accept_greedy: CudaFunction,
    accept_margin: CudaFunction,
    accept_beta: CudaFunction,
    conv_rollback_batch: CudaFunction,
    ring_backup_batch: CudaFunction,
    ring_restore_batch: CudaFunction,
    accept_greedy_batch: CudaFunction,
    accept_margin_batch: CudaFunction,
    accept_beta_batch: CudaFunction,
    pack_verify_tokens_batch: CudaFunction,
    accept_tree: CudaFunction,
    accept_tree_beta: CudaFunction,
    kv_commit_tree: CudaFunction,
    conv_commit_tree: CudaFunction,
    taps_compact_tree: CudaFunction,
    prepare_verify: CudaFunction,
}

impl Spec {
    /// Loads the speculation kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "spec", cubin!("spec"))?;
        let f = |name: &str| module.load_function(name);
        Ok(Self {
            copy_tap: f("copy_tap")?,
            conv_rollback: f("conv_rollback")?,
            ring_backup: f("ring_backup")?,
            ring_restore: f("ring_restore")?,
            accept_greedy: f("accept_greedy")?,
            accept_margin: f("accept_margin")?,
            accept_beta: f("accept_beta")?,
            conv_rollback_batch: f("conv_rollback_batch")?,
            ring_backup_batch: f("ring_backup_batch")?,
            ring_restore_batch: f("ring_restore_batch")?,
            accept_greedy_batch: f("accept_greedy_batch")?,
            accept_margin_batch: f("accept_margin_batch")?,
            accept_beta_batch: f("accept_beta_batch")?,
            pack_verify_tokens_batch: f("pack_verify_tokens_batch")?,
            accept_tree: f("accept_tree")?,
            accept_tree_beta: f("accept_tree_beta")?,
            kv_commit_tree: f("kv_commit_tree")?,
            conv_commit_tree: f("conv_commit_tree")?,
            taps_compact_tree: f("taps_compact_tree")?,
            prepare_verify: f("prepare_verify")?,
        })
    }

    /// Populates `tokens[0..rows]` from device `anchor` + `drafts` and writes `start_val`
    /// and `keep_val` by value in one tiny PDL kernel, avoiding 4 separate H2D/D2D memcpys.
    #[expect(clippy::too_many_arguments, reason = "mirrors prepare_verify kernel")]
    pub fn prepare_verify(
        &self,
        stream: &CudaStream,
        anchor: &CudaSlice<i32>,
        drafts: Option<&CudaView<'_, i32>>,
        rows: usize,
        start_val: u32,
        keep_val: u32,
        tokens: &mut CudaSlice<i32>,
        start_out: &mut CudaSlice<u32>,
        keep_out: &mut CudaSlice<u32>,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("anchor", anchor.len(), 1)?;
        if let Some(d) = drafts {
            check_len("drafts", d.len(), rows - 1)?;
        } else {
            ensure!(rows == 1, "drafts missing for {rows} verify rows");
        }
        ensure!(tokens.len() >= rows, "tokens buffer too short");
        check_len("start_out", start_out.len(), 1)?;
        check_len("keep_out", keep_out.len(), 1)?;
        let mut args = KernelArgs::default();
        args.ptr(anchor, stream)
            .opt(drafts, stream)
            .i32(i32::try_from(rows)?)
            .u32(start_val)
            .u32(keep_val)
            .ptr_mut(tokens, stream)
            .ptr_mut(start_out, stream)
            .ptr_mut(keep_out, stream);
        // SAFETY: arguments match `prepare_verify`; all lengths are validated above, and the
        // kernel calls `pdl_wait()` before reading `anchor` or `drafts`.
        unsafe { args.launch_pdl(stream, &self.prepare_verify, one_block(32)) }
    }

    /// Copies the rows of `src` `[rows, 2304]` into tap `tap` of `taps`
    /// `[rows, count, 2304]`.
    pub fn copy_tap(
        &self,
        stream: &CudaStream,
        src: &impl DeviceIn<bf16>,
        taps: &mut impl DeviceOut<bf16>,
        tap: usize,
        count: usize,
    ) -> anyhow::Result<()> {
        let (src, mut taps) = (src.view(), taps.view_mut());
        ensure!(
            tap < count && count <= MAX_TAPS,
            "tap {tap} of {count}, at most {MAX_TAPS}"
        );
        ensure!(
            src.len().is_multiple_of(HIDDEN) && !src.is_empty(),
            "src has {} elements, not rows of {HIDDEN}",
            src.len()
        );
        let rows = src.len() / HIDDEN;
        check_len("taps", taps.len(), rows * count * HIDDEN)?;
        let tap = i32::try_from(tap)?;
        let count = i32::try_from(count)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (u32::try_from(HIDDEN / 8)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&src, stream)
            .ptr_mut(&mut taps, stream)
            .i32(tap)
            .i32(count);
        // SAFETY: the arguments match `copy_tap(const bf16*, bf16*, int, int)`; block `r`
        // reads row `r` of `src` and writes row `r`, tap `tap` of `taps`, both checked to
        // exist, and the kernel calls `pdl_wait()` before reading `src`.
        unsafe { args.launch_pdl(stream, &self.copy_tap, config) }
    }

    /// Shifts every conv state in place to rows `keep .. keep + 3` of its pre-verify state
    /// followed by its recorded inputs, where `keep` is `result[0] + 1`. `states` holds the
    /// device addresses of the states, F32 `[3, dims]` each, 4 per visit in the order of
    /// [`STREAM_DIMS`]. `inputs` is `[visits, 8, 6656]`.
    pub fn conv_rollback(
        &self,
        stream: &CudaStream,
        states: &CudaSlice<u64>,
        inputs: &CudaSlice<bf16>,
        result: &CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let visits = visits(states)?;
        check_len(
            "inputs",
            inputs.len(),
            visits * VERIFY_ROWS * VISIT_CHANNELS,
        )?;
        check_len("result", result.len(), RESULT_LEN)?;
        let mut args = KernelArgs::default();
        args.ptr(states, stream)
            .ptr(inputs, stream)
            .ptr(result, stream);
        // SAFETY: the arguments match `conv_rollback(const unsigned long long*, const bf16*,
        // const int*)`. The caller vouches that each address in `states` is a live 16-byte
        // aligned F32 [3, dims] buffer of the stream's dims, and that `result[0]` is in
        // `0..VERIFY_ROWS`, which the acceptance kernel guarantees; the kernel calls
        // `pdl_wait()` before reading any buffer and shifts each state in place.
        unsafe { args.launch_pdl(stream, &self.conv_rollback, state_config(visits)?) }
    }

    /// Saves the slots that rows `0..rows` of a verify at `start` will overwrite in each
    /// sliding ring: slot `(start + j) % slots` of the keys and values whose addresses
    /// `rings` holds, a keys and a values address per visit, `row_bytes` per slot (`2048`
    /// for BF16, `1024` for FP8). `backup` is `[visits, 8, 2, row_bytes]` bytes.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn ring_backup(
        &self,
        stream: &CudaStream,
        rings: &CudaSlice<u64>,
        slots: usize,
        start: &CudaSlice<u32>,
        rows: usize,
        backup: &mut CudaSlice<u8>,
        row_bytes: usize,
    ) -> anyhow::Result<()> {
        let (config, slots, row_bytes) =
            ring_config(rings, slots, start, rows, backup.len(), row_bytes)?;
        let mut args = KernelArgs::default();
        args.ptr(rings, stream)
            .u32(slots)
            .ptr(start, stream)
            .ptr_mut(backup, stream)
            .u32(row_bytes);
        // SAFETY: the arguments match `ring_backup(const unsigned long long*, unsigned, const
        // unsigned*, uint8_t*, unsigned)`. The caller vouches that `rings` holds the addresses
        // of rings of `slots` rows of `row_bytes` bytes; block (j, v) reads one slot below
        // `slots` of visit `v` and writes row `j` of visit `v` in `backup`, which holds 8 rows
        // per visit, after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.ring_backup, config) }
    }

    /// Puts back the slots of the rows after `result[0]` from [`Self::ring_backup`]'s copy.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn ring_restore(
        &self,
        stream: &CudaStream,
        rings: &CudaSlice<u64>,
        slots: usize,
        start: &CudaSlice<u32>,
        rows: usize,
        backup: &CudaSlice<u8>,
        result: &CudaSlice<i32>,
        row_bytes: usize,
    ) -> anyhow::Result<()> {
        let (config, slots, row_bytes) =
            ring_config(rings, slots, start, rows, backup.len(), row_bytes)?;
        check_len("result", result.len(), RESULT_LEN)?;
        let mut args = KernelArgs::default();
        args.ptr(rings, stream)
            .u32(slots)
            .ptr(start, stream)
            .ptr(backup, stream)
            .ptr(result, stream)
            .u32(row_bytes);
        // SAFETY: the arguments match `ring_restore(const unsigned long long*, unsigned, const
        // unsigned*, const uint8_t*, const int*, unsigned)`, with the same bounds as
        // `ring_backup`, and the kernel calls `pdl_wait()` before reading `result` or `backup`.
        unsafe { args.launch_pdl(stream, &self.ring_restore, config) }
    }

    /// Greedy acceptance of a verify of `rows` rows: `tokens` holds the anchor and the
    /// drafts, `argmax` each row's greedy token. Keeps the longest run of drafts that match
    /// the previous row's argmax, or exactly `keep - 1` drafts when `keep` holds a nonzero
    /// value. Writes `[accepted, tokens, argmax]` to `result` and the next anchor,
    /// `argmax[accepted]`, to `anchor`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_greedy(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        keep: &CudaSlice<u32>,
        rows: usize,
        result: &mut CudaSlice<i32>,
        anchor: &mut CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax) = (tokens.view(), argmax.view());
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), rows)?;
        check_len("argmax", argmax.len(), rows)?;
        check_len("keep", keep.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("anchor", anchor.len(), 1)?;
        let rows = i32::try_from(rows)?;
        let mut args = KernelArgs::default();
        args.ptr(&tokens, stream)
            .ptr(&argmax, stream)
            .ptr(keep, stream)
            .i32(rows)
            .ptr_mut(result, stream)
            .ptr_mut(anchor, stream);
        // SAFETY: the arguments match `accept_greedy(const int*, const int*, const unsigned*,
        // int, int*, int*)`; the one thread reads `rows` tokens and argmax values after
        // `pdl_wait()` and writes at most `RESULT_LEN` results and one anchor.
        unsafe { args.launch_pdl(stream, &self.accept_greedy, one_block(1)) }
    }

    /// Margin-tolerant acceptance of a verify of `rows` rows: like [`Self::accept_greedy`],
    /// but also accepts a draft token whose softcapped target logit in `logits`
    /// (`[rows, vocab]`) is within `margin` of the target's chosen token (`argmax[accepted]`).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_margin(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        logits: &impl DeviceIn<f32>,
        vocab: usize,
        keep: &CudaSlice<u32>,
        rows: usize,
        margin: f32,
        result: &mut CudaSlice<i32>,
        anchor: &mut CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax, logits) = (tokens.view(), argmax.view(), logits.view());
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        ensure!(vocab > 0, "vocab must be positive");
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "margin must be finite and non-negative, got {margin}"
        );
        check_len("tokens", tokens.len(), rows)?;
        check_len("argmax", argmax.len(), rows)?;
        check_len("logits", logits.len(), rows * vocab)?;
        check_len("keep", keep.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("anchor", anchor.len(), 1)?;
        let vocab_arg = i32::try_from(vocab)?;
        let rows_arg = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.accept_margin);
        launch
            .arg(&tokens)
            .arg(&argmax)
            .arg(&logits)
            .arg(&vocab_arg)
            .arg(keep)
            .arg(&rows_arg)
            .arg(&margin)
            .arg(result)
            .arg(anchor);
        // SAFETY: the arguments match `accept_margin(const int*, const int*, const float*,
        // int, const unsigned*, int, float, int*, int*)`; the one thread reads `rows` tokens
        // and argmax values, bounds-checks indices against `vocab` before indexing `logits`
        // (`rows * vocab` floats), and writes at most `RESULT_LEN` results and one anchor.
        unsafe { launch.launch(one_block(1)) }?;
        Ok(())
    }

    /// Beta-relaxed / maximal-coupling acceptance of a verify of `rows` rows: accepts the
    /// longest prefix where `accept_flag[j] == 1` (sampling accepted) or (`accept_flag[j] < 0`
    /// and `tokens[j + 1] == argmax[j]` for greedy rows).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_beta(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        accept_flag: &impl DeviceIn<i32>,
        keep: &CudaSlice<u32>,
        rows: usize,
        result: &mut CudaSlice<i32>,
        anchor: &mut CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax, accept_flag) = (tokens.view(), argmax.view(), accept_flag.view());
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), rows)?;
        check_len("argmax", argmax.len(), rows)?;
        check_len("accept_flag", accept_flag.len(), rows)?;
        check_len("keep", keep.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("anchor", anchor.len(), 1)?;
        let mut args = KernelArgs::default();
        args.ptr(&tokens, stream)
            .ptr(&argmax, stream)
            .ptr(&accept_flag, stream)
            .ptr(keep, stream)
            .i32(i32::try_from(rows)?)
            .ptr_mut(result, stream)
            .ptr_mut(anchor, stream);
        // SAFETY: matches `accept_beta(const int*, const int*, const int*, const unsigned*,
        // int, int*, int*)`; reads `rows` entries after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.accept_beta, one_block(1)) }
    }

    /// Batched [`Self::conv_rollback`]: shifts every `(visit, seq)` conv state in place from
    /// its pre-verify values and `inputs` (`[visits, max_seqs, 8, VISIT_CHANNELS]`) using
    /// `results` (`[seqs, RESULT_LEN]`).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn conv_rollback_batch(
        &self,
        stream: &CudaStream,
        tables: &CudaSlice<u64>,
        visits: usize,
        max_seqs: usize,
        seqs: usize,
        inputs: &CudaSlice<bf16>,
        results: &CudaView<'_, i32>,
    ) -> anyhow::Result<()> {
        ensure!(
            visits > 0 && seqs > 0 && seqs <= max_seqs,
            "invalid batch verify dims"
        );
        check_len(
            "tables",
            tables.len(),
            visits * max_seqs * BATCH_STATE_WORDS,
        )?;
        check_len(
            "inputs",
            inputs.len(),
            visits * max_seqs * VERIFY_ROWS * VISIT_CHANNELS,
        )?;
        check_len("results", results.len(), seqs * RESULT_LEN)?;
        let max_seqs_arg = i32::try_from(max_seqs)?;
        let seqs_arg = i32::try_from(seqs)?;
        let mut args = KernelArgs::default();
        args.ptr(tables, stream)
            .i32(max_seqs_arg)
            .i32(seqs_arg)
            .ptr(inputs, stream)
            .ptr(results, stream);
        // SAFETY: the arguments match `conv_rollback_batch(const unsigned long long*, int, int,
        // const bf16*, const int*)`; `tables` holds distinct live 16-byte aligned conv state
        // addresses for `seqs <= max_seqs` across `visits`, `results[seq * RESULT_LEN]` is in
        // `0..VERIFY_ROWS`, and the kernel calls `pdl_wait()` before reading any buffer.
        unsafe {
            args.launch_pdl(
                stream,
                &self.conv_rollback_batch,
                state_config(visits * seqs)?,
            )
        }
    }

    /// Batched [`Self::ring_backup`]: saves the `rows` (`1..=VERIFY_ROWS`) ring slots per
    /// sequence across `sliding_visits` for `seqs` sequences.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn ring_backup_batch(
        &self,
        stream: &CudaStream,
        tables: &CudaSlice<u64>,
        sliding_visits: &CudaSlice<i32>,
        visits: usize,
        max_seqs: usize,
        seqs: usize,
        slots: usize,
        positions: &CudaView<'_, u32>,
        rows: usize,
        backup: &mut CudaSlice<u8>,
        row_bytes: usize,
    ) -> anyhow::Result<()> {
        let (config, max_seqs_arg, slots_arg, row_bytes_arg) = ring_batch_config(
            tables.len(),
            sliding_visits.len(),
            visits,
            max_seqs,
            seqs,
            slots,
            positions.len(),
            rows,
            backup.len(),
            row_bytes,
        )?;
        let mut args = KernelArgs::default();
        args.ptr(tables, stream)
            .ptr(sliding_visits, stream)
            .i32(max_seqs_arg)
            .u32(slots_arg)
            .ptr(positions, stream)
            .ptr_mut(backup, stream)
            .u32(row_bytes_arg);
        // SAFETY: the arguments match `ring_backup_batch(const unsigned long long*, const int*,
        // int, unsigned, const unsigned*, uint8_t*, unsigned)`. Every sliding visit index in
        // `sliding_visits` is below `visits` and points to live `[slots, row_bytes]` ring pairs,
        // and the kernel calls `pdl_wait()` before reading any buffer.
        unsafe { args.launch_pdl(stream, &self.ring_backup_batch, config) }
    }

    /// Batched [`Self::ring_restore`]: puts back rejected ring slots (`j > results[seq, 0]`).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn ring_restore_batch(
        &self,
        stream: &CudaStream,
        tables: &CudaSlice<u64>,
        sliding_visits: &CudaSlice<i32>,
        visits: usize,
        max_seqs: usize,
        seqs: usize,
        slots: usize,
        positions: &CudaView<'_, u32>,
        rows: usize,
        backup: &CudaSlice<u8>,
        results: &CudaView<'_, i32>,
        row_bytes: usize,
    ) -> anyhow::Result<()> {
        let (config, max_seqs_arg, slots_arg, row_bytes_arg) = ring_batch_config(
            tables.len(),
            sliding_visits.len(),
            visits,
            max_seqs,
            seqs,
            slots,
            positions.len(),
            rows,
            backup.len(),
            row_bytes,
        )?;
        check_len("results", results.len(), seqs * RESULT_LEN)?;
        let mut args = KernelArgs::default();
        args.ptr(tables, stream)
            .ptr(sliding_visits, stream)
            .i32(max_seqs_arg)
            .u32(slots_arg)
            .ptr(positions, stream)
            .ptr(backup, stream)
            .ptr(results, stream)
            .u32(row_bytes_arg);
        // SAFETY: the arguments match `ring_restore_batch(const unsigned long long*, const
        // int*, int, unsigned, const unsigned*, const uint8_t*, const int*, unsigned)`, and
        // the kernel calls `pdl_wait()` before reading any buffer.
        unsafe { args.launch_pdl(stream, &self.ring_restore_batch, config) }
    }

    /// Batched [`Self::accept_greedy`] for `seqs` sequences, each verifying `rows` tokens.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_greedy_batch(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        keep: &CudaView<'_, u32>,
        seqs: usize,
        rows: usize,
        results: &mut CudaViewMut<'_, i32>,
        anchors: &mut CudaViewMut<'_, i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax) = (tokens.view(), argmax.view());
        ensure!(seqs > 0, "no sequences");
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), seqs * rows)?;
        check_len("argmax", argmax.len(), seqs * rows)?;
        check_len("keep", keep.len(), seqs)?;
        check_len("results", results.len(), seqs * RESULT_LEN)?;
        check_len("anchors", anchors.len(), seqs)?;
        let rows_arg = i32::try_from(rows)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(seqs)?, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&tokens, stream)
            .ptr(&argmax, stream)
            .ptr(keep, stream)
            .i32(rows_arg)
            .ptr_mut(results, stream)
            .ptr_mut(anchors, stream);
        // SAFETY: the arguments match `accept_greedy_batch(const int*, const int*, const
        // unsigned*, int, int*, int*)`; block `seq` accesses its own slice of each buffer
        // after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.accept_greedy_batch, config) }
    }

    /// Batched [`Self::accept_margin`] for `seqs` sequences, each verifying `rows` tokens.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_margin_batch(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        logits: &impl DeviceIn<f32>,
        vocab: usize,
        keep: &CudaView<'_, u32>,
        seqs: usize,
        rows: usize,
        margin: f32,
        results: &mut CudaViewMut<'_, i32>,
        anchors: &mut CudaViewMut<'_, i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax, logits) = (tokens.view(), argmax.view(), logits.view());
        ensure!(seqs > 0, "no sequences");
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        ensure!(vocab > 0, "vocab must be positive");
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "margin must be finite and non-negative, got {margin}"
        );
        check_len("tokens", tokens.len(), seqs * rows)?;
        check_len("argmax", argmax.len(), seqs * rows)?;
        check_len("logits", logits.len(), seqs * rows * vocab)?;
        check_len("keep", keep.len(), seqs)?;
        check_len("results", results.len(), seqs * RESULT_LEN)?;
        check_len("anchors", anchors.len(), seqs)?;
        let vocab_arg = i32::try_from(vocab)?;
        let rows_arg = i32::try_from(rows)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(seqs)?, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.accept_margin_batch);
        launch
            .arg(&tokens)
            .arg(&argmax)
            .arg(&logits)
            .arg(&vocab_arg)
            .arg(keep)
            .arg(&rows_arg)
            .arg(&margin)
            .arg(results)
            .arg(anchors);
        // SAFETY: the arguments match `accept_margin_batch(const int*, const int*, const
        // float*, int, const unsigned*, int, float, int*, int*)`; block `seq` accesses its
        // own slice of each buffer and bounds-checks token indices against `vocab`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Batched [`Self::accept_beta`] for `seqs` sequences, each verifying `rows` tokens.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_beta_batch(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        accept_flags: &impl DeviceIn<i32>,
        keep: &CudaView<'_, u32>,
        seqs: usize,
        rows: usize,
        results: &mut CudaViewMut<'_, i32>,
        anchors: &mut CudaViewMut<'_, i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax, accept_flags) = (tokens.view(), argmax.view(), accept_flags.view());
        ensure!(seqs > 0, "no sequences");
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), seqs * rows)?;
        check_len("argmax", argmax.len(), seqs * rows)?;
        check_len("accept_flags", accept_flags.len(), seqs * rows)?;
        check_len("keep", keep.len(), seqs)?;
        check_len("results", results.len(), seqs * RESULT_LEN)?;
        check_len("anchors", anchors.len(), seqs)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(seqs)?, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&tokens, stream)
            .ptr(&argmax, stream)
            .ptr(&accept_flags, stream)
            .ptr(keep, stream)
            .i32(i32::try_from(rows)?)
            .ptr_mut(results, stream)
            .ptr_mut(anchors, stream);
        // SAFETY: matches `accept_beta_batch(const int*, const int*, const int*, const
        // unsigned*, int, int*, int*)`; block `seq` accesses its slice after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.accept_beta_batch, config) }
    }

    /// Packs `[seqs, VERIFY_ROWS]` drafted verify tokens in `src` into contiguous
    /// `[seqs, width]` rows in `dst` on the device using a single PDL block.
    pub fn pack_verify_tokens_batch(
        &self,
        stream: &CudaStream,
        src: &impl DeviceIn<i32>,
        dst: &mut impl DeviceOut<i32>,
        seqs: usize,
        width: usize,
    ) -> anyhow::Result<()> {
        let (src, mut dst) = (src.view(), dst.view_mut());
        ensure!(seqs > 0, "no sequences");
        ensure!(
            (1..=VERIFY_ROWS).contains(&width),
            "{width} width, expected 1 to {VERIFY_ROWS}"
        );
        ensure!(
            src.len() >= seqs * VERIFY_ROWS,
            "src has {} elements, expected at least {}",
            src.len(),
            seqs * VERIFY_ROWS
        );
        ensure!(
            dst.len() >= seqs * width,
            "dst has {} elements, expected at least {}",
            dst.len(),
            seqs * width
        );
        let seqs_arg = i32::try_from(seqs)?;
        let width_arg = i32::try_from(width)?;
        let mut args = KernelArgs::default();
        args.ptr(&src, stream)
            .ptr_mut(&mut dst, stream)
            .i32(seqs_arg)
            .i32(width_arg);
        // SAFETY: the arguments match `pack_verify_tokens_batch(const int*, int*, int, int)`.
        // The kernel reads only indices below `seqs * VERIFY_ROWS` in `src` and writes only
        // indices below `seqs * width` in `dst`, after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.pack_verify_tokens_batch, one_block(256)) }?;
        Ok(())
    }

    /// Tree acceptance over `rows` (`1..=VERIFY_ROWS`) nodes in topological order: walks
    /// from root 0 checking `primary_child[u]` then `secondary_child[u]` against
    /// `argmax[u]`, or forces `forced_path[0..*forced_len]` when `*forced_len != 0`.
    /// Writes `[accepted, tokens[0..rows], argmax[0..rows]]` to `result`, the winning node
    /// indices `path[0..=accepted]`, and the next anchor `argmax[path[accepted]]`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_tree(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        primary_child: &CudaSlice<i32>,
        secondary_child: &CudaSlice<i32>,
        forced_path: &CudaSlice<i32>,
        forced_len: &CudaSlice<u32>,
        rows: usize,
        result: &mut CudaSlice<i32>,
        path: &mut CudaSlice<i32>,
        anchor: &mut CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax) = (tokens.view(), argmax.view());
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), rows)?;
        check_len("argmax", argmax.len(), rows)?;
        check_len("primary_child", primary_child.len(), VERIFY_ROWS)?;
        check_len("secondary_child", secondary_child.len(), VERIFY_ROWS)?;
        check_len("forced_path", forced_path.len(), VERIFY_ROWS)?;
        check_len("forced_len", forced_len.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("path", path.len(), VERIFY_ROWS)?;
        check_len("anchor", anchor.len(), 1)?;
        let m = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.accept_tree);
        launch
            .arg(&tokens)
            .arg(&argmax)
            .arg(primary_child)
            .arg(secondary_child)
            .arg(forced_path)
            .arg(forced_len)
            .arg(&m)
            .arg(result)
            .arg(path)
            .arg(anchor);
        // SAFETY: matches `accept_tree(const int*, const int*, const int*, const int*,
        // const int*, const unsigned*, int, int*, int*, int*)`; all buffers have the sizes
        // checked above.
        unsafe { launch.launch(one_block(1)) }?;
        Ok(())
    }

    /// Beta-relaxed / maximal-coupling tree acceptance over `rows` (`1..=VERIFY_ROWS`)
    /// nodes in topological order: follows `accept_flag[u]` (`1` primary, `2` secondary,
    /// `0` stop, `-1` greedy comparison), or forces `forced_path[0..*forced_len]` when
    /// `*forced_len != 0`. Writes `result`, `path[0..=accepted]`, and `anchor`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn accept_tree_beta(
        &self,
        stream: &CudaStream,
        tokens: &impl DeviceIn<i32>,
        argmax: &impl DeviceIn<i32>,
        accept_flag: &impl DeviceIn<i32>,
        primary_child: &CudaSlice<i32>,
        secondary_child: &CudaSlice<i32>,
        forced_path: &CudaSlice<i32>,
        forced_len: &CudaSlice<u32>,
        rows: usize,
        result: &mut CudaSlice<i32>,
        path: &mut CudaSlice<i32>,
        anchor: &mut CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let (tokens, argmax, accept_flag) = (tokens.view(), argmax.view(), accept_flag.view());
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "{rows} rows, expected 1 to {VERIFY_ROWS}"
        );
        check_len("tokens", tokens.len(), rows)?;
        check_len("argmax", argmax.len(), rows)?;
        check_len("accept_flag", accept_flag.len(), rows)?;
        check_len("primary_child", primary_child.len(), VERIFY_ROWS)?;
        check_len("secondary_child", secondary_child.len(), VERIFY_ROWS)?;
        check_len("forced_path", forced_path.len(), VERIFY_ROWS)?;
        check_len("forced_len", forced_len.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("path", path.len(), VERIFY_ROWS)?;
        check_len("anchor", anchor.len(), 1)?;
        let m = i32::try_from(rows)?;
        let mut args = KernelArgs::default();
        args.ptr(&tokens, stream)
            .ptr(&argmax, stream)
            .ptr(&accept_flag, stream)
            .ptr(primary_child, stream)
            .ptr(secondary_child, stream)
            .ptr(forced_path, stream)
            .ptr(forced_len, stream)
            .i32(m)
            .ptr_mut(result, stream)
            .ptr_mut(path, stream)
            .ptr_mut(anchor, stream);
        // SAFETY: matches `accept_tree_beta`; all buffers have the checked sizes and reads
        // wait at `pdl_wait()`.
        unsafe { args.launch_pdl(stream, &self.accept_tree_beta, one_block(1)) }?;
        Ok(())
    }

    /// Commits the winning tree path `path[0..=result[0]]` from each visit's staged K/V
    /// buffers into its KV cache (sliding and global, BF16/FP8/NVFP4).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn kv_commit_tree(
        &self,
        stream: &CudaStream,
        caches: &CudaSlice<u64>,
        stages: &CudaSlice<u64>,
        slots: &CudaSlice<u32>,
        row_bytes: &CudaSlice<u32>,
        start: &CudaSlice<u32>,
        result: &CudaSlice<i32>,
        path: &CudaSlice<i32>,
        max_depth_plus_1: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            caches.len().is_multiple_of(2) && !caches.is_empty(),
            "{} cache addresses, not pairs",
            caches.len()
        );
        let visits = caches.len() / 2;
        check_len("stages", stages.len(), 2 * visits)?;
        check_len("slots", slots.len(), visits)?;
        check_len("row_bytes", row_bytes.len(), visits)?;
        check_len("start", start.len(), 1)?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("path", path.len(), VERIFY_ROWS)?;
        ensure!(
            (1..=VERIFY_ROWS).contains(&max_depth_plus_1),
            "max_depth_plus_1 {max_depth_plus_1}, expected 1 to {VERIFY_ROWS}"
        );
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(max_depth_plus_1)?,
                u32::try_from(visits).context("too many visits")?,
                1,
            ),
            block_dim: (u32::try_from(KV_DIMS / 8)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.kv_commit_tree);
        launch
            .arg(caches)
            .arg(stages)
            .arg(slots)
            .arg(row_bytes)
            .arg(start)
            .arg(result)
            .arg(path);
        // SAFETY: matches `kv_commit_tree`; `caches` and `stages` point to live visit
        // buffers of `slots[v]` and 8 rows of `row_bytes[v]` bytes (each a multiple of 16,
        // at most 2048), and `path[0..=result[0]]` holds valid row indices below `VERIFY_ROWS`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Commits every visit's four conv states in place along the winning tree path
    /// `path[0..=result[0]]` from `[state (3 rows); inputs[path[..]]]`.
    pub fn conv_commit_tree(
        &self,
        stream: &CudaStream,
        states: &CudaSlice<u64>,
        inputs: &CudaSlice<bf16>,
        result: &CudaSlice<i32>,
        path: &CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let visits = visits(states)?;
        check_len(
            "inputs",
            inputs.len(),
            visits * VERIFY_ROWS * VISIT_CHANNELS,
        )?;
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("path", path.len(), VERIFY_ROWS)?;
        let mut args = KernelArgs::default();
        args.ptr(states, stream)
            .ptr(inputs, stream)
            .ptr(result, stream)
            .ptr(path, stream);
        // SAFETY: matches `conv_commit_tree(const unsigned long long*, const bf16*,
        // const int*, const int*)`; bounds match `conv_rollback` and `path` holds valid
        // indices below `VERIFY_ROWS` up to `result[0]`.
        unsafe { args.launch_pdl(stream, &self.conv_commit_tree, state_config(visits)?) }?;
        Ok(())
    }

    /// Compacts feature taps along the winning path `path[0..=result[0]]` into contiguous
    /// rows `0..=result[0]` of `dst_taps`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn taps_compact_tree(
        &self,
        stream: &CudaStream,
        src_taps: &impl DeviceIn<bf16>,
        dst_taps: &mut impl DeviceOut<bf16>,
        result: &CudaSlice<i32>,
        path: &CudaSlice<i32>,
        tap_count: usize,
        max_depth_plus_1: usize,
    ) -> anyhow::Result<()> {
        let (src_taps, mut dst_taps) = (src_taps.view(), dst_taps.view_mut());
        ensure!(
            (1..=MAX_TAPS).contains(&tap_count) && (1..=VERIFY_ROWS).contains(&max_depth_plus_1),
            "invalid taps_compact_tree dims: tap_count={tap_count}, max_depth_plus_1={max_depth_plus_1}"
        );
        ensure!(
            src_taps.len() >= tap_count * HIDDEN
                && src_taps.len().is_multiple_of(tap_count * HIDDEN),
            "src_taps has {} elements, not rows of {} x {HIDDEN}",
            src_taps.len(),
            tap_count
        );
        ensure!(
            dst_taps.len() >= max_depth_plus_1 * tap_count * HIDDEN,
            "dst_taps has {} elements, need at least {}",
            dst_taps.len(),
            max_depth_plus_1 * tap_count * HIDDEN
        );
        check_len("result", result.len(), RESULT_LEN)?;
        check_len("path", path.len(), VERIFY_ROWS)?;
        let tap_count_arg = i32::try_from(tap_count)?;
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(max_depth_plus_1)?,
                u32::try_from(tap_count)?,
                1,
            ),
            block_dim: (u32::try_from(HIDDEN / 8)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.taps_compact_tree);
        launch
            .arg(&src_taps)
            .arg(&mut dst_taps)
            .arg(result)
            .arg(path)
            .arg(&tap_count_arg);
        // SAFETY: matches `taps_compact_tree(const bf16*, bf16*, const int*, const int*,
        // int)`; each block copies one hidden vector of 2304 bf16 (288 x 8).
        unsafe { launch.launch(config) }?;
        Ok(())
    }
}

/// One block of `threads` threads.
fn one_block(threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Visits in a table of conv state addresses, 4 per visit.
fn visits(states: &CudaSlice<u64>) -> anyhow::Result<usize> {
    ensure!(
        states.len().is_multiple_of(STREAMS) && !states.is_empty(),
        "{} state addresses, not a positive multiple of {STREAMS}",
        states.len()
    );
    Ok(states.len() / STREAMS)
}

fn state_config(visits: usize) -> anyhow::Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (
            STATE_BLOCKS,
            u32::try_from(STREAMS)?,
            u32::try_from(visits).context("too many visits")?,
        ),
        block_dim: (ROLLBACK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn ring_config(
    rings: &CudaSlice<u64>,
    slots: usize,
    start: &CudaSlice<u32>,
    rows: usize,
    backup_len: usize,
    row_bytes: usize,
) -> anyhow::Result<(LaunchConfig, u32, u32)> {
    ensure!(
        rings.len().is_multiple_of(2) && !rings.is_empty(),
        "{} ring addresses, not pairs",
        rings.len()
    );
    let visits = rings.len() / 2;
    ensure!(
        (1..=VERIFY_ROWS).contains(&rows),
        "{rows} rows, expected 1 to {VERIFY_ROWS}"
    );
    ensure!(
        row_bytes == crate::ops::attention::FP4_G32_ROW
            || row_bytes == crate::ops::attention::FP4_ROW
            || row_bytes == KV_DIMS
            || row_bytes == 2 * KV_DIMS,
        "ring row_bytes {row_bytes}, expected {}, {}, {KV_DIMS} or {}",
        crate::ops::attention::FP4_G32_ROW,
        crate::ops::attention::FP4_ROW,
        2 * KV_DIMS
    );
    check_len("start", start.len(), 1)?;
    check_len("backup", backup_len, visits * VERIFY_ROWS * 2 * row_bytes)?;
    let config = LaunchConfig {
        grid_dim: (u32::try_from(rows)?, u32::try_from(visits)?, 1),
        block_dim: (u32::try_from(row_bytes / 16)?, 1, 1),
        shared_mem_bytes: 0,
    };
    Ok((
        config,
        u32::try_from(slots).context("too many slots")?,
        u32::try_from(row_bytes).context("row_bytes too large")?,
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates ring_backup_batch args"
)]
fn ring_batch_config(
    tables_len: usize,
    num_sliding: usize,
    visits: usize,
    max_seqs: usize,
    seqs: usize,
    slots: usize,
    positions_len: usize,
    rows: usize,
    backup_len: usize,
    row_bytes: usize,
) -> anyhow::Result<(LaunchConfig, i32, u32, u32)> {
    ensure!(
        visits > 0 && num_sliding > 0 && seqs > 0 && seqs <= max_seqs,
        "invalid ring batch dims"
    );
    check_len("tables", tables_len, visits * max_seqs * BATCH_STATE_WORDS)?;
    check_len("positions", positions_len, seqs)?;
    ensure!(
        (1..=VERIFY_ROWS).contains(&rows),
        "{rows} rows, expected 1 to {VERIFY_ROWS}"
    );
    ensure!(
        row_bytes == crate::ops::attention::FP4_G32_ROW
            || row_bytes == crate::ops::attention::FP4_ROW
            || row_bytes == KV_DIMS
            || row_bytes == 2 * KV_DIMS,
        "ring row_bytes {row_bytes}, expected {}, {}, {KV_DIMS} or {}",
        crate::ops::attention::FP4_G32_ROW,
        crate::ops::attention::FP4_ROW,
        2 * KV_DIMS
    );
    check_len(
        "backup",
        backup_len,
        num_sliding * max_seqs * VERIFY_ROWS * 2 * row_bytes,
    )?;
    let config = LaunchConfig {
        grid_dim: (
            u32::try_from(rows)?,
            u32::try_from(num_sliding)?,
            u32::try_from(seqs)?,
        ),
        block_dim: (u32::try_from(row_bytes / 16)?, 1, 1),
        shared_mem_bytes: 0,
    };
    Ok((
        config,
        i32::try_from(max_seqs)?,
        u32::try_from(slots).context("too many slots")?,
        u32::try_from(row_bytes).context("row_bytes too large")?,
    ))
}
