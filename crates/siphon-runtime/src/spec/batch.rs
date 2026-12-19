//! Batched and hybrid speculative decoding for DFlash 2 across multiple concurrent slots.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView};
use half::bf16;

use super::Speculator;
use crate::{
    draft::STEPS,
    gpu::PinnedBuf,
    model::{
        Accept, BATCH_VERIFY_MAX_ROWS, BatchVerifyTokens, HybridStepResult, HybridVerifyResult,
        ImageSource, Model, PackedPrefill, Sampling, Verdict,
    },
    ops::{
        draft::MAX_BATCH_SEQS,
        spec::{RESULT_LEN, VERIFY_ROWS},
    },
};

/// Number of pre-allocated packed-token cache slots for active batched micro-batches.
const BATCH_DRAFT_CACHE_SLOTS: usize = 4;

/// One pre-allocated packed verify-token slot for batched DFlash 2.
struct BatchDraftedSlot {
    slots: Vec<usize>,
    width: usize,
    /// Pre-allocated device scratch (`BATCH_VERIFY_MAX_ROWS` ints) reused across cache misses.
    tokens: CudaSlice<i32>,
    /// Cached 16-sparse draft candidates and filtered probabilities (`[MAX_BATCH_SEQS * 7 * 16]`)
    /// for batched `--spec-beta` rejection sampling.
    cand: CudaSlice<i32>,
    q_probs: CudaSlice<f32>,
    has_dist: bool,
    confidences: Vec<f32>,
    valid: bool,
    tick: u64,
}

/// In-flight batched draft whose confidences are copying to `pinned_conf` on `copy_stream`
/// while the host processes the current round's verdicts and returns them to the scheduler.
pub(super) struct PendingBatchDraft {
    slots: Vec<usize>,
    max_width: usize,
    slot_idx: usize,
    /// Post-round effective KV scan length (`sum_s (5 * min(pos_s, 2048) + pos_s) / 1000`)
    /// across `slots`, matching Inkling 2 Mini's 40 sliding + 8 global attention visits.
    eff_kv_k: f64,
}

/// Resolved per-round inputs and cache slot prepared before launching a batched or hybrid
/// verify pass.
struct PreparedBatchRound {
    starts: Vec<usize>,
    draft_samplings: Vec<Sampling>,
    verify_w: usize,
    used_conf: Vec<f32>,
    slot_idx: usize,
    max_width: usize,
}

/// Pre-allocated device and pinned-host buffers for zero-sync batched speculation.
pub(super) struct BatchSpecBuffers {
    cache: [BatchDraftedSlot; BATCH_DRAFT_CACHE_SLOTS],
    tick: u64,
    /// Persistent page-locked buffer for batched verify results `[MAX_BATCH_SEQS * RESULT_LEN]`.
    pinned_results: PinnedBuf<i32>,
    /// Persistent page-locked buffer for batched draft confidences `[MAX_BATCH_SEQS * STEPS]`.
    pinned_conf: PinnedBuf<f32>,
    /// Pending async draft from the previous `speculate_batch_round`.
    pub(super) pending: Option<PendingBatchDraft>,
}

impl BatchSpecBuffers {
    fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        let mut slots_vec = Vec::with_capacity(BATCH_DRAFT_CACHE_SLOTS);
        let dist_elems =
            crate::ops::draft::MAX_BATCH_SEQS * STEPS * crate::ops::sample::BETA_CAND_K;
        for _ in 0..BATCH_DRAFT_CACHE_SLOTS {
            slots_vec.push(BatchDraftedSlot {
                slots: Vec::new(),
                width: 0,
                tokens: stream.alloc_zeros(BATCH_VERIFY_MAX_ROWS)?,
                cand: stream.alloc_zeros(dist_elems)?,
                q_probs: stream.alloc_zeros(dist_elems)?,
                has_dist: false,
                confidences: Vec::new(),
                valid: false,
                tick: 0,
            });
        }
        let cache: [BatchDraftedSlot; BATCH_DRAFT_CACHE_SLOTS] = slots_vec
            .try_into()
            .ok()
            .context("exact batch draft cache slot count")?;
        Ok(Self {
            cache,
            tick: 0,
            pinned_results: PinnedBuf::zeros(stream, MAX_BATCH_SEQS * RESULT_LEN)?,
            pinned_conf: PinnedBuf::zeros(stream, MAX_BATCH_SEQS * STEPS)?,
            pending: None,
        })
    }

    fn alloc_slot(&mut self) -> usize {
        if let Some(i) = self.cache.iter().position(|s| !s.valid) {
            return i;
        }
        self.cache
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.tick)
            .map_or(0, |(i, _)| i)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }
}

/// Effective KV attention scan weight across a batch of sequence positions, in thousands
/// of global-equivalent KV tokens: `sum_s (5 * min(pos_s, 2048) + pos_s) / 1000.0`,
/// matching Inkling 2 Mini's 40 sliding visits (window 2048) + 8 global visits (`5:1`).
fn batch_eff_kv_k(positions: impl IntoIterator<Item = usize>) -> f64 {
    positions
        .into_iter()
        .map(|pos| (5 * pos.min(2048) + pos) as f64)
        .sum::<f64>()
        / 1000.0
}

/// Relative round time model for batched DFlash 2 (`seqs` sequences x `width` verify rows
/// at effective KV scan length `eff_kv_k`), fitted to measured `verify_batch +
/// batch_commit_and_draft` timings.
///
/// - On Ada (`sm_89`, RTX 4090), fitted over `seqs in {1, 4, 8, 16, 32}` x `width in {2..=8}`
///   across `ctx in {256, 4096}` (MAE 0.28 ms, MAPE 1.16%): `sqrt(rows)` captures sublinear
///   MoE active-expert growth, the linear term captures dense FP8 TC GEMM scaling, and
///   `eff_kv_k` captures context-dependent KV scan bandwidth.
/// - On Blackwell (`sm_120a`, RTX 5090 / PRO 6000), fitted over `seqs in {1, 4, 8, 16, 32}`
///   x `width in {2..=8}` across `ctx in {256, 4096}` (MAE 0.26 ms, MAPE 1.82%), including
///   the context-dependent KV scan term (`eff_kv_k`) so long-context batches amortize fixed
///   KV bandwidth across wider verify widths.
fn batch_round_cost_ms(seqs: usize, width: usize, eff_kv_k: f64) -> f64 {
    let rows = (seqs * width) as f64;
    if crate::gpu::is_sm89_mode() {
        5.772 + 1.482 * rows.sqrt() + 0.0397 * rows + 0.0379 * seqs as f64 + 0.01387 * eff_kv_k
    } else {
        4.001 + 0.744 * rows.sqrt() + 0.0391 * rows + 0.0121 * seqs as f64 + 0.01184 * eff_kv_k
    }
}

impl Speculator {
    /// Whether this speculator's drafter supports batched speculation (DFlash 2).
    #[must_use]
    pub fn supports_batch_spec(&self) -> bool {
        self.draft.is_dflash2()
    }

    /// Maximum sequences one batched speculation call verifies at once.
    #[must_use]
    pub fn max_batch_spec_seqs(&self) -> usize {
        MAX_BATCH_SEQS
    }

    /// Ensures the pre-allocated batched speculation scratch and pinned host buffers exist.
    fn ensure_batch_spec(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        if self.batch_spec.is_none() {
            self.batch_spec = Some(BatchSpecBuffers::new(stream)?);
        }
        Ok(())
    }

    /// Drops any pre-drafted batched DFlash 2 verify tokens without freeing their
    /// pre-allocated device buffers, waiting for any in-flight async confidence D2H first.
    pub fn invalidate_batch_draft(&mut self) {
        if let Some(bs) = self.batch_spec.as_mut() {
            if bs.pending.take().is_some() {
                let _ = self.conf_copied.synchronize();
            }
            for slot in &mut bs.cache {
                slot.valid = false;
            }
        }
    }

    /// Returns the mean calibrated draft confidence of `slot` from the most recent
    /// pre-drafted batched speculation state, or `None` if `slot` has no cached draft
    /// confidences yet.
    #[must_use]
    pub fn batch_slot_confidence(&self, slot: usize) -> Option<f32> {
        let bs = self.batch_spec.as_ref()?;
        let mut best: Option<(u64, &[f32])> = None;
        for entry in &bs.cache {
            if !entry.valid {
                continue;
            }
            if let Some(pos) = entry.slots.iter().position(|&s| s == slot) {
                let start = pos * STEPS;
                let end = start + STEPS;
                if let Some(row) = entry.confidences.get(start..end)
                    && best.is_none_or(|(tick, _)| entry.tick >= tick)
                {
                    best = Some((entry.tick, row));
                }
            }
        }
        let (_, row) = best?;
        let cal = self.batch_calibration.apply(row);
        let sum: f32 = cal.iter().copied().sum();
        Some(sum / STEPS as f32)
    }

    /// Pre-allocates batched DFlash 2 rings, packed verify-token scratch slots, and
    /// page-locked host buffers for up to `max_seqs` concurrent sequences and slots
    /// `0..=max_slot`.
    pub fn reserve_batch_spec(
        &mut self,
        model: &Model,
        max_seqs: usize,
        max_slot: usize,
    ) -> anyhow::Result<()> {
        self.ensure_batch_spec(model.stream())?;
        self.draft
            .ensure_batch_dflash2(model.stream(), max_seqs.min(MAX_BATCH_SEQS), max_slot)
    }

    /// Number of captured `(single_stream, batched)` draft CUDA graphs currently cached.
    #[must_use]
    pub fn cached_draft_graph_counts(&self) -> (usize, usize) {
        self.draft.cached_graph_counts()
    }

    /// Pre-captures every bucketed `(seqs, width)` target verify and DFlash 2 draft CUDA
    /// graph pair (plus initial `commit_width = 0` draft graphs) for `1..=max_seqs` during
    /// startup warmup. Combined with bucket-padding in `Model::start_verify_batch` and
    /// `Draft::batch_*`, this eliminates live `cuGraphInstantiateWithFlags` stalls for every
    /// concurrency level `1..=max_seqs` and adaptive verify width `{2, 4, 6, 8}`.
    /// Returns the number of `(seqs, width)` verify+draft graph pairs captured.
    pub fn warmup_batch_spec(
        &mut self,
        model: &mut Model,
        max_seqs: usize,
        token: u32,
    ) -> anyhow::Result<usize> {
        ensure!(
            self.supports_batch_spec(),
            "batched speculation warmup needs a DFlash 2 drafter"
        );
        let max_seqs = max_seqs
            .clamp(1, self.max_batch_spec_seqs())
            .min(model.slots());
        let stream = Arc::clone(model.stream());
        self.ensure_batch_spec(&stream)?;
        self.invalidate_batch_draft();
        for slot in 0..max_seqs {
            model.reset_slot(slot)?;
            self.draft.reset_slot(slot);
        }
        // Populate 1 committed position per slot in one packed forward pass so every
        // `batch_draft_initial` / `verify_batch` bucket has valid non-empty context.
        let tok_slice = [token];
        let slices: Vec<PackedPrefill<'_>> = (0..max_seqs)
            .map(|slot| PackedPrefill {
                slot,
                tokens: &tok_slice,
                images: Vec::new(),
                need_first_token: false,
                sampling: Sampling::GREEDY,
            })
            .collect();
        let flags = vec![true; max_seqs];
        self.prefill_packed_batch(model, &slices, &flags, &flags, max_seqs)?;

        let mut captured = 0usize;
        for seqs in siphon::memory::batch_seq_buckets(max_seqs) {
            let slots: Vec<usize> = (0..seqs).collect();
            let anchors = vec![token; seqs];
            let samplings = vec![Sampling::GREEDY; seqs];
            let accept = vec![Accept::Rows(1); seqs];
            self.draft.batch_draft_initial(
                &stream,
                model.draft_shared(),
                &slots,
                &anchors,
                &samplings,
                STEPS,
            )?;
            let max_w = (BATCH_VERIFY_MAX_ROWS / seqs).min(VERIFY_ROWS);
            for w in siphon::memory::BATCH_SPEC_WIDTHS {
                if w > max_w {
                    continue;
                }
                let starts: Vec<usize> = slots
                    .iter()
                    .map(|&s| model.slot_position(s))
                    .collect::<anyhow::Result<_>>()?;
                let spec_beta = model.spec_beta().is_some();
                self.pack_batch_draft_slot(&stream, 0, seqs, w, spec_beta)?;
                self.bind_batch_verify_draft_dist(model, 0, seqs, w)?;
                let pending = {
                    let bs = self
                        .batch_spec
                        .as_ref()
                        .context("batch spec buffers missing")?;
                    let tokens = bs.cache[0].tokens.slice(..seqs * w);
                    model.start_verify_batch(
                        &slots,
                        BatchVerifyTokens::Device { tokens, width: w },
                        &accept,
                        &samplings,
                    )?
                };
                self.draft.batch_commit_and_draft(
                    &stream,
                    model.draft_shared(),
                    &slots,
                    &starts,
                    &model.batch_verify_taps_padded()?,
                    &model.batch_verify_results_padded()?,
                    &model.batch_verify_anchors_padded()?,
                    &samplings,
                    w,
                    STEPS,
                )?;
                let verdicts = model.finish_verify_batch(pending)?;
                for (&slot, (&start, v)) in slots.iter().zip(starts.iter().zip(&verdicts)) {
                    self.draft
                        .set_slot_committed(slot, start + v.accepted + 1)?;
                }
                captured += 1;
            }
        }
        stream.synchronize()?;
        for slot in 0..max_seqs {
            model.reset_slot(slot)?;
            self.draft.reset_slot(slot);
        }
        self.draft.reset();
        self.invalidate_batch_draft();
        Ok(captured)
    }

    /// Synchronizes slot 0's host-tracked DFlash 2 committed position with `model.position()`
    /// after single-stream speculation stops.
    pub fn sync_slot0_draft(&mut self, model: &Model) -> anyhow::Result<()> {
        self.invalidate_batch_draft();
        self.draft.set_slot_committed(0, model.position())
    }

    /// Returns slot `slot`'s DFlash 2 committed position.
    #[must_use]
    pub fn slot_draft_committed(&self, slot: usize) -> usize {
        self.draft.slot_committed(slot)
    }

    /// Copies slot `from`'s DFlash 2 rings and committed position into slot `to`.
    pub fn copy_slot_draft(&mut self, model: &Model, from: usize, to: usize) -> anyhow::Result<()> {
        self.invalidate_batch_draft();
        self.draft.copy_slot_rings(model.stream(), from, to)
    }

    /// Moves a DFlash 2-ready sequence from slot `from` to slot 0 and prepares it to resume
    /// single-stream speculation from `anchor` without rebuilding the draft.
    pub fn resume_dflash2_slot(
        &mut self,
        model: &mut Model,
        from: usize,
        anchor: u32,
    ) -> anyhow::Result<()> {
        self.invalidate_batch_draft();
        let pos = model.slot_position(from)?;
        ensure!(
            self.draft.slot_committed(from) == pos,
            "slot {from}'s DFlash 2 rings are at {}, model is at {pos}",
            self.draft.slot_committed(from)
        );
        self.move_to_slot0(model, from)?;
        if from != 0 {
            self.draft.copy_slot_rings(model.stream(), from, 0)?;
        }
        model.set_verify_anchor(anchor)
    }

    /// Prefills `tokens` in `slot` with feature taps and commits them into `slot`'s DFlash 2
    /// sliding rings. When `reset_draft` is true, resets `slot`'s DFlash 2 committed count
    /// first.
    pub fn prefill_slot_batch(
        &mut self,
        model: &mut Model,
        slot: usize,
        tokens: &[u32],
        images: Option<ImageSource<'_>>,
        chunk: usize,
        reset_draft: bool,
    ) -> anyhow::Result<u32> {
        self.invalidate_batch_draft();
        let stream = Arc::clone(model.stream());
        if reset_draft {
            self.draft.reset_slot(slot);
        }
        // Note a bounded tail of each prompt chunk for shortlist heads without thrashing the
        // shared context table across many concurrent streams.
        let noted_cap = (self.draft.context_capacity() / 2).min(256);
        let latest: Vec<i32> = tokens
            .iter()
            .rev()
            .take(noted_cap)
            .map(|&t| i32::try_from(t))
            .collect::<Result<_, _>>()?;
        if !latest.is_empty() {
            self.draft
                .note_tokens(&stream, model.draft_shared(), &latest)?;
        }
        let Self { draft, linear, .. } = self;
        let mut commit = |start: usize, taps: CudaView<'_, bf16>| {
            draft.commit_slot(&stream, linear, slot, &taps, start)
        };
        match images {
            Some(images) => model.prefill_slot_with_images_and_taps(
                slot,
                tokens,
                chunk,
                Some(&mut commit),
                images,
            ),
            None => model.prefill_slot_with_taps(slot, tokens, chunk, &mut commit),
        }
    }

    /// Resets DFlash 2 state for prefill slices that request both draft commit and reset.
    fn reset_prefill_draft_slots(
        &mut self,
        slices: &[PackedPrefill<'_>],
        commit_draft: &[bool],
        reset_draft: &[bool],
    ) {
        for ((s, &commit), &reset) in slices.iter().zip(commit_draft).zip(reset_draft) {
            if commit && reset {
                self.draft.reset_slot(s.slot);
            }
        }
    }

    /// Appends a bounded tail of prompt tokens from each draft-committed prefill slice into
    /// `out` for shortlist context tracking.
    fn collect_prefill_noted_tokens(
        &self,
        slices: &[PackedPrefill<'_>],
        commit_draft: &[bool],
        out: &mut Vec<i32>,
    ) -> anyhow::Result<()> {
        let noted_cap = (self.draft.context_capacity() / 2).min(256);
        let per_slice = if noted_cap == 0 {
            0
        } else {
            (noted_cap / slices.len().max(1)).max(32).min(noted_cap)
        };
        for (s, &commit) in slices.iter().zip(commit_draft) {
            if !commit {
                continue;
            }
            for &t in s.tokens.iter().rev().take(per_slice) {
                out.push(i32::try_from(t)?);
            }
        }
        Ok(())
    }

    /// Prefills multiple independent prompt slices packed into a single pass of up to `chunk`
    /// total rows, committing feature taps into each DFlash 2-ready slot's sliding rings.
    pub fn prefill_packed_batch(
        &mut self,
        model: &mut Model,
        slices: &[PackedPrefill<'_>],
        commit_draft: &[bool],
        reset_draft: &[bool],
        chunk: usize,
    ) -> anyhow::Result<Vec<Option<u32>>> {
        ensure!(
            commit_draft.len() == slices.len() && reset_draft.len() == slices.len(),
            "mismatched packed prefill draft flags"
        );
        self.invalidate_batch_draft();
        let stream = Arc::clone(model.stream());
        if commit_draft.iter().any(|&c| c) {
            self.reset_prefill_draft_slots(slices, commit_draft, reset_draft);
            let mut noted = Vec::new();
            self.collect_prefill_noted_tokens(slices, commit_draft, &mut noted)?;
            if !noted.is_empty() {
                self.draft
                    .note_tokens(&stream, model.draft_shared(), &noted)?;
            }
            let Self { draft, linear, .. } = self;
            let mut commit_fn = |slot: usize, start: usize, taps: CudaView<'_, bf16>| {
                if let Some(pos) = slices.iter().position(|s| s.slot == slot)
                    && commit_draft[pos]
                {
                    draft.commit_slot(&stream, linear, slot, &taps, start)?;
                }
                Ok(())
            };
            model.prefill_packed_with_taps(slices, chunk, Some(&mut commit_fn))
        } else {
            model.prefill_packed(slices, chunk)
        }
    }

    /// Runs a hybrid plain-decode + piggybacked-prefill pass via [`Model::step_hybrid`],
    /// committing feature taps into each DFlash 2-ready prefill slot's sliding rings.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched decode rows + piggybacked prefill slices + draft flags"
    )]
    pub fn step_hybrid_batch(
        &mut self,
        model: &mut Model,
        decode_rows: &[(usize, u32)],
        decode_sampling: &[Sampling],
        prefill_slices: &[PackedPrefill<'_>],
        commit_prefill_draft: &[bool],
        reset_prefill_draft: &[bool],
        chunk: usize,
    ) -> anyhow::Result<HybridStepResult> {
        ensure!(
            commit_prefill_draft.len() == prefill_slices.len()
                && reset_prefill_draft.len() == prefill_slices.len(),
            "mismatched hybrid prefill draft flags"
        );
        self.invalidate_batch_draft();
        let stream = Arc::clone(model.stream());
        if commit_prefill_draft.iter().any(|&c| c) {
            self.reset_prefill_draft_slots(
                prefill_slices,
                commit_prefill_draft,
                reset_prefill_draft,
            );
            let mut noted = Vec::new();
            self.collect_prefill_noted_tokens(prefill_slices, commit_prefill_draft, &mut noted)?;
            if !noted.is_empty() {
                self.draft
                    .note_tokens(&stream, model.draft_shared(), &noted)?;
            }
            let Self { draft, linear, .. } = self;
            let mut commit_fn = |slot: usize, start: usize, taps: CudaView<'_, bf16>| {
                if let Some(pos) = prefill_slices.iter().position(|s| s.slot == slot)
                    && commit_prefill_draft[pos]
                {
                    draft.commit_slot(&stream, linear, slot, &taps, start)?;
                }
                Ok(())
            };
            model.step_hybrid_with_taps(
                decode_rows,
                decode_sampling,
                prefill_slices,
                chunk,
                Some(&mut commit_fn),
            )
        } else {
            model.step_hybrid(decode_rows, decode_sampling, prefill_slices, chunk)
        }
    }

    /// Queues an async pinned D2H of the latest batched draft confidences on `copy_stream`
    /// after `stream` finishes the draft launch.
    fn enqueue_batch_conf_d2h(&mut self, stream: &CudaStream, seqs: usize) -> anyhow::Result<()> {
        self.sync_drafted.record(stream)?;
        self.copy_stream.wait(&self.sync_drafted)?;
        let bs = self
            .batch_spec
            .as_mut()
            .context("batch spec buffers missing")?;
        bs.pinned_conf.copy_from_device(
            &self.copy_stream,
            &self.draft.batch_confidences_device(seqs, STEPS)?,
        )?;
        self.conf_copied.record(&self.copy_stream)?;
        Ok(())
    }

    /// Packs `[seqs, VERIFY_ROWS]` drafted verify tokens into `batch_spec.cache[slot_idx]` at
    /// width `width` and copies 16-sparse draft distributions when `spec_beta` is active.
    fn pack_batch_draft_slot(
        &mut self,
        stream: &Arc<CudaStream>,
        slot_idx: usize,
        seqs: usize,
        width: usize,
        spec_beta: bool,
    ) -> anyhow::Result<()> {
        let src = self.draft.batch_verify_tokens(seqs, VERIFY_ROWS)?;
        let bs = self
            .batch_spec
            .as_mut()
            .context("batch spec buffers missing")?;
        let entry = &mut bs.cache[slot_idx];
        self.spec.pack_verify_tokens_batch(
            stream,
            &src,
            &mut entry.tokens.slice_mut(..seqs * width),
            seqs,
            width,
        )?;
        if spec_beta {
            let (src_cand, src_q) = self.draft.batch_dflash2_distributions(seqs, STEPS)?;
            let dist_n = src_cand.len();
            stream.memcpy_dtod(&src_cand, &mut entry.cand.slice_mut(..dist_n))?;
            stream.memcpy_dtod(&src_q, &mut entry.q_probs.slice_mut(..dist_n))?;
        }
        entry.has_dist = spec_beta;
        Ok(())
    }

    /// Packs drafted tokens/distributions into `batch_spec.cache[slot_idx]` and marks the
    /// cache slot valid with metadata for `slots` at `width`.
    fn store_batch_draft_slot(
        &mut self,
        stream: &Arc<CudaStream>,
        slot_idx: usize,
        slots: Vec<usize>,
        width: usize,
        confidences: Vec<f32>,
        spec_beta: bool,
    ) -> anyhow::Result<()> {
        self.pack_batch_draft_slot(stream, slot_idx, slots.len(), width, spec_beta)?;
        let bs = self
            .batch_spec
            .as_mut()
            .context("batch spec buffers missing")?;
        let tick = bs.next_tick();
        let entry = &mut bs.cache[slot_idx];
        entry.slots = slots;
        entry.width = width;
        entry.confidences = confidences;
        entry.valid = true;
        entry.tick = tick;
        Ok(())
    }

    /// Binds `batch_spec.cache[slot_idx]`'s 16-sparse draft distributions onto `model` when
    /// `--spec-beta` rejection sampling is active.
    fn bind_batch_verify_draft_dist(
        &self,
        model: &mut Model,
        slot_idx: usize,
        seqs: usize,
        verify_w: usize,
    ) -> anyhow::Result<()> {
        if model.spec_beta().is_some() {
            let dist_n = seqs * STEPS * crate::ops::sample::BETA_CAND_K;
            let bs = self
                .batch_spec
                .as_ref()
                .context("batch spec buffers missing")?;
            model.set_batch_verify_draft_dist(
                seqs,
                verify_w,
                &bs.cache[slot_idx].cand.slice(..dist_n),
                &bs.cache[slot_idx].q_probs.slice(..dist_n),
            )?;
        }
        Ok(())
    }

    /// Validates batched speculation arguments, resolves any pending async draft, looks up or
    /// drafts packed verify tokens into a cache slot, and binds `--spec-beta` distributions.
    fn prepare_batch_spec_round(
        &mut self,
        model: &mut Model,
        stream: &Arc<CudaStream>,
        slots: &[usize],
        anchors: &[u32],
        samplings: &[Sampling],
        max_width: usize,
    ) -> anyhow::Result<PreparedBatchRound> {
        let seqs = slots.len();
        ensure!(
            (1..=MAX_BATCH_SEQS).contains(&seqs),
            "batched speculation takes 1 to {MAX_BATCH_SEQS} sequences, not {seqs}"
        );
        ensure!(
            (2..=VERIFY_ROWS).contains(&max_width) && seqs * max_width <= BATCH_VERIFY_MAX_ROWS,
            "invalid batched verify shape {seqs} x {max_width}"
        );
        ensure!(
            anchors.len() == seqs && samplings.len() == seqs,
            "mismatched batched speculation lengths"
        );
        let spec_beta = model.spec_beta().is_some();
        self.ensure_batch_spec(stream)?;
        self.resolve_pending_batch_draft(stream, slots, max_width, spec_beta)?;
        self.draft
            .set_fp8_dense(model.prefill_dense() == crate::ops::Products::Fp8)?;
        let starts: Vec<usize> = slots
            .iter()
            .map(|&s| model.slot_position(s))
            .collect::<anyhow::Result<_>>()?;
        let draft_samplings: Vec<Sampling> = if self.coupled && model.sampling_enabled() {
            samplings.to_vec()
        } else {
            vec![Sampling::GREEDY; seqs]
        };
        let cached_idx = self.batch_spec.as_ref().and_then(|bs| {
            bs.cache.iter().position(|e| {
                e.valid
                    && e.slots.as_slice() == slots
                    && e.width <= max_width
                    && (!spec_beta || e.has_dist)
            })
        });
        let (verify_w, used_conf, slot_idx) = if let Some(idx) = cached_idx {
            let bs = self
                .batch_spec
                .as_mut()
                .context("batch spec buffers missing")?;
            let tick = bs.next_tick();
            let entry = &mut bs.cache[idx];
            entry.tick = tick;
            (entry.width, entry.confidences.clone(), idx)
        } else {
            self.draft.batch_draft_initial(
                stream,
                model.draft_shared(),
                slots,
                anchors,
                &draft_samplings,
                STEPS,
            )?;
            self.enqueue_batch_conf_d2h(stream, seqs)?;
            self.conf_copied.synchronize()?;
            let init_conf = {
                let bs = self
                    .batch_spec
                    .as_ref()
                    .context("batch spec buffers missing")?;
                bs.pinned_conf.as_slice()[..seqs * STEPS].to_vec()
            };
            let eff_kv_k = batch_eff_kv_k(starts.iter().copied());
            let w = self.choose_batch_width(seqs, &init_conf, max_width, eff_kv_k);
            let idx = self
                .batch_spec
                .as_mut()
                .context("batch spec buffers missing")?
                .alloc_slot();
            self.store_batch_draft_slot(
                stream,
                idx,
                slots.to_vec(),
                w,
                init_conf.clone(),
                spec_beta,
            )?;
            (w, init_conf, idx)
        };
        self.bind_batch_verify_draft_dist(model, slot_idx, seqs, verify_w)?;
        Ok(PreparedBatchRound {
            starts,
            draft_samplings,
            verify_w,
            used_conf,
            slot_idx,
            max_width,
        })
    }

    /// Commits host-tracked draft positions, records bounded confidence calibration, notes
    /// emitted (plus any piggybacked prefill) tokens, and registers the in-flight next draft.
    fn finish_batch_spec_round(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Model,
        slots: &[usize],
        prepared: &PreparedBatchRound,
        verdicts: &[Verdict],
        extra_noted: &[i32],
    ) -> anyhow::Result<()> {
        for (s, (&slot, (&start, v))) in slots
            .iter()
            .zip(prepared.starts.iter().zip(verdicts))
            .enumerate()
        {
            self.draft
                .set_slot_committed(slot, start + v.accepted + 1)?;
            self.batch_calibration.record_bounded(
                &prepared.used_conf[s * STEPS..(s + 1) * STEPS],
                prepared.verify_w,
                v.accepted,
            );
        }
        let mut noted: Vec<i32> = verdicts
            .iter()
            .flat_map(Verdict::emitted)
            .map(i32::try_from)
            .collect::<Result<_, _>>()?;
        noted.extend_from_slice(extra_noted);
        if !noted.is_empty() {
            self.draft
                .note_tokens(stream, model.draft_shared(), &noted)?;
        }
        if let Some(bs) = self.batch_spec.as_mut() {
            let eff_kv_k = batch_eff_kv_k(
                prepared
                    .starts
                    .iter()
                    .zip(verdicts)
                    .map(|(&s, v)| s + v.accepted + 1),
            );
            bs.cache[prepared.slot_idx].valid = false;
            bs.pending = Some(PendingBatchDraft {
                slots: slots.to_vec(),
                max_width: prepared.max_width,
                slot_idx: prepared.slot_idx,
                eff_kv_k,
            });
        }
        Ok(())
    }

    /// Runs one batched DFlash 2 speculation round for `verify_slots` while piggybacking
    /// `prefill_slices` onto the same target forward pass, preserving the pre-drafted
    /// `batch_spec` pipeline for `verify_slots` and committing DFlash 2 taps for each
    /// draft-ready prefill slice on the same stream.
    #[expect(
        clippy::too_many_arguments,
        reason = "pipelined adaptive batch verify + piggybacked prefill"
    )]
    pub fn speculate_hybrid_round(
        &mut self,
        model: &mut Model,
        verify_slots: &[usize],
        anchors: &[u32],
        verify_samplings: &[Sampling],
        max_width: usize,
        prefill_slices: &[PackedPrefill<'_>],
        commit_prefill_draft: &[bool],
        reset_prefill_draft: &[bool],
        chunk: usize,
    ) -> anyhow::Result<HybridVerifyResult> {
        ensure!(
            commit_prefill_draft.len() == prefill_slices.len()
                && reset_prefill_draft.len() == prefill_slices.len(),
            "mismatched hybrid prefill draft flags"
        );
        let stream = Arc::clone(model.stream());
        let prepared = self.prepare_batch_spec_round(
            model,
            &stream,
            verify_slots,
            anchors,
            verify_samplings,
            max_width,
        )?;
        let seqs = verify_slots.len();
        let accept = vec![Accept::Greedy; seqs];
        let any_prefill_draft = commit_prefill_draft.iter().any(|&c| c);
        if any_prefill_draft {
            self.reset_prefill_draft_slots(
                prefill_slices,
                commit_prefill_draft,
                reset_prefill_draft,
            );
        }
        let pending = {
            let Self {
                draft,
                linear,
                batch_spec,
                ..
            } = self;
            let bs = batch_spec.as_ref().context("batch spec buffers missing")?;
            let tokens = bs.cache[prepared.slot_idx]
                .tokens
                .slice(..seqs * prepared.verify_w);
            let mut commit_fn = |slot: usize, start: usize, taps: CudaView<'_, bf16>| {
                if let Some(pos) = prefill_slices.iter().position(|s| s.slot == slot)
                    && commit_prefill_draft[pos]
                {
                    draft.commit_slot(&stream, linear, slot, &taps, start)?;
                }
                Ok(())
            };
            model.start_verify_hybrid(
                verify_slots,
                BatchVerifyTokens::Device {
                    tokens,
                    width: prepared.verify_w,
                },
                &accept,
                verify_samplings,
                prefill_slices,
                chunk,
                if any_prefill_draft {
                    Some(&mut commit_fn)
                } else {
                    None
                },
            )?
        };
        // Pipeline commit + next-round draft for `verify_slots` on the GPU before syncing.
        self.draft.batch_commit_and_draft(
            &stream,
            model.draft_shared(),
            verify_slots,
            &prepared.starts,
            &model.batch_verify_taps()?,
            &model.batch_verify_results()?,
            &model.batch_verify_anchors()?,
            &prepared.draft_samplings,
            prepared.verify_w,
            STEPS,
        )?;
        self.enqueue_batch_conf_d2h(&stream, seqs)?;
        // Single host synchronization for the whole hybrid verify + prefill round.
        let result = model.finish_verify_hybrid(pending)?;
        let mut extra_noted = Vec::new();
        if any_prefill_draft {
            self.collect_prefill_noted_tokens(
                prefill_slices,
                commit_prefill_draft,
                &mut extra_noted,
            )?;
        }
        self.finish_batch_spec_round(
            &stream,
            model,
            verify_slots,
            &prepared,
            &result.verdicts,
            &extra_noted,
        )?;
        Ok(result)
    }

    /// Chooses the verify width in `[2, 4, 6, 8]` (at most `max_width`) that maximizes
    /// expected tokens per millisecond for a batch of `seqs` sequences given their calibrated
    /// per-position draft confidences `[seqs, STEPS]` and effective KV length `eff_kv_k`.
    fn choose_batch_width(
        &self,
        seqs: usize,
        confidences: &[f32],
        max_width: usize,
        eff_kv_k: f64,
    ) -> usize {
        let mut best_w = 2usize.min(max_width);
        let mut best_rate = f64::NEG_INFINITY;
        for &w in &[2usize, 4, 6, 8] {
            if w > max_width {
                continue;
            }
            let mut total_tok = 0.0f64;
            for s in 0..seqs {
                let row = &confidences[s * STEPS..(s + 1) * STEPS];
                let cal = self.batch_calibration.apply(row);
                let mut surv = 1.0f64;
                let mut tok = 1.0f64;
                for &c in &cal[..w - 1] {
                    surv *= f64::from(c.clamp(0.0, 1.0));
                    tok += surv;
                }
                total_tok += tok;
            }
            let mean_tok = total_tok / seqs as f64;
            let rate = mean_tok / batch_round_cost_ms(seqs, w, eff_kv_k);
            if rate > best_rate {
                best_rate = rate;
                best_w = w;
            }
        }
        best_w
    }

    /// Finishes any in-flight batched draft from the previous round: waits for `conf_copied`
    /// on `copy_stream`, chooses the next verify width from the pinned confidences, and packs
    /// `[seqs, VERIFY_ROWS]` drafted tokens into `[seqs, next_w]` on the device via
    /// `pack_verify_tokens_batch`.
    fn resolve_pending_batch_draft(
        &mut self,
        stream: &Arc<CudaStream>,
        next_slots: &[usize],
        next_max_width: usize,
        spec_beta: bool,
    ) -> anyhow::Result<()> {
        let Some(pending) = self.batch_spec.as_mut().and_then(|bs| bs.pending.take()) else {
            return Ok(());
        };
        let seqs = pending.slots.len();
        self.conf_copied.synchronize()?;
        let next_conf = {
            let bs = self
                .batch_spec
                .as_ref()
                .context("batch spec buffers missing")?;
            bs.pinned_conf.as_slice()[..seqs * STEPS].to_vec()
        };
        let eff_max = if pending.slots.as_slice() == next_slots {
            pending.max_width.min(next_max_width)
        } else {
            pending.max_width
        };
        let next_w = self.choose_batch_width(seqs, &next_conf, eff_max, pending.eff_kv_k);
        self.store_batch_draft_slot(
            stream,
            pending.slot_idx,
            pending.slots,
            next_w,
            next_conf,
            spec_beta,
        )
    }

    /// Runs one batched DFlash 2 speculation round for `slots` (`1..=32`) of up to `max_width`
    /// rows per sequence (`2..=8`, `seqs * max_width <= 256`), adapting the verify width from
    /// calibrated per-position confidences and pipelining `Model::start_verify_batch` with
    /// `Draft::batch_commit_and_draft`, while overlapping verify D2H and host verdict/scheduler
    /// work with draft execution on a dedicated copy stream.
    pub fn speculate_batch_round(
        &mut self,
        model: &mut Model,
        slots: &[usize],
        anchors: &[u32],
        samplings: &[Sampling],
        max_width: usize,
    ) -> anyhow::Result<Vec<Verdict>> {
        let stream = Arc::clone(model.stream());
        let prepared =
            self.prepare_batch_spec_round(model, &stream, slots, anchors, samplings, max_width)?;
        let seqs = slots.len();
        let accept = vec![Accept::Greedy; seqs];
        let pending = {
            let bs = self
                .batch_spec
                .as_ref()
                .context("batch spec buffers missing")?;
            let tokens = bs.cache[prepared.slot_idx]
                .tokens
                .slice(..seqs * prepared.verify_w);
            model.start_verify_batch(
                slots,
                BatchVerifyTokens::Device {
                    tokens,
                    width: prepared.verify_w,
                },
                &accept,
                samplings,
            )?
        };
        // Record `sync_verified` right after verify_batch and kick off async pinned D2H of
        // verify results on `copy_stream` before launching the draft graph.
        self.sync_verified.record(&stream)?;
        self.copy_stream.wait(&self.sync_verified)?;
        {
            let bs = self
                .batch_spec
                .as_mut()
                .context("batch spec buffers missing")?;
            bs.pinned_results
                .copy_from_device(&self.copy_stream, &model.batch_verify_results()?)?;
        }
        self.results_copied.record(&self.copy_stream)?;
        // Immediately pipeline commit + next-round draft (always 7 drafts) on the main stream.
        self.draft.batch_commit_and_draft(
            &stream,
            model.draft_shared(),
            slots,
            &prepared.starts,
            &model.batch_verify_taps_padded()?,
            &model.batch_verify_results_padded()?,
            &model.batch_verify_anchors_padded()?,
            &prepared.draft_samplings,
            prepared.verify_w,
            STEPS,
        )?;
        // Queue async pinned D2H of next round's confidences on `copy_stream` right after draft.
        self.enqueue_batch_conf_d2h(&stream, seqs)?;
        // Wait only for verify results (not draft!), so host verdict parsing, calibration,
        // `note_tokens` enqueue, and engine token streaming overlap with the draft graph.
        self.results_copied.synchronize()?;
        let verdicts = {
            let bs = self
                .batch_spec
                .as_ref()
                .context("batch spec buffers missing")?;
            model.complete_verify_batch(
                pending,
                &bs.pinned_results.as_slice()[..seqs * RESULT_LEN],
            )?
        };
        self.finish_batch_spec_round(&stream, model, slots, &prepared, &verdicts, &[])?;
        Ok(verdicts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_round_cost_is_positive_and_monotonic() {
        for ctx in [0usize, 2048, 16384] {
            for seqs in [1usize, 2, 4, 8, 16, 32] {
                let kv = batch_eff_kv_k(std::iter::repeat_n(ctx, seqs));
                let mut prev = 0.0;
                for w in 1..=VERIFY_ROWS {
                    let c = batch_round_cost_ms(seqs, w, kv);
                    assert!(c > prev, "ctx={ctx} seqs={seqs} w={w}: {c} <= {prev}");
                    prev = c;
                }
            }
            for w in 1..=VERIFY_ROWS {
                let mut prev = 0.0;
                for seqs in [1usize, 2, 4, 8, 16, 32] {
                    let kv = batch_eff_kv_k(std::iter::repeat_n(ctx, seqs));
                    let c = batch_round_cost_ms(seqs, w, kv);
                    assert!(c > prev, "ctx={ctx} seqs={seqs} w={w}: {c} <= {prev}");
                    prev = c;
                }
            }
        }
    }
}
