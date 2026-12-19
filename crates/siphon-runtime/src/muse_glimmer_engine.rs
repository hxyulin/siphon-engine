//! Backend-agnostic host orchestration for Meta Muse Glimmer 1.5 (+ optional DFlash-2,
//! multi-slot shared global KV pooling, host-RAM SWA prefix snapshots, and `BatchModel`).
//!
//! Uses zero-overhead static monomorphization (`MuseGlimmerEngine<B: MuseGlimmerBackend>`)
//! shared identically across NVIDIA CUDA (`CudaMuseGlimmerBackend`), Apple Silicon Metal
//! (`MetalMuseGlimmerBackend`), and CPU unit-test mocks.

use anyhow::{Result, bail, ensure};
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, Dflash2StepResult, MuseGlimmerConfig,
    MuseGlimmerKvMode, SamplingParams, SpecStepOutput, muse_glimmer::MG_MAX_LOGIT_ROWS,
    vision::PreparedImage,
};

use crate::{
    host_sampling::{sample_logits_host, verify_dflash_stochastic_host},
    kv_pool::{PrefixReusePlan, SharedKvSpanPool, SwaPrefixSnapshot, plan_snapshot_cuts},
};

/// DFlash-2 drafter geometry exposed by a backend when a drafter is attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflashSpec {
    /// Draft block length including the anchor token (e.g. `16`).
    pub block_size: usize,
    /// Number of drafted tokens per round (`block_size - 1`, e.g. `15`).
    pub num_draft_tokens: usize,
    /// Candidate selector top-K width (e.g. `16`).
    pub selector_top_k: usize,
}

/// Addressing mode for a single target forward chunk.
#[derive(Debug, Clone, Copy)]
pub enum TargetKvMode<'a> {
    /// Single-slot prefill, single-token decode, or DFlash-2 block verification.
    SingleSlot {
        /// Slot index (`0..max_batch`).
        slot: usize,
        /// Starting logical token position inside `slot`.
        pos0: usize,
        /// Starting token offset of `slot` inside the shared global KV slab.
        global_base: usize,
        /// Reserved global KV token limit for `slot`.
        global_limit: usize,
    },
    /// Multi-slot continuous-batching decode (`1` token per slot).
    BatchedSlots {
        /// Active slot indices.
        slots: &'a [usize],
        /// Current logical token position for each slot in `slots`.
        positions: &'a [usize],
        /// Starting global KV offset for each slot in `slots`.
        global_bases: &'a [usize],
        /// Reserved global KV limit for each slot in `slots`.
        global_limits: &'a [usize],
    },
}

/// Encoded multimodal vision spans produced before a prefill pass.
pub struct EncodedVisionBatch<V> {
    /// `(prompt_offset, device_embedding_buffer, num_merged_tokens)` tuples.
    pub spans: Vec<(usize, V, usize)>,
    /// Wall-clock seconds spent encoding uncached images.
    pub vision_seconds: f64,
    /// Number of images skipped because they fell inside the cached prefix.
    pub vision_cached: usize,
}

impl<V> Default for EncodedVisionBatch<V> {
    fn default() -> Self {
        Self {
            spans: Vec::new(),
            vision_seconds: 0.0,
            vision_cached: 0,
        }
    }
}

/// Low-level GPU execution primitives implemented by each Muse Glimmer 1.5 backend
/// (CUDA, Apple Silicon Metal, or CPU test mock).
///
/// All hot-path calls are statically dispatched via `MuseGlimmerEngine<B: MuseGlimmerBackend>`
/// with zero dynamic dispatch overhead.
pub trait MuseGlimmerBackend {
    /// Device-resident encoded vision embedding buffer type (`()` when vision is unsupported).
    type VisionSpan;

    /// Backend identifier reported by [`BatchModel::name`].
    fn backend_name(&self) -> &'static str;

    /// GPU / device marketing name.
    fn device_name(&self) -> String;

    /// Global KV cache precision mode.
    fn kv_mode(&self) -> MuseGlimmerKvMode;

    /// Total target + optional drafter weight bytes.
    fn total_weight_bytes(&self) -> usize;

    /// Maximum supported concurrent batch size for this backend.
    fn max_batch_limit(&self) -> usize;

    /// Vocabulary size (used by default verification helpers).
    fn vocab_size(&self) -> usize;

    /// Attached DFlash-2 drafter geometry, if any.
    fn dflash_spec(&self) -> Option<DflashSpec>;

    /// Whether a DFlash-2 drafter is attached.
    #[inline]
    fn has_dflash(&self) -> bool {
        self.dflash_spec().is_some()
    }

    /// Updates the backend's DFlash-2 context KV position (e.g. on reset or prefix rewind).
    fn set_dflash_ctx_len(&mut self, ctx_len: usize);

    /// Encodes any images overlapping `[cached_tokens..)` into device buffers.
    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        _cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        ensure!(
            images.is_empty(),
            "multimodal inputs are not yet supported by the {} backend",
            self.backend_name()
        );
        Ok(EncodedVisionBatch::default())
    }

    /// Optional hook invoked after a multimodal prefill finishes and encoded image buffers drop.
    fn after_vision_prefill(&mut self) {}

    /// Runs the target 52-layer forward pass for `tokens` into the backend's KV caches and
    /// logits/argmax scratch buffers.
    fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: TargetKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &Self::VisionSpan, usize)],
    ) -> Result<()>;

    /// Copies `rows` FP32 logit rows (`rows * vocab_size` floats) to host memory.
    fn read_logits(&self, rows: usize) -> Result<Vec<f32>>;

    /// Copies `rows` GPU-computed argmax token IDs to host memory.
    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>>;

    /// Copies 1 GPU-computed argmax token ID to host memory (zero heap allocation on hot decode).
    fn read_argmax_one(&self) -> Result<u32> {
        let ids = self.read_argmax(1)?;
        Ok(ids[0])
    }

    /// Returns `(num_swa_layers, swa_slot_bytes, dflash_layer_bytes)` for host-RAM snapshots.
    fn swa_snapshot_layout(&self, slot: usize) -> (usize, usize, Vec<usize>);

    /// Copies `slot`'s SWA (+ optional slot-0 DFlash-2) KV rings from device into `snap`.
    fn copy_swa_snapshot_to_host(&self, slot: usize, snap: &mut SwaPrefixSnapshot) -> Result<()>;

    /// Restores `slot`'s SWA (+ optional slot-0 DFlash-2) KV rings from `snap` onto device.
    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()>;

    /// Commits `n_toks` verified target hidden taps starting at `pos0` into DFlash-2 context KV.
    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()>;

    /// Runs the DFlash-2 draft pass + candidate selector lattice walk for `anchor_tok`,
    /// returning `(draft_tokens, per_slot_proposal_distributions)`.
    fn draft_dflash_block(
        &mut self,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<(Vec<u32>, Vec<[f32; 16]>)>;

    /// Reads the `n_slots * top_k` DFlash-2 candidate token IDs for host stochastic verification.
    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }

    /// Runs lossless stochastic coupled rejection sampling for a verified DFlash-2 block.
    ///
    /// Backends with dedicated GPU verification kernels (CUDA) or zero-copy unified memory
    /// (Metal) may override this for maximum throughput.
    fn verify_dflash_stochastic(
        &mut self,
        draft_toks: &[u32],
        draft_q_rows: &[[f32; 16]],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<(Vec<u32>, usize)> {
        let spec = self
            .dflash_spec()
            .ok_or_else(|| anyhow::anyhow!("verify_dflash_stochastic called without drafter"))?;
        let logits = self.read_logits(spec.block_size)?;
        let cand_ids = self.read_dflash_cand_ids()?;
        Ok(verify_dflash_stochastic_host(
            &logits,
            &cand_ids,
            draft_toks,
            draft_q_rows,
            self.vocab_size(),
            spec.selector_top_k,
            sampling,
            rng,
        ))
    }
}

/// Unified, zero-overhead host engine for Meta Muse Glimmer 1.5 across CUDA and Metal backends.
pub struct MuseGlimmerEngine<B: MuseGlimmerBackend> {
    backend: B,
    cfg: MuseGlimmerConfig,
    capacity: usize,
    max_batch: usize,
    max_chunk: usize,
    slots: SharedKvSpanPool,
}

impl<B: MuseGlimmerBackend> MuseGlimmerEngine<B> {
    /// Wraps a constructed backend with unified slot pooling, prefix caching, and decode orchestration.
    #[must_use]
    pub fn from_backend(
        backend: B,
        cfg: MuseGlimmerConfig,
        capacity: usize,
        max_batch: usize,
        max_chunk: usize,
    ) -> Self {
        let cap = capacity.max(cfg.sliding_window);
        let max_batch = max_batch.clamp(1, backend.max_batch_limit().min(MG_MAX_LOGIT_ROWS));
        let slots = SharedKvSpanPool::new(max_batch, cap);
        Self {
            backend,
            cfg,
            capacity: cap,
            max_batch,
            max_chunk: max_chunk.max(1),
            slots,
        }
    }

    /// Shared reference to the underlying backend.
    #[inline]
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable reference to the underlying backend.
    #[inline]
    #[must_use]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// GPU / device marketing name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.backend.device_name()
    }

    /// Model configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    /// Global KV mode.
    #[inline]
    #[must_use]
    pub fn kv_mode(&self) -> MuseGlimmerKvMode {
        self.backend.kv_mode()
    }

    /// Target + optional drafter weight bytes.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.backend.total_weight_bytes()
    }

    /// Whether a DFlash-2 speculative drafter is attached.
    #[inline]
    #[must_use]
    pub fn has_dflash(&self) -> bool {
        self.backend.has_dflash()
    }

    /// Maximum concurrent request slots allocated on this engine.
    #[inline]
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Aggregate global KV token capacity shared across all slots.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current sequence position of slot 0.
    #[inline]
    #[must_use]
    pub fn position(&self) -> usize {
        self.slots[0].pos
    }

    /// Current sequence position of `slot`.
    #[inline]
    #[must_use]
    pub fn slot_position(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.pos)
    }

    /// Resets KV positions for a fresh sequence on slot 0.
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    /// Resets KV position and live token tracking for `slot`.
    pub fn reset_slot(&mut self, slot: usize) {
        self.slots[slot].pos = 0;
        self.slots[slot].live_tokens.clear();
        if slot == 0 {
            self.backend.set_dflash_ctx_len(0);
        }
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` tokens in the shared global
    /// KV pool without evicting any active slot.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        self.slots.can_admit_slot(slot, need_tokens)
    }

    fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
        self.slots.ensure_slot_growth(slot, extra)
    }

    fn reserve_slot_global_span(
        &mut self,
        slot: usize,
        need_tokens: usize,
        has_warm_prefix: bool,
    ) -> Result<bool> {
        let preserved = self
            .slots
            .reserve_slot_global_span(slot, need_tokens, has_warm_prefix)?;
        if !preserved && slot == 0 {
            self.backend.set_dflash_ctx_len(0);
        }
        Ok(preserved)
    }

    fn capture_swa_snapshot_for_slot(&mut self, slot: usize) -> Result<()> {
        let (swa_layers, swa_slot_bytes, df_bytes) = self.backend.swa_snapshot_layout(slot);
        let mut snap =
            self.slots[slot].acquire_snapshot_buffer(swa_layers, swa_slot_bytes, &df_bytes);
        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.slots[slot].live_tokens);
        self.backend.copy_swa_snapshot_to_host(slot, &mut snap)?;
        self.slots[slot].swa_snaps.push(snap);
        Ok(())
    }

    fn restore_swa_snapshot_for_slot(&mut self, slot: usize, idx: usize) -> Result<usize> {
        let snap = self.slots[slot].swa_snaps.remove(idx);
        let snap_len = snap.tokens.len();
        self.backend.restore_swa_snapshot_from_host(slot, &snap)?;
        if slot == 0 {
            self.backend.set_dflash_ctx_len(snap_len);
        }
        self.slots[slot].pos = snap_len;
        self.slots[slot].live_tokens.truncate(snap_len);
        self.slots[slot].swa_snaps.push(snap);
        Ok(snap_len)
    }

    /// Prefills `tokens` in chunks on slot 0, committing DFlash-2 context KV if attached, and
    /// returns the last token's FP32 logits (`[vocab_size]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        self.prefill_chunks_for_slot(0, tokens, tokens, &[], true)
    }

    /// Prefills `tokens` with exact in-place prefix caching on slot 0 and returns
    /// `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_cached_with_images(tokens, tokens, &[])
    }

    /// Prefills `tokens` with optional multimodal images (`(prompt_offset, &PreparedImage)`) and
    /// exact prefix caching on slot 0 keyed by `cache_key`. Returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached_with_images(
        &mut self,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
    ) -> Result<(Vec<f32>, usize)> {
        let (logits, cached, _, _) =
            self.prefill_slot_cached_internal(0, tokens, cache_key, images, &[])?;
        Ok((logits, cached))
    }

    /// Prefills `tokens` on slot 0 and returns logits for EVERY position
    /// (`[tokens.len() * vocab_size]`), for `--eval-ppl` and exact reference comparison.
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.cfg.vocab_size;
        let logit_chunk = self.max_chunk.min(MG_MAX_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + logit_chunk).min(tokens.len())];
            let pos0 = self.slots[0].pos;
            let global_base = self.slots[0].global_base;
            let global_limit = self.slots[0].global_limit();
            self.backend.forward_target_chunk(
                chunk,
                TargetKvMode::SingleSlot {
                    slot: 0,
                    pos0,
                    global_base,
                    global_limit,
                },
                true,
                true,
                false,
                &[],
            )?;
            self.slots[0].pos += chunk.len();
            self.slots[0].live_tokens.extend_from_slice(chunk);
            let host = self.backend.read_logits(chunk.len())?;
            all.extend_from_slice(&host);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at slot 0's `pos` and returns the FP32 logits vector.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        self.backend.forward_target_chunk(
            &[token],
            TargetKvMode::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            false,
            &[],
        )?;
        if self.backend.has_dflash() {
            self.backend.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        self.backend.read_logits(1)
    }

    /// Runs a single target decode step on slot 0 with GPU-side greedy argmax (4 B readback).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        self.backend.forward_target_chunk(
            &[token],
            TargetKvMode::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            true,
            &[],
        )?;
        if self.backend.has_dflash() {
            self.backend.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        self.backend.read_argmax_one()
    }

    /// Runs a single target decode step on slot 0 and samples one token using `sampling`.
    pub fn step_sample(
        &mut self,
        token: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        if sampling.is_greedy() {
            return self.step_greedy(token);
        }
        let logits = self.step(token)?;
        Ok(sample_logits_host(&logits, sampling, rng))
    }

    /// Runs one batched plain decode step across `slots` (`1..=max_batch`), reading all 52 dense
    /// layers + `lm_head` once for the entire batch, and returns one next token ID per slot.
    pub fn step_batch_tokens(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let batch_lim = self.backend.max_batch_limit().min(MG_MAX_LOGIT_ROWS);
        ensure!(
            !slots.is_empty() && slots.len() == tokens.len() && slots.len() == samplings.len(),
            "step_batch_tokens requires equal non-empty slots/tokens/samplings lengths"
        );
        ensure!(
            slots.len() <= batch_lim,
            "batch size {} exceeds backend batch limit ({batch_lim})",
            slots.len()
        );
        for &s in slots {
            ensure!(
                s < self.max_batch,
                "slot {s} out of bounds (max_batch={})",
                self.max_batch
            );
            self.ensure_slot_growth(s, 1)?;
        }

        let b = slots.len();
        let mut positions = [0usize; MG_MAX_LOGIT_ROWS];
        let mut global_bases = [0usize; MG_MAX_LOGIT_ROWS];
        let mut global_limits = [0usize; MG_MAX_LOGIT_ROWS];
        for (i, &s) in slots.iter().enumerate() {
            positions[i] = self.slots[s].pos;
            global_bases[i] = self.slots[s].global_base;
            global_limits[i] = self.slots[s].global_limit();
        }

        let all_greedy = samplings.iter().all(|s| s.is_greedy());
        self.backend.forward_target_chunk(
            tokens,
            TargetKvMode::BatchedSlots {
                slots,
                positions: &positions[..b],
                global_bases: &global_bases[..b],
                global_limits: &global_limits[..b],
            },
            true,
            true,
            all_greedy,
            &[],
        )?;

        for (&s, &tok) in slots.iter().zip(tokens.iter()) {
            self.slots[s].pos += 1;
            self.slots[s].live_tokens.push(tok);
        }

        if all_greedy {
            self.backend.read_argmax(b)
        } else {
            let v = self.cfg.vocab_size;
            let host = self.backend.read_logits(b)?;
            let mut out = Vec::with_capacity(b);
            for (bi, (&s, samp)) in slots.iter().zip(samplings.iter()).enumerate() {
                let row = &host[bi * v..(bi + 1) * v];
                out.push(sample_logits_host(row, samp, &mut self.slots[s].rng_state));
            }
            Ok(out)
        }
    }

    /// Runs one DFlash-2 speculative draft + target verify round anchored at `anchor_tok` on slot 0.
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(spec) = self.backend.dflash_spec() else {
            bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = spec.block_size;
        let n_slots = spec.num_draft_tokens;

        if self.ensure_slot_growth(0, blk_size).is_err() {
            let next = self.step_sample(anchor_tok, sampling, rng)?;
            return Ok(Dflash2StepResult {
                emitted: vec![next],
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        let (draft_toks, draft_q_rows) =
            self.backend
                .draft_dflash_block(anchor_tok, sampling.temperature, rng)?;

        let mut verify_toks = Vec::with_capacity(blk_size);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let pos0 = self.slots[0].pos;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        let greedy = sampling.temperature <= 0.0;
        self.backend.forward_target_chunk(
            &verify_toks,
            TargetKvMode::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            greedy,
            &[],
        )?;

        let (emitted, accepted) = if greedy {
            let gpu_argmax = self.backend.read_argmax(blk_size)?;
            let mut emitted = Vec::with_capacity(blk_size);
            let mut accepted = 0usize;
            for (e, &cand) in draft_toks.iter().enumerate() {
                let target_tok = gpu_argmax[e];
                if target_tok == cand {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(target_tok);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(gpu_argmax[n_slots]);
            }
            (emitted, accepted)
        } else {
            self.backend
                .verify_dflash_stochastic(&draft_toks, &draft_q_rows, sampling, rng)?
        };

        let n_commit = accepted + 1;
        self.backend.commit_dflash_context(pos0, n_commit)?;
        self.slots[0].pos += n_commit;
        self.slots[0]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);

        Ok(Dflash2StepResult {
            emitted,
            accepted_drafts: accepted,
            proposed_drafts: n_slots,
        })
    }

    fn prefill_slot_cached_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
        save_points: &[usize],
    ) -> Result<(Vec<f32>, usize, f64, usize)> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            cache_key.len() == tokens.len(),
            "cache_key length {} != tokens length {}",
            cache_key.len(),
            tokens.len()
        );
        ensure!(
            tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );

        let has_warm_prefix = !self.slots[slot].live_tokens.is_empty()
            && self.slots[slot]
                .live_tokens
                .first()
                .zip(cache_key.first())
                .is_some_and(|(a, b)| a == b);
        let preserved = self.reserve_slot_global_span(slot, tokens.len(), has_warm_prefix)?;

        let cached_tokens = if preserved {
            match self
                .slots
                .plan_prefix_reuse(slot, cache_key, self.cfg.sliding_window)
            {
                PrefixReusePlan::Live(live_usable) => {
                    self.slots[slot].pos = live_usable;
                    self.slots[slot].live_tokens.truncate(live_usable);
                    if slot == 0 {
                        self.backend.set_dflash_ctx_len(live_usable);
                    }
                    live_usable
                }
                PrefixReusePlan::RestoreSnapshot { idx, .. } => {
                    self.restore_swa_snapshot_for_slot(slot, idx)?
                }
                PrefixReusePlan::Reset => {
                    self.reset_slot(slot);
                    0
                }
            }
        } else {
            0
        };

        let encoded_vision = self.backend.encode_vision_images(images, cached_tokens)?;
        let had_encoded_images = !encoded_vision.spans.is_empty();
        let vision_seconds = encoded_vision.vision_seconds;
        let vision_cached = encoded_vision.vision_cached;

        let snap_cuts = plan_snapshot_cuts(save_points, cached_tokens, tokens.len());

        let prefill_res = {
            let vis_spans: Vec<(usize, &B::VisionSpan, usize)> = encoded_vision
                .spans
                .iter()
                .map(|(off, buf, n)| (*off, buf, *n))
                .collect();
            let mut cursor = cached_tokens;
            for cut in snap_cuts {
                if cut > cursor {
                    self.prefill_chunks_for_slot(
                        slot,
                        &tokens[cursor..cut],
                        &cache_key[cursor..cut],
                        &vis_spans,
                        false,
                    )?;
                    self.capture_swa_snapshot_for_slot(slot)?;
                    cursor = cut;
                }
            }
            if cursor == tokens.len() - 1
                && self.slots[slot].pos > 0
                && !self.slots[slot]
                    .swa_snaps
                    .iter()
                    .any(|s| s.tokens == self.slots[slot].live_tokens)
            {
                self.capture_swa_snapshot_for_slot(slot)?;
            }
            self.prefill_chunks_for_slot(
                slot,
                &tokens[cursor..],
                &cache_key[cursor..],
                &vis_spans,
                true,
            )
        };
        drop(encoded_vision);
        if had_encoded_images {
            self.backend.after_vision_prefill();
        }
        let last_logits = prefill_res?;
        Ok((last_logits, cached_tokens, vision_seconds, vision_cached))
    }

    fn prefill_chunks_for_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_keys: &[u32],
        vision_spans: &[(usize, &B::VisionSpan, usize)],
        return_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let key_chunk = &cache_keys[offset..end];
            let is_last = return_last_logits && end == tokens.len();
            let pos0 = self.slots[slot].pos;
            let global_base = self.slots[slot].global_base;
            let global_limit = self.slots[slot].global_limit();
            self.backend.forward_target_chunk(
                chunk,
                TargetKvMode::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                },
                is_last,
                false,
                false,
                vision_spans,
            )?;
            if slot == 0 && self.backend.has_dflash() {
                self.backend.commit_dflash_context(pos0, chunk.len())?;
            }
            self.slots[slot].pos += chunk.len();
            self.slots[slot].live_tokens.extend_from_slice(key_chunk);
            if is_last {
                last_logits = self.backend.read_logits(1)?;
            }
            offset = end;
        }
        Ok(last_logits)
    }
}

impl<B: MuseGlimmerBackend> BatchModel for MuseGlimmerEngine<B> {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        self.backend.backend_name()
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.has_dflash()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> Result<(u32, f64, usize)> {
        let res = self.prefill_slot_cached(slot, prompt, prompt, media, &[], sampling)?;
        Ok((res.first_token, res.vision_seconds, res.vision_cached))
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        self.slots[slot].rng_state = sampling.seed;
        let image_refs: Vec<(usize, &PreparedImage)> =
            media.iter().map(|m| (m.offset, m.image)).collect();
        let (logits, cached_tokens, vision_seconds, vision_cached) =
            self.prefill_slot_cached_internal(slot, prompt, key, &image_refs, save_points)?;
        let first_token = sample_logits_host(&logits, &sampling, &mut self.slots[slot].rng_state);
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds,
            vision_cached,
        })
    }

    fn slot_position(&self, slot: usize) -> usize {
        Self::slot_position(self, slot)
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        if max_remaining <= 1 || !self.has_dflash() {
            let toks = self.step_batch_tokens(&[0], &[token], &[sampling])?;
            return Ok(SpecStepOutput {
                tokens: toks,
                drafted: 0,
            });
        }
        let mut rng = self.slots[0].rng_state;
        let round = self.step_dflash2(token, &sampling, &mut rng)?;
        self.slots[0].rng_state = rng;
        Ok(SpecStepOutput {
            tokens: round.emitted,
            drafted: round.proposed_drafts,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        self.step_batch_tokens(slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn release_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::MAX_SWA_SNAPSHOTS;

    /// Deterministic CPU-only mock backend for exercising every Muse Glimmer engine path
    /// without a GPU: chunked prefill, SWA snapshots/eviction, DFlash-2 acceptance/rollback,
    /// and multi-slot continuous batching.
    struct MockMuseGlimmerBackend {
        vocab: usize,
        max_batch: usize,
        dflash: Option<DflashSpec>,
        dflash_ctx_len: usize,
        /// Per-slot mock SWA state bytes (tracks last written token + pos).
        slot_swa_state: Vec<Vec<u8>>,
        /// Recorded chunk lengths passed to `forward_target_chunk`.
        forward_chunks: Vec<usize>,
        /// Recorded `(pos0, n_toks)` commits to `commit_dflash_context`.
        dflash_commits: Vec<(usize, usize)>,
        /// Scripted draft tokens returned by `draft_dflash_block` (cycles if empty).
        scripted_drafts: Vec<u32>,
        /// Last produced FP32 logits (`[rows, vocab]`).
        logits: Vec<f32>,
        /// Last produced argmax IDs (`[rows]`).
        argmax_ids: Vec<u32>,
        /// Last produced DFlash candidate IDs (`[n_slots * top_k]`).
        cand_ids: Vec<u32>,
    }

    impl MockMuseGlimmerBackend {
        fn new(vocab: usize, max_batch: usize, dflash: Option<DflashSpec>) -> Self {
            Self {
                vocab,
                max_batch,
                dflash,
                dflash_ctx_len: 0,
                slot_swa_state: vec![vec![0u8; 16]; max_batch],
                forward_chunks: Vec::new(),
                dflash_commits: Vec::new(),
                scripted_drafts: Vec::new(),
                logits: Vec::new(),
                argmax_ids: Vec::new(),
                cand_ids: Vec::new(),
            }
        }

        /// Deterministic target next-token rule: `(tok + pos + 1) % vocab`.
        fn predict_next(&self, tok: u32, pos: usize) -> u32 {
            ((tok as usize + pos + 1) % self.vocab) as u32
        }
    }

    impl MuseGlimmerBackend for MockMuseGlimmerBackend {
        type VisionSpan = ();

        fn backend_name(&self) -> &'static str {
            "muse_glimmer_mock"
        }

        fn device_name(&self) -> String {
            "Mock CPU".to_owned()
        }

        fn kv_mode(&self) -> MuseGlimmerKvMode {
            MuseGlimmerKvMode::Nvfp4
        }

        fn total_weight_bytes(&self) -> usize {
            1024
        }

        fn max_batch_limit(&self) -> usize {
            self.max_batch
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn dflash_spec(&self) -> Option<DflashSpec> {
            self.dflash
        }

        fn set_dflash_ctx_len(&mut self, ctx_len: usize) {
            self.dflash_ctx_len = ctx_len;
        }

        fn forward_target_chunk(
            &mut self,
            tokens: &[u32],
            kv_mode: TargetKvMode<'_>,
            compute_logits: bool,
            all_rows_logits: bool,
            _run_argmax: bool,
            _vision_spans: &[(usize, &Self::VisionSpan, usize)],
        ) -> Result<()> {
            self.forward_chunks.push(tokens.len());

            // Stamp slot SWA state so snapshot save/restore round-trips can be verified.
            let mut row_targets = Vec::new();
            match kv_mode {
                TargetKvMode::SingleSlot { slot, pos0, .. } => {
                    for (i, &tok) in tokens.iter().enumerate() {
                        let p = pos0 + i;
                        self.slot_swa_state[slot][0..8].copy_from_slice(&(p as u64).to_le_bytes());
                        self.slot_swa_state[slot][8..12].copy_from_slice(&tok.to_le_bytes());
                        row_targets.push(self.predict_next(tok, p));
                    }
                }
                TargetKvMode::BatchedSlots {
                    slots, positions, ..
                } => {
                    for ((&slot, &pos), &tok) in
                        slots.iter().zip(positions.iter()).zip(tokens.iter())
                    {
                        self.slot_swa_state[slot][0..8]
                            .copy_from_slice(&(pos as u64).to_le_bytes());
                        self.slot_swa_state[slot][8..12].copy_from_slice(&tok.to_le_bytes());
                        row_targets.push(self.predict_next(tok, pos));
                    }
                }
            }

            if compute_logits {
                let rows: &[u32] = if all_rows_logits {
                    &row_targets
                } else {
                    &row_targets[row_targets.len() - 1..]
                };
                self.logits.clear();
                self.logits.resize(rows.len() * self.vocab, -10.0);
                self.argmax_ids.clear();
                for (r, &target_tok) in rows.iter().enumerate() {
                    self.logits[r * self.vocab + target_tok as usize] = 10.0;
                    self.argmax_ids.push(target_tok);
                }
            }
            Ok(())
        }

        fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
            Ok(self.logits[..rows * self.vocab].to_vec())
        }

        fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
            Ok(self.argmax_ids[..rows].to_vec())
        }

        fn swa_snapshot_layout(&self, slot: usize) -> (usize, usize, Vec<usize>) {
            let df_bytes = if slot == 0 && self.dflash.is_some() {
                vec![8]
            } else {
                Vec::new()
            };
            (1, 16, df_bytes)
        }

        fn copy_swa_snapshot_to_host(
            &self,
            slot: usize,
            snap: &mut SwaPrefixSnapshot,
        ) -> Result<()> {
            snap.swa_k[0].copy_from_slice(&self.slot_swa_state[slot]);
            snap.swa_v[0].copy_from_slice(&self.slot_swa_state[slot]);
            if slot == 0 && !snap.dflash_k.is_empty() {
                let b = (self.dflash_ctx_len as u64).to_le_bytes();
                snap.dflash_k[0].copy_from_slice(&b);
                snap.dflash_v[0].copy_from_slice(&b);
            }
            Ok(())
        }

        fn restore_swa_snapshot_from_host(
            &mut self,
            slot: usize,
            snap: &SwaPrefixSnapshot,
        ) -> Result<()> {
            self.slot_swa_state[slot].copy_from_slice(&snap.swa_k[0]);
            if slot == 0 && !snap.dflash_k.is_empty() {
                self.dflash_ctx_len =
                    u64::from_le_bytes(snap.dflash_k[0][0..8].try_into()?) as usize;
            }
            Ok(())
        }

        fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
            self.dflash_commits.push((pos0, n_toks));
            self.dflash_ctx_len = pos0 + n_toks;
            Ok(())
        }

        fn draft_dflash_block(
            &mut self,
            anchor_tok: u32,
            _temperature: f32,
            _rng: &mut u64,
        ) -> Result<(Vec<u32>, Vec<[f32; 16]>)> {
            let spec = self.dflash.expect("dflash spec");
            let n = spec.num_draft_tokens;
            let top_k = spec.selector_top_k;
            let mut toks = Vec::with_capacity(n);
            let mut qs = Vec::with_capacity(n);
            self.cand_ids.clear();
            for e in 0..n {
                let d = self
                    .scripted_drafts
                    .get(e)
                    .copied()
                    .unwrap_or((anchor_tok + e as u32 + 1) % self.vocab as u32);
                toks.push(d);
                let mut q = [0.0_f32; 16];
                q[0] = 1.0;
                qs.push(q);
                self.cand_ids.push(d);
                for c in 1..top_k {
                    self.cand_ids.push((d + c as u32) % self.vocab as u32);
                }
            }
            Ok((toks, qs))
        }

        fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
            Ok(self.cand_ids.clone())
        }
    }

    fn tiny_cfg(vocab: usize, swa_window: usize) -> MuseGlimmerConfig {
        let mut cfg =
            MuseGlimmerConfig::from_json_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        cfg.vocab_size = vocab;
        cfg.sliding_window = swa_window;
        cfg
    }

    fn greedy_params() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        }
    }

    #[test]
    fn mock_engine_chunked_prefill_and_all_logits() {
        let cfg = tiny_cfg(32, 16);
        let backend = MockMuseGlimmerBackend::new(32, 2, None);
        let mut engine = MuseGlimmerEngine::from_backend(backend, cfg, 64, 2, 4);

        let prompt: Vec<u32> = (0..10).collect();
        let last_logits = engine.prefill(&prompt).unwrap();
        assert_eq!(last_logits.len(), 32);
        assert_eq!(engine.position(), 10);
        // 10 tokens with max_chunk=4 -> chunks [4, 4, 2]
        assert_eq!(engine.backend().forward_chunks, vec![4, 4, 2]);
        let expected_next = 19u32;
        assert_eq!(
            crate::host_sampling::argmax_f32(&last_logits),
            expected_next
        );

        let step_tok = engine.step_greedy(expected_next).unwrap();
        assert_eq!(engine.position(), 11);
        assert_eq!(step_tok, ((expected_next as usize + 10 + 1) % 32) as u32);

        engine.reset();
        assert_eq!(engine.position(), 0);
        let all = engine.prefill_all_logits(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(all.len(), 5 * 32);
        for i in 0..5usize {
            let row = &all[i * 32..(i + 1) * 32];
            assert_eq!(
                crate::host_sampling::argmax_f32(row),
                (((i + 1) + i + 1) % 32) as u32
            );
        }
    }

    #[test]
    fn mock_engine_dflash2_partial_accept_full_accept_and_rollback() {
        let cfg = tiny_cfg(64, 16);
        let spec = DflashSpec {
            block_size: 4,
            num_draft_tokens: 3,
            selector_top_k: 4,
        };
        let backend = MockMuseGlimmerBackend::new(64, 1, Some(spec));
        let mut engine = MuseGlimmerEngine::from_backend(backend, cfg, 64, 1, 8);

        let _ = engine.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(engine.position(), 3);
        assert_eq!(engine.backend().dflash_ctx_len, 3);

        // Anchor at pos=3 is tok=10.
        // Target predicts:
        //   e=0 (anchor=10, pos=3): (10 + 3 + 1) = 14
        //   e=1 (d0=14, pos=4):     (14 + 4 + 1) = 19
        //   e=2 (d1=99%64=35 -> WRONG, expect 19!): mismatch at e=1!
        engine.backend_mut().scripted_drafts = vec![14, 99 % 64, 7];
        let mut rng = 7u64;
        let r1 = engine.step_dflash2(10, &greedy_params(), &mut rng).unwrap();
        assert_eq!(r1.proposed_drafts, 3);
        assert_eq!(r1.accepted_drafts, 1);
        assert_eq!(r1.emitted, vec![14, 19]);
        // Only accepted + 1 = 2 tokens committed to pos and DFlash context!
        assert_eq!(engine.position(), 5);
        assert_eq!(engine.backend().dflash_ctx_len, 5);
        assert_eq!(engine.backend().dflash_commits.last(), Some(&(3, 2)));

        // Full acceptance + bonus token starting at pos=5 with anchor=19:
        //   e=0 (19, pos=5) -> 25
        //   e=1 (25, pos=6) -> 32
        //   e=2 (32, pos=7) -> 40
        //   bonus (40, pos=8) -> 49
        engine.backend_mut().scripted_drafts = vec![25, 32, 40];
        let r2 = engine.step_dflash2(19, &greedy_params(), &mut rng).unwrap();
        assert_eq!(r2.accepted_drafts, 3);
        assert_eq!(r2.emitted, vec![25, 32, 40, 49]);
        assert_eq!(engine.position(), 9);
        assert_eq!(engine.backend().dflash_ctx_len, 9);

        // Stochastic verification path also exercises default `verify_dflash_stochastic`.
        let stoch = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 8,
            seed: 123,
        };
        let r3 = engine.step_dflash2(49, &stoch, &mut rng).unwrap();
        assert_eq!(r3.emitted.len(), r3.accepted_drafts + 1);
        assert_eq!(engine.position(), 9 + r3.accepted_drafts + 1);
        assert_eq!(engine.backend().dflash_ctx_len, engine.position());
    }

    #[test]
    fn mock_engine_prefix_snapshots_hit_restore_and_lru_eviction() {
        // SWA window = 8, so any live_len > 8 requires a snapshot to fork cleanly.
        let cfg = tiny_cfg(64, 8);
        let spec = DflashSpec {
            block_size: 4,
            num_draft_tokens: 3,
            selector_top_k: 4,
        };
        let backend = MockMuseGlimmerBackend::new(64, 2, Some(spec));
        let mut engine = MuseGlimmerEngine::from_backend(backend, cfg, 128, 2, 8);

        // Turn 1: 12 tokens (> swa_window=8) with turn savepoint at 6.
        let p1: Vec<u32> = (10..22).collect();
        let r1 = engine
            .prefill_slot_cached(0, &p1, &p1, &[], &[6], greedy_params())
            .unwrap();
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(engine.slot_position(0), 12);

        // Turn 2: strictly extends p1 -> full live hit at 12.
        let mut p2 = p1.clone();
        p2.extend([30, 31, 32]);
        let r2 = engine
            .prefill_slot_cached(0, &p2, &p2, &[], &[6, 12], greedy_params())
            .unwrap();
        assert_eq!(r2.cached_tokens, 12);
        assert_eq!(engine.slot_position(0), 15);

        // Turn 3: forks at savepoint 6 after SWA wrap (live_len=15 > 8) -> restores snapshot 6!
        let mut p3 = p1[..6].to_vec();
        p3.extend([40, 41]);
        let r3 = engine
            .prefill_slot_cached(0, &p3, &p3, &[], &[], greedy_params())
            .unwrap();
        assert_eq!(r3.cached_tokens, 6);
        assert_eq!(engine.slot_position(0), 8);
        assert_eq!(engine.backend().dflash_ctx_len, 8);

        // Exercise LRU eviction (> MAX_SWA_SNAPSHOTS distinct prefixes).
        for k in 0..(MAX_SWA_SNAPSHOTS + 3) {
            let mut prompt = p1[..6].to_vec();
            prompt.extend((0..(k + 2)).map(|i| ((i + k * 5) % 60) as u32));
            let _ = engine
                .prefill_slot_cached(0, &prompt, &prompt, &[], &[], greedy_params())
                .unwrap();
            assert!(engine.slots[0].swa_snaps.len() <= MAX_SWA_SNAPSHOTS);
        }
    }

    #[test]
    fn mock_engine_batched_multi_slot_stepping() {
        let cfg = tiny_cfg(64, 16);
        let backend = MockMuseGlimmerBackend::new(64, 4, None);
        let mut engine = MuseGlimmerEngine::from_backend(backend, cfg, 64, 4, 8);

        assert!(engine.can_admit(0, 10));
        let t0 = engine
            .prefill_slot(0, &[1, 2, 3, 4], greedy_params())
            .unwrap();
        assert!(engine.can_admit(1, 10));
        let t1 = engine
            .prefill_slot(1, &[10, 11, 12], greedy_params())
            .unwrap();
        assert_eq!(engine.slot_position(0), 4);
        assert_eq!(engine.slot_position(1), 3);

        let next = engine
            .step_batch(&[0, 1], &[t0, t1], &[greedy_params(), greedy_params()])
            .unwrap();
        assert_eq!(next.len(), 2);
        assert_eq!(engine.slot_position(0), 5);
        assert_eq!(engine.slot_position(1), 4);
        assert_eq!(next[0], ((t0 as usize + 4 + 1) % 64) as u32);
        assert_eq!(next[1], ((t1 as usize + 3 + 1) % 64) as u32);

        // Sampled batch step exercises non-greedy logits readback + per-slot RNG.
        let stoch = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            min_p: 0.0,
            top_k: 4,
            seed: 9,
        };
        let sampled = engine
            .step_batch(&[0, 1], &next, &[stoch, greedy_params()])
            .unwrap();
        assert_eq!(sampled.len(), 2);
        assert_eq!(engine.slot_position(0), 6);
        assert_eq!(engine.slot_position(1), 5);

        engine.release_slot(1);
        assert!(!engine.slots[1].active);
    }
}
