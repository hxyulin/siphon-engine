//! Speculative decoding with the DSpark draft: each round verifies the anchor and up to 7
//! drafts in one pass and emits the kept drafts and the target's next token.
//!
//! A round, after the prompt's prefill has committed its taps to the draft and the draft
//! has run its first block:
//!
//! 1. [`Model::start_verify`] runs the anchor and the round's leading drafts as one pass,
//!    of the width [`Width`] chose, and keeps the longest matching run of `a` drafts.
//! 2. The draft commits the taps of the kept rows `0..=a` and runs its block from the new
//!    anchor, both of which the verify left on the device, and drafts the next round.
//! 3. [`Model::finish_verify`] synchronizes once to read the verdict, and the host reads
//!    the new drafts' confidences to choose the next width.
//!
//! Acceptance keeps only drafts equal to the target's own token, and the verify pass gives
//! every row the same result at every width, so the output equals greedy decoding through
//! the verify pass one row at a time, whatever the draft proposes and whatever widths the
//! rounds verify ([`greedy_by_verify`]).
//!
//! With the model sampling ([`Model::set_sampling`]), each verify row draws its token from
//! the target's filtered distribution with the request's seed and the token's position,
//! and a draft is kept when it equals that draw. The draft proposes one token per
//! position, so this is the standard rule for a point-mass proposal: keep the draft with
//! probability p(x), and after a rejection draw from p without it. The output follows the
//! target's distribution exactly and equals sampling through one-row verifies with the
//! same seed (see `docs/engine.md`). The draft's proposal is its coupled pick
//! ([`Draft::set_sampling`]): the best of its logits over T plus the noise of the
//! verify's draw at the same position, which is the target's draw whenever the two
//! distributions are close enough. It changes how often drafts are kept, not the output.
//!
//! When no width is expected to emit tokens faster than plain decoding, a policy with
//! plain prices ([`WidthPolicy::with_plain`]) runs plain steps instead
//! ([`Model::step_with_taps`]), which record the draft's taps. After a run of steps the
//! draft commits their taps and drafts from the new anchor, and the policy decides again.
//! Plain steps sum in other orders than the verify pass, so the output then equals
//! greedy decoding along the same path one token at a time ([`greedy_by_path`]).

use std::{
    ops::ControlFlow,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, CudaView, sys::CUevent_flags};
use half::bf16;
use siphon::Checkpoint;
pub use siphon::tree::{BranchStrategy, DEFAULT_MIN_BRANCH_ENTROPY, SpecTree, SpecTreeConfig};
use siphon::tree::{
    choose_branch_parent, choose_branch_parent_by_entropy, entropy_nats,
    sample_without_replacement, secondary_draw_uniform,
};

mod batch;
mod host;
mod policy;
mod prefix;
mod pricing;

use batch::BatchSpecBuffers;
pub use host::{
    DISK_FORMAT, DISK_FORMAT_L3, DiskLoaded, DiskSaved, DiskTierConfig, DiskTierStats,
    HOST_CHUNK_POSITIONS, ParkSaved,
};
use policy::{Calibration, FIRST_PLAIN_RUN, MAX_PLAIN_RUN, Next};
pub use policy::{Drafts, Plain, SpecStats, SweepRow, Width, WidthPolicy};
use prefix::PrefixCache;
pub use prefix::{PrefixHit, PrefixTier};
pub use pricing::{greedy_by_path, greedy_by_verify, plain_times, price, verify_times};

use crate::{
    draft::{Draft, DraftOptions, STEPS, WINDOW},
    gpu::{PinnedBuf, sync_event},
    host_sampling::splitmix64,
    model::{
        Accept, AcceptTree, ImageSource, Model, PrefillLogits, Sampling, VerifyTokens,
        VerifyTreeTokens,
    },
    ops::{
        linear::Linear,
        spec::{RESULT_LEN, Spec, VERIFY_ROWS},
    },
    weights::{
        dflash2::DFLASH2_WINDOW,
        draft::{DraftWeights, HIDDEN},
    },
};

/// Prompt rows whose taps [`Speculator::restart`] commits again: the slots of the draft's
/// rings, the window and a block. DFlash 2's rings, 2056 slots, are the longest.
const TAIL: usize = DFLASH2_WINDOW + STEPS + 1;
const _: () = assert!(TAIL == siphon::memory::TAIL_ROWS);
const _: () = assert!(
    DFLASH2_WINDOW >= WINDOW,
    "TAIL covers the bundled draft's rings"
);

/// A prompt as the speculator prefills it: the tokens the model runs, the key the prefix
/// cache matches it by, and the rows of its images.
///
/// The key has one id per token. For a prompt of text it is the tokens. Two prompts whose
/// images differ have the same placeholder tokens, so the caller replaces each image's
/// placeholders in the key with ids that its image's hash decides, above every token id.
/// The cache saves and compares keys only, so an entry serves a prompt only when every
/// image below its boundary is the same.
pub struct Prompt<'a> {
    /// The token IDs passed to the model, including any image placeholders.
    pub tokens: &'a [u32],
    /// The IDs compared by the prefix cache, one per position in `tokens`.
    pub key: &'a [u32],
    /// Gives the image rows of each chunk ([`Model::prefill_with_images`]); `None` for a
    /// prompt without images.
    pub images: Option<ImageSource<'a>>,
}

impl<'a> Prompt<'a> {
    /// A prompt of text, its tokens as its key.
    #[must_use]
    pub fn text(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            key: tokens,
            images: None,
        }
    }

    /// The image source for one prefill call of several, borrowed for that call.
    fn images<'b>(images: &'b mut Option<ImageSource<'_>>) -> Option<ImageSource<'b>> {
        match images {
            Some(images) => Some(&mut **images),
            None => None,
        }
    }

    fn check(&self) -> anyhow::Result<()> {
        ensure!(!self.tokens.is_empty(), "nothing to prefill");
        ensure!(
            self.key.len() == self.tokens.len(),
            "the prompt's key has {} ids for {} tokens",
            self.key.len(),
            self.tokens.len()
        );
        Ok(())
    }
}

/// The draft and the round loop for one sequence of a [`Model`].
///
/// Load a compatible draft with [`load_draft`], attach it with [`Self::with_draft`],
/// then [`Self::prefill`] the prompt and [`Self::generate`] from the resulting anchor.
/// Keep the target model and draft on the same CUDA device throughout the sequence.
#[expect(
    clippy::struct_excessive_bools,
    reason = "in-flight event flags and coupled mode"
)]
pub struct Speculator {
    draft: Draft,
    linear: Linear,
    spec: Spec,
    width: Width,
    /// Dedicated copy stream for overlapping verify D2H transfers with draft execution.
    copy_stream: Arc<CudaStream>,
    /// Two ping-pong sets of reusable `[before, verified, drafted]` timing events for
    /// single-stream verify rounds, eliminating per-round CUDA event allocations.
    round_events: [[CudaEvent; 3]; 2],
    round_event_pending: [bool; 2],
    round_event_slot: usize,
    /// Reusable `[before, after]` timing events for plain-step probes.
    probe_events: [CudaEvent; 2],
    probe_event_pending: bool,
    /// Lightweight synchronization events (timing disabled) for cross-stream overlap.
    sync_verified: CudaEvent,
    sync_drafted: CudaEvent,
    results_copied: CudaEvent,
    conf_copied: CudaEvent,
    /// Whether `copy_stream` has an in-flight async D2H of single-stream draft confidences.
    conf_in_flight: bool,
    /// Dedicated event and pinned host buffers for zero-sync single-stream tree draft reads
    /// (`cand`, `q_probs`, `draft_ids`, and winning tree `path`).
    tree_dist_copied: CudaEvent,
    tree_dist_in_flight: bool,
    pinned_tree_path: PinnedBuf<i32>,
    pinned_tree_cand: PinnedBuf<i32>,
    pinned_tree_q: PinnedBuf<f32>,
    pinned_tree_ids: PinnedBuf<i32>,
    /// Persistent page-locked host buffers for single-stream verify results, draft
    /// confidences, and random drafts.
    pinned_verify_result: PinnedBuf<i32>,
    pinned_conf: PinnedBuf<f32>,
    pinned_random: PinnedBuf<i32>,
    random_h2d_done: CudaEvent,
    /// Random drafts of [`Drafts::Random`], uploaded each round.
    random: CudaSlice<i32>,
    /// The taps of the prompt's last rows, up to [`TAIL`] of them, oldest first, in host
    /// memory for [`Self::restart`] (0 bytes of VRAM).
    tail: Vec<bf16>,
    /// Whether [`Self::prefill`] copies the prompt's tail taps to host memory for
    /// [`Self::restart`]. Defaults to `true`; servers that never call `restart` can disable
    /// it to skip the D2H copy.
    keep_tail: bool,
    tail_rows: usize,
    /// The taps of the current run of plain steps, up to [`MAX_PLAIN_RUN`] rows.
    plain_taps: CudaSlice<bf16>,
    calibration: Calibration,
    /// Elements of one position's taps.
    row_len: usize,
    prompt_len: usize,
    stats: SpecStats,
    /// The sequence the draft follows through batched steps, if any.
    batched: Option<Batched>,
    /// The prefix cache, with [`Self::enable_prefix_cache`].
    prefix: Option<PrefixCache>,
    /// The sequence whose committed positions the draft's global layers hold: changes
    /// whenever the draft starts a sequence from position 0.
    draft_sequence: u64,
    /// Called after each verify round, for measurements ([`Self::set_round_hook`]).
    round_hook: Option<RoundHook>,
    /// Whether a sampling request drafts coupled picks ([`Self::set_coupled_drafts`]).
    coupled: bool,
    /// Rows of the prefill chunks [`Self::rebuild`] runs ([`Self::set_prefill_chunk`]).
    prefill_chunk: usize,
    /// Pre-allocated batched speculation buffers (packed token cache slots + pinned D2H).
    batch_spec: Option<BatchSpecBuffers>,
    /// Running per-confidence-bin acceptance calibration for batched DFlash 2 width choice.
    batch_calibration: Calibration,
    /// Configuration for opt-in 2-branch speculative tree verification (disabled by default).
    tree_config: SpecTreeConfig,
}

impl Drop for Speculator {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
        let _ = self.random_h2d_done.synchronize();
    }
}

/// Linear vs 2-branch tree dispatch for single-stream verify rounds.
#[derive(Clone, Copy)]
enum SingleVerifyKind {
    Linear { run_draft: bool },
    Tree,
}

/// What a verify round saw, for [`Speculator::set_round_hook`].
pub struct RoundRecord<'a> {
    /// The anchor's position: verify row `j` draws the token at `start + j + 1`.
    pub start: usize,
    /// The drafts the round verified, after the anchor.
    pub drafts: &'a [u32],
    /// The draft's logits for each of `drafts`, F32 `[drafts, vocab]`, after
    /// [`Speculator::record_draft_logits`]; empty otherwise.
    pub draft_logits: &'a [f32],
    /// The target's logits for each verified row, the anchor's first, F32
    /// `[drafts + 1, vocab]`.
    pub target_logits: &'a [f32],
    /// Each verified row's token, greedy or drawn, the anchor's row first.
    pub drawn: &'a [u32],
    /// Drafts kept.
    pub accepted: usize,
}

/// A callback that sees every verify round.
pub type RoundHook = Box<dyn FnMut(&RoundRecord<'_>) -> anyhow::Result<()> + Send>;

/// A sequence that left speculation for batched steps ([`Speculator::follow`]): the draft
/// holds its state below `start`, and `plain_taps` the taps of the `tokens.len()` rows
/// from `start` on, which emitted `tokens`.
#[derive(Debug)]
struct Batched {
    start: usize,
    tokens: Vec<u32>,
}

/// A rebuild of the draft's state in chunks, from [`Speculator::start_rebuild`].
#[derive(Debug)]
pub struct Rebuild {
    /// The slot it prefills in.
    slot: usize,
    /// [`Model::slot_sequence`] of the slot after its reset.
    slot_sequence: u64,
    /// The draft sequence ([`Speculator::draft_sequence`]) it builds.
    sequence: u64,
    /// The key of the positions it prefilled.
    key: Vec<u32>,
}

impl Rebuild {
    /// The slot it prefills in.
    #[must_use]
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The key of the positions it prefilled, from position 0.
    #[must_use]
    pub fn key(&self) -> &[u32] {
        &self.key
    }
}

/// Which draft a [`Speculator`] runs.
#[derive(Clone, Copy, Debug)]
pub enum DraftSource<'a> {
    /// The DSpark draft bundled with the checkpoint (`mtp.safetensors`).
    Bundled,
    /// Inco AI's DFlash 2 drafter in this directory (see
    /// [`crate::weights::dflash2::Dflash2Weights`], `config.json` with architecture
    /// `DFlash2DraftModel`).
    Dflash(&'a std::path::Path),
}

/// Loads the draft `source` names for `model`, with room for `capacity` positions and the
/// approximations in `options`, and makes the model record the draft's taps.
///
/// The draft also reserves space for its lookahead block.
///
/// # Errors
///
/// Returns an error if the checkpoint or options are incompatible with the model, the
/// capacity cannot accommodate the lookahead block, or loading the weights or setting
/// the tap layout fails.
pub fn load_draft(
    model: &mut Model,
    checkpoint: &Checkpoint,
    source: DraftSource<'_>,
    capacity: usize,
    options: &DraftOptions,
) -> anyhow::Result<Draft> {
    let draft_capacity = capacity_with_lookahead(capacity)?;
    let stream = Arc::clone(model.stream());
    let draft = match source {
        DraftSource::Bundled => {
            let weights = DraftWeights::load(checkpoint, model.config(), &stream)?;
            Draft::with_options(
                &stream,
                model.config(),
                weights,
                model.draft_shared(),
                draft_capacity,
                options,
            )?
        }
        DraftSource::Dflash(dir) => Draft::load_dflash2(
            &stream,
            dir,
            model.config(),
            model.draft_shared(),
            draft_capacity,
            options,
        )?,
    };
    model.set_tap_layout(draft.tap_layout())?;
    Ok(draft)
}

fn capacity_with_lookahead(capacity: usize) -> anyhow::Result<usize> {
    capacity
        .checked_add(STEPS + 1)
        .context("draft capacity plus its lookahead block exceeds usize")
}

impl Speculator {
    /// Sets DFlash 2's draft temperature calibration multiplier `alpha = T_draft / T_target`
    /// (`> 0.0`, default `0.85`).
    pub fn set_draft_temp_scale(&mut self, scale: f32) -> anyhow::Result<()> {
        self.draft.set_temp_scale(scale)
    }

    /// Loads the draft from `checkpoint` for `model`, with room for `capacity` positions,
    /// verifying `k` drafts per round (1 to 7), with the approximations of
    /// [`DraftOptions::fast`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::with_options`], including an invalid `k`.
    pub fn new(
        model: &Model,
        checkpoint: &Checkpoint,
        capacity: usize,
        k: usize,
    ) -> anyhow::Result<Self> {
        Self::with_options(
            model,
            checkpoint,
            capacity,
            Width::Fixed(k),
            &DraftOptions::fast(),
        )
    }

    /// [`Self::new`] with a [`Width`] and the draft's approximations in `options`.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid width or capacity, incompatible checkpoint or model
    /// tap layout, or CUDA initialization failure.
    pub fn with_options(
        model: &Model,
        checkpoint: &Checkpoint,
        capacity: usize,
        width: Width,
        options: &DraftOptions,
    ) -> anyhow::Result<Self> {
        width.check()?;
        let draft_capacity = capacity_with_lookahead(capacity)?;
        let stream = model.stream();
        let weights = DraftWeights::load(checkpoint, model.config(), stream)?;
        let draft = Draft::with_options(
            stream,
            model.config(),
            weights,
            model.draft_shared(),
            draft_capacity,
            options,
        )?;
        Self::with_draft(model, draft, width)
    }

    /// A speculator around `draft` (see [`load_draft`]), whose taps `model` must record.
    ///
    /// # Errors
    ///
    /// Returns an error if the width is invalid, the tap layouts differ, or CUDA
    /// initialization fails.
    pub fn with_draft(model: &Model, draft: Draft, width: Width) -> anyhow::Result<Self> {
        width.check()?;
        ensure!(
            *model.tap_layout() == draft.tap_layout(),
            "the model records taps {:?}, the draft reads {:?}",
            model.tap_layout(),
            draft.tap_layout()
        );
        let stream = model.stream();
        let row_len = draft.tap_layout().len() * HIDDEN;
        let copy_stream = stream.context().new_stream()?;
        let round_events = [
            [
                timing_event(stream)?,
                timing_event(stream)?,
                timing_event(stream)?,
            ],
            [
                timing_event(stream)?,
                timing_event(stream)?,
                timing_event(stream)?,
            ],
        ];
        let probe_events = [timing_event(stream)?, timing_event(stream)?];
        Ok(Self {
            draft,
            linear: Linear::load(stream.context())?,
            spec: Spec::load(stream.context())?,
            width,
            copy_stream,
            round_events,
            round_event_pending: [false; 2],
            round_event_slot: 0,
            probe_events,
            probe_event_pending: false,
            sync_verified: sync_event(stream)?,
            sync_drafted: sync_event(stream)?,
            results_copied: sync_event(stream)?,
            conf_copied: sync_event(stream)?,
            conf_in_flight: false,
            tree_dist_copied: sync_event(stream)?,
            tree_dist_in_flight: false,
            pinned_tree_path: PinnedBuf::zeros(stream, VERIFY_ROWS)?,
            pinned_tree_cand: PinnedBuf::zeros(stream, STEPS * crate::ops::sample::BETA_CAND_K)?,
            pinned_tree_q: PinnedBuf::zeros(stream, STEPS * crate::ops::sample::BETA_CAND_K)?,
            pinned_tree_ids: PinnedBuf::zeros(stream, STEPS)?,
            pinned_verify_result: PinnedBuf::zeros(stream, RESULT_LEN)?,
            pinned_conf: PinnedBuf::zeros(stream, STEPS)?,
            pinned_random: PinnedBuf::zeros(stream, STEPS)?,
            random_h2d_done: sync_event(stream)?,
            random: stream.alloc_zeros(STEPS)?,
            tail: Vec::new(),
            keep_tail: true,
            tail_rows: 0,
            plain_taps: stream.alloc_zeros(MAX_PLAIN_RUN * row_len)?,
            calibration: Calibration::default(),
            row_len,
            prompt_len: 0,
            stats: SpecStats::default(),
            batched: None,
            prefix: None,
            draft_sequence: 0,
            round_hook: None,
            coupled: true,
            prefill_chunk: crate::model::DEFAULT_PREFILL_CHUNK,
            batch_spec: None,
            batch_calibration: Calibration::default(),
            tree_config: SpecTreeConfig::default(),
        })
    }

    /// Controls whether [`Self::prefill`] retains the prompt's last [`TAIL`] tap rows in
    /// host memory for [`Self::restart`]. Disabling drops any retained host buffer and avoids
    /// the D2H copy during prefill.
    pub fn set_keep_tail(&mut self, keep: bool) {
        self.keep_tail = keep;
        if !keep {
            self.tail.clear();
            self.tail.shrink_to_fit();
            self.tail_rows = 0;
        }
    }

    /// Enables or configures 2-branch speculative tree verification (disabled by default so
    /// linear speculation stays bit-for-bit untouched).
    pub fn set_spec_tree(&mut self, config: SpecTreeConfig) -> anyhow::Result<()> {
        if config.enabled {
            config.check()?;
        }
        self.draft.set_tree_top2(config.enabled);
        self.tree_config = config;
        Ok(())
    }

    /// Current 2-branch speculative tree configuration.
    #[must_use]
    pub fn spec_tree(&self) -> &SpecTreeConfig {
        &self.tree_config
    }

    /// The rows of the prefill chunks the caller runs, and that [`Self::rebuild`] runs:
    /// 1 to [`crate::model::MAX_PREFILL_CHUNK`], [`crate::model::DEFAULT_PREFILL_CHUNK`]
    /// until set. Prefix cache entries are found by the chunk they were saved with.
    pub fn set_prefill_chunk(&mut self, rows: usize) -> anyhow::Result<()> {
        ensure!(
            (1..=crate::model::MAX_PREFILL_CHUNK).contains(&rows),
            "a prefill chunk of {rows} rows, expected 1 to {}",
            crate::model::MAX_PREFILL_CHUNK
        );
        self.prefill_chunk = rows;
        Ok(())
    }

    /// The rows of [`Self::set_prefill_chunk`].
    #[must_use]
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// Calls `hook` after each verify round with the round's drafts and logits, or stops
    /// with `None`. Each round then synchronizes twice more and copies the logits to the
    /// host, so this is for measurements only.
    pub fn set_round_hook(&mut self, hook: Option<RoundHook>) {
        self.round_hook = hook;
    }

    /// Whether a sampling request's drafts take the coupled pick (the default) or the
    /// draft's argmax, from the next generation on. For measurements: the output is the
    /// same either way, only acceptance changes.
    pub fn set_coupled_drafts(&mut self, coupled: bool) {
        self.coupled = coupled;
    }

    /// Gives the draft the model's sampling, which the verify uses, or greedy when the
    /// verify does not sample or coupled drafts are off.
    fn sync_draft_sampling(&mut self, model: &Model) -> anyhow::Result<()> {
        let sampling = if self.coupled && model.sampling_enabled() {
            model.sampling()
        } else {
            Sampling::GREEDY
        };
        self.draft.set_sampling(model.stream(), sampling)
    }

    /// Makes the draft keep its logits from the next round on, which
    /// [`RoundRecord::draft_logits`] then holds. Only the bundled draft without an
    /// approximate head records them ([`Draft::record_logits`]).
    pub fn record_draft_logits(&mut self, model: &Model) -> anyhow::Result<()> {
        self.draft.record_logits(model.stream())
    }

    /// The verify-width policy applied to subsequent rounds.
    #[must_use]
    pub fn width(&self) -> &Width {
        &self.width
    }

    /// Verifies rounds of `width` from now on.
    pub fn set_width(&mut self, width: Width) -> anyhow::Result<()> {
        width.check()?;
        self.width = width;
        Ok(())
    }

    /// Counts and timings collected since generation last started.
    #[must_use]
    pub fn stats(&self) -> &SpecStats {
        &self.stats
    }

    /// Prefills `prompt` from position 0 in chunks of `chunk` rows, commits every row's
    /// taps to the draft and returns the greedy next token, the first anchor.
    ///
    /// # Errors
    ///
    /// Returns an error if the model is already past position 0, the prompt or chunk
    /// is invalid, the prompt exceeds capacity, or prefill fails.
    pub fn prefill(
        &mut self,
        model: &mut Model,
        prompt: &[u32],
        chunk: usize,
    ) -> anyhow::Result<u32> {
        ensure!(
            model.position() == 0,
            "the speculator prefills from position 0"
        );
        self.prefill_whole(model, Prompt::text(prompt), chunk, &mut |_| {})
    }

    /// [`Self::prefill`] of a [`Prompt`].
    fn prefill_whole(
        &mut self,
        model: &mut Model,
        prompt: Prompt<'_>,
        chunk: usize,
        progress: &mut impl FnMut(usize),
    ) -> anyhow::Result<u32> {
        prompt.check()?;
        self.fence_host()?;
        // The draft's global caches now take another sequence.
        self.draft_sequence += 1;
        let tokens = prompt.tokens;
        self.start_prompt(model, tokens)?;
        let first = self.prefill_rows(model, tokens, prompt.images, chunk, progress)?;
        self.end_prompt(model, tokens.len(), first)
    }

    /// Readies the draft for a new prompt: forgets its committed positions and the
    /// sequence it followed, and notes the prompt's last tokens for a shortlist head.
    fn start_prompt(&mut self, model: &Model, prompt: &[u32]) -> anyhow::Result<()> {
        self.invalidate_batch_draft();
        self.draft.reset();
        self.batched = None;
        self.tail_rows = 0;
        self.prompt_len = 0;
        // A shortlist head takes the tokens of the prompt's last positions, latest first,
        // and keeps half of its context budget free for the tokens the rounds emit.
        let noted = self.draft.context_capacity() / 2;
        if noted == 0 {
            return Ok(());
        }
        let latest: Vec<i32> = prompt
            .iter()
            .rev()
            .take(noted)
            .map(|&t| i32::try_from(t))
            .collect::<Result<_, _>>()?;
        self.draft
            .note_tokens(model.stream(), model.draft_shared(), &latest)
    }

    /// Prefills `tokens` from the model's position in chunks of `chunk` rows, commits every
    /// row's taps to the draft and keeps the taps needed to recreate its local rings.
    /// Returns the greedy next token.
    fn prefill_rows(
        &mut self,
        model: &mut Model,
        tokens: &[u32],
        images: Option<ImageSource<'_>>,
        chunk: usize,
        progress: &mut impl FnMut(usize),
    ) -> anyhow::Result<u32> {
        let stream = Arc::clone(model.stream());
        let Self {
            draft,
            linear,
            tail,
            keep_tail,
            tail_rows,
            row_len,
            ..
        } = self;
        let row = *row_len;
        let mut commit = |start: usize, taps: CudaView<'_, bf16>| {
            let rows = taps.len() / row;
            draft.commit(&stream, linear, &taps, start)?;
            if *keep_tail {
                // Keep the last TAIL rows in host memory for `restart`: shift old tail in
                // place, then copy this chunk's newest rows from device.
                let new = rows.min(TAIL);
                let old = (*tail_rows).min(TAIL - new);
                if tail.len() < TAIL * row {
                    tail.resize(TAIL * row, bf16::ZERO);
                }
                if old > 0 {
                    tail.copy_within((*tail_rows - old) * row..*tail_rows * row, 0);
                }
                stream.memcpy_dtoh(
                    &taps.slice((rows - new) * row..),
                    &mut tail[old * row..(old + new) * row],
                )?;
                *tail_rows = old + new;
            }
            progress(rows);
            Ok(())
        };
        match images {
            Some(images) => model.prefill_with_images(
                tokens,
                chunk,
                PrefillLogits::Last,
                Some(&mut commit),
                images,
            ),
            None => model.prefill_with_taps(tokens, chunk, PrefillLogits::Last, &mut commit),
        }
    }

    /// Ends a prompt of `len` tokens whose prefill returned `first`: makes it the anchor.
    fn end_prompt(&mut self, model: &mut Model, len: usize, first: u32) -> anyhow::Result<u32> {
        model.set_verify_anchor(first)?;
        self.prompt_len = len;
        Ok(first)
    }

    /// Returns the draft to the end of the prompt of the last [`Self::prefill`], with
    /// `first` as the anchor again, after the model's state was restored to that point
    /// ([`Model::restore_state`]). Rounds after the prompt overwrite the ring slots of
    /// the prompt's last positions in the draft's ring layers, but nothing of its global
    /// layers below the prompt's end. Committing the prompt's last rows again
    /// restores the draft. A shortlist head keeps the tokens noted since the prefill.
    pub fn restart(&mut self, model: &mut Model, first: u32) -> anyhow::Result<()> {
        ensure!(self.prompt_len > 0, "nothing was prefilled");
        ensure!(
            self.tail_rows == TAIL.min(self.prompt_len),
            "the draft kept {} of the prompt's last rows, too few to restart after a \
             cached prefill",
            self.tail_rows
        );
        ensure!(
            model.position() == self.prompt_len,
            "the model is at {}, the prompt ends at {}",
            model.position(),
            self.prompt_len
        );
        let stream = Arc::clone(model.stream());
        let row = self.row_len;
        let gpu_tail = stream.clone_htod(&self.tail[..self.tail_rows * row])?;
        self.draft.commit(
            &stream,
            &self.linear,
            &gpu_tail.slice(..),
            self.prompt_len - self.tail_rows,
        )?;
        model.set_verify_anchor(first)
    }

    /// Follows the sequence in slot 0 into batched steps ([`Model::step_batch`]) from its
    /// position, through which the draft holds its state after a round or a run of plain
    /// steps. [`Self::keep_batched`] then keeps the taps of its rows, and
    /// [`Self::resume`] returns it to speculation.
    pub fn follow(&mut self, model: &Model) {
        self.batched = Some(Batched {
            start: model.position(),
            tokens: Vec::new(),
        });
    }

    /// [`Draft::skip_to_for_benchmark`]: the draft takes every position below `position`
    /// as committed, for benchmarks at long contexts.
    pub fn skip_to_for_benchmark(&mut self, position: usize) -> anyhow::Result<()> {
        self.draft.skip_to_for_benchmark(position)
    }

    /// Stops following a sequence, whose draft state is then lost.
    pub fn forget(&mut self) {
        self.batched = None;
    }

    /// Whether the draft follows a sequence ([`Self::follow`]).
    #[must_use]
    pub fn following(&self) -> bool {
        self.batched.is_some()
    }

    /// After a batched step in which the followed sequence was row `row` and emitted
    /// `token`: keeps the row's taps, which batched steps must record
    /// ([`Model::set_batch_taps`]). Commits them to the draft after at most 32 rows.
    /// Each row of a batched step equals a one-row verify, so the draft gets the taps that
    /// speculation would have committed.
    pub fn keep_batched(&mut self, model: &Model, row: usize, token: u32) -> anyhow::Result<()> {
        let row_len = self.row_len;
        let b = self
            .batched
            .as_mut()
            .context("the draft follows no sequence")?;
        let taps = model.batch_taps(row)?;
        ensure!(
            taps.len() == row_len,
            "the batched step's taps differ from the draft's"
        );
        let at = b.tokens.len() * row_len;
        model
            .stream()
            .memcpy_dtod(&taps, &mut self.plain_taps.slice_mut(at..at + row_len))?;
        b.tokens.push(token);
        if b.tokens.len() == MAX_PLAIN_RUN {
            let start = b.start;
            b.start += MAX_PLAIN_RUN;
            let tokens = std::mem::take(&mut b.tokens);
            self.commit_plain(&Arc::clone(model.stream()), model, start, &tokens)?;
        }
        Ok(())
    }

    /// Returns the followed sequence to speculation: commits the taps of its batched rows
    /// and makes `anchor`, its next token, the verify's anchor. The sequence must be in
    /// slot 0 ([`Model::move_slot`]) at the position after its last kept row.
    /// [`Self::generate_with`] then continues it.
    pub fn resume(&mut self, model: &mut Model, anchor: u32) -> anyhow::Result<()> {
        let b = self
            .batched
            .take()
            .context("the draft follows no sequence")?;
        ensure!(
            model.position() == b.start + b.tokens.len(),
            "the model is at {}, the draft's rows end at {}",
            model.position(),
            b.start + b.tokens.len()
        );
        self.commit_plain(&Arc::clone(model.stream()), model, b.start, &b.tokens)?;
        model.set_verify_anchor(anchor)
    }

    /// Builds the draft's state for a sequence that ran without it in slot `from`, whose
    /// positions 0 .. `tokens.len()` took `tokens`, in one go: [`Self::start_rebuild`] in
    /// slot `slot`, whose sequence is lost, [`Self::rebuild_step`] until the draft holds
    /// every position, then [`Self::follow_rebuilt`]. The draft then follows the sequence
    /// from the end of `tokens`, for [`Self::resume`].
    pub fn rebuild(
        &mut self,
        model: &mut Model,
        slot: usize,
        from: usize,
        mut tokens: Prompt<'_>,
    ) -> anyhow::Result<()> {
        ensure!(
            slot != from,
            "the draft is rebuilt in another slot than the sequence's"
        );
        tokens.check()?;
        let mut rebuild = self.start_rebuild(model, slot)?;
        loop {
            let step = Prompt {
                tokens: tokens.tokens,
                key: tokens.key,
                images: Prompt::images(&mut tokens.images),
            };
            if self.rebuild_step(model, &mut rebuild, step)? {
                break;
            }
        }
        self.follow_rebuilt(model, rebuild, tokens.tokens)
    }

    /// Starts building the draft's state for a sequence that ran without it, in chunks
    /// that other work may come between ([`Self::rebuild_step`]): resets slot `slot`, whose
    /// sequence is lost, for the rebuild's prefill, and readies the draft for another
    /// sequence. Entries whose draft state lies in the draft's global caches lose it.
    pub fn start_rebuild(&mut self, model: &mut Model, slot: usize) -> anyhow::Result<Rebuild> {
        ensure!(!self.following(), "the draft follows a sequence");
        self.fence_host()?;
        model.reset_slot(slot)?;
        // The draft's global caches now take another sequence.
        self.draft_sequence += 1;
        self.invalidate_batch_draft();
        self.draft.reset();
        self.tail_rows = 0;
        self.prompt_len = 0;
        Ok(Rebuild {
            slot,
            slot_sequence: model.slot_sequence(slot)?,
            sequence: self.draft_sequence,
            key: Vec::new(),
        })
    }

    /// Whether `rebuild` can go on: nothing else used its slot or the draft since its last
    /// step.
    #[must_use]
    pub fn rebuild_live(&self, model: &Model, rebuild: &Rebuild) -> bool {
        let done = rebuild.key.len();
        rebuild.sequence == self.draft_sequence
            && !self.following()
            && self.draft.committed() == done
            && model.slot_sequence(rebuild.slot).ok() == Some(rebuild.slot_sequence)
            && model.slot_position(rebuild.slot).ok() == Some(done)
    }

    /// The position the next [`Self::rebuild_step`] of `rebuild` for a sequence whose
    /// positions took `key` prefills up to: a chunk more, or the boundary of a prefix cache
    /// entry that `key` starts with, or the end of `key`.
    #[must_use]
    pub fn rebuild_end(&self, model: &Model, rebuild: &Rebuild, key: &[u32]) -> usize {
        let done = rebuild.key.len();
        let mut end = (done + self.prefill_chunk).min(key.len());
        if let Some(boundary) = self.entry_after(model, key, done, self.prefill_chunk) {
            end = end.min(boundary);
        }
        end
    }

    /// Pages of the KV pool that the next [`Self::rebuild_step`] of `rebuild` maps for
    /// `key`, in its slot and the draft.
    #[must_use]
    pub fn rebuild_pages(&self, model: &Model, rebuild: &Rebuild, key: &[u32]) -> usize {
        let end = self.rebuild_end(model, rebuild, key);
        model.slot_pages_to(rebuild.slot, end).unwrap_or(0) + self.draft.pages_to(end + STEPS + 1)
    }

    /// Prefills the next rows of `rebuild` for the sequence whose positions so far took
    /// `tokens`, whose key must start with the rows it prefilled, up to
    /// [`Self::rebuild_end`], in its slot, and commits their taps. At the boundary of a
    /// live prefix cache entry that holds the rebuilt positions and lacks the draft's
    /// state, copies the draft's rings into it, so that a later prompt that starts with
    /// it can speculate from the cache. Prefill rows follow the chunks of a prefill from
    /// position 0 up to the entry, which so gets the rings that prefilling its prompt with
    /// the draft gives. Prefill sums in other orders than the verify pass, so past the
    /// prompt the draft gets slightly different taps than speculation would have
    /// committed; that changes its drafts, never the target's tokens. Returns whether the
    /// draft holds every position of `tokens`.
    pub fn rebuild_step(
        &mut self,
        model: &mut Model,
        rebuild: &mut Rebuild,
        mut tokens: Prompt<'_>,
    ) -> anyhow::Result<bool> {
        tokens.check()?;
        ensure!(
            self.rebuild_live(model, rebuild),
            "something else used the rebuild's slot or the draft"
        );
        let done = rebuild.key.len();
        ensure!(
            tokens.key.starts_with(&rebuild.key),
            "the sequence differs from the rebuilt one"
        );
        let end = self.rebuild_end(model, rebuild, tokens.key);
        if end > done {
            let chunk = self.prefill_chunk;
            let images = Prompt::images(&mut tokens.images);
            model.with_slot(rebuild.slot, |m| {
                self.prefill_rows(m, &tokens.tokens[done..end], images, chunk, &mut |_| {})
            })?;
            rebuild.key.extend_from_slice(&tokens.key[done..end]);
        }
        for i in self.entries_without_draft(model, &rebuild.key) {
            self.save_entry_rings(model, i)?;
        }
        Ok(end == tokens.key.len())
    }

    /// Makes the draft follow the sequence that `rebuild` holds every position of, whose
    /// positions took `tokens`, from its end, for [`Self::resume`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the rebuild by value ends it"
    )]
    pub fn follow_rebuilt(
        &mut self,
        model: &Model,
        rebuild: Rebuild,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        let len = rebuild.key.len();
        ensure!(tokens.len() == len, "the rebuild holds {len} positions");
        ensure!(
            rebuild.sequence == self.draft_sequence && self.draft.committed() == len,
            "something else used the draft"
        );
        let noted = self.draft.context_capacity() / 2;
        if noted > 0 {
            let latest: Vec<i32> = tokens
                .iter()
                .rev()
                .take(noted)
                .map(|&t| i32::try_from(t))
                .collect::<Result<_, _>>()?;
            self.draft
                .note_tokens(model.stream(), model.draft_shared(), &latest)?;
        }
        self.prompt_len = len;
        self.batched = Some(Batched {
            start: len,
            tokens: Vec::new(),
        });
        Ok(())
    }

    /// Generates at least `n` tokens after [`Self::prefill`], `first` (its result)
    /// excluded, and returns them; the last round may emit a few more. `drafts` chooses
    /// the drafts.
    ///
    /// Each round launches the verify, then the draft's next round from the verify's
    /// results on the device, and synchronizes once, to read the verdict and the new
    /// drafts' confidences, from which [`Width`] picks the next round's width. A policy
    /// with a plain step time ([`WidthPolicy::with_plain`]) runs plain steps instead when
    /// no width is expected to be faster, then a draft round that decides again.
    ///
    /// # Errors
    ///
    /// Returns an error if prefill did not prepare the draft and anchor, the sequence
    /// exceeds the cache capacity, or a draft or target operation fails.
    pub fn generate(
        &mut self,
        model: &mut Model,
        n: usize,
        drafts: Drafts,
    ) -> anyhow::Result<Vec<u32>> {
        self.generate_with(model, n, drafts, |_| ControlFlow::Continue(()))
    }

    /// [`Self::generate`], calling `on_round` with each round's tokens, or each plain
    /// step's token, as soon as it is known. Generation stops early when `on_round`
    /// breaks.
    pub fn generate_with(
        &mut self,
        model: &mut Model,
        n: usize,
        drafts: Drafts,
        on_round: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> anyhow::Result<Vec<u32>> {
        self.generate_with_room(model, n, drafts, |_, _, _| true, on_round)
    }

    /// [`Self::generate_with`], calling `room` with the model, the speculator and the
    /// position below which the model writes before the draft's first round and before
    /// each verify round or run of plain steps, so that it can free pages of the KV pool
    /// for them. Generation stops before the work when `room` returns false.
    pub fn generate_with_room(
        &mut self,
        model: &mut Model,
        n: usize,
        drafts: Drafts,
        mut room: impl FnMut(&mut Model, &mut Self, usize) -> bool,
        mut on_round: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> anyhow::Result<Vec<u32>> {
        let stream = Arc::clone(model.stream());
        let mut rng = match drafts {
            Drafts::Random(seed) => seed,
            Drafts::Dspark => 0,
        };
        let proposals = self.width.drafts();
        self.stats = SpecStats {
            accepted_at: vec![0; STEPS],
            ..SpecStats::default()
        };
        if !room(model, self, model.position() + 1) {
            return Ok(Vec::new());
        }
        self.sync_conf_in_flight()?;
        self.sync_tree_dist_in_flight()?;
        self.round_event_pending = [false; 2];
        self.round_event_slot = 0;
        self.probe_event_pending = false;
        let started = Instant::now();
        let mut out = Vec::with_capacity(n + STEPS + 1);
        let mut run = FIRST_PLAIN_RUN;
        self.calibration = Calibration::default();
        let sampling_active = model.sampling_enabled() && !model.sampling().is_greedy();
        let mut next = Next::Verify(proposals + 1);
        self.sync_draft_sampling(model)?;
        if drafts == Drafts::Dspark {
            next =
                self.start_initial_draft(model, &stream, proposals, &mut run, sampling_active)?;
        }
        // The anchor on the host, once a round or step has emitted it.
        let mut anchor = None;
        while out.len() < n {
            let writes = match next {
                Next::Verify(width) => width,
                Next::Plain(steps) => steps.min(n - out.len()),
            };
            if !room(model, self, model.position() + writes) {
                break;
            }
            let width = match next {
                Next::Verify(width) => width,
                Next::Plain(steps) => {
                    self.sync_tree_dist_in_flight()?;
                    let start = model.position();
                    let token = match anchor {
                        Some(t) => t,
                        None => u32::try_from(stream.clone_dtoh(model.verify_anchor()?)?[0])?,
                    };
                    let first_step = out.len();
                    let steps = steps.min(n - first_step);
                    let (token, stop) =
                        self.plain_steps(model, token, steps, drafts, &mut out, &mut on_round)?;
                    anchor = Some(token);
                    let done = stop || out.len() >= n;
                    if drafts == Drafts::Dspark {
                        self.probe(model, start, &out[first_step..], !done)?;
                    }
                    if done {
                        break;
                    }
                    next = match drafts {
                        Drafts::Dspark => {
                            self.stats.probes += 1;
                            self.next_round(&stream, self.stats.rounds, &mut run, sampling_active)?
                        }
                        Drafts::Random(_) => Next::Verify(self.next_width_blind(self.stats.rounds)),
                    };
                    continue;
                }
            };
            let emitted = self.verify_round(model, width, drafts, &mut rng)?;
            anchor = emitted.last().copied();
            let stop = on_round(&emitted).is_break();
            out.extend(emitted);
            if stop {
                break;
            }
            next = match drafts {
                Drafts::Dspark => {
                    self.next_round(&stream, self.stats.rounds, &mut run, sampling_active)?
                }
                Drafts::Random(_) => self.next_blind(self.stats.rounds),
            };
        }
        self.sync_conf_in_flight()?;
        self.sync_tree_dist_in_flight()?;
        stream.synchronize()?;
        self.stats.wall = started.elapsed();
        self.stats.emitted = out.len();
        self.flush_round_event(0)?;
        self.flush_round_event(1)?;
        self.flush_probe_event()?;
        Ok(out)
    }

    /// Runs the initial zero-commit draft round after prefill and chooses the first step.
    fn start_initial_draft(
        &mut self,
        model: &Model,
        stream: &Arc<CudaStream>,
        proposals: usize,
        run: &mut usize,
        sampling_active: bool,
    ) -> anyhow::Result<Next> {
        // Prefill committed the prompt, so the first round commits no rows.
        self.draft.set_round_inputs(
            stream,
            &self.plain_taps.slice(..0),
            model.position(),
            model.verify_anchor()?,
        )?;
        self.draft
            .replay_round(stream, &self.linear, model.draft_shared(), proposals)?;
        self.next_round(stream, 0, run, sampling_active)
    }

    fn sync_conf_in_flight(&mut self) -> anyhow::Result<bool> {
        if !self.conf_in_flight {
            return Ok(false);
        }
        self.conf_copied.synchronize()?;
        self.conf_in_flight = false;
        Ok(true)
    }

    fn sync_tree_dist_in_flight(&mut self) -> anyhow::Result<bool> {
        if !self.tree_dist_in_flight {
            return Ok(false);
        }
        self.tree_dist_copied.synchronize()?;
        self.tree_dist_in_flight = false;
        Ok(true)
    }

    fn flush_round_event(&mut self, slot: usize) -> anyhow::Result<()> {
        if self.round_event_pending[slot] {
            let [before, verified, drafted] = &self.round_events[slot];
            self.stats.verify += ms(before.elapsed_ms(verified)?);
            self.stats.draft += ms(verified.elapsed_ms(drafted)?);
            self.round_event_pending[slot] = false;
        }
        Ok(())
    }

    fn flush_probe_event(&mut self) -> anyhow::Result<()> {
        if self.probe_event_pending {
            let [before, after] = &self.probe_events;
            self.stats.draft += ms(before.elapsed_ms(after)?);
            self.probe_event_pending = false;
        }
        Ok(())
    }

    /// Flushes and records the start timing event for the active ping-pong round slot.
    fn begin_round_timing(&mut self, stream: &CudaStream) -> anyhow::Result<usize> {
        let slot = self.round_event_slot;
        self.flush_round_event(slot)?;
        self.round_events[slot][0].record(stream)?;
        Ok(slot)
    }

    /// Records the verify-complete timing event, pipelines the next draft round on the
    /// compute stream when enabled, pulls verify results (and tree path for tree rounds) on
    /// `copy_stream`, queues async confidence and tree-distribution D2H transfers, and waits
    /// only for the verify results to arrive on the host.
    fn finish_verify_draft_and_copy(
        &mut self,
        model: &Model,
        slot: usize,
        start: usize,
        proposals: usize,
        kind: SingleVerifyKind,
    ) -> anyhow::Result<()> {
        let stream = model.stream();
        let (run_draft, is_tree) = match kind {
            SingleVerifyKind::Linear { run_draft } => (run_draft, false),
            SingleVerifyKind::Tree => (true, true),
        };
        self.round_events[slot][1].record(stream)?;
        // Enqueue the draft graph on the compute stream immediately after recording `verified`
        // so it launches with zero host-side delay, then pull the verify result on `copy_stream`
        // in parallel.
        if run_draft {
            let taps = if is_tree {
                model.verify_tree_taps()?
            } else {
                model.verify_taps()?
            };
            self.draft.set_round_inputs_kept(
                stream,
                &taps,
                start,
                &model.verify_kept()?,
                model.verify_anchor()?,
            )?;
            self.draft
                .replay_round(stream, &self.linear, model.draft_shared(), proposals)?;
        }
        self.round_events[slot][2].record(stream)?;
        self.round_event_pending[slot] = true;
        self.round_event_slot ^= 1;
        self.copy_stream.wait(&self.round_events[slot][1])?;
        self.pinned_verify_result
            .copy_from_device(&self.copy_stream, &model.verify_result_device()?)?;
        if is_tree {
            self.pinned_tree_path
                .copy_from_device(&self.copy_stream, &model.verify_tree_path_device()?)?;
        }
        self.results_copied.record(&self.copy_stream)?;
        let mut waited_draft = false;
        if run_draft && matches!(self.width, Width::Adaptive(_)) {
            let conf_stream = if is_tree {
                self.copy_stream.wait(&self.round_events[slot][2])?;
                waited_draft = true;
                &self.copy_stream
            } else {
                stream
            };
            self.pinned_conf
                .copy_from_device(conf_stream, &self.draft.confidences().slice(..proposals))?;
            self.conf_copied.record(conf_stream)?;
            self.conf_in_flight = true;
        }
        if run_draft
            && self.tree_config.enabled
            && let Some((cand, q_probs)) = self.draft.dflash2_distributions()
        {
            if !waited_draft {
                self.copy_stream.wait(&self.round_events[slot][2])?;
            }
            let dist_n = proposals * crate::ops::sample::BETA_CAND_K;
            self.pinned_tree_cand
                .copy_from_device(&self.copy_stream, &cand.slice(..dist_n))?;
            self.pinned_tree_q
                .copy_from_device(&self.copy_stream, &q_probs.slice(..dist_n))?;
            self.pinned_tree_ids.copy_from_device(
                &self.copy_stream,
                &self.draft.draft_ids().slice(..proposals),
            )?;
            self.tree_dist_copied.record(&self.copy_stream)?;
            self.tree_dist_in_flight = true;
        }
        // Wait only for verify results (not draft!), overlapping verdict processing,
        // `note_tokens`, and the caller's `on_round` callback with the GPU draft graph.
        self.results_copied.synchronize()?;
        Ok(())
    }

    /// Updates single-stream verify round statistics, calibration, and shortlist context
    /// tokens after a linear or tree verify round finishes.
    fn record_verify_round(
        &mut self,
        model: &Model,
        emitted: &[u32],
        verified_rows: usize,
        accepted: usize,
        calibration: (usize, usize),
        note_draft: bool,
    ) -> anyhow::Result<()> {
        self.stats.rounds += 1;
        self.stats.widths[verified_rows - 1] += 1;
        for kept in &mut self.stats.accepted_at[..accepted] {
            *kept += 1;
        }
        self.calibration.record(calibration.0, calibration.1);
        if note_draft {
            let ids: Vec<i32> = emitted
                .iter()
                .map(|&t| i32::try_from(t))
                .collect::<Result<_, _>>()?;
            self.draft
                .note_tokens(model.stream(), model.draft_shared(), &ids)?;
        }
        Ok(())
    }

    /// Runs a verify round of `width` rows: the verify, then the draft's next round when
    /// `drafts` is the draft's, overlapping verify D2H and host verdict/callback work with
    /// the GPU draft graph via `copy_stream`. Reuses pre-allocated ping-pong timing events.
    fn verify_round(
        &mut self,
        model: &mut Model,
        width: usize,
        drafts: Drafts,
        rng: &mut u64,
    ) -> anyhow::Result<Vec<u32>> {
        if self.tree_config.enabled
            && drafts == Drafts::Dspark
            && width >= 3
            && let Some(emitted) = self.try_verify_tree_round(model, width)?
        {
            return Ok(emitted);
        }
        self.sync_tree_dist_in_flight()?;
        let stream = Arc::clone(model.stream());
        let vocab = model.config().unpadded_vocab_size as u64;
        let proposals = self.width.drafts();
        let slot = self.begin_round_timing(&stream)?;
        let start = model.position();
        let tokens = match drafts {
            Drafts::Dspark => self.draft.draft_ids().slice(..width - 1),
            Drafts::Random(_) => {
                if width > 1 {
                    self.random_h2d_done.synchronize()?;
                    {
                        let dst = self.pinned_random.as_mut_slice();
                        for slot_id in &mut dst[..width - 1] {
                            *slot_id = i32::try_from(splitmix64(rng) % vocab)?;
                        }
                    }
                    self.pinned_random.copy_to_device(
                        &stream,
                        width - 1,
                        &mut self.random.slice_mut(..width - 1),
                    )?;
                    self.random_h2d_done.record(&stream)?;
                }
                self.random.slice(..width - 1)
            }
        };
        // The drafts and their logits before the draft's next round replaces them.
        let observed = if self.round_hook.is_some() {
            let ids = if width > 1 {
                stream.clone_dtoh(&tokens)?
            } else {
                Vec::new()
            };
            let logits = match self.draft.markov_logits() {
                Some(l) if width > 1 => {
                    let vocab = model.config().unpadded_vocab_size;
                    stream
                        .clone_dtoh(&l.slice(..(width - 1) * vocab))?
                        .into_iter()
                        .map(f32::from)
                        .collect()
                }
                _ => Vec::new(),
            };
            Some((ids, logits))
        } else {
            None
        };
        if model.spec_beta().is_some() {
            ensure!(
                self.draft.is_dflash2(),
                "--spec-beta requires a DFlash 2 drafter"
            );
            if drafts == Drafts::Dspark
                && let Some((cand, q_probs)) = self.draft.dflash2_distributions()
            {
                model.set_verify_draft_dist(&cand, &q_probs)?;
            }
        }
        let pending = model.start_verify(VerifyTokens::Drafts(tokens), Accept::Greedy)?;
        let run_draft = drafts == Drafts::Dspark;
        self.finish_verify_draft_and_copy(
            model,
            slot,
            start,
            proposals,
            SingleVerifyKind::Linear { run_draft },
        )?;
        let verdict = model.complete_verify(pending, self.pinned_verify_result.as_slice())?;
        let a = verdict.accepted;
        if let (Some((ids, draft_logits)), Some(hook)) = (observed, self.round_hook.as_mut()) {
            let drafts: Vec<u32> = ids
                .iter()
                .map(|&t| u32::try_from(t))
                .collect::<Result<_, _>>()?;
            hook(&RoundRecord {
                start,
                drafts: &drafts,
                draft_logits: &draft_logits,
                target_logits: &model.verify_logits()?,
                drawn: &verdict.argmax,
                accepted: a,
            })?;
        }
        let emitted = verdict.emitted();
        self.record_verify_round(model, &emitted, width, a, (width, a), run_draft)?;
        Ok(emitted)
    }

    /// Attempts a 2-branch speculative tree verify round within `width` (`3..=VERIFY_ROWS`)
    /// total verify rows. Returns `Ok(None)` to fall back to the linear verify path if the
    /// gating threshold is not crossed (confidence threshold for greedy/coupled-race, or
    /// entropy threshold `H(q) > min_branch_entropy` for `--spec-beta` sampling) or if no
    /// distinct secondary token is available.
    #[expect(
        clippy::too_many_lines,
        reason = "handles both greedy/coupled-race and entropy-gated WOR beta-residual trees"
    )]
    fn try_verify_tree_round(
        &mut self,
        model: &mut Model,
        width: usize,
    ) -> anyhow::Result<Option<Vec<u32>>> {
        let stream = Arc::clone(model.stream());
        let proposals = self.width.drafts();
        let max_k2 = self.tree_config.secondary_len.min(width - 2);
        if max_k2 == 0 || proposals < width - 1 {
            return Ok(None);
        }
        self.sync_conf_in_flight()?;
        let had_tree_dist = self.sync_tree_dist_in_flight()?;

        let start = model.position();
        let beta_sampling = model.spec_beta().is_some() && !model.sampling().is_greedy();
        let (k1, k2, branch_parent, primary_i32, alt_tokens) = if beta_sampling {
            ensure!(
                self.draft.is_dflash2(),
                "--spec-beta requires a DFlash 2 drafter"
            );
            let k_cand = crate::ops::sample::BETA_CAND_K;
            let dist_n = proposals * k_cand;
            let (cand_host, q_host, ids_host) = if had_tree_dist {
                (
                    self.pinned_tree_cand.as_slice()[..dist_n].to_vec(),
                    self.pinned_tree_q.as_slice()[..dist_n].to_vec(),
                    self.pinned_tree_ids.as_slice()[..proposals].to_vec(),
                )
            } else {
                let (cand_d, q_d) = self
                    .draft
                    .dflash2_distributions()
                    .context("DFlash 2 distributions missing")?;
                let c = stream.clone_dtoh(&cand_d.slice(..dist_n))?;
                let q = stream.clone_dtoh(&q_d.slice(..dist_n))?;
                let ids = stream.clone_dtoh(&self.draft.draft_ids().slice(..proposals))?;
                (c, q, ids)
            };

            let k1_max = width - 2;
            let mut entropies = [0.0f32; STEPS];
            let mut top1_q = [0.0f32; STEPS];
            for j in 0..proposals {
                let row = &q_host[j * k_cand..(j + 1) * k_cand];
                entropies[j] = entropy_nats(row);
                top1_q[j] = row.iter().copied().fold(0.0f32, f32::max);
            }

            let (k1, k2, b) = match self.tree_config.branch_strategy {
                BranchStrategy::Fixed(_) => {
                    let k2 = max_k2;
                    let k1 = width - 1 - k2;
                    let Some(b) = choose_branch_parent_by_entropy(
                        &self.tree_config,
                        k1,
                        &entropies[..k1],
                        None,
                    ) else {
                        return Ok(None);
                    };
                    if b + k2 > proposals {
                        return Ok(None);
                    }
                    (k1, k2, b)
                }
                BranchStrategy::LowestConfidence { .. } => {
                    let Some(b) = choose_branch_parent_by_entropy(
                        &self.tree_config,
                        k1_max,
                        &entropies[..k1_max],
                        Some(&top1_q[..k1_max]),
                    ) else {
                        return Ok(None);
                    };
                    // Match offline study (553fd32): choose 5+2 over 6+1 only when the
                    // next step is confident enough to sustain a 2-node secondary branch.
                    let next_top1 = top1_q.get(b + 1).copied().unwrap_or(0.0);
                    let k2 = if max_k2 >= 2
                        && b < width - 1 - max_k2
                        && b + max_k2 <= proposals
                        && next_top1 > 0.65
                    {
                        max_k2
                    } else {
                        1
                    };
                    let k1 = width - 1 - k2;
                    (k1, k2, b)
                }
            };

            let pos = u32::try_from(start + b + 1).context("position does not fit kernels")?;
            let u_sec = secondary_draw_uniform(model.sampling().seed, pos);
            let cand_b = &cand_host[b * k_cand..(b + 1) * k_cand];
            let q_b = &q_host[b * k_cand..(b + 1) * k_cand];
            let Some(x2) = sample_without_replacement(cand_b, q_b, ids_host[b], u_sec) else {
                return Ok(None);
            };
            let (alt_tokens, branch_q) = self
                .draft
                .rollout_secondary_branch_from(&stream, b, x2, k2, proposals)?;

            // Assemble per-tree-node 16-sparse draft distributions `[m, 16]`.
            let m = 1 + k1 + k2;
            let mut tree_cand = vec![-1i32; m * k_cand];
            let mut tree_q = vec![0.0f32; m * k_cand];
            for r in 0..k1 {
                tree_cand[r * k_cand..(r + 1) * k_cand]
                    .copy_from_slice(&cand_host[r * k_cand..(r + 1) * k_cand]);
                tree_q[r * k_cand..(r + 1) * k_cand]
                    .copy_from_slice(&q_host[r * k_cand..(r + 1) * k_cand]);
            }
            for t in 0..k2.saturating_sub(1) {
                let node = 1 + k1 + t;
                let step = b + 1 + t;
                tree_cand[node * k_cand..(node + 1) * k_cand]
                    .copy_from_slice(&cand_host[step * k_cand..(step + 1) * k_cand]);
                tree_q[node * k_cand..(node + 1) * k_cand]
                    .copy_from_slice(&branch_q[(t + 1) * k_cand..(t + 2) * k_cand]);
            }
            model.set_verify_tree_draft_dist(&tree_cand, &tree_q)?;
            (k1, k2, b, ids_host[..k1].to_vec(), alt_tokens)
        } else {
            let k2 = max_k2;
            let k1 = width - 1 - k2;
            if k1 == 0 {
                return Ok(None);
            }
            let confidences = stream.clone_dtoh(&self.draft.confidences().slice(..k1))?;
            let Some(branch_parent) =
                choose_branch_parent(&self.tree_config, k1, &confidences, None)
            else {
                return Ok(None);
            };
            let primary_i32 = stream.clone_dtoh(&self.draft.draft_ids().slice(..k1))?;
            let Some(alt_tokens) = self.draft.rollout_secondary_branch(
                &stream,
                branch_parent,
                primary_i32[branch_parent],
                k2,
                proposals,
            )?
            else {
                return Ok(None);
            };
            (k1, k2, branch_parent, primary_i32, alt_tokens)
        };

        let tree = SpecTree::two_branch(k1, branch_parent, k2)?;
        let mut tree_drafts = Vec::with_capacity(k1 + k2);
        for &tok in &primary_i32 {
            tree_drafts.push(u32::try_from(tok).context("negative primary draft token")?);
        }
        tree_drafts.extend_from_slice(&alt_tokens);

        let slot = self.begin_round_timing(&stream)?;
        let pending = model.start_verify_tree(
            VerifyTreeTokens::WithDeviceAnchor(&tree_drafts),
            &tree,
            AcceptTree::Auto,
        )?;
        self.finish_verify_draft_and_copy(model, slot, start, proposals, SingleVerifyKind::Tree)?;
        let verdict = model.complete_verify_tree(
            pending,
            self.pinned_verify_result.as_slice(),
            self.pinned_tree_path.as_slice(),
        )?;
        let a = verdict.accepted;
        if let Some(hook) = self.round_hook.as_mut() {
            hook(&RoundRecord {
                start,
                drafts: &tree_drafts,
                draft_logits: &[],
                target_logits: &model.verify_logits()?,
                drawn: &verdict.argmax,
                accepted: a,
            })?;
        }
        let emitted = verdict.emitted();
        self.stats.tree_rounds += 1;
        if verdict.took_secondary {
            self.stats.secondary_accepted += 1;
        }
        let primary_kept = if verdict.took_secondary {
            branch_parent
        } else {
            a
        };
        self.record_verify_round(
            model,
            &emitted,
            tree.num_nodes,
            a,
            (k1 + 1, primary_kept),
            true,
        )?;
        Ok(Some(emitted))
    }

    /// Runs `steps` plain steps from `token`, the anchor, appends their tokens to `out`
    /// and calls `on_round` with each, and makes the last token the verify's anchor.
    /// Keeps each step's taps for the draft. Returns the last token and whether
    /// `on_round` broke, which ends the run early.
    fn plain_steps(
        &mut self,
        model: &mut Model,
        mut token: u32,
        steps: usize,
        drafts: Drafts,
        out: &mut Vec<u32>,
        on_round: &mut impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> anyhow::Result<(u32, bool)> {
        let started = Instant::now();
        let row = self.row_len;
        let mut stop = false;
        for i in 0..steps {
            token = model.step_with_taps(token)?;
            if drafts == Drafts::Dspark {
                model.stream().memcpy_dtod(
                    &model.step_taps()?,
                    &mut self.plain_taps.slice_mut(i * row..(i + 1) * row),
                )?;
            }
            self.stats.stepped.push(out.len());
            out.push(token);
            if on_round(&[token]).is_break() {
                stop = true;
                break;
            }
        }
        self.stats.plain += started.elapsed();
        model.set_verify_anchor(token)?;
        Ok((token, stop))
    }

    /// After plain steps from `start` that emitted `tokens`: commits their taps to the
    /// draft and notes the tokens, then, if `draft`, runs the draft's round from the new
    /// anchor. Records timing in the reusable `probe_events`.
    fn probe(
        &mut self,
        model: &Model,
        start: usize,
        tokens: &[u32],
        draft: bool,
    ) -> anyhow::Result<()> {
        let stream = Arc::clone(model.stream());
        self.flush_probe_event()?;
        self.probe_events[0].record(&stream)?;
        self.commit_plain(&stream, model, start, tokens)?;
        if draft {
            self.draft.set_round_inputs(
                &stream,
                &self.plain_taps.slice(..0),
                model.position(),
                model.verify_anchor()?,
            )?;
            self.draft.replay_round(
                &stream,
                &self.linear,
                model.draft_shared(),
                self.width.drafts(),
            )?;
        }
        self.probe_events[1].record(&stream)?;
        self.probe_event_pending = true;
        Ok(())
    }

    /// Commits the taps of the plain steps from `start` to the draft, which emitted
    /// `tokens`, and notes the tokens.
    fn commit_plain(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Model,
        start: usize,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let row = self.row_len;
        self.draft.commit(
            stream,
            &self.linear,
            &self.plain_taps.slice(..tokens.len() * row),
            start,
        )?;
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t))
            .collect::<Result<_, _>>()?;
        self.draft.note_tokens(stream, model.draft_shared(), &ids)
    }

    /// What follows the draft's last round, the `round`th verify round: a verify of the
    /// width the confidences pick, or a run of plain steps. `run` is the length of the
    /// next run of plain steps: it doubles after each run whose draft round still
    /// prefers plain steps, up to [`MAX_PLAIN_RUN`], and starts again from
    /// [`FIRST_PLAIN_RUN`] once a verify is chosen.
    fn next_round(
        &mut self,
        stream: &Arc<CudaStream>,
        round: usize,
        run: &mut usize,
        sampling_active: bool,
    ) -> anyhow::Result<Next> {
        let count = match &self.width {
            Width::Adaptive(policy) => policy.widest() - 1,
            Width::Fixed(_) => return Ok(self.next_blind(round)),
        };
        if !self.sync_conf_in_flight()? {
            self.sync_drafted.record(stream)?;
            self.copy_stream.wait(&self.sync_drafted)?;
            self.pinned_conf
                .copy_from_device(&self.copy_stream, &self.draft.confidences().slice(..count))?;
            self.conf_copied.record(&self.copy_stream)?;
            self.conf_copied.synchronize()?;
        }
        let confidence = self.pinned_conf.as_slice()[..count].to_vec();
        let calibrated = self.calibration.apply(&confidence);
        let Width::Adaptive(policy) = &self.width else {
            unreachable!("checked above");
        };
        let decision = if sampling_active {
            policy.decide(&calibrated, &calibrated, *run)
        } else {
            policy.decide(&confidence, &calibrated, *run)
        };
        Ok(match decision {
            None => {
                let steps = *run;
                *run = (*run * 2).min(MAX_PLAIN_RUN);
                Next::Plain(steps)
            }
            Some(width) => {
                *run = FIRST_PLAIN_RUN;
                self.calibration.round = confidence;
                Next::Verify(width)
            }
        })
    }

    /// What follows verify round `round` without confidences: the fixed width, or a
    /// cycle through the adaptive widths and, if the policy has a plain step time, a run
    /// of plain steps.
    fn next_blind(&self, round: usize) -> Next {
        match &self.width {
            Width::Adaptive(policy) if policy.plain().is_some() => {
                let i = round % (policy.widths().len() + 1);
                policy
                    .widths()
                    .get(i)
                    .map_or(Next::Plain(FIRST_PLAIN_RUN), |&w| Next::Verify(w))
            }
            _ => Next::Verify(self.next_width_blind(round)),
        }
    }

    /// The width of round `round` without confidences: the fixed one, or a cycle through
    /// the adaptive widths.
    fn next_width_blind(&self, round: usize) -> usize {
        match &self.width {
            Width::Fixed(k) => k + 1,
            Width::Adaptive(policy) => policy.widths()[round % policy.widths().len()],
        }
    }
}

fn timing_event(stream: &CudaStream) -> anyhow::Result<CudaEvent> {
    stream
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .context("creating a timing event")
}

fn ms(milliseconds: f32) -> Duration {
    Duration::from_secs_f64(f64::from(milliseconds) / 1e3)
}
