//! Training-free [`LookupDrafter`] (wrapping [`PromptLookup`] + [`SuffixAutomatonDrafter`] +
//! [`TokenRecyclingTable`]) and generic [`HybridDrafter`] combinator for [`super::SpecSession`].

use anyhow::Result;
use siphon::SamplingParams;

use crate::prompt_lookup::{
    DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT, PROMPT_LOOKUP_BURST_MAX_DRAFT,
    PromptLookup, PromptLookupDraft, PromptLookupStats,
};
use crate::sam_lookup::TokenRecyclingTable;

use super::verify::{TreeBranch, VerifyPolicy};
use super::{
    AltBranchCommit, DraftLogits, DraftProposal, DraftSource, Drafter, SpecRoundOutcome,
    VerifyTarget,
};

/// Minimum exact-span (`>= 4`-gram) lookup length to bypass neural drafting directly (`0.01 ms`).
pub const HYBRID_EXACT_SPAN_DIRECT_MIN_LEN: usize = 5;

/// Returns `true` when an exact-span `PromptLookup` hit is long enough (`>= 5` tokens, or the
/// full remaining `tile8_cap` when `< 5`) to bypass neural drafting directly (`0` GPU draft steps).
#[must_use]
pub fn should_use_lookup_direct(draft: &PromptLookupDraft, tile8_cap: usize) -> bool {
    if draft.is_empty() || !draft.is_exact_span {
        return false;
    }
    draft.len() >= HYBRID_EXACT_SPAN_DIRECT_MIN_LEN.min(tile8_cap)
}

/// Burst-capable hybrid lookup + neural draft merger:
/// 1. Re-probes `lookup` with neural's `T1` hint: if a `T1`-disambiguated exact span (`>= 4`-gram)
///    is strictly longer than `neural_tokens`, takes that full lookup span (bursting up to
///    `burst_cap` on `>= 6`-gram matches).
/// 2. If `initial_lk` was a strong short match (`matched_ngram >= 3`) and `neural_tokens` agrees
///    on the full lookup prefix, keeps neural's continuation + logits.
/// 3. If `initial_lk` was a strong match that diverges from neural, takes `initial_lk` (and on
///    greedy reconvergence stitches neural's remaining tail).
/// 4. Otherwise uses the neural draft cleanly.
#[must_use]
pub fn resolve_hybrid_lookup_and_neural_with_burst(
    lookup: &PromptLookup,
    initial_lk: &PromptLookupDraft,
    neural_tokens: &[u32],
    neural_logits: Option<&[Vec<f32>]>,
    tile8_cap: usize,
    burst_cap: usize,
    is_greedy: bool,
) -> (Vec<u32>, Option<Vec<Vec<f32>>>, bool) {
    let take_neural = neural_tokens.len().min(tile8_cap);

    if let Some(&t1) = neural_tokens.first() {
        let hint_lk = lookup.draft_burst_with_meta(Some(t1), tile8_cap, burst_cap);
        if hint_lk.is_exact_span && hint_lk.len() > take_neural {
            return (hint_lk.tokens, None, true);
        }
    }

    let l = initial_lk.len();
    if l > 0 && initial_lk.matched_ngram >= 3 {
        if take_neural >= l && neural_tokens[..l] == initial_lk.tokens[..l] {
            let logits = neural_logits.map(|nl| nl[..take_neural].to_vec());
            return (neural_tokens[..take_neural].to_vec(), logits, true);
        }
        if l >= 4 || (initial_lk.is_exact_span && l >= 3) {
            let mut stitched = initial_lk.tokens.clone();
            if is_greedy && take_neural > l && neural_tokens.get(l - 1) == stitched.last() {
                stitched.extend_from_slice(&neural_tokens[l..take_neural]);
                stitched.truncate(tile8_cap);
            }
            return (stitched, None, true);
        }
    }

    let logits = neural_logits.map(|nl| nl[..take_neural].to_vec());
    (neural_tokens[..take_neural].to_vec(), logits, false)
}

/// Standalone or hybrid-helper training-free drafter wrapping [`PromptLookup`] (which integrates
/// [`crate::sam_lookup::SuffixAutomatonDrafter`]) and [`TokenRecyclingTable`].
pub struct LookupDrafter {
    lookup: PromptLookup,
    recycle: TokenRecyclingTable,
    tile8_cap: usize,
    burst_max_draft: usize,
}

impl LookupDrafter {
    /// Creates a new [`LookupDrafter`] with default `T_TILE=8` (`7`) and `K=16` burst caps.
    #[must_use]
    pub fn new(enabled: bool, enable_recycling: bool) -> Self {
        Self {
            lookup: PromptLookup::with_initial_cap(enabled, DEFAULT_TILE8_MAX_DRAFT),
            recycle: TokenRecyclingTable::from_env(enable_recycling),
            tile8_cap: DEFAULT_TILE8_MAX_DRAFT,
            burst_max_draft: PROMPT_LOOKUP_BURST_MAX_DRAFT,
        }
    }

    /// Creates an enabled standalone [`LookupDrafter`] ready for any [`VerifyTarget`]
    /// (including [`crate::decoder_engine::GenericDecoderEngine`]).
    #[must_use]
    pub fn standalone() -> Self {
        Self::new(true, false)
    }

    /// Configures the dynamic exact-span burst cap (clamped to `7..=24`, default `16`).
    pub fn set_burst_max_draft(&mut self, max_draft: usize) {
        self.burst_max_draft =
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT);
    }

    /// Returns the configured exact-span burst cap.
    #[must_use]
    pub const fn burst_max_draft(&self) -> usize {
        self.burst_max_draft
    }

    /// Enables or disables lookup indexing, rebuilding the underlying [`PromptLookup`].
    pub fn set_enabled(&mut self, enabled: bool) {
        self.lookup = PromptLookup::with_initial_cap(enabled, self.tile8_cap);
    }

    /// Returns whether lookup matching is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.lookup.is_enabled()
    }

    /// Enables token recycling if not already active.
    pub fn ensure_recycling_enabled(&mut self) {
        if !self.recycle.is_enabled() {
            self.recycle = TokenRecyclingTable::from_env(true);
        }
    }

    /// Shared access to the underlying [`PromptLookup`].
    #[must_use]
    pub const fn lookup(&self) -> &PromptLookup {
        &self.lookup
    }

    /// Mutable access to the underlying [`PromptLookup`].
    #[must_use]
    pub fn lookup_mut(&mut self) -> &mut PromptLookup {
        &mut self.lookup
    }

    /// Shared access to the underlying [`TokenRecyclingTable`].
    #[must_use]
    pub const fn recycle(&self) -> &TokenRecyclingTable {
        &self.recycle
    }

    /// Lookup telemetry stats.
    #[must_use]
    pub const fn stats(&self) -> PromptLookupStats {
        self.lookup.stats()
    }

    /// Resets both lookup tables (including SAM) and token recycling state.
    pub fn reset_state(&mut self) {
        self.lookup.reset();
        self.recycle.reset();
    }

    /// Observes a prompt plus initial generated token after prefill.
    pub fn observe_prefill(&mut self, prompt: &[u32], first_tok: u32) {
        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        if self.recycle.is_enabled() {
            for win in prompt.windows(2) {
                self.recycle.observe_transition(win[0], win[1]);
            }
            if let Some(&last_p) = prompt.last() {
                self.recycle.observe_transition(last_p, first_tok);
            }
        }
    }

    /// Observes one single committed token after a plain step.
    pub fn observe_single(&mut self, anchor_tok: u32, next_tok: u32, record_empty_round: bool) {
        if record_empty_round {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_one(next_tok);
        if self.recycle.is_enabled() {
            self.recycle.observe_transition(anchor_tok, next_tok);
        }
    }

    /// Observes emitted tokens after a verified speculative round.
    pub fn observe_verified_round(&mut self, anchor_tok: u32, outcome: &SpecRoundOutcome) {
        if outcome.source.is_lookup() {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);
        if self.recycle.is_enabled() {
            let mut prev = anchor_tok;
            for &tok in &outcome.emitted {
                self.recycle.observe_transition(prev, tok);
                prev = tok;
            }
        }
    }

    /// Probes for a burst-capable lookup draft bounded by `max_remaining`.
    #[must_use]
    pub fn probe_burst(&self, hint_tok: Option<u32>, max_remaining: usize) -> PromptLookupDraft {
        if !self.lookup.is_enabled() || max_remaining <= 1 {
            return PromptLookupDraft::empty();
        }
        let tile_cap = (max_remaining - 1).min(self.tile8_cap);
        let burst_cap = (max_remaining - 1).min(self.burst_max_draft);
        self.lookup
            .draft_burst_with_meta(hint_tok, tile_cap, burst_cap)
    }

    /// Zero-FLOP multi-slot [`TokenRecyclingTable`] fallback tree branch selector: picks the
    /// lowest-confidence slot (`top1_prob < 0.85`) where the recycling table offers a distinct
    /// continuation.
    #[must_use]
    pub fn propose_recycle_branch(
        &self,
        anchor_tok: u32,
        draft_tokens: &[u32],
        top1_probs: &[f32],
    ) -> Option<TreeBranch> {
        if !self.recycle.is_enabled() {
            return None;
        }
        let mut best_rec: Option<(usize, f32, u32)> = None;
        for s in 0..draft_tokens.len() {
            let prev = if s == 0 {
                anchor_tok
            } else {
                draft_tokens[s - 1]
            };
            let p1 = top1_probs.get(s).copied().unwrap_or(0.5);
            if p1 >= 0.85 {
                continue;
            }
            if let Some(alt_token) = self.recycle.propose_alt_token(prev, draft_tokens[s])
                && best_rec.is_none_or(|(_, bp, _)| p1 < bp)
            {
                best_rec = Some((s, p1, alt_token));
            }
        }
        best_rec.map(|(slot, _, alt_token)| TreeBranch { slot, alt_token })
    }
}

impl<T: VerifyTarget> Drafter<T> for LookupDrafter {
    fn is_active(&self) -> bool {
        self.lookup.is_enabled()
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_state();
        Ok(())
    }

    fn on_prefill(&mut self, _target: &mut T, prompt: &[u32], first_tok: u32) -> Result<()> {
        self.observe_prefill(prompt, first_tok);
        Ok(())
    }

    fn propose(
        &mut self,
        _target: &mut T,
        _anchor_tok: u32,
        _start_pos: usize,
        max_remaining: usize,
        _sampling: &SamplingParams,
        _verify_policy: VerifyPolicy,
        _rng: &mut u64,
    ) -> Result<DraftProposal> {
        let tile_cap = max_remaining.saturating_sub(1).min(self.tile8_cap);
        let lk = self.probe_burst(None, max_remaining);
        if lk.is_empty() {
            return Ok(DraftProposal::empty());
        }
        let is_burst = lk.len() > tile_cap;
        Ok(DraftProposal {
            tokens: lk.tokens,
            source: DraftSource::PromptLookup,
            logits: DraftLogits::None,
            tree_branch: None,
            top1_probs: Vec::new(),
            tile_cap,
            pipespec_pred_b: None,
            is_lookup_burst: is_burst,
        })
    }

    fn on_single_step_committed(
        &mut self,
        _target: &mut T,
        _start_pos: usize,
        anchor_tok: u32,
        next_tok: u32,
        from_empty_draft: bool,
    ) -> Result<()> {
        self.observe_single(anchor_tok, next_tok, from_empty_draft);
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        _target: &mut T,
        _start_pos: usize,
        anchor_tok: u32,
        _committed_primary: usize,
        _alt_commit: AltBranchCommit,
        outcome: &SpecRoundOutcome,
        _draft_ms: f64,
    ) -> Result<()> {
        self.observe_verified_round(anchor_tok, outcome);
        Ok(())
    }
}

/// Generic hybrid drafter composing any neural [`Drafter`] `N` with [`LookupDrafter`]:
/// bypasses neural drafting on long exact-span lookup hits (`>= 5` tokens), otherwise runs `N`
/// and merges via `T1`-disambiguated burst lookup + token-recycling tree branch fallback.
pub struct HybridDrafter<N> {
    pub neural: N,
    pub lookup: LookupDrafter,
    pub enable_recycle_tree: bool,
}

impl<N> HybridDrafter<N> {
    /// Wraps `neural` with an active [`LookupDrafter`].
    #[must_use]
    pub fn new(neural: N, enable_recycle_tree: bool) -> Self {
        Self {
            neural,
            lookup: LookupDrafter::new(true, enable_recycle_tree),
            enable_recycle_tree,
        }
    }
}

impl<T: VerifyTarget, N: Drafter<T>> Drafter<T> for HybridDrafter<N> {
    fn is_active(&self) -> bool {
        self.neural.is_active() || self.lookup.is_enabled()
    }

    fn reset(&mut self) -> Result<()> {
        self.neural.reset()?;
        self.lookup.reset_state();
        Ok(())
    }

    fn before_target_forward(&mut self, target: &mut T) -> Result<()> {
        self.neural.before_target_forward(target)
    }

    fn on_prefill(&mut self, target: &mut T, prompt: &[u32], first_tok: u32) -> Result<()> {
        self.neural.on_prefill(target, prompt, first_tok)?;
        self.lookup.observe_prefill(prompt, first_tok);
        Ok(())
    }

    fn propose(
        &mut self,
        target: &mut T,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        verify_policy: VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        let tile_cap = max_remaining.saturating_sub(1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = max_remaining
            .saturating_sub(1)
            .min(self.lookup.burst_max_draft());
        let initial_lk = self.lookup.probe_burst(None, max_remaining);
        if should_use_lookup_direct(&initial_lk, tile_cap) {
            let is_burst = initial_lk.len() > tile_cap;
            return Ok(DraftProposal {
                tokens: initial_lk.tokens,
                source: DraftSource::HybridLookup,
                logits: DraftLogits::None,
                tree_branch: None,
                top1_probs: Vec::new(),
                tile_cap,
                pipespec_pred_b: None,
                is_lookup_burst: is_burst,
            });
        }

        let mut neural_prop = self.neural.propose(
            target,
            anchor_tok,
            start_pos,
            max_remaining,
            sampling,
            verify_policy,
            rng,
        )?;
        let is_greedy = sampling.temperature <= 0.0;
        let neural_logits_slice = match &neural_prop.logits {
            DraftLogits::FullVocab(v) => Some(v.as_slice()),
            _ => None,
        };
        let (toks, merged_logits, used_lk) = resolve_hybrid_lookup_and_neural_with_burst(
            self.lookup.lookup(),
            &initial_lk,
            &neural_prop.tokens,
            neural_logits_slice,
            tile_cap,
            burst_cap,
            is_greedy,
        );
        if used_lk {
            let is_burst = toks.len() > tile_cap;
            return Ok(DraftProposal {
                tokens: toks,
                source: DraftSource::HybridLookup,
                logits: merged_logits.map_or(DraftLogits::None, DraftLogits::FullVocab),
                tree_branch: None,
                top1_probs: Vec::new(),
                tile_cap,
                pipespec_pred_b: None,
                is_lookup_burst: is_burst,
            });
        }

        if self.enable_recycle_tree
            && neural_prop.tree_branch.is_none()
            && !neural_prop.tokens.is_empty()
        {
            neural_prop.tree_branch = self.lookup.propose_recycle_branch(
                anchor_tok,
                &neural_prop.tokens,
                &neural_prop.top1_probs,
            );
        }
        Ok(neural_prop)
    }

    fn before_two_pass_alt_forward(
        &mut self,
        target: &mut T,
        start_pos: usize,
        committed_primary: usize,
    ) -> Result<()> {
        self.neural
            .before_two_pass_alt_forward(target, start_pos, committed_primary)
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut T,
        start_pos: usize,
        anchor_tok: u32,
        next_tok: u32,
        from_empty_draft: bool,
    ) -> Result<()> {
        self.neural.on_single_step_committed(
            target,
            start_pos,
            anchor_tok,
            next_tok,
            from_empty_draft,
        )?;
        self.lookup
            .observe_single(anchor_tok, next_tok, from_empty_draft);
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut T,
        start_pos: usize,
        anchor_tok: u32,
        committed_primary: usize,
        alt_commit: AltBranchCommit,
        outcome: &SpecRoundOutcome,
        draft_ms: f64,
    ) -> Result<()> {
        self.neural.on_verify_committed(
            target,
            start_pos,
            anchor_tok,
            committed_primary,
            alt_commit,
            outcome,
            draft_ms,
        )?;
        self.lookup.observe_verified_round(anchor_tok, outcome);
        Ok(())
    }

    fn observe_verify_timing(&mut self, verify_ms: f64, verify_len: usize) {
        self.neural.observe_verify_timing(verify_ms, verify_len);
    }
}
