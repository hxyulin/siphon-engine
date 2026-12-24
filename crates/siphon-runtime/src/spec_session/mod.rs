//! Unified, backend-agnostic speculative decoding session ([`SpecSession<T, D>`]).
//!
//! Consolidates the lossless greedy + coupled-stochastic + opt-in relaxed verification loop,
//! 2-branch confidence-pruned tree verification (both single-pass GPU and two-pass fallback),
//! Remote-PP asynchronous `PipeSpec` lookahead hooks, cumulative statistics, and training-free
//! lookup/hybrid drafting into one reusable state machine shared by:
//! - [`crate::decoder_engine::GenericDecoderEngine`] (`LookupDrafter`, `DFlash-2`),
//! - DeepSeek-V4.1 CPU ([`crate::dsv41::Dsv41SpecSession`]),
//! - DeepSeek-V4.1 CUDA ([`crate::dsv41::Dsv41CudaSpecSession`]),
//! - DeepSeek-V4.1 Metal ([`crate::dsv41::Dsv41MetalSpecSession`]).

pub mod lookup_drafter;
pub mod verify;

use std::time::Instant;

use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;

use crate::dflash2_generic::Dflash2Stats;

pub use lookup_drafter::{
    HYBRID_EXACT_SPAN_DIRECT_MIN_LEN, HybridDrafter, LookupDrafter,
    resolve_hybrid_lookup_and_neural_with_burst, should_use_lookup_direct,
};
pub use verify::{
    CascadeSpecController, ConfidenceVerifyConfig, ConfidenceVerifyScheduler, DraftTokenFeatures,
    MicroValidator, TREE_MAX_TOP1_PROB, TREE_MIN_TOP2_PROB, TreeBranch, VerifyCostModel,
    VerifyOutput, VerifyPolicy, select_tree_branch_adaptive, select_tree_branch_with_thresholds,
    verify_exact_greedy, verify_full_vocab_coupled, verify_proposal, verify_relaxed_acceptance,
};

// ---------------------------------------------------------------------------
// 1. Core Speculative Proposal & Outcome Types
// ---------------------------------------------------------------------------

/// Provenance of the draft tokens verified in one speculative round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftSource {
    /// No speculation (plain 1-token autoregressive decode).
    #[default]
    None,
    /// Standalone n-gram / Suffix Automaton prompt lookup.
    PromptLookup,
    /// Built-in DSpark drafter.
    DSpark,
    /// External DFly-2 parallel drafter.
    DFly2,
    /// External DFlash-2 parallel drafter.
    DFlash2,
    /// Hybrid neural + lookup round where lookup supplied or merged the verified span.
    HybridLookup,
    /// Custom drafter identifier.
    Custom(&'static str),
}

impl DraftSource {
    /// Returns `true` when this round was proposed or merged via `PromptLookup`.
    #[inline]
    #[must_use]
    pub const fn is_lookup(self) -> bool {
        matches!(self, Self::PromptLookup | Self::HybridLookup)
    }

    /// Returns `true` when this round used `DFlash-2`.
    #[inline]
    #[must_use]
    pub const fn is_dflash2(self) -> bool {
        matches!(self, Self::DFlash2)
    }
}

/// Optional draft probability/logit metadata carried by [`DraftProposal`] for lossless stochastic
/// rejection sampling.
#[derive(Debug, Clone, Default)]
pub enum DraftLogits {
    /// Deterministic draft (`q(d_i) = 1.0`, e.g. Prompt Lookup or greedy-only drafter).
    #[default]
    None,
    /// Full-vocabulary draft logits (`[K][vocab]`, e.g. DSpark / DFly-2).
    FullVocab(Vec<Vec<f32>>),
    /// Compact top-K candidate selector distribution (DFlash-2).
    DFlash2 {
        /// Per-slot realized top-K proposal distributions.
        proposal_q_rows: Vec<[f32; 16]>,
        /// Optional flattened per-slot top-K candidate token IDs (`[K * selector_top_k]`).
        cand_ids: Option<Vec<u32>>,
        /// Selector top-K width.
        selector_top_k: usize,
    },
}

/// Draft tokens and metadata produced by [`Drafter::propose`] for one round.
#[derive(Debug, Clone, Default)]
pub struct DraftProposal {
    /// Proposed draft tokens `d_0..d_{K-1}` following `anchor_tok`.
    pub tokens: Vec<u32>,
    /// Provenance of the proposed draft tokens.
    pub source: DraftSource,
    /// Optional draft distribution metadata for coupled stochastic verification.
    pub logits: DraftLogits,
    /// Optional confidence-pruned 2-branch alternate token.
    pub tree_branch: Option<TreeBranch>,
    /// Optional per-slot top-1 probabilities (`[K]`) for adaptive / recycling heuristics.
    pub top1_probs: Vec<f32>,
    /// Standard tile draft cap (used to detect `> tile_cap` exact-span lookup bursts).
    pub tile_cap: usize,
    /// Optional high-confidence lookahead bonus token for asynchronous Remote-PP `PipeSpec`.
    pub pipespec_pred_b: Option<u32>,
    /// Whether this proposal escalated to a `> tile_cap` exact-span lookup burst.
    pub is_lookup_burst: bool,
}

impl DraftProposal {
    /// Constructs an empty proposal (triggers plain 1-token target fallback).
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Returns `true` when zero draft tokens were proposed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Describes how (if at all) a 2-branch alternate tree hit was committed on the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AltBranchCommit {
    /// No alternate branch hit occurred.
    #[default]
    None,
    /// Alternate branch was verified in the same single GPU forward pass (`alt_token` at row
    /// `primary_k + 1`) and committed via [`VerifyTarget::commit_alt_branch_single_pass`].
    SinglePass {
        /// Number of primary draft tokens (`alt_token` sat at row `primary_k + 1`).
        primary_k: usize,
    },
    /// Alternate branch was verified via a second single-token forward pass after rolling back
    /// the primary chain.
    TwoPass,
}

/// Result of one completed decode/verify round inside [`SpecSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecRoundOutcome {
    /// Verified emitted tokens (`len >= 1`).
    pub emitted: Vec<u32>,
    /// Number of primary draft tokens proposed (`0` on plain decode).
    pub proposed_drafts: usize,
    /// Number of draft tokens accepted (including `+1` on a 2-branch tree hit).
    pub accepted_drafts: usize,
    /// Number of tokens committed to target state (`emitted.len()`).
    pub committed_tokens: usize,
    /// Provenance of the draft tokens in this round.
    pub source: DraftSource,
    /// Whether a 2-branch alternate tree candidate was evaluated.
    pub tree_branched: bool,
    /// Whether the 2-branch alternate candidate matched the target and emitted an extra token.
    pub tree_hit: bool,
    /// Whether this round used a `> tile_cap` exact-span lookup burst.
    pub is_lookup_burst: bool,
}

/// Cumulative speculative decoding statistics across a generation session.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpecSessionStats {
    pub rounds: usize,
    pub total_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub lookup_rounds: usize,
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    /// Number of PromptLookup rounds that escalated to a `> 7`-token dynamic exact-span burst.
    pub lookup_bursts: usize,
    /// Number of rounds where 2-branch tree verification attached an alternate branch.
    pub tree_branches: usize,
    /// Number of rounds where the alternate branch (`top2`) matched the target and saved a round.
    pub tree_hits: usize,
    pub dflash2_stats: Dflash2Stats,
    /// Cumulative wall time spent proposing draft tokens across decode rounds (ms).
    pub draft_ms: f64,
    /// Cumulative wall time spent in target forward/verify across decode rounds (ms).
    pub verify_ms: f64,
    /// Cumulative wall time spent in Remote-PP Stage-0 RPC calls across decode rounds (ms).
    pub stage0_net_ms: f64,
    /// Cumulative wall time spent in local Stage-1 execution during Remote-PP decode rounds (ms).
    pub stage1_ms: f64,
    /// Number of asynchronous `PipeSpec` Stage-0 speculative prefetches submitted.
    pub pipespec_submitted: u64,
    /// Number of Remote-PP verify rounds served immediately from a matching `PipeSpec` prefetch.
    pub pipespec_hits: u64,
    /// Total low-confidence tail draft tokens trimmed before target verify by the confidence
    /// scheduler.
    pub tokens_trimmed_by_confidence: usize,
    /// Number of speculative rounds where the confidence scheduler trimmed at least 1 tail token.
    pub rounds_trimmed: usize,
}

impl SpecSessionStats {
    /// Mean emitted tokens per decode round (`total_tokens / rounds`).
    #[must_use]
    pub fn avg_accept_len(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.total_tokens as f64) / (self.rounds as f64)
        }
    }

    /// Formats a concise per-phase decode timing breakdown:
    /// - Remote-PP (`stage0_net_ms > 0.0`): `draft=X.Xms stage0=Y.Yms stage1=Z.Zms`
    /// - Single-node: `draft=X.Xms verify=Y.Yms`
    #[must_use]
    pub fn format_timing(&self) -> String {
        if self.stage0_net_ms > 0.0 {
            format!(
                "draft={:.1}ms stage0={:.1}ms stage1={:.1}ms",
                self.draft_ms, self.stage0_net_ms, self.stage1_ms
            )
        } else {
            format!(
                "draft={:.1}ms verify={:.1}ms",
                self.draft_ms, self.verify_ms
            )
        }
    }
}

// ---------------------------------------------------------------------------
// 2. VerifyTarget & Drafter Traits
// ---------------------------------------------------------------------------

/// Target model execution & rollback contract consumed by [`SpecSession`].
pub trait VerifyTarget {
    /// Model vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Current committed sequence length / cursor position.
    fn current_pos(&self) -> usize;

    /// Resets target KV/SWA/Mamba/Engram state for a fresh sequence.
    fn reset_target(&mut self) -> Result<()>;

    /// Prefills `prompt`, returning the first sampled/greedy output token.
    fn prefill_target(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32>;

    /// Executes a plain 1-token target forward pass at `start_pos`.
    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        greedy: bool,
    ) -> Result<VerifyOutput>;

    /// Executes a multi-token target verify forward pass for `verify_tokens` at `start_pos`
    /// (recording rollback state so [`Self::rollback_to`] restores exact pre-rejected state).
    fn forward_verify(
        &mut self,
        verify_tokens: &[u32],
        start_pos: usize,
        want_logits: bool,
        single_pass_tree_slot: Option<usize>,
        pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput>;

    /// Whether [`Self::forward_verify`] supports single-pass 2-branch tree verification
    /// (`verify_tokens = [anchor, d_0..d_{K-1}, alt_token]`).
    fn supports_single_pass_tree(&self) -> bool {
        false
    }

    /// Rolls target KV / SWA / compressor / Engram / remote Stage-0 state back to `new_pos`.
    fn rollback_to(&mut self, new_pos: usize) -> Result<()>;

    /// Commits the single-pass alternate tree branch (only called when
    /// [`Self::supports_single_pass_tree`] returned `true` and the alternate branch hit).
    fn commit_alt_branch_single_pass(&mut self) -> Result<()> {
        bail!("commit_alt_branch_single_pass called on target without single-pass tree support")
    }

    /// Optional hook transferring target-side Remote-PP / `PipeSpec` timing & hit counters into
    /// [`SpecSessionStats`].
    fn drain_target_stats(&mut self, _stats: &mut SpecSessionStats) {}
}

/// Speculative drafter contract parameterized by its target `T` so coupled drafters (`DSpark`,
/// `DFly-2`, `DFlash-2`) can read target state/taps directly with zero locks or interior
/// mutability, while standalone drafters (`LookupDrafter`) remain generic over all `T: VerifyTarget`.
pub trait Drafter<T: VerifyTarget> {
    /// Returns `false` for plain non-speculative mode (skips `propose` entirely).
    fn is_active(&self) -> bool {
        true
    }

    /// Resets internal drafter state for a fresh sequence.
    fn reset(&mut self) -> Result<()>;

    /// Optional hook invoked right before every target forward pass (e.g. flushing deferred Metal
    /// DSpark commits).
    fn before_target_forward(&mut self, _target: &mut T) -> Result<()> {
        Ok(())
    }

    /// Seeds drafter state after `target.prefill_target` completes.
    fn on_prefill(&mut self, _target: &mut T, _prompt: &[u32], _first_tok: u32) -> Result<()> {
        Ok(())
    }

    /// Proposes draft tokens anchored at `anchor_tok` at logical position `start_pos`.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical drafter proposal signature"
    )]
    fn propose(
        &mut self,
        target: &mut T,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        verify_policy: VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal>;

    /// Optional hook predicting next-round Remote-PP `PipeSpec` tokens before `forward_verify`.
    fn predict_pipespec_next(
        &self,
        _target: &T,
        _history: &[u32],
        _verify_ids: &[u32],
        _max_remaining_next: usize,
        _proposal: &DraftProposal,
    ) -> Option<Vec<u32>> {
        None
    }

    /// Optional hook invoked after rolling back primary chain and BEFORE running the two-pass
    /// alternate branch single-token forward (e.g. committing primary DSpark taps before the
    /// scratch tap buffer is overwritten).
    fn before_two_pass_alt_forward(
        &mut self,
        _target: &mut T,
        _start_pos: usize,
        _committed_primary: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Invoked after a plain 1-token forward step commits (`from_empty_draft == true` when this
    /// step fell back because `propose` returned 0 draft tokens).
    fn on_single_step_committed(
        &mut self,
        _target: &mut T,
        _start_pos: usize,
        _anchor_tok: u32,
        _next_tok: u32,
        _from_empty_draft: bool,
    ) -> Result<()> {
        Ok(())
    }

    /// Invoked after a verified speculative round commits `committed_primary` tokens (plus any
    /// alternate branch commit).
    #[expect(clippy::too_many_arguments, reason = "post-verify drafter commit hook")]
    fn on_verify_committed(
        &mut self,
        _target: &mut T,
        _start_pos: usize,
        _anchor_tok: u32,
        _committed_primary: usize,
        _alt_commit: AltBranchCommit,
        _outcome: &SpecRoundOutcome,
        _draft_ms: f64,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional hook reporting target verify wall time (ms) and verified batch size to online
    /// controllers such as [`CascadeSpecController`].
    fn observe_verify_timing(&mut self, _verify_ms: f64, _verify_len: usize) {}
}

// ---------------------------------------------------------------------------
// 3. Unified SpecSession<T, D>
// ---------------------------------------------------------------------------

/// Single unified lossless speculative decoding session over any [`VerifyTarget`] `T` and
/// [`Drafter<T>`] `D`.
pub struct SpecSession<T: VerifyTarget, D: Drafter<T>> {
    pub target: T,
    pub drafter: D,
    history: Vec<u32>,
    sampling: SamplingParams,
    verify_policy: VerifyPolicy,
    confidence_scheduler: ConfidenceVerifyScheduler,
    rng: u64,
    anchor_tok: Option<u32>,
    stats: SpecSessionStats,
}

impl<T: VerifyTarget, D: Drafter<T>> SpecSession<T, D> {
    /// Creates a new speculative decoding session with default greedy sampling,
    /// [`VerifyPolicy::Exact`], and adaptive confidence-scheduled verification enabled.
    #[must_use]
    pub fn new(target: T, drafter: D) -> Self {
        Self {
            target,
            drafter,
            history: Vec::new(),
            sampling: SamplingParams::default(),
            verify_policy: VerifyPolicy::Exact,
            confidence_scheduler: ConfidenceVerifyScheduler::new(ConfidenceVerifyConfig::from_env()),
            rng: 0x1234_5678_9abc_def0,
            anchor_tok: None,
            stats: SpecSessionStats::default(),
        }
    }

    /// Configures online confidence-scheduled variable-length verification (`MicroValidator` +
    /// prefix-survival tail truncation before `target.forward_verify`).
    #[must_use]
    pub fn with_confidence_scheduler(mut self, config: ConfidenceVerifyConfig) -> Self {
        self.confidence_scheduler = ConfidenceVerifyScheduler::new(config);
        self
    }

    /// Updates the confidence-scheduled variable-length verification config in place.
    pub fn set_confidence_scheduler(&mut self, config: ConfidenceVerifyConfig) {
        self.confidence_scheduler.set_config(config);
    }

    /// Returns the active confidence-scheduled verification configuration.
    #[must_use]
    pub const fn confidence_scheduler_config(&self) -> &ConfidenceVerifyConfig {
        self.confidence_scheduler.config()
    }

    /// Returns the online [`MicroValidator`] state tracked by the confidence scheduler.
    #[must_use]
    pub const fn confidence_validator(&self) -> &MicroValidator {
        self.confidence_scheduler.validator()
    }

    /// Sets sampling parameters and PRNG seed.
    #[must_use]
    pub const fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    /// Updates sampling parameters and PRNG seed in place.
    pub const fn set_sampling(&mut self, sampling: SamplingParams, seed: u64) {
        self.sampling = sampling;
        self.rng = seed;
    }

    /// Configures the verification acceptance policy (`Exact` default or opt-in `Relaxed`).
    #[must_use]
    pub const fn with_verify_policy(mut self, policy: VerifyPolicy) -> Self {
        self.verify_policy = policy;
        self
    }

    pub const fn set_verify_policy(&mut self, policy: VerifyPolicy) {
        self.verify_policy = policy;
    }

    #[must_use]
    pub const fn verify_policy(&self) -> VerifyPolicy {
        self.verify_policy
    }

    #[must_use]
    pub const fn sampling(&self) -> SamplingParams {
        self.sampling
    }

    #[must_use]
    pub const fn stats(&self) -> SpecSessionStats {
        self.stats
    }

    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    #[must_use]
    pub const fn anchor_tok(&self) -> Option<u32> {
        self.anchor_tok
    }

    /// Resets target, drafter, sequence history, and cumulative statistics.
    pub fn reset(&mut self) -> Result<()> {
        self.target.reset_target()?;
        self.drafter.reset()?;
        self.history.clear();
        self.anchor_tok = None;
        self.stats = SpecSessionStats::default();
        self.confidence_scheduler.reset();
        Ok(())
    }

    /// Prefills `prompt`, seeds the drafter, and returns the first generated token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        self.reset()?;
        self.drafter.before_target_forward(&mut self.target)?;
        let first_tok = self
            .target
            .prefill_target(prompt, &self.sampling, &mut self.rng)?;
        self.drafter
            .on_prefill(&mut self.target, prompt, first_tok)?;
        self.history.extend_from_slice(prompt);
        self.history.push(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    fn run_single_fallback(
        &mut self,
        anchor_tok: u32,
        start_pos: usize,
        from_empty_draft: bool,
    ) -> Result<Vec<u32>> {
        let is_greedy = self.sampling.temperature <= 0.0;
        self.drafter.before_target_forward(&mut self.target)?;
        let t_v = Instant::now();
        let out = self
            .target
            .forward_single(anchor_tok, start_pos, is_greedy)?;
        let verify_dt_ms = t_v.elapsed().as_secs_f64() * 1e3;
        self.stats.verify_ms += verify_dt_ms;
        self.target.drain_target_stats(&mut self.stats);
        self.drafter.observe_verify_timing(verify_dt_ms, 1);

        let next_tok = out.sample_row(0, &self.sampling, &mut self.rng)?;
        self.drafter.on_single_step_committed(
            &mut self.target,
            start_pos,
            anchor_tok,
            next_tok,
            from_empty_draft,
        )?;
        self.history.push(next_tok);
        self.anchor_tok = Some(next_tok);
        self.stats.rounds += 1;
        self.stats.total_tokens += 1;
        Ok(vec![next_tok])
    }

    /// Runs one decode/verify round and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "single canonical lossless speculative verify loop unifying plain, neural, lookup, hybrid, and 2-branch tree rounds"
    )]
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        let anchor_tok = self
            .anchor_tok
            .ok_or_else(|| anyhow::anyhow!("step_round called before prefill"))?;
        if max_remaining == 0 {
            return Ok(Vec::new());
        }
        let start_pos = self.target.current_pos();
        let is_greedy = self.sampling.temperature <= 0.0;

        // 1. Plain 1-token decode when drafter is inactive or only 1 token remains.
        if !self.drafter.is_active() || max_remaining == 1 {
            return self.run_single_fallback(anchor_tok, start_pos, false);
        }

        // 2. Propose speculative draft tokens.
        let t_draft = Instant::now();
        let mut proposal = self.drafter.propose(
            &mut self.target,
            anchor_tok,
            start_pos,
            max_remaining,
            &self.sampling,
            self.verify_policy,
            &mut self.rng,
        )?;
        let draft_dt_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        self.stats.draft_ms += draft_dt_ms;

        if proposal.is_empty() {
            return self.run_single_fallback(anchor_tok, start_pos, true);
        }

        // 2b. Live confidence-scheduled variable-length truncation BEFORE calling target verify.
        let (trimmed_by_conf, conf_features) =
            self.confidence_scheduler.plan_and_trim(&mut proposal);
        if trimmed_by_conf > 0 {
            self.stats.tokens_trimmed_by_confidence += trimmed_by_conf;
            self.stats.rounds_trimmed += 1;
        }
        if proposal.is_empty() {
            return self.run_single_fallback(anchor_tok, start_pos, true);
        }

        // 3. Build verification token slice (`[anchor, d_0..d_{K-1}, alt?]`) and run target verify.
        let primary_k = proposal.tokens.len();
        let single_pass_tree = proposal
            .tree_branch
            .filter(|_| self.target.supports_single_pass_tree());
        let mut verify_ids =
            Vec::with_capacity(primary_k + 1 + usize::from(single_pass_tree.is_some()));
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&proposal.tokens);
        if let Some(br) = single_pass_tree {
            verify_ids.push(br.alt_token);
        }

        let pipespec_pred = self.drafter.predict_pipespec_next(
            &self.target,
            &self.history,
            &verify_ids,
            max_remaining.saturating_sub(verify_ids.len()),
            &proposal,
        );
        let pipespec_arg = pipespec_pred
            .as_deref()
            .map(|toks| (toks, start_pos + verify_ids.len()));

        let want_logits = match self.verify_policy {
            VerifyPolicy::Relaxed { .. } => true,
            VerifyPolicy::Exact => !is_greedy,
        };

        self.drafter.before_target_forward(&mut self.target)?;
        let t_verify = Instant::now();
        let verify_out = self.target.forward_verify(
            &verify_ids,
            start_pos,
            want_logits,
            single_pass_tree.map(|b| b.slot),
            pipespec_arg,
        )?;
        let verify_dt_ms = t_verify.elapsed().as_secs_f64() * 1e3;
        self.stats.verify_ms += verify_dt_ms;
        self.target.drain_target_stats(&mut self.stats);
        self.drafter
            .observe_verify_timing(verify_dt_ms, verify_ids.len());

        // 4. Lossless primary chain verification (Exact greedy / coupled-stochastic / opt-in Relaxed).
        let mut outcome = verify_proposal(
            &proposal,
            &verify_out,
            self.verify_policy,
            &self.sampling,
            &mut self.rng,
        )?;
        self.confidence_scheduler
            .observe_verified_round(&conf_features, outcome.accepted_drafts);
        let committed_primary = outcome.committed_tokens;

        // 5. Rollback & optional 2-branch alternate tree resolution.
        let mut alt_commit = AltBranchCommit::None;
        let mut tree_branched = false;
        let mut tree_hit = false;

        if let Some(branch) = proposal.tree_branch {
            tree_branched = true;
            self.stats.tree_branches += 1;
            let hit = outcome.accepted_drafts == branch.slot
                && outcome.emitted.get(branch.slot) == Some(&branch.alt_token)
                && outcome.emitted.len() < max_remaining;
            if hit {
                tree_hit = true;
                self.stats.tree_hits += 1;
                if single_pass_tree.is_some() {
                    self.target.commit_alt_branch_single_pass()?;
                    let bonus_alt =
                        verify_out.sample_row(primary_k + 1, &self.sampling, &mut self.rng)?;
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    alt_commit = AltBranchCommit::SinglePass { primary_k };
                } else {
                    self.target.rollback_to(start_pos + committed_primary)?;
                    self.target.drain_target_stats(&mut self.stats);
                    self.drafter.before_two_pass_alt_forward(
                        &mut self.target,
                        start_pos,
                        committed_primary,
                    )?;
                    self.drafter.before_target_forward(&mut self.target)?;
                    let t_alt = Instant::now();
                    let alt_out = self.target.forward_single(
                        branch.alt_token,
                        start_pos + committed_primary,
                        is_greedy,
                    )?;
                    let alt_dt_ms = t_alt.elapsed().as_secs_f64() * 1e3;
                    self.stats.verify_ms += alt_dt_ms;
                    self.target.drain_target_stats(&mut self.stats);
                    self.drafter.observe_verify_timing(alt_dt_ms, 1);

                    let bonus_alt = alt_out.sample_row(0, &self.sampling, &mut self.rng)?;
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    alt_commit = AltBranchCommit::TwoPass;
                }
            } else {
                self.target.rollback_to(start_pos + committed_primary)?;
                self.target.drain_target_stats(&mut self.stats);
            }
        } else {
            self.target.rollback_to(start_pos + committed_primary)?;
            self.target.drain_target_stats(&mut self.stats);
        }

        // 6. Commit accepted prefix to drafter & update unified session stats.
        let is_lookup_burst = proposal.is_lookup_burst
            || (proposal.source.is_lookup()
                && proposal.tile_cap > 0
                && outcome.proposed_drafts > proposal.tile_cap);
        let round_outcome = SpecRoundOutcome {
            emitted: outcome.emitted.clone(),
            proposed_drafts: outcome.proposed_drafts,
            accepted_drafts: outcome.accepted_drafts,
            committed_tokens: outcome.committed_tokens,
            source: proposal.source,
            tree_branched,
            tree_hit,
            is_lookup_burst,
        };

        self.drafter.on_verify_committed(
            &mut self.target,
            start_pos,
            anchor_tok,
            committed_primary,
            alt_commit,
            &round_outcome,
            draft_dt_ms,
        )?;

        if proposal.source.is_dflash2() {
            self.stats.dflash2_stats.record(&outcome);
        }
        if proposal.source.is_lookup() {
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
            if is_lookup_burst {
                self.stats.lookup_bursts += 1;
            }
        }

        self.history.extend_from_slice(&round_outcome.emitted);
        self.anchor_tok = round_outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += round_outcome.proposed_drafts;
        self.stats.accepted += round_outcome.accepted_drafts;
        self.stats.total_tokens += round_outcome.emitted.len();

        Ok(round_outcome.emitted)
    }

    /// Generates exactly `max_new_tokens` tokens following `prompt` (including the first token
    /// predicted after prefill).
    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let first = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(first);
        while out.len() < max_new_tokens {
            let rem = max_new_tokens - out.len();
            let chunk = self.step_round(rem)?;
            out.extend_from_slice(&chunk);
        }
        out.truncate(max_new_tokens);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic bigram/period target verifying exact lossless equivalence between
    /// plain decode, LookupDrafter, HybridDrafter, and 2-branch tree verification.
    struct MockTarget {
        vocab: usize,
        history: Vec<u32>,
    }

    impl MockTarget {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                history: Vec::new(),
            }
        }

        fn logits_for_prefix(&self, seq: &[u32]) -> Vec<f32> {
            let mut row = vec![-2.0f32; self.vocab];
            // Deterministic target: repeats a known pattern so PromptLookup hits cleanly!
            let next = if seq.len() >= 4 {
                let a = seq[seq.len() - 4];
                let b = seq[seq.len() - 1];
                (a.wrapping_mul(3).wrapping_add(b).wrapping_add(1)) % (self.vocab as u32)
            } else {
                (seq.last().copied().unwrap_or(0) + 1) % (self.vocab as u32)
            };
            row[next as usize] = 6.0;
            row[((next + 1) % (self.vocab as u32)) as usize] = 4.0;
            row
        }
    }

    impl VerifyTarget for MockTarget {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn current_pos(&self) -> usize {
            self.history.len()
        }

        fn reset_target(&mut self) -> Result<()> {
            self.history.clear();
            Ok(())
        }

        fn prefill_target(
            &mut self,
            prompt: &[u32],
            sampling: &SamplingParams,
            rng: &mut u64,
        ) -> Result<u32> {
            self.history.extend_from_slice(prompt);
            let logits = self.logits_for_prefix(&self.history);
            let out = VerifyOutput::from_logits(logits, self.vocab);
            out.sample_row(0, sampling, rng)
        }

        fn forward_single(
            &mut self,
            token: u32,
            start_pos: usize,
            _greedy: bool,
        ) -> Result<VerifyOutput> {
            ensure!(self.history.len() == start_pos);
            self.history.push(token);
            let logits = self.logits_for_prefix(&self.history);
            Ok(VerifyOutput::from_logits(logits, self.vocab))
        }

        fn forward_verify(
            &mut self,
            verify_tokens: &[u32],
            start_pos: usize,
            _want_logits: bool,
            _single_pass_tree_slot: Option<usize>,
            _pipespec_pred: Option<(&[u32], usize)>,
        ) -> Result<VerifyOutput> {
            ensure!(self.history.len() == start_pos);
            let mut all_logits = Vec::with_capacity(verify_tokens.len() * self.vocab);
            for &tok in verify_tokens {
                self.history.push(tok);
                all_logits.extend_from_slice(&self.logits_for_prefix(&self.history));
            }
            Ok(VerifyOutput::from_logits(all_logits, self.vocab))
        }

        fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
            ensure!(new_pos <= self.history.len());
            self.history.truncate(new_pos);
            Ok(())
        }
    }

    struct NoopDrafter;

    impl<T: VerifyTarget> Drafter<T> for NoopDrafter {
        fn is_active(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            _target: &mut T,
            _anchor_tok: u32,
            _start_pos: usize,
            _max_remaining: usize,
            _sampling: &SamplingParams,
            _verify_policy: VerifyPolicy,
            _rng: &mut u64,
        ) -> Result<DraftProposal> {
            Ok(DraftProposal::empty())
        }
    }

    struct TreeTestDrafter;

    impl Drafter<MockTarget> for TreeTestDrafter {
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            target: &mut MockTarget,
            anchor_tok: u32,
            _start_pos: usize,
            max_remaining: usize,
            _sampling: &SamplingParams,
            _verify_policy: VerifyPolicy,
            _rng: &mut u64,
        ) -> Result<DraftProposal> {
            if max_remaining <= 2 {
                return Ok(DraftProposal::empty());
            }
            // Deliberately propose wrong primary token at slot 0, and exact target token as `alt_token`!
            let mut probe = target.history.clone();
            probe.push(anchor_tok);
            let row = target.logits_for_prefix(&probe);
            let exact = crate::host_sampling::argmax_f32(&row);
            let wrong = (exact + 3) % (target.vocab as u32);
            Ok(DraftProposal {
                tokens: vec![wrong, (wrong + 1) % (target.vocab as u32)],
                source: DraftSource::DSpark,
                logits: DraftLogits::None,
                tree_branch: Some(TreeBranch {
                    slot: 0,
                    alt_token: exact,
                }),
                top1_probs: vec![0.45, 0.50],
                tile_cap: 7,
                pipespec_pred_b: None,
                is_lookup_burst: false,
            })
        }
    }

    #[test]
    fn spec_session_lookup_and_tree_match_plain_bit_exact() {
        let prompt = vec![1u32, 2, 3, 4, 8, 15, 25, 1, 2, 3, 4];

        let mut plain = SpecSession::new(MockTarget::new(32), NoopDrafter);
        let plain_out = plain.generate(&prompt, 24).unwrap();

        let mut lk_sess = SpecSession::new(MockTarget::new(32), LookupDrafter::standalone());
        let lk_out = lk_sess.generate(&prompt, 24).unwrap();
        assert_eq!(
            lk_out, plain_out,
            "LookupDrafter must be bit-exact vs plain"
        );

        let mut tree_sess = SpecSession::new(MockTarget::new(32), TreeTestDrafter);
        let tree_out = tree_sess.generate(&prompt, 24).unwrap();
        assert_eq!(
            tree_out, plain_out,
            "2-branch tree must be bit-exact vs plain"
        );
        assert!(
            tree_sess.stats().tree_hits > 0,
            "expected 2-branch tree hits > 0, got {:?}",
            tree_sess.stats()
        );

        let mut hybrid = SpecSession::new(
            MockTarget::new(32),
            HybridDrafter::new(TreeTestDrafter, true),
        );
        let hybrid_out = hybrid.generate(&prompt, 24).unwrap();
        assert_eq!(
            hybrid_out, plain_out,
            "HybridDrafter must be bit-exact vs plain"
        );
    }

    #[test]
    fn spec_session_coupled_stochastic_and_relaxed_run_cleanly() {
        let prompt = vec![1u32, 2, 3, 4, 5, 6];
        let sampling = SamplingParams {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        let mut sess = SpecSession::new(MockTarget::new(32), LookupDrafter::standalone())
            .with_sampling(sampling, 42);
        let out = sess.generate(&prompt, 16).unwrap();
        assert_eq!(out.len(), 16);

        let mut relaxed = SpecSession::new(MockTarget::new(32), LookupDrafter::standalone())
            .with_verify_policy(VerifyPolicy::RELAXED_DEFAULT);
        let r_out = relaxed.generate(&prompt, 16).unwrap();
        assert_eq!(r_out.len(), 16);
    }

    /// Mock target tracking the maximum verification width passed to `forward_verify`.
    struct WidthTrackingTarget {
        inner: MockTarget,
        max_verify_len: usize,
        verify_widths: Vec<usize>,
    }

    impl WidthTrackingTarget {
        fn new(vocab: usize) -> Self {
            Self {
                inner: MockTarget::new(vocab),
                max_verify_len: 0,
                verify_widths: Vec::new(),
            }
        }
    }

    impl VerifyTarget for WidthTrackingTarget {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn current_pos(&self) -> usize {
            self.inner.current_pos()
        }
        fn reset_target(&mut self) -> Result<()> {
            self.max_verify_len = 0;
            self.verify_widths.clear();
            self.inner.reset_target()
        }
        fn prefill_target(
            &mut self,
            prompt: &[u32],
            sampling: &SamplingParams,
            rng: &mut u64,
        ) -> Result<u32> {
            self.inner.prefill_target(prompt, sampling, rng)
        }
        fn forward_single(
            &mut self,
            token: u32,
            start_pos: usize,
            greedy: bool,
        ) -> Result<VerifyOutput> {
            self.inner.forward_single(token, start_pos, greedy)
        }
        fn forward_verify(
            &mut self,
            verify_tokens: &[u32],
            start_pos: usize,
            want_logits: bool,
            single_pass_tree_slot: Option<usize>,
            pipespec_pred: Option<(&[u32], usize)>,
        ) -> Result<VerifyOutput> {
            self.max_verify_len = self.max_verify_len.max(verify_tokens.len());
            self.verify_widths.push(verify_tokens.len());
            self.inner.forward_verify(
                verify_tokens,
                start_pos,
                want_logits,
                single_pass_tree_slot,
                pipespec_pred,
            )
        }
        fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
            self.inner.rollback_to(new_pos)
        }
    }

    /// Neural drafter proposing 6 tokens where slots 0..2 match target with high confidence
    /// (`[0.95, 0.90]`) and tail slots 2..6 have sharply decaying confidence (`[0.20, 0.12, 0.08, 0.05]`).
    struct DecayingConfidenceDrafter {
        emit_full_vocab_logits: bool,
    }

    impl Drafter<WidthTrackingTarget> for DecayingConfidenceDrafter {
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            target: &mut WidthTrackingTarget,
            anchor_tok: u32,
            _start_pos: usize,
            max_remaining: usize,
            _sampling: &SamplingParams,
            _verify_policy: VerifyPolicy,
            _rng: &mut u64,
        ) -> Result<DraftProposal> {
            let k = max_remaining.saturating_sub(1).min(6);
            if k == 0 {
                return Ok(DraftProposal::empty());
            }
            let probs_table = [0.95f32, 0.90, 0.20, 0.12, 0.08, 0.05];
            let mut probe = target.inner.history.clone();
            probe.push(anchor_tok);
            let mut tokens = Vec::with_capacity(k);
            let mut top1_probs = Vec::with_capacity(k);
            let mut full_logits = Vec::with_capacity(k);
            for (i, &p1) in probs_table.iter().enumerate().take(k) {
                let row = target.inner.logits_for_prefix(&probe);
                let exact = crate::host_sampling::argmax_f32(&row);
                // High-confidence prefix matches target; low-confidence tail diverges.
                let tok = if i < 2 {
                    exact
                } else {
                    (exact + 5) % (target.inner.vocab as u32)
                };
                tokens.push(tok);
                top1_probs.push(p1);
                if self.emit_full_vocab_logits {
                    full_logits.push(row);
                }
                probe.push(tok);
            }
            Ok(DraftProposal {
                tokens,
                source: DraftSource::DSpark,
                logits: if self.emit_full_vocab_logits {
                    DraftLogits::FullVocab(full_logits)
                } else {
                    DraftLogits::None
                },
                tree_branch: None,
                top1_probs,
                tile_cap: 6,
                pipespec_pred_b: None,
                is_lookup_burst: false,
            })
        }
    }

    #[test]
    fn confidence_scheduler_trims_low_confidence_tail_losslessly_greedy_and_stochastic() {
        let prompt = vec![1u32, 2, 3, 4, 8, 15, 25];

        // 1. Plain greedy reference.
        let mut plain = SpecSession::new(MockTarget::new(32), NoopDrafter);
        let plain_out = plain.generate(&prompt, 24).unwrap();

        // 2. Untrimmed greedy verify (confidence scheduler disabled): verifies full width = 7 (1 + 6).
        let mut untrimmed = SpecSession::new(
            WidthTrackingTarget::new(32),
            DecayingConfidenceDrafter {
                emit_full_vocab_logits: false,
            },
        )
        .with_confidence_scheduler(ConfidenceVerifyConfig::disabled());
        let untrimmed_out = untrimmed.generate(&prompt, 24).unwrap();
        assert_eq!(untrimmed_out, plain_out);
        assert_eq!(untrimmed.stats().tokens_trimmed_by_confidence, 0);
        assert_eq!(untrimmed.stats().rounds_trimmed, 0);
        assert_eq!(untrimmed.target.max_verify_len, 7);

        // 3. Confidence-scheduled greedy verify: trims tail slots whose survival drops below 0.25
        //    (S = [1.0, 0.95, 0.855, 0.171, ...], so slots >= 2 are trimmed -> verify width <= 3)
        //    while staying 100% bit-exact with plain greedy decode!
        let conf_cfg = ConfidenceVerifyConfig {
            enabled: true,
            min_survival_prob: 0.25,
            min_token_prob: 0.25,
            min_draft_tokens: 1,
            use_micro_validator: true,
            min_calibration_obs: 12,
            ..ConfidenceVerifyConfig::default()
        };
        let mut trimmed = SpecSession::new(
            WidthTrackingTarget::new(32),
            DecayingConfidenceDrafter {
                emit_full_vocab_logits: false,
            },
        )
        .with_confidence_scheduler(conf_cfg.clone());
        let trimmed_out = trimmed.generate(&prompt, 24).unwrap();
        assert_eq!(
            trimmed_out, plain_out,
            "confidence-scheduled greedy verify must be 100% bit-exact vs plain decode"
        );
        assert!(
            trimmed.stats().tokens_trimmed_by_confidence > 0,
            "expected tail tokens trimmed, got {:?}",
            trimmed.stats()
        );
        assert!(
            trimmed.stats().rounds_trimmed > 0,
            "expected rounds_trimmed > 0, got {:?}",
            trimmed.stats()
        );
        assert!(
            trimmed.target.max_verify_len <= 3,
            "expected dynamically reduced verify width <= 3 (vs 7 untrimmed), got {} ({:?})",
            trimmed.target.max_verify_len,
            trimmed.target.verify_widths
        );
        assert!(
            trimmed.confidence_validator().observations() > 0,
            "expected online MicroValidator to observe verified outcomes"
        );

        // 4. Coupled stochastic verify with FullVocab logits: trims tokens & FullVocab rows in
        //    lockstep with zero errors and exact coupled rejection sampling on the retained prefix.
        let sampling = SamplingParams {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        let mut stoch = SpecSession::new(
            WidthTrackingTarget::new(32),
            DecayingConfidenceDrafter {
                emit_full_vocab_logits: true,
            },
        )
        .with_sampling(sampling, 77)
        .with_confidence_scheduler(conf_cfg.clone());
        let stoch_out = stoch.generate(&prompt, 20).unwrap();
        assert_eq!(stoch_out.len(), 20);
        assert!(stoch.stats().tokens_trimmed_by_confidence > 0);
        assert!(stoch.stats().rounds_trimmed > 0);
        assert!(stoch.target.max_verify_len <= 3);
    }
}
