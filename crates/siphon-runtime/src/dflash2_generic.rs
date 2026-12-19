//! Model-agnostic `DFlash-2` speculative decoding state machine and verification primitives.
//!
//! Extracts the duplicated DFlash-2 draft conditioning, candidate selector lattice walking,
//! greedy & coupled stochastic verification, rollback accounting, and acceptance statistics
//! into one reusable module shared by Muse Glimmer 1.5, Qwen 4, and generic decoders.

use anyhow::Result;
use siphon::{Dflash2StepResult, SamplingParams};

use crate::host_sampling::{
    verify_dflash_stochastic_host, walk_selector_lattice, walk_selector_lattice_host,
};

/// Geometry of an attached `DFlash-2` parallel block drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2Spec {
    /// Draft block length including the anchor token (e.g. `16` or `8`).
    pub block_size: usize,
    /// Number of speculative draft tokens proposed per round (`block_size - 1`).
    pub num_draft_tokens: usize,
    /// Candidate selector top-K width per draft slot (e.g. `16`).
    pub selector_top_k: usize,
}

impl Dflash2Spec {
    /// Constructs a [`Dflash2Spec`] from `block_size` and `selector_top_k`.
    #[must_use]
    pub const fn new(block_size: usize, selector_top_k: usize) -> Self {
        Self {
            block_size,
            num_draft_tokens: block_size.saturating_sub(1),
            selector_top_k,
        }
    }
}

/// Output of one `DFlash-2` draft block proposal before target verification.
#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2DraftStep {
    /// Anchor token at block slot `0`.
    pub anchor_tok: u32,
    /// Proposed draft tokens at block slots `1..block_size`.
    pub draft_tokens: Vec<u32>,
    /// Per-slot realized top-K proposal distributions `q(c | prev)` (length `num_draft_tokens`).
    pub proposal_q_rows: Vec<[f32; 16]>,
}

impl Dflash2DraftStep {
    /// Builds the `block_size`-token target verification slice `[anchor_tok, draft_tokens...]`.
    #[must_use]
    pub fn build_verify_block(&self) -> Vec<u32> {
        let mut block = Vec::with_capacity(self.draft_tokens.len() + 1);
        block.push(self.anchor_tok);
        block.extend_from_slice(&self.draft_tokens);
        block
    }

    /// Number of proposed draft tokens.
    #[inline]
    #[must_use]
    pub fn num_proposed(&self) -> usize {
        self.draft_tokens.len()
    }
}

/// Result of verifying one `DFlash-2` draft block against the target model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2VerifyOutcome {
    /// Verified emitted tokens (`1..=block_size`, always including either a correction or bonus token).
    pub emitted: Vec<u32>,
    /// Number of draft tokens accepted (`0..=proposed_drafts`).
    pub accepted_drafts: usize,
    /// Total draft tokens proposed in this round.
    pub proposed_drafts: usize,
    /// Number of verified tokens committed to target & drafter KV state (`accepted_drafts + 1`).
    pub committed_tokens: usize,
}

impl Dflash2VerifyOutcome {
    /// Converts this outcome into the public [`Dflash2StepResult`].
    #[must_use]
    pub fn into_step_result(self) -> Dflash2StepResult {
        Dflash2StepResult {
            emitted: self.emitted,
            accepted_drafts: self.accepted_drafts,
            proposed_drafts: self.proposed_drafts,
        }
    }
}

/// Cumulative acceptance and rollback statistics across `DFlash-2` speculative rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Stats {
    /// Completed speculative rounds.
    pub rounds: usize,
    /// Total draft tokens proposed across all rounds.
    pub proposed: usize,
    /// Total draft tokens accepted across all rounds.
    pub accepted: usize,
    /// Total tokens emitted across all rounds (accepted drafts + correction/bonus tokens).
    pub emitted: usize,
    /// Total draft tokens rolled back (rejected).
    pub rolled_back: usize,
}

impl Dflash2Stats {
    /// Records one completed verification outcome.
    pub fn record(&mut self, outcome: &Dflash2VerifyOutcome) {
        self.rounds += 1;
        self.proposed += outcome.proposed_drafts;
        self.accepted += outcome.accepted_drafts;
        self.emitted += outcome.emitted.len();
        self.rolled_back += outcome
            .proposed_drafts
            .saturating_sub(outcome.accepted_drafts);
    }

    /// Fraction of proposed draft tokens accepted (`0.0..=1.0`).
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Mean emitted tokens per speculative round.
    #[must_use]
    pub fn mean_tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.emitted as f64 / self.rounds as f64
        }
    }
}

/// Exact greedy verification for a `DFlash-2` block given `draft_toks` (`len == n_slots`) and
/// `target_argmax` (`len >= n_slots + 1`).
#[must_use]
pub fn verify_dflash2_greedy(draft_toks: &[u32], target_argmax: &[u32]) -> Dflash2VerifyOutcome {
    let n_slots = draft_toks.len();
    let mut emitted = Vec::with_capacity(n_slots + 1);
    let mut accepted = 0usize;
    for (e, &cand) in draft_toks.iter().enumerate() {
        let target_tok = target_argmax[e];
        if target_tok == cand {
            emitted.push(cand);
            accepted += 1;
        } else {
            emitted.push(target_tok);
            break;
        }
    }
    if accepted == n_slots {
        emitted.push(target_argmax[n_slots]);
    }
    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: n_slots,
        committed_tokens: accepted + 1,
    }
}

/// Reduces GPU-computed per-slot acceptance flags (`accept_flags[e] != 0`), correction tokens,
/// and bonus token into a [`Dflash2VerifyOutcome`].
#[must_use]
pub fn verify_dflash2_from_accept_flags(
    draft_toks: &[u32],
    accept_flags: &[u32],
    corr_toks: &[u32],
    bonus_tok: u32,
) -> Dflash2VerifyOutcome {
    let n_slots = draft_toks.len();
    let mut emitted = Vec::with_capacity(n_slots + 1);
    let mut accepted = 0usize;
    for (e, &cand) in draft_toks.iter().enumerate() {
        if accept_flags[e] != 0 {
            emitted.push(cand);
            accepted += 1;
        } else {
            emitted.push(corr_toks[e]);
            break;
        }
    }
    if accepted == n_slots {
        emitted.push(bonus_tok);
    }
    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: n_slots,
        committed_tokens: accepted + 1,
    }
}

/// Exact lossless stochastic coupled rejection sampling on host FP32 target logits.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "host stochastic verification requires logits, candidate IDs, draft proposals, dims, sampling, and RNG"
)]
pub fn verify_dflash2_stochastic(
    target_logits: &[f32],
    cand_ids: &[u32],
    draft_toks: &[u32],
    draft_q_rows: &[[f32; 16]],
    vocab: usize,
    top_k: usize,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> Dflash2VerifyOutcome {
    let (emitted, accepted) = verify_dflash_stochastic_host(
        target_logits,
        cand_ids,
        draft_toks,
        draft_q_rows,
        vocab,
        top_k,
        sampling,
        rng,
    );
    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: draft_toks.len(),
        committed_tokens: accepted + 1,
    }
}

/// Walks the host-resident bilinear candidate selector codebook lattice and packages the
/// result as a [`Dflash2DraftStep`].
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "host bilinear selector codebook walk parameters"
)]
pub fn walk_dflash2_selector_host(
    anchor_tok: u32,
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    n_slots: usize,
    top_k: usize,
    rank: usize,
    temperature: f32,
    rng: &mut u64,
) -> Dflash2DraftStep {
    let (draft_tokens, proposal_q_rows) = walk_selector_lattice_host(
        anchor_tok,
        cand_ids,
        unary_logits,
        h_proj,
        pred_cb,
        succ_cb,
        n_slots,
        top_k,
        rank,
        temperature,
        rng,
    );
    Dflash2DraftStep {
        anchor_tok,
        draft_tokens,
        proposal_q_rows,
    }
}

/// Walks a precomputed `[n_slots, top_k, top_k]` candidate selector lattice and packages the
/// result as a [`Dflash2DraftStep`].
#[must_use]
pub fn walk_dflash2_selector_lattice(
    anchor_tok: u32,
    cand_ids: &[u32],
    scores: &[f32],
    n_slots: usize,
    top_k: usize,
    temperature: f32,
    rng: &mut u64,
) -> Dflash2DraftStep {
    let (draft_tokens, proposal_q_rows) =
        walk_selector_lattice(cand_ids, scores, n_slots, top_k, temperature, rng);
    Dflash2DraftStep {
        anchor_tok,
        draft_tokens,
        proposal_q_rows,
    }
}

/// Backend hooks for a reusable [`Dflash2Speculator`] decoupled from any specific target model.
pub trait Dflash2DrafterBackend {
    /// Drafter block geometry.
    fn spec(&self) -> Dflash2Spec;

    /// Target vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Resets or rewinds the drafter's conditioned context length.
    fn set_ctx_len(&mut self, ctx_len: usize);

    /// Commits `n_toks` verified target hidden taps starting at `pos0` into drafter context KV.
    fn commit_context(&mut self, pos0: usize, n_toks: usize) -> Result<()>;

    /// Drafts one parallel block anchored at `anchor_tok`.
    fn draft_block(
        &mut self,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep>;

    /// Reads the `n_slots * selector_top_k` candidate IDs produced by the most recent `draft_block`.
    fn read_cand_ids(&self) -> Result<Vec<u32>>;
}

/// Target verification output supplied to [`Dflash2Speculator::verify_and_commit`].
pub enum Dflash2TargetVerify {
    /// Greedy target argmax IDs (`len == block_size`).
    GreedyArgmax(Vec<u32>),
    /// Full FP32 target logits (`len == block_size * vocab_size`) for host stochastic verification.
    StochasticLogits(Vec<f32>),
    /// Pre-verified outcome produced by a backend GPU stochastic verification kernel.
    PreVerified(Dflash2VerifyOutcome),
}

/// Reusable, statically-dispatched `DFlash-2` speculative decoding controller tracking context
/// conditioning, accept/reject/rollback accounting, and cumulative acceptance statistics.
pub struct Dflash2Speculator<D: Dflash2DrafterBackend> {
    drafter: D,
    ctx_len: usize,
    stats: Dflash2Stats,
}

impl<D: Dflash2DrafterBackend> Dflash2Speculator<D> {
    /// Wraps a drafter backend in a fresh [`Dflash2Speculator`].
    #[must_use]
    pub const fn new(drafter: D) -> Self {
        Self {
            drafter,
            ctx_len: 0,
            stats: Dflash2Stats {
                rounds: 0,
                proposed: 0,
                accepted: 0,
                emitted: 0,
                rolled_back: 0,
            },
        }
    }

    /// Borrows the underlying drafter backend.
    #[inline]
    #[must_use]
    pub const fn drafter(&self) -> &D {
        &self.drafter
    }

    /// Mutably borrows the underlying drafter backend.
    #[inline]
    #[must_use]
    pub fn drafter_mut(&mut self) -> &mut D {
        &mut self.drafter
    }

    /// Drafter block geometry.
    #[inline]
    #[must_use]
    pub fn spec(&self) -> Dflash2Spec {
        self.drafter.spec()
    }

    /// Current conditioned context length.
    #[inline]
    #[must_use]
    pub const fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Cumulative speculative decoding statistics.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> Dflash2Stats {
        self.stats
    }

    /// Resets context length to `0` (retaining cumulative stats unless cleared separately).
    pub fn reset(&mut self) {
        self.rewind(0);
    }

    /// Rewinds the drafter context position to `ctx_len` (e.g. on prefix snapshot restore).
    pub fn rewind(&mut self, ctx_len: usize) {
        self.ctx_len = ctx_len;
        self.drafter.set_ctx_len(ctx_len);
    }

    /// Conditions the drafter context KV on `n_toks` verified target tokens starting at `pos0`.
    pub fn condition_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        self.drafter.commit_context(pos0, n_toks)?;
        self.ctx_len = pos0 + n_toks;
        Ok(())
    }

    /// Runs one complete draft + target-verify + commit/rollback round at target position `pos0`.
    pub fn run_round<F>(
        &mut self,
        pos0: usize,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
        verify_target: F,
    ) -> Result<Dflash2VerifyOutcome>
    where
        F: FnOnce(&[u32], &Dflash2DraftStep) -> Result<Dflash2TargetVerify>,
    {
        let draft = self
            .drafter
            .draft_block(anchor_tok, sampling.temperature, rng)?;
        let verify_block = draft.build_verify_block();
        let target_out = verify_target(&verify_block, &draft)?;
        self.verify_and_commit(pos0, &draft, target_out, sampling, rng)
    }

    /// Verifies `draft` against `target_out`, commits `accepted + 1` verified tokens to drafter
    /// context (implicitly rolling back rejected draft slots), and updates cumulative statistics.
    pub fn verify_and_commit(
        &mut self,
        pos0: usize,
        draft: &Dflash2DraftStep,
        target_out: Dflash2TargetVerify,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let spec = self.drafter.spec();
        let outcome = match target_out {
            Dflash2TargetVerify::GreedyArgmax(argmax) => {
                verify_dflash2_greedy(&draft.draft_tokens, &argmax)
            }
            Dflash2TargetVerify::StochasticLogits(logits) => {
                let cand_ids = self.drafter.read_cand_ids()?;
                verify_dflash2_stochastic(
                    &logits,
                    &cand_ids,
                    &draft.draft_tokens,
                    &draft.proposal_q_rows,
                    self.drafter.vocab_size(),
                    spec.selector_top_k,
                    sampling,
                    rng,
                )
            }
            Dflash2TargetVerify::PreVerified(outcome) => outcome,
        };
        self.drafter
            .commit_context(pos0, outcome.committed_tokens)?;
        self.ctx_len = pos0 + outcome.committed_tokens;
        self.stats.record(&outcome);
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDrafter {
        spec: Dflash2Spec,
        vocab: usize,
        ctx_len: usize,
        commits: Vec<(usize, usize)>,
        scripted: Vec<u32>,
        cands: Vec<u32>,
    }

    impl Dflash2DrafterBackend for MockDrafter {
        fn spec(&self) -> Dflash2Spec {
            self.spec
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn set_ctx_len(&mut self, ctx_len: usize) {
            self.ctx_len = ctx_len;
        }

        fn commit_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
            self.commits.push((pos0, n_toks));
            self.ctx_len = pos0 + n_toks;
            Ok(())
        }

        fn draft_block(
            &mut self,
            anchor_tok: u32,
            _temperature: f32,
            _rng: &mut u64,
        ) -> Result<Dflash2DraftStep> {
            let n = self.spec.num_draft_tokens;
            let mut toks = Vec::with_capacity(n);
            let mut qs = Vec::with_capacity(n);
            self.cands.clear();
            for e in 0..n {
                let t = self
                    .scripted
                    .get(e)
                    .copied()
                    .unwrap_or(anchor_tok + e as u32 + 1);
                toks.push(t);
                let mut q = [0.0_f32; 16];
                q[0] = 1.0;
                qs.push(q);
                for c in 0..self.spec.selector_top_k {
                    self.cands.push((t + c as u32) % self.vocab as u32);
                }
            }
            Ok(Dflash2DraftStep {
                anchor_tok,
                draft_tokens: toks,
                proposal_q_rows: qs,
            })
        }

        fn read_cand_ids(&self) -> Result<Vec<u32>> {
            Ok(self.cands.clone())
        }
    }

    #[test]
    fn speculator_handles_partial_accept_full_accept_rollback_and_stats() {
        let drafter = MockDrafter {
            spec: Dflash2Spec::new(4, 4),
            vocab: 32,
            ctx_len: 0,
            commits: Vec::new(),
            scripted: vec![10, 11, 99 % 32],
            cands: Vec::new(),
        };
        let mut spec = Dflash2Speculator::new(drafter);
        spec.condition_context(0, 5).unwrap();
        assert_eq!(spec.ctx_len(), 5);

        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 1,
        };
        let mut rng = 7u64;

        // Partial accept: 10 accepted, 11 rejected -> target predicts 12.
        let o1 = spec
            .run_round(5, 9, &greedy, &mut rng, |block, _| {
                assert_eq!(block, &[9, 10, 11, 99 % 32]);
                Ok(Dflash2TargetVerify::GreedyArgmax(vec![10, 12, 13, 14]))
            })
            .unwrap();
        assert_eq!(o1.accepted_drafts, 1);
        assert_eq!(o1.emitted, vec![10, 12]);
        assert_eq!(o1.committed_tokens, 2);
        assert_eq!(spec.ctx_len(), 7);
        assert_eq!(spec.stats().rolled_back, 2);

        // Full accept + bonus token.
        spec.drafter_mut().scripted = vec![20, 21, 22];
        let o2 = spec
            .run_round(7, 12, &greedy, &mut rng, |_, _| {
                Ok(Dflash2TargetVerify::GreedyArgmax(vec![20, 21, 22, 23]))
            })
            .unwrap();
        assert_eq!(o2.accepted_drafts, 3);
        assert_eq!(o2.emitted, vec![20, 21, 22, 23]);
        assert_eq!(spec.ctx_len(), 11);
        assert_eq!(spec.stats().rounds, 2);
        assert_eq!(spec.stats().accepted, 4);
        assert_eq!(spec.stats().proposed, 6);
        assert!((spec.stats().mean_tokens_per_round() - 3.0).abs() < 1e-6);

        // Rewind works cleanly for prefix snapshot restore.
        spec.rewind(5);
        assert_eq!(spec.ctx_len(), 5);
        assert_eq!(spec.drafter().ctx_len, 5);
    }

    #[test]
    fn accept_flags_helper_matches_greedy_semantics() {
        let partial = verify_dflash2_from_accept_flags(&[5, 6, 7], &[1, 0, 1], &[0, 9, 0], 12);
        assert_eq!(partial.accepted_drafts, 1);
        assert_eq!(partial.emitted, vec![5, 9]);
        assert_eq!(partial.committed_tokens, 2);

        let full = verify_dflash2_from_accept_flags(&[5, 6, 7], &[1, 1, 1], &[0, 0, 0], 12);
        assert_eq!(full.accepted_drafts, 3);
        assert_eq!(full.emitted, vec![5, 6, 7, 12]);
        assert_eq!(full.committed_tokens, 4);
    }
}
