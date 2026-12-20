//! Model-agnostic `DFlash-2` speculative decoding state machine and verification primitives.
//!
//! Extracts the duplicated DFlash-2 draft conditioning, candidate selector lattice walking,
//! greedy & coupled stochastic verification, rollback accounting, and acceptance statistics
//! into one reusable module shared by Muse Glimmer 1.5, Qwen 4, and generic decoders.

use siphon::{DecoderArchSpec, Dflash2StepResult, MuseGlimmerDflashConfig, SamplingParams};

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

/// Builds a [`Dflash2Spec`] from a loaded [`MuseGlimmerDflashConfig`].
#[inline]
#[must_use]
pub const fn dflash2_spec_from_config(cfg: &MuseGlimmerDflashConfig) -> Dflash2Spec {
    Dflash2Spec {
        block_size: cfg.block_size,
        num_draft_tokens: cfg.num_draft_tokens(),
        selector_top_k: cfg.selector_top_k,
    }
}

/// Returns the `0..5` tap slot index if `layer_idx` is tapped by `cfg`, else `None`.
#[inline]
#[must_use]
pub fn dflash2_tap_index(cfg: &MuseGlimmerDflashConfig, layer_idx: usize) -> Option<usize> {
    cfg.target_layer_ids.iter().position(|&id| id == layer_idx)
}

/// Builds the `block_size`-token draft input block `[anchor_tok, mask_token_id, ...]`.
#[must_use]
pub fn build_dflash2_mask_block(cfg: &MuseGlimmerDflashConfig, anchor_tok: u32) -> Vec<u32> {
    let mut toks = vec![cfg.mask_token_id; cfg.block_size];
    toks[0] = anchor_tok;
    toks
}

/// Resolves `DFlash-2` draft embedding norm and target LM-head `(out_mul, softcap)` overrides
/// from `SIPHON_DFLASH_NORM_EMBED` and `SIPHON_DFLASH_SOFTCAP`.
#[must_use]
pub fn resolve_dflash2_lm_head_params(
    cfg: &MuseGlimmerDflashConfig,
    target_spec: &DecoderArchSpec,
) -> (bool, f32, f32) {
    let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
    let apply_target_softcap = std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");
    let (out_mul, softcap) = if apply_target_softcap {
        (
            target_spec.lm_head.output_multiplier,
            target_spec.lm_head.logit_softcap.unwrap_or(0.0),
        )
    } else {
        (cfg.output_multiplier, cfg.final_logit_softcapping)
    };
    (norm_embed, out_mul, softcap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_verify_and_stats_track_partial_and_full_accept() {
        let step = Dflash2DraftStep {
            anchor_tok: 9,
            draft_tokens: vec![10, 11, 3],
            proposal_q_rows: vec![[0.0; 16]; 3],
        };
        assert_eq!(step.num_proposed(), 3);
        assert_eq!(step.build_verify_block(), vec![9, 10, 11, 3]);

        let mut stats = Dflash2Stats::default();
        assert!((stats.acceptance_rate() - 0.0).abs() < 1e-12);
        assert!((stats.mean_tokens_per_round() - 0.0).abs() < 1e-12);

        // Partial accept: 10 accepted, 11 rejected -> target predicts 12.
        let o1 = verify_dflash2_greedy(&step.draft_tokens, &[10, 12, 13, 14]);
        assert_eq!(o1.accepted_drafts, 1);
        assert_eq!(o1.emitted, vec![10, 12]);
        assert_eq!(o1.committed_tokens, 2);
        stats.record(&o1);
        assert_eq!(stats.rolled_back, 2);

        // Full accept + bonus token.
        let o2 = verify_dflash2_greedy(&[20, 21, 22], &[20, 21, 22, 23]);
        assert_eq!(o2.accepted_drafts, 3);
        assert_eq!(o2.emitted, vec![20, 21, 22, 23]);
        assert_eq!(o2.committed_tokens, 4);
        stats.record(&o2);

        assert_eq!(stats.rounds, 2);
        assert_eq!(stats.accepted, 4);
        assert_eq!(stats.proposed, 6);
        assert_eq!(stats.emitted, 6);
        assert!((stats.acceptance_rate() - 4.0 / 6.0).abs() < 1e-6);
        assert!((stats.mean_tokens_per_round() - 3.0).abs() < 1e-6);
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
