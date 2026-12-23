//! Unified DeepSeek-V4.1-Flash speculative verification runner supporting Plain, DSpark, DFly-2,
//! DFlash-2, standalone Prompt Lookup, and hybrid `DSparkWithLookup` / `DFly2WithLookup` modes
//! with 100% lossless greedy (bit-exact vs plain decode) and coupled stochastic verification.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, ensure};
use siphon::SamplingParams;

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2Stats, Dflash2VerifyOutcome, verify_dflash2_greedy,
        verify_dflash2_stochastic,
    },
    dsv41::{
        cpu::{Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41StageOutput, Dsv41State},
        dfly2::Dfly2Drafter,
        dspark::{DSparkDraftOutput, DSparkDrafter, DSparkState},
        pp_net::Dsv41Stage0Client,
    },
    host_sampling::{argmax_f32, sample_logits_host, softmax_with_sampling, splitmix64_f32},
    prompt_lookup::{
        DEFAULT_TILE8_MAX_DRAFT, MAX_LOOKUP_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT,
        PROMPT_LOOKUP_BURST_MAX_DRAFT, PROMPT_LOOKUP_BURST_MIN_NGRAM, PromptLookup,
        PromptLookupDraft,
    },
};

/// Default early-stop top-1 softmax probability for adaptive `T_TILE=8` DSpark drafting.
///
/// Whenever slot `s >= 1` falls below `0.35`, DSpark truncates the draft block early instead of
/// wasting target verification slots on low-probability continuations.
pub const DSPARK_ADAPTIVE_STOP_PROB: f32 = 0.35;
/// Default high-confidence top-1 softmax probability to extend DSpark up to `K=6` (`> 0.85`),
/// filling a `T_TILE=8` verification tile (`1 bonus + 6 draft = 7 <= 8`).
pub const DSPARK_ADAPTIVE_EXTEND_PROB: f32 = 0.85;
/// Maximum adaptive DSpark draft length inside a `T_TILE=8` verification tile (`K = 6`).
pub const DSPARK_ADAPTIVE_MAX_K: usize = 6;
/// Minimum exact-span (`>= 4`-gram) lookup length to bypass neural drafting directly (`0.01 ms`).
pub const HYBRID_EXACT_SPAN_DIRECT_MIN_LEN: usize = 5;
/// Estimated marginal cost of verifying one extra speculative draft token in Hybrid GPU+CPU DDR5
/// MoE mode, expressed as a fraction of a plain `T=1` decode step (calibrated for 2-row multi-token
/// AVX-512 VNNI+VBMI2 batched expert reads + CCD-block thread pinning).
pub const HYBRID_TOKEN_MARGINAL_COST: f32 = 0.38;
/// Small DSpark draft + calibration margin relative to a plain `T=1` hybrid decode step.
pub const HYBRID_DRAFT_OVERHEAD_COST: f32 = 0.08;
/// Minimum cumulative joint probability across an entire DSpark block before extending `next_k`
/// in Hybrid GPU+CPU DDR5 MoE mode.
pub const HYBRID_EXTEND_JOINT_PROB: f32 = 0.78;
/// Minimum `PromptLookup` match length in Hybrid GPU+CPU DDR5 MoE mode so uncertain 1–2 token
/// matches do not pay `~2×` DDR5 expert-streaming cost.
pub const HYBRID_LOOKUP_MIN_LEN: usize = 3;
/// Maximum top-1 probability for a DSpark slot to qualify for confidence-pruned 2-branch tree
/// speculation (`top1_prob < 0.70`).
pub const DSPARK_TREE_MAX_TOP1_PROB: f32 = 0.70;
/// Minimum top-2 probability for a DSpark slot to qualify for confidence-pruned 2-branch tree
/// speculation (`top2_prob >= 0.15`).
pub const DSPARK_TREE_MIN_TOP2_PROB: f32 = 0.15;
/// Opt-in environment variable enabling asynchronous 2-stage `PipeSpec` pipeline overlap
/// (`OP_SPEC_PREFETCH` / `OP_CONSUME_OR_FORWARD`) on Remote-PP sessions.
///
/// Disabled by default (`0`) when unset; set `SIPHON_DSV41_PIPESPEC=1` to enable.
pub const ENV_DSV41_PIPESPEC: &str = "SIPHON_DSV41_PIPESPEC";
/// Minimum per-slot top-1 softmax probability across all verified DSpark draft slots to
/// qualify for high-confidence `PipeSpec` lookahead prefetching.
pub const DSPARK_PIPESPEC_MIN_DRAFT_PROB: f32 = 0.70;
/// Minimum top-1 softmax probability for DSpark's extra lookahead bonus slot `K` (`pred_b`)
/// to qualify for high-confidence `PipeSpec` prefetching.
pub const DSPARK_PIPESPEC_MIN_BONUS_PROB: f32 = 0.65;

/// Reads `SIPHON_DSV41_PIPESPEC` (default `false` when unset).
#[must_use]
pub(crate) fn dsv41_pipespec_env_enabled() -> bool {
    match std::env::var(ENV_DSV41_PIPESPEC) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    }
}

/// Zero-allocation virtual view over `[base..., tail..., extra?]`.
struct ExtSeq<'a> {
    base: &'a [u32],
    tail: &'a [u32],
    extra: Option<u32>,
}

impl ExtSeq<'_> {
    #[inline]
    const fn len(&self) -> usize {
        self.base.len() + self.tail.len() + if self.extra.is_some() { 1 } else { 0 }
    }

    #[inline]
    fn get(&self, idx: usize) -> u32 {
        let b = self.base.len();
        if idx < b {
            self.base[idx]
        } else {
            let t = idx - b;
            if t < self.tail.len() {
                self.tail[t]
            } else {
                self.extra.expect("ExtSeq extra index out of bounds")
            }
        }
    }
}

/// Non-mutating longest-match-first `>= 4`-gram suffix search over `seq` (matching
/// `PromptLookup::draft_observed_with_meta`: longest suffix match up to `16` tokens, tie-break by
/// most recent position `p < seq.len() - 1`).
fn longest_exact_4gram_match(seq: &ExtSeq<'_>) -> Option<(usize, usize)> {
    const MAX_CTX_SCAN: usize = 16;
    let n = seq.len();
    if n < 5 {
        return None;
    }
    let tip = n - 1;
    let t0 = seq.get(tip - 3);
    let t1 = seq.get(tip - 2);
    let t2 = seq.get(tip - 1);
    let t3 = seq.get(tip);
    let mut best: Option<(usize, usize)> = None;
    for p in (3..tip).rev() {
        if seq.get(p) != t3 || seq.get(p - 1) != t2 || seq.get(p - 2) != t1 || seq.get(p - 3) != t0
        {
            continue;
        }
        let max_back = (p + 1).min(tip + 1).min(MAX_CTX_SCAN);
        let mut matched = 4usize;
        while matched < max_back && seq.get(p - matched) == seq.get(tip - matched) {
            matched += 1;
        }
        let better = match best {
            None => true,
            Some((best_m, _)) => matched > best_m,
        };
        if better {
            best = Some((matched, p));
            if matched == MAX_CTX_SCAN {
                break;
            }
        }
    }
    best
}

/// Extracts a high-confidence lookahead bonus token `pred_b` from slot `verify_k` of an over-drafted
/// `DSparkDraftOutput` (`d_out.tokens.len() > verify_k`), then truncates `d_out` back to `verify_k`
/// so round `t` verifies the exact `verify_k` draft tokens.
pub(crate) fn extract_high_conf_dspark_pred_b(
    d_out: &mut DSparkDraftOutput,
    verify_k: usize,
) -> Option<u32> {
    let pred_b =
        if verify_k >= 1 && d_out.tokens.len() > verify_k && d_out.top1_probs.len() > verify_k {
            let min_draft_prob = d_out.top1_probs[..verify_k]
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let bonus_prob = d_out.top1_probs[verify_k];
            (min_draft_prob >= DSPARK_PIPESPEC_MIN_DRAFT_PROB
                && bonus_prob >= DSPARK_PIPESPEC_MIN_BONUS_PROB)
                .then_some(d_out.tokens[verify_k])
        } else {
            None
        };
    if d_out.tokens.len() > verify_k {
        d_out.tokens.truncate(verify_k);
    }
    if d_out.logits.len() > verify_k {
        d_out.logits.truncate(verify_k);
    }
    if d_out.confidence.len() > verify_k {
        d_out.confidence.truncate(verify_k);
    }
    if d_out.top1_probs.len() > verify_k {
        d_out.top1_probs.truncate(verify_k);
    }
    if d_out.top2_tokens.len() > verify_k {
        d_out.top2_tokens.truncate(verify_k);
    }
    if d_out.top2_probs.len() > verify_k {
        d_out.top2_probs.truncate(verify_k);
    }
    pred_b
}

/// Predicts the exact next-round Stage-0 input token batch `[pred_b, pred_d0..]` for asynchronous
/// `PipeSpec` prefetching right after Stage 0 returns round `t`'s boundary and BEFORE launching
/// Stage 1.
///
/// Returns `None` on low-confidence rounds or whenever round `t + 1`'s batch shape cannot be
/// predicted with high confidence (avoiding wasted Stage-0 compute on guaranteed misses).
#[must_use]
pub(crate) fn predict_pipespec_next_tokens(
    history: &[u32],
    verify_ids: &[u32],
    mode: Dsv41SpecMode,
    max_remaining_next: usize,
    lookup_burst_max_draft: usize,
    dspark_pred_b: Option<u32>,
) -> Option<Vec<u32>> {
    if max_remaining_next == 0 || verify_ids.is_empty() {
        return None;
    }
    let tentative_tail = &verify_ids[1..];

    // 1. High-confidence PromptLookup continuation on tentative `[history..., verify_ids[1..]]`.
    if mode.uses_lookup() {
        let ext_no_b = ExtSeq {
            base: history,
            tail: tentative_tail,
            extra: None,
        };
        if let Some((_, p0)) = longest_exact_4gram_match(&ext_no_b) {
            let pred_b = ext_no_b.get(p0 + 1);
            if max_remaining_next == 1 {
                return Some(vec![pred_b]);
            }
            let ext_with_b = ExtSeq {
                base: history,
                tail: tentative_tail,
                extra: Some(pred_b),
            };
            if let Some((matched_next, p_next)) = longest_exact_4gram_match(&ext_with_b) {
                let tile8_cap_next = (max_remaining_next - 1).min(DEFAULT_TILE8_MAX_DRAFT);
                let burst_cap_next = (max_remaining_next - 1).min(lookup_burst_max_draft);
                let cap_next = if matched_next >= PROMPT_LOOKUP_BURST_MIN_NGRAM {
                    burst_cap_next
                } else {
                    tile8_cap_next
                };
                let avail = (ext_with_b.len() - 1 - p_next).min(cap_next);
                let direct_ok = mode == Dsv41SpecMode::PromptLookup
                    || avail >= HYBRID_EXACT_SPAN_DIRECT_MIN_LEN.min(tile8_cap_next);
                if direct_ok {
                    let mut pred = Vec::with_capacity(1 + avail);
                    pred.push(pred_b);
                    for i in 0..avail {
                        pred.push(ext_with_b.get(p_next + 1 + i));
                    }
                    return Some(pred);
                }
            }
        }
    }

    // 2. High-confidence DSpark continuation (verified drafts >= 0.70 and lookahead slot K >= 0.65).
    if mode.uses_dspark()
        && verify_ids.len() >= 2
        && let Some(pred_b) = dspark_pred_b
    {
        if max_remaining_next == 1 {
            return Some(vec![pred_b]);
        }
        if mode.uses_lookup() {
            let ext_with_b = ExtSeq {
                base: history,
                tail: tentative_tail,
                extra: Some(pred_b),
            };
            if let Some((matched_next, p_next)) = longest_exact_4gram_match(&ext_with_b) {
                let tile8_cap_next = (max_remaining_next - 1).min(DEFAULT_TILE8_MAX_DRAFT);
                let burst_cap_next = (max_remaining_next - 1).min(lookup_burst_max_draft);
                let cap_next = if matched_next >= PROMPT_LOOKUP_BURST_MIN_NGRAM {
                    burst_cap_next
                } else {
                    tile8_cap_next
                };
                let avail = (ext_with_b.len() - 1 - p_next).min(cap_next);
                if avail >= HYBRID_EXACT_SPAN_DIRECT_MIN_LEN.min(tile8_cap_next) {
                    let mut pred = Vec::with_capacity(1 + avail);
                    pred.push(pred_b);
                    for i in 0..avail {
                        pred.push(ext_with_b.get(p_next + 1 + i));
                    }
                    return Some(pred);
                }
            }
        }
    }

    None
}

/// Selected alternate branch `(slot, alt_token)` for 100% lossless 2-branch DSpark tree
/// verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkTreeBranch {
    /// Draft slot index `0 <= slot < primary_tokens.len()` where the runner-up splits off.
    pub slot: usize,
    /// Runner-up (`top2`) candidate token at `slot` (`alt_token != primary_tokens[slot]`).
    pub alt_token: u32,
}

/// Picks the single lowest-margin uncertain DSpark slot (`top1_prob < 0.70 && top2_prob >= 0.15`,
/// minimizing `top1_prob - top2_prob`) to branch `top2`, or `None` when all slots are confident.
#[must_use]
pub fn select_dspark_tree_branch(
    d_out: &DSparkDraftOutput,
    max_slots: usize,
) -> Option<DSparkTreeBranch> {
    select_dspark_tree_branch_with_thresholds(
        d_out,
        max_slots,
        DSPARK_TREE_MAX_TOP1_PROB,
        DSPARK_TREE_MIN_TOP2_PROB,
    )
}

/// Picks the single lowest-margin uncertain DSpark slot using configurable `(max_top1, min_top2)`
/// thresholds.
#[must_use]
pub fn select_dspark_tree_branch_with_thresholds(
    d_out: &DSparkDraftOutput,
    max_slots: usize,
    max_top1_prob: f32,
    min_top2_prob: f32,
) -> Option<DSparkTreeBranch> {
    let n = d_out
        .tokens
        .len()
        .min(d_out.top1_probs.len())
        .min(d_out.top2_tokens.len())
        .min(d_out.top2_probs.len())
        .min(max_slots);
    let mut best: Option<(usize, f32, u32)> = None;
    for s in 0..n {
        let p1 = d_out.top1_probs[s];
        let p2 = d_out.top2_probs[s];
        let alt = d_out.top2_tokens[s];
        if alt == d_out.tokens[s] {
            continue;
        }
        if p1 < max_top1_prob && p2 >= min_top2_prob {
            let margin = p1 - p2;
            let better = match best {
                None => true,
                Some((_, best_margin, _)) => margin < best_margin,
            };
            if better {
                best = Some((s, margin, alt));
            }
        }
    }
    best.map(|(slot, _, alt_token)| DSparkTreeBranch { slot, alt_token })
}

/// Adaptive DSpark tree branch selector: widens branching thresholds (`0.78 / 0.10`) when
/// cache-aware `MoE-Spec` makes extra verify slots cheap, and honors optional `SIPHON_TREE_MAX_TOP1`
/// / `SIPHON_TREE_MIN_TOP2` env overrides.
#[must_use]
pub fn select_dspark_tree_branch_adaptive(
    d_out: &DSparkDraftOutput,
    max_slots: usize,
    cheap_extra_slot: bool,
) -> Option<DSparkTreeBranch> {
    static ENV_THRESH: std::sync::OnceLock<(Option<f32>, Option<f32>)> = std::sync::OnceLock::new();
    let &(env_max_p1, env_min_p2) = ENV_THRESH.get_or_init(|| {
        let p1 = std::env::var("SIPHON_TREE_MAX_TOP1")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0);
        let p2 = std::env::var("SIPHON_TREE_MIN_TOP2")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v < 1.0);
        (p1, p2)
    });
    let max_p1 = env_max_p1.unwrap_or(if cheap_extra_slot {
        0.78
    } else {
        DSPARK_TREE_MAX_TOP1_PROB
    });
    let min_p2 = env_min_p2.unwrap_or(if cheap_extra_slot {
        0.10
    } else {
        DSPARK_TREE_MIN_TOP2_PROB
    });
    select_dspark_tree_branch_with_thresholds(d_out, max_slots, max_p1, min_p2)
}

/// Verification acceptance policy for DeepSeek-V4.1 speculative decoding.
///
/// Defaults to [`Self::Exact`] (100% lossless bit-exact greedy / coupled stochastic verification).
/// [`Self::Relaxed`] is strictly opt-in and never active unless explicitly selected via
/// `set_verify_policy`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Dsv41VerifyPolicy {
    /// 100% lossless exact greedy / coupled rejection sampling (default).
    #[default]
    Exact,
    /// Opt-in typical-acceptance verification: accepts draft token `d` iff `d == argmax` OR
    /// `p_target(d) >= alpha * p_target_max && p_target(d) >= min_prob` under numerically stable
    /// softmax over target logits.
    Relaxed {
        /// Minimum ratio `p_target(d) / p_target_max` (typical default `0.60`).
        alpha: f32,
        /// Minimum absolute probability `p_target(d)` (typical default `0.05`).
        min_prob: f32,
    },
}

impl Dsv41VerifyPolicy {
    /// Typical relaxed acceptance defaults (`alpha = 0.60`, `min_prob = 0.05`).
    pub const RELAXED_DEFAULT: Self = Self::Relaxed {
        alpha: 0.60,
        min_prob: 0.05,
    };
}

/// Opt-in relaxed / typical-acceptance verification over target logits (`[(k + 1) * vocab]`):
/// accepts draft token `d = draft_tokens[i]` iff `d == argmax` OR
/// `(p_target(d) >= alpha * p_target_max && p_target(d) >= min_prob)`.
#[must_use]
pub fn verify_relaxed_acceptance(
    target_logits: &[f32],
    vocab: usize,
    draft_tokens: &[u32],
    alpha: f32,
    min_prob: f32,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> Dflash2VerifyOutcome {
    let k = draft_tokens.len();
    let log_alpha = alpha.max(1e-12).ln();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for (i, &cand) in draft_tokens.iter().enumerate() {
        let row = &target_logits[i * vocab..(i + 1) * vocab];
        let mut argmax_id = 0u32;
        let mut max_v = f32::NEG_INFINITY;
        for (idx, &v) in row.iter().enumerate() {
            if v > max_v {
                max_v = v;
                argmax_id = idx as u32;
            }
        }
        // Fast-path exact argmax match OR log-ratio reject (0 `exp()` calls on ~95% of slots!).
        let accept = if cand == argmax_id {
            true
        } else {
            let cand_idx = cand as usize;
            let cand_d = if cand_idx < row.len() {
                row[cand_idx] - max_v
            } else {
                f32::NEG_INFINITY
            };
            if cand_d < log_alpha {
                false
            } else if min_prob <= 0.0 {
                true
            } else {
                let cutoff = max_v - 18.0_f32;
                let mut sum_e = 0.0f64;
                for &v in row {
                    if v > cutoff {
                        sum_e += f64::from(v - max_v).exp();
                    }
                }
                sum_e > 0.0 && ((f64::from(cand_d).exp() / sum_e) as f32) >= min_prob
            }
        };
        if accept {
            emitted.push(cand);
            accepted += 1;
        } else {
            let corr = if sampling.temperature <= 0.0 {
                argmax_id
            } else {
                sample_logits_host(row, sampling, rng)
            };
            emitted.push(corr);
            break;
        }
    }
    if accepted == k {
        let bonus_row = &target_logits[k * vocab..(k + 1) * vocab];
        let bonus = if sampling.temperature <= 0.0 {
            argmax_f32(bonus_row)
        } else {
            sample_logits_host(bonus_row, sampling, rng)
        };
        emitted.push(bonus);
    }
    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: k,
        committed_tokens: accepted + 1,
    }
}

/// Returns `true` when an exact-span `PromptLookup` hit is long enough (`>= 5` tokens, or the
/// full remaining `tile8_cap` when `< 5`) to bypass neural drafting directly (`0` GPU draft steps).
#[must_use]
pub(crate) fn should_use_lookup_direct(draft: &PromptLookupDraft, tile8_cap: usize) -> bool {
    if draft.is_empty() || !draft.is_exact_span {
        return false;
    }
    draft.len() >= HYBRID_EXACT_SPAN_DIRECT_MIN_LEN.min(tile8_cap)
}

/// Resolves a hybrid (`DSparkWithLookup` / `DFly2WithLookup`) draft when the initial lookup
/// either missed or returned a short (`1..4` token) hit and the neural drafter has now proposed
/// `neural_tokens` (+ optional `neural_logits`).
///
/// Returns `(draft_tokens, draft_logits, used_lookup)` while preserving 100% lossless exact greedy
/// and coupled stochastic verification:
/// 1. Re-probes `lookup` with neural's `T1` hint: if a `T1`-disambiguated exact span (`>= 4`-gram)
///    is strictly longer than `neural_tokens`, takes that full lookup span (up to `K = 7`!).
/// 2. If `initial_lk` was a strong short match (`matched_ngram >= 3`) and `neural_tokens` agrees
///    on the full lookup prefix `initial_lk.tokens[..L]`, stitches `initial_lk` + neural's
///    continuation (`neural_tokens[..take]`, retaining `neural_logits` for stochastic coupling).
/// 3. If `initial_lk` was a strong `>= 3`-gram match of `L >= 4` tokens (or an exact `>= 4`-gram
///    span of `L >= 3` tokens) that diverges from neural, takes `initial_lk.tokens` (and on greedy
///    when neural reconverges on `initial_lk.tokens[L - 1]`, stitches neural's remaining tail).
/// 4. Otherwise uses the neural draft cleanly.
#[cfg(test)]
#[must_use]
pub(crate) fn resolve_hybrid_lookup_and_neural(
    lookup: &PromptLookup,
    initial_lk: &PromptLookupDraft,
    neural_tokens: &[u32],
    neural_logits: Option<&[Vec<f32>]>,
    tile8_cap: usize,
    is_greedy: bool,
) -> (Vec<u32>, Option<Vec<Vec<f32>>>, bool) {
    resolve_hybrid_lookup_and_neural_with_burst(
        lookup,
        initial_lk,
        neural_tokens,
        neural_logits,
        tile8_cap,
        tile8_cap,
        is_greedy,
    )
}

/// Burst-capable variant of [`resolve_hybrid_lookup_and_neural`] allowing `T1`-disambiguated
/// `>= 6`-gram exact spans to burst up to `burst_cap` (default `K = 16`, verifying `M = 17`
/// tokens in ONE target forward pass!).
#[must_use]
pub(crate) fn resolve_hybrid_lookup_and_neural_with_burst(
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

/// Applies confidence-gated adaptive truncation (`top1_probs[s] < stop_prob`) to a DSpark draft
/// and returns the recommended next-round target block length (`base_bsz` or extended up to
/// [`DSPARK_ADAPTIVE_MAX_K`] when every slot stays confident and the final slot exceeds
/// `extend_prob`).
pub(crate) fn apply_dspark_adaptive_tile8(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
    stop_prob: f32,
    extend_prob: f32,
) -> usize {
    let n = d_out.tokens.len().min(d_out.top1_probs.len());
    if n == 0 {
        return base_bsz.max(1);
    }
    let mut keep = 1usize;
    while keep < n && d_out.top1_probs[keep] >= stop_prob {
        keep += 1;
    }
    let kept_all = keep == n;
    let last_high = kept_all && d_out.top1_probs[n - 1] > extend_prob;
    d_out.tokens.truncate(keep);
    if !d_out.logits.is_empty() {
        d_out.logits.truncate(keep);
    }
    if d_out.top1_probs.len() > keep {
        d_out.top1_probs.truncate(keep);
    }
    if d_out.top2_tokens.len() > keep {
        d_out.top2_tokens.truncate(keep);
    }
    if d_out.top2_probs.len() > keep {
        d_out.top2_probs.truncate(keep);
    }
    if last_high {
        let cap = base_bsz
            .max(DSPARK_ADAPTIVE_MAX_K)
            .min(max_draft)
            .min(DEFAULT_TILE8_MAX_DRAFT);
        (n + 1).min(cap).max(base_bsz.max(1))
    } else if !kept_all {
        base_bsz.max(1)
    } else {
        n.max(base_bsz.max(1))
    }
}

/// Cost-benefit draft truncation for Apple Silicon unified-memory Metal MoE verify, where dense
/// FP8/LM-head projections amortize cleanly across `T = 1..=8` while each extra verified token
/// adds `~3–4` unique routed `T16` experts (`~0.14×` of a plain `T=1` step) on top of the
/// `~0.24×` 3-layer `DSpark` draft+commit overhead.
///
/// Maximizes expected throughput `E[tokens](k) / (1 + overhead + marginal_cost * k)` over
/// `k in 0..=n` using DSpark's per-slot softmax `top1_probs` (`cum_prob = prod(p_0..p_{k-1})`).
/// Because draft cost is already sunk when truncating, keeps `k >= 1` whenever slot 0 clears
/// the marginal verify break-even (`rate(1) > rate(0)`), and extends `next_k` up to `max_draft`
/// whenever the final slot's joint acceptance probability stays high.
/// Online speculation utility controller (*Cascade*, 2025/2026): continuously tracks EMA
/// estimates of `T=1` verify latency, draft overhead, and per-token marginal verify slope
/// `(verify_ms(T) - t1_ms) / (T - 1)` from live decode rounds so adaptive `K` self-calibrates
/// across `S=10`/`S=11`/`S=12`, Engram on/off, `MoE-Spec` budgeting, thermal state, and hybrid
/// DDR5 cache hit-rate shifts.
///
/// Controlled by `SIPHON_CASCADE_SPEC=1|0` (default `1` / enabled; set `0` for static A/B).
#[derive(Debug, Clone)]
pub(crate) struct CascadeSpecController {
    enabled: bool,
    seed_draft_overhead: f32,
    seed_marginal_cost: f32,
    t1_ms_ema: Option<f64>,
    draft_ms_ema: Option<f64>,
    marginal_ms_ema: Option<f64>,
    verify_samples: u64,
}

impl CascadeSpecController {
    const EMA_ALPHA: f64 = 0.20;
    const SPIKE_MULT: f64 = 3.0;

    #[must_use]
    pub(crate) fn new(seed_draft_overhead: f32, seed_marginal_cost: f32) -> Self {
        let enabled = !matches!(
            std::env::var("SIPHON_CASCADE_SPEC")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "FALSE" | "OFF")
        );
        Self {
            enabled,
            seed_draft_overhead,
            seed_marginal_cost,
            t1_ms_ema: None,
            draft_ms_ema: None,
            marginal_ms_ema: None,
            verify_samples: 0,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn new_with_enabled(
        enabled: bool,
        seed_draft_overhead: f32,
        seed_marginal_cost: f32,
    ) -> Self {
        Self {
            enabled,
            seed_draft_overhead,
            seed_marginal_cost,
            t1_ms_ema: None,
            draft_ms_ema: None,
            marginal_ms_ema: None,
            verify_samples: 0,
        }
    }

    pub(crate) fn observe_draft(&mut self, draft_ms: f64) {
        if !self.enabled || !draft_ms.is_finite() || draft_ms <= 0.0 {
            return;
        }
        self.draft_ms_ema = Some(match self.draft_ms_ema {
            None => draft_ms,
            Some(prev) if draft_ms > prev * Self::SPIKE_MULT => prev,
            Some(prev) => prev * (1.0 - Self::EMA_ALPHA) + draft_ms * Self::EMA_ALPHA,
        });
    }

    pub(crate) fn observe_verify(&mut self, verify_ms: f64, verify_len: usize) {
        if !self.enabled || !verify_ms.is_finite() || verify_ms <= 0.0 || verify_len == 0 {
            return;
        }
        if verify_len == 1 {
            self.t1_ms_ema = Some(match self.t1_ms_ema {
                None => verify_ms,
                Some(prev) if verify_ms > prev * Self::SPIKE_MULT => prev,
                Some(prev) => prev * (1.0 - Self::EMA_ALPHA) + verify_ms * Self::EMA_ALPHA,
            });
            self.verify_samples += 1;
            return;
        }
        let k = (verify_len - 1) as f64;
        let t1 = if let Some(v) = self.t1_ms_ema {
            v
        } else {
            // Bootstrap T=1 baseline from the first multi-token round using seed slope.
            let est = verify_ms / (1.0 + f64::from(self.seed_marginal_cost) * k);
            self.t1_ms_ema = Some(est);
            est
        };
        if verify_ms > t1 * (1.0 + f64::from(self.seed_marginal_cost) * k) * Self::SPIKE_MULT {
            return;
        }
        let slope_ms = ((verify_ms - t1) / k).clamp(0.04 * t1, 1.25 * t1);
        self.marginal_ms_ema = Some(match self.marginal_ms_ema {
            None => slope_ms,
            Some(prev) => prev * (1.0 - Self::EMA_ALPHA) + slope_ms * Self::EMA_ALPHA,
        });
        self.verify_samples += 1;
    }

    /// Returns `(draft_overhead_ratio, marginal_cost_ratio)` relative to `T=1` verify latency.
    #[must_use]
    pub(crate) fn effective_costs(&self) -> (f32, f32) {
        if !self.enabled || self.verify_samples < 2 {
            return (self.seed_draft_overhead, self.seed_marginal_cost);
        }
        let Some(t1) = self.t1_ms_ema.filter(|&v| v > 1e-6) else {
            return (self.seed_draft_overhead, self.seed_marginal_cost);
        };
        let draft_ratio = self.draft_ms_ema.map_or(self.seed_draft_overhead, |d| {
            ((d / t1) as f32).clamp(0.04, 0.65)
        });
        let marginal_ratio = self.marginal_ms_ema.map_or(self.seed_marginal_cost, |m| {
            ((m / t1) as f32).clamp(0.06, 0.90)
        });
        // Smooth blend toward online estimate over the first 6 rounds to avoid early noise.
        let w = ((self.verify_samples.min(6) as f32) / 6.0).clamp(0.0, 1.0);
        let eff_draft = self.seed_draft_overhead * (1.0 - w) + draft_ratio * w;
        let eff_marg = self.seed_marginal_cost * (1.0 - w) + marginal_ratio * w;
        (eff_draft, eff_marg)
    }
}

#[cfg(test)]
pub(crate) fn apply_dspark_metal_adaptive(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
) -> usize {
    apply_dspark_metal_adaptive_with_costs(d_out, base_bsz, max_draft, 0.14, 0.11)
}

#[cfg(test)]
pub(crate) fn apply_dspark_metal_adaptive_with_cost(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
    default_marginal_cost: f32,
) -> usize {
    apply_dspark_metal_adaptive_with_costs(d_out, base_bsz, max_draft, 0.14, default_marginal_cost)
}

/// Cost-calibrated Metal adaptive DSpark draft truncation allowing callers (such as
/// [`CascadeSpecController`]) to pass live measured `(draft_overhead, marginal_cost)` ratios
/// (`marginal_cost` still overridable via `SIPHON_METAL_MARGINAL_COST`).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn apply_dspark_metal_adaptive_with_costs(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
    draft_overhead_cost: f32,
    default_marginal_cost: f32,
) -> usize {
    const METAL_EXTEND_JOINT_PROB: f32 = 0.30;

    let marginal_cost = std::env::var("SIPHON_METAL_MARGINAL_COST")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_marginal_cost);

    let n = d_out.tokens.len().min(d_out.top1_probs.len());
    if n == 0 {
        return base_bsz.clamp(1, max_draft.max(1));
    }

    // When per-token verify cost is steep (`>= 0.20`, e.g. S=12 pair-LUT MoE), allow `best_k = 0`
    // (skipping speculative verify when slot 0 cannot clear break-even over sunk draft cost).
    let allow_zero = marginal_cost >= 0.20;
    let mut best_k = usize::from(!allow_zero);
    let mut best_rate = if allow_zero {
        1.0f32 / (1.0 + draft_overhead_cost)
    } else {
        0.0f32
    };
    let mut cum_prob = 1.0f32;
    let mut expected_toks = 1.0f32;
    let mut full_cum_prob = 1.0f32;

    for (i, &raw_p) in d_out.top1_probs.iter().enumerate().take(n) {
        let p = raw_p.clamp(0.0, 1.0);
        cum_prob *= p;
        expected_toks += cum_prob;
        let cost = 1.0 + draft_overhead_cost + marginal_cost * ((i + 1) as f32);
        let rate = expected_toks / cost;
        if (!allow_zero && i == 0) || rate > best_rate {
            best_rate = rate;
            best_k = i + 1;
        }
        if i + 1 == n {
            full_cum_prob = cum_prob;
        }
    }

    d_out.tokens.truncate(best_k);
    if !d_out.logits.is_empty() {
        d_out.logits.truncate(best_k);
    }
    if d_out.top1_probs.len() > best_k {
        d_out.top1_probs.truncate(best_k);
    }
    if d_out.top2_tokens.len() > best_k {
        d_out.top2_tokens.truncate(best_k);
    }
    if d_out.top2_probs.len() > best_k {
        d_out.top2_probs.truncate(best_k);
    }

    // Never shrink next draft width below `base_bsz` on Metal: drafting 5 slots vs 2 in DSpark
    // costs <0.2 ms (weight-bandwidth bound), while shrinking below `base_bsz` wastes multiple
    // rounds ramping back up when confidence recovers on the next token. Extend up to `tile8`
    // (`K = 7`, `T = 8` verify) when the full drafted block stays confident.
    let min_probe = base_bsz.max(1).min(max_draft.max(1));
    let cap = max_draft.clamp(1, DEFAULT_TILE8_MAX_DRAFT);
    if best_k < n {
        min_probe.min(cap)
    } else if full_cum_prob >= METAL_EXTEND_JOINT_PROB {
        (n + 1).min(cap).max(min_probe)
    } else {
        n.max(min_probe).min(cap)
    }
}

/// Cost-benefit draft truncation for Hybrid GPU+CPU DDR5 MoE mode where each extra verified token
/// streams additional unique missed experts from DDR5 (`~0.62×` of a plain `T=1` step).
///
/// Evaluates expected throughput `E[tokens](k) / (1 + overhead + marginal_cost * k)` for every
/// prefix `k in 0..=n` using DSpark's per-slot softmax `top1_probs` (`cum_prob = prod(p_0..p_{k-1})`)
/// and truncates `d_out` to the optimal `best_k` (including `0`, falling back to plain `T=1` when
/// even slot 0's confidence cannot clear the DDR5 break-even threshold).
///
/// Returns the recommended next-round draft block width `next_k` (`2..=max_draft`).
#[cfg(any(target_os = "linux", test))]
fn hybrid_token_marginal_cost_override() -> Option<f32> {
    static VAL: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("SIPHON_HYBRID_MARGINAL_COST")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
    })
}

#[cfg(test)]
pub(crate) fn apply_dspark_hybrid_adaptive(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
) -> usize {
    apply_dspark_hybrid_adaptive_with_costs(
        d_out,
        base_bsz,
        max_draft,
        HYBRID_DRAFT_OVERHEAD_COST,
        HYBRID_TOKEN_MARGINAL_COST,
    )
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn apply_dspark_hybrid_adaptive_with_costs(
    d_out: &mut DSparkDraftOutput,
    base_bsz: usize,
    max_draft: usize,
    draft_overhead_cost: f32,
    default_marginal_cost: f32,
) -> usize {
    let n = d_out.tokens.len().min(d_out.top1_probs.len());
    if n == 0 {
        return base_bsz.clamp(1, max_draft.max(1));
    }

    let marginal_cost = hybrid_token_marginal_cost_override().unwrap_or(default_marginal_cost);
    let mut best_k = 0usize;
    let mut best_rate = 1.0f32;
    let mut cum_prob = 1.0f32;
    let mut expected_toks = 1.0f32;
    let mut full_cum_prob = 1.0f32;

    for (i, &raw_p) in d_out.top1_probs.iter().enumerate().take(n) {
        let p = raw_p.clamp(0.0, 1.0);
        cum_prob *= p;
        expected_toks += cum_prob;
        let cost = 1.0 + draft_overhead_cost + marginal_cost * ((i + 1) as f32);
        let rate = expected_toks / cost;
        if rate > best_rate {
            best_rate = rate;
            best_k = i + 1;
        }
        if i + 1 == n {
            full_cum_prob = cum_prob;
        }
    }

    d_out.tokens.truncate(best_k);
    if !d_out.logits.is_empty() {
        d_out.logits.truncate(best_k);
    }
    if d_out.top1_probs.len() > best_k {
        d_out.top1_probs.truncate(best_k);
    }
    if d_out.top2_tokens.len() > best_k {
        d_out.top2_tokens.truncate(best_k);
    }
    if d_out.top2_probs.len() > best_k {
        d_out.top2_probs.truncate(best_k);
    }

    let min_probe = 2usize.min(base_bsz.max(1)).min(max_draft.max(1));
    let cap = base_bsz
        .max(DSPARK_ADAPTIVE_MAX_K)
        .min(max_draft.max(1))
        .min(DEFAULT_TILE8_MAX_DRAFT);
    if best_k == 0 {
        min_probe
    } else if best_k < n {
        (best_k + 1).min(base_bsz.max(1)).max(min_probe).min(cap)
    } else if full_cum_prob >= HYBRID_EXTEND_JOINT_PROB {
        (n + 1).min(cap).max(min_probe)
    } else {
        n.max(min_probe).min(cap)
    }
}

/// Active speculative decoding mode for [`Dsv41SpecSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dsv41SpecMode {
    /// No speculation (plain autoregressive baseline).
    #[default]
    None,
    /// Built-in DSpark drafter (`mtp.0..2`).
    DSpark,
    /// Built-in DSpark drafter with 100% lossless 2-branch confidence-pruned tree verification.
    DSparkTree,
    /// External zero-KV-cache DFly-2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`).
    DFly2,
    /// External DFlash-2 drafter attached via [`Dsv41Dflash2Bridge`].
    DFlash2,
    /// Standalone Prompt Lookup drafter (with dynamic `K = 16` exact-span bursts).
    PromptLookup,
    /// Hybrid DSpark + Prompt Lookup (`T_TILE=8` + dynamic `K = 16` exact-span bursts).
    DSparkWithLookup,
    /// Hybrid 2-branch DSpark Tree + Prompt Lookup (`T_TILE=8` + dynamic `K = 16` bursts).
    DSparkTreeWithLookup,
    /// Hybrid DFly-2 + Prompt Lookup (`T_TILE=8` + dynamic `K = 16` exact-span bursts).
    DFly2WithLookup,
}

impl Dsv41SpecMode {
    /// Returns `true` for any mode that uses the built-in DSpark drafter (`DSpark`,
    /// `DSparkWithLookup`, `DSparkTree`, or `DSparkTreeWithLookup`).
    #[must_use]
    pub const fn uses_dspark(self) -> bool {
        matches!(
            self,
            Self::DSpark | Self::DSparkWithLookup | Self::DSparkTree | Self::DSparkTreeWithLookup
        )
    }

    /// Returns `true` for 2-branch confidence-pruned DSpark tree modes.
    #[must_use]
    pub const fn uses_dspark_tree(self) -> bool {
        matches!(self, Self::DSparkTree | Self::DSparkTreeWithLookup)
    }

    /// Returns `true` for any mode that enables `PromptLookup`.
    #[must_use]
    pub const fn uses_lookup(self) -> bool {
        matches!(
            self,
            Self::PromptLookup
                | Self::DSparkWithLookup
                | Self::DSparkTreeWithLookup
                | Self::DFly2WithLookup
        )
    }
}

/// Cumulative speculative decoding statistics across a generation session.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dsv41SpecStats {
    pub rounds: usize,
    pub total_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub lookup_rounds: usize,
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    /// Number of PromptLookup rounds that escalated to a `> 7`-token dynamic exact-span burst.
    pub lookup_bursts: usize,
    /// Number of rounds where 2-branch DSpark tree verification attached an alternate branch.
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
}

impl Dsv41SpecStats {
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

/// Bridge trait connecting any `DFlash-2` drafter consuming `dflash_taps` into [`Dsv41SpecSession`].
pub trait Dsv41Dflash2Bridge {
    /// Draft block geometry (`block_size`, `num_draft_tokens`, `selector_top_k`).
    fn spec(&self) -> Dflash2Spec;
    /// Backbone layer IDs to tap during prefill and verify.
    fn tap_layer_ids(&self) -> &[usize];
    /// Resets any internal drafter state for a new sequence.
    fn reset(&mut self);
    /// Observes accepted target tap activations (`[n_taps][n_accepted * hidden_size]`).
    fn observe_accepted_taps(
        &mut self,
        taps: &[Vec<f32>],
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()>;
    /// Proposes draft tokens from `anchor_tok` at `anchor_pos`.
    fn propose_draft(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep>;
    /// Optional per-slot top-K candidate IDs (`[n_slots * top_k]`) for coupled stochastic verify.
    fn last_cand_ids(&self) -> Option<&[u32]> {
        None
    }
}

/// Lossless coupled rejection sampling verification for full-vocab draft logits (DSpark / DFly-2)
/// or deterministic drafts (`draft_logits = None`, e.g., Prompt Lookup).
#[must_use]
pub fn verify_full_vocab_coupled(
    target_logits: &[f32],
    vocab: usize,
    draft_tokens: &[u32],
    draft_logits: Option<&[Vec<f32>]>,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> Dflash2VerifyOutcome {
    let k = draft_tokens.len();
    if sampling.temperature <= 0.0 {
        let mut target_argmax = Vec::with_capacity(k + 1);
        for i in 0..=k {
            target_argmax.push(argmax_f32(&target_logits[i * vocab..(i + 1) * vocab]));
        }
        return verify_dflash2_greedy(draft_tokens, &target_argmax);
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for (e, &cand) in draft_tokens.iter().enumerate() {
        let p = softmax_with_sampling(&target_logits[e * vocab..(e + 1) * vocab], sampling);
        let q_opt = draft_logits.map(|dl| softmax_with_sampling(&dl[e], sampling));
        let d = cand as usize;
        let p_d = p[d];
        let q_d = q_opt.as_ref().map_or(1.0f32, |q| q[d]).max(1e-30);
        let accept_prob = (p_d / q_d).min(1.0);
        if splitmix64_f32(rng) < accept_prob {
            emitted.push(cand);
            accepted += 1;
        } else {
            // Sample from residual max(0, p - q) normalized.
            let mut resid = vec![0.0f32; vocab];
            let mut sum = 0.0f32;
            if let Some(ref q) = q_opt {
                for v in 0..vocab {
                    let r = (p[v] - q[v]).max(0.0);
                    resid[v] = r;
                    sum += r;
                }
            } else {
                for v in 0..vocab {
                    let qv = if v == d { 1.0 } else { 0.0 };
                    let r = (p[v] - qv).max(0.0);
                    resid[v] = r;
                    sum += r;
                }
            }
            let dist = if sum > 1e-12 {
                let inv = 1.0 / sum;
                for r in &mut resid {
                    *r *= inv;
                }
                &resid
            } else {
                &p
            };
            let u = splitmix64_f32(rng);
            let mut cdf = 0.0f32;
            let mut corr = (vocab - 1) as u32;
            for (v, &prob) in dist.iter().enumerate() {
                cdf += prob;
                if u < cdf {
                    corr = v as u32;
                    break;
                }
            }
            emitted.push(corr);
            break;
        }
    }
    if accepted == k {
        let bonus = sample_logits_host(&target_logits[k * vocab..(k + 1) * vocab], sampling, rng);
        emitted.push(bonus);
    }

    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: k,
        committed_tokens: accepted + 1,
    }
}

/// Unified speculative decoding session orchestrating target verification, cache rollback,
/// DSpark, DFly-2, DFlash-2, and Prompt Lookup.
pub struct Dsv41SpecSession {
    engine: Arc<Dsv41CpuEngine>,
    state: Dsv41State,
    stage0_client: Option<Dsv41Stage0Client>,
    pipespec_enabled: bool,
    has_pending_pipespec: bool,
    history: Vec<u32>,
    mode: Dsv41SpecMode,
    dspark: Option<(DSparkDrafter, DSparkState)>,
    dfly2: Option<Dfly2Drafter>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: PromptLookup,
    lookup_burst_max_draft: usize,
    sampling: SamplingParams,
    verify_policy: Dsv41VerifyPolicy,
    rng: u64,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    anchor_tok: Option<u32>,
    /// Last accepted target main_hidden row (`[n_targets * dim]`) for DSpark drafting.
    last_dspark_main_hidden: Vec<f32>,
    stats: Dsv41SpecStats,
}

/// Alias exported alongside [`Dsv41SpecSession`].
pub type Dsv41SpecRunner = Dsv41SpecSession;

impl Dsv41SpecSession {
    /// Creates a new speculative session in `mode` with default greedy sampling and
    /// [`Dsv41VerifyPolicy::Exact`].
    pub fn new(engine: Arc<Dsv41CpuEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let lookup_enabled = mode.uses_lookup();
        let dspark = if mode.uses_dspark() {
            let dr = DSparkDrafter::new(Arc::clone(engine.weights()))?;
            let st = dr.new_state();
            Some((dr, st))
        } else {
            None
        };
        let dspark_next_k = engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        Ok(Self {
            engine,
            state,
            stage0_client: None,
            pipespec_enabled: dsv41_pipespec_env_enabled(),
            has_pending_pipespec: false,
            history: Vec::new(),
            mode,
            dspark,
            dfly2: None,
            dflash2: None,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT),
            lookup_burst_max_draft: PROMPT_LOOKUP_BURST_MAX_DRAFT,
            sampling: SamplingParams::default(),
            verify_policy: Dsv41VerifyPolicy::Exact,
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            dspark_next_k,
            anchor_tok: None,
            last_dspark_main_hidden: Vec::new(),
            stats: Dsv41SpecStats::default(),
        })
    }

    /// Attaches a remote Stage-0 TCP client ([`Dsv41Stage0Client`]) for 2-host pipeline-parallel
    /// execution (Host A = Stage 0 `[0..cut)` + NVMe Engram, Host B = local Stage 1 `[cut..N)` +
    /// `lm_head` + `DSpark` / `DFly-2` / `DFlash-2` / `PromptLookup`).
    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let w = self.engine.weights();
        let cfg = &w.config;
        ensure!(
            info.stage_start == 0 && info.stage_end == w.stage_start,
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            w.stage_start,
            w.stage_end
        );
        ensure!(
            w.stage_end == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            w.stage_end
        );
        ensure!(
            info.hc_mult == cfg.hc_mult && info.hidden_size == cfg.hidden_size,
            "remote stage0 geometry (hc_mult={}, hidden_size={}) != local (hc_mult={}, hidden_size={})",
            info.hc_mult,
            info.hidden_size,
            cfg.hc_mult,
            cfg.hidden_size
        );
        self.stage0_client = Some(client);
        Ok(self)
    }

    /// Mutable reference to the attached remote Stage-0 client, if any.
    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.stage0_client.as_mut()
    }

    /// Returns whether asynchronous 2-stage `PipeSpec` pipeline overlap is enabled.
    #[must_use]
    pub const fn pipespec_enabled(&self) -> bool {
        self.pipespec_enabled
    }

    /// Enables or disables asynchronous 2-stage `PipeSpec` pipeline overlap on Remote-PP rounds.
    pub const fn set_pipespec_enabled(&mut self, enabled: bool) {
        self.pipespec_enabled = enabled;
    }

    /// Builder configuring asynchronous 2-stage `PipeSpec` pipeline overlap.
    #[must_use]
    pub const fn with_pipespec(mut self, enabled: bool) -> Self {
        self.pipespec_enabled = enabled;
        self
    }

    /// Attaches a [`Dfly2Drafter`] (required for [`Dsv41SpecMode::DFly2`] / `DFly2WithLookup`).
    #[must_use]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
            self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
        }
        self.dfly2 = Some(drafter);
        self
    }

    /// Attaches a [`Dsv41Dflash2Bridge`] (required for [`Dsv41SpecMode::DFlash2`]).
    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.dflash2 = Some(bridge);
        self
    }

    /// Sets sampling parameters and PRNG seed.
    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    /// Builder configuring the opt-in verification acceptance policy (default [`Dsv41VerifyPolicy::Exact`]).
    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.verify_policy = policy;
        self
    }

    /// Sets the active verification acceptance policy (`Exact` or opt-in `Relaxed`).
    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.verify_policy = policy;
    }

    /// Returns the active verification acceptance policy.
    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.verify_policy
    }

    /// Configures the dynamic exact-span `PromptLookup` burst cap (clamped to `7..=24`, default `16`).
    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.lookup_burst_max_draft =
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT);
    }

    /// Returns the configured dynamic exact-span `PromptLookup` burst cap.
    #[must_use]
    pub const fn lookup_burst_max_draft(&self) -> usize {
        self.lookup_burst_max_draft
    }

    /// Enables adaptive DSpark confidence-head early truncation (`sigmoid(conf[i]) >= thresh`).
    #[must_use]
    pub fn with_adaptive_conf_threshold(mut self, threshold: Option<f32>) -> Self {
        self.adaptive_conf_threshold = threshold;
        self
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn target_state(&self) -> &Dsv41State {
        &self.state
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    /// Switches speculative decoding mode without reloading weights, resetting sequence state.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if mode.uses_dspark() && self.dspark.is_none() {
            let dr = DSparkDrafter::new(Arc::clone(self.engine.weights()))?;
            let st = dr.new_state();
            self.dspark = Some((dr, st));
        }
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            ensure!(
                self.dfly2.is_some(),
                "mode {mode:?} requires an attached DFly-2 drafter"
            );
        }
        let lookup_enabled = mode.uses_lookup();
        self.mode = mode;
        self.lookup = PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT);
        self.reset()
    }

    /// Resets target state (including remote Stage 0 if attached), drafter state, lookup index,
    /// and stats for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.state.reset();
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
            client.reset_pipespec_stats();
        }
        self.has_pending_pipespec = false;
        self.history.clear();
        if let Some((_, ref mut st)) = self.dspark {
            st.reset();
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset();
        self.dspark_next_k = self
            .engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.anchor_tok = None;
        self.last_dspark_main_hidden.clear();
        self.stats = Dsv41SpecStats::default();
        Ok(())
    }

    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        record_decode_timing: bool,
        pipespec_prefetch: Option<(&[u32], usize, bool)>,
    ) -> Result<Dsv41StageOutput> {
        if let Some(ref mut client) = self.stage0_client {
            let t_s0 = Instant::now();
            let boundary =
                if self.pipespec_enabled && record_decode_timing && self.has_pending_pipespec {
                    self.has_pending_pipespec = false;
                    let (b, was_hit) = client.consume_or_forward_tokens(
                        tokens,
                        start_pos,
                        opts.record_rollback_snapshot,
                    )?;
                    if was_hit {
                        self.stats.pipespec_hits += 1;
                    }
                    b
                } else {
                    self.has_pending_pipespec = false;
                    client.forward_tokens(tokens, start_pos, opts.record_rollback_snapshot)?
                };
            let s0_ms = t_s0.elapsed().as_secs_f64() * 1e3;
            if self.pipespec_enabled
                && record_decode_timing
                && let Some((pred_tokens, next_pos, pred_record_rollback)) = pipespec_prefetch
            {
                client.submit_spec_prefetch(pred_tokens, next_pos, pred_record_rollback)?;
                self.stats.pipespec_submitted += 1;
                self.has_pending_pipespec = true;
            }
            let t_s1 = Instant::now();
            let out = self.engine.forward_stage(
                &mut self.state,
                Some(tokens),
                Some(&boundary),
                start_pos,
                opts,
            )?;
            let s1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
            if record_decode_timing {
                self.stats.stage0_net_ms += s0_ms;
                self.stats.stage1_ms += s1_ms;
                self.stats.verify_ms += s0_ms + s1_ms;
            }
            Ok(out)
        } else {
            let t_v = Instant::now();
            let out = self
                .engine
                .forward_tokens(&mut self.state, tokens, start_pos, opts)?;
            if record_decode_timing {
                self.stats.verify_ms += t_v.elapsed().as_secs_f64() * 1e3;
            }
            Ok(out)
        }
    }

    fn rollback_target(&mut self, new_len: usize) -> Result<()> {
        let needs_rollback = new_len < self.state.seq_len;
        self.state.rollback_to(new_len)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_len)?;
            self.has_pending_pipespec = false;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.stats.stage0_net_ms += rb_ms;
            self.stats.verify_ms += rb_ms;
        }
        Ok(())
    }

    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        let capture_dspark_hidden = self.dspark.is_some();
        let dflash_tap_layers = self
            .dflash2
            .as_ref()
            .map(|b| b.tap_layer_ids().to_vec())
            .unwrap_or_default();
        let capture_dfly2_target_layers = self
            .dfly2
            .as_ref()
            .map(|d| d.config().target_index_layers.clone())
            .unwrap_or_default();
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden,
            dflash_tap_layers,
            capture_dfly2_target_layers,
            record_rollback_snapshot: record_rollback,
        }
    }

    /// Prefills `prompt`, seeds active drafters/lookup, and returns the first generated token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        self.reset()?;
        let opts = self.capture_opts(false, false);
        let out = self.forward_target(prompt, 0, &opts, false, None)?;
        let logits = out
            .logits
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
        let first_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);

        if let Some((ref drafter, ref mut st)) = self.dspark {
            let mh = out
                .dspark_main_hidden
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing dspark_main_hidden"))?;
            drafter.seed_prefill(st, mh, prompt.len())?;
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            self.last_dspark_main_hidden = mh[(prompt.len() - 1) * row_dim..].to_vec();
        }
        if let Some(ref mut bridge) = self.dflash2 {
            bridge.observe_accepted_taps(&out.dflash_taps, prompt.len(), 0)?;
        }

        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        self.history.extend_from_slice(prompt);
        self.history.push(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    /// Runs one decode round (plain or speculative) and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 speculative modes cleanly with unified verification and rollback"
    )]
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        let anchor_tok = self
            .anchor_tok
            .ok_or_else(|| anyhow::anyhow!("step_round called before prefill"))?;
        if max_remaining == 0 {
            return Ok(Vec::new());
        }
        let start_pos = self.state.seq_len;
        let vocab = self.engine.config().vocab_size;

        // 1. Plain single-token decode (or when only 1 token remains).
        if self.mode == Dsv41SpecMode::None || max_remaining == 1 {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts, true, None)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            if let Some((ref drafter, ref mut st)) = self.dspark
                && let Some(ref mh) = out.dspark_main_hidden
            {
                drafter.commit_accepted(st, mh, 1, start_pos)?;
                self.last_dspark_main_hidden.clone_from(mh);
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&out.dflash_taps, 1, start_pos)?;
            }
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        // 2. Propose draft tokens according to active mode (`T_TILE=8`, with dynamic `K = 16`
        //    exact-span `PromptLookup` bursts and confidence-pruned 2-branch `DSparkTree`).
        let t_draft = Instant::now();
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup_burst_max_draft);
        let is_greedy = self.sampling.temperature <= 0.0;
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut dflash_step: Option<Dflash2DraftStep> = None;
        let mut tree_branch: Option<DSparkTreeBranch> = None;
        let mut dspark_pred_b: Option<u32> = None;
        let mut used_lookup = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let lk = self
                    .lookup
                    .draft_burst_with_meta(None, tile8_cap, burst_cap);
                if !lk.is_empty() {
                    draft_tokens = lk.tokens;
                    used_lookup = true;
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = self.mode.uses_lookup();
                let initial_lk = if with_lookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let base_bsz = self.engine.config().dspark_block_size;
                    let tree_max_primary = if self.mode.uses_dspark_tree() {
                        tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                    } else {
                        tile8_cap
                    };
                    let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                    let want_pipespec_bonus = self.pipespec_enabled
                        && self.stage0_client.is_some()
                        && is_greedy
                        && self.verify_policy == Dsv41VerifyPolicy::Exact
                        && max_remaining > req_k + 1;
                    let draft_k = if want_pipespec_bonus {
                        (req_k + 1).min(DEFAULT_TILE8_MAX_DRAFT)
                    } else {
                        req_k
                    };
                    let (drafter, st) = self
                        .dspark
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("DSpark drafter not initialized"))?;
                    let mut d_out = drafter.draft_block_with_len(
                        st,
                        anchor_tok,
                        &self.last_dspark_main_hidden,
                        start_pos - 1,
                        draft_k,
                        self.sampling.temperature,
                        self.adaptive_conf_threshold,
                        &mut self.rng,
                    )?;
                    if want_pipespec_bonus {
                        dspark_pred_b = extract_high_conf_dspark_pred_b(&mut d_out, req_k);
                    }
                    self.dspark_next_k = apply_dspark_adaptive_tile8(
                        &mut d_out,
                        base_bsz,
                        tree_max_primary,
                        DSPARK_ADAPTIVE_STOP_PROB,
                        DSPARK_ADAPTIVE_EXTEND_PROB,
                    );
                    if d_out.tokens.len() < req_k {
                        dspark_pred_b = None;
                    }
                    if with_lookup {
                        let (toks, logits, lk_used) = resolve_hybrid_lookup_and_neural_with_burst(
                            &self.lookup,
                            &initial_lk,
                            &d_out.tokens,
                            Some(&d_out.logits),
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        );
                        draft_tokens = toks;
                        draft_logits = logits;
                        used_lookup = lk_used;
                    } else {
                        let take = d_out.tokens.len().min(tree_max_primary);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        draft_logits = Some(d_out.logits[..take].to_vec());
                    }
                    if self.mode.uses_dspark_tree() && !used_lookup && is_greedy {
                        tree_branch = select_dspark_tree_branch(&d_out, draft_tokens.len());
                    }
                }
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let initial_lk = if self.mode == Dsv41SpecMode::DFly2WithLookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if self.mode == Dsv41SpecMode::DFly2WithLookup
                    && should_use_lookup_direct(&initial_lk, tile8_cap)
                {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let drafter = self
                        .dfly2
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("DFly-2 drafter not attached"))?;
                    let target_st = self.engine.build_dfly2_target_state(
                        &self.state,
                        &drafter.config().target_kv_layers,
                        &drafter.config().target_index_layers,
                    )?;
                    let d_out = drafter.draft_block(
                        anchor_tok,
                        &target_st.last_final_norm_hidden,
                        &target_st.layer_contexts,
                        start_pos,
                        self.sampling.temperature,
                        &mut self.rng,
                    )?;
                    if self.mode == Dsv41SpecMode::DFly2WithLookup {
                        let (toks, logits, lk_used) = resolve_hybrid_lookup_and_neural_with_burst(
                            &self.lookup,
                            &initial_lk,
                            &d_out.tokens,
                            Some(&d_out.logits),
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        );
                        draft_tokens = toks;
                        draft_logits = logits;
                        used_lookup = lk_used;
                    } else {
                        let take = d_out.tokens.len().min(tile8_cap);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        draft_logits = Some(d_out.logits[..take].to_vec());
                    }
                }
            }
            Dsv41SpecMode::DFlash2 => {
                let dflash_cap = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step =
                    bridge.propose_draft(anchor_tok, start_pos, &self.sampling, &mut self.rng)?;
                if step.draft_tokens.len() > dflash_cap {
                    step.draft_tokens.truncate(dflash_cap);
                    step.proposal_q_rows.truncate(dflash_cap);
                }
                draft_tokens.clone_from(&step.draft_tokens);
                dflash_step = Some(step);
            }
        }
        self.stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1e3;

        // If no draft tokens were proposed (e.g. standalone PromptLookup miss), run plain 1-token step.
        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts, true, None)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        // 3. Target multi-token verify forward pass with lossless rollback recording.
        let mut verify_ids = Vec::with_capacity(draft_tokens.len() + 1);
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let pipespec_pred = if self.pipespec_enabled && self.stage0_client.is_some() {
            predict_pipespec_next_tokens(
                &self.history,
                &verify_ids,
                self.mode,
                max_remaining.saturating_sub(verify_ids.len()),
                self.lookup_burst_max_draft,
                if used_lookup { None } else { dspark_pred_b },
            )
        } else {
            None
        };
        let pipespec_arg = pipespec_pred
            .as_deref()
            .map(|toks| (toks, start_pos + verify_ids.len(), true));
        let opts = self.capture_opts(true, true);
        let out = self.forward_target(&verify_ids, start_pos, &opts, true, pipespec_arg)?;
        let verify_logits = out.logits.as_ref().expect("full verify logits");

        // 4. Verification (default Exact lossless, or opt-in Relaxed typical-acceptance).
        let mut outcome = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { alpha, min_prob } => {
                let drafts = dflash_step
                    .as_ref()
                    .map_or(draft_tokens.as_slice(), |s| s.draft_tokens.as_slice());
                verify_relaxed_acceptance(
                    verify_logits,
                    vocab,
                    drafts,
                    alpha,
                    min_prob,
                    &self.sampling,
                    &mut self.rng,
                )
            }
            Dsv41VerifyPolicy::Exact => {
                if let Some(ref step) = dflash_step {
                    let bridge = self.dflash2.as_ref().expect("dflash2 bridge");
                    if self.sampling.temperature <= 0.0 {
                        let mut target_argmax = Vec::with_capacity(step.draft_tokens.len() + 1);
                        for i in 0..=step.draft_tokens.len() {
                            target_argmax
                                .push(argmax_f32(&verify_logits[i * vocab..(i + 1) * vocab]));
                        }
                        verify_dflash2_greedy(&step.draft_tokens, &target_argmax)
                    } else if let Some(cand_ids) = bridge.last_cand_ids() {
                        verify_dflash2_stochastic(
                            verify_logits,
                            cand_ids,
                            &step.draft_tokens,
                            &step.proposal_q_rows,
                            vocab,
                            bridge.spec().selector_top_k,
                            &self.sampling,
                            &mut self.rng,
                        )
                    } else {
                        verify_full_vocab_coupled(
                            verify_logits,
                            vocab,
                            &step.draft_tokens,
                            None,
                            &self.sampling,
                            &mut self.rng,
                        )
                    }
                } else {
                    verify_full_vocab_coupled(
                        verify_logits,
                        vocab,
                        &draft_tokens,
                        draft_logits.as_deref(),
                        &self.sampling,
                        &mut self.rng,
                    )
                }
            }
        };

        // 5. Roll back target KV / Compressor / SWA / Engram / DFly-2 state to `start_pos + committed_tokens`.
        let committed = outcome.committed_tokens;
        self.rollback_target(start_pos + committed)?;

        // 5b. 2-branch DSparkTree lossless alternate-branch resolution (CPU exact isolated path):
        //     if primary chain rejected at `branch.slot` and target chose `branch.alt_token`,
        //     advance `alt_token` at `start_pos + branch.slot + 1` to emit `[..., alt, bonus_alt]`.
        let mut alt_dspark_mh: Option<Vec<f32>> = None;
        if let Some(branch) = tree_branch {
            self.stats.tree_branches += 1;
            if outcome.accepted_drafts == branch.slot
                && outcome.emitted.get(branch.slot) == Some(&branch.alt_token)
                && outcome.emitted.len() < max_remaining
            {
                let alt_pos = start_pos + branch.slot + 1;
                let alt_opts = self.capture_opts(false, false);
                let alt_out =
                    self.forward_target(&[branch.alt_token], alt_pos, &alt_opts, true, None)?;
                let alt_logits = alt_out.logits.as_ref().expect("alt bonus logits");
                let bonus_alt = sample_logits_host(alt_logits, &self.sampling, &mut self.rng);
                outcome.emitted.push(bonus_alt);
                outcome.accepted_drafts += 1;
                outcome.committed_tokens += 1;
                alt_dspark_mh = alt_out.dspark_main_hidden;
                self.stats.tree_hits += 1;
            }
        }

        // 6. Update drafters & lookup with the exact accepted prefix.
        if let Some((ref drafter, ref mut st)) = self.dspark
            && let Some(ref mh) = out.dspark_main_hidden
        {
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            drafter.commit_accepted(st, &mh[..committed * row_dim], committed, start_pos)?;
            if let Some(ref alt_mh) = alt_dspark_mh {
                drafter.commit_accepted(st, &alt_mh[..row_dim], 1, start_pos + committed)?;
                self.last_dspark_main_hidden = alt_mh[..row_dim].to_vec();
            } else {
                self.last_dspark_main_hidden =
                    mh[(committed - 1) * row_dim..committed * row_dim].to_vec();
            }
        }
        if let Some(ref mut bridge) = self.dflash2 {
            let d = self.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = out
                .dflash_taps
                .iter()
                .map(|t| t[..committed * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed, start_pos)?;
            self.stats.dflash2_stats.record(&outcome);
        }

        if used_lookup {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
            if outcome.proposed_drafts > tile8_cap {
                self.stats.lookup_bursts += 1;
            }
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);
        self.history.extend_from_slice(&outcome.emitted);

        self.anchor_tok = outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += outcome.proposed_drafts;
        self.stats.accepted += outcome.accepted_drafts;
        self.stats.total_tokens += outcome.emitted.len();

        Ok(outcome.emitted)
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
