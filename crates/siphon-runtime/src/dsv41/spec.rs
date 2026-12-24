//! DeepSeek-V4.1-Flash speculative decoding adapters built on the unified
//! [`crate::spec_session::SpecSession`] engine (Plain, DSpark, DFly-2, DFlash-2, standalone
//! Prompt Lookup, and hybrid `DSparkWithLookup` / `DFly2WithLookup` modes).

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, ensure};
use siphon::SamplingParams;

use crate::{
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec},
    dsv41::{
        cpu::{Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41StageOutput, Dsv41State},
        dfly2::Dfly2Drafter,
        dspark::{DSparkDraftOutput, DSparkDrafter, DSparkState},
        pp_net::Dsv41Stage0Client,
    },
    prompt_lookup::{
        DEFAULT_TILE8_MAX_DRAFT, MAX_LOOKUP_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT,
        PROMPT_LOOKUP_BURST_MIN_NGRAM, PromptLookupDraft,
    },
    spec_session::{
        AltBranchCommit, DraftLogits, DraftProposal, DraftSource, Drafter, LookupDrafter,
        SpecRoundOutcome, SpecSession, VerifyOutput, VerifyTarget, select_tree_branch_adaptive,
        select_tree_branch_with_thresholds,
    },
};

pub use crate::spec_session::{
    CascadeSpecController, HYBRID_EXACT_SPAN_DIRECT_MIN_LEN, SpecSessionStats as Dsv41SpecStats,
    TREE_MAX_TOP1_PROB as DSPARK_TREE_MAX_TOP1_PROB,
    TREE_MIN_TOP2_PROB as DSPARK_TREE_MIN_TOP2_PROB, TreeBranch as DSparkTreeBranch,
    VerifyPolicy as Dsv41VerifyPolicy, resolve_hybrid_lookup_and_neural_with_burst,
    should_use_lookup_direct, verify_full_vocab_coupled, verify_relaxed_acceptance,
};

/// Default early-stop top-1 softmax probability for adaptive `T_TILE=8` DSpark drafting.
pub const DSPARK_ADAPTIVE_STOP_PROB: f32 = 0.35;
/// Default high-confidence top-1 softmax probability to extend DSpark up to `K=6` (`> 0.85`).
pub const DSPARK_ADAPTIVE_EXTEND_PROB: f32 = 0.85;
/// Maximum adaptive DSpark draft length inside a `T_TILE=8` verification tile (`K = 6`).
pub const DSPARK_ADAPTIVE_MAX_K: usize = 6;
/// Estimated marginal cost of verifying one extra speculative draft token in Hybrid GPU+CPU DDR5
/// MoE mode, expressed as a fraction of a plain `T=1` decode step.
pub const HYBRID_TOKEN_MARGINAL_COST: f32 = 0.38;
/// Small DSpark draft + calibration margin relative to a plain `T=1` hybrid decode step.
pub const HYBRID_DRAFT_OVERHEAD_COST: f32 = 0.08;
/// Minimum cumulative joint probability across an entire DSpark block before extending `next_k`
/// in Hybrid GPU+CPU DDR5 MoE mode.
pub const HYBRID_EXTEND_JOINT_PROB: f32 = 0.78;
/// Minimum `PromptLookup` match length in Hybrid GPU+CPU DDR5 MoE mode.
pub const HYBRID_LOOKUP_MIN_LEN: usize = 3;
/// Opt-in environment variable enabling asynchronous 2-stage `PipeSpec` pipeline overlap.
pub const ENV_DSV41_PIPESPEC: &str = "SIPHON_DSV41_PIPESPEC";
/// Minimum per-slot top-1 softmax probability across verified DSpark slots for `PipeSpec`.
pub const DSPARK_PIPESPEC_MIN_DRAFT_PROB: f32 = 0.70;
/// Minimum top-1 softmax probability for DSpark's extra lookahead bonus slot `K` (`pred_b`).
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
        if best.is_none_or(|(best_m, _)| matched > best_m) {
            best = Some((matched, p));
            if matched == MAX_CTX_SCAN {
                break;
            }
        }
    }
    best
}

/// Extracts a high-confidence lookahead bonus token `pred_b` from slot `verify_k` of an over-drafted
/// `DSparkDraftOutput` (`d_out.tokens.len() > verify_k`), then truncates `d_out` back to `verify_k`.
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
    truncate_dspark_output(d_out, verify_k);
    pred_b
}

fn truncate_dspark_output(d_out: &mut DSparkDraftOutput, keep: usize) {
    if d_out.tokens.len() > keep {
        d_out.tokens.truncate(keep);
    }
    if d_out.logits.len() > keep {
        d_out.logits.truncate(keep);
    }
    if d_out.confidence.len() > keep {
        d_out.confidence.truncate(keep);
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
}

/// Predicts the exact next-round Stage-0 input token batch `[pred_b, pred_d0..]` for asynchronous
/// `PipeSpec` prefetching right after Stage 0 returns round `t`'s boundary.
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

/// Picks the single lowest-margin uncertain DSpark slot (`top1_prob < 0.70 && top2_prob >= 0.15`).
#[must_use]
pub fn select_dspark_tree_branch(
    d_out: &DSparkDraftOutput,
    max_slots: usize,
) -> Option<DSparkTreeBranch> {
    select_tree_branch_with_thresholds(
        &d_out.tokens,
        &d_out.top1_probs,
        &d_out.top2_tokens,
        &d_out.top2_probs,
        max_slots,
        DSPARK_TREE_MAX_TOP1_PROB,
        DSPARK_TREE_MIN_TOP2_PROB,
    )
}

/// Adaptive DSpark tree branch selector delegating to [`select_tree_branch_adaptive`].
#[must_use]
pub fn select_dspark_tree_branch_adaptive(
    d_out: &DSparkDraftOutput,
    max_slots: usize,
    cheap_extra_slot: bool,
) -> Option<DSparkTreeBranch> {
    select_tree_branch_adaptive(
        &d_out.tokens,
        &d_out.top1_probs,
        &d_out.top2_tokens,
        &d_out.top2_probs,
        max_slots,
        cheap_extra_slot,
    )
}

#[cfg(test)]
#[must_use]
pub(crate) fn resolve_hybrid_lookup_and_neural(
    lookup: &crate::prompt_lookup::PromptLookup,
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

/// Applies confidence-gated adaptive truncation (`top1_probs[s] < stop_prob`) to a DSpark draft.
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
    truncate_dspark_output(d_out, keep);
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

/// Cost-calibrated Metal adaptive DSpark draft truncation.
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

    truncate_dspark_output(d_out, best_k);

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

    truncate_dspark_output(d_out, best_k);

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
    #[must_use]
    pub const fn uses_dspark(self) -> bool {
        matches!(
            self,
            Self::DSpark | Self::DSparkWithLookup | Self::DSparkTree | Self::DSparkTreeWithLookup
        )
    }

    #[must_use]
    pub const fn uses_dspark_tree(self) -> bool {
        matches!(self, Self::DSparkTree | Self::DSparkTreeWithLookup)
    }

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

/// Bridge trait connecting any `DFlash-2` drafter consuming `dflash_taps` into [`Dsv41SpecSession`].
pub trait Dsv41Dflash2Bridge {
    fn spec(&self) -> Dflash2Spec;
    fn tap_layer_ids(&self) -> &[usize];
    fn reset(&mut self);
    fn observe_accepted_taps(
        &mut self,
        taps: &[Vec<f32>],
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()>;
    fn propose_draft(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep>;
    fn last_cand_ids(&self) -> Option<&[u32]> {
        None
    }
}

// ---------------------------------------------------------------------------
// CPU VerifyTarget + Drafter Adapters for SpecSession
// ---------------------------------------------------------------------------

struct Dsv41CpuTarget {
    engine: Arc<Dsv41CpuEngine>,
    state: Dsv41State,
    stage0_client: Option<Dsv41Stage0Client>,
    pipespec_enabled: bool,
    has_pending_pipespec: bool,
    capture_dspark: bool,
    dflash_tap_layers: Vec<usize>,
    dfly2_target_layers: Vec<usize>,
    last_stage_out: Option<Dsv41StageOutput>,
    last_alt_dspark_mh: Option<Vec<f32>>,
    pending_stage0_ms: f64,
    pending_stage1_ms: f64,
    pending_rb_verify_ms: f64,
    pending_pipespec_sub: u64,
    pending_pipespec_hits: u64,
}

impl Dsv41CpuTarget {
    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden: self.capture_dspark,
            dflash_tap_layers: self.dflash_tap_layers.clone(),
            capture_dfly2_target_layers: self.dfly2_target_layers.clone(),
            record_rollback_snapshot: record_rollback,
        }
    }

    fn forward_internal(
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
                        self.pending_pipespec_hits += 1;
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
                self.pending_pipespec_sub += 1;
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
                self.pending_stage0_ms += s0_ms;
                self.pending_stage1_ms += s1_ms;
            }
            Ok(out)
        } else {
            self.engine
                .forward_tokens(&mut self.state, tokens, start_pos, opts)
        }
    }
}

impl VerifyTarget for Dsv41CpuTarget {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }

    fn current_pos(&self) -> usize {
        self.state.seq_len
    }

    fn reset_target(&mut self) -> Result<()> {
        self.state.reset();
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
            client.reset_pipespec_stats();
        }
        self.has_pending_pipespec = false;
        self.last_stage_out = None;
        self.last_alt_dspark_mh = None;
        self.pending_stage0_ms = 0.0;
        self.pending_stage1_ms = 0.0;
        self.pending_rb_verify_ms = 0.0;
        self.pending_pipespec_sub = 0;
        self.pending_pipespec_hits = 0;
        Ok(())
    }

    fn prefill_target(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        let opts = self.capture_opts(false, false);
        let mut out = self.forward_internal(prompt, 0, &opts, false, None)?;
        let logits = out
            .logits
            .take()
            .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
        self.last_stage_out = Some(out);
        let vo = VerifyOutput::from_logits(logits, self.engine.config().vocab_size);
        vo.sample_row(0, sampling, rng)
    }

    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        _greedy: bool,
    ) -> Result<VerifyOutput> {
        let opts = self.capture_opts(false, false);
        let mut out = self.forward_internal(&[token], start_pos, &opts, true, None)?;
        let logits = out
            .logits
            .take()
            .ok_or_else(|| anyhow::anyhow!("forward_single missing logits"))?;
        if self.last_stage_out.is_some() {
            // Two-pass alt-branch call: preserve primary `last_stage_out` and stash alt taps.
            self.last_alt_dspark_mh = out.dspark_main_hidden;
        } else {
            self.last_stage_out = Some(out);
        }
        Ok(VerifyOutput::from_logits(
            logits,
            self.engine.config().vocab_size,
        ))
    }

    fn forward_verify(
        &mut self,
        verify_tokens: &[u32],
        start_pos: usize,
        _want_logits: bool,
        _single_pass_tree_slot: Option<usize>,
        pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput> {
        self.last_stage_out = None;
        self.last_alt_dspark_mh = None;
        let opts = self.capture_opts(true, true);
        let ps = pipespec_pred.map(|(t, pos)| (t, pos, true));
        let mut out = self.forward_internal(verify_tokens, start_pos, &opts, true, ps)?;
        let logits = out
            .logits
            .take()
            .ok_or_else(|| anyhow::anyhow!("forward_verify missing full logits"))?;
        self.last_stage_out = Some(out);
        Ok(VerifyOutput::from_logits(
            logits,
            self.engine.config().vocab_size,
        ))
    }

    fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
        let needs_rollback = new_pos < self.state.seq_len;
        self.state.rollback_to(new_pos)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_pos)?;
            self.has_pending_pipespec = false;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.pending_stage0_ms += rb_ms;
            self.pending_rb_verify_ms += rb_ms;
        }
        Ok(())
    }

    fn drain_target_stats(&mut self, stats: &mut Dsv41SpecStats) {
        stats.stage0_net_ms += std::mem::take(&mut self.pending_stage0_ms);
        stats.stage1_ms += std::mem::take(&mut self.pending_stage1_ms);
        stats.verify_ms += std::mem::take(&mut self.pending_rb_verify_ms);
        stats.pipespec_submitted += std::mem::take(&mut self.pending_pipespec_sub);
        stats.pipespec_hits += std::mem::take(&mut self.pending_pipespec_hits);
    }
}

struct Dsv41CpuDrafter {
    mode: Dsv41SpecMode,
    dspark: Option<(DSparkDrafter, DSparkState)>,
    dfly2: Option<Dfly2Drafter>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: LookupDrafter,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    base_dspark_block_size: usize,
    last_dspark_main_hidden: Vec<f32>,
}

impl Drafter<Dsv41CpuTarget> for Dsv41CpuDrafter {
    fn is_active(&self) -> bool {
        self.mode != Dsv41SpecMode::None
    }

    fn reset(&mut self) -> Result<()> {
        if let Some((_, ref mut st)) = self.dspark {
            st.reset();
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset_state();
        self.dspark_next_k = self
            .base_dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.last_dspark_main_hidden.clear();
        Ok(())
    }

    fn on_prefill(
        &mut self,
        target: &mut Dsv41CpuTarget,
        prompt: &[u32],
        first_tok: u32,
    ) -> Result<()> {
        if let Some(out) = target.last_stage_out.take() {
            if let Some((ref drafter, ref mut st)) = self.dspark {
                let mh = out
                    .dspark_main_hidden
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing dspark_main_hidden"))?;
                drafter.seed_prefill(st, mh, prompt.len())?;
                let row_dim = target.engine.config().dspark_target_layer_ids.len()
                    * target.engine.config().hidden_size;
                self.last_dspark_main_hidden = mh[(prompt.len() - 1) * row_dim..].to_vec();
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&out.dflash_taps, prompt.len(), 0)?;
            }
        }
        self.lookup.observe_prefill(prompt, first_tok);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches DSpark, DFly-2, DFlash-2, PromptLookup, and hybrid modes on CPU"
    )]
    fn propose(
        &mut self,
        target: &mut Dsv41CpuTarget,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        verify_policy: Dsv41VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup.burst_max_draft());
        let is_greedy = sampling.temperature <= 0.0;

        match self.mode {
            Dsv41SpecMode::None => Ok(DraftProposal::empty()),
            Dsv41SpecMode::PromptLookup => {
                let lk = self.lookup.probe_burst(None, max_remaining);
                if lk.is_empty() {
                    Ok(DraftProposal::empty())
                } else {
                    let is_burst = lk.len() > tile8_cap;
                    Ok(DraftProposal {
                        tokens: lk.tokens,
                        source: DraftSource::PromptLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    })
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = self.mode.uses_lookup();
                let initial_lk = if with_lookup {
                    self.lookup.probe_burst(None, max_remaining)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    let is_burst = initial_lk.len() > tile8_cap;
                    return Ok(DraftProposal {
                        tokens: initial_lk.tokens,
                        source: DraftSource::HybridLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    });
                }

                let base_bsz = target.engine.config().dspark_block_size;
                let tree_max_primary = if self.mode.uses_dspark_tree() {
                    tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                } else {
                    tile8_cap
                };
                let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                let want_pipespec_bonus = target.pipespec_enabled
                    && target.stage0_client.is_some()
                    && is_greedy
                    && verify_policy == Dsv41VerifyPolicy::Exact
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
                    sampling.temperature,
                    self.adaptive_conf_threshold,
                    rng,
                )?;
                let mut dspark_pred_b = if want_pipespec_bonus {
                    extract_high_conf_dspark_pred_b(&mut d_out, req_k)
                } else {
                    None
                };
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

                let (tokens, logits, used_lookup) = if with_lookup {
                    resolve_hybrid_lookup_and_neural_with_burst(
                        self.lookup.lookup(),
                        &initial_lk,
                        &d_out.tokens,
                        Some(&d_out.logits),
                        tile8_cap,
                        burst_cap,
                        is_greedy,
                    )
                } else {
                    let take = d_out.tokens.len().min(tree_max_primary);
                    (
                        d_out.tokens[..take].to_vec(),
                        Some(d_out.logits[..take].to_vec()),
                        false,
                    )
                };
                let tree_branch = if self.mode.uses_dspark_tree() && !used_lookup && is_greedy {
                    select_dspark_tree_branch(&d_out, tokens.len())
                } else {
                    None
                };
                let is_burst = used_lookup && tokens.len() > tile8_cap;
                Ok(DraftProposal {
                    tokens,
                    source: if used_lookup {
                        DraftSource::HybridLookup
                    } else {
                        DraftSource::DSpark
                    },
                    logits: logits.map_or(DraftLogits::None, DraftLogits::FullVocab),
                    tree_branch,
                    top1_probs: d_out.top1_probs,
                    tile_cap: tile8_cap,
                    pipespec_pred_b: if used_lookup { None } else { dspark_pred_b },
                    is_lookup_burst: is_burst,
                })
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let with_lookup = self.mode == Dsv41SpecMode::DFly2WithLookup;
                let initial_lk = if with_lookup {
                    self.lookup.probe_burst(None, max_remaining)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    let is_burst = initial_lk.len() > tile8_cap;
                    return Ok(DraftProposal {
                        tokens: initial_lk.tokens,
                        source: DraftSource::HybridLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    });
                }
                let drafter = self
                    .dfly2
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DFly-2 drafter not attached"))?;
                let target_st = target.engine.build_dfly2_target_state(
                    &target.state,
                    &drafter.config().target_kv_layers,
                    &drafter.config().target_index_layers,
                )?;
                let d_out = drafter.draft_block(
                    anchor_tok,
                    &target_st.last_final_norm_hidden,
                    &target_st.layer_contexts,
                    start_pos,
                    sampling.temperature,
                    rng,
                )?;
                let (tokens, logits, used_lookup) = if with_lookup {
                    resolve_hybrid_lookup_and_neural_with_burst(
                        self.lookup.lookup(),
                        &initial_lk,
                        &d_out.tokens,
                        Some(&d_out.logits),
                        tile8_cap,
                        burst_cap,
                        is_greedy,
                    )
                } else {
                    let take = d_out.tokens.len().min(tile8_cap);
                    (
                        d_out.tokens[..take].to_vec(),
                        Some(d_out.logits[..take].to_vec()),
                        false,
                    )
                };
                let is_burst = used_lookup && tokens.len() > tile8_cap;
                Ok(DraftProposal {
                    tokens,
                    source: if used_lookup {
                        DraftSource::HybridLookup
                    } else {
                        DraftSource::DFly2
                    },
                    logits: logits.map_or(DraftLogits::None, DraftLogits::FullVocab),
                    tree_branch: None,
                    top1_probs: Vec::new(),
                    tile_cap: tile8_cap,
                    pipespec_pred_b: None,
                    is_lookup_burst: is_burst,
                })
            }
            Dsv41SpecMode::DFlash2 => {
                let dflash_cap = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step = bridge.propose_draft(anchor_tok, start_pos, sampling, rng)?;
                if step.draft_tokens.len() > dflash_cap {
                    step.draft_tokens.truncate(dflash_cap);
                    step.proposal_q_rows.truncate(dflash_cap);
                }
                let cand_ids = bridge.last_cand_ids().map(<[u32]>::to_vec);
                let selector_top_k = bridge.spec().selector_top_k;
                Ok(DraftProposal {
                    tokens: step.draft_tokens,
                    source: DraftSource::DFlash2,
                    logits: DraftLogits::DFlash2 {
                        proposal_q_rows: step.proposal_q_rows,
                        cand_ids,
                        selector_top_k,
                    },
                    tree_branch: None,
                    top1_probs: Vec::new(),
                    tile_cap: dflash_cap,
                    pipespec_pred_b: None,
                    is_lookup_burst: false,
                })
            }
        }
    }

    fn predict_pipespec_next(
        &self,
        target: &Dsv41CpuTarget,
        history: &[u32],
        verify_ids: &[u32],
        max_remaining_next: usize,
        proposal: &DraftProposal,
    ) -> Option<Vec<u32>> {
        if target.pipespec_enabled && target.stage0_client.is_some() {
            predict_pipespec_next_tokens(
                history,
                verify_ids,
                self.mode,
                max_remaining_next,
                self.lookup.burst_max_draft(),
                proposal.pipespec_pred_b,
            )
        } else {
            None
        }
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut Dsv41CpuTarget,
        start_pos: usize,
        anchor_tok: u32,
        next_tok: u32,
        from_empty_draft: bool,
    ) -> Result<()> {
        if let Some(out) = target.last_stage_out.take()
            && !from_empty_draft
        {
            if let Some((ref drafter, ref mut st)) = self.dspark
                && let Some(ref mh) = out.dspark_main_hidden
            {
                drafter.commit_accepted(st, mh, 1, start_pos)?;
                self.last_dspark_main_hidden.clone_from(mh);
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&out.dflash_taps, 1, start_pos)?;
            }
        }
        self.lookup
            .observe_single(anchor_tok, next_tok, from_empty_draft);
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut Dsv41CpuTarget,
        start_pos: usize,
        anchor_tok: u32,
        committed_primary: usize,
        _alt_commit: AltBranchCommit,
        outcome: &SpecRoundOutcome,
        _draft_ms: f64,
    ) -> Result<()> {
        let out = target.last_stage_out.take();
        let alt_mh = target.last_alt_dspark_mh.take();
        if let Some(ref out) = out {
            if let Some((ref drafter, ref mut st)) = self.dspark
                && let Some(ref mh) = out.dspark_main_hidden
            {
                let row_dim = target.engine.config().dspark_target_layer_ids.len()
                    * target.engine.config().hidden_size;
                drafter.commit_accepted(
                    st,
                    &mh[..committed_primary * row_dim],
                    committed_primary,
                    start_pos,
                )?;
                if let Some(ref alt) = alt_mh {
                    drafter.commit_accepted(
                        st,
                        &alt[..row_dim],
                        1,
                        start_pos + committed_primary,
                    )?;
                    self.last_dspark_main_hidden = alt[..row_dim].to_vec();
                } else {
                    self.last_dspark_main_hidden =
                        mh[(committed_primary - 1) * row_dim..committed_primary * row_dim].to_vec();
                }
            }
            if let Some(ref mut bridge) = self.dflash2 {
                let d = target.engine.config().hidden_size;
                let trimmed: Vec<Vec<f32>> = out
                    .dflash_taps
                    .iter()
                    .map(|t| t[..committed_primary * d].to_vec())
                    .collect();
                bridge.observe_accepted_taps(&trimmed, committed_primary, start_pos)?;
            }
        }
        self.lookup.observe_verified_round(anchor_tok, outcome);
        Ok(())
    }
}

/// Unified CPU speculative decoding session backed by [`SpecSession`].
pub struct Dsv41SpecSession {
    inner: SpecSession<Dsv41CpuTarget, Dsv41CpuDrafter>,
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
        let base_bsz = engine.config().dspark_block_size;
        let dspark_next_k = base_bsz.clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        let target = Dsv41CpuTarget {
            engine,
            state,
            stage0_client: None,
            pipespec_enabled: dsv41_pipespec_env_enabled(),
            has_pending_pipespec: false,
            capture_dspark: dspark.is_some(),
            dflash_tap_layers: Vec::new(),
            dfly2_target_layers: Vec::new(),
            last_stage_out: None,
            last_alt_dspark_mh: None,
            pending_stage0_ms: 0.0,
            pending_stage1_ms: 0.0,
            pending_rb_verify_ms: 0.0,
            pending_pipespec_sub: 0,
            pending_pipespec_hits: 0,
        };
        let drafter = Dsv41CpuDrafter {
            mode,
            dspark,
            dfly2: None,
            dflash2: None,
            lookup: LookupDrafter::new(lookup_enabled, false),
            adaptive_conf_threshold: None,
            dspark_next_k,
            base_dspark_block_size: base_bsz,
            last_dspark_main_hidden: Vec::new(),
        };
        Ok(Self {
            inner: SpecSession::new(target, drafter),
        })
    }

    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let w = self.inner.target.engine.weights();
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
        self.inner.target.stage0_client = Some(client);
        Ok(self)
    }

    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.inner.target.stage0_client.as_mut()
    }

    #[must_use]
    pub const fn pipespec_enabled(&self) -> bool {
        self.inner.target.pipespec_enabled
    }

    pub const fn set_pipespec_enabled(&mut self, enabled: bool) {
        self.inner.target.pipespec_enabled = enabled;
    }

    #[must_use]
    pub const fn with_pipespec(mut self, enabled: bool) -> Self {
        self.inner.target.pipespec_enabled = enabled;
        self
    }

    #[must_use]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        if matches!(self.inner.drafter.mode, Dsv41SpecMode::DFly2WithLookup) {
            self.inner.drafter.lookup.set_enabled(true);
        }
        self.inner
            .target
            .dfly2_target_layers
            .clone_from(&drafter.config().target_index_layers);
        self.inner.drafter.dfly2 = Some(drafter);
        self
    }

    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.inner.target.dflash_tap_layers = bridge.tap_layer_ids().to_vec();
        self.inner.drafter.dflash2 = Some(bridge);
        self
    }

    #[must_use]
    pub const fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.inner.set_sampling(sampling, seed);
        self
    }

    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.inner.set_verify_policy(policy);
        self
    }

    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.inner.set_verify_policy(policy);
    }

    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.inner.verify_policy()
    }

    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.inner.drafter.lookup.set_burst_max_draft(
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT),
        );
    }

    #[must_use]
    pub const fn lookup_burst_max_draft(&self) -> usize {
        self.inner.drafter.lookup.burst_max_draft()
    }

    #[must_use]
    pub fn with_adaptive_conf_threshold(mut self, threshold: Option<f32>) -> Self {
        self.inner.drafter.adaptive_conf_threshold = threshold;
        self
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.inner.stats()
    }

    #[must_use]
    pub const fn target_state(&self) -> &Dsv41State {
        &self.inner.target.state
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.inner.drafter.mode
    }

    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if mode.uses_dspark() && self.inner.drafter.dspark.is_none() {
            let dr = DSparkDrafter::new(Arc::clone(self.inner.target.engine.weights()))?;
            let st = dr.new_state();
            self.inner.drafter.dspark = Some((dr, st));
            self.inner.target.capture_dspark = true;
        }
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            ensure!(
                self.inner.drafter.dfly2.is_some(),
                "mode {mode:?} requires an attached DFly-2 drafter"
            );
        }
        self.inner.drafter.mode = mode;
        self.inner.drafter.lookup.set_enabled(mode.uses_lookup());
        self.reset()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.inner.prefill(prompt)
    }

    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        self.inner.step_round(max_remaining)
    }

    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.inner.generate(prompt, max_new_tokens)
    }
}
