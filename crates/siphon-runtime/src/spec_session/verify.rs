//! Lossless greedy, coupled-stochastic, and opt-in relaxed speculative verification primitives,
//! confidence-pruned 2-branch tree selection, and online Cascade EMA cost calibration.

use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;

use crate::dflash2_generic::{
    Dflash2VerifyOutcome, verify_dflash2_greedy, verify_dflash2_stochastic,
};
use crate::host_sampling::{argmax_f32, sample_logits_host, softmax_with_sampling, splitmix64_f32};

pub use crate::fusespec::{DraftTokenFeatures, MicroValidator, VerifyCostModel};

use super::{DraftLogits, DraftProposal};

/// Maximum top-1 probability for a draft slot to qualify for confidence-pruned 2-branch tree
/// speculation (`top1_prob < 0.70`).
pub const TREE_MAX_TOP1_PROB: f32 = 0.70;
/// Minimum top-2 probability for a draft slot to qualify for confidence-pruned 2-branch tree
/// speculation (`top2_prob >= 0.15`).
pub const TREE_MIN_TOP2_PROB: f32 = 0.15;

/// Verification acceptance policy for speculative decoding.
///
/// Defaults to [`Self::Exact`] (100% lossless bit-exact greedy / coupled stochastic verification).
/// [`Self::Relaxed`] is strictly opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum VerifyPolicy {
    /// 100% lossless exact greedy / coupled rejection sampling (default).
    #[default]
    Exact,
    /// Opt-in typical-acceptance verification: accepts draft token `d` iff `d == argmax` OR
    /// `p_target(d) >= alpha * p_target_max && p_target(d) >= min_prob`.
    Relaxed {
        /// Minimum ratio `p_target(d) / p_target_max` (typical default `0.60`).
        alpha: f32,
        /// Minimum absolute probability `p_target(d)` (typical default `0.05`).
        min_prob: f32,
    },
}

impl VerifyPolicy {
    /// Typical relaxed acceptance defaults (`alpha = 0.60`, `min_prob = 0.05`).
    pub const RELAXED_DEFAULT: Self = Self::Relaxed {
        alpha: 0.60,
        min_prob: 0.05,
    };
}

/// Selected alternate branch `(slot, alt_token)` for 100% lossless 2-branch tree verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeBranch {
    /// Draft slot index `0 <= slot < primary_tokens.len()` where the runner-up splits off.
    pub slot: usize,
    /// Runner-up (`top2`) candidate token at `slot` (`alt_token != primary_tokens[slot]`).
    pub alt_token: u32,
}

/// Target forward output returned by [`super::VerifyTarget::forward_single`] and
/// [`super::VerifyTarget::forward_verify`].
#[derive(Debug, Clone)]
pub struct VerifyOutput {
    /// Optional FP32 logits (`[n_rows * vocab]`) when stochastic sampling, relaxed acceptance, or
    /// host argmax is required.
    pub logits: Option<Vec<f32>>,
    /// Device-computed argmax token IDs (`[n_rows]`), avoiding full-vocab DtoH on GPU greedy decode.
    pub argmax_tokens: Vec<u32>,
    /// Vocabulary width of each row in `logits`.
    pub vocab: usize,
}

impl VerifyOutput {
    /// Constructs a [`VerifyOutput`] from host FP32 logits only.
    #[must_use]
    pub const fn from_logits(logits: Vec<f32>, vocab: usize) -> Self {
        Self {
            logits: Some(logits),
            argmax_tokens: Vec::new(),
            vocab,
        }
    }

    /// Constructs a [`VerifyOutput`] from device-computed argmax token IDs only.
    #[must_use]
    pub const fn from_argmax(argmax_tokens: Vec<u32>, vocab: usize) -> Self {
        Self {
            logits: None,
            argmax_tokens,
            vocab,
        }
    }

    /// Samples or picks the token for row `row_idx` using `sampling` and `rng`.
    pub fn sample_row(
        &self,
        row_idx: usize,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        if sampling.temperature <= 0.0 {
            if let Some(&tok) = self.argmax_tokens.get(row_idx) {
                return Ok(tok);
            }
            let logits = self
                .logits
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("VerifyOutput missing both argmax and logits"))?;
            let start = row_idx * self.vocab;
            let end = start + self.vocab;
            ensure!(
                end <= logits.len(),
                "VerifyOutput logits len {} < required {end}",
                logits.len()
            );
            Ok(argmax_f32(&logits[start..end]))
        } else {
            let logits = self
                .logits
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("stochastic verify requires full target logits"))?;
            let start = row_idx * self.vocab;
            let end = start + self.vocab;
            ensure!(
                end <= logits.len(),
                "VerifyOutput logits len {} < required {end}",
                logits.len()
            );
            Ok(sample_logits_host(&logits[start..end], sampling, rng))
        }
    }
}

/// Lossless exact greedy verification given `draft_tokens` (`len == K`) and `target_argmax`
/// (`len >= K + 1`).
#[must_use]
pub fn verify_exact_greedy(draft_tokens: &[u32], target_argmax: &[u32]) -> Dflash2VerifyOutcome {
    verify_dflash2_greedy(draft_tokens, target_argmax)
}

/// Lossless coupled rejection sampling verification for full-vocab draft logits (`DSpark` /
/// `DFly-2`) or deterministic drafts (`draft_logits = None`, e.g. `PromptLookup`).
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

/// Single canonical verifier for [`super::SpecSession`] handling Exact greedy (device argmax or
/// host logits), Exact coupled-stochastic (full-vocab, DFlash-2 top-K selector, or deterministic),
/// and opt-in Relaxed typical acceptance.
pub fn verify_proposal(
    proposal: &DraftProposal,
    output: &VerifyOutput,
    policy: VerifyPolicy,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> Result<Dflash2VerifyOutcome> {
    let k = proposal.tokens.len();
    let vocab = output.vocab;
    match policy {
        VerifyPolicy::Relaxed { alpha, min_prob } => {
            let logits = output
                .logits
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Relaxed verification requires target logits"))?;
            Ok(verify_relaxed_acceptance(
                logits,
                vocab,
                &proposal.tokens,
                alpha,
                min_prob,
                sampling,
                rng,
            ))
        }
        VerifyPolicy::Exact => {
            if sampling.temperature <= 0.0 {
                if output.argmax_tokens.len() > k {
                    return Ok(verify_dflash2_greedy(
                        &proposal.tokens,
                        &output.argmax_tokens[..=k],
                    ));
                }
                let logits = output.logits.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("Exact greedy verify missing both argmax_tokens and logits")
                })?;
                ensure!(
                    logits.len() >= (k + 1) * vocab,
                    "Exact greedy verify logits len {} < required {}",
                    logits.len(),
                    (k + 1) * vocab
                );
                let mut target_argmax = Vec::with_capacity(k + 1);
                for i in 0..=k {
                    target_argmax.push(argmax_f32(&logits[i * vocab..(i + 1) * vocab]));
                }
                return Ok(verify_dflash2_greedy(&proposal.tokens, &target_argmax));
            }

            let logits = output
                .logits
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Stochastic verify requires target logits"))?;
            if logits.len() < (k + 1) * vocab {
                bail!(
                    "Stochastic verify logits len {} < required {}",
                    logits.len(),
                    (k + 1) * vocab
                );
            }
            match &proposal.logits {
                DraftLogits::None => Ok(verify_full_vocab_coupled(
                    logits,
                    vocab,
                    &proposal.tokens,
                    None,
                    sampling,
                    rng,
                )),
                DraftLogits::FullVocab(rows) => Ok(verify_full_vocab_coupled(
                    logits,
                    vocab,
                    &proposal.tokens,
                    Some(rows.as_slice()),
                    sampling,
                    rng,
                )),
                DraftLogits::DFlash2 {
                    proposal_q_rows,
                    cand_ids,
                    selector_top_k,
                } => {
                    if let Some(cands) = cand_ids.as_deref() {
                        Ok(verify_dflash2_stochastic(
                            logits,
                            cands,
                            &proposal.tokens,
                            proposal_q_rows,
                            vocab,
                            *selector_top_k,
                            sampling,
                            rng,
                        ))
                    } else {
                        Ok(verify_full_vocab_coupled(
                            logits,
                            vocab,
                            &proposal.tokens,
                            None,
                            sampling,
                            rng,
                        ))
                    }
                }
            }
        }
    }
}

/// Picks the single lowest-margin uncertain slot (`top1_prob < max_top1_prob && top2_prob >= min_top2_prob`)
/// to branch `top2`, or `None` when all slots are confident.
#[must_use]
pub fn select_tree_branch_with_thresholds(
    tokens: &[u32],
    top1_probs: &[f32],
    top2_tokens: &[u32],
    top2_probs: &[f32],
    max_slots: usize,
    max_top1_prob: f32,
    min_top2_prob: f32,
) -> Option<TreeBranch> {
    let n = tokens
        .len()
        .min(top1_probs.len())
        .min(top2_tokens.len())
        .min(top2_probs.len())
        .min(max_slots);
    let mut best: Option<(usize, f32, u32)> = None;
    for s in 0..n {
        let p1 = top1_probs[s];
        let p2 = top2_probs[s];
        let alt = top2_tokens[s];
        if alt == tokens[s] {
            continue;
        }
        if p1 < max_top1_prob && p2 >= min_top2_prob {
            let margin = p1 - p2;
            if best.is_none_or(|(_, bm, _)| margin < bm) {
                best = Some((s, margin, alt));
            }
        }
    }
    best.map(|(slot, _, alt_token)| TreeBranch { slot, alt_token })
}

/// Adaptive 2-branch tree selector honoring `SIPHON_TREE_MAX_TOP1` / `SIPHON_TREE_MIN_TOP2`
/// overrides and widening thresholds (`0.78 / 0.10`) when extra verify slots are cheap.
#[must_use]
pub fn select_tree_branch_adaptive(
    tokens: &[u32],
    top1_probs: &[f32],
    top2_tokens: &[u32],
    top2_probs: &[f32],
    max_slots: usize,
    cheap_extra_slot: bool,
) -> Option<TreeBranch> {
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
        TREE_MAX_TOP1_PROB
    });
    let min_p2 = env_min_p2.unwrap_or(if cheap_extra_slot {
        0.10
    } else {
        TREE_MIN_TOP2_PROB
    });
    select_tree_branch_with_thresholds(
        tokens,
        top1_probs,
        top2_tokens,
        top2_probs,
        max_slots,
        max_p1,
        min_p2,
    )
}

/// Online speculation utility controller (*Cascade*, 2025/2026): tracks EMA estimates of `T=1`
/// verify latency, draft overhead, and per-token marginal verify slope from live decode rounds so
/// adaptive draft width `K` self-calibrates automatically across hardware, quantization, and
/// cache hit-rate shifts.
///
/// Controlled by `SIPHON_CASCADE_SPEC=1|0` (default `1` / enabled).
#[derive(Debug, Clone)]
pub struct CascadeSpecController {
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

    /// Creates a new controller reading `SIPHON_CASCADE_SPEC` (enabled by default).
    #[must_use]
    pub fn new(seed_draft_overhead: f32, seed_marginal_cost: f32) -> Self {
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

    /// Creates a controller with explicit `enabled` flag (for deterministic tests).
    #[must_use]
    pub const fn new_with_enabled(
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

    /// Records one measured neural draft pass duration (ms).
    pub fn observe_draft(&mut self, draft_ms: f64) {
        if !self.enabled || !draft_ms.is_finite() || draft_ms <= 0.0 {
            return;
        }
        self.draft_ms_ema = Some(match self.draft_ms_ema {
            None => draft_ms,
            Some(prev) if draft_ms > prev * Self::SPIKE_MULT => prev,
            Some(prev) => prev * (1.0 - Self::EMA_ALPHA) + draft_ms * Self::EMA_ALPHA,
        });
    }

    /// Records one measured target verify pass duration (ms) for `verify_len` tokens.
    pub fn observe_verify(&mut self, verify_ms: f64, verify_len: usize) {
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
    pub fn effective_costs(&self) -> (f32, f32) {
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
        let w = ((self.verify_samples.min(6) as f32) / 6.0).clamp(0.0, 1.0);
        let eff_draft = self.seed_draft_overhead * (1.0 - w) + draft_ratio * w;
        let eff_marg = self.seed_marginal_cost * (1.0 - w) + marginal_ratio * w;
        (eff_draft, eff_marg)
    }
}
