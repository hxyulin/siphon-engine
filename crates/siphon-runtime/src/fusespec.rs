//! FuseSpec (`arXiv:2612.37709`) online micro-validator, adaptive draft-width controller,
//! unified verify+provisional-draft schedule state machine, and dense-vs-MoE regime analyzer.
//!
//! # Background
//! In standard speculative decoding (`DFlash-2` / `DSpark` / `DFly-2`), each round runs a separate
//! draft pass (`T_draft`) followed by a target verify pass (`T_verify(W_v)`). FuseSpec observes
//! two complementary optimizations:
//! 1. **Adaptive verify width (`K*`)**: an online-calibrated [`MicroValidator`] predicts per-token
//!    acceptance probabilities `p_hat[0..K]` from draft confidence/margin/entropy/depth features
//!    and maximizes renewal reward `(1 + E[accepted(k)]) / T_verify(k + 1)`, avoiding MoE
//!    unique-expert read overhead for low-probability tail tokens.
//! 2. **Unified verify+provisional-draft pass**: when prefix survival `S[a] = prod_{i<a} p_hat[i]`
//!    is high and the target pass is memory/KV-bandwidth-bound (`T(W_v + W_d) << T(W_v) + T_draft`),
//!    concatenating `[verify_tokens (lora_mask=false, len=W_v) || provisional_draft (lora_mask=true,
//!    len=W_d)]` into ONE forward pass overlaps next-round drafting with current-round verification.
//!    On a provisional hit, the next round skips its standalone draft pass; on a miss, the
//!    provisional tail is cleanly discarded with 100% lossless target equivalence.

use std::fmt;

/// Draft-time confidence features for one proposed speculative token at relative `depth` (`0..K`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftTokenFeatures {
    /// Draft softmax probability of the chosen (top-1) token in `(0.0, 1.0]`.
    pub top1_prob: f32,
    /// Probability gap `p_(1) - p_(2)` between top-1 and top-2 draft candidates in `[0.0, 1.0]`.
    pub top1_top2_margin: f32,
    /// Shannon entropy `-sum_v p_v ln(p_v)` of the draft distribution in nats (`>= 0.0`).
    pub entropy: f32,
    /// Zero-based position inside the draft block (`0` is immediately after the anchor token).
    pub depth: usize,
}

impl DraftTokenFeatures {
    /// Extracts [`DraftTokenFeatures`] directly from a raw draft logit vector.
    #[must_use]
    pub fn from_logits(logits: &[f32], depth: usize) -> Self {
        if logits.is_empty() {
            return Self {
                top1_prob: 0.0,
                top1_top2_margin: 0.0,
                entropy: 0.0,
                depth,
            };
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f64;
        let mut p1 = 0.0_f64;
        let mut p2 = 0.0_f64;
        for &l in logits {
            let e = f64::from(l - max_l).exp();
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
        let mut entropy = 0.0_f64;
        for &l in logits {
            let p = f64::from(l - max_l).exp() * inv_sum;
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
            if p >= p1 {
                p2 = p1;
                p1 = p;
            } else if p > p2 {
                p2 = p;
            }
        }
        Self {
            top1_prob: p1 as f32,
            top1_top2_margin: (p1 - p2).max(0.0) as f32,
            entropy: entropy.max(0.0) as f32,
            depth,
        }
    }
}

/// Expected number of unique activated MoE experts `U(w) = N_exp * (1 - (1 - k / N_exp)^w)`
/// under uniform routing across `w` tokens in a forward pass.
#[must_use]
pub fn expected_unique_experts(num_experts: usize, top_k: usize, width: usize) -> f64 {
    if num_experts == 0 || top_k == 0 || width == 0 {
        return 0.0;
    }
    let n = num_experts as f64;
    let k = (top_k.min(num_experts)) as f64;
    let p_miss = (1.0 - k / n).clamp(0.0, 1.0);
    let exp_i32 = i32::try_from(width).unwrap_or(i32::MAX);
    n * (1.0 - p_miss.powi(exp_i32))
}

/// Target-model forward latency model `T_verify(width)` in milliseconds as a function of
/// forward-pass token count `width >= 1`.
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyCostModel {
    /// Dense decoder: bandwidth-dominated flat/gentle ramp up to `compute_knee`, followed by
    /// a steeper compute-bound slope above `compute_knee`.
    Dense {
        /// Latency of a 1-token forward pass (`W = 1`, weight + KV read) in ms.
        t_base_ms: f64,
        /// Incremental latency per extra token for `1 < W <= compute_knee` in ms.
        per_tok_ms: f64,
        /// Token width where GEMMs transition from memory-bandwidth to tensor-core compute bound.
        compute_knee: usize,
        /// Incremental latency per extra token above `compute_knee` in ms.
        knee_slope_ms: f64,
    },
    /// Sparse MoE decoder: fixed attention/shared-expert/KV time plus unique-expert weight read
    /// scaling `U(w) = N_exp * (1 - (1 - k / N_exp)^w)`.
    Moe {
        /// Fixed per-pass overhead (shared layers, KV read, launch) in ms.
        t_fixed_ms: f64,
        /// Bandwidth read cost per unique activated expert across all MoE layers in ms.
        t_per_unique_expert_ms: f64,
        /// Total routed experts per MoE layer (`N_exp`).
        num_experts: usize,
        /// Experts activated per token (`k`).
        top_k_experts: usize,
        /// Small per-token attention/compute increment in ms.
        per_tok_attn_ms: f64,
    },
    /// Empirical piecewise-linear latency curve from measured `(width, latency_ms)` points
    /// (sorted by ascending `width`).
    Empirical {
        /// Measured `(width, ms)` pairs (must be non-empty).
        points: Vec<(usize, f64)>,
    },
}

impl VerifyCostModel {
    /// Constructs a [`VerifyCostModel::Dense`] parameterized by weight read time and context-length
    /// KV cache read time (`kv_bytes_per_tok * ctx_len / bandwidth`).
    #[must_use]
    pub fn dense_at_context(
        t_weight_ms: f64,
        kv_bytes_per_tok: usize,
        bandwidth_gb_s: f64,
        ctx_len: usize,
        compute_knee: usize,
        per_tok_ms: f64,
        knee_slope_ms: f64,
    ) -> Self {
        let kv_gb = (kv_bytes_per_tok as f64 * ctx_len as f64) / 1e9;
        let t_kv_ms = if bandwidth_gb_s > 0.0 {
            (kv_gb / bandwidth_gb_s) * 1_000.0
        } else {
            0.0
        };
        Self::Dense {
            t_base_ms: t_weight_ms + t_kv_ms,
            per_tok_ms,
            compute_knee: compute_knee.max(1),
            knee_slope_ms,
        }
    }

    /// Constructs a sorted [`VerifyCostModel::Empirical`] from measured `(width, latency_ms)` pairs.
    #[must_use]
    pub fn empirical(mut points: Vec<(usize, f64)>) -> Self {
        points.sort_by_key(|&(w, _)| w);
        points.dedup_by_key(|p| p.0);
        Self::Empirical { points }
    }

    /// Predicted forward latency in milliseconds for `width` tokens (`width >= 1`).
    #[must_use]
    pub fn latency_ms(&self, width: usize) -> f64 {
        let w = width.max(1);
        match self {
            Self::Dense {
                t_base_ms,
                per_tok_ms,
                compute_knee,
                knee_slope_ms,
            } => {
                let knee = (*compute_knee).max(1);
                if w <= knee {
                    t_base_ms + (w - 1) as f64 * per_tok_ms
                } else {
                    t_base_ms + (knee - 1) as f64 * per_tok_ms + (w - knee) as f64 * knee_slope_ms
                }
            }
            Self::Moe {
                t_fixed_ms,
                t_per_unique_expert_ms,
                num_experts,
                top_k_experts,
                per_tok_attn_ms,
            } => {
                let u = expected_unique_experts(*num_experts, *top_k_experts, w);
                t_fixed_ms + u * t_per_unique_expert_ms + w as f64 * per_tok_attn_ms
            }
            Self::Empirical { points } => {
                if points.is_empty() {
                    return w as f64;
                }
                if points.len() == 1 || w <= points[0].0 {
                    return points[0].1.max(1e-6);
                }
                for win in points.windows(2) {
                    let (w0, t0) = win[0];
                    let (w1, t1) = win[1];
                    if w <= w1 {
                        let frac = (w - w0) as f64 / (w1 - w0).max(1) as f64;
                        return (t0 + frac * (t1 - t0)).max(1e-6);
                    }
                }
                // Linear extrapolation from the final measured segment.
                let (w0, t0) = points[points.len() - 2];
                let (w1, t1) = points[points.len() - 1];
                let slope = (t1 - t0) / (w1 - w0).max(1) as f64;
                (t1 + slope * (w - w1) as f64).max(1e-6)
            }
        }
    }
}

/// Combined cost model for comparing separate `verify + draft` passes against FuseSpec's
/// unified `[verify || provisional_draft]` pass.
#[derive(Debug, Clone)]
pub struct UnifiedCostModel {
    /// Target model forward latency curve `T_verify(W)`.
    pub verify_cost: VerifyCostModel,
    /// Standalone latency of one draft pass `T_draft` (ms) when not overlapped.
    pub separate_draft_ms: f64,
    /// Per-token masked-LoRA overhead (ms) applied to provisional draft tokens in a unified pass.
    pub lora_overhead_per_tok_ms: f64,
    /// Number of provisional draft tokens `W_d` concatenated in a unified pass.
    pub provisional_width: usize,
}

impl UnifiedCostModel {
    /// Total latency of one separate round (`T_verify(verify_width) + T_draft`).
    #[must_use]
    pub fn separate_round_ms(&self, verify_width: usize) -> f64 {
        self.verify_cost.latency_ms(verify_width) + self.separate_draft_ms
    }

    /// Latency of one unified forward pass of width `verify_width + provisional_width`
    /// plus masked-LoRA overhead on the `provisional_width` tail tokens.
    #[must_use]
    pub fn unified_pass_ms(&self, verify_width: usize, provisional_width: usize) -> f64 {
        self.verify_cost
            .latency_ms(verify_width + provisional_width)
            + provisional_width as f64 * self.lora_overhead_per_tok_ms
    }
}

/// Online-calibrated logistic + depth-discount micro-validator predicting per-position
/// acceptance probabilities `p_hat[0..K]` and making adaptive width / provisional-draft decisions.
#[derive(Debug, Clone)]
pub struct MicroValidator {
    /// Logistic intercept `b`.
    pub bias: f64,
    /// Weight on `top1_prob`.
    pub w_prob: f64,
    /// Weight on `top1_top2_margin`.
    pub w_margin: f64,
    /// Weight on `entropy` (typically negative).
    pub w_entropy: f64,
    /// Linear weight on `depth` inside the logit (typically negative).
    pub w_depth: f64,
    /// Multiplicative geometric depth discount `gamma^depth` in `(0.5, 1.0]`.
    pub depth_discount: f64,
    /// Online SGD learning rate.
    pub learning_rate: f64,
    /// L2 regularization coefficient keeping weights bounded.
    pub l2_reg: f64,
    /// Total observed token outcomes (accepted + first-rejected).
    observations: u64,
    /// Cumulative squared error for Brier score tracking.
    brier_sum: f64,
    /// Exponentially weighted moving Brier score (`alpha = 0.02`).
    ewma_brier: f64,
}

impl Default for MicroValidator {
    fn default() -> Self {
        Self {
            bias: -0.4,
            w_prob: 2.2,
            w_margin: 1.0,
            w_entropy: -0.45,
            w_depth: -0.06,
            depth_discount: 0.99,
            learning_rate: 0.08,
            l2_reg: 1e-4,
            observations: 0,
            brier_sum: 0.0,
            ewma_brier: 0.25,
        }
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

impl MicroValidator {
    /// Creates a [`MicroValidator`] with custom SGD learning rate and geometric depth discount.
    #[must_use]
    pub fn with_hyperparams(learning_rate: f64, depth_discount: f64) -> Self {
        Self {
            learning_rate: learning_rate.clamp(1e-4, 1.0),
            depth_discount: depth_discount.clamp(0.5, 1.0),
            ..Self::default()
        }
    }

    /// Raw logistic logit before sigmoid for one token feature.
    #[inline]
    fn raw_logit(&self, f: DraftTokenFeatures) -> f64 {
        self.bias
            + self.w_prob * f64::from(f.top1_prob)
            + self.w_margin * f64::from(f.top1_top2_margin)
            + self.w_entropy * f64::from(f.entropy)
            + self.w_depth * f.depth as f64
    }

    /// Predicts per-position conditional acceptance probabilities `p_hat[0..K]`.
    #[must_use]
    pub fn predict_probs(&self, features: &[DraftTokenFeatures]) -> Vec<f64> {
        features
            .iter()
            .map(|&f| {
                let p_log = sigmoid(self.raw_logit(f));
                let disc = self
                    .depth_discount
                    .powi(i32::try_from(f.depth).unwrap_or(i32::MAX));
                (p_log * disc).clamp(1e-4, 1.0 - 1e-4)
            })
            .collect()
    }

    /// Exact prefix survival probabilities `S[k] = prod_{i=0..k} probs[i]` for `k in 0..=probs.len()`.
    ///
    /// `S[0] = 1.0`, and `S[k]` is `P(accepted >= k)`.
    #[must_use]
    pub fn survival_probs(probs: &[f64]) -> Vec<f64> {
        let mut s = Vec::with_capacity(probs.len() + 1);
        let mut prod = 1.0_f64;
        s.push(prod);
        for &p in probs {
            prod *= p.clamp(0.0, 1.0);
            s.push(prod);
        }
        s
    }

    /// Expected number of accepted draft tokens `E[A] = sum_{k=1..=K} prod_{i=0..k} p_i`.
    ///
    /// Note that total emitted tokens per verify step is `1.0 + expected_accepted(probs)` because
    /// the target always emits one verified/bonus token beyond the accepted draft prefix.
    #[must_use]
    pub fn expected_accepted(&self, probs: &[f64]) -> f64 {
        let mut acc = 0.0_f64;
        let mut surv = 1.0_f64;
        for &p in probs {
            surv *= p.clamp(0.0, 1.0);
            acc += surv;
        }
        acc
    }

    /// Renewal reward `(1 + E[accepted(probs[..k])]) / T_verify(k + 1)` in tokens per ms when
    /// verifying `k` draft tokens (a forward pass of `k + 1` tokens `[anchor, d_0, ..., d_{k-1}]`).
    #[must_use]
    pub fn verify_renewal_reward(&self, probs: &[f64], k: usize, cost: &VerifyCostModel) -> f64 {
        let k_clamped = k.min(probs.len());
        let expected_emitted = 1.0 + self.expected_accepted(&probs[..k_clamped]);
        let t_ms = cost.latency_ms(k_clamped + 1).max(1e-9);
        expected_emitted / t_ms
    }

    /// Selects the optimal draft-verification count `k* in 0..=probs.len()` maximizing renewal
    /// reward `(1 + E[accepted(k)]) / T_verify(k + 1)`.
    ///
    /// Returning `k* = 0` indicates plain single-token decode (`W = 1`) beats speculative
    /// verification for this low-confidence draft.
    #[must_use]
    pub fn optimal_verify_width(&self, probs: &[f64], cost: &VerifyCostModel) -> usize {
        let mut best_k = 0usize;
        let mut best_reward = f64::NEG_INFINITY;
        let mut surv = 1.0_f64;
        let mut exp_acc = 0.0_f64;

        for k in 0..=probs.len() {
            if k > 0 {
                surv *= probs[k - 1].clamp(0.0, 1.0);
                exp_acc += surv;
            }
            let reward = (1.0 + exp_acc) / cost.latency_ms(k + 1).max(1e-9);
            if reward > best_reward {
                best_reward = reward;
                best_k = k;
            }
        }
        best_k
    }

    /// Decides whether launching a FuseSpec unified verify+provisional-draft pass beats separate
    /// verify+draft, returning `Some(anchor_draft_len)` (with `anchor_draft_len in 1..=probs.len()`)
    /// maximizing expected renewal throughput when unified strictly wins, or `None` otherwise.
    ///
    /// # Renewal Economics
    /// - Separate baseline (at optimal draft count `k_sep`):
    ///   `R_sep = (1 + E[A(k_sep)]) / (T_verify(k_sep + 1) + T_draft)`
    /// - Unified pass verifying `a` draft tokens (`W_v = a + 1`) concatenated with `W_d`
    ///   provisional draft tokens (`total = W_v + W_d`):
    ///   - Provisional hit probability is `S[a] = P(accepted >= a)`.
    ///   - On hit, next round skips `T_draft`; on miss, next round pays `T_draft`.
    ///   - Effective round time: `T_uni_eff(a) = T_unified(a + 1, W_d) + (1 - S[a]) * T_draft`.
    ///   - Effective rate: `R_uni(a) = (1 + E[A(a)]) / T_uni_eff(a)`.
    #[must_use]
    pub fn should_launch_provisional_draft(
        &self,
        probs: &[f64],
        cost: &UnifiedCostModel,
    ) -> Option<usize> {
        if probs.is_empty() || cost.provisional_width == 0 {
            return None;
        }
        let surv = Self::survival_probs(probs);
        let mut exp_acc = vec![0.0_f64; probs.len() + 1];
        for k in 1..=probs.len() {
            exp_acc[k] = exp_acc[k - 1] + surv[k];
        }

        // Best separate verify+draft renewal rate across k in 0..=probs.len().
        let mut best_sep_rate = f64::NEG_INFINITY;
        for (k, &ea) in exp_acc.iter().enumerate() {
            let t_sep = if k == 0 {
                // Plain decode without drafting.
                cost.verify_cost.latency_ms(1)
            } else {
                cost.separate_round_ms(k + 1)
            };
            let rate = (1.0 + ea) / t_sep.max(1e-9);
            if rate > best_sep_rate {
                best_sep_rate = rate;
            }
        }

        // Evaluate candidate unified anchors a in 1..=probs.len().
        let mut best_anchor: Option<usize> = None;
        let mut best_uni_rate = best_sep_rate;
        for a in 1..=probs.len() {
            let p_hit = surv[a];
            let t_pass = cost.unified_pass_ms(a + 1, cost.provisional_width);
            let t_eff = t_pass + (1.0 - p_hit) * cost.separate_draft_ms;
            let rate = (1.0 + exp_acc[a]) / t_eff.max(1e-9);
            if rate > best_uni_rate * (1.0 + 1e-9) {
                best_uni_rate = rate;
                best_anchor = Some(a);
            }
        }
        best_anchor
    }

    /// Updates online logistic calibration from one verified draft round (`accepted_len` tokens
    /// accepted; if `accepted_len < features.len()`, token `accepted_len` was rejected; deeper
    /// unreached tokens are right-censored and excluded to prevent bias).
    pub fn observe_outcome(&mut self, features: &[DraftTokenFeatures], accepted_len: usize) {
        let n_obs = (accepted_len + 1).min(features.len());
        let decay = 1.0 - self.learning_rate * self.l2_reg;

        for (i, &f) in features.iter().take(n_obs).enumerate() {
            let y = if i < accepted_len { 1.0 } else { 0.0 };
            let disc = self
                .depth_discount
                .powi(i32::try_from(f.depth).unwrap_or(i32::MAX));
            let p_log = sigmoid(self.raw_logit(f));
            let p_hat = (p_log * disc).clamp(1e-4, 1.0 - 1e-4);

            // Track online calibration error (Brier score).
            let sq_err = (p_hat - y) * (p_hat - y);
            self.observations += 1;
            self.brier_sum += sq_err;
            if self.observations == 1 {
                self.ewma_brier = sq_err;
            } else {
                self.ewma_brier = 0.98 * self.ewma_brier + 0.02 * sq_err;
            }

            // Logistic BCE gradient w.r.t. raw logit (clipped for stability).
            let grad = (p_hat - y).clamp(-1.0, 1.0);
            let lr = self.learning_rate / (1.0 + 0.0005 * self.observations as f64).sqrt();
            self.bias = self.bias * decay - lr * grad;
            self.w_prob = self.w_prob * decay - lr * grad * f64::from(f.top1_prob);
            self.w_margin = self.w_margin * decay - lr * grad * f64::from(f.top1_top2_margin);
            self.w_entropy = self.w_entropy * decay - lr * grad * f64::from(f.entropy);
            self.w_depth = self.w_depth * decay - lr * grad * (f.depth as f64 * 0.25);
        }
    }

    /// Total observed token outcomes processed by [`Self::observe_outcome`].
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Cumulative mean Brier score across all observations (`0.0` is perfect calibration).
    #[must_use]
    pub fn mean_brier_score(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.brier_sum / self.observations as f64
        }
    }

    /// Exponentially weighted moving Brier score reflecting recent calibration quality.
    #[must_use]
    pub const fn ewma_brier_score(&self) -> f64 {
        self.ewma_brier
    }
}

/// Provisional draft tokens computed during a unified FuseSpec forward pass.
#[derive(Debug, Clone)]
pub struct ProvisionalDraft {
    /// Required accepted draft length `a` in the verify block for this provisional draft to be valid.
    pub anchor_draft_len: usize,
    /// Optional bonus token ID assumed at position `a` when constructing the unified pass input.
    /// When `Some(tok)`, a provisional hit also requires `target_bonus_tok == tok`.
    /// When `None`, the provisional head consumed the exact target hidden state at position `a`
    /// directly and is valid whenever `accepted_drafts == anchor_draft_len`.
    pub assumed_bonus_tok: Option<u32>,
    /// Precomputed draft tokens for the next speculative round.
    pub draft_tokens: Vec<u32>,
    /// Micro-validator features for `draft_tokens`.
    pub features: Vec<DraftTokenFeatures>,
}

/// Execution plan chosen by [`FuseSpecSchedule::plan_round`] for the next speculative round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoundPlan {
    /// Separate verify pass of `verify_draft_len` draft tokens (`W_v = verify_draft_len + 1`,
    /// all `lora_mask = false`), followed by a standalone draft pass if needed.
    Separate {
        /// Number of draft tokens to verify (`0..=draft_len`).
        verify_draft_len: usize,
    },
    /// Unified verify+provisional-draft forward pass concatenating `W_v = verify_draft_len + 1`
    /// verify tokens (`lora_mask = false`) with `provisional_width` provisional draft tokens
    /// (`lora_mask = true`).
    Unified {
        /// Number of draft tokens verified in the prefix (`W_v = verify_draft_len + 1`).
        verify_draft_len: usize,
        /// Number of provisional draft tokens appended after the verify prefix.
        provisional_width: usize,
        /// Per-token LoRA activation mask of length `verify_draft_len + 1 + provisional_width`:
        /// `false` on verify tokens, `true` on provisional draft tokens.
        lora_mask: Vec<bool>,
    },
}

impl RoundPlan {
    /// Number of draft tokens verified in this round (`W_v - 1`).
    #[must_use]
    pub const fn verify_draft_len(&self) -> usize {
        match *self {
            Self::Separate { verify_draft_len }
            | Self::Unified {
                verify_draft_len, ..
            } => verify_draft_len,
        }
    }

    /// Total forward-pass token width (`W_v` for separate, `W_v + W_d` for unified).
    #[must_use]
    pub const fn total_forward_width(&self) -> usize {
        match *self {
            Self::Separate { verify_draft_len } => verify_draft_len + 1,
            Self::Unified {
                verify_draft_len,
                provisional_width,
                ..
            } => verify_draft_len + 1 + provisional_width,
        }
    }

    /// Returns `true` if this round fuses provisional drafting into the verify pass.
    #[must_use]
    pub const fn is_unified(&self) -> bool {
        matches!(self, Self::Unified { .. })
    }
}

/// Result of committing one verified FuseSpec round.
#[derive(Debug, Clone)]
pub struct RoundCommit {
    /// Losslessly verified emitted tokens (`accepted_drafts + 1` tokens, ending with the target
    /// bonus/corrected token).
    pub emitted_tokens: Vec<u32>,
    /// Number of draft tokens accepted in `[0..=verify_draft_len]`.
    pub accepted_drafts: usize,
    /// Whether the provisional tail computed in this unified pass matched the exact accepted
    /// boundary and was promoted into `pending_provisional` for the next round.
    pub provisional_hit: bool,
    /// Whether this round reused a provisional draft saved from the previous round (skipping a
    /// standalone draft pass).
    pub reused_provisional_input: bool,
}

/// Cumulative runtime telemetry for [`FuseSpecSchedule`].
#[derive(Debug, Clone, Default)]
pub struct FuseSpecStats {
    /// Total speculative rounds committed.
    pub rounds: u64,
    /// Rounds planned as unified verify+provisional-draft passes.
    pub unified_rounds: u64,
    /// Rounds planned as separate verify passes.
    pub separate_rounds: u64,
    /// Unified rounds whose provisional tail matched the accepted boundary.
    pub provisional_hits: u64,
    /// Unified rounds whose provisional tail was discarded cleanly on mismatch.
    pub provisional_misses: u64,
    /// Standalone draft passes completely avoided via provisional hits.
    pub draft_passes_saved: u64,
    /// Total verified tokens emitted (`sum(accepted_drafts + 1)`).
    pub total_emitted_tokens: u64,
    /// Total draft tokens accepted.
    pub total_accepted_drafts: u64,
    /// Total draft tokens submitted for verification.
    pub total_verified_drafts: u64,
}

impl FuseSpecStats {
    /// Mean emitted tokens per round (`total_emitted_tokens / rounds`).
    #[must_use]
    pub fn mean_tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.total_emitted_tokens as f64 / self.rounds as f64
        }
    }

    /// Provisional hit rate across unified rounds (`provisional_hits / unified_rounds`).
    #[must_use]
    pub fn provisional_hit_rate(&self) -> f64 {
        if self.unified_rounds == 0 {
            0.0
        } else {
            self.provisional_hits as f64 / self.unified_rounds as f64
        }
    }
}

/// Verified round inputs passed to [`FuseSpecSchedule::commit_round`].
#[derive(Debug)]
pub struct RoundObservation<'a> {
    /// Execution plan used for this round.
    pub plan: &'a RoundPlan,
    /// Proposed draft tokens for this round.
    pub draft_tokens: &'a [u32],
    /// Draft features corresponding to `draft_tokens`.
    pub draft_features: &'a [DraftTokenFeatures],
    /// Target model's exact next-token predictions (`len > plan.verify_draft_len()`).
    pub target_preds: &'a [u32],
    /// Whether this round reused a cached provisional draft (saving a standalone draft pass).
    pub reused_provisional_input: bool,
    /// Optional newly produced provisional draft from a unified forward pass.
    pub provisional_out: Option<ProvisionalDraft>,
}

/// Round-to-round state machine orchestrating FuseSpec unified verify+provisional-draft passes
/// with exact lossless verification and clean miss fallback.
#[derive(Debug, Clone, Default)]
pub struct FuseSpecSchedule {
    pending_provisional: Option<ProvisionalDraft>,
    stats: FuseSpecStats,
}

impl FuseSpecSchedule {
    /// Creates an empty [`FuseSpecSchedule`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets cached provisional drafts and counters (e.g. on new sequence).
    pub fn reset(&mut self) {
        self.pending_provisional = None;
        self.stats = FuseSpecStats::default();
    }

    /// Borrows cumulative [`FuseSpecStats`].
    #[must_use]
    pub const fn stats(&self) -> &FuseSpecStats {
        &self.stats
    }

    /// Returns `true` when a valid provisional draft from the previous unified pass is ready,
    /// allowing the caller to skip running a standalone draft pass this round.
    #[must_use]
    pub const fn has_pending_provisional(&self) -> bool {
        self.pending_provisional.is_some()
    }

    /// Consumes the cached provisional draft if available.
    pub fn take_pending_provisional(&mut self) -> Option<ProvisionalDraft> {
        self.pending_provisional.take()
    }

    /// Plans whether the current round should run as a unified verify+provisional-draft pass or
    /// a separate adaptive-width verify pass.
    #[must_use]
    pub fn plan_round(
        &self,
        draft_features: &[DraftTokenFeatures],
        validator: &MicroValidator,
        cost: &UnifiedCostModel,
    ) -> RoundPlan {
        let probs = validator.predict_probs(draft_features);
        if let Some(anchor) = validator.should_launch_provisional_draft(&probs, cost) {
            let verify_w = anchor + 1;
            let mut lora_mask = Vec::with_capacity(verify_w + cost.provisional_width);
            lora_mask.resize(verify_w, false);
            lora_mask.resize(verify_w + cost.provisional_width, true);
            RoundPlan::Unified {
                verify_draft_len: anchor,
                provisional_width: cost.provisional_width,
                lora_mask,
            }
        } else {
            let k_opt = validator.optimal_verify_width(&probs, &cost.verify_cost);
            RoundPlan::Separate {
                verify_draft_len: k_opt,
            }
        }
    }

    /// Commits one verified round losslessly against target predictions `target_preds[0..=k]`
    /// (where `target_preds[i]` is the target model's exact next-token prediction after seeing
    /// `[..., anchor_tok, draft_0, ..., draft_{i-1}]`).
    ///
    /// - Emits `[draft_0, ..., draft_{accepted-1}, target_preds[accepted]]` (always exact!).
    /// - Updates `validator` online via [`MicroValidator::observe_outcome`].
    /// - If `plan` was [`RoundPlan::Unified`] and `provisional_out` matches the exact accepted
    ///   boundary, caches it for the next round (saving a standalone draft pass); otherwise
    ///   cleanly discards it.
    pub fn commit_round(
        &mut self,
        obs: RoundObservation<'_>,
        validator: &mut MicroValidator,
    ) -> RoundCommit {
        let k = obs.plan.verify_draft_len().min(obs.draft_tokens.len());
        assert!(
            obs.target_preds.len() > k,
            "target_preds len ({}) must be > verify_draft_len ({k})",
            obs.target_preds.len()
        );

        let mut accepted = 0usize;
        while accepted < k && obs.draft_tokens[accepted] == obs.target_preds[accepted] {
            accepted += 1;
        }
        let bonus_tok = obs.target_preds[accepted];

        let mut emitted = Vec::with_capacity(accepted + 1);
        emitted.extend_from_slice(&obs.draft_tokens[..accepted]);
        emitted.push(bonus_tok);

        // Online calibration update on the verified slice.
        let feat_len = k.min(obs.draft_features.len());
        validator.observe_outcome(&obs.draft_features[..feat_len], accepted.min(feat_len));

        self.stats.rounds += 1;
        self.stats.total_emitted_tokens += emitted.len() as u64;
        self.stats.total_accepted_drafts += accepted as u64;
        self.stats.total_verified_drafts += k as u64;
        if obs.reused_provisional_input {
            self.stats.draft_passes_saved += 1;
        }

        let mut provisional_hit = false;
        match obs.plan {
            RoundPlan::Unified { .. } => {
                self.stats.unified_rounds += 1;
                if let Some(prov) = obs.provisional_out {
                    let bonus_matches = prov.assumed_bonus_tok.is_none_or(|t| t == bonus_tok);
                    if accepted == prov.anchor_draft_len
                        && accepted == k
                        && bonus_matches
                        && !prov.draft_tokens.is_empty()
                    {
                        self.pending_provisional = Some(prov);
                        self.stats.provisional_hits += 1;
                        provisional_hit = true;
                    } else {
                        self.pending_provisional = None;
                        self.stats.provisional_misses += 1;
                    }
                } else {
                    self.pending_provisional = None;
                    self.stats.provisional_misses += 1;
                }
            }
            RoundPlan::Separate { .. } => {
                self.stats.separate_rounds += 1;
                self.pending_provisional = None;
            }
        }

        RoundCommit {
            emitted_tokens: emitted,
            accepted_drafts: accepted,
            provisional_hit,
            reused_provisional_input: obs.reused_provisional_input,
        }
    }
}

/// Analytical comparison between static-width separate speculation, adaptive-width separate
/// speculation, and FuseSpec unified verify+provisional-draft for a given cost model and
/// acceptance probability profile.
#[derive(Debug, Clone)]
pub struct FuseSpecComparison {
    /// Static-`K` separate verify+draft throughput (tokens/s).
    pub static_separate_tok_per_s: f64,
    /// Adaptive-`K*` separate verify+draft throughput (tokens/s).
    pub adaptive_separate_tok_per_s: f64,
    /// Best FuseSpec throughput (unified when profitable, otherwise adaptive separate) (tokens/s).
    pub fusespec_tok_per_s: f64,
    /// Speedup of FuseSpec over static-`K` separate decoding.
    pub speedup_vs_static: f64,
    /// Speedup of FuseSpec over adaptive-`K*` separate decoding.
    pub speedup_vs_adaptive: f64,
    /// Optimal adaptive separate draft count `K*`.
    pub adaptive_verify_width: usize,
    /// Chosen unified provisional anchor (`None` when separate wins).
    pub chosen_provisional_anchor: Option<usize>,
    /// Provisional hit probability `S[anchor]` (or `0.0` if separate wins).
    pub provisional_hit_prob: f64,
    /// Latency of the unified forward pass `T(W_v + W_d)` (ms) at chosen anchor (or `adaptive_verify_width`).
    pub unified_pass_ms: f64,
    /// Latency of one separate round `T(W_v) + T_draft` (ms) at `adaptive_verify_width`.
    pub separate_round_ms: f64,
    /// Whether FuseSpec unified drafting strictly beats separate verify+draft.
    pub unified_wins: bool,
}

impl fmt::Display for FuseSpecComparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "static={:.1} tok/s | adaptive(k={})={:.1} tok/s | fusespec={:.1} tok/s \
             (vs_static={:.2}x, vs_adapt={:.2}x, anchor={:?}, p_hit={:.2}, unified_wins={})",
            self.static_separate_tok_per_s,
            self.adaptive_verify_width,
            self.adaptive_separate_tok_per_s,
            self.fusespec_tok_per_s,
            self.speedup_vs_static,
            self.speedup_vs_adaptive,
            self.chosen_provisional_anchor,
            self.provisional_hit_prob,
            self.unified_wins,
        )
    }
}

/// Computes exact analytical throughput and speedup comparing static separate speculation,
/// adaptive separate speculation, and FuseSpec unified verify+provisional-draft.
#[must_use]
pub fn compare_fusespec_vs_separate(
    probs: &[f64],
    cost: &UnifiedCostModel,
    static_k: usize,
) -> FuseSpecComparison {
    let validator = MicroValidator::default();
    let surv = MicroValidator::survival_probs(probs);
    let k_static = static_k.min(probs.len());

    let e_static = 1.0 + validator.expected_accepted(&probs[..k_static]);
    let t_static = if k_static == 0 {
        cost.verify_cost.latency_ms(1)
    } else {
        cost.separate_round_ms(k_static + 1)
    };
    let static_separate_tok_per_s = 1_000.0 * e_static / t_static.max(1e-9);

    // Best separate adaptive k* accounting for standalone draft latency when k > 0.
    let mut best_k_sep = 0usize;
    let mut best_sep_rate_ms = 1.0 / cost.verify_cost.latency_ms(1).max(1e-9);
    let mut exp_acc = 0.0_f64;
    for (k, &s_k) in surv.iter().enumerate().skip(1) {
        exp_acc += s_k;
        let rate = (1.0 + exp_acc) / cost.separate_round_ms(k + 1).max(1e-9);
        if rate > best_sep_rate_ms {
            best_sep_rate_ms = rate;
            best_k_sep = k;
        }
    }
    let adaptive_separate_tok_per_s = 1_000.0 * best_sep_rate_ms;
    let separate_round_ms = if best_k_sep == 0 {
        cost.verify_cost.latency_ms(1)
    } else {
        cost.separate_round_ms(best_k_sep + 1)
    };

    let chosen_anchor = validator.should_launch_provisional_draft(probs, cost);
    let (fusespec_tok_per_s, provisional_hit_prob, unified_pass_ms, unified_wins) =
        if let Some(a) = chosen_anchor {
            let p_hit = surv[a];
            let e_uni = 1.0 + validator.expected_accepted(&probs[..a]);
            let t_pass = cost.unified_pass_ms(a + 1, cost.provisional_width);
            let t_eff = t_pass + (1.0 - p_hit) * cost.separate_draft_ms;
            let tps = 1_000.0 * e_uni / t_eff.max(1e-9);
            (tps, p_hit, t_pass, tps > adaptive_separate_tok_per_s)
        } else {
            let ref_w = best_k_sep.max(1) + 1;
            let t_pass = cost.unified_pass_ms(ref_w, cost.provisional_width);
            (adaptive_separate_tok_per_s, 0.0, t_pass, false)
        };

    FuseSpecComparison {
        static_separate_tok_per_s,
        adaptive_separate_tok_per_s,
        fusespec_tok_per_s,
        speedup_vs_static: fusespec_tok_per_s / static_separate_tok_per_s.max(1e-9),
        speedup_vs_adaptive: fusespec_tok_per_s / adaptive_separate_tok_per_s.max(1e-9),
        adaptive_verify_width: best_k_sep,
        chosen_provisional_anchor: chosen_anchor,
        provisional_hit_prob,
        unified_pass_ms,
        separate_round_ms,
        unified_wins,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_experts_occupancy_matches_boundary_cases() {
        assert!((expected_unique_experts(128, 8, 1) - 8.0).abs() < 1e-9);
        assert!(expected_unique_experts(128, 8, 8) > 45.0);
        assert!(expected_unique_experts(128, 8, 16) > expected_unique_experts(128, 8, 8));
        assert!(expected_unique_experts(128, 8, 16) < 128.0);
    }

    #[test]
    fn micro_validator_online_calibration_reduces_brier() {
        let mut validator = MicroValidator::with_hyperparams(0.12, 0.99);
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_f64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };

        let mut early_brier_sum = 0.0_f64;
        let mut late_brier_sum = 0.0_f64;
        let rounds = 400usize;

        for r in 0..rounds {
            let mut feats = Vec::with_capacity(6);
            let mut true_probs = Vec::with_capacity(6);
            for d in 0..6 {
                let top1 = (0.25 + 0.70 * next_f64()) as f32;
                let margin = (top1 * (0.2 + 0.7 * next_f64() as f32)).min(top1);
                let entropy = (1.0 - top1) * 3.5;
                feats.push(DraftTokenFeatures {
                    top1_prob: top1,
                    top1_top2_margin: margin,
                    entropy,
                    depth: d,
                });
                // Ground-truth acceptance depends strongly on top1_prob & margin, negatively on entropy.
                let z = -1.8 + 4.5 * f64::from(top1) + 1.5 * f64::from(margin)
                    - 0.7 * f64::from(entropy)
                    - 0.08 * d as f64;
                true_probs.push(sigmoid(z));
            }

            let preds = validator.predict_probs(&feats);
            let mut accepted = 0usize;
            for &tp in &true_probs {
                if next_f64() < tp {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let n_obs = (accepted + 1).min(feats.len());
            let mut round_brier = 0.0_f64;
            for (i, &p) in preds.iter().take(n_obs).enumerate() {
                let y = if i < accepted { 1.0 } else { 0.0 };
                round_brier += (p - y) * (p - y);
            }
            round_brier /= n_obs as f64;
            if r < 40 {
                early_brier_sum += round_brier;
            } else if r >= rounds - 80 {
                late_brier_sum += round_brier;
            }

            validator.observe_outcome(&feats, accepted);
        }

        let early_brier = early_brier_sum / 40.0;
        let late_brier = late_brier_sum / 80.0;
        assert!(
            late_brier < early_brier,
            "expected online calibration to reduce Brier score: early={early_brier:.4}, late={late_brier:.4}"
        );
        assert!(late_brier < 0.16, "late Brier too high: {late_brier:.4}");
    }

    #[test]
    fn dense_kv_bound_wins_while_moe_expert_explosion_erodes_unified_gain() {
        let probs = [0.94, 0.92, 0.90, 0.88, 0.85, 0.82];

        // Dense 30B-class model at 16K context: T(W=1..12) nearly flat (~13ms), separate DSpark
        // draft at 16K context ~6.5ms.
        let dense_cost = UnifiedCostModel {
            verify_cost: VerifyCostModel::dense_at_context(
                10.0, 262_144, 1_500.0, 16_384, 16, 0.15, 0.8,
            ),
            separate_draft_ms: 6.5,
            lora_overhead_per_tok_ms: 0.05,
            provisional_width: 4,
        };
        let dense_cmp = compare_fusespec_vs_separate(&probs, &dense_cost, 6);
        assert!(
            dense_cmp.unified_wins,
            "expected FuseSpec to win on dense 16K KV-bound regime: {dense_cmp}"
        );
        assert!(
            dense_cmp.speedup_vs_adaptive > 1.08,
            "expected >1.08x speedup on dense 16K KV-bound regime: {dense_cmp}"
        );

        // Sparse MoE (N=128, k=8): doubling verify width nearly doubles unique expert reads U(w),
        // while lightweight DFlash draft is cheap (~2.5ms) -> unified pass loses!
        let moe_cost = UnifiedCostModel {
            verify_cost: VerifyCostModel::Moe {
                t_fixed_ms: 3.0,
                t_per_unique_expert_ms: 0.35,
                num_experts: 128,
                top_k_experts: 8,
                per_tok_attn_ms: 0.05,
            },
            separate_draft_ms: 2.5,
            lora_overhead_per_tok_ms: 0.05,
            provisional_width: 4,
        };
        let moe_cmp = compare_fusespec_vs_separate(&probs, &moe_cost, 6);
        assert!(
            !moe_cmp.unified_wins,
            "expected MoE unique-expert explosion to erode FuseSpec unified gain: {moe_cmp}"
        );
        assert!(moe_cmp.speedup_vs_adaptive <= 1.0 + 1e-9);
    }

    #[test]
    fn schedule_is_exact_lossless_on_hit_and_miss() {
        let mut sched = FuseSpecSchedule::new();
        let mut val = MicroValidator::default();
        let dense_cost = UnifiedCostModel {
            verify_cost: VerifyCostModel::Dense {
                t_base_ms: 12.0,
                per_tok_ms: 0.12,
                compute_knee: 16,
                knee_slope_ms: 0.7,
            },
            separate_draft_ms: 4.0,
            lora_overhead_per_tok_ms: 0.04,
            provisional_width: 3,
        };
        let hi_feats: Vec<DraftTokenFeatures> = (0..4)
            .map(|d| DraftTokenFeatures {
                top1_prob: 0.97,
                top1_top2_margin: 0.94,
                entropy: 0.05,
                depth: d,
            })
            .collect();

        let plan = sched.plan_round(&hi_feats, &val, &dense_cost);
        assert!(plan.is_unified());
        let k = plan.verify_draft_len();

        // Hit case: all k drafts match target_preds[0..k], bonus matches assumed_bonus_tok.
        let draft: Vec<u32> = (10..10 + k as u32).collect();
        let mut target = draft.clone();
        target.push(99);
        let prov = ProvisionalDraft {
            anchor_draft_len: k,
            assumed_bonus_tok: Some(99),
            draft_tokens: vec![201, 202, 203],
            features: hi_feats[..3].to_vec(),
        };
        let c1 = sched.commit_round(
            RoundObservation {
                plan: &plan,
                draft_tokens: &draft,
                draft_features: &hi_feats,
                target_preds: &target,
                reused_provisional_input: false,
                provisional_out: Some(prov),
            },
            &mut val,
        );
        assert!(c1.provisional_hit);
        assert_eq!(c1.emitted_tokens, target);
        assert!(sched.has_pending_provisional());

        // Next round consumes provisional draft and hits a mismatch at index 1 -> lossless correction!
        let reused = sched
            .take_pending_provisional()
            .expect("cached provisional");
        let plan2 = sched.plan_round(&reused.features, &val, &dense_cost);
        let k2 = plan2.verify_draft_len().min(reused.draft_tokens.len());
        let mut target2 = vec![0u32; k2 + 1];
        target2[0] = reused.draft_tokens[0];
        target2[1] = 777; // mismatch here!
        let c2 = sched.commit_round(
            RoundObservation {
                plan: &plan2,
                draft_tokens: &reused.draft_tokens,
                draft_features: &reused.features,
                target_preds: &target2,
                reused_provisional_input: true,
                provisional_out: None,
            },
            &mut val,
        );
        assert!(!c2.provisional_hit);
        assert_eq!(c2.accepted_drafts, 1);
        assert_eq!(c2.emitted_tokens, vec![reused.draft_tokens[0], 777]);
        assert!(!sched.has_pending_provisional());
        assert_eq!(sched.stats().draft_passes_saved, 1);
    }
}
