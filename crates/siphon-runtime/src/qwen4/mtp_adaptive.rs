//! Online confidence-gated dynamic-K controller for Qwen 4 bundled MTP speculative decoding.
//!
//! Uses exact renewal-reward stopping (`E[extra_toks] > R_global * marginal_ms`) backed by:
//! - Online per-depth confidence calibration (`scale[d] = EMA(hit[d]) / EMA(conf[d])`, updated
//!   only on accepted prefixes so it tracks the true conditional probability `P(A_d | A_<d)`).
//! - Online GPU-agnostic wall-clock timing model anchored to Qwen 4's unique-expert growth curve
//!   `U(w) = 256 * (1 - (31/32)^w)`, so the controller self-tunes on RTX 5090, RTX 4090, BF16,
//!   FP8, NVFP4, and short/long-context QSA regimes without hardcoded per-GPU constants.

/// Maximum speculative MTP draft tokens per round (`MAX_QWEN4_VERIFY - 1 = 7`).
pub const MAX_QWEN4_DRAFT: usize = 7;

/// Default speculative MTP draft cap per round when adaptive early stopping is active.
/// Set to `7` (`MAX_QWEN4_DRAFT`) so chain-tuned MTP weights (e.g., Dec 7 Qwen4-35B-A3B MTP)
/// can stretch to `K=6..7` on high-acceptance math/code runs while online renewal-reward
/// stopping keeps harder prose/branching prompts near `K=2..3`.
pub const DEFAULT_QWEN4_DRAFT: usize = 7;

/// Upper bound on adaptive draft depth in sampled (`temperature > 0`) mode, where depth is
/// chosen from the online per-depth acceptance curve and learned GPU timing model. Matches
/// [`MAX_QWEN4_DRAFT`] so chain-tuned MTP weights can stretch to `K=6..7` on high-acceptance
/// code/math runs while low-acceptance prompts stay near `K=2..3`.
pub(crate) const MAX_SAMPLED_ADAPTIVE_DRAFT: usize = MAX_QWEN4_DRAFT;

/// Normalized Qwen 4 unique-expert growth curve `u(w) = (1 - (31/32)^w) / (1 - (31/32)^2) - 1`
/// for verify widths `w = 2..=8` (`index = w - 2`).
const U_CURVE: [f64; MAX_QWEN4_DRAFT] = build_u_curve();

const fn build_u_curve() -> [f64; MAX_QWEN4_DRAFT] {
    let r = 31.0 / 32.0;
    let denom = 1.0 + r;
    let mut out = [0.0_f64; MAX_QWEN4_DRAFT];
    let mut rw = r * r;
    let mut i = 1;
    while i < MAX_QWEN4_DRAFT {
        out[i] = out[i - 1] + rw / denom;
        rw *= r;
        i += 1;
    }
    out
}

/// Prior conditional acceptance rates by draft depth `0..MAX_QWEN4_DRAFT`.
/// Depths `0..=1` stay high (depth 0 uses the target's exact hidden state); depths `>= 2`
/// taper slightly faster to reflect 1-layer recursive MTP drift before online data arrives.
const PRIOR_HIT: [f64; MAX_QWEN4_DRAFT] = [0.76, 0.70, 0.56, 0.48, 0.42, 0.38, 0.34];

/// Prior raw MTP top-1 softmax confidences by draft depth `0..MAX_QWEN4_DRAFT`.
/// Ratios `PRIOR_HIT / PRIOR_CONF` start conservatively (`0.95` at depth 0 tapering down at
/// deeper recursive depths) to account for 1-layer recursive hidden-state drift.
const PRIOR_CONF: [f64; MAX_QWEN4_DRAFT] = [0.80, 0.82, 0.82, 0.80, 0.78, 0.76, 0.74];

/// Pseudo-count weight for the depth calibration prior.
const CALIB_PRIOR_WEIGHT: f64 = 4.0;

/// Initial dimensionless timing ratios relative to `verify(W=2)` latency.
const PRIOR_VERIFY_BASE_MS: f64 = 2.90;
const PRIOR_SLOPE_RATIO: f64 = 0.165;
const PRIOR_DRAFT_RATIO: f64 = 0.032;
const PRIOR_PHASE_C_RATIO: f64 = 0.055;
const PRIOR_DECODE_1_RATIO: f64 = 0.720;

/// Maximum conservative threshold for skipping `W=2` verify in favor of `W=1` plain decode.
const MAX_PLAIN_SKIP_THRESH: f64 = 0.25;

/// Snapshot of online adaptive MTP diagnostics (draft-depth histogram + learned GPU timing model).
#[derive(Debug, Clone, Copy)]
pub struct MtpAdaptiveStats {
    /// Rounds executed at each drafted token count `k = 0..=MAX_QWEN4_DRAFT`.
    pub k_hist: [usize; MAX_QWEN4_DRAFT + 1],
    /// Learned plain 1-token target decode latency (ms).
    pub t_decode_1_ms: f64,
    /// Learned `W=2` target verify latency (ms).
    pub t_verify_base_ms: f64,
    /// Learned verify latency slope per normalized unique-expert unit `u(w)` (ms).
    pub t_verify_slope_ms: f64,
    /// Learned single sequential MTP draft step latency (ms).
    pub t_draft_ms: f64,
    /// Learned overlapped post-verify commit + fused `T1` latency (ms).
    pub t_phase_c_ms: f64,
    /// Current renewal-reward global throughput estimate (`tok/ms`).
    pub global_tok_per_ms: f64,
}

#[inline]
const fn u_curve(w: usize) -> f64 {
    if w <= 2 {
        0.0
    } else if w - 2 < MAX_QWEN4_DRAFT {
        U_CURVE[w - 2]
    } else {
        U_CURVE[MAX_QWEN4_DRAFT - 1]
    }
}

/// Self-calibrating monotonic GPU timing model for bundled MTP rounds.
#[derive(Debug, Clone)]
struct MtpTimingModel {
    initialized: bool,
    t_verify_base: f64,
    t_verify_slope: f64,
    t_draft: f64,
    t_phase_c: f64,
    t_decode_1: f64,
    /// Bitmask of directly measured scalar timings: bit 0 = draft, bit 1 = phase_c, bit 2 = decode_1.
    measured_bits: u8,
    w_ema: [f64; MAX_QWEN4_DRAFT],
    w_cnt: [u32; MAX_QWEN4_DRAFT],
    last_sparse: Option<bool>,
}

const MEASURED_DRAFT: u8 = 1 << 0;
const MEASURED_PHASE_C: u8 = 1 << 1;
const MEASURED_DECODE_1: u8 = 1 << 2;

impl Default for MtpTimingModel {
    fn default() -> Self {
        Self {
            initialized: false,
            t_verify_base: PRIOR_VERIFY_BASE_MS,
            t_verify_slope: PRIOR_SLOPE_RATIO * PRIOR_VERIFY_BASE_MS,
            t_draft: PRIOR_DRAFT_RATIO * PRIOR_VERIFY_BASE_MS,
            t_phase_c: PRIOR_PHASE_C_RATIO * PRIOR_VERIFY_BASE_MS,
            t_decode_1: PRIOR_DECODE_1_RATIO * PRIOR_VERIFY_BASE_MS,
            measured_bits: 0,
            w_ema: [0.0; MAX_QWEN4_DRAFT],
            w_cnt: [0; MAX_QWEN4_DRAFT],
            last_sparse: None,
        }
    }
}

impl MtpTimingModel {
    #[must_use]
    fn verify_ms(&self, w: usize) -> f64 {
        self.t_verify_base + self.t_verify_slope * u_curve(w)
    }

    #[must_use]
    fn round_ms(&self, k: usize) -> f64 {
        if k == 0 {
            // Plain 1-token decode + next round's unfused step-0 draft.
            self.t_decode_1 + self.t_draft
        } else {
            self.t_phase_c + ((k - 1) as f64) * self.t_draft + self.verify_ms(k + 1)
        }
    }

    /// Steady-state round latency (ms) in sampled mode (overlapped Phase C + `k - 1` sequential
    /// drafts + `verify(k + 1)` when `T1` is fused into Phase C).
    #[must_use]
    fn sampled_round_ms(&self, k: usize) -> f64 {
        self.t_phase_c + (k.saturating_sub(1) as f64) * self.t_draft + self.verify_ms(k + 1)
    }

    /// Marginal steady-state round latency (ms) of drafting one additional token (`m -> m + 1`).
    #[must_use]
    fn marginal_ms(&self, drafted: usize) -> f64 {
        let du = u_curve(drafted + 2) - u_curve(drafted + 1);
        self.t_draft + self.t_verify_slope * du
    }

    /// Net latency saved (ms) by dropping from `k = 1` (`W = 2` verify) to `k = 0` (`W = 1` decode).
    #[must_use]
    fn skip_saving_ms(&self) -> f64 {
        (self.round_ms(1) - self.round_ms(0)).max(0.0)
    }

    /// Incorporates a clean (non-graph-capture) `verify_graphs(w)` timing measurement.
    /// Returns `true` on the first clean initialization so the caller can re-anchor `ema_round_ms`.
    fn observe_verify(&mut self, w: usize, ms: f64, sparse: bool) -> bool {
        if !ms.is_finite()
            || !(0.05..=500.0).contains(&ms)
            || !(2..=MAX_QWEN4_DRAFT + 1).contains(&w)
        {
            return false;
        }
        let idx = w - 2;
        if self.last_sparse != Some(sparse) {
            self.w_cnt = [0; MAX_QWEN4_DRAFT];
            self.last_sparse = Some(sparse);
        }
        if !self.initialized {
            let base = ms / (1.0 + PRIOR_SLOPE_RATIO * u_curve(w));
            self.t_verify_base = base;
            self.t_verify_slope = PRIOR_SLOPE_RATIO * base;
            if self.measured_bits & MEASURED_DRAFT == 0 {
                self.t_draft = PRIOR_DRAFT_RATIO * base;
            }
            if self.measured_bits & MEASURED_PHASE_C == 0 {
                self.t_phase_c = PRIOR_PHASE_C_RATIO * base;
            }
            if self.measured_bits & MEASURED_DECODE_1 == 0 {
                self.t_decode_1 = PRIOR_DECODE_1_RATIO * base;
            }
            self.w_ema[idx] = ms;
            self.w_cnt[idx] = 1;
            self.initialized = true;
            return true;
        }

        let pred = self.verify_ms(w);
        if ms > pred * 3.0 || ms < pred * 0.25 {
            return false;
        }

        self.w_cnt[idx] = self.w_cnt[idx].saturating_add(1);
        let a_w = (1.0 / f64::from(self.w_cnt[idx])).max(0.20);
        if self.w_cnt[idx] == 1 {
            self.w_ema[idx] = ms;
        } else {
            self.w_ema[idx] = (1.0 - a_w) * self.w_ema[idx] + a_w * ms;
        }

        let implied_base = (ms - self.t_verify_slope * u_curve(w)).max(0.20 * self.t_verify_base);
        let alpha_base = match w {
            2 => 0.18,
            3 => 0.10,
            _ => 0.05,
        };
        self.t_verify_base = (1.0 - alpha_base) * self.t_verify_base + alpha_base * implied_base;

        // Refine slope from the widest-separated pair `(w, w_other)` once both widths have >= 2
        // clean samples, preventing a single noisy first observation at a rare width from skewing
        // the slope.
        if self.w_cnt[idx] >= 2 {
            let mut best_other: Option<usize> = None;
            let mut best_span = 0usize;
            for (o_idx, &cnt) in self.w_cnt.iter().enumerate() {
                if o_idx != idx && cnt >= 2 {
                    let span = idx.abs_diff(o_idx);
                    if span > best_span {
                        best_span = span;
                        best_other = Some(o_idx);
                    }
                }
            }
            if let Some(o_idx) = best_other {
                let du = u_curve(w) - u_curve(o_idx + 2);
                if du.abs() > 1e-6 {
                    let raw_slope = (self.w_ema[idx] - self.w_ema[o_idx]) / du;
                    let clamped =
                        raw_slope.clamp(0.04 * self.t_verify_base, 0.50 * self.t_verify_base);
                    self.t_verify_slope = 0.88 * self.t_verify_slope + 0.12 * clamped;
                }
            }
        }
        false
    }

    fn observe_draft_step(&mut self, ms: f64) {
        if !ms.is_finite() || !(0.01..=50.0).contains(&ms) {
            return;
        }
        if self.measured_bits & MEASURED_DRAFT == 0 {
            self.t_draft = ms;
            self.measured_bits |= MEASURED_DRAFT;
            return;
        }
        if ms <= self.t_draft * 3.0 {
            let lo = 0.01 * self.t_verify_base;
            let hi = 0.40 * self.t_verify_base;
            self.t_draft = (0.85 * self.t_draft + 0.15 * ms).clamp(lo, hi);
        }
    }

    fn observe_phase_c(&mut self, ms: f64) {
        if !ms.is_finite() || !(0.01..=50.0).contains(&ms) {
            return;
        }
        if self.measured_bits & MEASURED_PHASE_C == 0 {
            self.t_phase_c = ms;
            self.measured_bits |= MEASURED_PHASE_C;
            return;
        }
        if ms <= self.t_phase_c * 3.0 {
            let lo = 0.02 * self.t_verify_base;
            let hi = 0.50 * self.t_verify_base;
            self.t_phase_c = (0.85 * self.t_phase_c + 0.15 * ms).clamp(lo, hi);
        }
    }

    fn observe_plain_decode(&mut self, ms: f64, sparse: bool) {
        if !ms.is_finite() || !(0.05..=500.0).contains(&ms) {
            return;
        }
        if self.last_sparse.is_some_and(|prev| prev != sparse) {
            self.w_cnt = [0; MAX_QWEN4_DRAFT];
            self.last_sparse = Some(sparse);
        }
        if self.measured_bits & MEASURED_DECODE_1 == 0 {
            self.t_decode_1 = ms;
            self.measured_bits |= MEASURED_DECODE_1;
            return;
        }
        if ms <= self.t_decode_1 * 3.0 && ms >= self.t_decode_1 * 0.25 {
            self.t_decode_1 = 0.85 * self.t_decode_1 + 0.15 * ms;
        }
    }
}

/// Online confidence-gated dynamic-K controller for Qwen 4 bundled MTP speculative decoding.
#[derive(Debug, Clone)]
pub(crate) struct MtpAdaptiveController {
    timing: MtpTimingModel,
    ema_hit: [f64; MAX_QWEN4_DRAFT],
    ema_conf: [f64; MAX_QWEN4_DRAFT],
    depth_obs: [u32; MAX_QWEN4_DRAFT],
    sampled_rounds: u32,
    last_tested_round: [u32; MAX_QWEN4_DRAFT],
    ema_emitted_toks: f64,
    ema_round_ms: f64,
    k_hist: [usize; MAX_QWEN4_DRAFT + 1],
}

impl Default for MtpAdaptiveController {
    fn default() -> Self {
        let timing = MtpTimingModel::default();
        let ema_round_ms = timing.round_ms(2);
        Self {
            timing,
            ema_hit: PRIOR_HIT,
            ema_conf: PRIOR_CONF,
            depth_obs: [0; MAX_QWEN4_DRAFT],
            sampled_rounds: 0,
            last_tested_round: [0; MAX_QWEN4_DRAFT],
            ema_emitted_toks: 2.25,
            ema_round_ms,
            k_hist: [0; MAX_QWEN4_DRAFT + 1],
        }
    }
}

impl MtpAdaptiveController {
    /// Resets per-sequence acceptance statistics and histogram while preserving the learned
    /// GPU hardware timing model (`t_verify_base`, `t_verify_slope`, `t_draft`, `t_phase_c`,
    /// `t_decode_1`) across requests.
    pub(crate) fn reset_sequence(&mut self) {
        self.ema_hit = PRIOR_HIT;
        self.ema_conf = PRIOR_CONF;
        self.depth_obs = [0; MAX_QWEN4_DRAFT];
        self.sampled_rounds = 0;
        self.last_tested_round = [0; MAX_QWEN4_DRAFT];
        self.ema_emitted_toks = 2.25;
        self.ema_round_ms = self.timing.round_ms(2);
        self.k_hist = [0; MAX_QWEN4_DRAFT + 1];
    }

    /// Maps raw MTP top-1 softmax probability at `depth` (`0..MAX_QWEN4_DRAFT`) to a calibrated
    /// conditional target acceptance probability `P(accept_depth | accept_<depth)`.
    #[must_use]
    pub(crate) fn calibrate_conf(&self, depth: usize, raw_conf: f32) -> f64 {
        let d = depth.min(MAX_QWEN4_DRAFT - 1);
        let c = f64::from(raw_conf).clamp(0.0, 1.0);
        let scale = (self.ema_hit[d] / self.ema_conf[d].max(0.05)).clamp(0.35, 1.05);
        (c * scale).clamp(0.0, 0.995)
    }

    /// Maps raw MTP sampled-token softmax probability `P_draft(tok)` at `depth` to a calibrated
    /// conditional coupled Gumbel-max acceptance probability `P(accept_depth | accept_<depth)`.
    /// Uses an affine floor `0.20 + 0.80 * c` so moderate-entropy draws retain nonzero coupled
    /// acceptance while ultra-low-confidence draws (`c < 0.08`) can still skip to `k = 0` plain
    /// decode; `scale = ema_hit[d] / ema_conf[d]` self-calibrates online.
    #[must_use]
    pub(crate) fn calibrate_sampled_conf(&self, depth: usize, raw_conf: f32) -> f64 {
        let d = depth.min(MAX_QWEN4_DRAFT - 1);
        let c = f64::from(raw_conf).clamp(0.0, 1.0);
        let eff = 0.20 + 0.80 * c;
        let scale = (self.ema_hit[d] / self.ema_conf[d].max(0.05)).clamp(0.35, 1.35);
        (eff * scale).clamp(0.05, 0.995)
    }

    #[must_use]
    fn predict_next_accept(&self, next_depth: usize, prev_p: f64) -> f64 {
        let d = next_depth.min(MAX_QWEN4_DRAFT - 1);
        if d <= 1 {
            let empirical = self.ema_hit[d].clamp(0.15, 0.95);
            (0.55 * empirical + 0.45 * (prev_p * 0.92)).clamp(0.15, 0.95)
        } else {
            // Recursive depths `>= 2` weight the observed per-depth hit rate more heavily so
            // low-depth-2 workloads (e.g. math reasoning) avoid over-drafting while high-accept
            // code/boilerplate runs still draft deep.
            let empirical = self.ema_hit[d].clamp(0.10, 0.95);
            (0.65 * empirical + 0.35 * (prev_p * 0.85)).clamp(0.10, 0.95)
        }
    }

    #[must_use]
    fn global_rate(&self) -> f64 {
        self.ema_emitted_toks / self.ema_round_ms.max(0.1)
    }

    /// Returns `true` when `T1` confidence `p0` is so low that running plain 1-token decode
    /// (`k = 0`) beats verifying `[root, T1]` (`k = 1`, `W = 2`).
    #[must_use]
    pub(crate) fn should_skip_to_plain_decode(&self, p0: f64) -> bool {
        let saving_ms = self.timing.skip_saving_ms();
        if saving_ms <= 0.05 {
            return false;
        }
        let thresh = (self.global_rate() * saving_ms).min(MAX_PLAIN_SKIP_THRESH);
        p0 < thresh
    }

    /// Renewal-reward optimal stopping rule: returns `true` iff drafting one more token
    /// (`drafted -> drafted + 1`) has strictly positive expected throughput surplus over stopping.
    #[must_use]
    pub(crate) fn should_continue(
        &self,
        drafted: usize,
        survival: f64,
        last_p: f64,
        k_max: usize,
    ) -> bool {
        if drafted == 0 || drafted >= k_max.min(MAX_QWEN4_DRAFT) {
            return false;
        }
        let next_p = self.predict_next_accept(drafted, last_p);
        let expected_gain = survival * next_p;
        let required_gain = self.global_rate() * self.timing.marginal_ms(drafted);
        expected_gain > required_gain
    }

    /// Selects the optimal draft depth `k in 1..=k_max.min(MAX_SAMPLED_ADAPTIVE_DRAFT)` for
    /// sampled (`temperature > 0`) speculative rounds by maximizing expected renewal-reward
    /// throughput `E[toks(k)] / sampled_round_ms(k)` using the online per-depth conditional
    /// acceptance curve (with a small decaying exploration bonus on lightly observed depths).
    #[must_use]
    pub(crate) fn choose_sampled_k(&self, k_max: usize) -> usize {
        let cap = k_max.min(MAX_SAMPLED_ADAPTIVE_DRAFT);
        if cap <= 1 {
            return cap;
        }
        let mut best_k = 1usize;
        let mut best_rate = -1.0_f64;
        let mut survival = 1.0_f64;
        let mut expected_toks = 1.0_f64;
        for d in 0..cap {
            let stale = self
                .sampled_rounds
                .saturating_sub(self.last_tested_round[d]);
            let bonus = (0.08 / (1.0 + f64::from(self.depth_obs[d])).sqrt()
                + 0.03 * f64::from(stale).sqrt())
            .min(0.28);
            let p_d = (self.ema_hit[d] + bonus).clamp(0.05, 0.96);
            survival *= p_d;
            expected_toks += survival;
            let k = d + 1;
            let rate = expected_toks / self.timing.sampled_round_ms(k).max(0.1);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub(crate) fn observe_draft_step(&mut self, ms: f64) {
        self.timing.observe_draft_step(ms);
    }

    pub(crate) fn observe_phase_c(&mut self, ms: f64) {
        self.timing.observe_phase_c(ms);
    }

    #[must_use]
    pub(crate) const fn estimated_draft_ms(&self) -> f64 {
        self.timing.t_draft
    }

    /// Records a `k = 0` plain-decode skip round.
    pub(crate) fn record_plain_decode(&mut self, ms: f64, clean_timing: bool, sparse: bool) {
        self.k_hist[0] += 1;
        if clean_timing {
            self.timing.observe_plain_decode(ms, sparse);
        }
        let a = 0.12;
        self.ema_emitted_toks = (1.0 - a) * self.ema_emitted_toks + a * 1.0;
        self.ema_round_ms = (1.0 - a) * self.ema_round_ms + a * self.timing.round_ms(0);
    }

    /// Records a completed speculative round (`drafted >= 1`), updating both the timing model
    /// (when `verify_ms_clean` is `Some`) and per-depth conditional acceptance calibration.
    pub(crate) fn record_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        raw_confs: &[Option<f32>],
        verify_ms_clean: Option<f64>,
        sparse_verify: bool,
    ) {
        let hist_idx = drafted.min(MAX_QWEN4_DRAFT);
        self.k_hist[hist_idx] += 1;

        let mut just_initialized = false;
        if let Some(v_ms) = verify_ms_clean {
            just_initialized = self.timing.observe_verify(drafted + 1, v_ms, sparse_verify);
        }

        if drafted > 0 {
            let max_tested = accepted.min(drafted - 1);
            for d in 0..=max_tested {
                if let Some(Some(raw_c)) = raw_confs.get(d).copied() {
                    let hit = if accepted > d { 1.0 } else { 0.0 };
                    self.depth_obs[d] = self.depth_obs[d].saturating_add(1);
                    let a = (1.0 / (CALIB_PRIOR_WEIGHT + f64::from(self.depth_obs[d]))).max(0.08);
                    self.ema_hit[d] = (1.0 - a) * self.ema_hit[d] + a * hit;
                    self.ema_conf[d] =
                        (1.0 - a) * self.ema_conf[d] + a * f64::from(raw_c).clamp(0.0, 1.0);
                }
            }
        }

        let keep = (accepted + 1) as f64;
        let round_ms = self.timing.round_ms(drafted);
        if just_initialized {
            self.ema_round_ms = round_ms;
        } else {
            let a = 0.12;
            self.ema_emitted_toks = (1.0 - a) * self.ema_emitted_toks + a * keep;
            self.ema_round_ms = (1.0 - a) * self.ema_round_ms + a * round_ms;
        }
    }

    /// Records a completed confidence-gated sampled speculative round (`drafted >= 1`), updating
    /// the learned timing model and affine-floored per-depth confidence calibration.
    pub(crate) fn record_sampled_round_conf(
        &mut self,
        drafted: usize,
        accepted: usize,
        raw_confs: &[Option<f32>],
        verify_ms_clean: Option<f64>,
        sparse_verify: bool,
    ) {
        let hist_idx = drafted.min(MAX_QWEN4_DRAFT);
        self.k_hist[hist_idx] += 1;
        self.sampled_rounds = self.sampled_rounds.saturating_add(1);

        let mut just_initialized = false;
        if let Some(v_ms) = verify_ms_clean {
            just_initialized = self.timing.observe_verify(drafted + 1, v_ms, sparse_verify);
        }

        if drafted > 0 {
            let max_tested = accepted.min(drafted - 1);
            for d in 0..=max_tested {
                let hit = if accepted > d { 1.0 } else { 0.0 };
                self.depth_obs[d] = self.depth_obs[d].saturating_add(1);
                self.last_tested_round[d] = self.sampled_rounds;
                let a = (1.0 / (CALIB_PRIOR_WEIGHT + f64::from(self.depth_obs[d]))).max(0.08);
                self.ema_hit[d] = (1.0 - a) * self.ema_hit[d] + a * hit;
                if let Some(Some(raw_c)) = raw_confs.get(d).copied() {
                    let eff = 0.20 + 0.80 * f64::from(raw_c).clamp(0.0, 1.0);
                    self.ema_conf[d] = (1.0 - a) * self.ema_conf[d] + a * eff;
                }
            }
        }

        let keep = (accepted + 1) as f64;
        let round_ms = self.timing.sampled_round_ms(drafted);
        if just_initialized {
            self.ema_round_ms = round_ms;
        } else {
            let a = 0.12;
            self.ema_emitted_toks = (1.0 - a) * self.ema_emitted_toks + a * keep;
            self.ema_round_ms = (1.0 - a) * self.ema_round_ms + a * round_ms;
        }
    }

    /// Records a completed sampled speculative round (`drafted >= 1`), updating the learned
    /// timing model and empirical per-depth conditional acceptance rates without requiring
    /// greedy top-1 confidence scores.
    pub(crate) fn record_sampled_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        verify_ms_clean: Option<f64>,
        sparse_verify: bool,
    ) {
        let hist_idx = drafted.min(MAX_QWEN4_DRAFT);
        self.k_hist[hist_idx] += 1;
        self.sampled_rounds = self.sampled_rounds.saturating_add(1);

        let mut just_initialized = false;
        if let Some(v_ms) = verify_ms_clean {
            just_initialized = self.timing.observe_verify(drafted + 1, v_ms, sparse_verify);
        }

        if drafted > 0 {
            let max_tested = accepted.min(drafted - 1);
            for d in 0..=max_tested {
                let hit = if accepted > d { 1.0 } else { 0.0 };
                self.depth_obs[d] = self.depth_obs[d].saturating_add(1);
                self.last_tested_round[d] = self.sampled_rounds;
                let a = (1.0 / (CALIB_PRIOR_WEIGHT + f64::from(self.depth_obs[d]))).max(0.05);
                self.ema_hit[d] = (1.0 - a) * self.ema_hit[d] + a * hit;
            }
        }

        let keep = (accepted + 1) as f64;
        let round_ms = self.timing.sampled_round_ms(drafted);
        if just_initialized {
            self.ema_round_ms = round_ms;
        } else {
            let a = 0.12;
            self.ema_emitted_toks = (1.0 - a) * self.ema_emitted_toks + a * keep;
            self.ema_round_ms = (1.0 - a) * self.ema_round_ms + a * round_ms;
        }
    }

    #[must_use]
    pub(crate) fn stats(&self) -> MtpAdaptiveStats {
        MtpAdaptiveStats {
            k_hist: self.k_hist,
            t_decode_1_ms: self.timing.t_decode_1,
            t_verify_base_ms: self.timing.t_verify_base,
            t_verify_slope_ms: self.timing.t_verify_slope,
            t_draft_ms: self.timing.t_draft,
            t_phase_c_ms: self.timing.t_phase_c,
            global_tok_per_ms: self.global_rate(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GpuSim {
        t_dec1: f64,
        t_v2: f64,
        slope: f64,
        t_draft: f64,
        t_phase_c: f64,
    }

    impl GpuSim {
        fn verify_ms(&self, w: usize) -> f64 {
            self.t_v2 + self.slope * u_curve(w)
        }

        fn round_ms(&self, k: usize) -> f64 {
            if k == 0 {
                self.t_dec1 + self.t_draft
            } else {
                self.t_phase_c + ((k - 1) as f64) * self.t_draft + self.verify_ms(k + 1)
            }
        }
    }

    /// Deterministic mixed-difficulty workload: alternates high-confidence boilerplate/code runs,
    /// medium prose, and low-confidence branching tokens.
    fn simulate_workload(sim: &GpuSim, adaptive: bool, k_max: usize) -> (f64, MtpAdaptiveStats) {
        let mut ctrl = MtpAdaptiveController::default();
        let mut total_toks = 0.0_f64;
        let mut total_ms = 0.0_f64;

        // 400 rounds with realistic bimodal confidence distribution.
        for r in 0..400usize {
            let regime = r % 10;
            let true_probs: [f64; 7] = match regime {
                0..=3 => [0.96, 0.94, 0.92, 0.90, 0.88, 0.82, 0.78], // boilerplate/code/math
                4..=6 => [0.78, 0.65, 0.52, 0.45, 0.40, 0.35, 0.30], // medium prose
                7..=8 => [0.35, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20], // uncertain
                _ => [0.10, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12],     // hard branch point
            };

            let mut raw_confs = [None; MAX_QWEN4_DRAFT];
            let drafted = if adaptive {
                let c0 = (true_probs[0] * 1.03).min(0.99) as f32;
                let p0 = ctrl.calibrate_conf(0, c0);
                if ctrl.should_skip_to_plain_decode(p0) {
                    let ms = sim.round_ms(0);
                    ctrl.record_plain_decode(sim.t_dec1, true, false);
                    total_toks += 1.0;
                    total_ms += ms;
                    continue;
                }
                ctrl.observe_phase_c(sim.t_phase_c);
                raw_confs[0] = Some(c0);
                let mut d_cur = 1usize;
                let mut survival = p0;
                let mut last_p = p0;
                while ctrl.should_continue(d_cur, survival, last_p, k_max) {
                    if d_cur + 1 < k_max {
                        ctrl.observe_draft_step(sim.t_draft);
                    }
                    let c_d = (true_probs[d_cur] * 1.08).min(0.99) as f32;
                    raw_confs[d_cur] = Some(c_d);
                    let p_d = ctrl.calibrate_conf(d_cur, c_d);
                    survival *= p_d;
                    last_p = p_d;
                    d_cur += 1;
                }
                d_cur
            } else {
                k_max
            };

            // Deterministic pseudo-random acceptance matching `true_probs`.
            let mut accepted = 0usize;
            let mut hash = (r as u64)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            for &tp in true_probs.iter().take(drafted) {
                hash = hash
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((hash >> 11) as f64) / ((1u64 << 53) as f64);
                if u < tp {
                    accepted += 1;
                } else {
                    break;
                }
            }

            let v_ms = sim.verify_ms(drafted + 1);
            ctrl.record_round(drafted, accepted, &raw_confs, Some(v_ms), false);
            total_toks += (accepted + 1) as f64;
            total_ms += sim.round_ms(drafted);
        }

        (total_toks / (total_ms * 1e-3), ctrl.stats())
    }

    #[test]
    fn u_curve_strictly_increasing_and_concave() {
        assert!((u_curve(2) - 0.0).abs() < 1e-12);
        let mut prev_du = f64::INFINITY;
        for w in 3..=MAX_QWEN4_DRAFT + 1 {
            let du = u_curve(w) - u_curve(w - 1);
            assert!(du > 0.0, "u_curve must strictly increase at w={w}");
            assert!(du < prev_du, "u_curve must be concave at w={w}");
            prev_du = du;
        }
    }

    #[test]
    fn adaptive_beats_static_k2_and_k5_on_rtx5090_and_rtx4090() {
        let sim_5090 = GpuSim {
            t_dec1: 2.45,
            t_v2: 2.90,
            slope: 0.48,
            t_draft: 0.22,
            t_phase_c: 0.32,
        };
        let (tps_k2_5090, _) = simulate_workload(&sim_5090, false, 2);
        let (tps_k5_5090, _) = simulate_workload(&sim_5090, false, 5);
        let (tps_adapt_5090, st_5090) = simulate_workload(&sim_5090, true, 5);
        assert!(
            tps_adapt_5090 > tps_k2_5090 * 1.08,
            "5090 adaptive ({tps_adapt_5090:.1}) should beat static K=2 ({tps_k2_5090:.1})"
        );
        assert!(
            tps_adapt_5090 > tps_k5_5090 * 1.03,
            "5090 adaptive ({tps_adapt_5090:.1}) should beat static K=5 ({tps_k5_5090:.1})"
        );
        assert!((st_5090.t_verify_base_ms - 2.90).abs() < 0.25);

        let sim_4090 = GpuSim {
            t_dec1: 4.55,
            t_v2: 5.35,
            slope: 0.92,
            t_draft: 0.45,
            t_phase_c: 0.58,
        };
        let (tps_k2_4090, _) = simulate_workload(&sim_4090, false, 2);
        let (tps_k5_4090, _) = simulate_workload(&sim_4090, false, 5);
        let (tps_adapt_4090, st_4090) = simulate_workload(&sim_4090, true, 5);
        assert!(
            tps_adapt_4090 > tps_k2_4090 * 1.08,
            "4090 adaptive ({tps_adapt_4090:.1}) should beat static K=2 ({tps_k2_4090:.1})"
        );
        assert!(
            tps_adapt_4090 > tps_k5_4090 * 1.03,
            "4090 adaptive ({tps_adapt_4090:.1}) should beat static K=5 ({tps_k5_4090:.1})"
        );
        // Verify GPU timing self-calibrated to RTX 4090 without hardcoded constants.
        assert!(
            (st_4090.t_verify_base_ms - 5.35).abs() < 0.45,
            "4090 base verify timing failed to self-calibrate: {:.2} ms",
            st_4090.t_verify_base_ms
        );
        assert!(
            (st_4090.t_draft_ms - 0.45).abs() < 0.08,
            "4090 draft timing failed to self-calibrate: {:.2} ms",
            st_4090.t_draft_ms
        );
    }

    #[test]
    fn overconfident_recursive_drift_is_calibrated_down() {
        let mut ctrl = MtpAdaptiveController::default();
        // Feed 40 rounds where depth 1 always reports conf=0.95 but only accepts 40% of the time.
        for i in 0..40 {
            let acc = if i % 5 < 2 { 2 } else { 1 };
            ctrl.record_round(2, acc, &[Some(0.95), Some(0.95)], Some(3.15), false);
        }
        let calibrated = ctrl.calibrate_conf(1, 0.95);
        assert!(
            calibrated < 0.55,
            "overconfident depth-1 probability should calibrate below 0.55, got {calibrated:.3}"
        );
    }

    #[test]
    fn capture_spikes_are_rejected_and_reset_preserves_hardware_timings() {
        let mut ctrl = MtpAdaptiveController::default();
        ctrl.record_round(2, 2, &[Some(0.9), Some(0.9)], Some(5.80), false);
        let base_before = ctrl.stats().t_verify_base_ms;
        // Inject a 45 ms graph-capture / OS stall outlier: must be ignored.
        ctrl.record_round(3, 2, &[Some(0.9), Some(0.9), Some(0.9)], Some(45.0), false);
        assert!(
            (ctrl.stats().t_verify_base_ms - base_before).abs() < 1e-6,
            "outlier spike should be rejected"
        );
        ctrl.reset_sequence();
        assert!(
            (ctrl.stats().t_verify_base_ms - base_before).abs() < 1e-6,
            "reset_sequence must preserve learned GPU hardware timings"
        );
        assert_eq!(ctrl.stats().k_hist, [0; MAX_QWEN4_DRAFT + 1]);
    }

    #[test]
    fn long_context_expensive_verify_drafts_deeper() {
        let short_ctx = GpuSim {
            t_dec1: 2.45,
            t_v2: 2.90,
            slope: 0.48,
            t_draft: 0.22,
            t_phase_c: 0.32,
        };
        let long_ctx = GpuSim {
            t_dec1: 5.50,
            t_v2: 6.20,
            slope: 0.48,
            t_draft: 0.24,
            t_phase_c: 0.34,
        };
        let (_, st_short) = simulate_workload(&short_ctx, true, 6);
        let (_, st_long) = simulate_workload(&long_ctx, true, 6);
        let avg_k = |h: &[usize; MAX_QWEN4_DRAFT + 1]| -> f64 {
            let tot: usize = h.iter().sum();
            let sum: usize = h.iter().enumerate().map(|(k, &c)| k * c).sum();
            (sum as f64) / (tot.max(1) as f64)
        };
        assert!(
            avg_k(&st_long.k_hist) > avg_k(&st_short.k_hist) + 0.15,
            "long context avg K ({:.2}) should exceed short context avg K ({:.2})",
            avg_k(&st_long.k_hist),
            avg_k(&st_short.k_hist),
        );
    }

    #[test]
    fn sampled_adaptive_k_tracks_old_and_chain_tuned_mtp_curves() {
        let sim = GpuSim {
            t_dec1: 2.14,
            t_v2: 2.83,
            slope: 0.47,
            t_draft: 0.15,
            t_phase_c: 0.23,
        };
        let run_curve = |probs: [f64; MAX_QWEN4_DRAFT]| -> usize {
            let mut ctrl = MtpAdaptiveController::default();
            for r in 0..120usize {
                let k = ctrl.choose_sampled_k(DEFAULT_QWEN4_DRAFT);
                let mut accepted = 0usize;
                let mut hash = (r as u64)
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(7);
                for &p in probs.iter().take(k) {
                    hash = hash
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let u = ((hash >> 11) as f64) / ((1u64 << 53) as f64);
                    if u < p {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                ctrl.observe_draft_step(sim.t_draft);
                ctrl.record_sampled_round(k, accepted, Some(sim.verify_ms(k + 1)), false);
            }
            ctrl.choose_sampled_k(DEFAULT_QWEN4_DRAFT)
        };

        // Old stock MTP: collapses at depth 2 -> controller should settle at K=2.
        let k_old = run_curve([0.85, 0.48, 0.16, 0.12, 0.10, 0.08, 0.08]);
        assert_eq!(k_old, 2, "old MTP curve should settle at K=2, got {k_old}");

        // Chain-tuned MTP: strong chained acceptance -> controller should stretch to K>=4.
        let k_new = run_curve([0.88, 0.80, 0.72, 0.66, 0.60, 0.56, 0.52]);
        assert!(
            k_new >= 4,
            "chain-tuned MTP curve should stretch to K>=4, got {k_new}"
        );
    }
}
