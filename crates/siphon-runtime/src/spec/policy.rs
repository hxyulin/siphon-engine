//! Adaptive width policy, confidence calibration, and speculative run statistics.

use std::time::Duration;

use anyhow::ensure;

use crate::{draft::STEPS, ops::spec::VERIFY_ROWS};

/// Plain steps in the first run after a draft round prefers them. Each run whose draft
/// round still prefers plain steps doubles the next run, up to [`MAX_PLAIN_RUN`]. One
/// step and a draft round emit a token faster than a verify of one row.
pub(super) const FIRST_PLAIN_RUN: usize = 1;
pub(super) const MAX_PLAIN_RUN: usize = 32;
const _: () = assert!(MAX_PLAIN_RUN == siphon::memory::PLAIN_RUN_ROWS);

/// The share of drafts the target kept so far in a generation, for each tenth of the
/// confidence range: the calibration by which a policy with plain prices decides between
/// plain steps and a verify. On prose
/// the bundled draft's confidences run high, so verifies the raw confidences chose ran
/// slower than plain steps. One share over the last 20 or so rounds cost code with the
/// bundled draft 10%: it stayed low after a stretch of new tokens, into the repetitive
/// stretch that followed.
#[derive(Clone, Debug, Default)]
pub(super) struct Calibration {
    /// Drafts kept and drafts verified, each bin a tenth of the confidence range. A draft
    /// counts as verified when the drafts before it were kept and the round reached it.
    kept: [f64; CALIBRATION_BINS],
    verified: [f64; CALIBRATION_BINS],
    /// The raw confidences of the round being verified.
    pub(super) round: Vec<f32>,
}

const CALIBRATION_BINS: usize = 10;
/// Drafts each bin starts from, kept at their own confidence.
const CALIBRATION_PRIOR: f64 = 4.0;

impl Calibration {
    fn bin(confidence: f32) -> usize {
        // Truncation picks the tenth; the clamp keeps 1.0 in the last bin.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "0 to 10"
        )]
        let bin = (confidence.clamp(0.0, 1.0) * CALIBRATION_BINS as f32) as usize;
        bin.min(CALIBRATION_BINS - 1)
    }

    /// The confidences with each replaced by its bin's share kept, which starts at the
    /// confidence itself.
    pub(super) fn apply(&self, confidence: &[f32]) -> Vec<f32> {
        confidence
            .iter()
            .map(|&c| {
                let b = Self::bin(c);
                let share = (self.kept[b] + CALIBRATION_PRIOR * f64::from(c))
                    / (self.verified[b] + CALIBRATION_PRIOR);
                #[expect(clippy::cast_possible_truncation, reason = "a share from 0 to 1")]
                let share = share as f32;
                share
            })
            .collect()
    }

    /// Records a verify of `width` rows that kept `kept` drafts of [`Self::round`].
    pub(super) fn record(&mut self, width: usize, kept: usize) {
        let reached = (kept + 1).min(width - 1).min(self.round.len());
        for (j, &c) in self.round[..reached].iter().enumerate() {
            let b = Self::bin(c);
            self.verified[b] += 1.0;
            if j < kept {
                self.kept[b] += 1.0;
            }
        }
    }

    /// Records one sequence's verify of `width` rows with confidences `conf` that kept
    /// `kept` drafts, with bounded history so long-running batched servers adapt quickly.
    pub(super) fn record_bounded(&mut self, conf: &[f32], width: usize, kept: usize) {
        let reached = (kept + 1).min(width.saturating_sub(1)).min(conf.len());
        for (j, &c) in conf[..reached].iter().enumerate() {
            let b = Self::bin(c);
            self.verified[b] += 1.0;
            if j < kept {
                self.kept[b] += 1.0;
            }
            if self.verified[b] > 200.0 {
                self.verified[b] *= 0.5;
                self.kept[b] *= 0.5;
            }
        }
    }
}

/// What the round loop runs next.
#[derive(Clone, Copy, Debug)]
pub(super) enum Next {
    /// A verify of this width.
    Verify(usize),
    /// Up to this many plain steps, then a draft round that decides again.
    Plain(usize),
}

/// Where a round's drafts come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drafts {
    /// The DSpark draft.
    Dspark,
    /// Uniformly random token ids from a seeded generator, which the target almost never
    /// accepts. The output must not change. An adaptive [`Width`] cycles through its widths.
    Random(u64),
}

/// How many rows a round verifies: the anchor and its leading drafts.
#[derive(Clone, Debug)]
pub enum Width {
    /// The anchor and `k` drafts every round, `k` from 1 to 7.
    Fixed(usize),
    /// A width per round, from the confidences of the round's drafts.
    Adaptive(WidthPolicy),
}

impl Width {
    pub(super) fn check(&self) -> anyhow::Result<()> {
        if let Self::Fixed(k) = self {
            ensure!((1..=STEPS).contains(k), "k is {k}, expected 1 to {STEPS}");
        }
        Ok(())
    }

    /// The drafts each round proposes.
    pub(super) fn drafts(&self) -> usize {
        match self {
            Self::Fixed(k) => *k,
            Self::Adaptive(policy) => policy.widest() - 1,
        }
    }
}

/// Picks a round's verify width from its drafts' confidences.
///
/// Draft `j`'s confidence `c_j` is its softmax probability under the draft's Markov
/// logits. On the greedy continuations of three texts, the share of drafts the target
/// accepts after accepting the drafts before them is within a few points of `c_j` at
/// every draft position, so the policy takes `c_j` as that chance. Draft `j` then
/// survives with `s_j = c_1 ... c_j`, and a width `w` emits `1 + s_1 + ... + s_{w-1}`
/// tokens on average. The policy picks the width with the most tokens per millisecond of
/// its round, `round_ms[w - 1]`, which the caller measures.
///
/// With plain prices ([`Plain`]) it may instead pick a run of plain steps, when the run
/// and the draft round after it emit more tokens per millisecond than the best width
/// (see [`Self::decide`]).
#[derive(Clone, Debug)]
pub struct WidthPolicy {
    /// The widths it may pick, ascending, each 1 to 8.
    widths: Vec<usize>,
    /// The time of a round of each width from 1 to 8: verify, draft and host.
    round_ms: [f64; VERIFY_ROWS],
    /// The prices of plain steps, when the speculator may fall back to them.
    plain: Option<Plain>,
}

/// The prices of a run of plain steps, which emits a token per step and ends in a draft
/// round that decides again: `run` steps take `run * step_ms + probe_ms` milliseconds.
#[derive(Clone, Copy, Debug)]
pub struct Plain {
    /// A plain step that records the draft's taps.
    pub step_ms: f64,
    /// The draft's commit of the steps' taps and its round.
    pub probe_ms: f64,
}

impl WidthPolicy {
    /// A policy over `widths` (ascending, 1 to 8, the widest at least 2) that prices a
    /// round of width `w` at `round_ms[w - 1]` milliseconds.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid widths or if a selected round time is nonpositive
    /// or NaN.
    pub fn new(widths: &[usize], round_ms: [f64; VERIFY_ROWS]) -> anyhow::Result<Self> {
        siphon::memory::validate_verify_widths(widths)?;
        ensure!(
            widths.iter().all(|&w| round_ms[w - 1] > 0.0),
            "a round time is not positive"
        );
        Ok(Self {
            widths: widths.to_vec(),
            round_ms,
            plain: None,
        })
    }

    /// The policy that also falls back to runs of plain steps priced at `plain` when no
    /// width is expected to emit tokens faster, or never with `None`.
    ///
    /// # Errors
    ///
    /// Returns an error unless the step time is positive and the probe time is
    /// nonnegative when fallback is enabled.
    pub fn with_plain(mut self, plain: Option<Plain>) -> anyhow::Result<Self> {
        ensure!(
            plain.is_none_or(|p| p.step_ms > 0.0 && p.probe_ms >= 0.0),
            "the plain step time is not positive"
        );
        self.plain = plain;
        Ok(self)
    }

    /// The allowed verify widths in ascending order, including the anchor row.
    #[must_use]
    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// The time of a round of each width from 1 to 8, in ms.
    #[must_use]
    pub fn round_ms(&self) -> &[f64; VERIFY_ROWS] {
        &self.round_ms
    }

    /// The prices of plain steps, if the policy falls back to them.
    #[must_use]
    pub fn plain(&self) -> Option<Plain> {
        self.plain
    }

    pub(super) fn widest(&self) -> usize {
        self.widths.last().copied().unwrap_or(2)
    }

    /// The width with the most expected tokens per millisecond for drafts with these
    /// confidences, the first one first.
    #[must_use]
    pub fn choose(&self, confidence: &[f32]) -> usize {
        self.best(confidence).0
    }

    /// `None` for a run of `run` plain steps and the draft round after it, if that is
    /// expected to emit tokens faster than every width by the `calibrated` confidences,
    /// and otherwise the width [`Self::choose`] picks by the raw `confidence`, so that
    /// the rounds verify the widths they would without plain prices.
    #[must_use]
    pub fn decide(&self, confidence: &[f32], calibrated: &[f32], run: usize) -> Option<usize> {
        if let Some(p) = self.plain {
            let run = run.max(1) as f64;
            if self.best(calibrated).1 * (run * p.step_ms + p.probe_ms) < run {
                return None;
            }
        }
        Some(self.choose(confidence))
    }

    /// [`Self::choose`]'s width and its expected tokens per millisecond.
    pub(super) fn best(&self, confidence: &[f32]) -> (usize, f64) {
        let mut best = (self.widths[0], f64::NEG_INFINITY);
        let mut survival = 1.0;
        let mut tokens = 1.0;
        let mut drafts = 0;
        for &w in &self.widths {
            while drafts + 1 < w {
                let c = confidence.get(drafts).copied().unwrap_or(0.0);
                survival *= f64::from(c.clamp(0.0, 1.0));
                tokens += survival;
                drafts += 1;
            }
            let rate = tokens / self.round_ms[w - 1];
            if rate > best.1 {
                best = (w, rate);
            }
        }
        best
    }
}

/// Counts and times of the rounds since the last [`super::Speculator::generate`] started.
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    /// Verify rounds.
    pub rounds: usize,
    /// Tokens emitted, the first token from the prefill excluded.
    pub emitted: usize,
    /// The indices in the output of the tokens that plain steps emitted.
    pub stepped: Vec<usize>,
    /// Draft rounds after plain steps that decided whether to verify again.
    pub probes: usize,
    /// Rounds in which draft `i` was kept, for `i` from 0.
    pub accepted_at: Vec<usize>,
    /// Rounds that verified `w` rows, at index `w - 1`.
    pub widths: [usize; VERIFY_ROWS],
    /// Wall time of the whole generation.
    pub wall: Duration,
    /// GPU time of the verify passes, from the start of each pass to its end.
    pub verify: Duration,
    /// GPU time of the draft's commits and rounds, from the first launch to the end.
    pub draft: Duration,
    /// Wall time of the plain steps.
    pub plain: Duration,
    /// Rounds that verified a 2-branch speculative tree.
    pub tree_rounds: usize,
    /// Tree rounds in which the winning path entered the secondary branch.
    pub secondary_accepted: usize,
}

impl SpecStats {
    /// The number of proposed draft tokens that the target verified. Each verify
    /// also evaluates an anchor row, which is excluded from this count.
    #[must_use]
    pub fn proposed_tokens(&self) -> usize {
        self.widths
            .iter()
            .enumerate()
            .map(|(drafts, rounds)| drafts * rounds)
            .sum()
    }

    /// The number of verified draft tokens kept by the target.
    #[must_use]
    pub fn accepted_tokens(&self) -> usize {
        self.accepted_at.iter().sum()
    }

    /// Mean tokens per verify round, the plain steps' tokens excluded.
    #[must_use]
    pub fn tokens_per_round(&self) -> f64 {
        self.emitted.saturating_sub(self.stepped.len()) as f64 / self.rounds.max(1) as f64
    }

    /// Mean verify rows per round.
    #[must_use]
    pub fn rows_per_round(&self) -> f64 {
        let rows: usize = self
            .widths
            .iter()
            .enumerate()
            .map(|(i, n)| (i + 1) * n)
            .sum();
        rows as f64 / self.rounds.max(1) as f64
    }

    /// The share of rounds that kept draft `i`, unconditionally.
    #[must_use]
    pub fn acceptance(&self) -> Vec<f64> {
        self.accepted_at
            .iter()
            .map(|&n| n as f64 / self.rounds.max(1) as f64)
            .collect()
    }

    /// Wall time outside the verify passes, the draft and the plain steps.
    #[must_use]
    pub fn host(&self) -> Duration {
        self.wall
            .saturating_sub(self.verify + self.draft + self.plain)
    }
}

/// One anchor of [`super::Speculator::sweep`]: the draft's 7 proposals after it and their
/// confidences.
#[derive(Clone, Debug)]
pub struct SweepRow {
    /// Proposed token IDs in generation order, starting just after the anchor.
    pub drafts: Vec<u32>,
    /// Draft confidence for each proposed token in the same order.
    pub confidence: Vec<f32>,
}
