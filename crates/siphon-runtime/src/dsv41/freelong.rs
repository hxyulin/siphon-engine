//! **FreeLong (`arXiv:2612.03576`)** training-free long-context SWA working-set compaction and
//! **FuseSpec `MicroValidator`** adaptive verify-width gating for DeepSeek-V4.1 `DSpark`.
//!
//! # Why FreeLong Fits `DSpark` Naturally
//! `DSpark` (`mtp.0..2`) attends over a fixed `128`-token sliding window (`cfg.sliding_window`),
//! so any symbol, schema, or fact more than 128 tokens behind the cursor falls completely out of
//! view at 32K–1M context. DeepSeek-V4.1's `CSA2`/`DoSA++` sparse indexer *already* scores all
//! past tokens every step:
//!
//! - Reserve `pinned_budget` slots (e.g. `32` of `128`) at the front of `DSpark`'s SWA window for
//!   the highest-attention far-context spans retrieved by the target indexer (`pos < recent_start`),
//!   clustered into short contiguous spans (`span_radius`) for syntactic coherence.
//! - Keep the `recent_budget = window_size - pinned_budget` (`96`) most recent tokens intact at
//!   the back of the window.
//! - Assign contiguous RoPE positions (`0..pinned_len`, then `pinned_len..window_size`) per the
//!   **Placement Principle** of `arXiv:2612.03576` so the drafter operates strictly inside its
//!   trained short-range proximity envelope with zero retraining and zero extra KV bytes.

use std::collections::BTreeSet;

use crate::{
    dsv41::dspark::DSparkDraftOutput,
    fusespec::{DraftTokenFeatures, MicroValidator, VerifyCostModel},
};

/// Configuration for FreeLong SWA working-set compaction in `DSpark`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FreeLongConfig {
    /// Total `DSpark` sliding-window capacity (typically `128`).
    pub window_size: usize,
    /// Number of leading SWA slots reserved for far-context indexer-retrieved tokens (default `32`).
    pub pinned_budget: usize,
    /// Contiguous span half-width around each retrieved peak position (default `2` -> 5-token spans
    /// preserving identifier/phrase syntax).
    pub span_radius: usize,
}

impl Default for FreeLongConfig {
    fn default() -> Self {
        Self {
            window_size: 128,
            pinned_budget: 32,
            span_radius: 2,
        }
    }
}

/// Compacted `DSpark` working set produced by [`select_freelong_working_set`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeLongWorkingSet {
    /// Original sequence positions selected in strictly ascending chronological order
    /// (`len <= window_size`): `[pinned_far_positions..., recent_suffix_positions...]`.
    pub source_positions: Vec<usize>,
    /// Contiguous compacted RoPE positions (`0..source_positions.len()`) assigned to each entry
    /// so far-context spans sit inside the drafter's short-range proximity envelope.
    pub rope_positions: Vec<usize>,
    /// Number of leading entries drawn from far context (`pos < recent_start`).
    pub pinned_count: usize,
    /// Number of trailing entries from the contiguous recent suffix.
    pub recent_count: usize,
}

/// Selects a FreeLong compacted working set from target sparse-indexer scores
/// `indexer_scores[0..total_len]` (higher = more attended by the target layer).
///
/// - When `total_len <= cfg.window_size`, returns the exact unmodified `[0..total_len]` window
///   (zero overhead on short contexts).
/// - When `total_len > cfg.window_size`, reserves up to `cfg.pinned_budget` slots for clustered
///   top-scoring far-context spans (`0..recent_start`) and fills the remaining slots with the
///   exact contiguous recent suffix `[recent_start..total_len]`.
#[must_use]
pub fn select_freelong_working_set(
    indexer_scores: &[f32],
    total_len: usize,
    cfg: &FreeLongConfig,
) -> FreeLongWorkingSet {
    let win = cfg.window_size.max(1);
    if total_len <= win {
        let pos: Vec<usize> = (0..total_len).collect();
        return FreeLongWorkingSet {
            rope_positions: pos.clone(),
            source_positions: pos,
            pinned_count: 0,
            recent_count: total_len,
        };
    }

    let pinned_budget = cfg.pinned_budget.min(win.saturating_sub(1));
    let recent_budget = win - pinned_budget;
    let recent_start = total_len - recent_budget;
    let far_len = recent_start.min(indexer_scores.len());

    // Rank far-context positions by target indexer score descending (deterministic tie-break:
    // prefer more recent position when scores are equal).
    let mut ranked: Vec<(f32, usize)> = (0..far_len)
        .map(|p| {
            let s = indexer_scores[p];
            (if s.is_finite() { s } else { f32::NEG_INFINITY }, p)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));

    // Expand highest-scoring peaks into small contiguous spans (`[p - r ..= p + r]`) without
    // exceeding `pinned_budget`, maintaining syntactic locality around retrieved facts/symbols.
    let mut pinned = BTreeSet::new();
    for &(_score, peak) in &ranked {
        if pinned.len() >= pinned_budget {
            break;
        }
        let lo = peak.saturating_sub(cfg.span_radius);
        let hi = (peak + cfg.span_radius + 1).min(recent_start);
        for p in lo..hi {
            if pinned.len() >= pinned_budget {
                break;
            }
            pinned.insert(p);
        }
    }

    // If fewer than `pinned_budget` far tokens were available (e.g. truncated score slice), give
    // any unused slots back to the contiguous recent suffix.
    let pinned_count = pinned.len();
    let eff_recent_budget = win - pinned_count;
    let eff_recent_start = total_len - eff_recent_budget;

    let mut source_positions = Vec::with_capacity(win);
    for p in pinned {
        if p < eff_recent_start {
            source_positions.push(p);
        }
    }
    let final_pinned = source_positions.len();
    for p in eff_recent_start..total_len {
        source_positions.push(p);
    }
    let rope_positions: Vec<usize> = (0..source_positions.len()).collect();

    FreeLongWorkingSet {
        pinned_count: final_pinned,
        recent_count: source_positions.len() - final_pinned,
        source_positions,
        rope_positions,
    }
}

/// Converts a [`DSparkDraftOutput`] into per-position [`DraftTokenFeatures`] consumable by
/// [`MicroValidator`].
#[must_use]
pub fn dspark_draft_to_features(draft: &DSparkDraftOutput) -> Vec<DraftTokenFeatures> {
    let n = draft.tokens.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p1 = draft
            .top1_probs
            .get(i)
            .copied()
            .unwrap_or(0.5)
            .clamp(1e-6, 1.0);
        let p2 = draft
            .top2_probs
            .get(i)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, p1);
        let margin = (p1 - p2).max(0.0);
        // Fast two-point entropy proxy bounded in `[0, ln(V)]` (exact when logits are empty;
        // uses full row entropy when logits are populated).
        let entropy = draft
            .logits
            .get(i)
            .filter(|row| !row.is_empty())
            .map_or_else(
                || {
                    let rem = (1.0 - p1 - p2).max(0.0);
                    let mut h = -p1 * p1.ln();
                    if p2 > 1e-7 {
                        h -= p2 * p2.ln();
                    }
                    if rem > 1e-7 {
                        // Conservative residual spread across ~16 tail candidates.
                        h -= rem * (rem / 16.0).max(1e-9).ln();
                    }
                    h.max(0.0)
                },
                |row| DraftTokenFeatures::from_logits(row, i).entropy,
            );
        out.push(DraftTokenFeatures {
            top1_prob: p1,
            top1_top2_margin: margin,
            entropy,
            depth: i,
        });
    }
    out
}

/// Adaptive verify-width controller pairing [`MicroValidator`] with DeepSeek-V4.1's `384`-expert
/// `top-6` MoE verify cost model (`t_fixed_ms + t_per_unique_expert_ms * U(w)`).
#[derive(Debug, Clone)]
pub struct DSparkAdaptiveVerifier {
    validator: MicroValidator,
    cost_model: VerifyCostModel,
    max_verify_drafts: usize,
}

impl DSparkAdaptiveVerifier {
    /// Creates an adaptive verifier calibrated for DeepSeek-V4.1 (`N=384, k=6`).
    ///
    /// Example RTX 5090 + 9950X3D DDR5 hybrid timings: `t_fixed_ms = 8.0`,
    /// `t_per_unique_expert_ms = 0.55`, `per_tok_attn_ms = 0.15`.
    #[must_use]
    pub fn for_dsv41(
        t_fixed_ms: f64,
        t_per_unique_expert_ms: f64,
        per_tok_attn_ms: f64,
        max_verify_drafts: usize,
    ) -> Self {
        Self {
            validator: MicroValidator::default(),
            cost_model: VerifyCostModel::Moe {
                t_fixed_ms,
                t_per_unique_expert_ms,
                num_experts: 384,
                top_k_experts: 6,
                per_tok_attn_ms,
            },
            max_verify_drafts: max_verify_drafts.max(1),
        }
    }

    /// Chooses the renewal-reward-optimal number of draft tokens `0..=draft.tokens.len()` to
    /// submit to target verification, trimming low-confidence tails that would trigger expensive
    /// DDR5 CPU expert misses without commensurate expected accepted tokens.
    #[must_use]
    pub fn choose_verify_draft_len(&self, draft: &DSparkDraftOutput) -> usize {
        let feats = dspark_draft_to_features(draft);
        let cap = feats.len().min(self.max_verify_drafts);
        if cap == 0 {
            return 0;
        }
        let probs = self.validator.predict_probs(&feats[..cap]);
        self.validator
            .optimal_verify_width(&probs, &self.cost_model)
            .min(cap)
    }

    /// Updates online calibration from the observed accepted prefix length `0..=verified_drafts`.
    pub fn observe_round(
        &mut self,
        draft: &DSparkDraftOutput,
        verified_drafts: usize,
        accepted_drafts: usize,
    ) {
        let feats = dspark_draft_to_features(draft);
        let k = verified_drafts.min(feats.len());
        if k > 0 {
            self.validator
                .observe_outcome(&feats[..k], accepted_drafts.min(k));
        }
    }

    /// Returns a reference to the underlying online [`MicroValidator`].
    #[must_use]
    pub const fn validator(&self) -> &MicroValidator {
        &self.validator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freelong_retrieves_128k_needle_into_128_swa_window_with_contiguous_rope() {
        let total_len = 131_072usize;
        let mut scores = vec![0.01f32; total_len];
        // Plant two high-attention needles far outside the 128-token SWA window.
        let needle_a = 12_345usize;
        let needle_b = 88_888usize;
        scores[needle_a] = 15.0;
        scores[needle_b] = 12.0;

        let cfg = FreeLongConfig {
            window_size: 128,
            pinned_budget: 32,
            span_radius: 2,
        };
        let ws = select_freelong_working_set(&scores, total_len, &cfg);

        assert_eq!(ws.source_positions.len(), 128);
        assert_eq!(ws.rope_positions.len(), 128);
        assert_eq!(ws.pinned_count, 32);
        assert_eq!(ws.recent_count, 96);
        // Contiguous RoPE positions 0..128 (Placement Principle).
        for (i, &rp) in ws.rope_positions.iter().enumerate() {
            assert_eq!(rp, i);
        }
        // Strictly chronological source order.
        assert!(ws.source_positions.windows(2).all(|w| w[0] < w[1]));
        // Both far needles and their +/-2 syntactic neighbors are pinned inside SWA!
        for p in (needle_a - 2)..=(needle_a + 2) {
            assert!(
                ws.source_positions[..ws.pinned_count].contains(&p),
                "expected needle_a span token {p} in pinned set"
            );
        }
        for p in (needle_b - 2)..=(needle_b + 2) {
            assert!(
                ws.source_positions[..ws.pinned_count].contains(&p),
                "expected needle_b span token {p} in pinned set"
            );
        }
        // Exact recent 96-token suffix preserved intact.
        let recent_start = total_len - 96;
        assert_eq!(
            &ws.source_positions[ws.pinned_count..],
            &(recent_start..total_len).collect::<Vec<_>>()[..]
        );
    }

    #[test]
    fn freelong_is_noop_within_native_window() {
        let scores = vec![1.0f32; 64];
        let ws = select_freelong_working_set(&scores, 64, &FreeLongConfig::default());
        assert_eq!(ws.pinned_count, 0);
        assert_eq!(ws.recent_count, 64);
        assert_eq!(ws.source_positions, (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn dspark_adaptive_verifier_trims_uncertain_tails_and_stretches_confident_code() {
        let verifier = DSparkAdaptiveVerifier::for_dsv41(8.0, 0.55, 0.15, 5);

        let confident_code = DSparkDraftOutput {
            tokens: vec![1, 2, 3, 4, 5],
            logits: Vec::new(),
            confidence: vec![4.0; 5],
            top1_probs: vec![0.99, 0.98, 0.97, 0.96, 0.95],
            top2_tokens: vec![10; 5],
            top2_probs: vec![0.005; 5],
        };
        let uncertain_prose = DSparkDraftOutput {
            tokens: vec![1, 2, 3, 4, 5],
            logits: Vec::new(),
            confidence: vec![1.0, -0.5, -1.5, -2.0, -2.5],
            top1_probs: vec![0.88, 0.25, 0.18, 0.15, 0.12],
            top2_tokens: vec![10; 5],
            top2_probs: vec![0.05, 0.22, 0.17, 0.14, 0.11],
        };

        let k_code = verifier.choose_verify_draft_len(&confident_code);
        let k_prose = verifier.choose_verify_draft_len(&uncertain_prose);
        assert!(
            k_code >= 4,
            "confident code should stretch verify width, got {k_code}"
        );
        assert!(
            k_prose <= 2,
            "uncertain prose tail should be trimmed to avoid wasted MoE expert reads, got {k_prose}"
        );
        assert!(k_code > k_prose);
    }
}
