//! Verification-Time Expert Budgeting (`MoE-Spec`) for speculative decoding.
//!
//! During speculative verification (`seq_len` in `2..=12`), draft tokens often activate many
//! distinct MoE experts across the verification window, inflating DRAM/DDR5/NVMe expert loads.
//! `MoE-Spec` caps the number of unique active experts per MoE layer to `budget.max(topk)` while
//! **unconditionally pinning 100% of anchor token 0's `topk` experts and weights** so base decode
//! (slot 0) remains 100% bit-exact.
//!
//! Environment configuration:
//! - `SIPHON_MOE_SPEC_BUDGET`: `usize`, default `0` (`0` = disabled / 100% exact).
//! - `SIPHON_MOE_SPEC_MISS_BUDGET`: optional `usize`, default unset (disabled). On hybrid
//!   GPU+CPU offload engines, pins 100% of anchor token 0, keeps 100% of VRAM-resident draft
//!   experts for free, and caps *only* extra DDR5 CPU-miss experts across draft slots `1..K`
//!   to `M` (`0` = zero extra CPU misses beyond anchor token 0).
//! - `SIPHON_MOE_SPEC_RENORM`: `bool`, default `true` (`1` = renormalize surviving weights on
//!   pruned draft tokens to preserve each token's original weight sum; `0` = raw zeroing without
//!   renormalization).

use std::sync::OnceLock;

/// Sentinel written into `topk_ids` for pruned draft slots on the host path so downstream cache
/// lookup, CPU SIMD dispatch, and GPU CSR builders skip them completely.
pub const MOE_SPEC_PRUNED_ID: u32 = u32::MAX;

/// Minimum verification window length (`seq_len`) where `MoE-Spec` activates.
pub const MOE_SPEC_MIN_SEQ_LEN: usize = 2;

/// Maximum verification window length (`seq_len`) where `MoE-Spec` activates (excludes prefill).
pub const MOE_SPEC_MAX_SEQ_LEN: usize = 12;

/// Stack fast-path capacity for expert count (covers DeepSeek-V3/V4.1 `256` and up to `512`).
const STACK_MAX_EXPERTS: usize = 512;

/// Runtime configuration for `MoE-Spec` verification-time expert budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSpecConfig {
    /// Maximum unique experts allowed per MoE layer during speculative verification (`0` = off).
    pub budget: usize,
    /// Optional cache-aware cap on *extra* DDR5 CPU-miss experts across draft slots `1..K`
    /// (`None` = disabled; `Some(0)` = zero extra CPU misses beyond anchor token 0 while keeping
    /// 100% of VRAM-resident draft experts for free).
    pub miss_budget: Option<usize>,
    /// Whether to renormalize surviving weights on pruned draft tokens (`tok >= 1`).
    pub renorm: bool,
}

impl MoeSpecConfig {
    /// Loads and caches `MoE-Spec` configuration from `SIPHON_MOE_SPEC_BUDGET`,
    /// `SIPHON_MOE_SPEC_MISS_BUDGET`, and `SIPHON_MOE_SPEC_RENORM`.
    #[must_use]
    pub fn from_env() -> Self {
        static CFG: OnceLock<MoeSpecConfig> = OnceLock::new();
        *CFG.get_or_init(|| {
            let budget_raw = std::env::var("SIPHON_MOE_SPEC_BUDGET").ok();
            let miss_raw = std::env::var("SIPHON_MOE_SPEC_MISS_BUDGET").ok();
            let renorm_raw = std::env::var("SIPHON_MOE_SPEC_RENORM").ok();
            Self::parse_env_with_miss(
                budget_raw.as_deref(),
                miss_raw.as_deref(),
                renorm_raw.as_deref(),
            )
        })
    }

    /// Parses raw environment variable strings into a [`MoeSpecConfig`].
    #[must_use]
    pub fn parse_env(budget_raw: Option<&str>, renorm_raw: Option<&str>) -> Self {
        Self::parse_env_with_miss(budget_raw, None, renorm_raw)
    }

    /// Parses raw environment variable strings including `SIPHON_MOE_SPEC_MISS_BUDGET`.
    #[must_use]
    pub fn parse_env_with_miss(
        budget_raw: Option<&str>,
        miss_raw: Option<&str>,
        renorm_raw: Option<&str>,
    ) -> Self {
        let budget = budget_raw
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let miss_budget = miss_raw.and_then(|s| {
            let t = s.trim();
            if t.is_empty()
                || matches!(
                    t.to_ascii_lowercase().as_str(),
                    "off" | "none" | "false" | "disabled"
                )
            {
                None
            } else {
                t.parse::<usize>().ok()
            }
        });
        let renorm = renorm_raw.is_none_or(|s| {
            !matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        });
        Self {
            budget,
            miss_budget,
            renorm,
        }
    }

    /// Returns `true` iff cache-oblivious `MoE-Spec` budgeting should run for this `(seq_len, topk)`.
    ///
    /// Active ONLY when `budget > 0`, `topk > 0`, and `seq_len` is in `2..=12` (speculative
    /// verification; never single-token decode or prefill).
    #[must_use]
    pub const fn should_apply(self, seq_len: usize, topk: usize) -> bool {
        self.budget > 0
            && topk > 0
            && seq_len >= MOE_SPEC_MIN_SEQ_LEN
            && seq_len <= MOE_SPEC_MAX_SEQ_LEN
    }

    /// Returns `true` iff cache-aware DDR5 miss budgeting (`SIPHON_MOE_SPEC_MISS_BUDGET`) should
    /// run for this `(seq_len, topk)` verification step.
    #[must_use]
    pub const fn should_apply_cache_aware(self, seq_len: usize, topk: usize) -> bool {
        self.miss_budget.is_some()
            && topk > 0
            && seq_len >= MOE_SPEC_MIN_SEQ_LEN
            && seq_len <= MOE_SPEC_MAX_SEQ_LEN
    }

    /// Returns the effective unique-expert cap `budget.max(topk)` (or `0` when disabled).
    #[must_use]
    pub const fn effective_budget(self, topk: usize) -> usize {
        if self.budget == 0 {
            0
        } else if self.budget < topk {
            topk
        } else {
            self.budget
        }
    }
}

/// Summary statistics returned by [`apply_moe_spec_budget_host`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeSpecStats {
    /// Unique routed experts present before budgeting.
    pub unique_before: usize,
    /// Unique routed experts remaining after budgeting.
    pub unique_after: usize,
    /// Number of draft `(tok, slot)` entries pruned (`tok >= 1`).
    pub pruned_slots: usize,
    /// Number of draft tokens (`tok >= 1`) whose surviving weights were rescaled.
    pub renormed_tokens: usize,
}

struct ExpertScratch<'a> {
    seen: &'a mut [bool],
    pinned: &'a mut [bool],
    kept: &'a mut [bool],
    agg: &'a mut [f32],
}

/// Applies `MoE-Spec` verification-time expert budgeting in-place on host routing buffers.
///
/// # Anchor Safety Invariant
/// Token `0`'s `topk` experts (`topk_ids[0..topk]`) are unconditionally pinned and neither
/// `topk_ids[0..topk]` nor `topk_weights[0..topk]` are ever modified.
///
/// Pruned draft slots (`tok >= 1`) have their ID set to [`MOE_SPEC_PRUNED_ID`] (`u32::MAX`) and
/// weight set to `0.0`. When `renorm` is `true`, surviving weights on any pruned draft token with
/// `0.0 < kept_sum < orig_sum` are rescaled by `orig_sum / kept_sum`. If all `topk` experts of a
/// draft token are pruned (`kept_sum == 0.0`), all its weights remain `0.0`.
pub fn apply_moe_spec_budget_host(
    topk_ids: &mut [u32],
    topk_weights: &mut [f32],
    seq_len: usize,
    topk: usize,
    n_exp: usize,
    budget: usize,
    renorm: bool,
) -> MoeSpecStats {
    let total_slots = seq_len.saturating_mul(topk);
    assert!(
        topk_ids.len() >= total_slots && topk_weights.len() >= total_slots,
        "topk buffers ({}, {}) smaller than seq_len * topk ({total_slots})",
        topk_ids.len(),
        topk_weights.len()
    );

    if budget == 0
        || topk == 0
        || n_exp == 0
        || !(MOE_SPEC_MIN_SEQ_LEN..=MOE_SPEC_MAX_SEQ_LEN).contains(&seq_len)
    {
        return MoeSpecStats::default();
    }

    let eff_budget = budget.max(topk);
    if n_exp <= STACK_MAX_EXPERTS {
        let mut seen = [false; STACK_MAX_EXPERTS];
        let mut pinned = [false; STACK_MAX_EXPERTS];
        let mut kept = [false; STACK_MAX_EXPERTS];
        let mut agg = [0.0f32; STACK_MAX_EXPERTS];
        let mut scratch = ExpertScratch {
            seen: &mut seen[..n_exp],
            pinned: &mut pinned[..n_exp],
            kept: &mut kept[..n_exp],
            agg: &mut agg[..n_exp],
        };
        apply_with_scratch(
            topk_ids,
            topk_weights,
            seq_len,
            topk,
            eff_budget,
            renorm,
            &mut scratch,
        )
    } else {
        let mut seen = vec![false; n_exp];
        let mut pinned = vec![false; n_exp];
        let mut kept = vec![false; n_exp];
        let mut agg = vec![0.0f32; n_exp];
        let mut scratch = ExpertScratch {
            seen: &mut seen,
            pinned: &mut pinned,
            kept: &mut kept,
            agg: &mut agg,
        };
        apply_with_scratch(
            topk_ids,
            topk_weights,
            seq_len,
            topk,
            eff_budget,
            renorm,
            &mut scratch,
        )
    }
}

fn apply_with_scratch(
    topk_ids: &mut [u32],
    topk_weights: &mut [f32],
    seq_len: usize,
    topk: usize,
    eff_budget: usize,
    renorm: bool,
    sc: &mut ExpertScratch<'_>,
) -> MoeSpecStats {
    let n_exp = sc.seen.len();
    let total_slots = seq_len * topk;

    // 1. Unconditionally pin 100% of anchor token 0's routed experts.
    let mut n_pinned = 0usize;
    for &raw_id in &topk_ids[..topk] {
        let eid = raw_id as usize;
        if eid < n_exp && !sc.pinned[eid] {
            sc.pinned[eid] = true;
            sc.kept[eid] = true;
            n_pinned += 1;
        }
    }

    // 2. Count unique experts and aggregate routing weights across all slots.
    let mut n_unique = 0usize;
    for ts in 0..total_slots {
        let eid = topk_ids[ts] as usize;
        if eid < n_exp {
            if !sc.seen[eid] {
                sc.seen[eid] = true;
                n_unique += 1;
            }
            sc.agg[eid] += topk_weights[ts];
        }
    }

    if n_unique <= eff_budget {
        return MoeSpecStats {
            unique_before: n_unique,
            unique_after: n_unique,
            pruned_slots: 0,
            renormed_tokens: 0,
        };
    }

    // 3. Select top `(eff_budget - n_pinned)` non-pinned experts by descending total weight
    //    (deterministic tie-break: smaller expert ID first).
    let extra_keep = eff_budget.saturating_sub(n_pinned);
    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(n_unique.saturating_sub(n_pinned));
    for eid in 0..n_exp {
        if sc.seen[eid] && !sc.pinned[eid] {
            candidates.push((eid, sc.agg[eid]));
        }
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let taken = extra_keep.min(candidates.len());
    for &(eid, _) in &candidates[..taken] {
        sc.kept[eid] = true;
    }

    // 4. Prune draft tokens (`tok in 1..seq_len`) and optionally renormalize surviving weights.
    //    Anchor token 0 (`tok == 0`) is NEVER touched.
    let (pruned_slots, renormed_tokens) =
        prune_and_renorm_draft_tokens(topk_ids, topk_weights, seq_len, topk, sc.kept, renorm);

    MoeSpecStats {
        unique_before: n_unique,
        unique_after: n_pinned + taken,
        pruned_slots,
        renormed_tokens,
    }
}

/// Applies **Cache-Aware `MoE-Spec`** verification-time miss budgeting in-place on host routing
/// buffers for hybrid GPU+CPU MoE offload engines.
///
/// # Invariants
/// 1. **Anchor bit-exactness**: 100% of anchor token `0`'s `topk` experts (`topk_ids[0..topk]`)
///    and weights are unconditionally pinned (whether VRAM-resident or DDR5 CPU miss).
/// 2. **VRAM-free preservation**: Every expert `e` with `is_resident[e] == true` is unconditionally
///    kept at zero budget cost (already resident in GPU VRAM).
/// 3. **DDR5 miss cap**: Among non-pinned, non-resident experts activated by draft slots
///    `1..seq_len`, only the top `miss_budget` experts by aggregated routing weight (tie-broken
///    deterministically by smaller expert ID) are kept; all other draft misses are pruned.
#[expect(
    clippy::too_many_arguments,
    reason = "hot-path zero-alloc budgeting entrypoint mirrors apply_moe_spec_budget_host"
)]
pub fn apply_cache_aware_moe_spec_budget_host(
    topk_ids: &mut [u32],
    topk_weights: &mut [f32],
    is_resident: &[bool],
    seq_len: usize,
    topk: usize,
    n_exp: usize,
    miss_budget: usize,
    renorm: bool,
) -> MoeSpecStats {
    let total_slots = seq_len.saturating_mul(topk);
    assert!(
        topk_ids.len() >= total_slots && topk_weights.len() >= total_slots,
        "topk buffers ({}, {}) smaller than seq_len * topk ({total_slots})",
        topk_ids.len(),
        topk_weights.len()
    );

    if topk == 0 || n_exp == 0 || !(MOE_SPEC_MIN_SEQ_LEN..=MOE_SPEC_MAX_SEQ_LEN).contains(&seq_len)
    {
        return MoeSpecStats::default();
    }

    if n_exp <= STACK_MAX_EXPERTS {
        let mut seen = [false; STACK_MAX_EXPERTS];
        let mut pinned = [false; STACK_MAX_EXPERTS];
        let mut kept = [false; STACK_MAX_EXPERTS];
        let mut agg = [0.0f32; STACK_MAX_EXPERTS];
        let mut scratch = ExpertScratch {
            seen: &mut seen[..n_exp],
            pinned: &mut pinned[..n_exp],
            kept: &mut kept[..n_exp],
            agg: &mut agg[..n_exp],
        };
        apply_cache_aware_with_scratch(
            topk_ids,
            topk_weights,
            is_resident,
            seq_len,
            topk,
            miss_budget,
            renorm,
            &mut scratch,
        )
    } else {
        let mut seen = vec![false; n_exp];
        let mut pinned = vec![false; n_exp];
        let mut kept = vec![false; n_exp];
        let mut agg = vec![0.0f32; n_exp];
        let mut scratch = ExpertScratch {
            seen: &mut seen,
            pinned: &mut pinned,
            kept: &mut kept,
            agg: &mut agg,
        };
        apply_cache_aware_with_scratch(
            topk_ids,
            topk_weights,
            is_resident,
            seq_len,
            topk,
            miss_budget,
            renorm,
            &mut scratch,
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "internal stack/heap helper")]
fn apply_cache_aware_with_scratch(
    topk_ids: &mut [u32],
    topk_weights: &mut [f32],
    is_resident: &[bool],
    seq_len: usize,
    topk: usize,
    miss_budget: usize,
    renorm: bool,
    sc: &mut ExpertScratch<'_>,
) -> MoeSpecStats {
    let n_exp = sc.seen.len();
    let total_slots = seq_len * topk;

    // 1. Pin 100% of anchor token 0's routed experts.
    let mut n_kept = 0usize;
    for &raw_id in &topk_ids[..topk] {
        let eid = raw_id as usize;
        if eid < n_exp && !sc.pinned[eid] {
            sc.pinned[eid] = true;
            sc.kept[eid] = true;
            n_kept += 1;
        }
    }

    // 2. Scan all slots: keep every VRAM-resident expert for FREE, aggregate weights for misses.
    let mut n_unique = 0usize;
    let mut n_draft_misses = 0usize;
    for ts in 0..total_slots {
        let eid = topk_ids[ts] as usize;
        if eid < n_exp {
            if !sc.seen[eid] {
                sc.seen[eid] = true;
                n_unique += 1;
                if !sc.pinned[eid] {
                    if is_resident.get(eid).copied().unwrap_or(false) {
                        sc.kept[eid] = true;
                        n_kept += 1;
                    } else {
                        n_draft_misses += 1;
                    }
                }
            }
            sc.agg[eid] += topk_weights[ts];
        }
    }

    if n_draft_misses <= miss_budget {
        return MoeSpecStats {
            unique_before: n_unique,
            unique_after: n_unique,
            pruned_slots: 0,
            renormed_tokens: 0,
        };
    }

    // 3. Keep only the top `miss_budget` highest-weight non-resident draft experts.
    let mut taken = 0usize;
    if miss_budget > 0 {
        let mut miss_cands: Vec<(usize, f32)> = Vec::with_capacity(n_draft_misses);
        for eid in 0..n_exp {
            if sc.seen[eid] && !sc.kept[eid] {
                miss_cands.push((eid, sc.agg[eid]));
            }
        }
        miss_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        taken = miss_budget.min(miss_cands.len());
        for &(eid, _) in &miss_cands[..taken] {
            sc.kept[eid] = true;
        }
    }

    let (pruned_slots, renormed_tokens) =
        prune_and_renorm_draft_tokens(topk_ids, topk_weights, seq_len, topk, sc.kept, renorm);

    MoeSpecStats {
        unique_before: n_unique,
        unique_after: n_kept + taken,
        pruned_slots,
        renormed_tokens,
    }
}

fn prune_and_renorm_draft_tokens(
    topk_ids: &mut [u32],
    topk_weights: &mut [f32],
    seq_len: usize,
    topk: usize,
    kept: &[bool],
    renorm: bool,
) -> (usize, usize) {
    let n_exp = kept.len();
    let mut pruned_slots = 0usize;
    let mut renormed_tokens = 0usize;
    for tok in 1..seq_len {
        let base = tok * topk;
        let mut orig_sum = 0.0f32;
        let mut kept_sum = 0.0f32;
        let mut tok_pruned = false;
        for s in 0..topk {
            let ts = base + s;
            let w = topk_weights[ts];
            orig_sum += w;
            let eid = topk_ids[ts] as usize;
            if eid < n_exp && kept[eid] {
                kept_sum += w;
            } else {
                topk_ids[ts] = MOE_SPEC_PRUNED_ID;
                topk_weights[ts] = 0.0;
                pruned_slots += 1;
                tok_pruned = true;
            }
        }
        if tok_pruned && renorm && kept_sum > 0.0 && kept_sum < orig_sum {
            let scale = orig_sum / kept_sum;
            for s in 0..topk {
                let ts = base + s;
                if topk_ids[ts] != MOE_SPEC_PRUNED_ID {
                    topk_weights[ts] *= scale;
                }
            }
            renormed_tokens += 1;
        }
    }
    (pruned_slots, renormed_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn count_unique_active(topk_ids: &[u32]) -> usize {
        topk_ids
            .iter()
            .copied()
            .filter(|&id| id != MOE_SPEC_PRUNED_ID)
            .collect::<HashSet<u32>>()
            .len()
    }

    #[test]
    fn parse_env_defaults_and_overrides() {
        assert_eq!(
            MoeSpecConfig::parse_env(None, None),
            MoeSpecConfig {
                budget: 0,
                miss_budget: None,
                renorm: true,
            }
        );
        assert_eq!(
            MoeSpecConfig::parse_env(Some("24"), Some("0")),
            MoeSpecConfig {
                budget: 24,
                miss_budget: None,
                renorm: false,
            }
        );
        assert_eq!(
            MoeSpecConfig::parse_env(Some(" 16 "), Some("FALSE")),
            MoeSpecConfig {
                budget: 16,
                miss_budget: None,
                renorm: false,
            }
        );
        assert_eq!(
            MoeSpecConfig::parse_env_with_miss(Some("12"), Some("2"), Some("1")),
            MoeSpecConfig {
                budget: 12,
                miss_budget: Some(2),
                renorm: true,
            }
        );
        assert_eq!(
            MoeSpecConfig::parse_env_with_miss(None, Some("0"), None),
            MoeSpecConfig {
                budget: 0,
                miss_budget: Some(0),
                renorm: true,
            }
        );
        assert_eq!(
            MoeSpecConfig::parse_env_with_miss(None, Some("off"), None).miss_budget,
            None
        );
        let cfg = MoeSpecConfig {
            budget: 4,
            miss_budget: Some(0),
            renorm: true,
        };
        assert!(!cfg.should_apply(1, 8));
        assert!(cfg.should_apply(2, 8));
        assert!(cfg.should_apply(12, 8));
        assert!(!cfg.should_apply(13, 8));
        assert!(!cfg.should_apply(32, 8));
        assert!(!cfg.should_apply_cache_aware(1, 8));
        assert!(cfg.should_apply_cache_aware(2, 8));
        assert!(cfg.should_apply_cache_aware(12, 8));
        assert!(!cfg.should_apply_cache_aware(13, 8));
        assert_eq!(cfg.effective_budget(8), 8);
    }

    fn f32_bits(slice: &[f32]) -> Vec<u32> {
        slice.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn disabled_decode_and_prefill_are_untouched() {
        // seq_len == 1 (base decode)
        let orig_ids = vec![3, 7, 11, 15];
        let orig_w = vec![0.4, 0.3, 0.2, 0.1];
        let mut ids = orig_ids.clone();
        let mut w = orig_w.clone();
        let st = apply_moe_spec_budget_host(&mut ids, &mut w, 1, 4, 64, 4, true);
        assert_eq!(st, MoeSpecStats::default());
        assert_eq!(ids, orig_ids);
        assert_eq!(f32_bits(&w), f32_bits(&orig_w));

        // seq_len == 32 (prefill)
        let mut pf_ids: Vec<u32> = (0..128).map(|i| i % 64).collect();
        let mut pf_w = vec![0.25f32; 128];
        let pf_ids_orig = pf_ids.clone();
        let pf_w_orig = pf_w.clone();
        let st_pf = apply_moe_spec_budget_host(&mut pf_ids, &mut pf_w, 32, 4, 64, 8, true);
        assert_eq!(st_pf, MoeSpecStats::default());
        assert_eq!(pf_ids, pf_ids_orig);
        assert_eq!(f32_bits(&pf_w), f32_bits(&pf_w_orig));

        // budget == 0 (disabled)
        let mut b0_ids = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut b0_w = vec![0.25f32; 8];
        let b0_ids_orig = b0_ids.clone();
        let b0_w_orig = b0_w.clone();
        let st_b0 = apply_moe_spec_budget_host(&mut b0_ids, &mut b0_w, 2, 4, 64, 0, true);
        assert_eq!(st_b0, MoeSpecStats::default());
        assert_eq!(b0_ids, b0_ids_orig);
        assert_eq!(f32_bits(&b0_w), f32_bits(&b0_w_orig));
    }

    #[test]
    fn anchor_token_zero_is_never_modified_even_when_budget_equals_topk() {
        let topk = 4;
        let seq_len = 4;
        // Token 0 has experts {10, 20, 30, 40} with tiny weights; draft tokens have huge weights
        // on disjoint experts. Anchor invariant must still pin 100% of token 0!
        let mut ids = vec![
            10, 20, 30, 40, // tok 0 (anchor)
            1, 2, 3, 4, // tok 1 (all disjoint -> all pruned)
            10, 5, 6, 7, // tok 2 (shares 10 with anchor)
            20, 30, 8, 9, // tok 3 (shares 20, 30 with anchor)
        ];
        let mut w: Vec<f32> = vec![
            0.01, 0.02, 0.03, 0.04, // tok 0
            0.90, 0.80, 0.70, 0.60, // tok 1
            0.20, 0.30, 0.25, 0.25, // tok 2 (sum = 1.0)
            0.15, 0.35, 0.25, 0.25, // tok 3 (sum = 1.0)
        ];
        let anchor_ids_orig = ids[..topk].to_vec();
        let anchor_w_bits_orig: Vec<u32> = w[..topk].iter().map(|v| v.to_bits()).collect();

        // budget == 2 < topk => clamped to effective_budget = topk = 4.
        let st = apply_moe_spec_budget_host(&mut ids, &mut w, seq_len, topk, 64, 2, true);
        assert_eq!(st.unique_before, 13);
        assert_eq!(st.unique_after, 4);
        assert_eq!(count_unique_active(&ids), 4);

        // Anchor token 0 bit-exact!
        assert_eq!(&ids[..topk], anchor_ids_orig.as_slice());
        let anchor_w_bits_after: Vec<u32> = w[..topk].iter().map(|v| v.to_bits()).collect();
        assert_eq!(anchor_w_bits_after, anchor_w_bits_orig);

        // Token 1 had all 4 experts pruned -> all zero weights and PRUNED_ID.
        for s in 0..topk {
            assert_eq!(ids[topk + s], MOE_SPEC_PRUNED_ID);
            assert_eq!(w[topk + s].to_bits(), 0.0f32.to_bits());
        }

        // Token 2 kept only expert 10 -> renormalized weight == 1.0.
        assert_eq!(ids[2 * topk], 10);
        assert!((w[2 * topk] - 1.0).abs() < 1e-6);
        for s in 1..topk {
            assert_eq!(ids[2 * topk + s], MOE_SPEC_PRUNED_ID);
            assert_eq!(w[2 * topk + s].to_bits(), 0.0f32.to_bits());
        }

        // Token 3 kept experts 20 (0.15) and 30 (0.35) -> rescaled by 1.0 / 0.50 = 2.0.
        assert_eq!(ids[3 * topk], 20);
        assert_eq!(ids[3 * topk + 1], 30);
        assert!((w[3 * topk] - 0.30).abs() < 1e-6);
        assert!((w[3 * topk + 1] - 0.70).abs() < 1e-6);
        assert_eq!(st.pruned_slots, 9);
        assert_eq!(st.renormed_tokens, 2);
    }

    #[test]
    fn selects_highest_weight_non_pinned_with_deterministic_tie_break_and_renorm() {
        let topk = 2;
        let seq_len = 5;
        // Anchor pins {0, 1}. Non-pinned experts:
        // - 5: agg = 0.60 (tok 1) + 0.50 (tok 2) = 1.10 -> #1
        // - 3: agg = 0.50 (tok 3) -> tied with 7 (0.50), smaller ID 3 wins -> #2
        // - 7: agg = 0.50 (tok 4) -> pruned when budget == 4!
        // - 2: agg = 0.40 (tok 1) -> pruned
        // - 4: agg = 0.30 (tok 2) -> pruned
        // - 6: agg = 0.20 (tok 3) -> pruned
        // - 8: agg = 0.10 (tok 4) -> pruned
        let mut ids = vec![
            0, 1, // tok 0 (anchor)
            5, 2, // tok 1 (orig_sum = 1.0)
            5, 4, // tok 2 (orig_sum = 0.8)
            3, 6, // tok 3 (orig_sum = 0.7)
            7, 8, // tok 4 (orig_sum = 0.6 -> all pruned)
        ];
        let mut w = vec![
            0.55, 0.45, // tok 0
            0.60, 0.40, // tok 1
            0.50, 0.30, // tok 2
            0.50, 0.20, // tok 3
            0.50, 0.10, // tok 4
        ];

        let st = apply_moe_spec_budget_host(&mut ids, &mut w, seq_len, topk, 32, 4, true);
        assert_eq!(st.unique_before, 9);
        assert_eq!(st.unique_after, 4);
        assert_eq!(count_unique_active(&ids), 4);
        assert_eq!(st.pruned_slots, 5);
        assert_eq!(st.renormed_tokens, 3);

        // Kept set must be {0, 1, 5, 3}.
        assert_eq!(ids[2], 5);
        assert_eq!(ids[3], MOE_SPEC_PRUNED_ID);
        assert!((w[2] - 1.0).abs() < 1e-6);

        assert_eq!(ids[4], 5);
        assert_eq!(ids[5], MOE_SPEC_PRUNED_ID);
        assert!((w[4] - 0.8).abs() < 1e-6);

        assert_eq!(ids[6], 3);
        assert_eq!(ids[7], MOE_SPEC_PRUNED_ID);
        assert!((w[6] - 0.7).abs() < 1e-6);

        assert_eq!(ids[8], MOE_SPEC_PRUNED_ID);
        assert_eq!(ids[9], MOE_SPEC_PRUNED_ID);
        assert_eq!(w[8].to_bits(), 0.0f32.to_bits());
        assert_eq!(w[9].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn no_renorm_preserves_raw_surviving_weights() {
        let mut ids = vec![0, 1, 0, 2, 1, 3];
        let mut w = vec![0.6, 0.4, 0.3, 0.7, 0.25, 0.75];
        let st = apply_moe_spec_budget_host(&mut ids, &mut w, 3, 2, 16, 2, false);
        assert_eq!(st.unique_after, 2);
        assert_eq!(st.pruned_slots, 2);
        assert_eq!(st.renormed_tokens, 0);
        // Surviving draft weights must remain untouched (0.3 and 0.25).
        assert_eq!(w[2].to_bits(), 0.3f32.to_bits());
        assert_eq!(w[3].to_bits(), 0.0f32.to_bits());
        assert_eq!(w[4].to_bits(), 0.25f32.to_bits());
        assert_eq!(w[5].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn large_expert_count_fallback_exceeding_stack_cap() {
        // n_exp = 600 > STACK_MAX_EXPERTS (512) exercises heap fallback cleanly.
        let mut ids = vec![510, 520, 530, 540, 550, 560];
        let mut w = vec![0.5, 0.5, 0.8, 0.2, 0.9, 0.1];
        let st = apply_moe_spec_budget_host(&mut ids, &mut w, 3, 2, 600, 3, true);
        assert_eq!(st.unique_before, 6);
        assert_eq!(st.unique_after, 3);
        assert_eq!(count_unique_active(&ids), 3);
        // Kept set: {510, 520, 550}.
        assert_eq!(ids[0], 510);
        assert_eq!(ids[1], 520);
        assert_eq!(ids[4], 550);
        assert!((w[4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cache_aware_keeps_all_vram_resident_for_free_and_caps_only_draft_misses() {
        let topk = 2;
        let seq_len = 4;
        // Anchor tok 0 uses {0 (miss!), 1 (resident)} -> BOTH pinned bit-exact.
        // Resident VRAM experts: {1, 2, 3, 4} (all kept for FREE regardless of miss_budget!).
        // Draft non-resident misses:
        // - 10: weight 0.70 (tok 1) -> rank #1 miss
        // - 11: weight 0.50 (tok 2) -> tied with 12 (0.50), smaller ID 11 wins -> rank #2 miss
        // - 12: weight 0.50 (tok 3) -> pruned at miss_budget=2
        let mut is_resident = vec![false; 32];
        for e in [1usize, 2, 3, 4] {
            is_resident[e] = true;
        }
        let mut ids = vec![
            0, 1, // tok 0 (anchor: 0 is miss, 1 is resident -> both pinned!)
            2, 10, // tok 1 (2 resident, 10 miss)
            3, 11, // tok 2 (3 resident, 11 miss)
            4, 12, // tok 3 (4 resident, 12 miss -> 12 pruned when miss_budget=2)
        ];
        let mut w: Vec<f32> = vec![
            0.40, 0.60, // tok 0
            0.30, 0.70, // tok 1
            0.50, 0.50, // tok 2
            0.50, 0.50, // tok 3
        ];
        let anchor_w_orig: Vec<u32> = w[..topk].iter().map(|v| v.to_bits()).collect();

        let st = apply_cache_aware_moe_spec_budget_host(
            &mut ids,
            &mut w,
            &is_resident,
            seq_len,
            topk,
            32,
            2,
            true,
        );
        assert_eq!(st.unique_before, 8);
        assert_eq!(st.unique_after, 7); // {0,1} anchor + {2,3,4} resident + {10,11} misses
        assert_eq!(st.pruned_slots, 1);
        assert_eq!(st.renormed_tokens, 1);
        // Anchor token 0 untouched bit-exact (including its CPU miss expert 0).
        assert_eq!(&ids[..2], &[0, 1]);
        assert_eq!(
            w[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            anchor_w_orig
        );
        // All resident experts {2, 3, 4} kept; misses {10, 11} kept; miss 12 pruned and tok 3 renormed.
        assert_eq!(&ids[2..6], &[2, 10, 3, 11]);
        assert_eq!(ids[6], 4);
        assert_eq!(ids[7], MOE_SPEC_PRUNED_ID);
        assert!((w[6] - 1.0).abs() < 1e-6);
        assert_eq!(w[7].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn cache_aware_zero_miss_budget_eliminates_all_extra_cpu_misses() {
        let mut is_resident = vec![false; 16];
        is_resident[2] = true;
        is_resident[3] = true;
        let mut ids = vec![
            0, 1, // anchor (both misses -> still pinned!)
            2, 9, // tok 1 (2 resident kept, 9 miss pruned)
            3, 10, // tok 2 (3 resident kept, 10 miss pruned)
            11, 12, // tok 3 (both misses pruned)
        ];
        let mut w: Vec<f32> = vec![0.5, 0.5, 0.25, 0.75, 0.4, 0.6, 0.5, 0.5];
        let st = apply_cache_aware_moe_spec_budget_host(
            &mut ids,
            &mut w,
            &is_resident,
            4,
            2,
            16,
            0,
            true,
        );
        assert_eq!(st.unique_after, 4); // {0, 1} anchor + {2, 3} resident
        assert_eq!(st.pruned_slots, 4);
        assert_eq!(&ids[..2], &[0, 1]);
        assert_eq!(ids[2], 2);
        assert_eq!(ids[3], MOE_SPEC_PRUNED_ID);
        assert!((w[2] - 1.0).abs() < 1e-6);
        assert_eq!(ids[4], 3);
        assert_eq!(ids[5], MOE_SPEC_PRUNED_ID);
        assert!((w[4] - 1.0).abs() < 1e-6);
        assert_eq!(&ids[6..8], &[MOE_SPEC_PRUNED_ID, MOE_SPEC_PRUNED_ID]);
    }
}
