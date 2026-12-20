//! Zero-latency generic hybrid n-gram prompt/history lookup drafter.
//!
//! Maintains a compact L2-resident 4-way set-associative trigram index (`256 KiB`) over the
//! sequence token history (prompt + committed generation). At the start of a speculative round,
//! candidate continuations can either be:
//!
//! - **Hybrid-gated** by a neural drafter's free `T1` hint (Qwen 4 MTP, DeepSeek-V4.1 DSpark /
//!   DFly-2, or DFlash-2): when copying, editing, refactoring, or quoting spans from the prompt
//!   or prior output, `T1` agrees with `history[p + 1]`, allowing `5/6/7 -> 15 -> 31` tokens to
//!   be drafted with **0 extra GPU draft steps**.
//! - **Standalone (hint = `None`)**: requires a 7-gram suffix match (`NO_HINT_MIN_CTX = 7`) so
//!   any decoder (`GenericDecoderEngine` or MoE) gets zero-GPU-cost copy/edit streak drafting
//!   with 100% lossless target verification.

/// Default tier-0 lookup draft cap (`7`, matching Qwen 4 `MAX_QWEN4_DRAFT`).
pub const DEFAULT_INITIAL_LOOKUP_DRAFT: usize = 7;
/// Intermediate copy-streak draft cap (tier 1) before escalating to [`MAX_LOOKUP_DRAFT`].
pub const MID_STREAK_LOOKUP_DRAFT: usize = 15;
/// Maximum draft tokens proposed by prompt lookup during a sustained copy streak (`31`).
///
/// Lookup cap ramps 3-tier (`initial_cap -> 15 -> 31`) as consecutive copy rounds succeed.
pub const MAX_LOOKUP_DRAFT: usize = 31;

/// Power-of-two bucket count (`16_384 * 4 * 4 B = 256 KiB`, fits in CPU L2 cache).
const TABLE_BUCKETS: usize = 16_384;
/// Number of most-recent positions kept per trigram hash bucket.
const BUCKET_WAYS: usize = 4;
/// Sentinel marking an unused bucket slot.
const EMPTY: u32 = u32::MAX;
/// Maximum backward context length inspected when ranking candidate matches.
const MAX_CTX_SCAN: usize = 16;
/// Minimum suffix match length (tokens before `T1`) to start a lookup hit when `T1` agrees.
/// Requiring 6 suffix tokens + `T1` agreement (= 7 consecutive tokens) eliminates false
/// positives on math/code/CoT generation while catching verbatim edits/copies immediately.
const INITIAL_MIN_CTX: usize = 6;
/// Relaxed minimum suffix match length (tokens before `T1`) while already in an active copy streak.
const STREAK_MIN_CTX: usize = 4;
/// Minimum suffix match length required when no `T1` neural hint is available.
const NO_HINT_MIN_CTX: usize = 7;
/// Cooldown rounds after a low-acceptance lookup round.
const MISS_COOLDOWN_ROUNDS: u8 = 6;

#[inline]
fn hash_trigram(a: u32, b: u32, c: u32) -> usize {
    let mut h = u64::from(a).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= u64::from(b).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= u64::from(c).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to TABLE_BUCKETS - 1 (< 2^14)"
    )]
    let idx = (h as usize) & (TABLE_BUCKETS - 1);
    idx
}

/// Summary counters for prompt-lookup hits during a decode run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptLookupStats {
    /// Number of speculative rounds drafted via prompt/history lookup (0 GPU draft steps).
    pub rounds: usize,
    /// Total tokens proposed via prompt/history lookup.
    pub drafted: usize,
    /// Total prompt-lookup proposed tokens accepted by target verification.
    pub accepted: usize,
}

/// Fast CPU n-gram suffix matcher usable standalone or paired with any neural drafter
/// (Qwen 4 MTP, DeepSeek-V4.1 DSpark/DFly-2, DFlash-2, or `GenericDecoderEngine`).
#[derive(Clone, Debug)]
pub struct PromptLookup {
    enabled: bool,
    initial_cap: usize,
    history: Vec<u32>,
    table: Vec<[u32; BUCKET_WAYS]>,
    /// 3-tier copy-streak ramp: `0` -> `initial_cap`, `1` -> `15`, `2` -> `31`.
    streak_level: u8,
    cooldown: u8,
    stats: PromptLookupStats,
}

impl PromptLookup {
    /// Allocates a new lookup index with the default tier-0 cap (`7 -> 15 -> 31`).
    ///
    /// Controlled by `SIPHON_PROMPT_LOOKUP` in runtime callers (enabled by default; set
    /// `SIPHON_PROMPT_LOOKUP=0` to disable for A/B benchmarking).
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self::with_initial_cap(enabled, DEFAULT_INITIAL_LOOKUP_DRAFT)
    }

    /// Allocates a new lookup index with a custom tier-0 cap (e.g. `5` for DSpark or `6` for
    /// DFly-2, ramping `initial_cap -> 15 -> 31` on sustained copy streaks).
    #[must_use]
    pub fn with_initial_cap(enabled: bool, initial_cap: usize) -> Self {
        Self {
            enabled,
            initial_cap: initial_cap.clamp(2, MAX_LOOKUP_DRAFT),
            history: Vec::with_capacity(4096),
            table: vec![[EMPTY; BUCKET_WAYS]; TABLE_BUCKETS],
            streak_level: 0,
            cooldown: 0,
            stats: PromptLookupStats::default(),
        }
    }

    /// Returns whether prompt lookup is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of committed tokens currently tracked in history.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.history.len()
    }

    /// Returns `true` when no tokens have been observed yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// Current cumulative prompt-lookup statistics.
    #[must_use]
    pub const fn stats(&self) -> PromptLookupStats {
        self.stats
    }

    /// Clears history, hash buckets, streak/cooldown state, and statistics.
    pub fn reset(&mut self) {
        self.history.clear();
        self.table.fill([EMPTY; BUCKET_WAYS]);
        self.streak_level = 0;
        self.cooldown = 0;
        self.stats = PromptLookupStats::default();
    }

    /// Restores the lookup index to match `prefix`: O(1) truncate when `self.history` already
    /// starts with `prefix` (stale bucket positions `>= prefix.len()` are naturally ignored by
    /// bounds checks), or full reset + rebuild otherwise.
    pub fn restore_prefix(&mut self, prefix: &[u32]) {
        if !self.enabled {
            return;
        }
        if self.history.len() >= prefix.len() && self.history[..prefix.len()] == *prefix {
            self.history.truncate(prefix.len());
            self.streak_level = 0;
            self.cooldown = 0;
            self.stats = PromptLookupStats::default();
            return;
        }
        self.reset();
        self.observe_slice(prefix);
    }

    /// Appends committed tokens `[start..start+tokens.len()]` to history and indexes their trigrams.
    pub fn observe_slice(&mut self, tokens: &[u32]) {
        if !self.enabled {
            return;
        }
        self.history.reserve(tokens.len());
        for &tok in tokens {
            self.observe_one(tok);
        }
    }

    /// Appends a single committed token to history and indexes the trigram ending at it.
    pub fn observe_one(&mut self, tok: u32) {
        if !self.enabled {
            return;
        }
        let pos = self.history.len();
        self.history.push(tok);
        if pos >= 2
            && let Ok(pos_u32) = u32::try_from(pos)
        {
            let a = self.history[pos - 2];
            let b = self.history[pos - 1];
            let bucket = &mut self.table[hash_trigram(a, b, tok)];
            bucket[3] = bucket[2];
            bucket[2] = bucket[1];
            bucket[1] = bucket[0];
            bucket[0] = pos_u32;
        }
    }

    #[inline]
    const fn tier_cap(&self) -> usize {
        match self.streak_level {
            0 => self.initial_cap,
            1 => MID_STREAK_LOOKUP_DRAFT,
            _ => MAX_LOOKUP_DRAFT,
        }
    }

    #[inline]
    const fn min_ctx_with_hint(&self) -> usize {
        if self.streak_level > 0 {
            STREAK_MIN_CTX
        } else {
            INITIAL_MIN_CTX
        }
    }

    #[inline]
    fn min_avail(k_max: usize) -> usize {
        k_max.clamp(1, 3)
    }

    /// Computes how many suffix tokens ending at `root_token` (not yet pushed to `self.history`)
    /// match `history[..=cand_pos]`.
    #[inline]
    fn suffix_match_len(&self, cand_pos: usize, root_token: u32) -> usize {
        if self.history[cand_pos] != root_token {
            return 0;
        }
        let n = self.history.len();
        let max_back = (cand_pos + 1).min(n + 1).min(MAX_CTX_SCAN);
        let mut matched = 1usize;
        while matched < max_back && self.history[cand_pos - matched] == self.history[n - matched] {
            matched += 1;
        }
        matched
    }

    /// Computes how many suffix tokens ending at the last observed token (`history[n - 1]`)
    /// match `history[..=cand_pos]`.
    #[inline]
    fn suffix_match_len_observed(&self, cand_pos: usize) -> usize {
        let tip = self.history.len() - 1;
        if self.history[cand_pos] != self.history[tip] {
            return 0;
        }
        let max_back = (cand_pos + 1).min(tip + 1).min(MAX_CTX_SCAN);
        let mut matched = 1usize;
        while matched < max_back && self.history[cand_pos - matched] == self.history[tip - matched]
        {
            matched += 1;
        }
        matched
    }

    /// O(1) pre-check before touching any GPU sync: returns `true` iff there is at least one
    /// eligible suffix candidate for `root_token` (not yet observed) at `expected_pos`.
    #[must_use]
    pub fn has_candidate(
        &self,
        expected_pos: usize,
        root_token: u32,
        k_max: usize,
        has_t1_hint: bool,
    ) -> bool {
        if !self.enabled
            || self.cooldown > 0
            || k_max < 2
            || self.history.len() != expected_pos
            || expected_pos < 3
        {
            return false;
        }
        let min_ctx = if has_t1_hint {
            self.min_ctx_with_hint()
        } else {
            NO_HINT_MIN_CTX
        };
        let min_avail = Self::min_avail(k_max);
        let n = self.history.len();
        let a = self.history[n - 2];
        let b = self.history[n - 1];
        let bucket = self.table[hash_trigram(a, b, root_token)];
        for &raw in &bucket {
            if raw == EMPTY {
                break;
            }
            let p = raw as usize;
            if p < 2 || p + min_avail >= n {
                continue;
            }
            if self.suffix_match_len(p, root_token) >= min_ctx {
                return true;
            }
        }
        false
    }

    /// Searches the 4-way trigram bucket for the strongest continuation of `root_token` (which
    /// has not yet been appended to `self.history`), optionally disambiguated and verified by a
    /// drafter's `T1` prediction (`t1_hint`).
    ///
    /// Returns `Some((draft_tokens, len))` with `1 <= len <= cap`, where `cap` ramps 3-tier
    /// `initial_cap -> 15 -> 31` ([`MAX_LOOKUP_DRAFT`]) as sustained copy streaks succeed.
    #[must_use]
    pub fn propose(
        &self,
        expected_pos: usize,
        root_token: u32,
        t1_hint: Option<u32>,
        k_max: usize,
    ) -> Option<([u32; MAX_LOOKUP_DRAFT], usize)> {
        let cap = k_max.min(self.tier_cap());
        if !self.enabled
            || self.cooldown > 0
            || cap < 2
            || self.history.len() != expected_pos
            || expected_pos < 3
        {
            return None;
        }
        let min_ctx = if t1_hint.is_some() {
            self.min_ctx_with_hint()
        } else {
            NO_HINT_MIN_CTX
        };
        let min_avail = Self::min_avail(cap);
        let n = self.history.len();
        let a = self.history[n - 2];
        let b = self.history[n - 1];
        let bucket = self.table[hash_trigram(a, b, root_token)];

        let mut best: Option<(usize, usize)> = None; // (ctx_len, cand_pos)
        for &raw in &bucket {
            if raw == EMPTY {
                break;
            }
            let p = raw as usize;
            if p < 2 || p + min_avail >= n {
                continue;
            }
            if let Some(t1) = t1_hint
                && self.history[p + 1] != t1
            {
                continue;
            }
            let ctx_len = self.suffix_match_len(p, root_token);
            if ctx_len < min_ctx {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_ctx, best_p)) => {
                    ctx_len > best_ctx || (ctx_len == best_ctx && p > best_p)
                }
            };
            if better {
                best = Some((ctx_len, p));
            }
        }

        let (_, p) = best?;
        let raw_avail = (n - 1 - p).min(cap);
        if raw_avail < min_avail {
            return None;
        }
        // Snap wide partial matches (`16..31`) down to `15` so CUDA verify graphs stay focused on
        // `{<=initial_cap, 15, 31}` without one-off capture stalls near end-of-history.
        let avail = if raw_avail > MID_STREAK_LOOKUP_DRAFT && raw_avail < MAX_LOOKUP_DRAFT {
            MID_STREAK_LOOKUP_DRAFT
        } else {
            raw_avail
        };
        let mut out = [0u32; MAX_LOOKUP_DRAFT];
        out[..avail].copy_from_slice(&self.history[p + 1..p + 1 + avail]);
        Some((out, avail))
    }

    /// Searches the 4-way trigram bucket for the strongest continuation following the most
    /// recently observed token (`history.last()`), optionally gated by a neural `T1` hint
    /// (`hint_tok`).
    ///
    /// On a hit, writes `1..=max_draft.min(tier_cap)` continuation tokens into `out` and
    /// returns `true`. On a miss (or while disabled / in cooldown), clears `out` and returns
    /// `false`.
    pub fn propose_with_hint(
        &self,
        hint_tok: Option<u32>,
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        out.clear();
        let cap = max_draft.min(self.tier_cap());
        let n = self.history.len();
        if !self.enabled || self.cooldown > 0 || cap < 2 || n < 4 {
            return false;
        }
        let min_ctx = if hint_tok.is_some() {
            self.min_ctx_with_hint()
        } else {
            NO_HINT_MIN_CTX
        };
        let min_avail = Self::min_avail(cap);
        let tip = n - 1;
        let bucket = self.table[hash_trigram(
            self.history[tip - 2],
            self.history[tip - 1],
            self.history[tip],
        )];

        let mut best: Option<(usize, usize)> = None;
        for &raw in &bucket {
            if raw == EMPTY {
                break;
            }
            let p = raw as usize;
            // Skip stale positions from truncated prefixes, the tip itself, or matches too close
            // to the tip to supply `min_avail` continuation tokens.
            if p < 2 || p >= tip || tip - p < min_avail {
                continue;
            }
            if let Some(t1) = hint_tok
                && self.history[p + 1] != t1
            {
                continue;
            }
            let ctx_len = self.suffix_match_len_observed(p);
            if ctx_len < min_ctx {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_ctx, best_p)) => {
                    ctx_len > best_ctx || (ctx_len == best_ctx && p > best_p)
                }
            };
            if better {
                best = Some((ctx_len, p));
            }
        }

        let Some((_, p)) = best else {
            return false;
        };
        let raw_avail = (tip - p).min(cap);
        if raw_avail < min_avail {
            return false;
        }
        let avail = if raw_avail > MID_STREAK_LOOKUP_DRAFT && raw_avail < MAX_LOOKUP_DRAFT {
            MID_STREAK_LOOKUP_DRAFT
        } else {
            raw_avail
        };
        out.extend_from_slice(&self.history[p + 1..p + 1 + avail]);
        true
    }

    /// Records the outcome of a speculative round:
    /// - `drafted > 0`: updates lookup hit counters and streak/cooldown state.
    /// - `drafted == 0`: marks a non-lookup round (resets streak and decays cooldown).
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            self.record_lookup_round(drafted, accepted);
        } else {
            self.record_mtp_round();
        }
    }

    /// Records the outcome of a prompt-lookup speculative round.
    pub fn record_lookup_round(&mut self, drafted: usize, accepted: usize) {
        self.stats.rounds += 1;
        self.stats.drafted += drafted;
        self.stats.accepted += accepted;
        if (drafted >= 12 && accepted >= 10)
            || (self.streak_level >= 2 && drafted > 0 && accepted == drafted)
        {
            self.streak_level = 2;
        } else if accepted >= 4 || (drafted > 0 && accepted == drafted) {
            self.streak_level = 1;
        } else if accepted <= 2 && drafted >= 4 {
            self.streak_level = 0;
            self.cooldown = MISS_COOLDOWN_ROUNDS;
        } else {
            self.streak_level = 0;
        }
    }

    /// Notes a non-lookup (MTP / DSpark / DFly-2 / dense) round so cooldown decays and copy
    /// streak resets cleanly.
    pub fn record_mtp_round(&mut self) {
        self.streak_level = 0;
        self.cooldown = self.cooldown.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_hint_disambiguates_repeated_trigrams() {
        let mut pl = PromptLookup::new(true);
        // Two occurrences of the same 6-gram [10, 20, 30, 31, 32, 40] with different continuations.
        pl.observe_slice(&[
            1, 2, 10, 20, 30, 31, 32, 40, 101, 102, 103, 104, 105, // older match -> 101..105
            9, 8, 10, 20, 30, 31, 32, 40, 201, 202, 203, 204, 205, // newer match -> 201..205
            7, 6, 10, 20, 30, 31, 32, // current suffix before root_token=40
        ]);
        let pos = pl.len();
        assert!(pl.has_candidate(pos, 40, 7, true));

        // T1=101 picks the older matching branch!
        let (draft, len) = pl.propose(pos, 40, Some(101), 7).expect("older branch");
        assert_eq!(len, 7);
        assert_eq!(&draft[..5], &[101, 102, 103, 104, 105]);

        // T1=201 picks the newer matching branch!
        let (draft2, len2) = pl.propose(pos, 40, Some(201), 7).expect("newer branch");
        assert_eq!(len2, 7);
        assert_eq!(&draft2[..5], &[201, 202, 203, 204, 205]);

        // T1=999 disagrees with both -> falls back to neural drafter!
        assert!(pl.propose(pos, 40, Some(999), 7).is_none());
    }

    #[test]
    fn propose_with_hint_supports_hybrid_and_standalone_7gram_with_streak_ramp() {
        let mut pl = PromptLookup::with_initial_cap(true, 5);
        // Build a long repeatable span (> 40 tokens) to exercise 5 -> 15 -> 31 streak escalation.
        let span: Vec<u32> = (100..150).collect();
        pl.observe_slice(&span);
        // Repeat the first 7 tokens [100..107] so standalone 7-gram (hint=None) matches!
        pl.observe_slice(&span[..7]);

        let mut out = Vec::new();
        // Standalone (no hint): tier 0 cap = 5.
        assert!(pl.propose_with_hint(None, MAX_LOOKUP_DRAFT, &mut out));
        assert_eq!(out, vec![107, 108, 109, 110, 111]);

        // Hint disagrees -> no match.
        assert!(!pl.propose_with_hint(Some(999), MAX_LOOKUP_DRAFT, &mut out));
        assert_eq!(out, [] as [u32; 0]);

        // Hint agrees -> matches and escalates streak after acceptance: 5 -> 15 -> 31!
        pl.record_outcome(5, 5);
        assert!(pl.propose_with_hint(Some(107), MAX_LOOKUP_DRAFT, &mut out));
        assert_eq!(out.len(), 15);
        assert_eq!(&out[..], &span[7..22]);

        pl.record_outcome(15, 15);
        assert!(pl.propose_with_hint(Some(107), MAX_LOOKUP_DRAFT, &mut out));
        assert_eq!(out.len(), 31);
        assert_eq!(&out[..], &span[7..38]);

        assert_eq!(
            pl.stats(),
            PromptLookupStats {
                rounds: 2,
                drafted: 20,
                accepted: 20,
            }
        );

        // Non-lookup round resets streak back to tier 0.
        pl.record_outcome(0, 0);
        assert!(pl.propose_with_hint(Some(107), MAX_LOOKUP_DRAFT, &mut out));
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn streak_relaxes_threshold_and_misses_trigger_cooldown() {
        let mut pl = PromptLookup::new(true);
        pl.observe_slice(&[
            49, 50, 51, 52, 60, 61, 62, 63, 64, // 4-gram [49, 50, 51, 52] -> 60..64
            99, 49, 50, 51, // current suffix before root_token=52 (only 4-gram match)
        ]);
        let pos = pl.len();
        // Initial threshold requires 6-gram match.
        assert!(pl.propose(pos, 52, Some(60), 5).is_none());

        // After a successful copy round, 4-gram + T1 agreement is accepted.
        pl.record_lookup_round(5, 4);
        let (draft, len) = pl.propose(pos, 52, Some(60), 5).expect("streak match");
        assert_eq!(len, 5);
        assert_eq!(&draft[..5], &[60, 61, 62, 63, 64]);

        // A low-acceptance lookup round triggers immediate cooldown.
        pl.record_lookup_round(5, 1);
        assert!(!pl.has_candidate(pos, 52, 5, true));
        for _ in 0..MISS_COOLDOWN_ROUNDS {
            pl.record_mtp_round();
        }
        // Cooldown expired (back to initial 6-gram requirement).
        assert_eq!(pl.cooldown, 0);
    }

    #[test]
    fn disabled_or_mismatched_pos_never_proposes() {
        let mut pl = PromptLookup::new(false);
        pl.observe_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3]);
        assert!(pl.propose(11, 4, Some(5), 5).is_none());

        let mut pl2 = PromptLookup::new(true);
        pl2.observe_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3]);
        assert!(pl2.propose(999, 4, Some(5), 5).is_none());
    }

    #[test]
    fn restore_prefix_truncates_in_place_and_ignores_stale_positions() {
        let mut pl = PromptLookup::new(true);
        let base = [
            10u32, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 10, 11, 12, 13, 14,
        ];
        pl.observe_slice(&base);
        // Simulate decode appending tokens after prefix boundary.
        pl.observe_slice(&[15, 20, 21, 22, 99, 98, 97]);
        assert_eq!(pl.len(), base.len() + 7);

        // Restoring `base` truncates in O(1) without losing base matches or leaking stale tail.
        pl.restore_prefix(&base);
        assert_eq!(pl.len(), base.len());
        let (draft, len) = pl.propose(base.len(), 15, Some(20), 5).expect("base match");
        assert_eq!(len, 5);
        assert_eq!(&draft[..5], &[20, 21, 22, 23, 24]);

        // Restoring an unrelated prefix falls back to full rebuild.
        let other = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5];
        pl.restore_prefix(&other);
        assert_eq!(pl.len(), other.len());
        let (draft2, len2) = pl.propose(other.len(), 6, Some(7), 5).expect("other match");
        assert_eq!(len2, 5);
        assert_eq!(&draft2[..5], &[7, 8, 9, 10, 11]);
    }
}
