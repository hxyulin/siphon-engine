//! Zero-latency hybrid n-gram prompt/history lookup drafter for Qwen 4 MTP.
//!
//! Maintains a compact L2-resident 4-way set-associative trigram index over the sequence
//! token history (prompt + committed generation). At the start of a speculative round,
//! candidate continuations are disambiguated and gated against the bundled MTP drafter's
//! free Phase-C `T1` prediction (`pending_t1_tok`):
//!
//! - When copying, editing, refactoring, or quoting spans from the prompt or prior output,
//!   MTP's `T1` agrees with the suffix continuation (`history[p + 1] == t1_tok`), allowing
//!   up to `MAX_QWEN4_DRAFT` (7) tokens to be proposed with **0 GPU draft steps**.
//! - On novel generation where a common n-gram collides by chance, `T1` disagrees (or no
//!   4-gram candidate exists), falling straight through to bundled MTP with zero wasted
//!   verify rounds and 100% bit-for-bit lossless verification in both greedy and coupled
//!   Gumbel-max sampled modes.

use crate::qwen4::mtp_adaptive::MAX_QWEN4_DRAFT;

/// Maximum draft tokens proposed by prompt lookup during a sustained copy streak
/// (`MAX_QWEN4_VERIFY - 1 = 31`). Lookup cap ramps 3-tier `7 -> 15 -> 31` as consecutive
/// copy rounds succeed.
pub(crate) const MAX_QWEN4_LOOKUP_DRAFT: usize = 31;
/// Intermediate copy-streak draft cap (tier 1) before escalating to `MAX_QWEN4_LOOKUP_DRAFT` (31).
const MID_STREAK_LOOKUP_DRAFT: usize = 15;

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
    /// Number of speculative rounds drafted via prompt/history lookup (0 MTP GPU draft steps).
    pub rounds: usize,
    /// Total tokens proposed via prompt/history lookup.
    pub drafted: usize,
    /// Total prompt-lookup proposed tokens accepted by target verification.
    pub accepted: usize,
}

/// Fast CPU n-gram suffix matcher paired with Qwen 4's bundled MTP drafter.
pub(crate) struct PromptLookup {
    enabled: bool,
    history: Vec<u32>,
    table: Vec<[u32; BUCKET_WAYS]>,
    /// 3-tier copy-streak ramp: `0` -> cap 7, `1` -> cap 15, `2` -> cap 31.
    streak_level: u8,
    cooldown: u8,
    stats: PromptLookupStats,
}

impl PromptLookup {
    /// Allocates a new lookup index. Controlled by `SIPHON_PROMPT_LOOKUP` (enabled by default;
    /// set `SIPHON_PROMPT_LOOKUP=0` to disable for A/B benchmarking).
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            history: Vec::with_capacity(4096),
            table: vec![[EMPTY; BUCKET_WAYS]; TABLE_BUCKETS],
            streak_level: 0,
            cooldown: 0,
            stats: PromptLookupStats::default(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.history.len()
    }

    pub(crate) fn stats(&self) -> PromptLookupStats {
        self.stats
    }

    pub(crate) fn reset(&mut self) {
        self.history.clear();
        self.table.fill([EMPTY; BUCKET_WAYS]);
        self.streak_level = 0;
        self.cooldown = 0;
        self.stats = PromptLookupStats::default();
    }

    /// Restores the lookup index to match `prefix`: O(1) truncate when `self.history` already
    /// starts with `prefix` (stale bucket positions `>= prefix.len()` are naturally ignored by
    /// `p + min_avail >= n`), or full reset + rebuild otherwise.
    pub(crate) fn restore_prefix(&mut self, prefix: &[u32]) {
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
    pub(crate) fn observe_slice(&mut self, tokens: &[u32]) {
        if !self.enabled {
            return;
        }
        self.history.reserve(tokens.len());
        for &tok in tokens {
            self.observe_one(tok);
        }
    }

    /// Appends a single committed token to history and indexes the trigram ending at it.
    pub(crate) fn observe_one(&mut self, tok: u32) {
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
    fn min_ctx_with_hint(&self) -> usize {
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

    /// Computes how many suffix tokens ending at `root_token` match `history[..=cand_pos]`.
    /// Caller guarantees `history.len() >= 2`, `cand_pos >= 2`, and `cand_pos < history.len()`.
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

    /// O(1) pre-check before touching any GPU sync: returns `true` iff there is at least one
    /// eligible suffix candidate for `root_token` at `expected_pos`.
    pub(crate) fn has_candidate(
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

    /// Searches the 4-way trigram bucket for the strongest continuation of `root_token`,
    /// optionally disambiguated and verified by MTP's free Phase-C `T1` prediction (`t1_hint`).
    ///
    /// Returns `Some((draft_tokens, len))` with `1 <= len <= cap`, where `cap` ramps 3-tier
    /// `7 -> 15 -> 31` (`MAX_QWEN4_LOOKUP_DRAFT`) as sustained copy streaks succeed.
    pub(crate) fn propose(
        &self,
        expected_pos: usize,
        root_token: u32,
        t1_hint: Option<u32>,
        k_max: usize,
    ) -> Option<([u32; MAX_QWEN4_LOOKUP_DRAFT], usize)> {
        let tier_cap = match self.streak_level {
            0 => MAX_QWEN4_DRAFT,
            1 => MID_STREAK_LOOKUP_DRAFT,
            _ => MAX_QWEN4_LOOKUP_DRAFT,
        };
        let cap = k_max.min(tier_cap);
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
        // `{<=7, 15, 31}` without one-off capture stalls near end-of-history.
        let avail = if raw_avail > MID_STREAK_LOOKUP_DRAFT && raw_avail < MAX_QWEN4_LOOKUP_DRAFT {
            MID_STREAK_LOOKUP_DRAFT
        } else {
            raw_avail
        };
        let mut out = [0u32; MAX_QWEN4_LOOKUP_DRAFT];
        out[..avail].copy_from_slice(&self.history[p + 1..p + 1 + avail]);
        Some((out, avail))
    }

    /// Records the outcome of a prompt-lookup speculative round.
    pub(crate) fn record_lookup_round(&mut self, drafted: usize, accepted: usize) {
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

    /// Notes a non-lookup (MTP) round so cooldown decays and copy streak resets cleanly.
    pub(crate) fn record_mtp_round(&mut self) {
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

        // T1=999 disagrees with both -> falls back to MTP!
        assert!(pl.propose(pos, 40, Some(999), 7).is_none());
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
