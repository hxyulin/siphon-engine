//! Zero-latency generic hybrid multi-order n-gram prompt/history lookup drafter.
//!
//! Maintains three compact L2-resident set-associative n-gram ring indexes (`4-gram`, `3-gram`,
//! and `2-gram`, ~`832 KiB` total when enabled and `0 B` when disabled) updated incrementally in
//! `O(1)` per appended token over the sequence history (prompt + committed generation). Lookup
//! stays well under `30 µs` (typically `< 1 µs`) even at `100K–1M` context lengths.
//!
//! Supports three complementary drafting paths:
//!
//! - **Hybrid-gated** by a neural drafter's free `T1` hint (Qwen 4 MTP, DeepSeek-V4.1 `DSpark` /
//!   `DFly-2`, or `DFlash-2`): when copying, editing, refactoring, or quoting spans from the prompt
//!   or prior output, `T1` agrees with `history[p + 1]`, allowing `5/6/7 -> 15 -> 31` tokens to
//!   be drafted with **0 extra GPU draft steps**.
//! - **Standalone (hint = `None`)** via [`PromptLookup::propose`] / [`PromptLookup::propose_with_hint`]:
//!   requires a 7-gram suffix match (`NO_HINT_MIN_CTX = 7`) so any decoder (`GenericDecoderEngine`
//!   or MoE) gets zero-GPU-cost copy/edit streak drafting with 100% lossless target verification.
//! - **Variable-`K` longest-match-first drafting** via [`PromptLookup::draft_with_meta`] /
//!   [`PromptLookup::draft_with_hint_and_meta`]: probes `4-gram -> 3-gram -> 2-gram` (configurable
//!   via `min_ngram..=max_ngram`), prefers the longest match and breaks ties by most-recent
//!   occurrence, fills up to `max_draft` (defaulting to `7` so `1 bonus + 7 draft = 8` fills a
//!   `T_TILE=8` verification tile), and returns [`PromptLookupDraft`] metadata so hybrid drafters
//!   can stitch neural continuation tokens after short lookup hits (`tokens.len() < max_draft`).

use crate::sam_lookup::{SuffixAutomatonDrafter, sam_lookup_enabled};

/// Default tier-0 lookup draft cap (`7`, matching Qwen 4 `MAX_QWEN4_DRAFT` and `T_TILE=8`).
pub const DEFAULT_INITIAL_LOOKUP_DRAFT: usize = 7;
/// Default draft cap for `T_TILE=8` verification tiles (`1 bonus + 7 draft = 8`).
pub const DEFAULT_TILE8_MAX_DRAFT: usize = DEFAULT_INITIAL_LOOKUP_DRAFT;
/// Minimum exact suffix match length (`>= 6` tokens) required to trigger a high-confidence burst
/// draft beyond [`DEFAULT_TILE8_MAX_DRAFT`].
pub const PROMPT_LOOKUP_BURST_MIN_NGRAM: usize = 6;
/// Default dynamic burst draft cap (`16`, so `1 bonus + 16 draft = 17` verified in ONE forward pass).
pub const PROMPT_LOOKUP_BURST_MAX_DRAFT: usize = 16;
/// Upper configurable cap (`24`) for [`PromptLookup::draft_burst_with_meta`].
pub const PROMPT_LOOKUP_BURST_CAP_LIMIT: usize = 24;
/// Intermediate copy-streak draft cap (tier 1) before escalating to [`MAX_LOOKUP_DRAFT`].
pub const MID_STREAK_LOOKUP_DRAFT: usize = 15;
/// Maximum draft tokens proposed by prompt lookup during a sustained copy streak (`31`).
///
/// Lookup cap ramps 3-tier (`initial_cap -> 15 -> 31`) as consecutive copy rounds succeed.
pub const MAX_LOOKUP_DRAFT: usize = 31;

/// Default minimum n-gram order probed by longest-match-first drafting (`2`-gram).
pub const DEFAULT_MIN_NGRAM: usize = 2;
/// Default maximum indexed n-gram order & exact-span threshold (`4`-gram).
pub const DEFAULT_MAX_NGRAM: usize = 4;

/// Power-of-two 4-gram bucket count (`16_384 * 8 * 4 B = 512 KiB`, `131_072` ring slots).
const TABLE4_BUCKETS: usize = 16_384;
/// Number of most-recent positions kept per 4-gram hash bucket.
const TABLE4_WAYS: usize = 8;

/// Power-of-two 3-gram bucket count (`8_192 * 8 * 4 B = 256 KiB`, `65_536` ring slots).
const TABLE3_BUCKETS: usize = 8_192;
/// Number of most-recent positions kept per 3-gram hash bucket.
const TABLE3_WAYS: usize = 8;

/// Power-of-two 2-gram bucket count (`4_096 * 4 * 4 B = 64 KiB`, `16_384` ring slots).
const TABLE2_BUCKETS: usize = 4_096;
/// Number of most-recent positions kept per 2-gram hash bucket.
const TABLE2_WAYS: usize = 4;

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
fn hash_bigram(a: u32, b: u32) -> usize {
    let mut h = u64::from(a).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= u64::from(b).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 27;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to TABLE2_BUCKETS - 1 (< 2^12)"
    )]
    let idx = (h as usize) & (TABLE2_BUCKETS - 1);
    idx
}

#[inline]
fn hash_trigram(a: u32, b: u32, c: u32) -> usize {
    let mut h = u64::from(a).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= u64::from(b).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= u64::from(c).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to TABLE3_BUCKETS - 1 (< 2^13)"
    )]
    let idx = (h as usize) & (TABLE3_BUCKETS - 1);
    idx
}

#[inline]
fn hash_fourgram(t0: u32, t1: u32, t2: u32, t3: u32) -> usize {
    let mut hash = u64::from(t0).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^= u64::from(t1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= u64::from(t2).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= u64::from(t3).wrapping_mul(0xd6e8_feb8_6659_fd93);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to TABLE4_BUCKETS - 1 (< 2^14)"
    )]
    let idx = (hash as usize) & (TABLE4_BUCKETS - 1);
    idx
}

#[inline]
fn push_way<const W: usize>(bucket: &mut [u32; W], pos: u32) {
    bucket.copy_within(0..(W - 1), 1);
    bucket[0] = pos;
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

/// Rich variable-`K` draft output returned by [`PromptLookup::draft_with_meta`],
/// [`PromptLookup::draft_with_hint_and_meta`], and [`PromptLookup::draft_observed_with_meta`].
///
/// Designed for hybrid drafters (`DFly-2+Lookup`, `DSpark+Lookup`, `Qwen4 MTP+Lookup`) and
/// `T_TILE=8` verification tiles (`1 bonus + 7 draft = 8`): callers can inspect `matched_ngram`
/// and `is_exact_span` to gate acceptance confidence, and stitch neural continuation tokens
/// whenever `tokens.len() < max_draft`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptLookupDraft {
    /// Proposed continuation tokens (`0..=max_draft`).
    pub tokens: Vec<u32>,
    /// Length of the longest matched trailing n-gram (`0` on miss; otherwise `>= min_ngram`).
    pub matched_ngram: usize,
    /// `true` when the match is a high-confidence exact span (`matched_ngram >= max_ngram`,
    /// defaulting to `>= 4`-gram), distinguishing verbatim code/tool-call spans from short
    /// 2-gram or 3-gram fallback hits.
    pub is_exact_span: bool,
}

impl PromptLookupDraft {
    /// Returns an empty miss result so a neural drafter can cleanly take over.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            matched_ngram: 0,
            is_exact_span: false,
        }
    }

    /// Returns `true` when no lookup continuation tokens were drafted.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of lookup continuation tokens drafted.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Number of remaining draft slots up to `max_draft` available for neural stitching.
    #[must_use]
    pub const fn remaining_for(&self, max_draft: usize) -> usize {
        max_draft.saturating_sub(self.tokens.len())
    }
}

/// Fast CPU multi-order n-gram suffix matcher usable standalone or paired with any neural drafter
/// (Qwen 4 MTP, DeepSeek-V4.1 `DSpark`/`DFly-2`, `DFlash-2`, or `GenericDecoderEngine`).
#[derive(Clone, Debug)]
pub struct PromptLookup {
    enabled: bool,
    initial_cap: usize,
    min_ngram: usize,
    max_ngram: usize,
    history: Vec<u32>,
    table4: Vec<[u32; TABLE4_WAYS]>,
    table3: Vec<[u32; TABLE3_WAYS]>,
    table2: Vec<[u32; TABLE2_WAYS]>,
    /// Optional `O(1)` online Suffix Automaton (`SAM-Decoding`) for collision-free arbitrary-length
    /// longest-suffix matching (`SIPHON_SAM_LOOKUP=1|0`, default `1`).
    sam: Option<SuffixAutomatonDrafter>,
    /// 3-tier copy-streak ramp: `0` -> `initial_cap`, `1` -> `15`, `2` -> `31`.
    streak_level: u8,
    cooldown: u8,
    stats: PromptLookupStats,
}

impl PromptLookup {
    /// Allocates a new lookup index with the default tier-0 cap (`7 -> 15 -> 31`) and default
    /// n-gram range (`2..=4`).
    ///
    /// Controlled by `SIPHON_PROMPT_LOOKUP` in runtime callers (enabled by default; set
    /// `SIPHON_PROMPT_LOOKUP=0` to disable for A/B benchmarking).
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self::with_initial_cap(enabled, DEFAULT_INITIAL_LOOKUP_DRAFT)
    }

    /// Allocates a new lookup index with a custom tier-0 cap (e.g. `5` for `DSpark`, `6` for
    /// `DFly-2`, or `7` for `T_TILE=8`, ramping `initial_cap -> 15 -> 31` on sustained copy
    /// streaks) and default n-gram range (`2..=4`).
    #[must_use]
    pub fn with_initial_cap(enabled: bool, initial_cap: usize) -> Self {
        Self::with_ngram_range(enabled, initial_cap, DEFAULT_MIN_NGRAM, DEFAULT_MAX_NGRAM)
    }

    /// Allocates a new lookup index with a custom tier-0 draft cap and configurable
    /// `min_ngram..=max_ngram` range for longest-match-first drafting.
    #[must_use]
    pub fn with_ngram_range(
        enabled: bool,
        initial_cap: usize,
        min_ngram: usize,
        max_ngram: usize,
    ) -> Self {
        let min_n = min_ngram.clamp(2, MAX_CTX_SCAN);
        let max_n = max_ngram.clamp(min_n, MAX_CTX_SCAN);
        let (history, table4, table3, table2) = if enabled {
            (
                Vec::with_capacity(4096),
                vec![[EMPTY; TABLE4_WAYS]; TABLE4_BUCKETS],
                vec![[EMPTY; TABLE3_WAYS]; TABLE3_BUCKETS],
                vec![[EMPTY; TABLE2_WAYS]; TABLE2_BUCKETS],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        let sam = (enabled && sam_lookup_enabled()).then(SuffixAutomatonDrafter::default);
        Self {
            enabled,
            initial_cap: initial_cap.clamp(2, MAX_LOOKUP_DRAFT),
            min_ngram: min_n,
            max_ngram: max_n,
            history,
            table4,
            table3,
            table2,
            sam,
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

    /// Configured minimum n-gram order for longest-match-first drafting.
    #[must_use]
    pub const fn min_ngram(&self) -> usize {
        self.min_ngram
    }

    /// Configured maximum n-gram order / exact-span threshold for longest-match-first drafting.
    #[must_use]
    pub const fn max_ngram(&self) -> usize {
        self.max_ngram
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
        if !self.table4.is_empty() {
            self.table4.fill([EMPTY; TABLE4_WAYS]);
        }
        if !self.table3.is_empty() {
            self.table3.fill([EMPTY; TABLE3_WAYS]);
        }
        if !self.table2.is_empty() {
            self.table2.fill([EMPTY; TABLE2_WAYS]);
        }
        if let Some(ref mut sam) = self.sam {
            sam.reset();
        }
        self.streak_level = 0;
        self.cooldown = 0;
        self.stats = PromptLookupStats::default();
    }

    /// Restores the lookup index to match `prefix`: `O(1)` truncate when `self.history` already
    /// starts with `prefix` (stale bucket positions `>= prefix.len()` are naturally ignored by
    /// bounds checks), or full reset + rebuild otherwise.
    pub fn restore_prefix(&mut self, prefix: &[u32]) {
        if !self.enabled {
            return;
        }
        if self.history.len() >= prefix.len() && self.history[..prefix.len()] == *prefix {
            self.history.truncate(prefix.len());
            if let Some(ref mut sam) = self.sam {
                sam.rebuild_from(&self.history);
            }
            self.streak_level = 0;
            self.cooldown = 0;
            self.stats = PromptLookupStats::default();
            return;
        }
        self.reset();
        self.observe_slice(prefix);
    }

    /// Appends committed tokens `[start..start+tokens.len()]` to history and incrementally indexes
    /// their 2-grams, 3-grams, and 4-grams in `O(tokens.len())`.
    pub fn observe_slice(&mut self, tokens: &[u32]) {
        if !self.enabled {
            return;
        }
        self.history.reserve(tokens.len());
        for &tok in tokens {
            self.observe_one(tok);
        }
    }

    /// Appends a single committed token to history and indexes the 2-gram, 3-gram, and 4-gram
    /// ending at it in `O(1)`.
    pub fn observe_one(&mut self, tok: u32) {
        if !self.enabled {
            return;
        }
        let pos = self.history.len();
        self.history.push(tok);
        if let Some(ref mut sam) = self.sam {
            sam.push_token(tok);
        }
        let Ok(pos_u32) = u32::try_from(pos) else {
            return;
        };
        if pos >= 1 {
            let b = self.history[pos - 1];
            push_way(&mut self.table2[hash_bigram(b, tok)], pos_u32);
            if pos >= 2 {
                let a = self.history[pos - 2];
                push_way(&mut self.table3[hash_trigram(a, b, tok)], pos_u32);
                if pos >= 3 {
                    let prev = self.history[pos - 3];
                    push_way(&mut self.table4[hash_fourgram(prev, a, b, tok)], pos_u32);
                }
            }
        }
    }

    /// `O(1)` anchor check verifying whether `self.history[..len]` matches `history[..len]`
    /// without scanning a `100K+` prefix linearly on every incremental decode step.
    #[inline]
    fn prefix_matches_fast(&self, history: &[u32], len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if len <= 64 {
            return self.history[..len] == history[..len];
        }
        self.history[..8] == history[..8]
            && self.history[len - 16..len] == history[len - 16..len]
            && self.history[len / 4] == history[len / 4]
            && self.history[len / 2] == history[len / 2]
            && self.history[(len * 3) / 4] == history[(len * 3) / 4]
            && self.history[(len * 7) / 8] == history[(len * 7) / 8]
    }

    /// Incrementally synchronizes the internal index to `history` in `O(delta)` when tokens are
    /// appended, `O(1)` when truncated to a prefix, or full rebuild if switched to an unrelated
    /// sequence.
    fn sync_history(&mut self, history: &[u32]) {
        if !self.enabled {
            return;
        }
        let old_len = self.history.len();
        if old_len == 0 {
            self.observe_slice(history);
            return;
        }
        if history.len() >= old_len {
            if self.prefix_matches_fast(history, old_len) {
                if history.len() > old_len {
                    self.observe_slice(&history[old_len..]);
                }
                return;
            }
        } else if self.prefix_matches_fast(history, history.len()) {
            self.history.truncate(history.len());
            if let Some(ref mut sam) = self.sam {
                sam.rebuild_from(&self.history);
            }
            return;
        }
        self.reset();
        self.observe_slice(history);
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
    /// match `history[..=cand_pos]`, bounded by `max_scan`.
    #[inline]
    fn suffix_match_len_observed_bounded(&self, cand_pos: usize, max_scan: usize) -> usize {
        let tip = self.history.len() - 1;
        if self.history[cand_pos] != self.history[tip] {
            return 0;
        }
        let max_back = (cand_pos + 1).min(tip + 1).min(max_scan);
        let mut matched = 1usize;
        while matched < max_back && self.history[cand_pos - matched] == self.history[tip - matched]
        {
            matched += 1;
        }
        matched
    }

    /// Scans a candidate bucket for the best unobserved-`root_token` match, updating `best` with
    /// the longest suffix match and breaking ties by most recent position.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path inline bucket scanner avoids struct packing overhead"
    )]
    fn scan_unobserved_bucket(
        &self,
        bucket: &[u32],
        min_pos: usize,
        min_avail: usize,
        min_ctx: usize,
        root_token: u32,
        t1_hint: Option<u32>,
        best: &mut Option<(usize, usize)>,
    ) {
        let n = self.history.len();
        for &raw in bucket {
            if raw == EMPTY {
                break;
            }
            let p = raw as usize;
            if p < min_pos || p + min_avail >= n {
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
            let better = match *best {
                None => true,
                Some((best_ctx, best_p)) => {
                    ctx_len > best_ctx || (ctx_len == best_ctx && p > best_p)
                }
            };
            if better {
                *best = Some((ctx_len, p));
            }
        }
    }

    /// Scans a candidate bucket for the best observed-tip match, updating `best` with the longest
    /// suffix match (bounded by `max_scan`) and breaking ties by most recent position.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path inline bucket scanner avoids struct packing overhead"
    )]
    fn scan_observed_bucket(
        &self,
        bucket: &[u32],
        min_pos: usize,
        min_avail: usize,
        min_ctx: usize,
        max_scan: usize,
        hint_tok: Option<u32>,
        best: &mut Option<(usize, usize)>,
    ) {
        let tip = self.history.len() - 1;
        for &raw in bucket {
            if raw == EMPTY {
                break;
            }
            let p = raw as usize;
            // Skip stale positions from truncated prefixes, the tip itself, or matches too close
            // to the tip to supply `min_avail` continuation tokens.
            if p < min_pos || p >= tip || tip - p < min_avail {
                continue;
            }
            if let Some(t1) = hint_tok
                && self.history[p + 1] != t1
            {
                continue;
            }
            let ctx_len = self.suffix_match_len_observed_bounded(p, max_scan);
            if ctx_len < min_ctx {
                continue;
            }
            let better = match *best {
                None => true,
                Some((best_ctx, best_p)) => {
                    ctx_len > best_ctx || (ctx_len == best_ctx && p > best_p)
                }
            };
            if better {
                *best = Some((ctx_len, p));
            }
        }
    }

    /// `O(1)` pre-check before touching any GPU sync: returns `true` iff there is at least one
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
        let mut best = None;
        let b = self.history[n - 1];
        let a = self.history[n - 2];
        let prev = self.history[n - 3];
        self.scan_unobserved_bucket(
            &self.table4[hash_fourgram(prev, a, b, root_token)],
            3,
            min_avail,
            min_ctx,
            root_token,
            None,
            &mut best,
        );
        if best.is_some() {
            return true;
        }
        self.scan_unobserved_bucket(
            &self.table3[hash_trigram(a, b, root_token)],
            2,
            min_avail,
            min_ctx,
            root_token,
            None,
            &mut best,
        );
        best.is_some()
    }

    /// Searches the multi-order n-gram hash index (`4-gram -> 3-gram`) for the strongest
    /// continuation of `root_token` (which has not yet been appended to `self.history`),
    /// optionally disambiguated and verified by a drafter's `T1` prediction (`t1_hint`).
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
        let prev = self.history[n - 3];
        let a = self.history[n - 2];
        let b = self.history[n - 1];

        let mut best: Option<(usize, usize)> = None;
        self.scan_unobserved_bucket(
            &self.table4[hash_fourgram(prev, a, b, root_token)],
            3,
            min_avail,
            min_ctx,
            root_token,
            t1_hint,
            &mut best,
        );
        self.scan_unobserved_bucket(
            &self.table3[hash_trigram(a, b, root_token)],
            2,
            min_avail,
            min_ctx,
            root_token,
            t1_hint,
            &mut best,
        );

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

    /// Searches the multi-order n-gram hash index (`4-gram -> 3-gram`) for the strongest
    /// continuation following the most recently observed token (`history.last()`), optionally
    /// gated by a neural `T1` hint (`hint_tok`).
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
        let t0 = self.history[tip - 3];
        let t1 = self.history[tip - 2];
        let t2 = self.history[tip - 1];
        let t3 = self.history[tip];

        let mut best: Option<(usize, usize)> = None;
        self.scan_observed_bucket(
            &self.table4[hash_fourgram(t0, t1, t2, t3)],
            3,
            min_avail,
            min_ctx,
            MAX_CTX_SCAN,
            hint_tok,
            &mut best,
        );
        self.scan_observed_bucket(
            &self.table3[hash_trigram(t1, t2, t3)],
            2,
            min_avail,
            min_ctx,
            MAX_CTX_SCAN,
            hint_tok,
            &mut best,
        );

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

    /// Incrementally updates the multi-order n-gram index to match `history` and drafts up to
    /// `max_draft` continuation tokens using longest-match-first (`4-gram -> 3-gram -> 2-gram`,
    /// preferring the most recent match on equal suffix length).
    ///
    /// Pass `max_draft = 7` ([`DEFAULT_TILE8_MAX_DRAFT`]) to fill a full `T_TILE=8` verification
    /// tile (`1 bonus + 7 draft = 8`). Returns [`PromptLookupDraft`] so hybrid drafters
    /// (`DFly-2+Lookup`, `DSpark+Lookup`) can stitch neural continuation tokens when
    /// `tokens.len() < max_draft`.
    #[must_use]
    pub fn draft_with_meta(&mut self, history: &[u32], max_draft: usize) -> PromptLookupDraft {
        self.draft_with_hint_and_meta(history, None, max_draft)
    }

    /// Convenience wrapper for [`Self::draft_with_meta`] targeting a `T_TILE=8` verification tile
    /// (`max_draft = 7`, so `1 bonus + 7 draft = 8`).
    #[must_use]
    pub fn draft_tile8_with_meta(&mut self, history: &[u32]) -> PromptLookupDraft {
        self.draft_with_meta(history, DEFAULT_TILE8_MAX_DRAFT)
    }

    /// Incrementally updates the index to match `history` and drafts up to `max_draft`
    /// continuation tokens, optionally gated by a neural `T1` hint (`hint_tok`).
    #[must_use]
    pub fn draft_with_hint_and_meta(
        &mut self,
        history: &[u32],
        hint_tok: Option<u32>,
        max_draft: usize,
    ) -> PromptLookupDraft {
        if !self.enabled {
            return PromptLookupDraft::empty();
        }
        self.sync_history(history);
        self.draft_observed_with_meta(hint_tok, max_draft)
    }

    /// Zero-sync immutable (`&self`) longest-match-first draft over already-observed history
    /// (`4-gram -> 3-gram -> 2-gram`, preferring the most recent match on equal length).
    #[must_use]
    pub fn draft_observed_with_meta(
        &self,
        hint_tok: Option<u32>,
        max_draft: usize,
    ) -> PromptLookupDraft {
        let n = self.history.len();
        if !self.enabled || self.cooldown > 0 || max_draft == 0 || n <= self.min_ngram {
            return PromptLookupDraft::empty();
        }
        let tip = n - 1;
        let max_scan = if self.max_ngram < DEFAULT_MAX_NGRAM {
            self.max_ngram
        } else {
            MAX_CTX_SCAN.max(self.max_ngram)
        };
        // 0. Query online Suffix Automaton (`SAM-Decoding`) for collision-free longest suffix
        //    match (capped at `max_scan` so recency wins once two matches both agree on a full
        //    `max_scan`-token suffix, e.g. repeated multi-turn headers).
        let mut best: Option<(usize, usize)> = self.sam.as_ref().and_then(|sam| {
            sam.longest_match_capped(&self.history, self.min_ngram, max_scan, hint_tok)
        });

        // 1. Probe 4-gram table (may find an even more recent match tied at `max_scan`, or cover
        //    histories beyond SAM's 64K token cap).
        if self.max_ngram >= 4 && tip >= 3 {
            let bucket = &self.table4[hash_fourgram(
                self.history[tip - 3],
                self.history[tip - 2],
                self.history[tip - 1],
                self.history[tip],
            )];
            self.scan_observed_bucket(
                bucket,
                3,
                1,
                self.min_ngram.max(4),
                max_scan,
                hint_tok,
                &mut best,
            );
        }

        // 2. Fallback to 3-gram table if no >= 4-gram match was found.
        if best.is_none() && self.min_ngram <= 3 && self.max_ngram >= 3 && tip >= 2 {
            let bucket = &self.table3[hash_trigram(
                self.history[tip - 2],
                self.history[tip - 1],
                self.history[tip],
            )];
            self.scan_observed_bucket(
                bucket,
                2,
                1,
                self.min_ngram.max(3),
                max_scan,
                hint_tok,
                &mut best,
            );
        }

        // 3. Fallback to 2-gram table if no >= 3-gram match was found.
        if best.is_none() && self.min_ngram <= 2 && tip >= 1 {
            let bucket = &self.table2[hash_bigram(self.history[tip - 1], self.history[tip])];
            self.scan_observed_bucket(bucket, 1, 1, 2, max_scan, hint_tok, &mut best);
        }

        let Some((matched_ngram, p)) = best else {
            return PromptLookupDraft::empty();
        };
        let avail = (tip - p).min(max_draft);
        let tokens = self.history[p + 1..p + 1 + avail].to_vec();
        PromptLookupDraft {
            tokens,
            matched_ngram,
            is_exact_span: matched_ngram >= self.max_ngram,
        }
    }

    /// Zero-sync immutable (`&self`) dynamic-burst draft over already-observed history:
    ///
    /// - When a long exact suffix match is found (`matched_ngram >= PROMPT_LOOKUP_BURST_MIN_NGRAM`,
    ///   i.e., `>= 6` trailing tokens), bursts up to
    ///   `burst_max_draft.clamp(base_max_draft, PROMPT_LOOKUP_BURST_CAP_LIMIT)` continuation tokens
    ///   (default `16`, verifying `M = 17` tokens in ONE forward pass!).
    /// - Otherwise caps continuation length at `base_max_draft` (default `7` for `T_TILE=8`).
    #[must_use]
    pub fn draft_burst_with_meta(
        &self,
        hint_tok: Option<u32>,
        base_max_draft: usize,
        burst_max_draft: usize,
    ) -> PromptLookupDraft {
        let eff_base = base_max_draft.min(PROMPT_LOOKUP_BURST_CAP_LIMIT);
        if eff_base == 0 {
            return PromptLookupDraft::empty();
        }
        let eff_burst = burst_max_draft.clamp(eff_base, PROMPT_LOOKUP_BURST_CAP_LIMIT);
        let mut draft = self.draft_observed_with_meta(hint_tok, eff_burst);
        if draft.matched_ngram < PROMPT_LOOKUP_BURST_MIN_NGRAM {
            draft.tokens.truncate(eff_base);
        }
        draft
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

    /// Notes a non-lookup (MTP / `DSpark` / `DFly-2` / dense) round so cooldown decays and copy
    /// streak resets cleanly.
    pub fn record_mtp_round(&mut self) {
        self.streak_level = 0;
        self.cooldown = self.cooldown.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Instant;

    use super::*;

    /// Deterministic BPE-like tokenizer for realistic coding-agent, JSON, and diagnostic traces.
    struct TestVocab {
        next_id: u32,
        map: HashMap<String, u32>,
    }

    impl TestVocab {
        fn new() -> Self {
            Self {
                next_id: 100,
                map: HashMap::new(),
            }
        }

        fn intern(&mut self, piece: &str) -> u32 {
            if let Some(&id) = self.map.get(piece) {
                return id;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.map.insert(piece.to_owned(), id);
            id
        }

        fn encode(&mut self, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            let mut cur = String::new();
            for ch in text.chars() {
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    cur.push(ch);
                } else {
                    if !cur.is_empty() {
                        out.push(self.intern(&cur));
                        cur.clear();
                    }
                    let mut buf = [0u8; 4];
                    out.push(self.intern(ch.encode_utf8(&mut buf)));
                }
            }
            if !cur.is_empty() {
                out.push(self.intern(&cur));
            }
            out
        }
    }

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
        assert_eq!(
            pl.draft_with_meta(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3], 7),
            PromptLookupDraft::empty()
        );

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

    #[test]
    fn code_editing_refactoring_fills_tile8_k7_exact_span() {
        let mut vocab = TestVocab::new();
        let file_chunk = vocab.encode(
            "pub fn rms_norm_residual(x: &mut [f32], res: &[f32], weight: &[f32], eps: f32) {\n\
                 let mut sum_sq = 0.0f32;\n\
                 for i in 0..x.len() {\n\
                     let v = x[i] + res[i];\n\
                     x[i] = v;\n\
                     sum_sq += v * v;\n\
                 }\n\
                 let inv_rms = 1.0f32 / (sum_sq / x.len() as f32 + eps).sqrt();\n\
                 for i in 0..x.len() {\n\
                     x[i] *= inv_rms * weight[i];\n\
                 }\n\
             }\n",
        );
        let refactor_start =
            vocab.encode("// Refactored with fused residual add:\npub fn rms_norm_residual(");
        let expected_tail = vocab.encode(
            "x: &mut [f32], res: &[f32], weight: &[f32], eps: f32) {\n\
                 let mut sum_sq = 0.0f32;\n\
                 for i in 0..x.len() {\n\
                     let v = x[i] + res[i];\n\
                     x[i] = v;\n\
                     sum_sq += v * v;\n\
                 }\n",
        );

        let mut history = Vec::new();
        history.extend_from_slice(&file_chunk);
        history.extend_from_slice(&refactor_start);

        let mut pl = PromptLookup::new(true);
        let mut cursor = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;

        while cursor < expected_tail.len() {
            let draft = pl.draft_tile8_with_meta(&history);
            assert!(draft.is_exact_span, "expected exact >=4-gram span hit");
            assert!(draft.matched_ngram >= 4);
            assert_eq!(
                draft.len(),
                DEFAULT_TILE8_MAX_DRAFT,
                "should fill all 7 draft slots for T_TILE=8 verification"
            );
            assert_eq!(draft.remaining_for(DEFAULT_TILE8_MAX_DRAFT), 0);

            let take = draft.len().min(expected_tail.len() - cursor);
            assert_eq!(&draft.tokens[..take], &expected_tail[cursor..cursor + take]);
            total_drafted += take;
            total_accepted += take;
            history.extend_from_slice(&expected_tail[cursor..cursor + take]);
            cursor += take;
        }
        assert!(total_drafted >= 40);
        assert_eq!(total_accepted, total_drafted);

        // Short distance to tip (`tip - p == 4 < max_draft = 7`) leaves 3 slots for neural
        // stitching while still marking `is_exact_span = true`.
        let mut pl_short = PromptLookup::new(true);
        let stitch_hist = [10u32, 20, 30, 40, 10, 20, 30, 40];
        let stitch_draft = pl_short.draft_with_meta(&stitch_hist, DEFAULT_TILE8_MAX_DRAFT);
        assert!(stitch_draft.is_exact_span);
        assert_eq!(stitch_draft.matched_ngram, 4);
        assert_eq!(stitch_draft.tokens, vec![10, 20, 30, 40]);
        assert_eq!(stitch_draft.remaining_for(DEFAULT_TILE8_MAX_DRAFT), 3);
    }

    #[test]
    fn structured_json_tool_call_repetition_longest_match_first() {
        let mut vocab = TestVocab::new();
        let mut history = vocab.encode(
            r#"{"name":"read_file","arguments":{"path":"crates/siphon-runtime/src/prompt_lookup.rs","start_line":1,"end_line":120}}
{"name":"edit_file","arguments":{"path":"crates/siphon-runtime/src/prompt_lookup.rs","old_text":"foo","new_text":"bar"}}
"#,
        );
        let mut pl = PromptLookup::new(true);

        // 1. Long 4+-gram match on repeated repository path prefix.
        let path_prefix = vocab.encode(r#"{"name":"read_file","arguments":{"path":"crates/siphon"#);
        history.extend_from_slice(&path_prefix);
        let expected_path_rest = vocab.encode("-runtime/src/prompt_lookup.rs");
        let draft = pl.draft_with_meta(&history, DEFAULT_TILE8_MAX_DRAFT);
        assert!(draft.is_exact_span);
        assert!(draft.matched_ngram >= 4);
        assert_eq!(draft.len(), DEFAULT_TILE8_MAX_DRAFT);
        assert_eq!(draft.tokens, expected_path_rest[..DEFAULT_TILE8_MAX_DRAFT]);

        // 2. Short 2-gram fallback on a novel tool name followed by repeated `"arguments":`.
        // Ensure only the trailing 2-gram matches (`"arguments"` + `:`).
        let mut pl2 = PromptLookup::new(true);
        let schema_hist = [
            1000u32, 1001, 1002, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, // schema A
            3000, 3001, 1001, 1002, // novel prefix + repeated 2-gram [1001, 1002]
        ];
        let draft2 = pl2.draft_with_meta(&schema_hist, DEFAULT_TILE8_MAX_DRAFT);
        assert!(
            !draft2.is_exact_span,
            "2-gram fallback is not an exact span"
        );
        assert_eq!(draft2.matched_ngram, 2);
        assert_eq!(
            draft2.tokens,
            vec![2000, 2001, 2002, 2003, 2004, 2005, 2006]
        );

        // 3. 3-gram fallback when preceding token diverges from 4-gram.
        let schema_hist_3 = [
            1000u32, 1001, 1002, 1003, 2000, 2001, 2002, 2003, 2004, 2005, 2006, // schema A
            3000, 1001, 1002, 1003, // novel token + repeated 3-gram [1001, 1002, 1003]
        ];
        let draft3 = pl2.draft_with_meta(&schema_hist_3, DEFAULT_TILE8_MAX_DRAFT);
        assert!(
            !draft3.is_exact_span,
            "3-gram fallback is not an exact span"
        );
        assert_eq!(draft3.matched_ngram, 3);
        assert_eq!(
            draft3.tokens,
            vec![2000, 2001, 2002, 2003, 2004, 2005, 2006]
        );

        // 4. `T1` hint disambiguates `read_file` vs `edit_file` tool-call schemas cleanly.
        let mut pl3 = PromptLookup::new(true);
        let read_call = vocab.encode(r#"{"name":"read_file","arguments":{"path":"a.rs"}}"#);
        let edit_call = vocab.encode(r#"{"name":"edit_file","arguments":{"path":"b.rs"}}"#);
        let open_prefix = vocab.encode(r#"{"name":""#);
        let mut disambig_hist = Vec::new();
        disambig_hist.extend_from_slice(&read_call);
        disambig_hist.extend_from_slice(&edit_call);
        disambig_hist.extend_from_slice(&open_prefix);

        let read_tok = vocab.intern("read_file");
        let edit_tok = vocab.intern("edit_file");
        let d_read = pl3.draft_with_hint_and_meta(&disambig_hist, Some(read_tok), 5);
        assert_eq!(d_read.tokens[0], read_tok);
        let d_edit = pl3.draft_with_hint_and_meta(&disambig_hist, Some(edit_tok), 5);
        assert_eq!(d_edit.tokens[0], edit_tok);
    }

    #[test]
    fn multi_turn_readback_prefers_recent_compiler_error_over_stale() {
        let mut vocab = TestVocab::new();
        let turn1 = vocab.encode(
            "Turn 1 cargo check:\n\
             error[E0308]: mismatched types\n\
              --> crates/siphon-runtime/src/old_engine.rs:14:9\n\
             expected u32, found usize\n",
        );
        let turn2 = vocab.encode(
            "Turn 2 edit complete. Re-running cargo check:\n\
             error[E0308]: mismatched types\n\
              --> crates/siphon-runtime/src/new_engine.rs:88:5\n\
             expected f32, found bf16\n",
        );
        let quote_prefix = vocab.encode(
            "The latest compiler failure is:\n\
             error[E0308]: mismatched types\n\
              --> crates/siphon-runtime/src/",
        );
        let expected_recent = vocab.encode("new_engine.rs:88:5");

        let mut history = Vec::new();
        history.extend_from_slice(&turn1);
        history.extend_from_slice(&turn2);
        history.extend_from_slice(&quote_prefix);

        let mut pl = PromptLookup::new(true);
        let draft = pl.draft_with_meta(&history, DEFAULT_TILE8_MAX_DRAFT);
        assert!(draft.is_exact_span);
        assert!(draft.matched_ngram >= 8);
        assert_eq!(draft.len(), DEFAULT_TILE8_MAX_DRAFT);
        assert_eq!(
            draft.tokens,
            expected_recent[..DEFAULT_TILE8_MAX_DRAFT],
            "must prefer Turn 2's recent error over Turn 1's stale error"
        );

        // Add Turn 3 with an even newer error and confirm recency updates immediately.
        let turn3 = vocab.encode(
            "\nTurn 3 cargo check:\n\
             error[E0308]: mismatched types\n\
              --> crates/siphon-runtime/src/latest_kernel.rs:201:13\n",
        );
        let expected_turn3 = vocab.encode("latest_kernel.rs:201:13");
        history.extend_from_slice(&turn3);
        history.extend_from_slice(&quote_prefix);

        let draft3 = pl.draft_with_meta(&history, DEFAULT_TILE8_MAX_DRAFT);
        assert!(draft3.is_exact_span);
        assert_eq!(draft3.tokens, expected_turn3[..DEFAULT_TILE8_MAX_DRAFT]);
    }

    #[test]
    fn pure_novel_prose_returns_clean_empty_fallback() {
        let mut pl = PromptLookup::new(true);
        // Strictly unique token stream simulating novel prose with no repeating n-grams.
        let novel: Vec<u32> = (10_000..10_512).collect();
        let draft = pl.draft_with_meta(&novel, DEFAULT_TILE8_MAX_DRAFT);
        assert!(draft.is_empty());
        assert_eq!(draft.matched_ngram, 0);
        assert!(!draft.is_exact_span);
        assert_eq!(
            draft.remaining_for(DEFAULT_TILE8_MAX_DRAFT),
            DEFAULT_TILE8_MAX_DRAFT
        );

        let mut out = vec![42];
        assert!(!pl.propose_with_hint(None, DEFAULT_TILE8_MAX_DRAFT, &mut out));
        assert_eq!(out, [] as [u32; 0]);
        assert!(pl.propose(novel.len(), 99_999, Some(100_000), 7).is_none());
    }

    #[test]
    fn ngram_range_config_and_sync_rollback_or_prompt_switch() {
        let mut pl = PromptLookup::with_ngram_range(true, 7, 3, 4);
        assert_eq!(pl.min_ngram(), 3);
        assert_eq!(pl.max_ngram(), 4);

        // 2-gram only -> skipped when min_ngram == 3.
        let h2 = [1u32, 2, 3, 4, 5, 6, 99, 2, 3];
        assert!(pl.draft_with_meta(&h2, 7).is_empty());

        // 3-gram -> hits when min_ngram == 3 (`is_exact_span == false` since `< max_ngram=4`).
        let h3 = [1u32, 2, 3, 4, 5, 6, 7, 8, 99, 2, 3, 4];
        let d3 = pl.draft_with_meta(&h3, 4);
        assert_eq!(d3.matched_ngram, 3);
        assert!(!d3.is_exact_span);
        assert_eq!(d3.tokens, vec![5, 6, 7, 8]);

        // Prefix rollback via shorter slice truncates in-place without losing matches.
        let h_long = [10u32, 11, 12, 13, 20, 21, 22, 23, 10, 11, 12, 13, 99, 98];
        let _ = pl.draft_with_meta(&h_long, 4);
        let d_rolled_back = pl.draft_with_meta(&h_long[..12], 4);
        assert!(d_rolled_back.is_exact_span);
        assert_eq!(d_rolled_back.tokens, vec![20, 21, 22, 23]);
    }

    #[test]
    fn incremental_100k_history_lookup_latency_is_o1() {
        const CONTEXT_LEN: usize = 100_000;
        const STEPS: usize = 1_000;

        // Build a 100K-token coding context containing:
        // 1. A target repeated code block early in context (`[50_000..50_032]`),
        // 2. 500 floods of the SAME trailing 3-gram `[50_001, 50_002, 50_003]` with different
        //    leading tokens (which would evict a trigram-only 4-way table!), and
        // 3. Unique non-repeating filler tokens up to 100,000 tokens.
        let mut history = Vec::with_capacity(CONTEXT_LEN + STEPS + 64);
        let target_block: Vec<u32> = (50_000..50_040).collect();
        history.extend_from_slice(&target_block);

        for flood_idx in 0u32..500 {
            history.push(80_000 + flood_idx); // distinct 4-gram prefix
            history.push(50_001);
            history.push(50_002);
            history.push(50_003);
            history.push(90_000 + flood_idx);
        }
        let mut next_unique = 200_000u32;
        while history.len() < CONTEXT_LEN {
            history.push(next_unique);
            next_unique += 1;
        }

        let mut pl = PromptLookup::new(true);
        // One-time prompt indexing.
        pl.observe_slice(&history);

        // Verify the 4-gram index STILL finds `target_block` despite 500 trigram floods!
        history.extend_from_slice(&target_block[..4]);
        let hit = pl.draft_with_meta(&history, DEFAULT_TILE8_MAX_DRAFT);
        assert!(hit.is_exact_span, "4-gram table must survive trigram flood");
        assert_eq!(hit.matched_ngram, 4);
        assert_eq!(hit.tokens, target_block[4..4 + DEFAULT_TILE8_MAX_DRAFT]);

        // Micro-benchmark 1,000 incremental decode steps at >100K context (mixing hits & misses).
        let t0 = Instant::now();
        let mut hit_count = 0usize;
        for step in 0..STEPS {
            if step % 16 < 10 {
                // Repeat tokens from `target_block` to exercise O(1) hit path.
                let idx = (step % 16) + 4;
                history.push(target_block[idx]);
            } else {
                // Unique tokens to exercise O(1) full-miss path across all 3 n-gram tables.
                history.push(next_unique);
                next_unique += 1;
            }
            let d = pl.draft_with_meta(&history, DEFAULT_TILE8_MAX_DRAFT);
            if !d.is_empty() {
                hit_count += 1;
            }
        }
        let elapsed = t0.elapsed();
        let avg_us =
            elapsed.as_secs_f64() * 1e6 / f64::from(u32::try_from(STEPS).expect("fits in u32"));
        assert!(hit_count > 0, "expected hits during 100K benchmark loop");

        // Enforce strict O(1) budget: < 30 µs/step in release (typically < 1 µs), fast in debug.
        #[cfg(not(debug_assertions))]
        assert!(
            avg_us < 30.0,
            "100K incremental lookup exceeded 30 us budget: {avg_us:.3} us/step (total {elapsed:?})"
        );
        #[cfg(debug_assertions)]
        assert!(
            avg_us < 500.0,
            "100K incremental lookup too slow in debug: {avg_us:.3} us/step (total {elapsed:?})"
        );

        eprintln!(
            "[prompt_lookup 100K bench] context={} steps={} hits={} total={:?} avg={:.3} us/step",
            history.len(),
            STEPS,
            hit_count,
            elapsed,
            avg_us
        );
    }

    #[test]
    fn draft_burst_with_meta_escalates_on_6gram_and_respects_caps() {
        let mut pl = PromptLookup::new(true);
        // Span of 40 unique tokens [1000..1040].
        let span: Vec<u32> = (1000..1040).collect();
        pl.observe_slice(&span);

        // 1. 4-gram match (< 6) stays capped at base_max_draft = 7.
        pl.observe_slice(&[9999, 1000, 1001, 1002, 1003]);
        let d4 =
            pl.draft_burst_with_meta(None, DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_MAX_DRAFT);
        assert!(d4.is_exact_span);
        assert_eq!(d4.matched_ngram, 4);
        assert_eq!(d4.len(), DEFAULT_TILE8_MAX_DRAFT);
        assert_eq!(d4.tokens, span[4..4 + DEFAULT_TILE8_MAX_DRAFT]);

        // 2. 6-gram exact suffix match bursts to K = 16!
        pl.observe_slice(&[1004, 1005]);
        let d6 =
            pl.draft_burst_with_meta(None, DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_MAX_DRAFT);
        assert!(d6.is_exact_span);
        assert_eq!(d6.matched_ngram, 6);
        assert_eq!(d6.len(), PROMPT_LOOKUP_BURST_MAX_DRAFT);
        assert_eq!(d6.tokens, span[6..6 + PROMPT_LOOKUP_BURST_MAX_DRAFT]);

        // 3. Configurable burst cap up to 24 (and clamped at 24 when caller passes > 24).
        let d24 = pl.draft_burst_with_meta(None, DEFAULT_TILE8_MAX_DRAFT, 32);
        assert_eq!(d24.len(), PROMPT_LOOKUP_BURST_CAP_LIMIT);
        assert_eq!(d24.tokens, span[6..6 + PROMPT_LOOKUP_BURST_CAP_LIMIT]);

        // 4. T1 hint disambiguates burst matches cleanly.
        let d_hint_ok = pl.draft_burst_with_meta(
            Some(1006),
            DEFAULT_TILE8_MAX_DRAFT,
            PROMPT_LOOKUP_BURST_MAX_DRAFT,
        );
        assert_eq!(d_hint_ok.len(), PROMPT_LOOKUP_BURST_MAX_DRAFT);
        let d_hint_miss = pl.draft_burst_with_meta(
            Some(4242),
            DEFAULT_TILE8_MAX_DRAFT,
            PROMPT_LOOKUP_BURST_MAX_DRAFT,
        );
        assert!(d_hint_miss.is_empty());
    }
}
