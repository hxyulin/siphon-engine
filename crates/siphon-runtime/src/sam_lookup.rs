//! `SAM-Decoding` (O(1) online Suffix Automaton longest-match drafter) and `Token Recycling`
//! (`~1.1 MiB` zero-FLOP candidate adjacency table) for lossless speculative decoding.
//!
//! Both primitives are 100% training-free and target-verified:
//!
//! - [`SuffixAutomatonDrafter`] maintains an exact online Suffix Automaton over the prompt and
//!   committed output in `O(1)` amortized time per token. Unlike fixed-order n-gram hash rings,
//!   it never suffers 8-way bucket evictions or fixed-length truncation (`MAX_CTX_SCAN`), always
//!   surfacing the **exact longest suffix match** of arbitrary length and its most-recent strictly
//!   earlier occurrence (`prev_endpos` / `latest_endpos < tip`).
//!   Controlled via `SIPHON_SAM_LOOKUP=1|0` (default `1`).
//! - [`TokenRecyclingTable`] maintains a compact direct-mapped adjacency table (`32_768` slots ×
//!   `8` candidate tokens ≈ `1.125 MiB`) recording top target continuations observed from verifier
//!   logits or committed transitions. In `DSparkTree` modes it supplies zero-FLOP alternate tree
//!   branch candidates whenever the neural drafter is uncertain or lacks a strong top-2 branch.
//!   Controlled via `SIPHON_TOKEN_RECYCLING=1|0` (default `1`).

use std::collections::HashMap;
use std::sync::OnceLock;

/// Sentinel index meaning "no state / no position".
const NONE_U32: u32 = u32::MAX;

/// Maximum tokens tracked by the online Suffix Automaton before gracefully freezing (`~4 MiB` cap;
/// longer histories seamlessly fall back to `PromptLookup`'s `O(1)` fixed-memory hash rings).
pub const DEFAULT_MAX_SAM_TOKENS: usize = 65_536;

/// Bounded suffix-link propagation depth for keeping `latest_endpos` / `prev_endpos` fresh on
/// hot repeated substrings without `O(N)` worst-case blowup on periodic strings.
const MAX_ENDPOS_PROP_DEPTH: usize = 16;

/// Maximum suffix-link walk depth when probing for a `hint_tok`-compatible earlier occurrence.
const MAX_QUERY_LINK_WALK: usize = 32;

/// Returns whether online Suffix Automaton (`SAM-Decoding`) matching is enabled (`SIPHON_SAM_LOOKUP`,
/// default `true`).
#[must_use]
pub fn sam_lookup_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("SIPHON_SAM_LOOKUP").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
    })
}

/// Returns whether `Token Recycling` zero-FLOP candidate caching is enabled
/// (`SIPHON_TOKEN_RECYCLING`, default `true`).
#[must_use]
pub fn token_recycling_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("SIPHON_TOKEN_RECYCLING").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
    })
}

#[derive(Clone, Debug)]
struct SamState {
    len: u32,
    link: u32,
    /// Most recent position where this state's equivalence class ended.
    latest_endpos: u32,
    /// Two previous `latest_endpos` values strictly earlier than `latest_endpos` (most recent first).
    prev_endpos: [u32; 2],
    /// Outgoing transitions `(token_id, next_state)` for non-root states (sorted by `token_id`;
    /// average degree across a Suffix Automaton is `< 1.5`).
    edges: Vec<(u32, u32)>,
}

/// Exact `O(1)`-amortized online Suffix Automaton (`SAM-Decoding`) for arbitrary-length longest
/// suffix matching over prompt + generated tokens.
#[derive(Clone, Debug)]
pub struct SuffixAutomatonDrafter {
    max_tokens: usize,
    len_tokens: usize,
    overflowed: bool,
    last: u32,
    /// `O(1)` outgoing transitions for root state `0` (which can have high fan-out across vocab).
    root_edges: HashMap<u32, u32>,
    states: Vec<SamState>,
}

impl Default for SuffixAutomatonDrafter {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_SAM_TOKENS)
    }
}

impl SuffixAutomatonDrafter {
    /// Creates an empty Suffix Automaton capped at `max_tokens`.
    #[must_use]
    pub fn new(max_tokens: usize) -> Self {
        let mut states = Vec::with_capacity(256);
        states.push(SamState {
            len: 0,
            link: NONE_U32,
            latest_endpos: NONE_U32,
            prev_endpos: [NONE_U32; 2],
            edges: Vec::new(),
        });
        Self {
            max_tokens,
            len_tokens: 0,
            overflowed: false,
            last: 0,
            root_edges: HashMap::new(),
            states,
        }
    }

    /// Clears all states back to the empty root.
    pub fn reset(&mut self) {
        self.len_tokens = 0;
        self.overflowed = false;
        self.last = 0;
        self.root_edges.clear();
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: NONE_U32,
            latest_endpos: NONE_U32,
            prev_endpos: [NONE_U32; 2],
            edges: Vec::new(),
        });
    }

    /// Rebuilds the automaton from `tokens` (used on prefix-cache restore or rollback).
    pub fn rebuild_from(&mut self, tokens: &[u32]) {
        self.reset();
        if tokens.len() > self.max_tokens {
            self.overflowed = true;
            return;
        }
        self.states.reserve(tokens.len().saturating_mul(2));
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    /// Returns the number of tokens currently indexed (when not overflowed).
    #[must_use]
    pub const fn len_tokens(&self) -> usize {
        self.len_tokens
    }

    /// Returns `true` if the automaton hit `max_tokens` and gracefully deferred to hash lookup.
    #[must_use]
    pub const fn is_overflowed(&self) -> bool {
        self.overflowed
    }

    #[inline]
    fn get_edge(&self, state: u32, tok: u32) -> Option<u32> {
        if state == 0 {
            return self.root_edges.get(&tok).copied();
        }
        let edges = &self.states[state as usize].edges;
        edges
            .binary_search_by_key(&tok, |&(k, _)| k)
            .ok()
            .map(|idx| edges[idx].1)
    }

    #[inline]
    fn set_edge(&mut self, state: u32, tok: u32, target: u32) {
        if state == 0 {
            self.root_edges.insert(tok, target);
            return;
        }
        let edges = &mut self.states[state as usize].edges;
        match edges.binary_search_by_key(&tok, |&(k, _)| k) {
            Ok(idx) => edges[idx].1 = target,
            Err(idx) => edges.insert(idx, (tok, target)),
        }
    }

    /// Extends the Suffix Automaton by one committed token in `O(1)` amortized time.
    pub fn push_token(&mut self, tok: u32) {
        if self.overflowed {
            return;
        }
        if self.len_tokens >= self.max_tokens {
            self.overflowed = true;
            self.root_edges.clear();
            self.states.clear();
            return;
        }
        let Ok(pos) = u32::try_from(self.len_tokens) else {
            self.overflowed = true;
            return;
        };
        self.len_tokens += 1;

        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            latest_endpos: pos,
            prev_endpos: [NONE_U32; 2],
            edges: Vec::new(),
        });

        let mut p = self.last;
        while p != NONE_U32 && self.get_edge(p, tok).is_none() {
            self.set_edge(p, tok, cur);
            p = self.states[p as usize].link;
        }

        if p == NONE_U32 {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.get_edge(p, tok).expect("edge exists per loop exit");
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let (q_link, q_latest, q_prev, q_edges) = {
                    let qs = &self.states[q as usize];
                    (qs.link, qs.latest_endpos, qs.prev_endpos, qs.edges.clone())
                };
                self.states.push(SamState {
                    len: self.states[p as usize].len + 1,
                    link: q_link,
                    latest_endpos: q_latest,
                    prev_endpos: q_prev,
                    edges: q_edges,
                });
                while p != NONE_U32 && self.get_edge(p, tok) == Some(q) {
                    self.set_edge(p, tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }

        // Keep `prev_endpos` / `latest_endpos` fresh on the top suffix-link ancestors so queries
        // prefer the most recent strictly-earlier match (and keep a 2nd fallback for hint-gated
        // disambiguation).
        let mut u = self.states[cur as usize].link;
        let mut depth = 0usize;
        while u != 0 && u != NONE_U32 && depth < MAX_ENDPOS_PROP_DEPTH {
            let st = &mut self.states[u as usize];
            if st.latest_endpos != pos {
                st.prev_endpos[1] = st.prev_endpos[0];
                st.prev_endpos[0] = st.latest_endpos;
                st.latest_endpos = pos;
            }
            u = st.link;
            depth += 1;
        }

        self.last = cur;
    }

    /// Queries the exact longest suffix match of `history` strictly before `tip = history.len() - 1`.
    ///
    /// Returns `Some((matched_len, endpos))` where `endpos < tip`, `matched_len >= min_match`,
    /// `history[endpos + 1 - matched_len ..= endpos] == history[tip + 1 - matched_len ..= tip]`,
    /// and (when `hint_tok` is `Some(h)`) `history[endpos + 1] == h`.
    #[must_use]
    pub fn longest_match(
        &self,
        history: &[u32],
        min_match: usize,
        hint_tok: Option<u32>,
    ) -> Option<(usize, usize)> {
        self.longest_match_capped(history, min_match, usize::MAX, hint_tok)
    }

    /// Like [`Self::longest_match`], but caps effective match comparison at `max_cap` so when
    /// multiple suffix-link states all match `>= max_cap` trailing tokens, the **most recent**
    /// occurrence (`max endpos < tip`) is preferred.
    #[must_use]
    pub fn longest_match_capped(
        &self,
        history: &[u32],
        min_match: usize,
        max_cap: usize,
        hint_tok: Option<u32>,
    ) -> Option<(usize, usize)> {
        if self.overflowed || self.len_tokens != history.len() || history.len() <= min_match {
            return None;
        }
        let tip = history.len() - 1;
        let tip_u32 = u32::try_from(tip).ok()?;

        let mut u = self.states[self.last as usize].link;
        let mut steps = 0usize;
        let mut best: Option<(usize, usize)> = None;
        while u != 0 && u != NONE_U32 && steps < MAX_QUERY_LINK_WALK {
            let st = &self.states[u as usize];
            let raw_len = st.len as usize;
            if raw_len < min_match {
                break;
            }
            let eff_len = raw_len.min(max_cap);
            if let Some((best_len, _)) = best
                && eff_len < best_len
            {
                break;
            }
            let cands = [st.latest_endpos, st.prev_endpos[0], st.prev_endpos[1]];
            for p_u32 in cands {
                if p_u32 == NONE_U32 || p_u32 >= tip_u32 {
                    continue;
                }
                let p = p_u32 as usize;
                if p < tip && p + 1 >= raw_len && hint_tok.is_none_or(|h| history[p + 1] == h) {
                    let better = match best {
                        None => true,
                        Some((bl, bp)) => eff_len > bl || (eff_len == bl && p > bp),
                    };
                    if better {
                        best = Some((eff_len, p));
                    }
                    break;
                }
            }
            if best.is_some() && raw_len < max_cap {
                break;
            }
            u = st.link;
            steps += 1;
        }
        best
    }
}

/// Power-of-two direct-mapped slot count (`32_768 * 36 B = 1.125 MiB` total).
const RECYCLE_SLOTS: usize = 32_768;
/// Number of candidate continuations retained per source token.
const RECYCLE_WIDTH: usize = 8;

#[derive(Clone, Copy, Debug)]
struct RecycleEntry {
    key: u32,
    cands: [u32; RECYCLE_WIDTH],
}

impl Default for RecycleEntry {
    fn default() -> Self {
        Self {
            key: NONE_U32,
            cands: [NONE_U32; RECYCLE_WIDTH],
        }
    }
}

#[inline]
fn recycle_slot(tok: u32) -> usize {
    let mut h = u64::from(tok).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to RECYCLE_SLOTS - 1 (< 2^15)"
    )]
    let idx = (h as usize) & (RECYCLE_SLOTS - 1);
    idx
}

/// Compact `< 2 MiB` zero-FLOP candidate adjacency table (`Token Recycling`).
///
/// Captures top target continuations from verification logits and committed transitions so
/// `DSparkTree` can populate a zero-cost alternate branch when the neural drafter lacks a strong
/// second candidate.
#[derive(Clone, Debug)]
pub struct TokenRecyclingTable {
    enabled: bool,
    entries: Vec<RecycleEntry>,
}

impl TokenRecyclingTable {
    /// Creates a new `TokenRecyclingTable` (`0 B` allocated when disabled).
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        let entries = if enabled {
            vec![RecycleEntry::default(); RECYCLE_SLOTS]
        } else {
            Vec::new()
        };
        Self { enabled, entries }
    }

    /// Creates a table controlled by `SIPHON_TOKEN_RECYCLING` (default `true` when `want_enabled`).
    #[must_use]
    pub fn from_env(want_enabled: bool) -> Self {
        Self::new(want_enabled && token_recycling_enabled())
    }

    /// Returns whether token recycling is active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Clears all recycled entries (e.g., on sequence reset).
    pub fn reset(&mut self) {
        if !self.entries.is_empty() {
            self.entries.fill(RecycleEntry::default());
        }
    }

    /// Records a single verified transition `prev_tok -> next_tok`, promoting `next_tok` to MRU.
    pub fn observe_transition(&mut self, prev_tok: u32, next_tok: u32) {
        if !self.enabled || prev_tok == NONE_U32 || next_tok == NONE_U32 {
            return;
        }
        let slot = &mut self.entries[recycle_slot(prev_tok)];
        if slot.key != prev_tok {
            slot.key = prev_tok;
            slot.cands = [NONE_U32; RECYCLE_WIDTH];
            slot.cands[0] = next_tok;
            return;
        }
        if let Some(pos) = slot.cands.iter().position(|&c| c == next_tok) {
            if pos > 0 {
                slot.cands.copy_within(0..pos, 1);
                slot.cands[0] = next_tok;
            }
        } else {
            slot.cands.copy_within(0..(RECYCLE_WIDTH - 1), 1);
            slot.cands[0] = next_tok;
        }
    }

    /// Records ranked top-K candidate continuations (e.g., from host target logits) for `prev_tok`.
    pub fn observe_top_candidates(&mut self, prev_tok: u32, top_tokens: &[u32]) {
        if !self.enabled || prev_tok == NONE_U32 || top_tokens.is_empty() {
            return;
        }
        let slot = &mut self.entries[recycle_slot(prev_tok)];
        slot.key = prev_tok;
        slot.cands = [NONE_U32; RECYCLE_WIDTH];
        let mut dst = 0usize;
        for &tok in top_tokens {
            if tok == NONE_U32 || dst >= RECYCLE_WIDTH {
                break;
            }
            if !slot.cands[..dst].contains(&tok) {
                slot.cands[dst] = tok;
                dst += 1;
            }
        }
    }

    /// Observes top-8 tokens directly from a single row of target F32 logits for `prev_tok`.
    pub fn observe_logits_row(&mut self, prev_tok: u32, logits: &[f32]) {
        if !self.enabled || prev_tok == NONE_U32 || logits.is_empty() {
            return;
        }
        let mut top: [(f32, u32); RECYCLE_WIDTH] = [(f32::NEG_INFINITY, NONE_U32); RECYCLE_WIDTH];
        let mut min_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val <= min_val {
                continue;
            }
            let Ok(tok) = u32::try_from(idx) else {
                break;
            };
            let mut ins = RECYCLE_WIDTH - 1;
            while ins > 0 && val > top[ins - 1].0 {
                top[ins] = top[ins - 1];
                ins -= 1;
            }
            top[ins] = (val, tok);
            min_val = top[RECYCLE_WIDTH - 1].0;
        }
        let mut ids = [NONE_U32; RECYCLE_WIDTH];
        let mut count = 0usize;
        for &(_, tok) in &top {
            if tok != NONE_U32 {
                ids[count] = tok;
                count += 1;
            }
        }
        self.observe_top_candidates(prev_tok, &ids[..count]);
    }

    /// Returns the highest-ranked recycled continuation for `prev_tok` strictly different from
    /// `primary_tok`, suitable as a zero-FLOP alternate tree branch candidate.
    #[must_use]
    pub fn propose_alt_token(&self, prev_tok: u32, primary_tok: u32) -> Option<u32> {
        if !self.enabled || prev_tok == NONE_U32 {
            return None;
        }
        let slot = &self.entries[recycle_slot(prev_tok)];
        if slot.key != prev_tok {
            return None;
        }
        slot.cands
            .iter()
            .copied()
            .find(|&c| c != NONE_U32 && c != primary_tok)
    }

    /// Proposes a greedy recycled continuation chain of length up to `max_len` starting from
    /// `anchor_tok`, stopping if no recycled successor exists or a cycle is detected.
    #[must_use]
    pub fn draft_chain(&self, anchor_tok: u32, max_len: usize) -> Vec<u32> {
        if !self.enabled || max_len == 0 || anchor_tok == NONE_U32 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_len);
        let mut cur = anchor_tok;
        for _ in 0..max_len {
            let slot = &self.entries[recycle_slot(cur)];
            if slot.key != cur || slot.cands[0] == NONE_U32 {
                break;
            }
            let next = slot.cands[0];
            if next == cur {
                break;
            }
            out.push(next);
            cur = next;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_longest_suffix_match(
        history: &[u32],
        min_match: usize,
        hint_tok: Option<u32>,
    ) -> Option<(usize, usize)> {
        let n = history.len();
        if n <= min_match {
            return None;
        }
        let tip = n - 1;
        let mut best: Option<(usize, usize)> = None;
        for p in 0..tip {
            if let Some(h) = hint_tok
                && history[p + 1] != h
            {
                continue;
            }
            let mut m = 0usize;
            while m <= p && history[p - m] == history[tip - m] {
                m += 1;
            }
            if m < min_match {
                continue;
            }
            if best.is_none_or(|(bm, bp)| m > bm || (m == bm && p > bp)) {
                best = Some((m, p));
            }
        }
        best
    }

    #[test]
    fn sam_matches_exact_arbitrary_length_suffix_and_prefers_most_recent() {
        let mut sam = SuffixAutomatonDrafter::default();
        // Repeat a 20-token span twice with different continuations, then query a third time!
        let span: Vec<u32> = (100..120).collect();
        let mut hist = Vec::new();
        hist.extend_from_slice(&span);
        hist.push(777); // older continuation
        hist.extend_from_slice(&[1, 2, 3]);
        hist.extend_from_slice(&span);
        hist.push(888); // most-recent continuation
        hist.extend_from_slice(&[4, 5, 6]);
        hist.extend_from_slice(&span);
        for &t in &hist {
            sam.push_token(t);
        }
        let (mlen, p) = sam
            .longest_match(&hist, 4, None)
            .expect("20-gram SAM match");
        assert_eq!(mlen, 20);
        assert_eq!(hist[p + 1], 888, "SAM must prefer most-recent occurrence");

        // Hint-gated query must still find the older occurrence when hint matches 777!
        let (mlen_h, p_h) = sam
            .longest_match(&hist, 4, Some(777))
            .expect("hint-gated SAM match");
        assert!(mlen_h >= 4);
        assert_eq!(hist[p_h + 1], 777);
    }

    #[test]
    fn sam_matches_naive_oracle_across_random_and_repetitive_streams() {
        let mut sam = SuffixAutomatonDrafter::default();
        let mut hist = Vec::new();
        let mut x = 0x1234_5678_9abc_def0u64;
        for step in 0..400 {
            // Mix small alphabet (heavy repetition) with occasional larger tokens.
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let tok = if step % 7 == 0 {
                (x % 32) as u32
            } else {
                (x % 6) as u32
            };
            hist.push(tok);
            sam.push_token(tok);
            let got = sam.longest_match(&hist, 3, None);
            let exp = naive_longest_suffix_match(&hist, 3, None);
            match (got, exp) {
                (None, None) => {}
                (Some((gl, gp)), Some((el, _))) => {
                    assert_eq!(gl, el, "step {step}: SAM length must match exact longest");
                    assert_eq!(
                        &hist[gp + 1 - gl..=gp],
                        &hist[hist.len() - gl..],
                        "step {step}: SAM match slice must be bit-exact"
                    );
                }
                _ => panic!("step {step}: SAM={got:?} vs naive={exp:?}"),
            }
        }
    }

    #[test]
    fn sam_rebuild_and_overflow_fallback_are_clean() {
        let mut sam = SuffixAutomatonDrafter::new(32);
        let prefix: Vec<u32> = (0..16).collect();
        for &t in &prefix {
            sam.push_token(t);
        }
        sam.rebuild_from(&prefix[..8]);
        assert_eq!(sam.len_tokens(), 8);
        assert!(!sam.is_overflowed());

        for t in 0..40u32 {
            sam.push_token(t);
        }
        assert!(sam.is_overflowed());
        let dummy: Vec<u32> = (0..48).collect();
        assert_eq!(sam.longest_match(&dummy, 3, None), None);
    }

    #[test]
    fn token_recycling_mru_logits_and_alt_proposal() {
        let mut tbl = TokenRecyclingTable::new(true);
        tbl.observe_top_candidates(10, &[20, 30, 40]);
        assert_eq!(tbl.propose_alt_token(10, 20), Some(30));
        assert_eq!(tbl.propose_alt_token(10, 30), Some(20));

        // Transition promotes 40 to MRU front.
        tbl.observe_transition(10, 40);
        assert_eq!(tbl.propose_alt_token(10, 20), Some(40));

        // Logits row extracts top-8 accurately.
        let mut logits = vec![-5.0f32; 64];
        logits[7] = 9.0;
        logits[13] = 8.5;
        logits[2] = 7.0;
        tbl.observe_logits_row(99, &logits);
        assert_eq!(tbl.propose_alt_token(99, 7), Some(13));
        assert_eq!(tbl.propose_alt_token(99, 13), Some(7));

        // Chained drafting.
        tbl.observe_transition(1, 2);
        tbl.observe_transition(2, 3);
        tbl.observe_transition(3, 4);
        assert_eq!(tbl.draft_chain(1, 5), vec![2, 3, 4]);
    }
}
