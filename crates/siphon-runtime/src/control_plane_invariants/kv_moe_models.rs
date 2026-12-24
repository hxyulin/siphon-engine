//! Protocol 1 (Continuous Batching + Prefix-Cache Snapshot + Spec Rollback) and
//! Protocol 2 (Hybrid GPU-CPU MoE SLRU Eviction + Async Prefetch + Pinning) models.

use std::collections::HashSet;

use super::{StateMachine, check_disjoint_spans};

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct KvSlotModelState {
    pub active: bool,
    pub prefill_target: u8,
    pub base: u8,
    pub end: u8,
    pub live_tokens: Vec<u8>,
    pub snaps: Vec<Vec<u8>>,
    pub committed_floor: u8,
}

impl KvSlotModelState {
    fn clear_evict(&mut self) {
        self.live_tokens.clear();
        self.snaps.clear();
        (
            self.prefill_target,
            self.base,
            self.end,
            self.committed_floor,
        ) = (0, 0, 0, 0);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KvBatchState {
    pub slots: Vec<KvSlotModelState>,
    pub cells: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvBatchAction {
    Admit(u8, u8, u8),
    PrefillStep(u8),
    DecodeCommit(u8, u8),
    SaveSnapshot(u8),
    SpecVerifyRollback(u8, u8, u8),
    CancelOrRelease(u8),
    EvictIdle(u8),
}

/// Protocol 1 model: `SharedKvSpanPool` + `PrefixSnapshotLru` + `SpecSession` rollback.
#[derive(Debug, Clone, Copy)]
pub struct ContinuousBatchKvModel {
    pub num_slots: u8,
    pub capacity: u8,
    pub swa_window: u8,
    pub max_snaps: usize,
}

impl ContinuousBatchKvModel {
    fn prompt(fam: u8, len: u8) -> Vec<u8> {
        let base = if fam == 1 { 10u8 } else { 40u8 };
        (0..len).map(|i| base + i).collect()
    }

    fn push_tok(st: &mut KvBatchState, s: usize, tok: u8) {
        let idx = usize::from(st.slots[s].base) + st.slots[s].live_tokens.len();
        st.cells[idx] = tok;
        st.slots[s].live_tokens.push(tok);
        st.slots[s].committed_floor = st.slots[s].live_tokens.len() as u8;
    }

    fn other_active(st: &KvBatchState, excl: usize) -> Vec<(u8, u8)> {
        let mut ivs: Vec<(u8, u8)> = st
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != excl && s.active && s.end > s.base)
            .map(|(_, s)| (s.base, s.end))
            .collect();
        ivs.sort_unstable();
        ivs
    }

    fn trim_others(st: &mut KvBatchState, excl: usize) {
        for (i, s) in st.slots.iter_mut().enumerate() {
            if i != excl && s.active && s.end > s.base {
                s.end = (s.base + (s.live_tokens.len() as u8).max(s.prefill_target)).min(s.end);
            }
        }
    }

    fn span_free(&self, lo: u8, hi: u8, occ: &[(u8, u8)]) -> bool {
        hi <= self.capacity && occ.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    fn evict_idle_overlap(st: &mut KvBatchState, keep: usize, lo: u8, hi: u8) {
        for (i, s) in st.slots.iter_mut().enumerate() {
            let s_hi = s.base + (s.live_tokens.len() as u8);
            if i != keep && !s.active && s_hi > s.base && hi > s.base && lo < s_hi {
                s.clear_evict();
            }
        }
    }

    fn claim(&self, st: &mut KvBatchState, slot: usize, base: u8, need: u8) {
        let end = base + need;
        Self::evict_idle_overlap(st, slot, base, end);
        let limit = st
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != slot && (s.active || !s.live_tokens.is_empty()))
            .map(|(_, s)| s.base)
            .filter(|&lo| lo >= end)
            .min()
            .unwrap_or(self.capacity);
        let s = &mut st.slots[slot];
        (s.base, s.end, s.prefill_target, s.active) = (base, limit, need, true);
    }

    fn grow(&self, st: &mut KvBatchState, s: usize, extra: u8) -> bool {
        let need_end = st.slots[s].base + (st.slots[s].live_tokens.len() as u8) + extra;
        if need_end <= st.slots[s].end {
            return true;
        }
        Self::trim_others(st, s);
        let occ = Self::other_active(st, s);
        let cur_end = st.slots[s].end;
        if !self.span_free(cur_end, need_end, &occ) {
            return false;
        }
        st.slots[s].end = need_end;
        Self::evict_idle_overlap(st, s, cur_end, need_end);
        true
    }

    fn find_gap(&self, occ: &[(u8, u8)], need: u8) -> Option<u8> {
        let mut cur = 0u8;
        for &(lo, hi) in occ {
            if lo > cur && lo - cur >= need {
                return Some(cur);
            }
            cur = cur.max(hi);
        }
        (self.capacity > cur && self.capacity - cur >= need).then_some(cur)
    }
}

impl StateMachine for ContinuousBatchKvModel {
    type State = KvBatchState;
    type Action = KvBatchAction;

    fn name(&self) -> &'static str {
        "protocol1_continuous_batch_kv_prefix_spec"
    }

    fn initial_states(&self) -> Vec<Self::State> {
        let mut slots = vec![KvSlotModelState::default(); usize::from(self.num_slots)];
        slots[0].end = self.capacity;
        vec![KvBatchState {
            slots,
            cells: vec![0; usize::from(self.capacity)],
        }]
    }

    fn actions(&self, state: &Self::State) -> Vec<Self::Action> {
        let mut out = Vec::new();
        for (idx, st) in state.slots.iter().enumerate() {
            let s = idx as u8;
            if !st.active {
                for fam in [1u8, 2u8] {
                    for len in [2u8, 4u8] {
                        out.push(KvBatchAction::Admit(s, fam, len));
                    }
                }
                if !st.live_tokens.is_empty() {
                    out.push(KvBatchAction::EvictIdle(s));
                }
            } else if (st.live_tokens.len() as u8) < st.prefill_target {
                out.extend([
                    KvBatchAction::PrefillStep(s),
                    KvBatchAction::CancelOrRelease(s),
                ]);
            } else {
                out.push(KvBatchAction::DecodeCommit(s, 80 + s));
                if !st.live_tokens.is_empty() {
                    out.push(KvBatchAction::SaveSnapshot(s));
                }
                out.extend([
                    KvBatchAction::SpecVerifyRollback(s, 2, 0),
                    KvBatchAction::SpecVerifyRollback(s, 2, 1),
                    KvBatchAction::CancelOrRelease(s),
                ]);
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 continuous-batch KV + prefix snapshot + speculative rollback transitions"
    )]
    fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State> {
        let mut next = state.clone();
        match *action {
            KvBatchAction::Admit(slot, fam, plen) => {
                let s = usize::from(slot);
                if next.slots[s].active || plen == 0 || plen > self.capacity {
                    return None;
                }
                let p = Self::prompt(fam, plen);
                let live = &next.slots[s].live_tokens;
                let lcp = live.iter().zip(&p).take_while(|(a, b)| a == b).count();
                let live_ok = if lcp > 0
                    && lcp < p.len()
                    && (lcp == live.len() || live.len() <= usize::from(self.swa_window))
                {
                    lcp
                } else {
                    0
                };
                let snap_ok = next.slots[s]
                    .snaps
                    .iter()
                    .filter(|sn| {
                        let n = sn.len();
                        n > 0
                            && n < p.len()
                            && p[..n] == sn[..]
                            && live.len() >= n
                            && live[..n] == sn[..]
                    })
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0);
                let reuse = live_ok.max(snap_ok);
                Self::trim_others(&mut next, s);
                let occ = Self::other_active(&next, s);
                let base = next.slots[s].base;
                if reuse > 0 && self.span_free(base, base + plen, &occ) {
                    self.claim(&mut next, s, base, plen);
                    next.slots[s].live_tokens.truncate(reuse);
                    next.slots[s].committed_floor = reuse as u8;
                } else {
                    let lo = self.find_gap(&occ, plen)?;
                    next.slots[s].clear_evict();
                    self.claim(&mut next, s, lo, plen);
                }
                let pos = next.slots[s].live_tokens.len();
                if pos < p.len() {
                    Self::push_tok(&mut next, s, p[pos]);
                }
                Some(next)
            }
            KvBatchAction::PrefillStep(slot) => {
                let s = usize::from(slot);
                let st = &next.slots[s];
                if !st.active || (st.live_tokens.len() as u8) >= st.prefill_target {
                    return None;
                }
                let fam = if st.live_tokens.first().copied().unwrap_or(10) < 40 {
                    1
                } else {
                    2
                };
                let tok = Self::prompt(fam, st.prefill_target)[st.live_tokens.len()];
                Self::push_tok(&mut next, s, tok);
                Some(next)
            }
            KvBatchAction::DecodeCommit(slot, tok) => {
                let s = usize::from(slot);
                if !next.slots[s].active || !self.grow(&mut next, s, 1) {
                    return None;
                }
                Self::push_tok(&mut next, s, tok);
                Some(next)
            }
            KvBatchAction::SaveSnapshot(slot) => {
                let s = usize::from(slot);
                let st = &mut next.slots[s];
                if !st.active || st.live_tokens.is_empty() || st.snaps.contains(&st.live_tokens) {
                    return None;
                }
                if st.snaps.len() >= self.max_snaps {
                    st.snaps.remove(0);
                }
                st.snaps.push(st.live_tokens.clone());
                Some(next)
            }
            KvBatchAction::SpecVerifyRollback(slot, k, m) => {
                let s = usize::from(slot);
                if !next.slots[s].active || m > k || k == 0 || !self.grow(&mut next, s, k) {
                    return None;
                }
                let pre = next.slots[s].live_tokens.len();
                for d in 0..usize::from(k) {
                    Self::push_tok(&mut next, s, 120 + (d as u8));
                }
                let new_pos = pre + usize::from(m);
                next.slots[s].live_tokens.truncate(new_pos);
                next.slots[s].committed_floor = new_pos as u8;
                Some(next)
            }
            KvBatchAction::CancelOrRelease(slot) => {
                let st = &mut next.slots[usize::from(slot)];
                if !st.active {
                    return None;
                }
                (st.active, st.prefill_target) = (false, 0);
                Some(next)
            }
            KvBatchAction::EvictIdle(slot) => {
                let st = &mut next.slots[usize::from(slot)];
                if st.active || st.live_tokens.is_empty() {
                    return None;
                }
                st.clear_evict();
                Some(next)
            }
        }
    }

    fn check_invariants(&self, state: &Self::State) -> std::result::Result<(), String> {
        let cap = usize::from(self.capacity);
        inv!(state.cells.len() == cap, "cells len != cap");
        let (mut active, mut idle) = (Vec::new(), Vec::new());
        for (i, s) in state.slots.iter().enumerate() {
            let (lo, hi) = (usize::from(s.base), usize::from(s.end));
            let live_end = lo + s.live_tokens.len();
            inv!(lo <= hi && hi <= cap && live_end <= cap, "slot {i} OOB");
            inv!(s.snaps.len() <= self.max_snaps, "slot {i} snaps overflow");
            if s.active {
                inv!(live_end <= hi, "active slot {i} live_end > end");
                active.push((i, lo, hi));
            } else if !s.live_tokens.is_empty() {
                idle.push((i, lo, live_end));
            }
            inv!(
                s.live_tokens.is_empty() || state.cells[lo..live_end] == s.live_tokens[..],
                "slot {i} cell mismatch"
            );
        }
        check_disjoint_spans(&active, &idle)
    }

    fn check_transition(
        &self,
        prev: &Self::State,
        act: &Self::Action,
        next: &Self::State,
    ) -> std::result::Result<(), String> {
        match *act {
            KvBatchAction::SpecVerifyRollback(slot, _, 0) => {
                let s = usize::from(slot);
                inv!(
                    next.slots[s].live_tokens == prev.slots[s].live_tokens,
                    "rollback(k) equivalence broken"
                );
            }
            KvBatchAction::DecodeCommit(slot, _) | KvBatchAction::PrefillStep(slot) => {
                let s = usize::from(slot);
                inv!(
                    next.slots[s].committed_floor >= prev.slots[s].committed_floor,
                    "non-monotonic commit"
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn is_terminal_allowed(&self, _: &Self::State) -> bool {
        false
    }
}

// ===========================================================================
// 3. Protocol 2: Hybrid GPU-CPU MoE SLRU Eviction + Async Prefetch + Pinning
// ===========================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MoeSlotModel {
    pub expert: Option<u8>,
    pub loading: bool,
    pub pinned: bool,
    pub from_prefetch: bool,
    pub last_used: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MoeSlruState {
    pub slots: Vec<MoeSlotModel>,
    pub step_experts: Option<(u8, u8)>,
    pub epoch: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeSlruAction {
    BeginStep(u8, u8),
    CompleteLoadOk(u8),
    CompleteLoadErr(u8),
    FinishStep,
    LaunchPrefetch(u8),
    RollbackPrefetch(u8),
}

/// Protocol 2 model: `ExpertSlruTracker` + async H2D/NVMe prefetch + pinning + I/O rollback.
#[derive(Debug, Clone, Copy)]
pub struct MoeSlruPrefetchModel {
    pub num_experts: u8,
    pub cap_slots: u8,
}

impl MoeSlruPrefetchModel {
    fn slot_of(st: &MoeSlruState, exp: u8) -> Option<usize> {
        st.slots.iter().position(|s| s.expert == Some(exp))
    }

    fn select_victim(st: &MoeSlruState) -> Option<usize> {
        st.slots
            .iter()
            .position(|s| !s.loading && s.expert.is_none())
            .or_else(|| {
                st.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.loading && !s.pinned)
                    .min_by_key(|&(i, s)| (s.from_prefetch, s.last_used, i))
                    .map(|(i, _)| i)
            })
    }

    fn normalize(st: &mut MoeSlruState) {
        let mut vals: Vec<u8> = st.slots.iter().map(|s| s.last_used).collect();
        vals.sort_unstable();
        vals.dedup();
        for s in &mut st.slots {
            s.last_used = vals.iter().position(|&v| v == s.last_used).unwrap_or(0) as u8;
        }
        st.epoch = (vals.len() as u8).min(8);
    }

    fn unpin_all(st: &mut MoeSlruState) {
        st.step_experts = None;
        for sl in &mut st.slots {
            sl.pinned = false;
        }
    }
}

impl StateMachine for MoeSlruPrefetchModel {
    type State = MoeSlruState;
    type Action = MoeSlruAction;

    fn name(&self) -> &'static str {
        "protocol2_moe_slru_eviction_async_prefetch_pinning"
    }

    fn initial_states(&self) -> Vec<Self::State> {
        vec![MoeSlruState {
            slots: vec![MoeSlotModel::default(); usize::from(self.cap_slots)],
            step_experts: None,
            epoch: 0,
        }]
    }

    fn actions(&self, state: &Self::State) -> Vec<Self::Action> {
        let mut out = Vec::new();
        for (i, s) in state.slots.iter().enumerate() {
            if s.loading {
                out.extend([
                    MoeSlruAction::CompleteLoadOk(i as u8),
                    MoeSlruAction::CompleteLoadErr(i as u8),
                ]);
                if s.from_prefetch && !s.pinned {
                    out.push(MoeSlruAction::RollbackPrefetch(i as u8));
                }
            }
        }
        if state.step_experts.is_none() {
            for e0 in 0..self.num_experts {
                for e1 in (e0 + 1)..self.num_experts {
                    out.push(MoeSlruAction::BeginStep(e0, e1));
                }
            }
        } else {
            out.push(MoeSlruAction::FinishStep);
        }
        out.extend((0..self.num_experts).map(MoeSlruAction::LaunchPrefetch));
        out
    }

    fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State> {
        let mut next = state.clone();
        match *action {
            MoeSlruAction::BeginStep(e0, e1) => {
                if next.step_experts.is_some() || e0 == e1 {
                    return None;
                }
                let tick = next.epoch.saturating_add(1);
                let mut misses = Vec::new();
                for e in [e0, e1] {
                    if let Some(si) = Self::slot_of(&next, e) {
                        let sl = &mut next.slots[si];
                        (sl.pinned, sl.last_used, sl.from_prefetch) = (true, tick, false);
                    } else {
                        misses.push(e);
                    }
                }
                for e in misses {
                    let v = Self::select_victim(&next)?;
                    next.slots[v] = MoeSlotModel {
                        expert: Some(e),
                        loading: true,
                        pinned: true,
                        from_prefetch: false,
                        last_used: tick,
                    };
                }
                next.step_experts = Some((e0, e1));
                Self::normalize(&mut next);
                Some(next)
            }
            MoeSlruAction::CompleteLoadOk(slot) => {
                let sl = &mut next.slots[usize::from(slot)];
                if !sl.loading {
                    return None;
                }
                sl.loading = false;
                Some(next)
            }
            MoeSlruAction::CompleteLoadErr(slot) => {
                let s = usize::from(slot);
                if !next.slots[s].loading {
                    return None;
                }
                let failed = next.slots[s].expert;
                next.slots[s] = MoeSlotModel::default();
                if let Some((e0, e1)) = next.step_experts
                    && (failed == Some(e0) || failed == Some(e1))
                {
                    Self::unpin_all(&mut next);
                }
                Self::normalize(&mut next);
                Some(next)
            }
            MoeSlruAction::FinishStep => {
                let (e0, e1) = next.step_experts?;
                let (s0, s1) = (Self::slot_of(&next, e0)?, Self::slot_of(&next, e1)?);
                if next.slots[s0].loading || next.slots[s1].loading {
                    return None;
                }
                Self::unpin_all(&mut next);
                Some(next)
            }
            MoeSlruAction::LaunchPrefetch(exp) => {
                if exp >= self.num_experts || Self::slot_of(&next, exp).is_some() {
                    return None;
                }
                let v = Self::select_victim(&next)?;
                let tick = next.epoch.saturating_add(1);
                next.slots[v] = MoeSlotModel {
                    expert: Some(exp),
                    loading: true,
                    pinned: false,
                    from_prefetch: true,
                    last_used: tick,
                };
                Self::normalize(&mut next);
                Some(next)
            }
            MoeSlruAction::RollbackPrefetch(slot) => {
                let sl = &mut next.slots[usize::from(slot)];
                if !sl.loading || !sl.from_prefetch || sl.pinned {
                    return None;
                }
                *sl = MoeSlotModel::default();
                Self::normalize(&mut next);
                Some(next)
            }
        }
    }

    fn check_invariants(&self, state: &Self::State) -> std::result::Result<(), String> {
        inv!(
            state.slots.len() == usize::from(self.cap_slots),
            "slot count != cap"
        );
        let (mut seen, mut pinned) = (HashSet::new(), 0usize);
        for (i, s) in state.slots.iter().enumerate() {
            if let Some(e) = s.expert {
                inv!(
                    e < self.num_experts && seen.insert(e),
                    "invalid/duplicate expert {e} at {i}"
                );
            } else {
                inv!(
                    !s.loading && !s.pinned && !s.from_prefetch,
                    "empty slot {i} stale flags"
                );
            }
            pinned += usize::from(s.pinned);
        }
        if let Some((e0, e1)) = state.step_experts {
            for e in [e0, e1] {
                let Some(si) = Self::slot_of(state, e) else {
                    return Err(format!("use-after-evict expert {e}"));
                };
                inv!(state.slots[si].pinned, "active expert {e} lost pin");
            }
        } else {
            inv!(pinned == 0, "pin leak: {pinned} pinned");
        }
        Ok(())
    }

    fn check_transition(
        &self,
        prev: &Self::State,
        act: &Self::Action,
        next: &Self::State,
    ) -> std::result::Result<(), String> {
        if matches!(act, MoeSlruAction::LaunchPrefetch(_)) {
            for (i, (p, n)) in prev.slots.iter().zip(&next.slots).enumerate() {
                inv!(
                    !((p.pinned || p.loading) && p.expert != n.expert),
                    "prefetch evicted protected slot {i}"
                );
            }
        }
        Ok(())
    }

    fn is_terminal_allowed(&self, _: &Self::State) -> bool {
        false
    }
}
