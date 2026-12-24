//! Lightweight, zero-dependency bounded-BFS state-space model checker and live CI invariant
//! oracles for Siphon's 4 highest-risk multi-actor inference control-plane protocols:
//! 1. Continuous batching + prefix-cache snapshot/restore + speculative rollback (`kv_pool`, `spec_session`).
//! 2. Hybrid GPU-CPU MoE SLRU eviction + async H2D/NVMe prefetch + pinning (`moe_cache`).
//! 3. NVMe sparse KV striped LRU + lookahead prefetch + speculative rollback (`nvme_sparse_kv`).
//! 4. Multi-node LAN PP stage handoff + `PipeSpec` + cancellation / disconnect (`dsv41/pp_net`, `transport`).

use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    fmt::{self, Debug, Display},
    hash::Hash,
};

use anyhow::{Result, ensure};

use crate::{
    kv_pool::{MAX_SWA_SNAPSHOTS, PrefixSnapshot, PrefixSnapshotLru, SharedKvSpanPool},
    moe_cache::ExpertSlruTracker,
    nvme_sparse_kv::NvmeSparseKvPool,
};

macro_rules! inv {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) { return Err(format!($($arg)+)); }
    };
}

// ===========================================================================
// 1. Bounded-BFS State-Space Model Checker Engine
// ===========================================================================

/// Bounds and options governing a [`run_bounded_bfs`] exploration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCheckConfig {
    pub max_states: usize,
    pub max_depth: usize,
    pub check_deadlocks: bool,
}

impl Default for ModelCheckConfig {
    fn default() -> Self {
        Self {
            max_states: 25_000,
            max_depth: 12,
            check_deadlocks: true,
        }
    }
}

/// Summary statistics produced by a passing [`run_bounded_bfs`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCheckReport {
    pub machine: &'static str,
    pub states_explored: usize,
    pub transitions_checked: usize,
    pub max_depth_reached: usize,
    pub saturated: bool,
}

impl ModelCheckReport {
    #[must_use]
    pub fn format_summary(&self) -> String {
        format!(
            "[model-check] {}: states={} transitions={} depth={} saturated={}",
            self.machine,
            self.states_explored,
            self.transitions_checked,
            self.max_depth_reached,
            self.saturated
        )
    }
}

/// Provably shortest counterexample trace returned when [`run_bounded_bfs`] detects a violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counterexample<S, A> {
    pub machine: &'static str,
    pub violation: String,
    pub initial_state: S,
    pub trace: Vec<(A, S)>,
    pub states_explored: usize,
    pub transitions_checked: usize,
}

impl<S: Debug, A: Debug> Display for Counterexample<S, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "ModelCheck VIOLATION in `{}` after {} states / {} transitions (len={}): {}",
            self.machine,
            self.states_explored,
            self.transitions_checked,
            self.trace.len(),
            self.violation
        )?;
        writeln!(f, "  [0] init: {:?}", self.initial_state)?;
        for (i, (act, st)) in self.trace.iter().enumerate() {
            writeln!(f, "  [{}] --({act:?})--> {st:?}", i + 1)?;
        }
        Ok(())
    }
}

/// Nondeterministic transition system checked by [`run_bounded_bfs`].
pub trait StateMachine {
    type State: Clone + Eq + Hash + Debug;
    type Action: Clone + Debug;

    fn name(&self) -> &'static str;
    fn initial_states(&self) -> Vec<Self::State>;
    fn actions(&self, state: &Self::State) -> Vec<Self::Action>;
    fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State>;
    fn check_invariants(&self, state: &Self::State) -> std::result::Result<(), String>;
    fn check_transition(
        &self,
        _: &Self::State,
        _: &Self::Action,
        _: &Self::State,
    ) -> std::result::Result<(), String> {
        Ok(())
    }
    fn is_terminal_allowed(&self, _: &Self::State) -> bool {
        true
    }
}

struct BfsNode<S, A> {
    state: S,
    parent: Option<usize>,
    via: Option<A>,
    depth: usize,
}

/// Explores `machine` breadth-first up to `cfg.max_states` and `cfg.max_depth`, returning a
/// provably shortest [`Counterexample`] on any invariant or deadlock violation.
pub fn run_bounded_bfs<M: StateMachine>(
    machine: &M,
    cfg: ModelCheckConfig,
) -> std::result::Result<ModelCheckReport, Counterexample<M::State, M::Action>> {
    let mut arena: Vec<BfsNode<M::State, M::Action>> = Vec::new();
    let mut visited: HashSet<M::State> = HashSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let (mut trans, mut max_d, mut trunc) = (0usize, 0usize, false);

    let mk_ce = |a: &[BfsNode<M::State, M::Action>],
                 leaf: usize,
                 extra: Option<(M::Action, M::State)>,
                 violation: String,
                 tc: usize| {
        let (mut trace, mut cur) = (Vec::new(), leaf);
        while let Some(p) = a[cur].parent {
            trace.push((a[cur].via.clone().unwrap(), a[cur].state.clone()));
            cur = p;
        }
        trace.reverse();
        if let Some(step) = extra {
            trace.push(step);
        }
        Counterexample {
            machine: machine.name(),
            violation,
            initial_state: a[cur].state.clone(),
            trace,
            states_explored: a.len(),
            transitions_checked: tc,
        }
    };

    for init in machine.initial_states() {
        if let Err(violation) = machine.check_invariants(&init) {
            return Err(Counterexample {
                machine: machine.name(),
                violation,
                initial_state: init,
                trace: Vec::new(),
                states_explored: arena.len() + 1,
                transitions_checked: 0,
            });
        }
        if visited.insert(init.clone()) {
            queue.push_back(arena.len());
            arena.push(BfsNode {
                state: init,
                parent: None,
                via: None,
                depth: 0,
            });
        }
    }

    while let Some(id) = queue.pop_front() {
        let depth = arena[id].depth;
        max_d = max_d.max(depth);
        if depth >= cfg.max_depth {
            trunc = true;
            continue;
        }
        let state = arena[id].state.clone();
        let mut enabled = false;
        for act in machine.actions(&state) {
            let Some(next) = machine.step(&state, &act) else {
                continue;
            };
            enabled = true;
            trans += 1;
            if let Err(v) = machine
                .check_transition(&state, &act, &next)
                .and_then(|()| machine.check_invariants(&next))
            {
                return Err(mk_ce(&arena, id, Some((act, next)), v, trans));
            }
            if visited.insert(next.clone()) {
                if arena.len() >= cfg.max_states {
                    trunc = true;
                    continue;
                }
                queue.push_back(arena.len());
                arena.push(BfsNode {
                    state: next,
                    parent: Some(id),
                    via: Some(act),
                    depth: depth + 1,
                });
            }
        }
        if cfg.check_deadlocks && !enabled && !machine.is_terminal_allowed(&state) {
            return Err(mk_ce(
                &arena,
                id,
                None,
                "deadlock: no enabled actions".to_owned(),
                trans,
            ));
        }
    }
    Ok(ModelCheckReport {
        machine: machine.name(),
        states_explored: arena.len(),
        transitions_checked: trans,
        max_depth_reached: max_d,
        saturated: !trunc,
    })
}

mod kv_moe_models;
mod nvme_pp_models;

pub use kv_moe_models::{
    ContinuousBatchKvModel, KvBatchAction, KvBatchState, KvSlotModelState, MoeSlotModel,
    MoeSlruAction, MoeSlruPrefetchModel, MoeSlruState,
};
pub use nvme_pp_models::{
    NvmeKvAction, NvmeKvState, NvmeSparseKvModel, PipelineHandoffModel, PpHandoffAction,
    PpHandoffState,
};

// ===========================================================================
// 2. Live CI Invariant Oracles (Real Siphon Structs)
// ===========================================================================

fn check_disjoint_spans(
    active: &[(usize, usize, usize)],
    idle: &[(usize, usize, usize)],
) -> std::result::Result<(), String> {
    for a in 0..active.len() {
        let (ia, lo_a, hi_a) = active[a];
        for &(ib, lo_b, hi_b) in &active[a + 1..] {
            inv!(
                !(hi_a > lo_b && lo_a < hi_b),
                "active slots {ia}[{lo_a}..{hi_a}) and {ib}[{lo_b}..{hi_b}) overlap"
            );
        }
        for &(ij, lo_i, hi_i) in idle {
            inv!(
                !(hi_a > lo_i && lo_a < hi_i),
                "active slot {ia}[{lo_a}..{hi_a}) overlaps warm idle {ij}[{lo_i}..{hi_i})"
            );
        }
    }
    Ok(())
}

/// Live CI invariant oracle checking a real [`SharedKvSpanPool`] and optional cell shadow.
pub fn assert_kv_pool_invariants(
    pool: &SharedKvSpanPool,
    shadow_cells: Option<&[u32]>,
) -> std::result::Result<(), String> {
    let cap = pool.capacity();
    if let Some(cells) = shadow_cells {
        inv!(cells.len() == cap, "shadow_cells len != capacity");
    }
    let (mut active, mut idle) = (Vec::new(), Vec::new());
    for (i, st) in pool.as_slice().iter().enumerate() {
        let live_end = st.global_base + st.live_tokens.len();
        inv!(
            st.pos == st.live_tokens.len(),
            "slot {i} pos != live_tokens.len()"
        );
        inv!(
            st.global_base <= st.global_end && st.global_end <= cap && live_end <= cap,
            "slot {i} OOB"
        );
        if st.active {
            inv!(
                live_end <= st.global_end,
                "active slot {i} live_end > global_end"
            );
            active.push((i, st.global_base, st.global_end));
        } else if !st.live_tokens.is_empty() {
            idle.push((i, st.global_base, live_end));
        }
        if let Some(cells) = shadow_cells {
            inv!(
                st.live_tokens.is_empty() || cells[st.global_base..live_end] == st.live_tokens[..],
                "slot {i} KV mismatch"
            );
        }
        assert_prefix_lru_invariants(&st.swa_snaps, MAX_SWA_SNAPSHOTS, usize::MAX)?;
    }
    check_disjoint_spans(&active, &idle)
}

/// Live CI invariant oracle verifying [`PrefixSnapshotLru`] byte accounting and uniqueness.
pub fn assert_prefix_lru_invariants<S: PrefixSnapshot>(
    lru: &PrefixSnapshotLru<S>,
    max_entries: usize,
    max_bytes: usize,
) -> std::result::Result<(), String> {
    inv!(
        lru.len() <= max_entries && lru.used_bytes() <= max_bytes,
        "PrefixSnapshotLru bound exceeded"
    );
    let (mut sum, mut keys) = (0usize, HashSet::new());
    for i in 0..lru.len() {
        let s = lru.get(i);
        sum = sum.saturating_add(s.byte_size());
        inv!(keys.insert(s.key()), "duplicate snapshot key");
    }
    inv!(
        sum == lru.used_bytes(),
        "used_bytes {} != sum {sum}",
        lru.used_bytes()
    );
    Ok(())
}

/// Live CI invariant oracle checking the real [`ExpertSlruTracker`].
pub fn assert_slru_tracker_invariants(
    tr: &ExpertSlruTracker,
    protected: &[usize],
    at_tick: Option<u64>,
) -> std::result::Result<(), String> {
    let mut seen = HashSet::new();
    for s in 0..tr.cap_slots() {
        if let Some(e) = tr.resident_expert(s) {
            inv!(
                e < tr.num_experts() && seen.insert(e) && tr.slot_of(e) == Some(s),
                "bijection broken at slot {s}"
            );
        }
    }
    inv!(seen.len() <= tr.cap_slots(), "capacity exceeded");
    for e in 0..tr.num_experts() {
        if let Some(s) = tr.slot_of(e) {
            inv!(
                s < tr.cap_slots() && tr.resident_expert(s) == Some(e),
                "bijection broken at expert {e}"
            );
        }
    }
    if let Some(v) = tr.select_victim(protected, None, true, at_tick) {
        inv!(
            !tr.is_slot_loading(v),
            "select_victim chose loading slot {v}"
        );
        inv!(
            at_tick.is_none_or(|t| !tr.is_slot_pinned(v, t)),
            "select_victim chose pinned slot {v}"
        );
        inv!(
            tr.resident_expert(v)
                .is_none_or(|e| !protected.contains(&e)),
            "select_victim chose protected expert"
        );
    }
    Ok(())
}

/// Live CI invariant oracle wrapping the real [`NvmeSparseKvPool`] alongside a byte-exact shadow.
pub struct NvmeSparseKvOracle<'a> {
    pool: &'a NvmeSparseKvPool,
    ground_truth: BTreeMap<usize, Vec<Vec<u8>>>,
}

impl<'a> NvmeSparseKvOracle<'a> {
    #[must_use]
    pub const fn new(pool: &'a NvmeSparseKvPool) -> Self {
        Self {
            pool,
            ground_truth: BTreeMap::new(),
        }
    }

    pub fn append_tokens(
        &mut self,
        layer: usize,
        start_pos: usize,
        tokens: &[Vec<u8>],
    ) -> Result<()> {
        let tok_b = self.pool.format().token_bytes();
        let mut flat = Vec::with_capacity(tokens.len() * tok_b);
        for t in tokens {
            ensure!(t.len() == tok_b, "token len mismatch");
            flat.extend_from_slice(t);
        }
        self.pool.append_tokens(layer, start_pos, &flat)?;
        let e = self.ground_truth.entry(layer).or_default();
        e.truncate(start_pos);
        e.extend(tokens.iter().cloned());
        self.assert_invariants()
    }

    pub fn prefetch_blocks(&self, layer: usize, block_ids: &[u32]) {
        self.pool.prefetch_blocks(layer, block_ids);
    }

    pub fn truncate(&mut self, layer: usize, new_len: usize) -> Result<()> {
        self.pool.truncate(layer, new_len)?;
        if let Some(v) = self.ground_truth.get_mut(&layer) {
            v.truncate(new_len);
        }
        self.assert_invariants()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pool.reset()?;
        for v in self.ground_truth.values_mut() {
            v.clear();
        }
        self.assert_invariants()
    }

    pub fn assert_invariants(&self) -> Result<()> {
        ensure!(
            self.pool.cached_blocks() <= self.pool.capacity_blocks(),
            "cached > capacity"
        );
        let tok_b = self.pool.format().token_bytes();
        for (&layer, exp) in &self.ground_truth {
            ensure!(
                self.pool.layer_len(layer) == exp.len(),
                "layer {layer} len mismatch"
            );
            if exp.is_empty() {
                continue;
            }
            let pos: Vec<u32> = (0..exp.len() as u32).rev().collect();
            let mut got = vec![0u8; pos.len() * tok_b];
            self.pool.gather_tokens(layer, &pos, &mut got)?;
            for (i, &p) in pos.iter().enumerate() {
                ensure!(
                    &got[i * tok_b..(i + 1) * tok_b] == exp[p as usize].as_slice(),
                    "gather mismatch layer {layer} pos {p}"
                );
            }
        }
        Ok(())
    }
}

// 6. Self-Tests (BFS Soundness + Live Oracle Regression Guards)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct BuggyCounter;
    impl StateMachine for BuggyCounter {
        type State = u8;
        type Action = &'static str;
        fn name(&self) -> &'static str {
            "buggy_counter"
        }
        fn initial_states(&self) -> Vec<u8> {
            vec![0]
        }
        fn actions(&self, _: &u8) -> Vec<&'static str> {
            vec!["inc1", "inc2"]
        }
        fn step(&self, s: &u8, a: &&'static str) -> Option<u8> {
            match *a {
                "inc1" => s.checked_add(1),
                "inc2" => s.checked_add(2),
                _ => None,
            }
        }
        fn check_invariants(&self, s: &u8) -> std::result::Result<(), String> {
            inv!(*s < 5, "counter reached {s} >= 5");
            Ok(())
        }
    }

    struct DeadlockMachine;
    impl StateMachine for DeadlockMachine {
        type State = u8;
        type Action = &'static str;
        fn name(&self) -> &'static str {
            "deadlock_machine"
        }
        fn initial_states(&self) -> Vec<u8> {
            vec![0]
        }
        fn actions(&self, s: &u8) -> Vec<&'static str> {
            if *s < 2 { vec!["step"] } else { Vec::new() }
        }
        fn step(&self, s: &u8, _: &&'static str) -> Option<u8> {
            Some(*s + 1)
        }
        fn check_invariants(&self, _: &u8) -> std::result::Result<(), String> {
            Ok(())
        }
        fn is_terminal_allowed(&self, _: &u8) -> bool {
            false
        }
    }

    #[test]
    fn bfs_finds_provably_shortest_counterexample_and_deadlocks() {
        let ce = run_bounded_bfs(&BuggyCounter, ModelCheckConfig::default()).unwrap_err();
        assert_eq!(ce.trace.len(), 3, "expected shortest trace len 3:\n{ce}");
        assert!(ce.violation.contains("counter reached"));

        let dl = run_bounded_bfs(&DeadlockMachine, ModelCheckConfig::default()).unwrap_err();
        assert_eq!(dl.trace.len(), 2);
        assert!(dl.violation.contains("deadlock"));
    }

    #[test]
    fn slru_tracker_oracle_regression_tick0_and_bijection() {
        let (mut tr, _) = ExpertSlruTracker::new_prewarmed(5, 2, None);
        assert_eq!(tr.tick(), 0);
        assert_eq!(tr.pinned_slot_count(0), 0);
        assert!(tr.select_victim(&[], None, true, Some(0)).is_some());
        assert_slru_tracker_invariants(&tr, &[], Some(0)).unwrap();

        tr.install_expert(1, 0, false, false, false);
        assert_eq!(tr.slot_of(0), Some(1));
        assert_eq!(tr.resident_expert(0), None);
        assert_slru_tracker_invariants(&tr, &[], Some(0)).unwrap();
    }
}
