//! Exhaustive bounded-BFS control-plane model checking & live CI invariant oracles for
//! Siphon's 4 highest-risk multi-actor control-plane protocols.
//!
//! Runs in `< 3 s` in release mode with zero external dependencies and zero model checkpoints.

use std::{
    collections::{HashMap, HashSet},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use siphon::{DecoderArchSpec, SamplingParams, StateRecoverability};
use siphon_runtime::{
    ActivationWireFormat, LocalChannelTransport, NvmeKvBlockFormat, NvmeSparseKvConfig,
    NvmeSparseKvPool, StageRange, TcpStageTransport,
    control_plane_invariants::{
        ContinuousBatchKvModel, ModelCheckConfig, MoeSlruPrefetchModel, NvmeSparseKvModel,
        NvmeSparseKvOracle, PipelineHandoffModel, assert_kv_pool_invariants,
        assert_prefix_lru_invariants, assert_slru_tracker_invariants, run_bounded_bfs,
    },
    decoder_engine::{
        DecoderBackend, DecoderKvAddressing, OwnedKvAddressing, StageForwardInput,
        StageForwardOutput, StageInput, StageTransport as _, serve_tcp_stage_worker_forever,
    },
    dsv41::{
        Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41ModelWeights, Dsv41Stage0Client,
        Dsv41Stage0Server, Dsv41WireFormat,
    },
    kv_pool::{
        PrefixReusePlan, PrefixSnapshot, PrefixSnapshotLru, SharedKvSpanPool, SwaPrefixSnapshot,
    },
    moe_cache::{ExpertSlruTracker, FREQ_DECAY_TICK_MASK},
    spec_session::{
        DraftLogits, DraftProposal, DraftSource, Drafter, LookupDrafter, SpecSession, TreeBranch,
        VerifyOutput, VerifyPolicy, VerifyTarget,
    },
};

// ===========================================================================
// Protocol 1: Continuous Batching + Prefix-Cache Snapshot + Spec Rollback
// ===========================================================================

#[test]
fn protocol1_bfs_model_check_continuous_batch_kv_prefix_spec() {
    let t0 = Instant::now();
    let model = ContinuousBatchKvModel {
        num_slots: 2,
        capacity: 7,
        swa_window: 2,
        max_snaps: 2,
    };
    let cfg = ModelCheckConfig {
        max_states: 20_000,
        max_depth: 10,
        check_deadlocks: true,
    };
    let report = run_bounded_bfs(&model, cfg).unwrap_or_else(|ce| panic!("{ce}"));
    eprintln!(
        "{} ({:.1} ms)",
        report.format_summary(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert!(report.states_explored >= 1_000);
    assert!(report.transitions_checked >= 5_000);
}

#[derive(Debug, Clone)]
struct TestSnap {
    key: Vec<u32>,
    bytes: usize,
    payload: Vec<u8>,
}

impl PrefixSnapshot for TestSnap {
    fn key(&self) -> &[u32] {
        &self.key
    }
    fn byte_size(&self) -> usize {
        self.bytes
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end live invariant oracle exercising SharedKvSpanPool snapshots, negative control, cancel, and 1,000-step adversarial interleaving"
)]
fn protocol1_live_oracle_shared_kv_pool_snapshots_cancel_and_negative_control() {
    let cap = 256usize;
    let swa_window = 32usize;
    let mut pool = SharedKvSpanPool::new(4, cap);
    let mut cells = vec![0u32; cap];
    assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();

    let save_swa_snap = |pool: &mut SharedKvSpanPool, slot: usize| {
        let mut snap = pool.slots[slot].acquire_snapshot_buffer(1, 16, &[], &[]);
        snap.tokens.clear();
        snap.tokens.extend_from_slice(&pool.slots[slot].live_tokens);
        // Stamp immutable snapshot payload with deterministic digest of `tokens`.
        let digest = snap
            .tokens
            .iter()
            .fold(0x5Au8, |acc, &t| acc.wrapping_add((t & 0xFF) as u8));
        snap.swa_k[0].fill(digest);
        snap.swa_v[0].fill(digest ^ 0xA5);
        pool.slots[slot].swa_snaps.insert(snap);
    };

    let prefill_with_cells = |pool: &mut SharedKvSpanPool,
                              cells: &mut [u32],
                              slot: usize,
                              prompt: &[u32],
                              stop_early_at: Option<usize>|
     -> Result<usize> {
        let plan = pool.plan_prefix_reuse(slot, prompt, swa_window);
        let preserved = pool.reserve_slot_global_span(slot, prompt.len(), plan.len())?;
        let reused = if preserved {
            match plan {
                PrefixReusePlan::Live(n) => n,
                PrefixReusePlan::RestoreSnapshot { idx, len } => {
                    pool.slots[slot].swa_snaps.touch(idx);
                    // Verify snapshot immutability & exact key match (negative-control guard).
                    let snap = pool.slots[slot].swa_snaps.get(idx);
                    assert_eq!(snap.tokens.as_slice(), &prompt[..len]);
                    let digest = snap
                        .tokens
                        .iter()
                        .fold(0x5Au8, |acc, &t| acc.wrapping_add((t & 0xFF) as u8));
                    assert!(snap.swa_k[0].iter().all(|&b| b == digest));
                    assert!(snap.swa_v[0].iter().all(|&b| b == (digest ^ 0xA5)));
                    len
                }
                PrefixReusePlan::Reset => 0,
            }
        } else {
            0
        };
        let st = &mut pool.slots[slot];
        st.pos = reused;
        st.live_tokens.truncate(reused);
        let base = st.global_base;
        assert_eq!(&cells[base..base + reused], &prompt[..reused]);
        let target_end = stop_early_at
            .unwrap_or(prompt.len())
            .max(reused)
            .min(prompt.len());
        for &tok in &prompt[reused..target_end] {
            let st = &mut pool.slots[slot];
            cells[st.global_base + st.pos] = tok;
            st.pos += 1;
            st.live_tokens.push(tok);
        }
        assert_kv_pool_invariants(pool, Some(cells)).map_err(anyhow::Error::msg)?;
        Ok(reused)
    };

    // 1. Slot 0 prefills 48 tokens (> swa_window=32), saves snapshot at 40, finishes 48, releases.
    let conv_a: Vec<u32> = (1000..1048).collect();
    prefill_with_cells(&mut pool, &mut cells, 0, &conv_a, Some(40)).unwrap();
    save_swa_snap(&mut pool, 0);
    for &tok in &conv_a[40..] {
        let st = &mut pool.slots[0];
        cells[st.global_base + st.pos] = tok;
        st.pos += 1;
        st.live_tokens.push(tok);
    }
    assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();
    pool.release(0);

    // 2. Negative control: unrelated family B on slot 0 MUST NOT match conv_a's snapshot.
    let conv_b: Vec<u32> = (9000..9048).collect();
    assert_eq!(
        pool.plan_prefix_reuse(0, &conv_b, swa_window),
        PrefixReusePlan::Reset
    );

    // 3. Turn 2 of conv_a diverges at token 42 (> swa_window): MUST restore snapshot at len=40.
    let mut conv_a_turn2 = conv_a[..42].to_vec();
    conv_a_turn2.extend(2000..2010);
    assert!(matches!(
        pool.plan_prefix_reuse(0, &conv_a_turn2, swa_window),
        PrefixReusePlan::RestoreSnapshot { len: 40, .. }
    ));
    let reused = prefill_with_cells(&mut pool, &mut cells, 0, &conv_a_turn2, None).unwrap();
    assert_eq!(reused, 40);

    // 4. Mid-prefill cancel on slot 1 + concurrent decode growth on slot 0 + slot 2 admission.
    prefill_with_cells(&mut pool, &mut cells, 1, &conv_b, Some(20)).unwrap();
    pool.release(1); // cancel mid-prefill (pos=20 < prompt_len=48)
    assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();

    // Slot 2 admits family C concurrently while slot 0 decodes & rolls back speculatively.
    let conv_c: Vec<u32> = (5000..5060).collect();
    prefill_with_cells(&mut pool, &mut cells, 2, &conv_c, None).unwrap();

    // Speculative advance(k=6); rollback(k=6) equivalence on slot 0.
    let pre_pos = pool.slots[0].pos;
    let pre_live = pool.slots[0].live_tokens.clone();
    pool.ensure_slot_growth(0, 6).unwrap();
    for d in 0..6u32 {
        let st = &mut pool.slots[0];
        cells[st.global_base + st.pos] = 77_000 + d;
        st.pos += 1;
        st.live_tokens.push(77_000 + d);
    }
    assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();
    pool.slots[0].pos = pre_pos;
    pool.slots[0].live_tokens.truncate(pre_pos);
    assert_eq!(pool.slots[0].live_tokens, pre_live);
    assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();

    // Adversarial deterministic interleaving across all 4 slots (1,000 steps).
    let mut rng = 0x51F0_1234_ABCD_EF01u64;
    let mut next_rand = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 33) as usize
    };
    let mut next_tok = 100_000u32;
    for _ in 0..1_000 {
        let slot = next_rand() % 4;
        if pool.slots[slot].active {
            match next_rand() % 5 {
                0 => {
                    if pool.ensure_slot_growth(slot, 1).is_ok() {
                        next_tok += 1;
                        let st = &mut pool.slots[slot];
                        cells[st.global_base + st.pos] = next_tok;
                        st.pos += 1;
                        st.live_tokens.push(next_tok);
                    }
                }
                1 => save_swa_snap(&mut pool, slot),
                2 => {
                    // Speculative draft + partial/full rollback.
                    let k = (next_rand() % 4) + 1;
                    let accept = next_rand() % (k + 1);
                    if pool.ensure_slot_growth(slot, k).is_ok() {
                        let pre = pool.slots[slot].pos;
                        for _ in 0..k {
                            next_tok += 1;
                            let st = &mut pool.slots[slot];
                            cells[st.global_base + st.pos] = next_tok;
                            st.pos += 1;
                            st.live_tokens.push(next_tok);
                        }
                        pool.slots[slot].pos = pre + accept;
                        pool.slots[slot].live_tokens.truncate(pre + accept);
                    }
                }
                _ => pool.release(slot),
            }
        } else {
            let len = (next_rand() % 48) + 4;
            let fam = (next_rand() % 3) as u32;
            let prompt: Vec<u32> = (0..len as u32).map(|i| fam * 1000 + i).collect();
            if pool.can_admit_slot(slot, prompt.len()) {
                let stop_early = (next_rand() % 4 == 0).then(|| (len / 2).max(1));
                let _ = prefill_with_cells(&mut pool, &mut cells, slot, &prompt, stop_early);
            }
        }
        assert_kv_pool_invariants(&pool, Some(&cells)).unwrap();
    }

    // Standalone PrefixSnapshotLru accounting stress check.
    let mut lru = PrefixSnapshotLru::new(4, 200, Duration::ZERO, StateRecoverability::SnapshotOnly);
    for i in 0..32u32 {
        lru.insert(TestSnap {
            key: vec![i, i + 1, i + 2],
            bytes: 40 + ((i as usize % 3) * 20),
            payload: vec![i as u8; 8],
        });
        assert_prefix_lru_invariants(&lru, 4, 200).unwrap();
    }
    let _ = lru.retain(|s| s.payload[0] % 2 == 0);
    assert_prefix_lru_invariants(&lru, 4, 200).unwrap();
    while lru.pop_lru().is_some() {
        assert_prefix_lru_invariants(&lru, 4, 200).unwrap();
    }
    assert_eq!(lru.used_bytes(), 0);
}

/// Deterministic target verifying `SpecSession` strict rollback equivalence and exact parity.
struct RollbackOracleTarget {
    vocab: usize,
    kv_history: Vec<u32>,
    rollbacks: usize,
}

impl RollbackOracleTarget {
    const fn new(vocab: usize) -> Self {
        Self {
            vocab,
            kv_history: Vec::new(),
            rollbacks: 0,
        }
    }

    fn next_token_for_history(hist: &[u32], vocab: usize) -> u32 {
        let n = hist.len();
        let a = hist.last().copied().unwrap_or(0);
        let b = hist.get(n.saturating_sub(2)).copied().unwrap_or(0);
        // Periodic + history-sensitive rule so LookupDrafter & 2-branch tree both fire often.
        ((a.wrapping_mul(3).wrapping_add(b).wrapping_add(1)) as usize % vocab) as u32
    }

    fn logits_for(&self, tok: u32) -> Vec<f32> {
        let mut row = vec![-8.0f32; self.vocab];
        row[tok as usize] = 10.0;
        row
    }
}

impl VerifyTarget for RollbackOracleTarget {
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn current_pos(&self) -> usize {
        self.kv_history.len()
    }
    fn reset_target(&mut self) -> Result<()> {
        self.kv_history.clear();
        Ok(())
    }
    fn prefill_target(
        &mut self,
        prompt: &[u32],
        _sampling: &SamplingParams,
        _rng: &mut u64,
    ) -> Result<u32> {
        self.kv_history.clear();
        self.kv_history.extend_from_slice(prompt);
        Ok(Self::next_token_for_history(&self.kv_history, self.vocab))
    }
    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        greedy: bool,
    ) -> Result<VerifyOutput> {
        ensure!(self.kv_history.len() == start_pos, "start_pos drift");
        self.kv_history.push(token);
        let pred = Self::next_token_for_history(&self.kv_history, self.vocab);
        Ok(if greedy {
            VerifyOutput::from_argmax(vec![pred], self.vocab)
        } else {
            VerifyOutput::from_logits(self.logits_for(pred), self.vocab)
        })
    }
    fn forward_verify(
        &mut self,
        verify_tokens: &[u32],
        start_pos: usize,
        want_logits: bool,
        _single_pass_tree_slot: Option<usize>,
        _pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput> {
        ensure!(self.kv_history.len() == start_pos, "verify start_pos drift");
        let mut argmax = Vec::with_capacity(verify_tokens.len());
        let mut logits = Vec::new();
        for &tok in verify_tokens {
            self.kv_history.push(tok);
            let pred = Self::next_token_for_history(&self.kv_history, self.vocab);
            argmax.push(pred);
            if want_logits {
                logits.extend_from_slice(&self.logits_for(pred));
            }
        }
        Ok(if want_logits {
            VerifyOutput::from_logits(logits, self.vocab)
        } else {
            VerifyOutput::from_argmax(argmax, self.vocab)
        })
    }
    fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
        ensure!(new_pos <= self.kv_history.len(), "rollback beyond pos");
        if new_pos < self.kv_history.len() {
            self.rollbacks += 1;
        }
        self.kv_history.truncate(new_pos);
        Ok(())
    }
}

struct AdversarialTreeDrafter {
    vocab: usize,
    round: usize,
}

impl Drafter<RollbackOracleTarget> for AdversarialTreeDrafter {
    fn reset(&mut self) -> Result<()> {
        self.round = 0;
        Ok(())
    }
    fn propose(
        &mut self,
        target: &mut RollbackOracleTarget,
        anchor_tok: u32,
        _start_pos: usize,
        max_remaining: usize,
        _sampling: &SamplingParams,
        _verify_policy: VerifyPolicy,
        _rng: &mut u64,
    ) -> Result<DraftProposal> {
        self.round += 1;
        let k = max_remaining.saturating_sub(1).min(4);
        if k == 0 {
            return Ok(DraftProposal::empty());
        }
        // Deliberately inject wrong draft tokens on alternating slots with an accurate 2-branch
        // alternate token to force BOTH partial rollbacks and 2-pass tree-branch rollbacks!
        let mut sim_hist = target.kv_history.clone();
        sim_hist.push(anchor_tok);
        let true0 = RollbackOracleTarget::next_token_for_history(&sim_hist, self.vocab);
        let mut tokens = Vec::with_capacity(k);
        let wrong0 = (true0 + 1) % (self.vocab as u32);
        tokens.push(if self.round.is_multiple_of(2) {
            true0
        } else {
            wrong0
        });
        for i in 1..k {
            tokens.push(((anchor_tok as usize + i + self.round) % self.vocab) as u32);
        }
        let tree_branch = (self.round % 2 == 1).then_some(TreeBranch {
            slot: 0,
            alt_token: true0,
        });
        Ok(DraftProposal {
            tokens,
            source: DraftSource::Custom("adversarial_tree"),
            logits: DraftLogits::None,
            tree_branch,
            top1_probs: vec![0.5; k],
            tile_cap: 4,
            pipespec_pred_b: None,
            is_lookup_burst: false,
        })
    }
}

#[test]
fn protocol1_live_oracle_spec_session_rollback_equivalence() {
    let vocab = 19usize;
    let prompt = [1u32, 4, 13, 2, 10, 1, 4, 13, 2, 10];
    let n_gen = 40usize;

    // 1. Plain 1-token reference.
    let mut ref_target = RollbackOracleTarget::new(vocab);
    let mut rng = 42u64;
    let mut expected = Vec::with_capacity(n_gen);
    let first = ref_target
        .prefill_target(&prompt, &SamplingParams::GREEDY, &mut rng)
        .unwrap();
    expected.push(first);
    while expected.len() < n_gen {
        let anchor = *expected.last().unwrap();
        let pos = ref_target.current_pos();
        let out = ref_target.forward_single(anchor, pos, true).unwrap();
        expected.push(
            out.sample_row(0, &SamplingParams::GREEDY, &mut rng)
                .unwrap(),
        );
    }

    // 2. LookupDrafter SpecSession: must match bit-for-bit with zero KV history drift.
    let mut lookup_sess = SpecSession::new(
        RollbackOracleTarget::new(vocab),
        LookupDrafter::new(true, true),
    );
    let got_lookup = lookup_sess.generate(&prompt, n_gen).unwrap();
    assert_eq!(got_lookup, expected);
    assert_eq!(lookup_sess.target.kv_history, ref_target.kv_history);

    // 3. Adversarial 2-branch tree drafter forcing heavy rollbacks + tree hits.
    let mut tree_sess = SpecSession::new(
        RollbackOracleTarget::new(vocab),
        AdversarialTreeDrafter { vocab, round: 0 },
    );
    let got_tree = tree_sess.generate(&prompt, n_gen).unwrap();
    assert_eq!(got_tree, expected);
    assert_eq!(tree_sess.target.kv_history, ref_target.kv_history);
    assert!(tree_sess.target.rollbacks > 0, "expected real rollbacks");
    assert!(
        tree_sess.stats().tree_hits > 0,
        "expected 2-branch tree hits"
    );
}

// ===========================================================================
// Protocol 2: Hybrid GPU-CPU MoE SLRU Eviction + Async Prefetch + Pinning
// ===========================================================================

#[test]
fn protocol2_bfs_model_check_moe_slru_eviction_async_prefetch_pinning() {
    let t0 = Instant::now();
    let model = MoeSlruPrefetchModel {
        num_experts: 5,
        cap_slots: 3,
    };
    let cfg = ModelCheckConfig {
        max_states: 25_000,
        max_depth: 12,
        check_deadlocks: true,
    };
    let report = run_bounded_bfs(&model, cfg).unwrap_or_else(|ce| panic!("{ce}"));
    eprintln!(
        "{} ({:.1} ms)",
        report.format_summary(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert!(report.states_explored >= 1_000);
    assert!(report.transitions_checked >= 5_000);
}

#[test]
fn protocol2_live_oracle_expert_slru_tracker_and_regressions() {
    // Regression 1 (Bug A): tick-0 unpinned prewarmed slots must be evictable even when
    // `skip_pinned_at = Some(tracker.tick())` (which is `Some(0)` right after init).
    let (mut tracker, selected) = ExpertSlruTracker::new_prewarmed(12, 4, Some(&[7, 3, 11, 2]));
    assert_eq!(selected, vec![7, 3, 11, 2]);
    assert_eq!(tracker.tick(), 0);
    assert_eq!(tracker.pinned_slot_count(0), 0);
    assert!(
        tracker.select_victim(&[], None, true, Some(0)).is_some(),
        "tick-0 unpinned slot must be selectable for prefetch"
    );
    assert_slru_tracker_invariants(&tracker, &[], Some(0)).unwrap();

    // Regression 2 (Bug B): installing an already-resident expert into another slot or overwriting
    // an occupied slot preserves the 1-to-1 residency bijection.
    tracker.install_expert(0, 3, false, false, false);
    assert_eq!(tracker.slot_of(3), Some(0));
    assert_eq!(tracker.resident_expert(1), None);
    assert_eq!(tracker.slot_of(7), None);
    assert_slru_tracker_invariants(&tracker, &[], Some(0)).unwrap();

    // Adversarial multi-step schedule across 600 ticks (crossing 512-tick TinyLFU decay!)
    // interleaving demand steps (top_k = 3 in 4-slot slab), pinning, async prefetch, queue-full
    // rollback, and simulated I/O error rollback.
    let mut rng = 0xBEEF_CAFE_0123_4567u64;
    let mut next_rand = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 33) as usize
    };
    let mut decay_observed = false;
    for step in 0..600usize {
        let ep = tracker.advance_tick(true);
        if (ep & FREQ_DECAY_TICK_MASK) == 0 {
            decay_observed = true;
        }
        // Pick 3 unique experts for this step (top_k = 3 <= cap_slots = 4).
        let mut req = Vec::with_capacity(3);
        while req.len() < 3 {
            let e = next_rand() % 12;
            if !req.contains(&e) {
                req.push(e);
            }
        }
        // Pass 1: pin all hits.
        let mut misses = Vec::new();
        for &e in &req {
            if let Some(s) = tracker.slot_of(e) {
                let _ = tracker.touch_hit(s, e, true, true, true);
            } else {
                misses.push(e);
            }
        }
        // Pass 2: evict unpinned victims for misses; simulate occasional I/O failure rollback.
        let mut loaded_slots = Vec::new();
        for e in misses {
            let v = tracker
                .select_victim(&req, None, true, Some(ep))
                .expect("cap_slots=4 >= top_k=3 always has a free/unpinned victim");
            assert!(!tracker.is_slot_pinned(v, ep));
            let _ = tracker.reserve_victim(v);
            tracker.install_expert(v, e, false, true, true);
            loaded_slots.push((v, e));
            assert_slru_tracker_invariants(&tracker, &req, Some(ep)).unwrap();
        }
        // Complete demand loads (inject I/O error on 1 in 25 steps and verify clean rollback).
        for (s, e) in loaded_slots {
            if step % 25 == 7 {
                tracker.rollback_loading_slot(s, e);
                assert_eq!(tracker.slot_of(e), None);
                assert_eq!(tracker.resident_expert(s), None);
            } else {
                tracker.set_slot_loading(s, false);
            }
        }
        // Launch lookahead prefetch into remaining unpinned slot; verify it never touches pinned!
        let pf_exp = next_rand() % 12;
        if tracker.slot_of(pf_exp).is_none()
            && let Some(v) = tracker.select_victim(&[], None, true, Some(ep))
        {
            assert!(!tracker.is_slot_pinned(v, ep));
            let _ = tracker.reserve_victim(v);
            tracker.install_expert(v, pf_exp, true, true, false);
            if step % 3 == 0 {
                // Queue full / I/O error rollback.
                tracker.rollback_loading_slot(v, pf_exp);
            } else {
                // Verify `touch_recency` preserves prefetch flag while DMA is pending!
                tracker.touch_recency(v, pf_exp);
                tracker.set_slot_loading(v, false);
                assert!(
                    tracker.touch_hit(v, pf_exp, true, false, false),
                    "touch_recency must preserve slot_prefetched_unused flag"
                );
            }
        }
        assert_slru_tracker_invariants(&tracker, &req, Some(ep)).unwrap();
    }
    assert!(decay_observed, "expected >=1 TinyLFU 512-tick decay epoch");
    // After advancing one tick without pinning, active pin count at current tick is strictly 0.
    let final_tick = tracker.advance_tick(true);
    assert_eq!(tracker.pinned_slot_count(final_tick), 0);
}

/// Regression test for Bug C on macOS: failed I/O inside `MetalLayerExpertSlruCache` MUST roll
/// back the failed slot reservation so a subsequent step NEVER treats corrupted memory as a hit!
#[cfg(target_os = "macos")]
#[test]
fn protocol2_live_oracle_metal_slru_io_error_rollback_regression() {
    use siphon_runtime::{
        metal::device::MetalDevice,
        moe_cache::metal::{
            MetalExpertSlruPool, MetalLayerExpertSlruCache, MetalProjBacking, MetalProjTarget,
        },
    };
    use std::fs::File;

    let Ok(dev) = MetalDevice::system_default() else {
        return; // Headless macOS VM without Metal GPU
    };
    let tmp = std::env::temp_dir().join(format!("siphon_metal_slru_io_err_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    // Create a truncated 16-byte shard file: expert 0 (offset 0..16) succeeds, expert 1 (16..32)
    // fails with UnexpectedEof!
    let shard_path = tmp.join("truncated.bin");
    std::fs::write(&shard_path, vec![0xABu8; 16]).unwrap();
    let file = Arc::new(File::open(&shard_path).unwrap());

    let make_target = || -> MetalProjTarget {
        let codes_buf = Arc::new(dev.alloc_buffer(2 * 16).unwrap());
        let scales_buf = Arc::new(dev.alloc_buffer(2 * 4).unwrap());
        let backing = MetalProjBacking::Disk {
            codes_file: Arc::clone(&file),
            codes_base_off: 0,
            codes_stride: 16,
            scales_file: Arc::clone(&file),
            scales_base_off: 0,
            scales_stride: 4,
            gs2_file: None,
            gs2_base_off: 0,
            gs2_stride: 0,
        };
        MetalProjTarget::new(backing, codes_buf, 16, scales_buf, 4, None)
    };

    let pool = Arc::new(MetalExpertSlruPool::new(2));
    let cache = MetalLayerExpertSlruCache::new(
        0,
        2,
        2,
        true,
        Arc::clone(&pool),
        make_target(),
        make_target(),
        make_target(),
    );

    // 1. Expert 0 succeeds cleanly.
    let mut ids = [0u32];
    cache.resolve_and_remap_topk_ids(&mut ids, None).unwrap();
    assert_eq!(ids[0], 0);

    // 2. Expert 1 fails I/O (truncated shard).
    let mut bad_ids = [1u32];
    assert!(
        cache
            .resolve_and_remap_topk_ids(&mut bad_ids, None)
            .is_err(),
        "truncated expert 1 read must return Err"
    );

    // 3. CRITICAL REGRESSION CHECK (Bug C): a SECOND request for expert 1 MUST STILL return Err
    //    (before our fix, the failed slot remained resident with loading=false and silently hit!).
    let mut retry_ids = [1u32];
    assert!(
        cache
            .resolve_and_remap_topk_ids(&mut retry_ids, None)
            .is_err(),
        "failed-IO expert 1 must NOT become a silent cache hit on retry!"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ===========================================================================
// Protocol 3: NVMe Sparse KV 64-Way Striped LRU + Lookahead + Rollback
// ===========================================================================

#[test]
fn protocol3_bfs_model_check_nvme_sparse_kv_striped_lru_prefetch_rollback() {
    let t0 = Instant::now();
    let model = NvmeSparseKvModel {
        block_tokens: 2,
        num_stripes: 2,
        stripe_cap: 1,
        max_tokens: 6,
    };
    let cfg = ModelCheckConfig {
        max_states: 25_000,
        max_depth: 12,
        check_deadlocks: true,
    };
    let report = run_bounded_bfs(&model, cfg).unwrap_or_else(|ce| panic!("{ce}"));
    eprintln!(
        "{} ({:.1} ms)",
        report.format_summary(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert!(report.states_explored >= 1_000);
    assert!(report.transitions_checked >= 5_000);
}

#[test]
fn protocol3_live_oracle_nvme_sparse_kv_tight_and_64way_striped() {
    let fmt = NvmeKvBlockFormat::Fp8E4m3 { head_dim: 64 }; // 64 B/tok; 4 tok/blk = 256 B payload
    let tok_b = fmt.token_bytes();
    let make_tok = |layer: usize, seed: u32| -> Vec<u8> {
        (0..tok_b)
            .map(|i| ((layer as u32 * 31 + seed * 17 + i as u32) & 0xFF) as u8)
            .collect()
    };

    // Case A: Tight 2-block RAM budget (forces aggressive LRU eviction on every flush) +
    // cross-block speculative rollback + lookahead prefetch + overwrite-append + reset.
    let dir_a =
        std::env::temp_dir().join(format!("siphon_nvme_oracle_tight_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir_a);
    let mut cfg_a = NvmeSparseKvConfig::new(&dir_a, fmt);
    cfg_a.block_tokens = 4;
    cfg_a.ram_lru_budget_bytes = 2 * cfg_a.payload_block_bytes(); // capacity_blocks = 2
    cfg_a.io_workers = 2;

    let pool_a = NvmeSparseKvPool::open(cfg_a).unwrap();
    assert_eq!(pool_a.capacity_blocks(), 2);
    let mut oracle_a = NvmeSparseKvOracle::new(&pool_a);

    // Append 19 tokens across layers 0 & 1 (4 flushed blocks + 3 tail tokens).
    for layer in [0usize, 1] {
        let toks: Vec<Vec<u8>> = (0..19u32).map(|i| make_tok(layer, i)).collect();
        oracle_a.append_tokens(layer, 0, &toks).unwrap();
    }
    // Prefetch cold blocks 0..4, then IMMEDIATELY truncate across block boundary (19 -> 6,
    // leaving 1 flushed block + 2 partial tail tokens reloaded from disk/LRU) while prefetch races!
    oracle_a.prefetch_blocks(0, &[0, 1, 2, 3]);
    oracle_a.truncate(0, 6).unwrap();
    // Overwrite-append at start_pos=3 (< 6) with brand-new token bytes!
    let repl: Vec<Vec<u8>> = (100..111u32).map(|i| make_tok(0, i)).collect();
    oracle_a.append_tokens(0, 3, &repl).unwrap();
    // Truncate to exact block boundary (14 -> 8) and down to 1, then reset.
    oracle_a.prefetch_blocks(0, &[0, 1, 2]);
    oracle_a.truncate(0, 8).unwrap();
    oracle_a.truncate(0, 1).unwrap();
    oracle_a.reset().unwrap();
    assert_eq!(pool_a.cached_blocks(), 0);
    drop(pool_a);
    let _ = std::fs::remove_dir_all(&dir_a);

    // Case B: Full 64-way striped LRU (`capacity_blocks = 80 >= 64`) under adversarial multi-block
    // append, lookahead prefetch, speculative truncate, and out-of-order gather.
    let dir_b =
        std::env::temp_dir().join(format!("siphon_nvme_oracle_64way_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir_b);
    let mut cfg_b = NvmeSparseKvConfig::new(&dir_b, fmt);
    cfg_b.block_tokens = 4;
    cfg_b.ram_lru_budget_bytes = 80 * cfg_b.payload_block_bytes(); // activates 64-way striping
    cfg_b.io_workers = 4;

    let pool_b = NvmeSparseKvPool::open(cfg_b).unwrap();
    assert_eq!(pool_b.capacity_blocks(), 80);
    let mut oracle_b = NvmeSparseKvOracle::new(&pool_b);

    // Write 120 blocks (480 tokens) > 80-block cache so every stripe experiences eviction!
    let toks: Vec<Vec<u8>> = (0..480u32).map(|i| make_tok(0, i)).collect();
    oracle_b.append_tokens(0, 0, &toks).unwrap();
    let cold_ids: Vec<u32> = (0..64u32).collect();
    oracle_b.prefetch_blocks(0, &cold_ids);
    pool_b.wait_prefetch();
    oracle_b.assert_invariants().unwrap();
    // Speculative rollback across 60 blocks (480 -> 243 -> 240 -> re-append 50).
    oracle_b.prefetch_blocks(0, &[70, 80, 90, 100, 110]);
    oracle_b.truncate(0, 243).unwrap();
    oracle_b.truncate(0, 240).unwrap();
    let new_toks: Vec<Vec<u8>> = (5000..5050u32).map(|i| make_tok(0, i)).collect();
    oracle_b.append_tokens(0, 240, &new_toks).unwrap();
    let stats = pool_b.stats();
    assert!(stats.bytes_written > 0 && stats.nvme_reads > 0);
    drop(pool_b);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// ===========================================================================
// Protocol 4: Multi-Node LAN PP Stage Handoff + Cancellation / Disconnect
// ===========================================================================

#[test]
fn protocol4_bfs_model_check_lan_pp_stage_handoff_cancel_disconnect() {
    let t0 = Instant::now();
    let model = PipelineHandoffModel {
        max_seq: 4,
        max_snaps: 2,
    };
    let cfg = ModelCheckConfig {
        max_states: 25_000,
        max_depth: 12,
        check_deadlocks: true,
    };
    let report = run_bounded_bfs(&model, cfg).unwrap_or_else(|ce| panic!("{ce}"));
    eprintln!(
        "{} ({:.1} ms)",
        report.format_summary(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert!(report.states_explored >= 1_000);
    assert!(report.transitions_checked >= 5_000);
}

/// Live oracle driving the REAL `Dsv41Stage0Server` + `PipelinedStage0Client` over loopback TCP
/// through `PipeSpec` hit, miss, double-rollback, and abrupt mid-prefetch disconnect + reconnect.
#[test]
fn protocol4_live_oracle_dsv41_pp_net_disconnect_and_pipespec_recovery() {
    let cfg = Dsv41Config::synthetic_small();
    let full = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9123));
    let s0_weights = Arc::new(full.slice_stage(0, 4).unwrap());
    let server_engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&s0_weights)).unwrap());
    let ref_engine = Arc::new(Dsv41CpuEngine::new(s0_weights).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server_thread = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cpu(server_engine).unwrap();
        server.serve_forever(&listener).unwrap();
        server.pipespec_stats()
    });

    // Session 1: forward 4 tokens, submit an unconsumed PipeSpec prefetch, then ABRUPTLY DROP
    // the TCP client (simulating coordinator crash / mid-flight request cancellation!).
    {
        let mut c1 = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).unwrap();
        let _ = c1.forward_tokens(&[3, 5, 7, 11], 0, true).unwrap();
        c1.submit_spec_prefetch(&[13, 17, 19], 4, true).unwrap();
        // Drop `c1` without `shutdown()` or consuming the prefetch!
    }

    // Session 2: reconnect to the SAME `serve_forever` worker!
    // Worker MUST have rolled back Session 1's unconsumed prefetch (seq_len == 4, NOT 7).
    let mut c2 = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).unwrap();
    let info = c2.ping().unwrap();
    assert_eq!(
        info.seq_len, 4,
        "abrupt disconnect must roll back unconsumed PipeSpec prefetch"
    );
    // Reset for fresh Session 2 request and verify bit-exact parity vs local reference engine.
    c2.reset().unwrap();
    let mut ref_state = ref_engine.new_state().unwrap();
    let opts = Dsv41CaptureOpts {
        record_rollback_snapshot: true,
        ..Dsv41CaptureOpts::default()
    };
    let b0 = c2.forward_tokens(&[2, 4, 6], 0, true).unwrap();
    let b0_ref = ref_engine
        .forward_stage(&mut ref_state, Some(&[2, 4, 6]), None, 0, &opts)
        .unwrap()
        .boundary;
    assert_eq!(b0.h, b0_ref.h);

    // PipeSpec double-rollback miss: prefetch assumes 3 tokens accepted (pos=3), actual rolls back to 2.
    c2.submit_spec_prefetch(&[8, 10], 3, true).unwrap();
    let (b1, hit1) = c2.consume_or_forward_tokens(&[9, 11], 2, true).unwrap();
    assert!(!hit1);
    ref_state.rollback_to(2).unwrap();
    let b1_ref = ref_engine
        .forward_stage(&mut ref_state, Some(&[9, 11]), None, 2, &opts)
        .unwrap()
        .boundary;
    assert_eq!(b1.h, b1_ref.h);

    c2.shutdown().unwrap();
    let stats = server_thread.join().unwrap();
    assert!(stats.prefetches_submitted >= 2);
}

/// Lightweight mock `DecoderBackend` driving REAL `serve_tcp_stage_worker_forever`,
/// `TcpStageTransport`, and `LocalChannelTransport` to verify Bug F (session cleanup on abrupt
/// disconnect, zero stale snapshots, and clean `on_slot_reset`).
struct MockStageBackend {
    spec: DecoderArchSpec,
    stage: StageRange,
    resets: Arc<AtomicUsize>,
    slot_tag: HashMap<usize, u8>,
    last_argmax: Vec<u32>,
}

impl MockStageBackend {
    fn new(stage: StageRange, resets: Arc<AtomicUsize>) -> Self {
        let cfg = r#"{
            "model_type": "llama",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 16,
            "rms_norm_eps": 1e-5
        }"#;
        let spec = DecoderArchSpec::from_hf_config_str(cfg).unwrap();
        Self {
            spec,
            stage,
            resets,
            slot_tag: HashMap::new(),
            last_argmax: Vec::new(),
        }
    }
}

impl DecoderBackend for MockStageBackend {
    type VisionSpan = ();
    fn backend_name(&self) -> &'static str {
        "mock_pp_stage"
    }
    fn device_name(&self) -> String {
        "mock".to_owned()
    }
    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }
    fn total_weight_bytes(&self) -> usize {
        1024
    }
    fn max_batch_limit(&self) -> usize {
        4
    }
    fn stage_range(&self) -> StageRange {
        self.stage
    }
    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        (1, 8)
    }
    fn on_slot_reset(&mut self, slot: usize) {
        self.slot_tag.remove(&slot);
        self.resets.fetch_add(1, Ordering::SeqCst);
    }
    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        let tag = self.slot_tag.get(&slot).copied().unwrap_or(0);
        snap.swa_k[0].fill(tag);
        snap.swa_v[0].fill(tag ^ 0xFF);
        Ok(())
    }
    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        self.slot_tag.insert(slot, snap.swa_k[0][0]);
        Ok(())
    }
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        _compute_logits: bool,
        _all_rows_logits: bool,
        _run_argmax: bool,
    ) -> Result<()> {
        match kv_mode {
            DecoderKvAddressing::SingleSlot { slot, .. } => {
                self.slot_tag.insert(slot, (tokens[0] & 0xFF) as u8);
            }
            DecoderKvAddressing::BatchedSlots { slots, .. } => {
                for (&s, &t) in slots.iter().zip(tokens) {
                    self.slot_tag.insert(s, (t & 0xFF) as u8);
                }
            }
        }
        self.last_argmax = tokens.iter().map(|&t| (t + 1) % 16).collect();
        Ok(())
    }
    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        match input {
            StageInput::Tokens(toks) => {
                self.forward_chunk(toks, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
            StageInput::HiddenBf16(_) => {
                let dummy = vec![3u32; n_toks];
                self.forward_chunk(&dummy, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
        }
    }
    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        dst[..n_toks * self.spec.hidden * 2].fill(0);
        Ok(())
    }
    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(vec![0.0; rows * self.spec.vocab])
    }
    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        Ok(self.last_argmax[..rows.min(self.last_argmax.len())].to_vec())
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "drives both LocalChannelTransport and TcpStageTransport + serve_tcp_stage_worker_forever through abrupt disconnect recovery"
)]
fn protocol4_live_oracle_tcp_and_local_stage_worker_abrupt_disconnect_cleanup() {
    let resets = Arc::new(AtomicUsize::new(0));
    let stage = StageRange::full(2);

    // 1. LocalChannelTransport save/restore/evict/reset lifecycle.
    let mut local = LocalChannelTransport::spawn(
        "oracle-local",
        {
            let r = Arc::clone(&resets);
            move || Ok(MockStageBackend::new(stage, r))
        },
        ActivationWireFormat::Bf16,
    )
    .unwrap();
    let kv0 = OwnedKvAddressing::SingleSlot {
        slot: 0,
        pos0: 0,
        global_base: 0,
        global_limit: 16,
    };
    let out = local
        .forward_chunk(
            StageForwardInput::Tokens(vec![5]),
            1,
            &kv0,
            true,
            false,
            true,
            ActivationWireFormat::Bf16,
        )
        .unwrap();
    assert!(matches!(out, StageForwardOutput::ArgmaxU32(ref v) if v == &[6]));
    local.save_snapshot(0, 42).unwrap();
    local.restore_snapshot(0, 42).unwrap();
    local.evict_snapshot(0, 42).unwrap();
    assert!(
        local.restore_snapshot(0, 42).is_err(),
        "evicted snapshot must not be restorable"
    );
    local.shutdown().unwrap();

    // 2. TCP `serve_tcp_stage_worker_forever` abrupt disconnect + reconnect regression (Bug F).
    let tcp_resets = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = thread::spawn({
        let r = Arc::clone(&tcp_resets);
        move || serve_tcp_stage_worker_forever(listener, MockStageBackend::new(stage, r))
    });

    // Session 1 connects via raw SP v1 framing, executes ForwardChunk on batched slots [0, 1] +
    // SaveSnapshot(0, 99), then abruptly drops the socket mid-header WITHOUT sending Shutdown!
    {
        use std::io::{Read as _, Write as _};
        let mut raw = std::net::TcpStream::connect(addr).unwrap();
        let send_recv = |s: &mut std::net::TcpStream, opcode: u8, payload: &[u8]| {
            let mut hdr = [0u8; 8];
            hdr[0..2].copy_from_slice(b"SP");
            hdr[2] = 1;
            hdr[3] = opcode;
            hdr[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            s.write_all(&hdr).unwrap();
            if !payload.is_empty() {
                s.write_all(payload).unwrap();
            }
            let mut rh = [0u8; 8];
            s.read_exact(&mut rh).unwrap();
            assert_eq!(rh[3], 0x80, "expected RespOk for opcode 0x{opcode:02X}");
            let rlen = u32::from_le_bytes(rh[4..8].try_into().unwrap()) as usize;
            let mut rbuf = vec![0u8; rlen];
            if rlen > 0 {
                s.read_exact(&mut rbuf).unwrap();
            }
        };
        send_recv(&mut raw, 0x01, &[]); // Hello
        // ForwardChunk: n_toks=2, flags=0b111, fmt=Bf16(0), BatchedSlots(1, len=2, slots 0 & 1), Tokens(0, len=2, [7, 9])
        let mut fwd = Vec::new();
        fwd.extend_from_slice(&2u32.to_le_bytes());
        fwd.push(0b111);
        fwd.push(0);
        fwd.push(1); // BatchedSlots
        fwd.extend_from_slice(&2u32.to_le_bytes());
        for (slot, base) in [(0u32, 0u32), (1u32, 8u32)] {
            fwd.extend_from_slice(&slot.to_le_bytes());
            fwd.extend_from_slice(&0u32.to_le_bytes());
            fwd.extend_from_slice(&base.to_le_bytes());
            fwd.extend_from_slice(&8u32.to_le_bytes());
        }
        fwd.push(0); // StageForwardInput::Tokens
        fwd.extend_from_slice(&2u32.to_le_bytes());
        fwd.extend_from_slice(&7u32.to_le_bytes());
        fwd.extend_from_slice(&9u32.to_le_bytes());
        send_recv(&mut raw, 0x02, &fwd);
        // SaveSnapshot(slot=0, snap_id=99)
        let mut snap = Vec::new();
        snap.extend_from_slice(&0u32.to_le_bytes());
        snap.extend_from_slice(&99u64.to_le_bytes());
        send_recv(&mut raw, 0x04, &snap);
        // Send a truncated 3-byte header and abruptly close socket without Shutdown!
        raw.write_all(b"SP\x01").unwrap();
        drop(raw);
    }

    // Session 2 connects and MUST see: (a) worker still alive after abrupt disconnect,
    // (b) stale snapshot 99 rejected, (c) clean forward execution + graceful Shutdown.
    let mut t2 = TcpStageTransport::connect(addr)
        .expect("serve_tcp_stage_worker_forever must survive abrupt disconnect");
    assert!(
        t2.restore_snapshot(0, 99).is_err(),
        "stale remote snapshot from disconnected session MUST be rejected"
    );
    let out2 = t2
        .forward_chunk(
            StageForwardInput::Tokens(vec![4]),
            1,
            &kv0,
            true,
            false,
            true,
            ActivationWireFormat::Bf16,
        )
        .unwrap();
    assert!(matches!(out2, StageForwardOutput::ArgmaxU32(ref v) if v == &[5]));
    t2.shutdown().unwrap();
    server_handle.join().unwrap().unwrap();
    assert!(
        tcp_resets.load(Ordering::SeqCst) >= 2,
        "expected worker to reset touched slots [0, 1] on disconnect"
    );
    let _ = HashSet::<u8>::new();
}
