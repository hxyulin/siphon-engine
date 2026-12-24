//! Protocol 3 (NVMe Sparse KV Striped LRU + Lookahead Prefetch + Rollback) and
//! Protocol 4 (Multi-Node LAN PP Stage Handoff + Cancel / Disconnect) models.

use std::collections::HashSet;

use super::StateMachine;

// ===========================================================================
// 4. Protocol 3: NVMe Sparse KV Striped LRU + Lookahead Prefetch + Rollback
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NvmeKvState {
    pub ground_truth: Vec<u8>,
    pub disk_blocks: Vec<Vec<u8>>,
    pub active_block_id: u8,
    pub active_buf: Vec<u8>,
    pub stripes: Vec<Vec<(u8, Vec<u8>)>>,
    pub epoch: u8,
    /// `(block_id, epoch, Option<read_bytes>)`
    pub pending: Vec<(u8, u8, Option<Vec<u8>>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NvmeKvAction {
    Append(u8),
    EnqueuePrefetch(u8),
    PrefetchDiskRead(u8),
    PrefetchCommitLru(u8),
    Gather(u8),
    Truncate(u8),
    Reset,
}

/// Protocol 3 model: `NvmeSparseKvPool` striped LRU + lookahead + speculative truncate.
#[derive(Debug, Clone, Copy)]
pub struct NvmeSparseKvModel {
    pub block_tokens: u8,
    pub num_stripes: usize,
    pub stripe_cap: usize,
    pub max_tokens: usize,
}

impl NvmeSparseKvModel {
    fn stripe_for(&self, blk: u8) -> usize {
        usize::from(blk) % self.num_stripes
    }

    fn lru_has(&self, st: &NvmeKvState, blk: u8) -> bool {
        st.stripes[self.stripe_for(blk)]
            .iter()
            .any(|(b, _)| *b == blk)
    }

    fn lru_put(&self, st: &mut NvmeKvState, blk: u8, payload: Vec<u8>) {
        if self.stripe_cap == 0 {
            return;
        }
        let stripe = &mut st.stripes[self.stripe_for(blk)];
        if let Some(p) = stripe.iter().position(|(b, _)| *b == blk) {
            stripe.remove(p);
        } else if stripe.len() >= self.stripe_cap {
            stripe.pop();
        }
        stripe.insert(0, (blk, payload));
    }

    fn read_phys(&self, st: &NvmeKvState, pos: usize) -> std::result::Result<u8, String> {
        let bt = usize::from(self.block_tokens);
        let (blk, rem) = ((pos / bt) as u8, pos % bt);
        if !st.active_buf.is_empty() && blk == st.active_block_id {
            return st
                .active_buf
                .get(rem)
                .copied()
                .ok_or_else(|| "active_buf OOB".to_owned());
        }
        if let Some((_, p)) = st.stripes[self.stripe_for(blk)]
            .iter()
            .find(|(b, _)| *b == blk)
        {
            return p.get(rem).copied().ok_or_else(|| "LRU OOB".to_owned());
        }
        st.disk_blocks
            .get(usize::from(blk))
            .and_then(|b| b.get(rem).copied())
            .ok_or_else(|| format!("disk block {blk} missing"))
    }
}

impl StateMachine for NvmeSparseKvModel {
    type State = NvmeKvState;
    type Action = NvmeKvAction;

    fn name(&self) -> &'static str {
        "protocol3_nvme_sparse_kv_striped_lru_prefetch_rollback"
    }

    fn initial_states(&self) -> Vec<Self::State> {
        vec![NvmeKvState {
            ground_truth: Vec::new(),
            disk_blocks: Vec::new(),
            active_block_id: 0,
            active_buf: Vec::new(),
            stripes: vec![Vec::new(); self.num_stripes],
            epoch: 0,
            pending: Vec::new(),
        }]
    }

    fn actions(&self, state: &Self::State) -> Vec<Self::Action> {
        let mut out = Vec::new();
        if state.ground_truth.len() < self.max_tokens {
            let base = (state.ground_truth.len() as u8) * 10;
            out.extend([
                NvmeKvAction::Append(base + 1),
                NvmeKvAction::Append(base + 2),
            ]);
        }
        for b in 0..(state.disk_blocks.len() as u8) {
            if state.pending.len() < 2
                && !self.lru_has(state, b)
                && !state.pending.iter().any(|p| p.0 == b)
            {
                out.push(NvmeKvAction::EnqueuePrefetch(b));
            }
        }
        for (i, j) in state.pending.iter().enumerate() {
            out.push(if j.2.is_none() {
                NvmeKvAction::PrefetchDiskRead(i as u8)
            } else {
                NvmeKvAction::PrefetchCommitLru(i as u8)
            });
        }
        if !state.ground_truth.is_empty() {
            out.push(NvmeKvAction::Gather(0));
            let last = (state.ground_truth.len() - 1) as u8;
            if last > 0 {
                out.push(NvmeKvAction::Gather(last));
            }
            out.extend((0..(state.ground_truth.len() as u8)).map(NvmeKvAction::Truncate));
            out.push(NvmeKvAction::Reset);
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 NVMe sparse KV striped LRU + lookahead prefetch + rollback transitions"
    )]
    fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State> {
        let mut next = state.clone();
        let bt = usize::from(self.block_tokens);
        match *action {
            NvmeKvAction::Append(val) => {
                if next.ground_truth.len() >= self.max_tokens {
                    return None;
                }
                next.ground_truth.push(val);
                next.active_buf.push(val);
                if next.active_buf.len() == bt {
                    let blk = next.active_block_id;
                    let payload = std::mem::take(&mut next.active_buf);
                    next.disk_blocks.push(payload.clone());
                    self.lru_put(&mut next, blk, payload);
                    next.active_block_id += 1;
                }
                Some(next)
            }
            NvmeKvAction::EnqueuePrefetch(blk) => {
                if usize::from(blk) >= next.disk_blocks.len()
                    || self.lru_has(&next, blk)
                    || next.pending.iter().any(|p| p.0 == blk)
                {
                    return None;
                }
                next.pending.push((blk, next.epoch, None));
                Some(next)
            }
            NvmeKvAction::PrefetchDiskRead(i) => {
                let (blk, ep, ref rd) = *next.pending.get(usize::from(i))?;
                if rd.is_some() {
                    return None;
                }
                let data = (ep == next.epoch)
                    .then(|| next.disk_blocks.get(usize::from(blk)).cloned())
                    .flatten()
                    .unwrap_or_default();
                next.pending[usize::from(i)].2 = Some(data);
                Some(next)
            }
            NvmeKvAction::PrefetchCommitLru(i) => {
                let (blk, ep, rd) = next.pending.get(usize::from(i))?.clone();
                let data = rd?;
                next.pending.remove(usize::from(i));
                if ep == next.epoch && !data.is_empty() && !self.lru_has(&next, blk) {
                    self.lru_put(&mut next, blk, data);
                }
                Some(next)
            }
            NvmeKvAction::Gather(pos) => {
                let (p, blk) = (usize::from(pos), (usize::from(pos) / bt) as u8);
                if p >= next.ground_truth.len() || next.pending.iter().any(|j| j.0 == blk) {
                    return None;
                }
                if next.active_buf.is_empty() || blk != next.active_block_id {
                    let s = self.stripe_for(blk);
                    if let Some(i) = next.stripes[s].iter().position(|(b, _)| *b == blk) {
                        let e = next.stripes[s].remove(i);
                        next.stripes[s].insert(0, e);
                    } else {
                        let payload = next.disk_blocks[usize::from(blk)].clone();
                        self.lru_put(&mut next, blk, payload);
                    }
                }
                Some(next)
            }
            NvmeKvAction::Truncate(new_len) => {
                let nl = usize::from(new_len);
                if nl >= next.ground_truth.len() {
                    return None;
                }
                next.epoch = next.epoch.wrapping_add(1) % 8;
                next.pending.clear();
                let (tblk, trem) = ((nl / bt) as u8, nl % bt);
                next.ground_truth.truncate(nl);
                if tblk == next.active_block_id {
                    next.active_buf.truncate(trem);
                } else {
                    next.active_buf = if trem > 0 {
                        let src = next.stripes[self.stripe_for(tblk)]
                            .iter()
                            .find(|(b, _)| *b == tblk)
                            .map_or_else(
                                || next.disk_blocks[usize::from(tblk)].clone(),
                                |(_, d)| d.clone(),
                            );
                        src[..trem].to_vec()
                    } else {
                        Vec::new()
                    };
                    for st in &mut next.stripes {
                        st.retain(|(b, _)| *b < tblk);
                    }
                    next.disk_blocks.truncate(usize::from(tblk));
                    next.active_block_id = tblk;
                }
                Some(next)
            }
            NvmeKvAction::Reset => {
                if next.ground_truth.is_empty() && next.pending.is_empty() {
                    return None;
                }
                next.epoch = next.epoch.wrapping_add(1) % 8;
                next.pending.clear();
                next.ground_truth.clear();
                next.disk_blocks.clear();
                next.active_block_id = 0;
                next.active_buf.clear();
                for st in &mut next.stripes {
                    st.clear();
                }
                Some(next)
            }
        }
    }

    fn check_invariants(&self, state: &Self::State) -> std::result::Result<(), String> {
        let bt = usize::from(self.block_tokens);
        inv!(
            usize::from(state.active_block_id) == state.disk_blocks.len(),
            "active_block_id mismatch"
        );
        inv!(
            state.disk_blocks.len() * bt + state.active_buf.len() == state.ground_truth.len(),
            "physical len mismatch"
        );
        inv!(state.active_buf.len() < bt, "unflushed active_buf");
        for (si, stripe) in state.stripes.iter().enumerate() {
            inv!(stripe.len() <= self.stripe_cap, "stripe {si} overflow");
            let mut seen = HashSet::new();
            for (blk, payload) in stripe {
                inv!(
                    seen.insert(*blk) && self.stripe_for(*blk) == si,
                    "invalid LRU block {blk} in stripe {si}"
                );
                let Some(disk) = state.disk_blocks.get(usize::from(*blk)) else {
                    return Err(format!("dangling LRU block {blk}"));
                };
                inv!(payload == disk, "stale LRU payload for block {blk}");
            }
        }
        for (pos, &exp) in state.ground_truth.iter().enumerate() {
            inv!(
                self.read_phys(state, pos)? == exp,
                "gather mismatch at pos {pos}"
            );
        }
        Ok(())
    }

    fn is_terminal_allowed(&self, _: &Self::State) -> bool {
        false
    }
}

// ===========================================================================
// 5. Protocol 4: Multi-Node LAN PP Stage Handoff + Cancel / Disconnect
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PpHandoffState {
    pub session_epoch: u8,
    pub req_epoch: u8,
    pub stage0_kv: Vec<u8>,
    pub stage1_kv: Vec<u8>,
    pub in_flight: Option<(u8, u8, Vec<u8>)>,
    pub pipespec_slot: Option<(u8, u8, Vec<u8>)>,
    pub remote_snaps: Vec<(u8, u8, Vec<u8>)>,
    pub next_snap_id: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PpHandoffAction {
    BeginForward(u8),
    CompleteStage1,
    SubmitPipeSpec(u8),
    ConsumeOrForward(u8, bool),
    SaveRemoteSnapshot,
    RestoreRemoteSnapshot(u8),
    CancelMidFlight,
    DisconnectReconnect,
    Reset,
}

/// Protocol 4 model: `Dsv41Stage0Server` + `TcpStageTransport` LAN PP handoff & disconnect.
#[derive(Debug, Clone, Copy)]
pub struct PipelineHandoffModel {
    pub max_seq: usize,
    pub max_snaps: usize,
}

impl PipelineHandoffModel {
    fn discard_pipespec(st: &mut PpHandoffState) {
        if let Some((pre, _, _)) = st.pipespec_slot.take() {
            st.stage0_kv.truncate(usize::from(pre));
        }
    }

    fn clear_stages(st: &mut PpHandoffState) {
        (st.in_flight, st.pipespec_slot) = (None, None);
        st.stage0_kv.clear();
        st.stage1_kv.clear();
        st.remote_snaps.clear();
    }
}

impl StateMachine for PipelineHandoffModel {
    type State = PpHandoffState;
    type Action = PpHandoffAction;

    fn name(&self) -> &'static str {
        "protocol4_lan_pp_stage_handoff_cancel_disconnect"
    }

    fn initial_states(&self) -> Vec<Self::State> {
        vec![PpHandoffState {
            session_epoch: 0,
            req_epoch: 0,
            stage0_kv: Vec::new(),
            stage1_kv: Vec::new(),
            in_flight: None,
            pipespec_slot: None,
            remote_snaps: Vec::new(),
            next_snap_id: 1,
        }]
    }

    fn actions(&self, state: &Self::State) -> Vec<Self::Action> {
        let mut out = Vec::new();
        if state.in_flight.is_some() {
            out.extend([
                PpHandoffAction::CompleteStage1,
                PpHandoffAction::CancelMidFlight,
            ]);
        } else {
            if state.stage1_kv.len() < self.max_seq {
                for tok in [1u8, 2u8] {
                    out.extend([
                        PpHandoffAction::BeginForward(tok),
                        PpHandoffAction::ConsumeOrForward(tok, false),
                    ]);
                }
                out.push(PpHandoffAction::SubmitPipeSpec(1));
            }
            if !state.stage1_kv.is_empty() {
                out.push(PpHandoffAction::ConsumeOrForward(2, true));
                if state.remote_snaps.len() < self.max_snaps && state.pipespec_slot.is_none() {
                    out.push(PpHandoffAction::SaveRemoteSnapshot);
                }
            }
            out.extend(
                (0..state.remote_snaps.len())
                    .map(|i| PpHandoffAction::RestoreRemoteSnapshot(i as u8)),
            );
        }
        out.push(PpHandoffAction::DisconnectReconnect);
        if !state.stage0_kv.is_empty()
            || !state.stage1_kv.is_empty()
            || state.in_flight.is_some()
            || state.pipespec_slot.is_some()
        {
            out.push(PpHandoffAction::Reset);
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 9 LAN PP stage handoff + PipeSpec + cancel/disconnect transitions"
    )]
    fn step(&self, state: &Self::State, action: &Self::Action) -> Option<Self::State> {
        let mut next = state.clone();
        match *action {
            PpHandoffAction::BeginForward(tok) => {
                if next.in_flight.is_some() || next.stage1_kv.len() >= self.max_seq {
                    return None;
                }
                Self::discard_pipespec(&mut next);
                let pos = next.stage0_kv.len() as u8;
                next.stage0_kv.push(tok);
                next.in_flight = Some((next.req_epoch, pos, vec![tok]));
                Some(next)
            }
            PpHandoffAction::CompleteStage1 => {
                let (ep, pos, toks) = next.in_flight.take()?;
                if ep == next.req_epoch && usize::from(pos) == next.stage1_kv.len() {
                    next.stage1_kv.extend_from_slice(&toks);
                }
                Some(next)
            }
            PpHandoffAction::SubmitPipeSpec(pred) => {
                if next.in_flight.is_some() || next.stage1_kv.len() >= self.max_seq {
                    return None;
                }
                Self::discard_pipespec(&mut next);
                let pre = next.stage0_kv.len() as u8;
                next.stage0_kv.push(pred);
                next.pipespec_slot = Some((pre, pre, vec![pred]));
                Some(next)
            }
            PpHandoffAction::ConsumeOrForward(tok, rb_one) => {
                if next.in_flight.is_some() {
                    return None;
                }
                let pos = if rb_one {
                    next.stage1_kv.len().checked_sub(1)?
                } else {
                    if next.stage1_kv.len() >= self.max_seq {
                        return None;
                    }
                    next.stage1_kv.len()
                };
                if let Some((pre, ppos, ptoks)) = next.pipespec_slot.take() {
                    if usize::from(ppos) == pos && ptoks.as_slice() == [tok] {
                        next.stage1_kv.truncate(pos);
                        next.stage1_kv.push(tok);
                        return Some(next);
                    }
                    next.stage0_kv.truncate(usize::from(pre));
                }
                next.stage0_kv.truncate(pos);
                next.stage0_kv.push(tok);
                next.stage1_kv.truncate(pos);
                next.stage1_kv.push(tok);
                Some(next)
            }
            PpHandoffAction::SaveRemoteSnapshot => {
                if next.in_flight.is_some()
                    || next.pipespec_slot.is_some()
                    || next.stage1_kv.is_empty()
                    || next.remote_snaps.len() >= self.max_snaps
                    || next
                        .remote_snaps
                        .iter()
                        .any(|(_, _, t)| *t == next.stage1_kv)
                {
                    return None;
                }
                let id = next.next_snap_id;
                next.next_snap_id = next.next_snap_id.wrapping_add(1).max(1);
                next.remote_snaps
                    .push((id, next.session_epoch, next.stage1_kv.clone()));
                Some(next)
            }
            PpHandoffAction::RestoreRemoteSnapshot(idx) => {
                if next.in_flight.is_some() {
                    return None;
                }
                let (_, ep, toks) = next.remote_snaps.get(usize::from(idx))?.clone();
                if ep != next.session_epoch {
                    return None;
                }
                Self::discard_pipespec(&mut next);
                next.stage0_kv.clone_from(&toks);
                next.stage1_kv = toks;
                Some(next)
            }
            PpHandoffAction::CancelMidFlight => {
                let (_, start_pos, _) = next.in_flight.take()?;
                next.req_epoch = next.req_epoch.wrapping_add(1) % 4;
                Self::discard_pipespec(&mut next);
                next.stage0_kv.truncate(usize::from(start_pos));
                Some(next)
            }
            PpHandoffAction::DisconnectReconnect => {
                next.session_epoch = next.session_epoch.wrapping_add(1) % 3;
                (next.req_epoch, next.next_snap_id) = (0, 1);
                Self::clear_stages(&mut next);
                Some(next)
            }
            PpHandoffAction::Reset => {
                Self::clear_stages(&mut next);
                next.req_epoch = next.req_epoch.wrapping_add(1) % 4;
                Some(next)
            }
        }
    }

    fn check_invariants(&self, state: &Self::State) -> std::result::Result<(), String> {
        if let Some((ep, pos, ref toks)) = state.in_flight {
            inv!(
                ep == state.req_epoch && state.pipespec_slot.is_none(),
                "invalid in_flight state"
            );
            inv!(
                state.stage0_kv.len() == usize::from(pos) + toks.len(),
                "in-flight stage0 len"
            );
        } else if let Some((pre, _, _)) = state.pipespec_slot {
            inv!(
                usize::from(pre) == state.stage1_kv.len(),
                "pipespec watermark drift"
            );
            inv!(
                state.stage0_kv[..state.stage1_kv.len()] == state.stage1_kv[..],
                "pipespec prefix mismatch"
            );
        } else {
            inv!(
                state.stage0_kv == state.stage1_kv,
                "quiescent stage divergence"
            );
        }
        for &(id, ep, _) in &state.remote_snaps {
            inv!(
                ep == state.session_epoch,
                "stale remote snapshot {id} from epoch {ep}"
            );
        }
        Ok(())
    }

    fn check_transition(
        &self,
        prev: &Self::State,
        act: &Self::Action,
        next: &Self::State,
    ) -> std::result::Result<(), String> {
        if matches!(act, PpHandoffAction::CancelMidFlight) {
            inv!(
                next.in_flight.is_none()
                    && next.pipespec_slot.is_none()
                    && next.stage1_kv == prev.stage1_kv,
                "CancelMidFlight invariant failed"
            );
        }
        if matches!(act, PpHandoffAction::DisconnectReconnect) {
            inv!(
                next.remote_snaps.is_empty()
                    && next.in_flight.is_none()
                    && next.pipespec_slot.is_none(),
                "DisconnectReconnect leaked state"
            );
        }
        Ok(())
    }

    fn is_terminal_allowed(&self, _: &Self::State) -> bool {
        false
    }
}

// ===========================================================================
