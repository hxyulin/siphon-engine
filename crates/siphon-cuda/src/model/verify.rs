//! The verify pass of speculative decoding: the anchor and up to 7 drafts as one chunk of
//! up to [`VERIFY_ROWS`] rows through chunked prefill, then every row's token (greedy, or
//! drawn with the model's sampling), the acceptance and the rollback of rejected rows on
//! the device.
//!
//! Each width has its own CUDA graph, captured on first use. The tokens, the start
//! position and the acceptance mode live in device buffers, so a graph replays at any
//! position and with tokens the draft left on the device.
//!
//! The pass runs in [`PrefillScratch::invariant`] mode: each row's results are the same,
//! bit for bit, for every width and whatever the later rows hold. Greedy speculation then
//! emits exactly the tokens that verifying one row at a time would.
//!
//! State after accepting `a` drafts of a pass at position `P`: the position is
//! `P + a + 1`, the global caches keep their stale rows past it (attention never reads
//! them, and later rows overwrite them), the sliding rings get back the slots that
//! rejected rows overwrote, and the conv states (left untouched during the pass) are
//! shifted in place from their pre-verify values and the recorded inputs of rows `0..=a`.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, CudaView, DevicePtr as _,
    sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
};
use half::bf16;
use siphon::tree::SpecTree;

use super::{
    Model, PrefillLogits, Sampling, StepGraph, VisitState, prefill::PrefillScratch, zeros,
};
use crate::{
    gpu::{PinnedBuf, sync_event},
    ops::{
        attention::KvData,
        sample::SampleBuffers,
        spec::{RESULT_LEN, STATE_ROWS, STREAM_DIMS, STREAMS, VERIFY_ROWS, VISIT_CHANNELS},
    },
};

/// Where the tokens of a verify come from.
pub enum VerifyTokens<'a> {
    /// Host tokens, 1 to [`VERIFY_ROWS`] of them.
    Host(&'a [u32]),
    /// The current anchor ([`Model::verify_anchor`]) and up to 7 drafts on the device.
    Drafts(CudaView<'a, i32>),
}

/// Where the tokens of a tree verify ([`Model::verify_tree`]) come from.
#[derive(Clone, Copy)]
pub enum VerifyTreeTokens<'a> {
    /// All `m` tree nodes on the host (index 0 is the anchor, `1..m` are draft nodes).
    Host(&'a [u32]),
    /// The current anchor ([`Model::verify_anchor`]) on the device at node 0, plus the
    /// `m - 1` draft nodes (`1..m`) on the host.
    WithDeviceAnchor(&'a [u32]),
}

/// Which rows a verify keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accept {
    /// The anchor and the longest run of drafts that each equal the previous row's token:
    /// the greedy one, or with sampling on, the row's draw ([`Model::enable_sampling`]).
    Greedy,
    /// The first `n` rows, whatever the tokens: teacher forcing, or a chosen rollback.
    Rows(usize),
}

/// Which branch a tree verify ([`Model::verify_tree`]) keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcceptTree {
    /// Greedy or coupled-race tree walk: at each node checks `primary_child` first, then
    /// `secondary_child`.
    Auto,
    /// Forces a specific valid root-to-node path `[0, ...]` (for parity testing and
    /// teacher forcing).
    Path(Vec<usize>),
}

/// The outcome of a verify.
#[derive(Clone, Debug)]
pub struct Verdict {
    /// Drafts kept; rows `0..=accepted` stay in the caches.
    pub accepted: usize,
    /// The verified tokens, the anchor first.
    pub tokens: Vec<u32>,
    /// Each row's token: the greedy one, or with sampling on, the row's draw.
    pub argmax: Vec<u32>,
}

impl Verdict {
    /// The row's token after the kept rows: the correction, or the bonus when every draft
    /// was kept. It is the next anchor.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::accepted`] is outside [`Self::argmax`].
    #[must_use]
    pub fn next(&self) -> u32 {
        self.argmax[self.accepted]
    }

    /// The tokens the round emits: the kept drafts and [`Self::next`].
    ///
    /// # Panics
    ///
    /// Panics if the acceptance count is outside the verified or predicted token lists.
    #[must_use]
    pub fn emitted(&self) -> Vec<u32> {
        let mut out = self.tokens[1..=self.accepted].to_vec();
        out.push(self.next());
        out
    }
}

/// The outcome of a 2-branch speculative tree verify ([`Model::verify_tree`]).
#[derive(Clone, Debug)]
pub struct TreeVerdict {
    /// Drafts kept along the winning branch (`path.len() - 1`).
    pub accepted: usize,
    /// Winning node indices from root `0` to the deepest accepted node (`len = accepted + 1`).
    pub path: Vec<usize>,
    /// Input token of every tree node (anchor at index 0).
    pub tokens: Vec<u32>,
    /// Target token of every tree node (greedy or sampled draw).
    pub argmax: Vec<u32>,
    /// Whether the winning path took the secondary branch.
    pub took_secondary: bool,
}

impl TreeVerdict {
    /// The target's next token after the winning branch (the next anchor).
    ///
    /// # Panics
    ///
    /// Panics if the acceptance count is outside the path or the last node has
    /// no corresponding prediction.
    #[must_use]
    pub fn next(&self) -> u32 {
        self.argmax[self.path[self.accepted]]
    }

    /// The tokens emitted by this tree verify round: accepted drafts along the winning
    /// path followed by [`Self::next`].
    ///
    /// # Panics
    ///
    /// Panics if the count or path references an absent node or prediction.
    #[must_use]
    pub fn emitted(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.accepted + 1);
        for &node in &self.path[1..=self.accepted] {
            out.push(self.tokens[node]);
        }
        out.push(self.next());
        out
    }
}

/// A verify pass that [`Model::start_verify`] launched and whose verdict
/// [`Model::finish_verify`] has not read yet.
#[must_use = "the model's position advances only in finish_verify"]
#[derive(Debug)]
pub struct PendingVerify {
    rows: usize,
    start: usize,
}

/// A tree verify pass that [`Model::start_verify_tree`] launched and whose verdict
/// [`Model::finish_verify_tree`] has not read yet.
#[must_use = "the model's position advances only in finish_verify_tree"]
#[derive(Debug)]
pub struct PendingTreeVerify {
    rows: usize,
    start: usize,
    secondary_first: Option<usize>,
}

/// Lazily allocated device buffers for 2-branch speculative tree verification. Allocated
/// only on the first [`Model::verify_tree`] call so linear speculation pays zero memory.
pub(super) struct TreeVerifyBuffers {
    /// Short-conv ancestor indices `[8, 4]` (oldest first; negative indexes conv state).
    pub conv_anc: CudaSlice<i32>,
    /// Tree depth of each node (`[8]`; position = `*start + depth[r]`).
    pub depth: CudaSlice<u32>,
    /// Recent-attention ancestor indices `[8, 8]` for distances `0..8`.
    pub attn_anc: CudaSlice<i32>,
    /// Primary and secondary child node indices per node (`[8]`, `-1` if none).
    pub primary_child: CudaSlice<i32>,
    pub secondary_child: CudaSlice<i32>,
    /// Forced winning path for [`AcceptTree::Path`] (`[8]`), and its length (`[1]`, 0 for Auto).
    pub forced_path: CudaSlice<i32>,
    pub forced_len: CudaSlice<u32>,
    /// Winning node path written by `accept_tree` (`[8]`).
    pub path: CudaSlice<i32>,
    /// Every visit's `(k_cache, v_cache)` device addresses (`[2 * visits]`).
    pub kv_caches: CudaSlice<u64>,
    /// Every visit's `(stage_k, stage_v)` device addresses (`[2 * visits]`).
    pub kv_stages: CudaSlice<u64>,
    /// Every visit's KV slot count (`[visits]`).
    pub kv_slots: CudaSlice<u32>,
    /// Every visit's KV row byte width (`[visits]`: 2048, 1024, or 576).
    pub kv_row_bytes: CudaSlice<u32>,
    /// Per-visit staged native-format keys and values (`[8, row_bytes]` bytes each).
    pub stage_k: Vec<CudaSlice<u8>>,
    pub stage_v: Vec<CudaSlice<u8>>,
    /// Winning-path compacted feature taps `[8, tap_count, hidden]`.
    pub taps_compact: CudaSlice<bf16>,
    /// Fixed-address per-node 16-sparse draft candidates and normalized filtered
    /// probabilities (`[8 * 16]` each) for `--spec-beta` tree verification inside captured
    /// tree verify graphs.
    pub draft_cand: CudaSlice<i32>,
    pub draft_q: CudaSlice<f32>,
    pub host_draft_cand: PinnedBuf<i32>,
    pub host_draft_q: PinnedBuf<f32>,
    pub dist_h2d_done: CudaEvent,
}

impl Drop for TreeVerifyBuffers {
    fn drop(&mut self) {
        let _ = self.dist_h2d_done.synchronize();
    }
}

impl TreeVerifyBuffers {
    fn new(
        stream: &Arc<CudaStream>,
        visits: &[VisitState],
        tap_count: usize,
        hidden: usize,
    ) -> anyhow::Result<Self> {
        let mut kv_caches = Vec::with_capacity(2 * visits.len());
        let mut kv_stages = Vec::with_capacity(2 * visits.len());
        let mut kv_slots = Vec::with_capacity(visits.len());
        let mut kv_row_bytes = Vec::with_capacity(visits.len());
        let mut stage_k = Vec::with_capacity(visits.len());
        let mut stage_v = Vec::with_capacity(visits.len());
        for v in visits {
            let (k_ptr, v_ptr) = match v.kv.data() {
                KvData::Bf16 { keys, values } => {
                    (keys.device_ptr(stream).0, values.device_ptr(stream).0)
                }
                KvData::Fp8 { keys, values }
                | KvData::Nvfp4 { keys, values }
                | KvData::Nvfp4G32 { keys, values } => {
                    (keys.device_ptr(stream).0, values.device_ptr(stream).0)
                }
            };
            let rb = v.kv.row_bytes();
            let sk: CudaSlice<u8> = zeros(stream, VERIFY_ROWS * rb)?;
            let sv: CudaSlice<u8> = zeros(stream, VERIFY_ROWS * rb)?;
            kv_caches.push(k_ptr);
            kv_caches.push(v_ptr);
            kv_stages.push(sk.device_ptr(stream).0);
            kv_stages.push(sv.device_ptr(stream).0);
            kv_slots.push(u32::try_from(v.kv.slots())?);
            kv_row_bytes.push(u32::try_from(rb)?);
            stage_k.push(sk);
            stage_v.push(sv);
        }
        Ok(Self {
            conv_anc: zeros(stream, VERIFY_ROWS * 4)?,
            depth: zeros(stream, VERIFY_ROWS)?,
            attn_anc: zeros(stream, VERIFY_ROWS * VERIFY_ROWS)?,
            primary_child: zeros(stream, VERIFY_ROWS)?,
            secondary_child: zeros(stream, VERIFY_ROWS)?,
            forced_path: zeros(stream, VERIFY_ROWS)?,
            forced_len: zeros(stream, 1)?,
            path: zeros(stream, VERIFY_ROWS)?,
            kv_caches: stream.clone_htod(&kv_caches)?,
            kv_stages: stream.clone_htod(&kv_stages)?,
            kv_slots: stream.clone_htod(&kv_slots)?,
            kv_row_bytes: stream.clone_htod(&kv_row_bytes)?,
            stage_k,
            stage_v,
            taps_compact: zeros(stream, VERIFY_ROWS * tap_count * hidden)?,
            draft_cand: zeros(stream, VERIFY_ROWS * crate::ops::sample::BETA_CAND_K)?,
            draft_q: zeros(stream, VERIFY_ROWS * crate::ops::sample::BETA_CAND_K)?,
            host_draft_cand: PinnedBuf::zeros(
                stream,
                VERIFY_ROWS * crate::ops::sample::BETA_CAND_K,
            )?,
            host_draft_q: PinnedBuf::zeros(stream, VERIFY_ROWS * crate::ops::sample::BETA_CAND_K)?,
            dist_h2d_done: sync_event(stream)?,
        })
    }
}

/// What a verify pass keeps besides a chunk's intermediates (see `src/ops/spec/spec.cu`).
pub(super) struct VerifyBuffers {
    /// Device addresses of every visit's four conv states, in visit order.
    pub states: CudaSlice<u64>,
    /// Each visit's conv inputs of the pass's rows, BF16 `[visits, 8, 6656]`.
    pub inputs: CudaSlice<bf16>,
    /// Device addresses of the sliding visits' keys and values, a pair per visit.
    pub rings: CudaSlice<u64>,
    /// Slots of every sliding ring.
    pub ring_slots: usize,
    /// Bytes per slot of each sliding ring's key or value buffer (`2048` for BF16, `1024`
    /// for FP8, `576` for NVFP4).
    pub ring_row_bytes: usize,
    /// The ring slots the pass overwrites, `[sliding visits, 8, 2, ring_row_bytes]` bytes.
    pub ring_backup: CudaSlice<u8>,
    /// Each row's token, greedy or drawn.
    pub argmax: CudaSlice<i32>,
    /// Rows to keep whatever the drafts, or 0 for greedy acceptance.
    pub keep: CudaSlice<u32>,
    /// `[accepted, tokens, argmax]`, read back after the pass.
    pub result: CudaSlice<i32>,
    /// The next anchor, `argmax[accepted]`.
    pub anchor: CudaSlice<i32>,
    /// Persistent page-locked host staging buffers for async H2D/D2H transfers.
    pub host_tokens: PinnedBuf<i32>,
    pub host_start: PinnedBuf<u32>,
    pub host_keep: PinnedBuf<u32>,
    pub host_anchor: PinnedBuf<i32>,
    pub host_result: PinnedBuf<i32>,
    /// Recorded on the stream after each async pinned H2D upload.
    pub h2d_done: CudaEvent,
    /// Whether a pass was launched and its verdict not read yet.
    pub pending: bool,
    /// Lazily allocated buffers for [`Model::verify_tree`].
    pub tree: Option<TreeVerifyBuffers>,
    /// True while capturing or running a tree-verify pass through `prefill_enqueue`.
    pub tree_active: bool,
    /// Fixed-address 16-sparse DFlash 2 draft candidates `[7 * 16]` and normalized filtered
    /// probabilities `[7 * 16]` for `--spec-beta` rejection sampling inside captured graphs.
    pub draft_cand: CudaSlice<i32>,
    pub draft_q: CudaSlice<f32>,
}

impl Drop for VerifyBuffers {
    fn drop(&mut self) {
        let _ = self.h2d_done.synchronize();
    }
}

impl VerifyBuffers {
    fn new(stream: &Arc<CudaStream>, visits: &[VisitState]) -> anyhow::Result<Self> {
        let mut states = Vec::with_capacity(visits.len() * STREAMS);
        let mut rings = Vec::new();
        let mut ring_slots = None;
        let mut ring_row_bytes = None;
        for (i, v) in visits.iter().enumerate() {
            for (state, dims) in v.conv.iter().zip(STREAM_DIMS) {
                ensure!(
                    state.len() == STATE_ROWS * dims,
                    "visit {i}: a conv state has {} elements, expected {STATE_ROWS} x {dims}",
                    state.len()
                );
                states.push(state.device_ptr(stream).0);
            }
            if v.kv.window().is_some() {
                let (keys, values, row_bytes) = match v.kv.data() {
                    KvData::Bf16 { keys, values } => (
                        keys.device_ptr(stream).0,
                        values.device_ptr(stream).0,
                        1024 * 2,
                    ),
                    KvData::Fp8 { keys, values } => {
                        (keys.device_ptr(stream).0, values.device_ptr(stream).0, 1024)
                    }
                    KvData::Nvfp4 { keys, values } => (
                        keys.device_ptr(stream).0,
                        values.device_ptr(stream).0,
                        crate::ops::attention::FP4_ROW,
                    ),
                    KvData::Nvfp4G32 { keys, values } => (
                        keys.device_ptr(stream).0,
                        values.device_ptr(stream).0,
                        crate::ops::attention::FP4_G32_ROW,
                    ),
                };
                rings.push(keys);
                rings.push(values);
                ensure!(
                    *ring_slots.get_or_insert(v.kv.slots()) == v.kv.slots(),
                    "the sliding rings differ in size"
                );
                ensure!(
                    *ring_row_bytes.get_or_insert(row_bytes) == row_bytes,
                    "the sliding rings differ in format"
                );
            }
        }
        let sliding = rings.len() / 2;
        ensure!(sliding > 0, "no sliding visits");
        let ring_row_bytes = ring_row_bytes.unwrap_or(1024 * 2);
        Ok(Self {
            states: stream.clone_htod(&states)?,
            inputs: zeros(stream, visits.len() * VERIFY_ROWS * VISIT_CHANNELS)?,
            rings: stream.clone_htod(&rings)?,
            ring_slots: ring_slots.unwrap_or(0),
            ring_row_bytes,
            ring_backup: zeros(stream, sliding * VERIFY_ROWS * 2 * ring_row_bytes)?,
            argmax: zeros(stream, VERIFY_ROWS)?,
            keep: zeros(stream, 1)?,
            result: zeros(stream, RESULT_LEN)?,
            anchor: zeros(stream, 1)?,
            host_tokens: PinnedBuf::zeros(stream, VERIFY_ROWS)?,
            host_start: PinnedBuf::zeros(stream, 1)?,
            host_keep: PinnedBuf::zeros(stream, 1)?,
            host_anchor: PinnedBuf::zeros(stream, 1)?,
            host_result: PinnedBuf::zeros(stream, RESULT_LEN)?,
            h2d_done: sync_event(stream)?,
            pending: false,
            tree: None,
            tree_active: false,
            draft_cand: zeros(
                stream,
                crate::draft::STEPS * crate::ops::sample::BETA_CAND_K,
            )?,
            draft_q: zeros(
                stream,
                crate::draft::STEPS * crate::ops::sample::BETA_CAND_K,
            )?,
        })
    }
}

impl Model {
    /// Copies DFlash 2's per-step 16-candidate ids and normalized filtered probabilities
    /// (`[7 * 16]` each) into fixed-address verify scratch for `--spec-beta` rejection
    /// sampling inside captured verify graphs.
    ///
    /// # Errors
    ///
    /// Returns an error for incorrectly sized buffers or a CUDA allocation or copy failure.
    pub fn set_verify_draft_dist(
        &mut self,
        cand: &CudaView<'_, i32>,
        q_probs: &CudaView<'_, f32>,
    ) -> anyhow::Result<()> {
        let expected = crate::draft::STEPS * crate::ops::sample::BETA_CAND_K;
        ensure!(
            cand.len() == expected && q_probs.len() == expected,
            "draft dist len ({}, {}), expected {expected}",
            cand.len(),
            q_probs.len()
        );
        self.ensure_verify()?;
        let stream = Arc::clone(&self.ctx.stream);
        let v = self.verify_buffers_mut()?;
        stream.memcpy_dtod(cand, &mut v.draft_cand)?;
        stream.memcpy_dtod(q_probs, &mut v.draft_q)?;
        Ok(())
    }

    /// Uploads per-tree-node 16-sparse draft candidates and normalized filtered probabilities
    /// (`[rows * 16]`, `rows <= VERIFY_ROWS`) into fixed-address tree verify scratch for
    /// `--spec-beta` 2-branch residual tree verification inside captured tree verify graphs.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible input lengths or a CUDA allocation,
    /// upload, or synchronization failure.
    pub fn set_verify_tree_draft_dist(
        &mut self,
        cand: &[i32],
        q_probs: &[f32],
    ) -> anyhow::Result<()> {
        let max_elems = VERIFY_ROWS * crate::ops::sample::BETA_CAND_K;
        ensure!(
            cand.len() == q_probs.len()
                && !cand.is_empty()
                && cand.len() <= max_elems
                && cand.len().is_multiple_of(crate::ops::sample::BETA_CAND_K),
            "tree draft dist len ({}, {}), expected non-empty multiple of {} up to {max_elems}",
            cand.len(),
            q_probs.len(),
            crate::ops::sample::BETA_CAND_K
        );
        self.ensure_verify()?;
        self.ensure_verify_tree()?;
        let stream = Arc::clone(&self.ctx.stream);
        let v = self.verify_buffers_mut()?;
        let tv = v
            .tree
            .as_mut()
            .context("the tree verify buffers are missing")?;
        tv.dist_h2d_done.synchronize()?;
        let n = cand.len();
        tv.host_draft_cand.as_mut_slice()[..n].copy_from_slice(cand);
        tv.host_draft_q.as_mut_slice()[..n].copy_from_slice(q_probs);
        tv.host_draft_cand
            .copy_to_device(&stream, n, &mut tv.draft_cand.slice_mut(..n))?;
        tv.host_draft_q
            .copy_to_device(&stream, n, &mut tv.draft_q.slice_mut(..n))?;
        tv.dist_h2d_done.record(&stream)?;
        Ok(())
    }
    /// Runs the anchor and drafts in `tokens` at the current position as one verify pass of
    /// their count, 1 to [`VERIFY_ROWS`] rows, keeps the rows `accept` chooses and rolls back
    /// the rest. Advances the position past the kept rows. The next anchor stays on the
    /// device for [`VerifyTokens::Drafts`]. Synchronizes once, to read the verdict.
    ///
    /// # Errors
    ///
    /// Returns an error if the token count or acceptance range is invalid, an earlier
    /// pass has yet to finish, cache space is insufficient, or CUDA cannot complete the pass.
    pub fn verify(&mut self, tokens: VerifyTokens<'_>, accept: Accept) -> anyhow::Result<Verdict> {
        let pending = self.start_verify(tokens, accept)?;
        self.finish_verify(pending)
    }

    /// Launches the verify pass of [`Self::verify`] without waiting for it. Work enqueued on
    /// the model's stream before [`Self::finish_verify`] runs after the pass and before the
    /// verdict is read: [`Self::verify_taps`], [`Self::verify_kept`] and
    /// [`Self::verify_anchor`] hold the pass's results on the device. The position stays at
    /// the pass's start until then.
    ///
    /// # Errors
    ///
    /// Returns an error if a pass is already pending, its inputs or cache space are
    /// invalid, or the CUDA launch fails.
    pub fn start_verify(
        &mut self,
        tokens: VerifyTokens<'_>,
        accept: Accept,
    ) -> anyhow::Result<PendingVerify> {
        let m = match &tokens {
            VerifyTokens::Host(t) => t.len(),
            VerifyTokens::Drafts(d) => d.len() + 1,
        };
        ensure!(
            (1..=VERIFY_ROWS).contains(&m),
            "a verify takes 1 to {VERIFY_ROWS} rows, not {m}"
        );
        let start = self.position;
        let last = start + m - 1;
        ensure!(
            self.visits.iter().all(|v| v.kv.holds(last)),
            "the global KV caches cannot hold position {last}"
        );
        super::map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            last + 1,
            &Arc::clone(&self.ctx.stream),
        )?;
        let keep = match accept {
            Accept::Greedy => 0,
            Accept::Rows(n) => {
                ensure!((1..=m).contains(&n), "cannot keep {n} of {m} rows");
                u32::try_from(n)?
            }
        };
        self.ensure_verify()?;
        let stream = Arc::clone(&self.ctx.stream);
        let p = self
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        let v = p
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        ensure!(!v.pending, "the last verify's verdict was not read");
        v.tree_active = false;
        let start_u32 = u32::try_from(start).context("position does not fit the kernels")?;
        match tokens {
            VerifyTokens::Host(t) => {
                v.h2d_done.synchronize()?;
                {
                    let dst = v.host_tokens.as_mut_slice();
                    for (slot, &tok) in dst[..m].iter_mut().zip(t) {
                        *slot = i32::try_from(tok)?;
                    }
                }
                v.host_tokens
                    .copy_to_device(&stream, m, &mut p.tokens.slice_mut(..m))?;
                v.host_start.as_mut_slice()[0] = start_u32;
                v.host_start.copy_to_device(&stream, 1, &mut p.start)?;
                v.host_keep.as_mut_slice()[0] = keep;
                v.host_keep.copy_to_device(&stream, 1, &mut v.keep)?;
                v.h2d_done.record(&stream)?;
            }
            VerifyTokens::Drafts(d) => {
                self.ctx.kernels.spec.prepare_verify(
                    &stream,
                    &v.anchor,
                    (m > 1).then_some(&d),
                    m,
                    start_u32,
                    keep,
                    &mut p.tokens,
                    &mut p.start,
                    &mut v.keep,
                )?;
            }
        }
        if let Some(sample) = p.sample.as_mut() {
            // Row j picks the token at position start + j + 1.
            let settings: Vec<(Sampling, usize)> =
                (0..m).map(|j| (self.sampling, start + j + 1)).collect();
            sample.upload(&stream, &settings)?;
        }
        self.launch_verify(m, start)?;
        self.verify_rows = m;
        self.verify_buffers_mut()?.pending = true;
        Ok(PendingVerify { rows: m, start })
    }

    /// Waits for the pass of `pending` and the work enqueued after it, reads the verdict
    /// and advances the position past the kept rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the pending pass does not match the model's position and
    /// buffers, or if reading or decoding the verdict fails.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the pass by value reads each verdict once"
    )]
    pub fn finish_verify(&mut self, pending: PendingVerify) -> anyhow::Result<Verdict> {
        let PendingVerify { rows: m, start } = pending;
        ensure!(
            self.position == start && self.verify_rows == m,
            "the verdict belongs to another pass"
        );
        let stream = Arc::clone(&self.ctx.stream);
        let raw = {
            let v = self.verify_buffers_mut()?;
            v.host_result.copy_from_device(&stream, &v.result)?;
            stream.synchronize()?;
            let mut raw = [0i32; RESULT_LEN];
            raw.copy_from_slice(v.host_result.as_slice());
            raw
        };
        self.complete_verify(PendingVerify { rows: m, start }, &raw)
    }

    /// Completes `pending` from verify result words (`[RESULT_LEN]`) that the caller already
    /// copied to the host asynchronously (for example on a copy stream overlapped with draft
    /// execution), advancing the model's position past the kept rows.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed result words or a pass that no longer matches
    /// the model's position and buffers.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the pass by value reads each verdict once"
    )]
    pub fn complete_verify(
        &mut self,
        pending: PendingVerify,
        result: &[i32],
    ) -> anyhow::Result<Verdict> {
        let PendingVerify { rows: m, start } = pending;
        ensure!(
            self.position == start && self.verify_rows == m,
            "the verdict belongs to another pass"
        );
        ensure!(
            result.len() >= RESULT_LEN,
            "verify result has {} elements, expected at least {RESULT_LEN}",
            result.len()
        );
        let v = self.verify_buffers_mut()?;
        v.pending = false;
        let accepted = usize::try_from(result[0])?;
        ensure!(accepted < m, "accepted {accepted} of {} drafts", m - 1);
        let ids = |r: &[i32]| -> anyhow::Result<Vec<u32>> {
            r.iter()
                .map(|&t| u32::try_from(t).context("a negative token id"))
                .collect()
        };
        self.position = start + accepted + 1;
        Ok(Verdict {
            accepted,
            tokens: ids(&result[1..=m])?,
            argmax: ids(&result[1 + VERIFY_ROWS..1 + VERIFY_ROWS + m])?,
        })
    }

    /// Sets the anchor that the next [`VerifyTokens::Drafts`] verify starts with, after a
    /// prefill. A verify leaves its own next anchor there.
    ///
    /// # Errors
    ///
    /// Returns an error if the token ID cannot fit in I32 or a CUDA operation fails.
    pub fn set_verify_anchor(&mut self, token: u32) -> anyhow::Result<()> {
        self.ensure_verify()?;
        let stream = Arc::clone(&self.ctx.stream);
        let v = self
            .verify
            .as_mut()
            .and_then(|p| p.verify.as_mut())
            .context("the verify buffers are missing")?;
        v.h2d_done.synchronize()?;
        v.host_anchor.as_mut_slice()[0] = i32::try_from(token)?;
        v.host_anchor.copy_to_device(&stream, 1, &mut v.anchor)?;
        v.h2d_done.record(&stream)?;
        Ok(())
    }

    /// The acceptance result buffer of the last verify on the device, `[RESULT_LEN]`.
    ///
    /// # Errors
    ///
    /// Returns an error if verify buffers are unavailable.
    pub fn verify_result_device(&self) -> anyhow::Result<CudaView<'_, i32>> {
        self.verify
            .as_ref()
            .and_then(|p| p.verify.as_ref())
            .map(|v| v.result.slice(..))
            .context("no verify has run")
    }

    /// The number of drafts the last verify kept, on the device, one I32.
    ///
    /// # Errors
    ///
    /// Returns an error if verify buffers are unavailable.
    pub fn verify_kept(&self) -> anyhow::Result<CudaView<'_, i32>> {
        self.verify
            .as_ref()
            .and_then(|p| p.verify.as_ref())
            .map(|v| v.result.slice(..1))
            .context("no verify has run")
    }

    fn verify_buffers_mut(&mut self) -> anyhow::Result<&mut VerifyBuffers> {
        self.verify
            .as_mut()
            .and_then(|p| p.verify.as_mut())
            .context("the verify buffers are missing")
    }

    /// The anchor of the next round on the device, one I32.
    ///
    /// # Errors
    ///
    /// Returns an error if verify buffers are unavailable.
    pub fn verify_anchor(&self) -> anyhow::Result<&CudaSlice<i32>> {
        self.verify
            .as_ref()
            .and_then(|p| p.verify.as_ref())
            .map(|v| &v.anchor)
            .context("no verify has run")
    }

    /// The F32 logits after the softcap of the last verify's rows, `[rows, unpadded_vocab]`.
    ///
    /// # Errors
    ///
    /// Returns an error if verify buffers are unavailable or the logits cannot
    /// be computed or read back.
    pub fn verify_logits(&self) -> anyhow::Result<Vec<f32>> {
        let p = self.verify.as_ref().context("no verify has run")?;
        self.ctx
            .compute_capped_logits(&p.final_hidden, self.verify_rows)
    }

    /// The feature taps of the last verify's rows, BF16 `[rows, taps, 2304]` in the order
    /// of [`Model::tap_layout`], for the draft.
    ///
    /// # Errors
    ///
    /// Returns an error if the verify or tap buffers are unavailable.
    pub fn verify_taps(&self) -> anyhow::Result<CudaView<'_, bf16>> {
        let p = self.verify.as_ref().context("no verify has run")?;
        let taps = p.taps.as_ref().context("the taps buffer is missing")?;
        let row_len = p.tap_layout.len() * self.ctx.hidden();
        Ok(taps.slice(..self.verify_rows * row_len))
    }

    fn ensure_verify(&mut self) -> anyhow::Result<()> {
        if let Some(p) = self.verify.as_mut() {
            if self.ctx.accept_margin > 0.0 {
                p.ensure_capped_head(&self.ctx.stream, &self.ctx.config)?;
            }
            return Ok(());
        }
        let stream = &self.ctx.stream;
        let mut p = PrefillScratch::new(
            stream,
            &self.ctx.config,
            self.max_blocks,
            VERIFY_ROWS,
            true,
            self.sampler,
            self.ctx.fp8_wide_head(),
            false,
        )?;
        if self.ctx.accept_margin > 0.0 {
            p.ensure_capped_head(stream, &self.ctx.config)?;
        }
        p.record_taps = true;
        p.tap_layout = self.tap_layout.clone();
        p.taps = Some(zeros(
            stream,
            VERIFY_ROWS * p.tap_layout.len() * self.ctx.hidden(),
        )?);
        p.verify = Some(VerifyBuffers::new(stream, &self.visits)?);
        if self.sampler {
            p.sample = Some(SampleBuffers::new(stream, VERIFY_ROWS)?);
        }
        self.verify = Some(p);
        Ok(())
    }

    /// Replays the verify graph of `m` rows, capturing it first if needed.
    fn launch_verify(&mut self, m: usize, start: usize) -> anyhow::Result<()> {
        if self.verify_graphs[m - 1].is_none() {
            let stream = Arc::clone(&self.ctx.stream);
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let enqueued = self.enqueue_verify(m, start);
            // End the capture even when enqueueing failed, so the stream is usable again.
            let graph = stream.end_capture(CUgraphInstantiate_flags(0));
            enqueued.context("capturing the verify pass")?;
            let graph = graph?.context("the verify capture recorded no work")?;
            graph.upload()?;
            self.verify_graphs[m - 1] = Some(StepGraph(graph));
        }
        let graph = self.verify_graphs[m - 1]
            .as_ref()
            .context("the verify graph is missing")?;
        graph.0.launch()?;
        Ok(())
    }

    fn enqueue_verify(&mut self, m: usize, start: usize) -> anyhow::Result<()> {
        let Self {
            ctx,
            passes,
            visits,
            scratch,
            max_blocks,
            verify,
            ..
        } = self;
        let p = verify.as_mut().context("the verify buffers are missing")?;
        ctx.prefill_enqueue(
            p,
            visits,
            *passes,
            *max_blocks,
            scratch,
            m,
            start,
            &mut PrefillLogits::Last,
            false,
            &[],
        )
    }

    /// Runs a 2-branch (or general) speculative tree verify of `tree.num_nodes` nodes
    /// (`1..=VERIFY_ROWS`) in a single target forward pass, commits only the winning
    /// branch's KV cache entries and conv states, compacts the winning branch's feature
    /// taps for the drafter, and advances the model's position past the accepted nodes.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid tree or token input, insufficient cache
    /// capacity, or a CUDA failure during launch or readback.
    pub fn verify_tree(
        &mut self,
        tokens: VerifyTreeTokens<'_>,
        tree: &SpecTree,
        accept: AcceptTree,
    ) -> anyhow::Result<TreeVerdict> {
        let pending = self.start_verify_tree(tokens, tree, accept)?;
        self.finish_verify_tree(pending)
    }

    /// Launches [`Self::verify_tree`] asynchronously on the model stream. Work enqueued
    /// before [`Self::finish_verify_tree`] sees the winning path's compacted taps in
    /// [`Self::verify_tree_taps`], accepted count in [`Self::verify_kept`], and next
    /// anchor in [`Self::verify_anchor`].
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid tree or token input, an outstanding pass,
    /// insufficient cache space, or a CUDA launch failure.
    #[expect(
        clippy::too_many_lines,
        reason = "validates tree, uploads metadata, launches graph"
    )]
    pub fn start_verify_tree(
        &mut self,
        tokens: VerifyTreeTokens<'_>,
        tree: &SpecTree,
        accept: AcceptTree,
    ) -> anyhow::Result<PendingTreeVerify> {
        let m = tree.num_nodes;
        ensure!(
            (1..=VERIFY_ROWS).contains(&m),
            "a tree verify takes 1 to {VERIFY_ROWS} nodes, not {m}"
        );
        match &tokens {
            VerifyTreeTokens::Host(t) => ensure!(
                t.len() == m,
                "tree has {m} nodes, got {} host tokens",
                t.len()
            ),
            VerifyTreeTokens::WithDeviceAnchor(d) => ensure!(
                d.len() + 1 == m,
                "tree has {m} nodes, got {} draft tokens with device anchor",
                d.len()
            ),
        }
        let start = self.position;
        let last = start + tree.max_depth();
        ensure!(
            self.visits.iter().all(|v| v.kv.holds(last)),
            "the global KV caches cannot hold position {last}"
        );
        super::map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            last + 1,
            &Arc::clone(&self.ctx.stream),
        )?;

        let (forced_path, forced_len) = match accept {
            AcceptTree::Auto => ([0i32; VERIFY_ROWS], 0u32),
            AcceptTree::Path(path) => {
                ensure!(
                    !path.is_empty() && path.len() <= m && path[0] == 0,
                    "invalid forced tree path {path:?} for {m} nodes"
                );
                let mut fp = [0i32; VERIFY_ROWS];
                for (d, &node) in path.iter().enumerate() {
                    ensure!(node < m, "forced path node {node} >= {m}");
                    if d > 0 {
                        let parent = i32::try_from(path[d - 1])?;
                        ensure!(
                            tree.parent[node] == parent,
                            "forced path node {node} has parent {}, expected {parent}",
                            tree.parent[node]
                        );
                    }
                    fp[d] = i32::try_from(node)?;
                }
                (fp, u32::try_from(path.len())?)
            }
        };

        self.ensure_verify()?;
        self.ensure_verify_tree()?;
        let stream = Arc::clone(&self.ctx.stream);
        let p = self
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        let v = p
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        ensure!(!v.pending, "the last verify's verdict was not read");
        match tokens {
            VerifyTreeTokens::Host(t) => {
                let ids = t
                    .iter()
                    .map(|&tok| Ok(i32::try_from(tok)?))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                stream.memcpy_htod(&ids, &mut p.tokens.slice_mut(..m))?;
            }
            VerifyTreeTokens::WithDeviceAnchor(d) => {
                stream.memcpy_dtod(&v.anchor, &mut p.tokens.slice_mut(..1))?;
                if !d.is_empty() {
                    let ids = d
                        .iter()
                        .map(|&tok| Ok(i32::try_from(tok)?))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    stream.memcpy_htod(&ids, &mut p.tokens.slice_mut(1..m))?;
                }
            }
        }
        stream.memcpy_htod(
            &[u32::try_from(start).context("position does not fit the kernels")?],
            &mut p.start,
        )?;
        let tv = v
            .tree
            .as_mut()
            .context("the tree verify buffers are missing")?;
        stream.memcpy_htod(&tree.conv_anc, &mut tv.conv_anc)?;
        stream.memcpy_htod(&tree.depth, &mut tv.depth)?;
        stream.memcpy_htod(&tree.attn_anc, &mut tv.attn_anc)?;
        stream.memcpy_htod(&tree.primary_child, &mut tv.primary_child)?;
        stream.memcpy_htod(&tree.secondary_child, &mut tv.secondary_child)?;
        stream.memcpy_htod(&forced_path, &mut tv.forced_path)?;
        stream.memcpy_htod(&[forced_len], &mut tv.forced_len)?;
        if let Some(sample) = p.sample.as_mut() {
            // Tree row j sits at sequence position start + depth[j] and predicts start + depth[j] + 1.
            let settings: Vec<(Sampling, usize)> = (0..m)
                .map(|j| (self.sampling, start + tree.depth[j] as usize + 1))
                .collect();
            sample.upload(&stream, &settings)?;
        }
        v.tree_active = true;
        let launched = self.launch_verify_tree(m, start);
        self.verify_buffers_mut()?.tree_active = false;
        launched?;
        self.verify_rows = m;
        self.verify_buffers_mut()?.pending = true;
        let secondary_first = tree
            .branch_parent
            .and_then(|b| usize::try_from(tree.secondary_child[b]).ok());
        Ok(PendingTreeVerify {
            rows: m,
            start,
            secondary_first,
        })
    }

    /// Waits for `pending` to finish, reads the tree verdict and winning path, and
    /// advances the model's position past the accepted nodes.
    ///
    /// # Errors
    ///
    /// Returns an error if the pending pass does not match the model's position
    /// and buffers, or if reading or decoding the verdict fails.
    pub fn finish_verify_tree(
        &mut self,
        pending: PendingTreeVerify,
    ) -> anyhow::Result<TreeVerdict> {
        let stream = Arc::clone(&self.ctx.stream);
        let (result, raw_path) = {
            let v = self.verify_buffers_mut()?;
            let result = stream.clone_dtoh(&v.result)?;
            let raw_path = stream.clone_dtoh(
                &v.tree
                    .as_ref()
                    .context("the tree verify buffers are missing")?
                    .path,
            )?;
            (result, raw_path)
        };
        self.complete_verify_tree(pending, &result, &raw_path)
    }

    /// Completes a tree verify pass from host-copied `result` (`[RESULT_LEN]`) and `raw_path`
    /// (`[VERIFY_ROWS]`) buffers, advancing the model's position past the accepted nodes.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed result words or a pass that no longer matches
    /// the model's position and buffers.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the pass by value reads each verdict once"
    )]
    pub fn complete_verify_tree(
        &mut self,
        pending: PendingTreeVerify,
        result: &[i32],
        raw_path: &[i32],
    ) -> anyhow::Result<TreeVerdict> {
        let PendingTreeVerify {
            rows: m,
            start,
            secondary_first,
        } = pending;
        ensure!(
            self.position == start && self.verify_rows == m,
            "the tree verdict belongs to another pass"
        );
        ensure!(
            result.len() >= RESULT_LEN && raw_path.len() >= VERIFY_ROWS,
            "tree verdict buffers too small ({}, {})",
            result.len(),
            raw_path.len()
        );
        self.verify_buffers_mut()?.pending = false;
        let accepted = usize::try_from(result[0])?;
        ensure!(accepted < m, "accepted {accepted} of {} tree nodes", m - 1);
        let path: Vec<usize> = raw_path[..=accepted]
            .iter()
            .map(|&n| usize::try_from(n).context("negative node index in tree path"))
            .collect::<anyhow::Result<_>>()?;
        let ids = |r: &[i32]| -> anyhow::Result<Vec<u32>> {
            r.iter()
                .map(|&t| u32::try_from(t).context("a negative token id"))
                .collect()
        };
        let took_secondary = secondary_first.is_some_and(|s| path.contains(&s));
        self.position = start + accepted + 1;
        Ok(TreeVerdict {
            accepted,
            path,
            tokens: ids(&result[1..=m])?,
            argmax: ids(&result[1 + VERIFY_ROWS..1 + VERIFY_ROWS + m])?,
            took_secondary,
        })
    }

    /// Device buffer holding the winning tree node path (`I32 [VERIFY_ROWS]`) written by the
    /// last [`Self::start_verify_tree`], for async copy on a dedicated copy stream.
    ///
    /// # Errors
    ///
    /// Returns an error if tree verify buffers are unavailable.
    pub fn verify_tree_path_device(&self) -> anyhow::Result<CudaView<'_, i32>> {
        let p = self.verify.as_ref().context("no verify has run")?;
        let tv = p
            .verify
            .as_ref()
            .and_then(|v| v.tree.as_ref())
            .context("no tree verify has run")?;
        Ok(tv.path.slice(..))
    }

    /// The compacted winning-branch feature taps of the last [`Self::start_verify_tree`],
    /// BF16 `[rows, taps, 2304]`, where rows `0..=accepted` hold the winning path in depth
    /// order so [`crate::draft::Draft::set_round_inputs_kept`] commits them directly.
    ///
    /// # Errors
    ///
    /// Returns an error if tree verify buffers are unavailable.
    pub fn verify_tree_taps(&self) -> anyhow::Result<CudaView<'_, bf16>> {
        let p = self.verify.as_ref().context("no verify has run")?;
        let tv = p
            .verify
            .as_ref()
            .and_then(|v| v.tree.as_ref())
            .context("no tree verify has run")?;
        let row_len = p.tap_layout.len() * self.ctx.hidden();
        Ok(tv.taps_compact.slice(..self.verify_rows * row_len))
    }

    fn ensure_verify_tree(&mut self) -> anyhow::Result<()> {
        let stream = Arc::clone(&self.ctx.stream);
        let hidden = self.ctx.hidden();
        let visits = &self.visits;
        let p = self
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        let tap_count = p.tap_layout.len();
        let v = p
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        if v.tree.is_none() {
            v.tree = Some(TreeVerifyBuffers::new(&stream, visits, tap_count, hidden)?);
        }
        Ok(())
    }

    /// Replays the tree-verify CUDA graph for `m` nodes, capturing it first if needed.
    fn launch_verify_tree(&mut self, m: usize, start: usize) -> anyhow::Result<()> {
        if self.verify_tree_graphs[m - 1].is_none() {
            let stream = Arc::clone(&self.ctx.stream);
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let enqueued = self.enqueue_verify(m, start);
            let graph = stream.end_capture(CUgraphInstantiate_flags(0));
            enqueued.context("capturing the tree verify pass")?;
            let graph = graph?.context("the tree verify capture recorded no work")?;
            graph.upload()?;
            self.verify_tree_graphs[m - 1] = Some(StepGraph(graph));
        }
        let graph = self.verify_tree_graphs[m - 1]
            .as_ref()
            .context("the tree verify graph is missing")?;
        graph.0.launch()?;
        Ok(())
    }
}
