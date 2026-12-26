//! Host-memory tier of the prefix cache.
//!
//! A slot keeps the state of one conversation. Before another prompt takes the slot or its KV rows,
//! [`HostCache`] copies that state to host memory, and a prompt that continues the conversation gets
//! it back instead of a prefill. A saved conversation holds everything the slot held: the global KV
//! rows, and the sliding-window rings, recurrent state and drafter rings after its last token
//! (`tail`), plus the slot's newest prefix snapshots. So a restore leaves the slot as it was.
//!
//! KV rows are immutable once written, so they are kept in chunks. A restored conversation that is
//! saved again copies only the rows it added.

use std::{
    collections::HashSet,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, ensure};

use super::{DecoderBackend, GenericDecoderEngine};
use crate::kv_pool::{EvictedConversation, KV_CHUNK_ROWS, KvChunk, SwaPrefixSnapshot};

/// Snapshots kept with a conversation besides its tail: as many as one turn takes.
const MAX_SNAPSHOTS: usize = 3;

/// A prompt may differ from the one before it in this many last tokens, those that open the reply.
const REPLY_HEADER_TOKENS: usize = 8;

/// Largest automatic budget.
const AUTO_MAX_BYTES: usize = 8 << 30;

/// Settings of the host cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCacheConfig {
    /// Most host memory it may hold. `None` allows a quarter of the memory that is free at the
    /// time, at most 8 GiB across the process (divided equally across `replica_count`).
    pub max_bytes: Option<usize>,
    /// Shortest conversation worth keeping. An eighth of it is the smallest gain that is worth a
    /// copy.
    pub min_tokens: usize,
    /// Optional idle expiry duration matching `--prefix-cache-ttl`.
    pub ttl: Option<Duration>,
    /// Number of data-parallel replicas sharing the automatic host-memory ceiling (`>= 1`).
    pub replica_count: usize,
}

impl Default for HostCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: None,
            min_tokens: 512,
            ttl: None,
            replica_count: 1,
        }
    }
}

/// A conversation in host memory.
#[derive(Debug)]
struct SavedConversation {
    tokens: Vec<u32>,
    prompt_len: usize,
    /// Global KV rows of `tokens`; every chunk but the last holds [`KV_CHUNK_ROWS`].
    chunks: Vec<Arc<KvChunk>>,
    /// Snapshots of proper prefixes of `tokens`, shortest first.
    snaps: Vec<SwaPrefixSnapshot>,
    /// State after the last token, for models that have any besides the global KV rows.
    tail: Option<SwaPrefixSnapshot>,
    /// Last insertion or reuse timestamp, used for TTL expiry.
    last_used: Instant,
}

/// How much of a [`SavedConversation`] a prompt can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Reuse {
    len: usize,
    /// Index into `snaps`, or `None` for the tail.
    snap: Option<usize>,
}

/// A saved conversation taken out of the pool to restore it.
#[derive(Debug)]
pub(super) struct TakenConversation {
    saved: SavedConversation,
    reuse: Reuse,
}

impl SavedConversation {
    /// The longest usable prefix of `key` with at most `max_len` tokens. Same rules as
    /// [`crate::kv_pool::SharedKvSpanPool::plan_prefix_reuse`]: the tail can be rewound only while
    /// the conversation fits the sliding `window`.
    fn reuse(&self, key: &[u32], max_len: usize, window: usize) -> Option<Reuse> {
        let shared = common_prefix_len(&self.tokens, key).min(max_len);
        let len = self.tokens.len();
        if shared > 0 && (shared == len || len <= window) {
            return Some(Reuse {
                len: shared,
                snap: None,
            });
        }
        let snap = self.snaps.iter().rposition(|s| s.tokens.len() <= shared)?;
        Some(Reuse {
            len: self.snaps[snap].tokens.len(),
            snap: Some(snap),
        })
    }

    /// Bytes besides the chunks, which conversations can share.
    fn own_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self
                .snaps
                .iter()
                .chain(&self.tail)
                .map(crate::kv_pool::PrefixSnapshot::byte_size)
                .sum::<usize>()
    }
}

/// Bounded pool of conversations in host memory.
#[derive(Debug)]
pub(super) struct HostCache {
    config: HostCacheConfig,
    /// Bytes per token position of every global KV plane.
    row_bytes: Vec<usize>,
    /// Least recently used first.
    saved: Vec<SavedConversation>,
    warned_too_large: bool,
}

impl HostCache {
    const fn min_gain(&self) -> usize {
        self.config.min_tokens / 8
    }

    /// Drops entries that have been idle longer than `config.ttl`.
    fn prune_expired(&mut self, now: Instant) {
        let Some(ttl) = self.config.ttl else {
            return;
        };
        self.saved
            .retain(|c| now.saturating_duration_since(c.last_used) <= ttl);
    }

    /// Evicts least-recently-used entries until `used_bytes(held) <= budget`.
    fn trim_to_budget(&mut self, held: Option<&SavedConversation>) {
        let budget = self.budget();
        let others: Vec<&SavedConversation> = held.into_iter().collect();
        while !self.saved.is_empty() && self.used_bytes(&others) > budget {
            self.saved.remove(0);
        }
    }

    /// The conversation that `key` can reuse most of (ignoring expired entries).
    fn best(
        &self,
        key: &[u32],
        max_len: usize,
        window: usize,
        now: Instant,
    ) -> Option<(usize, Reuse)> {
        self.saved
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                self.config
                    .ttl
                    .is_none_or(|ttl| now.saturating_duration_since(c.last_used) <= ttl)
            })
            .filter_map(|(i, c)| Some((i, c.reuse(key, max_len, window)?)))
            .max_by_key(|&(i, reuse)| (reuse.len, i))
    }

    /// Bytes held by the pool and `others`, counting shared chunks once.
    fn used_bytes(&self, others: &[&SavedConversation]) -> usize {
        let mut seen = HashSet::new();
        others
            .iter()
            .copied()
            .chain(&self.saved)
            .map(|c| {
                let chunks: usize = c
                    .chunks
                    .iter()
                    .filter(|chunk| seen.insert(Arc::as_ptr(chunk)))
                    .map(|chunk| chunk.data.len())
                    .sum();
                chunks + c.own_bytes()
            })
            .sum()
    }

    /// Removes older saves of the conversation `tokens` and returns only snapshots whose prefix
    /// shares exact `Arc<KvChunk>` provenance with `inherited_chunks` (never mixing snapshots from
    /// independent floating-point executions).
    fn supersede(
        &mut self,
        tokens: &[u32],
        inherited_chunks: &[Arc<KvChunk>],
    ) -> Vec<SwaPrefixSnapshot> {
        let mut snaps = Vec::new();
        for i in (0..self.saved.len()).rev() {
            let old = &self.saved[i];
            let shared = common_prefix_len(&old.tokens, tokens);
            if shared + REPLY_HEADER_TOKENS >= old.prompt_len && shared * 2 >= old.tokens.len() {
                let old = self.saved.remove(i);
                let shared_chunk_rows = old
                    .chunks
                    .iter()
                    .zip(inherited_chunks)
                    .take_while(|(a, b)| Arc::ptr_eq(a, b))
                    .map(|(c, _)| c.rows)
                    .sum::<usize>();
                let proven_len = shared.min(shared_chunk_rows);
                if proven_len > 0 {
                    let states = old.snaps.into_iter().chain(old.tail);
                    snaps.extend(states.filter(|s| s.tokens.len() <= proven_len));
                }
            }
        }
        snaps
    }

    fn budget(&self) -> usize {
        budget_for_available(
            self.used_bytes(&[]),
            available_memory_bytes(),
            self.config.max_bytes,
            self.config.replica_count,
        )
    }
}

impl<B: DecoderBackend> GenericDecoderEngine<B> {
    /// Keeps conversations that lose their slot in host memory, or stops doing so with `None`.
    /// Returns `false`, and changes nothing, if this backend or model cannot save its state.
    pub fn set_host_cache(&mut self, config: Option<HostCacheConfig>) -> bool {
        let Some(config) = config else {
            self.host_cache = None;
            self.slots.keep_evicted = false;
            return true;
        };
        if self.backend.has_remote_snapshots() {
            return false;
        }
        let Some(row_bytes) = self.backend.global_kv_row_bytes() else {
            return false;
        };
        self.host_cache = Some(HostCache {
            config,
            row_bytes,
            saved: Vec::new(),
            warned_too_large: false,
        });
        self.slots.keep_evicted = true;
        true
    }

    /// Most bytes the host cache may hold now, 0 without one.
    #[must_use]
    pub fn host_cache_budget(&self) -> usize {
        self.host_cache.as_ref().map_or(0, HostCache::budget)
    }

    /// Bytes the host cache holds.
    #[must_use]
    pub fn host_cache_bytes(&self) -> usize {
        self.host_cache.as_ref().map_or(0, |h| h.used_bytes(&[]))
    }

    /// Makes room for `extra` more tokens in `slot`, saving the idle conversations this evicts.
    pub(super) fn grow_slot(&mut self, slot: usize, extra: usize) -> Result<()> {
        let grown = self.slots.ensure_slot_growth(slot, extra);
        self.save_evicted(None);
        grown
    }

    /// The slot of `free` for a prompt with cache key `key`. A prompt that continues a saved
    /// conversation takes the slot that is cheapest to lose.
    pub(super) fn pick_slot_for(&self, free: &[usize], key: &[u32]) -> usize {
        let window = self.rewind_window();
        let now = Instant::now();
        if let Some(host) = &self.host_cache
            && let Some((_, saved)) = host.best(key, key.len().saturating_sub(1), window, now)
        {
            let live = free
                .iter()
                .map(|&slot| self.slots.feasible_prefix_reuse(slot, key, window))
                .max()
                .unwrap_or(0);
            if saved.len >= live + host.min_gain() {
                return self.slots.pick_slot(free, &[], window);
            }
        }
        self.slots.pick_slot(free, key, window)
    }

    /// Whether losing `tokens` of a conversation is worth a copy.
    pub(super) fn worth_saving(&self, tokens: usize) -> bool {
        self.host_cache
            .as_ref()
            .is_some_and(|host| tokens >= host.config.min_tokens)
    }

    /// Takes the saved conversation that `key` continues, if it beats the `live` tokens that the
    /// slot itself can reuse. Hand it to [`Self::restore_saved`] or [`Self::put_back`].
    pub(super) fn take_saved(&mut self, key: &[u32], live: usize) -> Option<TakenConversation> {
        let window = self.rewind_window();
        let now = Instant::now();
        let host = self.host_cache.as_mut()?;
        host.prune_expired(now);
        host.trim_to_budget(None);
        let (index, reuse) = host.best(key, key.len().saturating_sub(1), window, now)?;
        (reuse.len >= live + host.min_gain()).then(|| TakenConversation {
            saved: host.saved.remove(index),
            reuse,
        })
    }

    /// Returns a conversation from [`Self::take_saved`] to the pool as the most recently used.
    pub(super) fn put_back(&mut self, taken: Option<TakenConversation>) {
        if let (Some(host), Some(mut taken)) = (&mut self.host_cache, taken) {
            taken.saved.last_used = Instant::now();
            host.saved.push(taken.saved);
        }
    }

    /// Copies `taken` into the empty `slot` and returns how many tokens it now holds: 0 if that
    /// failed, so the caller prefills everything.
    pub(super) fn restore_saved(&mut self, slot: usize, taken: TakenConversation) -> usize {
        let start = Instant::now();
        match self.try_restore(slot, &taken) {
            Ok(()) => {
                let len = taken.reuse.len;
                eprintln!(
                    "[host-cache] restored {len} tokens in {:.1} ms",
                    start.elapsed().as_secs_f64() * 1e3
                );
                self.put_back(Some(taken));
                len
            }
            Err(e) => {
                eprintln!("[host-cache] dropped a conversation that did not restore: {e:#}");
                // The slot is still empty, and keeps the span it has for the prompt.
                self.backend.set_dflash_ctx_len(slot, 0);
                self.backend.on_slot_reset(slot);
                0
            }
        }
    }

    fn try_restore(&mut self, slot: usize, taken: &TakenConversation) -> Result<()> {
        let TakenConversation { saved, reuse } = taken;
        let row_bytes = self.backend.global_kv_row_bytes();
        let host = self.host_cache.as_ref().context("no host cache")?;
        ensure!(
            row_bytes.as_ref() == Some(&host.row_bytes),
            "the KV layout changed"
        );
        let position_bytes: usize = host.row_bytes.iter().sum();
        let base = self.slots[slot].global_base;
        ensure!(
            base + reuse.len <= self.slots[slot].global_end,
            "slot {slot} has no room for {} tokens",
            reuse.len
        );
        for (i, chunk) in saved.chunks.iter().enumerate() {
            let first = i * KV_CHUNK_ROWS;
            if first >= reuse.len {
                break;
            }
            ensure!(
                chunk.data.len() == chunk.rows * position_bytes,
                "chunk {i} has the wrong size"
            );
            let rows = chunk.rows.min(reuse.len - first);
            self.backend.restore_global_kv_from_host(
                base + first,
                rows,
                chunk.rows,
                &chunk.data,
            )?;
        }
        let state = reuse
            .snap
            .map_or(saved.tail.as_ref(), |i| Some(&saved.snaps[i]));
        if let Some(state) = state {
            ensure!(
                self.state_layout(slot).fits(state),
                "the ring or recurrent state layout changed"
            );
            self.backend.restore_swa_snapshot_from_host(slot, state)?;
        }
        self.backend.set_dflash_ctx_len(slot, reuse.len);
        let st = &mut self.slots[slot];
        st.live_tokens.clear();
        st.live_tokens.extend_from_slice(&saved.tokens[..reuse.len]);
        st.host_chunks = saved.chunks.iter().map(Arc::downgrade).collect();
        st.truncate(reuse.len);
        Ok(())
    }

    /// Saves the conversations that the pool evicted. Must run before the next forward pass. `held`
    /// counts against the budget.
    pub(super) fn save_evicted(&mut self, held: Option<&TakenConversation>) {
        for conversation in std::mem::take(&mut self.slots.evicted) {
            let start = Instant::now();
            let tokens = conversation.tokens.len();
            match self.save(conversation, held.map(|h| &h.saved)) {
                Ok(true) => eprintln!(
                    "[host-cache] kept {tokens} tokens in {:.1} ms, now {:.0} MiB",
                    start.elapsed().as_secs_f64() * 1e3,
                    self.host_cache_bytes() as f64 / f64::from(1 << 20),
                ),
                Ok(false) => {}
                Err(e) => eprintln!("[host-cache] could not keep {tokens} tokens: {e:#}"),
            }
        }
    }

    /// Copies `conversation` into the pool. Returns `false` if it is not worth it or does not fit.
    #[expect(
        clippy::too_many_lines,
        reason = "validates TTL/budget, merges provenance-matched snapshots, copies new KV chunks, and updates slot handles"
    )]
    fn save(
        &mut self,
        conversation: EvictedConversation,
        held: Option<&SavedConversation>,
    ) -> Result<bool> {
        let window = self.rewind_window();
        let layout = self.state_layout(conversation.slot);
        let now = Instant::now();
        let Some(host) = self.host_cache.as_mut() else {
            return Ok(false);
        };
        host.prune_expired(now);
        host.trim_to_budget(held);
        let EvictedConversation {
            slot,
            global_base,
            tokens,
            prompt_len,
            mut snaps,
            host_chunks,
        } = conversation;
        let len = tokens.len();
        let covers = |reuse: Reuse| reuse.len + host.min_gain() > len;
        if len < host.config.min_tokens
            || held
                .and_then(|c| c.reuse(&tokens, len, window))
                .is_some_and(covers)
        {
            return Ok(false);
        }
        if let Some((i, reuse)) = host.best(&tokens, len, window, now)
            && covers(reuse)
        {
            let mut saved = host.saved.remove(i);
            saved.last_used = now;
            host.saved.push(saved);
            return Ok(false);
        }

        let budget = host.budget();
        let room = budget.saturating_sub(held.map_or(0, |c| {
            c.chunks.iter().map(|chunk| chunk.data.len()).sum::<usize>() + c.own_bytes()
        }));
        let position_bytes: usize = host.row_bytes.iter().sum();
        let state_bytes = layout.byte_size() + len * 4 + 1;
        let needed = |snaps: usize| len * (position_bytes + 4) + (snaps + 1) * state_bytes;
        if needed(0) > room {
            if needed(0) > budget && !host.warned_too_large {
                host.warned_too_large = true;
                eprintln!(
                    "[host-cache] a conversation of {len} tokens needs {:.2} GiB, more than the budget of {:.2} GiB",
                    needed(0) as f64 / f64::from(1 << 30),
                    budget as f64 / f64::from(1 << 30),
                );
            }
            return Ok(false);
        }

        // Holds the chunks that an older save shares with this one, before that save goes.
        let mut chunks: Vec<Arc<KvChunk>> = host_chunks.iter().map_while(Weak::upgrade).collect();
        let max_full_chunks = len / KV_CHUNK_ROWS;
        chunks.truncate(max_full_chunks);
        snaps.retain(|s| tokens.starts_with(&s.tokens));
        snaps.extend(host.supersede(&tokens, &chunks));
        snaps.sort_by_key(|s| s.tokens.len());
        snaps.dedup_by_key(|s| s.tokens.len());
        let tail = snaps.pop_if(|s| s.tokens.len() == len);
        let spare = if len <= window { 0 } else { MAX_SNAPSHOTS };
        snaps.drain(..snaps.len().saturating_sub(spare));

        while !snaps.is_empty() && needed(snaps.len()) > room {
            snaps.remove(0);
        }
        let copied = chunks.len() * KV_CHUNK_ROWS;
        let mut new_bytes = len.saturating_sub(copied) * position_bytes;
        if tail.is_none() {
            new_bytes += state_bytes;
        }
        let mut new = SavedConversation {
            tokens,
            prompt_len,
            chunks,
            snaps,
            tail,
            last_used: now,
        };
        let others: Vec<&SavedConversation> = held.into_iter().chain([&new]).collect();
        while !host.saved.is_empty() && host.used_bytes(&others) + new_bytes > budget {
            host.saved.remove(0);
        }

        if position_bytes > 0 {
            for first in (copied..len).step_by(KV_CHUNK_ROWS) {
                let rows = KV_CHUNK_ROWS.min(len - first);
                let mut data = zeroed(rows * position_bytes)?;
                self.backend
                    .copy_global_kv_to_host(global_base + first, rows, &mut data)?;
                new.chunks.push(Arc::new(KvChunk { rows, data }));
            }
        }
        if new.tail.is_none() && layout.byte_size() > 0 {
            let mut state = layout.allocate()?;
            state.tokens.extend_from_slice(&new.tokens);
            self.backend.copy_swa_snapshot_to_host(slot, &mut state)?;
            new.tail = Some(state);
        }
        let st = &mut self.slots[slot];
        if st.global_base == global_base && st.live_tokens == new.tokens {
            // The slot keeps a prefix of this conversation, see `SharedKvSpanPool::evict_past`.
            st.host_chunks = new.chunks.iter().map(Arc::downgrade).collect();
            st.host_chunks.truncate(len / KV_CHUNK_ROWS);
        }
        if let Some(host) = &mut self.host_cache {
            host.saved.push(new);
        }
        Ok(true)
    }

    fn state_layout(&self, slot: usize) -> StateLayout {
        let (swa_layers, swa_bytes) = self.backend.swa_snapshot_layout(slot);
        StateLayout {
            swa: vec![swa_bytes; swa_layers],
            recurrent: self.backend.mamba_snapshot_layout(slot),
            draft: self.backend.dflash_snapshot_layer_bytes(),
        }
    }
}

/// Byte sizes of the buffers in a slot's [`SwaPrefixSnapshot`].
struct StateLayout {
    swa: Vec<usize>,
    recurrent: Vec<(usize, usize)>,
    draft: Vec<usize>,
}

impl StateLayout {
    fn byte_size(&self) -> usize {
        2 * self.swa.iter().sum::<usize>()
            + 2 * self.draft.iter().sum::<usize>()
            + self.recurrent.iter().map(|(c, s)| c + s).sum::<usize>()
    }

    fn allocate(&self) -> Result<SwaPrefixSnapshot> {
        let buffers =
            |sizes: &mut dyn Iterator<Item = usize>| sizes.map(zeroed).collect::<Result<Vec<_>>>();
        Ok(SwaPrefixSnapshot {
            tokens: Vec::new(),
            swa_k: buffers(&mut self.swa.iter().copied())?,
            swa_v: buffers(&mut self.swa.iter().copied())?,
            mamba_conv: buffers(&mut self.recurrent.iter().map(|&(conv, _)| conv))?,
            mamba_ssm: buffers(&mut self.recurrent.iter().map(|&(_, ssm)| ssm))?,
            dflash_k: buffers(&mut self.draft.iter().copied())?,
            dflash_v: buffers(&mut self.draft.iter().copied())?,
            remote_snap_id: 0,
        })
    }

    fn fits(&self, state: &SwaPrefixSnapshot) -> bool {
        let same = |buffers: &[Vec<u8>], sizes: &mut dyn Iterator<Item = usize>| {
            buffers.iter().map(Vec::len).eq(sizes)
        };
        same(&state.swa_k, &mut self.swa.iter().copied())
            && same(&state.swa_v, &mut self.swa.iter().copied())
            && same(
                &state.mamba_conv,
                &mut self.recurrent.iter().map(|&(conv, _)| conv),
            )
            && same(
                &state.mamba_ssm,
                &mut self.recurrent.iter().map(|&(_, ssm)| ssm),
            )
            && same(&state.dflash_k, &mut self.draft.iter().copied())
            && same(&state.dflash_v, &mut self.draft.iter().copied())
    }
}

/// `len` zero bytes, or an error where `vec!` would abort.
fn zeroed(len: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .with_context(|| format!("allocating {len} bytes of host memory"))?;
    data.resize(len, 0);
    Ok(data)
}

/// Length of the common prefix of `a` and `b`.
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Host memory that new allocations can use without swapping.
#[cfg(target_os = "macos")]
fn available_memory_bytes() -> Option<usize> {
    use std::ffi::{CStr, c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    fn read<const N: usize>(name: &CStr) -> Option<[u8; N]> {
        let mut value = [0u8; N];
        let mut len = N;
        // SAFETY: `name` is NUL-terminated, `value` holds `len` writable bytes, and a null `new`
        // makes this a read.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                value.as_mut_ptr().cast(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (status == 0 && len == N).then_some(value)
    }
    let total = u64::from_ne_bytes(read(c"hw.memsize")?);
    // The share of memory, in percent, that the kernel counts as available.
    let percent = u32::from_ne_bytes(read(c"kern.memorystatus_level")?);
    usize::try_from(total / 100 * u64::from(percent.min(100))).ok()
}

/// Pure budget calculation for a given pool usage, probed available memory, explicit cap, and
/// data-parallel replica count.
fn budget_for_available(
    used_bytes: usize,
    available_bytes: Option<usize>,
    max_bytes: Option<usize>,
    replica_count: usize,
) -> usize {
    if let Some(explicit) = max_bytes {
        return explicit;
    }
    let free = available_bytes.unwrap_or(0);
    let aggregate = (used_bytes.saturating_add(free) / 4).min(AUTO_MAX_BYTES);
    aggregate / replica_count.max(1)
}

/// Host memory that new allocations can use without swapping, inside this process's cgroup and
/// ancestor cgroups.
#[cfg(not(target_os = "macos"))]
fn available_memory_bytes() -> Option<usize> {
    let mut best = siphon::models::qwen4::available_host_ram_bytes()?;
    let read_dir = |dir: &std::path::Path| -> Option<usize> {
        let max: usize = std::fs::read_to_string(dir.join("memory.max"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let current: usize = std::fs::read_to_string(dir.join("memory.current"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        Some(max.saturating_sub(current))
    };
    let root = std::path::Path::new("/sys/fs/cgroup");
    if let Some(left) = read_dir(root) {
        best = best.min(left);
    }
    if let Ok(proc_cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in proc_cg.lines() {
            let Some(rel) = line.strip_prefix("0::/") else {
                continue;
            };
            let mut cur = root.join(rel);
            while cur.starts_with(root) && cur != root {
                if let Some(left) = read_dir(&cur) {
                    best = best.min(left);
                }
                let Some(parent) = cur.parent() else {
                    break;
                };
                cur = parent.to_path_buf();
            }
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use siphon::{BatchModel as _, DecoderArchSpec};

    use super::*;
    use crate::{
        decoder_engine::tests::{MockDecoderBackend, greedy},
        dflash2_generic::Dflash2Spec,
    };

    const WINDOW: usize = 8;

    fn engine(streams: usize, max_bytes: usize) -> GenericDecoderEngine<MockDecoderBackend> {
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "gemma3_text",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 64,
                "sliding_window": 8,
                "sliding_window_pattern": 6
            }"#,
        )
        .unwrap();
        let draft = Dflash2Spec {
            block_size: 4,
            num_draft_tokens: 3,
            selector_top_k: 16,
        };
        let backend = MockDecoderBackend::with_dflash(spec, streams, Some(draft));
        let mut engine = GenericDecoderEngine::from_backend(backend, 4096, streams, 8).unwrap();
        assert!(engine.set_host_cache(Some(HostCacheConfig {
            max_bytes: Some(max_bytes),
            min_tokens: 16,
            ..HostCacheConfig::default()
        })));
        engine
    }

    fn prompt(conversation: usize, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| ((conversation * 17 + i * 5) % 64) as u32)
            .collect()
    }

    /// Prefills `prompt` in slot 0 and returns how much of it was cached.
    fn run(engine: &mut GenericDecoderEngine<MockDecoderBackend>, prompt: &[u32]) -> usize {
        let result = engine.prefill_slot_cached(0, prompt, prompt, &[], &[], greedy());
        engine.release_slot(0);
        result.unwrap().cached_tokens
    }

    #[test]
    fn failed_copies_cost_a_prefill_and_nothing_else() {
        let mut engine = engine(1, 1 << 20);
        let (a, b) = (prompt(1, 100), prompt(2, 100));
        run(&mut engine, &a);
        engine.backend_mut().fail_copies = true;
        assert_eq!(run(&mut engine, &b), 0);
        assert_eq!(engine.host_cache_bytes(), 0, "a failed save leaves nothing");
        engine.backend_mut().fail_copies = false;
        assert_eq!(run(&mut engine, &a), 0);
        assert_eq!(run(&mut engine, &b), 99, "the next save works");

        engine.backend_mut().fail_copies = true;
        assert_eq!(run(&mut engine, &a), 0, "a failed restore prefills");
        let base = engine.slots[0].global_base;
        assert_eq!(engine.backend().global[base..base + 100], a);
        engine.backend_mut().fail_copies = false;
        assert_eq!(run(&mut engine, &a), 99);
    }

    #[test]
    fn a_failed_forward_pass_is_not_saved() {
        let mut engine = engine(1, 1 << 20);
        let (a, b) = (prompt(1, 100), prompt(2, 100));
        run(&mut engine, &a);
        let mut longer = a.clone();
        longer.extend(prompt(3, 40));
        engine.backend_mut().fail_forward = true;
        let failed = engine.prefill_slot_cached(0, &longer, &longer, &[], &[], greedy());
        assert!(failed.is_err());
        engine.release_slot(0);
        engine.backend_mut().fail_forward = false;
        run(&mut engine, &b);
        assert_eq!(run(&mut engine, &longer), 0);
    }

    #[test]
    fn allocation_failure_is_an_error() {
        assert!(zeroed(isize::MAX as usize).is_err());
    }

    #[test]
    fn a_restored_conversation_is_saved_again_by_its_new_rows_only() {
        let mut engine = engine(1, 1 << 20);
        let mut a = prompt(1, 2 * KV_CHUNK_ROWS + 10);
        let b = prompt(2, 100);
        run(&mut engine, &a);
        run(&mut engine, &b);
        let chunks = |engine: &GenericDecoderEngine<MockDecoderBackend>| -> Vec<_> {
            let host = engine.host_cache.as_ref().unwrap();
            let long = host.saved.iter().max_by_key(|c| c.tokens.len()).unwrap();
            long.chunks.iter().map(Arc::downgrade).collect()
        };
        let before = chunks(&engine);
        a.extend(prompt(4, 50));
        assert_eq!(run(&mut engine, &a), 2 * KV_CHUNK_ROWS + 10);
        assert_eq!(run(&mut engine, &b), 99);
        let after = chunks(&engine);
        let shared: Vec<bool> = before
            .iter()
            .zip(&after)
            .map(|(a, b)| a.ptr_eq(b))
            .collect();
        assert_eq!(shared, [true, true, false], "all full chunks are shared");
        let host = engine.host_cache.as_ref().unwrap();
        let longs = host.saved.iter().filter(|c| c.tokens.len() > 1000).count();
        assert_eq!(longs, 1, "the older save gave way");
    }

    #[test]
    fn a_prompt_that_shares_only_the_start_saves_the_rest() {
        let mut engine = engine(1, 1 << 20);
        let a = prompt(1, 200);
        let run = |engine: &mut GenericDecoderEngine<_>, prompt: &[u32]| {
            let result = engine.prefill_slot_cached(0, prompt, prompt, &[], &[100], greedy());
            engine.release_slot(0);
            result.unwrap().cached_tokens
        };
        run(&mut engine, &a);
        let mut b = a[..100].to_vec();
        b.extend(prompt(5, 60));
        assert_eq!(run(&mut engine, &b), 100, "reuses the start in place");
        let mut next = a.clone();
        next.push(9);
        assert_eq!(run(&mut engine, &next), 200, "the longer one comes back");
    }

    /// Four streams start, cancel, decode and fail at random over conversations that outgrow both
    /// the KV pool and the budget. After every admission the slot must hold exactly its prompt.
    #[test]
    fn random_traffic_never_restores_another_state() {
        let budget = 40_000;
        let mut engine = engine(4, budget);
        let mut seed = 1u64;
        let mut random = move |n: usize| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        let mut conversations: Vec<Vec<u32>> = (0..12).map(|c| prompt(c, 20 + c * 130)).collect();
        // Per slot: the conversation and whether its prefill is done.
        let mut running: [Option<(usize, bool)>; 4] = [None; 4];
        let (mut hits, mut restores) = (0, 0);
        for step in 0..200_000 {
            engine.backend_mut().fail_copies = random(50) == 0;
            let free: Vec<usize> = (0..4).filter(|&s| running[s].is_none()).collect();
            if !free.is_empty() && random(3) == 0 {
                let c = random(conversations.len());
                let key = &conversations[c];
                let slot = engine.pick_slot(&free, key);
                assert!(free.contains(&slot));
                if !engine.can_admit(slot, key.len()) {
                    continue;
                }
                let live = engine.slots.plan_prefix_reuse(slot, key, WINDOW).len();
                engine
                    .start_prefill(slot, key, key, &[], &[key.len() / 2], greedy())
                    .unwrap();
                let st = &engine.slots[slot];
                let cached = st.pos;
                hits += usize::from(cached > 0);
                restores += usize::from(cached > live);
                assert_eq!(st.live_tokens, key[..cached], "step {step}");
                let rows = st.global_base..st.global_base + cached;
                assert_eq!(engine.backend().dflash_ctx_len[slot], cached);
                if cached > 0 {
                    assert_eq!(engine.backend().global[rows], key[..cached], "step {step}");
                    let ring = &engine.backend().slot_swa_state[slot];
                    let last = u64::from_le_bytes(ring[..8].try_into().unwrap()) as usize;
                    let token = u32::from_le_bytes(ring[8..12].try_into().unwrap());
                    assert!(
                        last < WINDOW || (last + 1, token) == (cached, key[cached - 1]),
                        "step {step}: the ring ends at {last}, not at {cached}"
                    );
                }
                running[slot] = Some((c, false));
                assert!(engine.host_cache_bytes() <= budget, "step {step}");
            }
            let slot = random(4);
            let Some((c, prefilled)) = running[slot] else {
                continue;
            };
            if random(40) == 0 {
                engine.release_slot(slot);
                running[slot] = None;
            } else if !prefilled {
                if engine.resume_prefill(slot).unwrap().is_some() {
                    running[slot] = Some((c, true));
                }
            } else if random(10) > 0 {
                let token = random(64) as u32;
                if engine.step_batch(&[slot], &[token], &[greedy()]).is_err() {
                    engine.release_slot(slot);
                    running[slot] = None;
                }
            } else {
                // The next turn keeps the reply, or starts over once it is long.
                let live = engine.slots[slot].live_tokens.clone();
                conversations[c] = if live.len() > 1800 {
                    prompt(c + step, 20 + random(1500))
                } else {
                    live.into_iter().chain([step as u32 % 64]).collect()
                };
                engine.release_slot(slot);
                running[slot] = None;
            }
            assert!(engine.host_cache_bytes() <= budget, "step {step}");
            for st in engine.slots.as_slice() {
                let rows = st.global_base..st.global_base + st.live_tokens.len();
                assert!(
                    st.live_tokens.is_empty() || engine.backend().global[rows] == st.live_tokens,
                    "step {step}: another slot wrote these rows"
                );
            }
        }
        assert!(
            hits > 100 && restores > 100,
            "{hits} hits, {restores} restores"
        );
    }

    #[test]
    fn the_automatic_budget_is_bounded() {
        assert_eq!(budget_for_available(0, None, None, 1), 0);
        assert_eq!(budget_for_available(0, Some(0), None, 1), 0);
        assert_eq!(budget_for_available(0, Some(4 << 30), None, 1), 1 << 30);
        assert_eq!(
            budget_for_available(0, Some(64 << 30), None, 1),
            AUTO_MAX_BYTES
        );
        assert_eq!(
            budget_for_available(0, Some(64 << 30), None, 4),
            AUTO_MAX_BYTES / 4
        );
        assert_eq!(budget_for_available(0, Some(0), Some(1234), 4), 1234);
    }

    #[test]
    fn verify_target_rollback_across_chunk_boundary_drops_stale_chunks() {
        use crate::spec_session::VerifyTarget as _;

        // Global-GQA model (no sliding window, no drafter): rewind happens in place, so
        // VerifyTarget::rollback_to must truncate `host_chunks` via `rollback_slot`.
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 64
            }"#,
        )
        .unwrap();
        let backend = MockDecoderBackend::with_dflash(spec, 1, None);
        let mut engine = GenericDecoderEngine::from_backend(backend, 4096, 1, 64).unwrap();
        assert!(engine.set_host_cache(Some(HostCacheConfig {
            max_bytes: Some(1 << 20),
            min_tokens: 16,
            ..HostCacheConfig::default()
        })));
        let a = prompt(1, 2 * KV_CHUNK_ROWS);
        let b = prompt(2, 100);
        run(&mut engine, &a);
        run(&mut engine, &b);
        // Restore `a` into slot 0, then advance by 1 token.
        let mut a_ext = a.clone();
        a_ext.push(7);
        engine
            .prefill_slot_cached(0, &a_ext, &a_ext, &[], &[], greedy())
            .unwrap();
        // Roll back across the second chunk boundary via VerifyTarget::rollback_to.
        engine.rollback_to(KV_CHUNK_ROWS + 100).unwrap();
        assert_eq!(
            engine.slots[0].host_chunks.len(),
            1,
            "second chunk must be dropped on rollback"
        );
        // Write a different continuation past 2*KV_CHUNK_ROWS, evict, and restore.
        let mut alt = a[..KV_CHUNK_ROWS + 100].to_vec();
        alt.extend(prompt(9, KV_CHUNK_ROWS));
        engine
            .prefill_slot_cached(0, &alt, &alt, &[], &[], greedy())
            .unwrap();
        engine.release_slot(0);
        run(&mut engine, &b);
        let mut alt_next = alt.clone();
        alt_next.push(11);
        let cached = run(&mut engine, &alt_next);
        assert_eq!(cached, alt.len());
        let base = engine.slots[0].global_base;
        assert_eq!(
            engine.backend().global[base..base + alt.len()],
            alt,
            "restored continuation must not contain stale pre-rollback chunk rows"
        );
    }

    #[test]
    fn expired_host_entries_are_dropped_by_ttl() {
        let mut engine = engine(1, 1 << 20);
        assert!(engine.set_host_cache(Some(HostCacheConfig {
            max_bytes: Some(1 << 20),
            min_tokens: 16,
            ttl: Some(Duration::from_secs(10)),
            replica_count: 1,
        })));
        let (a, b) = (prompt(1, 100), prompt(2, 100));
        run(&mut engine, &a);
        run(&mut engine, &b);
        let host = engine.host_cache.as_mut().unwrap();
        assert_eq!(host.saved.len(), 1);
        host.saved[0].last_used = Instant::now().checked_sub(Duration::from_secs(20)).unwrap();
        assert_eq!(run(&mut engine, &a), 0, "expired host entry must not hit");
    }

    #[test]
    fn multimodal_convenience_api_keys_distinct_images_separately() {
        use siphon::{BatchMedia, vision::PreparedImage};

        let mut engine = engine(1, 1 << 20);
        let placeholder_prompt = prompt(1, 40);
        let img_a = PreparedImage {
            grid: [1, 4, 4],
            patches: vec![0.0; 16 * 1200],
            hash: [0x11; 32],
        };
        let img_b = PreparedImage {
            grid: [1, 4, 4],
            patches: vec![0.0; 16 * 1200],
            hash: [0x22; 32],
        };
        let key_a = super::super::multimodal_cache_key(
            &placeholder_prompt,
            &[BatchMedia {
                offset: 8,
                image: &img_a,
            }],
        );
        let key_b = super::super::multimodal_cache_key(
            &placeholder_prompt,
            &[BatchMedia {
                offset: 8,
                image: &img_b,
            }],
        );
        assert_ne!(key_a, key_b);
        assert_eq!(key_a[..8], key_b[..8]);
        assert_ne!(key_a[8..12], key_b[8..12]);
        assert_eq!(key_a[12..], key_b[12..]);

        // Evict image A to host cache and ensure image B cannot reuse past offset 8.
        let side = prompt(9, 40);
        engine
            .prefill_slot_cached(0, &placeholder_prompt, &key_a, &[], &[], greedy())
            .unwrap();
        engine.release_slot(0);
        run(&mut engine, &side);
        let res_b = engine
            .prefill_slot_cached(0, &placeholder_prompt, &key_b, &[], &[], greedy())
            .unwrap();
        engine.release_slot(0);
        assert!(
            res_b.cached_tokens <= 8,
            "image B reused {} tokens from image A",
            res_b.cached_tokens
        );
    }
}
