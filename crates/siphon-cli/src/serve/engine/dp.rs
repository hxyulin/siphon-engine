//! Multi-GPU data-parallel (`DP`) prefix-cache-aware request router.
//!
//! Fans out incoming HTTP submissions across `N` independent single-device [`Engine`] replicas
//! while preserving KV prefix cache locality:
//! - Prompts are hashed in 256-token cumulative chunks via [`siphon::prefix_hash::PrefixHashes`].
//! - Each replica maintains a bounded LRU [`ReplicaPrefixIndex`] of recently routed chunk hashes.
//! - Incoming submissions prefer the replica with the longest warm prefix match whose current load
//!   (`running + waiting`) stays within `min_load + max_load_skew` (default `min_load + 2`),
//!   keeping hot system prompts pinned to warm KV caches without starving idle GPUs.
//! - Multi-choice (`n > 1`) submissions are routed atomically to one replica so sibling choices
//!   share prefill state.
//! - If a preferred replica returns [`Refused::Busy`], the router retries the next ranked replica
//!   transparently without dropping the submission.

use std::{
    collections::{HashMap, VecDeque},
    fmt::{self, Write as _},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use siphon::prefix_hash::PrefixHashes;

use super::{Engine, Job, Refused};

/// Granularity in tokens of cumulative prefix-hash chunks tracked per DP replica.
pub(crate) const PREFIX_CHUNK_TOKENS: usize = 256;
/// Maximum number of 256-token chunks hashed per prompt (covers up to 64 Ki tokens).
const MAX_PREFIX_CHUNKS: usize = 256;
/// Default bounded LRU capacity (distinct chunk hashes) tracked per replica.
const DEFAULT_MAX_PREFIX_ENTRIES_PER_REPLICA: usize = 1024;
/// Maximum allowed load skew (`load_r <= min_load + 2`) for prefix-affinity routing.
pub(crate) const DEFAULT_MAX_LOAD_SKEW: usize = 2;

/// Extracts cumulative 256-token chunk hashes from `tokens` via [`PrefixHashes`].
fn extract_chunk_hashes(tokens: &[u32]) -> Vec<u64> {
    let n_chunks = (tokens.len() / PREFIX_CHUNK_TOKENS).min(MAX_PREFIX_CHUNKS);
    if n_chunks == 0 {
        return Vec::new();
    }
    let ph = PrefixHashes::new(tokens, PREFIX_CHUNK_TOKENS, n_chunks);
    (1..=n_chunks)
        .filter_map(|chunks| ph.hash_at_chunks(chunks))
        .collect()
}

/// Bounded LRU index of cumulative 256-token prefix chunk hashes seen by one DP replica.
#[derive(Debug)]
struct ReplicaPrefixIndex {
    entries: HashMap<u64, u64>,
    lru: VecDeque<(u64, u64)>,
    clock: u64,
    capacity: usize,
}

impl ReplicaPrefixIndex {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            clock: 0,
            capacity,
        }
    }

    /// Returns the longest matched prefix length in 256-token chunks for `chunk_hashes`.
    fn matched_chunks(&self, chunk_hashes: &[u64]) -> usize {
        if self.entries.is_empty() || chunk_hashes.is_empty() {
            return 0;
        }
        chunk_hashes
            .iter()
            .rposition(|h| self.entries.contains_key(h))
            .map_or(0, |idx| idx + 1)
    }

    /// Records every chunk hash in `chunk_hashes` as recently warm on this replica, evicting
    /// least-recently-used hashes beyond `self.capacity`.
    fn record_chunks(&mut self, chunk_hashes: &[u64]) {
        if self.capacity == 0 || chunk_hashes.is_empty() {
            return;
        }
        for &hash in chunk_hashes {
            self.clock = self.clock.wrapping_add(1);
            let seq = self.clock;
            self.entries.insert(hash, seq);
            self.lru.push_back((hash, seq));
            while self.entries.len() > self.capacity {
                let Some((old_hash, old_seq)) = self.lru.pop_front() else {
                    break;
                };
                if self.entries.get(&old_hash) == Some(&old_seq) {
                    self.entries.remove(&old_hash);
                }
            }
        }
        // Periodically compact superseded queue entries so memory stays O(capacity).
        if self.lru.len() > self.capacity.saturating_mul(4).max(16) {
            self.lru.retain(|(h, seq)| self.entries.get(h) == Some(seq));
        }
    }
}

/// Prefix-cache-aware load-balancing router over `N >= 1` single-device [`Engine`] replicas.
pub(crate) struct DpRouter {
    replicas: Vec<Engine>,
    prefix_indices: Mutex<Vec<ReplicaPrefixIndex>>,
    max_load_skew: usize,
    rr_cursor: AtomicUsize,
    draining: AtomicBool,
    prefix_routed: AtomicU64,
    load_routed: AtomicU64,
    rejections: [AtomicU64; 3],
}

impl fmt::Debug for DpRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DpRouter")
            .field("replicas", &self.replicas.len())
            .field("max_load_skew", &self.max_load_skew)
            .field("draining", &self.draining.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl DpRouter {
    /// Creates a new data-parallel router over `replicas` using default prefix LRU capacity
    /// (`1024` chunks per replica) and load skew bound (`min_load + 2`).
    #[must_use]
    pub(crate) fn new(replicas: Vec<Engine>) -> Self {
        Self::with_config(
            replicas,
            DEFAULT_MAX_PREFIX_ENTRIES_PER_REPLICA,
            DEFAULT_MAX_LOAD_SKEW,
        )
    }

    /// Creates a new data-parallel router with explicit LRU capacity and load-skew bound.
    #[must_use]
    pub(crate) fn with_config(
        replicas: Vec<Engine>,
        max_entries_per_replica: usize,
        max_load_skew: usize,
    ) -> Self {
        assert!(!replicas.is_empty(), "DpRouter requires at least 1 replica");
        let prefix_indices = (0..replicas.len())
            .map(|_| ReplicaPrefixIndex::new(max_entries_per_replica))
            .collect();
        Self {
            replicas,
            prefix_indices: Mutex::new(prefix_indices),
            max_load_skew,
            rr_cursor: AtomicUsize::new(0),
            draining: AtomicBool::new(false),
            prefix_routed: AtomicU64::new(0),
            load_routed: AtomicU64::new(0),
            rejections: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    /// Number of underlying replicas managed by this router.
    #[must_use]
    pub(crate) fn num_replicas(&self) -> usize {
        self.replicas.len()
    }

    /// Minimum context window supported across all replicas.
    #[must_use]
    pub(crate) fn max_context(&self) -> usize {
        self.replicas
            .iter()
            .map(Engine::max_context)
            .min()
            .unwrap_or(0)
    }

    /// Maximum jobs accepted in a single multi-choice submission (routed atomically to one replica).
    #[must_use]
    pub(crate) fn max_jobs(&self) -> usize {
        self.replicas
            .iter()
            .map(Engine::max_jobs)
            .max()
            .unwrap_or(0)
    }

    /// Aggregate `(total_queue, total_streams)` across all replicas.
    #[must_use]
    pub(crate) fn capacity_totals(&self) -> (usize, usize) {
        self.replicas.iter().fold((0, 0), |(q, s), r| {
            (q.saturating_add(r.queue), s.saturating_add(r.streams))
        })
    }

    /// Ranks replica indices for an incoming prompt's `chunk_hashes`.
    ///
    /// Returns `(replica_idx, used_prefix_affinity)` in preference order:
    /// 1. Replicas with `matched_chunks > 0` and `load <= min_load + max_load_skew`, ordered by
    ///    longest prefix match descending, then load ascending, then round-robin tie-breaker.
    /// 2. Remaining replicas ordered by load ascending, then matched chunks descending, then
    ///    round-robin tie-breaker.
    fn rank_replicas(&self, chunk_hashes: &[u64]) -> Vec<(usize, bool)> {
        let n = self.replicas.len();
        let loads: Vec<usize> = self
            .replicas
            .iter()
            .map(|r| {
                let (running, waiting) = r.counts();
                running.saturating_add(waiting)
            })
            .collect();
        let min_load = loads.iter().copied().min().unwrap_or(0);
        let load_cap = min_load.saturating_add(self.max_load_skew);

        let matched: Vec<usize> = {
            let indices = self
                .prefix_indices
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            indices
                .iter()
                .map(|idx| idx.matched_chunks(chunk_hashes))
                .collect()
        };

        let rr = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
        let mut candidates: Vec<(usize, bool, usize, usize, usize)> = (0..n)
            .map(|i| {
                let prefix_eligible = matched[i] > 0 && loads[i] <= load_cap;
                let tie = (i + n - rr) % n;
                (i, prefix_eligible, matched[i], loads[i], tie)
            })
            .collect();

        candidates.sort_by(|a, b| {
            // Prefix-eligible replicas always come first.
            b.1.cmp(&a.1).then_with(|| {
                if a.1 {
                    // Both prefix-eligible: longest shared prefix, then lowest load, then RR.
                    b.2.cmp(&a.2)
                        .then_with(|| a.3.cmp(&b.3))
                        .then_with(|| a.4.cmp(&b.4))
                } else {
                    // Load-balanced fallback: lowest load, then longest prefix, then RR.
                    a.3.cmp(&b.3)
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| a.4.cmp(&b.4))
                }
            })
        });

        candidates
            .into_iter()
            .map(|(idx, prefix_eligible, _, _, _)| (idx, prefix_eligible))
            .collect()
    }

    /// Routes an entire submission `jobs` atomically to the best available replica, retrying
    /// subsequent ranked replicas if a replica refuses with [`Refused::Busy`].
    pub(crate) fn submit(&self, mut jobs: Vec<Job>) -> Result<(), Refused> {
        if self.draining() {
            self.rejections[Refused::Draining as usize].fetch_add(1, Ordering::Relaxed);
            return Err(Refused::Draining);
        }
        if jobs.is_empty() {
            return Ok(());
        }

        let chunk_hashes = extract_chunk_hashes(jobs[0].key());
        let ranked = self.rank_replicas(&chunk_hashes);

        let mut saw_busy = false;
        let mut saw_draining = false;

        for (idx, used_prefix) in ranked {
            match self.replicas[idx].try_submit_single(jobs) {
                Ok(()) => {
                    if !chunk_hashes.is_empty() {
                        let mut indices = self
                            .prefix_indices
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        indices[idx].record_chunks(&chunk_hashes);
                    }
                    if used_prefix {
                        self.prefix_routed.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.load_routed.fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(());
                }
                Err((returned, reason)) => {
                    jobs = returned;
                    match reason {
                        Refused::Busy => saw_busy = true,
                        Refused::Draining => saw_draining = true,
                        Refused::Stopped => {}
                    }
                }
            }
        }

        let reason = if saw_busy {
            Refused::Busy
        } else if saw_draining {
            Refused::Draining
        } else {
            Refused::Stopped
        };
        self.rejections[reason as usize].fetch_add(1, Ordering::Relaxed);
        Err(reason)
    }

    /// Refuses new submissions across the router and every replica.
    pub(crate) fn drain(&self) {
        self.draining.store(true, Ordering::Relaxed);
        for replica in &self.replicas {
            replica.drain();
        }
    }

    /// Returns `true` when the router (or all replicas) are draining.
    #[must_use]
    pub(crate) fn draining(&self) -> bool {
        self.draining.load(Ordering::Relaxed) || self.replicas.iter().all(Engine::draining)
    }

    /// Sum of `(running, waiting)` jobs across all replicas.
    #[must_use]
    pub(crate) fn counts(&self) -> (usize, usize) {
        self.replicas.iter().fold((0, 0), |(run, wait), r| {
            let (rr, rw) = r.counts();
            (run.saturating_add(rr), wait.saturating_add(rw))
        })
    }

    /// Cancels all running and waiting jobs across every replica.
    pub(crate) fn cancel(&self) {
        for replica in &self.replicas {
            replica.cancel();
        }
    }

    /// Stops all replicas concurrently and returns their combined shutdown report.
    pub(crate) fn stop(&self) -> String {
        let reports: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .replicas
                .iter()
                .enumerate()
                .map(|(idx, replica)| {
                    scope.spawn(move || format!("replica[{idx}]: {}", replica.stop()))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| "replica stop thread panicked".to_owned())
                })
                .collect()
        });
        format!("dp({} replicas): {}", reports.len(), reports.join("; "))
    }
}

#[derive(Clone, Copy)]
enum AggVal {
    Int(u64),
    Float(f64),
}

impl AggVal {
    fn add(&mut self, other: Self) {
        match (*self, other) {
            (Self::Int(a), Self::Int(b)) => *self = Self::Int(a.saturating_add(b)),
            (Self::Float(a), Self::Float(b)) => *self = Self::Float(a + b),
            (Self::Int(a), Self::Float(b)) => *self = Self::Float(a as f64 + b),
            (Self::Float(a), Self::Int(b)) => *self = Self::Float(a + b as f64),
        }
    }
}

struct MetricFamily {
    headers: Vec<String>,
    series_order: Vec<String>,
}

fn merge_prometheus_text(
    text: &str,
    family_order: &mut Vec<String>,
    families: &mut HashMap<String, MetricFamily>,
    values: &mut HashMap<String, AggVal>,
) {
    let mut pending_headers: Vec<String> = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') {
            pending_headers.push(line.to_owned());
            continue;
        }
        let Some((series, raw_val)) = line.rsplit_once(' ') else {
            continue;
        };
        let family_name = series.split('{').next().unwrap_or(series).to_owned();
        let family = families.entry(family_name.clone()).or_insert_with(|| {
            family_order.push(family_name);
            MetricFamily {
                headers: std::mem::take(&mut pending_headers),
                series_order: Vec::new(),
            }
        });
        pending_headers.clear();

        let parsed = if let Ok(v) = raw_val.parse::<u64>() {
            AggVal::Int(v)
        } else if let Ok(v) = raw_val.parse::<f64>() {
            AggVal::Float(v)
        } else {
            continue;
        };

        values
            .entry(series.to_owned())
            .and_modify(|existing| existing.add(parsed))
            .or_insert_with(|| {
                family.series_order.push(series.to_owned());
                parsed
            });
    }
}

impl DpRouter {
    /// Writes aggregated Prometheus scheduler metrics summed across all replicas plus router-level
    /// DP routing statistics.
    pub(crate) fn write_metrics(&self, out: &mut String) {
        let mut family_order: Vec<String> = Vec::new();
        let mut families: HashMap<String, MetricFamily> = HashMap::new();
        let mut values: HashMap<String, AggVal> = HashMap::new();

        for replica in &self.replicas {
            let mut buf = String::new();
            replica.write_metrics(&mut buf);
            merge_prometheus_text(&buf, &mut family_order, &mut families, &mut values);
        }

        // Fold router-level admission rejections into the aggregated admission metric.
        for reason in Refused::ALL {
            let extra = self.rejections[reason as usize].load(Ordering::Relaxed);
            if extra == 0 {
                continue;
            }
            let key = format!(
                r#"siphon:admission_rejections_total{{reason="{}"}}"#,
                reason.label()
            );
            values
                .entry(key)
                .and_modify(|existing| existing.add(AggVal::Int(extra)));
        }

        for name in family_order {
            if let Some(family) = families.get(&name) {
                for h in &family.headers {
                    let _ = writeln!(out, "{h}");
                }
                for series in &family.series_order {
                    if let Some(val) = values.get(series) {
                        match val {
                            AggVal::Int(v) => {
                                let _ = writeln!(out, "{series} {v}");
                            }
                            AggVal::Float(v) => {
                                let _ = writeln!(out, "{series} {v}");
                            }
                        }
                    }
                }
            }
        }

        let _ = writeln!(
            out,
            "# HELP siphon:dp_replicas Number of active data-parallel model replicas."
        );
        let _ = writeln!(out, "# TYPE siphon:dp_replicas gauge");
        let _ = writeln!(out, "siphon:dp_replicas {}", self.replicas.len());

        let _ = writeln!(
            out,
            "# HELP siphon:dp_prefix_routed_total Submissions routed using prefix-cache affinity."
        );
        let _ = writeln!(out, "# TYPE siphon:dp_prefix_routed_total counter");
        let _ = writeln!(
            out,
            "siphon:dp_prefix_routed_total {}",
            self.prefix_routed.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP siphon:dp_load_routed_total Submissions routed using least-load balancing."
        );
        let _ = writeln!(out, "# TYPE siphon:dp_load_routed_total counter");
        let _ = writeln!(
            out,
            "siphon:dp_load_routed_total {}",
            self.load_routed.load(Ordering::Relaxed)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, PoisonError};

    use super::*;
    use crate::serve::engine::Sampling;

    fn make_job(prompt: Vec<u32>, label: &str) -> Job {
        let (events, _rx) = tokio::sync::mpsc::unbounded_channel();
        Job::new(
            prompt,
            16,
            false,
            Sampling {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 0,
            },
            events,
            Arc::from(label),
        )
    }

    fn shared_prompt(seed: u32, extra_tail: u32) -> Vec<u32> {
        // 512 shared prefix tokens (2 full 256-token chunks) + unique tail.
        let mut p: Vec<u32> = (0..512u32)
            .map(|i| seed.wrapping_mul(10_000).wrapping_add(i + 1))
            .collect();
        p.push(extra_tail);
        p
    }

    #[test]
    fn dp_router_sticks_warm_prefix_and_falls_back_beyond_load_skew() {
        let (r0, rx0) = Engine::fake_with_capacity(4096, 8, 2);
        let (r1, rx1) = Engine::fake_with_capacity(4096, 8, 2);
        let dp = Engine::from_dp(Arc::new(DpRouter::new(vec![r0, r1])));

        // First request with prefix A goes to replica 0 (both idle, RR starts at 0).
        dp.submit(vec![make_job(shared_prompt(1, 100), "a1")])
            .expect("a1");
        assert_eq!(dp.counts(), (0, 1));
        assert!(rx0.try_recv().is_ok()); // completes a1 on r0 (load drops back to 0)

        // Second request with same prefix A: r0 has warm prefix and load 0 -> sticks to r0.
        dp.submit(vec![make_job(shared_prompt(1, 101), "a2")])
            .expect("a2");
        // Keep a2 queued on r0 so r0 load = 1 (<= min_load 0 + 2).
        dp.submit(vec![make_job(shared_prompt(1, 102), "a3")])
            .expect("a3");
        // Now r0 load = 2 (<= min_load 0 + 2) -> a4 STILL sticks to r0!
        dp.submit(vec![make_job(shared_prompt(1, 103), "a4")])
            .expect("a4");

        // Now r0 load = 3 (> min_load 0 + 2 = 2) -> load-skew guard kicks in and routes a5 to r1!
        dp.submit(vec![make_job(shared_prompt(1, 104), "a5")])
            .expect("a5");

        // Verify r0 got a2, a3, a4 and r1 got a5!
        let mut r0_labels = Vec::new();
        while let Ok(batch) = rx0.try_recv() {
            r0_labels.push(batch[0].label.to_string());
        }
        let mut r1_labels = Vec::new();
        while let Ok(batch) = rx1.try_recv() {
            r1_labels.push(batch[0].label.to_string());
        }
        assert_eq!(r0_labels, vec!["a2", "a3", "a4"]);
        assert_eq!(r1_labels, vec!["a5"]);
        assert_eq!(dp.counts(), (0, 0));
    }

    #[test]
    fn dp_router_retries_next_replica_on_busy_and_keeps_multi_choice_together() {
        // Each replica can hold at most queue(1) + streams(1) = 2 jobs.
        let (r0, rx0) = Engine::fake_with_capacity(2048, 1, 1);
        let (r1, rx1) = Engine::fake_with_capacity(4096, 2, 1);
        let dp = Engine::from_dp(Arc::new(DpRouter::new(vec![r0, r1])));
        assert_eq!(dp.max_context(), 2048);
        assert_eq!(dp.max_jobs(), 3);

        // Warm prefix on r0 and leave 2 jobs sitting on r0 so r0 is FULL!
        dp.submit(vec![make_job(shared_prompt(7, 1), "fill-0")])
            .expect("fill-0");
        dp.submit(vec![make_job(shared_prompt(7, 2), "fill-1")])
            .expect("fill-1");
        assert_eq!(dp.counts(), (0, 2));

        // Submit a 2-choice request sharing prefix 7: r0 has warm prefix & load 2 (within skew
        // min=0 + 2), so r0 is tried first -> returns Refused::Busy -> transparently retries r1!
        dp.submit(vec![
            make_job(shared_prompt(7, 3), "multi-0"),
            make_job(shared_prompt(7, 3), "multi-1"),
        ])
        .expect("multi-choice submission should retry onto r1");
        assert_eq!(dp.counts(), (0, 4));

        // Verify both sibling choices arrived atomically in one Vec<Job> on r1!
        let r1_batch = rx1.try_recv().expect("r1 received multi-choice submission");
        assert_eq!(r1_batch.len(), 2);
        assert_eq!(&*r1_batch[0].label, "multi-0");
        assert_eq!(&*r1_batch[1].label, "multi-1");
        drop(r1_batch);

        // Now fill r1 completely too (3 jobs) and verify the 4th submission fails Refused::Busy.
        dp.submit(vec![make_job(vec![1, 2, 3], "r1-0")])
            .expect("r1-0");
        dp.submit(vec![make_job(vec![1, 2, 3], "r1-1")])
            .expect("r1-1");
        dp.submit(vec![make_job(vec![1, 2, 3], "r1-2")])
            .expect("r1-2");
        assert_eq!(
            dp.submit(vec![make_job(vec![1, 2, 3], "overflow")]),
            Err(Refused::Busy)
        );

        let mut metrics = String::new();
        dp.write_metrics(&mut metrics);
        assert!(
            metrics
                .lines()
                .any(|l| l == r#"siphon:admission_rejections_total{reason="queue_full"} 1"#),
            "{metrics}"
        );
        assert!(
            metrics.lines().any(|l| l == "siphon:dp_replicas 2"),
            "{metrics}"
        );

        // Drain receivers so tickets drop cleanly.
        while rx0.try_recv().is_ok() {}
        while rx1.try_recv().is_ok() {}
    }

    #[test]
    fn dp_router_fans_out_drain_cancel_stop_and_aggregates_metrics() {
        let (r0, rx0) = Engine::fake_with_capacity(4096, 4, 2);
        let (r1, rx1) = Engine::fake_with_capacity(4096, 4, 3);
        let c0 = Arc::clone(&r0.control);
        let c1 = Arc::clone(&r1.control);
        let dp = Engine::from_dp(Arc::new(DpRouter::new(vec![r0, r1])));

        assert!(!dp.draining());
        dp.drain();
        assert!(dp.draining());
        assert!(c0.draining.load(Ordering::Relaxed));
        assert!(c1.draining.load(Ordering::Relaxed));
        assert_eq!(
            dp.submit(vec![make_job(vec![1, 2, 3], "after-drain")]),
            Err(Refused::Draining)
        );

        dp.cancel();
        assert!(c0.cancel.load(Ordering::Relaxed));
        assert!(c1.cancel.load(Ordering::Relaxed));

        // Aggregated metrics should sum max_concurrent_streams (2 + 3 = 5) with a single header.
        let mut metrics = String::new();
        dp.write_metrics(&mut metrics);
        assert!(
            metrics
                .lines()
                .any(|l| l == "siphon:max_concurrent_streams 5"),
            "{metrics}"
        );
        assert_eq!(
            metrics
                .lines()
                .filter(|l| *l == "# TYPE siphon:max_concurrent_streams gauge")
                .count(),
            1,
            "duplicate Prometheus headers in aggregated DP metrics:\n{metrics}"
        );
        assert!(
            metrics
                .lines()
                .any(|l| l == r#"siphon:admission_rejections_total{reason="draining"} 1"#),
            "{metrics}"
        );

        // Spawn mock stop responders on both replicas to verify parallel stop() fanout.
        let t0 = std::thread::spawn(move || {
            let _ = rx0.recv();
            if let Some(tx) = c0
                .stopped
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                let _ = tx.send("gpu0 stopped".to_owned());
            }
        });
        let t1 = std::thread::spawn(move || {
            let _ = rx1.recv();
            if let Some(tx) = c1
                .stopped
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                let _ = tx.send("gpu1 stopped".to_owned());
            }
        });

        let report = dp.stop();
        t0.join().expect("t0");
        t1.join().expect("t1");
        assert!(report.contains("dp(2 replicas)"), "{report}");
        assert!(report.contains("gpu0 stopped"), "{report}");
        assert!(report.contains("gpu1 stopped"), "{report}");
    }

    #[test]
    fn replica_prefix_index_evicts_lru_beyond_capacity() {
        let mut idx = ReplicaPrefixIndex::new(2);
        idx.record_chunks(&[10, 20]);
        assert_eq!(idx.matched_chunks(&[10, 20]), 2);
        // Touch 10 so 20 becomes the LRU entry.
        idx.record_chunks(&[10]);
        // Insert 30 -> evicts 20, keeps 10 and 30.
        idx.record_chunks(&[30]);
        assert_eq!(idx.matched_chunks(&[10]), 1);
        assert_eq!(idx.matched_chunks(&[20]), 0);
        assert_eq!(idx.matched_chunks(&[30]), 1);
    }
}
