//! Backend-agnostic scheduler, admission, stop-sequence, and metrics helpers shared across
//! `batch.rs` (`BatchModel` continuous-batching loop) and `inkling2.rs` (Inkling 2 VMM +
//! host-tier continuous-batching scheduler).

use std::{
    sync::{PoisonError, mpsc},
    time::{Duration, Instant},
};

use siphon::SamplingParams;

use super::{Control, Finish, Job};
use crate::serve::metrics::SchedulerMetrics;

/// Resolves a job's effective sampling parameters, overriding to greedy when `--greedy` is set.
#[inline]
#[must_use]
pub(super) fn effective_sampling(job: &Job, greedy: bool) -> SamplingParams {
    if greedy {
        SamplingParams::GREEDY
    } else {
        job.sampling
    }
}

/// Checks whether a graceful shutdown has been requested on `control` and takes the completion
/// notification channel if so.
#[inline]
pub(super) fn take_stopped(control: &Control) -> Option<mpsc::Sender<String>> {
    control
        .stopped
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
}

/// Scans `ids` against `stop` tokens (unless `ignore_eos`) and `room` remaining token budget,
/// returning `(keep_count, finish_reason)` where `finish_reason` is `Some(Finish::Stop)` if a
/// stop token was reached within `room`, `Some(Finish::Length)` if `room` was filled, or `None`
/// if generation should continue.
#[inline]
#[must_use]
pub(super) fn scan_stop_tokens(
    ids: &[u32],
    ignore_eos: bool,
    stop: &[u32],
    room: usize,
) -> (usize, Option<Finish>) {
    let end = if ignore_eos {
        None
    } else {
        ids.iter().position(|id| stop.contains(id))
    };
    let keep = end.unwrap_or(ids.len()).min(room);
    let finish = if end.is_some_and(|e| e <= room) {
        Some(Finish::Stop)
    } else if keep >= room {
        Some(Finish::Length)
    } else {
        None
    };
    (keep, finish)
}

/// Accumulates metrics for one decode or speculative-verify dispatch across `streams` active
/// sequences and flushes them to [`SchedulerMetrics`].
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "used by the CUDA Inkling 2 engine and batch helpers"
    )
)]
pub(super) struct DecodeStep {
    pub streams: usize,
    pub tokens: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub fallback_steps: usize,
    started: Instant,
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "used by the CUDA Inkling 2 engine and batch helpers"
    )
)]
impl DecodeStep {
    #[must_use]
    pub fn new(streams: usize) -> Self {
        Self {
            streams,
            tokens: 0,
            proposed: 0,
            accepted: 0,
            fallback_steps: 0,
            started: Instant::now(),
        }
    }

    pub fn record(self, metrics: &SchedulerMetrics) {
        metrics.decode(self.streams, self.tokens, self.started.elapsed());
        metrics.speculation(self.proposed, self.accepted, self.fallback_steps);
    }
}

/// Partitions speculative decoding candidates `(idx, slot, confidence)` into micro-batches
/// of at most `max_seqs` entries.
///
/// When `items.len() > max_seqs`, sorts descending by calibrated confidence before chunking
/// so high-confidence requests batch together (picking wider verify widths) and low-confidence
/// requests batch together. When `group_by_confidence` is set and `items.len() <= max_seqs`,
/// splits a mixed-confidence batch (`max - min >= 0.30` across known confidences) into high
/// (`>= 0.50`) and low (`< 0.50`) groups. Each chunk is canonicalized in ascending `slot`
/// order so pre-drafted slot caches remain hits when group membership is unchanged.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only the CUDA engine schedules micro-batches")
)]
pub(super) fn group_spec_chunks(
    items: &[(usize, usize, Option<f32>)],
    max_seqs: usize,
    group_by_confidence: bool,
) -> Vec<Vec<usize>> {
    const SPLIT_SPREAD: f32 = 0.30;
    const SPLIT_THRESHOLD: f32 = 0.50;

    if items.is_empty() {
        return Vec::new();
    }
    if items.len() <= max_seqs && !group_by_confidence {
        return vec![items.iter().map(|&(idx, _, _)| idx).collect()];
    }
    let mut ranked = items.to_vec();
    ranked.sort_by(|a, b| {
        let ca = a.2.unwrap_or(SPLIT_THRESHOLD);
        let cb = b.2.unwrap_or(SPLIT_THRESHOLD);
        cb.total_cmp(&ca).then_with(|| a.1.cmp(&b.1))
    });
    let mut chunks: Vec<Vec<(usize, usize)>> = if ranked.len() > max_seqs {
        ranked
            .chunks(max_seqs)
            .map(|c| c.iter().map(|&(idx, slot, _)| (idx, slot)).collect())
            .collect()
    } else {
        let mut min_c = f32::INFINITY;
        let mut max_c = f32::NEG_INFINITY;
        for &(_, _, conf) in &ranked {
            if let Some(c) = conf {
                min_c = min_c.min(c);
                max_c = max_c.max(c);
            }
        }
        if min_c.is_finite() && max_c - min_c >= SPLIT_SPREAD {
            let mut high = Vec::new();
            let mut low = Vec::new();
            for &(idx, slot, conf) in &ranked {
                if conf.unwrap_or(SPLIT_THRESHOLD) >= SPLIT_THRESHOLD {
                    high.push((idx, slot));
                } else {
                    low.push((idx, slot));
                }
            }
            if !high.is_empty() && !low.is_empty() {
                vec![high, low]
            } else {
                vec![ranked.iter().map(|&(idx, slot, _)| (idx, slot)).collect()]
            }
        } else {
            vec![ranked.iter().map(|&(idx, slot, _)| (idx, slot)).collect()]
        }
    };
    for chunk in &mut chunks {
        chunk.sort_by_key(|&(_, slot)| slot);
    }
    chunks
        .into_iter()
        .map(|chunk| chunk.into_iter().map(|(idx, _)| idx).collect())
        .collect()
}

/// What `admit` may start next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only the CUDA engine schedules admissions")
)]
pub(super) enum Pick {
    Waiting(usize),
    Parked(usize),
}

/// Orders waiting `(queued_at, prompt_len)` jobs and parked `parked_at` requests for `admit`:
///
/// 1. Waiting jobs at or past `age_limit` go first (`firm = true`), in arrival order.
/// 2. Remaining waiting jobs and parked requests interleave fairly by wait start time
///    (`queued_at` vs `parked_at`), so an active/parked set cannot starve new arrivals until
///    `age_limit`. Inside each group of waiting jobs older than the next parked request (or
///    after all parked requests), shorter prompts still go first.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "only the CUDA engine schedules admissions")
)]
pub(super) fn admit_order(
    now: Instant,
    waiting: &[(Instant, usize)],
    parked: &[Instant],
    age_limit: Duration,
) -> Vec<(Pick, bool)> {
    let aged = |queued: Instant| now.saturating_duration_since(queued) >= age_limit;
    let mut order: Vec<(Pick, bool)> = Vec::with_capacity(waiting.len() + parked.len());
    let mut young: Vec<usize> = Vec::new();
    for (i, &(queued, _)) in waiting.iter().enumerate() {
        if aged(queued) {
            order.push((Pick::Waiting(i), true));
        } else {
            young.push(i);
        }
    }
    if parked.is_empty() {
        young.sort_by_key(|&i| waiting[i].1);
        order.extend(young.into_iter().map(|i| (Pick::Waiting(i), false)));
        return order;
    }
    let mut parked_order: Vec<usize> = (0..parked.len()).collect();
    parked_order.sort_by_key(|&i| parked[i]);
    young.sort_by_key(|&i| waiting[i].0);
    let mut y = 0;
    for p in parked_order {
        let cutoff = parked[p];
        let start = y;
        while y < young.len() && waiting[young[y]].0 <= cutoff {
            y += 1;
        }
        if start < y {
            let segment = &mut young[start..y];
            segment.sort_by_key(|&i| waiting[i].1);
            order.extend(segment.iter().map(|&i| (Pick::Waiting(i), false)));
        }
        order.push((Pick::Parked(p), false));
    }
    if y < young.len() {
        let tail = &mut young[y..];
        tail.sort_by_key(|&i| waiting[i].1);
        order.extend(tail.iter().map(|&i| (Pick::Waiting(i), false)));
    }
    order
}
