//! Architecture-agnostic continuous-batching and solo-speculation worker loop.
//!
//! Model backends (such as Qwen 4 MoE or future transformer/hybrid architectures) implement
//! [`siphon::BatchModel`] and plug directly into [`start_continuous_batch`] to get
//! multi-slot admission, solo speculative decoding, batched plain decode, client disconnect
//! cleanup, and graceful server drain.

use std::{
    collections::VecDeque,
    sync::{
        Arc, PoisonError,
        mpsc::{Receiver, RecvTimeoutError, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::Context as _;
use siphon::{BatchModel, SamplingParams};

use super::{CANCELLED, Control, Engine, Event, Finish, Job};
use crate::serve::{
    metrics::{ActiveStream, StreamPhase},
    vision::ImageStats,
};

/// Optional thinking-budget guard that force-closes an open `<think>` block with `think_end`
/// when `reserve` tokens remain in `max_tokens`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ThinkReserve {
    pub think_start: u32,
    pub think_end: u32,
    pub reserve: usize,
}

fn prompt_in_thinking(prompt: &[u32], tr: ThinkReserve) -> bool {
    for &tok in prompt.iter().rev() {
        if tok == tr.think_end {
            return false;
        }
        if tok == tr.think_start {
            return true;
        }
    }
    false
}

const fn effective_think_reserve(max_tokens: usize, reserve: usize) -> usize {
    if reserve == 0 || max_tokens < 64 {
        0
    } else {
        let cap = max_tokens / 3;
        if reserve < cap { reserve } else { cap }
    }
}

/// Spawns a dedicated worker thread that loads a [`BatchModel`] and serves
/// requests through [`run_continuous_batch`].
pub fn start_continuous_batch<B, F>(
    thread_name: &str,
    queue_len: usize,
    stop: Vec<u32>,
    load: F,
) -> anyhow::Result<Engine>
where
    B: BatchModel,
    F: FnOnce() -> anyhow::Result<(B, usize, usize)> + Send + 'static,
{
    start_continuous_batch_with_hook(thread_name, queue_len, false, stop, None, load, |_, _| {})
}

/// Like [`start_continuous_batch`], invoking `on_loaded` once the model finishes loading so the
/// backend can register telemetry handles (such as a VMM [`siphon_runtime::vmm::PagePoolUsage`])
/// on the engine's [`Control`].
pub(super) fn start_continuous_batch_with_hook<B, F, H>(
    thread_name: &str,
    queue_len: usize,
    greedy: bool,
    stop: Vec<u32>,
    think_reserve: Option<ThinkReserve>,
    load: F,
    on_loaded: H,
) -> anyhow::Result<Engine>
where
    B: BatchModel,
    F: FnOnce() -> anyhow::Result<(B, usize, usize)> + Send + 'static,
    H: FnOnce(&B, &Control) + Send + 'static,
{
    let (ready, loaded) = sync_channel(1);
    let control = Arc::new(Control::default());
    let engine_control = Arc::clone(&control);
    let name_owned = thread_name.to_owned();
    thread::Builder::new()
        .name(name_owned)
        .spawn(move || match load() {
            Ok((model, capacity, streams)) => {
                on_loaded(&model, &engine_control);
                let chan_cap = queue_len.saturating_add(streams.max(1)).max(1);
                let (jobs, queue) = sync_channel(chan_cap);
                let _ = ready.send(Ok((capacity, streams, jobs)));
                run_continuous_batch(model, &queue, &stop, greedy, think_reserve, &engine_control);
            }
            Err(e) => {
                let _ = ready.send(Err(e));
            }
        })?;
    let (capacity, active_streams, jobs) = loaded
        .recv()
        .with_context(|| format!("the {thread_name} thread died while loading"))??;
    Ok(Engine {
        jobs,
        max_context: capacity.saturating_sub(1),
        load: Arc::default(),
        queue: queue_len,
        streams: active_streams,
        control,
    })
}

struct ActiveSlotJob<S> {
    job: Job,
    sampling: S,
    next_tok: u32,
    produced: usize,
    /// Whether slot 0's drafter state is still synchronized with this job.
    spec_synced: bool,
    /// Whether this slot's batched MTP drafter state is still synchronized with this job.
    batch_spec_synced: bool,
    /// Active scheduler stream phase gauge handle (held for RAII drop).
    _stream: ActiveStream,
    /// Per-job telemetry for the engine summary log line.
    cached_tokens: usize,
    prefill_s: f64,
    decode_start: Instant,
    spec_rounds: usize,
    spec_accepted: usize,
    /// Whether this request is currently inside an unclosed `<think>` block.
    in_thinking: bool,
    /// Effective answer reserve for this request (`0` = disabled).
    effective_reserve: usize,
}

impl<S> ActiveSlotJob<S> {
    fn log_summary(&self) {
        if let Some(log) = self.job.log.upgrade() {
            let decode_s = self.decode_start.elapsed().as_secs_f64();
            let cache_note = if self.cached_tokens > 0 {
                format!(" cached={}", self.cached_tokens)
            } else {
                String::new()
            };
            let summary = if self.spec_rounds > 0 {
                format!(
                    "prefill={}{cache_note} ({:.3}s) decode={} ({:.3}s) spec_rounds={} accepted={}",
                    self.job.prompt.len(),
                    self.prefill_s,
                    self.produced,
                    decode_s,
                    self.spec_rounds,
                    self.spec_accepted
                )
            } else {
                format!(
                    "prefill={}{cache_note} ({:.3}s) decode={} ({:.3}s)",
                    self.job.prompt.len(),
                    self.prefill_s,
                    self.produced,
                    decode_s,
                )
            };
            log.engine(None, summary);
        }
    }
}

/// Computes prefix-cache snapshot boundaries for `prompt` using turn-ending `stop` tokens
/// (typically `<|im_end|>`): saves the system/tools prefix (first turn boundary) and the full
/// prompt up through the latest user turn (last turn boundary), or `prompt.len() - 1` for
/// raw completion prompts.
fn compute_prefix_save_points(prompt: &[u32], stop: &[u32]) -> Vec<usize> {
    const MIN_PREFIX_SAVE: usize = 32;
    let len = prompt.len();
    if len <= MIN_PREFIX_SAVE {
        return Vec::new();
    }
    let first_end = prompt
        .iter()
        .enumerate()
        .filter_map(|(i, t)| stop.contains(t).then_some(i + 1))
        .find(|&p| p >= MIN_PREFIX_SAVE && p < len);
    let last_end = prompt
        .iter()
        .rposition(|t| stop.contains(t))
        .map(|i| i + 1)
        .filter(|&p| p >= MIN_PREFIX_SAVE && p < len);
    let mut points = Vec::with_capacity(2);
    match (first_end, last_end) {
        (Some(first), Some(last)) if first < last => {
            points.push(first);
            points.push(last);
        }
        (_, Some(last)) => points.push(last),
        (Some(first), None) => points.push(first),
        (None, None) => points.push(len - 1),
    }
    points
}

/// Runs the continuous-batching worker loop for any [`BatchModel`].
#[expect(
    clippy::too_many_lines,
    reason = "manages slot admission, solo speculation, batched decode, and drain in one event loop"
)]
pub(super) fn run_continuous_batch<B: BatchModel>(
    mut model: B,
    queue: &Receiver<Vec<Job>>,
    stop: &[u32],
    greedy: bool,
    think_reserve: Option<ThinkReserve>,
    control: &Control,
) {
    let max_batch = model.max_batch().max(1);
    let has_spec = model.has_spec();
    let batch_spec_k = model.max_batch_spec_draft();
    let batch_spec_max_rows = model.max_batch_spec_verify_rows();
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<Option<ActiveSlotJob<B::Sampling>>> =
        (0..max_batch).map(|_| None).collect();

    loop {
        while let Ok(batch) = queue.try_recv() {
            pending.extend(batch);
        }
        let live_count = active.iter().filter(|s| s.is_some()).count();
        if live_count == 0 && pending.is_empty() {
            if let Some(tx) = control
                .stopped
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                let _ = tx.send(format!("{} engine stopped", model.name()));
                return;
            }
            match queue.recv_timeout(Duration::from_millis(50)) {
                Ok(batch) => pending.extend(batch),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }

        // Admit queued jobs into any free slots (`0..max_batch`).
        let mut active_count = live_count;
        for (slot, entry) in active.iter_mut().enumerate() {
            if entry.is_some() {
                continue;
            }
            let Some(mut job) = pending.pop_front() else {
                break;
            };
            if job.events.is_closed() {
                continue;
            }
            if job.cancelled() {
                let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
                continue;
            }
            let cap = model.capacity();
            let need_tokens = if active_count > 0 {
                job.prompt
                    .len()
                    .saturating_add(job.max_tokens.min(256))
                    .min(cap)
            } else {
                job.prompt.len().min(cap)
            };
            if !model.can_admit(slot, need_tokens) {
                if active_count > 0 {
                    pending.push_front(job);
                    break;
                }
                let _ = job.events.send(Event::Failed(format!(
                    "prompt ({} tokens) exceeds available shared KV pool capacity",
                    job.prompt.len()
                )));
                continue;
            }
            job.start();
            let _ = job.events.send(Event::Started);
            let sampling_params = if greedy {
                SamplingParams {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: 0,
                }
            } else {
                job.sampling
            };
            let sampling = match model.make_sampling(sampling_params) {
                Ok(s) => s,
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    continue;
                }
            };
            if job.max_tokens == 0 {
                let _ = job.events.send(Event::Done(Finish::Length));
                continue;
            }
            let mut stream = control.metrics.start();
            let prefill_t0 = Instant::now();
            let media: Vec<siphon::BatchMedia<'_>> = job
                .images
                .iter()
                .map(|img| siphon::BatchMedia {
                    offset: img.offset,
                    image: &img.image,
                })
                .collect();
            let save_points = compute_prefix_save_points(&job.prompt, stop);
            let prefill_res = match model.prefill_slot_cached(
                slot,
                &job.prompt,
                job.key(),
                &media,
                &save_points,
                sampling,
            ) {
                Ok(res) => res,
                Err(e) => {
                    model.release_slot(slot);
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    continue;
                }
            };
            let first_tok = prefill_res.first_token;
            let prefill_s = prefill_t0.elapsed().as_secs_f64();
            if prefill_res.cached_tokens > 0 {
                let _ = job.events.send(Event::Cached(prefill_res.cached_tokens));
            }
            if !job.images.is_empty() {
                let _ = job.events.send(Event::Images(ImageStats {
                    encoded: job.images.len().saturating_sub(prefill_res.vision_cached),
                    ms: prefill_res.vision_seconds * 1000.0,
                    cached: prefill_res.vision_cached,
                }));
            }
            control
                .metrics
                .prefill(job.prompt.len().saturating_sub(prefill_res.cached_tokens));
            stream.set(Some(StreamPhase::Decode));
            if job.events.is_closed() {
                model.release_slot(slot);
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if job.cancelled() {
                model.release_slot(slot);
                let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
                continue;
            }
            if !job.ignore_eos && stop.contains(&first_tok) {
                if let Some(log) = job.log.upgrade() {
                    log.engine(
                        None,
                        format!("prefill={} ({prefill_s:.3}s) decode=0", job.prompt.len()),
                    );
                }
                model.release_slot(slot);
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if job.events.send(Event::from_tokens(&[first_tok])).is_err() {
                model.release_slot(slot);
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if 1 >= job.max_tokens || model.slot_position(slot) >= model.capacity() {
                if let Some(log) = job.log.upgrade() {
                    log.engine(
                        None,
                        format!("prefill={} ({prefill_s:.3}s) decode=1", job.prompt.len()),
                    );
                }
                model.release_slot(slot);
                let _ = job.events.send(Event::Done(Finish::Length));
                continue;
            }
            let mut in_thinking =
                think_reserve.is_some_and(|tr| prompt_in_thinking(&job.prompt, tr));
            if let Some(tr) = think_reserve {
                if first_tok == tr.think_start {
                    in_thinking = true;
                } else if first_tok == tr.think_end {
                    in_thinking = false;
                }
            }
            let effective_reserve =
                think_reserve.map_or(0, |tr| effective_think_reserve(job.max_tokens, tr.reserve));
            *entry = Some(ActiveSlotJob {
                job,
                sampling,
                next_tok: first_tok,
                produced: 1,
                spec_synced: batch_spec_k > 0 || (slot == 0 && has_spec),
                batch_spec_synced: batch_spec_k > 0,
                _stream: stream,
                cached_tokens: prefill_res.cached_tokens,
                prefill_s,
                decode_start: Instant::now(),
                spec_rounds: 0,
                spec_accepted: 0,
                in_thinking,
                effective_reserve,
            });
            active_count += 1;
        }

        // Retire any active jobs whose client closed or was cancelled before stepping.
        for (slot, entry) in active.iter_mut().enumerate() {
            if let Some(a) = entry.as_ref() {
                if a.job.events.is_closed() {
                    let finished = entry.take().expect("checked");
                    model.release_slot(slot);
                    let _ = finished.job.events.send(Event::Done(Finish::Stop));
                } else if a.job.cancelled() {
                    let finished = entry.take().expect("checked");
                    model.release_slot(slot);
                    let _ = finished
                        .job
                        .events
                        .send(Event::Failed(CANCELLED.to_owned()));
                }
            }
        }

        let active_slots: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(s, e)| e.is_some().then_some(s))
            .collect();
        if active_slots.is_empty() {
            continue;
        }

        // Solo request in slot 0 with synchronized drafter & no waiting queue -> speculate!
        if active_slots.len() == 1
            && active_slots[0] == 0
            && pending.is_empty()
            && active[0].as_ref().is_some_and(|a| a.spec_synced)
        {
            let a = active[0].as_mut().expect("checked");
            let remain = a.job.max_tokens.saturating_sub(a.produced);
            let step_budget = if a.in_thinking && a.effective_reserve > 0 {
                let think_cap = a.job.max_tokens.saturating_sub(a.effective_reserve);
                think_cap.saturating_sub(a.produced).max(1).min(remain)
            } else {
                remain
            };
            let step_t0 = Instant::now();
            let desyncs_batch = model.solo_spec_desyncs_batch_spec();
            match model.spec_step_slot0(a.next_tok, step_budget, a.sampling) {
                Ok(res) => {
                    if desyncs_batch {
                        a.batch_spec_synced = false;
                    }
                    let step_elapsed = step_t0.elapsed();
                    let accepted = res.tokens.len().saturating_sub(1).min(res.drafted);
                    control.metrics.decode(1, res.tokens.len(), step_elapsed);
                    if res.drafted > 0 {
                        control.metrics.speculation(res.drafted, accepted, 0);
                        a.spec_rounds += 1;
                        a.spec_accepted += accepted;
                    }
                    if res.drafted > 0 && a.job.events.send(Event::Round).is_err() {
                        let fin = active[0].take().expect("checked");
                        fin.log_summary();
                        model.release_slot(0);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    let mut emit = Vec::with_capacity(res.tokens.len());
                    let mut hit_stop = false;
                    for &t in &res.tokens {
                        if !a.job.ignore_eos && stop.contains(&t) {
                            hit_stop = true;
                            break;
                        }
                        if let Some(tr) = think_reserve {
                            if t == tr.think_start {
                                a.in_thinking = true;
                            } else if t == tr.think_end {
                                a.in_thinking = false;
                            }
                        }
                        emit.push(t);
                        a.produced += 1;
                        if a.produced >= a.job.max_tokens {
                            break;
                        }
                    }
                    let mut forced_next = None;
                    if !hit_stop
                        && a.produced < a.job.max_tokens
                        && a.in_thinking
                        && a.effective_reserve > 0
                        && a.job.max_tokens.saturating_sub(a.produced) <= a.effective_reserve
                        && let Some(tr) = think_reserve
                        && let Some(last_emit) = emit.last_mut()
                    {
                        *last_emit = tr.think_end;
                        a.in_thinking = false;
                        forced_next = Some(tr.think_end);
                    }
                    if !emit.is_empty() && a.job.events.send(Event::from_tokens(&emit)).is_err() {
                        let fin = active[0].take().expect("checked");
                        fin.log_summary();
                        model.release_slot(0);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    if hit_stop {
                        let fin = active[0].take().expect("checked");
                        fin.log_summary();
                        model.release_slot(0);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                    } else if a.produced >= a.job.max_tokens
                        || model.slot_position(0) >= model.capacity()
                    {
                        let fin = active[0].take().expect("checked");
                        fin.log_summary();
                        model.release_slot(0);
                        let _ = fin.job.events.send(Event::Done(Finish::Length));
                    } else if let Some(tok) = forced_next.or_else(|| res.tokens.last().copied()) {
                        a.next_tok = tok;
                    }
                }
                Err(e) => {
                    let fin = active[0].take().expect("checked");
                    fin.log_summary();
                    model.release_slot(0);
                    let _ = fin.job.events.send(Event::Failed(format!("{e:#}")));
                }
            }
            continue;
        }

        // Batched speculative decode across all active MTP-synced slots (`B = 1..=max_batch`).
        // Partitioning synced vs unsynced slots ensures a single solo DFlash 2/DMTP round on
        // slot 0 never forces newly arrived concurrent slots 1..B to drop out of batch MTP.
        let mut ran_batch_spec = false;
        let mut unsynced_after_spec: Vec<usize> = Vec::new();
        if batch_spec_k > 0 {
            let cap = model.capacity();
            let synced_slots: Vec<usize> = active_slots
                .iter()
                .copied()
                .filter(|&s| {
                    active[s].as_ref().is_some_and(|a| a.batch_spec_synced)
                        && cap.saturating_sub(model.slot_position(s)) >= 2
                })
                .collect();
            if !synced_slots.is_empty() {
                let min_cap_remain = synced_slots
                    .iter()
                    .map(|&s| cap.saturating_sub(model.slot_position(s)))
                    .min()
                    .unwrap_or(0);
                let max_k_for_batch = (batch_spec_max_rows / synced_slots.len()).saturating_sub(1);
                if min_cap_remain >= 2 && max_k_for_batch >= 1 {
                    let k_draft = batch_spec_k.min(min_cap_remain - 1).min(max_k_for_batch);
                    let tokens: Vec<u32> = synced_slots
                        .iter()
                        .map(|&s| active[s].as_ref().expect("active").next_tok)
                        .collect();
                    let samplings: Vec<B::Sampling> = synced_slots
                        .iter()
                        .map(|&s| active[s].as_ref().expect("active").sampling)
                        .collect();
                    let step_t0 = Instant::now();
                    match model.step_batch_spec(&synced_slots, &tokens, k_draft, &samplings) {
                        Ok(outputs) => {
                            let step_elapsed = step_t0.elapsed();
                            let total_emitted: usize = outputs.iter().map(|o| o.tokens.len()).sum();
                            let mut total_drafted = 0usize;
                            let mut total_accepted = 0usize;
                            for o in &outputs {
                                if o.drafted > 0 {
                                    total_drafted += o.drafted;
                                    total_accepted +=
                                        o.tokens.len().saturating_sub(1).min(o.drafted);
                                }
                            }
                            control
                                .metrics
                                .decode(synced_slots.len(), total_emitted, step_elapsed);
                            if total_drafted > 0 {
                                control
                                    .metrics
                                    .speculation(total_drafted, total_accepted, 0);
                            }
                            for (&slot, res) in synced_slots.iter().zip(outputs) {
                                let a = active[slot].as_mut().expect("active");
                                let accepted = res.tokens.len().saturating_sub(1).min(res.drafted);
                                if res.drafted > 0 {
                                    a.spec_rounds += 1;
                                    a.spec_accepted += accepted;
                                    if a.job.events.send(Event::Round).is_err() {
                                        let fin = active[slot].take().expect("active");
                                        fin.log_summary();
                                        model.release_slot(slot);
                                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                                        continue;
                                    }
                                }
                                let mut emit = Vec::with_capacity(res.tokens.len());
                                let mut hit_stop = false;
                                for &t in &res.tokens {
                                    if !a.job.ignore_eos && stop.contains(&t) {
                                        hit_stop = true;
                                        break;
                                    }
                                    if let Some(tr) = think_reserve {
                                        if t == tr.think_start {
                                            a.in_thinking = true;
                                        } else if t == tr.think_end {
                                            a.in_thinking = false;
                                        }
                                    }
                                    emit.push(t);
                                    a.produced += 1;
                                    if a.produced >= a.job.max_tokens {
                                        break;
                                    }
                                }
                                let mut forced_next = None;
                                if !hit_stop
                                    && a.produced < a.job.max_tokens
                                    && a.in_thinking
                                    && a.effective_reserve > 0
                                    && a.job.max_tokens.saturating_sub(a.produced)
                                        <= a.effective_reserve
                                    && let Some(tr) = think_reserve
                                    && let Some(last_emit) = emit.last_mut()
                                {
                                    *last_emit = tr.think_end;
                                    a.in_thinking = false;
                                    forced_next = Some(tr.think_end);
                                }
                                if !emit.is_empty()
                                    && a.job.events.send(Event::from_tokens(&emit)).is_err()
                                {
                                    let fin = active[slot].take().expect("active");
                                    fin.log_summary();
                                    model.release_slot(slot);
                                    let _ = fin.job.events.send(Event::Done(Finish::Stop));
                                    continue;
                                }
                                if hit_stop {
                                    let fin = active[slot].take().expect("active");
                                    fin.log_summary();
                                    model.release_slot(slot);
                                    let _ = fin.job.events.send(Event::Done(Finish::Stop));
                                } else if a.produced >= a.job.max_tokens
                                    || model.slot_position(slot) >= cap
                                {
                                    let fin = active[slot].take().expect("active");
                                    fin.log_summary();
                                    model.release_slot(slot);
                                    let _ = fin.job.events.send(Event::Done(Finish::Length));
                                } else if let Some(tok) =
                                    forced_next.or_else(|| res.tokens.last().copied())
                                {
                                    a.next_tok = tok;
                                }
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e:#}");
                            for &slot in &synced_slots {
                                if let Some(fin) = active[slot].take() {
                                    fin.log_summary();
                                    model.release_slot(slot);
                                    let _ = fin.job.events.send(Event::Failed(msg.clone()));
                                }
                            }
                        }
                    }
                    ran_batch_spec = true;
                    unsynced_after_spec = active_slots
                        .iter()
                        .copied()
                        .filter(|s| !synced_slots.contains(s) && active[*s].is_some())
                        .collect();
                    if unsynced_after_spec.is_empty() {
                        continue;
                    }
                }
            }
        }

        // Batched plain decode across remaining unsynced slots (or slots at `capacity - 1` so
        // finishing slots retire without desyncing synced peers).
        let step_slots: Vec<usize> = if ran_batch_spec {
            unsynced_after_spec
        } else if batch_spec_k > 0 {
            let cap = model.capacity();
            let near_cap: Vec<usize> = active_slots
                .iter()
                .copied()
                .filter(|&s| cap.saturating_sub(model.slot_position(s)) < 2)
                .collect();
            if near_cap.is_empty() {
                active_slots
            } else {
                near_cap
            }
        } else {
            active_slots
        };
        let tokens: Vec<u32> = step_slots
            .iter()
            .map(|&s| active[s].as_ref().expect("active").next_tok)
            .collect();
        let samplings: Vec<B::Sampling> = step_slots
            .iter()
            .map(|&s| active[s].as_ref().expect("active").sampling)
            .collect();
        // Stepping a slot via plain `step_batch` bypasses drafter sync, so disable further spec on it.
        for &s in &step_slots {
            if let Some(a) = active[s].as_mut() {
                a.spec_synced = false;
                a.batch_spec_synced = false;
            }
        }
        let step_t0 = Instant::now();
        match model.step_batch(&step_slots, &tokens, &samplings) {
            Ok(next_ids) => {
                control
                    .metrics
                    .decode(step_slots.len(), next_ids.len(), step_t0.elapsed());
                control.metrics.speculation(0, 0, step_slots.len());
                for (&slot, mut tok) in step_slots.iter().zip(next_ids) {
                    let a = active[slot].as_mut().expect("active");
                    if !a.job.ignore_eos && stop.contains(&tok) {
                        let fin = active[slot].take().expect("active");
                        fin.log_summary();
                        model.release_slot(slot);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    if let Some(tr) = think_reserve {
                        if tok == tr.think_start {
                            a.in_thinking = true;
                        } else if tok == tr.think_end {
                            a.in_thinking = false;
                        } else if a.in_thinking
                            && a.effective_reserve > 0
                            && a.produced + 1 < a.job.max_tokens
                            && a.job.max_tokens.saturating_sub(a.produced + 1)
                                <= a.effective_reserve
                        {
                            tok = tr.think_end;
                            a.in_thinking = false;
                        }
                    }
                    if a.job.events.send(Event::from_tokens(&[tok])).is_err() {
                        let fin = active[slot].take().expect("active");
                        fin.log_summary();
                        model.release_slot(slot);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    a.produced += 1;
                    a.next_tok = tok;
                    if a.produced >= a.job.max_tokens
                        || model.slot_position(slot) >= model.capacity()
                    {
                        let fin = active[slot].take().expect("active");
                        fin.log_summary();
                        model.release_slot(slot);
                        let _ = fin.job.events.send(Event::Done(Finish::Length));
                    }
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for &slot in &step_slots {
                    if let Some(fin) = active[slot].take() {
                        fin.log_summary();
                        model.release_slot(slot);
                        let _ = fin.job.events.send(Event::Failed(msg.clone()));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use siphon::{SamplingParams, SpecStepOutput};
    use tokio::sync::mpsc::unbounded_channel;

    use super::*;

    struct MockBackend {
        max_batch: usize,
        capacity: usize,
        has_spec: bool,
        positions: Vec<usize>,
        eos: u32,
        spec_rounds: usize,
        batch_steps: usize,
        pool_budget: Option<usize>,
        released_slots: usize,
        batch_spec_k: usize,
        cached_prefixes: Vec<Vec<u32>>,
    }

    impl MockBackend {
        fn new(max_batch: usize, capacity: usize, has_spec: bool, eos: u32) -> Self {
            Self {
                max_batch,
                capacity,
                has_spec,
                positions: vec![0; max_batch],
                eos,
                spec_rounds: 0,
                batch_steps: 0,
                pool_budget: None,
                released_slots: 0,
                batch_spec_k: 0,
                cached_prefixes: Vec::new(),
            }
        }

        fn with_pool_budget(mut self, total_tokens: usize) -> Self {
            self.pool_budget = Some(total_tokens);
            self
        }

        fn with_batch_spec(mut self, k: usize) -> Self {
            self.batch_spec_k = k;
            self
        }
    }

    impl BatchModel for MockBackend {
        type Sampling = u64;

        fn name(&self) -> &'static str {
            "mock"
        }

        fn max_batch(&self) -> usize {
            self.max_batch
        }

        fn capacity(&self) -> usize {
            self.capacity
        }

        fn has_spec(&self) -> bool {
            self.has_spec
        }

        fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling> {
            Ok(sampling.seed)
        }

        fn prefill_slot(
            &mut self,
            slot: usize,
            prompt: &[u32],
            _sampling: Self::Sampling,
        ) -> anyhow::Result<u32> {
            self.positions[slot] = prompt.len();
            Ok(prompt.last().copied().unwrap_or(0) + 1)
        }

        fn prefill_slot_cached(
            &mut self,
            slot: usize,
            prompt: &[u32],
            key: &[u32],
            _media: &[siphon::BatchMedia<'_>],
            save_points: &[usize],
            _sampling: Self::Sampling,
        ) -> anyhow::Result<siphon::BatchPrefillResult> {
            let cached_tokens = self
                .cached_prefixes
                .iter()
                .filter(|p| p.len() < prompt.len() && key.starts_with(p))
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            for &p in save_points {
                if p > 0 && p < key.len() {
                    self.cached_prefixes.push(key[..p].to_vec());
                }
            }
            self.positions[slot] = prompt.len();
            Ok(siphon::BatchPrefillResult {
                first_token: prompt.last().copied().unwrap_or(0) + 1,
                cached_tokens,
                vision_seconds: 0.0,
                vision_cached: 0,
            })
        }

        fn slot_position(&self, slot: usize) -> usize {
            self.positions[slot]
        }

        fn max_batch_spec_draft(&self) -> usize {
            self.batch_spec_k
        }

        fn max_batch_spec_verify_rows(&self) -> usize {
            if self.batch_spec_k > 0 {
                self.max_batch * (self.batch_spec_k + 1)
            } else {
                0
            }
        }

        fn spec_step_slot0(
            &mut self,
            token: u32,
            max_remaining: usize,
            _sampling: Self::Sampling,
        ) -> anyhow::Result<SpecStepOutput> {
            self.spec_rounds += 1;
            let n = max_remaining.clamp(1, 2);
            let mut tokens = Vec::with_capacity(n);
            for i in 1..=n {
                self.positions[0] += 1;
                let next = token + u32::try_from(i).expect("small");
                tokens.push(next);
                if next == self.eos {
                    break;
                }
            }
            Ok(SpecStepOutput { tokens, drafted: 2 })
        }

        fn step_batch_spec(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            k_draft: usize,
            _samplings: &[Self::Sampling],
        ) -> anyhow::Result<Vec<SpecStepOutput>> {
            self.spec_rounds += 1;
            let mut out = Vec::with_capacity(slots.len());
            for (&slot, &tok) in slots.iter().zip(tokens) {
                let mut emitted = Vec::with_capacity(k_draft + 1);
                for i in 1..=k_draft + 1 {
                    self.positions[slot] += 1;
                    let next = tok + u32::try_from(i).expect("small");
                    emitted.push(next);
                    if next == self.eos {
                        break;
                    }
                }
                out.push(SpecStepOutput {
                    tokens: emitted,
                    drafted: k_draft,
                });
            }
            Ok(out)
        }

        fn step_batch(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            _samplings: &[Self::Sampling],
        ) -> anyhow::Result<Vec<u32>> {
            self.batch_steps += 1;
            let mut out = Vec::with_capacity(slots.len());
            for (&slot, &tok) in slots.iter().zip(tokens) {
                self.positions[slot] += 1;
                out.push(tok + 1);
            }
            Ok(out)
        }

        fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
            let Some(budget) = self.pool_budget else {
                return true;
            };
            let used: usize = self
                .positions
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != slot)
                .map(|(_, &p)| p)
                .sum();
            used + prompt_tokens <= budget
        }

        fn release_slot(&mut self, slot: usize) {
            self.positions[slot] = 0;
            self.released_slots += 1;
        }
    }

    fn greedy_sampling() -> SamplingParams {
        SamplingParams::GREEDY
    }

    fn collect_tokens(
        rx: &mut tokio::sync::mpsc::UnboundedReceiver<Event>,
    ) -> (Vec<u32>, usize, Finish) {
        let mut tokens = Vec::new();
        let mut rounds = 0;
        loop {
            match rx.blocking_recv().expect("channel open before Done") {
                Event::Started | Event::Cached(_) | Event::Images(_) => {}
                Event::Round => rounds += 1,
                Event::SmallTokens(buf, n) => tokens.extend_from_slice(&buf[..usize::from(n)]),
                Event::Tokens(ts) => tokens.extend(ts),
                Event::Done(f) => return (tokens, rounds, f),
                Event::Failed(e) => panic!("unexpected failure: {e}"),
            }
        }
    }

    #[test]
    fn solo_speculation_emits_rounds_and_stops_at_eos() {
        let engine = start_continuous_batch("mock-spec", 4, vec![104], || {
            Ok((MockBackend::new(4, 128, true, 104), 128, 4))
        })
        .expect("start mock engine");

        let (tx, mut rx) = unbounded_channel();
        let job = Job::new(
            vec![100],
            10,
            false,
            greedy_sampling(),
            tx,
            Arc::from("solo"),
        );
        assert!(engine.submit(vec![job]).is_ok());

        let (tokens, rounds, finish) = collect_tokens(&mut rx);
        assert_eq!(tokens, vec![101, 102, 103]);
        assert_eq!(rounds, 2);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(engine.stop(), "mock engine stopped");
    }

    #[test]
    fn batched_submission_runs_concurrent_slots_and_finishes_independently() {
        let engine = start_continuous_batch("mock-batch", 4, vec![999], || {
            Ok((MockBackend::new(4, 128, true, 999), 128, 4))
        })
        .expect("start mock batch engine");

        let (tx1, mut rx1) = unbounded_channel();
        let (tx2, mut rx2) = unbounded_channel();
        let j1 = Job::new(vec![10], 4, false, greedy_sampling(), tx1, Arc::from("j1"));
        let j2 = Job::new(vec![20], 2, false, greedy_sampling(), tx2, Arc::from("j2"));
        assert!(engine.submit(vec![j1, j2]).is_ok());

        let (t1, r1, f1) = collect_tokens(&mut rx1);
        let (t2, r2, f2) = collect_tokens(&mut rx2);
        assert_eq!(t1, vec![11, 12, 13, 14]);
        assert_eq!(t2, vec![21, 22]);
        assert_eq!(r1, 0);
        assert_eq!(r2, 0);
        assert_eq!(f1, Finish::Length);
        assert_eq!(f2, Finish::Length);
        assert_eq!(engine.stop(), "mock engine stopped");
    }

    #[test]
    fn pooled_backpressure_waits_for_slot_release_before_admitting_next_job() {
        // Pool budget fits one 10-token prompt (+ decode) at a time, not two simultaneously.
        let engine = start_continuous_batch("mock-pooled", 4, vec![999], || {
            Ok((
                MockBackend::new(4, 128, false, 999).with_pool_budget(16),
                128,
                4,
            ))
        })
        .expect("start mock pooled engine");

        let (tx1, mut rx1) = unbounded_channel();
        let (tx2, mut rx2) = unbounded_channel();
        let j1 = Job::new(
            vec![10; 10],
            3,
            false,
            greedy_sampling(),
            tx1,
            Arc::from("j1"),
        );
        let j2 = Job::new(
            vec![20; 10],
            2,
            false,
            greedy_sampling(),
            tx2,
            Arc::from("j2"),
        );
        assert!(engine.submit(vec![j1, j2]).is_ok());

        let (t1, _, f1) = collect_tokens(&mut rx1);
        let (t2, _, f2) = collect_tokens(&mut rx2);
        assert_eq!(t1, vec![11, 12, 13]);
        assert_eq!(t2, vec![21, 22]);
        assert_eq!(f1, Finish::Length);
        assert_eq!(f2, Finish::Length);
        assert_eq!(engine.stop(), "mock engine stopped");
    }

    #[test]
    fn burst_submissions_up_to_streams_plus_queue_do_not_overflow_channel() {
        // 8 streams + 4 queue = 12 allowed submissions; previously sync_channel(queue + 1)
        // would reject submissions past 5 with spurious QueueFull.
        let engine = start_continuous_batch("mock-burst", 4, vec![999], || {
            Ok((MockBackend::new(8, 128, false, 999), 128, 8))
        })
        .expect("start mock burst engine");

        let mut receivers = Vec::new();
        for i in 0..12u32 {
            let (tx, rx) = unbounded_channel();
            let job = Job::new(
                vec![100 + i],
                2,
                false,
                greedy_sampling(),
                tx,
                Arc::from(format!("burst-{i}")),
            );
            assert!(
                engine.submit(vec![job]).is_ok(),
                "submission {i} failed unexpectedly"
            );
            receivers.push((i, rx));
        }
        for (i, mut rx) in receivers {
            let (tokens, _, finish) = collect_tokens(&mut rx);
            assert_eq!(tokens, vec![101 + i, 102 + i]);
            assert_eq!(finish, Finish::Length);
        }
        assert_eq!(engine.stop(), "mock engine stopped");
    }

    #[test]
    fn batched_spec_and_prefix_caching_emit_rounds_and_cached_events() {
        // Verify save-point selection for ChatML-style prompts (stop = 999).
        let mut p1: Vec<u32> = (1..=40).collect();
        p1.push(999); // system end at len 41
        p1.extend(50..130);
        p1.push(999); // user turn end at len 122
        p1.extend([200, 201]); // assistant header
        assert_eq!(compute_prefix_save_points(&p1, &[999]), vec![41, 122]);

        let engine = start_continuous_batch("mock-batch-spec", 4, vec![999], || {
            Ok((
                MockBackend::new(4, 256, true, 999).with_batch_spec(2),
                256,
                4,
            ))
        })
        .expect("start mock batch spec engine");

        // Turn 1: two concurrent jobs share the 41-token system prefix and use batched spec.
        let mut p2 = p1[..41].to_vec();
        p2.extend(300..310);
        let (tx1, mut rx1) = unbounded_channel();
        let (tx2, mut rx2) = unbounded_channel();
        let j1 = Job::new(
            p1.clone(),
            5,
            false,
            greedy_sampling(),
            tx1,
            Arc::from("b1"),
        );
        let j2 = Job::new(p2, 4, false, greedy_sampling(), tx2, Arc::from("b2"));
        assert!(engine.submit(vec![j1, j2]).is_ok());

        let mut cached1 = 0usize;
        let mut cached2 = 0usize;
        let mut t1 = Vec::new();
        let mut r1 = 0usize;
        while let Some(ev) = rx1.blocking_recv() {
            match ev {
                Event::Cached(n) => cached1 = n,
                Event::Round => r1 += 1,
                Event::SmallTokens(buf, n) => t1.extend_from_slice(&buf[..usize::from(n)]),
                Event::Tokens(ts) => t1.extend(ts),
                Event::Done(_) => break,
                _ => {}
            }
        }
        let mut t2 = Vec::new();
        let mut r2 = 0usize;
        while let Some(ev) = rx2.blocking_recv() {
            match ev {
                Event::Cached(n) => cached2 = n,
                Event::Round => r2 += 1,
                Event::SmallTokens(buf, n) => t2.extend_from_slice(&buf[..usize::from(n)]),
                Event::Tokens(ts) => t2.extend(ts),
                Event::Done(_) => break,
                _ => {}
            }
        }
        assert_eq!(cached1, 0);
        assert_eq!(cached2, 41);
        assert!(
            r1 > 0 && r2 > 0,
            "expected batched spec rounds: r1={r1}, r2={r2}"
        );
        assert_eq!(t1, vec![202, 203, 204, 205, 206]);
        assert_eq!(t2, vec![310, 311, 312, 313]);

        // Turn 2 continuing p1's user turn hits the full 122-token cached prefix.
        let mut p1_turn2 = p1[..122].to_vec();
        p1_turn2.extend([400, 401]);
        let (tx3, mut rx3) = unbounded_channel();
        let j3 = Job::new(p1_turn2, 2, false, greedy_sampling(), tx3, Arc::from("b3"));
        assert!(engine.submit(vec![j3]).is_ok());
        let mut cached3 = 0usize;
        while let Some(ev) = rx3.blocking_recv() {
            if let Event::Cached(n) = ev {
                cached3 = n;
            } else if matches!(ev, Event::Done(_)) {
                break;
            }
        }
        assert_eq!(cached3, 122);
        assert_eq!(engine.stop(), "mock engine stopped");
    }

    #[test]
    fn compute_prefix_save_points_skips_short_effort_header() {
        let stop = [999u32];
        // Turn 0: 11-token reasoning-effort header (< 32).
        // Turn 1: 120-token system prompt (ends at index 131, boundary 132).
        // Turn 2: 20-token user turn (ends at index 151, boundary 152).
        // Assistant lead-in: 6 tokens (total len 158).
        let mut prompt = vec![1u32; 10];
        prompt.push(999);
        prompt.extend(std::iter::repeat_n(2u32, 120));
        prompt.push(999);
        prompt.extend(std::iter::repeat_n(3u32, 19));
        prompt.push(999);
        prompt.extend(std::iter::repeat_n(4u32, 6));
        assert_eq!(compute_prefix_save_points(&prompt, &stop), vec![132, 152]);
    }

    #[test]
    fn thinking_answer_reserve_force_closes_open_think_block() {
        const THINK_START: u32 = 100;
        const THINK_END: u32 = 500;
        let reserve = ThinkReserve {
            think_start: THINK_START,
            think_end: THINK_END,
            reserve: 20,
        };
        assert!(prompt_in_thinking(&[1, 2, THINK_START, 3], reserve));
        assert!(!prompt_in_thinking(
            &[1, THINK_START, 3, THINK_END, 4],
            reserve
        ));
        assert_eq!(effective_think_reserve(90, 20), 20);
        assert_eq!(effective_think_reserve(90, 50), 30);

        let engine = start_continuous_batch_with_hook(
            "test-think-reserve",
            4,
            true,
            vec![999],
            Some(reserve),
            || Ok((MockBackend::new(1, 256, true, 999), 256, 1)),
            |_, _| {},
        )
        .expect("engine starts");
        let (tx, mut rx) = unbounded_channel();
        // Prompt opens `<think>` and requests 90 tokens -> reserve=20 -> forces `</think>` at token 70.
        let job = Job::new(
            vec![1, 2, THINK_START],
            90,
            false,
            greedy_sampling(),
            tx,
            Arc::from("tr"),
        );
        assert!(engine.submit(vec![job]).is_ok());
        let mut emitted = Vec::new();
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                Event::SmallTokens(buf, n) => emitted.extend_from_slice(&buf[..usize::from(n)]),
                Event::Tokens(ts) => emitted.extend(ts),
                Event::Done(_) => break,
                _ => {}
            }
        }
        assert_eq!(emitted.len(), 90);
        assert_eq!(
            emitted.iter().position(|&t| t == THINK_END),
            Some(69),
            "expected forced </think> at 0-based index 69 (70th token, leaving 20 tokens for answer)"
        );
        // Token immediately following </think> must be seeded from THINK_END (MockBackend adds +1).
        assert_eq!(emitted[70], THINK_END + 1);
        assert_eq!(engine.stop(), "mock engine stopped");
    }
}
