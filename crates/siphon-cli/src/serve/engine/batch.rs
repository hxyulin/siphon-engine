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
    start_continuous_batch_with_hook(thread_name, queue_len, false, stop, load, |_, _| {})
}

/// Like [`start_continuous_batch`], invoking `on_loaded` once the model finishes loading so the
/// backend can register telemetry handles (such as a VMM [`siphon_cuda::vmm::PagePoolUsage`])
/// on the engine's [`Control`].
pub(super) fn start_continuous_batch_with_hook<B, F, H>(
    thread_name: &str,
    queue_len: usize,
    greedy: bool,
    stop: Vec<u32>,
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
                run_continuous_batch(model, &queue, &stop, greedy, &engine_control);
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
    /// Active scheduler stream phase gauge handle (held for RAII drop).
    _stream: ActiveStream,
    /// Per-job telemetry for the engine summary log line.
    prefill_s: f64,
    decode_start: Instant,
    spec_rounds: usize,
    spec_accepted: usize,
}

impl<S> ActiveSlotJob<S> {
    fn log_summary(&self) {
        if let Some(log) = self.job.log.upgrade() {
            let decode_s = self.decode_start.elapsed().as_secs_f64();
            let summary = if self.spec_rounds > 0 {
                format!(
                    "prefill={} ({:.3}s) decode={} ({:.3}s) spec_rounds={} accepted={}",
                    self.job.prompt.len(),
                    self.prefill_s,
                    self.produced,
                    decode_s,
                    self.spec_rounds,
                    self.spec_accepted
                )
            } else {
                format!(
                    "prefill={} ({:.3}s) decode={} ({:.3}s)",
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
    control: &Control,
) {
    let max_batch = model.max_batch().max(1);
    let has_spec = model.has_spec();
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
            let (first_tok, vision_s, vision_cached) = if job.images.is_empty() {
                match model.prefill_slot(slot, &job.prompt, sampling) {
                    Ok(t) => (t, 0.0, 0),
                    Err(e) => {
                        model.release_slot(slot);
                        let _ = job.events.send(Event::Failed(format!("{e:#}")));
                        continue;
                    }
                }
            } else {
                let media: Vec<siphon::BatchMedia<'_>> = job
                    .images
                    .iter()
                    .map(|img| siphon::BatchMedia {
                        offset: img.offset,
                        image: &img.image,
                    })
                    .collect();
                match model.prefill_slot_multimodal(slot, &job.prompt, &media, sampling) {
                    Ok(res) => res,
                    Err(e) => {
                        model.release_slot(slot);
                        let _ = job.events.send(Event::Failed(format!("{e:#}")));
                        continue;
                    }
                }
            };
            let prefill_s = prefill_t0.elapsed().as_secs_f64();
            if !job.images.is_empty() {
                let _ = job.events.send(Event::Images(ImageStats {
                    encoded: job.images.len().saturating_sub(vision_cached),
                    ms: vision_s * 1000.0,
                    cached: vision_cached,
                }));
            }
            control.metrics.prefill(job.prompt.len());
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
            *entry = Some(ActiveSlotJob {
                job,
                sampling,
                next_tok: first_tok,
                produced: 1,
                spec_synced: slot == 0 && has_spec,
                _stream: stream,
                prefill_s,
                decode_start: Instant::now(),
                spec_rounds: 0,
                spec_accepted: 0,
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
            let step_t0 = Instant::now();
            match model.spec_step_slot0(a.next_tok, remain, a.sampling) {
                Ok(res) => {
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
                        emit.push(t);
                        a.produced += 1;
                        if a.produced >= a.job.max_tokens {
                            break;
                        }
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
                    } else if let Some(&last) = res.tokens.last() {
                        a.next_tok = last;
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

        // Batched plain decode across all active slots (`B = 1..=max_batch`).
        let tokens: Vec<u32> = active_slots
            .iter()
            .map(|&s| active[s].as_ref().expect("active").next_tok)
            .collect();
        let samplings: Vec<B::Sampling> = active_slots
            .iter()
            .map(|&s| active[s].as_ref().expect("active").sampling)
            .collect();
        // Stepping slot 0 via `step_batch` bypasses drafter sync, so disable further spec on it.
        if active_slots.len() > 1
            && let Some(a0) = active[0].as_mut()
        {
            a0.spec_synced = false;
        }
        let step_t0 = Instant::now();
        match model.step_batch(&active_slots, &tokens, &samplings) {
            Ok(next_ids) => {
                control
                    .metrics
                    .decode(active_slots.len(), next_ids.len(), step_t0.elapsed());
                control.metrics.speculation(0, 0, active_slots.len());
                for (&slot, tok) in active_slots.iter().zip(next_ids) {
                    let a = active[slot].as_mut().expect("active");
                    if !a.job.ignore_eos && stop.contains(&tok) {
                        let fin = active[slot].take().expect("active");
                        fin.log_summary();
                        model.release_slot(slot);
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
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
                for &slot in &active_slots {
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
            }
        }

        fn with_pool_budget(mut self, total_tokens: usize) -> Self {
            self.pool_budget = Some(total_tokens);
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

        fn slot_position(&self, slot: usize) -> usize {
            self.positions[slot]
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
}
