//! Architecture-agnostic continuous-batching and solo-speculation worker loop.
//!
//! Model backends (such as Qwen 4 MoE or future transformer/hybrid architectures) implement
//! [`ContinuousBatchBackend`] and plug directly into [`start_continuous_batch`] to get
//! multi-slot admission, solo speculative decoding, batched plain decode, client disconnect
//! cleanup, and graceful server drain.

use std::{
    collections::VecDeque,
    sync::{
        Arc, PoisonError,
        mpsc::{Receiver, RecvTimeoutError, sync_channel},
    },
    thread,
    time::Duration,
};

use anyhow::Context as _;

use super::{CANCELLED, Control, Engine, Event, Finish, Job, Sampling};

/// Result of one speculative decode round from a [`ContinuousBatchBackend`].
#[derive(Debug, Clone)]
pub(super) struct SpecStepOutput {
    /// Target-verified tokens emitted this round (always at least one).
    pub(super) tokens: Vec<u32>,
    /// Number of candidate tokens drafted before verification.
    pub(super) drafted: usize,
}

/// Model-agnostic continuous-batching and solo-speculation backend interface.
pub(super) trait ContinuousBatchBackend {
    /// Backend-specific compiled sampling parameters for one request.
    type Sampling: Copy;

    /// Short label used in shutdown log reports (e.g. `"qwen4"`).
    fn name(&self) -> &'static str;

    /// Maximum number of concurrent slots allocated on the device.
    fn max_batch(&self) -> usize;

    /// Per-slot context length capacity in tokens.
    fn capacity(&self) -> usize;

    /// Whether slot 0 has an attached speculative drafter (MTP, DFlash 2, etc.).
    fn has_spec(&self) -> bool;

    /// Converts request-level [`Sampling`] into backend sampling parameters.
    fn make_sampling(&self, sampling: &Sampling) -> anyhow::Result<Self::Sampling>;

    /// Prefills `prompt` into `slot` and returns its first generated token ID.
    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> anyhow::Result<u32>;

    /// Current sequence length (in tokens) stored in `slot`.
    fn slot_position(&self, slot: usize) -> usize;

    /// Runs one speculative decode step on slot 0 when running solo with a synced drafter.
    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> anyhow::Result<SpecStepOutput>;

    /// Runs one batched plain decode step across `slots` (aligned 1-to-1 with `tokens` and
    /// `samplings`), returning one next token ID per slot.
    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>>;
}

/// Spawns a dedicated worker thread that loads a [`ContinuousBatchBackend`] and serves
/// requests through [`run_continuous_batch`].
#[cfg_attr(
    all(not(target_os = "linux"), not(test)),
    expect(
        dead_code,
        reason = "called by CUDA backends on Linux and by unit tests"
    )
)]
pub(super) fn start_continuous_batch<B, F>(
    thread_name: &str,
    queue_len: usize,
    stop: Vec<u32>,
    load: F,
) -> anyhow::Result<Engine>
where
    B: ContinuousBatchBackend,
    F: FnOnce() -> anyhow::Result<(B, usize, usize)> + Send + 'static,
{
    let (jobs, queue) = sync_channel(queue_len + 1);
    let (ready, loaded) = sync_channel(1);
    let control = Arc::new(Control::default());
    let engine_control = Arc::clone(&control);
    let name_owned = thread_name.to_owned();
    thread::Builder::new()
        .name(name_owned)
        .spawn(move || match load() {
            Ok((model, capacity, streams)) => {
                let _ = ready.send(Ok((capacity, streams)));
                run_continuous_batch(model, &queue, &stop, &engine_control);
            }
            Err(e) => {
                let _ = ready.send(Err(e));
            }
        })?;
    let (capacity, active_streams) = loaded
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
}

/// Runs the continuous-batching worker loop for any [`ContinuousBatchBackend`].
#[expect(
    clippy::too_many_lines,
    reason = "manages slot admission, solo speculation, batched decode, and drain in one event loop"
)]
pub(super) fn run_continuous_batch<B: ContinuousBatchBackend>(
    mut model: B,
    queue: &Receiver<Vec<Job>>,
    stop: &[u32],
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
            job.start();
            let _ = job.events.send(Event::Started);
            let sampling = match model.make_sampling(&job.sampling) {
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
            let first_tok = match model.prefill_slot(slot, &job.prompt, sampling) {
                Ok(t) => t,
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    continue;
                }
            };
            if job.events.is_closed() {
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if job.cancelled() {
                let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
                continue;
            }
            if !job.ignore_eos && stop.contains(&first_tok) {
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if job.events.send(Event::from_tokens(&[first_tok])).is_err() {
                let _ = job.events.send(Event::Done(Finish::Stop));
                continue;
            }
            if 1 >= job.max_tokens || model.slot_position(slot) >= model.capacity() {
                let _ = job.events.send(Event::Done(Finish::Length));
                continue;
            }
            *entry = Some(ActiveSlotJob {
                job,
                sampling,
                next_tok: first_tok,
                produced: 1,
                spec_synced: slot == 0 && has_spec,
            });
        }

        // Retire any active jobs whose client closed or was cancelled before stepping.
        for entry in &mut active {
            if let Some(a) = entry.as_ref() {
                if a.job.events.is_closed() {
                    let finished = entry.take().expect("checked");
                    let _ = finished.job.events.send(Event::Done(Finish::Stop));
                } else if a.job.cancelled() {
                    let finished = entry.take().expect("checked");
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
            match model.spec_step_slot0(a.next_tok, remain, a.sampling) {
                Ok(res) => {
                    if res.drafted > 0 && a.job.events.send(Event::Round).is_err() {
                        let fin = active[0].take().expect("checked");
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
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    if hit_stop {
                        let fin = active[0].take().expect("checked");
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                    } else if a.produced >= a.job.max_tokens
                        || model.slot_position(0) >= model.capacity()
                    {
                        let fin = active[0].take().expect("checked");
                        let _ = fin.job.events.send(Event::Done(Finish::Length));
                    } else if let Some(&last) = res.tokens.last() {
                        a.next_tok = last;
                    }
                }
                Err(e) => {
                    let fin = active[0].take().expect("checked");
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
        match model.step_batch(&active_slots, &tokens, &samplings) {
            Ok(next_ids) => {
                for (&slot, tok) in active_slots.iter().zip(next_ids) {
                    let a = active[slot].as_mut().expect("active");
                    if !a.job.ignore_eos && stop.contains(&tok) {
                        let fin = active[slot].take().expect("active");
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    if a.job.events.send(Event::from_tokens(&[tok])).is_err() {
                        let fin = active[slot].take().expect("active");
                        let _ = fin.job.events.send(Event::Done(Finish::Stop));
                        continue;
                    }
                    a.produced += 1;
                    a.next_tok = tok;
                    if a.produced >= a.job.max_tokens
                        || model.slot_position(slot) >= model.capacity()
                    {
                        let fin = active[slot].take().expect("active");
                        let _ = fin.job.events.send(Event::Done(Finish::Length));
                    }
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for &slot in &active_slots {
                    if let Some(fin) = active[slot].take() {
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
            }
        }
    }

    impl ContinuousBatchBackend for MockBackend {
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

        fn make_sampling(&self, sampling: &Sampling) -> anyhow::Result<Self::Sampling> {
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
    }

    fn greedy_sampling() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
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
}
