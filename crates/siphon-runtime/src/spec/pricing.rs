//! Offline width-policy pricing, timing sweeps, and greedy reference decoders.

use std::{sync::Arc, time::Instant};

use anyhow::ensure;
use half::bf16;

use super::{Drafts, Plain, Speculator, SweepRow, Width, WidthPolicy};
use crate::{
    draft::STEPS,
    model::{Accept, Model, SavedState, VerifyTokens},
    ops::spec::VERIFY_ROWS,
    weights::draft::HIDDEN,
};

impl Speculator {
    /// Greedy decoding through the verify pass one row at a time, `n` tokens after the
    /// `first` that [`Self::prefill`] returned (after [`Self::restart`] if needed), with a
    /// draft round of 7 drafts at each anchor. Returns the tokens and, for each anchor
    /// (`first`, then each token but the last), the drafts that follow it with their
    /// confidences. A round sees the same drafts at a given anchor whatever the rounds
    /// before it verified, so these rows price any width policy offline.
    pub fn sweep(
        &mut self,
        model: &mut Model,
        n: usize,
    ) -> anyhow::Result<(Vec<u32>, Vec<SweepRow>)> {
        let stream = Arc::clone(model.stream());
        self.sync_draft_sampling(model)?;
        self.draft.set_round_inputs(
            &stream,
            &self.plain_taps.slice(..0),
            model.position(),
            model.verify_anchor()?,
        )?;
        let mut tokens = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n);
        while tokens.len() < n {
            self.draft
                .replay_round(&stream, &self.linear, model.draft_shared(), STEPS)?;
            let drafts = stream
                .clone_dtoh(self.draft.draft_ids())?
                .into_iter()
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            let confidence = stream.clone_dtoh(self.draft.confidences())?;
            rows.push(SweepRow { drafts, confidence });
            let start = model.position();
            let verdict = model.verify(
                VerifyTokens::Drafts(self.draft.draft_ids().slice(..0)),
                Accept::Greedy,
            )?;
            tokens.push(verdict.next());
            let next = [i32::try_from(verdict.next())?];
            self.draft
                .note_tokens(&stream, model.draft_shared(), &next)?;
            self.draft.set_round_inputs(
                &stream,
                &model.verify_taps()?,
                start,
                model.verify_anchor()?,
            )?;
        }
        Ok((tokens, rows))
    }
}

/// Timed verify passes per width that [`price`] takes the fastest of.
const PRICE_REPEATS: usize = 8;

/// Times `repeats` verify passes of `m` rows from `saved`, each keeping one row, after
/// three untimed ones (the first captures the graph), in ms. `rows` holds the tokens,
/// at least `repeats + 2 + m` of them.
pub fn verify_times(
    model: &mut Model,
    saved: &SavedState,
    rows: &[u32],
    m: usize,
    repeats: usize,
) -> anyhow::Result<Vec<f64>> {
    ensure!(
        rows.len() >= repeats + 2 + m,
        "{} rows cannot time {repeats} verify passes of {m} rows",
        rows.len()
    );
    model.restore_state(saved)?;
    let mut times = Vec::with_capacity(repeats);
    for i in 0..repeats + 3 {
        let window = &rows[i..i + m];
        model.stream().synchronize()?;
        let t = Instant::now();
        model.verify(VerifyTokens::Host(window), Accept::Rows(1))?;
        if i >= 3 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(times)
}

/// Times `repeats` plain steps that record the draft's taps from `saved`, each with the
/// copy of its taps the round loop makes, after three untimed ones (the first captures the
/// graph), in ms. `rows` holds the tokens, at least `repeats + 3` of them.
pub fn plain_times(
    model: &mut Model,
    saved: &SavedState,
    rows: &[u32],
    repeats: usize,
) -> anyhow::Result<Vec<f64>> {
    ensure!(
        rows.len() >= repeats + 3,
        "{} rows cannot time {repeats} plain steps",
        rows.len()
    );
    model.restore_state(saved)?;
    let stream = Arc::clone(model.stream());
    let mut copy = stream.alloc_zeros::<bf16>(model.tap_layout().len() * HIDDEN)?;
    let mut times = Vec::with_capacity(repeats);
    for (i, &token) in rows[..repeats + 3].iter().enumerate() {
        stream.synchronize()?;
        let t = Instant::now();
        model.step_with_taps(token)?;
        stream.memcpy_dtod(&model.step_taps()?, &mut copy)?;
        if i >= 3 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(times)
}

/// Median of a non-empty timing sample in ms. Using the median instead of the minimum
/// prevents wide verify widths (whose MoE expert-routing diversity has much higher
/// variance than `W=1`) from being systematically underpriced relative to narrow widths.
fn median_ms(mut times: Vec<f64>) -> f64 {
    if times.is_empty() {
        return f64::INFINITY;
    }
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    if times.len() % 2 == 1 {
        times[mid]
    } else {
        f64::midpoint(times[mid - 1], times[mid])
    }
}

/// Prices an adaptive `speculator` at the state `saved`, which [`Speculator::prefill`]
/// left with `first` as its result, and returns its policy with the prices: each width at
/// the median of a few verify passes of that width, plus the steady-state draft and host
/// time per round of a short warmup generation, and a plain step with taps at the median
/// of a few. `rows` holds tokens for the verify passes (see [`verify_times`]). Leaves the
/// model at `saved`.
pub fn price(
    model: &mut Model,
    speculator: &mut Speculator,
    saved: &SavedState,
    rows: &[u32],
    first: u32,
) -> anyhow::Result<WidthPolicy> {
    let Width::Adaptive(policy) = speculator.width().clone() else {
        anyhow::bail!("only an adaptive width is priced");
    };
    let mut verify = [f64::INFINITY; VERIFY_ROWS];
    for &w in policy.widths() {
        let times = verify_times(model, saved, rows, w, PRICE_REPEATS)?;
        verify[w - 1] = median_ms(times);
    }
    let plain = median_ms(plain_times(model, saved, rows, PRICE_REPEATS)?);
    model.restore_state(saved)?;
    speculator.restart(model, first)?;
    speculator.set_width(Width::Adaptive(policy.clone().with_plain(None)?))?;
    // Warm up the draft graph and copy stream before timing steady-state `draft + host`
    // overhead so cold first-round setup does not inflate `other` / `probe_ms`.
    let warmed = speculator.generate(model, 16, Drafts::Dspark);
    let timed = warmed.and_then(|_| {
        model.restore_state(saved)?;
        speculator.restart(model, first)?;
        speculator.generate(model, 64, Drafts::Dspark)
    });
    speculator.set_width(Width::Adaptive(policy.clone()))?;
    timed?;
    let stats = speculator.stats();
    let rounds = stats.rounds.max(1) as f64;
    // `generate` runs one initial draft round before the verify loop whose time lands in
    // `stats.host()` rather than `stats.draft`; subtract one draft round from host time so
    // `other` measures steady-state per-round `draft + host`.
    let draft_ms = stats.draft.as_secs_f64() * 1e3 / rounds;
    let host_ms = (stats.host().as_secs_f64() * 1e3 - draft_ms).max(0.0) / rounds;
    let other = draft_ms + host_ms;
    model.restore_state(saved)?;
    WidthPolicy::new(
        policy.widths(),
        verify.map(|v| if v.is_finite() { v + other } else { 1.0 }),
    )?
    .with_plain(Some(Plain {
        step_ms: plain,
        probe_ms: other,
    }))
}

/// Greedy decoding through the verify pass one row at a time: `n` tokens after `first`,
/// from the model's current position. The reference that speculative output must equal.
pub fn greedy_by_verify(model: &mut Model, first: u32, n: usize) -> anyhow::Result<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let mut token = first;
    while out.len() < n {
        token = model
            .verify(VerifyTokens::Host(&[token]), Accept::Greedy)?
            .next();
        out.push(token);
    }
    Ok(out)
}

/// Greedy decoding one token at a time from the model's current position, `n` tokens
/// after `first`: a plain step ([`Model::step`]) for each token whose index `stepped`
/// holds (ascending), a verify pass of one row for the others. Plain steps sum in other
/// orders than the verify pass, so the output of a speculator that fell back to plain
/// steps must equal this for its [`super::SpecStats::stepped`].
pub fn greedy_by_path(
    model: &mut Model,
    first: u32,
    n: usize,
    stepped: &[usize],
) -> anyhow::Result<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let mut token = first;
    let mut steps = stepped.iter().peekable();
    while out.len() < n {
        token = if steps.next_if_eq(&&out.len()).is_some() {
            model.step(token, None)?
        } else {
            model
                .verify(VerifyTokens::Host(&[token]), Accept::Greedy)?
                .next()
        };
        out.push(token);
    }
    Ok(out)
}
