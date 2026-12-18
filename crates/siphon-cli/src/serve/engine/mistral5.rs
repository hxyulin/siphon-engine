//! Mistral 5 (`NemoChonk`) NVIDIA CUDA engine adapter for `siphon serve`.
//!
//! Uses Laminar's 34-kernel `stdlib/mistral5.lam` CUDA bundle (`sm_120a` Blackwell / `sm_89` Ada /
//! `sm_80`+), 3-token sequential MTP with GPU GDP rollback, and a bit-exact 2-slot KV+GDP prefix
//! cache for multi-turn agentic sessions.

use std::{
    sync::{
        Arc, PoisonError,
        atomic::Ordering,
        mpsc::{Receiver, sync_channel},
    },
    thread,
    time::Instant,
};

use anyhow::{Context as _, ensure};
use siphon::Mistral5Config;
use siphon_runtime::mistral5::{
    DEFAULT_PREFILL_CHUNK, Mistral5CudaModel, Mistral5DensePrecision, Mistral5KvPrecision,
    Mistral5MoePrecision, Mistral5PrefixSnapshot, sample_logits,
};

use super::{CANCELLED, Control, Engine, Event, Finish, Job, Load, Options};
use crate::serve::log::log;

#[derive(Default)]
struct CudaPrefixCache {
    after_prompt: Option<Mistral5PrefixSnapshot>,
    after_turn: Option<Mistral5PrefixSnapshot>,
}

impl CudaPrefixCache {
    fn best_match(&self, prompt: &[u32]) -> Option<&Mistral5PrefixSnapshot> {
        let candidates = [self.after_turn.as_ref(), self.after_prompt.as_ref()];
        candidates
            .into_iter()
            .flatten()
            .filter(|snap| {
                let n = snap.tokens().len();
                n > 0 && prompt.len() > n && prompt.starts_with(snap.tokens())
            })
            .max_by_key(|snap| snap.tokens().len())
    }
}

/// Loads a Mistral 5 checkpoint on NVIDIA CUDA and spawns the serving worker thread.
pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    ensure!(
        Mistral5Config::is_mistral5_dir(&options.model_dir),
        "Mistral 5 CUDA engine requires a `params.json` with `hybrid_layer_pattern`"
    );
    let capacity = options.capacity.unwrap_or(65_536).max(1024);
    let default_chunk = if capacity >= 131_072 {
        64
    } else {
        DEFAULT_PREFILL_CHUNK
    };
    let max_chunk = options.prefill_chunk.unwrap_or(default_chunk).clamp(1, 512);
    let quant_manifest =
        siphon_runtime::absvq::SiphonQuantManifest::load_optional(&options.model_dir)?;
    let precision = if options.int8_weights {
        Mistral5DensePrecision::Int8
    } else if options.fp8_weights || options.auto_weights {
        Mistral5DensePrecision::Mxfp8
    } else {
        Mistral5DensePrecision::Bf16
    };
    let kv_precision = if options.kv == "nvfp4-host" {
        Mistral5KvPrecision::Nvfp4Host
    } else if options.kv == "nvfp4" {
        Mistral5KvPrecision::Nvfp4
    } else if options.kv == "bf16" {
        Mistral5KvPrecision::Bf16
    } else {
        quant_manifest
            .as_ref()
            .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
    };
    let moe_precision = Mistral5MoePrecision::from_cli_str(&options.experts);
    let mut model = Mistral5CudaModel::load_with_options(
        options.gpu_index,
        &options.model_dir,
        capacity,
        max_chunk,
        precision,
        kv_precision,
        moe_precision,
    )
    .context("loading Mistral 5 CUDA model")?;
    let use_mtp = model.has_mtp()
        && !options.draft.eq_ignore_ascii_case("off")
        && !options.draft.eq_ignore_ascii_case("none");
    let draft_steps = if use_mtp { model.mtp_depth() } else { 0 };
    #[expect(clippy::cast_precision_loss, reason = "display GiB")]
    let gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    log!(
        "Mistral 5 CUDA engine ready: {} | dense={:?} | kv={:?} | moe={:?} | mtp_depth={} | weights={gib:.2} GiB | context={capacity}",
        model.device_name(),
        model.dense_precision(),
        model.kv_precision(),
        model.moe_precision(),
        draft_steps,
    );

    let queue = options.queue.max(1);
    let (tx, rx) = sync_channel::<Vec<Job>>(queue + 2);
    let load = Arc::new(Load::default());
    let control = Arc::new(Control::default());
    let thread_control = Arc::clone(&control);
    let greedy_override = options.greedy;

    thread::Builder::new()
        .name("siphon-mistral5-cuda".to_owned())
        .spawn(move || {
            worker_loop(
                &mut model,
                &rx,
                &stop,
                capacity,
                draft_steps,
                greedy_override,
                &thread_control,
            );
        })
        .context("spawning Mistral 5 CUDA engine thread")?;

    Ok(Engine {
        jobs: tx,
        max_context: capacity,
        load,
        queue,
        streams: 1,
        control,
    })
}

fn worker_loop(
    model: &mut Mistral5CudaModel,
    rx: &Receiver<Vec<Job>>,
    stop: &[u32],
    capacity: usize,
    draft_steps: usize,
    greedy_override: bool,
    control: &Control,
) {
    let mut prefix_cache = CudaPrefixCache::default();
    while let Ok(batch) = rx.recv() {
        for mut job in batch {
            if control.cancel.load(Ordering::Relaxed) {
                let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
                continue;
            }
            if job.events.is_closed() {
                continue;
            }
            if let Some(ticket) = job.ticket.as_mut() {
                ticket.start();
            }
            run_job(
                model,
                &mut prefix_cache,
                &job,
                stop,
                capacity,
                draft_steps,
                greedy_override,
                control,
            );
        }
        let stopper = control
            .stopped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(tx) = stopper {
            let _ = tx.send("Mistral 5 CUDA engine stopped cleanly".to_owned());
            return;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete CUDA request prefill, prefix cache, and MTP decode loop"
)]
fn run_job(
    model: &mut Mistral5CudaModel,
    prefix_cache: &mut CudaPrefixCache,
    job: &Job,
    stop: &[u32],
    capacity: usize,
    draft_steps: usize,
    greedy_override: bool,
    control: &Control,
) {
    if job.prompt.is_empty() {
        let _ = job.events.send(Event::Failed("empty prompt".to_owned()));
        return;
    }
    if job.prompt.len() >= capacity {
        let _ = job.events.send(Event::Failed(format!(
            "prompt of {} tokens exceeds CUDA context limit of {capacity}",
            job.prompt.len()
        )));
        return;
    }
    if job.events.send(Event::Started).is_err() {
        return;
    }
    let max_gen = job
        .max_tokens
        .min(capacity.saturating_sub(job.prompt.len()));
    if max_gen == 0 {
        let _ = job.events.send(Event::Done(Finish::Length));
        return;
    }

    let temp = if greedy_override {
        0.0
    } else {
        job.sampling.temperature
    };
    let top_p = job.sampling.top_p;
    let min_p = job.sampling.min_p;
    let mut rng = job.sampling.seed;
    let use_mtp = draft_steps > 0 && model.has_mtp();

    let t_pre = Instant::now();
    let mut cached_tokens = 0usize;
    let mut first_tok_opt = None;
    if let Some(snap) = prefix_cache.best_match(&job.prompt) {
        let prefix_len = snap.tokens().len();
        let suffix = &job.prompt[prefix_len..];
        if use_mtp {
            match model.restore_prefix_and_prefill_mtp(snap, suffix, temp, top_p, min_p, &mut rng) {
                Ok(Some(t)) => {
                    cached_tokens = prefix_len;
                    first_tok_opt = Some(t);
                }
                Ok(None) => {}
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            }
        } else {
            match model.restore_prefix_and_prefill(snap, suffix) {
                Ok(logits) => {
                    cached_tokens = prefix_len;
                    first_tok_opt = Some(sample_logits(logits, temp, top_p, min_p, &mut rng));
                }
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            }
        }
    }
    let first_tok = if let Some(t) = first_tok_opt {
        t
    } else {
        if let Err(e) = model.reset() {
            let _ = job.events.send(Event::Failed(format!("{e:#}")));
            return;
        }
        if use_mtp {
            match model.prefill_mtp(&job.prompt, temp, top_p, min_p, &mut rng) {
                Ok(t) => t,
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            }
        } else {
            match model.prefill(&job.prompt) {
                Ok(logits) => sample_logits(logits, temp, top_p, min_p, &mut rng),
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            }
        }
    };
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    if cached_tokens > 0 {
        let _ = job.events.send(Event::Cached(cached_tokens));
    }
    let mut fed_tokens = job.prompt.clone();
    prefix_cache.after_prompt = model
        .capture_prefix_snapshot(fed_tokens.clone())
        .ok()
        .flatten();
    prefix_cache.after_turn = None;

    if !job.ignore_eos && stop.contains(&first_tok) {
        let _ = job.events.send(Event::Done(Finish::Stop));
        return;
    }
    if job.events.send(Event::from_tokens(&[first_tok])).is_err() {
        return;
    }
    let mut generated = 1usize;
    let mut last_tok = first_tok;
    if generated >= max_gen {
        let _ = job.events.send(Event::Done(Finish::Length));
        return;
    }

    let t_dec = Instant::now();
    let mut finish = Finish::Length;
    let mut track_exact = true;
    while generated < max_gen {
        if control.cancel.load(Ordering::Relaxed) {
            let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
            return;
        }
        if job.events.is_closed() {
            return;
        }
        if use_mtp {
            let remaining = max_gen - generated;
            let k = draft_steps.min(remaining.saturating_sub(1));
            let res = match model.step_mtp(last_tok, k, temp, top_p, min_p, &mut rng) {
                Ok(r) => r,
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            };
            if track_exact {
                fed_tokens.push(last_tok);
                if res.tokens.len() > 1 {
                    fed_tokens.extend_from_slice(&res.tokens[..res.tokens.len() - 1]);
                }
                if fed_tokens.len() != model.position() {
                    track_exact = false;
                }
            }
            let mut emit = Vec::with_capacity(res.tokens.len());
            let mut stopped = false;
            for tok in res.tokens {
                if !job.ignore_eos && stop.contains(&tok) {
                    stopped = true;
                    finish = Finish::Stop;
                    break;
                }
                emit.push(tok);
                last_tok = tok;
                generated += 1;
                if generated >= max_gen {
                    break;
                }
            }
            if !emit.is_empty() {
                let _ = job.events.send(Event::Round);
                if job.events.send(Event::from_tokens(&emit)).is_err() {
                    return;
                }
            }
            if stopped {
                break;
            }
        } else {
            let tok = match model.step(last_tok) {
                Ok(logits) => sample_logits(logits, temp, top_p, min_p, &mut rng),
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            };
            if track_exact {
                fed_tokens.push(last_tok);
                if fed_tokens.len() != model.position() {
                    track_exact = false;
                }
            }
            if !job.ignore_eos && stop.contains(&tok) {
                finish = Finish::Stop;
                break;
            }
            if job.events.send(Event::from_tokens(&[tok])).is_err() {
                return;
            }
            last_tok = tok;
            generated += 1;
        }
    }
    if track_exact && fed_tokens.len() == model.position() {
        prefix_cache.after_turn = model.capture_prefix_snapshot(fed_tokens).ok().flatten();
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "logging throughput")]
    let tok_s = if dec_s > 0.0 && generated > 1 {
        (generated - 1) as f64 / dec_s
    } else {
        0.0
    };
    log!(
        "{}: Mistral 5 CUDA done prompt={} cached={} gen={} prefill={prefill_ms:.1}ms decode={tok_s:.1} tok/s ({finish:?})",
        job.label,
        job.prompt.len(),
        cached_tokens,
        generated
    );
    let _ = job.events.send(Event::Done(finish));
}
