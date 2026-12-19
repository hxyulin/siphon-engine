//! Muse Glimmer 1.5 (`30B` dense 3:1 SWA-2048 / global NoPE) NVIDIA CUDA engine adapter for
//! `siphon serve`.
//!
//! Uses Laminar's 20-kernel `stdlib/muse_glimmer.lam` CUDA bundle (`sm_120a` Blackwell / `sm_89`
//! Ada / `sm_80`+), ModelOpt `W4A16_NVFP4` weights, 1M-context unit-scale NVFP4 global KV cache,
//! and optional `DFlash-2` speculative decoding (NVFP4 or BF16 drafter via `--drafter`).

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
use siphon::{ModelArch, detect_model_arch};
use siphon_runtime::muse_glimmer::{MuseGlimmerCudaModel, MuseGlimmerKvMode, sample_logits_host};

use super::{CANCELLED, Control, Engine, Event, Finish, Job, Load, Options};
use crate::serve::log::log;

/// Loads a Muse Glimmer 1.5 checkpoint on NVIDIA CUDA and spawns the serving worker thread.
pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    ensure!(
        detect_model_arch(&options.model_dir).is_ok_and(|a| a == ModelArch::MuseGlimmer),
        "Muse Glimmer CUDA engine requires a `config.json` with `model_type: \"muse_glimmer\"`"
    );
    let capacity = options.capacity.unwrap_or(65_536).max(4096);
    let kv_mode = if options.kv.eq_ignore_ascii_case("bf16") {
        MuseGlimmerKvMode::Bf16
    } else {
        MuseGlimmerKvMode::Nvfp4
    };
    let use_draft =
        !options.draft.eq_ignore_ascii_case("off") && !options.draft.eq_ignore_ascii_case("none");
    let dflash_dir = if use_draft {
        options.drafter.as_deref()
    } else {
        None
    };

    let mut model = MuseGlimmerCudaModel::new(&options.model_dir, dflash_dir, kv_mode, capacity)
        .context("loading Muse Glimmer 1.5 CUDA model")?;
    if options.vision.is_some() {
        model
            .attach_vision(&options.model_dir)
            .context("loading Muse Glimmer 1.5 CUDA vision encoder")?;
    }
    #[expect(clippy::cast_precision_loss, reason = "display GiB")]
    let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let dflash_desc = dflash_dir.map_or("off".to_owned(), |p| {
        p.file_name().map_or_else(
            || p.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        )
    });
    log!(
        "Muse Glimmer 1.5 CUDA engine ready: {} | kv={:?} | dflash2={} | vision={} | weights={gib:.2} GiB | context={capacity}",
        model.device_name(),
        model.kv_mode(),
        dflash_desc,
        if model.has_vision() { "on" } else { "off" },
    );

    let queue = options.queue.max(1);
    let (tx, rx) = sync_channel::<Vec<Job>>(queue + 2);
    let load = Arc::new(Load::default());
    let control = Arc::new(Control::default());
    let thread_control = Arc::clone(&control);
    let greedy_override = options.greedy;

    thread::Builder::new()
        .name("siphon-muse-glimmer-cuda".to_owned())
        .spawn(move || {
            worker_loop(
                &mut model,
                &rx,
                &stop,
                capacity,
                greedy_override,
                &thread_control,
            );
        })
        .context("spawning Muse Glimmer CUDA engine thread")?;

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
    model: &mut MuseGlimmerCudaModel,
    rx: &Receiver<Vec<Job>>,
    stop: &[u32],
    capacity: usize,
    greedy_override: bool,
    control: &Control,
) {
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
            run_job(model, &job, stop, capacity, greedy_override, control);
        }
        let stopper = control
            .stopped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(tx) = stopper {
            let _ = tx.send("Muse Glimmer 1.5 CUDA engine stopped cleanly".to_owned());
            return;
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "complete CUDA Muse Glimmer 1.5 prefill and DFlash-2 decode loop"
)]
fn run_job(
    model: &mut MuseGlimmerCudaModel,
    job: &Job,
    stop: &[u32],
    capacity: usize,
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

    let mut sampling = job.sampling;
    if greedy_override {
        sampling.temperature = 0.0;
    }
    let mut rng = sampling.seed;

    let t_pre = Instant::now();
    let cache_key = job.key.as_deref().unwrap_or(&job.prompt);
    let image_refs: Vec<(usize, &siphon::vision::PreparedImage)> =
        job.images.iter().map(|pi| (pi.offset, &pi.image)).collect();
    let (first_tok, cached_tokens) =
        match model.prefill_cached_with_images(&job.prompt, cache_key, &image_refs) {
            Ok((logits, cached)) => (sample_logits_host(&logits, &sampling, &mut rng), cached),
            Err(e) => {
                let _ = job.events.send(Event::Failed(format!("{e:#}")));
                return;
            }
        };
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    if cached_tokens > 0 {
        let _ = job.events.send(Event::Cached(cached_tokens));
    }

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
    let use_dflash = model.has_dflash();
    while generated < max_gen {
        if control.cancel.load(Ordering::Relaxed) {
            let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
            return;
        }
        if job.events.is_closed() {
            return;
        }
        if use_dflash {
            let round = match model.step_dflash2(last_tok, &sampling, &mut rng) {
                Ok(r) => r,
                Err(e) => {
                    let _ = job.events.send(Event::Failed(format!("{e:#}")));
                    return;
                }
            };
            let mut emit = Vec::with_capacity(round.emitted.len());
            let mut stopped = false;
            for tok in round.emitted {
                if !job.ignore_eos && stop.contains(&tok) {
                    stopped = true;
                    finish = Finish::Stop;
                    break;
                }
                emit.push(tok);
                last_tok = tok;
                generated += 1;
                if generated >= max_gen {
                    stopped = true;
                    finish = Finish::Length;
                    break;
                }
            }
            if !emit.is_empty() && job.events.send(Event::from_tokens(&emit)).is_err() {
                return;
            }
            if stopped {
                break;
            }
        } else {
            let next = if sampling.temperature <= 0.0 {
                match model.step_greedy(last_tok) {
                    Ok(tok) => tok,
                    Err(e) => {
                        let _ = job.events.send(Event::Failed(format!("{e:#}")));
                        return;
                    }
                }
            } else {
                match model.step(last_tok) {
                    Ok(logits) => sample_logits_host(&logits, &sampling, &mut rng),
                    Err(e) => {
                        let _ = job.events.send(Event::Failed(format!("{e:#}")));
                        return;
                    }
                }
            };
            if !job.ignore_eos && stop.contains(&next) {
                finish = Finish::Stop;
                break;
            }
            if job.events.send(Event::from_tokens(&[next])).is_err() {
                return;
            }
            last_tok = next;
            generated += 1;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "display tok/s")]
    let dec_tps = if dec_s > 0.0 {
        generated.saturating_sub(1) as f64 / dec_s
    } else {
        0.0
    };
    log!(
        "[{}] muse_glimmer cuda done: prompt={} cached={} ({prefill_ms:.1} ms), gen={generated} ({dec_tps:.1} tok/s), finish={finish:?}",
        job.label,
        job.prompt.len(),
        cached_tokens,
    );
    let _ = job.events.send(Event::Done(finish));
}
