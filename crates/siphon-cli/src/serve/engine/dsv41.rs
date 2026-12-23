//! Cross-backend DeepSeek-V4.1 (`deepseek_v41`) engine adapter for `siphon serve`.
//!
//! Drives [`siphon_runtime::dsv41::Dsv41MetalSpecSession`] on Apple Silicon macOS (`Metal`)
//! and [`siphon_runtime::dsv41::Dsv41CudaSpecSession`] on Linux/Windows (`CUDA`) over a
//! dedicated single-stream worker thread with streaming token deltas, per-request sampling
//! (`temperature`, `top_p`, `min_p`, `top_k`, `seed`), stop-token scanning, client-disconnect
//! abort, and graceful server drain.

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        mpsc::{Receiver, RecvTimeoutError, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, bail, ensure};
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use siphon::SamplingParams;
use siphon_runtime::dsv41::{Dsv41SpecMode, Dsv41VerifyPolicy};

use super::Options;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use super::{
    CANCELLED, Control, Engine, Event, Finish, Job,
    common::{effective_sampling, scan_stop_tokens, take_stopped},
};
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use crate::serve::{log::log, metrics::StreamPhase};

/// Default context window advertised to HTTP clients when `--context` is omitted.
/// DeepSeek-V4.1 KV caches grow dynamically on demand, so 128K costs zero idle memory.
const DEFAULT_DSV41_SERVE_CONTEXT: usize = 131_072;

/// Resolves whether DeepSeek-V4.1 uses block-16 NVFP4 compressed KV caches (`true`) or
/// uncompressed BF16 KV caches (`false`).
///
/// DeepSeek-V4.1 defaults to NVFP4 when `--kv` is omitted, `auto`, or any `nvfp4*` variant,
/// and switches to uncompressed KV when the user explicitly requests `fp8` or `bf16`.
#[must_use]
pub(super) fn resolve_dsv41_kv_nvfp4(options: &Options, head_dim: usize) -> bool {
    if !options.kv_explicit {
        return head_dim >= 512;
    }
    let kv = options.kv.trim().to_ascii_lowercase();
    if kv == "auto" || kv.starts_with("nvfp4") {
        head_dim >= 512
    } else {
        false
    }
}

/// Resolves the advertised serving context window for DeepSeek-V4.1.
#[must_use]
pub(super) fn resolve_dsv41_context(options: &Options, max_position_embeddings: usize) -> usize {
    let model_cap = max_position_embeddings.max(4_096);
    options.capacity.map_or_else(
        || DEFAULT_DSV41_SERVE_CONTEXT.min(model_cap),
        |c| c.clamp(1_024, model_cap),
    )
}

/// Converts `--hybrid-vram-gb` (validated finite and non-negative) into bytes.
pub(super) fn hybrid_vram_gb_to_bytes(gb: f64) -> Result<u64> {
    ensure!(
        gb.is_finite() && gb >= 0.0,
        "--hybrid-vram-gb must be a non-negative finite number (got {gb})"
    );
    #[expect(
        clippy::cast_sign_loss,
        reason = "gb is validated finite and non-negative above"
    )]
    Ok((gb * (1024.0 * 1024.0 * 1024.0)) as u64)
}

/// Resolves `--spec <MODE>[:relaxed[=ALPHA]][:pipespec|:nopipespec]` for DeepSeek-V4.1 serving.
///
/// Under `--spec auto`, selects `DSpark` when a bundled DSpark drafter is present (unless
/// `--draft off|none` disables drafting), `DFly2` when `--dfly2` is attached without DSpark,
/// and `None` otherwise.
pub(super) fn resolve_dsv41_spec(
    raw: &str,
    draft_profile: &str,
    has_dfly2: bool,
    has_dspark: bool,
) -> Result<(Dsv41SpecMode, Dsv41VerifyPolicy)> {
    let lower = raw.trim().to_ascii_lowercase();
    let mut parts = lower.split(':');
    let mode_str = parts.next().unwrap_or("");
    let mut policy = Dsv41VerifyPolicy::Exact;
    for suffix in parts {
        if suffix == "relaxed" {
            policy = Dsv41VerifyPolicy::RELAXED_DEFAULT;
        } else if let Some(alpha_raw) = suffix.strip_prefix("relaxed=") {
            let alpha: f32 = alpha_raw
                .parse()
                .with_context(|| format!("invalid relaxed alpha `{alpha_raw}` in `{raw}`"))?;
            ensure!(
                (0.0..=1.0).contains(&alpha),
                "relaxed alpha must be in [0.0, 1.0], got {alpha}"
            );
            policy = Dsv41VerifyPolicy::Relaxed {
                alpha,
                min_prob: 0.05,
            };
        } else if matches!(
            suffix,
            "pipespec"
                | "pipespec=1"
                | "pipespec=on"
                | "pipespec=true"
                | "nopipespec"
                | "pipespec=0"
                | "pipespec=off"
                | "pipespec=false"
        ) {
            // Accepted for CLI parity with `siphon bench`.
        } else {
            bail!("unsupported DeepSeek-V4.1 --spec suffix `:{suffix}` in `{raw}`");
        }
    }

    let draft_disabled =
        draft_profile.eq_ignore_ascii_case("off") || draft_profile.eq_ignore_ascii_case("none");

    let mode = match mode_str {
        "none" => Dsv41SpecMode::None,
        "dspark" => Dsv41SpecMode::DSpark,
        "dspark-tree" => Dsv41SpecMode::DSparkTree,
        "dfly2" => Dsv41SpecMode::DFly2,
        "dflash2" => Dsv41SpecMode::DFlash2,
        "lookup" => Dsv41SpecMode::PromptLookup,
        "dspark+lookup" => Dsv41SpecMode::DSparkWithLookup,
        "dspark-tree+lookup" => Dsv41SpecMode::DSparkTreeWithLookup,
        "dfly2+lookup" => Dsv41SpecMode::DFly2WithLookup,
        "auto" => {
            if draft_disabled {
                Dsv41SpecMode::None
            } else if has_dspark {
                Dsv41SpecMode::DSpark
            } else if has_dfly2 {
                Dsv41SpecMode::DFly2
            } else {
                Dsv41SpecMode::None
            }
        }
        other => bail!("unsupported DeepSeek-V4.1 --spec mode `{other}`"),
    };
    Ok((mode, policy))
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
trait Dsv41ServeSession: Sized {
    fn apply_sampling(self, sampling: SamplingParams, seed: u64) -> Self;
    fn prefill_prompt(&mut self, prompt: &[u32]) -> Result<u32>;
    fn step_decode_round(&mut self, max_remaining: usize) -> Result<Vec<u32>>;
    fn session_stats(&self) -> siphon_runtime::dsv41::Dsv41SpecStats;
    fn is_speculative(&self) -> bool;
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn start_dsv41_worker<S, F>(
    thread_name: &'static str,
    options: &Options,
    stop: Vec<u32>,
    load: F,
) -> Result<Engine>
where
    S: Dsv41ServeSession + 'static,
    F: FnOnce() -> Result<(S, usize)> + Send + 'static,
{
    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let (ready, loaded) = sync_channel(1);
    let control = Arc::new(Control::default());
    let engine_control = Arc::clone(&control);

    thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || match load() {
            Ok((session, capacity)) => {
                let chan_cap = queue_len.saturating_add(1).max(1);
                let (jobs, queue) = sync_channel(chan_cap);
                let _ = ready.send(Ok((capacity, jobs)));
                run_dsv41_loop(session, capacity, &queue, &stop, greedy, &engine_control);
            }
            Err(err) => {
                let _ = ready.send(Err(err));
            }
        })?;

    let (capacity, jobs) = loaded
        .recv()
        .with_context(|| format!("the {thread_name} thread died while loading"))??;
    Ok(Engine {
        jobs,
        max_context: capacity.saturating_sub(1),
        load: Arc::default(),
        queue: queue_len,
        streams: 1,
        control,
    })
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn drain_queue(queue: &Receiver<Vec<Job>>, pending: &mut VecDeque<Job>) -> bool {
    loop {
        match queue.try_recv() {
            Ok(batch) => pending.extend(batch),
            Err(std::sync::mpsc::TryRecvError::Empty) => return false,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return true,
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::too_many_lines,
    reason = "single-stream serving worker loop handling queue drain, prefill, speculative/plain decode, stop tokens, cancellation, and metrics"
)]
fn run_dsv41_loop<S: Dsv41ServeSession>(
    mut session: S,
    capacity: usize,
    queue: &Receiver<Vec<Job>>,
    stop: &[u32],
    greedy: bool,
    control: &Control,
) {
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut disconnected = false;

    loop {
        if !disconnected {
            disconnected = drain_queue(queue, &mut pending);
        }

        if pending.is_empty() {
            if let Some(done) = take_stopped(control) {
                let _ = done.send("dsv41 engine stopped".to_owned());
                return;
            }
            if disconnected {
                return;
            }
            match queue.recv_timeout(Duration::from_millis(50)) {
                Ok(batch) => pending.extend(batch),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => disconnected = true,
            }
            continue;
        }

        let Some(mut job) = pending.pop_front() else {
            continue;
        };

        if job.events.is_closed() {
            continue;
        }
        if job.cancelled() {
            let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
            continue;
        }
        if job.prompt.is_empty() {
            let _ = job.events.send(Event::Failed("empty prompt".to_owned()));
            continue;
        }
        if job.prompt.len() >= capacity {
            let _ = job.events.send(Event::Failed(format!(
                "prompt length {} exceeds context limit {}",
                job.prompt.len(),
                capacity
            )));
            continue;
        }

        job.start();
        if job.events.send(Event::Started).is_err() {
            continue;
        }

        let max_gen = job
            .max_tokens
            .min(capacity.saturating_sub(job.prompt.len()));
        if max_gen == 0 {
            let _ = job.events.send(Event::Done(Finish::Length));
            continue;
        }

        let sampling = effective_sampling(&job, greedy);
        let seed = sampling.seed;
        session = session.apply_sampling(sampling, seed);

        let mut active_stream = control.metrics.start();
        let t_prefill = Instant::now();
        let first_tok = match session.prefill_prompt(&job.prompt) {
            Ok(tok) => tok,
            Err(err) => {
                let _ = job.events.send(Event::Failed(format!(
                    "DeepSeek-V4.1 prefill failed: {err:#}"
                )));
                continue;
            }
        };
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        control.metrics.prefill(job.prompt.len());
        active_stream.set(Some(StreamPhase::Decode));

        let mut produced = 0usize;
        let (keep_first, finish_first) =
            scan_stop_tokens(&[first_tok], job.ignore_eos, stop, max_gen);
        if keep_first > 0 {
            produced += keep_first;
            if job.events.send(Event::from_tokens(&[first_tok])).is_err() {
                continue;
            }
        }
        if let Some(fin) = finish_first {
            log_job_summary(&job, prefill_s, 0.0, produced, 0, 0);
            let _ = job.events.send(Event::Done(fin));
            continue;
        }

        let t_decode = Instant::now();
        let is_spec = session.is_speculative();
        let mut prev_stats = session.session_stats();
        let mut spec_rounds = 0usize;
        let mut spec_accepted = 0usize;
        let mut finished = false;

        while produced < max_gen {
            if job.cancelled() {
                let _ = job.events.send(Event::Failed(CANCELLED.to_owned()));
                finished = true;
                break;
            }
            if job.events.is_closed() {
                finished = true;
                break;
            }
            let room = max_gen - produced;
            let t_step = Instant::now();
            let tokens = match session.step_decode_round(room) {
                Ok(toks) => toks,
                Err(err) => {
                    let _ = job.events.send(Event::Failed(format!(
                        "DeepSeek-V4.1 decode failed: {err:#}"
                    )));
                    finished = true;
                    break;
                }
            };
            let step_elapsed = t_step.elapsed();
            if tokens.is_empty() {
                log_job_summary(
                    &job,
                    prefill_s,
                    t_decode.elapsed().as_secs_f64(),
                    produced,
                    spec_rounds,
                    spec_accepted,
                );
                let _ = job.events.send(Event::Done(Finish::Length));
                finished = true;
                break;
            }

            let cur_stats = session.session_stats();
            let step_drafted = cur_stats.drafted.saturating_sub(prev_stats.drafted);
            let step_accepted = cur_stats.accepted.saturating_sub(prev_stats.accepted);
            prev_stats = cur_stats;

            control.metrics.decode(1, tokens.len(), step_elapsed);
            if is_spec {
                control.metrics.speculation(
                    step_drafted,
                    step_accepted,
                    usize::from(step_drafted == 0),
                );
                if step_drafted > 0 {
                    spec_rounds += 1;
                    spec_accepted += step_accepted;
                    if job.events.send(Event::Round).is_err() {
                        finished = true;
                        break;
                    }
                }
            }

            let (keep, finish) = scan_stop_tokens(&tokens, job.ignore_eos, stop, room);
            if keep > 0 {
                produced += keep;
                if job
                    .events
                    .send(Event::from_tokens(&tokens[..keep]))
                    .is_err()
                {
                    finished = true;
                    break;
                }
            }
            if let Some(fin) = finish {
                log_job_summary(
                    &job,
                    prefill_s,
                    t_decode.elapsed().as_secs_f64(),
                    produced,
                    spec_rounds,
                    spec_accepted,
                );
                let _ = job.events.send(Event::Done(fin));
                finished = true;
                break;
            }
        }

        if !finished {
            log_job_summary(
                &job,
                prefill_s,
                t_decode.elapsed().as_secs_f64(),
                produced,
                spec_rounds,
                spec_accepted,
            );
            let _ = job.events.send(Event::Done(Finish::Length));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn log_job_summary(
    job: &Job,
    prefill_s: f64,
    decode_s: f64,
    produced: usize,
    spec_rounds: usize,
    spec_accepted: usize,
) {
    if let Some(req_log) = job.log.upgrade() {
        let summary = if spec_rounds > 0 {
            format!(
                "prefill={} ({prefill_s:.3}s) decode={produced} ({decode_s:.3}s) spec_rounds={spec_rounds} accepted={spec_accepted}",
                job.prompt.len(),
            )
        } else {
            format!(
                "prefill={} ({prefill_s:.3}s) decode={produced} ({decode_s:.3}s)",
                job.prompt.len(),
            )
        };
        req_log.engine(None, summary);
    }
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use siphon_runtime::{
        dsv41::{
            Dsv41Config, Dsv41MetalEngine, Dsv41MetalOptions, Dsv41MetalSpecSession, Dsv41SpecMode,
            Dsv41SpecStats,
        },
        engram::resolve_engram_cache_bytes,
    };

    use super::*;

    impl Dsv41ServeSession for Dsv41MetalSpecSession {
        fn apply_sampling(self, sampling: SamplingParams, seed: u64) -> Self {
            self.with_sampling(sampling, seed)
        }

        fn prefill_prompt(&mut self, prompt: &[u32]) -> Result<u32> {
            self.prefill(prompt)
        }

        fn step_decode_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
            self.step_round(max_remaining)
        }

        fn session_stats(&self) -> Dsv41SpecStats {
            self.stats()
        }

        fn is_speculative(&self) -> bool {
            self.mode() != Dsv41SpecMode::None
        }
    }

    /// Loads a DeepSeek-V4.1 checkpoint on Apple Silicon Metal and spawns the serving thread.
    pub(in crate::serve::engine) fn start_metal(
        options: &Options,
        stop: Vec<u32>,
    ) -> Result<Engine> {
        let opts = options.clone();
        start_dsv41_worker("siphon-dsv41-metal", options, stop, move || {
            let cfg = Dsv41Config::from_dir(&opts.model_dir)
                .context("loading DeepSeek-V4.1 config.json")?;
            let engram_cache_bytes = resolve_engram_cache_bytes()?;
            let capacity = resolve_dsv41_context(&opts, cfg.max_position_embeddings);

            let mut metal_opts = Dsv41MetalOptions::for_config(&cfg);
            metal_opts.kv_nvfp4 = resolve_dsv41_kv_nvfp4(&opts, cfg.head_dim);
            metal_opts.int8_lm_head = opts
                .lm_head
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("int8"));
            if let Some(gb) = opts.hybrid_vram_gb {
                metal_opts.expert_cache_bytes = Some(hybrid_vram_gb_to_bytes(gb)?);
            }
            let spec_base = opts
                .spec_mode
                .trim()
                .to_ascii_lowercase()
                .split(':')
                .next()
                .unwrap_or("")
                .to_owned();
            if matches!(spec_base.as_str(), "none" | "lookup")
                || (spec_base == "auto"
                    && (opts.draft.eq_ignore_ascii_case("off")
                        || opts.draft.eq_ignore_ascii_case("none")))
            {
                metal_opts.load_dspark = false;
            }

            let engine = Arc::new(
                Dsv41MetalEngine::load_dir_streaming_with_options(
                    &opts.model_dir,
                    0,
                    cfg.num_hidden_layers,
                    engram_cache_bytes,
                    metal_opts,
                )
                .context("loading DeepSeek-V4.1 Metal engine")?,
            );
            let (spec_mode, verify_policy) =
                resolve_dsv41_spec(&opts.spec_mode, &opts.draft, false, engine.has_dspark())?;
            let session = Dsv41MetalSpecSession::new(Arc::clone(&engine), spec_mode)?
                .with_verify_policy(verify_policy);

            let kv_label = if metal_opts.kv_nvfp4 { "nvfp4" } else { "bf16" };
            let head_label = if metal_opts.int8_lm_head {
                "int8"
            } else {
                "bf16"
            };
            log!(
                "DeepSeek-V4.1 Metal engine ready: {}L | kv={kv_label} | lm_head={head_label} | spec={spec_mode:?} | policy={verify_policy:?} | context={capacity}",
                cfg.num_hidden_layers,
            );
            log!("{}", session.mem_stats().format_summary());
            Ok((session, capacity))
        })
    }
}

#[cfg(target_os = "macos")]
pub(super) use metal_impl::start_metal;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda_impl {
    use siphon_runtime::{
        dsv41::{
            Dsv41Config, Dsv41CudaEngine, Dsv41CudaOptions, Dsv41CudaSpecSession, Dsv41SpecMode,
            Dsv41SpecStats,
        },
        engram::resolve_engram_cache_bytes,
    };

    use super::*;

    impl Dsv41ServeSession for Dsv41CudaSpecSession {
        fn apply_sampling(self, sampling: SamplingParams, seed: u64) -> Self {
            self.with_sampling(sampling, seed)
        }

        fn prefill_prompt(&mut self, prompt: &[u32]) -> Result<u32> {
            self.prefill(prompt)
        }

        fn step_decode_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
            self.step_round(max_remaining)
        }

        fn session_stats(&self) -> Dsv41SpecStats {
            self.stats()
        }

        fn is_speculative(&self) -> bool {
            self.mode() != Dsv41SpecMode::None
        }
    }

    /// Loads a DeepSeek-V4.1 checkpoint on NVIDIA CUDA (full VRAM or auto/explicit hybrid
    /// GPU+CPU MoE) and spawns the serving thread.
    pub(in crate::serve::engine) fn start_cuda(
        options: &Options,
        stop: Vec<u32>,
    ) -> Result<Engine> {
        let opts = options.clone();
        start_dsv41_worker("siphon-dsv41-cuda", options, stop, move || {
            let cfg = Dsv41Config::from_dir(&opts.model_dir)
                .context("loading DeepSeek-V4.1 config.json")?;
            let engram_cache_bytes = resolve_engram_cache_bytes()?;
            let capacity = resolve_dsv41_context(&opts, cfg.max_position_embeddings);

            let mut cuda_opts = Dsv41CudaOptions::for_config(&cfg);
            cuda_opts.kv_nvfp4 = resolve_dsv41_kv_nvfp4(&opts, cfg.head_dim);
            cuda_opts.int8_lm_head = opts
                .lm_head
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("int8"));
            if let Some(gb) = opts.hybrid_vram_gb {
                cuda_opts.hybrid_moe_vram_bytes = Some(hybrid_vram_gb_to_bytes(gb)?);
            }
            let spec_base = opts
                .spec_mode
                .trim()
                .to_ascii_lowercase()
                .split(':')
                .next()
                .unwrap_or("")
                .to_owned();
            if matches!(
                spec_base.as_str(),
                "none" | "lookup" | "dfly2" | "dfly2+lookup"
            ) || (spec_base == "auto"
                && (opts.draft.eq_ignore_ascii_case("off")
                    || opts.draft.eq_ignore_ascii_case("none")))
            {
                cuda_opts.reserve_dspark_vram = false;
            }
            if let Some(ref dfly_dir) = opts.dfly2
                && let Ok(rd) = std::fs::read_dir(dfly_dir)
            {
                let mut dfly_bytes = 0u64;
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "safetensors")
                        && let Ok(m) = entry.metadata()
                    {
                        dfly_bytes = dfly_bytes.saturating_add(m.len());
                    }
                }
                if dfly_bytes > 0 {
                    cuda_opts.extra_vram_reserve_bytes =
                        dfly_bytes.saturating_add(256 * 1024 * 1024);
                }
            }

            let engine = Arc::new(
                Dsv41CudaEngine::load_dir_streaming_with_options(
                    &opts.model_dir,
                    None,
                    engram_cache_bytes,
                    opts.gpu_index,
                    cuda_opts,
                )
                .context("loading DeepSeek-V4.1 CUDA engine")?,
            );
            let (spec_mode, verify_policy) = resolve_dsv41_spec(
                &opts.spec_mode,
                &opts.draft,
                opts.dfly2.is_some(),
                engine.has_dspark(),
            )?;
            if matches!(
                spec_mode,
                Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
            ) {
                ensure!(
                    opts.dfly2.is_some(),
                    "--spec {} requires `--dfly2 <PATH>`",
                    opts.spec_mode
                );
            }

            let mut session =
                Dsv41CudaSpecSession::new(engine, spec_mode)?.with_verify_policy(verify_policy);
            if let Some(ref dfly_dir) = opts.dfly2 {
                session = session.with_cuda_dfly2_dir(dfly_dir)?;
            }

            let kv_label = if cuda_opts.kv_nvfp4 { "nvfp4" } else { "bf16" };
            let head_label = if cuda_opts.int8_lm_head {
                "int8"
            } else {
                "bf16"
            };
            log!(
                "DeepSeek-V4.1 CUDA engine ready: gpu={} | {}L | kv={kv_label} | lm_head={head_label} | spec={spec_mode:?} | policy={verify_policy:?} | context={capacity}",
                opts.gpu_index,
                cfg.num_hidden_layers,
            );
            log!("{}", session.mem_stats().format_summary());
            if let Some(hs) = session.hybrid_moe_stats() {
                log!("{}", hs.format_summary());
            }
            Ok((session, capacity))
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) use cuda_impl::start_cuda;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_defaults_to_nvfp4_and_honors_explicit_overrides() {
        let mut opts = Options::for_model_dir("/tmp/dsv41");
        // Implicit default (`kv_explicit = false`) enables NVFP4 for 512-dim DeepSeek-V4.1.
        assert!(resolve_dsv41_kv_nvfp4(&opts, 512));
        assert!(!resolve_dsv41_kv_nvfp4(&opts, 128));

        opts.kv_explicit = true;
        opts.kv = "auto".to_owned();
        assert!(resolve_dsv41_kv_nvfp4(&opts, 512));

        opts.kv = "nvfp4".to_owned();
        assert!(resolve_dsv41_kv_nvfp4(&opts, 512));

        opts.kv = "fp8".to_owned();
        assert!(!resolve_dsv41_kv_nvfp4(&opts, 512));

        opts.kv = "bf16".to_owned();
        assert!(!resolve_dsv41_kv_nvfp4(&opts, 512));
    }

    #[test]
    fn spec_resolution_supports_auto_tree_lookup_and_relaxed_suffixes() {
        // `auto` -> DSpark when drafter is bundled, else None.
        assert_eq!(
            resolve_dsv41_spec("auto", "fast", false, true).unwrap(),
            (Dsv41SpecMode::DSpark, Dsv41VerifyPolicy::Exact)
        );
        assert_eq!(
            resolve_dsv41_spec("auto", "fast", false, false).unwrap(),
            (Dsv41SpecMode::None, Dsv41VerifyPolicy::Exact)
        );
        assert_eq!(
            resolve_dsv41_spec("auto", "off", false, true).unwrap(),
            (Dsv41SpecMode::None, Dsv41VerifyPolicy::Exact)
        );
        assert_eq!(
            resolve_dsv41_spec("auto", "fast", true, false).unwrap(),
            (Dsv41SpecMode::DFly2, Dsv41VerifyPolicy::Exact)
        );

        assert_eq!(
            resolve_dsv41_spec("dspark-tree", "fast", false, true).unwrap(),
            (Dsv41SpecMode::DSparkTree, Dsv41VerifyPolicy::Exact)
        );
        assert_eq!(
            resolve_dsv41_spec("dspark+lookup:relaxed", "fast", false, true).unwrap(),
            (
                Dsv41SpecMode::DSparkWithLookup,
                Dsv41VerifyPolicy::RELAXED_DEFAULT
            )
        );
        assert_eq!(
            resolve_dsv41_spec("dspark-tree:relaxed=0.6", "fast", false, true).unwrap(),
            (
                Dsv41SpecMode::DSparkTree,
                Dsv41VerifyPolicy::Relaxed {
                    alpha: 0.6,
                    min_prob: 0.05
                }
            )
        );
        assert_eq!(
            resolve_dsv41_spec("lookup", "fast", false, true).unwrap(),
            (Dsv41SpecMode::PromptLookup, Dsv41VerifyPolicy::Exact)
        );
        assert!(resolve_dsv41_spec("dspark:relaxed=1.5", "fast", false, true).is_err());
        assert!(resolve_dsv41_spec("bogus", "fast", false, true).is_err());
    }

    #[test]
    fn context_and_hybrid_vram_helpers_validate_bounds() {
        let mut opts = Options::for_model_dir("/tmp/dsv41");
        assert_eq!(resolve_dsv41_context(&opts, 1_048_576), 131_072);
        opts.capacity = Some(32_768);
        assert_eq!(resolve_dsv41_context(&opts, 1_048_576), 32_768);
        opts.capacity = Some(2_000_000);
        assert_eq!(resolve_dsv41_context(&opts, 1_048_576), 1_048_576);

        assert_eq!(hybrid_vram_gb_to_bytes(0.0).unwrap(), 0);
        assert_eq!(
            hybrid_vram_gb_to_bytes(16.0).unwrap(),
            16 * 1024 * 1024 * 1024
        );
        assert!(hybrid_vram_gb_to_bytes(-1.0).is_err());
        assert!(hybrid_vram_gb_to_bytes(f64::NAN).is_err());
    }
}
