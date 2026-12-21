//! `siphon serve`: an OpenAI-compatible chat server for supported LLM checkpoints on one GPU.

mod anthropic;
pub mod chat;
mod cli;
pub mod engine;
#[cfg(all(feature = "ffmpeg", target_os = "linux"))]
mod ffmpeg_decode;
pub mod invalid;
mod keepalive;
mod log;
mod metrics;
mod openai;
pub mod parse;
mod piggyback;
pub(crate) mod request;
mod responses;
#[cfg(test)]
mod server_tests;
mod sse;
pub mod stop;
mod timings;
mod tokenize;
pub mod vision;

use std::{env, net::SocketAddr, process::ExitCode, sync::Arc, time::SystemTime};

use anyhow::Context as _;

use crate::serve::{
    cli::{Args, Backend},
    log::log,
};
use axum::serve::ListenerExt as _;
use clap::{ArgMatches, Command, CommandFactory};
use serde_json::json;

/// The commit the server is built from (`build.rs`).
pub const COMMIT: &str = env!("SIPHON_COMMIT");

/// The prompt that prices the verify widths at startup.
const WARMUP: &str = "Explain, step by step, how a hash map handles collisions, and compare \
                      separate chaining with open addressing in terms of memory use, cache \
                      behaviour and worst-case lookup time.";

/// Diverse prose + code prompt (~250 tokens) used once at startup when `--offload-experts`
/// splits layers across GPU and host memory, to place the hottest routed experts in VRAM.
const CALIBRATION: &str = "\
Summarize the trade-offs between lock-free ring buffers, work-stealing queues, and \
batched message passing in a high-throughput inference server. Include a brief discussion \
of memory ordering (acquire/release vs sequential consistency), NUMA locality, and tail \
latency under bursty traffic.

Then review this Rust snippet for correctness and edge cases:
```rust
pub fn binary_search_first<T: Ord>(slice: &[T], target: &T) -> Option<usize> {
    let (mut lo, mut hi) = (0usize, slice.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if &slice[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (lo < slice.len() && &slice[lo] == target).then_some(lo)
}
```
Finally, provide a concise SQL query that computes a 7-day rolling average of daily active \
users grouped by region, handling missing calendar days gracefully.";

/// Waits for SIGTERM or Ctrl-C.
async fn stop_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = ctrl_c => {}
                    _ = term.recv() => {}
                }
            }
            Err(_) => {
                let _ = ctrl_c.await;
            }
        }
    }
    #[cfg(not(unix))]
    let _ = ctrl_c.await;
}

/// Drains the engine before the server stops: refuses new requests, waits up to `timeout`
/// for the running and queued ones, cancels what is left, then stops the engine, which
/// saves the host cache to `--cache-dir`. Logs each step.
async fn drain(engine: engine::Engine, timeout: std::time::Duration) {
    engine.drain();
    let started = std::time::Instant::now();
    let (running, waiting) = engine.counts();
    log!(
        "draining: refusing new requests, finishing {running} running and {waiting} queued \
         within {} s",
        timeout.as_secs()
    );
    let busy = |e: &engine::Engine| {
        let (r, w) = e.counts();
        r + w > 0
    };
    while busy(&engine) && started.elapsed() < timeout {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let (left_running, left_waiting) = engine.counts();
    if left_running + left_waiting > 0 {
        engine.cancel();
        log!(
            "drain: cut {left_running} running and {left_waiting} queued requests after {:.1} s",
            started.elapsed().as_secs_f64()
        );
        while busy(&engine) {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }
    log!(
        "drain: finished {} requests in {:.1} s",
        (running + waiting).saturating_sub(left_running + left_waiting),
        started.elapsed().as_secs_f64()
    );
    match tokio::task::spawn_blocking(move || engine.stop()).await {
        Ok(report) => log!("{report}"),
        Err(e) => log!("stopping the engine failed: {e}"),
    }
}

/// Image and video preprocessing for `--vision`, shrinking images to `--max-image-pixels`.
pub(crate) fn load_vision(
    dir: &std::path::Path,
    arch: siphon::ModelArch,
    max_pixels: usize,
    max_images: usize,
    max_video_frames: usize,
    max_video_pixels: usize,
) -> anyhow::Result<vision::Vision> {
    if arch == siphon::ModelArch::MuseGlimmer {
        return vision::Vision::load_for_dir(
            dir,
            max_pixels,
            max_images,
            max_video_frames,
            max_video_pixels,
        );
    }
    if arch == siphon::ModelArch::Qwen4Moe {
        let proc = siphon::vision::Qwen4VisionProcessor::load(dir, max_pixels)?;
        let (side, placeholder, effective_max) =
            (proc.token_size(), proc.image_token_id, proc.max_pixels);
        return Ok(vision::Vision::new(
            Box::new(proc),
            side,
            placeholder,
            effective_max,
            max_images,
        )
        .with_video_limits(max_video_frames, max_video_pixels));
    }
    let mut config = siphon::vision::VisionConfig::load(dir)?;
    config.max_pixels = max_pixels;
    let (side, placeholder) = (config.token_size(), config.image_token_id);
    Ok(
        vision::Vision::new(Box::new(config), side, placeholder, max_pixels, max_images)
            .with_video_limits(max_video_frames, max_video_pixels),
    )
}

/// Defines the HTTP server subcommand.
#[must_use]
pub fn command() -> Command {
    cli::Cli::command()
}

/// Starts the HTTP server with arguments parsed by [`command`].
///
/// `command` is the server subcommand from the parsed CLI so validation errors
/// can display its usage.
///
/// # Errors
///
/// Returns a Clap error when the parsed options cannot be used together.
pub fn run(
    command: &mut Command,
    matches: &ArgMatches,
    process_started: SystemTime,
) -> Result<ExitCode, clap::Error> {
    let args = Args::from_matches(command, matches)?;
    siphon_runtime::jit::set_kernel_bundle_dir(args.kernels.clone());
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if env::var_os("CUDA_MODULE_LOADING").is_none() {
        // Include the loaded kernels in the CUDA memory check.
        // SAFETY: the CLI has not started any threads.
        unsafe { env::set_var("CUDA_MODULE_LOADING", "EAGER") };
    }
    Ok(match serve(args, process_started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            log!("error: {e:#}");
            ExitCode::FAILURE
        }
    })
}

/// Wraps `listener` so every accepted TCP connection enables `TCP_NODELAY`, avoiding up to
/// 40 ms of Nagle + delayed-ACK jitter on small SSE chunks.
fn nodelay_listener(
    listener: tokio::net::TcpListener,
) -> impl axum::serve::Listener<Io = tokio::net::TcpStream, Addr = SocketAddr> {
    listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    })
}

fn validate_arch_options(args: &Args, model_config: &siphon::ModelConfig) -> anyhow::Result<()> {
    let caps = model_config.capabilities();
    if args.backend == Backend::Cuda && !caps.serve_cuda {
        anyhow::bail!(
            "architecture '{}' does not have a native CUDA backend yet \
             (supported CUDA architectures: inkling2, qwen4_moe, mistral5, muse_glimmer)",
            model_config.arch()
        );
    }
    if args.backend == Backend::Metal && !caps.serve_metal {
        anyhow::bail!(
            "architecture '{}' does not have a native Metal backend yet \
             (supported Metal architectures: mistral5, muse_glimmer)",
            model_config.arch()
        );
    }
    if args.backend == Backend::Vulkan && !caps.serve_vulkan {
        anyhow::bail!(
            "architecture '{}' is not supported by the Vulkan backend \
             (supported Vulkan architectures: llama, qwen2, qwen3, gemma2, gemma3, mistral, muse_glimmer)",
            model_config.arch()
        );
    }
    if args.backend == Backend::Wgpu && !caps.serve_vulkan {
        anyhow::bail!(
            "architecture '{}' is not supported by the WebGPU backend \
             (supported WebGPU architectures: llama, qwen2, qwen3, gemma2, gemma3, mistral)",
            model_config.arch()
        );
    }
    if args.backend == Backend::Cpu && !caps.serve_cpu {
        anyhow::bail!(
            "architecture '{}' is not supported by the portable CPU backend \
             (supported CPU architectures: llama, qwen2, qwen3, gemma2, gemma3, mistral, muse_glimmer)",
            model_config.arch()
        );
    }
    if args.engine.vision.is_some() && !caps.vision {
        anyhow::bail!(
            "--vision is not supported for architecture '{}'",
            model_config.arch()
        );
    }
    if args.engine.abliterate.is_some() && !caps.abliterate {
        anyhow::bail!(
            "--abliterate is not supported for architecture '{}'",
            model_config.arch()
        );
    }
    Ok(())
}

fn serve(args: Args, process_started: SystemTime) -> anyhow::Result<()> {
    log!(
        "siphon serve {} (commit {COMMIT}) starting with {} on {}",
        env!("CARGO_PKG_VERSION"),
        args.model_dir.display(),
        args.backend.name(),
    );
    let api_key = env::var("SIPHON_API_KEY").ok().filter(|k| !k.is_empty());
    let model_config = siphon::ModelConfig::load(&args.model_dir)?;
    validate_arch_options(&args, &model_config)?;
    let mut vocab = chat::Vocab::load(&args.model_dir)?;
    let model_name = args
        .name
        .unwrap_or_else(|| model_config.default_model_name(&args.model_dir));
    if let Some(options) = &args.engine.vision {
        vocab.set_vision(Some(load_vision(
            &args.model_dir,
            model_config.arch(),
            options.max_pixels,
            args.max_images,
            args.max_video_frames,
            args.max_video_pixels,
        )?));
    }
    let warmup = if args.backend == Backend::Cuda {
        vocab
            .render(
                &[json!({"role": "user", "content": WARMUP})],
                &[],
                chat::DEFAULT_EFFORT,
            )
            .map_err(|e| anyhow::anyhow!("rendering the warmup prompt: {e}"))?
    } else {
        Vec::new()
    };
    let calibrate = if args.backend == Backend::Cuda && args.engine.offload_experts > 0 {
        vocab
            .render(
                &[json!({"role": "user", "content": CALIBRATION})],
                &[],
                chat::DEFAULT_EFFORT,
            )
            .map_err(|e| anyhow::anyhow!("rendering the calibration prompt: {e}"))?
    } else {
        Vec::new()
    };
    let sampling = request::SamplingDefaults::load(&args.model_dir)?;
    let mut engine_options = args.engine.clone();
    engine_options.think_ids = vocab.think_ids();
    let engine = engine::start(&engine_options, vocab.stop_ids(), warmup, calibrate)?;
    let app = Arc::new(openai::App {
        vocab,
        engine,
        metrics: Arc::new(metrics::Metrics::new(&model_name)),
        name: model_name,
        api_key,
        started: openai::started(),
        process_started,
        sampling,
        greedy: args.engine.greedy,
        keepalive: (!args.keepalive_after.is_zero()).then_some(keepalive::KeepAlive {
            after: args.keepalive_after,
            every: keepalive::EVERY,
        }),
        cors_origins: args.cors_origins,
        default_max_tokens: args.default_max_tokens,
        default_thinking: args.default_thinking,
    });
    if app.api_key.is_none() && !args.address.ip().is_loopback() {
        log!(
            "warning: listening on {} without SIPHON_API_KEY",
            args.address
        );
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(args.address)
            .await
            .with_context(|| format!("binding {}", args.address))?;
        log!("serving {} on http://{}", app.name, args.address);
        let engine = app.engine.clone();
        axum::serve(nodelay_listener(listener), openai::router(app))
            .with_graceful_shutdown(async move {
                stop_signal().await;
                drain(engine, args.drain_timeout).await;
            })
            .await
            .context("serving")
    })
}

#[cfg(test)]
mod tests {
    use axum::serve::Listener as _;

    use super::*;

    #[tokio::test]
    async fn accepted_connections_set_tcp_nodelay() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut wrapped = nodelay_listener(listener);
        let client = tokio::spawn(async move { tokio::net::TcpStream::connect(addr).await });
        let (server_stream, _) = wrapped.accept().await;
        assert!(server_stream.nodelay().unwrap());
        let _ = client.await.unwrap().unwrap();
    }
}
