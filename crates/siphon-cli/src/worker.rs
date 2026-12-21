//! `siphon worker`: standalone pipeline-parallel stage worker listening over TCP.
//!
//! Loads a contiguous layer slice `[start..end)` of a generic decoder checkpoint onto CPU,
//! Metal, CUDA, or Vulkan and serves Siphon's compact binary stage RPC protocol via
//! [`siphon_runtime::serve_tcp_stage_worker_forever`].

use std::{net::TcpListener, path::PathBuf, sync::Arc};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{ArgMatches, Command, CommandFactory, FromArgMatches, Parser, ValueHint};
use siphon::{DecoderArchSpec, DecoderKvMode};
use siphon_runtime::{
    CpuDecoderBackend, RdmaTransport, StageRange,
    decoder_engine::{DecoderBackend, DecoderLoadOptions},
    dsv41::{Dsv41CpuEngine, Dsv41ModelWeights, Dsv41Stage0Server},
    engram::resolve_engram_cache_bytes,
    probe_rdma_devices, serve_rdma_stage_worker_forever,
};

/// Run a standalone pipeline-parallel stage worker listening for TCP coordinator RPCs.
#[derive(Debug, Parser)]
#[command(name = "worker", args_override_self = true)]
struct Args {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_dir: Option<PathBuf>,
    /// Optional flag form for the model directory (`--model <MODEL_DIR>`).
    #[arg(long = "model", value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_flag: Option<PathBuf>,
    /// TCP bind address for coordinator connections (e.g. `0.0.0.0:9001`).
    #[arg(long, value_name = "ADDR")]
    listen: String,
    /// Contiguous half-open layer range owned by this stage (`START..END`, e.g. `26..52`).
    /// Optional for pre-split DeepSeek-V4.1 stage directories (`dsv41_quant.json`).
    #[arg(long, value_name = "START..END")]
    layers: Option<String>,
    /// Execution backend (`auto`, `cuda`, `metal`, `vulkan`, `wgpu`, or `cpu`).
    #[arg(
        long,
        visible_alias = "device",
        value_name = "BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cuda", "metal", "vulkan", "wgpu", "cpu"]
    )]
    backend: String,
    /// Device ordinal on multi-GPU hosts (e.g. CUDA GPU index).
    #[arg(long, value_name = "ORD", default_value_t = 0, env = "SIPHON_GPU")]
    gpu: usize,
    /// Global KV cache precision (`bf16`, `fp8`, or `nvfp4`).
    #[arg(
        long,
        value_name = "FORMAT",
        default_value = "bf16",
        value_parser = ["bf16", "fp8", "nvfp4"]
    )]
    kv: String,
    /// Aggregate KV cache capacity in token positions.
    #[arg(long, value_name = "N", default_value_t = 8192)]
    context: usize,
    /// Maximum concurrent request streams.
    #[arg(long, value_name = "N", default_value_t = 4)]
    streams: usize,
    /// Keep `embed.weight` host-mmapped (`0 B` GPU VRAM; default for DeepSeek-V4.1).
    #[arg(long, overrides_with = "gpu_embed")]
    host_embed: bool,
    /// Upload `embed.weight` into GPU VRAM instead of host-mmap row lookup (DeepSeek-V4.1).
    #[arg(long, overrides_with = "host_embed")]
    gpu_embed: bool,
    /// RAM LRU cache budget in GiB for disk-offloaded DeepSeek-V4.1 Engram tables
    /// (overrides `SIPHON_ENGRAM_CACHE_MIB`; defaults to `4` GiB when neither is set).
    #[arg(long, value_name = "GIB")]
    engram_cache_gb: Option<f64>,
    /// Inter-stage transport protocol (`auto`, `tcp`, or `rdma`).
    #[arg(
        long,
        value_name = "TRANSPORT",
        default_value = "auto",
        env = "SIPHON_PP_TRANSPORT",
        value_parser = ["auto", "tcp", "rdma"]
    )]
    pp_transport: String,
}

/// Defines the `siphon worker` subcommand.
#[must_use]
pub fn command() -> Command {
    Args::command()
}

/// Parses a half-open layer range string `START..END` (e.g. `"26..52"`).
pub(crate) fn parse_layer_range(raw: &str) -> Result<(usize, usize)> {
    let trimmed = raw.trim();
    let Some((start_s, end_s)) = trimmed.split_once("..") else {
        bail!("invalid --layers {raw:?}: expected START..END (e.g. 26..52)");
    };
    ensure!(
        !end_s.contains("..") && !end_s.starts_with('='),
        "invalid --layers {raw:?}: expected half-open START..END (e.g. 26..52)"
    );
    let start: usize = start_s
        .trim()
        .parse()
        .with_context(|| format!("invalid start layer in --layers {raw:?}"))?;
    let end: usize = end_s
        .trim()
        .parse()
        .with_context(|| format!("invalid end layer in --layers {raw:?}"))?;
    ensure!(
        start < end,
        "invalid --layers {raw:?}: start ({start}) must be less than end ({end})"
    );
    Ok((start, end))
}

/// Builds and validates a [`StageRange`] for `start_layer..end_layer` out of `total_layers`.
pub(crate) fn build_stage_range(
    start_layer: usize,
    end_layer: usize,
    total_layers: usize,
) -> Result<StageRange> {
    let stage = StageRange {
        start_layer,
        end_layer,
        total_layers,
        has_embed: start_layer == 0,
        has_lm_head: end_layer == total_layers,
    };
    stage.validate()?;
    Ok(stage)
}

fn resolve_backend(requested: &str) -> &str {
    if requested != "auto" {
        return requested;
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        "cuda"
    }
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        "cpu"
    }
}

fn parse_kv_mode(raw: &str, arch_name: &str) -> DecoderKvMode {
    if raw.eq_ignore_ascii_case("nvfp4") {
        DecoderKvMode::Nvfp4
    } else if raw.eq_ignore_ascii_case("bf16") {
        DecoderKvMode::Bf16
    } else if arch_name == "muse_glimmer" {
        DecoderKvMode::Nvfp4
    } else {
        DecoderKvMode::Bf16
    }
}

fn serve_backend<B: DecoderBackend>(
    args: &Args,
    transport: RdmaTransport,
    backend: B,
) -> Result<()> {
    let stage = backend.stage_range();
    let gib = backend.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let rdma_summary = if transport == RdmaTransport::Tcp {
        "disabled".to_owned()
    } else {
        let devs = probe_rdma_devices();
        let active: Vec<&str> = devs
            .iter()
            .filter(|d| d.active)
            .map(|d| d.name.as_str())
            .collect();
        if active.is_empty() {
            "none".to_owned()
        } else {
            active.join(",")
        }
    };
    let listener = TcpListener::bind(&args.listen)
        .with_context(|| format!("binding worker TCP listener on {}", args.listen))?;
    let local_addr = listener
        .local_addr()
        .map_or_else(|_| args.listen.clone(), |a| a.to_string());
    eprintln!(
        "siphon worker ready: model={} | layers={}..{}/{} (embed={}, lm_head={}) | device={} | kv={:?} | weights={gib:.2} GiB | context={} | streams={} | transport={} (rdma={rdma_summary}) | listen={local_addr}",
        backend.arch_spec().arch_name,
        stage.start_layer,
        stage.end_layer,
        stage.total_layers,
        stage.has_embed,
        stage.has_lm_head,
        backend.device_name(),
        backend.kv_mode(),
        args.context,
        args.streams,
        transport.as_str(),
    );
    serve_rdma_stage_worker_forever(listener, backend, transport)
}

fn resolve_worker_engram_cache_bytes(engram_cache_gb: Option<f64>) -> Result<usize> {
    if let Some(gb) = engram_cache_gb {
        ensure!(
            gb.is_finite() && gb >= 0.0,
            "--engram-cache-gb ({gb}) must be a finite non-negative number"
        );
        let bytes_f = (gb * (1024.0 * 1024.0 * 1024.0)).round();
        ensure!(
            bytes_f <= usize::MAX as f64,
            "--engram-cache-gb ({gb}) overflows usize bytes"
        );
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "validated finite, non-negative, and <= usize::MAX"
        )]
        return Ok(bytes_f as usize);
    }
    resolve_engram_cache_bytes()
}

fn run_dsv41_stage0_worker(
    args: &Args,
    model_dir: &std::path::Path,
    kv_explicit: bool,
) -> Result<()> {
    let engram_cache_bytes = resolve_worker_engram_cache_bytes(args.engram_cache_gb)?;
    let engram_cache_gib = engram_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let stage_range = args.layers.as_deref().map(parse_layer_range).transpose()?;
    let resolved = resolve_backend(&args.backend);
    let listener = TcpListener::bind(&args.listen)
        .with_context(|| format!("binding DeepSeek-V4.1 stage0 listener on {}", args.listen))?;
    let local_addr = listener
        .local_addr()
        .map_or_else(|_| args.listen.clone(), |a| a.to_string());

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if resolved == "cuda" {
        use siphon_runtime::dsv41::{Dsv41Config, Dsv41CudaEngine, Dsv41CudaOptions};
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let mut opts = Dsv41CudaOptions::for_config(&cfg);
        if kv_explicit {
            opts.kv_nvfp4 = args.kv.eq_ignore_ascii_case("nvfp4");
        }
        opts.host_embed = !args.gpu_embed;
        let engine = Arc::new(Dsv41CudaEngine::load_dir_streaming_with_options(
            model_dir,
            stage_range,
            engram_cache_bytes,
            args.gpu,
            opts,
        )?);
        ensure!(
            engine.stage_start() == 0,
            "DeepSeek-V4.1 worker must host Stage 0 (start_layer == 0, got {}..{})",
            engine.stage_start(),
            engine.stage_end()
        );
        let mem_line = engine.mem_stats(None, None, None).format_summary();
        let mut server = Dsv41Stage0Server::from_cuda(engine)?;
        let info = server.info();
        eprintln!("{mem_line}");
        eprintln!(
            "siphon worker (deepseek_v41 stage0) ready: layers={}..{}/{} | backend=cuda(gpu={}, kv_nvfp4={}, host_embed={}) | engram_cache={engram_cache_gib:.2} GiB | listen={local_addr}",
            info.stage_start,
            info.stage_end,
            info.num_hidden_layers,
            args.gpu,
            opts.kv_nvfp4,
            opts.host_embed,
        );
        return server.serve_forever(&listener);
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = kv_explicit;

    if resolved == "cuda" {
        bail!("--backend cuda requires Linux or Windows with an NVIDIA GPU");
    }
    let weights = Arc::new(Dsv41ModelWeights::load_dir(
        model_dir,
        stage_range,
        engram_cache_bytes,
    )?);
    ensure!(
        weights.stage_start == 0,
        "DeepSeek-V4.1 worker must host Stage 0 (start_layer == 0, got {}..{})",
        weights.stage_start,
        weights.stage_end
    );
    let engine = Arc::new(Dsv41CpuEngine::new(weights)?);
    let mut server = Dsv41Stage0Server::from_cpu(engine)?;
    let info = server.info();
    eprintln!(
        "siphon worker (deepseek_v41 stage0) ready: layers={}..{}/{} | backend=cpu | engram_cache={engram_cache_gib:.2} GiB | listen={local_addr}",
        info.stage_start, info.stage_end, info.num_hidden_layers
    );
    server.serve_forever(&listener)
}

/// Runs `siphon worker` for arguments parsed by [`command`].
#[expect(
    clippy::too_many_lines,
    reason = "CLI worker setup and backend dispatch across CPU, Metal, CUDA, Vulkan, and Wgpu"
)]
pub fn run(mut matches: ArgMatches) -> Result<()> {
    let kv_explicit = matches.value_source("kv") == Some(clap::parser::ValueSource::CommandLine);
    let args = Args::from_arg_matches_mut(&mut matches)?;
    let model_dir = args
        .model_dir
        .clone()
        .or_else(|| args.model_flag.clone())
        .ok_or_else(|| {
            anyhow::anyhow!("missing model directory (pass <MODEL_DIR> or --model <MODEL_DIR>)")
        })?;

    if crate::is_dsv41_checkpoint_dir(&model_dir) {
        return run_dsv41_stage0_worker(&args, &model_dir, kv_explicit);
    }

    ensure!(args.context > 0, "--context must be > 0");
    ensure!(args.streams > 0, "--streams must be > 0");
    let transport: RdmaTransport = args.pp_transport.parse()?;

    let layers_raw = args.layers.as_deref().ok_or_else(|| {
        anyhow::anyhow!("--layers START..END is required for generic decoder workers")
    })?;
    let (start_layer, end_layer) = parse_layer_range(layers_raw)?;
    let spec = DecoderArchSpec::from_hf_config_json(&model_dir)
        .with_context(|| format!("loading model config from {}", model_dir.display()))?;
    ensure!(
        spec.is_generic_decoder_supported(),
        "siphon worker supports generic decoder or DeepSeek-V4.1 checkpoints; got `{}`",
        spec.arch_name
    );
    let stage = build_stage_range(start_layer, end_layer, spec.layers.len())?;
    let kv_mode = parse_kv_mode(&args.kv, &spec.arch_name);
    let load_opts = DecoderLoadOptions::bf16(args.context, args.streams)
        .with_kv_mode(kv_mode)
        .with_device(args.gpu)
        .with_stage(stage);

    match resolve_backend(&args.backend) {
        "cpu" => {
            let backend = CpuDecoderBackend::load_with_options(&model_dir, load_opts)?;
            serve_backend(&args, transport, backend)
        }
        "metal" => {
            #[cfg(target_os = "macos")]
            {
                let backend =
                    siphon_runtime::decoder_engine::MetalDecoderBackend::load_with_options(
                        &model_dir, load_opts,
                    )?;
                serve_backend(&args, transport, backend)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (load_opts, transport);
                bail!("--backend metal requires macOS with Apple Silicon");
            }
        }
        "cuda" => {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let backend =
                    siphon_runtime::decoder_engine::CudaDecoderBackend::load_with_options(
                        &model_dir, load_opts,
                    )?;
                serve_backend(&args, transport, backend)
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            {
                let _ = (load_opts, transport);
                bail!("--backend cuda requires Linux or Windows with an NVIDIA GPU");
            }
        }
        "vulkan" => {
            #[cfg(feature = "vulkan")]
            {
                let backend =
                    siphon_runtime::decoder_engine::VulkanDecoderBackend::load_with_options(
                        &model_dir, load_opts,
                    )?;
                serve_backend(&args, transport, backend)
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = (load_opts, transport);
                bail!(
                    "--backend vulkan requires building siphon with `--features vulkan` \
                     (e.g. `cargo build --release --features vulkan`)"
                );
            }
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            {
                let backend =
                    siphon_runtime::decoder_engine::WgpuDecoderBackend::load_with_options(
                        &model_dir, load_opts,
                    )?;
                serve_backend(&args, transport, backend)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                let _ = (load_opts, transport);
                bail!(
                    "--backend wgpu requires building siphon with `--features wgpu` \
                     (e.g. `cargo build --release --features wgpu`)"
                );
            }
        }
        other => bail!("unsupported worker backend {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_invalid_layer_ranges() {
        assert_eq!(parse_layer_range("0..26").unwrap(), (0, 26));
        assert_eq!(parse_layer_range("26..52").unwrap(), (26, 52));
        assert_eq!(parse_layer_range(" 4..8 ").unwrap(), (4, 8));

        for bad in [
            "", "26", "26..26", "30..20", "0..=10", "1..2..3", "a..10", "0..b",
        ] {
            assert!(
                parse_layer_range(bad).is_err(),
                "expected error for invalid layer range {bad:?}"
            );
        }

        let head = build_stage_range(0, 26, 52).unwrap();
        assert!(head.has_embed);
        assert!(!head.has_lm_head);
        assert_eq!(head.len(), 26);

        let mid = build_stage_range(16, 32, 52).unwrap();
        assert!(!mid.has_embed);
        assert!(!mid.has_lm_head);

        let tail = build_stage_range(26, 52, 52).unwrap();
        assert!(!tail.has_embed);
        assert!(tail.has_lm_head);

        assert!(build_stage_range(26, 53, 52).is_err());
    }

    #[test]
    fn parses_worker_cli_flags() {
        let m = command()
            .try_get_matches_from([
                "worker",
                "/tmp/model",
                "--listen",
                "0.0.0.0:9001",
                "--layers",
                "26..52",
                "--backend",
                "cpu",
                "--gpu",
                "1",
                "--kv",
                "nvfp4",
                "--context",
                "16384",
                "--streams",
                "8",
                "--pp-transport",
                "rdma",
            ])
            .expect("worker CLI flags should parse");
        let args = Args::from_arg_matches(&m).expect("from_arg_matches");
        assert_eq!(args.model_dir, Some(PathBuf::from("/tmp/model")));
        assert_eq!(args.listen, "0.0.0.0:9001");
        assert_eq!(args.layers.as_deref(), Some("26..52"));
        assert_eq!(args.backend, "cpu");
        assert_eq!(args.gpu, 1);
        assert_eq!(args.kv, "nvfp4");
        assert_eq!(args.context, 16384);
        assert_eq!(args.streams, 8);
        assert_eq!(args.pp_transport, "rdma");
        assert_eq!(
            args.pp_transport.parse::<RdmaTransport>().unwrap(),
            RdmaTransport::Rdma
        );

        let m_def = command()
            .try_get_matches_from([
                "worker",
                "/tmp/model",
                "--listen",
                "127.0.0.1:9002",
                "--layers",
                "0..16",
            ])
            .expect("worker defaults should parse");
        let def = Args::from_arg_matches(&m_def).expect("from_arg_matches");
        assert_eq!(def.backend, "auto");
        assert_eq!(def.gpu, 0);
        assert_eq!(def.kv, "bf16");
        assert_eq!(def.context, 8192);
        assert_eq!(def.streams, 4);
        assert_eq!(def.pp_transport, "auto");

        let m_tcp = command()
            .try_get_matches_from([
                "worker",
                "/tmp/model",
                "--listen",
                "127.0.0.1:9002",
                "--layers",
                "0..16",
                "--pp-transport",
                "tcp",
            ])
            .expect("worker --pp-transport tcp should parse");
        let tcp = Args::from_arg_matches(&m_tcp).expect("from_arg_matches");
        assert_eq!(
            tcp.pp_transport.parse::<RdmaTransport>().unwrap(),
            RdmaTransport::Tcp
        );

        let m_dsv41 = command()
            .try_get_matches_from([
                "worker",
                "--model",
                "/tmp/dsv41_stage0",
                "--listen",
                "0.0.0.0:50051",
                "--engram-cache-gb",
                "10",
            ])
            .expect("worker --model without --layers should parse for DeepSeek-V4.1");
        let dsv41 = Args::from_arg_matches(&m_dsv41).expect("from_arg_matches");
        assert_eq!(dsv41.model_flag, Some(PathBuf::from("/tmp/dsv41_stage0")));
        assert_eq!(dsv41.layers, None);
        assert_eq!(dsv41.engram_cache_gb, Some(10.0));
        assert_eq!(
            resolve_worker_engram_cache_bytes(dsv41.engram_cache_gb).unwrap(),
            10 * 1024 * 1024 * 1024
        );
        assert_eq!(resolve_worker_engram_cache_bytes(Some(0.0)).unwrap(), 0);
        assert!(resolve_worker_engram_cache_bytes(Some(-1.0)).is_err());
        assert!(resolve_worker_engram_cache_bytes(Some(f64::NAN)).is_err());
    }
}
