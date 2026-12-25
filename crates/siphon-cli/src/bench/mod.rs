//! `siphon bench`: benchmark, parity-check, and perplexity/KL evaluation for Qwen 4 MoE checkpoints
//! (official BF16, official FP8-b128, and RadixArk NVFP4), Mistral 5, and Muse Glimmer 1.5.

mod common;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda;
mod dsv41_control;
#[cfg(target_os = "macos")]
mod dsv41_metal;
mod dsv41_runner;
mod generic_runner;
#[cfg(target_os = "macos")]
mod metal;
mod parity;
mod ppl_eval;

use std::path::PathBuf;

use clap::{ArgMatches, Command, CommandFactory, FromArgMatches, Parser, ValueHint};
use siphon_runtime::lora::LoraSpec;

fn parse_lora_spec(raw: &str) -> Result<LoraSpec, String> {
    LoraSpec::parse(raw).map_err(|e| e.to_string())
}

/// Benchmark decode/prefill throughput, speculative parity, or teacher-forcing perplexity.
#[derive(Parser)]
#[command(name = "bench", args_override_self = true)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent benchmark, precision, and parity CLI switches"
)]
struct Args {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_dir: PathBuf,
    /// Execution backend (`auto`, `cuda`, `rocm`, `metal`, `vulkan`, or `cpu`).
    #[arg(
        long,
        visible_alias = "device",
        value_name = "BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cuda", "rocm", "hip", "metal", "vulkan", "cpu"],
        help_heading = "Execution and backend"
    )]
    backend: String,
    /// Comma-separated device ordinals for multi-GPU pipeline or tensor parallelism (e.g. `0,1`).
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Multi-GPU and offloading"
    )]
    devices: Vec<usize>,
    /// Multi-device parallelism strategy (`auto`, `pp`, or `tp`).
    #[arg(
        long,
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "pp", "tp"],
        help_heading = "Multi-GPU and offloading"
    )]
    parallel: String,
    /// Comma-separated remote `siphon worker` TCP addresses (`host:port`) for pipeline parallelism.
    #[arg(
        long,
        visible_alias = "stage0-peer",
        value_name = "ADDRS",
        value_delimiter = ',',
        help_heading = "Multi-GPU and offloading"
    )]
    pp_peers: Vec<String>,
    /// Inter-stage activation compression for pipeline parallelism (`none` or `fp8`).
    #[arg(
        long,
        value_name = "FORMAT",
        default_value = "none",
        value_parser = ["none", "fp8"],
        help_heading = "Multi-GPU and offloading"
    )]
    pp_compress: String,
    /// Inter-stage transport protocol for remote `--pp-peers` (`auto`, `tcp`, or `rdma`).
    #[arg(
        long,
        value_name = "TRANSPORT",
        default_value = "auto",
        env = "SIPHON_PP_TRANSPORT",
        value_parser = ["auto", "tcp", "rdma"],
        help_heading = "Multi-GPU and offloading"
    )]
    pp_transport: String,
    /// Optional comma-separated per-stage layer counts for pipeline parallelism, or `auto`
    /// to derive the optimal split via Laminar's cluster planner (e.g. `auto` or `20,32`).
    #[arg(
        long,
        value_name = "AUTO|COUNTS",
        help_heading = "Multi-GPU and offloading"
    )]
    layer_split: Option<String>,
    /// Opt-in Tier-2 host CPU RAM budget for hybrid GPU+CPU placement (`0` = off [default], `64G`, `64GiB`, or `auto`).
    #[arg(
        long,
        value_name = "SIZE",
        default_value = "0",
        help_heading = "Multi-GPU and offloading"
    )]
    cpu_ram: String,
    /// Optional heterogeneous remote peer hardware specs for auto-split cluster planning.
    #[arg(
        long = "peer-specs",
        value_name = "SPEC",
        help_heading = "Multi-GPU and offloading"
    )]
    peer_specs: Vec<String>,
    /// Speculative decoding mode (`auto`, `none`, `dspark`, `dfly2`, `dflash2`, `lookup`, `dspark+lookup`, `dfly2+lookup`).
    #[arg(
        long,
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "none", "dspark", "dfly2", "dflash2", "lookup", "dspark+lookup", "dfly2+lookup"],
        help_heading = "Speculative decoding"
    )]
    spec: String,
    /// External DFly-2 drafter directory (DeepSeek-V4.1 zero-KV-cache drafter).
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, help_heading = "Speculative decoding")]
    dfly2: Option<PathBuf>,
    /// Optional local stage 0 half-open layer range (`0..K`) when pairing with `--pp-peers`.
    #[arg(
        long,
        value_name = "START..END",
        help_heading = "Multi-GPU and offloading"
    )]
    layers: Option<String>,
    /// Optional prebuilt Laminar kernel bundle directory (manifest.json + cubins) to load instead of auto-JIT.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, help_heading = "Execution and backend")]
    kernels: Option<PathBuf>,
    /// Keep `embed.weight` host-mmapped (`0 B` GPU VRAM; default for DeepSeek-V4.1).
    #[arg(
        long,
        overrides_with = "gpu_embed",
        help_heading = "Multi-GPU and offloading"
    )]
    host_embed: bool,
    /// Upload `embed.weight` into GPU VRAM instead of host-mmap row lookup (DeepSeek-V4.1).
    #[arg(
        long,
        overrides_with = "host_embed",
        help_heading = "Multi-GPU and offloading"
    )]
    gpu_embed: bool,
    /// Total GPU VRAM budget in GiB for per-layer hybrid `T16` MoE expert LRU caches
    /// (DeepSeek-V4.1 CUDA; omitted = auto-detect, `0` = force full-VRAM).
    #[arg(long, value_name = "GIB", help_heading = "Multi-GPU and offloading")]
    hybrid_vram_gb: Option<f64>,
    /// Explicit per-layer GPU expert cache slot cap for hybrid `T16` MoE mode
    /// (DeepSeek-V4.1 CUDA; overrides `--hybrid-vram-gb`).
    #[arg(long, value_name = "SLOTS", help_heading = "Multi-GPU and offloading")]
    hybrid_slots: Option<usize>,
    /// Disable Rung-0 `+1`-lead asynchronous lookahead expert prefetch in hybrid `T16` MoE mode.
    #[arg(long, help_heading = "Multi-GPU and offloading")]
    no_hybrid_prefetch: bool,
    /// Persistent Unix domain control socket for DeepSeek-V4.1 (accepts `ping`, `mem`, `reload`, `bench`, `quit` while keeping weights resident).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Execution and backend")]
    control_sock: Option<PathBuf>,
    /// Comma-separated prompt token IDs.
    #[arg(long, value_name = "IDS", help_heading = "Prompt and generation")]
    tokens: Option<String>,
    /// File containing prompt token IDs (JSON array or whitespace/comma-separated integers).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Prompt and generation")]
    tokens_file: Option<PathBuf>,
    /// Text prompt to encode using the checkpoint's tokenizer.
    #[arg(long, value_name = "TEXT", help_heading = "Prompt and generation")]
    prompt: Option<String>,
    /// Optional system prompt used with `--prompt`.
    #[arg(long, value_name = "TEXT", help_heading = "Prompt and generation")]
    system: Option<String>,
    /// Reasoning effort level (`low`, `medium`, `high`, `xhigh`, `max`, or `none`).
    #[arg(long, value_name = "LEVEL", default_value = "high",
          value_parser = ["low", "medium", "high", "xhigh", "max", "none"],
          help_heading = "Prompt and generation")]
    reasoning_effort: String,
    /// Batch evaluation JSONL file (`{"id": ..., "prompt": ..., "system": ..., "reasoning_effort": ...}`)
    /// evaluated in a single model load with state reset between prompts (macOS Metal).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Prompt and generation")]
    prompts_jsonl: Option<PathBuf>,
    /// Number of tokens to generate (or decode steps per stream in `--batch` mode).
    #[arg(
        long,
        value_name = "COUNT",
        default_value_t = 32,
        help_heading = "Prompt and generation"
    )]
    steps: usize,
    /// KV cache capacity in token positions per stream (defaults to max(4096, prompt_len)).
    #[arg(long, value_name = "POSITIONS", help_heading = "Execution and backend")]
    capacity: Option<usize>,
    /// KV cache format (bf16, fp8, nvfp4, fp8-host, or nvfp4-host).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8", "nvfp4", "fp8-host", "nvfp4-host"],
          help_heading = "Weights and precision")]
    kv: String,
    /// Mistral 5 routed MoE expert format (`mxfp4`, `nvfp4`, `absvq4d256`, `absvq256`, `absvq8d16`, `absvq4096`, `5090-maxq`, `5090-1m`, or `24g`).
    #[arg(long, value_name = "FORMAT", default_value = "mxfp4",
          value_parser = ["mxfp4", "nvfp4", "absvq4d256", "absvq256", "absvq8d16", "absvq4096", "5090-maxq", "5090-1m", "24g"],
          help_heading = "Weights and precision")]
    experts: String,
    /// PLE n-gram table residency (auto, pinned, or mmap; auto uses zero-pinning SSD mmap below 48 GiB free RAM).
    #[arg(long, value_name = "MODE", default_value = "auto",
          value_parser = ["auto", "pinned", "mmap"],
          help_heading = "Weights and precision")]
    ple: String,
    /// Offload this many tail decoder layers' routed MoE experts to pinned host RAM (0 = all GPU).
    #[arg(
        long,
        value_name = "LAYERS",
        default_value_t = 0,
        help_heading = "Multi-GPU and offloading"
    )]
    offload_experts: usize,
    /// Execution strategy for offloaded routed MoE experts (`gpu-uva`, `cpu-simd`, `cpu-avx512` alias, or `hybrid` simultaneous dual-bus CPU-SIMD + GPU-UVA).
    #[arg(long, value_name = "MODE", default_value = "gpu-uva",
          value_parser = ["gpu-uva", "cpu-simd", "cpu-avx512", "hybrid"],
          help_heading = "Multi-GPU and offloading")]
    offload_experts_mode: String,
    /// Optional cap on how many offloaded layers use CPU-SIMD / dual-bus execution in `hybrid` mode
    /// (remaining offloaded tail layers use GPU UVA; omitted = all offloaded layers use dual-bus).
    #[arg(long, value_name = "LAYERS", help_heading = "Multi-GPU and offloading")]
    offload_cpu_layers: Option<usize>,
    /// Number of top-K routed experts per hybrid layer dispatched to host CPU SIMD concurrently
    /// with `top_k - slots` experts on GPU UVA (omitted = auto-tuned split, e.g. 6 CPU + 2 GPU).
    #[arg(long, value_name = "SLOTS", help_heading = "Multi-GPU and offloading")]
    offload_cpu_slots: Option<usize>,
    /// Shorthand for `--offload-experts-mode cpu-simd` (AVX-512 BF16 or AVX2+FMA).
    #[arg(long, help_heading = "Multi-GPU and offloading")]
    cpu_offload_experts: bool,
    /// Back QSA KV and compressed indexer caches with shared CUDA VMM GPU/host page pools.
    #[arg(long, help_heading = "Multi-GPU and offloading")]
    pooled: bool,
    /// GDN recurrent state format (fp16, bf16, fp8, or f32).
    #[arg(long, value_name = "FORMAT", default_value = "fp16",
          value_parser = ["f32", "fp16", "bf16", "fp8"],
          help_heading = "Weights and precision")]
    gdn_state: String,
    /// QSA compressed indexer key cache format (bf16 or fp8; fp8 cuts GPU indexer VRAM ~1.94x).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8"],
          help_heading = "Weights and precision")]
    indexer: String,
    /// Dense weight format (bf16, fp8, int8, nvfp4, or nvfp4-all).
    #[arg(long, value_name = "FORMAT", value_parser = ["bf16", "fp8", "int8", "nvfp4", "nvfp4-all"], help_heading = "Weights and precision")]
    weights: Option<String>,
    /// Shorthand for `--weights fp8`.
    #[arg(long, help_heading = "Weights and precision")]
    fp8_dense: bool,
    /// Shorthand for `--weights nvfp4`.
    #[arg(long, help_heading = "Weights and precision")]
    nvfp4_dense: bool,
    /// Shorthand for `--weights nvfp4-all`.
    #[arg(long, help_heading = "Weights and precision")]
    nvfp4_dense_all: bool,
    /// Quantize dense projections to FP8 while keeping sensitive HC/QSA weights in BF16.
    #[arg(long, help_heading = "Weights and precision")]
    keep_sensitive_bf16: bool,
    /// LM head precision override (bf16, fp8, int8, or nvfp4).
    #[arg(long, value_name = "FORMAT", value_parser = ["bf16", "fp8", "int8", "nvfp4"], help_heading = "Weights and precision")]
    lm_head: Option<String>,
    /// Truncate decoder to the first `N` layers on load (diagnostic/bisect mode).
    #[arg(long, value_name = "N", help_heading = "Weights and precision")]
    max_layers: Option<usize>,
    /// Enable bundled MTP speculative decoding.
    #[arg(long, overrides_with = "no_mtp", help_heading = "Speculative decoding")]
    mtp: bool,
    /// Disable bundled MTP speculative decoding.
    #[arg(long, overrides_with = "mtp", help_heading = "Speculative decoding")]
    no_mtp: bool,
    /// Maximum MTP draft steps per speculative round (implies `--mtp`).
    #[arg(long, value_name = "STEPS", help_heading = "Speculative decoding")]
    mtp_steps: Option<usize>,
    /// Use adaptive MTP speculative draft width + prompt lookup (default when `--mtp` is set).
    #[arg(
        long,
        overrides_with = "mtp_fixed",
        help_heading = "Speculative decoding"
    )]
    mtp_adaptive: bool,
    /// Use fixed MTP speculative draft width without adaptive width control.
    #[arg(
        long,
        visible_alias = "no-mtp-adaptive",
        overrides_with = "mtp_adaptive",
        help_heading = "Speculative decoding"
    )]
    mtp_fixed: bool,
    /// External DFlash 2 drafter directory (auto-discovered from sibling `*-assistant` when `--spec auto`).
    #[arg(
        long,
        visible_alias = "drafter",
        value_name = "DIR",
        value_hint = ValueHint::DirPath,
        help_heading = "Speculative decoding"
    )]
    dflash: Option<PathBuf>,
    /// Number of DFlash 2 draft tokens per round.
    #[arg(long, value_name = "STEPS", help_heading = "Speculative decoding")]
    dflash_steps: Option<usize>,
    /// Force causal attention for DFlash 2.
    #[arg(
        long,
        overrides_with = "dflash_bidir",
        help_heading = "Speculative decoding"
    )]
    dflash_causal: bool,
    /// Force bidirectional attention for DFlash 2.
    #[arg(
        long,
        overrides_with = "dflash_causal",
        help_heading = "Speculative decoding"
    )]
    dflash_bidir: bool,
    /// Sampling temperature (0.0 = greedy).
    #[arg(
        long,
        visible_alias = "temperature",
        value_name = "FLOAT",
        default_value_t = 0.0,
        help_heading = "Sampling and ablation"
    )]
    temp: f32,
    /// Nucleus sampling top-p.
    #[arg(
        long,
        value_name = "FLOAT",
        default_value_t = 0.95,
        help_heading = "Sampling and ablation"
    )]
    top_p: f32,
    /// Minimum probability threshold relative to the top token (`min_p`, 0.0 disables).
    #[arg(
        long,
        value_name = "FLOAT",
        default_value_t = 0.0,
        help_heading = "Sampling and ablation"
    )]
    min_p: f32,
    /// Top-k sampling cutoff.
    #[arg(
        long,
        value_name = "COUNT",
        default_value_t = 20,
        help_heading = "Sampling and ablation"
    )]
    top_k: u32,
    /// RNG seed for stochastic sampling.
    #[arg(
        long,
        value_name = "SEED",
        default_value_t = 42,
        help_heading = "Sampling and ablation"
    )]
    seed: u64,
    /// Runtime output-space directional ablation file (`edit.safetensors`).
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, help_heading = "Sampling and ablation")]
    abliterate: Option<PathBuf>,
    /// Multiplier applied to `--abliterate` per-tensor strengths.
    #[arg(
        long,
        value_name = "SCALE",
        default_value_t = 1.0,
        help_heading = "Sampling and ablation"
    )]
    abliterate_scale: f32,
    /// Optional HuggingFace PEFT LoRA adapter (`<path>` or `<path>:<scale>`).
    #[arg(
        long,
        value_name = "PATH[:SCALE]",
        value_parser = parse_lora_spec,
        help_heading = "Sampling and ablation"
    )]
    lora: Option<LoraSpec>,
    /// Additional scale multiplier applied to `--lora` (default `1.0`).
    #[arg(
        long,
        value_name = "SCALE",
        default_value_t = 1.0,
        allow_negative_numbers = true,
        help_heading = "Sampling and ablation"
    )]
    lora_scale: f32,
    /// Concurrent decode streams (`1` = single stream, `2..=256` = batched decode).
    #[arg(
        long,
        value_name = "COUNT",
        default_value_t = 1,
        help_heading = "Execution and backend"
    )]
    batch: usize,
    /// Verify 100% bit-exact parity between batched decode and single-stream decode.
    #[arg(long, help_heading = "Parity, perplexity and profiling")]
    check_batch_parity: bool,
    /// Verify 100% bit-exact greedy and coupled-sampling parity between speculative and plain decode.
    #[arg(long, help_heading = "Parity, perplexity and profiling")]
    check_parity: bool,
    /// Print detailed latency, effective bandwidth (GB/s), and speculative efficiency breakdown.
    #[arg(long, help_heading = "Parity, perplexity and profiling")]
    profile: bool,
    /// Dump prefill F32 logits to this binary file.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Parity, perplexity and profiling")]
    dump_logits: Option<PathBuf>,
    /// Run teacher-forcing perplexity, entropy, and optional KL evaluation.
    #[arg(long, help_heading = "Parity, perplexity and profiling")]
    eval_ppl: bool,
    /// Stream exact F32 full-vocabulary log-probs to this file (implies `--eval-ppl`).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Parity, perplexity and profiling")]
    save_ref_logprobs: Option<PathBuf>,
    /// Compare against a saved F32 full-vocabulary log-probs reference file (implies `--eval-ppl`).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Parity, perplexity and profiling")]
    compare_ref_logprobs: Option<PathBuf>,
    /// Write JSON evaluation summary to this file.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Parity, perplexity and profiling")]
    json_out: Option<PathBuf>,
}

impl Args {
    fn is_tensor_parallel(&self) -> bool {
        self.parallel.eq_ignore_ascii_case("tp")
    }

    fn is_pipeline(&self) -> bool {
        !self.is_tensor_parallel() && (!self.pp_peers.is_empty() || self.devices.len() >= 2)
    }

    fn pp_wire_format(&self) -> siphon_runtime::ActivationWireFormat {
        if self.pp_compress.eq_ignore_ascii_case("fp8") {
            siphon_runtime::ActivationWireFormat::Fp8E4m3
        } else {
            siphon_runtime::ActivationWireFormat::Bf16
        }
    }

    fn pp_transport_mode(&self) -> siphon_runtime::RdmaTransport {
        self.pp_transport
            .parse()
            .unwrap_or(siphon_runtime::RdmaTransport::Auto)
    }

    fn parsed_layer_split(&self) -> anyhow::Result<Vec<usize>> {
        crate::plan::placement::parse_layer_split_arg(self.layer_split.as_deref())
    }

    fn parsed_cpu_ram_bytes(&self) -> anyhow::Result<u64> {
        crate::plan::placement::parse_cpu_ram_arg(&self.cpu_ram)
    }
}

fn resolve_bench_backend(requested: &str) -> anyhow::Result<siphon::BackendKind> {
    if requested == "auto" {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            return Ok(siphon::BackendKind::Cuda);
        }
        #[cfg(target_os = "macos")]
        {
            return Ok(siphon::BackendKind::Metal);
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            return Ok(siphon::BackendKind::Cpu);
        }
    }
    match requested {
        "cpu" => Ok(siphon::BackendKind::Cpu),
        "vulkan" => {
            #[cfg(feature = "vulkan")]
            {
                Ok(siphon::BackendKind::Vulkan)
            }
            #[cfg(not(feature = "vulkan"))]
            {
                anyhow::bail!(
                    "--backend vulkan requires building siphon with `--features vulkan` \
                     (e.g. `cargo build --release --features vulkan`)"
                )
            }
        }
        "rocm" | "hip" => {
            #[cfg(target_os = "linux")]
            {
                Ok(siphon::BackendKind::Rocm)
            }
            #[cfg(not(target_os = "linux"))]
            {
                anyhow::bail!("--backend rocm requires Linux with an AMD ROCm GPU")
            }
        }
        "cuda" => {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                Ok(siphon::BackendKind::Cuda)
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            {
                anyhow::bail!("--backend cuda requires Linux or Windows with an NVIDIA GPU")
            }
        }
        "metal" => {
            #[cfg(target_os = "macos")]
            {
                Ok(siphon::BackendKind::Metal)
            }
            #[cfg(not(target_os = "macos"))]
            {
                anyhow::bail!("--backend metal requires macOS with Apple Silicon")
            }
        }
        other => anyhow::bail!("unsupported backend {other:?}"),
    }
}

/// Defines the `siphon bench` subcommand.
#[must_use]
pub fn command() -> Command {
    Args::command()
}

fn run_cpu(args: &Args) -> anyhow::Result<()> {
    let batch = args.batch.clamp(1, 16);
    let capacity = args.capacity.unwrap_or(4096);
    let mut model = siphon_runtime::decoder_engine::GenericCpuDecoderModel::load(
        &args.model_dir,
        capacity,
        batch,
    )?;
    common::run_generic_decoder_bench(args, &mut model)
}

#[cfg(target_os = "linux")]
fn run_rocm(args: &Args) -> anyhow::Result<()> {
    let spec = match crate::serve::engine::ModelRegistry::resolve_dir(&args.model_dir)? {
        crate::serve::engine::ArchDispatch::GenericDecoder(s) => s,
        crate::serve::engine::ArchDispatch::Unsupported { arch, reason } => anyhow::bail!(
            "--backend rocm currently supports generic decoder architectures (got '{arch}': {reason})"
        ),
    };
    let load_opts = common::resolve_generic_load_opts(args, &spec, 16);
    let mut model = siphon_runtime::decoder_engine::GenericRocmDecoderModel::load_with_options(
        &args.model_dir,
        load_opts,
    )?;
    common::run_generic_decoder_bench(args, &mut model)
}

#[cfg(not(target_os = "linux"))]
fn run_rocm(_args: &Args) -> anyhow::Result<()> {
    anyhow::bail!("--backend rocm requires Linux with an AMD ROCm GPU")
}

#[cfg(feature = "vulkan")]
fn run_vulkan(args: &Args) -> anyhow::Result<()> {
    let batch = args.batch.clamp(1, 8);
    let capacity = args.capacity.unwrap_or(4096);
    let mut model = siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(
        &args.model_dir,
        capacity,
        batch,
    )?;
    common::run_generic_decoder_bench(args, &mut model)
}

#[cfg(not(feature = "vulkan"))]
fn run_vulkan(_args: &Args) -> anyhow::Result<()> {
    anyhow::bail!(
        "--backend vulkan requires building siphon with `--features vulkan` \
         (e.g. `cargo build --release --features vulkan`)"
    )
}

/// Runs `siphon bench` for arguments parsed by [`command`].
///
/// # Errors
///
/// Returns an error if arguments are invalid, CUDA is unavailable, or execution fails.
pub fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let kv_explicit = matches.value_source("kv") == Some(clap::parser::ValueSource::CommandLine);
    let mut args = Args::from_arg_matches_mut(&mut matches)?;
    let is_eval_ppl =
        args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some();
    if args.dflash.is_none()
        && args.batch == 1
        && !args.check_batch_parity
        && !is_eval_ppl
        && matches!(args.spec.as_str(), "auto" | "dflash2")
        && let Some(dir) = crate::discover_sibling_dflash_dir(&args.model_dir)
    {
        eprintln!(
            "[siphon] auto-detected sibling DFlash-2 drafter: {} (pass --spec none to disable)",
            dir.display()
        );
        args.dflash = Some(dir);
    }
    siphon_runtime::jit::set_kernel_bundle_dir(args.kernels.clone());
    if crate::is_dsv41_checkpoint_dir(&args.model_dir) {
        let backend = resolve_bench_backend(&args.backend)?;
        return common::run_dsv41_bench(&args, backend, kv_explicit);
    }
    if args.is_tensor_parallel() {
        anyhow::ensure!(
            args.pp_peers.is_empty(),
            "--parallel tp cannot be combined with --pp-peers"
        );
        anyhow::ensure!(
            args.devices.len() >= 2,
            "--parallel tp requires at least 2 CUDA GPUs via --devices (e.g. --devices 0,1 --parallel tp)"
        );
        let backend = resolve_bench_backend(&args.backend)?;
        anyhow::ensure!(
            backend == siphon::BackendKind::Cuda,
            "--parallel tp currently supports only the CUDA backend (got {backend:?})"
        );
        return common::run_generic_tp_cuda_bench(&args);
    }
    if args.is_pipeline() {
        let backend = resolve_bench_backend(&args.backend)?;
        return common::run_generic_pipeline_bench(&args, backend);
    }
    if args.backend == "cpu" {
        return run_cpu(&args);
    }
    if args.backend == "vulkan" {
        return run_vulkan(&args);
    }
    if args.backend == "rocm" || args.backend == "hip" {
        return run_rocm(&args);
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        if args.backend == "metal" {
            anyhow::bail!("--backend metal requires macOS with Apple Silicon");
        }
        cuda::run(&args)
    }
    #[cfg(target_os = "macos")]
    {
        if args.backend == "cuda" {
            anyhow::bail!("--backend cuda requires Linux or Windows with an NVIDIA GPU");
        }
        metal::run(&args)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        if args.backend == "cuda" {
            anyhow::bail!("--backend cuda requires Linux or Windows with an NVIDIA GPU");
        }
        if args.backend == "metal" {
            anyhow::bail!("--backend metal requires macOS with Apple Silicon");
        }
        run_cpu(&args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_parses_backend_and_device_cpu_flags() {
        let m1 = command()
            .try_get_matches_from(["bench", "/tmp/model", "--backend", "cpu", "--steps", "4"])
            .expect("--backend cpu");
        let a1 = Args::from_arg_matches(&m1).expect("from_arg_matches");
        assert_eq!(a1.backend, "cpu");

        let m2 = command()
            .try_get_matches_from(["bench", "/tmp/model", "--device", "cpu"])
            .expect("--device cpu");
        let a2 = Args::from_arg_matches(&m2).expect("from_arg_matches");
        assert_eq!(a2.backend, "cpu");

        let m3 = command()
            .try_get_matches_from(["bench", "/tmp/model", "--backend", "vulkan", "--steps", "4"])
            .expect("--backend vulkan");
        let a3 = Args::from_arg_matches(&m3).expect("from_arg_matches");
        assert_eq!(a3.backend, "vulkan");
    }

    #[test]
    fn bench_parses_pipeline_parallel_flags() {
        let m = command()
            .try_get_matches_from([
                "bench",
                "/tmp/model",
                "--backend",
                "cpu",
                "--devices",
                "0,1",
                "--pp-peers",
                "127.0.0.1:9001,127.0.0.1:9002",
                "--pp-compress",
                "fp8",
                "--pp-transport",
                "rdma",
                "--layer-split",
                "20,32",
                "--layers",
                "0..20",
            ])
            .expect("PP bench flags");
        let a = Args::from_arg_matches(&m).expect("from_arg_matches");
        assert!(a.is_pipeline());
        assert_eq!(a.devices, vec![0, 1]);
        assert_eq!(a.pp_peers, vec!["127.0.0.1:9001", "127.0.0.1:9002"]);
        assert_eq!(
            a.pp_wire_format(),
            siphon_runtime::ActivationWireFormat::Fp8E4m3
        );
        assert_eq!(a.pp_transport_mode(), siphon_runtime::RdmaTransport::Rdma);
        assert_eq!(a.parsed_layer_split().unwrap(), vec![20, 32]);
        assert_eq!(a.layers.as_deref(), Some("0..20"));

        let m_auto = command()
            .try_get_matches_from([
                "bench",
                "/tmp/model",
                "--layer-split",
                "auto",
                "--cpu-ram",
                "64G",
                "--spec",
                "dspark+lookup",
                "--dfly2",
                "/tmp/dfly2",
                "--gpu-embed",
                "--hybrid-vram-gb",
                "17.5",
                "--hybrid-slots",
                "60",
                "--no-hybrid-prefetch",
                "--control-sock",
                "/tmp/dsv41_bench.sock",
            ])
            .expect("bench auto/cpu-ram/spec/dfly2/control-sock flags");
        let a_auto = Args::from_arg_matches(&m_auto).expect("from_arg_matches");
        assert_eq!(a_auto.parsed_layer_split().unwrap(), Vec::<usize>::new());
        assert_eq!(
            a_auto.parsed_cpu_ram_bytes().unwrap(),
            64 * 1024 * 1024 * 1024
        );
        assert_eq!(a_auto.spec, "dspark+lookup");
        assert_eq!(a_auto.dfly2, Some(PathBuf::from("/tmp/dfly2")));
        assert!(a_auto.gpu_embed);
        assert!(!a_auto.host_embed);
        assert_eq!(a_auto.hybrid_vram_gb, Some(17.5));
        assert_eq!(a_auto.hybrid_slots, Some(60));
        assert!(a_auto.no_hybrid_prefetch);
        assert_eq!(
            a_auto.control_sock,
            Some(PathBuf::from("/tmp/dsv41_bench.sock"))
        );

        for (raw, expected) in [
            ("auto", siphon_runtime::RdmaTransport::Auto),
            ("tcp", siphon_runtime::RdmaTransport::Tcp),
            ("rdma", siphon_runtime::RdmaTransport::Rdma),
        ] {
            let mt = command()
                .try_get_matches_from(["bench", "/tmp/model", "--pp-transport", raw])
                .expect("--pp-transport should parse");
            let at = Args::from_arg_matches(&mt).expect("from_arg_matches");
            assert_eq!(at.pp_transport_mode(), expected);
        }
    }

    #[test]
    fn bench_parses_tensor_parallel_flags() {
        let m = command()
            .try_get_matches_from([
                "bench",
                "/tmp/model",
                "--backend",
                "cuda",
                "--devices",
                "0,1",
                "--parallel",
                "tp",
            ])
            .expect("TP bench flags");
        let a = Args::from_arg_matches(&m).expect("from_arg_matches");
        assert!(a.is_tensor_parallel());
        assert!(!a.is_pipeline());
        assert_eq!(a.devices, vec![0, 1]);
    }

    #[test]
    fn bench_detects_inkling2_config_without_eos_token_id() {
        // Inkling 2 Mini checkpoints omit `eos_token_id` in `config.json`; `ModelRegistry` must
        // resolve them cleanly without falling through into `Qwen4Config::load` (which requires
        // `eos_token_id`).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
                "model_type": "inkling2",
                "text_config": {
                    "hidden_size": 2304,
                    "num_hidden_layers": 8,
                    "vocab_size": 131072,
                    "unpadded_vocab_size": 131000,
                    "num_attention_heads": 18,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "d_rel": 32,
                    "rel_extent": 2048,
                    "log_scaling_n_floor": 128,
                    "log_scaling_alpha": 0.1,
                    "qk_l2_clip_threshold": 50.0,
                    "rel_l2_clip_threshold": 50.0,
                    "sconv_kernel_size": 4,
                    "n_layers_per_attn_res_block": 4,
                    "mlp_gate_softcap": 30.0,
                    "mlp_up_softcap": 30.0,
                    "route_scale": 1.0,
                    "rms_norm_eps": 1e-6,
                    "n_routed_experts": 128,
                    "num_experts_per_tok": 8,
                    "intermediate_size": 512,
                    "sliding_window_size": 2048,
                    "local_layer_ids": [0, 1, 2, 4, 5, 6],
                    "final_logit_softcapping": 30.0,
                    "loop_config": { "core_start": 2, "core_end": 6, "num_passes": 2, "gate_rank": 64 },
                    "model_max_length": 1048576
                }
            }"#,
        )
        .expect("write inkling2 config.json");

        let dispatch = crate::serve::engine::ModelRegistry::resolve_dir(dir.path())
            .expect("resolve inkling2 without eos_token_id");
        assert!(matches!(
            dispatch,
            crate::serve::engine::ArchDispatch::Unsupported { ref arch, .. } if arch == "inkling2"
        ));
    }
}
