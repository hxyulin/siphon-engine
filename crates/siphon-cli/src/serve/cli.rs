use std::{net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::{Context as _, ensure};
use clap::{
    ArgMatches, Command, FromArgMatches, Parser, ValueEnum, ValueHint,
    builder::RangedU64ValueParser, parser::ValueSource,
};
use siphon::{Mxfp8ExpertFormat, Nvfp4ScaleFormat, OutputProjection, memory};

use crate::serve::{engine, vision};

/// Granularity of --draft-shortlist and --draft-context-rows.
const DRAFT_HEAD_BUCKET: usize = 1024;

/// Tokens per second each decoding request gets at least while another prefills.
const DECODE_FLOOR: f64 = 20.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Backend {
    /// CUDA on NVIDIA GPUs under Linux and Windows.
    Cuda,
    /// Native AMD ROCm / HIP under Linux.
    Rocm,
    /// Native Apple Silicon Metal under macOS.
    Metal,
    /// Cross-platform Vulkan 1.3 compute (requires `--features vulkan`).
    Vulkan,
    /// Portable multi-threaded CPU execution for dense GQA checkpoints.
    Cpu,
}

impl Backend {
    fn native() -> Option<Self> {
        if cfg!(any(target_os = "linux", target_os = "windows")) {
            Some(Self::Cuda)
        } else if cfg!(target_os = "macos") {
            Some(Self::Metal)
        } else {
            None
        }
    }

    fn is_supported_on(self, native: Option<Self>) -> bool {
        match self {
            Self::Cpu => true,
            Self::Rocm => cfg!(target_os = "linux"),
            Self::Vulkan => cfg!(feature = "vulkan"),
            Self::Cuda | Self::Metal => native == Some(self),
        }
    }

    const fn to_kind(self) -> siphon::BackendKind {
        match self {
            Self::Cuda => siphon::BackendKind::Cuda,
            Self::Rocm => siphon::BackendKind::Rocm,
            Self::Metal => siphon::BackendKind::Metal,
            Self::Vulkan => siphon::BackendKind::Vulkan,
            Self::Cpu => siphon::BackendKind::Cpu,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Rocm => "ROCm",
            Self::Metal => "Metal",
            Self::Vulkan => "Vulkan",
            Self::Cpu => "CPU",
        }
    }
}

/// Inter-stage activation compression for `--pp-compress`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum PpCompress {
    /// Lossless packed BF16 hidden activations.
    #[default]
    None,
    /// Per-row absmax-scaled FP8 E4M3FN hidden activations (2x smaller over TCP/PCIe).
    Fp8,
}

impl PpCompress {
    const fn to_wire_format(self) -> siphon_runtime::ActivationWireFormat {
        match self {
            Self::None => siphon_runtime::ActivationWireFormat::Bf16,
            Self::Fp8 => siphon_runtime::ActivationWireFormat::Fp8E4m3,
        }
    }
}

/// Inter-stage transport protocol for `--pp-transport`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum PpTransport {
    /// Prefer dynamic `libibverbs` RDMA when available on both peers, else fall back to TCP.
    #[default]
    Auto,
    /// Always use TCP (`TcpStageTransport`).
    Tcp,
    /// Require dynamic `libibverbs` RDMA (`RdmaStageTransport`).
    Rdma,
}

impl PpTransport {
    const fn to_rdma_transport(self) -> siphon_runtime::RdmaTransport {
        match self {
            Self::Auto => siphon_runtime::RdmaTransport::Auto,
            Self::Tcp => siphon_runtime::RdmaTransport::Tcp,
            Self::Rdma => siphon_runtime::RdmaTransport::Rdma,
        }
    }
}

/// High-level serving preset for `siphon serve --preset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(super) enum Preset {
    /// Multi-stream serving (8 streams, auto weights & KV, 64K default max tokens).
    Balanced,
    /// High-concurrency batching (32 streams, 64 queue, auto weights & KV, 64K default max tokens).
    Throughput,
    /// Single-stream minimum latency (1 stream, VRAM FP8 KV, auto weights, 64K default max tokens).
    Latency,
    /// Constrained VRAM serving (4 streams, NVFP4 text / FP8 vision weights, host/NVFP4 KV, mmap PLE, 16K default max tokens).
    LowVram,
}

/// Serve a model checkpoint over HTTP on one GPU.
#[derive(Parser)]
#[command(
    name = "serve",
    args_override_self = true,
    after_help = "Set SIPHON_API_KEY to require authentication outside /health, /version, and /metrics."
)]
pub(super) struct Cli {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_dir: PathBuf,

    /// Apply a serving preset (balanced, throughput, latency, low-vram). Explicit flags override it.
    #[arg(long, value_enum, env = "SIPHON_PRESET", help_heading = "Server")]
    preset: Option<Preset>,

    /// Select the execution backend (`cuda`, `metal`, `vulkan`, or `cpu`). Defaults to CUDA on
    /// Linux/Windows, Metal on macOS, or CPU when no GPU backend is available.
    #[arg(long, visible_alias = "device", value_enum, help_heading = "Server")]
    backend: Option<Backend>,

    /// Optional prebuilt Laminar kernel bundle directory (manifest.json + binaries) to load instead of auto-JIT.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, env = "SIPHON_KERNELS_DIR", help_heading = "Server")]
    kernels: Option<PathBuf>,

    #[command(flatten, next_help_heading = "Server")]
    server: ServerOptions,
    #[command(flatten, next_help_heading = "GPU memory and batching")]
    gpu: GpuOptions,
    #[command(flatten, next_help_heading = "Weights and attention")]
    formats: FormatOptions,
    #[command(flatten, next_help_heading = "Speculative decoding")]
    spec: SpecOptions,

    /// Disable the GPU prefix cache.
    #[arg(long, help_heading = "Prefix cache")]
    no_prefix_cache: bool,
    /// Keep this many GPU prefix entries (1 to --streams). Defaults to --streams.
    #[arg(long, value_name = "COUNT", help_heading = "Prefix cache")]
    prefix_cache_entries: Option<usize>,
    /// Expire unused prefix cache entries after this many seconds.
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 600,
        help_heading = "Prefix cache"
    )]
    prefix_cache_ttl: u64,
    /// Keep conversations that lose their stream in this much host memory. Defaults to a quarter
    /// of the free memory, at most 8 GiB. Zero disables it.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<true>,
          allow_negative_numbers = true, help_heading = "Prefix cache")]
    host_cache: Option<usize>,
    /// Load and save the host cache in this directory. Has no effect yet.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath, help_heading = "Prefix cache")]
    cache_dir: Option<PathBuf>,
    /// Spill evicted prefixes to an NVMe tier in --cache-dir of this size. Has no effect yet.
    #[arg(long, value_name = "GIB", default_value = "0", value_parser = gib_bytes::<true>,
          allow_negative_numbers = true, help_heading = "Prefix cache")]
    disk_cache: usize,
    /// Drop evicted RAM entries idle longer than this many seconds instead of spilling them
    /// to --disk-cache. Zero disables the spill TTL.
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 3600,
        help_heading = "Prefix cache"
    )]
    disk_cache_ttl: u64,

    /// Enable image and video inputs.
    #[arg(long, help_heading = "Vision")]
    vision: bool,
    /// Shrink larger images to this many pixels, keeping their aspect ratio.
    #[arg(long, value_name = "PIXELS", default_value_t = siphon::vision::DEFAULT_MAX_PIXELS,
          value_parser = RangedU64ValueParser::<usize>::new().range(siphon::vision::MIN_IMAGE_PIXELS as u64..),
          help_heading = "Vision")]
    max_image_pixels: usize,
    /// Set the maximum number of still images per request.
    #[arg(long, value_name = "COUNT", default_value_t = vision::DEFAULT_MAX_IMAGES,
          value_parser = RangedU64ValueParser::<usize>::new().range(1..), help_heading = "Vision")]
    max_images: usize,
    /// Set the maximum number of video frames sampled per request (longer clips are uniformly subsampled).
    #[arg(long, value_name = "COUNT", default_value_t = vision::DEFAULT_MAX_VIDEO_FRAMES,
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=512), help_heading = "Vision")]
    max_video_frames: usize,
    /// Shrink larger video frames to at most this many pixels per frame.
    #[arg(long, value_name = "PIXELS", default_value_t = vision::DEFAULT_MAX_VIDEO_PIXELS,
          value_parser = RangedU64ValueParser::<usize>::new().range(siphon::vision::MIN_IMAGE_PIXELS as u64..),
          help_heading = "Vision")]
    max_video_pixels: usize,

    /// Cap the number of active experts per token.
    #[arg(long, value_name = "COUNT", default_value_t = 8,
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=8),
          help_heading = "Experimental options")]
    moe_top_k: usize,
    /// Keep at least this many experts per token. Defaults to min(4, --moe-top-k).
    #[arg(long, value_name = "COUNT", value_parser = RangedU64ValueParser::<usize>::new().range(1..=8),
          help_heading = "Experimental options")]
    moe_min_k: Option<usize>,
    /// Drop experts whose share of the top-8 score sum falls below this threshold (0 to 1).
    #[arg(long, value_name = "FRACTION", default_value_t = 0.0, value_parser = moe_prune,
          allow_negative_numbers = true, help_heading = "Experimental options")]
    moe_prune: f32,
    /// Runtime output-space directional ablation file (`edit.safetensors`, Qwen 4 only).
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath,
          help_heading = "Experimental options")]
    abliterate: Option<PathBuf>,
    /// Multiplier applied to `--abliterate` per-tensor strengths (default `1.0`).
    #[arg(
        long,
        value_name = "SCALE",
        default_value_t = 1.0,
        help_heading = "Experimental options"
    )]
    abliterate_scale: f32,
    /// Runtime HuggingFace PEFT LoRA adapter (`<path>` or `<path>:<scale>`).
    #[arg(
        long,
        value_name = "PATH[:SCALE]",
        value_parser = parse_lora_spec,
        help_heading = "Experimental options"
    )]
    lora: Option<siphon_runtime::lora::LoraSpec>,
    /// Multiplier applied to `--lora` adapter scale (default `1.0`).
    #[arg(
        long,
        value_name = "SCALE",
        default_value_t = 1.0,
        allow_negative_numbers = true,
        help_heading = "Experimental options"
    )]
    lora_scale: f32,
}

#[derive(clap::Args)]
struct ServerOptions {
    /// IP address to listen on (use brackets for IPv6).
    #[arg(
        long,
        value_name = "IP",
        default_value = "127.0.0.1",
        env = "SIPHON_HOST"
    )]
    host: String,
    /// TCP port to listen on.
    #[arg(long, value_name = "PORT", default_value_t = 8000, env = "SIPHON_PORT")]
    port: u16,
    /// Model ID reported by the API (defaults to the checkpoint architecture name).
    #[arg(long, env = "SIPHON_NAME")]
    name: Option<String>,
    /// Allow this many requests to wait once all streams are busy.
    #[arg(long, value_name = "COUNT", default_value_t = 8, env = "SIPHON_QUEUE")]
    queue: usize,
    /// Give running and queued requests this long to finish after shutdown starts.
    #[arg(long, value_name = "SECONDS", default_value_t = 600)]
    drain_timeout: u64,
    /// Send keep-alive bytes for silent non-streaming replies after this long. Zero disables it.
    #[arg(long, value_name = "SECONDS", default_value_t = 20)]
    keepalive_after: u64,
    /// Cap completion tokens when a request omits `max_tokens` (0 = full remaining context).
    #[arg(long, value_name = "TOKENS", env = "SIPHON_DEFAULT_MAX_TOKENS")]
    default_max_tokens: Option<usize>,
    /// Default reasoning effort when a request specifies none (off, minimal, low, medium, high, xhigh).
    #[arg(
        long,
        value_name = "EFFORT",
        env = "SIPHON_DEFAULT_REASONING_EFFORT",
        value_parser = ["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
    )]
    default_reasoning_effort: Option<String>,
    /// Reserve this many completion tokens at the end of `max_tokens` for the final answer by
    /// force-closing an open `<think>` block (`0` disables, e.g. `512` prevents mid-thought
    /// truncation under tight `max_tokens` budgets).
    #[arg(
        long,
        value_name = "TOKENS",
        default_value_t = 0,
        env = "SIPHON_THINKING_ANSWER_RESERVE"
    )]
    thinking_answer_reserve: usize,
    /// Allowed CORS origins (comma-separated or repeated; defaults to permissive `*`).
    #[arg(
        long,
        value_name = "ORIGIN",
        value_delimiter = ',',
        env = "SIPHON_CORS_ORIGIN"
    )]
    cors_origin: Vec<String>,
}

#[derive(clap::Args)]
struct GpuOptions {
    /// CUDA GPU device ordinal to run on.
    #[arg(long, value_name = "INDEX", default_value_t = 0, env = "SIPHON_GPU")]
    gpu: usize,
    /// Comma-separated device ordinals for multi-GPU DP/PP/TP serving (e.g. `0,1`).
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        env = "SIPHON_DEVICES"
    )]
    devices: Vec<usize>,
    /// Multi-device parallelism strategy (`auto`, `dp`, `pp`, or `tp`).
    #[arg(
        long,
        value_enum,
        default_value_t = engine::ParallelMode::Auto,
        env = "SIPHON_PARALLEL"
    )]
    parallel: engine::ParallelMode,
    /// Comma-separated remote `siphon worker` TCP addresses (`host:port`) for pipeline parallelism.
    #[arg(
        long,
        value_name = "ADDRS",
        value_delimiter = ',',
        env = "SIPHON_PP_PEERS"
    )]
    pp_peers: Vec<String>,
    /// Inter-stage activation compression for pipeline parallelism (`none` or `fp8`).
    #[arg(long, value_enum, default_value_t = PpCompress::None)]
    pp_compress: PpCompress,
    /// Inter-stage transport protocol for remote `--pp-peers` (`auto`, `tcp`, or `rdma`).
    #[arg(
        long,
        value_enum,
        default_value_t = PpTransport::Auto,
        env = "SIPHON_PP_TRANSPORT"
    )]
    pp_transport: PpTransport,
    /// Optional comma-separated per-stage layer counts for pipeline parallelism, or `auto`
    /// to derive the optimal split via Laminar's cluster planner (e.g. `auto` or `20,32`).
    #[arg(long, value_name = "AUTO|COUNTS")]
    layer_split: Option<String>,
    /// Opt-in Tier-2 host CPU RAM budget for hybrid GPU+CPU placement (`0` = off [default], `64G`, `64GiB`, or `auto`).
    #[arg(long, value_name = "SIZE", default_value = "0")]
    cpu_ram: String,
    /// Optional heterogeneous remote peer hardware specs for auto-split cluster planning.
    #[arg(long = "peer-specs", value_name = "SPEC")]
    peer_specs: Vec<String>,
    /// Unified speculative decoding mode (`auto`, `none`, `dspark`, `dspark-tree`, `dspark+lookup`,
    /// `dspark-tree+lookup`, `dfly2`, `dfly2+lookup`, `dflash2`, `lookup`, with optional `:relaxed` / `:relaxed=ALPHA`).
    #[arg(
        long,
        value_name = "MODE",
        default_value = "auto",
        value_parser = spec_mode_arg
    )]
    spec: String,
    /// Total GPU VRAM budget in GiB for per-layer hybrid `T16` MoE expert LRU caches
    /// (DeepSeek-V4.1 CUDA / Metal SLRU; omitted = auto-detect on CUDA, `0` = force full-VRAM).
    #[arg(long, value_name = "GIB", value_parser = hybrid_vram_gb_arg, allow_negative_numbers = true)]
    hybrid_vram_gb: Option<f64>,
    /// External DFly-2 speculative drafter directory (DeepSeek-V4.1 zero-KV-cache drafter).
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    dfly2: Option<PathBuf>,
    /// Set the CUDA KV pool size or the MLX per-request context limit.
    /// Defaults to the largest CUDA pool that fits or 8192 positions in MLX.
    #[arg(long, value_name = "POSITIONS", value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    context: Option<usize>,
    /// Cap GPU memory use, including the CUDA context.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<false>, allow_negative_numbers = true)]
    memory: Option<usize>,
    /// Leave this much GPU memory free. Defaults to 0.25 GiB.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<true>, allow_negative_numbers = true)]
    margin: Option<usize>,
    /// Set prefill chunk size in rows. Defaults to 2048.
    #[arg(long, value_name = "ROWS",
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=memory::MAX_PREFILL_CHUNK as u64))]
    prefill_chunk: Option<usize>,
    /// Set the maximum number of running requests sharing the KV cache pool.
    #[arg(long, value_name = "COUNT", default_value_t = 1, env = "SIPHON_STREAMS",
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=siphon::models::qwen4::MAX_QWEN4_STREAMS as u64))]
    streams: usize,
    /// Target this decode rate per request during prefill. Zero runs one step per chunk with Inkling
    /// and pauses the replies of other models until the prompt is done.
    #[arg(long, value_name = "TOKENS_PER_SEC", default_value_t = DECODE_FLOOR,
          value_parser = decode_floor, allow_negative_numbers = true)]
    decode_floor: f64,
    /// Enable piggybacking with this many prefill tokens per step. Defaults to off; zero disables it.
    #[arg(long, value_name = "TOKENS",
          value_parser = RangedU64ValueParser::<usize>::new().range(0..=memory::MAX_PREFILL_CHUNK as u64))]
    piggyback_budget: Option<usize>,
}

#[derive(clap::Args)]
struct FormatOptions {
    /// Set the dense weight format (auto, fp8, int8, bf16, nvfp4, nvfp4-all).
    #[arg(long, value_name = "FORMAT", default_value = "fp8",
          value_parser = ["auto", "fp8", "int8", "bf16", "nvfp4", "nvfp4-all"])]
    weights: String,
    /// Set the Qwen 4 GDN recurrent state precision (fp16, bf16, fp8, or f32).
    #[arg(long, value_name = "FORMAT", default_value = "fp16",
          value_parser = ["fp16", "bf16", "fp8", "f32"])]
    gdn_state: String,
    /// Set the Qwen 4 QSA compressed indexer key format (bf16 or fp8).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8"])]
    indexer: String,
    /// Set the attention output projection format under FP8 weights (bf16, fp8, mxfp8).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    output_projection: OutputProjection,
    /// Set the LM head format. Defaults to the weight format.
    #[arg(long, value_name = "FORMAT", value_parser = ["bf16", "fp8", "int8", "nvfp4"])]
    lm_head: Option<String>,
    /// Set the KV cache format. auto picks nvfp4-host on multi-stream Qwen 4 and fp8 otherwise; nvfp4-all compresses both global and sliding caches; nvfp4-g32 uses group-32 scales (544 B/slot); fp8-host and nvfp4-host offload Qwen 4 QSA K/V to page-locked host RAM.
    #[arg(long, value_name = "FORMAT", default_value = "fp8",
          value_parser = ["auto", "fp8", "fp8-host", "nvfp4-host", "bf16", "nvfp4", "nvfp4-all", "nvfp4-g32", "nvfp4-g32-all", "mixed"])]
    kv: String,
    /// Set the Mistral 5 routed MoE expert format (`mxfp4`, `nvfp4`, `absvq4d256`, `absvq256`, `absvq8d16`, `absvq4096`, `5090-maxq`, `5090-1m`, or `24g`).
    #[arg(long, value_name = "FORMAT", default_value = "mxfp4",
          value_parser = ["mxfp4", "nvfp4", "absvq4d256", "absvq256", "absvq8d16", "absvq4096", "5090-maxq", "5090-1m", "24g"])]
    experts: String,
    /// Qwen 4 PLE n-gram table residency (auto, pinned, or mmap; auto uses zero-pinning SSD mmap below 48 GiB free RAM).
    #[arg(long, value_name = "MODE", default_value = "auto",
          value_parser = ["auto", "pinned", "mmap"])]
    ple: String,
    /// Set global prefill attention precision. auto uses FP8 past 2048 keys.
    #[arg(long, value_name = "FORMAT", default_value = "auto",
          value_parser = ["auto", "bf16", "fp8", "fp4"])]
    prefill_attention: String,
    /// Set the dense prefill format under FP8 weights.
    #[arg(long, value_name = "FORMAT", default_value = "bf16", value_parser = ["bf16", "fp8"])]
    prefill_dense: String,
    /// Set the expert activation format in prefill and wide batches.
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "quantized", "fp8"])]
    expert_activations: String,
    /// Set the NVFP4 expert block scale format (8bit or 4bit).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    nvfp4_scales: Nvfp4ScaleFormat,
    /// Set the MXFP8 expert layer storage format (mxfp8 or nvfp4).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    mxfp8_experts: Mxfp8ExpertFormat,
    /// Offload this many decoder layers' MoE expert weights to device-mapped host RAM
    /// (non-looped layers first, 0 = all experts on GPU).
    #[arg(long, value_name = "LAYERS", default_value_t = 0)]
    offload_experts: usize,
    /// Execution strategy for offloaded Qwen 4 routed experts (`gpu-uva`, `cpu-simd`, `cpu-avx512` alias, or `hybrid` simultaneous dual-bus CPU-SIMD + GPU-UVA).
    #[arg(long, value_name = "MODE", default_value = "gpu-uva",
          value_parser = ["gpu-uva", "cpu-simd", "cpu-avx512", "hybrid"])]
    offload_experts_mode: String,
    /// Optional cap on how many offloaded layers use CPU-SIMD / dual-bus execution in `hybrid` mode.
    #[arg(long, value_name = "LAYERS")]
    offload_cpu_layers: Option<usize>,
    /// Number of top-K routed experts per hybrid layer dispatched to host CPU SIMD concurrently
    /// with GPU UVA (omitted = auto-tuned dual-bus split).
    #[arg(long, value_name = "SLOTS")]
    offload_cpu_slots: Option<usize>,
    /// Shorthand for `--offload-experts-mode cpu-simd` (AVX-512 BF16 or AVX2+FMA).
    #[arg(long)]
    cpu_offload_experts: bool,
}

#[derive(clap::Args)]
#[expect(clippy::struct_excessive_bools, reason = "independent CLI switches")]
struct SpecOptions {
    /// Force greedy decoding for every request.
    #[arg(long)]
    greedy: bool,
    /// Run this DFlash / DFlash-2 drafter in place of the bundled draft.
    #[arg(long, alias = "dflash", value_name = "DIR", value_hint = ValueHint::DirPath)]
    drafter: Option<PathBuf>,
    /// Override bundled Qwen 4 MTP weights (`mtp.*`) from another checkpoint directory.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    mtp: Option<PathBuf>,
    /// Select fast, fp8, exact, or a + joined list of draft approximations.
    ///
    /// The list accepts fp8-backbone, fp8-head, fp8-fold, fp8-kv, shortlist,
    /// shortlist=N, and context=N.
    #[arg(long, value_name = "PROFILE", default_value = "fast")]
    draft: String,
    /// Set the draft weight format.
    #[arg(long, value_name = "FORMAT", default_value = "auto",
          value_parser = ["auto", "bf16", "fp8", "nvfp4", "nvfp4-backbone"])]
    draft_weights: String,
    /// Set the ranked-token budget for the draft shortlist. Defaults to 32768.
    #[arg(long, value_name = "ROWS", value_parser = draft_rows::<false>)]
    draft_shortlist: Option<usize>,
    /// Set the context-token budget for the draft shortlist. Defaults to 16384.
    #[arg(long, value_name = "ROWS", value_parser = draft_rows::<true>)]
    draft_context_rows: Option<usize>,
    /// Set the verify widths to consider, as an ascending comma-separated list.
    #[arg(long, value_name = "WIDTHS", default_value = "1,2,3,4,5,6,7,8")]
    widths: Widths,
    /// Use plain decode when speculation is slower. Results can vary across runs.
    #[arg(long)]
    fallback: bool,
    /// Enable entropy-gated two-branch speculation with DFlash 2.
    #[arg(long)]
    spec_tree: bool,
    /// Accept draft tokens within this logit margin. A positive value conflicts with --spec-beta.
    #[arg(long, value_name = "MARGIN", default_value_t = 0.0, value_parser = accept_margin,
          allow_negative_numbers = true)]
    accept_margin: f32,
    /// Use rejection sampling with this beta (0 < beta <= 1). A beta of 1 is lossless.
    #[arg(long, value_name = "BETA", value_parser = spec_beta, allow_negative_numbers = true)]
    spec_beta: Option<f32>,
    /// Scale the DFlash 2 draft temperature by this factor.
    #[arg(long, value_name = "FACTOR", default_value_t = 0.85, value_parser = draft_temp_scale,
          allow_negative_numbers = true)]
    draft_temp_scale: f32,
    /// Split batched DFlash 2 verification by draft confidence.
    #[arg(long)]
    group_by_confidence: bool,
}

pub(super) struct Args {
    pub(super) model_dir: PathBuf,
    pub(super) backend: Backend,
    pub(super) kernels: Option<PathBuf>,
    pub(super) address: SocketAddr,
    pub(super) name: Option<String>,
    pub(super) engine: engine::Options,
    pub(super) drain_timeout: Duration,
    pub(super) keepalive_after: Duration,
    pub(super) max_images: usize,
    pub(super) max_video_frames: usize,
    pub(super) max_video_pixels: usize,
    pub(super) cors_origins: Vec<String>,
    pub(super) default_max_tokens: Option<usize>,
    pub(super) default_thinking: crate::serve::chat::Thinking,
}

impl Args {
    pub(super) fn from_matches(
        command: &mut Command,
        matches: &ArgMatches,
    ) -> Result<Self, clap::Error> {
        Self::parse(command, matches, Backend::native())
    }

    fn parse(
        command: &mut Command,
        matches: &ArgMatches,
        native: Option<Backend>,
    ) -> Result<Self, clap::Error> {
        let mut cli = Cli::from_arg_matches(matches)?;
        let backend = cli.backend.or(native).unwrap_or(Backend::Cpu);
        if !backend.is_supported_on(native) {
            let platform = match backend {
                Backend::Cuda => "Linux or Windows with an NVIDIA GPU",
                Backend::Rocm => "Linux with an AMD ROCm GPU",
                Backend::Metal => "macOS with Apple Silicon",
                Backend::Vulkan => "building siphon with `--features vulkan`",
                Backend::Cpu => unreachable!("CPU backend is supported on all platforms"),
            };
            return Err(command.error(
                clap::error::ErrorKind::InvalidValue,
                format!("the {} backend requires {platform}", backend.name()),
            ));
        }
        let kv_explicit = matches!(
            matches.value_source("kv"),
            Some(ValueSource::CommandLine | ValueSource::EnvVariable)
        );
        let weights_explicit = matches!(
            matches.value_source("weights"),
            Some(ValueSource::CommandLine | ValueSource::EnvVariable)
        ) || matches!(cli.preset, Some(Preset::LowVram));
        if let Some(preset) = cli.preset {
            cli.apply_preset(preset, matches);
        }
        cli.into_args(backend, kv_explicit, weights_explicit)
            .map_err(|err| command.error(clap::error::ErrorKind::InvalidValue, format!("{err:#}")))
    }
}

impl Cli {
    fn apply_preset(&mut self, preset: Preset, matches: &ArgMatches) {
        let explicit = |id: &str| {
            matches!(
                matches.value_source(id),
                Some(ValueSource::CommandLine | ValueSource::EnvVariable)
            )
        };
        match preset {
            Preset::Balanced => {
                if !explicit("streams") {
                    self.gpu.streams = 8;
                }
                if !explicit("queue") {
                    self.server.queue = 16;
                }
                if !explicit("weights") {
                    "auto".clone_into(&mut self.formats.weights);
                }
                if !explicit("kv") {
                    "auto".clone_into(&mut self.formats.kv);
                }
                if !explicit("default_max_tokens") {
                    self.server.default_max_tokens = Some(65_536);
                }
            }
            Preset::Throughput => {
                if !explicit("streams") {
                    self.gpu.streams = 32;
                }
                if !explicit("queue") {
                    self.server.queue = 64;
                }
                if !explicit("weights") {
                    "auto".clone_into(&mut self.formats.weights);
                }
                if !explicit("kv") {
                    "auto".clone_into(&mut self.formats.kv);
                }
                if !explicit("default_max_tokens") {
                    self.server.default_max_tokens = Some(65_536);
                }
            }
            Preset::Latency => {
                if !explicit("streams") {
                    self.gpu.streams = 1;
                }
                if !explicit("queue") {
                    self.server.queue = 8;
                }
                if !explicit("weights") {
                    "auto".clone_into(&mut self.formats.weights);
                }
                if !explicit("kv") {
                    "fp8".clone_into(&mut self.formats.kv);
                }
                if !explicit("default_max_tokens") {
                    self.server.default_max_tokens = Some(65_536);
                }
            }
            Preset::LowVram => {
                if !explicit("streams") {
                    self.gpu.streams = 4;
                }
                if !explicit("queue") {
                    self.server.queue = 8;
                }
                if !explicit("weights") {
                    if self.vision {
                        // Keep dense weights at FP8 when vision is enabled to preserve multimodal accuracy.
                        "fp8".clone_into(&mut self.formats.weights);
                    } else {
                        "nvfp4".clone_into(&mut self.formats.weights);
                    }
                }
                if !explicit("kv") {
                    "auto".clone_into(&mut self.formats.kv);
                }
                if !explicit("ple") {
                    "mmap".clone_into(&mut self.formats.ple);
                }
                if !explicit("default_max_tokens") {
                    self.server.default_max_tokens = Some(16_384);
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "maps every validated CLI option into engine and server arguments"
    )]
    fn into_args(
        self,
        backend: Backend,
        kv_explicit: bool,
        weights_explicit: bool,
    ) -> anyhow::Result<Args> {
        let Self {
            model_dir,
            server,
            gpu,
            formats,
            spec,
            ..
        } = self;
        let host = &server.host;
        let port = server.port;
        let address = format!("{host}:{port}").parse().with_context(|| {
            format!("invalid --host {host:?} with --port {port}: expected an IP address")
        })?;

        let prefix_entries = if self.no_prefix_cache {
            0
        } else {
            let entries = self.prefix_cache_entries.unwrap_or(gpu.streams);
            ensure!(
                (1..=gpu.streams).contains(&entries),
                "--prefix-cache-entries must be between 1 and --streams ({})",
                gpu.streams
            );
            entries
        };
        let moe_min_k = self.moe_min_k.unwrap_or_else(|| 4.min(self.moe_top_k));
        ensure!(
            moe_min_k <= self.moe_top_k,
            "--moe-min-k must be at most --moe-top-k ({})",
            self.moe_top_k
        );
        ensure!(
            spec.accept_margin == 0.0 || spec.spec_beta.is_none(),
            "--accept-margin and --spec-beta cannot both be enabled"
        );

        let default_thinking = match server.default_reasoning_effort.as_deref() {
            None => crate::serve::chat::Thinking::Effort(crate::serve::chat::DEFAULT_EFFORT),
            Some("off" | "none") => crate::serve::chat::Thinking::Off,
            Some(name) => {
                let effort = crate::serve::chat::effort(
                    "default_reasoning_effort",
                    Some(&serde_json::Value::String(name.to_owned())),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                crate::serve::chat::Thinking::Effort(effort)
            }
        };
        let default_max_tokens = server.default_max_tokens.filter(|&n| n > 0);
        let auto_weights = formats.weights == "auto";

        let drafter = spec.drafter.or_else(|| {
            if matches!(gpu.spec.as_str(), "auto" | "dflash2") {
                crate::discover_sibling_dflash_dir(&model_dir)
            } else {
                None
            }
        });
        Ok(Args {
            backend,
            engine: engine::Options {
                model_dir: model_dir.clone(),
                backend: backend.to_kind(),
                capacity: gpu.context,
                memory: gpu.memory,
                margin: gpu.margin,
                prefill_chunk: gpu.prefill_chunk,
                fp8_weights: matches!(formats.weights.as_str(), "fp8" | "auto"),
                int8_weights: formats.weights == "int8",
                nvfp4_weights: matches!(formats.weights.as_str(), "nvfp4" | "nvfp4-all"),
                nvfp4_weights_all: formats.weights == "nvfp4-all",
                gdn_state: formats.gdn_state,
                indexer: formats.indexer,
                output_projection: formats.output_projection,
                lm_head: formats.lm_head,
                kv: formats.kv,
                kv_explicit,
                experts: formats.experts,
                widths: spec.widths.0,
                queue: server.queue,
                streams: gpu.streams,
                drafter,
                mtp: spec.mtp,
                draft: spec.draft,
                draft_weights: spec.draft_weights,
                draft_shortlist: spec.draft_shortlist,
                draft_context_rows: spec.draft_context_rows,
                fallback: spec.fallback,
                spec_tree: spec.spec_tree,
                prefix_entries,
                prefix_ttl: Duration::from_secs(self.prefix_cache_ttl),
                host_cache: self.host_cache,
                host_cache_replicas: 1,
                cache_dir: self.cache_dir,
                disk_cache: self.disk_cache as u64,
                disk_cache_ttl: Duration::from_secs(self.disk_cache_ttl),
                prefill_attention: formats.prefill_attention,
                prefill_dense: formats.prefill_dense,
                expert_activations: formats.expert_activations,
                nvfp4_scales: formats.nvfp4_scales,
                mxfp8_experts: formats.mxfp8_experts,
                offload_experts: formats.offload_experts,
                offload_experts_mode: if formats.cpu_offload_experts {
                    "cpu-avx512".to_owned()
                } else {
                    formats.offload_experts_mode
                },
                offload_cpu_layers: formats.offload_cpu_layers,
                offload_cpu_slots: formats.offload_cpu_slots,
                ple_residency: formats.ple,
                greedy: spec.greedy,
                decode_floor: gpu.decode_floor,
                piggyback_budget: gpu.piggyback_budget.filter(|&budget| budget > 0),
                vision: self.vision.then_some(engine::VisionOptions {
                    max_pixels: self.max_image_pixels,
                }),
                accept_margin: spec.accept_margin,
                spec_beta: spec.spec_beta,
                draft_temp_scale: spec.draft_temp_scale,
                group_by_confidence: spec.group_by_confidence,
                moe_top_k: self.moe_top_k,
                moe_min_k,
                moe_prune: self.moe_prune,
                gpu_index: gpu.gpu,
                devices: gpu.devices,
                parallel: gpu.parallel,
                pp_peers: gpu.pp_peers,
                pp_compress: gpu.pp_compress.to_wire_format(),
                pp_transport: gpu.pp_transport.to_rdma_transport(),
                layer_split: crate::plan::placement::parse_layer_split_arg(
                    gpu.layer_split.as_deref(),
                )?,
                cpu_ram_bytes: crate::plan::placement::parse_cpu_ram_arg(&gpu.cpu_ram)?,
                peer_specs: gpu.peer_specs,
                spec_mode: gpu.spec,
                dfly2: gpu.dfly2,
                hybrid_vram_gb: gpu.hybrid_vram_gb,
                auto_weights,
                weights_explicit,
                abliterate: self.abliterate,
                abliterate_scale: self.abliterate_scale,
                lora: self.lora,
                lora_scale: self.lora_scale,
                thinking_answer_reserve: server.thinking_answer_reserve,
                think_ids: None,
            },
            max_images: self.max_images,
            max_video_frames: self.max_video_frames,
            max_video_pixels: self.max_video_pixels,
            model_dir,
            kernels: self.kernels,
            address,
            name: server.name,
            drain_timeout: Duration::from_secs(server.drain_timeout),
            keepalive_after: Duration::from_secs(server.keepalive_after),
            cors_origins: server.cors_origin,
            default_max_tokens,
            default_thinking,
        })
    }
}

#[derive(Clone)]
struct Widths(Vec<usize>);

impl std::str::FromStr for Widths {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        let widths = value
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()
            .context("expected comma-separated widths")?;
        memory::validate_verify_widths(&widths)?;
        Ok(Self(widths))
    }
}

/// Parses a GiB argument into bytes. A zero limit is only valid for margin and host cache.
fn gib_bytes<const ALLOW_ZERO: bool>(value: &str) -> anyhow::Result<usize> {
    let bytes = memory::parse_gib(value)?;
    ensure!(ALLOW_ZERO || bytes > 0, "expected at least one byte");
    Ok(bytes)
}

fn draft_rows<const CONTEXT: bool>(value: &str) -> anyhow::Result<usize> {
    let rows: usize = value.parse().context("expected a row count")?;
    let range = if CONTEXT {
        0..=memory::SHORTLIST_CONTEXT_ROWS
    } else {
        DRAFT_HEAD_BUCKET..=memory::SHORTLIST_ROWS
    };
    ensure!(
        range.contains(&rows) && rows.is_multiple_of(DRAFT_HEAD_BUCKET),
        "expected a multiple of {DRAFT_HEAD_BUCKET} in {range:?}"
    );
    Ok(rows)
}

fn decode_floor(value: &str) -> anyhow::Result<f64> {
    let rate = value.parse()?;
    ensure!(rate >= 0.0, "expected 0 or more tokens per second");
    Ok(rate)
}

fn accept_margin(value: &str) -> anyhow::Result<f32> {
    let margin: f32 = value.parse()?;
    ensure!(
        margin.is_finite() && margin >= 0.0,
        "expected a finite non-negative logit margin"
    );
    Ok(margin)
}

fn spec_beta(value: &str) -> anyhow::Result<f32> {
    let beta: f32 = value.parse()?;
    ensure!(
        beta > 0.0 && beta <= 1.0,
        "expected a number greater than 0 and at most 1"
    );
    Ok(beta)
}

fn draft_temp_scale(value: &str) -> anyhow::Result<f32> {
    let scale: f32 = value.parse()?;
    ensure!(
        scale.is_finite() && scale > 0.0,
        "expected a finite positive scale"
    );
    Ok(scale)
}

fn parse_lora_spec(value: &str) -> Result<siphon_runtime::lora::LoraSpec, String> {
    siphon_runtime::lora::LoraSpec::parse(value).map_err(|e| e.to_string())
}

fn moe_prune(value: &str) -> anyhow::Result<f32> {
    let fraction = value.parse()?;
    ensure!(
        (0.0..=1.0).contains(&fraction),
        "expected a fraction between 0 and 1"
    );
    Ok(fraction)
}

fn hybrid_vram_gb_arg(value: &str) -> anyhow::Result<f64> {
    let gb: f64 = value.parse()?;
    ensure!(
        gb.is_finite() && gb >= 0.0,
        "expected a finite non-negative GiB budget"
    );
    Ok(gb)
}

fn spec_mode_arg(value: &str) -> anyhow::Result<String> {
    let lower = value.trim().to_ascii_lowercase();
    let mut parts = lower.split(':');
    let base = parts.next().unwrap_or("");
    ensure!(
        matches!(
            base,
            "auto"
                | "none"
                | "dspark"
                | "dspark-tree"
                | "dspark+lookup"
                | "dspark-tree+lookup"
                | "dfly2"
                | "dfly2+lookup"
                | "dflash2"
                | "lookup"
        ),
        "unsupported --spec mode `{base}` (expected auto, none, dspark, dspark-tree, dspark+lookup, dspark-tree+lookup, dfly2, dfly2+lookup, dflash2, or lookup)"
    );
    for suffix in parts {
        if suffix == "relaxed"
            || matches!(
                suffix,
                "pipespec"
                    | "pipespec=1"
                    | "pipespec=on"
                    | "pipespec=true"
                    | "nopipespec"
                    | "pipespec=0"
                    | "pipespec=off"
                    | "pipespec=false"
            )
        {
            continue;
        }
        if let Some(alpha_raw) = suffix.strip_prefix("relaxed=") {
            let alpha: f32 = alpha_raw
                .parse()
                .with_context(|| format!("invalid relaxed alpha `{alpha_raw}` in `{value}`"))?;
            ensure!(
                (0.0..=1.0).contains(&alpha),
                "relaxed alpha must be in [0.0, 1.0], got {alpha}"
            );
            continue;
        }
        anyhow::bail!("unsupported --spec suffix `:{suffix}` in `{value}`");
    }
    Ok(lower)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn try_parse_from<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<Args, clap::Error> {
        parse_on(Backend::Cuda, args)
    }

    fn parse_on<'a>(
        backend: Backend,
        args: impl IntoIterator<Item = &'a str>,
    ) -> Result<Args, clap::Error> {
        let mut root = Command::new("siphon").subcommand(crate::serve::command());
        let mut matches =
            root.try_get_matches_from_mut(["siphon", "serve"].into_iter().chain(args))?;
        let (_, matches) = matches
            .remove_subcommand()
            .expect("server subcommand was provided");
        let command = root
            .find_subcommand_mut("serve")
            .expect("server subcommand was defined");
        Args::parse(command, &matches, Some(backend))
    }

    #[test]
    fn cuda_backend_rejected_when_no_native_backend() {
        let mut command = crate::command();
        let matches = command
            .try_get_matches_from_mut(["siphon", "serve", "model", "--backend", "cuda"])
            .expect("argument parsing failed");
        let matches = matches
            .subcommand_matches("serve")
            .expect("serve subcommand missing");
        let mut command = command
            .find_subcommand("serve")
            .cloned()
            .expect("serve subcommand was defined");
        let Err(error) = Args::parse(&mut command, matches, None) else {
            panic!("CUDA backend accepted without native platform support");
        };
        assert!(
            error.to_string().contains("CUDA backend requires Linux"),
            "{error}"
        );
    }

    #[test]
    fn cpu_backend_and_device_alias_work_with_or_without_native_gpu() {
        let mut command = crate::command();
        // Omitting --backend falls back to CPU when no native GPU backend is compiled.
        let matches = command
            .try_get_matches_from_mut(["siphon", "serve", "model"])
            .expect("argument parsing failed");
        let serve_m = matches
            .subcommand_matches("serve")
            .expect("serve subcommand missing");
        let mut serve_cmd = command
            .find_subcommand("serve")
            .cloned()
            .expect("serve subcommand defined");
        let fallback = Args::parse(&mut serve_cmd, serve_m, None).expect("CPU fallback");
        assert_eq!(fallback.backend, Backend::Cpu);
        assert_eq!(fallback.engine.backend, siphon::BackendKind::Cpu);

        // Explicit --backend cpu and --device cpu both work on GPU hosts too.
        let explicit = try_parse_from(["model", "--backend", "cpu"]).expect("--backend cpu");
        assert_eq!(explicit.backend, Backend::Cpu);
        assert_eq!(explicit.engine.backend, siphon::BackendKind::Cpu);

        let via_device = try_parse_from(["model", "--device", "cpu"]).expect("--device cpu");
        assert_eq!(via_device.backend, Backend::Cpu);
        assert_eq!(via_device.engine.backend, siphon::BackendKind::Cpu);
    }

    #[test]
    fn vulkan_backend_parses_when_enabled_or_reports_feature_requirement() {
        let res = try_parse_from(["model", "--backend", "vulkan"]);
        #[cfg(feature = "vulkan")]
        {
            let parsed = res.expect("--backend vulkan with feature enabled");
            assert_eq!(parsed.backend, Backend::Vulkan);
            assert_eq!(parsed.engine.backend, siphon::BackendKind::Vulkan);
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let Err(err) = res else {
                panic!("--backend vulkan should fail clearly when compiled without feature");
            };
            assert!(err.to_string().contains("--features vulkan"), "{err}");
        }
    }

    #[test]
    fn piggyback_budget_controls_whether_piggybacking_is_enabled() {
        let cases: &[(&[&str], Option<usize>)] = &[
            (&[], None),
            (&["--piggyback-budget", "512"], Some(512)),
            (&["--piggyback-budget", "0"], None),
            (
                &["--piggyback-budget", "512", "--piggyback-budget", "0"],
                None,
            ),
        ];
        for &(flags, expected) in cases {
            let args = try_parse_from(["model"].into_iter().chain(flags.iter().copied()))
                .unwrap_or_else(|err| panic!("could not parse {flags:?}: {err}"));
            assert_eq!(args.engine.piggyback_budget, expected, "flags {flags:?}");
        }
    }

    #[test]
    fn cache_entries_follow_the_last_stream_count() {
        let args = try_parse_from(["--streams", "2", "model", "--streams", "8"])
            .unwrap_or_else(|err| panic!("could not parse repeated stream counts: {err}"));
        assert_eq!(args.engine.streams, 8);
        assert_eq!(args.engine.prefix_entries, 8);
    }

    #[test]
    fn invalid_verify_widths_are_rejected_during_parsing() {
        for widths in ["99", "1", "4,2", "2,2", "0,2"] {
            let Err(error) = try_parse_from(["model", "--widths", widths]) else {
                panic!("invalid verify widths {widths:?} parsed successfully");
            };
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
            assert!(error.to_string().contains("--widths"));
        }
        let args = try_parse_from(["model", "--widths", "2,4,8"])
            .unwrap_or_else(|error| panic!("valid verify widths were rejected: {error}"));
        assert_eq!(args.engine.widths, [2, 4, 8]);
    }

    #[test]
    fn incompatible_sampling_flags_get_a_usage_error() {
        let result = try_parse_from(["model", "--accept-margin", "0.1", "--spec-beta", "1"]);
        let Err(error) = result else {
            panic!("positive --accept-margin parsed with --spec-beta");
        };
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
        let message = error.to_string();
        assert!(
            message.contains("--accept-margin and --spec-beta"),
            "{message}"
        );
        assert!(message.contains("Usage: siphon serve"), "{message}");
    }

    #[test]
    fn qwen4_serve_flags_parse_cleanly() {
        let args = try_parse_from([
            "model",
            "--weights",
            "nvfp4",
            "--kv",
            "fp8-host",
            "--gdn-state",
            "bf16",
            "--lm-head",
            "nvfp4",
            "--streams",
            "128",
        ])
        .unwrap_or_else(|error| panic!("Qwen4 serve flags were rejected: {error}"));
        assert!(!args.engine.fp8_weights);
        assert!(args.engine.nvfp4_weights);
        assert!(!args.engine.nvfp4_weights_all);
        assert_eq!(args.engine.kv, "fp8-host");
        assert_eq!(args.engine.gdn_state, "bf16");
        assert_eq!(args.engine.lm_head.as_deref(), Some("nvfp4"));
        assert_eq!(args.engine.streams, 128);
    }

    #[test]
    fn qwen4_offload_and_nvfp4_host_serve_flags_parse_cleanly() {
        let args = try_parse_from([
            "model",
            "--weights",
            "nvfp4",
            "--kv",
            "nvfp4-host",
            "--ple",
            "mmap",
            "--offload-experts",
            "8",
        ])
        .unwrap_or_else(|error| panic!("Qwen4 offload serve flags were rejected: {error}"));
        assert_eq!(args.engine.kv, "nvfp4-host");
        assert_eq!(args.engine.ple_residency, "mmap");
        assert_eq!(args.engine.offload_experts, 8);
        assert_eq!(args.engine.offload_experts_mode, "gpu-uva");

        let cpu_args = try_parse_from(["model", "--offload-experts", "8", "--cpu-offload-experts"])
            .unwrap_or_else(|error| panic!("--cpu-offload-experts serve flag rejected: {error}"));
        assert_eq!(cpu_args.engine.offload_experts, 8);
        assert_eq!(cpu_args.engine.offload_experts_mode, "cpu-avx512");

        let simd_args = try_parse_from([
            "model",
            "--offload-experts",
            "8",
            "--offload-experts-mode",
            "cpu-simd",
        ])
        .unwrap_or_else(|error| panic!("cpu-simd serve flag rejected: {error}"));
        assert_eq!(simd_args.engine.offload_experts, 8);
        assert_eq!(simd_args.engine.offload_experts_mode, "cpu-simd");

        let hybrid_args = try_parse_from([
            "model",
            "--offload-experts",
            "22",
            "--offload-experts-mode",
            "hybrid",
            "--offload-cpu-layers",
            "14",
            "--offload-cpu-slots",
            "5",
        ])
        .unwrap_or_else(|error| panic!("hybrid serve flags rejected: {error}"));
        assert_eq!(hybrid_args.engine.offload_experts, 22);
        assert_eq!(hybrid_args.engine.offload_experts_mode, "hybrid");
        assert_eq!(hybrid_args.engine.offload_cpu_layers, Some(14));
        assert_eq!(hybrid_args.engine.offload_cpu_slots, Some(5));
    }

    #[test]
    fn serving_presets_apply_defaults_and_honor_explicit_overrides() {
        let balanced = try_parse_from(["model", "--preset", "balanced"]).expect("balanced preset");
        assert_eq!(balanced.engine.streams, 8);
        assert_eq!(balanced.engine.queue, 16);
        assert!(balanced.engine.auto_weights);
        assert_eq!(balanced.engine.kv, "auto");
        assert_eq!(balanced.default_max_tokens, Some(65_536));

        let throughput =
            try_parse_from(["model", "--preset", "throughput"]).expect("throughput preset");
        assert_eq!(throughput.engine.streams, 32);
        assert_eq!(throughput.engine.queue, 64);
        assert!(throughput.engine.auto_weights);
        assert_eq!(throughput.engine.kv, "auto");
        assert_eq!(throughput.default_max_tokens, Some(65_536));

        let latency = try_parse_from(["model", "--preset", "latency"]).expect("latency preset");
        assert_eq!(latency.engine.streams, 1);
        assert_eq!(latency.engine.kv, "fp8");
        assert_eq!(latency.default_max_tokens, Some(65_536));

        let overridden = try_parse_from([
            "model",
            "--preset",
            "balanced",
            "--streams",
            "4",
            "--gpu",
            "1",
            "--default-max-tokens",
            "0",
            "--default-reasoning-effort",
            "low",
            "--cors-origin",
            "http://localhost:3000,https://app.example.com",
        ])
        .expect("preset with overrides");
        assert_eq!(overridden.engine.streams, 4);
        assert_eq!(overridden.engine.gpu_index, 1);
        assert_eq!(overridden.default_max_tokens, None);
        assert_eq!(
            overridden.default_thinking,
            crate::serve::chat::Thinking::Effort(0.2)
        );
        assert_eq!(
            overridden.cors_origins,
            vec!["http://localhost:3000", "https://app.example.com"]
        );

        // Low-VRAM preset switches dense weights to FP8 when --vision is enabled so visual
        // outliers stay accurate, while explicit --weights nvfp4 still overrides.
        let low_text = try_parse_from(["model", "--preset", "low-vram"]).expect("low-vram text");
        assert!(low_text.engine.nvfp4_weights);
        assert_eq!(low_text.default_max_tokens, Some(16_384));
        let low_vis = try_parse_from([
            "model",
            "--preset",
            "low-vram",
            "--vision",
            "--max-video-frames",
            "96",
            "--max-video-pixels",
            "131072",
        ])
        .expect("low-vram vision");
        assert!(low_vis.engine.fp8_weights);
        assert!(!low_vis.engine.nvfp4_weights);
        assert_eq!(low_vis.max_video_frames, 96);
        assert_eq!(low_vis.max_video_pixels, 131_072);

        let low_vis_override = try_parse_from([
            "model",
            "--preset",
            "low-vram",
            "--vision",
            "--weights",
            "nvfp4",
        ])
        .expect("low-vram vision explicit nvfp4");
        assert!(low_vis_override.engine.nvfp4_weights);
    }

    #[test]
    fn multi_device_dp_pp_tp_serve_flags_parse_cleanly() {
        let dp = try_parse_from(["model", "--devices", "0,1", "--parallel", "dp"])
            .expect("multi-GPU DP flags");
        assert_eq!(dp.engine.devices, vec![0, 1]);
        assert_eq!(dp.engine.parallel, engine::ParallelMode::DataParallel);
        assert_eq!(dp.engine.pp_peers, Vec::<String>::new());
        assert_eq!(
            dp.engine.pp_compress,
            siphon_runtime::ActivationWireFormat::Bf16
        );
        assert_eq!(dp.engine.pp_transport, siphon_runtime::RdmaTransport::Auto);
        assert_eq!(dp.engine.layer_split, Vec::<usize>::new());

        let pp = try_parse_from([
            "model",
            "--devices",
            "0",
            "--parallel",
            "pp",
            "--pp-peers",
            "10.0.0.2:9001,10.0.0.3:9002",
            "--pp-compress",
            "fp8",
            "--pp-transport",
            "rdma",
            "--layer-split",
            "16,18,18",
        ])
        .expect("PP serve flags");
        assert_eq!(pp.engine.devices, vec![0]);
        assert_eq!(pp.engine.parallel, engine::ParallelMode::PipelineParallel);
        assert_eq!(pp.engine.pp_peers, vec!["10.0.0.2:9001", "10.0.0.3:9002"]);
        assert_eq!(
            pp.engine.pp_compress,
            siphon_runtime::ActivationWireFormat::Fp8E4m3
        );
        assert_eq!(pp.engine.pp_transport, siphon_runtime::RdmaTransport::Rdma);
        assert_eq!(pp.engine.layer_split, vec![16, 18, 18]);

        let pp_tcp =
            try_parse_from(["model", "--pp-transport", "tcp"]).expect("serve --pp-transport tcp");
        assert_eq!(
            pp_tcp.engine.pp_transport,
            siphon_runtime::RdmaTransport::Tcp
        );

        let tp = try_parse_from(["model", "--devices", "0,1", "--parallel", "tp"])
            .expect("TP serve flags");
        assert_eq!(tp.engine.parallel, engine::ParallelMode::TensorParallel);

        let auto_split = try_parse_from([
            "model",
            "--devices",
            "0,1",
            "--parallel",
            "auto",
            "--layer-split",
            "auto",
            "--cpu-ram",
            "64G",
            "--spec",
            "dfly2+lookup",
            "--dfly2",
            "/tmp/dfly2",
        ])
        .expect("serve auto-split + cpu-ram + spec + dfly2 flags");
        assert_eq!(auto_split.engine.layer_split, Vec::<usize>::new());
        assert_eq!(auto_split.engine.cpu_ram_bytes, 64 * 1024 * 1024 * 1024);
        assert_eq!(auto_split.engine.spec_mode, "dfly2+lookup");
        assert_eq!(auto_split.engine.dfly2, Some(PathBuf::from("/tmp/dfly2")));
    }

    #[test]
    fn dsv41_serve_flags_parse_cleanly() {
        let defaults = try_parse_from(["model"]).expect("default dsv41 flags");
        assert!(!defaults.engine.kv_explicit);
        assert_eq!(defaults.engine.spec_mode, "auto");
        assert_eq!(defaults.engine.hybrid_vram_gb, None);

        let full = try_parse_from([
            "model",
            "--kv",
            "nvfp4",
            "--spec",
            "dspark-tree:relaxed=0.6",
            "--lm-head",
            "int8",
            "--context",
            "65536",
            "--hybrid-vram-gb",
            "17.5",
            "--default-reasoning-effort",
            "off",
        ])
        .expect("full dsv41 flags");
        assert!(full.engine.kv_explicit);
        assert_eq!(full.engine.kv, "nvfp4");
        assert_eq!(full.engine.spec_mode, "dspark-tree:relaxed=0.6");
        assert_eq!(full.engine.lm_head.as_deref(), Some("int8"));
        assert_eq!(full.engine.capacity, Some(65_536));
        assert_eq!(full.engine.hybrid_vram_gb, Some(17.5));
        assert_eq!(full.default_thinking, crate::serve::chat::Thinking::Off);

        assert!(try_parse_from(["model", "--spec", "dspark:relaxed=2.0"]).is_err());
        assert!(try_parse_from(["model", "--hybrid-vram-gb", "-1"]).is_err());
    }
}
