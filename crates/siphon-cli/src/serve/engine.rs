//! The GPU side: one thread owns the model and the draft and runs requests in arrival
//! order from a bounded queue.
//!
//! A request that arrives at an idle server runs alone with speculation in slot 0.
//! With `streams` above 1, a request that arrives meanwhile stops the speculation after its
//! round, and from then on every request runs batched plain decode in its own slot, up to
//! `streams` at once, until the server is idle again. A new request's prompt prefills in
//! chunks between the batch's steps, with enough steps after each chunk to keep every
//! decoding request at `Options::decode_floor` tokens per second. Batched steps and speculation give each sequence the
//! same tokens, so a request's output does not depend on what else runs (see
//! `docs/batching.md`).
//!
//! The jobs of one submission share a prompt: an HTTP request with `n` choices submits `n`
//! jobs that differ only in their sampling seeds. When one of them finishes its prefill in
//! a batch, the engine copies that slot's state into the slots of the siblings that have
//! not started prefilling (`Model::move_slot`) and draws each sibling's first token from
//! the same logits with its own sampling (`Model::redraw_slot`). Each copy then decodes as
//! if it had prefilled the prompt itself.
//!
//! Every request prefills through the speculator's prefix cache, which keeps one entry per
//! slot: a prompt's state one token before its end. A request whose prompt
//! starts with an entry's tokens takes that entry's slot and prefills only the rest. A
//! batched request otherwise takes a slot without an entry, else the least recently used
//! one (`Speculator::claim_slot`). A request that runs alone speculates in slot 0, and an
//! entry it hits moves there (`Speculator::prefill_cached`), when the entry holds the
//! draft's state too. An entry saved by a batched prefill does not, so a request that hits
//! one alone runs as a batch of one from the entry's slot, and returns to speculation as a
//! request left alone by a batch does: by rebuilding the draft's state when enough tokens
//! remain (`speculate_again`).
//!
//! Each request picks its tokens greedily or by sampling with its own [`Sampling`]. A
//! sampled token depends only on the logits, the request's seed and the token's position
//! (see `siphon_runtime::ops::sample`), and speculation keeps a draft only when it equals the
//! token the target samples at that position. So sampling keeps the batching property: a
//! request with a seed gets the same tokens alone or in a batch.

use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
};

use tokio::sync::mpsc::UnboundedSender;

use crate::serve::{
    metrics::SchedulerMetrics,
    vision::{ImageStats, Images},
};

/// Why a job that a drain gave up on failed.
const CANCELLED: &str = "the server stopped before the request finished";

/// What a request asks the engine for.
pub struct Job {
    pub prompt: Vec<u32>,
    /// The prompt's images, in prompt order.
    pub images: Images,
    /// The prompt's prefix cache key ([`siphon_runtime::spec::Prompt`]) when it has images;
    /// a prompt without them is its own key.
    key: Option<Vec<u32>>,
    /// Tokens to generate at most, the stop token excluded.
    pub max_tokens: usize,
    /// vLLM's `ignore_eos`: generate `max_tokens` tokens, passing the model's end tokens
    /// on as output.
    pub ignore_eos: bool,
    pub sampling: Sampling,
    pub events: UnboundedSender<Event>,
    /// The request's id and the response's id, for the job's log lines.
    pub label: Arc<str>,
    /// The request's log line, which takes the engine's summary of the job while the
    /// request runs.
    pub log: std::sync::Weak<crate::serve::log::RequestLog>,
    /// The submission the job came in: jobs of one submission share their prompt.
    group: u64,
    /// The job's place in the engine's [`Load`], from [`Engine::submit`].
    ticket: Option<Ticket>,
    /// The engine's drain state, from [`Engine::submit`].
    control: Option<Arc<Control>>,
    /// When the job was made, for the queue's order.
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "only the CUDA engine runs jobs")
    )]
    queued: std::time::Instant,
}

impl Job {
    #[must_use]
    pub fn new(
        prompt: Vec<u32>,
        max_tokens: usize,
        ignore_eos: bool,
        sampling: Sampling,
        events: UnboundedSender<Event>,
        label: Arc<str>,
    ) -> Self {
        Self {
            prompt,
            images: Images::from([]),
            key: None,
            max_tokens,
            ignore_eos,
            sampling,
            events,
            label,
            log: std::sync::Weak::new(),
            group: 0,
            ticket: None,
            control: None,
            queued: std::time::Instant::now(),
        }
    }

    /// The job with the prompt's `images` and its prefix cache `key`.
    #[must_use]
    pub fn with_images(self, images: Images, key: Option<Vec<u32>>) -> Self {
        Self {
            images,
            key,
            ..self
        }
    }

    /// The job with the request's log line `log`.
    #[must_use]
    pub fn with_log(self, log: std::sync::Weak<crate::serve::log::RequestLog>) -> Self {
        Self { log, ..self }
    }

    /// The key the prefix cache matches the prompt by.
    fn key(&self) -> &[u32] {
        self.key.as_deref().unwrap_or(&self.prompt)
    }

    /// Whether a drain gave up on the job ([`Engine::cancel`]).
    #[cfg_attr(
        not(any(
            target_os = "linux",
            target_os = "windows",
            all(target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "only GPU backends run jobs")
    )]
    fn cancelled(&self) -> bool {
        self.control
            .as_ref()
            .is_some_and(|c| c.cancel.load(Ordering::Relaxed))
    }

    /// Counts the job as running rather than waiting.
    #[cfg_attr(
        not(any(
            target_os = "linux",
            target_os = "windows",
            all(target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "only GPU backends run jobs")
    )]
    fn start(&mut self) {
        if let Some(ticket) = &mut self.ticket {
            ticket.start();
        }
    }
}

/// Jobs that wait for the engine and jobs it runs, counted across threads so that a
/// submission of several jobs fits whole or not at all.
#[derive(Debug, Default)]
struct Load(Mutex<Counts>);

#[derive(Debug, Default)]
struct Counts {
    waiting: usize,
    running: usize,
}

impl Load {
    fn counts(&self) -> MutexGuard<'_, Counts> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts `n` more waiting jobs if they fit: at most `queue` may wait beyond the
    /// `streams` that run.
    fn reserve(&self, n: usize, queue: usize, streams: usize) -> bool {
        let mut counts = self.counts();
        let idle = streams.saturating_sub(counts.running);
        let fits = counts.waiting + n <= queue + idle;
        if fits {
            counts.waiting += n;
        }
        fits
    }
}

/// What a drain tells the engine thread, set from the HTTP side.
#[derive(Debug, Default)]
struct Control {
    metrics: Arc<SchedulerMetrics>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    kv_pool: std::sync::OnceLock<siphon_runtime::vmm::PagePoolUsage>,
    /// New jobs are refused ([`Engine::drain`]).
    draining: AtomicBool,
    /// The jobs left end now, with an error ([`Engine::cancel`]).
    cancel: AtomicBool,
    /// Where the engine thread reports once it has stopped ([`Engine::stop`]); it stops
    /// when this is set and no job is left.
    stopped: Mutex<Option<mpsc::Sender<String>>>,
    /// Optional multi-GPU data-parallel router (`None` for all single-device engines).
    dp: Option<Arc<dp::DpRouter>>,
}

/// One job's count in a [`Load`]: waiting until [`Ticket::start`], then running until
/// dropped.
#[derive(Debug)]
struct Ticket {
    load: Arc<Load>,
    running: bool,
}

impl Ticket {
    fn new(load: &Arc<Load>) -> Self {
        Self {
            load: Arc::clone(load),
            running: false,
        }
    }

    fn start(&mut self) {
        if !self.running {
            self.running = true;
            let mut counts = self.load.counts();
            counts.waiting -= 1;
            counts.running += 1;
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut counts = self.load.counts();
        if self.running {
            counts.running -= 1;
        } else {
            counts.waiting -= 1;
        }
    }
}

/// How a request picks its tokens (shared across backends via [`siphon::SamplingParams`]).
pub use siphon::SamplingParams as Sampling;

/// Why generation ended.
#[cfg_attr(
    not(any(
        target_os = "linux",
        target_os = "windows",
        all(target_os = "macos", target_arch = "aarch64"),
        test
    )),
    expect(dead_code, reason = "only GPU backends and tests emit finishes")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn.
    Stop,
    /// The request's token limit.
    Length,
}

/// Inline capacity for small token events: covers every single-token batched decode step
/// and every speculation verify round (`VERIFY_ROWS + 1 = 9`) without heap allocation.
pub const SMALL_TOKENS_CAP: usize = 9;

/// What the engine reports for a job, in order: `Started`, `Cached` at most once, `Tokens`
/// or `SmallTokens` any number of times, each after a `Round` when a speculation round
/// delivered them, then `Done` or `Failed`. A job whose client left while it waited gets
/// none.
#[cfg_attr(
    not(any(
        target_os = "linux",
        target_os = "windows",
        all(target_os = "macos", target_arch = "aarch64"),
        test
    )),
    expect(dead_code, reason = "only GPU backends and tests emit events")
)]
#[derive(Debug)]
pub enum Event {
    /// The engine took the job from its queue.
    Started,
    /// Prompt tokens whose state came from the prefix cache.
    Cached(usize),
    /// The next `Tokens` come from one speculation round, or from a plain step under
    /// `--fallback`.
    Round,
    /// Inline small token batch (`1..=SMALL_TOKENS_CAP`), avoiding per-step heap
    /// allocation on the GPU engine thread.
    SmallTokens([u32; SMALL_TOKENS_CAP], u8),
    Tokens(Vec<u32>),
    /// The vision tower's work on the prompt's images, after the prefill of a prompt with
    /// any, before the first tokens.
    Images(ImageStats),
    Done(Finish),
    Failed(String),
}

impl Event {
    /// Builds a token event from `ids`, keeping up to [`SMALL_TOKENS_CAP`] tokens inline
    /// with zero heap allocation.
    #[cfg_attr(
        not(any(
            target_os = "linux",
            target_os = "windows",
            all(target_os = "macos", target_arch = "aarch64"),
            test
        )),
        expect(dead_code, reason = "only GPU backends and tests emit token events")
    )]
    #[must_use]
    pub fn from_tokens(ids: &[u32]) -> Self {
        if ids.len() <= SMALL_TOKENS_CAP {
            let mut buf = [0u32; SMALL_TOKENS_CAP];
            buf[..ids.len()].copy_from_slice(ids);
            Self::SmallTokens(buf, ids.len() as u8)
        } else {
            Self::Tokens(ids.to_vec())
        }
    }
}

/// Whether the concatenation `first ++ second` starts with `prefix`, without allocating.
#[cfg_attr(
    all(not(any(target_os = "linux", target_os = "windows")), not(test)),
    expect(dead_code, reason = "used by the CUDA engine and tests")
)]
pub(crate) fn starts_with_chained(first: &[u32], second: &[u32], prefix: &[u32]) -> bool {
    if prefix.len() > first.len() + second.len() {
        return false;
    }
    let split = prefix.len().min(first.len());
    first[..split] == prefix[..split] && second[..prefix.len() - split] == prefix[split..]
}

/// Multi-device parallelism strategy for `siphon serve --parallel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ParallelMode {
    /// Automatically choose DP for multi-GPU `--devices`, or PP when `--pp-peers` is set.
    #[default]
    Auto,
    /// Data parallelism: one full model replica per GPU with prefix-cache-aware routing.
    #[value(name = "dp")]
    DataParallel,
    /// Pipeline parallelism: contiguous layer stages across local devices and/or remote TCP peers.
    #[value(name = "pp")]
    PipelineParallel,
    /// Tensor parallelism: intra-layer sharding across local GPUs.
    #[value(name = "tp")]
    TensorParallel,
}

/// How to load the model.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent switches from the command line"
)]
#[derive(Clone, Debug)]
pub struct Options {
    pub model_dir: PathBuf,
    /// Execution backend selected via `--backend`.
    pub backend: siphon::BackendKind,
    /// Positions of the KV cache pool, which every running request shares and one request
    /// may fill: prompts and generated tokens. `None` takes
    /// the most that fit the memory budget.
    pub capacity: Option<usize>,
    /// Bytes of GPU memory the plan may use, the CUDA context included.
    pub memory: Option<usize>,
    /// Free bytes the plan leaves unclaimed; `None` leaves `memory::DEFAULT_MARGIN`.
    pub margin: Option<usize>,
    /// Rows of each prefill chunk; `None` runs `DEFAULT_PREFILL_CHUNK`.
    pub prefill_chunk: Option<usize>,
    pub fp8_weights: bool,
    /// Quantize dense projections to per-row symmetric INT8 (`Qwen4DensePrecision::Int8All`, Qwen 4 only).
    pub int8_weights: bool,
    /// Quantize dense projections to NVFP4 (`Qwen4DensePrecision::Nvfp4`, Qwen 4 only).
    pub nvfp4_weights: bool,
    /// Quantize all dense projections including HC/QSA to NVFP4 (`Qwen4DensePrecision::Nvfp4All`, Qwen 4 only).
    pub nvfp4_weights_all: bool,
    /// GDN recurrent state precision (`fp16`, `bf16`, `fp8`, or `f32`, Qwen 4 only).
    pub gdn_state: String,
    /// QSA compressed indexer key format (`bf16` or `fp8`, Qwen 4 only).
    pub indexer: String,
    /// Format of the attention output projection decode reads under `--weights fp8`:
    /// `bf16` (default), `fp8` (per-row E4M3), or `mxfp8` (per-32 UE8M0 block-scaled E4M3).
    pub output_projection: siphon::OutputProjection,
    /// Optional override for the LM head's weight format (`bf16`, `fp8`, or `nvfp4`).
    pub lm_head: Option<String>,
    /// The global KV cache format, as `KvFormat` parses it.
    pub kv: String,
    /// Whether `--kv` was explicitly passed on the CLI / env (lets architectures such as
    /// DeepSeek-V4.1 default to `nvfp4` while still honoring explicit `--kv fp8` / `--kv bf16`).
    pub kv_explicit: bool,
    /// Mistral 5 routed MoE expert format (`mxfp4`, `absvq256`, or `absvq4096`).
    pub experts: String,
    /// Verify widths the adaptive policy chooses among.
    pub widths: Vec<usize>,
    /// Jobs that wait while `streams` run.
    pub queue: usize,
    /// Requests that run at once, each in its own sequence slot, 1 to 32.
    pub streams: usize,
    /// A DFlash draft's export directory, in place of the bundled draft.
    pub drafter: Option<PathBuf>,
    /// Optional external checkpoint directory providing Qwen 4 `mtp.*` weights.
    pub mtp: Option<PathBuf>,
    /// The draft's approximations, as `DraftOptions::parse` takes them.
    pub draft: String,
    /// Draft weight override (`auto|bf16|fp8|nvfp4|nvfp4-backbone`).
    pub draft_weights: String,
    /// Optional shortlist ranked-token budget (`--draft-shortlist`).
    pub draft_shortlist: Option<usize>,
    /// Optional shortlist context-token budget (`--draft-context-rows`).
    pub draft_context_rows: Option<usize>,
    /// Whether the speculator falls back to plain steps (`WidthPolicy::with_plain`).
    pub fallback: bool,
    /// Whether opt-in 2-branch speculative tree verification is enabled (`--spec-tree`).
    pub spec_tree: bool,
    /// Entries of the prefix cache, 1 to `streams`, or 0 for none.
    pub prefix_entries: usize,
    /// How long an unused prefix cache entry lives.
    pub prefix_ttl: std::time::Duration,
    /// Bytes of page-locked host memory for the prefix cache's host tier, 0 for none.
    pub host_cache: usize,
    /// Where the host tier's entries are saved after a drain and loaded at startup.
    pub cache_dir: Option<PathBuf>,
    /// Maximum bytes for an active L3 NVMe spillover tier in `cache_dir`, 0 for restart-only.
    pub disk_cache: u64,
    /// Maximum idle age in RAM before an evicted entry is dropped instead of spilled to disk.
    pub disk_cache_ttl: std::time::Duration,
    /// Prefill's global attention products over an FP8 cache, as `PrefillAttention`
    /// parses them.
    pub prefill_attention: String,
    /// Dense product precision in prefill and wide batched passes (`m >= 48`): `bf16` or
    /// `fp8`, as `Products` parses it.
    pub prefill_dense: String,
    /// Expert activation precision (`bf16`, `quantized`, or `fp8`), as `ExpertActivations`
    /// parses it.
    pub expert_activations: String,
    /// Storage format of NVFP4 expert block scales (`8bit` E4M3 or `4bit` per-row offsets).
    pub nvfp4_scales: siphon::Nvfp4ScaleFormat,
    /// Storage format of MXFP8 expert layers (`mxfp8` or load-time `nvfp4`).
    pub mxfp8_experts: siphon::Mxfp8ExpertFormat,
    /// Number of decoder layers whose MoE expert weights are offloaded to mapped host RAM.
    pub offload_experts: usize,
    /// Execution strategy for offloaded Qwen 4 routed experts (`gpu-uva`, `cpu-simd`, `cpu-avx512`,
    /// or `hybrid`).
    pub offload_experts_mode: String,
    /// Optional cap on how many offloaded layers use CPU-SIMD / dual-bus execution in `hybrid` mode.
    pub offload_cpu_layers: Option<usize>,
    /// Optional number of top-K routed experts per hybrid layer dispatched to host CPU SIMD.
    pub offload_cpu_slots: Option<usize>,
    /// Qwen 4 PLE n-gram table residency (`auto`, `pinned`, or `mmap`).
    pub ple_residency: String,
    /// Whether every request decodes greedily, whatever it asks.
    pub greedy: bool,
    /// Tokens per second that each decoding request gets at least while another prefills,
    /// with `streams` above 1. With 0, Inkling runs one batched step per prefill chunk and other
    /// models pause the replies until the prompt is done.
    pub decode_floor: f64,
    /// Max prefill tokens piggybacked onto one active decode/verify forward pass, or `None`
    /// when piggybacking is disabled.
    pub piggyback_budget: Option<usize>,
    /// The vision tower, with `--vision`.
    pub vision: Option<VisionOptions>,
    /// Opt-in logit margin for speculative acceptance (`0.0` for exact lossless acceptance).
    pub accept_margin: f32,
    /// Opt-in beta-relaxed / maximal-coupling rejection sampling parameter (`(0, 1]`).
    pub spec_beta: Option<f32>,
    /// Draft temperature scale `alpha = T_draft / T_target` for DFlash 2 (default `0.85`).
    pub draft_temp_scale: f32,
    /// Split mixed-confidence batched DFlash 2 rounds into high/low confidence micro-batches.
    pub group_by_confidence: bool,
    /// Maximum MoE experts per token (`1..=8`, `--moe-top-k`).
    pub moe_top_k: usize,
    /// Minimum MoE experts kept per token under threshold pruning (`1..=moe_top_k`,
    /// `--moe-min-k`).
    pub moe_min_k: usize,
    /// Probability share threshold for MoE expert pruning (`0.0..=1.0`, `--moe-prune`).
    pub moe_prune: f32,
    /// CUDA device ordinal (`--gpu`, default `0`).
    pub gpu_index: usize,
    /// Multi-GPU device ordinals (`--devices 0,1`, `SIPHON_DEVICES`). Empty uses `gpu_index`.
    pub devices: Vec<usize>,
    /// Multi-device parallelism strategy (`auto`, `dp`, `pp`, `tp`).
    pub parallel: ParallelMode,
    /// Remote `siphon worker` TCP addresses (`host:port`) for pipeline parallelism (`--pp-peers`).
    pub pp_peers: Vec<String>,
    /// Inter-stage activation wire format for pipeline parallelism (`--pp-compress`).
    pub pp_compress: siphon_runtime::ActivationWireFormat,
    /// Inter-stage transport protocol for remote `--pp-peers` (`--pp-transport`).
    pub pp_transport: siphon_runtime::RdmaTransport,
    /// Optional explicit per-stage layer counts for pipeline parallelism (`--layer-split`).
    pub layer_split: Vec<usize>,
    /// Opt-in Tier-2 host CPU RAM offload budget (`--cpu-ram`, `0` = disabled).
    pub cpu_ram_bytes: u64,
    /// Optional heterogeneous remote peer hardware specs for auto-split cluster planning.
    pub peer_specs: Vec<String>,
    /// Unified speculative decoding mode (`auto`, `none`, `dspark`, `dspark-tree`, `dspark+lookup`,
    /// `dfly2`, `dflash2`, `lookup`, `dfly2+lookup`, plus optional `:relaxed`).
    pub spec_mode: String,
    /// Optional external DFly-2 drafter directory (`--dfly2`).
    pub dfly2: Option<PathBuf>,
    /// Optional GPU VRAM budget in GiB for DeepSeek-V4.1 hybrid MoE expert LRU caches
    /// (`--hybrid-vram-gb`; `None` = auto-detect on CUDA, `Some(0.0)` = force full-VRAM).
    pub hybrid_vram_gb: Option<f64>,
    /// Auto-select weight precision from checkpoint metadata (`--weights auto` or `--preset`).
    pub auto_weights: bool,
    /// Optional runtime output-space directional ablation file (`--abliterate`, Qwen 4 only).
    pub abliterate: Option<PathBuf>,
    /// Scale multiplier for `--abliterate` (`--abliterate-scale`, default `1.0`).
    pub abliterate_scale: f32,
    /// Optional runtime HuggingFace PEFT LoRA adapter (`--lora <path>[:<scale>]`).
    pub lora: Option<siphon_runtime::lora::LoraSpec>,
    /// Scale multiplier for `--lora` (`--lora-scale`, default `1.0`).
    pub lora_scale: f32,
    /// Tokens reserved at the end of `max_tokens` for the final answer by force-closing an open
    /// `<think>` block (`--thinking-answer-reserve`, `0` disables).
    pub thinking_answer_reserve: usize,
    /// Optional `(think_start, think_end)` token ids populated from the loaded chat vocab.
    pub think_ids: Option<(u32, u32)>,
}

/// `--vision`'s tower, which runs in BF16: its FP8 products drift 3 to 5 times further
/// from the reference (docs/vision.md).
#[derive(Clone, Copy, Debug)]
pub struct VisionOptions {
    /// `--max-image-pixels`.
    pub max_pixels: usize,
}

impl Options {
    /// Sensible default engine options for loading `model_dir` from Rust code.
    #[must_use]
    pub fn for_model_dir(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            backend: siphon::BackendKind::Cuda,
            capacity: None,
            memory: None,
            margin: None,
            prefill_chunk: None,
            fp8_weights: true,
            int8_weights: false,
            nvfp4_weights: false,
            nvfp4_weights_all: false,
            gdn_state: "fp16".to_owned(),
            indexer: "bf16".to_owned(),
            output_projection: siphon::OutputProjection::default(),
            lm_head: None,
            kv: "fp8".to_owned(),
            kv_explicit: false,
            experts: "mxfp4".to_owned(),
            widths: vec![2, 4, 8],
            queue: 8,
            streams: 1,
            drafter: None,
            mtp: None,
            draft: "fast".to_owned(),
            draft_weights: "auto".to_owned(),
            draft_shortlist: None,
            draft_context_rows: None,
            fallback: false,
            spec_tree: false,
            prefix_entries: 1,
            prefix_ttl: std::time::Duration::from_secs(600),
            host_cache: 0,
            cache_dir: None,
            disk_cache: 0,
            disk_cache_ttl: std::time::Duration::from_secs(3600),
            prefill_attention: "fp8".to_owned(),
            prefill_dense: "bf16".to_owned(),
            expert_activations: "bf16".to_owned(),
            nvfp4_scales: siphon::Nvfp4ScaleFormat::default(),
            mxfp8_experts: siphon::Mxfp8ExpertFormat::default(),
            offload_experts: 0,
            offload_experts_mode: "gpu-uva".to_owned(),
            offload_cpu_layers: None,
            offload_cpu_slots: None,
            ple_residency: "auto".to_owned(),
            greedy: false,
            decode_floor: 20.0,
            piggyback_budget: None,
            vision: None,
            accept_margin: 0.0,
            spec_beta: None,
            draft_temp_scale: 0.85,
            group_by_confidence: false,
            moe_top_k: 8,
            moe_min_k: 4,
            moe_prune: 0.0,
            gpu_index: 0,
            devices: Vec::new(),
            parallel: ParallelMode::Auto,
            pp_peers: Vec::new(),
            pp_compress: siphon_runtime::ActivationWireFormat::Bf16,
            pp_transport: siphon_runtime::RdmaTransport::Auto,
            layer_split: Vec::new(),
            cpu_ram_bytes: 0,
            peer_specs: Vec::new(),
            spec_mode: "auto".to_owned(),
            dfly2: None,
            hybrid_vram_gb: None,
            auto_weights: false,
            abliterate: None,
            abliterate_scale: 1.0,
            lora: None,
            lora_scale: 1.0,
            thinking_answer_reserve: 0,
            think_ids: None,
        }
    }
}

/// Sends jobs to the engine thread.
#[derive(Clone)]
pub struct Engine {
    /// Submissions: the jobs of one HTTP request, which share a prompt.
    jobs: SyncSender<Vec<Job>>,
    max_context: usize,
    load: Arc<Load>,
    queue: usize,
    streams: usize,
    control: Arc<Control>,
}

/// Why the engine did not take a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Busy,
    /// The server drains before it stops ([`Engine::drain`]).
    Draining,
    Stopped,
}

impl Refused {
    pub const ALL: [Self; 3] = [Self::Busy, Self::Draining, Self::Stopped];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Busy => "queue_full",
            Self::Draining => "draining",
            Self::Stopped => "engine_unavailable",
        }
    }
}

impl Engine {
    /// Wraps a multi-GPU [`dp::DpRouter`] behind the standard [`Engine`] handle so HTTP
    /// handlers remain unchanged and single-GPU engines pay zero overhead.
    pub(crate) fn from_dp(dp: Arc<dp::DpRouter>) -> Self {
        let (jobs, _rx) = mpsc::sync_channel(1);
        let max_context = dp.max_context();
        let (queue, streams) = dp.capacity_totals();
        let control = Arc::new(Control {
            dp: Some(dp),
            ..Control::default()
        });
        Self {
            jobs,
            max_context,
            load: Arc::default(),
            queue,
            streams,
            control,
        }
    }

    /// Prompt and generated tokens that one job may hold together.
    #[must_use]
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Writes server-wide metrics from the scheduler.
    pub fn write_metrics(&self, out: &mut String) {
        if let Some(dp) = &self.control.dp {
            dp.write_metrics(out);
            return;
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let pages = self
            .control
            .kv_pool
            .get()
            .and_then(siphon_runtime::vmm::PagePoolUsage::pages);
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let pages = None;
        self.control.metrics.write(out, self.streams, pages);
    }

    /// Jobs that one submission may hold: as many as run and wait at once.
    #[must_use]
    pub fn max_jobs(&self) -> usize {
        if let Some(dp) = &self.control.dp {
            return dp.max_jobs();
        }
        self.queue + self.streams
    }

    /// Queues `jobs`, which share their prompt, as one submission, or refuses them all
    /// when they do not fit the queue beside the jobs already there or the engine has
    /// stopped.
    pub fn submit(&self, jobs: Vec<Job>) -> Result<(), Refused> {
        if let Some(dp) = &self.control.dp {
            return dp.submit(jobs);
        }
        self.try_submit_single(jobs).map_err(|(_, reason)| {
            self.control.metrics.reject(reason);
            reason
        })
    }

    /// Attempts to submit `jobs` to a single-device engine, returning the untouched `Vec<Job>`
    /// alongside the refusal reason on failure so [`dp::DpRouter`] can retry another replica.
    pub(super) fn try_submit_single(&self, mut jobs: Vec<Job>) -> Result<(), (Vec<Job>, Refused)> {
        static GROUPS: AtomicU64 = AtomicU64::new(0);
        if self.draining() {
            return Err((jobs, Refused::Draining));
        }
        if !self.load.reserve(jobs.len(), self.queue, self.streams) {
            return Err((jobs, Refused::Busy));
        }
        let group = GROUPS.fetch_add(1, Ordering::Relaxed);
        for job in &mut jobs {
            job.group = group;
            // Each ticket gives back its reservation when its job is dropped, so clearing it on
            // a refused send below immediately releases the reservation before returning `jobs`.
            job.ticket = Some(Ticket::new(&self.load));
            job.control = Some(Arc::clone(&self.control));
        }
        self.jobs.try_send(jobs).map_err(|e| match e {
            TrySendError::Full(mut returned) => {
                for job in &mut returned {
                    job.ticket = None;
                    job.control = None;
                }
                (returned, Refused::Busy)
            }
            TrySendError::Disconnected(mut returned) => {
                for job in &mut returned {
                    job.ticket = None;
                    job.control = None;
                }
                (returned, Refused::Stopped)
            }
        })
    }

    /// Refuses new jobs from now on; the running and waiting ones go on.
    pub fn drain(&self) {
        if let Some(dp) = &self.control.dp {
            dp.drain();
            return;
        }
        self.control.draining.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn draining(&self) -> bool {
        if let Some(dp) = &self.control.dp {
            return dp.draining();
        }
        self.control.draining.load(Ordering::Relaxed)
    }

    /// Jobs running and jobs waiting.
    #[must_use]
    pub fn counts(&self) -> (usize, usize) {
        if let Some(dp) = &self.control.dp {
            return dp.counts();
        }
        let counts = self.load.counts();
        (counts.running, counts.waiting)
    }

    /// Ends every job left, running or waiting, with an error at its next step.
    pub fn cancel(&self) {
        if let Some(dp) = &self.control.dp {
            dp.cancel();
            return;
        }
        self.control.cancel.store(true, Ordering::Relaxed);
    }

    /// Stops the engine thread once no job is left, after it saves the prefix cache's host
    /// tier to `--cache-dir`, and returns its report. Blocks until then.
    pub fn stop(&self) -> String {
        if let Some(dp) = &self.control.dp {
            return dp.stop();
        }
        let (sender, receiver) = mpsc::channel();
        *self
            .control
            .stopped
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(sender);
        // Wakes the thread if it waits for jobs.
        let _ = self.jobs.try_send(Vec::new());
        receiver
            .recv()
            .unwrap_or_else(|_| "the engine thread had already stopped".to_owned())
    }
}

#[cfg(test)]
impl Engine {
    /// An engine without a GPU thread: its jobs arrive on the receiver, for tests.
    #[must_use]
    pub fn fake(max_context: usize) -> (Self, mpsc::Receiver<Vec<Job>>) {
        Self::fake_with_capacity(max_context, 8, 1)
    }

    /// Like [`Engine::fake`], with explicit `(queue, streams)` capacities for router tests.
    #[must_use]
    pub(crate) fn fake_with_capacity(
        max_context: usize,
        queue: usize,
        streams: usize,
    ) -> (Self, mpsc::Receiver<Vec<Job>>) {
        let (jobs, receiver) = mpsc::sync_channel(queue.saturating_add(streams).max(1));
        let engine = Self {
            jobs,
            max_context,
            load: Arc::default(),
            queue,
            streams,
            control: Arc::default(),
        };
        (engine, receiver)
    }
}

mod batch;
pub use batch::start_continuous_batch as start_batch_model;
mod common;
mod dp;
mod dsv41;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod inkling2;
mod mistral5;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod qwen4;
pub mod registry;
pub use registry::{ArchDispatch, ModelRegistry};

fn load_dense_gqa_spec(
    model_dir: &std::path::Path,
    backend_name: &str,
) -> anyhow::Result<siphon::DecoderArchSpec> {
    let spec = siphon::DecoderArchSpec::from_hf_config_json(model_dir)?;
    anyhow::ensure!(
        spec.is_generic_decoder_supported(),
        "{backend_name} backend supports generic decoder checkpoints ({}); got `{}`",
        ModelRegistry::supported_dense_arches().join(", "),
        spec.arch_name
    );
    Ok(spec)
}

fn start_cpu_dispatch(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    let spec = load_dense_gqa_spec(&options.model_dir, "CPU")?;
    registry::start_generic_cpu(options, stop, &spec)
}

#[cfg(feature = "vulkan")]
fn start_vulkan_dispatch(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    let spec = load_dense_gqa_spec(&options.model_dir, "Vulkan")?;
    registry::start_generic_vulkan(options, stop, &spec)
}

#[cfg(not(feature = "vulkan"))]
fn start_vulkan_dispatch(_options: &Options, _stop: Vec<u32>) -> anyhow::Result<Engine> {
    anyhow::bail!(
        "the Vulkan backend requires building siphon with `--features vulkan` \
         (e.g. `cargo build --release --features vulkan`)"
    )
}

/// Loads the requested model architecture on the selected backend (`cuda`, `metal`, `vulkan`, or
/// `cpu`) — supporting single-device, multi-GPU data-parallel (`DP`), same-node CUDA
/// tensor-parallel (`TP`), and local/remote pipeline-parallel (`PP`) execution — and returns once
/// ready to accept jobs.
pub fn start(
    options: &Options,
    stop: Vec<u32>,
    warmup: Vec<u32>,
    calibrate: Vec<u32>,
) -> anyhow::Result<Engine> {
    let devices: Vec<usize> = if options.devices.is_empty() {
        vec![options.gpu_index]
    } else {
        options.devices.clone()
    };

    if !options.pp_peers.is_empty() {
        anyhow::ensure!(
            matches!(
                options.parallel,
                ParallelMode::Auto | ParallelMode::PipelineParallel
            ),
            "--pp-peers requires --parallel pp or --parallel auto (got {:?})",
            options.parallel
        );
        return registry::start_generic_pipeline(options, stop);
    }

    if devices.len() > 1 && options.parallel == ParallelMode::PipelineParallel {
        return registry::start_generic_pipeline(options, stop);
    }

    if options.parallel == ParallelMode::TensorParallel {
        anyhow::ensure!(
            devices.len() >= 2,
            "--parallel tp requires at least 2 CUDA GPUs via --devices (e.g. --devices 0,1 --parallel tp)"
        );
        anyhow::ensure!(
            options.backend == siphon::BackendKind::Cuda,
            "--parallel tp currently supports only the CUDA backend (got {:?})",
            options.backend
        );
        let spec = load_dense_gqa_spec(&options.model_dir, "CUDA tensor parallelism")?;
        return registry::start_generic_tp_cuda(options, stop, &spec, devices);
    }

    if devices.len() > 1
        && matches!(
            options.parallel,
            ParallelMode::Auto | ParallelMode::DataParallel
        )
    {
        return start_data_parallel(options, &devices, &stop, &warmup, &calibrate);
    }

    if devices.len() == 1 && devices[0] != options.gpu_index {
        let mut single_opts = options.clone();
        single_opts.gpu_index = devices[0];
        return start_single(&single_opts, stop, warmup, calibrate);
    }

    start_single(options, stop, warmup, calibrate)
}

fn start_data_parallel(
    options: &Options,
    devices: &[usize],
    stop: &[u32],
    warmup: &[u32],
    calibrate: &[u32],
) -> anyhow::Result<Engine> {
    crate::serve::log::log!(
        "starting {} data-parallel replicas across devices {:?}...",
        devices.len(),
        devices
    );
    let results: Vec<anyhow::Result<Engine>> = std::thread::scope(|scope| {
        let handles: Vec<_> = devices
            .iter()
            .map(|&dev_ord| {
                let mut replica_opts = options.clone();
                replica_opts.gpu_index = dev_ord;
                replica_opts.devices.clear();
                replica_opts.parallel = ParallelMode::Auto;
                replica_opts.pp_peers.clear();
                let stop_c = stop.to_vec();
                let warmup_c = warmup.to_vec();
                let calibrate_c = calibrate.to_vec();
                scope.spawn(move || start_single(&replica_opts, stop_c, warmup_c, calibrate_c))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("DP replica loader thread panicked")))
            })
            .collect()
    });

    let mut replicas = Vec::with_capacity(results.len());
    let mut first_err = None;
    for res in results {
        match res {
            Ok(engine) => replicas.push(engine),
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if let Some(err) = first_err {
        for r in replicas {
            let _ = r.stop();
        }
        return Err(err);
    }

    let router = Arc::new(dp::DpRouter::new(replicas));
    let (total_queue, total_streams) = router.capacity_totals();
    crate::serve::log::log!(
        "Data-parallel router ready: {} replicas | max_context={} | total_streams={} | total_queue={}",
        router.num_replicas(),
        router.max_context(),
        total_streams,
        total_queue
    );
    Ok(Engine::from_dp(router))
}

fn start_single(
    options: &Options,
    stop: Vec<u32>,
    warmup: Vec<u32>,
    calibrate: Vec<u32>,
) -> anyhow::Result<Engine> {
    if options.backend == siphon::BackendKind::Cpu {
        return start_cpu_dispatch(options, stop);
    }
    if options.backend == siphon::BackendKind::Vulkan {
        return start_vulkan_dispatch(options, stop);
    }
    if options.backend == siphon::BackendKind::Rocm {
        #[cfg(target_os = "linux")]
        {
            return match ModelRegistry::resolve_dir(&options.model_dir)? {
                ArchDispatch::GenericDecoder(spec) => {
                    registry::start_generic_rocm(options, stop, &spec)
                }
                other => anyhow::bail!(
                    "ROCm serving currently supports generic decoder checkpoints (got {other:?})"
                ),
            };
        }
        #[cfg(not(target_os = "linux"))]
        {
            anyhow::bail!("--backend rocm requires Linux with an AMD ROCm GPU");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        match ModelRegistry::resolve_dir(&options.model_dir)? {
            ArchDispatch::Qwen4Moe => qwen4::start(options, stop),
            ArchDispatch::Mistral5 => mistral5::start(options, stop),
            ArchDispatch::DeepSeek => dsv41::start_cuda(options, stop),
            ArchDispatch::Inkling2 => inkling2::start(options, stop, warmup, calibrate),
            ArchDispatch::GenericDecoder(spec) => {
                registry::start_generic_cuda(options, stop, &spec)
            }
            ArchDispatch::Unsupported { arch, reason } => {
                anyhow::bail!(
                    "unsupported CUDA model architecture '{arch}' in {}: {reason}",
                    options.model_dir.display()
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let _ = (warmup, calibrate);
        match ModelRegistry::resolve_dir(&options.model_dir)? {
            ArchDispatch::Mistral5 => {
                let queue_len = options.queue.max(1);
                let greedy = options.greedy;
                let opts = options.clone();
                batch::start_continuous_batch_with_hook(
                    "siphon-mistral5-metal",
                    queue_len,
                    batch::LoopOptions {
                        greedy,
                        ..batch::LoopOptions::default()
                    },
                    stop,
                    move || mistral5::load_metal(&opts),
                    |_, _| {},
                )
            }
            ArchDispatch::DeepSeek => dsv41::start_metal(options, stop),
            ArchDispatch::GenericDecoder(spec) => {
                registry::start_generic_metal(options, stop, &spec)
            }
            ArchDispatch::Unsupported { arch, reason } => {
                anyhow::bail!("unsupported Metal model architecture '{arch}': {reason}")
            }
            other => {
                anyhow::bail!(
                    "macOS Metal `siphon serve` supports DeepSeek-V4.1, Mistral 5, Muse Glimmer 1.5, and standard dense HF models ({}); got '{}'",
                    ModelRegistry::supported_dense_arches().join(", "),
                    other.label()
                )
            }
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = (warmup, calibrate);
        start_cpu_dispatch(options, stop)
    }
}

#[cfg(test)]
mod tests {
    use super::common::{Pick, admit_order, group_spec_chunks};
    use super::*;

    #[test]
    fn submissions_fit_whole_or_not_at_all() {
        let load = Arc::new(Load::default());
        // Two streams and a queue of 3: five jobs fit while none runs.
        assert!(!load.reserve(6, 3, 2));
        assert!(load.reserve(4, 3, 2));
        let mut tickets: Vec<Ticket> = (0..4).map(|_| Ticket::new(&load)).collect();
        assert!(!load.reserve(2, 3, 2));
        assert!(load.reserve(1, 3, 2));
        tickets.push(Ticket::new(&load));
        // Starting a job moves it from waiting to running: the idle streams shrink as the
        // waiting jobs do, so nothing more fits.
        tickets[0].start();
        tickets[1].start();
        assert!(!load.reserve(1, 3, 2));
        // A finished job and a cancelled waiting one each free a place.
        tickets.swap_remove(0);
        assert!(load.reserve(1, 3, 2));
        tickets.push(Ticket::new(&load));
        tickets.pop();
        tickets.pop();
        assert!(load.reserve(2, 3, 2));
        let counts = load.counts();
        assert_eq!((counts.waiting, counts.running), (4, 1));
    }

    #[test]
    fn admission_rejections_count_each_refused_submission_once() {
        let (engine, queue) = Engine::fake(1024);
        let (events, _receiver) = tokio::sync::mpsc::unbounded_channel();
        let job = || {
            Job::new(
                vec![1],
                1,
                false,
                Sampling {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: 0,
                },
                events.clone(),
                Arc::from("admission-test"),
            )
        };
        assert!(engine.submit(vec![job()]).is_ok());
        let over_capacity = (0..engine.max_jobs()).map(|_| job()).collect();
        assert!(matches!(engine.submit(over_capacity), Err(Refused::Busy)));

        drop(queue);
        assert!(matches!(engine.submit(vec![job()]), Err(Refused::Stopped)));
        engine.drain();
        assert!(matches!(engine.submit(vec![job()]), Err(Refused::Draining)));

        let mut text = String::new();
        engine.write_metrics(&mut text);
        for reason in Refused::ALL {
            let label = reason.label();
            let expected = format!(r#"siphon:admission_rejections_total{{reason="{label}"}} 1"#);
            assert!(text.lines().any(|line| line == expected), "{text}");
        }
    }

    #[test]
    fn confidence_grouping_sorts_multi_chunks_and_splits_mixed() {
        // Multi-chunk (> max_seqs): sorts descending by confidence, canonicalizes each chunk by slot.
        let items = [
            (0, 3, Some(0.20)),
            (1, 1, Some(0.90)),
            (2, 4, Some(0.15)),
            (3, 0, Some(0.85)),
        ];
        assert_eq!(
            group_spec_chunks(&items, 2, false),
            vec![vec![3, 1], vec![0, 2]]
        );

        // Single chunk with grouping off preserves input order unchanged.
        assert_eq!(group_spec_chunks(&items, 4, false), vec![vec![0, 1, 2, 3]]);

        // Single chunk with grouping on splits wide spread into high/low, each in slot order.
        assert_eq!(
            group_spec_chunks(&items, 4, true),
            vec![vec![3, 1], vec![0, 2]]
        );

        // Homogeneous batch with grouping on stays one chunk (no extra verify launch).
        let homogeneous = [(0, 2, Some(0.80)), (1, 0, Some(0.72)), (2, 1, Some(0.75))];
        assert_eq!(
            group_spec_chunks(&homogeneous, 4, true),
            vec![vec![1, 2, 0]]
        );
    }

    #[test]
    fn small_token_events_stay_inline_up_to_cap() {
        for len in 1..=SMALL_TOKENS_CAP {
            let ids: Vec<u32> = (0..len as u32).map(|i| i + 10).collect();
            match Event::from_tokens(&ids) {
                Event::SmallTokens(buf, n) => {
                    assert_eq!(usize::from(n), len);
                    assert_eq!(&buf[..len], ids.as_slice());
                }
                other => panic!("expected SmallTokens for len {len}, got {other:?}"),
            }
        }
        let big: Vec<u32> = (0..SMALL_TOKENS_CAP as u32 + 2).collect();
        match Event::from_tokens(&big) {
            Event::Tokens(got) => assert_eq!(got, big),
            other => panic!("expected Tokens fallback, got {other:?}"),
        }
    }

    #[test]
    fn starts_with_chained_matches_concatenation() {
        let a = [1u32, 2, 3];
        let b = [4u32, 5, 6];
        assert!(starts_with_chained(&a, &b, &[]));
        assert!(starts_with_chained(&a, &b, &[1, 2]));
        assert!(starts_with_chained(&a, &b, &[1, 2, 3]));
        assert!(starts_with_chained(&a, &b, &[1, 2, 3, 4]));
        assert!(starts_with_chained(&a, &b, &[1, 2, 3, 4, 5, 6]));
        assert!(!starts_with_chained(&a, &b, &[1, 2, 3, 4, 5, 6, 7]));
        assert!(!starts_with_chained(&a, &b, &[1, 2, 9]));
        assert!(!starts_with_chained(&a, &b, &[1, 2, 3, 9]));
    }

    #[test]
    fn admit_order_interleaves_waiting_and_parked_fairly() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let limit = Duration::from_secs(20);
        let ago = |ms: u64| now.checked_sub(Duration::from_millis(ms)).unwrap();

        // Aged waiting (> 20s) goes first (firm), then young waiting older than a newly parked
        // request goes before that parked request (shortest prompt first within the segment),
        // while a parked request that waited longer still goes ahead of newer arrivals.
        let waiting = [
            (ago(25_000), 50_000), // 0: aged
            (ago(1_200), 40_000),  // 1: waited 1.2s (older than parked 1, younger than parked 0)
            (ago(1_100), 4_000),   // 2: waited 1.1s, shorter prompt than 1
            (ago(100), 1_000),     // 3: brand new arrival (younger than both parked)
        ];
        let parked = [
            ago(2_000), // 0: parked 2.0s ago -> beats waiting 1, 2, 3
            ago(500),   // 1: parked 0.5s ago -> behind waiting 1, 2; ahead of waiting 3
        ];
        let got = admit_order(now, &waiting, &parked, limit);
        assert_eq!(
            got,
            vec![
                (Pick::Waiting(0), true),
                (Pick::Parked(0), false),
                (Pick::Waiting(2), false),
                (Pick::Waiting(1), false),
                (Pick::Parked(1), false),
                (Pick::Waiting(3), false),
            ]
        );

        // With no parked requests, young waiting jobs still sort by prompt length.
        let got_no_park = admit_order(now, &waiting, &[], limit);
        assert_eq!(
            got_no_park,
            vec![
                (Pick::Waiting(0), true),
                (Pick::Waiting(3), false),
                (Pick::Waiting(2), false),
                (Pick::Waiting(1), false),
            ]
        );
    }
}
