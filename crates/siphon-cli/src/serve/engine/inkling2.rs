//! Inkling 2 (`inkling2`) NVIDIA CUDA engine and continuous-batching scheduler for `siphon serve`.
//!
//! Manages VMM KV page-pool planning & pre-mapping, host-RAM/L3-NVMe prefix caching and
//! round-robin request parking, adaptive DSpark/DFlash-2 speculative verification (solo and
//! batched with confidence grouping), hybrid piggyback prefill+decode, sibling prompt sharing,
//! and idle/rented draft rebuilds.

use std::{
    collections::VecDeque,
    ops::ControlFlow,
    sync::{
        Arc,
        mpsc::{Receiver, TryRecvError, sync_channel},
    },
    thread,
    time::Instant,
};

use anyhow::Context as _;
use cudarc::driver::{CudaEvent, CudaSlice, sys::CUevent_flags};
use half::bf16;
use siphon::{
    Checkpoint, TextConfig,
    memory::{
        self, CONTEXT_BYTES, DEFAULT_MARGIN, DraftChoice, PlanInputs, Planner, VisionInputs, gib,
    },
    prefix_hash::prefix_boundary,
    vision::VisionConfig,
};
use siphon_runtime::{
    Gpu, MemoryUse,
    draft::DraftOptions,
    model::{
        BATCH_ROWS, BATCH_VERIFY_MAX_ROWS, DEFAULT_PREFILL_CHUNK, ImageRows, MAP_POSITIONS, Model,
        MoePruning, PackedPrefill, Sampling as ModelSampling, Verdict,
    },
    ops::{attention::KvFormat, spec::VERIFY_ROWS},
    spec::{
        DiskLoaded, DiskTierConfig, DraftSource, Drafts, HOST_CHUNK_POSITIONS, PrefixTier, Prompt,
        Rebuild, Speculator, Width, WidthPolicy, load_draft, price,
    },
    vision::{VisionFormat, VisionTower},
    vmm::{PagePool, granularity},
    weights::{OutputProjection, WeightFormat, Weights},
};

use super::{
    CANCELLED, Control, Engine, Event, Finish, Job, Options,
    common::{
        DecodeStep, Pick, admit_order, effective_sampling, group_spec_chunks, scan_stop_tokens,
        take_stopped,
    },
    starts_with_chained,
};
use crate::serve::{
    log::log,
    metrics::{ActiveStream, SchedulerMetrics, StreamPhase},
    piggyback::{self, PiggybackSlice, PrefillCandidate, TurnPlan},
    vision::{ImageStats, PromptImage},
};

/// Prompts of at least this many tokens get a log line about their prefix cache lookup
/// when they start, since their prefill takes seconds.
const LONG_PROMPT: usize = 16_384;

/// Positions past the last generated token that a round may write: a full verify.
const MARGIN: usize = VERIFY_ROWS + 1;

/// Positions past its prompt that a request needs room for in the KV pool to start:
/// one chunk of the pool, so that it decodes that far before it needs more.
const HEADROOM: usize = MAP_POSITIONS;

/// Number of [`MAP_POSITIONS`] chunks to pre-map ahead when free KV pool pages allow,
/// avoiding mid-decode `cuMemSetAccess` stalls during batched speculation.
const PREMAP_GROW_CHUNKS: usize = 2;

/// How long a request may wait before it goes ahead of shorter ones: until then the
/// queue starts the shortest prompts first.
const AGE_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);

/// Bytes per second that a parked sequence returns from host memory at, a low
/// estimate of the 26.5 to 27.4 GB/s measured over PCIe 4.0 x16.
const RESTORE_RATE: f64 = 20e9;

/// The share of the time that swapping may take when sequences that do not fit the
/// KV pool together take turns: a request runs at least this many times as long as it
/// takes to swap it out and back before it may be swapped out again.
const SWAP_SHARE: f64 = 0.1;

/// The shortest turn a request gets before round robin may swap it out.
const MIN_QUANTUM: f64 = 1.0;

/// Positions that a draft rebuild prefills in the time of one batched step of a lone request.
const RENT_RATIO: usize = 64;

/// How long the server waits idle before it starts a draft rebuild (`idle_rebuild`).
const IDLE_DELAY: std::time::Duration = std::time::Duration::from_millis(500);

/// The vision tower, with `--vision`.
type Tower = Option<VisionTower>;

/// An image whose rows a prefill chunk encoded and the next chunk needs too: its index
/// among the prompt's images, and its rows.
type Kept = Option<(usize, Arc<CudaSlice<bf16>>)>;

/// A draft rebuild in progress, and when it started.
type Rebuilding = Option<(Rebuild, Instant)>;

/// The GPU events around each image the tower encoded for one request's prefill.
#[derive(Debug, Default)]
struct Encodes(Vec<(CudaEvent, CudaEvent)>);

impl Encodes {
    /// The tower's work for a prompt with `images`, of which `cached` tokens came from
    /// the prefix cache. Waits for the last encode.
    fn stats(&self, images: &[PromptImage], cached: usize) -> ImageStats {
        let ms = self
            .0
            .iter()
            .map(|(start, end)| start.elapsed_ms(end).map_or(0.0, f64::from))
            .fold(0.0, |all, ms| all + ms);
        ImageStats {
            encoded: self.0.len(),
            ms,
            cached: images
                .iter()
                .filter(|image| image.positions().end <= cached)
                .count(),
        }
    }
}

/// The rows of the `images` whose placeholders overlap prompt positions `start..end`,
/// encoded by the tower as prefill reaches them. An image that runs past `end` stays in
/// `kept` for the next chunk, so that each image is encoded once per prefill.
fn image_rows(
    tower: &mut Tower,
    hidden: usize,
    images: &[PromptImage],
    kept: &mut Kept,
    timers: &mut Encodes,
    (start, end): (usize, usize),
) -> anyhow::Result<Vec<ImageRows>> {
    let mut rows = Vec::new();
    for (i, image) in images.iter().enumerate() {
        let positions = image.positions();
        if positions.end <= start || positions.start >= end {
            continue;
        }
        let encoded = match kept.take() {
            Some((k, encoded)) if k == i => encoded,
            _ => {
                let tower = tower.as_mut().context("this server has no vision tower")?;
                let timed = Some(CUevent_flags::CU_EVENT_DEFAULT);
                let begin = tower.stream().record_event(timed)?;
                let encoded = tower.encode(&image.image)?;
                timers.0.push((begin, tower.stream().record_event(timed)?));
                anyhow::ensure!(
                    encoded.len() == positions.len() * hidden,
                    "the vision tower gave {} values for an image of {} tokens",
                    encoded.len(),
                    positions.len()
                );
                Arc::new(encoded)
            }
        };
        if positions.end > end {
            *kept = Some((i, Arc::clone(&encoded)));
        }
        rows.push(ImageRows {
            position: positions.start,
            rows: encoded,
        });
    }
    Ok(rows)
}

/// Loads an Inkling 2 checkpoint on a dedicated CUDA thread, prices verify widths on `warmup`,
/// and returns once the engine thread is ready to accept jobs.
pub(super) fn start(
    options: &Options,
    stop: Vec<u32>,
    warmup: Vec<u32>,
    calibrate: Vec<u32>,
) -> anyhow::Result<Engine> {
    anyhow::ensure!(warmup.len() >= 32, "the warmup prompt is too short");
    let (jobs, queue) = sync_channel(options.queue + options.streams);
    let (ready, loaded) = sync_channel(1);
    let (queue_len, streams) = (options.queue, options.streams);
    let options = options.clone();
    let control = Arc::new(Control::default());
    let engine_control = Arc::clone(&control);
    thread::Builder::new()
        .name("engine".to_owned())
        .spawn(move || match load(&options, &warmup, &calibrate) {
            Ok((model, speculator, tower, capacity, check)) => {
                if let Some(pool) = model.kv_pool() {
                    let _ = engine_control.kv_pool.set(pool.usage());
                }
                let _ = ready.send(Ok(capacity));
                run(
                    model,
                    speculator,
                    tower,
                    check,
                    &queue,
                    &stop,
                    &options,
                    &engine_control,
                );
            }
            Err(e) => {
                let _ = ready.send(Err(e));
            }
        })?;
    let capacity = loaded
        .recv()
        .context("the engine thread died while loading")??;
    Ok(Engine {
        jobs,
        max_context: capacity - MARGIN,
        load: Arc::default(),
        queue: queue_len,
        streams,
        control,
    })
}

/// Plans the GPU memory and picks the capacity, before loading anything.
fn plan(options: &Options, planner: &Planner, free: usize, warmup: usize) -> anyhow::Result<usize> {
    let margin = options.margin.unwrap_or(DEFAULT_MARGIN);
    let budget = memory::budget(free, options.memory, margin);
    let limit = options.memory.map_or_else(String::new, |l| {
        format!(
            ", within --memory {} GiB less the context's {} GiB",
            gib(l),
            gib(CONTEXT_BYTES)
        )
    });
    let budget_line = format!(
        "budget {} GiB: {} GiB free less a {} GiB margin{limit}",
        gib(budget),
        gib(free),
        gib(margin)
    );
    let capacity = match options.capacity {
        Some(capacity) => {
            let pool_limit = planner.max_pool_positions();
            anyhow::ensure!(
                capacity <= pool_limit,
                "--context {capacity} exceeds the pool limit of {pool_limit} positions \
                 ({} stream{} × {} per-request model limit)",
                options.streams,
                if options.streams == 1 { "" } else { "s" },
                planner.max_positions()
            );
            let plan = planner.plan(capacity);
            anyhow::ensure!(
                plan.total() <= budget,
                "--context {capacity} does not fit: it needs {plan}; {budget_line}; \
                 the largest that fits is {}",
                planner.max_capacity(budget).unwrap_or(0)
            );
            capacity
        }
        None => planner.max_capacity(budget).with_context(|| {
            format!(
                "the model does not fit: it needs {}; {budget_line}",
                planner.plan(0)
            )
        })?,
    };
    let slot_capacity = capacity.min(planner.max_positions());
    anyhow::ensure!(
        slot_capacity > warmup + 128 + MARGIN,
        "a context of {capacity} is too small"
    );
    log!("memory plan: {}", planner.plan(capacity));
    log!("memory {budget_line}");
    Ok(capacity)
}

/// Compares the memory the process uses with its plan: once after warmup, when every
/// buffer the plan counts exists, and again after each job.
struct MemoryCheck {
    gpu: Gpu,
    planned: usize,
    outside_pool: usize,
    warned: bool,
    reported: usize,
}

impl MemoryCheck {
    fn new(gpu: Gpu, planned: usize, free: usize, kv_pool_bytes: usize) -> anyhow::Result<Self> {
        let now = gpu.memory()?;
        let used = free.saturating_sub(now.free);
        let outside_pool = used.saturating_sub(now.pool_reserved);
        let kv_pool = kv_pool_bytes.min(outside_pool);
        let mut check = Self {
            gpu,
            planned,
            outside_pool,
            warned: false,
            reported: 0,
        };
        log!(
            "memory check: {} GiB of a planned {} GiB in use after warmup ({} GiB live / \
             {} GiB reserved in buffers, peak {} GiB; {} GiB in the KV pool; {} GiB in \
             modules and graphs)",
            gib(check.peak(&now)),
            gib(planned),
            gib(now.pool_used),
            gib(now.pool_reserved),
            gib(now.pool_reserved_peak),
            gib(kv_pool),
            gib(outside_pool - kv_pool),
        );
        check.warn(&now);
        Ok(check)
    }

    fn peak(&self, now: &MemoryUse) -> usize {
        now.pool_reserved_peak + self.outside_pool
    }

    fn after_job(&mut self) {
        match self.gpu.memory() {
            Ok(now) => {
                let peak = self.peak(&now);
                if peak > self.reported {
                    self.reported = peak;
                    log!(
                        "memory check: peak {} MiB of a planned {} MiB after a job",
                        peak >> 20,
                        self.planned >> 20
                    );
                }
                self.warn(&now);
            }
            Err(e) => log!("memory check failed: {e:#}"),
        }
    }

    fn warn(&mut self, now: &MemoryUse) {
        let peak = self.peak(now);
        if !self.warned && peak > self.planned {
            self.warned = true;
            log!(
                "warning: memory use peaked at {} GiB, {} MiB past the plan; the plan \
                 undercounts this configuration",
                gib(peak),
                (peak - self.planned) >> 20
            );
        }
    }
}

#[expect(clippy::too_many_lines, reason = "startup, step by step")]
fn load(
    options: &Options,
    warmup: &[u32],
    calibrate: &[u32],
) -> anyhow::Result<(Model, Speculator, Tower, usize, MemoryCheck)> {
    let started = Instant::now();
    let config = TextConfig::load(&options.model_dir)?;
    let passes = config.loop_config.num_passes;
    let gpu = Gpu::new(options.gpu_index)?;
    let (free, _) = gpu.context().mem_get_info()?;
    let checkpoint = Checkpoint::open(&options.model_dir)?;
    let (weight_format, kv) = formats(options)?;
    let mut draft_options = DraftOptions::parse(&options.draft, None)?
        .with_shortlist_budget(options.draft_shortlist, options.draft_context_rows)?;
    draft_options.apply_draft_weights(&options.draft_weights)?;
    let chunk = options.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK);
    let output = output_projection(options);
    let lm_head: Option<siphon::LmHeadFormat> =
        options.lm_head.as_deref().map(str::parse).transpose()?;
    let prefill_dense_fp8 = options.prefill_dense == "fp8";
    let planner = Planner::new(&PlanInputs {
        config: &config,
        checkpoint: &checkpoint,
        weights: weight_format,
        output,
        lm_head,
        prefill_dense_fp8,
        block_scaled_mma: siphon_runtime::runtime_block_scaled_mma(),
        nvfp4_scales: options.nvfp4_scales,
        mxfp8_experts: options.mxfp8_experts,
        offload_experts: options.offload_experts,
        kv,
        draft: options
            .drafter
            .as_deref()
            .map_or(DraftChoice::Bundled(draft_options.approx()), |dir| {
                DraftChoice::Dflash(dir, draft_options.approx())
            }),
        prefill_chunk: chunk,
        streams: options.streams,
        pooled: true,
        prefix_entries: options.prefix_entries,
        sms: gpu.sms()?,
        vision: vision_inputs(options)?,
    })?;
    let capacity = plan(options, &planner, free, warmup.len())?;
    let slot_capacity = capacity.min(config.model_max_length);
    let jit_prewarm = siphon_runtime::jit::ModelJitPrewarm::spawn(&options.model_dir);
    let weights = Weights::load_with_options(
        &checkpoint,
        &config,
        &gpu,
        siphon_runtime::weights::LoadOptions {
            weights: weight_format,
            output,
            lm_head,
            prefill_dense_fp8,
            nvfp4_scales: options.nvfp4_scales,
            mxfp8_experts: options.mxfp8_experts,
            offload_experts: options.offload_experts,
        },
    )?;
    if let Some(prewarm) = jit_prewarm {
        let _ = prewarm.finish()?;
    }
    let (page, _) = granularity(gpu.context())?;
    if page != memory::KV_PAGE_BYTES {
        log!(
            "warning: the device maps pages of {} KiB, the plan assumes {} KiB",
            page >> 10,
            memory::KV_PAGE_BYTES >> 10
        );
    }
    let pool_started = Instant::now();
    let pool = PagePool::new(gpu.context(), planner.plan(capacity).kv.div_ceil(page))?;
    log!(
        "KV pool: {} pages of {} MiB ({} GiB) in {:.2} s, for {capacity} positions over \
         up to {} streams (up to {slot_capacity} per request)",
        pool.total_pages(),
        page >> 20,
        gib(pool.total_pages() * page),
        pool_started.elapsed().as_secs_f64(),
        options.streams
    );
    let mut model = Model::with_kv_pool(
        &gpu,
        config,
        weights,
        passes,
        slot_capacity,
        kv,
        weight_format,
        Some(pool),
    )?;
    let moe_pruning = MoePruning {
        top_k: options.moe_top_k,
        threshold: options.moe_prune,
        min_k: options.moe_min_k,
    };
    model.set_moe_pruning(moe_pruning)?;
    if moe_pruning.is_active() {
        log!("moe pruning: {moe_pruning}");
    }
    model.set_prefill_attention(options.prefill_attention.parse()?)?;
    model.set_prefill_dense(options.prefill_dense.parse()?)?;
    model.set_expert_activations(options.expert_activations.parse()?)?;
    if !options.greedy {
        model.enable_sampling()?;
    }
    model.set_accept_margin(options.accept_margin)?;
    if options.accept_margin > 0.0 {
        log!(
            "speculative margin acceptance enabled (margin {:.3})",
            options.accept_margin
        );
    }
    model.set_spec_beta(options.spec_beta)?;
    if let Some(beta) = options.spec_beta {
        log!("speculative beta rejection enabled (beta {beta:.2})");
    }
    let width = Width::Adaptive(WidthPolicy::new(&options.widths, [1.0; VERIFY_ROWS])?);
    let source = options
        .drafter
        .as_deref()
        .map_or(DraftSource::Bundled, DraftSource::Dflash);
    let draft = load_draft(
        &mut model,
        &checkpoint,
        source,
        slot_capacity,
        &draft_options,
    )?;
    model.stream().synchronize()?;
    gpu.trim_mem_pool()?;
    let mut speculator = Speculator::with_draft(&model, draft, width)?;
    speculator.set_draft_temp_scale(options.draft_temp_scale)?;
    if options.spec_tree {
        speculator.set_spec_tree(siphon_runtime::spec::SpecTreeConfig::two_branch())?;
    }
    speculator.set_prefill_chunk(chunk)?;
    let tower = load_tower(options, &gpu, &checkpoint)?;
    log!("loaded in {:.1} s", started.elapsed().as_secs_f64());

    if model.has_split_offloaded_experts() {
        let cal_src = if calibrate.is_empty() {
            warmup
        } else {
            calibrate
        };
        let cal_len = cal_src.len().min(slot_capacity.saturating_sub(1));
        if cal_len > 0 {
            let cal_started = Instant::now();
            let promoted = model.calibrate_offloaded_experts(&cal_src[..cal_len], chunk)?;
            log!(
                "calibrated offloaded experts on {cal_len} tokens: promoted {promoted} \
                 experts into VRAM in {:.2} s",
                cal_started.elapsed().as_secs_f64(),
            );
        }
    }

    // Price each width at the warmup prompt, which also captures the graphs.
    model.reset()?;
    let first = speculator.prefill(&mut model, warmup, chunk)?;
    let saved = model.save_state()?;
    let policy = price(&mut model, &mut speculator, &saved, warmup, first)?;
    speculator.set_keep_tail(false);
    let priced: Vec<String> = options
        .widths
        .iter()
        .map(|&w| format!("{w}: {:.3}", policy.round_ms()[w - 1]))
        .collect();
    log!(
        "round ms by width: {}; plain step {:.3}, probe {:.3}",
        priced.join(", "),
        policy.plain().map_or(f64::NAN, |p| p.step_ms),
        policy.plain().map_or(f64::NAN, |p| p.probe_ms)
    );
    let policy = if options.fallback {
        policy
    } else {
        policy.with_plain(None)?
    };
    speculator.set_width(Width::Adaptive(policy))?;
    if options.streams > 1 {
        model.add_slots(options.streams - 1)?;
        model.set_batch_taps(true);
        for size in 1..=options.streams {
            let rows: Vec<(usize, u32)> = (0..size).map(|s| (s, warmup[0])).collect();
            model.step_batch(&rows)?;
        }
        for slot in 0..options.streams {
            model.reset_slot(slot)?;
        }
        if speculator.supports_batch_spec() {
            let spec_seqs = options.streams.min(speculator.max_batch_spec_seqs());
            model.reserve_batch_verify(spec_seqs)?;
            speculator.reserve_batch_spec(&model, spec_seqs, options.streams - 1)?;
            let warmup_started = Instant::now();
            let captured = speculator.warmup_batch_spec(&mut model, spec_seqs, warmup[0])?;
            log!(
                "batched DFlash 2 speculation enabled (up to {spec_seqs} sequences per verify, \
                 pre-captured {captured} bucketed verify+draft graph pairs in {:.2} s)",
                warmup_started.elapsed().as_secs_f64()
            );
        }
        if let Some(budget) = options.piggyback_budget {
            log!(
                "hybrid piggyback prefill enabled (up to {budget} prefill tokens per \
                 decode/verify step)"
            );
        }
        log!("serving up to {} requests at once", options.streams);
    }
    drop(saved);
    speculator.trim_draft(&model)?;
    model.reset()?;
    if options.prefix_entries > 0 {
        let bytes =
            speculator.enable_prefix_cache(&model, options.prefix_entries, options.prefix_ttl)?;
        log!(
            "prefix cache: {} entries, {} MiB of copies besides their rings' in the KV pool, \
             {} s to live",
            options.prefix_entries,
            bytes >> 20,
            options.prefix_ttl.as_secs()
        );
    }
    enable_host_cache(options, &model, &mut speculator)?;
    model.reserve_prefill(chunk)?;
    let kv_pool = model
        .kv_pool()
        .map_or(0, |p| p.total_pages() * p.page_bytes());
    let check = MemoryCheck::new(gpu, planner.plan(capacity).total(), free, kv_pool)?;
    Ok((model, speculator, tower, slot_capacity, check))
}

fn load_tower(options: &Options, gpu: &Gpu, checkpoint: &Checkpoint) -> anyhow::Result<Tower> {
    let Some(v) = vision_inputs(options)? else {
        return Ok(None);
    };
    let mut tower = VisionTower::load(gpu, checkpoint, v.format)?;
    tower.reserve(v.max_image_tokens * v.patches_per_token)?;
    log!(
        "vision tower: {} weights, images shrunk to {} pixels, up to {} image tokens",
        v.format,
        options.vision.map_or(0, |o| o.max_pixels),
        v.max_image_tokens
    );
    Ok(Some(tower))
}

fn vision_inputs(options: &Options) -> anyhow::Result<Option<VisionInputs>> {
    options
        .vision
        .map(|v| {
            let config = VisionConfig::load(&options.model_dir)?;
            Ok(VisionInputs {
                format: VisionFormat::Bf16,
                max_image_tokens: memory::max_image_tokens(config.token_size(), v.max_pixels),
                patches_per_token: config.merge_size * config.merge_size,
            })
        })
        .transpose()
}

fn output_projection(options: &Options) -> OutputProjection {
    options.output_projection
}

fn formats(options: &Options) -> anyhow::Result<(WeightFormat, KvFormat)> {
    anyhow::ensure!(
        !options.nvfp4_weights && !options.nvfp4_weights_all && !options.int8_weights,
        "--weights int8/nvfp4/nvfp4-all is only supported for Qwen 4 checkpoints"
    );
    let weights = if options.fp8_weights {
        WeightFormat::Fp8
    } else {
        WeightFormat::Bf16
    };
    let kv = if options.kv == "auto" {
        "fp8"
    } else {
        options.kv.as_str()
    };
    Ok((weights, kv.parse()?))
}

fn enable_host_cache(
    options: &Options,
    model: &Model,
    speculator: &mut Speculator,
) -> anyhow::Result<()> {
    if options.host_cache == 0 {
        anyhow::ensure!(
            options.cache_dir.is_none(),
            "--cache-dir needs --host-cache"
        );
        anyhow::ensure!(
            options.disk_cache == 0,
            "--disk-cache needs --host-cache and --cache-dir"
        );
        return Ok(());
    }
    if options.disk_cache > 0 {
        anyhow::ensure!(
            options.cache_dir.is_some(),
            "--disk-cache needs --cache-dir"
        );
    }
    anyhow::ensure!(
        options.prefix_entries > 0,
        "--host-cache needs the prefix cache"
    );
    anyhow::ensure!(
        speculator.prefill_chunk() == HOST_CHUNK_POSITIONS,
        "--host-cache needs --prefill-chunk {HOST_CHUNK_POSITIONS}, the host cache's chunk"
    );
    let started = Instant::now();
    let (chunks, chunk_bytes) = speculator.enable_host_cache(model, options.host_cache)?;
    log!(
        "host cache: {:.2} GiB of page-locked host memory in {:.2} s, {chunks} chunks of \
         {} MiB ({HOST_CHUNK_POSITIONS} positions each)",
        (chunks * chunk_bytes) as f64 / f64::from(1u32 << 30),
        started.elapsed().as_secs_f64(),
        chunk_bytes >> 20
    );
    let Some(dir) = &options.cache_dir else {
        return Ok(());
    };
    let identity = cache_identity(options)?;
    let loaded = if options.disk_cache > 0 {
        let mut config = DiskTierConfig::new(dir.clone(), options.disk_cache);
        config.max_spill_age = options.disk_cache_ttl;
        log!(
            "disk cache: enabling active L3 tier in {} (cap {:.2} GiB, min spill {} tokens, \
             ttl {} s, sustained write cap {} MiB/s)",
            dir.display(),
            options.disk_cache as f64 / f64::from(1u32 << 30),
            config.min_spill_tokens,
            config.max_spill_age.as_secs(),
            config.max_write_bytes_per_sec >> 20,
        );
        speculator.enable_disk_cache(config, &identity)?
    } else {
        speculator.load_host_cache(dir, &identity)?
    };
    let line = match loaded {
        DiskLoaded::Missing => format!("no saved host cache in {}", dir.display()),
        DiskLoaded::Discarded(why) => {
            format!("discarded the saved host cache in {}: {why}", dir.display())
        }
        DiskLoaded::Loaded {
            entries,
            skipped,
            bytes,
            seconds,
        } => format!(
            "loaded {entries} entries ({:.2} GiB) from {} in {seconds:.1} s ({:.2} GB/s), \
             skipped {skipped}",
            bytes as f64 / f64::from(1u32 << 30),
            dir.display(),
            bytes as f64 / seconds.max(1e-9) / 1e9
        ),
    };
    log!("host cache: {line}");
    log_cache(speculator);
    Ok(())
}

fn cache_identity(options: &Options) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "checkpoint": weights_hash(&options.model_dir)?,
        "drafter": options.drafter.as_deref().map(weights_hash).transpose()?,
        "kv": options.kv,
        "weights": if options.fp8_weights { "fp8" } else { "bf16" },
        "lm_head": options.lm_head,
        "draft": options.draft,
        "draft_weights": options.draft_weights,
        "prefill_attention": options.prefill_attention,
        "prefill_dense": options.prefill_dense,
        "expert_activations": options.expert_activations,
        "nvfp4_scales": options.nvfp4_scales.to_string(),
        "mxfp8_experts": options.mxfp8_experts.to_string(),
        "offload_experts": options.offload_experts,
        "moe_top_k": options.moe_top_k,
        "moe_min_k": options.moe_min_k,
        "moe_prune": options.moe_prune,
        "kernels": siphon_runtime::KERNELS_HASH,
    }))
}

fn weights_hash(dir: &std::path::Path) -> anyhow::Result<String> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut add = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    let config = dir.join("config.json");
    add(&std::fs::read(&config).with_context(|| format!("reading {}", config.display()))?);
    let mut files: Vec<(String, u64)> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .map(|e| {
            Ok((
                e.file_name().to_string_lossy().into_owned(),
                e.metadata()?.len(),
            ))
        })
        .collect::<std::io::Result<_>>()?;
    files.sort();
    for (name, size) in files {
        add(name.as_bytes());
        add(&size.to_le_bytes());
    }
    Ok(format!("{hash:016x}"))
}

fn shut_down(model: &Model, speculator: &mut Speculator, options: &Options) -> String {
    let Some(dir) = options.cache_dir.as_deref() else {
        return "engine stopped".to_owned();
    };
    let saved = cache_identity(options)
        .and_then(|identity| speculator.save_host_cache(model, dir, &identity));
    log_cache(speculator);
    match saved {
        Ok(s) => format!(
            "host cache: saved {} entries ({:.2} GiB) to {} in {:.1} s ({:.2} GB/s)",
            s.entries,
            s.bytes as f64 / f64::from(1u32 << 30),
            dir.display(),
            s.seconds,
            s.bytes as f64 / s.seconds.max(1e-9) / 1e9
        ),
        Err(e) => format!("host cache: saving to {} failed: {e:#}", dir.display()),
    }
}

fn model_sampling(job: &Job, greedy: bool) -> anyhow::Result<ModelSampling> {
    let s = effective_sampling(job, greedy);
    if s.is_greedy() {
        return Ok(ModelSampling::GREEDY);
    }
    ModelSampling::new(s.temperature, s.top_k, s.top_p, s.min_p, s.seed)
}

/// A request the Inkling 2 engine has taken.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent states of a request"
)]
struct Request {
    job: Job,
    stream: ActiveStream,
    sampling: ModelSampling,
    slot: usize,
    started: Instant,
    prefilled: usize,
    cached: usize,
    prefill_s: f64,
    next: Option<u32>,
    output: Vec<u32>,
    finish: Finish,
    done: bool,
    failed: bool,
    shared: bool,
    tier: Option<&'static str>,
    followed: bool,
    draft_ready: bool,
    stay_batched: bool,
    speculated: usize,
    batched: usize,
    rent: usize,
    kept: Kept,
    encodes: Encodes,
    since: Instant,
    parked: Option<usize>,
    parks: usize,
    parked_s: f64,
}

impl Request {
    fn new(mut job: Job, slot: usize, greedy: bool, metrics: &Arc<SchedulerMetrics>) -> Self {
        job.start();
        let _ = job.events.send(Event::Started);
        let (sampling, error) = match model_sampling(&job, greedy) {
            Ok(s) => (s, None),
            Err(e) => (ModelSampling::GREEDY, Some(e)),
        };
        let mut request = Self {
            job,
            stream: metrics.start(),
            sampling,
            slot,
            started: Instant::now(),
            prefilled: 0,
            cached: 0,
            prefill_s: 0.0,
            next: None,
            output: Vec::new(),
            finish: Finish::Length,
            done: false,
            failed: false,
            shared: false,
            tier: None,
            followed: false,
            draft_ready: false,
            stay_batched: false,
            speculated: 0,
            batched: 0,
            rent: 0,
            kept: None,
            encodes: Encodes::default(),
            since: Instant::now(),
            parked: None,
            parks: 0,
            parked_s: 0.0,
        };
        if let Some(e) = error {
            request.fail(&e);
        } else if request.job.cancelled() {
            request.fail(&anyhow::anyhow!(CANCELLED));
        }
        request
    }

    fn advance_prefill(&mut self, end: usize) {
        self.stream.metrics().prefill(end - self.prefilled);
        self.prefilled = end;
    }

    fn first_token(&mut self, token: u32, stop: &[u32]) {
        self.next = Some(token);
        self.done = self.take(&[token], stop).is_break();
        self.stream.set((!self.done).then_some(StreamPhase::Decode));
    }

    fn decode_tokens(&mut self, tokens: &[u32], stop: &[u32]) -> usize {
        let before = self.output.len();
        self.done = self.take(tokens, stop).is_break();
        if self.done {
            self.stream.set(None);
        }
        self.output.len() - before
    }

    fn position(&self) -> usize {
        if self.next.is_some() {
            self.job.prompt.len() + self.output.len() - 1
        } else {
            self.prefilled
        }
    }

    fn fed(&self) -> Vec<u32> {
        let key = self.job.key();
        if self.next.is_some() {
            let generated = &self.output[..self.output.len() - 1];
            key.iter().chain(generated).copied().collect()
        } else {
            key[..self.prefilled].to_vec()
        }
    }

    fn final_position(&self, capacity: usize) -> usize {
        (self.job.prompt.len() + self.job.max_tokens + MARGIN).min(capacity)
    }

    fn first_position(&self, capacity: usize) -> usize {
        (self.job.prompt.len() + HEADROOM).min(self.final_position(capacity))
    }

    fn take(&mut self, ids: &[u32], stop: &[u32]) -> ControlFlow<()> {
        if self.job.cancelled() {
            self.fail(&anyhow::anyhow!(CANCELLED));
            return ControlFlow::Break(());
        }
        let room = self.job.max_tokens - self.output.len();
        let (keep, finish) = scan_stop_tokens(ids, self.job.ignore_eos, stop, room);
        if keep > 0 {
            self.output.extend_from_slice(&ids[..keep]);
            if self
                .job
                .events
                .send(Event::from_tokens(&ids[..keep]))
                .is_err()
            {
                return ControlFlow::Break(());
            }
        }
        if let Some(reason) = finish {
            self.finish = reason;
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn finish(&self, detail: &str) {
        let decode_s = self.started.elapsed().as_secs_f64() - self.prefill_s;
        let events = &self.job.events;
        let images = match self.job.images.len() {
            0 => String::new(),
            n => {
                let stats = self.encodes.stats(&self.job.images, self.cached);
                format!(
                    ", {n} images: {} encoded in {:.0} ms, {} from the cache",
                    stats.encoded, stats.ms, stats.cached
                )
            }
        };
        let parks = if self.parks > 0 {
            format!(
                ", swapped out {} times for {:.2} s",
                self.parks, self.parked_s
            )
        } else {
            String::new()
        };
        let summary = format!(
            "{} speculated, {} batched steps{}{images}{parks}{detail}",
            self.speculated,
            self.batched,
            if self.shared {
                ", prompt copied from a sibling"
            } else {
                ""
            },
        );
        let tier = if self.shared {
            Some("copied")
        } else {
            self.tier
        };
        match self.job.log.upgrade() {
            Some(log) if !events.is_closed() => log.engine(tier, summary),
            _ => log!(
                "job: {}: client left after {} of {} tokens in {:.2} s ({} prompt tokens, \
                 {} cached): {summary}",
                self.job.label,
                self.output.len(),
                self.job.max_tokens,
                decode_s.max(0.0),
                self.job.prompt.len(),
                self.cached,
            ),
        }
        let _ = events.send(Event::Done(self.finish));
    }

    fn cached_from(&mut self, speculator: &Speculator, cached: usize) {
        self.cached = cached;
        let tier = speculator.last_prefix_tier().filter(|_| cached > 0);
        self.tier = tier.map(PrefixTier::name);
        if let Some(tier) = tier {
            self.stream.metrics().prefix_hit(
                tier,
                cached,
                speculator.last_prefix_restore_seconds(),
            );
        }
        let _ = self.job.events.send(Event::Cached(cached));
        let len = self.job.prompt.len();
        if len < LONG_PROMPT {
            return;
        }
        match tier {
            Some(tier) => log!(
                "job: {}: prefix cache hit, {} of {len} prompt tokens from the {} tier",
                self.job.label,
                self.cached,
                tier.name()
            ),
            None => log!(
                "job: {}: prefix cache miss, prefilling all {len} prompt tokens",
                self.job.label
            ),
        }
    }

    fn send_images(&self) {
        if !self.job.images.is_empty() {
            let stats = self.encodes.stats(&self.job.images, self.cached);
            let _ = self.job.events.send(Event::Images(stats));
        }
    }

    fn complete_prefill(&mut self, first: u32, stop: &[u32]) {
        self.kept = None;
        self.prefill_s = self.started.elapsed().as_secs_f64();
        self.send_images();
        self.first_token(first, stop);
    }

    fn fail(&mut self, e: &anyhow::Error) {
        log!("job failed: {}: {e:#}", self.job.label);
        let _ = self.job.events.send(Event::Failed(format!("{e:#}")));
        self.done = true;
        self.failed = true;
        self.stream.set(None);
    }
}

struct Sched<'a> {
    metrics: &'a Arc<SchedulerMetrics>,
    streams: usize,
    greedy: bool,
    floor: f64,
    piggyback_budget: Option<usize>,
    capacity: usize,
    group_by_confidence: bool,
}

#[expect(clippy::too_many_arguments, reason = "the engine thread's state")]
#[expect(
    clippy::too_many_lines,
    reason = "the engine thread's loop, top to bottom"
)]
fn run(
    mut model: Model,
    mut speculator: Speculator,
    mut tower: Tower,
    mut check: MemoryCheck,
    queue: &Receiver<Vec<Job>>,
    stop: &[u32],
    options: &Options,
    control: &Control,
) {
    let capacity = model.slot_capacity();
    let sched = Sched {
        metrics: &control.metrics,
        streams: options.streams,
        greedy: options.greedy,
        floor: options.decode_floor,
        piggyback_budget: options.piggyback_budget,
        capacity,
        group_by_confidence: options.group_by_confidence,
    };
    let streams = sched.streams;
    let mut waiting = VecDeque::new();
    let mut resumed = None;
    let mut rebuild = None;
    loop {
        let mut request = if let Some(request) = resumed.take() {
            request
        } else {
            if waiting.is_empty() {
                if let Some(report) = take_stopped(control) {
                    let _ = report.send(shut_down(&model, &mut speculator, options));
                    return;
                }
                let jobs = if streams == 1 {
                    queue.recv().ok()
                } else if rebuild.is_none()
                    && let Ok(jobs) = queue.recv_timeout(IDLE_DELAY)
                {
                    Some(jobs)
                } else if idle_rebuild(&mut model, &mut speculator, &mut rebuild) {
                    match queue.try_recv() {
                        Ok(jobs) => Some(jobs),
                        Err(TryRecvError::Empty) => continue,
                        Err(TryRecvError::Disconnected) => None,
                    }
                } else {
                    queue.recv().ok()
                };
                let Some(jobs) = jobs else { return };
                waiting.extend(jobs);
            }
            let Some(job) = waiting.pop_front() else {
                continue;
            };
            if job.events.is_closed() {
                continue;
            }
            if streams > 1 {
                while let Ok(jobs) = queue.try_recv() {
                    waiting.extend(jobs);
                }
                if !waiting.is_empty() {
                    waiting.push_front(job);
                    resumed = batched(
                        &mut model,
                        &mut speculator,
                        &mut tower,
                        Vec::new(),
                        &mut waiting,
                        queue,
                        stop,
                        &sched,
                        &mut rebuild,
                    );
                    check.after_job();
                    continue;
                }
            }
            let hit = speculator.prefix_lookup(&model, job.key(), speculator.prefill_chunk(), &[]);
            if streams > 1 && hit.is_some_and(|hit| !hit.draft) {
                waiting.push_front(job);
                resumed = batched(
                    &mut model,
                    &mut speculator,
                    &mut tower,
                    Vec::new(),
                    &mut waiting,
                    queue,
                    stop,
                    &sched,
                    &mut rebuild,
                );
                check.after_job();
                continue;
            }
            let request = Request::new(job, 0, sched.greedy, sched.metrics);
            if request.done {
                continue;
            }
            let end = request.first_position(capacity);
            let hit_slot = hit.and_then(|h| h.slot);
            let mut need =
                model.pages_for(end) + speculator.draft_pages_to(end) + model.ring_pages();
            if hit_slot == Some(0) {
                need = need.saturating_sub(model.slot_pages(0).unwrap_or(0));
            } else {
                need += model.pages_for(model.slot_position(0).unwrap_or(0));
            }
            let keep: Vec<usize> = hit_slot.into_iter().collect();
            let draft_hit = hit.is_some_and(|h| h.draft && h.slot.is_some());
            let reclaim = if draft_hit {
                Reclaim::Entries
            } else {
                Reclaim::Draft
            };
            make_room(&mut model, &mut speculator, need, &keep, reclaim);
            request
        };
        rebuild = None;
        let interrupt = (streams > 1).then_some((queue, &mut waiting));
        let ran = alone(
            &mut model,
            &mut speculator,
            &mut tower,
            &mut request,
            stop,
            capacity,
            interrupt,
        );
        match ran {
            Ok(true) => {
                if speculator.supports_batch_spec() {
                    if let Err(e) = speculator.sync_slot0_draft(&model) {
                        log!("syncing slot 0 DFlash 2 state failed: {e:#}");
                        speculator.follow(&model);
                        request.followed = true;
                    } else {
                        request.draft_ready = true;
                    }
                } else {
                    speculator.follow(&model);
                    request.followed = true;
                }
                resumed = batched(
                    &mut model,
                    &mut speculator,
                    &mut tower,
                    vec![request],
                    &mut waiting,
                    queue,
                    stop,
                    &sched,
                    &mut rebuild,
                );
            }
            Ok(false) => {}
            Err(e) => request.fail(&e),
        }
        check.after_job();
    }
}

fn premap_slot_headroom(
    model: &mut Model,
    slot: usize,
    position: usize,
    final_position: usize,
    reserve_pages: usize,
) {
    let Some(pool) = model.kv_pool() else {
        return;
    };
    let available = pool.free_pages().saturating_sub(reserve_pages);
    for chunks in [PREMAP_GROW_CHUNKS, 1] {
        let target = memory::decode_premap_target(position, final_position, MAP_POSITIONS, chunks);
        let Ok(need) = model.slot_pages_to(slot, target) else {
            return;
        };
        if need == 0 {
            return;
        }
        if need <= available {
            let _ = model.map_slot(slot, target);
            return;
        }
    }
}

fn release(model: &mut Model, speculator: &mut Speculator, slot: usize) {
    if let Err(e) = speculator.release_slot(model, slot) {
        log!("returning slot {slot}'s pages failed: {e:#}");
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Reclaim {
    Pages,
    Entries,
    Draft,
}

fn make_room(
    model: &mut Model,
    speculator: &mut Speculator,
    need: usize,
    keep: &[usize],
    reclaim: Reclaim,
) -> bool {
    let free = |m: &Model| m.kv_pool().map_or(usize::MAX, PagePool::free_pages);
    if free(model) >= need {
        return true;
    }
    if let Err(e) = speculator.release_dead_entries(model) {
        log!("returning the pages of dropped prefix cache entries failed: {e:#}");
    }
    if free(model) >= need {
        return true;
    }
    for slot in (0..model.slots()).filter(|s| !keep.contains(s)) {
        release(model, speculator, slot);
        if free(model) >= need {
            return true;
        }
    }
    if reclaim < Reclaim::Entries {
        return false;
    }
    for (slot, _) in speculator.evictable_slots(model, keep) {
        match speculator.evict_slot(model, slot, need) {
            Ok(()) => log_cache(speculator),
            Err(e) => log!("dropping slot {slot}'s cached prompt failed: {e:#}"),
        }
        if free(model) >= need {
            return true;
        }
    }
    if reclaim < Reclaim::Draft {
        return false;
    }
    match speculator.trim_draft(model) {
        Ok(0) => {}
        Ok(pages) => log!("KV pool: dropped the draft's {pages} pages"),
        Err(e) => log!("dropping the draft's pages failed: {e:#}"),
    }
    free(model) >= need
}

fn try_save_prefix(
    model: &mut Model,
    speculator: &mut Speculator,
    slot: usize,
    key: &[u32],
    chunk: usize,
    busy: &[usize],
) {
    if make_room(model, speculator, model.ring_pages(), busy, Reclaim::Draft) {
        if let Err(e) = speculator.save_prefix(model, slot, key, chunk, busy) {
            log!("keeping a prompt in the prefix cache failed: {e:#}");
        }
    } else {
        log!("no room in the KV pool to keep a prompt in the prefix cache");
    }
}

fn other_prefill_reserve(
    model: &Model,
    active: &[Request],
    exclude_slot: usize,
    capacity: usize,
) -> usize {
    active
        .iter()
        .filter(|o| o.slot != exclude_slot && !o.done && o.next.is_none())
        .map(|o| {
            let o_end = (o.job.prompt.len() + HEADROOM).min(capacity);
            (model.pages_for(o_end) + model.ring_pages())
                .saturating_sub(model.slot_pages(o.slot).unwrap_or(0))
        })
        .sum()
}

fn drop_dead_prefillers(active: &mut [Request]) {
    for r in active.iter_mut() {
        if r.next.is_some() || r.done {
            continue;
        }
        if r.job.events.is_closed() {
            r.done = true;
        } else if r.job.cancelled() {
            r.fail(&anyhow::anyhow!(CANCELLED));
        }
    }
}

fn decode_next_pages(model: &Model, r: &Request, batch_spec: bool) -> usize {
    let advance = if batch_spec && r.draft_ready {
        VERIFY_ROWS
    } else {
        1
    };
    model
        .slot_pages_to(r.slot, r.position() + advance)
        .unwrap_or(0)
}

fn ensure_decode_room(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut Vec<Request>,
    parked: &mut Vec<Request>,
) {
    let batch_spec = speculator.supports_batch_spec();
    while !room_for(model, speculator, active, parked, None, true, |m, a| {
        a.iter()
            .filter(|r| !r.done && r.next.is_some())
            .map(|r| decode_next_pages(m, r, batch_spec))
            .sum()
    }) {
        let Some(r) = active
            .iter_mut()
            .filter(|r| !r.done && r.next.is_some() && decode_next_pages(model, r, batch_spec) > 0)
            .max_by_key(|r| r.since)
        else {
            break;
        };
        r.fail(&anyhow::anyhow!("the KV pool is full"));
    }
}

fn quantum(model: &Model, positions: usize) -> f64 {
    let page = model.kv_pool().map_or(0, PagePool::page_bytes);
    let bytes = (model.pages_for(positions) * page) as f64;
    let swap = 2.0 * bytes / RESTORE_RATE;
    (swap * (1.0 - SWAP_SHARE) / SWAP_SHARE).max(MIN_QUANTUM)
}

fn victim(model: &Model, active: &[Request], spare: Option<usize>, force: bool) -> Option<usize> {
    let had_turn =
        |r: &Request| force || r.since.elapsed().as_secs_f64() >= quantum(model, r.position());
    let candidates = || {
        active
            .iter()
            .enumerate()
            .filter(|&(_, r)| Some(r.slot) != spare && !r.done && r.position() > 0 && had_turn(r))
    };
    candidates()
        .filter(|(_, r)| r.next.is_none())
        .max_by_key(|(_, r)| r.since)
        .or_else(|| candidates().min_by_key(|(_, r)| r.since))
        .map(|(i, _)| i)
}

fn park(model: &mut Model, speculator: &mut Speculator, r: &mut Request) -> bool {
    let fed = r.fed();
    let parked = speculator.park(model, r.slot, &fed, r.job.prompt.len());
    log_cache(speculator);
    match parked {
        Ok(Some(id)) => {
            if r.followed {
                speculator.forget();
                r.followed = false;
            }
            log!(
                "round robin: swapped out a request at position {} after {:.2} s",
                fed.len(),
                r.since.elapsed().as_secs_f64()
            );
            r.parked = Some(id);
            r.stream.set(Some(StreamPhase::Parked));
            r.kept = None;
            r.parks += 1;
            r.since = Instant::now();
            true
        }
        Ok(None) => false,
        Err(e) => {
            r.fail(&e);
            false
        }
    }
}

fn room_for(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut Vec<Request>,
    parked: &mut Vec<Request>,
    spare: Option<usize>,
    force: bool,
    need: impl Fn(&Model, &[Request]) -> usize,
) -> bool {
    loop {
        let pages = need(model, active);
        let free_pages = model.kv_pool().map_or(usize::MAX, PagePool::free_pages);
        if pages == 0 || free_pages >= pages {
            return true;
        }
        let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
        if make_room(model, speculator, pages, &busy, Reclaim::Draft) {
            return true;
        }
        let Some(v) = victim(model, active, spare, force) else {
            return false;
        };
        if !park(model, speculator, &mut active[v]) {
            return false;
        }
        parked.push(active.remove(v));
    }
}

fn growth(model: &Model, active: &[Request], capacity: usize) -> usize {
    active
        .iter()
        .filter(|r| !r.done)
        .map(|r| {
            model
                .pages_for(r.final_position(capacity))
                .saturating_sub(model.slot_pages(r.slot).unwrap_or(0))
        })
        .sum()
}

fn prefill_growth(model: &Model, active: &[Request], capacity: usize) -> usize {
    active
        .iter()
        .filter(|r| !r.done && r.next.is_none())
        .map(|r| {
            let end = (r.job.prompt.len() + HEADROOM).min(capacity);
            (model.pages_for(end) + model.ring_pages())
                .saturating_sub(model.slot_pages(r.slot).unwrap_or(0))
        })
        .sum()
}

fn admit(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut Vec<Request>,
    waiting: &mut VecDeque<Job>,
    parked: &mut Vec<Request>,
    sched: &Sched,
) {
    if waiting.is_empty() && parked.is_empty() {
        return;
    }
    let can_park = speculator.can_park();
    loop {
        waiting.retain(|j| !j.events.is_closed());
        parked.retain_mut(|r| {
            let gone = r.job.events.is_closed() || r.job.cancelled();
            if gone {
                if let Some(id) = r.parked.take() {
                    speculator.drop_parked(id);
                }
                if r.job.cancelled() {
                    r.fail(&anyhow::anyhow!(CANCELLED));
                }
            }
            !gone
        });
        if (waiting.is_empty() && parked.is_empty()) || (active.len() >= sched.streams && !can_park)
        {
            return;
        }
        let now = Instant::now();
        let waiting_meta: Vec<(Instant, usize)> =
            waiting.iter().map(|j| (j.queued, j.prompt.len())).collect();
        let parked_since: Vec<Instant> = parked.iter().map(|r| r.since).collect();
        let order = admit_order(now, &waiting_meta, &parked_since, AGE_LIMIT);
        let mut started = false;
        for (pick, firm) in order {
            let fits = pick_room(model, speculator, active, waiting, parked, pick, sched);
            let fits = fits
                || (can_park && {
                    let mut room = false;
                    while let Some(v) = victim(model, active, None, false) {
                        if !park(model, speculator, &mut active[v]) {
                            break;
                        }
                        parked.push(active.remove(v));
                        if pick_room(model, speculator, active, waiting, parked, pick, sched) {
                            room = true;
                            break;
                        }
                    }
                    room
                });
            if fits {
                start_pick(model, speculator, active, waiting, parked, pick, sched);
                started = true;
                break;
            }
            if firm {
                return;
            }
        }
        if !started {
            return;
        }
    }
}

fn pick_room(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &[Request],
    waiting: &VecDeque<Job>,
    parked: &[Request],
    pick: Pick,
    sched: &Sched,
) -> bool {
    if active.len() >= sched.streams {
        return false;
    }
    let can_park = speculator.can_park();
    let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
    let (positions, slot) = match pick {
        Pick::Waiting(i) => {
            let job = &waiting[i];
            let hit = speculator
                .prefix_lookup(model, job.key(), speculator.prefill_chunk(), &busy)
                .and_then(|h| h.slot);
            let end = if can_park {
                job.prompt.len() + HEADROOM
            } else {
                job.prompt.len() + job.max_tokens + MARGIN
            };
            (end, hit)
        }
        Pick::Parked(i) => (
            parked[i].position() + HEADROOM,
            speculator.return_slot(model, &busy),
        ),
    };
    let positions = positions.min(sched.capacity);
    let held = slot.map_or(0, |s| model.slot_pages(s).unwrap_or(0));
    let mine = (model.pages_for(positions) + model.ring_pages()).saturating_sub(held);
    let others = if can_park {
        prefill_growth(model, active, sched.capacity)
    } else {
        growth(model, active, sched.capacity)
    };
    let mut keep = busy;
    keep.extend(slot);
    make_room(model, speculator, mine + others, &keep, Reclaim::Draft)
}

fn start_pick(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut Vec<Request>,
    waiting: &mut VecDeque<Job>,
    parked: &mut Vec<Request>,
    pick: Pick,
    sched: &Sched,
) {
    let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
    match pick {
        Pick::Waiting(i) => {
            let Some(job) = waiting.remove(i) else { return };
            let mut request = Request::new(job, 0, sched.greedy, sched.metrics);
            if request.done {
                return;
            }
            let key = request.job.key();
            let claimed = speculator.claim_slot(model, key, speculator.prefill_chunk(), &busy);
            log_cache(speculator);
            match claimed {
                Ok((slot, cached)) => {
                    request.slot = slot;
                    request.prefilled = cached;
                    request.draft_ready = speculator.supports_batch_spec()
                        && (cached == 0 || speculator.slot_draft_committed(slot) == cached);
                    request.cached_from(speculator, cached);
                    active.push(request);
                }
                Err(e) => request.fail(&e),
            }
        }
        Pick::Parked(i) => {
            let mut r = parked.remove(i);
            let Some(id) = r.parked.take() else { return };
            let back = speculator.unpark(model, id, &busy);
            log_cache(speculator);
            match back {
                Ok((slot, position)) if position == r.position() => {
                    r.parked_s += r.since.elapsed().as_secs_f64();
                    log!(
                        "round robin: a request at position {position} returned to slot \
                         {slot} after {:.2} s",
                        r.since.elapsed().as_secs_f64()
                    );
                    r.slot = slot;
                    r.draft_ready = speculator.supports_batch_spec()
                        && speculator.slot_draft_committed(slot) == position;
                    r.since = Instant::now();
                    r.stream.set(Some(if r.next.is_some() {
                        StreamPhase::Decode
                    } else {
                        StreamPhase::Prefill
                    }));
                    active.push(r);
                }
                Ok((_, position)) => r.fail(&anyhow::anyhow!(
                    "a swapped-out request came back at position {position}, not {}",
                    r.position()
                )),
                Err(e) => r.fail(&e),
            }
        }
    }
}

fn prefill_alone(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    request: &mut Request,
    stop: &[u32],
) -> anyhow::Result<()> {
    let hidden = model.config().hidden_size;
    let chunk = speculator.prefill_chunk();
    let job = &request.job;
    let encodes = &mut request.encodes;
    let mut kept = None;
    let mut source = |start: usize, end: usize| {
        image_rows(tower, hidden, &job.images, &mut kept, encodes, (start, end))
    };
    let prompt = Prompt {
        tokens: &job.prompt,
        key: job.key(),
        images: if job.images.is_empty() {
            None
        } else {
            Some(&mut source)
        },
    };
    let (first, cached) =
        speculator.prefill_cached_with_progress(model, prompt, chunk, |tokens| {
            request.stream.metrics().prefill(tokens);
        })?;
    log_cache(speculator);
    request.cached_from(speculator, cached);
    request.prefilled = request.job.prompt.len();
    request.complete_prefill(first, stop);
    Ok(())
}

fn alone(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    request: &mut Request,
    stop: &[u32],
    capacity: usize,
    mut interrupt: Option<(&Receiver<Vec<Job>>, &mut VecDeque<Job>)>,
) -> anyhow::Result<bool> {
    model.set_sampling(request.sampling);
    if request.next.is_none() {
        prefill_alone(model, speculator, tower, request, stop)?;
    }
    let mut interrupted = false;
    let mut last = request.next.unwrap_or_default();
    let before = request.output.len();
    let started = Instant::now();
    if !request.done {
        let remaining = request.job.max_tokens - request.output.len();
        let final_position = request.final_position(capacity);
        let mut held = 0;
        let room = |model: &mut Model, speculator: &mut Speculator, end: usize| {
            if end <= held {
                return true;
            }
            let need = |m: &Model, s: &Speculator, to: usize| {
                m.slot_pages_to(0, to).unwrap_or(0) + s.draft_pages_to(to + MARGIN)
            };
            for to in [(end + HEADROOM).min(final_position).max(end), end] {
                let pages = need(model, speculator, to);
                if make_room(model, speculator, pages, &[0], Reclaim::Entries) {
                    let _ = model.map_slot(0, to);
                    held = to;
                    return true;
                }
            }
            log!("KV pool: full at position {}", model.position());
            false
        };
        let mut last_step = Instant::now();
        let generated =
            speculator.generate_with_room(model, remaining, Drafts::Dspark, room, |ids| {
                request.speculated += ids.len();
                let _ = request.job.events.send(Event::Round);
                last = ids.last().copied().unwrap_or(last);
                let now = Instant::now();
                let tokens = request.decode_tokens(ids, stop);
                request.stream.metrics().decode(1, tokens, now - last_step);
                if request.done {
                    return ControlFlow::Break(());
                }
                if let Some((queue, waiting)) = interrupt.as_mut()
                    && let Ok(jobs) = queue.try_recv()
                {
                    waiting.extend(jobs);
                    interrupted = true;
                    return ControlFlow::Break(());
                }
                last_step = Instant::now();
                ControlFlow::Continue(())
            });
        let stats = speculator.stats();
        request.stream.metrics().speculation(
            stats.proposed_tokens(),
            stats.accepted_tokens(),
            stats.stepped.len(),
        );
        generated?;
    }
    let stats = speculator.stats();
    let speculated = request.output.len() - before;
    let seconds = started.elapsed().as_secs_f64();
    let acceptance: Vec<String> = stats
        .acceptance()
        .iter()
        .map(|a| format!("{:.1}%", a * 100.0))
        .collect();
    let episode = format!(
        "speculated {speculated} tokens in {seconds:.2} s ({:.1} tok/s, {:.2} tokens per \
         round, {} plain steps, {} probes, draft {:.3} ms per round, acceptance by \
         position [{}])",
        speculated as f64 / seconds.max(1e-9),
        stats.tokens_per_round(),
        stats.stepped.len(),
        stats.probes,
        stats.draft.as_secs_f64() * 1e3 / (stats.rounds + stats.probes).max(1) as f64,
        acceptance.join(", "),
    );
    if interrupted {
        log!("{episode}, then batched from position {}", model.position());
        request.next = Some(last);
        return Ok(true);
    }
    request.finish(&format!(", last {episode}"));
    Ok(false)
}

fn log_cache(speculator: &mut Speculator) {
    for line in speculator.cache_notes() {
        log!("{line}");
    }
}

fn speculate_again(
    model: &mut Model,
    speculator: &mut Speculator,
    r: &mut Request,
) -> anyhow::Result<bool> {
    if r.draft_ready && speculator.supports_batch_spec() {
        let started = Instant::now();
        let from = r.slot;
        let position = model.slot_position(r.slot)?;
        let next = r.next.context("the request has no next token")?;
        speculator.resume_dflash2_slot(model, r.slot, next)?;
        r.slot = 0;
        model.stream().synchronize()?;
        log!(
            "speculating again (DFlash 2) at position {position} from slot {from}, {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        r.followed = false;
        return Ok(true);
    }
    if !r.followed {
        return Ok(false);
    }
    let started = Instant::now();
    let from = r.slot;
    let position = model.slot_position(r.slot)?;
    let next = r.next.context("the request has no next token")?;
    speculator.move_to_slot0(model, r.slot)?;
    r.slot = 0;
    speculator.resume(model, next)?;
    model.stream().synchronize()?;
    log!(
        "speculating again at position {position} from slot {from}, {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    r.followed = false;
    Ok(true)
}

fn step_rebuild(
    model: &mut Model,
    speculator: &mut Speculator,
    rebuild: &mut Rebuilding,
    prompt: Prompt<'_>,
    keep: &[usize],
    reclaim: Reclaim,
) -> Option<bool> {
    let (r, _) = rebuild.as_mut()?;
    let mut keep = keep.to_vec();
    keep.push(r.slot());
    let need = speculator.rebuild_pages(model, r, prompt.key);
    if !make_room(
        model,
        speculator,
        need,
        &keep,
        reclaim.min(Reclaim::Entries),
    ) {
        log!("no room in the KV pool to rebuild the draft");
        *rebuild = None;
        return None;
    }
    let (r, _) = rebuild.as_mut()?;
    let stepped = speculator.rebuild_step(model, r, prompt);
    log_cache(speculator);
    match stepped {
        Ok(done) => Some(done),
        Err(e) => {
            log!("rebuilding the draft failed: {e:#}");
            *rebuild = None;
            None
        }
    }
}

fn keep_rebuild(speculator: &Speculator, model: &Model, rebuild: &mut Rebuilding, key: &[u32]) {
    if rebuild
        .as_ref()
        .is_some_and(|(r, _)| !speculator.rebuild_live(model, r) || !key.starts_with(r.key()))
    {
        *rebuild = None;
    }
}

fn idle_rebuild(model: &mut Model, speculator: &mut Speculator, rebuild: &mut Rebuilding) -> bool {
    let vocab = model.config().vocab_size;
    let Some((slot, key)) = speculator.entry_to_rebuild(model, vocab) else {
        *rebuild = None;
        return false;
    };
    keep_rebuild(speculator, model, rebuild, &key);
    if rebuild.is_none() {
        let Some(scratch) = speculator.empty_slot(model, &[slot]) else {
            return false;
        };
        match speculator.start_rebuild(model, scratch) {
            Ok(r) => *rebuild = Some((r, Instant::now())),
            Err(e) => {
                log!("starting a draft rebuild failed: {e:#}");
                return false;
            }
        }
        log!(
            "idle: rebuilding the draft's state for the cached prompt of {} tokens in slot \
             {slot}, in slot {scratch}",
            key.len()
        );
    }
    let prompt = Prompt::text(&key);
    match step_rebuild(model, speculator, rebuild, prompt, &[slot], Reclaim::Pages) {
        Some(true) => {
            if let Some((_, started)) = rebuild.take() {
                log!(
                    "idle: the cached prompt of {} tokens has the draft's state, {:.2} s",
                    key.len(),
                    started.elapsed().as_secs_f64()
                );
            }
            true
        }
        Some(false) => true,
        None => false,
    }
}

fn rebuild_turn(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    active: &mut [Request],
    rebuild: &mut Rebuilding,
) -> bool {
    let [r] = active else {
        return false;
    };
    if r.next.is_none() || r.done || r.followed || r.stay_batched {
        return false;
    }
    let generated = &r.output[..r.output.len() - 1];
    let base_key = r.job.key();
    let key_len = base_key.len() + generated.len();
    if rebuild.as_ref().is_some_and(|(rb, _)| {
        !speculator.rebuild_live(model, rb) || !starts_with_chained(base_key, generated, rb.key())
    }) {
        *rebuild = None;
    }
    let done = rebuild.as_ref().map_or(0, |(rb, _)| rb.key().len());
    if r.rent * RENT_RATIO < key_len - done {
        return false;
    }
    if rebuild.is_none() {
        if speculator.following() {
            return false;
        }
        let Some(scratch) = speculator.idle_slot(model, &[r.slot]) else {
            return false;
        };
        match speculator.start_rebuild(model, scratch) {
            Ok(rb) => *rebuild = Some((rb, Instant::now())),
            Err(e) => {
                log!("starting a draft rebuild failed: {e:#}");
                return false;
            }
        }
        log!(
            "rebuilding the draft at position {key_len} of a request in slot {} after {} \
             batched steps, in slot {scratch}",
            r.slot,
            r.rent
        );
    }
    let mut tokens = Vec::with_capacity(r.job.prompt.len() + generated.len());
    tokens.extend_from_slice(&r.job.prompt);
    tokens.extend_from_slice(generated);
    let owned_key = r.job.key.as_deref().map(|k| {
        let mut buf = Vec::with_capacity(k.len() + generated.len());
        buf.extend_from_slice(k);
        buf.extend_from_slice(generated);
        buf
    });
    let key_slice: &[u32] = owned_key.as_deref().unwrap_or(&tokens);
    let hidden = model.config().hidden_size;
    let images = &r.job.images;
    let mut kept = None;
    let mut encodes = Encodes::default();
    let mut source = |start: usize, end: usize| {
        image_rows(tower, hidden, images, &mut kept, &mut encodes, (start, end))
    };
    let prompt = Prompt {
        tokens: &tokens,
        key: key_slice,
        images: if images.is_empty() {
            None
        } else {
            Some(&mut source)
        },
    };
    match step_rebuild(
        model,
        speculator,
        rebuild,
        prompt,
        &[r.slot],
        Reclaim::Entries,
    ) {
        Some(true) => {
            let Some((rb, started)) = rebuild.take() else {
                return true;
            };
            match speculator.follow_rebuilt(model, rb, &tokens) {
                Ok(()) => {
                    log!(
                        "rebuilt the draft at position {} in {:.2} s",
                        tokens.len(),
                        started.elapsed().as_secs_f64()
                    );
                    r.followed = true;
                }
                Err(e) => log!("following a rebuilt request failed: {e:#}"),
            }
            true
        }
        Some(false) => true,
        None => {
            r.stay_batched = true;
            false
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the scheduler's state and loop"
)]
fn batched(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    mut active: Vec<Request>,
    waiting: &mut VecDeque<Job>,
    queue: &Receiver<Vec<Job>>,
    stop: &[u32],
    sched: &Sched,
    rebuild: &mut Rebuilding,
) -> Option<Request> {
    let mut parked: Vec<Request> = Vec::new();
    let mut scratch = StepScratch::with_capacity(sched.streams);
    let mut synced = Instant::now();
    loop {
        while let Ok(jobs) = queue.try_recv() {
            waiting.extend(jobs);
        }
        admit(model, speculator, &mut active, waiting, &mut parked, sched);
        if active.is_empty() {
            if waiting.is_empty() && parked.is_empty() {
                return None;
            }
            if let Some(mut r) = parked.pop() {
                if let Some(id) = r.parked.take() {
                    speculator.drop_parked(id);
                }
                r.fail(&anyhow::anyhow!("the request no longer fits the KV pool"));
            } else if let Some(job) = waiting.pop_front() {
                let mut r = Request::new(job, 0, sched.greedy, sched.metrics);
                r.fail(&anyhow::anyhow!("the request does not fit the KV pool"));
            }
            continue;
        }
        if sched.piggyback_budget.is_some()
            && active.iter().any(|r| !r.done && r.next.is_some())
            && active.iter().any(|r| !r.done && r.next.is_none())
        {
            drop_dead_prefillers(&mut active);
            retire(model, speculator, &mut active);
            ensure_decode_room(model, speculator, &mut active, &mut parked);
            retire(model, speculator, &mut active);
            let batch_spec = speculator.supports_batch_spec();
            let spec_count = active
                .iter()
                .filter(|r| !r.done && r.next.is_some() && batch_spec && r.draft_ready)
                .count();
            let plain_count = active
                .iter()
                .filter(|r| !r.done && r.next.is_some() && !(batch_spec && r.draft_ready))
                .count();
            let carrier_rows = if spec_count > 0 {
                let chunk_len = spec_count.min(speculator.max_batch_spec_seqs());
                let max_w = (BATCH_VERIFY_MAX_ROWS / chunk_len).min(VERIFY_ROWS);
                chunk_len * max_w
            } else {
                plain_count
            };
            let now = Instant::now();
            let mut queued_order: Vec<usize> = (0..active.len()).collect();
            queued_order.sort_by_key(|&i| active[i].job.queued);
            let mut arrival_ranks = vec![0usize; active.len()];
            for (rank, &idx) in queued_order.iter().enumerate() {
                arrival_ranks[idx] = rank;
            }
            let candidates: Vec<PrefillCandidate> = active
                .iter()
                .enumerate()
                .map(|(i, r)| PrefillCandidate {
                    index: i,
                    slot: r.slot,
                    group: r.job.group,
                    prefilled: r.prefilled,
                    prompt_len: r.job.prompt.len(),
                    aged: now.duration_since(r.job.queued) >= AGE_LIMIT,
                    arrival_rank: arrival_ranks[i],
                    is_prefilling: r.next.is_none(),
                    alive: !r.done,
                })
                .collect();
            let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
            let mut pages_needed: usize = active
                .iter()
                .filter(|r| !r.done && r.next.is_some())
                .map(|r| decode_next_pages(model, r, batch_spec))
                .sum();
            let plan = piggyback::plan_piggyback(
                &candidates,
                carrier_rows,
                speculator.prefill_chunk(),
                sched.piggyback_budget,
                BATCH_ROWS,
                |c, end| {
                    let extra = model.slot_pages_to(c.slot, end).unwrap_or(0);
                    if make_room(
                        model,
                        speculator,
                        pages_needed + extra,
                        &busy,
                        Reclaim::Draft,
                    ) {
                        pages_needed += extra;
                        true
                    } else {
                        false
                    }
                },
            );
            if let TurnPlan::Piggyback { slices, .. } = plan {
                step_rows_hybrid(
                    model,
                    speculator,
                    tower,
                    &mut active,
                    &slices,
                    stop,
                    sched,
                    &mut scratch,
                );
                retire(model, speculator, &mut active);
                synced = Instant::now();
                continue;
            }
        }
        let prefill_budget = speculator.prefill_chunk();
        let mut prefilled_tokens = 0usize;
        loop {
            let n = prefill_chunk(model, speculator, tower, &mut active, &mut parked, stop);
            if n == 0 {
                break;
            }
            prefilled_tokens += n;
            retire(model, speculator, &mut active);
            if prefilled_tokens >= prefill_budget {
                break;
            }
            while let Ok(jobs) = queue.try_recv() {
                waiting.extend(jobs);
            }
            admit(model, speculator, &mut active, waiting, &mut parked, sched);
        }
        let chunked = prefilled_tokens > 0;
        if active.len() == 1 && waiting.is_empty() && parked.is_empty() {
            let mut arrived = false;
            while let Ok(jobs) = queue.try_recv() {
                waiting.extend(jobs);
                arrived = true;
            }
            if arrived {
                admit(model, speculator, &mut active, waiting, &mut parked, sched);
            }
        }
        let alone = waiting.is_empty() && parked.is_empty();
        let chunked =
            chunked || (alone && rebuild_turn(model, speculator, tower, &mut active, rebuild));
        if let [r] = active.as_mut_slice()
            && r.next.is_some()
            && !r.done
            && !r.stay_batched
            && alone
        {
            match speculate_again(model, speculator, r) {
                Ok(true) => return active.pop(),
                Ok(false) => {}
                Err(e) => {
                    log!("returning to speculation failed, staying batched: {e:#}");
                    speculator.forget();
                    r.followed = false;
                    r.draft_ready = false;
                    r.stay_batched = true;
                }
            }
        }
        let first_step = Instant::now();
        let mut steps = 0;
        loop {
            let batch_spec = speculator.supports_batch_spec();
            ensure_decode_room(model, speculator, &mut active, &mut parked);
            let total_immediate: usize = active
                .iter()
                .filter(|r| !r.done && r.next.is_some())
                .map(|r| decode_next_pages(model, r, batch_spec))
                .sum();
            if total_immediate > 0 {
                let mut remaining_immediate = total_immediate;
                for r in active.iter().filter(|r| !r.done && r.next.is_some()) {
                    let need = decode_next_pages(model, r, batch_spec);
                    if need > 0 {
                        remaining_immediate = remaining_immediate.saturating_sub(need);
                        let advance = if batch_spec && r.draft_ready {
                            VERIFY_ROWS
                        } else {
                            1
                        };
                        premap_slot_headroom(
                            model,
                            r.slot,
                            r.position() + advance,
                            r.final_position(sched.capacity),
                            remaining_immediate,
                        );
                    }
                }
            }
            let emitted = step_rows(model, speculator, &mut active, stop, sched, &mut scratch);
            if emitted == 0 {
                break;
            }
            retire(model, speculator, &mut active);
            steps += emitted;
            if !chunked || !floor_steps(sched.floor, steps, synced, first_step) {
                break;
            }
        }
        retire(model, speculator, &mut active);
        synced = Instant::now();
    }
}

fn floor_steps(floor: f64, steps: usize, synced: Instant, first_step: Instant) -> bool {
    let waited = first_step.duration_since(synced).as_secs_f64();
    let stepped = first_step.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "a few steps")]
    let behind = (steps as f64) < floor * (waited + stepped);
    behind && stepped < waited
}

fn retire(model: &mut Model, speculator: &mut Speculator, active: &mut Vec<Request>) {
    active.retain(|r| {
        if r.done {
            if r.followed {
                speculator.forget();
            }
            if !r.failed && r.next.is_some() {
                r.finish("");
            }
            if r.failed {
                release(model, speculator, r.slot);
            }
        }
        !r.done
    });
}

/// Runs one single-request prefill slice (`start..end`), handling optional vision image encoding
/// and batched-spec draft prefill vs plain model prefill.
#[expect(
    clippy::too_many_arguments,
    reason = "single-request prefill slice helper unifying main chunk and save-boundary tail"
)]
fn prefill_single_slice(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    r: &mut Request,
    start: usize,
    end: usize,
    chunk: usize,
    use_draft: bool,
    reset_draft: bool,
) -> anyhow::Result<u32> {
    let tokens = &r.job.prompt[start..end];
    if r.job.images.is_empty() {
        if use_draft {
            speculator.prefill_slot_batch(model, r.slot, tokens, None, chunk, reset_draft)
        } else {
            model.prefill_slot(r.slot, tokens, chunk)
        }
    } else {
        let hidden = model.config().hidden_size;
        let (images, kept, encodes) = (&r.job.images, &mut r.kept, &mut r.encodes);
        let mut source =
            |s: usize, e: usize| image_rows(tower, hidden, images, kept, encodes, (s, e));
        if use_draft {
            speculator.prefill_slot_batch(
                model,
                r.slot,
                tokens,
                Some(&mut source),
                chunk,
                reset_draft,
            )
        } else {
            model.prefill_slot_with_images(r.slot, tokens, chunk, &mut source)
        }
    }
}

/// Encodes overlapping images and runs one packed multi-request prefill pass over
/// `(active_index, end, need_first_token, reset_draft)`.
fn run_packed_prefill_pass(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    active: &mut [Request],
    items: &[(usize, usize, bool, bool)],
    chunk: usize,
    batch_spec: bool,
) -> Option<anyhow::Result<(Vec<Option<u32>>, usize)>> {
    let hidden = model.config().hidden_size;
    let mut encoded_images: Vec<Vec<ImageRows>> = Vec::with_capacity(items.len());
    for &(idx, end, _, _) in items {
        let r = &mut active[idx];
        let imgs = if r.job.images.is_empty() {
            Vec::new()
        } else {
            match image_rows(
                tower,
                hidden,
                &r.job.images,
                &mut r.kept,
                &mut r.encodes,
                (r.prefilled, end),
            ) {
                Ok(imgs) => imgs,
                Err(e) => {
                    r.fail(&e);
                    return None;
                }
            }
        };
        encoded_images.push(imgs);
    }
    let mut commit_draft = Vec::with_capacity(items.len());
    let mut reset_draft = Vec::with_capacity(items.len());
    let mut slices = Vec::with_capacity(items.len());
    let mut total_processed = 0usize;
    for (&(idx, end, need_first_token, reset), imgs) in items.iter().zip(encoded_images) {
        let r = &active[idx];
        total_processed += end - r.prefilled;
        commit_draft.push(batch_spec && r.draft_ready);
        reset_draft.push(reset);
        slices.push(PackedPrefill {
            slot: r.slot,
            tokens: &r.job.prompt[r.prefilled..end],
            images: imgs,
            need_first_token,
            sampling: r.sampling,
        });
    }
    let res = speculator.prefill_packed_batch(model, &slices, &commit_draft, &reset_draft, chunk);
    Some(res.map(|toks| (toks, total_processed)))
}

#[expect(
    clippy::too_many_lines,
    reason = "packed and single prefill chunk with taps, images, and prefix cache"
)]
fn prefill_chunk(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    active: &mut Vec<Request>,
    parked: &mut Vec<Request>,
    stop: &[u32],
) -> usize {
    if !active.iter().any(|r| r.next.is_none() && !r.done) {
        return 0;
    }
    let mut order: Vec<usize> = active
        .iter()
        .enumerate()
        .filter(|(_, r)| r.next.is_none() && !r.done)
        .map(|(i, _)| i)
        .collect();
    let now = Instant::now();
    let prio_key = |r: &Request| {
        if now.duration_since(r.job.queued) >= AGE_LIMIT {
            (0u8, Some(r.job.queued), 0usize)
        } else {
            (1u8, None, r.job.prompt.len() - r.prefilled)
        }
    };
    order.sort_by_key(|&i| prio_key(&active[i]));
    let first_slot = active[order[0]].slot;
    let chunk = speculator.prefill_chunk();
    let want = |m: &Model, r: &Request| {
        let end = (r.prefilled + chunk).min(r.job.prompt.len());
        m.slot_pages_to(r.slot, end).unwrap_or(0)
    };
    let room = room_for(
        model,
        speculator,
        active,
        parked,
        Some(first_slot),
        true,
        |m, a| {
            a.iter()
                .find(|r| r.slot == first_slot)
                .map_or(0, |r| want(m, r))
        },
    );
    let Some(i0) = active.iter().position(|r| r.slot == first_slot) else {
        return 0;
    };
    if !room {
        active[i0].fail(&anyhow::anyhow!("the KV pool is full"));
        return 1;
    }
    drop_dead_prefillers(active);
    let Some(i0) = active
        .iter()
        .position(|r| r.slot == first_slot && r.next.is_none() && !r.done)
    else {
        return 0;
    };

    let has_unprefilled_sibling = |active: &[Request], idx: usize| {
        let (slot, group) = (active[idx].slot, active[idx].job.group);
        active.iter().any(|other| {
            other.job.group == group
                && other.slot != slot
                && !other.done
                && other.next.is_none()
                && other.prefilled == 0
        })
    };

    let first_rem = active[i0].job.prompt.len() - active[i0].prefilled;
    let mut packed_slots = vec![first_slot];
    let mut packed_rows = first_rem.min(chunk);
    if first_rem < chunk && !has_unprefilled_sibling(active, i0) {
        let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
        let mut candidates: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|&(idx, r)| {
                idx != i0
                    && r.next.is_none()
                    && !r.done
                    && !has_unprefilled_sibling(active, idx)
                    && (r.job.prompt.len() - r.prefilled) <= chunk - packed_rows
            })
            .map(|(idx, _)| idx)
            .collect();
        candidates.sort_by_key(|&idx| prio_key(&active[idx]));
        let mut pages_needed = want(model, &active[i0]);
        for idx in candidates {
            let rem = active[idx].job.prompt.len() - active[idx].prefilled;
            if packed_rows + rem > chunk || packed_slots.len() >= BATCH_ROWS {
                continue;
            }
            let extra_pages = want(model, &active[idx]);
            if extra_pages == 0
                || make_room(
                    model,
                    speculator,
                    pages_needed + extra_pages,
                    &busy,
                    Reclaim::Draft,
                )
            {
                pages_needed += extra_pages;
                packed_rows += rem;
                packed_slots.push(active[idx].slot);
            }
        }
    }

    let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
    let capacity = model.slot_capacity();

    if packed_slots.len() >= 2 {
        let batch_spec = speculator.supports_batch_spec();
        let indices: Vec<usize> = packed_slots
            .iter()
            .filter_map(|&slot| active.iter().position(|r| r.slot == slot))
            .collect();
        let mut planned = Vec::with_capacity(indices.len());
        let mut pass_items = Vec::with_capacity(indices.len());
        for &idx in &indices {
            let r = &active[idx];
            let start = r.prefilled;
            let len = r.job.prompt.len();
            let boundary = prefix_boundary(len);
            let raw_end = (start + chunk).min(len);
            let split_for_save = boundary > r.cached && start < boundary && raw_end == len;
            let end = if split_for_save { boundary } else { raw_end };
            if end == len || split_for_save {
                let other_reserve = other_prefill_reserve(model, active, r.slot, capacity);
                premap_slot_headroom(
                    model,
                    r.slot,
                    len,
                    r.final_position(capacity),
                    other_reserve,
                );
            }
            planned.push((idx, end, len, boundary, split_for_save));
            pass_items.push((idx, end, end == len, start == 0));
        }
        let Some(pass_res) = run_packed_prefill_pass(
            model,
            speculator,
            tower,
            active,
            &pass_items,
            chunk,
            batch_spec,
        ) else {
            return 1;
        };
        match pass_res {
            Ok((tokens, mut total_processed)) => {
                let mut split_indices = Vec::new();
                for ((idx, end, len, boundary, split_for_save), first) in
                    planned.into_iter().zip(tokens)
                {
                    let slot = active[idx].slot;
                    active[idx].advance_prefill(end);
                    if end == boundary && end > active[idx].cached {
                        try_save_prefix(
                            model,
                            speculator,
                            slot,
                            active[idx].job.key(),
                            chunk,
                            &busy,
                        );
                    }
                    if split_for_save {
                        split_indices.push(idx);
                    } else if end == len
                        && let Some(first) = first
                    {
                        active[idx].complete_prefill(first, stop);
                    }
                }
                if !split_indices.is_empty() {
                    let tail_items: Vec<(usize, usize, bool, bool)> = split_indices
                        .iter()
                        .map(|&idx| (idx, active[idx].job.prompt.len(), true, false))
                        .collect();
                    if let Some(tail_res) = run_packed_prefill_pass(
                        model,
                        speculator,
                        tower,
                        active,
                        &tail_items,
                        chunk,
                        batch_spec,
                    ) {
                        match tail_res {
                            Ok((tail_tokens, tail_n)) => {
                                total_processed += tail_n;
                                for (idx, first) in split_indices.into_iter().zip(tail_tokens) {
                                    let len = active[idx].job.prompt.len();
                                    active[idx].advance_prefill(len);
                                    if let Some(first) = first {
                                        active[idx].complete_prefill(first, stop);
                                    }
                                }
                            }
                            Err(e) => {
                                for idx in split_indices {
                                    active[idx].fail(&e);
                                }
                            }
                        }
                    }
                }
                log_cache(speculator);
                return total_processed.max(1);
            }
            Err(e) => {
                for &idx in &indices {
                    active[idx].fail(&e);
                }
                return 1;
            }
        }
    }

    let i = i0;
    let slot_i = active[i].slot;
    let other_reserve = other_prefill_reserve(model, active, slot_i, capacity);
    let r = &mut active[i];
    let len = r.job.prompt.len();
    let boundary = prefix_boundary(len);
    let raw_end = (r.prefilled + chunk).min(len);
    let split_for_save = boundary > r.cached && r.prefilled < boundary && raw_end == len;
    let end = if split_for_save { boundary } else { raw_end };
    if raw_end == len {
        premap_slot_headroom(
            model,
            r.slot,
            len,
            r.final_position(capacity),
            other_reserve,
        );
    }
    let start = r.prefilled;
    let mut processed = end - start;
    model.set_sampling(r.sampling);
    let use_draft = r.draft_ready && speculator.supports_batch_spec();
    let mut first = match prefill_single_slice(
        model,
        speculator,
        tower,
        r,
        start,
        end,
        chunk,
        use_draft,
        start == 0,
    ) {
        Ok(first) => first,
        Err(e) => {
            r.fail(&e);
            return processed.max(1);
        }
    };
    r.advance_prefill(end);
    if end == boundary && end > r.cached {
        try_save_prefix(model, speculator, slot_i, active[i].job.key(), chunk, &busy);
    }
    let final_end = if split_for_save {
        let r = &mut active[i];
        match prefill_single_slice(
            model, speculator, tower, r, boundary, len, chunk, use_draft, false,
        ) {
            Ok(tok) => {
                first = tok;
                processed += len - boundary;
                r.advance_prefill(len);
                len
            }
            Err(e) => {
                r.fail(&e);
                log_cache(speculator);
                return processed.max(1);
            }
        }
    } else {
        end
    };
    log_cache(speculator);
    if final_end == len {
        active[i].complete_prefill(first, stop);
        share_prefill(model, speculator, active, i, stop);
    }
    processed.max(1)
}

fn share_prefill(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    from: usize,
    stop: &[u32],
) {
    let (slot, group, len, draft_ready) = {
        let r = &active[from];
        (r.slot, r.job.group, r.job.prompt.len(), r.draft_ready)
    };
    let copy_draft = draft_ready && speculator.supports_batch_spec();
    let siblings = active.iter_mut().filter(|r| {
        r.job.group == group && r.slot != slot && !r.done && r.next.is_none() && r.prefilled == 0
    });
    for r in siblings {
        let copied = model.move_slot(slot, r.slot).and_then(|()| {
            if copy_draft {
                speculator.copy_slot_draft(model, slot, r.slot)?;
            }
            model.redraw_slot(r.slot, r.sampling)
        });
        match copied {
            Ok(first) => {
                r.prefilled = len;
                r.shared = true;
                r.draft_ready = copy_draft;
                r.prefill_s = r.started.elapsed().as_secs_f64();
                r.first_token(first, stop);
            }
            Err(e) => r.fail(&e),
        }
    }
}

struct StepScratch {
    spec_indices: Vec<usize>,
    plain_indices: Vec<usize>,
    slots: Vec<usize>,
    anchors: Vec<u32>,
    spec_samplings: Vec<ModelSampling>,
    rows: Vec<(usize, u32)>,
    plain_samplings: Vec<ModelSampling>,
}

impl StepScratch {
    fn with_capacity(streams: usize) -> Self {
        Self {
            spec_indices: Vec::with_capacity(streams),
            plain_indices: Vec::with_capacity(streams),
            slots: Vec::with_capacity(streams),
            anchors: Vec::with_capacity(streams),
            spec_samplings: Vec::with_capacity(streams),
            rows: Vec::with_capacity(streams),
            plain_samplings: Vec::with_capacity(streams),
        }
    }
}

fn partition_decoders(
    active: &[Request],
    batch_spec: bool,
    spec_indices: &mut Vec<usize>,
    plain_indices: &mut Vec<usize>,
) {
    spec_indices.clear();
    plain_indices.clear();
    for (idx, r) in active.iter().enumerate() {
        if r.done || r.next.is_none() {
            continue;
        }
        if batch_spec && r.draft_ready {
            spec_indices.push(idx);
        } else {
            plain_indices.push(idx);
        }
    }
}

fn apply_spec_verdicts(
    active: &mut [Request],
    chunk: &[usize],
    verdicts: Vec<Verdict>,
    stop: &[u32],
    dispatch: &mut DecodeStep,
) -> usize {
    let mut min_emitted = usize::MAX;
    for (&idx, verdict) in chunk.iter().zip(verdicts) {
        let r = &mut active[idx];
        dispatch.proposed += verdict.tokens.len() - 1;
        dispatch.accepted += verdict.accepted;
        let emitted = verdict.emitted();
        min_emitted = min_emitted.min(emitted.len());
        r.speculated += emitted.len();
        let _ = r.job.events.send(Event::Round);
        r.next = Some(verdict.next());
        dispatch.tokens += r.decode_tokens(&emitted, stop);
    }
    min_emitted
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared plain-decode token commit loop across plain and hybrid passes"
)]
fn apply_plain_tokens(
    model: &Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    indices: &[usize],
    tokens: Vec<u32>,
    alone_plain: bool,
    stop: &[u32],
    dispatch: &mut DecodeStep,
) {
    for (row, (&idx, token)) in indices.iter().zip(tokens).enumerate() {
        let r = &mut active[idx];
        if r.followed
            && let Err(e) = speculator.keep_batched(model, row, token)
        {
            log!("the draft stops following a request: {e:#}");
            speculator.forget();
            r.followed = false;
        }
        dispatch.fallback_steps += 1;
        r.batched += 1;
        if alone_plain {
            r.rent += 1;
        }
        r.next = Some(token);
        dispatch.tokens += r.decode_tokens(&[token], stop);
    }
}

fn dispatch_spec_chunk(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    chunk: &[usize],
    stop: &[u32],
    metrics: &SchedulerMetrics,
    scratch: &mut StepScratch,
) -> usize {
    let width = (BATCH_VERIFY_MAX_ROWS / chunk.len()).min(VERIFY_ROWS);
    scratch.slots.clear();
    scratch.anchors.clear();
    scratch.spec_samplings.clear();
    for &i in chunk {
        scratch.slots.push(active[i].slot);
        scratch.anchors.push(active[i].next.unwrap_or_default());
        scratch.spec_samplings.push(active[i].sampling);
    }
    let mut dispatch = DecodeStep::new(chunk.len());
    let min_emitted = match speculator.speculate_batch_round(
        model,
        &scratch.slots,
        &scratch.anchors,
        &scratch.spec_samplings,
        width,
    ) {
        Ok(verdicts) => apply_spec_verdicts(active, chunk, verdicts, stop, &mut dispatch),
        Err(e) => {
            speculator.invalidate_batch_draft();
            for &idx in chunk {
                active[idx].fail(&e);
            }
            1
        }
    };
    dispatch.record(metrics);
    min_emitted
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared plain batched decode dispatcher for step_rows and hybrid tail"
)]
fn dispatch_plain_chunk(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    indices: &[usize],
    alone_plain: bool,
    stop: &[u32],
    metrics: &SchedulerMetrics,
    scratch: &mut StepScratch,
) {
    scratch.rows.clear();
    scratch.plain_samplings.clear();
    for &i in indices {
        scratch
            .rows
            .push((active[i].slot, active[i].next.unwrap_or_default()));
        scratch.plain_samplings.push(active[i].sampling);
    }
    let mut dispatch = DecodeStep::new(scratch.rows.len());
    match model.step_batch_sampled(&scratch.rows, &scratch.plain_samplings) {
        Ok(next) => {
            apply_plain_tokens(
                model,
                speculator,
                active,
                indices,
                next,
                alone_plain,
                stop,
                &mut dispatch,
            );
        }
        Err(e) => {
            for &idx in indices {
                active[idx].fail(&e);
            }
        }
    }
    dispatch.record(metrics);
}

fn step_rows(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    stop: &[u32],
    sched: &Sched,
    scratch: &mut StepScratch,
) -> usize {
    let group_by_confidence = sched.group_by_confidence;
    let batch_spec = speculator.supports_batch_spec();
    partition_decoders(
        active,
        batch_spec,
        &mut scratch.spec_indices,
        &mut scratch.plain_indices,
    );
    if scratch.spec_indices.is_empty() && scratch.plain_indices.is_empty() {
        return 0;
    }
    let mut min_emitted = usize::MAX;
    if !scratch.spec_indices.is_empty() {
        let max_seqs = speculator.max_batch_spec_seqs();
        let spec_chunks: Vec<Vec<usize>> =
            if group_by_confidence || scratch.spec_indices.len() > max_seqs {
                let candidates: Vec<(usize, usize, Option<f32>)> = scratch
                    .spec_indices
                    .iter()
                    .map(|&i| {
                        let slot = active[i].slot;
                        (i, slot, speculator.batch_slot_confidence(slot))
                    })
                    .collect();
                group_spec_chunks(&candidates, max_seqs, group_by_confidence)
            } else {
                vec![scratch.spec_indices.clone()]
            };
        for chunk in &spec_chunks {
            let m = dispatch_spec_chunk(
                model,
                speculator,
                active,
                chunk,
                stop,
                sched.metrics,
                scratch,
            );
            min_emitted = min_emitted.min(m);
        }
    }
    if !scratch.plain_indices.is_empty() {
        let plain_indices = scratch.plain_indices.clone();
        let alone_plain = plain_indices.len() == 1 && scratch.spec_indices.is_empty();
        dispatch_plain_chunk(
            model,
            speculator,
            active,
            &plain_indices,
            alone_plain,
            stop,
            sched.metrics,
            scratch,
        );
        min_emitted = min_emitted.min(1);
    }
    if min_emitted == usize::MAX {
        0
    } else {
        min_emitted.max(1)
    }
}

fn finish_piggybacked_prefills(
    model: &mut Model,
    speculator: &mut Speculator,
    active: &mut [Request],
    slices: &[PiggybackSlice],
    tokens: &[Option<u32>],
    chunk: usize,
    stop: &[u32],
) {
    let busy: Vec<usize> = active.iter().map(|r| r.slot).collect();
    for (s, &first) in slices.iter().zip(tokens) {
        active[s.index].advance_prefill(s.end);
        if s.hits_prefix_boundary && s.end > active[s.index].cached {
            try_save_prefix(
                model,
                speculator,
                s.slot,
                active[s.index].job.key(),
                chunk,
                &busy,
            );
        }
        if s.finishes_prompt
            && let Some(first) = first
        {
            active[s.index].complete_prefill(first, stop);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "encodes images, dispatches hybrid verify or hybrid decode, handles overflow"
)]
fn step_rows_hybrid(
    model: &mut Model,
    speculator: &mut Speculator,
    tower: &mut Tower,
    active: &mut [Request],
    slices: &[PiggybackSlice],
    stop: &[u32],
    sched: &Sched,
    scratch: &mut StepScratch,
) {
    let batch_spec = speculator.supports_batch_spec();
    let mut spec_indices = Vec::new();
    let mut plain_indices = Vec::new();
    partition_decoders(active, batch_spec, &mut spec_indices, &mut plain_indices);
    if spec_indices.is_empty() && plain_indices.is_empty() {
        return;
    }
    let hidden = model.config().hidden_size;
    let mut live_slices = Vec::with_capacity(slices.len());
    let mut encoded_images = Vec::with_capacity(slices.len());
    for &s in slices {
        let r = &mut active[s.index];
        if r.done || r.next.is_some() {
            continue;
        }
        let imgs = if r.job.images.is_empty() {
            Vec::new()
        } else {
            match image_rows(
                tower,
                hidden,
                &r.job.images,
                &mut r.kept,
                &mut r.encodes,
                (s.start, s.end),
            ) {
                Ok(imgs) => imgs,
                Err(e) => {
                    r.fail(&e);
                    continue;
                }
            }
        };
        live_slices.push(s);
        encoded_images.push(imgs);
    }
    if live_slices.is_empty() {
        let _ = step_rows(model, speculator, active, stop, sched, scratch);
        return;
    }
    let chunk = speculator.prefill_chunk();
    let mut commit_draft = Vec::with_capacity(live_slices.len());
    let mut reset_draft = Vec::with_capacity(live_slices.len());
    let mut packed_slices = Vec::with_capacity(live_slices.len());
    for (&s, imgs) in live_slices.iter().zip(encoded_images) {
        let r = &active[s.index];
        commit_draft.push(batch_spec && r.draft_ready);
        reset_draft.push(s.start == 0);
        packed_slices.push(PackedPrefill {
            slot: s.slot,
            tokens: &r.job.prompt[s.start..s.end],
            images: imgs,
            need_first_token: s.finishes_prompt,
            sampling: r.sampling,
        });
    }
    if spec_indices.is_empty() {
        let rows: Vec<(usize, u32)> = plain_indices
            .iter()
            .map(|&i| (active[i].slot, active[i].next.unwrap_or_default()))
            .collect();
        let sampling: Vec<ModelSampling> =
            plain_indices.iter().map(|&i| active[i].sampling).collect();
        let mut dispatch = DecodeStep::new(rows.len());
        let result = speculator.step_hybrid_batch(
            model,
            &rows,
            &sampling,
            &packed_slices,
            &commit_draft,
            &reset_draft,
            chunk,
        );
        drop(packed_slices);
        match result {
            Ok(res) => {
                apply_plain_tokens(
                    model,
                    speculator,
                    active,
                    &plain_indices,
                    res.decode_tokens,
                    false,
                    stop,
                    &mut dispatch,
                );
                dispatch.record(sched.metrics);
                finish_piggybacked_prefills(
                    model,
                    speculator,
                    active,
                    &live_slices,
                    &res.prefill_tokens,
                    chunk,
                    stop,
                );
            }
            Err(e) => {
                dispatch.record(sched.metrics);
                for &idx in &plain_indices {
                    active[idx].fail(&e);
                }
                for &s in &live_slices {
                    active[s.index].fail(&e);
                }
            }
        }
    } else {
        let max_seqs = speculator.max_batch_spec_seqs();
        let (first_chunk, rest_spec) = spec_indices.split_at(spec_indices.len().min(max_seqs));
        let width = (BATCH_VERIFY_MAX_ROWS / first_chunk.len()).min(VERIFY_ROWS);
        let slots: Vec<usize> = first_chunk.iter().map(|&i| active[i].slot).collect();
        let anchors: Vec<u32> = first_chunk
            .iter()
            .map(|&i| active[i].next.unwrap_or_default())
            .collect();
        let samplings: Vec<ModelSampling> =
            first_chunk.iter().map(|&i| active[i].sampling).collect();
        let mut dispatch = DecodeStep::new(first_chunk.len());
        let result = speculator.speculate_hybrid_round(
            model,
            &slots,
            &anchors,
            &samplings,
            width,
            &packed_slices,
            &commit_draft,
            &reset_draft,
            chunk,
        );
        drop(packed_slices);
        match result {
            Ok(res) => {
                let _ = apply_spec_verdicts(active, first_chunk, res.verdicts, stop, &mut dispatch);
                dispatch.record(sched.metrics);
                finish_piggybacked_prefills(
                    model,
                    speculator,
                    active,
                    &live_slices,
                    &res.prefill_tokens,
                    chunk,
                    stop,
                );
            }
            Err(e) => {
                dispatch.record(sched.metrics);
                speculator.invalidate_batch_draft();
                for &idx in first_chunk {
                    active[idx].fail(&e);
                }
                for &s in &live_slices {
                    active[s.index].fail(&e);
                }
            }
        }
        for extra in rest_spec.chunks(max_seqs) {
            let _ = dispatch_spec_chunk(
                model,
                speculator,
                active,
                extra,
                stop,
                sched.metrics,
                scratch,
            );
        }
        if !plain_indices.is_empty() {
            dispatch_plain_chunk(
                model,
                speculator,
                active,
                &plain_indices,
                false,
                stop,
                sched.metrics,
                scratch,
            );
        }
    }
    log_cache(speculator);
}
