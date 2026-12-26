//! Architecture auto-dispatch registry (`ModelRegistry` / `ArchDispatch`) backed by
//! [`siphon::DecoderArchSpec::from_hf_config_json`].
//!
//! Automatically dispatches all supported generic decoder checkpoints (`llama`, `qwen2`,
//! `qwen3`, `gemma2`, `gemma3`, `mistral`, `muse_glimmer`, `nemotron_h`, `mistral5`,
//! `deepseek_v41`) through [`siphon_runtime::decoder_engine::GenericDecoderEngine`].

use std::path::Path;

use anyhow::Result;
use siphon::DecoderArchSpec;

use super::{
    Engine, Options,
    batch::{LoopOptions, start_continuous_batch_with_hook},
};
use crate::serve::log::log;

/// Resolved serving/benchmark execution route for a checkpoint directory or `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum ArchDispatch {
    /// Generic static-dispatch decoder (`llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `mistral`,
    /// `muse_glimmer`, `nemotron_h`, `mistral5`, `deepseek_v41`).
    GenericDecoder(Box<DecoderArchSpec>),
    /// Recognized architecture whose operator family (e.g. generic MoE) does not yet have a
    /// native execution backend.
    Unsupported {
        /// Normalized architecture name from `DecoderArchSpec`.
        arch: String,
        /// Human-readable reason explaining why native dispatch is unavailable.
        reason: String,
    },
}

impl ArchDispatch {
    /// Short architecture label for logging and diagnostics.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::GenericDecoder(spec) => spec.arch_name.as_str(),
            Self::Unsupported { arch, .. } => arch.as_str(),
        }
    }
}

/// Auto-dispatch registry mapping Hugging Face / Siphon checkpoints to runtime engines.
pub struct ModelRegistry;

impl ModelRegistry {
    /// Decoder families automatically served by `GenericDecoderEngine`.
    #[must_use]
    pub const fn supported_dense_arches() -> &'static [&'static str] {
        &[
            "llama",
            "qwen2",
            "qwen3",
            "gemma2",
            "gemma3",
            "mistral",
            "muse_glimmer",
            "nemotron_h",
            "mistral5",
            "deepseek_v41",
            "hy_v4_flash",
        ]
    }

    /// Inspects `<model_dir>/config.json` (or `params.json`) and resolves the runtime dispatch route.
    pub fn resolve_dir(model_dir: &Path) -> Result<ArchDispatch> {
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        Ok(Self::resolve_arch_spec(spec))
    }

    /// Parses raw `config.json` text and resolves the runtime dispatch route.
    pub fn resolve_config_str(config_json: &str) -> Result<ArchDispatch> {
        let spec = DecoderArchSpec::from_hf_config_str(config_json)?;
        Ok(Self::resolve_arch_spec(spec))
    }

    /// Maps a validated [`DecoderArchSpec`] to its [`ArchDispatch`] route.
    #[must_use]
    pub fn resolve_arch_spec(spec: DecoderArchSpec) -> ArchDispatch {
        if spec.is_generic_decoder_supported() {
            ArchDispatch::GenericDecoder(Box::new(spec))
        } else {
            let reason = if spec.has_moe() {
                format!(
                    "architecture `{}` uses MoE layers not yet supported by GenericDecoderEngine",
                    spec.arch_name
                )
            } else {
                format!(
                    "architecture `{}` uses non-dense-GQA layers not yet supported by GenericDecoderEngine",
                    spec.arch_name
                )
            };
            ArchDispatch::Unsupported {
                arch: spec.arch_name,
                reason,
            }
        }
    }
}

fn start_generic_engine<B, F>(
    thread_name: &'static str,
    backend_label: &'static str,
    options: &Options,
    stop: Vec<u32>,
    load: F,
) -> Result<Engine>
where
    B: siphon_runtime::decoder_engine::DecoderBackend + 'static,
    F: FnOnce(
            &Options,
        ) -> Result<(
            siphon_runtime::decoder_engine::GenericDecoderEngine<B>,
            String,
        )> + Send
        + 'static,
{
    let queue_len = options.queue.max(1);
    let loop_options = LoopOptions {
        greedy: options.greedy,
        think_reserve: None,
        decode_floor: options.decode_floor,
    };
    let opts = options.clone();

    start_continuous_batch_with_hook(
        thread_name,
        queue_len,
        loop_options,
        stop,
        move || {
            let (mut model, extra) = load(&opts)?;
            let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            log!(
                "Generic {backend_label} engine ready: {} ({}L, {}){extra} | streams={} | weights={gib:.2} GiB | context={}",
                model.arch_spec().arch_name,
                model.arch_spec().layers.len(),
                model.device_name(),
                model.max_batch(),
                model.capacity(),
            );
            start_host_cache(&mut model, &opts);
            let cap = model.capacity();
            let max_batch = model.max_batch();
            Ok((model, cap, max_batch))
        },
        |_, _| {},
    )
}

/// Applies `--host-cache` to `model` and logs what is active.
fn start_host_cache<B: siphon_runtime::decoder_engine::DecoderBackend>(
    model: &mut siphon_runtime::decoder_engine::GenericDecoderEngine<B>,
    opts: &Options,
) {
    use siphon_runtime::decoder_engine::HostCacheConfig;

    if opts.cache_dir.is_some() || opts.disk_cache > 0 {
        log!(
            "warning: --cache-dir and --disk-cache have no effect, the host cache is only kept in memory"
        );
    }
    if opts.host_cache == Some(0) || opts.prefix_entries == 0 {
        log!("host cache: off");
        return;
    }
    let config = HostCacheConfig {
        max_bytes: opts.host_cache,
        ttl: (!opts.prefix_ttl.is_zero()).then_some(opts.prefix_ttl),
        replica_count: opts.host_cache_replicas.max(1),
        ..HostCacheConfig::default()
    };
    if model.set_host_cache(Some(config)) {
        log!(
            "host cache: up to {:.2} GiB for conversations that lose their stream{}",
            model.host_cache_budget() as f64 / (1024.0 * 1024.0 * 1024.0),
            if opts.host_cache.is_none() {
                " (automatic, set it with --host-cache)"
            } else {
                ""
            }
        );
    } else {
        log!(
            "{}host cache: not supported for {} here, a conversation that loses its stream is prefilled again",
            if opts.host_cache.is_some() {
                "warning: --host-cache has no effect. "
            } else {
                ""
            },
            model.arch_spec().arch_name,
        );
    }
}

fn resolve_serve_dense_quant(
    opts: &Options,
) -> (
    siphon_runtime::decoder_engine::DenseWeightQuant,
    Option<siphon_runtime::decoder_engine::DenseWeightQuant>,
) {
    use siphon_runtime::decoder_engine::DenseWeightQuant;
    let dense_quant = if opts.auto_weights || !opts.weights_explicit {
        DenseWeightQuant::Native
    } else if opts.nvfp4_weights_all {
        DenseWeightQuant::Nvfp4All
    } else if opts.nvfp4_weights {
        DenseWeightQuant::Nvfp4
    } else if opts.fp8_weights {
        DenseWeightQuant::Fp8
    } else {
        DenseWeightQuant::Native
    };
    let lm_head_quant = match opts.lm_head.as_deref() {
        Some("bf16") => Some(DenseWeightQuant::Native),
        Some("fp8") => Some(DenseWeightQuant::Fp8),
        Some("nvfp4") => Some(DenseWeightQuant::Nvfp4),
        _ => None,
    };
    (dense_quant, lm_head_quant)
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
struct ServeDecoderLoadPlan<'a> {
    load_opts: siphon_runtime::decoder_engine::DecoderLoadOptions<'a>,
    dflash_desc: String,
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn resolve_serve_decoder_opts<'a>(
    opts: &'a Options,
    arch_name: &str,
    default_cap: usize,
    mg_default_cap: usize,
    max_streams: usize,
) -> ServeDecoderLoadPlan<'a> {
    use siphon::DecoderKvMode;
    use siphon_runtime::decoder_engine::DecoderLoadOptions;

    let is_mg = arch_name == "muse_glimmer";
    let capacity = if is_mg {
        opts.capacity.unwrap_or(mg_default_cap).max(4096)
    } else {
        opts.capacity.unwrap_or(default_cap).max(2048)
    };
    let max_batch = opts.streams.clamp(1, max_streams);
    let kv_mode = if opts.kv.eq_ignore_ascii_case("bf16") {
        DecoderKvMode::Bf16
    } else if opts.kv.eq_ignore_ascii_case("nvfp4") || is_mg {
        DecoderKvMode::Nvfp4
    } else {
        DecoderKvMode::Bf16
    };
    let spec_base = opts
        .spec_mode
        .split(':')
        .next()
        .unwrap_or(&opts.spec_mode)
        .to_ascii_lowercase();
    let use_draft = !opts.draft.eq_ignore_ascii_case("off")
        && !opts.draft.eq_ignore_ascii_case("none")
        && !matches!(spec_base.as_str(), "none" | "lookup");
    let dflash_dir = if !use_draft {
        None
    } else if let Some(dir) = opts.dfly2.as_deref() {
        Some(dir)
    } else if matches!(spec_base.as_str(), "auto" | "dfly2" | "dfly2+lookup")
        && siphon::Dfly2Spec::is_dfly2_dir(&opts.model_dir)
    {
        Some(opts.model_dir.as_path())
    } else {
        opts.drafter.as_deref()
    };
    let dflash_desc = dflash_dir.map_or_else(
        || "off".to_owned(),
        |p| {
            if siphon::Dfly2Spec::is_dfly2_dir(p) {
                "dfly2.1".to_owned()
            } else {
                p.file_name().map_or_else(
                    || p.display().to_string(),
                    |s| s.to_string_lossy().into_owned(),
                )
            }
        },
    );
    let (lora_dir, lora_scale) = match &opts.lora {
        Some(spec) => (Some(spec.path.as_path()), spec.scale * opts.lora_scale),
        None => (None, opts.lora_scale),
    };
    let (dense_quant, lm_head_quant) = resolve_serve_dense_quant(opts);
    ServeDecoderLoadPlan {
        load_opts: DecoderLoadOptions {
            capacity,
            max_batch,
            kv_mode,
            dflash_dir,
            device_ordinal: opts.gpu_index,
            stage: None,
            lora_dir,
            lora_scale,
            dense_quant,
            lm_head_quant,
            max_layers: None,
        },
        dflash_desc,
    }
}

/// Loads any standard dense HF checkpoint on portable multi-threaded CPU via
/// `GenericCpuDecoderModel` and spawns Siphon's continuous-batching serving worker thread.
pub(super) fn start_generic_cpu(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericCpuDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine("siphon-generic-cpu", "CPU", options, stop, move |opts| {
        use siphon_runtime::decoder_engine::DecoderLoadOptions;

        let capacity = opts.capacity.unwrap_or(8_192).max(1024);
        let streams = opts.streams.clamp(1, 16);
        let (lora_dir, lora_scale) = match &opts.lora {
            Some(spec) => (Some(spec.path.as_path()), spec.scale * opts.lora_scale),
            None => (None, opts.lora_scale),
        };
        let (dense_quant, lm_head_quant) = resolve_serve_dense_quant(opts);
        let load_opts = DecoderLoadOptions::bf16(capacity, streams)
            .with_lora(lora_dir, lora_scale)
            .with_dense_quant(dense_quant)
            .with_lm_head_quant(lm_head_quant);
        let model = GenericCpuDecoderModel::load_with_options(&opts.model_dir, load_opts)
            .with_context(|| format!("loading generic CPU model `{arch_name}`"))?;
        Ok((model, String::new()))
    })
}

/// Loads any standard dense or MoE HF checkpoint on native AMD ROCm / HIP via
/// `GenericRocmDecoderModel` and spawns Siphon's continuous-batching serving worker thread.
#[cfg(target_os = "linux")]
pub(super) fn start_generic_rocm(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericRocmDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine("siphon-generic-rocm", "ROCm", options, stop, move |opts| {
        let plan = resolve_serve_decoder_opts(opts, &arch_name, 16_384, 32_768, 16);
        let model = GenericRocmDecoderModel::load_with_options(&opts.model_dir, plan.load_opts)
            .with_context(|| format!("loading generic ROCm model `{arch_name}`"))?;
        let extra = format!(" | kv={:?} | dflash2={}", model.kv_mode(), plan.dflash_desc);
        Ok((model, extra))
    })
}

/// Loads any standard dense HF checkpoint on cross-platform Vulkan 1.3 via
/// `GenericVulkanDecoderModel` and spawns Siphon's continuous-batching serving worker thread.
#[cfg(feature = "vulkan")]
pub(super) fn start_generic_vulkan(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericVulkanDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine(
        "siphon-generic-vulkan",
        "Vulkan",
        options,
        stop,
        move |opts| {
            let capacity = opts.capacity.unwrap_or(16_384).max(2048);
            let streams = opts.streams.clamp(1, 8);
            let model = GenericVulkanDecoderModel::load(&opts.model_dir, capacity, streams)
                .with_context(|| format!("loading generic Vulkan model `{arch_name}`"))?;
            Ok((model, String::new()))
        },
    )
}

/// Loads any standard dense HF checkpoint (or Muse Glimmer 1.5 with optional hybrid NVFP4 KV and
/// `DFlash-2` drafter) on Apple Silicon Metal via `GenericMetalDecoderModel` and spawns Siphon's
/// continuous-batching serving worker thread.
#[cfg(target_os = "macos")]
pub(super) fn start_generic_metal(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericMetalDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine(
        "siphon-generic-metal",
        "Metal",
        options,
        stop,
        move |opts| {
            anyhow::ensure!(
                opts.vision.is_none(),
                "--vision is not yet supported on the Apple Silicon Metal generic decoder backend"
            );
            let plan = resolve_serve_decoder_opts(opts, &arch_name, 16_384, 32_768, 8);
            let model =
                GenericMetalDecoderModel::load_with_options(&opts.model_dir, plan.load_opts)
                    .with_context(|| format!("loading generic Metal model `{arch_name}`"))?;
            let extra = format!(" | kv={:?} | dflash2={}", model.kv_mode(), plan.dflash_desc);
            Ok((model, extra))
        },
    )
}

/// Loads any dense GQA checkpoint (standard HF dense models and Muse Glimmer 1.5 with optional
/// hybrid NVFP4 KV, `DFlash-2` drafter, and `--vision`) on NVIDIA CUDA via
/// `GenericCudaDecoderModel` and spawns Siphon's continuous-batching serving worker thread.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) fn start_generic_cuda(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericCudaDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine("siphon-generic-cuda", "CUDA", options, stop, move |opts| {
        let plan = resolve_serve_decoder_opts(opts, &arch_name, 32_768, 65_536, 16);
        let mut model = GenericCudaDecoderModel::load_with_options(&opts.model_dir, plan.load_opts)
            .with_context(|| format!("loading generic CUDA model `{arch_name}`"))?;
        if opts.vision.is_some() {
            model
                .attach_vision(&opts.model_dir)
                .with_context(|| format!("loading CUDA vision encoder for `{arch_name}`"))?;
        }
        let peak_suffix = model.vram_budget().map_or_else(String::new, |budget| {
            let peak_gib = budget.worst_case_peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            format!(" | worst_case_peak_bound={peak_gib:.2} GiB")
        });
        let extra = format!(
            " | kv={:?} | dflash2={} | vision={}{peak_suffix}",
            model.kv_mode(),
            plan.dflash_desc,
            if model.has_vision() { "on" } else { "off" },
        );
        Ok((model, extra))
    })
}

/// Loads any dense GQA/MoE checkpoint sharded across `2..=8` local NVIDIA CUDA GPUs via
/// `GenericTpCudaDecoderModel` and spawns Siphon's continuous-batching serving worker thread.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) fn start_generic_tp_cuda(
    options: &Options,
    stop: Vec<u32>,
    spec: &DecoderArchSpec,
    devices: Vec<usize>,
) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::GenericTpCudaDecoderModel;

    let arch_name = spec.arch_name.clone();
    start_generic_engine(
        "siphon-generic-tp-cuda",
        "CUDA-TP",
        options,
        stop,
        move |opts| {
            anyhow::ensure!(
                opts.vision.is_none(),
                "--vision is not yet supported with CUDA tensor parallelism (--parallel tp)"
            );
            let plan = resolve_serve_decoder_opts(opts, &arch_name, 32_768, 65_536, 16);
            anyhow::ensure!(
                plan.load_opts.dflash_dir.is_none(),
                "DFlash-2 speculative drafter is not yet supported with CUDA tensor parallelism (--parallel tp)"
            );
            let model = GenericTpCudaDecoderModel::load_with_options(
                &opts.model_dir,
                &devices,
                plan.load_opts,
            )
            .with_context(|| {
                format!("loading CUDA TP model `{arch_name}` across devices {devices:?}")
            })?;
            let extra = format!(
                " | tp={} ({}) | kv={:?}",
                model.backend().world_size(),
                if model.backend().is_p2p() {
                    "P2P"
                } else {
                    "HostPinned"
                },
                model.kv_mode(),
            );
            Ok((model, extra))
        },
    )
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(super) fn start_generic_tp_cuda(
    _options: &Options,
    _stop: Vec<u32>,
    _spec: &DecoderArchSpec,
    _devices: Vec<usize>,
) -> Result<Engine> {
    anyhow::bail!(
        "tensor parallelism (--parallel tp) currently requires NVIDIA CUDA on Linux or Windows"
    )
}

/// Configuration for loading a local multi-device, remote TCP, or hybrid
/// [`siphon_runtime::PipelineDecoderEngine`].
pub(crate) struct PipelineLoadConfig<'a> {
    pub model_dir: &'a Path,
    pub spec: &'a DecoderArchSpec,
    pub backend: siphon::BackendKind,
    pub devices: &'a [usize],
    pub default_device: usize,
    pub pp_peers: &'a [String],
    pub pp_transport: siphon_runtime::RdmaTransport,
    pub wire_fmt: siphon_runtime::ActivationWireFormat,
    pub layer_split: &'a [usize],
    pub local_layers: Option<(usize, usize)>,
    pub capacity: usize,
    pub max_batch: usize,
    pub kv_mode: siphon::DecoderKvMode,
    pub cpu_ram_bytes: u64,
    pub peer_specs: &'a [laminar_core::graph::placement::HostHardwareSpec],
}

#[expect(
    clippy::too_many_lines,
    reason = "dispatches local pipeline stage creation across CUDA, ROCm, Metal, Vulkan, and CPU backends"
)]
fn spawn_one_local_stage(
    cfg: &PipelineLoadConfig<'_>,
    idx: usize,
    stage: siphon_runtime::StageRange,
    dev_ord: usize,
) -> Result<siphon_runtime::decoder_engine::transport::PendingLocalStage> {
    use siphon_runtime::{
        CpuDecoderBackend, LocalChannelTransport, decoder_engine::DecoderLoadOptions,
    };

    let dir = cfg.model_dir.to_path_buf();
    let name = format!("stage{idx}-dev{dev_ord}");
    let (capacity, max_batch, kv_mode, wire_fmt) =
        (cfg.capacity, cfg.max_batch, cfg.kv_mode, cfg.wire_fmt);

    match cfg.backend {
        siphon::BackendKind::Cpu => LocalChannelTransport::spawn_async(
            name,
            move || {
                let opts = DecoderLoadOptions::bf16(capacity, max_batch)
                    .with_kv_mode(kv_mode)
                    .with_device(dev_ord)
                    .with_stage(stage);
                CpuDecoderBackend::load_with_options(&dir, opts)
            },
            wire_fmt,
        ),
        siphon::BackendKind::Metal => {
            #[cfg(target_os = "macos")]
            {
                LocalChannelTransport::spawn_async(
                    name,
                    move || {
                        let opts = DecoderLoadOptions::bf16(capacity, max_batch)
                            .with_kv_mode(kv_mode)
                            .with_device(dev_ord)
                            .with_stage(stage);
                        siphon_runtime::decoder_engine::MetalDecoderBackend::load_with_options(
                            &dir, opts,
                        )
                    },
                    wire_fmt,
                )
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (dir, name, capacity, max_batch, kv_mode, wire_fmt);
                anyhow::bail!("Metal pipeline stage requires macOS with Apple Silicon");
            }
        }
        siphon::BackendKind::Cuda => {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                LocalChannelTransport::spawn_async(
                    name,
                    move || {
                        let opts = DecoderLoadOptions::bf16(capacity, max_batch)
                            .with_kv_mode(kv_mode)
                            .with_device(dev_ord)
                            .with_stage(stage);
                        siphon_runtime::decoder_engine::CudaDecoderBackend::load_with_options(
                            &dir, opts,
                        )
                    },
                    wire_fmt,
                )
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            {
                let _ = (dir, name, capacity, max_batch, kv_mode, wire_fmt);
                anyhow::bail!("CUDA pipeline stage requires Linux or Windows with an NVIDIA GPU");
            }
        }
        siphon::BackendKind::Rocm => {
            #[cfg(target_os = "linux")]
            {
                LocalChannelTransport::spawn_async(
                    name,
                    move || {
                        let opts = DecoderLoadOptions::bf16(capacity, max_batch)
                            .with_kv_mode(kv_mode)
                            .with_device(dev_ord)
                            .with_stage(stage);
                        siphon_runtime::decoder_engine::RocmDecoderBackend::load_with_options(
                            &dir, opts,
                        )
                    },
                    wire_fmt,
                )
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (dir, name, capacity, max_batch, kv_mode, wire_fmt);
                anyhow::bail!("ROCm pipeline stage requires Linux with an AMD ROCm GPU");
            }
        }
        siphon::BackendKind::Vulkan => {
            #[cfg(feature = "vulkan")]
            {
                LocalChannelTransport::spawn_async(
                    name,
                    move || {
                        let opts = DecoderLoadOptions::bf16(capacity, max_batch)
                            .with_kv_mode(kv_mode)
                            .with_device(dev_ord)
                            .with_stage(stage);
                        siphon_runtime::decoder_engine::VulkanDecoderBackend::load_with_options(
                            &dir, opts,
                        )
                    },
                    wire_fmt,
                )
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = (dir, name, capacity, max_batch, kv_mode, wire_fmt);
                anyhow::bail!(
                    "Vulkan pipeline stage requires building siphon with `--features vulkan`"
                );
            }
        }
    }
}

fn spawn_local_pipeline_stages(
    cfg: &PipelineLoadConfig<'_>,
    stage_ranges: &[siphon_runtime::StageRange],
    device_ordinals: &[usize],
) -> Result<Vec<Box<dyn siphon_runtime::decoder_engine::StageTransport>>> {
    anyhow::ensure!(
        stage_ranges.len() == device_ordinals.len(),
        "local stage count ({}) != local device count ({})",
        stage_ranges.len(),
        device_ordinals.len()
    );

    let mut pending = Vec::with_capacity(stage_ranges.len());
    for (idx, (&stage, &dev_ord)) in stage_ranges.iter().zip(device_ordinals.iter()).enumerate() {
        pending.push(spawn_one_local_stage(cfg, idx, stage, dev_ord)?);
    }

    let mut stages: Vec<Box<dyn siphon_runtime::decoder_engine::StageTransport>> =
        Vec::with_capacity(pending.len());
    for p in pending {
        stages.push(Box::new(p.wait_ready()?));
    }
    Ok(stages)
}

fn build_local_prefix_stages(
    prefix_layers: usize,
    total_layers: usize,
    num_local_stages: usize,
    layer_split: &[usize],
    num_remote_stages: usize,
) -> Result<Vec<siphon_runtime::StageRange>> {
    use siphon_runtime::StageRange;

    anyhow::ensure!(
        num_local_stages > 0 && num_local_stages <= prefix_layers,
        "local stage count ({num_local_stages}) must be in 1..={prefix_layers}"
    );
    let counts: Vec<usize> = if layer_split.is_empty() {
        let base = prefix_layers / num_local_stages;
        let rem = prefix_layers % num_local_stages;
        (0..num_local_stages)
            .map(|i| base + usize::from(i < rem))
            .collect()
    } else {
        anyhow::ensure!(
            layer_split.len() == num_local_stages
                || layer_split.len() == num_local_stages + num_remote_stages,
            "--layer-split count ({}) must match local stage count ({num_local_stages}) or total stage count ({})",
            layer_split.len(),
            num_local_stages + num_remote_stages
        );
        let local = &layer_split[..num_local_stages];
        let sum: usize = local.iter().sum();
        anyhow::ensure!(
            sum == prefix_layers,
            "local --layer-split sum ({sum}) must match first --pp-peers start layer ({prefix_layers})"
        );
        for (i, &c) in local.iter().enumerate() {
            anyhow::ensure!(c > 0, "--layer-split stage {i} must own at least 1 layer");
        }
        local.to_vec()
    };

    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(counts.len());
    for (i, c) in counts.into_iter().enumerate() {
        let end = cursor + c;
        let stage = StageRange {
            start_layer: cursor,
            end_layer: end,
            total_layers,
            has_embed: i == 0,
            has_lm_head: false,
        };
        stage.validate()?;
        out.push(stage);
        cursor = end;
    }
    Ok(out)
}

fn connect_remote_or_hybrid_stages(
    cfg: &PipelineLoadConfig<'_>,
    total_layers: usize,
) -> Result<Vec<Box<dyn siphon_runtime::decoder_engine::StageTransport>>> {
    use anyhow::Context as _;
    use siphon_runtime::decoder_engine::StageTransport;

    let mut remote_stages: Vec<Box<dyn StageTransport>> = Vec::with_capacity(cfg.pp_peers.len());
    for addr in cfg.pp_peers {
        let transport = cfg.pp_transport.connect_stage(addr).with_context(|| {
            format!(
                "connecting to pipeline worker peer {addr} via --pp-transport {}",
                cfg.pp_transport.as_str()
            )
        })?;
        remote_stages.push(transport);
    }

    let first_peer_start = remote_stages[0].handshake().stage.start_layer;
    if let Some((start, end)) = cfg.local_layers {
        anyhow::ensure!(
            start == 0,
            "coordinator --layers must start at 0 when paired with --pp-peers, got {start}..{end}"
        );
        anyhow::ensure!(
            first_peer_start > 0,
            "--layers {start}..{end} cannot be combined with --pp-peers when the first peer already starts at layer 0"
        );
        anyhow::ensure!(
            end == first_peer_start,
            "coordinator --layers 0..{end} must end where the first --pp-peers worker starts ({first_peer_start})"
        );
    }

    if first_peer_start == 0 {
        return Ok(remote_stages);
    }

    let local_devices: Vec<usize> = if cfg.devices.is_empty() {
        vec![cfg.default_device]
    } else {
        cfg.devices.to_vec()
    };
    let local_ranges = build_local_prefix_stages(
        first_peer_start,
        total_layers,
        local_devices.len(),
        cfg.layer_split,
        remote_stages.len(),
    )?;
    let mut combined = spawn_local_pipeline_stages(cfg, &local_ranges, &local_devices)?;
    combined.extend(remote_stages);
    Ok(combined)
}

/// Constructs a [`siphon_runtime::PipelineDecoderEngine`] from local multi-device stages,
/// remote `--pp-peers` TCP workers, or a hybrid of local prefix stage(s) + remote peers.
pub(crate) fn load_generic_pipeline(
    cfg: &PipelineLoadConfig<'_>,
) -> Result<siphon_runtime::PipelineDecoderEngine> {
    use siphon_runtime::{PipelineDecoderEngine, StageRange};

    anyhow::ensure!(
        cfg.spec.is_generic_decoder_supported(),
        "pipeline parallelism currently supports generic decoder checkpoints ({}); got `{}`",
        ModelRegistry::supported_dense_arches().join(", "),
        cfg.spec.arch_name
    );
    let total_layers = cfg.spec.layers.len();

    let stages = if cfg.pp_peers.is_empty() {
        anyhow::ensure!(
            cfg.devices.len() >= 2,
            "local pipeline parallelism requires at least 2 --devices (or --pp-peers)"
        );
        let stage_ranges = if cfg.layer_split.is_empty() {
            let counts = crate::plan::placement::auto_layer_split(
                cfg.spec,
                cfg.devices.len(),
                cfg.capacity,
                cfg.cpu_ram_bytes,
                cfg.peer_specs,
            )?;
            StageRange::split_by_counts(&counts)?
        } else {
            anyhow::ensure!(
                cfg.layer_split.len() == cfg.devices.len(),
                "--layer-split count ({}) must match --devices count ({})",
                cfg.layer_split.len(),
                cfg.devices.len()
            );
            let ranges = StageRange::split_by_counts(cfg.layer_split)?;
            let covered = ranges.last().map_or(0, |r| r.end_layer);
            anyhow::ensure!(
                covered == total_layers,
                "--layer-split sum ({covered}) must equal model total layers ({total_layers})"
            );
            ranges
        };
        spawn_local_pipeline_stages(cfg, &stage_ranges, cfg.devices)?
    } else {
        connect_remote_or_hybrid_stages(cfg, total_layers)?
    };

    PipelineDecoderEngine::from_stages(
        cfg.spec.clone(),
        stages,
        cfg.wire_fmt,
        cfg.capacity,
        cfg.max_batch,
    )
}

/// Loads a pipeline-parallel generic decoder across local `--devices` and/or remote `--pp-peers`
/// and spawns Siphon's continuous-batching serving worker thread.
pub(super) fn start_generic_pipeline(options: &Options, stop: Vec<u32>) -> Result<Engine> {
    use anyhow::Context as _;
    use siphon::DecoderKvMode;

    let spec = DecoderArchSpec::from_hf_config_json(&options.model_dir)?;
    anyhow::ensure!(
        spec.is_generic_decoder_supported(),
        "pipeline parallelism in `siphon serve` currently supports generic decoder checkpoints ({}); got `{}`",
        ModelRegistry::supported_dense_arches().join(", "),
        spec.arch_name
    );

    start_generic_engine(
        "siphon-generic-pp",
        "Pipeline",
        options,
        stop,
        move |opts| {
            let is_mg = spec.arch_name == "muse_glimmer";
            let (default_cap, max_streams) = match opts.backend {
                siphon::BackendKind::Cuda => (if is_mg { 65_536 } else { 32_768 }, 16),
                siphon::BackendKind::Rocm => (if is_mg { 32_768 } else { 16_384 }, 16),
                siphon::BackendKind::Metal => (if is_mg { 32_768 } else { 16_384 }, 8),
                siphon::BackendKind::Vulkan => (16_384, 8),
                siphon::BackendKind::Cpu => (8_192, 16),
            };
            let capacity = opts.capacity.unwrap_or(default_cap).max(2048);
            let max_batch = opts.streams.clamp(1, max_streams);
            let kv_mode = if opts.kv.eq_ignore_ascii_case("bf16") {
                DecoderKvMode::Bf16
            } else if opts.kv.eq_ignore_ascii_case("nvfp4") || is_mg {
                DecoderKvMode::Nvfp4
            } else {
                DecoderKvMode::Bf16
            };
            let peer_specs = crate::plan::placement::parse_peer_hardware_specs(&opts.peer_specs)?;
            let model = load_generic_pipeline(&PipelineLoadConfig {
                model_dir: &opts.model_dir,
                spec: &spec,
                backend: opts.backend,
                devices: &opts.devices,
                default_device: opts.gpu_index,
                pp_peers: &opts.pp_peers,
                pp_transport: opts.pp_transport,
                wire_fmt: opts.pp_compress,
                layer_split: &opts.layer_split,
                local_layers: None,
                capacity,
                max_batch,
                kv_mode,
                cpu_ram_bytes: opts.cpu_ram_bytes,
                peer_specs: &peer_specs,
            })
            .with_context(|| format!("loading pipeline model `{}`", spec.arch_name))?;
            let extra = format!(
                " | stages={} | wire={:?} | kv={:?}",
                model.backend().num_stages(),
                model.backend().wire_format(),
                model.kv_mode(),
            );
            Ok((model, extra))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies ModelRegistry routing across Llama 3, Qwen 3, Qwen 3 MoE, Gemma 3, Mistral, Muse Glimmer, Qwen 4, and Mistral 5"
    )]
    fn model_registry_dispatches_flagship_and_standard_hf_architectures() {
        // Llama 3 -> GenericDecoder
        let llama = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128256
            }"#,
        )
        .unwrap();
        assert!(matches!(llama, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "llama"));

        // Qwen 3 -> GenericDecoder
        let qwen3 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 151936
            }"#,
        )
        .unwrap();
        assert!(matches!(qwen3, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "qwen3"));

        // Gemma 3 -> GenericDecoder (SWA+Global hybrid)
        let gemma3 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "gemma3",
                "text_config": {
                    "model_type": "gemma3_text",
                    "hidden_size": 3840,
                    "intermediate_size": 15360,
                    "num_hidden_layers": 12,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 256,
                    "vocab_size": 262208,
                    "sliding_window": 1024
                }
            }"#,
        )
        .unwrap();
        assert!(matches!(gemma3, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "gemma3"));

        // Mistral Dense -> GenericDecoder
        let mistral = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "mistral",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32768,
                "sliding_window": 4096
            }"#,
        )
        .unwrap();
        assert!(matches!(mistral, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "mistral"));

        // Qwen 3 MoE -> Unsupported (cleanly parsed, MoE not yet in GenericDecoderEngine)
        let qwen3_moe = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "moe_intermediate_size": 768,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "vocab_size": 151936,
                "num_experts": 128,
                "num_experts_per_tok": 8
            }"#,
        )
        .unwrap();
        assert!(
            matches!(qwen3_moe, ArchDispatch::Unsupported { ref arch, .. } if arch == "qwen3_moe")
        );

        // Muse Glimmer -> GenericDecoder (52L dense SWA+NoPE GQA)
        let mg = ModelRegistry::resolve_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        assert!(matches!(mg, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "muse_glimmer"));

        // Qwen 4 MoE -> parsed cleanly by DecoderArchSpec::from_qwen4; awaits GenericDecoderEngine GDN/QSA support
        let q4 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "qwen4_moe",
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 2,
                    "vocab_size": 248320,
                    "eos_token_id": 248044,
                    "layer_types": ["linear_attention", "full_attention"],
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "rms_norm_eps": 1e-6,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "indexer_n_heads": 4,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 128,
                    "indexer_compress_ratio": 4,
                    "indexer_budget": 2048,
                    "linear_conv_kernel_dim": 4,
                    "linear_num_key_heads": 16,
                    "linear_key_head_dim": 128,
                    "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512
                }
            }"#,
        )
        .unwrap();
        assert!(matches!(q4, ArchDispatch::Unsupported { ref arch, .. } if arch == "qwen4_moe"));

        // Mistral 5 -> GenericDecoder (wide residual + GDP + DSA + latent MoE)
        let m5 = ModelRegistry::resolve_config_str(
            r#"{
                "dim": 3072,
                "n_layers": 2,
                "head_dim": 256,
                "hidden_dim": 12288,
                "n_heads": 16,
                "n_kv_heads": 1,
                "norm_eps": 1e-5,
                "vocab_size": 262144,
                "tied_embeddings": false,
                "max_position_embeddings": 1048576,
                "hybrid_layer_pattern": "M-",
                "squared_relu_tanh_clamp_scale": 16.0,
                "gdp": {
                    "n_qk_heads": 16,
                    "n_v_heads": 32,
                    "qk_head_dim": 128,
                    "v_head_dim": 128,
                    "conv_kernel_size": 4,
                    "num_householder": 2
                }
            }"#,
        )
        .unwrap();
        assert!(matches!(m5, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "mistral5"));

        // DeepSeek-V4.1 -> GenericDecoder (`deepseek_v41`)
        let dsv41 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "deepseek_v41",
                "architectures": ["DeepseekV41ForCausalLM"],
                "text_config": {
                    "model_type": "deepseek_v41_text",
                    "hidden_size": 5120,
                    "num_hidden_layers": 4,
                    "vocab_size": 129280,
                    "num_attention_heads": 64,
                    "num_key_value_heads": 1,
                    "head_dim": 512,
                    "qk_rope_head_dim": 64,
                    "q_lora_rank": 1280,
                    "o_lora_rank": 1024,
                    "o_groups": 8,
                    "sliding_window": 128,
                    "compress_ratios": [0, 0, 2, 2],
                    "kv_source_layer_ids": [2],
                    "index_source_layer_ids": [2],
                    "index_n_heads": 32,
                    "index_head_dim": 128,
                    "index_topk": 512,
                    "hc_mult": 4,
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "moe_intermediate_size": 2304,
                    "n_shared_experts": 1,
                    "max_position_embeddings": 1048576
                }
            }"#,
        )
        .unwrap();
        assert!(
            matches!(dsv41, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "deepseek_v41")
        );
        assert_eq!(dsv41.label(), "deepseek_v41");

        // Hy4.1-flash-INT4 (`hy_v4_flash`) -> GenericDecoder
        let hy41 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "hy_v4_flash",
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "text_config": {
                    "model_type": "hy_v4_flash_text",
                    "hidden_size": 4096,
                    "num_hidden_layers": 4,
                    "vocab_size": 128000,
                    "num_attention_heads": 32,
                    "q_lora_rank": 1536,
                    "kv_lora_rank": 512,
                    "qk_nope_head_dim": 128,
                    "qk_rope_head_dim": 64,
                    "v_head_dim": 128,
                    "sliding_window": 512,
                    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                    "mlp_layer_types": ["dense", "moe", "moe", "moe"],
                    "intermediate_size": 12288,
                    "moe_hidden_size": 1024,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 1024,
                    "num_local_experts": 64,
                    "num_experts_per_tok": 8,
                    "n_group": 8,
                    "topk_group": 4,
                    "swiglu_limit": 10.0,
                    "routed_scaling_factor": 2.5,
                    "hc_mult": 4,
                    "hc_eps": 1e-6,
                    "hc_magnitude": 2.0,
                    "index_kpool": 4,
                    "index_topk": 512,
                    "index_n_heads": 32,
                    "index_head_dim": 128,
                    "ple_layer_ids": [2]
                }
            }"#,
        )
        .unwrap();
        assert!(
            matches!(hy41, ArchDispatch::GenericDecoder(ref s) if s.arch_name == "hy_v4_flash")
        );
        assert_eq!(hy41.label(), "hy_v4_flash");

        // DeepSeek V3 -> Unsupported (distinct from DeepSeek-V4.1)
        let dsv3 = ModelRegistry::resolve_config_str(
            r#"{
                "model_type": "deepseek_v3",
                "hidden_size": 7168,
                "num_hidden_layers": 4,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "vocab_size": 129280
            }"#,
        )
        .unwrap();
        assert!(
            matches!(dsv3, ArchDispatch::Unsupported { ref arch, .. } if arch == "deepseek_v3")
        );
    }
}
