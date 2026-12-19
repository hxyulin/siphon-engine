//! Architecture auto-dispatch registry (`ModelRegistry` / `ArchDispatch`) backed by
//! [`siphon::DecoderArchSpec::from_hf_config_json`].
//!
//! Routes flagship non-dense-GQA Siphon models (`inkling2`, `qwen4_moe`, `mistral5`) to their
//! bespoke high-performance paths while automatically dispatching all dense GQA decoder
//! checkpoints (`llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `mistral`, `muse_glimmer`)
//! through [`siphon_runtime::decoder_engine::GenericDecoderEngine`].

use std::path::Path;

use anyhow::Result;
use siphon::DecoderArchSpec;

use super::{Engine, Options, batch::start_continuous_batch_with_hook};
use crate::serve::log::log;

/// Resolved serving/benchmark execution route for a checkpoint directory or `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum ArchDispatch {
    /// Flagship Thinking Machines Lab Inkling 2 Mini runtime.
    Inkling2,
    /// Flagship Alibaba Qwen 4 MoE runtime.
    Qwen4Moe,
    /// Flagship Mistral 5 (`NemoChonk`) runtime.
    Mistral5,
    /// Generic static-dispatch dense GQA decoder (`llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`,
    /// `mistral`, `muse_glimmer`).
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
            Self::Inkling2 => "inkling2",
            Self::Qwen4Moe => "qwen4_moe",
            Self::Mistral5 => "mistral5",
            Self::GenericDecoder(spec) => spec.arch_name.as_str(),
            Self::Unsupported { arch, .. } => arch.as_str(),
        }
    }
}

/// Auto-dispatch registry mapping Hugging Face / Siphon checkpoints to runtime engines.
pub struct ModelRegistry;

impl ModelRegistry {
    /// Dense GQA decoder families automatically served by `GenericDecoderEngine`.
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

    /// Maps a validated [`DecoderArchSpec`] to its flagship or generic [`ArchDispatch`] route.
    #[must_use]
    pub fn resolve_arch_spec(spec: DecoderArchSpec) -> ArchDispatch {
        match spec.arch_name.as_str() {
            "inkling2" => ArchDispatch::Inkling2,
            "qwen4_moe" => ArchDispatch::Qwen4Moe,
            "mistral5" => ArchDispatch::Mistral5,
            _ if spec.is_dense_gqa() => ArchDispatch::GenericDecoder(Box::new(spec)),
            _ => {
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

    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let opts = options.clone();
    let arch_name = spec.arch_name.clone();

    start_continuous_batch_with_hook(
        "siphon-generic-cpu",
        queue_len,
        greedy,
        stop,
        None,
        move || {
            let capacity = opts.capacity.unwrap_or(8_192).max(1024);
            let streams = opts.streams.clamp(1, 16);
            let model = GenericCpuDecoderModel::load(&opts.model_dir, capacity, streams)
                .with_context(|| format!("loading generic CPU model `{arch_name}`"))?;
            let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            log!(
                "Generic CPU engine ready: {} ({}L, {}) | streams={} | weights={gib:.2} GiB | context={}",
                model.arch_spec().arch_name,
                model.arch_spec().layers.len(),
                model.device_name(),
                model.max_batch(),
                model.capacity(),
            );
            let cap = model.capacity();
            let max_batch = model.max_batch();
            Ok((model, cap, max_batch))
        },
        |_, _| {},
    )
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

    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let opts = options.clone();
    let arch_name = spec.arch_name.clone();

    start_continuous_batch_with_hook(
        "siphon-generic-vulkan",
        queue_len,
        greedy,
        stop,
        None,
        move || {
            let capacity = opts.capacity.unwrap_or(16_384).max(2048);
            let streams = opts.streams.clamp(1, 8);
            let model = GenericVulkanDecoderModel::load(&opts.model_dir, capacity, streams)
                .with_context(|| format!("loading generic Vulkan model `{arch_name}`"))?;
            let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            log!(
                "Generic Vulkan engine ready: {} ({}L, {}) | streams={} | weights={gib:.2} GiB | context={}",
                model.arch_spec().arch_name,
                model.arch_spec().layers.len(),
                model.device_name(),
                model.max_batch(),
                model.capacity(),
            );
            let cap = model.capacity();
            let max_batch = model.max_batch();
            Ok((model, cap, max_batch))
        },
        |_, _| {},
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
    use siphon::MuseGlimmerKvMode;
    use siphon_runtime::decoder_engine::{DecoderLoadOptions, GenericMetalDecoderModel};

    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let opts = options.clone();
    let arch_name = spec.arch_name.clone();

    start_continuous_batch_with_hook(
        "siphon-generic-metal",
        queue_len,
        greedy,
        stop,
        None,
        move || {
            let is_mg = arch_name == "muse_glimmer";
            let capacity = if is_mg {
                opts.capacity.unwrap_or(32_768).max(4096)
            } else {
                opts.capacity.unwrap_or(16_384).max(2048)
            };
            let streams = opts.streams.clamp(1, 8);
            let kv_mode = if opts.kv.eq_ignore_ascii_case("bf16") {
                MuseGlimmerKvMode::Bf16
            } else if opts.kv.eq_ignore_ascii_case("nvfp4") || is_mg {
                MuseGlimmerKvMode::Nvfp4
            } else {
                MuseGlimmerKvMode::Bf16
            };
            let use_draft =
                !opts.draft.eq_ignore_ascii_case("off") && !opts.draft.eq_ignore_ascii_case("none");
            let dflash_dir = if use_draft {
                opts.drafter.as_deref()
            } else {
                None
            };
            anyhow::ensure!(
                opts.vision.is_none(),
                "--vision is not yet supported on the Apple Silicon Metal generic decoder backend"
            );
            let dflash_desc = dflash_dir.map_or("off".to_owned(), |p| {
                p.file_name().map_or_else(
                    || p.display().to_string(),
                    |s| s.to_string_lossy().into_owned(),
                )
            });
            let model = GenericMetalDecoderModel::load_with_options(
                &opts.model_dir,
                DecoderLoadOptions {
                    capacity,
                    max_batch: streams,
                    kv_mode,
                    dflash_dir,
                },
            )
            .with_context(|| format!("loading generic Metal model `{arch_name}`"))?;
            let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            log!(
                "Generic Metal engine ready: {} ({}L, {}) | kv={:?} | dflash2={} | streams={} | weights={gib:.2} GiB | context={}",
                model.arch_spec().arch_name,
                model.arch_spec().layers.len(),
                model.device_name(),
                model.kv_mode(),
                dflash_desc,
                model.max_batch(),
                model.capacity(),
            );
            let cap = model.capacity();
            let max_batch = model.max_batch();
            Ok((model, cap, max_batch))
        },
        |_, _| {},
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
    use siphon::MuseGlimmerKvMode;
    use siphon_runtime::decoder_engine::{DecoderLoadOptions, GenericCudaDecoderModel};

    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let opts = options.clone();
    let arch_name = spec.arch_name.clone();

    start_continuous_batch_with_hook(
        "siphon-generic-cuda",
        queue_len,
        greedy,
        stop,
        None,
        move || {
            let is_mg = arch_name == "muse_glimmer";
            let capacity = if is_mg {
                opts.capacity.unwrap_or(65_536).max(4096)
            } else {
                opts.capacity.unwrap_or(32_768).max(2048)
            };
            let streams = opts.streams.clamp(1, 16);
            let kv_mode = if opts.kv.eq_ignore_ascii_case("bf16") {
                MuseGlimmerKvMode::Bf16
            } else if opts.kv.eq_ignore_ascii_case("nvfp4") || is_mg {
                MuseGlimmerKvMode::Nvfp4
            } else {
                MuseGlimmerKvMode::Bf16
            };
            let use_draft =
                !opts.draft.eq_ignore_ascii_case("off") && !opts.draft.eq_ignore_ascii_case("none");
            let dflash_dir = if use_draft {
                opts.drafter.as_deref()
            } else {
                None
            };
            let dflash_desc = dflash_dir.map_or("off".to_owned(), |p| {
                p.file_name().map_or_else(
                    || p.display().to_string(),
                    |s| s.to_string_lossy().into_owned(),
                )
            });
            let mut model = GenericCudaDecoderModel::load_with_options(
                &opts.model_dir,
                DecoderLoadOptions {
                    capacity,
                    max_batch: streams,
                    kv_mode,
                    dflash_dir,
                },
            )
            .with_context(|| format!("loading generic CUDA model `{arch_name}`"))?;
            if opts.vision.is_some() {
                model
                    .attach_vision(&opts.model_dir)
                    .with_context(|| format!("loading CUDA vision encoder for `{arch_name}`"))?;
            }
            let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let peak_suffix = model.vram_budget().map_or_else(String::new, |budget| {
                let peak_gib =
                    budget.worst_case_peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
                format!(" | worst_case_peak_bound={peak_gib:.2} GiB")
            });
            log!(
                "Generic CUDA engine ready: {} ({}L, {}) | kv={:?} | dflash2={} | vision={} | streams={} | weights={gib:.2} GiB | context={}{peak_suffix}",
                model.arch_spec().arch_name,
                model.arch_spec().layers.len(),
                model.device_name(),
                model.kv_mode(),
                dflash_desc,
                if model.has_vision() { "on" } else { "off" },
                model.max_batch(),
                model.capacity(),
            );
            let cap = model.capacity();
            let max_batch = model.max_batch();
            Ok((model, cap, max_batch))
        },
        |_, _| {},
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

        // Qwen 4 MoE -> Flagship Qwen4Moe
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
        assert_eq!(q4, ArchDispatch::Qwen4Moe);

        // Mistral 5 -> Flagship Mistral5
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
        assert_eq!(m5, ArchDispatch::Mistral5);
    }
}
