//! Cross-backend Mistral 5 (`NemoChonk`) engine adapter for `siphon serve`.
//!
//! Plugs both [`siphon_runtime::mistral5::Mistral5CudaModel`] (Linux/Windows CUDA) and
//! [`siphon_runtime::metal::Mistral5MetalModel`] (macOS Metal) directly into Siphon's
//! continuous-batching scheduler ([`super::batch::start_continuous_batch_with_hook`]) via the
//! unified [`siphon_runtime::mistral5_engine::Mistral5Engine`] `BatchModel` implementation
//! (3-token sequential MTP + GDP rollback + LRU KV/GDP prefix cache).

use anyhow::{Context as _, Result};
use siphon_runtime::{
    absvq::{Mistral5KvPrecision, Mistral5MoePrecision, SiphonQuantManifest},
    mistral5_engine::Mistral5DensePrecision,
};

use super::Options;
use crate::serve::log::log;

fn resolve_precisions(
    options: &Options,
    allow_host_kv: bool,
) -> Result<(
    Mistral5DensePrecision,
    Mistral5KvPrecision,
    Mistral5MoePrecision,
)> {
    let quant_manifest = SiphonQuantManifest::load_optional(&options.model_dir)?;
    let precision = if options.int8_weights {
        Mistral5DensePrecision::Int8
    } else if options.fp8_weights || options.auto_weights {
        Mistral5DensePrecision::Mxfp8
    } else {
        Mistral5DensePrecision::Bf16
    };
    let kv_precision = if allow_host_kv && options.kv == "nvfp4-host" {
        Mistral5KvPrecision::Nvfp4Host
    } else if options.kv == "nvfp4" {
        Mistral5KvPrecision::Nvfp4
    } else if options.kv == "bf16" {
        Mistral5KvPrecision::Bf16
    } else {
        quant_manifest
            .as_ref()
            .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
    };
    let moe_precision = Mistral5MoePrecision::from_cli_str(&options.experts);
    Ok((precision, kv_precision, moe_precision))
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda_impl {
    use anyhow::ensure;
    use siphon::Mistral5Config;
    use siphon_runtime::mistral5::{DEFAULT_PREFILL_CHUNK, Mistral5CudaModel};

    use super::*;
    use crate::serve::engine::{
        Engine,
        batch::{LoopOptions, start_continuous_batch_with_hook},
    };

    /// Loads a Mistral 5 checkpoint on NVIDIA CUDA and spawns the serving worker thread.
    pub(in crate::serve::engine) fn start(options: &Options, stop: Vec<u32>) -> Result<Engine> {
        ensure!(
            Mistral5Config::is_mistral5_dir(&options.model_dir),
            "Mistral 5 CUDA engine requires a `params.json` with `hybrid_layer_pattern`"
        );
        let queue_len = options.queue.max(1);
        let greedy = options.greedy;
        let options = options.clone();

        start_continuous_batch_with_hook(
            "siphon-mistral5-cuda",
            queue_len,
            LoopOptions {
                greedy,
                ..LoopOptions::default()
            },
            stop,
            move || load(&options),
            |_, _| {},
        )
    }

    fn load(options: &Options) -> Result<(Mistral5CudaModel, usize, usize)> {
        let capacity = options.capacity.unwrap_or(65_536).max(1024);
        let default_chunk = if capacity >= 131_072 {
            64
        } else {
            DEFAULT_PREFILL_CHUNK
        };
        let max_chunk = options.prefill_chunk.unwrap_or(default_chunk).clamp(1, 512);
        let (precision, kv_precision, moe_precision) = resolve_precisions(options, true)?;
        let mut model = Mistral5CudaModel::load_with_options(
            options.gpu_index,
            &options.model_dir,
            capacity,
            max_chunk,
            precision,
            kv_precision,
            moe_precision,
        )
        .context("loading Mistral 5 CUDA model")?;
        let use_mtp = model.has_mtp()
            && !options.draft.eq_ignore_ascii_case("off")
            && !options.draft.eq_ignore_ascii_case("none");
        let draft_steps = if use_mtp { model.mtp_depth() } else { 0 };
        model.set_draft_steps(draft_steps);
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        log!(
            "Mistral 5 CUDA engine ready: {} | dense={:?} | kv={:?} | moe={:?} | mtp_depth={} | weights={gib:.2} GiB | context={capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            draft_steps,
        );

        Ok((model, capacity, 1))
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) use cuda_impl::start;

#[cfg(target_os = "macos")]
mod metal_impl {
    use siphon_runtime::metal::{Mistral5MetalModel, mistral5::DEFAULT_PREFILL_CHUNK};

    use super::*;

    pub(in crate::serve::engine) fn load_metal(
        options: &Options,
    ) -> Result<(Mistral5MetalModel, usize, usize)> {
        let capacity = options.capacity.unwrap_or(32_768).max(1024);
        let max_chunk = options
            .prefill_chunk
            .unwrap_or(DEFAULT_PREFILL_CHUNK)
            .clamp(1, 256);
        let (precision, kv_precision, moe_precision) = resolve_precisions(options, false)?;
        let mut model = Mistral5MetalModel::load_with_options(
            &options.model_dir,
            capacity,
            max_chunk,
            precision,
            kv_precision,
            moe_precision,
        )
        .context("loading Mistral 5 Metal model")?;
        let use_mtp = model.has_mtp()
            && !options.draft.eq_ignore_ascii_case("off")
            && !options.draft.eq_ignore_ascii_case("none");
        let draft_steps = if use_mtp { model.mtp_depth() } else { 0 };
        model.set_draft_steps(draft_steps);
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        log!(
            "Metal engine ready: {} | dense={:?} | kv={:?} | moe={:?} | mtp_depth={} | weights={gib:.2} GiB | context={capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            draft_steps,
        );
        Ok((model, capacity, 1))
    }
}

#[cfg(target_os = "macos")]
pub(super) use metal_impl::load_metal;
