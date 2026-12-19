//! Muse Glimmer 1.5 (`30B` dense 3:1 SWA-2048 / global NoPE) NVIDIA CUDA engine adapter for
//! `siphon serve`.
//!
//! Plugs [`MuseGlimmerCudaModel`] directly into Siphon's continuous-batching scheduler
//! ([`super::batch::start_continuous_batch_with_hook`]) to get multi-stream dense batching
//! (`--streams 1..=16`), automatic solo `DFlash-2` speculative decoding when 1 stream is active,
//! multi-savepoint host-RAM prefix caching, shared dynamic global NVFP4 KV pooling, vision
//! (`--vision`), client disconnect cancellation, and graceful drain.

use anyhow::{Context as _, ensure};
use siphon::{ModelArch, detect_model_arch};
use siphon_runtime::muse_glimmer::{MuseGlimmerCudaModel, MuseGlimmerKvMode};

use super::{Engine, Options, batch::start_continuous_batch_with_hook};
use crate::serve::log::log;

/// Loads a Muse Glimmer 1.5 checkpoint on NVIDIA CUDA and spawns the continuous-batching
/// serving worker thread.
pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    ensure!(
        detect_model_arch(&options.model_dir).is_ok_and(|a| a == ModelArch::MuseGlimmer),
        "Muse Glimmer CUDA engine requires a `config.json` with `model_type: \"muse_glimmer\"`"
    );
    let queue_len = options.queue.max(1);
    let greedy = options.greedy;
    let options = options.clone();

    start_continuous_batch_with_hook(
        "siphon-muse-glimmer-cuda",
        queue_len,
        greedy,
        stop,
        None,
        move || load(&options),
        |_, _| {},
    )
}

fn load(options: &Options) -> anyhow::Result<(MuseGlimmerCudaModel, usize, usize)> {
    let capacity = options.capacity.unwrap_or(65_536).max(4096);
    let streams = options.streams.clamp(1, 16);
    let kv_mode = if options.kv.eq_ignore_ascii_case("bf16") {
        MuseGlimmerKvMode::Bf16
    } else {
        MuseGlimmerKvMode::Nvfp4
    };
    let use_draft =
        !options.draft.eq_ignore_ascii_case("off") && !options.draft.eq_ignore_ascii_case("none");
    let dflash_dir = if use_draft {
        options.drafter.as_deref()
    } else {
        None
    };

    let mut model = MuseGlimmerCudaModel::new_batched(
        &options.model_dir,
        dflash_dir,
        kv_mode,
        capacity,
        streams,
    )
    .context("loading Muse Glimmer 1.5 CUDA model")?;
    if options.vision.is_some() {
        model
            .attach_vision(&options.model_dir)
            .context("loading Muse Glimmer 1.5 CUDA vision encoder")?;
    }
    #[expect(clippy::cast_precision_loss, reason = "display GiB")]
    let gib = model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let budget = model.vram_budget();
    #[expect(clippy::cast_precision_loss, reason = "display GiB")]
    let peak_gib = budget.worst_case_peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let dflash_desc = dflash_dir.map_or("off".to_owned(), |p| {
        p.file_name().map_or_else(
            || p.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        )
    });
    log!(
        "Muse Glimmer 1.5 CUDA engine ready: {} | kv={:?} | dflash2={} | vision={} | streams={} | weights={gib:.2} GiB | context={capacity} | worst_case_peak_bound={peak_gib:.2} GiB",
        model.device_name(),
        model.kv_mode(),
        dflash_desc,
        if model.has_vision() { "on" } else { "off" },
        model.max_batch(),
    );

    let max_batch = model.max_batch();
    let cap = model.capacity();
    Ok((model, cap, max_batch))
}
