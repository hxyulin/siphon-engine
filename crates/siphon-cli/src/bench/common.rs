//! Backend-agnostic benchmark helpers shared across macOS Metal and NVIDIA CUDA runners
//! (token-file parsing, chat prompt resolution, and generic decoder load options).

use std::{fs, path::Path};

use anyhow::{Context as _, Result};
use siphon::{DecoderArchSpec, DecoderKvMode};
use siphon_runtime::decoder_engine::{DecoderLoadOptions, DenseWeightQuant};

use crate::serve::chat::{Ending, Vocab};

use super::Args;

pub(super) use super::{
    dsv41_runner::run_dsv41_bench,
    generic_runner::{
        run_generic_decoder_bench, run_generic_pipeline_bench, run_generic_tp_cuda_bench,
    },
};

/// Parses a file containing prompt token IDs as a JSON array (`[1, 2, 3]`) or
/// whitespace/comma-separated integers.
pub(super) fn parse_tokens_file(path: &Path) -> Result<Vec<u32>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<u32>>(trimmed)
            .with_context(|| format!("parsing JSON token array from {}", path.display()))
    } else {
        trimmed
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                p.parse::<u32>()
                    .with_context(|| format!("parsing token {p:?} from {}", path.display()))
            })
            .collect()
    }
}

/// Resolves `--tokens-file`, `--tokens`, or `--prompt` into prompt token IDs and stop IDs
/// through Siphon's architecture-agnostic [`Vocab`] chat renderer.
pub(super) fn resolve_generic_prompt(args: &Args) -> Result<(Option<Vocab>, Vec<u32>, Vec<u32>)> {
    let vocab = Vocab::load(&args.model_dir).ok();
    let prompt_ids: Vec<u32> = if let Some(ref path) = args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(ref s) = args.tokens {
        s.split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()?
    } else if let Some(ref v) = vocab {
        let user = args
            .prompt
            .as_deref()
            .unwrap_or("What is 2 + 2? Answer concisely.");
        let mut msgs = Vec::new();
        if let Some(sys) = args.system.as_deref() {
            msgs.push(serde_json::json!({"role": "system", "content": sys}));
        }
        msgs.push(serde_json::json!({"role": "user", "content": user}));
        let (effort, ending) = match args.reasoning_effort.as_str() {
            "none" => (0.0, Ending::Answer),
            "low" => (0.2, Ending::Generate),
            "medium" => (0.7, Ending::Generate),
            "xhigh" | "max" => (0.99, Ending::Generate),
            _ => (0.9, Ending::Generate),
        };
        v.render_to(&msgs, &[], effort, &ending)
            .map_err(|e| anyhow::anyhow!("rendering chat prompt: {e:?}"))?
    } else {
        vec![1, 2, 3, 4]
    };
    let stop_ids = vocab.as_ref().map_or_else(Vec::new, Vocab::stop_ids);
    Ok((vocab, prompt_ids, stop_ids))
}

/// Resolves generic decoder load options (KV mode, batch size, capacity, device ordinal, and
/// optional DFlash-2 drafter) consistently across CUDA, Metal, Vulkan, CPU, and PP `siphon bench`
/// runners.
pub(super) fn resolve_generic_load_opts<'a>(
    args: &'a Args,
    spec: &DecoderArchSpec,
    max_batch_limit: usize,
) -> DecoderLoadOptions<'a> {
    let is_mg = spec.arch_name == "muse_glimmer";
    let kv_mode = if args.kv == "bf16" {
        DecoderKvMode::Bf16
    } else if args.kv == "nvfp4" || is_mg {
        DecoderKvMode::Nvfp4
    } else {
        DecoderKvMode::Bf16
    };
    let max_batch = if args.check_batch_parity {
        args.batch.clamp(2, max_batch_limit)
    } else {
        args.batch.clamp(1, max_batch_limit)
    };
    let truncated = args.max_layers.is_some_and(|n| n < spec.layers.len());
    let dflash_dir = if max_batch > 1 || truncated {
        None
    } else if let Some(dir) = args.dfly2.as_deref() {
        Some(dir)
    } else if matches!(args.spec.as_str(), "dfly2" | "dfly2+lookup")
        && siphon::Dfly2Spec::is_dfly2_dir(&args.model_dir)
    {
        Some(args.model_dir.as_path())
    } else {
        args.dflash.as_deref()
    };
    let prompt_len_est = resolve_generic_prompt(args).map_or(256, |(_, ids, _)| ids.len());
    let capacity = args
        .capacity
        .unwrap_or_else(|| ((prompt_len_est + args.steps + 64) * max_batch).max(4096));
    let (lora_dir, lora_scale) = match &args.lora {
        Some(spec) => (Some(spec.path.as_path()), spec.scale * args.lora_scale),
        None => (None, args.lora_scale),
    };
    let dense_quant = if args.nvfp4_dense_all || args.weights.as_deref() == Some("nvfp4-all") {
        DenseWeightQuant::Nvfp4All
    } else if args.nvfp4_dense || args.weights.as_deref() == Some("nvfp4") {
        DenseWeightQuant::Nvfp4
    } else if args.fp8_dense || args.weights.as_deref() == Some("fp8") {
        DenseWeightQuant::Fp8
    } else {
        DenseWeightQuant::Native
    };
    let lm_head_quant = match args.lm_head.as_deref() {
        Some("bf16") => Some(DenseWeightQuant::Native),
        Some("fp8") => Some(DenseWeightQuant::Fp8),
        Some("nvfp4") => Some(DenseWeightQuant::Nvfp4),
        _ => None,
    };
    DecoderLoadOptions {
        capacity,
        max_batch,
        kv_mode,
        dflash_dir,
        device_ordinal: args.devices.first().copied().unwrap_or(0),
        stage: None,
        lora_dir,
        lora_scale,
        dense_quant,
        lm_head_quant,
        max_layers: args.max_layers,
    }
}
