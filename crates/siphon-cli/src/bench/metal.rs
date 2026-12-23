//! Apple Silicon Metal benchmark runners (`Mistral 5` and generic dense decoders).

use anyhow::{Result, bail};
use siphon::{Mistral5Config, TekkenTokenizer};
use siphon_runtime::{
    decoder_engine::GenericMetalDecoderModel,
    metal::{
        Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MetalModel, Mistral5MoePrecision,
        mistral5::DEFAULT_PREFILL_CHUNK,
    },
};

use crate::serve::engine::{ArchDispatch, ModelRegistry};

use super::{
    Args,
    common::{resolve_generic_load_opts, run_generic_decoder_bench, run_mistral5_bench},
};

pub(super) fn run(args: &Args) -> Result<()> {
    match ModelRegistry::resolve_dir(&args.model_dir) {
        Ok(ArchDispatch::GenericDecoder(spec)) => {
            let load_opts = resolve_generic_load_opts(args, &spec, 8);
            let mut model =
                GenericMetalDecoderModel::load_with_options(&args.model_dir, load_opts)?;
            return run_generic_decoder_bench(args, &mut model);
        }
        Ok(ArchDispatch::Mistral5) => {}
        Ok(other) => {
            bail!(
                "macOS Metal `siphon bench` currently supports Mistral 5, Muse Glimmer 1.5, and standard dense HF models ({}); got '{}'",
                ModelRegistry::supported_dense_arches().join(", "),
                other.label()
            );
        }
        Err(_) if Mistral5Config::is_mistral5_dir(&args.model_dir) => {}
        Err(e) => return Err(e),
    }

    anyhow::ensure!(
        args.lora.is_none(),
        "--lora is currently supported for generic decoders (Llama/Qwen2/Qwen3/Gemma/Mistral/Muse Glimmer) and Qwen 4, not Mistral 5 Metal"
    );
    let cfg = Mistral5Config::load(&args.model_dir)?;
    let tok = TekkenTokenizer::load(&args.model_dir)?;
    let dense_precision = if args.weights.as_deref() == Some("int8") {
        Mistral5DensePrecision::Int8
    } else if args.fp8_dense || args.weights.as_deref() == Some("fp8") {
        Mistral5DensePrecision::Mxfp8
    } else {
        Mistral5DensePrecision::Bf16
    };
    let quant_manifest =
        siphon_runtime::absvq::SiphonQuantManifest::load_optional(&args.model_dir)?;
    let kv_precision = if args.kv == "nvfp4-host" {
        Mistral5KvPrecision::Nvfp4Host
    } else if args.kv == "nvfp4" {
        Mistral5KvPrecision::Nvfp4
    } else {
        quant_manifest
            .as_ref()
            .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
    };
    let moe_precision = Mistral5MoePrecision::from_cli_str(&args.experts);
    let mtp_enabled = !args.no_mtp && (args.mtp || args.mtp_steps.is_some());

    run_mistral5_bench(args, &cfg, &tok, mtp_enabled, |capacity| {
        Mistral5MetalModel::load_with_options(
            &args.model_dir,
            capacity,
            DEFAULT_PREFILL_CHUNK,
            dense_precision,
            kv_precision,
            moe_precision,
        )
    })
}
