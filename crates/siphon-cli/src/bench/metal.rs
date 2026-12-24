//! Apple Silicon Metal benchmark runner for generic decoders (`GenericMetalDecoderModel`).

use anyhow::{Result, bail};
use siphon_runtime::decoder_engine::GenericMetalDecoderModel;

use crate::serve::engine::{ArchDispatch, ModelRegistry};

use super::{
    Args,
    common::{resolve_generic_load_opts, run_generic_decoder_bench},
};

pub(super) fn run(args: &Args) -> Result<()> {
    match ModelRegistry::resolve_dir(&args.model_dir)? {
        ArchDispatch::GenericDecoder(spec) => {
            let load_opts = resolve_generic_load_opts(args, &spec, 8);
            let mut model =
                GenericMetalDecoderModel::load_with_options(&args.model_dir, load_opts)?;
            run_generic_decoder_bench(args, &mut model)
        }
        ArchDispatch::Unsupported { arch, reason } => bail!(
            "macOS Metal `siphon bench` supports generic decoder models ({}); got '{arch}': {reason}",
            ModelRegistry::supported_dense_arches().join(", "),
        ),
    }
}
