//! NVIDIA CUDA benchmark runner for generic decoders (`GenericCudaDecoderModel`).

use anyhow::{Result, bail};
use siphon_runtime::decoder_engine::GenericCudaDecoderModel;

use crate::serve::engine::{ArchDispatch, ModelRegistry};

use super::{
    Args,
    common::{resolve_generic_load_opts, run_generic_decoder_bench},
};

pub(super) fn run(args: &Args) -> Result<()> {
    match ModelRegistry::resolve_dir(&args.model_dir)? {
        ArchDispatch::GenericDecoder(spec) => {
            let load_opts = resolve_generic_load_opts(args, &spec, 16);
            let mut model = GenericCudaDecoderModel::load_with_options(&args.model_dir, load_opts)?;
            run_generic_decoder_bench(args, &mut model)
        }
        ArchDispatch::Inkling2 => {
            bail!(
                "`siphon bench` does not yet have a standalone CUDA runner for `inkling2` \
                 (use `siphon serve` for Inkling 2 Mini serving, or `siphon plan` for VRAM planning)"
            )
        }
        ArchDispatch::DeepSeek => {
            bail!(
                "DeepSeek-V4.1 CUDA benchmarks are dispatched via the `deepseek_v41` runner in `bench::run`"
            )
        }
        ArchDispatch::Unsupported { arch, reason } => {
            bail!("CUDA `siphon bench` does not support architecture `{arch}`: {reason}")
        }
    }
}
