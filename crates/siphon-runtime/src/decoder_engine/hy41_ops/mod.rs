//! Driver-agnostic GPU orchestration for `Hy4.1-flash-INT4` operators on [`DecoderState<B>`]:
//! - 4-stream Independent Hyper-Connections (`iHC`) + symmetric INT4-G128 3D stacked LatentMoE
//!   ([`moe`]),
//! - Absorbed Gated MLA + SWA & 4× compressed gated indexer ([`mla`], [`mla_fast`]).

mod mla;
mod mla_fast;
mod moe;
#[cfg(all(test, target_os = "macos"))]
mod tests;

pub(super) use self::moe::IhcPreMixTarget;
