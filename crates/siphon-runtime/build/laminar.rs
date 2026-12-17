//! Build-time CUDA source emission delegated to the cross-platform `siphon-kernels` crate.
//!
//! Calls `siphon_kernels::emit_sources` directly via Rust API (no external `laminar` CLI binary)
//! to emit all required `.cu` bundles into `OUT_DIR` for `build/cubins.rs` to compile in parallel
//! through `nvcc` and fold into `SIPHON_KERNELS_HASH`.

use std::path::{Path, PathBuf};

use siphon_kernels::{EngineTarget, ModelKernelProfile, emit_sources};

/// Emits Laminar CUDA translation units into `out_dir` for `arch`, returning `(stem, source_path)`
/// pairs ready to compile into cubins in parallel.
///
/// Honors `SIPHON_KERNEL_PROFILE` (`all`, `qwen4`, `inkling2`) via [`ModelKernelProfile::from_env`],
/// defaulting to [`ModelKernelProfile::All`] so every `include_bytes!` cubin is emitted.
pub(super) fn emit_bundles(
    out_dir: &Path,
    arch: &str,
    cluster16: bool,
    fast_math: bool,
) -> Vec<(String, PathBuf)> {
    let target = EngineTarget::cuda(arch, cluster16, fast_math);
    let profile = ModelKernelProfile::from_env().unwrap_or_else(|err| {
        panic!("invalid SIPHON_KERNEL_PROFILE: {err}");
    });
    emit_sources(out_dir, &target, &profile)
        .unwrap_or_else(|err| panic!("siphon_kernels::emit_sources({arch}) failed: {err}"))
        .into_iter()
        .map(|unit| (unit.stem, unit.source_path))
        .collect()
}
