//! Apple Silicon Metal runtime backed by Laminar JIT kernels (`MetalRuntime`) and
//! batched unified-memory execution for Mistral 5 (`NemoChonk`) via `bridge.mm`.

pub(crate) mod canonical;
pub mod device;
pub mod mistral5;
pub mod muse_glimmer;

use std::{path::Path, process::Command};

use anyhow::ensure;
use siphon_kernels::{EngineTarget, JitBuildReport, KernelJitCache, ModelKernelProfile};

use crate::jit::kernel_bundle_dir;

pub use crate::absvq::{Mistral5KvPrecision, Mistral5MoePrecision};
pub use device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};
pub use mistral5::{
    Mistral5DensePrecision, Mistral5MetalModel, Mistral5MetalWeights, Mistral5PrefixSnapshot,
    MtpStepResult, sample_logits,
};
pub use muse_glimmer::{
    Dflash2StepResult, MuseGlimmerKvMode, MuseGlimmerMetalModel, MuseGlimmerMetalWeights,
};

/// Apple Silicon Metal runtime handle managing JIT-compiled / cached Laminar Metal libraries.
#[derive(Clone, Debug)]
pub struct MetalRuntime {
    cache: KernelJitCache,
}

impl Default for MetalRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalRuntime {
    /// Creates a Metal runtime backed by the default content-addressed Laminar JIT cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: KernelJitCache::default_root(),
        }
    }

    /// Creates a Metal runtime using an explicit cache directory.
    #[must_use]
    pub fn with_cache(cache: KernelJitCache) -> Self {
        Self { cache }
    }

    /// Returns the system's Apple Silicon GPU marketing name when available via `system_profiler`.
    #[must_use]
    pub fn device_name() -> Option<String> {
        let out = Command::new("system_profiler")
            .args(["SPDisplaysDataType"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Chipset Model:") {
                let name = rest.trim();
                if !name.is_empty() {
                    return Some(name.to_owned());
                }
            }
        }
        None
    }

    /// Prepares (or loads from `--kernels` / disk cache) all Metal kernel libraries required by
    /// `<model_dir>/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model profile or Metal kernel compilation fails.
    pub fn prepare_model_kernels(&self, model_dir: &Path) -> anyhow::Result<JitBuildReport> {
        let profile = ModelKernelProfile::from_model_dir(model_dir)?;
        self.prepare_profile(&profile)
    }

    /// Prepares (or loads from `--kernels` / disk cache) all Metal kernel libraries for `profile`.
    ///
    /// # Errors
    ///
    /// Returns an error if `--kernels` is missing `manifest.json` or compilation fails.
    pub fn prepare_profile(&self, profile: &ModelKernelProfile) -> anyhow::Result<JitBuildReport> {
        if let Some(bundle_dir) = kernel_bundle_dir() {
            ensure!(
                bundle_dir.join("manifest.json").is_file(),
                "--kernels={} does not contain a manifest.json",
                bundle_dir.display()
            );
            return self
                .cache
                .pack_bundle(&EngineTarget::Metal, profile, &bundle_dir, true);
        }
        self.cache
            .build_for_profile(&EngineTarget::Metal, profile, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use siphon_kernels::Qwen4Profile;
    use std::fs;

    #[test]
    fn metal_runtime_prepares_qwen4_declarative_library() {
        let tmp = std::env::temp_dir().join(format!("siphon-runtime-metal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let rt = MetalRuntime::with_cache(KernelJitCache::new(&tmp));
        let profile = ModelKernelProfile::Qwen4(Qwen4Profile::default());

        let cold = rt
            .prepare_profile(&profile)
            .expect("compile qwen4_metal via MetalRuntime");
        assert_eq!(cold.artifacts.len(), 1);
        assert_eq!(cold.cache_misses, 1);
        assert!(cold.artifacts[0].artifact_bytes > 1024);

        let warm = rt
            .prepare_profile(&profile)
            .expect("warm cache hit via MetalRuntime");
        assert_eq!(warm.cache_hits, 1);
        assert_eq!(warm.cache_misses, 0);

        let _ = fs::remove_dir_all(&tmp);
    }
}
