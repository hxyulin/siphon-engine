//! Cross-platform GPU inference runtime for Siphon (NVIDIA CUDA on Linux/Windows and
//! Apple Silicon Metal on macOS), backed by Laminar JIT kernels from `siphon-kernels`.
//!
//! - On **Linux / Windows (CUDA)**: exports `Gpu`, `decoder_engine::GenericCudaDecoderModel`,
//!   `dsv41`, and (when enabled via the default `inkling2` / `legacy-qwen4` features)
//!   `weights::Weights`, `model::Model`, `qwen4::Qwen4Model`, `spec::Speculator`,
//!   `vision::VisionTower`, `vision::Qwen4VisionTower`, and typed CUDA ops.
//!   By default, zero GPU binaries are embedded — kernels are JIT-compiled and cached per model
//!   on first run (or loaded from a separate `--kernels` bundle). Pass `--features aot-embed`
//!   to embed compiled cubins at build time.
//! - On **macOS (Apple Silicon Metal)**: exports `metal::MetalRuntime`, compiling and caching
//!   Laminar's canonical `stdlib/core/` and `stdlib/mistral5.lam` Metal suites via macOS's
//!   system Metal framework.
//!
//! # Example
//!
//! ```no_run
//! # #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "inkling2"))]
//! # mod linux {
//! # use siphon as siphon_engine;
//! use siphon_runtime::{
//!     Gpu,
//!     model::{DEFAULT_PREFILL_CHUNK, Model, PrefillLogits},
//!     weights::Weights,
//! };
//! use siphon_engine::{Checkpoint, TextConfig};
//! use std::path::Path;
//!
//! fn first_two_tokens(model_dir: &Path, prompt: &[u32]) -> anyhow::Result<[u32; 2]> {
//!     let gpu = Gpu::new(0)?;
//!     let checkpoint = Checkpoint::open(model_dir)?;
//!     let config = TextConfig::load(model_dir)?;
//!     let weights = Weights::load(&checkpoint, &config, gpu.stream())?;
//!     let passes = config.loop_config.num_passes;
//!     let mut model = Model::new(&gpu, config, weights, passes, prompt.len() + 2)?;
//!     let first = model.prefill(prompt, DEFAULT_PREFILL_CHUNK, PrefillLogits::Last)?;
//!     let second = model.step(first, None)?;
//!     Ok([first, second])
//! }
//! # }
//! ```

pub mod absvq;
pub mod decoder_engine;
pub mod dflash2_generic;
pub mod dosa_indexer;
pub mod dsv41;
pub mod engram;
pub mod fusespec;
pub mod host_sampling;
pub mod jit;
pub mod kv_pool;
pub mod linear_weights;
pub mod lora;
pub mod moe_cache;
pub mod moe_spec;
pub mod nvfp4_host;
pub mod nvme_sparse_kv;
pub mod prompt_lookup;
pub mod qtip;
pub mod sam_lookup;
pub mod spec_session;
pub mod t16;
pub mod t16_simd;
mod t16_simd_affinity;
pub mod turboquant;
pub mod weight_loader;

#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub mod turboquant_metal;

#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "inkling2"))]
pub mod draft;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod gpu;
#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "inkling2"))]
pub mod model;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod muse_glimmer_vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod ops;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "legacy-qwen4"
))]
pub mod qwen4;
#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "inkling2"))]
pub mod spec;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod turboquant_cuda;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(feature = "inkling2", feature = "legacy-qwen4")
))]
pub mod vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vmm;
#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "inkling2"))]
pub mod weights;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu::{
    BLOCK_SCALED_MMA, DeviceIn, DeviceOut, Gpu, GpuArchCaps, HostMapped, MemoryUse,
    RuntimeArchCaps, runtime_arch_caps, runtime_block_scaled_mma,
};
#[doc(hidden)]
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu::{KernelArg, KernelArgs, load_module};

pub use decoder_engine::{
    ActivationWireFormat, CpuDecoderBackend, GenericCpuDecoderModel, LocalChannelTransport,
    PipelineDecoderBackend, PipelineDecoderEngine, RdmaAllReduce, RdmaDeviceInfo,
    RdmaStageTransport, RdmaTransport, StageRange, TcpStageTransport, probe_rdma_devices,
    serve_rdma_stage_worker, serve_rdma_stage_worker_forever, serve_tcp_stage_worker,
    serve_tcp_stage_worker_forever,
};
#[cfg(target_os = "linux")]
pub use decoder_engine::{GenericRocmDecoderModel, RocmDecoderBackend};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use decoder_engine::{GenericTpCudaDecoderModel, TpCudaDecoderBackend};
#[cfg(feature = "vulkan")]
pub use decoder_engine::{GenericVulkanDecoderModel, VulkanDecoderBackend};
pub use nvme_sparse_kv::{
    NvmeKvBlockFormat, NvmeSparseKvConfig, NvmeSparseKvPool, NvmeSparseKvStats,
};

/// A hash of the compiled kernel images (or JIT target tag), recorded in prefix-cache entries.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub const KERNELS_HASH: &str = env!("SIPHON_KERNELS_HASH");

/// Returns the primary native GPU backend compiled into `siphon-runtime` for this host OS.
#[must_use]
pub const fn native_backend() -> siphon_kernels::EngineBackend {
    #[cfg(target_os = "macos")]
    {
        siphon_kernels::EngineBackend::Metal
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        siphon_kernels::EngineBackend::Cuda
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        siphon_kernels::EngineBackend::Cpu
    }
}

/// Lists all runtime backends available in this build of `siphon-runtime`.
#[must_use]
pub fn available_backends() -> Vec<siphon_kernels::EngineBackend> {
    let mut backends = Vec::with_capacity(3);
    let native = native_backend();
    if native != siphon_kernels::EngineBackend::Cpu {
        backends.push(native);
    }
    #[cfg(feature = "vulkan")]
    backends.push(siphon_kernels::EngineBackend::Vulkan);
    backends.push(siphon_kernels::EngineBackend::Cpu);
    backends
}
