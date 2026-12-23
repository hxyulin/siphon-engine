//! Cross-platform GPU inference runtime for Siphon (NVIDIA CUDA on Linux/Windows and
//! Apple Silicon Metal on macOS), backed by Laminar JIT kernels from `siphon-kernels`.
//!
//! - On **Linux / Windows (CUDA)**: exports `Gpu`, `weights::Weights`, `model::Model`,
//!   `qwen4::Qwen4Model`, `spec::Speculator`, `vision::VisionTower`, and typed CUDA ops.
//!   By default, zero GPU binaries are embedded — kernels are JIT-compiled and cached per model
//!   on first run (or loaded from a separate `--kernels` bundle). Pass `--features aot-embed`
//!   to embed compiled cubins at build time.
//! - On **macOS (Apple Silicon Metal)**: exports `metal::MetalRuntime`, compiling and caching
//!   Laminar's pure-declarative Metal suites (`qwen4_metal.lam`, `metal_decode.lam`, and
//!   model-synthesized dense suites) via macOS's system Metal framework.
//!
//! # Example
//!
//! ```no_run
//! # #[cfg(any(target_os = "linux", target_os = "windows"))]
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
pub mod dsv41_eora;
pub mod dsv41_eval;
pub mod dsv41_ldlq;
pub mod dsv41_ldlq_linalg;
pub mod dsv41_ldlq_post;
pub mod dsv41_pack;
pub mod dsv41_repack;
pub mod dsv41_scale_distill;
pub mod engram;
pub mod fusespec;
pub mod host_sampling;
pub mod jit;
pub mod kv_pool;
pub mod linear_weights;
pub mod lora;
pub mod mistral5_engine;
pub(crate) mod mistral5_loader;
pub mod mistral5_pack;
pub mod mistral5_types;
pub mod moe_spec;
pub mod nvfp4_host;
pub mod nvme_sparse_kv;
pub mod prompt_lookup;
pub mod qtip;
pub mod sam_lookup;
pub mod t16;
pub mod t16_simd;
mod t16_simd_affinity;
pub mod turboquant;
pub mod weight_loader;

#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(target_os = "macos")]
pub mod turboquant_metal;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod draft;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod dsv41_ldlq_gpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod gpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod mistral5;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod model;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod muse_glimmer_vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod ops;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod qwen4;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod spec;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod turboquant_cuda;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vmm;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod weights;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu::{
    BLOCK_SCALED_MMA, DeviceIn, DeviceOut, Gpu, GpuArchCaps, HostMapped, MemoryUse,
    runtime_arch_caps, runtime_block_scaled_mma,
};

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
