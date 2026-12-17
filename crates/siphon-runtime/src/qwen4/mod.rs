//! Qwen 4 MoE (`qwen4_moe`) weight loading and CUDA inference runner.

mod cpu_moe;
pub mod dflash2;
mod flashhead;
pub mod model;
mod mtp_adaptive;
mod prefix_cache;
mod prompt_lookup;
pub mod vision;
pub mod weights;

pub use cpu_moe::{cpu_moe_avx512_supported, cpu_moe_isa_name, cpu_moe_supported};
pub use dflash2::{
    DEFAULT_QWEN4_DFLASH2_DRAFT, DFLASH2_BLOCK, MAX_QWEN4_DFLASH2_DRAFT, Qwen4Dflash2ConvWeights,
    Qwen4Dflash2LayerWeights, Qwen4Dflash2Weights,
};
pub use model::{
    DEFAULT_QWEN4_CHUNK, DEFAULT_QWEN4_DRAFT, EvalOptions, LogprobComparison, MAX_QWEN4_BATCH,
    MAX_QWEN4_BATCH_VERIFY, MAX_QWEN4_DRAFT, MAX_QWEN4_VERIFY, MtpAdaptiveStats, PromptLookupStats,
    Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode, Qwen4KvPools, Qwen4Model, SequenceEval,
    SpecStepResult,
};
pub use vision::Qwen4VisionTower;
pub use weights::{
    DeviceOrHost, MmapPleShards, PleNgramTable, Qwen4Abliteration, Qwen4BasisEdit,
    Qwen4DensePrecision, Qwen4ExpertFormat, Qwen4LayerEdit, Qwen4LmHeadPrecision,
    Qwen4MtpRoutedExperts, Qwen4OffloadMode, Qwen4PleResidency, Qwen4RoutedExperts, Qwen4Weights,
};
