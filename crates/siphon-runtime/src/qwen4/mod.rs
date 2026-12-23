//! Qwen 4 MoE (`qwen4_moe`) weight loading and CUDA inference runner.

mod abliteration;
mod compact_head;
mod cpu_moe;
pub mod dflash2;
mod flashhead;
mod lora;
pub mod model;
mod mtp_adaptive;
mod ple_io;
mod prefix_cache;
mod prompt_lookup;
pub mod vision;
pub mod weights;

pub use abliteration::{Qwen4Abliteration, Qwen4BasisEdit, Qwen4LayerEdit};
pub use cpu_moe::{cpu_moe_avx512_supported, cpu_moe_isa_name, cpu_moe_supported};
pub use dflash2::{
    DEFAULT_QWEN4_DFLASH2_DRAFT, DFLASH2_BLOCK, MAX_QWEN4_DFLASH2_DRAFT, Qwen4Dflash2ConvWeights,
    Qwen4Dflash2LayerWeights, Qwen4Dflash2Weights,
};
pub use lora::{Qwen4LayerLora, Qwen4Lora, Qwen4LoraPair};
pub use model::{
    DEFAULT_QWEN4_CHUNK, DEFAULT_QWEN4_DRAFT, EvalOptions, LogprobComparison, MAX_QWEN4_BATCH,
    MAX_QWEN4_BATCH_VERIFY, MAX_QWEN4_DRAFT, MAX_QWEN4_VERIFY, MtpAdaptiveStats, PromptLookupStats,
    Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode, Qwen4KvPools, Qwen4Model, SequenceEval,
    SpecStepResult,
};
pub use ple_io::{MmapPleShards, PleNgramTable};
pub use vision::Qwen4VisionTower;
pub use weights::{
    DeviceOrHost, Qwen4DensePrecision, Qwen4ExpertFormat, Qwen4LmHeadPrecision,
    Qwen4MtpRoutedExperts, Qwen4OffloadMode, Qwen4PleResidency, Qwen4RoutedExperts, Qwen4Weights,
};

impl std::str::FromStr for Qwen4KvMode {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> anyhow::Result<Self> {
        match raw {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "fp8-host" => Ok(Self::Fp8Host),
            "nvfp4-host" => Ok(Self::Nvfp4Host),
            other => anyhow::bail!(
                "unknown --kv format {other:?} (expected bf16, fp8, fp8-host, or nvfp4-host)"
            ),
        }
    }
}

impl std::str::FromStr for Qwen4GdnStateMode {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> anyhow::Result<Self> {
        match raw {
            "f32" => Ok(Self::F32),
            "fp16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => anyhow::bail!(
                "unknown --gdn-state format {other:?} (expected f32, fp16, bf16, or fp8)"
            ),
        }
    }
}

impl std::str::FromStr for Qwen4IndexerMode {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> anyhow::Result<Self> {
        match raw {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => anyhow::bail!("unknown --indexer format {other:?} (expected bf16 or fp8)"),
        }
    }
}

impl std::str::FromStr for Qwen4PleResidency {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> anyhow::Result<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "pinned" => Ok(Self::Pinned),
            "mmap" => Ok(Self::Mmap),
            other => {
                anyhow::bail!("unknown --ple residency {other:?} (expected auto, pinned, or mmap)")
            }
        }
    }
}

impl Qwen4OffloadMode {
    /// Parses `--offload-experts-mode` (`gpu-uva`, `cpu-simd`, `cpu-avx512`, `hybrid`) together
    /// with optional hybrid CPU slot/layer splits.
    #[must_use]
    pub fn parse(mode: &str, cpu_slots: Option<usize>, cpu_layers: Option<usize>) -> Self {
        match mode {
            "cpu-simd" | "cpu-avx512" => Self::CpuAvx512,
            "hybrid" => Self::Hybrid {
                cpu_slots,
                cpu_layers,
            },
            _ => Self::GpuUva,
        }
    }
}
