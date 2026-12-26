//! Loads checkpoint metadata and plans inference memory on the host across supported model
//! architectures (Inkling 2 Mini, Qwen 4 MoE, and generic Hugging Face checkpoints).
//!
//! Use [`ModelConfig`] (or architecture-specific [`TextConfig`] / [`Qwen4Config`]) for
//! decoder dimensions, [`Checkpoint`] for tensor metadata and bytes, and [`memory::Planner`]
//! to size GPU allocations. The [`vision`] module prepares image patches and their prompt
//! tokens on the CPU.
//!
//! # Example
//!
//! Inspect the vocabulary and tensor count before loading any weights onto a GPU.
//!
//! ```no_run
//! use siphon_engine::{Checkpoint, ModelConfig};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model_dir = "/path/to/checkpoint";
//! let config = ModelConfig::load(model_dir)?;
//! let checkpoint = Checkpoint::open(model_dir)?;
//! println!("{}", config.summary_line());
//! println!("Stored tensors: {}", checkpoint.tensors().count());
//! # Ok(())
//! # }
//! ```

pub mod arch;
pub mod arch_spec;
mod checkpoint;
mod config;
mod format;
pub mod http_client;
pub mod hy41;
pub mod memory;
pub mod mistral5;
pub mod models;
pub mod muse_glimmer;
pub mod muse_glimmer_vision;
pub mod prefix_hash;
pub mod qwen4;
pub mod race;
pub mod runtime;
pub mod state_contract;
pub mod tekken;
pub mod tree;
pub mod vision;

pub use arch::{
    GenericConfig, ModelArch, ModelCapabilities, ModelConfig, detect_model_arch,
    detect_model_arch_str,
};
pub use arch_spec::{
    DecoderArchSpec, DecoderKvMode, EmbedSpec, EngramSpec, FfnSpec, KvCacheEncSpec, LayerSpec,
    LmHeadSpec, MAX_ATTN_PART_SLOTS, MixerSpec, MoeActivation, NormKind, NormSpec, PosEncSpec,
    QkNormSpec, ResidualSpec, RopeScalingSpec, RouterKind, SWA_RING_EXTRA, SparseAttnKind,
    SpeculatorSpec, WeightNameScheme,
};
pub use checkpoint::{Checkpoint, MmapSlice, TensorEntry};
pub use config::{LoopConfig, TextConfig};
pub use format::{
    KvFormat, LmHeadFormat, MIXED_FP8_VISITS, Mxfp8ExpertFormat, Nvfp4ScaleFormat,
    OutputProjection, VisionFormat, WeightFormat,
};
pub use hy41::{CompressedIndexerSpec, Dfly2Spec};
pub use mistral5::{
    Mistral5BlockSpec, Mistral5Config, Mistral5DsaConfig, Mistral5FfnType, Mistral5GdpConfig,
    Mistral5MixerType, Mistral5MoeConfig, Mistral5MtpConfig, Mistral5WideResidualConfig,
    blocks_of_sublayers, canonicalize_weight_name, parse_hybrid_layer_pattern,
};
pub use models::transformer::TransformerConfig;
pub use muse_glimmer::{
    Dflash2StepResult, MuseGlimmerConfig, MuseGlimmerDflashConfig, MuseGlimmerKvMode,
    MuseGlimmerVramBudget,
};
pub use muse_glimmer_vision::{
    MuseGlimmerPreparedImage, MuseGlimmerVisionConfig, prepare_muse_glimmer_image,
};
pub use qwen4::{
    Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, Qwen4VisionConfig, Qwen4VisionTokens,
    TokenIdOrList, compute_mrope_positions,
};
pub use runtime::{
    BackendKind, BatchMedia, BatchModel, BatchPrefillResult, SamplingParams, SpecStepOutput,
};
pub use state_contract::{
    AtomicPrefixRegistry, BatchSlotForwarder, CoStoredPage, CowPageBank, CowStateHandle,
    PrefixRecoveryPlan, RetentionBound, StateRecoverability, StateResourceId,
};
pub use tekken::TekkenTokenizer;
