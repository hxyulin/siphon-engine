//! Kernel program specification and quantized tensor algebra for Siphon's Tile-Schedule DSL.
//!
//! A [`KernelProgram`] pairs an abstract [`KernelBody`] (quantized GEMV, tiled GEMM, fused
//! RMSNorm, SwiGLU, MoE combine, split-KV decode attention, or recurrent Gated DeltaNet step)
//! with a hardware [`TileSchedule`] and composable [`EpilogueOp`] chain. Programs serialize
//! cleanly to and from JSON so external autotuners (such as `siphon-opt`) can mutate schedules
//! and emit backend code deterministically.

use std::fmt;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use crate::dsl::{
    EmittedKernelSource,
    epilogue::EpilogueOp,
    ext::CustomKernelOp,
    lower_cpu, lower_cuda, lower_metal, lower_vulkan,
    schedule::{TargetArch, TileSchedule},
};

/// Element / block-quantized tensor encoding supported by Siphon's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantEncoding {
    /// IEEE-754 32-bit floating point.
    F32,
    /// Brain floating point 16-bit (`bfloat16`).
    Bf16,
    /// IEEE-754 16-bit floating point (`half`).
    F16,
    /// OCP FP8 E4M3 without block scales.
    Fp8E4m3,
    /// OCP MXFP8: FP8 E4M3 elements with one UE8M0 power-of-two scale per 32 elements.
    Mxfp8,
    /// NVIDIA NVFP4: E2M1 nibbles with one FP8 E4M3 scale per 16 elements and an F32 outer scale.
    Nvfp4,
    /// 4-bit symmetric/affine integer quantization with one FP16 scale per 32 elements.
    Int4G32,
    /// 4-bit affine integer quantization (`w = q * scale + bias`) with one FP16 scale/bias per 64 elements.
    Int4G64,
    /// Signed 32-bit integer metadata/index element (`int32_t`).
    I32,
    /// Unsigned 32-bit integer metadata/packed-word element (`uint32_t`).
    U32,
}

impl QuantEncoding {
    /// Nominal storage bits per logical element (excluding separate scale buffers).
    #[must_use]
    pub const fn payload_bits(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::Bf16 | Self::F16 => 16,
            Self::Fp8E4m3 | Self::Mxfp8 => 8,
            Self::Nvfp4 | Self::Int4G32 | Self::Int4G64 => 4,
        }
    }

    /// Block scale group size in elements, if this encoding uses per-group scales.
    #[must_use]
    pub const fn group_size(self) -> Option<usize> {
        match self {
            Self::Int4G64 => Some(64),
            Self::Mxfp8 | Self::Int4G32 => Some(32),
            Self::Nvfp4 => Some(16),
            Self::F32 | Self::Bf16 | Self::F16 | Self::Fp8E4m3 | Self::I32 | Self::U32 => None,
        }
    }

    /// Returns `true` for 4-bit encodings packed two elements per byte.
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Int4G32 | Self::Int4G64)
    }

    /// Returns `true` for block-scaled encodings requiring a companion scale buffer.
    #[must_use]
    pub const fn has_block_scales(self) -> bool {
        self.group_size().is_some()
    }

    /// Returns `true` if this encoding carries a per-row/tensor F32 outer scale (`Nvfp4`).
    #[must_use]
    pub const fn has_outer_scale(self) -> bool {
        matches!(self, Self::Nvfp4)
    }

    /// Byte size of one contiguous payload row of `cols` elements.
    #[must_use]
    pub const fn payload_row_bytes(self, cols: usize) -> usize {
        (cols * self.payload_bits()).div_ceil(8)
    }

    /// Canonical CUDA C++ scalar/storage element type name.
    #[must_use]
    pub const fn cuda_storage_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::Bf16 => "__nv_bfloat16",
            Self::F16 => "__half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 => "uint8_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I32 => "int32_t",
        }
    }

    /// Canonical Metal Shading Language storage element type name.
    #[must_use]
    pub const fn metal_storage_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::Bf16 => "bfloat",
            Self::F16 => "half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 => "uchar",
            Self::Int4G64 | Self::U32 => "uint",
            Self::I32 => "int",
        }
    }

    /// Canonical GLSL 4.60 buffer element type name.
    #[must_use]
    pub const fn glsl_storage_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "float16_t",
            Self::I32 => "int",
            Self::Bf16
            | Self::Fp8E4m3
            | Self::Mxfp8
            | Self::Nvfp4
            | Self::Int4G32
            | Self::Int4G64
            | Self::U32 => "uint",
        }
    }

    /// Canonical C++20 host SIMD element storage type name.
    #[must_use]
    pub const fn cpp_storage_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::Bf16 | Self::F16 => "uint16_t",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 => "uint8_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I32 => "int32_t",
        }
    }

    /// Short lowercase identifier for tables and diagnostics.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4G32 => "int4_g32",
            Self::Int4G64 => "int4_g64",
            Self::I32 => "i32",
            Self::U32 => "u32",
        }
    }
}

impl fmt::Display for QuantEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// Semantic memory role of a kernel pointer argument.
///
/// Controls CUDA pointer qualification and PDL (Programmatic Dependent Launch) safety:
/// under PDL, only [`ArgRole::ReadOnlyWeight`] pointers may carry `__restrict__` or be
/// preloaded before `pdl_wait()`. Marking [`ArgRole::ActivationIn`], [`ArgRole::Scratch`],
/// [`ArgRole::State`], or [`ArgRole::Metadata`] as `__restrict__` permits `ptxas` to emit
/// `ld.global.nc` and hoist reads of an earlier kernel's output above `pdl_wait()`, reading
/// stale data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArgRole {
    /// Immutable model weight or scale tensor safe for `__restrict__` and pre-`pdl_wait()` loads.
    ReadOnlyWeight,
    /// Dynamic activation input produced by a preceding kernel (MUST NOT be `__restrict__` under PDL).
    ActivationIn,
    /// Kernel output tensor.
    Output,
    /// Temporary workspace / split-K partial scratch buffer.
    Scratch,
    /// Persistent mutable state (KV cache, GDN recurrent state, conv state).
    State,
    /// Dynamic runtime metadata (expert routing IDs, token counts, sequence lengths).
    Metadata,
}

impl ArgRole {
    /// Returns `true` if a CUDA pointer parameter with this role may carry `__restrict__`.
    ///
    /// When `pdl_enabled` is `true`, ONLY [`Self::ReadOnlyWeight`] is permitted to carry
    /// `__restrict__`, matching the invariant audited by `scripts/pdl_audit.py`.
    #[must_use]
    pub const fn allows_cuda_restrict(self, pdl_enabled: bool) -> bool {
        if pdl_enabled {
            matches!(self, Self::ReadOnlyWeight)
        } else {
            matches!(
                self,
                Self::ReadOnlyWeight | Self::ActivationIn | Self::Output
            )
        }
    }

    /// Returns `true` if this argument may be read ahead of `pdl_wait()`.
    #[must_use]
    pub const fn safe_before_pdl_wait(self) -> bool {
        matches!(self, Self::ReadOnlyWeight)
    }
}

/// Memory layout of a tensor operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemLayout {
    /// Standard contiguous row-major `[rows, cols]`.
    RowMajor,
    /// Column-major `[cols, rows]`.
    ColMajor,
    /// MMA fragment-paired / swizzled layout for tensor core `ldmatrix` / `mma.sync`.
    PairedMma,
    /// Block-paged KV cache `[num_blocks, num_kv_heads, block_tokens, head_dim]`.
    PagedKv,
}

/// Typed pointer argument descriptor derived from a [`KernelBody`] + epilogue chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelArgSpec {
    /// Parameter identifier in emitted code.
    pub name: String,
    /// Semantic role (drives PDL `__restrict__` and preload legality).
    pub role: ArgRole,
    /// Element/block encoding.
    pub encoding: QuantEncoding,
    /// Tensor memory layout.
    pub layout: MemLayout,
    /// Whether the buffer is read-only (`const` in C++/CUDA/MSL, `readonly` in GLSL).
    pub read_only: bool,
}

/// Declarative algorithmic kernel body lowered across CUDA, Metal, Vulkan, and CPU SIMD.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KernelBody {
    /// Decode / single-token quantized matrix-vector product `y = W @ x` (with optional grouped MoE).
    QuantGemv {
        /// Output rows (`M`).
        m: usize,
        /// Inner reduction dimension (`K`).
        k: usize,
        /// Weight matrix quantization encoding.
        weight_enc: QuantEncoding,
        /// Input activation encoding.
        act_enc: QuantEncoding,
        /// Output tensor encoding.
        out_enc: QuantEncoding,
        /// Optional number of routed experts sharing the weight tensor layout.
        grouped_experts: Option<usize>,
    },
    /// Prefill / speculative-verify tiled matrix-matrix multiplication `C = A @ B^T`.
    TiledGemm {
        /// Batch / sequence rows (`M`).
        m: usize,
        /// Output features (`N`).
        n: usize,
        /// Inner reduction dimension (`K`).
        k: usize,
        /// Weight matrix encoding (`B`).
        weight_enc: QuantEncoding,
        /// Activation matrix encoding (`A`).
        act_enc: QuantEncoding,
        /// Output matrix encoding (`C`).
        out_enc: QuantEncoding,
    },
    /// RMS normalization with optional `(1 + w)` offset (Qwen/Gemma style) and fused residual add.
    RmsNorm {
        /// Hidden dimension (`K`).
        hidden: usize,
        /// Epsilon added to mean-square variance before `rsqrt`.
        eps: f32,
        /// Uses `(1.0 + weight[i])` when `true`, or `weight[i]` when `false`.
        one_plus_weight: bool,
        /// Fuses `x[i] += residual[i]` prior to normalization.
        residual_add: bool,
    },
    /// Fused dual-projection SwiGLU (`silu(x @ W_gate^T) * (x @ W_up^T)`).
    SwiGluFused {
        /// Input hidden dimension (`K`).
        hidden: usize,
        /// Intermediate FFN dimension (`N`).
        intermediate: usize,
        /// Weight encoding for both `W_gate` and `W_up`.
        weight_enc: QuantEncoding,
        /// Input activation encoding.
        act_enc: QuantEncoding,
        /// Output tensor encoding.
        out_enc: QuantEncoding,
        /// Optional top-k routed expert count (enables Qwen 4 drop-in grouped MoE decode ABI).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grouped_experts: Option<usize>,
    },
    /// MoE expert down-projection + top-K weighted scatter-add combine into hidden state.
    MoeCombine {
        /// Model hidden dimension.
        hidden: usize,
        /// Number of active experts combined per token (`top_k`).
        top_k: usize,
        /// Expert down-projection weight encoding.
        weight_enc: QuantEncoding,
    },
    /// Split-KV grouped-query attention (GQA) decode kernel with online softmax.
    AttentionDecode {
        /// Per-head dimension (`D`).
        head_dim: usize,
        /// Number of query heads.
        num_q_heads: usize,
        /// Number of KV heads (`num_q_heads % num_kv_heads == 0`).
        num_kv_heads: usize,
        /// KV cache encoding (e.g. `Fp8E4m3`, `Bf16`, `F16`).
        kv_enc: QuantEncoding,
        /// Number of K/V sequence splits computed in parallel across blocks.
        split_kv: usize,
    },
    /// Recurrent Gated DeltaNet (GDN) linear-attention state update step.
    RecurrentGdnStep {
        /// Per-head state dimension (`D`, state is `[D, D]` per head).
        head_dim: usize,
        /// Number of recurrent heads.
        num_heads: usize,
        /// Recurrent state encoding (`F32`, `Bf16`, `F16`).
        state_enc: QuantEncoding,
    },
    /// Open extension operator carrying typed per-backend inline intrinsics while inheriting
    /// all DSL safety contracts (PDL `__restrict__` hygiene, `__launch_bounds__`, validation).
    Custom(CustomKernelOp),
}

impl KernelBody {
    /// Short lowercase operator family name.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::QuantGemv { .. } => "quant_gemv",
            Self::TiledGemm { .. } => "tiled_gemm",
            Self::RmsNorm { .. } => "rms_norm",
            Self::SwiGluFused { .. } => "swiglu_fused",
            Self::MoeCombine { .. } => "moe_combine",
            Self::AttentionDecode { .. } => "attention_decode",
            Self::RecurrentGdnStep { .. } => "recurrent_gdn_step",
            Self::Custom(_) => "custom",
        }
    }

    /// Primary weight/cache/state encoding for summary tables.
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        match self {
            Self::QuantGemv { weight_enc, .. }
            | Self::TiledGemm { weight_enc, .. }
            | Self::SwiGluFused { weight_enc, .. }
            | Self::MoeCombine { weight_enc, .. } => *weight_enc,
            Self::RmsNorm { .. } => QuantEncoding::Bf16,
            Self::AttentionDecode { kv_enc, .. } => *kv_enc,
            Self::RecurrentGdnStep { state_enc, .. } => *state_enc,
            Self::Custom(custom) => custom.primary_encoding(),
        }
    }
}

/// Complete declarative kernel program combining algorithm, hardware tile schedule, and epilogue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelProgram {
    /// Unique kernel identifier / default emitted entry symbol.
    pub name: String,
    /// Core operator algorithm and tensor shapes/encodings.
    pub body: KernelBody,
    /// Hardware tiling, pipelining, MMA, occupancy, and PDL schedule.
    pub schedule: TileSchedule,
    /// Ordered post-accumulation epilogue transformations and store policy.
    #[serde(default)]
    pub epilogue: Vec<EpilogueOp>,
    /// Human-readable description of the kernel's purpose and model provenance.
    #[serde(default)]
    pub description: String,
}

impl KernelProgram {
    /// Serializes this kernel program to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> anyhow::Result<String> {
        serde_json::to_string_pretty(self).context("serializing KernelProgram to JSON")
    }

    /// Parses a [`KernelProgram`] from a JSON string.
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        serde_json::from_str(json).context("deserializing KernelProgram from JSON")
    }

    /// Validates that this program's schedule and body obey all hardware laws for `arch`.
    pub fn validate(&self, arch: TargetArch) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "kernel program name must not be empty"
        );
        self.schedule.validate(&self.body, arch)
    }

    /// Returns a copy of this program with its [`TileSchedule`] cleanly adapted for `arch`.
    #[must_use]
    pub fn adapted_for(&self, arch: TargetArch) -> Self {
        let mut copy = self.clone();
        copy.schedule = self.schedule.adapt_for_arch(&self.body, arch);
        copy
    }

    /// Validates and lowers this kernel program into target backend source code.
    pub fn emit(&self, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
        self.validate(arch)?;
        match arch {
            TargetArch::CudaSm89 | TargetArch::CudaSm120a => lower_cuda::emit_cuda(self, arch),
            TargetArch::Metal => lower_metal::emit_metal(self),
            TargetArch::VulkanCoopMat => lower_vulkan::emit_vulkan(self),
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                lower_cpu::emit_cpu(self, arch)
            }
        }
    }
}
