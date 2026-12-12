//! Hardware schedule specification, architecture adaptation, and invariant validator.
//!
//! Enforces real hardware constraints across NVIDIA Ada (`sm_89`), NVIDIA Blackwell (`sm_120a`),
//! Apple Silicon Metal, Vulkan cooperative-matrix GPUs, and CPU SIMD targets (AVX-512, AVX2,
//! ARM NEON).

use std::{fmt, str::FromStr};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::spec::{KernelBody, QuantEncoding};

/// Maximum dynamic shared memory per CTA on NVIDIA Ada (`sm_89`) and Blackwell (`sm_120a`) consumer/workstation SKUs (99 KiB).
pub const CUDA_MAX_SMEM_BYTES: usize = 99 * 1024;

/// Maximum threadgroup memory on Apple Silicon Metal GPUs (32 KiB).
pub const METAL_MAX_SMEM_BYTES: usize = 32 * 1024;

/// Conservative portable shared memory budget for Vulkan compute workgroups (48 KiB).
pub const VULKAN_MAX_SMEM_BYTES: usize = 48 * 1024;

/// Supported lowering targets for the Tile-Schedule Kernel DSL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TargetArch {
    /// NVIDIA Ada Lovelace (`sm_89`, RTX 40-series): no PDL, no TMA, no clusters, no FP4 MMA.
    CudaSm89,
    /// NVIDIA Blackwell (`sm_120a`, RTX 50-series / RTX PRO Blackwell): PDL, TMA, clusters, FP4/FP8 MMA.
    CudaSm120a,
    /// Apple Silicon Metal 3.x (`simdgroup_matrix` + `simd_sum`).
    Metal,
    /// Vulkan 1.3 / GLSL 4.60 (`GL_KHR_shader_subgroup_arithmetic` + `GL_KHR_cooperative_matrix`).
    VulkanCoopMat,
    /// x86-64 AVX-512F/VL C++20 SIMD target.
    CpuAvx512,
    /// x86-64 AVX2 + FMA C++20 SIMD target.
    CpuAvx2,
    /// AArch64 ARM NEON C++20 SIMD target.
    CpuNeon,
}

impl TargetArch {
    /// All supported target architectures in canonical order.
    pub const ALL: [Self; 7] = [
        Self::CudaSm89,
        Self::CudaSm120a,
        Self::Metal,
        Self::VulkanCoopMat,
        Self::CpuAvx512,
        Self::CpuAvx2,
        Self::CpuNeon,
    ];

    /// Canonical CLI/JSON identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaSm89 => "cuda-sm89",
            Self::CudaSm120a => "cuda-sm120a",
            Self::Metal => "metal",
            Self::VulkanCoopMat => "vulkan",
            Self::CpuAvx512 => "cpu-avx512",
            Self::CpuAvx2 => "cpu-avx2",
            Self::CpuNeon => "cpu-neon",
        }
    }

    /// Returns `true` if this target lowers to CUDA C++.
    #[must_use]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::CudaSm89 | Self::CudaSm120a)
    }

    /// Returns `true` if this target lowers to host CPU C++20 SIMD.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon)
    }

    /// Maximum on-chip shared/threadgroup memory budget in bytes, if applicable.
    #[must_use]
    pub const fn max_smem_bytes(self) -> Option<usize> {
        match self {
            Self::CudaSm89 | Self::CudaSm120a => Some(CUDA_MAX_SMEM_BYTES),
            Self::Metal => Some(METAL_MAX_SMEM_BYTES),
            Self::VulkanCoopMat => Some(VULKAN_MAX_SMEM_BYTES),
            Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon => None,
        }
    }

    /// Default source file extension for emitted kernels.
    #[must_use]
    pub const fn file_ext(self) -> &'static str {
        match self {
            Self::CudaSm89 | Self::CudaSm120a => "cu",
            Self::Metal => "metal",
            Self::VulkanCoopMat => "comp",
            Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon => "cpp",
        }
    }
}

impl fmt::Display for TargetArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TargetArch {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda-sm89" | "sm_89" | "sm89" | "ada" => Ok(Self::CudaSm89),
            "cuda-sm120a" | "cuda-sm120" | "sm_120a" | "sm120a" | "blackwell" => {
                Ok(Self::CudaSm120a)
            }
            "metal" | "msl" => Ok(Self::Metal),
            "vulkan" | "vulkan-coopmat" | "glsl" => Ok(Self::VulkanCoopMat),
            "cpu-avx512" | "avx512" => Ok(Self::CpuAvx512),
            "cpu-avx2" | "avx2" => Ok(Self::CpuAvx2),
            "cpu-neon" | "neon" => Ok(Self::CpuNeon),
            other => bail!(
                "unknown target arch {other:?}; expected one of: cuda-sm89, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon"
            ),
        }
    }
}

/// Global memory load caching and asynchronous staging strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadPolicy {
    /// Cache at all levels (`ld.global.ca` / normal cached load).
    CachedCa,
    /// Streaming load bypassing L1 (`ld.global.cs` / `L1::no_allocate`).
    StreamingCs,
    /// L1-bypass + L2 evict-first hint (`createpolicy.fractional.L2::evict_first` + `L2::cache_hint`).
    EvictFirstL2,
    /// Asynchronous global-to-shared copy pipeline (`cp.async.cg.shared.global`).
    CpAsync,
    /// Blackwell/Hopper 2D TMA bulk tensor copy (`cp.async.bulk.tensor.2d` + `mbarrier`).
    TmaBulk,
}

/// Placement of `pdl_trigger()` (`griddepcontrol.launch_dependents`) inside a CUDA kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdlTrigger {
    /// Do not emit `pdl_trigger()`.
    #[default]
    None,
    /// Trigger successor launch early, after the given preload/pipeline stage index.
    EarlyStage(u8),
    /// Trigger successor launch right before the epilogue store.
    BeforeEpilogue,
    /// Trigger successor launch after storing results.
    AfterStore,
}

/// Programmatic Dependent Launch (PDL) overlap contract (Blackwell `sm_120a` / Hopper+).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PdlPolicy {
    /// Whether this kernel is launched with programmatic stream serialization.
    pub enabled: bool,
    /// Issue `preload_stages` read-only weight loads before calling branch-guarded `pdl_wait()`.
    pub wait_after_preload: bool,
    /// Where to emit `pdl_trigger()` to wake the dependent kernel.
    pub trigger: PdlTrigger,
}

impl PdlPolicy {
    /// Returns a completely disabled PDL policy (required on `sm_89`, Metal, Vulkan, CPU).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            wait_after_preload: false,
            trigger: PdlTrigger::None,
        }
    }
}

/// Hardware scope of cross-lane / cross-warp reductions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceScope {
    /// Single-warp/simdgroup butterfly reduction (`__shfl_xor_sync` / `simd_sum` / `subgroupAdd`).
    #[default]
    Warp,
    /// CTA / threadgroup shared-memory reduction across warps.
    Block,
    /// Blackwell thread-block cluster reduction (`__cluster_dims__(size, 1, 1)`).
    Cluster {
        /// Number of CTAs in the 1D cluster (portable `<= 8`, GB202 `16`).
        size: u8,
    },
}

/// Matrix multiply-accumulate (MMA / tensor core) instruction family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmaInst {
    /// Scalar / vector FMA (no matrix core instruction).
    #[default]
    None,
    /// CUDA `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (Ada + Blackwell).
    CudaM16n8k16Bf16,
    /// CUDA `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (Ada + Blackwell).
    CudaM16n8k16F16,
    /// Blackwell block-scaled NVFP4/MXFP4 MMA (`sm_120a` only).
    CudaMxf4Nvf4Sm120,
    /// Blackwell block-scaled MXFP8 MMA (`sm_120a` only).
    CudaMxf8Sm120,
    /// Apple Silicon Metal `simdgroup_float8x8` / `simdgroup_multiply_accumulate`.
    MetalSimdgroup8x8,
    /// Vulkan `VK_KHR_cooperative_matrix` 16x16x16 (`coopMatMulAdd`).
    VulkanCoopMat16x16,
}

/// Register, spill, and SMEM occupancy contract verified at validation and emit time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OccupancyContract {
    /// Minimum resident blocks per SM (emitted in `__launch_bounds__(threads, min_blocks)`).
    pub min_blocks_per_sm: u32,
    /// Optional register ceiling per thread (passed to `--maxrregcount` when set).
    pub max_registers: Option<u32>,
    /// Maximum tolerated register spill bytes (Siphon requires `0` on hot kernels).
    pub max_spills: u32,
    /// Declared dynamic shared memory budget in bytes.
    pub max_dynamic_smem: usize,
}

impl Default for OccupancyContract {
    fn default() -> Self {
        Self {
            min_blocks_per_sm: 2,
            max_registers: None,
            max_spills: 0,
            max_dynamic_smem: 0,
        }
    }
}

/// Complete tile, pipeline, memory-policy, MMA, and occupancy schedule for a kernel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSchedule {
    /// Threads per thread-block / threadgroup / workgroup.
    pub block_threads: u32,
    /// Output rows computed per warp / simdgroup / subgroup.
    pub rows_per_warp: u32,
    /// M tile dimension (rows per CTA).
    pub tile_m: u32,
    /// N tile dimension (columns per CTA).
    pub tile_n: u32,
    /// K tile dimension (reduction chunk per stage).
    pub tile_k: u32,
    /// Split-K factor across grid Z (`1` = no split-K).
    pub split_k: u32,
    /// Vectorized load width in bytes (power of two: 4, 8, 16, 32, or 64).
    pub vec_bytes: u32,
    /// Inner loop unroll factor.
    pub unroll: u32,
    /// Global memory load caching / async copy strategy.
    pub load_policy: LoadPolicy,
    /// Number of pipeline stages (`>= 1`).
    pub stages: u32,
    /// Number of read-only weight stages preloaded before `pdl_wait()` (`<= stages`).
    pub preload_stages: u32,
    /// Programmatic Dependent Launch overlap configuration.
    pub pdl: PdlPolicy,
    /// Reduction scope across warp, block, or cluster.
    pub reduce_scope: ReduceScope,
    /// Tensor core / cooperative matrix instruction selection.
    pub mma: MmaInst,
    /// Occupancy, register, spill, and SMEM budget contract.
    pub occupancy: OccupancyContract,
}

impl TileSchedule {
    /// Estimates the shared/threadgroup memory footprint in bytes required by `body` under this schedule.
    #[must_use]
    pub fn estimate_smem_bytes(&self, body: &KernelBody) -> usize {
        let warps = (self.block_threads as usize).div_ceil(32);
        let estimated = match body {
            KernelBody::QuantGemv { k, act_enc, .. } => {
                let x_bytes = act_enc.payload_row_bytes(*k);
                let reduce_bytes = if matches!(
                    self.reduce_scope,
                    ReduceScope::Block | ReduceScope::Cluster { .. }
                ) {
                    warps * (self.rows_per_warp as usize) * 4
                } else {
                    0
                };
                x_bytes + reduce_bytes
            }
            KernelBody::TiledGemm {
                act_enc,
                weight_enc,
                ..
            } => {
                let stages = (self.stages as usize).max(1);
                let tm = self.tile_m as usize;
                let tn = self.tile_n as usize;
                let tk = self.tile_k as usize;
                let a_tile = tm * act_enc.payload_row_bytes(tk);
                let b_tile = tn * weight_enc.payload_row_bytes(tk);
                let scale_tile = if *act_enc == QuantEncoding::Nvfp4
                    || *weight_enc == QuantEncoding::Nvfp4
                    || self.mma == MmaInst::CudaMxf4Nvf4Sm120
                {
                    (tm + tn) * tk.div_ceil(16)
                } else {
                    0
                };
                stages * (a_tile + b_tile + scale_tile)
            }
            KernelBody::RmsNorm { .. } => warps * 4 + 64,
            KernelBody::SwiGluFused {
                hidden,
                act_enc,
                grouped_experts,
                ..
            } => {
                if grouped_experts.is_some() {
                    0
                } else {
                    act_enc.payload_row_bytes(*hidden) + warps * 8
                }
            }
            KernelBody::MoeCombine { .. } => warps * (self.rows_per_warp as usize) * 4 + 256,
            KernelBody::AttentionDecode { head_dim, .. } => *head_dim * 4 + warps * 8,
            KernelBody::RecurrentGdnStep { head_dim, .. } => *head_dim * 4 * 2 + warps * 4,
            KernelBody::Custom(custom) => custom.smem_bytes,
        };
        estimated.max(self.occupancy.max_dynamic_smem)
    }

    /// Validates all schedule and kernel invariants against real hardware laws for `arch`.
    #[expect(
        clippy::too_many_lines,
        reason = "Checks all per-architecture hardware invariants in one cohesive match."
    )]
    pub fn validate(&self, body: &KernelBody, arch: TargetArch) -> anyhow::Result<()> {
        validate_body(body, arch)?;

        ensure!(
            self.block_threads > 0 && self.block_threads <= 1024,
            "block_threads ({}) must be in 1..=1024",
            self.block_threads
        );
        ensure!(
            self.block_threads.is_multiple_of(32),
            "block_threads ({}) must be a multiple of 32",
            self.block_threads
        );
        ensure!(self.rows_per_warp > 0, "rows_per_warp must be >= 1");
        ensure!(
            self.tile_m > 0 && self.tile_n > 0 && self.tile_k > 0,
            "tile dimensions ({}, {}, {}) must all be >= 1",
            self.tile_m,
            self.tile_n,
            self.tile_k
        );
        ensure!(self.split_k > 0, "split_k must be >= 1");
        ensure!(self.unroll > 0, "unroll must be >= 1");
        ensure!(
            self.vec_bytes > 0 && self.vec_bytes.is_power_of_two() && self.vec_bytes <= 64,
            "vec_bytes ({}) must be a power of two in 1..=64",
            self.vec_bytes
        );
        if !arch.is_cpu() {
            ensure!(
                self.vec_bytes <= 16,
                "vec_bytes ({}) exceeds 16-byte vector load width on {arch}",
                self.vec_bytes
            );
        }
        ensure!(self.stages >= 1, "stages must be >= 1");
        ensure!(
            self.preload_stages <= self.stages,
            "preload_stages ({}) cannot exceed stages ({})",
            self.preload_stages,
            self.stages
        );
        ensure!(
            self.occupancy.min_blocks_per_sm >= 1,
            "occupancy.min_blocks_per_sm must be >= 1"
        );
        ensure!(
            self.occupancy.max_spills == 0,
            "occupancy.max_spills ({}) must be 0 (register spills are forbidden on Siphon hot kernels)",
            self.occupancy.max_spills
        );

        match arch {
            TargetArch::CudaSm89 => {
                ensure!(
                    self.load_policy != LoadPolicy::TmaBulk,
                    "LoadPolicy::TmaBulk is unsupported on Ada (cuda-sm89); use CpAsync or adapt_for_arch()"
                );
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::CudaMxf4Nvf4Sm120
                            | MmaInst::CudaMxf8Sm120
                            | MmaInst::MetalSimdgroup8x8
                            | MmaInst::VulkanCoopMat16x16
                    ),
                    "MmaInst::{:?} is unsupported on Ada (cuda-sm89); use CudaM16n8k16Bf16/F16 or None",
                    self.mma
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL (Programmatic Dependent Launch) is unsupported on Ada (cuda-sm89); disable pdl or call adapt_for_arch()"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters ({:?}) are unsupported on Ada (cuda-sm89)",
                    self.reduce_scope
                );
            }
            TargetArch::CudaSm120a => {
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::MetalSimdgroup8x8 | MmaInst::VulkanCoopMat16x16
                    ),
                    "MmaInst::{:?} is not a CUDA MMA instruction for cuda-sm120a",
                    self.mma
                );
                if let ReduceScope::Cluster { size } = self.reduce_scope {
                    ensure!(
                        (2..=16).contains(&size) && size.is_power_of_two(),
                        "cluster size ({size}) on cuda-sm120a must be a power of two in 2..=16"
                    );
                }
            }
            TargetArch::Metal => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is a CUDA-only async copy mechanism and is unsupported on Metal",
                    self.load_policy
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL is CUDA Blackwell-only and unsupported on Metal"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on Metal"
                );
                ensure!(
                    matches!(self.mma, MmaInst::None | MmaInst::MetalSimdgroup8x8),
                    "MmaInst::{:?} is unsupported on Metal (expected None or MetalSimdgroup8x8)",
                    self.mma
                );
            }
            TargetArch::VulkanCoopMat => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on Vulkan",
                    self.load_policy
                );
                ensure!(!self.pdl.enabled, "PDL is unsupported on Vulkan");
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on Vulkan"
                );
                ensure!(
                    matches!(self.mma, MmaInst::None | MmaInst::VulkanCoopMat16x16),
                    "MmaInst::{:?} is unsupported on Vulkan (expected None or VulkanCoopMat16x16)",
                    self.mma
                );
            }
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on CPU target {arch}",
                    self.load_policy
                );
                ensure!(!self.pdl.enabled, "PDL is unsupported on CPU target {arch}");
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on CPU target {arch}"
                );
                ensure!(
                    self.mma == MmaInst::None,
                    "GPU MMA instruction {:?} is unsupported on CPU target {arch}",
                    self.mma
                );
            }
        }

        if let Some(limit) = arch.max_smem_bytes() {
            let needed = self.estimate_smem_bytes(body);
            ensure!(
                needed <= limit,
                "shared memory budget overflow on {arch}: schedule requires {needed} bytes (declared dynamic {}), exceeding limit of {limit} bytes",
                self.occupancy.max_dynamic_smem
            );
        }

        Ok(())
    }

    /// Cleanly lowers Blackwell-only or foreign-architecture schedule knobs to the closest legal
    /// schedule for `arch`, guaranteeing `self.adapt_for_arch(body, arch).validate(body, arch)`
    /// succeeds for any valid [`KernelBody`].
    #[expect(
        clippy::too_many_lines,
        reason = "Handles per-architecture schedule lowering across all 7 TargetArch variants."
    )]
    #[must_use]
    pub fn adapt_for_arch(&self, body: &KernelBody, arch: TargetArch) -> Self {
        let mut s = self.clone();
        s.block_threads = s.block_threads.clamp(32, 1024);
        s.block_threads = (s.block_threads / 32).max(1) * 32;
        s.rows_per_warp = s.rows_per_warp.max(1);
        s.tile_m = s.tile_m.max(1);
        s.tile_n = s.tile_n.max(1);
        s.tile_k = s.tile_k.max(1);
        s.split_k = s.split_k.max(1);
        s.unroll = s.unroll.max(1);
        s.stages = s.stages.max(1);
        s.preload_stages = s.preload_stages.min(s.stages);
        s.occupancy.min_blocks_per_sm = s.occupancy.min_blocks_per_sm.max(1);
        s.occupancy.max_spills = 0;

        match arch {
            TargetArch::CudaSm89 => {
                s.pdl = PdlPolicy::disabled();
                if s.load_policy == LoadPolicy::TmaBulk {
                    s.load_policy = LoadPolicy::CpAsync;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = match s.mma {
                    MmaInst::None => MmaInst::None,
                    MmaInst::CudaM16n8k16Bf16 | MmaInst::CudaM16n8k16F16 => s.mma,
                    MmaInst::CudaMxf4Nvf4Sm120
                    | MmaInst::CudaMxf8Sm120
                    | MmaInst::MetalSimdgroup8x8
                    | MmaInst::VulkanCoopMat16x16 => {
                        if matches!(body.primary_encoding(), QuantEncoding::F16) {
                            MmaInst::CudaM16n8k16F16
                        } else {
                            MmaInst::CudaM16n8k16Bf16
                        }
                    }
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                if matches!(
                    body,
                    KernelBody::SwiGluFused {
                        grouped_experts: Some(_),
                        ..
                    }
                ) {
                    s.occupancy.min_blocks_per_sm = s.occupancy.min_blocks_per_sm.min(6);
                }
                s.clamp_smem_for_limit(body, CUDA_MAX_SMEM_BYTES);
            }
            TargetArch::CudaSm120a => {
                if let ReduceScope::Cluster { size } = s.reduce_scope {
                    let clamped = size.clamp(2, 16).next_power_of_two().min(16);
                    s.reduce_scope = ReduceScope::Cluster { size: clamped };
                }
                if matches!(
                    s.mma,
                    MmaInst::MetalSimdgroup8x8 | MmaInst::VulkanCoopMat16x16
                ) {
                    s.mma = MmaInst::CudaM16n8k16Bf16;
                }
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, CUDA_MAX_SMEM_BYTES);
            }
            TargetArch::Metal => {
                s.pdl = PdlPolicy::disabled();
                if matches!(s.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync) {
                    s.load_policy = LoadPolicy::CachedCa;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = if s.mma != MmaInst::None || matches!(body, KernelBody::TiledGemm { .. }) {
                    MmaInst::MetalSimdgroup8x8
                } else {
                    MmaInst::None
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, METAL_MAX_SMEM_BYTES);
            }
            TargetArch::VulkanCoopMat => {
                s.pdl = PdlPolicy::disabled();
                if matches!(s.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync) {
                    s.load_policy = LoadPolicy::CachedCa;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = if s.mma != MmaInst::None || matches!(body, KernelBody::TiledGemm { .. }) {
                    MmaInst::VulkanCoopMat16x16
                } else {
                    MmaInst::None
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, VULKAN_MAX_SMEM_BYTES);
            }
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                s.pdl = PdlPolicy::disabled();
                s.load_policy = LoadPolicy::CachedCa;
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = MmaInst::None;
                s.vec_bytes = match arch {
                    TargetArch::CpuAvx512 => 64,
                    TargetArch::CpuAvx2 => 32,
                    TargetArch::CpuNeon => 16,
                    _ => unreachable!(),
                };
                s.occupancy.max_dynamic_smem = 0;
            }
        }
        s
    }

    fn clamp_smem_for_limit(&mut self, body: &KernelBody, limit: usize) {
        self.occupancy.max_dynamic_smem = self.occupancy.max_dynamic_smem.min(limit);
        while self.estimate_smem_bytes(body) > limit {
            if self.stages > 1 {
                self.stages -= 1;
                self.preload_stages = self.preload_stages.min(self.stages);
            } else if self.tile_k > 16 {
                self.tile_k /= 2;
            } else if self.tile_n > 16 {
                self.tile_n /= 2;
            } else if self.tile_m > 16 {
                self.tile_m /= 2;
            } else {
                break;
            }
        }
    }
}

fn validate_body(body: &KernelBody, arch: TargetArch) -> anyhow::Result<()> {
    match body {
        KernelBody::QuantGemv {
            m,
            k,
            grouped_experts,
            ..
        } => {
            ensure!(
                *m > 0 && *k > 0,
                "QuantGemv m ({m}) and k ({k}) must be > 0"
            );
            if let Some(e) = *grouped_experts {
                ensure!(e > 0, "QuantGemv grouped_experts must be > 0");
            }
        }
        KernelBody::TiledGemm { m, n, k, .. } => {
            ensure!(
                *m > 0 && *n > 0 && *k > 0,
                "TiledGemm dimensions ({m}, {n}, {k}) must be > 0"
            );
        }
        KernelBody::RmsNorm { hidden, eps, .. } => {
            ensure!(*hidden > 0, "RmsNorm hidden ({hidden}) must be > 0");
            ensure!(
                eps.is_finite() && *eps > 0.0,
                "RmsNorm eps ({eps}) must be finite and > 0"
            );
        }
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            grouped_experts,
            ..
        } => {
            ensure!(
                *hidden > 0 && *intermediate > 0,
                "SwiGluFused hidden ({hidden}) and intermediate ({intermediate}) must be > 0"
            );
            if let Some(e) = *grouped_experts {
                ensure!(e > 0, "SwiGluFused grouped_experts must be > 0");
            }
        }
        KernelBody::MoeCombine { hidden, top_k, .. } => {
            ensure!(
                *hidden > 0 && *top_k > 0,
                "MoeCombine hidden ({hidden}) and top_k ({top_k}) must be > 0"
            );
        }
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            split_kv,
            ..
        } => {
            ensure!(*head_dim > 0, "AttentionDecode head_dim must be > 0");
            ensure!(
                *num_q_heads > 0 && *num_kv_heads > 0 && num_q_heads % num_kv_heads == 0,
                "AttentionDecode num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            );
            ensure!(*split_kv > 0, "AttentionDecode split_kv must be > 0");
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_heads > 0,
                "RecurrentGdnStep head_dim ({head_dim}) and num_heads ({num_heads}) must be > 0"
            );
        }
        KernelBody::Custom(custom) => {
            custom.validate_for_arch(arch)?;
        }
    }
    Ok(())
}
