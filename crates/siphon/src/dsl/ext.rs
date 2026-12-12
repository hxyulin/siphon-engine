//! Extensible Kernel DSL primitives with typed per-backend inline intrinsics.
//!
//! [`CustomKernelOp`] lets external crates, autotuners, and Siphon's own self-hosted
//! [`crate::dsl::stdlib::KernelStdlib`] define arbitrary hardware-specialized kernels
//! using raw inline PTX / SASS intrinsics, Metal Shading Language 3.x, Vulkan GLSL 4.60,
//! or C++20 CPU SIMD — while still inheriting all DSL safety contracts:
//! - Strict PDL `__restrict__` hygiene via [`ArgRole::allows_cuda_restrict`]
//! - Automatic `__launch_bounds__`, `SIPHON_CLUSTER_DIMS`, and `pdl_wait()` / `pdl_trigger()` wrappers
//! - Full `siphon_dsl::` PTX helper prelude (`evict_first_policy`, `e2m1x2_to_f16x2_sm89`,
//!   `dot16_e2m1_bf16`, `mma_mxf4nvf4_m16n8k64`, `cp_async16_cg`, etc.)
//! - Schedule validation (`min_sm`, SMEM budgets, thread-block invariants, `max_spills == 0`)
//! - Optional inline `// @EPILOGUE` expansion hooks
//! - Deterministic `serde_json` serialization for external inspection and mutation.

use std::collections::BTreeMap;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    schedule::TargetArch,
    spec::{ArgRole, KernelArgSpec, QuantEncoding},
};

/// Backend-specific inline kernel implementation / hardware intrinsic payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum InlineTarget {
    /// NVIDIA CUDA C++ with inline PTX / SASS intrinsics (`mma.sync`, `cvt.rn`, `tcgen05`,
    /// `prmt.b32`, `ld.global.L2::cache_hint`, etc.).
    CudaPtx {
        /// Minimum NVIDIA compute capability required (e.g. `89` for Ada, `120` for Blackwell).
        min_sm: u32,
        /// Optional extra `#include` headers (bare names like `"foo.cuh"` or `<cooperative_groups.h>`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        includes: Vec<String>,
        /// Optional device helper functions / auxiliary kernels emitted ahead of the entry kernel.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the auto-generated PDL-safe `__global__` kernel function.
        body_code: String,
        /// Whether this CUDA implementation participates in Programmatic Dependent Launch (PDL).
        #[serde(default)]
        uses_pdl: bool,
    },
    /// Apple Silicon Metal Shading Language (MSL 3.x) inline implementation.
    MetalMsl {
        /// Optional helper functions / auxiliary kernels emitted ahead of the entry kernel.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the auto-generated `kernel void` function.
        body_code: String,
    },
    /// Vulkan 1.3 GLSL 4.60 compute shader inline implementation.
    VulkanGlsl {
        /// Extra GLSL `#extension <name> : require` directives beyond standard subgroup arithmetic.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        extensions: Vec<String>,
        /// Optional helper functions emitted ahead of `void main()`.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside `void main()`.
        body_code: String,
    },
    /// Host C++20 CPU SIMD inline implementation (AVX-512, AVX2+FMA, or ARM NEON).
    CpuSimd {
        /// Optional `__attribute__((target("...")))` override (defaults to target arch SIMD attribute).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_attr: Option<String>,
        /// Optional extra `#include` headers.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        includes: Vec<String>,
        /// Optional helper functions emitted ahead of the entry function.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the `extern "C"` entry function.
        body_code: String,
    },
}

impl InlineTarget {
    /// Canonical backend family key for this inline target (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    #[must_use]
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::CudaPtx { .. } => "cuda",
            Self::MetalMsl { .. } => "metal",
            Self::VulkanGlsl { .. } => "vulkan",
            Self::CpuSimd { .. } => "cpu",
        }
    }

    /// Returns `true` if this inline target is compatible with `arch`'s backend family.
    #[must_use]
    pub const fn matches_arch_family(&self, arch: TargetArch) -> bool {
        matches!(
            (self, arch),
            (
                Self::CudaPtx { .. },
                TargetArch::CudaSm89 | TargetArch::CudaSm120a
            ) | (Self::MetalMsl { .. }, TargetArch::Metal)
                | (Self::VulkanGlsl { .. }, TargetArch::VulkanCoopMat)
                | (
                    Self::CpuSimd { .. },
                    TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon,
                )
        )
    }
}

/// Open extension operator embedding typed per-backend inline intrinsics inside a [`crate::dsl::KernelProgram`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomKernelOp {
    /// Emitted entry-point symbol / operator name (e.g., `"qwen4_experts_down_combine_nvfp4_decode"`).
    pub op_name: String,
    /// Typed pointer arguments with semantic [`ArgRole`] metadata driving PDL `__restrict__` hygiene.
    #[serde(default)]
    pub args: Vec<KernelArgSpec>,
    /// Scalar parameters as `(type_name, param_name)` pairs (e.g., `("int", "hidden")`).
    #[serde(default)]
    pub scalar_params: Vec<(String, String)>,
    /// Suggested launch grid dimensions `[x, y, z]`.
    pub grid_expr: [u32; 3],
    /// Required dynamic shared/threadgroup memory in bytes.
    #[serde(default)]
    pub smem_bytes: usize,
    /// Per-target (`"cuda-sm120a"`, `"cpu-avx512"`, ...) or per-family (`"cuda"`, `"metal"`,
    /// `"vulkan"`, `"cpu"`) inline target implementations.
    pub targets: BTreeMap<String, InlineTarget>,
    /// Human-readable operator documentation and ABI contract notes.
    #[serde(default)]
    pub doc: String,
}

impl CustomKernelOp {
    /// Returns the backend family key (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`) for `arch`.
    #[must_use]
    pub const fn family_key(arch: TargetArch) -> &'static str {
        match arch {
            TargetArch::CudaSm89 | TargetArch::CudaSm120a => "cuda",
            TargetArch::Metal => "metal",
            TargetArch::VulkanCoopMat => "vulkan",
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "cpu",
        }
    }

    /// Resolves the most specific [`InlineTarget`] for `arch`, checking `arch.as_str()` first
    /// and falling back to the backend family key (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    #[must_use]
    pub fn resolve_target(&self, arch: TargetArch) -> Option<&InlineTarget> {
        self.targets
            .get(arch.as_str())
            .or_else(|| self.targets.get(Self::family_key(arch)))
    }

    /// Primary encoding inferred from the first read-only weight argument (or first argument overall).
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        self.args
            .iter()
            .find(|a| a.role == ArgRole::ReadOnlyWeight)
            .or_else(|| self.args.first())
            .map_or(QuantEncoding::F32, |a| a.encoding)
    }

    /// Validates structural invariants independent of target architecture.
    pub fn validate_structural(&self) -> anyhow::Result<()> {
        ensure!(
            !self.op_name.trim().is_empty(),
            "CustomKernelOp op_name must not be empty"
        );
        ensure!(
            self.grid_expr.iter().all(|&g| g > 0),
            "CustomKernelOp {} grid_expr {:?} dimensions must all be > 0",
            self.op_name,
            self.grid_expr
        );
        ensure!(
            !self.targets.is_empty(),
            "CustomKernelOp {} must define at least one InlineTarget",
            self.op_name
        );
        for arg in &self.args {
            ensure!(
                !arg.name.trim().is_empty(),
                "CustomKernelOp {} has an argument with an empty name",
                self.op_name
            );
        }
        for (ty, name) in &self.scalar_params {
            ensure!(
                !ty.trim().is_empty() && !name.trim().is_empty(),
                "CustomKernelOp {} has an empty scalar parameter type or name",
                self.op_name
            );
        }
        Ok(())
    }

    /// Validates that this custom operator has a legal inline implementation for `arch`
    /// (including CUDA `min_sm` checks).
    pub fn validate_for_arch(&self, arch: TargetArch) -> anyhow::Result<()> {
        self.validate_structural()?;
        let Some(target) = self.resolve_target(arch) else {
            let available: Vec<&str> = self.targets.keys().map(String::as_str).collect();
            bail!(
                "CustomKernelOp {} has no InlineTarget for {arch} (available keys: {:?})",
                self.op_name,
                available
            );
        };
        ensure!(
            target.matches_arch_family(arch),
            "CustomKernelOp {} target for {arch} has mismatched InlineTarget backend {:?}",
            self.op_name,
            target.family_name()
        );
        if let InlineTarget::CudaPtx { min_sm, .. } = target {
            let arch_sm = match arch {
                TargetArch::CudaSm89 => 89,
                TargetArch::CudaSm120a => 120,
                _ => unreachable!("matches_arch_family already checked CUDA"),
            };
            ensure!(
                *min_sm <= arch_sm,
                "CustomKernelOp {} requires CUDA SM >= {min_sm}, which exceeds target {arch} (sm_{arch_sm})",
                self.op_name
            );
        }
        Ok(())
    }
}
