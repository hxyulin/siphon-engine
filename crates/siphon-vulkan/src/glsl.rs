//! Vulkan GLSL 4.60 compute kernel generator and SHA-256 content-addressable SPIR-V cache.
//!
//! Emits subgroup-accelerated GLSL 4.60 shaders (`GL_KHR_shader_subgroup_arithmetic`) plus
//! `VK_KHR_cooperative_matrix` FP16/BF16 tiled GEMM targeting Intel Arc/Battlemage XMX,
//! AMD RDNA3/4 WMMA, and NVIDIA Tensor Cores.

use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::probe::VulkanDeviceInfo;

/// SPIR-V binary magic word (`0x0723_0203` in little-endian).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Compute shader template family generated for lowered `siphon-graph` operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ShaderKind {
    /// Standalone RMSNorm (`OpKind::RmsNorm`).
    RmsNorm,
    /// Fused residual add + RMSNorm (`OpKind::FusedAddRmsNorm`).
    FusedAddRmsNorm,
    /// Subgroup-reduced decode GEMV (`OpKind::Linear`, `OpKind::FusedLinearAdd`, `OpKind::LmHead`).
    LinearGemv,
    /// `VK_KHR_cooperative_matrix` FP16/BF16 tiled GEMM for Intel XMX & AMD RDNA3/4 WMMA.
    LinearGemmCoopMat,
    /// Fused dual-projection SwiGLU (`OpKind::FusedGateUpSilu`).
    FusedGateUpSilu,
    /// MoE router projection + softmax + top-k expert selection (`OpKind::MoeRoute`).
    MoeRouteTopK,
}

impl ShaderKind {
    /// Canonical file stem for shader caching and diagnostics.
    #[must_use]
    pub const fn stem(self) -> &'static str {
        match self {
            Self::RmsNorm => "rmsnorm",
            Self::FusedAddRmsNorm => "fused_add_rmsnorm",
            Self::LinearGemv => "linear_gemv",
            Self::LinearGemmCoopMat => "linear_gemm_coopmat",
            Self::FusedGateUpSilu => "fused_gate_up_silu",
            Self::MoeRouteTopK => "moe_route_topk",
        }
    }
}

/// Code generation parameters tuned for a target Vulkan vendor/architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanKernelConfig {
    /// Compute workgroup X dimension (`local_size_x`).
    pub workgroup_size: u32,
    /// Target hardware subgroup width (16 for Intel Xe/Arc, 32 for AMD RDNA/NVIDIA).
    pub subgroup_size: u32,
    /// Output rows computed per subgroup in decode GEMV kernels.
    pub rows_per_subgroup: u32,
    /// Cooperative matrix M tile dimension (e.g. 16 or 8 for Intel XMX).
    pub tile_m: u32,
    /// Cooperative matrix N tile dimension (typically 16).
    pub tile_n: u32,
    /// Cooperative matrix K tile dimension (typically 16).
    pub tile_k: u32,
    /// Whether to emit `VK_KHR_cooperative_matrix` tiled GEMM shaders.
    pub use_coopmat: bool,
    /// Whether cooperative matrix operands use `bfloat16_t` (`GL_EXT_bfloat16`) instead of `float16_t`.
    pub use_bf16: bool,
}

impl Default for VulkanKernelConfig {
    fn default() -> Self {
        Self {
            workgroup_size: 256,
            subgroup_size: 32,
            rows_per_subgroup: 2,
            tile_m: 16,
            tile_n: 16,
            tile_k: 16,
            use_coopmat: false,
            use_bf16: false,
        }
    }
}

impl VulkanKernelConfig {
    /// Derives tuned kernel parameters from a probed [`VulkanDeviceInfo`].
    #[must_use]
    pub const fn for_device(dev: &VulkanDeviceInfo) -> Self {
        Self {
            workgroup_size: 256,
            subgroup_size: dev.recommended_subgroup_size,
            rows_per_subgroup: 2,
            tile_m: if dev.recommended_subgroup_size == 16 {
                8
            } else {
                16
            },
            tile_n: 16,
            tile_k: 16,
            use_coopmat: dev.supports_cooperative_matrix,
            use_bf16: false,
        }
    }
}

/// Generated GLSL 4.60 shader and optional cached SPIR-V binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledShader {
    /// Logical shader name (e.g. `"linear_gemv"`).
    pub name: String,
    /// Operator shader family.
    pub kind: ShaderKind,
    /// Generated GLSL 4.60 compute shader source.
    pub glsl_source: String,
    /// SHA-256 hex digest of `glsl_source`.
    pub sha256: String,
    /// Compiled SPIR-V bytecode if `glslangValidator` or `glslc` was available (or loaded from cache).
    pub spirv_bytes: Option<Vec<u8>>,
    /// Compiler tool used (`"glslangValidator"`, `"glslc"`, `"cache"`, or `None`).
    pub compiler: Option<String>,
    /// On-disk cache file path (`.spv` when compiled, `.comp` otherwise).
    pub cache_path: Option<PathBuf>,
    /// Whether SPIR-V was served from the content-addressable disk cache.
    pub cache_hit: bool,
}

/// Computes lowercase hex SHA-256 of UTF-8 source text.
#[must_use]
pub fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Resolves the default Vulkan shader/SPIR-V cache directory (`SIPHON_VULKAN_JIT_DIR` or
/// `~/.cache/siphon/kernels/vulkan`).
#[must_use]
pub fn default_cache_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("SIPHON_VULKAN_JIT_DIR")
        && !override_dir.trim().is_empty()
    {
        return PathBuf::from(override_dir);
    }
    let home = std::env::var_os("HOME").map_or_else(std::env::temp_dir, PathBuf::from);
    home.join(".cache")
        .join("siphon")
        .join("kernels")
        .join("vulkan")
}

/// Generates a valid GLSL 4.60 compute shader for `kind` under `cfg`.
#[must_use]
pub fn generate_glsl(kind: ShaderKind, cfg: &VulkanKernelConfig) -> String {
    match kind {
        ShaderKind::RmsNorm => generate_rmsnorm_glsl(cfg),
        ShaderKind::FusedAddRmsNorm => generate_fused_add_rmsnorm_glsl(cfg),
        ShaderKind::LinearGemv => generate_linear_gemv_glsl(cfg),
        ShaderKind::LinearGemmCoopMat => generate_linear_gemm_coopmat_glsl(cfg),
        ShaderKind::FusedGateUpSilu => generate_fused_gate_up_silu_glsl(cfg),
        ShaderKind::MoeRouteTopK => generate_moe_route_topk_glsl(cfg),
    }
}

/// Generates GLSL 4.60 subgroup-reduced RMSNorm compute shader.
#[must_use]
pub fn generate_rmsnorm_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    let max_sg = wg.div_ceil(cfg.subgroup_size.max(8)).max(1);
    format!(
        r"#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};
layout(std430, binding = 1) readonly buffer Weight {{ float w[]; }};
layout(std430, binding = 2) writeonly buffer OutY {{ float y[]; }};

layout(push_constant) uniform Params {{
    uint hidden_size;
    float eps;
    uint one_plus_weight;
}} pc;

shared float s_partial[{max_sg}];

void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    uint base = row * pc.hidden_size;

    float sum_sq = 0.0;
    for (uint i = tid; i < pc.hidden_size; i += {wg}u) {{
        float v = x[base + i];
        sum_sq = fma(v, v, sum_sq);
    }}

    float sg_sum = subgroupAdd(sum_sq);
    if (subgroupElect()) {{
        s_partial[gl_SubgroupID] = sg_sum;
    }}
    barrier();

    float total_sq = 0.0;
    if (gl_SubgroupID == 0u) {{
        float lane_v = (gl_SubgroupInvocationID < gl_NumSubgroups)
            ? s_partial[gl_SubgroupInvocationID]
            : 0.0;
        total_sq = subgroupAdd(lane_v);
        if (subgroupElect()) {{
            s_partial[0] = inversesqrt(total_sq / float(pc.hidden_size) + pc.eps);
        }}
    }}
    barrier();

    float inv_rms = s_partial[0];
    for (uint i = tid; i < pc.hidden_size; i += {wg}u) {{
        float scale = (pc.one_plus_weight != 0u) ? (1.0 + w[i]) : w[i];
        y[base + i] = x[base + i] * inv_rms * scale;
    }}
}}
"
    )
}

/// Generates GLSL 4.60 fused residual Add + RMSNorm compute shader.
#[must_use]
pub fn generate_fused_add_rmsnorm_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    let max_sg = wg.div_ceil(cfg.subgroup_size.max(8)).max(1);
    format!(
        r"#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Lhs {{ float lhs[]; }};
layout(std430, binding = 1) readonly buffer Rhs {{ float rhs[]; }};
layout(std430, binding = 2) readonly buffer Weight {{ float w[]; }};
layout(std430, binding = 3) writeonly buffer OutY {{ float y[]; }};

layout(push_constant) uniform Params {{
    uint hidden_size;
    float eps;
    uint one_plus_weight;
}} pc;

shared float s_partial[{max_sg}];

void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    uint base = row * pc.hidden_size;

    float sum_sq = 0.0;
    for (uint i = tid; i < pc.hidden_size; i += {wg}u) {{
        float s = lhs[base + i] + rhs[base + i];
        sum_sq = fma(s, s, sum_sq);
    }}

    float sg_sum = subgroupAdd(sum_sq);
    if (subgroupElect()) {{
        s_partial[gl_SubgroupID] = sg_sum;
    }}
    barrier();

    if (gl_SubgroupID == 0u) {{
        float lane_v = (gl_SubgroupInvocationID < gl_NumSubgroups)
            ? s_partial[gl_SubgroupInvocationID]
            : 0.0;
        float total_sq = subgroupAdd(lane_v);
        if (subgroupElect()) {{
            s_partial[0] = inversesqrt(total_sq / float(pc.hidden_size) + pc.eps);
        }}
    }}
    barrier();

    float inv_rms = s_partial[0];
    for (uint i = tid; i < pc.hidden_size; i += {wg}u) {{
        float s = lhs[base + i] + rhs[base + i];
        float scale = (pc.one_plus_weight != 0u) ? (1.0 + w[i]) : w[i];
        y[base + i] = s * inv_rms * scale;
    }}
}}
"
    )
}

/// Generates GLSL 4.60 subgroup-reduced decode GEMV (`y = x @ W^T (+ residual)`).
#[must_use]
pub fn generate_linear_gemv_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    let rps = cfg.rows_per_subgroup.max(1);
    format!(
        r"#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};
layout(std430, binding = 1) readonly buffer Weight {{ float w[]; }};
layout(std430, binding = 2) readonly buffer Residual {{ float res[]; }};
layout(std430, binding = 3) writeonly buffer OutY {{ float y[]; }};

layout(push_constant) uniform Params {{
    uint M;
    uint K;
    uint has_residual;
}} pc;

void main() {{
    uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint row0 = sg_global * {rps}u;
    uint lane = gl_SubgroupInvocationID;
    uint sg_size = gl_SubgroupSize;

    for (uint r = 0u; r < {rps}u; ++r) {{
        uint row = row0 + r;
        if (row >= pc.M) {{
            continue;
        }}
        float acc = 0.0;
        uint w_base = row * pc.K;
        for (uint k = lane; k < pc.K; k += sg_size) {{
            acc = fma(w[w_base + k], x[k], acc);
        }}
        float reduced = subgroupAdd(acc);
        if (subgroupElect()) {{
            float add_v = (pc.has_residual != 0u) ? res[row] : 0.0;
            y[row] = reduced + add_v;
        }}
    }}
}}
"
    )
}

/// Generates GLSL 4.60 `VK_KHR_cooperative_matrix` FP16/BF16 tiled GEMM targeting
/// Intel Arc/Battlemage XMX and AMD RDNA3/4 WMMA.
#[must_use]
pub fn generate_linear_gemm_coopmat_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    let tm = cfg.tile_m;
    let tn = cfg.tile_n;
    let tk = cfg.tile_k;
    let (elem_ext, elem_ty) = if cfg.use_bf16 {
        ("#extension GL_EXT_bfloat16 : require", "bfloat16_t")
    } else {
        (
            "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require",
            "float16_t",
        )
    };
    format!(
        r"#version 460
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
{elem_ext}

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer MatA {{ {elem_ty} a[]; }};
layout(std430, binding = 1) readonly buffer MatB {{ {elem_ty} b[]; }};
layout(std430, binding = 2) writeonly buffer MatC {{ float c[]; }};

layout(push_constant) uniform Params {{
    uint M;
    uint N;
    uint K;
}} pc;

void main() {{
    uint tile_m = gl_WorkGroupID.y * {tm}u;
    uint tile_n = gl_WorkGroupID.x * {tn}u;
    if (tile_m >= pc.M || tile_n >= pc.N) {{
        return;
    }}

    coopmat<float, gl_ScopeSubgroup, {tm}, {tn}, gl_MatrixUseAccumulator> acc =
        coopmat<float, gl_ScopeSubgroup, {tm}, {tn}, gl_MatrixUseAccumulator>(0.0);

    for (uint k = 0u; k < pc.K; k += {tk}u) {{
        coopmat<{elem_ty}, gl_ScopeSubgroup, {tm}, {tk}, gl_MatrixUseA> matA;
        coopmat<{elem_ty}, gl_ScopeSubgroup, {tk}, {tn}, gl_MatrixUseB> matB;
        coopMatLoad(matA, a, tile_m * pc.K + k, pc.K, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(matB, b, k * pc.N + tile_n, pc.N, gl_CooperativeMatrixLayoutRowMajor);
        acc = coopMatMulAdd(matA, matB, acc);
    }}

    coopMatStore(acc, c, tile_m * pc.N + tile_n, pc.N, gl_CooperativeMatrixLayoutRowMajor);
}}
"
    )
}

/// Generates GLSL 4.60 fused dual-projection SwiGLU (`silu(x @ W_gate^T) * (x @ W_up^T)`).
#[must_use]
pub fn generate_fused_gate_up_silu_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    let rps = cfg.rows_per_subgroup.max(1);
    format!(
        r"#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};
layout(std430, binding = 1) readonly buffer GateW {{ float w_gate[]; }};
layout(std430, binding = 2) readonly buffer UpW {{ float w_up[]; }};
layout(std430, binding = 3) writeonly buffer OutY {{ float y[]; }};

layout(push_constant) uniform Params {{
    uint intermediate_size;
    uint in_features;
}} pc;

void main() {{
    uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint row0 = sg_global * {rps}u;
    uint lane = gl_SubgroupInvocationID;
    uint sg_size = gl_SubgroupSize;

    for (uint r = 0u; r < {rps}u; ++r) {{
        uint row = row0 + r;
        if (row >= pc.intermediate_size) {{
            continue;
        }}
        float acc_g = 0.0;
        float acc_u = 0.0;
        uint w_base = row * pc.in_features;
        for (uint k = lane; k < pc.in_features; k += sg_size) {{
            float xv = x[k];
            acc_g = fma(w_gate[w_base + k], xv, acc_g);
            acc_u = fma(w_up[w_base + k], xv, acc_u);
        }}
        float g = subgroupAdd(acc_g);
        float u = subgroupAdd(acc_u);
        if (subgroupElect()) {{
            float silu_g = g / (1.0 + exp(-g));
            y[row] = silu_g * u;
        }}
    }}
}}
"
    )
}

/// Generates GLSL 4.60 MoE router top-k softmax selection shader (`OpKind::MoeRoute`).
#[must_use]
pub fn generate_moe_route_topk_glsl(cfg: &VulkanKernelConfig) -> String {
    let wg = cfg.workgroup_size;
    format!(
        r"#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Logits {{ float logits[]; }};
layout(std430, binding = 1) writeonly buffer TopKIndices {{ uint out_idx[]; }};
layout(std430, binding = 2) writeonly buffer TopKWeights {{ float out_w[]; }};

layout(push_constant) uniform Params {{
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
}} pc;

void main() {{
    uint tok = gl_GlobalInvocationID.x;
    if (tok >= pc.num_tokens) {{
        return;
    }}
    uint base = tok * pc.num_experts;

    float max_v = -3.402823466e+38;
    for (uint e = 0u; e < pc.num_experts; ++e) {{
        max_v = max(max_v, logits[base + e]);
    }}
    float denom = 0.0;
    for (uint e = 0u; e < pc.num_experts; ++e) {{
        denom += exp(logits[base + e] - max_v);
    }}

    uint out_base = tok * pc.top_k;
    float selected_sum = 0.0;
    for (uint k = 0u; k < pc.top_k; ++k) {{
        uint best_e = 0u;
        float best_p = -1.0;
        for (uint e = 0u; e < pc.num_experts; ++e) {{
            bool used = false;
            for (uint prev = 0u; prev < k; ++prev) {{
                if (out_idx[out_base + prev] == e) {{
                    used = true;
                    break;
                }}
            }}
            if (!used) {{
                float p = exp(logits[base + e] - max_v) / denom;
                if (p > best_p) {{
                    best_p = p;
                    best_e = e;
                }}
            }}
        }}
        out_idx[out_base + k] = best_e;
        out_w[out_base + k] = best_p;
        selected_sum += best_p;
    }}

    if (pc.norm_topk_prob != 0u && selected_sum > 0.0) {{
        float inv = 1.0 / selected_sum;
        for (uint k = 0u; k < pc.top_k; ++k) {{
            out_w[out_base + k] *= inv;
        }}
    }}
}}
"
    )
}

fn is_valid_spirv(bytes: &[u8]) -> bool {
    bytes.len() >= 20
        && bytes.len().is_multiple_of(4)
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
}

fn try_compile_spirv(comp_path: &Path, spv_path: &Path) -> Result<Option<(Vec<u8>, String)>> {
    // 1. Prefer glslangValidator (Khronos reference GLSL->SPIR-V compiler).
    if let Ok(output) = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o"])
        .arg(spv_path)
        .arg(comp_path)
        .output()
    {
        ensure!(
            output.status.success(),
            "glslangValidator failed for {}:\n{}\n{}",
            comp_path.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = fs::read(spv_path)
            .with_context(|| format!("failed to read compiled SPIR-V {}", spv_path.display()))?;
        ensure!(
            is_valid_spirv(&bytes),
            "glslangValidator produced invalid SPIR-V header"
        );
        return Ok(Some((bytes, "glslangValidator".to_owned())));
    }

    // 2. Fall back to Google shaderc `glslc`.
    if let Ok(output) = Command::new("glslc")
        .args([
            "--target-env=vulkan1.3",
            "-fshader-stage=compute",
            "-O",
            "-o",
        ])
        .arg(spv_path)
        .arg(comp_path)
        .output()
    {
        ensure!(
            output.status.success(),
            "glslc failed for {}:\n{}\n{}",
            comp_path.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = fs::read(spv_path)
            .with_context(|| format!("failed to read compiled SPIR-V {}", spv_path.display()))?;
        ensure!(
            is_valid_spirv(&bytes),
            "glslc produced invalid SPIR-V header"
        );
        return Ok(Some((bytes, "glslc".to_owned())));
    }

    Ok(None)
}

/// Content-addressably caches GLSL 4.60 source and (when `glslangValidator` or `glslc` is
/// installed on `PATH`) compiles & caches the resulting SPIR-V binary.
pub fn compile_or_cache_shader(
    kind: ShaderKind,
    cfg: &VulkanKernelConfig,
    cache_dir: Option<&Path>,
) -> Result<CompiledShader> {
    let glsl_source = generate_glsl(kind, cfg);
    let sha256 = sha256_hex(&glsl_source);
    let short = &sha256[..16];
    let name = kind.stem().to_owned();

    let dir = cache_dir.map_or_else(default_cache_dir, Path::to_path_buf);
    fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create Vulkan shader cache dir {}", dir.display()))?;

    let comp_path = dir.join(format!("{name}_{short}.comp"));
    let spv_path = dir.join(format!("{name}_{short}.spv"));

    if spv_path.is_file() {
        let cached = fs::read(&spv_path)
            .with_context(|| format!("failed to read cached SPIR-V {}", spv_path.display()))?;
        if is_valid_spirv(&cached) {
            return Ok(CompiledShader {
                name,
                kind,
                glsl_source,
                sha256,
                spirv_bytes: Some(cached),
                compiler: Some("cache".to_owned()),
                cache_path: Some(spv_path),
                cache_hit: true,
            });
        }
    }

    if !comp_path.is_file() {
        fs::write(&comp_path, &glsl_source)
            .with_context(|| format!("failed to write GLSL source {}", comp_path.display()))?;
    }

    if let Some((spirv_bytes, compiler)) = try_compile_spirv(&comp_path, &spv_path)? {
        Ok(CompiledShader {
            name,
            kind,
            glsl_source,
            sha256,
            spirv_bytes: Some(spirv_bytes),
            compiler: Some(compiler),
            cache_path: Some(spv_path),
            cache_hit: false,
        })
    } else {
        Ok(CompiledShader {
            name,
            kind,
            glsl_source,
            sha256,
            spirv_bytes: None,
            compiler: None,
            cache_path: Some(comp_path),
            cache_hit: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_six_glsl460_shaders_and_caches_by_sha256() {
        let tmp =
            std::env::temp_dir().join(format!("siphon_vulkan_shader_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let cfg = VulkanKernelConfig {
            workgroup_size: 256,
            subgroup_size: 16,
            rows_per_subgroup: 2,
            tile_m: 8,
            tile_n: 16,
            tile_k: 16,
            use_coopmat: true,
            use_bf16: false,
        };

        let all_kinds = [
            ShaderKind::RmsNorm,
            ShaderKind::FusedAddRmsNorm,
            ShaderKind::LinearGemv,
            ShaderKind::LinearGemmCoopMat,
            ShaderKind::FusedGateUpSilu,
            ShaderKind::MoeRouteTopK,
        ];

        for kind in all_kinds {
            let compiled = compile_or_cache_shader(kind, &cfg, Some(&tmp)).unwrap();
            assert!(compiled.glsl_source.contains("#version 460"));
            assert_eq!(compiled.sha256.len(), 64);
            assert!(compiled.cache_path.as_ref().unwrap().is_file());
            if kind == ShaderKind::LinearGemmCoopMat {
                assert!(compiled.glsl_source.contains("GL_KHR_cooperative_matrix"));
                assert!(compiled.glsl_source.contains("coopMatMulAdd"));
            } else {
                assert!(
                    compiled
                        .glsl_source
                        .contains("GL_KHR_shader_subgroup_arithmetic")
                );
            }
        }

        // Verify content-addressable SPIR-V cache hit when a valid SPIR-V binary exists on disk.
        let gemv_src = generate_glsl(ShaderKind::LinearGemv, &cfg);
        let digest = sha256_hex(&gemv_src);
        let fake_spv_path = tmp.join(format!("linear_gemv_{}.spv", &digest[..16]));
        let mut fake_spv = Vec::new();
        fake_spv.extend_from_slice(&SPIRV_MAGIC.to_le_bytes());
        fake_spv.extend_from_slice(&[0u8; 20]);
        fs::write(&fake_spv_path, &fake_spv).unwrap();

        let hit = compile_or_cache_shader(ShaderKind::LinearGemv, &cfg, Some(&tmp)).unwrap();
        assert!(hit.cache_hit);
        assert_eq!(hit.compiler.as_deref(), Some("cache"));
        assert_eq!(hit.spirv_bytes.as_deref(), Some(fake_spv.as_slice()));

        let _ = fs::remove_dir_all(&tmp);
    }
}
