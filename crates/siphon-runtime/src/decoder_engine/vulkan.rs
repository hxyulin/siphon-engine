//! Live cross-platform Vulkan 1.3 [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`, `Gemma 2/3`,
//! `Mistral`, `Muse Glimmer`) in either `W4A16_NVFP4` or `BF16` weights on Vulkan 1.3 compute
//! devices (NVIDIA, AMD RADV, Intel Iris Xe / Arc, and Apple Silicon MoltenVK) via Laminar's
//! canonical GLSL 4.60 shaders and `laminar-runtime::vulkan` (`ash` dynamic loading).

use std::{collections::HashMap, path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::vulkan::{
    VulkanBuffer, VulkanBufferSlice, VulkanGraph, VulkanGraphBuilder, VulkanPipeline, VulkanRuntime,
};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, MoeActivation, PosEncSpec, QkNormSpec,
    RouterKind,
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, CanonicalWeightPrecision,
    canonical_bundle_spec_for_generic_decoder_with_options, emit_canonical_decoder_vulkan_shaders,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS, apply_rope_and_kv_append_host, bf16_logits_to_f32_host,
        cpu::sigmoid_bias_grouped_topk_cpu, detect_loaded_weight_precisions, norm_plus_one_flag,
        run_gqa_attn_host,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        GenericFfnWeights, GenericLayerWeights, GenericMixerWeights, LinearWeight, Nvfp4Linear,
        StackedExpertWeights,
    },
    weight_loader::{HostEmbedTable, load_bf16_vec, load_target_layer_weights, load_weight_matrix},
};

use super::common::{
    DecoderDimSummary, decoder_weight_bytes, load_and_validate_dense_gqa_spec,
    open_decoder_checkpoint, resolve_lm_head_base, resolve_prefill_chunk,
};

/// Maximum concurrent request slots supported by [`VulkanDecoderBackend`].
pub const MAX_GENERIC_VULKAN_BATCH: usize = 8;

/// Maximum `head_dim` supported by canonical Vulkan `laminar_gqa_attn_bf16` (`shared float s_q[256]`).
const MAX_VULKAN_GPU_ATTN_HEAD_DIM: usize = 256;

/// Maximum Split-K partitions for Vulkan `M=1` decode attention.
const MAX_VULKAN_ATTN_SPLITS: u32 = 16;

/// Bucketed Split-K partition count for Vulkan `M=1` decode attention (`1` for `pos0 < 128`,
/// `8` for `128..1024`, `16` for `>= 1024`) so persistent decode graphs rebuild at most twice.
#[inline]
const fn bucketed_vulkan_attn_splits(pos0: usize) -> u32 {
    if pos0 < 128 {
        1
    } else if pos0 < 1024 {
        8
    } else {
        MAX_VULKAN_ATTN_SPLITS
    }
}

const SIPHON_ROUTER_GEMM_BF16_F32_GLSL: &str = r"#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer BufX { uint16_t x[]; };
layout(std430, set = 0, binding = 1) readonly buffer BufW { uint16_t w[]; };
layout(std430, set = 0, binding = 2) writeonly buffer BufY { float y[]; };
layout(push_constant) uniform PC { uint m; uint n; uint k; } pc;
float bf16_to_f32(uint16_t b) { return uintBitsToFloat(uint(b) << 16u); }
void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    if (row >= pc.m || col >= pc.n) return;
    uint xb = row * pc.k;
    uint wb = col * pc.k;
    float acc = 0.0;
    for (uint i = 0u; i < pc.k; ++i) {
        acc = fma(bf16_to_f32(x[xb + i]), bf16_to_f32(w[wb + i]), acc);
    }
    y[row * pc.n + col] = acc;
}
";

/// Returns `true` when `byte_offset` satisfies Vulkan's `minStorageBufferOffsetAlignment` limit.
#[inline]
const fn is_storage_offset_aligned(byte_offset: usize, min_align: u64) -> bool {
    min_align == 0 || (byte_offset as u64).is_multiple_of(min_align)
}

// ============================================================================
// Exact Canonical Vulkan Push-Constant ABI Structs (matches lower_canonical_vulkan.rs)
// ============================================================================

const fn encode_words<const N: usize>(words: &[u32]) -> [u8; N] {
    let mut out = [0u8; N];
    let mut i = 0usize;
    while i < words.len() {
        let b = words[i].to_le_bytes();
        out[i * 4] = b[0];
        out[i * 4 + 1] = b[1];
        out[i * 4 + 2] = b[2];
        out[i * 4 + 3] = b[3];
        i += 1;
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RmsNormPc {
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
}

impl RmsNormPc {
    const fn to_le_bytes(self) -> [u8; 16] {
        encode_words(&[self.eps.to_bits(), self.dim, self.rows, self.plus_one])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ElemPc {
    n_elems: u32,
}

impl ElemPc {
    const fn to_le_bytes(self) -> [u8; 4] {
        self.n_elems.to_le_bytes()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemmBf16Pc {
    m: u32,
    n: u32,
    k: u32,
}

impl GemmBf16Pc {
    const fn to_le_bytes(self) -> [u8; 12] {
        encode_words(&[self.m, self.n, self.k])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemvNvfp4Pc {
    gs2: f32,
    n: u32,
    k: u32,
}

impl GemvNvfp4Pc {
    const fn to_le_bytes(self) -> [u8; 12] {
        encode_words(&[self.gs2.to_bits(), self.n, self.k])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemmNvfp4Pc {
    gs2: f32,
    m: u32,
    n: u32,
    k: u32,
}

impl GemmNvfp4Pc {
    const fn to_le_bytes(self) -> [u8; 16] {
        encode_words(&[self.gs2.to_bits(), self.m, self.n, self.k])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemvGateUpPc {
    gs2_gate: f32,
    gs2_up: f32,
    n: u32,
    k: u32,
}

impl GemvGateUpPc {
    const fn to_le_bytes(self) -> [u8; 16] {
        encode_words(&[
            self.gs2_gate.to_bits(),
            self.gs2_up.to_bits(),
            self.n,
            self.k,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GemmGateUpPc {
    gs2_gate: f32,
    gs2_up: f32,
    m: u32,
    n: u32,
    k: u32,
}

impl GemmGateUpPc {
    const fn to_le_bytes(self) -> [u8; 20] {
        encode_words(&[
            self.gs2_gate.to_bits(),
            self.gs2_up.to_bits(),
            self.m,
            self.n,
            self.k,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LmHeadNvfp4Pc {
    gs2: f32,
    out_mul: f32,
    softcap: f32,
    m: u32,
    vocab: u32,
    k: u32,
}

impl LmHeadNvfp4Pc {
    const fn to_le_bytes(self) -> [u8; 24] {
        encode_words(&[
            self.gs2.to_bits(),
            self.out_mul.to_bits(),
            self.softcap.to_bits(),
            self.m,
            self.vocab,
            self.k,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ArgmaxPc {
    n_rows: u32,
    vocab: u32,
}

impl ArgmaxPc {
    const fn to_le_bytes(self) -> [u8; 8] {
        encode_words(&[self.n_rows, self.vocab])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct QkNormRopeKvBf16Pc {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    use_rope: u32,
    kv_cap: u32,
    is_ring: u32,
}

impl QkNormRopeKvBf16Pc {
    const fn to_le_bytes(self) -> [u8; 40] {
        encode_words(&[
            self.pos0,
            self.n_toks,
            self.n_q,
            self.n_kv,
            self.head_dim,
            self.eps.to_bits(),
            self.rope_theta.to_bits(),
            self.use_rope,
            self.kv_cap,
            self.is_ring,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GqaAttnBf16Pc {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    kv_cap: u32,
    is_ring: u32,
    use_gate: u32,
}

impl GqaAttnBf16Pc {
    const fn to_le_bytes(self) -> [u8; 40] {
        encode_words(&[
            self.pos0,
            self.n_toks,
            self.n_q,
            self.n_kv,
            self.head_dim,
            self.scale.to_bits(),
            self.window,
            self.kv_cap,
            self.is_ring,
            self.use_gate,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GqaAttnBf16SplitkPc {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    kv_cap: u32,
    is_ring: u32,
    n_splits: u32,
}

impl GqaAttnBf16SplitkPc {
    const fn to_le_bytes(self) -> [u8; 40] {
        encode_words(&[
            self.pos0,
            self.n_toks,
            self.n_q,
            self.n_kv,
            self.head_dim,
            self.scale.to_bits(),
            self.window,
            self.kv_cap,
            self.is_ring,
            self.n_splits,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GqaAttnSplitkReducePc {
    n_toks: u32,
    n_q: u32,
    head_dim: u32,
    n_splits: u32,
    use_gate: u32,
}

impl GqaAttnSplitkReducePc {
    const fn to_le_bytes(self) -> [u8; 20] {
        encode_words(&[
            self.n_toks,
            self.n_q,
            self.head_dim,
            self.n_splits,
            self.use_gate,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MoeRouterSigmoidBiasPc {
    num_tokens: u32,
    num_experts: u32,
    topk: u32,
    bias_on_logits: u32,
    routed_scale: f32,
}

impl MoeRouterSigmoidBiasPc {
    const fn to_le_bytes(self) -> [u8; 20] {
        encode_words(&[
            self.num_tokens,
            self.num_experts,
            self.topk,
            self.bias_on_logits,
            self.routed_scale.to_bits(),
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MoeBf16Pc {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
}

impl MoeBf16Pc {
    const fn to_le_bytes(self) -> [u8; 16] {
        encode_words(&[self.num_tokens, self.topk, self.latent_dim, self.hidden_dim])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MoeNvfp4Pc {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    global_scale: f32,
}

impl MoeNvfp4Pc {
    const fn to_le_bytes(self) -> [u8; 20] {
        encode_words(&[
            self.num_tokens,
            self.topk,
            self.latent_dim,
            self.hidden_dim,
            self.global_scale.to_bits(),
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Mamba2Conv1dPc {
    n_toks: u32,
    channels: u32,
    kernel_size: u32,
    in_stride: u32,
    in_offset: u32,
    has_bias: u32,
}

impl Mamba2Conv1dPc {
    const fn to_le_bytes(self) -> [u8; 24] {
        encode_words(&[
            self.n_toks,
            self.channels,
            self.kernel_size,
            self.in_stride,
            self.in_offset,
            self.has_bias,
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Mamba2SsdScanPc {
    n_toks: u32,
    n_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    dt_stride: u32,
    dt_offset: u32,
    dt_min: f32,
    dt_max: f32,
}

impl Mamba2SsdScanPc {
    const fn to_le_bytes(self) -> [u8; 36] {
        encode_words(&[
            self.n_toks,
            self.n_heads,
            self.head_dim,
            self.d_state,
            self.n_groups,
            self.dt_stride,
            self.dt_offset,
            self.dt_min.to_bits(),
            self.dt_max.to_bits(),
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MambaRmsnormGatedPc {
    n_toks: u32,
    n_groups: u32,
    group_size: u32,
    gate_stride: u32,
    gate_offset: u32,
    eps: f32,
}

impl MambaRmsnormGatedPc {
    const fn to_le_bytes(self) -> [u8; 24] {
        encode_words(&[
            self.n_toks,
            self.n_groups,
            self.group_size,
            self.gate_stride,
            self.gate_offset,
            self.eps.to_bits(),
        ])
    }
}

// ============================================================================
// Workgroup Grid Helpers
// ============================================================================

#[inline]
const fn grid_rmsnorm(rows: usize) -> [u32; 3] {
    [rows as u32, 1, 1]
}

#[inline]
const fn grid_elemwise_256(n_elems: usize) -> [u32; 3] {
    [(n_elems as u32).div_ceil(256), 1, 1]
}

#[inline]
const fn grid_gemm_16x16(m: usize, n: usize) -> [u32; 3] {
    [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
}

#[inline]
const fn grid_gemv_8(n: usize) -> [u32; 3] {
    [(n as u32).div_ceil(8), 1, 1]
}

#[inline]
const fn grid_gemm_64x64(m: usize, n: usize) -> [u32; 3] {
    [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1]
}

#[inline]
const fn grid_qk_norm_rope_kv(n_q: usize, n_kv: usize, n_toks: usize) -> [u32; 3] {
    [(n_q + n_kv) as u32, n_toks as u32, 1]
}

#[inline]
const fn grid_gqa_attn(n_q: usize, n_toks: usize) -> [u32; 3] {
    [n_q as u32, n_toks as u32, 1]
}

#[inline]
const fn grid_gqa_attn_splitk(n_q: usize, n_toks: usize, n_splits: u32) -> [u32; 3] {
    [n_q as u32, n_toks as u32, n_splits]
}

#[inline]
const fn grid_argmax(rows: usize) -> [u32; 3] {
    [rows as u32, 1, 1]
}

// ============================================================================
// Compiled Canonical Vulkan Pipelines & KV Cache Layout
// ============================================================================

struct VulkanNvfp4Pipelines {
    gemv_nvfp4: VulkanPipeline,
    gemm_nvfp4: VulkanPipeline,
    gemm_nvfp4_prefill: VulkanPipeline,
    gemv_nvfp4_gate_up_swiglu: VulkanPipeline,
    gemm_nvfp4_gate_up_swiglu: VulkanPipeline,
    gemm_nvfp4_prefill_gate_up_swiglu: VulkanPipeline,
    lm_head_nvfp4: VulkanPipeline,
}

impl VulkanNvfp4Pipelines {
    fn compile(rt: &VulkanRuntime, shaders: &HashMap<String, String>) -> Result<Self> {
        Ok(Self {
            gemv_nvfp4: compile_named(rt, shaders, "laminar_gemv_nvfp4_bf16", 4, 12)?,
            gemm_nvfp4: compile_named(rt, shaders, "laminar_gemm_nvfp4_bf16", 4, 16)?,
            gemm_nvfp4_prefill: compile_named(
                rt,
                shaders,
                "laminar_gemm_nvfp4_prefill_bf16",
                4,
                16,
            )?,
            gemv_nvfp4_gate_up_swiglu: compile_named(
                rt,
                shaders,
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                6,
                16,
            )?,
            gemm_nvfp4_gate_up_swiglu: compile_named(
                rt,
                shaders,
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                6,
                20,
            )?,
            gemm_nvfp4_prefill_gate_up_swiglu: compile_named(
                rt,
                shaders,
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                6,
                20,
            )?,
            lm_head_nvfp4: compile_named(rt, shaders, "laminar_lm_head_nvfp4_f32", 4, 24)?,
        })
    }
}

struct GenericVulkanPipelines {
    rmsnorm_bf16: VulkanPipeline,
    nvfp4: Option<VulkanNvfp4Pipelines>,
    gemm_bf16: Option<VulkanPipeline>,
    qk_norm_rope_kv_bf16: VulkanPipeline,
    gqa_attn_bf16: VulkanPipeline,
    gqa_attn_bf16_splitk: VulkanPipeline,
    gqa_attn_splitk_reduce: VulkanPipeline,
    swiglu_bf16: VulkanPipeline,
    relu2_bf16: VulkanPipeline,
    add_inplace_bf16: VulkanPipeline,
    argmax_f32: VulkanPipeline,
    router_gemm_bf16_f32: Option<VulkanPipeline>,
    moe_router_sigmoid_bias: Option<VulkanPipeline>,
    moe_bf16_w1_relu2: Option<VulkanPipeline>,
    moe_nvfp4_w1_relu2: Option<VulkanPipeline>,
    moe_bf16_down_combine: Option<VulkanPipeline>,
    moe_nvfp4_w2_combine: Option<VulkanPipeline>,
    mamba2_conv1d_silu: Option<VulkanPipeline>,
    mamba2_ssd_scan: Option<VulkanPipeline>,
    mamba_rmsnorm_gated: Option<VulkanPipeline>,
}

fn compile_named(
    rt: &VulkanRuntime,
    shaders: &HashMap<String, String>,
    name: &str,
    num_bindings: u32,
    push_constant_bytes: u32,
) -> Result<VulkanPipeline> {
    let src = shaders
        .get(name)
        .with_context(|| format!("missing canonical Vulkan shader `{name}` in emitted bundle"))?;
    rt.compile_glsl_pipeline(src, num_bindings, push_constant_bytes)
        .with_context(|| format!("compiling canonical Vulkan pipeline `{name}`"))
}

fn compile_opt(
    rt: &VulkanRuntime,
    shaders: &HashMap<String, String>,
    name: &str,
    num_bindings: u32,
    push_constant_bytes: u32,
) -> Result<Option<VulkanPipeline>> {
    if shaders.contains_key(name) {
        Ok(Some(compile_named(
            rt,
            shaders,
            name,
            num_bindings,
            push_constant_bytes,
        )?))
    } else {
        Ok(None)
    }
}

impl GenericVulkanPipelines {
    fn compile(rt: &VulkanRuntime, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let emitted = emit_canonical_decoder_vulkan_shaders(bundle_spec)
            .context("emitting canonical decoder Vulkan GLSL shaders from laminar-core")?;
        let shaders: HashMap<String, String> = emitted.into_iter().collect();

        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_bf16 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16);
        let has_moe = bundle_spec.moe != CanonicalMoeKind::None;

        let nvfp4 = if has_nvfp4 {
            Some(VulkanNvfp4Pipelines::compile(rt, &shaders)?)
        } else {
            None
        };
        let gemm_bf16 = if has_bf16 {
            Some(compile_named(rt, &shaders, "laminar_gemm_bf16", 3, 12)?)
        } else {
            None
        };
        let router_gemm_bf16_f32 = if has_moe {
            Some(
                rt.compile_glsl_pipeline(SIPHON_ROUTER_GEMM_BF16_F32_GLSL, 3, 12)
                    .context("compiling siphon_router_gemm_bf16_f32 Vulkan pipeline")?,
            )
        } else {
            None
        };

        Ok(Self {
            rmsnorm_bf16: compile_named(rt, &shaders, "laminar_rmsnorm_bf16", 3, 16)?,
            nvfp4,
            gemm_bf16,
            qk_norm_rope_kv_bf16: compile_named(
                rt,
                &shaders,
                "laminar_qk_norm_rope_kv_append_bf16",
                5,
                40,
            )?,
            gqa_attn_bf16: compile_named(rt, &shaders, "laminar_gqa_attn_bf16", 5, 40)?,
            gqa_attn_bf16_splitk: compile_named(
                rt,
                &shaders,
                "laminar_gqa_attn_bf16_splitk",
                5,
                40,
            )?,
            gqa_attn_splitk_reduce: compile_named(
                rt,
                &shaders,
                "laminar_gqa_attn_splitk_reduce",
                4,
                20,
            )?,
            swiglu_bf16: compile_named(rt, &shaders, "laminar_swiglu_bf16", 3, 4)?,
            relu2_bf16: compile_named(rt, &shaders, "laminar_relu2_bf16", 2, 4)?,
            add_inplace_bf16: compile_named(rt, &shaders, "laminar_add_inplace_bf16", 2, 4)?,
            argmax_f32: compile_named(rt, &shaders, "laminar_argmax_f32", 2, 8)?,
            router_gemm_bf16_f32,
            moe_router_sigmoid_bias: compile_opt(
                rt,
                &shaders,
                "laminar_moe_router_sigmoid_bias_topk",
                4,
                20,
            )?,
            moe_bf16_w1_relu2: compile_opt(rt, &shaders, "laminar_moe_bf16_w1_relu2", 4, 16)?,
            moe_nvfp4_w1_relu2: compile_opt(rt, &shaders, "laminar_moe_nvfp4_w1_relu2", 5, 20)?,
            moe_bf16_down_combine: compile_opt(
                rt,
                &shaders,
                "laminar_moe_bf16_down_combine",
                5,
                16,
            )?,
            moe_nvfp4_w2_combine: compile_opt(rt, &shaders, "laminar_moe_nvfp4_w2_combine", 6, 20)?,
            mamba2_conv1d_silu: compile_opt(rt, &shaders, "laminar_mamba2_conv1d_silu", 5, 24)?,
            mamba2_ssd_scan: compile_opt(rt, &shaders, "laminar_mamba2_ssd_scan", 7, 36)?,
            mamba_rmsnorm_gated: compile_opt(
                rt,
                &shaders,
                "laminar_mamba_rmsnorm_gated_bf16",
                4,
                24,
            )?,
        })
    }
}

/// Per-layer Vulkan KV / recurrent state storage.
///
/// SWA and Mamba-2 layers store dedicated per-slot buffers (offset 0), while global attention
/// layers share a single `(k, v)` arena whose per-slot slice (`global_base * kv_w * 2`) is bound
/// directly on GPU via [`VulkanBufferSlice`] whenever aligned to `minStorageBufferOffsetAlignment`.
enum VulkanLayerKv {
    None,
    SwaBf16(Vec<(VulkanBuffer, VulkanBuffer)>),
    GlobalBf16 {
        k: VulkanBuffer,
        v: VulkanBuffer,
    },
    Mamba2State {
        slots: Vec<(VulkanBuffer, VulkanBuffer)>,
        conv_slot_bytes: usize,
        ssm_slot_bytes: usize,
    },
}

/// Cache key determining when a persistent single-slot `M=1` decode [`VulkanGraph`] can be reused
/// via in-place push-constant updates (`update_push_constants` + `replay_mut`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodeGraphKey {
    slot: usize,
    global_base: usize,
    global_kv_cap: usize,
    n_splits: u32,
    compute_logits: bool,
    all_rows_logits: bool,
    run_argmax: bool,
}

/// Attention push-constant variant patched in place on every decode token inside a persistent
/// `VulkanGraph`.
#[derive(Clone, Copy, Debug)]
enum DecodeAttnPc {
    Single(GqaAttnBf16Pc),
    SplitK(GqaAttnBf16SplitkPc),
}

/// Step indices and template push-constants for the per-layer GPU QK+RoPE+KV append and GQA
/// attention dispatches whose `pos0` field advances on every decode token.
#[derive(Clone, Copy, Debug)]
struct DecodePosStep {
    qk_step_idx: usize,
    qk_pc: QkNormRopeKvBf16Pc,
    attn_step_idx: usize,
    attn_pc: DecodeAttnPc,
}

/// Persistent single-slot `M=1` decode graph replayed across tokens with zero per-token
/// descriptor-pool, descriptor-set, command-buffer, or fence allocations.
struct CachedDecodeGraph {
    key: DecodeGraphKey,
    graph: VulkanGraph,
    pos_steps: Vec<DecodePosStep>,
    last_pos0: usize,
}

/// Thin wrapper around [`VulkanGraphBuilder`] tracking exact step indices for persistent graph
/// push-constant patching.
struct GraphRecorder {
    gb: VulkanGraphBuilder,
    steps: usize,
}

impl GraphRecorder {
    const fn new(gb: VulkanGraphBuilder) -> Self {
        Self { gb, steps: 0 }
    }

    fn add_dispatch(
        &mut self,
        pipeline: &VulkanPipeline,
        buffers: &[&VulkanBuffer],
        push_constants: &[u8],
        workgroups: [u32; 3],
        barrier_after: bool,
    ) -> Result<usize> {
        let idx = self.steps;
        self.gb
            .add_dispatch(pipeline, buffers, push_constants, workgroups, barrier_after)?;
        self.steps += 1;
        Ok(idx)
    }

    fn add_dispatch_slices(
        &mut self,
        pipeline: &VulkanPipeline,
        slices: &[VulkanBufferSlice<'_>],
        push_constants: &[u8],
        workgroups: [u32; 3],
        barrier_after: bool,
    ) -> Result<usize> {
        let idx = self.steps;
        self.gb
            .add_dispatch_slices(pipeline, slices, push_constants, workgroups, barrier_after)?;
        self.steps += 1;
        Ok(idx)
    }

    fn build(self) -> Result<VulkanGraph> {
        let expected = self.steps;
        let graph = self.gb.build()?;
        ensure!(
            graph.dispatch_count() == expected,
            "VulkanGraph dispatch count ({}) != recorded step count ({expected})",
            graph.dispatch_count()
        );
        Ok(graph)
    }
}

// ============================================================================
// VulkanDecoderBackend
// ============================================================================

/// Small host-side copy of per-layer `q_norm`/`k_norm` BF16 weights (`head_dim * 2` bytes
/// each) for models using host `apply_rope_and_kv_append_host` while all GPU weights live in
/// dedicated `DEVICE_LOCAL` VRAM.
struct HostQkNorms {
    q: Option<Vec<u8>>,
    k: Option<Vec<u8>>,
}

/// Live cross-platform Vulkan 1.3 compute backend for [`GenericDecoderEngine`].
pub struct VulkanDecoderBackend {
    // Declared FIRST so the persistent graph (descriptor pool, command buffer, fence) drops
    // before any `VulkanPipeline` or `VulkanBuffer` it references.
    cached_decode_graph: Option<CachedDecodeGraph>,
    rt: VulkanRuntime,
    spec: DecoderArchSpec,
    pipes: GenericVulkanPipelines,
    embed_tokens: HostEmbedTable,
    layers: Vec<GenericLayerWeights<VulkanBuffer>>,
    host_qk_norms: Vec<HostQkNorms>,
    final_norm: VulkanBuffer,
    lm_head: LinearWeight<VulkanBuffer>,
    total_weight_bytes: usize,
    capacity: usize,
    max_chunk: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<VulkanLayerKv>,
    /// Persistent `HOST_VISIBLE | HOST_COHERENT` staging buffer used to DMA-upload gathered
    /// embeddings into `DEVICE_LOCAL` `residual` without per-token buffer allocations.
    embed_staging: Option<VulkanBuffer>,
    residual: VulkanBuffer,
    normed: VulkanBuffer,
    q_buf: VulkanBuffer,
    k_buf: VulkanBuffer,
    v_buf: VulkanBuffer,
    gate_buf: VulkanBuffer,
    attn_out: VulkanBuffer,
    attn_part_o: VulkanBuffer,
    attn_part_ml: VulkanBuffer,
    sub_out: VulkanBuffer,
    mlp_gate_buf: VulkanBuffer,
    mlp_up_buf: VulkanBuffer,
    mlp_act: VulkanBuffer,
    mamba_proj_buf: VulkanBuffer,
    mamba_conv_out: VulkanBuffer,
    mamba_ssm_out: VulkanBuffer,
    mamba_norm_out: VulkanBuffer,
    moe_router_logits: VulkanBuffer,
    moe_topk_ids: VulkanBuffer,
    moe_topk_weights: VulkanBuffer,
    moe_expert_hidden: VulkanBuffer,
    moe_shared_out: VulkanBuffer,
    logits_bf16: VulkanBuffer,
    logits_f32: VulkanBuffer,
    host_logits_f32: Vec<f32>,
    /// Kept `HOST_VISIBLE | HOST_COHERENT` (only `logit_rows * 4` bytes) so greedy decode reads
    /// the 4-byte argmax token immediately after the graph fence without an extra transfer submit.
    argmax_ids: VulkanBuffer,
}

/// Complete cross-platform Vulkan 1.3 runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericVulkanDecoderModel = GenericDecoderEngine<VulkanDecoderBackend>;

impl GenericVulkanDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`), allocates KV caches, and
    /// constructs a ready-to-run [`GenericVulkanDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_VULKAN_BATCH);
        let backend = VulkanDecoderBackend::load(model_dir.as_ref(), capacity, max_batch)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl VulkanDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto a Vulkan 1.3 compute device driven by `config.json`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, Vulkan pipelines, DEVICE_LOCAL weights, KV caches, and scratch buffers"
    )]
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let spec = load_and_validate_dense_gqa_spec(model_dir)?;

        let rt = VulkanRuntime::new().context("initializing Vulkan 1.3 compute runtime")?;
        ensure!(
            rt.device_info().supports_16bit_storage,
            "Vulkan device lacks required 16-bit storage extension (GL_EXT_shader_16bit_storage)"
        );

        let (index, scheme) = open_decoder_checkpoint(model_dir, &spec)?;

        let h = spec.hidden;
        let embed_tokens = HostEmbedTable::load(&index, &scheme.embed_name(), spec.vocab, h)?;

        let dims = DecoderDimSummary::from_spec(&spec, DecoderKvMode::Bf16);
        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut host_qk_norms = Vec::with_capacity(spec.layers.len());
        for (l, lspec) in spec.layers.iter().enumerate() {
            let lw = load_target_layer_weights(&index, &rt, &spec, &scheme, l)?;
            if let (MixerSpec::GqaAttn { head_dim, .. }, GenericMixerWeights::GqaAttn(aw)) =
                (&lspec.mixer, &lw.mixer)
            {
                let head_bytes = head_dim * 2;
                let q_norm_host = aw
                    .q_norm
                    .as_ref()
                    .map(|b| rt.download_bytes(b, head_bytes))
                    .transpose()?;
                let k_norm_host = aw
                    .k_norm
                    .as_ref()
                    .map(|b| rt.download_bytes(b, head_bytes))
                    .transpose()?;
                host_qk_norms.push(HostQkNorms {
                    q: q_norm_host,
                    k: k_norm_host,
                });
            } else {
                host_qk_norms.push(HostQkNorms { q: None, k: None });
            }
            layers.push(lw);
        }

        let final_norm = load_bf16_vec(&index, &rt, &scheme.final_norm_name(), h)?;
        let lm_head_base = resolve_lm_head_base(&index, &spec, &scheme)?;
        let lm_head = load_weight_matrix(&index, &rt, &lm_head_base, spec.vocab, h)?;

        let (has_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, &lm_head);
        let bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            has_nvfp4,
            has_bf16,
            CanonicalKvPrecision::Bf16,
            true,
            false,
            false,
            false,
        );
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let pipes = GenericVulkanPipelines::compile(&rt, &bundle_spec)?;

        let total_weight_bytes = decoder_weight_bytes(0, &layers, &final_norm, &lm_head);
        let sizing = dims.kv_sizing(capacity);
        let max_batch = max_batch.clamp(1, MAX_GENERIC_VULKAN_BATCH);

        let mut kv_caches = Vec::with_capacity(spec.layers.len());
        for lspec in &spec.layers {
            match lspec.mixer {
                MixerSpec::None => {
                    kv_caches.push(VulkanLayerKv::None);
                }
                MixerSpec::GqaAttn {
                    n_kv,
                    head_dim,
                    window,
                    ..
                } => {
                    let kv_w = n_kv * head_dim;
                    if window.is_some() {
                        let bytes = sizing.swa_ring_cap * kv_w * 2;
                        let mut slots = Vec::with_capacity(max_batch);
                        for _ in 0..max_batch {
                            slots.push((
                                rt.alloc_device_local_buffer(bytes)?,
                                rt.alloc_device_local_buffer(bytes)?,
                            ));
                        }
                        kv_caches.push(VulkanLayerKv::SwaBf16(slots));
                    } else {
                        let bytes = sizing.capacity * kv_w * 2;
                        kv_caches.push(VulkanLayerKv::GlobalBf16 {
                            k: rt.alloc_device_local_buffer(bytes)?,
                            v: rt.alloc_device_local_buffer(bytes)?,
                        });
                    }
                }
                MixerSpec::Mamba2 {
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    n_groups,
                    conv_kernel,
                    ..
                } => {
                    let d_inner = num_heads * head_dim;
                    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
                    let conv_slot_bytes = (conv_dim * conv_kernel.saturating_sub(1) * 4).max(4);
                    let ssm_slot_bytes = (num_heads * head_dim * ssm_state_size * 4).max(4);
                    let mut slots = Vec::with_capacity(max_batch);
                    for _ in 0..max_batch {
                        slots.push((
                            rt.alloc_device_local_buffer(conv_slot_bytes)?,
                            rt.alloc_device_local_buffer(ssm_slot_bytes)?,
                        ));
                    }
                    kv_caches.push(VulkanLayerKv::Mamba2State {
                        slots,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    });
                }
                ref other => bail!("VulkanDecoderBackend does not support mixer {other:?}"),
            }
        }

        let max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, 64, false);
        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let need_bf16_logits = matches!(lm_head, LinearWeight::Bf16 { .. });
        let logits_bf16_bytes = if need_bf16_logits {
            logit_rows * spec.vocab * 2
        } else {
            16
        };

        let residual_bytes = max_chunk * h * 2;
        let residual = rt.alloc_device_local_buffer(residual_bytes)?;
        let embed_staging = if residual.is_host_visible() {
            None
        } else {
            Some(rt.alloc_buffer(residual_bytes)?)
        };

        let mem_mode = if final_norm.is_device_local() && !final_norm.is_host_visible() {
            "dedicated DEVICE_LOCAL VRAM"
        } else if final_norm.is_device_local() {
            "unified DEVICE_LOCAL"
        } else {
            "host-visible"
        };

        eprintln!(
            "[generic-vulkan] loaded {} on {} ({} layers, {} canonical laminar_* shaders, {:.2} GiB weights in {}, {:.1} MiB host embed) in {:.2}s",
            spec.arch_name,
            rt.device_info().device_name,
            spec.layers.len(),
            kernel_count,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem_mode,
            embed_tokens.host_byte_len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        let q_buf_bytes = (max_chunk * dims.max_q_w * 2).max(16);
        let kv_buf_bytes = (max_chunk * dims.max_kv_w * 2).max(16);
        let inter_buf_bytes = (max_chunk * dims.max_inter * 2).max(16);
        let part_o_bytes =
            ((MAX_VULKAN_ATTN_SPLITS as usize) * dims.max_n_q * dims.max_hd * 4).max(16);
        let part_ml_bytes = ((MAX_VULKAN_ATTN_SPLITS as usize) * dims.max_n_q * 8).max(16);
        let mamba_proj_bytes = (max_chunk * dims.max_mamba_in_proj * 2).max(16);
        let mamba_conv_bytes = (max_chunk * dims.max_mamba_conv_dim * 2).max(16);
        let mamba_din_bytes = (max_chunk * dims.max_mamba_d_inner * 2).max(16);
        let moe_rl_bytes = (max_chunk * dims.max_moe_experts * 4).max(16);
        let moe_tk_bytes = (max_chunk * dims.max_moe_topk * 4).max(16);
        let moe_eh_bytes = (max_chunk * dims.max_moe_topk * dims.max_moe_inter * 2).max(16);
        let moe_shared_bytes = if dims.max_shared_inter > 0 {
            max_chunk * h * 2
        } else {
            16
        };

        Ok(Self {
            cached_decode_graph: None,
            embed_staging,
            residual,
            normed: rt.alloc_device_local_buffer(max_chunk * h * 2)?,
            q_buf: rt.alloc_device_local_buffer(q_buf_bytes)?,
            k_buf: rt.alloc_device_local_buffer(kv_buf_bytes)?,
            v_buf: rt.alloc_device_local_buffer(kv_buf_bytes)?,
            gate_buf: rt.alloc_device_local_buffer(q_buf_bytes)?,
            attn_out: rt.alloc_device_local_buffer(q_buf_bytes)?,
            attn_part_o: rt.alloc_device_local_buffer(part_o_bytes)?,
            attn_part_ml: rt.alloc_device_local_buffer(part_ml_bytes)?,
            sub_out: rt.alloc_device_local_buffer(max_chunk * h * 2)?,
            mlp_gate_buf: rt.alloc_device_local_buffer(inter_buf_bytes)?,
            mlp_up_buf: rt.alloc_device_local_buffer(inter_buf_bytes)?,
            mlp_act: rt.alloc_device_local_buffer(inter_buf_bytes)?,
            mamba_proj_buf: rt.alloc_device_local_buffer(mamba_proj_bytes)?,
            mamba_conv_out: rt.alloc_device_local_buffer(mamba_conv_bytes)?,
            mamba_ssm_out: rt.alloc_device_local_buffer(mamba_din_bytes)?,
            mamba_norm_out: rt.alloc_device_local_buffer(mamba_din_bytes)?,
            moe_router_logits: rt.alloc_device_local_buffer(moe_rl_bytes)?,
            moe_topk_ids: rt.alloc_device_local_buffer(moe_tk_bytes)?,
            moe_topk_weights: rt.alloc_device_local_buffer(moe_tk_bytes)?,
            moe_expert_hidden: rt.alloc_device_local_buffer(moe_eh_bytes)?,
            moe_shared_out: rt.alloc_device_local_buffer(moe_shared_bytes)?,
            logits_bf16: rt.alloc_device_local_buffer(logits_bf16_bytes)?,
            logits_f32: rt.alloc_device_local_buffer(logit_rows * spec.vocab * 4)?,
            host_logits_f32: if need_bf16_logits {
                vec![0.0_f32; logit_rows * spec.vocab]
            } else {
                Vec::new()
            },
            argmax_ids: rt.alloc_buffer(logit_rows * 4)?,
            rt,
            spec,
            pipes,
            embed_tokens,
            layers,
            host_qk_norms,
            final_norm,
            lm_head,
            total_weight_bytes,
            capacity: sizing.capacity,
            max_chunk,
            swa_ring_cap: sizing.swa_ring_cap,
            swa_slot_bytes: sizing.swa_slot_bytes,
            kv_caches,
        })
    }

    fn flush_graph(active_graph: &mut Option<GraphRecorder>) -> Result<()> {
        if let Some(rec) = active_graph.take() {
            let graph = rec.build()?;
            graph.replay()?;
        }
        Ok(())
    }

    fn dispatch_linear(
        rec: &mut GraphRecorder,
        pipes: &GenericVulkanPipelines,
        input: &VulkanBuffer,
        weight: &LinearWeight<VulkanBuffer>,
        output: &VulkanBuffer,
        rows: usize,
        barrier_after: bool,
    ) -> Result<()> {
        match weight {
            LinearWeight::Nvfp4(linear) => {
                let nvfp4 = pipes
                    .nvfp4
                    .as_ref()
                    .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
                Self::dispatch_nvfp4_linear(rec, nvfp4, input, linear, output, rows, barrier_after)
            }
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                let gemm_bf16 = pipes
                    .gemm_bf16
                    .as_ref()
                    .context("BF16 canonical GEMM pipeline compiled for BF16 weights")?;
                let pc = GemmBf16Pc {
                    m: rows as u32,
                    n: *out_dim as u32,
                    k: *in_dim as u32,
                }
                .to_le_bytes();
                rec.add_dispatch(
                    gemm_bf16,
                    &[input, buf, output],
                    &pc,
                    grid_gemm_16x16(rows, *out_dim),
                    barrier_after,
                )?;
                Ok(())
            }
            other => bail!(
                "VulkanDecoderBackend currently executes NVFP4 and BF16 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn dispatch_nvfp4_linear(
        rec: &mut GraphRecorder,
        nvfp4: &VulkanNvfp4Pipelines,
        x: &VulkanBuffer,
        w: &Nvfp4Linear<VulkanBuffer>,
        y: &VulkanBuffer,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        if m == 1 {
            let pc = GemvNvfp4Pc {
                gs2: w.gs2,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemv_nvfp4,
                &[x, &w.w_u8, &w.sc_u8, y],
                &pc,
                grid_gemv_8(w.out_dim),
                barrier_after,
            )?;
        } else if m >= 64 {
            let pc = GemmNvfp4Pc {
                gs2: w.gs2,
                m: m as u32,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemm_nvfp4_prefill,
                &[x, &w.w_u8, &w.sc_u8, y],
                &pc,
                grid_gemm_64x64(m, w.out_dim),
                barrier_after,
            )?;
        } else {
            let pc = GemmNvfp4Pc {
                gs2: w.gs2,
                m: m as u32,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemm_nvfp4,
                &[x, &w.w_u8, &w.sc_u8, y],
                &pc,
                grid_gemm_16x16(m, w.out_dim),
                barrier_after,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "standard fused gate+up+SwiGLU dispatch parameters (rec, nvfp4, x, w_gate, w_up, y, m, barrier)"
    )]
    fn dispatch_nvfp4_gate_up_swiglu(
        rec: &mut GraphRecorder,
        nvfp4: &VulkanNvfp4Pipelines,
        x: &VulkanBuffer,
        w_gate: &Nvfp4Linear<VulkanBuffer>,
        w_up: &Nvfp4Linear<VulkanBuffer>,
        y: &VulkanBuffer,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        let bufs = [x, &w_gate.w_u8, &w_gate.sc_u8, &w_up.w_u8, &w_up.sc_u8, y];
        if m == 1 {
            let pc = GemvGateUpPc {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemv_nvfp4_gate_up_swiglu,
                &bufs,
                &pc,
                grid_gemv_8(w_gate.out_dim),
                barrier_after,
            )?;
        } else if m >= 64 {
            let pc = GemmGateUpPc {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemm_nvfp4_prefill_gate_up_swiglu,
                &bufs,
                &pc,
                grid_gemm_64x64(m, w_gate.out_dim),
                barrier_after,
            )?;
        } else {
            let pc = GemmGateUpPc {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &nvfp4.gemm_nvfp4_gate_up_swiglu,
                &bufs,
                &pc,
                grid_gemm_16x16(m, w_gate.out_dim),
                barrier_after,
            )?;
        }
        Ok(())
    }

    fn can_use_gpu_single_slot_layer(&self, layer_idx: usize, global_base: usize) -> bool {
        let min_align = self.rt.device_info().min_storage_buffer_offset_alignment;
        let MixerSpec::GqaAttn {
            n_kv,
            head_dim,
            window,
            ref pos_enc,
            qk_norm,
            ..
        } = self.spec.layers[layer_idx].mixer
        else {
            return false;
        };
        let can_gpu_kv_bind = if window.is_some() {
            true
        } else {
            is_storage_offset_aligned(global_base * n_kv * head_dim * 2, min_align)
        };
        let full_rope = matches!(
            *pos_enc,
            PosEncSpec::Rope {
                partial_rotary_factor,
                ..
            } if (partial_rotary_factor - 1.0).abs() < 1e-6
        );
        let use_gpu_qk = can_gpu_kv_bind
            && matches!(qk_norm, QkNormSpec::Weightless { .. })
            && (matches!(pos_enc, PosEncSpec::None) || full_rope);
        let use_gpu_attn = can_gpu_kv_bind && head_dim <= MAX_VULKAN_GPU_ATTN_HEAD_DIM;
        use_gpu_qk && use_gpu_attn
    }

    fn can_use_persistent_decode_graph(&self, global_base: usize, compute_logits: bool) -> bool {
        (!compute_logits
            || matches!(
                self.lm_head,
                LinearWeight::Nvfp4(_) | LinearWeight::Bf16 { .. }
            ))
            && self.spec.is_dense_gqa()
            && (0..self.spec.layers.len())
                .all(|l| self.can_use_gpu_single_slot_layer(l, global_base))
    }

    fn record_layer_pre_attn(
        &self,
        rec: &mut GraphRecorder,
        layer_idx: usize,
        n_toks: usize,
    ) -> Result<()> {
        let lspec = &self.spec.layers[layer_idx];
        let lw = &self.layers[layer_idx];
        let GenericMixerWeights::GqaAttn(ref aw) = lw.mixer else {
            unreachable!("record_layer_pre_attn called on non-GqaAttn layer");
        };
        let input_norm = lw
            .input_norm
            .as_ref()
            .context("GqaAttn layer missing input_norm")?;
        let h = self.spec.hidden;
        let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
        let norm_pc = RmsNormPc {
            eps: pre_mixer.eps,
            dim: h as u32,
            rows: n_toks as u32,
            plus_one: norm_plus_one_flag(pre_mixer.kind),
        }
        .to_le_bytes();
        rec.add_dispatch(
            &self.pipes.rmsnorm_bf16,
            &[&self.residual, input_norm, &self.normed],
            &norm_pc,
            grid_rmsnorm(n_toks),
            true,
        )?;
        let has_gate = aw.attn_gate_proj.is_some();
        Self::dispatch_linear(
            rec,
            &self.pipes,
            &self.normed,
            &aw.q_proj,
            &self.q_buf,
            n_toks,
            false,
        )?;
        Self::dispatch_linear(
            rec,
            &self.pipes,
            &self.normed,
            &aw.k_proj,
            &self.k_buf,
            n_toks,
            false,
        )?;
        Self::dispatch_linear(
            rec,
            &self.pipes,
            &self.normed,
            &aw.v_proj,
            &self.v_buf,
            n_toks,
            !has_gate,
        )?;
        if let Some(ref gp) = aw.attn_gate_proj {
            Self::dispatch_linear(
                rec,
                &self.pipes,
                &self.normed,
                gp,
                &self.gate_buf,
                n_toks,
                true,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "records both GPU QK-norm/RoPE/KV-append and GQA (or Split-K) attention for one layer"
    )]
    fn record_layer_gpu_qk_and_attn(
        &self,
        rec: &mut GraphRecorder,
        layer_idx: usize,
        n_toks: usize,
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_kv_cap: usize,
        n_splits: u32,
    ) -> Result<DecodePosStep> {
        let lspec = &self.spec.layers[layer_idx];
        let MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            window,
            ref pos_enc,
            qk_norm,
            output_gate,
            ..
        } = lspec.mixer
        else {
            unreachable!("validated GqaAttn");
        };
        let kv_w = n_kv * head_dim;
        let attn_scale = match qk_norm {
            QkNormSpec::Weightless { scale_factor, .. } => scale_factor / (head_dim as f32).sqrt(),
            _ => 1.0_f32 / (head_dim as f32).sqrt(),
        };
        let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = match &self.kv_caches[layer_idx] {
            VulkanLayerKv::SwaBf16(slots_kv) => {
                let (k, v) = &slots_kv[slot];
                (k, v, 0usize, self.swa_ring_cap, true)
            }
            VulkanLayerKv::GlobalBf16 { k, v } => {
                (k, v, global_base * kv_w * 2, global_kv_cap, false)
            }
            VulkanLayerKv::None | VulkanLayerKv::Mamba2State { .. } => {
                unreachable!("GqaAttn layer missing KV cache")
            }
        };
        let kv_span_bytes = kv_cap * kv_w * 2;
        let key_cache_slice = kv_k.slice(kv_base_bytes as u64, kv_span_bytes as u64)?;
        let val_cache_slice = kv_v.slice(kv_base_bytes as u64, kv_span_bytes as u64)?;
        let (use_rope, rope_theta) = match *pos_enc {
            PosEncSpec::Rope { theta, .. } => (1u32, theta as f32),
            _ => (0u32, 10_000.0_f32),
        };
        let QkNormSpec::Weightless { eps, .. } = qk_norm else {
            unreachable!("guarded by use_gpu_qk");
        };
        let qk_pc = QkNormRopeKvBf16Pc {
            pos0: pos0 as u32,
            n_toks: n_toks as u32,
            n_q: n_q as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            eps,
            rope_theta,
            use_rope,
            kv_cap: kv_cap as u32,
            is_ring: u32::from(is_ring),
        };
        let qk_step_idx = rec.add_dispatch_slices(
            &self.pipes.qk_norm_rope_kv_bf16,
            &[
                self.q_buf.as_slice_full(),
                self.k_buf.as_slice_full(),
                self.v_buf.as_slice_full(),
                key_cache_slice,
                val_cache_slice,
            ],
            &qk_pc.to_le_bytes(),
            grid_qk_norm_rope_kv(n_q, n_kv, n_toks),
            true,
        )?;

        let eff_splits = if n_toks == 1 && n_splits > 1 && window.is_none_or(|w| w >= 128) {
            n_splits.min(MAX_VULKAN_ATTN_SPLITS)
        } else {
            1
        };

        let (attn_step_idx, attn_pc) = if eff_splits > 1 {
            let split_pc = GqaAttnBf16SplitkPc {
                pos0: pos0 as u32,
                n_toks: n_toks as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                scale: attn_scale,
                window: window.unwrap_or(0) as u32,
                kv_cap: kv_cap as u32,
                is_ring: u32::from(is_ring),
                n_splits: eff_splits,
            };
            let idx = rec.add_dispatch_slices(
                &self.pipes.gqa_attn_bf16_splitk,
                &[
                    self.q_buf.as_slice_full(),
                    key_cache_slice,
                    val_cache_slice,
                    self.attn_part_o.as_slice_full(),
                    self.attn_part_ml.as_slice_full(),
                ],
                &split_pc.to_le_bytes(),
                grid_gqa_attn_splitk(n_q, n_toks, eff_splits),
                true,
            )?;
            let red_pc = GqaAttnSplitkReducePc {
                n_toks: n_toks as u32,
                n_q: n_q as u32,
                head_dim: head_dim as u32,
                n_splits: eff_splits,
                use_gate: u32::from(output_gate),
            }
            .to_le_bytes();
            rec.add_dispatch(
                &self.pipes.gqa_attn_splitk_reduce,
                &[
                    &self.attn_part_o,
                    &self.attn_part_ml,
                    &self.gate_buf,
                    &self.attn_out,
                ],
                &red_pc,
                grid_gqa_attn(n_q, n_toks),
                true,
            )?;
            (idx, DecodeAttnPc::SplitK(split_pc))
        } else {
            let single_pc = GqaAttnBf16Pc {
                pos0: pos0 as u32,
                n_toks: n_toks as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                scale: attn_scale,
                window: window.unwrap_or(0) as u32,
                kv_cap: kv_cap as u32,
                is_ring: u32::from(is_ring),
                use_gate: u32::from(output_gate),
            };
            let idx = rec.add_dispatch_slices(
                &self.pipes.gqa_attn_bf16,
                &[
                    self.q_buf.as_slice_full(),
                    key_cache_slice,
                    val_cache_slice,
                    self.gate_buf.as_slice_full(),
                    self.attn_out.as_slice_full(),
                ],
                &single_pc.to_le_bytes(),
                grid_gqa_attn(n_q, n_toks),
                true,
            )?;
            (idx, DecodeAttnPc::Single(single_pc))
        };
        Ok(DecodePosStep {
            qk_step_idx,
            qk_pc,
            attn_step_idx,
            attn_pc,
        })
    }

    fn record_layer_o_proj_and_residual(
        &self,
        rec: &mut GraphRecorder,
        layer_idx: usize,
        n_toks: usize,
    ) -> Result<()> {
        let lspec = &self.spec.layers[layer_idx];
        let lw = &self.layers[layer_idx];
        let GenericMixerWeights::GqaAttn(ref aw) = lw.mixer else {
            unreachable!("record_layer_o_proj_and_residual called on non-GqaAttn layer");
        };
        let h = self.spec.hidden;

        Self::dispatch_linear(
            rec,
            &self.pipes,
            &self.attn_out,
            &aw.o_proj,
            &self.sub_out,
            n_toks,
            true,
        )?;

        let n_elems_h = n_toks * h;
        let elem_h_pc = ElemPc {
            n_elems: n_elems_h as u32,
        }
        .to_le_bytes();
        if let (Some(post_attn_spec), Some(post_attn_w)) =
            (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
        {
            let norm_pc = RmsNormPc {
                eps: post_attn_spec.eps,
                dim: h as u32,
                rows: n_toks as u32,
                plus_one: norm_plus_one_flag(post_attn_spec.kind),
            }
            .to_le_bytes();
            rec.add_dispatch(
                &self.pipes.rmsnorm_bf16,
                &[&self.sub_out, post_attn_w, &self.normed],
                &norm_pc,
                grid_rmsnorm(n_toks),
                true,
            )?;
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.normed],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        } else {
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.sub_out],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records pre-FFN norm, DenseSwiGlu/DenseRelu2/MoE FFN, and post-FFN norm/residual"
    )]
    fn record_layer_ffn(
        &mut self,
        active_graph: &mut Option<GraphRecorder>,
        layer_idx: usize,
        n_toks: usize,
    ) -> Result<()> {
        let lspec = &self.spec.layers[layer_idx];
        let lw = &self.layers[layer_idx];
        let (Some(ffn_spec), Some(ffn_w)) = (&lspec.ffn, &lw.ffn) else {
            return Ok(());
        };
        let h = self.spec.hidden;
        let n_elems_h = n_toks * h;
        let elem_h_pc = ElemPc {
            n_elems: n_elems_h as u32,
        }
        .to_le_bytes();

        // Pre-FFN RMSNorm (`pre_ffn_norm` on 4-norm/Nemotron-H models, `post_attn_norm` on 2-norm).
        let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
        let pre_ffn_w = lw
            .pre_ffn_norm
            .as_ref()
            .or(lw.post_attn_norm.as_ref())
            .context("FFN layer missing pre_ffn_norm / post_attn_norm")?;
        let pre_ffn_pc = RmsNormPc {
            eps: pre_ffn_spec.eps,
            dim: h as u32,
            rows: n_toks as u32,
            plus_one: norm_plus_one_flag(pre_ffn_spec.kind),
        }
        .to_le_bytes();
        {
            let rec = match active_graph.as_mut() {
                Some(g) => g,
                None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
            };
            rec.add_dispatch(
                &self.pipes.rmsnorm_bf16,
                &[&self.residual, pre_ffn_w, &self.normed],
                &pre_ffn_pc,
                grid_rmsnorm(n_toks),
                true,
            )?;
        }

        match (ffn_spec, ffn_w) {
            (FfnSpec::DenseSwiGlu { intermediate_size }, GenericFfnWeights::Dense(dw)) => {
                let rec = match active_graph.as_mut() {
                    Some(g) => g,
                    None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
                };
                if let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) =
                    (dw.gate.as_ref(), &dw.up)
                {
                    let nvfp4 = self
                        .pipes
                        .nvfp4
                        .as_ref()
                        .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
                    Self::dispatch_nvfp4_gate_up_swiglu(
                        rec,
                        nvfp4,
                        &self.normed,
                        gp,
                        up,
                        &self.mlp_act,
                        n_toks,
                        true,
                    )?;
                } else {
                    let mlp_gate = dw
                        .gate
                        .as_ref()
                        .context("DenseSwiGlu requires mlp_gate weight")?;
                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.normed,
                        mlp_gate,
                        &self.mlp_gate_buf,
                        n_toks,
                        false,
                    )?;
                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.normed,
                        &dw.up,
                        &self.mlp_up_buf,
                        n_toks,
                        true,
                    )?;
                    let n_inter = n_toks * *intermediate_size;
                    let swiglu_pc = ElemPc {
                        n_elems: n_inter as u32,
                    }
                    .to_le_bytes();
                    rec.add_dispatch(
                        &self.pipes.swiglu_bf16,
                        &[&self.mlp_gate_buf, &self.mlp_up_buf, &self.mlp_act],
                        &swiglu_pc,
                        grid_elemwise_256(n_inter),
                        true,
                    )?;
                }
                Self::dispatch_linear(
                    rec,
                    &self.pipes,
                    &self.mlp_act,
                    &dw.down,
                    &self.sub_out,
                    n_toks,
                    true,
                )?;
            }
            (
                FfnSpec::DenseRelu2 {
                    intermediate_size,
                    tanh_clamp,
                },
                GenericFfnWeights::Dense(dw),
            ) => {
                ensure!(
                    tanh_clamp.is_none(),
                    "VulkanDecoderBackend DenseRelu2 currently supports unclamped ReLU²"
                );
                let rec = match active_graph.as_mut() {
                    Some(g) => g,
                    None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
                };
                Self::dispatch_linear(
                    rec,
                    &self.pipes,
                    &self.normed,
                    &dw.up,
                    &self.mlp_up_buf,
                    n_toks,
                    true,
                )?;
                let n_inter = n_toks * *intermediate_size;
                let relu_pc = ElemPc {
                    n_elems: n_inter as u32,
                }
                .to_le_bytes();
                rec.add_dispatch(
                    &self.pipes.relu2_bf16,
                    &[&self.mlp_up_buf, &self.mlp_act],
                    &relu_pc,
                    grid_elemwise_256(n_inter),
                    true,
                )?;
                Self::dispatch_linear(
                    rec,
                    &self.pipes,
                    &self.mlp_act,
                    &dw.down,
                    &self.sub_out,
                    n_toks,
                    true,
                )?;
            }
            (
                FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    shared_intermediate_size,
                    activation: MoeActivation::Relu2,
                    router:
                        RouterKind::SigmoidBias {
                            n_group,
                            topk_group,
                        },
                    route_scale,
                    norm_topk_prob,
                    ..
                },
                GenericFfnWeights::Moe(mw),
            ) => {
                let (ne, tk, e_inter, sh_inter) = (
                    *num_experts,
                    *top_k,
                    *expert_intermediate_size,
                    *shared_intermediate_size,
                );
                // 1. Router logits -> F32 `[n_toks, ne]`.
                {
                    let rec = match active_graph.as_mut() {
                        Some(g) => g,
                        None => {
                            active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?))
                        }
                    };
                    match &mw.router_w {
                        LinearWeight::Bf16 { w, .. } => {
                            let rg =
                                self.pipes.router_gemm_bf16_f32.as_ref().context(
                                    "siphon_router_gemm_bf16_f32 Vulkan pipeline compiled",
                                )?;
                            let pc = GemmBf16Pc {
                                m: n_toks as u32,
                                n: ne as u32,
                                k: h as u32,
                            }
                            .to_le_bytes();
                            rec.add_dispatch(
                                rg,
                                &[&self.normed, w, &self.moe_router_logits],
                                &pc,
                                [(ne as u32).div_ceil(128), n_toks as u32, 1],
                                true,
                            )?;
                        }
                        LinearWeight::Nvfp4(nv) => {
                            let nvfp4 = self
                                .pipes
                                .nvfp4
                                .as_ref()
                                .context("NVFP4 pipelines compiled for NVFP4 router")?;
                            let pc = LmHeadNvfp4Pc {
                                gs2: nv.gs2,
                                out_mul: 1.0,
                                softcap: 0.0,
                                m: n_toks as u32,
                                vocab: ne as u32,
                                k: h as u32,
                            }
                            .to_le_bytes();
                            rec.add_dispatch(
                                &nvfp4.lm_head_nvfp4,
                                &[&self.normed, &nv.w_u8, &nv.sc_u8, &self.moe_router_logits],
                                &pc,
                                grid_gemm_16x16(n_toks, ne),
                                true,
                            )?;
                        }
                        other => bail!(
                            "VulkanDecoderBackend MoE router supports BF16/NVFP4, got {:?}",
                            other.format()
                        ),
                    }
                }

                // 2. Top-K sigmoid+bias routing.
                if *n_group <= 1 && *norm_topk_prob {
                    let rec = match active_graph.as_mut() {
                        Some(g) => g,
                        None => {
                            active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?))
                        }
                    };
                    let rp =
                        self.pipes.moe_router_sigmoid_bias.as_ref().context(
                            "laminar_moe_router_sigmoid_bias_topk Vulkan pipeline compiled",
                        )?;
                    let pc = MoeRouterSigmoidBiasPc {
                        num_tokens: n_toks as u32,
                        num_experts: ne as u32,
                        topk: tk as u32,
                        bias_on_logits: 0,
                        routed_scale: *route_scale,
                    }
                    .to_le_bytes();
                    rec.add_dispatch(
                        rp,
                        &[
                            &self.moe_router_logits,
                            &mw.router_bias,
                            &self.moe_topk_ids,
                            &self.moe_topk_weights,
                        ],
                        &pc,
                        [n_toks as u32, 1, 1],
                        true,
                    )?;
                } else {
                    Self::flush_graph(active_graph)?;
                    let rl_host = self
                        .rt
                        .download_bytes(&self.moe_router_logits, n_toks * ne * 4)?;
                    let bias_host = self.rt.download_bytes(&mw.router_bias, ne * 4)?;
                    let mut ids_host = vec![0u8; n_toks * tk * 4];
                    let mut wt_host = vec![0u8; n_toks * tk * 4];
                    sigmoid_bias_grouped_topk_cpu(
                        &rl_host,
                        &bias_host,
                        &mut ids_host,
                        &mut wt_host,
                        n_toks,
                        ne,
                        tk,
                        *n_group,
                        *topk_group,
                        *route_scale,
                        *norm_topk_prob,
                    );
                    self.rt.upload_bytes(&mut self.moe_topk_ids, &ids_host)?;
                    self.rt.upload_bytes(&mut self.moe_topk_weights, &wt_host)?;
                }

                // 3. Routed experts W1+ReLU² + W2 combine + optional shared expert.
                let rec = match active_graph.as_mut() {
                    Some(g) => g,
                    None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
                };
                match &mw.expert_up_slab {
                    StackedExpertWeights::Bf16 { w, .. } => {
                        let p = self
                            .pipes
                            .moe_bf16_w1_relu2
                            .as_ref()
                            .context("laminar_moe_bf16_w1_relu2 Vulkan pipeline compiled")?;
                        let pc = MoeBf16Pc {
                            num_tokens: n_toks as u32,
                            topk: tk as u32,
                            latent_dim: h as u32,
                            hidden_dim: e_inter as u32,
                        }
                        .to_le_bytes();
                        rec.add_dispatch(
                            p,
                            &[&self.normed, &self.moe_topk_ids, w, &self.moe_expert_hidden],
                            &pc,
                            [(e_inter as u32).div_ceil(128), tk as u32, n_toks as u32],
                            true,
                        )?;
                    }
                    StackedExpertWeights::Nvfp4 {
                        w_u8, sc_u8, gs2, ..
                    } => {
                        let p = self
                            .pipes
                            .moe_nvfp4_w1_relu2
                            .as_ref()
                            .context("laminar_moe_nvfp4_w1_relu2 Vulkan pipeline compiled")?;
                        let pc = MoeNvfp4Pc {
                            num_tokens: n_toks as u32,
                            topk: tk as u32,
                            latent_dim: h as u32,
                            hidden_dim: e_inter as u32,
                            global_scale: *gs2,
                        }
                        .to_le_bytes();
                        rec.add_dispatch(
                            p,
                            &[
                                &self.normed,
                                &self.moe_topk_ids,
                                w_u8,
                                sc_u8,
                                &self.moe_expert_hidden,
                            ],
                            &pc,
                            [(e_inter as u32).div_ceil(128), tk as u32, n_toks as u32],
                            true,
                        )?;
                    }
                }

                match &mw.expert_down_slab {
                    StackedExpertWeights::Bf16 { w, .. } => {
                        let p =
                            self.pipes.moe_bf16_down_combine.as_ref().context(
                                "laminar_moe_bf16_down_combine Vulkan pipeline compiled",
                            )?;
                        let pc = MoeBf16Pc {
                            num_tokens: n_toks as u32,
                            topk: tk as u32,
                            latent_dim: h as u32,
                            hidden_dim: e_inter as u32,
                        }
                        .to_le_bytes();
                        rec.add_dispatch(
                            p,
                            &[
                                &self.moe_expert_hidden,
                                &self.moe_topk_ids,
                                &self.moe_topk_weights,
                                w,
                                &self.sub_out,
                            ],
                            &pc,
                            [(h as u32).div_ceil(128), n_toks as u32, 1],
                            true,
                        )?;
                    }
                    StackedExpertWeights::Nvfp4 {
                        w_u8, sc_u8, gs2, ..
                    } => {
                        let p = self
                            .pipes
                            .moe_nvfp4_w2_combine
                            .as_ref()
                            .context("laminar_moe_nvfp4_w2_combine Vulkan pipeline compiled")?;
                        let pc = MoeNvfp4Pc {
                            num_tokens: n_toks as u32,
                            topk: tk as u32,
                            latent_dim: h as u32,
                            hidden_dim: e_inter as u32,
                            global_scale: *gs2,
                        }
                        .to_le_bytes();
                        rec.add_dispatch(
                            p,
                            &[
                                &self.moe_expert_hidden,
                                &self.moe_topk_ids,
                                &self.moe_topk_weights,
                                w_u8,
                                sc_u8,
                                &self.sub_out,
                            ],
                            &pc,
                            [(h as u32).div_ceil(128), n_toks as u32, 1],
                            true,
                        )?;
                    }
                }

                if let (Some(su), Some(sd)) = (&mw.shared_up, &mw.shared_down) {
                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.normed,
                        su,
                        &self.mlp_up_buf,
                        n_toks,
                        true,
                    )?;
                    let n_sh = n_toks * sh_inter;
                    let relu_pc = ElemPc {
                        n_elems: n_sh as u32,
                    }
                    .to_le_bytes();
                    rec.add_dispatch(
                        &self.pipes.relu2_bf16,
                        &[&self.mlp_up_buf, &self.mlp_act],
                        &relu_pc,
                        grid_elemwise_256(n_sh),
                        true,
                    )?;
                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.mlp_act,
                        sd,
                        &self.moe_shared_out,
                        n_toks,
                        true,
                    )?;
                    rec.add_dispatch(
                        &self.pipes.add_inplace_bf16,
                        &[&self.sub_out, &self.moe_shared_out],
                        &elem_h_pc,
                        grid_elemwise_256(n_elems_h),
                        true,
                    )?;
                }
            }
            _ => unreachable!("validated FFN weights match FfnSpec"),
        }

        let rec = match active_graph.as_mut() {
            Some(g) => g,
            None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
        };
        if let (Some(post_ffn_spec), Some(post_ffn_w)) =
            (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
        {
            let norm_pc = RmsNormPc {
                eps: post_ffn_spec.eps,
                dim: h as u32,
                rows: n_toks as u32,
                plus_one: norm_plus_one_flag(post_ffn_spec.kind),
            }
            .to_le_bytes();
            rec.add_dispatch(
                &self.pipes.rmsnorm_bf16,
                &[&self.sub_out, post_ffn_w, &self.normed],
                &norm_pc,
                grid_rmsnorm(n_toks),
                true,
            )?;
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.normed],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        } else {
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.sub_out],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records post-attn residual add, SwiGLU/ReLU^2 FFN, and post-FFN residual add"
    )]
    fn record_layer_post_attn(
        &self,
        rec: &mut GraphRecorder,
        layer_idx: usize,
        n_toks: usize,
    ) -> Result<()> {
        self.record_layer_o_proj_and_residual(rec, layer_idx, n_toks)?;
        let lspec = &self.spec.layers[layer_idx];
        let lw = &self.layers[layer_idx];
        let h = self.spec.hidden;
        let n_elems_h = n_toks * h;
        let elem_h_pc = ElemPc {
            n_elems: n_elems_h as u32,
        }
        .to_le_bytes();
        let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
        let pre_ffn_w = lw
            .pre_ffn_norm
            .as_ref()
            .or(lw.post_attn_norm.as_ref())
            .context("dense GQA layer missing pre_ffn_norm / post_attn_norm")?;
        let pre_ffn_pc = RmsNormPc {
            eps: pre_ffn_spec.eps,
            dim: h as u32,
            rows: n_toks as u32,
            plus_one: norm_plus_one_flag(pre_ffn_spec.kind),
        }
        .to_le_bytes();
        rec.add_dispatch(
            &self.pipes.rmsnorm_bf16,
            &[&self.residual, pre_ffn_w, &self.normed],
            &pre_ffn_pc,
            grid_rmsnorm(n_toks),
            true,
        )?;
        let (Some(FfnSpec::DenseSwiGlu { intermediate_size }), Some(GenericFfnWeights::Dense(dw))) =
            (&lspec.ffn, &lw.ffn)
        else {
            unreachable!("persistent decode graph only runs on validated dense SwiGLU GQA");
        };
        if let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) = (dw.gate.as_ref(), &dw.up)
        {
            let nvfp4 = self
                .pipes
                .nvfp4
                .as_ref()
                .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
            Self::dispatch_nvfp4_gate_up_swiglu(
                rec,
                nvfp4,
                &self.normed,
                gp,
                up,
                &self.mlp_act,
                n_toks,
                true,
            )?;
        } else {
            let mlp_gate = dw
                .gate
                .as_ref()
                .context("DenseSwiGlu requires mlp_gate weight")?;
            Self::dispatch_linear(
                rec,
                &self.pipes,
                &self.normed,
                mlp_gate,
                &self.mlp_gate_buf,
                n_toks,
                false,
            )?;
            Self::dispatch_linear(
                rec,
                &self.pipes,
                &self.normed,
                &dw.up,
                &self.mlp_up_buf,
                n_toks,
                true,
            )?;
            let n_inter = n_toks * *intermediate_size;
            let swiglu_pc = ElemPc {
                n_elems: n_inter as u32,
            }
            .to_le_bytes();
            rec.add_dispatch(
                &self.pipes.swiglu_bf16,
                &[&self.mlp_gate_buf, &self.mlp_up_buf, &self.mlp_act],
                &swiglu_pc,
                grid_elemwise_256(n_inter),
                true,
            )?;
        }
        Self::dispatch_linear(
            rec,
            &self.pipes,
            &self.mlp_act,
            &dw.down,
            &self.sub_out,
            n_toks,
            true,
        )?;
        if let (Some(post_ffn_spec), Some(post_ffn_w)) =
            (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
        {
            let norm_pc = RmsNormPc {
                eps: post_ffn_spec.eps,
                dim: h as u32,
                rows: n_toks as u32,
                plus_one: norm_plus_one_flag(post_ffn_spec.kind),
            }
            .to_le_bytes();
            rec.add_dispatch(
                &self.pipes.rmsnorm_bf16,
                &[&self.sub_out, post_ffn_w, &self.normed],
                &norm_pc,
                grid_rmsnorm(n_toks),
                true,
            )?;
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.normed],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        } else {
            rec.add_dispatch(
                &self.pipes.add_inplace_bf16,
                &[&self.residual, &self.sub_out],
                &elem_h_pc,
                grid_elemwise_256(n_elems_h),
                true,
            )?;
        }
        Ok(())
    }

    fn record_final_norm_and_lm_head(
        &self,
        rec: &mut GraphRecorder,
        norm_input_slice: VulkanBufferSlice<'_>,
        rows: usize,
        run_argmax: bool,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let final_pc = RmsNormPc {
            eps: self.spec.final_norm.eps,
            dim: h as u32,
            rows: rows as u32,
            plus_one: norm_plus_one_flag(self.spec.final_norm.kind),
        }
        .to_le_bytes();
        rec.add_dispatch_slices(
            &self.pipes.rmsnorm_bf16,
            &[
                norm_input_slice,
                self.final_norm.as_slice_full(),
                self.normed.as_slice_full(),
            ],
            &final_pc,
            grid_rmsnorm(rows),
            true,
        )?;

        match &self.lm_head {
            LinearWeight::Nvfp4(lm) => {
                let nvfp4 = self
                    .pipes
                    .nvfp4
                    .as_ref()
                    .context("NVFP4 lm_head requires NVFP4 canonical pipelines")?;
                let lm_pc = LmHeadNvfp4Pc {
                    gs2: lm.gs2,
                    out_mul: self.spec.lm_head.output_multiplier,
                    softcap: self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                    m: rows as u32,
                    vocab: vocab as u32,
                    k: h as u32,
                }
                .to_le_bytes();
                rec.add_dispatch(
                    &nvfp4.lm_head_nvfp4,
                    &[&self.normed, &lm.w_u8, &lm.sc_u8, &self.logits_f32],
                    &lm_pc,
                    grid_gemm_16x16(rows, vocab),
                    run_argmax,
                )?;
                if run_argmax {
                    let am_pc = ArgmaxPc {
                        n_rows: rows as u32,
                        vocab: vocab as u32,
                    }
                    .to_le_bytes();
                    rec.add_dispatch(
                        &self.pipes.argmax_f32,
                        &[&self.logits_f32, &self.argmax_ids],
                        &am_pc,
                        grid_argmax(rows),
                        false,
                    )?;
                }
                Ok(())
            }
            LinearWeight::Bf16 { w, out_dim, in_dim } => {
                let gemm_bf16 = self
                    .pipes
                    .gemm_bf16
                    .as_ref()
                    .context("BF16 lm_head requires BF16 canonical GEMM pipeline")?;
                let pc = GemmBf16Pc {
                    m: rows as u32,
                    n: *out_dim as u32,
                    k: *in_dim as u32,
                }
                .to_le_bytes();
                rec.add_dispatch(
                    gemm_bf16,
                    &[&self.normed, w, &self.logits_bf16],
                    &pc,
                    grid_gemm_16x16(rows, *out_dim),
                    false,
                )?;
                Ok(())
            }
            other => bail!("unsupported lm_head format {:?}", other.format()),
        }
    }

    fn finish_bf16_lm_head(&mut self, rows: usize, run_argmax: bool) -> Result<()> {
        let vocab = self.spec.vocab;
        let mut am_buf = [0u32; MAX_DECODER_LOGIT_ROWS];
        let am = run_argmax.then(|| &mut am_buf[..rows]);
        let total_logits = rows * vocab;
        let bf16_bytes = total_logits * 2;
        if let Some(raw_bf16) = self.logits_bf16.try_as_slice() {
            bf16_logits_to_f32_host(
                &raw_bf16[..bf16_bytes],
                rows,
                vocab,
                self.spec.lm_head.output_multiplier,
                self.spec.lm_head.logit_softcap,
                &mut self.host_logits_f32[..total_logits],
                am,
            );
        } else {
            let raw_bf16 = self.rt.download_bytes(&self.logits_bf16, bf16_bytes)?;
            bf16_logits_to_f32_host(
                &raw_bf16,
                rows,
                vocab,
                self.spec.lm_head.output_multiplier,
                self.spec.lm_head.logit_softcap,
                &mut self.host_logits_f32[..total_logits],
                am,
            );
        }
        if self.logits_f32.is_host_visible() {
            self.logits_f32
                .write_f32(&self.host_logits_f32[..total_logits])?;
        } else {
            let f32_bytes: Vec<u8> = self.host_logits_f32[..total_logits]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.rt.upload_bytes(&mut self.logits_f32, &f32_bytes)?;
        }
        if run_argmax {
            let dst = self.argmax_ids.as_mut_slice();
            for (i, &id) in am_buf[..rows].iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
            }
        }
        Ok(())
    }

    fn build_persistent_decode_graph(
        &self,
        key: DecodeGraphKey,
        pos0: usize,
    ) -> Result<CachedDecodeGraph> {
        let mut rec = GraphRecorder::new(self.rt.begin_graph(false)?);
        let mut pos_steps = Vec::with_capacity(self.spec.layers.len());
        for l in 0..self.spec.layers.len() {
            self.record_layer_pre_attn(&mut rec, l, 1)?;
            let ps = self.record_layer_gpu_qk_and_attn(
                &mut rec,
                l,
                1,
                key.slot,
                pos0,
                key.global_base,
                key.global_kv_cap,
                key.n_splits,
            )?;
            pos_steps.push(ps);
            self.record_layer_post_attn(&mut rec, l, 1)?;
        }
        if key.compute_logits {
            self.record_final_norm_and_lm_head(
                &mut rec,
                self.residual.as_slice_full(),
                1,
                key.run_argmax,
            )?;
        }
        let graph = rec.build()?;
        Ok(CachedDecodeGraph {
            key,
            graph,
            pos_steps,
            last_pos0: pos0,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full Vulkan forward chunk across all layers for any dense DecoderArchSpec"
    )]
    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let n_toks = tokens.len();
        ensure!(
            n_toks <= self.max_chunk,
            "chunk length {n_toks} exceeds max_chunk {}",
            self.max_chunk
        );
        let h = self.spec.hidden;

        // 1. Host embedding gather (NVFP4 or BF16) + optional weightless norm / scale, uploaded
        // into `residual` via direct memcpy (unified GPU) or persistent staging DMA (discrete VRAM).
        let emb_bytes = n_toks * h * 2;
        if let Some(ref mut staging) = self.embed_staging {
            self.embed_tokens.gather_rows_to_bf16_bytes(
                tokens,
                self.spec.embed.norm,
                self.spec.embed.scale,
                &mut staging.as_mut_slice()[..emb_bytes],
            )?;
            self.rt
                .copy_buffer_sync(staging, &self.residual, emb_bytes as u64)?;
        } else {
            self.embed_tokens.gather_rows_to_bf16_bytes(
                tokens,
                self.spec.embed.norm,
                self.spec.embed.scale,
                &mut self.residual.as_mut_slice()[..emb_bytes],
            )?;
        }

        // 2. Persistent M=1 single-slot GPU decode graph fast path: zero per-token descriptor pool,
        // descriptor set, command buffer, or fence allocations — updates only per-layer `pos0`
        // push constants in place and replays via `VulkanGraph::replay_mut()`.
        if n_toks == 1
            && let DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } = kv_mode
            && self.can_use_persistent_decode_graph(global_base, compute_logits)
        {
            let key = DecodeGraphKey {
                slot,
                global_base,
                global_kv_cap: global_limit.max(pos0 + 1),
                n_splits: bucketed_vulkan_attn_splits(pos0),
                compute_logits,
                all_rows_logits,
                run_argmax,
            };
            if self
                .cached_decode_graph
                .as_ref()
                .is_none_or(|c| c.key != key)
            {
                self.cached_decode_graph = None;
                let built = self.build_persistent_decode_graph(key, pos0)?;
                self.cached_decode_graph = Some(built);
            }
            let cached = self
                .cached_decode_graph
                .as_mut()
                .expect("cached decode graph populated");
            if cached.last_pos0 != pos0 {
                for ps in &mut cached.pos_steps {
                    ps.qk_pc.pos0 = pos0 as u32;
                    cached
                        .graph
                        .update_push_constants(ps.qk_step_idx, &ps.qk_pc.to_le_bytes())?;
                    match &mut ps.attn_pc {
                        DecodeAttnPc::Single(pc) => {
                            pc.pos0 = pos0 as u32;
                            cached
                                .graph
                                .update_push_constants(ps.attn_step_idx, &pc.to_le_bytes())?;
                        }
                        DecodeAttnPc::SplitK(pc) => {
                            pc.pos0 = pos0 as u32;
                            cached
                                .graph
                                .update_push_constants(ps.attn_step_idx, &pc.to_le_bytes())?;
                        }
                    }
                }
                cached.last_pos0 = pos0;
            }
            cached.graph.replay_mut()?;
            if compute_logits && matches!(self.lm_head, LinearWeight::Bf16 { .. }) {
                self.finish_bf16_lm_head(1, run_argmax)?;
            }
            return Ok(());
        }

        // Reset Mamba-2 recurrent states for any slot starting fresh at pos0 == 0.
        let mut slot_slices_buf =
            [(0usize, 0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
        let (n_slices, rows_per_slice) = match kv_mode {
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => {
                slot_slices_buf[0] = (slot, pos0, global_base, global_limit, 0);
                (1, n_toks)
            }
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => {
                for (i, &s) in slots.iter().enumerate() {
                    slot_slices_buf[i] = (s, positions[i], global_bases[i], global_limits[i], i);
                }
                (slots.len(), 1)
            }
        };
        for &(slot, pos0, _, _, _) in &slot_slices_buf[..n_slices] {
            if pos0 == 0 {
                for cache in &mut self.kv_caches {
                    if let VulkanLayerKv::Mamba2State {
                        slots,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = cache
                    {
                        let (conv_buf, ssm_buf) = &mut slots[slot];
                        self.rt
                            .upload_bytes(conv_buf, &vec![0u8; *conv_slot_bytes])?;
                        self.rt.upload_bytes(ssm_buf, &vec![0u8; *ssm_slot_bytes])?;
                    }
                }
            }
        }

        // 3. General chunk forward path (prefill, batched slots, Mamba-2, MoE, or host QK fallback).
        let mut active_graph: Option<GraphRecorder> = None;

        for l in 0..self.spec.layers.len() {
            let lspec = &self.spec.layers[l];

            match &lspec.mixer {
                MixerSpec::None => {}
                MixerSpec::Mamba2 {
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    n_groups,
                    conv_kernel,
                    norm_group_size,
                    time_step_limit,
                    ..
                } => {
                    let lw = &self.layers[l];
                    let GenericMixerWeights::Mamba2(ref mw) = lw.mixer else {
                        unreachable!("Mamba2 layer missing Mamba2 weights");
                    };
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let input_norm = lw
                        .input_norm
                        .as_ref()
                        .context("Mamba2 layer missing input_norm")?;
                    let d_inner = *num_heads * *head_dim;
                    let conv_dim = d_inner + 2 * *n_groups * *ssm_state_size;
                    let proj_dim = d_inner + conv_dim + *num_heads;
                    let norm_groups = d_inner / *norm_group_size;

                    let conv_pipe = self
                        .pipes
                        .mamba2_conv1d_silu
                        .as_ref()
                        .context("laminar_mamba2_conv1d_silu Vulkan pipeline compiled")?;
                    let ssd_pipe = self
                        .pipes
                        .mamba2_ssd_scan
                        .as_ref()
                        .context("laminar_mamba2_ssd_scan Vulkan pipeline compiled")?;
                    let norm_pipe = self
                        .pipes
                        .mamba_rmsnorm_gated
                        .as_ref()
                        .context("laminar_mamba_rmsnorm_gated_bf16 Vulkan pipeline compiled")?;

                    let VulkanLayerKv::Mamba2State { slots: m_slots, .. } = &self.kv_caches[l]
                    else {
                        unreachable!("Mamba2 layer missing VulkanLayerKv::Mamba2State");
                    };

                    let min_align = self.rt.device_info().min_storage_buffer_offset_alignment;
                    let rec = match active_graph.as_mut() {
                        Some(g) => g,
                        None => {
                            active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?))
                        }
                    };
                    let norm_pc = RmsNormPc {
                        eps: pre_mixer.eps,
                        dim: h as u32,
                        rows: n_toks as u32,
                        plus_one: norm_plus_one_flag(pre_mixer.kind),
                    }
                    .to_le_bytes();
                    rec.add_dispatch(
                        &self.pipes.rmsnorm_bf16,
                        &[&self.residual, input_norm, &self.normed],
                        &norm_pc,
                        grid_rmsnorm(n_toks),
                        true,
                    )?;
                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.normed,
                        &mw.in_proj,
                        &self.mamba_proj_buf,
                        n_toks,
                        true,
                    )?;

                    for &(slot, _, _, _, row_idx) in &slot_slices_buf[..n_slices] {
                        let proj_off = row_idx * proj_dim * 2;
                        let conv_off = row_idx * conv_dim * 2;
                        let din_off = row_idx * d_inner * 2;
                        ensure!(
                            is_storage_offset_aligned(proj_off, min_align)
                                && is_storage_offset_aligned(conv_off, min_align)
                                && is_storage_offset_aligned(din_off, min_align),
                            "Vulkan Mamba-2 batched row offsets must satisfy minStorageBufferOffsetAlignment"
                        );
                        let proj_slice = self
                            .mamba_proj_buf
                            .slice(proj_off as u64, (rows_per_slice * proj_dim * 2) as u64)?;
                        let conv_out_slice = self
                            .mamba_conv_out
                            .slice(conv_off as u64, (rows_per_slice * conv_dim * 2) as u64)?;
                        let ssm_out_slice = self
                            .mamba_ssm_out
                            .slice(din_off as u64, (rows_per_slice * d_inner * 2) as u64)?;
                        let norm_out_slice = self
                            .mamba_norm_out
                            .slice(din_off as u64, (rows_per_slice * d_inner * 2) as u64)?;
                        let (conv_st, ssm_st) = &m_slots[slot];

                        let conv_pc = Mamba2Conv1dPc {
                            n_toks: rows_per_slice as u32,
                            channels: conv_dim as u32,
                            kernel_size: *conv_kernel as u32,
                            in_stride: proj_dim as u32,
                            in_offset: d_inner as u32,
                            has_bias: u32::from(mw.has_conv_bias),
                        }
                        .to_le_bytes();
                        rec.add_dispatch_slices(
                            conv_pipe,
                            &[
                                proj_slice,
                                mw.conv1d_w.as_slice_full(),
                                mw.conv1d_b.as_slice_full(),
                                conv_st.as_slice_full(),
                                conv_out_slice,
                            ],
                            &conv_pc,
                            [(conv_dim as u32).div_ceil(256), 1, 1],
                            true,
                        )?;

                        let ssd_pc = Mamba2SsdScanPc {
                            n_toks: rows_per_slice as u32,
                            n_heads: *num_heads as u32,
                            head_dim: *head_dim as u32,
                            d_state: *ssm_state_size as u32,
                            n_groups: *n_groups as u32,
                            dt_stride: proj_dim as u32,
                            dt_offset: (d_inner + conv_dim) as u32,
                            dt_min: time_step_limit.0,
                            dt_max: time_step_limit.1,
                        }
                        .to_le_bytes();
                        rec.add_dispatch_slices(
                            ssd_pipe,
                            &[
                                conv_out_slice,
                                proj_slice,
                                mw.dt_bias.as_slice_full(),
                                mw.a_neg.as_slice_full(),
                                mw.d_skip.as_slice_full(),
                                ssm_st.as_slice_full(),
                                ssm_out_slice,
                            ],
                            &ssd_pc,
                            [(*head_dim as u32).div_ceil(4), *num_heads as u32, 1],
                            true,
                        )?;

                        let gnorm_pc = MambaRmsnormGatedPc {
                            n_toks: rows_per_slice as u32,
                            n_groups: norm_groups as u32,
                            group_size: *norm_group_size as u32,
                            gate_stride: proj_dim as u32,
                            gate_offset: 0,
                            eps: pre_mixer.eps,
                        }
                        .to_le_bytes();
                        rec.add_dispatch_slices(
                            norm_pipe,
                            &[
                                ssm_out_slice,
                                proj_slice,
                                mw.norm_w.as_slice_full(),
                                norm_out_slice,
                            ],
                            &gnorm_pc,
                            [norm_groups as u32, rows_per_slice as u32, 1],
                            true,
                        )?;
                    }

                    Self::dispatch_linear(
                        rec,
                        &self.pipes,
                        &self.mamba_norm_out,
                        &mw.out_proj,
                        &self.sub_out,
                        n_toks,
                        true,
                    )?;
                    let n_elems_h = n_toks * h;
                    let elem_h_pc = ElemPc {
                        n_elems: n_elems_h as u32,
                    }
                    .to_le_bytes();
                    if let (Some(post_m), Some(post_m_w)) =
                        (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
                    {
                        let pnorm_pc = RmsNormPc {
                            eps: post_m.eps,
                            dim: h as u32,
                            rows: n_toks as u32,
                            plus_one: norm_plus_one_flag(post_m.kind),
                        }
                        .to_le_bytes();
                        rec.add_dispatch(
                            &self.pipes.rmsnorm_bf16,
                            &[&self.sub_out, post_m_w, &self.normed],
                            &pnorm_pc,
                            grid_rmsnorm(n_toks),
                            true,
                        )?;
                        rec.add_dispatch(
                            &self.pipes.add_inplace_bf16,
                            &[&self.residual, &self.normed],
                            &elem_h_pc,
                            grid_elemwise_256(n_elems_h),
                            true,
                        )?;
                    } else {
                        rec.add_dispatch(
                            &self.pipes.add_inplace_bf16,
                            &[&self.residual, &self.sub_out],
                            &elem_h_pc,
                            grid_elemwise_256(n_elems_h),
                            true,
                        )?;
                    }
                }
                MixerSpec::GqaAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    window,
                    pos_enc,
                    qk_norm,
                    output_gate,
                    ..
                } => {
                    let (n_q, n_kv, head_dim, window, qk_norm, output_gate) =
                        (*n_q, *n_kv, *head_dim, *window, *qk_norm, *output_gate);
                    let q_w = n_q * head_dim;
                    let kv_w = n_kv * head_dim;
                    let attn_scale = match qk_norm {
                        QkNormSpec::Weightless { scale_factor, .. } => {
                            scale_factor / (head_dim as f32).sqrt()
                        }
                        _ => 1.0_f32 / (head_dim as f32).sqrt(),
                    };

                    // Pre-attention RMSNorm + Q/K/V/(Gate) projections.
                    {
                        let rec = match active_graph.as_mut() {
                            Some(g) => g,
                            None => {
                                active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?))
                            }
                        };
                        self.record_layer_pre_attn(rec, l, n_toks)?;
                    }

                    // Attention + KV append.
                    let min_align = self.rt.device_info().min_storage_buffer_offset_alignment;
                    let full_rope = matches!(
                        *pos_enc,
                        PosEncSpec::Rope {
                            partial_rotary_factor,
                            ..
                        } if (partial_rotary_factor - 1.0).abs() < 1e-6
                    );

                    match kv_mode {
                        DecoderKvAddressing::SingleSlot {
                            slot,
                            pos0,
                            global_base,
                            global_limit,
                        } => {
                            let global_kv_cap = global_limit.max(pos0 + n_toks);
                            let can_gpu_kv_bind = match &self.kv_caches[l] {
                                VulkanLayerKv::SwaBf16(_) => true,
                                VulkanLayerKv::GlobalBf16 { .. } => {
                                    is_storage_offset_aligned(global_base * kv_w * 2, min_align)
                                }
                                _ => false,
                            };

                            let use_gpu_qk = can_gpu_kv_bind
                                && matches!(qk_norm, QkNormSpec::Weightless { .. })
                                && (matches!(pos_enc, PosEncSpec::None) || full_rope);
                            let use_gpu_attn =
                                can_gpu_kv_bind && head_dim <= MAX_VULKAN_GPU_ATTN_HEAD_DIM;

                            if use_gpu_qk && use_gpu_attn {
                                let rec = match active_graph.as_mut() {
                                    Some(g) => g,
                                    None => active_graph
                                        .insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
                                };
                                let n_splits = if n_toks == 1 {
                                    bucketed_vulkan_attn_splits(pos0)
                                } else {
                                    1
                                };
                                let _ = self.record_layer_gpu_qk_and_attn(
                                    rec,
                                    l,
                                    n_toks,
                                    slot,
                                    pos0,
                                    global_base,
                                    global_kv_cap,
                                    n_splits,
                                )?;
                            } else {
                                Self::flush_graph(&mut active_graph)?;
                                let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) =
                                    match &mut self.kv_caches[l] {
                                        VulkanLayerKv::SwaBf16(slots_kv) => {
                                            let (k, v) = &mut slots_kv[slot];
                                            (k, v, 0usize, self.swa_ring_cap, true)
                                        }
                                        VulkanLayerKv::GlobalBf16 { k, v } => {
                                            (k, v, global_base * kv_w * 2, global_kv_cap, false)
                                        }
                                        _ => unreachable!("GqaAttn missing KV cache"),
                                    };
                                let kv_span_bytes = kv_cap * kv_w * 2;
                                let kv_end = kv_base_bytes + kv_span_bytes;
                                let q_bytes = n_toks * q_w * 2;
                                let kv_bytes = n_toks * kv_w * 2;
                                let q_norm_slice = self.host_qk_norms[l].q.as_deref();
                                let k_norm_slice = self.host_qk_norms[l].k.as_deref();

                                if self.q_buf.is_host_visible() && kv_k.is_host_visible() {
                                    apply_rope_and_kv_append_host(
                                        &mut self.q_buf.as_mut_slice()[..q_bytes],
                                        &mut self.k_buf.as_mut_slice()[..kv_bytes],
                                        &self.v_buf.as_slice()[..kv_bytes],
                                        &mut kv_k.as_mut_slice()[kv_base_bytes..kv_end],
                                        &mut kv_v.as_mut_slice()[kv_base_bytes..kv_end],
                                        pos0,
                                        n_toks,
                                        n_q,
                                        n_kv,
                                        head_dim,
                                        qk_norm,
                                        q_norm_slice,
                                        k_norm_slice,
                                        pos_enc,
                                        kv_cap,
                                        is_ring,
                                    );
                                    if !use_gpu_attn {
                                        let gate_slice = output_gate
                                            .then(|| &self.gate_buf.as_slice()[..q_bytes]);
                                        run_gqa_attn_host(
                                            &self.q_buf.as_slice()[..q_bytes],
                                            &kv_k.as_slice()[kv_base_bytes..kv_end],
                                            &kv_v.as_slice()[kv_base_bytes..kv_end],
                                            gate_slice,
                                            &mut self.attn_out.as_mut_slice()[..q_bytes],
                                            pos0,
                                            n_toks,
                                            n_q,
                                            n_kv,
                                            head_dim,
                                            attn_scale,
                                            window.unwrap_or(0),
                                            kv_cap,
                                            is_ring,
                                        );
                                    }
                                } else {
                                    let mut q_host =
                                        self.rt.download_bytes(&self.q_buf, q_bytes)?;
                                    let mut k_host =
                                        self.rt.download_bytes(&self.k_buf, kv_bytes)?;
                                    let v_host = self.rt.download_bytes(&self.v_buf, kv_bytes)?;
                                    let mut key_cache_host =
                                        self.rt.download_bytes(kv_k, kv_end)?;
                                    let mut val_cache_host =
                                        self.rt.download_bytes(kv_v, kv_end)?;
                                    apply_rope_and_kv_append_host(
                                        &mut q_host,
                                        &mut k_host,
                                        &v_host,
                                        &mut key_cache_host[kv_base_bytes..kv_end],
                                        &mut val_cache_host[kv_base_bytes..kv_end],
                                        pos0,
                                        n_toks,
                                        n_q,
                                        n_kv,
                                        head_dim,
                                        qk_norm,
                                        q_norm_slice,
                                        k_norm_slice,
                                        pos_enc,
                                        kv_cap,
                                        is_ring,
                                    );
                                    self.rt.upload_bytes(kv_k, &key_cache_host)?;
                                    self.rt.upload_bytes(kv_v, &val_cache_host)?;
                                    if use_gpu_attn {
                                        self.rt.upload_bytes(&mut self.q_buf, &q_host)?;
                                    } else {
                                        let gate_host = if output_gate {
                                            Some(self.rt.download_bytes(&self.gate_buf, q_bytes)?)
                                        } else {
                                            None
                                        };
                                        let mut attn_host = vec![0u8; q_bytes];
                                        run_gqa_attn_host(
                                            &q_host,
                                            &key_cache_host[kv_base_bytes..kv_end],
                                            &val_cache_host[kv_base_bytes..kv_end],
                                            gate_host.as_deref(),
                                            &mut attn_host,
                                            pos0,
                                            n_toks,
                                            n_q,
                                            n_kv,
                                            head_dim,
                                            attn_scale,
                                            window.unwrap_or(0),
                                            kv_cap,
                                            is_ring,
                                        );
                                        self.rt.upload_bytes(&mut self.attn_out, &attn_host)?;
                                    }
                                }

                                if use_gpu_attn {
                                    let rec = match active_graph.as_mut() {
                                        Some(g) => g,
                                        None => active_graph.insert(GraphRecorder::new(
                                            self.rt.begin_graph(false)?,
                                        )),
                                    };
                                    let key_cache_slice =
                                        kv_k.slice(kv_base_bytes as u64, kv_span_bytes as u64)?;
                                    let val_cache_slice =
                                        kv_v.slice(kv_base_bytes as u64, kv_span_bytes as u64)?;
                                    let eff_splits =
                                        if n_toks == 1 && window.is_none_or(|w| w >= 128) {
                                            bucketed_vulkan_attn_splits(pos0)
                                        } else {
                                            1
                                        };
                                    if eff_splits > 1 {
                                        let split_pc = GqaAttnBf16SplitkPc {
                                            pos0: pos0 as u32,
                                            n_toks: n_toks as u32,
                                            n_q: n_q as u32,
                                            n_kv: n_kv as u32,
                                            head_dim: head_dim as u32,
                                            scale: attn_scale,
                                            window: window.unwrap_or(0) as u32,
                                            kv_cap: kv_cap as u32,
                                            is_ring: u32::from(is_ring),
                                            n_splits: eff_splits,
                                        }
                                        .to_le_bytes();
                                        rec.add_dispatch_slices(
                                            &self.pipes.gqa_attn_bf16_splitk,
                                            &[
                                                self.q_buf.as_slice_full(),
                                                key_cache_slice,
                                                val_cache_slice,
                                                self.attn_part_o.as_slice_full(),
                                                self.attn_part_ml.as_slice_full(),
                                            ],
                                            &split_pc,
                                            grid_gqa_attn_splitk(n_q, n_toks, eff_splits),
                                            true,
                                        )?;
                                        let red_pc = GqaAttnSplitkReducePc {
                                            n_toks: n_toks as u32,
                                            n_q: n_q as u32,
                                            head_dim: head_dim as u32,
                                            n_splits: eff_splits,
                                            use_gate: u32::from(output_gate),
                                        }
                                        .to_le_bytes();
                                        rec.add_dispatch(
                                            &self.pipes.gqa_attn_splitk_reduce,
                                            &[
                                                &self.attn_part_o,
                                                &self.attn_part_ml,
                                                &self.gate_buf,
                                                &self.attn_out,
                                            ],
                                            &red_pc,
                                            grid_gqa_attn(n_q, n_toks),
                                            true,
                                        )?;
                                    } else {
                                        let attn_pc = GqaAttnBf16Pc {
                                            pos0: pos0 as u32,
                                            n_toks: n_toks as u32,
                                            n_q: n_q as u32,
                                            n_kv: n_kv as u32,
                                            head_dim: head_dim as u32,
                                            scale: attn_scale,
                                            window: window.unwrap_or(0) as u32,
                                            kv_cap: kv_cap as u32,
                                            is_ring: u32::from(is_ring),
                                            use_gate: u32::from(output_gate),
                                        }
                                        .to_le_bytes();
                                        rec.add_dispatch_slices(
                                            &self.pipes.gqa_attn_bf16,
                                            &[
                                                self.q_buf.as_slice_full(),
                                                key_cache_slice,
                                                val_cache_slice,
                                                self.gate_buf.as_slice_full(),
                                                self.attn_out.as_slice_full(),
                                            ],
                                            &attn_pc,
                                            grid_gqa_attn(n_q, n_toks),
                                            true,
                                        )?;
                                    }
                                }
                            }
                        }
                        DecoderKvAddressing::BatchedSlots {
                            slots,
                            positions,
                            global_bases,
                            global_limits,
                        } => {
                            Self::flush_graph(&mut active_graph)?;
                            let q_norm_slice = self.host_qk_norms[l].q.as_deref();
                            let k_norm_slice = self.host_qk_norms[l].k.as_deref();
                            if self.q_buf.is_host_visible() {
                                for (row_idx, &slot) in slots.iter().enumerate() {
                                    let pos0 = positions[row_idx];
                                    let global_base = global_bases[row_idx];
                                    let global_limit = global_limits[row_idx];
                                    let q_off = row_idx * q_w * 2;
                                    let kv_off = row_idx * kv_w * 2;
                                    let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) =
                                        match &mut self.kv_caches[l] {
                                            VulkanLayerKv::SwaBf16(slots_kv) => {
                                                let (k, v) = &mut slots_kv[slot];
                                                (k, v, 0usize, self.swa_ring_cap, true)
                                            }
                                            VulkanLayerKv::GlobalBf16 { k, v } => (
                                                k,
                                                v,
                                                global_base * kv_w * 2,
                                                global_limit.max(pos0 + 1),
                                                false,
                                            ),
                                            _ => unreachable!("GqaAttn missing KV cache"),
                                        };
                                    let kv_span_bytes = kv_cap * kv_w * 2;
                                    apply_rope_and_kv_append_host(
                                        &mut self.q_buf.as_mut_slice()[q_off..q_off + q_w * 2],
                                        &mut self.k_buf.as_mut_slice()[kv_off..kv_off + kv_w * 2],
                                        &self.v_buf.as_slice()[kv_off..kv_off + kv_w * 2],
                                        &mut kv_k.as_mut_slice()
                                            [kv_base_bytes..kv_base_bytes + kv_span_bytes],
                                        &mut kv_v.as_mut_slice()
                                            [kv_base_bytes..kv_base_bytes + kv_span_bytes],
                                        pos0,
                                        1,
                                        n_q,
                                        n_kv,
                                        head_dim,
                                        qk_norm,
                                        q_norm_slice,
                                        k_norm_slice,
                                        pos_enc,
                                        kv_cap,
                                        is_ring,
                                    );
                                    let gate_slice = output_gate
                                        .then(|| &self.gate_buf.as_slice()[q_off..q_off + q_w * 2]);
                                    run_gqa_attn_host(
                                        &self.q_buf.as_slice()[q_off..q_off + q_w * 2],
                                        &kv_k.as_slice()
                                            [kv_base_bytes..kv_base_bytes + kv_span_bytes],
                                        &kv_v.as_slice()
                                            [kv_base_bytes..kv_base_bytes + kv_span_bytes],
                                        gate_slice,
                                        &mut self.attn_out.as_mut_slice()[q_off..q_off + q_w * 2],
                                        pos0,
                                        1,
                                        n_q,
                                        n_kv,
                                        head_dim,
                                        attn_scale,
                                        window.unwrap_or(0),
                                        kv_cap,
                                        is_ring,
                                    );
                                }
                            } else {
                                let q_total = n_toks * q_w * 2;
                                let kv_total = n_toks * kv_w * 2;
                                let mut q_host = self.rt.download_bytes(&self.q_buf, q_total)?;
                                let mut k_host = self.rt.download_bytes(&self.k_buf, kv_total)?;
                                let v_host = self.rt.download_bytes(&self.v_buf, kv_total)?;
                                let gate_host = if output_gate {
                                    Some(self.rt.download_bytes(&self.gate_buf, q_total)?)
                                } else {
                                    None
                                };
                                let mut attn_host = vec![0u8; q_total];

                                match &mut self.kv_caches[l] {
                                    VulkanLayerKv::SwaBf16(slots_kv) => {
                                        let kv_cap = self.swa_ring_cap;
                                        let kv_span_bytes = kv_cap * kv_w * 2;
                                        for (row_idx, &slot) in slots.iter().enumerate() {
                                            let pos0 = positions[row_idx];
                                            let q_off = row_idx * q_w * 2;
                                            let kv_off = row_idx * kv_w * 2;
                                            let (kv_k, kv_v) = &mut slots_kv[slot];
                                            let mut key_cache_host =
                                                self.rt.download_bytes(kv_k, kv_span_bytes)?;
                                            let mut val_cache_host =
                                                self.rt.download_bytes(kv_v, kv_span_bytes)?;
                                            apply_rope_and_kv_append_host(
                                                &mut q_host[q_off..q_off + q_w * 2],
                                                &mut k_host[kv_off..kv_off + kv_w * 2],
                                                &v_host[kv_off..kv_off + kv_w * 2],
                                                &mut key_cache_host,
                                                &mut val_cache_host,
                                                pos0,
                                                1,
                                                n_q,
                                                n_kv,
                                                head_dim,
                                                qk_norm,
                                                q_norm_slice,
                                                k_norm_slice,
                                                pos_enc,
                                                kv_cap,
                                                true,
                                            );
                                            let gate_slice = gate_host
                                                .as_deref()
                                                .map(|g| &g[q_off..q_off + q_w * 2]);
                                            run_gqa_attn_host(
                                                &q_host[q_off..q_off + q_w * 2],
                                                &key_cache_host,
                                                &val_cache_host,
                                                gate_slice,
                                                &mut attn_host[q_off..q_off + q_w * 2],
                                                pos0,
                                                1,
                                                n_q,
                                                n_kv,
                                                head_dim,
                                                attn_scale,
                                                window.unwrap_or(0),
                                                kv_cap,
                                                true,
                                            );
                                            self.rt.upload_bytes(kv_k, &key_cache_host)?;
                                            self.rt.upload_bytes(kv_v, &val_cache_host)?;
                                        }
                                    }
                                    VulkanLayerKv::GlobalBf16 { k: kv_k, v: kv_v } => {
                                        let max_end = slots
                                            .iter()
                                            .enumerate()
                                            .map(|(row_idx, _)| {
                                                let pos0 = positions[row_idx];
                                                let base = global_bases[row_idx];
                                                let cap = global_limits[row_idx].max(pos0 + 1);
                                                (base + cap) * kv_w * 2
                                            })
                                            .max()
                                            .unwrap_or(0);
                                        let mut key_cache_host =
                                            self.rt.download_bytes(kv_k, max_end)?;
                                        let mut val_cache_host =
                                            self.rt.download_bytes(kv_v, max_end)?;
                                        for (row_idx, _) in slots.iter().enumerate() {
                                            let pos0 = positions[row_idx];
                                            let kv_base_bytes = global_bases[row_idx] * kv_w * 2;
                                            let kv_cap = global_limits[row_idx].max(pos0 + 1);
                                            let kv_end = kv_base_bytes + kv_cap * kv_w * 2;
                                            let q_off = row_idx * q_w * 2;
                                            let kv_off = row_idx * kv_w * 2;
                                            apply_rope_and_kv_append_host(
                                                &mut q_host[q_off..q_off + q_w * 2],
                                                &mut k_host[kv_off..kv_off + kv_w * 2],
                                                &v_host[kv_off..kv_off + kv_w * 2],
                                                &mut key_cache_host[kv_base_bytes..kv_end],
                                                &mut val_cache_host[kv_base_bytes..kv_end],
                                                pos0,
                                                1,
                                                n_q,
                                                n_kv,
                                                head_dim,
                                                qk_norm,
                                                q_norm_slice,
                                                k_norm_slice,
                                                pos_enc,
                                                kv_cap,
                                                false,
                                            );
                                            let gate_slice = gate_host
                                                .as_deref()
                                                .map(|g| &g[q_off..q_off + q_w * 2]);
                                            run_gqa_attn_host(
                                                &q_host[q_off..q_off + q_w * 2],
                                                &key_cache_host[kv_base_bytes..kv_end],
                                                &val_cache_host[kv_base_bytes..kv_end],
                                                gate_slice,
                                                &mut attn_host[q_off..q_off + q_w * 2],
                                                pos0,
                                                1,
                                                n_q,
                                                n_kv,
                                                head_dim,
                                                attn_scale,
                                                window.unwrap_or(0),
                                                kv_cap,
                                                false,
                                            );
                                        }
                                        self.rt.upload_bytes(kv_k, &key_cache_host)?;
                                        self.rt.upload_bytes(kv_v, &val_cache_host)?;
                                    }
                                    _ => unreachable!("GqaAttn missing KV cache"),
                                }
                                self.rt.upload_bytes(&mut self.attn_out, &attn_host)?;
                            }
                        }
                    }

                    // O proj + optional post-attn norm + residual add.
                    {
                        let rec = match active_graph.as_mut() {
                            Some(g) => g,
                            None => {
                                active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?))
                            }
                        };
                        self.record_layer_o_proj_and_residual(rec, l, n_toks)?;
                    }
                }
                other => bail!("VulkanDecoderBackend does not support mixer {other:?}"),
            }

            // Optional FFN sublayer (`DenseSwiGlu`, `DenseRelu2`, or `Moe`).
            self.record_layer_ffn(&mut active_graph, l, n_toks)?;
        }

        if compute_logits {
            let rows = if all_rows_logits { n_toks } else { 1 };
            let row_bytes = h * 2;
            let min_align = self.rt.device_info().min_storage_buffer_offset_alignment;
            let norm_input_slice: VulkanBufferSlice<'_> = if !all_rows_logits && n_toks > 1 {
                let last_start = (n_toks - 1) * row_bytes;
                if is_storage_offset_aligned(last_start, min_align) {
                    // Bind the last residual row directly on GPU via `VulkanBufferSlice` without
                    // flushing the active compute graph or copying through host memory.
                    self.residual.slice(last_start as u64, row_bytes as u64)?
                } else {
                    // Fallback when `(n_toks - 1) * hidden * 2` is not aligned to
                    // `minStorageBufferOffsetAlignment`: flush and copy the last row to offset 0.
                    Self::flush_graph(&mut active_graph)?;
                    let last_end = last_start + row_bytes;
                    if self.residual.is_host_visible() && self.sub_out.is_host_visible() {
                        self.sub_out.as_mut_slice()[..row_bytes]
                            .copy_from_slice(&self.residual.as_slice()[last_start..last_end]);
                    } else {
                        let res_host = self.rt.download_bytes(&self.residual, last_end)?;
                        self.rt
                            .upload_bytes(&mut self.sub_out, &res_host[last_start..last_end])?;
                    }
                    self.sub_out.slice(0, row_bytes as u64)?
                }
            } else {
                self.residual.as_slice_full()
            };

            let rec = match active_graph.as_mut() {
                Some(g) => g,
                None => active_graph.insert(GraphRecorder::new(self.rt.begin_graph(false)?)),
            };
            self.record_final_norm_and_lm_head(rec, norm_input_slice, rows, run_argmax)?;
            Self::flush_graph(&mut active_graph)?;

            if matches!(self.lm_head, LinearWeight::Bf16 { .. }) {
                self.finish_bf16_lm_head(rows, run_argmax)?;
            }
        }

        Self::flush_graph(&mut active_graph)?;
        Ok(())
    }
}

impl DecoderBackend for VulkanDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "generic_decoder_vulkan"
    }

    fn device_name(&self) -> String {
        self.rt.device_info().device_name.clone()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        MAX_GENERIC_VULKAN_BATCH
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_chunk_impl(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let count = rows * self.spec.vocab;
        if self.logits_f32.is_host_visible() {
            self.logits_f32.read_f32(count)
        } else {
            let bytes = self.rt.download_bytes(&self.logits_f32, count * 4)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        let bytes = &self.argmax_ids.as_slice()[..rows * 4];
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        let bytes = &self.argmax_ids.as_slice()[..4];
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, VulkanLayerKv::SwaBf16(_)))
            .count();
        (swa_layers, self.swa_slot_bytes)
    }

    fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
        self.kv_caches
            .iter()
            .filter_map(|c| match c {
                VulkanLayerKv::Mamba2State {
                    conv_slot_bytes,
                    ssm_slot_bytes,
                    ..
                } => Some((*conv_slot_bytes, *ssm_slot_bytes)),
                _ => None,
            })
            .collect()
    }

    fn copy_swa_snapshot_to_host(&self, slot: usize, snap: &mut SwaPrefixSnapshot) -> Result<()> {
        let n = self.swa_slot_bytes;
        let mut swa_idx = 0usize;
        let mut mamba_idx = 0usize;
        for cache in &self.kv_caches {
            match cache {
                VulkanLayerKv::SwaBf16(slots_kv) => {
                    let (k, v) = &slots_kv[slot];
                    if let Some(ks) = k.try_as_slice() {
                        snap.swa_k[swa_idx].copy_from_slice(&ks[..n]);
                    } else {
                        let bytes = self.rt.download_bytes(k, n)?;
                        snap.swa_k[swa_idx].copy_from_slice(&bytes);
                    }
                    if let Some(vs) = v.try_as_slice() {
                        snap.swa_v[swa_idx].copy_from_slice(&vs[..n]);
                    } else {
                        let bytes = self.rt.download_bytes(v, n)?;
                        snap.swa_v[swa_idx].copy_from_slice(&bytes);
                    }
                    swa_idx += 1;
                }
                VulkanLayerKv::Mamba2State {
                    slots,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } => {
                    let (conv, ssm) = &slots[slot];
                    let c_bytes = self.rt.download_bytes(conv, *conv_slot_bytes)?;
                    let s_bytes = self.rt.download_bytes(ssm, *ssm_slot_bytes)?;
                    snap.mamba_conv[mamba_idx].copy_from_slice(&c_bytes);
                    snap.mamba_ssm[mamba_idx].copy_from_slice(&s_bytes);
                    mamba_idx += 1;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let n = self.swa_slot_bytes;
        let mut swa_idx = 0usize;
        let mut mamba_idx = 0usize;
        for cache in &mut self.kv_caches {
            match cache {
                VulkanLayerKv::SwaBf16(slots_kv) => {
                    let (k, v) = &mut slots_kv[slot];
                    self.rt.upload_bytes(k, &snap.swa_k[swa_idx][..n])?;
                    self.rt.upload_bytes(v, &snap.swa_v[swa_idx][..n])?;
                    swa_idx += 1;
                }
                VulkanLayerKv::Mamba2State {
                    slots,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } => {
                    let (conv, ssm) = &mut slots[slot];
                    self.rt
                        .upload_bytes(conv, &snap.mamba_conv[mamba_idx][..*conv_slot_bytes])?;
                    self.rt
                        .upload_bytes(ssm, &snap.mamba_ssm[mamba_idx][..*ssm_slot_bytes])?;
                    mamba_idx += 1;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, mem::size_of};

    use siphon_kernels::{
        KernelLaunchMeta, LoweredBackend, TargetArch, canonical_core_programs,
        emit_canonical_rust_param_structs, verify_lowered_source,
    };

    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ScalarClass {
        F32,
        Int32,
    }

    fn classify_rust_scalar(rty: &str) -> ScalarClass {
        match rty {
            "f32" => ScalarClass::F32,
            "u32" | "i32" => ScalarClass::Int32,
            other => {
                panic!("unexpected canonical 32-bit Vulkan push-constant scalar type `{other}`")
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies all 14 canonical Vulkan pipeline layouts and push-constant structs against Laminar KernelAbi and KernelLaunchMeta"
    )]
    fn vulkan_push_constant_structs_match_laminar_kernel_abi_and_launch_meta() {
        use ScalarClass::{F32, Int32};

        let programs = canonical_core_programs();
        let by_name: HashMap<&str, _> = programs.iter().map(|p| (p.name.as_str(), p)).collect();
        let emitted_structs = emit_canonical_rust_param_structs(&programs);

        // Every single Vulkan pipeline compiled by `GenericVulkanPipelines` / `VulkanNvfp4Pipelines`:
        // (canonical kernel name, Rust push-constant struct size, buffer bindings, ordered field types).
        let specs: &[(&str, usize, u32, &[ScalarClass])] = &[
            (
                "laminar_rmsnorm_bf16",
                size_of::<RmsNormPc>(),
                3,
                &[F32, Int32, Int32, Int32],
            ),
            ("laminar_swiglu_bf16", size_of::<ElemPc>(), 3, &[Int32]),
            ("laminar_add_inplace_bf16", size_of::<ElemPc>(), 2, &[Int32]),
            (
                "laminar_gemm_bf16",
                size_of::<GemmBf16Pc>(),
                3,
                &[Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_bf16",
                size_of::<GemvNvfp4Pc>(),
                4,
                &[F32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_bf16",
                size_of::<GemmNvfp4Pc>(),
                4,
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_bf16",
                size_of::<GemmNvfp4Pc>(),
                4,
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                size_of::<GemvGateUpPc>(),
                6,
                &[F32, F32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                size_of::<GemmGateUpPc>(),
                6,
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                size_of::<GemmGateUpPc>(),
                6,
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_lm_head_nvfp4_f32",
                size_of::<LmHeadNvfp4Pc>(),
                4,
                &[F32, F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_argmax_f32",
                size_of::<ArgmaxPc>(),
                2,
                &[Int32, Int32],
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16",
                size_of::<QkNormRopeKvBf16Pc>(),
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16",
                size_of::<GqaAttnBf16Pc>(),
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16_splitk",
                size_of::<GqaAttnBf16SplitkPc>(),
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_splitk_reduce",
                size_of::<GqaAttnSplitkReducePc>(),
                4,
                &[Int32, Int32, Int32, Int32, Int32],
            ),
            ("laminar_relu2_bf16", size_of::<ElemPc>(), 2, &[Int32]),
            (
                "laminar_moe_router_sigmoid_bias_topk",
                size_of::<MoeRouterSigmoidBiasPc>(),
                4,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_w1_relu2",
                size_of::<MoeBf16Pc>(),
                4,
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w1_relu2",
                size_of::<MoeNvfp4Pc>(),
                5,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_down_combine",
                size_of::<MoeBf16Pc>(),
                5,
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w2_combine",
                size_of::<MoeNvfp4Pc>(),
                6,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_mamba2_conv1d_silu",
                size_of::<Mamba2Conv1dPc>(),
                5,
                &[Int32, Int32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_mamba2_ssd_scan",
                size_of::<Mamba2SsdScanPc>(),
                7,
                &[Int32, Int32, Int32, Int32, Int32, Int32, Int32, F32, F32],
            ),
            (
                "laminar_mamba_rmsnorm_gated_bf16",
                size_of::<MambaRmsnormGatedPc>(),
                4,
                &[Int32, Int32, Int32, Int32, Int32, F32],
            ),
        ];

        for &(kernel_name, rust_bytes, expected_bindings, expected_fields) in specs {
            let prog = by_name
                .get(kernel_name)
                .unwrap_or_else(|| panic!("missing `{kernel_name}` in canonical_core_programs()"));
            let abi = prog
                .kernel_abi()
                .unwrap_or_else(|| panic!("`{kernel_name}` missing KernelAbi"));

            assert_eq!(
                rust_bytes,
                abi.rust_param_struct_size_bytes(),
                "Vulkan push-constant struct size drift for `{kernel_name}`"
            );
            let actual_fields: Vec<ScalarClass> = abi
                .scalars()
                .map(|s| classify_rust_scalar(s.rust_type()))
                .collect();
            assert_eq!(
                actual_fields.as_slice(),
                expected_fields,
                "Vulkan push-constant field count/order/type drift for `{kernel_name}`"
            );

            let (vk_bindings, vk_push_bytes) = abi.vulkan_binding_and_push_counts();
            assert_eq!(
                vk_bindings, expected_bindings,
                "Vulkan storage buffer binding count drift for `{kernel_name}`"
            );
            assert_eq!(
                vk_push_bytes as usize, rust_bytes,
                "Vulkan push-constant byte length drift for `{kernel_name}`"
            );

            let meta = KernelLaunchMeta::from_program(prog, TargetArch::VulkanCoopMat)
                .unwrap_or_else(|e| {
                    panic!("Vulkan KernelLaunchMeta failed for `{kernel_name}`: {e:#}")
                });
            assert_eq!(meta.symbol, "main");
            assert_eq!(meta.backend, TargetArch::VulkanCoopMat);
            assert_eq!(meta.num_bindings, expected_bindings);
            assert_eq!(meta.push_constant_bytes as usize, rust_bytes);
            assert_eq!(meta.abi, abi);

            assert!(
                emitted_structs.contains(&format!("for `{kernel_name}` ({expected_bindings} buffer binding(s), {rust_bytes} bytes)")),
                "emit_canonical_rust_param_structs() header mismatch for `{kernel_name}`"
            );
        }
    }

    #[test]
    fn vulkan_storage_offset_alignment_fast_path_checks() {
        // Zero / unconstrained alignment accepts any offset.
        assert!(is_storage_offset_aligned(0, 0));
        assert!(is_storage_offset_aligned(13, 0));
        assert!(is_storage_offset_aligned(13, 1));

        // Standard Vulkan `minStorageBufferOffsetAlignment` (256B on MoltenVK/NVIDIA, 64B on Intel/AMD).
        assert!(is_storage_offset_aligned(0, 256));
        assert!(is_storage_offset_aligned(256, 256));
        assert!(is_storage_offset_aligned(4096, 256)); // e.g. Muse Glimmer hidden=2048 BF16 row
        assert!(is_storage_offset_aligned(8192, 256)); // e.g. Llama 3 / Qwen 3 hidden=4096 BF16 row
        assert!(is_storage_offset_aligned(5120, 256)); // e.g. Gemma 3 hidden=2560 BF16 row
        assert!(!is_storage_offset_aligned(128, 256));
        assert!(!is_storage_offset_aligned(384, 256));
        assert!(is_storage_offset_aligned(128, 64));
        assert!(!is_storage_offset_aligned(96, 64));

        // Multi-slot Global KV cache offsets (`global_base * n_kv * head_dim * 2`):
        // n_kv=2, head_dim=128 -> 512B/token (aligned to 256B for every slot base).
        for base in [1usize, 128, 1024, 4096] {
            assert!(is_storage_offset_aligned(base * 2 * 128 * 2, 256));
        }
        // Unaligned synthetic tiny test model (e.g. hidden=64 -> 128B/row, odd n_toks=2):
        // triggers safe flush+copy fallback when min_align=256.
        assert!(!is_storage_offset_aligned(64 * 2, 256));
        assert!(is_storage_offset_aligned(2 * 64 * 2, 256));
    }

    #[test]
    fn vulkan_push_constant_structs_match_exact_glsl_abi_sizes() {
        assert_eq!(size_of::<RmsNormPc>(), 16);
        assert_eq!(size_of::<ElemPc>(), 4);
        assert_eq!(size_of::<GemmBf16Pc>(), 12);
        assert_eq!(size_of::<GemvNvfp4Pc>(), 12);
        assert_eq!(size_of::<GemmNvfp4Pc>(), 16);
        assert_eq!(size_of::<GemvGateUpPc>(), 16);
        assert_eq!(size_of::<GemmGateUpPc>(), 20);
        assert_eq!(size_of::<LmHeadNvfp4Pc>(), 24);
        assert_eq!(size_of::<ArgmaxPc>(), 8);
        assert_eq!(size_of::<QkNormRopeKvBf16Pc>(), 40);
        assert_eq!(size_of::<GqaAttnBf16Pc>(), 40);

        // Verify byte serialization lengths and exact field order for key structs.
        let rms = RmsNormPc {
            eps: 1e-5,
            dim: 4096,
            rows: 3,
            plus_one: 1,
        }
        .to_le_bytes();
        assert_eq!(rms.len(), 16);
        assert_eq!(f32::from_le_bytes(rms[0..4].try_into().unwrap()), 1e-5);
        assert_eq!(u32::from_le_bytes(rms[4..8].try_into().unwrap()), 4096);
        assert_eq!(u32::from_le_bytes(rms[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(rms[12..16].try_into().unwrap()), 1);

        let lm = LmHeadNvfp4Pc {
            gs2: 0.25,
            out_mul: 1.0,
            softcap: 30.0,
            m: 2,
            vocab: 128_256,
            k: 4096,
        }
        .to_le_bytes();
        assert_eq!(lm.len(), 24);
        assert_eq!(f32::from_le_bytes(lm[8..12].try_into().unwrap()), 30.0);
        assert_eq!(u32::from_le_bytes(lm[16..20].try_into().unwrap()), 128_256);

        let qk = QkNormRopeKvBf16Pc {
            pos0: 7,
            n_toks: 4,
            n_q: 32,
            n_kv: 8,
            head_dim: 128,
            eps: 1e-6,
            rope_theta: 500_000.0,
            use_rope: 1,
            kv_cap: 2080,
            is_ring: 1,
        }
        .to_le_bytes();
        assert_eq!(qk.len(), 40);
        assert_eq!(f32::from_le_bytes(qk[20..24].try_into().unwrap()), 1e-6);
        assert_eq!(
            f32::from_le_bytes(qk[24..28].try_into().unwrap()),
            500_000.0
        );
        assert_eq!(u32::from_le_bytes(qk[36..40].try_into().unwrap()), 1);

        let attn = GqaAttnBf16Pc {
            pos0: 7,
            n_toks: 4,
            n_q: 32,
            n_kv: 8,
            head_dim: 128,
            scale: 0.088_388_35,
            window: 2048,
            kv_cap: 2080,
            is_ring: 1,
            use_gate: 1,
        }
        .to_le_bytes();
        assert_eq!(attn.len(), 40);
        assert_eq!(u32::from_le_bytes(attn[24..28].try_into().unwrap()), 2048);
        assert_eq!(u32::from_le_bytes(attn[36..40].try_into().unwrap()), 1);
    }

    #[test]
    fn vulkan_workgroup_grid_calculations_cover_partial_and_aligned_tiles() {
        assert_eq!(grid_rmsnorm(1), [1, 1, 1]);
        assert_eq!(grid_rmsnorm(17), [17, 1, 1]);
        assert_eq!(grid_elemwise_256(1), [1, 1, 1]);
        assert_eq!(grid_elemwise_256(256), [1, 1, 1]);
        assert_eq!(grid_elemwise_256(257), [2, 1, 1]);
        assert_eq!(grid_gemm_16x16(1, 1), [1, 1, 1]);
        assert_eq!(grid_gemm_16x16(17, 33), [3, 2, 1]);
        assert_eq!(grid_gemv_8(1), [1, 1, 1]);
        assert_eq!(grid_gemv_8(8), [1, 1, 1]);
        assert_eq!(grid_gemv_8(9), [2, 1, 1]);
        assert_eq!(grid_gemm_64x64(64, 128), [2, 1, 1]);
        assert_eq!(grid_gemm_64x64(65, 129), [3, 2, 1]);
        assert_eq!(grid_qk_norm_rope_kv(32, 8, 5), [40, 5, 1]);
        assert_eq!(grid_gqa_attn(32, 5), [32, 5, 1]);
        assert_eq!(grid_argmax(4), [4, 1, 1]);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies canonical Vulkan bundles and post-lowering verifier across Llama 3, Gemma 3, Qwen 3, and Muse Glimmer"
    )]
    fn canonical_vulkan_bundles_verify_cleanly_for_llama3_gemma3_qwen3_and_muse_glimmer() {
        let bf16_models = [
            (
                "llama3",
                r#"{
                    "model_type": "llama",
                    "hidden_size": 4096,
                    "intermediate_size": 14336,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "vocab_size": 128256,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 500000.0
                }"#,
            ),
            (
                "gemma3",
                r#"{
                    "model_type": "gemma3_text",
                    "hidden_size": 2560,
                    "intermediate_size": 10240,
                    "num_hidden_layers": 34,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "vocab_size": 262208,
                    "sliding_window": 1024,
                    "sliding_window_pattern": 6
                }"#,
            ),
            (
                "qwen3",
                r#"{
                    "model_type": "qwen3",
                    "hidden_size": 4096,
                    "intermediate_size": 12288,
                    "num_hidden_layers": 36,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 151936
                }"#,
            ),
        ];

        for (label, json) in bf16_models {
            let spec = DecoderArchSpec::from_hf_config_str(json)
                .unwrap_or_else(|e| panic!("parse {label}: {e}"));
            let bundle = canonical_bundle_spec_for_generic_decoder_with_options(
                &spec,
                false,
                true,
                CanonicalKvPrecision::Bf16,
                true,
                false,
                false,
                false,
            );
            let shaders = emit_canonical_decoder_vulkan_shaders(&bundle)
                .unwrap_or_else(|e| panic!("emit Vulkan shaders for {label}: {e}"));
            assert_eq!(
                shaders.len(),
                12,
                "{label} BF16+SplitK expected 12 Vulkan shaders"
            );

            let names: Vec<&str> = shaders.iter().map(|(n, _)| n.as_str()).collect();
            for required in [
                "laminar_rmsnorm_bf16",
                "laminar_swiglu_bf16",
                "laminar_relu2_bf16",
                "laminar_add_inplace_bf16",
                "laminar_gemm_bf16",
                "laminar_qk_norm_rope_kv_append_bf16",
                "laminar_gqa_attn_bf16",
                "laminar_gqa_attn_bf16_splitk",
                "laminar_gqa_attn_splitk_reduce",
                "laminar_argmax_f32",
            ] {
                assert!(
                    names.contains(&required),
                    "{label} BF16 Vulkan bundle missing `{required}`"
                );
            }
            let legacy_prefix = ["m", "g_"].concat();
            for (name, src) in &shaders {
                assert!(
                    !name.starts_with(&legacy_prefix),
                    "unexpected legacy name `{name}`"
                );
                assert!(
                    !src.contains(&legacy_prefix),
                    "shader `{name}` leaked legacy `{legacy_prefix}` symbol"
                );
                assert!(
                    src.contains("#version 460"),
                    "shader `{name}` missing `#version 460`"
                );
                let report = verify_lowered_source(LoweredBackend::Vulkan, name, src);
                assert!(
                    report.passed,
                    "{label} BF16 Vulkan shader `{name}` failed post-lowering verification: {:?}",
                    report.hazards
                );
            }
        }

        // NVFP4 Muse Glimmer canonical Vulkan bundle with Split-K (20 kernels).
        let mg_spec = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#)
            .expect("parse muse_glimmer");
        let mg_bundle = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg_spec,
            true,
            false,
            CanonicalKvPrecision::Bf16,
            true,
            false,
            false,
            false,
        );
        let mg_shaders = emit_canonical_decoder_vulkan_shaders(&mg_bundle)
            .expect("emit Vulkan shaders for muse_glimmer NVFP4");
        assert_eq!(
            mg_shaders.len(),
            20,
            "Muse Glimmer NVFP4+SplitK expected 20 Vulkan shaders"
        );
        let mg_names: Vec<&str> = mg_shaders.iter().map(|(n, _)| n.as_str()).collect();
        for required in [
            "laminar_rmsnorm_bf16",
            "laminar_swiglu_bf16",
            "laminar_add_inplace_bf16",
            "laminar_gemv_nvfp4_bf16",
            "laminar_gemm_nvfp4_bf16",
            "laminar_gemm_nvfp4_prefill_bf16",
            "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
            "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
            "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
            "laminar_lm_head_nvfp4_f32",
            "laminar_argmax_f32",
            "laminar_qk_norm_rope_kv_append_bf16",
            "laminar_gqa_attn_bf16",
        ] {
            assert!(
                mg_names.contains(&required),
                "Muse Glimmer NVFP4 Vulkan bundle missing `{required}`"
            );
        }
        let legacy_prefix = ["m", "g_"].concat();
        for (name, src) in &mg_shaders {
            assert!(
                !name.starts_with(&legacy_prefix),
                "unexpected legacy name `{name}`"
            );
            assert!(
                !src.contains(&legacy_prefix),
                "shader `{name}` leaked legacy `{legacy_prefix}` symbol"
            );
            let report = verify_lowered_source(LoweredBackend::Vulkan, name, src);
            assert!(
                report.passed,
                "Muse Glimmer NVFP4 Vulkan shader `{name}` failed post-lowering verification: {:?}",
                report.hazards
            );
        }
    }

    #[test]
    fn decode_graph_key_invalidates_on_slot_kv_cap_splits_and_logits_mode_changes() {
        let base = DecodeGraphKey {
            slot: 0,
            global_base: 0,
            global_kv_cap: 2048,
            n_splits: 1,
            compute_logits: true,
            all_rows_logits: false,
            run_argmax: true,
        };
        assert_eq!(base, base);
        assert_ne!(base, DecodeGraphKey { slot: 1, ..base });
        assert_ne!(
            base,
            DecodeGraphKey {
                global_base: 512,
                ..base
            }
        );
        assert_ne!(
            base,
            DecodeGraphKey {
                global_kv_cap: 4096,
                ..base
            }
        );
        assert_ne!(
            base,
            DecodeGraphKey {
                n_splits: 8,
                ..base
            }
        );
        assert_ne!(
            base,
            DecodeGraphKey {
                n_splits: 16,
                ..base
            }
        );
        assert_eq!(bucketed_vulkan_attn_splits(0), 1);
        assert_eq!(bucketed_vulkan_attn_splits(127), 1);
        assert_eq!(bucketed_vulkan_attn_splits(128), 8);
        assert_eq!(bucketed_vulkan_attn_splits(1023), 8);
        assert_eq!(bucketed_vulkan_attn_splits(1024), 16);
        assert_eq!(bucketed_vulkan_attn_splits(4096), 16);
        assert_ne!(
            base,
            DecodeGraphKey {
                compute_logits: false,
                ..base
            }
        );
        assert_ne!(
            base,
            DecodeGraphKey {
                all_rows_logits: true,
                ..base
            }
        );
        assert_ne!(
            base,
            DecodeGraphKey {
                run_argmax: false,
                ..base
            }
        );
    }
}
