//! Cross-platform Vulkan 1.3 [`DeviceDriver`] adapter for [`super::unified::LaminarDecoderBackend`].
//!
//! All layer orchestration, KV/Mamba-2 cache management, and LM-head / argmax readback live in
//! [`super::unified`] and [`super::unified_layers`]. This file implements only the thin Vulkan
//! hardware driver (`VulkanDriver`):
//! - Canonical GLSL 4.60 -> SPIR-V 1.3 pipeline compilation (`GenericVulkanPipelines`),
//! - Command-buffer batching via `GraphRecorder` (`VulkanGraphBuilder`),
//! - Persistent `M=1` `CachedDecodeGraph` with automatic in-place `pos0` push-constant patching,
//! - `DEVICE_LOCAL` + `HOST_VISIBLE` staging buffer management,
//! - NVFP4 (`GEMV` / `GEMM` / `Prefill` / fused `gate+up+SwiGLU`) and BF16 linear fast paths.

use std::{collections::HashMap, path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::vulkan::{
    VulkanBuffer, VulkanBufferSlice, VulkanGraph, VulkanGraphBuilder, VulkanPipeline, VulkanRuntime,
};
use siphon::arch_spec::TpShard;
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalMoeKind, CanonicalWeightPrecision,
    emit_canonical_decoder_vulkan_shaders,
};

use super::{
    DEFAULT_DECODER_PREFILL_CHUNK, DecoderLoadOptions, GenericDecoderEngine,
    common::bucketed_attn_splits_16,
    driver::{
        BufSlice, DecodeGraphKey, DeviceDriver, DriverCaps, GraphMode, KernelArgs, KernelId,
        LinearCtx, MAX_KERNEL_SCALARS,
    },
    unified::{LaminarDecoderBackend, load_stage_checkpoint},
};
use crate::{
    linear_weights::{LinearWeight, Nvfp4Linear},
    weight_loader::DeviceAllocator,
};

/// Maximum concurrent request slots supported by [`VulkanDecoderBackend`].
pub const MAX_GENERIC_VULKAN_BATCH: usize = 16;

/// Maximum `head_dim` supported by canonical Vulkan `laminar_gqa_attn_bf16` (`shared float s_q[256]`).
const MAX_VULKAN_GPU_ATTN_HEAD_DIM: usize = 256;

/// Maximum Split-K partitions for Vulkan `M=1` decode attention.
const MAX_VULKAN_ATTN_SPLITS: u32 = 16;

/// Thin [`DeviceAllocator`] backed by `VulkanRuntime` (`DEVICE_LOCAL` allocations).
struct VulkanAllocator<'a>(&'a VulkanRuntime);

impl DeviceAllocator for VulkanAllocator<'_> {
    type Buf = VulkanBuffer;

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.0.alloc_device_local_buffer(bytes.max(16))
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        let mut buf = self.0.alloc_device_local_buffer(bytes.len().max(16))?;
        if !bytes.is_empty() {
            self.0.upload_bytes(&mut buf, bytes)?;
        }
        Ok(buf)
    }
}

// ============================================================================
// Compiled Canonical Vulkan Pipelines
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
    rope_kv_bf16: Option<VulkanPipeline>,
    qk_norm_rope_kv_bf16: VulkanPipeline,
    dflash_qk_norm_rope_kv: Option<VulkanPipeline>,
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
    ihc_pre_mix_bf16: Option<VulkanPipeline>,
    ihc_post_inject_bf16: Option<VulkanPipeline>,
    compressed_indexer_key_pool_f32: Option<VulkanPipeline>,
    compressed_indexer_group_score_f32: Option<VulkanPipeline>,
    attn_sigmoid_gate_bf16: Option<VulkanPipeline>,
    gemm_fp8_b128_bf16: Option<VulkanPipeline>,
    gemm_int4_g128_bf16: Option<VulkanPipeline>,
    bmm_strided_bf16: Option<VulkanPipeline>,
    moe_int4_g128_gate_up_swiglu_bf16: Option<VulkanPipeline>,
    moe_int4_g128_down_combine_bf16: Option<VulkanPipeline>,
    dfly_mtp_fusion_bf16: Option<VulkanPipeline>,
    dfly_mtp_slot_add_bf16: Option<VulkanPipeline>,
    dfly_build_draft_idx_i32: Option<VulkanPipeline>,
    dfly_lc_add_argmax_conf_bf16: Option<VulkanPipeline>,
    dfly_lc_embed_norm_concat_bf16: Option<VulkanPipeline>,
    dfly_slot_scale_residual_bf16: Option<VulkanPipeline>,
    mla_sparse_kv_share_attn_sink_bf16: Option<VulkanPipeline>,
    mla_kv_rope_prep_bf16: Option<VulkanPipeline>,
    mla_swa_topk_i32: Option<VulkanPipeline>,
    indexer_tok_k_append_f32: Option<VulkanPipeline>,
    compressed_indexer_key_pool_rope_f32: Option<VulkanPipeline>,
    compressed_indexer_q_rope_f32: Option<VulkanPipeline>,
    compressed_indexer_select_topk_i32: Option<VulkanPipeline>,
    compressed_indexer_expand_groups_i32: Option<VulkanPipeline>,
    engram_gated_residual_bf16: Option<VulkanPipeline>,
    ihc_post_inject_pre_mix_bf16: Option<VulkanPipeline>,
    moe_csr_group_u32: Option<VulkanPipeline>,
    moe_int4_g128_gate_up_swiglu_csr_bf16: Option<VulkanPipeline>,
    moe_int4_g128_down_csr_bf16: Option<VulkanPipeline>,
    moe_weighted_combine_bf16: Option<VulkanPipeline>,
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
    #[expect(
        clippy::too_many_lines,
        reason = "compiles all canonical and frontier Vulkan compute pipelines for a bundle spec"
    )]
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
            Some(compile_named(
                rt,
                &shaders,
                "laminar_moe_router_gemm_bf16_f32",
                3,
                12,
            )?)
        } else {
            None
        };

        Ok(Self {
            rmsnorm_bf16: compile_named(rt, &shaders, "laminar_rmsnorm_bf16", 3, 16)?,
            nvfp4,
            gemm_bf16,
            rope_kv_bf16: compile_opt(rt, &shaders, "laminar_rope_kv_append_bf16", 5, 32)?,
            qk_norm_rope_kv_bf16: compile_named(
                rt,
                &shaders,
                "laminar_qk_norm_rope_kv_append_bf16",
                5,
                40,
            )?,
            dflash_qk_norm_rope_kv: compile_opt(
                rt,
                &shaders,
                "laminar_dflash_qk_norm_rope_kv_append",
                7,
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
            ihc_pre_mix_bf16: compile_opt(rt, &shaders, "laminar_ihc_pre_mix_bf16", 6, 24)?,
            ihc_post_inject_bf16: compile_opt(rt, &shaders, "laminar_ihc_post_inject_bf16", 3, 12)?,
            compressed_indexer_key_pool_f32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_key_pool_f32",
                6,
                16,
            )?,
            compressed_indexer_group_score_f32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_group_score_f32",
                4,
                20,
            )?,
            attn_sigmoid_gate_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_attn_sigmoid_gate_bf16",
                3,
                4,
            )?,
            gemm_fp8_b128_bf16: compile_opt(rt, &shaders, "laminar_gemm_fp8_b128_bf16", 4, 12)?,
            gemm_int4_g128_bf16: compile_opt(rt, &shaders, "laminar_gemm_int4_g128_bf16", 4, 12)?,
            bmm_strided_bf16: compile_opt(rt, &shaders, "laminar_bmm_strided_bf16", 3, 24)?,
            moe_int4_g128_gate_up_swiglu_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_moe_int4_g128_gate_up_swiglu_bf16",
                5,
                24,
            )?,
            moe_int4_g128_down_combine_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_moe_int4_g128_down_combine_bf16",
                6,
                20,
            )?,
            dfly_mtp_fusion_bf16: compile_opt(rt, &shaders, "laminar_dfly_mtp_fusion_bf16", 7, 20)?,
            dfly_mtp_slot_add_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_dfly_mtp_slot_add_bf16",
                4,
                12,
            )?,
            dfly_build_draft_idx_i32: compile_opt(
                rt,
                &shaders,
                "laminar_dfly_build_draft_idx_i32",
                2,
                28,
            )?,
            dfly_lc_add_argmax_conf_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_dfly_lc_add_argmax_conf_bf16",
                6,
                24,
            )?,
            dfly_lc_embed_norm_concat_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_dfly_lc_embed_norm_concat_bf16",
                5,
                16,
            )?,
            dfly_slot_scale_residual_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_dfly_slot_scale_residual_bf16",
                7,
                16,
            )?,
            mla_sparse_kv_share_attn_sink_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_mla_sparse_kv_share_attn_sink_bf16",
                5,
                36,
            )?,
            mla_kv_rope_prep_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_mla_kv_rope_prep_bf16",
                5,
                36,
            )?,
            mla_swa_topk_i32: compile_opt(rt, &shaders, "laminar_mla_swa_topk_i32", 1, 16)?,
            indexer_tok_k_append_f32: compile_opt(
                rt,
                &shaders,
                "laminar_indexer_tok_k_append_f32",
                2,
                12,
            )?,
            compressed_indexer_key_pool_rope_f32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_key_pool_rope_f32",
                6,
                40,
            )?,
            compressed_indexer_q_rope_f32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_q_rope_f32",
                4,
                28,
            )?,
            compressed_indexer_select_topk_i32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_select_topk_i32",
                2,
                20,
            )?,
            compressed_indexer_expand_groups_i32: compile_opt(
                rt,
                &shaders,
                "laminar_compressed_indexer_expand_groups_i32",
                2,
                20,
            )?,
            engram_gated_residual_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_engram_gated_residual_bf16",
                10,
                16,
            )?,
            ihc_post_inject_pre_mix_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_ihc_post_inject_pre_mix_bf16",
                8,
                24,
            )?,
            moe_csr_group_u32: compile_opt(rt, &shaders, "laminar_moe_csr_group_u32", 5, 8)?,
            moe_int4_g128_gate_up_swiglu_csr_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
                8,
                24,
            )?,
            moe_int4_g128_down_csr_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_moe_int4_g128_down_csr_bf16",
                8,
                20,
            )?,
            moe_weighted_combine_bf16: compile_opt(
                rt,
                &shaders,
                "laminar_moe_weighted_combine_bf16",
                4,
                16,
            )?,
        })
    }

    fn resolve(&self, id: KernelId) -> Option<&VulkanPipeline> {
        match id {
            KernelId::RmsNormBf16 => Some(&self.rmsnorm_bf16),
            KernelId::AddInplaceBf16 => Some(&self.add_inplace_bf16),
            KernelId::SwigluBf16 => Some(&self.swiglu_bf16),
            KernelId::Relu2Bf16 => Some(&self.relu2_bf16),
            KernelId::ArgmaxF32 => Some(&self.argmax_f32),
            KernelId::RopeKvBf16 => self.rope_kv_bf16.as_ref(),
            KernelId::QkNormRopeKvBf16 => Some(&self.qk_norm_rope_kv_bf16),
            KernelId::DflashQkNormRopeKv => self.dflash_qk_norm_rope_kv.as_ref(),
            KernelId::GqaAttnBf16 => Some(&self.gqa_attn_bf16),
            KernelId::GqaAttnBf16Splitk => Some(&self.gqa_attn_bf16_splitk),
            KernelId::GqaAttnSplitkReduce => Some(&self.gqa_attn_splitk_reduce),
            KernelId::MoeRouterGemmBf16F32 => self.router_gemm_bf16_f32.as_ref(),
            KernelId::MoeRouterSigmoidBiasTopk => self.moe_router_sigmoid_bias.as_ref(),
            KernelId::MoeBf16W1Relu2 => self.moe_bf16_w1_relu2.as_ref(),
            KernelId::MoeNvfp4W1Relu2 => self.moe_nvfp4_w1_relu2.as_ref(),
            KernelId::MoeBf16DownCombine => self.moe_bf16_down_combine.as_ref(),
            KernelId::MoeNvfp4W2Combine => self.moe_nvfp4_w2_combine.as_ref(),
            KernelId::Mamba2Conv1dSilu => self.mamba2_conv1d_silu.as_ref(),
            KernelId::Mamba2SsdScan => self.mamba2_ssd_scan.as_ref(),
            KernelId::MambaRmsnormGatedBf16 => self.mamba_rmsnorm_gated.as_ref(),
            KernelId::IhcPreMixBf16 => self.ihc_pre_mix_bf16.as_ref(),
            KernelId::IhcPostInjectBf16 => self.ihc_post_inject_bf16.as_ref(),
            KernelId::CompressedIndexerKeyPoolF32 => self.compressed_indexer_key_pool_f32.as_ref(),
            KernelId::CompressedIndexerGroupScoreF32 => {
                self.compressed_indexer_group_score_f32.as_ref()
            }
            KernelId::AttnSigmoidGateBf16 => self.attn_sigmoid_gate_bf16.as_ref(),
            KernelId::GemmFp8B128Bf16 => self.gemm_fp8_b128_bf16.as_ref(),
            KernelId::GemmInt4G128Bf16 => self.gemm_int4_g128_bf16.as_ref(),
            KernelId::BmmStridedBf16 => self.bmm_strided_bf16.as_ref(),
            KernelId::MoeInt4G128GateUpSwigluBf16 => {
                self.moe_int4_g128_gate_up_swiglu_bf16.as_ref()
            }
            KernelId::MoeInt4G128DownCombineBf16 => self.moe_int4_g128_down_combine_bf16.as_ref(),
            KernelId::DflyMtpFusionBf16 => self.dfly_mtp_fusion_bf16.as_ref(),
            KernelId::DflyMtpSlotAddBf16 => self.dfly_mtp_slot_add_bf16.as_ref(),
            KernelId::DflyBuildDraftIdxI32 => self.dfly_build_draft_idx_i32.as_ref(),
            KernelId::DflyLcAddArgmaxConfBf16 => self.dfly_lc_add_argmax_conf_bf16.as_ref(),
            KernelId::DflyLcEmbedNormConcatBf16 => self.dfly_lc_embed_norm_concat_bf16.as_ref(),
            KernelId::DflySlotScaleResidualBf16 => self.dfly_slot_scale_residual_bf16.as_ref(),
            KernelId::MlaSparseKvShareAttnSinkBf16 => {
                self.mla_sparse_kv_share_attn_sink_bf16.as_ref()
            }
            KernelId::MlaKvRopePrepBf16 => self.mla_kv_rope_prep_bf16.as_ref(),
            KernelId::MlaSwaTopkI32 => self.mla_swa_topk_i32.as_ref(),
            KernelId::IndexerTokKAppendF32 => self.indexer_tok_k_append_f32.as_ref(),
            KernelId::CompressedIndexerKeyPoolRopeF32 => {
                self.compressed_indexer_key_pool_rope_f32.as_ref()
            }
            KernelId::CompressedIndexerQRopeF32 => self.compressed_indexer_q_rope_f32.as_ref(),
            KernelId::CompressedIndexerSelectTopkI32 => {
                self.compressed_indexer_select_topk_i32.as_ref()
            }
            KernelId::CompressedIndexerExpandGroupsI32 => {
                self.compressed_indexer_expand_groups_i32.as_ref()
            }
            KernelId::EngramGatedResidualBf16 => self.engram_gated_residual_bf16.as_ref(),
            KernelId::IhcPostInjectPreMixBf16 => self.ihc_post_inject_pre_mix_bf16.as_ref(),
            KernelId::MoeCsrGroupU32 => self.moe_csr_group_u32.as_ref(),
            KernelId::MoeInt4G128GateUpSwigluCsrBf16 => {
                self.moe_int4_g128_gate_up_swiglu_csr_bf16.as_ref()
            }
            KernelId::MoeInt4G128DownCsrBf16 => self.moe_int4_g128_down_csr_bf16.as_ref(),
            KernelId::MoeWeightedCombineBf16 => self.moe_weighted_combine_bf16.as_ref(),
            _ => None,
        }
    }
}

// ============================================================================
// Persistent Decode Graph & Recorder
// ============================================================================

/// Step index and push-constant template for any `pos0`-dependent dispatch recorded inside a
/// persistent `M=1` [`VulkanGraph`] (`pos0: u32` is always word 0, bytes `0..4`).
struct PosPatchedStep {
    step_idx: usize,
    pc_bytes: Vec<u8>,
}

struct CachedDecodeGraph {
    key: DecodeGraphKey,
    graph: VulkanGraph,
    pos_steps: Vec<PosPatchedStep>,
    last_pos0: usize,
}

struct GraphRecorder {
    gb: VulkanGraphBuilder,
    steps: usize,
    capturing_pos0: Option<usize>,
    pos_steps: Vec<PosPatchedStep>,
}

impl GraphRecorder {
    const fn new(gb: VulkanGraphBuilder, capturing_pos0: Option<usize>) -> Self {
        Self {
            gb,
            steps: 0,
            capturing_pos0,
            pos_steps: Vec::new(),
        }
    }

    fn add_dispatch_slices(
        &mut self,
        pipeline: &VulkanPipeline,
        slices: &[VulkanBufferSlice<'_>],
        push_constants: &[u8],
        workgroups: [u32; 3],
        barrier_after: bool,
        record_pos0_patch: bool,
    ) -> Result<()> {
        let idx = self.steps;
        self.gb
            .add_dispatch_slices(pipeline, slices, push_constants, workgroups, barrier_after)?;
        if record_pos0_patch && self.capturing_pos0.is_some() {
            self.pos_steps.push(PosPatchedStep {
                step_idx: idx,
                pc_bytes: push_constants.to_vec(),
            });
        }
        self.steps += 1;
        Ok(())
    }

    fn build(self) -> Result<(VulkanGraph, Vec<PosPatchedStep>)> {
        let expected = self.steps;
        let graph = self.gb.build()?;
        ensure!(
            graph.dispatch_count() == expected,
            "VulkanGraph dispatch count ({}) != recorded step count ({expected})",
            graph.dispatch_count()
        );
        Ok((graph, self.pos_steps))
    }
}

// ============================================================================
// VulkanDriver
// ============================================================================

/// Thin Vulkan 1.3 [`DeviceDriver`] managing pipelines, command-buffer batching, and persistent
/// `M=1` push-constant-patched decode graphs.
pub struct VulkanDriver {
    // Declared FIRST so persistent graphs drop before pipelines/runtime/buffers.
    cached_decode_graph: Option<CachedDecodeGraph>,
    active_graph: Option<GraphRecorder>,
    rt: VulkanRuntime,
    pipes: GenericVulkanPipelines,
    /// Persistent host-visible staging buffer for fast DMA uploads into `DEVICE_LOCAL` buffers.
    staging: Option<VulkanBuffer>,
}

impl VulkanDriver {
    fn flush_active_graph(&mut self) -> Result<()> {
        if let Some(rec) = self.active_graph.take() {
            let (graph, _) = rec.build()?;
            graph.replay()?;
        }
        Ok(())
    }

    fn buf_to_vk_slice(s: BufSlice<'_, VulkanBuffer>) -> Result<VulkanBufferSlice<'_>> {
        if s.offset == 0 && s.len.is_none() {
            Ok(s.buf.as_slice_full())
        } else {
            s.buf.slice(s.offset as u64, s.resolved_len() as u64)
        }
    }
}

impl DeviceDriver for VulkanDriver {
    type Buf = VulkanBuffer;
    type VisionSpan = ();

    fn caps(&self) -> DriverCaps {
        DriverCaps {
            backend_name: "generic-vulkan",
            max_batch_limit: MAX_GENERIC_VULKAN_BATCH,
            default_prefill_chunk: DEFAULT_DECODER_PREFILL_CHUNK,
            per_slot_kv: true,
            min_storage_offset_align: self.rt.device_info().min_storage_buffer_offset_alignment,
            allow_gpu_nvfp4_embed: false,
            allow_nvfp4_kv: false,
            allow_none_global_nope_qk: false,
            max_gpu_attn_head_dim: MAX_VULKAN_GPU_ATTN_HEAD_DIM,
            gpu_attn_exact_128: false,
            gpu_weighted_qk_norm: true,
            max_attn_splits: MAX_VULKAN_ATTN_SPLITS,
            graph_mode: GraphMode::SingleSlotPatchedPos,
            max_graph_batch: 1,
            dflash_attn_grid_nq: false,
            dflash_attn_block: 128,
            dflash_gpu_selector: false,
            dflash_deferred_pack: false,
            supports_mistral5: false,
            supports_lora: false,
            min_scratch_bytes: 16,
            supports_fused_nvfp4_residual_add: false,
            require_device_zero: true,
        }
    }

    fn device_name(&self) -> String {
        self.rt.device_info().device_name.clone()
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.rt.alloc_device_local_buffer(bytes.max(16))
    }

    fn alloc_host_visible_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.rt.alloc_buffer(bytes.max(16))
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        let mut buf = self.rt.alloc_device_local_buffer(bytes.len().max(16))?;
        if !bytes.is_empty() {
            self.rt.upload_bytes(&mut buf, bytes)?;
        }
        Ok(buf)
    }

    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()> {
        self.flush_active_graph()?;
        if src.is_empty() {
            return Ok(());
        }
        if dst.is_host_visible() {
            let end = dst_offset
                .checked_add(src.len())
                .context("Vulkan copy_htod offset overflow")?;
            dst.as_mut_slice()[dst_offset..end].copy_from_slice(src);
            return Ok(());
        }
        if let Some(ref mut staging) = self.staging
            && src.len() <= staging.byte_len()
        {
            staging.as_mut_slice()[..src.len()].copy_from_slice(src);
            return self.rt.copy_buffer_range_sync(
                staging,
                0,
                dst,
                dst_offset as u64,
                src.len() as u64,
            );
        }
        self.rt.upload_bytes_at(dst, dst_offset, src)
    }

    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.flush_active_graph()?;
        self.copy_dtoh_sync(src, src_offset, dst)
    }

    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if src.is_host_visible() {
            let end = src_offset
                .checked_add(dst.len())
                .context("Vulkan copy_dtoh_sync offset overflow")?;
            dst.copy_from_slice(&src.as_slice()[src_offset..end]);
            return Ok(());
        }
        let bytes = self.rt.download_bytes_at(src, src_offset, dst.len())?;
        dst.copy_from_slice(&bytes);
        Ok(())
    }

    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        self.flush_active_graph()?;
        self.rt
            .copy_buffer_range_sync(src, src_offset as u64, dst, dst_offset as u64, bytes as u64)
    }

    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()> {
        self.flush_active_graph()?;
        if bytes == 0 {
            return Ok(());
        }
        if dst.is_host_visible() {
            let end = offset
                .checked_add(bytes)
                .context("Vulkan zero_range offset overflow")?;
            dst.as_mut_slice()[offset..end].fill(0);
            return Ok(());
        }
        let zeros = vec![0u8; bytes];
        self.copy_htod(&zeros, dst, offset)
    }

    fn sync(&mut self) -> Result<()> {
        self.flush_active_graph()
    }

    fn flush_pending_work(&mut self) -> Result<()> {
        self.flush_active_graph()
    }

    fn has_kernel(&self, id: KernelId) -> bool {
        self.pipes.resolve(id).is_some()
    }

    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        _block: [u32; 3],
        _shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()> {
        let mut slices = Vec::with_capacity(args.num_bufs());
        for b in args.bufs() {
            slices.push(Self::buf_to_vk_slice(b)?);
        }
        let mut scalar_buf = [0u8; MAX_KERNEL_SCALARS * 4];
        let pc = args.pack_scalar_bytes(&mut scalar_buf);
        let record_pos0 = matches!(
            id,
            KernelId::RopeKvBf16
                | KernelId::QkNormRopeKvBf16
                | KernelId::DflashQkNormRopeKv
                | KernelId::GqaAttnBf16
                | KernelId::GqaAttnBf16Splitk
        );
        if self.active_graph.is_none() {
            self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(false)?, None));
        }
        let pipe = self
            .pipes
            .resolve(id)
            .with_context(|| format!("missing compiled Vulkan pipeline `{}`", id.name()))?;
        let rec = self.active_graph.as_mut().expect("active_graph present");
        rec.add_dispatch_slices(pipe, &slices, pc, grid, true, record_pos0)
    }

    fn choose_attn_splits(&self, eff_kv: usize, rows: usize) -> u32 {
        if rows == 1 {
            bucketed_attn_splits_16(eff_kv.saturating_sub(1)).min(MAX_VULKAN_ATTN_SPLITS)
        } else {
            1
        }
    }

    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        match w {
            LinearWeight::Nvfp4(nv) => self.linear_nvfp4(x, nv, y, m, false, ctx),
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                self.gemm_bf16(x, BufSlice::full(buf), y, m, *out_dim, *in_dim)?;
                Ok(false)
            }
            LinearWeight::Fp8B128 {
                q,
                s,
                out_dim,
                in_dim,
            } => self.linear_fp8_b128(x, q, s, y, m, *out_dim, *in_dim),
            LinearWeight::Int4G128 {
                w_packed,
                scales,
                out_dim,
                in_dim,
            } => self.linear_int4_g128(x, w_packed, scales, y, m, *out_dim, *in_dim),
            other => bail!(
                "VulkanDecoderBackend currently executes NVFP4, BF16, FP8-B128, and INT4-G128 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        let sx = Self::buf_to_vk_slice(x)?;
        let sy = Self::buf_to_vk_slice(y)?;
        let slices = [sx, w.w_u8.as_slice_full(), w.sc_u8.as_slice_full(), sy];
        if self.active_graph.is_none() {
            self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(false)?, None));
        }
        let nv = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 Vulkan pipelines compiled")?;
        let rec = self.active_graph.as_mut().expect("active_graph present");
        if m == 1 {
            let mut pc = [0u8; 12];
            pc[0..4].copy_from_slice(&w.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&(w.out_dim as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(w.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemv_nvfp4,
                &slices,
                &pc,
                [(w.out_dim as u32).div_ceil(8), 1, 1],
                true,
                false,
            )?;
        } else if m >= 64 {
            let mut pc = [0u8; 16];
            pc[0..4].copy_from_slice(&w.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&(m as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(w.out_dim as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(w.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemm_nvfp4_prefill,
                &slices,
                &pc,
                [(w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
                true,
                false,
            )?;
        } else {
            let mut pc = [0u8; 16];
            pc[0..4].copy_from_slice(&w.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&(m as u32).to_le_bytes());
            pc[8..12].copy_from_slice(&(w.out_dim as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(w.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemm_nvfp4,
                &slices,
                &pc,
                [(w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                true,
                false,
            )?;
        }
        Ok(false)
    }

    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        if self.pipes.nvfp4.is_none() {
            return Ok(false);
        }
        let sx = Self::buf_to_vk_slice(x)?;
        let sy = Self::buf_to_vk_slice(out)?;
        let slices = [
            sx,
            w_gate.w_u8.as_slice_full(),
            w_gate.sc_u8.as_slice_full(),
            w_up.w_u8.as_slice_full(),
            w_up.sc_u8.as_slice_full(),
            sy,
        ];
        if self.active_graph.is_none() {
            self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(false)?, None));
        }
        let nv = self.pipes.nvfp4.as_ref().expect("nvfp4 present");
        let rec = self.active_graph.as_mut().expect("active_graph present");
        if m == 1 {
            let mut pc = [0u8; 16];
            pc[0..4].copy_from_slice(&w_gate.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&w_up.gs2.to_le_bytes());
            pc[8..12].copy_from_slice(&(w_gate.out_dim as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(w_gate.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemv_nvfp4_gate_up_swiglu,
                &slices,
                &pc,
                [(w_gate.out_dim as u32).div_ceil(8), 1, 1],
                true,
                false,
            )?;
        } else if m >= 64 {
            let mut pc = [0u8; 20];
            pc[0..4].copy_from_slice(&w_gate.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&w_up.gs2.to_le_bytes());
            pc[8..12].copy_from_slice(&(m as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(w_gate.out_dim as u32).to_le_bytes());
            pc[16..20].copy_from_slice(&(w_gate.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemm_nvfp4_prefill_gate_up_swiglu,
                &slices,
                &pc,
                [
                    (w_gate.out_dim as u32).div_ceil(64),
                    (m as u32).div_ceil(64),
                    1,
                ],
                true,
                false,
            )?;
        } else {
            let mut pc = [0u8; 20];
            pc[0..4].copy_from_slice(&w_gate.gs2.to_le_bytes());
            pc[4..8].copy_from_slice(&w_up.gs2.to_le_bytes());
            pc[8..12].copy_from_slice(&(m as u32).to_le_bytes());
            pc[12..16].copy_from_slice(&(w_gate.out_dim as u32).to_le_bytes());
            pc[16..20].copy_from_slice(&(w_gate.in_dim as u32).to_le_bytes());
            rec.add_dispatch_slices(
                &nv.gemm_nvfp4_gate_up_swiglu,
                &slices,
                &pc,
                [
                    (w_gate.out_dim as u32).div_ceil(16),
                    (m as u32).div_ceil(16),
                    1,
                ],
                true,
                false,
            )?;
        }
        Ok(true)
    }

    fn lm_head_nvfp4_f32(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        logits_f32: BufSlice<'_, Self::Buf>,
        m: usize,
        vocab: usize,
        hidden: usize,
        out_mul: f32,
        softcap: f32,
        _ctx: LinearCtx,
    ) -> Result<()> {
        let sx = Self::buf_to_vk_slice(x)?;
        let sy = Self::buf_to_vk_slice(logits_f32)?;
        let slices = [sx, w.w_u8.as_slice_full(), w.sc_u8.as_slice_full(), sy];
        let mut pc = [0u8; 24];
        pc[0..4].copy_from_slice(&w.gs2.to_le_bytes());
        pc[4..8].copy_from_slice(&out_mul.to_le_bytes());
        pc[8..12].copy_from_slice(&softcap.to_le_bytes());
        pc[12..16].copy_from_slice(&(m as u32).to_le_bytes());
        pc[16..20].copy_from_slice(&(vocab as u32).to_le_bytes());
        pc[20..24].copy_from_slice(&(hidden as u32).to_le_bytes());
        if self.active_graph.is_none() {
            self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(false)?, None));
        }
        let nv = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 Vulkan pipelines compiled for lm_head")?;
        let rec = self.active_graph.as_mut().expect("active_graph present");
        rec.add_dispatch_slices(
            &nv.lm_head_nvfp4,
            &slices,
            &pc,
            [(vocab as u32).div_ceil(8), m as u32, 1],
            true,
            false,
        )
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16_small_n(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.gemm_bf16(x, w, y, m, n, k)
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let sx = Self::buf_to_vk_slice(x)?;
        let sw = Self::buf_to_vk_slice(w)?;
        let sy = Self::buf_to_vk_slice(y)?;
        let mut pc = [0u8; 12];
        pc[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        pc[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        pc[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        if self.active_graph.is_none() {
            self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(false)?, None));
        }
        let pipe = self
            .pipes
            .gemm_bf16
            .as_ref()
            .context("BF16 Vulkan GEMM pipeline compiled")?;
        let rec = self.active_graph.as_mut().expect("active_graph present");
        rec.add_dispatch_slices(
            pipe,
            &[sx, sw, sy],
            &pc,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            true,
            false,
        )
    }

    fn run_or_capture_decode_graph<F>(
        &mut self,
        key: DecodeGraphKey,
        pos0: usize,
        record: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        if let Some(ref mut cached) = self.cached_decode_graph
            && cached.key == key
        {
            if cached.last_pos0 != pos0 {
                let pos_bytes = (pos0 as u32).to_le_bytes();
                for ps in &mut cached.pos_steps {
                    ps.pc_bytes[0..4].copy_from_slice(&pos_bytes);
                    cached
                        .graph
                        .update_push_constants(ps.step_idx, &ps.pc_bytes)?;
                }
                cached.last_pos0 = pos0;
            }
            return cached.graph.replay_mut();
        }
        self.flush_active_graph()?;
        self.cached_decode_graph = None;
        self.active_graph = Some(GraphRecorder::new(self.rt.begin_graph(true)?, Some(pos0)));
        if let Err(e) = record(self) {
            self.active_graph = None;
            return Err(e);
        }
        let rec = self
            .active_graph
            .take()
            .context("decode graph capture missing active recorder")?;
        let (mut graph, pos_steps) = rec.build()?;
        graph.replay_mut()?;
        self.cached_decode_graph = Some(CachedDecodeGraph {
            key,
            graph,
            pos_steps,
            last_pos0: pos0,
        });
        Ok(())
    }
}

/// Live cross-platform Vulkan 1.3 compute backend for [`GenericDecoderEngine`].
pub type VulkanDecoderBackend = LaminarDecoderBackend<VulkanDriver>;

/// Complete cross-platform Vulkan 1.3 runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericVulkanDecoderModel = GenericDecoderEngine<VulkanDecoderBackend>;

impl GenericVulkanDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`), allocates KV caches, and
    /// constructs a ready-to-run [`GenericVulkanDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json` and loads a Vulkan decoder according to `opts`.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_VULKAN_BATCH);
        let backend = VulkanDecoderBackend::load_with_options(model_dir.as_ref(), opts)?;
        let cap = backend.capacity();
        let max_chunk = backend.max_chunk();
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl VulkanDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto a Vulkan 1.3 compute device driven by `config.json`.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint (or pipeline stage) onto a Vulkan 1.3 compute device
    /// according to `opts`.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let rt = VulkanRuntime::new().context("initializing Vulkan 1.3 compute runtime")?;
        ensure!(
            rt.device_info().supports_16bit_storage,
            "Vulkan device lacks required 16-bit storage extension (GL_EXT_shader_16bit_storage)"
        );
        let alloc = VulkanAllocator(&rt);
        let loaded = load_stage_checkpoint(
            model_dir,
            opts,
            &alloc,
            TpShard::NONE,
            false,
            false,
            false,
            false,
            true,
            "VulkanDecoderBackend",
            &[],
        )?;
        let pipes = GenericVulkanPipelines::compile(&rt, &loaded.bundle_spec)?;
        let hidden_bytes =
            super::common::resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, 64, false)
                * loaded.spec.hidden
                * 2;
        let probe = rt.alloc_device_local_buffer(16)?;
        let staging = if probe.is_host_visible() {
            None
        } else {
            Some(rt.alloc_buffer(hidden_bytes.max(16))?)
        };
        ensure!(
            opts.dflash_dir.is_none(),
            "VulkanDecoderBackend does not yet support DFlash-2 speculative drafting"
        );
        let driver = VulkanDriver {
            cached_decode_graph: None,
            active_graph: None,
            rt,
            pipes,
            staging,
        };
        Self::assemble(driver, loaded, opts, t0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use siphon::DecoderArchSpec;
    use siphon_kernels::{
        CanonicalKvPrecision, KernelLaunchMeta, LoweredBackend, TargetArch,
        canonical_bundle_spec_for_generic_decoder_with_options, canonical_core_programs,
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
        reason = "verifies ABI parity across all canonical Vulkan push-constant layouts"
    )]
    fn vulkan_kernel_abi_matches_unified_kernel_args_layout() {
        use ScalarClass::{F32, Int32};

        let programs = canonical_core_programs();
        let by_name: HashMap<&str, _> = programs.iter().map(|p| (p.name.as_str(), p)).collect();
        let emitted_structs = emit_canonical_rust_param_structs(&programs);

        let specs: &[(&str, usize, u32, &[ScalarClass])] = &[
            ("laminar_rmsnorm_bf16", 16, 3, &[F32, Int32, Int32, Int32]),
            ("laminar_swiglu_bf16", 4, 3, &[Int32]),
            ("laminar_add_inplace_bf16", 4, 2, &[Int32]),
            ("laminar_gemm_bf16", 12, 3, &[Int32, Int32, Int32]),
            ("laminar_gemv_nvfp4_bf16", 12, 4, &[F32, Int32, Int32]),
            (
                "laminar_gemm_nvfp4_bf16",
                16,
                4,
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_bf16",
                16,
                4,
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                16,
                6,
                &[F32, F32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                20,
                6,
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                20,
                6,
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_lm_head_nvfp4_f32",
                24,
                4,
                &[F32, F32, F32, Int32, Int32, Int32],
            ),
            ("laminar_argmax_f32", 8, 2, &[Int32, Int32]),
            (
                "laminar_rope_kv_append_bf16",
                32,
                5,
                &[Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32],
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16",
                40,
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                40,
                7,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16",
                40,
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16_splitk",
                40,
                5,
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_splitk_reduce",
                20,
                4,
                &[Int32, Int32, Int32, Int32, Int32],
            ),
            ("laminar_relu2_bf16", 4, 2, &[Int32]),
            (
                "laminar_moe_router_sigmoid_bias_topk",
                20,
                4,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_w1_relu2",
                16,
                4,
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w1_relu2",
                20,
                5,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_down_combine",
                16,
                5,
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w2_combine",
                20,
                6,
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_mamba2_conv1d_silu",
                24,
                5,
                &[Int32, Int32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_mamba2_ssd_scan",
                36,
                7,
                &[Int32, Int32, Int32, Int32, Int32, Int32, Int32, F32, F32],
            ),
            (
                "laminar_mamba_rmsnorm_gated_bf16",
                24,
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

            assert_eq!(rust_bytes, abi.rust_param_struct_size_bytes());
            let actual_fields: Vec<ScalarClass> = abi
                .scalars()
                .map(|s| classify_rust_scalar(s.rust_type()))
                .collect();
            assert_eq!(actual_fields.as_slice(), expected_fields);
            let (vk_bindings, vk_push_bytes) = abi.vulkan_binding_and_push_counts();
            assert_eq!(vk_bindings, expected_bindings);
            assert_eq!(vk_push_bytes as usize, rust_bytes);

            let meta = KernelLaunchMeta::from_program(prog, TargetArch::VulkanCoopMat)
                .unwrap_or_else(|e| {
                    panic!("Vulkan KernelLaunchMeta failed for `{kernel_name}`: {e:#}")
                });
            assert_eq!(meta.symbol, "main");
            assert_eq!(meta.num_bindings, expected_bindings);
            assert_eq!(meta.push_constant_bytes as usize, rust_bytes);
            assert!(emitted_structs.contains(&format!(
                "for `{kernel_name}` ({expected_bindings} buffer binding(s), {rust_bytes} bytes)"
            )));
        }
    }

    #[test]
    fn vulkan_storage_offset_alignment_fast_path_checks() {
        let check = |offset: usize, min_align: u64| {
            let caps = DriverCaps {
                backend_name: "generic-vulkan",
                max_batch_limit: MAX_GENERIC_VULKAN_BATCH,
                default_prefill_chunk: DEFAULT_DECODER_PREFILL_CHUNK,
                per_slot_kv: true,
                min_storage_offset_align: min_align,
                allow_gpu_nvfp4_embed: false,
                allow_nvfp4_kv: false,
                allow_none_global_nope_qk: false,
                max_gpu_attn_head_dim: MAX_VULKAN_GPU_ATTN_HEAD_DIM,
                gpu_attn_exact_128: false,
                gpu_weighted_qk_norm: false,
                max_attn_splits: MAX_VULKAN_ATTN_SPLITS,
                graph_mode: GraphMode::SingleSlotPatchedPos,
                max_graph_batch: 1,
                dflash_attn_grid_nq: false,
                dflash_attn_block: 128,
                dflash_gpu_selector: false,
                dflash_deferred_pack: false,
                supports_mistral5: false,
                supports_lora: false,
                min_scratch_bytes: 16,
                supports_fused_nvfp4_residual_add: false,
                require_device_zero: true,
            };
            caps.is_storage_offset_aligned(offset)
        };
        assert!(check(0, 0));
        assert!(check(13, 0));
        assert!(check(13, 1));
        assert!(check(0, 256));
        assert!(check(256, 256));
        assert!(check(4096, 256));
        assert!(!check(128, 256));
        assert!(check(128, 64));
        assert!(!check(96, 64));
    }

    #[test]
    fn canonical_vulkan_bundles_verify_cleanly_for_llama3_gemma3_qwen3_and_muse_glimmer() {
        let bf16_models = [
            (
                "llama3",
                r#"{"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"rms_norm_eps":1e-5,"rope_theta":500000.0}"#,
            ),
            (
                "gemma3",
                r#"{"model_type":"gemma3_text","hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":262208,"sliding_window":1024,"sliding_window_pattern":6}"#,
            ),
            (
                "qwen3",
                r#"{"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936}"#,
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
            assert_eq!(shaders.len(), 13, "{label} shader count");
            for (name, src) in &shaders {
                let report = verify_lowered_source(LoweredBackend::Vulkan, name, src);
                assert!(
                    report.passed,
                    "{label} BF16 Vulkan shader `{name}` failed verification: {:?}",
                    report.hazards
                );
            }
        }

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
        assert_eq!(mg_shaders.len(), 20);
        for (name, src) in &mg_shaders {
            let report = verify_lowered_source(LoweredBackend::Vulkan, name, src);
            assert!(
                report.passed,
                "Muse Glimmer NVFP4 Vulkan shader `{name}` failed verification: {:?}",
                report.hazards
            );
        }
    }

    #[test]
    fn decode_graph_key_invalidates_on_slot_kv_cap_splits_and_logits_mode_changes() {
        let base = DecodeGraphKey {
            batch: 1,
            single_slot_kv: true,
            first_slot: 0,
            global_base: 0,
            global_kv_cap: 2048,
            n_splits_global: 1,
            capture_taps: false,
            compute_logits: true,
            run_argmax: true,
        };
        assert_eq!(base, base);
        assert_ne!(
            base,
            DecodeGraphKey {
                first_slot: 1,
                ..base
            }
        );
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
                n_splits_global: 8,
                ..base
            }
        );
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
                run_argmax: false,
                ..base
            }
        );
        assert_eq!(bucketed_attn_splits_16(0), 1);
        assert_eq!(bucketed_attn_splits_16(127), 1);
        assert_eq!(bucketed_attn_splits_16(128), 8);
        assert_eq!(bucketed_attn_splits_16(1023), 8);
        assert_eq!(bucketed_attn_splits_16(1024), 16);
    }
}
