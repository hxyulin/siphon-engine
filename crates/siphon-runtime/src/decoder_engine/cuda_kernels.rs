//! Compiled canonical CUDA kernel handles and low-level NVFP4 / W4A4 / W4A8 launchers
//! backing [`super::cuda::CudaDriver`].

use std::{collections::BTreeSet, sync::Arc};

use anyhow::{Context as _, Result};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig,
};
use siphon::MAX_ATTN_PART_SLOTS;
use siphon_kernels::{CanonicalBundleSpec, CanonicalWeightPrecision};

use crate::{gpu::KernelArgs as CudaKernelArgs, linear_weights::Nvfp4Linear};

use super::driver::KernelId;

// ============================================================================
// Compiled Canonical CUDA Kernel Tables
// ============================================================================

pub(super) struct Nvfp4CudaKernels {
    pub(super) gemv_nvfp4: CudaFunction,
    pub(super) gemv_nvfp4_qkvg: CudaFunction,
    pub(super) gemv_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) lm_head_nvfp4: CudaFunction,
}

pub(super) struct W4a4CudaKernels {
    pub(super) quant_act_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) lm_head_nvfp4_w4a4: CudaFunction,
}

pub(super) struct W4a8CudaKernels {
    pub(super) quant_act_fp8_e4m3: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_gate_up_swiglu: CudaFunction,
}

pub(super) struct DflashCudaKernels {
    pub(super) gemm_bf16_small_n: CudaFunction,
    pub(super) dflash_conv_apply: CudaFunction,
    pub(super) dflash_attn_bf16: CudaFunction,
    pub(super) dflash_topk_vocab: CudaFunction,
    pub(super) sample_topkp_dflash: CudaFunction,
}

pub(super) struct GenericCudaKernels {
    _module: Arc<CudaModule>,
    rmsnorm_bf16: CudaFunction,
    post_norm_add_rmsnorm: CudaFunction,
    embed_nvfp4: Option<CudaFunction>,
    pub(super) nvfp4: Option<Nvfp4CudaKernels>,
    pub(super) w4a4: Option<W4a4CudaKernels>,
    pub(super) w4a8: Option<W4a8CudaKernels>,
    pub(super) gemm_bf16: Option<CudaFunction>,
    rope_kv_bf16: Option<CudaFunction>,
    rope_kv_bf16_batched: Option<CudaFunction>,
    weighted_qk_norm_rope_kv_bf16_batched: Option<CudaFunction>,
    qk_norm_rope_kv_bf16: Option<CudaFunction>,
    qk_norm_kv_nvfp4: Option<CudaFunction>,
    dflash_qk_norm_rope_kv: Option<CudaFunction>,
    gqa_attn_bf16: Option<CudaFunction>,
    gqa_attn_nvfp4_splitk: Option<CudaFunction>,
    gqa_attn_splitk_reduce: Option<CudaFunction>,
    qk_norm_rope_kv_bf16_batched: Option<CudaFunction>,
    qk_norm_kv_nvfp4_batched: Option<CudaFunction>,
    gqa_attn_bf16_batched: Option<CudaFunction>,
    gqa_attn_nvfp4_splitk_batched: Option<CudaFunction>,
    swiglu_bf16: CudaFunction,
    relu2_bf16: CudaFunction,
    add_inplace_bf16: CudaFunction,
    argmax_f32: CudaFunction,
    router_gemm_bf16_f32: Option<CudaFunction>,
    moe_router_sigmoid_bias: Option<CudaFunction>,
    moe_router_group_topk: Option<CudaFunction>,
    moe_bf16_w1_relu2: Option<CudaFunction>,
    moe_nvfp4_w1_relu2: Option<CudaFunction>,
    moe_bf16_down_combine: Option<CudaFunction>,
    moe_nvfp4_w2_combine: Option<CudaFunction>,
    mamba2_conv1d_silu: Option<CudaFunction>,
    mamba2_ssd_scan: Option<CudaFunction>,
    mamba_rmsnorm_gated: Option<CudaFunction>,
    ihc_pre_mix_bf16: Option<CudaFunction>,
    ihc_post_inject_bf16: Option<CudaFunction>,
    compressed_indexer_key_pool_f32: Option<CudaFunction>,
    compressed_indexer_group_score_f32: Option<CudaFunction>,
    attn_sigmoid_gate_bf16: Option<CudaFunction>,
    gemm_fp8_b128_bf16: Option<CudaFunction>,
    gemm_int4_g128_bf16: Option<CudaFunction>,
    bmm_strided_bf16: Option<CudaFunction>,
    moe_int4_g128_gate_up_swiglu_bf16: Option<CudaFunction>,
    moe_int4_g128_down_combine_bf16: Option<CudaFunction>,
    dfly_mtp_fusion_bf16: Option<CudaFunction>,
    dfly_mtp_slot_add_bf16: Option<CudaFunction>,
    dfly_build_draft_idx_i32: Option<CudaFunction>,
    dfly_lc_add_argmax_conf_bf16: Option<CudaFunction>,
    dfly_lc_embed_norm_concat_bf16: Option<CudaFunction>,
    dfly_slot_scale_residual_bf16: Option<CudaFunction>,
    mla_sparse_kv_share_attn_sink_bf16: Option<CudaFunction>,
    mla_kv_rope_prep_bf16: Option<CudaFunction>,
    mla_swa_topk_i32: Option<CudaFunction>,
    indexer_tok_k_append_f32: Option<CudaFunction>,
    compressed_indexer_key_pool_rope_f32: Option<CudaFunction>,
    compressed_indexer_q_rope_f32: Option<CudaFunction>,
    compressed_indexer_select_topk_i32: Option<CudaFunction>,
    compressed_indexer_expand_groups_i32: Option<CudaFunction>,
    engram_gated_residual_bf16: Option<CudaFunction>,
    ihc_post_inject_pre_mix_bf16: Option<CudaFunction>,
    moe_csr_group_u32: Option<CudaFunction>,
    moe_int4_g128_gate_up_swiglu_csr_bf16: Option<CudaFunction>,
    moe_int4_g128_down_csr_bf16: Option<CudaFunction>,
    moe_weighted_combine_bf16: Option<CudaFunction>,
    pub(super) dflash: Option<DflashCudaKernels>,
}

impl GenericCudaKernels {
    /// Loads the selected canonical CUDA kernels of `bundle_spec`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads all selected canonical CUDA kernels for the model bundle"
    )]
    pub(super) fn load(module: Arc<CudaModule>, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA kernel `{name}`"))
        };
        let opt = |name: &str| -> Result<Option<CudaFunction>> {
            if selected.contains(name) {
                Ok(Some(f(name)?))
            } else {
                Ok(None)
            }
        };
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_w4a4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A4);
        let has_w4a8 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A8);
        let nvfp4 = if has_nvfp4 {
            Some(Nvfp4CudaKernels {
                gemv_nvfp4: f("laminar_gemv_nvfp4_bf16")?,
                gemv_nvfp4_qkvg: f("laminar_gemv_nvfp4_qkvg_bf16")?,
                gemv_nvfp4_gate_up_swiglu: f("laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4: f("laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_qkvg: f("laminar_gemm_nvfp4_qkvg_bf16")?,
                gemm_nvfp4_gate_up_swiglu: f("laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill: f("laminar_gemm_nvfp4_prefill_bf16")?,
                gemm_nvfp4_prefill_qkvg: f("laminar_gemm_nvfp4_prefill_qkvg_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4: f("laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let w4a4 = if has_w4a4 {
            Some(W4a4CudaKernels {
                quant_act_nvfp4: f("laminar_quant_act_nvfp4")?,
                gemm_nvfp4_w4a4: f("laminar_gemm_nvfp4_w4a4_bf16")?,
                gemm_nvfp4_w4a4_qkvg: f("laminar_gemm_nvfp4_w4a4_qkvg_bf16")?,
                gemm_nvfp4_w4a4_gate_up_swiglu: f("laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_w4a4_prefill: f("laminar_gemm_nvfp4_w4a4_prefill_bf16")?,
                gemm_nvfp4_w4a4_prefill_qkvg: f("laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a4_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4_w4a4: f("laminar_lm_head_nvfp4_w4a4_f32")?,
            })
        } else {
            None
        };
        let w4a8 = if has_w4a8 {
            Some(W4a8CudaKernels {
                quant_act_fp8_e4m3: f("laminar_quant_act_fp8_e4m3")?,
                gemm_nvfp4_w4a8_prefill: f("laminar_gemm_nvfp4_w4a8_prefill_bf16")?,
                gemm_nvfp4_w4a8_prefill_qkvg: f("laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a8_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
                )?,
            })
        } else {
            None
        };
        let dflash = if bundle_spec.include_dflash {
            Some(DflashCudaKernels {
                gemm_bf16_small_n: f("laminar_gemm_bf16_small_n")?,
                dflash_conv_apply: f("laminar_dflash_conv_apply")?,
                dflash_attn_bf16: f("laminar_dflash_attn_bf16")?,
                dflash_topk_vocab: f("laminar_dflash_topk_vocab")?,
                sample_topkp_dflash: f("laminar_sample_topkp_dflash_f32")?,
            })
        } else {
            None
        };
        Ok(Self {
            rmsnorm_bf16: f("laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: f("laminar_post_norm_add_rmsnorm_bf16")?,
            embed_nvfp4: opt("laminar_embed_nvfp4_bf16")?,
            nvfp4,
            w4a4,
            w4a8,
            gemm_bf16: opt("laminar_gemm_bf16")?,
            rope_kv_bf16: opt("laminar_rope_kv_append_bf16")?,
            rope_kv_bf16_batched: opt("laminar_rope_kv_append_bf16_batched")?,
            weighted_qk_norm_rope_kv_bf16_batched: opt(
                "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
            )?,
            qk_norm_rope_kv_bf16: opt("laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: opt("laminar_qk_norm_kv_append_nvfp4")?,
            dflash_qk_norm_rope_kv: opt("laminar_dflash_qk_norm_rope_kv_append")?,
            gqa_attn_bf16: opt("laminar_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: opt("laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: opt("laminar_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: opt("laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: opt("laminar_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: opt("laminar_gqa_attn_bf16_batched")?,
            gqa_attn_nvfp4_splitk_batched: opt("laminar_gqa_attn_nvfp4_splitk_batched")?,
            swiglu_bf16: f("laminar_swiglu_bf16")?,
            relu2_bf16: f("laminar_relu2_bf16")?,
            add_inplace_bf16: f("laminar_add_inplace_bf16")?,
            argmax_f32: f("laminar_argmax_f32")?,
            router_gemm_bf16_f32: opt("laminar_moe_router_gemm_bf16_f32")?,
            moe_router_sigmoid_bias: opt("laminar_moe_router_sigmoid_bias_topk")?,
            moe_router_group_topk: opt("laminar_moe_router_group_topk")?,
            moe_bf16_w1_relu2: opt("laminar_moe_bf16_w1_relu2")?,
            moe_nvfp4_w1_relu2: opt("laminar_moe_nvfp4_w1_relu2")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            moe_nvfp4_w2_combine: opt("laminar_moe_nvfp4_w2_combine")?,
            mamba2_conv1d_silu: opt("laminar_mamba2_conv1d_silu")?,
            mamba2_ssd_scan: opt("laminar_mamba2_ssd_scan")?,
            mamba_rmsnorm_gated: opt("laminar_mamba_rmsnorm_gated_bf16")?,
            ihc_pre_mix_bf16: opt("laminar_ihc_pre_mix_bf16")?,
            ihc_post_inject_bf16: opt("laminar_ihc_post_inject_bf16")?,
            compressed_indexer_key_pool_f32: opt("laminar_compressed_indexer_key_pool_f32")?,
            compressed_indexer_group_score_f32: opt("laminar_compressed_indexer_group_score_f32")?,
            attn_sigmoid_gate_bf16: opt("laminar_attn_sigmoid_gate_bf16")?,
            gemm_fp8_b128_bf16: opt("laminar_gemm_fp8_b128_bf16")?,
            gemm_int4_g128_bf16: opt("laminar_gemm_int4_g128_bf16")?,
            bmm_strided_bf16: opt("laminar_bmm_strided_bf16")?,
            moe_int4_g128_gate_up_swiglu_bf16: opt("laminar_moe_int4_g128_gate_up_swiglu_bf16")?,
            moe_int4_g128_down_combine_bf16: opt("laminar_moe_int4_g128_down_combine_bf16")?,
            dfly_mtp_fusion_bf16: opt("laminar_dfly_mtp_fusion_bf16")?,
            dfly_mtp_slot_add_bf16: opt("laminar_dfly_mtp_slot_add_bf16")?,
            dfly_build_draft_idx_i32: opt("laminar_dfly_build_draft_idx_i32")?,
            dfly_lc_add_argmax_conf_bf16: opt("laminar_dfly_lc_add_argmax_conf_bf16")?,
            dfly_lc_embed_norm_concat_bf16: opt("laminar_dfly_lc_embed_norm_concat_bf16")?,
            dfly_slot_scale_residual_bf16: opt("laminar_dfly_slot_scale_residual_bf16")?,
            mla_sparse_kv_share_attn_sink_bf16: opt("laminar_mla_sparse_kv_share_attn_sink_bf16")?,
            mla_kv_rope_prep_bf16: opt("laminar_mla_kv_rope_prep_bf16")?,
            mla_swa_topk_i32: opt("laminar_mla_swa_topk_i32")?,
            indexer_tok_k_append_f32: opt("laminar_indexer_tok_k_append_f32")?,
            compressed_indexer_key_pool_rope_f32: opt(
                "laminar_compressed_indexer_key_pool_rope_f32",
            )?,
            compressed_indexer_q_rope_f32: opt("laminar_compressed_indexer_q_rope_f32")?,
            compressed_indexer_select_topk_i32: opt("laminar_compressed_indexer_select_topk_i32")?,
            compressed_indexer_expand_groups_i32: opt(
                "laminar_compressed_indexer_expand_groups_i32",
            )?,
            engram_gated_residual_bf16: opt("laminar_engram_gated_residual_bf16")?,
            ihc_post_inject_pre_mix_bf16: opt("laminar_ihc_post_inject_pre_mix_bf16")?,
            moe_csr_group_u32: opt("laminar_moe_csr_group_u32")?,
            moe_int4_g128_gate_up_swiglu_csr_bf16: opt(
                "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
            )?,
            moe_int4_g128_down_csr_bf16: opt("laminar_moe_int4_g128_down_csr_bf16")?,
            moe_weighted_combine_bf16: opt("laminar_moe_weighted_combine_bf16")?,
            dflash,
            _module: module,
        })
    }

    pub(super) fn resolve(&self, id: KernelId) -> Option<&CudaFunction> {
        match id {
            KernelId::RmsNormBf16 => Some(&self.rmsnorm_bf16),
            KernelId::PostNormAddRmsNormBf16 => Some(&self.post_norm_add_rmsnorm),
            KernelId::AddInplaceBf16 => Some(&self.add_inplace_bf16),
            KernelId::SwigluBf16 => Some(&self.swiglu_bf16),
            KernelId::Relu2Bf16 => Some(&self.relu2_bf16),
            KernelId::ArgmaxF32 => Some(&self.argmax_f32),
            KernelId::EmbedNvfp4Bf16 => self.embed_nvfp4.as_ref(),
            KernelId::RopeKvBf16 => self.rope_kv_bf16.as_ref(),
            KernelId::RopeKvBf16Batched => self.rope_kv_bf16_batched.as_ref(),
            KernelId::WeightedQkNormRopeKvBf16Batched => {
                self.weighted_qk_norm_rope_kv_bf16_batched.as_ref()
            }
            KernelId::QkNormRopeKvBf16 => self.qk_norm_rope_kv_bf16.as_ref(),
            KernelId::QkNormKvNvfp4 => self.qk_norm_kv_nvfp4.as_ref(),
            KernelId::DflashQkNormRopeKv => self.dflash_qk_norm_rope_kv.as_ref(),
            KernelId::GqaAttnBf16 => self.gqa_attn_bf16.as_ref(),
            KernelId::GqaAttnNvfp4Splitk => self.gqa_attn_nvfp4_splitk.as_ref(),
            KernelId::GqaAttnSplitkReduce => self.gqa_attn_splitk_reduce.as_ref(),
            KernelId::QkNormRopeKvBf16Batched => self.qk_norm_rope_kv_bf16_batched.as_ref(),
            KernelId::QkNormKvNvfp4Batched => self.qk_norm_kv_nvfp4_batched.as_ref(),
            KernelId::GqaAttnBf16Batched => self.gqa_attn_bf16_batched.as_ref(),
            KernelId::GqaAttnNvfp4SplitkBatched => self.gqa_attn_nvfp4_splitk_batched.as_ref(),
            KernelId::MoeRouterGemmBf16F32 => self.router_gemm_bf16_f32.as_ref(),
            KernelId::MoeRouterSigmoidBiasTopk => self.moe_router_sigmoid_bias.as_ref(),
            KernelId::MoeRouterGroupTopk => self.moe_router_group_topk.as_ref(),
            KernelId::MoeBf16W1Relu2 => self.moe_bf16_w1_relu2.as_ref(),
            KernelId::MoeNvfp4W1Relu2 => self.moe_nvfp4_w1_relu2.as_ref(),
            KernelId::MoeBf16DownCombine => self.moe_bf16_down_combine.as_ref(),
            KernelId::MoeNvfp4W2Combine => self.moe_nvfp4_w2_combine.as_ref(),
            KernelId::Mamba2Conv1dSilu => self.mamba2_conv1d_silu.as_ref(),
            KernelId::Mamba2SsdScan => self.mamba2_ssd_scan.as_ref(),
            KernelId::MambaRmsnormGatedBf16 => self.mamba_rmsnorm_gated.as_ref(),
            KernelId::DflashConvApply => self.dflash.as_ref().map(|d| &d.dflash_conv_apply),
            KernelId::DflashAttnBf16 => self.dflash.as_ref().map(|d| &d.dflash_attn_bf16),
            KernelId::DflashTopkVocab => self.dflash.as_ref().map(|d| &d.dflash_topk_vocab),
            KernelId::SampleTopkpDflashF32 => self.dflash.as_ref().map(|d| &d.sample_topkp_dflash),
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
            KernelId::GqaAttnBf16Splitk
            | KernelId::GqaAttnBf16BatchedSplitk
            | KernelId::MoeRouterSoftmaxTopk
            | KernelId::DflashPackTaps
            | KernelId::DflashSelectorScore => None,
        }
    }
}

// ============================================================================
// Low-Level CUDA NVFP4 / W4A4 / W4A8 Kernel Launchers
// ============================================================================

pub(super) const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if seq_end <= 512 {
        return 1;
    }
    let max_fit = (MAX_ATTN_PART_SLOTS / n_toks) as u32;
    let max_fit = if max_fit == 0 {
        1
    } else if max_fit > 64 {
        64
    } else {
        max_fit
    };
    let desired = if n_toks >= 128 {
        if seq_end >= 32_768 { 2 } else { 1 }
    } else if seq_end <= 2048 {
        4
    } else if seq_end <= 8192 {
        8
    } else if seq_end <= 32_768 {
        16
    } else if seq_end <= 131_072 {
        32
    } else {
        64
    };
    if desired < max_fit { desired } else { max_fit }
}

pub(super) const fn lcfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

pub(super) fn launch_nvfp4_linear(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut args = CudaKernelArgs::default();
    if m == 1 {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemv_nvfp4,
                lcfg(((w.out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemm_nvfp4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way Q/K/V/Gate ABI")]
pub(super) fn launch_nvfp4_qkvg_gemv(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(8) * 2 + n_kv.div_ceil(8) * 2;
    let mut a = CudaKernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemv_nvfp4_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &nvfp4.gemv_nvfp4_qkvg,
            lcfg((total_blks, 1, 1), (128, 1, 1)),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused 4-way W4A16 Q/K/V/Gate ABI"
)]
pub(super) fn launch_nvfp4_qkvg(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q * 2 + n_kv * 2).div_ceil(16);
    let mut a = CudaKernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 3-way W4A16 Q/K/V ABI")]
pub(super) fn launch_nvfp4_qkv(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q + n_kv * 2).div_ceil(16);
    let mut a = CudaKernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yq)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wq.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16`; grid covers only `[0..n_q + 2*n_kv)`.
    unsafe {
        a.launch(
            stream,
            &nvfp4.gemm_nvfp4_qkvg,
            lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
        )
    }
}

pub(super) fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemv_nvfp4_gate_up_swiglu,
                lcfg(((w_gate.out_dim as u32).div_ceil(4), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(64),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(16),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_quant_act_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x)
        .arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(m as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_quant_act_nvfp4`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a4_linear(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill,
                lcfg(
                    (
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way W4A4 Q/K/V/Gate ABI")]
pub(super) fn launch_nvfp4_w4a4_qkvg(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(32) * 2 + n_kv.div_ceil(32) * 2;
    let mut a = CudaKernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(128) * 2 + n_kv.div_ceil(128) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(128), 1), (256, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (128, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused W4A4 gate+up+SwiGLU ABI")]
pub(super) fn launch_nvfp4_w4a4_gate_up_swiglu(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w_gate.w_u8.device_ptr(stream).0)
        .arg(w_gate.sc_u8.device_ptr(stream).0)
        .arg(w_up.w_u8.device_ptr(stream).0)
        .arg(w_up.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w_gate.gs2)
        .arg(w_up.gs2)
        .arg(m as u32)
        .arg(w_gate.out_dim as u32)
        .arg(w_gate.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(32),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

pub(super) fn launch_quant_act_fp8_e4m3(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_fp8: u64,
    x_scale: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x).arg(x_fp8).arg(x_scale).arg(m as u32).arg(k as u32);
    // SAFETY: matches `laminar_quant_act_fp8_e4m3`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

pub(super) fn launch_nvfp4_w4a8_prefill_linear(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_bf16`.
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill,
            lcfg(
                (
                    (w.out_dim as u32).div_ceil(128),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a8_prefill_qkvg(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(wq.out_dim as u32)
        .arg(wk.out_dim as u32)
        .arg(wq.in_dim as u32);
    let gx = (wq.out_dim as u32).div_ceil(128) * 2 + (wk.out_dim as u32).div_ceil(128) * 2;
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill_qkvg,
            lcfg((gx, (m as u32).div_ceil(128), 1), (256, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a8_prefill_gate_up_swiglu(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = CudaKernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(w_gate.w_u8.device_ptr(stream).0)
        .arg(w_gate.sc_u8.device_ptr(stream).0)
        .arg(w_up.w_u8.device_ptr(stream).0)
        .arg(w_up.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w_gate.gs2)
        .arg(w_up.gs2)
        .arg(m as u32)
        .arg(w_gate.out_dim as u32)
        .arg(w_gate.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16`.
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill_gate_up_swiglu,
            lcfg(
                (
                    (w_gate.out_dim as u32).div_ceil(64),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}
