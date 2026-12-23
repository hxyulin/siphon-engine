//! Canonical cross-platform kernel catalogs and model-driven kernel synthesis.
//!
//! Maps `(EngineTarget, ModelKernelProfile)` onto the minimal set of [`KernelUnit`]s required
//! for that engine and model checkpoint:
//! - CUDA `ModelKernelProfile::All`: exact 32 translation units used by `siphon-runtime` AOT builds.
//! - CUDA `ModelKernelProfile::Qwen4` / `Inkling2`: selective subset skipping unused model suites.
//! - Metal: pure declarative `qwen4_metal.lam` / `metal_decode.lam` suites or model-synthesized
//!   kernels compiled into `.metallib`.
//! - Vulkan & CPU: pure declarative GLSL 4.60 / C++20 SIMD kernels synthesized directly for the
//!   model's `config.json`.

use anyhow::{Context as _, ensure};
use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CanonicalAttentionKind, CanonicalBundleSpec, CanonicalKvPrecision,
    CanonicalMoeKind, CanonicalWeightPrecision, EpilogueOp, KernelBuilder, KernelProgram,
    MISTRAL5_KERNEL_NAMES, QuantEncoding, STDLIB_CUDA_MODULES, TargetArch, embedded_program,
    emit_canonical_decoder_cuda_source, emit_canonical_decoder_metal_source, emit_metal_bundle,
    mistral5_suite_programs, select_canonical_decoder_programs,
};
use siphon::{
    DecoderArchSpec, FfnSpec, KvCacheEncSpec, MixerSpec, MoeActivation, RouterKind, SpeculatorSpec,
};

use crate::{
    profile::{GenericDenseProfile, Inkling2Profile, ModelKernelProfile, Qwen4ExpertKind},
    target::{EngineBackend, EngineTarget},
};

/// All 26 HINT4L and HINT4XL kernels emitted from Laminar `stdlib/hint4_kernels.lam` and
/// `stdlib/int8_kernels.lam`.
pub const HINT4_KERNELS: &[&str] = &[
    "hint4_h256_quant_b256f",
    "hint4_h256_quant_b256f_rm",
    "hint4_h256_rot_bf16_to_f16",
    "hint4_repack_codes_paired",
    "hint4l_gemm_b256f_128x64",
    "hint4l_gemm_b256f_64x128",
    "hint4xl_gemm_b256f_128x64",
    "hint4xl_gemm_b256f_64x128",
    "hint4l_moe_gate_up_swiglu_prefill_128x64",
    "hint4l_moe_gate_up_swiglu_prefill_64x128",
    "hint4xl_moe_gate_up_swiglu_prefill_128x64",
    "hint4xl_moe_gate_up_swiglu_prefill_64x128",
    "hint4l_moe_gate_up_swiglu_decode_dp4a",
    "stdlib_hint4xl_gate_up_dp4a",
    "hint4l_moe_gate_up_swiglu_decode_w4a16",
    "hint4xl_moe_gate_up_swiglu_decode_w4a16",
    "hint4l_moe_down_combine_decode_dp4a",
    "stdlib_hint4xl_down_combine_dp4a",
    "hint4l_moe_down_combine_decode_w4a16",
    "hint4xl_moe_down_combine_decode_w4a16",
    "hint4l_moe_gate_up_swiglu_grouped",
    "hint4xl_moe_gate_up_swiglu_grouped",
    "hint4l_moe_down_grouped",
    "hint4xl_moe_down_grouped",
    "hint4xl_moe_gate_up_swiglu_grouped_k128",
    "hint4xl_moe_down_grouped_k128",
];

/// All 47 Qwen 4 hot-decode/batch kernels bound by `siphon-runtime`'s `laminar_bindings.rs`.
pub const QWEN4_KERNELS: &[&str] = &[
    "qwen4_experts_gate_up_nvfp4_decode",
    "qwen4_experts_down_combine_nvfp4_decode",
    "qwen4_rms_norm_1p",
    "qwen4_hc_inject",
    "qwen4_hc_inject_rms_norm_1p",
    "qwen4_hc_down_splitk_fp8_rows_t8",
    "qwen4_hc_up_mix_fp8_rows",
    "qwen4_moe_router_gemv_top8_bf16_1row",
    "qwen4_linear_nvfp4_k512_rows",
    "qwen4_linear_nvfp4_k2048_rows",
    "qwen4_linear_nvfp4_k4096_rows",
    "qwen4_shared_gate_up_swiglu_nvfp4_rows",
    "qwen4_lm_head_nvfp4_argmax_1row",
    "qwen4_gdn_fused_step_fp8",
    "qwen4_linear_fp8_k2048_warp_rows",
    "qwen4_qsa_attention_fp8_split_gqa8",
    "qwen4_qsa_attention_fp8_split_reduce",
    "qwen4_qsa_prep_kv_fp8",
    "qwen4_qsa_indexer_update_k",
    "qwen4_argmax_partials",
    "qwen4_experts_gate_up_nvfp4_dedup",
    "qwen4_experts_down_nvfp4_dedup",
    "qwen4_linear_nvfp4_k512_rows16",
    "qwen4_linear_nvfp4_k2048_rows16",
    "qwen4_linear_nvfp4_k4096_rows16",
    "qwen4_experts_gate_up_nvfp4_dedup_mma16",
    "qwen4_experts_gate_up_nvfp4_dedup_mma32",
    "qwen4_experts_gate_up_nvfp4_dedup_mma64",
    "qwen4_experts_down_nvfp4_dedup_mma16",
    "qwen4_experts_down_nvfp4_dedup_mma32",
    "qwen4_experts_down_nvfp4_dedup_mma64",
    "qwen4_qsa_indexer_update_k_fp8",
    "qwen4_hc_down_splitk_fp8_rows",
    "qwen4_hc_down_splitk_fp8_rows16",
    "qwen4_hc_down_reduce_silu",
    "qwen4_hc_up_mix_fp8_rows16",
    "qwen4_small_bf16_k2048_rows",
    "qwen4_small_bf16_k2048_rows_t8",
    "qwen4_small_bf16_k2048_rows16",
    "qwen4_moe_router_dedup_256",
    "qwen4_shared_gate_up_swiglu_nvfp4_rows16",
    "qwen4_lm_head_nvfp4_argmax_rows",
    "qwen4_lm_head_nvfp4_argmax_rows16",
    "qwen4_lm_head_nvfp4_argmax_rows32",
    "qwen4_lm_head_nvfp4_argmax_rows64",
    "qwen4_gdn_recurrence_batch_fp8",
    "qwen4_gdn_recurrence_verify_record_fp8",
];

/// Qwen 4 routed-expert prefill & grouping kernels.
pub const QWEN4_EXPERTS_KERNELS: &[&str] = &[
    "qwen4_expert_group",
    "qwen4_experts_combine_shared",
    "qwen4_experts_combine_shared_slice",
    "qwen4_experts_down_fp8_b128_grouped",
    "qwen4_experts_down_nvfp4_grouped",
    "qwen4_experts_down_nvfp4_tc",
    "qwen4_experts_gate_up_fp8_b128_grouped",
    "qwen4_experts_gate_up_nvfp4_grouped",
    "qwen4_experts_gate_up_nvfp4_tc",
    "qwen4_quantize_rows_nvfp4",
];

/// Qwen 4 vision tower kernels.
pub const QWEN4_VISION_KERNELS: &[&str] = &[
    "qwen4_vision_add_bias",
    "qwen4_vision_attention",
    "qwen4_vision_embed",
    "qwen4_vision_f32_to_bf16",
    "qwen4_vision_gelu_erf",
    "qwen4_vision_gelu_tanh",
    "qwen4_vision_qkv_rope",
    "qwen4_vision_residual_norm",
];

/// Qwen 4 Gated DeltaNet (GDN) linear-attention kernels.
pub const QWEN4_GDN_KERNELS: &[&str] = &[
    "qwen4_gdn_chunk64_out",
    "qwen4_gdn_chunk64_state",
    "qwen4_gdn_chunk64_state_bf16",
    "qwen4_gdn_chunk64_state_fp16",
    "qwen4_gdn_chunk64_state_fp8",
    "qwen4_gdn_chunk64_wy",
    "qwen4_gdn_commit_replay",
    "qwen4_gdn_commit_replay_batch",
    "qwen4_gdn_commit_replay_batch_bf16",
    "qwen4_gdn_commit_replay_batch_fp16",
    "qwen4_gdn_commit_replay_batch_fp8",
    "qwen4_gdn_commit_replay_multi_slot_bf16",
    "qwen4_gdn_commit_replay_multi_slot_f32",
    "qwen4_gdn_commit_replay_multi_slot_fp16",
    "qwen4_gdn_commit_replay_multi_slot_fp8",
    "qwen4_gdn_conv1d_silu",
    "qwen4_gdn_conv1d_silu_batch",
    "qwen4_gdn_conv1d_silu_batch_verify",
    "qwen4_gdn_conv1d_silu_parallel",
    "qwen4_gdn_conv1d_silu_verify",
    "qwen4_gdn_conv1d_update_state",
    "qwen4_gdn_fused_step_bf16",
    "qwen4_gdn_fused_step_fp16",
    "qwen4_gdn_prefill_chunk32",
    "qwen4_gdn_recurrence",
    "qwen4_gdn_recurrence_batch",
    "qwen4_gdn_recurrence_batch_bf16",
    "qwen4_gdn_recurrence_batch_fp16",
    "qwen4_gdn_recurrence_bf16",
    "qwen4_gdn_recurrence_fp16",
    "qwen4_gdn_recurrence_fp8",
    "qwen4_gdn_recurrence_verify",
    "qwen4_gdn_recurrence_verify_record",
    "qwen4_gdn_recurrence_verify_record_batch_bf16",
    "qwen4_gdn_recurrence_verify_record_batch_f32",
    "qwen4_gdn_recurrence_verify_record_batch_fp16",
    "qwen4_gdn_recurrence_verify_record_batch_fp8",
    "qwen4_gdn_recurrence_verify_record_bf16",
    "qwen4_gdn_recurrence_verify_record_fp16",
    "qwen4_rms_norm_gated",
    "qwen4_rms_norm_gated_vec4",
];

/// Qwen 4 Hyper-Connections & Per-Layer Embedding (PLE) kernels.
pub const QWEN4_HC_KERNELS: &[&str] = &[
    "qwen4_hc_down_fp8_rows",
    "qwen4_hc_inject_rms_norm_1p_prefill_mxfp8",
    "qwen4_hc_mix",
    "qwen4_hc_mix_from_hyper",
    "qwen4_hc_silu_div",
    "qwen4_hc_silu_div_fp8_sm89",
    "qwen4_hc_silu_div_mxfp8",
    "qwen4_hc_up_mix_bf16",
    "qwen4_hc_up_mix_from_hyper_prefill_mxfp8",
    "qwen4_hc_up_mix_prefill_fp8",
    "qwen4_ple_commit_batch",
    "qwen4_ple_copy_staged_bf16",
    "qwen4_ple_dequant_staged_fp8",
    "qwen4_ple_dilated_conv_add",
    "qwen4_ple_dilated_conv_add_batch",
    "qwen4_ple_dilated_conv_add_batch_verify",
    "qwen4_ple_dilated_conv_add_parallel",
    "qwen4_ple_dilated_conv_add_verify",
    "qwen4_ple_dilated_conv_update_state",
    "qwen4_ple_gate",
    "qwen4_ple_gather_bf16",
    "qwen4_ple_gather_bf16_batch",
    "qwen4_ple_gather_bf16_batch_verify",
    "qwen4_ple_gather_fp8",
    "qwen4_ple_gather_fp8_batch",
    "qwen4_ple_gather_fp8_batch_verify",
    "qwen4_ple_gather_fp8_vec4",
    "qwen4_ple_update_hist",
    "qwen4_ple_update_hist_batch",
    "qwen4_tiny_gemv_bf16_rows",
];

/// Qwen 4 miscellaneous embedding & eval kernels.
pub const QWEN4_MISC_KERNELS: &[&str] = &[
    "qwen4_compare_logprobs_f32",
    "qwen4_embed_only",
    "qwen4_embed_repeat",
    "qwen4_log_softmax_eval",
    "qwen4_mtp_fuse_add",
    "qwen4_project_out_basis",
    "qwen4_scale_f32_to_bf16",
    "qwen4_scatter_hyper",
];

/// Qwen 4 MoE routing, FP8/INT8/BF16 expert & dense helper kernels.
pub const QWEN4_MOE_KERNELS: &[&str] = &[
    "qwen4_cpu_moe_doorbell_send",
    "qwen4_cpu_moe_wait_combine",
    "qwen4_experts_down_combine_bf16_decode",
    "qwen4_experts_down_combine_bf16_rows",
    "qwen4_experts_down_combine_fp8_b128_decode",
    "qwen4_experts_down_combine_fp8_b128_rows",
    "qwen4_experts_down_combine_nvfp4_rows",
    "qwen4_experts_gate_up_bf16_decode",
    "qwen4_experts_gate_up_bf16_rows",
    "qwen4_experts_gate_up_fp8_b128_decode",
    "qwen4_experts_gate_up_fp8_b128_rows",
    "qwen4_experts_gate_up_nvfp4_rows",
    "qwen4_experts_reduce_shared",
    "qwen4_gemm_int8_tc_64x128",
    "qwen4_gemv_fp8",
    "qwen4_gemv_fp8_rows",
    "qwen4_hc_down_splitk_nvfp4_rows",
    "qwen4_hc_down_splitk_nvfp4_rows16",
    "qwen4_hc_up_mix_nvfp4_rows",
    "qwen4_hc_up_mix_nvfp4_rows16",
    "qwen4_linear_fp8_k2048_warp_rows16",
    "qwen4_linear_fp8_k2048_warp_rows_b8",
    "qwen4_linear_fp8_k4096_warp_rows",
    "qwen4_linear_fp8_k4096_warp_rows16",
    "qwen4_linear_fp8_k4096_warp_rows_b8",
    "qwen4_linear_int8_dp4a_1row",
    "qwen4_linear_int8_dp4a_rows",
    "qwen4_linear_nvfp4_k256_rows",
    "qwen4_linear_nvfp4_k256_rows16",
    "qwen4_linear_nvfp4_k8192_rows16",
    "qwen4_lm_head_int8_argmax_1row",
    "qwen4_moe_router",
    "qwen4_moe_router_256",
    "qwen4_moe_router_gemv_top8_bf16",
    "qwen4_mtp_experts_down_combine_fp8",
    "qwen4_mtp_experts_gate_up_fp8",
    "qwen4_quantize_int8_rows",
    "qwen4_small_bf16_k2048_n1_batch",
    "qwen4_swiglu",
];

/// Qwen 4 MTP, DFlash 2, FlashHead & sampling kernels.
pub const QWEN4_MTP_KERNELS: &[&str] = &[
    "qwen4_add_i32",
    "qwen4_argmax_bf16",
    "qwen4_argmax_bf16_rows",
    "qwen4_argmax_bf16_rows_small",
    "qwen4_argmax_partials_conf",
    "qwen4_batch_gather_rows_bf16",
    "qwen4_batch_ptr_copy_bf16",
    "qwen4_batch_ptr_pair_copy_bf16",
    "qwen4_copy_tap",
    "qwen4_dequant_nvfp4_unit_rows",
    "qwen4_dflash2_attention",
    "qwen4_dflash2_attention_256_gated",
    "qwen4_dflash2_block_input",
    "qwen4_dflash2_conv",
    "qwen4_dflash2_conv_add_rms_norm",
    "qwen4_dflash2_rms_norm",
    "qwen4_dflash2_rope_store",
    "qwen4_dflash2_rope_store_256",
    "qwen4_dmtp_block_input",
    "qwen4_flashhead_accum_centroids",
    "qwen4_flashhead_accum_centroids_smallk",
    "qwen4_flashhead_norm_centroids",
    "qwen4_flashhead_pick_tiles",
    "qwen4_gather_bf16_rows",
    "qwen4_hc_mean_tap",
    "qwen4_lm_head_nvfp4_flashhead_argmax_1row",
    "qwen4_lm_head_nvfp4_flashhead_logits_1row",
    "qwen4_lm_head_nvfp4_logits_1row",
    "qwen4_lm_head_nvfp4_rows",
    "qwen4_mtp_chain_step",
    "qwen4_pack_batch_verify_tokens",
    "qwen4_pack_dmtp_verify_tokens",
    "qwen4_pack_mtp_verify_tokens",
    "qwen4_pack_verify_tokens",
    "qwen4_qsa_ple_commit_batch",
    "qwen4_quantize_fp8_rows",
    "qwen4_quantize_nvfp4_experts",
    "qwen4_quantize_nvfp4_rows_bf16",
    "qwen4_quantize_nvfp4_rows_fp8",
    "qwen4_sample_compact_1row",
    "qwen4_spec_accept",
    "qwen4_unit_norm_bf16_rows",
];

/// Qwen 4 Sparse Attention (QSA) & indexer kernels.
pub const QWEN4_QSA_KERNELS: &[&str] = &[
    "qwen4_qsa_attention",
    "qwen4_qsa_attention_batch",
    "qwen4_qsa_attention_fp8",
    "qwen4_qsa_attention_fp8_dense_gqa8",
    "qwen4_qsa_attention_fp8_direct_gqa8_batch",
    "qwen4_qsa_attention_fp8_host_direct_gqa8_batch",
    "qwen4_qsa_attention_fp8_host_split_gqa8_batch",
    "qwen4_qsa_attention_fp8_sparse_q4_gqa8",
    "qwen4_qsa_attention_fp8_sparse_q8_gqa8",
    "qwen4_qsa_attention_fp8_split_gqa8_batch",
    "qwen4_qsa_attention_fp8_split_reduce_n",
    "qwen4_qsa_attention_fp8_staged",
    "qwen4_qsa_attention_fp8_staged_gqa4",
    "qwen4_qsa_attention_fp8_staged_gqa8",
    "qwen4_qsa_attention_nvfp4_direct_gqa8_batch",
    "qwen4_qsa_attention_nvfp4_split_gqa8_batch",
    "qwen4_qsa_indexer_commit_batch",
    "qwen4_qsa_indexer_prep_q",
    "qwen4_qsa_indexer_prep_q_batch",
    "qwen4_qsa_indexer_prep_q_prefill",
    "qwen4_qsa_indexer_prep_q_update_k",
    "qwen4_qsa_indexer_prep_q_update_k_fp8",
    "qwen4_qsa_indexer_score",
    "qwen4_qsa_indexer_score_batch",
    "qwen4_qsa_indexer_score_batch_fp8",
    "qwen4_qsa_indexer_score_fp8",
    "qwen4_qsa_indexer_score_tc",
    "qwen4_qsa_indexer_score_tc_fp8",
    "qwen4_qsa_indexer_topk",
    "qwen4_qsa_indexer_topk_batch",
    "qwen4_qsa_indexer_update_k_batch",
    "qwen4_qsa_indexer_update_k_batch_fp8",
    "qwen4_qsa_indexer_update_k_batch_verify",
    "qwen4_qsa_indexer_update_k_batch_verify_fp8",
    "qwen4_qsa_indexer_update_k_groups",
    "qwen4_qsa_indexer_update_k_groups_fp8",
    "qwen4_qsa_indexer_update_k_ragged_batch",
    "qwen4_qsa_indexer_update_k_ragged_batch_fp8",
    "qwen4_qsa_indexer_update_k_verify",
    "qwen4_qsa_indexer_update_k_verify_fp8",
    "qwen4_qsa_indexer_update_tail",
    "qwen4_qsa_indexer_write_leaf_fp8",
    "qwen4_qsa_prep_kv",
    "qwen4_qsa_prep_kv_batch",
    "qwen4_qsa_prep_kv_fp8_batch",
    "qwen4_qsa_prep_kv_fp8_prefill",
    "qwen4_qsa_prep_kv_idx_k_fp8",
    "qwen4_qsa_prep_kv_idx_k_fp8_idxfp8",
    "qwen4_qsa_prep_kv_nvfp4",
    "qwen4_qsa_prep_kv_nvfp4_batch",
    "qwen4_qsa_prep_kv_nvfp4_prefill",
    "qwen4_qsa_stage_dedup_groups",
    "qwen4_qsa_stage_dedup_groups_wide",
    "qwen4_qsa_stage_kv_fp8",
    "qwen4_qsa_stage_kv_nvfp4",
];

/// Qwen 4 Wave 3A register-direct MMA HC / shared-expert / router kernels.
pub const QWEN4_WAVE3A_KERNELS: &[&str] = &[
    "qwen4_hc_down_splitk_fp8_mma_reg",
    "qwen4_hc_down_splitk_fp8_mma_reg16",
    "qwen4_hc_up_mix_fp8_mma_reg",
    "qwen4_hc_up_mix_fp8_mma_reg16",
    "qwen4_linear_fp8_k512_warp_rows",
    "qwen4_linear_fp8_k512_warp_rows16",
    "qwen4_linear_fp8_k512_warp_rows_b8",
    "qwen4_moe_router_gemv_top8_bf16_1row_fast",
    "qwen4_shared_gate_up_swiglu_fp8_rows",
    "qwen4_shared_gate_up_swiglu_fp8_rows16",
];

/// Generic dense CUDA modules shared by both Qwen 4 and Inkling 2.
pub const SHARED_DENSE_CUDA_MODULES: &[&str] = &[
    "linear",
    "linear_fp8",
    "linear_nvfp4",
    "linear_nvfp4_rows",
    "linear_rows",
    "sample",
];

/// Pure declarative Apple Silicon Metal Qwen 4 kernel suite (`stdlib/qwen4_metal.lam`).
pub const QWEN4_METAL_KERNELS: &[&str] = &[
    "qwen4_metal_hc_up_mix_bf16",
    "qwen4_metal_hc_down_mix_bf16",
    "qwen4_metal_moe_gate_up_swiglu_nvfp4_decode",
    "qwen4_metal_moe_down_combine_nvfp4_decode",
    "qwen4_metal_h256_quant_b256f_bf16",
    "qwen4_metal_moe_gate_up_swiglu_hint4xl_decode",
    "qwen4_metal_moe_down_combine_hint4xl_decode",
    "qwen4_metal_hint4xl_gemm_mpp",
    "qwen4_metal_hint4xl_gemm_perrow_mpp",
    "qwen4_metal_linear_fp8_gemv_bf16",
    "qwen4_metal_linear_nvfp4_gemv_bf16",
    "qwen4_metal_shared_expert_swiglu_fp8_decode",
    "qwen4_metal_gemm_nvfp4_mpp",
    "qwen4_metal_gdn_conv1d_silu_bf16",
    "qwen4_metal_gdn_recurrent_step_f16",
    "qwen4_metal_qsa_rope_qknorm_kv_write_bf16",
    "qwen4_metal_qsa_gqa8_decode_splitkv",
    "qwen4_metal_qsa_gqa8_reduce_gated_bf16",
    "qwen4_metal_ple_gather_add_bf16",
];

/// Pure declarative Metal decode primitives (`stdlib/metal_decode.lam`).
pub const METAL_DECODE_KERNELS: &[&str] = &[
    "siphon_rmsnorm_f32",
    "siphon_fused_add_rmsnorm_f32",
    "siphon_linear_q4_g64_ext_f32",
    "siphon_fused_gate_up_silu_q4_g64",
];

/// Unified Mistral 5 (`NemoChonk`) Metal + CUDA kernel suite (`stdlib/mistral5.lam`).
pub const MISTRAL5_KERNELS: &[&str] = MISTRAL5_KERNEL_NAMES;

/// Emits the complete MSL 3.1 kernel bundle for Mistral 5 (`NemoChonk`) directly from
/// Laminar's embedded `stdlib/mistral5.lam`.
pub fn emit_mistral5_metal_source() -> anyhow::Result<String> {
    let programs = mistral5_suite_programs();
    emit_metal_bundle(&programs).context("emitting Mistral 5 MSL bundle from laminar-core")
}

/// Returns the canonical [`CanonicalBundleSpec`] for Meta Muse Glimmer 1.5 (+ DFlash-2):
/// W4A16/W4A4/W4A8 NVFP4 + BF16 GEMMs, hybrid BF16 SWA / NVFP4 global KV attention
/// (single-slot, batched, and Split-K), NVFP4 embedding lookup, and DFlash-2 draft/verify
/// kernels — emitting pure canonical `laminar_*` symbols directly from `stdlib/core_ops.lam`.
#[must_use]
pub fn canonical_bundle_spec_for_muse_glimmer() -> CanonicalBundleSpec {
    CanonicalBundleSpec {
        weight_precisions: vec![
            CanonicalWeightPrecision::Nvfp4W4A16,
            CanonicalWeightPrecision::Nvfp4W4A4,
            CanonicalWeightPrecision::Nvfp4W4A8,
            CanonicalWeightPrecision::Bf16,
        ],
        kv_precision: CanonicalKvPrecision::HybridBf16Nvfp4,
        attention_modes: vec![
            CanonicalAttentionKind::GqaSingleSlot,
            CanonicalAttentionKind::GqaBatched,
            CanonicalAttentionKind::GqaSplitK,
        ],
        moe: CanonicalMoeKind::None,
        include_dflash: true,
        include_nvfp4_embed: true,
        include_mamba2: false,
        include_frontier_ops: false,
    }
}

/// Returns the canonical [`CanonicalBundleSpec`] for DeepSeek-V4.1-Flash (and DSpark / DFly-2):
/// dense BF16 + FP8 block-32x32 UE8M0 GEMMs, frontier mHC / Engram / interleaved partial RoPE /
/// sparse shared-KV attention / indexer / clipped-SwiGLU / grouped-router ops, plus the requested
/// routed MoE expert families (`AbsVqSwiGlu`, `Mxfp4SwiGlu`, `Nvfp4PeSwiGlu`, or BF16).
#[must_use]
pub fn canonical_bundle_spec_for_dsv41(
    include_absvq: bool,
    include_mxfp4: bool,
    include_nvfp4_pe: bool,
) -> CanonicalBundleSpec {
    let moe = match (include_absvq, include_mxfp4, include_nvfp4_pe) {
        (true, false, false) => CanonicalMoeKind::AbsVqSwiGlu,
        (false, true, false) => CanonicalMoeKind::Mxfp4SwiGlu,
        (false, false, true) => CanonicalMoeKind::Nvfp4PeSwiGlu,
        (false, false, false) => CanonicalMoeKind::SoftmaxBf16SwiGlu,
        _ => CanonicalMoeKind::All,
    };
    CanonicalBundleSpec {
        weight_precisions: vec![
            CanonicalWeightPrecision::Bf16,
            CanonicalWeightPrecision::Fp8B32Ue8m0,
            CanonicalWeightPrecision::Nvfp4W4A16,
        ],
        kv_precision: CanonicalKvPrecision::Bf16,
        attention_modes: vec![CanonicalAttentionKind::GqaSingleSlot],
        moe,
        include_dflash: false,
        include_nvfp4_embed: false,
        include_mamba2: false,
        include_frontier_ops: true,
    }
}

/// Emits the complete canonical MSL 3.1 kernel bundle for Meta Muse Glimmer 1.5 (+ DFlash-2)
/// directly from Laminar's embedded `stdlib/core_ops.lam`.
pub fn emit_muse_glimmer_metal_source() -> anyhow::Result<String> {
    emit_canonical_decoder_metal_source(&canonical_bundle_spec_for_muse_glimmer())
        .context("emitting canonical Muse Glimmer MSL bundle from laminar-core")
}

/// Derives a minimal [`CanonicalBundleSpec`] directly from a [`DecoderArchSpec`] plus explicit
/// weight precision families, optional KV precision override, and attention dispatch modes.
///
/// Ensures dense decoder checkpoints (Llama 3, Gemma 3, Qwen 3, Mistral) emit ONLY the exact
/// `laminar_*` norms, linear projections, and GQA attention kernels they actually execute —
/// zero unused DFlash-2 or MoE shaders.
#[must_use]
pub fn canonical_bundle_spec_for_arch_spec(
    spec: &DecoderArchSpec,
    weight_precisions: Vec<CanonicalWeightPrecision>,
    kv_precision_override: Option<CanonicalKvPrecision>,
    attention_modes: Vec<CanonicalAttentionKind>,
) -> CanonicalBundleSpec {
    let kv_precision = kv_precision_override.unwrap_or_else(|| {
        let mut has_bf16 = false;
        let mut has_nvfp4 = false;
        for layer in &spec.layers {
            if let MixerSpec::GqaAttn { kv_enc, .. } | MixerSpec::SparseAttn { kv_enc, .. } =
                layer.mixer
            {
                match kv_enc {
                    KvCacheEncSpec::Nvfp4 => has_nvfp4 = true,
                    KvCacheEncSpec::Bf16 | KvCacheEncSpec::Fp8E4m3 => has_bf16 = true,
                }
            }
        }
        match (has_bf16, has_nvfp4) {
            (true, true) => CanonicalKvPrecision::HybridBf16Nvfp4,
            (false, true) => CanonicalKvPrecision::Nvfp4,
            _ => CanonicalKvPrecision::Bf16,
        }
    });

    let has_nvfp4_weights = weight_precisions.iter().any(|p| {
        matches!(
            p,
            CanonicalWeightPrecision::Nvfp4W4A16
                | CanonicalWeightPrecision::Nvfp4W4A4
                | CanonicalWeightPrecision::Nvfp4W4A8
        )
    });
    let moe = spec
        .layers
        .iter()
        .find_map(|layer| match &layer.ffn {
            Some(FfnSpec::Moe { activation, .. }) => Some(match activation {
                MoeActivation::ClampedRelu2 { .. } => CanonicalMoeKind::SigmoidBiasMxfp4,
                MoeActivation::Relu2 => {
                    if has_nvfp4_weights {
                        CanonicalMoeKind::SigmoidBiasNvfp4Relu2
                    } else {
                        CanonicalMoeKind::SigmoidBiasBf16Relu2
                    }
                }
                MoeActivation::SwiGlu
                | MoeActivation::SoftcappedSwiGlu { .. }
                | MoeActivation::ClippedSwiGlu { .. } => {
                    if has_nvfp4_weights {
                        CanonicalMoeKind::SoftmaxNvfp4SwiGlu
                    } else {
                        CanonicalMoeKind::SoftmaxBf16SwiGlu
                    }
                }
            }),
            _ => None,
        })
        .unwrap_or(CanonicalMoeKind::None);

    let include_dflash = matches!(spec.speculator, SpeculatorSpec::DFlash2 { .. });
    let include_mamba2 = spec.has_mamba2();
    let include_frontier_ops = spec.residual_streams > 1
        || spec.layers.iter().any(|layer| {
            matches!(layer.mixer, MixerSpec::SparseAttn { .. })
                || matches!(
                    &layer.ffn,
                    Some(
                        FfnSpec::Moe {
                            activation: MoeActivation::ClippedSwiGlu { .. },
                            ..
                        } | FfnSpec::Moe {
                            router: RouterKind::SqrtSoftplusBias,
                            ..
                        }
                    )
                )
        });

    CanonicalBundleSpec {
        weight_precisions,
        kv_precision,
        attention_modes,
        moe,
        include_dflash,
        include_nvfp4_embed: false,
        include_mamba2,
        include_frontier_ops,
    }
}

/// Derives the minimal [`CanonicalBundleSpec`] needed by `siphon-runtime`'s
/// `GenericDecoderEngine` (BF16 KV cache, single-slot GQA dispatch, exact detected weight
/// precision families, zero unused MoE/DFlash-2 kernels for dense models).
#[must_use]
pub fn canonical_bundle_spec_for_generic_decoder(
    spec: &DecoderArchSpec,
    has_nvfp4: bool,
    has_bf16: bool,
) -> CanonicalBundleSpec {
    canonical_bundle_spec_for_generic_decoder_with_options(
        spec,
        has_nvfp4,
        has_bf16,
        CanonicalKvPrecision::Bf16,
        false,
        false,
        false,
        false,
    )
}

/// Derives the minimal [`CanonicalBundleSpec`] needed by `siphon-runtime`'s
/// `GenericDecoderEngine` with explicit KV precision, Split-K/batched attention modes,
/// optional GPU NVFP4 embedding lookup, and optional `DFlash-2` drafter kernels.
///
/// Emits strictly the minimal canonical `laminar_*` subset required:
/// - `9` kernels for BF16 dense single-slot,
/// - `17` kernels for NVFP4 BF16-KV single-slot,
/// - `27` kernels for NVFP4 hybrid BF16/NVFP4-KV batched + Split-K + GPU embed,
/// - `36` kernels when a `DFlash-2` drafter is also attached.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "orthogonal feature flags mapping directly onto CanonicalBundleSpec fields"
)]
pub fn canonical_bundle_spec_for_generic_decoder_with_options(
    spec: &DecoderArchSpec,
    has_nvfp4: bool,
    has_bf16: bool,
    kv_precision: CanonicalKvPrecision,
    include_splitk: bool,
    include_batched: bool,
    include_nvfp4_embed: bool,
    include_dflash: bool,
) -> CanonicalBundleSpec {
    let mut weight_precisions = Vec::with_capacity(2);
    if has_nvfp4 {
        weight_precisions.push(CanonicalWeightPrecision::Nvfp4W4A16);
    }
    if has_bf16 || include_dflash || !has_nvfp4 {
        weight_precisions.push(CanonicalWeightPrecision::Bf16);
    }
    let mut attention_modes = vec![CanonicalAttentionKind::GqaSingleSlot];
    if include_batched {
        attention_modes.push(CanonicalAttentionKind::GqaBatched);
    }
    if include_splitk {
        attention_modes.push(CanonicalAttentionKind::GqaSplitK);
    }
    let mut bundle = canonical_bundle_spec_for_arch_spec(
        spec,
        weight_precisions,
        Some(kv_precision),
        attention_modes,
    );
    bundle.include_dflash = include_dflash;
    bundle.include_nvfp4_embed = include_nvfp4_embed;
    bundle
}

/// Re-exports of Laminar's canonical cross-model kernel bundle types and emitters.
pub use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES as CANONICAL_DECODER_KERNEL_NAMES,
    CanonicalAttentionKind as DecoderAttentionKind, CanonicalBundleSpec as DecoderBundleSpec,
    CanonicalKvPrecision as DecoderKvPrecision, CanonicalMoeKind as DecoderMoeKind,
    CanonicalWeightPrecision as DecoderWeightPrecision,
};

/// Emits a minimal canonical CUDA decoder bundle for `spec` targeting `arch`.
pub fn emit_canonical_cuda_bundle(
    spec: &CanonicalBundleSpec,
    arch: TargetArch,
) -> anyhow::Result<String> {
    emit_canonical_decoder_cuda_source(spec, arch)
        .context("emitting canonical decoder CUDA bundle from laminar-core")
}

/// Emits a minimal canonical Apple Silicon Metal (MSL) decoder bundle for `spec`.
pub fn emit_canonical_metal_bundle(spec: &CanonicalBundleSpec) -> anyhow::Result<String> {
    emit_canonical_decoder_metal_source(spec)
        .context("emitting canonical decoder Metal bundle from laminar-core")
}

/// Selects the ordered canonical [`KernelProgram`]s matching `spec`.
#[must_use]
pub fn canonical_programs_for_bundle(spec: &CanonicalBundleSpec) -> Vec<KernelProgram> {
    select_canonical_decoder_programs(spec)
}

/// Canonical kernel symbol names from Laminar `stdlib/core_ops.lam`.
pub const CANONICAL_KERNELS: &[&str] = CANONICAL_CORE_KERNEL_NAMES;

/// One logical compilation unit planned for a backend target.
#[derive(Clone, Debug)]
pub enum KernelUnit {
    /// One or more declarative / stdlib Laminar [`KernelProgram`]s bundled into a single
    /// translation unit (`.cu`, `.metal`, `.comp`, or `.cpp`).
    Programs {
        /// Output file stem (without extension), e.g. `"laminar_qwen4"` or `"qwen4_metal"`.
        stem: String,
        /// Ordered programs emitted into this unit.
        programs: Vec<KernelProgram>,
    },
    /// A canonical cross-model decoder bundle emitted directly via
    /// `laminar_core::dsl::emit_canonical_decoder_{cuda,metal}_source` (`laminar_*` symbols).
    CanonicalBundle {
        /// Output file stem (without extension), e.g. `"muse_glimmer"`.
        stem: String,
        /// Exact feature specification selecting canonical `laminar_*` kernels.
        spec: CanonicalBundleSpec,
    },
    /// A self-contained CUDA stdlib module hosted in `laminar-core::dsl::STDLIB_CUDA_MODULES`.
    StdlibCudaModule {
        /// Canonical module stem (e.g. `"linear_fp8"`, `"megakernel"`).
        stem: String,
    },
}

impl KernelUnit {
    /// Returns the output file stem (without extension).
    #[must_use]
    pub fn stem(&self) -> &str {
        match self {
            Self::Programs { stem, .. }
            | Self::CanonicalBundle { stem, .. }
            | Self::StdlibCudaModule { stem } => stem,
        }
    }

    /// Consumes this unit and returns its declarative [`KernelProgram`]s, if applicable.
    #[must_use]
    pub fn into_programs(self) -> Option<Vec<KernelProgram>> {
        match self {
            Self::Programs { programs, .. } => Some(programs),
            Self::CanonicalBundle { spec, .. } => Some(select_canonical_decoder_programs(&spec)),
            Self::StdlibCudaModule { .. } => None,
        }
    }
}

/// Plans all [`KernelUnit`]s needed for `(target, profile)`.
pub fn plan_units(
    target: &EngineTarget,
    profile: &ModelKernelProfile,
) -> anyhow::Result<Vec<KernelUnit>> {
    let arch = target.to_laminar_arch();
    match target.backend() {
        EngineBackend::Cuda => plan_cuda_units(profile, arch),
        EngineBackend::Rocm => plan_portable_units(profile, arch, "rocm"),
        EngineBackend::Metal => plan_metal_units(profile, arch),
        EngineBackend::Vulkan => plan_portable_units(profile, arch, "vulkan"),
        EngineBackend::Cpu => plan_portable_units(profile, arch, "cpu"),
    }
}

/// Validates a composable [`DecoderArchSpec`] and plans the minimal [`KernelUnit`] suite
/// required for `target`.
pub fn plan_units_for_arch_spec(
    target: &EngineTarget,
    spec: &DecoderArchSpec,
) -> anyhow::Result<Vec<KernelUnit>> {
    let profile = ModelKernelProfile::from_arch_spec(spec)?;
    plan_units(target, &profile)
}

/// Synthesizes declarative [`KernelProgram`]s directly from a [`DecoderArchSpec`], including
/// distinct attention decode variants when a hybrid architecture mixes different KV cache
/// encodings or head geometries across layers.
#[expect(
    clippy::too_many_lines,
    reason = "maps DecoderArchSpec variants onto declarative Laminar kernel programs"
)]
pub fn synthesize_arch_spec_programs(
    spec: &DecoderArchSpec,
    arch: TargetArch,
    weight_enc: QuantEncoding,
) -> anyhow::Result<Vec<KernelProgram>> {
    spec.validate()?;
    let profile = ModelKernelProfile::from_arch_spec(spec)?;
    let mut base = match profile {
        ModelKernelProfile::GenericDense(mut g) => {
            g.weight_enc = weight_enc;
            g
        }
        ModelKernelProfile::MuseGlimmer(mg) => GenericDenseProfile {
            arch_tag: "muse_glimmer".to_owned(),
            hidden_size: mg.hidden_size,
            intermediate_size: mg.intermediate_size,
            head_dim: 128,
            num_q_heads: 32,
            num_kv_heads: 2,
            rms_norm_eps: mg.rms_norm_eps,
            one_plus_weight: true,
            rope_theta: 500_000.0,
            weight_enc,
            kv_enc: QuantEncoding::Nvfp4,
        },
        ModelKernelProfile::Qwen4(q4) => GenericDenseProfile {
            arch_tag: "qwen4".to_owned(),
            hidden_size: q4.hidden_size,
            intermediate_size: q4.intermediate_size,
            head_dim: q4.head_dim,
            num_q_heads: q4.num_q_heads,
            num_kv_heads: q4.num_kv_heads,
            rms_norm_eps: q4.rms_norm_eps,
            one_plus_weight: true,
            rope_theta: 10_000_000.0,
            weight_enc,
            kv_enc: QuantEncoding::Fp8E4m3,
        },
        ModelKernelProfile::Inkling2(ink) => GenericDenseProfile {
            arch_tag: "inkling2".to_owned(),
            hidden_size: ink.hidden_size,
            intermediate_size: ink.intermediate_size,
            head_dim: ink.head_dim,
            num_q_heads: ink.num_q_heads,
            num_kv_heads: ink.num_kv_heads,
            rms_norm_eps: ink.rms_norm_eps,
            one_plus_weight: false,
            rope_theta: 10_000.0,
            weight_enc,
            kv_enc: QuantEncoding::Fp8E4m3,
        },
        ModelKernelProfile::Mistral5(m5) => GenericDenseProfile {
            arch_tag: "mistral5".to_owned(),
            hidden_size: m5.dim,
            intermediate_size: m5.dim * 4,
            head_dim: 256,
            num_q_heads: 16,
            num_kv_heads: 1,
            rms_norm_eps: m5.rms_norm_eps,
            one_plus_weight: false,
            rope_theta: 1_000_000.0,
            weight_enc,
            kv_enc: QuantEncoding::Fp8E4m3,
        },
        ModelKernelProfile::All => default_portable_dense(),
    };

    // Align base KV encoding with the first attention layer if present.
    let mut distinct_attn: Vec<(usize, usize, usize, QuantEncoding)> = Vec::new();
    for layer in &spec.layers {
        if let MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            kv_enc,
            ..
        }
        | MixerSpec::SparseAttn {
            n_q,
            n_kv,
            head_dim,
            kv_enc,
            ..
        } = &layer.mixer
        {
            let enc = match kv_enc {
                KvCacheEncSpec::Bf16 => QuantEncoding::F16,
                KvCacheEncSpec::Fp8E4m3 => QuantEncoding::Fp8E4m3,
                KvCacheEncSpec::Nvfp4 => QuantEncoding::Nvfp4,
            };
            let key = (*head_dim, *n_q, *n_kv, enc);
            if !distinct_attn.contains(&key) {
                distinct_attn.push(key);
            }
        }
    }
    if let Some(&(head_dim, n_q, n_kv, kv_enc)) = distinct_attn.first() {
        base.head_dim = head_dim;
        base.num_q_heads = n_q;
        base.num_kv_heads = n_kv;
        base.kv_enc = kv_enc;
    }

    let mut programs = synthesize_generic_dense_programs(&base, arch)?;
    for &(head_dim, n_q, n_kv, kv_enc) in distinct_attn.iter().skip(1) {
        let suffix = format!("{}_d{head_dim}_q{n_q}kv{n_kv}_{kv_enc}", base.arch_tag);
        let extra_attn = KernelBuilder::attention_decode(
            format!("{suffix}_attn_decode"),
            head_dim,
            n_q,
            n_kv,
            kv_enc,
        )
        .adapt_for(arch)
        .build();
        programs.push(extra_attn);
    }
    Ok(programs)
}

fn resolve_programs(names: &[&str]) -> anyhow::Result<Vec<KernelProgram>> {
    names
        .iter()
        .map(|name| {
            embedded_program(name)
                .with_context(|| format!("laminar-core missing embedded kernel `{name}`"))
        })
        .collect()
}

fn bundle_unit(stem: &str, names: &[&str]) -> anyhow::Result<KernelUnit> {
    Ok(KernelUnit::Programs {
        stem: stem.to_owned(),
        programs: resolve_programs(names)?,
    })
}

fn plan_cuda_units(
    profile: &ModelKernelProfile,
    arch: TargetArch,
) -> anyhow::Result<Vec<KernelUnit>> {
    match profile {
        ModelKernelProfile::All => {
            let mut units = vec![
                bundle_unit("laminar_hint4", HINT4_KERNELS)?,
                bundle_unit("laminar_qwen4", QWEN4_KERNELS)?,
                bundle_unit("qwen4_experts", QWEN4_EXPERTS_KERNELS)?,
                bundle_unit("qwen4_vision", QWEN4_VISION_KERNELS)?,
                bundle_unit("qwen4_gdn", QWEN4_GDN_KERNELS)?,
                bundle_unit("qwen4_hc", QWEN4_HC_KERNELS)?,
                bundle_unit("qwen4_misc", QWEN4_MISC_KERNELS)?,
                bundle_unit("qwen4_moe", QWEN4_MOE_KERNELS)?,
                bundle_unit("qwen4_mtp", QWEN4_MTP_KERNELS)?,
                bundle_unit("qwen4_qsa", QWEN4_QSA_KERNELS)?,
                bundle_unit("qwen4_wave3a", QWEN4_WAVE3A_KERNELS)?,
                bundle_unit("mistral5", MISTRAL5_KERNELS)?,
                KernelUnit::CanonicalBundle {
                    stem: "muse_glimmer".to_owned(),
                    spec: canonical_bundle_spec_for_muse_glimmer(),
                },
            ];
            for &stem in STDLIB_CUDA_MODULES {
                units.push(KernelUnit::StdlibCudaModule {
                    stem: stem.to_owned(),
                });
            }
            Ok(units)
        }
        ModelKernelProfile::Qwen4(q4) => {
            let mut units = Vec::new();
            if matches!(
                q4.expert_kind,
                Qwen4ExpertKind::All | Qwen4ExpertKind::Hint4Xl
            ) {
                units.push(bundle_unit("laminar_hint4", HINT4_KERNELS)?);
            }
            units.push(bundle_unit("laminar_qwen4", QWEN4_KERNELS)?);
            units.push(bundle_unit("qwen4_experts", QWEN4_EXPERTS_KERNELS)?);
            if q4.has_vision {
                units.push(bundle_unit("qwen4_vision", QWEN4_VISION_KERNELS)?);
            }
            units.push(bundle_unit("qwen4_gdn", QWEN4_GDN_KERNELS)?);
            units.push(bundle_unit("qwen4_hc", QWEN4_HC_KERNELS)?);
            units.push(bundle_unit("qwen4_misc", QWEN4_MISC_KERNELS)?);
            units.push(bundle_unit("qwen4_moe", QWEN4_MOE_KERNELS)?);
            units.push(bundle_unit("qwen4_mtp", QWEN4_MTP_KERNELS)?);
            units.push(bundle_unit("qwen4_qsa", QWEN4_QSA_KERNELS)?);
            units.push(bundle_unit("qwen4_wave3a", QWEN4_WAVE3A_KERNELS)?);
            for &stem in SHARED_DENSE_CUDA_MODULES {
                units.push(KernelUnit::StdlibCudaModule {
                    stem: stem.to_owned(),
                });
            }
            Ok(units)
        }
        ModelKernelProfile::Inkling2(_) => {
            let mut units = Vec::with_capacity(STDLIB_CUDA_MODULES.len());
            for &stem in STDLIB_CUDA_MODULES {
                units.push(KernelUnit::StdlibCudaModule {
                    stem: stem.to_owned(),
                });
            }
            Ok(units)
        }
        ModelKernelProfile::Mistral5(_) => Ok(vec![bundle_unit("mistral5", MISTRAL5_KERNELS)?]),
        ModelKernelProfile::MuseGlimmer(_) => Ok(vec![KernelUnit::CanonicalBundle {
            stem: "muse_glimmer".to_owned(),
            spec: canonical_bundle_spec_for_muse_glimmer(),
        }]),
        ModelKernelProfile::GenericDense(dense) => {
            let programs = synthesize_generic_dense_programs(dense, arch)?;
            Ok(vec![KernelUnit::Programs {
                stem: format!("siphon_{}", dense.arch_tag),
                programs,
            }])
        }
    }
}

fn plan_metal_units(
    profile: &ModelKernelProfile,
    arch: TargetArch,
) -> anyhow::Result<Vec<KernelUnit>> {
    match profile {
        ModelKernelProfile::All => Ok(vec![
            bundle_unit("qwen4_metal", QWEN4_METAL_KERNELS)?,
            bundle_unit("metal_decode", METAL_DECODE_KERNELS)?,
            bundle_unit("mistral5", MISTRAL5_KERNELS)?,
            KernelUnit::CanonicalBundle {
                stem: "muse_glimmer".to_owned(),
                spec: canonical_bundle_spec_for_muse_glimmer(),
            },
        ]),
        ModelKernelProfile::Qwen4(_) => Ok(vec![bundle_unit("qwen4_metal", QWEN4_METAL_KERNELS)?]),
        ModelKernelProfile::Mistral5(_) => Ok(vec![bundle_unit("mistral5", MISTRAL5_KERNELS)?]),
        ModelKernelProfile::MuseGlimmer(_) => Ok(vec![KernelUnit::CanonicalBundle {
            stem: "muse_glimmer".to_owned(),
            spec: canonical_bundle_spec_for_muse_glimmer(),
        }]),
        ModelKernelProfile::Inkling2(ink) => {
            let programs = synthesize_inkling2_portable_programs(ink, arch)?;
            Ok(vec![KernelUnit::Programs {
                stem: "inkling2_metal".to_owned(),
                programs,
            }])
        }
        ModelKernelProfile::GenericDense(dense) => {
            let programs = synthesize_generic_dense_programs(dense, arch)?;
            Ok(vec![KernelUnit::Programs {
                stem: format!("{}_metal", dense.arch_tag),
                programs,
            }])
        }
    }
}

fn plan_portable_units(
    profile: &ModelKernelProfile,
    arch: TargetArch,
    prefix: &str,
) -> anyhow::Result<Vec<KernelUnit>> {
    let programs = match profile {
        ModelKernelProfile::All => {
            let mut progs = synthesize_generic_dense_programs(&default_portable_dense(), arch)?;
            progs.extend(resolve_programs(METAL_DECODE_KERNELS)?);
            progs
        }
        ModelKernelProfile::Qwen4(q4) => synthesize_generic_dense_programs(
            &GenericDenseProfile {
                arch_tag: "qwen4".to_owned(),
                hidden_size: q4.hidden_size,
                intermediate_size: q4.intermediate_size,
                head_dim: q4.head_dim,
                num_q_heads: q4.num_q_heads,
                num_kv_heads: q4.num_kv_heads,
                rms_norm_eps: q4.rms_norm_eps,
                one_plus_weight: true,
                rope_theta: 10_000_000.0,
                weight_enc: laminar_core::dsl::QuantEncoding::Fp8E4m3,
                kv_enc: laminar_core::dsl::QuantEncoding::Fp8E4m3,
            },
            arch,
        )?,
        ModelKernelProfile::Inkling2(ink) => synthesize_inkling2_portable_programs(ink, arch)?,
        ModelKernelProfile::Mistral5(m5) => synthesize_generic_dense_programs(
            &GenericDenseProfile {
                arch_tag: "mistral5".to_owned(),
                hidden_size: m5.dim,
                intermediate_size: m5.dim * 4,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 1,
                rms_norm_eps: m5.rms_norm_eps,
                one_plus_weight: false,
                rope_theta: 1_000_000.0,
                weight_enc: laminar_core::dsl::QuantEncoding::Fp8E4m3,
                kv_enc: laminar_core::dsl::QuantEncoding::F16,
            },
            arch,
        )?,
        ModelKernelProfile::MuseGlimmer(mg) => synthesize_generic_dense_programs(
            &GenericDenseProfile {
                arch_tag: "muse_glimmer".to_owned(),
                hidden_size: mg.hidden_size,
                intermediate_size: mg.intermediate_size,
                head_dim: 128,
                num_q_heads: 32,
                num_kv_heads: 2,
                rms_norm_eps: mg.rms_norm_eps,
                one_plus_weight: true,
                rope_theta: 500_000.0,
                weight_enc: laminar_core::dsl::QuantEncoding::Nvfp4,
                kv_enc: laminar_core::dsl::QuantEncoding::Nvfp4,
            },
            arch,
        )?,
        ModelKernelProfile::GenericDense(dense) => synthesize_generic_dense_programs(dense, arch)?,
    };

    // Vulkan GLSL 4.60 emits one compute shader entry per `.comp` file; CPU C++20 emits one
    // header/TU per kernel so each kernel can be compiled or cached independently.
    Ok(programs
        .into_iter()
        .map(|program| {
            let stem = format!("{prefix}_{}", program.name);
            KernelUnit::Programs {
                stem,
                programs: vec![program],
            }
        })
        .collect())
}

fn default_portable_dense() -> GenericDenseProfile {
    GenericDenseProfile {
        arch_tag: "generic".to_owned(),
        hidden_size: 4096,
        intermediate_size: 14336,
        head_dim: 128,
        num_q_heads: 32,
        num_kv_heads: 8,
        rms_norm_eps: 1e-5,
        one_plus_weight: false,
        rope_theta: 500_000.0,
        weight_enc: laminar_core::dsl::QuantEncoding::Int4G64,
        kv_enc: laminar_core::dsl::QuantEncoding::F16,
    }
}

/// Synthesizes model-specialized declarative [`KernelProgram`]s for Inkling 2 on portable
/// targets (Metal / Vulkan / CPU) directly from `Inkling2Profile`.
fn synthesize_inkling2_portable_programs(
    ink: &Inkling2Profile,
    arch: TargetArch,
) -> anyhow::Result<Vec<KernelProgram>> {
    synthesize_generic_dense_programs(
        &GenericDenseProfile {
            arch_tag: "inkling2".to_owned(),
            hidden_size: ink.hidden_size,
            intermediate_size: ink.intermediate_size,
            head_dim: ink.head_dim,
            num_q_heads: ink.num_q_heads,
            num_kv_heads: ink.num_kv_heads,
            rms_norm_eps: ink.rms_norm_eps,
            one_plus_weight: false,
            rope_theta: 10_000.0,
            weight_enc: laminar_core::dsl::QuantEncoding::Nvfp4,
            kv_enc: laminar_core::dsl::QuantEncoding::Fp8E4m3,
        },
        arch,
    )
}

/// Synthesizes a model-specialized suite of pure declarative Laminar kernels directly from a
/// checkpoint's `config.json` dimensions and quantization settings.
pub fn synthesize_generic_dense_programs(
    cfg: &GenericDenseProfile,
    arch: TargetArch,
) -> anyhow::Result<Vec<KernelProgram>> {
    ensure!(cfg.hidden_size > 0, "hidden_size must be positive");
    ensure!(
        cfg.intermediate_size > 0,
        "intermediate_size must be positive"
    );
    ensure!(
        cfg.num_q_heads > 0
            && cfg.num_kv_heads > 0
            && cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads),
        "invalid GQA head counts: q={} kv={}",
        cfg.num_q_heads,
        cfg.num_kv_heads
    );
    let prefix = &cfg.arch_tag;
    let qkv_out = (cfg.num_q_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;

    let rms_norm = KernelBuilder::rms_norm(
        format!("{prefix}_rms_norm"),
        cfg.hidden_size,
        cfg.rms_norm_eps,
    )
    .rms_options(cfg.one_plus_weight, false)
    .adapt_for(arch)
    .build();

    let fused_add_rms = KernelBuilder::rms_norm(
        format!("{prefix}_fused_add_rms_norm"),
        cfg.hidden_size,
        cfg.rms_norm_eps,
    )
    .rms_options(cfg.one_plus_weight, true)
    .adapt_for(arch)
    .build();

    let qkv_proj = KernelBuilder::quant_gemv(
        format!("{prefix}_qkv_gemv"),
        qkv_out,
        cfg.hidden_size,
        cfg.weight_enc,
    )
    .adapt_for(arch)
    .build();

    let o_proj = KernelBuilder::quant_gemv(
        format!("{prefix}_o_proj_gemv"),
        cfg.hidden_size,
        cfg.num_q_heads * cfg.head_dim,
        cfg.weight_enc,
    )
    .epilogue(EpilogueOp::AddResidual)
    .adapt_for(arch)
    .build();

    let ffn_gate_up = KernelBuilder::swiglu_fused(
        format!("{prefix}_swiglu_gate_up"),
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.weight_enc,
    )
    .epilogue(EpilogueOp::SiluMulGate)
    .adapt_for(arch)
    .build();

    let ffn_down = KernelBuilder::quant_gemv(
        format!("{prefix}_ffn_down_gemv"),
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.weight_enc,
    )
    .epilogue(EpilogueOp::AddResidual)
    .adapt_for(arch)
    .build();

    let attn_decode = KernelBuilder::attention_decode(
        format!("{prefix}_attn_decode"),
        cfg.head_dim,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.kv_enc,
    )
    .adapt_for(arch)
    .build();

    Ok(vec![
        rms_norm,
        fused_add_rms,
        qkv_proj,
        o_proj,
        ffn_gate_up,
        ffn_down,
        attn_decode,
    ])
}
