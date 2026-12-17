//! Build-time CUDA source emission from pinned `laminar-core` stdlib suites.
//!
//! Emits self-contained `.cu` bundles into `OUT_DIR` so `build/cubins.rs` compiles them in
//! parallel through the `nvcc` pipeline and folds them into `SIPHON_KERNELS_HASH`:
//! - `laminar_hint4.cu`: all 26 HINT4L/HINT4XL kernels
//! - `laminar_qwen4.cu`: all 47 Qwen 4 hot-decode/batch kernels bound by `laminar_bindings.rs`
//! - `qwen4_{experts,vision,gdn,hc,misc,moe,mtp,qsa,wave3a}.cu`: all 231 remaining Qwen 4 kernels
//!   split into 9 parallel translation units (replacing the legacy 25.5K-line `qwen4*.cu` files).

use std::{
    fs,
    path::{Path, PathBuf},
};

use laminar_core::dsl::{
    STDLIB_CUDA_MODULES, TargetArch, embedded_program, emit_cuda_bundle, emit_cuda_stdlib_module,
};

/// All 26 HINT4L and HINT4XL kernels emitted directly from Laminar `stdlib/hint4_kernels.lam`
/// and `stdlib/int8_kernels.lam`.
const HINT4_KERNELS: &[&str] = &[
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

/// All 47 Qwen 4 kernels bound by `src/ops/qwen4/laminar_bindings.rs`, emitted directly from
/// Laminar's embedded Qwen 4 suites on both `sm_89` and `sm_120a`.
const QWEN4_KERNELS: &[&str] = &[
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

const QWEN4_EXPERTS_KERNELS: &[&str] = &[
    "qwen4_expert_group",
    "qwen4_experts_combine_shared",
    "qwen4_experts_down_fp8_b128_grouped",
    "qwen4_experts_down_nvfp4_grouped",
    "qwen4_experts_down_nvfp4_tc",
    "qwen4_experts_gate_up_fp8_b128_grouped",
    "qwen4_experts_gate_up_nvfp4_grouped",
    "qwen4_experts_gate_up_nvfp4_tc",
    "qwen4_quantize_rows_nvfp4",
];

const QWEN4_VISION_KERNELS: &[&str] = &[
    "qwen4_vision_add_bias",
    "qwen4_vision_attention",
    "qwen4_vision_embed",
    "qwen4_vision_f32_to_bf16",
    "qwen4_vision_gelu_erf",
    "qwen4_vision_gelu_tanh",
    "qwen4_vision_qkv_rope",
    "qwen4_vision_residual_norm",
];

const QWEN4_GDN_KERNELS: &[&str] = &[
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

const QWEN4_HC_KERNELS: &[&str] = &[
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

const QWEN4_MISC_KERNELS: &[&str] = &[
    "qwen4_compare_logprobs_f32",
    "qwen4_embed_only",
    "qwen4_embed_repeat",
    "qwen4_log_softmax_eval",
    "qwen4_mtp_fuse_add",
    "qwen4_project_out_basis",
    "qwen4_scale_f32_to_bf16",
    "qwen4_scatter_hyper",
];

const QWEN4_MOE_KERNELS: &[&str] = &[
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

const QWEN4_MTP_KERNELS: &[&str] = &[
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

const QWEN4_QSA_KERNELS: &[&str] = &[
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

const QWEN4_WAVE3A_KERNELS: &[&str] = &[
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

/// Emits Laminar CUDA translation units into `out_dir` for `arch`, returning `(stem, source_path)`
/// pairs ready to compile into cubins in parallel.
pub(super) fn emit_bundles(out_dir: &Path, arch: &str) -> Vec<(String, PathBuf)> {
    let target_arch = match arch {
        "sm_75" => TargetArch::CudaSm75,
        "sm_80" => TargetArch::CudaSm80,
        "sm_86" => TargetArch::CudaSm86,
        "sm_89" => TargetArch::CudaSm89,
        "sm_90a" | "sm_90" => TargetArch::CudaSm90a,
        _ => TargetArch::CudaSm120a,
    };

    let mut bundles = vec![
        emit_one(out_dir, "laminar_hint4", HINT4_KERNELS, target_arch),
        emit_one(out_dir, "laminar_qwen4", QWEN4_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_experts", QWEN4_EXPERTS_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_vision", QWEN4_VISION_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_gdn", QWEN4_GDN_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_hc", QWEN4_HC_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_misc", QWEN4_MISC_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_moe", QWEN4_MOE_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_mtp", QWEN4_MTP_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_qsa", QWEN4_QSA_KERNELS, target_arch),
        emit_one(out_dir, "qwen4_wave3a", QWEN4_WAVE3A_KERNELS, target_arch),
    ];
    for &stem in STDLIB_CUDA_MODULES {
        let source = emit_cuda_stdlib_module(stem, target_arch).unwrap_or_else(|err| {
            panic!("laminar emit_cuda_stdlib_module({stem}, {target_arch}) failed: {err}")
        });
        let path = out_dir.join(format!("{stem}.cu"));
        write_if_changed(&path, source.as_bytes());
        bundles.push((stem.to_owned(), path));
    }
    bundles
}

fn emit_one(out_dir: &Path, stem: &str, names: &[&str], arch: TargetArch) -> (String, PathBuf) {
    let programs: Vec<_> = names
        .iter()
        .map(|name| {
            embedded_program(name)
                .unwrap_or_else(|| panic!("laminar-core missing embedded kernel `{name}`"))
        })
        .collect();
    let source = emit_cuda_bundle(&programs, arch)
        .unwrap_or_else(|err| panic!("laminar emit_cuda_bundle({stem}, {arch}) failed: {err}"));
    let path = out_dir.join(format!("{stem}.cu"));
    write_if_changed(&path, source.as_bytes());
    (stem.to_owned(), path)
}

fn write_if_changed(path: &Path, contents: &[u8]) {
    if fs::read(path).ok().as_deref() == Some(contents) {
        return;
    }
    fs::write(path, contents).unwrap_or_else(|err| panic!("writing {}: {err}", path.display()));
}
