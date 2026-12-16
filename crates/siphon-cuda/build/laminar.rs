//! Build-time CUDA source emission from pinned `laminar-core` stdlib suites.
//!
//! Emits self-contained `.cu` bundles into `OUT_DIR` so `build/cubins.rs` compiles them through
//! the same parallel `nvcc` pipeline and folds them into `SIPHON_KERNELS_HASH`:
//! - `laminar_hint4.cu` (emitted on both `sm_89` and `sm_120a`): all 24 HINT4L/HINT4XL kernels
//!   (prefill TC GEMM, grouped MoE prefill, H256 quant/rot/repack, W4A16/dp4a `B = 1` MoE decode).
//! - `laminar_qwen4.cu` (emitted on both `sm_89` and `sm_120a`): all 47 Qwen 4 kernels bound by
//!   `src/ops/qwen4/laminar_bindings.rs`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use laminar_core::dsl::{TargetArch, embedded_program, emit_cuda_bundle};

/// All 24 HINT4L and HINT4XL kernels emitted directly from Laminar `stdlib/hint4_kernels.lam`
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

/// Emits Laminar CUDA translation units into `out_dir` for `arch`, returning `(stem, source_path)`
/// pairs ready to compile into cubins.
pub(super) fn emit_bundles(out_dir: &Path, arch: &str) -> Vec<(String, PathBuf)> {
    let target_arch = match arch {
        "sm_75" => TargetArch::CudaSm75,
        "sm_80" => TargetArch::CudaSm80,
        "sm_86" => TargetArch::CudaSm86,
        "sm_89" => TargetArch::CudaSm89,
        "sm_90a" | "sm_90" => TargetArch::CudaSm90a,
        _ => TargetArch::CudaSm120a,
    };

    vec![
        emit_one(out_dir, "laminar_hint4", HINT4_KERNELS, target_arch),
        emit_one(out_dir, "laminar_qwen4", QWEN4_KERNELS, target_arch),
    ]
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
