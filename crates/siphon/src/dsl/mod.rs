//! Siphon's **Tile-Schedule Kernel DSL** and multi-backend lowerers.
//!
//! Expresses Siphon's real high-performance kernels declaratively as a [`KernelProgram`]
//! (`KernelBody` + `TileSchedule` + `Vec<EpilogueOp>`) and lowers validated schedules into:
//! - CUDA C++ for NVIDIA Ada (`sm_89`) and Blackwell (`sm_120a`)
//! - Apple Silicon Metal Shading Language (MSL 3.x)
//! - Vulkan 1.3 GLSL 4.60 (`GL_KHR_shader_subgroup_arithmetic` + `GL_KHR_cooperative_matrix`)
//! - C++20 host CPU SIMD (AVX-512, AVX2+FMA, ARM NEON)

pub mod epilogue;
pub mod ext;
pub mod lower_cpu;
pub mod lower_cuda;
pub mod lower_metal;
pub mod lower_vulkan;
pub mod presets;
pub mod schedule;
pub mod spec;
pub mod stdlib;

use serde::{Deserialize, Serialize};

pub use epilogue::{EpilogueContext, EpilogueOp, EpilogueRequirements};
pub use ext::{CustomKernelOp, InlineTarget};
pub use presets::{PRESET_NAMES, all_presets, preset_by_name};
pub use schedule::{
    CUDA_MAX_SMEM_BYTES, LoadPolicy, METAL_MAX_SMEM_BYTES, MmaInst, OccupancyContract, PdlPolicy,
    PdlTrigger, ReduceScope, TargetArch, TileSchedule, VULKAN_MAX_SMEM_BYTES,
};
pub use spec::{ArgRole, KernelArgSpec, KernelBody, KernelProgram, MemLayout, QuantEncoding};
pub use stdlib::{
    KernelStdlib, STDLIB_CUSTOM_NAMES, STDLIB_PATH_ENV, StdlibEntry, StdlibOrigin,
    all_stdlib_custom_kernels, stdlib_flash_decode_splitkv, stdlib_q4_g64_affine_gemv,
    stdlib_qwen4_experts_down_combine_nvfp4_decode,
};

/// Emitted backend source artifact and launch metadata returned by all DSL lowerers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedKernelSource {
    /// Logical program name from [`KernelProgram::name`].
    pub program_name: String,
    /// Target architecture that generated this source.
    pub arch: TargetArch,
    /// File extension without leading dot (`"cu"`, `"metal"`, `"comp"`, `"cpp"`).
    pub file_ext: String,
    /// Entry-point function/kernel symbol name.
    pub entry_symbol: String,
    /// Complete emitted kernel source text.
    pub source: String,
    /// Suggested compiler flags for NVRTC / nvcc / metal / glslangValidator / clang++.
    pub compile_flags: Vec<String>,
    /// Suggested launch grid `[x, y, z]`.
    pub launch_grid: [u32; 3],
    /// Suggested launch block / threadgroup / workgroup `[x, y, z]`.
    pub launch_block: [u32; 3],
    /// Dynamic shared/threadgroup memory allocation in bytes.
    pub dynamic_smem_bytes: usize,
    /// `true` when the emitted kernel upholds Siphon's PDL pointer & wait ordering invariants.
    pub pdl_safe: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_program_json_round_trip() {
        for preset in all_presets() {
            let json = preset.to_json_pretty().expect("serialize preset to JSON");
            let parsed = KernelProgram::from_json(&json).expect("deserialize preset from JSON");
            assert_eq!(preset, parsed, "round-trip mismatch for {}", preset.name);
        }
    }

    #[test]
    fn schedule_validation_rejects_blackwell_features_on_sm89_and_adapts_cleanly() {
        let mut prog = presets::qwen4_nvfp4_gemv_k2048();
        // Preset has PDL enabled -> must fail on sm_89 without adapt.
        let err = prog
            .validate(TargetArch::CudaSm89)
            .expect_err("PDL must be rejected on sm_89");
        assert!(
            err.to_string().contains("PDL"),
            "unexpected sm_89 PDL error: {err}"
        );

        // TMA must be rejected on sm_89.
        prog.schedule.pdl = PdlPolicy::disabled();
        prog.schedule.load_policy = LoadPolicy::TmaBulk;
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // Blackwell FP4 MMA must be rejected on sm_89.
        prog.schedule.load_policy = LoadPolicy::CpAsync;
        prog.schedule.mma = MmaInst::CudaMxf4Nvf4Sm120;
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // Cluster reduction must be rejected on sm_89.
        prog.schedule.mma = MmaInst::None;
        prog.schedule.reduce_scope = ReduceScope::Cluster { size: 4 };
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // adapt_for_arch(CudaSm89) must cleanly lower everything so validate() succeeds.
        let mut full_blackwell = presets::qwen4_nvfp4_gemv_k2048();
        full_blackwell.schedule.load_policy = LoadPolicy::TmaBulk;
        full_blackwell.schedule.mma = MmaInst::CudaMxf4Nvf4Sm120;
        full_blackwell.schedule.reduce_scope = ReduceScope::Cluster { size: 8 };
        let adapted = full_blackwell.adapted_for(TargetArch::CudaSm89);
        adapted
            .validate(TargetArch::CudaSm89)
            .expect("adapted sm_89 schedule must validate cleanly");
        assert!(!adapted.schedule.pdl.enabled);
        assert_eq!(adapted.schedule.load_policy, LoadPolicy::CpAsync);
        assert_eq!(adapted.schedule.reduce_scope, ReduceScope::Block);
    }

    #[test]
    fn schedule_validation_catches_smem_preload_threads_vec_and_spills() {
        let base = presets::qwen4_bf16_tiled_gemm_verify();

        // preload_stages > stages
        let mut bad_preload = base.clone();
        bad_preload.schedule.preload_stages = bad_preload.schedule.stages + 1;
        assert!(bad_preload.validate(TargetArch::CudaSm120a).is_err());

        // block_threads not a multiple of 32
        let mut bad_threads = base.clone();
        bad_threads.schedule.block_threads = 100;
        assert!(bad_threads.validate(TargetArch::CudaSm120a).is_err());

        // non-power-of-two vec_bytes
        let mut bad_vec = base.clone();
        bad_vec.schedule.vec_bytes = 12;
        assert!(bad_vec.validate(TargetArch::CudaSm120a).is_err());

        // max_spills > 0
        let mut bad_spills = base.clone();
        bad_spills.schedule.occupancy.max_spills = 16;
        assert!(bad_spills.validate(TargetArch::CudaSm120a).is_err());

        // SMEM overflow on CUDA (> 99 KB)
        let mut bad_cuda_smem = base.clone();
        bad_cuda_smem.schedule.occupancy.max_dynamic_smem = CUDA_MAX_SMEM_BYTES + 1024;
        assert!(bad_cuda_smem.validate(TargetArch::CudaSm120a).is_err());
        assert!(bad_cuda_smem.validate(TargetArch::CudaSm89).is_err());

        // SMEM overflow on Metal (> 32 KB)
        let mut bad_metal_smem = base.adapted_for(TargetArch::Metal);
        bad_metal_smem.schedule.occupancy.max_dynamic_smem = METAL_MAX_SMEM_BYTES + 1024;
        assert!(bad_metal_smem.validate(TargetArch::Metal).is_err());
    }

    #[test]
    fn pdl_safety_audit_forbids_restrict_on_activations_and_orders_wait_after_preload() {
        let pdl_presets = [
            presets::qwen4_nvfp4_gemv_k2048(),
            presets::qwen4_nvfp4_gate_up_swiglu(),
            presets::qwen4_rms_norm_quant_mxfp8(),
            presets::qwen4_moe_down_combine_nvfp4(),
        ];

        for preset in pdl_presets {
            assert!(preset.schedule.pdl.enabled);
            let emitted = preset
                .emit(TargetArch::CudaSm120a)
                .expect("PDL preset must emit cleanly on sm_120a");
            assert!(emitted.pdl_safe);

            // Extract the kernel parameter list between `void <sym>(` and `) {`.
            let sig_start = emitted
                .source
                .find(&format!("void {}(", emitted.entry_symbol))
                .expect("kernel signature must exist");
            let sig_rest = &emitted.source[sig_start..];
            let sig_end = sig_rest.find(") {").expect("kernel parameter list end");
            let params_block = &sig_rest[..sig_end];

            // Verify ActivationIn / Metadata pointers NEVER have `__restrict__`.
            for forbidden in [
                "__restrict__ x",
                "__restrict__ residual",
                "__restrict__ expert_in",
                "__restrict__ expert_ids",
                "__restrict__ expert_weights",
            ] {
                assert!(
                    !params_block.contains(forbidden),
                    "PDL violation in {}: found `{forbidden}` in signature:\n{params_block}",
                    preset.name
                );
            }

            // Never emit `.nc` global loads in PDL-active kernels.
            assert!(
                !emitted.source.contains("ld.global.nc"),
                "PDL violation in {}: emitted non-coherent ld.global.nc",
                preset.name
            );

            // Verify branch-guarded `pdl_wait()` is emitted.
            assert!(
                emitted.source.contains("if (pdl_active)")
                    && emitted.source.contains("siphon_dsl::pdl_wait();"),
                "PDL kernel {} must emit branch-guarded pdl_wait()",
                preset.name
            );

            // For presets with weight preload before wait, verify preload appears BEFORE pdl_wait()
            // and activation SMEM staging appears AFTER pdl_wait().
            if matches!(
                preset.body,
                KernelBody::QuantGemv { .. } | KernelBody::SwiGluFused { .. }
            ) {
                let kernel_body = &sig_rest[sig_end..];
                let preload_pos = kernel_body
                    .find("load_weight_evict")
                    .expect("weight preload must appear");
                let wait_pos = kernel_body
                    .find("siphon_dsl::pdl_wait();")
                    .expect("pdl_wait must appear");
                let act_pos = kernel_body
                    .find("siphon_dsl::load_act_f32(x,")
                    .expect("activation load must appear");
                assert!(
                    preload_pos < wait_pos && wait_pos < act_pos,
                    "PDL ordering violated in {}: preload={preload_pos}, wait={wait_pos}, act={act_pos}",
                    preset.name
                );
            }
        }
    }

    #[test]
    fn all_presets_emit_cleanly_across_all_five_backend_families() {
        let targets = [
            TargetArch::CudaSm89,
            TargetArch::CudaSm120a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
            TargetArch::CpuAvx512,
            TargetArch::CpuAvx2,
        ];

        for preset in all_presets() {
            for arch in targets {
                let adapted = preset.adapted_for(arch);
                let emitted = adapted.emit(arch).unwrap_or_else(|e| {
                    panic!("failed to emit preset {} for {arch}: {e:#}", preset.name)
                });
                assert_ne!(emitted.source, "");
                assert_eq!(emitted.arch, arch);
                assert_eq!(emitted.file_ext, arch.file_ext());

                match arch {
                    TargetArch::CudaSm89 => {
                        assert!(emitted.source.contains("e2m1x2_to_f16x2_sm89"));
                        assert!(emitted.source.contains("__launch_bounds__"));
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                    }
                    TargetArch::CudaSm120a => {
                        assert!(emitted.source.contains("cvt.rn.f16x2.e2m1x2"));
                        assert!(
                            emitted
                                .source
                                .contains("createpolicy.fractional.L2::evict_first")
                        );
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                    }
                    TargetArch::Metal => {
                        assert!(emitted.source.contains("#include <metal_stdlib>"));
                        assert!(emitted.source.contains("kernel void "));
                    }
                    TargetArch::VulkanCoopMat => {
                        assert!(emitted.source.contains("#version 460"));
                        assert!(emitted.source.contains("GL_KHR_shader_subgroup_arithmetic"));
                    }
                    TargetArch::CpuAvx512 => {
                        assert!(emitted.source.contains("avx512f,avx512vl"));
                        assert!(emitted.source.contains("_mm512_fmadd_ps"));
                    }
                    TargetArch::CpuAvx2 => {
                        assert!(emitted.source.contains("avx2,fma"));
                        assert!(emitted.source.contains("_mm256_fmadd_ps"));
                    }
                    TargetArch::CpuNeon => {
                        assert!(emitted.source.contains("#include <arm_neon.h>"));
                        assert!(emitted.source.contains("vfmaq_f32"));
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_tiled_gemm_emits_cp_async_and_bf16_mma() {
        let gemm = presets::qwen4_bf16_tiled_gemm_verify();
        for arch in [TargetArch::CudaSm89, TargetArch::CudaSm120a] {
            let emitted = gemm.emit(arch).expect("BF16 tiled GEMM must emit");
            assert!(emitted.source.contains("cp.async.cg.shared.global"));
            assert!(
                emitted
                    .source
                    .contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
            );
            assert!(emitted.source.contains("siphon_dsl::cp_async16_cg"));
            assert!(emitted.source.contains("siphon_dsl::mma_bf16_m16n8k16"));
        }

        let metal = gemm
            .adapted_for(TargetArch::Metal)
            .emit(TargetArch::Metal)
            .expect("Metal GEMM");
        assert!(metal.source.contains("simdgroup_float8x8"));
        assert!(metal.source.contains("simdgroup_multiply_accumulate"));

        let vulkan = gemm
            .adapted_for(TargetArch::VulkanCoopMat)
            .emit(TargetArch::VulkanCoopMat)
            .expect("Vulkan coopmat GEMM");
        assert!(vulkan.source.contains("GL_KHR_cooperative_matrix"));
        assert!(vulkan.source.contains("coopMatMulAdd"));
        // MatC must NOT be `writeonly` because AddResidual reads it back.
        assert!(!vulkan.source.contains("writeonly buffer MatC"));
    }

    #[test]
    fn recurrent_gdn_step_emits_cleanly_across_all_backends() {
        let gdn = KernelProgram {
            name: "qwen4_gdn_recurrent_step".to_owned(),
            body: KernelBody::RecurrentGdnStep {
                head_dim: 128,
                num_heads: 16,
                state_enc: QuantEncoding::F32,
            },
            schedule: TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy::disabled(),
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                occupancy: OccupancyContract::default(),
            },
            epilogue: vec![EpilogueOp::Clamp {
                min: -32.0,
                max: 32.0,
            }],
            description: "Gated DeltaNet recurrent state update".to_owned(),
        };

        for arch in TargetArch::ALL {
            let emitted = gdn
                .adapted_for(arch)
                .emit(arch)
                .expect("GDN recurrent step must emit cleanly");
            assert_ne!(emitted.source, "");
        }
    }

    #[test]
    fn blackwell_mxf4nvf4_tc_gemm_and_cluster16_gemv_emit_genuine_ptx_and_sm89_fallbacks() {
        assert_eq!(PRESET_NAMES.len(), 9);
        assert_eq!(all_presets().len(), 9);

        // 1. Blackwell mxf4nvf4 Tensor Core GEMM
        let tc = presets::qwen4_nvfp4_tc_gemm_sm120();
        let tc_sm120 = tc
            .emit(TargetArch::CudaSm120a)
            .expect("mxf4nvf4 GEMM must emit on sm_120a");
        assert!(tc_sm120.source.contains(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        ));
        assert!(tc_sm120.source.contains("e2m1.f32.ue4m3"));
        assert!(
            tc_sm120
                .source
                .contains("siphon_dsl::mma_mxf4nvf4_m16n8k64")
        );
        assert!(tc_sm120.source.contains("cp.async.cg.shared.global"));
        assert!(tc_sm120.source.contains("#if !SIPHON_SM89"));

        let tc_sm89 = tc
            .adapted_for(TargetArch::CudaSm89)
            .emit(TargetArch::CudaSm89)
            .expect("adapted mxf4nvf4 GEMM must emit on sm_89");
        assert!(tc_sm89.source.contains("e2m1x2_to_f16x2_sm89"));
        assert!(tc_sm89.source.contains("__hfma2"));

        // 2. Blackwell cluster16 DSMEM cross-CTA GEMV
        let c16 = presets::qwen4_nvfp4_gemv_cluster16_sm120();
        let c16_sm120 = c16
            .emit(TargetArch::CudaSm120a)
            .expect("cluster16 GEMV must emit on sm_120a");
        assert!(c16_sm120.source.contains("SIPHON_CLUSTER16_DIMS(16)"));
        assert!(c16_sm120.source.contains("mov.u32 %0, %%cluster_ctarank;"));
        assert!(c16_sm120.source.contains("mapa.shared::cluster.u32"));
        assert!(c16_sm120.source.contains("ld.shared::cluster.f32"));
        assert!(
            c16_sm120
                .source
                .contains("barrier.cluster.arrive.release.aligned;")
        );
        assert!(
            c16_sm120
                .source
                .contains("barrier.cluster.wait.acquire.aligned;")
        );
        assert!(
            c16_sm120
                .source
                .contains("#if !SIPHON_SM89 && SIPHON_CLUSTER16")
        );
        assert!(c16_sm120.launch_grid[0].is_multiple_of(16));

        let c16_sm89 = c16
            .adapted_for(TargetArch::CudaSm89)
            .emit(TargetArch::CudaSm89)
            .expect("adapted cluster16 GEMV must emit on sm_89");
        assert!(
            !c16_sm89
                .source
                .contains("SIPHON_CLUSTER16_DIMS(16) __launch_bounds__")
        );
    }

    #[test]
    fn qwen4_experts_gate_up_nvfp4_decode_matches_exact_dropin_abi_and_pdl_safety() {
        let prog = presets::qwen4_experts_gate_up_nvfp4_decode();
        let sm120 = prog
            .emit(TargetArch::CudaSm120a)
            .expect("drop-in preset must emit on sm_120a");
        assert_eq!(sm120.entry_symbol, "qwen4_experts_gate_up_nvfp4_decode");
        assert_eq!(sm120.launch_grid, [1024, 1, 1]);
        assert_eq!(sm120.launch_block, [128, 1, 1]);
        assert_eq!(sm120.dynamic_smem_bytes, 0);
        assert!(sm120.pdl_safe);
        assert!(!sm120.source.contains("ld.global.nc"));

        let sig_start = sm120
            .source
            .find("void qwen4_experts_gate_up_nvfp4_decode(")
            .expect("drop-in signature must exist");
        let sig_rest = &sm120.source[sig_start..];
        let sig_end = sig_rest.find(") {").expect("signature end");
        let params_block = &sig_rest[..sig_end];
        for expected in [
            "const __nv_bfloat16* x,",
            "const int32_t* topk_ids,",
            "const uint8_t* __restrict__ gate_w,",
            "const uint8_t* __restrict__ gate_s,",
            "const float* __restrict__ gate_s2,",
            "const uint8_t* __restrict__ up_w,",
            "const uint8_t* __restrict__ up_s,",
            "const float* __restrict__ up_s2,",
            "__nv_bfloat16* __restrict__ mid,",
            "int top_k,",
            "int inter,",
            "int hidden",
        ] {
            assert!(
                params_block.contains(expected),
                "missing expected drop-in ABI param `{expected}` in:\n{params_block}"
            );
        }
        assert!(!params_block.contains("__restrict__ x"));
        assert!(!params_block.contains("__restrict__ topk_ids"));

        let body = &sig_rest[sig_end..];
        let wait_pos = body.find("siphon_dsl::pdl_wait();").expect("pdl_wait");
        let trig_pos = body
            .find("siphon_dsl::pdl_trigger();")
            .expect("pdl_trigger");
        let topk_pos = body.find("topk_ids[slot]").expect("topk_ids load");
        assert!(wait_pos < trig_pos && trig_pos < topk_pos);
        assert!(!body.contains("__shared__"));
        assert!(!body.contains("__syncthreads"));

        // Verify backward-compatible JSON deserialization when `grouped_experts` is omitted.
        let legacy_json = presets::qwen4_nvfp4_gate_up_swiglu()
            .to_json_pretty()
            .expect("serialize legacy swiglu");
        assert!(!legacy_json.contains("grouped_experts"));
        let parsed = KernelProgram::from_json(&legacy_json).expect("deserialize legacy swiglu");
        assert_eq!(parsed, presets::qwen4_nvfp4_gate_up_swiglu());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all 3 stdlib custom kernels, PDL __restrict__ stripping, and min_sm checks."
    )]
    fn custom_kernel_op_emits_across_all_backends_and_enforces_pdl_and_min_sm() {
        use std::collections::BTreeMap;

        // 1. Verify all 3 self-hosted stdlib CustomKernelOp programs emit across all 7 TargetArchs.
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);
        for name in STDLIB_CUSTOM_NAMES {
            let entry = stdlib.entry(name).expect("stdlib custom kernel exists");
            assert_eq!(entry.origin, StdlibOrigin::StdlibCustom);
            for arch in TargetArch::ALL {
                let adapted = entry.program.adapted_for(arch);
                let emitted = adapted.emit(arch).unwrap_or_else(|e| {
                    panic!("stdlib custom kernel {name} failed on {arch}: {e:#}")
                });
                assert_ne!(emitted.source, "");
                assert_eq!(emitted.arch, arch);
                assert!(emitted.pdl_safe);
            }
        }

        // 2. Verify PDL safety on stdlib_qwen4_experts_down_combine_nvfp4_decode:
        //    exact ABI symbol name, NO __restrict__ on ActivationIn/Metadata, 40-load preload before pdl_wait().
        let dc = stdlib_qwen4_experts_down_combine_nvfp4_decode();
        let dc_sm120 = dc
            .emit(TargetArch::CudaSm120a)
            .expect("down_combine emits on sm_120a");
        assert_eq!(
            dc_sm120.entry_symbol,
            "qwen4_experts_down_combine_nvfp4_decode"
        );
        let sig_start = dc_sm120
            .source
            .find("void qwen4_experts_down_combine_nvfp4_decode(")
            .expect("exact drop-in signature");
        let sig_rest = &dc_sm120.source[sig_start..];
        let sig_end = sig_rest.find(") {").expect("signature end");
        let params = &sig_rest[..sig_end];
        for forbidden in [
            "__restrict__ mid",
            "__restrict__ topk_ids",
            "__restrict__ topk_weights",
            "__restrict__ shared_out",
            "__restrict__ shared_gate",
        ] {
            assert!(
                !params.contains(forbidden),
                "PDL violation: found `{forbidden}` in:\n{params}"
            );
        }
        for required in [
            "const uint8_t* __restrict__ down_w",
            "const uint8_t* __restrict__ down_s",
            "const float* __restrict__ down_s2",
        ] {
            assert!(
                params.contains(required),
                "missing expected read-only restrict param `{required}` in:\n{params}"
            );
        }
        assert!(!dc_sm120.source.contains("ld.global.nc"));
        let body = &sig_rest[sig_end..];
        let preload_pos = body.find("load_weight_u2_evict").expect("weight preload");
        let wait_pos = body.find("siphon_dsl::pdl_wait();").expect("pdl_wait");
        let mid_pos = body.find("dot16_e2m1_bf16(mp,").expect("mid consumer");
        assert!(preload_pos < wait_pos && wait_pos < mid_pos);

        // 3. Verify min_sm = 120 custom PTX kernel is rejected on sm_89 and accepted on sm_120a,
        //    and auto-wraps pdl_wait() + strips __restrict__ on ActivationIn!
        let mut sm120_only_targets = BTreeMap::new();
        sm120_only_targets.insert(
            "cuda".to_owned(),
            InlineTarget::CudaPtx {
                min_sm: 120,
                includes: Vec::new(),
                helper_code: String::new(),
                body_code: "    out[threadIdx.x] = act_in[threadIdx.x] * weight[threadIdx.x];"
                    .to_owned(),
                uses_pdl: true,
            },
        );
        let custom_sm120 = KernelProgram {
            name: "custom_tcgen05_probe".to_owned(),
            body: KernelBody::Custom(CustomKernelOp {
                op_name: "custom_tcgen05_probe".to_owned(),
                args: vec![
                    KernelArgSpec {
                        name: "weight".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: true,
                    },
                    KernelArgSpec {
                        name: "act_in".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: true,
                    },
                    KernelArgSpec {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: false,
                    },
                ],
                scalar_params: Vec::new(),
                grid_expr: [1, 1, 1],
                smem_bytes: 0,
                targets: sm120_only_targets,
                doc: "Blackwell-only custom PTX probe".to_owned(),
            }),
            schedule: TileSchedule {
                block_threads: 32,
                rows_per_warp: 1,
                tile_m: 1,
                tile_n: 32,
                tile_k: 32,
                split_k: 1,
                vec_bytes: 16,
                unroll: 1,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy {
                    enabled: true,
                    wait_after_preload: false,
                    trigger: PdlTrigger::AfterStore,
                },
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                occupancy: OccupancyContract::default(),
            },
            epilogue: Vec::new(),
            description: "Blackwell-only min_sm=120 test".to_owned(),
        };
        let err = custom_sm120
            .adapted_for(TargetArch::CudaSm89)
            .validate(TargetArch::CudaSm89)
            .expect_err("min_sm=120 must be rejected on sm_89");
        assert!(err.to_string().contains("min_sm") || err.to_string().contains("SM >= 120"));

        let emitted = custom_sm120
            .emit(TargetArch::CudaSm120a)
            .expect("min_sm=120 emits on sm_120a");
        assert!(emitted.source.contains("const float* __restrict__ weight"));
        assert!(!emitted.source.contains("__restrict__ act_in"));
        assert!(emitted.source.contains("siphon_dsl::pdl_wait();"));
        assert!(emitted.source.contains("siphon_dsl::pdl_trigger();"));
    }

    #[test]
    fn kernel_stdlib_json_export_and_reload_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "siphon_dsl_stdlib_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let original = KernelStdlib::with_builtins();
        assert_eq!(original.len(), 12);

        let exported = original
            .export_json_dir(&dir)
            .expect("export stdlib JSON dir");
        assert_eq!(exported, 12);

        let mut reloaded = KernelStdlib::new();
        let loaded = reloaded.load_dir(&dir).expect("load stdlib JSON dir");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(loaded, 12);
        assert_eq!(reloaded.names(), original.names());

        for name in original.names() {
            assert_eq!(
                original.get(name),
                reloaded.get(name),
                "JSON round-trip mismatch for stdlib kernel {name}"
            );
            assert_eq!(
                reloaded.entry(name).expect("entry").origin,
                StdlibOrigin::ExternalJson
            );
        }
    }
}
