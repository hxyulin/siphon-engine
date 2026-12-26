//! Cross-platform Laminar kernel build API (Mode A) and model-driven JIT cache (Mode B).
//!
//! Consumes `laminar-core` directly as a Rust crate dependency (no external CLI binary required)
//! across all Siphon engine targets:
//! - **Mode A (build-time AOT):** Called from Cargo `build.rs` scripts (`siphon-runtime`,
//!   `siphon-vulkan`, `siphon-cpu`, and Apple Silicon Metal) to emit device sources and typed
//!   Rust host bindings into `OUT_DIR`.
//! - **Mode B (runtime model-driven JIT):** Inspects `<model_dir>/config.json`, synthesizes only
//!   the kernels that checkpoint requires, compiles & caches binaries (`.cubin`, `.metallib`,
//!   `.spv`) in a content-addressed disk cache, and emits a `manifest.json` loadable directly by
//!   `siphon-runtime::jit::JitRegistry`.

pub mod catalog;
pub mod emit;
pub mod jit;
pub mod nvrtc;
pub mod profile;
pub mod target;
pub mod tune;

pub use catalog::{
    CANONICAL_KERNELS, KernelUnit, MISTRAL5_KERNELS, canonical_bundle_spec_for_arch_spec,
    canonical_bundle_spec_for_dsv41, canonical_bundle_spec_for_generic_decoder,
    canonical_bundle_spec_for_generic_decoder_with_options, canonical_bundle_spec_for_muse_glimmer,
    canonical_programs_for_bundle, emit_canonical_cuda_bundle, emit_canonical_metal_bundle,
    emit_mistral5_metal_source, emit_muse_glimmer_metal_source, plan_units,
    plan_units_for_arch_spec, synthesize_arch_spec_programs, synthesize_generic_dense_programs,
};
pub use emit::{
    EmittedUnit, MetalAotBundle, build_metal_aot, compile_metal_library, compile_vulkan_spirv,
    emit_rust_host_bindings, emit_sources, emit_sources_with_recipes, lower_lam_file_to_metal,
};
pub use jit::{CachedKernelArtifact, ENV_KERNEL_CACHE, JitBuildReport, KernelJitCache};
pub use laminar_core::dsl::canonical::canonical_written_buf_mask;
pub use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CANONICAL_METAL4_AUX_KERNEL_NAMES, CANONICAL_METAL4_KERNEL_NAMES,
    COLLECTIVE_CUDA_KERNEL_NAMES, CanonicalAttentionKind, CanonicalBundleSpec,
    CanonicalKvPrecision, CanonicalMoeKind, CanonicalWeightPrecision, DOSA_INDEXER_KERNEL_NAMES,
    KernelAbi, KernelAbiParam, KernelLaunchMeta, LaminarBf16GemmScaleFastParams,
    LaminarBf16GemmScaleM4Params, LaminarFp8GateUp2rH4Params, LaminarFp8GateUpM4Params,
    LaminarFp8Gemm4rH4Params, LaminarFp8Gemm4rH4RopeParams, LaminarFp8GemmM4Params,
    LaminarFp8GemmM4RopeParams, LaminarFwht256Params, LaminarGroupedFp8M4Params,
    LaminarGroupedFp84rH4Params, LaminarGroupedNvfp4M4Params, LaminarGroupedNvfp44rParams,
    LaminarInt8RowwiseAddBaseParams, LaminarInt8RowwiseM4Params, LaminarMhcPostPreRmsParams,
    LaminarMhcProjM4Params, LaminarNvfp4GateUp2rParams, LaminarNvfp4GateUpM4Params,
    LaminarNvfp4Gemm4rParams, LaminarNvfp4Gemm4rRopeParams, LaminarNvfp4GemmM4Params,
    LaminarNvfp4GemmM4RopeParams, LaminarSparseKvAttnNvfp4M4Params, LaminarT16GatherSortedParams,
    LaminarT16PrefillGuParams, LaminarT16PrefillW2Params, LaminarT16SlotCombineParams,
    LaminarT16VerifyGuParams, LaminarT16VerifyW2Params, LaminarWkvNormRopeSwaNvfp4Params,
    LoweredBackend, Metal4FastPathFlags, QTIP_GAUSS_LUT_256_F16_BITS, ScalarParam,
    T16_GAUSS_INV_RMS_F32, T16_GAUSS_INV_RMS_F64, T16_GAUSS_LUT_256_I8, T16_GAUSS_S10_FLAG,
    T16_GAUSS_S12_FLAG, T16_INV_RMS_F32, T16_INV_RMS_F64, T16_METAL_PAIR_LUT_MAGIC,
    T16_METAL_PAIR12_I8_LUT_MAGIC, T16_METAL_PAIR12_LUT_MAGIC, T16_METAL_QUAD_LUT_MAGIC, T16_MUL,
    T16_S12_STATE_BITS, T16_SCALE_UE4M4_FLAG, T16_STATE_BITS, TURBOQUANT_KERNEL_NAMES, TargetArch,
    build_t12_metal_pair_lut_16k_i8_raw_bytes, build_t12_metal_pair_lut_32k_raw_bytes,
    build_t12_metal_pair_lut_bytes, build_t12_metal_pair_lut_i8_bytes, build_t16_metal_lut_bytes,
    build_t16_metal_lut_bytes_gauss, build_t16_metal_pair_lut_8k_raw_bytes,
    build_t16_metal_pair_lut_8k_raw_bytes_gauss, build_t16_metal_pair_lut_bytes,
    build_t16_metal_pair_lut_bytes_gauss, canonical_core_programs,
    emit_canonical_decoder_cuda_source, emit_canonical_decoder_metal_source,
    emit_canonical_decoder_rocm_source, emit_canonical_decoder_vulkan_shaders,
    emit_canonical_rust_param_structs, emit_collective_cuda_source, emit_dosa_indexer_cuda_source,
    emit_dosa_indexer_metal_source, emit_turboquant_cuda_source, emit_turboquant_metal_source,
    select_canonical_decoder_programs, t16_decode_i8, t16_f32_to_ue4m4, t16_gauss_decode_i8,
    t16_ue4m4_to_f16_bits, t16_ue4m4_to_f32, verify_lowered_source,
};
pub use nvrtc::{CudaJitCompiler, ENV_JIT_COMPILER, ENV_NVRTC_PATH, nvrtc_version};
pub use profile::{
    ENV_KERNEL_PROFILE, GenericDenseProfile, Inkling2Profile, Mistral5Profile, ModelKernelProfile,
    MuseGlimmerProfile, Qwen4ExpertKind, Qwen4Profile,
};
pub use target::{CpuSimd, EngineBackend, EngineTarget, cuda_arch_to_laminar, detect_nvidia_gpu};
pub use tune::{
    ENV_RECIPES, KernelTuneOutcome, RECIPES_FILENAME, TuneOptions, TuneReport,
    apply_recipes_to_programs, default_recipes_path, load_effective_recipes, tune_profile,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn parses_qwen4_inkling2_and_llama_configs() {
        let qwen4_json = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rms_norm_eps": 1e-6
            },
            "vision_config": {}
        }"#;
        let q4 = ModelKernelProfile::from_config_json(qwen4_json).expect("qwen4 config");
        assert!(
            matches!(q4, ModelKernelProfile::Qwen4(ref p) if p.hidden_size == 2048 && p.has_vision)
        );

        let inkling_json = r#"{
            "text_config": {
                "hidden_size": 2304,
                "intermediate_size": 512,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "num_attention_heads": 18,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-6,
                "loop_config": { "core_start": 4, "core_end": 20, "num_passes": 2, "gate_rank": 64 }
            }
        }"#;
        let ink = ModelKernelProfile::from_config_json(inkling_json).expect("inkling2 config");
        assert!(matches!(ink, ModelKernelProfile::Inkling2(ref p) if p.hidden_size == 2304));

        let llama_json = r#"{
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0
        }"#;
        let llama = ModelKernelProfile::from_config_json(llama_json).expect("llama config");
        assert!(
            matches!(llama, ModelKernelProfile::GenericDense(ref g) if g.arch_tag == "llama" && g.head_dim == 128)
        );
    }

    #[test]
    fn emits_all_four_backends_cross_platform() {
        let tmp = std::env::temp_dir().join(format!("siphon-kernels-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let llama = ModelKernelProfile::from_config_json(
            r#"{
                "model_type": "llama",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5
            }"#,
        )
        .expect("llama profile");

        // CUDA
        let cuda_units = emit_sources(
            &tmp.join("cuda"),
            &EngineTarget::cuda("sm_120a", true, false),
            &llama,
        )
        .expect("emit cuda");
        assert_eq!(cuda_units.len(), 1);
        assert!(cuda_units[0].source_bytes > 1000);

        // Metal (canonical stdlib/core/ bundle)
        let metal_core = emit_sources(
            &tmp.join("metal-core"),
            &EngineTarget::Metal,
            &ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile::default()),
        )
        .expect("emit metal canonical core");
        assert_eq!(metal_core.len(), 1);
        assert_eq!(metal_core[0].stem, "muse_glimmer");
        assert!(metal_core[0].source_bytes > 5000);
        let core_src = fs::read_to_string(&metal_core[0].source_path).expect("read metal core");
        assert!(core_src.contains("laminar_rmsnorm_bf16"));

        // Vulkan GLSL 4.60
        let vk_units =
            emit_sources(&tmp.join("vulkan"), &EngineTarget::Vulkan, &llama).expect("emit vulkan");
        assert_eq!(vk_units.len(), 7);
        let first_vk = fs::read_to_string(&vk_units[0].source_path).expect("read vk");
        assert!(first_vk.contains("#version 460"));

        // CPU C++20 SIMD
        let cpu_units = emit_sources(
            &tmp.join("cpu"),
            &EngineTarget::Cpu {
                simd: CpuSimd::detect_host(),
            },
            &llama,
        )
        .expect("emit cpu");
        assert_eq!(cpu_units.len(), 7);

        // Source-only JIT cache cold -> warm hit check
        let cache = KernelJitCache::new(tmp.join("cache"));
        let cold = cache
            .build_for_profile(&EngineTarget::Metal, &llama, false)
            .expect("cold source cache");
        assert_eq!(cold.cache_misses, 1);
        assert!(cold.manifest_path.is_file());

        let warm = cache
            .build_for_profile(&EngineTarget::Metal, &llama, false)
            .expect("warm source cache");
        assert_eq!(warm.cache_hits, 1);
        assert_eq!(warm.cache_misses, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn compiles_declarative_metal_library_on_macos() {
        // Verify real end-to-end Metal `.metallib` JIT compilation of canonical `stdlib/core/`!
        let tmp = std::env::temp_dir().join(format!("siphon-kernels-metal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cache = KernelJitCache::new(&tmp);
        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile::default());
        let cold = cache
            .build_for_profile(&EngineTarget::Metal, &profile, true)
            .expect("compile canonical core .metallib via xcrun metal/metallib");
        assert_eq!(cold.artifacts.len(), 1);
        assert_eq!(cold.cache_misses, 1);
        assert!(cold.artifacts[0].artifact_bytes > 1024);

        let warm = cache
            .build_for_profile(&EngineTarget::Metal, &profile, true)
            .expect("warm cache hit for canonical core .metallib");
        assert_eq!(warm.cache_hits, 1);
        assert_eq!(warm.cache_misses, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn plans_and_synthesizes_kernels_from_decoder_arch_specs() {
        let mg_cfg =
            siphon::MuseGlimmerConfig::from_json_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mg_spec = siphon::DecoderArchSpec::from_muse_glimmer(&mg_cfg);
        let mg_units = plan_units_for_arch_spec(&EngineTarget::Metal, &mg_spec).unwrap();
        assert_eq!(mg_units.len(), 1);
        assert_eq!(mg_units[0].stem(), "muse_glimmer");

        // Hybrid Muse Glimmer spec has two distinct KV cache encodings (BF16 SWA + NVFP4 global),
        // so declarative synthesis emits 7 base kernels + 1 extra attention decode kernel.
        let mg_synth = synthesize_arch_spec_programs(
            &mg_spec,
            EngineTarget::Metal.to_laminar_arch(),
            laminar_core::dsl::QuantEncoding::Nvfp4,
        )
        .unwrap();
        assert_eq!(mg_synth.len(), 8);

        let llama_cfg = siphon::TransformerConfig::from_json_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "vocab_size": 128256,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 14336
            }"#,
        )
        .unwrap();
        let llama_spec = siphon::DecoderArchSpec::from_transformer(&llama_cfg);
        let llama_units =
            plan_units_for_arch_spec(&EngineTarget::cuda("sm_120a", true, false), &llama_spec)
                .unwrap();
        assert_eq!(llama_units.len(), 1);
        assert_eq!(llama_units[0].stem(), "siphon_llama");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies dense BF16, NVFP4, CUDA, and Metal bundles across Llama 3, Gemma 3, and Qwen 3"
    )]
    fn canonical_bundle_for_dense_models_excludes_dflash_and_moe() {
        let configs = [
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

        for (label, json) in configs {
            let spec = siphon::DecoderArchSpec::from_hf_config_str(json)
                .unwrap_or_else(|e| panic!("parse {label}: {e}"));
            let expect_weighted_qk = matches!(label, "qwen3" | "gemma3");
            let expect_plain_rope = label == "llama3";
            let is_dflash_drafter_kernel =
                |n: &&str| n.contains("dflash") && *n != "laminar_dflash_qk_norm_rope_kv_append";

            // BF16 dense bundle: 10 canonical kernels + 1 QK/RoPE kernel for Qwen 3/Gemma 3/Llama 3, zero NVFP4/DFlash/MoE.
            let bf16_bundle = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
            let bf16_names = bf16_bundle.selected_kernel_names();
            let expected_bf16 =
                10 + usize::from(expect_weighted_qk) + usize::from(expect_plain_rope);
            assert_eq!(
                bf16_names.len(),
                expected_bf16,
                "{label} BF16 bundle expected {expected_bf16} kernels, got {bf16_names:?}"
            );
            assert!(bf16_names.contains(&"laminar_rmsnorm_bf16"));
            assert!(bf16_names.contains(&"laminar_gemm_bf16"));
            assert!(bf16_names.contains(&"laminar_gqa_attn_bf16"));
            assert_eq!(
                bf16_names.contains(&"laminar_dflash_qk_norm_rope_kv_append"),
                expect_weighted_qk
            );
            assert_eq!(
                bf16_names.contains(&"laminar_rope_kv_append_bf16"),
                expect_plain_rope
            );
            assert!(
                bf16_names.iter().all(|n| !is_dflash_drafter_kernel(n)
                    && !n.contains("moe")
                    && !n.contains("nvfp4")),
                "{label} BF16 bundle leaked unused kernels: {bf16_names:?}"
            );

            // NVFP4 W4A16 dense bundle: 18 canonical kernels + 1 QK/RoPE kernel, zero DFlash/MoE/W4A4/W4A8.
            let nvfp4_bundle = canonical_bundle_spec_for_generic_decoder(&spec, true, false);
            let nvfp4_names = nvfp4_bundle.selected_kernel_names();
            let expected_nvfp4 =
                18 + usize::from(expect_weighted_qk) + usize::from(expect_plain_rope);
            assert_eq!(
                nvfp4_names.len(),
                expected_nvfp4,
                "{label} NVFP4 bundle expected {expected_nvfp4} kernels, got {nvfp4_names:?}"
            );
            assert!(nvfp4_names.contains(&"laminar_gemv_nvfp4_bf16"));
            assert!(nvfp4_names.contains(&"laminar_lm_head_nvfp4_f32"));
            assert_eq!(
                nvfp4_names.contains(&"laminar_dflash_qk_norm_rope_kv_append"),
                expect_weighted_qk
            );
            assert_eq!(
                nvfp4_names.contains(&"laminar_rope_kv_append_bf16"),
                expect_plain_rope
            );
            assert!(
                nvfp4_names.iter().all(|n| !is_dflash_drafter_kernel(n)
                    && !n.contains("moe")
                    && !n.contains("w4a4")
                    && !n.contains("w4a8")),
                "{label} NVFP4 bundle leaked unused kernels: {nvfp4_names:?}"
            );

            // Emit both CUDA (sm_120a) and Metal (MSL) sources and verify symbols.
            let cuda_src = emit_canonical_cuda_bundle(
                &bf16_bundle,
                EngineTarget::cuda("sm_120a", true, false).to_laminar_arch(),
            )
            .expect("emit canonical CUDA");
            let metal_src = emit_canonical_metal_bundle(&bf16_bundle).expect("emit canonical MSL");
            for &name in &bf16_names {
                assert!(
                    cuda_src.contains(&format!("void {name}(")),
                    "{label} CUDA missing `{name}`"
                );
                assert!(
                    metal_src.contains(&format!("kernel void {name}(")),
                    "{label} Metal missing `{name}`"
                );
            }
            assert!(!cuda_src.contains("dflash_conv") && !cuda_src.contains("moe_router"));
            assert!(!metal_src.contains("dflash_conv") && !metal_src.contains("moe_router"));
            if !expect_weighted_qk {
                assert!(!cuda_src.contains("dflash"));
                assert!(!metal_src.contains("dflash"));
            }
        }
    }

    #[test]
    fn cuda_plans_exclude_retired_legacy_qwen4_and_hint4_bundles() {
        let target = EngineTarget::cuda("sm_120a", true, false);
        let all_units = plan_units(&target, &ModelKernelProfile::All).expect("plan all CUDA");
        assert!(
            all_units
                .iter()
                .all(|u| !u.stem().contains("qwen4") && !u.stem().contains("hint4")),
            "ModelKernelProfile::All leaked retired legacy qwen4/hint4 units: {:?}",
            all_units.iter().map(KernelUnit::stem).collect::<Vec<_>>()
        );
        assert!(all_units.iter().any(|u| u.stem() == "muse_glimmer"));
        assert!(all_units.iter().any(|u| u.stem() == "mistral5"));

        let q4_units = plan_units(&target, &ModelKernelProfile::Qwen4(Qwen4Profile::default()))
            .expect("plan declarative Qwen4 CUDA");
        assert_eq!(q4_units.len(), 1);
        assert_eq!(q4_units[0].stem(), "siphon_qwen4");
    }

    #[test]
    fn reexported_laminar_abi_and_launch_meta_helpers_cover_canonical_core() {
        let progs = canonical_core_programs();
        assert_eq!(progs.len(), CANONICAL_CORE_KERNEL_NAMES.len());

        let rms = progs
            .iter()
            .find(|p| p.name == "laminar_rmsnorm_bf16")
            .expect("laminar_rmsnorm_bf16 present");
        let abi: KernelAbi = rms
            .kernel_abi()
            .expect("KernelAbi for laminar_rmsnorm_bf16");
        let scalars: Vec<&ScalarParam> = abi.scalars().collect();
        assert_eq!(scalars.len(), 4);
        assert_eq!(abi.rust_param_struct_size_bytes(), 16);

        let meta = KernelLaunchMeta::from_program(rms, TargetArch::VulkanCoopMat)
            .expect("Vulkan launch meta");
        assert_eq!(meta.symbol, "main");
        assert_eq!(meta.num_bindings, 3);
        assert_eq!(meta.push_constant_bytes, 16);

        let metal_meta =
            KernelLaunchMeta::from_program(rms, TargetArch::Metal).expect("Metal launch meta");
        assert_eq!(metal_meta.symbol, "laminar_rmsnorm_bf16");
        assert_eq!(metal_meta.num_bindings, 3);
        assert_eq!(metal_meta.push_constant_bytes, 16);

        let emitted = emit_canonical_rust_param_structs(&progs);
        assert!(emitted.contains("pub struct LaminarRmsnormBf16Params"));
        assert!(emitted.contains("assert!(size_of::<LaminarRmsnormBf16Params>() == 16);"));
    }

    #[test]
    fn muse_glimmer_cuda_and_metal_units_emit_pure_canonical_laminar_symbols() {
        let tmp = std::env::temp_dir().join(format!(
            "siphon-kernels-mg-canonical-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile::default());
        let expected = canonical_bundle_spec_for_muse_glimmer().selected_kernel_names();
        assert_eq!(expected.len(), 49);
        assert!(expected.contains(&"laminar_embed_nvfp4_bf16"));
        assert!(expected.contains(&"laminar_sample_topkp_dflash_f32"));

        let legacy_prefix = ["m", "g_"].concat();
        for arch in ["sm_120a", "sm_89"] {
            let out_dir = tmp.join(arch);
            let target = EngineTarget::cuda(arch, arch == "sm_120a", false);
            let emitted = emit_sources(&out_dir, &target, &profile)
                .unwrap_or_else(|e| panic!("emit canonical muse_glimmer CUDA ({arch}): {e}"));
            assert_eq!(emitted.len(), 1);
            assert_eq!(emitted[0].stem, "muse_glimmer");
            let src = fs::read_to_string(&emitted[0].source_path).expect("read muse_glimmer.cu");
            assert!(
                !src.contains(&legacy_prefix),
                "muse_glimmer CUDA ({arch}) leaked legacy `{legacy_prefix}` symbol"
            );
            for &name in &expected {
                assert!(
                    src.contains(&format!("void {name}(")),
                    "muse_glimmer CUDA ({arch}) missing canonical symbol `{name}`"
                );
            }
        }

        let metal_src = emit_muse_glimmer_metal_source().expect("emit canonical muse_glimmer MSL");
        assert!(
            !metal_src.contains(&legacy_prefix),
            "muse_glimmer MSL leaked legacy `{legacy_prefix}` symbol"
        );
        for &name in &expected {
            assert!(
                metal_src.contains(&format!("kernel void {name}(")),
                "muse_glimmer MSL missing canonical symbol `{name}`"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies canonical DeepSeek-V4.1 bundle selection across all MoE families in one test."
    )]
    fn dsv41_canonical_bundle_and_arch_spec_frontier_gating() {
        // 1. DeepSeek-V4.1 bundle helpers cover each MoE family cleanly.
        let absvq = canonical_bundle_spec_for_dsv41(true, false, false);
        assert!(absvq.include_frontier_ops);
        assert_eq!(absvq.moe, CanonicalMoeKind::AbsVqSwiGlu);
        let absvq_names = absvq.selected_kernel_names();
        for required in [
            "laminar_rmsnorm_bf16",
            "laminar_gemm_bf16",
            "laminar_gemm_bf16_small_n",
            "laminar_gemm_fp8_b32_ue8m0_bf16",
            "laminar_gemv_nvfp4_bf16",
            "laminar_gemm_nvfp4_bf16",
            "laminar_gemm_nvfp4_prefill_bf16",
            "laminar_add_inplace_bf16",
            "laminar_mhc_sinkhorn_f32",
            "laminar_mhc_pre_bf16",
            "laminar_mhc_pre_rmsnorm_bf16",
            "laminar_mhc_post_bf16",
            "laminar_gated_stream_inject_bf16",
            "laminar_rope_interleaved_partial_bf16",
            "laminar_sparse_kv_attn_sink_bf16",
            "laminar_sparse_kv_attn_sink_nvfp4",
            "laminar_quant_pack_nvfp4_b16_bf16",
            "laminar_topk_f32_i32",
            "laminar_gemv_int8_rowwise_f32",
            "laminar_indexer_score_bf16",
            "laminar_moe_router_group_topk",
            "laminar_moe_csr_group_u32",
            "laminar_clipped_swiglu_bf16",
            "laminar_fwht256_bf16_to_f32",
            "laminar_fwht256_bf16",
            "laminar_quant_nvfp4_to_absvq4d256",
            "laminar_quant_nvfp4_to_absvq4096",
            "laminar_quant_nvfp4_to_absvq8d256",
            "laminar_quant_nvfp4_to_absvq8d16",
            "laminar_moe_absvq4d256_gate_up_swiglu",
            "laminar_moe_absvq4d256_w2_combine",
            "laminar_moe_absvq4d256_gate_up_swiglu_csr",
            "laminar_moe_absvq4d256_w2_combine_csr",
            "laminar_moe_absvq4096_gate_up_swiglu",
            "laminar_moe_absvq4096_w2_combine",
            "laminar_moe_absvq4096_gate_up_swiglu_csr",
            "laminar_moe_absvq4096_w2_combine_csr",
            "laminar_moe_absvq8d256_gate_up_swiglu",
            "laminar_moe_absvq8d256_w2_combine",
            "laminar_moe_absvq8d256_gate_up_swiglu_csr",
            "laminar_moe_absvq8d256_w2_combine_csr",
            "laminar_moe_absvq8d16_gate_up_swiglu",
            "laminar_moe_absvq8d16_w2_combine",
            "laminar_moe_absvq8d16_gate_up_swiglu_csr",
            "laminar_moe_absvq8d16_w2_combine_csr",
            "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k3_w2_combine_csr",
            "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k4_w2_combine_csr",
            "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k5_w2_combine_csr",
            "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k6_w2_combine_csr",
            "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k7_w2_combine_csr",
            "laminar_moe_t16_k2_gate_up_swiglu_csr",
            "laminar_moe_t16_k2_w2_combine_csr",
            "laminar_moe_t16_k3_gate_up_swiglu_csr",
            "laminar_moe_t16_k3_w2_combine_csr",
            "laminar_moe_t16_k4_gate_up_swiglu_csr",
            "laminar_moe_t16_k4_w2_combine_csr",
            "laminar_moe_t16_k5_gate_up_swiglu_csr",
            "laminar_moe_t16_k5_w2_combine_csr",
            "laminar_moe_t16_k6_gate_up_swiglu_csr",
            "laminar_moe_t16_k6_w2_combine_csr",
            "laminar_moe_t16_k7_gate_up_swiglu_csr",
            "laminar_moe_t16_k7_w2_combine_csr",
            "laminar_moe_t16_k8_gate_up_swiglu_csr",
            "laminar_moe_t16_k8_w2_combine_csr",
        ] {
            assert!(
                absvq_names.contains(&required),
                "AbsVQ dsv41 bundle missing `{required}`"
            );
        }

        let mxfp4 = canonical_bundle_spec_for_dsv41(false, true, false);
        assert_eq!(mxfp4.moe, CanonicalMoeKind::Mxfp4SwiGlu);
        let mxfp4_names = mxfp4.selected_kernel_names();
        assert!(mxfp4_names.contains(&"laminar_moe_csr_group_u32"));
        assert!(mxfp4_names.contains(&"laminar_moe_mxfp4_gate_up_swiglu"));
        assert!(mxfp4_names.contains(&"laminar_moe_mxfp4_gate_up_swiglu_csr"));
        assert!(mxfp4_names.contains(&"laminar_moe_mxfp4_w2_combine_csr"));

        let nvfp4_pe = canonical_bundle_spec_for_dsv41(false, false, true);
        assert_eq!(nvfp4_pe.moe, CanonicalMoeKind::Nvfp4PeSwiGlu);
        let nvfp4_pe_names = nvfp4_pe.selected_kernel_names();
        assert!(nvfp4_pe_names.contains(&"laminar_moe_csr_group_u32"));
        assert!(nvfp4_pe_names.contains(&"laminar_moe_nvfp4_pe_gate_up_swiglu"));
        assert!(nvfp4_pe_names.contains(&"laminar_moe_nvfp4_pe_gate_up_swiglu_csr"));
        assert!(nvfp4_pe_names.contains(&"laminar_moe_nvfp4_pe_w2_combine_csr"));

        let mixed = canonical_bundle_spec_for_dsv41(true, true, true);
        assert_eq!(mixed.moe, CanonicalMoeKind::All);
        let mixed_names = mixed.selected_kernel_names();
        assert!(mixed_names.contains(&"laminar_moe_bf16_gate_up_swiglu"));
        assert!(mixed_names.contains(&"laminar_moe_absvq4d256_gate_up_swiglu"));
        assert!(mixed_names.contains(&"laminar_moe_absvq8d256_gate_up_swiglu"));
        assert!(mixed_names.contains(&"laminar_moe_absvq8d16_gate_up_swiglu"));
        assert!(mixed_names.contains(&"laminar_moe_mxfp4_gate_up_swiglu"));
        assert!(mixed_names.contains(&"laminar_moe_nvfp4_pe_gate_up_swiglu"));

        // 2. Arch spec frontier gating turns on for DeepSeek-V4.1 and stays off for dense Llama.
        let ds_spec = siphon::DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "deepseek_v41",
                "hidden_size": 5120,
                "num_hidden_layers": 4,
                "vocab_size": 129280,
                "num_attention_heads": 64,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "hc_mult": 4,
                "n_routed_experts": 384,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 2304,
                "compress_ratios": [0, 0, 2, 1],
                "index_source_layer_ids": [2, 3],
                "scoring_func": "sqrtsoftplus",
                "swiglu_limit": 10.0
            }"#,
        )
        .expect("parse dsv41 spec");
        let ds_bundle = canonical_bundle_spec_for_arch_spec(
            &ds_spec,
            vec![
                CanonicalWeightPrecision::Bf16,
                CanonicalWeightPrecision::Fp8B32Ue8m0,
            ],
            Some(CanonicalKvPrecision::Bf16),
            vec![CanonicalAttentionKind::GqaSingleSlot],
        );
        assert!(ds_bundle.include_frontier_ops);

        // Dense Muse Glimmer stays lean (no frontier bloat).
        let mg = canonical_bundle_spec_for_muse_glimmer();
        assert!(!mg.include_frontier_ops);
        assert_eq!(mg.moe, CanonicalMoeKind::None);
    }

    #[test]
    fn emits_turboquant_cuda_and_metal_sources() {
        let cuda_src =
            emit_turboquant_cuda_source(TargetArch::CudaSm120a).expect("emit TurboQuant CUDA");
        let metal_src = emit_turboquant_metal_source().expect("emit TurboQuant Metal");
        for name in TURBOQUANT_KERNEL_NAMES {
            assert!(
                cuda_src.contains(name),
                "missing `{name}` in emitted TurboQuant CUDA source"
            );
            assert!(
                metal_src.contains(name),
                "missing `{name}` in emitted TurboQuant Metal source"
            );
        }
    }
}
