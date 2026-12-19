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
    canonical_bundle_spec_for_generic_decoder,
    canonical_bundle_spec_for_generic_decoder_with_options, canonical_bundle_spec_for_muse_glimmer,
    canonical_programs_for_bundle, emit_canonical_cuda_bundle, emit_canonical_metal_bundle,
    emit_mistral5_metal_source, emit_muse_glimmer_metal_source, plan_units,
    plan_units_for_arch_spec, synthesize_arch_spec_programs, synthesize_generic_dense_programs,
};
pub use emit::{
    EmittedUnit, MetalAotBundle, build_metal_aot, compile_metal_library, compile_vulkan_spirv,
    emit_qwen4_cuda_bindings, emit_rust_host_bindings, emit_sources, emit_sources_with_recipes,
};
pub use jit::{CachedKernelArtifact, ENV_KERNEL_CACHE, JitBuildReport, KernelJitCache};
pub use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CanonicalAttentionKind, CanonicalBundleSpec, CanonicalKvPrecision,
    CanonicalMoeKind, CanonicalWeightPrecision, KernelAbi, KernelAbiParam, KernelLaunchMeta,
    LoweredBackend, ScalarParam, TargetArch, canonical_core_programs,
    emit_canonical_decoder_cuda_source, emit_canonical_decoder_metal_source,
    emit_canonical_decoder_vulkan_shaders, emit_canonical_rust_param_structs,
    select_canonical_decoder_programs, verify_lowered_source,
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

        // Metal (pure declarative Qwen4 + generic)
        let metal_q4 = emit_sources(
            &tmp.join("metal-q4"),
            &EngineTarget::Metal,
            &ModelKernelProfile::Qwen4(Qwen4Profile::default()),
        )
        .expect("emit metal q4");
        assert_eq!(metal_q4.len(), 1);
        assert_eq!(metal_q4[0].stem, "qwen4_metal");
        assert!(metal_q4[0].source_bytes > 5000);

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
        // Verify real end-to-end Metal `.metallib` JIT compilation of Qwen 4 declarative suite!
        let tmp = std::env::temp_dir().join(format!("siphon-kernels-metal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cache = KernelJitCache::new(&tmp);
        let profile = ModelKernelProfile::Qwen4(Qwen4Profile::default());
        let cold = cache
            .build_for_profile(&EngineTarget::Metal, &profile, true)
            .expect("compile qwen4_metal.metallib via xcrun metal/metallib");
        assert_eq!(cold.artifacts.len(), 1);
        assert_eq!(cold.cache_misses, 1);
        assert!(cold.artifacts[0].artifact_bytes > 1024);

        let warm = cache
            .build_for_profile(&EngineTarget::Metal, &profile, true)
            .expect("warm cache hit for qwen4_metal.metallib");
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

            // BF16 dense bundle: exactly 10 canonical kernels, zero NVFP4/DFlash/MoE.
            let bf16_bundle = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
            let bf16_names = bf16_bundle.selected_kernel_names();
            assert_eq!(
                bf16_names.len(),
                10,
                "{label} BF16 bundle expected 10 kernels, got {bf16_names:?}"
            );
            assert!(bf16_names.contains(&"laminar_rmsnorm_bf16"));
            assert!(bf16_names.contains(&"laminar_gemm_bf16"));
            assert!(bf16_names.contains(&"laminar_gqa_attn_bf16"));
            assert!(
                bf16_names
                    .iter()
                    .all(|n| !n.contains("dflash") && !n.contains("moe") && !n.contains("nvfp4")),
                "{label} BF16 bundle leaked unused kernels: {bf16_names:?}"
            );

            // NVFP4 W4A16 dense bundle: 18 canonical kernels, zero DFlash/MoE/W4A4/W4A8.
            let nvfp4_bundle = canonical_bundle_spec_for_generic_decoder(&spec, true, false);
            let nvfp4_names = nvfp4_bundle.selected_kernel_names();
            assert_eq!(
                nvfp4_names.len(),
                18,
                "{label} NVFP4 bundle expected 18 kernels, got {nvfp4_names:?}"
            );
            assert!(nvfp4_names.contains(&"laminar_gemv_nvfp4_bf16"));
            assert!(nvfp4_names.contains(&"laminar_lm_head_nvfp4_f32"));
            assert!(
                nvfp4_names.iter().all(|n| !n.contains("dflash")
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
            assert!(!cuda_src.contains("dflash") && !cuda_src.contains("moe_router"));
            assert!(!metal_src.contains("dflash") && !metal_src.contains("moe_router"));
        }
    }

    #[test]
    fn qwen4_cuda_bindings_emit_clean_types_without_swapped_int_u64() {
        let tmp =
            std::env::temp_dir().join(format!("siphon-qwen4-bindings-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let path = emit_qwen4_cuda_bindings(&tmp, &EngineTarget::cuda("sm_120a", true, false))
            .expect("emit Qwen 4 CUDA Rust bindings");
        let src = fs::read_to_string(&path).expect("read bindings");
        assert!(
            !src.contains("int: u64"),
            "upstream laminar-core should not emit swapped `int: u64` params"
        );
        assert!(
            !src.contains("args.u64(int)"),
            "upstream laminar-core should not emit `args.u64(int)`"
        );
        assert!(src.contains("pub struct Qwen4LaminarKernels"));
        assert!(src.contains("qwen4_gdn_recurrence_batch_fp8"));
        assert!(src.contains("qwen4_gdn_recurrence_verify_record_fp8"));
        let _ = fs::remove_dir_all(&tmp);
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
}
