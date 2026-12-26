//! Canonical cross-platform kernel catalogs and model-driven kernel synthesis.
//!
//! Maps `(EngineTarget, ModelKernelProfile)` onto the minimal set of [`KernelUnit`]s required
//! for that engine and model checkpoint:
//! - CUDA `ModelKernelProfile::All`: Mistral 5 and canonical Muse Glimmer bundles.
//! - CUDA `ModelKernelProfile::Inkling2` / `Mistral5` / `MuseGlimmer` / `GenericDense`:
//!   selective subset skipping unused model suites.
//! - Metal: canonical `stdlib/core/` bundles, `stdlib/mistral5.lam`, or model-synthesized
//!   kernels compiled into `.metallib`.
//! - Vulkan & CPU: pure declarative GLSL 4.60 / C++20 SIMD kernels synthesized directly for the
//!   model's `config.json`.

use anyhow::{Context as _, ensure};
use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CanonicalAttentionKind, CanonicalBundleSpec, CanonicalKvPrecision,
    CanonicalMoeKind, CanonicalWeightPrecision, EpilogueOp, KernelBuilder, KernelProgram,
    MISTRAL5_KERNEL_NAMES, QuantEncoding, TargetArch, embedded_program,
    emit_canonical_decoder_cuda_source, emit_canonical_decoder_metal_source, emit_metal_bundle,
    mistral5_suite_programs, select_canonical_decoder_programs,
};
use siphon::{
    DecoderArchSpec, FfnSpec, KvCacheEncSpec, MixerSpec, MoeActivation, PosEncSpec, QkNormSpec,
    RouterKind, SpeculatorSpec,
};

use crate::{
    profile::{GenericDenseProfile, Inkling2Profile, ModelKernelProfile},
    target::{EngineBackend, EngineTarget},
};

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
#[expect(
    clippy::too_many_lines,
    reason = "maps DecoderArchSpec layers, precision, KV, QK-norm, MoE, and frontier flags onto CanonicalBundleSpec"
)]
pub fn canonical_bundle_spec_for_arch_spec(
    spec: &DecoderArchSpec,
    weight_precisions: Vec<CanonicalWeightPrecision>,
    kv_precision_override: Option<CanonicalKvPrecision>,
    mut attention_modes: Vec<CanonicalAttentionKind>,
) -> CanonicalBundleSpec {
    let is_full_rope = |pos_enc: &PosEncSpec| {
        matches!(
            pos_enc,
            PosEncSpec::Rope {
                partial_rotary_factor,
                ..
            } if (*partial_rotary_factor - 1.0).abs() < 1e-6
        )
    };
    let has_weighted_qk = spec.layers.iter().any(|layer| {
        matches!(
            &layer.mixer,
            MixerSpec::GqaAttn {
                head_dim,
                qk_norm: QkNormSpec::RmsNorm { .. },
                pos_enc,
                ..
            } if *head_dim > 0 && *head_dim <= 512 && head_dim.is_multiple_of(2) && is_full_rope(pos_enc)
        )
    });
    if has_weighted_qk && !attention_modes.contains(&CanonicalAttentionKind::GqaWeightedQkNorm) {
        attention_modes.push(CanonicalAttentionKind::GqaWeightedQkNorm);
    }
    let has_plain_rope = spec.layers.iter().any(|layer| {
        matches!(
            &layer.mixer,
            MixerSpec::GqaAttn {
                head_dim,
                qk_norm: QkNormSpec::None,
                pos_enc,
                ..
            } if *head_dim > 0 && *head_dim <= 512 && head_dim.is_multiple_of(2) && is_full_rope(pos_enc)
        )
    });
    if has_plain_rope && !attention_modes.contains(&CanonicalAttentionKind::GqaPlainRope) {
        attention_modes.push(CanonicalAttentionKind::GqaPlainRope);
    }
    let kv_precision = kv_precision_override.unwrap_or_else(|| {
        let mut has_bf16 = false;
        let mut has_nvfp4 = false;
        for layer in &spec.layers {
            if let MixerSpec::GqaAttn { kv_enc, .. }
            | MixerSpec::SparseAttn { kv_enc, .. }
            | MixerSpec::Mla { kv_enc, .. } = layer.mixer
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
                MoeActivation::ClampedRelu2 { .. } => {
                    if has_nvfp4_weights {
                        CanonicalMoeKind::SigmoidBiasNvfp4
                    } else {
                        CanonicalMoeKind::SigmoidBiasBf16Relu2
                    }
                }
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
    let include_frontier_ops = spec.residual_streams() > 1
        || matches!(spec.speculator, SpeculatorSpec::DFly2 { .. })
        || spec.layers.iter().any(|layer| {
            matches!(
                layer.mixer,
                MixerSpec::SparseAttn { .. } | MixerSpec::Mla { .. }
            ) || matches!(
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
            ) || matches!(
                &layer.ffn,
                Some(FfnSpec::Moe {
                    router: RouterKind::SigmoidBias { n_group, .. },
                    norm_topk_prob,
                    top_k,
                    ..
                }) if *n_group > 1 || (!*norm_topk_prob && *top_k > 1)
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
        /// Output file stem (without extension), e.g. `"laminar_qwen4"` or `"muse_glimmer"`.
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
}

impl KernelUnit {
    /// Returns the output file stem (without extension).
    #[must_use]
    pub fn stem(&self) -> &str {
        match self {
            Self::Programs { stem, .. } | Self::CanonicalBundle { stem, .. } => stem,
        }
    }

    /// Consumes this unit and returns its declarative [`KernelProgram`]s, if applicable.
    #[must_use]
    pub fn into_programs(self) -> Option<Vec<KernelProgram>> {
        match self {
            Self::Programs { programs, .. } => Some(programs),
            Self::CanonicalBundle { spec, .. } => Some(select_canonical_decoder_programs(&spec)),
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
        ModelKernelProfile::All => Ok(vec![
            bundle_unit("mistral5", MISTRAL5_KERNELS)?,
            KernelUnit::CanonicalBundle {
                stem: "muse_glimmer".to_owned(),
                spec: canonical_bundle_spec_for_muse_glimmer(),
            },
        ]),
        ModelKernelProfile::Qwen4(q4) => {
            let programs = synthesize_generic_dense_programs(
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
                    weight_enc: QuantEncoding::Fp8E4m3,
                    kv_enc: QuantEncoding::Fp8E4m3,
                },
                arch,
            )?;
            Ok(vec![KernelUnit::Programs {
                stem: "siphon_qwen4".to_owned(),
                programs,
            }])
        }
        ModelKernelProfile::Inkling2(ink) => {
            let programs = synthesize_inkling2_portable_programs(ink, arch)?;
            Ok(vec![KernelUnit::Programs {
                stem: "siphon_inkling2".to_owned(),
                programs,
            }])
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
            bundle_unit("mistral5", MISTRAL5_KERNELS)?,
            KernelUnit::CanonicalBundle {
                stem: "muse_glimmer".to_owned(),
                spec: canonical_bundle_spec_for_muse_glimmer(),
            },
        ]),
        ModelKernelProfile::Qwen4(q4) => {
            let programs = synthesize_generic_dense_programs(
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
            )?;
            Ok(vec![KernelUnit::Programs {
                stem: "qwen4_metal".to_owned(),
                programs,
            }])
        }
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
            synthesize_generic_dense_programs(&default_portable_dense(), arch)?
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
