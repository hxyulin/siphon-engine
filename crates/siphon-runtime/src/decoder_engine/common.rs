//! Shared dense-decoder geometry, validation, checkpoint-loading, and KV-sizing scaffolding
//! used across CUDA, Metal, Vulkan, and CPU [`super::DecoderBackend`] implementations.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, NormKind, NormSpec, PosEncSpec, QkNormSpec,
    SWA_RING_EXTRA, WeightNameScheme,
};
use siphon_kernels::CanonicalKvPrecision;

use crate::{
    linear_weights::{
        DeviceBuffer, GenericLayerWeights, LayerKvCache, LinearQuantFormat, LinearWeight,
    },
    weight_loader::{DeviceAllocator, ShardIndex},
};

/// Flattened per-layer GQA attention geometry extracted from [`MixerSpec::GqaAttn`].
#[derive(Clone, Copy, Debug)]
pub(super) struct AttnGeom {
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub window: usize,
    pub use_rope: u32,
    pub rope_theta: f32,
    pub qk_norm: QkNormSpec,
    pub output_gate: bool,
    pub scale: f32,
}

impl AttnGeom {
    /// Extracts GQA geometry from a validated [`MixerSpec::GqaAttn`] layer.
    #[must_use]
    pub(super) fn from_mixer(mixer: &MixerSpec) -> Self {
        let MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            window,
            ref pos_enc,
            qk_norm,
            output_gate,
            ..
        } = *mixer
        else {
            unreachable!("validated dense GQA");
        };
        let (use_rope, rope_theta) = match *pos_enc {
            PosEncSpec::Rope { theta, .. } => (1u32, theta as f32),
            _ => (0u32, 10_000.0_f32),
        };
        let scale = match qk_norm {
            QkNormSpec::Weightless { scale_factor, .. } => scale_factor / (head_dim as f32).sqrt(),
            _ => 1.0_f32 / (head_dim as f32).sqrt(),
        };
        Self {
            n_q,
            n_kv,
            head_dim,
            window: window.unwrap_or(0),
            use_rope,
            rope_theta,
            qk_norm,
            output_gate,
            scale,
        }
    }

    /// Returns the weightless QK-norm epsilon if active, else `fallback`.
    #[inline]
    #[must_use]
    pub(super) const fn weightless_eps(&self, fallback: f32) -> f32 {
        match self.qk_norm {
            QkNormSpec::Weightless { eps, .. } => eps,
            _ => fallback,
        }
    }
}

/// Returns `true` when `mixer` is a global NoPE weightless-QK `head_dim=128` attention layer
/// eligible for unit-scale NVFP4 KV caching under `requested_kv`.
#[inline]
#[must_use]
pub(super) const fn is_layer_nvfp4_kv(mixer: &MixerSpec, requested_kv: DecoderKvMode) -> bool {
    matches!(requested_kv, DecoderKvMode::Nvfp4)
        && matches!(
            mixer,
            MixerSpec::GqaAttn {
                head_dim: 128,
                window: None,
                pos_enc: PosEncSpec::None,
                qk_norm: QkNormSpec::Weightless { .. },
                ..
            }
        )
}

/// Maximum per-layer dimensions and KV-mode summary scanned once from a [`DecoderArchSpec`].
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "orthogonal per-architecture operator feature flags derived from DecoderArchSpec"
)]
pub(super) struct DecoderDimSummary {
    pub max_q_w: usize,
    pub max_kv_w: usize,
    pub max_n_q: usize,
    pub max_hd: usize,
    pub max_inter: usize,
    pub max_window: usize,
    pub max_mamba_in_proj: usize,
    pub max_mamba_conv_dim: usize,
    pub max_mamba_d_inner: usize,
    pub max_moe_experts: usize,
    pub max_moe_topk: usize,
    pub max_moe_inter: usize,
    pub max_shared_inter: usize,
    pub has_gqa: bool,
    pub has_mamba2: bool,
    pub has_moe: bool,
    pub has_weightless_128: bool,
    pub has_bf16_kv: bool,
    pub has_nvfp4_kv: bool,
}

impl DecoderDimSummary {
    /// Scans all layers of `spec` to compute maximum scratch dimensions and KV cache formats.
    #[must_use]
    pub(super) fn from_spec(spec: &DecoderArchSpec, requested_kv: DecoderKvMode) -> Self {
        let mut s = Self {
            max_q_w: 0,
            max_kv_w: 0,
            max_n_q: 0,
            max_hd: 0,
            max_inter: 0,
            max_window: 0,
            max_mamba_in_proj: 0,
            max_mamba_conv_dim: 0,
            max_mamba_d_inner: 0,
            max_moe_experts: 0,
            max_moe_topk: 0,
            max_moe_inter: 0,
            max_shared_inter: 0,
            has_gqa: false,
            has_mamba2: false,
            has_moe: false,
            has_weightless_128: false,
            has_bf16_kv: false,
            has_nvfp4_kv: false,
        };
        for lspec in &spec.layers {
            match lspec.mixer {
                MixerSpec::GqaAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    window,
                    qk_norm,
                    ..
                } => {
                    s.has_gqa = true;
                    s.max_q_w = s.max_q_w.max(n_q * head_dim);
                    s.max_kv_w = s.max_kv_w.max(n_kv * head_dim);
                    s.max_n_q = s.max_n_q.max(n_q);
                    s.max_hd = s.max_hd.max(head_dim);
                    s.max_window = s.max_window.max(window.unwrap_or(0));
                    if head_dim == 128 && matches!(qk_norm, QkNormSpec::Weightless { .. }) {
                        s.has_weightless_128 = true;
                    }
                    if is_layer_nvfp4_kv(&lspec.mixer, requested_kv) {
                        s.has_nvfp4_kv = true;
                    } else {
                        s.has_bf16_kv = true;
                    }
                }
                MixerSpec::Mamba2 {
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    n_groups,
                    ..
                } => {
                    s.has_mamba2 = true;
                    let d_inner = num_heads * head_dim;
                    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
                    let proj_dim = d_inner + conv_dim + num_heads;
                    s.max_mamba_d_inner = s.max_mamba_d_inner.max(d_inner);
                    s.max_mamba_conv_dim = s.max_mamba_conv_dim.max(conv_dim);
                    s.max_mamba_in_proj = s.max_mamba_in_proj.max(proj_dim);
                }
                _ => {}
            }
            match lspec.ffn {
                Some(
                    FfnSpec::DenseSwiGlu { intermediate_size }
                    | FfnSpec::DenseRelu2 {
                        intermediate_size, ..
                    },
                ) => {
                    s.max_inter = s.max_inter.max(intermediate_size);
                }
                Some(FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    shared_intermediate_size,
                    ..
                }) => {
                    s.has_moe = true;
                    s.max_moe_experts = s.max_moe_experts.max(num_experts);
                    s.max_moe_topk = s.max_moe_topk.max(top_k);
                    s.max_moe_inter = s.max_moe_inter.max(expert_intermediate_size);
                    s.max_shared_inter = s.max_shared_inter.max(shared_intermediate_size);
                    s.max_inter = s
                        .max_inter
                        .max(expert_intermediate_size)
                        .max(shared_intermediate_size);
                }
                None => {}
            }
        }
        s
    }

    /// Effective global KV cache mode after inspecting layer eligibility.
    #[inline]
    #[must_use]
    pub(super) const fn effective_kv_mode(&self) -> DecoderKvMode {
        if self.has_nvfp4_kv {
            DecoderKvMode::Nvfp4
        } else {
            DecoderKvMode::Bf16
        }
    }

    /// Canonical Laminar KV precision family required to compile shaders/kernels.
    #[inline]
    #[must_use]
    pub(super) const fn kv_precision(&self) -> CanonicalKvPrecision {
        match (self.has_bf16_kv, self.has_nvfp4_kv) {
            (true, true) => CanonicalKvPrecision::HybridBf16Nvfp4,
            (false, true) => CanonicalKvPrecision::Nvfp4,
            _ => CanonicalKvPrecision::Bf16,
        }
    }

    /// Computes effective global KV capacity and SWA ring dimensions.
    #[inline]
    #[must_use]
    pub(super) fn kv_sizing(&self, requested_capacity: usize) -> KvSizing {
        let capacity = requested_capacity.max(self.max_window.max(64));
        let swa_ring_cap = if self.max_window > 0 {
            self.max_window + SWA_RING_EXTRA
        } else {
            0
        };
        let swa_slot_bytes = swa_ring_cap * self.max_kv_w * 2;
        KvSizing {
            capacity,
            swa_ring_cap,
            swa_slot_bytes,
        }
    }
}

/// Resolved global KV token capacity and per-slot SWA ring layout.
#[derive(Clone, Copy, Debug)]
pub(super) struct KvSizing {
    pub capacity: usize,
    pub swa_ring_cap: usize,
    pub swa_slot_bytes: usize,
}

/// Loads `config.json` from `model_dir` and ensures the checkpoint is supported by
/// `GenericDecoderEngine` (`GqaAttn | Mamba2 | None` mixers + `DenseSwiGlu | DenseRelu2 | Relu2 MoE | None` FFNs).
pub(super) fn load_and_validate_dense_gqa_spec(model_dir: &Path) -> Result<DecoderArchSpec> {
    let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
    ensure!(
        spec.is_generic_decoder_supported(),
        "GenericDecoderEngine does not yet support architecture `{}`",
        spec.arch_name
    );
    Ok(spec)
}

/// Opens a safetensors checkpoint directory and resolves the prefix-adjusted [`WeightNameScheme`].
pub(super) fn open_decoder_checkpoint(
    model_dir: &Path,
    spec: &DecoderArchSpec,
) -> Result<(ShardIndex, WeightNameScheme)> {
    let index = ShardIndex::open(model_dir)?;
    let pfx = index.detect_weight_prefix();
    let scheme = WeightNameScheme::for_arch(spec).with_prefix(pfx);
    Ok((index, scheme))
}

/// Resolves the safetensors base name for `lm_head`, falling back to tied embeddings when enabled.
pub(super) fn resolve_lm_head_base(
    index: &ShardIndex,
    spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
) -> Result<String> {
    let lm_head = scheme.lm_head_name();
    if index.contains(&format!("{lm_head}.weight")) {
        Ok(lm_head)
    } else if spec.lm_head.tied_embeddings {
        Ok(scheme.embed_name())
    } else {
        bail!("missing `{lm_head}.weight` and `tie_word_embeddings` is false");
    }
}

/// Returns `true` when `embed_name` is stored in `NVFP4` and has an embedding norm/scale
/// compatible with the canonical GPU NVFP4 embedding gather kernel.
#[must_use]
pub(super) fn can_use_gpu_nvfp4_embed(
    index: &ShardIndex,
    spec: &DecoderArchSpec,
    embed_name: &str,
) -> bool {
    index.detect_quant_format(embed_name) == Some(LinearQuantFormat::Nvfp4)
        && spec.embed.scale.is_none()
        && matches!(
            spec.embed.norm,
            None | Some(NormSpec {
                kind: NormKind::Weightless,
                ..
            })
        )
}

/// Sums loaded device weight bytes across optional device embeddings, decoder layers, final norm,
/// and LM head.
#[must_use]
pub(super) fn decoder_weight_bytes<B: DeviceBuffer>(
    embed_device_bytes: usize,
    layers: &[GenericLayerWeights<B>],
    final_norm: &B,
    lm_head: &LinearWeight<B>,
) -> usize {
    embed_device_bytes
        + layers
            .iter()
            .map(GenericLayerWeights::byte_len)
            .sum::<usize>()
        + final_norm.byte_len()
        + lm_head.byte_len()
}

/// Allocates per-layer SWA BF16, global BF16/NVFP4 KV caches, and Mamba-2 recurrent states onto
/// `alloc`, returning `(kv_caches, total_kv_bytes)`.
pub(super) fn allocate_layer_kv_caches<A: DeviceAllocator>(
    spec: &DecoderArchSpec,
    alloc: &A,
    sizing: KvSizing,
    max_batch: usize,
    requested_kv: DecoderKvMode,
) -> Result<(Vec<LayerKvCache<A::Buf>>, usize)> {
    let mut kv_caches = Vec::with_capacity(spec.layers.len());
    let mut kv_bytes = 0usize;
    for lspec in &spec.layers {
        match lspec.mixer {
            MixerSpec::None => {
                kv_caches.push(LayerKvCache::None);
            }
            MixerSpec::GqaAttn {
                n_kv,
                head_dim,
                window,
                ..
            } => {
                let kv_w = n_kv * head_dim;
                if window.is_some() {
                    let bytes = sizing.swa_ring_cap * kv_w * 2 * max_batch;
                    kv_bytes += bytes * 2;
                    kv_caches.push(LayerKvCache::SwaBf16 {
                        k: alloc.alloc_zeros(bytes)?,
                        v: alloc.alloc_zeros(bytes)?,
                    });
                } else if is_layer_nvfp4_kv(&lspec.mixer, requested_kv) {
                    let data_bytes = sizing.capacity * n_kv * 64;
                    let sc_bytes = sizing.capacity * n_kv * 8;
                    kv_bytes += (data_bytes + sc_bytes) * 2;
                    kv_caches.push(LayerKvCache::GlobalNvfp4 {
                        k_u8: alloc.alloc_zeros(data_bytes)?,
                        k_sc: alloc.alloc_zeros(sc_bytes)?,
                        v_u8: alloc.alloc_zeros(data_bytes)?,
                        v_sc: alloc.alloc_zeros(sc_bytes)?,
                    });
                } else {
                    let bytes = sizing.capacity * kv_w * 2;
                    kv_bytes += bytes * 2;
                    kv_caches.push(LayerKvCache::GlobalBf16 {
                        k: alloc.alloc_zeros(bytes)?,
                        v: alloc.alloc_zeros(bytes)?,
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
                let state_len = conv_kernel.saturating_sub(1);
                let conv_slot_bytes = (conv_dim * state_len * 4).max(4);
                let ssm_slot_bytes = (num_heads * head_dim * ssm_state_size * 4).max(4);
                let total_conv = conv_slot_bytes * max_batch;
                let total_ssm = ssm_slot_bytes * max_batch;
                kv_bytes += total_conv + total_ssm;
                kv_caches.push(LayerKvCache::Mamba2State {
                    conv: alloc.alloc_zeros(total_conv)?,
                    ssm: alloc.alloc_zeros(total_ssm)?,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                });
            }
            ref other => {
                bail!("allocate_layer_kv_caches does not support mixer {other:?}")
            }
        }
    }
    Ok((kv_caches, kv_bytes))
}

/// Resolves the prefill chunk size from `SIPHON_DECODER_PREFILL_CHUNK` (and optionally
/// `SIPHON_MG_PREFILL_CHUNK`), clamped to `[min_chunk, 4096]`.
#[must_use]
pub(super) fn resolve_prefill_chunk(
    default_chunk: usize,
    min_chunk: usize,
    check_mg_env: bool,
) -> usize {
    let env_val = std::env::var("SIPHON_DECODER_PREFILL_CHUNK")
        .ok()
        .or_else(|| {
            if check_mg_env {
                std::env::var("SIPHON_MG_PREFILL_CHUNK").ok()
            } else {
                None
            }
        });
    env_val
        .and_then(|s| s.parse::<usize>().ok())
        .map_or(default_chunk, |c| c.clamp(min_chunk, 4096))
}
