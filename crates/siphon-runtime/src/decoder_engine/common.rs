//! Shared dense-decoder geometry, validation, checkpoint-loading, and KV-sizing scaffolding
//! used across CUDA, Metal, Vulkan, and CPU [`super::DecoderBackend`] implementations.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, MoeActivation, NormKind, NormSpec,
    PosEncSpec, QkNormSpec, SWA_RING_EXTRA, SparseAttnKind, WeightNameScheme, arch_spec::TpShard,
};
use siphon_kernels::CanonicalKvPrecision;

use super::StageRange;
use crate::{
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer, GenericFfnWeights, GenericLayerWeights, LayerKvCache, LinearQuantFormat,
        LinearWeight,
    },
    weight_loader::{
        DeviceAllocator, ShardIndex, load_bf16_vec, load_logit4, load_target_layer_weights_sharded,
        load_weight_matrix,
    },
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
    pub max_moe_latent: usize,
    pub max_gdp_qkv_stride: usize,
    pub max_gdp_db_stride: usize,
    pub max_gdp_out_dim: usize,
    pub max_dsa_qkv_stride: usize,
    pub max_dsa_out_dim: usize,
    pub max_dsa_idx_heads: usize,
    pub max_dsa_idx_dim: usize,
    pub max_dsa_topk: usize,
    pub has_gqa: bool,
    pub has_mamba2: bool,
    pub has_gdp: bool,
    pub has_dsa: bool,
    pub has_wide_residual: bool,
    pub has_clamped_relu2: bool,
    pub has_moe: bool,
    pub has_weightless_128: bool,
    pub has_bf16_kv: bool,
    pub has_nvfp4_kv: bool,
}

/// Resolves an optional [`StageRange`] against `spec`, defaulting to the full model and
/// validating non-emptiness and layer bounds.
pub(super) fn resolve_stage(
    spec: &DecoderArchSpec,
    stage: Option<StageRange>,
) -> Result<StageRange> {
    let stage = stage.unwrap_or_else(|| StageRange::full(spec.layers.len()));
    stage.validate()?;
    ensure!(
        stage.total_layers == spec.layers.len(),
        "StageRange total_layers ({}) != model layers ({})",
        stage.total_layers,
        spec.layers.len()
    );
    Ok(stage)
}

impl DecoderDimSummary {
    /// Scans all layers of `spec` to compute maximum scratch dimensions and KV cache formats.
    #[must_use]
    #[expect(
        dead_code,
        reason = "convenience full-model wrapper over from_spec_range"
    )]
    pub(super) fn from_spec(spec: &DecoderArchSpec, requested_kv: DecoderKvMode) -> Self {
        Self::from_spec_range(spec, StageRange::full(spec.layers.len()), requested_kv)
    }

    /// Scans only `stage.start_layer..stage.end_layer` of `spec` to compute stage-local scratch
    /// dimensions and KV cache formats.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustively aggregates dimensions across all MixerSpec and FfnSpec variants"
    )]
    pub(super) fn from_spec_range(
        spec: &DecoderArchSpec,
        stage: StageRange,
        requested_kv: DecoderKvMode,
    ) -> Self {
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
            max_moe_latent: 0,
            max_gdp_qkv_stride: 0,
            max_gdp_db_stride: 0,
            max_gdp_out_dim: 0,
            max_dsa_qkv_stride: 0,
            max_dsa_out_dim: 0,
            max_dsa_idx_heads: 0,
            max_dsa_idx_dim: 0,
            max_dsa_topk: 0,
            has_gqa: false,
            has_mamba2: false,
            has_gdp: false,
            has_dsa: false,
            has_wide_residual: spec.residual_streams > 1,
            has_clamped_relu2: false,
            has_moe: false,
            has_weightless_128: false,
            has_bf16_kv: false,
            has_nvfp4_kv: false,
        };
        for lspec in &spec.layers[stage.start_layer..stage.end_layer] {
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
                MixerSpec::Gdp {
                    n_qk_heads,
                    n_v_heads,
                    qk_head_dim,
                    v_head_dim,
                    num_householder,
                    ..
                } => {
                    s.has_gdp = true;
                    let q_dim = n_qk_heads * qk_head_dim;
                    let k_dim = n_qk_heads * num_householder * qk_head_dim;
                    let v_dim = n_v_heads * num_householder * v_head_dim;
                    let out_dim = n_v_heads * v_head_dim;
                    let qkv_stride = q_dim + k_dim + v_dim + out_dim;
                    let db_stride = n_v_heads * (1 + num_householder);
                    s.max_gdp_qkv_stride = s.max_gdp_qkv_stride.max(qkv_stride);
                    s.max_gdp_db_stride = s.max_gdp_db_stride.max(db_stride);
                    s.max_gdp_out_dim = s.max_gdp_out_dim.max(out_dim);
                }
                MixerSpec::SparseAttn {
                    kind: SparseAttnKind::Dsa,
                    n_q,
                    n_kv,
                    head_dim,
                    top_k,
                    indexer_heads,
                    indexer_head_dim,
                    has_indexer,
                    ..
                } => {
                    s.has_dsa = true;
                    s.has_bf16_kv = true;
                    let q_w = n_q * head_dim;
                    let kv_w = n_kv * head_dim;
                    s.max_dsa_qkv_stride = s.max_dsa_qkv_stride.max(q_w + 2 * kv_w);
                    s.max_dsa_out_dim = s.max_dsa_out_dim.max(q_w);
                    s.max_dsa_topk = s.max_dsa_topk.max(top_k);
                    if has_indexer {
                        s.max_dsa_idx_heads = s.max_dsa_idx_heads.max(indexer_heads);
                        s.max_dsa_idx_dim = s.max_dsa_idx_dim.max(indexer_head_dim);
                    }
                }
                _ => {}
            }
            match lspec.ffn {
                Some(FfnSpec::DenseSwiGlu { intermediate_size }) => {
                    s.max_inter = s.max_inter.max(intermediate_size);
                }
                Some(FfnSpec::DenseRelu2 {
                    intermediate_size,
                    tanh_clamp,
                }) => {
                    s.max_inter = s.max_inter.max(intermediate_size);
                    if tanh_clamp.is_some() {
                        s.has_clamped_relu2 = true;
                    }
                }
                Some(FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    shared_intermediate_size,
                    latent_dim,
                    activation,
                    ..
                }) => {
                    s.has_moe = true;
                    s.max_moe_experts = s.max_moe_experts.max(num_experts);
                    s.max_moe_topk = s.max_moe_topk.max(top_k);
                    s.max_moe_inter = s.max_moe_inter.max(expert_intermediate_size);
                    s.max_shared_inter = s.max_shared_inter.max(shared_intermediate_size);
                    if let Some(ld) = latent_dim {
                        s.max_moe_latent = s.max_moe_latent.max(ld);
                    }
                    if matches!(activation, MoeActivation::ClampedRelu2 { .. }) {
                        s.has_clamped_relu2 = true;
                    }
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

    /// Returns `true` if any Mistral 5 frontier operator (`Wide`, `Gdp`, `SparseAttn(Dsa)`, or
    /// `ClampedRelu2`) is present in this stage.
    #[inline]
    #[must_use]
    pub(super) const fn has_mistral5_ops(&self) -> bool {
        self.has_wide_residual || self.has_gdp || self.has_dsa || self.has_clamped_relu2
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
    let mut index = ShardIndex::open(model_dir)?;
    if spec.arch_name == "mistral5" {
        index.register_mistral5_aliases(model_dir)?;
    }
    let pfx = index.detect_weight_prefix();
    let scheme = WeightNameScheme::for_arch(spec).with_prefix(pfx);
    Ok((index, scheme))
}

/// Core target decoder weights shared across all backends (`layers`, optional `final_norm`,
/// optional `final_read_logit` for wide residuals, and optional `lm_head` for pipeline stages
/// without the tail).
pub(super) struct LoadedDecoderWeights<B> {
    pub layers: Vec<GenericLayerWeights<B>>,
    pub final_norm: Option<B>,
    pub final_read_logit: Option<[f32; 4]>,
    pub lm_head: Option<LinearWeight<B>>,
}

/// Resolves the safetensors base name for `lm_head`, falling back to tied embeddings when enabled.
fn resolve_lm_head_base(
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

/// Loads target decoder layers for `stage.start_layer..stage.end_layer`, plus `final_norm` and
/// `lm_head` when `stage.has_lm_head` is `true`, onto `alloc`.
pub(super) fn load_decoder_core_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    stage: StageRange,
) -> Result<LoadedDecoderWeights<A::Buf>> {
    load_decoder_core_weights_sharded(index, alloc, spec, scheme, stage, TpShard::NONE)
}

/// Loads target decoder layers for `stage.start_layer..stage.end_layer`, sharded for tensor-parallel
/// rank `tp`, plus replicated `final_norm` and `lm_head` when `stage.has_lm_head` is `true`, onto
/// `alloc`.
///
/// **Important**: `full_spec` MUST be the **unsharded** [`DecoderArchSpec`] (before calling
/// [`DecoderArchSpec::shard_for_tp`]) so that checkpoint tensor shapes match prior to slicing.
pub(super) fn load_decoder_core_weights_sharded<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    full_spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    stage: StageRange,
    tp: TpShard,
) -> Result<LoadedDecoderWeights<A::Buf>> {
    tp.validate()?;
    stage.validate()?;
    ensure!(
        stage.total_layers == full_spec.layers.len(),
        "StageRange total_layers ({}) != spec layers ({})",
        stage.total_layers,
        full_spec.layers.len()
    );
    let h = full_spec.hidden;
    let mut layers = Vec::with_capacity(stage.len());
    for l in stage.start_layer..stage.end_layer {
        layers.push(load_target_layer_weights_sharded(
            index, alloc, full_spec, scheme, l, tp,
        )?);
    }
    let (final_norm, final_read_logit, lm_head) = if stage.has_lm_head {
        let final_norm = load_bf16_vec(index, alloc, &scheme.final_norm_name(), h)?;
        let final_read_logit = if full_spec.residual_streams > 1 {
            Some(load_logit4(
                index,
                "wide_residual_readout.read_logit",
                full_spec.residual_streams,
            )?)
        } else {
            None
        };
        let lm_head_base = resolve_lm_head_base(index, full_spec, scheme)?;
        let lm_head = load_weight_matrix(index, alloc, &lm_head_base, full_spec.vocab, h)?;
        (Some(final_norm), final_read_logit, Some(lm_head))
    } else {
        (None, None, None)
    };
    Ok(LoadedDecoderWeights {
        layers,
        final_norm,
        final_read_logit,
        lm_head,
    })
}

/// Returns `true` when any layer requires separate `mlp_gate_buf` / `mlp_up_buf` scratch buffers
/// (non-NVFP4 `DenseSwiGlu`, `DenseRelu2`, or `Moe` with a shared expert).
#[must_use]
pub(super) fn need_sep_mlp<B>(layers: &[GenericLayerWeights<B>]) -> bool {
    layers.iter().any(|lw| match &lw.ffn {
        Some(GenericFfnWeights::Dense(dw)) => !matches!(
            (dw.gate.as_ref(), &dw.up),
            (Some(LinearWeight::Nvfp4(_)), LinearWeight::Nvfp4(_))
        ),
        Some(GenericFfnWeights::Moe(mw)) => mw.shared_up.is_some(),
        None => false,
    })
}

/// Resolved per-backend activation and staging scratch byte sizes derived from
/// [`DecoderDimSummary`] and `max_chunk`.
#[derive(Clone, Copy, Debug)]
pub(super) struct DecoderScratchSizes {
    pub logit_rows: usize,
    pub hidden_bytes: usize,
    pub q_bytes: usize,
    pub kv_bytes: usize,
    pub mlp_sep_bytes: usize,
    pub mlp_act_bytes: usize,
    pub mamba_proj_bytes: usize,
    pub mamba_conv_bytes: usize,
    pub mamba_din_bytes: usize,
    pub moe_router_logits_bytes: usize,
    pub moe_topk_bytes: usize,
    pub moe_expert_hidden_bytes: usize,
    pub moe_shared_bytes: usize,
    pub moe_latent_bytes: usize,
    pub wide_streams_bytes: usize,
    pub wide_normed2_bytes: usize,
    pub gdp_qkv_bytes: usize,
    pub gdp_db_bytes: usize,
    pub mixer_tmp_bytes: usize,
    pub dsa_idx_q_norm_bytes: usize,
    pub dsa_idx_q_bytes: usize,
    pub dsa_idx_kw_bytes: usize,
    pub dsa_topk_bytes: usize,
    pub logits_bf16_bytes: usize,
    pub logits_f32_bytes: usize,
}

impl DecoderScratchSizes {
    /// Computes activation scratch byte footprints for `spec` and `dims` at `max_chunk`,
    /// clamping unused optional buffers to `min_buf_bytes` (`0` for host `Vec<u8>`, `16` for GPU
    /// buffers that require non-zero allocation size).
    #[must_use]
    pub(super) fn from_dims(
        spec: &DecoderArchSpec,
        dims: &DecoderDimSummary,
        max_chunk: usize,
        need_sep_mlp: bool,
        need_bf16_logits: bool,
        has_lm_head: bool,
        min_buf_bytes: usize,
    ) -> Self {
        let h = spec.hidden;
        let logit_rows = super::MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        Self {
            logit_rows,
            hidden_bytes: max_chunk * h * 2,
            q_bytes: (max_chunk * dims.max_q_w * 2).max(min_buf_bytes),
            kv_bytes: (max_chunk * dims.max_kv_w * 2).max(min_buf_bytes),
            mlp_sep_bytes: if need_sep_mlp && dims.max_inter > 0 {
                max_chunk * dims.max_inter * 2
            } else {
                min_buf_bytes
            },
            mlp_act_bytes: (max_chunk * dims.max_inter * 2).max(min_buf_bytes),
            mamba_proj_bytes: (max_chunk * dims.max_mamba_in_proj * 2).max(min_buf_bytes),
            mamba_conv_bytes: (max_chunk * dims.max_mamba_conv_dim * 2).max(min_buf_bytes),
            mamba_din_bytes: (max_chunk * dims.max_mamba_d_inner * 2).max(min_buf_bytes),
            moe_router_logits_bytes: (max_chunk * dims.max_moe_experts * 4).max(min_buf_bytes),
            moe_topk_bytes: (max_chunk * dims.max_moe_topk * 4).max(min_buf_bytes),
            moe_expert_hidden_bytes: (max_chunk * dims.max_moe_topk * dims.max_moe_inter * 2)
                .max(min_buf_bytes),
            moe_shared_bytes: if dims.max_shared_inter > 0 {
                max_chunk * h * 2
            } else {
                min_buf_bytes
            },
            moe_latent_bytes: (max_chunk * dims.max_moe_latent * 2).max(min_buf_bytes),
            wide_streams_bytes: if dims.has_wide_residual {
                max_chunk * spec.residual_streams * h * 4
            } else {
                min_buf_bytes
            },
            wide_normed2_bytes: if dims.has_wide_residual {
                max_chunk * h * 2
            } else {
                min_buf_bytes
            },
            gdp_qkv_bytes: (max_chunk * dims.max_gdp_qkv_stride.max(dims.max_dsa_qkv_stride) * 2)
                .max(min_buf_bytes),
            gdp_db_bytes: (max_chunk * dims.max_gdp_db_stride * 2).max(min_buf_bytes),
            mixer_tmp_bytes: (max_chunk * dims.max_gdp_out_dim.max(dims.max_dsa_out_dim) * 2)
                .max(min_buf_bytes),
            dsa_idx_q_norm_bytes: if dims.has_dsa {
                max_chunk * h * 2
            } else {
                min_buf_bytes
            },
            dsa_idx_q_bytes: (max_chunk * dims.max_dsa_idx_heads * dims.max_dsa_idx_dim * 2)
                .max(min_buf_bytes),
            dsa_idx_kw_bytes: (max_chunk * (dims.max_dsa_idx_dim + dims.max_dsa_idx_heads) * 2)
                .max(min_buf_bytes),
            dsa_topk_bytes: (max_chunk * dims.max_dsa_topk * 4).max(min_buf_bytes),
            logits_bf16_bytes: if has_lm_head && need_bf16_logits {
                logit_rows * spec.vocab * 2
            } else {
                min_buf_bytes
            },
            logits_f32_bytes: if has_lm_head {
                logit_rows * spec.vocab * 4
            } else {
                min_buf_bytes
            },
        }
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

/// Sums loaded device weight bytes across optional device embeddings, decoder layers, optional
/// final norm, and optional LM head.
#[must_use]
pub(super) fn decoder_weight_bytes<B: DeviceBuffer>(
    embed_device_bytes: usize,
    layers: &[GenericLayerWeights<B>],
    final_norm: Option<&B>,
    lm_head: Option<&LinearWeight<B>>,
) -> usize {
    embed_device_bytes
        + layers
            .iter()
            .map(GenericLayerWeights::byte_len)
            .sum::<usize>()
        + final_norm.map_or(0, DeviceBuffer::byte_len)
        + lm_head.map_or(0, LinearWeight::byte_len)
}

/// Allocates per-layer SWA BF16, global BF16/NVFP4 KV caches, and Mamba-2 recurrent states for
/// `stage.start_layer..stage.end_layer` onto `alloc`, returning `(kv_caches, total_kv_bytes)`.
#[expect(
    clippy::too_many_lines,
    reason = "allocates per-mixer KV and recurrent caches across all MixerSpec variants"
)]
pub(super) fn allocate_layer_kv_caches<A: DeviceAllocator>(
    spec: &DecoderArchSpec,
    alloc: &A,
    sizing: KvSizing,
    max_batch: usize,
    requested_kv: DecoderKvMode,
    stage: StageRange,
) -> Result<(Vec<LayerKvCache<A::Buf>>, usize)> {
    let mut kv_caches = Vec::with_capacity(stage.len());
    let mut kv_bytes = 0usize;
    for lspec in &spec.layers[stage.start_layer..stage.end_layer] {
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
            MixerSpec::Gdp {
                n_qk_heads,
                n_v_heads,
                qk_head_dim,
                v_head_dim,
                conv_kernel_size,
                num_householder,
            } => {
                let q_dim = n_qk_heads * qk_head_dim;
                let k_dim = n_qk_heads * num_householder * qk_head_dim;
                let v_dim = n_v_heads * num_householder * v_head_dim;
                let conv_dim = q_dim + k_dim + v_dim;
                let state_len = conv_kernel_size.saturating_sub(1);
                let conv_slot_bytes = (conv_dim * state_len * 4).max(4);
                let ssm_slot_bytes = (n_v_heads * v_head_dim * qk_head_dim * 4).max(4);
                let total_conv = conv_slot_bytes * max_batch;
                let total_ssm = ssm_slot_bytes * max_batch;
                kv_bytes += total_conv + total_ssm;
                kv_caches.push(LayerKvCache::GdpState {
                    conv: alloc.alloc_zeros(total_conv)?,
                    ssm: alloc.alloc_zeros(total_ssm)?,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                });
            }
            MixerSpec::SparseAttn {
                kind: SparseAttnKind::Dsa,
                n_kv,
                head_dim,
                indexer_head_dim,
                has_indexer,
                ..
            } => {
                let kv_w = n_kv * head_dim;
                let bytes = sizing.capacity * kv_w * 2;
                kv_bytes += bytes * 2;
                let idx_k = if has_indexer {
                    let idx_bytes = sizing.capacity * indexer_head_dim * 2;
                    kv_bytes += idx_bytes;
                    Some(alloc.alloc_zeros(idx_bytes)?)
                } else {
                    None
                };
                kv_caches.push(LayerKvCache::DsaBf16 {
                    k: alloc.alloc_zeros(bytes)?,
                    v: alloc.alloc_zeros(bytes)?,
                    idx_k,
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

/// Returns `(num_swa_layers, swa_slot_bytes)` for `LayerKvCache` SWA prefix snapshots.
#[must_use]
pub(super) fn swa_snapshot_layout<B>(
    kv_caches: &[LayerKvCache<B>],
    swa_slot_bytes: usize,
) -> (usize, usize) {
    let swa_layers = kv_caches
        .iter()
        .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
        .count();
    (swa_layers, swa_slot_bytes)
}

/// Returns per-recurrent-layer (`Mamba2State` or `GdpState`) `(conv_slot_bytes, ssm_slot_bytes)`
/// for `LayerKvCache` prefix snapshots.
#[must_use]
pub(super) fn mamba_snapshot_layout<B>(kv_caches: &[LayerKvCache<B>]) -> Vec<(usize, usize)> {
    kv_caches
        .iter()
        .filter_map(|c| match c {
            LayerKvCache::Mamba2State {
                conv_slot_bytes,
                ssm_slot_bytes,
                ..
            }
            | LayerKvCache::GdpState {
                conv_slot_bytes,
                ssm_slot_bytes,
                ..
            } => Some((*conv_slot_bytes, *ssm_slot_bytes)),
            _ => None,
        })
        .collect()
}

/// First slot of `slots` when they are consecutive. Batched kernels step from one row's ring to
/// the next by a fixed stride, so only such a run can go in one launch.
pub(super) fn first_of_slot_run(slots: &[usize]) -> Option<usize> {
    let &first = slots.first()?;
    slots
        .iter()
        .enumerate()
        .all(|(i, &s)| s == first + i)
        .then_some(first)
}

/// Copies `slot`'s SWA and Mamba-2 KV/recurrent state slices from `kv_caches` into `snap`.
pub(super) fn copy_layer_kv_snapshot_to_host<B, E, F>(
    kv_caches: &[LayerKvCache<B>],
    swa_slot_bytes: usize,
    slot: usize,
    snap: &mut SwaPrefixSnapshot,
    mut copy_from_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&B, usize, usize, &mut [u8]) -> std::result::Result<(), E>,
{
    let swa_off = slot * swa_slot_bytes;
    let swa_end = swa_off + swa_slot_bytes;
    let mut swa_idx = 0usize;
    let mut mamba_idx = 0usize;
    for cache in kv_caches {
        match cache {
            LayerKvCache::SwaBf16 { k, v } => {
                copy_from_dev(k, swa_off, swa_end, &mut snap.swa_k[swa_idx])?;
                copy_from_dev(v, swa_off, swa_end, &mut snap.swa_v[swa_idx])?;
                swa_idx += 1;
            }
            LayerKvCache::Mamba2State {
                conv,
                ssm,
                conv_slot_bytes,
                ssm_slot_bytes,
            }
            | LayerKvCache::GdpState {
                conv,
                ssm,
                conv_slot_bytes,
                ssm_slot_bytes,
            } => {
                let cs = slot * *conv_slot_bytes;
                let ss = slot * *ssm_slot_bytes;
                copy_from_dev(
                    conv,
                    cs,
                    cs + *conv_slot_bytes,
                    &mut snap.mamba_conv[mamba_idx],
                )?;
                copy_from_dev(
                    ssm,
                    ss,
                    ss + *ssm_slot_bytes,
                    &mut snap.mamba_ssm[mamba_idx],
                )?;
                mamba_idx += 1;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Restores `slot`'s SWA and Mamba-2 KV/recurrent state slices from `snap` into `kv_caches`.
pub(super) fn restore_layer_kv_snapshot_from_host<B, E, F>(
    kv_caches: &mut [LayerKvCache<B>],
    swa_slot_bytes: usize,
    slot: usize,
    snap: &SwaPrefixSnapshot,
    mut copy_to_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&[u8], &mut B, usize, usize) -> std::result::Result<(), E>,
{
    let swa_off = slot * swa_slot_bytes;
    let swa_end = swa_off + swa_slot_bytes;
    let mut swa_idx = 0usize;
    let mut mamba_idx = 0usize;
    for cache in kv_caches {
        match cache {
            LayerKvCache::SwaBf16 { k, v } => {
                copy_to_dev(&snap.swa_k[swa_idx], k, swa_off, swa_end)?;
                copy_to_dev(&snap.swa_v[swa_idx], v, swa_off, swa_end)?;
                swa_idx += 1;
            }
            LayerKvCache::Mamba2State {
                conv,
                ssm,
                conv_slot_bytes,
                ssm_slot_bytes,
            }
            | LayerKvCache::GdpState {
                conv,
                ssm,
                conv_slot_bytes,
                ssm_slot_bytes,
            } => {
                let cs = slot * *conv_slot_bytes;
                let ss = slot * *ssm_slot_bytes;
                copy_to_dev(&snap.mamba_conv[mamba_idx], conv, cs, cs + *conv_slot_bytes)?;
                copy_to_dev(&snap.mamba_ssm[mamba_idx], ssm, ss, ss + *ssm_slot_bytes)?;
                mamba_idx += 1;
            }
            _ => {}
        }
    }
    Ok(())
}
