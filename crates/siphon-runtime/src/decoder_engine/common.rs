//! Shared dense-decoder geometry, validation, checkpoint-loading, and KV-sizing scaffolding
//! used across CUDA, Metal, Vulkan, and CPU [`super::DecoderBackend`] implementations.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, LayerSpec, MixerSpec, MoeActivation, NormKind,
    NormSpec, PosEncSpec, QkNormSpec, SWA_RING_EXTRA, SparseAttnKind, WeightNameScheme,
    arch_spec::TpShard,
};
use siphon_kernels::CanonicalKvPrecision;

use super::{DecoderLoadOptions, StageRange, apply_rope_and_kv_append_host, run_gqa_attn_host};
use crate::{
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer, GenericFfnWeights, GenericLayerWeights, LayerKvCache, LinearQuantFormat,
        LinearWeight, Nvfp4Linear,
    },
    lora::{LoraAdapter, LoraTargetModule},
    weight_loader::{
        DenseQuantStats, DenseWeightQuant, DeviceAllocator, HostEmbedTable, ShardAxis, ShardIndex,
        load_bf16_vec, load_logit4, load_nvfp4_linear, load_target_layer_weights_sharded_quantized,
        load_weight_matrix_sharded_with_target,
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

/// Flattened Mamba-2 recurrent mixer geometry derived from [`MixerSpec::Mamba2`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Mamba2Geom {
    pub d_inner: usize,
    pub conv_dim: usize,
    pub proj_dim: usize,
    pub conv_slot_bytes: usize,
    pub ssm_slot_bytes: usize,
}

impl Mamba2Geom {
    /// Computes Mamba-2 scratch and per-slot recurrent state footprints.
    #[inline]
    #[must_use]
    pub(super) const fn new(
        num_heads: usize,
        head_dim: usize,
        ssm_state_size: usize,
        n_groups: usize,
        conv_kernel: usize,
    ) -> Self {
        let d_inner = num_heads * head_dim;
        let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
        let proj_dim = d_inner + conv_dim + num_heads;
        let state_len = conv_kernel.saturating_sub(1);
        let conv_slot_bytes = conv_dim * state_len * 4;
        let ssm_slot_bytes = num_heads * head_dim * ssm_state_size * 4;
        Self {
            d_inner,
            conv_dim,
            proj_dim,
            conv_slot_bytes,
            ssm_slot_bytes,
        }
    }
}

/// Flattened Gated Delta Product (GDP) mixer geometry derived from [`MixerSpec::Gdp`].
#[derive(Clone, Copy, Debug)]
pub(super) struct GdpGeom {
    pub out_dim: usize,
    pub conv_dim: usize,
    pub qkv_stride: usize,
    pub db_stride: usize,
    pub conv_slot_bytes: usize,
    pub ssm_slot_bytes: usize,
}

impl GdpGeom {
    /// Computes GDP projection strides and per-slot recurrent state footprints.
    #[inline]
    #[must_use]
    pub(super) const fn new(
        n_qk_heads: usize,
        n_v_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        conv_kernel_size: usize,
        num_householder: usize,
    ) -> Self {
        let q_dim = n_qk_heads * qk_head_dim;
        let k_dim = n_qk_heads * num_householder * qk_head_dim;
        let v_dim = n_v_heads * num_householder * v_head_dim;
        let out_dim = n_v_heads * v_head_dim;
        let conv_dim = q_dim + k_dim + v_dim;
        let qkv_stride = conv_dim + out_dim;
        let db_stride = n_v_heads * (1 + num_householder);
        let state_len = conv_kernel_size.saturating_sub(1);
        let conv_slot_bytes = conv_dim * state_len * 4;
        let ssm_slot_bytes = n_v_heads * v_head_dim * qk_head_dim * 4;
        Self {
            out_dim,
            conv_dim,
            qkv_stride,
            db_stride,
            conv_slot_bytes,
            ssm_slot_bytes,
        }
    }
}

/// Returns `true` when `pos_enc` is full-dimension RoPE (`partial_rotary_factor == 1.0`).
#[inline]
#[must_use]
#[cfg_attr(
    not(any(
        target_os = "linux",
        target_os = "windows",
        target_os = "macos",
        feature = "vulkan"
    )),
    expect(dead_code, reason = "used by GPU backends")
)]
pub(super) fn is_full_rope(pos_enc: &PosEncSpec) -> bool {
    matches!(
        *pos_enc,
        PosEncSpec::Rope {
            partial_rotary_factor,
            ..
        } if (partial_rotary_factor - 1.0).abs() < 1e-6
    )
}

/// Bucketed Split-K partition count (`1` for `pos0 < 128`, `8` for `128..1024`, `16` for `>= 1024`)
/// used by persistent `M=1` decode graphs on Vulkan and ROCm so graphs rebuild at most twice.
#[inline]
#[must_use]
pub(super) const fn bucketed_attn_splits_16(pos0: usize) -> u32 {
    if pos0 < 128 {
        1
    } else if pos0 < 1024 {
        8
    } else {
        16
    }
}

/// Embedding table backed either by zero-VRAM host RAM or a device-resident NVFP4 gather table.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA and Metal backends")
)]
pub(super) enum DeviceEmbedTable<B> {
    Host(HostEmbedTable),
    GpuNvfp4(Nvfp4Linear<B>),
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA and Metal backends")
)]
impl<B: DeviceBuffer> DeviceEmbedTable<B> {
    /// Loads the embedding table for `stage` if `stage.has_embed`, selecting GPU NVFP4 when
    /// `allow_gpu_nvfp4` is `true` and [`can_use_gpu_nvfp4_embed`] succeeds.
    pub(super) fn load_for_stage<A: DeviceAllocator<Buf = B>>(
        index: &ShardIndex,
        alloc: &A,
        spec: &DecoderArchSpec,
        scheme: &WeightNameScheme,
        stage: StageRange,
        allow_gpu_nvfp4: bool,
    ) -> Result<Option<Self>> {
        if !stage.has_embed {
            return Ok(None);
        }
        let embed_name = scheme.embed_name();
        if allow_gpu_nvfp4 && can_use_gpu_nvfp4_embed(index, spec, &embed_name) {
            Ok(Some(Self::GpuNvfp4(load_nvfp4_linear(
                index,
                alloc,
                &embed_name,
                spec.vocab,
                spec.hidden,
            )?)))
        } else {
            Ok(Some(Self::Host(HostEmbedTable::load(
                index,
                &embed_name,
                spec.vocab,
                spec.hidden,
            )?)))
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_gpu_nvfp4(&self) -> bool {
        matches!(self, Self::GpuNvfp4(_))
    }

    #[inline]
    #[must_use]
    pub(super) fn gpu_byte_len(&self) -> usize {
        match self {
            Self::GpuNvfp4(e) => e.byte_len(),
            Self::Host(_) => 0,
        }
    }
}

/// Loads a host-resident [`HostEmbedTable`] for `stage` when `stage.has_embed` is `true`.
pub(super) fn load_host_embed_for_stage(
    index: &ShardIndex,
    spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    stage: StageRange,
) -> Result<Option<HostEmbedTable>> {
    if stage.has_embed {
        Ok(Some(HostEmbedTable::load(
            index,
            &scheme.embed_name(),
            spec.vocab,
            spec.hidden,
        )?))
    } else {
        Ok(None)
    }
}

/// Validates stage-level load options shared across backends.
pub(super) fn validate_stage_load_opts(
    opts: DecoderLoadOptions<'_>,
    stage: StageRange,
    require_device_zero: bool,
    backend_name: &str,
) -> Result<()> {
    ensure!(
        opts.dflash_dir.is_none() || stage.is_full(),
        "DFlash-2 speculative drafter requires a full single-stage model"
    );
    if require_device_zero {
        ensure!(
            opts.device_ordinal == 0,
            "{backend_name} supports device_ordinal == 0, got {}",
            opts.device_ordinal
        );
    }
    Ok(())
}

/// Returns `true` when `adapter` targets `gate_proj` or `up_proj`, requiring separate MLP
/// gate/up scratch buffers instead of a fused NVFP4 SwiGLU kernel.
#[must_use]
pub(super) fn lora_needs_sep_mlp(adapter: Option<&LoraAdapter>) -> bool {
    adapter.is_some_and(|la| {
        la.layers
            .keys()
            .any(|(_, m)| matches!(m, LoraTargetModule::GateProj | LoraTargetModule::UpProj))
    })
}

/// Validates `dst_len` for [`super::DecoderBackend::read_hidden_bf16`] and returns `n_toks * hidden * 2`.
#[inline]
pub(super) fn validate_read_hidden_bf16(
    n_toks: usize,
    hidden: usize,
    dst_len: usize,
) -> Result<usize> {
    let bytes = n_toks * hidden * 2;
    ensure!(
        dst_len == bytes,
        "read_hidden_bf16 dst len {dst_len} != expected {bytes}"
    );
    Ok(bytes)
}

/// Resolves `(rows, row_idx_start)` for LM-head projection (`all_rows_logits` vs last token only).
#[inline]
#[must_use]
#[cfg_attr(
    not(any(
        target_os = "linux",
        target_os = "windows",
        target_os = "macos",
        feature = "vulkan"
    )),
    expect(dead_code, reason = "used by decoder backends")
)]
pub(super) const fn resolve_logits_rows(n_toks: usize, all_rows_logits: bool) -> (usize, usize) {
    if all_rows_logits {
        (n_toks, 0)
    } else {
        (1, n_toks - 1)
    }
}

/// Converts packed little-endian bytes (`len % 4 == 0`) into a `Vec<f32>`.
#[inline]
#[must_use]
pub(super) fn le_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Converts packed little-endian bytes (`len % 4 == 0`) into a `Vec<u32>`.
#[inline]
#[must_use]
pub(super) fn le_bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Converts packed little-endian bytes (`len % 2 == 0`) into a `Vec<u16>`.
#[inline]
#[must_use]
pub(super) fn le_bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// Emits the standard getter and snapshot-layout methods shared by every [`super::DecoderBackend`]
/// implementation (`arch_spec`, `total_weight_bytes`, `max_batch_limit`, `stage_range`, and
/// optionally `kv_mode`, `lora`, `forward_chunk` / `forward_hidden_chunk`, and snapshot layout).
macro_rules! impl_decoder_backend_basics {
    (
        name: $name:expr,
        max_batch: $max_batch:expr,
        kv_layout: $kv_layout:ident
        $(, kv_mode: $kv_mode_field:ident)?
        $(, lora: $lora_flag:tt)?
        $(, forward_impl: $fwd:ident $(, extra_arg: $extra:expr)? )?
        $(,)?
    ) => {
        fn backend_name(&self) -> &'static str {
            $name
        }

        fn arch_spec(&self) -> &DecoderArchSpec {
            &self.spec
        }

        fn total_weight_bytes(&self) -> usize {
            self.total_weight_bytes
        }

        fn max_batch_limit(&self) -> usize {
            $max_batch
        }

        fn stage_range(&self) -> StageRange {
            self.stage
        }

        $(
            fn kv_mode(&self) -> DecoderKvMode {
                self.$kv_mode_field
            }
        )?

        $(
            impl_decoder_backend_basics!(@lora $lora_flag);
        )?

        $(
            fn forward_chunk(
                &mut self,
                tokens: &[u32],
                kv_mode: DecoderKvAddressing<'_>,
                compute_logits: bool,
                all_rows_logits: bool,
                run_argmax: bool,
            ) -> Result<()> {
                self.$fwd(
                    StageInput::Tokens(tokens),
                    tokens.len(),
                    kv_mode,
                    compute_logits,
                    all_rows_logits,
                    run_argmax
                    $(, $extra)?
                )
            }

            fn forward_hidden_chunk(
                &mut self,
                input: StageInput<'_>,
                n_toks: usize,
                kv_mode: DecoderKvAddressing<'_>,
                compute_logits: bool,
                all_rows_logits: bool,
                run_argmax: bool,
            ) -> Result<()> {
                self.$fwd(
                    input,
                    n_toks,
                    kv_mode,
                    compute_logits,
                    all_rows_logits,
                    run_argmax
                    $(, $extra)?
                )
            }
        )?

        impl_decoder_backend_basics!(@snapshots $kv_layout);
    };
    (@lora true) => {
        fn has_lora(&self) -> bool {
            self.lora.is_some()
        }

        fn set_lora_token_mask(&mut self, mask: Option<&[bool]>) {
            self.lora_token_mask = mask.map(<[bool]>::to_vec);
        }
    };
    (@snapshots monolithic) => {
        fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
            swa_snapshot_layout(&self.kv_caches, self.swa_slot_bytes)
        }

        fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
            mamba_snapshot_layout(&self.kv_caches)
        }
    };
    (@snapshots per_slot) => {
        fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
            per_slot_swa_snapshot_layout(&self.kv_caches, self.swa_slot_bytes)
        }

        fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
            per_slot_mamba_snapshot_layout(&self.kv_caches)
        }
    };
}

pub(super) use impl_decoder_backend_basics;

/// Runs host QK-norm/RoPE/KV-append and optional host GQA attention directly on BF16 byte slices.
#[expect(
    clippy::too_many_arguments,
    reason = "runs host QK-norm/RoPE/KV-append and optional host GQA attention on byte slices"
)]
pub(super) fn run_host_kv_and_attn_slices(
    q_slice: &mut [u8],
    k_slice: &mut [u8],
    v_slice: &[u8],
    key_cache: &mut [u8],
    val_cache: &mut [u8],
    gate_slice: Option<&[u8]>,
    attn_out_slice: Option<&mut [u8]>,
    pos0: usize,
    n_toks: usize,
    g: AttnGeom,
    pos_enc: &PosEncSpec,
    q_norm: Option<&[u8]>,
    k_norm: Option<&[u8]>,
    kv_cap: usize,
    is_ring: bool,
) {
    apply_rope_and_kv_append_host(
        q_slice, k_slice, v_slice, key_cache, val_cache, pos0, n_toks, g.n_q, g.n_kv, g.head_dim,
        g.qk_norm, q_norm, k_norm, pos_enc, kv_cap, is_ring,
    );
    if let Some(out_slice) = attn_out_slice {
        run_gqa_attn_host(
            q_slice, key_cache, val_cache, gate_slice, out_slice, pos0, n_toks, g.n_q, g.n_kv,
            g.head_dim, g.scale, g.window, kv_cap, is_ring,
        );
    }
}

/// Returns `true` when `mixer` is a global NoPE weightless-QK `head_dim=128` attention layer
/// with supported GQA sharing (`n_q / n_kv <= 16`) eligible for unit-scale NVFP4 KV caching
/// under `requested_kv`.
#[inline]
#[must_use]
pub(super) const fn is_layer_nvfp4_kv(mixer: &MixerSpec, requested_kv: DecoderKvMode) -> bool {
    match (requested_kv, mixer) {
        (
            DecoderKvMode::Nvfp4,
            MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim: 128,
                window: None,
                pos_enc: PosEncSpec::None,
                qk_norm: QkNormSpec::Weightless { .. },
                ..
            },
        ) => *n_kv > 0 && (*n_q / *n_kv) <= 16,
        _ => false,
    }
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
    pub has_mla_indexer: bool,
    pub min_mla_idx_kpool: usize,
    pub max_mla_q_lora: usize,
    pub max_mla_latent: usize,
    pub max_mla_q_abs: usize,
    pub has_gqa: bool,
    pub has_mla: bool,
    pub has_ihc: bool,
    pub has_mamba2: bool,
    pub has_gdp: bool,
    pub has_dsa: bool,
    pub has_wide_residual: bool,
    pub has_clamped_relu2: bool,
    pub has_moe: bool,
    pub has_weightless_128: bool,
    /// Some layer needs the GPU kernel for learned QK-norm weights with full `RoPE` (Qwen 3).
    pub has_weighted_qk_rope_128: bool,
    /// Some layer needs the GPU kernel for full `RoPE` without QK-norm (Llama).
    pub has_plain_rope_128: bool,
    pub has_bf16_kv: bool,
    pub has_nvfp4_kv: bool,
}

/// Optionally truncates `spec` to the first `max_layers` decoder layers for fast diagnostic/bisect
/// runs, printing a clear `[max-layers]` banner whenever truncation activates.
pub(super) fn apply_max_layers(
    spec: &mut DecoderArchSpec,
    max_layers: Option<usize>,
    stage: Option<StageRange>,
) -> Result<()> {
    let Some(limit) = max_layers else {
        return Ok(());
    };
    ensure!(
        limit > 0,
        "--max-layers must be >= 1 (got 0 for `{}`)",
        spec.arch_name
    );
    let orig_layers = spec.layers.len();
    if limit < orig_layers {
        ensure!(
            stage.is_none(),
            "--max-layers ({limit}) cannot be combined with explicit pipeline stage {stage:?}"
        );
        spec.layers.truncate(limit);
        let kept_indices: Vec<usize> = spec
            .embed
            .per_layer_embed_layers
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| (l < limit).then_some(i))
            .collect();
        spec.embed.per_layer_embed_layers = kept_indices
            .iter()
            .map(|&i| spec.embed.per_layer_embed_layers[i])
            .collect();
        if !spec.embed.per_layer_table_bytes.is_empty() {
            spec.embed.per_layer_table_bytes = kept_indices
                .iter()
                .filter_map(|&i| spec.embed.per_layer_table_bytes.get(i).copied())
                .collect();
        }
        eprintln!(
            "siphon: [max-layers] TRUNCATING `{}` from {orig_layers} -> {limit} layers (diagnostic/bisect mode; output quality is NOT full-model!)",
            spec.arch_name
        );
    }
    Ok(())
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
            has_mla_indexer: false,
            min_mla_idx_kpool: 0,
            max_mla_q_lora: 0,
            max_mla_latent: 0,
            max_mla_q_abs: 0,
            has_gqa: false,
            has_mla: false,
            has_ihc: matches!(spec.residual, siphon::ResidualSpec::Ihc { .. }),
            has_mamba2: false,
            has_gdp: false,
            has_dsa: false,
            has_wide_residual: matches!(spec.residual, siphon::ResidualSpec::Wide { .. }),
            has_clamped_relu2: false,
            has_moe: false,
            has_weightless_128: false,
            has_weighted_qk_rope_128: false,
            has_plain_rope_128: false,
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
                    ref pos_enc,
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
                    if head_dim == 128 && is_full_rope(pos_enc) {
                        s.has_weighted_qk_rope_128 |= matches!(qk_norm, QkNormSpec::RmsNorm { .. });
                        s.has_plain_rope_128 |= matches!(qk_norm, QkNormSpec::None);
                    }
                    if is_layer_nvfp4_kv(&lspec.mixer, requested_kv) {
                        s.has_nvfp4_kv = true;
                    } else {
                        s.has_bf16_kv = true;
                    }
                }
                MixerSpec::Mla {
                    n_q,
                    q_lora_rank,
                    kv_lora_rank,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                    indexer,
                    ..
                } => {
                    s.has_mla = true;
                    s.has_bf16_kv = true;
                    let qk_dim = qk_nope_head_dim + qk_rope_head_dim;
                    let latent_dim = kv_lora_rank + qk_rope_head_dim;
                    let q_w = (n_q * qk_dim).max(n_q * v_head_dim);
                    s.max_q_w = s.max_q_w.max(q_w);
                    s.max_kv_w = s.max_kv_w.max(
                        q_lora_rank
                            .unwrap_or(0)
                            .max(kv_lora_rank)
                            .max(qk_nope_head_dim)
                            .max(v_head_dim)
                            .max(indexer.map_or(0, |ix| ix.head_dim)),
                    );
                    s.max_n_q = s.max_n_q.max(n_q);
                    s.max_mla_q_lora = s.max_mla_q_lora.max(q_lora_rank.unwrap_or(0));
                    s.max_mla_latent = s.max_mla_latent.max(latent_dim);
                    s.max_mla_q_abs = s.max_mla_q_abs.max(n_q * latent_dim);
                    if let Some(ix) = indexer {
                        s.has_mla_indexer = true;
                        s.min_mla_idx_kpool = if s.min_mla_idx_kpool == 0 {
                            ix.kpool.max(1)
                        } else {
                            s.min_mla_idx_kpool.min(ix.kpool.max(1))
                        };
                        s.max_dsa_idx_heads = s.max_dsa_idx_heads.max(ix.n_heads);
                        s.max_dsa_idx_dim = s.max_dsa_idx_dim.max(ix.head_dim);
                        s.max_dsa_topk = s.max_dsa_topk.max(ix.topk);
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
                    s.has_mamba2 = true;
                    let mg =
                        Mamba2Geom::new(num_heads, head_dim, ssm_state_size, n_groups, conv_kernel);
                    s.max_mamba_d_inner = s.max_mamba_d_inner.max(mg.d_inner);
                    s.max_mamba_conv_dim = s.max_mamba_conv_dim.max(mg.conv_dim);
                    s.max_mamba_in_proj = s.max_mamba_in_proj.max(mg.proj_dim);
                }
                MixerSpec::Gdp {
                    n_qk_heads,
                    n_v_heads,
                    qk_head_dim,
                    v_head_dim,
                    conv_kernel_size,
                    num_householder,
                } => {
                    s.has_gdp = true;
                    let gg = GdpGeom::new(
                        n_qk_heads,
                        n_v_heads,
                        qk_head_dim,
                        v_head_dim,
                        conv_kernel_size,
                        num_householder,
                    );
                    s.max_gdp_qkv_stride = s.max_gdp_qkv_stride.max(gg.qkv_stride);
                    s.max_gdp_db_stride = s.max_gdp_db_stride.max(gg.db_stride);
                    s.max_gdp_out_dim = s.max_gdp_out_dim.max(gg.out_dim);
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
    pub hc_head: Option<crate::linear_weights::GenericIhcWeights<B>>,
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

/// Loads target decoder layers for `stage.start_layer..stage.end_layer`, sharded for tensor-parallel
/// rank `tp`, plus replicated `final_norm` and `lm_head` when `stage.has_lm_head` is `true`, onto
/// `alloc`, applying optional load-time dynamic dense quantization.
///
/// **Important**: `full_spec` MUST be the **unsharded** [`DecoderArchSpec`] (before calling
/// [`DecoderArchSpec::shard_for_tp`]) so that checkpoint tensor shapes match prior to slicing.
#[expect(
    clippy::too_many_arguments,
    reason = "loads core stage weights with TP sharding and dynamic dense/lm-head quantization policy"
)]
pub(super) fn load_decoder_core_weights_sharded_quantized<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    full_spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    stage: StageRange,
    tp: TpShard,
    dense_quant: DenseWeightQuant,
    lm_head_quant: Option<DenseWeightQuant>,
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
    let is_remote = index.local_checkpoint().is_none();
    let t_load = std::time::Instant::now();
    let mut quant_stats = DenseQuantStats::default();
    let mut layers = Vec::with_capacity(stage.len());
    for l in stage.start_layer..stage.end_layer {
        layers.push(load_target_layer_weights_sharded_quantized(
            index,
            alloc,
            full_spec,
            scheme,
            l,
            tp,
            dense_quant,
            Some(&mut quant_stats),
        )?);
        let done = l - stage.start_layer + 1;
        if is_remote && (done.is_multiple_of(7) || done == stage.len()) {
            eprintln!(
                "siphon: streamed layer {done}/{} ({:.1}s elapsed)",
                stage.len(),
                t_load.elapsed().as_secs_f64()
            );
        }
    }
    let (final_norm, final_read_logit, hc_head, lm_head) = if stage.has_lm_head {
        let final_norm = load_bf16_vec(index, alloc, &scheme.final_norm_name(), h)?;
        let final_read_logit = if matches!(full_spec.residual, siphon::ResidualSpec::Wide { .. }) {
            Some(load_logit4(
                index,
                "wide_residual_readout.read_logit",
                full_spec.residual_streams,
            )?)
        } else {
            None
        };
        let hc_head = if let siphon::ResidualSpec::Ihc { streams, .. } = full_spec.residual {
            Some(crate::weight_loader_hy41::load_ihc_head_weights(
                index,
                alloc,
                &scheme.prefix,
                streams,
                h,
            )?)
        } else {
            None
        };
        let lm_head_base = resolve_lm_head_base(index, full_spec, scheme)?;
        let lm_head_target = dense_quant.resolve_lm_head(lm_head_quant);
        let lm_head = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &lm_head_base,
            full_spec.vocab,
            h,
            TpShard::NONE,
            ShardAxis::Replicated,
            lm_head_target,
            Some(&mut quant_stats),
        )?;
        (Some(final_norm), final_read_logit, hc_head, Some(lm_head))
    } else {
        (None, None, None, None)
    };
    if dense_quant != DenseWeightQuant::Native
        || lm_head_quant.is_some_and(|q| q != DenseWeightQuant::Native)
    {
        let mib = 1024.0 * 1024.0;
        let src_mib = quant_stats.src_bytes as f64 / mib;
        let dst_mib = quant_stats.dst_bytes as f64 / mib;
        let saved_mib = quant_stats.src_bytes.saturating_sub(quant_stats.dst_bytes) as f64 / mib;
        eprintln!(
            "siphon: dynamic dense quant ({dense_quant:?}, lm_head={lm_head_quant:?}): {} FP8-B128, {} NVFP4 tensors ({src_mib:.1} -> {dst_mib:.1} MiB, saved {saved_mib:.1} MiB in {:.2}s)",
            quant_stats.fp8_b128_tensors,
            quant_stats.nvfp4_tensors,
            t_load.elapsed().as_secs_f64(),
        );
    }
    Ok(LoadedDecoderWeights {
        layers,
        final_norm,
        final_read_logit,
        hc_head,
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
    pub ihc_streams_bytes: usize,
    pub ihc_post_bytes: usize,
    pub mla_q_resid_bytes: usize,
    pub mla_kv_a_bytes: usize,
    pub mla_q_abs_bytes: usize,
    pub gdp_qkv_bytes: usize,
    pub gdp_db_bytes: usize,
    pub mixer_tmp_bytes: usize,
    pub dsa_idx_q_norm_bytes: usize,
    pub dsa_idx_q_bytes: usize,
    pub dsa_idx_kw_bytes: usize,
    pub dsa_idx_q_f32_bytes: usize,
    pub dsa_idx_weights_f32_bytes: usize,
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
            ihc_streams_bytes: if dims.has_ihc {
                max_chunk * spec.residual_streams * h * 2
            } else {
                min_buf_bytes
            },
            ihc_post_bytes: if dims.has_ihc {
                max_chunk * spec.residual_streams * 4
            } else {
                min_buf_bytes
            },
            mla_q_resid_bytes: (max_chunk * dims.max_mla_q_lora * 2).max(min_buf_bytes),
            mla_kv_a_bytes: (max_chunk * dims.max_mla_latent * 2).max(min_buf_bytes),
            mla_q_abs_bytes: (max_chunk * dims.max_mla_q_abs * 2).max(min_buf_bytes),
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
            dsa_idx_q_f32_bytes: if dims.has_mla_indexer {
                (max_chunk * dims.max_dsa_idx_heads * dims.max_dsa_idx_dim * 4).max(min_buf_bytes)
            } else {
                min_buf_bytes
            },
            dsa_idx_weights_f32_bytes: if dims.has_mla_indexer {
                (max_chunk * dims.max_dsa_idx_heads * 4).max(min_buf_bytes)
            } else {
                min_buf_bytes
            },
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
            MixerSpec::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                indexer,
                ..
            } => {
                let latent_dim = kv_lora_rank + qk_rope_head_dim;
                let bytes = sizing.capacity * latent_dim * 2;
                kv_bytes += bytes;
                let (idx_tok_k, idx_grp_k) = if let Some(ix) = indexer {
                    let ib = sizing.capacity * ix.head_dim * 4;
                    kv_bytes += ib * 2;
                    (Some(alloc.alloc_zeros(ib)?), Some(alloc.alloc_zeros(ib)?))
                } else {
                    (None, None)
                };
                kv_caches.push(LayerKvCache::MlaBf16 {
                    kv: alloc.alloc_zeros(bytes)?,
                    idx_tok_k,
                    idx_grp_k,
                    last_topk: vec![Vec::new(); max_batch],
                    last_chunk_topk: vec![Vec::new(); max_batch],
                    last_chunk_topk_width: vec![0; max_batch],
                    last_chunk_topk_gpu: (0..max_batch).map(|_| None).collect(),
                    last_chunk_topk_gpu_row: vec![0; max_batch],
                    last_chunk_topk_gpu_identity: vec![true; max_batch],
                });
            }
            MixerSpec::Mamba2 {
                num_heads,
                head_dim,
                ssm_state_size,
                n_groups,
                conv_kernel,
                ..
            } => {
                let mg =
                    Mamba2Geom::new(num_heads, head_dim, ssm_state_size, n_groups, conv_kernel);
                let conv_slot_bytes = mg.conv_slot_bytes.max(4);
                let ssm_slot_bytes = mg.ssm_slot_bytes.max(4);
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
                let gg = GdpGeom::new(
                    n_qk_heads,
                    n_v_heads,
                    qk_head_dim,
                    v_head_dim,
                    conv_kernel_size,
                    num_householder,
                );
                let conv_slot_bytes = gg.conv_slot_bytes.max(4);
                let ssm_slot_bytes = gg.ssm_slot_bytes.max(4);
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

/// Global KV buffers of `kv_caches` in layer order, each with its bytes per token position. `None`
/// if a layer keeps global state that is not one row per position (compressed MLA indexer keys).
pub(super) fn global_kv_planes<'a, B>(
    layers: &[LayerSpec],
    kv_caches: &'a mut [LayerKvCache<B>],
) -> Option<Vec<(&'a mut B, usize)>> {
    let mut planes = Vec::new();
    for (layer, cache) in layers.iter().zip(kv_caches) {
        match (&layer.mixer, cache) {
            (
                _,
                LayerKvCache::None
                | LayerKvCache::SwaBf16 { .. }
                | LayerKvCache::Mamba2State { .. }
                | LayerKvCache::GdpState { .. },
            ) => {}
            (MixerSpec::GqaAttn { n_kv, head_dim, .. }, LayerKvCache::GlobalBf16 { k, v }) => {
                let row = n_kv * head_dim * 2;
                planes.extend([(k, row), (v, row)]);
            }
            (
                MixerSpec::GqaAttn { n_kv, .. },
                LayerKvCache::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                },
            ) => {
                let (data, scales) = (n_kv * 64, n_kv * 8);
                planes.extend([(k_u8, data), (k_sc, scales), (v_u8, data), (v_sc, scales)]);
            }
            (
                MixerSpec::SparseAttn {
                    n_kv,
                    head_dim,
                    indexer_head_dim,
                    ..
                },
                LayerKvCache::DsaBf16 { k, v, idx_k },
            ) => {
                let row = n_kv * head_dim * 2;
                planes.extend([(k, row), (v, row)]);
                planes.extend(idx_k.as_mut().map(|idx| (idx, indexer_head_dim * 2)));
            }
            _ => return None,
        }
    }
    Some(planes)
}

/// Copies global KV rows `first..first + rows` of every plane into `dst`, plane after plane.
pub(super) fn copy_global_kv_rows_to_host<B>(
    planes: Vec<(&mut B, usize)>,
    first: usize,
    rows: usize,
    mut dst: &mut [u8],
    mut copy_from_dev: impl FnMut(&B, usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    for (buf, row_bytes) in planes {
        let (head, rest) = dst.split_at_mut(rows * row_bytes);
        copy_from_dev(buf, first * row_bytes, head)?;
        dst = rest;
    }
    Ok(())
}

/// Copies the first `rows` of the `stored` rows that [`copy_global_kv_rows_to_host`] wrote to `src`
/// back to global KV rows `first..first + rows`.
pub(super) fn restore_global_kv_rows_from_host<B>(
    planes: Vec<(&mut B, usize)>,
    first: usize,
    rows: usize,
    stored: usize,
    mut src: &[u8],
    mut copy_to_dev: impl FnMut(&[u8], &mut B, usize) -> Result<()>,
) -> Result<()> {
    for (buf, row_bytes) in planes {
        let (head, rest) = src.split_at(stored * row_bytes);
        copy_to_dev(&head[..rows * row_bytes], buf, first * row_bytes)?;
        src = rest;
    }
    Ok(())
}
