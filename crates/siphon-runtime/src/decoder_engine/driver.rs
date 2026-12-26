//! Zero-overhead [`DeviceDriver`] hardware abstraction shared across CUDA, ROCm, Metal, and
//! Vulkan generic decoder backends.
//!
//! Every canonical Laminar `BlockIr` kernel follows a uniform ABI across all four GPU targets:
//! - Buffer arguments first, in canonical order (`BufSlice<'a, B>`),
//! - Packed 4-byte scalar arguments second (`u32` / `i32` / `f32`, zero padding).
//!
//! [`DeviceDriver`] abstracts buffer lifecycle, transfers, canonical kernel launches via
//! stack-allocated [`KernelArgs`], hardware-optimal linear/quantized GEMM fast paths, persistent
//! decode-graph capture/replay, and optional backend extensions (TP AllReduce, Vision splicing,
//! Mistral-5 frontier ops) with zero `dyn` dispatch in hot loops.

use anyhow::{Result, bail, ensure};
use siphon::{DecoderArchSpec, DecoderKvMode, LayerSpec, vision::PreparedImage};

use super::{
    EncodedVisionBatch, StageRange,
    common::{
        KvSizing, allocate_layer_kv_caches, copy_layer_kv_snapshot_to_host, global_kv_planes,
        mamba_snapshot_layout, restore_layer_kv_snapshot_from_host, swa_snapshot_layout,
    },
    layer_plan::{
        KvSlotSlice, PerSlotLayerKv, allocate_per_slot_layer_kv, copy_per_slot_kv_snapshot_to_host,
        per_slot_global_kv_planes, per_slot_mamba_snapshot_layout, per_slot_swa_snapshot_layout,
        restore_per_slot_kv_snapshot_from_host,
    },
};
use crate::{
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{DeviceBuffer, Dflash2BaseWeights, LayerKvCache, LinearWeight, Nvfp4Linear},
    weight_loader::{DeviceAllocator, ShardIndex, load_bf16_tensor, load_dflash2_base_weights},
};

/// Maximum number of buffer bindings accepted by a single canonical Laminar kernel launch.
pub(super) const MAX_KERNEL_BUFS: usize = 16;

/// Maximum number of 4-byte scalar parameters accepted by a single canonical Laminar kernel launch.
pub(super) const MAX_KERNEL_SCALARS: usize = 16;

/// Borrowed byte-offset view into a driver's device buffer.
pub struct BufSlice<'a, B> {
    pub(super) buf: &'a B,
    pub(super) offset: usize,
    /// Optional explicit byte length (`None` means `buf.byte_len() - offset`).
    #[cfg_attr(
        not(any(feature = "vulkan", target_os = "macos")),
        expect(
            dead_code,
            reason = "used by Vulkan buffer slice range binding and Metal concurrent hazard tracking"
        )
    )]
    pub(super) len: Option<usize>,
}

impl<B> Clone for BufSlice<'_, B> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<B> Copy for BufSlice<'_, B> {}

impl<'a, B: DeviceBuffer> BufSlice<'a, B> {
    /// Whole buffer starting at byte offset `0`.
    #[inline]
    pub(super) const fn full(buf: &'a B) -> Self {
        Self {
            buf,
            offset: 0,
            len: None,
        }
    }

    /// Sub-view starting at `offset` bytes through the end of `buf`.
    #[inline]
    pub(super) const fn at(buf: &'a B, offset: usize) -> Self {
        Self {
            buf,
            offset,
            len: None,
        }
    }

    /// Sub-view starting at `offset` bytes with explicit byte length `len`.
    #[inline]
    pub(super) const fn range(buf: &'a B, offset: usize, len: usize) -> Self {
        Self {
            buf,
            offset,
            len: Some(len),
        }
    }

    /// Resolved byte length of this slice.
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(dead_code, reason = "used by Vulkan buffer slice range binding")
    )]
    #[inline]
    pub(super) fn resolved_len(&self) -> usize {
        self.len
            .unwrap_or_else(|| self.buf.byte_len().saturating_sub(self.offset))
    }
}

/// Typed 4-byte scalar kernel argument matching Laminar's universal `BlockIr` ABI.
#[derive(Clone, Copy, Debug)]
pub(super) enum ScalarArg {
    U32(u32),
    #[expect(dead_code, reason = "part of canonical 4-byte scalar ABI")]
    I32(i32),
    F32(f32),
}

impl ScalarArg {
    #[cfg(any(target_os = "macos", feature = "vulkan"))]
    #[inline]
    pub(super) const fn to_u32_bits(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::I32(v) => v.cast_unsigned(),
            Self::F32(v) => v.to_bits(),
        }
    }
}

/// Stack-allocated canonical Laminar kernel argument list (zero heap allocation in hot loops).
///
/// Buffer bindings appear first in canonical order, followed by packed 4-byte scalars.
pub struct KernelArgs<'a, B> {
    bufs: [Option<BufSlice<'a, B>>; MAX_KERNEL_BUFS],
    n_bufs: usize,
    scalars: [ScalarArg; MAX_KERNEL_SCALARS],
    n_scalars: usize,
}

impl<'a, B: DeviceBuffer> KernelArgs<'a, B> {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            bufs: [None; MAX_KERNEL_BUFS],
            n_bufs: 0,
            scalars: [ScalarArg::U32(0); MAX_KERNEL_SCALARS],
            n_scalars: 0,
        }
    }

    #[inline]
    pub(super) fn buf(&mut self, buf: &'a B) -> &mut Self {
        self.slice(BufSlice::full(buf))
    }

    #[inline]
    pub(super) fn buf_at(&mut self, buf: &'a B, offset: usize) -> &mut Self {
        self.slice(BufSlice::at(buf, offset))
    }

    #[inline]
    pub(super) fn slice(&mut self, s: BufSlice<'a, B>) -> &mut Self {
        debug_assert!(self.n_bufs < MAX_KERNEL_BUFS, "KernelArgs buffer overflow");
        self.bufs[self.n_bufs] = Some(s);
        self.n_bufs += 1;
        self
    }

    #[inline]
    pub(super) fn u32(&mut self, v: u32) -> &mut Self {
        debug_assert!(
            self.n_scalars < MAX_KERNEL_SCALARS,
            "KernelArgs scalar overflow"
        );
        self.scalars[self.n_scalars] = ScalarArg::U32(v);
        self.n_scalars += 1;
        self
    }

    #[inline]
    pub(super) fn f32(&mut self, v: f32) -> &mut Self {
        debug_assert!(
            self.n_scalars < MAX_KERNEL_SCALARS,
            "KernelArgs scalar overflow"
        );
        self.scalars[self.n_scalars] = ScalarArg::F32(v);
        self.n_scalars += 1;
        self
    }

    #[inline]
    pub(super) fn bufs(&self) -> impl Iterator<Item = BufSlice<'a, B>> + '_ {
        self.bufs[..self.n_bufs]
            .iter()
            .map(|b| b.expect("populated buf slot"))
    }

    #[cfg(any(target_os = "macos", feature = "vulkan"))]
    #[inline]
    pub(super) const fn num_bufs(&self) -> usize {
        self.n_bufs
    }

    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "consumed by CUDA and ROCm drivers")
    )]
    #[inline]
    pub(super) fn scalars(&self) -> &[ScalarArg] {
        &self.scalars[..self.n_scalars]
    }

    /// Packs all 4-byte scalar arguments in little-endian order into `dst` and returns the
    /// populated byte slice (`n_scalars * 4` bytes).
    #[inline]
    #[cfg(any(target_os = "macos", feature = "vulkan"))]
    pub(super) fn pack_scalar_bytes<'b>(
        &self,
        dst: &'b mut [u8; MAX_KERNEL_SCALARS * 4],
    ) -> &'b [u8] {
        for (i, s) in self.scalars[..self.n_scalars].iter().enumerate() {
            let b = s.to_u32_bits().to_le_bytes();
            dst[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        &dst[..self.n_scalars * 4]
    }
}

/// Canonical `laminar_*` kernel identifiers dispatched through [`DeviceDriver::launch_kernel`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelId {
    // Core elementwise, norms, embeddings, argmax
    RmsNormBf16,
    PostNormAddRmsNormBf16,
    AddInplaceBf16,
    SwigluBf16,
    Relu2Bf16,
    ArgmaxF32,
    EmbedNvfp4Bf16,
    // Attention & KV cache append
    RopeKvBf16,
    RopeKvBf16Batched,
    WeightedQkNormRopeKvBf16Batched,
    QkNormRopeKvBf16,
    QkNormKvNvfp4,
    DflashQkNormRopeKv,
    GqaAttnBf16,
    GqaAttnBf16Splitk,
    GqaAttnNvfp4Splitk,
    GqaAttnSplitkReduce,
    QkNormRopeKvBf16Batched,
    QkNormKvNvfp4Batched,
    GqaAttnBf16Batched,
    GqaAttnBf16BatchedSplitk,
    GqaAttnNvfp4SplitkBatched,
    // MoE routing & expert kernels
    MoeRouterGemmBf16F32,
    MoeRouterSigmoidBiasTopk,
    MoeRouterSoftmaxTopk,
    MoeRouterGroupTopk,
    MoeBf16W1Relu2,
    MoeNvfp4W1Relu2,
    MoeBf16DownCombine,
    MoeNvfp4W2Combine,
    // Mamba-2 recurrent mixer kernels
    Mamba2Conv1dSilu,
    Mamba2SsdScan,
    MambaRmsnormGatedBf16,
    // DFlash-2 speculative drafter kernels
    DflashConvApply,
    DflashAttnBf16,
    DflashTopkVocab,
    DflashPackTaps,
    DflashSelectorScore,
    SampleTopkpDflashF32,
    // Hy4.1-flash-INT4 & DFly2.1 canonical kernels
    IhcPreMixBf16,
    IhcPostInjectBf16,
    IhcPostInjectPreMixBf16,
    CompressedIndexerKeyPoolF32,
    CompressedIndexerGroupScoreF32,
    AttnSigmoidGateBf16,
    GemmFp8B128Bf16,
    GemmInt4G128Bf16,
    BmmStridedBf16,
    MoeCsrGroupU32,
    MoeInt4G128GateUpSwigluBf16,
    MoeInt4G128DownCombineBf16,
    MoeInt4G128GateUpSwigluCsrBf16,
    MoeInt4G128DownCsrBf16,
    MoeWeightedCombineBf16,
    DflyMtpFusionBf16,
    DflyMtpSlotAddBf16,
    DflyBuildDraftIdxI32,
    DflyLcAddArgmaxConfBf16,
    DflyLcEmbedNormConcatBf16,
    DflySlotScaleResidualBf16,
    MlaSparseKvShareAttnSinkBf16,
    MlaKvRopePrepBf16,
    MlaSwaTopkI32,
    IndexerTokKAppendF32,
    CompressedIndexerKeyPoolRopeF32,
    CompressedIndexerQRopeF32,
    CompressedIndexerSelectTopkI32,
    CompressedIndexerExpandGroupsI32,
    EngramGatedResidualBf16,
}

impl KernelId {
    /// Exhaustive list of all [`KernelId`] variants in discriminant order (`0..ALL.len()`).
    #[cfg_attr(
        not(target_os = "macos"),
        expect(dead_code, reason = "indexed by MetalDriver ABI hazard mask cache")
    )]
    pub(super) const ALL: &'static [Self] = &[
        Self::RmsNormBf16,
        Self::PostNormAddRmsNormBf16,
        Self::AddInplaceBf16,
        Self::SwigluBf16,
        Self::Relu2Bf16,
        Self::ArgmaxF32,
        Self::EmbedNvfp4Bf16,
        Self::RopeKvBf16,
        Self::RopeKvBf16Batched,
        Self::WeightedQkNormRopeKvBf16Batched,
        Self::QkNormRopeKvBf16,
        Self::QkNormKvNvfp4,
        Self::DflashQkNormRopeKv,
        Self::GqaAttnBf16,
        Self::GqaAttnBf16Splitk,
        Self::GqaAttnNvfp4Splitk,
        Self::GqaAttnSplitkReduce,
        Self::QkNormRopeKvBf16Batched,
        Self::QkNormKvNvfp4Batched,
        Self::GqaAttnBf16Batched,
        Self::GqaAttnBf16BatchedSplitk,
        Self::GqaAttnNvfp4SplitkBatched,
        Self::MoeRouterGemmBf16F32,
        Self::MoeRouterSigmoidBiasTopk,
        Self::MoeRouterSoftmaxTopk,
        Self::MoeRouterGroupTopk,
        Self::MoeBf16W1Relu2,
        Self::MoeNvfp4W1Relu2,
        Self::MoeBf16DownCombine,
        Self::MoeNvfp4W2Combine,
        Self::Mamba2Conv1dSilu,
        Self::Mamba2SsdScan,
        Self::MambaRmsnormGatedBf16,
        Self::DflashConvApply,
        Self::DflashAttnBf16,
        Self::DflashTopkVocab,
        Self::DflashPackTaps,
        Self::DflashSelectorScore,
        Self::SampleTopkpDflashF32,
        Self::IhcPreMixBf16,
        Self::IhcPostInjectBf16,
        Self::IhcPostInjectPreMixBf16,
        Self::CompressedIndexerKeyPoolF32,
        Self::CompressedIndexerGroupScoreF32,
        Self::AttnSigmoidGateBf16,
        Self::GemmFp8B128Bf16,
        Self::GemmInt4G128Bf16,
        Self::BmmStridedBf16,
        Self::MoeCsrGroupU32,
        Self::MoeInt4G128GateUpSwigluBf16,
        Self::MoeInt4G128DownCombineBf16,
        Self::MoeInt4G128GateUpSwigluCsrBf16,
        Self::MoeInt4G128DownCsrBf16,
        Self::MoeWeightedCombineBf16,
        Self::DflyMtpFusionBf16,
        Self::DflyMtpSlotAddBf16,
        Self::DflyBuildDraftIdxI32,
        Self::DflyLcAddArgmaxConfBf16,
        Self::DflyLcEmbedNormConcatBf16,
        Self::DflySlotScaleResidualBf16,
        Self::MlaSparseKvShareAttnSinkBf16,
        Self::MlaKvRopePrepBf16,
        Self::MlaSwaTopkI32,
        Self::IndexerTokKAppendF32,
        Self::CompressedIndexerKeyPoolRopeF32,
        Self::CompressedIndexerQRopeF32,
        Self::CompressedIndexerSelectTopkI32,
        Self::CompressedIndexerExpandGroupsI32,
        Self::EngramGatedResidualBf16,
    ];

    /// Canonical exported Laminar symbol name for diagnostics and lookup.
    #[must_use]
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::RmsNormBf16 => "laminar_rmsnorm_bf16",
            Self::PostNormAddRmsNormBf16 => "laminar_post_norm_add_rmsnorm_bf16",
            Self::AddInplaceBf16 => "laminar_add_inplace_bf16",
            Self::SwigluBf16 => "laminar_swiglu_bf16",
            Self::Relu2Bf16 => "laminar_relu2_bf16",
            Self::ArgmaxF32 => "laminar_argmax_f32",
            Self::EmbedNvfp4Bf16 => "laminar_embed_nvfp4_bf16",
            Self::RopeKvBf16 => "laminar_rope_kv_append_bf16",
            Self::RopeKvBf16Batched => "laminar_rope_kv_append_bf16_batched",
            Self::WeightedQkNormRopeKvBf16Batched => {
                "laminar_weighted_qk_norm_rope_kv_append_bf16_batched"
            }
            Self::QkNormRopeKvBf16 => "laminar_qk_norm_rope_kv_append_bf16",
            Self::QkNormKvNvfp4 => "laminar_qk_norm_kv_append_nvfp4",
            Self::DflashQkNormRopeKv => "laminar_dflash_qk_norm_rope_kv_append",
            Self::GqaAttnBf16 => "laminar_gqa_attn_bf16",
            Self::GqaAttnBf16Splitk => "laminar_gqa_attn_bf16_splitk",
            Self::GqaAttnNvfp4Splitk => "laminar_gqa_attn_nvfp4_splitk",
            Self::GqaAttnSplitkReduce => "laminar_gqa_attn_splitk_reduce",
            Self::QkNormRopeKvBf16Batched => "laminar_qk_norm_rope_kv_append_bf16_batched",
            Self::QkNormKvNvfp4Batched => "laminar_qk_norm_kv_append_nvfp4_batched",
            Self::GqaAttnBf16Batched => "laminar_gqa_attn_bf16_batched",
            Self::GqaAttnBf16BatchedSplitk => "laminar_gqa_attn_bf16_batched_splitk",
            Self::GqaAttnNvfp4SplitkBatched => "laminar_gqa_attn_nvfp4_splitk_batched",
            Self::MoeRouterGemmBf16F32 => "laminar_moe_router_gemm_bf16_f32",
            Self::MoeRouterSigmoidBiasTopk => "laminar_moe_router_sigmoid_bias_topk",
            Self::MoeRouterSoftmaxTopk => "laminar_moe_router_softmax_topk",
            Self::MoeRouterGroupTopk => "laminar_moe_router_group_topk",
            Self::MoeBf16W1Relu2 => "laminar_moe_bf16_w1_relu2",
            Self::MoeNvfp4W1Relu2 => "laminar_moe_nvfp4_w1_relu2",
            Self::MoeBf16DownCombine => "laminar_moe_bf16_down_combine",
            Self::MoeNvfp4W2Combine => "laminar_moe_nvfp4_w2_combine",
            Self::Mamba2Conv1dSilu => "laminar_mamba2_conv1d_silu",
            Self::Mamba2SsdScan => "laminar_mamba2_ssd_scan",
            Self::MambaRmsnormGatedBf16 => "laminar_mamba_rmsnorm_gated_bf16",
            Self::DflashConvApply => "laminar_dflash_conv_apply",
            Self::DflashAttnBf16 => "laminar_dflash_attn_bf16",
            Self::DflashTopkVocab => "laminar_dflash_topk_vocab",
            Self::DflashPackTaps => "laminar_dflash_pack_taps",
            Self::DflashSelectorScore => "laminar_dflash_selector_score",
            Self::SampleTopkpDflashF32 => "laminar_sample_topkp_dflash_f32",
            Self::IhcPreMixBf16 => "laminar_ihc_pre_mix_bf16",
            Self::IhcPostInjectBf16 => "laminar_ihc_post_inject_bf16",
            Self::IhcPostInjectPreMixBf16 => "laminar_ihc_post_inject_pre_mix_bf16",
            Self::CompressedIndexerKeyPoolF32 => "laminar_compressed_indexer_key_pool_f32",
            Self::CompressedIndexerGroupScoreF32 => "laminar_compressed_indexer_group_score_f32",
            Self::AttnSigmoidGateBf16 => "laminar_attn_sigmoid_gate_bf16",
            Self::GemmFp8B128Bf16 => "laminar_gemm_fp8_b128_bf16",
            Self::GemmInt4G128Bf16 => "laminar_gemm_int4_g128_bf16",
            Self::BmmStridedBf16 => "laminar_bmm_strided_bf16",
            Self::MoeCsrGroupU32 => "laminar_moe_csr_group_u32",
            Self::MoeInt4G128GateUpSwigluBf16 => "laminar_moe_int4_g128_gate_up_swiglu_bf16",
            Self::MoeInt4G128DownCombineBf16 => "laminar_moe_int4_g128_down_combine_bf16",
            Self::MoeInt4G128GateUpSwigluCsrBf16 => "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
            Self::MoeInt4G128DownCsrBf16 => "laminar_moe_int4_g128_down_csr_bf16",
            Self::MoeWeightedCombineBf16 => "laminar_moe_weighted_combine_bf16",
            Self::DflyMtpFusionBf16 => "laminar_dfly_mtp_fusion_bf16",
            Self::DflyMtpSlotAddBf16 => "laminar_dfly_mtp_slot_add_bf16",
            Self::DflyBuildDraftIdxI32 => "laminar_dfly_build_draft_idx_i32",
            Self::DflyLcAddArgmaxConfBf16 => "laminar_dfly_lc_add_argmax_conf_bf16",
            Self::DflyLcEmbedNormConcatBf16 => "laminar_dfly_lc_embed_norm_concat_bf16",
            Self::DflySlotScaleResidualBf16 => "laminar_dfly_slot_scale_residual_bf16",
            Self::MlaSparseKvShareAttnSinkBf16 => "laminar_mla_sparse_kv_share_attn_sink_bf16",
            Self::MlaKvRopePrepBf16 => "laminar_mla_kv_rope_prep_bf16",
            Self::MlaSwaTopkI32 => "laminar_mla_swa_topk_i32",
            Self::IndexerTokKAppendF32 => "laminar_indexer_tok_k_append_f32",
            Self::CompressedIndexerKeyPoolRopeF32 => "laminar_compressed_indexer_key_pool_rope_f32",
            Self::CompressedIndexerQRopeF32 => "laminar_compressed_indexer_q_rope_f32",
            Self::CompressedIndexerSelectTopkI32 => "laminar_compressed_indexer_select_topk_i32",
            Self::CompressedIndexerExpandGroupsI32 => {
                "laminar_compressed_indexer_expand_groups_i32"
            }
            Self::EngramGatedResidualBf16 => "laminar_engram_gated_residual_bf16",
        }
    }
}

/// Persistent decode-graph capture & replay strategy supported by a [`DeviceDriver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphMode {
    /// No persistent decode graph (e.g. Metal encodes directly into one command buffer per step).
    #[default]
    None,
    /// Capture/replay using device-resident `batch_pos_ids`/`batch_slot_offsets` batched kernels
    /// (CUDA `B = 1..=16`, ROCm `B = 1`).
    BatchedDevicePos,
    /// Capture/replay single-slot `M = 1` kernels with in-place `pos0` push-constant patching
    /// (Vulkan `CachedDecodeGraph`).
    SingleSlotPatchedPos,
}

/// Uniform cache key for persistent decode graphs across CUDA, ROCm, and Vulkan.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent decode-graph cache key discriminants"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeGraphKey {
    pub batch: usize,
    pub single_slot_kv: bool,
    pub first_slot: usize,
    pub global_base: usize,
    pub global_kv_cap: usize,
    pub n_splits_global: u32,
    pub capture_taps: bool,
    pub compute_logits: bool,
    pub run_argmax: bool,
}

/// Contextual hints passed to [`DeviceDriver`] linear/quantized matmul hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearCtx {
    /// `true` when recording a persistent decode graph.
    pub in_graph: bool,
    /// `true` when invoked from the `DFlash-2` drafter.
    pub is_dflash: bool,
}

/// Static capabilities advertised by a [`DeviceDriver`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit static feature capability flags for zero-overhead monomorphized backend dispatch"
)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DriverCaps {
    pub backend_name: &'static str,
    pub max_batch_limit: usize,
    pub default_prefill_chunk: usize,
    /// When `true`, SWA rings and Mamba-2 states use per-slot buffers ([`PerSlotLayerKv`]) instead
    /// of monolithic multi-slot slabs ([`LayerKvCache`]).
    pub per_slot_kv: bool,
    /// Minimum storage buffer byte-offset alignment (`0` when unrestricted).
    pub min_storage_offset_align: u64,
    /// Whether GPU NVFP4 embedding gather (`laminar_embed_nvfp4_bf16`) is enabled.
    pub allow_gpu_nvfp4_embed: bool,
    /// Whether `GlobalNvfp4` KV cache is supported.
    pub allow_nvfp4_kv: bool,
    /// Whether `QkNormSpec::None` global NoPE layers can use GPU 128-dim KV append.
    pub allow_none_global_nope_qk: bool,
    /// Maximum `head_dim` supported by GPU BF16 GQA attention.
    pub max_gpu_attn_head_dim: usize,
    /// Whether GPU BF16 GQA attention requires `head_dim == 128 && (n_q / n_kv) <= 16`.
    pub gpu_attn_exact_128: bool,
    /// Whether weighted `QkNormSpec::RmsNorm` is supported by GPU QK-append kernel.
    pub gpu_weighted_qk_norm: bool,
    /// Maximum Split-K partitions for attention scratch sizing.
    pub max_attn_splits: u32,
    /// Persistent decode-graph mode (`None`, `BatchedDevicePos`, `SingleSlotPatchedPos`).
    pub graph_mode: GraphMode,
    /// Maximum batch size eligible for `GraphMode::BatchedDevicePos` (`16` on CUDA, `1` on ROCm).
    pub max_graph_batch: usize,
    /// Whether `laminar_dflash_attn_bf16` grid.x is `n_q` (`true`, Metal) vs `n_kv` (`false`, CUDA/ROCm).
    pub dflash_attn_grid_nq: bool,
    /// Threadgroup/block X size for `laminar_dflash_attn_bf16` (`32` Metal, `128` CUDA/ROCm).
    pub dflash_attn_block: u32,
    /// Whether `DFlash-2` uses on-device GPU selector scoring (`true`, Metal) vs host codebooks.
    pub dflash_gpu_selector: bool,
    /// Whether `DFlash-2` captures taps into 5 buffers + defers packing (`true`, Metal).
    pub dflash_deferred_pack: bool,
    /// Whether Mistral-5 frontier ops (wide residual, GDP, DSA, clamped ReLU²) are supported.
    pub supports_mistral5: bool,
    /// Whether LoRA adapters are supported.
    pub supports_lora: bool,
    /// Minimum scratch buffer allocation size in bytes (`16` on Metal/Vulkan, `4` on CUDA/ROCm).
    pub min_scratch_bytes: usize,
    /// Whether `linear(..., add_residual = true)` can fuse residual addition on NVFP4 weights (Metal).
    pub supports_fused_nvfp4_residual_add: bool,
    /// Whether `device_ordinal == 0` is required at load time.
    pub require_device_zero: bool,
}

impl DriverCaps {
    #[inline]
    pub(super) const fn is_storage_offset_aligned(&self, byte_offset: usize) -> bool {
        self.min_storage_offset_align == 0
            || (byte_offset as u64).is_multiple_of(self.min_storage_offset_align)
    }
}

// ============================================================================
// Unified KV Storage Abstraction (Monolithic Slabs vs Per-Slot Buffers)
// ============================================================================

/// Per-layer KV / recurrent-state storage unified across monolithic slabs (CUDA/Metal) and
/// per-slot buffers (Vulkan/ROCm).
pub(super) enum KvStorage<B> {
    Monolithic(Vec<LayerKvCache<B>>),
    PerSlot(Vec<PerSlotLayerKv<B>>),
}

impl<B: DeviceBuffer> KvStorage<B> {
    #[expect(
        clippy::too_many_arguments,
        reason = "allocates monolithic or per-slot KV storage according to driver capabilities"
    )]
    pub(super) fn allocate<A: DeviceAllocator<Buf = B>>(
        spec: &DecoderArchSpec,
        alloc: &A,
        sizing: KvSizing,
        global_kv_tokens: usize,
        max_batch: usize,
        requested_kv: DecoderKvMode,
        caps: DriverCaps,
        stage: StageRange,
    ) -> Result<Self> {
        if caps.per_slot_kv {
            let caches = allocate_per_slot_layer_kv(
                spec,
                alloc,
                sizing,
                global_kv_tokens,
                max_batch,
                requested_kv,
                caps.allow_nvfp4_kv,
                stage,
                caps.backend_name,
            )?;
            Ok(Self::PerSlot(caches))
        } else {
            let (caches, _) =
                allocate_layer_kv_caches(spec, alloc, sizing, max_batch, requested_kv, stage)?;
            Ok(Self::Monolithic(caches))
        }
    }

    pub(super) fn swa_snapshot_layout(&self, swa_slot_bytes: usize) -> (usize, usize) {
        match self {
            Self::Monolithic(c) => swa_snapshot_layout(c, swa_slot_bytes),
            Self::PerSlot(c) => per_slot_swa_snapshot_layout(c, swa_slot_bytes),
        }
    }

    pub(super) fn mamba_snapshot_layout(&self) -> Vec<(usize, usize)> {
        match self {
            Self::Monolithic(c) => mamba_snapshot_layout(c),
            Self::PerSlot(c) => per_slot_mamba_snapshot_layout(c),
        }
    }

    /// Global KV buffers for the host cache across both monolithic (CUDA, Metal) and per-slot
    /// (Vulkan, ROCm) KV stores.
    pub(super) fn global_planes(&mut self, layers: &[LayerSpec]) -> Option<Vec<(&mut B, usize)>> {
        match self {
            Self::Monolithic(caches) => global_kv_planes(layers, caches),
            Self::PerSlot(caches) => per_slot_global_kv_planes(layers, caches),
        }
    }

    pub(super) fn total_byte_len(&self) -> usize {
        match self {
            Self::Monolithic(caches) => caches
                .iter()
                .map(|c| match c {
                    LayerKvCache::None => 0,
                    LayerKvCache::SwaBf16 { k, v } | LayerKvCache::GlobalBf16 { k, v } => {
                        k.byte_len() + v.byte_len()
                    }
                    LayerKvCache::GlobalNvfp4 {
                        k_u8,
                        k_sc,
                        v_u8,
                        v_sc,
                    } => k_u8.byte_len() + k_sc.byte_len() + v_u8.byte_len() + v_sc.byte_len(),
                    LayerKvCache::Mamba2State { conv, ssm, .. }
                    | LayerKvCache::GdpState { conv, ssm, .. } => conv.byte_len() + ssm.byte_len(),
                    LayerKvCache::DsaBf16 { k, v, idx_k } => {
                        k.byte_len()
                            + v.byte_len()
                            + idx_k.as_ref().map_or(0, DeviceBuffer::byte_len)
                    }
                    LayerKvCache::MlaBf16 { .. } => c.byte_len(),
                })
                .sum(),
            Self::PerSlot(caches) => caches
                .iter()
                .map(|c| match c {
                    PerSlotLayerKv::None => 0,
                    PerSlotLayerKv::SwaBf16(slots) | PerSlotLayerKv::Mamba2State { slots, .. } => {
                        slots.iter().map(|(a, b)| a.byte_len() + b.byte_len()).sum()
                    }
                    PerSlotLayerKv::GlobalBf16 { k, v } => k.byte_len() + v.byte_len(),
                    PerSlotLayerKv::GlobalNvfp4 {
                        k_u8,
                        k_sc,
                        v_u8,
                        v_sc,
                    } => k_u8.byte_len() + k_sc.byte_len() + v_u8.byte_len() + v_sc.byte_len(),
                })
                .sum(),
        }
    }

    pub(super) fn copy_snapshot_to_host<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        swa_slot_bytes: usize,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        match self {
            Self::Monolithic(caches) => copy_layer_kv_snapshot_to_host(
                caches,
                swa_slot_bytes,
                slot,
                snap,
                |buf, off, end, dst| driver.copy_dtoh(buf, off, &mut dst[..(end - off)]),
            ),
            Self::PerSlot(caches) => copy_per_slot_kv_snapshot_to_host(
                caches,
                swa_slot_bytes,
                slot,
                snap,
                |buf, len, dst| driver.copy_dtoh(buf, 0, &mut dst[..len]),
            ),
        }
    }

    pub(super) fn restore_snapshot_from_host<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        swa_slot_bytes: usize,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        match self {
            Self::Monolithic(caches) => restore_layer_kv_snapshot_from_host(
                caches,
                swa_slot_bytes,
                slot,
                snap,
                |src, buf, off, end| driver.copy_htod(&src[..(end - off)], buf, off),
            ),
            Self::PerSlot(caches) => restore_per_slot_kv_snapshot_from_host(
                caches,
                swa_slot_bytes,
                slot,
                snap,
                |src, buf| driver.copy_htod(src, buf, 0),
            ),
        }
    }

    /// Resets Mamba-2 and GDP recurrent state buffers for any slot starting fresh at `pos0 == 0`.
    pub(super) fn reset_recurrent_if_pos0<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        slices: &[KvSlotSlice],
    ) -> Result<()> {
        for slice in slices {
            if slice.pos0 != 0 {
                continue;
            }
            match self {
                Self::Monolithic(caches) => {
                    for cache in caches.iter_mut() {
                        if let LayerKvCache::Mamba2State {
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
                        } = cache
                        {
                            let cs = slice.slot * *conv_slot_bytes;
                            let ss = slice.slot * *ssm_slot_bytes;
                            driver.zero_range(conv, cs, *conv_slot_bytes)?;
                            driver.zero_range(ssm, ss, *ssm_slot_bytes)?;
                        }
                    }
                }
                Self::PerSlot(caches) => {
                    for cache in caches.iter_mut() {
                        if let PerSlotLayerKv::Mamba2State {
                            slots,
                            conv_slot_bytes,
                            ssm_slot_bytes,
                        } = cache
                        {
                            let (conv, ssm) = &mut slots[slice.slot];
                            driver.zero_range(conv, 0, *conv_slot_bytes)?;
                            driver.zero_range(ssm, 0, *ssm_slot_bytes)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Resolves `(k_buf, v_buf, base_bytes, kv_cap, is_ring)` for a BF16 GQA layer.
    pub(super) fn resolve_bf16_gqa(
        &self,
        local_l: usize,
        slot: usize,
        global_base: usize,
        global_kv_cap: usize,
        swa_ring_cap: usize,
        kv_w: usize,
    ) -> (&B, &B, usize, usize, bool) {
        match self {
            Self::Monolithic(caches) => match &caches[local_l] {
                LayerKvCache::SwaBf16 { k, v } => {
                    (k, v, slot * swa_ring_cap * kv_w * 2, swa_ring_cap, true)
                }
                LayerKvCache::GlobalBf16 { k, v } => {
                    (k, v, global_base * kv_w * 2, global_kv_cap, false)
                }
                _ => unreachable!("BF16 GQA KV cache expected"),
            },
            Self::PerSlot(caches) => match &caches[local_l] {
                PerSlotLayerKv::SwaBf16(slots) => {
                    let (k, v) = &slots[slot];
                    (k, v, 0, swa_ring_cap, true)
                }
                PerSlotLayerKv::GlobalBf16 { k, v } => {
                    (k, v, global_base * kv_w * 2, global_kv_cap, false)
                }
                _ => unreachable!("BF16 GQA KV cache expected"),
            },
        }
    }

    /// Resolves mutable `(k_buf, v_buf, base_bytes, kv_cap, is_ring)` for host-fallback BF16 GQA.
    pub(super) fn resolve_bf16_gqa_mut(
        &mut self,
        local_l: usize,
        slot: usize,
        global_base: usize,
        global_kv_cap: usize,
        swa_ring_cap: usize,
        kv_w: usize,
    ) -> (&mut B, &mut B, usize, usize, bool) {
        match self {
            Self::Monolithic(caches) => match &mut caches[local_l] {
                LayerKvCache::SwaBf16 { k, v } => {
                    (k, v, slot * swa_ring_cap * kv_w * 2, swa_ring_cap, true)
                }
                LayerKvCache::GlobalBf16 { k, v } => {
                    (k, v, global_base * kv_w * 2, global_kv_cap, false)
                }
                _ => unreachable!("BF16 GQA KV cache expected"),
            },
            Self::PerSlot(caches) => match &mut caches[local_l] {
                PerSlotLayerKv::SwaBf16(slots) => {
                    let (k, v) = &mut slots[slot];
                    (k, v, 0, swa_ring_cap, true)
                }
                PerSlotLayerKv::GlobalBf16 { k, v } => {
                    (k, v, global_base * kv_w * 2, global_kv_cap, false)
                }
                _ => unreachable!("BF16 GQA KV cache expected"),
            },
        }
    }

    /// Returns `(k_u8, k_sc, v_u8, v_sc)` if `local_l` holds a `GlobalNvfp4` KV cache.
    pub(super) fn as_global_nvfp4(&self, local_l: usize) -> Option<(&B, &B, &B, &B)> {
        match self {
            Self::Monolithic(caches) => match &caches[local_l] {
                LayerKvCache::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                } => Some((k_u8, k_sc, v_u8, v_sc)),
                _ => None,
            },
            Self::PerSlot(caches) => match &caches[local_l] {
                PerSlotLayerKv::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                } => Some((k_u8, k_sc, v_u8, v_sc)),
                _ => None,
            },
        }
    }

    /// Returns `(conv, conv_off, ssm, ssm_off)` for a Mamba-2 layer and `slot`.
    pub(super) fn resolve_mamba2_slot(
        &self,
        local_l: usize,
        slot: usize,
    ) -> (&B, usize, &B, usize) {
        match self {
            Self::Monolithic(caches) => match &caches[local_l] {
                LayerKvCache::Mamba2State {
                    conv,
                    ssm,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } => (conv, slot * *conv_slot_bytes, ssm, slot * *ssm_slot_bytes),
                _ => unreachable!("Mamba2 layer missing Mamba2State"),
            },
            Self::PerSlot(caches) => match &caches[local_l] {
                PerSlotLayerKv::Mamba2State { slots, .. } => {
                    let (conv, ssm) = &slots[slot];
                    (conv, 0, ssm, 0)
                }
                _ => unreachable!("Mamba2 layer missing Mamba2State"),
            },
        }
    }
}

// ============================================================================
// Mistral-5 Frontier Optional Hook Parameter Structs
// ============================================================================

/// Parameters for Mistral-5 wide-residual stream read/write/update.
#[derive(Clone, Copy)]
pub struct WideResidualArgs<'a, B> {
    pub streams: &'a B,
    pub sub_out1: &'a B,
    pub sub_out2: &'a B,
    pub norm1_w: &'a B,
    pub out1: &'a B,
    pub norm2_w: &'a B,
    pub out2: &'a B,
    pub num_tokens: u32,
    pub dim: u32,
    pub num_streams: u32,
    pub flags: u32,
    pub eps: f32,
    pub max_forget: f32,
    pub write_logit: [f32; 4],
    pub retention_logit: [f32; 4],
    pub read1_logit: [f32; 4],
    pub read2_logit: [f32; 4],
}

/// Parameters for one slice of Mistral-5 Gated Delta Product (GDP) recurrence.
#[derive(Clone, Copy)]
pub struct GdpSliceArgs<'a, B> {
    pub qkv_buf: &'a B,
    pub qkv_off: usize,
    pub db_buf: &'a B,
    pub db_off: usize,
    pub conv_w: &'a B,
    pub a_log: &'a B,
    pub dt_bias: &'a B,
    pub o_norm_w: &'a B,
    pub conv_state: &'a B,
    pub conv_state_off: usize,
    pub ssm_state: &'a B,
    pub ssm_state_off: usize,
    pub out_buf: &'a B,
    pub out_off: usize,
    pub num_tokens: u32,
    pub n_v_heads: u32,
    pub qk_head_dim: u32,
    pub v_head_dim: u32,
    pub num_householder: u32,
    pub conv_dim: u32,
    pub qkv_stride: u32,
    pub db_stride: u32,
    pub eps: f32,
}

/// Parameters for Mistral-5 DSA sparse MQA slice execution.
#[derive(Clone, Copy)]
pub struct DsaSliceArgs<'a, B> {
    pub qkv_buf: &'a B,
    pub qkv_off: usize,
    pub kv_k: &'a B,
    pub kv_v: &'a B,
    pub kv_base: usize,
    pub idx_q: Option<(&'a B, usize)>,
    pub idx_kw: Option<(&'a B, usize)>,
    pub idx_k_norm_w: Option<&'a B>,
    pub idx_k_norm_b: Option<&'a B>,
    pub idx_k_cache: Option<(&'a B, usize)>,
    pub idx_scores: Option<&'a B>,
    pub topk_buf: &'a B,
    pub topk_off: usize,
    pub out_buf: &'a B,
    pub out_off: usize,
    pub num_tokens: u32,
    pub pos0: u32,
    pub n_q: u32,
    pub head_dim: u32,
    pub qkv_stride: u32,
    pub q_w: u32,
    pub kv_w: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub kw_stride: u32,
    pub top_k: u32,
    pub eff_topk: u32,
    pub capacity: u32,
}

// ============================================================================
// Thin DeviceDriver Trait
// ============================================================================

/// Loaded `DFlash-2` drafter base weights paired with optional GPU-resident selector codebooks.
pub type LoadedDflashWeights<B> = (Dflash2BaseWeights<B>, Option<(B, B)>);

/// Zero-overhead hardware driver abstraction implemented by CUDA, ROCm, Metal, and Vulkan.
///
/// [`super::unified::LaminarDecoderBackend<D>`] is monomorphized statically over `D: DeviceDriver`
/// so every buffer copy, kernel launch, and linear fast-path inlines with zero vtable overhead.
pub trait DeviceDriver: Sized {
    /// Device-resident untyped byte buffer type (`CudaSlice<u8>`, `RocmBuffer`, `MetalBuffer`,
    /// `VulkanBuffer`).
    type Buf: DeviceBuffer;

    /// Optional device-resident encoded vision embedding buffer (`CudaSlice<u8>` on CUDA, `()` elsewhere).
    type VisionSpan;

    /// Static hardware capabilities and ABI parameters.
    fn caps(&self) -> DriverCaps;

    /// Human-readable device marketing name.
    fn device_name(&self) -> String;

    /// Optional currently-free device memory in bytes (used to auto-size shared GPU SLRU caches
    /// for host-offloaded MoE expert slabs).
    fn free_device_memory_bytes(&self) -> Option<usize> {
        None
    }

    // ------------------------------------------------------------------------
    // Buffer Allocation & Transfers
    // ------------------------------------------------------------------------

    /// Allocates `bytes` zero-initialized device memory.
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf>;

    /// Allocates `bytes` zero-initialized host-visible memory when cheap (e.g. Vulkan `argmax_ids`),
    /// defaulting to [`Self::alloc_zeros`].
    fn alloc_host_visible_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.alloc_zeros(bytes)
    }

    /// Allocates a device buffer initialized with `bytes`.
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf>;

    /// Copies host `src` into `dst` starting at `dst_offset` bytes.
    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()>;

    /// Synchronizes pending device work if required and copies `dst.len()` bytes from `src` at
    /// `src_offset` into host `dst`.
    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()>;

    /// Synchronous readback from `&self` (used by `DecoderBackend::read_{logits,argmax,hidden_bf16}`
    /// after `forward_chunk` has flushed/synchronized).
    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()>;

    /// Device-to-device copy of `bytes` from `src[src_offset..]` into `dst[dst_offset..]`.
    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()>;

    /// Strided 2D device-to-device copy (`height` rows of `width` bytes).
    /// Defaults to `height` calls to [`Self::copy_dtod`]; CUDA overrides with `cuMemcpy2DAsync_v2`.
    #[expect(
        clippy::too_many_arguments,
        reason = "standard 2D pitched device copy signature"
    )]
    fn copy_dtod_2d(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        src_pitch: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        for r in 0..height {
            self.copy_dtod(
                src,
                src_offset + r * src_pitch,
                dst,
                dst_offset + r * dst_pitch,
                width,
            )?;
        }
        Ok(())
    }

    /// Zeroes `bytes` in `dst` starting at `offset`.
    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()>;

    /// Flushes any queued command buffer / graph batch and waits until the device is idle.
    fn sync(&mut self) -> Result<()>;

    /// Flushes any batched command buffer (Metal/Vulkan) at the end of a forward chunk while
    /// leaving async GPU streams (CUDA/ROCm) overlapping without a full host stall.
    fn flush_pending_work(&mut self) -> Result<()> {
        Ok(())
    }

    /// Submits any queued GPU work asynchronously without blocking the host thread so CPU I/O
    /// (e.g. local Engram NVMe reads for deeper layers) can overlap with GPU execution.
    fn commit_async(&mut self) -> Result<()> {
        Ok(())
    }

    /// Copies `src` into a disjoint device buffer that is NOT read or written by any in-flight
    /// GPU work submitted via [`Self::commit_async`], avoiding a host stall on unified memory.
    fn copy_htod_disjoint(
        &mut self,
        src: &[u8],
        dst: &mut Self::Buf,
        dst_offset: usize,
    ) -> Result<()> {
        self.copy_htod(src, dst, dst_offset)
    }

    /// Loads `DFlash-2` base weights (and optional GPU selector codebooks when
    /// `caps.dflash_gpu_selector` is `true`) from `index`. Metal overrides this to use its
    /// zero-copy mmap `MetalShardAllocator`.
    fn load_dflash_weights(
        &self,
        index: &ShardIndex,
        cfg: &siphon::MuseGlimmerDflashConfig,
    ) -> Result<LoadedDflashWeights<Self::Buf>> {
        let alloc = DriverAlloc(self);
        let weights = load_dflash2_base_weights(index, &alloc, cfg)?;
        let gpu_cbs = if self.caps().dflash_gpu_selector {
            let cb_shape = [cfg.vocab_size, cfg.selector_rank];
            let pred = load_bf16_tensor(
                index,
                &alloc,
                "candidate_selector.predecessor_codebook",
                &cb_shape,
            )?;
            let succ = load_bf16_tensor(
                index,
                &alloc,
                "candidate_selector.successor_codebook",
                &cb_shape,
            )?;
            Some((pred, succ))
        } else {
            None
        };
        Ok((weights, gpu_cbs))
    }

    /// Extra driver-private scratch bytes (e.g. CUDA W4A4/W4A8 activation quant buffers) included
    /// in VRAM budget telemetry.
    fn extra_scratch_vram_bytes(&self) -> usize {
        0
    }

    // ------------------------------------------------------------------------
    // Canonical Laminar Kernel Dispatch
    // ------------------------------------------------------------------------

    /// Returns `true` if canonical kernel `id` was compiled into this driver instance.
    fn has_kernel(&self, id: KernelId) -> bool;

    /// Launches canonical Laminar kernel `id` with `(grid, block, shared_mem, args)`.
    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()>;

    /// Returns `(grid, block)` for canonical attention kernels whose tile geometry varies across
    /// CUDA, Metal, ROCm, and Vulkan.
    fn attn_launch_geometry(
        &self,
        id: KernelId,
        n_q: usize,
        n_kv: usize,
        rows: usize,
        n_splits: u32,
    ) -> ([u32; 3], [u32; 3]) {
        let _ = n_kv;
        match id {
            KernelId::GqaAttnBf16Splitk
            | KernelId::GqaAttnNvfp4Splitk
            | KernelId::GqaAttnBf16BatchedSplitk
            | KernelId::GqaAttnNvfp4SplitkBatched => {
                ([n_q as u32, rows as u32, n_splits], [128, 1, 1])
            }
            _ => ([n_q as u32, rows as u32, 1], [128, 1, 1]),
        }
    }

    /// Chooses the Split-K partition count for attention given effective KV length and query rows.
    fn choose_attn_splits(&self, eff_kv: usize, rows: usize) -> u32 {
        let _ = (eff_kv, rows);
        1
    }

    // ------------------------------------------------------------------------
    // Hardware-Optimal Linear & Quantized Matmul Hooks
    // ------------------------------------------------------------------------

    /// Computes `y = x @ W^T` (or `y += x @ W^T` when `add_residual` is `true` and supported).
    /// Returns `Ok(true)` iff `add_residual` was fused into the matmul kernel; `Ok(false)` means
    /// the caller must perform the residual add separately.
    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool>;

    /// Returns `true` when experimental ReLU² active-K column-major zero-weight-skipping GEMV
    /// (`SIPHON_EXPERIMENTAL_RELU2_SPARSE=1`) is enabled on this driver.
    fn supports_relu2_sparse_colmajor(&self) -> bool {
        false
    }

    /// Executes experimental `M == 1` active-K zero-weight-skipping GEMV against a column-major
    /// `[K, N]` `BF16` (`int8_scales == None`) or per-row `INT8` (`int8_scales == Some`) weight.
    /// Returns `Ok(true)` when executed, or `Ok(false)` to fall back to dense `linear`.
    fn linear_relu2_sparse_colmajor(
        &mut self,
        _x: BufSlice<'_, Self::Buf>,
        _w_kn: &Self::Buf,
        _int8_scales: Option<&Self::Buf>,
        _y: BufSlice<'_, Self::Buf>,
        _n: usize,
        _k: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Dispatches canonical block-128×128 FP8 E4M3fn W8A16 GEMM (`laminar_gemm_fp8_b128_bf16`).
    #[expect(
        clippy::too_many_arguments,
        reason = "standard GEMM argument list (x, q, s, y, m, n, k)"
    )]
    fn linear_fp8_b128(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        q: &Self::Buf,
        s: &Self::Buf,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        let mut a = KernelArgs::new();
        a.slice(x)
            .buf(q)
            .buf(s)
            .slice(y)
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        let grid_x = if m == 1 {
            (n as u32).div_ceil(16)
        } else {
            (n as u32).div_ceil(4)
        };
        self.launch_kernel(
            KernelId::GemmFp8B128Bf16,
            [grid_x, (m as u32).div_ceil(8), 1],
            [128, 1, 1],
            0,
            &a,
        )?;
        Ok(false)
    }

    /// Dispatches canonical symmetric packed INT4 group-128 W4A16 GEMM (`laminar_gemm_int4_g128_bf16`).
    #[expect(
        clippy::too_many_arguments,
        reason = "standard GEMM argument list (x, w_packed, scales, y, m, n, k)"
    )]
    fn linear_int4_g128(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_packed: &Self::Buf,
        scales: &Self::Buf,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        let mut a = KernelArgs::new();
        a.slice(x)
            .buf(w_packed)
            .buf(scales)
            .slice(y)
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        self.launch_kernel(
            KernelId::GemmInt4G128Bf16,
            [(n as u32).div_ceil(4), (m as u32).div_ceil(4), 1],
            [128, 1, 1],
            0,
            &a,
        )?;
        Ok(false)
    }

    /// Optional fused 4-way Q/K/V/Gate projection. Defaults to separate [`Self::linear`] calls.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused 4-way Q/K/V/Gate projection hook"
    )]
    fn linear_qkvg(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &LinearWeight<Self::Buf>,
        wk: &LinearWeight<Self::Buf>,
        wv: &LinearWeight<Self::Buf>,
        wg: Option<&LinearWeight<Self::Buf>>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        g_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        let _ = self.linear(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear(x, wv, v_out, m, false, ctx)?;
        if let Some(w_gate) = wg {
            let _ = self.linear(x, w_gate, g_out, m, false, ctx)?;
        }
        Ok(())
    }

    /// Optional fused 3-way NVFP4 Q/K/V projection (used by `DFlash-2`). Defaults to 3 linear calls.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused 3-way Q/K/V projection hook for DFlash-2"
    )]
    fn linear_nvfp4_qkv(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &Nvfp4Linear<Self::Buf>,
        wk: &Nvfp4Linear<Self::Buf>,
        wv: &Nvfp4Linear<Self::Buf>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        self.linear_nvfp4(x, wq, q_out, m, false, ctx)?;
        self.linear_nvfp4(x, wk, k_out, m, false, ctx)?;
        self.linear_nvfp4(x, wv, v_out, m, false, ctx)?;
        Ok(())
    }

    /// Direct NVFP4 linear dispatch (helper for `DFlash-2` and default hooks).
    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool>;

    /// Optional fused NVFP4 `gate_proj` + `up_proj` + SwiGLU. Returns `Ok(true)` if executed fused.
    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<bool> {
        let _ = (x, w_gate, w_up, out, m, ctx);
        Ok(false)
    }

    /// NVFP4 LM-head / router GEMM producing FP32 logits with optional `out_mul` and `softcap`.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical NVFP4 LM-head FP32 output ABI"
    )]
    fn lm_head_nvfp4_f32(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        logits_f32: BufSlice<'_, Self::Buf>,
        m: usize,
        vocab: usize,
        hidden: usize,
        out_mul: f32,
        softcap: f32,
        ctx: LinearCtx,
    ) -> Result<()>;

    /// BF16 GEMM specialized for small `N` (LoRA rank `R` and `DFlash-2` `sel_hidden_proj`).
    fn gemm_bf16_small_n(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;

    /// Fused post-block RMSNorm + residual add-inplace: `residual += rmsnorm(x, w)`.
    /// Returns `Ok(true)` if the backend executed the fused kernel, or `Ok(false)` to fall back
    /// to separate `RmsNormBf16` + `AddInplaceBf16` launches.
    #[expect(
        clippy::too_many_arguments,
        reason = "standard fused RMSNorm+Add buffer and scalar parameter list"
    )]
    fn try_launch_rmsnorm_add_inplace(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Self::Buf,
        residual: BufSlice<'_, Self::Buf>,
        eps: f32,
        dim: usize,
        rows: usize,
        plus_one: u32,
    ) -> Result<bool> {
        let _ = (x, w, residual, eps, dim, rows, plus_one);
        Ok(false)
    }

    /// Returns `true` if `try_launch_ihc_post_inject_pre_mix_rmsnorm` supports fusing an optional
    /// `add_rhs` residual (`sub_out + moe_shared_out`) in-register before post-RMSNorm / iHC.
    fn supports_ihc_add_rhs(&self) -> bool {
        false
    }

    /// Fused Hy4.1 iHC 4-stream optional `add_rhs`, optional post-RMSNorm, post-inject, pre-mix,
    /// and pre-RMSNorm (`streams`, `out_hidden`, `out_post`, and `out_normed` in one fused pass or
    /// 2-stage split-8). Returns `Ok(true)` if executed; `Ok(false)` falls back to separate ops.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused double-norm iHC binds all 12 buffers and scalar args"
    )]
    fn try_launch_ihc_post_inject_pre_mix_rmsnorm(
        &mut self,
        streams: &Self::Buf,
        block_out: &Self::Buf,
        prev_post: &Self::Buf,
        fn_w: &Self::Buf,
        base: &Self::Buf,
        scale: &Self::Buf,
        out_hidden: &Self::Buf,
        out_post: &Self::Buf,
        norm_w: &Self::Buf,
        out_normed: &Self::Buf,
        post_norm: Option<(&Self::Buf, f32, u32)>,
        add_rhs: Option<&Self::Buf>,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
        norm_eps: f32,
        plus_one: u32,
    ) -> Result<bool> {
        let _ = (
            streams,
            block_out,
            prev_post,
            fn_w,
            base,
            scale,
            out_hidden,
            out_post,
            norm_w,
            out_normed,
            post_norm,
            add_rhs,
            n_tokens,
            num_streams,
            dim,
            rms_eps,
            hc_eps,
            hc_mag,
            norm_eps,
            plus_one,
        );
        Ok(false)
    }

    /// Fused Hy4.1 DSA indexer `k_norm` (BF16 RMSNorm, `plus_one=0`) + FP32 token-key append
    /// (`tok_k_out[(dst_pos0 + t) * head_dim + d]`). Eliminates 1 `RmsNormBf16` dispatch + barrier
    /// per layer. Returns `Ok(true)` if executed.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused indexer RMSNorm + FP32 token-key append"
    )]
    fn try_launch_indexer_rmsnorm_tok_k_append(
        &mut self,
        x_bf16: &Self::Buf,
        norm_w_bf16: &Self::Buf,
        tok_k_out_f32: &Self::Buf,
        n_toks: usize,
        head_dim: usize,
        dst_pos0: usize,
        eps: f32,
    ) -> Result<bool> {
        let _ = (
            x_bf16,
            norm_w_bf16,
            tok_k_out_f32,
            n_toks,
            head_dim,
            dst_pos0,
            eps,
        );
        Ok(false)
    }

    /// BF16 GEMM (used by `DFlash-2` BF16 projections and general BF16 fallback).
    fn gemm_bf16(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;

    // ------------------------------------------------------------------------
    // Persistent Decode-Graph Capture & Replay Hook
    // ------------------------------------------------------------------------

    /// Replays a cached persistent decode graph for `(key, pos0)`, or captures one via `record`,
    /// caches it under `key`, and launches it.
    fn run_or_capture_decode_graph<F>(
        &mut self,
        _key: DecodeGraphKey,
        _pos0: usize,
        _record: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        bail!("decode graph capture not supported by this driver")
    }

    /// Returns `true` if the driver's runtime flags currently permit persistent decode graphs.
    fn graphs_enabled(&self) -> bool {
        self.caps().graph_mode != GraphMode::None
    }

    // ------------------------------------------------------------------------
    // Optional Backend Extensions (TP, Vision, Mistral-5 Frontier Ops)
    // ------------------------------------------------------------------------

    /// Tensor-parallel in-place BF16 AllReduce across ranks (`sub_out[..n_elems]`).
    fn tp_all_reduce_bf16(&mut self, _buf: &mut Self::Buf, _n_elems: usize) -> Result<()> {
        Ok(())
    }

    /// Optional fused TP AllReduce + in-place ResidualAdd + RMSNorm for small-M decode.
    /// Returns `Ok(true)` if executed (updating `residual` and writing `normed_out`), or
    /// `Ok(false)` to fall back to separate `tp_all_reduce_bf16` + residual add + RMSNorm.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches fused collective+norm kernel ABI"
    )]
    fn tp_all_reduce_res_rmsnorm_bf16(
        &mut self,
        _partial: &Self::Buf,
        _residual: &mut Self::Buf,
        _norm_w: &Self::Buf,
        _normed_out: &mut Self::Buf,
        _n_toks: usize,
        _hidden: usize,
        _eps: f32,
        _plus_one: bool,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Encodes multimodal images into driver-resident vision spans.
    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        _cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        ensure!(
            images.is_empty(),
            "multimodal inputs are not yet supported by the {} backend",
            self.caps().backend_name
        );
        Ok(EncodedVisionBatch::default())
    }

    /// Copies `bytes` from an encoded vision span into the residual stream buffer.
    fn splice_vision_span(
        &mut self,
        _span: &Self::VisionSpan,
        _src_offset: usize,
        _dst: &mut Self::Buf,
        _dst_offset: usize,
        _bytes: usize,
    ) -> Result<()> {
        bail!(
            "multimodal vision splicing is not yet supported by the {} backend",
            self.caps().backend_name
        )
    }

    /// Hook invoked after a multimodal prefill finishes.
    fn after_vision_prefill(&mut self) {}

    // Mistral-5 frontier optional hooks (implemented by CUDA & Metal).

    fn mistral5_wide_residual(&mut self, _args: WideResidualArgs<'_, Self::Buf>) -> Result<()> {
        bail!("Mistral-5 wide residual is not supported by this backend")
    }

    fn mistral5_clamped_relu2_inplace(
        &mut self,
        _buf: &Self::Buf,
        _n_elems: u32,
        _clamp_scale: f32,
    ) -> Result<()> {
        bail!("Mistral-5 clamped ReLU² is not supported by this backend")
    }

    fn mistral5_gdp_slice(&mut self, _args: GdpSliceArgs<'_, Self::Buf>) -> Result<()> {
        bail!("Mistral-5 GDP mixer is not supported by this backend")
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Mistral-5 LayerNorm hook for DSA indexer"
    )]
    fn mistral5_layernorm(
        &mut self,
        _x: &Self::Buf,
        _w: &Self::Buf,
        _b: &Self::Buf,
        _y: &Self::Buf,
        _num_tokens: u32,
        _dim: u32,
        _eps: f32,
    ) -> Result<()> {
        bail!("Mistral-5 LayerNorm is not supported by this backend")
    }

    fn mistral5_dsa_slice(&mut self, _args: DsaSliceArgs<'_, Self::Buf>) -> Result<()> {
        bail!("Mistral-5 DSA mixer is not supported by this backend")
    }

    #[expect(clippy::too_many_arguments, reason = "Mistral-5 clamped MoE W1 hook")]
    fn mistral5_moe_nvfp4_w1_clamped(
        &mut self,
        _x: &Self::Buf,
        _topk_ids: &Self::Buf,
        _w_u8: &Self::Buf,
        _sc_u8: &Self::Buf,
        _out: &Self::Buf,
        _num_tokens: u32,
        _topk: u32,
        _latent_dim: u32,
        _hidden_dim: u32,
        _global_scale: f32,
        _clamp_scale: f32,
    ) -> Result<()> {
        bail!("Mistral-5 clamped NVFP4 MoE is not supported by this backend")
    }

    // DoSA++ (`flash-indexer`) optional compressed FP32 group-indexer hook (Metal & CUDA).

    /// Returns `true` when this backend supports GPU DoSA++ (`flash-indexer`) over FP32
    /// compressed group keys (`idx_grp_k`).
    fn supports_dosa_compressed_f32(&self) -> bool {
        false
    }

    /// Runs GPU DoSA++ (`flash-indexer`) on FP32 roped queries, FP32 compressed group keys, and
    /// FP32 head weights, writing up to `prior_group_budget` strict prior group IDs per query
    /// (`< pos / kpool`, padded with `-1`) into `out_group_ids`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit DoSA++ compressed FP32 indexer GPU dispatch ABI"
    )]
    fn dosa_compressed_indexer_f32(
        &mut self,
        _q_f32: BufSlice<'_, Self::Buf>,
        _k_grp_f32: BufSlice<'_, Self::Buf>,
        _w_f32: BufSlice<'_, Self::Buf>,
        _out_group_ids: BufSlice<'_, Self::Buf>,
        _seq_len: usize,
        _n_heads: usize,
        _head_dim: usize,
        _n_groups: usize,
        _start_pos: usize,
        _kpool: usize,
        _prior_group_budget: usize,
        _weights_scale: f32,
        _cfg: &crate::dosa_indexer::DosaIndexerConfig,
    ) -> Result<()> {
        bail!("DoSA++ compressed FP32 indexer is not supported by this backend")
    }
}

/// Maximum token count (`M`) supported by the fused TP AllReduce + ResidualAdd + RMSNorm kernel
/// (one CTA per token, bounded by the fixed 16-block collective grid).
pub(crate) const TP_FUSED_NORM_MAX_TOKS: usize = 16;

/// Minimum BF16 element count (`256 * 1024` = 512 KiB) above which `MappedHost` TP AllReduce
/// switches from the 1-shot GPU kernel to DMA-pipelined PCIe Copy Engine transfers outside CUDA
/// Graph capture.
pub(crate) const TP_DMA_PIPELINE_MIN_ELEMS: usize = 256 * 1024;

/// Transport mode used by a same-node CUDA tensor-parallel communicator.
#[cfg_attr(
    not(any(test, target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "used by tp_cuda on Linux/Windows and unit-tested on all platforms"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TpCommKind {
    /// Single rank (`world_size == 1`); collectives are no-ops.
    SingleRank,
    /// Peer-to-peer GPU VRAM direct access (`cudaDeviceCanAccessPeer == 1`).
    P2p,
    /// Portable zero-copy mapped host memory (`CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP`).
    MappedHost,
    /// Legacy host-pinned CPU reduction fallback (`SIPHON_TP_HOST_FALLBACK=1`).
    HostPinned,
}

impl TpCommKind {
    /// Returns `true` when collectives can execute cleanly inside CUDA Graph capture/replay.
    #[cfg_attr(
        not(any(test, target_os = "linux", target_os = "windows")),
        expect(
            dead_code,
            reason = "used by tp_cuda on Linux/Windows and unit-tested on all platforms"
        )
    )]
    #[must_use]
    pub(crate) const fn is_gpu_graph_safe(self) -> bool {
        matches!(self, Self::SingleRank | Self::P2p | Self::MappedHost)
    }

    /// Human-readable mode label for device summary telemetry.
    #[must_use]
    #[cfg_attr(
        not(any(test, target_os = "linux", target_os = "windows")),
        expect(
            dead_code,
            reason = "formatted in CUDA TP device_summary on Linux/Windows"
        )
    )]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::SingleRank => "SingleRank",
            Self::P2p => "P2P",
            Self::MappedHost => "MappedHost",
            Self::HostPinned => "HostPinned",
        }
    }
}

/// Execution regime selected for a single TP BF16 AllReduce call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TpCollectiveRegime {
    /// No-op (`world_size <= 1` or `n_elems == 0`).
    NoOp,
    /// Single-launch GPU collective kernel (`laminar_tp_allreduce_1shot_bf16`).
    GpuOneShot,
    /// Async PCIe Copy Engine DMA pipeline + local VRAM reduction (`laminar_tp_reduce_slices_bf16`).
    DmaPipelined,
    /// Legacy host-sync + CPU FP32 reduction fallback.
    HostPinnedCpu,
}

/// Selects the optimal TP AllReduce execution regime for `(kind, n_elems, in_cuda_graph)`.
#[must_use]
#[cfg_attr(
    not(any(test, target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "called by tp_cuda on Linux/Windows and unit-tested on all platforms"
    )
)]
pub(crate) const fn select_tp_allreduce_regime(
    kind: TpCommKind,
    n_elems: usize,
    in_cuda_graph: bool,
) -> TpCollectiveRegime {
    if n_elems == 0 {
        return TpCollectiveRegime::NoOp;
    }
    match kind {
        TpCommKind::SingleRank => TpCollectiveRegime::NoOp,
        TpCommKind::P2p => TpCollectiveRegime::GpuOneShot,
        TpCommKind::MappedHost => {
            if !in_cuda_graph && n_elems > TP_DMA_PIPELINE_MIN_ELEMS {
                TpCollectiveRegime::DmaPipelined
            } else {
                TpCollectiveRegime::GpuOneShot
            }
        }
        TpCommKind::HostPinned => TpCollectiveRegime::HostPinnedCpu,
    }
}

/// Returns `true` when the fused TP AllReduce + ResidualAdd + RMSNorm kernel can execute.
#[must_use]
#[cfg_attr(
    not(any(test, target_os = "linux", target_os = "windows")),
    expect(
        dead_code,
        reason = "called by tp_cuda on Linux/Windows and unit-tested on all platforms"
    )
)]
pub(crate) const fn can_use_fused_tp_res_rmsnorm(kind: TpCommKind, n_toks: usize) -> bool {
    matches!(kind, TpCommKind::P2p | TpCommKind::MappedHost)
        && n_toks > 0
        && n_toks <= TP_FUSED_NORM_MAX_TOKS
}

/// Thin adapter allowing any [`DeviceDriver`] to serve as a [`DeviceAllocator`] during weight and
/// KV cache loading.
pub(super) struct DriverAlloc<'a, D: DeviceDriver>(pub &'a D);

impl<D: DeviceDriver> DeviceAllocator for DriverAlloc<'_, D> {
    type Buf = D::Buf;

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.0.alloc_zeros(bytes)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        self.0.upload_bytes(bytes)
    }
}

#[cfg(test)]
mod tp_regime_tests {
    use super::*;

    #[test]
    fn tp_comm_kind_graph_safety_and_labels() {
        assert!(TpCommKind::SingleRank.is_gpu_graph_safe());
        assert!(TpCommKind::P2p.is_gpu_graph_safe());
        assert!(TpCommKind::MappedHost.is_gpu_graph_safe());
        assert!(!TpCommKind::HostPinned.is_gpu_graph_safe());

        assert_eq!(TpCommKind::P2p.label(), "P2P");
        assert_eq!(TpCommKind::MappedHost.label(), "MappedHost");
        assert_eq!(TpCommKind::HostPinned.label(), "HostPinned");
    }

    #[test]
    fn tp_allreduce_regime_selection_matrix() {
        // Zero elements and single rank are always NoOp.
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::MappedHost, 0, false),
            TpCollectiveRegime::NoOp
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::SingleRank, 1_048_576, false),
            TpCollectiveRegime::NoOp
        );

        // P2P always stays on 1-shot GPU collective regardless of size or graph capture.
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::P2p, 4096, false),
            TpCollectiveRegime::GpuOneShot
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::P2p, 512 * 8192, false),
            TpCollectiveRegime::GpuOneShot
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::P2p, 512 * 8192, true),
            TpCollectiveRegime::GpuOneShot
        );

        // MappedHost: <= 256K elems uses 1-shot; > 256K outside graph uses DMA pipeline;
        // inside CUDA graph capture stays on 1-shot so graph capture stays valid.
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::MappedHost, 8192, false),
            TpCollectiveRegime::GpuOneShot
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::MappedHost, TP_DMA_PIPELINE_MIN_ELEMS, false),
            TpCollectiveRegime::GpuOneShot
        );
        assert_eq!(
            select_tp_allreduce_regime(
                TpCommKind::MappedHost,
                TP_DMA_PIPELINE_MIN_ELEMS + 1,
                false
            ),
            TpCollectiveRegime::DmaPipelined
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::MappedHost, 512 * 8192, false),
            TpCollectiveRegime::DmaPipelined
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::MappedHost, 512 * 8192, true),
            TpCollectiveRegime::GpuOneShot
        );

        // Legacy HostPinned fallback always uses CPU reduction.
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::HostPinned, 4096, false),
            TpCollectiveRegime::HostPinnedCpu
        );
        assert_eq!(
            select_tp_allreduce_regime(TpCommKind::HostPinned, 512 * 8192, false),
            TpCollectiveRegime::HostPinnedCpu
        );
    }

    #[test]
    fn tp_fused_res_rmsnorm_eligibility() {
        for kind in [TpCommKind::P2p, TpCommKind::MappedHost] {
            assert!(!can_use_fused_tp_res_rmsnorm(kind, 0));
            assert!(can_use_fused_tp_res_rmsnorm(kind, 1));
            assert!(can_use_fused_tp_res_rmsnorm(kind, TP_FUSED_NORM_MAX_TOKS));
            assert!(!can_use_fused_tp_res_rmsnorm(
                kind,
                TP_FUSED_NORM_MAX_TOKS + 1
            ));
        }
        assert!(!can_use_fused_tp_res_rmsnorm(TpCommKind::SingleRank, 1));
        assert!(!can_use_fused_tp_res_rmsnorm(TpCommKind::HostPinned, 1));
    }
}
