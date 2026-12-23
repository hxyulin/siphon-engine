//! Canonical Laminar Metal compute pipelines, precomputed `T16` LUT buffers (`"T16Q"`/`"T16P"`),
//! typed `#[repr(C)]` parameter structs, and composite GPU sub-block dispatchers (mHC, grouped
//! Wo, MoE across BF16 / NVFP4-PE / MXFP4 / T16 K=2..=8 / AbsVQ / QTIP-V2).

use std::collections::BTreeSet;

use anyhow::{Context as _, Result, bail, ensure};
use siphon_kernels::{
    CanonicalBundleSpec, T16_GAUSS_S10_FLAG, T16_GAUSS_S12_FLAG, build_t12_metal_pair_lut_bytes,
    build_t16_metal_lut_bytes, build_t16_metal_lut_bytes_gauss,
    emit_canonical_decoder_metal_source,
};

use super::fast_ops::Dsv41MetalFastOps;
use super::fp8_fast::Dsv41MetalFp8Fast;
use super::fused_ops::Dsv41MetalFusedOps;
use super::glue::Dsv41MetalGlueKernels;
use super::macro_fused::Dsv41MetalMacroFused;
use super::nvfp4_fast::Dsv41MetalNvfp4Fast;
use super::t16_prefill::Dsv41MetalT16Prefill;
use super::t16_verify::Dsv41MetalT16Verify;
use super::weights::{
    MetalAbsVqCodebooks, MetalExpertWeight, MetalHcWeights, MetalHeadWeight, MetalLinearWeight,
    MetalMoeWeights, MetalWoAWeight,
};
use crate::dsv41::Dsv41ScoringFunc;
use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

/// Pre-allocated Metal scratch buffers for unique-expert CSR grouping + hoisted FWHT.
pub(super) struct MetalMoeCsrScratch {
    pub(super) unique_expert_ids: MetalBuffer,
    pub(super) csr_offsets: MetalBuffer,
    pub(super) sorted_tok_slot: MetalBuffer,
    pub(super) num_unique_out: MetalBuffer,
    pub(super) x_rot_bf16: MetalBuffer,
    pub(super) x_sorted_bf16: MetalBuffer,
    pub(super) eh_rot_bf16: MetalBuffer,
    pub(super) w2_slot_out: MetalBuffer,
}

impl MetalMoeCsrScratch {
    pub(super) fn new(
        dev: &MetalDevice,
        cap_seq: usize,
        max_topk: usize,
        d: usize,
        inter: usize,
    ) -> Result<Self> {
        let cap_slots = (cap_seq * max_topk).max(1);
        let prefill_slot_bytes = if cap_seq >= 2 {
            (cap_slots * d).max(1) * size_of::<u16>()
        } else {
            16
        };
        Ok(Self {
            unique_expert_ids: dev.alloc_buffer(cap_slots * size_of::<u32>())?,
            csr_offsets: dev.alloc_buffer((cap_slots + 1) * size_of::<u32>())?,
            sorted_tok_slot: dev.alloc_buffer(cap_slots * size_of::<u32>())?,
            num_unique_out: dev.alloc_buffer(size_of::<u32>())?,
            x_rot_bf16: dev.alloc_buffer((cap_seq * d).max(1) * size_of::<u16>())?,
            x_sorted_bf16: dev.alloc_buffer(prefill_slot_bytes)?,
            eh_rot_bf16: dev.alloc_buffer((cap_slots * inter).max(1) * size_of::<u16>())?,
            w2_slot_out: dev.alloc_buffer(prefill_slot_bytes)?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        (self.unique_expert_ids.len()
            + self.csr_offsets.len()
            + self.sorted_tok_slot.len()
            + self.num_unique_out.len()
            + self.x_rot_bf16.len()
            + self.x_sorted_bf16.len()
            + self.eh_rot_bf16.len()
            + self.w2_slot_out.len()) as u64
    }
}

// ---------------------------------------------------------------------------
// Exact `#[repr(C)]` Parameter Structs Matching Laminar Metal Codegen
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBf16Params {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmFp8B32Params {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvNvfp4Params {
    gs2: f32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmNvfp4Params {
    gs2: f32,
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvInt8RowwiseParams {
    m: u32,
    n: u32,
    k: u32,
    out_mul: f32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    n_elems: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClippedSwiGluParams {
    n_elems: u32,
    alpha: f32,
    limit: f32,
    up_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxParams {
    rows: u32,
    vocab: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TopkF32I32Params {
    n_rows: u32,
    len: u32,
    score_stride: u32,
    top_k: u32,
    index_offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantPackNvfp4Params {
    n_rows: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcSinkhornParams {
    n_tokens: u32,
    num_streams: u32,
    sinkhorn_iters: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcPreParams {
    n_tokens: u32,
    num_streams: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcPreRmsnormParams {
    rows: u32,
    hc: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcPostParams {
    n_tokens: u32,
    num_streams: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatedStreamInjectParams {
    n_tokens: u32,
    num_streams: u32,
    dim: u32,
    eps: f32,
    clamp_min: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopePartialParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rope_offset: u32,
    rope_dim: u32,
    inverse: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SparseKvAttnSinkParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
    max_k: u32,
    softmax_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IndexerScoreParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRouterGroupTopkParams {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    scoring_mode: u32,
    has_bias: u32,
    renorm: u32,
    routed_scaling_factor: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeCsrGroupParams {
    total_slots: u32,
    num_experts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fwht256Params {
    rows: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeBf16GateUpParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeBf16DownParams {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeQuantGateUpParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
    swiglu_limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsvqGateUpDirectParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
    group_shift: u32,
    swiglu_limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsvqGateUpCsrParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsvqDownDirectParams {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsvqDownCsrParams {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
    pre_rotated: u32,
}

/// Builds the precomputed `T16` Metal LUT buffer for `k_bits in 2..=8` using Laminar's canonical
/// host LUT builder (`"T16Q"` for `K=2, 3`; `"T16P"` for `K=4..=8`).
fn build_t16_metal_lut(dev: &MetalDevice, k_bits: u32) -> Result<MetalBuffer> {
    dev.buffer_from_bytes(&build_t16_metal_lut_bytes(k_bits))
}

fn build_t16_metal_lut_gauss_s10(dev: &MetalDevice, k_bits: u32) -> Result<MetalBuffer> {
    dev.buffer_from_bytes(&build_t16_metal_lut_bytes_gauss(k_bits))
}

fn build_t16_metal_lut_gauss_s12(dev: &MetalDevice, k_bits: u32) -> Result<MetalBuffer> {
    dev.buffer_from_bytes(&build_t12_metal_pair_lut_bytes(k_bits))
}

/// Compiled canonical Laminar `laminar_*` Metal pipelines + glue shaders + `T16` LUT buffers.
pub struct Dsv41MetalKernels {
    _lib: MetalLibrary,
    pub is_metal4: bool,
    pub rmsnorm_bf16: MetalPipeline,
    pub gemm_bf16: MetalPipeline,
    pub gemm_bf16_small_n: MetalPipeline,
    pub gemm_fp8_b32_ue8m0_bf16: MetalPipeline,
    pub gemv_nvfp4_bf16: Option<MetalPipeline>,
    pub gemm_nvfp4_bf16: Option<MetalPipeline>,
    pub gemm_nvfp4_prefill_bf16: Option<MetalPipeline>,
    pub gemv_int8_rowwise_f32: MetalPipeline,
    pub add_inplace_bf16: MetalPipeline,
    pub swiglu_bf16: MetalPipeline,
    pub clipped_swiglu_bf16: MetalPipeline,
    pub argmax_f32: MetalPipeline,
    pub topk_f32_i32: MetalPipeline,
    pub quant_pack_nvfp4_b16_bf16: MetalPipeline,
    pub mhc_sinkhorn_f32: MetalPipeline,
    pub mhc_pre_bf16: MetalPipeline,
    pub mhc_pre_rmsnorm_bf16: Option<MetalPipeline>,
    pub mhc_post_bf16: MetalPipeline,
    pub gated_stream_inject_bf16: MetalPipeline,
    pub rope_interleaved_partial_bf16: MetalPipeline,
    pub sparse_kv_attn_sink_bf16: MetalPipeline,
    pub sparse_kv_attn_sink_nvfp4: MetalPipeline,
    pub indexer_score_bf16: MetalPipeline,
    pub moe_router_group_topk: MetalPipeline,
    pub moe_csr_group_u32: Option<MetalPipeline>,
    pub fwht256_bf16: Option<MetalPipeline>,
    pub moe_bf16_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_bf16_down_combine: Option<MetalPipeline>,
    pub moe_nvfp4_pe_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_nvfp4_pe_w2_combine: Option<MetalPipeline>,
    pub moe_nvfp4_pe_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_nvfp4_pe_w2_combine_csr: Option<MetalPipeline>,
    pub moe_mxfp4_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_mxfp4_w2_combine: Option<MetalPipeline>,
    pub moe_mxfp4_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_mxfp4_w2_combine_csr: Option<MetalPipeline>,
    pub moe_absvq4d256_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_absvq4d256_w2_combine: Option<MetalPipeline>,
    pub moe_absvq4d256_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_absvq4d256_w2_combine_csr: Option<MetalPipeline>,
    pub moe_absvq4096_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_absvq4096_w2_combine: Option<MetalPipeline>,
    pub moe_absvq4096_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_absvq4096_w2_combine_csr: Option<MetalPipeline>,
    pub moe_absvq8d256_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_absvq8d256_w2_combine: Option<MetalPipeline>,
    pub moe_absvq8d256_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_absvq8d256_w2_combine_csr: Option<MetalPipeline>,
    pub moe_absvq8d16_gate_up_swiglu: Option<MetalPipeline>,
    pub moe_absvq8d16_w2_combine: Option<MetalPipeline>,
    pub moe_absvq8d16_gate_up_swiglu_csr: Option<MetalPipeline>,
    pub moe_absvq8d16_w2_combine_csr: Option<MetalPipeline>,
    pub moe_qtip_v2_gate_up_csr: [Option<MetalPipeline>; 5], // K=3..=7
    pub moe_qtip_v2_w2_csr: [Option<MetalPipeline>; 5],      // K=3..=7
    pub moe_t16_gate_up_csr: [Option<MetalPipeline>; 7],     // K=2..=8
    pub moe_t16_w2_csr: [Option<MetalPipeline>; 7],          // K=2..=8
    pub t16_luts: [MetalBuffer; 7],                          // K=2..=8 (S=10 Bates-2)
    pub t16_luts_gauss_s10: [MetalBuffer; 7],                // K=2..=8 (S=10 Gaussian)
    pub t16_luts_gauss_s12: [MetalBuffer; 7],                // K=2..=8 (S=12 Gaussian T12P)
    pub(super) glue: Dsv41MetalGlueKernels,
    pub(super) fused: Dsv41MetalFusedOps,
    pub(super) fast: Dsv41MetalFastOps,
    pub(super) fp8_fast: Dsv41MetalFp8Fast,
    pub(super) nvfp4_fast: Dsv41MetalNvfp4Fast,
    pub(super) macro_fused: Dsv41MetalMacroFused,
    pub(super) t16_prefill: Dsv41MetalT16Prefill,
    pub(super) t16_verify: Dsv41MetalT16Verify,
}

impl Dsv41MetalKernels {
    pub(super) fn t16_lut_for(&self, k_bits: u32, group_shift: u32) -> &MetalBuffer {
        let idx = (k_bits.saturating_sub(2) as usize).min(6);
        if (group_shift & T16_GAUSS_S12_FLAG) != 0 {
            &self.t16_luts_gauss_s12[idx]
        } else if (group_shift & T16_GAUSS_S10_FLAG) != 0 {
            &self.t16_luts_gauss_s10[idx]
        } else {
            &self.t16_luts[idx]
        }
    }

    /// Emits canonical MSL from `laminar-core` for `bundle_spec`, compiles all required pipelines,
    /// compiles the minimal glue library, and precomputes `T16` LUT buffers (`K=2..=8`).
    #[expect(
        clippy::too_many_lines,
        reason = "binds all canonical DeepSeek-V4.1 Metal pipelines and precomputes T16 K=2..=8 LUTs"
    )]
    pub fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical DeepSeek-V4.1 Metal shaders from laminar-core")?;
        let lib = dev
            .compile_source(&src)
            .context("compiling canonical DeepSeek-V4.1 Metal library")?;
        let is_metal4 = lib.is_metal4();
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let req = |name: &str| -> Result<MetalPipeline> {
            dev.create_pipeline(&lib, name)
                .with_context(|| format!("creating canonical Metal pipeline `{name}`"))
        };
        let opt = |name: &str| -> Result<Option<MetalPipeline>> {
            if selected.contains(name) {
                Ok(Some(req(name)?))
            } else {
                Ok(None)
            }
        };

        let opt_opts = |name: &str, max_tg: u32, imm_mask: u32| -> Result<Option<MetalPipeline>> {
            if selected.contains(name) {
                Ok(Some(
                    dev.create_pipeline_with_opts(&lib, name, true, max_tg, imm_mask, &[])
                        .with_context(|| format!("creating canonical Metal pipeline `{name}`"))?,
                ))
            } else {
                Ok(None)
            }
        };

        let moe_qtip_v2_gate_up_csr = [
            opt("laminar_moe_qtip_v2_k3_gate_up_swiglu_csr")?,
            opt("laminar_moe_qtip_v2_k4_gate_up_swiglu_csr")?,
            opt("laminar_moe_qtip_v2_k5_gate_up_swiglu_csr")?,
            opt("laminar_moe_qtip_v2_k6_gate_up_swiglu_csr")?,
            opt("laminar_moe_qtip_v2_k7_gate_up_swiglu_csr")?,
        ];
        let moe_qtip_v2_w2_csr = [
            opt("laminar_moe_qtip_v2_k3_w2_combine_csr")?,
            opt("laminar_moe_qtip_v2_k4_w2_combine_csr")?,
            opt("laminar_moe_qtip_v2_k5_w2_combine_csr")?,
            opt("laminar_moe_qtip_v2_k6_w2_combine_csr")?,
            opt("laminar_moe_qtip_v2_k7_w2_combine_csr")?,
        ];
        // T16 CSR Gate+Up: bufs 0..=9 + 11 immutable (buf 10 expert_hidden mutable), 128 threads.
        let t16_gu_imm: u32 = 0x0BFF;
        // T16 CSR W2 Combine: bufs 0..=8 + 10 immutable (buf 9 out mutable), 128 threads.
        let t16_w2_imm: u32 = 0x05FF;
        let moe_t16_gate_up_csr = [
            opt_opts("laminar_moe_t16_k2_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k3_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k4_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k5_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k6_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k7_gate_up_swiglu_csr", 128, t16_gu_imm)?,
            opt_opts("laminar_moe_t16_k8_gate_up_swiglu_csr", 128, t16_gu_imm)?,
        ];
        let moe_t16_w2_csr = [
            opt_opts("laminar_moe_t16_k2_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k3_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k4_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k5_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k6_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k7_w2_combine_csr", 128, t16_w2_imm)?,
            opt_opts("laminar_moe_t16_k8_w2_combine_csr", 128, t16_w2_imm)?,
        ];
        let t16_luts = [
            build_t16_metal_lut(dev, 2)?,
            build_t16_metal_lut(dev, 3)?,
            build_t16_metal_lut(dev, 4)?,
            build_t16_metal_lut(dev, 5)?,
            build_t16_metal_lut(dev, 6)?,
            build_t16_metal_lut(dev, 7)?,
            build_t16_metal_lut(dev, 8)?,
        ];
        let t16_luts_gauss_s10 = [
            build_t16_metal_lut_gauss_s10(dev, 2)?,
            build_t16_metal_lut_gauss_s10(dev, 3)?,
            build_t16_metal_lut_gauss_s10(dev, 4)?,
            build_t16_metal_lut_gauss_s10(dev, 5)?,
            build_t16_metal_lut_gauss_s10(dev, 6)?,
            build_t16_metal_lut_gauss_s10(dev, 7)?,
            build_t16_metal_lut_gauss_s10(dev, 8)?,
        ];
        let t16_luts_gauss_s12 = [
            build_t16_metal_lut_gauss_s12(dev, 2)?,
            build_t16_metal_lut_gauss_s12(dev, 3)?,
            build_t16_metal_lut_gauss_s12(dev, 4)?,
            build_t16_metal_lut_gauss_s12(dev, 5)?,
            build_t16_metal_lut_gauss_s12(dev, 6)?,
            build_t16_metal_lut_gauss_s12(dev, 7)?,
            build_t16_metal_lut_gauss_s12(dev, 8)?,
        ];
        let glue = Dsv41MetalGlueKernels::compile(dev)?;
        let fused = Dsv41MetalFusedOps::compile(dev)?;
        let fast = Dsv41MetalFastOps::compile(dev, &lib)?;
        let fp8_fast = Dsv41MetalFp8Fast::from_library(dev, &lib)?;
        let nvfp4_fast = Dsv41MetalNvfp4Fast::from_library(dev, &lib)?;
        let macro_fused = Dsv41MetalMacroFused::from_library(dev, &lib)?;
        let t16_prefill = Dsv41MetalT16Prefill::from_library(dev, &lib)?;
        let t16_verify = Dsv41MetalT16Verify::from_library(dev, &lib)?;

        let kernels = Self {
            is_metal4,
            rmsnorm_bf16: req("laminar_rmsnorm_bf16")?,
            gemm_bf16: req("laminar_gemm_bf16")?,
            gemm_bf16_small_n: req("laminar_gemm_bf16_small_n")?,
            gemm_fp8_b32_ue8m0_bf16: req("laminar_gemm_fp8_b32_ue8m0_bf16")?,
            gemv_nvfp4_bf16: opt("laminar_gemv_nvfp4_bf16")?,
            gemm_nvfp4_bf16: opt("laminar_gemm_nvfp4_bf16")?,
            gemm_nvfp4_prefill_bf16: opt("laminar_gemm_nvfp4_prefill_bf16")?,
            gemv_int8_rowwise_f32: req("laminar_gemv_int8_rowwise_f32")?,
            add_inplace_bf16: req("laminar_add_inplace_bf16")?,
            swiglu_bf16: req("laminar_swiglu_bf16")?,
            clipped_swiglu_bf16: req("laminar_clipped_swiglu_bf16")?,
            argmax_f32: req("laminar_argmax_f32")?,
            topk_f32_i32: req("laminar_topk_f32_i32")?,
            quant_pack_nvfp4_b16_bf16: req("laminar_quant_pack_nvfp4_b16_bf16")?,
            mhc_sinkhorn_f32: req("laminar_mhc_sinkhorn_f32")?,
            mhc_pre_bf16: req("laminar_mhc_pre_bf16")?,
            mhc_pre_rmsnorm_bf16: opt("laminar_mhc_pre_rmsnorm_bf16")?,
            mhc_post_bf16: req("laminar_mhc_post_bf16")?,
            gated_stream_inject_bf16: req("laminar_gated_stream_inject_bf16")?,
            rope_interleaved_partial_bf16: req("laminar_rope_interleaved_partial_bf16")?,
            sparse_kv_attn_sink_bf16: req("laminar_sparse_kv_attn_sink_bf16")?,
            sparse_kv_attn_sink_nvfp4: req("laminar_sparse_kv_attn_sink_nvfp4")?,
            indexer_score_bf16: req("laminar_indexer_score_bf16")?,
            moe_router_group_topk: req("laminar_moe_router_group_topk")?,
            moe_csr_group_u32: opt("laminar_moe_csr_group_u32")?,
            fwht256_bf16: opt("laminar_fwht256_bf16")?,
            moe_bf16_gate_up_swiglu: opt("laminar_moe_bf16_gate_up_swiglu")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            moe_nvfp4_pe_gate_up_swiglu: opt("laminar_moe_nvfp4_pe_gate_up_swiglu")?,
            moe_nvfp4_pe_w2_combine: opt("laminar_moe_nvfp4_pe_w2_combine")?,
            moe_nvfp4_pe_gate_up_swiglu_csr: opt("laminar_moe_nvfp4_pe_gate_up_swiglu_csr")?,
            moe_nvfp4_pe_w2_combine_csr: opt("laminar_moe_nvfp4_pe_w2_combine_csr")?,
            moe_mxfp4_gate_up_swiglu: opt("laminar_moe_mxfp4_gate_up_swiglu")?,
            moe_mxfp4_w2_combine: opt("laminar_moe_mxfp4_w2_combine")?,
            moe_mxfp4_gate_up_swiglu_csr: opt("laminar_moe_mxfp4_gate_up_swiglu_csr")?,
            moe_mxfp4_w2_combine_csr: opt("laminar_moe_mxfp4_w2_combine_csr")?,
            moe_absvq4d256_gate_up_swiglu: opt("laminar_moe_absvq4d256_gate_up_swiglu")?,
            moe_absvq4d256_w2_combine: opt("laminar_moe_absvq4d256_w2_combine")?,
            moe_absvq4d256_gate_up_swiglu_csr: opt("laminar_moe_absvq4d256_gate_up_swiglu_csr")?,
            moe_absvq4d256_w2_combine_csr: opt("laminar_moe_absvq4d256_w2_combine_csr")?,
            moe_absvq4096_gate_up_swiglu: opt("laminar_moe_absvq4096_gate_up_swiglu")?,
            moe_absvq4096_w2_combine: opt("laminar_moe_absvq4096_w2_combine")?,
            moe_absvq4096_gate_up_swiglu_csr: opt("laminar_moe_absvq4096_gate_up_swiglu_csr")?,
            moe_absvq4096_w2_combine_csr: opt("laminar_moe_absvq4096_w2_combine_csr")?,
            moe_absvq8d256_gate_up_swiglu: opt("laminar_moe_absvq8d256_gate_up_swiglu")?,
            moe_absvq8d256_w2_combine: opt("laminar_moe_absvq8d256_w2_combine")?,
            moe_absvq8d256_gate_up_swiglu_csr: opt("laminar_moe_absvq8d256_gate_up_swiglu_csr")?,
            moe_absvq8d256_w2_combine_csr: opt("laminar_moe_absvq8d256_w2_combine_csr")?,
            moe_absvq8d16_gate_up_swiglu: opt("laminar_moe_absvq8d16_gate_up_swiglu")?,
            moe_absvq8d16_w2_combine: opt("laminar_moe_absvq8d16_w2_combine")?,
            moe_absvq8d16_gate_up_swiglu_csr: opt("laminar_moe_absvq8d16_gate_up_swiglu_csr")?,
            moe_absvq8d16_w2_combine_csr: opt("laminar_moe_absvq8d16_w2_combine_csr")?,
            moe_qtip_v2_gate_up_csr,
            moe_qtip_v2_w2_csr,
            moe_t16_gate_up_csr,
            moe_t16_w2_csr,
            t16_luts,
            t16_luts_gauss_s10,
            t16_luts_gauss_s12,
            glue,
            fused,
            fast,
            fp8_fast,
            nvfp4_fast,
            macro_fused,
            t16_prefill,
            t16_verify,
            _lib: {
                lib.flush_archive();
                lib
            },
        };
        Ok(kernels)
    }

    // -----------------------------------------------------------------------
    // Canonical Kernel Dispatchers
    // -----------------------------------------------------------------------

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_rmsnorm(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        eps: f32,
        dim: usize,
        rows: usize,
    ) {
        if rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.rmsnorm_bf16,
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[x, w, y],
            Some(&RmsNormParams {
                eps,
                dim: dim as u32,
                rows: rows as u32,
                plus_one: 0,
            }),
        );
    }

    #[expect(
        clippy::many_single_char_names,
        clippy::too_many_lines,
        reason = "standard GEMM (w, x, y, m, n, k) dispatch across BF16, FP8-B32, and NVFP4"
    )]
    pub(super) fn dispatch_linear(
        &self,
        cmd: &mut MetalCmdEncoder,
        w: &MetalLinearWeight,
        x: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match w {
            MetalLinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => {
                let n = *out_dim;
                let k = *in_dim;
                if m > 1 && m <= 16 && n <= 2048 && k >= 1024 {
                    cmd.dispatch(
                        &self.gemm_bf16_small_n,
                        ((n as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                        (256, 1, 1),
                        &[x, data.as_binding(), y],
                        Some(&GemmBf16Params {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                        }),
                    );
                } else {
                    let (gx, gy) = if m == 1 {
                        ((n as u32).div_ceil(4), 1)
                    } else if m <= 16 && n <= 512 && k >= 1024 {
                        (n as u32, m as u32)
                    } else {
                        ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
                    };
                    cmd.dispatch(
                        &self.gemm_bf16,
                        (gx, gy, 1),
                        (128, 1, 1),
                        &[x, data.as_binding(), y],
                        Some(&GemmBf16Params {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                        }),
                    );
                }
            }
            MetalLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride,
            } => {
                // Use specialized 2-row-per-SG LUT FP8 GEMM (`N_TOK in 1..=8`, zero K-split
                // imbalance, zero barriers) for all `K % 128 == 0` matrices with `out_dim >= 512`
                // (`wq_a`, `wkv`, `wq_b`, `wo_b`, `compressor.wkv`, `indexer.wq_b`, `main_proj`).
                if in_dim.is_multiple_of(128) && *out_dim >= 512 {
                    self.fp8_fast.gemm_2r_bf16(
                        cmd,
                        x,
                        weight.as_binding(),
                        scale.as_binding(),
                        y,
                        m,
                        *out_dim,
                        *in_dim,
                        *s_stride,
                        false,
                    );
                } else {
                    cmd.dispatch(
                        &self.gemm_fp8_b32_ue8m0_bf16,
                        ((*out_dim as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
                        (128, 1, 1),
                        &[x, weight.as_binding(), scale.as_binding(), y],
                        Some(&GemmFp8B32Params {
                            m: m as u32,
                            n: *out_dim as u32,
                            k: *in_dim as u32,
                            s_stride: *s_stride as u32,
                        }),
                    );
                }
            }
            MetalLinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim,
            } => {
                if in_dim.is_multiple_of(256) || (m >= 24 && in_dim.is_multiple_of(64)) {
                    self.nvfp4_fast.gemm_4r_bf16(
                        cmd,
                        x,
                        weight.as_binding(),
                        scale.as_binding(),
                        y,
                        m,
                        *out_dim,
                        *in_dim,
                        *gs2,
                        false,
                    );
                } else if m == 1 {
                    let pso = self
                        .gemv_nvfp4_bf16
                        .as_ref()
                        .context("missing laminar_gemv_nvfp4_bf16")?;
                    cmd.dispatch(
                        pso,
                        ((*out_dim as u32).div_ceil(8), 1, 1),
                        (128, 1, 1),
                        &[x, weight.as_binding(), scale.as_binding(), y],
                        Some(&GemvNvfp4Params {
                            gs2: *gs2,
                            n: *out_dim as u32,
                            k: *in_dim as u32,
                        }),
                    );
                } else if self.is_metal4
                    && m >= 64
                    && let Some(pso) = self.gemm_nvfp4_prefill_bf16.as_ref()
                {
                    cmd.dispatch(
                        pso,
                        ((*out_dim as u32).div_ceil(64), (m as u32).div_ceil(128), 1),
                        (128, 1, 1),
                        &[x, weight.as_binding(), scale.as_binding(), y],
                        Some(&GemmNvfp4Params {
                            gs2: *gs2,
                            m: m as u32,
                            n: *out_dim as u32,
                            k: *in_dim as u32,
                        }),
                    );
                } else {
                    let pso = self
                        .gemm_nvfp4_bf16
                        .as_ref()
                        .context("missing laminar_gemm_nvfp4_bf16")?;
                    let tg_x = if self.is_metal4 { 256 } else { 64 };
                    cmd.dispatch(
                        pso,
                        ((*out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                        (tg_x, 1, 1),
                        &[x, weight.as_binding(), scale.as_binding(), y],
                        Some(&GemmNvfp4Params {
                            gs2: *gs2,
                            m: m as u32,
                            n: *out_dim as u32,
                            k: *in_dim as u32,
                        }),
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_gemv_int8_rowwise_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w_q: (&MetalBuffer, u64),
        w_scale: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m == 0 {
            return;
        }
        if k.is_multiple_of(128) {
            self.fp8_fast
                .gemv_int8_rowwise_t8_f32(cmd, x, w_q, w_scale, y_f32, m, n, k);
            return;
        }
        cmd.dispatch(
            &self.gemv_int8_rowwise_f32,
            ((n as u32).div_ceil(4), (m as u32).div_ceil(4), 1),
            (128, 1, 1),
            &[x, w_q, w_scale, y_f32],
            Some(&GemvInt8RowwiseParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                out_mul: 1.0,
                softcap: 0.0,
            }),
        );
    }

    pub(super) fn dispatch_head_to_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        head: &MetalHeadWeight,
        x: (&MetalBuffer, u64),
        scratch_bf16: (&MetalBuffer, u64),
        logits_f32: (&MetalBuffer, u64),
        m: usize,
    ) -> Result<()> {
        match head {
            MetalHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => {
                self.dispatch_gemv_int8_rowwise_f32(
                    cmd,
                    x,
                    weight.as_binding(),
                    scale.as_binding(),
                    logits_f32,
                    m,
                    *out_dim,
                    *in_dim,
                );
                Ok(())
            }
            MetalHeadWeight::Linear(lin) => {
                if let MetalLinearWeight::Nvfp4 {
                    weight,
                    scale,
                    gs2,
                    out_dim,
                    in_dim,
                } = lin
                    && (in_dim.is_multiple_of(256) || (m >= 24 && in_dim.is_multiple_of(64)))
                {
                    self.nvfp4_fast.gemm_4r_f32(
                        cmd,
                        x,
                        weight.as_binding(),
                        scale.as_binding(),
                        logits_f32,
                        m,
                        *out_dim,
                        *in_dim,
                        *gs2,
                    );
                    return Ok(());
                }
                self.dispatch_linear(cmd, lin, x, scratch_bf16, m)?;
                cmd.memory_barrier();
                self.glue
                    .bf16_to_f32_scale(cmd, scratch_bf16, logits_f32, m * lin.out_dim(), 1.0);
                Ok(())
            }
        }
    }

    pub(super) fn dispatch_add_inplace(
        &self,
        cmd: &mut MetalCmdEncoder,
        a: (&MetalBuffer, u64),
        b: (&MetalBuffer, u64),
        n_elems: usize,
    ) {
        if n_elems == 0 {
            return;
        }
        cmd.dispatch(
            &self.add_inplace_bf16,
            ((n_elems as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[a, b],
            Some(&ElemParams {
                n_elems: n_elems as u32,
            }),
        );
    }

    pub(super) fn dispatch_clipped_swiglu(
        &self,
        cmd: &mut MetalCmdEncoder,
        gate: (&MetalBuffer, u64),
        up: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_elems: usize,
        limit: f32,
    ) {
        if n_elems == 0 {
            return;
        }
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        cmd.dispatch(
            &self.clipped_swiglu_bf16,
            ((n_elems as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[gate, up, out],
            Some(&ClippedSwiGluParams {
                n_elems: n_elems as u32,
                alpha: 1.0,
                limit: eff_limit,
                up_offset: 0.0,
            }),
        );
    }

    pub(super) fn dispatch_argmax_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        logits_f32: (&MetalBuffer, u64),
        out_ids: (&MetalBuffer, u64),
        rows: usize,
        vocab: usize,
    ) {
        if rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.argmax_f32,
            (rows as u32, 1, 1),
            (256, 1, 1),
            &[logits_f32, out_ids],
            Some(&ArgmaxParams {
                rows: rows as u32,
                vocab: vocab as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_topk_f32_i32(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        topk_out: (&MetalBuffer, u64),
        n_rows: usize,
        len: usize,
        score_stride: usize,
        top_k: usize,
        index_offset: i32,
    ) {
        if n_rows == 0 || top_k == 0 {
            return;
        }
        if top_k <= 512 {
            self.fast.topk_f32_i32_fast(
                cmd,
                scores,
                topk_out,
                n_rows,
                len,
                score_stride,
                top_k,
                index_offset,
            );
            return;
        }
        cmd.dispatch(
            &self.topk_f32_i32,
            (n_rows as u32, 1, 1),
            (256, 1, 1),
            &[scores, topk_out],
            Some(&TopkF32I32Params {
                n_rows: n_rows as u32,
                len: len as u32,
                score_stride: score_stride as u32,
                top_k: top_k as u32,
                index_offset,
            }),
        );
    }

    pub(super) fn dispatch_quant_pack_nvfp4_b16_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src_bf16: (&MetalBuffer, u64),
        dst_nibbles: (&MetalBuffer, u64),
        dst_scales: (&MetalBuffer, u64),
        n_rows: usize,
        dim: usize,
    ) {
        if n_rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.quant_pack_nvfp4_b16_bf16,
            (n_rows as u32, 1, 1),
            (64, 1, 1),
            &[src_bf16, dst_nibbles, dst_scales],
            Some(&QuantPackNvfp4Params {
                n_rows: n_rows as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_mhc_sinkhorn(
        &self,
        cmd: &mut MetalCmdEncoder,
        mixes_f32: (&MetalBuffer, u64),
        scale_f32: (&MetalBuffer, u64),
        base_f32: (&MetalBuffer, u64),
        pre_f32: (&MetalBuffer, u64),
        post_f32: (&MetalBuffer, u64),
        comb_f32: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) {
        cmd.dispatch(
            &self.mhc_sinkhorn_f32,
            (n_tokens as u32, 1, 1),
            (64, 1, 1),
            &[mixes_f32, scale_f32, base_f32, pre_f32, post_f32, comb_f32],
            Some(&MhcSinkhornParams {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                sinkhorn_iters: sinkhorn_iters as u32,
                eps,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_mhc_pre(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        pre: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) {
        cmd.dispatch(
            &self.mhc_pre_bf16,
            ((dim as u32).div_ceil(256), n_tokens as u32, 1),
            (256, 1, 1),
            &[x, pre, y],
            Some(&MhcPreParams {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_mhc_pre_rmsnorm(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        pre: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        scratch_collapsed: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
    ) {
        if num_streams == 4 && dim.is_multiple_of(4) && dim <= 8192 {
            self.fast
                .mhc_pre_rmsnorm_bf16(cmd, x, pre, norm_w, y, n_tokens, num_streams, dim, eps);
            return;
        }
        if let Some(pso) = self.mhc_pre_rmsnorm_bf16.as_ref() {
            cmd.dispatch(
                pso,
                (n_tokens as u32, 1, 1),
                (256, 1, 1),
                &[x, pre, norm_w, y],
                Some(&MhcPreRmsnormParams {
                    rows: n_tokens as u32,
                    hc: num_streams as u32,
                    dim: dim as u32,
                    eps,
                }),
            );
        } else {
            self.dispatch_mhc_pre(cmd, x, pre, scratch_collapsed, n_tokens, num_streams, dim);
            cmd.memory_barrier();
            self.dispatch_rmsnorm(cmd, scratch_collapsed, norm_w, y, eps, dim, n_tokens);
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_mhc_post(
        &self,
        cmd: &mut MetalCmdEncoder,
        residual: (&MetalBuffer, u64),
        branch: (&MetalBuffer, u64),
        post: (&MetalBuffer, u64),
        comb: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) {
        cmd.dispatch(
            &self.mhc_post_bf16,
            (
                (dim as u32).div_ceil(256),
                num_streams as u32,
                n_tokens as u32,
            ),
            (256, 1, 1),
            &[residual, branch, post, comb, out],
            Some(&MhcPostParams {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_gated_stream_inject(
        &self,
        cmd: &mut MetalCmdEncoder,
        h: (&MetalBuffer, u64),
        key: (&MetalBuffer, u64),
        value: (&MetalBuffer, u64),
        qk_weight: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
        clamp_min: f32,
    ) {
        cmd.dispatch(
            &self.gated_stream_inject_bf16,
            (n_tokens as u32, num_streams as u32, 1),
            (256, 1, 1),
            &[h, key, value, qk_weight, out],
            Some(&GatedStreamInjectParams {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                dim: dim as u32,
                eps,
                clamp_min,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_rope_partial(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        cos: (&MetalBuffer, u64),
        sin: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        inverse: bool,
    ) {
        if n_tokens == 0 {
            return;
        }
        let rope_offset = head_dim - rope_dim;
        cmd.dispatch(
            &self.rope_interleaved_partial_bf16,
            (n_heads as u32, n_tokens as u32, 1),
            (64, 1, 1),
            &[x, cos, sin, pos_ids],
            Some(&RopePartialParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_offset: rope_offset as u32,
                rope_dim: rope_dim as u32,
                inverse: u32::from(inverse),
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_indexer_score(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        k: (&MetalBuffer, u64),
        weights: (&MetalBuffer, u64),
        scores_out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
    ) {
        if n_tokens == 0 || kv_len == 0 {
            return;
        }
        if head_dim == 128 {
            self.fast.indexer_score_hd128_bf16(
                cmd, q, k, weights, scores_out, n_tokens, n_heads, kv_len,
            );
            return;
        }
        cmd.dispatch(
            &self.indexer_score_bf16,
            (kv_len as u32, n_tokens as u32, 1),
            (128, 1, 1),
            &[q, k, weights, scores_out],
            Some(&IndexerScoreParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                kv_len: kv_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_sparse_kv_attn_sink(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        kv: (&MetalBuffer, u64),
        topk_idxs: (&MetalBuffer, u64),
        attn_sink: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) {
        cmd.dispatch(
            &self.sparse_kv_attn_sink_bf16,
            (n_heads as u32, n_tokens as u32, 1),
            (128, 1, 1),
            &[q, kv, topk_idxs, attn_sink, out],
            Some(&SparseKvAttnSinkParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                kv_len: kv_len as u32,
                max_k: max_k as u32,
                softmax_scale,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_sparse_kv_attn_sink_nvfp4(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        kv_nibbles: (&MetalBuffer, u64),
        kv_scales: (&MetalBuffer, u64),
        topk_idxs: (&MetalBuffer, u64),
        attn_sink: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) {
        cmd.dispatch(
            &self.sparse_kv_attn_sink_nvfp4,
            (n_heads as u32, n_tokens as u32, 1),
            (128, 1, 1),
            &[q, kv_nibbles, kv_scales, topk_idxs, attn_sink, out],
            Some(&SparseKvAttnSinkParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                kv_len: kv_len as u32,
                max_k: max_k as u32,
                softmax_scale,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn dispatch_moe_router_group_topk(
        &self,
        cmd: &mut MetalCmdEncoder,
        logits: (&MetalBuffer, u64),
        bias: (&MetalBuffer, u64),
        topk_ids: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        n_tokens: usize,
        num_experts: usize,
        top_k: usize,
        scoring: Dsv41ScoringFunc,
        renorm: bool,
        routed_scaling_factor: f32,
    ) {
        let scoring_mode: u32 = match scoring {
            Dsv41ScoringFunc::Softmax => 0,
            Dsv41ScoringFunc::Sigmoid => 1,
            Dsv41ScoringFunc::SqrtSoftplus => 2,
        };
        cmd.dispatch(
            &self.moe_router_group_topk,
            (n_tokens as u32, 1, 1),
            (256, 1, 1),
            &[logits, bias, topk_ids, topk_weights],
            Some(&MoeRouterGroupTopkParams {
                n_tokens: n_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                n_group: 1,
                topk_group: 1,
                scoring_mode,
                has_bias: 1,
                renorm: u32::from(renorm),
                routed_scaling_factor,
            }),
        );
    }

    pub(super) fn dispatch_moe_csr_group_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_ids: (&MetalBuffer, u64),
        csr: &MetalMoeCsrScratch,
        total_slots: usize,
        num_experts: usize,
    ) -> Result<()> {
        let pso = self
            .moe_csr_group_u32
            .as_ref()
            .context("missing laminar_moe_csr_group_u32")?;
        cmd.dispatch(
            pso,
            (1, 1, 1),
            (256, 1, 1),
            &[
                topk_ids,
                (&csr.unique_expert_ids, 0),
                (&csr.csr_offsets, 0),
                (&csr.sorted_tok_slot, 0),
                (&csr.num_unique_out, 0),
            ],
            Some(&MoeCsrGroupParams {
                total_slots: total_slots as u32,
                num_experts: num_experts as u32,
            }),
        );
        Ok(())
    }

    pub(super) fn dispatch_fwht256_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let pso = self
            .fwht256_bf16
            .as_ref()
            .context("missing laminar_fwht256_bf16")?;
        cmd.dispatch(
            pso,
            ((k / 256) as u32, rows as u32, 1),
            (32, 1, 1),
            &[src, dst],
            Some(&Fwht256Params {
                rows: rows as u32,
                k: k as u32,
            }),
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Shared Composite Sub-Blocks (mHC, Grouped Wo, MoE)
    // -----------------------------------------------------------------------

    #[expect(
        clippy::too_many_arguments,
        reason = "mHC pre-sinkhorn projection stage"
    )]
    pub(super) fn encode_hc_proj(
        &self,
        cmd: &mut MetalCmdEncoder,
        ones_hc_dim: &MetalBuffer,
        h: &MetalBuffer,
        hc_w: &MetalHcWeights,
        h_normed: &MetalBuffer,
        mixes_bf16: &MetalBuffer,
        mixes_f32: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        rms_norm_eps: f32,
    ) -> Result<()> {
        let hc_dim = hc * d;
        let mix_hc = (2 + hc) * hc;
        if let MetalLinearWeight::Bf16 { data, .. } = &hc_w.fn_w_bf16 {
            let k_split = if hc_dim >= 4096 { 4 } else { 1 };
            if seq_len >= 64
                && hc_dim.is_multiple_of(64 * k_split)
                && self.fp8_fast.has_mhc_proj_m4()
            {
                self.fp8_fast.mhc_proj_rms_m4_bf16(
                    cmd,
                    (h, 0),
                    data.as_binding(),
                    (mixes_f32, 0),
                    seq_len,
                    mix_hc,
                    hc_dim,
                );
            } else {
                self.fused.mhc_proj_rms_bf16(
                    cmd,
                    (h, 0),
                    data.as_binding(),
                    (mixes_f32, 0),
                    seq_len,
                    mix_hc,
                    hc_dim,
                    rms_norm_eps,
                );
            }
            return Ok(());
        }
        self.dispatch_rmsnorm(
            cmd,
            (h, 0),
            (ones_hc_dim, 0),
            (h_normed, 0),
            rms_norm_eps,
            hc_dim,
            seq_len,
        );
        cmd.memory_barrier();
        self.dispatch_linear(
            cmd,
            &hc_w.fn_w_bf16,
            (h_normed, 0),
            (mixes_bf16, 0),
            seq_len,
        )?;
        cmd.memory_barrier();
        self.glue
            .bf16_to_f32_scale(cmd, (mixes_bf16, 0), (mixes_f32, 0), seq_len * mix_hc, 1.0);
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "mHC sinkhorn stage")]
    pub(super) fn encode_hc_sinkhorn(
        &self,
        cmd: &mut MetalCmdEncoder,
        hc_w: &MetalHcWeights,
        mixes_f32: &MetalBuffer,
        pre_out: &MetalBuffer,
        post_out: &MetalBuffer,
        comb_out: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        sinkhorn_iters: usize,
        hc_eps: f32,
        rms_norm_eps: f32,
    ) {
        if matches!(hc_w.fn_w_bf16, MetalLinearWeight::Bf16 { .. }) {
            self.fused.mhc_sinkhorn_scaled_f32(
                cmd,
                (mixes_f32, 0),
                hc_w.scale.as_binding(),
                hc_w.base.as_binding(),
                (pre_out, 0),
                (post_out, 0),
                (comb_out, 0),
                seq_len,
                hc,
                hc * d,
                sinkhorn_iters,
                hc_eps,
                rms_norm_eps,
            );
        } else {
            self.dispatch_mhc_sinkhorn(
                cmd,
                (mixes_f32, 0),
                hc_w.scale.as_binding(),
                hc_w.base.as_binding(),
                (pre_out, 0),
                (post_out, 0),
                (comb_out, 0),
                seq_len,
                hc,
                sinkhorn_iters,
                hc_eps,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared grouped Wo sub-block across FP8, NVFP4, and fallback paths"
    )]
    pub(super) fn run_grouped_wo(
        &self,
        cmd: &mut MetalCmdEncoder,
        wo_a: &MetalWoAWeight,
        wo_b: &MetalLinearWeight,
        attn_o: &MetalBuffer,
        wo_proj: &MetalBuffer,
        wo_g_in: &MetalBuffer,
        wo_g_out: &MetalBuffer,
        sub_out: &MetalBuffer,
        seq_len: usize,
        nh: usize,
        hd: usize,
        o_groups: usize,
        o_rank: usize,
        mut prof: Option<(
            &crate::metal::device::MetalDevice,
            &mut super::profile::MetalPhaseProfiler,
        )>,
    ) -> Result<()> {
        let group_in = (nh / o_groups) * hd;
        match &wo_a.full {
            MetalLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                s_stride,
                ..
            } => {
                if group_in.is_multiple_of(128) && o_rank.is_multiple_of(2) {
                    self.fp8_fast.grouped_2r_bf16(
                        cmd,
                        (attn_o, 0),
                        weight.as_binding(),
                        scale.as_binding(),
                        (wo_proj, 0),
                        seq_len,
                        o_groups,
                        o_rank,
                        group_in,
                        *s_stride,
                    );
                } else {
                    self.fused.grouped_fp8_b32_ue8m0_bf16(
                        cmd,
                        (attn_o, 0),
                        weight.as_binding(),
                        scale.as_binding(),
                        (wo_proj, 0),
                        seq_len,
                        o_groups,
                        o_rank,
                        group_in,
                        *s_stride,
                    );
                }
            }
            MetalLinearWeight::Bf16 { data, .. } => {
                self.fused.grouped_bf16(
                    cmd,
                    (attn_o, 0),
                    data.as_binding(),
                    (wo_proj, 0),
                    seq_len,
                    o_groups,
                    o_rank,
                    group_in,
                );
            }
            MetalLinearWeight::Nvfp4 {
                weight, scale, gs2, ..
            } => {
                if group_in.is_multiple_of(256) || (seq_len >= 24 && group_in.is_multiple_of(64)) {
                    self.nvfp4_fast.grouped_4r_bf16(
                        cmd,
                        (attn_o, 0),
                        weight.as_binding(),
                        scale.as_binding(),
                        (wo_proj, 0),
                        seq_len,
                        o_groups,
                        o_rank,
                        group_in,
                        *gs2,
                    );
                } else if seq_len == 1 {
                    for (g, wg) in wo_a.nvfp4_groups.iter().enumerate() {
                        self.dispatch_linear(
                            cmd,
                            wg,
                            (attn_o, (g * group_in * size_of::<u16>()) as u64),
                            (wo_proj, (g * o_rank * size_of::<u16>()) as u64),
                            1,
                        )?;
                    }
                } else {
                    let total_in = nh * hd;
                    let total_proj = o_groups * o_rank;
                    for (g, wg) in wo_a.nvfp4_groups.iter().enumerate() {
                        self.glue.pack_grouped_bf16(
                            cmd,
                            (attn_o, 0),
                            (wo_g_in, 0),
                            seq_len,
                            total_in,
                            g * group_in,
                            group_in,
                        );
                        cmd.memory_barrier();
                        self.dispatch_linear(cmd, wg, (wo_g_in, 0), (wo_g_out, 0), seq_len)?;
                        cmd.memory_barrier();
                        self.glue.unpack_grouped_bf16(
                            cmd,
                            (wo_g_out, 0),
                            (wo_proj, 0),
                            seq_len,
                            total_proj,
                            g * o_rank,
                            o_rank,
                        );
                        cmd.memory_barrier();
                    }
                }
            }
        }
        if let Some((dev, p)) = prof.as_mut() {
            p.mark(dev, cmd, "4b_wo_a_grouped")?;
        }
        cmd.memory_barrier();
        self.dispatch_linear(cmd, wo_b, (wo_proj, 0), (sub_out, 0), seq_len)?;
        if let Some((dev, p)) = prof {
            p.mark(dev, cmd, "4c_wo_b")?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards to run_moe_inner without deferred hc_ffn Sinkhorn"
    )]
    pub(super) fn run_moe(
        &self,
        dev: &MetalDevice,
        cmd: &mut MetalCmdEncoder,
        moe: &MetalMoeWeights,
        next_lru: Option<&std::sync::Arc<super::expert_lru::MetalLayerExpertLru>>,
        absvq_cbs: &MetalAbsVqCodebooks,
        x_in: &MetalBuffer,
        router_logits_bf16: &MetalBuffer,
        router_logits_f32: &MetalBuffer,
        topk_ids: &mut MetalBuffer,
        topk_weights: &MetalBuffer,
        csr: &MetalMoeCsrScratch,
        expert_hidden: &MetalBuffer,
        sh_gate: &MetalBuffer,
        sh_up: &MetalBuffer,
        sh_act: &MetalBuffer,
        sh_out: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
        prof: Option<(
            &crate::metal::device::MetalDevice,
            &mut super::profile::MetalPhaseProfiler,
        )>,
    ) -> Result<bool> {
        self.run_moe_inner(
            dev,
            cmd,
            moe,
            next_lru,
            absvq_cbs,
            x_in,
            router_logits_bf16,
            router_logits_f32,
            topk_ids,
            topk_weights,
            csr,
            expert_hidden,
            sh_gate,
            sh_up,
            sh_act,
            sh_out,
            out,
            seq_len,
            d,
            inter,
            topk_exp,
            scoring_func,
            gate_temp,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
            None,
            prof,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::type_complexity,
        reason = "dispatches router + all routed MoE expert formats (BF16, NVFP4-PE, MXFP4, AbsVQ, QTIP-V2, T16 K=2..=8) + shared expert + optional deferred hc_ffn Sinkhorn"
    )]
    pub(super) fn run_moe_inner(
        &self,
        dev: &MetalDevice,
        cmd: &mut MetalCmdEncoder,
        moe: &MetalMoeWeights,
        next_lru: Option<&std::sync::Arc<super::expert_lru::MetalLayerExpertLru>>,
        absvq_cbs: &MetalAbsVqCodebooks,
        x_in: &MetalBuffer,
        router_logits_bf16: &MetalBuffer,
        router_logits_f32: &MetalBuffer,
        topk_ids: &mut MetalBuffer,
        topk_weights: &MetalBuffer,
        csr: &MetalMoeCsrScratch,
        expert_hidden: &MetalBuffer,
        sh_gate: &MetalBuffer,
        sh_up: &MetalBuffer,
        sh_act: &MetalBuffer,
        sh_out: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
        deferred_hc_sinkhorn: Option<(
            &MetalHcWeights,
            &MetalBuffer,
            &MetalBuffer,
            &MetalBuffer,
            &MetalBuffer,
            usize,
            usize,
            f32,
            f32,
        )>,
        mut prof: Option<(
            &crate::metal::device::MetalDevice,
            &mut super::profile::MetalPhaseProfiler,
        )>,
    ) -> Result<bool> {
        let n_exp = moe.gate_weight.out_dim();
        let top_n = topk_exp.min(n_exp);

        let is_trellis = |w: &MetalExpertWeight| {
            matches!(
                w,
                MetalExpertWeight::QtipV2 { .. } | MetalExpertWeight::T16 { .. }
            )
        };
        let use_csr_w13 = (seq_len > 1 || is_trellis(&moe.experts_w1))
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w1, MetalExpertWeight::Bf16 { .. });
        let use_csr_w2 = (seq_len > 1 || is_trellis(&moe.experts_w2))
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w2, MetalExpertWeight::Bf16 { .. });
        let needs_x_fwht = self.fwht256_bf16.is_some()
            && use_csr_w13
            && matches!(
                moe.experts_w1,
                MetalExpertWeight::T16 { .. }
                    | MetalExpertWeight::QtipV2 { .. }
                    | MetalExpertWeight::AbsVq { .. }
            );

        // 1. Wave 1 (parallel with caller's `hc_ffn` Sinkhorn!):
        //    Router GEMM + optional hoisted FWHT(x_in) ONLY — shared FP8 experts overlap
        //    later with L1-LSU-bound T16 routed experts (`6a` & `6c`)!
        let can_overlap_shared_fp8 = matches!(
            (&moe.shared_w1, &moe.shared_w3, &moe.shared_w2),
            (
                MetalLinearWeight::Fp8B32Ue8m0 {
                    out_dim: n1,
                    in_dim: k1,
                    s_stride: ss1,
                    ..
                },
                MetalLinearWeight::Fp8B32Ue8m0 {
                    out_dim: n3,
                    in_dim: k3,
                    s_stride: ss3,
                    ..
                },
                MetalLinearWeight::Fp8B32Ue8m0 { in_dim: k2, .. },
            ) if n1 == n3 && k1 == k3 && ss1 == ss3 && k1.is_multiple_of(128) && k2.is_multiple_of(128)
        );
        let can_overlap_shared_nvfp4 = matches!(
            (&moe.shared_w1, &moe.shared_w3, &moe.shared_w2),
            (
                MetalLinearWeight::Nvfp4 {
                    out_dim: n1,
                    in_dim: k1,
                    ..
                },
                MetalLinearWeight::Nvfp4 {
                    out_dim: n3,
                    in_dim: k3,
                    ..
                },
                MetalLinearWeight::Nvfp4 { in_dim: k2, .. },
            ) if n1 == n3 && k1 == k3 && k1.is_multiple_of(256) && k2.is_multiple_of(256)
        );
        let can_overlap_shared = can_overlap_shared_fp8 || can_overlap_shared_nvfp4;
        let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
            1.0
        } else {
            1.0 / gate_temp.max(1.0e-6)
        };
        if let MetalLinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } = &moe.gate_weight
        {
            if in_dim.is_multiple_of(128) {
                self.fp8_fast.bf16_gemm_f32_scale_fast(
                    cmd,
                    (x_in, 0),
                    data.as_binding(),
                    (router_logits_f32, 0),
                    seq_len,
                    *out_dim,
                    *in_dim,
                    inv_t,
                );
            } else {
                self.fused.bf16_gemm_f32_scale(
                    cmd,
                    (x_in, 0),
                    data.as_binding(),
                    (router_logits_f32, 0),
                    seq_len,
                    *out_dim,
                    *in_dim,
                    inv_t,
                );
            }
        } else {
            self.dispatch_linear(
                cmd,
                &moe.gate_weight,
                (x_in, 0),
                (router_logits_bf16, 0),
                seq_len,
            )?;
            cmd.memory_barrier();
            self.glue.bf16_to_f32_scale(
                cmd,
                (router_logits_bf16, 0),
                (router_logits_f32, 0),
                seq_len * n_exp,
                inv_t,
            );
        }
        if let Some((dev, p)) = prof.as_mut() {
            p.mark(dev, cmd, "5b_router_gemm_and_hc_sinkhorn")?;
        }
        let use_t16_verify_f16_x = needs_x_fwht
            && seq_len < 12
            && matches!(moe.experts_w1, MetalExpertWeight::T16 { k_bits: 2 | 3, .. })
            && d.is_multiple_of(256);
        if needs_x_fwht {
            if use_t16_verify_f16_x {
                self.t16_verify.fwht256_bf16_to_f16(
                    cmd,
                    (x_in, 0),
                    (&csr.x_rot_bf16, 0),
                    seq_len,
                    d,
                );
            } else {
                self.dispatch_fwht256_bf16(cmd, (x_in, 0), (&csr.x_rot_bf16, 0), seq_len, d)?;
            }
            if let Some((dev, p)) = prof.as_mut() {
                p.mark(dev, cmd, "5c_fwht_x")?;
            }
        }
        let shared_fp8_launched = if can_overlap_shared {
            false
        } else {
            match (&moe.shared_w1, &moe.shared_w3) {
                (
                    MetalLinearWeight::Fp8B32Ue8m0 {
                        weight: w1,
                        scale: s1,
                        out_dim: n1,
                        in_dim: k1,
                        s_stride: ss1,
                    },
                    MetalLinearWeight::Fp8B32Ue8m0 {
                        weight: w3,
                        scale: s3,
                        out_dim: n3,
                        in_dim: k3,
                        s_stride: ss3,
                    },
                ) if n1 == n3 && k1 == k3 && ss1 == ss3 => {
                    self.fused.fp8_b32_gate_up_swiglu_bf16(
                        cmd,
                        (x_in, 0),
                        w1.as_binding(),
                        s1.as_binding(),
                        w3.as_binding(),
                        s3.as_binding(),
                        (sh_act, 0),
                        seq_len,
                        *n1,
                        *k1,
                        *ss1,
                        swiglu_limit,
                    );
                    true
                }
                _ => false,
            }
        };
        if shared_fp8_launched && let Some((dev, p)) = prof.as_mut() {
            p.mark(dev, cmd, "5d_shared_w13_swiglu")?;
        }
        cmd.memory_barrier();

        if let Some((hc_w, mixes_f32, pre_out, post_out, comb_out, hc, iters, hc_eps, rms_eps)) =
            deferred_hc_sinkhorn
        {
            self.encode_hc_sinkhorn(
                cmd, hc_w, mixes_f32, pre_out, post_out, comb_out, seq_len, hc, d, iters, hc_eps,
                rms_eps,
            );
        }

        let scoring_mode: u32 = match scoring_func {
            Dsv41ScoringFunc::Softmax => 0,
            Dsv41ScoringFunc::Sigmoid => 1,
            Dsv41ScoringFunc::SqrtSoftplus => 2,
        };
        let need_csr = use_csr_w13 || use_csr_w2;
        let lru_active = moe.expert_lru.is_some();
        let fused_t1_csr = seq_len == 1 && need_csr && n_exp <= 512 && top_n <= 32 && !lru_active;
        if n_exp <= 512 && top_n <= 32 {
            self.fast.moe_router_topk_csr_f32(
                cmd,
                (router_logits_f32, 0),
                moe.gate_bias.as_binding(),
                (topk_ids, 0),
                (topk_weights, 0),
                (&csr.unique_expert_ids, 0),
                (&csr.csr_offsets, 0),
                (&csr.sorted_tok_slot, 0),
                (&csr.num_unique_out, 0),
                seq_len,
                n_exp,
                top_n,
                scoring_mode,
                norm_topk_prob && top_n > 1,
                routed_scaling_factor,
                fused_t1_csr,
            );
        } else {
            self.dispatch_moe_router_group_topk(
                cmd,
                (router_logits_f32, 0),
                moe.gate_bias.as_binding(),
                (topk_ids, 0),
                (topk_weights, 0),
                seq_len,
                n_exp,
                top_n,
                scoring_func,
                norm_topk_prob && top_n > 1,
                routed_scaling_factor,
            );
        }
        if let Some((dev, p)) = prof.as_mut() {
            p.mark(dev, cmd, "5e_router_topk")?;
        }

        let csr_n_exp = if let Some(ref lru) = moe.expert_lru {
            cmd.commit_in_place()?;
            let total_slots = seq_len * top_n;
            let raw = topk_ids.as_bytes_mut();
            ensure!(
                raw.len() >= total_slots * size_of::<u32>(),
                "topk_ids buffer too small for Metal Expert LRU remap"
            );
            // SAFETY: MetalBuffer is page-aligned (4096 B >= 4 B) and sized for >= total_slots u32s.
            #[expect(
                clippy::cast_ptr_alignment,
                reason = "MetalBuffer allocations are page-aligned (>= 4096 B)"
            )]
            let ids_slice = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u32>(), total_slots)
            };
            lru.resolve_and_remap_topk_ids(ids_slice, next_lru)?;
            cmd.reopen_concurrent(dev)?;
            lru.n_slots()
        } else {
            cmd.memory_barrier();
            n_exp
        };

        let moe_spec_cfg = crate::moe_spec::MoeSpecConfig::from_env();
        let moe_spec_applied = need_csr
            && !fused_t1_csr
            && csr_n_exp <= 512
            && seq_len * top_n <= 512
            && moe_spec_cfg.should_apply(seq_len, top_n);
        if need_csr && !fused_t1_csr {
            if moe_spec_applied {
                self.fast.moe_csr_group_budget_u32(
                    cmd,
                    (topk_ids, 0),
                    (topk_weights, 0),
                    (&csr.unique_expert_ids, 0),
                    (&csr.csr_offsets, 0),
                    (&csr.sorted_tok_slot, 0),
                    (&csr.num_unique_out, 0),
                    seq_len,
                    top_n,
                    csr_n_exp,
                    moe_spec_cfg.effective_budget(top_n),
                    moe_spec_cfg.renorm,
                );
            } else if csr_n_exp <= 512 {
                self.fast.moe_csr_group_u32(
                    cmd,
                    (topk_ids, 0),
                    (&csr.unique_expert_ids, 0),
                    (&csr.csr_offsets, 0),
                    (&csr.sorted_tok_slot, 0),
                    (&csr.num_unique_out, 0),
                    seq_len * top_n,
                    csr_n_exp,
                );
            } else {
                self.dispatch_moe_csr_group_u32(
                    cmd,
                    (topk_ids, 0),
                    csr,
                    seq_len * top_n,
                    csr_n_exp,
                )?;
            }
            if let Some((dev, p)) = prof.as_mut() {
                p.mark(dev, cmd, "5f_csr_group")?;
            }
            cmd.memory_barrier();
        }
        let max_unique = if moe_spec_applied {
            (seq_len * top_n)
                .min(csr_n_exp)
                .min(moe_spec_cfg.effective_budget(top_n)) as u32
        } else {
            (seq_len * top_n).min(csr_n_exp) as u32
        };
        let gate_up_grid = ((inter as u32).div_ceil(4), top_n as u32, seq_len as u32);
        let gate_up_csr_grid = ((inter as u32).div_ceil(4), max_unique, 1);

        // 2. Routed experts Gate + Up + Clamped SwiGLU (overlapped with shared_w13 FP8!).
        if can_overlap_shared_fp8
            && let (
                MetalLinearWeight::Fp8B32Ue8m0 {
                    weight: w1,
                    scale: s1,
                    out_dim: n1,
                    in_dim: k1,
                    s_stride: ss1,
                },
                MetalLinearWeight::Fp8B32Ue8m0 {
                    weight: w3,
                    scale: s3,
                    ..
                },
            ) = (&moe.shared_w1, &moe.shared_w3)
        {
            self.fp8_fast.gate_up_swiglu_lut_bf16(
                cmd,
                (x_in, 0),
                w1.as_binding(),
                s1.as_binding(),
                w3.as_binding(),
                s3.as_binding(),
                (sh_act, 0),
                seq_len,
                *n1,
                *k1,
                *ss1,
                swiglu_limit,
            );
            if let Some((dev, p)) = prof.as_mut() {
                p.mark(dev, cmd, "5d_shared_w13_swiglu")?;
            }
        }
        if can_overlap_shared_nvfp4
            && let (
                MetalLinearWeight::Nvfp4 {
                    weight: w1,
                    scale: s1,
                    gs2: gs1,
                    out_dim: n1,
                    in_dim: k1,
                },
                MetalLinearWeight::Nvfp4 {
                    weight: w3,
                    scale: s3,
                    gs2: gs3,
                    ..
                },
            ) = (&moe.shared_w1, &moe.shared_w3)
        {
            self.nvfp4_fast.gate_up_swiglu_2r_bf16(
                cmd,
                (x_in, 0),
                w1.as_binding(),
                s1.as_binding(),
                *gs1,
                w3.as_binding(),
                s3.as_binding(),
                *gs3,
                (sh_act, 0),
                seq_len,
                *n1,
                *k1,
                swiglu_limit,
            );
            if let Some((dev, p)) = prof.as_mut() {
                p.mark(dev, cmd, "5d_shared_w13_swiglu")?;
            }
        }
        match (&moe.experts_w1, &moe.experts_w3) {
            (MetalExpertWeight::Bf16 { data: wg }, MetalExpertWeight::Bf16 { data: wu }) => {
                let pso = self
                    .moe_bf16_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_bf16_gate_up_swiglu")?;
                cmd.dispatch(
                    pso,
                    gate_up_grid,
                    (128, 1, 1),
                    &[
                        (x_in, 0),
                        (topk_ids, 0),
                        wg.as_binding(),
                        wu.as_binding(),
                        (expert_hidden, 0),
                    ],
                    Some(&MoeBf16GateUpParams {
                        num_tokens: seq_len as u32,
                        topk: top_n as u32,
                        hidden_dim: d as u32,
                        inter_dim: inter as u32,
                    }),
                );
            }
            (
                MetalExpertWeight::Nvfp4Pe {
                    weight: wq1,
                    scale: ws1,
                    gs2: gs1,
                },
                MetalExpertWeight::Nvfp4Pe {
                    weight: wq3,
                    scale: ws3,
                    gs2: gs3,
                },
            ) => {
                if use_csr_w13 && let Some(pso) = self.moe_nvfp4_pe_gate_up_swiglu_csr.as_ref() {
                    cmd.dispatch(
                        pso,
                        gate_up_csr_grid,
                        (128, 1, 1),
                        &[
                            (x_in, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            wq1.as_binding(),
                            ws1.as_binding(),
                            gs1.as_binding(),
                            wq3.as_binding(),
                            ws3.as_binding(),
                            gs3.as_binding(),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeQuantGateUpParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            swiglu_limit,
                        }),
                    );
                } else {
                    let pso = self
                        .moe_nvfp4_pe_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_gate_up_swiglu")?;
                    cmd.dispatch(
                        pso,
                        gate_up_grid,
                        (128, 1, 1),
                        &[
                            (x_in, 0),
                            (topk_ids, 0),
                            wq1.as_binding(),
                            ws1.as_binding(),
                            gs1.as_binding(),
                            wq3.as_binding(),
                            ws3.as_binding(),
                            gs3.as_binding(),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeQuantGateUpParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            swiglu_limit,
                        }),
                    );
                }
            }
            (
                MetalExpertWeight::Mxfp4 {
                    weight: wq1,
                    scale: ws1,
                },
                MetalExpertWeight::Mxfp4 {
                    weight: wq3,
                    scale: ws3,
                },
            ) => {
                if use_csr_w13 && let Some(pso) = self.moe_mxfp4_gate_up_swiglu_csr.as_ref() {
                    cmd.dispatch(
                        pso,
                        gate_up_csr_grid,
                        (128, 1, 1),
                        &[
                            (x_in, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            wq1.as_binding(),
                            ws1.as_binding(),
                            wq3.as_binding(),
                            ws3.as_binding(),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeQuantGateUpParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            swiglu_limit,
                        }),
                    );
                } else {
                    let pso = self
                        .moe_mxfp4_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_gate_up_swiglu")?;
                    cmd.dispatch(
                        pso,
                        gate_up_grid,
                        (128, 1, 1),
                        &[
                            (x_in, 0),
                            (topk_ids, 0),
                            wq1.as_binding(),
                            ws1.as_binding(),
                            wq3.as_binding(),
                            ws3.as_binding(),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeQuantGateUpParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            swiglu_limit,
                        }),
                    );
                }
            }
            (
                MetalExpertWeight::T16 {
                    k_bits: k1,
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                MetalExpertWeight::T16 {
                    k_bits: k3,
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(k1 == k3, "T16 w1/w3 k_bits mismatch ({k1} != {k3})");
                ensure!(
                    gs1 == gs3,
                    "T16 w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                let idx = (*k1 as usize).checked_sub(2).context("T16 k_bits < 2")?;
                let pso = self.moe_t16_gate_up_csr[idx]
                    .as_ref()
                    .with_context(|| format!("missing laminar_moe_t16_k{k1}_gate_up_swiglu_csr"))?;
                let (x_bind, pre_rot) = if needs_x_fwht {
                    ((&csr.x_rot_bf16, 0), 1u32)
                } else {
                    ((x_in, 0), 0u32)
                };
                let slot_bytes_needed = seq_len * top_n * d * size_of::<u16>();
                let use_t16_prefill_sorted = seq_len >= 12
                    && pre_rot != 0
                    && matches!(*k1, 2 | 3)
                    && matches!(moe.experts_w2, MetalExpertWeight::T16 { k_bits: 2 | 3, .. })
                    && d.is_multiple_of(256)
                    && inter.is_multiple_of(256)
                    && csr.x_sorted_bf16.len() >= slot_bytes_needed
                    && csr.w2_slot_out.len() >= slot_bytes_needed;
                if use_t16_prefill_sorted {
                    self.t16_prefill.gather_x_sorted(
                        cmd,
                        x_bind,
                        (&csr.sorted_tok_slot, 0),
                        (&csr.x_sorted_bf16, 0),
                        seq_len,
                        top_n,
                        d,
                    );
                    cmd.memory_barrier();
                    self.t16_prefill.gate_up_swiglu(
                        cmd,
                        *k1,
                        (&csr.x_sorted_bf16, 0),
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c1.as_binding(),
                        s1.as_binding(),
                        c3.as_binding(),
                        s3.as_binding(),
                        (self.t16_lut_for(*k1, *gs1), 0),
                        (expert_hidden, 0),
                        seq_len,
                        top_n,
                        d,
                        inter,
                        *gs1,
                        swiglu_limit,
                        max_unique,
                    );
                } else if use_t16_verify_f16_x {
                    self.t16_verify.gate_up_swiglu(
                        cmd,
                        *k1,
                        x_bind,
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c1.as_binding(),
                        s1.as_binding(),
                        c3.as_binding(),
                        s3.as_binding(),
                        (self.t16_lut_for(*k1, *gs1), 0),
                        (expert_hidden, 0),
                        seq_len,
                        top_n,
                        d,
                        inter,
                        *gs1,
                        swiglu_limit,
                        max_unique,
                    );
                } else {
                    cmd.dispatch(
                        pso,
                        gate_up_csr_grid,
                        (128, 1, 1),
                        &[
                            x_bind,
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            c1.as_binding(),
                            s1.as_binding(),
                            c3.as_binding(),
                            s3.as_binding(),
                            (self.t16_lut_for(*k1, *gs1), 0),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeAbsvqGateUpCsrParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            group_shift: *gs1,
                            swiglu_limit,
                            pre_rotated: pre_rot,
                        }),
                    );
                }
            }
            (
                MetalExpertWeight::QtipV2 {
                    k_bits: k1,
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                MetalExpertWeight::QtipV2 {
                    k_bits: k3,
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(k1 == k3 && gs1 == gs3, "QTIP-V2 w1/w3 mismatch");
                let idx = (*k1 as usize).checked_sub(3).context("QTIP k_bits < 3")?;
                let pso = self.moe_qtip_v2_gate_up_csr[idx]
                    .as_ref()
                    .with_context(|| {
                        format!("missing laminar_moe_qtip_v2_k{k1}_gate_up_swiglu_csr")
                    })?;
                let (x_bind, pre_rot) = if needs_x_fwht {
                    ((&csr.x_rot_bf16, 0), 1u32)
                } else {
                    ((x_in, 0), 0u32)
                };
                cmd.dispatch(
                    pso,
                    gate_up_csr_grid,
                    (128, 1, 1),
                    &[
                        x_bind,
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c1.as_binding(),
                        s1.as_binding(),
                        c3.as_binding(),
                        s3.as_binding(),
                        (&absvq_cbs.cb_8d16, 0),
                        (expert_hidden, 0),
                    ],
                    Some(&MoeAbsvqGateUpCsrParams {
                        num_tokens: seq_len as u32,
                        topk: top_n as u32,
                        hidden_dim: d as u32,
                        inter_dim: inter as u32,
                        group_shift: *gs1,
                        swiglu_limit,
                        pre_rotated: pre_rot,
                    }),
                );
            }
            (
                MetalExpertWeight::AbsVq {
                    kind: k1,
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                MetalExpertWeight::AbsVq {
                    kind: k3,
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(k1 == k3 && gs1 == gs3, "AbsVQ w1/w3 mismatch");
                let (cb, pso_csr, pso_direct) = self.absvq_gate_up_pipes(*k1, absvq_cbs);
                if use_csr_w13 && let Some(pso) = pso_csr {
                    let (x_bind, pre_rot) = if needs_x_fwht {
                        ((&csr.x_rot_bf16, 0), 1u32)
                    } else {
                        ((x_in, 0), 0u32)
                    };
                    cmd.dispatch(
                        pso,
                        gate_up_csr_grid,
                        (128, 1, 1),
                        &[
                            x_bind,
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            c1.as_binding(),
                            s1.as_binding(),
                            c3.as_binding(),
                            s3.as_binding(),
                            (cb, 0),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeAbsvqGateUpCsrParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            group_shift: *gs1,
                            swiglu_limit,
                            pre_rotated: pre_rot,
                        }),
                    );
                } else {
                    let pso = pso_direct.context("missing AbsVQ gate_up Metal pipeline")?;
                    cmd.dispatch(
                        pso,
                        gate_up_grid,
                        (128, 1, 1),
                        &[
                            (x_in, 0),
                            (topk_ids, 0),
                            c1.as_binding(),
                            s1.as_binding(),
                            c3.as_binding(),
                            s3.as_binding(),
                            (cb, 0),
                            (expert_hidden, 0),
                        ],
                        Some(&MoeAbsvqGateUpDirectParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            hidden_dim: d as u32,
                            inter_dim: inter as u32,
                            group_shift: *gs1,
                            swiglu_limit,
                        }),
                    );
                }
            }
            _ => bail!("mismatched Metal expert w1/w3 pair format"),
        }

        // 3. Routed experts W2 + weighted combine.
        if let Some((dev, p)) = prof.as_mut() {
            let lbl = match &moe.experts_w1 {
                MetalExpertWeight::T16 { k_bits, .. } => format!("6a_t16_k{k_bits}_gate_up"),
                _ => "6a_moe_gate_up".to_owned(),
            };
            p.mark(dev, cmd, &lbl)?;
        }
        cmd.memory_barrier();
        let down_grid = ((d as u32).div_ceil(4), seq_len as u32, 1);
        let down_csr_grid = ((d as u32).div_ceil(4), (seq_len as u32).div_ceil(8), 1);
        match &moe.experts_w2 {
            MetalExpertWeight::Bf16 { data: w2 } => {
                let pso = self
                    .moe_bf16_down_combine
                    .as_ref()
                    .context("missing laminar_moe_bf16_down_combine")?;
                cmd.dispatch(
                    pso,
                    down_grid,
                    (128, 1, 1),
                    &[
                        (expert_hidden, 0),
                        (topk_ids, 0),
                        (topk_weights, 0),
                        w2.as_binding(),
                        (out, 0),
                    ],
                    Some(&MoeBf16DownParams {
                        num_tokens: seq_len as u32,
                        topk: top_n as u32,
                        latent_dim: d as u32,
                        hidden_dim: inter as u32,
                    }),
                );
            }
            MetalExpertWeight::Nvfp4Pe {
                weight: w2q,
                scale: w2s,
                gs2: w2g,
            } => {
                if use_csr_w2 && let Some(pso) = self.moe_nvfp4_pe_w2_combine_csr.as_ref() {
                    cmd.dispatch(
                        pso,
                        down_csr_grid,
                        (128, 1, 1),
                        &[
                            (expert_hidden, 0),
                            (topk_weights, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            w2q.as_binding(),
                            w2s.as_binding(),
                            w2g.as_binding(),
                            (out, 0),
                        ],
                        Some(&MoeBf16DownParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                        }),
                    );
                } else {
                    let pso = self
                        .moe_nvfp4_pe_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_w2_combine")?;
                    cmd.dispatch(
                        pso,
                        down_grid,
                        (128, 1, 1),
                        &[
                            (expert_hidden, 0),
                            (topk_ids, 0),
                            (topk_weights, 0),
                            w2q.as_binding(),
                            w2s.as_binding(),
                            w2g.as_binding(),
                            (out, 0),
                        ],
                        Some(&MoeBf16DownParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                        }),
                    );
                }
            }
            MetalExpertWeight::Mxfp4 {
                weight: w2q,
                scale: w2s,
            } => {
                if use_csr_w2 && let Some(pso) = self.moe_mxfp4_w2_combine_csr.as_ref() {
                    cmd.dispatch(
                        pso,
                        down_csr_grid,
                        (128, 1, 1),
                        &[
                            (expert_hidden, 0),
                            (topk_weights, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            w2q.as_binding(),
                            w2s.as_binding(),
                            (out, 0),
                        ],
                        Some(&MoeBf16DownParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                        }),
                    );
                } else {
                    let pso = self
                        .moe_mxfp4_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_w2_combine")?;
                    cmd.dispatch(
                        pso,
                        down_grid,
                        (128, 1, 1),
                        &[
                            (expert_hidden, 0),
                            (topk_ids, 0),
                            (topk_weights, 0),
                            w2q.as_binding(),
                            w2s.as_binding(),
                            (out, 0),
                        ],
                        Some(&MoeBf16DownParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                        }),
                    );
                }
            }
            MetalExpertWeight::T16 {
                k_bits,
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let idx = (*k_bits as usize)
                    .checked_sub(2)
                    .context("T16 k_bits < 2")?;
                let pso = self.moe_t16_w2_csr[idx]
                    .as_ref()
                    .with_context(|| format!("missing laminar_moe_t16_k{k_bits}_w2_combine_csr"))?;
                let slot_bytes_needed = seq_len * top_n * d * size_of::<u16>();
                let use_t16_prefill_sorted = seq_len >= 12
                    && self.fwht256_bf16.is_some()
                    && matches!(*k_bits, 2 | 3)
                    && matches!(moe.experts_w1, MetalExpertWeight::T16 { k_bits: 2 | 3, .. })
                    && d.is_multiple_of(256)
                    && inter.is_multiple_of(256)
                    && csr.x_sorted_bf16.len() >= slot_bytes_needed
                    && csr.w2_slot_out.len() >= slot_bytes_needed;
                let use_t16_verify_w2 = !use_t16_prefill_sorted
                    && seq_len >= 2
                    && self.fwht256_bf16.is_some()
                    && matches!(*k_bits, 2 | 3)
                    && d.is_multiple_of(256)
                    && inter.is_multiple_of(256)
                    && csr.w2_slot_out.len() >= slot_bytes_needed;
                let (eh_bind, pre_rot) = if self.fwht256_bf16.is_some() {
                    if moe_spec_applied && (use_t16_prefill_sorted || use_t16_verify_w2) {
                        // Pruned draft slots are absent from the CSR, so `w2_ep` skips writing
                        // their rows in `w2_slot_out`. Zero `w2_slot_out` concurrently with
                        // `6b_fwht_eh` before the barrier so `slot_combine_bf16` sums clean 0.0s.
                        self.glue.fill_i32(
                            cmd,
                            (&csr.w2_slot_out, 0),
                            slot_bytes_needed / size_of::<i32>(),
                            0,
                        );
                    }
                    if use_t16_verify_w2 {
                        self.t16_verify.fwht256_bf16_to_f16(
                            cmd,
                            (expert_hidden, 0),
                            (&csr.eh_rot_bf16, 0),
                            seq_len * top_n,
                            inter,
                        );
                    } else {
                        self.dispatch_fwht256_bf16(
                            cmd,
                            (expert_hidden, 0),
                            (&csr.eh_rot_bf16, 0),
                            seq_len * top_n,
                            inter,
                        )?;
                    }
                    if let Some((dev, p)) = prof.as_mut() {
                        p.mark(dev, cmd, "6b_fwht_eh")?;
                    }
                    cmd.memory_barrier();
                    ((&csr.eh_rot_bf16, 0), 1u32)
                } else {
                    ((expert_hidden, 0), 0u32)
                };
                if use_t16_prefill_sorted {
                    self.t16_prefill.w2_combine(
                        cmd,
                        *k_bits,
                        eh_bind,
                        (topk_weights, 0),
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c2.as_binding(),
                        s2.as_binding(),
                        (self.t16_lut_for(*k_bits, *group_shift), 0),
                        (&csr.w2_slot_out, 0),
                        (out, 0),
                        seq_len,
                        top_n,
                        d,
                        inter,
                        *group_shift,
                        max_unique,
                    );
                } else if use_t16_verify_w2 {
                    self.t16_verify.w2_combine(
                        cmd,
                        &self.t16_prefill,
                        *k_bits,
                        eh_bind,
                        (topk_weights, 0),
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c2.as_binding(),
                        s2.as_binding(),
                        (self.t16_lut_for(*k_bits, *group_shift), 0),
                        (&csr.w2_slot_out, 0),
                        (out, 0),
                        seq_len,
                        top_n,
                        d,
                        inter,
                        *group_shift,
                        max_unique,
                    );
                } else {
                    cmd.dispatch(
                        pso,
                        down_csr_grid,
                        (128, 1, 1),
                        &[
                            eh_bind,
                            (topk_weights, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            c2.as_binding(),
                            s2.as_binding(),
                            (self.t16_lut_for(*k_bits, *group_shift), 0),
                            (out, 0),
                        ],
                        Some(&MoeAbsvqDownCsrParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                            group_shift: *group_shift,
                            pre_rotated: pre_rot,
                        }),
                    );
                }
            }
            MetalExpertWeight::QtipV2 {
                k_bits,
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let idx = (*k_bits as usize)
                    .checked_sub(3)
                    .context("QTIP k_bits < 3")?;
                let pso = self.moe_qtip_v2_w2_csr[idx].as_ref().with_context(|| {
                    format!("missing laminar_moe_qtip_v2_k{k_bits}_w2_combine_csr")
                })?;
                let (eh_bind, pre_rot) = if self.fwht256_bf16.is_some() {
                    self.dispatch_fwht256_bf16(
                        cmd,
                        (expert_hidden, 0),
                        (&csr.eh_rot_bf16, 0),
                        seq_len * top_n,
                        inter,
                    )?;
                    if let Some((dev, p)) = prof.as_mut() {
                        p.mark(dev, cmd, "6b_fwht_eh")?;
                    }
                    cmd.memory_barrier();
                    ((&csr.eh_rot_bf16, 0), 1u32)
                } else {
                    ((expert_hidden, 0), 0u32)
                };
                cmd.dispatch(
                    pso,
                    down_csr_grid,
                    (128, 1, 1),
                    &[
                        eh_bind,
                        (topk_weights, 0),
                        (&csr.unique_expert_ids, 0),
                        (&csr.csr_offsets, 0),
                        (&csr.sorted_tok_slot, 0),
                        (&csr.num_unique_out, 0),
                        c2.as_binding(),
                        s2.as_binding(),
                        (&absvq_cbs.cb_8d16, 0),
                        (out, 0),
                    ],
                    Some(&MoeAbsvqDownCsrParams {
                        num_tokens: seq_len as u32,
                        topk: top_n as u32,
                        latent_dim: d as u32,
                        hidden_dim: inter as u32,
                        group_shift: *group_shift,
                        pre_rotated: pre_rot,
                    }),
                );
            }
            MetalExpertWeight::AbsVq {
                kind,
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let (cb, pso_csr, pso_direct) = self.absvq_down_pipes(*kind, absvq_cbs);
                if use_csr_w2 && let Some(pso) = pso_csr {
                    let (eh_bind, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.dispatch_fwht256_bf16(
                            cmd,
                            (expert_hidden, 0),
                            (&csr.eh_rot_bf16, 0),
                            seq_len * top_n,
                            inter,
                        )?;
                        ((&csr.eh_rot_bf16, 0), 1u32)
                    } else {
                        ((expert_hidden, 0), 0u32)
                    };
                    cmd.dispatch(
                        pso,
                        down_csr_grid,
                        (128, 1, 1),
                        &[
                            eh_bind,
                            (topk_weights, 0),
                            (&csr.unique_expert_ids, 0),
                            (&csr.csr_offsets, 0),
                            (&csr.sorted_tok_slot, 0),
                            (&csr.num_unique_out, 0),
                            c2.as_binding(),
                            s2.as_binding(),
                            (cb, 0),
                            (out, 0),
                        ],
                        Some(&MoeAbsvqDownCsrParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                            group_shift: *group_shift,
                            pre_rotated: pre_rot,
                        }),
                    );
                } else {
                    let pso = pso_direct.context("missing AbsVQ w2_combine Metal pipeline")?;
                    cmd.dispatch(
                        pso,
                        down_grid,
                        (128, 1, 1),
                        &[
                            (expert_hidden, 0),
                            (topk_ids, 0),
                            (topk_weights, 0),
                            c2.as_binding(),
                            s2.as_binding(),
                            (cb, 0),
                            (out, 0),
                        ],
                        Some(&MoeAbsvqDownDirectParams {
                            num_tokens: seq_len as u32,
                            topk: top_n as u32,
                            latent_dim: d as u32,
                            hidden_dim: inter as u32,
                            group_shift: *group_shift,
                        }),
                    );
                }
            }
        }

        // 4. Shared expert + residual add into `out` (or overlapped into `sh_out` for fused mhc_post_add2!).
        if let Some((dev, p)) = prof.as_mut() {
            let lbl = match &moe.experts_w2 {
                MetalExpertWeight::T16 { k_bits, .. } => format!("6c_t16_k{k_bits}_w2_combine"),
                _ => "6c_moe_w2_combine".to_owned(),
            };
            p.mark(dev, cmd, &lbl)?;
        }
        if can_overlap_shared_fp8
            && let MetalLinearWeight::Fp8B32Ue8m0 {
                weight: w2,
                scale: s2,
                out_dim: n2,
                in_dim: k2,
                s_stride: ss2,
            } = &moe.shared_w2
        {
            // Runs CONCURRENTLY with `6c_t16_w2_combine` (disjoint outputs `out` vs `sh_out`,
            // ZERO barrier between them!) — caller's barrier + `mhc_post_add2_bf16` sums both!
            self.fp8_fast.gemm_2r_bf16(
                cmd,
                (sh_act, 0),
                w2.as_binding(),
                s2.as_binding(),
                (sh_out, 0),
                seq_len,
                *n2,
                *k2,
                *ss2,
                false,
            );
            if let Some((dev, p)) = prof {
                p.mark(dev, cmd, "7_shared_w2_add")?;
            }
            return Ok(true);
        }
        if can_overlap_shared_nvfp4
            && let MetalLinearWeight::Nvfp4 {
                weight: w2,
                scale: s2,
                gs2,
                out_dim: n2,
                in_dim: k2,
            } = &moe.shared_w2
        {
            self.nvfp4_fast.gemm_4r_bf16(
                cmd,
                (sh_act, 0),
                w2.as_binding(),
                s2.as_binding(),
                (sh_out, 0),
                seq_len,
                *n2,
                *k2,
                *gs2,
                false,
            );
            if let Some((dev, p)) = prof {
                p.mark(dev, cmd, "7_shared_w2_add")?;
            }
            return Ok(true);
        }
        cmd.memory_barrier();
        if !shared_fp8_launched {
            self.dispatch_linear(cmd, &moe.shared_w1, (x_in, 0), (sh_gate, 0), seq_len)?;
            self.dispatch_linear(cmd, &moe.shared_w3, (x_in, 0), (sh_up, 0), seq_len)?;
            cmd.memory_barrier();
            self.dispatch_clipped_swiglu(
                cmd,
                (sh_gate, 0),
                (sh_up, 0),
                (sh_act, 0),
                seq_len * inter,
                swiglu_limit,
            );
            cmd.memory_barrier();
        }
        if let MetalLinearWeight::Fp8B32Ue8m0 {
            weight: w2,
            scale: s2,
            out_dim: n2,
            in_dim: k2,
            s_stride: ss2,
        } = &moe.shared_w2
        {
            if k2.is_multiple_of(128) {
                self.fp8_fast.gemm_2r_bf16(
                    cmd,
                    (sh_act, 0),
                    w2.as_binding(),
                    s2.as_binding(),
                    (out, 0),
                    seq_len,
                    *n2,
                    *k2,
                    *ss2,
                    true,
                );
            } else {
                self.fused.fp8_b32_gemm_add_bf16(
                    cmd,
                    (sh_act, 0),
                    w2.as_binding(),
                    s2.as_binding(),
                    (out, 0),
                    seq_len,
                    *n2,
                    *k2,
                    *ss2,
                );
            }
        } else {
            self.dispatch_linear(cmd, &moe.shared_w2, (sh_act, 0), (sh_out, 0), seq_len)?;
            cmd.memory_barrier();
            self.dispatch_add_inplace(cmd, (out, 0), (sh_out, 0), seq_len * d);
        }
        if let Some((dev, p)) = prof {
            p.mark(dev, cmd, "7_shared_w2_add")?;
        }
        Ok(false)
    }

    fn absvq_gate_up_pipes<'a>(
        &'a self,
        kind: super::weights::AbsVqKind,
        cbs: &'a MetalAbsVqCodebooks,
    ) -> (
        &'a MetalBuffer,
        Option<&'a MetalPipeline>,
        Option<&'a MetalPipeline>,
    ) {
        use super::weights::AbsVqKind;
        match kind {
            AbsVqKind::D4_256 => (
                &cbs.cb_4d256,
                self.moe_absvq4d256_gate_up_swiglu_csr.as_ref(),
                self.moe_absvq4d256_gate_up_swiglu.as_ref(),
            ),
            AbsVqKind::D8_4096 => (
                &cbs.cb_4096,
                self.moe_absvq4096_gate_up_swiglu_csr.as_ref(),
                self.moe_absvq4096_gate_up_swiglu.as_ref(),
            ),
            AbsVqKind::D8_256 => (
                &cbs.cb_8d256,
                self.moe_absvq8d256_gate_up_swiglu_csr.as_ref(),
                self.moe_absvq8d256_gate_up_swiglu.as_ref(),
            ),
            AbsVqKind::D8_16 => (
                &cbs.cb_8d16,
                self.moe_absvq8d16_gate_up_swiglu_csr.as_ref(),
                self.moe_absvq8d16_gate_up_swiglu.as_ref(),
            ),
        }
    }

    fn absvq_down_pipes<'a>(
        &'a self,
        kind: super::weights::AbsVqKind,
        cbs: &'a MetalAbsVqCodebooks,
    ) -> (
        &'a MetalBuffer,
        Option<&'a MetalPipeline>,
        Option<&'a MetalPipeline>,
    ) {
        use super::weights::AbsVqKind;
        match kind {
            AbsVqKind::D4_256 => (
                &cbs.cb_4d256,
                self.moe_absvq4d256_w2_combine_csr.as_ref(),
                self.moe_absvq4d256_w2_combine.as_ref(),
            ),
            AbsVqKind::D8_4096 => (
                &cbs.cb_4096,
                self.moe_absvq4096_w2_combine_csr.as_ref(),
                self.moe_absvq4096_w2_combine.as_ref(),
            ),
            AbsVqKind::D8_256 => (
                &cbs.cb_8d256,
                self.moe_absvq8d256_w2_combine_csr.as_ref(),
                self.moe_absvq8d256_w2_combine.as_ref(),
            ),
            AbsVqKind::D8_16 => (
                &cbs.cb_8d16,
                self.moe_absvq8d16_w2_combine_csr.as_ref(),
                self.moe_absvq8d16_w2_combine.as_ref(),
            ),
        }
    }
}
