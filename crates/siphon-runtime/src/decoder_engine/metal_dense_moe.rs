//! Compiled Apple Silicon Metal 3.1+ & Metal 4 (`mpp::tensor_ops::matmul2d`) fast-path pipelines
//! for Dense BF16 GEMV/GEMM, FP8-B128, Strided BF16 BMM, and INT4-G128 MoE emitted by Laminar's
//! `Metal4FastPathFlags::dense_moe_fast`.

use anyhow::Result;

use super::{
    driver::KernelId,
    metal::{MetalJitOverrides, compile_metal_pso_batch},
};
use crate::metal::{MetalDevice, MetalLibrary, MetalPipeline};

/// Two-stage `M=1` per-expert INT4-G128 down-projection + vectorized BF4 combine launch plan.
pub(super) struct MoeDnPerExpPlan<'a> {
    pub(super) dn_pipe: &'a MetalPipeline,
    pub(super) combine_pipe: &'a MetalPipeline,
    pub(super) dn_grid: [u32; 3],
    pub(super) combine_grid: [u32; 3],
    pub(super) tmp_bytes: usize,
}

/// Two-stage parallel 64-TG DFly2.1 LC add + argmax + confidence head launch plan.
pub(super) struct DflyLcArgmaxPlan<'a> {
    pub(super) part_pipe: &'a MetalPipeline,
    pub(super) reduce_pipe: &'a MetalPipeline,
}

/// Two-stage Apple10 Metal 4 Split-KV multi-head shared-KV sparse MLA decode launch plan.
pub(super) struct MlaSplitKPlan<'a> {
    pub(super) split_pipe: &'a MetalPipeline,
    pub(super) reduce_pipe: &'a MetalPipeline,
    pub(super) n_tokens: u32,
    pub(super) n_heads: u32,
    pub(super) n_splits: u32,
    pub(super) part_o_bytes: usize,
    pub(super) part_ml_bytes: usize,
}

/// Lean Apple Silicon Metal 3.1+ & Metal 4 dense BF16 GEMV/GEMM fast-path pipelines (`1r`/`2r`/
/// `4r`/`coop`, `t2..=t8`, and `matmul2d` `16x32x64`/`64x32x64`/`128x64x64`), compiled without
/// MoE/FP8/INT4/MLA/Hy4.1 shaders for dense BF16 models (Llama 3, Qwen 3, Gemma 3, Mistral).
pub(super) struct DenseBf16MetalPipelines {
    gemv_1r: MetalPipeline,
    gemv_2r: MetalPipeline,
    gemv_4r: MetalPipeline,
    gemv_coop: MetalPipeline,
    gemm_tn: [MetalPipeline; 7],
    gemm_16l2r_tn: [MetalPipeline; 7],
    m4_16: Option<MetalPipeline>,
    m4_64: Option<MetalPipeline>,
    m4_128: Option<MetalPipeline>,
}

impl DenseBf16MetalPipelines {
    pub(super) fn compile(
        dev: &MetalDevice,
        lib: &MetalLibrary,
        is_metal4: bool,
        jit: Option<&MetalJitOverrides>,
    ) -> Result<Self> {
        let base_specs: [(&str, u32, u32); 18] = [
            ("laminar_gemm_bf16_fast_1r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_2r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_4r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_coop_1r", 128, 0),
            ("laminar_gemm_bf16_fast_t2", 128, 0),
            ("laminar_gemm_bf16_fast_t3", 128, 0),
            ("laminar_gemm_bf16_fast_t4", 128, 0),
            ("laminar_gemm_bf16_fast_t5", 128, 0),
            ("laminar_gemm_bf16_fast_t6", 128, 0),
            ("laminar_gemm_bf16_fast_t7", 128, 0),
            ("laminar_gemm_bf16_fast_t8", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t2", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t3", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t4", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t5", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t6", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t7", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t8", 128, 0),
        ];
        let m4_specs: [(&str, u32, u32); 3] = [
            ("laminar_gemm_bf16_m4_16x32x64", 128, 0),
            ("laminar_gemm_bf16_m4_64x32x64", 128, 0),
            ("laminar_gemm_bf16_m4_128x64x64", 128, 0),
        ];
        let mut specs = Vec::with_capacity(base_specs.len() + if is_metal4 { 3 } else { 0 });
        specs.extend_from_slice(&base_specs);
        if is_metal4 {
            specs.extend_from_slice(&m4_specs);
        }
        let mut it = compile_metal_pso_batch(dev, lib, &specs, jit)?.into_iter();
        let mut next = || it.next().expect("compiled dense_bf16 PSO");
        Ok(Self {
            gemv_1r: next(),
            gemv_2r: next(),
            gemv_4r: next(),
            gemv_coop: next(),
            gemm_tn: [next(), next(), next(), next(), next(), next(), next()],
            gemm_16l2r_tn: [next(), next(), next(), next(), next(), next(), next()],
            m4_16: is_metal4.then(&mut next),
            m4_64: is_metal4.then(&mut next),
            m4_128: is_metal4.then(&mut next),
        })
    }

    /// Selects the optimal Metal 3.1+ / Metal 4 BF16 GEMV/GEMM pipeline and grid, or `None` to
    /// fall back to canonical `laminar_gemm_bf16`.
    pub(super) fn select_bf16(
        &self,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<(&MetalPipeline, [u32; 3])> {
        let (m32, n32) = (m as u32, n as u32);
        if m == 1 && k.is_multiple_of(8) {
            if n <= 768 && k >= 1024 {
                return Some((&self.gemv_coop, [n32, 1, 1]));
            }
            if n < 1536 {
                return Some((&self.gemv_1r, [n32.div_ceil(4), 1, 1]));
            }
            if n < 4096 {
                return Some((&self.gemv_2r, [n32.div_ceil(8), 1, 1]));
            }
            return Some((&self.gemv_4r, [n32.div_ceil(16), 1, 1]));
        }
        if (2..=8).contains(&m) {
            if k.is_multiple_of(8) && n >= 1536 {
                return Some((&self.gemm_16l2r_tn[m - 2], [n32.div_ceil(16), 1, 1]));
            }
            if k.is_multiple_of(4) {
                return Some((&self.gemm_tn[m - 2], [n32.div_ceil(8), 1, 1]));
            }
        }
        if m >= 9 && k.is_multiple_of(64) {
            if m <= 32
                && let Some(ref p) = self.m4_16
            {
                return Some((p, [n32.div_ceil(32), m32.div_ceil(16), 1]));
            }
            if m <= 128
                && let Some(ref p) = self.m4_64
            {
                return Some((p, [n32.div_ceil(32), m32.div_ceil(64), 1]));
            }
            if let Some(ref p) = self.m4_128 {
                return Some((p, [n32.div_ceil(64), m32.div_ceil(128), 1]));
            }
        }
        None
    }
}

pub(super) struct DenseMoeMetalPipelines {
    pub(super) bf16: DenseBf16MetalPipelines,

    fp8_2r: MetalPipeline,
    fp8_2r_u2: MetalPipeline,
    fp8_2r_u2_256: MetalPipeline,
    fp8_alu_32l2r_256_t1: MetalPipeline,
    fp8_alu_32l1r_32_t1: MetalPipeline,
    fp8_tn: [MetalPipeline; 7],            // t2..=t8
    fp8_alu_16l1r_tn: [MetalPipeline; 7],  // alu_16l1r_t2..=t8 (zero-LUT ALU, 16-lane, 8 rows/TG)
    fp8_alu_8l1r_tn: [MetalPipeline; 5],   // alu_8l1r_t4..=t8 (zero-LUT ALU, 8-lane, 16 rows/TG)
    fp8_alu_coop64_tn: [MetalPipeline; 5], // alu_coop64_t2..=t6 (2-SG 1-row/TG cooperative Split-K)
    fp8_m4_16: Option<MetalPipeline>,
    fp8_m4_64: Option<MetalPipeline>,
    fp8_m4_128: Option<MetalPipeline>,
    fp8_m4_64x32x64_db: Option<MetalPipeline>,
    fp8_m4_128x32x64_db: Option<MetalPipeline>,
    fp8_m4_256x32x128_db: Option<MetalPipeline>,
    fp8_m4_256x32x256_db: Option<MetalPipeline>,
    fp8_m4_sk8_32: Option<MetalPipeline>,
    fp8_m4_sk12_32: Option<MetalPipeline>,
    fp8_m4_sk8_ld64_64: Option<MetalPipeline>,
    fp8_m4_sk12_64: Option<MetalPipeline>,

    int4_fast_u4_16l: MetalPipeline,
    int4_fast_u4_4l: MetalPipeline,
    int4_fast_u4_coop: MetalPipeline,
    int4_fast_u4_tn: [MetalPipeline; 7], // t2..=t8 compile-time unrolled

    bmm_fast_m1: MetalPipeline,
    bmm_fast_2r: MetalPipeline,
    bmm_128b_2r_tn: [MetalPipeline; 7], // 2r_t2..=t8 (16-lane, 16 rows/TG)
    bmm_128b_8l2r_tn: [MetalPipeline; 7], // 8l2r_t2..=t8 (8-lane, 32 rows/TG, zero-div on K=192)
    bmm_m4_16: Option<MetalPipeline>,
    bmm_m4_64: Option<MetalPipeline>,
    bmm_m4_64x64: Option<MetalPipeline>,

    moe_gu_fast_2r: MetalPipeline,
    moe_gu_fast_u4_16l: MetalPipeline,
    moe_gu_m1_fast_u4_16l: MetalPipeline,
    moe_gu_m1_fast_u2_16l: MetalPipeline,
    moe_dn_fast_2r: MetalPipeline,
    moe_dn_per_exp: MetalPipeline,
    moe_dn_combine_s16_2r_u4: MetalPipeline,
    moe_dn_combine_s16_2r_u2: MetalPipeline,
    moe_dn_combine_fast_m1: MetalPipeline,
    moe_weighted_combine_bf4: MetalPipeline,
    moe_weighted_combine_4p_bf4: MetalPipeline,
    moe_gu_csr_fast: MetalPipeline,
    moe_gu_csr_zspill_u4_16l: MetalPipeline,
    moe_gu_csr_zspill_u2_16l: MetalPipeline,
    moe_dn_csr_fast: MetalPipeline,
    moe_dn_csr_zspill_u4_16l_2r: MetalPipeline,
    moe_dn_csr_zspill_u2_16l_2r: MetalPipeline,
    moe_gu_csr_m4: Option<MetalPipeline>,
    moe_gu_csr_m4_32: Option<MetalPipeline>,
    moe_gu_csr_m4_fast: Option<MetalPipeline>,
    moe_gu_csr_m4_prefill: Option<MetalPipeline>,
    moe_dn_csr_m4: Option<MetalPipeline>,
    moe_dn_csr_m4_32: Option<MetalPipeline>,
    moe_dn_csr_m4_fast: Option<MetalPipeline>,
    moe_dn_csr_m4_prefill: Option<MetalPipeline>,

    mla_fast_1q: MetalPipeline,
    mla_fast_split4: MetalPipeline,
    mla_m4_32h: Option<MetalPipeline>,
    mla_m4_32h_fast: Option<MetalPipeline>,
    mla_m4_32h_splitk: Option<MetalPipeline>,
    mla_splitk_reduce_bf16: MetalPipeline,
    argmax_f32_fast_f4: MetalPipeline,
    swiglu_bf4: MetalPipeline,
    relu2_bf4: MetalPipeline,
    attn_sigmoid_gate_bf4: MetalPipeline,
    add_inplace_bf4: MetalPipeline,
    lc_argmax_part_bf4: MetalPipeline,
    lc_argmax_reduce_conf_bf4: MetalPipeline,
    router_gemm_coop: MetalPipeline,
    router_gemm_tn: [MetalPipeline; 7], // t2..=t8
    router_gemm_m4_16: Option<MetalPipeline>,
    router_gemm_m4_64: Option<MetalPipeline>,
    router_group_topk_fast: MetalPipeline,
    router_group_topk_grouped_fast: MetalPipeline,
    moe_csr_group_fast: MetalPipeline,
    rmsnorm_bf4: MetalPipeline,
    ihc_fused_f4: MetalPipeline,
    idx_score_fast_f4: MetalPipeline,
    idx_score_fast_m2_8: MetalPipeline,
    idx_score_m4_prefill: Option<MetalPipeline>,
    engram_fast: MetalPipeline,
    idx_key_pool_rope_fast: MetalPipeline,
    idx_q_rope_fast: MetalPipeline,
    idx_select_expand_topk_fast: MetalPipeline,
    pub(super) idx_rmsnorm_tok_k_append_fast: MetalPipeline,
    mla_kv_rope_prep_h1: MetalPipeline,
    mla_kv_rope_prep_h4: MetalPipeline,
    dfly_lc_embed_norm_concat_bf4: MetalPipeline,
    dfly_mtp_fusion_bf4: MetalPipeline,
    dfly_mtp_slot_add_bf4: MetalPipeline,
    dfly_build_draft_idx_i4: MetalPipeline,
    pub(super) ihc_fused_rmsnorm: MetalPipeline,
    pub(super) ihc_fused_rmsnorm_s1: MetalPipeline,
    pub(super) ihc_fused_rmsnorm_s2: MetalPipeline,
    pub(super) ihc_fused_add_rmsnorm: MetalPipeline,
    pub(super) ihc_fused_add_rmsnorm_s1: MetalPipeline,
    pub(super) ihc_fused_add_rmsnorm_s2: MetalPipeline,
    pub(super) rmsnorm_add_inplace_bf4: MetalPipeline,

    // Experimental ReLU² activation-sparsity zero-weight-skipping pipelines
    pub(super) relu2_compact_nz: MetalPipeline,
    pub(super) gemv_bf16_colmajor_sparse: MetalPipeline,
    pub(super) gemv_int8_colmajor_sparse: MetalPipeline,
    pub(super) sparse_splitk_reduce_bf16: MetalPipeline,
    pub(super) sparse_splitk_reduce_int8_bf16: MetalPipeline,
    moe_nvfp4_w2_combine_sparse_skip: MetalPipeline,
    relu2_sparse_enabled: bool,
}

#[inline]
fn read_u32(bytes: &[u8], idx: usize) -> Option<u32> {
    let off = idx * 4;
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

impl DenseMoeMetalPipelines {
    #[expect(
        clippy::too_many_lines,
        reason = "compiles all 57 Dense BF16, FP8-B128, BMM, INT4-G128 MoE, MLA, Router, RMSNorm, Indexer, and iHC Metal PSOs in one batch"
    )]
    pub(super) fn compile(
        dev: &MetalDevice,
        lib: &MetalLibrary,
        is_metal4: bool,
        jit: Option<&MetalJitOverrides>,
    ) -> Result<Self> {
        let base_specs: [(&str, u32, u32); 139] = [
            ("laminar_gemm_bf16_fast_1r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_2r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_4r_128b", 128, 0),
            ("laminar_gemm_bf16_fast_coop_1r", 128, 0),
            ("laminar_gemm_bf16_fast_t2", 128, 0),
            ("laminar_gemm_bf16_fast_t3", 128, 0),
            ("laminar_gemm_bf16_fast_t4", 128, 0),
            ("laminar_gemm_bf16_fast_t5", 128, 0),
            ("laminar_gemm_bf16_fast_t6", 128, 0),
            ("laminar_gemm_bf16_fast_t7", 128, 0),
            ("laminar_gemm_bf16_fast_t8", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t2", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t3", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t4", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t5", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t6", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t7", 128, 0),
            ("laminar_gemm_bf16_fast_16l2r_t8", 128, 0),
            ("laminar_gemm_fp8_b128_fast_2r_u4", 128, 0),
            ("laminar_gemm_fp8_b128_fast_2r_u2", 128, 0),
            ("laminar_gemm_fp8_b128_fast_2r_u2_256", 256, 0),
            ("laminar_gemm_fp8_b128_alu_32l2r_256_t1", 256, 0),
            ("laminar_gemm_fp8_b128_alu_32l1r_32_t1", 32, 0),
            ("laminar_gemm_fp8_b128_fast_t2", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t3", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t4", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t5", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t6", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t7", 128, 0),
            ("laminar_gemm_fp8_b128_fast_t8", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t2", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t3", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t4", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t5", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t6", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t7", 128, 0),
            ("laminar_gemm_fp8_b128_alu_16l1r_t8", 128, 0),
            ("laminar_gemm_fp8_b128_alu_8l1r_t4", 128, 0),
            ("laminar_gemm_fp8_b128_alu_8l1r_t5", 128, 0),
            ("laminar_gemm_fp8_b128_alu_8l1r_t6", 128, 0),
            ("laminar_gemm_fp8_b128_alu_8l1r_t7", 128, 0),
            ("laminar_gemm_fp8_b128_alu_8l1r_t8", 128, 0),
            ("laminar_gemm_fp8_b128_alu_coop64_t2", 64, 0),
            ("laminar_gemm_fp8_b128_alu_coop64_t3", 64, 0),
            ("laminar_gemm_fp8_b128_alu_coop64_t4", 64, 0),
            ("laminar_gemm_fp8_b128_alu_coop64_t5", 64, 0),
            ("laminar_gemm_fp8_b128_alu_coop64_t6", 64, 0),
            ("laminar_gemm_int4_g128_fast_u4_16l", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_4l", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_coop", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t2", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t3", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t4", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t5", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t6", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t7", 128, 0),
            ("laminar_gemm_int4_g128_fast_u4_t8", 128, 0),
            ("laminar_bmm_strided_bf16_fast_m1_2r_128b", 128, 0),
            ("laminar_bmm_strided_bf16_fast_2r", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t2", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t3", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t4", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t5", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t6", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t7", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_2r_t8", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t2", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t3", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t4", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t5", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t6", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t7", 128, 0),
            ("laminar_bmm_strided_bf16_fast_128b_8l2r_t8", 128, 0),
            ("laminar_moe_int4_g128_gu_fast_2r_u2", 128, 0),
            ("laminar_moe_int4_g128_gu_fast_u4_16l", 128, 0),
            ("laminar_moe_int4_g128_gu_m1_fast_u4_16l", 128, 0),
            ("laminar_moe_int4_g128_gu_m1_fast_u2_16l", 128, 0),
            ("laminar_moe_int4_g128_dn_fast_2r_u2", 128, 0),
            ("laminar_moe_int4_g128_dn_per_exp_u4_16l_2r", 128, 0),
            ("laminar_moe_int4_g128_dn_combine_fast_s16_2r_u4", 256, 0),
            ("laminar_moe_int4_g128_dn_combine_fast_s16_2r_u2", 256, 0),
            ("laminar_moe_weighted_combine_fast_bf4", 128, 0),
            ("laminar_moe_weighted_combine_4p_fast_bf4", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_fast_u2", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_zspill_u4_16l", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_zspill_u2_16l", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_fast_u2", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_zspill_u4_16l_2r", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_zspill_u2_16l_2r", 128, 0),
            ("laminar_mla_sparse_kv_share_attn_sink_fast_1q", 128, 0),
            ("laminar_mla_sparse_kv_share_attn_sink_fast_split4", 128, 0),
            ("laminar_swiglu_bf16_fast_bf4", 128, 0),
            ("laminar_relu2_bf16_fast_bf4", 128, 0),
            ("laminar_attn_sigmoid_gate_bf16_fast_bf4", 128, 0),
            ("laminar_add_inplace_bf16_fast_bf4", 128, 0),
            ("laminar_dfly_lc_add_argmax_part_bf4", 128, 0),
            ("laminar_dfly_lc_add_argmax_reduce_conf_bf4", 128, 0),
            ("laminar_moe_router_gemm_fast_coop_1r", 128, 0),
            ("laminar_moe_router_gemm_fast_t2", 128, 0),
            ("laminar_moe_router_gemm_fast_t3", 128, 0),
            ("laminar_moe_router_gemm_fast_t4", 128, 0),
            ("laminar_moe_router_gemm_fast_t5", 128, 0),
            ("laminar_moe_router_gemm_fast_t6", 128, 0),
            ("laminar_moe_router_gemm_fast_t7", 128, 0),
            ("laminar_moe_router_gemm_fast_t8", 128, 0),
            ("laminar_moe_router_group_topk_fast", 32, 0),
            ("laminar_moe_csr_group_u32_fast", 256, 0),
            ("laminar_rmsnorm_bf16_fast_bf4", 128, 0),
            ("laminar_ihc_post_inject_pre_mix_bf16_fast_f4", 256, 0),
            ("laminar_compressed_indexer_group_score_fast_f4", 128, 0),
            ("laminar_engram_gated_residual_bf16_fast", 256, 0),
            ("laminar_compressed_indexer_key_pool_rope_f32_fast", 512, 0),
            ("laminar_mla_kv_rope_prep_bf16_fast_h1", 128, 0),
            ("laminar_mla_kv_rope_prep_bf16_fast_h4", 128, 0),
            ("laminar_dfly_lc_embed_norm_concat_bf16_fast_bf4", 256, 0),
            (
                "laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4",
                512,
                0,
            ),
            (
                "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s1_f4",
                128,
                0,
            ),
            (
                "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s2_f4",
                256,
                0,
            ),
            ("laminar_rmsnorm_add_inplace_bf16_fast_bf4", 128, 0),
            ("laminar_relu2_compact_nz_bf16", 256, 0),
            ("laminar_gemv_bf16_colmajor_sparse_splitk", 64, 0),
            ("laminar_gemv_int8_colmajor_sparse_splitk", 64, 0),
            ("laminar_sparse_splitk_reduce_bf16", 128, 0),
            ("laminar_sparse_splitk_reduce_int8_bf16", 128, 0),
            ("laminar_moe_nvfp4_w2_combine_sparse_skip", 128, 0),
            ("laminar_mla_splitk_reduce_bf16", 128, 0),
            ("laminar_argmax_f32_fast_f4", 1024, 0),
            ("laminar_moe_int4_g128_dn_combine_fast_m1", 256, 0),
            (
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_bf16_fast_f4",
                512,
                0,
            ),
            (
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s1_f4",
                128,
                0,
            ),
            (
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s2_f4",
                256,
                0,
            ),
            ("laminar_indexer_rmsnorm_tok_k_append_f32_fast", 32, 0),
            ("laminar_compressed_indexer_q_rope_f32_fast", 32, 0),
            (
                "laminar_compressed_indexer_select_expand_topk_i32_fast",
                256,
                0,
            ),
            ("laminar_dfly_mtp_fusion_bf16_fast_bf4", 256, 0),
            ("laminar_dfly_mtp_slot_add_bf16_fast_bf4", 256, 0),
            ("laminar_dfly_build_draft_idx_i32_fast_i4", 512, 0),
            ("laminar_compressed_indexer_group_score_fast_m2_8", 128, 0),
            ("laminar_moe_router_group_topk_grouped_fast", 32, 0),
        ];
        let m4_specs: [(&str, u32, u32); 31] = [
            ("laminar_gemm_bf16_m4_16x32x64", 128, 0),
            ("laminar_gemm_bf16_m4_64x32x64", 128, 0),
            ("laminar_gemm_bf16_m4_128x64x64", 128, 0),
            ("laminar_gemm_fp8_b128_m4_16x32x64", 128, 0),
            ("laminar_gemm_fp8_b128_m4_64x32x64", 128, 0),
            ("laminar_gemm_fp8_b128_m4_128x64x64", 128, 0),
            ("laminar_gemm_fp8_b128_m4_64x32x64_db", 128, 0),
            ("laminar_gemm_fp8_b128_m4_128x32x64_db", 128, 0),
            ("laminar_gemm_fp8_b128_m4_256x32x128_db", 128, 0),
            ("laminar_gemm_fp8_b128_m4_256x32x256_db", 128, 0),
            ("laminar_gemm_fp8_b128_m4_sk8_8x16x32", 256, 0),
            ("laminar_gemm_fp8_b128_m4_sk12_8x16x32", 384, 0),
            ("laminar_gemm_fp8_b128_m4_sk8_ld64_8x16x64", 256, 0),
            ("laminar_gemm_fp8_b128_m4_sk12_8x16x64", 384, 0),
            ("laminar_bmm_strided_bf16_m4_16x32x64", 128, 0),
            ("laminar_bmm_strided_bf16_m4_64x32x64", 128, 0),
            ("laminar_bmm_strided_bf16_m4_64x64x64", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_m4", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_m4_32", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_m4_fast", 128, 0),
            ("laminar_moe_int4_g128_gu_csr_m4_prefill", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_m4", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_m4_32", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_m4_fast", 128, 0),
            ("laminar_moe_int4_g128_dn_csr_m4_prefill", 128, 0),
            ("laminar_moe_router_gemm_m4_16x32x64", 128, 0),
            ("laminar_moe_router_gemm_m4_64x32x64", 128, 0),
            ("laminar_mla_sparse_kv_share_attn_sink_m4_32h", 128, 0),
            ("laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast", 128, 0),
            (
                "laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk",
                128,
                0,
            ),
            ("laminar_compressed_indexer_group_score_m4_prefill", 128, 0),
        ];
        let mut specs =
            Vec::with_capacity(base_specs.len() + if is_metal4 { m4_specs.len() } else { 0 });
        specs.extend_from_slice(&base_specs);
        if is_metal4 {
            specs.extend_from_slice(&m4_specs);
        }
        let mut it = compile_metal_pso_batch(dev, lib, &specs, jit)?.into_iter();
        let mut next = || it.next().expect("compiled dense_moe PSO");
        let bf16_1r = next();
        let bf16_2r = next();
        let bf16_4r = next();
        let bf16_coop = next();
        let bf16_tn = [next(), next(), next(), next(), next(), next(), next()];
        let bf16_16l2r_tn = [next(), next(), next(), next(), next(), next(), next()];
        let fp8_2r = next();
        let fp8_2r_u2 = next();
        let fp8_2r_u2_256 = next();
        let fp8_alu_32l2r_256_t1 = next();
        let fp8_alu_32l1r_32_t1 = next();
        let fp8_tn = [next(), next(), next(), next(), next(), next(), next()];
        let fp8_alu_16l1r_tn = [next(), next(), next(), next(), next(), next(), next()];
        let fp8_alu_8l1r_tn = [next(), next(), next(), next(), next()];
        let fp8_alu_coop64_tn = [next(), next(), next(), next(), next()];
        let int4_fast_u4_16l = next();
        let int4_fast_u4_4l = next();
        let int4_fast_u4_coop = next();
        let int4_fast_u4_tn = [next(), next(), next(), next(), next(), next(), next()];
        let bmm_fast_m1 = next();
        let bmm_fast_2r = next();
        let bmm_128b_2r_tn = [next(), next(), next(), next(), next(), next(), next()];
        let bmm_128b_8l2r_tn = [next(), next(), next(), next(), next(), next(), next()];
        let moe_gu_fast_2r = next();
        let moe_gu_fast_u4_16l = next();
        let moe_gu_m1_fast_u4_16l = next();
        let moe_gu_m1_fast_u2_16l = next();
        let moe_dn_fast_2r = next();
        let moe_dn_per_exp = next();
        let moe_dn_combine_s16_2r_u4 = next();
        let moe_dn_combine_s16_2r_u2 = next();
        let moe_weighted_combine_bf4 = next();
        let moe_weighted_combine_4p_bf4 = next();
        let moe_gu_csr_fast = next();
        let moe_gu_csr_zspill_u4_16l = next();
        let moe_gu_csr_zspill_u2_16l = next();
        let moe_dn_csr_fast = next();
        let moe_dn_csr_zspill_u4_16l_2r = next();
        let moe_dn_csr_zspill_u2_16l_2r = next();
        let mla_fast_1q = next();
        let mla_fast_split4 = next();
        let swiglu_bf4 = next();
        let relu2_bf4 = next();
        let attn_sigmoid_gate_bf4 = next();
        let add_inplace_bf4 = next();
        let lc_argmax_part_bf4 = next();
        let lc_argmax_reduce_conf_bf4 = next();
        let router_gemm_coop = next();
        let router_gemm_tn = [next(), next(), next(), next(), next(), next(), next()];
        let router_group_topk_fast = next();
        let moe_csr_group_fast = next();
        let rmsnorm_bf4 = next();
        let ihc_fused_f4 = next();
        let idx_score_fast_f4 = next();
        let engram_fast = next();
        let idx_key_pool_rope_fast = next();
        let mla_kv_rope_prep_h1 = next();
        let mla_kv_rope_prep_h4 = next();
        let dfly_lc_embed_norm_concat_bf4 = next();
        let ihc_fused_rmsnorm = next();
        let ihc_fused_rmsnorm_s1 = next();
        let ihc_fused_rmsnorm_s2 = next();
        let rmsnorm_add_inplace_bf4 = next();
        let relu2_compact_nz = next();
        let gemv_bf16_colmajor_sparse = next();
        let gemv_int8_colmajor_sparse = next();
        let sparse_splitk_reduce_bf16 = next();
        let sparse_splitk_reduce_int8_bf16 = next();
        let moe_nvfp4_w2_combine_sparse_skip = next();
        let mla_splitk_reduce_bf16 = next();
        let argmax_f32_fast_f4 = next();
        let moe_dn_combine_fast_m1 = next();
        let ihc_fused_add_rmsnorm = next();
        let ihc_fused_add_rmsnorm_s1 = next();
        let ihc_fused_add_rmsnorm_s2 = next();
        let idx_rmsnorm_tok_k_append_fast = next();
        let idx_q_rope_fast = next();
        let idx_select_expand_topk_fast = next();
        let dfly_mtp_fusion_bf4 = next();
        let dfly_mtp_slot_add_bf4 = next();
        let dfly_build_draft_idx_i4 = next();
        let idx_score_fast_m2_8 = next();
        let router_group_topk_grouped_fast = next();
        let relu2_sparse_enabled =
            std::env::var("SIPHON_EXPERIMENTAL_RELU2_SPARSE").as_deref() == Ok("1");
        let bf16_m4_16 = is_metal4.then(&mut next);
        let bf16_m4_64 = is_metal4.then(&mut next);
        let bf16_m4_128 = is_metal4.then(&mut next);
        let fp8_m4_16 = is_metal4.then(&mut next);
        let fp8_m4_64 = is_metal4.then(&mut next);
        let fp8_m4_128 = is_metal4.then(&mut next);
        let fp8_m4_64x32x64_db = is_metal4.then(&mut next);
        let fp8_m4_128x32x64_db = is_metal4.then(&mut next);
        let fp8_m4_256x32x128_db = is_metal4.then(&mut next);
        let fp8_m4_256x32x256_db = is_metal4.then(&mut next);
        let fp8_m4_sk8_32 = is_metal4.then(&mut next);
        let fp8_m4_sk12_32 = is_metal4.then(&mut next);
        let fp8_m4_sk8_ld64_64 = is_metal4.then(&mut next);
        let fp8_m4_sk12_64 = is_metal4.then(&mut next);
        let bmm_m4_16 = is_metal4.then(&mut next);
        let bmm_m4_64 = is_metal4.then(&mut next);
        let bmm_m4_64x64 = is_metal4.then(&mut next);
        let moe_gu_csr_m4 = is_metal4.then(&mut next);
        let moe_gu_csr_m4_32 = is_metal4.then(&mut next);
        let moe_gu_csr_m4_fast = is_metal4.then(&mut next);
        let moe_gu_csr_m4_prefill = is_metal4.then(&mut next);
        let moe_dn_csr_m4 = is_metal4.then(&mut next);
        let moe_dn_csr_m4_32 = is_metal4.then(&mut next);
        let moe_dn_csr_m4_fast = is_metal4.then(&mut next);
        let moe_dn_csr_m4_prefill = is_metal4.then(&mut next);
        let router_gemm_m4_16 = is_metal4.then(&mut next);
        let router_gemm_m4_64 = is_metal4.then(&mut next);
        let mla_m4_32h = is_metal4.then(&mut next);
        let mla_m4_32h_fast = is_metal4.then(&mut next);
        let mla_m4_32h_splitk = is_metal4.then(&mut next);
        let idx_score_m4_prefill = is_metal4.then(next);
        Ok(Self {
            bf16: DenseBf16MetalPipelines {
                gemv_1r: bf16_1r,
                gemv_2r: bf16_2r,
                gemv_4r: bf16_4r,
                gemv_coop: bf16_coop,
                gemm_tn: bf16_tn,
                gemm_16l2r_tn: bf16_16l2r_tn,
                m4_16: bf16_m4_16,
                m4_64: bf16_m4_64,
                m4_128: bf16_m4_128,
            },
            fp8_2r,
            fp8_2r_u2,
            fp8_2r_u2_256,
            fp8_alu_32l2r_256_t1,
            fp8_alu_32l1r_32_t1,
            fp8_tn,
            fp8_alu_16l1r_tn,
            fp8_alu_8l1r_tn,
            fp8_alu_coop64_tn,
            fp8_m4_16,
            fp8_m4_64,
            fp8_m4_128,
            fp8_m4_64x32x64_db,
            fp8_m4_128x32x64_db,
            fp8_m4_256x32x128_db,
            fp8_m4_256x32x256_db,
            fp8_m4_sk8_32,
            fp8_m4_sk12_32,
            fp8_m4_sk8_ld64_64,
            fp8_m4_sk12_64,
            int4_fast_u4_16l,
            int4_fast_u4_4l,
            int4_fast_u4_coop,
            int4_fast_u4_tn,
            bmm_fast_m1,
            bmm_fast_2r,
            bmm_128b_2r_tn,
            bmm_128b_8l2r_tn,
            bmm_m4_16,
            bmm_m4_64,
            bmm_m4_64x64,
            moe_gu_fast_2r,
            moe_gu_fast_u4_16l,
            moe_gu_m1_fast_u4_16l,
            moe_gu_m1_fast_u2_16l,
            moe_dn_fast_2r,
            moe_dn_per_exp,
            moe_dn_combine_s16_2r_u4,
            moe_dn_combine_s16_2r_u2,
            moe_dn_combine_fast_m1,
            moe_weighted_combine_bf4,
            moe_weighted_combine_4p_bf4,
            moe_gu_csr_fast,
            moe_gu_csr_zspill_u4_16l,
            moe_gu_csr_zspill_u2_16l,
            moe_dn_csr_fast,
            moe_dn_csr_zspill_u4_16l_2r,
            moe_dn_csr_zspill_u2_16l_2r,
            moe_gu_csr_m4,
            moe_gu_csr_m4_32,
            moe_gu_csr_m4_fast,
            moe_gu_csr_m4_prefill,
            moe_dn_csr_m4,
            moe_dn_csr_m4_32,
            moe_dn_csr_m4_fast,
            moe_dn_csr_m4_prefill,
            mla_fast_1q,
            mla_fast_split4,
            mla_m4_32h,
            mla_m4_32h_fast,
            mla_m4_32h_splitk,
            mla_splitk_reduce_bf16,
            argmax_f32_fast_f4,
            swiglu_bf4,
            relu2_bf4,
            attn_sigmoid_gate_bf4,
            add_inplace_bf4,
            lc_argmax_part_bf4,
            lc_argmax_reduce_conf_bf4,
            router_gemm_coop,
            router_gemm_tn,
            router_gemm_m4_16,
            router_gemm_m4_64,
            router_group_topk_fast,
            router_group_topk_grouped_fast,
            moe_csr_group_fast,
            rmsnorm_bf4,
            ihc_fused_f4,
            idx_score_fast_f4,
            idx_score_fast_m2_8,
            idx_score_m4_prefill,
            engram_fast,
            idx_key_pool_rope_fast,
            idx_q_rope_fast,
            idx_select_expand_topk_fast,
            idx_rmsnorm_tok_k_append_fast,
            mla_kv_rope_prep_h1,
            mla_kv_rope_prep_h4,
            dfly_lc_embed_norm_concat_bf4,
            dfly_mtp_fusion_bf4,
            dfly_mtp_slot_add_bf4,
            dfly_build_draft_idx_i4,
            ihc_fused_rmsnorm,
            ihc_fused_rmsnorm_s1,
            ihc_fused_rmsnorm_s2,
            ihc_fused_add_rmsnorm,
            ihc_fused_add_rmsnorm_s1,
            ihc_fused_add_rmsnorm_s2,
            rmsnorm_add_inplace_bf4,
            relu2_compact_nz,
            gemv_bf16_colmajor_sparse,
            gemv_int8_colmajor_sparse,
            sparse_splitk_reduce_bf16,
            sparse_splitk_reduce_int8_bf16,
            moe_nvfp4_w2_combine_sparse_skip,
            relu2_sparse_enabled,
        })
    }

    /// Returns the two-stage launch plan when `M == 1` per-expert INT4-G128 down-projection +
    /// vectorized BF4 combine is eligible (avoids the serial 16-expert TG loop, lifting SLC-cold
    /// BW from ~262 GB/s to ~480–500 GB/s).
    pub(super) fn select_moe_dn_per_exp(&self, scalar_bytes: &[u8]) -> Option<MoeDnPerExpPlan<'_>> {
        let nt = read_u32(scalar_bytes, 0)?;
        let tk = read_u32(scalar_bytes, 1)?;
        let hd = read_u32(scalar_bytes, 2)?;
        let id_dim = read_u32(scalar_bytes, 3)?;
        if nt == 1 && tk >= 4 && id_dim.is_multiple_of(32) && hd.is_multiple_of(4) {
            let tmp_bytes = (tk as usize) * (hd as usize) * 2;
            return Some(MoeDnPerExpPlan {
                dn_pipe: &self.moe_dn_per_exp,
                combine_pipe: &self.moe_weighted_combine_bf4,
                dn_grid: [hd.div_ceil(16), tk, 1],
                combine_grid: [(hd / 4).div_ceil(128), 1, 1],
                tmp_bytes,
            });
        }
        None
    }

    /// Selects an optimal Metal 3.1+ / Metal 4 override for `launch_kernel`, preserving the exact
    /// canonical buffer and packed scalar ABI.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Metal 3.1+/Metal 4 shape-specialized overrides across FP8-B128, BMM, and INT4-G128 MoE"
    )]
    pub(super) fn select_kernel_override(
        &self,
        id: KernelId,
        default_grid: [u32; 3],
        scalar_bytes: &[u8],
        w_aligned16: bool,
        w_aligned8: bool,
    ) -> Option<(&MetalPipeline, [u32; 3], [u32; 3])> {
        match id {
            KernelId::GemmFp8B128Bf16 => {
                let m = read_u32(scalar_bytes, 0)?;
                let n = read_u32(scalar_bytes, 1)?;
                let k = read_u32(scalar_bytes, 2)?;
                if m == 1 && k.is_multiple_of(16) {
                    if w_aligned16 {
                        if n >= 4096 && k >= 2048 {
                            return Some((
                                &self.fp8_alu_32l2r_256_t1,
                                [n.div_ceil(16), 1, 1],
                                [256, 1, 1],
                            ));
                        }
                        if n <= 3072 {
                            return Some((&self.fp8_alu_32l1r_32_t1, [n, 1, 1], [32, 1, 1]));
                        }
                        return Some((&self.fp8_2r, [n.div_ceil(8), 1, 1], [128, 1, 1]));
                    }
                    if n >= 2048 && !(n >= 4096 && k >= 2048) {
                        return Some((&self.fp8_2r_u2_256, [n.div_ceil(16), 1, 1], [256, 1, 1]));
                    }
                    return Some((&self.fp8_2r_u2, [n.div_ceil(8), 1, 1], [128, 1, 1]));
                }
                if (2..=8).contains(&m) {
                    if w_aligned16 && k.is_multiple_of(16) {
                        if m <= 6 {
                            if (m <= 4 && n <= 1536) || n <= 1024 {
                                return Some((
                                    &self.fp8_alu_coop64_tn[(m - 2) as usize],
                                    [n, 1, 1],
                                    [64, 1, 1],
                                ));
                            }
                            if k >= 8192 && m >= 4 {
                                return Some((
                                    &self.fp8_alu_8l1r_tn[(m - 4) as usize],
                                    [n.div_ceil(16), 1, 1],
                                    [128, 1, 1],
                                ));
                            }
                            return Some((
                                &self.fp8_alu_16l1r_tn[(m - 2) as usize],
                                [n.div_ceil(8), 1, 1],
                                [128, 1, 1],
                            ));
                        }
                        // M = 7..=8: Metal 4 NA Split-K ALU when K > 1536, else zero-LUT sub-SG ALU.
                        if k > 1536 {
                            let m4_sk = if k >= 8192 {
                                self.fp8_m4_sk8_ld64_64.as_ref().map(|p| (p, 256u32))
                            } else if n <= 1024 {
                                self.fp8_m4_sk12_64.as_ref().map(|p| (p, 384u32))
                            } else if n <= 2048 {
                                self.fp8_m4_sk12_32.as_ref().map(|p| (p, 384u32))
                            } else {
                                self.fp8_m4_sk8_32.as_ref().map(|p| (p, 256u32))
                            };
                            if let Some((p, tg)) = m4_sk {
                                return Some((p, [n.div_ceil(16), m.div_ceil(8), 1], [tg, 1, 1]));
                            }
                        }
                        if k >= 8192 {
                            return Some((
                                &self.fp8_alu_8l1r_tn[(m - 4) as usize],
                                [n.div_ceil(16), 1, 1],
                                [128, 1, 1],
                            ));
                        }
                        return Some((
                            &self.fp8_alu_16l1r_tn[(m - 2) as usize],
                            [n.div_ceil(8), 1, 1],
                            [128, 1, 1],
                        ));
                    }
                    if k.is_multiple_of(4) {
                        return Some((
                            &self.fp8_tn[(m - 2) as usize],
                            [n.div_ceil(8), 1, 1],
                            [128, 1, 1],
                        ));
                    }
                }
                if m >= 9 && k.is_multiple_of(64) {
                    if m >= 49 {
                        let m4_db = if m >= 448 && n >= 2048 && k >= 8192 {
                            self.fp8_m4_256x32x256_db.as_ref().map(|p| (p, 256u32))
                        } else if m >= 448 && n >= 4096 && k >= 2048 {
                            self.fp8_m4_256x32x128_db.as_ref().map(|p| (p, 256u32))
                        } else if (m >= 128 && n >= 2048) || m >= 320 {
                            self.fp8_m4_128x32x64_db.as_ref().map(|p| (p, 128u32))
                        } else {
                            self.fp8_m4_64x32x64_db.as_ref().map(|p| (p, 64u32))
                        };
                        if let Some((p, bm)) = m4_db {
                            return Some((p, [n.div_ceil(32), m.div_ceil(bm), 1], [128, 1, 1]));
                        }
                    }
                    if m <= 32
                        && let Some(ref p) = self.fp8_m4_16
                    {
                        return Some((p, [n.div_ceil(32), m.div_ceil(16), 1], [128, 1, 1]));
                    }
                    if m <= 128
                        && let Some(ref p) = self.fp8_m4_64
                    {
                        return Some((p, [n.div_ceil(32), m.div_ceil(64), 1], [128, 1, 1]));
                    }
                    if let Some(ref p) = self.fp8_m4_128 {
                        return Some((p, [n.div_ceil(64), m.div_ceil(128), 1], [128, 1, 1]));
                    }
                }
                None
            }
            KernelId::GemmInt4G128Bf16 => {
                let m = read_u32(scalar_bytes, 0)?;
                let n = read_u32(scalar_bytes, 1)?;
                let k = read_u32(scalar_bytes, 2)?;
                if w_aligned16 && k.is_multiple_of(32) {
                    if m == 1 {
                        if k <= 256 {
                            return Some((
                                &self.int4_fast_u4_4l,
                                [n.div_ceil(32), 1, 1],
                                [128, 1, 1],
                            ));
                        }
                        if n <= 512 && k >= 1024 {
                            return Some((&self.int4_fast_u4_coop, [n, 1, 1], [128, 1, 1]));
                        }
                        return Some((&self.int4_fast_u4_16l, [n.div_ceil(8), 1, 1], [128, 1, 1]));
                    }
                    if (2..=8).contains(&m) {
                        return Some((
                            &self.int4_fast_u4_tn[(m - 2) as usize],
                            [n.div_ceil(8), 1, 1],
                            [128, 1, 1],
                        ));
                    }
                }
                None
            }
            KernelId::BmmStridedBf16 => {
                let m = read_u32(scalar_bytes, 0)?;
                let h = read_u32(scalar_bytes, 1)?;
                let n = read_u32(scalar_bytes, 2)?;
                let k = read_u32(scalar_bytes, 3)?;
                if m == 1 && k.is_multiple_of(8) {
                    return Some((&self.bmm_fast_m1, [n.div_ceil(8), h, 1], [128, 1, 1]));
                }
                if (2..=8).contains(&m) {
                    if k.is_multiple_of(8) {
                        if !(k / 8).is_multiple_of(16) || (k <= 256 && n >= 256) {
                            return Some((
                                &self.bmm_128b_8l2r_tn[(m - 2) as usize],
                                [n.div_ceil(32), h, 1],
                                [128, 1, 1],
                            ));
                        }
                        return Some((
                            &self.bmm_128b_2r_tn[(m - 2) as usize],
                            [n.div_ceil(16), h, 1],
                            [128, 1, 1],
                        ));
                    }
                    if k.is_multiple_of(4) {
                        return Some((&self.bmm_fast_2r, [n.div_ceil(8), h, 1], [128, 1, 1]));
                    }
                }
                if m >= 9 && k.is_multiple_of(64) {
                    if m <= 32
                        && let Some(ref p) = self.bmm_m4_16
                    {
                        return Some((p, [n.div_ceil(32), h, m.div_ceil(16)], [128, 1, 1]));
                    }
                    if m >= 64
                        && n >= 64
                        && let Some(ref p) = self.bmm_m4_64x64
                    {
                        return Some((p, [n.div_ceil(64), h, m.div_ceil(64)], [128, 1, 1]));
                    }
                    if let Some(ref p) = self.bmm_m4_64 {
                        return Some((p, [n.div_ceil(32), h, m.div_ceil(64)], [128, 1, 1]));
                    }
                }
                None
            }
            KernelId::MoeInt4G128GateUpSwigluBf16 => {
                let nt = read_u32(scalar_bytes, 0)?;
                let tk = read_u32(scalar_bytes, 1)?;
                let hd = read_u32(scalar_bytes, 2)?;
                let id_dim = read_u32(scalar_bytes, 3)?;
                if hd.is_multiple_of(32) {
                    if w_aligned16 {
                        return Some((
                            &self.moe_gu_m1_fast_u4_16l,
                            [id_dim.div_ceil(8), tk, nt],
                            [128, 1, 1],
                        ));
                    }
                    if w_aligned8 {
                        return Some((
                            &self.moe_gu_m1_fast_u2_16l,
                            [id_dim.div_ceil(8), tk, nt],
                            [128, 1, 1],
                        ));
                    }
                    return Some((
                        &self.moe_gu_fast_u4_16l,
                        [id_dim.div_ceil(8), tk, nt],
                        [128, 1, 1],
                    ));
                }
                if hd.is_multiple_of(16) {
                    return Some((
                        &self.moe_gu_fast_2r,
                        [id_dim.div_ceil(8), tk, nt],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::MoeInt4G128DownCombineBf16 => {
                let nt = read_u32(scalar_bytes, 0)?;
                let tk = read_u32(scalar_bytes, 1)?;
                let hd = read_u32(scalar_bytes, 2)?;
                let id_dim = read_u32(scalar_bytes, 3)?;
                if nt == 1 && id_dim.is_multiple_of(32) {
                    if tk >= 12 {
                        if w_aligned16 {
                            return Some((
                                &self.moe_dn_combine_s16_2r_u4,
                                [hd.div_ceil(2), nt, 1],
                                [256, 1, 1],
                            ));
                        }
                        if w_aligned8 {
                            return Some((
                                &self.moe_dn_combine_s16_2r_u2,
                                [hd.div_ceil(2), nt, 1],
                                [256, 1, 1],
                            ));
                        }
                    } else if tk >= 4 {
                        return Some((
                            &self.moe_dn_combine_fast_m1,
                            [hd.div_ceil(2), nt, 1],
                            [256, 1, 1],
                        ));
                    }
                }
                if id_dim.is_multiple_of(16) {
                    return Some((&self.moe_dn_fast_2r, [hd.div_ceil(8), nt, 1], [128, 1, 1]));
                }
                None
            }
            KernelId::MoeInt4G128GateUpSwigluCsrBf16 => {
                let nt = read_u32(scalar_bytes, 0)?;
                let hd = read_u32(scalar_bytes, 2)?;
                let id_dim = read_u32(scalar_bytes, 3)?;
                if nt >= 768
                    && hd.is_multiple_of(8)
                    && let Some(ref p) = self.moe_gu_csr_m4_prefill
                {
                    return Some((p, [id_dim.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                }
                if nt >= 64
                    && hd.is_multiple_of(8)
                    && let Some(ref p) = self.moe_gu_csr_m4_fast
                {
                    return Some((p, [id_dim.div_ceil(16), default_grid[1], 1], [128, 1, 1]));
                }
                if nt >= 128 && hd.is_multiple_of(64) {
                    if nt >= 768
                        && let Some(ref p) = self.moe_gu_csr_m4_32
                    {
                        return Some((p, [id_dim.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                    }
                    if let Some(ref p) = self.moe_gu_csr_m4 {
                        return Some((p, [id_dim.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                    }
                }
                if w_aligned16 && hd.is_multiple_of(32) {
                    return Some((
                        &self.moe_gu_csr_zspill_u4_16l,
                        [id_dim.div_ceil(8), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                if w_aligned8 && hd.is_multiple_of(32) {
                    return Some((
                        &self.moe_gu_csr_zspill_u2_16l,
                        [id_dim.div_ceil(8), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                if hd.is_multiple_of(16) {
                    return Some((
                        &self.moe_gu_csr_fast,
                        [id_dim.div_ceil(8), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::MoeInt4G128DownCsrBf16 => {
                let nt = read_u32(scalar_bytes, 0)?;
                let hd = read_u32(scalar_bytes, 2)?;
                let id_dim = read_u32(scalar_bytes, 3)?;
                if nt >= 768
                    && id_dim.is_multiple_of(8)
                    && let Some(ref p) = self.moe_dn_csr_m4_prefill
                {
                    return Some((p, [hd.div_ceil(64), default_grid[1], 1], [128, 1, 1]));
                }
                if nt >= 64
                    && id_dim.is_multiple_of(8)
                    && let Some(ref p) = self.moe_dn_csr_m4_fast
                {
                    return Some((p, [hd.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                }
                if nt >= 128 && id_dim.is_multiple_of(64) {
                    if nt >= 768
                        && let Some(ref p) = self.moe_dn_csr_m4_32
                    {
                        return Some((p, [hd.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                    }
                    if let Some(ref p) = self.moe_dn_csr_m4 {
                        return Some((p, [hd.div_ceil(32), default_grid[1], 1], [128, 1, 1]));
                    }
                }
                if w_aligned16 && id_dim.is_multiple_of(32) {
                    return Some((
                        &self.moe_dn_csr_zspill_u4_16l_2r,
                        [hd.div_ceil(16), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                if w_aligned8 && id_dim.is_multiple_of(32) {
                    return Some((
                        &self.moe_dn_csr_zspill_u2_16l_2r,
                        [hd.div_ceil(16), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                if id_dim.is_multiple_of(16) {
                    return Some((
                        &self.moe_dn_csr_fast,
                        [hd.div_ceil(8), default_grid[1], 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::MlaSparseKvShareAttnSinkBf16 => {
                let n_tokens = read_u32(scalar_bytes, 0)?;
                let n_heads = read_u32(scalar_bytes, 1)?;
                let qk_dim = read_u32(scalar_bytes, 2)?;
                let v_dim = read_u32(scalar_bytes, 3)?;
                let topk = read_u32(scalar_bytes, 5)?;
                if qk_dim == 576 && v_dim == 512 {
                    if n_tokens >= 16
                        && n_heads.is_multiple_of(32)
                        && let Some(ref p) = self.mla_m4_32h_fast
                    {
                        return Some((p, [n_heads / 32, n_tokens, 1], [128, 1, 1]));
                    }
                    if n_tokens >= 16
                        && n_heads.is_multiple_of(32)
                        && let Some(ref p) = self.mla_m4_32h
                    {
                        return Some((p, [n_heads / 32, n_tokens, 1], [128, 1, 1]));
                    }
                    if n_tokens <= 8 && topk >= 32 {
                        return Some((&self.mla_fast_split4, [n_heads, n_tokens, 1], [128, 1, 1]));
                    }
                    return Some((
                        &self.mla_fast_1q,
                        [n_heads.div_ceil(4), n_tokens, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::CompressedIndexerGroupScoreF32 => {
                let n_queries = read_u32(scalar_bytes, 0)?;
                let n_groups = read_u32(scalar_bytes, 1)?;
                let head_dim = read_u32(scalar_bytes, 3)?;
                if head_dim == 128 && n_queries > 0 && n_groups > 0 {
                    if n_queries >= 8
                        && let Some(ref p) = self.idx_score_m4_prefill
                    {
                        return Some((
                            p,
                            [n_groups.div_ceil(32), n_queries.div_ceil(16), 1],
                            [128, 1, 1],
                        ));
                    }
                    if (2..=8).contains(&n_queries) {
                        return Some((
                            &self.idx_score_fast_m2_8,
                            [n_groups.div_ceil(2), 1, 1],
                            [128, 1, 1],
                        ));
                    }
                    return Some((
                        &self.idx_score_fast_f4,
                        [n_groups.div_ceil(4), n_queries, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::CompressedIndexerQRopeF32 => {
                let n_queries = read_u32(scalar_bytes, 0)?;
                let n_heads = read_u32(scalar_bytes, 1)?;
                let head_dim = read_u32(scalar_bytes, 2)?;
                let rope_dim = read_u32(scalar_bytes, 4)?;
                if n_queries > 0 && n_heads > 0 && head_dim == 128 && rope_dim.is_multiple_of(2) {
                    return Some((&self.idx_q_rope_fast, [n_heads, n_queries, 1], [32, 1, 1]));
                }
                None
            }
            KernelId::CompressedIndexerSelectTopkI32 => {
                let n_queries = read_u32(scalar_bytes, 0)?;
                if n_queries > 0 {
                    return Some((
                        &self.idx_select_expand_topk_fast,
                        [n_queries, 1, 1],
                        [256, 1, 1],
                    ));
                }
                None
            }
            KernelId::MoeRouterGemmBf16F32 => {
                let m = read_u32(scalar_bytes, 0)?;
                let n = read_u32(scalar_bytes, 1)?;
                let k = read_u32(scalar_bytes, 2)?;
                if m == 1 && k.is_multiple_of(8) {
                    return Some((&self.router_gemm_coop, [n, 1, 1], [128, 1, 1]));
                }
                if (2..=8).contains(&m) && k.is_multiple_of(4) {
                    return Some((
                        &self.router_gemm_tn[(m - 2) as usize],
                        [n.div_ceil(8), 1, 1],
                        [128, 1, 1],
                    ));
                }
                if m >= 9 && k.is_multiple_of(64) {
                    if m <= 32
                        && let Some(ref p) = self.router_gemm_m4_16
                    {
                        return Some((p, [n.div_ceil(32), m.div_ceil(16), 1], [128, 1, 1]));
                    }
                    if let Some(ref p) = self.router_gemm_m4_64 {
                        return Some((p, [n.div_ceil(32), m.div_ceil(64), 1], [128, 1, 1]));
                    }
                }
                None
            }
            KernelId::MoeRouterGroupTopk => {
                let n_tokens = read_u32(scalar_bytes, 0)?;
                let num_experts = read_u32(scalar_bytes, 1)?;
                let top_k = read_u32(scalar_bytes, 2)?;
                let n_group = read_u32(scalar_bytes, 3)?;
                if num_experts <= 512 && top_k <= 32 {
                    if n_group <= 1 {
                        return Some((&self.router_group_topk_fast, [n_tokens, 1, 1], [32, 1, 1]));
                    }
                    if n_group <= 64 {
                        return Some((
                            &self.router_group_topk_grouped_fast,
                            [n_tokens, 1, 1],
                            [32, 1, 1],
                        ));
                    }
                }
                None
            }
            KernelId::MoeCsrGroupU32 => {
                let num_experts = read_u32(scalar_bytes, 1)?;
                if num_experts <= 512 {
                    return Some((&self.moe_csr_group_fast, [1, 1, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::RmsNormBf16 => {
                let dim = read_u32(scalar_bytes, 1)?;
                let rows = read_u32(scalar_bytes, 2)?;
                if dim.is_multiple_of(4) {
                    return Some((&self.rmsnorm_bf4, [rows, 1, 1], [128, 1, 1]));
                }
                None
            }
            KernelId::IhcPostInjectPreMixBf16 => {
                let n_tokens = read_u32(scalar_bytes, 0)?;
                let num_streams = read_u32(scalar_bytes, 1)?;
                let dim = read_u32(scalar_bytes, 2)?;
                if num_streams == 4 && dim.is_multiple_of(4) {
                    return Some((&self.ihc_fused_f4, [n_tokens, 1, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::SwigluBf16 => {
                let n_elems = read_u32(scalar_bytes, 0)?;
                if n_elems > 0 && n_elems.is_multiple_of(4) {
                    return Some((
                        &self.swiglu_bf4,
                        [(n_elems >> 2).div_ceil(128), 1, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::Relu2Bf16 => {
                let n_elems = read_u32(scalar_bytes, 0)?;
                if n_elems > 0 && n_elems.is_multiple_of(4) {
                    return Some((
                        &self.relu2_bf4,
                        [(n_elems >> 2).div_ceil(128), 1, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::AttnSigmoidGateBf16 => {
                let n_elems = read_u32(scalar_bytes, 0)?;
                if n_elems > 0 && n_elems.is_multiple_of(4) {
                    return Some((
                        &self.attn_sigmoid_gate_bf4,
                        [(n_elems >> 2).div_ceil(128), 1, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::MoeWeightedCombineBf16 => {
                let nt = read_u32(scalar_bytes, 0)?;
                let hd = read_u32(scalar_bytes, 2)?;
                if nt > 0 && hd > 0 && hd.is_multiple_of(4) {
                    return Some((
                        &self.moe_weighted_combine_4p_bf4,
                        [(hd >> 2).div_ceil(128), nt, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::MoeNvfp4W2Combine => {
                if self.relu2_sparse_enabled {
                    let nt = read_u32(scalar_bytes, 0)?;
                    let ld = read_u32(scalar_bytes, 2)?;
                    let hd = read_u32(scalar_bytes, 3)?;
                    if nt > 0 && ld > 0 && hd.is_multiple_of(16) {
                        return Some((
                            &self.moe_nvfp4_w2_combine_sparse_skip,
                            [ld.div_ceil(8), nt, 1],
                            [128, 1, 1],
                        ));
                    }
                }
                None
            }
            KernelId::AddInplaceBf16 => {
                let n_elems = read_u32(scalar_bytes, 0)?;
                if n_elems > 0 && n_elems.is_multiple_of(4) {
                    return Some((
                        &self.add_inplace_bf4,
                        [(n_elems >> 2).div_ceil(128), 1, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::EngramGatedResidualBf16 => {
                let n_toks = read_u32(scalar_bytes, 0)?;
                let hc_mult = read_u32(scalar_bytes, 1)?;
                let hidden = read_u32(scalar_bytes, 2)?;
                if n_toks > 0 && hc_mult > 0 && hidden > 0 && hidden.is_multiple_of(4) {
                    return Some((&self.engram_fast, [n_toks, hc_mult, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::CompressedIndexerKeyPoolRopeF32 => {
                let n_groups = read_u32(scalar_bytes, 0)?;
                let group_size = read_u32(scalar_bytes, 1)?;
                let head_dim = read_u32(scalar_bytes, 2)?;
                let rope_dim = read_u32(scalar_bytes, 4)?;
                if n_groups > 0 && group_size > 0 && head_dim == 128 && rope_dim.is_multiple_of(2) {
                    return Some((&self.idx_key_pool_rope_fast, [n_groups, 1, 1], [512, 1, 1]));
                }
                None
            }
            KernelId::MlaKvRopePrepBf16 => {
                let n_toks = read_u32(scalar_bytes, 0)?;
                let n_q = read_u32(scalar_bytes, 1)?;
                let kv_lora = read_u32(scalar_bytes, 2)?;
                let nope_dim = read_u32(scalar_bytes, 3)?;
                let rope_dim = read_u32(scalar_bytes, 4)?;
                if n_toks > 0
                    && kv_lora > 0
                    && kv_lora.is_multiple_of(4)
                    && nope_dim.is_multiple_of(2)
                    && rope_dim.is_multiple_of(2)
                {
                    if n_toks >= 16 {
                        return Some((
                            &self.mla_kv_rope_prep_h4,
                            [n_q.div_ceil(16) + 1, n_toks, 1],
                            [128, 1, 1],
                        ));
                    }
                    return Some((
                        &self.mla_kv_rope_prep_h1,
                        [n_q.div_ceil(4) + 1, n_toks, 1],
                        [128, 1, 1],
                    ));
                }
                None
            }
            KernelId::DflyLcEmbedNormConcatBf16 => {
                let hidden = read_u32(scalar_bytes, 2)?;
                if hidden > 0 && hidden.is_multiple_of(4) {
                    return Some((&self.dfly_lc_embed_norm_concat_bf4, [1, 1, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::DflyMtpFusionBf16 => {
                let n_rows = read_u32(scalar_bytes, 0)?;
                let hidden = read_u32(scalar_bytes, 1)?;
                if n_rows > 0 && hidden > 0 && hidden.is_multiple_of(4) {
                    return Some((&self.dfly_mtp_fusion_bf4, [n_rows, 1, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::DflyMtpSlotAddBf16 => {
                let n_slots = read_u32(scalar_bytes, 0)?;
                let hidden = read_u32(scalar_bytes, 1)?;
                if n_slots > 0 && hidden > 0 && hidden.is_multiple_of(4) {
                    return Some((&self.dfly_mtp_slot_add_bf4, [n_slots, 1, 1], [256, 1, 1]));
                }
                None
            }
            KernelId::DflyBuildDraftIdxI32 => {
                let block_size = read_u32(scalar_bytes, 0)?;
                if block_size > 0 {
                    return Some((
                        &self.dfly_build_draft_idx_i4,
                        [block_size, 1, 1],
                        [512, 1, 1],
                    ));
                }
                None
            }
            KernelId::ArgmaxF32 => {
                let n_rows = read_u32(scalar_bytes, 0)?;
                if n_rows > 0 {
                    return Some((&self.argmax_f32_fast_f4, [n_rows, 1, 1], [1024, 1, 1]));
                }
                None
            }
            _ => None,
        }
    }

    /// Selects the 2-stage Apple10 Metal 4 Split-KV multi-head shared-KV sparse MLA decode plan
    /// (`M = 1..=8`, `n_heads % 32 == 0`, `qk_dim == 576`, `v_dim == 512`, `topk >= 256`),
    /// sharing one KV load across all 32 heads per TG (3.5x-7.0x faster at 4K-16K context).
    #[must_use]
    pub(super) fn select_mla_splitk<'a>(
        &'a self,
        scalar_bytes: &[u8],
    ) -> Option<MlaSplitKPlan<'a>> {
        let split_pipe = self.mla_m4_32h_splitk.as_ref()?;
        if scalar_bytes.len() < 36 {
            return None;
        }
        let n_tokens = read_u32(scalar_bytes, 0)?;
        let n_heads = read_u32(scalar_bytes, 1)?;
        let qk_dim = read_u32(scalar_bytes, 2)?;
        let v_dim = read_u32(scalar_bytes, 3)?;
        let topk = read_u32(scalar_bytes, 5)?;
        if !(1..=8).contains(&n_tokens)
            || n_heads == 0
            || !n_heads.is_multiple_of(32)
            || qk_dim != 576
            || v_dim != 512
            || topk < 256
        {
            return None;
        }
        let max_splits = topk.div_ceil(64).max(1);
        let target_splits = if n_tokens <= 2 || (n_tokens <= 4 && n_heads == 32) {
            32
        } else if n_heads == 32 || n_tokens <= 4 {
            16
        } else {
            8
        };
        let n_splits = target_splits.min(max_splits);
        let nh_nt_ns = (n_splits as usize) * (n_tokens as usize) * (n_heads as usize);
        Some(MlaSplitKPlan {
            split_pipe,
            reduce_pipe: &self.mla_splitk_reduce_bf16,
            n_tokens,
            n_heads,
            n_splits,
            part_o_bytes: nh_nt_ns * 512 * size_of::<f32>(),
            part_ml_bytes: nh_nt_ns * 2 * size_of::<f32>(),
        })
    }

    /// Selects the 2-stage parallel 64-TG DFly2.1 LC add + argmax + confidence head plan when
    /// `vocab`, `h_dim`, and `lc_rank` are 4-aligned.
    #[must_use]
    pub(super) fn select_dfly_lc_argmax<'a>(
        &'a self,
        scalar_bytes: &[u8],
    ) -> Option<DflyLcArgmaxPlan<'a>> {
        let vocab = read_u32(scalar_bytes, 0)?;
        let h_dim = read_u32(scalar_bytes, 1)?;
        let lc_rank = read_u32(scalar_bytes, 2)?;
        if vocab >= 256
            && vocab.is_multiple_of(4)
            && h_dim.is_multiple_of(4)
            && lc_rank.is_multiple_of(4)
        {
            Some(DflyLcArgmaxPlan {
                part_pipe: &self.lc_argmax_part_bf4,
                reduce_pipe: &self.lc_argmax_reduce_conf_bf4,
            })
        } else {
            None
        }
    }
}
