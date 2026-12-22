//! Thin Metal dispatch wrappers for canonical Laminar FP8-B32-UE8M0, rowwise INT8, BF16-scaled,
//! and Split-K mHC projection kernels emitted into the primary `Dsv41MetalKernels` Metal library.

use anyhow::Result;
use siphon_kernels::{
    LaminarBf16GemmScaleFastParams, LaminarBf16GemmScaleM4Params, LaminarFp8GateUp2rH4Params,
    LaminarFp8GateUpM4Params, LaminarFp8Gemm4rH4Params, LaminarFp8Gemm4rH4RopeParams,
    LaminarFp8GemmM4Params, LaminarFp8GemmM4RopeParams, LaminarGroupedFp8M4Params,
    LaminarGroupedFp84rH4Params, LaminarInt8RowwiseAddBaseParams, LaminarInt8RowwiseM4Params,
    LaminarMhcProjM4Params,
};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

/// Minimum token batch size at which Metal 4 Neural Accelerator FP8 GEMMs replace scalar `t8`.
const FP8_M4_MIN_M: usize = 12;

fn build_t1_to_t8(
    dev: &MetalDevice,
    lib: &MetalLibrary,
    base: &str,
    imm_mask: u32,
) -> Result<[MetalPipeline; 8]> {
    Ok([
        dev.create_pipeline_with_opts(lib, &format!("{base}_t1"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t2"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t3"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t4"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t5"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t6"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t7"), true, 128, imm_mask, &[])?,
        dev.create_pipeline_with_opts(lib, &format!("{base}_t8"), true, 128, imm_mask, &[])?,
    ])
}

pub(super) struct Dsv41MetalFp8Fast {
    gemm_2r_bf16: [MetalPipeline; 8],
    gemm_2r_rope_bf16: [MetalPipeline; 8],
    grouped_2r_bf16: [MetalPipeline; 8],
    gate_up_swiglu_lut_bf16: [MetalPipeline; 8],
    gemm_m4_64x32: Option<MetalPipeline>,
    gemm_m4_64x32_rope: Option<MetalPipeline>,
    gemm_m4_128x64: Option<MetalPipeline>,
    grouped_m4_64x32: Option<MetalPipeline>,
    grouped_m4_128x64: Option<MetalPipeline>,
    gate_up_m4_64x32: Option<MetalPipeline>,
    gate_up_m4_128x64: Option<MetalPipeline>,
    gemv_int8_rowwise_t8_f32: [MetalPipeline; 8],
    gemm_int8_rowwise_m4_64x32: Option<MetalPipeline>,
    gemv_int8_rowwise_add_base_f32: MetalPipeline,
    bf16_gemm_f32_scale_fast: [MetalPipeline; 8],
    bf16_gemm_f32_scale_m4_64x32: Option<MetalPipeline>,
    mhc_proj_m4_64x32: Option<MetalPipeline>,
    mhc_row_sumsq_bf16: Option<MetalPipeline>,
}

impl Dsv41MetalFp8Fast {
    pub(super) fn from_library(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        const LINEAR_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);
        const ROPE_IMM: u32 =
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7);
        const GATE_UP_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6);
        const INT8_ADD_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5);
        const BF16_SCALE_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 3);

        let is_m4 = lib.is_metal4();
        let opt_m4 = |name: &str, max_tg: u32, imm: u32| -> Result<Option<MetalPipeline>> {
            if is_m4 {
                Ok(Some(dev.create_pipeline_with_opts(
                    lib,
                    name,
                    true,
                    max_tg,
                    imm,
                    &[],
                )?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gemm_2r_bf16: build_t1_to_t8(dev, lib, "laminar_fp8_b32_gemm_4r_h4_bf16", LINEAR_IMM)?,
            gemm_2r_rope_bf16: build_t1_to_t8(
                dev,
                lib,
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16",
                ROPE_IMM,
            )?,
            grouped_2r_bf16: build_t1_to_t8(
                dev,
                lib,
                "laminar_grouped_fp8_4r_h4_bf16",
                LINEAR_IMM,
            )?,
            gate_up_swiglu_lut_bf16: build_t1_to_t8(
                dev,
                lib,
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16",
                GATE_UP_IMM,
            )?,
            gemm_m4_64x32: opt_m4("laminar_fp8_b32_gemm_m4_64x32x64", 128, LINEAR_IMM)?,
            gemm_m4_64x32_rope: opt_m4("laminar_fp8_b32_gemm_m4_64x32x64_rope", 128, ROPE_IMM)?,
            gemm_m4_128x64: opt_m4("laminar_fp8_b32_gemm_m4_128x64x64", 128, LINEAR_IMM)?,
            grouped_m4_64x32: opt_m4("laminar_grouped_fp8_b32_m4_64x32x64", 128, LINEAR_IMM)?,
            grouped_m4_128x64: opt_m4("laminar_grouped_fp8_b32_m4_128x64x64", 128, LINEAR_IMM)?,
            gate_up_m4_64x32: opt_m4(
                "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
                128,
                GATE_UP_IMM,
            )?,
            gate_up_m4_128x64: opt_m4(
                "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
                128,
                GATE_UP_IMM,
            )?,
            gemv_int8_rowwise_t8_f32: build_t1_to_t8(
                dev,
                lib,
                "laminar_gemv_int8_rowwise_t8_f32",
                LINEAR_IMM,
            )?,
            gemm_int8_rowwise_m4_64x32: opt_m4(
                "laminar_gemm_int8_rowwise_m4_64x32x64",
                128,
                LINEAR_IMM,
            )?,
            gemv_int8_rowwise_add_base_f32: dev.create_pipeline_with_opts(
                lib,
                "laminar_gemv_int8_rowwise_add_base_f32",
                true,
                128,
                INT8_ADD_IMM,
                &[],
            )?,
            bf16_gemm_f32_scale_fast: build_t1_to_t8(
                dev,
                lib,
                "laminar_bf16_gemm_f32_scale_fast",
                BF16_SCALE_IMM,
            )?,
            bf16_gemm_f32_scale_m4_64x32: opt_m4(
                "laminar_bf16_gemm_f32_scale_m4_64x32x64",
                128,
                BF16_SCALE_IMM,
            )?,
            mhc_proj_m4_64x32: opt_m4("laminar_mhc_proj_m4_64x32x64", 0, 0)?,
            mhc_row_sumsq_bf16: opt_m4("laminar_mhc_row_sumsq_bf16", 0, 0)?,
        })
    }

    pub(super) const fn has_mhc_proj_m4(&self) -> bool {
        self.mhc_proj_m4_64x32.is_some() && self.mhc_row_sumsq_bf16.is_some()
    }

    /// Fused `wq_b` FP8 GEMM + interleaved partial forward `RoPE` (`m < 192` uses fused `t1..t8`
    /// or Metal 4 `64x32x64_rope`, returning `true`; `m >= 192` returns `false` so caller uses
    /// `128x64` M4 + standalone `rope_q`).
    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused FP8 GEMM + partial RoPE ABI"
    )]
    pub(super) fn try_gemm_2r_bf16_rope(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        head_dim: usize,
        rope_dim: usize,
    ) -> bool {
        if m == 0
            || n == 0
            || m >= 192
            || !head_dim.is_multiple_of(32)
            || !rope_dim.is_multiple_of(2)
        {
            return false;
        }
        if ((m >= FP8_M4_MIN_M && n >= 4096) || m >= 48)
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.gemm_m4_64x32_rope
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, scale, y, cos_tbl, sin_tbl, pos_ids],
                Some(&LaminarFp8GemmM4RopeParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    s_stride: s_stride as u32,
                    head_dim: head_dim as u32,
                    rope_dim: rope_dim as u32,
                }),
            );
            return true;
        }
        if !k.is_multiple_of(128) {
            return false;
        }
        let mut t = 0usize;
        while t < m {
            let chunk = (m - t).min(8);
            let n_tiles = if chunk == 8 { (m - t) / 8 } else { 1 };
            let rows = n_tiles * chunk;
            let x_off = x.1 + (t * k * size_of::<u16>()) as u64;
            let y_off = y.1 + (t * n * size_of::<u16>()) as u64;
            let p_off = pos_ids.1 + (t * size_of::<u32>()) as u64;
            cmd.dispatch(
                &self.gemm_2r_rope_bf16[chunk - 1],
                ((n as u32).div_ceil(16), n_tiles as u32, 1),
                (128, 1, 1),
                &[
                    (x.0, x_off),
                    w,
                    scale,
                    (y.0, y_off),
                    cos_tbl,
                    sin_tbl,
                    (pos_ids.0, p_off),
                ],
                Some(&LaminarFp8Gemm4rH4RopeParams {
                    n: n as u32,
                    k: k as u32,
                    s_stride: s_stride as u32,
                    head_dim: head_dim as u32,
                    rope_dim: rope_dim as u32,
                }),
            );
            t += rows;
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "4-row-per-SG / M4 FP8 GEMM params"
    )]
    pub(super) fn gemm_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        add_inplace: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if ((m >= FP8_M4_MIN_M && n >= 4096) || m >= 48) && k.is_multiple_of(64) {
            let m4_cfg = if m >= 512 {
                self.gemm_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.gemm_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
                    (128, 1, 1),
                    &[x, w, scale, y],
                    Some(&LaminarFp8GemmM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        s_stride: s_stride as u32,
                        add_inplace: u32::from(add_inplace),
                    }),
                );
                return;
            }
        }
        let params = LaminarFp8Gemm4rH4Params {
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            add_inplace: u32::from(add_inplace),
        };
        let gx = (n as u32).div_ceil(16);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gemm_2r_bf16[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w, scale, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gemm_2r_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w, scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "4-row-per-SG / M4 grouped FP8 params"
    )]
    pub(super) fn grouped_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        s_stride: usize,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        if m >= FP8_M4_MIN_M && group_in.is_multiple_of(64) {
            let m4_cfg = if m >= 512 {
                self.grouped_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.grouped_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    (
                        (o_rank as u32).div_ceil(bn),
                        (m as u32).div_ceil(bm),
                        o_groups as u32,
                    ),
                    (128, 1, 1),
                    &[x, w, scale, y],
                    Some(&LaminarGroupedFp8M4Params {
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        s_stride: s_stride as u32,
                    }),
                );
                return;
            }
        }
        let params = LaminarGroupedFp84rH4Params {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            s_stride: s_stride as u32,
        };
        let gx = (o_rank as u32).div_ceil(16);
        let gz = o_groups as u32;
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.grouped_2r_bf16[7],
                (gx, full_tiles as u32, gz),
                (128, 1, 1),
                &[x, w, scale, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (
                x.0,
                x.1 + (row_off * o_groups * group_in * size_of::<u16>()) as u64,
            );
            let y_rem = (
                y.0,
                y.1 + (row_off * o_groups * o_rank * size_of::<u16>()) as u64,
            );
            cmd.dispatch(
                &self.grouped_2r_bf16[rem - 1],
                (gx, 1, gz),
                (128, 1, 1),
                &[x_rem, w, scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "LUT FP8 gate+up+swiglu params"
    )]
    pub(super) fn gate_up_swiglu_lut_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w1: (&MetalBuffer, u64),
        s1: (&MetalBuffer, u64),
        w3: (&MetalBuffer, u64),
        s3: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        limit: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        if m >= 24 && k.is_multiple_of(64) {
            let m4_cfg = if m >= 512 {
                self.gate_up_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.gate_up_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
                    (128, 1, 1),
                    &[x, w1, s1, w3, s3, y],
                    Some(&LaminarFp8GateUpM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        s_stride: s_stride as u32,
                        limit: eff_limit,
                    }),
                );
                return;
            }
        }
        let params = LaminarFp8GateUp2rH4Params {
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            limit: eff_limit,
        };
        let gx = (n as u32).div_ceil(8);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gate_up_swiglu_lut_bf16[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w1, s1, w3, s3, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gate_up_swiglu_lut_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w1, s1, w3, s3, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "T_TILE=8 rowwise INT8 GEMM params"
    )]
    pub(super) fn gemv_int8_rowwise_t8_f32(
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
        if m == 0 || n == 0 {
            return;
        }
        if m >= FP8_M4_MIN_M
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.gemm_int8_rowwise_m4_64x32
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w_q, w_scale, y_f32],
                Some(&LaminarInt8RowwiseM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                }),
            );
            return;
        }
        let params = LaminarInt8RowwiseAddBaseParams {
            n: n as u32,
            k: k as u32,
        };
        let gx = (n as u32).div_ceil(8);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gemv_int8_rowwise_t8_f32[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w_q, w_scale, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.gemv_int8_rowwise_t8_f32[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w_q, w_scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "fused markov GEMV+add params")]
    pub(super) fn gemv_int8_rowwise_add_base_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w_q: (&MetalBuffer, u64),
        w_scale: (&MetalBuffer, u64),
        base_f32: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        n: usize,
        k: usize,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.gemv_int8_rowwise_add_base_f32,
            ((n as u32).div_ceil(16), 1, 1),
            (128, 1, 1),
            &[x, w_q, w_scale, base_f32, y_f32],
            Some(&LaminarInt8RowwiseAddBaseParams {
                n: n as u32,
                k: k as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "specialized BF16 router GEMM params"
    )]
    pub(super) fn bf16_gemm_f32_scale_fast(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        scale: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 64
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.bf16_gemm_f32_scale_m4_64x32
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, y_f32],
                Some(&LaminarBf16GemmScaleM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    scale,
                }),
            );
            return;
        }
        let params = LaminarBf16GemmScaleFastParams {
            n: n as u32,
            k: k as u32,
            scale,
        };
        let gx = (n as u32).div_ceil(4);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.bf16_gemm_f32_scale_fast[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.bf16_gemm_f32_scale_fast[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "Metal 4 Split-K mHC proj+rms")]
    pub(super) fn mhc_proj_rms_m4_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h: (&MetalBuffer, u64),
        fn_w: (&MetalBuffer, u64),
        mixes_and_rms_out: (&MetalBuffer, u64),
        m: usize,
        mix_hc: usize,
        hc_dim: usize,
    ) {
        if m == 0 {
            return;
        }
        let k_split: u32 = if hc_dim >= 4096 { 4 } else { 1 };
        let params = LaminarMhcProjM4Params {
            m: m as u32,
            mix_hc: mix_hc as u32,
            hc_dim: hc_dim as u32,
            k_split,
        };
        if let (Some(pso_proj), Some(pso_ss)) = (
            self.mhc_proj_m4_64x32.as_ref(),
            self.mhc_row_sumsq_bf16.as_ref(),
        ) {
            cmd.dispatch(
                pso_proj,
                (
                    (mix_hc as u32).div_ceil(32),
                    (m as u32).div_ceil(64),
                    k_split,
                ),
                (128, 1, 1),
                &[h, fn_w, mixes_and_rms_out],
                Some(&params),
            );
            cmd.dispatch(
                pso_ss,
                (m as u32, k_split, 1),
                (256, 1, 1),
                &[h, mixes_and_rms_out],
                Some(&params),
            );
        }
    }
}
