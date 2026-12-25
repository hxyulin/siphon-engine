//! Thin Metal dispatch wrappers for canonical Laminar high-throughput `NVFP4` (`E2M1` +
//! block-16 `FP8-E4M3` + scalar `gs2`) dense projection kernels emitted into the primary
//! `Dsv41MetalKernels` Metal library.

use anyhow::Result;
use siphon_kernels::{
    LaminarGroupedNvfp4M4Params, LaminarGroupedNvfp44rParams, LaminarNvfp4GateUp2rParams,
    LaminarNvfp4GateUpM4Params, LaminarNvfp4Gemm4rParams, LaminarNvfp4Gemm4rRopeParams,
    LaminarNvfp4GemmM4Params, LaminarNvfp4GemmM4RopeParams,
};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

pub(super) struct Dsv41MetalNvfp4Fast {
    gemm_4r_bf16: [MetalPipeline; 8],
    gemm_4r_f32: [MetalPipeline; 8],
    gemm_4r_rope_bf16: [MetalPipeline; 8],
    grouped_4r_bf16: [MetalPipeline; 8],
    gate_up_2r_bf16: [MetalPipeline; 8],
    gemm_m4_64x32: Option<MetalPipeline>,
    gemm_m4_128x64: Option<MetalPipeline>,
    gemm_m4_64x32x128_db: Option<MetalPipeline>,
    gemm_m4_128x32x128_db: Option<MetalPipeline>,
    gemm_m4_256x32x256_sb: Option<MetalPipeline>,
    gemm_m4_256x32x256_db: Option<MetalPipeline>,
    gemm_m4_64x32_f32: Option<MetalPipeline>,
    gemm_m4_64x32_rope: Option<MetalPipeline>,
    grouped_m4_64x32: Option<MetalPipeline>,
    grouped_m4_128x64: Option<MetalPipeline>,
    gate_up_m4_64x32: Option<MetalPipeline>,
    gate_up_m4_128x64: Option<MetalPipeline>,
}

impl Dsv41MetalNvfp4Fast {
    pub(super) fn from_library(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        const LINEAR_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);
        const ROPE_IMM: u32 =
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7);
        const GATE_UP_IMM: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6);

        let compile_arr = |prefix: &str, imm: u32| -> Result<[MetalPipeline; 8]> {
            let mut v = Vec::with_capacity(8);
            for t in 1..=8 {
                v.push(dev.create_pipeline_with_opts(
                    lib,
                    &format!("{prefix}{t}"),
                    true,
                    128,
                    imm,
                    &[],
                )?);
            }
            v.try_into()
                .map_err(|_| anyhow::anyhow!("failed to pack 8 pipelines for {prefix}"))
        };
        let is_m4 = lib.is_metal4();
        let opt_m4 = |name: &str, imm: u32| -> Result<Option<MetalPipeline>> {
            if is_m4 {
                Ok(Some(dev.create_pipeline_with_opts(
                    lib,
                    name,
                    true,
                    128,
                    imm,
                    &[],
                )?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gemm_4r_bf16: compile_arr("laminar_nvfp4_gemm_4r_h4_bf16_t", LINEAR_IMM)?,
            gemm_4r_f32: compile_arr("laminar_nvfp4_gemm_4r_h4_f32_t", LINEAR_IMM)?,
            gemm_4r_rope_bf16: compile_arr("laminar_nvfp4_gemm_4r_h4_rope_bf16_t", ROPE_IMM)?,
            grouped_4r_bf16: compile_arr("laminar_grouped_nvfp4_4r_h4_bf16_t", LINEAR_IMM)?,
            gate_up_2r_bf16: compile_arr("laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t", GATE_UP_IMM)?,
            gemm_m4_64x32: opt_m4("laminar_nvfp4_gemm_m4_64x32x64", LINEAR_IMM)?,
            gemm_m4_128x64: opt_m4("laminar_nvfp4_gemm_m4_128x64x64", LINEAR_IMM)?,
            gemm_m4_64x32x128_db: opt_m4("laminar_nvfp4_gemm_m4_64x32x128_db", LINEAR_IMM)?,
            gemm_m4_128x32x128_db: opt_m4("laminar_nvfp4_gemm_m4_128x32x128_db", LINEAR_IMM)?,
            gemm_m4_256x32x256_sb: opt_m4("laminar_nvfp4_gemm_m4_256x32x256_sb", LINEAR_IMM)?,
            gemm_m4_256x32x256_db: opt_m4("laminar_nvfp4_gemm_m4_256x32x256_db", LINEAR_IMM)?,
            gemm_m4_64x32_f32: opt_m4("laminar_nvfp4_gemm_m4_64x32x64_f32", LINEAR_IMM)?,
            gemm_m4_64x32_rope: opt_m4("laminar_nvfp4_gemm_m4_64x32x64_rope", ROPE_IMM)?,
            grouped_m4_64x32: opt_m4("laminar_grouped_nvfp4_m4_64x32x64", LINEAR_IMM)?,
            grouped_m4_128x64: opt_m4("laminar_grouped_nvfp4_m4_128x64x64", LINEAR_IMM)?,
            gate_up_m4_64x32: opt_m4("laminar_nvfp4_gate_up_swiglu_m4_64x32x64", GATE_UP_IMM)?,
            gate_up_m4_128x64: opt_m4("laminar_nvfp4_gate_up_swiglu_m4_128x64x64", GATE_UP_IMM)?,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "NVFP4 4r/M4 GEMM BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn gemm_4r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
        add_inplace: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 24 && k.is_multiple_of(64) {
            let m4_cfg = if m >= 448 && n >= 2048 && k >= 8192 {
                self.gemm_m4_256x32x256_db
                    .as_ref()
                    .map(|p| (p, 256u32, 32u32))
            } else if m >= 448 && n >= 4096 && k >= 2048 {
                self.gemm_m4_256x32x256_sb
                    .as_ref()
                    .map(|p| (p, 256u32, 32u32))
            } else if (m >= 192 && n >= 2048) || (m >= 128 && k >= 8192) || m >= 320 {
                self.gemm_m4_128x32x128_db
                    .as_ref()
                    .map(|p| (p, 128u32, 32u32))
            } else if (49..=192).contains(&m) {
                self.gemm_m4_64x32x128_db
                    .as_ref()
                    .map(|p| (p, 64u32, 32u32))
            } else if m >= 512 {
                self.gemm_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.gemm_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
                    (128, 1, 1),
                    &[x, w, sc, y],
                    Some(&LaminarNvfp4GemmM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs2,
                        add_inplace: u32::from(add_inplace),
                    }),
                );
                return;
            }
        }
        let params = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: u32::from(add_inplace),
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_bf16[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_bf16[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "NVFP4 LM head F32 GEMM BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn gemm_4r_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 24
            && k.is_multiple_of(64)
            && let Some(pso) = self.gemm_m4_64x32_f32.as_ref()
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, sc, y_f32],
                Some(&LaminarNvfp4GemmM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs2,
                    add_inplace: 0,
                }),
            );
            return;
        }
        let params = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_f32[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_f32[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused NVFP4 wq_b + RoPE BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn try_gemm_4r_bf16_rope(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
        head_dim: usize,
        rope_dim: usize,
    ) -> bool {
        if m == 0
            || n == 0
            || !k.is_multiple_of(256)
            || !n.is_multiple_of(4)
            || !head_dim.is_multiple_of(4)
            || !rope_dim.is_multiple_of(4)
            || rope_dim == 0
            || rope_dim > head_dim
        {
            return false;
        }
        if m >= 24 {
            if head_dim.is_multiple_of(32)
                && rope_dim.is_multiple_of(32)
                && let Some(pso) = self.gemm_m4_64x32_rope.as_ref()
            {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                    &[x, w, sc, y, cos_tbl, sin_tbl, pos_ids],
                    Some(&LaminarNvfp4GemmM4RopeParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs2,
                        head_dim: head_dim as u32,
                        rope_dim: rope_dim as u32,
                    }),
                );
                return true;
            }
            return false;
        }
        let params = LaminarNvfp4Gemm4rRopeParams {
            n: n as u32,
            k: k as u32,
            gs2,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_rope_bf16[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y, cos_tbl, sin_tbl, pos_ids],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            let pos_rem = (pos_ids.0, pos_ids.1 + (row_off * size_of::<u32>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_rope_bf16[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem, cos_tbl, sin_tbl, pos_rem],
                Some(&params),
            );
        }
        true
    }

    #[expect(clippy::too_many_arguments, reason = "grouped NVFP4 wo_a ABI")]
    pub(super) fn grouped_4r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        gs2: f32,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        if m >= 24 && group_in.is_multiple_of(64) {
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
                    &[x, w, sc, y],
                    Some(&LaminarGroupedNvfp4M4Params {
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        gs2,
                    }),
                );
                return;
            }
        }
        let params = LaminarGroupedNvfp44rParams {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            gs2,
        };
        let gx_4r = (o_rank as u32).div_ceil(16);
        let gx_2r = (o_rank as u32).div_ceil(8);
        let x_stride = o_groups * group_in;
        let y_stride = o_groups * o_rank;
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.grouped_4r_bf16[7],
                (gx_2r, full as u32, o_groups as u32),
                (128, 1, 1),
                &[x, w, sc, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * x_stride * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * y_stride * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.grouped_4r_bf16[rem - 1],
                (gx_4r, 1, o_groups as u32),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused NVFP4 Gate+Up+SwiGLU BLAS ABI (x, y, m, n, k)"
    )]
    pub(super) fn gate_up_swiglu_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w1: (&MetalBuffer, u64),
        s1: (&MetalBuffer, u64),
        gs1: f32,
        w3: (&MetalBuffer, u64),
        s3: (&MetalBuffer, u64),
        gs3: f32,
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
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
                    Some(&LaminarNvfp4GateUpM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs1,
                        gs3,
                        limit: eff_limit,
                    }),
                );
                return;
            }
        }
        let params = LaminarNvfp4GateUp2rParams {
            n: n as u32,
            k: k as u32,
            gs1,
            gs3,
            limit: eff_limit,
        };
        let gx = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gate_up_2r_bf16[7],
                (gx, full as u32, 1),
                (128, 1, 1),
                &[x, w1, s1, w3, s3, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gate_up_2r_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w1, s1, w3, s3, y_rem],
                Some(&params),
            );
        }
    }
}
