//! Thin Metal dispatch wrappers for canonical Laminar macro-fused kernels emitted into the
//! primary `Dsv41MetalKernels` Metal library:
//! - `laminar_mhc_post_and_pre_rmsnorm_hc4_bf16`
//! - `laminar_wkv_norm_rope_swa_nvfp4_hd512`

use anyhow::Result;
use siphon_kernels::{LaminarMhcPostPreRmsParams, LaminarWkvNormRopeSwaNvfp4Params};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

pub(super) struct Dsv41MetalMacroFused {
    mhc_post_and_pre_rmsnorm_hc4_bf16: MetalPipeline,
    wkv_norm_rope_swa_nvfp4_hd512: MetalPipeline,
}

impl Dsv41MetalMacroFused {
    pub(super) fn from_library(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        Ok(Self {
            mhc_post_and_pre_rmsnorm_hc4_bf16: dev
                .create_pipeline(lib, "laminar_mhc_post_and_pre_rmsnorm_hc4_bf16")?,
            wkv_norm_rope_swa_nvfp4_hd512: dev
                .create_pipeline(lib, "laminar_wkv_norm_rope_swa_nvfp4_hd512")?,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "fused mHC post+pre+RMSNorm ABI")]
    pub(super) fn mhc_post_and_pre_rmsnorm_hc4_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h_in: (&MetalBuffer, u64),
        branch_a: (&MetalBuffer, u64),
        branch_b: (&MetalBuffer, u64),
        post: (&MetalBuffer, u64),
        comb: (&MetalBuffer, u64),
        pre_mix: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        h_out: (&MetalBuffer, u64),
        x_out: (&MetalBuffer, u64),
        n_tokens: usize,
        dim: usize,
        has_branch_b: bool,
        eps: f32,
    ) {
        if n_tokens == 0 || dim == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_post_and_pre_rmsnorm_hc4_bf16,
            (n_tokens as u32, 1, 1),
            (256, 1, 1),
            &[
                h_in, branch_a, branch_b, post, comb, pre_mix, norm_w, h_out, x_out,
            ],
            Some(&LaminarMhcPostPreRmsParams {
                n_tokens: n_tokens as u32,
                dim: dim as u32,
                has_branch_b: u32::from(has_branch_b),
                eps,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused WKV norm+RoPE+NVFP4 SWA ABI"
    )]
    pub(super) fn wkv_norm_rope_swa_nvfp4_hd512(
        &self,
        cmd: &mut MetalCmdEncoder,
        wkv_raw: (&MetalBuffer, u64),
        kv_norm_w: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        ring_q: (&MetalBuffer, u64),
        ring_s: (&MetalBuffer, u64),
        undo_q: (&MetalBuffer, u64),
        undo_s: (&MetalBuffer, u64),
        stage_q: (&MetalBuffer, u64),
        stage_s: (&MetalBuffer, u64),
        n_rows: usize,
        head_dim: usize,
        rope_dim: usize,
        start_pos: usize,
        win_size: usize,
        write_ring: bool,
        record_undo: bool,
        do_stage: bool,
        stage_row_offset: usize,
        eps: f32,
    ) {
        if n_rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.wkv_norm_rope_swa_nvfp4_hd512,
            (n_rows as u32, 1, 1),
            (256, 1, 1),
            &[
                wkv_raw, kv_norm_w, cos_tbl, sin_tbl, pos_ids, ring_q, ring_s, undo_q, undo_s,
                stage_q, stage_s,
            ],
            Some(&LaminarWkvNormRopeSwaNvfp4Params {
                n_rows: n_rows as u32,
                head_dim: head_dim as u32,
                rope_dim: rope_dim as u32,
                start_pos: start_pos as u32,
                win_size: win_size as u32,
                write_ring: u32::from(write_ring),
                record_undo: u32::from(record_undo),
                do_stage: u32::from(do_stage),
                stage_row_offset: stage_row_offset as u32,
                eps,
            }),
        );
    }
}
