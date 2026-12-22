//! Thin Metal dispatch wrappers for canonical Laminar `T16` (`K=2, 3`, `"T16Q"` Quad-LUT)
//! low-batch verify fast-path kernels (`f16` activation inputs) and `laminar_fwht256_bf16_to_f16`.

use anyhow::Result;
use siphon_kernels::{LaminarFwht256Params, LaminarT16VerifyGuParams, LaminarT16VerifyW2Params};

use super::t16_prefill::Dsv41MetalT16Prefill;
use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

pub(super) struct Dsv41MetalT16Verify {
    fwht256_f16: MetalPipeline,
    gu_r2: [MetalPipeline; 2], // K=2, K=3 (`half` activation input)
    w2_ep: [MetalPipeline; 2], // K=2, K=3 (`half` activation input)
}

impl Dsv41MetalT16Verify {
    pub(super) fn from_library(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        const T16_GU_IMM: u32 = 0x0BFF;
        const T16_W2_IMM: u32 = 0x05FF;
        Ok(Self {
            fwht256_f16: dev.create_pipeline_with_opts(
                lib,
                "laminar_fwht256_bf16_to_f16",
                true,
                32,
                0x0005,
                &[],
            )?,
            gu_r2: [
                dev.create_pipeline_with_opts(
                    lib,
                    "laminar_t16_k2_gu_verify_quad_r2_f16",
                    true,
                    128,
                    T16_GU_IMM,
                    &[],
                )?,
                dev.create_pipeline_with_opts(
                    lib,
                    "laminar_t16_k3_gu_verify_quad_r2_f16",
                    true,
                    128,
                    T16_GU_IMM,
                    &[],
                )?,
            ],
            w2_ep: [
                dev.create_pipeline_with_opts(
                    lib,
                    "laminar_t16_k2_w2_ep_verify_quad_r4_f16",
                    true,
                    128,
                    T16_W2_IMM,
                    &[],
                )?,
                dev.create_pipeline_with_opts(
                    lib,
                    "laminar_t16_k3_w2_ep_verify_quad_r4_f16",
                    true,
                    128,
                    T16_W2_IMM,
                    &[],
                )?,
            ],
        })
    }

    pub(super) fn fwht256_bf16_to_f16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x_in: (&MetalBuffer, u64),
        x_out_f16: (&MetalBuffer, u64),
        n_rows: usize,
        dim: usize,
    ) {
        if n_rows == 0 || dim == 0 {
            return;
        }
        cmd.dispatch(
            &self.fwht256_f16,
            ((dim / 256) as u32, n_rows as u32, 1),
            (32, 1, 1),
            &[x_in, x_out_f16],
            Some(&LaminarFwht256Params {
                rows: n_rows as u32,
                k: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "T16 verify R=2 Gate+Up ABI")]
    pub(super) fn gate_up_swiglu(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        x_rot: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w1_q: (&MetalBuffer, u64),
        w1_s: (&MetalBuffer, u64),
        w3_q: (&MetalBuffer, u64),
        w3_s: (&MetalBuffer, u64),
        qlut: (&MetalBuffer, u64),
        expert_hidden: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
        inter_dim: usize,
        group_shift: u32,
        swiglu_limit: f32,
        max_unique: u32,
    ) {
        let k_idx = (k_bits - 2) as usize;
        cmd.dispatch(
            &self.gu_r2[k_idx],
            ((inter_dim as u32).div_ceil(8), max_unique, 1),
            (128, 1, 1),
            &[
                x_rot,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
                w1_q,
                w1_s,
                w3_q,
                w3_s,
                qlut,
                expert_hidden,
            ],
            Some(&LaminarT16VerifyGuParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
                inter_dim: inter_dim as u32,
                group_shift,
                swiglu_limit,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "T16 verify EP R=4 W2 ABI")]
    pub(super) fn w2_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        t16_prefill: &Dsv41MetalT16Prefill,
        k_bits: u32,
        eh_rot: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w2_q: (&MetalBuffer, u64),
        w2_s: (&MetalBuffer, u64),
        qlut: (&MetalBuffer, u64),
        slot_out: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        group_shift: u32,
        max_unique: u32,
    ) {
        let k_idx = (k_bits - 2) as usize;
        cmd.dispatch(
            &self.w2_ep[k_idx],
            ((latent_dim as u32).div_ceil(16), max_unique, 1),
            (128, 1, 1),
            &[
                eh_rot,
                topk_weights,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
                w2_q,
                w2_s,
                qlut,
                slot_out,
            ],
            Some(&LaminarT16VerifyW2Params {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
                hidden_dim: hidden_dim as u32,
                group_shift,
            }),
        );
        cmd.memory_barrier();
        t16_prefill.slot_combine(cmd, slot_out, out, num_tokens, topk, latent_dim);
    }
}
