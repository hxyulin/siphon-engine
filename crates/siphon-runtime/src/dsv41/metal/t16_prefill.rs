//! Thin Metal dispatch wrappers for canonical Laminar `T16` (`K=2, 3`) multi-bucket prefill
//! kernels emitted into the primary `Dsv41MetalKernels` Metal library (scalar `bc=1..4` +
//! Apple10 Metal 4 Direct-Device-A `BM=16/32/64` + vectorized top-K slot combine).

use anyhow::Result;
use siphon_kernels::{
    LaminarT16GatherSortedParams, LaminarT16PrefillGuParams, LaminarT16PrefillW2Params,
    LaminarT16SlotCombineParams, T16_GAUSS_S10_FLAG, T16_GAUSS_S12_FLAG,
    build_t12_metal_pair_lut_32k_raw_bytes, build_t16_metal_pair_lut_8k_raw_bytes,
    build_t16_metal_pair_lut_8k_raw_bytes_gauss,
};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

/// Hot-expert token-count threshold at which Direct-Device-A Metal 4 (`8 KiB` Pair-LUT) beats
/// scalar `T16` (`bc = 1..4` stays single-pass `1.0x`-read zero-TG scalar; `bc >= 5` uses M4).
const T16_M4_MIN_BC: u32 = 5;

pub(super) struct Dsv41MetalT16Prefill {
    pair_lut_8k: MetalBuffer,
    pair_lut_8k_gauss: MetalBuffer,
    pair_lut_32k_s12: MetalBuffer,
    gather_x_sorted_bf16: MetalPipeline,
    gu_sc_r2: [MetalPipeline; 2],         // K=2, K=3 (bc = 1..4)
    w2_ep_r4: [MetalPipeline; 2],         // K=2, K=3 (bc = 1..4)
    gu_m4: [Option<MetalPipeline>; 2],    // K=2, K=3 (BM=16, bc = 5..16)
    gu_m4_32: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=32, bc = 17..32)
    gu_m4_64: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=64, bc >= 33)
    w2_m4: [Option<MetalPipeline>; 2],    // K=2, K=3 (BM=16, bc = 5..16)
    w2_m4_32: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=32, bc = 17..32)
    w2_m4_64: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=64, bc >= 33)
    slot_combine_bf16: MetalPipeline,
}

impl Dsv41MetalT16Prefill {
    pub(super) fn from_library(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        const T16_GU_IMM: u32 = 0x0BFF;
        const T16_W2_IMM: u32 = 0x05FF;
        let p_gu =
            |name: &str| dev.create_pipeline_with_opts(lib, name, true, 128, T16_GU_IMM, &[]);
        let p_w2 =
            |name: &str| dev.create_pipeline_with_opts(lib, name, true, 128, T16_W2_IMM, &[]);
        let is_m4 = lib.is_metal4();
        let pair_lut_8k = dev.buffer_from_bytes(&build_t16_metal_pair_lut_8k_raw_bytes())?;
        let pair_lut_8k_gauss =
            dev.buffer_from_bytes(&build_t16_metal_pair_lut_8k_raw_bytes_gauss())?;
        let pair_lut_32k_s12 = dev.buffer_from_bytes(&build_t12_metal_pair_lut_32k_raw_bytes())?;
        let gather_x_sorted_bf16 = dev.create_pipeline_with_opts(
            lib,
            "laminar_t16_gather_x_sorted_bf16",
            true,
            128,
            0x000B,
            &[],
        )?;
        let gu_sc_r2 = [
            p_gu("laminar_t16_k2_gu_prefill_sc_r2")?,
            p_gu("laminar_t16_k3_gu_prefill_sc_r2")?,
        ];
        let w2_ep_r4 = [
            p_w2("laminar_t16_k2_w2_prefill_ep_r4")?,
            p_w2("laminar_t16_k3_w2_prefill_ep_r4")?,
        ];
        let (gu_m4, gu_m4_32, gu_m4_64, w2_m4, w2_m4_32, w2_m4_64) = if is_m4 {
            (
                [
                    Some(p_gu("laminar_t16_k2_gu_prefill_m4_16")?),
                    Some(p_gu("laminar_t16_k3_gu_prefill_m4_16")?),
                ],
                [
                    Some(p_gu("laminar_t16_k2_gu_prefill_m4_32")?),
                    Some(p_gu("laminar_t16_k3_gu_prefill_m4_32")?),
                ],
                [
                    Some(p_gu("laminar_t16_k2_gu_prefill_m4_64")?),
                    Some(p_gu("laminar_t16_k3_gu_prefill_m4_64")?),
                ],
                [
                    Some(p_w2("laminar_t16_k2_w2_prefill_m4_16")?),
                    Some(p_w2("laminar_t16_k3_w2_prefill_m4_16")?),
                ],
                [
                    Some(p_w2("laminar_t16_k2_w2_prefill_m4_32")?),
                    Some(p_w2("laminar_t16_k3_w2_prefill_m4_32")?),
                ],
                [
                    Some(p_w2("laminar_t16_k2_w2_prefill_m4_64")?),
                    Some(p_w2("laminar_t16_k3_w2_prefill_m4_64")?),
                ],
            )
        } else {
            (
                [None, None],
                [None, None],
                [None, None],
                [None, None],
                [None, None],
                [None, None],
            )
        };
        let slot_combine_bf16 = dev.create_pipeline(lib, "laminar_t16_slot_combine_bf16")?;
        Ok(Self {
            pair_lut_8k,
            pair_lut_8k_gauss,
            pair_lut_32k_s12,
            gather_x_sorted_bf16,
            gu_sc_r2,
            w2_ep_r4,
            gu_m4,
            gu_m4_32,
            gu_m4_64,
            w2_m4,
            w2_m4_32,
            w2_m4_64,
            slot_combine_bf16,
        })
    }

    fn pair_lut_for(&self, group_shift: u32) -> &MetalBuffer {
        if (group_shift & T16_GAUSS_S12_FLAG) != 0 {
            &self.pair_lut_32k_s12
        } else if (group_shift & T16_GAUSS_S10_FLAG) != 0 {
            &self.pair_lut_8k_gauss
        } else {
            &self.pair_lut_8k
        }
    }

    #[expect(clippy::too_many_arguments, reason = "T16 gather_x_sorted ABI")]
    pub(super) fn gather_x_sorted(
        &self,
        cmd: &mut MetalCmdEncoder,
        x_rot: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        x_sorted: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
    ) {
        let total_slots = (num_tokens * topk) as u32;
        let n_vec4 = (hidden_dim as u32).div_ceil(4);
        cmd.dispatch(
            &self.gather_x_sorted_bf16,
            (n_vec4.div_ceil(128), total_slots, 1),
            (128, 1, 1),
            &[x_rot, sorted_tok_slot, x_sorted],
            Some(&LaminarT16GatherSortedParams {
                total_slots,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "T16 prefill 4-bucket Gate+Up ABI"
    )]
    pub(super) fn gate_up_swiglu(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        x_rot: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w_gate_q: (&MetalBuffer, u64),
        w_gate_s: (&MetalBuffer, u64),
        w_up_q: (&MetalBuffer, u64),
        w_up_s: (&MetalBuffer, u64),
        lut: (&MetalBuffer, u64),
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
        let use_m4 = self.gu_m4[k_idx].is_some() && num_tokens >= T16_M4_MIN_BC as usize;
        let _ = lut;
        let pair_lut = self.pair_lut_for(group_shift);
        let bufs = [
            x_rot,
            unique_expert_ids,
            csr_offsets,
            sorted_tok_slot,
            num_unique_out,
            w_gate_q,
            w_gate_s,
            w_up_q,
            w_up_s,
            (pair_lut, 0),
            expert_hidden,
        ];
        cmd.dispatch(
            &self.gu_sc_r2[k_idx],
            ((inter_dim as u32).div_ceil(8), max_unique, 1),
            (128, 1, 1),
            &bufs,
            Some(&LaminarT16PrefillGuParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
                inter_dim: inter_dim as u32,
                group_shift,
                swiglu_limit,
                min_bc: 1,
                max_bc_excl: if use_m4 { T16_M4_MIN_BC } else { u32::MAX },
                grid_z: 1,
            }),
        );
        let use_m4_32 = use_m4 && self.gu_m4_32[k_idx].is_some() && num_tokens >= 17;
        let use_m4_64 = use_m4_32 && self.gu_m4_64[k_idx].is_some() && num_tokens >= 33;
        if use_m4 && let Some(ref pso) = self.gu_m4[k_idx] {
            let gz = if use_m4_32 {
                1
            } else {
                ((num_tokens as u32).div_ceil(16)).clamp(1, 8)
            };
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: T16_M4_MIN_BC,
                    max_bc_excl: if use_m4_32 { 17 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_32 && let Some(ref pso) = self.gu_m4_32[k_idx] {
            let gz = if use_m4_64 {
                1
            } else {
                ((num_tokens as u32).div_ceil(32)).clamp(1, 4)
            };
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: 17,
                    max_bc_excl: if use_m4_64 { 33 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_64 && let Some(ref pso) = self.gu_m4_64[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(64)).clamp(1, 4);
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: 33,
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "T16 prefill 4-bucket 1x-read W2 ABI"
    )]
    pub(super) fn w2_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        eh_rot: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w2_q: (&MetalBuffer, u64),
        w2_s: (&MetalBuffer, u64),
        lut: (&MetalBuffer, u64),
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
        let use_m4 = self.w2_m4[k_idx].is_some() && num_tokens >= T16_M4_MIN_BC as usize;
        let _ = lut;
        let pair_lut = self.pair_lut_for(group_shift);
        let bufs = [
            eh_rot,
            topk_weights,
            unique_expert_ids,
            csr_offsets,
            sorted_tok_slot,
            num_unique_out,
            w2_q,
            w2_s,
            (pair_lut, 0),
            slot_out,
        ];
        cmd.dispatch(
            &self.w2_ep_r4[k_idx],
            ((latent_dim as u32).div_ceil(16), max_unique, 1),
            (128, 1, 1),
            &bufs,
            Some(&LaminarT16PrefillW2Params {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
                hidden_dim: hidden_dim as u32,
                group_shift,
                min_bc: 1,
                max_bc_excl: if use_m4 { T16_M4_MIN_BC } else { u32::MAX },
                grid_z: 1,
            }),
        );
        let use_m4_32 = use_m4 && self.w2_m4_32[k_idx].is_some() && num_tokens >= 17;
        let use_m4_64 = use_m4_32 && self.w2_m4_64[k_idx].is_some() && num_tokens >= 33;
        if use_m4 && let Some(ref pso) = self.w2_m4[k_idx] {
            let gz = if use_m4_32 {
                1
            } else {
                ((num_tokens as u32).div_ceil(16)).clamp(1, 8)
            };
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: T16_M4_MIN_BC,
                    max_bc_excl: if use_m4_32 { 17 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_32 && let Some(ref pso) = self.w2_m4_32[k_idx] {
            let gz = if use_m4_64 {
                1
            } else {
                ((num_tokens as u32).div_ceil(32)).clamp(1, 4)
            };
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: 17,
                    max_bc_excl: if use_m4_64 { 33 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_64 && let Some(ref pso) = self.w2_m4_64[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(64)).clamp(1, 4);
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&LaminarT16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: 33,
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
        cmd.memory_barrier();
        self.slot_combine(cmd, slot_out, out, num_tokens, topk, latent_dim);
    }

    /// Vectorized `bfloat4` reduction of `topk` per-slot `W2` outputs `[T * topk, D]` -> `[T, D]`.
    pub(super) fn slot_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        slot_out: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
    ) {
        let n_vec4 = (latent_dim as u32).div_ceil(4);
        cmd.dispatch(
            &self.slot_combine_bf16,
            (n_vec4.div_ceil(128), num_tokens as u32, 1),
            (128, 1, 1),
            &[slot_out, out],
            Some(&LaminarT16SlotCombineParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
            }),
        );
    }
}
