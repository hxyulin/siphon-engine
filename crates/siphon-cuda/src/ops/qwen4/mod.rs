//! CUDA operators for Qwen 4 MoE (emitted from Laminar `stdlib/qwen4_*.lam`).

pub mod laminar_bindings;
pub mod vision;

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaViewMut, DevicePtr as _,
    DevicePtrMut as _, LaunchConfig, PushKernelArg as _,
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, KernelArgs, cubin},
    ops::hint4::{Hint4, Hint4DecodeMode, Hint4Variant},
};

const BLOCK_1024: u32 = 1024;
const BLOCK_256: u32 = 256;
const BLOCK_128: u32 = 128;
const GROUP_TILE_T: usize = 64;
const GROUP_FP8_SMEM: usize = 3 * (128 * 64 + 64 * 64 * 2); // 49_152 B
const GROUP_NVFP4_SMEM: usize = 3 * (128 * 32 + 64 * 64 * 2) + 2 * (128 * 8); // 38_912 B
const GROUP_NVFP4_TC_SMEM: usize = if cfg!(sm89) {
    // 3 * (128 * 32 + 64 * 64) + 2 * (128 * 16) + 176 * 8 = 30_080 B
    3 * (128 * 32 + 64 * 64) + 2 * (128 * 16) + 176 * 8
} else {
    3 * (192 * 64) + 2 * (192 * 16) // 43_008 B
};

/// Reusable ~69 MiB GPU staging buffer for `HostMapped` FP8-g32 QSA KV caches.
///
/// Because UVA system memory bypasses GPU L2, staging the active selected groups once into GPU
/// VRAM lets all 16 GQA query heads and rows hit GPU L2 instead of multiplying PCIe reads.
/// Supports both CUDA-graph-safe `<= 8`-row SMEM dedup (decode/verify) and wide epoch-stamped
/// Reusable head-major scratch buffers for 3-stage Chunk-64 Tensor Core GDN prefill.
#[derive(Debug)]
pub struct GdnChunkScratch {
    max_rows: usize,
    key_heads: usize,
    value_heads: usize,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    w: CudaSlice<bf16>,
    u: CudaSlice<bf16>,
    qs: CudaSlice<bf16>,
    gamma: CudaSlice<f32>,
    exp_g: CudaSlice<f32>,
    exp_tail: CudaSlice<f32>,
}

impl GdnChunkScratch {
    /// Allocates head-major Chunk-64 GDN scratch buffers for up to `max_rows` tokens (~65 MiB at 2K).
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn new(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<Self> {
        const HEAD_DIM: usize = 128;
        let k_elems = max_rows * key_heads * HEAD_DIM;
        let v_elems = max_rows * value_heads * HEAD_DIM;
        let s_elems = max_rows * value_heads;
        Ok(Self {
            max_rows,
            key_heads,
            value_heads,
            q_norm: stream.alloc_zeros::<bf16>(k_elems)?,
            k_norm: stream.alloc_zeros::<bf16>(k_elems)?,
            w: stream.alloc_zeros::<bf16>(v_elems)?,
            u: stream.alloc_zeros::<bf16>(v_elems)?,
            qs: stream.alloc_zeros::<bf16>(v_elems)?,
            gamma: stream.alloc_zeros::<f32>(s_elems)?,
            exp_g: stream.alloc_zeros::<f32>(s_elems)?,
            exp_tail: stream.alloc_zeros::<f32>(s_elems)?,
        })
    }
}

/// Reusable split-KV partial accumulators (`m`, `l`, `o`) for `qwen4_qsa_attention_fp8_split_gqa8`
/// (`32` splits across up to `max_rows` decode/verify tokens; `~4.0 MiB` VRAM for `8` rows × `16` Q heads).
#[derive(Debug)]
pub struct QsaSplitScratch {
    max_rows: usize,
    num_q_heads: usize,
    part_m: CudaSlice<f32>,
    part_l: CudaSlice<f32>,
    part_o: CudaSlice<f32>,
}

impl QsaSplitScratch {
    /// Fixed number of KV splits per `(row, kv_head)` matching `qwen4_qsa_attention_fp8_split_gqa8`.
    pub const SPLITS: usize = 64;

    /// Allocates split-KV partial buffers for up to `max_rows` tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn new(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) -> anyhow::Result<Self> {
        let ml_elems = max_rows * num_q_heads * Self::SPLITS;
        Ok(Self {
            max_rows,
            num_q_heads,
            part_m: stream.alloc_zeros::<f32>(ml_elems)?,
            part_l: stream.alloc_zeros::<f32>(ml_elems)?,
            part_o: stream.alloc_zeros::<f32>(ml_elems * head_dim)?,
        })
    }

    /// Maximum rows currently backed by this split-KV scratch buffer.
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }
}

/// dedup (up to `256`-row prefill chunks below 64K context and `32`-row tiles at 64K–512K+).
#[derive(Debug)]
pub struct QsaHostStage {
    max_stage_groups: usize,
    k_q: CudaSlice<u8>,
    k_s: CudaSlice<bf16>,
    v_q: CudaSlice<u8>,
    v_s: CudaSlice<bf16>,
    unique_groups: CudaSlice<i32>,
    remapped_sel: CudaSlice<i32>,
    num_unique_dev: CudaSlice<i32>,
    epoch_stamp: CudaSlice<u32>,
    group_to_slot: CudaSlice<i32>,
    epoch: u32,
    split: QsaSplitScratch,
}

impl QsaHostStage {
    /// Default unique-group staging ceiling (`16,384` groups = `65,536` tokens ≈ `69 MiB` KV).
    const BASE_STAGE_GROUPS: usize = 16_384;
    /// Expanded staging ceiling for long-context (`> 64K`) runs (`32,768` groups = `131,072`
    /// tokens ≈ `138 MiB` KV), enabling single-pass staging up to 128K and `64`-row sparse tiles
    /// from 128K to 512K+.
    const LARGE_STAGE_GROUPS: usize = 32_768;

    /// Allocates the shared QSA host-KV staging buffer on `stream` (~69–138 MiB VRAM).
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn new(
        stream: &Arc<CudaStream>,
        num_kv_heads: usize,
        head_dim: usize,
        max_chunk: usize,
        max_groups: usize,
    ) -> anyhow::Result<Self> {
        let kv_dim = num_kv_heads * head_dim;
        let scale_dim = num_kv_heads * (head_dim / 32);
        let max_stage_groups = if max_groups > Self::BASE_STAGE_GROUPS {
            Self::LARGE_STAGE_GROUPS
        } else {
            Self::BASE_STAGE_GROUPS
        };
        let max_stage_tokens = max_stage_groups * 4 + max_chunk.max(1024) + 4;
        let remapped_len = max_chunk.max(8) * 512;
        let map_len = max_groups.max(1);
        let split = QsaSplitScratch::new(stream, 8, num_kv_heads * 8, head_dim)?;
        Ok(Self {
            max_stage_groups,
            k_q: stream.alloc_zeros::<u8>(max_stage_tokens * kv_dim)?,
            k_s: stream.alloc_zeros::<bf16>(max_stage_tokens * scale_dim)?,
            v_q: stream.alloc_zeros::<u8>(max_stage_tokens * kv_dim)?,
            v_s: stream.alloc_zeros::<bf16>(max_stage_tokens * scale_dim)?,
            unique_groups: stream.alloc_zeros::<i32>(max_stage_groups)?,
            remapped_sel: stream.alloc_zeros::<i32>(remapped_len)?,
            num_unique_dev: stream.alloc_zeros::<i32>(1)?,
            epoch_stamp: stream.alloc_zeros::<u32>(map_len)?,
            group_to_slot: stream.alloc_zeros::<i32>(map_len)?,
            epoch: 0,
            split,
        })
    }
}

/// Reusable device scratch buffers for expert-grouped Tensor Core MoE execution.
#[derive(Debug)]
pub struct Qwen4ExpertGroupScratch {
    max_pairs: usize,
    max_tiles: usize,
    hidden: usize,
    perm: CudaSlice<i32>,
    tiles: CudaSlice<i32>,
    group_counts: CudaSlice<i32>,
    down_pair: CudaSlice<bf16>,
    q_val: CudaSlice<u8>,
    q_scales: CudaSlice<u8>,
    q_outer: CudaSlice<f32>,
}

impl Qwen4ExpertGroupScratch {
    /// Tight upper bound on 64-pair expert tiles for `pairs` assignments across `num_experts`.
    #[must_use]
    pub fn max_tiles_for(pairs: usize, num_experts: usize) -> usize {
        let active_max = pairs.min(num_experts);
        active_max + (pairs.saturating_sub(active_max)) / GROUP_TILE_T
    }

    /// Allocates device scratch buffers supporting up to `max_rows` tokens with `top_k` routed
    /// experts per token across `num_experts` total experts.
    ///
    /// # Errors
    ///
    /// Returns an error if any CUDA allocation fails.
    pub fn new(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        top_k: usize,
        num_experts: usize,
        hidden: usize,
    ) -> anyhow::Result<Self> {
        let max_pairs = (max_rows * top_k).max(1);
        let max_tiles = Self::max_tiles_for(max_pairs, num_experts).max(1);
        let hint4_outer_len = (max_pairs * 2).max(max_rows * hidden.div_ceil(256));
        let (q_val_len, q_scales_len, q_outer_len) = if cfg!(sm89) {
            (
                (max_rows * hidden).max(max_pairs * (hidden / 2)).max(1),
                1,
                max_pairs.max(hint4_outer_len),
            )
        } else {
            (
                (max_rows * hidden).max(max_pairs * (hidden / 2)).max(1),
                (max_pairs * (hidden / 16)).max(1),
                max_pairs.max(hint4_outer_len),
            )
        };
        Ok(Self {
            max_pairs,
            max_tiles,
            hidden,
            perm: stream.alloc_zeros::<i32>(max_pairs)?,
            tiles: stream.alloc_zeros::<i32>(max_tiles * 4)?,
            group_counts: stream.alloc_zeros::<i32>(2)?,
            down_pair: stream.alloc_zeros::<bf16>(max_pairs * hidden)?,
            q_val: stream.alloc_zeros::<u8>(q_val_len)?,
            q_scales: stream.alloc_zeros::<u8>(q_scales_len)?,
            q_outer: stream.alloc_zeros::<f32>(q_outer_len)?,
        })
    }
}

/// Optional 3D interleaved M-RoPE coordinates for Qwen 4 multimodal prefill.
#[derive(Clone, Copy)]
pub struct MropeChunk<'a> {
    /// Full-prompt temporal/height/width coordinates (`len == prompt_len`).
    pub full_t: &'a CudaSlice<i32>,
    pub full_h: &'a CudaSlice<i32>,
    pub full_w: &'a CudaSlice<i32>,
    /// Element offset of the current chunk within `full_{t,h,w}`.
    pub chunk_off: usize,
    /// Physical base KV position corresponding to index 0 of `full_{t,h,w}` (for 4-token
    /// compressed indexer groups `g * 4`).
    pub base_pos: usize,
}

impl MropeChunk<'_> {
    fn chunk_addrs(&self, stream: &CudaStream) -> (u64, u64, u64) {
        let byte_off = (self.chunk_off * std::mem::size_of::<i32>()) as u64;
        (
            self.full_t.device_ptr(stream).0 + byte_off,
            self.full_h.device_ptr(stream).0 + byte_off,
            self.full_w.device_ptr(stream).0 + byte_off,
        )
    }
}

fn rope_delta_addr(stream: &CudaStream, start_pos_ptr: &CudaSlice<i32>) -> u64 {
    if start_pos_ptr.len() >= 2 {
        start_pos_ptr.device_ptr(stream).0 + 4
    } else {
        0
    }
}

/// Resolved CUDA kernels for Qwen 4 MoE layers.
#[derive(Debug)]
pub struct Qwen4Ops {
    embed_repeat: CudaFunction,
    embed_only: CudaFunction,
    scatter_hyper: CudaFunction,
    mtp_fuse_add: CudaFunction,
    hc_silu_div: CudaFunction,
    hc_silu_div_fp8_sm89: CudaFunction,
    hc_silu_div_mxfp8: CudaFunction,
    hc_up_mix_prefill_fp8: CudaFunction,
    hc_up_mix_from_hyper_prefill_mxfp8: CudaFunction,
    hc_down_fp8_rows: CudaFunction,
    hc_down_splitk_fp8_mma_reg: CudaFunction,
    hc_down_splitk_fp8_mma_reg16: CudaFunction,
    hc_up_mix_fp8_mma_reg: CudaFunction,
    hc_up_mix_fp8_mma_reg16: CudaFunction,
    hc_down_splitk_nvfp4_rows: CudaFunction,
    hc_down_splitk_nvfp4_rows16: CudaFunction,
    hc_up_mix_nvfp4_rows: CudaFunction,
    hc_up_mix_nvfp4_rows16: CudaFunction,
    hc_mix: CudaFunction,
    hc_mix_from_hyper: CudaFunction,
    hc_inject_rms_norm_1p_prefill_mxfp8: CudaFunction,
    hc_up_mix_bf16: CudaFunction,
    ple_gather_fp8: CudaFunction,
    ple_dequant_staged_fp8: CudaFunction,
    ple_copy_staged_bf16: CudaFunction,
    ple_gather_fp8_vec4: CudaFunction,
    ple_gather_bf16: CudaFunction,
    ple_update_hist: CudaFunction,
    ple_gate: CudaFunction,
    ple_dilated_conv_add: CudaFunction,
    ple_dilated_conv_add_parallel: CudaFunction,
    ple_dilated_conv_update_state: CudaFunction,
    ple_dilated_conv_add_verify: CudaFunction,
    gdn_conv1d_silu: CudaFunction,
    gdn_conv1d_silu_parallel: CudaFunction,
    gdn_conv1d_update_state: CudaFunction,
    gdn_conv1d_silu_verify: CudaFunction,
    gdn_recurrence: CudaFunction,
    gdn_recurrence_fp16: CudaFunction,
    gdn_recurrence_bf16: CudaFunction,
    gdn_recurrence_fp8: CudaFunction,
    gdn_fused_step_fp16: CudaFunction,
    gdn_fused_step_bf16: CudaFunction,
    gdn_prefill_chunk32: CudaFunction,
    gdn_chunk64_wy: CudaFunction,
    gdn_chunk64_state: CudaFunction,
    gdn_chunk64_state_fp16: CudaFunction,
    gdn_chunk64_state_bf16: CudaFunction,
    gdn_chunk64_state_fp8: CudaFunction,
    gdn_chunk64_out: CudaFunction,
    gdn_recurrence_verify: CudaFunction,
    gdn_recurrence_verify_record: CudaFunction,
    gdn_recurrence_verify_record_fp16: CudaFunction,
    gdn_recurrence_verify_record_bf16: CudaFunction,
    gdn_commit_replay: CudaFunction,
    gdn_commit_replay_batch: CudaFunction,
    gdn_commit_replay_batch_fp16: CudaFunction,
    gdn_commit_replay_batch_bf16: CudaFunction,
    gdn_commit_replay_batch_fp8: CudaFunction,
    rms_norm_gated: CudaFunction,
    rms_norm_gated_vec4: CudaFunction,
    qsa_prep_kv: CudaFunction,
    qsa_prep_kv_nvfp4: CudaFunction,
    qsa_prep_kv_idx_k_fp8: CudaFunction,
    qsa_prep_kv_idx_k_fp8_idxfp8: CudaFunction,
    qsa_prep_kv_fp8_prefill: CudaFunction,
    qsa_prep_kv_nvfp4_prefill: CudaFunction,
    qsa_indexer_prep_q: CudaFunction,
    qsa_indexer_prep_q_update_k: CudaFunction,
    qsa_indexer_prep_q_update_k_fp8: CudaFunction,
    qsa_indexer_prep_q_prefill: CudaFunction,
    qsa_indexer_update_k_groups: CudaFunction,
    qsa_indexer_update_k_groups_fp8: CudaFunction,
    qsa_indexer_update_tail: CudaFunction,
    qsa_indexer_update_k_verify: CudaFunction,
    qsa_indexer_update_k_verify_fp8: CudaFunction,
    qsa_indexer_write_leaf_fp8: CudaFunction,
    qsa_indexer_score: CudaFunction,
    qsa_indexer_score_fp8: CudaFunction,
    qsa_indexer_score_tc: CudaFunction,
    qsa_indexer_score_tc_fp8: CudaFunction,
    qsa_indexer_topk: CudaFunction,
    qsa_attention: CudaFunction,
    qsa_attention_fp8: CudaFunction,
    qsa_stage_dedup_groups: CudaFunction,
    qsa_stage_dedup_groups_wide: CudaFunction,
    qsa_stage_kv_fp8: CudaFunction,
    qsa_stage_kv_nvfp4: CudaFunction,
    qsa_attention_fp8_staged: CudaFunction,
    qsa_attention_fp8_staged_gqa4: CudaFunction,
    qsa_attention_fp8_staged_gqa8: CudaFunction,
    qsa_attention_fp8_sparse_q8_gqa8: CudaFunction,
    qsa_attention_fp8_sparse_q4_gqa8: CudaFunction,
    qsa_attention_fp8_dense_gqa8: CudaFunction,
    moe_router: CudaFunction,
    moe_router_256: CudaFunction,
    moe_router_gemv_top8_bf16: CudaFunction,
    moe_router_gemv_top8_bf16_1row_fast: CudaFunction,
    small_bf16_k2048_n1_batch: CudaFunction,
    shared_gate_up_swiglu_fp8_rows: CudaFunction,
    shared_gate_up_swiglu_fp8_rows16: CudaFunction,
    linear_fp8_k512_warp_rows: CudaFunction,
    linear_fp8_k512_warp_rows_b8: CudaFunction,
    linear_fp8_k512_warp_rows16: CudaFunction,
    linear_fp8_k2048_warp_rows_b8: CudaFunction,
    linear_fp8_k2048_warp_rows16: CudaFunction,
    linear_fp8_k4096_warp_rows: CudaFunction,
    linear_fp8_k4096_warp_rows_b8: CudaFunction,
    linear_fp8_k4096_warp_rows16: CudaFunction,
    linear_nvfp4_k256_rows: CudaFunction,
    linear_nvfp4_k256_rows16: CudaFunction,
    linear_nvfp4_k8192_rows16: CudaFunction,
    swiglu: CudaFunction,
    cpu_moe_doorbell_send: CudaFunction,
    cpu_moe_wait_combine: CudaFunction,
    experts_reduce_shared: CudaFunction,
    experts_gate_up_rows: CudaFunction,
    experts_down_combine_rows: CudaFunction,
    pack_verify_tokens: CudaFunction,
    pack_mtp_verify_tokens: CudaFunction,
    mtp_chain_step: CudaFunction,
    spec_accept: CudaFunction,
    qsa_ple_commit_batch: CudaFunction,
    pack_dmtp_verify_tokens: CudaFunction,
    experts_gate_up_bf16_decode: CudaFunction,
    experts_down_combine_bf16_decode: CudaFunction,
    experts_gate_up_bf16_rows: CudaFunction,
    experts_down_combine_bf16_rows: CudaFunction,
    experts_gate_up_fp8_b128_decode: CudaFunction,
    experts_down_combine_fp8_b128_decode: CudaFunction,
    experts_gate_up_fp8_b128_rows: CudaFunction,
    experts_down_combine_fp8_b128_rows: CudaFunction,
    mtp_experts_gate_up_fp8: CudaFunction,
    mtp_experts_down_combine_fp8: CudaFunction,
    argmax_bf16: CudaFunction,
    argmax_bf16_rows: CudaFunction,
    argmax_bf16_rows_small: CudaFunction,
    argmax_partials_conf: CudaFunction,
    add_i32: CudaFunction,
    quantize_fp8_rows: CudaFunction,
    quantize_nvfp4_experts: CudaFunction,
    quantize_nvfp4_rows_bf16: CudaFunction,
    quantize_nvfp4_rows_fp8: CudaFunction,
    lm_head_nvfp4_logits_1row: CudaFunction,
    sample_compact_1row: CudaFunction,
    dequant_nvfp4_unit_rows: CudaFunction,
    unit_norm_bf16_rows: CudaFunction,
    flashhead_pick_tiles: CudaFunction,
    lm_head_nvfp4_flashhead_argmax_1row: CudaFunction,
    lm_head_nvfp4_flashhead_logits_1row: CudaFunction,
    gather_bf16_rows: CudaFunction,
    flashhead_accum_centroids: CudaFunction,
    flashhead_accum_centroids_smallk: CudaFunction,
    flashhead_norm_centroids: CudaFunction,
    lm_head_nvfp4_rows: CudaFunction,
    scale_f32_to_bf16: CudaFunction,
    gemv_fp8: CudaFunction,
    gemv_fp8_rows: CudaFunction,
    tiny_gemv_bf16_rows: CudaFunction,
    log_softmax_eval: CudaFunction,
    compare_logprobs_f32: CudaFunction,
    hc_mean_tap: CudaFunction,
    copy_tap: CudaFunction,
    dflash2_rms_norm: CudaFunction,
    dflash2_block_input: CudaFunction,
    dmtp_block_input: CudaFunction,
    dflash2_conv: CudaFunction,
    dflash2_conv_add_rms_norm: CudaFunction,
    dflash2_rope_store: CudaFunction,
    dflash2_attention: CudaFunction,
    dflash2_rope_store_256: CudaFunction,
    dflash2_attention_256_gated: CudaFunction,
    expert_group: CudaFunction,
    experts_gate_up_fp8_b128_grouped: CudaFunction,
    experts_down_fp8_b128_grouped: CudaFunction,
    experts_gate_up_nvfp4_grouped: CudaFunction,
    experts_down_nvfp4_grouped: CudaFunction,
    quantize_rows_nvfp4: CudaFunction,
    experts_gate_up_nvfp4_tc: CudaFunction,
    experts_down_nvfp4_tc: CudaFunction,
    experts_combine_shared: CudaFunction,
    project_out_basis: CudaFunction,
    ple_gather_fp8_batch: CudaFunction,
    ple_gather_bf16_batch: CudaFunction,
    ple_update_hist_batch: CudaFunction,
    ple_dilated_conv_add_batch: CudaFunction,
    gdn_conv1d_silu_batch: CudaFunction,
    gdn_recurrence_batch: CudaFunction,
    gdn_recurrence_batch_fp16: CudaFunction,
    gdn_recurrence_batch_bf16: CudaFunction,
    qsa_prep_kv_batch: CudaFunction,
    qsa_prep_kv_fp8_batch: CudaFunction,
    qsa_prep_kv_nvfp4_batch: CudaFunction,
    qsa_indexer_prep_q_batch: CudaFunction,
    qsa_indexer_update_k_batch: CudaFunction,
    qsa_indexer_update_k_batch_fp8: CudaFunction,
    qsa_indexer_score_batch: CudaFunction,
    qsa_indexer_score_batch_fp8: CudaFunction,
    qsa_indexer_topk_batch: CudaFunction,
    qsa_attention_batch: CudaFunction,
    qsa_attention_fp8_split_gqa8_batch: CudaFunction,
    qsa_attention_fp8_direct_gqa8_batch: CudaFunction,
    qsa_attention_fp8_host_split_gqa8_batch: CudaFunction,
    qsa_attention_fp8_host_direct_gqa8_batch: CudaFunction,
    qsa_attention_nvfp4_split_gqa8_batch: CudaFunction,
    qsa_attention_nvfp4_direct_gqa8_batch: CudaFunction,
    qsa_attention_fp8_split_reduce_n: CudaFunction,
    ple_gather_fp8_batch_verify: CudaFunction,
    ple_gather_bf16_batch_verify: CudaFunction,
    ple_dilated_conv_add_batch_verify: CudaFunction,
    ple_commit_batch: CudaFunction,
    gdn_conv1d_silu_batch_verify: CudaFunction,
    gdn_recurrence_verify_record_batch_f32: CudaFunction,
    gdn_recurrence_verify_record_batch_fp16: CudaFunction,
    gdn_recurrence_verify_record_batch_bf16: CudaFunction,
    gdn_recurrence_verify_record_batch_fp8: CudaFunction,
    gdn_commit_replay_multi_slot_f32: CudaFunction,
    gdn_commit_replay_multi_slot_fp16: CudaFunction,
    gdn_commit_replay_multi_slot_bf16: CudaFunction,
    gdn_commit_replay_multi_slot_fp8: CudaFunction,
    qsa_indexer_update_k_batch_verify: CudaFunction,
    qsa_indexer_update_k_batch_verify_fp8: CudaFunction,
    qsa_indexer_commit_batch: CudaFunction,
    qsa_indexer_update_k_ragged_batch: CudaFunction,
    qsa_indexer_update_k_ragged_batch_fp8: CudaFunction,
    batch_gather_rows_bf16: CudaFunction,
    batch_ptr_copy_bf16: CudaFunction,
    batch_ptr_pair_copy_bf16: CudaFunction,
    pack_batch_verify_tokens: CudaFunction,
    quantize_int8_rows: CudaFunction,
    linear_int8_dp4a_1row: CudaFunction,
    lm_head_int8_argmax_1row: CudaFunction,
    linear_int8_dp4a_rows: CudaFunction,
    gemm_int8_tc_64x128: CudaFunction,
    laminar: laminar_bindings::Qwen4LaminarKernels,
    hint4: Hint4,
    hint4_decode_mode: Hint4DecodeMode,
}

impl Qwen4Ops {
    /// Loads the Qwen 4 kernel module into `ctx`.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedded cubin or any kernel symbol fails to load.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        let cubins = Cubins::from_env()?;
        Self::load_with(ctx, &cubins)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "resolves all Qwen 4 kernel symbols from embedded cubins in one constructor"
    )]
    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let qwen4_modules = [
            cubins.load(ctx, "qwen4_hc", cubin!("qwen4_hc"))?,
            cubins.load(ctx, "qwen4_moe", cubin!("qwen4_moe"))?,
            cubins.load(ctx, "qwen4_gdn", cubin!("qwen4_gdn"))?,
            cubins.load(ctx, "qwen4_qsa", cubin!("qwen4_qsa"))?,
            cubins.load(ctx, "qwen4_mtp", cubin!("qwen4_mtp"))?,
            cubins.load(ctx, "qwen4_misc", cubin!("qwen4_misc"))?,
            cubins.load(ctx, "qwen4_wave3a", cubin!("qwen4_wave3a"))?,
        ];
        let experts_module = cubins.load(ctx, "qwen4_experts", cubin!("qwen4_experts"))?;
        let get = |name: &str| -> anyhow::Result<CudaFunction> {
            for module in &qwen4_modules {
                if let Ok(func) = cubins.load_function(ctx, module, name) {
                    return Ok(func);
                }
            }
            anyhow::bail!("loading qwen4 kernel {name}: symbol not found in Laminar qwen4 modules")
        };
        let get_exp = |name: &str| {
            cubins
                .load_function(ctx, &experts_module, name)
                .with_context(|| format!("loading qwen4_experts kernel {name}"))
        };
        let experts_gate_up_fp8_b128_grouped = get_exp("qwen4_experts_gate_up_fp8_b128_grouped")?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_gate_up_fp8_b128_grouped",
            &experts_gate_up_fp8_b128_grouped,
            GROUP_FP8_SMEM,
        )?;
        let experts_down_fp8_b128_grouped = get_exp("qwen4_experts_down_fp8_b128_grouped")?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_down_fp8_b128_grouped",
            &experts_down_fp8_b128_grouped,
            GROUP_FP8_SMEM,
        )?;
        let experts_gate_up_nvfp4_grouped = get_exp("qwen4_experts_gate_up_nvfp4_grouped")?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_gate_up_nvfp4_grouped",
            &experts_gate_up_nvfp4_grouped,
            GROUP_NVFP4_SMEM,
        )?;
        let experts_down_nvfp4_grouped = get_exp("qwen4_experts_down_nvfp4_grouped")?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_down_nvfp4_grouped",
            &experts_down_nvfp4_grouped,
            GROUP_NVFP4_SMEM,
        )?;
        let quantize_rows_nvfp4 = get_exp("qwen4_quantize_rows_nvfp4")?;
        let experts_gate_up_nvfp4_tc = get_exp("qwen4_experts_gate_up_nvfp4_tc")?;
        let experts_down_nvfp4_tc = get_exp("qwen4_experts_down_nvfp4_tc")?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_gate_up_nvfp4_tc",
            &experts_gate_up_nvfp4_tc,
            GROUP_NVFP4_TC_SMEM,
        )?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_down_nvfp4_tc",
            &experts_down_nvfp4_tc,
            GROUP_NVFP4_TC_SMEM,
        )?;
        let laminar_module = cubins.load(ctx, "laminar_qwen4", cubin!("laminar_qwen4"))?;
        let laminar =
            laminar_bindings::Qwen4LaminarKernels::load_with(ctx, cubins, &laminar_module)?;
        let gdn_chunk64_wy = get("qwen4_gdn_chunk64_wy")?;
        cubins.set_default_dynamic_smem("qwen4_gdn_chunk64_wy", &gdn_chunk64_wy, 50_176)?;
        Ok(Self {
            embed_repeat: get("qwen4_embed_repeat")?,
            embed_only: get("qwen4_embed_only")?,
            scatter_hyper: get("qwen4_scatter_hyper")?,
            mtp_fuse_add: get("qwen4_mtp_fuse_add")?,
            hc_silu_div: get("qwen4_hc_silu_div")?,
            hc_silu_div_fp8_sm89: get("qwen4_hc_silu_div_fp8_sm89")?,
            hc_silu_div_mxfp8: get("qwen4_hc_silu_div_mxfp8")?,
            hc_up_mix_prefill_fp8: get("qwen4_hc_up_mix_prefill_fp8")?,
            hc_up_mix_from_hyper_prefill_mxfp8: get("qwen4_hc_up_mix_from_hyper_prefill_mxfp8")?,
            hc_down_fp8_rows: get("qwen4_hc_down_fp8_rows")?,
            hc_down_splitk_fp8_mma_reg: get("qwen4_hc_down_splitk_fp8_mma_reg")?,
            hc_down_splitk_fp8_mma_reg16: get("qwen4_hc_down_splitk_fp8_mma_reg16")?,
            hc_up_mix_fp8_mma_reg: get("qwen4_hc_up_mix_fp8_mma_reg")?,
            hc_up_mix_fp8_mma_reg16: get("qwen4_hc_up_mix_fp8_mma_reg16")?,
            hc_down_splitk_nvfp4_rows: get("qwen4_hc_down_splitk_nvfp4_rows")?,
            hc_down_splitk_nvfp4_rows16: get("qwen4_hc_down_splitk_nvfp4_rows16")?,
            hc_up_mix_nvfp4_rows: get("qwen4_hc_up_mix_nvfp4_rows")?,
            hc_up_mix_nvfp4_rows16: get("qwen4_hc_up_mix_nvfp4_rows16")?,
            hc_mix: get("qwen4_hc_mix")?,
            hc_mix_from_hyper: get("qwen4_hc_mix_from_hyper")?,
            hc_inject_rms_norm_1p_prefill_mxfp8: get("qwen4_hc_inject_rms_norm_1p_prefill_mxfp8")?,
            hc_up_mix_bf16: get("qwen4_hc_up_mix_bf16")?,
            ple_gather_fp8: get("qwen4_ple_gather_fp8")?,
            ple_dequant_staged_fp8: get("qwen4_ple_dequant_staged_fp8")?,
            ple_copy_staged_bf16: get("qwen4_ple_copy_staged_bf16")?,
            ple_gather_fp8_vec4: get("qwen4_ple_gather_fp8_vec4")?,
            ple_gather_bf16: get("qwen4_ple_gather_bf16")?,
            ple_update_hist: get("qwen4_ple_update_hist")?,
            ple_gate: get("qwen4_ple_gate")?,
            ple_dilated_conv_add: get("qwen4_ple_dilated_conv_add")?,
            ple_dilated_conv_add_parallel: get("qwen4_ple_dilated_conv_add_parallel")?,
            ple_dilated_conv_update_state: get("qwen4_ple_dilated_conv_update_state")?,
            ple_dilated_conv_add_verify: get("qwen4_ple_dilated_conv_add_verify")?,
            gdn_conv1d_silu: get("qwen4_gdn_conv1d_silu")?,
            gdn_conv1d_silu_parallel: get("qwen4_gdn_conv1d_silu_parallel")?,
            gdn_conv1d_update_state: get("qwen4_gdn_conv1d_update_state")?,
            gdn_conv1d_silu_verify: get("qwen4_gdn_conv1d_silu_verify")?,
            gdn_recurrence: get("qwen4_gdn_recurrence")?,
            gdn_recurrence_fp16: get("qwen4_gdn_recurrence_fp16")?,
            gdn_recurrence_bf16: get("qwen4_gdn_recurrence_bf16")?,
            gdn_recurrence_fp8: get("qwen4_gdn_recurrence_fp8")?,
            gdn_fused_step_fp16: get("qwen4_gdn_fused_step_fp16")?,
            gdn_fused_step_bf16: get("qwen4_gdn_fused_step_bf16")?,
            gdn_prefill_chunk32: get("qwen4_gdn_prefill_chunk32")?,
            gdn_chunk64_wy,
            gdn_chunk64_state: get("qwen4_gdn_chunk64_state")?,
            gdn_chunk64_state_fp16: get("qwen4_gdn_chunk64_state_fp16")?,
            gdn_chunk64_state_bf16: get("qwen4_gdn_chunk64_state_bf16")?,
            gdn_chunk64_state_fp8: get("qwen4_gdn_chunk64_state_fp8")?,
            gdn_chunk64_out: get("qwen4_gdn_chunk64_out")?,
            gdn_recurrence_verify: get("qwen4_gdn_recurrence_verify")?,
            gdn_recurrence_verify_record: get("qwen4_gdn_recurrence_verify_record")?,
            gdn_recurrence_verify_record_fp16: get("qwen4_gdn_recurrence_verify_record_fp16")?,
            gdn_recurrence_verify_record_bf16: get("qwen4_gdn_recurrence_verify_record_bf16")?,
            gdn_commit_replay: get("qwen4_gdn_commit_replay")?,
            gdn_commit_replay_batch: get("qwen4_gdn_commit_replay_batch")?,
            gdn_commit_replay_batch_fp16: get("qwen4_gdn_commit_replay_batch_fp16")?,
            gdn_commit_replay_batch_bf16: get("qwen4_gdn_commit_replay_batch_bf16")?,
            gdn_commit_replay_batch_fp8: get("qwen4_gdn_commit_replay_batch_fp8")?,
            rms_norm_gated: get("qwen4_rms_norm_gated")?,
            rms_norm_gated_vec4: get("qwen4_rms_norm_gated_vec4")?,
            qsa_prep_kv: get("qwen4_qsa_prep_kv")?,
            qsa_prep_kv_nvfp4: get("qwen4_qsa_prep_kv_nvfp4")?,
            qsa_prep_kv_idx_k_fp8: get("qwen4_qsa_prep_kv_idx_k_fp8")?,
            qsa_prep_kv_idx_k_fp8_idxfp8: get("qwen4_qsa_prep_kv_idx_k_fp8_idxfp8")?,
            qsa_prep_kv_fp8_prefill: get("qwen4_qsa_prep_kv_fp8_prefill")?,
            qsa_prep_kv_nvfp4_prefill: get("qwen4_qsa_prep_kv_nvfp4_prefill")?,
            qsa_indexer_prep_q: get("qwen4_qsa_indexer_prep_q")?,
            qsa_indexer_prep_q_update_k: get("qwen4_qsa_indexer_prep_q_update_k")?,
            qsa_indexer_prep_q_update_k_fp8: get("qwen4_qsa_indexer_prep_q_update_k_fp8")?,
            qsa_indexer_prep_q_prefill: get("qwen4_qsa_indexer_prep_q_prefill")?,
            qsa_indexer_update_k_groups: get("qwen4_qsa_indexer_update_k_groups")?,
            qsa_indexer_update_k_groups_fp8: get("qwen4_qsa_indexer_update_k_groups_fp8")?,
            qsa_indexer_update_tail: get("qwen4_qsa_indexer_update_tail")?,
            qsa_indexer_update_k_verify: get("qwen4_qsa_indexer_update_k_verify")?,
            qsa_indexer_update_k_verify_fp8: get("qwen4_qsa_indexer_update_k_verify_fp8")?,
            qsa_indexer_write_leaf_fp8: get("qwen4_qsa_indexer_write_leaf_fp8")?,
            qsa_indexer_score: get("qwen4_qsa_indexer_score")?,
            qsa_indexer_score_fp8: get("qwen4_qsa_indexer_score_fp8")?,
            qsa_indexer_score_tc: get("qwen4_qsa_indexer_score_tc")?,
            qsa_indexer_score_tc_fp8: get("qwen4_qsa_indexer_score_tc_fp8")?,
            qsa_indexer_topk: get("qwen4_qsa_indexer_topk")?,
            qsa_attention: get("qwen4_qsa_attention")?,
            qsa_attention_fp8: get("qwen4_qsa_attention_fp8")?,
            qsa_stage_dedup_groups: get("qwen4_qsa_stage_dedup_groups")?,
            qsa_stage_dedup_groups_wide: get("qwen4_qsa_stage_dedup_groups_wide")?,
            qsa_stage_kv_fp8: get("qwen4_qsa_stage_kv_fp8")?,
            qsa_stage_kv_nvfp4: get("qwen4_qsa_stage_kv_nvfp4")?,
            qsa_attention_fp8_staged: get("qwen4_qsa_attention_fp8_staged")?,
            qsa_attention_fp8_staged_gqa4: get("qwen4_qsa_attention_fp8_staged_gqa4")?,
            qsa_attention_fp8_staged_gqa8: get("qwen4_qsa_attention_fp8_staged_gqa8")?,
            qsa_attention_fp8_sparse_q8_gqa8: {
                let f = get("qwen4_qsa_attention_fp8_sparse_q8_gqa8")?;
                // 47.8 KiB static SMEM: request 100% SMEM carveout (100 KiB SMEM/SM on sm_89 and
                // sm_120a) so 2 CTAs/SM run concurrently instead of 1 CTA/SM under default 64 KiB.
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
                f
            },
            qsa_attention_fp8_sparse_q4_gqa8: {
                let f = get("qwen4_qsa_attention_fp8_sparse_q4_gqa8")?;
                // 30.9 KiB static SMEM: request 100% SMEM carveout so 3 CTAs/SM run concurrently
                // instead of 2 CTAs/SM under default 64 KiB carveout.
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
                f
            },
            qsa_attention_fp8_dense_gqa8: {
                let f = get("qwen4_qsa_attention_fp8_dense_gqa8")?;
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
                f
            },
            moe_router: get("qwen4_moe_router")?,
            moe_router_256: get("qwen4_moe_router_256")?,
            moe_router_gemv_top8_bf16: get("qwen4_moe_router_gemv_top8_bf16")?,
            moe_router_gemv_top8_bf16_1row_fast: get("qwen4_moe_router_gemv_top8_bf16_1row_fast")?,
            small_bf16_k2048_n1_batch: get("qwen4_small_bf16_k2048_n1_batch")?,
            shared_gate_up_swiglu_fp8_rows: get("qwen4_shared_gate_up_swiglu_fp8_rows")?,
            shared_gate_up_swiglu_fp8_rows16: get("qwen4_shared_gate_up_swiglu_fp8_rows16")?,
            linear_fp8_k512_warp_rows: get("qwen4_linear_fp8_k512_warp_rows")?,
            linear_fp8_k512_warp_rows_b8: get("qwen4_linear_fp8_k512_warp_rows_b8")?,
            linear_fp8_k512_warp_rows16: get("qwen4_linear_fp8_k512_warp_rows16")?,
            linear_fp8_k2048_warp_rows_b8: get("qwen4_linear_fp8_k2048_warp_rows_b8")?,
            linear_fp8_k2048_warp_rows16: get("qwen4_linear_fp8_k2048_warp_rows16")?,
            linear_fp8_k4096_warp_rows: get("qwen4_linear_fp8_k4096_warp_rows")?,
            linear_fp8_k4096_warp_rows_b8: get("qwen4_linear_fp8_k4096_warp_rows_b8")?,
            linear_fp8_k4096_warp_rows16: get("qwen4_linear_fp8_k4096_warp_rows16")?,
            linear_nvfp4_k256_rows: get("qwen4_linear_nvfp4_k256_rows")?,
            linear_nvfp4_k256_rows16: get("qwen4_linear_nvfp4_k256_rows16")?,
            linear_nvfp4_k8192_rows16: get("qwen4_linear_nvfp4_k8192_rows16")?,
            swiglu: get("qwen4_swiglu")?,
            cpu_moe_doorbell_send: get("qwen4_cpu_moe_doorbell_send")?,
            cpu_moe_wait_combine: get("qwen4_cpu_moe_wait_combine")?,
            experts_reduce_shared: get("qwen4_experts_reduce_shared")?,
            experts_gate_up_rows: get("qwen4_experts_gate_up_nvfp4_rows")?,
            experts_down_combine_rows: get("qwen4_experts_down_combine_nvfp4_rows")?,
            pack_verify_tokens: get("qwen4_pack_verify_tokens")?,
            pack_mtp_verify_tokens: get("qwen4_pack_mtp_verify_tokens")?,
            mtp_chain_step: get("qwen4_mtp_chain_step")?,
            spec_accept: get("qwen4_spec_accept")?,
            qsa_ple_commit_batch: get("qwen4_qsa_ple_commit_batch")?,
            pack_dmtp_verify_tokens: get("qwen4_pack_dmtp_verify_tokens")?,
            experts_gate_up_bf16_decode: get("qwen4_experts_gate_up_bf16_decode")?,
            experts_down_combine_bf16_decode: get("qwen4_experts_down_combine_bf16_decode")?,
            experts_gate_up_bf16_rows: get("qwen4_experts_gate_up_bf16_rows")?,
            experts_down_combine_bf16_rows: get("qwen4_experts_down_combine_bf16_rows")?,
            experts_gate_up_fp8_b128_decode: get("qwen4_experts_gate_up_fp8_b128_decode")?,
            experts_down_combine_fp8_b128_decode: get(
                "qwen4_experts_down_combine_fp8_b128_decode",
            )?,
            experts_gate_up_fp8_b128_rows: get("qwen4_experts_gate_up_fp8_b128_rows")?,
            experts_down_combine_fp8_b128_rows: get("qwen4_experts_down_combine_fp8_b128_rows")?,
            mtp_experts_gate_up_fp8: get("qwen4_mtp_experts_gate_up_fp8")?,
            mtp_experts_down_combine_fp8: get("qwen4_mtp_experts_down_combine_fp8")?,
            argmax_bf16: get("qwen4_argmax_bf16")?,
            argmax_bf16_rows: get("qwen4_argmax_bf16_rows")?,
            argmax_bf16_rows_small: get("qwen4_argmax_bf16_rows_small")?,
            argmax_partials_conf: get("qwen4_argmax_partials_conf")?,
            add_i32: get("qwen4_add_i32")?,
            quantize_fp8_rows: get("qwen4_quantize_fp8_rows")?,
            quantize_nvfp4_experts: get("qwen4_quantize_nvfp4_experts")?,
            quantize_nvfp4_rows_bf16: get("qwen4_quantize_nvfp4_rows_bf16")?,
            quantize_nvfp4_rows_fp8: get("qwen4_quantize_nvfp4_rows_fp8")?,
            lm_head_nvfp4_logits_1row: get("qwen4_lm_head_nvfp4_logits_1row")?,
            sample_compact_1row: get("qwen4_sample_compact_1row")?,
            dequant_nvfp4_unit_rows: get("qwen4_dequant_nvfp4_unit_rows")?,
            unit_norm_bf16_rows: get("qwen4_unit_norm_bf16_rows")?,
            flashhead_pick_tiles: get("qwen4_flashhead_pick_tiles")?,
            lm_head_nvfp4_flashhead_argmax_1row: get("qwen4_lm_head_nvfp4_flashhead_argmax_1row")?,
            lm_head_nvfp4_flashhead_logits_1row: get("qwen4_lm_head_nvfp4_flashhead_logits_1row")?,
            gather_bf16_rows: get("qwen4_gather_bf16_rows")?,
            flashhead_accum_centroids: get("qwen4_flashhead_accum_centroids")?,
            flashhead_accum_centroids_smallk: get("qwen4_flashhead_accum_centroids_smallk")?,
            flashhead_norm_centroids: get("qwen4_flashhead_norm_centroids")?,
            lm_head_nvfp4_rows: get("qwen4_lm_head_nvfp4_rows")?,
            scale_f32_to_bf16: get("qwen4_scale_f32_to_bf16")?,
            gemv_fp8: get("qwen4_gemv_fp8")?,
            gemv_fp8_rows: get("qwen4_gemv_fp8_rows")?,
            tiny_gemv_bf16_rows: get("qwen4_tiny_gemv_bf16_rows")?,
            log_softmax_eval: get("qwen4_log_softmax_eval")?,
            compare_logprobs_f32: get("qwen4_compare_logprobs_f32")?,
            hc_mean_tap: get("qwen4_hc_mean_tap")?,
            copy_tap: get("qwen4_copy_tap")?,
            dflash2_rms_norm: get("qwen4_dflash2_rms_norm")?,
            dflash2_block_input: get("qwen4_dflash2_block_input")?,
            dmtp_block_input: get("qwen4_dmtp_block_input")?,
            dflash2_conv: get("qwen4_dflash2_conv")?,
            dflash2_conv_add_rms_norm: get("qwen4_dflash2_conv_add_rms_norm")?,
            dflash2_rope_store: get("qwen4_dflash2_rope_store")?,
            dflash2_attention: get("qwen4_dflash2_attention")?,
            dflash2_rope_store_256: get("qwen4_dflash2_rope_store_256")?,
            dflash2_attention_256_gated: get("qwen4_dflash2_attention_256_gated")?,
            expert_group: get_exp("qwen4_expert_group")?,
            experts_gate_up_fp8_b128_grouped,
            experts_down_fp8_b128_grouped,
            experts_gate_up_nvfp4_grouped,
            experts_down_nvfp4_grouped,
            quantize_rows_nvfp4,
            experts_gate_up_nvfp4_tc,
            experts_down_nvfp4_tc,
            experts_combine_shared: get_exp("qwen4_experts_combine_shared")?,
            project_out_basis: get("qwen4_project_out_basis")?,
            ple_gather_fp8_batch: get("qwen4_ple_gather_fp8_batch")?,
            ple_gather_bf16_batch: get("qwen4_ple_gather_bf16_batch")?,
            ple_update_hist_batch: get("qwen4_ple_update_hist_batch")?,
            ple_dilated_conv_add_batch: get("qwen4_ple_dilated_conv_add_batch")?,
            gdn_conv1d_silu_batch: get("qwen4_gdn_conv1d_silu_batch")?,
            gdn_recurrence_batch: get("qwen4_gdn_recurrence_batch")?,
            gdn_recurrence_batch_fp16: get("qwen4_gdn_recurrence_batch_fp16")?,
            gdn_recurrence_batch_bf16: get("qwen4_gdn_recurrence_batch_bf16")?,
            qsa_prep_kv_batch: get("qwen4_qsa_prep_kv_batch")?,
            qsa_prep_kv_fp8_batch: get("qwen4_qsa_prep_kv_fp8_batch")?,
            qsa_prep_kv_nvfp4_batch: get("qwen4_qsa_prep_kv_nvfp4_batch")?,
            qsa_indexer_prep_q_batch: get("qwen4_qsa_indexer_prep_q_batch")?,
            qsa_indexer_update_k_batch: get("qwen4_qsa_indexer_update_k_batch")?,
            qsa_indexer_update_k_batch_fp8: get("qwen4_qsa_indexer_update_k_batch_fp8")?,
            qsa_indexer_score_batch: get("qwen4_qsa_indexer_score_batch")?,
            qsa_indexer_score_batch_fp8: get("qwen4_qsa_indexer_score_batch_fp8")?,
            qsa_indexer_topk_batch: get("qwen4_qsa_indexer_topk_batch")?,
            qsa_attention_batch: get("qwen4_qsa_attention_batch")?,
            qsa_attention_fp8_split_gqa8_batch: get("qwen4_qsa_attention_fp8_split_gqa8_batch")?,
            qsa_attention_fp8_direct_gqa8_batch: get("qwen4_qsa_attention_fp8_direct_gqa8_batch")?,
            qsa_attention_fp8_host_split_gqa8_batch: get(
                "qwen4_qsa_attention_fp8_host_split_gqa8_batch",
            )?,
            qsa_attention_fp8_host_direct_gqa8_batch: get(
                "qwen4_qsa_attention_fp8_host_direct_gqa8_batch",
            )?,
            qsa_attention_nvfp4_split_gqa8_batch: get(
                "qwen4_qsa_attention_nvfp4_split_gqa8_batch",
            )?,
            qsa_attention_nvfp4_direct_gqa8_batch: get(
                "qwen4_qsa_attention_nvfp4_direct_gqa8_batch",
            )?,
            qsa_attention_fp8_split_reduce_n: get("qwen4_qsa_attention_fp8_split_reduce_n")?,
            ple_gather_fp8_batch_verify: get("qwen4_ple_gather_fp8_batch_verify")?,
            ple_gather_bf16_batch_verify: get("qwen4_ple_gather_bf16_batch_verify")?,
            ple_dilated_conv_add_batch_verify: get("qwen4_ple_dilated_conv_add_batch_verify")?,
            ple_commit_batch: get("qwen4_ple_commit_batch")?,
            gdn_conv1d_silu_batch_verify: get("qwen4_gdn_conv1d_silu_batch_verify")?,
            gdn_recurrence_verify_record_batch_f32: get(
                "qwen4_gdn_recurrence_verify_record_batch_f32",
            )?,
            gdn_recurrence_verify_record_batch_fp16: get(
                "qwen4_gdn_recurrence_verify_record_batch_fp16",
            )?,
            gdn_recurrence_verify_record_batch_bf16: get(
                "qwen4_gdn_recurrence_verify_record_batch_bf16",
            )?,
            gdn_recurrence_verify_record_batch_fp8: get(
                "qwen4_gdn_recurrence_verify_record_batch_fp8",
            )?,
            gdn_commit_replay_multi_slot_f32: get("qwen4_gdn_commit_replay_multi_slot_f32")?,
            gdn_commit_replay_multi_slot_fp16: get("qwen4_gdn_commit_replay_multi_slot_fp16")?,
            gdn_commit_replay_multi_slot_bf16: get("qwen4_gdn_commit_replay_multi_slot_bf16")?,
            gdn_commit_replay_multi_slot_fp8: get("qwen4_gdn_commit_replay_multi_slot_fp8")?,
            qsa_indexer_update_k_batch_verify: get("qwen4_qsa_indexer_update_k_batch_verify")?,
            qsa_indexer_update_k_batch_verify_fp8: get(
                "qwen4_qsa_indexer_update_k_batch_verify_fp8",
            )?,
            qsa_indexer_commit_batch: get("qwen4_qsa_indexer_commit_batch")?,
            qsa_indexer_update_k_ragged_batch: get("qwen4_qsa_indexer_update_k_ragged_batch")?,
            qsa_indexer_update_k_ragged_batch_fp8: get(
                "qwen4_qsa_indexer_update_k_ragged_batch_fp8",
            )?,
            batch_gather_rows_bf16: get("qwen4_batch_gather_rows_bf16")?,
            batch_ptr_copy_bf16: get("qwen4_batch_ptr_copy_bf16")?,
            batch_ptr_pair_copy_bf16: get("qwen4_batch_ptr_pair_copy_bf16")?,
            pack_batch_verify_tokens: get("qwen4_pack_batch_verify_tokens")?,
            quantize_int8_rows: get("qwen4_quantize_int8_rows")?,
            linear_int8_dp4a_1row: get("qwen4_linear_int8_dp4a_1row")?,
            lm_head_int8_argmax_1row: get("qwen4_lm_head_int8_argmax_1row")?,
            linear_int8_dp4a_rows: get("qwen4_linear_int8_dp4a_rows")?,
            gemm_int8_tc_64x128: get("qwen4_gemm_int8_tc_64x128")?,
            laminar,
            hint4: Hint4::load_with(ctx, cubins)?,
            hint4_decode_mode: match std::env::var("SIPHON_HINT4_DECODE")
                .ok()
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("w4a16" | "fp16" | "f16") => Hint4DecodeMode::W4A16,
                _ => Hint4DecodeMode::Dp4a,
            },
        })
    }

    /// Gathers token embeddings from `embed` and repeats across `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn embed_repeat(
        &self,
        stream: &Arc<CudaStream>,
        embed: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let embed = embed.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let hc_hidden = hc_count * hidden;
        ensure!(out.len() >= rows * hc_hidden);
        let grid_y = if hidden.is_multiple_of(8) {
            (hidden / 8).div_ceil(BLOCK_256 as usize)
        } else {
            hc_hidden.div_ceil(BLOCK_256 as usize)
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(grid_y)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: shapes validated above and buffers belong to `stream`'s context.
        unsafe {
            stream
                .launch_builder(&self.embed_repeat)
                .arg(&embed)
                .arg(&token_ids)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gemma-style 1-centered grouped RMSNorm: `(x / rms) * (1 + w)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_1p(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total_groups: usize,
        group_size: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let total = total_groups * group_size;
        ensure!(x.view().len() >= total && out.view_mut().len() >= total);
        let weight_len = w.view().len();
        ensure!(weight_len >= group_size && weight_len.is_multiple_of(group_size));
        let weight_len_i = i32::try_from(weight_len)?;
        self.laminar.launch_qwen4_rms_norm_1p(
            stream,
            (u32::try_from(total_groups)?, 1, 1),
            x,
            w,
            out,
            i32::try_from(total_groups)?,
            i32::try_from(group_size)?,
            weight_len_i,
            eps,
        )
    }

    /// In-place `down = silu(down / hc_count)` and optional `inj_w = 2 * sigmoid(inj / hc_count)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_silu_div(
        &self,
        stream: &Arc<CudaStream>,
        down: &mut impl DeviceOut<bf16>,
        inj_logits: Option<&CudaSlice<bf16>>,
        inj_w: Option<&mut CudaSlice<f32>>,
        rows: usize,
        hc_lowrank: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let mut down = down.view_mut();
        let total_down = rows * hc_lowrank;
        ensure!(down.len() >= total_down);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(total_down.div_ceil(BLOCK_256 as usize))?,
                1,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let lr_i = i32::try_from(hc_lowrank)?;
        let hc_i = i32::try_from(hc_count)?;
        let null_ptr: u64 = 0;
        // SAFETY: non-null pointers come from live `CudaSlice` views; null pointers are guarded in CUDA.
        unsafe {
            let mut b = stream.launch_builder(&self.hc_silu_div);
            b.arg(&mut down);
            match (inj_logits, inj_w) {
                (Some(il), Some(iw)) => {
                    b.arg(il).arg(iw);
                }
                _ => {
                    b.arg(&null_ptr).arg(&null_ptr);
                }
            }
            b.arg(&rows_i).arg(&lr_i).arg(&hc_i).launch(cfg)?;
        }
        Ok(())
    }

    /// Fused `sm_89` prefill FP8 HC `silu_div` + Ada per-row FP8 quantization + `input_mix_up`
    /// (`[rows, 256] @ [8192, 256]^T`) + `hc_mix` for `hidden = 2048, hc_count = 4, lr = 256`.
    ///
    /// Eliminates `up_logits [rows, 8192]` DRAM traffic entirely (`5.56 GB` saved at `L = 2048`).
    ///
    /// # Errors
    ///
    /// Returns an error if buffer dimensions are invalid or CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "fuses hc_silu_div + FP8 quant + input_mix_up + hc_mix into two launches"
    )]
    pub fn hc_up_mix_prefill_fp8_sm89(
        &self,
        stream: &Arc<CudaStream>,
        down: &impl DeviceIn<bf16>,
        inj_logits: Option<&CudaSlice<bf16>>,
        x_q: &mut impl DeviceOut<u8>,
        x_s_bytes: &mut impl DeviceOut<u8>,
        inj_w: Option<&mut CudaSlice<f32>>,
        up_q: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<f32>,
        hyper_normed: &impl DeviceIn<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        const LR: usize = 256;
        const HIDDEN: usize = 2048;
        const HC_COUNT: usize = 4;
        const HC_H: usize = HC_COUNT * HIDDEN;
        ensure!(rows > 0, "hc_up_mix_prefill_fp8_sm89 requires rows > 0");
        let down = down.view();
        let mut x_q = x_q.view_mut();
        let mut x_s = x_s_bytes.view_mut();
        let up_q = up_q.view();
        let up_s = up_s.view();
        let hyper_normed = hyper_normed.view();
        let mut mixed = mixed.view_mut();
        ensure!(down.len() >= rows * LR);
        ensure!(x_q.len() >= rows * LR);
        ensure!(x_s.len() >= rows * 4);
        ensure!(up_q.len() >= HC_H * LR);
        ensure!(up_s.len() >= HC_H);
        ensure!(hyper_normed.len() >= rows * HC_H);
        ensure!(mixed.len() >= rows * HIDDEN);

        let rows_i = i32::try_from(rows)?;
        let null_ptr: u64 = 0;

        let q_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: validated buffer sizes; null pointers are guarded in CUDA.
        unsafe {
            let mut b = stream.launch_builder(&self.hc_silu_div_fp8_sm89);
            b.arg(&down);
            match inj_logits {
                Some(il) => {
                    b.arg(il);
                }
                None => {
                    b.arg(&null_ptr);
                }
            }
            b.arg(&mut x_q).arg(&mut x_s);
            match (inj_logits, inj_w) {
                (Some(_), Some(iw)) => {
                    b.arg(iw);
                }
                _ => {
                    b.arg(&null_ptr);
                }
            }
            b.arg(&rows_i).launch(q_cfg)?;
        }

        let up_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(64))?, 32, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let quant_vals = x_q.as_view();
        let quant_scales = x_s.as_view();
        // SAFETY: `x_q` and `x_s` are written on the same stream by `hc_silu_div_fp8_sm89` above.
        unsafe {
            stream
                .launch_builder(&self.hc_up_mix_prefill_fp8)
                .arg(&quant_vals)
                .arg(&quant_scales)
                .arg(&up_q)
                .arg(&up_s)
                .arg(&hyper_normed)
                .arg(&mut mixed)
                .arg(&rows_i)
                .launch(up_cfg)?;
        }
        Ok(())
    }

    /// Fused Blackwell (`sm_120a`) prefill MXFP8 HC `silu_div` + `input_mix_up` +
    /// `hc_mix_from_hyper` / `hc_mix`: eliminates 100% of `hc_up [rows, 8192]` DRAM write/read
    /// traffic and eliminates the separate `hc_mix_from_hyper` launch using native `mxf8f6f4` MMA.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "fuses hc_silu_div + MXFP8 quant + input_mix_up + hc_mix_from_hyper into two launches"
    )]
    pub fn hc_up_mix_prefill_mxfp8(
        &self,
        stream: &Arc<CudaStream>,
        down: &impl DeviceIn<bf16>,
        inj_logits: Option<&CudaSlice<bf16>>,
        x_q: &mut impl DeviceOut<u8>,
        x_s_bytes: &mut impl DeviceOut<u8>,
        inj_w: Option<&mut CudaSlice<f32>>,
        up_q: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<f32>,
        hyper_or_hn: &impl DeviceIn<bf16>,
        norm_w: Option<&CudaSlice<bf16>>,
        inv_rms: Option<&CudaSlice<f32>>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        const LR: usize = 256;
        const HIDDEN: usize = 2048;
        const HC_COUNT: usize = 4;
        const HC_H: usize = HC_COUNT * HIDDEN;
        ensure!(rows > 0, "hc_up_mix_prefill_mxfp8 requires rows > 0");
        let down = down.view();
        let mut x_q = x_q.view_mut();
        let mut x_s = x_s_bytes.view_mut();
        let up_q = up_q.view();
        let up_s = up_s.view();
        let hyper_or_hn = hyper_or_hn.view();
        let mut mixed = mixed.view_mut();
        ensure!(down.len() >= rows * LR);
        ensure!(x_q.len() >= rows * LR);
        ensure!(x_s.len() >= rows * (LR / 32));
        ensure!(up_q.len() >= HC_H * LR);
        ensure!(up_s.len() >= HC_H);
        ensure!(hyper_or_hn.len() >= rows * HC_H);
        ensure!(mixed.len() >= rows * HIDDEN);

        let (weight_len, use_inv_rms) = match (norm_w, inv_rms) {
            (Some(nw), Some(ir)) => {
                ensure!(!nw.is_empty());
                ensure!(ir.len() >= rows * HC_COUNT);
                (i32::try_from(nw.len())?, true)
            }
            _ => (1i32, false),
        };
        let rows_i = i32::try_from(rows)?;
        let null_ptr: u64 = 0;

        let q_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: validated buffer sizes; null pointers are guarded in CUDA.
        unsafe {
            let mut b = stream.launch_builder(&self.hc_silu_div_mxfp8);
            b.arg(&down);
            match inj_logits {
                Some(il) => {
                    b.arg(il);
                }
                None => {
                    b.arg(&null_ptr);
                }
            }
            b.arg(&mut x_q).arg(&mut x_s);
            match (inj_logits, inj_w) {
                (Some(_), Some(iw)) => {
                    b.arg(iw);
                }
                _ => {
                    b.arg(&null_ptr);
                }
            }
            b.arg(&rows_i).launch(q_cfg)?;
        }

        let up_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(64))?, 32, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let quant_vals = x_q.as_view();
        let quant_scales = x_s.as_view();
        // SAFETY: `x_q` and `x_s` are written on the same stream by `hc_silu_div_mxfp8` above.
        unsafe {
            let mut b = stream.launch_builder(&self.hc_up_mix_from_hyper_prefill_mxfp8);
            b.arg(&quant_vals)
                .arg(&quant_scales)
                .arg(&up_q)
                .arg(&up_s)
                .arg(&hyper_or_hn);
            if use_inv_rms {
                b.arg(norm_w.expect("checked"))
                    .arg(inv_rms.expect("checked"));
            } else {
                b.arg(&null_ptr).arg(&null_ptr);
            }
            b.arg(&mut mixed)
                .arg(&rows_i)
                .arg(&weight_len)
                .launch(up_cfg)?;
        }
        Ok(())
    }

    /// Fused HC down projection (FP8 `[lr, hc_h]`) + optional BF16 `block_inject`
    /// (`[hc_count, hc_h]`) + `hc_silu_div` for small batches (`rows` in `1..=8`).
    ///
    /// Launches `lr + (inject_w ? hc_count : 0)` CTAs of 256 threads so `k = 8192` saturates all
    /// SMs while eliminating both `tiny_gemv_bf16_rows` and `hc_silu_div`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused CUDA kernel signature"
    )]
    pub fn hc_down_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        down_q: &impl DeviceIn<u8>,
        down_s: &impl DeviceIn<f32>,
        inject_w: Option<&CudaSlice<bf16>>,
        hn: &impl DeviceIn<bf16>,
        down_out: &mut impl DeviceOut<bf16>,
        inj_w_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
        lr: usize,
        hc_count: usize,
        hc_h: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=8).contains(&rows),
            "hc_down_fp8_rows requires 1..=8 rows"
        );
        ensure!(
            hc_h.is_multiple_of(16),
            "hc_down_fp8_rows requires hc_h % 16 == 0"
        );
        let down_q = down_q.view();
        let down_s = down_s.view();
        let hn = hn.view();
        let mut down_out = down_out.view_mut();
        ensure!(down_q.len() >= lr * hc_h);
        ensure!(down_s.len() >= lr);
        ensure!(hn.len() >= rows * hc_h);
        ensure!(down_out.len() >= rows * lr);
        let has_inj = inject_w.is_some() && inj_w_out.is_some();
        let grid_x = lr + if has_inj { hc_count } else { 0 };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(grid_x)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (inj_w_ptr, inj_out_ptr) = match (inject_w, inj_w_out) {
            (Some(iw), Some(io)) => {
                ensure!(iw.len() >= hc_count * hc_h);
                ensure!(io.len() >= rows * hc_count);
                (iw.device_ptr(stream).0, io.device_ptr_mut(stream).0)
            }
            _ => (0u64, 0u64),
        };
        let mut args = KernelArgs::default();
        args.ptr(&down_q, stream)
            .ptr(&down_s, stream)
            .u64(inj_w_ptr)
            .ptr(&hn, stream)
            .ptr_mut(&mut down_out, stream)
            .u64(inj_out_ptr)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(lr)?)
            .i32(i32::try_from(hc_count)?)
            .i32(i32::try_from(hc_h)?);
        // SAFETY: buffer shapes validated above; kernel reads only read-only weights before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.hc_down_fp8_rows, cfg)?;
        }
        Ok(())
    }

    /// Two-kernel PDL-overlapped Tensor Core FP8 HC pre-mix for `hidden = 2048, hc_count = 4,
    /// lr = 256, rows = 1..=8`:
    /// 1. `qwen4_hc_down_splitk_fp8_rows`: 8-way split-K MMA projection of `down` + optional
    ///    `block_inject` into `partials`.
    /// 2. `qwen4_hc_up_mix_fp8_rows`: reduces `partials`, applies `hc_silu_div` + `input_mix_up`
    ///    MMA + `hc_mix` directly into `mixed` (and optional `inj_w_out`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or either CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused two-stage HC CUDA kernel signatures"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fused HC down/reduce/up CUDA kernels across rows<=8 and rows>8 paths"
    )]
    pub fn hc_fp8_fused_rows(
        &self,
        stream: &Arc<CudaStream>,
        down_q: &impl DeviceIn<u8>,
        down_s: &impl DeviceIn<f32>,
        up_q: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<f32>,
        inject_w: Option<&CudaSlice<bf16>>,
        hn: &impl DeviceIn<bf16>,
        partials: &mut CudaSlice<f32>,
        pre_down_buf: &mut CudaSlice<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        inj_w_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
    ) -> anyhow::Result<()> {
        const HIDDEN: usize = 2048;
        const HC_COUNT: usize = 4;
        const HC_H: usize = HIDDEN * HC_COUNT;
        const LR: usize = 256;
        const SPLITS: usize = 8;

        ensure!(
            (1..=64).contains(&rows),
            "hc_fp8_fused_rows requires 1..=64 rows"
        );
        let down_q = down_q.view();
        let down_s = down_s.view();
        let up_q = up_q.view();
        let up_s = up_s.view();
        let hn = hn.view();
        let mut mixed = mixed.view_mut();
        ensure!(down_q.len() >= LR * HC_H && down_s.len() >= LR);
        ensure!(up_q.len() >= HC_H * LR && up_s.len() >= HC_H);
        ensure!(hn.len() >= rows * HC_H && mixed.len() >= rows * HIDDEN);

        let has_inj = inject_w.is_some() && inj_w_out.is_some();
        let stride = LR + if has_inj { HC_COUNT } else { 0 };
        ensure!(partials.len() >= SPLITS * rows * stride);
        ensure!(pre_down_buf.len() >= rows * LR);

        let (inj_w_ptr, inj_out_ptr) = match (inject_w, inj_w_out) {
            (Some(iw), Some(io)) => {
                ensure!(iw.len() >= HC_COUNT * HC_H);
                ensure!(io.len() >= rows * HC_COUNT);
                (iw.device_ptr(stream).0, io.device_ptr_mut(stream).0)
            }
            _ => (0u64, 0u64),
        };

        let rows_i = i32::try_from(rows)?;
        let stride_i = i32::try_from(stride)?;
        let (down_fn, up_fn, row_tiles) = if rows <= 8 {
            (
                &self.hc_down_splitk_fp8_mma_reg,
                &self.hc_up_mix_fp8_mma_reg,
                1u32,
            )
        } else {
            (
                &self.hc_down_splitk_fp8_mma_reg16,
                &self.hc_up_mix_fp8_mma_reg16,
                u32::try_from(rows.div_ceil(16))?,
            )
        };
        let down_cfg = LaunchConfig {
            grid_dim: (16u32 + u32::from(has_inj), SPLITS as u32, row_tiles),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut down_args = KernelArgs::default();
        down_args
            .ptr(&down_q, stream)
            .u64(inj_w_ptr)
            .ptr(&hn, stream)
            .ptr_mut(partials, stream)
            .i32(rows_i)
            .i32(stride_i);
        // SAFETY: buffer shapes validated above; only read-only weights are preloaded before `pdl_wait()`.
        unsafe {
            down_args.launch_pdl(stream, down_fn, down_cfg)?;
        }

        // Reduce `partials` once in a separate launch for larger batches (`rows >= 4` on sm_89
        // to avoid extra non-PDL kernel barriers in MTP K=2, `rows >= 2` on sm_120a where PDL hides it).
        let use_separate_reduce = if cfg!(sm89) { rows >= 4 } else { rows >= 2 };
        let pre_down_ptr = if use_separate_reduce {
            let red_cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut red_args = KernelArgs::default();
            red_args
                .ptr(&down_s, stream)
                .ptr(partials, stream)
                .ptr_mut(pre_down_buf, stream)
                .u64(inj_out_ptr)
                .i32(rows_i)
                .i32(stride_i);
            // SAFETY: buffer shapes validated above; only read-only `down_s` is preloaded before `pdl_wait()`.
            unsafe {
                red_args.launch_pdl(stream, &self.laminar.qwen4_hc_down_reduce_silu, red_cfg)?;
            }
            pre_down_buf.device_ptr(stream).0
        } else {
            0u64
        };

        let up_cfg = LaunchConfig {
            grid_dim: ((HIDDEN / 16) as u32, row_tiles, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut up_args = KernelArgs::default();
        up_args
            .ptr(&up_q, stream)
            .ptr(&up_s, stream)
            .ptr(&down_s, stream)
            .ptr(partials, stream)
            .u64(pre_down_ptr)
            .ptr(&hn, stream)
            .ptr_mut(&mut mixed, stream)
            .u64(inj_out_ptr)
            .i32(rows_i)
            .i32(stride_i);
        // SAFETY: buffer shapes validated above; only read-only weights/scales are preloaded before `pdl_wait()`.
        unsafe {
            up_args.launch_pdl(stream, up_fn, up_cfg)?;
        }
        Ok(())
    }

    /// Fused `hc_mix` recomputing `bf16(hyper * inv_rms * (1 + norm_w))` on the fly so
    /// `hc_inject_rms_norm_1p_prefill_mxfp8` can skip writing the 64 MiB `hyper_normed` buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused CUDA kernel signature"
    )]
    pub fn hc_mix_from_hyper(
        &self,
        stream: &Arc<CudaStream>,
        up_logits: &impl DeviceIn<bf16>,
        hyper: &impl DeviceIn<bf16>,
        norm_w: &impl DeviceIn<bf16>,
        inv_rms: &impl DeviceIn<f32>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            hidden.is_multiple_of(8),
            "hc_mix_from_hyper requires hidden multiple of 8, got {hidden}"
        );
        let up_logits = up_logits.view();
        let hyper = hyper.view();
        let norm_w = norm_w.view();
        let inv_rms = inv_rms.view();
        let mut mixed = mixed.view_mut();
        let grid_y = (hidden / 8).div_ceil(BLOCK_256 as usize);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(grid_y)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        let wlen_i = i32::try_from(norm_w.len())?;
        // SAFETY: buffer shapes checked by caller.
        unsafe {
            stream
                .launch_builder(&self.hc_mix_from_hyper)
                .arg(&up_logits)
                .arg(&hyper)
                .arg(&norm_w)
                .arg(&inv_rms)
                .arg(&mut mixed)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .arg(&wlen_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Fuses `sigmoid(up)` and averages across `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_mix(
        &self,
        stream: &Arc<CudaStream>,
        up_logits: &impl DeviceIn<bf16>,
        hyper_normed: &impl DeviceIn<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let up_logits = up_logits.view();
        let hyper_normed = hyper_normed.view();
        let mut mixed = mixed.view_mut();
        let grid_y = if hidden.is_multiple_of(8) {
            (hidden / 8).div_ceil(BLOCK_256 as usize)
        } else {
            hidden.div_ceil(BLOCK_256 as usize)
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(grid_y)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes checked by caller.
        unsafe {
            stream
                .launch_builder(&self.hc_mix)
                .arg(&up_logits)
                .arg(&hyper_normed)
                .arg(&mut mixed)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// In-place broadcast injection: `hyper[r, s, d] += block_out[r, d] * inj_w[r, s]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_inject(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &mut impl DeviceOut<bf16>,
        block_out: &impl DeviceIn<bf16>,
        inj_w: &impl DeviceIn<f32>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let hc_hidden = hc_count * hidden;
        self.laminar.launch_qwen4_hc_inject(
            stream,
            (
                u32::try_from(rows)?,
                u32::try_from(hc_hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            hyper,
            block_out,
            inj_w,
            i32::try_from(rows)?,
            i32::try_from(hidden)?,
            i32::try_from(hc_count)?,
        )
    }

    /// Fused in-place broadcast injection + next sublayer Gemma-style 1-centered RMSNorm:
    /// updates `hyper[r, s, d] += block_out[r, d] * inj_w[r, s]` and writes
    /// `hyper_normed[r, s, d] = (hyper[r, s, d] / rms) * (1 + norm_w[s, d])` in one pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused CUDA kernel signature"
    )]
    pub fn hc_inject_rms_norm_1p(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &mut impl DeviceOut<bf16>,
        block_out: &impl DeviceIn<bf16>,
        inj_w: &impl DeviceIn<f32>,
        norm_w: &impl DeviceIn<bf16>,
        hyper_normed: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let norm_w_len = norm_w.view().len();
        ensure!(
            norm_w_len == hidden || norm_w_len == hc_count * hidden,
            "hc_inject_rms_norm_1p weight len {norm_w_len} must be {hidden} or {}",
            hc_count * hidden
        );
        self.laminar.launch_qwen4_hc_inject_rms_norm_1p(
            stream,
            (u32::try_from(rows)?, u32::try_from(hc_count)?, 1),
            hyper,
            block_out,
            inj_w,
            norm_w,
            hyper_normed,
            i32::try_from(rows)?,
            i32::try_from(hidden)?,
            i32::try_from(hc_count)?,
            i32::try_from(norm_w_len)?,
            eps,
        )
    }

    /// Prefill fused HC residual inject + RMSNorm-1p + optional per-32 MXFP8 quantization +
    /// optional 4-row `block_inject` BF16 projection (`hidden == 2048`, `hc_count == 4`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused prefill HC CUDA kernel signature"
    )]
    pub fn hc_inject_rms_norm_1p_prefill_mxfp8(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &mut impl DeviceOut<bf16>,
        block_out: &impl DeviceIn<bf16>,
        inj_w: &impl DeviceIn<f32>,
        norm_w: &impl DeviceIn<bf16>,
        hyper_normed: Option<&mut CudaViewMut<'_, bf16>>,
        inv_rms_out: Option<&mut CudaSlice<f32>>,
        quant_dst: Option<(&mut CudaViewMut<'_, u8>, &mut CudaViewMut<'_, u8>)>,
        block_inject: Option<(&CudaSlice<bf16>, &mut CudaSlice<bf16>)>,
        rows: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let mut hyper = hyper.view_mut();
        let block_out = block_out.view();
        let inj_w = inj_w.view();
        let norm_w = norm_w.view();
        ensure!(
            norm_w.len() == 2048 || norm_w.len() == 8192,
            "hc_inject_rms_norm_1p_prefill_mxfp8 weight len {} must be 2048 or 8192",
            norm_w.len()
        );
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let wlen_i = i32::try_from(norm_w.len())?;
        let mut args = KernelArgs::default();
        args.ptr_mut(&mut hyper, stream)
            .ptr(&block_out, stream)
            .ptr(&inj_w, stream)
            .ptr(&norm_w, stream);
        if let Some(hn) = hyper_normed {
            args.ptr_mut(hn, stream);
        } else {
            args.u64(0);
        }
        if let Some(ir) = inv_rms_out {
            args.ptr_mut(ir, stream);
        } else {
            args.u64(0);
        }
        if let Some((xq, xs)) = quant_dst {
            args.ptr_mut(xq, stream).ptr_mut(xs, stream);
        } else {
            args.u64(0).u64(0);
        }
        if let Some((bw, next_logits)) = block_inject {
            args.ptr(bw, stream).ptr_mut(next_logits, stream);
        } else {
            args.u64(0).u64(0);
        }
        args.i32(rows_i).i32(wlen_i).f32(eps);
        // SAFETY: buffer shapes validated above and by model allocation; `hidden == 2048, hc == 4`.
        unsafe {
            args.launch(stream, &self.hc_inject_rms_norm_1p_prefill_mxfp8, cfg)?;
        }
        Ok(())
    }

    /// Fused HC `silu(down / 4)` + optional `inj_w = 2 * sigmoid(inj_logits / 4)` +
    /// `input_mix_up [4 * hidden, 256]` + `hc_mix` for `rows = 1..=8`, `hc_count = 4`,
    /// `hc_lowrank = 256`. Uses PDL to overlap weight streaming with `input_mix_down`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused CUDA kernel signature"
    )]
    pub fn hc_up_mix_bf16(
        &self,
        stream: &Arc<CudaStream>,
        up_w: &impl DeviceIn<bf16>,
        down: &impl DeviceIn<bf16>,
        inj_logits: Option<&CudaSlice<bf16>>,
        hyper_normed: &impl DeviceIn<bf16>,
        inj_w: Option<&mut CudaSlice<f32>>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        pdl: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=8).contains(&rows),
            "hc_up_mix_bf16 supports rows 1..=8, got {rows}"
        );
        let up_w = up_w.view();
        let down = down.view();
        let hyper_normed = hyper_normed.view();
        let mut mixed = mixed.view_mut();
        ensure!(
            up_w.len() == 4 * hidden * 256,
            "hc_up_mix_bf16 up_w len {} != {}",
            up_w.len(),
            4 * hidden * 256
        );
        ensure!(down.len() >= rows * 256);
        ensure!(hyper_normed.len() >= rows * 4 * hidden);
        ensure!(mixed.len() >= rows * hidden);

        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(hidden.div_ceil(8))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let inj_logits_ptr = inj_logits.map_or(0u64, |b| b.device_ptr(stream).0);
        let inj_weights_ptr = inj_w.map_or(0u64, |b| b.device_ptr_mut(stream).0);
        let mut args = KernelArgs::default();
        args.ptr(&up_w, stream)
            .ptr(&down, stream)
            .u64(inj_logits_ptr)
            .ptr(&hyper_normed, stream)
            .u64(inj_weights_ptr)
            .ptr_mut(&mut mixed, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(hidden)?)
            .i32(i32::from(pdl));
        // SAFETY: shapes validated above; kernel reads only read-only `up_w` before `pdl_wait()`.
        unsafe {
            if pdl {
                args.launch_pdl(stream, &self.hc_up_mix_bf16, cfg)?;
            } else {
                args.launch(stream, &self.hc_up_mix_bf16, cfg)?;
            }
        }
        Ok(())
    }

    /// Dequantizes CPU-staged FP8 PLE rows from a small pinned `HostMapped` buffer into `out`.
    ///
    /// # Errors
    ///
    /// Returns an error if kernel launch or dimension conversion fails.
    pub fn ple_dequant_staged_fp8(
        &self,
        stream: &Arc<CudaStream>,
        staged_fp8: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        out: &mut impl DeviceOut<bf16>,
        total_elems: usize,
    ) -> anyhow::Result<()> {
        if total_elems == 0 {
            return Ok(());
        }
        let staged = staged_fp8.view();
        let mut out = out.view_mut();
        let total_i = i32::try_from(total_elems)?;
        let ctas = total_elems.div_ceil(4).div_ceil(256);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(ctas)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `staged` and `out` hold at least `total_elems` elements for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_dequant_staged_fp8)
                .arg(&staged)
                .arg(&ple_weight_scale)
                .arg(&mut out)
                .arg(&total_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Copies CPU-staged BF16 PLE rows from a small pinned `HostMapped` buffer into `out`.
    ///
    /// # Errors
    ///
    /// Returns an error if kernel launch or dimension conversion fails.
    pub fn ple_copy_staged_bf16(
        &self,
        stream: &Arc<CudaStream>,
        staged_bf16: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total_elems: usize,
    ) -> anyhow::Result<()> {
        if total_elems == 0 {
            return Ok(());
        }
        let staged = staged_bf16.view();
        let mut out = out.view_mut();
        let total_i = i32::try_from(total_elems)?;
        let ctas = total_elems.div_ceil(8).div_ceil(256);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(ctas)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `staged` and `out` hold at least `total_elems` elements for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_copy_staged_bf16)
                .arg(&staged)
                .arg(&mut out)
                .arg(&total_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gathers hashed n-gram embeddings from host-mapped FP8 table and updates 2-token history.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_fp8(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &mut CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
            block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            if rows > 8 && ple_head_dim == 128 {
                let ctas = (rows * ngram_heads).div_ceil(4).min(16);
                let vec_cfg = LaunchConfig {
                    grid_dim: (u32::try_from(ctas)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                };
                stream
                    .launch_builder(&self.ple_gather_fp8_vec4)
                    .arg(&ple_table)
                    .arg(&ple_weight_scale)
                    .arg(&token_ids)
                    .arg(&*token_hist)
                    .arg(multipliers)
                    .arg(head_vocab_sizes)
                    .arg(head_offsets)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&hpn_i)
                    .arg(&eos_id)
                    .launch(vec_cfg)?;
            } else {
                let null_ptr = 0u64;
                stream
                    .launch_builder(&self.ple_gather_fp8)
                    .arg(&ple_table)
                    .arg(&ple_weight_scale)
                    .arg(&token_ids)
                    .arg(&*token_hist)
                    .arg(multipliers)
                    .arg(head_vocab_sizes)
                    .arg(head_offsets)
                    .arg(&mut out)
                    .arg(&null_ptr)
                    .arg(&rows_i)
                    .arg(&hpn_i)
                    .arg(&phd_i)
                    .arg(&eos_id)
                    .launch(cfg)?;
            }
            stream
                .launch_builder(&self.ple_update_hist)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(&rows_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// PLE dot-product sqrt-signed gating across all `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gate(
        &self,
        stream: &Arc<CudaStream>,
        key_normed: &impl DeviceIn<bf16>,
        query_normed: &impl DeviceIn<bf16>,
        value: &impl DeviceIn<bf16>,
        gated_value: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let key_normed = key_normed.view();
        let query_normed = query_normed.view();
        let value = value.view();
        let mut gated_value = gated_value.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows * hc_count)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.ple_gate)
                .arg(&key_normed)
                .arg(&query_normed)
                .arg(&value)
                .arg(&mut gated_value)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// PLE dilated causal depthwise conv1d (`k=4, d=3`) + SiLU + residual add into `hidden_states`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            if rows > 16 {
                let par_cfg = LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(8))?,
                        u32::try_from(channels.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                };
                stream
                    .launch_builder(&self.ple_dilated_conv_add_parallel)
                    .arg(&mut hidden_states)
                    .arg(&gated_value)
                    .arg(&x_normed)
                    .arg(weight)
                    .arg(&*conv_state)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(par_cfg)?;
                stream
                    .launch_builder(&self.ple_dilated_conv_update_state)
                    .arg(&x_normed)
                    .arg(conv_state)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(cfg)?;
            } else {
                stream
                    .launch_builder(&self.ple_dilated_conv_add)
                    .arg(&mut hidden_states)
                    .arg(&gated_value)
                    .arg(&x_normed)
                    .arg(weight)
                    .arg(conv_state)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }

    /// Gated DeltaNet causal depthwise conv1d (`k=4`) + SiLU, updating `conv_state`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let ch_blocks = u32::try_from(channels.div_ceil(BLOCK_256 as usize))?;
        if rows > 1 {
            let par_ch_blocks = if channels.is_multiple_of(8) {
                u32::try_from((channels / 8).div_ceil(BLOCK_256 as usize))?
            } else {
                ch_blocks
            };
            // SAFETY: parallel read-only pass over `conv_state` followed by state update.
            unsafe {
                stream
                    .launch_builder(&self.gdn_conv1d_silu_parallel)
                    .arg(&x)
                    .arg(weight)
                    .arg(&*conv_state)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(32))?, par_ch_blocks, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.gdn_conv1d_update_state)
                    .arg(&x)
                    .arg(conv_state)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (ch_blocks, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (ch_blocks, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&x, stream)
                .ptr(weight, stream)
                .ptr_mut(conv_state, stream)
                .ptr_mut(&mut out, stream)
                .i32(rows_i)
                .i32(ch_i);
            // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.gdn_conv1d_silu, cfg)?;
            }
        }
        Ok(())
    }

    /// Exact register-resident F32 gated delta rule recurrence for decode or prefill.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        if rows >= 32 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: state is `[value_heads, 128, 128]` F32 and outputs are sized for `rows`.
            unsafe {
                stream
                    .launch_builder(&self.gdn_prefill_chunk32)
                    .arg(&conv_qkv)
                    .arg(&b_in)
                    .arg(&a_in)
                    .arg(a_log)
                    .arg(dt_bias)
                    .arg(state)
                    .arg(&mut core_out)
                    .arg(&rows_i)
                    .arg(&key_heads_i)
                    .arg(&value_heads_i)
                    .launch(cfg)?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(value_heads * 8)?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&conv_qkv, stream)
                .ptr(&b_in, stream)
                .ptr(&a_in, stream)
                .ptr(a_log, stream)
                .ptr(dt_bias, stream)
                .ptr_mut(state, stream)
                .ptr_mut(&mut core_out, stream)
                .i32(rows_i)
                .i32(key_heads_i)
                .i32(value_heads_i);
            // SAFETY: state is `[value_heads, 128, 128]` F32; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.gdn_recurrence, cfg)?;
            }
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core Gated DeltaNet prefill (`rows >= 64`).
    ///
    /// Decouples intra-chunk WY setup (`qwen4_gdn_chunk64_wy`) and output (`qwen4_gdn_chunk64_out`)
    /// across `(ceil(rows / 64), value_heads)` parallel CTAs from the slim 3-GEMM/chunk state
    /// scan (`qwen4_gdn_chunk64_state`). Falls back to [`Self::gdn_recurrence`] when `rows < 64`
    /// or scratch capacity is exceeded.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature plus reusable Chunk-64 scratch"
    )]
    pub fn gdn_prefill_chunk64(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        if rows < 64
            || rows > scratch.max_rows
            || key_heads != scratch.key_heads
            || value_heads != scratch.value_heads
        {
            return self.gdn_recurrence(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                state,
                core_out,
                rows,
                key_heads,
                value_heads,
            );
        }
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let num_chunks = u32::try_from(rows.div_ceil(64))?;
        let vh_u32 = u32::try_from(value_heads)?;
        // SAFETY: scratch buffers are sized for `max_rows >= rows` and exact `key_heads`/`value_heads`.
        unsafe {
            stream
                .launch_builder(&self.gdn_chunk64_wy)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(&mut scratch.q_norm)
                .arg(&mut scratch.k_norm)
                .arg(&mut scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.gamma)
                .arg(&mut scratch.exp_g)
                .arg(&mut scratch.exp_tail)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 50_176,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_state)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.qs)
                .arg(&scratch.exp_g)
                .arg(&scratch.exp_tail)
                .arg(state)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_out)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.u)
                .arg(&scratch.qs)
                .arg(&scratch.gamma)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Gated RMSNorm (`norm(x) * weight * act(gate)`) for Gated DeltaNet output.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_gated(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let gate = gate.view();
        let mut out = out.view_mut();
        let cfg = if total_heads >= 128 {
            LaunchConfig {
                grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (u32::try_from(total_heads)?, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let th_i = i32::try_from(total_heads)?;
        let sig_i = i32::from(use_sigmoid);
        if total_heads >= 1024 {
            let vec_cfg = LaunchConfig {
                grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&x, stream)
                .ptr(&gate, stream)
                .ptr(weight, stream)
                .ptr_mut(&mut out, stream)
                .u64(0)
                .u64(0)
                .i32(th_i)
                .f32(eps)
                .i32(sig_i);
            // SAFETY: 4 warps/CTA, 1 warp per 128-dim head with uint2 coalesced loads/stores;
            // only read-only `weight` is preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.rms_norm_gated_vec4, vec_cfg)?;
            }
            return Ok(());
        }
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&gate, stream)
            .ptr(weight, stream)
            .ptr_mut(&mut out, stream)
            .i32(th_i)
            .f32(eps)
            .i32(sig_i);
        // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.rms_norm_gated, cfg)?;
        }
        Ok(())
    }

    /// Fused prefill `rms_norm_gated` directly into MXFP8 `(x_q, x_s)` (skipping BF16 output
    /// DRAM write when followed immediately by FP8 `out_proj` on `sm_120a`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_gated_mxfp8(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        x_q: &mut CudaViewMut<'_, u8>,
        x_s: &mut CudaViewMut<'_, u8>,
        total_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let gate = gate.view();
        let vec_cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let th_i = i32::try_from(total_heads)?;
        let sig_i = i32::from(use_sigmoid);
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&gate, stream)
            .ptr(weight, stream)
            .u64(0)
            .ptr_mut(x_q, stream)
            .ptr_mut(x_s, stream)
            .i32(th_i)
            .f32(eps)
            .i32(sig_i);
        // SAFETY: `x_q` / `x_s` sized for `total_heads * 128` MXFP8 values and scales;
        // only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.rms_norm_gated_vec4, vec_cfg)?;
        }
        Ok(())
    }

    /// Scatters `[count, hidden]` BF16 visual embeddings into `dst[(dst_row..dst_row+count), 0..hc_count, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA scatter kernel signature"
    )]
    pub fn scatter_hyper(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst: &mut impl DeviceOut<bf16>,
        dst_row: usize,
        count: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(hidden.is_multiple_of(8));
        let src = src.view();
        let mut dst = dst.view_mut();
        ensure!(src.len() >= count * hidden);
        ensure!(dst.len() >= (dst_row + count) * hc_count * hidden);
        let dst_row_i = i32::try_from(dst_row)?;
        let count_i = i32::try_from(count)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(count)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: slice lengths validated above; hidden is a multiple of 8 for uint4 access.
        unsafe {
            stream
                .launch_builder(&self.scatter_hyper)
                .arg(&src)
                .arg(&mut dst)
                .arg(&dst_row_i)
                .arg(&count_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Splits Q/gate, applies QK norm + partial RoPE, and stores K & V into KV cache.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_cache: &mut CudaSlice<bf16>,
        v_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_mrope(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_cache,
            v_cache,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_mrope(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_cache: &mut CudaSlice<bf16>,
        v_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
        // SAFETY: KV caches are sized for capacity >= pos + rows.
        unsafe {
            stream
                .launch_builder(&self.qsa_prep_kv)
                .arg(&q_proj_out)
                .arg(&k_proj_out)
                .arg(&v_proj_out)
                .arg(q_norm_w)
                .arg(k_norm_w)
                .arg(&mut q_out)
                .arg(&mut gate_out)
                .arg(k_cache)
                .arg(v_cache)
                .arg(start_pos_ptr)
                .arg(&bp_addr)
                .arg(&rd_addr)
                .arg(&mt)
                .arg(&mh)
                .arg(&mw)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Updates QSA indexer compressed keys and prepares indexer queries; runs top-k selection
    /// when `run_select` is true.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_indexer(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx_out: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        self.qsa_indexer_mrope(
            stream,
            idx_qk,
            q_ln_w,
            k_ln_w,
            q_idx_out,
            idx_tail,
            k_comp_cache,
            selected_groups,
            score_scratch,
            start_pos_ptr,
            None,
            rows,
            group_budget,
            max_groups,
            eps,
            rope_theta,
            run_select,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_indexer_mrope(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx_out: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_indexer_mrope_raw(
            stream,
            idx_qk,
            q_ln_w,
            k_ln_w,
            q_idx_out,
            idx_tail,
            k_comp_ptr,
            false,
            selected_groups,
            score_scratch,
            start_pos_ptr,
            mrope,
            rows,
            group_budget,
            max_groups,
            eps,
            rope_theta,
            run_select,
        )
    }

    /// Raw-pointer variant of [`Self::qsa_indexer_mrope`] supporting both BF16 (`idx_fp8 = false`)
    /// and packed 8-group FP8 (`idx_fp8 = true`) compressed indexer key caches.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE and FP8 indexer cache"
    )]
    pub fn qsa_indexer_mrope_raw(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx_out: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: buffers sized for `rows` and `max_groups`.
        unsafe {
            if run_select && rows < 4 && mrope.is_none() {
                let fused_cfg = LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4 + 1)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut fused_args = KernelArgs::default();
                fused_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr(k_ln_w, stream)
                    .ptr_mut(&mut *q_idx_out, stream)
                    .ptr_mut(idx_tail, stream)
                    .u64(k_comp_ptr)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr)
                    .i32(rows_i)
                    .f32(eps)
                    .f32(rope_theta);
                let fused_fn = if idx_fp8 {
                    &self.qsa_indexer_prep_q_update_k_fp8
                } else {
                    &self.qsa_indexer_prep_q_update_k
                };
                fused_args.launch_pdl(stream, fused_fn, fused_cfg)?;
            } else {
                let use_prefill = rows > 16 || mrope.is_some();
                let mut prep_args = KernelArgs::default();
                prep_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr_mut(&mut *q_idx_out, stream)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr);
                if use_prefill {
                    let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
                    prep_args.u64(mt).u64(mh).u64(mw);
                }
                prep_args.i32(rows_i).f32(eps).f32(rope_theta);
                if use_prefill {
                    let prep_cfg = LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    prep_args.launch(stream, &self.qsa_indexer_prep_q_prefill, prep_cfg)?;
                } else {
                    let prep_cfg = LaunchConfig {
                        grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    prep_args.launch_pdl(stream, &self.qsa_indexer_prep_q, prep_cfg)?;
                }
                self.qsa_indexer_update_k_only_mrope_raw(
                    stream,
                    &idx_qk,
                    k_ln_w,
                    idx_tail,
                    k_comp_ptr,
                    idx_fp8,
                    start_pos_ptr,
                    mrope,
                    rows,
                    eps,
                    rope_theta,
                )?;
            }
            if run_select {
                self.launch_qsa_indexer_select(
                    stream,
                    q_idx_out,
                    k_comp_ptr,
                    idx_fp8,
                    selected_groups,
                    score_scratch,
                    start_pos_ptr,
                    rows,
                    group_budget,
                    max_groups,
                )?;
            }
        }
        Ok(())
    }

    /// Updates QSA indexer compressed keys only (skips `qsa_indexer_prep_q` when in dense mode
    /// `pos + rows <= indexer_budget` where top-k group selection does not run).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_only(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_indexer_update_k_only_mrope_raw(
            stream,
            idx_qk,
            k_ln_w,
            idx_tail,
            k_comp_ptr,
            false,
            start_pos_ptr,
            None,
            rows,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE and FP8 indexer cache"
    )]
    pub fn qsa_indexer_update_k_only_mrope_raw(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        start_pos_ptr: &CudaSlice<i32>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: buffers sized for `rows` and `max_groups`.
        unsafe {
            if rows >= 4 || mrope.is_some() {
                let (mt, mh, mw, base_i) = if let Some(m) = mrope {
                    (
                        m.full_t.device_ptr(stream).0,
                        m.full_h.device_ptr(stream).0,
                        m.full_w.device_ptr(stream).0,
                        i32::try_from(m.base_pos)?,
                    )
                } else {
                    (0u64, 0u64, 0u64, 0i32)
                };
                let max_groups_in_chunk = u32::try_from(rows.div_ceil(4) + 1)?;
                let groups_fn = if idx_fp8 {
                    &self.qsa_indexer_update_k_groups_fp8
                } else {
                    &self.qsa_indexer_update_k_groups
                };
                stream
                    .launch_builder(groups_fn)
                    .arg(&idx_qk)
                    .arg(k_ln_w)
                    .arg(&*idx_tail)
                    .arg(&k_comp_ptr)
                    .arg(start_pos_ptr)
                    .arg(&rd_addr)
                    .arg(&mt)
                    .arg(&mh)
                    .arg(&mw)
                    .arg(&base_i)
                    .arg(&rows_i)
                    .arg(&eps)
                    .arg(&rope_theta)
                    .launch(LaunchConfig {
                        grid_dim: (max_groups_in_chunk, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.qsa_indexer_update_tail)
                    .arg(&idx_qk)
                    .arg(idx_tail)
                    .arg(start_pos_ptr)
                    .arg(&rows_i)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            } else {
                let upd_cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut upd_args = KernelArgs::default();
                upd_args
                    .ptr(&idx_qk, stream)
                    .ptr(k_ln_w, stream)
                    .ptr_mut(idx_tail, stream)
                    .u64(k_comp_ptr)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr)
                    .i32(rows_i)
                    .f32(eps)
                    .f32(rope_theta);
                let upd_fn = if idx_fp8 {
                    &self.laminar.qwen4_qsa_indexer_update_k_fp8
                } else {
                    &self.laminar.qwen4_qsa_indexer_update_k
                };
                upd_args.launch_pdl(stream, upd_fn, upd_cfg)?;
            }
        }
        Ok(())
    }

    /// Launches the 2-stage parallel QSA indexer scorer + 1024-thread radix top-k selector.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    fn launch_qsa_indexer_select(
        &self,
        stream: &Arc<CudaStream>,
        q_idx: &CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
    ) -> anyhow::Result<()> {
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let g_blocks = u32::try_from(max_groups.div_ceil(16).clamp(1, 1024))?;
        let score_rows = (score_scratch.len() / max_groups.max(1)).max(1);
        let score_tc_fn = if idx_fp8 {
            &self.qsa_indexer_score_tc_fp8
        } else {
            &self.qsa_indexer_score_tc
        };
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_fp8
        } else {
            &self.qsa_indexer_score
        };
        let mut r0 = 0usize;
        while r0 < rows {
            let tile = (rows - r0).min(score_rows);
            let row_off_i = i32::try_from(r0)?;
            let tile_i = i32::try_from(tile)?;
            let q_tile = q_idx.slice(r0 * 512..(r0 + tile) * 512);
            let mut sel_tile =
                selected_groups.slice_mut(r0 * group_budget..(r0 + tile) * group_budget);
            // SAFETY: `score_scratch` holds `[score_rows, max_groups]`, `q_tile` holds
            // `[tile, 512]`, `sel_tile` holds `[tile, group_budget]`, and `k_comp_ptr` holds
            // `[max_groups]` in BF16 or packed 8-group FP8 superblocks.
            unsafe {
                if tile >= 16 {
                    let g_blocks_tc = u32::try_from(max_groups.div_ceil(64).clamp(1, 512))?;
                    let y_blocks_tc = u32::try_from(tile.div_ceil(16))?;
                    stream
                        .launch_builder(score_tc_fn)
                        .arg(&q_tile)
                        .arg(&k_comp_ptr)
                        .arg(&mut *score_scratch)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (g_blocks_tc, y_blocks_tc, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else {
                    let y_blocks = u32::try_from(tile.div_ceil(8))?;
                    let mut score_args = KernelArgs::default();
                    score_args
                        .ptr(&q_tile, stream)
                        .u64(k_comp_ptr)
                        .ptr_mut(&mut *score_scratch, stream)
                        .ptr(start_pos_ptr, stream)
                        .i32(row_off_i)
                        .i32(tile_i)
                        .i32(gb_i)
                        .i32(mg_i);
                    score_args.launch_pdl(
                        stream,
                        score_fn,
                        LaunchConfig {
                            grid_dim: (g_blocks, y_blocks, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )?;
                }
                let mut topk_args = KernelArgs::default();
                topk_args
                    .ptr(&*score_scratch, stream)
                    .ptr_mut(&mut sel_tile, stream)
                    .ptr(start_pos_ptr, stream)
                    .i32(row_off_i)
                    .i32(tile_i)
                    .i32(gb_i)
                    .i32(mg_i);
                topk_args.launch_pdl(
                    stream,
                    &self.qsa_indexer_topk,
                    LaunchConfig {
                        grid_dim: (u32::try_from(tile)?, 1, 1),
                        block_dim: (BLOCK_1024, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            }
            r0 += tile;
        }
        Ok(())
    }

    /// QSA Q/gate split + QK norm + partial RoPE + per-32-element group FP8-E4M3 KV store.
    ///
    /// Works identically on GPU VRAM and [`crate::gpu::HostMapped`] pinned host RAM.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_fp8_mrope(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            mrope,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    /// Prepares QSA queries and quantizes K/V per-32-element group to packed NVFP4 (E2M1)
    /// + BF16 scales (`128 B` packed per KV head, halving host RAM & PCIe traffic).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_nvfp4(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_nvfp4_mrope(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            mrope,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared launcher for FP8 and NVFP4 QSA KV prep"
    )]
    fn qsa_prep_kv_quant(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
        nvfp4: bool,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let use_prefill = rows > 32 || mrope.is_some();
        let (func, cfg) = if use_prefill {
            (
                if nvfp4 {
                    &self.qsa_prep_kv_nvfp4_prefill
                } else {
                    &self.qsa_prep_kv_fp8_prefill
                },
                LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        } else {
            (
                if nvfp4 {
                    &self.qsa_prep_kv_nvfp4
                } else {
                    &self.laminar.qwen4_qsa_prep_kv_fp8
                },
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(num_q_heads + num_kv_heads)?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: FP8/NVFP4 KV caches are sized for capacity >= pos + rows.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr_mut(k_quant, stream)
                .ptr_mut(k_scales, stream)
                .ptr_mut(v_quant, stream)
                .ptr_mut(v_scales, stream)
                .ptr(start_pos_ptr, stream);
            if use_prefill {
                let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
                args.u64(rd_addr).u64(mt).u64(mh).u64(mw);
            } else {
                if let Some(bp) = branch_parent_ptr {
                    args.ptr(bp, stream);
                } else {
                    args.u64(0u64);
                }
                args.u64(rd_addr);
            }
            args.i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            if use_prefill {
                args.launch(stream, func, cfg)?;
            } else {
                args.launch_pdl(stream, func, cfg)?;
            }
        }
        Ok(())
    }

    /// Fused QSA `prep_kv_fp8` + `indexer_update_k` for small dense batches (`rows <= 16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused QSA KV prep + indexer key update CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_idx_k_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        idx_qk: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        idx_k_ln_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_prep_kv_idx_k_fp8_raw(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            idx_qk,
            q_norm_w,
            k_norm_w,
            idx_k_ln_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            idx_tail,
            k_comp_ptr,
            false,
            start_pos_ptr,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    /// Raw-pointer variant of [`Self::qsa_prep_kv_idx_k_fp8`] supporting both BF16 and FP8
    /// compressed indexer key caches.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused QSA KV prep + indexer key update CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_idx_k_fp8_raw(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        idx_qk: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        idx_k_ln_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let idx_qk = idx_qk.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(num_q_heads + num_kv_heads + 1)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        let func = if idx_fp8 {
            &self.qsa_prep_kv_idx_k_fp8_idxfp8
        } else {
            &self.qsa_prep_kv_idx_k_fp8
        };
        // SAFETY: FP8 KV and indexer buffers cover `pos + rows`; only read-only norm weights
        // are loaded before `pdl_wait()`.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(&idx_qk, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr(idx_k_ln_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr_mut(k_quant, stream)
                .ptr_mut(k_scales, stream)
                .ptr_mut(v_quant, stream)
                .ptr_mut(v_scales, stream)
                .ptr_mut(idx_tail, stream)
                .u64(k_comp_ptr)
                .ptr(start_pos_ptr, stream)
                .u64(rd_addr)
                .i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// QSA causal GQA + fused `* sigmoid(gate)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_attention(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_cache: &CudaSlice<bf16>,
        v_cache: &CudaSlice<bf16>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        // SAFETY: KV cache capacity >= pos + rows.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention)
                .arg(&q)
                .arg(&gate)
                .arg(k_cache)
                .arg(v_cache)
                .arg(selected_groups)
                .arg(&mut attn_out)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&gb_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    fn qsa_sparse_gqa8_launch(
        &self,
        rows: usize,
        num_kv_heads: usize,
        use_q4: bool,
    ) -> anyhow::Result<(&CudaFunction, LaunchConfig)> {
        let (func, br, block) = if use_q4 {
            (&self.qsa_attention_fp8_sparse_q4_gqa8, 4usize, BLOCK_128)
        } else {
            (&self.qsa_attention_fp8_sparse_q8_gqa8, 8usize, BLOCK_256)
        };
        Ok((
            func,
            LaunchConfig {
                grid_dim: (
                    u32::try_from(rows.div_ceil(br))?,
                    u32::try_from(num_kv_heads)?,
                    1,
                ),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            },
        ))
    }

    /// QSA causal GQA + fused `* sigmoid(gate)` over per-32-element group FP8-E4M3 KV caches.
    ///
    /// Works identically on GPU VRAM and [`crate::gpu::HostMapped`] pinned host RAM.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_attention_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        let zero_off_i = 0i32;
        let null_ptr = 0u64;
        // SAFETY: FP8 KV caches are sized for capacity >= pos + rows.
        unsafe {
            if rows >= 16 && num_q_heads == num_kv_heads * 8 {
                // Past `2x` the sparse group budget (`pos > group_budget * 8`, e.g. > 4K tokens),
                // `Br = 4` (`q4`) shrinks the per-CTA union of selected groups and boosts occupancy
                // from 2 -> 3 CTAs/SM, cutting long-context sparse prefill attention latency.
                let use_q4 = start_pos_hint.is_some_and(|p| p + rows > group_budget * 8);
                let (func, cfg) = if rows >= 32 && group_budget > 0 {
                    self.qsa_sparse_gqa8_launch(rows, num_kv_heads, use_q4)?
                } else if rows >= 32 {
                    (
                        &self.qsa_attention_fp8_staged_gqa8,
                        LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, u32::try_from(num_kv_heads)?, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )
                } else {
                    (
                        &self.qsa_attention_fp8_staged_gqa4,
                        LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, u32::try_from(num_kv_heads * 2)?, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )
                };
                stream
                    .launch_builder(func)
                    .arg(&q)
                    .arg(&gate)
                    .arg(k_quant)
                    .arg(k_scales)
                    .arg(v_quant)
                    .arg(v_scales)
                    .arg(selected_groups)
                    .arg(selected_groups)
                    .arg(&null_ptr)
                    .arg(&mut attn_out)
                    .arg(start_pos_ptr)
                    .arg(&zero_off_i)
                    .arg(&rows_i)
                    .arg(&nq_i)
                    .arg(&nkv_i)
                    .arg(&gb_i)
                    .launch(cfg)?;
            } else {
                let cfg = LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                };
                stream
                    .launch_builder(&self.qsa_attention_fp8)
                    .arg(&q)
                    .arg(&gate)
                    .arg(k_quant)
                    .arg(k_scales)
                    .arg(v_quant)
                    .arg(v_scales)
                    .arg(selected_groups)
                    .arg(&mut attn_out)
                    .arg(start_pos_ptr)
                    .arg(&rows_i)
                    .arg(&nq_i)
                    .arg(&nkv_i)
                    .arg(&gb_i)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }

    /// Multi-row dense causal FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 8`, `Bc = 32`).
    ///
    /// Caller must ensure every row in the chunk is dense (`start_pos + rows <= group_budget * 4`)
    /// and `num_q_heads == num_kv_heads * 8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_attention_fp8_dense(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            num_q_heads == num_kv_heads * 8,
            "qsa_attention_fp8_dense requires GQA-8"
        );
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        // SAFETY: FP8 KV caches are sized for capacity >= pos + rows; dense chunk has no selection.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention_fp8_dense_gqa8)
                .arg(&q)
                .arg(&gate)
                .arg(k_quant)
                .arg(k_scales)
                .arg(v_quant)
                .arg(v_scales)
                .arg(&mut attn_out)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(8))?,
                        u32::try_from(num_kv_heads)?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Split-KV Tensor Core GQA-8 QSA attention for small batches (`rows <= split.max_rows`)
    /// over GPU FP8-E4M3 KV caches. Uses a fixed `32`-split reduction across `rows = 1..=8` so
    /// single-token decode and speculative verify are bit-exact row-invariant.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the split-KV CUDA kernel signature"
    )]
    pub fn qsa_attention_fp8_split(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= split.max_rows
                && num_q_heads == split.num_q_heads
                && num_q_heads == num_kv_heads * 8,
            "qsa_attention_fp8_split requires rows <= {} and GQA-8 with {} Q heads",
            split.max_rows,
            split.num_q_heads
        );
        let q = q.view();
        let gate = gate.view();
        let selected_groups = selected_groups.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        let zero_off_i = 0i32;
        let null_ptr = 0u64;
        // SAFETY: `split` buffers hold `[max_rows, num_q_heads, 64]` partials; KV caches cover `pos + rows`.
        unsafe {
            let mut split_args = KernelArgs::default();
            split_args
                .ptr(&q, stream)
                .ptr(k_quant, stream)
                .ptr(k_scales, stream)
                .ptr(v_quant, stream)
                .ptr(v_scales, stream)
                .ptr(&selected_groups, stream)
                .ptr(&selected_groups, stream)
                .u64(null_ptr)
                .ptr_mut(&mut split.part_m, stream)
                .ptr_mut(&mut split.part_l, stream)
                .ptr_mut(&mut split.part_o, stream)
                .ptr(start_pos_ptr, stream);
            if let Some(bp) = branch_parent_ptr {
                split_args.ptr(bp, stream);
            } else {
                split_args.u64(null_ptr);
            }
            split_args
                .i32(zero_off_i)
                .i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .i32(gb_i);
            split_args.launch_pdl(
                stream,
                &self.laminar.qwen4_qsa_attention_fp8_split_gqa8,
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(num_kv_heads)?,
                        u32::try_from(QsaSplitScratch::SPLITS)?,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                stream,
                (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 8),
                &split.part_m,
                &split.part_l,
                &split.part_o,
                &gate,
                &mut attn_out,
                rows_i,
                nq_i,
            )?;
        }
        Ok(())
    }

    /// Staged GPU-L2 QSA attention for `HostMapped` FP8-g32 KV caches.
    ///
    /// Deduplicates the active selected groups into `stage` so each selected KV token crosses PCIe
    /// once instead of once per Q head × row. Uses stateless SMEM dedup for `rows <= 8` (100%
    /// CUDA-graph safe for decode/verify) and wide epoch-stamped dedup + GQA-4/GQA-8 shared-KV
    /// attention for prefill chunks (`rows > 8`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the staged QSA CUDA kernel arguments and tile/dedup dispatch"
    )]
    pub fn qsa_attention_fp8_host_staged(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_host_staged_impl(
            stream,
            q,
            gate,
            k_quant_host,
            k_scales_host,
            v_quant_host,
            v_scales_host,
            selected_groups,
            stage,
            attn_out,
            start_pos_ptr,
            start_pos_hint,
            rows,
            num_q_heads,
            num_kv_heads,
            group_budget,
            dense_chunk,
            false,
        )
    }

    /// Staged NVFP4 host-KV QSA attention: streams packed 4-bit E2M1 K/V from `HostMapped` RAM
    /// at half PCIe bandwidth, unpacks E2M1 -> bit-exact E4M3 into `stage`, and runs the existing
    /// FP8 GPU attention kernels.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the staged host-KV QSA attention pipeline"
    )]
    pub fn qsa_attention_nvfp4_host_staged(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_host_staged_impl(
            stream,
            q,
            gate,
            k_quant_host,
            k_scales_host,
            v_quant_host,
            v_scales_host,
            selected_groups,
            stage,
            attn_out,
            start_pos_ptr,
            start_pos_hint,
            rows,
            num_q_heads,
            num_kv_heads,
            group_budget,
            dense_chunk,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared staged host-KV pipeline for FP8 and NVFP4"
    )]
    fn qsa_attention_host_staged_impl(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
        nvfp4: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            num_kv_heads == 2 && group_budget <= 512,
            "staged FP8 host KV requires num_kv_heads=2 and group_budget<=512"
        );
        let q_view = q.view();
        let gate_view = gate.view();
        let sel_view = selected_groups.view();
        let mut out_view = attn_out.view_mut();
        let q_dim = num_q_heads * 256;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;

        let max_remap_rows = (stage.remapped_sel.len() / group_budget.max(1)).max(8);
        let tile_size = if start_pos_hint.is_none() && rows > 8 && rows <= 32 {
            // Keep `w = 9..=32` speculative verify graphs on 8-row tiles so `qsa_stage_dedup_groups`
            // (stateless SMEM hash table) and `stage.split` remain 100% CUDA-graph-safe.
            8
        } else if dense_chunk || rows <= 8 {
            rows
        } else if let Some(sp) = start_pos_hint
            && (sp + rows) <= stage.max_stage_groups * 4
        {
            // While total prefix tokens <= stage.max_stage_groups * 4 (up to 128K), the entire
            // prefill chunk fits in one single staging pass with zero overflow risk.
            rows.min(max_remap_rows)
        } else {
            (stage.max_stage_groups / group_budget.max(1))
                .max(8)
                .min(max_remap_rows)
        };
        let mut r0 = 0usize;
        while r0 < rows {
            let tile = (rows - r0).min(tile_size);
            let row_off_i = i32::try_from(r0)?;
            let tile_i = i32::try_from(tile)?;
            let q_slice = q_view.slice(r0 * q_dim..(r0 + tile) * q_dim);
            let gate_slice = gate_view.slice(r0 * q_dim..(r0 + tile) * q_dim);
            let sel_slice = sel_view.slice(r0 * group_budget..(r0 + tile) * group_budget);
            let mut out_slice = out_view.slice_mut(r0 * q_dim..(r0 + tile) * q_dim);

            // SAFETY: `tile <= 8` uses the stateless SMEM hash table (`<= 4096` entries);
            // `tile > 8` uses epoch-stamped global dedup with `unique_groups` bounded by
            // `MAX_STAGE_GROUPS` (`16,384`); in dense mode `start_pos + rows <= 2048 + max_chunk`.
            unsafe {
                if !dense_chunk {
                    if tile <= 8 {
                        stream
                            .launch_builder(&self.qsa_stage_dedup_groups)
                            .arg(&sel_slice)
                            .arg(&mut stage.unique_groups)
                            .arg(&mut stage.remapped_sel)
                            .arg(&mut stage.num_unique_dev)
                            .arg(start_pos_ptr)
                            .arg(&row_off_i)
                            .arg(&tile_i)
                            .arg(&gb_i)
                            .launch(LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (BLOCK_256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    } else {
                        if stage.epoch == u32::MAX {
                            stream.memset_zeros(&mut stage.epoch_stamp)?;
                            stage.epoch = 1;
                        } else {
                            stage.epoch += 1;
                        }
                        let epoch = stage.epoch;
                        stream
                            .launch_builder(&self.qsa_stage_dedup_groups_wide)
                            .arg(&sel_slice)
                            .arg(&mut stage.unique_groups)
                            .arg(&mut stage.remapped_sel)
                            .arg(&mut stage.num_unique_dev)
                            .arg(&mut stage.epoch_stamp)
                            .arg(&mut stage.group_to_slot)
                            .arg(start_pos_ptr)
                            .arg(&row_off_i)
                            .arg(&tile_i)
                            .arg(&gb_i)
                            .arg(&epoch)
                            .launch(LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1024, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                let stage_fn = if nvfp4 {
                    &self.qsa_stage_kv_nvfp4
                } else {
                    &self.qsa_stage_kv_fp8
                };
                stream
                    .launch_builder(stage_fn)
                    .arg(k_quant_host)
                    .arg(k_scales_host)
                    .arg(v_quant_host)
                    .arg(v_scales_host)
                    .arg(&mut stage.k_q)
                    .arg(&mut stage.k_s)
                    .arg(&mut stage.v_q)
                    .arg(&mut stage.v_s)
                    .arg(&stage.unique_groups)
                    .arg(&stage.num_unique_dev)
                    .arg(start_pos_ptr)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .launch(LaunchConfig {
                        grid_dim: (256, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                if tile >= 32 && num_q_heads == num_kv_heads * 8 && group_budget > 0 {
                    let use_q4 = start_pos_hint.is_some_and(|p| p + r0 + tile > group_budget * 8);
                    let (qsa_fn, qsa_cfg) =
                        self.qsa_sparse_gqa8_launch(tile, num_kv_heads, use_q4)?;
                    stream
                        .launch_builder(qsa_fn)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(qsa_cfg)?;
                } else if tile >= 16 && num_q_heads == num_kv_heads * 8 {
                    stream
                        .launch_builder(&self.qsa_attention_fp8_staged_gqa4)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, u32::try_from(num_kv_heads * 2)?, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else if tile <= stage.split.max_rows
                    && num_q_heads == stage.split.num_q_heads
                    && num_q_heads == num_kv_heads * 8
                {
                    let null_ptr = 0u64;
                    let mut sp_args = KernelArgs::default();
                    sp_args
                        .ptr(&q_slice, stream)
                        .ptr(&stage.k_q, stream)
                        .ptr(&stage.k_s, stream)
                        .ptr(&stage.v_q, stream)
                        .ptr(&stage.v_s, stream)
                        .ptr(&sel_slice, stream)
                        .ptr(&stage.remapped_sel, stream)
                        .ptr(&stage.num_unique_dev, stream)
                        .ptr_mut(&mut stage.split.part_m, stream)
                        .ptr_mut(&mut stage.split.part_l, stream)
                        .ptr_mut(&mut stage.split.part_o, stream)
                        .ptr(start_pos_ptr, stream)
                        .u64(null_ptr)
                        .i32(row_off_i)
                        .i32(tile_i)
                        .i32(nq_i)
                        .i32(nkv_i)
                        .i32(gb_i);
                    let sp_cfg = LaunchConfig {
                        grid_dim: (
                            u32::try_from(tile)?,
                            u32::try_from(num_kv_heads)?,
                            u32::try_from(QsaSplitScratch::SPLITS)?,
                        ),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    sp_args.launch_pdl(
                        stream,
                        &self.laminar.qwen4_qsa_attention_fp8_split_gqa8,
                        sp_cfg,
                    )?;
                    self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                        stream,
                        (u32::try_from(tile)?, u32::try_from(num_q_heads)?, 8),
                        &stage.split.part_m,
                        &stage.split.part_l,
                        &stage.split.part_o,
                        &gate_slice,
                        &mut out_slice,
                        tile_i,
                        nq_i,
                    )?;
                } else {
                    stream
                        .launch_builder(&self.qsa_attention_fp8_staged)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, u32::try_from(num_q_heads)?, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            r0 += tile;
        }
        Ok(())
    }

    /// Softmax top-k MoE router.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn moe_router(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        rows: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        ensure!(num_experts <= 256);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let norm_i = i32::from(norm_topk);
        if num_experts == 256 && top_k <= 16 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&logits, stream)
                .ptr_mut(topk_ids, stream)
                .ptr_mut(topk_weights, stream)
                .i32(rows_i)
                .i32(tk_i)
                .i32(norm_i);
            // SAFETY: output buffers sized for `rows * top_k`, `logits` has `rows * 256` bf16s.
            unsafe {
                args.launch_pdl(stream, &self.moe_router_256, cfg)?;
            }
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ne_i = i32::try_from(num_experts)?;
        // SAFETY: output buffers sized for `rows * top_k`.
        unsafe {
            stream
                .launch_builder(&self.moe_router)
                .arg(&logits)
                .arg(topk_ids)
                .arg(topk_weights)
                .arg(&rows_i)
                .arg(&ne_i)
                .arg(&tk_i)
                .arg(&norm_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Elementwise SwiGLU: `silu(gate) * up`.
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: &impl DeviceIn<bf16>,
        up: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total: usize,
    ) -> anyhow::Result<()> {
        let gate = gate.view();
        let up = up.view();
        let mut out = out.view_mut();
        let grid_x = if total.is_multiple_of(8) {
            (total / 8).div_ceil(BLOCK_256 as usize)
        } else {
            total.div_ceil(BLOCK_256 as usize)
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(grid_x)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let total_i = i32::try_from(total)?;
        let mut args = KernelArgs::default();
        args.ptr(&gate, stream)
            .ptr(&up, stream)
            .ptr_mut(&mut out, stream)
            .i32(total_i);
        // SAFETY: buffers sized for `total`; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.swiglu, cfg)?;
        }
        Ok(())
    }

    /// ModelOpt NVFP4 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two expert MLP CUDA kernels"
    )]
    pub fn experts_nvfp4(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        self.experts_nvfp4_with_wait(
            stream,
            x,
            topk_ids,
            topk_weights,
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
            mid,
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            inter,
            hidden,
            None,
        )
    }

    /// ModelOpt NVFP4 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`, optionally
    /// waiting on `shared_ready` right before the down+combine kernel reads `shared_out` so the
    /// independent shared expert can run concurrently on an auxiliary stream during `gate_up`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the two expert MLP CUDA kernels plus optional side-stream sync event"
    )]
    pub fn experts_nvfp4_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        let down_tiles = hidden.div_ceil(4);
        if rows == 1 {
            let gu_cfg = LaunchConfig {
                grid_dim: (u32::try_from((top_k * inter).div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut gu_args = KernelArgs::default();
            gu_args
                .ptr(&x, stream)
                .ptr(topk_ids, stream)
                .ptr(gate_w, stream)
                .ptr(gate_s, stream)
                .ptr(gate_s2, stream)
                .ptr(up_w, stream)
                .ptr(up_s, stream)
                .ptr(up_s2, stream)
                .ptr_mut(&mut *mid, stream)
                .i32(tk_i)
                .i32(inter_i)
                .i32(hidden_i);

            // SAFETY: decode-specialized PDL launches with verified dimensions; no pre-wait global loads.
            unsafe {
                gu_args.launch_pdl(
                    stream,
                    &self.laminar.qwen4_experts_gate_up_nvfp4_decode,
                    gu_cfg,
                )?;
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            self.laminar
                .launch_stdlib_qwen4_experts_down_combine_nvfp4_decode(
                    stream,
                    (u32::try_from(down_tiles)?, 1, 1),
                    &*mid,
                    topk_ids,
                    topk_weights,
                    down_w,
                    down_s,
                    down_s2,
                    &shared_out,
                    &shared_gate,
                    &mut out,
                    tk_i,
                    inter_i,
                    hidden_i,
                )?;
        } else {
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows * top_k)?,
                            u32::try_from(inter.div_ceil(4))?,
                            1,
                        ),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_down_combine_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(down_s2)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, u32::try_from(down_tiles)?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Signals the host CPU AVX-512 MoE worker pool to evaluate `num_slots` routed experts
    /// (`topk_ids[start_slot..start_slot+num_slots]`) for a `B=1` decode layer.
    ///
    /// Safe inside CUDA graphs: increments `seq_counter` on-device before ringing `req_seq`.
    ///
    /// # Errors
    ///
    /// Returns an error if arguments exceed `i32` bounds or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "doorbell send forwards input activations, routing buffers, and layer descriptors"
    )]
    pub fn cpu_moe_doorbell_send(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        seq_counter: &mut CudaSlice<u32>,
        doorbell: &mut CudaSlice<u8>,
        layer_idx: usize,
        start_slot: usize,
        num_slots: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(topk_ids, stream)
            .ptr(topk_weights, stream)
            .ptr_mut(seq_counter, stream)
            .ptr_mut(doorbell, stream)
            .i32(i32::try_from(layer_idx)?)
            .i32(i32::try_from(start_slot)?)
            .i32(i32::try_from(num_slots)?)
            .i32(i32::try_from(inter)?)
            .i32(i32::try_from(hidden)?);
        // SAFETY: `pdl_wait()` precedes all global loads in `qwen4_cpu_moe_doorbell_send`.
        unsafe { args.launch_pdl(stream, &self.cpu_moe_doorbell_send, cfg) }
    }

    /// Spins on the host CPU AVX-512 MoE doorbell completion (`done_seq == *seq_counter`) and
    /// combines the CPU routed-expert output with `sigmoid(shared_gate) * shared_out` (or adds
    /// onto an existing GPU partial `out` when `accumulate_out` is `true`).
    ///
    /// # Errors
    ///
    /// Returns an error if `hidden` exceeds `i32` bounds or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "combines CPU doorbell output with shared-expert buffers or partial GPU output"
    )]
    pub fn cpu_moe_wait_combine(
        &self,
        stream: &Arc<CudaStream>,
        seq_counter: &CudaSlice<u32>,
        doorbell: &CudaSlice<u8>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        hidden: usize,
        accumulate_out: bool,
    ) -> anyhow::Result<()> {
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let hidden_i = i32::try_from(hidden)?;
        let accum_i = i32::from(accumulate_out);
        // SAFETY: `seq_counter` and `doorbell` are valid device-mapped allocations.
        unsafe {
            stream
                .launch_builder(&self.cpu_moe_wait_combine)
                .arg(seq_counter)
                .arg(doorbell)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&hidden_i)
                .arg(&accum_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Fused multi-row (`rows = 2..=8`, `num_experts = 256`, `top_k = 8`) softmax top-k router +
    /// ascending-ID expert deduplication for [`Self::experts_nvfp4_dedup`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused router + dedup CUDA kernel signature"
    )]
    pub fn moe_router_dedup_256(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        dedup_meta: &mut CudaSlice<u32>,
        dedup_count: &mut CudaSlice<i32>,
        rows: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (2..=64).contains(&rows),
            "moe_router_dedup_256 requires rows in 2..=64"
        );
        let logits = logits.view();
        ensure!(logits.len() >= rows * 256);
        ensure!(topk_ids.len() >= rows * 8 && topk_weights.len() >= rows * 8);
        let max_unique = (rows * 8).min(256);
        ensure!(dedup_meta.len() >= max_unique * 12 && dedup_count.len() >= 2);
        let rows_i = i32::try_from(rows)?;
        let norm_i = i32::from(norm_topk);
        let block_threads = u32::try_from(rows.clamp(8, 32) * 32)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&logits, stream)
            .ptr_mut(topk_ids, stream)
            .ptr_mut(topk_weights, stream)
            .ptr_mut(dedup_meta, stream)
            .ptr_mut(dedup_count, stream)
            .i32(rows_i)
            .i32(norm_i);
        // SAFETY: buffer shapes validated above; no pre-wait global loads.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_moe_router_dedup_256, cfg)?;
        }
        Ok(())
    }

    /// Deduplicated multi-row (`rows = 2..=8`, `hidden = 2048`, `inter = 512`, `top_k = 8`) NVFP4
    /// routed expert MLP + deterministic slot-order combine + fused shared expert add.
    /// Bit-exact match with `rows == 1` [`Self::experts_nvfp4`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the three deduplicated expert MLP CUDA kernels"
    )]
    pub fn experts_nvfp4_dedup(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        dedup_meta: &CudaSlice<u32>,
        dedup_count: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        down_part: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        self.experts_nvfp4_dedup_with_wait(
            stream,
            x,
            dedup_meta,
            dedup_count,
            topk_weights,
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
            mid,
            down_part,
            shared_out,
            shared_gate,
            out,
            rows,
            inter,
            hidden,
            None,
            false,
        )
    }

    /// Deduplicated multi-row NVFP4 routed expert MLP with optional `shared_ready` wait right
    /// before `experts_reduce_shared` reads `shared_out`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the three deduplicated expert MLP CUDA kernels plus SIMT/MMA dispatch and optional sync event"
    )]
    pub fn experts_nvfp4_dedup_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        dedup_meta: &CudaSlice<u32>,
        dedup_count: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        down_part: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
        exact_simt: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (2..=64).contains(&rows) && hidden == 2048 && inter == 512,
            "experts_nvfp4_dedup requires rows in 2..=64, hidden=2048, inter=512"
        );
        ensure!(dedup_count.len() >= 2, "dedup_count requires >= 2 entries");
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let max_unique = u32::try_from((rows * 8).min(256))?;
        let rows_i = i32::try_from(rows)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        let red_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(hidden / 256)?, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*down_part, stream)
            .ptr(topk_weights, stream)
            .ptr(&shared_out, stream)
            .ptr(&shared_gate, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i);
        // For `rows <= 8`, wait for forked `shared_out` BEFORE `experts_gate_up` (shared expert
        // finishes ~4 us ahead of `moe_router_dedup`) so `gate_up -> down -> reduce_shared` forms
        // an unbroken 3-kernel PDL chain. For `rows > 8`, shared expert (`ceil(rows/16)` strips)
        // takes longer than the 1-CTA router, so defer waiting until right before `reduce_shared`
        // so `experts_gate_up` and `experts_down` overlap fully with the shared expert on `aux_stream`.
        if rows <= 8
            && let Some(ev) = shared_ready
        {
            stream.wait(ev)?;
        }
        let dn_grid = (u32::try_from(hidden / 32)?, max_unique, 1);
        if rows <= 8 || (exact_simt && rows <= 32) {
            // Keep `rows <= 8` (and `exact_simt` speculative verify up to `w = 32`) on pure SIMT
            // for 100% 0-ULP parity with `B = 1` (and faster than mma16 on `MTP_FUSED_R16`).
            let gu_grid = (u32::try_from(inter / 8)?, max_unique, 1);
            self.laminar.launch_qwen4_experts_gate_up_nvfp4_dedup(
                stream,
                gu_grid,
                &x,
                dedup_meta,
                dedup_count,
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                mid,
                inter_i,
                hidden_i,
            )?;
            self.laminar.launch_qwen4_experts_down_nvfp4_dedup(
                stream,
                dn_grid,
                &*mid,
                dedup_meta,
                dedup_count,
                down_w,
                down_s,
                down_s2,
                down_part,
                inter_i,
                hidden_i,
            )?;
        } else {
            let gu_grid = (u32::try_from(inter / 32)?, max_unique, 1);
            if rows <= 16 {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma16(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma16(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            } else if rows <= 32 {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma32(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma32(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            } else {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma64(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma64(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            }
        }
        if rows > 8
            && let Some(ev) = shared_ready
        {
            stream.wait(ev)?;
        }
        // SAFETY: buffer shapes validated above; `shared_out` is visible before `experts_reduce_shared`.
        unsafe {
            red_args.launch_pdl(stream, &self.experts_reduce_shared, red_cfg)?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, draft_tokens[0..k], optional leaf_token]` and writes
    /// `pos_dev[0] = start_pos` and `branch_parent_dev[0] = branch_parent` in a single GPU launch.
    /// When `last_draft_tok` is `Some`, also reads its scalar token into both `draft_tokens[k - 1]`
    /// and `verify_tokens[k]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_mtp_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_mtp_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_tokens: &mut CudaSlice<u32>,
        last_draft_tok: Option<&CudaSlice<u32>>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        branch_parent_dev: Option<&mut CudaSlice<i32>>,
        start_pos: usize,
        k: usize,
        leaf_token: Option<u32>,
        branch_parent: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k + usize::from(leaf_token.is_some()) <= 31,
            "pack_mtp_verify_tokens supports k + leaf <= 31, got k={k} leaf={}",
            leaf_token.is_some()
        );
        let start_pos_i = i32::try_from(start_pos)?;
        let k_i = i32::try_from(k)?;
        let has_leaf_i = i32::from(leaf_token.is_some());
        let leaf_tok = leaf_token.unwrap_or(0u32);
        let bp_i = i32::try_from(branch_parent)?;
        let bp_ptr = branch_parent_dev.map_or(0u64, |b| b.device_ptr_mut(stream).0);
        let last_ptr = last_draft_tok.map_or(0u64, |t| t.device_ptr(stream).0);
        let mut args = KernelArgs::default();
        args.u32(root_token)
            .ptr_mut(draft_tokens, stream)
            .u64(last_ptr)
            .ptr_mut(verify_tokens, stream)
            .ptr_mut(pos_dev, stream)
            .u64(bp_ptr)
            .i32(start_pos_i)
            .i32(k_i)
            .i32(has_leaf_i)
            .u32(leaf_tok)
            .i32(bp_i);
        // SAFETY: `qwen4_pack_mtp_verify_tokens` waits on PDL before all global loads/stores;
        // `verify_tokens` holds `>= k + 1 + has_leaf`, `draft_tokens >= k`, `pos_dev >= 1`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.pack_mtp_verify_tokens,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// Single-kernel inter-draft chaining for MTP Phase A: copies `hyper_out -> hyper_in`,
    /// feeds `pending_t1_tok -> token_ids[0]`, optionally writes `draft_tokens[prev_draft_slot]`,
    /// and updates `mtp_pos_dev` + optional `mtp_sample_pos_dev`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_mtp_chain_step CUDA kernel signature"
    )]
    pub fn mtp_chain_step(
        &self,
        stream: &Arc<CudaStream>,
        hyper_out: &CudaSlice<bf16>,
        hyper_in: &mut impl DeviceOut<bf16>,
        pending_t1_tok: &CudaSlice<u32>,
        token_ids: &mut impl DeviceOut<u32>,
        draft_tokens: Option<&mut CudaSlice<u32>>,
        mtp_pos_dev: &mut CudaSlice<i32>,
        mtp_sample_pos_dev: Option<&mut CudaSlice<i32>>,
        hc_h: usize,
        prev_draft_slot: Option<usize>,
        cur_mtp_pos: usize,
        cur_sample_pos: usize,
        rope_delta: i32,
    ) -> anyhow::Result<()> {
        let mut hyper_in = hyper_in.view_mut();
        let mut token_ids = token_ids.view_mut();
        ensure!(hyper_out.len() >= hc_h && hyper_in.len() >= hc_h && hc_h.is_multiple_of(8));
        let hc_h_i = i32::try_from(hc_h)?;
        let prev_slot_i = match prev_draft_slot {
            Some(s) => i32::try_from(s)?,
            None => -1,
        };
        let cur_mtp_pos_i = i32::try_from(cur_mtp_pos)?;
        let cur_sample_pos_i = i32::try_from(cur_sample_pos)?;
        let draft_ptr = draft_tokens.map_or(0u64, |d| d.device_ptr_mut(stream).0);
        let sample_pos_ptr = mtp_sample_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mut args = KernelArgs::default();
        args.ptr(hyper_out, stream)
            .ptr_mut(&mut hyper_in, stream)
            .ptr(pending_t1_tok, stream)
            .ptr_mut(&mut token_ids, stream)
            .u64(draft_ptr)
            .ptr_mut(mtp_pos_dev, stream)
            .u64(sample_pos_ptr)
            .i32(hc_h_i)
            .i32(prev_slot_i)
            .i32(cur_mtp_pos_i)
            .i32(cur_sample_pos_i)
            .i32(rope_delta);
        // SAFETY: `qwen4_mtp_chain_step` executes `pdl_wait()` before all global accesses;
        // `hyper_out`/`hyper_in` hold `>= hc_h` (8-aligned), `token_ids >= 1`, `mtp_pos_dev >= 2`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.mtp_chain_step,
                LaunchConfig {
                    grid_dim: (4, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// GPU-side speculative acceptance + Phase C input staging (1 warp, PDL-chained after verify).
    /// Writes `slot_dev[0] = accepted`, updates `ple_hist_out[0..2]`, populates `token_ids_out`
    /// and MTP position buffers for zero-copy `MTP_FUSED`, and packs `[accepted, keep, emitted...,
    /// optional last_conf_bits]` into `accept_out_dev[0..11]` for a single 44-byte D2H readback.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_spec_accept CUDA kernel signature"
    )]
    pub fn spec_accept(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_tokens: &CudaSlice<u32>,
        target_preds_ptr: u64,
        last_conf_dev: Option<&CudaSlice<f32>>,
        drafted: usize,
        old_pos: usize,
        post0_mtp_pos: usize,
        rope_delta: i32,
        ple_hist: [i64; 2],
        slot_dev: &mut CudaSlice<i32>,
        ple_hist_out: &mut CudaSlice<i64>,
        token_ids_out: &mut CudaSlice<u32>,
        mtp_pos_dev: Option<&mut CudaSlice<i32>>,
        mtp_sample_pos_dev: Option<&mut CudaSlice<i32>>,
        accept_out_dev: &mut CudaSlice<u32>,
    ) -> anyhow::Result<()> {
        ensure!(
            drafted <= 7,
            "spec_accept supports drafted <= 7, got {drafted}"
        );
        ensure!(accept_out_dev.len() >= 11 && !slot_dev.is_empty() && ple_hist_out.len() >= 2);
        let drafted_i = i32::try_from(drafted)?;
        let old_pos_i = i32::try_from(old_pos)?;
        let post0_i = i32::try_from(post0_mtp_pos)?;
        let last_conf_ptr = last_conf_dev.map_or(0u64, |c| c.device_ptr(stream).0);
        let mtp_pos_ptr = mtp_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mtp_sample_ptr = mtp_sample_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mut args = KernelArgs::default();
        args.u32(root_token)
            .ptr(draft_tokens, stream)
            .u64(target_preds_ptr)
            .u64(last_conf_ptr)
            .i32(drafted_i)
            .i32(old_pos_i)
            .i32(post0_i)
            .i32(rope_delta)
            .u64(ple_hist[0].cast_unsigned())
            .u64(ple_hist[1].cast_unsigned())
            .ptr_mut(slot_dev, stream)
            .ptr_mut(ple_hist_out, stream)
            .ptr_mut(token_ids_out, stream)
            .u64(mtp_pos_ptr)
            .u64(mtp_sample_ptr)
            .ptr_mut(accept_out_dev, stream);
        // SAFETY: `qwen4_spec_accept` executes `pdl_wait()` before all global accesses;
        // `target_preds_ptr` points to >= `drafted + 1` u32/i32 tokens, `draft_tokens >= drafted`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.spec_accept,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// Single-launch batched QSA `idx_tail` + PLE `conv` + PLE `token_hist` post-verify commit.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_qsa_ple_commit_batch CUDA kernel signature"
    )]
    pub fn qsa_ple_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        qsa_ptrs: Option<&CudaSlice<u64>>,
        num_qsa: usize,
        qsa_tail_elems: usize,
        ple_ptrs: Option<&CudaSlice<u64>>,
        num_ple: usize,
        ple_conv_elems: usize,
        ple_hist_dev: Option<&CudaSlice<i64>>,
        slot: usize,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        let total_blocks = num_qsa + num_ple * 8;
        if total_blocks == 0 {
            return Ok(());
        }
        let qsa_ptr = qsa_ptrs.map_or(0u64, |p| p.device_ptr(stream).0);
        let ple_ptr = ple_ptrs.map_or(0u64, |p| p.device_ptr(stream).0);
        let ple_hist_ptr = ple_hist_dev.map_or(0u64, |p| p.device_ptr(stream).0);
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let num_qsa_i = i32::try_from(num_qsa)?;
        let qsa_elems_i = i32::try_from(qsa_tail_elems)?;
        let num_ple_i = i32::try_from(num_ple)?;
        let ple_elems_i = i32::try_from(ple_conv_elems)?;
        let slot_i = i32::try_from(slot)?;
        // SAFETY: pointer tables validated at construction against live QSA/PLE layer states.
        unsafe {
            stream
                .launch_builder(&self.qsa_ple_commit_batch)
                .arg(&qsa_ptr)
                .arg(&num_qsa_i)
                .arg(&qsa_elems_i)
                .arg(&ple_ptr)
                .arg(&num_ple_i)
                .arg(&ple_elems_i)
                .arg(&ple_hist_ptr)
                .arg(&slot_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, draft_ids[0..k]]` and sets `pos_dev[0] = start_pos`
    /// on GPU so DFlash 2 draft and target verify CUDA graphs execute back-to-back without
    /// a mid-round host synchronization.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_ids: &CudaSlice<i32>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        start_pos: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(k <= 31, "pack_verify_tokens supports k <= 31, got {k}");
        let start_pos_i = i32::try_from(start_pos)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: `verify_tokens` has >= `k + 1` elements, `draft_ids` >= `k`, `pos_dev` >= 1.
        unsafe {
            stream
                .launch_builder(&self.pack_verify_tokens)
                .arg(&root_token)
                .arg(draft_ids)
                .arg(verify_tokens)
                .arg(pos_dev)
                .arg(&start_pos_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, *t1_ptr, tail_ids[0..tail_k]]` and sets
    /// `pos_dev[0] = start_pos` on GPU for zero-sync DMTP verify.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_dmtp_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_dmtp_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        t1_ptr: &CudaSlice<u32>,
        tail_ids: &CudaSlice<i32>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        start_pos: usize,
        tail_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            tail_k <= 30,
            "pack_dmtp_verify_tokens supports tail_k <= 30, got {tail_k}"
        );
        let start_pos_i = i32::try_from(start_pos)?;
        let tail_k_i = i32::try_from(tail_k)?;
        // SAFETY: buffer lengths cover `[0..2 + tail_k]` and `pos_dev[0]`.
        unsafe {
            stream
                .launch_builder(&self.pack_dmtp_verify_tokens)
                .arg(&root_token)
                .arg(t1_ptr)
                .arg(tail_ids)
                .arg(verify_tokens)
                .arg(pos_dev)
                .arg(&start_pos_i)
                .arg(&tail_k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Greedy argmax over `[vocab]` BF16 logits into `out_id[0]`.
    pub fn argmax_bf16(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        out_id: &mut CudaSlice<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: `logits` has `vocab` elements and `out_id` has >= 1 element.
        unsafe {
            stream
                .launch_builder(&self.argmax_bf16)
                .arg(&logits)
                .arg(out_id)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Adds `delta` to a single device `i32` counter.
    pub fn add_i32(
        &self,
        stream: &Arc<CudaStream>,
        ptr: &mut CudaSlice<i32>,
        delta: i32,
    ) -> anyhow::Result<()> {
        // SAFETY: `ptr` has >= 1 element.
        unsafe {
            stream
                .launch_builder(&self.add_i32)
                .arg(ptr)
                .arg(&delta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Quantizes a BF16 `[rows, k]` matrix into per-row E4M3 FP8 (`q`) + F32 scales (`scale`).
    pub fn quantize_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_q: &mut impl DeviceOut<u8>,
        dst_scale: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let mut dst_q = dst_q.view_mut();
        let mut dst_scale = dst_scale.view_mut();
        ensure!(
            k > 0 && k.is_multiple_of(16),
            "FP8 GEMV requires k % 16 == 0, got {k}"
        );
        ensure!(src.len() == rows * k && dst_q.len() == rows * k && dst_scale.len() == rows);
        let rows_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.quantize_fp8_rows)
                .arg(&src)
                .arg(&mut dst_q)
                .arg(&mut dst_scale)
                .arg(&rows_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Applies per-row input scales and per-column weight scales to an F32 GEMM buffer:
    /// `out[r, c] = bf16(raw[r, c] * x_scale[r] * w_scale[c])`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn scale_f32_to_bf16(
        &self,
        stream: &Arc<CudaStream>,
        raw: &impl DeviceIn<f32>,
        x_scale: &impl DeviceIn<f32>,
        w_scale: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
    ) -> anyhow::Result<()> {
        let raw = raw.view();
        let x_scale = x_scale.view();
        let w_scale = w_scale.view();
        let mut out = out.view_mut();
        ensure!(
            raw.len() >= m * n && x_scale.len() >= m && w_scale.len() >= n && out.len() >= m * n
        );
        let total = m * n;
        if total == 0 {
            return Ok(());
        }
        let m_i = i32::try_from(m)?;
        let n_i = i32::try_from(n)?;
        let grid = u32::try_from(total.div_ceil(BLOCK_256 as usize))?;
        // SAFETY: buffer lengths validated above.
        unsafe {
            stream
                .launch_builder(&self.scale_f32_to_bf16)
                .arg(&raw)
                .arg(&x_scale)
                .arg(&w_scale)
                .arg(&mut out)
                .arg(&m_i)
                .arg(&n_i)
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Decode (B=1) FP8-E4M3 GEMV: `out[n] = bf16(scale[n] * dot(w[n, :], x[:]))`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gemv_fp8(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(k > 0 && k.is_multiple_of(16) && k <= 8192);
        ensure!(w.len() == n * k && scale.len() == n && x.len() == k && out.len() == n);
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        let smem = u32::try_from(k * 2)?;
        let (rows_per_warp, block_dim, rows_per_block) = if n >= 4096 {
            (4i32, BLOCK_128, 16usize)
        } else if n <= 1024 {
            (1i32, 32u32, 1usize)
        } else {
            (1i32, BLOCK_128, 4usize)
        };
        // SAFETY: shapes and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.gemv_fp8)
                .arg(w)
                .arg(scale)
                .arg(&x)
                .arg(&mut out)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&rows_per_warp)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.div_ceil(rows_per_block))?, 1, 1),
                    block_dim: (block_dim, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    }

    /// Small-batch (`rows` in `2..=8`) FP8-E4M3 GEMV: `out[r, n] = bf16(scale[n] * dot(w[n, :], x[r, :]))`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gemv_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(
            (1..=8).contains(&rows),
            "gemv_fp8_rows requires 1..=8 rows, got {rows}"
        );
        ensure!(k > 0 && k.is_multiple_of(16));
        ensure!(
            w.len() == n * k && scale.len() == n && x.len() == rows * k && out.len() == rows * n
        );
        let rows_i = i32::try_from(rows)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        let (block_dim, warps) = if n <= 1024 {
            (32u32, 1usize)
        } else {
            (BLOCK_128, 4usize)
        };
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.gemv_fp8_rows)
                .arg(w)
                .arg(scale)
                .arg(&x)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.div_ceil(warps))?, 1, 1),
                    block_dim: (block_dim, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Small-N (`n <= 64`), small-batch (`rows in 1..=8`) BF16 GEMV with bit-exact reduction
    /// order across `rows = 1..=8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn tiny_gemv_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<bf16>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(
            (1..=8).contains(&rows),
            "tiny_gemv_bf16_rows requires 1..=8 rows, got {rows}"
        );
        ensure!(k > 0 && k.is_multiple_of(8));
        ensure!(w.len() == n * k && x.len() == rows * k && out.len() == rows * n);
        let rows_i = i32::try_from(rows)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.tiny_gemv_bf16_rows)
                .arg(w)
                .arg(&x)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Gathers token embeddings from `embed` without HC expansion (`[rows, hidden]`).
    pub fn embed_only(
        &self,
        stream: &Arc<CudaStream>,
        embed: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let embed = embed.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        ensure!(out.len() >= rows * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        // SAFETY: shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.embed_only)
                .arg(&embed)
                .arg(&token_ids)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Fuses MTP projected hidden streams (`[rows, hc_count, hidden]`) + projected embedding (`[rows, hidden]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn mtp_fuse_add(
        &self,
        stream: &Arc<CudaStream>,
        h_proj: &impl DeviceIn<bf16>,
        e_proj: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let h_proj = h_proj.view();
        let e_proj = e_proj.view();
        let mut out = out.view_mut();
        let hc_hidden = hc_count * hidden;
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: shapes checked by caller.
        unsafe {
            stream
                .launch_builder(&self.mtp_fuse_add)
                .arg(&h_proj)
                .arg(&e_proj)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(hc_hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Per-row FP8 routed experts + shared expert fusion for MTP (`rows >= 1`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the MTP expert kernel arguments"
    )]
    pub fn mtp_experts_fp8(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_q: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_q: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_q: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        // SAFETY: shapes validated by MTP loader/model allocation.
        unsafe {
            stream
                .launch_builder(&self.mtp_experts_gate_up_fp8)
                .arg(&x)
                .arg(topk_ids)
                .arg(gate_q)
                .arg(gate_s)
                .arg(up_q)
                .arg(up_s)
                .arg(&mut *mid)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&inter_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows * top_k)?,
                        u32::try_from(inter.div_ceil(4))?,
                        1,
                    ),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.mtp_experts_down_combine_fp8)
                .arg(&*mid)
                .arg(topk_ids)
                .arg(topk_weights)
                .arg(down_q)
                .arg(down_s)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&inter_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Batched greedy argmax over `[rows, vocab]` BF16 logits into `out_ids[rows]`.
    pub fn argmax_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let mut out_ids = out_ids.view_mut();
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: `logits` has `rows * vocab` elements and `out_ids` has >= `rows`.
        if vocab <= 256 {
            unsafe {
                stream
                    .launch_builder(&self.argmax_bf16_rows_small)
                    .arg(&logits)
                    .arg(&mut out_ids)
                    .arg(&rows_i)
                    .arg(&vocab_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            unsafe {
                stream
                    .launch_builder(&self.argmax_bf16_rows)
                    .arg(&logits)
                    .arg(&mut out_ids)
                    .arg(&rows_i)
                    .arg(&vocab_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// PDL reduction of `[rows, stride]` (val, idx) partials from `LinearRows::run_argmax` into
    /// `out_ids[rows]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn argmax_partials(
        &self,
        stream: &Arc<CudaStream>,
        vals: &impl DeviceIn<f32>,
        idxs: &impl DeviceIn<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        count: usize,
        stride: usize,
    ) -> anyhow::Result<()> {
        self.laminar.launch_qwen4_argmax_partials(
            stream,
            (u32::try_from(rows)?, 1, 1),
            vals,
            idxs,
            out_ids,
            i32::try_from(rows)?,
            i32::try_from(count)?,
            i32::try_from(stride)?,
        )
    }

    /// Quantizes BF16 routed experts `[experts, rows_per_expert, k]` into ModelOpt Four-Over-Six
    /// NVFP4 (`dst_w[experts, rows, k/2]`, `dst_s[experts, rows, k/16]`, `dst_s2[experts]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_experts(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        experts: usize,
        rows_per_expert: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_experts k={k} must be a multiple of 16"
        );
        let src = src.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let e_i = i32::try_from(experts)?;
        let r_i = i32::try_from(rows_per_expert)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_experts);
        b.arg(&src)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&e_i)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[experts, rows_per_expert, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(experts)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Quantizes BF16 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_rows_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_rows_bf16 k={k} must be a multiple of 16"
        );
        let src = src.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let r_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_rows_bf16);
        b.arg(&src)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[rows, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Quantizes per-row FP8-E4M3 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_rows_fp8(
        &self,
        stream: &Arc<CudaStream>,
        src_q: &impl DeviceIn<u8>,
        src_s: &impl DeviceIn<f32>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_rows_fp8 k={k} must be a multiple of 16"
        );
        let src_q = src_q.view();
        let src_s = src_s.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let r_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_rows_fp8);
        b.arg(&src_q)
            .arg(&src_s)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[rows, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) + exact full-vocab argmax and top-1
    /// softmax probability (`out_conf[0]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_1row_conf(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        partial_vals2: &mut CudaSlice<f32>,
        partial_idxs2: &mut CudaSlice<i32>,
        partial_sum_exp: &mut CudaSlice<f32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        out_meta: &mut CudaSlice<u32>,
        vocab: usize,
        shortlist: Option<(usize, usize)>,
    ) -> anyhow::Result<()> {
        let (head_limit, tail_start) = match shortlist {
            Some((h_lim, t_start)) if h_lim < vocab && t_start <= vocab && h_lim <= t_start => {
                (h_lim, t_start)
            }
            _ => (vocab, vocab),
        };
        let tiles = head_limit.div_ceil(16) + (vocab - tail_start).div_ceil(16);
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_argmax_1row requires K=2048");
        ensure!(
            partial_vals.len() >= tiles
                && partial_idxs.len() >= tiles
                && partial_vals2.len() >= tiles
                && partial_idxs2.len() >= tiles
                && partial_sum_exp.len() >= tiles
                && out_meta.len() >= 4
        );

        self.laminar.launch_qwen4_lm_head_nvfp4_argmax_1row(
            stream,
            (u32::try_from(tiles)?, 1, 1),
            w,
            s,
            s2,
            &x,
            partial_vals,
            partial_idxs,
            partial_vals2,
            partial_idxs2,
            partial_sum_exp,
            i32::try_from(vocab)?,
            i32::try_from(head_limit)?,
            i32::try_from(tail_start)?,
        )?;

        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*partial_vals, stream)
            .ptr(&*partial_idxs, stream)
            .ptr(&*partial_vals2, stream)
            .ptr(&*partial_idxs2, stream)
            .ptr(&*partial_sum_exp, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .ptr_mut(out_meta, stream)
            .i32(i32::try_from(tiles)?);
        let red_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: partials hold `tiles` elements written by the preceding PDL kernel.
        unsafe {
            red_args.launch_pdl(stream, &self.argmax_partials_conf, red_cfg)?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) + single-CTA coupled Gumbel-max
    /// sampler (`temperature`, `top_k`, `top_p`, `min_p`, `seed`, `sample_pos_dev[0]`).
    ///
    /// Supports either a static two-range shortlist (`shortlist = Some((head_limit, tail_start))`)
    /// or full vocabulary (`shortlist = None`), or an optional dynamic candidate ID buffer
    /// (`cand_ids = Some((buf, count))`) for clustered draft heads (FlashHead).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures for fused sampled LM head"
    )]
    pub fn lm_head_nvfp4_sample_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        cand_ids: Option<(&CudaSlice<i32>, usize)>,
        compact_logits: &mut CudaSlice<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        race_cfg: &CudaSlice<u32>,
        sample_pos_dev: &CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        vocab: usize,
        shortlist: Option<(usize, usize)>,
    ) -> anyhow::Result<()> {
        let (head_limit, tail_start, cand_count, tiles) = if let Some((buf, count)) = cand_ids {
            ensure!(count > 0 && buf.len() >= count, "invalid cand_ids buffer");
            (vocab, vocab, count, count.div_ceil(16))
        } else {
            let (h_lim, t_start) = match shortlist {
                Some((h_lim, t_start)) if h_lim < vocab && t_start <= vocab && h_lim <= t_start => {
                    (h_lim, t_start)
                }
                _ => (vocab, vocab),
            };
            let tiles = h_lim.div_ceil(16) + (vocab - t_start).div_ceil(16);
            (h_lim, t_start, 0, tiles)
        };
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_sample_1row requires K=2048");
        ensure!(
            compact_logits.len() >= tiles * 16 && partial_vals.len() >= tiles,
            "compact_logits ({}) / partial_vals ({}) too small for {tiles} tiles",
            compact_logits.len(),
            partial_vals.len()
        );
        ensure!(race_cfg.len() >= 8, "race_cfg requires 8 u32 words");

        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut *compact_logits, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(head_limit)?)
            .i32(i32::try_from(tail_start)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: only read-only weights `(w, s, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_logits_1row, head_cfg)?;
        }

        let mut samp_args = KernelArgs::default();
        samp_args
            .ptr(&*compact_logits, stream)
            .ptr(&*partial_vals, stream);
        if let Some((buf, _)) = cand_ids {
            samp_args.ptr(buf, stream);
        } else {
            samp_args.u64(0);
        }
        samp_args
            .ptr(race_cfg, stream)
            .ptr(sample_pos_dev, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .i32(i32::try_from(tiles)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(head_limit)?)
            .i32(i32::try_from(tail_start)?)
            .i32(i32::try_from(cand_count)?);
        let samp_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_sample_compact_1row` executes `pdl_wait()` before all global loads.
        unsafe {
            samp_args.launch_pdl(stream, &self.sample_compact_1row, samp_cfg)?;
        }
        Ok(())
    }

    /// Dequantizes NVFP4 `[rows, 2048]` rows into unit-L2-normalized BF16 rows on GPU.
    pub fn dequant_nvfp4_unit_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        out_unit: &mut CudaSlice<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(out_unit.len() >= rows * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i32 = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.dequant_nvfp4_unit_rows);
        launch.arg(w).arg(s).arg(s2).arg(out_unit).arg(&rows_i32);
        // SAFETY: buffer sizes validated for `[rows, 2048]`.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// L2-normalizes BF16 `[rows, 2048]` rows into unit-norm BF16 rows on GPU.
    pub fn unit_norm_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        out_unit: &mut CudaSlice<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(src.len() >= rows * 2048 && out_unit.len() >= rows * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i32 = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.unit_norm_bf16_rows);
        launch.arg(src).arg(out_unit).arg(&rows_i32);
        // SAFETY: buffer sizes validated for `[rows, 2048]`.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// Gathers `n` BF16 rows of width 2048 from `src` by `row_ids[0..n)`.
    pub fn gather_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        row_ids: &impl DeviceIn<u32>,
        dst: &mut impl DeviceOut<bf16>,
        n: usize,
    ) -> anyhow::Result<()> {
        let row_ids = row_ids.view();
        let mut dst = dst.view_mut();
        ensure!(row_ids.len() >= n && dst.len() >= n * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(n)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i32 = i32::try_from(n)?;
        let mut launch = stream.launch_builder(&self.gather_bf16_rows);
        launch.arg(src).arg(&row_ids).arg(&mut dst).arg(&n_i32);
        // SAFETY: buffer sizes validated.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// Accumulates BF16 `[n, 2048]` rows into F32 `centroids_f32[k, 2048]` and normalizes into
    /// unit BF16 `centroids_bf16[k, 2048]` on GPU.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors spherical K-means accumulate + normalize kernel arguments"
    )]
    pub fn flashhead_update_centroids(
        &self,
        stream: &Arc<CudaStream>,
        rows: &impl DeviceIn<bf16>,
        assign: &impl DeviceIn<u32>,
        centroids_f32: &mut impl DeviceOut<f32>,
        counts: &mut impl DeviceOut<u32>,
        centroids_bf16: &mut impl DeviceOut<bf16>,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let rows = rows.view();
        let assign = assign.view();
        let mut centroids_f32 = centroids_f32.view_mut();
        let mut counts = counts.view_mut();
        let mut centroids_bf16 = centroids_bf16.view_mut();
        ensure!(
            rows.len() >= n * 2048
                && assign.len() >= n
                && centroids_f32.len() >= k * 2048
                && counts.len() >= k
                && centroids_bf16.len() >= k * 2048
        );
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        if k <= 64 {
            let max_splits = (2048 / k.max(1)).clamp(1, 64);
            let splits = n.div_ceil(32).clamp(1, max_splits);
            if splits > 1 {
                stream.memset_zeros(&mut centroids_f32)?;
                stream.memset_zeros(&mut counts)?;
            }
            let acc_cfg = LaunchConfig {
                grid_dim: (u32::try_from(k)?, u32::try_from(splits)?, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut acc_launch = stream.launch_builder(&self.flashhead_accum_centroids_smallk);
            acc_launch
                .arg(&rows)
                .arg(&assign)
                .arg(&mut centroids_f32)
                .arg(&mut counts)
                .arg(&n_i32)
                .arg(&k_i32);
            // SAFETY: validated buffer sizes; overwrites or atomically sums into `[k, 2048]` and `counts[0..k)`.
            unsafe {
                acc_launch.launch(acc_cfg)?;
            }
        } else {
            stream.memset_zeros(&mut centroids_f32)?;
            stream.memset_zeros(&mut counts)?;
            let acc_cfg = LaunchConfig {
                grid_dim: (u32::try_from(n.min(2048))?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut acc_launch = stream.launch_builder(&self.flashhead_accum_centroids);
            acc_launch
                .arg(&rows)
                .arg(&assign)
                .arg(&mut centroids_f32)
                .arg(&mut counts)
                .arg(&n_i32)
                .arg(&k_i32);
            // SAFETY: validated buffer sizes.
            unsafe {
                acc_launch.launch(acc_cfg)?;
            }
        }
        let norm_cfg = LaunchConfig {
            grid_dim: (u32::try_from(k)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let c_f32_ro = centroids_f32.as_view();
        let cnt_ro = counts.as_view();
        let mut norm_launch = stream.launch_builder(&self.flashhead_norm_centroids);
        norm_launch
            .arg(&c_f32_ro)
            .arg(&cnt_ro)
            .arg(&rows)
            .arg(&mut centroids_bf16)
            .arg(&k_i32)
            .arg(&n_i32);
        // SAFETY: validated buffer sizes.
        unsafe {
            norm_launch.launch(norm_cfg)?;
        }
        Ok(())
    }

    /// FlashHead PDL 1-row NVFP4 greedy argmax + confidence over `budget_tiles` top-scored
    /// semantic clusters (`centroids_fp8` GEMV -> `flashhead_pick_tiles` ->
    /// `lm_head_nvfp4_flashhead_argmax_1row` -> `argmax_partials_conf`).
    #[expect(
        clippy::too_many_arguments,
        reason = "chains centroid scoring, tile selection, NVFP4 FlashHead GEMV, and partial reduce"
    )]
    pub fn lm_head_nvfp4_flashhead_argmax_1row_conf(
        &self,
        stream: &Arc<CudaStream>,
        centroids_q: &CudaSlice<u8>,
        centroids_s: &CudaSlice<f32>,
        cluster_tile_start: &CudaSlice<i32>,
        cluster_tile_count: &CudaSlice<i32>,
        vocab_id_perm: &CudaSlice<i32>,
        centroid_scores: &mut CudaSlice<bf16>,
        active_tiles: &mut CudaSlice<i32>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        partial_vals2: &mut CudaSlice<f32>,
        partial_idxs2: &mut CudaSlice<i32>,
        partial_sum_exp: &mut CudaSlice<f32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        out_meta: &mut CudaSlice<u32>,
        num_clusters: usize,
        budget_tiles: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(
            num_clusters > 0 && num_clusters <= 2048,
            "FlashHead supports 1..=2048 clusters, got {num_clusters}"
        );
        ensure!(
            x.len() >= 2048
                && centroid_scores.len() >= num_clusters
                && active_tiles.len() >= budget_tiles
                && partial_vals.len() >= budget_tiles
                && partial_idxs.len() >= budget_tiles
                && partial_vals2.len() >= budget_tiles
                && partial_idxs2.len() >= budget_tiles
                && partial_sum_exp.len() >= budget_tiles
                && out_meta.len() >= 4
        );

        // 1. Score all `num_clusters` centroids (`[C, 2048]` FP8, ~2.3 MiB L2-resident).
        self.gemv_fp8(
            stream,
            centroids_q,
            centroids_s,
            &x,
            &mut centroid_scores.slice_mut(..num_clusters),
            num_clusters,
            2048,
        )?;

        // 2. Single-CTA PDL bitonic sort + tile-budget fill into `active_tiles[0..budget_tiles)`.
        let mut pick_args = KernelArgs::default();
        pick_args
            .ptr(&*centroid_scores, stream)
            .ptr(cluster_tile_start, stream)
            .ptr(cluster_tile_count, stream)
            .ptr_mut(&mut *active_tiles, stream)
            .i32(i32::try_from(num_clusters)?)
            .i32(i32::try_from(budget_tiles)?);
        let pick_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_flashhead_pick_tiles` waits on PDL before all global loads.
        unsafe {
            pick_args.launch_pdl(stream, &self.flashhead_pick_tiles, pick_cfg)?;
        }

        // 3. Coalesced 16-row NVFP4 GEMV over `active_tiles[0..budget_tiles)`.
        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr(&*active_tiles, stream)
            .ptr(vocab_id_perm, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .ptr_mut(&mut *partial_idxs, stream)
            .ptr_mut(&mut *partial_vals2, stream)
            .ptr_mut(&mut *partial_idxs2, stream)
            .ptr_mut(&mut *partial_sum_exp, stream)
            .i32(i32::try_from(vocab)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(budget_tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_lm_head_nvfp4_flashhead_argmax_1row` waits on PDL before all loads.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_flashhead_argmax_1row, head_cfg)?;
        }

        // 4. Reduce `budget_tiles` partials into top-1 & top-2 `(id, conf)` + 16-byte packed meta.
        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*partial_vals, stream)
            .ptr(&*partial_idxs, stream)
            .ptr(&*partial_vals2, stream)
            .ptr(&*partial_idxs2, stream)
            .ptr(&*partial_sum_exp, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .ptr_mut(out_meta, stream)
            .i32(i32::try_from(budget_tiles)?);
        let red_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: partials hold `budget_tiles` elements written by step 3.
        unsafe {
            red_args.launch_pdl(stream, &self.argmax_partials_conf, red_cfg)?;
        }
        Ok(())
    }

    /// FlashHead PDL 1-row NVFP4 coupled Gumbel-max sampler over `budget_tiles` top-scored
    /// semantic clusters (`centroids_fp8` GEMV -> `flashhead_pick_tiles` ->
    /// `lm_head_nvfp4_flashhead_logits_1row` -> `sample_compact_1row`).
    #[expect(
        clippy::too_many_arguments,
        reason = "chains centroid scoring, tile selection, NVFP4 FlashHead GEMV, and compact sampler"
    )]
    pub fn lm_head_nvfp4_flashhead_sample_1row(
        &self,
        stream: &Arc<CudaStream>,
        centroids_q: &CudaSlice<u8>,
        centroids_s: &CudaSlice<f32>,
        cluster_tile_start: &CudaSlice<i32>,
        cluster_tile_count: &CudaSlice<i32>,
        vocab_id_perm: &CudaSlice<i32>,
        centroid_scores: &mut CudaSlice<bf16>,
        active_tiles: &mut CudaSlice<i32>,
        cand_ids: &mut CudaSlice<i32>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        compact_logits: &mut CudaSlice<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        race_cfg: &CudaSlice<u32>,
        sample_pos_dev: &CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        num_clusters: usize,
        budget_tiles: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out_id = out_id.view_mut();
        let cand_count = budget_tiles * 16;
        ensure!(
            num_clusters > 0 && num_clusters <= 2048,
            "FlashHead supports 1..=2048 clusters, got {num_clusters}"
        );
        ensure!(
            x.len() >= 2048
                && centroid_scores.len() >= num_clusters
                && active_tiles.len() >= budget_tiles
                && cand_ids.len() >= cand_count
                && compact_logits.len() >= cand_count
                && partial_vals.len() >= budget_tiles
                && race_cfg.len() >= 8
        );

        self.gemv_fp8(
            stream,
            centroids_q,
            centroids_s,
            &x,
            &mut centroid_scores.slice_mut(..num_clusters),
            num_clusters,
            2048,
        )?;

        let mut pick_args = KernelArgs::default();
        pick_args
            .ptr(&*centroid_scores, stream)
            .ptr(cluster_tile_start, stream)
            .ptr(cluster_tile_count, stream)
            .ptr_mut(&mut *active_tiles, stream)
            .i32(i32::try_from(num_clusters)?)
            .i32(i32::try_from(budget_tiles)?);
        let pick_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_flashhead_pick_tiles` waits on PDL before all global loads.
        unsafe {
            pick_args.launch_pdl(stream, &self.flashhead_pick_tiles, pick_cfg)?;
        }

        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr(&*active_tiles, stream)
            .ptr(vocab_id_perm, stream)
            .ptr_mut(&mut *compact_logits, stream)
            .ptr_mut(&mut *cand_ids, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .i32(i32::try_from(vocab)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(budget_tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_lm_head_nvfp4_flashhead_logits_1row` waits on PDL before all loads.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_flashhead_logits_1row, head_cfg)?;
        }

        let mut samp_args = KernelArgs::default();
        samp_args
            .ptr(&*compact_logits, stream)
            .ptr(&*partial_vals, stream)
            .ptr(&*cand_ids, stream)
            .ptr(race_cfg, stream)
            .ptr(sample_pos_dev, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .i32(i32::try_from(budget_tiles)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(cand_count)?);
        let samp_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_sample_compact_1row` waits on PDL before all global loads.
        unsafe {
            samp_args.launch_pdl(stream, &self.sample_compact_1row, samp_cfg)?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 target LM head (`K = 2048`) + full-vocab greedy argmax (skips
    /// `sum_exp` computation).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let tiles = vocab.div_ceil(16);
        let x = x.view();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_argmax_1row requires K=2048");
        ensure!(partial_vals.len() >= tiles && partial_idxs.len() >= tiles);

        let null_ptr = 0u64;
        let vocab_i = i32::try_from(vocab)?;
        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .ptr_mut(&mut *partial_idxs, stream)
            .u64(null_ptr)
            .u64(null_ptr)
            .u64(null_ptr)
            .i32(vocab_i)
            .i32(vocab_i)
            .i32(vocab_i);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: only read-only weights `(w, s, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            head_args.launch_pdl(
                stream,
                &self.laminar.qwen4_lm_head_nvfp4_argmax_1row,
                head_cfg,
            )?;
        }
        self.argmax_partials(stream, partial_vals, partial_idxs, out_id, 1, tiles, tiles)
    }

    /// Fused PDL multi-row (`rows = 1..=16`) NVFP4 target LM head (`K = 2048`) + full-vocab
    /// greedy argmax without materializing `[rows, vocab]` BF16 logits in DRAM.
    ///
    /// Uses the exact same `dot16_e2m1_bf16` math as [`Self::lm_head_nvfp4_argmax_1row`],
    /// guaranteeing bit-exact `rows == 1` vs `rows == 2..=16` parity.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` is outside `1..=16`, buffer lengths are insufficient, or the
    /// CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=64).contains(&rows),
            "lm_head_nvfp4_argmax_rows requires rows in 1..=64, got {rows}"
        );
        let cta_tiles = vocab.div_ceil(128);
        let x = x.view();
        ensure!(
            x.len() >= rows * 2048,
            "lm_head_nvfp4_argmax_rows requires K=2048 for {rows} rows"
        );
        ensure!(
            partial_vals.len() >= rows * cta_tiles && partial_idxs.len() >= rows * cta_tiles,
            "lm_head_nvfp4_argmax_rows partials too small for {rows} x {cta_tiles}"
        );

        let grid_dim = (u32::try_from(cta_tiles)?, 1, 1);
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        if rows <= 8 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else if rows <= 16 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows16(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else if rows <= 32 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows32(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows64(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        }
        self.argmax_partials(
            stream,
            partial_vals,
            partial_idxs,
            out_ids,
            rows,
            cta_tiles,
            cta_tiles,
        )
    }

    /// Multi-row NVFP4 LM head (`K = 2048`) producing BF16 logits `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn lm_head_nvfp4_rows(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<u8>,
        scales: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        input: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        vocab: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(k == 2048, "lm_head_nvfp4_rows requires K=2048, got {k}");
        if rows == 0 || vocab == 0 {
            return Ok(());
        }
        let input = input.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        let mut args = KernelArgs::default();
        args.ptr(weight, stream)
            .ptr(scales, stream)
            .ptr(s2, stream)
            .ptr(&input, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(vocab_i);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(vocab.div_ceil(128))?,
                u32::try_from(rows.div_ceil(8))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: callers size `input` for `[rows, 2048]` and `out` for `[rows, vocab]`;
        // only read-only weights `(weight, scales, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.lm_head_nvfp4_rows, cfg)?;
        }
        Ok(())
    }

    /// Read-only PLE gather (does NOT mutate `token_hist`; used during speculative verify).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_fp8_readonly(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&bp_addr)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of PLE dilated causal conv1d + residual add.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_verify(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_in: &CudaSlice<bf16>,
        conv_hist: &mut CudaSlice<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_verify)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_in)
                .arg(conv_hist)
                .arg(&bp_addr)
                .arg(&rows_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN conv1d + SiLU, saving post-token conv states to `conv_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_verify(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_in: &CudaSlice<bf16>,
        conv_hist: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_in, stream)
            .ptr_mut(conv_hist, stream)
            .ptr_mut(&mut out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(ch_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_verify, cfg)?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence, saving post-token states to `state_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<f32>,
        state_hist: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_recurrence_verify)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(state_in)
                .arg(state_hist)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Zero-snapshot read-only verify variant of GDN recurrence: runs all `rows` steps in
    /// registers without mutating `state_in` and records only `(k, v, decay, beta)` for
    /// [`Self::gdn_commit_replay`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<f32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_recurrence_verify_record)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(state_in)
                .arg(rec_k)
                .arg(rec_v)
                .arg(rec_db)
                .arg(&mut core_out)
                .arg(&bp_addr)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Replays `keep` (`1..=8`) recorded GDN updates onto `state` in-place AND fuses the `conv`
    /// rollback copy (`conv_src -> conv_dst`) after verify commit.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_commit_replay(
        &self,
        stream: &Arc<CudaStream>,
        rec_k: &CudaSlice<f32>,
        rec_v: &CudaSlice<f32>,
        rec_db: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        conv_src: &impl DeviceIn<bf16>,
        conv_dst: &mut CudaSlice<bf16>,
        keep: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_src = conv_src.view();
        let conv_elems = i32::try_from(conv_dst.len())?;
        let keep_i = i32::try_from(keep)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_commit_replay)
                .arg(rec_k)
                .arg(rec_v)
                .arg(rec_db)
                .arg(state)
                .arg(&conv_src)
                .arg(conv_dst)
                .arg(&conv_elems)
                .arg(&keep_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Batched in-place post-verify GDN state commit across all `num_layers` GDN layers in ONE
    /// kernel launch (`layer_ptrs` holds 6 u64 device addresses per layer).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        self.gdn_commit_replay_batch_slot(
            stream,
            layer_ptrs,
            num_layers,
            slot,
            conv_elems,
            keep,
            leaf_row,
            key_heads,
            value_heads,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let num_layers_i = i32::try_from(num_layers)?;
        let slot_i = i32::try_from(slot)?;
        let conv_i = i32::try_from(conv_elems)?;
        let keep_i = i32::try_from(keep)?;
        let leaf_i = match leaf_row {
            Some(r) => i32::try_from(r)?,
            None => -1,
        };
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let grid_y = if slot_ptr.is_some() {
            1u32
        } else {
            u32::try_from(num_layers)?
        };
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(&self.gdn_commit_replay_batch)
                .arg(layer_ptrs)
                .arg(&num_layers_i)
                .arg(&slot_i)
                .arg(&conv_i)
                .arg(&keep_i)
                .arg(&leaf_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 8)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the paired BF16 projection CUDA kernel signature"
    )]
    pub fn small_bf16_k2048_rows(
        &self,
        stream: &Arc<CudaStream>,
        w0: &impl DeviceIn<bf16>,
        w1: &impl DeviceIn<bf16>,
        x: &impl DeviceIn<bf16>,
        out0: &mut impl DeviceOut<bf16>,
        out1: &mut impl DeviceOut<bf16>,
        rows: usize,
        n0: usize,
        n1: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=256).contains(&rows),
            "small_bf16_k2048_rows requires 1..=256 rows"
        );
        let w0 = w0.view();
        let w1 = w1.view();
        let x = x.view();
        let mut out0 = out0.view_mut();
        let mut out1 = out1.view_mut();
        ensure!(w0.len() >= n0 * 2048 && w1.len() >= n1 * 2048 && x.len() >= rows * 2048);
        ensure!(out0.len() >= rows * n0 && out1.len() >= rows * n1);
        if rows > 8 && n0 == 1 && n1 == 0 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&w0, stream)
                .ptr(&x, stream)
                .ptr_mut(&mut out0, stream)
                .i32(i32::try_from(rows)?);
            // SAFETY: `w0` is `[1, 2048]`, `x` is `[rows, 2048]`, `out0` is `[rows, 1]`; only read-only `w0` is loaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.small_bf16_k2048_n1_batch, cfg)?;
            }
            return Ok(());
        }
        let rows_i = i32::try_from(rows)?;
        let n0_i = i32::try_from(n0)?;
        let n1_i = i32::try_from(n1)?;
        if rows <= 8 {
            if n0 + n1 > 128 {
                return self.laminar.launch_qwen4_small_bf16_k2048_rows_t8(
                    stream,
                    (u32::try_from((n0 + n1).div_ceil(8))?, 1, 1),
                    &w0,
                    &w1,
                    &x,
                    &mut out0,
                    &mut out1,
                    rows_i,
                    n0_i,
                    n1_i,
                );
            }
            return self.laminar.launch_qwen4_small_bf16_k2048_rows(
                stream,
                (u32::try_from((n0 + n1).div_ceil(4))?, 1, 1),
                &w0,
                &w1,
                &x,
                &mut out0,
                &mut out1,
                rows_i,
                n0_i,
                n1_i,
            );
        }
        if n0 + n1 <= 64 {
            return self.laminar.launch_qwen4_small_bf16_k2048_rows(
                stream,
                (
                    u32::try_from((n0 + n1).div_ceil(4))?,
                    u32::try_from(rows.div_ceil(8))?,
                    1,
                ),
                &w0,
                &w1,
                &x,
                &mut out0,
                &mut out1,
                rows_i,
                n0_i,
                n1_i,
            );
        }
        self.laminar.launch_qwen4_small_bf16_k2048_rows16(
            stream,
            (
                u32::try_from((n0 + n1).div_ceil(8))?,
                u32::try_from(rows.div_ceil(16))?,
                1,
            ),
            &w0,
            &w1,
            &x,
            &mut out0,
            &mut out1,
            rows_i,
            n0_i,
            n1_i,
        )
    }

    /// Fused MoE router BF16 GEMV (`[256, 2048]`) + `shared_expert_gate` (`[1, 2048]`) +
    /// softmax/top-K selection (`rows` in `1..=8`, `num_experts == 256`, `top_k <= 16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused MoE router GEMV + top-K CUDA kernel signature"
    )]
    pub fn moe_router_gemv_top8_bf16(
        &self,
        stream: &Arc<CudaStream>,
        router_w: &impl DeviceIn<bf16>,
        shared_gate_w: &impl DeviceIn<bf16>,
        x: &impl DeviceIn<bf16>,
        router_logits: &mut impl DeviceOut<bf16>,
        shared_gate_out: &mut impl DeviceOut<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        done_counter: &mut CudaSlice<u32>,
        rows: usize,
        top_k: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=8).contains(&rows),
            "moe_router_gemv_top8_bf16 requires 1..=8 rows"
        );
        ensure!(
            (1..=16).contains(&top_k),
            "moe_router_gemv_top8_bf16 requires 1..=16 top_k"
        );
        if rows == 1 {
            let router_w = router_w.view();
            let shared_gate_w = shared_gate_w.view();
            let x = x.view();
            let mut router_logits = router_logits.view_mut();
            let mut shared_gate_out = shared_gate_out.view_mut();
            ensure!(router_w.len() >= 256 * 2048 && shared_gate_w.len() >= 2048);
            ensure!(x.len() >= 2048 && router_logits.len() >= 256);
            ensure!(!shared_gate_out.is_empty() && !done_counter.is_empty());
            ensure!(topk_ids.len() >= top_k && topk_weights.len() >= top_k);
            let cfg = LaunchConfig {
                grid_dim: (33, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&router_w, stream)
                .ptr(&shared_gate_w, stream)
                .ptr(&x, stream)
                .ptr_mut(&mut router_logits, stream)
                .ptr_mut(&mut shared_gate_out, stream)
                .ptr_mut(topk_ids, stream)
                .ptr_mut(topk_weights, stream)
                .ptr_mut(done_counter, stream)
                .i32(i32::try_from(top_k)?)
                .i32(i32::from(norm_topk));
            // SAFETY: buffer shapes validated above; only read-only weights are preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.moe_router_gemv_top8_bf16_1row_fast, cfg)?;
            }
            return Ok(());
        }
        let router_w = router_w.view();
        let shared_gate_w = shared_gate_w.view();
        let x = x.view();
        let mut router_logits = router_logits.view_mut();
        let mut shared_gate_out = shared_gate_out.view_mut();
        ensure!(router_w.len() >= 256 * 2048 && shared_gate_w.len() >= 2048);
        ensure!(x.len() >= rows * 2048 && router_logits.len() >= rows * 256);
        ensure!(shared_gate_out.len() >= rows && !done_counter.is_empty());
        ensure!(topk_ids.len() >= rows * top_k && topk_weights.len() >= rows * top_k);

        let cfg = LaunchConfig {
            grid_dim: (33, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&router_w, stream)
            .ptr(&shared_gate_w, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut router_logits, stream)
            .ptr_mut(&mut shared_gate_out, stream)
            .ptr_mut(topk_ids, stream)
            .ptr_mut(topk_weights, stream)
            .ptr_mut(done_counter, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(top_k)?)
            .i32(i32::from(norm_topk));
        // SAFETY: buffer shapes validated above; kernel preloads read-only weights before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.moe_router_gemv_top8_bf16, cfg)?;
        }
        Ok(())
    }

    /// High-occupancy PDL fused shared-expert `gate_proj` + `up_proj` (FP8 `[inter, 2048]`) +
    /// SwiGLU (`rows` in `1..=8`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused shared-expert SwiGLU CUDA kernel signature"
    )]
    pub fn shared_gate_up_swiglu_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        gate_q: &impl DeviceIn<u8>,
        gate_s: &impl DeviceIn<f32>,
        up_q: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<f32>,
        x: &impl DeviceIn<bf16>,
        act_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows),
            "shared_gate_up_swiglu_fp8_rows requires 1..=128 rows"
        );
        let gate_q = gate_q.view();
        let gate_s = gate_s.view();
        let up_q = up_q.view();
        let up_s = up_s.view();
        let x = x.view();
        let mut act_out = act_out.view_mut();
        ensure!(gate_q.len() >= inter * 2048 && gate_s.len() >= inter);
        ensure!(up_q.len() >= inter * 2048 && up_s.len() >= inter);
        ensure!(x.len() >= rows * 2048 && act_out.len() >= rows * inter);
        let (func, row_tiles) = if rows <= 8 {
            (&self.shared_gate_up_swiglu_fp8_rows, 1u32)
        } else {
            (
                &self.shared_gate_up_swiglu_fp8_rows16,
                u32::try_from(rows.div_ceil(16))?,
            )
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(inter.div_ceil(4))?, row_tiles, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&gate_q, stream)
            .ptr(&gate_s, stream)
            .ptr(&up_q, stream)
            .ptr(&up_s, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut act_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(inter)?);
        // SAFETY: buffer shapes validated above; kernel preloads read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Zero-SMEM, zero-barrier PDL FP8 warp-per-row projection for `k in {512, 2048, 4096}`,
    /// `rows in 1..=8`, up to 4 batched outputs sharing `x`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    pub fn linear_fp8_warp_rows(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, usize)],
        x_ptr: u64,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows) && (1..=4).contains(&segs.len()),
            "linear_fp8_warp_rows requires 1..=128 rows and 1..=4 segments"
        );
        let (func, block_dim, tile_rows, row_tiles) = match (k, rows) {
            (512, 1) => (&self.linear_fp8_k512_warp_rows, BLOCK_256, 16usize, 1u32),
            (512, 2..=8) => (&self.linear_fp8_k512_warp_rows_b8, BLOCK_256, 16usize, 1u32),
            (512, 9..=128) => (
                &self.linear_fp8_k512_warp_rows16,
                BLOCK_256,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (2048, 1..=8) if cfg!(sm89) => {
                (&self.linear_fp8_k2048_warp_rows_b8, 64u32, 16usize, 1u32)
            }
            (2048, 9..=128) if cfg!(sm89) => (
                &self.linear_fp8_k2048_warp_rows16,
                BLOCK_128,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (2048, 1..=8) => (
                &self.laminar.qwen4_linear_fp8_k2048_warp_rows,
                64u32,
                16usize,
                1u32,
            ),
            (2048, 9..=128) => (
                &self.linear_fp8_k2048_warp_rows16,
                BLOCK_128,
                32usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (4096, 1..=8) if cfg!(sm89) => {
                (&self.linear_fp8_k4096_warp_rows, BLOCK_128, 16usize, 1u32)
            }
            (4096, 1) => (&self.linear_fp8_k4096_warp_rows, BLOCK_128, 8usize, 1u32),
            (4096, 2..=8) => (
                &self.linear_fp8_k4096_warp_rows_b8,
                BLOCK_128,
                16usize,
                1u32,
            ),
            (4096, 9..=128) => (
                &self.linear_fp8_k4096_warp_rows16,
                BLOCK_256,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            _ => anyhow::bail!("linear_fp8_warp_rows unsupported k={k}"),
        };
        let total_n: usize = segs.iter().map(|s| s.3).sum();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_n.div_ceil(tile_rows))?, row_tiles, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        for i in 0..4 {
            let (w_ptr, s_ptr, o_ptr, out_rows) = segs.get(i).copied().unwrap_or((0, 0, 0, 0));
            args.u64(w_ptr)
                .u64(s_ptr)
                .u64(o_ptr)
                .i32(i32::try_from(out_rows)?);
        }
        args.u64(x_ptr).i32(i32::try_from(rows)?);
        // SAFETY: callers validate all segment device pointers and sizes; kernel preloads only
        // read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Quantizes one 128-dim BF16 leaf compressed indexer key into FP8 group `group_idx`.
    pub fn qsa_indexer_write_leaf_fp8(
        &self,
        stream: &Arc<CudaStream>,
        leaf_k_comp: &CudaSlice<bf16>,
        k_comp_fp8_ptr: u64,
        group_idx: usize,
    ) -> anyhow::Result<()> {
        let g_i = i32::try_from(group_idx)?;
        // SAFETY: `leaf_k_comp` holds 128 BF16 elements and `k_comp_fp8_ptr` holds group `group_idx`.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_write_leaf_fp8)
                .arg(leaf_k_comp)
                .arg(&k_comp_fp8_ptr)
                .arg(&g_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of QSA indexer (saves post-token `idx_tail` snapshots).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the QSA indexer kernel arguments"
    )]
    pub fn qsa_indexer_verify(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        idx_tail_in: &CudaSlice<bf16>,
        idx_tail_hist: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        leaf_k_comp_out: Option<&mut CudaSlice<bf16>>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_dev: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let leaf_k_addr = leaf_k_comp_out.map_or(0u64, |b| b.device_ptr_mut(stream).0);
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        let rd_addr = rope_delta_addr(stream, start_pos_dev);
        let upd_fn = if idx_fp8 {
            &self.qsa_indexer_update_k_verify_fp8
        } else {
            &self.qsa_indexer_update_k_verify
        };
        // SAFETY: shapes validated by model allocation.
        unsafe {
            // Dense verify (`!run_select`) never reads `q_idx`; only update the compressed K cache
            // and tail history so future sparse positions have exact state.
            if run_select {
                stream
                    .launch_builder(&self.qsa_indexer_prep_q)
                    .arg(&idx_qk)
                    .arg(q_ln_w)
                    .arg(&mut *q_idx)
                    .arg(start_pos_dev)
                    .arg(&rd_addr)
                    .arg(&rows_i)
                    .arg(&eps)
                    .arg(&rope_theta)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            stream
                .launch_builder(upd_fn)
                .arg(&idx_qk)
                .arg(k_ln_w)
                .arg(idx_tail_in)
                .arg(idx_tail_hist)
                .arg(&k_comp_ptr)
                .arg(&leaf_k_addr)
                .arg(start_pos_dev)
                .arg(&bp_addr)
                .arg(&rd_addr)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if run_select {
                self.launch_qsa_indexer_select(
                    stream,
                    q_idx,
                    k_comp_ptr,
                    idx_fp8,
                    selected_groups,
                    score_scratch,
                    start_pos_dev,
                    rows,
                    group_budget,
                    max_groups,
                )?;
            }
        }
        Ok(())
    }

    /// Gathers hashed n-gram embeddings from host-mapped BF16 table and updates 2-token history.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_bf16(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &mut CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let null_ptr = 0u64;
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(&*token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&null_ptr)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.ple_update_hist)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(&rows_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only BF16 PLE gather (does NOT mutate `token_hist`; used during speculative verify).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_bf16_readonly(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&bp_addr)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Official stacked BF16 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two BF16 expert MLP CUDA kernels"
    )]
    pub fn experts_bf16(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_up_w: &CudaSlice<bf16>,
        down_w: &CudaSlice<bf16>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        ensure!(hidden.is_multiple_of(8) && hidden <= 2048);
        ensure!(inter.is_multiple_of(8) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            // SAFETY: decode-specialized launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_bf16_decode)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_up_w)
                    .arg(&mut *mid)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(top_k)?, u32::try_from(inter.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_bf16_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(4))?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_bf16_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_up_w)
                    .arg(&mut *mid)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows * top_k)?,
                            u32::try_from(inter.div_ceil(4))?,
                            1,
                        ),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_bf16_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Official block-128×128 FP8-E4M3 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two FP8 block-128 expert MLP CUDA kernels"
    )]
    pub fn experts_fp8_b128(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        ensure!(hidden.is_multiple_of(16) && hidden <= 2048);
        ensure!(inter.is_multiple_of(16) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            // SAFETY: decode-specialized launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_fp8_b128_decode)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(&mut *mid)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(top_k)?, u32::try_from(inter.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(4))?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_fp8_b128_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(&mut *mid)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows * top_k)?,
                            u32::try_from(inter.div_ceil(4))?,
                            1,
                        ),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Exact full-vocab log-softmax evaluation over `[rows, vocab]` BF16 logits.
    /// When `out_logp` is `Some`, writes exact F32 log-probs `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA evaluation kernel signature"
    )]
    pub fn log_softmax_eval(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        targets: &impl DeviceIn<u32>,
        out_logp: Option<&mut CudaSlice<f32>>,
        out_target_logp: &mut impl DeviceOut<f32>,
        out_entropy: &mut impl DeviceOut<f32>,
        out_top1_id: &mut impl DeviceOut<u32>,
        out_top1_logp: &mut impl DeviceOut<f32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let targets = targets.view();
        let mut out_target_logp = out_target_logp.view_mut();
        let mut out_entropy = out_entropy.view_mut();
        let mut out_top1_id = out_top1_id.view_mut();
        let mut out_top1_logp = out_top1_logp.view_mut();
        ensure!(logits.len() >= rows * vocab && targets.len() >= rows);
        ensure!(
            out_target_logp.len() >= rows
                && out_entropy.len() >= rows
                && out_top1_id.len() >= rows
                && out_top1_logp.len() >= rows
        );
        if let Some(lp) = &out_logp {
            ensure!(lp.len() >= rows * vocab);
        }
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        let null_ptr: u64 = 0;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer lengths validated above; null pointer guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.log_softmax_eval);
            b.arg(&logits).arg(&targets);
            if let Some(lp) = out_logp {
                b.arg(lp);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(&mut out_target_logp)
                .arg(&mut out_entropy)
                .arg(&mut out_top1_id)
                .arg(&mut out_top1_logp)
                .arg(&rows_i)
                .arg(&vocab_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact full-vocab comparison of saved F32 reference log-probs `[rows, vocab]` against
    /// BF16 test logits `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA log-prob comparison kernel signature"
    )]
    pub fn compare_logprobs_f32(
        &self,
        stream: &Arc<CudaStream>,
        ref_logp: &impl DeviceIn<f32>,
        test_logits: &impl DeviceIn<bf16>,
        targets: &impl DeviceIn<u32>,
        out_ref_target_logp: &mut impl DeviceOut<f32>,
        out_test_target_logp: &mut impl DeviceOut<f32>,
        out_ref_entropy: &mut impl DeviceOut<f32>,
        out_test_entropy: &mut impl DeviceOut<f32>,
        out_kl_fwd: &mut impl DeviceOut<f32>,
        out_kl_rev: &mut impl DeviceOut<f32>,
        out_jsd: &mut impl DeviceOut<f32>,
        out_top1_agree: &mut impl DeviceOut<u32>,
        out_top5_hit: &mut impl DeviceOut<u32>,
        out_test_top1_id: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let ref_logp = ref_logp.view();
        let test_logits = test_logits.view();
        let targets = targets.view();
        let mut out_ref_target_logp = out_ref_target_logp.view_mut();
        let mut out_test_target_logp = out_test_target_logp.view_mut();
        let mut out_ref_entropy = out_ref_entropy.view_mut();
        let mut out_test_entropy = out_test_entropy.view_mut();
        let mut out_kl_fwd = out_kl_fwd.view_mut();
        let mut out_kl_rev = out_kl_rev.view_mut();
        let mut out_jsd = out_jsd.view_mut();
        let mut out_top1_agree = out_top1_agree.view_mut();
        let mut out_top5_hit = out_top5_hit.view_mut();
        let mut out_test_top1_id = out_test_top1_id.view_mut();
        ensure!(
            ref_logp.len() >= rows * vocab
                && test_logits.len() >= rows * vocab
                && targets.len() >= rows
        );
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: buffer lengths validated above.
        unsafe {
            stream
                .launch_builder(&self.compare_logprobs_f32)
                .arg(&ref_logp)
                .arg(&test_logits)
                .arg(&targets)
                .arg(&mut out_ref_target_logp)
                .arg(&mut out_test_target_logp)
                .arg(&mut out_ref_entropy)
                .arg(&mut out_test_entropy)
                .arg(&mut out_kl_fwd)
                .arg(&mut out_kl_rev)
                .arg(&mut out_jsd)
                .arg(&mut out_top1_agree)
                .arg(&mut out_top5_hit)
                .arg(&mut out_test_top1_id)
                .arg(&rows_i)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Collapses `[rows, hc_count, hidden]` hyper-connection hidden states via unweighted F32
    /// arithmetic mean into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_mean_tap(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &impl DeviceIn<bf16>,
        taps: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
        num_taps: usize,
        tap_idx: usize,
    ) -> anyhow::Result<()> {
        let hyper = hyper.view();
        let mut taps = taps.view_mut();
        ensure!(rows > 0 && hidden > 0 && hc_count > 0 && tap_idx < num_taps);
        ensure!(hyper.len() >= rows * hc_count * hidden);
        ensure!(taps.len() >= rows * num_taps * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        let num_taps_i = i32::try_from(num_taps)?;
        let tap_idx_i = i32::try_from(tap_idx)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.hc_mean_tap)
                .arg(&hyper)
                .arg(&mut taps)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .arg(&num_taps_i)
                .arg(&tap_idx_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Copies a single-stream hidden state `[rows, hidden]` (`post_next_hc_mix`) into tap slot
    /// `tap_idx` of `taps [rows, num_taps, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn copy_tap(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        taps: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        num_taps: usize,
        tap_idx: usize,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let mut taps = taps.view_mut();
        ensure!(rows > 0 && hidden > 0 && tap_idx < num_taps);
        ensure!(src.len() >= rows * hidden);
        ensure!(taps.len() >= rows * num_taps * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let num_taps_i = i32::try_from(num_taps)?;
        let tap_idx_i = i32::try_from(tap_idx)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.copy_tap)
                .arg(&src)
                .arg(&mut taps)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&num_taps_i)
                .arg(&tap_idx_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Standard RMSNorm for DFlash 2: `out = bf16((x / rms) * w)` (NO `+ 1.0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rms_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let w = w.view();
        let mut out = out.view_mut();
        ensure!(rows > 0 && hidden > 0);
        ensure!(x.len() >= rows * hidden && w.len() >= hidden && out.len() >= rows * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&w, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_rms_norm, cfg)?;
        }
        Ok(())
    }

    /// Builds DFlash 2 block input `[block_size, hidden]`: row 0 is raw `embed[*anchor_ptr]`
    /// (NO embed norm) and rows `1..block_size` are raw `embed[mask_token_id]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_block_input(
        &self,
        stream: &Arc<CudaStream>,
        anchor_ptr: &impl DeviceIn<i32>,
        embed: &impl DeviceIn<bf16>,
        vocab: usize,
        mask_token_id: usize,
        out: &mut impl DeviceOut<bf16>,
        block_size: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let anchor_ptr = anchor_ptr.view();
        let embed = embed.view();
        let mut out = out.view_mut();
        ensure!(!anchor_ptr.is_empty() && block_size > 0 && hidden > 0);
        ensure!(mask_token_id < vocab && embed.len() >= vocab * hidden);
        ensure!(out.len() >= block_size * hidden);
        let vocab_i = i32::try_from(vocab)?;
        let mask_i = i32::try_from(mask_token_id)?;
        let block_i = i32::try_from(block_size)?;
        let hidden_i = i32::try_from(hidden)?;
        let mut args = KernelArgs::default();
        args.ptr(&anchor_ptr, stream)
            .ptr(&embed, stream)
            .i32(vocab_i)
            .i32(mask_i)
            .ptr_mut(&mut out, stream)
            .i32(block_i)
            .i32(hidden_i);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(block_size)?,
                u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_block_input, cfg)?;
        }
        Ok(())
    }

    /// Builds DMTP dual-anchor block input `[block_size, hc_count, hidden]`:
    /// row 0 = `embed[*anchor_ptr]`, row 1 = `embed[*t1_ptr] + t1_delta`, rows `2..block_size` =
    /// `embed[mask_token_id]`, repeated across `hc_count` streams, and writes `*t1_ptr` into
    /// `select_control[2]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dmtp_block_input(
        &self,
        stream: &Arc<CudaStream>,
        anchor_ptr: &impl DeviceIn<i32>,
        t1_ptr: &CudaSlice<u32>,
        t1_delta: &impl DeviceIn<bf16>,
        embed: &impl DeviceIn<bf16>,
        vocab: usize,
        mask_token_id: usize,
        out: &mut impl DeviceOut<bf16>,
        select_control: &mut CudaSlice<i32>,
        block_size: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let anchor_ptr = anchor_ptr.view();
        let t1_delta = t1_delta.view();
        let embed = embed.view();
        let mut out = out.view_mut();
        ensure!(!anchor_ptr.is_empty() && !t1_ptr.is_empty() && select_control.len() >= 3);
        ensure!(block_size >= 2 && hidden > 0 && hc_count > 0);
        ensure!(mask_token_id < vocab && embed.len() >= vocab * hidden);
        ensure!(t1_delta.len() >= hidden && out.len() >= block_size * hc_count * hidden);
        let vocab_i = i32::try_from(vocab)?;
        let mask_i = i32::try_from(mask_token_id)?;
        let block_i = i32::try_from(block_size)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.dmtp_block_input)
                .arg(&anchor_ptr)
                .arg(t1_ptr)
                .arg(&t1_delta)
                .arg(&embed)
                .arg(&vocab_i)
                .arg(&mask_i)
                .arg(&mut out)
                .arg(select_control)
                .arg(&block_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(block_size)?,
                        u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// DFlash 2 2-tap grouped dynamic convolution for `side` (`0` = input mix, `1` = output mix).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        side: usize,
        base_kernel: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
    ) -> anyhow::Result<()> {
        self.dflash2_conv_clamped(
            stream,
            x,
            coef,
            side,
            base_kernel,
            out,
            rows,
            hidden,
            conv_group,
            0.0,
        )
    }

    /// DFlash 2 / DMTP 2-tap grouped dynamic convolution with optional symmetric output clamp
    /// `[-clip_abs, clip_abs]` when `clip_abs > 0.0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv_clamped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        side: usize,
        base_kernel: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
        clip_abs: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let coef = coef.view();
        let base_kernel = base_kernel.view();
        let mut out = out.view_mut();
        ensure!(
            rows > 0
                && side <= 1
                && hidden > 0
                && hidden.is_multiple_of(8)
                && conv_group > 0
                && conv_group.is_multiple_of(8)
                && hidden.is_multiple_of(conv_group)
        );
        let coeffs_per_row = 4 * (hidden / conv_group);
        ensure!(
            x.len() >= rows * hidden
                && coef.len() >= rows * coeffs_per_row
                && base_kernel.len() >= 4 * hidden
                && out.len() >= rows * hidden
        );
        let side_i = i32::try_from(side)?;
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let group_i = i32::try_from(conv_group)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&coef, stream)
            .i32(side_i)
            .ptr(&base_kernel, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(group_i)
            .f32(clip_abs);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes and alignments validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_conv, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 fused side-1 output convolution + residual add + standard RMSNorm (NO `+ 1.0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv_add_rms_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        base_kernel: &impl DeviceIn<bf16>,
        residual: &mut impl DeviceOut<bf16>,
        norm_w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let coef = coef.view();
        let base_kernel = base_kernel.view();
        let mut residual = residual.view_mut();
        let norm_w = norm_w.view();
        let mut out = out.view_mut();
        ensure!(
            rows > 0
                && hidden > 0
                && hidden.is_multiple_of(8)
                && conv_group > 0
                && conv_group.is_multiple_of(8)
                && hidden.is_multiple_of(conv_group)
        );
        let coeffs_per_row = 4 * (hidden / conv_group);
        ensure!(
            x.len() >= rows * hidden
                && coef.len() >= rows * coeffs_per_row
                && base_kernel.len() >= 4 * hidden
                && residual.len() >= rows * hidden
                && norm_w.len() >= hidden
                && out.len() >= rows * hidden
        );
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let group_i = i32::try_from(conv_group)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&coef, stream)
            .ptr(&base_kernel, stream)
            .ptr_mut(&mut residual, stream)
            .ptr(&norm_w, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(group_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes and alignments validated above; only read-only `base_kernel` and `norm_w`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_conv_add_rms_norm, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 per-head standard RMSNorm + NeoX RoPE (`head_dim = 128`) + sliding KV ring store.
    /// Pass `q = Some(...)` and `q_norm = Some(...)` during block draft, or `None` during context
    /// commit.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rope_store(
        &self,
        stream: &Arc<CudaStream>,
        q: Option<&mut CudaSlice<bf16>>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        q_norm: Option<&CudaSlice<bf16>>,
        k_norm: &CudaSlice<bf16>,
        inv_freq: &CudaSlice<f32>,
        k_ring: &mut CudaSlice<bf16>,
        v_ring: &mut CudaSlice<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        ring_slots: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 128;
        let k = k.view();
        let v = v.view();
        ensure!(rows > 0 && kv_heads > 0 && ring_slots > 0);
        ensure!(k.len() >= rows * kv_heads * HEAD_DIM && v.len() >= rows * kv_heads * HEAD_DIM);
        ensure!(k_norm.len() >= HEAD_DIM && inv_freq.len() >= HEAD_DIM / 2);
        ensure!(
            k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
        );
        ensure!(start_pos_dev.len() >= 1);
        let active_q = if let (Some(qv), Some(qn)) = (q.as_deref(), q_norm) {
            ensure!(q_heads > 0 && qv.len() >= rows * q_heads * HEAD_DIM && qn.len() >= HEAD_DIM);
            q_heads
        } else {
            ensure!(
                q.is_none() && q_norm.is_none(),
                "q and q_norm must both be Some or both be None"
            );
            0
        };
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let slots_i = i32::try_from(ring_slots)?;
        let mut args = KernelArgs::default();
        args.opt_mut(q, stream)
            .ptr(&k, stream)
            .ptr(&v, stream)
            .opt(q_norm, stream)
            .ptr(k_norm, stream)
            .ptr(inv_freq, stream)
            .ptr_mut(k_ring, stream)
            .ptr_mut(v_ring, stream)
            .ptr(start_pos_dev, stream)
            .i32(rows_i)
            .i32(qh_i)
            .i32(kvh_i)
            .i32(slots_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(active_q + kv_heads)?, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; null pointers guarded in CUDA kernel;
        // `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_rope_store, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 sliding-window GQA block attention (`head_dim = 128`, bidirectional when
    /// `causal_block == false`, causal within block when `causal_block == true`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_attention(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        k_ring: &CudaSlice<bf16>,
        v_ring: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        sliding_window: usize,
        ring_slots: usize,
        causal_block: bool,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 128;
        let q = q.view();
        let mut attn_out = attn_out.view_mut();
        ensure!(
            rows > 0
                && q_heads > 0
                && kv_heads > 0
                && q_heads.is_multiple_of(kv_heads)
                && sliding_window > 0
                && ring_slots >= sliding_window + rows
        );
        ensure!(
            q.len() >= rows * q_heads * HEAD_DIM
                && attn_out.len() >= rows * q_heads * HEAD_DIM
                && k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && !start_pos_dev.is_empty()
        );
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let win_i = i32::try_from(sliding_window)?;
        let slots_i = i32::try_from(ring_slots)?;
        let causal_i: i32 = i32::from(causal_block);
        let mut args = KernelArgs::default();
        args.ptr(&q, stream)
            .ptr(k_ring, stream)
            .ptr(v_ring, stream)
            .ptr_mut(&mut attn_out, stream)
            .ptr(start_pos_dev, stream)
            .i32(rows_i)
            .i32(qh_i)
            .i32(kvh_i)
            .i32(win_i)
            .i32(slots_i)
            .i32(causal_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(8))?, u32::try_from(q_heads)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_attention, cfg)?;
        }
        Ok(())
    }

    /// DMTP per-head Gemma `+1` RMSNorm + 64-dim partial NeoX RoPE (`head_dim = 256`) +
    /// sliding-ring or full KV store.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rope_store_256(
        &self,
        stream: &Arc<CudaStream>,
        q: Option<&mut CudaSlice<bf16>>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        q_norm: Option<&CudaSlice<bf16>>,
        k_norm: &CudaSlice<bf16>,
        k_ring: &mut CudaSlice<bf16>,
        v_ring: &mut CudaSlice<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        ring_slots: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 256;
        let k = k.view();
        let v = v.view();
        ensure!(rows > 0 && kv_heads > 0 && ring_slots > 0);
        ensure!(k.len() >= rows * kv_heads * HEAD_DIM && v.len() >= rows * kv_heads * HEAD_DIM);
        ensure!(k_norm.len() >= HEAD_DIM);
        ensure!(
            k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
        );
        ensure!(!start_pos_dev.is_empty());
        let active_q = if let (Some(qv), Some(qn)) = (q.as_deref(), q_norm) {
            ensure!(q_heads > 0 && qv.len() >= rows * q_heads * HEAD_DIM && qn.len() >= HEAD_DIM);
            q_heads
        } else {
            ensure!(
                q.is_none() && q_norm.is_none(),
                "q and q_norm must both be Some or both be None"
            );
            0
        };
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let slots_i = i32::try_from(ring_slots)?;
        let null_ptr: u64 = 0;
        // SAFETY: buffer shapes validated above; null pointers guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.dflash2_rope_store_256);
            if let Some(qv) = q {
                b.arg(qv);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(&k).arg(&v);
            if let Some(qn) = q_norm {
                b.arg(qn);
            } else {
                b.arg(&null_ptr);
            }
            let rd_addr = rope_delta_addr(stream, start_pos_dev);
            b.arg(k_norm)
                .arg(k_ring)
                .arg(v_ring)
                .arg(start_pos_dev)
                .arg(&rd_addr)
                .arg(&rows_i)
                .arg(&qh_i)
                .arg(&kvh_i)
                .arg(&slots_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(active_q + kv_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// DMTP sliding-window or full GQA block attention (`head_dim = 256`) with optional fused
    /// sigmoid output gate (`attn_out = attn * sigmoid(gate)`). Pass `sliding_window == 0` for
    /// full attention (no window clamp).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_attention_256_gated(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: Option<&CudaSlice<bf16>>,
        k_ring: &CudaSlice<bf16>,
        v_ring: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        sliding_window: usize,
        ring_slots: usize,
        causal_block: bool,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 256;
        let q = q.view();
        let mut attn_out = attn_out.view_mut();
        ensure!(
            rows > 0
                && q_heads > 0
                && kv_heads > 0
                && q_heads.is_multiple_of(kv_heads)
                && ring_slots > 0
        );
        if sliding_window > 0 {
            ensure!(ring_slots >= sliding_window + rows);
        }
        ensure!(
            q.len() >= rows * q_heads * HEAD_DIM
                && attn_out.len() >= rows * q_heads * HEAD_DIM
                && k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && !start_pos_dev.is_empty()
        );
        if let Some(g) = gate {
            ensure!(g.len() >= rows * q_heads * HEAD_DIM);
        }
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let win_i = i32::try_from(sliding_window)?;
        let slots_i = i32::try_from(ring_slots)?;
        let causal_i: i32 = i32::from(causal_block);
        let null_ptr: u64 = 0;
        // SAFETY: buffer shapes validated above; null gate pointer guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.dflash2_attention_256_gated);
            b.arg(&q);
            if let Some(g) = gate {
                b.arg(g);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(k_ring)
                .arg(v_ring)
                .arg(&mut attn_out)
                .arg(start_pos_dev)
                .arg(&rows_i)
                .arg(&qh_i)
                .arg(&kvh_i)
                .arg(&win_i)
                .arg(&slots_i)
                .arg(&causal_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA block-128×128 FP8-E4M3 routed expert MLP + deterministic
    /// combine + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped FP8-b128 expert Tensor Core pipeline arguments"
    )]
    pub fn experts_fp8_b128_grouped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        if scratch.down_pair.len() < pairs * hidden {
            scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
        }
        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.experts_gate_up_fp8_b128_grouped)
                .arg(&x)
                .arg(gate_w)
                .arg(gate_s)
                .arg(up_w)
                .arg(up_s)
                .arg(&mut *mid)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&inter_i)
                .arg(&hidden_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_down_fp8_b128_grouped)
                .arg(&*mid)
                .arg(down_w)
                .arg(down_s)
                .arg(&mut scratch.down_pair)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&hidden_i)
                .arg(&inter_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_combine_shared)
                .arg(&scratch.down_pair)
                .arg(topk_weights)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Asymmetric mixed-precision routed experts: NVFP4 `gate_proj`/`up_proj` +
    /// block-128×128 FP8 `down_proj` + fused `+ sigmoid(shared_gate) * shared_out`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or a CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the mixed NVFP4 gate/up + FP8-b128 down CUDA kernel launches"
    )]
    pub fn experts_nvfp4_gate_up_fp8_b128_down_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        ensure!(hidden.is_multiple_of(16) && hidden <= 2048);
        ensure!(inter.is_multiple_of(16) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            let gu_cfg = LaunchConfig {
                grid_dim: (u32::try_from((top_k * inter).div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut gu_args = KernelArgs::default();
            gu_args
                .ptr(&x, stream)
                .ptr(topk_ids, stream)
                .ptr(gate_w, stream)
                .ptr(gate_s, stream)
                .ptr(gate_s2, stream)
                .ptr(up_w, stream)
                .ptr(up_s, stream)
                .ptr(up_s2, stream)
                .ptr_mut(&mut *mid, stream)
                .i32(tk_i)
                .i32(inter_i)
                .i32(hidden_i);
            // SAFETY: decode-specialized PDL launch with verified dimensions.
            unsafe {
                gu_args.launch_pdl(
                    stream,
                    &self.laminar.qwen4_experts_gate_up_nvfp4_decode,
                    gu_cfg,
                )?;
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            // SAFETY: `shared_out` is visible after optional `stream.wait(ev)`.
            unsafe {
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(4))?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows * top_k)?,
                            u32::try_from(inter.div_ceil(4))?,
                            1,
                        ),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            // SAFETY: `shared_out` is visible after optional `stream.wait(ev)`.
            unsafe {
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA asymmetric routed experts: NVFP4 `gate_proj`/`up_proj` +
    /// block-128×128 FP8 `down_proj` + deterministic combine + fused shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or a CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the grouped NVFP4 gate/up + FP8-b128 down pipeline arguments"
    )]
    pub fn experts_nvfp4_gate_up_fp8_b128_down_grouped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        let use_nvfp4_tc = if cfg!(sm89) {
            rows >= 64
                && hidden.is_multiple_of(64)
                && inter.is_multiple_of(64)
                && scratch.q_val.len() >= rows * hidden
                && scratch.q_outer.len() >= rows
        } else {
            rows >= 64
                && hidden.is_multiple_of(128)
                && inter.is_multiple_of(128)
                && scratch.q_val.len() >= rows * (hidden / 2)
                && scratch.q_scales.len() >= rows * (hidden / 16)
                && scratch.q_outer.len() >= rows
        };

        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if use_nvfp4_tc {
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&x)
                    .arg(&rows_i)
                    .arg(&hidden_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_tc)
                    .arg(&scratch.q_val)
                    .arg(&scratch.q_scales)
                    .arg(&scratch.q_outer)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_TC_SMEM)?,
                    })?;
            } else {
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_grouped)
                    .arg(&x)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
            }
            if scratch.down_pair.len() < pairs * hidden {
                scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
            }
            stream
                .launch_builder(&self.experts_down_fp8_b128_grouped)
                .arg(&*mid)
                .arg(down_w)
                .arg(down_s)
                .arg(&mut scratch.down_pair)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&hidden_i)
                .arg(&inter_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_combine_shared)
                .arg(&scratch.down_pair)
                .arg(topk_weights)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA ModelOpt NVFP4 routed expert MLP + deterministic
    /// combine + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped NVFP4 expert Tensor Core pipeline arguments"
    )]
    pub fn experts_nvfp4_grouped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        self.experts_nvfp4_grouped_with_wait(
            stream,
            x,
            topk_ids,
            topk_weights,
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
            mid,
            scratch,
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
            None,
        )
    }

    /// Grouped NVFP4 MoE with optional deferred `shared_ready` wait right before
    /// `experts_combine_shared` so an `aux_stream` shared expert overlaps behind routed
    /// gate/up/down Tensor Core GEMMs.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the NVFP4 grouped MoE CUDA kernels with optional deferred event wait"
    )]
    pub fn experts_nvfp4_grouped_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        let use_nvfp4_tc = if cfg!(sm89) {
            rows >= 64
                && hidden.is_multiple_of(64)
                && inter.is_multiple_of(64)
                && scratch.q_val.len() >= (pairs * inter).max(rows * hidden)
                && scratch.q_outer.len() >= pairs
        } else {
            rows >= 64
                && hidden.is_multiple_of(128)
                && inter.is_multiple_of(128)
                && scratch.q_val.len() >= (pairs * (inter / 2)).max(rows * (hidden / 2))
                && scratch.q_scales.len() >= (pairs * (inter / 16)).max(rows * (hidden / 16))
                && scratch.q_outer.len() >= pairs
        };

        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if use_nvfp4_tc {
                // Non-PDL launch on first `quantize_rows_nvfp4` guarantees `expert_group` has
                // finished writing `tiles`/`group_counts`/`perm` before `pdl_trigger()` releases
                // `experts_gate_up_nvfp4_tc`'s pre-wait weight preloads.
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&x)
                    .arg(&rows_i)
                    .arg(&hidden_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                let mut gu_args = KernelArgs::default();
                gu_args
                    .ptr(&scratch.q_val, stream)
                    .ptr(&scratch.q_scales, stream)
                    .ptr(&scratch.q_outer, stream)
                    .ptr(gate_w, stream)
                    .ptr(gate_s, stream)
                    .ptr(gate_s2, stream)
                    .ptr(up_w, stream)
                    .ptr(up_s, stream)
                    .ptr(up_s2, stream)
                    .ptr_mut(&mut *mid, stream)
                    .ptr(&scratch.perm, stream)
                    .ptr(&scratch.tiles, stream)
                    .ptr(&scratch.group_counts, stream)
                    .i32(inter_i)
                    .i32(hidden_i)
                    .i32(tk_i);
                gu_args.launch_pdl(
                    stream,
                    &self.experts_gate_up_nvfp4_tc,
                    LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_TC_SMEM)?,
                    },
                )?;
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&*mid)
                    .arg(&pairs_i)
                    .arg(&inter_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(pairs.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                let mut dn_args = KernelArgs::default();
                dn_args
                    .ptr(&scratch.q_val, stream)
                    .ptr(&scratch.q_scales, stream)
                    .ptr(&scratch.q_outer, stream)
                    .ptr(down_w, stream)
                    .ptr(down_s, stream)
                    .ptr(down_s2, stream)
                    .ptr_mut(&mut scratch.down_pair, stream)
                    .ptr(&scratch.perm, stream)
                    .ptr(&scratch.tiles, stream)
                    .ptr(&scratch.group_counts, stream)
                    .i32(hidden_i)
                    .i32(inter_i)
                    .i32(tk_i);
                dn_args.launch_pdl(
                    stream,
                    &self.experts_down_nvfp4_tc,
                    LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_TC_SMEM)?,
                    },
                )?;
                if let Some(ev) = shared_ready {
                    stream.wait(ev)?;
                }
                let mut comb_args = KernelArgs::default();
                comb_args
                    .ptr(&scratch.down_pair, stream)
                    .ptr(topk_weights, stream)
                    .ptr(&shared_out, stream)
                    .ptr(&shared_gate, stream)
                    .ptr_mut(&mut out, stream)
                    .i32(rows_i)
                    .i32(tk_i)
                    .i32(hidden_i);
                comb_args.launch_pdl(
                    stream,
                    &self.experts_combine_shared,
                    LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            } else {
                if scratch.down_pair.len() < pairs * hidden {
                    scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
                }
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_grouped)
                    .arg(&x)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
                stream
                    .launch_builder(&self.experts_down_nvfp4_grouped)
                    .arg(&*mid)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(down_s2)
                    .arg(&mut scratch.down_pair)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&hidden_i)
                    .arg(&inter_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
                if let Some(ev) = shared_ready {
                    stream.wait(ev)?;
                }
                stream
                    .launch_builder(&self.experts_combine_shared)
                    .arg(&scratch.down_pair)
                    .arg(topk_weights)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Runs HINT4L or HINT4XL routed MoE experts and fuses the weighted shared-expert output:
    /// - `rows == 1` (`hidden == 2048, inter == 512, top_k <= 8`): fused-H256 BF16→BF16 decode
    ///   (`dp4a` default, or `SIPHON_HINT4_DECODE=w4a16`) with pre-H256 DRAM weight prefetch.
    /// - `rows >= 2` (verify, batch, prefill): `qwen4_expert_group` + H256 int8 activation quant +
    ///   variable-length grouped INT8 Tensor Core MMA (`gate_up + SwiGLU`, `down`) +
    ///   `qwen4_experts_combine_shared`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the routed MoE dispatch signature and handles decode + grouped prefill paths"
    )]
    pub fn experts_hint4_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        variant: Hint4Variant,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_up_w: &CudaSlice<u8>,
        gate_up_sel: &CudaSlice<u8>,
        gate_up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_sel: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        if rows == 1
            && hidden == crate::ops::hint4::DECODE_GATE_UP_K
            && inter == crate::ops::hint4::DECODE_DOWN_K
            && (1..=crate::ops::hint4::MAX_DECODE_TOP_K).contains(&top_k)
        {
            self.hint4.moe_gate_up_swiglu_decode(
                stream,
                variant,
                self.hint4_decode_mode,
                x,
                topk_ids,
                gate_up_w,
                gate_up_sel,
                gate_up_s,
                mid,
                num_experts,
                inter,
                top_k,
            )?;
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            let shared_out_v = shared_out.view();
            let shared_gate_v = shared_gate.view();
            return self.hint4.moe_down_combine_decode(
                stream,
                variant,
                self.hint4_decode_mode,
                &*mid,
                topk_ids,
                topk_weights,
                down_w,
                down_sel,
                down_s,
                Some(&shared_out_v),
                Some(&shared_gate_v),
                out,
                num_experts,
                hidden,
                top_k,
            );
        }

        let x_v = x.view();
        let shared_out_v = shared_out.view();
        let shared_gate_v = shared_gate.view();
        let mut out_v = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(crate::ops::hint4::BLOCK_K)
                && hidden.is_multiple_of(crate::ops::hint4::BLOCK_K)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
                && scratch.q_val.len() >= (rows * hidden).max(pairs * inter)
                && scratch.q_outer.len()
                    >= (rows * (hidden / crate::ops::hint4::BLOCK_K))
                        .max(pairs * (inter / crate::ops::hint4::BLOCK_K)),
            "invalid HINT4 grouped MoE scratch/dims for rows={rows}, pairs={pairs}"
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let hidden_i = i32::try_from(hidden)?;

        // SAFETY: buffer dimensions validated above; `qwen4_expert_group` fills `perm`/`tiles`/`group_counts`.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.hint4.h256_quant_b256f_rm(
            stream,
            &x_v,
            &mut scratch.q_val,
            &mut scratch.q_outer,
            rows,
            hidden,
        )?;
        self.hint4.moe_gate_up_swiglu_grouped(
            stream,
            variant,
            &scratch.q_val,
            &scratch.q_outer,
            gate_up_w,
            gate_up_sel,
            gate_up_s,
            mid,
            &scratch.perm,
            &scratch.tiles,
            &scratch.group_counts,
            max_tiles,
            inter,
            hidden,
            top_k,
        )?;
        self.hint4.h256_quant_b256f_rm(
            stream,
            &*mid,
            &mut scratch.q_val,
            &mut scratch.q_outer,
            pairs,
            inter,
        )?;
        self.hint4.moe_down_grouped(
            stream,
            variant,
            &scratch.q_val,
            &scratch.q_outer,
            down_w,
            down_sel,
            down_s,
            &mut scratch.down_pair,
            &scratch.perm,
            &scratch.tiles,
            &scratch.group_counts,
            max_tiles,
            hidden,
            inter,
        )?;
        if let Some(ev) = shared_ready {
            stream.wait(ev)?;
        }
        // SAFETY: `down_pair` holds `[pairs, hidden]` BF16 outputs written by `moe_down_grouped`,
        // which calls `pdl_trigger()` so `experts_combine_shared` overlaps via `pdl_wait()`.
        let mut comb_args = KernelArgs::default();
        comb_args
            .ptr(&scratch.down_pair, stream)
            .ptr(topk_weights, stream)
            .ptr(&shared_out_v, stream)
            .ptr(&shared_gate_v, stream)
            .ptr_mut(&mut out_v, stream)
            .i32(rows_i)
            .i32(tk_i)
            .i32(hidden_i);
        unsafe {
            comb_args.launch_pdl(
                stream,
                &self.experts_combine_shared,
                LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// In-place rank-`k` output-space directional projection:
    /// `y[row] <- y[row] - strength * B (B^T y[row])`.
    ///
    /// `y` is `[rows, hidden]` BF16 and `basis` is `[rank, hidden]` F32 (row-major).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are inconsistent, `rank > 32`, or the launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn project_out_basis(
        &self,
        stream: &Arc<CudaStream>,
        y: &mut impl DeviceOut<bf16>,
        basis: &impl DeviceIn<f32>,
        rows: usize,
        hidden: usize,
        rank: usize,
        strength: f32,
    ) -> anyhow::Result<()> {
        if rows == 0 || rank == 0 || strength == 0.0 {
            return Ok(());
        }
        let mut y = y.view_mut();
        let basis = basis.view();
        ensure!(
            rank <= 32,
            "project_out_basis supports rank <= 32, got {rank}"
        );
        ensure!(
            y.len() >= rows * hidden && basis.len() == rank * hidden,
            "project_out_basis shape mismatch: y={} basis={} rows={rows} hidden={hidden} rank={rank}",
            y.len(),
            basis.len()
        );
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let rank_i = i32::try_from(rank)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr_mut(&mut y, stream)
            .ptr(&basis, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(rank_i)
            .f32(strength);
        // SAFETY: buffer lengths and rank bounds validated above; kernel preloads read-only `basis`
        // before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.project_out_basis, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched PLE gather (FP8) + history update across `batch` independent sequences.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE gather + update CUDA kernel signatures"
    )]
    pub fn ple_gather_fp8_batch(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let batch_i = i32::try_from(batch)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let hd_i = i32::try_from(ple_head_dim)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, u32::try_from(ngram_heads)?, 1),
            block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `ple_table` is UVA host-mapped, `hist_ptrs` holds valid per-slot device pointers.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8_batch)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&hpn_i)
                .arg(&hd_i)
                .arg(&eos_id)
                .launch(cfg)?;
            stream
                .launch_builder(&self.ple_update_hist_batch)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(&batch_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (u32::try_from(batch.next_multiple_of(32).min(256))?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched PLE gather (BF16) + history update across `batch` independent sequences.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE gather + update CUDA kernel signatures"
    )]
    pub fn ple_gather_bf16_batch(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let batch_i = i32::try_from(batch)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let hd_i = i32::try_from(ple_head_dim)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, u32::try_from(ngram_heads)?, 1),
            block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `ple_table` is UVA host-mapped, `hist_ptrs` holds valid per-slot device pointers.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16_batch)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&hpn_i)
                .arg(&hd_i)
                .arg(&eos_id)
                .launch(cfg)?;
            stream
                .launch_builder(&self.ple_update_hist_batch)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(&batch_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (u32::try_from(batch.next_multiple_of(32).min(256))?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched PLE dilated depthwise conv1d + SiLU + residual add.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE dilated conv CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_batch(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        batch: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let batch_i = i32::try_from(batch)?;
        let ch_i = i32::try_from(channels)?;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(batch)?,
                u32::try_from(channels.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: per-slot conv buffers sized `[9, channels]`.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_batch)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_ptrs)
                .arg(slot_ids)
                .arg(&batch_i)
                .arg(&ch_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched Gated DeltaNet depthwise conv1d + SiLU (PDL).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN conv CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_batch(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let cfg = if channels.is_multiple_of(8) {
            LaunchConfig {
                grid_dim: (
                    u32::try_from((channels / 8).div_ceil(64))?,
                    u32::try_from(batch)?,
                    1,
                ),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (
                    u32::try_from(channels.div_ceil(BLOCK_256 as usize))?,
                    u32::try_from(batch)?,
                    1,
                ),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(channels)?);
        // SAFETY: per-slot conv buffers sized `[3, channels]`; only read-only weight preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_batch, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched Gated DeltaNet exact F32 recurrence (1 step per slot, PDL, bit-exact with B=1).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 4)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states sized `[num_v_heads, 128, 128]`; only read-only `a_log`/`dt_bias`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_recurrence_batch, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA KV prep (BF16 KV cache).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(batch)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        // SAFETY: per-slot KV caches have capacity > `positions[r]`.
        unsafe {
            stream
                .launch_builder(&self.qsa_prep_kv_batch)
                .arg(&q_proj_out)
                .arg(&k_proj_out)
                .arg(&v_proj_out)
                .arg(q_norm_w)
                .arg(k_norm_w)
                .arg(&mut q_out)
                .arg(&mut gate_out)
                .arg(k_ptrs)
                .arg(v_ptrs)
                .arg(slot_ids)
                .arg(positions)
                .arg(&rd_addr)
                .arg(&batch_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA KV prep (FP8 KV cache).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA FP8 KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_fp8_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant_batch(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            slot_ids,
            positions,
            rope_deltas,
            batch,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    /// Multi-slot batched QSA KV prep for per-32-element NVFP4 (E2M1) host/GPU caches.
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "mirrors the batched QSA KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_nvfp4_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant_batch(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            slot_ids,
            positions,
            rope_deltas,
            batch,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "shared batched QSA KV prep launcher for FP8 and NVFP4"
    )]
    fn qsa_prep_kv_quant_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
        nvfp4: bool,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(batch)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let func = if nvfp4 {
            &self.qsa_prep_kv_nvfp4_batch
        } else {
            &self.qsa_prep_kv_fp8_batch
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        // SAFETY: per-slot quantized KV caches have capacity > `positions[r]`.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr(k_q_ptrs, stream)
                .ptr(k_s_ptrs, stream)
                .ptr(v_q_ptrs, stream)
                .ptr(v_s_ptrs, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(batch_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA indexer (query prep + key tail/group compression + optional top-k).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer CUDA kernels"
    )]
    pub fn qsa_indexer_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let batch_i = i32::try_from(batch)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let uk_fn = if idx_fp8 {
            &self.qsa_indexer_update_k_batch_fp8
        } else {
            &self.qsa_indexer_update_k_batch
        };
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_batch_fp8
        } else {
            &self.qsa_indexer_score_batch
        };
        // SAFETY: per-slot indexer caches sized for `max_groups`.
        unsafe {
            let mut uk_args = KernelArgs::default();
            uk_args
                .ptr(&idx_qk, stream)
                .ptr(k_ln_w, stream)
                .ptr(tail_ptrs, stream)
                .ptr(k_comp_ptrs, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(batch_i)
                .f32(eps)
                .f32(rope_theta);
            uk_args.launch_pdl(
                stream,
                uk_fn,
                LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            if run_select {
                let mut pq_args = KernelArgs::default();
                pq_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr_mut(&mut *q_idx, stream)
                    .ptr(positions, stream)
                    .u64(rd_addr)
                    .i32(batch_i)
                    .f32(eps)
                    .f32(rope_theta);
                pq_args.launch_pdl(
                    stream,
                    &self.qsa_indexer_prep_q_batch,
                    LaunchConfig {
                        grid_dim: (u32::try_from(batch * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
                let g_blocks = max_groups.div_ceil(16).clamp(1, 256);
                let tile_rows = (score_scratch.len() / max_groups.max(1)).clamp(1, batch);
                for row_off in (0..batch).step_by(tile_rows) {
                    let tile = (batch - row_off).min(tile_rows);
                    let row_off_i = i32::try_from(row_off)?;
                    let tile_i = i32::try_from(tile)?;
                    stream
                        .launch_builder(score_fn)
                        .arg(&*q_idx)
                        .arg(k_comp_ptrs)
                        .arg(&mut *score_scratch)
                        .arg(slot_ids)
                        .arg(positions)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(g_blocks)?, u32::try_from(tile)?, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    stream
                        .launch_builder(&self.qsa_indexer_topk_batch)
                        .arg(&*score_scratch)
                        .arg(&mut *selected_groups)
                        .arg(positions)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, 1, 1),
                            block_dim: (1024, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
        }
        Ok(())
    }

    /// Runs QSA indexer Q-prep + sparse group scoring + top-K selection across `rows` rows
    /// (paired with `qsa_indexer_update_k_batch_verify` or `qsa_indexer_update_k_ragged_batch`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer select CUDA kernel signature"
    )]
    pub fn qsa_indexer_select_only_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        k_comp_ptrs: &CudaSlice<u64>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_batch_fp8
        } else {
            &self.qsa_indexer_score_batch
        };
        // SAFETY: per-slot indexer caches sized for `max_groups`.
        unsafe {
            let mut pq_args = KernelArgs::default();
            pq_args
                .ptr(&idx_qk, stream)
                .ptr(q_ln_w, stream)
                .ptr_mut(&mut *q_idx, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(rows_i)
                .f32(eps)
                .f32(rope_theta);
            pq_args.launch_pdl(
                stream,
                &self.qsa_indexer_prep_q_batch,
                LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            let g_blocks = max_groups.div_ceil(16).clamp(1, 256);
            let tile_rows = (score_scratch.len() / max_groups.max(1)).clamp(1, rows);
            for row_off in (0..rows).step_by(tile_rows) {
                let tile = (rows - row_off).min(tile_rows);
                let row_off_i = i32::try_from(row_off)?;
                let tile_i = i32::try_from(tile)?;
                stream
                    .launch_builder(score_fn)
                    .arg(&*q_idx)
                    .arg(k_comp_ptrs)
                    .arg(&mut *score_scratch)
                    .arg(slot_ids)
                    .arg(positions)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(g_blocks)?, u32::try_from(tile)?, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.qsa_indexer_topk_batch)
                    .arg(&*score_scratch)
                    .arg(&mut *selected_groups)
                    .arg(positions)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(tile)?, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Multi-slot batched BF16 QSA attention (bit-exact with `qsa_attention`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched BF16 QSA attention CUDA kernel signature"
    )]
    pub fn qsa_attention_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        // SAFETY: per-slot BF16 KV caches have capacity > `positions[r]`.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention_batch)
                .arg(&q)
                .arg(&gate)
                .arg(k_ptrs)
                .arg(v_ptrs)
                .arg(selected_groups)
                .arg(&mut attn_out)
                .arg(slot_ids)
                .arg(positions)
                .arg(&batch_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&gb_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Adaptive KV split count for batched FP8/NVFP4 QSA attention: keeps 64 splits for `B <= 8`
    /// (100% 0-ULP bit-exact with `B = 1`), scales down (`16/8/4`) for `B = 9..63`, and uses the
    /// direct single-split kernel (`1`) for `B >= 64` (eliminating `part_o` traffic and the
    /// `split_reduce_n` launch).
    #[must_use]
    pub const fn batch_qsa_splits(batch: usize) -> usize {
        if batch <= 8 {
            64
        } else if batch <= 16 {
            16
        } else if batch <= 32 {
            8
        } else if batch < 64 {
            4
        } else {
            1
        }
    }

    /// Multi-slot batched FP8 split-KV (or direct single-split for `B >= 64`) GQA8 QSA attention.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched split-KV FP8 QSA attention CUDA kernel signatures"
    )]
    pub fn qsa_attention_fp8_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        host_kv: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_quant_split_batch(
            stream,
            q,
            gate,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            selected_groups,
            split,
            attn_out,
            slot_ids,
            positions,
            batch,
            num_q_heads,
            num_kv_heads,
            group_budget,
            false,
            host_kv,
        )
    }

    /// Multi-slot batched split-KV (or direct single-split for `B >= 64`) NVFP4 (E2M1) QSA
    /// attention reading packed 4-bit KV via coalesced 128B PCIe bursts with on-the-fly
    /// bit-exact E4M3 unpacking.
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "mirrors the batched split-KV NVFP4 QSA attention CUDA kernel signatures"
    )]
    pub fn qsa_attention_nvfp4_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        self.qsa_attention_quant_split_batch(
            stream,
            q,
            gate,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            selected_groups,
            split,
            attn_out,
            slot_ids,
            positions,
            batch,
            num_q_heads,
            num_kv_heads,
            group_budget,
            true,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "shared batched split-KV and direct launcher for FP8, FP8-host, and NVFP4-host"
    )]
    fn qsa_attention_quant_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        nvfp4: bool,
        host_kv: bool,
    ) -> anyhow::Result<()> {
        let num_splits = Self::batch_qsa_splits(batch);
        ensure!(
            num_kv_heads > 0 && num_q_heads == num_kv_heads * 8,
            "qsa_attention_quant_split_batch requires GQA ratio 8"
        );
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        if num_splits == 1 {
            let direct_fn = if nvfp4 {
                &self.qsa_attention_nvfp4_direct_gqa8_batch
            } else if host_kv {
                &self.qsa_attention_fp8_host_direct_gqa8_batch
            } else {
                &self.qsa_attention_fp8_direct_gqa8_batch
            };
            // SAFETY: per-slot quantized KV caches have capacity > `positions[r]` and `attn_out` holds `batch * num_q_heads * 256` BF16.
            unsafe {
                let mut direct_args = KernelArgs::default();
                direct_args
                    .ptr(&q, stream)
                    .ptr(&gate, stream)
                    .ptr(k_q_ptrs, stream)
                    .ptr(k_s_ptrs, stream)
                    .ptr(v_q_ptrs, stream)
                    .ptr(v_s_ptrs, stream)
                    .ptr(selected_groups, stream)
                    .ptr_mut(&mut attn_out, stream)
                    .ptr(slot_ids, stream)
                    .ptr(positions, stream)
                    .i32(batch_i)
                    .i32(nq_i)
                    .i32(nkv_i)
                    .i32(gb_i);
                direct_args.launch_pdl(
                    stream,
                    direct_fn,
                    LaunchConfig {
                        grid_dim: (u32::try_from(batch)?, u32::try_from(num_kv_heads)?, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            }
            return Ok(());
        }
        let max_row_splits = split.max_rows * QsaSplitScratch::SPLITS;
        ensure!(
            batch * num_splits <= max_row_splits,
            "qsa_attention_quant_split_batch batch={batch} x splits={num_splits} exceeds scratch capacity {max_row_splits}"
        );
        let ns_i = i32::try_from(num_splits)?;
        let attn_fn = if nvfp4 {
            &self.qsa_attention_nvfp4_split_gqa8_batch
        } else if host_kv {
            &self.qsa_attention_fp8_host_split_gqa8_batch
        } else {
            &self.qsa_attention_fp8_split_gqa8_batch
        };
        // SAFETY: per-slot quantized KV caches have capacity > `positions[r]` and `split` sized for `batch * num_splits`.
        unsafe {
            let mut attn_args = KernelArgs::default();
            attn_args
                .ptr(&q, stream)
                .ptr(k_q_ptrs, stream)
                .ptr(k_s_ptrs, stream)
                .ptr(v_q_ptrs, stream)
                .ptr(v_s_ptrs, stream)
                .ptr(selected_groups, stream)
                .ptr_mut(&mut split.part_m, stream)
                .ptr_mut(&mut split.part_l, stream)
                .ptr_mut(&mut split.part_o, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .i32(batch_i)
                .i32(nq_i)
                .i32(nkv_i)
                .i32(gb_i)
                .i32(ns_i);
            attn_args.launch_pdl(
                stream,
                attn_fn,
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(num_kv_heads)?,
                        u32::try_from(num_splits)?,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            if num_splits == QsaSplitScratch::SPLITS {
                self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                    stream,
                    (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 8),
                    &split.part_m,
                    &split.part_l,
                    &split.part_o,
                    &gate,
                    &mut attn_out,
                    batch_i,
                    nq_i,
                )?;
            } else {
                let red_cfg = LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 8),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut red_args = KernelArgs::default();
                red_args
                    .ptr(&split.part_m, stream)
                    .ptr(&split.part_l, stream)
                    .ptr(&split.part_o, stream)
                    .ptr(&gate, stream)
                    .ptr_mut(&mut attn_out, stream)
                    .i32(batch_i)
                    .i32(nq_i)
                    .i32(ns_i);
                red_args.launch_pdl(stream, &self.qsa_attention_fp8_split_reduce_n, red_cfg)?;
            }
        }
        Ok(())
    }

    /// Multi-segment PDL NVFP4-4o6 Tensor Core dense projection (`k in {256, 512, 2048, 4096, 8192}`,
    /// `rows >= 1`, up to 4 segments sharing `x`). Uses exact BF16 scaled E2M1×E4M3 MMA and
    /// preserves bit-exact K-order across `rows = 1`, `2..=8`, `9..=16`, and `> 16`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    pub fn linear_nvfp4_mma_rows(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, u64, usize)],
        x_ptr: u64,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows >= 1 && (1..=4).contains(&segs.len()),
            "linear_nvfp4_mma_rows requires rows >= 1 and 1..=4 segments"
        );
        let (func, block_dim, tile_rows, row_tile) = match (k, rows) {
            (256, 1..=8) => (&self.linear_nvfp4_k256_rows, 32u32, 16usize, 8usize),
            (256, _) => (&self.linear_nvfp4_k256_rows16, 32u32, 16usize, 16usize),
            (512, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k512_rows,
                64u32,
                8usize,
                8usize,
            ),
            (512, _) => (
                &self.laminar.qwen4_linear_nvfp4_k512_rows16,
                BLOCK_128,
                16usize,
                16usize,
            ),
            (2048, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k2048_rows,
                BLOCK_128,
                16usize,
                8usize,
            ),
            (2048, _) => (
                &self.laminar.qwen4_linear_nvfp4_k2048_rows16,
                BLOCK_256,
                16usize,
                16usize,
            ),
            (4096, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k4096_rows,
                BLOCK_128,
                8usize,
                8usize,
            ),
            (4096, _) => (
                &self.laminar.qwen4_linear_nvfp4_k4096_rows16,
                BLOCK_256,
                16usize,
                16usize,
            ),
            (8192, _) => (&self.linear_nvfp4_k8192_rows16, BLOCK_256, 16usize, 16usize),
            _ => anyhow::bail!("linear_nvfp4_mma_rows unsupported k={k}"),
        };
        let total_n: usize = segs.iter().map(|s| s.4).sum();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(total_n.div_ceil(tile_rows))?,
                u32::try_from(rows.div_ceil(row_tile))?,
                1,
            ),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        for i in 0..4 {
            let (w_ptr, scale_ptr, outer_ptr, o_ptr, out_rows) =
                segs.get(i).copied().unwrap_or((0, 0, 0, 0, 0));
            args.u64(w_ptr)
                .u64(scale_ptr)
                .u64(outer_ptr)
                .u64(o_ptr)
                .i32(i32::try_from(out_rows)?);
        }
        args.u64(x_ptr).i32(i32::try_from(rows)?);
        // SAFETY: callers validate segment device pointers and sizes; kernel preloads only
        // read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// PDL fused NVFP4-4o6 shared-expert `gate_proj` + `up_proj` (`[inter, 2048]`) + SwiGLU
    /// (`rows` in `1..=16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused NVFP4 shared-expert SwiGLU CUDA kernel signature"
    )]
    pub fn shared_gate_up_swiglu_nvfp4_rows(
        &self,
        stream: &Arc<CudaStream>,
        gate_w: &impl DeviceIn<u8>,
        gate_s: &impl DeviceIn<u8>,
        gate_s2: &impl DeviceIn<f32>,
        up_w: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<u8>,
        up_s2: &impl DeviceIn<f32>,
        x: &impl DeviceIn<bf16>,
        act_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows),
            "shared_gate_up_swiglu_nvfp4_rows requires 1..=128 rows"
        );
        if rows <= 8 {
            ensure!(
                gate_w.view().len() >= inter * 1024
                    && gate_s.view().len() >= inter * 128
                    && gate_s2.view().len() >= inter
            );
            ensure!(
                up_w.view().len() >= inter * 1024
                    && up_s.view().len() >= inter * 128
                    && up_s2.view().len() >= inter
            );
            ensure!(x.view().len() >= rows * 2048 && act_out.view_mut().len() >= rows * inter);
            return self.laminar.launch_qwen4_shared_gate_up_swiglu_nvfp4_rows(
                stream,
                (u32::try_from(inter.div_ceil(4))?, 1, 1),
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                x,
                act_out,
                i32::try_from(rows)?,
                i32::try_from(inter)?,
            );
        }
        let gate_w = gate_w.view();
        let gate_s = gate_s.view();
        let gate_s2 = gate_s2.view();
        let up_w = up_w.view();
        let up_s = up_s.view();
        let up_s2 = up_s2.view();
        let x = x.view();
        let mut act_out = act_out.view_mut();
        ensure!(
            gate_w.len() >= inter * 1024 && gate_s.len() >= inter * 128 && gate_s2.len() >= inter
        );
        ensure!(up_w.len() >= inter * 1024 && up_s.len() >= inter * 128 && up_s2.len() >= inter);
        ensure!(x.len() >= rows * 2048 && act_out.len() >= rows * inter);
        let row_tiles = u32::try_from(rows.div_ceil(16))?;
        self.laminar
            .launch_qwen4_shared_gate_up_swiglu_nvfp4_rows16(
                stream,
                (u32::try_from(inter.div_ceil(4))?, row_tiles, 1),
                &gate_w,
                &gate_s,
                &gate_s2,
                &up_w,
                &up_s,
                &up_s2,
                &x,
                &mut act_out,
                i32::try_from(rows)?,
                i32::try_from(inter)?,
            )
    }

    /// Fused 2-kernel PDL NVFP4-4o6 hyper-connection (`input_mix_down`, optional `block_inject`,
    /// `hc_silu_div`, `input_mix_up`, and `hc_mix`) for `hidden = 2048, hc_count = 4, lr = 256`,
    /// `rows = 1..=16`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches fused NVFP4 HC down/reduce/up CUDA kernels across rows<=8 and rows>8"
    )]
    pub fn hc_nvfp4_fused_rows(
        &self,
        stream: &Arc<CudaStream>,
        down_w: &impl DeviceIn<u8>,
        down_s: &impl DeviceIn<u8>,
        down_s2: &impl DeviceIn<f32>,
        up_w: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<u8>,
        up_s2: &impl DeviceIn<f32>,
        inject_w: Option<&CudaSlice<bf16>>,
        hn: &impl DeviceIn<bf16>,
        partials: &mut CudaSlice<f32>,
        pre_down_buf: &mut CudaSlice<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        inj_w_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
    ) -> anyhow::Result<()> {
        const HIDDEN: usize = 2048;
        const HC_COUNT: usize = 4;
        const HC_H: usize = HIDDEN * HC_COUNT;
        const LR: usize = 256;
        const SPLITS: usize = 8;

        ensure!(
            (1..=64).contains(&rows),
            "hc_nvfp4_fused_rows requires 1..=64 rows"
        );
        let down_w = down_w.view();
        let down_s = down_s.view();
        let down_s2 = down_s2.view();
        let up_w = up_w.view();
        let up_s = up_s.view();
        let up_s2 = up_s2.view();
        let hn = hn.view();
        let mut mixed = mixed.view_mut();
        ensure!(
            down_w.len() >= LR * (HC_H / 2)
                && down_s.len() >= LR * (HC_H / 16)
                && down_s2.len() >= LR
        );
        ensure!(
            up_w.len() >= HC_H * (LR / 2) && up_s.len() >= HC_H * (LR / 16) && up_s2.len() >= HC_H
        );
        ensure!(hn.len() >= rows * HC_H && mixed.len() >= rows * HIDDEN);

        let has_inj = inject_w.is_some() && inj_w_out.is_some();
        let stride = LR + if has_inj { HC_COUNT } else { 0 };
        ensure!(partials.len() >= SPLITS * rows * stride);
        ensure!(pre_down_buf.len() >= rows * LR);

        let (inj_w_ptr, inj_out_ptr) = match (inject_w, inj_w_out) {
            (Some(iw), Some(io)) => {
                ensure!(iw.len() >= HC_COUNT * HC_H);
                ensure!(io.len() >= rows * HC_COUNT);
                (iw.device_ptr(stream).0, io.device_ptr_mut(stream).0)
            }
            _ => (0u64, 0u64),
        };

        let rows_i = i32::try_from(rows)?;
        let stride_i = i32::try_from(stride)?;
        let (down_fn, down_tiles, row_tiles) = if rows <= 8 {
            (&self.hc_down_splitk_nvfp4_rows, 32u32, 1u32)
        } else {
            (
                &self.hc_down_splitk_nvfp4_rows16,
                16u32,
                u32::try_from(rows.div_ceil(16))?,
            )
        };
        let down_cfg = LaunchConfig {
            grid_dim: (down_tiles + u32::from(has_inj), SPLITS as u32, row_tiles),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut down_args = KernelArgs::default();
        down_args
            .ptr(&down_w, stream)
            .ptr(&down_s, stream)
            .u64(inj_w_ptr)
            .ptr(&hn, stream)
            .ptr_mut(partials, stream)
            .i32(rows_i)
            .i32(stride_i);
        // SAFETY: buffer shapes validated above; only read-only weights/scales are preloaded before `pdl_wait()`.
        unsafe {
            down_args.launch_pdl(stream, down_fn, down_cfg)?;
        }

        let use_separate_reduce = if cfg!(sm89) { rows >= 4 } else { rows >= 2 };
        let pre_down_ptr = if use_separate_reduce {
            let red_cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut red_args = KernelArgs::default();
            red_args
                .ptr(&down_s2, stream)
                .ptr(partials, stream)
                .ptr_mut(pre_down_buf, stream)
                .u64(inj_out_ptr)
                .i32(rows_i)
                .i32(stride_i);
            // SAFETY: buffer shapes validated above; only read-only `down_s2` is preloaded before `pdl_wait()`.
            unsafe {
                red_args.launch_pdl(stream, &self.laminar.qwen4_hc_down_reduce_silu, red_cfg)?;
            }
            pre_down_buf.device_ptr(stream).0
        } else {
            0u64
        };

        let up_cfg = if rows > 8 {
            LaunchConfig {
                grid_dim: ((HIDDEN / 16) as u32, row_tiles, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: ((HIDDEN / 8) as u32, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let mut up_args = KernelArgs::default();
        up_args
            .ptr(&up_w, stream)
            .ptr(&up_s, stream)
            .ptr(&up_s2, stream);
        let up_fn = if rows > 8 {
            up_args
                .ptr(pre_down_buf, stream)
                .ptr(&hn, stream)
                .ptr_mut(&mut mixed, stream)
                .i32(rows_i);
            &self.hc_up_mix_nvfp4_rows16
        } else {
            up_args
                .ptr(&down_s2, stream)
                .ptr(partials, stream)
                .u64(pre_down_ptr)
                .ptr(&hn, stream)
                .ptr_mut(&mut mixed, stream)
                .u64(inj_out_ptr)
                .i32(rows_i)
                .i32(stride_i);
            &self.hc_up_mix_nvfp4_rows
        };
        // SAFETY: buffer shapes validated above; only read-only weights/scales are preloaded before `pdl_wait()`.
        unsafe {
            up_args.launch_pdl(stream, up_fn, up_cfg)?;
        }
        Ok(())
    }

    /// Single-stream Gated DeltaNet recurrence with FP16 (`is_bf16 = false`) or BF16
    /// (`is_bf16 = true`) recurrent state storage (updated in FP32 registers, rounded per step).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?);
        let func = if is_bf16 {
            &self.gdn_recurrence_bf16
        } else {
            &self.gdn_recurrence_fp16
        };
        // SAFETY: state is `[value_heads, 128, 128]` U16; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// 3-in-1 single-token decode GDN step: fuses `gdn_conv1d_silu` + `gdn_recurrence_{fp16,bf16}`
    /// + `rms_norm_gated` into one PDL kernel (0-ULP bit-exact with the 3-kernel path).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused 3-in-1 GDN decode CUDA kernel signature"
    )]
    pub fn gdn_fused_step_u16(
        &self,
        stream: &Arc<CudaStream>,
        raw_qkv: &impl DeviceIn<bf16>,
        conv_w: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        fused_ba: Option<(&impl DeviceIn<bf16>, &CudaSlice<bf16>, &CudaSlice<bf16>)>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        z_in: &impl DeviceIn<bf16>,
        norm_w: &CudaSlice<bf16>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        normed_out: &mut impl DeviceOut<bf16>,
        qk_done: &mut impl DeviceOut<u32>,
        head_done: &mut impl DeviceOut<u32>,
        key_heads: usize,
        value_heads: usize,
        eps: f32,
        use_sigmoid: bool,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        let raw_qkv = raw_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let z_in = z_in.view();
        let mut core_out = core_out.view_mut();
        let mut normed_out = normed_out.view_mut();
        let mut qk_done = qk_done.view_mut();
        let mut head_done = head_done.view_mut();
        let x_mixed_view = fused_ba.map(|(x, _, _)| x.view());
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&raw_qkv, stream)
            .ptr(conv_w, stream)
            .ptr_mut(conv_state, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream);
        if let (Some(xm), Some((_, wb, wa))) = (&x_mixed_view, fused_ba) {
            args.ptr(xm, stream).ptr(wb, stream).ptr(wa, stream);
        } else {
            args.u64(0).u64(0).u64(0);
        }
        args.ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(&z_in, stream)
            .ptr(norm_w, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .ptr_mut(&mut normed_out, stream)
            .ptr_mut(&mut qk_done, stream)
            .ptr_mut(&mut head_done, stream)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?)
            .f32(eps)
            .i32(i32::from(use_sigmoid));
        let func = if is_bf16 {
            &self.gdn_fused_step_bf16
        } else {
            &self.gdn_fused_step_fp16
        };
        // SAFETY: buffers validated by caller; only read-only weights (`conv_w`, `a_log`, `dt_bias`,
        // `norm_w`) are loaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core GDN prefill (`rows >= 64`) reading/writing FP16 or BF16 state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Chunk-64 GDN prefill CUDA kernel signature"
    )]
    pub fn gdn_prefill_chunk64_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        if rows < 64
            || rows > scratch.max_rows
            || key_heads != scratch.key_heads
            || value_heads != scratch.value_heads
        {
            return self.gdn_recurrence_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                state,
                core_out,
                rows,
                key_heads,
                value_heads,
                is_bf16,
            );
        }
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let num_chunks = u32::try_from(rows.div_ceil(64))?;
        let vh_u32 = u32::try_from(value_heads)?;
        let state_fn = if is_bf16 {
            &self.gdn_chunk64_state_bf16
        } else {
            &self.gdn_chunk64_state_fp16
        };
        // SAFETY: scratch buffers are sized for `max_rows >= rows` and exact `key_heads`/`value_heads`.
        unsafe {
            stream
                .launch_builder(&self.gdn_chunk64_wy)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(&mut scratch.q_norm)
                .arg(&mut scratch.k_norm)
                .arg(&mut scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.gamma)
                .arg(&mut scratch.exp_g)
                .arg(&mut scratch.exp_tail)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 50_176,
                })?;
            stream
                .launch_builder(state_fn)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.qs)
                .arg(&scratch.exp_g)
                .arg(&scratch.exp_tail)
                .arg(state)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_out)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.u)
                .arg(&scratch.qs)
                .arg(&scratch.gamma)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence for FP16/BF16 recurrent state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GDN verify-record CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<u16>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= 32,
            "gdn_recurrence_verify_record_u16 requires rows <= 32, got {rows}"
        );
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let func = if is_bf16 {
            &self.gdn_recurrence_verify_record_bf16
        } else {
            &self.gdn_recurrence_verify_record_fp16
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_in, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(key_heads_i).i32(value_heads_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `state_in` is `[value_heads, 128, 128]` U16 and record buffers are sized for `rows`;
        // only read-only `(a_log, dt_bias)` are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Batched post-verify GDN state commit across all GDN layers for FP16/BF16 state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch_u16(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        self.gdn_commit_replay_batch_u16_slot(
            stream,
            layer_ptrs,
            num_layers,
            slot,
            conv_elems,
            keep,
            leaf_row,
            key_heads,
            value_heads,
            is_bf16,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_u16_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let num_layers_i = i32::try_from(num_layers)?;
        let slot_i = i32::try_from(slot)?;
        let conv_i = i32::try_from(conv_elems)?;
        let keep_i = i32::try_from(keep)?;
        let leaf_i = match leaf_row {
            Some(r) => i32::try_from(r)?,
            None => -1,
        };
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let grid_y = if slot_ptr.is_some() {
            1u32
        } else {
            u32::try_from(num_layers)?
        };
        let func = if is_bf16 {
            &self.gdn_commit_replay_batch_bf16
        } else {
            &self.gdn_commit_replay_batch_fp16
        };
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(func)
                .arg(layer_ptrs)
                .arg(&num_layers_i)
                .arg(&slot_i)
                .arg(&conv_i)
                .arg(&keep_i)
                .arg(&leaf_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched GDN recurrence (`B = 2..=16`) with vectorized `uint2` `.cs` FP16/BF16
    /// state loads & stores.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        let func = if is_bf16 {
            &self.gdn_recurrence_batch_bf16
        } else {
            &self.gdn_recurrence_batch_fp16
        };
        // SAFETY: per-slot states sized `[num_v_heads, 128, 128]` U16; only read-only `a_log`/`dt_bias`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-stream / short-chunk GDN recurrence with dynamic per-v-col E4M3 FP8 state storage.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the FP8 GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u8>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?);
        // SAFETY: `state` holds `value_heads * 16_896` bytes; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_recurrence_fp8, cfg)?;
        }
        Ok(())
    }

    /// 3-in-1 single-token decode GDN step with dynamic per-v-col E4M3 FP8 state storage.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused 3-in-1 FP8 GDN decode CUDA kernel signature"
    )]
    pub fn gdn_fused_step_fp8(
        &self,
        stream: &Arc<CudaStream>,
        raw_qkv: &impl DeviceIn<bf16>,
        conv_w: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        fused_ba: Option<(&impl DeviceIn<bf16>, &CudaSlice<bf16>, &CudaSlice<bf16>)>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        z_in: &impl DeviceIn<bf16>,
        norm_w: &CudaSlice<bf16>,
        state: &mut CudaSlice<u8>,
        core_out: &mut impl DeviceOut<bf16>,
        normed_out: &mut impl DeviceOut<bf16>,
        qk_done: &mut impl DeviceOut<u32>,
        head_done: &mut impl DeviceOut<u32>,
        key_heads: usize,
        value_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let raw_qkv = raw_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let z_in = z_in.view();
        let mut core_out = core_out.view_mut();
        let mut normed_out = normed_out.view_mut();
        let mut qk_done = qk_done.view_mut();
        let mut head_done = head_done.view_mut();
        let x_mixed_view = fused_ba.map(|(x, _, _)| x.view());
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&raw_qkv, stream)
            .ptr(conv_w, stream)
            .ptr_mut(conv_state, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream);
        if let (Some(xm), Some((_, wb, wa))) = (&x_mixed_view, fused_ba) {
            args.ptr(xm, stream).ptr(wb, stream).ptr(wa, stream);
        } else {
            args.u64(0).u64(0).u64(0);
        }
        args.ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(&z_in, stream)
            .ptr(norm_w, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .ptr_mut(&mut normed_out, stream)
            .ptr_mut(&mut qk_done, stream)
            .ptr_mut(&mut head_done, stream)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?)
            .f32(eps)
            .i32(i32::from(use_sigmoid));
        // SAFETY: buffers validated by caller; preloaded buffers are read-only or previous-step state.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_gdn_fused_step_fp8, cfg)?;
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core GDN prefill (`rows >= 64`) reading/writing dynamic FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Chunk-64 FP8 GDN prefill CUDA kernel signature"
    )]
    pub fn gdn_prefill_chunk64_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u8>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        if rows < 64
            || rows > scratch.max_rows
            || key_heads != scratch.key_heads
            || value_heads != scratch.value_heads
        {
            return self.gdn_recurrence_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                state,
                core_out,
                rows,
                key_heads,
                value_heads,
            );
        }
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let num_chunks = u32::try_from(rows.div_ceil(64))?;
        let vh_u32 = u32::try_from(value_heads)?;
        // SAFETY: scratch buffers are sized for `max_rows >= rows` and `state` holds `value_heads * 16_896` bytes.
        unsafe {
            stream
                .launch_builder(&self.gdn_chunk64_wy)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(&mut scratch.q_norm)
                .arg(&mut scratch.k_norm)
                .arg(&mut scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.gamma)
                .arg(&mut scratch.exp_g)
                .arg(&mut scratch.exp_tail)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 50_176,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_state_fp8)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.qs)
                .arg(&scratch.exp_g)
                .arg(&scratch.exp_tail)
                .arg(state)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_out)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.u)
                .arg(&scratch.qs)
                .arg(&scratch.gamma)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence for dynamic per-v-col E4M3 FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the FP8 GDN verify-record CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<u8>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= 32,
            "gdn_recurrence_verify_record_fp8 requires rows <= 32, got {rows}"
        );
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_in, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(key_heads_i).i32(value_heads_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `state_in` holds `value_heads * 16_896` bytes and record buffers are sized for `rows`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.laminar.qwen4_gdn_recurrence_verify_record_fp8,
                cfg,
            )?;
        }
        Ok(())
    }

    /// Batched post-verify GDN state commit across all GDN layers for dynamic FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch_fp8(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        self.gdn_commit_replay_batch_fp8_slot(
            stream,
            layer_ptrs,
            num_layers,
            slot,
            conv_elems,
            keep,
            leaf_row,
            key_heads,
            value_heads,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_fp8_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let num_layers_i = i32::try_from(num_layers)?;
        let slot_i = i32::try_from(slot)?;
        let conv_i = i32::try_from(conv_elems)?;
        let keep_i = i32::try_from(keep)?;
        let leaf_i = match leaf_row {
            Some(r) => i32::try_from(r)?,
            None => -1,
        };
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let grid_y = if slot_ptr.is_some() {
            1u32
        } else {
            u32::try_from(num_layers)?
        };
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(&self.gdn_commit_replay_batch_fp8)
                .arg(layer_ptrs)
                .arg(&num_layers_i)
                .arg(&slot_i)
                .arg(&conv_i)
                .arg(&keep_i)
                .arg(&leaf_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched GDN recurrence (`B = 2..=128`) with dynamic per-v-col E4M3 FP8 state
    /// (`uint32_t` `.cs` loads/stores = 2x less DRAM traffic than FP16).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states sized `num_v_heads * 16_896` bytes; only read-only metadata preloaded.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_gdn_recurrence_batch_fp8, cfg)?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE gather (FP8) for `batch` streams x `w` sequential rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE gather CUDA kernel signature"
    )]
    pub fn ple_gather_fp8_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &CudaSlice<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let ngram_heads = 2 * heads_per_ngram;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8_batch_verify)
                .arg(ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch * w)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE gather (BF16) for `batch` streams x `w` sequential rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE gather CUDA kernel signature"
    )]
    pub fn ple_gather_bf16_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &CudaSlice<bf16>,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let ngram_heads = 2 * heads_per_ngram;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16_batch_verify)
                .arg(ple_table)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch * w)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE dilated conv1d + SiLU + residual add (`batch` streams x `w` rows).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE dilated conv CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        x_hist: &mut CudaSlice<bf16>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_batch_verify)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_ptrs)
                .arg(slot_ids)
                .arg(x_hist)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(channels.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Post-verify commit of PLE `conv_state` and `token_hist` with per-stream `keep_per_stream`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE commit CUDA kernel signature"
    )]
    pub fn ple_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        x_hist: &CudaSlice<bf16>,
        token_ids: &impl DeviceIn<u32>,
        conv_ptrs: &CudaSlice<u64>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_commit_batch)
                .arg(x_hist)
                .arg(&token_ids)
                .arg(conv_ptrs)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(channels.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify GDN conv1d + SiLU (`batch` streams x `w` rows); saves raw `x` into `raw_qkv_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify GDN conv1d CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        raw_qkv_hist: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let (grid_x, block_x) = if channels.is_multiple_of(8) {
            (u32::try_from((channels / 8).div_ceil(128))?, BLOCK_128)
        } else {
            (u32::try_from(channels.div_ceil(256))?, BLOCK_256)
        };
        let cfg = LaunchConfig {
            grid_dim: (grid_x, u32::try_from(batch)?, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(raw_qkv_hist, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .i32(i32::try_from(channels)?);
        // SAFETY: buffers validated by caller; only read-only weights preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_batch_verify, cfg)?;
        }
        Ok(())
    }

    /// Read-only batched verify GDN recurrence (`batch` streams x `w` rows) recording `rec_k/v/db`.
    /// `state_fmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched verify GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_batch(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        state_fmt: u8,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let func = match state_fmt {
            0 => &self.gdn_recurrence_verify_record_batch_f32,
            1 => &self.gdn_recurrence_verify_record_batch_fp16,
            2 => &self.gdn_recurrence_verify_record_batch_bf16,
            3 => &self.gdn_recurrence_verify_record_batch_fp8,
            other => anyhow::bail!("unsupported GDN state_fmt {other}"),
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states and record buffers validated by caller.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-launch post-verify multi-slot GDN commit across all GDN layers and `batch` streams.
    /// `state_fmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the multi-slot batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_multi_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot_ids: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
        conv_dim: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        state_fmt: u8,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let func = match state_fmt {
            0 => &self.gdn_commit_replay_multi_slot_f32,
            1 => &self.gdn_commit_replay_multi_slot_fp16,
            2 => &self.gdn_commit_replay_multi_slot_bf16,
            3 => &self.gdn_commit_replay_multi_slot_fp8,
            other => anyhow::bail!("unsupported GDN state_fmt {other}"),
        };
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let conv_i = i32::try_from(conv_dim)?;
        let nk_i = i32::try_from(num_k_heads)?;
        let nv_i = i32::try_from(num_v_heads)?;
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(func)
                .arg(layer_ptrs)
                .arg(slot_ids)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&conv_i)
                .arg(&nk_i)
                .arg(&nv_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(num_v_heads * 2)?,
                        u32::try_from(batch)?,
                        u32::try_from(num_layers)?,
                    ),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify QSA indexer key update (`batch` streams x `w` sequential rows).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify QSA indexer key update CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        idx_k_hist: &mut CudaSlice<bf16>,
        batch: usize,
        w: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let func = if idx_fp8 {
            &self.qsa_indexer_update_k_batch_verify_fp8
        } else {
            &self.qsa_indexer_update_k_batch_verify
        };
        let mut args = KernelArgs::default();
        args.ptr(&idx_qk, stream)
            .ptr(k_ln_w, stream)
            .ptr(tail_ptrs, stream)
            .ptr(k_comp_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr(base_positions, stream)
            .u64(rd_addr)
            .ptr_mut(idx_k_hist, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .f32(eps)
            .f32(rope_theta);
        // SAFETY: per-slot indexer buffers and `idx_k_hist` sized for `batch * w * 128`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-launch post-verify commit of QSA `idx_tail` across all QSA layers and `batch` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer commit CUDA kernel signature"
    )]
    pub fn qsa_indexer_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 2);
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_commit_batch)
                .arg(layer_ptrs)
                .arg(slot_ids)
                .arg(base_positions)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_layers)?, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Ragged batched QSA indexer key update (variable `row_counts[b]` per stream for MTP sync).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the ragged batched QSA indexer key update CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_ragged_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        row_starts: &CudaSlice<i32>,
        row_counts: &CudaSlice<i32>,
        batch: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let func = if idx_fp8 {
            &self.qsa_indexer_update_k_ragged_batch_fp8
        } else {
            &self.qsa_indexer_update_k_ragged_batch
        };
        let mut args = KernelArgs::default();
        args.ptr(&idx_qk, stream)
            .ptr(k_ln_w, stream)
            .ptr(tail_ptrs, stream)
            .ptr(k_comp_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr(base_positions, stream)
            .u64(rd_addr)
            .ptr(row_starts, stream)
            .ptr(row_counts, stream)
            .i32(i32::try_from(batch)?)
            .f32(eps)
            .f32(rope_theta);
        // SAFETY: per-slot indexer buffers and ragged index arrays validated by caller.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Gathers `count` BF16 rows (`row_elems` multiple of 8): `dst[i] = src[src_rows[i]]`.
    pub fn batch_gather_rows_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst: &mut impl DeviceOut<bf16>,
        src_rows: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let src = src.view();
        let mut dst = dst.view_mut();
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates row indices and buffer sizes.
        unsafe {
            stream
                .launch_builder(&self.batch_gather_rows_bf16)
                .arg(&src)
                .arg(&mut dst)
                .arg(src_rows)
                .arg(&count_i)
                .arg(&elems_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Gathers (`to_slot = false`: `packed[i] = ptr_table[slot_ids[i]]`) or scatters
    /// (`to_slot = true`: `ptr_table[slot_ids[i]] = packed[packed_rows[i]]`) BF16 rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched slot-pointer copy CUDA kernel signature"
    )]
    pub fn batch_ptr_copy_bf16(
        &self,
        stream: &Arc<CudaStream>,
        ptr_table: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        packed: &mut impl DeviceOut<bf16>,
        packed_rows: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
        to_slot: bool,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let mut packed = packed.view_mut();
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let dir_i = i32::from(to_slot);
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates pointer table addresses, slot indices, and packed buffer size.
        unsafe {
            stream
                .launch_builder(&self.batch_ptr_copy_bf16)
                .arg(ptr_table)
                .arg(slot_ids)
                .arg(&mut packed)
                .arg(packed_rows)
                .arg(&count_i)
                .arg(&elems_i)
                .arg(&dir_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Copies `count` per-slot BF16 buffers: `dst_ptrs[s] = src_ptrs[s]` for `s = slot_ids[i]`.
    pub fn batch_ptr_pair_copy_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src_ptrs: &CudaSlice<u64>,
        dst_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates per-slot device pointers and slot indices.
        unsafe {
            stream
                .launch_builder(&self.batch_ptr_pair_copy_bf16)
                .arg(src_ptrs)
                .arg(dst_ptrs)
                .arg(slot_ids)
                .arg(&count_i)
                .arg(&elems_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `[root_tokens[i], draft_steps[0*batch + i], ..., draft_steps[(k-1)*batch + i]]`
    /// into `out_verify_tokens` on device.
    pub fn pack_batch_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_tokens: &CudaSlice<u32>,
        draft_steps: &CudaSlice<u32>,
        out_verify_tokens: &mut impl DeviceOut<u32>,
        batch: usize,
        k_draft: usize,
    ) -> anyhow::Result<()> {
        let mut out_verify_tokens = out_verify_tokens.view_mut();
        let batch_i = i32::try_from(batch)?;
        let k_i = i32::try_from(k_draft)?;
        // SAFETY: caller validates token buffers hold `batch`, `k_draft * batch`, and `batch * (k_draft + 1)`.
        unsafe {
            stream
                .launch_builder(&self.pack_batch_verify_tokens)
                .arg(root_tokens)
                .arg(draft_steps)
                .arg(&mut out_verify_tokens)
                .arg(&batch_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Quantizes BF16 `[rows, k]` (`k % 8 == 0`) to per-row symmetric INT8 (`[-127, 127]`) + F32 scales.
    pub fn quantize_int8_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_q: &mut impl DeviceOut<i8>,
        dst_scale: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(8),
            "quantize_int8_rows requires k % 8 == 0, got {k}"
        );
        let src = src.view();
        let mut dst_q = dst_q.view_mut();
        let mut dst_scale = dst_scale.view_mut();
        ensure!(src.len() >= rows * k && dst_q.len() >= rows * k && dst_scale.len() >= rows);
        let rows_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let grid = u32::try_from(rows.div_ceil(8))?;
        // SAFETY: buffer lengths verified above.
        unsafe {
            stream
                .launch_builder(&self.quantize_int8_rows)
                .arg(&src)
                .arg(&mut dst_q)
                .arg(&mut dst_scale)
                .arg(&rows_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-segment (`1..=4`) `m = 1` native INT8 `dp4a` GEMV with fused SMEM input quantization.
    /// Each segment tuple is `(w_i8_ptr, w_scale_ptr, out_bf16_ptr, n_rows)`.
    pub fn linear_int8_dp4a_1row(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, usize)],
        x_ptr: u64,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16) && k <= 8192,
            "linear_int8_dp4a_1row unsupported k={k}"
        );
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(16);
        }
        let num_segs = i32::try_from(segs.len())?;
        let k_i = i32::try_from(k)?;
        // SAFETY: caller ensures device pointers match `[n_i, k]` INT8 weights, `[n_i]` scales, `[n_i]` BF16 outputs, and `[k]` BF16 input.
        unsafe {
            stream
                .launch_builder(&self.linear_int8_dp4a_1row)
                .arg(&x_ptr)
                .arg(&w_ptrs[0])
                .arg(&s_ptrs[0])
                .arg(&o_ptrs[0])
                .arg(&n_rows[0])
                .arg(&w_ptrs[1])
                .arg(&s_ptrs[1])
                .arg(&o_ptrs[1])
                .arg(&n_rows[1])
                .arg(&w_ptrs[2])
                .arg(&s_ptrs[2])
                .arg(&o_ptrs[2])
                .arg(&n_rows[2])
                .arg(&w_ptrs[3])
                .arg(&s_ptrs[3])
                .arg(&o_ptrs[3])
                .arg(&n_rows[3])
                .arg(&num_segs)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(k)?,
                })?;
        }
        Ok(())
    }

    /// Fused `m = 1, k = 2048` INT8 `dp4a` target LM head + greedy argmax.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors lm_head_nvfp4_argmax_1row"
    )]
    pub fn lm_head_int8_argmax_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let tiles = vocab.div_ceil(16);
        let x = x.view();
        ensure!(x.len() >= 2048, "lm_head_int8_argmax_1row requires K=2048");
        ensure!(w.len() >= vocab * 2048 && w_scale.len() >= vocab);
        ensure!(partial_vals.len() >= tiles && partial_idxs.len() >= tiles);
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: buffer lengths verified above.
        unsafe {
            stream
                .launch_builder(&self.lm_head_int8_argmax_1row)
                .arg(w)
                .arg(w_scale)
                .arg(&x)
                .arg(&mut *partial_vals)
                .arg(&mut *partial_idxs)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(tiles)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.argmax_partials(stream, partial_vals, partial_idxs, out_id, 1, tiles, tiles)
    }

    /// Multi-segment (`1..=4`) `m = 1..=32` native INT8 `dp4a` GEMV sharing pre-quantized `x_q`.
    pub fn linear_int8_dp4a_rows(
        &self,
        stream: &Arc<CudaStream>,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        segs: &[(u64, u64, u64, usize)],
        m: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16),
            "linear_int8_dp4a_rows requires k % 16 == 0, got {k}"
        );
        ensure!(x_q.len() >= m * k && x_scale.len() >= m);
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(8);
        }
        let num_segs = i32::try_from(segs.len())?;
        let m_i = i32::try_from(m)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: caller ensures device pointers match segment dimensions.
        unsafe {
            stream
                .launch_builder(&self.linear_int8_dp4a_rows)
                .arg(x_q)
                .arg(x_scale)
                .arg(&w_ptrs[0])
                .arg(&s_ptrs[0])
                .arg(&o_ptrs[0])
                .arg(&n_rows[0])
                .arg(&w_ptrs[1])
                .arg(&s_ptrs[1])
                .arg(&o_ptrs[1])
                .arg(&n_rows[1])
                .arg(&w_ptrs[2])
                .arg(&s_ptrs[2])
                .arg(&o_ptrs[2])
                .arg(&n_rows[2])
                .arg(&w_ptrs[3])
                .arg(&s_ptrs[3])
                .arg(&o_ptrs[3])
                .arg(&n_rows[3])
                .arg(&num_segs)
                .arg(&m_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Native INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) for `k % 32 == 0`.
    #[expect(clippy::too_many_arguments, reason = "GEMM operands and dimensions")]
    pub fn gemm_int8_tc(
        &self,
        stream: &Arc<CudaStream>,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        w_q: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(32),
            "gemm_int8_tc requires k % 32 == 0, got {k}"
        );
        let mut out = out.view_mut();
        ensure!(
            x_q.len() >= m * k
                && x_scale.len() >= m
                && w_q.len() >= n * k
                && w_scale.len() >= n
                && out.len() >= m * n
        );
        let m_i = i32::try_from(m)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: buffer sizes verified above.
        unsafe {
            stream
                .launch_builder(&self.gemm_int8_tc_64x128)
                .arg(x_q)
                .arg(x_scale)
                .arg(w_q)
                .arg(w_scale)
                .arg(&mut out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(n.div_ceil(128))?,
                        u32::try_from(m.div_ceil(64))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
