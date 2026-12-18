//! CUDA operators for Qwen 4 MoE (emitted from Laminar `stdlib/qwen4_*.lam`).

pub mod laminar_bindings;
pub mod vision;

mod batch;
mod dense_dflash;
mod gdn_qsa;
mod moe_mtp;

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
fn group_nvfp4_tc_smem() -> usize {
    if crate::gpu::is_sm89_mode() {
        // 3 * (128 * 32 + 64 * 64) + 2 * (128 * 16) + 176 * 8 = 30_080 B
        3 * (128 * 32 + 64 * 64) + 2 * (128 * 16) + 176 * 8
    } else {
        3 * (192 * 64) + 2 * (192 * 16) // 43_008 B
    }
}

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
        let (q_val_len, q_scales_len, q_outer_len) = if crate::gpu::is_sm89_mode() {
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
    experts_combine_shared_slice: CudaFunction,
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
            group_nvfp4_tc_smem(),
        )?;
        cubins.set_default_dynamic_smem(
            "qwen4_experts_down_nvfp4_tc",
            &experts_down_nvfp4_tc,
            group_nvfp4_tc_smem(),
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
            experts_combine_shared_slice: get_exp("qwen4_experts_combine_shared_slice")?,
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
        let use_separate_reduce = if crate::gpu::is_sm89_mode() {
            rows >= 4
        } else {
            rows >= 2
        };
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
}
