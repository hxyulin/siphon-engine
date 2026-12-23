//! Glue kernel launchers and shared composite GPU sub-blocks (mHC, grouped Wo, MoE).

use super::kernels::{Dsv41CudaKernels, GpuMoeCsrScratch};
use super::lcfg;
use super::weights::{
    GpuAbsVqCodebooks, GpuExpertWeight, GpuHcWeights, GpuLinearWeight, GpuMoeWeights,
    GpuMoeWeightsRef,
};
use crate::dsv41::Dsv41ScoringFunc;
use crate::gpu::KernelArgs;
use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use std::sync::Arc;

impl Dsv41CudaKernels {
    // --- Glue launchers ---

    pub(super) fn launch_bf16_to_f32_scale(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        n: usize,
        scale: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr).arg(dst_ptr).arg(n as u32).arg(scale);
        // SAFETY: matches `dsv41_bf16_to_f32_scale`.
        unsafe {
            a.launch(
                stream,
                &self.glue.bf16_to_f32_scale,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_add_f32_bf16_to_f32(
        &self,
        stream: &CudaStream,
        a_f32_ptr: u64,
        b_bf16_ptr: u64,
        dst_f32_ptr: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(a_f32_ptr)
            .arg(b_bf16_ptr)
            .arg(dst_f32_ptr)
            .arg(n as u32);
        // SAFETY: matches `dsv41_add_f32_bf16_to_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.add_f32_bf16_to_f32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_add_f32_f32_to_f32(
        &self,
        stream: &CudaStream,
        a_f32_ptr: u64,
        b_f32_ptr: u64,
        dst_f32_ptr: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(a_f32_ptr)
            .arg(b_f32_ptr)
            .arg(dst_f32_ptr)
            .arg(n as u32);
        // SAFETY: matches `dsv41_add_f32_f32_to_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.add_f32_f32_to_f32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_fill_i32(
        &self,
        stream: &CudaStream,
        dst_ptr: u64,
        n: usize,
        val: i32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(n as u32).arg(val);
        // SAFETY: matches `dsv41_fill_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_i32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_indexer_causal_mask_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        start_pos: usize,
        ratio: usize,
    ) -> Result<()> {
        if seq_len == 0 || comp_len_max == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(start_pos as u32)
            .arg(ratio as u32);
        // SAFETY: matches `dsv41_indexer_causal_mask_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.indexer_causal_mask_f32,
                lcfg(
                    ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_block_max_scores_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        block_scores_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        num_blocks: usize,
        block_size: usize,
        start_pos: usize,
        ratio: usize,
    ) -> Result<()> {
        if seq_len == 0 || num_blocks == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(block_scores_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(num_blocks as u32)
            .arg(block_size as u32)
            .arg(start_pos as u32)
            .arg(ratio as u32);
        // SAFETY: matches `dsv41_block_max_scores_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.block_max_scores_f32,
                lcfg(
                    ((num_blocks as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    pub(super) fn launch_mark_selected_blocks_u8(
        &self,
        stream: &CudaStream,
        topk_blocks_ptr: u64,
        block_mask_ptr: u64,
        seq_len: usize,
        topk_n: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if seq_len == 0 || topk_n == 0 || num_blocks == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_blocks_ptr)
            .arg(block_mask_ptr)
            .arg(seq_len as u32)
            .arg(topk_n as u32)
            .arg(num_blocks as u32);
        // SAFETY: matches `dsv41_mark_selected_blocks_u8`.
        unsafe {
            a.launch(
                stream,
                &self.glue.mark_selected_blocks_u8,
                lcfg(
                    ((topk_n as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_apply_block_mask_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        block_mask_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        block_size: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if seq_len == 0 || comp_len_max == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(block_mask_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(block_size as u32)
            .arg(num_blocks as u32);
        // SAFETY: matches `dsv41_apply_block_mask_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.apply_block_mask_f32,
                lcfg(
                    ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    pub(super) fn launch_init_pre_mix_f32(
        &self,
        stream: &CudaStream,
        dst_ptr: u64,
        seq_len: usize,
        hc_mult: usize,
    ) -> Result<()> {
        let total = seq_len * hc_mult;
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(seq_len as u32).arg(hc_mult as u32);
        // SAFETY: matches `dsv41_init_pre_mix_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.init_pre_mix_f32,
                lcfg(((total as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_embed_gather_expand_bf16(
        &self,
        stream: &CudaStream,
        table_ptr: u64,
        tok_ids_ptr: u64,
        out_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(table_ptr)
            .arg(tok_ids_ptr)
            .arg(out_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32);
        // SAFETY: matches `dsv41_embed_gather_expand_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.embed_gather_expand_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_expand_hc_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32);
        // SAFETY: matches `dsv41_expand_hc_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.expand_hc_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_stream_mean_scatter_bf16(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        dst_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
        n_targets: usize,
        target_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(h_ptr)
            .arg(dst_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32)
            .arg(n_targets as u32)
            .arg(target_idx as u32);
        // SAFETY: matches `dsv41_stream_mean_scatter_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.stream_mean_scatter_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_pack_grouped_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(total_stride as u32)
            .arg(group_offset as u32)
            .arg(group_len as u32);
        // SAFETY: matches `dsv41_pack_grouped_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.pack_grouped_bf16,
                lcfg(
                    ((group_len as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_unpack_grouped_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(total_stride as u32)
            .arg(group_offset as u32)
            .arg(group_len as u32);
        // SAFETY: matches `dsv41_unpack_grouped_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.unpack_grouped_bf16,
                lcfg(
                    ((group_len as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_write_swa_ring_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        ring_ptr: u64,
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        // If `n_rows > win_size`, only the last `win_size` rows survive in the ring; advancing
        // `src_ptr` keeps every target slot unique (zero write-write race).
        let skip = n_rows.saturating_sub(win_size);
        let eff_rows = n_rows - skip;
        let eff_src = src_ptr + (skip * head_dim * size_of::<u16>()) as u64;
        let eff_pos = start_pos + skip;
        let mut a = KernelArgs::default();
        a.arg(eff_src)
            .arg(ring_ptr)
            .arg(eff_pos as u32)
            .arg(eff_rows as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), eff_rows as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    pub(super) fn launch_copy_swa_ring_ordered_bf16(
        &self,
        stream: &CudaStream,
        ring_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        let win_len = seq_len.min(win_size);
        if win_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(ring_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_copy_swa_ring_ordered_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.copy_swa_ring_ordered_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), win_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_rows_i32_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        indices_i32_ptr: u64,
        dst_ptr: u64,
        n_idx: usize,
        row_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_ptr)
            .arg(n_idx as u32)
            .arg(row_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_rows_i32_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_bf16,
                lcfg(
                    (n_idx as u32, (row_dim as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_rows_i32_nvfp4(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let half_d = head_dim / 2;
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_rows_i32_nvfp4`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_nvfp4,
                lcfg(
                    (n_idx as u32, (half_d as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_dequant_nvfp4_i32_bf16(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_bf16_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_bf16_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_dequant_nvfp4_i32_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_dequant_nvfp4_i32_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), n_idx as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_build_swa_plus_topk_idxs_i32(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        win: usize,
        win_valid_max: usize,
        n_comp_slots: usize,
        comp_len: usize,
    ) -> Result<()> {
        let max_k = win_valid_max + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(seq_len as u32)
            .arg(start_pos as u32)
            .arg(win as u32)
            .arg(win_valid_max as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len as u32);
        // SAFETY: matches `dsv41_build_swa_plus_topk_idxs_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_swa_plus_topk_idxs_i32,
                lcfg(
                    ((max_k as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_build_dfly2_kv_idxs_i32(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        n_rows: usize,
        win_len: usize,
        n_comp_slots: usize,
        comp_len: usize,
        extra_base_valid: usize,
        extra_total: usize,
        causal_extra: bool,
    ) -> Result<()> {
        let max_k = win_len + n_comp_slots + extra_total;
        if n_rows == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(n_rows as u32)
            .arg(win_len as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len as u32)
            .arg(extra_base_valid as u32)
            .arg(extra_total as u32)
            .arg(u32::from(causal_extra));
        // SAFETY: matches `dsv41_build_dfly2_kv_idxs_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_dfly2_kv_idxs_i32,
                lcfg(
                    ((max_k as u32).div_ceil(256), n_rows as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    pub(super) fn launch_fill_dense_kv_idxs(
        &self,
        stream: &CudaStream,
        idxs_ptr: u64,
        rows: usize,
        max_k: usize,
        base_valid: usize,
        causal: bool,
    ) -> Result<()> {
        if rows == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(idxs_ptr)
            .arg(rows as u32)
            .arg(max_k as u32)
            .arg(base_valid as u32)
            .arg(u32::from(causal));
        // SAFETY: matches `dsv41_fill_dense_kv_idxs`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_dense_kv_idxs,
                lcfg(((max_k as u32).div_ceil(256), rows as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_dspark_confidence_dot(
        &self,
        stream: &CudaStream,
        x_slot_ptr: u64,
        m_emb_ptr: u64,
        proj_ptr: u64,
        out_conf_ptr: u64,
        d: usize,
        mrank: usize,
        out_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_slot_ptr)
            .arg(m_emb_ptr)
            .arg(proj_ptr)
            .arg(out_conf_ptr)
            .arg(d as u32)
            .arg(mrank as u32)
            .arg(out_idx as u32);
        // SAFETY: matches `dsv41_dspark_confidence_dot`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dspark_confidence_dot,
                lcfg((1, 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_fill_pos_ids_u32(
        &self,
        stream: &CudaStream,
        dst_ptr: u64,
        start_pos: usize,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(start_pos as u32).arg(seq_len as u32);
        // SAFETY: matches `dsv41_fill_pos_ids_u32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_pos_ids_u32,
                lcfg(((seq_len as u32).div_ceil(64), 1, 1), (64, 1, 1)),
            )
        }
    }

    pub(super) fn launch_set_u32(&self, stream: &CudaStream, dst_ptr: u64, val: u32) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(val);
        // SAFETY: matches `dsv41_set_u32`.
        unsafe { a.launch(stream, &self.glue.set_u32, lcfg((1, 1, 1), (1, 1, 1))) }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_top2_softmax_probs_f32(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        out_top1_prob_ptr: u64,
        out_top2_tok_ptr: u64,
        out_top2_prob_ptr: u64,
        vocab: usize,
        out_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(logits_ptr)
            .arg(out_top1_prob_ptr)
            .arg(out_top2_tok_ptr)
            .arg(out_top2_prob_ptr)
            .arg(vocab as u32)
            .arg(out_idx as u32);
        // SAFETY: matches `dsv41_top2_softmax_probs_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.top2_softmax_probs_f32,
                lcfg((1, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gumbel_sample_softmax_prob_f32(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        out_tok_ptr: u64,
        out_prob_ptr: u64,
        vocab: usize,
        slot_idx: usize,
        inv_temp: f32,
        seed_lo: u32,
        seed_hi: u32,
    ) -> Result<()> {
        if vocab == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(logits_ptr)
            .arg(out_tok_ptr)
            .arg(out_prob_ptr)
            .arg(vocab as u32)
            .arg(slot_idx as u32)
            .arg(inv_temp)
            .arg(seed_lo)
            .arg(seed_hi);
        // SAFETY: matches `dsv41_gumbel_sample_softmax_prob_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gumbel_sample_softmax_prob_f32,
                lcfg((1, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_write_swa_ring_pos_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        ring_ptr: u64,
        undo_dst_ptr: u64,
        pos_ids_ptr: u64,
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(ring_ptr)
            .arg(undo_dst_ptr)
            .arg(pos_ids_ptr)
            .arg(seq_len as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_pos_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_pos_bf16,
                lcfg(((head_dim as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_write_swa_ring_one_pos_bf16(
        &self,
        stream: &CudaStream,
        src_row_ptr: u64,
        ring_ptr: u64,
        pos_id_ptr: u64,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_row_ptr)
            .arg(ring_ptr)
            .arg(pos_id_ptr)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_one_pos_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_one_pos_bf16,
                lcfg(((head_dim as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "glue kernel ABI with NVFP4 nibble/scale pointer pairs"
    )]
    pub(super) fn launch_write_swa_ring_pos_nvfp4(
        &self,
        stream: &CudaStream,
        src_q_ptr: u64,
        src_s_ptr: u64,
        ring_q_ptr: u64,
        ring_s_ptr: u64,
        undo_q_ptr: u64,
        undo_s_ptr: u64,
        pos_ids_ptr: u64,
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let half_d = (head_dim / 2) as u32;
        let mut a = KernelArgs::default();
        a.arg(src_q_ptr)
            .arg(src_s_ptr)
            .arg(ring_q_ptr)
            .arg(ring_s_ptr)
            .arg(undo_q_ptr)
            .arg(undo_s_ptr)
            .arg(pos_ids_ptr)
            .arg(seq_len as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_pos_nvfp4`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_pos_nvfp4,
                lcfg((half_d.div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_build_swa_wrapped_plus_topk_idxs_i32_devlen(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        pos_ids_ptr: u64,
        out_idxs_ptr: u64,
        seq_len: usize,
        win: usize,
        n_comp_slots: usize,
        comp_len_ptr: u64,
        comp_len_scalar: usize,
        tree_branch: Option<usize>,
    ) -> Result<()> {
        let max_k = win + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return Ok(());
        }
        let branch_i32 = match tree_branch {
            Some(b) => i32::try_from(b).context("tree_branch exceeds i32")?,
            None => -1i32,
        };
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(pos_ids_ptr)
            .arg(out_idxs_ptr)
            .arg(seq_len as u32)
            .arg(win as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len_ptr)
            .arg(comp_len_scalar as u32)
            .arg(branch_i32);
        // SAFETY: matches `dsv41_build_swa_wrapped_plus_topk_idxs_i32_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_swa_wrapped_plus_topk_idxs_i32_devlen,
                lcfg(
                    ((max_k as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_build_swa_plus_topk_idxs_i32_devlen(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        seq_len: usize,
        win_valid_max: usize,
        n_comp_slots: usize,
        comp_len_ptr: u64,
    ) -> Result<()> {
        let max_k = win_valid_max + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(seq_len as u32)
            .arg(win_valid_max as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len_ptr);
        // SAFETY: matches `dsv41_build_swa_plus_topk_idxs_i32_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_swa_plus_topk_idxs_i32_devlen,
                lcfg(
                    ((max_k as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_rows_i32_bf16_devlen(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        indices_i32_ptr: u64,
        dst_ptr: u64,
        n_idx: usize,
        row_dim: usize,
        dst_row_offset: usize,
        max_src_rows_ptr: u64,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_ptr)
            .arg(n_idx as u32)
            .arg(row_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows_ptr);
        // SAFETY: matches `dsv41_gather_rows_i32_bf16_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_bf16_devlen,
                lcfg(
                    (n_idx as u32, (row_dim as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_rows_i32_nvfp4_devlen(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows_ptr: u64,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let half_d = head_dim / 2;
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows_ptr);
        // SAFETY: matches `dsv41_gather_rows_i32_nvfp4_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_nvfp4_devlen,
                lcfg(
                    (n_idx as u32, (half_d as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_gather_rows_i32_tq(
        &self,
        stream: &CudaStream,
        src_codes_ptr: u64,
        src_qjl_ptr: u64,
        src_norms_ptr: u64,
        indices_i32_ptr: u64,
        dst_codes_ptr: u64,
        dst_qjl_ptr: u64,
        dst_norms_ptr: u64,
        n_idx: usize,
        code_bytes: usize,
        qjl_bytes: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 || code_bytes == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_codes_ptr)
            .arg(src_qjl_ptr)
            .arg(src_norms_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_codes_ptr)
            .arg(dst_qjl_ptr)
            .arg(dst_norms_ptr)
            .arg(n_idx as u32)
            .arg(code_bytes as u32)
            .arg(qjl_bytes as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_rows_i32_tq` (`code_bytes <= 192 <= 256`).
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_tq,
                lcfg((n_idx as u32, 1, 1), (code_bytes.min(256) as u32, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_dfly2_mtp_fusion(
        &self,
        stream: &CudaStream,
        draft_hidden_ptr: u64,
        fused_ptr: u64,
        gate_ptr: u64,
        mask_gate_ptr: u64,
        bsz: usize,
        d: usize,
        mode: u32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(draft_hidden_ptr)
            .arg(fused_ptr)
            .arg(gate_ptr)
            .arg(mask_gate_ptr)
            .arg(bsz as u32)
            .arg(d as u32)
            .arg(mode);
        // SAFETY: matches `dsv41_dfly2_mtp_fusion_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dfly2_mtp_fusion_bf16,
                lcfg(((d as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn launch_dfly2_gated_block_attn(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        block_keys_ptr: u64,
        block_sink_ptr: u64,
        rel_bias_ptr: u64,
        gate_lin_ptr: u64,
        gate_bias_ptr: u64,
        read_inout_ptr: u64,
        nh: usize,
        hd: usize,
        n_bk: usize,
        slot_s: usize,
        max_slots: usize,
        scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(block_keys_ptr)
            .arg(block_sink_ptr)
            .arg(rel_bias_ptr)
            .arg(gate_lin_ptr)
            .arg(gate_bias_ptr)
            .arg(read_inout_ptr)
            .arg(nh as u32)
            .arg(hd as u32)
            .arg(n_bk as u32)
            .arg(slot_s as u32)
            .arg(max_slots as u32)
            .arg(scale);
        // SAFETY: matches `dsv41_dfly2_gated_block_attn_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dfly2_gated_block_attn_bf16,
                lcfg((nh as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    // --- Shared composite GPU sub-blocks (Backbone + DSpark + DFly-2) ---

    /// Zero-sync mHC Sinkhorn projection (`rmsnorm -> linear -> bf16->f32 -> mhc_sinkhorn`).
    #[expect(clippy::too_many_arguments, reason = "shared mHC GPU sub-block")]
    pub(super) fn run_hc_mixes_gpu(
        &self,
        stream: &CudaStream,
        ones_hc_dim: &CudaSlice<u16>,
        h_gpu: &CudaSlice<u16>,
        hc_w: &GpuHcWeights,
        h_normed_gpu: &CudaSlice<u16>,
        mixes_bf16_gpu: &CudaSlice<u16>,
        mixes_f32_gpu: &CudaSlice<f32>,
        pre_out: &CudaSlice<f32>,
        post_out: &CudaSlice<f32>,
        comb_out: &CudaSlice<f32>,
        seq_len: usize,
        hc: usize,
        d: usize,
        sinkhorn_iters: usize,
        hc_eps: f32,
        rms_norm_eps: f32,
    ) -> Result<()> {
        let hc_dim = hc * d;
        let mix_hc = (2 + hc) * hc;
        self.launch_rmsnorm(
            stream,
            h_gpu.device_ptr(stream).0,
            ones_hc_dim.device_ptr(stream).0,
            h_normed_gpu.device_ptr(stream).0,
            rms_norm_eps,
            hc_dim,
            seq_len,
        )?;
        self.launch_linear(
            stream,
            &hc_w.fn_w_bf16,
            h_normed_gpu.device_ptr(stream).0,
            mixes_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_bf16_to_f32_scale(
            stream,
            mixes_bf16_gpu.device_ptr(stream).0,
            mixes_f32_gpu.device_ptr(stream).0,
            seq_len * mix_hc,
            1.0,
        )?;
        self.launch_mhc_sinkhorn(
            stream,
            mixes_f32_gpu.device_ptr(stream).0,
            hc_w.scale.device_ptr(stream).0,
            hc_w.base.device_ptr(stream).0,
            pre_out.device_ptr(stream).0,
            post_out.device_ptr(stream).0,
            comb_out.device_ptr(stream).0,
            seq_len,
            hc,
            sinkhorn_iters,
            hc_eps,
        )
    }

    /// Zero-alloc grouped `wo_a` + `wo_b` projection on GPU.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared grouped output projection"
    )]
    pub(super) fn run_grouped_wo_gpu(
        &self,
        stream: &CudaStream,
        wo_a_groups: &[GpuLinearWeight],
        wo_b: &GpuLinearWeight,
        attn_o_gpu: &CudaSlice<u16>,
        wo_proj_gpu: &CudaSlice<u16>,
        wo_g_in_gpu: &CudaSlice<u16>,
        wo_g_out_gpu: &CudaSlice<u16>,
        sub_out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        nh: usize,
        hd: usize,
        o_groups: usize,
        o_rank: usize,
    ) -> Result<()> {
        let group_in = (nh / o_groups) * hd;
        if seq_len == 1 {
            let o_base = attn_o_gpu.device_ptr(stream).0;
            let p_base = wo_proj_gpu.device_ptr(stream).0;
            for (g, wg) in wo_a_groups.iter().enumerate() {
                self.launch_linear(
                    stream,
                    wg,
                    o_base + (g * group_in * size_of::<u16>()) as u64,
                    p_base + (g * o_rank * size_of::<u16>()) as u64,
                    1,
                )?;
            }
        } else {
            let total_in = nh * hd;
            let total_proj = o_groups * o_rank;
            for (g, wg) in wo_a_groups.iter().enumerate() {
                self.launch_pack_grouped_bf16(
                    stream,
                    attn_o_gpu.device_ptr(stream).0,
                    wo_g_in_gpu.device_ptr(stream).0,
                    seq_len,
                    total_in,
                    g * group_in,
                    group_in,
                )?;
                self.launch_linear(
                    stream,
                    wg,
                    wo_g_in_gpu.device_ptr(stream).0,
                    wo_g_out_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                self.launch_unpack_grouped_bf16(
                    stream,
                    wo_g_out_gpu.device_ptr(stream).0,
                    wo_proj_gpu.device_ptr(stream).0,
                    seq_len,
                    total_proj,
                    g * o_rank,
                    o_rank,
                )?;
            }
        }
        self.launch_linear(
            stream,
            wo_b,
            wo_proj_gpu.device_ptr(stream).0,
            sub_out_gpu.device_ptr(stream).0,
            seq_len,
        )
    }

    /// Zero-sync GPU MoE sub-block (router -> optional CSR grouping + hoisted FWHT -> routed
    /// experts -> shared expert -> residual add).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper forwarding to run_moe_gpu_ref"
    )]
    pub(super) fn run_moe_gpu(
        &self,
        stream: &Arc<CudaStream>,
        moe: &GpuMoeWeights,
        absvq_cbs: &GpuAbsVqCodebooks,
        x_in_gpu: &CudaSlice<u16>,
        router_logits_bf16_gpu: &CudaSlice<u16>,
        router_logits_f32_gpu: &CudaSlice<f32>,
        topk_ids_gpu: &CudaSlice<u32>,
        topk_weights_gpu: &CudaSlice<f32>,
        csr: &GpuMoeCsrScratch,
        expert_hidden_gpu: &CudaSlice<u16>,
        sh_gate_gpu: &CudaSlice<u16>,
        sh_up_gpu: &CudaSlice<u16>,
        sh_act_gpu: &CudaSlice<u16>,
        sh_out_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
    ) -> Result<()> {
        self.run_moe_gpu_ref(
            stream,
            moe.as_ref(),
            absvq_cbs,
            x_in_gpu,
            router_logits_bf16_gpu,
            router_logits_f32_gpu,
            topk_ids_gpu,
            topk_weights_gpu,
            csr,
            expert_hidden_gpu,
            sh_gate_gpu,
            sh_up_gpu,
            sh_act_gpu,
            sh_out_gpu,
            out_gpu,
            seq_len,
            d,
            inter,
            topk_exp,
            scoring_func,
            gate_temp,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches all 7 routed expert formats (decode + M>1 CSR with hoisted FWHT) + shared expert with zero host syncs"
    )]
    pub(super) fn run_moe_gpu_ref(
        &self,
        stream: &Arc<CudaStream>,
        moe: GpuMoeWeightsRef<'_>,
        absvq_cbs: &GpuAbsVqCodebooks,
        x_in_gpu: &CudaSlice<u16>,
        router_logits_bf16_gpu: &CudaSlice<u16>,
        router_logits_f32_gpu: &CudaSlice<f32>,
        topk_ids_gpu: &CudaSlice<u32>,
        topk_weights_gpu: &CudaSlice<f32>,
        csr: &GpuMoeCsrScratch,
        expert_hidden_gpu: &CudaSlice<u16>,
        sh_gate_gpu: &CudaSlice<u16>,
        sh_up_gpu: &CudaSlice<u16>,
        sh_act_gpu: &CudaSlice<u16>,
        sh_out_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
    ) -> Result<()> {
        let n_exp = moe.gate_weight.out_dim();
        let top_n = topk_exp.min(n_exp);

        // 1. Router GEMM + GPU BF16->F32 (with optional temperature scaling) -> group top-K.
        //    ZERO DtoH/HtoD roundtrip for both `gate_temp == 1.0` and arbitrary `gate_temp`!
        self.launch_linear(
            stream,
            moe.gate_weight,
            x_in_gpu.device_ptr(stream).0,
            router_logits_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
            1.0
        } else {
            1.0 / gate_temp.max(1.0e-6)
        };
        self.launch_bf16_to_f32_scale(
            stream,
            router_logits_bf16_gpu.device_ptr(stream).0,
            router_logits_f32_gpu.device_ptr(stream).0,
            seq_len * n_exp,
            inv_t,
        )?;
        self.launch_moe_router_group_topk(
            stream,
            router_logits_f32_gpu.device_ptr(stream).0,
            moe.gate_bias.device_ptr(stream).0,
            topk_ids_gpu.device_ptr(stream).0,
            topk_weights_gpu.device_ptr(stream).0,
            seq_len,
            n_exp,
            top_n,
            scoring_func,
            norm_topk_prob && top_n > 1,
            routed_scaling_factor,
        )?;

        // 1b. For M > 1 (verify/prefill) with quantized experts — or ANY M for QTIP V=2 / T16
        //     (which use CSR for both M=1 decode and M>1 prefill/verify) — group unique active
        //     experts into CSR on GPU once (`<= 512` experts) so duplicate weights are read ONCE!
        let is_trellis_w1 = matches!(
            moe.experts_w1,
            GpuExpertWeight::QtipV2K3 { .. }
                | GpuExpertWeight::QtipV2K4 { .. }
                | GpuExpertWeight::QtipV2K5 { .. }
                | GpuExpertWeight::QtipV2K6 { .. }
                | GpuExpertWeight::QtipV2K7 { .. }
                | GpuExpertWeight::T16K2 { .. }
                | GpuExpertWeight::T16K3 { .. }
                | GpuExpertWeight::T16K4 { .. }
                | GpuExpertWeight::T16K5 { .. }
                | GpuExpertWeight::T16K6 { .. }
                | GpuExpertWeight::T16K7 { .. }
                | GpuExpertWeight::T16K8 { .. }
        );
        let is_trellis_w2 = matches!(
            moe.experts_w2,
            GpuExpertWeight::QtipV2K3 { .. }
                | GpuExpertWeight::QtipV2K4 { .. }
                | GpuExpertWeight::QtipV2K5 { .. }
                | GpuExpertWeight::QtipV2K6 { .. }
                | GpuExpertWeight::QtipV2K7 { .. }
                | GpuExpertWeight::T16K2 { .. }
                | GpuExpertWeight::T16K3 { .. }
                | GpuExpertWeight::T16K4 { .. }
                | GpuExpertWeight::T16K5 { .. }
                | GpuExpertWeight::T16K6 { .. }
                | GpuExpertWeight::T16K7 { .. }
                | GpuExpertWeight::T16K8 { .. }
        );
        let use_csr_w13 = (seq_len > 1 || is_trellis_w1)
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w1, GpuExpertWeight::Bf16 { .. });
        let use_csr_w2 = (seq_len > 1 || is_trellis_w2)
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w2, GpuExpertWeight::Bf16 { .. });
        if use_csr_w13 || use_csr_w2 {
            self.launch_moe_csr_group_u32(
                stream,
                topk_ids_gpu.device_ptr(stream).0,
                csr,
                seq_len * top_n,
                n_exp,
            )?;
        }
        let max_unique = (seq_len * top_n).min(n_exp) as u32;
        let csr_ue_ptr = csr.unique_expert_ids.device_ptr(stream).0;
        let csr_off_ptr = csr.csr_offsets.device_ptr(stream).0;
        let csr_sts_ptr = csr.sorted_tok_slot.device_ptr(stream).0;
        let csr_nu_ptr = csr.num_unique_out.device_ptr(stream).0;

        // 2. Routed experts Gate + Up + Clamped SwiGLU.
        let gate_up_grid = ((inter as u32).div_ceil(4), top_n as u32, seq_len as u32);
        let gate_up_csr_grid = ((inter as u32).div_ceil(4), max_unique, 1);
        match (moe.experts_w1, moe.experts_w3) {
            (GpuExpertWeight::Bf16 { data: wg }, GpuExpertWeight::Bf16 { data: wu }) => {
                let func = self
                    .moe_bf16_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_bf16_gate_up_swiglu")?;
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(wg.device_ptr(stream).0)
                    .arg(wu.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq1,
                    scale: ws1,
                    gs2: gs1,
                },
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq3,
                    scale: ws3,
                    gs2: gs3,
                },
            ) => {
                if use_csr_w13 && let Some(func) = self.moe_nvfp4_pe_gate_up_swiglu_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(gs1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(gs3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_nvfp4_pe_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(gs1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(gs3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            (
                GpuExpertWeight::Mxfp4 {
                    weight: wq1,
                    scale: ws1,
                },
                GpuExpertWeight::Mxfp4 {
                    weight: wq3,
                    scale: ws3,
                },
            ) => {
                if use_csr_w13 && let Some(func) = self.moe_mxfp4_gate_up_swiglu_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_mxfp4_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            (
                GpuExpertWeight::AbsVq4d256 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4d256 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::AbsVq4096 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4096 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::AbsVq8d256 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq8d256 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::AbsVq8d16 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq8d16 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::QtipV2K3 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::QtipV2K3 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::QtipV2K4 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::QtipV2K4 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::QtipV2K5 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::QtipV2K5 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::QtipV2K6 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::QtipV2K6 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::QtipV2K7 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::QtipV2K7 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K2 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K2 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K3 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K3 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K4 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K4 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K5 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K5 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K6 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K6 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K7 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K7 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            )
            | (
                GpuExpertWeight::T16K8 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::T16K8 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                let (label, cb_gpu, func_csr, func_direct, missing_msg) = match moe.experts_w1 {
                    GpuExpertWeight::AbsVq4d256 { .. } => (
                        "AbsVQ-4D-256",
                        &absvq_cbs.cb_4d256,
                        self.moe_absvq4d256_gate_up_swiglu_csr.as_ref(),
                        self.moe_absvq4d256_gate_up_swiglu.as_ref(),
                        "missing laminar_moe_absvq4d256_gate_up_swiglu",
                    ),
                    GpuExpertWeight::AbsVq4096 { .. } => (
                        "AbsVQ-8D-4096",
                        &absvq_cbs.cb_4096,
                        self.moe_absvq4096_gate_up_swiglu_csr.as_ref(),
                        self.moe_absvq4096_gate_up_swiglu.as_ref(),
                        "missing laminar_moe_absvq4096_gate_up_swiglu",
                    ),
                    GpuExpertWeight::AbsVq8d256 { .. } => (
                        "AbsVQ-8D-256",
                        &absvq_cbs.cb_8d256,
                        self.moe_absvq8d256_gate_up_swiglu_csr.as_ref(),
                        self.moe_absvq8d256_gate_up_swiglu.as_ref(),
                        "missing laminar_moe_absvq8d256_gate_up_swiglu",
                    ),
                    GpuExpertWeight::AbsVq8d16 { .. } => (
                        "AbsVQ-8D-16",
                        &absvq_cbs.cb_8d16,
                        self.moe_absvq8d16_gate_up_swiglu_csr.as_ref(),
                        self.moe_absvq8d16_gate_up_swiglu.as_ref(),
                        "missing laminar_moe_absvq8d16_gate_up_swiglu",
                    ),
                    GpuExpertWeight::QtipV2K3 { .. } => (
                        "QTIP-V2-K3",
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k3_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::QtipV2K4 { .. } => (
                        "QTIP-V2-K4",
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k4_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::QtipV2K5 { .. } => (
                        "QTIP-V2-K5",
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k5_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::QtipV2K6 { .. } => (
                        "QTIP-V2-K6",
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k6_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::QtipV2K7 { .. } => (
                        "QTIP-V2-K7",
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k7_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K2 { .. } => (
                        "T16-K2",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k2_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k2_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K3 { .. } => (
                        "T16-K3",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k3_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k3_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K4 { .. } => (
                        "T16-K4",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k4_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k4_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K5 { .. } => (
                        "T16-K5",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k5_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k5_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K6 { .. } => (
                        "T16-K6",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k6_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k6_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K7 { .. } => (
                        "T16-K7",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k7_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k7_gate_up_swiglu_csr",
                    ),
                    GpuExpertWeight::T16K8 { .. } => (
                        "T16-K8",
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k8_gate_up_swiglu_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k8_gate_up_swiglu_csr",
                    ),
                    _ => unreachable!(),
                };
                ensure!(
                    *gs1 == *gs3,
                    "{label} w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                if use_csr_w13 && let Some(func) = func_csr {
                    let (x_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            x_in_gpu.device_ptr(stream).0,
                            csr.x_rot_bf16.device_ptr(stream).0,
                            seq_len,
                            d,
                        )?;
                        (csr.x_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (x_in_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for canonical `laminar_moe_absvq*_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = func_direct.context(missing_msg)?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for canonical `laminar_moe_absvq*_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            _ => bail!("mismatched or unsupported GPU expert w1/w3 pair format"),
        }

        // 3. Routed experts W2 + weighted combine.
        let down_grid = ((d as u32).div_ceil(4), seq_len as u32, 1);
        let down_csr_grid = ((d as u32).div_ceil(4), (seq_len as u32).div_ceil(8), 1);
        match moe.experts_w2 {
            GpuExpertWeight::Bf16 { data: w2 } => {
                let func = self
                    .moe_bf16_down_combine
                    .as_ref()
                    .context("missing laminar_moe_bf16_down_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(w2.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_down_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::Nvfp4Pe {
                weight: w2q,
                scale: w2s,
                gs2: w2g,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_nvfp4_pe_w2_combine_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(w2g.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_nvfp4_pe_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(w2g.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
            GpuExpertWeight::Mxfp4 {
                weight: w2q,
                scale: w2s,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_mxfp4_w2_combine_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_mxfp4_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
            GpuExpertWeight::AbsVq4d256 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::AbsVq4096 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::AbsVq8d256 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::AbsVq8d16 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::QtipV2K3 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::QtipV2K4 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::QtipV2K5 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::QtipV2K6 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::QtipV2K7 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K2 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K3 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K4 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K5 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K6 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K7 {
                codes: c2,
                scales: s2,
                group_shift,
            }
            | GpuExpertWeight::T16K8 {
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let (cb_gpu, func_csr, func_direct, missing_msg) = match moe.experts_w2 {
                    GpuExpertWeight::AbsVq4d256 { .. } => (
                        &absvq_cbs.cb_4d256,
                        self.moe_absvq4d256_w2_combine_csr.as_ref(),
                        self.moe_absvq4d256_w2_combine.as_ref(),
                        "missing laminar_moe_absvq4d256_w2_combine",
                    ),
                    GpuExpertWeight::AbsVq4096 { .. } => (
                        &absvq_cbs.cb_4096,
                        self.moe_absvq4096_w2_combine_csr.as_ref(),
                        self.moe_absvq4096_w2_combine.as_ref(),
                        "missing laminar_moe_absvq4096_w2_combine",
                    ),
                    GpuExpertWeight::AbsVq8d256 { .. } => (
                        &absvq_cbs.cb_8d256,
                        self.moe_absvq8d256_w2_combine_csr.as_ref(),
                        self.moe_absvq8d256_w2_combine.as_ref(),
                        "missing laminar_moe_absvq8d256_w2_combine",
                    ),
                    GpuExpertWeight::AbsVq8d16 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_absvq8d16_w2_combine_csr.as_ref(),
                        self.moe_absvq8d16_w2_combine.as_ref(),
                        "missing laminar_moe_absvq8d16_w2_combine",
                    ),
                    GpuExpertWeight::QtipV2K3 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k3_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k3_w2_combine_csr",
                    ),
                    GpuExpertWeight::QtipV2K4 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k4_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k4_w2_combine_csr",
                    ),
                    GpuExpertWeight::QtipV2K5 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k5_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k5_w2_combine_csr",
                    ),
                    GpuExpertWeight::QtipV2K6 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k6_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k6_w2_combine_csr",
                    ),
                    GpuExpertWeight::QtipV2K7 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_qtip_v2_k7_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_qtip_v2_k7_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K2 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k2_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k2_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K3 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k3_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k3_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K4 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k4_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k4_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K5 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k5_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k5_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K6 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k6_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k6_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K7 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k7_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k7_w2_combine_csr",
                    ),
                    GpuExpertWeight::T16K8 { .. } => (
                        &absvq_cbs.cb_8d16,
                        self.moe_t16_k8_w2_combine_csr.as_ref(),
                        None,
                        "missing laminar_moe_t16_k8_w2_combine_csr",
                    ),
                    _ => unreachable!(),
                };
                if use_csr_w2 && let Some(func) = func_csr {
                    let (eh_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            expert_hidden_gpu.device_ptr(stream).0,
                            csr.eh_rot_bf16.device_ptr(stream).0,
                            seq_len * top_n,
                            inter,
                        )?;
                        (csr.eh_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (expert_hidden_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(eh_ptr)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for canonical `laminar_moe_absvq*_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = func_direct.context(missing_msg)?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift);
                    // SAFETY: exact ABI match for canonical `laminar_moe_absvq*_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
        }

        // 4. Shared expert + in-place add into `out_gpu`.
        self.launch_linear(
            stream,
            moe.shared_w1,
            x_in_gpu.device_ptr(stream).0,
            sh_gate_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_linear(
            stream,
            moe.shared_w3,
            x_in_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_clipped_swiglu(
            stream,
            sh_gate_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            sh_act_gpu.device_ptr(stream).0,
            seq_len * inter,
            swiglu_limit,
        )?;
        self.launch_linear(
            stream,
            moe.shared_w2,
            sh_act_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_add_inplace(
            stream,
            out_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len * d,
        )
    }

    /// Exact CUDA kernel launch count emitted by [`Self::run_moe_gpu`] for graph node accounting.
    #[must_use]
    pub(super) fn exact_moe_nodes(&self, moe: &GpuMoeWeights, seq_len: usize) -> usize {
        let n_exp = moe.gate_weight.out_dim();
        let is_trellis_w1 = matches!(
            moe.experts_w1,
            GpuExpertWeight::QtipV2K3 { .. }
                | GpuExpertWeight::QtipV2K4 { .. }
                | GpuExpertWeight::QtipV2K5 { .. }
                | GpuExpertWeight::QtipV2K6 { .. }
                | GpuExpertWeight::QtipV2K7 { .. }
                | GpuExpertWeight::T16K2 { .. }
                | GpuExpertWeight::T16K3 { .. }
                | GpuExpertWeight::T16K4 { .. }
                | GpuExpertWeight::T16K5 { .. }
                | GpuExpertWeight::T16K6 { .. }
                | GpuExpertWeight::T16K7 { .. }
                | GpuExpertWeight::T16K8 { .. }
        );
        let is_trellis_w2 = matches!(
            moe.experts_w2,
            GpuExpertWeight::QtipV2K3 { .. }
                | GpuExpertWeight::QtipV2K4 { .. }
                | GpuExpertWeight::QtipV2K5 { .. }
                | GpuExpertWeight::QtipV2K6 { .. }
                | GpuExpertWeight::QtipV2K7 { .. }
                | GpuExpertWeight::T16K2 { .. }
                | GpuExpertWeight::T16K3 { .. }
                | GpuExpertWeight::T16K4 { .. }
                | GpuExpertWeight::T16K5 { .. }
                | GpuExpertWeight::T16K6 { .. }
                | GpuExpertWeight::T16K7 { .. }
                | GpuExpertWeight::T16K8 { .. }
        );
        let use_csr_w13 = (seq_len > 1 || is_trellis_w1)
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w1, GpuExpertWeight::Bf16 { .. });
        let use_csr_w2 = (seq_len > 1 || is_trellis_w2)
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w2, GpuExpertWeight::Bf16 { .. });
        let mut nodes = 3 + 2 + 5; // router(3) + routed w13/w2(2) + shared expert(5)
        if use_csr_w13 || use_csr_w2 {
            nodes += 1;
        }
        if use_csr_w13
            && self.fwht256_bf16.is_some()
            && matches!(
                moe.experts_w1,
                GpuExpertWeight::AbsVq4d256 { .. }
                    | GpuExpertWeight::AbsVq4096 { .. }
                    | GpuExpertWeight::AbsVq8d256 { .. }
                    | GpuExpertWeight::AbsVq8d16 { .. }
                    | GpuExpertWeight::QtipV2K3 { .. }
                    | GpuExpertWeight::QtipV2K4 { .. }
                    | GpuExpertWeight::QtipV2K5 { .. }
                    | GpuExpertWeight::QtipV2K6 { .. }
                    | GpuExpertWeight::QtipV2K7 { .. }
                    | GpuExpertWeight::T16K2 { .. }
                    | GpuExpertWeight::T16K3 { .. }
                    | GpuExpertWeight::T16K4 { .. }
                    | GpuExpertWeight::T16K5 { .. }
                    | GpuExpertWeight::T16K6 { .. }
                    | GpuExpertWeight::T16K7 { .. }
                    | GpuExpertWeight::T16K8 { .. }
            )
        {
            nodes += 1;
        }
        if use_csr_w2
            && self.fwht256_bf16.is_some()
            && matches!(
                moe.experts_w2,
                GpuExpertWeight::AbsVq4d256 { .. }
                    | GpuExpertWeight::AbsVq4096 { .. }
                    | GpuExpertWeight::AbsVq8d256 { .. }
                    | GpuExpertWeight::AbsVq8d16 { .. }
                    | GpuExpertWeight::QtipV2K3 { .. }
                    | GpuExpertWeight::QtipV2K4 { .. }
                    | GpuExpertWeight::QtipV2K5 { .. }
                    | GpuExpertWeight::QtipV2K6 { .. }
                    | GpuExpertWeight::QtipV2K7 { .. }
                    | GpuExpertWeight::T16K2 { .. }
                    | GpuExpertWeight::T16K3 { .. }
                    | GpuExpertWeight::T16K4 { .. }
                    | GpuExpertWeight::T16K5 { .. }
                    | GpuExpertWeight::T16K6 { .. }
                    | GpuExpertWeight::T16K7 { .. }
                    | GpuExpertWeight::T16K8 { .. }
            )
        {
            nodes += 1;
        }
        nodes
    }

    /// Launches canonical Laminar `T16` CSR Gate+Up+SwiGLU and W2+Combine kernels directly from
    /// raw device base pointers (used by [`super::hybrid_moe::run_hybrid_moe_gpu`] so compute and
    /// async prefetch streams synchronize exclusively via explicit CUDA events).
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical Laminar T16 CSR Gate+Up+SwiGLU + W2+Combine launcher over remapped GPU cache slots"
    )]
    pub(super) fn launch_moe_t16_csr_raw_ptrs(
        &self,
        stream: &Arc<CudaStream>,
        absvq_cbs: &GpuAbsVqCodebooks,
        x_in_gpu: &CudaSlice<u16>,
        topk_weights_gpu: &CudaSlice<f32>,
        csr: &GpuMoeCsrScratch,
        expert_hidden_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        w1_codes_ptr: u64,
        w1_scales_ptr: u64,
        w3_codes_ptr: u64,
        w3_scales_ptr: u64,
        w2_codes_ptr: u64,
        w2_scales_ptr: u64,
        w1_k: u32,
        w2_k: u32,
        group_shift: u32,
        seq_len: usize,
        top_n: usize,
        n_unique_gpu: usize,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
    ) -> Result<()> {
        if n_unique_gpu == 0 || seq_len == 0 {
            return Ok(());
        }
        let func_w13 = match w1_k {
            2 => self.moe_t16_k2_gate_up_swiglu_csr.as_ref(),
            3 => self.moe_t16_k3_gate_up_swiglu_csr.as_ref(),
            4 => self.moe_t16_k4_gate_up_swiglu_csr.as_ref(),
            5 => self.moe_t16_k5_gate_up_swiglu_csr.as_ref(),
            6 => self.moe_t16_k6_gate_up_swiglu_csr.as_ref(),
            7 => self.moe_t16_k7_gate_up_swiglu_csr.as_ref(),
            8 => self.moe_t16_k8_gate_up_swiglu_csr.as_ref(),
            other => bail!("unsupported hybrid T16 W1/W3 K={other}"),
        }
        .with_context(|| format!("missing laminar_moe_t16_k{w1_k}_gate_up_swiglu_csr"))?;
        let func_w2 = match w2_k {
            2 => self.moe_t16_k2_w2_combine_csr.as_ref(),
            3 => self.moe_t16_k3_w2_combine_csr.as_ref(),
            4 => self.moe_t16_k4_w2_combine_csr.as_ref(),
            5 => self.moe_t16_k5_w2_combine_csr.as_ref(),
            6 => self.moe_t16_k6_w2_combine_csr.as_ref(),
            7 => self.moe_t16_k7_w2_combine_csr.as_ref(),
            8 => self.moe_t16_k8_w2_combine_csr.as_ref(),
            other => bail!("unsupported hybrid T16 W2 K={other}"),
        }
        .with_context(|| format!("missing laminar_moe_t16_k{w2_k}_w2_combine_csr"))?;

        let csr_ue_ptr = csr.unique_expert_ids.device_ptr(stream).0;
        let csr_off_ptr = csr.csr_offsets.device_ptr(stream).0;
        let csr_sts_ptr = csr.sorted_tok_slot.device_ptr(stream).0;
        let csr_nu_ptr = csr.num_unique_out.device_ptr(stream).0;
        let cb_ptr = absvq_cbs.cb_8d16.device_ptr(stream).0;

        let (x_ptr, x_pre_rot) = if self.fwht256_bf16.is_some() {
            self.launch_fwht256_bf16(
                stream,
                x_in_gpu.device_ptr(stream).0,
                csr.x_rot_bf16.device_ptr(stream).0,
                seq_len,
                d,
            )?;
            (csr.x_rot_bf16.device_ptr(stream).0, 1u32)
        } else {
            (x_in_gpu.device_ptr(stream).0, 0u32)
        };
        let gate_up_csr_grid = ((inter as u32).div_ceil(4), n_unique_gpu as u32, 1);
        let mut a1 = KernelArgs::default();
        a1.arg(x_ptr)
            .arg(csr_ue_ptr)
            .arg(csr_off_ptr)
            .arg(csr_sts_ptr)
            .arg(csr_nu_ptr)
            .arg(w1_codes_ptr)
            .arg(w1_scales_ptr)
            .arg(w3_codes_ptr)
            .arg(w3_scales_ptr)
            .arg(cb_ptr)
            .arg(expert_hidden_gpu.device_ptr(stream).0)
            .arg(seq_len as u32)
            .arg(top_n as u32)
            .arg(d as u32)
            .arg(inter as u32)
            .arg(group_shift)
            .arg(swiglu_limit)
            .arg(x_pre_rot);
        // SAFETY: exact ABI match for canonical `laminar_moe_t16_k*_gate_up_swiglu_csr`.
        unsafe { a1.launch(stream, func_w13, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;

        let (eh_ptr, eh_pre_rot) = if self.fwht256_bf16.is_some() {
            self.launch_fwht256_bf16(
                stream,
                expert_hidden_gpu.device_ptr(stream).0,
                csr.eh_rot_bf16.device_ptr(stream).0,
                seq_len * top_n,
                inter,
            )?;
            (csr.eh_rot_bf16.device_ptr(stream).0, 1u32)
        } else {
            (expert_hidden_gpu.device_ptr(stream).0, 0u32)
        };
        let down_csr_grid = ((d as u32).div_ceil(4), (seq_len as u32).div_ceil(8), 1);
        let mut a2 = KernelArgs::default();
        a2.arg(eh_ptr)
            .arg(topk_weights_gpu.device_ptr(stream).0)
            .arg(csr_ue_ptr)
            .arg(csr_off_ptr)
            .arg(csr_sts_ptr)
            .arg(csr_nu_ptr)
            .arg(w2_codes_ptr)
            .arg(w2_scales_ptr)
            .arg(cb_ptr)
            .arg(out_gpu.device_ptr(stream).0)
            .arg(seq_len as u32)
            .arg(top_n as u32)
            .arg(d as u32)
            .arg(inter as u32)
            .arg(group_shift)
            .arg(eh_pre_rot);
        // SAFETY: exact ABI match for canonical `laminar_moe_t16_k*_w2_combine_csr`.
        unsafe { a2.launch(stream, func_w2, lcfg(down_csr_grid, (128, 1, 1))) }
    }
}
