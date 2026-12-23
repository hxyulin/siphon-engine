//! Dynamic GPU attention cores (SWA, Compressor, Indexer Top-K, SparseAttn, tree verify).

use super::engine::Dsv41CudaEngine;
use super::kernels::Dsv41CudaKernels;
use super::state::{GpuAltBranchLayerState, GpuLayerKvState, GpuScratchArena};
use super::weights::GpuAttentionWeights;
use super::{bf16_bits_slice_to_f32, launch_memcpy_dtod_bytes};
use crate::dsv41::cpu::rms_norm_f32;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr as _};
use half::bf16;

/// Mutable per-layer SWA rollback undo buffers passed into dynamic attention cores.
pub(super) struct WinUndoRef<'a> {
    pub(super) slots: &'a mut Vec<usize>,
    pub(super) bf16: &'a mut CudaSlice<u16>,
    pub(super) q: &'a mut CudaSlice<u8>,
    pub(super) s: &'a mut CudaSlice<u8>,
}

impl Dsv41CudaEngine {
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dynamic GPU attention core: SWA ring write + Compressor + GPU-TopK Indexer + NVFP4-or-BF16 SparseAttn"
    )]
    pub(super) fn run_layer_attn_core_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [GpuLayerKvState],
        scratch: &mut GpuScratchArena,
        active_comp_len_max: &mut usize,
        cand_all_valid: &mut bool,
        cand_num_blocks: &mut usize,
        mut win_undo: Option<WinUndoRef<'_>>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let half_d = hd / 2;
        let n_blk = hd / 16;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;
        let win_nvfp4 = kv_nvfp4 && ratio > 0;

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        // 2b. SWA ring write + GPU rollback undo (Q & SWA-KV projections already ran in Pre-Attn).
        // When `kv_nvfp4 && ratio > 0`, quantize ONLY the `seq_len` newly written rows once into
        // `scratch_wkv_{q,s}` and maintain cached per-layer NVFP4 SWA rings (`window_kv_{q,s}_gpu`)
        // instead of re-quantizing all `win` rows on every token!
        if win_nvfp4 {
            kernels.launch_quant_pack_nvfp4_b16_bf16(
                stream,
                scratch.wkv_normed_gpu.device_ptr(stream).0,
                scratch.scratch_wkv_q.device_ptr(stream).0,
                scratch.scratch_wkv_s.device_ptr(stream).0,
                seq_len,
                hd,
            )?;
        }
        let ring_wrapped_in_batch = seq_len > 1 && (start_pos + seq_len) > win;
        if ring_wrapped_in_batch {
            if win_nvfp4 {
                stream.memcpy_dtod(
                    &layer_states[li].window_kv_q_gpu.slice(0..win * half_d),
                    &mut scratch.scratch_win_step_q.slice_mut(0..win * half_d),
                )?;
                stream.memcpy_dtod(
                    &layer_states[li].window_kv_s_gpu.slice(0..win * n_blk),
                    &mut scratch.scratch_win_step_s.slice_mut(0..win * n_blk),
                )?;
            } else {
                stream.memcpy_dtod(
                    &layer_states[li].window_kv_gpu.slice(0..win * hd),
                    &mut scratch.scratch_win_step.slice_mut(0..win * hd),
                )?;
            }
        }
        if let Some(ref mut undo) = win_undo {
            for t in 0..seq_len {
                undo.slots.push((start_pos + t) % win);
            }
            // Write in `<= win` sub-batches so parallel threads never race on the same ring slot
            // while still recording sequential undo entries for every token (lossless reverse
            // rollback even when a speculative burst exceeds a small `sliding_window`).
            let mut offset = 0usize;
            while offset < seq_len {
                let chunk = (seq_len - offset).min(win);
                let chunk_pos_ptr =
                    scratch.pos_ids_gpu.device_ptr(stream).0 + (offset * size_of::<u32>()) as u64;
                kernels.launch_write_swa_ring_pos_bf16(
                    stream,
                    scratch.wkv_normed_gpu.device_ptr(stream).0
                        + (offset * hd * size_of::<u16>()) as u64,
                    layer_states[li].window_kv_gpu.device_ptr(stream).0,
                    undo.bf16.device_ptr(stream).0 + (offset * hd * size_of::<u16>()) as u64,
                    chunk_pos_ptr,
                    chunk,
                    win,
                    hd,
                )?;
                if win_nvfp4 {
                    kernels.launch_write_swa_ring_pos_nvfp4(
                        stream,
                        scratch.scratch_wkv_q.device_ptr(stream).0 + (offset * half_d) as u64,
                        scratch.scratch_wkv_s.device_ptr(stream).0 + (offset * n_blk) as u64,
                        layer_states[li].window_kv_q_gpu.device_ptr(stream).0,
                        layer_states[li].window_kv_s_gpu.device_ptr(stream).0,
                        undo.q.device_ptr(stream).0 + (offset * half_d) as u64,
                        undo.s.device_ptr(stream).0 + (offset * n_blk) as u64,
                        chunk_pos_ptr,
                        chunk,
                        win,
                        hd,
                    )?;
                }
                offset += chunk;
            }
        } else {
            // Without rollback undo (prefill), only the final `win` tokens survive in the SWA
            // ring; writing only that tail in one launch prevents parallel slot-overwrite races.
            let ring_tail = seq_len.saturating_sub(win);
            let ring_write_len = seq_len - ring_tail;
            let ring_pos_ptr =
                scratch.pos_ids_gpu.device_ptr(stream).0 + (ring_tail * size_of::<u32>()) as u64;
            kernels.launch_write_swa_ring_pos_bf16(
                stream,
                scratch.wkv_normed_gpu.device_ptr(stream).0
                    + (ring_tail * hd * size_of::<u16>()) as u64,
                layer_states[li].window_kv_gpu.device_ptr(stream).0,
                0,
                ring_pos_ptr,
                ring_write_len,
                win,
                hd,
            )?;
            if win_nvfp4 {
                kernels.launch_write_swa_ring_pos_nvfp4(
                    stream,
                    scratch.scratch_wkv_q.device_ptr(stream).0 + (ring_tail * half_d) as u64,
                    scratch.scratch_wkv_s.device_ptr(stream).0 + (ring_tail * n_blk) as u64,
                    layer_states[li].window_kv_q_gpu.device_ptr(stream).0,
                    layer_states[li].window_kv_s_gpu.device_ptr(stream).0,
                    0,
                    0,
                    ring_pos_ptr,
                    ring_write_len,
                    win,
                    hd,
                )?;
            }
        }

        // 3. Compressor + Indexer (when compress_ratio > 0).
        if ratio > 0 {
            let mut has_new_latents = false;
            let mut new_comp_pos_ids: Vec<u32> = Vec::new();

            if is_kv_src {
                let comp = attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                if ratio == 1 {
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.comp_raw.device_ptr(stream).0,
                        comp.norm_bf16.device_ptr(stream).0,
                        scratch.comp_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    )?;
                    for t in 0..seq_len {
                        new_comp_pos_ids.push((start_pos + t) as u32);
                    }
                    has_new_latents = true;
                } else {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_linear(
                        stream,
                        wgate,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_sc_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let kv_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_raw.slice(0..seq_len * hd))?,
                    );
                    let sc_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_sc_all.slice(0..seq_len * hd))?,
                    );
                    let mut pooled_bf16: Vec<u16> = Vec::new();
                    let mut pooled = vec![0.0f32; hd];
                    let mut normed = vec![0.0f32; hd];
                    let ls = &mut layer_states[li];
                    for t in 0..seq_len {
                        let pos = start_pos + t;
                        let c_slot = pos % ratio;
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&kv_h[t * hd..(t + 1) * hd]);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&sc_h[t * hd..(t + 1) * hd]);
                        if (pos + 1).is_multiple_of(ratio) {
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                            for &v in &normed {
                                pooled_bf16.push(bf16::from_f32(v).to_bits());
                            }
                            new_comp_pos_ids.push((pos + 1 - ratio) as u32);
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                    if !new_comp_pos_ids.is_empty() {
                        let n_new = new_comp_pos_ids.len();
                        stream.memcpy_htod(
                            &pooled_bf16,
                            &mut scratch.comp_normed.slice_mut(0..n_new * hd),
                        )?;
                        has_new_latents = true;
                    }
                }
            }

            let kv_src_local = active_kv_source_local.ok_or_else(|| {
                anyhow::anyhow!(
                    "layer {layer_id} has compress_ratio={ratio} without active KV source in stage"
                )
            })?;

            let cpos_ptr = if has_new_latents {
                if is_kv_src && ratio == 1 {
                    // For `ratio == 1`, `new_comp_pos_ids == [start_pos..start_pos + seq_len]`
                    // which is already resident in `scratch.pos_ids_gpu` (0 pageable HtoD sync!).
                    scratch.pos_ids_gpu.device_ptr(stream).0
                } else {
                    stream.memcpy_htod(
                        &new_comp_pos_ids,
                        &mut scratch.cpos_gpu.slice_mut(0..new_comp_pos_ids.len()),
                    )?;
                    scratch.cpos_gpu.device_ptr(stream).0
                }
            } else {
                scratch.cpos_gpu.device_ptr(stream).0
            };

            // Indexer runs BEFORE RoPE mutates `scratch.comp_normed`.
            if is_idx_src {
                let indexer = attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;

                if indexer.owns_k && has_new_latents {
                    let n_new = new_comp_pos_ids.len();
                    let wk = indexer.wk.as_ref().expect("indexer owns wk");
                    let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                    kernels.launch_linear(
                        stream,
                        wk,
                        scratch.comp_normed.device_ptr(stream).0,
                        scratch.idx_k_raw.device_ptr(stream).0,
                        n_new,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.idx_k_raw.device_ptr(stream).0,
                        kn.device_ptr(stream).0,
                        scratch.idx_k_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        idx_hd,
                        n_new,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_k_normed.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        cpos_ptr,
                        n_new,
                        1,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    let old_len = layer_states[kv_src_local].index_k_len;
                    layer_states[kv_src_local].ensure_index_k_cap(stream, old_len + n_new)?;
                    stream.memcpy_dtod(
                        &scratch.idx_k_normed.slice(0..n_new * idx_hd),
                        &mut layer_states[kv_src_local]
                            .index_k_gpu
                            .slice_mut(old_len * idx_hd..(old_len + n_new) * idx_hd),
                    )?;
                    layer_states[kv_src_local].index_k_len = old_len + n_new;
                }

                let comp_len_max = layer_states[kv_src_local].index_k_len;
                *active_comp_len_max = comp_len_max;
                if comp_len_max == 0 {
                    kernels.launch_fill_i32(
                        stream,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        seq_len * cfg.index_topk,
                        -1,
                    )?;
                    if is_cand_src {
                        *cand_all_valid = true;
                        *cand_num_blocks = 0;
                    }
                } else {
                    ensure!(
                        cfg.index_topk <= 512,
                        "GPU laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                        cfg.index_topk
                    );
                    kernels.launch_linear(
                        stream,
                        &indexer.wq_b,
                        scratch.scratch_qr.device_ptr(stream).0,
                        scratch.idx_q.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        scratch.pos_ids_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &indexer.weights_proj,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                    kernels.launch_bf16_to_f32_scale(
                        stream,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        seq_len * idx_nh,
                        iw_scale,
                    )?;

                    // Candidate block selection / filtering on GPU (zero host sync for
                    // num_blocks <= candidate_topk_blocks OR candidate_topk_blocks <= 512!).
                    let cand_bs = cfg.candidate_block_size;
                    let cand_topk = cfg.candidate_topk_blocks;
                    let need_cand_src_blocks = is_cand_src
                        && cand_bs > 0
                        && cand_topk > 0
                        && comp_len_max.div_ceil(cand_bs) > cand_topk;
                    let need_cand_mask_filter = uses_cands && !*cand_all_valid;
                    let use_dosa = !need_cand_src_blocks
                        && !need_cand_mask_filter
                        && self
                            .dosa_cfg
                            .should_use(seq_len, comp_len_max, cfg.index_topk);

                    if use_dosa {
                        if is_cand_src {
                            if cand_bs == 0 || cand_topk == 0 {
                                *cand_all_valid = false;
                                *cand_num_blocks = 0;
                            } else {
                                *cand_all_valid = true;
                                *cand_num_blocks = comp_len_max.div_ceil(cand_bs);
                            }
                        }
                        let dosa_k = self.get_or_compile_dosa_kernels()?;
                        let q_ptr = scratch.idx_q.device_ptr(stream).0;
                        let k_ptr = layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0;
                        let w_ptr = scratch.idx_w_f32.device_ptr(stream).0;
                        let out_ptr = scratch.active_topk_gpu.device_ptr(stream).0;
                        dosa_k.launch_dsv41_bf16(
                            stream,
                            &mut scratch.dosa,
                            q_ptr,
                            k_ptr,
                            w_ptr,
                            out_ptr,
                            seq_len,
                            idx_nh,
                            idx_hd,
                            comp_len_max,
                            start_pos,
                            ratio,
                            cfg.index_topk,
                            &self.dosa_cfg,
                        )?;
                    } else {
                        scratch.ensure_scores(stream, seq_len * comp_len_max)?;
                        kernels.launch_indexer_score(
                            stream,
                            scratch.idx_q.device_ptr(stream).0,
                            layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                            scratch.idx_w_f32.device_ptr(stream).0,
                            scratch.scratch_scores.device_ptr(stream).0,
                            seq_len,
                            idx_nh,
                            idx_hd,
                            comp_len_max,
                        )?;
                        if seq_len > 1 {
                            kernels.launch_indexer_causal_mask_f32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                seq_len,
                                comp_len_max,
                                start_pos,
                                ratio,
                            )?;
                        }

                        if is_cand_src {
                            if cand_bs == 0 || cand_topk == 0 {
                                *cand_all_valid = false;
                                *cand_num_blocks = 0;
                            } else {
                                let n_blocks = comp_len_max.div_ceil(cand_bs);
                                if n_blocks <= cand_topk {
                                    *cand_all_valid = true;
                                    *cand_num_blocks = n_blocks;
                                } else {
                                    scratch.ensure_cand_buffers(
                                        stream,
                                        seq_len * n_blocks,
                                        seq_len * cand_topk,
                                    )?;
                                    kernels.launch_block_max_scores_f32(
                                        stream,
                                        scratch.scratch_scores.device_ptr(stream).0,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        seq_len,
                                        comp_len_max,
                                        n_blocks,
                                        cand_bs,
                                        start_pos,
                                        ratio,
                                    )?;
                                    if cand_topk <= 512 {
                                        kernels.launch_topk_f32_i32(
                                            stream,
                                            scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                            scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                            seq_len,
                                            n_blocks,
                                            n_blocks,
                                            cand_topk,
                                            0,
                                        )?;
                                    } else {
                                        // > 512 candidate blocks (>16K context on real DSV4.1):
                                        // rank compact block max scores once on host.
                                        let bscores = stream.clone_dtoh(
                                            &scratch
                                                .cand_block_scores_gpu
                                                .slice(0..seq_len * n_blocks),
                                        )?;
                                        let mut picked = vec![-1i32; seq_len * cand_topk];
                                        for t in 0..seq_len {
                                            let mut ranked: Vec<(usize, f32)> = bscores
                                                [t * n_blocks..(t + 1) * n_blocks]
                                                .iter()
                                                .copied()
                                                .enumerate()
                                                .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                                .collect();
                                            ranked.sort_by(|a, b| {
                                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                            });
                                            for (k, &(b, _)) in
                                                ranked.iter().take(cand_topk).enumerate()
                                            {
                                                picked[t * cand_topk + k] =
                                                    i32::try_from(b).expect("block index fits i32");
                                            }
                                        }
                                        stream.memcpy_htod(
                                            &picked,
                                            &mut scratch
                                                .cand_topk_blocks_gpu
                                                .slice_mut(0..seq_len * cand_topk),
                                        )?;
                                    }
                                    stream.memset_zeros(
                                        &mut scratch.cand_mask_gpu.slice_mut(0..seq_len * n_blocks),
                                    )?;
                                    kernels.launch_mark_selected_blocks_u8(
                                        stream,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        scratch.cand_mask_gpu.device_ptr(stream).0,
                                        seq_len,
                                        cand_topk,
                                        n_blocks,
                                    )?;
                                    *cand_all_valid = false;
                                    *cand_num_blocks = n_blocks;
                                }
                            }
                        } else if uses_cands && !*cand_all_valid {
                            if *cand_num_blocks == 0 || cand_bs == 0 {
                                kernels.launch_fill_i32(
                                    stream,
                                    scratch.active_topk_gpu.device_ptr(stream).0,
                                    seq_len * cfg.index_topk,
                                    -1,
                                )?;
                            } else {
                                kernels.launch_apply_block_mask_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    scratch.cand_mask_gpu.device_ptr(stream).0,
                                    seq_len,
                                    comp_len_max,
                                    cand_bs,
                                    *cand_num_blocks,
                                )?;
                            }
                        }

                        // Zero-host-sync GPU radix top-K (`laminar_topk_f32_i32`): selects exact
                        // top-`index_topk` indices sorted ascending with `-1` sentinel padding!
                        if !(uses_cands
                            && !*cand_all_valid
                            && (*cand_num_blocks == 0 || cand_bs == 0))
                        {
                            kernels.launch_topk_f32_i32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                scratch.active_topk_gpu.device_ptr(stream).0,
                                seq_len,
                                comp_len_max,
                                comp_len_max,
                                cfg.index_topk,
                                0,
                            )?;
                        }
                    }
                }
            }

            // Append RoPE'd compressed latents into `compress_kv_gpu` (BF16) or
            // model-native block-16 NVFP4 (`compress_kv_{q,s}_gpu` via
            // `laminar_quant_pack_nvfp4_b16_bf16`, 3.56x smaller KV cache!).
            if has_new_latents {
                let n_new = new_comp_pos_ids.len();
                kernels.launch_rope_partial(
                    stream,
                    scratch.comp_normed.device_ptr(stream).0,
                    cos_ptr,
                    sin_ptr,
                    cpos_ptr,
                    n_new,
                    1,
                    hd,
                    rope_dim,
                    false,
                )?;
                let old_len = layer_states[kv_src_local].compress_len;
                layer_states[kv_src_local].ensure_compress_cap(stream, old_len + n_new)?;
                if self.options.kv_turboquant.is_some() {
                    self.encode_compress_kv_turboquant(
                        &layer_states[kv_src_local],
                        scratch.comp_normed.device_ptr(stream).0,
                        old_len,
                        n_new,
                    )?;
                } else if kv_nvfp4 {
                    let half_d = hd / 2;
                    let n_blk = hd / 16;
                    let dst_nibbles_ptr = layer_states[kv_src_local]
                        .compress_kv_q_gpu
                        .device_ptr(stream)
                        .0
                        + (old_len * half_d) as u64;
                    let dst_scales_ptr = layer_states[kv_src_local]
                        .compress_kv_s_gpu
                        .device_ptr(stream)
                        .0
                        + (old_len * n_blk) as u64;
                    kernels.launch_quant_pack_nvfp4_b16_bf16(
                        stream,
                        scratch.comp_normed.device_ptr(stream).0,
                        dst_nibbles_ptr,
                        dst_scales_ptr,
                        n_new,
                        hd,
                    )?;
                } else {
                    stream.memcpy_dtod(
                        &scratch.comp_normed.slice(0..n_new * hd),
                        &mut layer_states[kv_src_local]
                            .compress_kv_gpu
                            .slice_mut(old_len * hd..(old_len + n_new) * hd),
                    )?;
                }
                layer_states[kv_src_local].compress_len = old_len + n_new;
            }
        }

        // 4. Zero-host-sync Sparse Shared-KV Attention (`laminar_sparse_kv_attn_sink_{bf16,nvfp4}`).
        if ring_wrapped_in_batch {
            // Single-launch batched causal wrapped SWA (handles any `seq_len > 1`, including
            // large hybrid prefill chunks `seq_len > win`): `scratch_win_step{,_q,_s}` holds the
            // pre-batch SWA ring (`0..win`), followed by the `seq_len` new rows (`win..win+seq_len`)
            // and gathered compressed rows (`win+seq_len..`).
            let (comp_len, n_comp_slots, kv_src_opt) = if ratio > 0 {
                let ks = active_kv_source_local.expect("kv source active");
                let cl = layer_states[ks].compress_len;
                (cl, if cl > 0 { cfg.index_topk } else { 0 }, Some(ks))
            } else {
                (0, 0, None)
            };
            let total_comp_gather = seq_len * n_comp_slots;
            let kv_len_total = win + seq_len + total_comp_gather;
            let max_k = (win + n_comp_slots).max(1);
            scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
            kernels.launch_build_swa_wrapped_plus_topk_idxs_i32_devlen(
                stream,
                scratch.active_topk_gpu.device_ptr(stream).0,
                scratch.pos_ids_gpu.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                seq_len,
                win,
                n_comp_slots,
                0,
                comp_len,
                None,
            )?;
            if let Some(tq_fmt) = self.options.kv_turboquant
                && ratio > 0
            {
                let comp_tq = kv_src_opt.and_then(|ks| layer_states[ks].compress_kv_tq.as_ref());
                let win_step_ptr = scratch.scratch_win_step.device_ptr(stream).0;
                let wkv_new_ptr = scratch.wkv_normed_gpu.device_ptr(stream).0;
                let topk_all_ptr = scratch.active_topk_gpu.device_ptr(stream).0;
                self.run_turboquant_sparse_attn_gpu(
                    kernels,
                    attn,
                    tq_fmt,
                    win_step_ptr,
                    win,
                    wkv_new_ptr,
                    seq_len,
                    comp_tq,
                    topk_all_ptr,
                    total_comp_gather,
                    comp_len,
                    0,
                    seq_len,
                    max_k,
                    scratch,
                )?;
            } else if win_nvfp4 {
                scratch.ensure_kv_cat_nvfp4(stream, kv_len_total.max(1), hd)?;
                stream.memcpy_dtod(
                    &scratch.scratch_win_step_q.slice(0..win * half_d),
                    &mut scratch.scratch_kv_cat_q.slice_mut(0..win * half_d),
                )?;
                stream.memcpy_dtod(
                    &scratch.scratch_win_step_s.slice(0..win * n_blk),
                    &mut scratch.scratch_kv_cat_s.slice_mut(0..win * n_blk),
                )?;
                stream.memcpy_dtod(
                    &scratch.scratch_wkv_q.slice(0..seq_len * half_d),
                    &mut scratch
                        .scratch_kv_cat_q
                        .slice_mut(win * half_d..(win + seq_len) * half_d),
                )?;
                stream.memcpy_dtod(
                    &scratch.scratch_wkv_s.slice(0..seq_len * n_blk),
                    &mut scratch
                        .scratch_kv_cat_s
                        .slice_mut(win * n_blk..(win + seq_len) * n_blk),
                )?;
                if total_comp_gather > 0 {
                    let kv_src_local = kv_src_opt.expect("kv source active");
                    kernels.launch_gather_rows_i32_nvfp4(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_q_gpu
                            .device_ptr(stream)
                            .0,
                        layer_states[kv_src_local]
                            .compress_kv_s_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        total_comp_gather,
                        hd,
                        win + seq_len,
                        comp_len,
                    )?;
                }
                kernels.launch_sparse_kv_attn_sink_nvfp4(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    scratch.scratch_kv_cat_q.device_ptr(stream).0,
                    scratch.scratch_kv_cat_s.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    kv_len_total,
                    max_k,
                    scale,
                )?;
            } else {
                scratch.ensure_kv_cat(stream, kv_len_total.max(1) * hd)?;
                stream.memcpy_dtod(
                    &scratch.scratch_win_step.slice(0..win * hd),
                    &mut scratch.scratch_kv_cat.slice_mut(0..win * hd),
                )?;
                stream.memcpy_dtod(
                    &scratch.wkv_normed_gpu.slice(0..seq_len * hd),
                    &mut scratch
                        .scratch_kv_cat
                        .slice_mut(win * hd..(win + seq_len) * hd),
                )?;
                if total_comp_gather > 0 {
                    let kv_src_local = kv_src_opt.expect("kv source active");
                    kernels.launch_gather_rows_i32_bf16(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        total_comp_gather,
                        hd,
                        win + seq_len,
                        comp_len,
                    )?;
                }
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    scratch.scratch_kv_cat.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    kv_len_total,
                    max_k,
                    scale,
                )?;
            }
        } else {
            let win_valid_max = (start_pos + seq_len).min(win);
            if ratio == 0 {
                let max_k = win_valid_max.max(1);
                scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                let base_valid = (start_pos + 1).min(win);
                kernels.launch_fill_dense_kv_idxs(
                    stream,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    max_k,
                    base_valid,
                    seq_len > 1,
                )?;
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    layer_states[li].window_kv_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    win_valid_max,
                    max_k,
                    scale,
                )?;
            } else {
                let kv_src_local = active_kv_source_local.expect("kv source active");
                let comp_len = layer_states[kv_src_local].compress_len;
                let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                let total_comp_gather = seq_len * n_comp_slots;
                let kv_len_s = win_valid_max + total_comp_gather;
                let max_k = (win_valid_max + n_comp_slots).max(1);

                scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                kernels.launch_build_swa_plus_topk_idxs_i32(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    start_pos,
                    win,
                    win_valid_max,
                    n_comp_slots,
                    comp_len,
                )?;

                if let Some(tq_fmt) = self.options.kv_turboquant {
                    let topk_all_ptr = scratch.active_topk_gpu.device_ptr(stream).0;
                    self.run_turboquant_sparse_attn_gpu(
                        kernels,
                        attn,
                        tq_fmt,
                        layer_states[li].window_kv_gpu.device_ptr(stream).0,
                        win_valid_max,
                        0,
                        0,
                        layer_states[kv_src_local].compress_kv_tq.as_ref(),
                        topk_all_ptr,
                        total_comp_gather,
                        comp_len,
                        0,
                        seq_len,
                        max_k,
                        scratch,
                    )?;
                } else if kv_nvfp4 {
                    scratch.ensure_kv_cat_nvfp4(stream, kv_len_s.max(1), hd)?;
                    if win_valid_max > 0 {
                        stream.memcpy_dtod(
                            &layer_states[li]
                                .window_kv_q_gpu
                                .slice(0..win_valid_max * half_d),
                            &mut scratch
                                .scratch_kv_cat_q
                                .slice_mut(0..win_valid_max * half_d),
                        )?;
                        stream.memcpy_dtod(
                            &layer_states[li]
                                .window_kv_s_gpu
                                .slice(0..win_valid_max * n_blk),
                            &mut scratch.scratch_kv_cat_s.slice_mut(0..win_valid_max * n_blk),
                        )?;
                    }
                    if total_comp_gather > 0 {
                        kernels.launch_gather_rows_i32_nvfp4(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_q_gpu
                                .device_ptr(stream)
                                .0,
                            layer_states[kv_src_local]
                                .compress_kv_s_gpu
                                .device_ptr(stream)
                                .0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            total_comp_gather,
                            hd,
                            win_valid_max,
                            comp_len,
                        )?;
                    }
                    kernels.launch_sparse_kv_attn_sink_nvfp4(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        seq_len,
                        nh,
                        hd,
                        kv_len_s,
                        max_k,
                        scale,
                    )?;
                } else {
                    scratch.ensure_kv_cat(stream, kv_len_s.max(1) * hd)?;
                    if win_valid_max > 0 {
                        stream.memcpy_dtod(
                            &layer_states[li].window_kv_gpu.slice(0..win_valid_max * hd),
                            &mut scratch.scratch_kv_cat.slice_mut(0..win_valid_max * hd),
                        )?;
                    }
                    if total_comp_gather > 0 {
                        kernels.launch_gather_rows_i32_bf16(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_gpu
                                .device_ptr(stream)
                                .0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            total_comp_gather,
                            hd,
                            win_valid_max,
                            comp_len,
                        )?;
                    }
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        seq_len,
                        nh,
                        hd,
                        kv_len_s,
                        max_k,
                        scale,
                    )?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-row sparse attention helper"
    )]
    fn run_single_row_sparse_attn_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        ratio: usize,
        active_kv_source_local: Option<usize>,
        row_idx: usize,
        valid_win: usize,
        comp_len_row: usize,
        layer_states: &[GpuLayerKvState],
        scratch: &mut GpuScratchArena,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;

        let q_ptr =
            scratch.scratch_q.device_ptr(stream).0 + (row_idx * nh * hd * size_of::<u16>()) as u64;
        let o_ptr =
            scratch.scratch_o.device_ptr(stream).0 + (row_idx * nh * hd * size_of::<u16>()) as u64;

        if ratio == 0 {
            scratch.ensure_topk_idxs(stream, valid_win.max(1))?;
            kernels.launch_fill_dense_kv_idxs(
                stream,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                1,
                valid_win.max(1),
                valid_win,
                false,
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                q_ptr,
                scratch.scratch_win_step.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                valid_win,
                valid_win.max(1),
                scale,
            )?;
            return Ok(());
        }

        let kv_src_local = active_kv_source_local.expect("kv source active");
        let n_comp_slots = if comp_len_row > 0 { cfg.index_topk } else { 0 };
        let kv_len_t = valid_win + n_comp_slots;
        let topk_ptr = scratch.active_topk_gpu.device_ptr(stream).0
            + (row_idx * cfg.index_topk * size_of::<i32>()) as u64;
        scratch.ensure_topk_idxs(stream, kv_len_t.max(1))?;
        kernels.launch_build_swa_plus_topk_idxs_i32(
            stream,
            topk_ptr,
            scratch.scratch_topk_idxs.device_ptr(stream).0,
            1,
            valid_win.saturating_sub(1),
            valid_win.max(1),
            valid_win,
            n_comp_slots,
            comp_len_row,
        )?;
        if let Some(tq_fmt) = self.options.kv_turboquant {
            let win_step_ptr = scratch.scratch_win_step.device_ptr(stream).0;
            self.run_turboquant_sparse_attn_gpu(
                kernels,
                attn,
                tq_fmt,
                win_step_ptr,
                valid_win,
                0,
                0,
                layer_states[kv_src_local].compress_kv_tq.as_ref(),
                topk_ptr,
                n_comp_slots,
                comp_len_row,
                row_idx,
                1,
                kv_len_t.max(1),
                scratch,
            )?;
        } else if kv_nvfp4 {
            let half_d = hd / 2;
            let n_blk = hd / 16;
            scratch.ensure_kv_cat_nvfp4(stream, kv_len_t.max(1), hd)?;
            stream.memcpy_dtod(
                &scratch.scratch_win_step_q.slice(0..valid_win * half_d),
                &mut scratch.scratch_kv_cat_q.slice_mut(0..valid_win * half_d),
            )?;
            stream.memcpy_dtod(
                &scratch.scratch_win_step_s.slice(0..valid_win * n_blk),
                &mut scratch.scratch_kv_cat_s.slice_mut(0..valid_win * n_blk),
            )?;
            if n_comp_slots > 0 {
                kernels.launch_gather_rows_i32_nvfp4(
                    stream,
                    layer_states[kv_src_local]
                        .compress_kv_q_gpu
                        .device_ptr(stream)
                        .0,
                    layer_states[kv_src_local]
                        .compress_kv_s_gpu
                        .device_ptr(stream)
                        .0,
                    topk_ptr,
                    scratch.scratch_kv_cat_q.device_ptr(stream).0,
                    scratch.scratch_kv_cat_s.device_ptr(stream).0,
                    n_comp_slots,
                    hd,
                    valid_win,
                    comp_len_row,
                )?;
            }
            kernels.launch_sparse_kv_attn_sink_nvfp4(
                stream,
                q_ptr,
                scratch.scratch_kv_cat_q.device_ptr(stream).0,
                scratch.scratch_kv_cat_s.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                kv_len_t,
                kv_len_t.max(1),
                scale,
            )?;
        } else {
            scratch.ensure_kv_cat(stream, kv_len_t.max(1) * hd)?;
            stream.memcpy_dtod(
                &scratch.scratch_win_step.slice(0..valid_win * hd),
                &mut scratch.scratch_kv_cat.slice_mut(0..valid_win * hd),
            )?;
            if n_comp_slots > 0 {
                kernels.launch_gather_rows_i32_bf16(
                    stream,
                    layer_states[kv_src_local]
                        .compress_kv_gpu
                        .device_ptr(stream)
                        .0,
                    topk_ptr,
                    scratch.scratch_kv_cat.device_ptr(stream).0,
                    n_comp_slots,
                    hd,
                    valid_win,
                    comp_len_row,
                )?;
            }
            kernels.launch_sparse_kv_attn_sink(
                stream,
                q_ptr,
                scratch.scratch_kv_cat.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                kv_len_t,
                kv_len_t.max(1),
                scale,
            )?;
        }
        Ok(())
    }

    /// Single-pass 2-branch tree Attention Core with 100% strict sibling isolation across SWA,
    /// Compressor (`r=1`/`r=2`), Indexer, and Candidate Blocks (ZERO cross-branch attention bleed!).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "exact single-pass 2-branch tree isolation across SWA, r=1/r=2 Compressor, Indexer, Candidate Blocks, and NVFP4/BF16 Sparse Attn"
    )]
    pub(super) fn run_layer_attn_core_tree_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [GpuLayerKvState],
        scratch: &mut GpuScratchArena,
        active_comp_len_max: &mut usize,
        cand_all_valid: &mut bool,
        cand_num_blocks: &mut usize,
        mut win_undo: Option<WinUndoRef<'_>>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
        alt_wkv_bf16_dst: &mut CudaSlice<u16>,
        alt_wkv_q_dst: &mut CudaSlice<u8>,
        alt_wkv_s_dst: &mut CudaSlice<u8>,
        alt_rec: &mut AltTreeRec,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let hd = cfg.head_dim;
        let half_d = hd / 2;
        let n_blk = hd / 16;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let kv_nvfp4 = self.options.kv_nvfp4;
        let win_nvfp4 = kv_nvfp4 && ratio > 0;
        let primary_len = seq_len - 1;
        let alt_idx = alt_rec.alt_idx;
        let b = alt_rec.branch_slot;
        let pos_alt = alt_rec.branch_pos;

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        // 1. Save `alt`'s SWA KV row into persistent pre-allocated staging buffers (zero `cuMemAlloc`!)
        //    and snapshot pre-batch SWA ring; write ONLY primary chain `0..primary_len` into `window_kv`.
        stream.memcpy_dtod(
            &scratch
                .wkv_normed_gpu
                .slice(alt_idx * hd..(alt_idx + 1) * hd),
            &mut alt_wkv_bf16_dst.slice_mut(0..hd),
        )?;
        if win_nvfp4 {
            kernels.launch_quant_pack_nvfp4_b16_bf16(
                stream,
                scratch.wkv_normed_gpu.device_ptr(stream).0,
                scratch.scratch_wkv_q.device_ptr(stream).0,
                scratch.scratch_wkv_s.device_ptr(stream).0,
                seq_len,
                hd,
            )?;
            stream.memcpy_dtod(
                &scratch
                    .scratch_wkv_q
                    .slice(alt_idx * half_d..(alt_idx + 1) * half_d),
                &mut alt_wkv_q_dst.slice_mut(0..half_d),
            )?;
            stream.memcpy_dtod(
                &scratch
                    .scratch_wkv_s
                    .slice(alt_idx * n_blk..(alt_idx + 1) * n_blk),
                &mut alt_wkv_s_dst.slice_mut(0..n_blk),
            )?;
            stream.memcpy_dtod(
                &layer_states[li].window_kv_q_gpu.slice(0..win * half_d),
                &mut scratch.scratch_win_step_q.slice_mut(0..win * half_d),
            )?;
            stream.memcpy_dtod(
                &layer_states[li].window_kv_s_gpu.slice(0..win * n_blk),
                &mut scratch.scratch_win_step_s.slice_mut(0..win * n_blk),
            )?;
        } else {
            stream.memcpy_dtod(
                &layer_states[li].window_kv_gpu.slice(0..win * hd),
                &mut scratch.scratch_win_step.slice_mut(0..win * hd),
            )?;
        }
        if let Some(ref mut undo) = win_undo {
            for t in 0..primary_len {
                undo.slots.push((start_pos + t) % win);
            }
        }
        let undo_bf16_ptr = win_undo
            .as_ref()
            .map_or(0u64, |u| u.bf16.device_ptr(stream).0);
        kernels.launch_write_swa_ring_pos_bf16(
            stream,
            scratch.wkv_normed_gpu.device_ptr(stream).0,
            layer_states[li].window_kv_gpu.device_ptr(stream).0,
            undo_bf16_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            primary_len,
            win,
            hd,
        )?;
        if win_nvfp4 {
            let (undo_q_ptr, undo_s_ptr) = win_undo.as_ref().map_or((0u64, 0u64), |u| {
                (u.q.device_ptr(stream).0, u.s.device_ptr(stream).0)
            });
            kernels.launch_write_swa_ring_pos_nvfp4(
                stream,
                scratch.scratch_wkv_q.device_ptr(stream).0,
                scratch.scratch_wkv_s.device_ptr(stream).0,
                layer_states[li].window_kv_q_gpu.device_ptr(stream).0,
                layer_states[li].window_kv_s_gpu.device_ptr(stream).0,
                undo_q_ptr,
                undo_s_ptr,
                scratch.pos_ids_gpu.device_ptr(stream).0,
                primary_len,
                win,
                hd,
            )?;
        }

        let mut alt_emits_comp = false;
        let mut alt_comp_idx = 0usize;
        let mut alt_comp_pos = 0usize;
        let mut alt_latent_row = 0usize;
        let mut alt_comp_state: Option<(Vec<f32>, Vec<f32>)> = None;
        let mut alt_index_k_gpu: Option<CudaSlice<u16>> = None;
        let mut alt_comp_kv_bf16: Option<CudaSlice<u16>> = None;
        let mut alt_comp_kv_q: Option<CudaSlice<u8>> = None;
        let mut alt_comp_kv_s: Option<CudaSlice<u8>> = None;
        let mut alt_comp_kv_tq: Option<crate::turboquant_cuda::CudaTurboQuantKvBuffer> = None;

        // 2. Compressor + Indexer (when compress_ratio > 0).
        if ratio > 0 {
            let mut n_new_primary = 0usize;
            let mut new_comp_pos_ids: Vec<u32> = Vec::new();

            if is_kv_src {
                let comp = attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                if ratio == 1 {
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.comp_raw.device_ptr(stream).0,
                        comp.norm_bf16.device_ptr(stream).0,
                        scratch.comp_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    )?;
                    for t in 0..primary_len {
                        new_comp_pos_ids.push((start_pos + t) as u32);
                    }
                    n_new_primary = primary_len;
                    alt_emits_comp = true;
                    alt_comp_idx = pos_alt;
                    alt_comp_pos = pos_alt;
                    alt_latent_row = alt_idx;
                } else {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_linear(
                        stream,
                        wgate,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_sc_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let kv_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_raw.slice(0..seq_len * hd))?,
                    );
                    let sc_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_sc_all.slice(0..seq_len * hd))?,
                    );
                    let mut pooled_bf16: Vec<u16> = Vec::new();
                    let mut pooled = vec![0.0f32; hd];
                    let mut normed = vec![0.0f32; hd];
                    let mut state_after_b: Option<(Vec<f32>, Vec<f32>)> = None;
                    let ls = &mut layer_states[li];
                    for t in 0..primary_len {
                        let pos = start_pos + t;
                        let c_slot = pos % ratio;
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&kv_h[t * hd..(t + 1) * hd]);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&sc_h[t * hd..(t + 1) * hd]);
                        if (pos + 1).is_multiple_of(ratio) {
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                            for &v in &normed {
                                pooled_bf16.push(bf16::from_f32(v).to_bits());
                            }
                            new_comp_pos_ids.push((pos + 1 - ratio) as u32);
                        }
                        if t == b {
                            state_after_b =
                                Some((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                    n_new_primary = new_comp_pos_ids.len();

                    // Compute `alt`'s exact isolated r>1 compressor state branching from `t == b`.
                    let (mut alt_kv_st, mut alt_sc_st) =
                        state_after_b.expect("b < primary_len always visits t == b");
                    let c_slot_alt = pos_alt % ratio;
                    alt_kv_st[c_slot_alt * hd..(c_slot_alt + 1) * hd]
                        .copy_from_slice(&kv_h[alt_idx * hd..(alt_idx + 1) * hd]);
                    alt_sc_st[c_slot_alt * hd..(c_slot_alt + 1) * hd]
                        .copy_from_slice(&sc_h[alt_idx * hd..(alt_idx + 1) * hd]);
                    if (pos_alt + 1).is_multiple_of(ratio) {
                        for j in 0..hd {
                            let mut m = f32::NEG_INFINITY;
                            for s in 0..ratio {
                                m = m.max(alt_sc_st[s * hd + j]);
                            }
                            let mut sum = 0.0f32;
                            let mut val = 0.0f32;
                            for s in 0..ratio {
                                let e = (alt_sc_st[s * hd + j] - m).exp();
                                sum += e;
                                val += e * alt_kv_st[s * hd + j];
                            }
                            pooled[j] = val / sum;
                        }
                        rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                        for &v in &normed {
                            pooled_bf16.push(bf16::from_f32(v).to_bits());
                        }
                        alt_emits_comp = true;
                        alt_comp_idx = (pos_alt + 1) / ratio - 1;
                        alt_comp_pos = pos_alt + 1 - ratio;
                        alt_latent_row = n_new_primary;
                    }
                    alt_comp_state = Some((alt_kv_st, alt_sc_st));

                    let total_pooled_rows = n_new_primary + usize::from(alt_emits_comp);
                    if total_pooled_rows > 0 {
                        stream.memcpy_htod(
                            &pooled_bf16,
                            &mut scratch.comp_normed.slice_mut(0..total_pooled_rows * hd),
                        )?;
                    }
                }
            }

            let kv_src_local = active_kv_source_local.ok_or_else(|| {
                anyhow::anyhow!(
                    "layer {layer_id} has compress_ratio={ratio} without active KV source in stage"
                )
            })?;

            // Prepare `cpos_gpu`: `[0..n_new_primary]` for primary, `[n_new_primary]` for `alt`.
            let (cpos_primary_ptr, cpos_alt_ptr) = if is_kv_src && ratio == 1 {
                let p = scratch.pos_ids_gpu.device_ptr(stream).0;
                (p, p + (alt_idx * size_of::<u32>()) as u64)
            } else {
                let mut cpos_all = new_comp_pos_ids.clone();
                if alt_emits_comp {
                    cpos_all.push(alt_comp_pos as u32);
                }
                if !cpos_all.is_empty() {
                    stream.memcpy_htod(
                        &cpos_all,
                        &mut scratch.cpos_gpu.slice_mut(0..cpos_all.len()),
                    )?;
                }
                let p = scratch.cpos_gpu.device_ptr(stream).0;
                (p, p + (n_new_primary * size_of::<u32>()) as u64)
            };

            // Indexer runs BEFORE RoPE mutates `scratch.comp_normed`.
            if is_idx_src {
                let indexer = attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;

                if indexer.owns_k {
                    let wk = indexer.wk.as_ref().expect("indexer owns wk");
                    let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                    if n_new_primary > 0 {
                        kernels.launch_linear(
                            stream,
                            wk,
                            scratch.comp_normed.device_ptr(stream).0,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            n_new_primary,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            kn.device_ptr(stream).0,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cfg.rms_norm_eps,
                            idx_hd,
                            n_new_primary,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cos_ptr,
                            sin_ptr,
                            cpos_primary_ptr,
                            n_new_primary,
                            1,
                            idx_hd,
                            rope_dim,
                            false,
                        )?;
                        let old_len = layer_states[kv_src_local].index_k_len;
                        layer_states[kv_src_local]
                            .ensure_index_k_cap(stream, old_len + n_new_primary)?;
                        stream.memcpy_dtod(
                            &scratch.idx_k_normed.slice(0..n_new_primary * idx_hd),
                            &mut layer_states[kv_src_local]
                                .index_k_gpu
                                .slice_mut(old_len * idx_hd..(old_len + n_new_primary) * idx_hd),
                        )?;
                        layer_states[kv_src_local].index_k_len = old_len + n_new_primary;
                    }
                    if alt_emits_comp {
                        let alt_comp_in_ptr = scratch.comp_normed.device_ptr(stream).0
                            + (alt_latent_row * hd * size_of::<u16>()) as u64;
                        kernels.launch_linear(
                            stream,
                            wk,
                            alt_comp_in_ptr,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            kn.device_ptr(stream).0,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cfg.rms_norm_eps,
                            idx_hd,
                            1,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cos_ptr,
                            sin_ptr,
                            cpos_alt_ptr,
                            1,
                            1,
                            idx_hd,
                            rope_dim,
                            false,
                        )?;
                        let mut ik_buf = stream.alloc_zeros::<u16>(idx_hd)?;
                        stream.memcpy_dtod(
                            &scratch.idx_k_normed.slice(0..idx_hd),
                            &mut ik_buf.slice_mut(0..idx_hd),
                        )?;
                        alt_index_k_gpu = Some(ik_buf);
                    }
                }

                let comp_len_max = layer_states[kv_src_local].index_k_len;
                *active_comp_len_max = comp_len_max;
                if comp_len_max == 0 {
                    kernels.launch_fill_i32(
                        stream,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        seq_len * cfg.index_topk,
                        -1,
                    )?;
                    if is_cand_src {
                        *cand_all_valid = true;
                        *cand_num_blocks = 0;
                        alt_rec.alt_cand_all_valid = true;
                        alt_rec.alt_cand_num_blocks = 0;
                    }
                } else {
                    ensure!(
                        cfg.index_topk <= 512,
                        "GPU laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                        cfg.index_topk
                    );
                    kernels.launch_linear(
                        stream,
                        &indexer.wq_b,
                        scratch.scratch_qr.device_ptr(stream).0,
                        scratch.idx_q.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        scratch.pos_ids_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &indexer.weights_proj,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                    kernels.launch_bf16_to_f32_scale(
                        stream,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        seq_len * idx_nh,
                        iw_scale,
                    )?;

                    // 2a. Primary chain (`0..primary_len`) indexer scoring + candidate mask + top-K.
                    scratch.ensure_scores(stream, primary_len * comp_len_max)?;
                    kernels.launch_indexer_score(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        scratch.scratch_scores.device_ptr(stream).0,
                        primary_len,
                        idx_nh,
                        idx_hd,
                        comp_len_max,
                    )?;
                    if primary_len > 1 {
                        kernels.launch_indexer_causal_mask_f32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            primary_len,
                            comp_len_max,
                            start_pos,
                            ratio,
                        )?;
                    }

                    let cand_bs = cfg.candidate_block_size;
                    let cand_topk = cfg.candidate_topk_blocks;
                    if is_cand_src {
                        if cand_bs == 0 || cand_topk == 0 {
                            *cand_all_valid = false;
                            *cand_num_blocks = 0;
                        } else {
                            let n_blocks = comp_len_max.div_ceil(cand_bs);
                            if n_blocks <= cand_topk {
                                *cand_all_valid = true;
                                *cand_num_blocks = n_blocks;
                            } else {
                                scratch.ensure_cand_buffers(
                                    stream,
                                    primary_len * n_blocks,
                                    primary_len * cand_topk,
                                )?;
                                kernels.launch_block_max_scores_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                    primary_len,
                                    comp_len_max,
                                    n_blocks,
                                    cand_bs,
                                    start_pos,
                                    ratio,
                                )?;
                                if cand_topk <= 512 {
                                    kernels.launch_topk_f32_i32(
                                        stream,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        primary_len,
                                        n_blocks,
                                        n_blocks,
                                        cand_topk,
                                        0,
                                    )?;
                                } else {
                                    let bscores = stream.clone_dtoh(
                                        &scratch
                                            .cand_block_scores_gpu
                                            .slice(0..primary_len * n_blocks),
                                    )?;
                                    let mut picked = vec![-1i32; primary_len * cand_topk];
                                    for t in 0..primary_len {
                                        let mut ranked: Vec<(usize, f32)> = bscores
                                            [t * n_blocks..(t + 1) * n_blocks]
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                            .collect();
                                        ranked.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        for (k, &(bk, _)) in
                                            ranked.iter().take(cand_topk).enumerate()
                                        {
                                            picked[t * cand_topk + k] =
                                                i32::try_from(bk).expect("block index fits i32");
                                        }
                                    }
                                    stream.memcpy_htod(
                                        &picked,
                                        &mut scratch
                                            .cand_topk_blocks_gpu
                                            .slice_mut(0..primary_len * cand_topk),
                                    )?;
                                }
                                stream.memset_zeros(
                                    &mut scratch.cand_mask_gpu.slice_mut(0..primary_len * n_blocks),
                                )?;
                                kernels.launch_mark_selected_blocks_u8(
                                    stream,
                                    scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                    scratch.cand_mask_gpu.device_ptr(stream).0,
                                    primary_len,
                                    cand_topk,
                                    n_blocks,
                                )?;
                                *cand_all_valid = false;
                                *cand_num_blocks = n_blocks;
                            }
                        }
                    } else if uses_cands && !*cand_all_valid {
                        if *cand_num_blocks == 0 || cand_bs == 0 {
                            kernels.launch_fill_i32(
                                stream,
                                scratch.active_topk_gpu.device_ptr(stream).0,
                                primary_len * cfg.index_topk,
                                -1,
                            )?;
                        } else {
                            kernels.launch_apply_block_mask_f32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                scratch.cand_mask_gpu.device_ptr(stream).0,
                                primary_len,
                                comp_len_max,
                                cand_bs,
                                *cand_num_blocks,
                            )?;
                        }
                    }

                    if !(uses_cands && !*cand_all_valid && (*cand_num_blocks == 0 || cand_bs == 0))
                    {
                        kernels.launch_topk_f32_i32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            primary_len,
                            comp_len_max,
                            comp_len_max,
                            cfg.index_topk,
                            0,
                        )?;
                    }

                    // 2b. Isolated `alt` row (`alt_idx`) indexer scoring + candidate mask + top-K.
                    let comp_len_alt = (pos_alt + 1) / ratio;
                    let topk_alt_ptr = scratch.active_topk_gpu.device_ptr(stream).0
                        + (alt_idx * cfg.index_topk * size_of::<i32>()) as u64;
                    if comp_len_alt == 0 {
                        kernels.launch_fill_i32(stream, topk_alt_ptr, cfg.index_topk, -1)?;
                        if is_cand_src {
                            alt_rec.alt_cand_all_valid = true;
                            alt_rec.alt_cand_num_blocks = 0;
                        }
                    } else {
                        // Temporarily patch `index_k_gpu[alt_comp_idx]` with `alt`'s key if emitted.
                        let (src_alt_emits, src_alt_cidx, src_alt_ik_ptr) = if li == kv_src_local {
                            (
                                alt_emits_comp,
                                alt_comp_idx,
                                alt_index_k_gpu.as_ref().map(|b| b.device_ptr(stream).0),
                            )
                        } else if let Some(ref kv_alt) = alt_rec.layers[kv_src_local] {
                            (
                                kv_alt.alt_emits_comp,
                                kv_alt.alt_comp_idx,
                                kv_alt
                                    .alt_index_k_gpu
                                    .as_ref()
                                    .map(|b| b.device_ptr(stream).0),
                            )
                        } else {
                            (false, 0, None)
                        };
                        let saved_ik = if src_alt_emits && let Some(ik_ptr) = src_alt_ik_ptr {
                            let mut tmp = stream.alloc_zeros::<u16>(idx_hd)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .index_k_gpu
                                    .slice(src_alt_cidx * idx_hd..(src_alt_cidx + 1) * idx_hd),
                                &mut tmp.slice_mut(0..idx_hd),
                            )?;
                            launch_memcpy_dtod_bytes(
                                stream,
                                layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0
                                    + (src_alt_cidx * idx_hd * size_of::<u16>()) as u64,
                                ik_ptr,
                                idx_hd * size_of::<u16>(),
                            )?;
                            Some((src_alt_cidx, tmp))
                        } else {
                            None
                        };

                        scratch.ensure_scores(stream, comp_len_alt)?;
                        let idx_q_alt_ptr = scratch.idx_q.device_ptr(stream).0
                            + (alt_idx * idx_nh * idx_hd * size_of::<u16>()) as u64;
                        let idx_w_alt_ptr = scratch.idx_w_f32.device_ptr(stream).0
                            + (alt_idx * idx_nh * size_of::<f32>()) as u64;
                        kernels.launch_indexer_score(
                            stream,
                            idx_q_alt_ptr,
                            layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                            idx_w_alt_ptr,
                            scratch.scratch_scores.device_ptr(stream).0,
                            1,
                            idx_nh,
                            idx_hd,
                            comp_len_alt,
                        )?;

                        if is_cand_src {
                            if cand_bs == 0 || cand_topk == 0 {
                                alt_rec.alt_cand_all_valid = false;
                                alt_rec.alt_cand_num_blocks = 0;
                            } else {
                                let n_blocks_alt = comp_len_alt.div_ceil(cand_bs);
                                if n_blocks_alt <= cand_topk {
                                    alt_rec.alt_cand_all_valid = true;
                                    alt_rec.alt_cand_num_blocks = n_blocks_alt;
                                } else {
                                    scratch.ensure_cand_buffers(stream, n_blocks_alt, cand_topk)?;
                                    if n_blocks_alt > alt_rec.alt_cand_mask_gpu.len() {
                                        alt_rec.alt_cand_mask_gpu = stream
                                            .alloc_zeros::<u8>(n_blocks_alt.next_power_of_two())?;
                                    }
                                    kernels.launch_block_max_scores_f32(
                                        stream,
                                        scratch.scratch_scores.device_ptr(stream).0,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        1,
                                        comp_len_alt,
                                        n_blocks_alt,
                                        cand_bs,
                                        pos_alt,
                                        ratio,
                                    )?;
                                    if cand_topk <= 512 {
                                        kernels.launch_topk_f32_i32(
                                            stream,
                                            scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                            scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                            1,
                                            n_blocks_alt,
                                            n_blocks_alt,
                                            cand_topk,
                                            0,
                                        )?;
                                    } else {
                                        let bscores = stream.clone_dtoh(
                                            &scratch.cand_block_scores_gpu.slice(0..n_blocks_alt),
                                        )?;
                                        let mut ranked: Vec<(usize, f32)> = bscores
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                            .collect();
                                        ranked.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        let mut picked = vec![-1i32; cand_topk];
                                        for (k, &(bk, _)) in
                                            ranked.iter().take(cand_topk).enumerate()
                                        {
                                            picked[k] =
                                                i32::try_from(bk).expect("block index fits i32");
                                        }
                                        stream.memcpy_htod(
                                            &picked,
                                            &mut scratch
                                                .cand_topk_blocks_gpu
                                                .slice_mut(0..cand_topk),
                                        )?;
                                    }
                                    stream.memset_zeros(
                                        &mut alt_rec.alt_cand_mask_gpu.slice_mut(0..n_blocks_alt),
                                    )?;
                                    kernels.launch_mark_selected_blocks_u8(
                                        stream,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        alt_rec.alt_cand_mask_gpu.device_ptr(stream).0,
                                        1,
                                        cand_topk,
                                        n_blocks_alt,
                                    )?;
                                    alt_rec.alt_cand_all_valid = false;
                                    alt_rec.alt_cand_num_blocks = n_blocks_alt;
                                }
                            }
                        } else if uses_cands && !alt_rec.alt_cand_all_valid {
                            if alt_rec.alt_cand_num_blocks == 0 || cand_bs == 0 {
                                kernels.launch_fill_i32(
                                    stream,
                                    topk_alt_ptr,
                                    cfg.index_topk,
                                    -1,
                                )?;
                            } else {
                                kernels.launch_apply_block_mask_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    alt_rec.alt_cand_mask_gpu.device_ptr(stream).0,
                                    1,
                                    comp_len_alt,
                                    cand_bs,
                                    alt_rec.alt_cand_num_blocks,
                                )?;
                            }
                        }

                        if !(uses_cands
                            && !alt_rec.alt_cand_all_valid
                            && (alt_rec.alt_cand_num_blocks == 0 || cand_bs == 0))
                        {
                            kernels.launch_topk_f32_i32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                topk_alt_ptr,
                                1,
                                comp_len_alt,
                                comp_len_alt,
                                cfg.index_topk,
                                0,
                            )?;
                        }

                        if let Some((cidx, tmp)) = saved_ik {
                            stream.memcpy_dtod(
                                &tmp.slice(0..idx_hd),
                                &mut layer_states[kv_src_local]
                                    .index_k_gpu
                                    .slice_mut(cidx * idx_hd..(cidx + 1) * idx_hd),
                            )?;
                        }
                    }
                }
            }

            // 3. Append primary RoPE'd compressed latents and save `alt`'s RoPE'd latent.
            if is_kv_src {
                if n_new_primary > 0 {
                    kernels.launch_rope_partial(
                        stream,
                        scratch.comp_normed.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        cpos_primary_ptr,
                        n_new_primary,
                        1,
                        hd,
                        rope_dim,
                        false,
                    )?;
                    let old_len = layer_states[kv_src_local].compress_len;
                    layer_states[kv_src_local]
                        .ensure_compress_cap(stream, old_len + n_new_primary)?;
                    if self.options.kv_turboquant.is_some() {
                        self.encode_compress_kv_turboquant(
                            &layer_states[kv_src_local],
                            scratch.comp_normed.device_ptr(stream).0,
                            old_len,
                            n_new_primary,
                        )?;
                    } else if kv_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        let dst_q = layer_states[kv_src_local]
                            .compress_kv_q_gpu
                            .device_ptr(stream)
                            .0
                            + (old_len * half_d) as u64;
                        let dst_s = layer_states[kv_src_local]
                            .compress_kv_s_gpu
                            .device_ptr(stream)
                            .0
                            + (old_len * n_blk) as u64;
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            scratch.comp_normed.device_ptr(stream).0,
                            dst_q,
                            dst_s,
                            n_new_primary,
                            hd,
                        )?;
                    } else {
                        stream.memcpy_dtod(
                            &scratch.comp_normed.slice(0..n_new_primary * hd),
                            &mut layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice_mut(old_len * hd..(old_len + n_new_primary) * hd),
                        )?;
                    }
                    layer_states[kv_src_local].compress_len = old_len + n_new_primary;
                }
                if alt_emits_comp {
                    let alt_row_ptr = scratch.comp_normed.device_ptr(stream).0
                        + (alt_latent_row * hd * size_of::<u16>()) as u64;
                    kernels.launch_rope_partial(
                        stream,
                        alt_row_ptr,
                        cos_ptr,
                        sin_ptr,
                        cpos_alt_ptr,
                        1,
                        1,
                        hd,
                        rope_dim,
                        false,
                    )?;
                    if let Some(tq_fmt) = self.options.kv_turboquant {
                        let tq_kernels = self.get_or_compile_turboquant_kernels()?;
                        let tq_buf = crate::turboquant_cuda::CudaTurboQuantKvBuffer::alloc(
                            stream, tq_fmt, 1,
                        )?;
                        tq_buf.encode_rows_at(&tq_kernels, stream, alt_row_ptr, 0, 1)?;
                        alt_comp_kv_tq = Some(tq_buf);
                    } else if kv_nvfp4 {
                        let q_buf = stream.alloc_zeros::<u8>(hd / 2)?;
                        let s_buf = stream.alloc_zeros::<u8>(hd / 16)?;
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            alt_row_ptr,
                            q_buf.device_ptr(stream).0,
                            s_buf.device_ptr(stream).0,
                            1,
                            hd,
                        )?;
                        alt_comp_kv_q = Some(q_buf);
                        alt_comp_kv_s = Some(s_buf);
                    } else {
                        let mut kv_buf = stream.alloc_zeros::<u16>(hd)?;
                        stream.memcpy_dtod(
                            &scratch
                                .comp_normed
                                .slice(alt_latent_row * hd..(alt_latent_row + 1) * hd),
                            &mut kv_buf.slice_mut(0..hd),
                        )?;
                        alt_comp_kv_bf16 = Some(kv_buf);
                    }
                }
            }
        }

        alt_rec.layers[li] = Some(GpuAltBranchLayerState {
            alt_emits_comp,
            alt_comp_idx,
            alt_comp_kv_bf16,
            alt_comp_kv_q,
            alt_comp_kv_s,
            alt_comp_kv_tq,
            alt_index_k_gpu,
            alt_comp_state,
        });

        // 4. Isolated single-row Sparse Shared-KV Attention replay:
        //    primary `0..=b` -> `alt_idx` (zero bleed from `p_b..p_{K-1}`!) -> primary `b+1..primary_len`
        //    (immediately overwrites `pos_alt % win` with `p_b`, zero bleed from `alt`!).
        let primary_comp_len = if ratio > 0 {
            let kv_src_local = active_kv_source_local.expect("kv source active");
            layer_states[kv_src_local].compress_len
        } else {
            0
        };
        for t in 0..primary_len {
            let pos = start_pos + t;
            let slot = pos % win;
            if win_nvfp4 {
                stream.memcpy_dtod(
                    &scratch.scratch_wkv_q.slice(t * half_d..(t + 1) * half_d),
                    &mut scratch
                        .scratch_win_step_q
                        .slice_mut(slot * half_d..(slot + 1) * half_d),
                )?;
                stream.memcpy_dtod(
                    &scratch.scratch_wkv_s.slice(t * n_blk..(t + 1) * n_blk),
                    &mut scratch
                        .scratch_win_step_s
                        .slice_mut(slot * n_blk..(slot + 1) * n_blk),
                )?;
            } else {
                stream.memcpy_dtod(
                    &scratch.wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                    &mut scratch
                        .scratch_win_step
                        .slice_mut(slot * hd..(slot + 1) * hd),
                )?;
            }
            let valid = (pos + 1).min(win);
            self.run_single_row_sparse_attn_gpu(
                kernels,
                attn,
                ratio,
                active_kv_source_local,
                t,
                valid,
                primary_comp_len,
                layer_states,
                scratch,
            )?;

            if t == b {
                let slot_alt = pos_alt % win;
                let valid_alt = (pos_alt + 1).min(win);
                if win_nvfp4 {
                    stream.memcpy_dtod(
                        &scratch
                            .scratch_wkv_q
                            .slice(alt_idx * half_d..(alt_idx + 1) * half_d),
                        &mut scratch
                            .scratch_win_step_q
                            .slice_mut(slot_alt * half_d..(slot_alt + 1) * half_d),
                    )?;
                    stream.memcpy_dtod(
                        &scratch
                            .scratch_wkv_s
                            .slice(alt_idx * n_blk..(alt_idx + 1) * n_blk),
                        &mut scratch
                            .scratch_win_step_s
                            .slice_mut(slot_alt * n_blk..(slot_alt + 1) * n_blk),
                    )?;
                } else {
                    stream.memcpy_dtod(
                        &scratch
                            .wkv_normed_gpu
                            .slice(alt_idx * hd..(alt_idx + 1) * hd),
                        &mut scratch
                            .scratch_win_step
                            .slice_mut(slot_alt * hd..(slot_alt + 1) * hd),
                    )?;
                }
                let comp_len_alt = (pos_alt + 1).checked_div(ratio).unwrap_or(0);
                let patched = if ratio > 0 {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    if let Some(ref kv_alt) = alt_rec.layers[kv_src_local]
                        && kv_alt.alt_emits_comp
                    {
                        let cidx = kv_alt.alt_comp_idx;
                        if let Some(tq_fmt) = self.options.kv_turboquant {
                            let saved_tq = crate::turboquant_cuda::CudaTurboQuantKvBuffer::alloc(
                                stream, tq_fmt, 1,
                            )?;
                            if let Some(dst_tq) = layer_states[kv_src_local].compress_kv_tq.as_ref()
                            {
                                super::turboquant::copy_tq_row_dtod(
                                    stream, dst_tq, cidx, &saved_tq, 0,
                                )?;
                                if let Some(ref src_alt_tq) = kv_alt.alt_comp_kv_tq {
                                    super::turboquant::copy_tq_row_dtod(
                                        stream, src_alt_tq, 0, dst_tq, cidx,
                                    )?;
                                }
                            }
                            Some((kv_src_local, cidx, None, None, Some(saved_tq)))
                        } else if kv_nvfp4 {
                            let half_d = hd / 2;
                            let n_blk = hd / 16;
                            let mut saved_q = stream.alloc_zeros::<u8>(half_d)?;
                            let mut saved_s = stream.alloc_zeros::<u8>(n_blk)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_q_gpu
                                    .slice(cidx * half_d..(cidx + 1) * half_d),
                                &mut saved_q.slice_mut(0..half_d),
                            )?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_s_gpu
                                    .slice(cidx * n_blk..(cidx + 1) * n_blk),
                                &mut saved_s.slice_mut(0..n_blk),
                            )?;
                            if let (Some(aq), Some(as_)) =
                                (&kv_alt.alt_comp_kv_q, &kv_alt.alt_comp_kv_s)
                            {
                                stream.memcpy_dtod(
                                    &aq.slice(0..half_d),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_q_gpu
                                        .slice_mut(cidx * half_d..(cidx + 1) * half_d),
                                )?;
                                stream.memcpy_dtod(
                                    &as_.slice(0..n_blk),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_s_gpu
                                        .slice_mut(cidx * n_blk..(cidx + 1) * n_blk),
                                )?;
                            }
                            Some((kv_src_local, cidx, None, Some((saved_q, saved_s)), None))
                        } else {
                            let mut saved_bf16 = stream.alloc_zeros::<u16>(hd)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_gpu
                                    .slice(cidx * hd..(cidx + 1) * hd),
                                &mut saved_bf16.slice_mut(0..hd),
                            )?;
                            if let Some(ref akv) = kv_alt.alt_comp_kv_bf16 {
                                stream.memcpy_dtod(
                                    &akv.slice(0..hd),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_gpu
                                        .slice_mut(cidx * hd..(cidx + 1) * hd),
                                )?;
                            }
                            Some((kv_src_local, cidx, Some(saved_bf16), None, None))
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                self.run_single_row_sparse_attn_gpu(
                    kernels,
                    attn,
                    ratio,
                    active_kv_source_local,
                    alt_idx,
                    valid_alt,
                    comp_len_alt,
                    layer_states,
                    scratch,
                )?;

                if let Some((kv_src_local, cidx, saved_bf16, saved_nvfp4, saved_tq)) = patched {
                    if let (Some(stq), Some(dst_tq)) = (
                        saved_tq.as_ref(),
                        layer_states[kv_src_local].compress_kv_tq.as_ref(),
                    ) {
                        super::turboquant::copy_tq_row_dtod(stream, stq, 0, dst_tq, cidx)?;
                    }
                    if let Some(sb) = saved_bf16 {
                        stream.memcpy_dtod(
                            &sb.slice(0..hd),
                            &mut layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice_mut(cidx * hd..(cidx + 1) * hd),
                        )?;
                    }
                    if let Some((sq, ss)) = saved_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        stream.memcpy_dtod(
                            &sq.slice(0..half_d),
                            &mut layer_states[kv_src_local]
                                .compress_kv_q_gpu
                                .slice_mut(cidx * half_d..(cidx + 1) * half_d),
                        )?;
                        stream.memcpy_dtod(
                            &ss.slice(0..n_blk),
                            &mut layer_states[kv_src_local]
                                .compress_kv_s_gpu
                                .slice_mut(cidx * n_blk..(cidx + 1) * n_blk),
                        )?;
                    }
                }
            }
        }

        Ok(())
    }
}

pub(super) struct AltTreeRec {
    pub(super) branch_slot: usize,
    pub(super) branch_pos: usize,
    pub(super) alt_tok: u32,
    pub(super) alt_idx: usize,
    pub(super) kv_nvfp4: bool,
    pub(super) layers: Vec<Option<GpuAltBranchLayerState>>,
    pub(super) alt_cand_all_valid: bool,
    pub(super) alt_cand_num_blocks: usize,
    pub(super) alt_cand_mask_gpu: CudaSlice<u8>,
}
