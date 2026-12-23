//! DeepSeek-V4.1 CUDA forward pass and graph-capturable layer segment launchers.

use super::engine::{Dsv41CudaEngine, FastStageResult, GpuForwardMode};
use super::engine_attn::AltTreeRec;
use super::graphs::{
    FinalHeadGraphKey, HybridFollowerPreMoeGraphKey, HybridPostAttnPreMoeGraphKey,
    HybridPostMoeGraphKey, MAX_DSV41_GRAPH_SEQ_LEN, PostAttnGraphKey, PreAttnGraphKey,
    SuperSegGraphKey,
};
use super::hybrid_moe::{HybridHostScratch, enqueue_hybrid_routers_gpu, run_hybrid_moe_gpu};
use super::kernels::Dsv41CudaKernels;
use super::state::{
    Dsv41CudaState, GpuAltBranchSnapshot, GpuCacheSnapshot, GpuLayerKvState, GpuScratchArena,
};
use super::weights::{GpuAttentionWeights, GpuHcWeights, GpuHeadWeight, GpuLayerWeights};
use super::{bf16_bits_slice_to_f32, f32_slice_to_bf16_bits, launch_memcpy_dtod_bytes};
#[cfg(test)]
use crate::dsv41::Dsv41StepOutput;
use crate::dsv41::{Dsv41CaptureOpts, Dsv41EngramTable, Dsv41StageBoundary, Dsv41StageOutput};
use crate::gpu::capture_graph;
use crate::nvfp4_host::bf16_bits_to_f32;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr as _};
use half::bf16;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

impl Dsv41CudaEngine {
    /// Runs this stage on CUDA GPU over `seq_len` tokens starting at `start_pos`.
    pub fn forward_stage_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        Ok(self
            .forward_stage_cuda_internal(
                state,
                input_ids,
                boundary_in,
                start_pos,
                capture,
                GpuForwardMode::HostFull,
                None,
            )?
            .output)
    }

    /// Single-pass 2-branch tree forward on CUDA GPU: `input_ids` has layout
    /// `[anchor_tok, p_0, ..., p_{K-1}, alt_tok]` where `alt_tok` branches off at draft slot
    /// `branch_slot` (`0 <= branch_slot < K`, logical position `start_pos + branch_slot + 1`).
    ///
    /// Guarantees ZERO cross-branch bleed across SWA, Compressor (`r=1`/`r=2`), Indexer,
    /// Candidate Blocks, and Engram; leaves `state` at the primary chain (`start_pos + K + 1`)
    /// with rollback + `commit_alt_branch()` snapshot recorded.
    #[cfg(test)]
    pub(crate) fn forward_tokens_tree_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: &[u32],
        start_pos: usize,
        branch_slot: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        Ok(self
            .forward_stage_cuda_internal(
                state,
                Some(input_ids),
                None,
                start_pos,
                capture,
                GpuForwardMode::HostFull,
                Some(branch_slot),
            )?
            .output)
    }

    /// Internal unified stage forward supporting both public full-logits output and zero-sync
    /// GPU-resident greedy argmax / GPU-resident drafter taps, plus optional single-pass 2-branch
    /// tree verification (`tree_branch = Some(b)`).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates zero-alloc GPU stage execution: Engram, mHC, SWA+Compressor+Indexer+SparseAttn, MoE, 2-branch tree isolation, GPU taps, GPU argmax, and GPU rollback"
    )]
    pub(super) fn forward_stage_cuda_internal(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        tree_branch: Option<usize>,
    ) -> Result<FastStageResult> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let kernels = self.kernels();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let is_first = self.stage_start == 0;
        let is_last = self.stage_end == cfg.num_hidden_layers;

        ensure!(
            start_pos == state.seq_len,
            "start_pos ({start_pos}) != state.seq_len ({})",
            state.seq_len
        );

        let seq_len = if is_first {
            let toks = input_ids.ok_or_else(|| anyhow::anyhow!("stage 0 requires input_ids"))?;
            ensure!(!toks.is_empty(), "seq_len must be positive");
            toks.len()
        } else {
            let b = boundary_in
                .ok_or_else(|| anyhow::anyhow!("downstream stage requires boundary_in"))?;
            ensure!(
                b.hc_mult == hc && b.dim == d,
                "stage boundary shape mismatch"
            );
            ensure!(b.seq_len > 0, "seq_len must be positive");
            b.seq_len
        };
        let primary_len = if let Some(b) = tree_branch {
            ensure!(
                is_first && is_last,
                "single-pass GPU 2-branch tree verification requires a single-node full stage"
            );
            ensure!(
                seq_len >= 3 && b + 2 < seq_len,
                "invalid tree_branch slot {b} for seq_len {seq_len} (need seq_len >= 3 and b + 2 < seq_len)"
            );
            seq_len - 1
        } else {
            seq_len
        };

        // Ensure persistent scratch arena & rollback buffers cover `seq_len` (0 allocs steady-state).
        state.scratch.ensure_seq_len(stream, cfg, seq_len)?;
        if capture.record_rollback_snapshot {
            state.archive_last_snapshot_for_chained_rollback(start_pos)?;
            state.ensure_win_undo_cap(seq_len)?;
        } else {
            state.prev_snapshot = None;
        }

        // Canonicalize double-buffered scratch pointers at step start (both buffers are
        // overwritten immediately below) so every layer sees identical device addresses across
        // steps regardless of odd layer counts or Engram swaps.
        if state.scratch.h_gpu.device_ptr(stream).0
            > state.scratch.scratch_h_alt.device_ptr(stream).0
        {
            std::mem::swap(&mut state.scratch.h_gpu, &mut state.scratch.scratch_h_alt);
        }
        if state.scratch.pre_mix_gpu.device_ptr(stream).0
            > state.scratch.scratch_ffn_pre.device_ptr(stream).0
        {
            std::mem::swap(
                &mut state.scratch.pre_mix_gpu,
                &mut state.scratch.scratch_ffn_pre,
            );
        }

        // Load inputs into `state.scratch.h_gpu` and `state.scratch.pre_mix_gpu`.
        if is_first {
            let toks = input_ids.expect("validated above");
            let embed = self
                .embed
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("stage 0 missing embed"))?;
            embed.gather_expand_to_gpu(
                &kernels,
                stream,
                toks,
                &mut state.scratch.tok_ids_gpu,
                Some(&mut state.scratch.x_in_gpu),
                &mut state.scratch.h_gpu,
                hc,
                d,
            )?;
            kernels.launch_init_pre_mix_f32(
                stream,
                state.scratch.pre_mix_gpu.device_ptr(stream).0,
                seq_len,
                hc,
            )?;
        } else {
            let b = boundary_in.expect("validated above");
            let h_bf16 = f32_slice_to_bf16_bits(&b.h);
            stream.memcpy_htod(
                &h_bf16,
                &mut state.scratch.h_gpu.slice_mut(0..seq_len * hc * d),
            )?;
            stream.memcpy_htod(
                &b.pre_mix,
                &mut state.scratch.pre_mix_gpu.slice_mut(0..seq_len * hc),
            )?;
        }

        // Ensure GPU RoPE cos/sin tables cover [0 .. start_pos + seq_len].
        let max_needed_pos = start_pos + seq_len + 1;
        let (swa_cos_ptr, swa_sin_ptr, swa_rope_gen) = {
            let mut guard = self.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, max_needed_pos)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };
        let (comp_cos_ptr, comp_sin_ptr, comp_rope_gen) = {
            let mut guard = self.compress_rope.lock().expect("compress_rope lock");
            guard.ensure_len(stream, max_needed_pos)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };

        let use_cuda_graph = state.cuda_graph_enabled && seq_len <= MAX_DSV41_GRAPH_SEQ_LEN;
        let use_super_seg_graph = use_cuda_graph && !self.has_hybrid_moe();
        let kgen = self.kernel_generation.load(Ordering::Acquire);
        if state.graph_cache.kernel_generation != kgen {
            let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
            state.graph_cache.clear(kgen, bgen);
        }

        // Compute Engram hashes at step start and immediately prefetch NVMe rows asynchronously.
        let engram_hashes = if let Some(ref mut eh) = state.engram_hash {
            let toks =
                input_ids.ok_or_else(|| anyhow::anyhow!("stage with Engram requires input_ids"))?;
            ensure!(toks.len() == seq_len);
            let hashes = if let Some(b) = tree_branch {
                let mut h_all = eh.hash_tokens(&toks[..primary_len], start_pos, None)?;
                let h_alt = eh.hash_tokens(&[toks[primary_len]], start_pos + b + 1, None)?;
                let _ = eh.hash_tokens(&toks[b + 1..primary_len], start_pos + b + 1, None)?;
                for (dst, src) in h_all.iter_mut().zip(h_alt) {
                    dst.extend_from_slice(&src);
                }
                h_all
            } else {
                eh.hash_tokens(toks, start_pos, None)?
            };
            for lw in &self.layers {
                if let Some(ref eng) = lw.engram
                    && let Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } = &eng.table
                {
                    store.prefetch_hashes(*store_layer_idx, &hashes[eng.layer_hash_index]);
                }
            }
            Some(hashes)
        } else {
            None
        };

        if let Some(b) = tree_branch {
            let mut pos_h = Vec::with_capacity(seq_len);
            for t in 0..primary_len {
                pos_h.push((start_pos + t) as u32);
            }
            pos_h.push((start_pos + b + 1) as u32);
            stream.memcpy_htod(&pos_h, &mut state.scratch.pos_ids_gpu.slice_mut(0..seq_len))?;
        } else {
            kernels.launch_fill_pos_ids_u32(
                stream,
                state.scratch.pos_ids_gpu.device_ptr(stream).0,
                start_pos,
                seq_len,
            )?;
        }

        let n_local = self.layers.len();
        let mut alt_tree_rec = if let Some(b) = tree_branch {
            let alt_tok = input_ids.expect("validated")[primary_len];
            Some(AltTreeRec {
                branch_slot: b,
                branch_pos: start_pos + b + 1,
                alt_tok,
                alt_idx: primary_len,
                kv_nvfp4: self.options.kv_nvfp4,
                layers: (0..n_local).map(|_| None).collect(),
                alt_cand_all_valid: true,
                alt_cand_num_blocks: 0,
                alt_cand_mask_gpu: stream.alloc_zeros::<u8>(64)?,
            })
        } else {
            None
        };

        // Rollback snapshot recording (100% GPU-to-GPU for SWA & final_norm!).
        let mut win_undo_slots: Vec<Vec<usize>> = if capture.record_rollback_snapshot {
            vec![Vec::with_capacity(primary_len); n_local]
        } else {
            Vec::new()
        };
        let mut comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>> = if capture.record_rollback_snapshot {
            (0..n_local)
                .map(|li| {
                    let ls = &state.layers[li];
                    if ls.is_kv_source && ls.compress_ratio > 1 {
                        let mut v = Vec::with_capacity(primary_len + 1);
                        v.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        v
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let prev_dfly2_topk_idxs = state.dfly2_last_topk_idxs.clone();
        let prev_final_norm_hidden = state.dfly2_last_final_norm_hidden.clone();
        if capture.record_rollback_snapshot {
            if is_last {
                stream.memcpy_dtod(
                    &state.last_final_norm_gpu.slice(0..d),
                    &mut state.prev_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            if !capture.capture_dfly2_target_layers.is_empty() {
                state.save_prev_dfly2_topk_gpu(&capture.capture_dfly2_target_layers)?;
            }
        }

        // Capture accumulators.
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let mut dspark_taps_captured = false;
        let mut dflash_taps: Vec<Vec<f32>> = vec![Vec::new(); capture.dflash_tap_layers.len()];
        let mut dfly2_topk_idxs_per_layer: BTreeMap<usize, Vec<Vec<u32>>> = BTreeMap::new();

        // Intra-stage shared attention state (100% GPU-resident via `state.scratch.active_topk_gpu`).
        let mut active_kv_source_local: Option<usize> = None;
        let mut active_comp_len_max: usize = 0;
        let mut cand_all_valid: bool = true;
        let mut cand_num_blocks: usize = 0;
        let mut last_ctrl_comp_len: Option<u32> = None;

        let win = cfg.sliding_window;
        let mut li = 0usize;
        while li < n_local {
            // Fast path: fuse contiguous steady-state follower layers (`start_pos >= win`, no
            // Engram / KV-source / Index-source / host taps) into ONE multi-layer CUDA Graph —
            // including `DSparkTree` (`tree_branch = Some(b)`) whenever the active KV-source did
            // not emit a distinct compressed row for `alt`!
            let alt_comp_conflict = |kv_src_opt: Option<usize>| -> bool {
                alt_tree_rec.as_ref().is_some_and(|rec| {
                    kv_src_opt
                        .is_some_and(|ks| rec.layers[ks].as_ref().is_some_and(|l| l.alt_emits_comp))
                })
            };
            if use_super_seg_graph && start_pos >= win && seq_len <= win {
                let can_fuse = |j: usize, kv_src_opt: Option<usize>| -> bool {
                    let lw_j = &self.layers[j];
                    let lid_j = lw_j.layer_id;
                    if lw_j.engram.is_some()
                        || cfg.is_kv_source(lid_j)
                        || cfg.is_index_source(lid_j)
                        || capture.dflash_tap_layers.contains(&lid_j)
                        || capture.capture_dfly2_target_layers.contains(&lid_j)
                    {
                        return false;
                    }
                    let ratio_j = cfg.compress_ratio(lid_j);
                    if ratio_j > 0 {
                        self.options.kv_turboquant.is_none()
                            && kv_src_opt.is_some_and(|ks| state.layers[ks].compress_len > 0)
                            && !alt_comp_conflict(kv_src_opt)
                    } else {
                        true
                    }
                };

                if can_fuse(li, active_kv_source_local) {
                    let mut li_end = li + 1;
                    while li_end < n_local && can_fuse(li_end, active_kv_source_local) {
                        li_end += 1;
                    }
                    let has_comp =
                        (li..li_end).any(|j| cfg.compress_ratio(self.layers[j].layer_id) > 0);
                    let kv_src_local = if has_comp {
                        active_kv_source_local.expect("validated by can_fuse")
                    } else {
                        0
                    };
                    let n_comp_slots = if has_comp { cfg.index_topk } else { 0 };
                    let max_k = (win + n_comp_slots).max(1);
                    state.scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                    if seq_len > 1 {
                        let kv_rows = (win + seq_len + seq_len * n_comp_slots).max(1);
                        if has_comp && self.options.kv_nvfp4 {
                            state
                                .scratch
                                .ensure_kv_cat_nvfp4(stream, kv_rows, cfg.head_dim)?;
                        }
                        if !self.options.kv_nvfp4
                            || (li..li_end)
                                .any(|j| cfg.compress_ratio(self.layers[j].layer_id) == 0)
                        {
                            state
                                .scratch
                                .ensure_kv_cat(stream, kv_rows * cfg.head_dim)?;
                        }
                    } else if has_comp {
                        let kv_rows = (win + n_comp_slots).max(1);
                        if self.options.kv_nvfp4 {
                            state
                                .scratch
                                .ensure_kv_cat_nvfp4(stream, kv_rows, cfg.head_dim)?;
                        } else {
                            state
                                .scratch
                                .ensure_kv_cat(stream, kv_rows * cfg.head_dim)?;
                        }
                    }
                    if has_comp {
                        let comp_len_u32 = state.layers[kv_src_local].compress_len as u32;
                        if last_ctrl_comp_len != Some(comp_len_u32) {
                            kernels.launch_set_u32(
                                stream,
                                state.scratch.graph_ctrl_comp_len_gpu.device_ptr(stream).0,
                                comp_len_u32,
                            )?;
                            last_ctrl_comp_len = Some(comp_len_u32);
                        }
                    }
                    if capture.record_rollback_snapshot {
                        for slots in &mut win_undo_slots[li..li_end] {
                            for t in 0..primary_len {
                                slots.push((start_pos + t) % win);
                            }
                        }
                    }
                    if let Some(ref mut rec) = alt_tree_rec {
                        for slot in &mut rec.layers[li..li_end] {
                            *slot = Some(super::state::GpuAltBranchLayerState::follower());
                        }
                    }
                    if capture.capture_dspark_hidden
                        && (li..li_end).any(|j| {
                            cfg.dspark_target_layer_ids
                                .contains(&self.layers[j].layer_id)
                        })
                    {
                        dspark_taps_captured = true;
                    }

                    let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                    state.graph_cache.sync_generations(kgen, bgen, &kernels);
                    let skey = SuperSegGraphKey {
                        li_start: li,
                        li_end,
                        seq_len,
                        has_comp,
                        kv_src_local,
                        record_rollback: capture.record_rollback_snapshot,
                        capture_dspark: capture.capture_dspark_hidden,
                        tree_branch,
                        h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                        pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                    };
                    if !state.graph_cache.super_seg.contains_key(&skey) {
                        let label = format!("dsv41_super_l{li}..{li_end}_m{seq_len}");
                        let mut n_nodes = 0usize;
                        let graph = capture_graph(stream, &label, || {
                            for (step_idx, j) in (li..li_end).enumerate() {
                                let lw_j = &self.layers[j];
                                let lid_j = lw_j.layer_id;
                                let ratio_j = cfg.compress_ratio(lid_j);
                                let (cos_p, sin_p) = if ratio_j > 0 {
                                    (comp_cos_ptr, comp_sin_ptr)
                                } else {
                                    (swa_cos_ptr, swa_sin_ptr)
                                };
                                let dspark_idx = if capture.capture_dspark_hidden {
                                    cfg.dspark_target_layer_ids
                                        .iter()
                                        .position(|&id| id == lid_j)
                                } else {
                                    None
                                };
                                let (cur_pm, next_pm) = if step_idx.is_multiple_of(2) {
                                    (&state.scratch.pre_mix_gpu, &state.scratch.scratch_ffn_pre)
                                } else {
                                    (&state.scratch.scratch_ffn_pre, &state.scratch.pre_mix_gpu)
                                };
                                n_nodes += self.enqueue_layer_pre_attn_gpu(
                                    &kernels,
                                    lw_j,
                                    cos_p,
                                    sin_p,
                                    seq_len,
                                    dspark_idx,
                                    &state.scratch.h_gpu,
                                    cur_pm,
                                    &state.scratch,
                                )?;
                                n_nodes += self.enqueue_follower_attn_core_gpu(
                                    &kernels,
                                    &lw_j.attn,
                                    j,
                                    ratio_j,
                                    kv_src_local,
                                    seq_len,
                                    tree_branch,
                                    &state.layers,
                                    &state.win_undo_gpu,
                                    &state.win_undo_q_gpu,
                                    &state.win_undo_s_gpu,
                                    &state.alt_tree_wkv_gpu,
                                    &state.alt_tree_wkv_q_gpu,
                                    &state.alt_tree_wkv_s_gpu,
                                    &state.scratch,
                                    capture.record_rollback_snapshot,
                                )?;
                                n_nodes += self.enqueue_layer_post_attn_moe_gpu(
                                    &kernels,
                                    lw_j,
                                    cos_p,
                                    sin_p,
                                    seq_len,
                                    &state.scratch.h_gpu,
                                    &state.scratch.scratch_h_alt,
                                    next_pm,
                                    &state.scratch,
                                )?;
                            }
                            Ok(())
                        })?;
                        state.graph_cache.super_seg.insert(skey, graph);
                        state.graph_cache.super_seg_nodes.insert(skey, n_nodes);
                        state.graph_cache.record_capture(n_nodes, true);
                    }
                    state.graph_cache.super_seg.launch(&skey)?;
                    let n_nodes = state.graph_cache.super_seg_nodes[&skey];
                    state.graph_cache.record_launch(n_nodes);
                    if (li_end - li) % 2 == 1 {
                        std::mem::swap(
                            &mut state.scratch.pre_mix_gpu,
                            &mut state.scratch.scratch_ffn_pre,
                        );
                    }
                    li = li_end;
                    continue;
                }
            }

            let lw = &self.layers[li];
            let layer_id = lw.layer_id;
            let ratio = cfg.compress_ratio(layer_id);
            let is_kv_src = cfg.is_kv_source(layer_id);
            let is_idx_src = cfg.is_index_source(layer_id);
            if is_kv_src {
                active_kv_source_local = Some(li);
            }
            let (cos_ptr, sin_ptr) = if ratio > 0 {
                (comp_cos_ptr, comp_sin_ptr)
            } else {
                (swa_cos_ptr, swa_sin_ptr)
            };

            // Fast path for steady-state hybrid `T16` follower layers (`start_pos >= win`, no
            // Engram / KV-source / Index-source / host taps / tree branch): fuse ALL GPU work
            // before the router DtoH sync (`PreAttn + FollowerAttnCore + PostAttnPreMoe + Routers`,
            // ~30–37 kernels) into ONE `cuGraphLaunch`, then run hybrid MoE + captured `mhc_post`.
            let can_fuse_hybrid_follower = use_cuda_graph
                && lw.ffn.hybrid_cache.is_some()
                && start_pos >= win
                && seq_len <= win
                && lw.engram.is_none()
                && !is_kv_src
                && !is_idx_src
                && !capture.dflash_tap_layers.contains(&layer_id)
                && !capture.capture_dfly2_target_layers.contains(&layer_id)
                && (ratio == 0
                    || (self.options.kv_turboquant.is_none()
                        && active_kv_source_local
                            .is_some_and(|ks| state.layers[ks].compress_len > 0)
                        && !alt_comp_conflict(active_kv_source_local)));
            if can_fuse_hybrid_follower {
                let has_comp = ratio > 0;
                let kv_src_local = if has_comp {
                    active_kv_source_local.expect("validated by can_fuse_hybrid_follower")
                } else {
                    0
                };
                let n_comp_slots = if has_comp { cfg.index_topk } else { 0 };
                let max_k = (win + n_comp_slots).max(1);
                state.scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                if seq_len > 1 {
                    let kv_rows = (win + seq_len + seq_len * n_comp_slots).max(1);
                    if has_comp && self.options.kv_nvfp4 {
                        state
                            .scratch
                            .ensure_kv_cat_nvfp4(stream, kv_rows, cfg.head_dim)?;
                    } else {
                        state
                            .scratch
                            .ensure_kv_cat(stream, kv_rows * cfg.head_dim)?;
                    }
                } else if has_comp {
                    let kv_rows = (win + n_comp_slots).max(1);
                    if self.options.kv_nvfp4 {
                        state
                            .scratch
                            .ensure_kv_cat_nvfp4(stream, kv_rows, cfg.head_dim)?;
                    } else {
                        state
                            .scratch
                            .ensure_kv_cat(stream, kv_rows * cfg.head_dim)?;
                    }
                }
                if has_comp {
                    let comp_len_u32 = state.layers[kv_src_local].compress_len as u32;
                    if last_ctrl_comp_len != Some(comp_len_u32) {
                        kernels.launch_set_u32(
                            stream,
                            state.scratch.graph_ctrl_comp_len_gpu.device_ptr(stream).0,
                            comp_len_u32,
                        )?;
                        last_ctrl_comp_len = Some(comp_len_u32);
                    }
                }
                if capture.record_rollback_snapshot {
                    for t in 0..primary_len {
                        win_undo_slots[li].push((start_pos + t) % win);
                    }
                }
                if let Some(ref mut rec) = alt_tree_rec {
                    rec.layers[li] = Some(super::state::GpuAltBranchLayerState::follower());
                }
                let dspark_target_idx = if capture.capture_dspark_hidden {
                    cfg.dspark_target_layer_ids
                        .iter()
                        .position(|&id| id == layer_id)
                } else {
                    None
                };
                if dspark_target_idx.is_some() {
                    dspark_taps_captured = true;
                }

                let max_topk = state
                    .hybrid_host
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing HybridHostScratch for hybrid layer"))?
                    .max_topk();
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let hfkey = HybridFollowerPreMoeGraphKey {
                    li,
                    seq_len,
                    kv_src_local,
                    record_rollback: capture.record_rollback_snapshot,
                    dspark_target_idx,
                    tree_branch,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state
                    .graph_cache
                    .hybrid_follower_pre_moe
                    .contains_key(&hfkey)
                {
                    let label = format!("dsv41_hyb_follower_l{li}_m{seq_len}");
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes += self.enqueue_layer_pre_attn_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            dspark_target_idx,
                            &state.scratch.h_gpu,
                            &state.scratch.pre_mix_gpu,
                            &state.scratch,
                        )?;
                        n_nodes += self.enqueue_follower_attn_core_gpu(
                            &kernels,
                            &lw.attn,
                            li,
                            ratio,
                            kv_src_local,
                            seq_len,
                            tree_branch,
                            &state.layers,
                            &state.win_undo_gpu,
                            &state.win_undo_q_gpu,
                            &state.win_undo_s_gpu,
                            &state.alt_tree_wkv_gpu,
                            &state.alt_tree_wkv_q_gpu,
                            &state.alt_tree_wkv_s_gpu,
                            &state.scratch,
                            capture.record_rollback_snapshot,
                        )?;
                        n_nodes += self.enqueue_layer_post_attn_pre_moe_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            &state.scratch.h_gpu,
                            &state.scratch.scratch_h_alt,
                            &state.scratch.scratch_ffn_pre,
                            &state.scratch,
                        )?;
                        n_nodes += self.enqueue_hybrid_layer_routers_gpu(
                            &kernels,
                            li,
                            seq_len,
                            &state.scratch,
                            max_topk,
                        )?;
                        Ok(())
                    })?;
                    state
                        .graph_cache
                        .hybrid_follower_pre_moe
                        .insert(hfkey, graph);
                    state
                        .graph_cache
                        .hybrid_follower_pre_moe_nodes
                        .insert(hfkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, true);
                }
                state.graph_cache.hybrid_follower_pre_moe.launch(&hfkey)?;
                let n_nodes = state.graph_cache.hybrid_follower_pre_moe_nodes[&hfkey];
                state.graph_cache.record_launch(n_nodes);

                let hybrid_host = state
                    .hybrid_host
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing HybridHostScratch for hybrid layer"))?;
                self.run_hybrid_moe_step_gpu(
                    &kernels,
                    li,
                    seq_len,
                    &state.scratch,
                    hybrid_host,
                    true,
                )?;
                self.launch_hybrid_post_moe_gpu(&kernels, state, seq_len, kgen, bgen, true)?;
                std::mem::swap(
                    &mut state.scratch.pre_mix_gpu,
                    &mut state.scratch.scratch_ffn_pre,
                );
                li += 1;
                continue;
            }

            // 1. Engram injection (NVMe/LRU fetch -> GPU FP8/BF16 GEMM -> gated stream inject).
            if let Some(ref eng) = lw.engram {
                let hashes = engram_hashes.as_ref().expect("engram_hashes present")
                    [eng.layer_hash_index]
                    .as_slice();
                let e_hd = cfg.engram_head_dim;
                let total_elems = hashes.len() * e_hd;
                let mut rows_bf16_u16 = vec![0u16; total_elems];
                match &eng.table {
                    Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } => {
                        let mut tmp_bf16 = vec![bf16::ZERO; total_elems];
                        store.fetch_rows_bf16(*store_layer_idx, hashes, &mut tmp_bf16)?;
                        for (dst, &src) in rows_bf16_u16.iter_mut().zip(&tmp_bf16) {
                            *dst = src.to_bits();
                        }
                    }
                    Dsv41EngramTable::InMemory {
                        data,
                        num_rows,
                        head_dim,
                    } => {
                        for (i, &r) in hashes.iter().enumerate() {
                            let row = usize::try_from(r)?;
                            ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                            rows_bf16_u16[i * *head_dim..(i + 1) * *head_dim]
                                .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                        }
                    }
                }
                stream.memcpy_htod(
                    &rows_bf16_u16,
                    &mut state.scratch.eng_in_gpu.slice_mut(0..total_elems),
                )?;
                kernels.launch_linear(
                    stream,
                    &eng.wk,
                    state.scratch.eng_in_gpu.device_ptr(stream).0,
                    state.scratch.eng_key_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                kernels.launch_linear(
                    stream,
                    &eng.wv,
                    state.scratch.eng_in_gpu.device_ptr(stream).0,
                    state.scratch.eng_val_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                kernels.launch_gated_stream_inject(
                    stream,
                    state.scratch.h_gpu.device_ptr(stream).0,
                    state.scratch.eng_key_gpu.device_ptr(stream).0,
                    state.scratch.eng_val_gpu.device_ptr(stream).0,
                    eng.qk_weight.device_ptr(stream).0,
                    state.scratch.scratch_h_alt.device_ptr(stream).0,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                    1.0e-6,
                )?;
                std::mem::swap(&mut state.scratch.h_gpu, &mut state.scratch.scratch_h_alt);
            }

            // 2. Optional host DFlash-2 tap capture (reads `h_gpu` before Pre-Attn).
            if let Some(slot) = capture
                .dflash_tap_layers
                .iter()
                .position(|&id| id == layer_id)
            {
                let h_host = stream.clone_dtoh(&state.scratch.h_gpu.slice(0..seq_len * hc * d))?;
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h_host[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += bf16_bits_to_f32(sv) * inv_hc;
                        }
                    }
                }
                dflash_taps[slot] = mean_h;
            }

            let dspark_target_idx = if capture.capture_dspark_hidden {
                cfg.dspark_target_layer_ids
                    .iter()
                    .position(|&id| id == layer_id)
            } else {
                None
            };
            if dspark_target_idx.is_some() {
                dspark_taps_captured = true;
            }

            // 3a. Pre-Attention sub-segment (DSpark tap + mHC + attn_norm + Q/RoPE + SWA-KV/RoPE):
            //     zero host `pos`/`kv_len` args -> captured into a per-layer CUDA Graph!
            if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let pkey = PreAttnGraphKey {
                    li,
                    seq_len,
                    dspark_target_idx,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.pre_attn.contains_key(&pkey) {
                    let label = format!("dsv41_pre_l{li}_m{seq_len}");
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_layer_pre_attn_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            dspark_target_idx,
                            &state.scratch.h_gpu,
                            &state.scratch.pre_mix_gpu,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.pre_attn.insert(pkey, graph);
                    state.graph_cache.pre_attn_nodes.insert(pkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.pre_attn.launch(&pkey)?;
                let n_nodes = state.graph_cache.pre_attn_nodes[&pkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_layer_pre_attn_gpu(
                    &kernels,
                    lw,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    dspark_target_idx,
                    &state.scratch.h_gpu,
                    &state.scratch.pre_mix_gpu,
                    &state.scratch,
                )?;
            }

            // 3b. Dynamic Attention Core (SWA ring write + Compressor + Indexer + Sparse Attn).
            if let Some(ref mut alt_rec) = alt_tree_rec {
                self.run_layer_attn_core_tree_gpu(
                    &kernels,
                    &lw.attn,
                    layer_id,
                    li,
                    ratio,
                    is_kv_src,
                    is_idx_src,
                    active_kv_source_local,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    start_pos,
                    &mut state.layers,
                    &mut state.scratch,
                    &mut active_comp_len_max,
                    &mut cand_all_valid,
                    &mut cand_num_blocks,
                    if capture.record_rollback_snapshot {
                        Some(super::engine_attn::WinUndoRef {
                            slots: &mut win_undo_slots[li],
                            bf16: &mut state.win_undo_gpu[li],
                            q: &mut state.win_undo_q_gpu[li],
                            s: &mut state.win_undo_s_gpu[li],
                        })
                    } else {
                        None
                    },
                    if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                        Some(&mut comp_states[li])
                    } else {
                        None
                    },
                    &mut state.alt_tree_wkv_gpu[li],
                    &mut state.alt_tree_wkv_q_gpu[li],
                    &mut state.alt_tree_wkv_s_gpu[li],
                    alt_rec,
                )?;
            } else {
                self.run_layer_attn_core_gpu(
                    &kernels,
                    &lw.attn,
                    layer_id,
                    li,
                    ratio,
                    is_kv_src,
                    is_idx_src,
                    active_kv_source_local,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    start_pos,
                    &mut state.layers,
                    &mut state.scratch,
                    &mut active_comp_len_max,
                    &mut cand_all_valid,
                    &mut cand_num_blocks,
                    if capture.record_rollback_snapshot {
                        Some(super::engine_attn::WinUndoRef {
                            slots: &mut win_undo_slots[li],
                            bf16: &mut state.win_undo_gpu[li],
                            q: &mut state.win_undo_q_gpu[li],
                            s: &mut state.win_undo_s_gpu[li],
                        })
                    } else {
                        None
                    },
                    if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                        Some(&mut comp_states[li])
                    } else {
                        None
                    },
                )?;
            }

            if capture.capture_dfly2_target_layers.contains(&layer_id) {
                let k_slots = if ratio > 0 && active_comp_len_max > 0 {
                    cfg.index_topk
                } else {
                    0
                };
                // Keep DFly-2 target top-K indices 100% GPU-resident (zero host sync!).
                let active_topk_src = &state.scratch.active_topk_gpu;
                let entry = state
                    .dfly2_last_topk_idxs_gpu
                    .entry(layer_id)
                    .or_insert_with(|| {
                        let cap = k_slots.max(64).next_power_of_two();
                        (
                            stream
                                .alloc_zeros::<i32>(cap)
                                .expect("alloc dfly2 topk gpu"),
                            0,
                        )
                    });
                if k_slots > entry.0.len() {
                    entry.0 = stream.alloc_zeros::<i32>(k_slots.next_power_of_two())?;
                }
                if k_slots > 0 {
                    let last_off = (seq_len - 1) * k_slots;
                    stream.memcpy_dtod(
                        &active_topk_src.slice(last_off..last_off + k_slots),
                        &mut entry.0.slice_mut(0..k_slots),
                    )?;
                }
                entry.1 = k_slots;

                if capture.record_rollback_snapshot {
                    let total = seq_len * k_slots;
                    let hist = state
                        .dfly2_topk_history_gpu
                        .entry(layer_id)
                        .or_insert_with(|| {
                            let cap = total.max(64).next_power_of_two();
                            (
                                stream
                                    .alloc_zeros::<i32>(cap)
                                    .expect("alloc dfly2 topk history gpu"),
                                0,
                            )
                        });
                    if total > hist.0.len() {
                        hist.0 = stream.alloc_zeros::<i32>(total.next_power_of_two())?;
                    }
                    if total > 0 {
                        stream.memcpy_dtod(
                            &active_topk_src.slice(0..total),
                            &mut hist.0.slice_mut(0..total),
                        )?;
                    }
                    hist.1 = k_slots;
                }

                // Populate host `Vec<u32>` mirror ONLY for `HostFull` public API callers.
                if fwd_mode == GpuForwardMode::HostFull {
                    let per_tok: Vec<Vec<u32>> = if k_slots > 0 {
                        let raw_i32 =
                            stream.clone_dtoh(&active_topk_src.slice(0..seq_len * k_slots))?;
                        (0..seq_len)
                            .map(|t| {
                                raw_i32[t * k_slots..(t + 1) * k_slots]
                                    .iter()
                                    .filter_map(|&v| u32::try_from(v).ok())
                                    .collect()
                            })
                            .collect()
                    } else {
                        vec![Vec::new(); seq_len]
                    };
                    if let Some(last) = per_tok.last() {
                        state.dfly2_last_topk_idxs.insert(layer_id, last.clone());
                    }
                    dfly2_topk_idxs_per_layer.insert(layer_id, per_tok);
                }
            }

            // 4. Post-Attention + FFN/MoE + mHC sub-segment (30–48 kernels/layer, 0 host `pos`/
            //    `kv_len` args -> captured into CUDA Graph(s) for both full-VRAM and hybrid layers!).
            if lw.ffn.hybrid_cache.is_some() {
                if use_cuda_graph {
                    let max_topk = state
                        .hybrid_host
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow::anyhow!("missing HybridHostScratch for hybrid layer")
                        })?
                        .max_topk();
                    let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                    state.graph_cache.sync_generations(kgen, bgen, &kernels);
                    let hkey = HybridPostAttnPreMoeGraphKey {
                        li,
                        seq_len,
                        h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                        pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                    };
                    if !state
                        .graph_cache
                        .hybrid_post_attn_pre_moe
                        .contains_key(&hkey)
                    {
                        let label = format!("dsv41_hyb_pre_moe_l{li}_m{seq_len}");
                        let mut n_nodes = 0usize;
                        let graph = capture_graph(stream, &label, || {
                            n_nodes += self.enqueue_layer_post_attn_pre_moe_gpu(
                                &kernels,
                                lw,
                                cos_ptr,
                                sin_ptr,
                                seq_len,
                                &state.scratch.h_gpu,
                                &state.scratch.scratch_h_alt,
                                &state.scratch.scratch_ffn_pre,
                                &state.scratch,
                            )?;
                            n_nodes += self.enqueue_hybrid_layer_routers_gpu(
                                &kernels,
                                li,
                                seq_len,
                                &state.scratch,
                                max_topk,
                            )?;
                            Ok(())
                        })?;
                        state
                            .graph_cache
                            .hybrid_post_attn_pre_moe
                            .insert(hkey, graph);
                        state
                            .graph_cache
                            .hybrid_post_attn_pre_moe_nodes
                            .insert(hkey, n_nodes);
                        state.graph_cache.record_capture(n_nodes, false);
                    }
                    state.graph_cache.hybrid_post_attn_pre_moe.launch(&hkey)?;
                    let n_nodes = state.graph_cache.hybrid_post_attn_pre_moe_nodes[&hkey];
                    state.graph_cache.record_launch(n_nodes);

                    let hybrid_host = state.hybrid_host.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("missing HybridHostScratch for hybrid layer")
                    })?;
                    self.run_hybrid_moe_step_gpu(
                        &kernels,
                        li,
                        seq_len,
                        &state.scratch,
                        hybrid_host,
                        true,
                    )?;
                    self.launch_hybrid_post_moe_gpu(&kernels, state, seq_len, kgen, bgen, true)?;
                } else {
                    let hybrid_host = state.hybrid_host.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("missing HybridHostScratch for hybrid layer")
                    })?;
                    self.run_layer_post_attn_hybrid_moe_gpu(
                        &kernels,
                        li,
                        cos_ptr,
                        sin_ptr,
                        seq_len,
                        &state.scratch,
                        hybrid_host,
                    )?;
                }
            } else if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let qkey = PostAttnGraphKey {
                    li,
                    seq_len,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.post_attn.contains_key(&qkey) {
                    let label = format!("dsv41_post_l{li}_m{seq_len}");
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_layer_post_attn_moe_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            &state.scratch.h_gpu,
                            &state.scratch.scratch_h_alt,
                            &state.scratch.scratch_ffn_pre,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.post_attn.insert(qkey, graph);
                    state.graph_cache.post_attn_nodes.insert(qkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.post_attn.launch(&qkey)?;
                let n_nodes = state.graph_cache.post_attn_nodes[&qkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_layer_post_attn_moe_gpu(
                    &kernels,
                    lw,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    &state.scratch.h_gpu,
                    &state.scratch.scratch_h_alt,
                    &state.scratch.scratch_ffn_pre,
                    &state.scratch,
                )?;
            }
            std::mem::swap(
                &mut state.scratch.pre_mix_gpu,
                &mut state.scratch.scratch_ffn_pre,
            );
            li += 1;
        }

        // Final collapse + final RMSNorm + LM head (+ GPU argmax for greedy!) on the last stage.
        let mut argmax_tokens = Vec::new();
        let (logits, final_norm_hidden, final_norm_history) = if is_last {
            let norm_w = self
                .final_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing final_norm"))?;
            let head_w = self
                .head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing head"))?;
            let vocab = cfg.vocab_size;
            let want_all_rows = matches!(
                fwd_mode,
                GpuForwardMode::GpuArgmaxAll | GpuForwardMode::GpuLogitsAll
            ) || (fwd_mode == GpuForwardMode::HostFull && capture.full_logits);
            let run_argmax = matches!(
                fwd_mode,
                GpuForwardMode::GpuArgmaxLast | GpuForwardMode::GpuArgmaxAll
            );
            let n_logit_rows = if want_all_rows { seq_len } else { 1 };
            state.scratch.ensure_logits(stream, n_logit_rows * vocab)?;

            if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let fkey = FinalHeadGraphKey {
                    seq_len,
                    want_all_rows,
                    run_argmax,
                    record_rollback: capture.record_rollback_snapshot,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.final_head.contains_key(&fkey) {
                    let label = format!(
                        "dsv41_head_m{seq_len}_all{}_arg{}_rb{}",
                        usize::from(want_all_rows),
                        usize::from(run_argmax),
                        usize::from(capture.record_rollback_snapshot)
                    );
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_final_head_gpu(
                            &kernels,
                            norm_w,
                            head_w,
                            seq_len,
                            want_all_rows,
                            run_argmax,
                            capture.record_rollback_snapshot,
                            &state.last_final_norm_gpu,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.final_head.insert(fkey, graph);
                    state.graph_cache.final_head_nodes.insert(fkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.final_head.launch(&fkey)?;
                let n_nodes = state.graph_cache.final_head_nodes[&fkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_final_head_gpu(
                    &kernels,
                    norm_w,
                    head_w,
                    seq_len,
                    want_all_rows,
                    run_argmax,
                    capture.record_rollback_snapshot,
                    &state.last_final_norm_gpu,
                    &state.scratch,
                )?;
            }

            let (fn_opt, fn_hist) = if fwd_mode == GpuForwardMode::HostFull {
                let fn_bf16_host =
                    stream.clone_dtoh(&state.scratch.x_in_gpu.slice(0..seq_len * d))?;
                let fn_all = bf16_bits_slice_to_f32(&fn_bf16_host);
                let fn_hist = if capture.record_rollback_snapshot {
                    (0..seq_len)
                        .map(|t| fn_all[t * d..(t + 1) * d].to_vec())
                        .collect()
                } else {
                    Vec::new()
                };
                state.dfly2_last_final_norm_hidden =
                    fn_all[(seq_len - 1) * d..seq_len * d].to_vec();
                (Some(fn_all), fn_hist)
            } else {
                state.dfly2_last_final_norm_hidden.clear();
                (None, Vec::new())
            };

            let logits_opt = if run_argmax {
                // Download ONLY `n_logit_rows * 4` bytes (4–32 bytes instead of 0.5–4 MiB)!
                argmax_tokens =
                    stream.clone_dtoh(&state.scratch.argmax_ids.slice(0..n_logit_rows))?;
                None
            } else {
                Some(stream.clone_dtoh(&state.scratch.logits_f32.slice(0..n_logit_rows * vocab))?)
            };
            (logits_opt, fn_opt, fn_hist)
        } else {
            (None, None, Vec::new())
        };

        // Download DSpark target taps to host ONLY for `HostFull` public API callers.
        let dspark_main_hidden = if dspark_taps_captured && fwd_mode == GpuForwardMode::HostFull {
            let total = seq_len * n_dspark_targets * d;
            let raw = stream.clone_dtoh(&state.scratch.dspark_taps_gpu.slice(0..total))?;
            Some(bf16_bits_slice_to_f32(&raw))
        } else {
            None
        };

        // Download stage boundary `(h, pre_mix)` only when needed (non-last stage).
        let boundary = if is_last {
            Dsv41StageBoundary {
                h: Vec::new(),
                pre_mix: Vec::new(),
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        } else {
            let h_out_bf16 = stream.clone_dtoh(&state.scratch.h_gpu.slice(0..seq_len * hc * d))?;
            let pm_out = stream.clone_dtoh(&state.scratch.pre_mix_gpu.slice(0..seq_len * hc))?;
            Dsv41StageBoundary {
                h: bf16_bits_slice_to_f32(&h_out_bf16),
                pre_mix: pm_out,
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        };

        if tree_branch.is_some() && is_last {
            // `enqueue_final_head_gpu` copied row `seq_len - 1` (`alt_idx`) to `last_final_norm_gpu`;
            // restore `last_final_norm_gpu` to the end of the primary chain (`primary_len - 1`).
            let src_fn = if capture.record_rollback_snapshot {
                &state.scratch.final_norm_history_gpu
            } else {
                &state.scratch.x_in_gpu
            };
            stream.memcpy_dtod(
                &src_fn.slice((primary_len - 1) * d..primary_len * d),
                &mut state.last_final_norm_gpu.slice_mut(0..d),
            )?;
        }

        state.seq_len = start_pos + primary_len;
        let alt_branch_snap = alt_tree_rec.map(|rec| GpuAltBranchSnapshot {
            branch_pos: rec.branch_pos,
            alt_tok: rec.alt_tok,
            alt_idx: rec.alt_idx,
            kv_nvfp4: rec.kv_nvfp4,
            layers: rec
                .layers
                .into_iter()
                .map(|o| o.expect("all local layers recorded alt state"))
                .collect(),
        });
        state.last_snapshot = if capture.record_rollback_snapshot {
            Some(GpuCacheSnapshot {
                start_pos,
                end_pos: state.seq_len,
                win_undo_slots,
                comp_states,
                prev_dfly2_topk_idxs,
                prev_final_norm_hidden,
                dfly2_topk_history: dfly2_topk_idxs_per_layer.clone(),
                final_norm_history,
                has_gpu_final_norm: is_last,
                dfly2_gpu_layers: capture.capture_dfly2_target_layers.clone(),
                alt_branch: alt_branch_snap,
                use_prev_undo: false,
            })
        } else {
            None
        };

        Ok(FastStageResult {
            output: Dsv41StageOutput {
                boundary,
                logits,
                final_norm_hidden,
                dspark_main_hidden,
                dflash_taps,
                dfly2_topk_idxs_per_layer,
            },
            argmax_tokens,
        })
    }

    /// Graph-capturable Pre-Attention sub-segment: optional DSpark GPU tap + mHC mixes + mhc_pre +
    /// attn_norm + Q (`wq_a -> q_norm -> wq_b -> RoPE`) + SWA KV (`wkv -> kv_norm -> RoPE`).
    /// Contains zero host `pos`/`kv_len` scalar arguments (reads `pos_ids_gpu` from device memory).
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable pre-attention sub-segment"
    )]
    fn enqueue_layer_pre_attn_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        lw: &GpuLayerWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        dspark_target_idx: Option<usize>,
        h_gpu: &CudaSlice<u16>,
        pre_mix_gpu: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        self.enqueue_layer_pre_attn_parts(
            kernels,
            &lw.hc_attn,
            &lw.attn_norm,
            &lw.attn,
            cos_ptr,
            sin_ptr,
            seq_len,
            dspark_target_idx,
            h_gpu,
            pre_mix_gpu,
            scratch,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared pre-attention sub-segment reused by both Dsv41CudaEngine and Dsv41CudaStreamEval"
    )]
    pub(super) fn enqueue_layer_pre_attn_parts(
        &self,
        kernels: &Dsv41CudaKernels,
        hc_attn: &GpuHcWeights,
        attn_norm: &CudaSlice<u16>,
        attn: &GpuAttentionWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        dspark_target_idx: Option<usize>,
        h_gpu: &CudaSlice<u16>,
        pre_mix_gpu: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let mut nodes = 0usize;

        if let Some(target_idx) = dspark_target_idx {
            kernels.launch_stream_mean_scatter_bf16(
                stream,
                h_gpu.device_ptr(stream).0,
                scratch.dspark_taps_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
                cfg.dspark_target_layer_ids.len(),
                target_idx,
            )?;
            nodes += 1;
        }

        kernels.run_hc_mixes_gpu(
            stream,
            &self.ones_hc_dim,
            h_gpu,
            hc_attn,
            &scratch.h_normed_gpu,
            &scratch.scratch_mixes_bf16,
            &scratch.scratch_mixes,
            &scratch.scratch_pre,
            &scratch.scratch_post,
            &scratch.scratch_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        nodes += 4;

        nodes += kernels.launch_mhc_pre_rmsnorm(
            stream,
            h_gpu.device_ptr(stream).0,
            pre_mix_gpu.device_ptr(stream).0,
            attn_norm.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        )?;

        // Query: wq_a -> q_norm -> wq_b -> RoPE.
        kernels.launch_linear(
            stream,
            &attn.wq_a,
            scratch.x_in_gpu.device_ptr(stream).0,
            scratch.scratch_qr_raw.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.scratch_qr_raw.device_ptr(stream).0,
            attn.q_norm.device_ptr(stream).0,
            scratch.scratch_qr.device_ptr(stream).0,
            cfg.rms_norm_eps,
            qr_dim,
            seq_len,
        )?;
        kernels.launch_linear(
            stream,
            &attn.wq_b,
            scratch.scratch_qr.device_ptr(stream).0,
            scratch.scratch_q.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rope_partial(
            stream,
            scratch.scratch_q.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            false,
        )?;
        nodes += 4;

        // SWA KV projections: wkv -> kv_norm -> RoPE.
        kernels.launch_linear(
            stream,
            &attn.wkv,
            scratch.x_in_gpu.device_ptr(stream).0,
            scratch.wkv_raw_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.wkv_raw_gpu.device_ptr(stream).0,
            attn.kv_norm.device_ptr(stream).0,
            scratch.wkv_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            hd,
            seq_len,
        )?;
        kernels.launch_rope_partial(
            stream,
            scratch.wkv_normed_gpu.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            1,
            hd,
            rope_dim,
            false,
        )?;
        nodes += 3;
        Ok(nodes)
    }

    /// Graph-capturable Attention Core for steady-state follower layers (`start_pos >= win`,
    /// `!is_kv_src && !is_idx_src`, and when `ratio > 0`: `comp_len > 0`). Reads `pos_ids_gpu`
    /// and `graph_ctrl_comp_len_gpu` directly from device memory with zero host scalar dependence.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "graph-capturable steady-state follower attention core covering M=1 and ring-wrapped M=2..8 for both BF16 and NVFP4 KV caches"
    )]
    fn enqueue_follower_attn_core_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        li: usize,
        ratio: usize,
        kv_src_local: usize,
        seq_len: usize,
        tree_branch: Option<usize>,
        layer_states: &[GpuLayerKvState],
        win_undo_gpu: &[CudaSlice<u16>],
        win_undo_q_gpu: &[CudaSlice<u8>],
        win_undo_s_gpu: &[CudaSlice<u8>],
        alt_tree_wkv_gpu: &[CudaSlice<u16>],
        alt_tree_wkv_q_gpu: &[CudaSlice<u8>],
        alt_tree_wkv_s_gpu: &[CudaSlice<u8>],
        scratch: &GpuScratchArena,
        record_rollback: bool,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let half_d = hd / 2;
        let n_blk = hd / 16;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;
        let win_nvfp4 = kv_nvfp4 && ratio > 0;
        let ring_write_len = if tree_branch.is_some() {
            seq_len - 1
        } else {
            seq_len
        };
        let undo_ptr = if record_rollback {
            win_undo_gpu[li].device_ptr(stream).0
        } else {
            0u64
        };
        let (undo_q_ptr, undo_s_ptr) = if record_rollback && win_nvfp4 {
            (
                win_undo_q_gpu[li].device_ptr(stream).0,
                win_undo_s_gpu[li].device_ptr(stream).0,
            )
        } else {
            (0u64, 0u64)
        };
        let win_ring_ptr = layer_states[li].window_kv_gpu.device_ptr(stream).0;
        let win_ring_q_ptr = layer_states[li].window_kv_q_gpu.device_ptr(stream).0;
        let win_ring_s_ptr = layer_states[li].window_kv_s_gpu.device_ptr(stream).0;
        let wkv_ptr = scratch.wkv_normed_gpu.device_ptr(stream).0;
        let wkv_q_ptr = scratch.scratch_wkv_q.device_ptr(stream).0;
        let wkv_s_ptr = scratch.scratch_wkv_s.device_ptr(stream).0;
        let pos_ids_ptr = scratch.pos_ids_gpu.device_ptr(stream).0;
        let comp_len_ptr = scratch.graph_ctrl_comp_len_gpu.device_ptr(stream).0;
        let mut nodes = 0usize;

        if seq_len > 1 {
            // `start_pos >= win` + `1 < seq_len <= win`: single-launch batched causal wrapped SWA!
            // Layout in `scratch_kv_cat{,_q,_s}`:
            //   `[0..win]`                         = pre-batch SWA ring (untouched by this batch)
            //   `[win..win+seq_len]`               = `seq_len` new SWA rows from this batch
            //   `[win+seq_len..+seq_len*n_comp]`   = gathered compressed KV rows (when `ratio > 0`)
            // Every token `t` attends to all `win` slots via `build_swa_wrapped_plus_topk_idxs`,
            // selecting `win + u` for slots overwritten by `u <= t` and pre-batch slot `j` for
            // slots not yet overwritten (ZERO cross-token bleed, ONE batched attention kernel!).
            let n_comp_slots = if ratio > 0 { cfg.index_topk } else { 0 };
            let total_comp_gather = seq_len * n_comp_slots;
            let kv_len_total = win + seq_len + total_comp_gather;
            let max_k = win + n_comp_slots;
            if win_nvfp4 {
                kernels.launch_quant_pack_nvfp4_b16_bf16(
                    stream, wkv_ptr, wkv_q_ptr, wkv_s_ptr, seq_len, hd,
                )?;
                let kv_cat_q = scratch.scratch_kv_cat_q.device_ptr(stream).0;
                let kv_cat_s = scratch.scratch_kv_cat_s.device_ptr(stream).0;
                launch_memcpy_dtod_bytes(stream, kv_cat_q, win_ring_q_ptr, win * half_d)?;
                launch_memcpy_dtod_bytes(stream, kv_cat_s, win_ring_s_ptr, win * n_blk)?;
                launch_memcpy_dtod_bytes(
                    stream,
                    kv_cat_q + (win * half_d) as u64,
                    wkv_q_ptr,
                    seq_len * half_d,
                )?;
                launch_memcpy_dtod_bytes(
                    stream,
                    kv_cat_s + (win * n_blk) as u64,
                    wkv_s_ptr,
                    seq_len * n_blk,
                )?;
                kernels.launch_write_swa_ring_pos_bf16(
                    stream,
                    wkv_ptr,
                    win_ring_ptr,
                    undo_ptr,
                    pos_ids_ptr,
                    ring_write_len,
                    win,
                    hd,
                )?;
                kernels.launch_write_swa_ring_pos_nvfp4(
                    stream,
                    wkv_q_ptr,
                    wkv_s_ptr,
                    win_ring_q_ptr,
                    win_ring_s_ptr,
                    undo_q_ptr,
                    undo_s_ptr,
                    pos_ids_ptr,
                    ring_write_len,
                    win,
                    hd,
                )?;
                if tree_branch.is_some() {
                    let alt_idx = seq_len - 1;
                    launch_memcpy_dtod_bytes(
                        stream,
                        alt_tree_wkv_gpu[li].device_ptr(stream).0,
                        wkv_ptr + (alt_idx * hd * size_of::<u16>()) as u64,
                        hd * size_of::<u16>(),
                    )?;
                    launch_memcpy_dtod_bytes(
                        stream,
                        alt_tree_wkv_q_gpu[li].device_ptr(stream).0,
                        wkv_q_ptr + (alt_idx * half_d) as u64,
                        half_d,
                    )?;
                    launch_memcpy_dtod_bytes(
                        stream,
                        alt_tree_wkv_s_gpu[li].device_ptr(stream).0,
                        wkv_s_ptr + (alt_idx * n_blk) as u64,
                        n_blk,
                    )?;
                    nodes += 3;
                }
                kernels.launch_build_swa_wrapped_plus_topk_idxs_i32_devlen(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    pos_ids_ptr,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    win,
                    n_comp_slots,
                    comp_len_ptr,
                    0,
                    tree_branch,
                )?;
                kernels.launch_gather_rows_i32_nvfp4_devlen(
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
                    kv_cat_q,
                    kv_cat_s,
                    total_comp_gather,
                    hd,
                    win + seq_len,
                    comp_len_ptr,
                )?;
                kernels.launch_sparse_kv_attn_sink_nvfp4(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    kv_cat_q,
                    kv_cat_s,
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
                nodes += 10;
            } else {
                let kv_cat = scratch.scratch_kv_cat.device_ptr(stream).0;
                launch_memcpy_dtod_bytes(
                    stream,
                    kv_cat,
                    win_ring_ptr,
                    win * hd * size_of::<u16>(),
                )?;
                launch_memcpy_dtod_bytes(
                    stream,
                    kv_cat + (win * hd * size_of::<u16>()) as u64,
                    wkv_ptr,
                    seq_len * hd * size_of::<u16>(),
                )?;
                kernels.launch_write_swa_ring_pos_bf16(
                    stream,
                    wkv_ptr,
                    win_ring_ptr,
                    undo_ptr,
                    pos_ids_ptr,
                    ring_write_len,
                    win,
                    hd,
                )?;
                if tree_branch.is_some() {
                    let alt_idx = seq_len - 1;
                    launch_memcpy_dtod_bytes(
                        stream,
                        alt_tree_wkv_gpu[li].device_ptr(stream).0,
                        wkv_ptr + (alt_idx * hd * size_of::<u16>()) as u64,
                        hd * size_of::<u16>(),
                    )?;
                    nodes += 1;
                }
                kernels.launch_build_swa_wrapped_plus_topk_idxs_i32_devlen(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    pos_ids_ptr,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    win,
                    n_comp_slots,
                    if ratio > 0 { comp_len_ptr } else { 0 },
                    0,
                    tree_branch,
                )?;
                nodes += 4;
                if ratio > 0 {
                    kernels.launch_gather_rows_i32_bf16_devlen(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        kv_cat,
                        total_comp_gather,
                        hd,
                        win + seq_len,
                        comp_len_ptr,
                    )?;
                    nodes += 1;
                }
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    kv_cat,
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
                nodes += 1;
            }
        } else {
            // `seq_len == 1` steady-state (`start_pos >= win`): zero ring wrap, fixed `win`!
            kernels.launch_write_swa_ring_pos_bf16(
                stream,
                wkv_ptr,
                win_ring_ptr,
                undo_ptr,
                pos_ids_ptr,
                1,
                win,
                hd,
            )?;
            nodes += 1;

            if ratio == 0 {
                kernels.launch_fill_dense_kv_idxs(
                    stream,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    1,
                    win,
                    win,
                    false,
                )?;
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    win_ring_ptr,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    1,
                    nh,
                    hd,
                    win,
                    win,
                    scale,
                )?;
                nodes += 2;
            } else {
                let n_comp_slots = cfg.index_topk;
                let kv_len_s = win + n_comp_slots;
                kernels.launch_build_swa_plus_topk_idxs_i32_devlen(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    1,
                    win,
                    n_comp_slots,
                    comp_len_ptr,
                )?;
                nodes += 1;
                if kv_nvfp4 {
                    // Quantize ONLY the 1 newly written SWA row and scatter into the cached
                    // NVFP4 SWA ring (`window_kv_{q,s}_gpu`), then DtoD-copy the 162 KiB cached
                    // ring into `scratch_kv_cat_{q,s}` instead of re-quantizing all 512 rows!
                    kernels.launch_quant_pack_nvfp4_b16_bf16(
                        stream, wkv_ptr, wkv_q_ptr, wkv_s_ptr, 1, hd,
                    )?;
                    kernels.launch_write_swa_ring_pos_nvfp4(
                        stream,
                        wkv_q_ptr,
                        wkv_s_ptr,
                        win_ring_q_ptr,
                        win_ring_s_ptr,
                        undo_q_ptr,
                        undo_s_ptr,
                        pos_ids_ptr,
                        1,
                        win,
                        hd,
                    )?;
                    launch_memcpy_dtod_bytes(
                        stream,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        win_ring_q_ptr,
                        win * half_d,
                    )?;
                    launch_memcpy_dtod_bytes(
                        stream,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        win_ring_s_ptr,
                        win * n_blk,
                    )?;
                    kernels.launch_gather_rows_i32_nvfp4_devlen(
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
                        n_comp_slots,
                        hd,
                        win,
                        comp_len_ptr,
                    )?;
                    kernels.launch_sparse_kv_attn_sink_nvfp4(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        kv_len_s,
                        kv_len_s,
                        scale,
                    )?;
                    nodes += 6;
                } else {
                    launch_memcpy_dtod_bytes(
                        stream,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        win_ring_ptr,
                        win * hd * size_of::<u16>(),
                    )?;
                    kernels.launch_gather_rows_i32_bf16_devlen(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        n_comp_slots,
                        hd,
                        win,
                        comp_len_ptr,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        kv_len_s,
                        kv_len_s,
                        scale,
                    )?;
                    nodes += 3;
                }
            }
        }
        Ok(nodes)
    }

    /// Shared first half of Post-Attention + FFN/MoE: Inverse RoPE -> grouped `wo_a`/`wo_b` ->
    /// attn `mhc_post` (`h_gpu -> h_alt`) -> FFN mHC mixes -> FFN `mhc_pre` + `ffn_norm` -> `x_in_gpu`.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared post-attention pre-MoE sub-segment reused by full-VRAM and hybrid layers"
    )]
    fn enqueue_layer_post_attn_pre_moe_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        lw: &GpuLayerWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        h_gpu: &CudaSlice<u16>,
        h_alt: &CudaSlice<u16>,
        next_pre_mix: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let mut nodes = 0usize;

        kernels.launch_rope_partial(
            stream,
            scratch.scratch_o.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            true,
        )?;
        kernels.run_grouped_wo_gpu(
            stream,
            &lw.attn.wo_a_groups,
            &lw.attn.wo_b,
            &scratch.scratch_o,
            &scratch.wo_proj_gpu,
            &scratch.wo_g_in_gpu,
            &scratch.wo_g_out_gpu,
            &scratch.scratch_ffn_out,
            seq_len,
            nh,
            hd,
            cfg.o_groups,
            cfg.o_lora_rank,
        )?;
        nodes += 1 + if seq_len == 1 {
            cfg.o_groups + 1
        } else {
            3 * cfg.o_groups + 1
        };

        // Attention residual `mhc_post`: writes `h_alt`.
        kernels.launch_mhc_post(
            stream,
            h_gpu.device_ptr(stream).0,
            scratch.scratch_ffn_out.device_ptr(stream).0,
            scratch.scratch_post.device_ptr(stream).0,
            scratch.scratch_comb.device_ptr(stream).0,
            h_alt.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        nodes += 1;

        // FFN/MoE pre-block: reads `h_alt`, computes FFN mixes + `ffn_norm` -> `x_in_gpu`.
        kernels.run_hc_mixes_gpu(
            stream,
            &self.ones_hc_dim,
            h_alt,
            &lw.hc_ffn,
            &scratch.h_normed_gpu,
            &scratch.scratch_mixes_bf16,
            &scratch.scratch_mixes,
            next_pre_mix,
            &scratch.scratch_ffn_post,
            &scratch.scratch_ffn_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        let pre_norm_nodes = kernels.launch_mhc_pre_rmsnorm(
            stream,
            h_alt.device_ptr(stream).0,
            scratch.scratch_pre.device_ptr(stream).0,
            lw.ffn_norm.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        )?;
        nodes += 4 + pre_norm_nodes;
        Ok(nodes)
    }

    /// Graph-capturable Post-Attention + FFN/MoE + mHC sub-segment: Inverse RoPE -> grouped
    /// `wo_a`/`wo_b` -> attn `mhc_post` (`h_gpu -> h_alt`) -> FFN mHC mixes -> FFN `mhc_pre` ->
    /// `ffn_norm` -> zero-sync MoE -> FFN `mhc_post` (`h_alt -> h_gpu`).
    /// Leaves updated hidden state back in `h_gpu` and next `pre_mix` in `next_pre_mix`.
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable post-attention + MoE sub-segment"
    )]
    fn enqueue_layer_post_attn_moe_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        lw: &GpuLayerWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        h_gpu: &CudaSlice<u16>,
        h_alt: &CudaSlice<u16>,
        next_pre_mix: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let inter = cfg.moe_intermediate_size;
        let mut nodes = self.enqueue_layer_post_attn_pre_moe_gpu(
            kernels,
            lw,
            cos_ptr,
            sin_ptr,
            seq_len,
            h_gpu,
            h_alt,
            next_pre_mix,
            scratch,
        )?;

        let (_, topk_exp) = cfg.moe_counts_for_layer(lw.layer_id);
        kernels.run_moe_gpu(
            stream,
            &lw.ffn,
            &self.absvq_cbs,
            &scratch.x_in_gpu,
            &scratch.router_logits_bf16,
            &scratch.scratch_router_logits,
            &scratch.topk_ids,
            &scratch.topk_weights,
            &scratch.csr,
            &scratch.scratch_moe_hidden,
            &scratch.sh_gate,
            &scratch.sh_up,
            &scratch.sh_act,
            &scratch.sh_out,
            &scratch.scratch_ffn_out,
            seq_len,
            d,
            inter,
            topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
        )?;
        nodes += kernels.exact_moe_nodes(&lw.ffn, seq_len);

        kernels.launch_mhc_post(
            stream,
            h_alt.device_ptr(stream).0,
            scratch.scratch_ffn_out.device_ptr(stream).0,
            scratch.scratch_ffn_post.device_ptr(stream).0,
            scratch.scratch_ffn_comb.device_ptr(stream).0,
            h_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        nodes += 1;
        Ok(nodes)
    }

    /// Graph-capturable GPU router (+ optional lookahead router) launch for hybrid layer `li`.
    fn enqueue_hybrid_layer_routers_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        li: usize,
        seq_len: usize,
        scratch: &GpuScratchArena,
        max_topk: usize,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let lw = &self.layers[li];
        let next_lw = self.layers.get(li + 1);
        let cache = lw
            .ffn
            .hybrid_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("layer {} missing hybrid_cache", lw.layer_id))?;
        let (_, topk_exp) = cfg.moe_counts_for_layer(lw.layer_id);
        let next_topk_exp = next_lw.map_or(topk_exp, |nl| cfg.moe_counts_for_layer(nl.layer_id).1);
        enqueue_hybrid_routers_gpu(
            kernels,
            stream,
            &lw.ffn,
            cache,
            next_lw,
            self.hybrid_prefetch.as_ref(),
            self.options.hybrid_prefetch,
            &scratch.x_in_gpu,
            &scratch.router_logits_bf16,
            &scratch.scratch_router_logits,
            &scratch.topk_ids,
            &scratch.topk_weights,
            &scratch.prefetch_topk_ids,
            &scratch.prefetch_topk_weights,
            seq_len,
            cfg.hidden_size,
            topk_exp,
            next_topk_exp,
            max_topk,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
        )
    }

    /// Executes Part B of a hybrid `T16` MoE layer (`run_hybrid_moe_gpu` — host-synced router
    /// partition + 3-way overlapped GPU CSR / PCIe prefetch / CPU SIMD miss execution).
    fn run_hybrid_moe_step_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        li: usize,
        seq_len: usize,
        scratch: &GpuScratchArena,
        hybrid_host: &mut HybridHostScratch,
        routers_already_launched: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let lw = &self.layers[li];
        let next_lw = self.layers.get(li + 1);
        let cache = lw
            .ffn
            .hybrid_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("layer {} missing hybrid_cache", lw.layer_id))?;
        let (_, topk_exp) = cfg.moe_counts_for_layer(lw.layer_id);
        let next_topk_exp = next_lw.map_or(topk_exp, |nl| cfg.moe_counts_for_layer(nl.layer_id).1);

        run_hybrid_moe_gpu(
            kernels,
            stream,
            &lw.ffn,
            cache,
            next_lw,
            self.hybrid_prefetch.as_ref(),
            self.options.hybrid_prefetch,
            &self.absvq_cbs,
            &scratch.x_in_gpu,
            &scratch.router_logits_bf16,
            &scratch.scratch_router_logits,
            &scratch.topk_ids,
            &scratch.topk_weights,
            &scratch.prefetch_topk_ids,
            &scratch.prefetch_topk_weights,
            &scratch.csr,
            &scratch.scratch_moe_hidden,
            &scratch.sh_gate,
            &scratch.sh_up,
            &scratch.sh_act,
            &scratch.sh_out,
            &scratch.cpu_out_gpu,
            &scratch.scratch_ffn_out,
            hybrid_host,
            seq_len,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            topk_exp,
            next_topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
            routers_already_launched,
        )
    }

    /// Executes Part C of a hybrid `T16` MoE layer (FFN `mhc_post` writing into `h_gpu`), either
    /// via the shared `HybridPostMoeGraphKey` CUDA Graph or eagerly.
    fn launch_hybrid_post_moe_gpu(
        &self,
        kernels: &std::sync::Arc<Dsv41CudaKernels>,
        state: &mut Dsv41CudaState,
        seq_len: usize,
        kgen: u64,
        bgen: u64,
        use_cuda_graph: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        if use_cuda_graph {
            state.graph_cache.sync_generations(kgen, bgen, kernels);
            let h_ptr = state.scratch.h_gpu.device_ptr(stream).0;
            let h_alt_ptr = state.scratch.scratch_h_alt.device_ptr(stream).0;
            let pkey = HybridPostMoeGraphKey {
                seq_len,
                h_ptr,
                h_alt_ptr,
            };
            if !state.graph_cache.hybrid_post_moe.contains_key(&pkey) {
                let label = format!("dsv41_hyb_post_moe_m{seq_len}");
                let graph = capture_graph(stream, &label, || {
                    kernels.launch_mhc_post(
                        stream,
                        state.scratch.scratch_h_alt.device_ptr(stream).0,
                        state.scratch.scratch_ffn_out.device_ptr(stream).0,
                        state.scratch.scratch_ffn_post.device_ptr(stream).0,
                        state.scratch.scratch_ffn_comb.device_ptr(stream).0,
                        state.scratch.h_gpu.device_ptr(stream).0,
                        seq_len,
                        hc,
                        d,
                    )
                })?;
                state.graph_cache.hybrid_post_moe.insert(pkey, graph);
                state.graph_cache.hybrid_post_moe_nodes.insert(pkey, 1);
                state.graph_cache.record_capture(1, false);
            }
            state.graph_cache.hybrid_post_moe.launch(&pkey)?;
            let n_nodes = state.graph_cache.hybrid_post_moe_nodes[&pkey];
            state.graph_cache.record_launch(n_nodes);
            Ok(())
        } else {
            kernels.launch_mhc_post(
                stream,
                state.scratch.scratch_h_alt.device_ptr(stream).0,
                state.scratch.scratch_ffn_out.device_ptr(stream).0,
                state.scratch.scratch_ffn_post.device_ptr(stream).0,
                state.scratch.scratch_ffn_comb.device_ptr(stream).0,
                state.scratch.h_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )
        }
    }

    /// Eager Hybrid GPU+CPU `T16` Post-Attention + overlapped MoE + FFN `mhc_post` sub-segment.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates eager post-attention, 3-way overlapped hybrid GPU/DMA/CPU MoE, and FFN mhc_post"
    )]
    fn run_layer_post_attn_hybrid_moe_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        li: usize,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        scratch: &GpuScratchArena,
        hybrid_host: &mut HybridHostScratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let lw = &self.layers[li];

        let _ = self.enqueue_layer_post_attn_pre_moe_gpu(
            kernels,
            lw,
            cos_ptr,
            sin_ptr,
            seq_len,
            &scratch.h_gpu,
            &scratch.scratch_h_alt,
            &scratch.scratch_ffn_pre,
            scratch,
        )?;

        self.run_hybrid_moe_step_gpu(kernels, li, seq_len, scratch, hybrid_host, false)?;

        kernels.launch_mhc_post(
            stream,
            scratch.scratch_h_alt.device_ptr(stream).0,
            scratch.scratch_ffn_out.device_ptr(stream).0,
            scratch.scratch_ffn_post.device_ptr(stream).0,
            scratch.scratch_ffn_comb.device_ptr(stream).0,
            scratch.h_gpu.device_ptr(stream).0,
            seq_len,
            cfg.hc_mult,
            cfg.hidden_size,
        )?;
        Ok(())
    }

    /// Graph-capturable final stage head: collapse -> `final_norm` -> DFly-2 hidden copies ->
    /// `lm_head` -> optional GPU greedy `argmax`.
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable final head sub-segment"
    )]
    pub(super) fn enqueue_final_head_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        norm_w: &CudaSlice<u16>,
        head_w: &GpuHeadWeight,
        seq_len: usize,
        want_all_rows: bool,
        run_argmax: bool,
        record_rollback: bool,
        last_final_norm_gpu: &CudaSlice<u16>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let vocab = cfg.vocab_size;
        let n_logit_rows = if want_all_rows { seq_len } else { 1 };
        let mut nodes = 0usize;

        nodes += kernels.launch_mhc_pre_rmsnorm(
            stream,
            scratch.h_gpu.device_ptr(stream).0,
            scratch.pre_mix_gpu.device_ptr(stream).0,
            norm_w.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        )?;
        let x_in_ptr = scratch.x_in_gpu.device_ptr(stream).0;
        let last_row_ptr = x_in_ptr + ((seq_len - 1) * d * size_of::<u16>()) as u64;
        launch_memcpy_dtod_bytes(
            stream,
            last_final_norm_gpu.device_ptr(stream).0,
            last_row_ptr,
            d * size_of::<u16>(),
        )?;
        nodes += 1;
        if record_rollback {
            launch_memcpy_dtod_bytes(
                stream,
                scratch.final_norm_history_gpu.device_ptr(stream).0,
                x_in_ptr,
                seq_len * d * size_of::<u16>(),
            )?;
            nodes += 1;
        }

        let x_head_ptr = if want_all_rows {
            x_in_ptr
        } else {
            last_row_ptr
        };
        kernels.launch_head_to_f32(
            stream,
            head_w,
            x_head_ptr,
            scratch.logits_bf16.device_ptr(stream).0,
            scratch.logits_f32.device_ptr(stream).0,
            n_logit_rows,
        )?;
        nodes += match head_w {
            GpuHeadWeight::Int8Rowwise { .. } => 1,
            GpuHeadWeight::Linear(_) => 2,
        };
        if run_argmax {
            kernels.launch_argmax_f32(
                stream,
                scratch.logits_f32.device_ptr(stream).0,
                scratch.argmax_ids.device_ptr(stream).0,
                n_logit_rows,
                vocab,
            )?;
            nodes += 1;
        }
        Ok(nodes)
    }
}
