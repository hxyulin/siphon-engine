//! DeepSeek-V4.1 Apple Silicon Metal forward pass — single batched `MetalCmdEncoder` across
//! all layers (zero mid-step flushes whenever `dflash_tap_layers` is empty and `cand_topk <= 512`).

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use half::bf16;

use super::engine::{Dsv41MetalEngine, FastMetalStageResult, MetalForwardMode};
use super::profile::{MetalPhaseProfiler, MetalProfileMode};
use super::state::{Dsv41MetalState, MetalCacheSnapshot};
use super::weights::MetalLinearWeight;
use super::{
    bf16_bits_slice_to_f32, f32_slice_as_bytes, f32_slice_to_bf16_bits, i32_slice_as_bytes,
    u16_slice_as_bytes,
};
use crate::dsv41::{Dsv41CaptureOpts, Dsv41EngramTable, Dsv41StageBoundary, Dsv41StageOutput};
use crate::nvfp4_host::bf16_bits_to_f32;

impl Dsv41MetalEngine {
    /// Runs this stage on Apple Silicon Metal over `seq_len` tokens starting at `start_pos`.
    pub fn forward_stage_metal(
        &self,
        state: &mut Dsv41MetalState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        Ok(self
            .forward_stage_metal_internal(
                state,
                input_ids,
                boundary_in,
                start_pos,
                capture,
                MetalForwardMode::HostFull,
                None,
            )?
            .output)
    }

    /// Unified Metal stage forward supporting both full host logits and zero-overhead GPU argmax.
    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "orchestrates single-command-buffer Metal forward across Engram, mHC, SWA/Compressor/Indexer/SparseAttn, MoE, and LM head"
    )]
    pub(super) fn forward_stage_metal_internal(
        &self,
        state: &mut Dsv41MetalState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
        fwd_mode: MetalForwardMode,
        next_engram_prefetch: Option<&[u32]>,
    ) -> Result<FastMetalStageResult> {
        let cfg = &self.config;
        let dev = &self.dev;
        let kernels = &self.kernels;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let inter = cfg.moe_intermediate_size;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;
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
                b.hc_mult == hc && b.dim == d && b.seq_len > 0,
                "invalid stage boundary"
            );
            b.seq_len
        };

        // When Metal GPU Expert SLRU Cache is active, auto-chunk long prefills so
        // `chunk_len * top_k <= min_n_slots` guarantees zero slot exhaustion!
        if let Some(max_c) = self.max_lru_chunk_tokens()
            && seq_len > max_c
            && is_first
            && is_last
            && let Some(toks) = input_ids
            && !capture.record_rollback_snapshot
            && capture.dflash_tap_layers.is_empty()
        {
            let mut pos = start_pos;
            let mut all_logits: Vec<f32> = if capture.full_logits {
                Vec::with_capacity(seq_len * cfg.vocab_size)
            } else {
                Vec::new()
            };
            let mut all_argmax: Vec<u32> = Vec::new();
            let mut last_res: Option<FastMetalStageResult> = None;
            let n_chunks = toks.len().div_ceil(max_c);
            for (ci, chunk) in toks.chunks(max_c).enumerate() {
                let is_last_chunk = ci + 1 == n_chunks;
                let chunk_mode = if capture.full_logits || is_last_chunk {
                    fwd_mode
                } else {
                    MetalForwardMode::NoLogits
                };
                let chunk_cap = if capture.full_logits || is_last_chunk {
                    capture.clone()
                } else {
                    Dsv41CaptureOpts::default()
                };
                let res = self.forward_stage_metal_internal(
                    state,
                    Some(chunk),
                    None,
                    pos,
                    &chunk_cap,
                    chunk_mode,
                    if is_last_chunk {
                        next_engram_prefetch
                    } else {
                        None
                    },
                )?;
                if capture.full_logits
                    && let Some(ref lg) = res.output.logits
                {
                    all_logits.extend_from_slice(lg);
                }
                if matches!(fwd_mode, MetalForwardMode::GpuArgmaxAll) {
                    all_argmax.extend_from_slice(&res.argmax_tokens);
                }
                pos += chunk.len();
                last_res = Some(res);
            }
            let mut final_res = last_res.expect("non-empty chunks");
            if capture.full_logits {
                final_res.output.logits = Some(all_logits);
            }
            if matches!(fwd_mode, MetalForwardMode::GpuArgmaxAll) {
                final_res.argmax_tokens = all_argmax;
            }
            return Ok(final_res);
        }

        let want_all_rows = matches!(
            fwd_mode,
            MetalForwardMode::GpuArgmaxAll | MetalForwardMode::GpuLogitsAll
        ) || (fwd_mode == MetalForwardMode::HostFull && capture.full_logits);
        let run_argmax = matches!(
            fwd_mode,
            MetalForwardMode::GpuArgmaxLast | MetalForwardMode::GpuArgmaxAll
        );
        let n_logit_rows = if want_all_rows { seq_len } else { 1 };

        // -------------------------------------------------------------------
        // Pre-grow ALL Metal buffers BEFORE opening `MetalCmdEncoder` so no
        // `MetalBuffer` is ever reallocated while an unretained command buffer
        // is encoding!
        // -------------------------------------------------------------------
        state.scratch.ensure_seq_len(dev, cfg, seq_len)?;
        if capture.record_rollback_snapshot {
            state.ensure_win_undo_cap(dev, seq_len)?;
        }
        let mut max_comp_after = 0usize;
        let mut max_dense_comp_after = 0usize;
        let dosa_cfg = self.dosa_cfg;
        for (li, ls) in state.layers.iter_mut().enumerate() {
            if ls.is_kv_source && ls.compress_ratio > 0 {
                let max_new = seq_len;
                ls.ensure_compress_cap(dev, ls.compress_len + max_new)?;
                ls.ensure_index_k_cap(dev, ls.index_k_len + max_new)?;
                let comp_after = (ls.compress_len + max_new).max(ls.index_k_len + max_new);
                max_comp_after = max_comp_after.max(comp_after);
                let layer_id = self.stage_start + li;
                let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
                let uses_cands = cfg
                    .candidate_source_layer_id
                    .is_some_and(|src| src < layer_id);
                let cand_bs = cfg.candidate_block_size;
                let cand_topk = cfg.candidate_topk_blocks;
                let need_cand = (is_cand_src
                    && cand_bs > 0
                    && cand_topk > 0
                    && comp_after.div_ceil(cand_bs) > cand_topk)
                    || (uses_cands && cand_bs > 0 && cand_topk > 0);
                if need_cand || !dosa_cfg.should_use(seq_len, comp_after, cfg.index_topk) {
                    max_dense_comp_after = max_dense_comp_after.max(comp_after);
                }
            }
        }
        let dosa_kernels = if dosa_cfg.should_use(seq_len, max_comp_after, cfg.index_topk) {
            state.scratch.dosa.ensure(
                dev,
                seq_len,
                cfg.index_head_dim.max(1),
                max_comp_after,
                cfg.index_topk,
                &dosa_cfg,
            )?;
            Some(self.get_or_compile_dosa_kernels()?)
        } else {
            None
        };
        state
            .scratch
            .ensure_scores(dev, seq_len * max_dense_comp_after.max(1))?;
        let max_n_blocks = if cfg.candidate_block_size > 0 {
            max_comp_after.div_ceil(cfg.candidate_block_size)
        } else {
            0
        };
        state.scratch.ensure_cand_buffers(
            dev,
            seq_len * max_n_blocks.max(1),
            seq_len * cfg.candidate_topk_blocks.max(1),
        )?;
        let direct_nvfp4_ok = kv_nvfp4 && hd == 512 && !capture.record_rollback_snapshot;
        let max_kv_rows = if direct_nvfp4_ok {
            (win + seq_len).max(1)
        } else {
            (win + seq_len + seq_len * cfg.index_topk.max(1)).max(1)
        };
        state
            .scratch
            .ensure_topk_idxs(dev, seq_len * (win + cfg.index_topk).max(1))?;
        if kv_nvfp4 {
            state.scratch.ensure_kv_cat_nvfp4(dev, max_kv_rows, hd)?;
            // `ratio == 0` layers always use BF16 SWA (`kv_cat`), so ensure `win + seq_len` BF16 rows.
            state.scratch.ensure_kv_cat(dev, (win + seq_len) * hd)?;
        } else {
            state.scratch.ensure_kv_cat(dev, max_kv_rows * hd)?;
        }
        let emit_logits = is_last && fwd_mode != MetalForwardMode::NoLogits;
        if emit_logits {
            state
                .scratch
                .ensure_logits(dev, n_logit_rows * cfg.vocab_size)?;
        }
        let max_needed_pos = start_pos + seq_len + 1;
        {
            self.swa_rope
                .lock()
                .expect("swa_rope lock")
                .ensure_len(dev, max_needed_pos)?;
            self.compress_rope
                .lock()
                .expect("compress_rope lock")
                .ensure_len(dev, max_needed_pos)?;
        }
        let swa_rope_guard = self.swa_rope.lock().expect("swa_rope lock");
        let comp_rope_guard = self.compress_rope.lock().expect("compress_rope lock");

        // Prepare host inputs in unified memory BEFORE opening `cmd`.
        if is_first {
            let toks = input_ids.expect("validated");
            let embed = self
                .embed
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("stage 0 missing embed"))?;
            embed.prepare_host_inputs(
                toks,
                &mut state.scratch.tok_ids,
                &mut state.scratch.x_in,
                d,
            )?;
        } else {
            let b = boundary_in.expect("validated");
            let h_bits = f32_slice_to_bf16_bits(&b.h);
            let hb = u16_slice_as_bytes(&h_bits);
            state.scratch.h.as_bytes_mut()[..hb.len()].copy_from_slice(hb);
            let pb = f32_slice_as_bytes(&b.pre_mix);
            state.scratch.pre_mix.as_bytes_mut()[..pb.len()].copy_from_slice(pb);
        }

        // Pre-fetch ALL Engram layer inputs into `scratch.eng_in` slots BEFORE opening `cmd`!
        let mut eng_slot_offsets: Vec<Option<u64>> = vec![None; self.layers.len()];
        if let Some(ref mut eh) = state.engram_hash {
            let toks =
                input_ids.ok_or_else(|| anyhow::anyhow!("stage with Engram requires input_ids"))?;
            ensure!(toks.len() == seq_len);
            let hashes = eh.hash_tokens(toks, start_pos, None)?;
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
            let e_hd = cfg.engram_head_dim;
            let mut cursor_u16 = 0usize;
            for (li, lw) in self.layers.iter().enumerate() {
                if let Some(ref eng) = lw.engram {
                    let h_slice = hashes[eng.layer_hash_index].as_slice();
                    let total_elems = h_slice.len() * e_hd;
                    let mut rows_u16 = vec![0u16; total_elems];
                    match &eng.table {
                        Dsv41EngramTable::Disk {
                            store,
                            store_layer_idx,
                            ..
                        } => {
                            let mut tmp = vec![bf16::ZERO; total_elems];
                            store.fetch_rows_bf16(*store_layer_idx, h_slice, &mut tmp)?;
                            for (dst, &src) in rows_u16.iter_mut().zip(&tmp) {
                                *dst = src.to_bits();
                            }
                        }
                        Dsv41EngramTable::InMemory {
                            data,
                            num_rows,
                            head_dim,
                        } => {
                            for (i, &r) in h_slice.iter().enumerate() {
                                let row = usize::try_from(r)?;
                                ensure!(
                                    row < *num_rows,
                                    "synthetic engram row {row} >= {num_rows}"
                                );
                                rows_u16[i * *head_dim..(i + 1) * *head_dim]
                                    .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                            }
                        }
                    }
                    let byte_off = cursor_u16 * size_of::<u16>();
                    let src_b = u16_slice_as_bytes(&rows_u16);
                    state.scratch.eng_in.as_bytes_mut()[byte_off..byte_off + src_b.len()]
                        .copy_from_slice(src_b);
                    eng_slot_offsets[li] = Some(byte_off as u64);
                    cursor_u16 += total_elems;
                }
            }
            // Overlap the NEXT prefill chunk's disk Engram reads with THIS chunk's GPU execution!
            if let Some(next_toks) = next_engram_prefetch
                && !next_toks.is_empty()
            {
                let next_start = start_pos + seq_len;
                for lw in &self.layers {
                    if let Some(ref eng) = lw.engram
                        && let Dsv41EngramTable::Disk { store, .. } = &eng.table
                    {
                        let _ =
                            store.prefetch_for_tokens(lw.layer_id, eh, next_toks, next_start, None);
                    }
                }
            }
        }

        let n_local = self.layers.len();
        let mut win_undo_slots: Vec<Vec<usize>> = if capture.record_rollback_snapshot {
            vec![Vec::with_capacity(seq_len); n_local]
        } else {
            Vec::new()
        };

        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let mut dspark_taps_captured = false;
        let mut dflash_taps: Vec<Vec<f32>> = vec![Vec::new(); capture.dflash_tap_layers.len()];

        // -------------------------------------------------------------------
        // Begin SINGLE batched MetalCmdEncoder for the forward pass!
        // Uses `MTLDispatchTypeConcurrent` with explicit `memory_barrier()` on
        // RAW hazards (set `SIPHON_METAL_SERIAL=1` to force serial encoding).
        // -------------------------------------------------------------------
        let use_serial = std::env::var_os("SIPHON_METAL_SERIAL").is_some();
        let prof_mode = MetalProfileMode::from_env();
        let mut prof = MetalPhaseProfiler::new(prof_mode, use_serial);
        let begin_encoder = || -> Result<crate::metal::device::MetalCmdEncoder> {
            if use_serial {
                dev.begin_cmd()
            } else {
                dev.begin_cmd_concurrent()
            }
        };
        let mut cmd = begin_encoder()?;

        if is_first {
            let embed = self.embed.as_ref().expect("validated");
            embed.encode_gather_expand(
                kernels,
                &mut cmd,
                seq_len,
                &state.scratch.tok_ids,
                &state.scratch.x_in,
                &state.scratch.h,
                hc,
                d,
            );
            kernels
                .glue
                .init_pre_mix_f32(&mut cmd, (&state.scratch.pre_mix, 0), seq_len, hc);
        }
        kernels
            .glue
            .fill_pos_ids_u32(&mut cmd, (&state.scratch.pos_ids, 0), start_pos, seq_len);
        prof.mark(dev, &mut cmd, "0_embed_init")?;
        cmd.memory_barrier();

        let mut active_kv_source_local: Option<usize> = None;
        let mut cand_all_valid = true;
        let mut cand_num_blocks = 0usize;

        let batched_wrapped_ok = seq_len <= win || direct_nvfp4_ok;
        let ring_wrapped_small = seq_len > 1 && batched_wrapped_ok && (start_pos + seq_len) > win;
        let ring_wrapped_large = seq_len > win && !direct_nvfp4_ok;
        let can_fuse_mhc_hc4 = hc == 4 && d.is_multiple_of(4);
        let mut prev_fused_attn_pre = false;
        let mut final_norm_fused = false;

        for li in 0..n_local {
            let lw = &self.layers[li];
            let layer_id = lw.layer_id;
            let ratio = cfg.compress_ratio(layer_id);
            let is_kv_src = cfg.is_kv_source(layer_id);
            let is_idx_src = cfg.is_index_source(layer_id);
            if is_kv_src {
                active_kv_source_local = Some(li);
            }
            let (cos_buf, sin_buf) = if ratio > 0 {
                (&comp_rope_guard.cos, &comp_rope_guard.sin)
            } else {
                (&swa_rope_guard.cos, &swa_rope_guard.sin)
            };

            // 1. Engram injection (using pre-fetched rows in `scratch.eng_in`).
            if let Some(ref eng) = lw.engram {
                let eng_off = eng_slot_offsets[li].expect("engram slot populated");
                kernels.dispatch_linear(
                    &mut cmd,
                    &eng.wk,
                    (&state.scratch.eng_in, eng_off),
                    (&state.scratch.eng_key, 0),
                    seq_len,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &eng.wv,
                    (&state.scratch.eng_in, eng_off),
                    (&state.scratch.eng_val, 0),
                    seq_len,
                )?;
                cmd.memory_barrier();
                kernels.dispatch_gated_stream_inject(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (&state.scratch.eng_key, 0),
                    (&state.scratch.eng_val, 0),
                    eng.qk_weight.as_binding(),
                    (&state.scratch.h_alt, 0),
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                    1.0e-6,
                );
                cmd.memory_barrier();
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&state.scratch.h_alt, 0),
                    (&state.scratch.h, 0),
                    seq_len * hc * d * size_of::<u16>(),
                );
                prof.mark(dev, &mut cmd, "0b_engram")?;
                cmd.memory_barrier();
            }

            // Optional host DFlash-2 tap capture.
            if let Some(slot) = capture
                .dflash_tap_layers
                .iter()
                .position(|&id| id == layer_id)
            {
                cmd.commit_and_wait()?;
                let h_u16 = &state.scratch.h.as_u16()[..seq_len * hc * d];
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h_u16[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += bf16_bits_to_f32(sv) * inv_hc;
                        }
                    }
                }
                dflash_taps[slot] = mean_h;
                cmd = begin_encoder()?;
            }

            // Optional DSpark target hidden tap scatter on GPU (runs concurrently with Wave 2A).
            if capture.capture_dspark_hidden
                && let Some(target_idx) = cfg
                    .dspark_target_layer_ids
                    .iter()
                    .position(|&id| id == layer_id)
            {
                dspark_taps_captured = true;
                kernels.glue.stream_mean_scatter_bf16(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (&state.scratch.dspark_taps, 0),
                    seq_len,
                    hc,
                    d,
                    n_dspark_targets,
                    target_idx,
                );
            }

            // 2. Pre-Attention: when the previous layer fused `mhc_post_ffn + mhc_pre_rmsnorm(attn)`,
            //    `x_in` is ALREADY ready! Overlap `hc_attn` proj directly with `wq_a || wkv || comp`,
            //    removing Wave 2A's entire barrier and hiding `hc_attn` Sinkhorn in Wave 2C.
            let mut deferred_attn_sinkhorn = false;
            if prev_fused_attn_pre {
                kernels.encode_hc_proj(
                    &mut cmd,
                    &self.ones_hc_dim,
                    &state.scratch.h,
                    &lw.hc_attn,
                    &state.scratch.h_normed,
                    &state.scratch.mixes_bf16,
                    &state.scratch.mixes_f32,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                prof.mark(dev, &mut cmd, "1a1_mhc_attn_proj_rms")?;
                deferred_attn_sinkhorn = true;
            } else {
                // Wave 2A: mhc_attn proj || mhc_pre_rmsnorm(attn) (both read `h` only).
                kernels.encode_hc_proj(
                    &mut cmd,
                    &self.ones_hc_dim,
                    &state.scratch.h,
                    &lw.hc_attn,
                    &state.scratch.h_normed,
                    &state.scratch.mixes_bf16,
                    &state.scratch.mixes_f32,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                prof.mark(dev, &mut cmd, "1a1_mhc_attn_proj_rms")?;
                let cur_pre_mix = if li == 0 {
                    &state.scratch.pre_mix
                } else {
                    &state.scratch.ffn_pre
                };
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (cur_pre_mix, 0),
                    lw.attn_norm.as_binding(),
                    (&state.scratch.pre_collapsed, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "1a2_mhc_pre_rmsnorm")?;
                cmd.memory_barrier();

                // Wave 2B: mhc_attn sinkhorn || wq_a || wkv || compressor wkv/wgate!
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_attn,
                    &state.scratch.mixes_f32,
                    &state.scratch.attn_pre,
                    &state.scratch.attn_post,
                    &state.scratch.attn_comb,
                    seq_len,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
            }
            kernels.dispatch_linear(
                &mut cmd,
                &lw.attn.wq_a,
                (&state.scratch.x_in, 0),
                (&state.scratch.qr_raw, 0),
                seq_len,
            )?;
            prof.mark(dev, &mut cmd, "1b_sinkhorn_and_wq_a")?;
            kernels.dispatch_linear(
                &mut cmd,
                &lw.attn.wkv,
                (&state.scratch.x_in, 0),
                (&state.scratch.wkv_raw, 0),
                seq_len,
            )?;
            let mut n_new_latents = 0usize;
            let mut use_pos_ids_for_cpos = false;
            if ratio > 0 && is_kv_src {
                let comp = lw.attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &comp.wkv,
                    (&state.scratch.x_in, 0),
                    (&state.scratch.comp_raw, 0),
                    seq_len,
                )?;
                if ratio > 1 {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    kernels.dispatch_linear(
                        &mut cmd,
                        wgate,
                        (&state.scratch.x_in, 0),
                        (&state.scratch.comp_sc_all, 0),
                        seq_len,
                    )?;
                }
            }
            prof.mark(dev, &mut cmd, "1c_wkv_and_comp_proj")?;
            cmd.memory_barrier();

            // Wave 2C: q_norm || fused (kv_norm + RoPE(wkv) + SWA NVFP4 quant/write) || compressor
            //          norm/pool || deferred `hc_attn` Sinkhorn!
            let use_swa_nvfp4 = kv_nvfp4 && ratio > 0;
            let fused_wkv_swa = use_swa_nvfp4 && hd == 512 && !ring_wrapped_large;
            if deferred_attn_sinkhorn {
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_attn,
                    &state.scratch.mixes_f32,
                    &state.scratch.attn_pre,
                    &state.scratch.attn_post,
                    &state.scratch.attn_comb,
                    seq_len,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
            }
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&state.scratch.qr_raw, 0),
                lw.attn.q_norm.as_binding(),
                (&state.scratch.qr, 0),
                cfg.rms_norm_eps,
                qr_dim,
                seq_len,
            );
            if fused_wkv_swa {
                kernels.macro_fused.wkv_norm_rope_swa_nvfp4_hd512(
                    &mut cmd,
                    (&state.scratch.wkv_raw, 0),
                    lw.attn.kv_norm.as_binding(),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    (&state.layers[li].window_kv_q, 0),
                    (&state.layers[li].window_kv_s, 0),
                    (&state.win_undo_q[li], 0),
                    (&state.win_undo_s[li], 0),
                    (&state.scratch.kv_cat_q, 0),
                    (&state.scratch.kv_cat_s, 0),
                    seq_len,
                    hd,
                    rope_dim,
                    start_pos,
                    win,
                    !ring_wrapped_small,
                    !ring_wrapped_small && capture.record_rollback_snapshot,
                    ring_wrapped_small,
                    0,
                    cfg.rms_norm_eps,
                );
            } else {
                kernels.dispatch_rmsnorm(
                    &mut cmd,
                    (&state.scratch.wkv_raw, 0),
                    lw.attn.kv_norm.as_binding(),
                    (&state.scratch.wkv_normed, 0),
                    cfg.rms_norm_eps,
                    hd,
                    seq_len,
                );
            }
            if ratio > 0 && is_kv_src {
                let comp = lw.attn.compressor.as_ref().expect("checked");
                if ratio == 1 {
                    kernels.dispatch_rmsnorm(
                        &mut cmd,
                        (&state.scratch.comp_raw, 0),
                        comp.norm_bf16.as_binding(),
                        (&state.scratch.comp_normed, 0),
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    );
                    n_new_latents = seq_len;
                    use_pos_ids_for_cpos = true;
                } else {
                    ensure!(
                        hd <= 1024,
                        "Metal dsv41_comp_pool_rmsnorm requires head_dim <= 1024 (got {hd})"
                    );
                    let comp_kv_state =
                        state.layers[li].comp_kv_state_gpu.as_ref().ok_or_else(|| {
                            anyhow::anyhow!(
                                "r>1 kv source layer {layer_id} missing comp_kv_state_gpu"
                            )
                        })?;
                    let comp_score_state = state.layers[li]
                        .comp_score_state_gpu
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "r>1 kv source layer {layer_id} missing comp_score_state_gpu"
                            )
                        })?;
                    let undo_kv = state.comp_kv_undo[li].as_ref().ok_or_else(|| {
                        anyhow::anyhow!("r>1 kv source layer {layer_id} missing comp_kv_undo")
                    })?;
                    let undo_sc = state.comp_score_undo[li].as_ref().ok_or_else(|| {
                        anyhow::anyhow!("r>1 kv source layer {layer_id} missing comp_score_undo")
                    })?;
                    kernels.glue.comp_pool_rmsnorm(
                        &mut cmd,
                        (&state.scratch.comp_raw, 0),
                        (&state.scratch.comp_sc_all, 0),
                        (comp_kv_state, 0),
                        (comp_score_state, 0),
                        comp.norm_f32_gpu.as_binding(),
                        (&state.scratch.comp_normed, 0),
                        (&state.scratch.cpos, 0),
                        (undo_kv, 0),
                        (undo_sc, 0),
                        seq_len,
                        hd,
                        start_pos,
                        ratio,
                        cfg.rms_norm_eps,
                        capture.record_rollback_snapshot,
                    );
                    n_new_latents = (start_pos + seq_len) / ratio - start_pos / ratio;
                }
            }
            prof.mark(dev, &mut cmd, "1d_qkv_comp_norm")?;
            cmd.memory_barrier();

            // Wave 2D: wq_b (with fused RoPE(q) epilogue for m < 192!) || optional RoPE(wkv_normed).
            let fused_wq_b_rope = match &lw.attn.wq_b {
                super::weights::MetalLinearWeight::Fp8B32Ue8m0 {
                    weight,
                    scale: w_sc,
                    out_dim,
                    in_dim,
                    s_stride,
                } => kernels.fp8_fast.try_gemm_2r_bf16_rope(
                    &mut cmd,
                    (&state.scratch.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&state.scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    seq_len,
                    *out_dim,
                    *in_dim,
                    *s_stride,
                    hd,
                    rope_dim,
                ),
                super::weights::MetalLinearWeight::Nvfp4 {
                    weight,
                    scale: w_sc,
                    gs2,
                    out_dim,
                    in_dim,
                } => kernels.nvfp4_fast.try_gemm_4r_bf16_rope(
                    &mut cmd,
                    (&state.scratch.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&state.scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    seq_len,
                    *out_dim,
                    *in_dim,
                    *gs2,
                    hd,
                    rope_dim,
                ),
                super::weights::MetalLinearWeight::Bf16 { .. } => false,
            };
            if !fused_wq_b_rope {
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wq_b,
                    (&state.scratch.qr, 0),
                    (&state.scratch.q, 0),
                    seq_len,
                )?;
            }
            prof.mark(dev, &mut cmd, "2a_wq_b")?;
            if !fused_wkv_swa {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&state.scratch.wkv_normed, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    seq_len,
                    1,
                    hd,
                    rope_dim,
                    false,
                );
                prof.mark(dev, &mut cmd, "2b_rope_wkv")?;
            }
            if !fused_wq_b_rope || !fused_wkv_swa {
                cmd.memory_barrier();
            }

            // Wave 2E: standalone RoPE(q) only when `wq_b` did not fuse RoPE (prefill m >= 192 or non-FP8).
            if !fused_wq_b_rope {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&state.scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    seq_len,
                    nh,
                    hd,
                    rope_dim,
                    false,
                );
                prof.mark(dev, &mut cmd, "2c_rope_q")?;
            }

            let row_bytes = (hd * size_of::<u16>()) as u64;
            if capture.record_rollback_snapshot {
                for t in 0..seq_len {
                    win_undo_slots[li].push((start_pos + t) % win);
                }
            }

            // 4. Indexer + Compressed KV append (when `compress_ratio > 0`).
            if ratio > 0 {
                let kv_src_local = active_kv_source_local.ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id} has compress_ratio={ratio} without KV source")
                })?;

                // Indexer runs BEFORE RoPE mutates `scratch.comp_normed`.
                if is_idx_src {
                    let indexer = lw.attn.indexer.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("index source layer {layer_id} missing indexer")
                    })?;
                    let idx_hd = cfg.index_head_dim;
                    let idx_nh = cfg.index_n_heads;
                    let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
                    let uses_cands = cfg
                        .candidate_source_layer_id
                        .is_some_and(|src| src < layer_id);

                    if indexer.owns_k && n_new_latents > 0 {
                        let wk = indexer.wk.as_ref().expect("indexer owns wk");
                        let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                        let cpos_buf = if use_pos_ids_for_cpos {
                            &state.scratch.pos_ids
                        } else {
                            &state.scratch.cpos
                        };
                        kernels.dispatch_linear(
                            &mut cmd,
                            wk,
                            (&state.scratch.comp_normed, 0),
                            (&state.scratch.idx_k_raw, 0),
                            n_new_latents,
                        )?;
                        cmd.memory_barrier();
                        kernels.dispatch_rmsnorm(
                            &mut cmd,
                            (&state.scratch.idx_k_raw, 0),
                            kn.as_binding(),
                            (&state.scratch.idx_k_normed, 0),
                            cfg.rms_norm_eps,
                            idx_hd,
                            n_new_latents,
                        );
                        cmd.memory_barrier();
                        kernels.dispatch_rope_partial(
                            &mut cmd,
                            (&state.scratch.idx_k_normed, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (cpos_buf, 0),
                            n_new_latents,
                            1,
                            idx_hd,
                            rope_dim,
                            false,
                        );
                        cmd.memory_barrier();
                        let old_len = state.layers[kv_src_local].index_k_len;
                        if state.layers[kv_src_local].index_k_i8 {
                            kernels.fast.quant_index_k_bf16_to_i8(
                                &mut cmd,
                                (&state.scratch.idx_k_normed, 0),
                                (&state.layers[kv_src_local].index_k, 0),
                                (&state.layers[kv_src_local].index_k_s, 0),
                                n_new_latents,
                                0,
                                old_len,
                            );
                        } else {
                            let ik_row_bytes = (idx_hd * size_of::<u16>()) as u64;
                            kernels.fused.copy_bytes_u32(
                                &mut cmd,
                                (&state.scratch.idx_k_normed, 0),
                                (
                                    &state.layers[kv_src_local].index_k,
                                    old_len as u64 * ik_row_bytes,
                                ),
                                n_new_latents * ik_row_bytes as usize,
                            );
                        }
                        cmd.memory_barrier();
                        state.layers[kv_src_local].index_k_len = old_len + n_new_latents;
                        prof.mark(dev, &mut cmd, "3a1_idx_wk_norm_rope")?;
                    }

                    let comp_len_max = state.layers[kv_src_local].index_k_len;
                    if comp_len_max == 0 {
                        kernels.glue.fill_i32(
                            &mut cmd,
                            (&state.scratch.active_topk, 0),
                            seq_len * cfg.index_topk,
                            -1,
                        );
                        if is_cand_src {
                            cand_all_valid = true;
                            cand_num_blocks = 0;
                        }
                    } else {
                        ensure!(
                            cfg.index_topk <= 512,
                            "Metal laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                            cfg.index_topk
                        );
                        kernels.dispatch_linear(
                            &mut cmd,
                            &indexer.wq_b,
                            (&state.scratch.qr, 0),
                            (&state.scratch.idx_q, 0),
                            seq_len,
                        )?;
                        let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                        let mut weights_proj_bf16_need_scale = false;
                        if let MetalLinearWeight::Bf16 {
                            data,
                            out_dim,
                            in_dim,
                        } = &indexer.weights_proj
                        {
                            kernels.fused.bf16_gemm_f32_scale(
                                &mut cmd,
                                (&state.scratch.x_in, 0),
                                data.as_binding(),
                                (&state.scratch.idx_w_f32, 0),
                                seq_len,
                                *out_dim,
                                *in_dim,
                                iw_scale,
                            );
                        } else {
                            kernels.dispatch_linear(
                                &mut cmd,
                                &indexer.weights_proj,
                                (&state.scratch.x_in, 0),
                                (&state.scratch.idx_w_bf16, 0),
                                seq_len,
                            )?;
                            weights_proj_bf16_need_scale = true;
                        }
                        cmd.memory_barrier();
                        kernels.dispatch_rope_partial(
                            &mut cmd,
                            (&state.scratch.idx_q, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (&state.scratch.pos_ids, 0),
                            seq_len,
                            idx_nh,
                            idx_hd,
                            rope_dim,
                            false,
                        );
                        if weights_proj_bf16_need_scale {
                            kernels.glue.bf16_to_f32_scale(
                                &mut cmd,
                                (&state.scratch.idx_w_bf16, 0),
                                (&state.scratch.idx_w_f32, 0),
                                seq_len * idx_nh,
                                iw_scale,
                            );
                        }
                        cmd.memory_barrier();
                        prof.mark(dev, &mut cmd, "3a2_idx_wqb_wproj_rope")?;

                        // Candidate block selection / filtering.
                        let cand_bs = cfg.candidate_block_size;
                        let cand_topk = cfg.candidate_topk_blocks;
                        let need_cand_src_blocks = is_cand_src
                            && cand_bs > 0
                            && cand_topk > 0
                            && comp_len_max.div_ceil(cand_bs) > cand_topk;
                        let need_cand_mask_filter = uses_cands && !cand_all_valid;
                        let use_dosa = !need_cand_src_blocks
                            && !need_cand_mask_filter
                            && dosa_kernels.is_some()
                            && dosa_cfg.should_use(seq_len, comp_len_max, cfg.index_topk);

                        if use_dosa {
                            if is_cand_src {
                                if cand_bs == 0 || cand_topk == 0 {
                                    cand_all_valid = false;
                                    cand_num_blocks = 0;
                                } else {
                                    cand_all_valid = true;
                                    cand_num_blocks = comp_len_max.div_ceil(cand_bs);
                                }
                            }
                            let dk = dosa_kernels.as_ref().expect("checked is_some");
                            if state.layers[kv_src_local].index_k_i8 {
                                dk.dispatch_dsv41_i8(
                                    &mut cmd,
                                    &state.scratch.dosa,
                                    (&state.scratch.idx_q, 0),
                                    (&state.layers[kv_src_local].index_k, 0),
                                    (&state.layers[kv_src_local].index_k_s, 0),
                                    (&state.scratch.idx_w_f32, 0),
                                    (&state.scratch.active_topk, 0),
                                    seq_len,
                                    idx_nh,
                                    comp_len_max,
                                    start_pos,
                                    ratio,
                                    cfg.index_topk,
                                    &dosa_cfg,
                                );
                            } else {
                                dk.dispatch_dsv41_bf16(
                                    &mut cmd,
                                    &state.scratch.dosa,
                                    (&state.scratch.idx_q, 0),
                                    (&state.layers[kv_src_local].index_k, 0),
                                    (&state.scratch.idx_w_f32, 0),
                                    (&state.scratch.active_topk, 0),
                                    seq_len,
                                    idx_nh,
                                    idx_hd,
                                    comp_len_max,
                                    start_pos,
                                    ratio,
                                    cfg.index_topk,
                                    &dosa_cfg,
                                );
                            }
                            prof.mark(dev, &mut cmd, "3a3_idx_dosa_topk")?;
                        } else {
                            if state.layers[kv_src_local].index_k_i8 {
                                kernels.fast.indexer_score_hd128_i8(
                                    &mut cmd,
                                    (&state.scratch.idx_q, 0),
                                    (&state.layers[kv_src_local].index_k, 0),
                                    (&state.layers[kv_src_local].index_k_s, 0),
                                    (&state.scratch.idx_w_f32, 0),
                                    (&state.scratch.scores, 0),
                                    seq_len,
                                    idx_nh,
                                    comp_len_max,
                                );
                            } else {
                                kernels.dispatch_indexer_score(
                                    &mut cmd,
                                    (&state.scratch.idx_q, 0),
                                    (&state.layers[kv_src_local].index_k, 0),
                                    (&state.scratch.idx_w_f32, 0),
                                    (&state.scratch.scores, 0),
                                    seq_len,
                                    idx_nh,
                                    idx_hd,
                                    comp_len_max,
                                );
                            }
                            prof.mark(dev, &mut cmd, "3a3_idx_score")?;
                            cmd.memory_barrier();
                            if seq_len > 1 {
                                kernels.glue.indexer_causal_mask_f32(
                                    &mut cmd,
                                    (&state.scratch.scores, 0),
                                    seq_len,
                                    comp_len_max,
                                    start_pos,
                                    ratio,
                                );
                                cmd.memory_barrier();
                            }

                            if is_cand_src {
                                if cand_bs == 0 || cand_topk == 0 {
                                    cand_all_valid = false;
                                    cand_num_blocks = 0;
                                } else {
                                    let n_blocks = comp_len_max.div_ceil(cand_bs);
                                    if n_blocks <= cand_topk {
                                        cand_all_valid = true;
                                        cand_num_blocks = n_blocks;
                                    } else {
                                        kernels.glue.block_max_scores_f32(
                                            &mut cmd,
                                            (&state.scratch.scores, 0),
                                            (&state.scratch.cand_block_scores, 0),
                                            seq_len,
                                            comp_len_max,
                                            n_blocks,
                                            cand_bs,
                                            start_pos,
                                            ratio,
                                        );
                                        cmd.memory_barrier();
                                        if cand_topk <= 512 {
                                            kernels.dispatch_topk_f32_i32(
                                                &mut cmd,
                                                (&state.scratch.cand_block_scores, 0),
                                                (&state.scratch.cand_topk_blocks, 0),
                                                seq_len,
                                                n_blocks,
                                                n_blocks,
                                                cand_topk,
                                                0,
                                            );
                                        } else {
                                            cmd.commit_and_wait()?;
                                            let bscores = &state.scratch.cand_block_scores.as_f32()
                                                [..seq_len * n_blocks];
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
                                                    picked[t * cand_topk + k] = i32::try_from(b)
                                                        .expect("block index fits i32");
                                                }
                                            }
                                            let pb = i32_slice_as_bytes(&picked);
                                            state.scratch.cand_topk_blocks.as_bytes_mut()
                                                [..pb.len()]
                                                .copy_from_slice(pb);
                                            cmd = begin_encoder()?;
                                        }
                                        kernels.glue.zero_u8(
                                            &mut cmd,
                                            (&state.scratch.cand_mask, 0),
                                            seq_len * n_blocks,
                                        );
                                        cmd.memory_barrier();
                                        kernels.glue.mark_selected_blocks_u8(
                                            &mut cmd,
                                            (&state.scratch.cand_topk_blocks, 0),
                                            (&state.scratch.cand_mask, 0),
                                            seq_len,
                                            cand_topk,
                                            n_blocks,
                                        );
                                        cmd.memory_barrier();
                                        cand_all_valid = false;
                                        cand_num_blocks = n_blocks;
                                    }
                                }
                            } else if uses_cands && !cand_all_valid {
                                if cand_num_blocks == 0 || cand_bs == 0 {
                                    kernels.glue.fill_i32(
                                        &mut cmd,
                                        (&state.scratch.active_topk, 0),
                                        seq_len * cfg.index_topk,
                                        -1,
                                    );
                                } else {
                                    kernels.glue.apply_block_mask_f32(
                                        &mut cmd,
                                        (&state.scratch.scores, 0),
                                        (&state.scratch.cand_mask, 0),
                                        seq_len,
                                        comp_len_max,
                                        cand_bs,
                                        cand_num_blocks,
                                    );
                                    cmd.memory_barrier();
                                }
                            }

                            if !(uses_cands
                                && !cand_all_valid
                                && (cand_num_blocks == 0 || cand_bs == 0))
                            {
                                kernels.dispatch_topk_f32_i32(
                                    &mut cmd,
                                    (&state.scratch.scores, 0),
                                    (&state.scratch.active_topk, 0),
                                    seq_len,
                                    comp_len_max,
                                    comp_len_max,
                                    cfg.index_topk,
                                    0,
                                );
                                prof.mark(dev, &mut cmd, "3a4_idx_topk")?;
                            }
                        }
                    }
                }

                // RoPE + append new compressed latents into BF16 or block-16 NVFP4 KV cache.
                if n_new_latents > 0 {
                    let cpos_buf = if use_pos_ids_for_cpos {
                        &state.scratch.pos_ids
                    } else {
                        &state.scratch.cpos
                    };
                    kernels.dispatch_rope_partial(
                        &mut cmd,
                        (&state.scratch.comp_normed, 0),
                        (cos_buf, 0),
                        (sin_buf, 0),
                        (cpos_buf, 0),
                        n_new_latents,
                        1,
                        hd,
                        rope_dim,
                        false,
                    );
                    cmd.memory_barrier();
                    let old_len = state.layers[kv_src_local].compress_len;
                    if kv_nvfp4 {
                        let half_d = (hd / 2) as u64;
                        let n_blk = (hd / 16) as u64;
                        kernels.dispatch_quant_pack_nvfp4_b16_bf16(
                            &mut cmd,
                            (&state.scratch.comp_normed, 0),
                            (
                                &state.layers[kv_src_local].compress_kv_q,
                                old_len as u64 * half_d,
                            ),
                            (
                                &state.layers[kv_src_local].compress_kv_s,
                                old_len as u64 * n_blk,
                            ),
                            n_new_latents,
                            hd,
                        );
                    } else {
                        kernels.fused.copy_bytes_u32(
                            &mut cmd,
                            (&state.scratch.comp_normed, 0),
                            (
                                &state.layers[kv_src_local].compress_kv,
                                old_len as u64 * row_bytes,
                            ),
                            n_new_latents * row_bytes as usize,
                        );
                    }
                    state.layers[kv_src_local].compress_len = old_len + n_new_latents;
                    prof.mark(dev, &mut cmd, "3a5_comp_kv_rope_quant")?;
                }
            }

            // 5. Fused SWA Ring Update + Sparse Shared-KV Attention (`BF16` or cached `NVFP4`).
            // Note: `wq_b+RoPE(q)` or standalone `RoPE(q)` is in flight and synchronized by the
            // barrier right before attention!
            let mut deferred_wrapped_swa_commit = false;
            let mut attn_fused_inv_rope = false;
            if ring_wrapped_large {
                cmd.memory_barrier();
                if use_swa_nvfp4 {
                    kernels.fused.copy_bytes_u32(
                        &mut cmd,
                        (&state.layers[li].window_kv_q, 0),
                        (&state.scratch.win_step_q, 0),
                        win * (hd / 2),
                    );
                    kernels.fused.copy_bytes_u32(
                        &mut cmd,
                        (&state.layers[li].window_kv_s, 0),
                        (&state.scratch.win_step_s, 0),
                        win * (hd / 16),
                    );
                    cmd.memory_barrier();
                    kernels.fused.swa_quant_write_undo_nvfp4(
                        &mut cmd,
                        (&state.scratch.wkv_normed, 0),
                        (&state.layers[li].window_kv_q, 0),
                        (&state.layers[li].window_kv_s, 0),
                        (&state.win_undo_q[li], 0),
                        (&state.win_undo_s[li], 0),
                        (&state.scratch.kv_cat_q, 0),
                        (&state.scratch.kv_cat_s, 0),
                        start_pos,
                        seq_len,
                        win,
                        hd,
                        capture.record_rollback_snapshot,
                        0,
                        false,
                    );
                } else {
                    kernels.fused.copy_bytes_u32(
                        &mut cmd,
                        (&state.layers[li].window_kv, 0),
                        (&state.scratch.win_step, 0),
                        win * row_bytes as usize,
                    );
                    cmd.memory_barrier();
                    kernels.fused.swa_ring_write_undo_bf16(
                        &mut cmd,
                        (&state.scratch.wkv_normed, 0),
                        (&state.layers[li].window_kv, 0),
                        (&state.win_undo[li], 0),
                        (&state.scratch.kv_cat, 0),
                        start_pos,
                        seq_len,
                        win,
                        hd,
                        capture.record_rollback_snapshot,
                        0,
                        false,
                    );
                }
                cmd.memory_barrier();
                for t in 0..seq_len {
                    let pos = start_pos + t;
                    let slot = pos % win;
                    let valid = (pos + 1).min(win);
                    let q_t_off = (t * nh * hd * size_of::<u16>()) as u64;
                    let o_t_off = (t * nh * hd * size_of::<u16>()) as u64;

                    if ratio == 0 {
                        kernels.fused.copy_bytes_u32(
                            &mut cmd,
                            (&state.scratch.wkv_normed, t as u64 * row_bytes),
                            (&state.scratch.win_step, slot as u64 * row_bytes),
                            row_bytes as usize,
                        );
                        kernels.glue.fill_dense_kv_idxs(
                            &mut cmd,
                            (&state.scratch.topk_idxs, 0),
                            1,
                            valid.max(1),
                            valid,
                            false,
                        );
                        cmd.memory_barrier();
                        kernels.dispatch_sparse_kv_attn_sink(
                            &mut cmd,
                            (&state.scratch.q, q_t_off),
                            (&state.scratch.win_step, 0),
                            (&state.scratch.topk_idxs, 0),
                            lw.attn.attn_sink.as_binding(),
                            (&state.scratch.attn_o, o_t_off),
                            1,
                            nh,
                            hd,
                            valid,
                            valid.max(1),
                            scale,
                        );
                        cmd.memory_barrier();
                    } else {
                        let kv_src_local = active_kv_source_local.expect("kv source active");
                        let comp_len = state.layers[kv_src_local].compress_len;
                        let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                        let kv_len_t = valid + n_comp_slots;
                        let topk_t_off = (t * cfg.index_topk * size_of::<i32>()) as u64;
                        kernels.glue.build_swa_plus_topk_idxs_i32(
                            &mut cmd,
                            (&state.scratch.active_topk, topk_t_off),
                            (&state.scratch.topk_idxs, 0),
                            1,
                            valid.saturating_sub(1),
                            valid.max(1),
                            valid,
                            n_comp_slots,
                            comp_len,
                        );
                        if kv_nvfp4 {
                            kernels.fused.swa_quant_write_undo_nvfp4(
                                &mut cmd,
                                (&state.scratch.wkv_normed, t as u64 * row_bytes),
                                (&state.scratch.win_step_q, 0),
                                (&state.scratch.win_step_s, 0),
                                (&state.win_undo_q[li], 0),
                                (&state.win_undo_s[li], 0),
                                (&state.scratch.kv_cat_q, 0),
                                (&state.scratch.kv_cat_s, 0),
                                pos,
                                1,
                                win,
                                hd,
                                false,
                                0,
                                false,
                            );
                            cmd.memory_barrier();
                            if n_comp_slots == 0 {
                                kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                                    &mut cmd,
                                    (&state.scratch.q, q_t_off),
                                    (&state.scratch.win_step_q, 0),
                                    (&state.scratch.win_step_s, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, o_t_off),
                                    1,
                                    nh,
                                    hd,
                                    valid,
                                    valid.max(1),
                                    scale,
                                );
                            } else {
                                kernels.fused.stage_swa_and_gather_nvfp4(
                                    &mut cmd,
                                    (&state.scratch.win_step_q, 0),
                                    (&state.scratch.win_step_s, 0),
                                    (&state.layers[kv_src_local].compress_kv_q, 0),
                                    (&state.layers[kv_src_local].compress_kv_s, 0),
                                    (&state.scratch.active_topk, topk_t_off),
                                    (&state.scratch.kv_cat_q, 0),
                                    (&state.scratch.kv_cat_s, 0),
                                    valid,
                                    n_comp_slots,
                                    valid,
                                    hd,
                                    comp_len,
                                );
                                cmd.memory_barrier();
                                kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                                    &mut cmd,
                                    (&state.scratch.q, q_t_off),
                                    (&state.scratch.kv_cat_q, 0),
                                    (&state.scratch.kv_cat_s, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, o_t_off),
                                    1,
                                    nh,
                                    hd,
                                    kv_len_t,
                                    kv_len_t.max(1),
                                    scale,
                                );
                            }
                            cmd.memory_barrier();
                        } else {
                            kernels.fused.copy_bytes_u32(
                                &mut cmd,
                                (&state.scratch.wkv_normed, t as u64 * row_bytes),
                                (&state.scratch.win_step, slot as u64 * row_bytes),
                                row_bytes as usize,
                            );
                            cmd.memory_barrier();
                            if n_comp_slots == 0 {
                                kernels.dispatch_sparse_kv_attn_sink(
                                    &mut cmd,
                                    (&state.scratch.q, q_t_off),
                                    (&state.scratch.win_step, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, o_t_off),
                                    1,
                                    nh,
                                    hd,
                                    valid,
                                    valid.max(1),
                                    scale,
                                );
                            } else {
                                kernels.fused.stage_swa_and_gather_bf16(
                                    &mut cmd,
                                    (&state.scratch.win_step, 0),
                                    (&state.layers[kv_src_local].compress_kv, 0),
                                    (&state.scratch.active_topk, topk_t_off),
                                    (&state.scratch.kv_cat, 0),
                                    valid,
                                    n_comp_slots,
                                    valid,
                                    hd,
                                    comp_len,
                                );
                                cmd.memory_barrier();
                                kernels.dispatch_sparse_kv_attn_sink(
                                    &mut cmd,
                                    (&state.scratch.q, q_t_off),
                                    (&state.scratch.kv_cat, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, o_t_off),
                                    1,
                                    nh,
                                    hd,
                                    kv_len_t,
                                    kv_len_t.max(1),
                                    scale,
                                );
                            }
                            cmd.memory_barrier();
                        }
                    }
                }
            } else if ring_wrapped_small {
                let old_valid = start_pos.min(win);
                if ratio == 0 {
                    if old_valid > 0 {
                        kernels.fused.copy_bytes_u32(
                            &mut cmd,
                            (&state.layers[li].window_kv, 0),
                            (&state.scratch.kv_cat, 0),
                            old_valid * row_bytes as usize,
                        );
                        cmd.memory_barrier();
                    }
                    if seq_len > win {
                        // Copy all `seq_len` new rows into `kv_cat[old_valid..]` and commit ONLY
                        // the last `win` rows into `window_kv` so no two threads race on a slot.
                        kernels.fused.copy_bytes_u32(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.scratch.kv_cat, old_valid as u64 * row_bytes),
                            seq_len * row_bytes as usize,
                        );
                        let commit_off = seq_len - win;
                        kernels.fused.swa_ring_write_undo_bf16(
                            &mut cmd,
                            (&state.scratch.wkv_normed, commit_off as u64 * row_bytes),
                            (&state.layers[li].window_kv, 0),
                            (&state.win_undo[li], 0),
                            (&state.scratch.kv_cat, 0),
                            start_pos + commit_off,
                            win,
                            win,
                            hd,
                            false,
                            0,
                            false,
                        );
                    } else {
                        kernels.fused.swa_ring_write_undo_bf16(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.layers[li].window_kv, 0),
                            (&state.win_undo[li], 0),
                            (&state.scratch.kv_cat, 0),
                            start_pos,
                            seq_len,
                            win,
                            hd,
                            capture.record_rollback_snapshot,
                            old_valid,
                            true,
                        );
                    }
                    kernels.fused.build_swa_wrapped_plus_topk_idxs_i32(
                        &mut cmd,
                        (&state.scratch.active_topk, 0),
                        (&state.scratch.topk_idxs, 0),
                        seq_len,
                        start_pos,
                        win,
                        old_valid,
                        0,
                        0,
                    );
                    cmd.memory_barrier();
                    kernels.dispatch_sparse_kv_attn_sink(
                        &mut cmd,
                        (&state.scratch.q, 0),
                        (&state.scratch.kv_cat, 0),
                        (&state.scratch.topk_idxs, 0),
                        lw.attn.attn_sink.as_binding(),
                        (&state.scratch.attn_o, 0),
                        seq_len,
                        nh,
                        hd,
                        old_valid + seq_len,
                        win,
                        scale,
                    );
                    cmd.memory_barrier();
                } else {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    let comp_len = state.layers[kv_src_local].compress_len;
                    let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                    let total_comp_gather = seq_len * n_comp_slots;
                    let kv_len_s = old_valid + seq_len + total_comp_gather;
                    let max_k = win + n_comp_slots;

                    if kv_nvfp4 && hd == 512 {
                        if !fused_wkv_swa {
                            // Overlaps with `RoPE(q)` and indexer/comp_kv append!
                            kernels.dispatch_quant_pack_nvfp4_b16_bf16(
                                &mut cmd,
                                (&state.scratch.wkv_normed, 0),
                                (&state.scratch.kv_cat_q, 0),
                                (&state.scratch.kv_cat_s, 0),
                                seq_len,
                                hd,
                            );
                            prof.mark(dev, &mut cmd, "3b_swa_update")?;
                        }
                        cmd.memory_barrier();
                        let inv_rd = if rope_dim <= 64 { rope_dim } else { 0 };
                        kernels.fast.sparse_kv_attn_direct_nvfp4_hd512_rope(
                            &mut cmd,
                            (&state.scratch.q, 0),
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.scratch.kv_cat_q, 0),
                            (&state.scratch.kv_cat_s, 0),
                            (&state.layers[kv_src_local].compress_kv_q, 0),
                            (&state.layers[kv_src_local].compress_kv_s, 0),
                            (&state.scratch.active_topk, 0),
                            lw.attn.attn_sink.as_binding(),
                            (&state.scratch.attn_o, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (&state.scratch.pos_ids, 0),
                            seq_len,
                            nh,
                            start_pos,
                            win,
                            n_comp_slots,
                            comp_len,
                            true,
                            scale,
                            inv_rd,
                            seq_len,
                        );
                        attn_fused_inv_rope = inv_rd > 0;
                        prof.mark(dev, &mut cmd, "3c_sparse_attn")?;
                        cmd.memory_barrier();
                        deferred_wrapped_swa_commit = true;
                    } else if kv_nvfp4 {
                        cmd.memory_barrier();
                        kernels.fused.stage_swa_and_gather_nvfp4(
                            &mut cmd,
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.layers[kv_src_local].compress_kv_q, 0),
                            (&state.layers[kv_src_local].compress_kv_s, 0),
                            (&state.scratch.active_topk, 0),
                            (&state.scratch.kv_cat_q, 0),
                            (&state.scratch.kv_cat_s, 0),
                            old_valid,
                            total_comp_gather,
                            old_valid + seq_len,
                            hd,
                            comp_len,
                        );
                        kernels.fused.build_swa_wrapped_plus_topk_idxs_i32(
                            &mut cmd,
                            (&state.scratch.active_topk, 0),
                            (&state.scratch.topk_idxs, 0),
                            seq_len,
                            start_pos,
                            win,
                            old_valid,
                            n_comp_slots,
                            comp_len,
                        );
                        cmd.memory_barrier();
                        kernels.fused.swa_quant_write_undo_nvfp4(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.win_undo_q[li], 0),
                            (&state.win_undo_s[li], 0),
                            (&state.scratch.kv_cat_q, 0),
                            (&state.scratch.kv_cat_s, 0),
                            start_pos,
                            seq_len,
                            win,
                            hd,
                            capture.record_rollback_snapshot,
                            old_valid,
                            true,
                        );
                        cmd.memory_barrier();
                        kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                            &mut cmd,
                            (&state.scratch.q, 0),
                            (&state.scratch.kv_cat_q, 0),
                            (&state.scratch.kv_cat_s, 0),
                            (&state.scratch.topk_idxs, 0),
                            lw.attn.attn_sink.as_binding(),
                            (&state.scratch.attn_o, 0),
                            seq_len,
                            nh,
                            hd,
                            kv_len_s,
                            max_k,
                            scale,
                        );
                        cmd.memory_barrier();
                    } else {
                        cmd.memory_barrier();
                        kernels.fused.stage_swa_and_gather_bf16(
                            &mut cmd,
                            (&state.layers[li].window_kv, 0),
                            (&state.layers[kv_src_local].compress_kv, 0),
                            (&state.scratch.active_topk, 0),
                            (&state.scratch.kv_cat, 0),
                            old_valid,
                            total_comp_gather,
                            old_valid + seq_len,
                            hd,
                            comp_len,
                        );
                        kernels.fused.build_swa_wrapped_plus_topk_idxs_i32(
                            &mut cmd,
                            (&state.scratch.active_topk, 0),
                            (&state.scratch.topk_idxs, 0),
                            seq_len,
                            start_pos,
                            win,
                            old_valid,
                            n_comp_slots,
                            comp_len,
                        );
                        cmd.memory_barrier();
                        kernels.fused.swa_ring_write_undo_bf16(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.layers[li].window_kv, 0),
                            (&state.win_undo[li], 0),
                            (&state.scratch.kv_cat, 0),
                            start_pos,
                            seq_len,
                            win,
                            hd,
                            capture.record_rollback_snapshot,
                            old_valid,
                            true,
                        );
                        cmd.memory_barrier();
                        kernels.dispatch_sparse_kv_attn_sink(
                            &mut cmd,
                            (&state.scratch.q, 0),
                            (&state.scratch.kv_cat, 0),
                            (&state.scratch.topk_idxs, 0),
                            lw.attn.attn_sink.as_binding(),
                            (&state.scratch.attn_o, 0),
                            seq_len,
                            nh,
                            hd,
                            kv_len_s,
                            max_k,
                            scale,
                        );
                        cmd.memory_barrier();
                    }
                }
            } else {
                // Non-wrapped (`seq_len == 1` or `start_pos + seq_len <= win`).
                // Overlaps with `RoPE(q)` (Wave 2E) and indexer/comp_kv append!
                if !fused_wkv_swa {
                    if use_swa_nvfp4 {
                        kernels.fused.swa_quant_write_undo_nvfp4(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.win_undo_q[li], 0),
                            (&state.win_undo_s[li], 0),
                            (&state.scratch.kv_cat_q, 0),
                            (&state.scratch.kv_cat_s, 0),
                            start_pos,
                            seq_len,
                            win,
                            hd,
                            capture.record_rollback_snapshot,
                            0,
                            false,
                        );
                    } else {
                        kernels.fused.swa_ring_write_undo_bf16(
                            &mut cmd,
                            (&state.scratch.wkv_normed, 0),
                            (&state.layers[li].window_kv, 0),
                            (&state.win_undo[li], 0),
                            (&state.scratch.kv_cat, 0),
                            start_pos,
                            seq_len,
                            win,
                            hd,
                            capture.record_rollback_snapshot,
                            0,
                            false,
                        );
                    }
                }

                let win_valid_max = (start_pos + seq_len).min(win);
                if ratio == 0 {
                    let max_k = win_valid_max.max(1);
                    let base_valid = (start_pos + 1).min(win);
                    kernels.glue.fill_dense_kv_idxs(
                        &mut cmd,
                        (&state.scratch.topk_idxs, 0),
                        seq_len,
                        max_k,
                        base_valid,
                        seq_len > 1,
                    );
                    prof.mark(dev, &mut cmd, "3b_swa_update")?;
                    cmd.memory_barrier();
                    kernels.dispatch_sparse_kv_attn_sink(
                        &mut cmd,
                        (&state.scratch.q, 0),
                        (&state.layers[li].window_kv, 0),
                        (&state.scratch.topk_idxs, 0),
                        lw.attn.attn_sink.as_binding(),
                        (&state.scratch.attn_o, 0),
                        seq_len,
                        nh,
                        hd,
                        win_valid_max,
                        max_k,
                        scale,
                    );
                    prof.mark(dev, &mut cmd, "3c_sparse_attn")?;
                    cmd.memory_barrier();
                } else {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    let comp_len = state.layers[kv_src_local].compress_len;
                    let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                    let total_comp_gather = seq_len * n_comp_slots;
                    let kv_len_s = win_valid_max + total_comp_gather;
                    let max_k = (win_valid_max + n_comp_slots).max(1);

                    if kv_nvfp4 && hd == 512 {
                        if !fused_wkv_swa {
                            prof.mark(dev, &mut cmd, "3b_swa_update")?;
                        }
                        cmd.memory_barrier();
                        let inv_rd = if rope_dim <= 64 { rope_dim } else { 0 };
                        kernels.fast.sparse_kv_attn_direct_nvfp4_hd512_rope(
                            &mut cmd,
                            (&state.scratch.q, 0),
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.layers[li].window_kv_q, 0),
                            (&state.layers[li].window_kv_s, 0),
                            (&state.layers[kv_src_local].compress_kv_q, 0),
                            (&state.layers[kv_src_local].compress_kv_s, 0),
                            (&state.scratch.active_topk, 0),
                            lw.attn.attn_sink.as_binding(),
                            (&state.scratch.attn_o, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (&state.scratch.pos_ids, 0),
                            seq_len,
                            nh,
                            start_pos,
                            win,
                            n_comp_slots,
                            comp_len,
                            false,
                            scale,
                            inv_rd,
                            seq_len,
                        );
                        attn_fused_inv_rope = inv_rd > 0;
                        prof.mark(dev, &mut cmd, "3c_sparse_attn")?;
                        cmd.memory_barrier();
                    } else {
                        cmd.memory_barrier();
                        kernels.glue.build_swa_plus_topk_idxs_i32(
                            &mut cmd,
                            (&state.scratch.active_topk, 0),
                            (&state.scratch.topk_idxs, 0),
                            seq_len,
                            start_pos,
                            win,
                            win_valid_max,
                            n_comp_slots,
                            comp_len,
                        );

                        if kv_nvfp4 {
                            if total_comp_gather == 0 {
                                cmd.memory_barrier();
                                kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                                    &mut cmd,
                                    (&state.scratch.q, 0),
                                    (&state.layers[li].window_kv_q, 0),
                                    (&state.layers[li].window_kv_s, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, 0),
                                    seq_len,
                                    nh,
                                    hd,
                                    win_valid_max,
                                    max_k,
                                    scale,
                                );
                            } else {
                                kernels.fused.stage_swa_and_gather_nvfp4(
                                    &mut cmd,
                                    (&state.layers[li].window_kv_q, 0),
                                    (&state.layers[li].window_kv_s, 0),
                                    (&state.layers[kv_src_local].compress_kv_q, 0),
                                    (&state.layers[kv_src_local].compress_kv_s, 0),
                                    (&state.scratch.active_topk, 0),
                                    (&state.scratch.kv_cat_q, 0),
                                    (&state.scratch.kv_cat_s, 0),
                                    win_valid_max,
                                    total_comp_gather,
                                    win_valid_max,
                                    hd,
                                    comp_len,
                                );
                                cmd.memory_barrier();
                                kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                                    &mut cmd,
                                    (&state.scratch.q, 0),
                                    (&state.scratch.kv_cat_q, 0),
                                    (&state.scratch.kv_cat_s, 0),
                                    (&state.scratch.topk_idxs, 0),
                                    lw.attn.attn_sink.as_binding(),
                                    (&state.scratch.attn_o, 0),
                                    seq_len,
                                    nh,
                                    hd,
                                    kv_len_s,
                                    max_k,
                                    scale,
                                );
                            }
                        } else if total_comp_gather == 0 {
                            cmd.memory_barrier();
                            kernels.dispatch_sparse_kv_attn_sink(
                                &mut cmd,
                                (&state.scratch.q, 0),
                                (&state.layers[li].window_kv, 0),
                                (&state.scratch.topk_idxs, 0),
                                lw.attn.attn_sink.as_binding(),
                                (&state.scratch.attn_o, 0),
                                seq_len,
                                nh,
                                hd,
                                win_valid_max,
                                max_k,
                                scale,
                            );
                        } else {
                            kernels.fused.stage_swa_and_gather_bf16(
                                &mut cmd,
                                (&state.layers[li].window_kv, 0),
                                (&state.layers[kv_src_local].compress_kv, 0),
                                (&state.scratch.active_topk, 0),
                                (&state.scratch.kv_cat, 0),
                                win_valid_max,
                                total_comp_gather,
                                win_valid_max,
                                hd,
                                comp_len,
                            );
                            cmd.memory_barrier();
                            kernels.dispatch_sparse_kv_attn_sink(
                                &mut cmd,
                                (&state.scratch.q, 0),
                                (&state.scratch.kv_cat, 0),
                                (&state.scratch.topk_idxs, 0),
                                lw.attn.attn_sink.as_binding(),
                                (&state.scratch.attn_o, 0),
                                seq_len,
                                nh,
                                hd,
                                kv_len_s,
                                max_k,
                                scale,
                            );
                        }
                        cmd.memory_barrier();
                    }
                }
            }

            // 6. Post-Attention: inverse RoPE (eliminated when fused into attention!) -> grouped
            //    wo_a/wo_b (overlapped with deferred SWA ring commit!) -> fused attn mhc_post + ffn mhc_pre_rmsnorm!
            if !attn_fused_inv_rope {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&state.scratch.attn_o, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&state.scratch.pos_ids, 0),
                    seq_len,
                    nh,
                    hd,
                    rope_dim,
                    true,
                );
                if deferred_wrapped_swa_commit {
                    let commit_off = seq_len.saturating_sub(win);
                    let commit_n = seq_len - commit_off;
                    kernels.fused.swa_copy_write_undo_nvfp4(
                        &mut cmd,
                        (&state.scratch.kv_cat_q, (commit_off * (hd / 2)) as u64),
                        (&state.scratch.kv_cat_s, (commit_off * (hd / 16)) as u64),
                        (&state.layers[li].window_kv_q, 0),
                        (&state.layers[li].window_kv_s, 0),
                        (&state.win_undo_q[li], 0),
                        (&state.win_undo_s[li], 0),
                        start_pos + commit_off,
                        commit_n,
                        win,
                        hd,
                        capture.record_rollback_snapshot,
                    );
                }
                prof.mark(dev, &mut cmd, "4a_inv_rope_and_swa_commit")?;
                cmd.memory_barrier();
            } else if deferred_wrapped_swa_commit {
                // Runs concurrently with `4b_wo_a_grouped` (disjoint buffers, zero extra barrier!).
                let commit_off = seq_len.saturating_sub(win);
                let commit_n = seq_len - commit_off;
                kernels.fused.swa_copy_write_undo_nvfp4(
                    &mut cmd,
                    (&state.scratch.kv_cat_q, (commit_off * (hd / 2)) as u64),
                    (&state.scratch.kv_cat_s, (commit_off * (hd / 16)) as u64),
                    (&state.layers[li].window_kv_q, 0),
                    (&state.layers[li].window_kv_s, 0),
                    (&state.win_undo_q[li], 0),
                    (&state.win_undo_s[li], 0),
                    start_pos + commit_off,
                    commit_n,
                    win,
                    hd,
                    capture.record_rollback_snapshot,
                );
            }
            kernels.run_grouped_wo(
                &mut cmd,
                &lw.attn.wo_a,
                &lw.attn.wo_b,
                &state.scratch.attn_o,
                &state.scratch.wo_proj,
                &state.scratch.wo_g_in,
                &state.scratch.wo_g_out,
                &state.scratch.sub_out,
                seq_len,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
                prof.is_per_phase().then_some((dev.as_ref(), &mut prof)),
            )?;
            cmd.memory_barrier();

            // 7. FFN/MoE: fuse `mhc_post_attn + mhc_pre_rmsnorm(ffn)` into 1 kernel, overlap
            //    `hc_ffn` proj with `router_gemm + fwht_x`, and overlap `hc_ffn` Sinkhorn with
            //    `router_topk` (eliminates 1 full barrier + 1 kernel + 40 KB h_alt read/layer!).
            let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
            let next_lru = self
                .layers
                .get(li + 1)
                .and_then(|nl| nl.ffn.expert_lru.as_ref());
            if let Some(lru2) = self
                .layers
                .get(li + 2)
                .and_then(|nl| nl.ffn.expert_lru.as_ref())
            {
                lru2.prefetch_recent();
            }
            let shared_in_sh_out = if can_fuse_mhc_hc4 {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (&state.scratch.sub_out, 0),
                    (&state.scratch.sub_out, 0),
                    (&state.scratch.attn_post, 0),
                    (&state.scratch.attn_comb, 0),
                    (&state.scratch.attn_pre, 0),
                    lw.ffn_norm.as_binding(),
                    (&state.scratch.h_alt, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    d,
                    false,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "4d_mhc_post_attn_and_ffn_pre")?;
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &self.ones_hc_dim,
                    &state.scratch.h_alt,
                    &lw.hc_ffn,
                    &state.scratch.h_normed,
                    &state.scratch.mixes_bf16,
                    &state.scratch.mixes_f32,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                kernels.run_moe_inner(
                    dev,
                    &mut cmd,
                    &lw.ffn,
                    next_lru,
                    &self.absvq_cbs,
                    &state.scratch.x_in,
                    &state.scratch.router_logits_bf16,
                    &state.scratch.router_logits_f32,
                    &mut state.scratch.topk_ids,
                    &state.scratch.topk_weights,
                    &state.scratch.csr,
                    &state.scratch.moe_hidden,
                    &state.scratch.sh_gate,
                    &state.scratch.sh_up,
                    &state.scratch.sh_act,
                    &state.scratch.sh_out,
                    &state.scratch.sub_out,
                    seq_len,
                    d,
                    inter,
                    topk_exp,
                    cfg.scoring_func,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    Some((
                        &lw.hc_ffn,
                        &state.scratch.mixes_f32,
                        &state.scratch.ffn_pre,
                        &state.scratch.ffn_post,
                        &state.scratch.ffn_comb,
                        hc,
                        cfg.hc_sinkhorn_iters,
                        cfg.hc_eps,
                        cfg.rms_norm_eps,
                    )),
                    prof.is_per_phase().then_some((dev.as_ref(), &mut prof)),
                )?
            } else {
                kernels.dispatch_mhc_post(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (&state.scratch.sub_out, 0),
                    (&state.scratch.attn_post, 0),
                    (&state.scratch.attn_comb, 0),
                    (&state.scratch.h_alt, 0),
                    seq_len,
                    hc,
                    d,
                );
                prof.mark(dev, &mut cmd, "4d_mhc_post_attn")?;
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &self.ones_hc_dim,
                    &state.scratch.h_alt,
                    &lw.hc_ffn,
                    &state.scratch.h_normed,
                    &state.scratch.mixes_bf16,
                    &state.scratch.mixes_f32,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&state.scratch.h_alt, 0),
                    (&state.scratch.attn_pre, 0),
                    lw.ffn_norm.as_binding(),
                    (&state.scratch.pre_collapsed, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "5a_mhc_ffn_proj_pre")?;
                cmd.memory_barrier();
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_ffn,
                    &state.scratch.mixes_f32,
                    &state.scratch.ffn_pre,
                    &state.scratch.ffn_post,
                    &state.scratch.ffn_comb,
                    seq_len,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                kernels.run_moe(
                    dev,
                    &mut cmd,
                    &lw.ffn,
                    next_lru,
                    &self.absvq_cbs,
                    &state.scratch.x_in,
                    &state.scratch.router_logits_bf16,
                    &state.scratch.router_logits_f32,
                    &mut state.scratch.topk_ids,
                    &state.scratch.topk_weights,
                    &state.scratch.csr,
                    &state.scratch.moe_hidden,
                    &state.scratch.sh_gate,
                    &state.scratch.sh_up,
                    &state.scratch.sh_act,
                    &state.scratch.sh_out,
                    &state.scratch.sub_out,
                    seq_len,
                    d,
                    inter,
                    topk_exp,
                    cfg.scoring_func,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    prof.is_per_phase().then_some((dev.as_ref(), &mut prof)),
                )?
            };
            cmd.memory_barrier();
            if can_fuse_mhc_hc4 && li + 1 < n_local && self.layers[li + 1].engram.is_none() {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&state.scratch.h_alt, 0),
                    (&state.scratch.sub_out, 0),
                    (&state.scratch.sh_out, 0),
                    (&state.scratch.ffn_post, 0),
                    (&state.scratch.ffn_comb, 0),
                    (&state.scratch.ffn_pre, 0),
                    self.layers[li + 1].attn_norm.as_binding(),
                    (&state.scratch.h, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    d,
                    shared_in_sh_out,
                    cfg.rms_norm_eps,
                );
                prev_fused_attn_pre = true;
            } else if can_fuse_mhc_hc4
                && li + 1 == n_local
                && emit_logits
                && let Some(ref norm_w) = self.final_norm
            {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&state.scratch.h_alt, 0),
                    (&state.scratch.sub_out, 0),
                    (&state.scratch.sh_out, 0),
                    (&state.scratch.ffn_post, 0),
                    (&state.scratch.ffn_comb, 0),
                    (&state.scratch.ffn_pre, 0),
                    norm_w.as_binding(),
                    (&state.scratch.h, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    d,
                    shared_in_sh_out,
                    cfg.rms_norm_eps,
                );
                prev_fused_attn_pre = false;
                final_norm_fused = true;
            } else {
                if shared_in_sh_out {
                    kernels.glue.mhc_post_add2_bf16(
                        &mut cmd,
                        (&state.scratch.h_alt, 0),
                        (&state.scratch.sub_out, 0),
                        (&state.scratch.sh_out, 0),
                        (&state.scratch.ffn_post, 0),
                        (&state.scratch.ffn_comb, 0),
                        (&state.scratch.h, 0),
                        seq_len,
                        hc,
                        d,
                    );
                } else {
                    kernels.dispatch_mhc_post(
                        &mut cmd,
                        (&state.scratch.h_alt, 0),
                        (&state.scratch.sub_out, 0),
                        (&state.scratch.ffn_post, 0),
                        (&state.scratch.ffn_comb, 0),
                        (&state.scratch.h, 0),
                        seq_len,
                        hc,
                        d,
                    );
                }
                prev_fused_attn_pre = false;
            }
            prof.mark(dev, &mut cmd, "8_mhc_post_ffn")?;
            cmd.memory_barrier();
        }

        // 8. Final collapse + final RMSNorm + LM head (+ GPU argmax for greedy).
        let final_pre_mix = if n_local > 0 {
            &state.scratch.ffn_pre
        } else {
            &state.scratch.pre_mix
        };
        if emit_logits {
            let norm_w = self
                .final_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing final_norm"))?;
            let head_w = self
                .head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing head"))?;
            if !final_norm_fused {
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&state.scratch.h, 0),
                    (final_pre_mix, 0),
                    norm_w.as_binding(),
                    (&state.scratch.pre_collapsed, 0),
                    (&state.scratch.x_in, 0),
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                cmd.memory_barrier();
            }
            let x_head_off = if want_all_rows {
                0
            } else {
                ((seq_len - 1) * d * size_of::<u16>()) as u64
            };
            kernels.dispatch_head_to_f32(
                &mut cmd,
                head_w,
                (&state.scratch.x_in, x_head_off),
                (&state.scratch.logits_bf16, 0),
                (&state.scratch.logits_f32, 0),
                n_logit_rows,
            )?;
            if run_argmax {
                cmd.memory_barrier();
                kernels.dispatch_argmax_f32(
                    &mut cmd,
                    (&state.scratch.logits_f32, 0),
                    (&state.scratch.argmax_ids, 0),
                    n_logit_rows,
                    cfg.vocab_size,
                );
            }
            prof.mark(dev, &mut cmd, "9_final_norm_and_lm_head")?;
        }

        // Commit the entire forward pass ONCE!
        if prof.is_gpu_total() {
            let gpu_ms = cmd.commit_and_wait_gpu_secs()? * 1.0e3;
            eprintln!(
                "  [SIPHON_METAL_PROFILE=gpu] pos={start_pos} T={seq_len} layers={n_local} gpu={gpu_ms:.3} ms ({:.4} ms/L)",
                gpu_ms / (n_local.max(1) as f64)
            );
        } else {
            cmd.commit_and_wait()?;
        }
        prof.report(start_pos, seq_len, n_local);
        drop(swa_rope_guard);
        drop(comp_rope_guard);

        // Read back minimal requested outputs directly from unified memory.
        let mut argmax_tokens = Vec::new();
        let (logits, final_norm_hidden) = if emit_logits {
            let fn_opt = if fwd_mode == MetalForwardMode::HostFull {
                Some(bf16_bits_slice_to_f32(
                    &state.scratch.x_in.as_u16()[..seq_len * d],
                ))
            } else {
                None
            };
            let logits_opt = if run_argmax {
                argmax_tokens = state.scratch.argmax_ids.as_u32()[..n_logit_rows].to_vec();
                None
            } else {
                Some(state.scratch.logits_f32.as_f32()[..n_logit_rows * cfg.vocab_size].to_vec())
            };
            (logits_opt, fn_opt)
        } else {
            (None, None)
        };

        let dspark_main_hidden = if dspark_taps_captured && fwd_mode == MetalForwardMode::HostFull {
            let total = seq_len * n_dspark_targets * d;
            Some(bf16_bits_slice_to_f32(
                &state.scratch.dspark_taps.as_u16()[..total],
            ))
        } else {
            None
        };

        let boundary = if is_last {
            Dsv41StageBoundary {
                h: Vec::new(),
                pre_mix: Vec::new(),
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        } else {
            Dsv41StageBoundary {
                h: bf16_bits_slice_to_f32(&state.scratch.h.as_u16()[..seq_len * hc * d]),
                pre_mix: final_pre_mix.as_f32()[..seq_len * hc].to_vec(),
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        };

        state.seq_len = start_pos + seq_len;
        state.last_snapshot = if capture.record_rollback_snapshot {
            Some(MetalCacheSnapshot {
                start_pos,
                end_pos: state.seq_len,
                win_undo_slots,
            })
        } else {
            None
        };

        Ok(FastMetalStageResult {
            output: Dsv41StageOutput {
                boundary,
                logits,
                final_norm_hidden,
                dspark_main_hidden,
                dflash_taps,
                dfly2_topk_idxs_per_layer: BTreeMap::new(),
            },
            argmax_tokens,
        })
    }
}
