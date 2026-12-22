//! Multi-sequence batched decode (`B = 1..=32`) for DeepSeek-V4.1-Flash on Apple Silicon Metal.
//!
//! Amortizes 100% of dense FP8 projections (`6.56 GB/step`), INT8 LM head (`0.66 GB/step`),
//! mHC/RMSNorm/Router/CSR, and routed `T16` MoE expert weights across all `B` concurrent
//! sequences inside a **single** `MTLDispatchTypeConcurrent` `MetalCmdEncoder` per decode step.
//! Only per-sequence Compressor/Indexer/SWA/Sparse-Attention run per stream `b in 0..B` —
//! launched concurrently in phase-major waves with zero inter-stream barriers.

use std::sync::Arc;

use anyhow::{Result, ensure};
use half::bf16;

use super::engine::{Dsv41MetalEngine, MetalForwardMode};
use super::profile::{MetalPhaseProfiler, MetalProfileMode};
use super::state::{Dsv41MetalState, MetalScratchArena};
use super::u16_slice_as_bytes;
use super::weights::MetalLinearWeight;
use crate::dsv41::{Dsv41CaptureOpts, Dsv41EngramTable};

/// Multi-sequence batched Metal decode session for DeepSeek-V4.1-Flash.
///
/// Owns `B` independent [`Dsv41MetalState`] KV/SWA/Engram states (each with a minimal dummy
/// scratch arena) plus a single shared [`MetalScratchArena`] reused across both per-stream
/// chunked prefill and batched `B`-sequence decode steps.
pub struct Dsv41MetalBatchSession {
    engine: Arc<Dsv41MetalEngine>,
    states: Vec<Dsv41MetalState>,
    batch_scratch: Box<MetalScratchArena>,
}

impl Dsv41MetalBatchSession {
    /// Creates a batched Metal session for `batch_size` concurrent decode streams (`>= 1`).
    pub fn new(engine: Arc<Dsv41MetalEngine>, batch_size: usize) -> Result<Self> {
        ensure!(batch_size >= 1, "batch_size must be >= 1");
        ensure!(
            engine.stage_start == 0 && engine.stage_end == engine.config.num_hidden_layers,
            "Dsv41MetalBatchSession requires a full single-stage engine (got [{}..{}))",
            engine.stage_start,
            engine.stage_end
        );
        let mut states = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            states.push(engine.new_state_with_scratch_cap(1)?);
        }
        let batch_scratch = Box::new(engine.new_scratch_arena(batch_size.max(32))?);
        Ok(Self {
            engine,
            states,
            batch_scratch,
        })
    }

    /// Number of concurrent streams in this batch session.
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.states.len()
    }

    /// Current sequence position (`seq_len`) of stream `b`.
    #[must_use]
    pub fn stream_seq_len(&self, b: usize) -> usize {
        self.states[b].seq_len
    }

    /// Total GPU KV-cache + shared scratch bytes currently held by this batch session.
    #[must_use]
    pub fn kv_and_scratch_bytes(&self) -> (u64, u64) {
        let kv: u64 = self.states.iter().map(Dsv41MetalState::kv_bytes).sum();
        let scratch: u64 = self.batch_scratch.gpu_bytes()
            + self
                .states
                .iter()
                .map(Dsv41MetalState::scratch_bytes)
                .sum::<u64>();
        (kv, scratch)
    }

    /// Prefills stream `b` with `prompt` using chunked Metal 4 prefill (default `512` tokens/chunk
    /// with overlapped cross-chunk Engram prefetch) and returns the first greedy next token.
    pub fn prefill_stream(&mut self, b: usize, prompt: &[u32]) -> Result<u32> {
        ensure!(b < self.states.len(), "stream index {b} out of range");
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        let prefill_chunk: usize = std::env::var("SIPHON_METAL_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);

        self.states[b].reset();
        // Borrow `self.batch_scratch` into `self.states[b]` for prefill so each stream never
        // allocates a full-size prefill scratch arena of its own.
        std::mem::swap(&mut self.states[b].scratch, &mut self.batch_scratch);
        let opts = Dsv41CaptureOpts::default();
        let mut first_tok = 0u32;
        let res = (|| -> Result<()> {
            let mut pos = 0usize;
            while pos < prompt.len() {
                let end = (pos + prefill_chunk).min(prompt.len());
                let is_final = end == prompt.len();
                let chunk = &prompt[pos..end];
                let fwd_mode = if is_final {
                    MetalForwardMode::GpuArgmaxLast
                } else {
                    MetalForwardMode::NoLogits
                };
                let next_prefetch = if is_final {
                    None
                } else {
                    let next_end = (end + prefill_chunk).min(prompt.len());
                    Some(&prompt[end..next_end])
                };
                let out = self.engine.forward_stage_metal_internal(
                    &mut self.states[b],
                    Some(chunk),
                    None,
                    pos,
                    &opts,
                    fwd_mode,
                    next_prefetch,
                )?;
                if is_final {
                    first_tok = out.argmax_tokens[0];
                }
                pos = end;
            }
            Ok(())
        })();
        std::mem::swap(&mut self.states[b].scratch, &mut self.batch_scratch);
        res?;
        Ok(first_tok)
    }

    /// Deep-copies stream `src`'s live KV/SWA/Compressor/Indexer/Engram state into stream `dst`
    /// (useful for shared-prefix multi-stream benchmarks without repeating identical prefill).
    pub fn clone_stream_state(&mut self, src: usize, dst: usize) -> Result<()> {
        ensure!(src < self.states.len() && dst < self.states.len());
        if src == dst {
            return Ok(());
        }
        let dev = &self.engine.dev;
        let seq_len = self.states[src].seq_len;
        let engram_clone = self.states[src].engram_hash.clone();
        let n_layers = self.states[src].layers.len();
        for li in 0..n_layers {
            let (comp_len, idx_len, hd, kv_nvfp4, ratio) = {
                let s = &self.states[src].layers[li];
                (
                    s.compress_len,
                    s.index_k_len,
                    s.head_dim,
                    s.kv_nvfp4,
                    s.compress_ratio,
                )
            };
            self.states[dst].layers[li].ensure_compress_cap(dev, comp_len)?;
            self.states[dst].layers[li].ensure_index_k_cap(dev, idx_len)?;
            let (s_ref, d_ref) = if src < dst {
                let (a, b) = self.states.split_at_mut(dst);
                (&a[src].layers[li], &mut b[0].layers[li])
            } else {
                let (a, b) = self.states.split_at_mut(src);
                (&b[0].layers[li], &mut a[dst].layers[li])
            };
            if kv_nvfp4 && ratio > 0 {
                d_ref
                    .window_kv_q
                    .as_bytes_mut()
                    .copy_from_slice(s_ref.window_kv_q.as_bytes());
                d_ref
                    .window_kv_s
                    .as_bytes_mut()
                    .copy_from_slice(s_ref.window_kv_s.as_bytes());
            } else {
                d_ref
                    .window_kv
                    .as_bytes_mut()
                    .copy_from_slice(s_ref.window_kv.as_bytes());
            }
            if comp_len > 0 {
                if kv_nvfp4 {
                    let qb = comp_len * (hd / 2);
                    let sb = comp_len * (hd / 16);
                    d_ref.compress_kv_q.as_bytes_mut()[..qb]
                        .copy_from_slice(&s_ref.compress_kv_q.as_bytes()[..qb]);
                    d_ref.compress_kv_s.as_bytes_mut()[..sb]
                        .copy_from_slice(&s_ref.compress_kv_s.as_bytes()[..sb]);
                } else {
                    let kb = comp_len * hd * size_of::<u16>();
                    d_ref.compress_kv.as_bytes_mut()[..kb]
                        .copy_from_slice(&s_ref.compress_kv.as_bytes()[..kb]);
                }
            }
            if idx_len > 0 {
                if s_ref.index_k_i8 {
                    let ib = idx_len * s_ref.index_head_dim;
                    let sb = idx_len * size_of::<u16>();
                    d_ref.index_k.as_bytes_mut()[..ib]
                        .copy_from_slice(&s_ref.index_k.as_bytes()[..ib]);
                    d_ref.index_k_s.as_bytes_mut()[..sb]
                        .copy_from_slice(&s_ref.index_k_s.as_bytes()[..sb]);
                } else {
                    let ib = idx_len * s_ref.index_head_dim * size_of::<u16>();
                    d_ref.index_k.as_bytes_mut()[..ib]
                        .copy_from_slice(&s_ref.index_k.as_bytes()[..ib]);
                }
            }
            if let (Some(sk), Some(dk)) = (&s_ref.comp_kv_state_gpu, &mut d_ref.comp_kv_state_gpu) {
                dk.as_bytes_mut().copy_from_slice(sk.as_bytes());
            }
            if let (Some(ss), Some(ds)) =
                (&s_ref.comp_score_state_gpu, &mut d_ref.comp_score_state_gpu)
            {
                ds.as_bytes_mut().copy_from_slice(ss.as_bytes());
            }
            d_ref.compress_len = comp_len;
            d_ref.index_k_len = idx_len;
        }
        self.states[dst].seq_len = seq_len;
        self.states[dst].engram_hash = engram_clone;
        self.states[dst].last_snapshot = None;
        Ok(())
    }

    /// Executes one batched decode step across all `B` streams and returns greedy argmax token IDs.
    pub fn step_batch_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let (ids, _) = self.forward_batch_decode_internal(tokens, true)?;
        Ok(ids)
    }

    /// Executes one batched decode step across all `B` streams and returns `(argmax_ids, logits_f32)`
    /// where `logits_f32` has shape `[B, vocab_size]`.
    pub fn step_batch_logits(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        let (ids, logits) = self.forward_batch_decode_internal(tokens, false)?;
        Ok((ids, logits.expect("logits returned when greedy_only=false")))
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "orchestrates single-command-buffer batched Metal decode across B concurrent sequences"
    )]
    fn forward_batch_decode_internal(
        &mut self,
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        let engine = &self.engine;
        let cfg = &engine.config;
        let dev = &engine.dev;
        let kernels = &engine.kernels;
        let bsz = self.states.len();
        ensure!(
            tokens.len() == bsz,
            "tokens.len() ({}) != batch_size ({bsz})",
            tokens.len()
        );

        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let inter = cfg.moe_intermediate_size;
        let idx_hd = cfg.index_head_dim;
        let idx_nh = cfg.index_n_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = engine.options.kv_nvfp4;
        let n_local = engine.layers.len();
        let row_bytes = (hd * size_of::<u16>()) as u64;
        let q_tok_bytes = (nh * hd * size_of::<u16>()) as u64;
        let idx_k_row_bytes = (idx_hd * size_of::<u16>()) as u64;
        let idx_q_tok_bytes = (idx_nh * idx_hd * size_of::<u16>()) as u64;
        let idx_w_tok_bytes = (idx_nh * size_of::<f32>()) as u64;
        let topk_tok_bytes = (cfg.index_topk * size_of::<i32>()) as u64;

        let pos_b: Vec<usize> = self.states.iter().map(|s| s.seq_len).collect();
        let max_pos = pos_b.iter().copied().max().unwrap_or(0);

        // -------------------------------------------------------------------
        // Pre-grow ALL shared + per-stream buffers BEFORE opening `cmd`.
        // -------------------------------------------------------------------
        let scratch = &mut *self.batch_scratch;
        scratch.ensure_seq_len(dev, cfg, bsz)?;
        let mut max_comp_after = 0usize;
        for st in &mut self.states {
            for ls in &mut st.layers {
                if ls.is_kv_source && ls.compress_ratio > 0 {
                    ls.ensure_compress_cap(dev, ls.compress_len + 1)?;
                    ls.ensure_index_k_cap(dev, ls.index_k_len + 1)?;
                    max_comp_after = max_comp_after
                        .max(ls.compress_len + 1)
                        .max(ls.index_k_len + 1);
                }
            }
        }
        let scores_stride = max_comp_after.max(1);
        scratch.ensure_scores(dev, bsz * scores_stride)?;
        let max_n_blocks = if cfg.candidate_block_size > 0 {
            max_comp_after.div_ceil(cfg.candidate_block_size).max(1)
        } else {
            1
        };
        scratch.ensure_cand_buffers(
            dev,
            bsz * max_n_blocks,
            bsz * cfg.candidate_topk_blocks.max(1),
        )?;
        let topk_idxs_stride = (win + cfg.index_topk).max(1);
        scratch.ensure_topk_idxs(dev, bsz * topk_idxs_stride)?;
        let kv_cat_stride = (win + cfg.index_topk).max(1);
        if kv_nvfp4 {
            scratch.ensure_kv_cat_nvfp4(dev, bsz * kv_cat_stride, hd)?;
            scratch.ensure_kv_cat(dev, bsz * win.max(1) * hd)?;
        } else {
            scratch.ensure_kv_cat(dev, bsz * kv_cat_stride * hd)?;
        }
        scratch.ensure_logits(dev, bsz * cfg.vocab_size)?;

        {
            engine
                .swa_rope
                .lock()
                .expect("swa_rope lock")
                .ensure_len(dev, max_pos + 2)?;
            engine
                .compress_rope
                .lock()
                .expect("compress_rope lock")
                .ensure_len(dev, max_pos + 2)?;
        }
        let swa_rope_guard = engine.swa_rope.lock().expect("swa_rope lock");
        let comp_rope_guard = engine.compress_rope.lock().expect("compress_rope lock");

        // Prepare host inputs in unified memory BEFORE opening `cmd`.
        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("batch decode requires stage 0 embed"))?;
        embed.prepare_host_inputs(tokens, &mut scratch.tok_ids, &mut scratch.x_in, d)?;
        {
            let pos_bytes = scratch.pos_ids.as_bytes_mut();
            for (b, &p) in pos_b.iter().enumerate() {
                pos_bytes[b * 4..(b + 1) * 4].copy_from_slice(&(p as u32).to_le_bytes());
            }
        }

        // Pre-fetch Engram rows for all `B` streams packed contiguously as `[B, rows_per_tok, e_hd]`.
        let mut eng_slot_offsets: Vec<Option<u64>> = vec![None; n_local];
        let has_engram = self.states[0].engram_hash.is_some();
        if has_engram {
            let mut stream_hashes: Vec<Vec<Vec<u64>>> = Vec::with_capacity(bsz);
            for (b, st) in self.states.iter_mut().enumerate() {
                let eh = st
                    .engram_hash
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("stream {b} missing engram_hash"))?;
                stream_hashes.push(eh.hash_tokens(&[tokens[b]], pos_b[b], None)?);
            }
            let e_hd = cfg.engram_head_dim;
            let mut cursor_u16 = 0usize;
            for (li, lw) in engine.layers.iter().enumerate() {
                if let Some(ref eng) = lw.engram {
                    let per_tok = stream_hashes[0][eng.layer_hash_index].len();
                    let mut all_hashes = Vec::with_capacity(bsz * per_tok);
                    for sh in &stream_hashes {
                        all_hashes.extend_from_slice(&sh[eng.layer_hash_index]);
                    }
                    let total_elems = all_hashes.len() * e_hd;
                    let mut rows_u16 = vec![0u16; total_elems];
                    match &eng.table {
                        Dsv41EngramTable::Disk {
                            store,
                            store_layer_idx,
                            ..
                        } => {
                            let mut tmp = vec![bf16::ZERO; total_elems];
                            store.fetch_rows_bf16(*store_layer_idx, &all_hashes, &mut tmp)?;
                            for (dst, &src) in rows_u16.iter_mut().zip(&tmp) {
                                *dst = src.to_bits();
                            }
                        }
                        Dsv41EngramTable::InMemory {
                            data,
                            num_rows,
                            head_dim,
                        } => {
                            for (i, &r) in all_hashes.iter().enumerate() {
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
                    scratch.eng_in.as_bytes_mut()[byte_off..byte_off + src_b.len()]
                        .copy_from_slice(src_b);
                    eng_slot_offsets[li] = Some(byte_off as u64);
                    cursor_u16 += total_elems;
                }
            }
        }

        // -------------------------------------------------------------------
        // Single concurrent MetalCmdEncoder across all 40 layers + LM head!
        // -------------------------------------------------------------------
        let use_serial = std::env::var_os("SIPHON_METAL_SERIAL").is_some();
        let prof_mode = MetalProfileMode::from_env();
        let mut prof = MetalPhaseProfiler::new(prof_mode, use_serial);
        let mut cmd = if use_serial {
            dev.begin_cmd()?
        } else {
            dev.begin_cmd_concurrent()?
        };

        embed.encode_gather_expand(
            kernels,
            &mut cmd,
            bsz,
            &scratch.tok_ids,
            &scratch.x_in,
            &scratch.h,
            hc,
            d,
        );
        kernels
            .glue
            .init_pre_mix_f32(&mut cmd, (&scratch.pre_mix, 0), bsz, hc);
        prof.mark(dev, &mut cmd, "0_embed_init")?;
        cmd.memory_barrier();

        let mut active_kv_source_local: Option<usize> = None;
        let mut cand_all_valid_b = vec![true; bsz];
        let mut cand_num_blocks_b = vec![0usize; bsz];
        let mut new_latents_b = vec![false; bsz];
        let can_fuse_mhc_hc4 = hc == 4 && d.is_multiple_of(4);
        let mut prev_fused_attn_pre = false;
        let mut final_norm_fused = false;

        for li in 0..n_local {
            let lw = &engine.layers[li];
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

            // 1. Batched Engram injection (`B` rows).
            if let Some(ref eng) = lw.engram {
                let eng_off = eng_slot_offsets[li].expect("engram slot populated");
                kernels.dispatch_linear(
                    &mut cmd,
                    &eng.wk,
                    (&scratch.eng_in, eng_off),
                    (&scratch.eng_key, 0),
                    bsz,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &eng.wv,
                    (&scratch.eng_in, eng_off),
                    (&scratch.eng_val, 0),
                    bsz,
                )?;
                cmd.memory_barrier();
                kernels.dispatch_gated_stream_inject(
                    &mut cmd,
                    (&scratch.h, 0),
                    (&scratch.eng_key, 0),
                    (&scratch.eng_val, 0),
                    eng.qk_weight.as_binding(),
                    (&scratch.h_alt, 0),
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                    1.0e-6,
                );
                cmd.memory_barrier();
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&scratch.h_alt, 0),
                    (&scratch.h, 0),
                    bsz * hc * d * size_of::<u16>(),
                );
                prof.mark(dev, &mut cmd, "0b_engram")?;
                cmd.memory_barrier();
            }

            // 2. Batched Pre-Attention (`B` rows): overlap `hc_attn` proj with `wq_a/wkv/comp`
            //    whenever `prev_fused_attn_pre` already produced `x_in`!
            kernels.encode_hc_proj(
                &mut cmd,
                &engine.ones_hc_dim,
                &scratch.h,
                &lw.hc_attn,
                &scratch.h_normed,
                &scratch.mixes_bf16,
                &scratch.mixes_f32,
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            )?;
            let mut comp_wgate_out_dim = hd;
            if prev_fused_attn_pre {
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wq_a,
                    (&scratch.x_in, 0),
                    (&scratch.qr_raw, 0),
                    bsz,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wkv,
                    (&scratch.x_in, 0),
                    (&scratch.wkv_raw, 0),
                    bsz,
                )?;
                if ratio > 0 && is_kv_src {
                    let comp = lw.attn.compressor.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                    })?;
                    kernels.dispatch_linear(
                        &mut cmd,
                        &comp.wkv,
                        (&scratch.x_in, 0),
                        (&scratch.comp_raw, 0),
                        bsz,
                    )?;
                    if ratio > 1 {
                        let wgate = comp
                            .wgate
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                        comp_wgate_out_dim = wgate.out_dim();
                        kernels.dispatch_linear(
                            &mut cmd,
                            wgate,
                            (&scratch.x_in, 0),
                            (&scratch.comp_sc_all, 0),
                            bsz,
                        )?;
                    }
                }
                prof.mark(dev, &mut cmd, "1b_qkv_comp_proj")?;
                cmd.memory_barrier();
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_attn,
                    &scratch.mixes_f32,
                    &scratch.attn_pre,
                    &scratch.attn_post,
                    &scratch.attn_comb,
                    bsz,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
            } else {
                let cur_pre_mix = if li == 0 {
                    &scratch.pre_mix
                } else {
                    &scratch.ffn_pre
                };
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&scratch.h, 0),
                    (cur_pre_mix, 0),
                    lw.attn_norm.as_binding(),
                    (&scratch.pre_collapsed, 0),
                    (&scratch.x_in, 0),
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "1a_mhc_attn_pre")?;
                cmd.memory_barrier();

                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_attn,
                    &scratch.mixes_f32,
                    &scratch.attn_pre,
                    &scratch.attn_post,
                    &scratch.attn_comb,
                    bsz,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wq_a,
                    (&scratch.x_in, 0),
                    (&scratch.qr_raw, 0),
                    bsz,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wkv,
                    (&scratch.x_in, 0),
                    (&scratch.wkv_raw, 0),
                    bsz,
                )?;
                if ratio > 0 && is_kv_src {
                    let comp = lw.attn.compressor.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                    })?;
                    kernels.dispatch_linear(
                        &mut cmd,
                        &comp.wkv,
                        (&scratch.x_in, 0),
                        (&scratch.comp_raw, 0),
                        bsz,
                    )?;
                    if ratio > 1 {
                        let wgate = comp
                            .wgate
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                        comp_wgate_out_dim = wgate.out_dim();
                        kernels.dispatch_linear(
                            &mut cmd,
                            wgate,
                            (&scratch.x_in, 0),
                            (&scratch.comp_sc_all, 0),
                            bsz,
                        )?;
                    }
                }
                prof.mark(dev, &mut cmd, "1b_qkv_comp_proj")?;
                cmd.memory_barrier();
            }

            // Wave 2C: q_norm || kv_norm || compressor norm/pool.
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&scratch.qr_raw, 0),
                lw.attn.q_norm.as_binding(),
                (&scratch.qr, 0),
                cfg.rms_norm_eps,
                qr_dim,
                bsz,
            );
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&scratch.wkv_raw, 0),
                lw.attn.kv_norm.as_binding(),
                (&scratch.wkv_normed, 0),
                cfg.rms_norm_eps,
                hd,
                bsz,
            );
            new_latents_b.fill(false);
            let mut any_new_latent = false;
            if ratio > 0 && is_kv_src {
                let comp = lw.attn.compressor.as_ref().expect("checked");
                if ratio == 1 {
                    kernels.dispatch_rmsnorm(
                        &mut cmd,
                        (&scratch.comp_raw, 0),
                        comp.norm_bf16.as_binding(),
                        (&scratch.comp_normed, 0),
                        cfg.rms_norm_eps,
                        hd,
                        bsz,
                    );
                    new_latents_b.fill(true);
                    any_new_latent = true;
                } else {
                    ensure!(
                        hd <= 1024,
                        "Metal dsv41_comp_pool_rmsnorm requires head_dim <= 1024 (got {hd})"
                    );
                    let wgate_row_bytes = (comp_wgate_out_dim * size_of::<u16>()) as u64;
                    for b in 0..bsz {
                        let comp_kv_state = self.states[b].layers[li]
                            .comp_kv_state_gpu
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "r>1 kv source layer {layer_id} missing comp_kv_state_gpu"
                                )
                            })?;
                        let comp_score_state = self.states[b].layers[li]
                            .comp_score_state_gpu
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "r>1 kv source layer {layer_id} missing comp_score_state_gpu"
                                )
                            })?;
                        let undo_kv = self.states[b].comp_kv_undo[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing comp_kv_undo"))?;
                        let undo_sc = self.states[b].comp_score_undo[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing comp_score_undo"))?;
                        kernels.glue.comp_pool_rmsnorm(
                            &mut cmd,
                            (&scratch.comp_raw, b as u64 * row_bytes),
                            (&scratch.comp_sc_all, b as u64 * wgate_row_bytes),
                            (comp_kv_state, 0),
                            (comp_score_state, 0),
                            comp.norm_f32_gpu.as_binding(),
                            (&scratch.comp_normed, b as u64 * row_bytes),
                            (&scratch.cpos, (b * size_of::<u32>()) as u64),
                            (undo_kv, 0),
                            (undo_sc, 0),
                            1,
                            hd,
                            pos_b[b],
                            ratio,
                            cfg.rms_norm_eps,
                            false,
                        );
                        if (pos_b[b] + 1) / ratio > pos_b[b] / ratio {
                            new_latents_b[b] = true;
                            any_new_latent = true;
                        }
                    }
                }
            }
            prof.mark(dev, &mut cmd, "1d_qkv_comp_norm")?;
            cmd.memory_barrier();

            // Wave 2D: fused `wq_b+RoPE(q)` (m < 192) || batched `RoPE(wkv_normed)`.
            let fused_wq_b_rope = match &lw.attn.wq_b {
                MetalLinearWeight::Fp8B32Ue8m0 {
                    weight,
                    scale: w_sc,
                    out_dim,
                    in_dim,
                    s_stride,
                } => kernels.fp8_fast.try_gemm_2r_bf16_rope(
                    &mut cmd,
                    (&scratch.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&scratch.pos_ids, 0),
                    bsz,
                    *out_dim,
                    *in_dim,
                    *s_stride,
                    hd,
                    rope_dim,
                ),
                MetalLinearWeight::Nvfp4 {
                    weight,
                    scale: w_sc,
                    gs2,
                    out_dim,
                    in_dim,
                } => kernels.nvfp4_fast.try_gemm_4r_bf16_rope(
                    &mut cmd,
                    (&scratch.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&scratch.pos_ids, 0),
                    bsz,
                    *out_dim,
                    *in_dim,
                    *gs2,
                    hd,
                    rope_dim,
                ),
                MetalLinearWeight::Bf16 { .. } => false,
            };
            if !fused_wq_b_rope {
                kernels.dispatch_linear(
                    &mut cmd,
                    &lw.attn.wq_b,
                    (&scratch.qr, 0),
                    (&scratch.q, 0),
                    bsz,
                )?;
            }
            kernels.dispatch_rope_partial(
                &mut cmd,
                (&scratch.wkv_normed, 0),
                (cos_buf, 0),
                (sin_buf, 0),
                (&scratch.pos_ids, 0),
                bsz,
                1,
                hd,
                rope_dim,
                false,
            );
            prof.mark(dev, &mut cmd, "2a_wq_b_and_rope_wkv")?;
            cmd.memory_barrier();

            // Wave 2E: standalone `RoPE(q)` only when `wq_b` did not fuse RoPE.
            if !fused_wq_b_rope {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&scratch.q, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&scratch.pos_ids, 0),
                    bsz,
                    nh,
                    hd,
                    rope_dim,
                    false,
                );
                prof.mark(dev, &mut cmd, "2c_rope_q")?;
            }

            // 4. Per-stream Indexer + Compressed KV append (phase-major, concurrent across `b`).
            let use_swa_nvfp4 = kv_nvfp4 && ratio > 0;
            if ratio > 0 {
                let kv_src_local = active_kv_source_local.ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id} has compress_ratio={ratio} without KV source")
                })?;

                if is_idx_src {
                    let indexer = lw.attn.indexer.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("index source layer {layer_id} missing indexer")
                    })?;
                    let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
                    let uses_cands = cfg
                        .candidate_source_layer_id
                        .is_some_and(|src| src < layer_id);

                    // 4a. Append new indexer keys for streams that produced a new compressed latent.
                    if indexer.owns_k && any_new_latent {
                        let wk = indexer.wk.as_ref().expect("indexer owns wk");
                        let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                        let cpos_buf = if ratio == 1 {
                            &scratch.pos_ids
                        } else {
                            &scratch.cpos
                        };
                        if ratio == 1 {
                            kernels.dispatch_linear(
                                &mut cmd,
                                wk,
                                (&scratch.comp_normed, 0),
                                (&scratch.idx_k_raw, 0),
                                bsz,
                            )?;
                            cmd.memory_barrier();
                            kernels.dispatch_rmsnorm(
                                &mut cmd,
                                (&scratch.idx_k_raw, 0),
                                kn.as_binding(),
                                (&scratch.idx_k_normed, 0),
                                cfg.rms_norm_eps,
                                idx_hd,
                                bsz,
                            );
                            cmd.memory_barrier();
                            kernels.dispatch_rope_partial(
                                &mut cmd,
                                (&scratch.idx_k_normed, 0),
                                (cos_buf, 0),
                                (sin_buf, 0),
                                (cpos_buf, 0),
                                bsz,
                                1,
                                idx_hd,
                                rope_dim,
                                false,
                            );
                        } else {
                            for (b, &has_new) in new_latents_b.iter().enumerate() {
                                if !has_new {
                                    continue;
                                }
                                kernels.dispatch_linear(
                                    &mut cmd,
                                    wk,
                                    (&scratch.comp_normed, b as u64 * row_bytes),
                                    (&scratch.idx_k_raw, b as u64 * idx_k_row_bytes),
                                    1,
                                )?;
                            }
                            cmd.memory_barrier();
                            for (b, &has_new) in new_latents_b.iter().enumerate() {
                                if !has_new {
                                    continue;
                                }
                                kernels.dispatch_rmsnorm(
                                    &mut cmd,
                                    (&scratch.idx_k_raw, b as u64 * idx_k_row_bytes),
                                    kn.as_binding(),
                                    (&scratch.idx_k_normed, b as u64 * idx_k_row_bytes),
                                    cfg.rms_norm_eps,
                                    idx_hd,
                                    1,
                                );
                            }
                            cmd.memory_barrier();
                            for (b, &has_new) in new_latents_b.iter().enumerate() {
                                if !has_new {
                                    continue;
                                }
                                kernels.dispatch_rope_partial(
                                    &mut cmd,
                                    (&scratch.idx_k_normed, b as u64 * idx_k_row_bytes),
                                    (cos_buf, 0),
                                    (sin_buf, 0),
                                    (cpos_buf, (b * size_of::<u32>()) as u64),
                                    1,
                                    1,
                                    idx_hd,
                                    rope_dim,
                                    false,
                                );
                            }
                        }
                        cmd.memory_barrier();
                        for b in 0..bsz {
                            if !new_latents_b[b] {
                                continue;
                            }
                            let old_len = self.states[b].layers[kv_src_local].index_k_len;
                            if self.states[b].layers[kv_src_local].index_k_i8 {
                                kernels.fast.quant_index_k_bf16_to_i8(
                                    &mut cmd,
                                    (&scratch.idx_k_normed, 0),
                                    (&self.states[b].layers[kv_src_local].index_k, 0),
                                    (&self.states[b].layers[kv_src_local].index_k_s, 0),
                                    1,
                                    b,
                                    old_len,
                                );
                            } else {
                                kernels.fused.copy_bytes_u32(
                                    &mut cmd,
                                    (&scratch.idx_k_normed, b as u64 * idx_k_row_bytes),
                                    (
                                        &self.states[b].layers[kv_src_local].index_k,
                                        old_len as u64 * idx_k_row_bytes,
                                    ),
                                    idx_k_row_bytes as usize,
                                );
                            }
                            self.states[b].layers[kv_src_local].index_k_len = old_len + 1;
                        }
                        cmd.memory_barrier();
                    }

                    // 4b. Batched `indexer.wq_b` + `weights_proj` across ALL `B` streams if any has KV.
                    let any_comp = self
                        .states
                        .iter()
                        .any(|s| s.layers[kv_src_local].index_k_len > 0);
                    if any_comp {
                        ensure!(
                            cfg.index_topk <= 512,
                            "Metal laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                            cfg.index_topk
                        );
                        kernels.dispatch_linear(
                            &mut cmd,
                            &indexer.wq_b,
                            (&scratch.qr, 0),
                            (&scratch.idx_q, 0),
                            bsz,
                        )?;
                        let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                        let mut weights_proj_need_scale = false;
                        if let MetalLinearWeight::Bf16 {
                            data,
                            out_dim,
                            in_dim,
                        } = &indexer.weights_proj
                        {
                            kernels.fused.bf16_gemm_f32_scale(
                                &mut cmd,
                                (&scratch.x_in, 0),
                                data.as_binding(),
                                (&scratch.idx_w_f32, 0),
                                bsz,
                                *out_dim,
                                *in_dim,
                                iw_scale,
                            );
                        } else {
                            kernels.dispatch_linear(
                                &mut cmd,
                                &indexer.weights_proj,
                                (&scratch.x_in, 0),
                                (&scratch.idx_w_bf16, 0),
                                bsz,
                            )?;
                            weights_proj_need_scale = true;
                        }
                        cmd.memory_barrier();
                        kernels.dispatch_rope_partial(
                            &mut cmd,
                            (&scratch.idx_q, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (&scratch.pos_ids, 0),
                            bsz,
                            idx_nh,
                            idx_hd,
                            rope_dim,
                            false,
                        );
                        if weights_proj_need_scale {
                            kernels.glue.bf16_to_f32_scale(
                                &mut cmd,
                                (&scratch.idx_w_bf16, 0),
                                (&scratch.idx_w_f32, 0),
                                bsz * idx_nh,
                                iw_scale,
                            );
                        }
                        cmd.memory_barrier();

                        // 4c. Concurrent per-stream indexer scoring (zero barriers between streams!).
                        for b in 0..bsz {
                            let comp_len_b = self.states[b].layers[kv_src_local].index_k_len;
                            if comp_len_b == 0 {
                                kernels.glue.fill_i32(
                                    &mut cmd,
                                    (&scratch.active_topk, b as u64 * topk_tok_bytes),
                                    cfg.index_topk,
                                    -1,
                                );
                                if is_cand_src {
                                    cand_all_valid_b[b] = true;
                                    cand_num_blocks_b[b] = 0;
                                }
                            } else {
                                let sc_off = (b * scores_stride * size_of::<f32>()) as u64;
                                if self.states[b].layers[kv_src_local].index_k_i8 {
                                    kernels.fast.indexer_score_hd128_i8(
                                        &mut cmd,
                                        (&scratch.idx_q, b as u64 * idx_q_tok_bytes),
                                        (&self.states[b].layers[kv_src_local].index_k, 0),
                                        (&self.states[b].layers[kv_src_local].index_k_s, 0),
                                        (&scratch.idx_w_f32, b as u64 * idx_w_tok_bytes),
                                        (&scratch.scores, sc_off),
                                        1,
                                        idx_nh,
                                        comp_len_b,
                                    );
                                } else {
                                    kernels.dispatch_indexer_score(
                                        &mut cmd,
                                        (&scratch.idx_q, b as u64 * idx_q_tok_bytes),
                                        (&self.states[b].layers[kv_src_local].index_k, 0),
                                        (&scratch.idx_w_f32, b as u64 * idx_w_tok_bytes),
                                        (&scratch.scores, sc_off),
                                        1,
                                        idx_nh,
                                        idx_hd,
                                        comp_len_b,
                                    );
                                }
                            }
                        }
                        cmd.memory_barrier();

                        // 4d. Candidate block selection / masking (phase-major across streams).
                        let cand_bs = cfg.candidate_block_size;
                        let cand_topk = cfg.candidate_topk_blocks;
                        if is_cand_src {
                            let mut any_cand_topk = false;
                            for b in 0..bsz {
                                let comp_len_b = self.states[b].layers[kv_src_local].index_k_len;
                                if comp_len_b == 0 {
                                    continue;
                                }
                                if cand_bs == 0 || cand_topk == 0 {
                                    cand_all_valid_b[b] = false;
                                    cand_num_blocks_b[b] = 0;
                                } else {
                                    let n_blocks = comp_len_b.div_ceil(cand_bs);
                                    if n_blocks <= cand_topk {
                                        cand_all_valid_b[b] = true;
                                        cand_num_blocks_b[b] = n_blocks;
                                    } else {
                                        ensure!(
                                            cand_topk <= 512,
                                            "batched Metal decode requires candidate_topk_blocks <= 512 (got {cand_topk})"
                                        );
                                        let sc_off = (b * scores_stride * size_of::<f32>()) as u64;
                                        let bs_off = (b * max_n_blocks * size_of::<f32>()) as u64;
                                        kernels.glue.block_max_scores_f32(
                                            &mut cmd,
                                            (&scratch.scores, sc_off),
                                            (&scratch.cand_block_scores, bs_off),
                                            1,
                                            comp_len_b,
                                            n_blocks,
                                            cand_bs,
                                            pos_b[b],
                                            ratio,
                                        );
                                        cand_all_valid_b[b] = false;
                                        cand_num_blocks_b[b] = n_blocks;
                                        any_cand_topk = true;
                                    }
                                }
                            }
                            if any_cand_topk {
                                cmd.memory_barrier();
                                for b in 0..bsz {
                                    let n_blocks = cand_num_blocks_b[b];
                                    if cand_all_valid_b[b] || n_blocks == 0 {
                                        continue;
                                    }
                                    let bs_off = (b * max_n_blocks * size_of::<f32>()) as u64;
                                    let tk_off = (b * cand_topk * size_of::<i32>()) as u64;
                                    kernels.dispatch_topk_f32_i32(
                                        &mut cmd,
                                        (&scratch.cand_block_scores, bs_off),
                                        (&scratch.cand_topk_blocks, tk_off),
                                        1,
                                        n_blocks,
                                        n_blocks,
                                        cand_topk,
                                        0,
                                    );
                                    kernels.glue.zero_u8(
                                        &mut cmd,
                                        (&scratch.cand_mask, (b * max_n_blocks) as u64),
                                        n_blocks,
                                    );
                                }
                                cmd.memory_barrier();
                                for b in 0..bsz {
                                    let n_blocks = cand_num_blocks_b[b];
                                    if cand_all_valid_b[b] || n_blocks == 0 {
                                        continue;
                                    }
                                    let tk_off = (b * cand_topk * size_of::<i32>()) as u64;
                                    kernels.glue.mark_selected_blocks_u8(
                                        &mut cmd,
                                        (&scratch.cand_topk_blocks, tk_off),
                                        (&scratch.cand_mask, (b * max_n_blocks) as u64),
                                        1,
                                        cand_topk,
                                        n_blocks,
                                    );
                                }
                                cmd.memory_barrier();
                            }
                        } else if uses_cands {
                            let mut any_masked = false;
                            for b in 0..bsz {
                                let comp_len_b = self.states[b].layers[kv_src_local].index_k_len;
                                if comp_len_b == 0 || cand_all_valid_b[b] {
                                    continue;
                                }
                                if cand_num_blocks_b[b] == 0 || cand_bs == 0 {
                                    kernels.glue.fill_i32(
                                        &mut cmd,
                                        (&scratch.active_topk, b as u64 * topk_tok_bytes),
                                        cfg.index_topk,
                                        -1,
                                    );
                                } else {
                                    let sc_off = (b * scores_stride * size_of::<f32>()) as u64;
                                    kernels.glue.apply_block_mask_f32(
                                        &mut cmd,
                                        (&scratch.scores, sc_off),
                                        (&scratch.cand_mask, (b * max_n_blocks) as u64),
                                        1,
                                        comp_len_b,
                                        cand_bs,
                                        cand_num_blocks_b[b],
                                    );
                                    any_masked = true;
                                }
                            }
                            if any_masked {
                                cmd.memory_barrier();
                            }
                        }

                        // 4e. Concurrent per-stream `active_topk` selection.
                        for b in 0..bsz {
                            let comp_len_b = self.states[b].layers[kv_src_local].index_k_len;
                            if comp_len_b == 0 {
                                continue;
                            }
                            if uses_cands
                                && !cand_all_valid_b[b]
                                && (cand_num_blocks_b[b] == 0 || cand_bs == 0)
                            {
                                continue;
                            }
                            let sc_off = (b * scores_stride * size_of::<f32>()) as u64;
                            kernels.dispatch_topk_f32_i32(
                                &mut cmd,
                                (&scratch.scores, sc_off),
                                (&scratch.active_topk, b as u64 * topk_tok_bytes),
                                1,
                                comp_len_b,
                                comp_len_b,
                                cfg.index_topk,
                                0,
                            );
                        }
                    } else {
                        kernels.glue.fill_i32(
                            &mut cmd,
                            (&scratch.active_topk, 0),
                            bsz * cfg.index_topk,
                            -1,
                        );
                        if is_cand_src {
                            cand_all_valid_b.fill(true);
                            cand_num_blocks_b.fill(0);
                        }
                    }
                    prof.mark(dev, &mut cmd, "3a_indexer")?;
                }

                // 4f. RoPE + append new compressed KV latents for streams with `new_latents_b[b]`.
                if any_new_latent {
                    let cpos_buf = if ratio == 1 {
                        &scratch.pos_ids
                    } else {
                        &scratch.cpos
                    };
                    if ratio == 1 {
                        kernels.dispatch_rope_partial(
                            &mut cmd,
                            (&scratch.comp_normed, 0),
                            (cos_buf, 0),
                            (sin_buf, 0),
                            (cpos_buf, 0),
                            bsz,
                            1,
                            hd,
                            rope_dim,
                            false,
                        );
                    } else {
                        for (b, &has_new) in new_latents_b.iter().enumerate() {
                            if !has_new {
                                continue;
                            }
                            kernels.dispatch_rope_partial(
                                &mut cmd,
                                (&scratch.comp_normed, b as u64 * row_bytes),
                                (cos_buf, 0),
                                (sin_buf, 0),
                                (cpos_buf, (b * size_of::<u32>()) as u64),
                                1,
                                1,
                                hd,
                                rope_dim,
                                false,
                            );
                        }
                    }
                    cmd.memory_barrier();
                    let half_d = (hd / 2) as u64;
                    let n_blk = (hd / 16) as u64;
                    for b in 0..bsz {
                        if !new_latents_b[b] {
                            continue;
                        }
                        let old_len = self.states[b].layers[kv_src_local].compress_len;
                        if kv_nvfp4 {
                            kernels.dispatch_quant_pack_nvfp4_b16_bf16(
                                &mut cmd,
                                (&scratch.comp_normed, b as u64 * row_bytes),
                                (
                                    &self.states[b].layers[kv_src_local].compress_kv_q,
                                    old_len as u64 * half_d,
                                ),
                                (
                                    &self.states[b].layers[kv_src_local].compress_kv_s,
                                    old_len as u64 * n_blk,
                                ),
                                1,
                                hd,
                            );
                        } else {
                            kernels.fused.copy_bytes_u32(
                                &mut cmd,
                                (&scratch.comp_normed, b as u64 * row_bytes),
                                (
                                    &self.states[b].layers[kv_src_local].compress_kv,
                                    old_len as u64 * row_bytes,
                                ),
                                row_bytes as usize,
                            );
                        }
                        self.states[b].layers[kv_src_local].compress_len = old_len + 1;
                    }
                }
            }

            // 5. Concurrent per-stream SWA ring update + Sparse Shared-KV Attention (`b in 0..B`).
            let topk_idx_row_bytes = (topk_idxs_stride * size_of::<i32>()) as u64;
            let kv_cat_q_stride = (kv_cat_stride * (hd / 2)) as u64;
            let kv_cat_s_stride = (kv_cat_stride * (hd / 16)) as u64;
            let kv_cat_bf16_stride = (kv_cat_stride * hd * size_of::<u16>()) as u64;

            for b in 0..bsz {
                if use_swa_nvfp4 {
                    kernels.fused.swa_quant_write_undo_nvfp4(
                        &mut cmd,
                        (&scratch.wkv_normed, b as u64 * row_bytes),
                        (&self.states[b].layers[li].window_kv_q, 0),
                        (&self.states[b].layers[li].window_kv_s, 0),
                        (&self.states[b].win_undo_q[li], 0),
                        (&self.states[b].win_undo_s[li], 0),
                        (&scratch.kv_cat_q, 0),
                        (&scratch.kv_cat_s, 0),
                        pos_b[b],
                        1,
                        win,
                        hd,
                        false,
                        0,
                        false,
                    );
                } else {
                    kernels.fused.swa_ring_write_undo_bf16(
                        &mut cmd,
                        (&scratch.wkv_normed, b as u64 * row_bytes),
                        (&self.states[b].layers[li].window_kv, 0),
                        (&self.states[b].win_undo[li], 0),
                        (&scratch.kv_cat, 0),
                        pos_b[b],
                        1,
                        win,
                        hd,
                        false,
                        0,
                        false,
                    );
                }
                if ratio == 0 {
                    let valid_b = (pos_b[b] + 1).min(win);
                    kernels.glue.fill_dense_kv_idxs(
                        &mut cmd,
                        (&scratch.topk_idxs, b as u64 * topk_idx_row_bytes),
                        1,
                        valid_b.max(1),
                        valid_b,
                        false,
                    );
                } else if !(kv_nvfp4 && hd == 512) {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    let comp_len_b = self.states[b].layers[kv_src_local].compress_len;
                    let n_comp_slots_b = if comp_len_b > 0 { cfg.index_topk } else { 0 };
                    let valid_b = (pos_b[b] + 1).min(win);
                    kernels.glue.build_swa_plus_topk_idxs_i32(
                        &mut cmd,
                        (&scratch.active_topk, b as u64 * topk_tok_bytes),
                        (&scratch.topk_idxs, b as u64 * topk_idx_row_bytes),
                        1,
                        pos_b[b],
                        win,
                        valid_b,
                        n_comp_slots_b,
                        comp_len_b,
                    );
                }
            }
            prof.mark(dev, &mut cmd, "3b_swa_update")?;
            cmd.memory_barrier();

            let mut attn_fused_inv_rope = false;
            if ratio == 0 {
                for b in 0..bsz {
                    let valid_b = (pos_b[b] + 1).min(win);
                    kernels.dispatch_sparse_kv_attn_sink(
                        &mut cmd,
                        (&scratch.q, b as u64 * q_tok_bytes),
                        (&self.states[b].layers[li].window_kv, 0),
                        (&scratch.topk_idxs, b as u64 * topk_idx_row_bytes),
                        lw.attn.attn_sink.as_binding(),
                        (&scratch.attn_o, b as u64 * q_tok_bytes),
                        1,
                        nh,
                        hd,
                        valid_b,
                        valid_b.max(1),
                        scale,
                    );
                }
            } else if kv_nvfp4 && hd == 512 {
                let kv_src_local = active_kv_source_local.expect("kv source active");
                let inv_rd = if rope_dim <= 64 { rope_dim } else { 0 };
                for b in 0..bsz {
                    let comp_len_b = self.states[b].layers[kv_src_local].compress_len;
                    let n_comp_slots_b = if comp_len_b > 0 { cfg.index_topk } else { 0 };
                    kernels.fast.sparse_kv_attn_direct_nvfp4_hd512_rope(
                        &mut cmd,
                        (&scratch.q, b as u64 * q_tok_bytes),
                        (&self.states[b].layers[li].window_kv_q, 0),
                        (&self.states[b].layers[li].window_kv_s, 0),
                        (&self.states[b].layers[li].window_kv_q, 0),
                        (&self.states[b].layers[li].window_kv_s, 0),
                        (&self.states[b].layers[kv_src_local].compress_kv_q, 0),
                        (&self.states[b].layers[kv_src_local].compress_kv_s, 0),
                        (&scratch.active_topk, b as u64 * topk_tok_bytes),
                        lw.attn.attn_sink.as_binding(),
                        (&scratch.attn_o, b as u64 * q_tok_bytes),
                        (cos_buf, 0),
                        (sin_buf, 0),
                        (&scratch.pos_ids, (b * size_of::<u32>()) as u64),
                        1,
                        nh,
                        pos_b[b],
                        win,
                        n_comp_slots_b,
                        comp_len_b,
                        false,
                        scale,
                        inv_rd,
                        bsz,
                    );
                }
                attn_fused_inv_rope = inv_rd > 0;
            } else {
                // Non-direct NVFP4 (`hd != 512`) or BF16 KV cache fallback: stage per-stream then attend.
                let kv_src_local = active_kv_source_local.expect("kv source active");
                let mut any_staged = false;
                for b in 0..bsz {
                    let comp_len_b = self.states[b].layers[kv_src_local].compress_len;
                    let n_comp_slots_b = if comp_len_b > 0 { cfg.index_topk } else { 0 };
                    if n_comp_slots_b == 0 {
                        continue;
                    }
                    let valid_b = (pos_b[b] + 1).min(win);
                    any_staged = true;
                    if kv_nvfp4 {
                        kernels.fused.stage_swa_and_gather_nvfp4(
                            &mut cmd,
                            (&self.states[b].layers[li].window_kv_q, 0),
                            (&self.states[b].layers[li].window_kv_s, 0),
                            (&self.states[b].layers[kv_src_local].compress_kv_q, 0),
                            (&self.states[b].layers[kv_src_local].compress_kv_s, 0),
                            (&scratch.active_topk, b as u64 * topk_tok_bytes),
                            (&scratch.kv_cat_q, b as u64 * kv_cat_q_stride),
                            (&scratch.kv_cat_s, b as u64 * kv_cat_s_stride),
                            valid_b,
                            n_comp_slots_b,
                            valid_b,
                            hd,
                            comp_len_b,
                        );
                    } else {
                        kernels.fused.stage_swa_and_gather_bf16(
                            &mut cmd,
                            (&self.states[b].layers[li].window_kv, 0),
                            (&self.states[b].layers[kv_src_local].compress_kv, 0),
                            (&scratch.active_topk, b as u64 * topk_tok_bytes),
                            (&scratch.kv_cat, b as u64 * kv_cat_bf16_stride),
                            valid_b,
                            n_comp_slots_b,
                            valid_b,
                            hd,
                            comp_len_b,
                        );
                    }
                }
                if any_staged {
                    cmd.memory_barrier();
                }
                for b in 0..bsz {
                    let comp_len_b = self.states[b].layers[kv_src_local].compress_len;
                    let n_comp_slots_b = if comp_len_b > 0 { cfg.index_topk } else { 0 };
                    let valid_b = (pos_b[b] + 1).min(win);
                    let kv_len_b = valid_b + n_comp_slots_b;
                    let max_k_b = kv_len_b.max(1);
                    if kv_nvfp4 {
                        let (kq, ks) = if n_comp_slots_b == 0 {
                            (
                                (&self.states[b].layers[li].window_kv_q, 0),
                                (&self.states[b].layers[li].window_kv_s, 0),
                            )
                        } else {
                            (
                                (&scratch.kv_cat_q, b as u64 * kv_cat_q_stride),
                                (&scratch.kv_cat_s, b as u64 * kv_cat_s_stride),
                            )
                        };
                        kernels.dispatch_sparse_kv_attn_sink_nvfp4(
                            &mut cmd,
                            (&scratch.q, b as u64 * q_tok_bytes),
                            kq,
                            ks,
                            (&scratch.topk_idxs, b as u64 * topk_idx_row_bytes),
                            lw.attn.attn_sink.as_binding(),
                            (&scratch.attn_o, b as u64 * q_tok_bytes),
                            1,
                            nh,
                            hd,
                            kv_len_b,
                            max_k_b,
                            scale,
                        );
                    } else {
                        let kv_buf = if n_comp_slots_b == 0 {
                            (&self.states[b].layers[li].window_kv, 0)
                        } else {
                            (&scratch.kv_cat, b as u64 * kv_cat_bf16_stride)
                        };
                        kernels.dispatch_sparse_kv_attn_sink(
                            &mut cmd,
                            (&scratch.q, b as u64 * q_tok_bytes),
                            kv_buf,
                            (&scratch.topk_idxs, b as u64 * topk_idx_row_bytes),
                            lw.attn.attn_sink.as_binding(),
                            (&scratch.attn_o, b as u64 * q_tok_bytes),
                            1,
                            nh,
                            hd,
                            kv_len_b,
                            max_k_b,
                            scale,
                        );
                    }
                }
            }
            prof.mark(dev, &mut cmd, "3c_sparse_attn")?;
            cmd.memory_barrier();

            // 6. Batched Post-Attention (`B` rows): optional inv RoPE -> grouped wo_a/wo_b ->
            //    fused `mhc_post_attn + mhc_pre_rmsnorm(ffn)` + overlapped `hc_ffn` Sinkhorn!
            if !attn_fused_inv_rope {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&scratch.attn_o, 0),
                    (cos_buf, 0),
                    (sin_buf, 0),
                    (&scratch.pos_ids, 0),
                    bsz,
                    nh,
                    hd,
                    rope_dim,
                    true,
                );
                cmd.memory_barrier();
            }
            kernels.run_grouped_wo(
                &mut cmd,
                &lw.attn.wo_a,
                &lw.attn.wo_b,
                &scratch.attn_o,
                &scratch.wo_proj,
                &scratch.wo_g_in,
                &scratch.wo_g_out,
                &scratch.sub_out,
                bsz,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
                prof.is_per_phase().then_some((dev.as_ref(), &mut prof)),
            )?;
            cmd.memory_barrier();

            // 7. Batched FFN/MoE (`B` rows): fuse `mhc_post_attn + mhc_pre_rmsnorm(ffn)` and
            //    overlap `hc_ffn` proj + Sinkhorn with MoE waves!
            let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
            let shared_in_sh_out = if can_fuse_mhc_hc4 {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&scratch.h, 0),
                    (&scratch.sub_out, 0),
                    (&scratch.sub_out, 0),
                    (&scratch.attn_post, 0),
                    (&scratch.attn_comb, 0),
                    (&scratch.attn_pre, 0),
                    lw.ffn_norm.as_binding(),
                    (&scratch.h_alt, 0),
                    (&scratch.x_in, 0),
                    bsz,
                    d,
                    false,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "4d_mhc_post_attn_and_ffn_pre")?;
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &engine.ones_hc_dim,
                    &scratch.h_alt,
                    &lw.hc_ffn,
                    &scratch.h_normed,
                    &scratch.mixes_bf16,
                    &scratch.mixes_f32,
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                let next_lru = engine
                    .layers
                    .get(li + 1)
                    .and_then(|nl| nl.ffn.expert_lru.as_ref());
                kernels.run_moe_inner(
                    dev,
                    &mut cmd,
                    &lw.ffn,
                    next_lru,
                    &engine.absvq_cbs,
                    &scratch.x_in,
                    &scratch.router_logits_bf16,
                    &scratch.router_logits_f32,
                    &mut scratch.topk_ids,
                    &scratch.topk_weights,
                    &scratch.csr,
                    &scratch.moe_hidden,
                    &scratch.sh_gate,
                    &scratch.sh_up,
                    &scratch.sh_act,
                    &scratch.sh_out,
                    &scratch.sub_out,
                    bsz,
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
                        &scratch.mixes_f32,
                        &scratch.ffn_pre,
                        &scratch.ffn_post,
                        &scratch.ffn_comb,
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
                    (&scratch.h, 0),
                    (&scratch.sub_out, 0),
                    (&scratch.attn_post, 0),
                    (&scratch.attn_comb, 0),
                    (&scratch.h_alt, 0),
                    bsz,
                    hc,
                    d,
                );
                prof.mark(dev, &mut cmd, "4d_mhc_post_attn")?;
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &engine.ones_hc_dim,
                    &scratch.h_alt,
                    &lw.hc_ffn,
                    &scratch.h_normed,
                    &scratch.mixes_bf16,
                    &scratch.mixes_f32,
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&scratch.h_alt, 0),
                    (&scratch.attn_pre, 0),
                    lw.ffn_norm.as_binding(),
                    (&scratch.pre_collapsed, 0),
                    (&scratch.x_in, 0),
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                prof.mark(dev, &mut cmd, "5a_mhc_ffn_proj_pre")?;
                cmd.memory_barrier();
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &lw.hc_ffn,
                    &scratch.mixes_f32,
                    &scratch.ffn_pre,
                    &scratch.ffn_post,
                    &scratch.ffn_comb,
                    bsz,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                let next_lru = engine
                    .layers
                    .get(li + 1)
                    .and_then(|nl| nl.ffn.expert_lru.as_ref());
                kernels.run_moe(
                    dev,
                    &mut cmd,
                    &lw.ffn,
                    next_lru,
                    &engine.absvq_cbs,
                    &scratch.x_in,
                    &scratch.router_logits_bf16,
                    &scratch.router_logits_f32,
                    &mut scratch.topk_ids,
                    &scratch.topk_weights,
                    &scratch.csr,
                    &scratch.moe_hidden,
                    &scratch.sh_gate,
                    &scratch.sh_up,
                    &scratch.sh_act,
                    &scratch.sh_out,
                    &scratch.sub_out,
                    bsz,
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
            if can_fuse_mhc_hc4 && li + 1 < n_local && engine.layers[li + 1].engram.is_none() {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&scratch.h_alt, 0),
                    (&scratch.sub_out, 0),
                    (&scratch.sh_out, 0),
                    (&scratch.ffn_post, 0),
                    (&scratch.ffn_comb, 0),
                    (&scratch.ffn_pre, 0),
                    engine.layers[li + 1].attn_norm.as_binding(),
                    (&scratch.h, 0),
                    (&scratch.x_in, 0),
                    bsz,
                    d,
                    shared_in_sh_out,
                    cfg.rms_norm_eps,
                );
                prev_fused_attn_pre = true;
            } else if can_fuse_mhc_hc4
                && li + 1 == n_local
                && let Some(ref norm_w) = engine.final_norm
            {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&scratch.h_alt, 0),
                    (&scratch.sub_out, 0),
                    (&scratch.sh_out, 0),
                    (&scratch.ffn_post, 0),
                    (&scratch.ffn_comb, 0),
                    (&scratch.ffn_pre, 0),
                    norm_w.as_binding(),
                    (&scratch.h, 0),
                    (&scratch.x_in, 0),
                    bsz,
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
                        (&scratch.h_alt, 0),
                        (&scratch.sub_out, 0),
                        (&scratch.sh_out, 0),
                        (&scratch.ffn_post, 0),
                        (&scratch.ffn_comb, 0),
                        (&scratch.h, 0),
                        bsz,
                        hc,
                        d,
                    );
                } else {
                    kernels.dispatch_mhc_post(
                        &mut cmd,
                        (&scratch.h_alt, 0),
                        (&scratch.sub_out, 0),
                        (&scratch.ffn_post, 0),
                        (&scratch.ffn_comb, 0),
                        (&scratch.h, 0),
                        bsz,
                        hc,
                        d,
                    );
                }
                prev_fused_attn_pre = false;
            }
            prof.mark(dev, &mut cmd, "8_mhc_post_ffn")?;
            cmd.memory_barrier();
        }

        // 8. Batched Final RMSNorm + LM Head (+ GPU argmax across all `B` streams).
        let final_pre_mix = if n_local > 0 {
            &scratch.ffn_pre
        } else {
            &scratch.pre_mix
        };
        let norm_w = engine
            .final_norm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("batch decode missing final_norm"))?;
        let head_w = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("batch decode missing head"))?;
        if !final_norm_fused {
            kernels.dispatch_mhc_pre_rmsnorm(
                &mut cmd,
                (&scratch.h, 0),
                (final_pre_mix, 0),
                norm_w.as_binding(),
                (&scratch.pre_collapsed, 0),
                (&scratch.x_in, 0),
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            cmd.memory_barrier();
        }
        kernels.dispatch_head_to_f32(
            &mut cmd,
            head_w,
            (&scratch.x_in, 0),
            (&scratch.logits_bf16, 0),
            (&scratch.logits_f32, 0),
            bsz,
        )?;
        cmd.memory_barrier();
        kernels.dispatch_argmax_f32(
            &mut cmd,
            (&scratch.logits_f32, 0),
            (&scratch.argmax_ids, 0),
            bsz,
            cfg.vocab_size,
        );
        prof.mark(dev, &mut cmd, "9_final_norm_and_lm_head")?;

        if prof.is_gpu_total() {
            let gpu_ms = cmd.commit_and_wait_gpu_secs()? * 1.0e3;
            eprintln!(
                "  [SIPHON_METAL_PROFILE=gpu] batch B={bsz} max_pos={max_pos} layers={n_local} gpu={gpu_ms:.3} ms ({:.2} tok/s agg)",
                (bsz as f64) * 1e3 / gpu_ms.max(1e-9)
            );
        } else {
            cmd.commit_and_wait()?;
        }
        prof.report(max_pos, bsz, n_local);
        drop(swa_rope_guard);
        drop(comp_rope_guard);

        for st in &mut self.states {
            st.seq_len += 1;
            st.last_snapshot = None;
        }
        let argmax_ids = scratch.argmax_ids.as_u32()[..bsz].to_vec();
        let logits_opt = if greedy_only {
            None
        } else {
            Some(scratch.logits_f32.as_f32()[..bsz * cfg.vocab_size].to_vec())
        };
        Ok((argmax_ids, logits_opt))
    }
}
