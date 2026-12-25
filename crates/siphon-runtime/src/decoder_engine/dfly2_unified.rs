//! Driver-agnostic GPU `DFly2.1` KV-share / Index-share speculative drafter runtime
//! parameterized over [`DeviceDriver`].
//!
//! Executes parallel block drafting via Laminar's canonical kernels:
//! - `laminar_dfly_mtp_fusion_bf16` + `eh_proj`
//! - `laminar_mla_sparse_kv_share_attn_sink_bf16` + `laminar_attn_sigmoid_gate_bf16`
//!   (sharing the target model's compressed MLA KV caches and latest sparse top-K indices!)
//! - `laminar_dfly_slot_scale_residual_bf16` (logit correction + scalar confidence head)
//! - Target's `lm_head` -> proposed draft tokens + per-slot confidence scores.

use std::{path::Path, time::Instant};

use anyhow::{Result, bail, ensure};
use siphon::{Dfly2Spec, SamplingParams};

use super::{
    common::DeviceEmbedTable,
    dfly2_cpu::Dfly2DraftOutput,
    driver::{BufSlice, DeviceDriver, DriverAlloc, KernelArgs, KernelId, KvStorage, LinearCtx},
    hy41_cpu::{read_bf16_at, read_f32_at, write_bf16_at},
    unified::{launch_add_inplace, launch_rmsnorm},
};
use crate::{
    host_sampling::sample_logits_host,
    linear_weights::{DeviceBuffer, LayerKvCache, LinearWeight},
    weight_loader::{DenseWeightQuant, ShardIndex},
    weight_loader_hy41::{Dfly2Weights, load_dfly2_weights_quantized},
};

/// Driver-agnostic GPU `DFly2.1` drafter state parameterized over device buffer `B`.
pub(super) struct Dfly2UnifiedState<B> {
    pub(super) spec: Dfly2Spec,
    weights: Dfly2Weights<B>,
    // Pre-allocated block-sized scratch buffers.
    draft_emb: B,
    target_h_b: B,
    mtp_cat: B,
    hidden: B,
    normed: B,
    sub_out: B,
    corr_out: B,
    out_hidden: B,
    out_conf: B,
    mlp_gate: B,
    mlp_up: B,
    mlp_act: B,
    logits_bf16: B,
    // Pre-allocated low-rank logit-correction scratch buffers (`[1, ...]`).
    lc_in: B,
    lc_gate: B,
    lc_up: B,
    lc_act: B,
    lc_feat: B,
    lc_delta: B,
    /// 8-byte GPU output buffer `[best_id: u32, conf_bits: u32]` for `DflyLcAddArgmaxConfBf16`.
    lc_res: B,
    // Pre-allocated MLA scratch buffers (eliminates per-layer allocs & 320 per-head syncs!).
    d_q: B,
    d_qa: B,
    d_qres: B,
    d_kv_a: B,
    d_q_abs: B,
    d_lat_out: B,
    d_attn: B,
    d_gate: B,
    d_gated: B,
    /// Grow-on-demand shared compressed KV buffer `[ctx_len + b, latent_dim]` BF16.
    d_shared_kv: B,
    /// Grow-on-demand pre-uploaded per-layer top-K index slab `[num_layers, b * max_total_k]` i32.
    d_draft_idx: B,
    /// Optional GPU-resident copy of BF16 `embed_tokens` (`[vocab, H]`) for zero-sync GPU-chained
    /// low-rank logit correction (`DflyLcEmbedNormConcatBf16` across all `max_drafts` slots in one
    /// single command buffer).
    lc_embed_bf16_gpu: Option<B>,
}

#[inline]
fn read_bf16_fast(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[off], bytes[off + 1]])) << 16)
}

impl<B: DeviceBuffer> Dfly2UnifiedState<B> {
    /// Loads a `DFly2.1` drafter checkpoint onto `driver`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DFly2.1 weights and pre-allocates all block, MLA, and low-rank LC scratch buffers"
    )]
    pub(super) fn load<D: DeviceDriver<Buf = B>>(
        driver: &mut D,
        dir: &Path,
        embed: Option<&DeviceEmbedTable<B>>,
        allow_gpu_lc_embed: bool,
        dense_quant: DenseWeightQuant,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let spec = Dfly2Spec::load(dir)?;
        let index = ShardIndex::open(dir)?;
        let alloc = DriverAlloc(driver);
        let weights = load_dfly2_weights_quantized(&index, &alloc, &spec, dense_quant)?;

        let b = spec.block_size;
        let h = spec.hidden_size;
        let inter = spec.intermediate_size;
        let vocab = spec.vocab_size;
        let n_q = spec.num_attention_heads;
        let qk_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
        let latent_dim = spec.kv_lora_rank + spec.qk_rope_head_dim;
        let qr = spec.q_lora_rank.unwrap_or(1);
        let (lc_inter, lc_rank) = weights
            .low_rank_lc
            .as_ref()
            .map_or((1, 1), |lc| (lc.inter_dim, lc.rank));

        let draft_emb = driver.alloc_zeros(b * h * 2)?;
        let target_h_b = driver.alloc_zeros(b * h * 2)?;
        let mtp_cat = driver.alloc_zeros(b * 2 * h * 2)?;
        let hidden = driver.alloc_zeros(b * h * 2)?;
        let normed = driver.alloc_zeros(b * h * 2)?;
        let sub_out = driver.alloc_zeros(b * h * 2)?;
        let corr_out = driver.alloc_zeros(b * h * 2)?;
        let out_hidden = driver.alloc_zeros(b * h * 2)?;
        let out_conf = driver.alloc_zeros(b * 4)?;
        let mlp_gate = driver.alloc_zeros(b * inter * 2)?;
        let mlp_up = driver.alloc_zeros(b * inter * 2)?;
        let mlp_act = driver.alloc_zeros(b * inter * 2)?;
        let logits_bf16 = driver.alloc_zeros((b - 1) * vocab * 2)?;
        let lc_in = driver.alloc_zeros(2 * h * 2)?;
        let lc_gate = driver.alloc_zeros(lc_inter * 2)?;
        let lc_up = driver.alloc_zeros(lc_inter * 2)?;
        let lc_act = driver.alloc_zeros(lc_inter * 2)?;
        let lc_feat = driver.alloc_zeros(lc_rank * 2)?;
        let lc_delta = driver.alloc_zeros(if weights.low_rank_lc.is_some() {
            vocab * 2
        } else {
            2
        })?;
        let lc_res = driver.alloc_zeros((b + 1) * 8)?;
        let lc_embed_bf16_gpu = if allow_gpu_lc_embed
            && weights.low_rank_lc.is_some()
            && driver.has_kernel(KernelId::DflyLcEmbedNormConcatBf16)
            && let Some(DeviceEmbedTable::Host(crate::weight_loader::HostEmbedTable::Bf16 {
                data,
                ..
            })) = embed
            && data.len() <= 2 * 1024 * 1024 * 1024
        {
            Some(driver.upload_bytes(data)?)
        } else {
            None
        };
        let d_q = driver.alloc_zeros(b * n_q * qk_dim * 2)?;
        let d_qa = driver.alloc_zeros(b * qr * 2)?;
        let d_qres = driver.alloc_zeros(b * qr * 2)?;
        let d_kv_a = driver.alloc_zeros(b * latent_dim * 2)?;
        let d_q_abs = driver.alloc_zeros(b * n_q * latent_dim * 2)?;
        let d_lat_out = driver.alloc_zeros(b * n_q * spec.kv_lora_rank * 2)?;
        let d_attn = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;
        let d_gate = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;
        let d_gated = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;
        let d_shared_kv = driver.alloc_zeros((4096 + b) * latent_dim * 2)?;
        let init_idx_stride = (spec.index_topk + b) * b * 4;
        let d_draft_idx = driver.alloc_zeros(spec.num_layers * init_idx_stride.max(256))?;
        driver.sync()?;

        eprintln!(
            "[{}] loaded DFly2.1 drafter ({} layers, block={}, target_kv={:?}, own_lm_head={}, low_rank_lc={}, sample_from_anchor={}, {:.2} MiB) in {:.2}s",
            driver.caps().backend_name,
            spec.num_layers,
            spec.block_size,
            spec.target_kv_layers,
            weights.own_lm_head.is_some(),
            weights.low_rank_lc.is_some(),
            spec.sample_from_anchor,
            weights.total_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            spec,
            weights,
            draft_emb,
            target_h_b,
            mtp_cat,
            hidden,
            normed,
            sub_out,
            corr_out,
            out_hidden,
            out_conf,
            mlp_gate,
            mlp_up,
            mlp_act,
            logits_bf16,
            lc_in,
            lc_gate,
            lc_up,
            lc_act,
            lc_feat,
            lc_delta,
            lc_res,
            d_q,
            d_qa,
            d_qres,
            d_kv_a,
            d_q_abs,
            d_lat_out,
            d_attn,
            d_gate,
            d_gated,
            d_shared_kv,
            d_draft_idx,
            lc_embed_bf16_gpu,
        })
    }

    #[inline]
    pub(super) const fn total_bytes(&self) -> usize {
        self.weights.total_bytes
    }

    /// Runs one `DFly2.1` parallel block draft round on GPU sharing target MLA KV caches and
    /// latest sparse top-K indices.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "full GPU DFly2.1 draft round: mtp_fusion -> shared-KV MLA layers -> logit_correction + confidence_head -> target lm_head"
    )]
    pub(super) fn draft_block<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        embed: &DeviceEmbedTable<B>,
        lm_head: &LinearWeight<B>,
        target_kv: &KvStorage<B>,
        target_anchor_hidden: &[u8],
        target_anchor_hidden_gpu: Option<&B>,
        slot: usize,
        pos_anchor: usize,
        global_base: usize,
        anchor_tok: u32,
        has_host_offload: bool,
        sampling: &SamplingParams,
        rng: &mut u64,
        need_logits: bool,
    ) -> Result<Dfly2DraftOutput> {
        let prof = std::env::var("SIPHON_DFLY2_PROFILE").ok().as_deref() == Some("1");
        let t_total = Instant::now();
        let cfg = &self.spec;
        let b = cfg.block_size;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let n_q = cfg.num_attention_heads;
        let qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let latent_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let lctx = LinearCtx::default();

        let mut keep_alive: Vec<B> = Vec::new();
        // 1. Gather `[anchor_tok, mask_token_id, ...]` embeddings + broadcast target anchor hidden.
        let mut blk_toks = vec![cfg.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        let mut host_emb_opt: Option<Vec<u8>> = None;
        match embed {
            DeviceEmbedTable::Host(host_embed) => {
                let mut emb_bytes = vec![0u8; b * h * 2];
                host_embed.gather_rows_to_bf16_bytes(&blk_toks, None, None, &mut emb_bytes)?;
                driver.copy_htod(&emb_bytes, &mut self.draft_emb, 0)?;
                host_emb_opt = Some(emb_bytes);
            }
            DeviceEmbedTable::GpuNvfp4(emb) => {
                let tok_bytes: Vec<u8> = blk_toks.iter().flat_map(|t| t.to_le_bytes()).collect();
                let d_toks = driver.upload_bytes(&tok_bytes)?;
                let mut a = KernelArgs::new();
                a.buf(&d_toks)
                    .buf(&emb.w_u8)
                    .buf(&emb.sc_u8)
                    .buf(&self.draft_emb)
                    .f32(emb.gs2)
                    .f32(eps)
                    .u32(h as u32)
                    .u32(b as u32)
                    .u32(0);
                driver.launch_kernel(
                    KernelId::EmbedNvfp4Bf16,
                    [b as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &a,
                )?;
                keep_alive.push(d_toks);
            }
        }
        ensure!(
            target_anchor_hidden_gpu.is_some_and(|g| g.byte_len() >= h * 2)
                || target_anchor_hidden.len() >= h * 2,
            "DFly2.1 requires target anchor hidden ({} bytes)",
            h * 2
        );

        let use_gpu_lc_chain_early = !need_logits
            && sampling.is_greedy()
            && self.weights.low_rank_lc.is_some()
            && self.lc_embed_bf16_gpu.is_some()
            && driver.has_kernel(KernelId::DflyLcAddArgmaxConfBf16)
            && driver.has_kernel(KernelId::DflyLcEmbedNormConcatBf16);
        if use_gpu_lc_chain_early {
            let mut seed8 = [0u8; 8];
            seed8[0..4].copy_from_slice(&anchor_tok.to_le_bytes());
            driver.copy_htod(&seed8, &mut self.lc_res, 0)?;
        }

        // 2. MTP fusion -> initial draft block hidden `[b, H]` (zero host sync when GPU kernel available!).
        if let Some(ref slot_gates) = self.weights.mtp_slot_gates {
            // AngelSpec `MTPFusion` (`fuse012` / `slot0`):
            //   f = eh_proj(enorm(E(anchor_tok)) :: hnorm(h_prev))
            //   hidden[s] = E(blk_toks[s]) + slot_gates[s] * f   (for s < slot_gates.len())
            if let Some(anchor_gpu) = target_anchor_hidden_gpu {
                driver.copy_dtod(anchor_gpu, 0, &mut self.target_h_b, 0, h * 2)?;
            } else {
                driver.copy_htod(&target_anchor_hidden[..h * 2], &mut self.target_h_b, 0)?;
            }
            let mut fa = KernelArgs::new();
            fa.buf(&self.draft_emb)
                .buf(&self.target_h_b)
                .buf(&self.weights.enorm)
                .buf(&self.weights.hnorm)
                .buf(&self.weights.gate_e)
                .buf(&self.weights.gate_h)
                .buf(&self.mtp_cat)
                .u32(1)
                .u32(h as u32)
                .f32(eps)
                .f32(1.0)
                .f32(1.0);
            driver.launch_kernel(KernelId::DflyMtpFusionBf16, [1, 1, 1], [256, 1, 1], 0, &fa)?;
            let _ = driver.linear(
                BufSlice::range(&self.mtp_cat, 0, 2 * h * 2),
                &self.weights.eh_proj,
                BufSlice::range(&self.sub_out, 0, h * 2),
                1,
                false,
                lctx,
            )?;
            if let Some((ref gates_gpu, n_gated)) = self.weights.mtp_slot_gates_gpu
                && driver.has_kernel(KernelId::DflyMtpSlotAddBf16)
            {
                let mut sa = KernelArgs::new();
                sa.buf(&self.draft_emb)
                    .buf(&self.sub_out)
                    .buf(gates_gpu)
                    .buf(&self.hidden)
                    .u32(b as u32)
                    .u32(n_gated.min(b) as u32)
                    .u32(h as u32);
                driver.launch_kernel(
                    KernelId::DflyMtpSlotAddBf16,
                    [b as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &sa,
                )?;
            } else {
                let mut h_fused = vec![0u8; h * 2];
                driver.copy_dtoh(&self.sub_out, 0, &mut h_fused)?;
                let mut h_init = if let Some(v) = host_emb_opt {
                    v
                } else {
                    let mut v = vec![0u8; b * h * 2];
                    driver.copy_dtoh(&self.draft_emb, 0, &mut v)?;
                    v
                };
                for (s, g) in slot_gates.iter().enumerate().take(b) {
                    for (d, &gv) in g.iter().enumerate().take(h) {
                        let cur = read_bf16_at(&h_init, s * h + d);
                        let f = read_bf16_at(&h_fused, d);
                        write_bf16_at(&mut h_init, s * h + d, gv.mul_add(f, cur));
                    }
                }
                driver.copy_htod(&h_init, &mut self.hidden, 0)?;
            }
        } else {
            if let Some(anchor_gpu) = target_anchor_hidden_gpu {
                for s in 0..b {
                    driver.copy_dtod(anchor_gpu, 0, &mut self.target_h_b, s * h * 2, h * 2)?;
                }
            } else {
                let mut h_bc = vec![0u8; b * h * 2];
                for s in 0..b {
                    h_bc[s * h * 2..(s + 1) * h * 2]
                        .copy_from_slice(&target_anchor_hidden[..h * 2]);
                }
                driver.copy_htod(&h_bc, &mut self.target_h_b, 0)?;
            }

            let mut fa = KernelArgs::new();
            fa.buf(&self.draft_emb)
                .buf(&self.target_h_b)
                .buf(&self.weights.enorm)
                .buf(&self.weights.hnorm)
                .buf(&self.weights.gate_e)
                .buf(&self.weights.gate_h)
                .buf(&self.mtp_cat)
                .u32(b as u32)
                .u32(h as u32)
                .f32(eps)
                .f32(1.0)
                .f32(1.0);
            driver.launch_kernel(
                KernelId::DflyMtpFusionBf16,
                [b as u32, 1, 1],
                [256, 1, 1],
                0,
                &fa,
            )?;
            let _ = driver.linear(
                BufSlice::full(&self.mtp_cat),
                &self.weights.eh_proj,
                BufSlice::full(&self.hidden),
                b,
                false,
                lctx,
            )?;
        }

        // 3. Build all draft layers' shared top-K index tables BEFORE the 5-layer GPU loop
        //    so MTP fusion + index build + all 5 DFly2.1 layers execute in ONE unbroken GPU
        //    command buffer with ZERO host syncs!
        let KvStorage::Monolithic(ref caches) = *target_kv else {
            bail!("DFly2.1 requires monolithic target KV storage");
        };
        let ctx_len = pos_anchor + 1;
        let needed_kv_bytes = (ctx_len + b) * latent_dim * 2;
        if needed_kv_bytes > self.d_shared_kv.byte_len() {
            self.d_shared_kv = driver.alloc_zeros(needed_kv_bytes.next_power_of_two())?;
        }
        let mut layer_idx_meta: Vec<(usize, usize, usize)> =
            Vec::with_capacity(self.weights.layers.len());
        let align = (driver.caps().min_storage_offset_align as usize).max(4);
        let can_build_idx_gpu = driver.has_kernel(KernelId::DflyBuildDraftIdxI32)
            && (0..self.weights.layers.len()).all(|dl_idx| {
                let idx_layer = cfg.target_index_layers[dl_idx];
                matches!(
                    &caches[idx_layer],
                    LayerKvCache::MlaBf16 {
                        last_chunk_topk_gpu,
                        last_chunk_topk_gpu_identity,
                        ..
                    } if last_chunk_topk_gpu_identity.get(slot).copied().unwrap_or(false)
                        || last_chunk_topk_gpu.get(slot).and_then(Option::as_ref).is_some()
                )
            });

        if can_build_idx_gpu {
            let mut total_idx_bytes = 0usize;
            for dl_idx in 0..self.weights.layers.len() {
                let idx_layer = cfg.target_index_layers[dl_idx];
                let LayerKvCache::MlaBf16 {
                    last_chunk_topk_width,
                    last_chunk_topk_gpu_identity,
                    ..
                } = &caches[idx_layer]
                else {
                    unreachable!();
                };
                let is_id = last_chunk_topk_gpu_identity
                    .get(slot)
                    .copied()
                    .unwrap_or(false);
                let ctx_k_len = if is_id {
                    ctx_len.min(cfg.index_topk)
                } else {
                    last_chunk_topk_width
                        .get(slot)
                        .copied()
                        .unwrap_or(ctx_len)
                        .min(cfg.index_topk)
                };
                let total_k = ctx_k_len + b;
                let off = total_idx_bytes.div_ceil(align) * align;
                let byte_len = b * total_k * 4;
                total_idx_bytes = off + byte_len;
                layer_idx_meta.push((total_k, off, byte_len));
            }
            if total_idx_bytes > self.d_draft_idx.byte_len() {
                self.d_draft_idx = driver.alloc_zeros(total_idx_bytes.next_power_of_two())?;
            }
            for dl_idx in 0..self.weights.layers.len() {
                let idx_layer = cfg.target_index_layers[dl_idx];
                let LayerKvCache::MlaBf16 {
                    last_chunk_topk_width,
                    last_chunk_topk_gpu,
                    last_chunk_topk_gpu_row,
                    last_chunk_topk_gpu_identity,
                    ..
                } = &caches[idx_layer]
                else {
                    unreachable!();
                };
                let is_id = last_chunk_topk_gpu_identity
                    .get(slot)
                    .copied()
                    .unwrap_or(false);
                let (total_k, idx_off, idx_len) = layer_idx_meta[dl_idx];
                let ctx_k_len = total_k - b;
                let stride = last_chunk_topk_width
                    .get(slot)
                    .copied()
                    .unwrap_or(ctx_k_len);
                let row_idx = last_chunk_topk_gpu_row.get(slot).copied().unwrap_or(0);
                // When `is_id`, `ctx_topk` is never dereferenced; pass `lc_res` as a valid dummy binding.
                let src_buf = if is_id {
                    &self.lc_res
                } else {
                    last_chunk_topk_gpu[slot]
                        .as_ref()
                        .expect("GPU top-K slab present")
                };
                let mut bi = KernelArgs::new();
                bi.buf(src_buf)
                    .slice(BufSlice::range(&self.d_draft_idx, idx_off, idx_len))
                    .u32(b as u32)
                    .u32(ctx_len as u32)
                    .u32(ctx_k_len as u32)
                    .u32(row_idx as u32)
                    .u32(stride as u32)
                    .u32(u32::from(cfg.causal_block))
                    .u32(u32::from(is_id));
                driver.launch_kernel(
                    KernelId::DflyBuildDraftIdxI32,
                    [b as u32, 1, 1],
                    [128, 1, 1],
                    0,
                    &bi,
                )?;
            }
        } else {
            let mut all_idx_bytes: Vec<u8> = Vec::new();
            for dl_idx in 0..self.weights.layers.len() {
                let idx_layer = cfg.target_index_layers[dl_idx];
                let LayerKvCache::MlaBf16 {
                    last_topk: ref target_topk,
                    ..
                } = caches[idx_layer]
                else {
                    bail!("DFly2.1 target_index_layer {idx_layer} is not MlaBf16");
                };
                let ctx_idx = target_topk.get(slot).map_or(&[][..], Vec::as_slice);
                let ctx_k_len = ctx_idx.len().min(cfg.index_topk);
                let total_k = ctx_k_len + b;
                let off = all_idx_bytes.len().div_ceil(align) * align;
                all_idx_bytes.resize(off, 0u8);
                let byte_len = b * total_k * 4;
                all_idx_bytes.reserve(byte_len);
                for s in 0..b {
                    for &idx in &ctx_idx[..ctx_k_len] {
                        let v = if let Ok(uidx) = usize::try_from(idx)
                            && uidx < ctx_len
                        {
                            idx
                        } else {
                            -1i32
                        };
                        all_idx_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    let draft_lim = if cfg.causal_block { s + 1 } else { b };
                    for j in 0..b {
                        let v = if j < draft_lim {
                            i32::try_from(ctx_len + j).unwrap_or(i32::MAX)
                        } else {
                            -1i32
                        };
                        all_idx_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                layer_idx_meta.push((total_k, off, byte_len));
            }
            if all_idx_bytes.len() > self.d_draft_idx.byte_len() {
                self.d_draft_idx = driver.alloc_zeros(all_idx_bytes.len().next_power_of_two())?;
            }
            if !all_idx_bytes.is_empty() {
                driver.copy_htod(&all_idx_bytes, &mut self.d_draft_idx, 0)?;
            }
        }

        let ctx_bytes = ctx_len * latent_dim * 2;
        let scale = 1.0 / (qk_dim as f32).sqrt();
        for (dl_idx, lw) in self.weights.layers.iter().enumerate() {
            let kv_layer = cfg.target_kv_layers[dl_idx];
            let LayerKvCache::MlaBf16 {
                kv: ref target_kv_buf,
                ..
            } = caches[kv_layer]
            else {
                bail!("DFly2.1 target_kv_layer {kv_layer} is not MlaBf16");
            };
            let (total_k, idx_off, idx_len) = layer_idx_meta[dl_idx];

            launch_rmsnorm(
                driver,
                BufSlice::full(&self.hidden),
                &lw.input_norm,
                &self.normed,
                eps,
                h,
                b,
                0,
            )?;

            let mla = &lw.mla;
            // Concurrent Wave 1: launch `gate_proj`, `kv_a_proj_with_mqa`, and `q_a_proj`
            // together (all read `self.normed` only, disjoint outputs) so Metal 4's concurrent
            // encoder overlaps small-N `q_a`/`kv_a` with `gate_proj`!
            if let Some(ref wg) = mla.gate_proj {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    wg,
                    BufSlice::full(&self.d_gate),
                    b,
                    false,
                    lctx,
                )?;
            }
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                &mla.kv_a_proj_with_mqa,
                BufSlice::full(&self.d_kv_a),
                b,
                false,
                lctx,
            )?;
            if let (Some(qr), Some(qa), Some(qn)) = (
                cfg.q_lora_rank,
                mla.q_a_proj.as_ref(),
                mla.q_a_norm.as_ref(),
            ) {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    qa,
                    BufSlice::full(&self.d_qa),
                    b,
                    false,
                    lctx,
                )?;
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.d_qa),
                    qn,
                    &self.d_qres,
                    eps,
                    qr,
                    b,
                    0,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&self.d_qres),
                    &mla.q_b_proj,
                    BufSlice::full(&self.d_q),
                    b,
                    false,
                    lctx,
                )?;
            } else {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &mla.q_b_proj,
                    BufSlice::full(&self.d_q),
                    b,
                    false,
                    lctx,
                )?;
            }

            // Copy target KV async and fuse KV norm + interleaved RoPE + Q_rot directly on GPU
            // (ZERO `copy_dtoh`, ZERO `copy_htod`!).
            driver.copy_dtod(
                target_kv_buf,
                global_base * latent_dim * 2,
                &mut self.d_shared_kv,
                0,
                ctx_bytes,
            )?;
            let mut prep = KernelArgs::new();
            prep.buf(&self.d_q)
                .buf(&self.d_kv_a)
                .buf(&mla.kv_a_norm)
                .buf(&self.d_shared_kv)
                .buf(&self.d_q_abs)
                .u32(b as u32)
                .u32(n_q as u32)
                .u32(cfg.kv_lora_rank as u32)
                .u32(cfg.qk_nope_head_dim as u32)
                .u32(cfg.qk_rope_head_dim as u32)
                .u32(ctx_len as u32)
                .u32(ctx_len as u32)
                .f32(eps)
                .f32(cfg.rope_theta as f32);
            driver.launch_kernel(
                KernelId::MlaKvRopePrepBf16,
                [(n_q + 1) as u32, b as u32, 1],
                [128, 1, 1],
                0,
                &prep,
            )?;

            // Single batched GPU dispatch for all `n_q` heads: `d_q @ w_kc_t -> d_q_abs[.., :kv_lora]`.
            let mut kc_a = KernelArgs::new();
            kc_a.buf(&self.d_q)
                .buf(&mla.w_kc_t)
                .buf(&self.d_q_abs)
                .u32(b as u32)
                .u32(n_q as u32)
                .u32(cfg.kv_lora_rank as u32)
                .u32(cfg.qk_nope_head_dim as u32)
                .u32(qk_dim as u32)
                .u32(latent_dim as u32);
            driver.launch_kernel(
                KernelId::BmmStridedBf16,
                [
                    (cfg.kv_lora_rank as u32).div_ceil(4),
                    n_q as u32,
                    (b as u32).div_ceil(8),
                ],
                [128, 1, 1],
                0,
                &kc_a,
            )?;

            // Shared target top-K indices + draft block keys -> GPU `laminar_mla_sparse_kv_share_attn_sink_bf16`.
            let mut ma = KernelArgs::new();
            ma.buf(&self.d_q_abs)
                .buf(&self.d_shared_kv)
                .slice(BufSlice::range(&self.d_draft_idx, idx_off, idx_len))
                .buf(&mla.sinks)
                .buf(&self.d_lat_out)
                .u32(b as u32)
                .u32(n_q as u32)
                .u32(latent_dim as u32)
                .u32(cfg.kv_lora_rank as u32)
                .u32((ctx_len + b) as u32)
                .u32(total_k as u32)
                .u32(0)
                .u32(0)
                .f32(scale);
            driver.launch_kernel(
                KernelId::MlaSparseKvShareAttnSinkBf16,
                [n_q as u32, b as u32, 1],
                [128, 1, 1],
                0,
                &ma,
            )?;

            // Single batched GPU dispatch for all `n_q` heads: `d_lat_out @ w_vc -> d_attn`.
            let mut vc_a = KernelArgs::new();
            vc_a.buf(&self.d_lat_out)
                .buf(&mla.w_vc)
                .buf(&self.d_attn)
                .u32(b as u32)
                .u32(n_q as u32)
                .u32(cfg.v_head_dim as u32)
                .u32(cfg.kv_lora_rank as u32)
                .u32(cfg.kv_lora_rank as u32)
                .u32(cfg.v_head_dim as u32);
            driver.launch_kernel(
                KernelId::BmmStridedBf16,
                [
                    (cfg.v_head_dim as u32).div_ceil(4),
                    n_q as u32,
                    (b as u32).div_ceil(8),
                ],
                [128, 1, 1],
                0,
                &vc_a,
            )?;
            if mla.gate_proj.is_some() {
                let n_elems = (b * n_q * cfg.v_head_dim) as u32;
                let mut ga = KernelArgs::new();
                ga.buf(&self.d_attn)
                    .buf(&self.d_gate)
                    .buf(&self.d_gated)
                    .u32(n_elems);
                driver.launch_kernel(
                    KernelId::AttnSigmoidGateBf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &ga,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&self.d_gated),
                    &mla.o_proj,
                    BufSlice::full(&self.sub_out),
                    b,
                    false,
                    lctx,
                )?;
            } else {
                let _ = driver.linear(
                    BufSlice::full(&self.d_attn),
                    &mla.o_proj,
                    BufSlice::full(&self.sub_out),
                    b,
                    false,
                    lctx,
                )?;
            }
            if let Some(ref pn) = lw.post_attn_norm {
                if !driver.try_launch_rmsnorm_add_inplace(
                    BufSlice::full(&self.sub_out),
                    pn,
                    BufSlice::full(&self.hidden),
                    eps,
                    h,
                    b,
                    0,
                )? {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.sub_out),
                        pn,
                        &self.normed,
                        eps,
                        h,
                        b,
                        0,
                    )?;
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.hidden),
                        BufSlice::full(&self.normed),
                        b * h,
                    )?;
                }
            } else {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.hidden),
                    BufSlice::full(&self.sub_out),
                    b * h,
                )?;
            }

            // Dense SwiGLU FFN (use fused NVFP4 gate+up+SwiGLU when both projections are NVFP4).
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.hidden),
                &lw.pre_ffn_norm,
                &self.normed,
                eps,
                h,
                b,
                0,
            )?;
            let fused_gu = if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu)) =
                (&lw.mlp_gate, &lw.mlp_up)
            {
                driver.linear_nvfp4_gate_up_swiglu(
                    BufSlice::full(&self.normed),
                    wg,
                    wu,
                    BufSlice::full(&self.mlp_act),
                    b,
                    lctx,
                )?
            } else {
                false
            };
            if !fused_gu {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &lw.mlp_gate,
                    BufSlice::full(&self.mlp_gate),
                    b,
                    false,
                    lctx,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &lw.mlp_up,
                    BufSlice::full(&self.mlp_up),
                    b,
                    false,
                    lctx,
                )?;
                let n_ffn = (b * cfg.intermediate_size) as u32;
                let mut sw = KernelArgs::new();
                sw.buf(&self.mlp_gate)
                    .buf(&self.mlp_up)
                    .buf(&self.mlp_act)
                    .u32(n_ffn);
                driver.launch_kernel(
                    KernelId::SwigluBf16,
                    [n_ffn.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &sw,
                )?;
            }
            let _ = driver.linear(
                BufSlice::full(&self.mlp_act),
                &lw.mlp_down,
                BufSlice::full(&self.sub_out),
                b,
                false,
                lctx,
            )?;
            if let Some(ref pn) = lw.post_ffn_norm {
                if !driver.try_launch_rmsnorm_add_inplace(
                    BufSlice::full(&self.sub_out),
                    pn,
                    BufSlice::full(&self.hidden),
                    eps,
                    h,
                    b,
                    0,
                )? {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.sub_out),
                        pn,
                        &self.normed,
                        eps,
                        h,
                        b,
                        0,
                    )?;
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.hidden),
                        BufSlice::full(&self.normed),
                        b * h,
                    )?;
                }
            } else {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.hidden),
                    BufSlice::full(&self.sub_out),
                    b * h,
                )?;
            }
        }

        // 4. Final norm + logit correction + confidence head + LM head.
        let n_draft = b - 1;
        let vocab = cfg.vocab_size;
        let active_lm_head = self.weights.own_lm_head.as_ref().unwrap_or(lm_head);
        let slot_off = std::env::var("SIPHON_DFLY2_SLOT_OFFSET")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(usize::from(!cfg.sample_from_anchor))
            .min(1);

        if let Some(ref lc) = self.weights.low_rank_lc {
            // Bundled Hy4.1-flash DFly2.1 path:
            //   1. `out_hidden = final_norm(hidden)` (`[b, H]`)
            //   2. `base_logits = active_lm_head(out_hidden[slot_off..slot_off+max_drafts])`
            //   3. Autoregressive slot-by-slot low-rank logit correction + confidence gating:
            //      `lc_feat_k = down_proj(SwiGLU(gate_proj, up_proj, hidden_norm(h_k) :: embed_norm(E(prev))))`
            //      `logits_k = base_logits_k + slot_scale[k] * out_proj(lc_feat_k)`
            //      `conf_k   = sigmoid(dot(conf_w, [h_k, lc_feat_k]) + conf_bias)`
            // Default to adaptive confidence-gated drafting:
            // - Host-offloaded MoE (e.g., 32 GiB GPU + DDR5 CPU-MoE): `max_drafts=3, conf=0.85`
            //   keeps target verify inside one `BM=4` tile and bounds extra DDR5 cold-miss experts.
            // - 100% GPU (e.g., Apple M5 Max 128 GiB / high-VRAM GPU): `max_drafts=5, conf=0.70`
            //   maximizes accepted tokens/round (`~5.25 tok/round` -> `~50 tok/s`).
            let default_max_drafts = if has_host_offload { 3 } else { 5 };
            let default_conf_thresh = if has_host_offload { 0.85_f32 } else { 0.70_f32 };
            let max_drafts = std::env::var("SIPHON_DFLY2_MAX_DRAFTS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(default_max_drafts)
                .clamp(1, n_draft);
            let conf_thresh = std::env::var("SIPHON_DFLY2_CONF_THRESH")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(default_conf_thresh);

            launch_rmsnorm(
                driver,
                BufSlice::full(&self.hidden),
                &self.weights.final_norm,
                &self.out_hidden,
                eps,
                h,
                b,
                0,
            )?;

            let out_byte_off = slot_off * h * 2;
            let need_zero_base =
                out_byte_off != 0 && matches!(active_lm_head, LinearWeight::Nvfp4(_));
            let out_slice =
                if !need_zero_base && driver.caps().is_storage_offset_aligned(out_byte_off) {
                    BufSlice::range(&self.out_hidden, out_byte_off, max_drafts * h * 2)
                } else if need_zero_base {
                    driver.copy_dtod(
                        &self.out_hidden,
                        out_byte_off,
                        &mut self.sub_out,
                        0,
                        max_drafts * h * 2,
                    )?;
                    BufSlice::range(&self.sub_out, 0, max_drafts * h * 2)
                } else {
                    let mut tmp = vec![0u8; max_drafts * h * 2];
                    driver.copy_dtoh(&self.out_hidden, out_byte_off, &mut tmp)?;
                    driver.copy_htod(&tmp, &mut self.sub_out, 0)?;
                    BufSlice::range(&self.sub_out, 0, max_drafts * h * 2)
                };
            let _ = driver.linear(
                out_slice,
                active_lm_head,
                BufSlice::range(&self.logits_bf16, 0, max_drafts * vocab * 2),
                max_drafts,
                false,
                lctx,
            )?;

            // Pre-normalize only the active `max_drafts` slot hiddens through `lc.hidden_norm`.
            let hnorm_in = if driver.caps().is_storage_offset_aligned(out_byte_off) {
                BufSlice::range(&self.out_hidden, out_byte_off, max_drafts * h * 2)
            } else {
                BufSlice::range(&self.sub_out, 0, max_drafts * h * 2)
            };
            launch_rmsnorm(
                driver,
                hnorm_in,
                &lc.hidden_norm,
                &self.normed,
                eps,
                h,
                max_drafts,
                0,
            )?;

            let disable_lc = std::env::var("SIPHON_DFLY2_DISABLE_LC").ok().as_deref() == Some("1");
            let want_host_logits = need_logits || sampling.temperature > 0.0;
            let use_gpu_lc_argmax = !want_host_logits
                && driver.has_kernel(KernelId::DflyLcAddArgmaxConfBf16)
                && driver.caps().is_storage_offset_aligned(vocab * 2)
                && driver.caps().is_storage_offset_aligned(h * 2);

            let (mut h_out_hidden, mut h_base_lg) = if use_gpu_lc_argmax {
                (Vec::new(), Vec::new())
            } else {
                let mut oh = vec![0u8; b * h * 2];
                driver.copy_dtoh(&self.out_hidden, 0, &mut oh)?;
                let mut bl = vec![0u8; max_drafts * vocab * 2];
                driver.copy_dtoh(&self.logits_bf16, 0, &mut bl)?;
                (oh, bl)
            };

            let t_lc = Instant::now();
            let mut draft_logits = if want_host_logits {
                Vec::with_capacity(max_drafts * vocab)
            } else {
                Vec::new()
            };
            let mut draft_tokens = Vec::with_capacity(max_drafts);
            let mut confidences = vec![0.0_f32; b];
            let mut prev_tok = anchor_tok;
            let mut h_prev_emb = vec![0u8; h * 2];
            let mut h_delta = Vec::new();
            let mut h_lc_feat = Vec::new();
            let mut slot_logits_tmp = if want_host_logits {
                vec![0.0_f32; vocab]
            } else {
                Vec::new()
            };
            let has_conf = !self.weights.conf_w_f32.is_empty();
            let conf_lc_rank = if self.weights.conf_w_f32.len() >= h + lc.rank {
                lc.rank
            } else {
                0
            };

            if use_gpu_lc_chain_early {
                // Zero-sync GPU-chained LC loop: ALL `max_drafts` slots execute in the SAME
                // unbroken GPU command buffer as the 5-layer backbone + `own_lm_head` (0
                // intermediate flushes, 1 single `max_drafts * 8`-byte readback at the end!).
                let emb_gpu = self
                    .lc_embed_bf16_gpu
                    .as_ref()
                    .expect("lc_embed_bf16_gpu checked");
                for k in 0..max_drafts {
                    let scale = if disable_lc {
                        0.0
                    } else {
                        lc.slot_scale_f32.get(k).copied().unwrap_or(1.0)
                    };
                    if scale != 0.0 || has_conf {
                        let mut ea = KernelArgs::new();
                        ea.buf(&self.lc_res)
                            .buf(emb_gpu)
                            .buf(&lc.embed_norm)
                            .buf(&self.normed)
                            .buf(&self.lc_in)
                            .u32(k as u32)
                            .u32(2u32)
                            .u32(h as u32)
                            .f32(eps);
                        driver.launch_kernel(
                            KernelId::DflyLcEmbedNormConcatBf16,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            &ea,
                        )?;
                        let fused_lc_gu =
                            if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu)) =
                                (&lc.gate_proj, &lc.up_proj)
                            {
                                driver.linear_nvfp4_gate_up_swiglu(
                                    BufSlice::full(&self.lc_in),
                                    wg,
                                    wu,
                                    BufSlice::full(&self.lc_act),
                                    1,
                                    lctx,
                                )?
                            } else {
                                false
                            };
                        if !fused_lc_gu {
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_in),
                                &lc.gate_proj,
                                BufSlice::full(&self.lc_gate),
                                1,
                                false,
                                lctx,
                            )?;
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_in),
                                &lc.up_proj,
                                BufSlice::full(&self.lc_up),
                                1,
                                false,
                                lctx,
                            )?;
                            let n_lc = lc.inter_dim as u32;
                            let mut sw = KernelArgs::new();
                            sw.buf(&self.lc_gate)
                                .buf(&self.lc_up)
                                .buf(&self.lc_act)
                                .u32(n_lc);
                            driver.launch_kernel(
                                KernelId::SwigluBf16,
                                [n_lc.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                &sw,
                            )?;
                        }
                        let _ = driver.linear(
                            BufSlice::full(&self.lc_act),
                            &lc.down_proj,
                            BufSlice::full(&self.lc_feat),
                            1,
                            false,
                            lctx,
                        )?;
                        if scale != 0.0 {
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_feat),
                                &lc.out_proj,
                                BufSlice::full(&self.lc_delta),
                                1,
                                false,
                                lctx,
                            )?;
                        }
                    }
                    let h_slot = slot_off + k;
                    let mut aa = KernelArgs::new();
                    aa.slice(BufSlice::range(&self.logits_bf16, k * vocab * 2, vocab * 2))
                        .buf(&self.lc_delta)
                        .slice(BufSlice::range(&self.out_hidden, h_slot * h * 2, h * 2))
                        .buf(&self.lc_feat)
                        .buf(&self.weights.conf_w_full_gpu)
                        .slice(BufSlice::range(&self.lc_res, (k + 1) * 8, 8))
                        .u32(vocab as u32)
                        .u32(h as u32)
                        .u32(conf_lc_rank as u32)
                        .f32(scale)
                        .f32(self.weights.conf_bias)
                        .u32(u32::from(has_conf));
                    driver.launch_kernel(
                        KernelId::DflyLcAddArgmaxConfBf16,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        &aa,
                    )?;
                }
                let mut res_all = vec![0u8; max_drafts * 8];
                driver.copy_dtoh(&self.lc_res, 8, &mut res_all)?;
                for k in 0..max_drafts {
                    let tok = u32::from_le_bytes(res_all[k * 8..k * 8 + 4].try_into().unwrap());
                    let cf = f32::from_le_bytes(res_all[k * 8 + 4..k * 8 + 8].try_into().unwrap());
                    draft_tokens.push(tok);
                    confidences[slot_off + k] = cf;
                    if conf_thresh > 0.0 && cf < conf_thresh {
                        break;
                    }
                }
            } else {
                for k in 0..max_drafts {
                    let scale = if disable_lc {
                        0.0
                    } else {
                        lc.slot_scale_f32.get(k).copied().unwrap_or(1.0)
                    };
                    if scale != 0.0 || has_conf {
                        match embed {
                            DeviceEmbedTable::Host(host_embed) => {
                                host_embed.gather_rows_to_bf16_bytes(
                                    &[prev_tok],
                                    None,
                                    None,
                                    &mut h_prev_emb,
                                )?;
                                driver.copy_htod(&h_prev_emb, &mut self.sub_out, 0)?;
                            }
                            DeviceEmbedTable::GpuNvfp4(emb) => {
                                let d_t = driver.upload_bytes(&prev_tok.to_le_bytes())?;
                                let mut a = KernelArgs::new();
                                a.buf(&d_t)
                                    .buf(&emb.w_u8)
                                    .buf(&emb.sc_u8)
                                    .buf(&self.sub_out)
                                    .f32(emb.gs2)
                                    .f32(eps)
                                    .u32(h as u32)
                                    .u32(1)
                                    .u32(0);
                                driver.launch_kernel(
                                    KernelId::EmbedNvfp4Bf16,
                                    [1, 1, 1],
                                    [256, 1, 1],
                                    0,
                                    &a,
                                )?;
                                keep_alive.push(d_t);
                            }
                        }
                        launch_rmsnorm(
                            driver,
                            BufSlice::range(&self.sub_out, 0, h * 2),
                            &lc.embed_norm,
                            &self.corr_out,
                            eps,
                            h,
                            1,
                            0,
                        )?;
                        driver.copy_dtod(&self.normed, k * h * 2, &mut self.lc_in, 0, h * 2)?;
                        driver.copy_dtod(&self.corr_out, 0, &mut self.lc_in, h * 2, h * 2)?;
                        let fused_lc_gu =
                            if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu)) =
                                (&lc.gate_proj, &lc.up_proj)
                            {
                                driver.linear_nvfp4_gate_up_swiglu(
                                    BufSlice::full(&self.lc_in),
                                    wg,
                                    wu,
                                    BufSlice::full(&self.lc_act),
                                    1,
                                    lctx,
                                )?
                            } else {
                                false
                            };
                        if !fused_lc_gu {
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_in),
                                &lc.gate_proj,
                                BufSlice::full(&self.lc_gate),
                                1,
                                false,
                                lctx,
                            )?;
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_in),
                                &lc.up_proj,
                                BufSlice::full(&self.lc_up),
                                1,
                                false,
                                lctx,
                            )?;
                            let n_lc = lc.inter_dim as u32;
                            let mut sw = KernelArgs::new();
                            sw.buf(&self.lc_gate)
                                .buf(&self.lc_up)
                                .buf(&self.lc_act)
                                .u32(n_lc);
                            driver.launch_kernel(
                                KernelId::SwigluBf16,
                                [n_lc.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                &sw,
                            )?;
                        }
                        let _ = driver.linear(
                            BufSlice::full(&self.lc_act),
                            &lc.down_proj,
                            BufSlice::full(&self.lc_feat),
                            1,
                            false,
                            lctx,
                        )?;
                        if scale != 0.0 {
                            let _ = driver.linear(
                                BufSlice::full(&self.lc_feat),
                                &lc.out_proj,
                                BufSlice::full(&self.lc_delta),
                                1,
                                false,
                                lctx,
                            )?;
                        }
                    }

                    let h_slot = slot_off + k;
                    let (best_id, slot_conf) = if use_gpu_lc_argmax {
                        // Zero full-vocab DtoH: combine + argmax + confidence head on GPU, download 8 bytes!
                        let mut aa = KernelArgs::new();
                        aa.slice(BufSlice::range(&self.logits_bf16, k * vocab * 2, vocab * 2))
                            .buf(&self.lc_delta)
                            .slice(BufSlice::range(&self.out_hidden, h_slot * h * 2, h * 2))
                            .buf(&self.lc_feat)
                            .buf(&self.weights.conf_w_full_gpu)
                            .buf(&self.lc_res)
                            .u32(vocab as u32)
                            .u32(h as u32)
                            .u32(conf_lc_rank as u32)
                            .f32(scale)
                            .f32(self.weights.conf_bias)
                            .u32(u32::from(has_conf));
                        driver.launch_kernel(
                            KernelId::DflyLcAddArgmaxConfBf16,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            &aa,
                        )?;
                        let mut res8 = [0u8; 8];
                        driver.copy_dtoh(&self.lc_res, 0, &mut res8)?;
                        let tok = u32::from_le_bytes(res8[0..4].try_into().unwrap());
                        let cf = f32::from_le_bytes(res8[4..8].try_into().unwrap());
                        (tok, cf)
                    } else {
                        if scale != 0.0 {
                            h_delta.resize(vocab * 2, 0u8);
                            driver.copy_dtoh(&self.lc_delta, 0, &mut h_delta)?;
                        }
                        if has_conf {
                            h_lc_feat.resize(lc.rank * 2, 0u8);
                            driver.copy_dtoh(&self.lc_feat, 0, &mut h_lc_feat)?;
                        }
                        let base_row = k * vocab;
                        let tok = if want_host_logits {
                            if scale == 0.0 {
                                for (v, dst) in slot_logits_tmp.iter_mut().enumerate() {
                                    *dst = read_bf16_fast(&h_base_lg, base_row + v);
                                }
                            } else {
                                for (v, dst) in slot_logits_tmp.iter_mut().enumerate() {
                                    let bv = read_bf16_fast(&h_base_lg, base_row + v);
                                    let dv = read_bf16_fast(&h_delta, v);
                                    *dst = scale.mul_add(dv, bv);
                                }
                            }
                            draft_logits.extend_from_slice(&slot_logits_tmp);
                            sample_logits_host(&slot_logits_tmp, sampling, rng)
                        } else {
                            let mut best_id = 0u32;
                            let mut best_v = f32::NEG_INFINITY;
                            if scale == 0.0 {
                                for v in 0..vocab {
                                    let val = read_bf16_fast(&h_base_lg, base_row + v);
                                    if val > best_v {
                                        best_v = val;
                                        best_id = v as u32;
                                    }
                                }
                            } else {
                                for v in 0..vocab {
                                    let bv = read_bf16_fast(&h_base_lg, base_row + v);
                                    let dv = read_bf16_fast(&h_delta, v);
                                    let val = scale.mul_add(dv, bv);
                                    if val > best_v {
                                        best_v = val;
                                        best_id = v as u32;
                                    }
                                }
                            }
                            best_id
                        };

                        let mut cf = 1.0_f32;
                        if has_conf {
                            let cw = &self.weights.conf_w_f32;
                            let mut dot = self.weights.conf_bias;
                            for (d, &w) in cw.iter().enumerate().take(h) {
                                dot = w.mul_add(read_bf16_fast(&h_out_hidden, h_slot * h + d), dot);
                            }
                            if cw.len() >= h + lc.rank {
                                for r in 0..lc.rank {
                                    dot = cw[h + r].mul_add(read_bf16_fast(&h_lc_feat, r), dot);
                                }
                            }
                            cf = 1.0 / (1.0 + (-dot).exp());
                        }
                        (tok, cf)
                    };

                    draft_tokens.push(best_id);
                    prev_tok = best_id;
                    confidences[h_slot] = slot_conf;
                    if conf_thresh > 0.0 && slot_conf < conf_thresh {
                        break;
                    }
                }
            }
            if prof {
                let lc_ms = t_lc.elapsed().as_secs_f64() * 1e3;
                let tot_ms = t_total.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[dfly2-prof] pos={ctx_len} n_drafts={} gpu_lc={} backbone+lm={:.2}ms lc={:.2}ms total={:.2}ms",
                    draft_tokens.len(),
                    use_gpu_lc_argmax,
                    (tot_ms - lc_ms).max(0.0),
                    lc_ms,
                    tot_ms,
                );
            }
            if std::env::var("SIPHON_DFLY2_DEBUG").ok().as_deref() == Some("1") {
                eprintln!(
                    "[dfly2-dbg] pos={ctx_len} anchor={anchor_tok} n_drafts={} lc={draft_tokens:?} conf={:?}",
                    draft_tokens.len(),
                    confidences
                        .iter()
                        .take(draft_tokens.len())
                        .map(|c| (c * 100.0).round() / 100.0)
                        .collect::<Vec<_>>()
                );
            }
            // Keep unused buffers silent when GPU path ran.
            let _ = (&mut h_out_hidden, &mut h_base_lg);
            drop(keep_alive);
            return Ok(Dfly2DraftOutput {
                draft_tokens,
                confidences,
                draft_logits,
            });
        }

        // Legacy single-shot path (`laminar_dfly_slot_scale_residual_bf16`).
        if let Some(ref cp) = self.weights.corr_proj {
            let _ = driver.linear(
                BufSlice::full(&self.hidden),
                cp,
                BufSlice::full(&self.corr_out),
                b,
                false,
                lctx,
            )?;
        } else {
            driver.zero_range(&mut self.corr_out, 0, b * h * 2)?;
        }
        let mut ca = KernelArgs::new();
        ca.buf(&self.hidden)
            .buf(&self.weights.final_norm)
            .buf(&self.corr_out)
            .buf(&self.weights.slot_scale)
            .buf(&self.weights.conf_w)
            .buf(&self.out_hidden)
            .buf(&self.out_conf)
            .u32(b as u32)
            .u32(h as u32)
            .f32(eps)
            .f32(self.weights.conf_bias);
        driver.launch_kernel(
            KernelId::DflySlotScaleResidualBf16,
            [b as u32, 1, 1],
            [256, 1, 1],
            0,
            &ca,
        )?;

        // 5. Project draft slots through active LM head -> draft tokens + logits.
        let out_off = slot_off * h * 2;
        let out_slice = if driver.caps().is_storage_offset_aligned(out_off) {
            BufSlice::range(&self.out_hidden, out_off, n_draft * h * 2)
        } else {
            let mut tmp = vec![0u8; n_draft * h * 2];
            driver.copy_dtoh(&self.out_hidden, out_off, &mut tmp)?;
            driver.copy_htod(&tmp, &mut self.normed, 0)?;
            BufSlice::range(&self.normed, 0, n_draft * h * 2)
        };
        let _ = driver.linear(
            out_slice,
            active_lm_head,
            BufSlice::full(&self.logits_bf16),
            n_draft,
            false,
            lctx,
        )?;

        let mut h_conf = vec![0u8; b * 4];
        driver.copy_dtoh(&self.out_conf, 0, &mut h_conf)?;
        let confidences: Vec<f32> = (0..b).map(|i| read_f32_at(&h_conf, i)).collect();

        let mut h_lg = vec![0u8; n_draft * vocab * 2];
        driver.copy_dtoh(&self.logits_bf16, 0, &mut h_lg)?;
        drop(keep_alive);
        let mut draft_logits = vec![0.0_f32; n_draft * vocab];
        let mut draft_tokens = Vec::with_capacity(n_draft);
        for s in 0..n_draft {
            let row = &mut draft_logits[s * vocab..(s + 1) * vocab];
            for (v, dst) in row.iter_mut().enumerate() {
                *dst = read_bf16_at(&h_lg, s * vocab + v);
            }
            draft_tokens.push(sample_logits_host(row, sampling, rng));
        }

        Ok(Dfly2DraftOutput {
            draft_tokens,
            confidences,
            draft_logits,
        })
    }
}
