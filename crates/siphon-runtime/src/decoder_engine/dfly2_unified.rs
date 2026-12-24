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
use siphon::Dfly2Spec;

use super::{
    common::DeviceEmbedTable,
    dfly2_cpu::Dfly2DraftOutput,
    driver::{BufSlice, DeviceDriver, DriverAlloc, KernelArgs, KernelId, KvStorage, LinearCtx},
    hy41_cpu::{apply_interleaved_rope_bf16_token, read_bf16_at, read_f32_at, write_bf16_at},
    unified::{launch_add_inplace, launch_rmsnorm},
};
use crate::{
    linear_weights::{DeviceBuffer, LayerKvCache, LinearWeight},
    weight_loader::ShardIndex,
    weight_loader_hy41::{Dfly2Weights, load_dfly2_weights},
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
    // Pre-allocated MLA scratch buffers (eliminates per-layer allocs & 320 per-head syncs!).
    d_q: B,
    d_qa: B,
    d_qres: B,
    d_kv_a: B,
    d_head_in: B,
    d_head_out: B,
    d_q_abs: B,
    d_lat_out: B,
    d_attn: B,
    d_gate: B,
    d_gated: B,
    host_kv_a_norms: Vec<Vec<f32>>,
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
        reason = "allocates all pre-sized block/MLA/logit-correction scratch buffers once at load time"
    )]
    pub(super) fn load<D: DeviceDriver<Buf = B>>(driver: &mut D, dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let spec = Dfly2Spec::load(dir)?;
        let index = ShardIndex::open(dir)?;
        let alloc = DriverAlloc(driver);
        let weights = load_dfly2_weights(&index, &alloc, &spec)?;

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
        let d_q = driver.alloc_zeros(b * n_q * qk_dim * 2)?;
        let d_qa = driver.alloc_zeros(b * qr * 2)?;
        let d_qres = driver.alloc_zeros(b * qr * 2)?;
        let d_kv_a = driver.alloc_zeros(b * latent_dim * 2)?;
        let max_head_in = spec.qk_nope_head_dim.max(spec.kv_lora_rank);
        let max_head_out = spec.kv_lora_rank.max(spec.v_head_dim);
        let d_head_in = driver.alloc_zeros(n_q * b * max_head_in * 2)?;
        let d_head_out = driver.alloc_zeros(n_q * b * max_head_out * 2)?;
        let d_q_abs = driver.alloc_zeros(b * n_q * latent_dim * 2)?;
        let d_lat_out = driver.alloc_zeros(b * n_q * spec.kv_lora_rank * 2)?;
        let d_attn = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;
        let d_gate = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;
        let d_gated = driver.alloc_zeros(b * n_q * spec.v_head_dim * 2)?;

        let mut host_kv_a_norms = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            let mut raw = vec![0u8; spec.kv_lora_rank * 2];
            driver.copy_dtoh_sync(&lw.mla.kv_a_norm, 0, &mut raw)?;
            let vals: Vec<f32> = (0..spec.kv_lora_rank)
                .map(|i| read_bf16_fast(&raw, i))
                .collect();
            host_kv_a_norms.push(vals);
        }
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
            d_q,
            d_qa,
            d_qres,
            d_kv_a,
            d_head_in,
            d_head_out,
            d_q_abs,
            d_lat_out,
            d_attn,
            d_gate,
            d_gated,
            host_kv_a_norms,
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
        clippy::similar_names,
        reason = "full GPU DFly2.1 draft round: mtp_fusion -> shared-KV MLA layers -> logit_correction + confidence_head -> target lm_head"
    )]
    pub(super) fn draft_block<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        embed: &DeviceEmbedTable<B>,
        lm_head: &LinearWeight<B>,
        target_kv: &KvStorage<B>,
        target_anchor_hidden: &[u8],
        slot: usize,
        pos_anchor: usize,
        global_base: usize,
        anchor_tok: u32,
    ) -> Result<Dfly2DraftOutput> {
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
            target_anchor_hidden.len() >= h * 2,
            "DFly2.1 requires target anchor hidden ({} bytes)",
            h * 2
        );

        // 2. MTP fusion -> initial draft block hidden `[b, H]`.
        if let Some(ref slot_gates) = self.weights.mtp_slot_gates {
            // AngelSpec `MTPFusion` (`fuse012` / `slot0`):
            //   f = eh_proj(enorm(E(anchor_tok)) :: hnorm(h_prev))
            //   hidden[s] = E(blk_toks[s]) + slot_gates[s] * f   (for s < slot_gates.len())
            driver.copy_htod(&target_anchor_hidden[..h * 2], &mut self.target_h_b, 0)?;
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
        } else {
            let mut h_bc = vec![0u8; b * h * 2];
            for s in 0..b {
                h_bc[s * h * 2..(s + 1) * h * 2].copy_from_slice(&target_anchor_hidden[..h * 2]);
            }
            driver.copy_htod(&h_bc, &mut self.target_h_b, 0)?;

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

        // 3. Draft layers sharing target compressed MLA KV caches & top-K indices.
        let KvStorage::Monolithic(ref caches) = *target_kv else {
            bail!("DFly2.1 requires monolithic target KV storage");
        };
        let ctx_len = pos_anchor + 1;
        for (dl_idx, lw) in self.weights.layers.iter().enumerate() {
            let kv_layer = cfg.target_kv_layers[dl_idx];
            let idx_layer = cfg.target_index_layers[dl_idx];
            let LayerKvCache::MlaBf16 {
                kv: ref target_kv_buf,
                ..
            } = caches[kv_layer]
            else {
                bail!("DFly2.1 target_kv_layer {kv_layer} is not MlaBf16");
            };
            let LayerKvCache::MlaBf16 {
                last_topk: ref target_topk,
                ..
            } = caches[idx_layer]
            else {
                bail!("DFly2.1 target_index_layer {idx_layer} is not MlaBf16");
            };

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

            // Project draft block's own compressed KV latents and append to target's compressed KV.
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                &mla.kv_a_proj_with_mqa,
                BufSlice::full(&self.d_kv_a),
                b,
                false,
                lctx,
            )?;
            let mut h_kv_a = vec![0u8; b * latent_dim * 2];
            driver.copy_dtoh(&self.d_kv_a, 0, &mut h_kv_a)?;
            let mut h_q = vec![0u8; b * n_q * qk_dim * 2];
            driver.copy_dtoh(&self.d_q, 0, &mut h_q)?;

            let kv_norm_w = &self.host_kv_a_norms[dl_idx];
            let mut draft_latents = vec![0u8; b * latent_dim * 2];
            for s in 0..b {
                let pos = ctx_len + s;
                let src_base = s * latent_dim;
                let dst_base = s * latent_dim;
                let mut sum_sq = 0.0_f32;
                for d in 0..cfg.kv_lora_rank {
                    let v = read_bf16_fast(&h_kv_a, src_base + d);
                    sum_sq = v.mul_add(v, sum_sq);
                }
                let inv_rms = 1.0 / (sum_sq / (cfg.kv_lora_rank as f32) + eps).sqrt();
                for (d, &w) in kv_norm_w.iter().enumerate() {
                    let v = read_bf16_fast(&h_kv_a, src_base + d);
                    write_bf16_at(&mut draft_latents, dst_base + d, v * inv_rms * w);
                }
                let dst = s * latent_dim * 2;
                let r_off = (s * latent_dim + cfg.kv_lora_rank) * 2;
                draft_latents[dst + cfg.kv_lora_rank * 2..dst + latent_dim * 2]
                    .copy_from_slice(&h_kv_a[r_off..r_off + cfg.qk_rope_head_dim * 2]);
                apply_interleaved_rope_bf16_token(
                    &mut draft_latents[dst + cfg.kv_lora_rank * 2..dst + latent_dim * 2],
                    1,
                    cfg.qk_rope_head_dim,
                    0,
                    cfg.qk_rope_head_dim,
                    cfg.rope_theta,
                    pos,
                );
                let q_off = s * n_q * qk_dim * 2;
                apply_interleaved_rope_bf16_token(
                    &mut h_q[q_off..q_off + n_q * qk_dim * 2],
                    n_q,
                    qk_dim,
                    cfg.qk_nope_head_dim,
                    cfg.qk_rope_head_dim,
                    cfg.rope_theta,
                    pos,
                );
            }

            let mut d_shared_kv = driver.alloc_zeros((ctx_len + b) * latent_dim * 2)?;
            let ctx_bytes = ctx_len * latent_dim * 2;
            driver.copy_dtod(
                target_kv_buf,
                global_base * latent_dim * 2,
                &mut d_shared_kv,
                0,
                ctx_bytes,
            )?;
            driver.copy_htod(&draft_latents, &mut d_shared_kv, ctx_bytes)?;

            // Absorb Q_nope per head with 1 HtoD + `n_q` async GPU GEMMs + 1 DtoH (zero per-head sync!).
            let head_in_b = b * cfg.qk_nope_head_dim * 2;
            let head_out_b = b * cfg.kv_lora_rank * 2;
            let mut h_qn_all = vec![0u8; n_q * head_in_b];
            for head in 0..n_q {
                for s in 0..b {
                    let src = ((s * n_q + head) * qk_dim) * 2;
                    let dst = (head * b + s) * cfg.qk_nope_head_dim * 2;
                    h_qn_all[dst..dst + cfg.qk_nope_head_dim * 2]
                        .copy_from_slice(&h_q[src..src + cfg.qk_nope_head_dim * 2]);
                }
            }
            driver.copy_htod(&h_qn_all, &mut self.d_head_in, 0)?;
            for (head, w_kc) in mla.w_kc_t.iter().enumerate().take(n_q) {
                let _ = driver.linear(
                    BufSlice::range(&self.d_head_in, head * head_in_b, head_in_b),
                    w_kc,
                    BufSlice::range(&self.d_head_out, head * head_out_b, head_out_b),
                    b,
                    false,
                    lctx,
                )?;
            }
            let mut h_qa_all = vec![0u8; n_q * head_out_b];
            driver.copy_dtoh(&self.d_head_out, 0, &mut h_qa_all)?;
            let mut h_q_abs = vec![0u8; b * n_q * latent_dim * 2];
            for head in 0..n_q {
                for s in 0..b {
                    let dst = ((s * n_q + head) * latent_dim) * 2;
                    let src_a = (head * b + s) * cfg.kv_lora_rank * 2;
                    let src_r = ((s * n_q + head) * qk_dim + cfg.qk_nope_head_dim) * 2;
                    h_q_abs[dst..dst + cfg.kv_lora_rank * 2]
                        .copy_from_slice(&h_qa_all[src_a..src_a + cfg.kv_lora_rank * 2]);
                    h_q_abs[dst + cfg.kv_lora_rank * 2..dst + latent_dim * 2]
                        .copy_from_slice(&h_q[src_r..src_r + cfg.qk_rope_head_dim * 2]);
                }
            }
            driver.copy_htod(&h_q_abs, &mut self.d_q_abs, 0)?;

            // Shared target top-K indices + draft block keys -> GPU `laminar_mla_sparse_kv_share_attn_sink_bf16`.
            let ctx_idx = target_topk.get(slot).map_or(&[][..], Vec::as_slice);
            let ctx_k_len = ctx_idx.len().min(cfg.index_topk);
            let total_k = ctx_k_len + b;
            let mut draft_indices = vec![-1i32; b * total_k];
            for s in 0..b {
                let row = &mut draft_indices[s * total_k..(s + 1) * total_k];
                for j in 0..ctx_k_len {
                    let idx = ctx_idx[j];
                    if let Ok(uidx) = usize::try_from(idx)
                        && uidx < ctx_len
                    {
                        row[j] = idx;
                    }
                }
                let draft_lim = if cfg.causal_block { s + 1 } else { b };
                for j in 0..draft_lim {
                    row[ctx_k_len + j] = i32::try_from(ctx_len + j).unwrap_or(i32::MAX);
                }
            }
            let idx_bytes: Vec<u8> = draft_indices.iter().flat_map(|v| v.to_le_bytes()).collect();
            let d_idx = driver.upload_bytes(&idx_bytes)?;
            let scale = 1.0 / (qk_dim as f32).sqrt();
            let mut ma = KernelArgs::new();
            ma.buf(&self.d_q_abs)
                .buf(&d_shared_kv)
                .buf(&d_idx)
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

            // Expand via `w_vc[head]` with 1 HtoD + `n_q` async GPU GEMMs + 1 DtoH (zero per-head sync!).
            let mut h_lat = vec![0u8; b * n_q * cfg.kv_lora_rank * 2];
            driver.copy_dtoh(&self.d_lat_out, 0, &mut h_lat)?;
            let vc_in_b = b * cfg.kv_lora_rank * 2;
            let vc_out_b = b * cfg.v_head_dim * 2;
            let mut h_lh_all = vec![0u8; n_q * vc_in_b];
            for head in 0..n_q {
                for s in 0..b {
                    let src = ((s * n_q + head) * cfg.kv_lora_rank) * 2;
                    let dst = (head * b + s) * cfg.kv_lora_rank * 2;
                    h_lh_all[dst..dst + cfg.kv_lora_rank * 2]
                        .copy_from_slice(&h_lat[src..src + cfg.kv_lora_rank * 2]);
                }
            }
            driver.copy_htod(&h_lh_all, &mut self.d_head_in, 0)?;
            for (head, w_v) in mla.w_vc.iter().enumerate().take(n_q) {
                let _ = driver.linear(
                    BufSlice::range(&self.d_head_in, head * vc_in_b, vc_in_b),
                    w_v,
                    BufSlice::range(&self.d_head_out, head * vc_out_b, vc_out_b),
                    b,
                    false,
                    lctx,
                )?;
            }
            let mut h_vh_all = vec![0u8; n_q * vc_out_b];
            driver.copy_dtoh(&self.d_head_out, 0, &mut h_vh_all)?;
            let mut h_attn = vec![0u8; b * n_q * cfg.v_head_dim * 2];
            for head in 0..n_q {
                for s in 0..b {
                    let dst = ((s * n_q + head) * cfg.v_head_dim) * 2;
                    let src = (head * b + s) * cfg.v_head_dim * 2;
                    h_attn[dst..dst + cfg.v_head_dim * 2]
                        .copy_from_slice(&h_vh_all[src..src + cfg.v_head_dim * 2]);
                }
            }
            driver.copy_htod(&h_attn, &mut self.d_attn, 0)?;
            if let Some(ref wg) = mla.gate_proj {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    wg,
                    BufSlice::full(&self.d_gate),
                    b,
                    false,
                    lctx,
                )?;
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
            } else {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.hidden),
                    BufSlice::full(&self.sub_out),
                    b * h,
                )?;
            }

            // Dense SwiGLU FFN.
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
            let _ = driver.linear(
                BufSlice::full(&self.mlp_act),
                &lw.mlp_down,
                BufSlice::full(&self.sub_out),
                b,
                false,
                lctx,
            )?;
            if let Some(ref pn) = lw.post_ffn_norm {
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
            // Default to adaptive confidence-gated drafting (`max_drafts=3, conf_thresh=0.85`,
            // overridable via env) to maximize throughput when target MoE experts are host-offloaded.
            let max_drafts = std::env::var("SIPHON_DFLY2_MAX_DRAFTS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, n_draft);
            let conf_thresh = std::env::var("SIPHON_DFLY2_CONF_THRESH")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.85);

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
            let out_slice = if driver.caps().is_storage_offset_aligned(out_byte_off) {
                BufSlice::range(&self.out_hidden, out_byte_off, max_drafts * h * 2)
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

            let mut h_out_hidden = vec![0u8; b * h * 2];
            driver.copy_dtoh(&self.out_hidden, 0, &mut h_out_hidden)?;
            let mut h_base_lg = vec![0u8; max_drafts * vocab * 2];
            driver.copy_dtoh(&self.logits_bf16, 0, &mut h_base_lg)?;

            let disable_lc = std::env::var("SIPHON_DFLY2_DISABLE_LC").ok().as_deref() == Some("1");
            let mut draft_logits = Vec::new();
            let mut draft_tokens = Vec::with_capacity(max_drafts);
            let mut confidences = vec![0.0_f32; b];
            let mut prev_tok = anchor_tok;
            let mut h_prev_emb = vec![0u8; h * 2];
            let mut h_delta = vec![0u8; vocab * 2];
            let mut h_lc_feat = vec![0u8; lc.rank * 2];

            for k in 0..max_drafts {
                let scale = if disable_lc {
                    0.0
                } else {
                    lc.slot_scale_f32.get(k).copied().unwrap_or(1.0)
                };
                if scale != 0.0 || !self.weights.conf_w_f32.is_empty() {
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
                        driver.copy_dtoh(&self.lc_delta, 0, &mut h_delta)?;
                    }
                    if !self.weights.conf_w_f32.is_empty() {
                        driver.copy_dtoh(&self.lc_feat, 0, &mut h_lc_feat)?;
                    }
                }

                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                let base_row = k * vocab;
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
                draft_tokens.push(best_id);
                prev_tok = best_id;

                let mut slot_conf = 1.0_f32;
                if !self.weights.conf_w_f32.is_empty() {
                    let cw = &self.weights.conf_w_f32;
                    let mut dot = self.weights.conf_bias;
                    let h_slot = slot_off + k;
                    for (d, &w) in cw.iter().enumerate().take(h) {
                        dot = w.mul_add(read_bf16_fast(&h_out_hidden, h_slot * h + d), dot);
                    }
                    if cw.len() >= h + lc.rank {
                        for r in 0..lc.rank {
                            dot = cw[h + r].mul_add(read_bf16_fast(&h_lc_feat, r), dot);
                        }
                    }
                    slot_conf = 1.0 / (1.0 + (-dot).exp());
                    confidences[h_slot] = slot_conf;
                }
                if conf_thresh > 0.0 && slot_conf < conf_thresh {
                    break;
                }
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
            draft_logits.shrink_to_fit();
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
            let mut best_id = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for v in 0..vocab {
                let val = read_bf16_at(&h_lg, s * vocab + v);
                draft_logits[s * vocab + v] = val;
                if val > best_v {
                    best_v = val;
                    best_id = v as u32;
                }
            }
            draft_tokens.push(best_id);
        }

        Ok(Dfly2DraftOutput {
            draft_tokens,
            confidences,
            draft_logits,
        })
    }
}
