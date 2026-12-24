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
    hy41_cpu::{apply_interleaved_rope_bf16_token, read_bf16_at, read_f32_at},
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
}

impl<B: DeviceBuffer> Dfly2UnifiedState<B> {
    /// Loads a `DFly2.1` drafter checkpoint onto `driver`.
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
        driver.sync()?;

        eprintln!(
            "[{}] loaded DFly2.1 drafter ({} layers, block={}, target_kv={:?}, {:.2} MiB) in {:.2}s",
            driver.caps().backend_name,
            spec.num_layers,
            spec.block_size,
            spec.target_kv_layers,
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
        match embed {
            DeviceEmbedTable::Host(host_embed) => {
                let mut emb_bytes = vec![0u8; b * h * 2];
                host_embed.gather_rows_to_bf16_bytes(&blk_toks, None, None, &mut emb_bytes)?;
                driver.copy_htod(&emb_bytes, &mut self.draft_emb, 0)?;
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
        let mut h_bc = vec![0u8; b * h * 2];
        for s in 0..b {
            h_bc[s * h * 2..(s + 1) * h * 2].copy_from_slice(&target_anchor_hidden[..h * 2]);
        }
        driver.copy_htod(&h_bc, &mut self.target_h_b, 0)?;

        // 2. GPU `laminar_dfly_mtp_fusion_bf16` + `eh_proj`.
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
            let d_q = driver.alloc_zeros(b * n_q * qk_dim * 2)?;
            if let (Some(qr), Some(qa), Some(qn)) = (
                cfg.q_lora_rank,
                mla.q_a_proj.as_ref(),
                mla.q_a_norm.as_ref(),
            ) {
                let d_qa = driver.alloc_zeros(b * qr * 2)?;
                let d_qres = driver.alloc_zeros(b * qr * 2)?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    qa,
                    BufSlice::full(&d_qa),
                    b,
                    false,
                    lctx,
                )?;
                launch_rmsnorm(driver, BufSlice::full(&d_qa), qn, &d_qres, eps, qr, b, 0)?;
                let _ = driver.linear(
                    BufSlice::full(&d_qres),
                    &mla.q_b_proj,
                    BufSlice::full(&d_q),
                    b,
                    false,
                    lctx,
                )?;
                keep_alive.push(d_qa);
                keep_alive.push(d_qres);
            } else {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &mla.q_b_proj,
                    BufSlice::full(&d_q),
                    b,
                    false,
                    lctx,
                )?;
            }

            // Project draft block's own compressed KV latents and append to target's compressed KV.
            let d_kv_a = driver.alloc_zeros(b * latent_dim * 2)?;
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                &mla.kv_a_proj_with_mqa,
                BufSlice::full(&d_kv_a),
                b,
                false,
                lctx,
            )?;
            let mut h_kv_a = vec![0u8; b * latent_dim * 2];
            driver.copy_dtoh(&d_kv_a, 0, &mut h_kv_a)?;
            let mut h_pass = vec![0u8; b * cfg.kv_lora_rank * 2];
            for s in 0..b {
                let src = s * latent_dim * 2;
                let dst = s * cfg.kv_lora_rank * 2;
                h_pass[dst..dst + cfg.kv_lora_rank * 2]
                    .copy_from_slice(&h_kv_a[src..src + cfg.kv_lora_rank * 2]);
            }
            let d_pass_in = driver.upload_bytes(&h_pass)?;
            let d_pass_out = driver.alloc_zeros(b * cfg.kv_lora_rank * 2)?;
            launch_rmsnorm(
                driver,
                BufSlice::full(&d_pass_in),
                &mla.kv_a_norm,
                &d_pass_out,
                eps,
                cfg.kv_lora_rank,
                b,
                0,
            )?;
            driver.copy_dtoh(&d_pass_out, 0, &mut h_pass)?;

            let mut h_q = vec![0u8; b * n_q * qk_dim * 2];
            driver.copy_dtoh(&d_q, 0, &mut h_q)?;
            let mut draft_latents = vec![0u8; b * latent_dim * 2];
            for s in 0..b {
                let pos = ctx_len + s;
                let dst = s * latent_dim * 2;
                let p_off = s * cfg.kv_lora_rank * 2;
                let r_off = (s * latent_dim + cfg.kv_lora_rank) * 2;
                draft_latents[dst..dst + cfg.kv_lora_rank * 2]
                    .copy_from_slice(&h_pass[p_off..p_off + cfg.kv_lora_rank * 2]);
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

            // Absorb Q_nope via GPU `driver.linear(..., &w_kc_t[head], ...)`.
            let mut h_q_abs = vec![0u8; b * n_q * latent_dim * 2];
            let mut h_qn = vec![0u8; b * cfg.qk_nope_head_dim * 2];
            let mut h_qa = vec![0u8; b * cfg.kv_lora_rank * 2];
            let mut d_qn = driver.alloc_zeros(b * cfg.qk_nope_head_dim * 2)?;
            let d_qa = driver.alloc_zeros(b * cfg.kv_lora_rank * 2)?;
            for (head, w_kc) in mla.w_kc_t.iter().enumerate().take(n_q) {
                for s in 0..b {
                    let src = ((s * n_q + head) * qk_dim) * 2;
                    let dst = s * cfg.qk_nope_head_dim * 2;
                    h_qn[dst..dst + cfg.qk_nope_head_dim * 2]
                        .copy_from_slice(&h_q[src..src + cfg.qk_nope_head_dim * 2]);
                }
                driver.copy_htod(&h_qn, &mut d_qn, 0)?;
                let _ = driver.linear(
                    BufSlice::full(&d_qn),
                    w_kc,
                    BufSlice::full(&d_qa),
                    b,
                    false,
                    lctx,
                )?;
                driver.copy_dtoh(&d_qa, 0, &mut h_qa)?;
                for s in 0..b {
                    let dst = ((s * n_q + head) * latent_dim) * 2;
                    let src_a = s * cfg.kv_lora_rank * 2;
                    let src_r = ((s * n_q + head) * qk_dim + cfg.qk_nope_head_dim) * 2;
                    h_q_abs[dst..dst + cfg.kv_lora_rank * 2]
                        .copy_from_slice(&h_qa[src_a..src_a + cfg.kv_lora_rank * 2]);
                    h_q_abs[dst + cfg.kv_lora_rank * 2..dst + latent_dim * 2]
                        .copy_from_slice(&h_q[src_r..src_r + cfg.qk_rope_head_dim * 2]);
                }
            }
            let d_q_abs = driver.upload_bytes(&h_q_abs)?;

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
            let d_lat_out = driver.alloc_zeros(b * n_q * cfg.kv_lora_rank * 2)?;
            let scale = 1.0 / (qk_dim as f32).sqrt();
            let mut ma = KernelArgs::new();
            ma.buf(&d_q_abs)
                .buf(&d_shared_kv)
                .buf(&d_idx)
                .buf(&mla.sinks)
                .buf(&d_lat_out)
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

            // Expand via `w_vc[head]` -> optional GPU sigmoid gate -> `o_proj`.
            let mut h_lat = vec![0u8; b * n_q * cfg.kv_lora_rank * 2];
            driver.copy_dtoh(&d_lat_out, 0, &mut h_lat)?;
            let mut h_attn = vec![0u8; b * n_q * cfg.v_head_dim * 2];
            let mut h_lh = vec![0u8; b * cfg.kv_lora_rank * 2];
            let mut h_vh = vec![0u8; b * cfg.v_head_dim * 2];
            let mut d_lh = driver.alloc_zeros(b * cfg.kv_lora_rank * 2)?;
            let d_vh = driver.alloc_zeros(b * cfg.v_head_dim * 2)?;
            for (head, w_v) in mla.w_vc.iter().enumerate().take(n_q) {
                for s in 0..b {
                    let src = ((s * n_q + head) * cfg.kv_lora_rank) * 2;
                    let dst = s * cfg.kv_lora_rank * 2;
                    h_lh[dst..dst + cfg.kv_lora_rank * 2]
                        .copy_from_slice(&h_lat[src..src + cfg.kv_lora_rank * 2]);
                }
                driver.copy_htod(&h_lh, &mut d_lh, 0)?;
                let _ = driver.linear(
                    BufSlice::full(&d_lh),
                    w_v,
                    BufSlice::full(&d_vh),
                    b,
                    false,
                    lctx,
                )?;
                driver.copy_dtoh(&d_vh, 0, &mut h_vh)?;
                for s in 0..b {
                    let dst = ((s * n_q + head) * cfg.v_head_dim) * 2;
                    let src = s * cfg.v_head_dim * 2;
                    h_attn[dst..dst + cfg.v_head_dim * 2]
                        .copy_from_slice(&h_vh[src..src + cfg.v_head_dim * 2]);
                }
            }
            let d_attn = driver.upload_bytes(&h_attn)?;
            if let Some(ref wg) = mla.gate_proj {
                let d_gate = driver.alloc_zeros(b * n_q * cfg.v_head_dim * 2)?;
                let d_gated = driver.alloc_zeros(b * n_q * cfg.v_head_dim * 2)?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    wg,
                    BufSlice::full(&d_gate),
                    b,
                    false,
                    lctx,
                )?;
                let n_elems = (b * n_q * cfg.v_head_dim) as u32;
                let mut ga = KernelArgs::new();
                ga.buf(&d_attn).buf(&d_gate).buf(&d_gated).u32(n_elems);
                driver.launch_kernel(
                    KernelId::AttnSigmoidGateBf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &ga,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&d_gated),
                    &mla.o_proj,
                    BufSlice::full(&self.sub_out),
                    b,
                    false,
                    lctx,
                )?;
                keep_alive.push(d_gate);
                keep_alive.push(d_gated);
            } else {
                let _ = driver.linear(
                    BufSlice::full(&d_attn),
                    &mla.o_proj,
                    BufSlice::full(&self.sub_out),
                    b,
                    false,
                    lctx,
                )?;
            }
            keep_alive.push(d_attn);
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

        // 4. GPU `laminar_dfly_slot_scale_residual_bf16` (logit correction + confidence head).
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

        // 5. Project draft slots `1..b` through target's `lm_head` -> draft tokens + logits.
        let n_draft = b - 1;
        let vocab = cfg.vocab_size;
        let out_off = h * 2;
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
            lm_head,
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
