//! Fast 100% GPU zero-sync single-slice MLA + exact/DoSA compressed indexer execution path for
//! `Hy4.1-flash-INT4` on [`DecoderState<B>`].

use anyhow::{Context as _, Result, bail};
use siphon::CompressedIndexerSpec;

use super::super::{
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId, KvStorage, LinearCtx},
    hy41_cpu::build_swa_topk_indices,
    layer_plan::KvSlotSlice,
    unified::{DecoderState, launch_rmsnorm},
};
use crate::linear_weights::{DeviceBuffer, GenericMixerWeights, LayerKvCache};

#[derive(Clone, Copy)]
pub(super) struct MlaFastParams {
    pub(super) local_l: usize,
    pub(super) n_toks: usize,
    pub(super) rms_eps: f32,
    pub(super) rows_per_slice: usize,
    pub(super) n_q: usize,
    pub(super) kv_lora_rank: usize,
    pub(super) qk_nope_head_dim: usize,
    pub(super) qk_rope_head_dim: usize,
    pub(super) v_head_dim: usize,
    pub(super) theta: f64,
    pub(super) window: Option<usize>,
    pub(super) output_gate: bool,
    pub(super) indexer: Option<CompressedIndexerSpec>,
    pub(super) all_slices_fit_topk: bool,
}

impl<B: DeviceBuffer> DecoderState<B> {
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "zero-sync single-slice GPU MLA + exact/DoSA compressed indexer pipeline"
    )]
    pub(super) fn run_mla_mixer_gpu_fast<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        p: MlaFastParams,
        sl: KvSlotSlice,
        lctx: LinearCtx,
    ) -> Result<()> {
        let MlaFastParams {
            local_l,
            n_toks,
            rms_eps,
            rows_per_slice,
            n_q,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            theta,
            window,
            output_gate,
            indexer,
            all_slices_fit_topk,
        } = p;
        let qk_dim = qk_nope_head_dim + qk_rope_head_dim;
        let latent_dim = kv_lora_rank + qk_rope_head_dim;
        debug_assert!(matches!(
            self.layers[local_l].mixer,
            GenericMixerWeights::Mla(_)
        ));
        let KvSlotSlice {
            slot,
            pos0,
            global_base,
            ..
        } = sl;
        let kv_len = pos0 + rows_per_slice;

        // A. GPU KV RMSNorm + interleaved RoPE into `kv_cache` & `mla_q_abs[.., kv_lora..]`.
        {
            let KvStorage::Monolithic(ref caches) = self.kv else {
                bail!("MLA mixer requires monolithic KV storage");
            };
            let LayerKvCache::MlaBf16 { ref kv, .. } = caches[local_l] else {
                bail!("MLA layer {local_l} missing MlaBf16 KV cache");
            };
            let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                unreachable!();
            };
            let mut prep = KernelArgs::new();
            prep.buf(&self.q_buf)
                .buf(&self.mla_kv_a)
                .buf(&mla.kv_a_norm)
                .buf(kv)
                .buf(&self.mla_q_abs)
                .u32(n_toks as u32)
                .u32(n_q as u32)
                .u32(kv_lora_rank as u32)
                .u32(qk_nope_head_dim as u32)
                .u32(qk_rope_head_dim as u32)
                .u32(pos0 as u32)
                .u32((global_base + pos0) as u32)
                .f32(rms_eps)
                .f32(theta as f32);
            driver.launch_kernel(
                KernelId::MlaKvRopePrepBf16,
                [(n_q + 1) as u32, n_toks as u32, 1],
                [128, 1, 1],
                0,
                &prep,
            )?;
        }

        // B. Single batched GPU dispatch for all `n_q` heads: `q_nope @ w_kc_t -> mla_q_abs[.., :kv_lora]`.
        {
            let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                unreachable!();
            };
            let mut ba = KernelArgs::new();
            ba.buf(&self.q_buf)
                .buf(&mla.w_kc_t)
                .buf(&self.mla_q_abs)
                .u32(n_toks as u32)
                .u32(n_q as u32)
                .u32(kv_lora_rank as u32)
                .u32(qk_nope_head_dim as u32)
                .u32(qk_dim as u32)
                .u32(latent_dim as u32);
            driver.launch_kernel(
                KernelId::BmmStridedBf16,
                [
                    (kv_lora_rank as u32).div_ceil(4),
                    n_q as u32,
                    (n_toks as u32).div_ceil(8),
                ],
                [128, 1, 1],
                0,
                &ba,
            )?;
        }

        // C. Optional DSA indexer token-key append, gated group pooling, and GPU Top-K selection
        //    (full-causal fast path for `ctx <= topk`; exact GPU radix-histogram OR DoSA++
        //    `flash-indexer` for `ctx > topk`), with zero host sync when DFly2.1 is absent!
        let eff_topk = if let Some(idx_spec) = indexer {
            let ih = idx_spec.n_heads;
            let id = idx_spec.head_dim;
            let kpool = idx_spec.kpool;
            let topk = idx_spec.topk;
            let nope_idx = id.saturating_sub(qk_rope_head_dim);
            let first_g = pos0 / kpool;
            let total_g = kv_len / kpool;
            {
                let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                    unreachable!();
                };
                let idx_w = mla
                    .indexer
                    .as_ref()
                    .context("indexed MLA missing indexer weights")?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &idx_w.wk,
                    BufSlice::full(&self.k_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                let KvStorage::Monolithic(ref caches) = self.kv else {
                    unreachable!();
                };
                let LayerKvCache::MlaBf16 {
                    idx_tok_k: Some(ref tok_buf),
                    idx_grp_k: Some(ref grp_buf),
                    ..
                } = caches[local_l]
                else {
                    bail!("indexed MLA missing idx_tok_k / idx_grp_k");
                };
                if !driver.try_launch_indexer_rmsnorm_tok_k_append(
                    &self.k_buf,
                    &idx_w.k_norm_w,
                    tok_buf,
                    n_toks,
                    id,
                    global_base + pos0,
                    rms_eps,
                )? {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.k_buf),
                        &idx_w.k_norm_w,
                        &self.v_buf,
                        rms_eps,
                        id,
                        n_toks,
                        0,
                    )?;
                    let mut ap = KernelArgs::new();
                    ap.buf(&self.v_buf)
                        .buf(tok_buf)
                        .u32(n_toks as u32)
                        .u32(id as u32)
                        .u32((global_base + pos0) as u32);
                    driver.launch_kernel(
                        KernelId::IndexerTokKAppendF32,
                        [n_toks as u32, 1, 1],
                        [128, 1, 1],
                        0,
                        &ap,
                    )?;
                }
                if total_g > first_g {
                    let n_new_g = total_g - first_g;
                    let mut pr = KernelArgs::new();
                    pr.buf(tok_buf)
                        .buf(&idx_w.pool_v_w)
                        .buf(&idx_w.pool_g_w)
                        .buf(&idx_w.pool_pos_bias)
                        .buf(&idx_w.pool_norm_w)
                        .buf(grp_buf)
                        .u32(n_new_g as u32)
                        .u32(kpool as u32)
                        .u32(id as u32)
                        .u32(nope_idx as u32)
                        .u32(qk_rope_head_dim as u32)
                        .u32((global_base + first_g * kpool) as u32)
                        .u32((global_base + first_g) as u32)
                        .u32(first_g as u32)
                        .f32(rms_eps)
                        .f32(theta as f32);
                    driver.launch_kernel(
                        KernelId::CompressedIndexerKeyPoolRopeF32,
                        [n_new_g as u32, 1, 1],
                        [128, 1, 1],
                        0,
                        &pr,
                    )?;
                }
            }

            if all_slices_fit_topk {
                let eff = kv_len.max(1);
                let mut tk = KernelArgs::new();
                tk.buf(&self.dsa_topk)
                    .u32(rows_per_slice as u32)
                    .u32(eff as u32)
                    .u32(pos0 as u32)
                    .u32(eff as u32);
                driver.launch_kernel(
                    KernelId::MlaSwaTopkI32,
                    [(eff as u32).div_ceil(128), rows_per_slice as u32, 1],
                    [128, 1, 1],
                    0,
                    &tk,
                )?;
                let dfly_tracks_layer = self.dfly2.as_ref().is_some_and(|d| {
                    d.spec
                        .target_index_layers
                        .contains(&(self.stage.start_layer + local_l))
                });
                if dfly_tracks_layer && rows_per_slice > 0 {
                    let KvStorage::Monolithic(ref mut caches) = self.kv else {
                        unreachable!();
                    };
                    let LayerKvCache::MlaBf16 {
                        ref mut last_topk,
                        ref mut last_chunk_topk,
                        ref mut last_chunk_topk_width,
                        ref mut last_chunk_topk_gpu_row,
                        ref mut last_chunk_topk_gpu_identity,
                        ..
                    } = caches[local_l]
                    else {
                        unreachable!();
                    };
                    if slot < last_topk.len() {
                        if !driver.has_kernel(KernelId::DflyBuildDraftIdxI32) {
                            let last_pos = pos0 + rows_per_slice - 1;
                            last_topk[slot].clear();
                            last_topk[slot].extend(
                                (0..=last_pos).map(|j| i32::try_from(j).unwrap_or(i32::MAX)),
                            );
                        }
                        last_chunk_topk[slot].clear();
                        last_chunk_topk_width[slot] = eff;
                        last_chunk_topk_gpu_row[slot] = rows_per_slice - 1;
                        last_chunk_topk_gpu_identity[slot] = true;
                    }
                }
                eff
            } else {
                // Long-context (`ctx > idx_spec.topk`) 100% GPU compressed indexing.
                {
                    let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                        unreachable!();
                    };
                    let idx_w = mla.indexer.as_ref().expect("indexer present");
                    let _ = driver.linear(
                        BufSlice::full(&self.mla_q_resid),
                        &idx_w.wq_b,
                        BufSlice::full(&self.dsa_idx_q),
                        n_toks,
                        false,
                        lctx,
                    )?;
                    let _ = driver.linear(
                        BufSlice::full(&self.normed),
                        &idx_w.weights_proj,
                        BufSlice::full(&self.dsa_idx_kw),
                        n_toks,
                        false,
                        lctx,
                    )?;
                }
                let need_qf32 = rows_per_slice * ih * id * 4;
                if need_qf32 > self.dsa_idx_q_f32.byte_len() {
                    self.dsa_idx_q_f32 = driver.alloc_zeros(need_qf32.next_power_of_two())?;
                }
                let need_wf32 = rows_per_slice * ih * 4;
                if need_wf32 > self.dsa_idx_weights_f32.byte_len() {
                    self.dsa_idx_weights_f32 = driver.alloc_zeros(need_wf32.next_power_of_two())?;
                }
                {
                    let mut qr = KernelArgs::new();
                    qr.buf(&self.dsa_idx_q)
                        .buf(&self.dsa_idx_kw)
                        .buf(&self.dsa_idx_q_f32)
                        .buf(&self.dsa_idx_weights_f32)
                        .u32(rows_per_slice as u32)
                        .u32(ih as u32)
                        .u32(id as u32)
                        .u32(nope_idx as u32)
                        .u32(qk_rope_head_dim as u32)
                        .u32(pos0 as u32)
                        .f32(theta as f32);
                    driver.launch_kernel(
                        KernelId::CompressedIndexerQRopeF32,
                        [ih as u32, rows_per_slice as u32, 1],
                        [128, 1, 1],
                        0,
                        &qr,
                    )?;
                }

                let prior_budget = topk.saturating_sub(kpool);
                let prior_group_budget = prior_budget / kpool;
                let scale = (ih as f32).powf(-0.5) * (id as f32).powf(-0.5);
                let use_dosa = total_g > 0
                    && prior_group_budget > 0
                    && self
                        .dosa_cfg
                        .should_use(rows_per_slice, total_g, prior_group_budget)
                    && driver.supports_dosa_compressed_f32()
                    && driver.has_kernel(KernelId::CompressedIndexerExpandGroupsI32);

                if use_dosa {
                    let need_grp_ids = rows_per_slice * prior_group_budget * 4;
                    if need_grp_ids > self.dsa_idx_scores.byte_len() {
                        self.dsa_idx_scores =
                            driver.alloc_zeros(need_grp_ids.next_power_of_two())?;
                    }
                    {
                        let KvStorage::Monolithic(ref caches) = self.kv else {
                            unreachable!();
                        };
                        let LayerKvCache::MlaBf16 {
                            idx_grp_k: Some(ref grp_buf),
                            ..
                        } = caches[local_l]
                        else {
                            unreachable!();
                        };
                        let grp_slice =
                            BufSlice::range(grp_buf, global_base * id * 4, total_g * id * 4);
                        driver.dosa_compressed_indexer_f32(
                            BufSlice::full(&self.dsa_idx_q_f32),
                            grp_slice,
                            BufSlice::full(&self.dsa_idx_weights_f32),
                            BufSlice::full(&self.dsa_idx_scores),
                            rows_per_slice,
                            ih,
                            id,
                            total_g,
                            pos0,
                            kpool,
                            prior_group_budget,
                            scale,
                            &self.dosa_cfg,
                        )?;
                    }
                    let mut ex = KernelArgs::new();
                    ex.buf(&self.dsa_idx_scores)
                        .buf(&self.dsa_topk)
                        .u32(rows_per_slice as u32)
                        .u32(prior_group_budget as u32)
                        .u32(pos0 as u32)
                        .u32(kpool as u32)
                        .u32(topk as u32);
                    driver.launch_kernel(
                        KernelId::CompressedIndexerExpandGroupsI32,
                        [rows_per_slice as u32, 1, 1],
                        [128, 1, 1],
                        0,
                        &ex,
                    )?;
                } else {
                    if total_g > 0 {
                        let need_scores = rows_per_slice * total_g * 4;
                        if need_scores > self.dsa_idx_scores.byte_len() {
                            self.dsa_idx_scores =
                                driver.alloc_zeros(need_scores.next_power_of_two())?;
                        }
                        let KvStorage::Monolithic(ref caches) = self.kv else {
                            unreachable!();
                        };
                        let LayerKvCache::MlaBf16 {
                            idx_grp_k: Some(ref grp_buf),
                            ..
                        } = caches[local_l]
                        else {
                            unreachable!();
                        };
                        let grp_slice =
                            BufSlice::range(grp_buf, global_base * id * 4, total_g * id * 4);
                        let mut sa = KernelArgs::new();
                        sa.buf(&self.dsa_idx_q_f32)
                            .slice(grp_slice)
                            .buf(&self.dsa_idx_weights_f32)
                            .buf(&self.dsa_idx_scores)
                            .u32(rows_per_slice as u32)
                            .u32(total_g as u32)
                            .u32(ih as u32)
                            .u32(id as u32)
                            .f32(scale);
                        driver.launch_kernel(
                            KernelId::CompressedIndexerGroupScoreF32,
                            [total_g as u32, rows_per_slice as u32, 1],
                            [128, 1, 1],
                            0,
                            &sa,
                        )?;
                    }
                    let mut sel = KernelArgs::new();
                    sel.buf(&self.dsa_idx_scores)
                        .buf(&self.dsa_topk)
                        .u32(rows_per_slice as u32)
                        .u32(total_g as u32)
                        .u32(pos0 as u32)
                        .u32(kpool as u32)
                        .u32(topk as u32);
                    driver.launch_kernel(
                        KernelId::CompressedIndexerSelectTopkI32,
                        [rows_per_slice as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        &sel,
                    )?;
                }

                // Record `last_chunk_topk` ONLY for layers in `dfly2.spec.target_index_layers`.
                // When `DflyBuildDraftIdxI32` is available, keep the slab 100% GPU-resident via
                // `copy_dtod` so target verify runs with ZERO host synchronization even at ctx > 2048!
                let dfly_tracks_layer = self.dfly2.as_ref().is_some_and(|d| {
                    d.spec
                        .target_index_layers
                        .contains(&(self.stage.start_layer + local_l))
                });
                if dfly_tracks_layer && rows_per_slice > 0 {
                    let bytes = rows_per_slice * topk * 4;
                    if driver.has_kernel(KernelId::DflyBuildDraftIdxI32) {
                        let KvStorage::Monolithic(ref mut caches) = self.kv else {
                            unreachable!();
                        };
                        let LayerKvCache::MlaBf16 {
                            ref mut last_chunk_topk,
                            ref mut last_chunk_topk_width,
                            ref mut last_chunk_topk_gpu,
                            ref mut last_chunk_topk_gpu_row,
                            ref mut last_chunk_topk_gpu_identity,
                            ..
                        } = caches[local_l]
                        else {
                            unreachable!();
                        };
                        if slot < last_chunk_topk_gpu.len() {
                            let need_alloc = last_chunk_topk_gpu[slot]
                                .as_ref()
                                .is_none_or(|b| b.byte_len() < bytes);
                            if need_alloc {
                                last_chunk_topk_gpu[slot] =
                                    Some(driver.alloc_zeros(bytes.next_power_of_two())?);
                            }
                            let dst_buf = last_chunk_topk_gpu[slot]
                                .as_mut()
                                .expect("allocated last_chunk_topk_gpu");
                            driver.copy_dtod(&self.dsa_topk, 0, dst_buf, 0, bytes)?;
                            last_chunk_topk[slot].clear();
                            last_chunk_topk_width[slot] = topk;
                            last_chunk_topk_gpu_row[slot] = rows_per_slice - 1;
                            last_chunk_topk_gpu_identity[slot] = false;
                        }
                    } else {
                        let mut raw_topk = vec![0u8; bytes];
                        driver.copy_dtoh(&self.dsa_topk, 0, &mut raw_topk)?;
                        let indices: Vec<i32> = raw_topk
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| i32::from_le_bytes(*c))
                            .collect();
                        let KvStorage::Monolithic(ref mut caches) = self.kv else {
                            unreachable!();
                        };
                        let LayerKvCache::MlaBf16 {
                            ref mut last_topk,
                            ref mut last_chunk_topk,
                            ref mut last_chunk_topk_width,
                            ref mut last_chunk_topk_gpu_identity,
                            ..
                        } = caches[local_l]
                        else {
                            unreachable!();
                        };
                        if slot < last_topk.len() {
                            let last = &indices[(rows_per_slice - 1) * topk..rows_per_slice * topk];
                            last_topk[slot].clear();
                            last_topk[slot].extend_from_slice(last);
                            last_chunk_topk[slot].clear();
                            last_chunk_topk[slot].extend_from_slice(&indices);
                            last_chunk_topk_width[slot] = topk;
                            last_chunk_topk_gpu_identity[slot] = false;
                        }
                    }
                }
                topk
            }
        } else {
            let win = window.unwrap_or(kv_len).max(1);
            let eff = win.min(kv_len).max(1);
            let mut tk = KernelArgs::new();
            tk.buf(&self.dsa_topk)
                .u32(rows_per_slice as u32)
                .u32(eff as u32)
                .u32(pos0 as u32)
                .u32(win as u32);
            driver.launch_kernel(
                KernelId::MlaSwaTopkI32,
                [(eff as u32).div_ceil(128), rows_per_slice as u32, 1],
                [128, 1, 1],
                0,
                &tk,
            )?;
            if self.dfly2.is_some() && rows_per_slice > 0 {
                let KvStorage::Monolithic(ref mut caches) = self.kv else {
                    unreachable!();
                };
                let LayerKvCache::MlaBf16 {
                    ref mut last_topk,
                    ref mut last_chunk_topk,
                    ref mut last_chunk_topk_width,
                    ..
                } = caches[local_l]
                else {
                    unreachable!();
                };
                if slot < last_topk.len() {
                    let last_pos = pos0 + rows_per_slice - 1;
                    last_topk[slot].resize(eff, -1);
                    build_swa_topk_indices(last_pos, win, &mut last_topk[slot]);
                    last_chunk_topk[slot].clear();
                    last_chunk_topk_width[slot] = eff;
                }
            }
            eff
        };

        // D. Sparse/SWA MLA attention -> `self.mla_head_out [n_toks, n_q, kv_lora_rank]`.
        {
            let KvStorage::Monolithic(ref caches) = self.kv else {
                unreachable!();
            };
            let LayerKvCache::MlaBf16 { ref kv, .. } = caches[local_l] else {
                unreachable!();
            };
            let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                unreachable!();
            };
            let kv_off = global_base * latent_dim * 2;
            let kv_len_b = kv_len * latent_dim * 2;
            let softmax_scale = 1.0 / (qk_dim as f32).sqrt();
            let mut ma = KernelArgs::new();
            ma.buf(&self.mla_q_abs)
                .slice(BufSlice::range(kv, kv_off, kv_len_b))
                .buf(&self.dsa_topk)
                .buf(&mla.sinks)
                .buf(&self.mla_head_out)
                .u32(rows_per_slice as u32)
                .u32(n_q as u32)
                .u32(latent_dim as u32)
                .u32(kv_lora_rank as u32)
                .u32(kv_len as u32)
                .u32(eff_topk as u32)
                .u32(pos0 as u32)
                .u32(1)
                .f32(softmax_scale);
            driver.launch_kernel(
                KernelId::MlaSparseKvShareAttnSinkBf16,
                [n_q as u32, rows_per_slice as u32, 1],
                [128, 1, 1],
                0,
                &ma,
            )?;
        }

        // E. Single batched GPU dispatch for all `n_q` heads: `mla_head_out @ w_vc -> attn_out`.
        {
            let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                unreachable!();
            };
            let mut ba = KernelArgs::new();
            ba.buf(&self.mla_head_out)
                .buf(&mla.w_vc)
                .buf(&self.attn_out)
                .u32(n_toks as u32)
                .u32(n_q as u32)
                .u32(v_head_dim as u32)
                .u32(kv_lora_rank as u32)
                .u32(kv_lora_rank as u32)
                .u32(v_head_dim as u32);
            driver.launch_kernel(
                KernelId::BmmStridedBf16,
                [
                    (v_head_dim as u32).div_ceil(4),
                    n_q as u32,
                    (n_toks as u32).div_ceil(8),
                ],
                [128, 1, 1],
                0,
                &ba,
            )?;
        }

        // F. Optional sigmoid output gate + `o_proj`.
        let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
            unreachable!();
        };
        if output_gate {
            let n_elems = (n_toks * n_q * v_head_dim) as u32;
            let mut ga = KernelArgs::new();
            ga.buf(&self.attn_out)
                .buf(&self.gate_buf)
                .buf(&self.q_buf)
                .u32(n_elems);
            driver.launch_kernel(
                KernelId::AttnSigmoidGateBf16,
                [n_elems.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &ga,
            )?;
            let _ = driver.linear(
                BufSlice::full(&self.q_buf),
                &mla.o_proj,
                BufSlice::full(&self.sub_out),
                n_toks,
                false,
                lctx,
            )?;
        } else {
            let _ = driver.linear(
                BufSlice::full(&self.attn_out),
                &mla.o_proj,
                BufSlice::full(&self.sub_out),
                n_toks,
                false,
                lctx,
            )?;
        }
        Ok(())
    }
}
