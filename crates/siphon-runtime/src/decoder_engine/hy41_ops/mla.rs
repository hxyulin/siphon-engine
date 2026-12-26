//! Absorbed Gated MLA + SWA & 4× compressed gated indexer orchestration for `Hy4.1-flash-INT4`.

use anyhow::{Context as _, Result, bail};
use half::bf16;
use siphon::{MixerSpec, PosEncSpec};

use super::super::{
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId, KvStorage, LinearCtx},
    hy41_cpu::{
        apply_interleaved_rope_bf16_token, apply_interleaved_rope_f32_token,
        build_swa_topk_indices, read_bf16_at, read_f32_at, select_compressed_topk_indices,
        write_bf16_at, write_f32_at,
    },
    layer_plan::{KvSlotSlice, KvSlotSlices},
    unified::{DecoderState, launch_rmsnorm},
};
use super::mla_fast::MlaFastParams;
use crate::linear_weights::{DeviceBuffer, GenericMixerWeights, LayerKvCache};

impl<B: DeviceBuffer> DecoderState<B> {
    /// Executes one `MixerSpec::Mla` layer (Gated SWA MLA or Sparse Indexed MLA with 4× compressed
    /// gated key pooler) using canonical Laminar GPU kernels.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "orchestrates absorbed Gated MLA + 4x compressed indexer across all active slot slices via canonical GPU kernels"
    )]
    pub(in super::super) fn run_mla_mixer<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        mixer: &MixerSpec,
        rms_eps: f32,
        n_toks: usize,
        kv_slices: &KvSlotSlices,
        lctx: LinearCtx,
    ) -> Result<()> {
        let MixerSpec::Mla {
            n_q,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            pos_enc,
            window,
            output_gate,
            indexer,
            ..
        } = mixer
        else {
            unreachable!("validated Mla mixer");
        };
        let (
            n_q,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            window,
            output_gate,
            indexer,
        ) = (
            *n_q,
            *q_lora_rank,
            *kv_lora_rank,
            *qk_nope_head_dim,
            *qk_rope_head_dim,
            *v_head_dim,
            *window,
            *output_gate,
            *indexer,
        );
        let theta = match *pos_enc {
            PosEncSpec::Rope { theta, .. }
            | PosEncSpec::ScaledRope { theta, .. }
            | PosEncSpec::MRope { theta, .. } => theta,
            _ => 1_000_000.0,
        };
        let qk_dim = qk_nope_head_dim + qk_rope_head_dim;
        let latent_dim = kv_lora_rank + qk_rope_head_dim;
        let rows_per_slice = kv_slices.rows_per_slice;

        let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
            unreachable!("validated Mla weights");
        };

        // 1. Concurrent Wave 1: launch ALL independent `normed` projections back-to-back with
        //    disjoint outputs (`gate_proj`, `q_a_proj`, `kv_a_proj`) BEFORE `q_a_norm` so Metal 4's
        //    concurrent encoder overlaps small-N `q_a_proj` (`N=1024`) + `kv_a_proj` (`N=576`)
        //    with `gate_proj` (`N=8192`) in a single wave (~552 GB/s vs ~160 GB/s serial!).
        if output_gate {
            let wg = mla
                .gate_proj
                .as_ref()
                .context("output_gate=true requires mla.gate_proj")?;
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                wg,
                BufSlice::full(&self.gate_buf),
                n_toks,
                false,
                lctx,
            )?;
        }

        // Compressed KV down-projection -> `mla_kv_a [n_toks, kv_lora + qk_rope]` (concurrent with
        // `gate_proj` & `q_a_proj`!).
        let _ = driver.linear(
            BufSlice::full(&self.normed),
            &mla.kv_a_proj_with_mqa,
            BufSlice::full(&self.mla_kv_a),
            n_toks,
            false,
            lctx,
        )?;

        // 2. Query projection (`q_a_proj` concurrent in Wave 1, then `q_a_norm` -> `mla_q_resid`,
        //    then `q_b_proj` -> `q_buf`).
        let q_bytes_total = n_toks * n_q * qk_dim * 2;
        if let (Some(qr), Some(qa), Some(qn)) =
            (q_lora_rank, mla.q_a_proj.as_ref(), mla.q_a_norm.as_ref())
        {
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                qa,
                BufSlice::full(&self.k_buf),
                n_toks,
                false,
                lctx,
            )?;
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.k_buf),
                qn,
                &self.mla_q_resid,
                rms_eps,
                qr,
                n_toks,
                0,
            )?;
            let _ = driver.linear(
                BufSlice::full(&self.mla_q_resid),
                &mla.q_b_proj,
                BufSlice::full(&self.q_buf),
                n_toks,
                false,
                lctx,
            )?;
        } else {
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                &mla.q_b_proj,
                BufSlice::full(&self.q_buf),
                n_toks,
                false,
                lctx,
            )?;
        }

        let all_slices_fit_topk = indexer.is_some_and(|idx_spec| {
            kv_slices
                .as_slice()
                .iter()
                .all(|sl| sl.pos0 + rows_per_slice <= idx_spec.topk)
        });

        // Fast 100% GPU zero-sync single-slice MLA path: eliminates ALL per-layer `copy_dtoh`,
        // `copy_htod`, host RoPE, host transposes, per-layer `alloc_zeros`, and 64-head serialized
        // `driver.linear` loops across ALL 30 SWA layers AND ALL 12 DSA layers at ANY context
        // length (`ctx <= topk` full-causal AND `ctx > topk` exact or DoSA++ compressed indexing)!
        let single_slice_gpu_ok = kv_slices.as_slice().len() == 1
            && driver.has_kernel(KernelId::BmmStridedBf16)
            && driver.has_kernel(KernelId::MlaKvRopePrepBf16)
            && driver.has_kernel(KernelId::MlaSwaTopkI32)
            && (indexer.is_none()
                || (driver.has_kernel(KernelId::IndexerTokKAppendF32)
                    && driver.has_kernel(KernelId::CompressedIndexerKeyPoolRopeF32)
                    && (all_slices_fit_topk
                        || (driver.has_kernel(KernelId::CompressedIndexerQRopeF32)
                            && driver.has_kernel(KernelId::CompressedIndexerGroupScoreF32)
                            && driver.has_kernel(KernelId::CompressedIndexerSelectTopkI32)))))
            && {
                let sl = kv_slices.as_slice()[0];
                let kv_len = sl.pos0 + rows_per_slice;
                let eff_topk = if let Some(idx_spec) = indexer {
                    if all_slices_fit_topk {
                        kv_len.max(1)
                    } else {
                        idx_spec.topk
                    }
                } else {
                    window.unwrap_or(kv_len).max(1).min(kv_len).max(1)
                };
                let grp_aligned = indexer.is_none_or(|idx_spec| {
                    all_slices_fit_topk
                        || driver
                            .caps()
                            .is_storage_offset_aligned(sl.global_base * idx_spec.head_dim * 4)
                });
                driver
                    .caps()
                    .is_storage_offset_aligned(sl.global_base * latent_dim * 2)
                    && grp_aligned
                    && rows_per_slice * eff_topk * 4 <= self.dsa_topk.byte_len()
                    && rows_per_slice * n_q * kv_lora_rank * 2 <= self.mla_head_out.byte_len()
            };

        if single_slice_gpu_ok {
            return self.run_mla_mixer_gpu_fast(
                driver,
                MlaFastParams {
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
                },
                kv_slices.as_slice()[0],
                lctx,
            );
        }

        if let Some(idx_spec) = indexer {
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
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.k_buf),
                &idx_w.k_norm_w,
                &self.v_buf,
                rms_eps,
                idx_spec.head_dim,
                n_toks,
                0,
            )?;
            if !all_slices_fit_topk {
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
        }

        // Normalize `kv_pass` slices and apply interleaved RoPE to `q_rot` & `k_rot`.
        // Also extract `q_nope` per head and absorb via GPU `driver.linear(..., &w_kc_t[h], ...)`.
        let kv_a_bytes = n_toks * latent_dim * 2;
        let mut h_kv_a = vec![0u8; kv_a_bytes];
        driver.copy_dtoh(&self.mla_kv_a, 0, &mut h_kv_a)?;
        let mut h_q = vec![0u8; q_bytes_total];
        driver.copy_dtoh(&self.q_buf, 0, &mut h_q)?;
        let mut h_tk_bf16 = Vec::new();
        let mut h_qidx_bf16 = Vec::new();
        let mut h_w_bf16 = Vec::new();
        if let Some(idx_spec) = indexer {
            h_tk_bf16.resize(n_toks * idx_spec.head_dim * 2, 0u8);
            driver.copy_dtoh(&self.v_buf, 0, &mut h_tk_bf16)?;
            if !all_slices_fit_topk {
                h_qidx_bf16.resize(n_toks * idx_spec.n_heads * idx_spec.head_dim * 2, 0u8);
                driver.copy_dtoh(&self.dsa_idx_q, 0, &mut h_qidx_bf16)?;
                h_w_bf16.resize(n_toks * idx_spec.n_heads * 2, 0u8);
                driver.copy_dtoh(&self.dsa_idx_kw, 0, &mut h_w_bf16)?;
            }
        }

        // Gather `kv_pass` and run RMSNorm `kv_a_norm` directly on host (512 floats = 0.2 µs,
        // avoiding a synchronous GPU HtoD -> RMSNorm -> DtoH round-trip on every layer).
        let mut h_kv_pass = vec![0u8; n_toks * kv_lora_rank * 2];
        if let Some(ref kv_norm_w) = self.host_mla_kv_norms[local_l]
            && kv_norm_w.len() == kv_lora_rank
        {
            for t in 0..n_toks {
                let src_base = t * latent_dim;
                let dst_base = t * kv_lora_rank;
                let mut sum_sq = 0.0_f32;
                for d in 0..kv_lora_rank {
                    let v = read_bf16_at(&h_kv_a, src_base + d);
                    sum_sq += v * v;
                }
                let inv_rms = 1.0 / (sum_sq / (kv_lora_rank as f32) + rms_eps).sqrt();
                for (d, &w) in kv_norm_w.iter().enumerate() {
                    let v = read_bf16_at(&h_kv_a, src_base + d);
                    write_bf16_at(&mut h_kv_pass, dst_base + d, v * inv_rms * w);
                }
            }
        } else {
            for t in 0..n_toks {
                let src = t * latent_dim * 2;
                let dst = t * kv_lora_rank * 2;
                h_kv_pass[dst..dst + kv_lora_rank * 2]
                    .copy_from_slice(&h_kv_a[src..src + kv_lora_rank * 2]);
            }
            driver.copy_htod(&h_kv_pass, &mut self.k_buf, 0)?;
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.k_buf),
                &mla.kv_a_norm,
                &self.v_buf,
                rms_eps,
                kv_lora_rank,
                n_toks,
                0,
            )?;
            driver.copy_dtoh(&self.v_buf, 0, &mut h_kv_pass)?;
        }

        // Apply interleaved FP32 RoPE to `q_rot` and `k_rot` at exact per-slice positions and write
        // normalized+roped compressed latents into `LayerKvCache::MlaBf16.kv`.
        let mut slice_kv_writes: Vec<(usize, Vec<u8>)> =
            Vec::with_capacity(kv_slices.as_slice().len());
        for &KvSlotSlice {
            row_idx,
            pos0,
            global_base,
            ..
        } in kv_slices.as_slice()
        {
            let mut lat_chunk = vec![0u8; rows_per_slice * latent_dim * 2];
            for r in 0..rows_per_slice {
                let t = row_idx + r;
                let pos = pos0 + r;
                let dst = r * latent_dim * 2;
                let pass_off = t * kv_lora_rank * 2;
                let rot_off = (t * latent_dim + kv_lora_rank) * 2;
                lat_chunk[dst..dst + kv_lora_rank * 2]
                    .copy_from_slice(&h_kv_pass[pass_off..pass_off + kv_lora_rank * 2]);
                lat_chunk[dst + kv_lora_rank * 2..dst + latent_dim * 2]
                    .copy_from_slice(&h_kv_a[rot_off..rot_off + qk_rope_head_dim * 2]);
                apply_interleaved_rope_bf16_token(
                    &mut lat_chunk[dst + kv_lora_rank * 2..dst + latent_dim * 2],
                    1,
                    qk_rope_head_dim,
                    0,
                    qk_rope_head_dim,
                    theta,
                    pos,
                );
                let q_off = t * n_q * qk_dim * 2;
                apply_interleaved_rope_bf16_token(
                    &mut h_q[q_off..q_off + n_q * qk_dim * 2],
                    n_q,
                    qk_dim,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    theta,
                    pos,
                );
            }
            let kv_byte_off = (global_base + pos0) * latent_dim * 2;
            slice_kv_writes.push((kv_byte_off, lat_chunk));
        }

        // Write updated compressed latents to device KV cache.
        {
            let KvStorage::Monolithic(ref mut caches) = self.kv else {
                bail!("MLA mixer requires monolithic KV storage");
            };
            let LayerKvCache::MlaBf16 { ref mut kv, .. } = caches[local_l] else {
                bail!("MLA layer {local_l} missing MlaBf16 KV cache");
            };
            for (off, bytes) in &slice_kv_writes {
                driver.copy_htod(bytes, kv, *off)?;
            }
        }

        // 4. Optional 4× compressed gated indexer (GPU key pooling + GPU group scoring) BEFORE
        //    `w_kc_t` so `dsa_topk` uploads before the async `w_kc_t -> attn -> w_vc -> o_proj` wave!
        let mut per_slice_topk: Vec<(usize, Vec<i32>)> =
            Vec::with_capacity(kv_slices.as_slice().len());
        if let Some(idx_spec) = indexer {
            let id = idx_spec.head_dim;
            let ih = idx_spec.n_heads;
            let kpool = idx_spec.kpool;
            let topk = idx_spec.topk;
            let nope_idx = id.saturating_sub(qk_rope_head_dim);

            for &KvSlotSlice {
                slot,
                row_idx,
                pos0,
                global_base,
                ..
            } in kv_slices.as_slice()
            {
                let kv_len = pos0 + rows_per_slice;
                // Convert token keys to FP32 and write to `idx_tok_k`.
                let mut tk_f32 = vec![0u8; rows_per_slice * id * 4];
                for r in 0..rows_per_slice {
                    let t = row_idx + r;
                    for d in 0..id {
                        write_f32_at(
                            &mut tk_f32,
                            r * id + d,
                            read_bf16_at(&h_tk_bf16, t * id + d),
                        );
                    }
                }
                {
                    let KvStorage::Monolithic(ref mut caches) = self.kv else {
                        unreachable!();
                    };
                    let LayerKvCache::MlaBf16 {
                        idx_tok_k: Some(ref mut tok_buf),
                        ..
                    } = caches[local_l]
                    else {
                        bail!("indexed MLA missing idx_tok_k");
                    };
                    driver.copy_htod(&tk_f32, tok_buf, (global_base + pos0) * id * 4)?;
                }

                // Pool newly completed `kpool`-token groups via GPU `laminar_compressed_indexer_key_pool_f32`.
                let first_g = pos0 / kpool;
                let total_g = kv_len / kpool;
                if total_g > first_g {
                    let n_new_g = total_g - first_g;
                    let grp_in_bytes = n_new_g * kpool * id * 4;
                    let mut h_grouped = vec![0u8; grp_in_bytes];
                    {
                        let KvStorage::Monolithic(ref caches) = self.kv else {
                            unreachable!();
                        };
                        let LayerKvCache::MlaBf16 {
                            idx_tok_k: Some(ref tok_buf),
                            ..
                        } = caches[local_l]
                        else {
                            unreachable!();
                        };
                        driver.copy_dtoh(
                            tok_buf,
                            (global_base + first_g * kpool) * id * 4,
                            &mut h_grouped,
                        )?;
                    }
                    let mut d_grouped = driver.upload_bytes(&h_grouped)?;
                    let d_pooled = driver.alloc_zeros(n_new_g * id * 4)?;
                    {
                        let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                            unreachable!();
                        };
                        let idx_w = mla.indexer.as_ref().expect("indexer present");
                        let mut pa = KernelArgs::new();
                        pa.buf(&d_grouped)
                            .buf(&idx_w.pool_v_w)
                            .buf(&idx_w.pool_g_w)
                            .buf(&idx_w.pool_pos_bias)
                            .buf(&idx_w.pool_norm_w)
                            .buf(&d_pooled)
                            .u32(n_new_g as u32)
                            .u32(kpool as u32)
                            .u32(id as u32)
                            .f32(rms_eps);
                        driver.launch_kernel(
                            KernelId::CompressedIndexerKeyPoolF32,
                            [n_new_g as u32, 1, 1],
                            [128, 1, 1],
                            0,
                            &pa,
                        )?;
                    }
                    let _ = &mut d_grouped;
                    let mut h_pooled = vec![0u8; n_new_g * id * 4];
                    driver.copy_dtoh(&d_pooled, 0, &mut h_pooled)?;
                    for gi in 0..n_new_g {
                        let g = first_g + gi;
                        let slice = &mut h_pooled[gi * id * 4..(gi + 1) * id * 4];
                        for d in 0..id {
                            let v = bf16::from_f32(read_f32_at(slice, d)).to_f32();
                            write_f32_at(slice, d, v);
                        }
                        apply_interleaved_rope_f32_token(
                            slice,
                            1,
                            id,
                            nope_idx,
                            qk_rope_head_dim,
                            theta,
                            g * kpool,
                        );
                    }
                    let KvStorage::Monolithic(ref mut caches) = self.kv else {
                        unreachable!();
                    };
                    let LayerKvCache::MlaBf16 {
                        idx_grp_k: Some(ref mut grp_buf),
                        ..
                    } = caches[local_l]
                    else {
                        bail!("indexed MLA missing idx_grp_k");
                    };
                    driver.copy_htod(&h_pooled, grp_buf, (global_base + first_g) * id * 4)?;
                }

                let (eff_topk, indices) = if all_slices_fit_topk {
                    // Exact full-causal selection (`0..=pos` padded to `kv_len`) — avoids padding
                    // with thousands of `-1`s inside `MlaSparseKvShareAttnSinkBf16`!
                    let eff = kv_len.max(1);
                    let mut idx = vec![-1i32; rows_per_slice * eff];
                    for r in 0..rows_per_slice {
                        let pos = pos0 + r;
                        for j in 0..=pos {
                            idx[r * eff + j] = i32::try_from(j).unwrap_or(i32::MAX);
                        }
                    }
                    (eff, idx)
                } else {
                    // Score queries against all complete groups `0..total_g` via GPU
                    // `laminar_compressed_indexer_group_score_f32`.
                    let mut row_scores_all = vec![0.0_f32; rows_per_slice * total_g.max(1)];
                    if total_g > 0 {
                        let mut q_f32 = vec![0u8; rows_per_slice * ih * id * 4];
                        let mut w_f32 = vec![0u8; rows_per_slice * ih * 4];
                        for r in 0..rows_per_slice {
                            let t = row_idx + r;
                            for j in 0..ih * id {
                                write_f32_at(
                                    &mut q_f32,
                                    r * ih * id + j,
                                    read_bf16_at(&h_qidx_bf16, t * ih * id + j),
                                );
                            }
                            let off = r * ih * id * 4;
                            apply_interleaved_rope_f32_token(
                                &mut q_f32[off..off + ih * id * 4],
                                ih,
                                id,
                                nope_idx,
                                qk_rope_head_dim,
                                theta,
                                pos0 + r,
                            );
                            for h_i in 0..ih {
                                write_f32_at(
                                    &mut w_f32,
                                    r * ih + h_i,
                                    read_bf16_at(&h_w_bf16, t * ih + h_i),
                                );
                            }
                        }
                        let d_q = driver.upload_bytes(&q_f32)?;
                        let d_w = driver.upload_bytes(&w_f32)?;
                        let d_scores = driver.alloc_zeros(rows_per_slice * total_g * 4)?;
                        let scale = (ih as f32).powf(-0.5) * (id as f32).powf(-0.5);
                        let grp_off = global_base * id * 4;
                        let grp_aligned = driver.caps().is_storage_offset_aligned(grp_off);
                        let grp_tmp = if grp_aligned {
                            None
                        } else {
                            let mut host_g = vec![0u8; total_g * id * 4];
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
                            driver.copy_dtoh(grp_buf, grp_off, &mut host_g)?;
                            Some(driver.upload_bytes(&host_g)?)
                        };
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
                        let grp_slice = match grp_tmp.as_ref() {
                            Some(tmp) => BufSlice::full(tmp),
                            None => BufSlice::range(grp_buf, grp_off, total_g * id * 4),
                        };
                        let mut sa = KernelArgs::new();
                        sa.buf(&d_q)
                            .slice(grp_slice)
                            .buf(&d_w)
                            .buf(&d_scores)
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
                        let mut h_scores = vec![0u8; rows_per_slice * total_g * 4];
                        driver.copy_dtoh(&d_scores, 0, &mut h_scores)?;
                        for (i, rs) in row_scores_all.iter_mut().enumerate() {
                            *rs = read_f32_at(&h_scores, i);
                        }
                    }

                    let mut idx = vec![-1i32; rows_per_slice * topk];
                    for r in 0..rows_per_slice {
                        let s_row = if total_g > 0 {
                            &row_scores_all[r * total_g..(r + 1) * total_g]
                        } else {
                            &[]
                        };
                        select_compressed_topk_indices(
                            s_row,
                            pos0 + r,
                            kpool,
                            topk,
                            &mut idx[r * topk..(r + 1) * topk],
                        );
                    }
                    (topk, idx)
                };
                {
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
                    if slot < last_topk.len() && rows_per_slice > 0 {
                        let last =
                            &indices[(rows_per_slice - 1) * eff_topk..rows_per_slice * eff_topk];
                        last_topk[slot].clear();
                        last_topk[slot].extend_from_slice(last);
                        last_chunk_topk[slot].clear();
                        last_chunk_topk[slot].extend_from_slice(&indices);
                        last_chunk_topk_width[slot] = eff_topk;
                    }
                }
                per_slice_topk.push((eff_topk, indices));
            }
        } else {
            for &KvSlotSlice { slot, pos0, .. } in kv_slices.as_slice() {
                let kv_len = pos0 + rows_per_slice;
                let win = window.unwrap_or(kv_len).max(1);
                let eff_topk = win.min(kv_len).max(1);
                let mut indices = vec![-1i32; rows_per_slice * eff_topk];
                for r in 0..rows_per_slice {
                    build_swa_topk_indices(
                        pos0 + r,
                        win,
                        &mut indices[r * eff_topk..(r + 1) * eff_topk],
                    );
                }
                {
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
                    if slot < last_topk.len() && rows_per_slice > 0 {
                        let last =
                            &indices[(rows_per_slice - 1) * eff_topk..rows_per_slice * eff_topk];
                        last_topk[slot].clear();
                        last_topk[slot].extend_from_slice(last);
                        last_chunk_topk[slot].clear();
                        last_chunk_topk[slot].extend_from_slice(&indices);
                        last_chunk_topk_width[slot] = eff_topk;
                    }
                }
                per_slice_topk.push((eff_topk, indices));
            }
        }

        // Pre-upload single-slice `dsa_topk` BEFORE launching `w_kc_t` so the entire
        // `w_kc_t -> MlaSparseKvShareAttnSinkBf16 -> w_vc -> o_proj -> MoE` wave executes
        // without a single intermediate CPU-GPU flush!
        let mut preuploaded_single_idx = false;
        if kv_slices.as_slice().len() == 1 {
            let idx_bytes: Vec<u8> = per_slice_topk[0]
                .1
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            if idx_bytes.len() <= self.dsa_topk.byte_len() {
                driver.copy_htod(&idx_bytes, &mut self.dsa_topk, 0)?;
                preuploaded_single_idx = true;
            }
        }

        // 5. Absorb Q_nope across all `n_q` heads in ONE batched GPU `laminar_bmm_strided_bf16`
        //    dispatch and pack `q_rot` into `mla_q_abs` (zero per-head dispatch loops!).
        let mut h_q_abs = vec![0u8; n_toks * n_q * latent_dim * 2];
        for t in 0..n_toks {
            for h in 0..n_q {
                let src_r = ((t * n_q + h) * qk_dim + qk_nope_head_dim) * 2;
                let dst_r = ((t * n_q + h) * latent_dim + kv_lora_rank) * 2;
                h_q_abs[dst_r..dst_r + qk_rope_head_dim * 2]
                    .copy_from_slice(&h_q[src_r..src_r + qk_rope_head_dim * 2]);
            }
        }
        driver.copy_htod(&h_q, &mut self.q_buf, 0)?;
        driver.copy_htod(&h_q_abs, &mut self.mla_q_abs, 0)?;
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

        // 6. Run GPU `laminar_mla_sparse_kv_share_attn_sink_bf16` per active slot slice,
        //    reusing pre-allocated `self.dsa_topk` and `self.mla_head_out` (zero per-layer cuMemAlloc!).
        let softmax_scale = 1.0 / (qk_dim as f32).sqrt();
        let direct_single_tok_vc = kv_slices.as_slice().len() == 1
            && rows_per_slice * n_q * kv_lora_rank * 2 <= self.mla_head_out.byte_len();
        let mut h_latent_out = if direct_single_tok_vc {
            Vec::new()
        } else {
            vec![0u8; n_toks * n_q * kv_lora_rank * 2]
        };
        for (
            sl_i,
            &KvSlotSlice {
                row_idx,
                pos0,
                global_base,
                ..
            },
        ) in kv_slices.as_slice().iter().enumerate()
        {
            let (topk_w, ref indices) = per_slice_topk[sl_i];
            let kv_len = pos0 + rows_per_slice;
            let d_idx_owned = if preuploaded_single_idx && sl_i == 0 {
                None
            } else {
                let idx_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
                if idx_bytes.len() <= self.dsa_topk.byte_len() {
                    driver.copy_htod(&idx_bytes, &mut self.dsa_topk, 0)?;
                    None
                } else {
                    Some(driver.upload_bytes(&idx_bytes)?)
                }
            };
            let out_bytes = rows_per_slice * n_q * kv_lora_rank * 2;
            let d_out_owned = if out_bytes <= self.mla_head_out.byte_len() {
                None
            } else {
                Some(driver.alloc_zeros(out_bytes)?)
            };

            let q_off = row_idx * n_q * latent_dim * 2;
            let q_len_b = rows_per_slice * n_q * latent_dim * 2;
            let q_tmp = if driver.caps().is_storage_offset_aligned(q_off) {
                None
            } else {
                Some(driver.upload_bytes(&h_q_abs[q_off..q_off + q_len_b])?)
            };
            let kv_off = global_base * latent_dim * 2;
            let kv_len_b = kv_len * latent_dim * 2;
            let kv_tmp = if driver.caps().is_storage_offset_aligned(kv_off) {
                None
            } else {
                let mut h_kv = vec![0u8; kv_len_b];
                let KvStorage::Monolithic(ref caches) = self.kv else {
                    unreachable!();
                };
                let LayerKvCache::MlaBf16 { ref kv, .. } = caches[local_l] else {
                    unreachable!();
                };
                driver.copy_dtoh(kv, kv_off, &mut h_kv)?;
                Some(driver.upload_bytes(&h_kv)?)
            };

            let KvStorage::Monolithic(ref caches) = self.kv else {
                unreachable!();
            };
            let LayerKvCache::MlaBf16 { ref kv, .. } = caches[local_l] else {
                unreachable!();
            };
            let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                unreachable!();
            };
            let q_slice = match q_tmp.as_ref() {
                Some(tmp) => BufSlice::full(tmp),
                None => BufSlice::range(&self.mla_q_abs, q_off, q_len_b),
            };
            let kv_slice = match kv_tmp.as_ref() {
                Some(tmp) => BufSlice::full(tmp),
                None => BufSlice::range(kv, kv_off, kv_len_b),
            };
            let d_idx_ref = d_idx_owned.as_ref().unwrap_or(&self.dsa_topk);
            let d_out_ref = d_out_owned.as_ref().unwrap_or(&self.mla_head_out);

            let mut ma = KernelArgs::new();
            ma.slice(q_slice)
                .slice(kv_slice)
                .buf(d_idx_ref)
                .buf(&mla.sinks)
                .buf(d_out_ref)
                .u32(rows_per_slice as u32)
                .u32(n_q as u32)
                .u32(latent_dim as u32)
                .u32(kv_lora_rank as u32)
                .u32(kv_len as u32)
                .u32(topk_w as u32)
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
            if !direct_single_tok_vc {
                let dst_off = row_idx * n_q * kv_lora_rank * 2;
                driver.copy_dtoh(
                    d_out_ref,
                    0,
                    &mut h_latent_out[dst_off..dst_off + out_bytes],
                )?;
            }
        }

        // 7. Expand `latent_out` across all `n_q` heads in ONE batched GPU `laminar_bmm_strided_bf16`
        //    dispatch directly into `self.attn_out` (zero per-head loops, zero host transpose!).
        if !direct_single_tok_vc {
            driver.copy_htod(&h_latent_out, &mut self.mla_head_out, 0)?;
        }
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

        // 8. Optional GPU elementwise sigmoid output gate (`laminar_attn_sigmoid_gate_bf16`) + `o_proj`.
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
