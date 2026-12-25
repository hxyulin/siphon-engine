//! Driver-agnostic GPU orchestration for `Hy4.1-flash-INT4` operators on [`DecoderState<B>`]:
//! - 4-stream Independent Hyper-Connections (`laminar_ihc_pre_mix_bf16`, `laminar_ihc_post_inject_bf16`)
//! - Absorbed Gated MLA + SWA & 4× compressed gated indexer (`laminar_compressed_indexer_key_pool_f32`,
//!   `laminar_compressed_indexer_group_score_f32`, `laminar_mla_sparse_kv_share_attn_sink_bf16`,
//!   `laminar_attn_sigmoid_gate_bf16`)
//! - Symmetric INT4-G128 3D stacked LatentMoE (`laminar_moe_int4_g128_gate_up_swiglu_bf16`,
//!   `laminar_moe_int4_g128_down_combine_bf16`) + SwiGLU shared experts.

use anyhow::{Context as _, Result, bail};
use half::bf16;
use siphon::{FfnSpec, MixerSpec, MoeActivation, PosEncSpec, ResidualSpec, RouterKind};

use super::{
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId, KvStorage, LinearCtx},
    hy41_cpu::{
        apply_interleaved_rope_bf16_token, apply_interleaved_rope_f32_token,
        build_swa_topk_indices, hy41_router_group_topk_cpu, ihc_embed_expand_bf16_cpu,
        read_bf16_at, read_f32_at, select_compressed_topk_indices, write_bf16_at, write_f32_at,
    },
    hy41_expert_cache::Int4G128ExpertSlruCache,
    layer_plan::{KvSlotSlice, KvSlotSlices},
    unified::{DecoderState, launch_add_inplace, launch_rmsnorm},
};
use crate::linear_weights::{
    DeviceBuffer, GenericFfnWeights, GenericIhcWeights, GenericMixerWeights, LayerKvCache,
    LinearWeight, StackedExpertWeights,
};

/// Next iHC pre-mix target fused directly onto the preceding sub-block's post-inject kernel.
#[derive(Clone, Copy, Debug)]
pub(super) enum IhcPreMixTarget {
    LayerAttn(usize),
    LayerFfn(usize),
    Head,
}

impl<B: DeviceBuffer> DecoderState<B> {
    /// Expands `[n_toks, H]` BF16 embeddings in `self.residual` across `num_streams` into
    /// `self.ihc_streams` (`[n_toks, num_streams, H]` BF16) via async `copy_dtod` (zero CPU sync)
    /// for decode/verify chunks, falling back to host replication only for large prefill chunks.
    pub(super) fn run_ihc_embed_expand<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        n_toks: usize,
        num_streams: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let row_bytes = h * 2;
        if n_toks <= 32 {
            for t in 0..n_toks {
                let src_off = t * row_bytes;
                for s in 0..num_streams {
                    let dst_off = (t * num_streams + s) * row_bytes;
                    driver.copy_dtod(
                        &self.residual,
                        src_off,
                        &mut self.ihc_streams,
                        dst_off,
                        row_bytes,
                    )?;
                }
            }
            return Ok(());
        }
        let emb_bytes = n_toks * row_bytes;
        let mut h_emb = vec![0u8; emb_bytes];
        driver.copy_dtoh(&self.residual, 0, &mut h_emb)?;
        let mut h_streams = vec![0u8; n_toks * num_streams * row_bytes];
        ihc_embed_expand_bf16_cpu(&h_emb, &mut h_streams, n_toks, num_streams, h);
        driver.copy_htod(&h_streams, &mut self.ihc_streams, 0)
    }

    /// Runs `laminar_ihc_pre_mix_bf16` on `self.ihc_streams`, writing mixed `[n_toks, H]` into
    /// `self.residual` and `[n_toks, S]` FP32 post gates into `self.ihc_post`.
    pub(super) fn run_ihc_pre_mix<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        hc: &GenericIhcWeights<B>,
        n_toks: usize,
        rms_eps: f32,
    ) -> Result<()> {
        let ResidualSpec::Ihc {
            streams,
            eps: hc_eps,
            magnitude: hc_mag,
        } = self.spec.residual
        else {
            unreachable!("validated Ihc residual");
        };
        let mut a = KernelArgs::new();
        a.buf(&self.ihc_streams)
            .buf(&hc.fn_w)
            .buf(&hc.base)
            .buf(&hc.scale)
            .buf(&self.residual)
            .buf(&self.ihc_post)
            .u32(n_toks as u32)
            .u32(streams as u32)
            .u32(self.spec.hidden as u32)
            .f32(rms_eps)
            .f32(hc_eps)
            .f32(hc_mag);
        driver.launch_kernel(
            KernelId::IhcPreMixBf16,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            0,
            &a,
        )
    }

    /// Runs `laminar_ihc_post_inject_bf16`, updating `self.ihc_streams` in-place with
    /// `self.normed` (when `from_normed` is `true`) or `self.sub_out` weighted by `self.ihc_post`.
    pub(super) fn run_ihc_post_inject<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        n_toks: usize,
        from_normed: bool,
    ) -> Result<()> {
        let ResidualSpec::Ihc { streams, .. } = self.spec.residual else {
            unreachable!("validated Ihc residual");
        };
        let block_out = if from_normed {
            &self.normed
        } else {
            &self.sub_out
        };
        let mut a = KernelArgs::new();
        a.buf(&self.ihc_streams)
            .buf(block_out)
            .buf(&self.ihc_post)
            .u32(n_toks as u32)
            .u32(streams as u32)
            .u32(self.spec.hidden as u32);
        driver.launch_kernel(
            KernelId::IhcPostInjectBf16,
            [streams as u32, n_toks as u32, 1],
            [256, 1, 1],
            0,
            &a,
        )
    }

    /// Runs fused `laminar_ihc_post_inject_pre_mix_bf16`, updating `self.ihc_streams` in-place
    /// with `self.normed` or `self.sub_out` weighted by `self.ihc_post`, and immediately writing
    /// the next sub-block's pre-mixed `[n_toks, H]` into `self.residual` and next post-gates into
    /// `self.ihc_post_alt` (then swapping `ihc_post <-> ihc_post_alt` for zero pointer aliasing).
    pub(super) fn run_ihc_post_inject_pre_mix<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        next_target: IhcPreMixTarget,
        n_toks: usize,
        from_normed: bool,
        rms_eps: f32,
    ) -> Result<()> {
        let ResidualSpec::Ihc {
            streams,
            eps: hc_eps,
            magnitude: hc_mag,
        } = self.spec.residual
        else {
            unreachable!("validated Ihc residual");
        };
        let hc = match next_target {
            IhcPreMixTarget::LayerAttn(l) => self.layers[l]
                .attn_ihc
                .as_ref()
                .context("fused iHC target missing attn_ihc")?,
            IhcPreMixTarget::LayerFfn(l) => self.layers[l]
                .ffn_ihc
                .as_ref()
                .context("fused iHC target missing ffn_ihc")?,
            IhcPreMixTarget::Head => self
                .hc_head
                .as_ref()
                .context("fused iHC target missing hc_head")?,
        };
        let block_out = if from_normed {
            &self.normed
        } else {
            &self.sub_out
        };
        let mut a = KernelArgs::new();
        a.buf(&self.ihc_streams)
            .buf(block_out)
            .buf(&self.ihc_post)
            .buf(&hc.fn_w)
            .buf(&hc.base)
            .buf(&hc.scale)
            .buf(&self.residual)
            .buf(&self.ihc_post_alt)
            .u32(n_toks as u32)
            .u32(streams as u32)
            .u32(self.spec.hidden as u32)
            .f32(rms_eps)
            .f32(hc_eps)
            .f32(hc_mag);
        driver.launch_kernel(
            KernelId::IhcPostInjectPreMixBf16,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            0,
            &a,
        )?;
        std::mem::swap(&mut self.ihc_post, &mut self.ihc_post_alt);
        Ok(())
    }

    /// Collapses `self.ihc_streams` into `self.residual` via `hc_head` using `laminar_ihc_pre_mix_bf16`.
    pub(super) fn run_ihc_head<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        n_toks: usize,
    ) -> Result<()> {
        let head = self
            .hc_head
            .as_ref()
            .context("iHC tail stage missing hc_head weights")?;
        self.run_ihc_pre_mix(driver, head, n_toks, self.spec.final_norm.eps)
    }

    /// Executes one `MixerSpec::Mla` layer (Gated SWA MLA or Sparse Indexed MLA with 4× compressed
    /// gated key pooler) using canonical Laminar GPU kernels.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "orchestrates absorbed Gated MLA + 4x compressed indexer across all active slot slices via canonical GPU kernels"
    )]
    pub(super) fn run_mla_mixer<D: DeviceDriver<Buf = B>>(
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
            PosEncSpec::Rope { theta, .. } | PosEncSpec::MRope { theta, .. } => theta,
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
            let KvSlotSlice {
                slot,
                pos0,
                global_base,
                ..
            } = kv_slices.as_slice()[0];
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
                }
                let first_g = pos0 / kpool;
                let total_g = kv_len / kpool;
                {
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
                    if total_g > first_g {
                        let n_new_g = total_g - first_g;
                        let GenericMixerWeights::Mla(ref mla) = self.layers[local_l].mixer else {
                            unreachable!();
                        };
                        let idx_w = mla.indexer.as_ref().expect("indexer present");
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
                        self.dsa_idx_weights_f32 =
                            driver.alloc_zeros(need_wf32.next_power_of_two())?;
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
                                let last =
                                    &indices[(rows_per_slice - 1) * topk..rows_per_slice * topk];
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
            return Ok(());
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

    /// Executes a `Hy4.1-flash` LatentMoE (`ClippedSwiGlu` / `SwiGlu` with 3D stacked symmetric
    /// INT4-G128 or BF16 experts + optional SwiGLU shared expert) using canonical GPU kernels.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Hy4.1 grouped router, latent projections, 3D INT4-G128 MoE kernels, and SwiGLU shared expert"
    )]
    pub(super) fn run_hy41_moe_ffn<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        ffn_spec: &FfnSpec,
        n_toks: usize,
        lctx: LinearCtx,
    ) -> Result<()> {
        let FfnSpec::Moe {
            num_experts,
            top_k,
            expert_intermediate_size,
            shared_experts,
            shared_intermediate_size,
            latent_dim,
            activation,
            router,
            route_scale,
            norm_topk_prob,
        } = *ffn_spec
        else {
            unreachable!("validated Moe ffn");
        };
        let swiglu_limit = match activation {
            MoeActivation::ClippedSwiGlu { limit } => limit,
            MoeActivation::SwiGlu => 0.0,
            other => bail!("run_hy41_moe_ffn unexpected activation {other:?}"),
        };
        let h = self.spec.hidden;
        let Some(GenericFfnWeights::Moe(ref mw)) = self.layers[local_l].ffn else {
            unreachable!("validated Moe weights");
        };

        // 1. Router logits -> FP32 `[n_toks, num_experts]`.
        match &mw.router_w {
            LinearWeight::Bf16 { w, .. } => {
                let mut rg = KernelArgs::new();
                rg.buf(&self.normed)
                    .buf(w)
                    .buf(&self.moe_router_logits)
                    .u32(n_toks as u32)
                    .u32(num_experts as u32)
                    .u32(h as u32);
                driver.launch_kernel(
                    KernelId::MoeRouterGemmBf16F32,
                    [num_experts as u32, n_toks as u32, 1],
                    [32, 1, 1],
                    0,
                    &rg,
                )?;
            }
            other => {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    other,
                    BufSlice::full(&self.mlp_act),
                    n_toks,
                    false,
                    lctx,
                )?;
                let mut bf = vec![0u8; n_toks * num_experts * 2];
                driver.copy_dtoh(&self.mlp_act, 0, &mut bf)?;
                let mut f32_b = vec![0u8; n_toks * num_experts * 4];
                for i in 0..n_toks * num_experts {
                    write_f32_at(&mut f32_b, i, read_bf16_at(&bf, i));
                }
                driver.copy_htod(&f32_b, &mut self.moe_router_logits, 0)?;
            }
        }

        // 2. Grouped sigmoid+bias top-K selection.
        //    - Full GPU-resident runs (Axiom / 96GB+ VRAM): run warp/CTA-parallel GPU
        //      `laminar_moe_router_group_topk` with ZERO CPU-GPU sync!
        //    - Host-offloaded hybrid runs (32 GB RTX 5090): CPU needs `topk_ids` to partition
        //      VRAM SLRU hits vs AVX-512 CPU misses anyway, so run fast CPU top-K (~5 µs).
        let is_host_offloaded = matches!(
            (&mw.expert_up_slab, &mw.expert_down_slab),
            (
                StackedExpertWeights::Int4G128HostOffloaded { .. },
                StackedExpertWeights::Int4G128HostOffloaded { .. },
            )
        );
        let (scoring_mode, n_group, topk_group) = match router {
            RouterKind::SigmoidBias {
                n_group,
                topk_group,
            } => (1u32, n_group, topk_group),
            RouterKind::Softmax => (0u32, 1usize, 1usize),
            RouterKind::SqrtSoftplusBias => (2u32, 1usize, 1usize),
        };
        let mut id_b = Vec::new();
        let mut wt_b = Vec::new();
        let use_gpu_router = !is_host_offloaded
            && driver.has_kernel(KernelId::MoeRouterGroupTopk)
            && num_experts <= 512;
        // Concurrent Wave 1 (GPU-resident MoE): overlap `latent_down`, `shared_gate`, and
        // `shared_up` directly with `router_gemm` (all 4 read `normed` only, disjoint outputs ->
        // lifts small-N router + latent_down + shared_gate/up to ~552 GB/s in one wave!).
        let mut latent_down_launched = false;
        let mut shared_gate_up_launched = false;
        if use_gpu_router {
            if let (Some(_ld), Some(ldown)) = (latent_dim, mw.latent_down.as_ref()) {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    ldown,
                    BufSlice::full(&self.moe_latent_in),
                    n_toks,
                    false,
                    lctx,
                )?;
                latent_down_launched = true;
            }
            if shared_experts > 0
                && shared_intermediate_size > 0
                && let (Some(sg), Some(su), Some(_sd)) = (
                    mw.shared_gate.as_ref(),
                    mw.shared_up.as_ref(),
                    mw.shared_down.as_ref(),
                )
            {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    sg,
                    BufSlice::full(&self.mlp_gate_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    su,
                    BufSlice::full(&self.mlp_up_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                shared_gate_up_launched = true;
            }
        }
        if use_gpu_router {
            // Concurrent Wave 2: `router_topk` + `SwigluBf16(shared)` run concurrently!
            let has_bias = u32::from(mw.router_bias.byte_len() >= num_experts * 4);
            let mut ra = KernelArgs::new();
            ra.buf(&self.moe_router_logits)
                .buf(&mw.router_bias)
                .buf(&self.moe_topk_ids)
                .buf(&self.moe_topk_weights)
                .u32(n_toks as u32)
                .u32(num_experts as u32)
                .u32(top_k as u32)
                .u32(n_group.max(1) as u32)
                .u32(topk_group.clamp(1, n_group.max(1)) as u32)
                .u32(scoring_mode)
                .u32(has_bias)
                .u32(u32::from(norm_topk_prob))
                .f32(route_scale);
            driver.launch_kernel(
                KernelId::MoeRouterGroupTopk,
                [n_toks as u32, 1, 1],
                [256, 1, 1],
                0,
                &ra,
            )?;
            if shared_gate_up_launched {
                let n_elems = (n_toks * shared_intermediate_size) as u32;
                let mut sa = KernelArgs::new();
                sa.buf(&self.mlp_gate_buf)
                    .buf(&self.mlp_up_buf)
                    .buf(&self.mlp_act)
                    .u32(n_elems);
                driver.launch_kernel(
                    KernelId::SwigluBf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &sa,
                )?;
            }
        } else {
            let mut lg_bytes = vec![0u8; n_toks * num_experts * 4];
            driver.copy_dtoh(&self.moe_router_logits, 0, &mut lg_bytes)?;
            let zero_bias;
            let bias_bytes: &[u8] = if let Some(Some(cached)) = self.host_router_biases.get(local_l)
                && cached.len() >= num_experts * 4
            {
                cached.as_slice()
            } else {
                zero_bias = vec![0u8; num_experts * 4];
                &zero_bias
            };
            id_b.resize(n_toks * top_k * 4, 0u8);
            wt_b.resize(n_toks * top_k * 4, 0u8);
            hy41_router_group_topk_cpu(
                &lg_bytes,
                bias_bytes,
                &mut id_b,
                &mut wt_b,
                n_toks,
                num_experts,
                top_k,
                n_group,
                topk_group,
                route_scale,
                norm_topk_prob,
            );
            let hybrid_offload = self
                .hy41_expert_cache
                .as_ref()
                .is_some_and(Int4G128ExpertSlruCache::is_hybrid_cpu)
                && is_host_offloaded;
            if !hybrid_offload {
                driver.copy_htod(&id_b, &mut self.moe_topk_ids, 0)?;
                driver.copy_htod(&wt_b, &mut self.moe_topk_weights, 0)?;
            }
        }

        // 3. Optional latent `pre_expert_proj`: `[n_toks, H] -> [n_toks, latent_dim]`.
        let Some(GenericFfnWeights::Moe(ref mw)) = self.layers[local_l].ffn else {
            unreachable!();
        };
        let exp_in_dim = if let (Some(ld), Some(ldown)) = (latent_dim, mw.latent_down.as_ref()) {
            if !latent_down_launched {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    ldown,
                    BufSlice::full(&self.moe_latent_in),
                    n_toks,
                    false,
                    lctx,
                )?;
            }
            ld
        } else {
            h
        };

        // 4. Routed 3D stacked INT4-G128 experts via canonical GPU kernels (either full VRAM slab
        //    or hybrid GPU SLRU + concurrent 16-core AVX-512 CPU cold-miss engine)!
        let mut shared_launched = false;
        if is_host_offloaded {
            let mut cache = self
                .hy41_expert_cache
                .take()
                .context("host-offloaded INT4-G128 MoE layer missing GPU SLRU expert cache")?;
            let step_res = (|| -> Result<()> {
                let Some(GenericFfnWeights::Moe(ref mw)) = self.layers[local_l].ffn else {
                    unreachable!();
                };
                let (
                    StackedExpertWeights::Int4G128HostOffloaded {
                        w_packed: gu_packed_host,
                        scales: gu_scales_host,
                        ..
                    },
                    StackedExpertWeights::Int4G128HostOffloaded {
                        w_packed: dn_packed_host,
                        scales: dn_scales_host,
                        ..
                    },
                ) = (&mw.expert_up_slab, &mw.expert_down_slab)
                else {
                    unreachable!();
                };
                let cap_slots = cache.cap_slots() as u32;

                if cache.is_hybrid_cpu() {
                    let plan = cache.plan_hybrid_step(local_l, &id_b, &wt_b, n_toks, top_k)?;

                    // Download `exp_in` (`3 KiB` at decode) before firing GPU hits so CPU can
                    // evaluate cold misses concurrently while GPU runs hits + shared expert!
                    let mut h_exp_in = Vec::new();
                    if !plan.cpu_misses.is_empty() {
                        h_exp_in.resize(n_toks * exp_in_dim * 2, 0u8);
                        let exp_in_buf = if latent_dim.is_some() {
                            &self.moe_latent_in
                        } else {
                            &self.normed
                        };
                        driver.copy_dtoh(exp_in_buf, 0, &mut h_exp_in)?;
                    }

                    // Launch GPU VRAM hits asynchronously.
                    if plan.has_gpu_hits {
                        driver.copy_htod(&plan.gpu_topk_ids_le, &mut self.moe_topk_ids, 0)?;
                        driver.copy_htod(
                            &plan.gpu_topk_weights_le,
                            &mut self.moe_topk_weights,
                            0,
                        )?;
                        let exp_in_buf = if latent_dim.is_some() {
                            &self.moe_latent_in
                        } else {
                            &self.normed
                        };
                        let exp_out_buf = if latent_dim.is_some() {
                            &self.moe_latent_out
                        } else {
                            &self.sub_out
                        };
                        let mut gu_args = KernelArgs::new();
                        gu_args
                            .buf(exp_in_buf)
                            .buf(cache.gu_packed())
                            .buf(cache.gu_scales())
                            .buf(&self.moe_topk_ids)
                            .buf(&self.moe_expert_hidden)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(cap_slots)
                            .f32(swiglu_limit);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128GateUpSwigluBf16,
                            [
                                (expert_intermediate_size as u32).div_ceil(4),
                                top_k as u32,
                                n_toks as u32,
                            ],
                            [128, 1, 1],
                            0,
                            &gu_args,
                        )?;

                        let mut dn_args = KernelArgs::new();
                        dn_args
                            .buf(&self.moe_expert_hidden)
                            .buf(cache.dn_packed())
                            .buf(cache.dn_scales())
                            .buf(&self.moe_topk_ids)
                            .buf(&self.moe_topk_weights)
                            .buf(exp_out_buf)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(cap_slots);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128DownCombineBf16,
                            [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                            [128, 1, 1],
                            0,
                            &dn_args,
                        )?;
                    }

                    // Overlap SwiGLU shared expert on GPU while CPU AVX-512 computes cold misses!
                    if shared_experts > 0
                        && shared_intermediate_size > 0
                        && let (Some(su), Some(sd)) =
                            (mw.shared_up.as_ref(), mw.shared_down.as_ref())
                    {
                        if let Some(sg) = mw.shared_gate.as_ref() {
                            let _ = driver.linear(
                                BufSlice::full(&self.normed),
                                sg,
                                BufSlice::full(&self.mlp_gate_buf),
                                n_toks,
                                false,
                                lctx,
                            )?;
                            let _ = driver.linear(
                                BufSlice::full(&self.normed),
                                su,
                                BufSlice::full(&self.mlp_up_buf),
                                n_toks,
                                false,
                                lctx,
                            )?;
                            let n_elems = (n_toks * shared_intermediate_size) as u32;
                            let mut sa = KernelArgs::new();
                            sa.buf(&self.mlp_gate_buf)
                                .buf(&self.mlp_up_buf)
                                .buf(&self.mlp_act)
                                .u32(n_elems);
                            driver.launch_kernel(
                                KernelId::SwigluBf16,
                                [n_elems.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                &sa,
                            )?;
                        } else {
                            let _ = driver.linear(
                                BufSlice::full(&self.normed),
                                su,
                                BufSlice::full(&self.mlp_act),
                                n_toks,
                                false,
                                lctx,
                            )?;
                            let n_elems = (n_toks * shared_intermediate_size) as u32;
                            let mut ra = KernelArgs::new();
                            ra.buf(&self.mlp_act).u32(n_elems);
                            driver.launch_kernel(
                                KernelId::Relu2Bf16,
                                [n_elems.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                &ra,
                            )?;
                        }
                        let _ = driver.linear(
                            BufSlice::full(&self.mlp_act),
                            sd,
                            BufSlice::full(&self.moe_shared_out),
                            n_toks,
                            false,
                            lctx,
                        )?;
                        shared_launched = true;
                    }

                    // Run cold misses on 16-core AVX-512 CPU pool in parallel with GPU!
                    if !plan.cpu_misses.is_empty() {
                        let mut h_cpu_out = vec![0u8; n_toks * exp_in_dim * 2];
                        cache.eval_cpu_misses(
                            &h_exp_in,
                            gu_packed_host.as_bytes(),
                            gu_scales_host,
                            dn_packed_host.as_bytes(),
                            dn_scales_host,
                            &plan.cpu_misses,
                            &mut h_cpu_out,
                            n_toks,
                            exp_in_dim,
                            expert_intermediate_size,
                            swiglu_limit,
                        );
                        if plan.has_gpu_hits {
                            driver.copy_htod(&h_cpu_out, &mut self.k_buf, 0)?;
                            let exp_out_buf = if latent_dim.is_some() {
                                &self.moe_latent_out
                            } else {
                                &self.sub_out
                            };
                            launch_add_inplace(
                                driver,
                                BufSlice::full(exp_out_buf),
                                BufSlice::full(&self.k_buf),
                                n_toks * exp_in_dim,
                            )?;
                        } else if latent_dim.is_some() {
                            driver.copy_htod(&h_cpu_out, &mut self.moe_latent_out, 0)?;
                        } else {
                            driver.copy_htod(&h_cpu_out, &mut self.sub_out, 0)?;
                        }
                    }

                    // Promote bounded recurring hot experts into GPU SLRU cache.
                    cache.promote_experts(
                        driver,
                        local_l,
                        gu_packed_host.as_bytes(),
                        gu_scales_host,
                        dn_packed_host.as_bytes(),
                        dn_scales_host,
                        &plan.promote_after,
                        plan.pin_tick,
                    )?;
                } else {
                    cache.prepare_step_gpu_only(
                        driver,
                        local_l,
                        gu_packed_host.as_bytes(),
                        gu_scales_host,
                        dn_packed_host.as_bytes(),
                        dn_scales_host,
                        &mut id_b,
                        n_toks,
                        top_k,
                    )?;
                    driver.copy_htod(&id_b, &mut self.moe_topk_ids, 0)?;

                    let exp_in_buf = if latent_dim.is_some() {
                        &self.moe_latent_in
                    } else {
                        &self.normed
                    };
                    let exp_out_buf = if latent_dim.is_some() {
                        &self.moe_latent_out
                    } else {
                        &self.sub_out
                    };

                    let mut gu_args = KernelArgs::new();
                    gu_args
                        .buf(exp_in_buf)
                        .buf(cache.gu_packed())
                        .buf(cache.gu_scales())
                        .buf(&self.moe_topk_ids)
                        .buf(&self.moe_expert_hidden)
                        .u32(n_toks as u32)
                        .u32(top_k as u32)
                        .u32(exp_in_dim as u32)
                        .u32(expert_intermediate_size as u32)
                        .u32(cap_slots)
                        .f32(swiglu_limit);
                    driver.launch_kernel(
                        KernelId::MoeInt4G128GateUpSwigluBf16,
                        [
                            (expert_intermediate_size as u32).div_ceil(4),
                            top_k as u32,
                            n_toks as u32,
                        ],
                        [128, 1, 1],
                        0,
                        &gu_args,
                    )?;

                    let mut dn_args = KernelArgs::new();
                    dn_args
                        .buf(&self.moe_expert_hidden)
                        .buf(cache.dn_packed())
                        .buf(cache.dn_scales())
                        .buf(&self.moe_topk_ids)
                        .buf(&self.moe_topk_weights)
                        .buf(exp_out_buf)
                        .u32(n_toks as u32)
                        .u32(top_k as u32)
                        .u32(exp_in_dim as u32)
                        .u32(expert_intermediate_size as u32)
                        .u32(cap_slots);
                    driver.launch_kernel(
                        KernelId::MoeInt4G128DownCombineBf16,
                        [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                        [128, 1, 1],
                        0,
                        &dn_args,
                    )?;
                }
                Ok(())
            })();
            self.hy41_expert_cache = Some(cache);
            step_res?;
        } else {
            let exp_in_buf = if latent_dim.is_some() {
                &self.moe_latent_in
            } else {
                &self.normed
            };
            let exp_out_buf = if latent_dim.is_some() {
                &self.moe_latent_out
            } else {
                &self.sub_out
            };
            match (&mw.expert_up_slab, &mw.expert_down_slab) {
                (
                    StackedExpertWeights::Int4G128 {
                        w_packed: gu_p,
                        scales: gu_s,
                        ..
                    },
                    StackedExpertWeights::Int4G128 {
                        w_packed: dn_p,
                        scales: dn_s,
                        ..
                    },
                ) => {
                    let use_csr = n_toks >= 2
                        && num_experts <= 512
                        && driver.has_kernel(KernelId::MoeCsrGroupU32)
                        && driver.has_kernel(KernelId::MoeInt4G128GateUpSwigluCsrBf16)
                        && driver.has_kernel(KernelId::MoeInt4G128DownCsrBf16)
                        && driver.has_kernel(KernelId::MoeWeightedCombineBf16)
                        && n_toks * top_k * exp_in_dim * 2 <= self.moe_down_out.byte_len();
                    if use_csr {
                        let total_slots = (n_toks * top_k) as u32;
                        let max_unique = (n_toks * top_k).min(num_experts).max(1) as u32;
                        let mut cg = KernelArgs::new();
                        cg.buf(&self.moe_topk_ids)
                            .buf(&self.moe_csr_unique)
                            .buf(&self.moe_csr_offsets)
                            .buf(&self.moe_csr_sorted)
                            .buf(&self.moe_csr_num_unique)
                            .u32(total_slots)
                            .u32(num_experts as u32);
                        driver.launch_kernel(
                            KernelId::MoeCsrGroupU32,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            &cg,
                        )?;
                        // Concurrent Wave 3: overlap `shared_down` (`N=3072`) directly with the
                        // 1-TG `MoeCsrGroupU32` histogram so CSR grouping latency is 100% hidden!
                        if shared_gate_up_launched && let Some(sd) = mw.shared_down.as_ref() {
                            let _ = driver.linear(
                                BufSlice::full(&self.mlp_act),
                                sd,
                                BufSlice::full(&self.moe_shared_out),
                                n_toks,
                                false,
                                lctx,
                            )?;
                            shared_launched = true;
                        }

                        let mut gu_args = KernelArgs::new();
                        gu_args
                            .buf(exp_in_buf)
                            .buf(gu_p)
                            .buf(gu_s)
                            .buf(&self.moe_csr_unique)
                            .buf(&self.moe_csr_offsets)
                            .buf(&self.moe_csr_sorted)
                            .buf(&self.moe_csr_num_unique)
                            .buf(&self.moe_expert_hidden)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(num_experts as u32)
                            .f32(swiglu_limit);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128GateUpSwigluCsrBf16,
                            [(expert_intermediate_size as u32).div_ceil(4), max_unique, 1],
                            [128, 1, 1],
                            0,
                            &gu_args,
                        )?;

                        let mut dn_args = KernelArgs::new();
                        dn_args
                            .buf(&self.moe_expert_hidden)
                            .buf(dn_p)
                            .buf(dn_s)
                            .buf(&self.moe_csr_unique)
                            .buf(&self.moe_csr_offsets)
                            .buf(&self.moe_csr_sorted)
                            .buf(&self.moe_csr_num_unique)
                            .buf(&self.moe_down_out)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(num_experts as u32);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128DownCsrBf16,
                            [(exp_in_dim as u32).div_ceil(4), max_unique, 1],
                            [128, 1, 1],
                            0,
                            &dn_args,
                        )?;

                        let mut wc_args = KernelArgs::new();
                        wc_args
                            .buf(&self.moe_down_out)
                            .buf(&self.moe_topk_ids)
                            .buf(&self.moe_topk_weights)
                            .buf(exp_out_buf)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(num_experts as u32);
                        driver.launch_kernel(
                            KernelId::MoeWeightedCombineBf16,
                            [(exp_in_dim as u32).div_ceil(256), n_toks as u32, 1],
                            [256, 1, 1],
                            0,
                            &wc_args,
                        )?;
                    } else {
                        let mut gu_args = KernelArgs::new();
                        gu_args
                            .buf(exp_in_buf)
                            .buf(gu_p)
                            .buf(gu_s)
                            .buf(&self.moe_topk_ids)
                            .buf(&self.moe_expert_hidden)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(num_experts as u32)
                            .f32(swiglu_limit);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128GateUpSwigluBf16,
                            [
                                (expert_intermediate_size as u32).div_ceil(4),
                                top_k as u32,
                                n_toks as u32,
                            ],
                            [128, 1, 1],
                            0,
                            &gu_args,
                        )?;
                        // Overlap `shared_down` concurrently with `MoeGu` at M=1 too!
                        if shared_gate_up_launched && let Some(sd) = mw.shared_down.as_ref() {
                            let _ = driver.linear(
                                BufSlice::full(&self.mlp_act),
                                sd,
                                BufSlice::full(&self.moe_shared_out),
                                n_toks,
                                false,
                                lctx,
                            )?;
                            shared_launched = true;
                        }

                        let mut dn_args = KernelArgs::new();
                        dn_args
                            .buf(&self.moe_expert_hidden)
                            .buf(dn_p)
                            .buf(dn_s)
                            .buf(&self.moe_topk_ids)
                            .buf(&self.moe_topk_weights)
                            .buf(exp_out_buf)
                            .u32(n_toks as u32)
                            .u32(top_k as u32)
                            .u32(exp_in_dim as u32)
                            .u32(expert_intermediate_size as u32)
                            .u32(num_experts as u32);
                        driver.launch_kernel(
                            KernelId::MoeInt4G128DownCombineBf16,
                            [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                            [128, 1, 1],
                            0,
                            &dn_args,
                        )?;
                    }
                }
                _ => bail!(
                    "{} Hy4.1 MoE requires 3D Int4G128 expert slabs on GPU",
                    driver.caps().backend_name
                ),
            }
        }

        // 5. Optional latent `post_expert_proj`: `[n_toks, latent_dim] -> [n_toks, H]`.
        let Some(GenericFfnWeights::Moe(ref mw)) = self.layers[local_l].ffn else {
            unreachable!();
        };
        if let Some(lup) = mw.latent_up.as_ref() {
            let _ = driver.linear(
                BufSlice::full(&self.moe_latent_out),
                lup,
                BufSlice::full(&self.sub_out),
                n_toks,
                false,
                lctx,
            )?;
        }

        // 6. Optional SwiGLU shared experts: `sub_out += shared_down(silu(shared_gate(x)) * shared_up(x))`.
        if shared_launched {
            launch_add_inplace(
                driver,
                BufSlice::full(&self.sub_out),
                BufSlice::full(&self.moe_shared_out),
                n_toks * h,
            )?;
        } else if shared_experts > 0
            && shared_intermediate_size > 0
            && let (Some(su), Some(sd)) = (mw.shared_up.as_ref(), mw.shared_down.as_ref())
        {
            if let Some(sg) = mw.shared_gate.as_ref() {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    sg,
                    BufSlice::full(&self.mlp_gate_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    su,
                    BufSlice::full(&self.mlp_up_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                let n_elems = (n_toks * shared_intermediate_size) as u32;
                let mut sa = KernelArgs::new();
                sa.buf(&self.mlp_gate_buf)
                    .buf(&self.mlp_up_buf)
                    .buf(&self.mlp_act)
                    .u32(n_elems);
                driver.launch_kernel(
                    KernelId::SwigluBf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &sa,
                )?;
            } else {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    su,
                    BufSlice::full(&self.mlp_act),
                    n_toks,
                    false,
                    lctx,
                )?;
                let n_elems = (n_toks * shared_intermediate_size) as u32;
                let mut ra = KernelArgs::new();
                ra.buf(&self.mlp_act).u32(n_elems);
                driver.launch_kernel(
                    KernelId::Relu2Bf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &ra,
                )?;
            }
            let _ = driver.linear(
                BufSlice::full(&self.mlp_act),
                sd,
                BufSlice::full(&self.moe_shared_out),
                n_toks,
                false,
                lctx,
            )?;
            launch_add_inplace(
                driver,
                BufSlice::full(&self.sub_out),
                BufSlice::full(&self.moe_shared_out),
                n_toks * h,
            )?;
        }

        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::collections::HashSet;

    use half::bf16;
    use siphon_kernels::CanonicalBundleSpec;

    use super::super::hy41_cpu::{
        apply_interleaved_rope_f32_token, compressed_indexer_group_score_f32_cpu,
        select_compressed_topk_indices,
    };
    use crate::{
        dosa_indexer::{
            DosaIndexerConfig, DosaIndexerMode, make_zipf_peaked_indexer_fixture,
            metal::{MetalDosaIndexerKernels, MetalDosaScratch},
            topk_recall,
        },
        metal::device::MetalDevice,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QRopeParams {
        n_queries: u32,
        n_heads: u32,
        head_dim: u32,
        rope_offset: u32,
        rope_dim: u32,
        pos0: u32,
        rope_theta: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GroupScoreParams {
        n_queries: u32,
        n_groups: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SelectTopkParams {
        n_queries: u32,
        n_groups: u32,
        pos0: u32,
        kpool: u32,
        index_topk: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ExpandGroupsParams {
        n_queries: u32,
        n_sel_groups: u32,
        pos0: u32,
        kpool: u32,
        index_topk: u32,
    }

    fn alloc_with_bytes(dev: &MetalDevice, data: &[u8]) -> crate::metal::device::MetalBuffer {
        let mut buf = dev.alloc_buffer(data.len().max(16)).expect("alloc buf");
        buf.as_bytes_mut()[..data.len()].copy_from_slice(data);
        buf
    }

    fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn bytes_to_i32_vec(b: &[u8]) -> Vec<i32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "comprehensive GPU vs CPU parity test across edge cases and ctx=4096"
    )]
    fn hy41_gpu_exact_compressed_indexer_matches_cpu_bit_for_bit() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let spec = CanonicalBundleSpec {
            include_frontier_ops: true,
            ..CanonicalBundleSpec::default()
        };
        let src =
            siphon_kernels::emit_canonical_decoder_metal_source(&spec).expect("emit canonical MSL");
        let lib = dev.compile_source(&src).expect("compile canonical MSL");
        let p_q_rope = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_q_rope_f32")
            .expect("q_rope pipeline");
        let p_score = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_group_score_f32")
            .expect("group_score pipeline");
        let p_select = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_select_topk_i32")
            .expect("select_topk pipeline");

        // 1. Edge cases for `laminar_compressed_indexer_select_topk_i32`:
        //    - avail <= budget (pos0=18, kpool=4, index_topk=24 -> prior_group_budget=5, avail=4..=5)
        //    - avail > budget with explicit boundary tie cluster & -0.0 / +0.0
        //    - full Hy4.1 ctx=4096, kpool=4, index_topk=2048 (n_groups=1024, prior_group_budget=511)
        let mut s_le = vec![0.0_f32; 4 * 16];
        for (i, v) in s_le.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() * 3.0;
        }
        s_le[0] = 2.5;
        s_le[1] = 2.5;

        let mut s_ties = vec![0.0_f32; 4 * 128];
        for (i, v) in s_ties.iter_mut().enumerate() {
            *v = ((i as f32) * 0.19).cos() * 4.0;
        }
        for g in [2usize, 5, 9, 14, 19, 24, 31, 40] {
            s_ties[128 + g] = 3.75_f32;
        }
        for g in 0..128 {
            s_ties[2 * 128 + g] = if g % 2 == 0 { 0.0_f32 } else { -0.0_f32 };
        }
        for g in 0..128 {
            s_ties[3 * 128 + g] = 1.0_f32;
        }

        let mut s_4096 = vec![0.0_f32; 4 * 1024];
        for (i, v) in s_4096.iter_mut().enumerate() {
            *v = ((i as f32) * 0.0131).sin() * 10.0 + ((i % 17) as f32) * 0.25;
        }
        // Inject boundary ties at ctx=4096
        for g in (100..130).step_by(3) {
            s_4096[1024 + g] = 7.5_f32;
        }

        for (label, nq, ng, pos0, kpool, topk, scores) in [
            (
                "avail_le_budget",
                4usize,
                16usize,
                18usize,
                4usize,
                24usize,
                &s_le,
            ),
            ("avail_gt_budget_ties", 4, 128, 320, 4, 24, &s_ties),
            ("hy41_ctx4096_topk2048", 4, 1024, 4092, 4, 2048, &s_4096),
        ] {
            let d_scores = alloc_with_bytes(&dev, &f32_slice_to_bytes(scores));
            let d_out = dev.alloc_buffer(nq * topk * 4).expect("out buf");
            let params = SelectTopkParams {
                n_queries: nq as u32,
                n_groups: ng as u32,
                pos0: pos0 as u32,
                kpool: kpool as u32,
                index_topk: topk as u32,
            };
            let mut cmd = dev.begin_cmd().expect("begin cmd");
            cmd.dispatch(
                &p_select,
                (nq as u32, 1, 1),
                (256, 1, 1),
                &[(&d_scores, 0), (&d_out, 0)],
                Some(&params),
            );
            cmd.commit_and_wait().expect("commit");
            let gpu_idx = bytes_to_i32_vec(&d_out.as_bytes()[..nq * topk * 4]);

            let mut cpu_idx = vec![-1i32; nq * topk];
            for q in 0..nq {
                select_compressed_topk_indices(
                    &scores[q * ng..(q + 1) * ng],
                    pos0 + q,
                    kpool,
                    topk,
                    &mut cpu_idx[q * topk..(q + 1) * topk],
                );
            }
            assert_eq!(
                gpu_idx, cpu_idx,
                "GPU select_topk_i32 must match CPU select_compressed_topk_indices bit-for-bit ({label})"
            );
        }

        // 2. End-to-end GPU pipeline (`q_rope -> group_score -> select_topk`) vs CPU at ctx=4096.
        let (nq, ng, ih, id, kpool, topk, pos0) = (
            4usize, 1024usize, 16usize, 128usize, 4usize, 2048usize, 4092usize,
        );
        let (rope_off, rope_dim, theta) = (64usize, 64usize, 1_000_000.0_f64);
        let scale = (ih as f32).powf(-0.5) * (id as f32).powf(-0.5);

        let mut q_bf16_bytes = Vec::with_capacity(nq * ih * id * 2);
        for i in 0..(nq * ih * id) {
            let v = ((i as f32) * 0.0173).sin() * 1.5;
            q_bf16_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        let mut w_bf16_bytes = Vec::with_capacity(nq * ih * 2);
        for i in 0..(nq * ih) {
            let v = 0.2 + ((i as f32) * 0.29).cos().abs();
            w_bf16_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        let k_grp: Vec<f32> = (0..(ng * id))
            .map(|i| ((i as f32) * 0.0117).cos() * 1.2)
            .collect();
        let k_grp_bytes = f32_slice_to_bytes(&k_grp);

        let d_q_in = alloc_with_bytes(&dev, &q_bf16_bytes);
        let d_w_in = alloc_with_bytes(&dev, &w_bf16_bytes);
        let d_k_grp = alloc_with_bytes(&dev, &k_grp_bytes);
        let d_q_f32 = dev.alloc_buffer(nq * ih * id * 4).expect("q_f32");
        let d_w_f32 = dev.alloc_buffer(nq * ih * 4).expect("w_f32");
        let d_scores = dev.alloc_buffer(nq * ng * 4).expect("scores");
        let d_topk = dev.alloc_buffer(nq * topk * 4).expect("topk");

        let qr_p = QRopeParams {
            n_queries: nq as u32,
            n_heads: ih as u32,
            head_dim: id as u32,
            rope_offset: rope_off as u32,
            rope_dim: rope_dim as u32,
            pos0: pos0 as u32,
            rope_theta: theta as f32,
        };
        let sc_p = GroupScoreParams {
            n_queries: nq as u32,
            n_groups: ng as u32,
            n_heads: ih as u32,
            head_dim: id as u32,
            scale,
        };
        let tk_p = SelectTopkParams {
            n_queries: nq as u32,
            n_groups: ng as u32,
            pos0: pos0 as u32,
            kpool: kpool as u32,
            index_topk: topk as u32,
        };

        let mut cmd = dev.begin_cmd().expect("cmd");
        cmd.dispatch(
            &p_q_rope,
            (ih as u32, nq as u32, 1),
            (128, 1, 1),
            &[(&d_q_in, 0), (&d_w_in, 0), (&d_q_f32, 0), (&d_w_f32, 0)],
            Some(&qr_p),
        );
        cmd.memory_barrier();
        cmd.dispatch(
            &p_score,
            (ng as u32, nq as u32, 1),
            (128, 1, 1),
            &[(&d_q_f32, 0), (&d_k_grp, 0), (&d_w_f32, 0), (&d_scores, 0)],
            Some(&sc_p),
        );
        cmd.memory_barrier();
        cmd.dispatch(
            &p_select,
            (nq as u32, 1, 1),
            (256, 1, 1),
            &[(&d_scores, 0), (&d_topk, 0)],
            Some(&tk_p),
        );
        cmd.commit_and_wait().expect("commit");

        let gpu_q_bytes = &d_q_f32.as_bytes()[..nq * ih * id * 4];
        let gpu_w_bytes = &d_w_f32.as_bytes()[..nq * ih * 4];
        let gpu_scores_bytes = &d_scores.as_bytes()[..nq * ng * 4];
        let gpu_topk_bytes = &d_topk.as_bytes()[..nq * topk * 4];

        let mut cpu_q_bytes = vec![0u8; nq * ih * id * 4];
        let mut cpu_w_bytes = vec![0u8; nq * ih * 4];
        for r in 0..nq {
            for j in 0..(ih * id) {
                let idx = r * ih * id + j;
                let v = bf16::from_le_bytes([q_bf16_bytes[idx * 2], q_bf16_bytes[idx * 2 + 1]])
                    .to_f32();
                cpu_q_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            apply_interleaved_rope_f32_token(
                &mut cpu_q_bytes[r * ih * id * 4..(r + 1) * ih * id * 4],
                ih,
                id,
                rope_off,
                rope_dim,
                theta,
                pos0 + r,
            );
            for h in 0..ih {
                let idx = r * ih + h;
                let v = bf16::from_le_bytes([w_bf16_bytes[idx * 2], w_bf16_bytes[idx * 2 + 1]])
                    .to_f32();
                cpu_w_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(gpu_w_bytes, cpu_w_bytes, "w_f32 must match CPU bit-for-bit");
        let max_q_err = bytes_to_f32_vec(gpu_q_bytes)
            .iter()
            .zip(bytes_to_f32_vec(&cpu_q_bytes))
            .map(|(&a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_q_err < 5e-4, "q_rope max_abs_err={max_q_err}");

        let mut cpu_scores_bytes = vec![0u8; nq * ng * 4];
        compressed_indexer_group_score_f32_cpu(
            &cpu_q_bytes,
            &k_grp_bytes,
            &cpu_w_bytes,
            &mut cpu_scores_bytes,
            nq,
            ng,
            ih,
            id,
            scale,
        );
        let max_sc_err = bytes_to_f32_vec(gpu_scores_bytes)
            .iter()
            .zip(bytes_to_f32_vec(&cpu_scores_bytes))
            .map(|(&a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_sc_err < 5e-3, "group_score max_abs_err={max_sc_err}");

        let gpu_topk = bytes_to_i32_vec(gpu_topk_bytes);
        let cpu_scores = bytes_to_f32_vec(&cpu_scores_bytes);
        let mut cpu_topk = vec![-1i32; nq * topk];
        for r in 0..nq {
            select_compressed_topk_indices(
                &cpu_scores[r * ng..(r + 1) * ng],
                pos0 + r,
                kpool,
                topk,
                &mut cpu_topk[r * topk..(r + 1) * topk],
            );
        }
        let rec = topk_recall(&cpu_topk, &gpu_topk, nq, topk);
        assert!(
            rec >= 0.995,
            "end-to-end GPU exact indexer recall vs CPU {rec:.5} must be >= 0.995"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Metal GPU DoSA++ recall & causality test at ctx=16k and ctx=32k"
    )]
    fn hy41_gpu_dosa_compressed_4x_16head_recall_exceeds_98_pct() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let spec = CanonicalBundleSpec {
            include_frontier_ops: true,
            ..CanonicalBundleSpec::default()
        };
        let src =
            siphon_kernels::emit_canonical_decoder_metal_source(&spec).expect("emit canonical MSL");
        let lib = dev.compile_source(&src).expect("compile canonical MSL");
        let p_score = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_group_score_f32")
            .expect("group_score");
        let p_select = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_select_topk_i32")
            .expect("select_topk");
        let p_expand = dev
            .create_pipeline(&lib, "laminar_compressed_indexer_expand_groups_i32")
            .expect("expand_groups");

        let dosa_kernels = MetalDosaIndexerKernels::compile(&dev).expect("compile DoSA++ MSL");
        let mut dosa_scratch = MetalDosaScratch::empty(&dev).expect("empty scratch");

        // Hy4.1 4x compressed 16-head shapes:
        //   - ctx = 16384 -> n_groups = 4096 (2x shortlist compression with M_cand = 2048)
        //   - ctx = 32768 -> n_groups = 8192 (4x shortlist compression with M_cand = 2048)
        let (seq_len, n_heads, head_dim, kpool, index_topk) =
            (64usize, 16usize, 128usize, 4usize, 2048usize);
        let prior_budget = index_topk - kpool;
        let prior_group_budget = prior_budget / kpool;
        let scale = (n_heads as f32).powf(-0.5) * (head_dim as f32).powf(-0.5);

        for (label, n_groups, seed) in [
            ("ctx16k_prod_4x", 4096usize, 4104u64),
            ("ctx32k_prod_4x", 8192usize, 4108u64),
        ] {
            let ctx_len = n_groups * kpool;
            let start_pos = ctx_len - seq_len;

            let (q, k_grp, weights) =
                make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, n_groups, seed);

            let d_q = alloc_with_bytes(&dev, &f32_slice_to_bytes(&q));
            let d_k = alloc_with_bytes(&dev, &f32_slice_to_bytes(&k_grp));
            let d_w = alloc_with_bytes(&dev, &f32_slice_to_bytes(&weights));
            let d_exact_scores = dev.alloc_buffer(seq_len * n_groups * 4).expect("scores");
            let d_exact_topk = dev
                .alloc_buffer(seq_len * index_topk * 4)
                .expect("exact_topk");
            let d_dosa_grps = dev
                .alloc_buffer(seq_len * prior_group_budget * 4)
                .expect("dosa_grps");
            let d_dosa_topk = dev
                .alloc_buffer(seq_len * index_topk * 4)
                .expect("dosa_topk");

            // Run exact GPU compressed indexer as ground truth.
            let sc_p = GroupScoreParams {
                n_queries: seq_len as u32,
                n_groups: n_groups as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                scale,
            };
            let sel_p = SelectTopkParams {
                n_queries: seq_len as u32,
                n_groups: n_groups as u32,
                pos0: start_pos as u32,
                kpool: kpool as u32,
                index_topk: index_topk as u32,
            };
            let mut cmd = dev.begin_cmd().expect("cmd");
            cmd.dispatch(
                &p_score,
                (n_groups as u32, seq_len as u32, 1),
                (128, 1, 1),
                &[(&d_q, 0), (&d_k, 0), (&d_w, 0), (&d_exact_scores, 0)],
                Some(&sc_p),
            );
            cmd.memory_barrier();
            cmd.dispatch(
                &p_select,
                (seq_len as u32, 1, 1),
                (256, 1, 1),
                &[(&d_exact_scores, 0), (&d_exact_topk, 0)],
                Some(&sel_p),
            );
            cmd.commit_and_wait().expect("commit exact");

            let exact_topk = bytes_to_i32_vec(&d_exact_topk.as_bytes()[..seq_len * index_topk * 4]);

            // Run GPU DoSA++ with production default cand_mult = 4 (M_cand = 2048).
            let cfg = DosaIndexerConfig {
                mode: DosaIndexerMode::Force,
                cand_mult: 4,
                tile_g: 32,
                min_candidates: 2048,
                ..DosaIndexerConfig::default()
            };
            assert!(cfg.should_use(seq_len, n_groups, prior_group_budget));
            dosa_scratch
                .ensure(&dev, seq_len, head_dim, n_groups, prior_group_budget, &cfg)
                .expect("scratch ensure");

            let ex_p = ExpandGroupsParams {
                n_queries: seq_len as u32,
                n_sel_groups: prior_group_budget as u32,
                pos0: start_pos as u32,
                kpool: kpool as u32,
                index_topk: index_topk as u32,
            };
            let mut cmd = dev.begin_cmd().expect("cmd");
            dosa_kernels.dispatch_compressed_f32(
                &mut cmd,
                &dosa_scratch,
                (&d_q, 0),
                (&d_k, 0),
                (&d_w, 0),
                (&d_dosa_grps, 0),
                seq_len,
                n_heads,
                head_dim,
                n_groups,
                start_pos,
                kpool,
                prior_group_budget,
                scale,
                &cfg,
            );
            cmd.memory_barrier();
            cmd.dispatch(
                &p_expand,
                (seq_len as u32, 1, 1),
                (128, 1, 1),
                &[(&d_dosa_grps, 0), (&d_dosa_topk, 0)],
                Some(&ex_p),
            );
            cmd.commit_and_wait().expect("commit dosa");

            let dosa_topk = bytes_to_i32_vec(&d_dosa_topk.as_bytes()[..seq_len * index_topk * 4]);

            let recall = topk_recall(&exact_topk, &dosa_topk, seq_len, index_topk);
            assert!(
                recall > 0.98,
                "Hy4.1 GPU DoSA++ ({label}) recall {recall:.4} must exceed 0.98"
            );

            // Verify strict causality, zero duplicates, and exact own-group causal tail.
            for t in 0..seq_len {
                let pos = i32::try_from(start_pos + t).expect("pos fits i32");
                let row = &dosa_topk[t * index_topk..(t + 1) * index_topk];
                let ref_row = &exact_topk[t * index_topk..(t + 1) * index_topk];
                assert_eq!(
                    &row[prior_budget..],
                    &ref_row[prior_budget..],
                    "own-group causal tail mismatch at t={t} ({label})"
                );
                let mut seen = HashSet::with_capacity(index_topk);
                for &tok in row {
                    if tok >= 0 {
                        assert!(
                            tok <= pos,
                            "causality violation tok={tok} > pos={pos} at t={t}"
                        );
                        assert!(seen.insert(tok), "duplicate token {tok} at t={t} ({label})");
                    }
                }
            }
            eprintln!(
                "[hy41-dosa-metal-test] {label}: ctx={ctx_len} groups={n_groups} h={n_heads} recall={recall:.5}"
            );
        }
    }
}
