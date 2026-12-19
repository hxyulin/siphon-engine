//! DFlash-2 speculative decoding (context KV commit, 5-layer draft pass, candidate selector
//! lattice walk, and GPU target verification + top-k/top-p sampling).

use anyhow::{Result, bail};
use cudarc::driver::DevicePtr as _;
use siphon::{Dflash2StepResult, SamplingParams};

use crate::{
    gpu::KernelArgs,
    host_sampling::{sample_logits_host, splitmix64_f32, walk_selector_lattice_host},
};

use super::{
    MuseGlimmerCudaModel,
    launch::{
        launch_add_inplace, launch_bf16_gemm_small_n, launch_dflash_conv, launch_dflash_linear,
        launch_nvfp4_gate_up_swiglu, launch_nvfp4_qkv, launch_nvfp4_w4a4_gate_up_swiglu,
        launch_nvfp4_w4a4_linear, launch_quant_act_nvfp4, launch_rmsnorm, lcfg,
    },
    weights::DflashLinear,
};

impl MuseGlimmerCudaModel {
    /// Runs one DFlash-2 speculative draft + target verify round anchored at `anchor_tok` on slot 0.
    #[expect(
        clippy::too_many_lines,
        reason = "complete DFlash-2 draft, selector walk, target verify, and GPU top-k/top-p sampling round"
    )]
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(df) = self.dflash.as_ref() else {
            bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let top_k = df.cfg.selector_top_k;
        let vocab = self.cfg.vocab_size;

        if self.ensure_slot_growth(0, blk_size).is_err() {
            let logits = self.step(anchor_tok)?;
            let next = sample_logits_host(&logits, sampling, rng);
            return Ok(Dflash2StepResult {
                emitted: vec![next],
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        self.run_dflash_draft_gpu(anchor_tok)?;

        let (draft_toks, draft_q_rows) = {
            let df = self.dflash.as_ref().expect("checked");
            let rank = df.cfg.selector_rank;
            let mut ids = vec![0u32; n_slots * top_k];
            let mut vals = vec![0.0_f32; n_slots * top_k];
            let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
            let stream = self.gpu.stream();
            stream.memcpy_dtoh(&df.top_ids, &mut ids)?;
            stream.memcpy_dtoh(&df.top_vals, &mut vals)?;
            stream.memcpy_dtoh(&df.h_proj, &mut h_proj_bytes)?;
            let h_proj_u16: Vec<u16> = h_proj_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            walk_selector_lattice_host(
                anchor_tok,
                &ids,
                &vals,
                &h_proj_u16,
                &df.sel_pred_cb,
                &df.sel_succ_cb,
                n_slots,
                top_k,
                rank,
                sampling.temperature,
                rng,
            )
        };

        let mut verify_toks = Vec::with_capacity(blk_size);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let pos0 = self.slots[0].pos;
        let greedy = sampling.temperature <= 0.0;
        self.forward_target_chunk(&verify_toks, pos0, true, true, greedy)?;

        let mut emitted = Vec::with_capacity(blk_size);
        let mut accepted = 0usize;

        if greedy {
            let mut gpu_argmax = vec![0u32; blk_size];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.argmax_ids.slice(0..blk_size), &mut gpu_argmax)?;
            for (e, &cand) in draft_toks.iter().enumerate() {
                let target_tok = gpu_argmax[e];
                if target_tok == cand {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(target_tok);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(gpu_argmax[n_slots]);
            }
        } else {
            // GPU-side exact top-k/top-p/min-p coupled rejection sampling (124 B DtoH vs 12.93 MB).
            let mut flat_q = Vec::with_capacity(n_slots * top_k);
            for row in &draft_q_rows {
                flat_q.extend_from_slice(&row[..top_k]);
            }
            let mut rng_u = Vec::with_capacity(blk_size * 2);
            for _ in 0..(blk_size * 2) {
                rng_u.push(splitmix64_f32(rng));
            }
            let cand_ids_ptr = {
                let df = self.dflash.as_ref().expect("checked");
                df.top_ids.device_ptr(self.gpu.stream()).0
            };
            let stream = self.gpu.stream();
            stream.memcpy_htod(
                &draft_toks,
                &mut self.sample_draft_toks.slice_mut(0..n_slots),
            )?;
            stream.memcpy_htod(
                &flat_q,
                &mut self.sample_q_rows.slice_mut(0..n_slots * top_k),
            )?;
            stream.memcpy_htod(&rng_u, &mut self.sample_rng_u.slice_mut(0..blk_size * 2))?;

            let mut sa = KernelArgs::default();
            sa.arg(self.logits.device_ptr(stream).0)
                .arg(cand_ids_ptr)
                .arg(self.sample_draft_toks.device_ptr(stream).0)
                .arg(self.sample_q_rows.device_ptr(stream).0)
                .arg(self.sample_rng_u.device_ptr(stream).0)
                .arg(self.sample_out_accept.device_ptr(stream).0)
                .arg(self.sample_out_corr.device_ptr(stream).0)
                .arg(self.sample_out_bonus.device_ptr(stream).0)
                .arg(blk_size as u32)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(top_k as u32)
                .arg(sampling.temperature)
                .arg(sampling.top_k)
                .arg(sampling.top_p)
                .arg(sampling.min_p);
            // SAFETY: matches `mg_sample_topkp_dflash_f32` in `stdlib/muse_glimmer.lam`.
            unsafe {
                sa.launch(
                    stream,
                    &self.kernels.sample_topkp_dflash,
                    lcfg((blk_size as u32, 1, 1), (256, 1, 1)),
                )?;
            }

            let mut acc_flags = vec![0u32; n_slots];
            let mut corr_toks = vec![0u32; n_slots];
            let mut bonus_tok = [0u32; 1];
            stream.memcpy_dtoh(&self.sample_out_accept.slice(0..n_slots), &mut acc_flags)?;
            stream.memcpy_dtoh(&self.sample_out_corr.slice(0..n_slots), &mut corr_toks)?;
            stream.memcpy_dtoh(&self.sample_out_bonus.slice(0..1), &mut bonus_tok)?;

            for (e, &cand) in draft_toks.iter().enumerate() {
                if acc_flags[e] != 0 {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(corr_toks[e]);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(bonus_tok[0]);
            }
        }

        let n_commit = accepted + 1;
        self.commit_dflash_context(pos0, n_commit)?;
        self.slots[0].pos += n_commit;
        self.slots[0]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);

        Ok(Dflash2StepResult {
            emitted,
            accepted_drafts: accepted,
            proposed_drafts: n_slots,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "commits packed target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    pub(super) fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(());
        };
        let stream = self.gpu.stream();
        let h = df.cfg.hidden_size;

        // `df.packed_taps` already contains `[n_toks, 5 * h]` packed directly during forward.
        // Target scratch buffers (`normed`, `residual`, `q_buf`, `gate_buf`) are dead here and
        // reused for `fc` output, `ctx_hidden`, `ctx_k_tmp`, and `ctx_v_tmp`.
        let ctx_hidden_ptr = self.residual.device_ptr(stream).0;
        let key_tmp_ptr = self.q_buf.device_ptr(stream).0;
        let val_tmp_ptr = self.gate_buf.device_ptr(stream).0;

        let w4a4_ctx = self.use_w4a4 && n_toks > 1 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;
        if w4a4_ctx && let DflashLinear::Nvfp4(fc_l) = &df.fc {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.packed_taps.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                5 * h,
            )?;
            launch_nvfp4_w4a4_linear(
                stream,
                &self.kernels,
                aq_u8,
                aq_sc,
                aq_out,
                fc_l,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        } else {
            launch_dflash_linear(
                stream,
                &self.kernels,
                df.packed_taps.device_ptr(stream).0,
                &df.fc,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        }
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.normed.device_ptr(stream).0,
            df.hidden_norm.device_ptr(stream).0,
            ctx_hidden_ptr,
            df.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            0,
        )?;

        if w4a4_ctx {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                ctx_hidden_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                h,
            )?;
        }

        for (l, lw) in df.layers.iter().enumerate() {
            if w4a4_ctx
                && let (DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) = (&lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    val_tmp_ptr,
                    n_toks,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    ctx_hidden_ptr,
                    &lw.k_proj,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    ctx_hidden_ptr,
                    &lw.v_proj,
                    val_tmp_ptr,
                    n_toks,
                )?;
            }
            let mut a = KernelArgs::default();
            a.arg(df.blk_q.device_ptr(stream).0)
                .arg(key_tmp_ptr)
                .arg(val_tmp_ptr)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(pos0 as u32)
                .arg(n_toks as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(0u32)
                .arg(1u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                a.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                        (64, 1, 1),
                    ),
                )?;
            }
        }

        df.ctx_len = pos0 + n_toks;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches complete 5-layer DFlash-2 draft + lm_head + selector lattice on CUDA stream"
    )]
    pub(super) fn run_dflash_draft_gpu(&mut self, anchor_tok: u32) -> Result<()> {
        let df = self.dflash.as_mut().expect("dflash present");
        let stream = self.gpu.stream();
        let b = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let h = df.cfg.hidden_size;
        let inter = df.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size;

        let mut toks = vec![df.cfg.mask_token_id; b];
        toks[0] = anchor_tok;

        let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
        let apply_target_softcap =
            std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");

        // 1. Host-resident target embed_tokens (RAW un-normed by default) -> upload BF16 into `df.blk_h`.
        let blk_embed_bytes = b * h * 2;
        self.weights.embed_tokens.dequant_rows_to_bf16_bytes(
            &toks,
            norm_embed,
            self.cfg.rms_norm_eps,
            &mut self.embed_staging[..blk_embed_bytes],
        )?;
        stream.memcpy_htod(&self.embed_staging[..blk_embed_bytes], &mut df.blk_h)?;

        let dflash_scale = 1.0_f32 / (df.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;
        let w4a4_df = self.use_w4a4 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        for (l, lw) in df.layers.iter().enumerate() {
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.input_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &self.kernels.gemm_bf16_small_n,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.attn_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(qp), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                    (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    qp,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else if let (
                DflashLinear::Nvfp4(qp),
                DflashLinear::Nvfp4(kp),
                DflashLinear::Nvfp4(vp),
            ) = (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_qkv(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    qp,
                    kp,
                    vp,
                    df.blk_q.device_ptr(stream).0,
                    df.blk_k.device_ptr(stream).0,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.q_proj,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.k_proj,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.v_proj,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            }
            let mut qk = KernelArgs::default();
            qk.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(1u32)
                .arg(0u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                qk.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (
                            (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32,
                            b as u32,
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
            let mut at = KernelArgs::default();
            at.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.blk_attn_out.device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(dflash_scale)
                .arg(df.cfg.sliding_window as u32)
                .arg(df.cfg.sliding_window as u32);
            // SAFETY: matches `mg_dflash_attn_bf16` (4-warp GQA Tensor Core).
            unsafe {
                at.launch(
                    stream,
                    &self.kernels.dflash_attn_bf16,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, b as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
            if w4a4_df && let DflashLinear::Nvfp4(op) = &lw.o_proj {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    op.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    op,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_o_out.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;

            // MLP sublayer
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &self.kernels.gemm_bf16_small_n,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up), DflashLinear::Nvfp4(dp)) =
                    (&lw.mlp_gate, &lw.mlp_up, &lw.mlp_down)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    gp,
                    up,
                    df.blk_swiglu.device_ptr(stream).0,
                    b,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_swiglu.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    dp,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            } else {
                if let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                    (&lw.mlp_gate, &lw.mlp_up)
                {
                    launch_nvfp4_gate_up_swiglu(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        gp,
                        up,
                        df.blk_swiglu.device_ptr(stream).0,
                        b,
                    )?;
                } else {
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_gate,
                        df.blk_gate.device_ptr(stream).0,
                        b,
                    )?;
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_up,
                        df.blk_up.device_ptr(stream).0,
                        b,
                    )?;
                    let mut sw = KernelArgs::default();
                    sw.arg(df.blk_gate.device_ptr(stream).0)
                        .arg(df.blk_up.device_ptr(stream).0)
                        .arg(df.blk_swiglu.device_ptr(stream).0)
                        .arg(n_blk_inter);
                    // SAFETY: matches `mg_swiglu_bf16`.
                    unsafe {
                        sw.launch(
                            stream,
                            &self.kernels.swiglu_bf16,
                            lcfg((n_blk_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                        )?;
                    }
                }
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_swiglu.device_ptr(stream).0,
                    &lw.mlp_down,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_down.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;
        }

        // 3. Final norm on rows 1..b -> target lm_head -> top-16 -> selector lattice
        let mask_row_byte_off = (h * 2) as u64;
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            df.blk_h.device_ptr(stream).0 + mask_row_byte_off,
            df.final_norm.device_ptr(stream).0,
            df.blk_norm.device_ptr(stream).0,
            df.cfg.rms_norm_eps,
            h as u32,
            n_slots as u32,
            0,
        )?;
        let (out_mul, softcap) = if apply_target_softcap {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        } else {
            (df.cfg.output_multiplier, df.cfg.final_logit_softcapping)
        };
        if self.lm_head_w4a4 {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.blk_norm.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_slots,
                h,
            )?;
            let mut lm = KernelArgs::default();
            lm.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4_w4a4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(32),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
            let mut lm = KernelArgs::default();
            lm.arg(df.blk_norm.device_ptr(stream).0)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_f32` (64t for M>1 k256 Split-K).
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(16),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
        }
        let mut tk = KernelArgs::default();
        tk.arg(self.logits.device_ptr(stream).0)
            .arg(df.top_ids.device_ptr(stream).0)
            .arg(df.top_vals.device_ptr(stream).0)
            .arg(n_slots as u32)
            .arg(vocab as u32)
            .arg(df.cfg.selector_top_k as u32);
        // SAFETY: matches `mg_dflash_topk_vocab`.
        unsafe {
            tk.launch(
                stream,
                &self.kernels.dflash_topk_vocab,
                lcfg((n_slots as u32, 1, 1), (256, 1, 1)),
            )?;
        }
        launch_bf16_gemm_small_n(
            stream,
            &self.kernels.gemm_bf16_small_n,
            df.blk_norm.device_ptr(stream).0,
            df.sel_hidden_proj.device_ptr(stream).0,
            df.h_proj.device_ptr(stream).0,
            n_slots,
            df.cfg.selector_rank,
            h,
        )?;
        Ok(())
    }
}
