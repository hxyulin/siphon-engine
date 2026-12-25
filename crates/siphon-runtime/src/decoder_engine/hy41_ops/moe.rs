//! Independent Hyper-Connections (`iHC`) and `Hy4.1-flash-INT4` LatentMoE (grouped router,
//! CSR grouping, hybrid GPU SLRU + AVX-512 CPU offload, and SwiGLU shared experts).

use anyhow::{Context as _, Result, bail};
use siphon::{FfnSpec, MoeActivation, ResidualSpec, RouterKind};

use super::super::{
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId, LinearCtx},
    hy41_cpu::{hy41_router_group_topk_cpu, ihc_embed_expand_bf16_cpu, read_bf16_at, write_f32_at},
    hy41_expert_cache::Int4G128ExpertSlruCache,
    unified::{DecoderState, launch_add_inplace},
};
use crate::linear_weights::{
    DeviceBuffer, GenericFfnWeights, GenericIhcWeights, LinearWeight, StackedExpertWeights,
};

/// Next iHC pre-mix target fused directly onto the preceding sub-block's post-inject kernel.
#[derive(Clone, Copy, Debug)]
pub(in super::super) enum IhcPreMixTarget {
    LayerAttn(usize),
    LayerFfn(usize),
    Head,
}

impl<B: DeviceBuffer> DecoderState<B> {
    /// Expands `[n_toks, H]` BF16 embeddings in `self.residual` across `num_streams` into
    /// `self.ihc_streams` (`[n_toks, num_streams, H]` BF16) via async `copy_dtod` (zero CPU sync)
    /// for decode/verify chunks, falling back to host replication only for large prefill chunks.
    pub(in super::super) fn run_ihc_embed_expand<D: DeviceDriver<Buf = B>>(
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
    pub(in super::super) fn run_ihc_pre_mix<D: DeviceDriver<Buf = B>>(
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
    pub(in super::super) fn run_ihc_post_inject<D: DeviceDriver<Buf = B>>(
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
    pub(in super::super) fn run_ihc_post_inject_pre_mix<D: DeviceDriver<Buf = B>>(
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

    /// Attempts the fused `ihc_post_inject + pre_mix + rmsnorm` path (writing both `self.residual`
    /// and `self.normed` in one Metal 4 pass / 2-stage split-8 pass). Returns `Ok(true)` if fused
    /// RMSNorm completed (`self.normed` is ready!), or `Ok(false)` after falling back to
    /// `run_ihc_post_inject_pre_mix` (`self.normed` still needs `launch_rmsnorm`).
    #[expect(
        clippy::too_many_arguments,
        reason = "fused iHC post-inject + pre-mix + RMSNorm helper"
    )]
    pub(in super::super) fn run_ihc_post_inject_pre_mix_or_norm<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        next_target: IhcPreMixTarget,
        n_toks: usize,
        post_norm: Option<(&B, f32, u32)>,
        add_rhs: Option<&B>,
        rms_eps: f32,
        norm_w: &B,
        norm_eps: f32,
        plus_one: u32,
    ) -> Result<bool> {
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
        // Try double-norm fused iHC (optional `add_rhs` + `post_norm` + `post_inject` + `pre_mix`
        // + `next pre_norm`) reading `&self.sub_out` directly so 2-3 dispatches + barriers vanish!
        if driver.try_launch_ihc_post_inject_pre_mix_rmsnorm(
            &self.ihc_streams,
            &self.sub_out,
            &self.ihc_post,
            &hc.fn_w,
            &hc.base,
            &hc.scale,
            &self.residual,
            &self.ihc_post_alt,
            norm_w,
            &self.normed,
            post_norm,
            add_rhs,
            n_toks,
            streams,
            self.spec.hidden,
            rms_eps,
            hc_eps,
            hc_mag,
            norm_eps,
            plus_one,
        )? {
            std::mem::swap(&mut self.ihc_post, &mut self.ihc_post_alt);
            return Ok(true);
        }
        if let Some(rhs) = add_rhs {
            launch_add_inplace(
                driver,
                BufSlice::full(&self.sub_out),
                BufSlice::full(rhs),
                n_toks * self.spec.hidden,
            )?;
        }
        let from_normed = if let Some((pn_w, pn_eps, pn_p1)) = post_norm {
            super::super::unified::launch_rmsnorm(
                driver,
                BufSlice::full(&self.sub_out),
                pn_w,
                &self.normed,
                pn_eps,
                self.spec.hidden,
                n_toks,
                pn_p1,
            )?;
            true
        } else {
            false
        };
        self.run_ihc_post_inject_pre_mix(driver, next_target, n_toks, from_normed, rms_eps)?;
        Ok(false)
    }

    /// Collapses `self.ihc_streams` into `self.residual` via `hc_head` using `laminar_ihc_pre_mix_bf16`.
    pub(in super::super) fn run_ihc_head<D: DeviceDriver<Buf = B>>(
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

    /// Executes a `Hy4.1-flash` LatentMoE (`ClippedSwiGlu` / `SwiGlu` with 3D stacked symmetric
    /// INT4-G128 or BF16 experts + optional SwiGLU shared expert) using canonical GPU kernels.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Hy4.1 grouped router, latent projections, 3D INT4-G128 MoE kernels, and SwiGLU shared expert"
    )]
    pub(in super::super) fn run_hy41_moe_ffn<D: DeviceDriver<Buf = B>>(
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
        let mut shared_swiglu_done = false;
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
                let fused = if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu)) = (sg, su) {
                    driver.linear_nvfp4_gate_up_swiglu(
                        BufSlice::full(&self.normed),
                        wg,
                        wu,
                        BufSlice::full(&self.mlp_act),
                        n_toks,
                        lctx,
                    )?
                } else {
                    false
                };
                if fused {
                    shared_swiglu_done = true;
                } else {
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
                }
                shared_gate_up_launched = true;
            }
        }
        if use_gpu_router {
            // Concurrent Wave 2: `router_topk` + `SwigluBf16(shared)` (if unfused) run concurrently!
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
            if shared_gate_up_launched && !shared_swiglu_done {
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
        let can_defer_shared_add = self.tp_world_size <= 1
            && matches!(self.spec.residual, ResidualSpec::Ihc { .. })
            && self.layers[local_l].ffn_ihc.is_some()
            && driver.supports_ihc_add_rhs();
        if shared_launched {
            if can_defer_shared_add {
                self.moe_shared_pending = true;
            } else {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.sub_out),
                    BufSlice::full(&self.moe_shared_out),
                    n_toks * h,
                )?;
            }
        } else if shared_experts > 0
            && shared_intermediate_size > 0
            && let (Some(su), Some(sd)) = (mw.shared_up.as_ref(), mw.shared_down.as_ref())
        {
            if let Some(sg) = mw.shared_gate.as_ref() {
                let fused = if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu)) = (sg, su) {
                    driver.linear_nvfp4_gate_up_swiglu(
                        BufSlice::full(&self.normed),
                        wg,
                        wu,
                        BufSlice::full(&self.mlp_act),
                        n_toks,
                        lctx,
                    )?
                } else {
                    false
                };
                if !fused {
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
                }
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
            if can_defer_shared_add {
                self.moe_shared_pending = true;
            } else {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.sub_out),
                    BufSlice::full(&self.moe_shared_out),
                    n_toks * h,
                )?;
            }
        }

        Ok(())
    }
}
