//! Single-stream commit, block forward, Markov/DFlash 2 selection, and secondary tree rollout.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, DevicePtr as _};
use half::bf16;

use super::{
    Arch, COMMIT_ROWS, Dflash2Scratch, Draft, EPS, RoundGraph, STEPS, Scratch, StepArgmax,
    base_logits, freed, project, project_quant_rows,
};
use crate::{
    DeviceIn,
    gpu::capture_graph,
    ops::{
        draft::{
            AttentionKeys, BLOCK, DraftKernels, KV_WIDTH, KvCache, StepRace, TOP_K, TopkScratch,
        },
        linear::{Gemm, Linear, Start},
        linear_rows::{LinearRows, RowsProduct},
    },
    weights::{
        dflash2::{ConvWeights, DFLASH2_WINDOW},
        draft::{HEAD_DIM, HIDDEN, LAYERS, RANK, SharedWeights, TAPS},
    },
};

impl Draft {
    fn select_dflash2_branch(
        &mut self,
        stream: &Arc<CudaStream>,
        branch_step: usize,
        alt_first: i32,
        k2: usize,
        steps: usize,
        want_q_probs: bool,
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        let first_u32 = u32::try_from(alt_first).context("negative secondary root token")?;
        ensure!(
            (first_u32 as usize) < self.vocab,
            "secondary root token {first_u32} out of vocab {}",
            self.vocab
        );
        if k2 == 1 {
            return Ok((vec![first_u32], Vec::new()));
        }
        let Arch::Dflash2 { weights, .. } = &self.arch else {
            anyhow::bail!("rollout_secondary_branch_from requires a DFlash 2 drafter");
        };
        let d2 = self
            .s
            .dflash2
            .as_mut()
            .context("the DFlash 2 buffers are missing")?;
        self.kernels.select_branch(
            stream,
            &d2.cand,
            &d2.unary,
            &d2.hp,
            weights.selector.predecessor.slice(),
            weights.selector.successor.slice(),
            &self.inputs.control,
            branch_step,
            alt_first,
            k2,
            steps,
            self.softcap,
            &mut self.s.branch_ids,
            want_q_probs.then_some(&mut d2.branch_q_probs),
            &self.inputs.race,
        )?;
        let mut out_ids = vec![0i32; k2];
        stream.memcpy_dtoh(&self.s.branch_ids.slice(..k2), &mut out_ids)?;
        let out_q = if want_q_probs {
            let mut q = vec![0.0f32; k2 * TOP_K];
            stream.memcpy_dtoh(&d2.branch_q_probs.slice(..k2 * TOP_K), &mut q)?;
            q
        } else {
            Vec::new()
        };
        stream.synchronize()?;
        let tokens = out_ids
            .into_iter()
            .map(|t| u32::try_from(t).context("negative secondary draft token"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok((tokens, out_q))
    }

    /// Rolls out `k2` tokens for a secondary tree branch diverging at `branch_step`
    /// (`0..steps`), starting with a token distinct from `primary_at_branch`.
    pub fn rollout_secondary_branch(
        &mut self,
        stream: &Arc<CudaStream>,
        branch_step: usize,
        primary_at_branch: i32,
        k2: usize,
        steps: usize,
    ) -> anyhow::Result<Option<Vec<u32>>> {
        ensure!(
            k2 >= 1 && branch_step + k2 <= steps && steps <= STEPS,
            "invalid tree branch: branch_step={branch_step}, k2={k2}, steps={steps}"
        );
        if matches!(self.arch, Arch::Dflash2 { .. }) {
            let mut alt_ids = [0i32; STEPS];
            stream.memcpy_dtoh(&self.s.alt_ids.slice(..steps), &mut alt_ids[..steps])?;
            stream.synchronize()?;
            let alt_first = alt_ids[branch_step];
            if alt_first < 0
                || alt_first == primary_at_branch
                || usize::try_from(alt_first).is_ok_and(|t| t >= self.vocab)
            {
                return Ok(None);
            }
            let (tokens, _) =
                self.select_dflash2_branch(stream, branch_step, alt_first, k2, steps, false)?;
            return Ok(Some(tokens));
        }

        // Fallback for DSpark: top-16 from `self.s.base` rows `branch_step..branch_step+k2`.
        let list = self.head.as_ref().and_then(|h| h.shortlist.as_ref());
        let (rows, ld) = list.map_or((self.vocab, self.padded_vocab), |l| {
            let b = l.capacity();
            (b, b)
        });
        if self.s.fallback_topk.is_none() {
            self.s.fallback_topk = Some((
                TopkScratch::new(stream)?,
                stream.alloc_zeros(STEPS * TOP_K)?,
                stream.alloc_zeros(STEPS * TOP_K)?,
            ));
        }
        let (topk, vals, ids) = self
            .s
            .fallback_topk
            .as_mut()
            .context("fallback topk missing")?;
        let base_slice = self.s.base.slice(branch_step * ld..(branch_step + k2) * ld);
        let mut vals_slice = vals.slice_mut(..k2 * TOP_K);
        let mut ids_slice = ids.slice_mut(..k2 * TOP_K);
        self.kernels.topk(
            stream,
            &base_slice,
            k2,
            rows,
            ld,
            list.map(|l| &l.count),
            list.map(|l| &l.map),
            topk,
            &mut vals_slice,
            &mut ids_slice,
        )?;
        let mut host_ids = vec![0i32; k2 * TOP_K];
        stream.memcpy_dtoh(&ids.slice(..k2 * TOP_K), &mut host_ids)?;
        stream.synchronize()?;
        let Some(first) = host_ids[..TOP_K].iter().copied().find(|&id| {
            id != primary_at_branch && usize::try_from(id).is_ok_and(|t| t < self.vocab)
        }) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(k2);
        out.push(u32::try_from(first)?);
        for t in 1..k2 {
            let pick = host_ids[t * TOP_K..(t + 1) * TOP_K]
                .iter()
                .copied()
                .find(|&id| usize::try_from(id).is_ok_and(|tok| tok < self.vocab))
                .unwrap_or(first);
            out.push(u32::try_from(pick)?);
        }
        Ok(Some(out))
    }

    /// Rolls out `k2` tokens on DFlash 2 for a secondary tree branch diverging at
    /// `branch_step` (`0..steps`) starting from an explicit secondary root token `alt_first`.
    pub fn rollout_secondary_branch_from(
        &mut self,
        stream: &Arc<CudaStream>,
        branch_step: usize,
        alt_first: i32,
        k2: usize,
        steps: usize,
    ) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        ensure!(
            k2 >= 1 && branch_step + k2 <= steps && steps <= STEPS,
            "invalid tree branch: branch_step={branch_step}, k2={k2}, steps={steps}"
        );
        self.select_dflash2_branch(stream, branch_step, alt_first, k2, steps, true)
    }

    /// Writes the draft cache entries of target positions `start..start + rows` from `taps`.
    pub fn commit(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        taps: &impl DeviceIn<bf16>,
        start: usize,
    ) -> anyhow::Result<()> {
        let taps = taps.view();
        let row_len = self.row_len();
        ensure!(
            taps.len().is_multiple_of(row_len) && !taps.is_empty(),
            "taps have {} elements, not a positive multiple of {row_len}",
            taps.len()
        );
        let rows = taps.len() / row_len;
        ensure!(
            start <= self.committed,
            "committing from {start} would skip positions {}..{start}",
            self.committed
        );
        ensure!(
            start + rows <= self.capacity,
            "positions up to {} exceed the capacity {}",
            start + rows,
            self.capacity
        );
        self.map(start + rows, stream)?;
        match &self.arch {
            Arch::Stock { weights, alpha, .. } => {
                let s = &mut self.s;
                for offset in (0..rows).step_by(COMMIT_ROWS) {
                    let n = COMMIT_ROWS.min(rows - offset);
                    let chunk = taps.slice(offset * row_len..(offset + n) * row_len);
                    let position = start + offset;
                    for (layer, (w, cache)) in
                        weights.layers.iter().zip(&mut self.caches).enumerate()
                    {
                        let mut mixed = s.mixed.slice_mut(..n * HIDDEN);
                        let alpha = alpha.slice(layer * TAPS..(layer + 1) * TAPS);
                        self.kernels.mix_rms_norm(
                            stream,
                            &chunk,
                            &alpha,
                            &w.dflare_norm,
                            &mut mixed,
                            EPS,
                        )?;
                        let mixed = s.mixed.slice(..n * HIDDEN);
                        let mut k = s.ctx_k.slice_mut(..n * KV_WIDTH);
                        let mut v = s.ctx_v.slice_mut(..n * KV_WIDTH);
                        if let Some(bb) = self.backbone.as_ref() {
                            let quant = bb.layer(layer);
                            project_quant_rows(
                                &self.linear_rows,
                                stream,
                                &mixed,
                                n,
                                &mut [
                                    (quant.k_ctx.context("quantized k_ctx missing")?, k),
                                    (quant.v_ctx.context("quantized v_ctx missing")?, v),
                                ],
                            )?;
                        } else {
                            linear.gemm_bf16(
                                stream,
                                &mut [
                                    Gemm::new(freed(w.k_ctx.as_ref())?, &mixed, &mut k),
                                    Gemm::new(freed(w.v_ctx.as_ref())?, &mixed, &mut v),
                                ],
                                n,
                            )?;
                        }
                        self.kernels.head_norm_rope(
                            stream,
                            &mut s.ctx_k,
                            n,
                            KV_WIDTH / HEAD_DIM,
                            KV_WIDTH,
                            &w.k_norm_ctx,
                            &self.inv_freq,
                            position,
                            EPS,
                        )?;
                        self.kernels
                            .store_kv(stream, &s.ctx_k, &s.ctx_v, n, KV_WIDTH, cache, position)?;
                    }
                }
                let last = taps.slice((rows - 1) * row_len..);
                let alpha = alpha.slice(LAYERS * TAPS..);
                self.kernels.mix_rms_norm(
                    stream,
                    &last,
                    &alpha,
                    &weights.markov.dflare_norm,
                    &mut s.f,
                    EPS,
                )?;
            }
            Arch::Dflash2 { .. } => {
                self.commit_dflash(stream, linear, &taps, start, rows)?;
            }
        }
        self.committed = start + rows;
        Ok(())
    }

    fn commit_dflash(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        taps: &CudaView<'_, bf16>,
        start: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        let context = self.arch.context().context("not a DFlash 2 draft")?;
        let rope = self.arch.rope();
        let row_len = self.arch.tap_count() * HIDDEN;
        let skip = (start + rows)
            .saturating_sub(DFLASH2_WINDOW - 1)
            .saturating_sub(start)
            .min(rows);
        let (taps, start, rows) = (taps.slice(skip * row_len..), start + skip, rows - skip);
        let s = &mut self.s;
        let dfl = s
            .dflash
            .as_mut()
            .context("the DFlash buffers are missing")?;
        for offset in (0..rows).step_by(COMMIT_ROWS) {
            let n = COMMIT_ROWS.min(rows - offset);
            let chunk = taps.slice(offset * row_len..(offset + n) * row_len);
            let position = start + offset;
            let mut raw = dfl.raw.slice_mut(..n * HIDDEN);
            if let Some(fc_q) = context.fc_quant
                && self.linear_rows.supports(row_len)
            {
                project_quant_rows(&self.linear_rows, stream, &chunk, n, &mut [(fc_q, raw)])?;
            } else {
                linear.gemm_bf16(
                    stream,
                    &mut [Gemm::new(freed(context.fc)?, &chunk, &mut raw)],
                    n,
                )?;
            }
            self.kernels.add_rms_norm(
                stream,
                None,
                &mut dfl.raw,
                context.hidden_norm,
                &mut dfl.normed,
                EPS,
            )?;
            let normed = dfl.normed.slice(..n * HIDDEN);
            for (layer, (&(k, v, k_norm), cache)) in
                context.layers.iter().zip(&mut self.caches).enumerate()
            {
                let mut ck = s.ctx_k.slice_mut(..n * KV_WIDTH);
                let mut cv = s.ctx_v.slice_mut(..n * KV_WIDTH);
                if let Some(bb) = self.backbone.as_ref() {
                    let q = bb.layer(layer);
                    project_quant_rows(
                        &self.linear_rows,
                        stream,
                        &normed,
                        n,
                        &mut [(q.k, ck), (q.v, cv)],
                    )?;
                } else {
                    linear.gemm_bf16(
                        stream,
                        &mut [
                            Gemm::new(freed(k)?, &normed, &mut ck),
                            Gemm::new(freed(v)?, &normed, &mut cv),
                        ],
                        n,
                    )?;
                }
                self.kernels.head_norm_rope_table(
                    stream,
                    &mut s.ctx_k,
                    n,
                    KV_WIDTH / HEAD_DIM,
                    KV_WIDTH,
                    k_norm,
                    &self.inv_freq,
                    position,
                    EPS,
                    rope,
                )?;
                self.kernels
                    .store_kv(stream, &s.ctx_k, &s.ctx_v, n, KV_WIDTH, cache, position)?;
            }
        }
        Ok(())
    }

    /// Runs one round anchored at `anchor` at position [`Self::committed`].
    pub fn round(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        shared: SharedWeights<'_>,
        anchor: &impl DeviceIn<i32>,
    ) -> anyhow::Result<()> {
        let position = self.committed;
        ensure!(
            position > 0,
            "a round needs at least one committed position"
        );
        ensure!(
            position + BLOCK <= self.capacity,
            "the block at {position} exceeds the capacity {}",
            self.capacity
        );
        self.map(position + BLOCK, stream)?;
        self.sync_shortlist(stream)?;
        self.kernels
            .set_control(stream, &mut self.inputs.control, position, 0, anchor)?;
        self.block(stream, linear, shared)?;
        self.markov(stream, linear, shared, STEPS)
    }

    /// Runs a round from [`Self::round_inputs`]: commits, runs block, and `steps` draft steps.
    pub fn run_round(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        shared: SharedWeights<'_>,
        steps: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=STEPS).contains(&steps),
            "{steps} drafts, expected 1 to {STEPS}"
        );
        self.commit_round(stream, linear)?;
        self.block(stream, linear, shared)?;
        self.markov(stream, linear, shared, steps)
    }

    /// [`Self::run_round`] as a CUDA graph, captured on the first call for each `steps`.
    pub fn replay_round(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &Linear,
        shared: SharedWeights<'_>,
        steps: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=STEPS).contains(&steps),
            "{steps} drafts, expected 1 to {STEPS}"
        );
        self.sync_shortlist(stream)?;
        let lm_head = shared.lm_head.device_ptr(stream).0;
        if self.graphs[steps - 1].is_none() {
            let graph = capture_graph(stream, "the draft round", || {
                self.run_round(stream, linear, shared, steps)
            })?;
            self.graphs[steps - 1] = Some(RoundGraph { graph, lm_head });
        }
        let round = self.graphs[steps - 1]
            .as_ref()
            .context("the round graph is missing")?;
        ensure!(
            round.lm_head == lm_head,
            "the round graph was captured with other shared weights"
        );
        round.graph.launch()?;
        Ok(())
    }

    fn commit_round(&mut self, stream: &CudaStream, linear: &Linear) -> anyhow::Result<()> {
        let k = &self.kernels;
        let s = &mut self.s;
        let control = &self.inputs.control;
        match &self.arch {
            Arch::Stock {
                weights: w, alpha, ..
            } => {
                k.commit_mix(
                    stream,
                    &self.inputs.taps,
                    control,
                    alpha,
                    [
                        &w.layers[0].dflare_norm,
                        &w.layers[1].dflare_norm,
                        &w.layers[2].dflare_norm,
                        &w.markov.dflare_norm,
                    ],
                    &mut s.round_mixed,
                    &mut s.f,
                    EPS,
                )?;
                for (layer, lw) in w.layers.iter().enumerate() {
                    let mixed = s
                        .round_mixed
                        .slice(layer * BLOCK * HIDDEN..(layer + 1) * BLOCK * HIDDEN);
                    let kv = layer * BLOCK * KV_WIDTH..(layer + 1) * BLOCK * KV_WIDTH;
                    let ck = s.round_k.slice_mut(kv.clone());
                    let cv = s.round_v.slice_mut(kv);
                    let f = self.backbone.as_ref().map(|b| b.layer(layer));
                    project(
                        linear,
                        &self.linear_rows,
                        k,
                        stream,
                        &mixed,
                        &mut [
                            (lw.k_ctx.as_ref(), f.and_then(|f| f.k_ctx), ck),
                            (lw.v_ctx.as_ref(), f.and_then(|f| f.v_ctx), cv),
                        ],
                    )?;
                }
                k.commit_rope_store(
                    stream,
                    &s.round_k,
                    &s.round_v,
                    control,
                    &self.inv_freq,
                    EPS,
                    [
                        &w.layers[0].k_norm_ctx,
                        &w.layers[1].k_norm_ctx,
                        &w.layers[2].k_norm_ctx,
                    ],
                    &mut self.caches,
                )
            }
            Arch::Dflash2 { .. } => self.commit_round_dflash(stream, linear),
        }
    }

    fn commit_round_dflash(&mut self, stream: &CudaStream, linear: &Linear) -> anyhow::Result<()> {
        let context = self.arch.context().context("not a DFlash 2 draft")?;
        let rope = self.arch.rope();
        let k = &self.kernels;
        let s = &mut self.s;
        let control = &self.inputs.control;
        let dfl = s
            .dflash
            .as_mut()
            .context("the DFlash buffers are missing")?;
        project(
            linear,
            &self.linear_rows,
            k,
            stream,
            &self.inputs.taps.slice(..),
            &mut [(context.fc, context.fc_quant, dfl.round_raw.slice_mut(..))],
        )?;
        k.add_rms_norm(
            stream,
            None,
            &mut dfl.round_raw,
            context.hidden_norm,
            &mut dfl.round_normed,
            EPS,
        )?;
        let layer_rows = BLOCK * KV_WIDTH;
        let mut products = Vec::with_capacity(2 * context.layers.len());
        for ((layer, &(lk, lv, _)), (ck, cv)) in context.layers.iter().enumerate().zip(
            s.round_k
                .as_view_mut()
                .chunks_exact_mut(layer_rows)
                .zip(s.round_v.as_view_mut().chunks_exact_mut(layer_rows)),
        ) {
            let q = self.backbone.as_ref().map(|b| b.layer(layer));
            products.push((lk, q.map(|f| f.k), ck));
            products.push((lv, q.map(|f| f.v), cv));
        }
        project(
            linear,
            &self.linear_rows,
            k,
            stream,
            &dfl.round_normed.slice(..),
            &mut products,
        )?;
        let norms: Vec<&CudaSlice<bf16>> = context.layers.iter().map(|l| l.2).collect();
        k.dflash_commit_rope_store(
            stream,
            &s.round_k,
            &s.round_v,
            control,
            &self.inv_freq,
            EPS,
            &norms,
            &mut self.caches,
            true,
            rope,
        )
    }

    fn block(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        shared: SharedWeights<'_>,
    ) -> anyhow::Result<()> {
        let k = &self.kernels;
        let s = &mut self.s;
        let control = &self.inputs.control;
        let arch = &self.arch;
        k.block_input(
            stream,
            &control.slice(2..3),
            shared.embed,
            shared.embed_norm,
            arch.mask_embed(),
            &mut s.residual,
            EPS,
        )?;
        let mut pending: Option<&ConvWeights> = None;
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            let lw = arch.layer(layer);
            if layer == 0 {
                k.add_rms_norm(stream, None, &mut s.residual, lw.input_norm, &mut s.h, EPS)?;
            } else {
                s.add_norm(k, stream, Sublayer::Mlp, pending, lw.input_norm, false)?;
            }
            let f = self.backbone.as_ref().map(|b| b.layer(layer));
            let use_rows = f.is_some();
            let (attention_conv, mlp_conv) = lw.convs.unzip();
            let input = sublayer_input(
                linear,
                &self.linear_rows,
                use_rows,
                k,
                stream,
                &s.h,
                s.dflash2.as_mut(),
                Sublayer::Attention,
                attention_conv,
            )?;
            project(
                linear,
                &self.linear_rows,
                k,
                stream,
                &input,
                &mut [
                    (lw.q, f.map(|f| f.q), s.q.slice_mut(..)),
                    (lw.k, f.map(|f| f.k), s.k.slice_mut(..)),
                    (lw.v, f.map(|f| f.v), s.v.slice_mut(..)),
                ],
            )?;
            attend(k, stream, arch, s, control, &self.inv_freq, layer, cache)?;
            project(
                linear,
                &self.linear_rows,
                k,
                stream,
                &s.attn.slice(..),
                &mut [(lw.o, f.map(|f| f.o), s.o.slice_mut(..))],
            )?;
            s.add_norm(
                k,
                stream,
                Sublayer::Attention,
                attention_conv,
                lw.post_attention_norm,
                false,
            )?;
            let input = sublayer_input(
                linear,
                &self.linear_rows,
                use_rows,
                k,
                stream,
                &s.h,
                s.dflash2.as_mut(),
                Sublayer::Mlp,
                mlp_conv,
            )?;
            project(
                linear,
                &self.linear_rows,
                k,
                stream,
                &input,
                &mut [
                    (lw.gate, f.map(|f| f.gate), s.gate.slice_mut(..)),
                    (lw.up, f.map(|f| f.up), s.up.slice_mut(..)),
                ],
            )?;
            k.silu_mul(stream, &s.gate, &s.up, &mut s.act)?;
            project(
                linear,
                &self.linear_rows,
                k,
                stream,
                &s.act.slice(..),
                &mut [(lw.down, f.map(|f| f.down), s.mlp.slice_mut(..))],
            )?;
            pending = mlp_conv;
        }
        s.add_norm(k, stream, Sublayer::Mlp, pending, arch.norm(), true)
    }

    fn markov(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        shared: SharedWeights<'_>,
        steps: usize,
    ) -> anyhow::Result<()> {
        let (weights, fold) = match &self.arch {
            Arch::Stock { weights, fold, .. } => (weights, fold),
            Arch::Dflash2 { .. } => return self.select_dflash2(stream, linear, shared, steps),
        };
        let k = &self.kernels;
        let mw = &weights.markov;
        let s = &mut self.s;
        let control = &self.inputs.control;
        let race = &self.inputs.race;
        let head = self.head.as_ref();
        let m_rows = steps.max(2);
        let (rows, ld) = base_logits(
            linear,
            &self.linear_rows,
            k,
            stream,
            self.head_copy.as_ref().unwrap_or(shared.lm_head),
            head,
            s,
            steps,
            self.vocab,
            self.padded_vocab,
        )?;
        k.markov_context_input(stream, &s.y, &s.f, &mut s.context_in)?;
        let context_in = s.context_in.slice(..m_rows * 2 * HIDDEN);
        let mut context = s.context.slice_mut(..m_rows * 3 * RANK);
        linear.gemm_f32(
            stream,
            &mut [Gemm::new(&mw.rnn_context, &context_in, &mut context)],
            m_rows,
        )?;
        for step in 0..=steps {
            let [even, odd] = &mut s.state;
            let (state_in, state_out) = if step % 2 == 0 {
                (&*even, odd)
            } else {
                (&*odd, even)
            };
            let row = step.min(steps - 1);
            let context = s.context.slice(row * 3 * RANK..(row + 1) * 3 * RANK);
            k.markov_step(
                stream,
                step,
                steps,
                &s.partials,
                self.softcap,
                control,
                &mut s.ids,
                &mut s.confidence,
                &mw.w1,
                &mw.rnn_state,
                &context,
                &mw.rnn_bias,
                state_in,
                state_out,
                &mut s.latent,
                race,
            )?;
            if step < steps {
                let base = s.base.slice(step * ld..step * ld + rows);
                let logits = s
                    .logits
                    .as_mut()
                    .map(|l| l.slice_mut(step * self.vocab..(step + 1) * self.vocab));
                let step_argmax = StepArgmax {
                    kernels: k,
                    fold,
                    head,
                    vocab: self.vocab,
                    softcap: self.softcap,
                    race: StepRace {
                        race,
                        control,
                        step,
                    },
                };
                step_argmax.run(
                    stream,
                    step,
                    &base,
                    &s.latent,
                    logits,
                    &mut s.bounds,
                    &mut s.partials,
                )?;
            }
        }
        Ok(())
    }

    fn select_dflash2(
        &mut self,
        stream: &CudaStream,
        linear: &Linear,
        shared: SharedWeights<'_>,
        steps: usize,
    ) -> anyhow::Result<()> {
        let Arch::Dflash2 { weights, .. } = &self.arch else {
            anyhow::bail!("not a DFlash 2 draft");
        };
        let k = &self.kernels;
        let s = &mut self.s;
        let control = &self.inputs.control;
        let head = self.head.as_ref();
        let list = head.and_then(|h| h.shortlist.as_ref());
        let (rows, ld) = base_logits(
            linear,
            &self.linear_rows,
            k,
            stream,
            self.head_copy.as_ref().unwrap_or(shared.lm_head),
            head,
            s,
            steps,
            self.vocab,
            self.padded_vocab,
        )?;
        let d2 = s
            .dflash2
            .as_mut()
            .context("the DFlash 2 buffers are missing")?;
        k.topk(
            stream,
            &s.base.slice(..),
            steps,
            rows,
            ld,
            list.map(|l| &l.count),
            list.map(|l| &l.map),
            &mut d2.topk,
            &mut d2.unary,
            &mut d2.cand,
        )?;
        if self.backbone.is_some() {
            let y = s.y.slice(HIDDEN..(steps + 1) * HIDDEN);
            let mut hp = d2.hp.slice_mut(..steps * RANK);
            self.linear_rows.run(
                stream,
                &mut [RowsProduct::bf16(
                    &weights.selector.hidden_projection,
                    &y,
                    &mut hp,
                )],
                steps,
                Start::Early,
            )?;
        } else {
            let m_rows = steps.max(2);
            let y = s.y.slice(HIDDEN..(m_rows + 1) * HIDDEN);
            let mut hp = d2.hp.slice_mut(..m_rows * RANK);
            linear.gemm_bf16(
                stream,
                &mut [Gemm::new(&weights.selector.hidden_projection, &y, &mut hp)],
                m_rows,
            )?;
        }
        if self.tree_top2 {
            k.select_top2(
                stream,
                &d2.cand,
                &d2.unary,
                &d2.hp,
                weights.selector.predecessor.slice(),
                weights.selector.successor.slice(),
                control,
                steps,
                self.softcap,
                &mut s.ids,
                &mut s.confidence,
                &mut s.alt_ids,
                &mut s.alt_conf,
                Some(&mut d2.q_probs),
                &self.inputs.race,
            )
        } else {
            k.select(
                stream,
                &d2.cand,
                &d2.unary,
                &d2.hp,
                weights.selector.predecessor.slice(),
                weights.selector.successor.slice(),
                control,
                steps,
                self.softcap,
                &mut s.ids,
                &mut s.confidence,
                Some(&mut d2.q_probs),
                &self.inputs.race,
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "convolution inputs and kernels")]
fn conv_input(
    linear: &Linear,
    linear_rows: &LinearRows,
    use_rows: bool,
    k: &DraftKernels,
    stream: &CudaStream,
    conv: &ConvWeights,
    x: &CudaSlice<bf16>,
    coef: &mut CudaSlice<bf16>,
    out: &mut CudaSlice<bf16>,
) -> anyhow::Result<()> {
    if use_rows {
        let x_view = x.slice(..);
        let mut coef_out = coef.slice_mut(..);
        linear_rows.run(
            stream,
            &mut [RowsProduct::bf16(&conv.projection, &x_view, &mut coef_out)],
            BLOCK,
            Start::Early,
        )?;
    } else {
        linear.gemm_bf16(
            stream,
            &mut [Gemm::new(
                &conv.projection,
                &x.slice(..),
                &mut coef.slice_mut(..),
            )],
            BLOCK,
        )?;
    }
    k.conv(stream, x, coef, 0, &conv.base, out)
}

#[expect(clippy::too_many_arguments, reason = "the draft's parts and the layer")]
fn attend(
    k: &DraftKernels,
    stream: &CudaStream,
    arch: &Arch,
    s: &mut Scratch,
    control: &CudaSlice<i32>,
    inv_freq: &CudaSlice<f32>,
    layer: usize,
    cache: &mut KvCache,
) -> anyhow::Result<()> {
    let lw = arch.layer(layer);
    k.block_rope_store(
        stream,
        &mut s.q,
        &mut s.k,
        &mut s.v,
        control,
        inv_freq,
        EPS,
        lw.q_norm,
        lw.k_norm,
        cache,
        arch.global(layer),
        arch.rope(),
    )?;
    let (window, row_window) = arch.attention_window(layer);
    let keys = AttentionKeys::Device {
        control,
        window,
        row_window,
        max_keys: if window == 0 {
            cache.slots
        } else {
            (window + BLOCK).min(cache.slots)
        },
    };
    k.attention_from(stream, &s.q, cache, keys, &mut s.attention, &mut s.attn)
}

#[derive(Clone, Copy)]
enum Sublayer {
    Attention,
    Mlp,
}

impl Scratch {
    fn add_norm(
        &mut self,
        k: &DraftKernels,
        stream: &CudaStream,
        sublayer: Sublayer,
        conv: Option<&ConvWeights>,
        weight: &CudaSlice<bf16>,
        last: bool,
    ) -> anyhow::Result<()> {
        let x = match sublayer {
            Sublayer::Attention => &self.o,
            Sublayer::Mlp => &self.mlp,
        };
        let out = if last { &mut self.y } else { &mut self.h };
        let Some(conv) = conv else {
            return k.add_rms_norm(stream, Some(x), &mut self.residual, weight, out, EPS);
        };
        let d2 = self
            .dflash2
            .as_ref()
            .context("the DFlash 2 buffers are missing")?;
        let coef = match sublayer {
            Sublayer::Attention => &d2.coef_attention,
            Sublayer::Mlp => &d2.coef_mlp,
        };
        k.conv_add_rms_norm(
            stream,
            x,
            coef,
            &conv.base,
            &mut self.residual,
            weight,
            out,
            EPS,
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "sublayer input selection")]
fn sublayer_input<'a>(
    linear: &Linear,
    linear_rows: &LinearRows,
    use_rows: bool,
    k: &DraftKernels,
    stream: &CudaStream,
    h: &'a CudaSlice<bf16>,
    d2: Option<&'a mut Dflash2Scratch>,
    sublayer: Sublayer,
    conv: Option<&ConvWeights>,
) -> anyhow::Result<CudaView<'a, bf16>> {
    let Some(conv) = conv else {
        return Ok(h.slice(..));
    };
    let d2 = d2.context("the DFlash 2 buffers are missing")?;
    let coef = match sublayer {
        Sublayer::Attention => &mut d2.coef_attention,
        Sublayer::Mlp => &mut d2.coef_mlp,
    };
    conv_input(
        linear,
        linear_rows,
        use_rows,
        k,
        stream,
        conv,
        h,
        coef,
        &mut d2.conv,
    )?;
    Ok(d2.conv.slice(..))
}
