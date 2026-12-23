//! Qwen 4 multi-slot batched decode, prefix snapshot/restore, and batched speculative stepping.

use super::*;

impl Qwen4Model {
    /// Reserves multi-slot KV/GDN/PLE caches and device pointer tables for concurrent batched
    /// decoding up to `max_batch` sequences (`1..=MAX_QWEN4_BATCH`).
    ///
    /// Slot `0` reuses the primary model state; extra slots `1..max_batch` are allocated lazily
    /// so single-stream runs incur zero extra VRAM.
    ///
    /// # Errors
    ///
    /// Returns an error if `max_batch` is out of `1..=MAX_QWEN4_BATCH` or CUDA allocations fail.
    pub fn reserve_batch(&mut self, max_batch: usize) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&max_batch),
            "reserve_batch requires max_batch in 1..={MAX_QWEN4_BATCH}, got {max_batch}"
        );
        if self
            .batch
            .as_ref()
            .is_some_and(|b| b.max_batch >= max_batch)
        {
            return Ok(());
        }
        let need_rows = max_batch.max(MAX_QWEN4_VERIFY);
        let need_split_rows = (max_batch * Qwen4Ops::batch_qsa_splits(max_batch))
            .div_ceil(QsaSplitScratch::SPLITS)
            .max(MAX_QWEN4_VERIFY);
        if self.kv_mode != Qwen4KvMode::Bf16
            && self
                .scratch
                .qsa_split
                .as_ref()
                .is_none_or(|s| s.max_rows() < need_split_rows)
        {
            self.scratch.qsa_split = Some(QsaSplitScratch::new(
                &self.stream,
                need_split_rows,
                self.config.num_attention_heads,
                self.config.head_dim,
            )?);
        }
        let argmax_need = need_rows * self.config.vocab_size.div_ceil(16);
        if self.scratch.argmax_vals.len() < argmax_need {
            self.scratch.argmax_vals = self.stream.alloc_zeros::<f32>(argmax_need)?;
            self.scratch.argmax_idxs = self.stream.alloc_zeros::<i32>(argmax_need)?;
        }
        let mut extra_slots = self.batch.take().map(|b| b.extra_slots).unwrap_or_default();
        while 1 + extra_slots.len() < max_batch {
            extra_slots.push(ExtraSlotState::alloc(
                &self.stream,
                &self.config,
                &self.weights,
                self.capacity,
                self.kv_mode,
                self.gdn_state_mode,
                self.indexer_mode,
                self.kv_pools.as_ref(),
            )?);
        }
        let tables = BatchRuntime::build_ptr_tables(
            &self.stream,
            &self.layers,
            &self.ple_states,
            &extra_slots,
        )?;
        self.batch = Some(BatchRuntime {
            max_batch,
            extra_slots,
            slot_ids_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            positions_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            rope_deltas_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            next_tokens_dev: self.stream.alloc_zeros::<u32>(MAX_QWEN4_BATCH)?,
            batch_logits: None,
            batch_sample_out: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            layer_ptrs: tables.layers,
            ple_hist_ptrs: tables.ple_hist,
            ple_conv_ptrs: tables.ple_conv,
            graphs: GraphCache::default(),
            spec: None,
        });
        Ok(())
    }

    /// Reserves per-slot MTP KV caches and batched speculative verification/commit buffers for
    /// [`Self::step_batch_spec`] across up to `max_batch` streams and `max_draft` draft tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if bundled MTP is unavailable, `max_batch * (max_draft + 1)` exceeds
    /// [`MAX_QWEN4_BATCH_VERIFY`], or any CUDA allocation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates per-slot MTP caches, verify rollback buffers, and commit pointer tables"
    )]
    pub fn reserve_batch_spec(&mut self, max_batch: usize, max_draft: usize) -> anyhow::Result<()> {
        ensure!(
            self.mtp.is_some() && self.weights.mtp.is_some(),
            "reserve_batch_spec requires bundled MTP weights"
        );
        ensure!(
            (1..=MAX_QWEN4_DRAFT).contains(&max_draft),
            "reserve_batch_spec requires max_draft in 1..={MAX_QWEN4_DRAFT}, got {max_draft}"
        );
        let max_verify_rows = max_batch * (max_draft + 1);
        ensure!(
            max_verify_rows <= MAX_QWEN4_BATCH_VERIFY,
            "reserve_batch_spec batch={max_batch} x w={} = {max_verify_rows} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})",
            max_draft + 1
        );
        self.reserve_batch(max_batch)?;
        if self
            .batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .is_some_and(|s| {
                s.max_verify_rows >= max_verify_rows && 1 + s.extra_mtp.len() >= max_batch
            })
        {
            return Ok(());
        }

        let need_split_rows = (max_verify_rows * Qwen4Ops::batch_qsa_splits(max_verify_rows))
            .div_ceil(QsaSplitScratch::SPLITS)
            .max(MAX_QWEN4_VERIFY);
        if self.kv_mode != Qwen4KvMode::Bf16
            && self
                .scratch
                .qsa_split
                .as_ref()
                .is_none_or(|s| s.max_rows() < need_split_rows)
        {
            self.scratch.qsa_split = Some(QsaSplitScratch::new(
                &self.stream,
                need_split_rows,
                self.config.num_attention_heads,
                self.config.head_dim,
            )?);
        }
        let argmax_need = max_verify_rows * self.config.vocab_size.div_ceil(16);
        if self.scratch.argmax_vals.len() < argmax_need {
            self.scratch.argmax_vals = self.stream.alloc_zeros::<f32>(argmax_need)?;
            self.scratch.argmax_idxs = self.stream.alloc_zeros::<i32>(argmax_need)?;
        }

        let cfg = &self.config;
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg.linear_conv_dim();
        let nk = cfg.linear_num_key_heads;
        let nv = cfg.linear_num_value_heads;
        let lookup_enabled = self
            .mtp
            .as_ref()
            .is_some_and(|m| m.prompt_lookup.is_enabled());

        let mut extra_mtp = Vec::with_capacity(max_batch.saturating_sub(1));
        for _ in 1..max_batch {
            extra_mtp.push(ExtraMtpSlot {
                state: QsaState::alloc(
                    &self.stream,
                    self.capacity,
                    cfg,
                    self.kv_mode,
                    self.indexer_mode,
                    self.kv_pools.as_ref(),
                )?,
                idx_tail_post0: self.stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
                last_target_hyper: self.stream.alloc_zeros::<bf16>(hc_h)?,
                pos: 0,
                prompt_lookup: PromptLookup::new(lookup_enabled),
            });
        }

        // Build MTP QSA pointer table covering slot 0 (`self.mtp.state`) + `extra_mtp[0..]`.
        let mtp0 = self.mtp.as_ref().expect("checked is_some");
        let is_bf16 = matches!(mtp0.state.kv, QsaKvCache::Bf16 { .. });
        let is_nvfp4 = matches!(mtp0.state.kv, QsaKvCache::Nvfp4Host { .. });
        let mut tails = Vec::with_capacity(max_batch);
        let mut tails_post0 = Vec::with_capacity(max_batch);
        let mut last_hypers = Vec::with_capacity(max_batch);
        let mut kcomps = Vec::with_capacity(max_batch);
        let mut k_or_kq = Vec::with_capacity(max_batch);
        let mut v_or_ks = Vec::with_capacity(max_batch);
        let mut v_quant_ptrs = Vec::with_capacity(max_batch);
        let mut v_scale_ptrs = Vec::with_capacity(max_batch);
        for s in 0..max_batch {
            let (st, tail_post0_ptr, last_hyper_ptr) = if s == 0 {
                (
                    &mtp0.state,
                    mtp0.idx_tail_post0.device_ptr(&self.stream).0,
                    mtp0.last_target_hyper.device_ptr(&self.stream).0,
                )
            } else {
                let em = &extra_mtp[s - 1];
                (
                    &em.state,
                    em.idx_tail_post0.device_ptr(&self.stream).0,
                    em.last_target_hyper.device_ptr(&self.stream).0,
                )
            };
            tails.push(st.idx_tail.device_ptr(&self.stream).0);
            tails_post0.push(tail_post0_ptr);
            last_hypers.push(last_hyper_ptr);
            kcomps.push(st.k_comp_cache.device_ptr_u64(&self.stream));
            match &st.kv {
                QsaKvCache::Bf16 { k, v } => {
                    k_or_kq.push(k.device_ptr(&self.stream).0);
                    v_or_ks.push(v.device_ptr(&self.stream).0);
                }
                QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s }
                | QsaKvCache::Fp8Host { k_q, k_s, v_q, v_s }
                | QsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                    k_or_kq.push(k_q.device_ptr(&self.stream).0);
                    v_or_ks.push(k_s.device_ptr(&self.stream).0);
                    v_quant_ptrs.push(v_q.device_ptr(&self.stream).0);
                    v_scale_ptrs.push(v_s.device_ptr(&self.stream).0);
                }
            }
        }
        let mtp_idx_tail_ptrs = self.stream.clone_htod(&tails)?;
        let mtp_idx_tail_post0_ptrs = self.stream.clone_htod(&tails_post0)?;
        let mtp_last_hyper_ptrs = self.stream.clone_htod(&last_hypers)?;
        let commit_stream = self.stream.context().new_stream()?;
        let commit_done = sync_event(&self.stream)?;
        let mtp_qsa_ptrs = QsaBatchPtrs {
            kv: if is_bf16 {
                QsaKvBatchPtrs::Bf16 {
                    k_ptrs: self.stream.clone_htod(&k_or_kq)?,
                    v_ptrs: self.stream.clone_htod(&v_or_ks)?,
                }
            } else {
                QsaKvBatchPtrs::Quant {
                    k_q_ptrs: self.stream.clone_htod(&k_or_kq)?,
                    k_s_ptrs: self.stream.clone_htod(&v_or_ks)?,
                    v_q_ptrs: self.stream.clone_htod(&v_quant_ptrs)?,
                    v_s_ptrs: self.stream.clone_htod(&v_scale_ptrs)?,
                    nvfp4: is_nvfp4,
                }
            },
            idx_tail_ptrs: self.stream.clone_htod(&tails)?,
            k_comp_ptrs: self.stream.clone_htod(&kcomps)?,
        };

        let batch_rt = self.batch.as_mut().expect("reserved above");
        let mut gdn_raw_qkv_hist = Vec::new();
        let mut gdn_rec_k = Vec::new();
        let mut gdn_rec_v = Vec::new();
        let mut gdn_rec_db = Vec::new();
        let mut gdn_commit_table = Vec::new();
        let mut qsa_idx_k_hist = Vec::new();
        let mut qsa_commit_table = Vec::new();
        let mut has_ple = false;

        for (l, lp) in batch_rt.layer_ptrs.iter().enumerate() {
            if self.weights.layers[l].ple.is_some() {
                has_ple = true;
            }
            match lp {
                LayerBatchPtrs::Linear {
                    conv_ptrs,
                    rec_ptrs,
                } => {
                    let raw_hist = self
                        .stream
                        .alloc_zeros::<bf16>(max_verify_rows * conv_dim)?;
                    let rk = self.stream.alloc_zeros::<f32>(max_verify_rows * nk * 128)?;
                    let rv = self.stream.alloc_zeros::<f32>(max_verify_rows * nv * 128)?;
                    let rdb = self.stream.alloc_zeros::<f32>(max_verify_rows * nv * 2)?;
                    gdn_commit_table.push(rk.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rv.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rdb.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rec_ptrs.device_ptr(&self.stream).0);
                    gdn_commit_table.push(raw_hist.device_ptr(&self.stream).0);
                    gdn_commit_table.push(conv_ptrs.device_ptr(&self.stream).0);
                    gdn_raw_qkv_hist.push(raw_hist);
                    gdn_rec_k.push(rk);
                    gdn_rec_v.push(rv);
                    gdn_rec_db.push(rdb);
                }
                LayerBatchPtrs::Full(qp) => {
                    let khist = self
                        .stream
                        .alloc_zeros::<bf16>(max_verify_rows * cfg.indexer_head_dim)?;
                    qsa_commit_table.push(qp.idx_tail_ptrs.device_ptr(&self.stream).0);
                    qsa_commit_table.push(khist.device_ptr(&self.stream).0);
                    qsa_idx_k_hist.push(khist);
                }
            }
        }
        let gdn_commit_ptrs = self.stream.clone_htod(&gdn_commit_table)?;
        let qsa_commit_ptrs = self.stream.clone_htod(&qsa_commit_table)?;
        let ple_x_hist = if has_ple {
            Some(self.stream.alloc_zeros::<bf16>(max_verify_rows * hc_h)?)
        } else {
            None
        };

        batch_rt.spec = Some(BatchSpecRuntime {
            max_draft,
            max_verify_rows,
            extra_mtp,
            mtp_qsa_ptrs,
            mtp_last_hyper_ptrs,
            mtp_idx_tail_ptrs,
            mtp_idx_tail_post0_ptrs,
            commit_stream,
            commit_done,
            commit_pending: false,
            commit_slot_ids_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            commit_base_pos_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            commit_token_ids_dev: self.stream.alloc_zeros::<u32>(max_verify_rows)?,
            gdn_raw_qkv_hist,
            gdn_rec_k,
            gdn_rec_v,
            gdn_rec_db,
            gdn_commit_ptrs,
            qsa_idx_k_hist,
            qsa_commit_ptrs,
            ple_x_hist,
            row_slot_ids_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_positions_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_rope_deltas_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_src_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            keep_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            row_starts_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            row_counts_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            root_tokens_dev: self.stream.alloc_zeros::<u32>(max_batch)?,
            draft_tokens_dev: self
                .stream
                .alloc_zeros::<u32>(MAX_QWEN4_DRAFT * max_batch)?,
            draft_tokens_host: PinnedBuf::zeros(&self.stream, MAX_QWEN4_DRAFT * max_batch)?,
            verify_preds_dev: self.stream.alloc_zeros::<u32>(max_verify_rows)?,
            verify_preds_host: PinnedBuf::zeros(&self.stream, max_verify_rows)?,
            verify_sample_out: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            verify_sample_host: PinnedBuf::zeros(&self.stream, max_verify_rows)?,
            verify_logits: None,
            verify_hyper: self.stream.alloc_zeros::<bf16>(max_verify_rows * hc_h)?,
            mtp_hyper_out: self.stream.alloc_zeros::<bf16>(max_batch * hc_h)?,
            mtp_preds_dev: self.stream.alloc_zeros::<u32>(max_batch)?,
            mtp_preds_host: PinnedBuf::zeros(&self.stream, max_batch)?,
            mtp_sample_out: self.stream.alloc_zeros::<i32>(max_batch)?,
            mtp_sample_host: PinnedBuf::zeros(&self.stream, max_batch)?,
            mtp_logits: None,
            verify_graphs: GraphCache::default(),
            mtp_step_graphs: GraphCache::default(),
        });
        Ok(())
    }

    /// Pre-allocates full-vocabulary BF16 logit buffers for non-greedy `step_batch_spec`
    /// (`verify_logits` + `mtp_logits`) before VMM pool lock-down so runtime sampling never
    /// competes for VRAM with the GPU KV pool.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn preallocate_batch_spec_logits(&mut self) -> anyhow::Result<()> {
        let vocab = self.config.vocab_size;
        if let Some(batch_rt) = &mut self.batch {
            let max_batch = batch_rt.max_batch;
            if let Some(spec) = &mut batch_rt.spec {
                let max_vrows = spec.max_verify_rows;
                if spec.verify_logits.is_none() {
                    spec.verify_logits = Some(self.stream.alloc_zeros::<bf16>(max_vrows * vocab)?);
                }
                if spec.mtp_logits.is_none() {
                    spec.mtp_logits = Some(self.stream.alloc_zeros::<bf16>(max_batch * vocab)?);
                }
            }
        }
        Ok(())
    }

    /// Maximum draft tokens per stream reserved for [`Self::step_batch_spec`] (`0` if unreserved).
    #[must_use]
    pub fn max_batch_spec_draft(&self) -> usize {
        self.batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .map_or(0, |s| s.max_draft)
    }

    /// Maximum total verify rows `batch * (k_draft + 1)` reserved for [`Self::step_batch_spec`].
    #[must_use]
    pub fn max_batch_spec_verify_rows(&self) -> usize {
        self.batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .map_or(0, |s| s.max_verify_rows)
    }

    /// Maximum concurrent sequences currently reserved for batched decoding (`1` if unreserved).
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.batch.as_ref().map_or(1, |b| b.max_batch)
    }

    /// Current token position of batch slot `slot` (`0..self.max_batch()`).
    #[must_use]
    pub fn slot_position(&self, slot: usize) -> usize {
        if slot == 0 {
            self.pos
        } else {
            self.batch
                .as_ref()
                .and_then(|b| b.extra_slots.get(slot - 1))
                .map_or(0, |s| s.pos)
        }
    }

    pub(super) fn reset_active_slot_layers(&mut self) -> anyhow::Result<()> {
        let eos = i64::from(self.config.primary_eos_id());
        self.stream.memset_zeros(&mut self.scratch.pos_dev)?;
        for state in &mut self.layers {
            match state {
                LayerState::Linear(g) => {
                    self.stream.memset_zeros(&mut g.conv)?;
                    g.recurrent.memset_zeros(&self.stream)?;
                }
                LayerState::Full(q) => {
                    self.stream.memset_zeros(&mut q.idx_tail)?;
                }
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            self.stream.memcpy_htod(&[eos, eos], &mut ple.token_hist)?;
            self.stream.memset_zeros(&mut ple.conv)?;
        }
        self.ple_hist_host = [eos, eos];
        self.pos = 0;
        self.rope_delta = 0;
        self.live_kv_key.clear();
        self.live_kv_rope_delta = 0;
        self.live_kv_mtp_pos = 0;
        Ok(())
    }

    /// Resets KV/GDN/PLE state of `slot` to position 0 without affecting other slots.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()` or any CUDA memset fails.
    pub fn reset_slot(&mut self, slot: usize) -> anyhow::Result<()> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            return self.reset();
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<()> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            let r = self.reset_active_slot_layers();
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            if let Some(spec) = batch_rt.spec.as_mut()
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                self.stream.memset_zeros(&mut emtp.state.idx_tail)?;
                self.stream.memset_zeros(&mut emtp.idx_tail_post0)?;
                emtp.pos = 0;
                emtp.prompt_lookup.reset();
            }
            r
        })();
        self.batch = Some(batch_rt);
        res
    }

    /// Collects `(device_ptr, byte_len, kind)` entries for every state buffer in the active slot in
    /// a deterministic order for zero-sync contiguous-slab prefix capture and live-slot KV-skip restore.
    pub(super) fn collect_active_prefix_regions(
        &self,
        pos: usize,
        mtp_pos: Option<usize>,
        include_dflash2: bool,
    ) -> (Vec<(u64, usize, PrefixRegionKind)>, usize) {
        let mut out = Vec::with_capacity(self.layers.len() * 4 + 32);
        for layer in &self.layers {
            match layer {
                LayerState::Linear(g) => {
                    out.push((
                        g.conv.device_ptr(&self.stream).0,
                        g.conv.len() * std::mem::size_of::<bf16>(),
                        PrefixRegionKind::Mutable,
                    ));
                    out.push((
                        g.recurrent.device_ptr(&self.stream),
                        g.recurrent.byte_len(),
                        PrefixRegionKind::Mutable,
                    ));
                }
                LayerState::Full(q) => {
                    q.append_regions(
                        &self.stream,
                        pos,
                        &self.config,
                        PrefixRegionKind::FullKv,
                        &mut out,
                    );
                }
            }
        }
        for p in self.ple_states.iter().flatten() {
            out.push((
                p.conv.device_ptr(&self.stream).0,
                p.conv.len() * std::mem::size_of::<bf16>(),
                PrefixRegionKind::Mutable,
            ));
        }
        if let (Some(m), Some(mp)) = (&self.mtp, mtp_pos) {
            m.state.append_regions(
                &self.stream,
                mp,
                &self.config,
                PrefixRegionKind::MtpKv,
                &mut out,
            );
            out.push((
                m.last_target_hyper.device_ptr(&self.stream).0,
                m.last_target_hyper.len() * std::mem::size_of::<bf16>(),
                PrefixRegionKind::Mutable,
            ));
        }
        let pre_df = out.len();
        if include_dflash2 && let Some(dflash2) = &self.dflash2 {
            let mut df_tmp = Vec::with_capacity(16);
            dflash2.append_regions(&self.stream, &mut df_tmp);
            for (ptr, bytes) in df_tmp {
                out.push((ptr, bytes, PrefixRegionKind::Mutable));
            }
        }
        let dflash2_regions = out.len() - pre_df;
        (out, dflash2_regions)
    }

    /// Snapshots the currently active slot (slot 0, or a swapped-in extra slot) at `self.pos`
    /// into a single contiguous GPU VRAM slab (`~1.5 TB/s` async `DtoD`) when VRAM allows, or a
    /// page-locked UVA host slab (`HostMapped` async DMA) when VRAM is tight.
    pub(super) fn capture_active_prefix_snapshot(
        &mut self,
        key: &[u32],
        raw_tokens: &[u32],
    ) -> anyhow::Result<Qwen4PrefixSnapshot> {
        const ALIGN: usize = 256;
        const GPU_PREFIX_RESERVE: usize = 512 << 20;

        let pos = self.pos;
        ensure!(
            pos > 0 && key.len() == pos && raw_tokens.len() == pos,
            "prefix snapshot length mismatch (pos={pos}, key={}, raw={})",
            key.len(),
            raw_tokens.len()
        );
        let mtp_pos = self.mtp.as_ref().map(|m| m.pos);
        let (src_regions, dflash2_regions) =
            self.collect_active_prefix_regions(pos, mtp_pos, self.dflash2.is_some());
        let mut regions = Vec::with_capacity(src_regions.len());
        let mut total_bytes = 0usize;
        for &(_, bytes, _) in &src_regions {
            let aligned = total_bytes.next_multiple_of(ALIGN);
            regions.push(SlabRegion {
                offset: aligned,
                bytes,
            });
            total_bytes = aligned + bytes;
        }
        let slab_bytes = total_bytes.max(ALIGN);

        // Prefer GPU VRAM when headroom allows (evicting older GPU slabs first so a new long
        // context reuses their VRAM without spilling to PCIe); fall back to page-locked host RAM.
        let mut use_device = self
            .stream
            .context()
            .mem_get_info()
            .is_ok_and(|(free, _)| free >= slab_bytes.saturating_add(GPU_PREFIX_RESERVE));
        if !use_device
            && let Some(c) = &mut self.prefix_cache
            && c.evict_device_entries() > 0
        {
            self.stream.synchronize()?;
            use_device = self
                .stream
                .context()
                .mem_get_info()
                .is_ok_and(|(free, _)| free >= slab_bytes.saturating_add(GPU_PREFIX_RESERVE));
        }

        let slab = if use_device {
            // SAFETY: every region in `slab` is overwritten by `copy_uva_bytes_async` below before
            // any restore reads it.
            match unsafe { self.stream.alloc::<u8>(slab_bytes) } {
                Ok(dev) => PrefixSlab::Device(dev),
                Err(_) => {
                    // SAFETY: overwritten by `copy_uva_bytes_async` below before any read.
                    PrefixSlab::PinnedHost(unsafe {
                        HostMapped::alloc_uninit(&self.stream, slab_bytes)?
                    })
                }
            }
        } else {
            // SAFETY: overwritten by `copy_uva_bytes_async` below before any read.
            PrefixSlab::PinnedHost(unsafe { HostMapped::alloc_uninit(&self.stream, slab_bytes)? })
        };

        self.stream.context().bind_to_thread()?;
        let slab_base = slab.device_ptr(&self.stream);
        for (&(src_ptr, bytes, _), reg) in src_regions.iter().zip(&regions) {
            // SAFETY: `src_ptr` and `slab_base + reg.offset` are valid, disjoint UVA spans for
            // `bytes` live on `self.stream`.
            unsafe {
                copy_uva_bytes_async(
                    &self.stream,
                    src_ptr,
                    slab_base + u64::try_from(reg.offset)?,
                    bytes,
                )?;
            }
        }

        Ok(Qwen4PrefixSnapshot::new(
            key.to_vec(),
            raw_tokens.to_vec(),
            pos,
            self.rope_delta,
            self.ple_hist_host,
            mtp_pos,
            dflash2_regions,
            regions,
            slab,
            slab_bytes,
        ))
    }

    /// Restores a contiguous-slab prefix snapshot into the currently active slot via async UVA
    /// copies (`~1.5 TB/s` DtoD for GPU slabs, full PCIe DMA for pinned host slabs) and maps VMM
    /// pages up to `target_positions`.
    pub(super) fn restore_active_prefix_snapshot(
        &mut self,
        snap: &Qwen4PrefixSnapshot,
        target_positions: usize,
    ) -> anyhow::Result<()> {
        self.ensure_active_mapped(target_positions)?;
        if let (Some(m), Some(mp)) = (&mut self.mtp, snap.mtp_pos) {
            m.state
                .ensure_mapped(mp.max(1), &self.config, &self.stream)?;
        }
        let include_dflash2 = self.dflash2.is_some() && snap.dflash2_regions > 0;
        let (dst_regions, df_count) =
            self.collect_active_prefix_regions(snap.pos, snap.mtp_pos, include_dflash2);
        let snap_slice = if include_dflash2 {
            ensure!(
                df_count == snap.dflash2_regions && dst_regions.len() == snap.regions.len(),
                "prefix snapshot region count mismatch ({} != {})",
                dst_regions.len(),
                snap.regions.len()
            );
            &snap.regions[..]
        } else {
            let base_len = snap.regions.len().saturating_sub(snap.dflash2_regions);
            ensure!(
                dst_regions.len() == base_len,
                "prefix snapshot base region count mismatch ({} != {base_len})",
                dst_regions.len()
            );
            &snap.regions[..base_len]
        };
        self.stream.context().bind_to_thread()?;
        let kv_live = self.live_kv_key.len() >= snap.pos
            && self.live_kv_rope_delta == snap.rope_delta
            && self.live_kv_key[..snap.pos] == snap.key[..snap.pos];
        let mtp_kv_live = kv_live && snap.mtp_pos.is_some_and(|mp| self.live_kv_mtp_pos >= mp);
        let slab_base = snap.slab.device_ptr(&self.stream);
        for (&(dst_ptr, dst_bytes, kind), reg) in dst_regions.iter().zip(snap_slice) {
            ensure!(
                dst_bytes == reg.bytes,
                "prefix snapshot region byte length mismatch ({dst_bytes} != {})",
                reg.bytes
            );
            if (kind == PrefixRegionKind::FullKv && kv_live)
                || (kind == PrefixRegionKind::MtpKv && mtp_kv_live)
            {
                continue;
            }
            // SAFETY: `slab_base + reg.offset` and `dst_ptr` are valid, disjoint UVA spans for
            // `reg.bytes` live on `self.stream`.
            unsafe {
                copy_uva_bytes_async(
                    &self.stream,
                    slab_base + u64::try_from(reg.offset)?,
                    dst_ptr,
                    reg.bytes,
                )?;
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            self.stream
                .memcpy_htod(&snap.ple_hist_host, &mut ple.token_hist)?;
        }
        self.ple_hist_host = snap.ple_hist_host;
        self.pos = snap.pos;
        self.rope_delta = snap.rope_delta;
        let pos_i32 = i32::try_from(self.pos)?;
        self.stream
            .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
        if let Some(m) = &mut self.mtp {
            if let Some(mp) = snap.mtp_pos {
                m.pos = mp;
                m.pending_t1 = None;
                m.prompt_lookup.restore_prefix(&snap.raw_tokens);
                let mtp_pos_i32 = i32::try_from(m.pos)?;
                self.stream
                    .memcpy_htod(&[mtp_pos_i32, self.rope_delta], &mut m.pos_dev)?;
                self.stream
                    .memcpy_htod(&[pos_i32, self.rope_delta], &mut m.sample_pos_dev)?;
            } else {
                m.reset(&self.stream)?;
            }
        }
        if include_dflash2 && let Some(dflash2) = &mut self.dflash2 {
            dflash2.restore_compact_head(&self.stream, &self.weights.lm_head, &snap.raw_tokens)?;
        }
        Ok(())
    }

    /// Prefills the active slot (`slot 0` or a swapped-in extra slot) using `self.prefix_cache`
    /// when available, restoring the longest matching prefix and capturing new snapshots at
    /// `save_points` with zero extra token compute.
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates prefix cache restore, media rebasing, segmented prefill, and snapshot saves"
    )]
    pub(super) fn prefill_active_cached(
        &mut self,
        tokens: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Sampling,
        reset_mtp: bool,
    ) -> anyhow::Result<BatchPrefillResult> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        if self.prefix_cache.is_none() || key.len() != tokens.len() {
            self.reset_active_slot_layers()?;
            if reset_mtp && let Some(mtp) = self.mtp.as_mut() {
                mtp.reset(&self.stream)?;
            }
            if let Some(dflash2) = self.dflash2.as_mut() {
                dflash2.reset(&self.stream, &self.weights.lm_head)?;
            }
            let (first_token, vision_seconds, vision_cached) =
                self.prefill_sampled_multimodal(tokens, media, sampling)?;
            self.slot0_active = true;
            return Ok(BatchPrefillResult {
                first_token,
                cached_tokens: 0,
                vision_seconds,
                vision_cached,
            });
        }

        let straddles_media = |cut: usize| {
            media
                .iter()
                .any(|m| m.offset < cut && cut < m.offset + m.image.tokens())
        };

        // 1. Look up longest cached prefix strictly shorter than `tokens.len()`.
        let mut cached_len = 0usize;
        let mut cache = self.prefix_cache.take();
        if let Some(c) = cache.as_mut() {
            let mut max_len = tokens.len().saturating_sub(1);
            while max_len > 0 {
                let Some(idx) = c.find_longest(key, max_len) else {
                    break;
                };
                let candidate_len = c.get(idx).pos;
                if straddles_media(candidate_len) {
                    max_len = candidate_len.saturating_sub(1);
                    continue;
                }
                // Check MTP / DFlash 2 presence compatibility.
                if (self.mtp.is_some() && c.get(idx).mtp_pos.is_none())
                    || (self.dflash2.is_some() && c.get(idx).dflash2_regions == 0)
                {
                    max_len = candidate_len.saturating_sub(1);
                    continue;
                }
                let snap = c.get(idx);
                self.restore_active_prefix_snapshot(snap, tokens.len())?;
                cached_len = candidate_len;
                break;
            }
        }
        self.prefix_cache = cache;

        if cached_len == 0 {
            self.reset_active_slot_layers()?;
            if reset_mtp && let Some(mtp) = self.mtp.as_mut() {
                mtp.reset(&self.stream)?;
            }
            if let Some(dflash2) = self.dflash2.as_mut() {
                dflash2.reset(&self.stream, &self.weights.lm_head)?;
            }
        }

        // Media entirely inside `0..cached_len` need neither vision encoding nor prefill.
        let mut vision_cached = media
            .iter()
            .filter(|m| m.offset + m.image.tokens() <= cached_len)
            .count();

        // 2. Collect sorted, valid save points strictly inside `cached_len..tokens.len()`.
        // Skip redundant re-captures when a warm prefix hit is already within 128 tokens of a
        // save point (re-prefilling <128 delta tokens costs <1 ms, whereas allocating and copying
        // a multi-GiB snapshot on every short turn adds 15–30 ms to warm TTFT).
        let min_save = if cached_len > 0 {
            cached_len.saturating_add(128)
        } else {
            1
        };
        let mut stops: Vec<usize> = save_points
            .iter()
            .copied()
            .filter(|&p| p >= min_save && p < tokens.len() && !straddles_media(p))
            .collect();
        stops.sort_unstable();
        stops.dedup();
        stops.push(tokens.len());

        let mut cur = cached_len;
        let mut vision_seconds = 0.0f64;
        let mut first_token = 0u32;
        for (si, &end) in stops.iter().enumerate() {
            let is_final = si + 1 == stops.len();
            let seg_tokens = &tokens[cur..end];
            let seg_media: Vec<BatchMedia<'_>> = media
                .iter()
                .filter(|m| m.offset >= cur && m.offset + m.image.tokens() <= end)
                .map(|m| BatchMedia {
                    offset: m.offset - cur,
                    image: m.image,
                })
                .collect();
            let seg_sampling = if is_final { sampling } else { Sampling::GREEDY };
            let (tok, vis_s, vis_c) =
                self.prefill_sampled_multimodal(seg_tokens, &seg_media, seg_sampling)?;
            vision_seconds += vis_s;
            vision_cached += vis_c;
            first_token = tok;
            cur = end;

            if !is_final
                && let Ok(snap) = self.capture_active_prefix_snapshot(&key[..end], &tokens[..end])
                && let Some(c) = &mut self.prefix_cache
            {
                c.insert(snap);
            }
        }

        self.live_kv_key.clear();
        self.live_kv_key.extend_from_slice(key);
        self.live_kv_rope_delta = self.rope_delta;
        self.live_kv_mtp_pos = self.mtp.as_ref().map_or(0, |m| m.pos);
        self.slot0_active = true;

        Ok(BatchPrefillResult {
            first_token,
            cached_tokens: cached_len,
            vision_seconds,
            vision_cached,
        })
    }

    /// Prefills `slot` with prefix-cache lookup and snapshot capture at `save_points`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity,
    /// `media` is non-empty without an attached vision tower, or any CUDA kernel fails.
    pub fn prefill_slot_cached(
        &mut self,
        slot: usize,
        tokens: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Sampling,
    ) -> anyhow::Result<BatchPrefillResult> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            // DMTP layer 4 uses full BF16 attention; beyond 16K tokens bundled/external MTP is
            // faster while keeping DMTP (~4.7 tok/rd) on <=16K prompts.
            let skip_long_dmtp = self
                .dflash2
                .as_ref()
                .is_some_and(|d| d.weights.has_full_attention())
                && self.has_mtp()
                && tokens.len() > 16_384;
            let saved_dflash2 = if skip_long_dmtp {
                self.dflash2.take()
            } else {
                None
            };
            let res = self.prefill_active_cached(tokens, key, media, save_points, sampling, true);
            if let Some(df) = saved_dflash2 {
                self.dflash2 = Some(df);
            }
            self.dflash2_slot0_valid = self.dflash2.is_some() && !skip_long_dmtp;
            return res;
        }
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        // Reclaim any lazily retained idle slots before taking `self.batch` out for swap.
        if let Some(batch_rt) = &self.batch
            && let Some(extra) = batch_rt.extra_slots.get(slot - 1)
        {
            let em = batch_rt
                .spec
                .as_ref()
                .and_then(|sp| sp.extra_mtp.get(slot - 1))
                .map(|m| &m.state);
            let (ng, nh) = Self::layers_needed_pages(&extra.layers, em, tokens.len(), &self.config);
            if ng > 0 || nh > 0 {
                self.reclaim_idle_slots_if_needed(ng, nh, Some(slot))?;
            }
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let swap_mtp = batch_rt.spec.is_some() && self.mtp.is_some();
        let saved_mtp = if swap_mtp { None } else { self.mtp.take() };
        let saved_dflash2 = self.dflash2.take();
        let res = (|| -> anyhow::Result<BatchPrefillResult> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            let mut saved_pending_t1 = None;
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                saved_pending_t1 = mtp.pending_t1.take();
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
            }
            let r = self.prefill_active_cached(tokens, key, media, save_points, sampling, swap_mtp);
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
                mtp.pending_t1 = saved_pending_t1;
            }
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            r
        })();
        self.dflash2 = saved_dflash2;
        if let Some(m) = saved_mtp {
            self.mtp = Some(m);
        }
        self.batch = Some(batch_rt);
        res
    }

    /// Resets `slot`, prefills `tokens` using the full prefill pipeline, and returns the first
    /// generated token drawn with `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity, or
    /// any CUDA kernel fails.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        sampling: Sampling,
    ) -> anyhow::Result<u32> {
        let (tok, _, _) = self.prefill_slot_multimodal(slot, tokens, &[], sampling)?;
        Ok(tok)
    }

    /// Resets `slot`, prefills a multimodal prompt (`tokens` + `media`), and returns
    /// `(first_token, vision_encode_seconds, vision_cache_hits)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity,
    /// `media` is non-empty without an attached vision tower, or any CUDA kernel fails.
    pub fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Sampling,
    ) -> anyhow::Result<(u32, f64, usize)> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            self.reset()?;
            let res = self.prefill_sampled_multimodal(tokens, media, sampling)?;
            self.slot0_active = true;
            return Ok(res);
        }
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        if let Some(batch_rt) = &self.batch
            && let Some(extra) = batch_rt.extra_slots.get(slot - 1)
        {
            let em = batch_rt
                .spec
                .as_ref()
                .and_then(|sp| sp.extra_mtp.get(slot - 1))
                .map(|m| &m.state);
            let (ng, nh) = Self::layers_needed_pages(&extra.layers, em, tokens.len(), &self.config);
            if ng > 0 || nh > 0 {
                self.reclaim_idle_slots_if_needed(ng, nh, Some(slot))?;
            }
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let swap_mtp = batch_rt.spec.is_some() && self.mtp.is_some();
        let saved_mtp = if swap_mtp { None } else { self.mtp.take() };
        let saved_dflash2 = self.dflash2.take();
        let res = (|| -> anyhow::Result<(u32, f64, usize)> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            let mut saved_pending_t1 = None;
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                saved_pending_t1 = mtp.pending_t1.take();
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
            }
            let r = (|| -> anyhow::Result<(u32, f64, usize)> {
                self.reset_active_slot_layers()?;
                if swap_mtp && let Some(mtp) = self.mtp.as_mut() {
                    mtp.reset(&self.stream)?;
                }
                let out = self.prefill_sampled_multimodal(tokens, media, sampling)?;
                self.slot0_active = true;
                Ok(out)
            })();
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
                mtp.pending_t1 = saved_pending_t1;
            }
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            r
        })();
        if !swap_mtp {
            self.mtp = saved_mtp;
        }
        self.dflash2 = saved_dflash2;
        self.batch = Some(batch_rt);
        res
    }

    /// Runs one batched decode step across `slots` (`1..=max_batch` distinct active slots), using
    /// a captured per-batch-size CUDA graph, and returns the next token ID for each slot.
    ///
    /// Guarantees 100% bit-exact parity with single-stream [`Self::step`] / [`Self::step_sampled`].
    ///
    /// # Errors
    ///
    /// Returns an error if `slots`, `tokens`, and `samplings` lengths differ, any slot is
    /// duplicated or out of range, capacity is exceeded, or any CUDA operation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "validates slots, uploads compact metadata, replays captured graph, and samples all batch rows"
    )]
    pub fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        self.wait_batch_spec_commit()?;
        let batch = slots.len();
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&batch),
            "step_batch requires 1..={MAX_QWEN4_BATCH} slots, got {batch}"
        );
        ensure!(
            tokens.len() == batch && samplings.len() == batch,
            "step_batch length mismatch: slots={batch}, tokens={}, samplings={}",
            tokens.len(),
            samplings.len()
        );
        if batch == 1 && slots[0] == 0 {
            return Ok(vec![self.step_sampled(tokens[0], samplings[0])?]);
        }

        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<Vec<u32>> {
            ensure!(
                batch <= batch_rt.max_batch,
                "step_batch batch={batch} exceeds reserved max_batch={}",
                batch_rt.max_batch
            );
            let mut seen = [false; MAX_QWEN4_BATCH];
            let mut slot_ids_h = [0i32; MAX_QWEN4_BATCH];
            let mut positions_h = [0i32; MAX_QWEN4_BATCH];
            let mut rope_deltas_h = [0i32; MAX_QWEN4_BATCH];
            let mut any_sparse = false;
            for (i, &s) in slots.iter().enumerate() {
                ensure!(
                    s < batch_rt.max_batch,
                    "slot {s} out of range (max_batch={})",
                    batch_rt.max_batch
                );
                ensure!(!seen[s], "duplicate slot {s} in step_batch");
                seen[s] = true;
                let (pos, rdelta) = if s == 0 {
                    (self.pos, self.rope_delta)
                } else {
                    (
                        batch_rt.extra_slots[s - 1].pos,
                        batch_rt.extra_slots[s - 1].rope_delta,
                    )
                };
                ensure!(
                    pos < self.capacity,
                    "slot {s} position {pos} reached capacity {}",
                    self.capacity
                );
                if (pos + 1) > self.config.indexer_budget {
                    any_sparse = true;
                }
                slot_ids_h[i] = i32::try_from(s)?;
                positions_h[i] = i32::try_from(pos)?;
                rope_deltas_h[i] = rdelta;
            }

            Self::ensure_batch_slots_mapped(
                self.kv_pools.as_ref(),
                &self.config,
                &self.stream,
                self.capacity,
                &mut self.layers,
                self.pos,
                self.slot0_active,
                &mut self.live_kv_key,
                &mut self.live_kv_mtp_pos,
                None,
                &mut batch_rt.extra_slots,
                None,
                slots,
                1,
            )?;

            let all_greedy = samplings.iter().all(Sampling::is_greedy);
            let need_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (batch > 32 && !self.weights.lm_head.is_nvfp4());
            if need_logits
                && batch_rt
                    .batch_logits
                    .as_ref()
                    .is_none_or(|b| b.len() < batch * self.config.vocab_size)
            {
                batch_rt.batch_logits = Some(
                    self.stream
                        .alloc_zeros::<bf16>(batch_rt.max_batch * self.config.vocab_size)?,
                );
            }

            if self.has_mmap_ple() {
                let slot_hists: Vec<[i64; 2]> = slots
                    .iter()
                    .map(|&s| {
                        if s == 0 {
                            self.ple_hist_host
                        } else {
                            batch_rt.extra_slots[s - 1].ple_hist_host
                        }
                    })
                    .collect();
                self.stage_ple_batch(tokens, &slot_hists)?;
            }
            let mut tok_view = self.scratch.token_ids.slice_mut(..batch);
            self.stream.memcpy_htod(tokens, &mut tok_view)?;
            let mut slot_view = batch_rt.slot_ids_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&slot_ids_h[..batch], &mut slot_view)?;
            let mut pos_view = batch_rt.positions_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&positions_h[..batch], &mut pos_view)?;
            let mut rd_view = batch_rt.rope_deltas_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&rope_deltas_h[..batch], &mut rd_view)?;

            let gkey = (batch, any_sparse, all_greedy);
            if !batch_rt.graphs.contains_key(&gkey) {
                let label = format!("qwen4_batch_b{batch}_{any_sparse}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_batch_with(&mut batch_rt, batch, None, any_sparse, all_greedy)
                })
                .with_context(|| format!("capturing {label}"))?;
                if batch_rt.graphs.len() >= MAX_BATCH_GRAPHS {
                    batch_rt.graphs.clear();
                }
                batch_rt.graphs.insert(gkey, graph);
            }
            batch_rt.graphs.launch(&gkey)?;

            // Advance host-side positions and PLE token history trackers.
            for (i, &s) in slots.iter().enumerate() {
                if s == 0 {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prompt_lookup.observe_one(tokens[i]);
                    }
                    self.pos += 1;
                    self.ple_hist_host = [self.ple_hist_host[1], i64::from(tokens[i])];
                } else {
                    let ex = &mut batch_rt.extra_slots[s - 1];
                    ex.pos += 1;
                    ex.ple_hist_host = [ex.ple_hist_host[1], i64::from(tokens[i])];
                }
            }

            if all_greedy {
                let mut out = vec![0u32; batch];
                self.stream
                    .memcpy_dtoh(&batch_rt.next_tokens_dev.slice(..batch), &mut out)?;
                self.stream.synchronize()?;
                Ok(out)
            } else {
                let pairs: Vec<(Sampling, usize)> = (0..batch)
                    .map(|i| (samplings[i], usize::try_from(positions_h[i]).unwrap_or(0)))
                    .collect();
                self.sample_bufs.upload(&self.stream, &pairs)?;
                let logits = batch_rt
                    .batch_logits
                    .as_ref()
                    .expect("batch_logits allocated above");
                self.sample.run_bf16(
                    &self.stream,
                    &logits.slice(..batch * self.config.vocab_size),
                    self.config.vocab_size,
                    self.config.vocab_size,
                    0.0,
                    &mut self.sample_bufs,
                    &mut batch_rt.batch_sample_out.slice_mut(..batch),
                )?;
                let mut raw = vec![0i32; batch];
                self.stream
                    .memcpy_dtoh(&batch_rt.batch_sample_out.slice(..batch), &mut raw)?;
                self.stream.synchronize()?;
                raw.into_iter().map(|v| Ok(u32::try_from(v)?)).collect()
            }
        })();
        self.batch = Some(batch_rt);
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass batched layer sequence keeps CUDA graph capture order explicit"
    )]
    pub(super) fn forward_batch_with(
        &mut self,
        batch_rt: &mut BatchRuntime,
        batch: usize,
        verify_w: Option<usize>,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let rows = batch * verify_w.unwrap_or(1);
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());

        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        let mut hyper_normed_ready = false;
        let mut hyper_prequant_ready = false;
        let mut hyper_inj_ready = false;
        let mut hyper_inv_rms_ready = false;
        let fuse_hc_batch = rows > 64 && h == 2048 && cfg.hc_count == 4;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = 0.85;
        let attn_prefetch_rate = prefetch_rate;
        let enable_prefetch = !crate::gpu::is_sm89_mode() && rows <= 2 && verify_w.is_none();
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            // Optional PLE layer (layer 1).
            if let (Some(ple_w), Some(hist_ptrs), Some(conv_ptrs)) = (
                &lw.ple,
                batch_rt.ple_hist_ptrs[l].as_ref(),
                batch_rt.ple_conv_ptrs[l].as_ref(),
            ) {
                match (&ple_w.ngram_table, verify_w) {
                    (PleNgramTable::Fp8 { data, weight_scale }, Some(w)) => {
                        self.ops.ple_gather_fp8_batch_verify(
                            &self.stream,
                            data.slice(),
                            *weight_scale,
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            batch,
                            w,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Bf16 { data }, Some(w)) => {
                        self.ops.ple_gather_bf16_batch_verify(
                            &self.stream,
                            data.slice(),
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            batch,
                            w,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Fp8 { data, weight_scale }, None) => {
                        self.ops.ple_gather_fp8_batch(
                            &self.stream,
                            data.slice(),
                            *weight_scale,
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Bf16 { data }, None) => {
                        self.ops.ple_gather_bf16_batch(
                            &self.stream,
                            data.slice(),
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::MmapFp8 { weight_scale, .. }, _) => {
                        let Some(PleStage::Fp8(buf)) = &self.ple_stage else {
                            bail!("missing FP8 PLE staging buffer for mmap PLE table");
                        };
                        self.ops.ple_dequant_staged_fp8(
                            &self.stream,
                            buf.slice(),
                            *weight_scale,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows * cfg.ple_dim(),
                        )?;
                    }
                    (
                        PleNgramTable::MmapBf16 { .. }
                        | PleNgramTable::MmapHint4XL { .. }
                        | PleNgramTable::MmapNvfp4 { .. },
                        _,
                    ) => {
                        let Some(PleStage::Bf16(buf)) = &self.ple_stage else {
                            bail!("missing BF16 PLE staging buffer for mmap PLE table");
                        };
                        self.ops.ple_copy_staged_bf16(
                            &self.stream,
                            buf.slice(),
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows * cfg.ple_dim(),
                        )?;
                    }
                }
                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                if let Some(w) = verify_w {
                    let ple_x_hist = batch_rt
                        .spec
                        .as_mut()
                        .and_then(|s| s.ple_x_hist.as_mut())
                        .context("ple_x_hist missing in batch spec runtime")?;
                    self.ops.ple_dilated_conv_add_batch_verify(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.conv_qkv.slice(..rows * hc_h),
                        &self.scratch.hc_up.slice(..rows * hc_h),
                        &ple_w.conv1d,
                        conv_ptrs,
                        &batch_rt.slot_ids_dev,
                        ple_x_hist,
                        batch,
                        w,
                        hc_h,
                    )?;
                } else {
                    self.ops.ple_dilated_conv_add_batch(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.conv_qkv.slice(..rows * hc_h),
                        &self.scratch.hc_up.slice(..rows * hc_h),
                        &ple_w.conv1d,
                        conv_ptrs,
                        &batch_rt.slot_ids_dev,
                        rows,
                        hc_h,
                    )?;
                }
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
                hyper_prequant_ready,
                hyper_inj_ready,
                hyper_inv_rms_ready,
            )?;

            match (&lw.attn, &batch_rt.layer_ptrs[l]) {
                (
                    Qwen4AttnWeights::Linear(gdn),
                    LayerBatchPtrs::Linear {
                        conv_ptrs,
                        rec_ptrs,
                    },
                ) => {
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            // Keep an unbroken PDL chain `hc_up_mix -> linear_fp8_k2048 (qkv+z)`
                            // on `self.stream`, then fork tiny 8-CTA `a/b` (`256 KB`) onto
                            // `aux_stream` to overlap with `gdn_conv1d_silu_batch` (`mixed` stays
                            // live until the next `run_hc_inner`).
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if h == 2048 && rows <= 128 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            } else {
                                self.linear.gemm_bf16(
                                    &self.stream,
                                    &mut [
                                        Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                        Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                    ],
                                    rows,
                                )?;
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    if let Some(w) = verify_w {
                        let spec = batch_rt
                            .spec
                            .as_mut()
                            .context("batch spec runtime missing")?;
                        self.ops.gdn_conv1d_silu_batch_verify(
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * conv_dim),
                            &gdn.conv1d,
                            conv_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut spec.gdn_raw_qkv_hist[gdn_idx],
                            &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                            batch,
                            w,
                            conv_dim,
                        )?;
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        self.ops.gdn_recurrence_verify_record_batch(
                            &self.stream,
                            &self.scratch.conv_qkv.slice(..rows * conv_dim),
                            &self.scratch.b_in.slice(..rows * nv),
                            &self.scratch.a_in.slice(..rows * nv),
                            &gdn.a_log,
                            &gdn.dt_bias,
                            rec_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut spec.gdn_rec_k[gdn_idx],
                            &mut spec.gdn_rec_v[gdn_idx],
                            &mut spec.gdn_rec_db[gdn_idx],
                            &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                            batch,
                            w,
                            cfg.linear_num_key_heads,
                            nv,
                            self.gdn_state_mode.kernel_fmt(),
                        )?;
                    } else {
                        self.ops.gdn_conv1d_silu_batch(
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * conv_dim),
                            &gdn.conv1d,
                            conv_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                            rows,
                            conv_dim,
                        )?;
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        match self.gdn_state_mode {
                            Qwen4GdnStateMode::F32 => self.ops.gdn_recurrence_batch(
                                &self.stream,
                                &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                &self.scratch.b_in.slice(..rows * nv),
                                &self.scratch.a_in.slice(..rows * nv),
                                &gdn.a_log,
                                &gdn.dt_bias,
                                rec_ptrs,
                                &batch_rt.slot_ids_dev,
                                &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                rows,
                                cfg.linear_num_key_heads,
                                nv,
                            )?,
                            Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => {
                                self.ops.gdn_recurrence_batch_u16(
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                    &self.scratch.b_in.slice(..rows * nv),
                                    &self.scratch.a_in.slice(..rows * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    rec_ptrs,
                                    &batch_rt.slot_ids_dev,
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                    rows,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    self.gdn_state_mode == Qwen4GdnStateMode::Bf16,
                                )?;
                            }
                            Qwen4GdnStateMode::Fp8 => {
                                self.ops.gdn_recurrence_batch_fp8(
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                    &self.scratch.b_in.slice(..rows * nv),
                                    &self.scratch.a_in.slice(..rows * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    rec_ptrs,
                                    &batch_rt.slot_ids_dev,
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                    rows,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            }
                        }
                    }
                    gdn_idx += 1;
                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    {
                        let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].linear_attn_out_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerBatchPtrs::Full(qsa_ptrs)) => {
                    {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                        let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                        let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                        let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut() {
                        let ll = &lora.layers[l];
                        if let Some(pair) = ll.q_proj.as_ref() {
                            Self::apply_lora_pair(
                                &self.stream,
                                &self.linear,
                                &self.ops,
                                &mut lora.scratch,
                                pair,
                                &self.scratch.mixed,
                                &mut self.scratch.qkv,
                                rows,
                            )?;
                        }
                        if let Some(pair) = ll.k_proj.as_ref() {
                            Self::apply_lora_pair(
                                &self.stream,
                                &self.linear,
                                &self.ops,
                                &mut lora.scratch,
                                pair,
                                &self.scratch.mixed,
                                &mut self.scratch.k_proj,
                                rows,
                            )?;
                        }
                        if let Some(pair) = ll.v_proj.as_ref() {
                            Self::apply_lora_pair(
                                &self.stream,
                                &self.linear,
                                &self.ops,
                                &mut lora.scratch,
                                pair,
                                &self.scratch.mixed,
                                &mut self.scratch.v_proj,
                                rows,
                            )?;
                        }
                    }

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &qsa.o_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    let idx_fp8 = self.indexer_mode.is_fp8();
                    if let Some(w) = verify_w {
                        let spec = batch_rt
                            .spec
                            .as_mut()
                            .context("batch spec runtime missing")?;
                        self.ops.qsa_indexer_update_k_batch_verify(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_k_norm,
                            &qsa_ptrs.idx_tail_ptrs,
                            &qsa_ptrs.k_comp_ptrs,
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            Some(&batch_rt.rope_deltas_dev),
                            &mut spec.qsa_idx_k_hist[qsa_idx],
                            batch,
                            w,
                            eps,
                            rope_theta,
                            idx_fp8,
                        )?;
                        if run_select {
                            self.ops.qsa_indexer_select_only_batch(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &mut self.scratch.q_idx,
                                &qsa_ptrs.k_comp_ptrs,
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &spec.row_slot_ids_dev,
                                &spec.row_positions_dev,
                                Some(&spec.row_rope_deltas_dev),
                                rows,
                                group_budget,
                                self.scratch.max_groups,
                                eps,
                                rope_theta,
                                idx_fp8,
                            )?;
                        }
                    } else {
                        self.ops.qsa_indexer_batch(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &qsa_ptrs.idx_tail_ptrs,
                            &qsa_ptrs.k_comp_ptrs,
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            Some(&batch_rt.rope_deltas_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                            idx_fp8,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    qsa_idx += 1;

                    let (row_slots_dev, row_pos_dev, row_rd_dev) = if verify_w.is_some() {
                        let spec = batch_rt
                            .spec
                            .as_ref()
                            .context("batch spec runtime missing")?;
                        (
                            &spec.row_slot_ids_dev,
                            &spec.row_positions_dev,
                            &spec.row_rope_deltas_dev,
                        )
                    } else {
                        (
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            &batch_rt.rope_deltas_dev,
                        )
                    };

                    match &qsa_ptrs.kv {
                        QsaKvBatchPtrs::Bf16 { k_ptrs, v_ptrs } => {
                            self.ops.qsa_prep_kv_batch(
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                k_ptrs,
                                v_ptrs,
                                row_slots_dev,
                                row_pos_dev,
                                Some(row_rd_dev),
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                            if run_select {
                                self.stream.wait(&self.join_event)?;
                            }
                            self.ops.qsa_attention_batch(
                                &self.stream,
                                &self.scratch.z_or_q.slice(..rows * q_dim),
                                &self.scratch.core_or_gate.slice(..rows * q_dim),
                                k_ptrs,
                                v_ptrs,
                                &self.scratch.selected_groups,
                                &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                row_slots_dev,
                                row_pos_dev,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                group_budget,
                            )?;
                        }
                        QsaKvBatchPtrs::Quant {
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            nvfp4,
                        } => {
                            if *nvfp4 {
                                self.ops.qsa_prep_kv_nvfp4_batch(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                                    &self.scratch.k_proj.slice(..rows * kv_dim),
                                    &self.scratch.v_proj.slice(..rows * kv_dim),
                                    &qsa.q_norm,
                                    &qsa.k_norm,
                                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    row_slots_dev,
                                    row_pos_dev,
                                    Some(row_rd_dev),
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    eps,
                                    rope_theta,
                                )?;
                            } else {
                                self.ops.qsa_prep_kv_fp8_batch(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                                    &self.scratch.k_proj.slice(..rows * kv_dim),
                                    &self.scratch.v_proj.slice(..rows * kv_dim),
                                    &qsa.q_norm,
                                    &qsa.k_norm,
                                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    row_slots_dev,
                                    row_pos_dev,
                                    Some(row_rd_dev),
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    eps,
                                    rope_theta,
                                )?;
                            }
                            if run_select {
                                self.stream.wait(&self.join_event)?;
                            }
                            let split = self.scratch.qsa_split.as_mut().context(
                                "qsa_split scratch required for quantized batched decode",
                            )?;
                            if *nvfp4 {
                                self.ops.qsa_attention_nvfp4_split_batch(
                                    &self.stream,
                                    &self.scratch.z_or_q.slice(..rows * q_dim),
                                    &self.scratch.core_or_gate.slice(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    &self.scratch.selected_groups,
                                    split,
                                    &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                    row_slots_dev,
                                    row_pos_dev,
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    group_budget,
                                )?;
                            } else {
                                self.ops.qsa_attention_fp8_split_batch(
                                    &self.stream,
                                    &self.scratch.z_or_q.slice(..rows * q_dim),
                                    &self.scratch.core_or_gate.slice(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    &self.scratch.selected_groups,
                                    split,
                                    &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                    row_slots_dev,
                                    row_pos_dev,
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    group_budget,
                                    matches!(self.kv_mode, Qwen4KvMode::Fp8Host),
                                )?;
                            }
                        }
                    }

                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].o_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                    if !run_select {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and batch pointer types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            let (mlp_prequant, mlp_inj_ready, mlp_inv_rms_ready) = if fuse_hc_batch {
                let want_quant =
                    self.linear.supports_mxfp8_prequant() && lw.mlp_hc.input_mix_down.is_fp8();
                let skip_hn =
                    !crate::gpu::is_sm89_mode() && want_quant && lw.mlp_hc.block_inject.is_some();
                let inj = lw
                    .mlp_hc
                    .block_inject
                    .as_ref()
                    .map(|w| (w, &mut self.scratch.hc_inj_logits));
                let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                if want_quant {
                    let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                    let (xq, xs) = &mut slots[0];
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        (!skip_hn).then_some(&mut hn_slice),
                        skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                        Some((xq, xs)),
                        inj,
                        rows,
                        eps,
                    )?;
                    (true, lw.mlp_hc.block_inject.is_some(), skip_hn)
                } else {
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        Some(&mut hn_slice),
                        None,
                        None,
                        inj,
                        rows,
                        eps,
                    )?;
                    (false, lw.mlp_hc.block_inject.is_some(), false)
                }
            } else {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    &lw.mlp_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                (false, false, false)
            };

            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
                mlp_prequant,
                mlp_inj_ready,
                mlp_inv_rms_ready,
            )?;

            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    prefetch_dense_list(
                        &self.linear.linear,
                        &self.stream,
                        &[
                            &next_lw.attn_hc.input_mix_down,
                            &next_lw.attn_hc.input_mix_up,
                        ],
                        Pace::Rate(prefetch_rate * 0.8),
                    )?;
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=32).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            let has_shared_gu_lora = self
                .lora
                .as_ref()
                .is_some_and(|la| la.layers[l].has_shared_gate_or_up());
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Fp8(sg_f),
                        Qwen4DenseMatrix::Fp8(su_f),
                        Qwen4DenseMatrix::Fp8(sd_f),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && h == 2048
                    && s_inter == 512
                    && rows <= 128
                {
                    // Run critical-path router logits first with full GPU bandwidth (no contention
                    // from 128-CTA shared expert), then fork shared gate+up+down on `aux_stream`
                    // to overlap with `moe_router_dedup_256` + `experts_gate_up` + `experts_down`.
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;

                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Nvfp4(sg_n),
                        Qwen4DenseMatrix::Nvfp4(su_n),
                        Qwen4DenseMatrix::Nvfp4(sd_n),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && h == 2048
                    && s_inter == 512
                    && rows <= 128
                {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;

                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;
                } else {
                    if h == 2048 && rows <= 128 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                if let Some(lora) = self.lora.as_mut() {
                    let ll = &lora.layers[l];
                    if let Some(pair) = ll.shared_gate_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_gate_proj,
                            rows,
                        )?;
                    }
                    if let Some(pair) = ll.shared_up_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_up_proj,
                            rows,
                        )?;
                    }
                }
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(lora) = self.lora.as_mut()
                && let Some(pair) = lora.layers[l].shared_down_proj.as_ref()
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                Self::apply_lora_pair(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    &mut lora.scratch,
                    pair,
                    &self.scratch.shared_act,
                    &mut self.scratch.shared_out,
                    rows,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    false,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            let next_hc = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                }
            } else {
                Some(&self.weights.final_hc)
            };
            if let Some(nhc) = next_hc {
                if fuse_hc_batch {
                    let want_quant =
                        self.linear.supports_mxfp8_prequant() && nhc.input_mix_down.is_fp8();
                    let skip_hn =
                        !crate::gpu::is_sm89_mode() && want_quant && nhc.block_inject.is_some();
                    let inj = nhc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    if want_quant {
                        let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                        let (xq, xs) = &mut slots[0];
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            (!skip_hn).then_some(&mut hn_slice),
                            skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                            Some((xq, xs)),
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = true;
                        hyper_inv_rms_ready = skip_hn;
                    } else {
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            Some(&mut hn_slice),
                            None,
                            None,
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = false;
                        hyper_inv_rms_ready = false;
                    }
                    hyper_inj_ready = nhc.block_inject.is_some();
                } else {
                    self.ops.hc_inject_rms_norm_1p(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &nhc.hc_norm,
                        &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                        rows,
                        h,
                        cfg.hc_count,
                        eps,
                    )?;
                    hyper_prequant_ready = false;
                    hyper_inj_ready = false;
                    hyper_inv_rms_ready = false;
                }
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }
        }
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }

        // Save pre-final-HC `hyper` for all verified rows before final mixer so batched MTP sync
        // receives exact target hidden states for each stream's accepted prefix.
        if verify_w.is_some()
            && let Some(spec) = batch_rt.spec.as_mut()
        {
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut spec.verify_hyper.slice_mut(..rows * hc_h),
            )?;
        }

        // Final HC mixer + batched LM head (+ fused argmax when all_greedy).
        Self::run_hc_inner_with_state(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &self.weights.final_hc,
            &mut self.scratch,
            rows,
            hyper_normed_ready,
            hyper_prequant_ready,
            hyper_inj_ready,
            hyper_inv_rms_ready,
        )?;
        let (out_ids_buf, logits_opt) = if verify_w.is_some() {
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            (&mut spec.verify_preds_dev, &mut spec.verify_logits)
        } else {
            (&mut batch_rt.next_tokens_dev, &mut batch_rt.batch_logits)
        };
        let did_fused = if fused_argmax {
            let hidden_all = self.scratch.mixed.slice(..rows * h);
            let mut out_ids = out_ids_buf.slice_mut(..rows);
            self.linear.lm_head_argmax(
                &self.stream,
                &self.ops,
                &self.weights.lm_head,
                &hidden_all,
                &mut self.scratch.argmax_vals,
                &mut self.scratch.argmax_idxs,
                &mut out_ids,
                rows,
            )?
        } else {
            false
        };
        if !did_fused {
            let logits = logits_opt
                .as_mut()
                .context("batch logits must be allocated for non-fused LM head")?;
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = logits.slice_mut(..rows * cfg.vocab_size);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &hidden_all,
                        &mut logits_all,
                    )],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            if fused_argmax {
                self.ops.argmax_bf16_rows(
                    &self.stream,
                    &logits.slice(..rows * cfg.vocab_size),
                    &mut out_ids_buf.slice_mut(..rows),
                    rows,
                    cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    /// Runs Qwen 4's bundled 1-layer MTP drafter across `batch` streams (`total_rows` rows,
    /// either uniform `1` row/stream for drafting or ragged variable rows/stream for post-verify
    /// MTP KV synchronization).
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "mirrors mtp_forward across batched multi-slot QSA KV tables"
    )]
    pub(super) fn mtp_forward_batch(
        &mut self,
        batch_rt: &mut BatchRuntime,
        total_rows: usize,
        num_streams: usize,
        is_ragged: bool,
        run_select: bool,
        save_hyper_out: bool,
        compute_logits: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let rows = total_rows;

        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp = self.mtp.as_mut().context("MTP runtime not initialized")?;

        // 1. Dual-stream input fusion.
        self.ops.embed_only(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut mtp.embed_in.slice_mut(..rows * h),
            rows,
            h,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.embed_in.slice(..rows * h),
            &mtp_w.pre_fc_norm_embedding,
            &mut mtp.embed_norm.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.hyper_in.slice(..rows * hc_h),
            &mtp_w.pre_fc_norm_hidden,
            &mut mtp.hyper_norm.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            eps,
        )?;
        {
            let e_in = mtp.embed_norm.slice(..rows * h);
            let mut e_out = mtp.embed_proj.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_embedding, &e_in, &mut e_out)],
                rows,
                &mut self.fp8_scratch,
            )?;
            let h_in = mtp.hyper_norm.slice(..rows * hc_h);
            let mut h_out = mtp.hyper_proj.slice_mut(..rows * hc_h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_hidden, &h_in, &mut h_out)],
                rows * cfg.hc_count,
                &mut self.fp8_scratch,
            )?;
        }
        self.ops.mtp_fuse_add(
            &self.stream,
            &mtp.hyper_proj.slice(..rows * hc_h),
            &mtp.embed_proj.slice(..rows * h),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 2. Attention HC pre-mix + batched QSA layer 0.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.attn_hc,
            &mut self.scratch,
            rows,
        )?;
        let qsa = &mtp_w.attn;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [
                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                ],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        let spec = batch_rt
            .spec
            .as_mut()
            .context("batch spec runtime missing")?;
        let (row_slots_dev, row_pos_dev, row_rd_dev) = if is_ragged {
            (
                &spec.row_slot_ids_dev,
                &spec.row_positions_dev,
                &spec.row_rope_deltas_dev,
            )
        } else {
            (
                &batch_rt.slot_ids_dev,
                &batch_rt.positions_dev,
                &batch_rt.rope_deltas_dev,
            )
        };
        let idx_fp8 = self.indexer_mode.is_fp8();
        if is_ragged {
            self.ops.qsa_indexer_update_k_ragged_batch(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_k_norm,
                &spec.mtp_qsa_ptrs.idx_tail_ptrs,
                &spec.mtp_qsa_ptrs.k_comp_ptrs,
                &batch_rt.slot_ids_dev,
                &batch_rt.positions_dev,
                Some(&batch_rt.rope_deltas_dev),
                &spec.row_starts_dev,
                &spec.row_counts_dev,
                num_streams,
                eps,
                rope_theta,
                idx_fp8,
            )?;
            if run_select {
                self.ops.qsa_indexer_select_only_batch(
                    &self.stream,
                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                    &qsa.idx_q_norm,
                    &mut self.scratch.q_idx,
                    &spec.mtp_qsa_ptrs.k_comp_ptrs,
                    &mut self.scratch.selected_groups,
                    &mut self.scratch.idx_scores,
                    row_slots_dev,
                    row_pos_dev,
                    Some(row_rd_dev),
                    rows,
                    group_budget,
                    self.scratch.max_groups,
                    eps,
                    rope_theta,
                    idx_fp8,
                )?;
            }
        } else {
            self.ops.qsa_indexer_batch(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_q_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.q_idx,
                &spec.mtp_qsa_ptrs.idx_tail_ptrs,
                &spec.mtp_qsa_ptrs.k_comp_ptrs,
                &mut self.scratch.selected_groups,
                &mut self.scratch.idx_scores,
                row_slots_dev,
                row_pos_dev,
                Some(row_rd_dev),
                rows,
                group_budget,
                self.scratch.max_groups,
                eps,
                rope_theta,
                run_select,
                idx_fp8,
            )?;
        }

        match &spec.mtp_qsa_ptrs.kv {
            QsaKvBatchPtrs::Bf16 { k_ptrs, v_ptrs } => {
                self.ops.qsa_prep_kv_batch(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                    &self.scratch.k_proj.slice(..rows * kv_dim),
                    &self.scratch.v_proj.slice(..rows * kv_dim),
                    &qsa.q_norm,
                    &qsa.k_norm,
                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                    k_ptrs,
                    v_ptrs,
                    row_slots_dev,
                    row_pos_dev,
                    Some(row_rd_dev),
                    rows,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    eps,
                    rope_theta,
                )?;
                if compute_logits || save_hyper_out {
                    self.ops.qsa_attention_batch(
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        k_ptrs,
                        v_ptrs,
                        &self.scratch.selected_groups,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        row_slots_dev,
                        row_pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                    )?;
                }
            }
            QsaKvBatchPtrs::Quant {
                k_q_ptrs,
                k_s_ptrs,
                v_q_ptrs,
                v_s_ptrs,
                nvfp4,
            } => {
                if *nvfp4 {
                    self.ops.qsa_prep_kv_nvfp4_batch(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        k_q_ptrs,
                        k_s_ptrs,
                        v_q_ptrs,
                        v_s_ptrs,
                        row_slots_dev,
                        row_pos_dev,
                        Some(row_rd_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                } else {
                    self.ops.qsa_prep_kv_fp8_batch(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        k_q_ptrs,
                        k_s_ptrs,
                        v_q_ptrs,
                        v_s_ptrs,
                        row_slots_dev,
                        row_pos_dev,
                        Some(row_rd_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                }
                if compute_logits || save_hyper_out {
                    let split = self
                        .scratch
                        .qsa_split
                        .as_mut()
                        .context("qsa_split scratch required for quantized batched MTP")?;
                    if *nvfp4 {
                        self.ops.qsa_attention_nvfp4_split_batch(
                            &self.stream,
                            &self.scratch.z_or_q.slice(..rows * q_dim),
                            &self.scratch.core_or_gate.slice(..rows * q_dim),
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            &self.scratch.selected_groups,
                            split,
                            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                            row_slots_dev,
                            row_pos_dev,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            group_budget,
                        )?;
                    } else {
                        self.ops.qsa_attention_fp8_split_batch(
                            &self.stream,
                            &self.scratch.z_or_q.slice(..rows * q_dim),
                            &self.scratch.core_or_gate.slice(..rows * q_dim),
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            &self.scratch.selected_groups,
                            split,
                            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                            row_slots_dev,
                            row_pos_dev,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            group_budget,
                            matches!(self.kv_mode, Qwen4KvMode::Fp8Host),
                        )?;
                    }
                }
            }
        }
        // Sync-only ragged pass only needs KV + indexer populated; skip o_proj + MoE + LM head!
        if !compute_logits && !save_hyper_out {
            return Ok(());
        }

        {
            let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
            let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        self.ops.hc_inject_rms_norm_1p(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            &mtp_w.mlp_hc.hc_norm,
            &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
            eps,
        )?;
        Self::run_hc_inner(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.mlp_hc,
            &mut self.scratch,
            rows,
            true,
        )?;

        // 3. MTP MoE layer.
        let moe = &mtp_w.moe;
        let use_nvfp4_dedup = matches!(moe.routed, Qwen4MtpRoutedExperts::Nvfp4 { .. })
            && (2..=64).contains(&rows)
            && cfg.num_experts == 256
            && cfg.num_experts_per_tok == 8
            && cfg.moe_intermediate_size == 512
            && h == 2048;
        let mut fused_shared_swiglu = false;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut router_out = self
                .scratch
                .router_logits
                .slice_mut(..rows * cfg.num_experts);
            let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
            let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
            let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
            if let (Some(sg_bf), Some(su_bf)) =
                (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
            {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Bf16Proj::new(&moe.gate, &x, &mut router_out),
                        Bf16Proj::new(sg_bf, &x, &mut gate_out),
                        Bf16Proj::new(su_bf, &x, &mut up_out),
                        Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                    ],
                    rows,
                )?;
            } else {
                if (1..=128).contains(&rows) && h == 2048 {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                }
                if let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                    (&moe.shared_gate_proj, &moe.shared_up_proj)
                    && (1..=32).contains(&rows)
                    && h == 2048
                {
                    self.ops.shared_gate_up_swiglu_fp8_rows(
                        &self.stream,
                        &sg_f.q,
                        &sg_f.scale,
                        &su_f.q,
                        &su_f.scale,
                        &x,
                        &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                        rows,
                        s_inter,
                    )?;
                    fused_shared_swiglu = true;
                } else {
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
            }
        }
        if use_nvfp4_dedup {
            self.ops.moe_router_dedup_256(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                &mut self.scratch.moe_dedup_meta,
                &mut self.scratch.moe_dedup_count,
                rows,
                cfg.norm_topk_prob,
            )?;
        } else {
            self.ops.moe_router(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                rows,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            )?;
        }
        if !fused_shared_swiglu {
            self.ops.swiglu(
                &self.stream,
                &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                &self.scratch.shared_up_proj.slice(..rows * s_inter),
                &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                rows * s_inter,
            )?;
        }
        {
            let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
            let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }
        if use_nvfp4_dedup
            && let Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
            } = &moe.routed
        {
            self.ops.experts_nvfp4_dedup_with_wait(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.moe_dedup_meta,
                &self.scratch.moe_dedup_count,
                &self.scratch.topk_weights,
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
                &mut self.scratch.expert_mid,
                &mut self.scratch.moe_down_part,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.moe_intermediate_size,
                h,
                None,
                false,
            )?;
        } else {
            run_mtp_routed_experts(
                &self.ops,
                &self.stream,
                &moe.routed,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.topk_ids,
                &self.scratch.topk_weights,
                &mut self.scratch.expert_mid,
                &mut self.scratch.expert_group,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                cfg.moe_intermediate_size,
                h,
                None,
            )?;
        }

        self.ops.hc_inject(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            rows,
            h,
            cfg.hc_count,
        )?;
        if save_hyper_out {
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut spec.mtp_hyper_out.slice_mut(..rows * hc_h),
            )?;
        }

        if compute_logits {
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &mtp_w.final_hc,
                &mut self.scratch,
                rows,
            )?;
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            let did_fused = if fused_argmax {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut out_ids = spec.mtp_preds_dev.slice_mut(..rows);
                self.linear.lm_head_argmax(
                    &self.stream,
                    &self.ops,
                    &self.weights.lm_head,
                    &hidden_all,
                    &mut self.scratch.argmax_vals,
                    &mut self.scratch.argmax_idxs,
                    &mut out_ids,
                    rows,
                )?
            } else {
                false
            };
            if !did_fused {
                let logits = spec
                    .mtp_logits
                    .as_mut()
                    .context("mtp_logits must be allocated for non-fused batched MTP head")?;
                {
                    let hidden_all = self.scratch.mixed.slice(..rows * h);
                    let mut logits_all = logits.slice_mut(..rows * cfg.vocab_size);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [DenseProj::new(
                            &self.weights.lm_head,
                            &hidden_all,
                            &mut logits_all,
                        )],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                if fused_argmax {
                    self.ops.argmax_bf16_rows(
                        &self.stream,
                        &logits.slice(..rows * cfg.vocab_size),
                        &mut spec.mtp_preds_dev.slice_mut(..rows),
                        rows,
                        cfg.vocab_size,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Runs one lossless batched speculative round (batched bundled MTP + per-stream prompt lookup)
    /// across `slots` (`1..=max_batch`), drafting `k_draft` tokens per stream and verifying all
    /// `B * (k_draft + 1)` tokens in one captured target CUDA graph.
    ///
    /// # Errors
    ///
    /// Returns an error if `reserve_batch_spec` was not called, inputs are invalid, capacity is
    /// exceeded, or any CUDA operation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates batched MTP drafting, prompt lookup, target verify graph, multi-slot commit, and ragged MTP sync"
    )]
    pub fn step_batch_spec(
        &mut self,
        slots: &[usize],
        root_tokens: &[u32],
        k_draft: usize,
        samplings: &[Sampling],
    ) -> anyhow::Result<Vec<SpecStepResult>> {
        let batch = slots.len();
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&batch),
            "step_batch_spec requires 1..={MAX_QWEN4_BATCH} slots, got {batch}"
        );
        ensure!(
            root_tokens.len() == batch && samplings.len() == batch,
            "step_batch_spec length mismatch"
        );
        if batch == 1 && slots[0] == 0 {
            return Ok(vec![self.spec_step(
                root_tokens[0],
                k_draft,
                samplings[0],
            )?]);
        }
        ensure!(
            (1..=MAX_QWEN4_DRAFT).contains(&k_draft),
            "step_batch_spec requires k_draft in 1..={MAX_QWEN4_DRAFT}, got {k_draft}"
        );
        let w = k_draft + 1;
        let verify_rows = batch * w;
        ensure!(
            verify_rows <= MAX_QWEN4_BATCH_VERIFY,
            "step_batch_spec batch={batch} x w={w} = {verify_rows} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})"
        );

        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<Vec<SpecStepResult>> {
            ensure!(
                batch <= batch_rt.max_batch,
                "step_batch_spec batch={batch} exceeds max_batch={}",
                batch_rt.max_batch
            );
            let max_vrows = batch_rt
                .spec
                .as_ref()
                .context("call reserve_batch_spec before step_batch_spec")?
                .max_verify_rows;
            ensure!(
                verify_rows <= max_vrows,
                "step_batch_spec verify_rows={verify_rows} exceeds reserved {max_vrows}"
            );

            let hc_h = self.config.hc_hidden_size();
            let vocab = self.config.vocab_size;
            let all_greedy = samplings.iter().all(Sampling::is_greedy);
            let mut seen = [false; MAX_QWEN4_BATCH];
            let mut slot_ids_h = [0i32; MAX_QWEN4_BATCH];
            let mut base_pos_h = [0i32; MAX_QWEN4_BATCH];
            let mut mtp_pos_h = [0i32; MAX_QWEN4_BATCH];
            let mut rope_deltas_h = [0i32; MAX_QWEN4_BATCH];
            let mut any_sparse_verify = false;
            let mut any_sparse_mtp = false;

            for (i, &s) in slots.iter().enumerate() {
                ensure!(s < batch_rt.max_batch, "slot {s} out of range");
                ensure!(!seen[s], "duplicate slot {s} in step_batch_spec");
                seen[s] = true;
                let (pos, rdelta) = if s == 0 {
                    (self.pos, self.rope_delta)
                } else {
                    (
                        batch_rt.extra_slots[s - 1].pos,
                        batch_rt.extra_slots[s - 1].rope_delta,
                    )
                };
                ensure!(
                    pos + w <= self.capacity,
                    "slot {s} pos {pos} + w={w} exceeds capacity {}",
                    self.capacity
                );
                let mpos = if s == 0 {
                    self.mtp.as_ref().expect("mtp present").pos
                } else {
                    batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].pos
                };
                if (pos + w) > self.config.indexer_budget {
                    any_sparse_verify = true;
                }
                if (mpos + w) > self.config.indexer_budget {
                    any_sparse_mtp = true;
                }
                slot_ids_h[i] = i32::try_from(s)?;
                base_pos_h[i] = i32::try_from(pos)?;
                mtp_pos_h[i] = i32::try_from(mpos)?;
                rope_deltas_h[i] = rdelta;
            }

            Self::ensure_batch_slots_mapped(
                self.kv_pools.as_ref(),
                &self.config,
                &self.stream,
                self.capacity,
                &mut self.layers,
                self.pos,
                self.slot0_active,
                &mut self.live_kv_key,
                &mut self.live_kv_mtp_pos,
                self.mtp.as_mut().map(|m| &mut m.state),
                &mut batch_rt.extra_slots,
                batch_rt.spec.as_mut().map(|sp| sp.extra_mtp.as_mut_slice()),
                slots,
                w,
            )?;

            let need_verify_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (verify_rows > 32 && !self.weights.lm_head.is_nvfp4());
            let need_mtp_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (batch > 32 && !self.weights.lm_head.is_nvfp4());
            if let Some(spec) = batch_rt.spec.as_mut() {
                if need_verify_logits
                    && spec
                        .verify_logits
                        .as_ref()
                        .is_none_or(|b| b.len() < verify_rows * vocab)
                {
                    spec.verify_logits = Some(self.stream.alloc_zeros::<bf16>(max_vrows * vocab)?);
                }
                if need_mtp_logits
                    && spec
                        .mtp_logits
                        .as_ref()
                        .is_none_or(|b| b.len() < batch * vocab)
                {
                    spec.mtp_logits = Some(
                        self.stream
                            .alloc_zeros::<bf16>(batch_rt.max_batch * vocab)?,
                    );
                }
            }

            // --------------------------------------------------------------
            // Phase A: Batched MTP step 0 (`T1`) + per-stream PromptLookup +
            //          batched MTP steps `1..k_draft` (captured CUDA graph).
            // --------------------------------------------------------------
            let any_lookup_cand = slots.iter().enumerate().any(|(i, &s)| {
                let pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                let pl = if s == 0 {
                    &self.mtp.as_ref().expect("mtp").prompt_lookup
                } else {
                    &batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].prompt_lookup
                };
                pl.has_candidate(pos, root_tokens[i], k_draft, true)
            });
            let zero_sync_greedy = all_greedy && !any_lookup_cand;

            self.stream.memcpy_htod(
                &slot_ids_h[..batch],
                &mut batch_rt.slot_ids_dev.slice_mut(..batch),
            )?;
            self.stream.memcpy_htod(
                &mtp_pos_h[..batch],
                &mut batch_rt.positions_dev.slice_mut(..batch),
            )?;
            self.stream.memcpy_htod(
                &rope_deltas_h[..batch],
                &mut batch_rt.rope_deltas_dev.slice_mut(..batch),
            )?;
            self.stream
                .memcpy_htod(root_tokens, &mut self.scratch.token_ids.slice_mut(..batch))?;
            if zero_sync_greedy {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream
                    .memcpy_htod(root_tokens, &mut spec.root_tokens_dev.slice_mut(..batch))?;
            }
            {
                let mtp = self.mtp.as_mut().expect("mtp present");
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.batch_ptr_copy_bf16(
                    &self.stream,
                    &spec.mtp_last_hyper_ptrs,
                    &batch_rt.slot_ids_dev,
                    &mut mtp.hyper_in,
                    &spec.row_src_dev,
                    batch,
                    hc_h,
                    false,
                )?;
            }

            let mkey = (batch, any_sparse_mtp, all_greedy);
            if !batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .mtp_step_graphs
                .contains_key(&mkey)
            {
                let label = format!("qwen4_batch_mtp_b{batch}_{any_sparse_mtp}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward_batch(
                        &mut batch_rt,
                        batch,
                        batch,
                        false,
                        any_sparse_mtp,
                        true,
                        true,
                        all_greedy,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                let graphs = &mut batch_rt.spec.as_mut().expect("spec").mtp_step_graphs;
                if graphs.len() >= MAX_BATCH_GRAPHS {
                    graphs.clear();
                }
                graphs.insert(mkey, graph);
            }
            batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .mtp_step_graphs
                .launch(&mkey)?;

            // Save post-step-0 MTP `idx_tail` for every slot in ONE launch.
            {
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.batch_ptr_pair_copy_bf16(
                    &self.stream,
                    &spec.mtp_idx_tail_ptrs,
                    &spec.mtp_idx_tail_post0_ptrs,
                    &batch_rt.slot_ids_dev,
                    batch,
                    4 * self.config.indexer_head_dim,
                )?;
            }

            let mut draft_matrix = vec![[0u32; MAX_QWEN4_DRAFT]; batch];
            let mut lookup_lens = vec![0usize; batch];
            let ran_extra_mtp_steps;

            if zero_sync_greedy {
                // Zero-sync GPU drafting: run all `k_draft` MTP steps back-to-back on GPU, pack
                // `[root, d0..dk-1]` on GPU, launch target verify, and sync ONCE after verify!
                {
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_dtod(
                        &spec.mtp_preds_dev.slice(..batch),
                        &mut spec.draft_tokens_dev.slice_mut(..batch),
                    )?;
                }
                ran_extra_mtp_steps = k_draft > 1;
                for step_i in 1..k_draft {
                    let mut step_pos = [0i32; MAX_QWEN4_BATCH];
                    for i in 0..batch {
                        step_pos[i] = mtp_pos_h[i] + i32::try_from(step_i)?;
                    }
                    self.stream.memcpy_htod(
                        &step_pos[..batch],
                        &mut batch_rt.positions_dev.slice_mut(..batch),
                    )?;
                    {
                        let mtp = self.mtp.as_mut().expect("mtp");
                        let spec = batch_rt.spec.as_ref().expect("spec");
                        self.stream.memcpy_dtod(
                            &spec.mtp_preds_dev.slice(..batch),
                            &mut self.scratch.token_ids.slice_mut(..batch),
                        )?;
                        self.stream.memcpy_dtod(
                            &spec.mtp_hyper_out.slice(..batch * hc_h),
                            &mut mtp.hyper_in.slice_mut(..batch * hc_h),
                        )?;
                    }
                    batch_rt
                        .spec
                        .as_ref()
                        .expect("spec")
                        .mtp_step_graphs
                        .launch(&mkey)?;
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_dtod(
                        &spec.mtp_preds_dev.slice(..batch),
                        &mut spec
                            .draft_tokens_dev
                            .slice_mut(step_i * batch..(step_i + 1) * batch),
                    )?;
                }
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.pack_batch_verify_tokens(
                    &self.stream,
                    &spec.root_tokens_dev,
                    &spec.draft_tokens_dev,
                    &mut self.scratch.token_ids,
                    batch,
                    k_draft,
                )?;
            } else {
                let mut t1_tokens = vec![0u32; batch];
                if all_greedy {
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    spec.mtp_preds_host
                        .copy_from_device(&self.stream, &spec.mtp_preds_dev.slice(..batch))?;
                    self.stream.synchronize()?;
                    t1_tokens.copy_from_slice(&spec.mtp_preds_host.as_slice()[..batch]);
                } else {
                    let pairs: Vec<(Sampling, usize)> = (0..batch)
                        .map(|i| (samplings[i], usize::try_from(base_pos_h[i]).unwrap_or(0)))
                        .collect();
                    self.sample_bufs.upload(&self.stream, &pairs)?;
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    let logits = spec.mtp_logits.as_ref().expect("mtp_logits");
                    self.sample.run_bf16(
                        &self.stream,
                        &logits.slice(..batch * vocab),
                        vocab,
                        vocab,
                        0.0,
                        &mut self.sample_bufs,
                        &mut spec.mtp_sample_out.slice_mut(..batch),
                    )?;
                    spec.mtp_sample_host
                        .copy_from_device(&self.stream, &spec.mtp_sample_out.slice(..batch))?;
                    self.stream.synchronize()?;
                    let raw = spec.mtp_sample_host.as_slice();
                    for i in 0..batch {
                        t1_tokens[i] = u32::try_from(raw[i])?;
                    }
                }
                for i in 0..batch {
                    draft_matrix[i][0] = t1_tokens[i];
                }

                // Check per-stream PromptLookup gated by T1.
                let mut all_lookup_full = true;
                for (i, &s) in slots.iter().enumerate() {
                    let pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                    let pl = if s == 0 {
                        &self.mtp.as_ref().expect("mtp").prompt_lookup
                    } else {
                        &batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].prompt_lookup
                    };
                    if let Some((ldraft, llen)) =
                        pl.propose(pos, root_tokens[i], Some(t1_tokens[i]), k_draft)
                    {
                        let take = llen.min(k_draft);
                        draft_matrix[i][..take].copy_from_slice(&ldraft[..take]);
                        lookup_lens[i] = take;
                        if take < k_draft {
                            all_lookup_full = false;
                        }
                    } else {
                        all_lookup_full = false;
                    }
                }

                if k_draft > 1 && !all_lookup_full {
                    ran_extra_mtp_steps = true;
                    for step_i in 1..k_draft {
                        let mut step_pos = [0i32; MAX_QWEN4_BATCH];
                        for i in 0..batch {
                            step_pos[i] = mtp_pos_h[i] + i32::try_from(step_i)?;
                        }
                        self.stream.memcpy_htod(
                            &step_pos[..batch],
                            &mut batch_rt.positions_dev.slice_mut(..batch),
                        )?;
                        if all_greedy {
                            let spec = batch_rt.spec.as_ref().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_preds_dev.slice(..batch),
                                &mut self.scratch.token_ids.slice_mut(..batch),
                            )?;
                        } else {
                            let prev_toks: Vec<u32> =
                                (0..batch).map(|i| draft_matrix[i][step_i - 1]).collect();
                            self.stream.memcpy_htod(
                                &prev_toks,
                                &mut self.scratch.token_ids.slice_mut(..batch),
                            )?;
                        }
                        {
                            let mtp = self.mtp.as_mut().expect("mtp");
                            let spec = batch_rt.spec.as_ref().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_hyper_out.slice(..batch * hc_h),
                                &mut mtp.hyper_in.slice_mut(..batch * hc_h),
                            )?;
                        }
                        batch_rt
                            .spec
                            .as_ref()
                            .expect("spec")
                            .mtp_step_graphs
                            .launch(&mkey)?;
                        if all_greedy {
                            let spec = batch_rt.spec.as_mut().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_preds_dev.slice(..batch),
                                &mut spec
                                    .draft_tokens_dev
                                    .slice_mut(step_i * batch..(step_i + 1) * batch),
                            )?;
                        } else {
                            let pairs: Vec<(Sampling, usize)> = (0..batch)
                                .map(|i| {
                                    (
                                        samplings[i],
                                        usize::try_from(base_pos_h[i]).unwrap_or(0) + step_i,
                                    )
                                })
                                .collect();
                            self.sample_bufs.upload(&self.stream, &pairs)?;
                            let spec = batch_rt.spec.as_mut().expect("spec");
                            let logits = spec.mtp_logits.as_ref().expect("mtp_logits");
                            self.sample.run_bf16(
                                &self.stream,
                                &logits.slice(..batch * vocab),
                                vocab,
                                vocab,
                                0.0,
                                &mut self.sample_bufs,
                                &mut spec.mtp_sample_out.slice_mut(..batch),
                            )?;
                            spec.mtp_sample_host.copy_from_device(
                                &self.stream,
                                &spec.mtp_sample_out.slice(..batch),
                            )?;
                            self.stream.synchronize()?;
                            let raw = spec.mtp_sample_host.as_slice();
                            for i in 0..batch {
                                if step_i >= lookup_lens[i] {
                                    draft_matrix[i][step_i] = u32::try_from(raw[i])?;
                                }
                            }
                        }
                    }
                    if all_greedy {
                        let spec = batch_rt.spec.as_mut().expect("spec");
                        spec.draft_tokens_host.copy_from_device(
                            &self.stream,
                            &spec.draft_tokens_dev.slice(..k_draft * batch),
                        )?;
                        self.stream.synchronize()?;
                        let raw_d = spec.draft_tokens_host.as_slice();
                        for step_i in 1..k_draft {
                            for i in 0..batch {
                                if step_i >= lookup_lens[i] {
                                    draft_matrix[i][step_i] = raw_d[step_i * batch + i];
                                }
                            }
                        }
                    }
                } else {
                    ran_extra_mtp_steps = false;
                }
            }

            // --------------------------------------------------------------
            // Phase B: Batched target verify (`B * w` rows, captured graph).
            // --------------------------------------------------------------
            let mut verify_tokens = vec![0u32; verify_rows];
            let mut row_slot_ids_h = vec![0i32; verify_rows];
            let mut row_positions_h = vec![0i32; verify_rows];
            let mut row_rope_deltas_h = vec![0i32; verify_rows];
            for i in 0..batch {
                let r0 = i * w;
                verify_tokens[r0] = root_tokens[i];
                if !zero_sync_greedy {
                    verify_tokens[r0 + 1..r0 + w].copy_from_slice(&draft_matrix[i][..k_draft]);
                }
                for j in 0..w {
                    row_slot_ids_h[r0 + j] = slot_ids_h[i];
                    row_positions_h[r0 + j] = base_pos_h[i] + i32::try_from(j)?;
                    row_rope_deltas_h[r0 + j] = rope_deltas_h[i];
                }
            }
            if !zero_sync_greedy {
                self.stream.memcpy_htod(
                    &verify_tokens,
                    &mut self.scratch.token_ids.slice_mut(..verify_rows),
                )?;
            }
            if self.has_mmap_ple() {
                let slot_hists: Vec<[i64; 2]> = slots
                    .iter()
                    .map(|&s| {
                        if s == 0 {
                            self.ple_hist_host
                        } else {
                            batch_rt.extra_slots[s - 1].ple_hist_host
                        }
                    })
                    .collect();
                if zero_sync_greedy {
                    self.stage_ple_batch_verify_from_dev(&slot_hists, w)?;
                } else {
                    self.stage_ple_batch_verify(&verify_tokens, &slot_hists, w)?;
                }
            }
            self.stream.memcpy_htod(
                &base_pos_h[..batch],
                &mut batch_rt.positions_dev.slice_mut(..batch),
            )?;
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream.memcpy_htod(
                    &row_slot_ids_h,
                    &mut spec.row_slot_ids_dev.slice_mut(..verify_rows),
                )?;
                self.stream.memcpy_htod(
                    &row_positions_h,
                    &mut spec.row_positions_dev.slice_mut(..verify_rows),
                )?;
                self.stream.memcpy_htod(
                    &row_rope_deltas_h,
                    &mut spec.row_rope_deltas_dev.slice_mut(..verify_rows),
                )?;
                if spec.commit_pending {
                    self.stream.wait(&spec.commit_done)?;
                    spec.commit_pending = false;
                }
            }

            let vkey = (batch, w, any_sparse_verify, all_greedy);
            if !batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .verify_graphs
                .contains_key(&vkey)
            {
                let label =
                    format!("qwen4_batch_verify_b{batch}_w{w}_{any_sparse_verify}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_batch_with(
                        &mut batch_rt,
                        batch,
                        Some(w),
                        any_sparse_verify,
                        all_greedy,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                let graphs = &mut batch_rt.spec.as_mut().expect("spec").verify_graphs;
                if graphs.len() >= MAX_BATCH_GRAPHS {
                    graphs.clear();
                }
                graphs.insert(vkey, graph);
            }
            batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .verify_graphs
                .launch(&vkey)?;

            let mut target_preds = vec![0u32; verify_rows];
            if all_greedy {
                let spec = batch_rt.spec.as_mut().expect("spec");
                if zero_sync_greedy {
                    spec.draft_tokens_host.copy_from_device(
                        &self.stream,
                        &spec.draft_tokens_dev.slice(..k_draft * batch),
                    )?;
                }
                spec.verify_preds_host
                    .copy_from_device(&self.stream, &spec.verify_preds_dev.slice(..verify_rows))?;
                self.stream.synchronize()?;
                target_preds.copy_from_slice(&spec.verify_preds_host.as_slice()[..verify_rows]);
                if zero_sync_greedy {
                    let raw_d = spec.draft_tokens_host.as_slice();
                    for i in 0..batch {
                        let r0 = i * w;
                        for step_i in 0..k_draft {
                            let tok = raw_d[step_i * batch + i];
                            draft_matrix[i][step_i] = tok;
                            verify_tokens[r0 + 1 + step_i] = tok;
                        }
                    }
                }
            } else {
                let pairs: Vec<(Sampling, usize)> = (0..verify_rows)
                    .map(|r| {
                        let b = r / w;
                        (
                            samplings[b],
                            usize::try_from(row_positions_h[r]).unwrap_or(0),
                        )
                    })
                    .collect();
                self.sample_bufs.upload(&self.stream, &pairs)?;
                let spec = batch_rt.spec.as_mut().expect("spec");
                let logits = spec.verify_logits.as_ref().expect("verify_logits");
                self.sample.run_bf16(
                    &self.stream,
                    &logits.slice(..verify_rows * vocab),
                    vocab,
                    vocab,
                    0.0,
                    &mut self.sample_bufs,
                    &mut spec.verify_sample_out.slice_mut(..verify_rows),
                )?;
                spec.verify_sample_host
                    .copy_from_device(&self.stream, &spec.verify_sample_out.slice(..verify_rows))?;
                self.stream.synchronize()?;
                let raw = spec.verify_sample_host.as_slice();
                for r in 0..verify_rows {
                    target_preds[r] = u32::try_from(raw[r])?;
                }
            }

            // --------------------------------------------------------------
            // Phase C: Per-stream accept/reject + concurrent multi-slot target
            //          commit (`commit_stream`) + ragged MTP KV sync (`self.stream`).
            // --------------------------------------------------------------
            let mut results = Vec::with_capacity(batch);
            let mut keep_h = [0i32; MAX_QWEN4_BATCH];
            let mut last_hyper_rows_h = [0i32; MAX_QWEN4_BATCH];
            let mut sync_tokens = Vec::new();
            let mut sync_row_slots = Vec::new();
            let mut sync_row_pos = Vec::new();
            let mut sync_stream_slots = Vec::new();
            let mut sync_stream_base_pos = Vec::new();
            let mut sync_stream_starts = Vec::new();
            let mut sync_stream_counts = Vec::new();
            let mut sync_hyper_src_rows = Vec::new();
            let mut any_sparse_sync = false;

            for (i, &s) in slots.iter().enumerate() {
                let r0 = i * w;
                let mut acc = 0usize;
                while acc < k_draft && target_preds[r0 + acc] == draft_matrix[i][acc] {
                    acc += 1;
                }
                let bonus = target_preds[r0 + acc];
                let keep = acc + 1;
                keep_h[i] = i32::try_from(keep)?;
                last_hyper_rows_h[i] = i32::try_from(r0 + (keep - 1))?;

                let mut emitted = Vec::with_capacity(keep);
                emitted.extend_from_slice(&draft_matrix[i][..acc]);
                emitted.push(bonus);

                let old_pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                let mtp_base_pos = usize::try_from(mtp_pos_h[i]).unwrap_or(0);
                if s == 0 {
                    self.pos = old_pos + keep;
                    for &tok in &verify_tokens[r0..r0 + keep] {
                        self.ple_hist_host = [self.ple_hist_host[1], i64::from(tok)];
                    }
                    let mtp = self.mtp.as_mut().expect("mtp");
                    mtp.pos = mtp_base_pos + keep;
                    if lookup_lens[i] > 0 {
                        mtp.prompt_lookup
                            .record_lookup_round(lookup_lens[i], acc.min(lookup_lens[i]));
                    } else {
                        mtp.prompt_lookup.record_mtp_round();
                    }
                    mtp.prompt_lookup
                        .observe_slice(&verify_tokens[r0..r0 + keep]);
                } else {
                    let ex = &mut batch_rt.extra_slots[s - 1];
                    ex.pos = old_pos + keep;
                    for &tok in &verify_tokens[r0..r0 + keep] {
                        ex.ple_hist_host = [ex.ple_hist_host[1], i64::from(tok)];
                    }
                    let em = &mut batch_rt.spec.as_mut().expect("spec").extra_mtp[s - 1];
                    em.pos = mtp_base_pos + keep;
                    if lookup_lens[i] > 0 {
                        em.prompt_lookup
                            .record_lookup_round(lookup_lens[i], acc.min(lookup_lens[i]));
                    } else {
                        em.prompt_lookup.record_mtp_round();
                    }
                    em.prompt_lookup
                        .observe_slice(&verify_tokens[r0..r0 + keep]);
                }

                if acc > 0 {
                    let start_row = i32::try_from(sync_tokens.len())?;
                    let post0_mpos = mtp_base_pos + 1;
                    if (post0_mpos + acc) > self.config.indexer_budget {
                        any_sparse_sync = true;
                    }
                    sync_stream_slots.push(slot_ids_h[i]);
                    sync_stream_base_pos.push(i32::try_from(post0_mpos)?);
                    sync_stream_starts.push(start_row);
                    sync_stream_counts.push(i32::try_from(acc)?);
                    for (j, &tok) in draft_matrix[i].iter().enumerate().take(acc) {
                        sync_tokens.push(tok);
                        sync_row_slots.push(slot_ids_h[i]);
                        sync_row_pos.push(i32::try_from(post0_mpos + j)?);
                        sync_hyper_src_rows.push(i32::try_from(r0 + j)?);
                    }
                }

                results.push(SpecStepResult {
                    tokens: emitted,
                    drafted: k_draft,
                    accepted: acc,
                });
            }

            // Update each slot's `last_target_hyper` and restore `idx_tail_post0` on `self.stream`
            // in single batched launches, then queue ragged MTP KV sync BEFORE target state commit
            // so MTP's small opening kernels aren't starved by the multi-slot GDN commit replay.
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream.memcpy_htod(
                    &last_hyper_rows_h[..batch],
                    &mut spec.row_src_dev.slice_mut(..batch),
                )?;
                self.ops.batch_ptr_copy_bf16(
                    &self.stream,
                    &spec.mtp_last_hyper_ptrs,
                    &batch_rt.slot_ids_dev,
                    &mut spec.verify_hyper,
                    &spec.row_src_dev,
                    batch,
                    hc_h,
                    true,
                )?;
                if ran_extra_mtp_steps {
                    self.ops.batch_ptr_pair_copy_bf16(
                        &self.stream,
                        &spec.mtp_idx_tail_post0_ptrs,
                        &spec.mtp_idx_tail_ptrs,
                        &batch_rt.slot_ids_dev,
                        batch,
                        4 * self.config.indexer_head_dim,
                    )?;
                }
            }

            // Ragged MTP KV sync for all accepted draft pairs (`acc > 0`) on `self.stream`.
            let sync_total = sync_tokens.len();
            if sync_total > 0 {
                let n_sync_streams = sync_stream_slots.len();
                self.stream.memcpy_htod(
                    &sync_tokens,
                    &mut self.scratch.token_ids.slice_mut(..sync_total),
                )?;
                self.stream.memcpy_htod(
                    &sync_stream_slots,
                    &mut batch_rt.slot_ids_dev.slice_mut(..n_sync_streams),
                )?;
                self.stream.memcpy_htod(
                    &sync_stream_base_pos,
                    &mut batch_rt.positions_dev.slice_mut(..n_sync_streams),
                )?;
                let sync_stream_rd: Vec<i32> = sync_stream_slots
                    .iter()
                    .map(|&s| {
                        let s = usize::try_from(s).unwrap_or(0);
                        if s == 0 {
                            self.rope_delta
                        } else {
                            batch_rt.extra_slots[s - 1].rope_delta
                        }
                    })
                    .collect();
                self.stream.memcpy_htod(
                    &sync_stream_rd,
                    &mut batch_rt.rope_deltas_dev.slice_mut(..n_sync_streams),
                )?;
                let sync_row_rd: Vec<i32> = sync_row_slots
                    .iter()
                    .map(|&s| {
                        let s = usize::try_from(s).unwrap_or(0);
                        if s == 0 {
                            self.rope_delta
                        } else {
                            batch_rt.extra_slots[s - 1].rope_delta
                        }
                    })
                    .collect();
                {
                    let mtp = self.mtp.as_mut().expect("mtp");
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_htod(
                        &sync_row_slots,
                        &mut spec.row_slot_ids_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_row_pos,
                        &mut spec.row_positions_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_row_rd,
                        &mut spec.row_rope_deltas_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_stream_starts,
                        &mut spec.row_starts_dev.slice_mut(..n_sync_streams),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_stream_counts,
                        &mut spec.row_counts_dev.slice_mut(..n_sync_streams),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_hyper_src_rows,
                        &mut spec.row_src_dev.slice_mut(..sync_total),
                    )?;
                    self.ops.batch_gather_rows_bf16(
                        &self.stream,
                        &spec.verify_hyper,
                        &mut mtp.hyper_in,
                        &spec.row_src_dev,
                        sync_total,
                        hc_h,
                    )?;
                }
                self.mtp_forward_batch(
                    &mut batch_rt,
                    sync_total,
                    n_sync_streams,
                    true,
                    any_sparse_sync,
                    false,
                    false,
                    true,
                )?;
            }

            // Launch multi-slot target GDN, QSA, and PLE commits concurrently on `commit_stream`
            // (overlaps with ragged MTP KV sync above AND next round's Phase A MTP drafting;
            // awaited via `commit_done` before next Phase B target verify or state reset).
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                let cs = &spec.commit_stream;
                cs.memcpy_htod(
                    &slot_ids_h[..batch],
                    &mut spec.commit_slot_ids_dev.slice_mut(..batch),
                )?;
                cs.memcpy_htod(
                    &base_pos_h[..batch],
                    &mut spec.commit_base_pos_dev.slice_mut(..batch),
                )?;
                cs.memcpy_htod(&keep_h[..batch], &mut spec.keep_dev.slice_mut(..batch))?;
                self.ops.gdn_commit_replay_multi_slot(
                    cs,
                    &spec.gdn_commit_ptrs,
                    spec.gdn_rec_k.len(),
                    &spec.commit_slot_ids_dev,
                    &spec.keep_dev,
                    batch,
                    w,
                    self.config.linear_conv_dim(),
                    self.config.linear_num_key_heads,
                    self.config.linear_num_value_heads,
                    self.gdn_state_mode.kernel_fmt(),
                )?;
                self.ops.qsa_indexer_commit_batch(
                    cs,
                    &spec.qsa_commit_ptrs,
                    spec.qsa_idx_k_hist.len(),
                    &spec.commit_slot_ids_dev,
                    &spec.commit_base_pos_dev,
                    &spec.keep_dev,
                    batch,
                    w,
                )?;
                if let Some(ple_x_hist) = &spec.ple_x_hist {
                    cs.memcpy_htod(
                        &verify_tokens,
                        &mut spec.commit_token_ids_dev.slice_mut(..verify_rows),
                    )?;
                    for l in 0..self.config.num_hidden_layers {
                        if let (Some(hist_ptrs), Some(conv_ptrs)) = (
                            batch_rt.ple_hist_ptrs[l].as_ref(),
                            batch_rt.ple_conv_ptrs[l].as_ref(),
                        ) {
                            self.ops.ple_commit_batch(
                                cs,
                                ple_x_hist,
                                &spec.commit_token_ids_dev.slice(..verify_rows),
                                conv_ptrs,
                                hist_ptrs,
                                &spec.commit_slot_ids_dev,
                                &spec.keep_dev,
                                batch,
                                w,
                                hc_h,
                            )?;
                        }
                    }
                }
                spec.commit_done.record(cs)?;
                spec.commit_pending = true;
            }

            Ok(results)
        })();
        self.batch = Some(batch_rt);
        res
    }
}
