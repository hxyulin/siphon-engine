//! Qwen 4 single-stream MTP, DFlash 2, and DMTP speculative stepping and state commit graphs.

use super::*;

impl Qwen4Model {
    /// Runs one bundled MTP speculative decode round, drafting up to `draft_steps` tokens
    /// (`1..=MAX_QWEN4_DRAFT`) and verifying all `drafted + 1` tokens in one target forward pass
    /// with exact Gumbel-max coupled sampling (bit-exact with plain decode for both greedy and
    /// sampled). In greedy mode with adaptive stopping enabled (default), uses online calibrated
    /// confidence and GPU wall-clock timing to stop early (or skip to `k = 0` plain decode on
    /// ultra-low-confidence `T1`) whenever marginal gain falls below steady-state throughput.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel/graph fails.
    #[expect(
        clippy::too_many_lines,
        reason = "speculative draft, verify, and hybrid-state commit stay explicit in one flow"
    )]
    pub fn spec_step(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        self.wait_batch_spec_commit_only()?;
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );

        let k_max = draft_steps
            .min(MAX_QWEN4_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        let lookup_k_max = MAX_QWEN4_LOOKUP_DRAFT.min(self.capacity.saturating_sub(self.pos + 1));
        if k_max == 0 || self.mtp.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }
        self.ensure_active_mapped((self.pos + k_max.max(lookup_k_max) + 1).min(self.capacity))?;

        let hc_h = self.config.hc_hidden_size();
        let vocab = self.config.vocab_size;
        let old_pos = self.pos;
        let is_greedy = sampling.is_greedy();
        let use_fused_sampled = !is_greedy && self.has_mtp_conf();
        let use_adaptive = is_greedy && k_max >= 2 && self.mtp_adaptive() && self.has_mtp_conf();
        let use_adaptive_sampled = !is_greedy && k_max >= 2 && self.mtp_adaptive();

        let mut captured_any_graph = false;
        let mut raw_confs: [Option<f32>; MAX_QWEN4_DRAFT] = [None; MAX_QWEN4_DRAFT];
        let mut top2_toks = [0u32; MAX_QWEN4_DRAFT];
        let mut top2_confs = [0.0_f32; MAX_QWEN4_DRAFT];
        let mut surv_before = [0.0_f64; MAX_QWEN4_DRAFT];
        let mut draft = [0u32; MAX_QWEN4_LOOKUP_DRAFT];
        let mut used_lookup = false;

        // ------------------------------------------------------------------
        // Phase A: Draft up to `k_max` tokens recursively with MTP (captured 1-tok graph).
        // - When the previous round's fused post-verify pass already computed `T1` +
        //   `pending_t1_conf` + `mtp.hyper_out` + `mtp.idx_tail_post0` for `(old_pos, root_token)`,
        //   Phase A skips `step_i = 0` completely (saving 1 full MTP layer + LM head).
        // - In greedy mode, drafted token IDs chain device-to-device via `draft_tokens_dev`,
        //   eliminating CPU-GPU syncs completely in fixed-K mode (1 sync/round total) and on the
        //   final allowed draft step `k_max - 1` in adaptive mode.
        // - In adaptive greedy mode, exact renewal-reward early stopping reads only the 4-byte
        //   `pending_t1_conf` between intermediate steps and halts (or drops to `k = 0` plain
        //   decode when `T1` confidence is ultra-low) as soon as marginal gain drops below the
        //   online-calibrated global throughput rate.
        // ------------------------------------------------------------------
        let (
            drafted,
            draft_steps_run,
            post0_mtp_pos,
            synced_before_verify,
            t_verify_or_last_draft_start,
            last_conf_unread,
        ) = if is_greedy {
            let t_enter = Instant::now();
            let pending = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();

            let mut survival = 1.0_f64;
            let mut drafted = 0usize;
            let mut want_more = true;
            let mut synced_before_step = false;
            let mut last_conf_unread = false;

            let (start_step, post0_mtp_pos) = if let Some(p) = pending
                && p.pos == old_pos
                && p.root_token == root_token
            {
                let p0_pos = self.mtp.as_ref().expect("checked is_some").pos;
                drafted = 1;
                let has_lookup_cand = self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .prompt_lookup
                    .has_candidate(old_pos, root_token, lookup_k_max, true);
                if use_adaptive {
                    let meta_host = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_meta_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_meta)?;
                        self.stream.synchronize()?;
                        let s = mtp.pending_t1_meta_host.as_slice();
                        [s[0], s[1], s[2], s[3]]
                    };
                    let t1_tok = meta_host[0];
                    let c0 = f32::from_bits(meta_host[1]);
                    top2_toks[0] = meta_host[2];
                    top2_confs[0] = f32::from_bits(meta_host[3]);
                    surv_before[0] = 1.0;
                    let t_after_t1 = Instant::now();
                    synced_before_step = true;

                    if let Some(mtp) = &mut self.mtp {
                        if mtp.prev_phase_c_clean
                            && let Some(prev_done) = mtp.prev_verify_done.take()
                            && t_enter.saturating_duration_since(prev_done).as_secs_f64() * 1e3
                                < 2.0
                        {
                            let c_ms = t_after_t1
                                .saturating_duration_since(prev_done)
                                .as_secs_f64()
                                * 1e3;
                            mtp.adaptive.observe_phase_c(c_ms);
                        } else {
                            mtp.prev_verify_done = None;
                        }
                        mtp.prev_phase_c_clean = false;
                    }

                    let lookup_hit = if has_lookup_cand {
                        self.mtp
                            .as_ref()
                            .expect("checked is_some")
                            .prompt_lookup
                            .propose(old_pos, root_token, Some(t1_tok), lookup_k_max)
                    } else {
                        None
                    };
                    if let Some((ldraft, llen)) = lookup_hit {
                        draft[..llen].copy_from_slice(&ldraft[..llen]);
                        drafted = llen;
                        used_lookup = true;
                        want_more = false;
                    } else {
                        raw_confs[0] = Some(c0);
                        let (p0, skip_plain, cont) = {
                            let mtp = self.mtp.as_ref().expect("checked is_some");
                            let p0 = mtp.adaptive.calibrate_conf(0, c0);
                            let skip_plain = self.dflash2.is_none()
                                && mtp.adaptive.should_skip_to_plain_decode(p0);
                            let cont = mtp.adaptive.should_continue(1, p0, p0, k_max);
                            (p0, skip_plain, cont)
                        };
                        if skip_plain {
                            // Restore `pending_t1` so `step_internal` recognizes MTP KV is synced.
                            if let Some(mtp) = &mut self.mtp {
                                mtp.pending_t1 = Some(p);
                            }
                            let sparse_dec = (old_pos + 1) > self.config.indexer_budget;
                            let had_dec_graph =
                                self.decode_graphs.contains_key(&(sparse_dec, true));
                            let t_dec = Instant::now();
                            let tok = self.step_internal(root_token, true)?;
                            let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                            if let Some(mtp) = &mut self.mtp {
                                mtp.note_emitted_tokens(&[tok], vocab);
                                mtp.prompt_lookup.record_mtp_round();
                                mtp.adaptive
                                    .record_plain_decode(dec_ms, had_dec_graph, sparse_dec);
                                mtp.prev_verify_done = None;
                                mtp.prev_phase_c_clean = false;
                            }
                            return Ok(SpecStepResult {
                                tokens: vec![tok],
                                drafted: 0,
                                accepted: 0,
                            });
                        }
                        survival = p0;
                        want_more = cont;
                    }
                } else {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    if has_lookup_cand {
                        let t1_tok = {
                            let mtp = self.mtp.as_mut().expect("checked is_some");
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                            self.stream.synchronize()?;
                            mtp.pending_t1_tok_host.as_slice()[0]
                        };
                        synced_before_step = true;
                        let mtp = self.mtp.as_ref().expect("checked is_some");
                        if let Some((ldraft, llen)) = mtp.prompt_lookup.propose(
                            old_pos,
                            root_token,
                            Some(t1_tok),
                            lookup_k_max,
                        ) {
                            draft[..llen].copy_from_slice(&ldraft[..llen]);
                            drafted = llen;
                            used_lookup = true;
                            want_more = false;
                        } else {
                            want_more = k_max > 1;
                        }
                    } else {
                        want_more = k_max > 1;
                    }
                }
                (1usize, p0_pos)
            } else {
                let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prev_verify_done = None;
                    mtp.prev_phase_c_clean = false;
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                }
                (0usize, base_mtp_pos + 1)
            };

            let shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let use_shortlist = shortlist.is_some();

            let mut t_mark = Instant::now();
            let mut synced_before_verify = synced_before_step;

            for (step_i, raw_conf_slot) in raw_confs
                .iter_mut()
                .enumerate()
                .take(k_max)
                .skip(start_step)
            {
                if !want_more {
                    break;
                }
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                if step_i == 0 {
                    let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                    self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                    let pos_i32 = i32::try_from(cur_mtp_pos)?;
                    if let Some(mtp) = &mut self.mtp {
                        self.stream
                            .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                    }
                } else if let Some(mtp) = &mut self.mtp {
                    self.ops.mtp_chain_step(
                        &self.stream,
                        &mtp.hyper_out,
                        &mut mtp.hyper_in.slice_mut(..hc_h),
                        &mtp.pending_t1_tok,
                        &mut self.scratch.token_ids.slice_mut(..1),
                        Some(&mut mtp.draft_tokens_dev),
                        &mut mtp.pos_dev,
                        None,
                        hc_h,
                        (step_i > start_step).then_some(step_i - 1),
                        cur_mtp_pos,
                        old_pos + step_i,
                        self.rope_delta,
                    )?;
                }

                let prefer_fh = step_i >= 1
                    && self.dflash2.is_none()
                    && self
                        .mtp
                        .as_ref()
                        .expect("checked is_some")
                        .flashhead
                        .is_some();
                let mtp_key = (sparse_mtp, MtpHeadMode::Greedy, use_shortlist, prefer_fh);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    captured_any_graph = true;
                    let label = format!(
                        "qwen4_mtp_draft_s{}_m{}_v{}_f{}",
                        usize::from(mtp_key.0),
                        mtp_key.1.tag(),
                        usize::from(mtp_key.2),
                        usize::from(mtp_key.3)
                    );
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::Greedy,
                            shortlist,
                            true,
                            mtp_key.3,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }

                let t_step_start = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
                drafted = step_i + 1;

                if use_adaptive && drafted < k_max {
                    let meta_host = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_meta_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_meta)?;
                        self.stream.synchronize()?;
                        let s = mtp.pending_t1_meta_host.as_slice();
                        [s[0], s[1], s[2], s[3]]
                    };
                    let c_i = f32::from_bits(meta_host[1]);
                    let dt_step_ms = t_step_start.elapsed().as_secs_f64() * 1e3;
                    if synced_before_step && !need_capture {
                        self.mtp
                            .as_mut()
                            .expect("checked is_some")
                            .adaptive
                            .observe_draft_step(dt_step_ms);
                    }
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = Instant::now();
                    *raw_conf_slot = Some(c_i);
                    top2_toks[step_i] = meta_host[2];
                    top2_confs[step_i] = f32::from_bits(meta_host[3]);
                    surv_before[step_i] = if step_i == 0 { 1.0 } else { survival };
                    let mtp = self.mtp.as_ref().expect("checked is_some");
                    let p_i = mtp.adaptive.calibrate_conf(step_i, c_i);
                    survival = if step_i == 0 { p_i } else { survival * p_i };
                    want_more = mtp.adaptive.should_continue(drafted, survival, p_i, k_max);
                } else {
                    if use_adaptive {
                        last_conf_unread = true;
                        t_mark = t_step_start;
                    }
                    synced_before_verify = false;
                    synced_before_step = false;
                    want_more = !use_adaptive;
                }
            }

            (
                drafted,
                if used_lookup {
                    0
                } else {
                    drafted.saturating_sub(start_step)
                },
                post0_mtp_pos,
                synced_before_verify,
                t_mark,
                last_conf_unread,
            )
        } else if use_fused_sampled {
            // Fused sampled mode: device-side NVFP4 FlashHead/shortlist LM head + single-CTA
            // coupled Gumbel-max sampling (`race.cuh`), Phase C `T1` fusion, and confidence-gated
            // adaptive stopping + `k = 0` plain-decode skip when `use_adaptive_sampled` is active.
            let use_conf_adaptive_sampled = use_adaptive_sampled;
            let k_sampled_fixed = if use_conf_adaptive_sampled {
                k_max
            } else if use_adaptive_sampled {
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .adaptive
                    .choose_sampled_k(k_max)
            } else {
                k_max
            };
            if let Some(mtp) = &mut self.mtp
                && mtp.last_draft_race != Some(sampling)
            {
                let words = draft_race_words(sampling);
                self.stream.memcpy_htod(&words, &mut mtp.draft_race_dev)?;
                mtp.last_draft_race = Some(sampling);
            }
            let pending = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();
            let mut drafted = 0usize;
            let mut survival = 1.0_f64;
            let mut want_more = true;
            let mut synced_before_step = false;
            let mut synced_before_verify = false;
            let mut last_conf_unread = false;
            let mut t_mark = Instant::now();
            let (start_step, post0_mtp_pos) = if let Some(p) = pending
                && p.pos == old_pos
                && p.root_token == root_token
                && p.sampled_for == Some(sampling)
            {
                let p0_pos = self.mtp.as_ref().expect("checked is_some").pos;
                drafted = 1;
                let has_lookup_cand = self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .prompt_lookup
                    .has_candidate(old_pos, root_token, lookup_k_max, true);
                if use_conf_adaptive_sampled {
                    let (c0, t1_tok) = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                        if has_lookup_cand {
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                        }
                        self.stream.synchronize()?;
                        (
                            mtp.pending_t1_conf_host.as_slice()[0],
                            if has_lookup_cand {
                                mtp.pending_t1_tok_host.as_slice()[0]
                            } else {
                                0
                            },
                        )
                    };
                    let t_after_t1 = Instant::now();
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = t_after_t1;
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    let lookup_hit = if has_lookup_cand {
                        self.mtp
                            .as_ref()
                            .expect("checked is_some")
                            .prompt_lookup
                            .propose(old_pos, root_token, Some(t1_tok), lookup_k_max)
                    } else {
                        None
                    };
                    if let Some((ldraft, llen)) = lookup_hit {
                        draft[..llen].copy_from_slice(&ldraft[..llen]);
                        drafted = llen;
                        used_lookup = true;
                        want_more = false;
                    } else {
                        raw_confs[0] = Some(c0);
                        let (p0, cont) = {
                            let mtp = self.mtp.as_ref().expect("checked is_some");
                            let p0 = mtp.adaptive.calibrate_sampled_conf(0, c0);
                            let cont = mtp.adaptive.should_continue(1, p0, p0, k_max);
                            (p0, cont)
                        };
                        survival = p0;
                        want_more = cont;
                    }
                } else {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    if has_lookup_cand {
                        let t1_tok = {
                            let mtp = self.mtp.as_mut().expect("checked is_some");
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                            self.stream.synchronize()?;
                            mtp.pending_t1_tok_host.as_slice()[0]
                        };
                        synced_before_step = true;
                        synced_before_verify = true;
                        t_mark = Instant::now();
                        let mtp = self.mtp.as_ref().expect("checked is_some");
                        if let Some((ldraft, llen)) = mtp.prompt_lookup.propose(
                            old_pos,
                            root_token,
                            Some(t1_tok),
                            lookup_k_max,
                        ) {
                            draft[..llen].copy_from_slice(&ldraft[..llen]);
                            drafted = llen;
                            used_lookup = true;
                            want_more = false;
                        } else {
                            want_more = k_sampled_fixed > 1;
                        }
                    } else {
                        want_more = k_sampled_fixed > 1;
                    }
                }
                (1usize, p0_pos)
            } else {
                let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prev_verify_done = None;
                    mtp.prev_phase_c_clean = false;
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                }
                (0usize, base_mtp_pos + 1)
            };

            let shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let use_shortlist = shortlist.is_some();

            for (step_i, raw_conf_slot) in raw_confs
                .iter_mut()
                .enumerate()
                .take(k_sampled_fixed)
                .skip(start_step)
            {
                if !want_more {
                    break;
                }
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                if step_i == 0 {
                    let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                    self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                    let pos_i32 = i32::try_from(cur_mtp_pos)?;
                    let sample_pos_i32 = i32::try_from(old_pos + step_i)?;
                    if let Some(mtp) = &mut self.mtp {
                        self.stream
                            .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                        self.stream.memcpy_htod(
                            &[sample_pos_i32, self.rope_delta],
                            &mut mtp.sample_pos_dev,
                        )?;
                    }
                } else if let Some(mtp) = &mut self.mtp {
                    self.ops.mtp_chain_step(
                        &self.stream,
                        &mtp.hyper_out,
                        &mut mtp.hyper_in.slice_mut(..hc_h),
                        &mtp.pending_t1_tok,
                        &mut self.scratch.token_ids.slice_mut(..1),
                        Some(&mut mtp.draft_tokens_dev),
                        &mut mtp.pos_dev,
                        Some(&mut mtp.sample_pos_dev),
                        hc_h,
                        (step_i > start_step).then_some(step_i - 1),
                        cur_mtp_pos,
                        old_pos + step_i,
                        self.rope_delta,
                    )?;
                }

                let mtp_key = (sparse_mtp, MtpHeadMode::FusedSampled, use_shortlist, false);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    captured_any_graph = true;
                    let label = format!(
                        "qwen4_mtp_draft_s{}_m{}_v{}_f0",
                        usize::from(mtp_key.0),
                        mtp_key.1.tag(),
                        usize::from(mtp_key.2)
                    );
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::FusedSampled,
                            shortlist,
                            true,
                            false,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }

                let t_step_start = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
                drafted = step_i + 1;

                if use_conf_adaptive_sampled && drafted < k_max {
                    let c_i = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                        self.stream.synchronize()?;
                        mtp.pending_t1_conf_host.as_slice()[0]
                    };
                    if synced_before_step
                        && !need_capture
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive
                            .observe_draft_step(t_step_start.elapsed().as_secs_f64() * 1e3);
                    }
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = Instant::now();
                    *raw_conf_slot = Some(c_i);
                    let mtp = self.mtp.as_ref().expect("checked is_some");
                    let p_i = mtp.adaptive.calibrate_sampled_conf(step_i, c_i);
                    survival = if step_i == 0 { p_i } else { survival * p_i };
                    want_more = mtp.adaptive.should_continue(drafted, survival, p_i, k_max);
                } else {
                    if use_conf_adaptive_sampled {
                        last_conf_unread = true;
                        t_mark = t_step_start;
                    }
                    synced_before_verify = false;
                    synced_before_step = false;
                    want_more = !use_conf_adaptive_sampled;
                }
            }

            (
                drafted,
                if used_lookup {
                    0
                } else {
                    drafted.saturating_sub(start_step)
                },
                post0_mtp_pos,
                synced_before_verify,
                t_mark,
                last_conf_unread,
            )
        } else {
            // Fallback sampled mode (no NVFP4 draft LM head): exact Gumbel-max coupled drafting.
            let k_sampled = if use_adaptive_sampled {
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .adaptive
                    .choose_sampled_k(k_max)
            } else {
                k_max
            };
            let mut cur_tok = root_token;
            let _ = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();
            let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
            if let Some(mtp) = &mut self.mtp {
                mtp.prev_verify_done = None;
                mtp.prev_phase_c_clean = false;
                self.stream
                    .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
            }
            let post0_mtp_pos = base_mtp_pos + 1;

            for (step_i, draft_slot) in draft.iter_mut().enumerate().take(k_sampled) {
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                self.stream.memcpy_htod(&[cur_tok], &mut tok_view)?;
                let pos_i32 = i32::try_from(cur_mtp_pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                }

                let mtp_key = (sparse_mtp, MtpHeadMode::FullLogits, false, false);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    let label = format!("qwen4_mtp_draft_s{}_m0_v0_f0", usize::from(mtp_key.0));
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::FullLogits,
                            None,
                            true,
                            false,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }
                let t_draft_step = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }

                // Couple with target verify row `step_i` (target position `old_pos + step_i`).
                let next_draft = self.draw_from_logits(sampling, old_pos + step_i)?;
                if use_adaptive_sampled
                    && !need_capture
                    && let Some(mtp) = &mut self.mtp
                {
                    mtp.adaptive
                        .observe_draft_step(t_draft_step.elapsed().as_secs_f64() * 1e3);
                }
                *draft_slot = next_draft;

                if step_i + 1 < k_sampled
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.hyper_out, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                    cur_tok = next_draft;
                }
            }
            // `draw_from_logits` synchronized on the final sampled draft step, so `Instant::now()`
            // accurately anchors verify launch latency.
            (
                k_sampled,
                k_sampled,
                post0_mtp_pos,
                true,
                Instant::now(),
                false,
            )
        };

        // ------------------------------------------------------------------
        // Phase B: Target verify `w` tokens (`drafted + 1`, or `drafted + 2` with a 0-draft-step
        // top-2 secondary leaf attached to `branch_parent`) in ONE captured CUDA graph.
        // ------------------------------------------------------------------
        let tree_kv_ok = self.kv_mode == Qwen4KvMode::Fp8
            && self.config.num_attention_heads == self.config.num_key_value_heads * 8;
        let tree_enabled = self.verify.as_ref().is_some_and(|v| v.tree_enabled);
        let leaf_branch: Option<(usize, u32)> = if use_adaptive
            && !used_lookup
            && tree_enabled
            && tree_kv_ok
            && self.dflash2.is_none()
            && drafted < MAX_QWEN4_DRAFT
            && (old_pos + drafted + 2) <= self.config.indexer_budget
            && (old_pos + drafted + 2) <= self.capacity
        {
            let known_depths = drafted.saturating_sub(usize::from(last_conf_unread)).min(4);
            let rate = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .adaptive
                .stats()
                .global_tok_per_ms;
            let thresh = (rate * 0.25).clamp(0.15, 0.27);
            let mut best: Option<(usize, f64)> = None;
            for d in 0..known_depths {
                let score = surv_before[d] * f64::from(top2_confs[d]);
                if score >= thresh && best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((d, score));
                }
            }
            best.map(|(bp, _)| (bp, top2_toks[bp]))
        } else {
            None
        };

        let w = drafted + 1 + usize::from(leaf_branch.is_some());
        let bp_idx = leaf_branch.map_or(w - 2, |(bp, _)| bp);
        if !used_lookup
            && (is_greedy || use_fused_sampled)
            && let Some(mtp) = &mut self.mtp
        {
            let bp_dev = self.verify.as_mut().map(|v| &mut v.branch_parent_dev);
            let last_tok = (draft_steps_run > 0).then_some(&mtp.pending_t1_tok);
            self.ops.pack_mtp_verify_tokens(
                &self.stream,
                root_token,
                &mut mtp.draft_tokens_dev,
                last_tok,
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                bp_dev,
                old_pos,
                drafted,
                leaf_branch.map(|(_, tok)| tok),
                bp_idx,
            )?;
            self.stage_ple_single_from_dev(w, leaf_branch.map(|(bp, _)| bp))?;
        } else {
            let mut verify_tokens_init = [0u32; MAX_QWEN4_VERIFY];
            verify_tokens_init[0] = root_token;
            verify_tokens_init[1..=drafted].copy_from_slice(&draft[..drafted]);
            if let Some((_, leaf_tok)) = leaf_branch {
                verify_tokens_init[w - 1] = leaf_tok;
            }
            self.stage_ple_single(&verify_tokens_init[..w], leaf_branch.map(|(bp, _)| bp))?;
            let mut tok_view = self.scratch.token_ids.slice_mut(..w);
            self.stream
                .memcpy_htod(&verify_tokens_init[..w], &mut tok_view)?;
            let pos_i32 = i32::try_from(old_pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
            let bp_i32 = i32::try_from(bp_idx)?;
            if let Some(verify) = &mut self.verify {
                self.stream
                    .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
            }
        }

        // Wait for any overlapped previous-round `aux_stream` target-state commit before
        // Phase B verify reads target GDN/QSA/PLE state.
        self.wait_aux_commit()?;

        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = is_greedy;
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            captured_any_graph = true;
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        let use_gpu_accept = self.dflash2.is_none()
            && !used_lookup
            && leaf_branch.is_none()
            && (is_greedy || use_fused_sampled);
        let overlap_aux = self.linear.cublaslt.is_none();
        if use_gpu_accept {
            let captured_commit = self.ensure_commit_devslot_graph(overlap_aux)?;
            captured_any_graph |= captured_commit;
        }
        if !is_greedy {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        let t_verify_launch = if synced_before_verify {
            Instant::now()
        } else {
            t_verify_or_last_draft_start
        };
        if let Some(verify) = &self.verify {
            verify.ev_draft_end.record(&self.stream)?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut primary_accepted = 0usize;
        let mut leaf_won = false;
        let accepted: usize;
        let keep: usize;
        let slot: usize;
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        let mut tokens: Vec<u32>;
        let mut precommitted_devslot = false;
        let mut gpu_verify_ms: Option<f64> = None;

        if use_gpu_accept {
            {
                let verify = self.verify.as_mut().expect("verify runtime present");
                let mtp = self.mtp.as_mut().expect("checked is_some");
                let target_preds_ptr = if is_greedy {
                    verify.verify_preds.device_ptr(&self.stream).0
                } else {
                    verify.verify_sample_out.device_ptr(&self.stream).0
                };
                let last_conf_dev = ((is_greedy || use_fused_sampled) && last_conf_unread)
                    .then_some(&mtp.pending_t1_conf);
                self.ops.spec_accept(
                    &self.stream,
                    root_token,
                    &mtp.draft_tokens_dev,
                    target_preds_ptr,
                    last_conf_dev,
                    drafted,
                    old_pos,
                    post0_mtp_pos,
                    self.rope_delta,
                    self.ple_hist_host,
                    &mut verify.slot_dev,
                    &mut verify.ple_hist_dev,
                    &mut self.scratch.token_ids,
                    Some(&mut mtp.pos_dev),
                    use_fused_sampled.then_some(&mut mtp.sample_pos_dev),
                    &mut verify.accept_out_dev,
                )?;
                verify.ev_verify_end.record(&self.stream)?;
                if overlap_aux {
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    verify.commit_devslot_graphs.launch(&true)?;
                    verify.commit_done_event.record(&self.aux_stream)?;
                    verify.aux_commit_pending = true;
                    precommitted_devslot = true;
                }
                verify
                    .accept_out_host
                    .copy_from_device(&self.stream, &verify.accept_out_dev)?;
            }
            self.stream.synchronize()?;

            let (acc, kp, last_conf_bits) = {
                let verify = self.verify.as_ref().expect("verify runtime present");
                let s = verify.accept_out_host.as_slice();
                let acc = s[0] as usize;
                let kp = s[1] as usize;
                tokens = Vec::with_capacity(kp);
                tokens.extend_from_slice(&s[2..2 + kp]);
                (acc, kp, s[10])
            };
            primary_accepted = acc;
            accepted = acc;
            keep = kp;
            slot = acc;
            verify_tokens[0] = root_token;
            verify_tokens[1..keep].copy_from_slice(&tokens[..accepted]);
            for &t in &verify_tokens[..keep] {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }
            if (is_greedy || use_fused_sampled) && last_conf_unread && drafted > 0 {
                raw_confs[drafted - 1] = Some(f32::from_bits(last_conf_bits));
            }
            if !captured_any_graph && let Some(verify) = &mut self.verify {
                if let Ok(v_ms) = verify.ev_draft_end.elapsed_ms(&verify.ev_verify_end) {
                    let v_ms_f = f64::from(v_ms);
                    if v_ms_f > 0.05 {
                        gpu_verify_ms = Some(v_ms_f);
                    }
                }
                if verify.ev_phc_valid {
                    if let Ok(c_ms) = verify.ev_phc_start.elapsed_ms(&verify.ev_phc_end)
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive.observe_phase_c(f64::from(c_ms));
                    }
                    if draft_steps_run > 0
                        && !synced_before_verify
                        && let Ok(d_ms) = verify.ev_phc_end.elapsed_ms(&verify.ev_draft_end)
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive
                            .observe_draft_step(f64::from(d_ms) / (draft_steps_run as f64));
                    }
                }
                verify.ev_phc_valid = false;
            } else if let Some(verify) = &mut self.verify {
                verify.ev_phc_valid = false;
            }
        } else {
            let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
            if is_greedy {
                if !used_lookup && let Some(mtp) = &mut self.mtp {
                    mtp.draft_tokens_host
                        .copy_from_device(&self.stream, &mtp.draft_tokens_dev.slice(..drafted))?;
                    if last_conf_unread {
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                    }
                }
                let verify = self.verify.as_mut().expect("verify runtime present");
                verify
                    .verify_preds_host
                    .copy_from_device(&self.stream, &verify.verify_preds.slice(..w))?;
                self.stream.synchronize()?;
                target_preds[..w].copy_from_slice(&verify.verify_preds_host.as_slice()[..w]);
                if !used_lookup && let Some(mtp) = &self.mtp {
                    draft[..drafted].copy_from_slice(&mtp.draft_tokens_host.as_slice()[..drafted]);
                    if last_conf_unread {
                        raw_confs[drafted - 1] = Some(mtp.pending_t1_conf_host.as_slice()[0]);
                    }
                }
            } else {
                if !used_lookup
                    && use_fused_sampled
                    && let Some(mtp) = &mut self.mtp
                {
                    mtp.draft_tokens_host
                        .copy_from_device(&self.stream, &mtp.draft_tokens_dev.slice(..drafted))?;
                }
                let verify = self.verify.as_mut().expect("verify runtime present");
                verify
                    .verify_sample_host
                    .copy_from_device(&self.stream, &verify.verify_sample_out.slice(..w))?;
                self.stream.synchronize()?;
                let raw = verify.verify_sample_host.as_slice();
                for r in 0..w {
                    target_preds[r] = u32::try_from(raw[r])?;
                }
                if !used_lookup
                    && use_fused_sampled
                    && let Some(mtp) = &self.mtp
                {
                    draft[..drafted].copy_from_slice(&mtp.draft_tokens_host.as_slice()[..drafted]);
                }
            }
            if let Some(verify) = &mut self.verify {
                verify.ev_phc_valid = false;
            }

            while primary_accepted < drafted
                && target_preds[primary_accepted] == draft[primary_accepted]
            {
                primary_accepted += 1;
            }
            leaf_won = leaf_branch.is_some_and(|(bp, leaf_tok)| {
                primary_accepted == bp && target_preds[bp] == leaf_tok
            });
            if let Some(verify) = &mut self.verify
                && leaf_branch.is_some()
            {
                verify.tree_branched_rounds += 1;
                if leaf_won {
                    verify.tree_leaf_wins += 1;
                }
            }

            if let Some((bp, leaf_tok)) = leaf_branch
                && leaf_won
            {
                let leaf_row = w - 1;
                let k_leaf = bp + 2;
                verify_tokens[0] = root_token;
                verify_tokens[1..=bp].copy_from_slice(&draft[..bp]);
                verify_tokens[bp + 1] = leaf_tok;
                tokens = Vec::with_capacity(k_leaf);
                tokens.extend_from_slice(&draft[..bp]);
                tokens.push(leaf_tok);
                tokens.push(target_preds[leaf_row]);
                accepted = bp + 1;
                keep = k_leaf;
                slot = k_leaf - 1;
            } else {
                let k_lin = primary_accepted + 1;
                verify_tokens[0] = root_token;
                verify_tokens[1..=drafted].copy_from_slice(&draft[..drafted]);
                tokens = Vec::with_capacity(k_lin);
                tokens.extend_from_slice(&draft[..primary_accepted]);
                tokens.push(target_preds[primary_accepted]);
                accepted = primary_accepted;
                keep = k_lin;
                slot = k_lin - 1;
            }
        }
        let t_after_verify = Instant::now();

        let verify_ms_clean = if (use_adaptive || use_adaptive_sampled) && !captured_any_graph {
            if let Some(v_ms) = gpu_verify_ms {
                Some(v_ms)
            } else {
                let elapsed_ms = t_after_verify
                    .saturating_duration_since(t_verify_launch)
                    .as_secs_f64()
                    * 1e3;
                let raw_v = if synced_before_verify {
                    elapsed_ms
                } else {
                    let est_d = self
                        .mtp
                        .as_ref()
                        .expect("checked is_some")
                        .adaptive
                        .estimated_draft_ms();
                    let unsynced = if use_fused_sampled {
                        draft_steps_run.max(1) as f64
                    } else {
                        1.0
                    };
                    elapsed_ms - unsynced * est_d
                };
                (raw_v > 0.05).then_some(raw_v)
            }
        } else {
            None
        };

        if used_lookup {
            if let Some(mtp) = &mut self.mtp {
                mtp.prompt_lookup.record_lookup_round(drafted, accepted);
            }
        } else if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.record_mtp_round();
            if use_adaptive {
                // Keep linear timing model unbiased when a secondary leaf adds 1 extra verify row.
                let lin_verify_ms = if leaf_branch.is_some() {
                    None
                } else {
                    verify_ms_clean
                };
                mtp.adaptive.record_round(
                    drafted,
                    primary_accepted,
                    &raw_confs[..drafted],
                    lin_verify_ms,
                    sparse_verify,
                );
            } else if use_adaptive_sampled {
                if use_fused_sampled && raw_confs[..drafted].iter().any(Option::is_some) {
                    mtp.adaptive.record_sampled_round_conf(
                        drafted,
                        primary_accepted,
                        &raw_confs[..drafted],
                        verify_ms_clean,
                        sparse_verify,
                    );
                } else {
                    mtp.adaptive.record_sampled_round(
                        drafted,
                        primary_accepted,
                        verify_ms_clean,
                        sparse_verify,
                    );
                }
            }
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        if leaf_won
            && let Some((bp, _)) = leaf_branch
            && let Some(mtp) = &mut self.mtp
        {
            let leaf_row = w - 1;
            let (mut lo, hi) = mtp.verify_hyper.split_at_mut(leaf_row * hc_h);
            self.stream.memcpy_dtod(
                &hi.slice(..hc_h),
                &mut lo.slice_mut((bp + 1) * hc_h..(bp + 2) * hc_h),
            )?;
        }

        // Fuse post-verify MTP sync + next-round `T1` proposal while overlapping target state
        // commit on `aux_stream` (greedy and fused-sampled modes with remaining capacity).
        let can_fuse_next_t1 = (is_greedy || use_fused_sampled)
            && self.dflash2.is_none()
            && (old_pos + keep) < self.capacity
            && (post0_mtp_pos + keep) <= self.capacity;
        if can_fuse_next_t1 {
            let had_commit_graph = precommitted_devslot
                || (!leaf_won
                    && self
                        .verify
                        .as_ref()
                        .expect("verify runtime present")
                        .commit_graphs
                        .contains_key(&(slot, overlap_aux)));
            if !precommitted_devslot && overlap_aux {
                self.fork_event.record(&self.stream)?;
                self.aux_stream.wait(&self.fork_event)?;
            }
            self.pos = old_pos + keep;

            if let Some(mtp) = &mut self.mtp {
                mtp.note_emitted_tokens(&tokens, vocab);
            }
            let next_shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let next_use_shortlist = next_shortlist.is_some();
            let cur_mtp_pos = post0_mtp_pos;
            let sparse_mtp = (cur_mtp_pos + keep) > self.config.indexer_budget;
            let next_head_mode = if is_greedy {
                MtpHeadMode::Greedy
            } else {
                MtpHeadMode::FusedSampled
            };
            if !use_gpu_accept {
                let mut tok_view = self.scratch.token_ids.slice_mut(..keep);
                self.stream.memcpy_htod(&tokens, &mut tok_view)?;
                let pos_i32 = i32::try_from(cur_mtp_pos)?;
                let next_sample_pos_i32 = i32::try_from(self.pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                    if use_fused_sampled {
                        self.stream.memcpy_htod(
                            &[next_sample_pos_i32, self.rope_delta],
                            &mut mtp.sample_pos_dev,
                        )?;
                    }
                }
            }
            let fkey = (keep, sparse_mtp, next_head_mode, next_use_shortlist);
            let need_fused_capture = !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .fused_graphs
                .contains_key(&fkey);
            if need_fused_capture {
                let label = format!(
                    "qwen4_mtp_fused_r{keep}_s{}_m{}_v{}",
                    usize::from(sparse_mtp),
                    next_head_mode.tag(),
                    usize::from(next_use_shortlist)
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        keep,
                        true,
                        sparse_mtp,
                        true,
                        next_head_mode,
                        next_shortlist,
                        false,
                        false,
                        true,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("checked is_some")
                    .fused_graphs
                    .insert(fkey, graph);
            }
            if let Some(verify) = &self.verify {
                verify.ev_phc_start.record(&self.stream)?;
            }
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .fused_graphs
                .launch(&fkey)?;
            if let Some(verify) = &mut self.verify {
                verify.ev_phc_end.record(&self.stream)?;
                verify.ev_phc_valid = !need_fused_capture && had_commit_graph;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.pos = cur_mtp_pos + keep;
                mtp.pending_t1 = Some(PendingMtpT1 {
                    pos: self.pos,
                    root_token: tokens[keep - 1],
                    greedy_only: is_greedy,
                    sampled_for: (!is_greedy).then_some(sampling),
                });
                mtp.prev_verify_done = Some(t_after_verify);
                mtp.prev_phase_c_clean = had_commit_graph && !need_fused_capture;
            }
            if !precommitted_devslot {
                if use_gpu_accept {
                    self.verify
                        .as_ref()
                        .expect("verify runtime present")
                        .commit_devslot_graphs
                        .launch(&false)?;
                } else if leaf_won && let Some((bp, _)) = leaf_branch {
                    self.commit_verify_leaf(
                        bp,
                        w - 1,
                        old_pos,
                        &verify_tokens[..keep],
                        overlap_aux,
                    )?;
                } else {
                    self.commit_verify_slot(slot, &verify_tokens[..keep], overlap_aux)?;
                }
                if overlap_aux && !use_gpu_accept {
                    let verify = self.verify.as_mut().expect("verify runtime present");
                    verify.commit_done_event.record(&self.aux_stream)?;
                    verify.aux_commit_pending = true;
                }
            }
        } else {
            if precommitted_devslot {
                self.wait_aux_commit()?;
            } else if use_gpu_accept {
                self.verify
                    .as_ref()
                    .expect("verify runtime present")
                    .commit_devslot_graphs
                    .launch(&false)?;
            } else if leaf_won && let Some((bp, _)) = leaf_branch {
                self.commit_verify_leaf(bp, w - 1, old_pos, &verify_tokens[..keep], false)?;
            } else {
                self.commit_verify_slot(slot, &verify_tokens[..keep], false)?;
            }
            if let Some(dflash2) = &mut self.dflash2 {
                dflash2.commit_verify_taps(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    keep,
                    old_pos,
                    false,
                )?;
                dflash2.note_tokens(&self.stream, &self.weights.lm_head, &[tokens[keep - 1]])?;
            }
            self.pos = old_pos + keep;

            // Synchronize MTP state cleanly with real target hidden states.
            if let Some(mtp) = &mut self.mtp {
                mtp.note_emitted_tokens(&tokens, vocab);
                mtp.prev_verify_done = None;
                mtp.prev_phase_c_clean = false;
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                    &mut mtp.last_target_hyper,
                )?;
                self.stream
                    .memcpy_dtod(&mtp.idx_tail_post0, &mut mtp.state.idx_tail)?;
                mtp.pos = post0_mtp_pos;
                if keep > 1 {
                    let sync_rows = keep - 1;
                    self.stream.memcpy_dtod(
                        &mtp.verify_hyper.slice(..sync_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..sync_rows * hc_h),
                    )?;
                }
            }
            if keep > 1 {
                self.mtp_sync_from_hyper_in(&verify_tokens[1..keep])?;
            }
        }

        Ok(SpecStepResult {
            tokens,
            drafted: drafted + usize::from(leaf_branch.is_some()),
            accepted,
        })
    }

    /// Runs one external DFlash 2 speculative decode round, drafting `draft_steps` tokens
    /// (`1..=7`) in a single captured 8-row block pass and verifying all `draft_steps + 1`
    /// tokens in one captured target verify pass with exact Gumbel-max coupled sampling.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel/graph fails.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps DFlash 2 draft, target verify, and KV/hybrid-state commit explicit"
    )]
    pub fn spec_step_dflash2(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        self.wait_aux_commit()?;
        if self.dflash2.as_ref().is_some_and(|d| d.weights.is_dmtp()) {
            return self.spec_step_dmtp(root_token, draft_steps, sampling);
        }
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );

        let k = draft_steps
            .min(MAX_QWEN4_DFLASH2_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 || self.dflash2.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }

        let w = k + 1;
        self.ensure_active_mapped((self.pos + w).min(self.capacity))?;
        let old_pos = self.pos;

        // ------------------------------------------------------------------
        // Phase A + B: Launch DFlash 2 draft graph, pack verify tokens on GPU,
        // and launch target verify graph back-to-back with ZERO mid-round sync.
        // ------------------------------------------------------------------
        {
            let dflash2 = self.dflash2.as_mut().expect("checked is_some");
            dflash2.draft_round_async(
                &self.stream,
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.weights.embed,
                &self.weights.lm_head,
                old_pos,
                root_token,
                k,
                sampling,
            )?;
            self.ops.pack_verify_tokens(
                &self.stream,
                root_token,
                dflash2.draft_ids(),
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                old_pos,
                k,
            )?;
        }
        self.stage_ple_single_from_dev(w, None)?;

        let bp_i32 = i32::try_from(w - 2)?;
        if let Some(verify) = &mut self.verify {
            self.stream
                .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
        }
        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = sampling.is_greedy();
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        if !sampling.is_greedy() {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut raw_draft = [0i32; MAX_QWEN4_DFLASH2_DRAFT];
        let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
        if sampling.is_greedy() {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let verify = self.verify.as_ref().expect("verify runtime present");
            self.stream
                .memcpy_dtoh(&dflash2.draft_ids().slice(..k), &mut raw_draft[..k])?;
            self.stream
                .memcpy_dtoh(&verify.verify_preds.slice(..w), &mut target_preds[..w])?;
            self.stream.synchronize()?;
        } else {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let verify = self.verify.as_mut().expect("verify runtime present");
            let mut raw = [0i32; MAX_QWEN4_VERIFY];
            self.stream
                .memcpy_dtoh(&dflash2.draft_ids().slice(..k), &mut raw_draft[..k])?;
            self.stream
                .memcpy_dtoh(&verify.verify_sample_out.slice(..w), &mut raw[..w])?;
            self.stream.synchronize()?;
            for r in 0..w {
                target_preds[r] = u32::try_from(raw[r])?;
            }
        }

        let mut draft = [0u32; MAX_QWEN4_DFLASH2_DRAFT];
        for (dst, &src) in draft.iter_mut().zip(&raw_draft[..k]) {
            *dst = u32::try_from(src)?;
        }
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        verify_tokens[0] = root_token;
        verify_tokens[1..w].copy_from_slice(&draft[..k]);

        // ------------------------------------------------------------------
        // Phase C: Exact acceptance check, target commit, & DFlash 2 KV commit
        // ------------------------------------------------------------------
        let mut accepted = 0usize;
        while accepted < k && target_preds[accepted] == draft[accepted] {
            accepted += 1;
        }
        let keep = accepted + 1;
        let slot = keep - 1;

        // Overlap target GDN/QSA/PLE state commit (`aux_stream`) with DFlash 2 KV tap commit
        // (`self.stream`) — their buffers are completely disjoint.
        self.fork_event.record(&self.stream)?;
        self.aux_stream.wait(&self.fork_event)?;
        self.commit_verify_slot(slot, &verify_tokens[..keep], true)?;
        self.join_event.record(&self.aux_stream)?;
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.commit_verify_taps(
                &self.stream,
                &self.linear,
                &self.ops,
                keep,
                old_pos,
                false,
            )?;
            dflash2.note_tokens(
                &self.stream,
                &self.weights.lm_head,
                &[target_preds[accepted]],
            )?;
        }
        self.stream.wait(&self.join_event)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        self.pos = old_pos + keep;

        let mut tokens = Vec::with_capacity(keep);
        tokens.extend_from_slice(&draft[..accepted]);
        tokens.push(target_preds[accepted]);
        Ok(SpecStepResult {
            tokens,
            drafted: k,
            accepted,
        })
    }

    /// Runs one DMTP speculative decode round: native MTP proposes `T1` (+ `h_mtp` + exact
    /// full-vocab `T1` confidence), DMTP drafts continuation tokens conditioned on `(T1, h_mtp)`
    /// (skipped on very low-confidence `T1` rounds), and target verifies the throughput-optimal
    /// width `w` in `{2, 4, 6, 8}` (capped at `k + 1`).
    #[expect(
        clippy::too_many_lines,
        reason = "keeps MTP T1, adaptive DMTP continuation, target verify, and dual commit explicit"
    )]
    pub(super) fn spec_step_dmtp(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );
        let k = draft_steps
            .min(MAX_QWEN4_DFLASH2_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 || self.dflash2.is_none() || self.mtp.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }
        if k == 1 {
            if self.mtp.as_ref().is_some_and(|m| m.pending_t1.is_some()) {
                let tok = self.step_sampled(root_token, sampling)?;
                return Ok(SpecStepResult {
                    tokens: vec![tok],
                    drafted: 0,
                    accepted: 0,
                });
            }
            return self.spec_step(root_token, 1, sampling);
        }

        let max_tail = (k - 1).min(DFLASH2_BLOCK - 2);
        let max_w = max_tail + 2;
        self.ensure_active_mapped((self.pos + max_w).min(self.capacity))?;
        let hc_h = self.config.hc_hidden_size();
        let old_pos = self.pos;

        // ------------------------------------------------------------------
        // Phase A1: Native MTP proposes T1 + h_mtp (+ full-vocab T1 confidence).
        // After round 0, the previous round's fused post-verify MTP pass has
        // already computed `(pending_t1_tok, pending_t1_conf, last_h_mtp)` and
        // advanced `mtp.pos`, so Phase A1 is 0 kernels on steady-state rounds.
        // ------------------------------------------------------------------
        let pending = self
            .mtp
            .as_mut()
            .expect("checked is_some")
            .pending_t1
            .take();
        if let Some(p) = pending
            && p.pos == old_pos
            && p.root_token == root_token
        {
            if !sampling.is_greedy() {
                if p.greedy_only {
                    let h_mtp = &self.mtp.as_ref().expect("checked is_some").last_h_mtp;
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [DenseProj::new(
                            &self.weights.lm_head,
                            h_mtp,
                            &mut self.scratch.logits,
                        )],
                        1,
                        &mut self.fp8_scratch,
                    )?;
                }
                let t1_sampled = self.draw_from_logits(sampling, old_pos)?;
                let mtp = self.mtp.as_mut().expect("checked is_some");
                self.stream
                    .memcpy_htod(&[t1_sampled], &mut mtp.pending_t1_tok)?;
            }
        } else {
            let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
            {
                let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                let pos_i32 = i32::try_from(base_mtp_pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                }
            }
            let sparse_mtp = (base_mtp_pos + 1) > self.config.indexer_budget;
            let dmtp_head_mode = if sampling.is_greedy() {
                MtpHeadMode::Greedy
            } else {
                MtpHeadMode::FullLogits
            };
            let mtp_key = (sparse_mtp, dmtp_head_mode, false, false);
            let need_mtp_capture = !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .contains_key(&mtp_key);
            if need_mtp_capture {
                let label = format!(
                    "qwen4_mtp_draft_s{}_m{}_v0_f0",
                    usize::from(mtp_key.0),
                    mtp_key.1.tag()
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        1, true, mtp_key.0, true, mtp_key.1, None, true, false, false,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("checked is_some")
                    .draft_graphs
                    .insert(mtp_key, graph);
            }
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .launch(&mtp_key)?;
            self.mtp.as_mut().expect("checked is_some").pos = base_mtp_pos + 1;
            if !sampling.is_greedy() {
                // Coupled Gumbel-max sample for T1 at target verify row 0 (`old_pos`).
                let t1_sampled = self.draw_from_logits(sampling, old_pos)?;
                let mtp = self.mtp.as_mut().expect("checked is_some");
                self.stream
                    .memcpy_htod(&[t1_sampled], &mut mtp.pending_t1_tok)?;
            }
        }

        // ------------------------------------------------------------------
        // Phase A2 + B: Confidence-adaptive DMTP continuation + target verify.
        // ------------------------------------------------------------------
        let use_adaptive = sampling.is_greedy() && max_w >= 4 && self.has_mtp_conf();
        let mut t1_conf = 1.0_f32;
        if use_adaptive {
            let mut c_host = [1.0_f32; 1];
            let mtp = self.mtp.as_ref().expect("checked is_some");
            self.stream.memcpy_dtoh(&mtp.pending_t1_conf, &mut c_host)?;
            self.stream.synchronize()?;
            t1_conf = c_host[0];
        }

        let skip_dmtp = use_adaptive && t1_conf < 0.22;
        let (w, active_tail, active_draft) = if skip_dmtp {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            self.ops.pack_dmtp_verify_tokens(
                &self.stream,
                root_token,
                &mtp.pending_t1_tok,
                dflash2.draft_ids(),
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                old_pos,
                0,
            )?;
            (2usize, 0usize, 1usize)
        } else {
            {
                let mtp = self.mtp.as_ref().expect("checked is_some");
                let dflash2 = self.dflash2.as_mut().expect("checked is_some");
                dflash2.draft_dmtp_round_async(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.weights.embed,
                    &self.weights.lm_head,
                    old_pos,
                    root_token,
                    &mtp.pending_t1_tok,
                    &mtp.last_h_mtp,
                    max_tail,
                    sampling,
                )?;
            }
            let chosen_w = if use_adaptive {
                let mut tail_conf = [0.0_f32; DFLASH2_BLOCK - 2];
                let dflash2 = self.dflash2.as_ref().expect("checked is_some");
                self.stream.memcpy_dtoh(
                    &dflash2.confidence().slice(..max_tail),
                    &mut tail_conf[..max_tail],
                )?;
                self.stream.synchronize()?;
                choose_dmtp_verify_width(max_w, t1_conf, &tail_conf[..max_tail])
            } else {
                max_w
            };
            let active_tail = chosen_w - 2;
            let active_draft = chosen_w - 1;
            {
                let dflash2 = self.dflash2.as_ref().expect("checked is_some");
                let t1_dev = dflash2.dmtp_t1_dev().expect("DMTP scratch present");
                self.ops.pack_dmtp_verify_tokens(
                    &self.stream,
                    root_token,
                    t1_dev,
                    dflash2.draft_ids(),
                    &mut self.scratch.token_ids,
                    &mut self.scratch.pos_dev,
                    old_pos,
                    active_tail,
                )?;
            }
            (chosen_w, active_tail, active_draft)
        };
        self.stage_ple_single_from_dev(w, None)?;

        let bp_i32 = i32::try_from(w - 2)?;
        if let Some(verify) = &mut self.verify {
            self.stream
                .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
        }
        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = sampling.is_greedy();
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        if !sampling.is_greedy() {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut t1_host = [0u32; 1];
        let mut raw_tail = [0i32; MAX_QWEN4_DFLASH2_DRAFT];
        let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
        if sampling.is_greedy() {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let t1_dev = if skip_dmtp {
                &mtp.pending_t1_tok
            } else {
                dflash2.dmtp_t1_dev().expect("DMTP scratch present")
            };
            let verify = self.verify.as_ref().expect("verify runtime present");
            self.stream.memcpy_dtoh(t1_dev, &mut t1_host)?;
            if active_tail > 0 {
                self.stream.memcpy_dtoh(
                    &dflash2.draft_ids().slice(..active_tail),
                    &mut raw_tail[..active_tail],
                )?;
            }
            self.stream
                .memcpy_dtoh(&verify.verify_preds.slice(..w), &mut target_preds[..w])?;
            self.stream.synchronize()?;
        } else {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let t1_dev = dflash2.dmtp_t1_dev().expect("DMTP scratch present");
            let verify = self.verify.as_mut().expect("verify runtime present");
            let mut raw = [0i32; MAX_QWEN4_VERIFY];
            self.stream.memcpy_dtoh(t1_dev, &mut t1_host)?;
            if active_tail > 0 {
                self.stream.memcpy_dtoh(
                    &dflash2.draft_ids().slice(..active_tail),
                    &mut raw_tail[..active_tail],
                )?;
            }
            self.stream
                .memcpy_dtoh(&verify.verify_sample_out.slice(..w), &mut raw[..w])?;
            self.stream.synchronize()?;
            for r in 0..w {
                target_preds[r] = u32::try_from(raw[r])?;
            }
        }

        let mut draft = [0u32; MAX_QWEN4_DFLASH2_DRAFT];
        draft[0] = t1_host[0];
        for (dst, &src) in draft[1..active_draft]
            .iter_mut()
            .zip(&raw_tail[..active_tail])
        {
            *dst = u32::try_from(src)?;
        }
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        verify_tokens[0] = root_token;
        verify_tokens[1..w].copy_from_slice(&draft[..active_draft]);

        // ------------------------------------------------------------------
        // Phase C: Exact acceptance check, overlapped target + DMTP commit on
        // `aux_stream`, and fused MTP sync + next-round `T1` proposal on `stream`.
        // ------------------------------------------------------------------
        let mut accepted = 0usize;
        while accepted < active_draft && target_preds[accepted] == draft[accepted] {
            accepted += 1;
        }
        let keep = accepted + 1;
        let slot = keep - 1;

        let mut tokens = Vec::with_capacity(keep);
        tokens.extend_from_slice(&draft[..accepted]);
        tokens.push(target_preds[accepted]);

        let overlap_aux = self.linear.cublaslt.is_none();
        if overlap_aux {
            self.fork_event.record(&self.stream)?;
            self.aux_stream.wait(&self.fork_event)?;
        }
        self.commit_verify_slot(slot, &verify_tokens[..keep], overlap_aux)?;
        if let Some(dflash2) = &mut self.dflash2 {
            let commit_stream = if overlap_aux {
                &self.aux_stream
            } else {
                &self.stream
            };
            dflash2.commit_verify_taps(
                commit_stream,
                &self.linear,
                &self.ops,
                keep,
                old_pos,
                overlap_aux,
            )?;
        }
        if overlap_aux {
            self.join_event.record(&self.aux_stream)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        self.pos = old_pos + keep;

        // Simultaneously fuse MTP KV sync (`verify_hyper[..keep-1], draft[..accepted]`) + next
        // round's `T1` proposal (`verify_hyper[slot], bonus`) into one captured `keep`-row graph!
        let cur_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
        let sparse_mtp = (cur_mtp_pos + keep) > self.config.indexer_budget;
        let mtp_greedy = sampling.is_greedy();
        {
            let mut tok_view = self.scratch.token_ids.slice_mut(..keep);
            self.stream.memcpy_htod(&tokens, &mut tok_view)?;
            let pos_i32 = i32::try_from(cur_mtp_pos)?;
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                    &mut mtp.last_target_hyper,
                )?;
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(..keep * hc_h),
                    &mut mtp.hyper_in.slice_mut(..keep * hc_h),
                )?;
                self.stream
                    .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
            }
        }
        let dmtp_fused_mode = if mtp_greedy {
            MtpHeadMode::Greedy
        } else {
            MtpHeadMode::FullLogits
        };
        let fkey = (keep, sparse_mtp, dmtp_fused_mode, false);
        let need_fused_capture = !self
            .mtp
            .as_ref()
            .expect("checked is_some")
            .fused_graphs
            .contains_key(&fkey);
        if need_fused_capture {
            let label = format!(
                "qwen4_mtp_fused_r{keep}_s{}_m{}_v0",
                usize::from(sparse_mtp),
                dmtp_fused_mode.tag()
            );
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.mtp_forward(
                    keep,
                    true,
                    sparse_mtp,
                    true,
                    dmtp_fused_mode,
                    None,
                    false,
                    false,
                    false,
                )
            })
            .with_context(|| format!("capturing {label}"))?;
            self.mtp
                .as_mut()
                .expect("checked is_some")
                .fused_graphs
                .insert(fkey, graph);
        }
        self.mtp
            .as_ref()
            .expect("checked is_some")
            .fused_graphs
            .launch(&fkey)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos = cur_mtp_pos + keep;
            mtp.pending_t1 = Some(PendingMtpT1 {
                pos: self.pos,
                root_token: tokens[keep - 1],
                greedy_only: mtp_greedy,
                sampled_for: None,
            });
        }

        if overlap_aux {
            self.stream.wait(&self.join_event)?;
        }
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.note_tokens(&self.stream, &self.weights.lm_head, &tokens)?;
        }

        Ok(SpecStepResult {
            tokens,
            drafted: active_draft,
            accepted,
        })
    }

    pub(super) fn ensure_commit_ptr_tables(&mut self, use_aux: bool) -> anyhow::Result<()> {
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let layers = &mut self.layers;
        let ple_states = &mut self.ple_states;
        let gdn_conv_hist = &verify.gdn_conv_hist;
        let gdn_rec_k = &verify.gdn_rec_k;
        let gdn_rec_v = &verify.gdn_rec_v;
        let gdn_rec_db = &verify.gdn_rec_db;
        let qsa_idx_tail_hist = &verify.qsa_idx_tail_hist;
        let ple_conv_hist = &verify.ple_conv_hist;

        if verify.gdn_commit_ptrs.is_none() && !gdn_rec_k.is_empty() {
            let mut ptrs = Vec::with_capacity(gdn_rec_k.len() * 6);
            let mut gdn_idx = 0usize;
            for state in layers.iter_mut() {
                if let LayerState::Linear(g) = state {
                    ptrs.push(gdn_rec_k[gdn_idx].device_ptr(stream).0);
                    ptrs.push(gdn_rec_v[gdn_idx].device_ptr(stream).0);
                    ptrs.push(gdn_rec_db[gdn_idx].device_ptr(stream).0);
                    ptrs.push(g.recurrent.device_ptr_mut(stream));
                    ptrs.push(gdn_conv_hist[gdn_idx].device_ptr(stream).0);
                    ptrs.push(g.conv.device_ptr_mut(stream).0);
                    gdn_idx += 1;
                }
            }
            verify.gdn_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
        }
        if verify.qsa_commit_ptrs.is_none() && !qsa_idx_tail_hist.is_empty() {
            let mut ptrs = Vec::with_capacity(qsa_idx_tail_hist.len() * 2);
            let mut qsa_idx = 0usize;
            for state in layers.iter_mut() {
                if let LayerState::Full(q) = state {
                    ptrs.push(qsa_idx_tail_hist[qsa_idx].device_ptr(stream).0);
                    ptrs.push(q.idx_tail.device_ptr_mut(stream).0);
                    qsa_idx += 1;
                }
            }
            verify.qsa_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
        }
        if verify.ple_commit_ptrs.is_none()
            && let Some(ple_hist) = ple_conv_hist
        {
            let mut ptrs = Vec::new();
            let mut count = 0usize;
            for ple in ple_states.iter_mut().flatten() {
                ptrs.push(ple_hist.device_ptr(stream).0);
                ptrs.push(ple.conv.device_ptr_mut(stream).0);
                ptrs.push(ple.token_hist.device_ptr_mut(stream).0);
                count += 1;
            }
            if count > 0 {
                verify.ple_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
                verify.num_ple_layers = count;
            }
        }
        Ok(())
    }

    pub(super) fn ensure_commit_graph(
        &mut self,
        slot: usize,
        use_aux: bool,
    ) -> anyhow::Result<bool> {
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();
        let keep = slot + 1;

        self.ensure_commit_ptr_tables(use_aux)?;
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let ops = &self.ops;
        let gdn_commit_ptrs = verify.gdn_commit_ptrs.as_ref();
        let qsa_commit_ptrs = verify.qsa_commit_ptrs.as_ref();
        let ple_commit_ptrs = verify.ple_commit_ptrs.as_ref();
        let num_gdn = verify.gdn_rec_k.len();
        let num_qsa = verify.qsa_idx_tail_hist.len();
        let num_ple = verify.num_ple_layers;
        let gdn_state_mode = self.gdn_state_mode;
        let ckey = (slot, use_aux);
        if verify.commit_graphs.contains_key(&ckey) {
            return Ok(false);
        }
        let label = format!("qwen4_commit_slot{slot}_a{}", usize::from(use_aux));
        let graph = capture_graph(stream, &label, || {
            if let Some(ptrs) = gdn_commit_ptrs {
                match gdn_state_mode {
                    Qwen4GdnStateMode::F32 => ops.gdn_commit_replay_batch(
                        stream,
                        ptrs,
                        num_gdn,
                        slot,
                        gdn_conv_stride,
                        keep,
                        None,
                        nk,
                        nv,
                    )?,
                    Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => ops
                        .gdn_commit_replay_batch_u16(
                            stream,
                            ptrs,
                            num_gdn,
                            slot,
                            gdn_conv_stride,
                            keep,
                            None,
                            nk,
                            nv,
                            gdn_state_mode == Qwen4GdnStateMode::Bf16,
                        )?,
                    Qwen4GdnStateMode::Fp8 => ops.gdn_commit_replay_batch_fp8(
                        stream,
                        ptrs,
                        num_gdn,
                        slot,
                        gdn_conv_stride,
                        keep,
                        None,
                        nk,
                        nv,
                    )?,
                }
            }
            ops.qsa_ple_commit_batch(
                stream,
                qsa_commit_ptrs,
                num_qsa,
                qsa_tail_stride,
                ple_commit_ptrs,
                num_ple,
                ple_conv_stride,
                None,
                slot,
                None,
            )?;
            Ok(())
        })?;
        verify.commit_graphs.insert(ckey, graph);
        Ok(true)
    }

    pub(super) fn ensure_commit_devslot_graph(&mut self, use_aux: bool) -> anyhow::Result<bool> {
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();

        self.ensure_commit_ptr_tables(use_aux)?;
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        if verify.commit_devslot_graphs.contains_key(&use_aux) {
            return Ok(false);
        }
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let ops = &self.ops;
        let gdn_commit_ptrs = verify.gdn_commit_ptrs.as_ref();
        let qsa_commit_ptrs = verify.qsa_commit_ptrs.as_ref();
        let ple_commit_ptrs = verify.ple_commit_ptrs.as_ref();
        let num_gdn = verify.gdn_rec_k.len();
        let num_qsa = verify.qsa_idx_tail_hist.len();
        let num_ple = verify.num_ple_layers;
        let slot_dev = &verify.slot_dev;
        let ple_hist_dev = &verify.ple_hist_dev;
        let gdn_state_mode = self.gdn_state_mode;
        let label = format!("qwen4_commit_devslot_a{}", usize::from(use_aux));
        let graph = capture_graph(stream, &label, || {
            if let Some(ptrs) = gdn_commit_ptrs {
                match gdn_state_mode {
                    Qwen4GdnStateMode::F32 => ops.gdn_commit_replay_batch_slot(
                        stream,
                        ptrs,
                        num_gdn,
                        0,
                        gdn_conv_stride,
                        1,
                        None,
                        nk,
                        nv,
                        Some(slot_dev),
                    )?,
                    Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => ops
                        .gdn_commit_replay_batch_u16_slot(
                            stream,
                            ptrs,
                            num_gdn,
                            0,
                            gdn_conv_stride,
                            1,
                            None,
                            nk,
                            nv,
                            gdn_state_mode == Qwen4GdnStateMode::Bf16,
                            Some(slot_dev),
                        )?,
                    Qwen4GdnStateMode::Fp8 => ops.gdn_commit_replay_batch_fp8_slot(
                        stream,
                        ptrs,
                        num_gdn,
                        0,
                        gdn_conv_stride,
                        1,
                        None,
                        nk,
                        nv,
                        Some(slot_dev),
                    )?,
                }
            }
            ops.qsa_ple_commit_batch(
                stream,
                qsa_commit_ptrs,
                num_qsa,
                qsa_tail_stride,
                ple_commit_ptrs,
                num_ple,
                ple_conv_stride,
                Some(ple_hist_dev),
                0,
                Some(slot_dev),
            )?;
            Ok(())
        })?;
        verify.commit_devslot_graphs.insert(use_aux, graph);
        Ok(true)
    }

    pub(super) fn commit_verify_slot(
        &mut self,
        slot: usize,
        committed_tokens: &[u32],
        use_aux: bool,
    ) -> anyhow::Result<()> {
        let _ = self.ensure_commit_graph(slot, use_aux)?;
        let verify = self
            .verify
            .as_ref()
            .expect("verify requires verify runtime");
        let has_ple_hist = verify.ple_conv_hist.is_some();
        let ckey = (slot, use_aux);
        verify.commit_graphs.launch(&ckey)?;

        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        for &t in committed_tokens {
            self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
        }
        if has_ple_hist {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_htod(&self.ple_hist_host, &mut ple.token_hist)?;
            }
        }
        Ok(())
    }

    /// Commits a winning 1-leaf 2-branch tree path `[0..=branch_parent, leaf_row]` (`keep = branch_parent + 2`):
    /// replays GDN along `[0..=bp, leaf_row]`, copies the single leaf QSA KV slot from
    /// `old_pos + leaf_row` into `old_pos + bp + 1`, restores `idx_tail` + optional leaf group key,
    /// and commits PLE conv/history state.
    #[expect(
        clippy::too_many_lines,
        reason = "replays GDN, QSA KV, BF16/FP8 indexer leaf, and PLE state for 1-leaf verify commit"
    )]
    pub(super) fn commit_verify_leaf(
        &mut self,
        branch_parent: usize,
        leaf_row: usize,
        old_pos: usize,
        committed_tokens: &[u32],
        use_aux: bool,
    ) -> anyhow::Result<()> {
        // Ensure `gdn_commit_ptrs` is initialized.
        let _ = self.ensure_commit_graph(0, use_aux)?;
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let idx_dim = self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();
        let keep = branch_parent + 2;
        let leaf_pos = old_pos + branch_parent + 1;
        let src_kv_pos = old_pos + leaf_row;
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };

        let verify = self
            .verify
            .as_ref()
            .expect("verify requires verify runtime");
        if let Some(ptrs) = verify.gdn_commit_ptrs.as_ref() {
            match self.gdn_state_mode {
                Qwen4GdnStateMode::F32 => self.ops.gdn_commit_replay_batch(
                    stream,
                    ptrs,
                    verify.gdn_rec_k.len(),
                    leaf_row,
                    gdn_conv_stride,
                    keep,
                    Some(leaf_row),
                    nk,
                    nv,
                )?,
                Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => {
                    self.ops.gdn_commit_replay_batch_u16(
                        stream,
                        ptrs,
                        verify.gdn_rec_k.len(),
                        leaf_row,
                        gdn_conv_stride,
                        keep,
                        Some(leaf_row),
                        nk,
                        nv,
                        self.gdn_state_mode == Qwen4GdnStateMode::Bf16,
                    )?;
                }
                Qwen4GdnStateMode::Fp8 => {
                    self.ops.gdn_commit_replay_batch_fp8(
                        stream,
                        ptrs,
                        verify.gdn_rec_k.len(),
                        leaf_row,
                        gdn_conv_stride,
                        keep,
                        Some(leaf_row),
                        nk,
                        nv,
                    )?;
                }
            }
        }
        let mut qsa_idx = 0usize;
        for state in &mut self.layers {
            if let LayerState::Full(q) = state {
                q.kv.copy_slot(stream, src_kv_pos, leaf_pos, &self.config)?;
                let t_src = &verify.qsa_idx_tail_hist[qsa_idx];
                stream.memcpy_dtod(
                    &t_src.slice(leaf_row * qsa_tail_stride..(leaf_row + 1) * qsa_tail_stride),
                    &mut q.idx_tail,
                )?;
                if (leaf_pos & 3) == 3 {
                    let g = leaf_pos >> 2;
                    match &mut q.k_comp_cache {
                        KCompCache::Bf16(buf) => {
                            stream.memcpy_dtod(
                                &verify.qsa_leaf_k_comp[qsa_idx],
                                &mut buf.slice_mut(g * idx_dim..(g + 1) * idx_dim),
                            )?;
                        }
                        KCompCache::Fp8(buf) => {
                            let ptr = buf.device_ptr_mut(stream).0;
                            self.ops.qsa_indexer_write_leaf_fp8(
                                stream,
                                &verify.qsa_leaf_k_comp[qsa_idx],
                                ptr,
                                g,
                            )?;
                        }
                    }
                }
                qsa_idx += 1;
            }
        }
        if let Some(ple_hist) = &verify.ple_conv_hist {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_dtod(
                    &ple_hist.slice(leaf_row * ple_conv_stride..(leaf_row + 1) * ple_conv_stride),
                    &mut ple.conv,
                )?;
            }
        }
        for &t in committed_tokens {
            self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
        }
        if verify.ple_conv_hist.is_some() {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_htod(&self.ple_hist_host, &mut ple.token_hist)?;
            }
        }
        Ok(())
    }
}
