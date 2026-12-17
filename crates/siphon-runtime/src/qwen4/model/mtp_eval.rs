//! Qwen 4 teacher-forcing evaluation and MTP forward / state-sync helpers.

use super::*;

impl Qwen4Model {
    /// Reads the last computed BF16 logits (`[vocab_size]`) to the host as F32.
    ///
    /// # Errors
    ///
    /// Returns an error if the device-to-host copy fails.
    pub fn logits_f32(&self) -> anyhow::Result<Vec<f32>> {
        let raw = self.stream.clone_dtoh(&self.scratch.logits)?;
        Ok(raw.into_iter().map(bf16::to_f32).collect())
    }

    /// Runs exact teacher-forcing evaluation over `tokens[0..T-1]` predicting `tokens[1..T]`,
    /// returning exact full-vocabulary perplexity, Shannon entropy, top-1 accuracy, and
    /// optionally saving/comparing exact F32 full-vocabulary log-probs on GPU.
    ///
    /// Lazily allocates a small chunk-sized logits scratch buffer (`~15-45 MiB`) so normal
    /// serving incurs zero extra VRAM overhead. When `--fp8-dense` is active, evaluates in
    /// 8-token chunks so every dense projection runs on the exact `gemv_fp8_rows` decode path.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens.len() < 2`, exceeds model capacity, I/O fails, or any CUDA
    /// kernel fails.
    #[expect(
        clippy::too_many_lines,
        reason = "chunked teacher-forcing eval with optional streaming save and exact GPU KL compare"
    )]
    pub fn eval_sequence(
        &mut self,
        tokens: &[u32],
        opts: &EvalOptions<'_>,
    ) -> anyhow::Result<SequenceEval> {
        ensure!(
            tokens.len() >= 2,
            "eval_sequence requires at least 2 tokens, got {}",
            tokens.len()
        );
        let num_positions = tokens.len() - 1;
        ensure!(
            num_positions <= self.capacity,
            "eval sequence length {num_positions} exceeds capacity {}",
            self.capacity
        );

        self.reset()?;
        self.ensure_active_mapped(num_positions)?;

        let vocab = self.config.vocab_size;
        let h = self.config.hidden_size;
        let env_eval_chunk = std::env::var("SIPHON_EVAL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let eval_chunk = env_eval_chunk
            .unwrap_or(EVAL_CHUNK)
            .min(self.scratch.max_chunk)
            .min(num_positions);

        let mut logits_dev = self.stream.alloc_zeros::<bf16>(eval_chunk * vocab)?;
        let mut targets_dev = self.stream.alloc_zeros::<u32>(eval_chunk)?;
        let mut target_logp_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;
        let mut entropy_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;
        let mut top1_id_dev = self.stream.alloc_zeros::<u32>(eval_chunk)?;
        let mut top1_logp_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;

        let need_logp_buf = opts.save_ref_logprobs.is_some() || opts.compare_ref_logprobs.is_some();
        let mut logp_f32_dev = if need_logp_buf {
            Some(self.stream.alloc_zeros::<f32>(eval_chunk * vocab)?)
        } else {
            None
        };
        let mut logp_host = if need_logp_buf {
            vec![0.0f32; eval_chunk * vocab]
        } else {
            Vec::new()
        };

        let mut save_writer = if let Some(path) = opts.save_ref_logprobs {
            let file = File::create(path)
                .with_context(|| format!("creating ref logprobs file {}", path.display()))?;
            let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
            w.write_all(&LOGPROBS_MAGIC)?;
            w.write_all(&(num_positions as u64).to_le_bytes())?;
            w.write_all(&(vocab as u64).to_le_bytes())?;
            Some(w)
        } else {
            None
        };

        let mut ref_reader = if let Some(path) = opts.compare_ref_logprobs {
            let file = File::open(path)
                .with_context(|| format!("opening ref logprobs file {}", path.display()))?;
            let mut r = BufReader::with_capacity(8 * 1024 * 1024, file);
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            ensure!(
                magic == LOGPROBS_MAGIC,
                "{}: invalid logprobs magic {magic:?}",
                path.display()
            );
            let mut u64_buf = [0u8; 8];
            r.read_exact(&mut u64_buf)?;
            let file_positions = u64::from_le_bytes(u64_buf);
            r.read_exact(&mut u64_buf)?;
            let file_vocab = u64::from_le_bytes(u64_buf);
            ensure!(
                file_positions == num_positions as u64,
                "{}: ref has {file_positions} positions, current sequence has {num_positions}",
                path.display()
            );
            ensure!(
                file_vocab == vocab as u64,
                "{}: ref has vocab {file_vocab}, model has vocab {vocab}",
                path.display()
            );
            Some(r)
        } else {
            None
        };

        let mut cmp_bufs = if ref_reader.is_some() {
            Some((
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // ref_target_logp
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // ref_entropy
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // kl_fwd
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // kl_rev
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // jsd
                self.stream.alloc_zeros::<u32>(eval_chunk)?, // top1_agree
                self.stream.alloc_zeros::<u32>(eval_chunk)?, // top5_hit
            ))
        } else {
            None
        };

        let mut sum_nll = 0.0f64;
        let mut sum_entropy = 0.0f64;
        let mut top1_correct = 0usize;

        let mut sum_ref_nll = 0.0f64;
        let mut sum_ref_entropy = 0.0f64;
        let mut sum_kl_fwd = 0.0f64;
        let mut sum_kl_rev = 0.0f64;
        let mut sum_jsd = 0.0f64;
        let mut sum_top1_agree = 0usize;
        let mut sum_top5_hit = 0usize;
        let mut abs_nll_diffs = if ref_reader.is_some() {
            Vec::with_capacity(num_positions)
        } else {
            Vec::new()
        };

        let mut tgt_lp_h = vec![0.0f32; eval_chunk];
        let mut ent_h = vec![0.0f32; eval_chunk];
        let mut top1_h = vec![0u32; eval_chunk];
        let mut ref_tgt_lp_h = vec![0.0f32; eval_chunk];
        let mut ref_ent_h = vec![0.0f32; eval_chunk];
        let mut kl_fwd_h = vec![0.0f32; eval_chunk];
        let mut kl_rev_h = vec![0.0f32; eval_chunk];
        let mut jsd_h = vec![0.0f32; eval_chunk];
        let mut agree_h = vec![0u32; eval_chunk];
        let mut top5_h = vec![0u32; eval_chunk];

        for chunk_start in (0..num_positions).step_by(eval_chunk) {
            let rows = (num_positions - chunk_start).min(eval_chunk);
            let in_slice = &tokens[chunk_start..chunk_start + rows];
            let tgt_slice = &tokens[chunk_start + 1..chunk_start + 1 + rows];

            self.stage_ple_single(in_slice, None)?;
            self.stream
                .memcpy_htod(in_slice, &mut self.scratch.token_ids.slice_mut(..rows))?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + rows) > self.config.indexer_budget;
            self.forward_chunk(rows, false, run_select, false)?;

            for &t in in_slice {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }
            self.pos += rows;

            // Final HC mixer on all `rows` tokens.
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                &self.config,
                &self.weights.final_hc,
                &mut self.scratch,
                rows,
            )?;

            // Project `mixed[..rows * h]` -> `logits_dev[..rows * vocab]`.
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = logits_dev.slice_mut(..rows * vocab);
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

            self.stream
                .memcpy_htod(tgt_slice, &mut targets_dev.slice_mut(..rows))?;

            if save_writer.is_some() || ref_reader.is_none() {
                let out_lp = if save_writer.is_some() {
                    logp_f32_dev.as_mut()
                } else {
                    None
                };
                self.ops.log_softmax_eval(
                    &self.stream,
                    &logits_dev.slice(..rows * vocab),
                    &targets_dev.slice(..rows),
                    out_lp,
                    &mut target_logp_dev.slice_mut(..rows),
                    &mut entropy_dev.slice_mut(..rows),
                    &mut top1_id_dev.slice_mut(..rows),
                    &mut top1_logp_dev.slice_mut(..rows),
                    rows,
                    vocab,
                )?;
                if let Some(writer) = &mut save_writer {
                    let lp_dev = logp_f32_dev.as_ref().expect("allocated for save");
                    self.stream.memcpy_dtoh(
                        &lp_dev.slice(..rows * vocab),
                        &mut logp_host[..rows * vocab],
                    )?;
                    self.stream.synchronize()?;
                    write_f32_le_slice(writer, &logp_host[..rows * vocab])?;
                }
                if ref_reader.is_none() {
                    self.stream
                        .memcpy_dtoh(&target_logp_dev.slice(..rows), &mut tgt_lp_h[..rows])?;
                    self.stream
                        .memcpy_dtoh(&entropy_dev.slice(..rows), &mut ent_h[..rows])?;
                    self.stream
                        .memcpy_dtoh(&top1_id_dev.slice(..rows), &mut top1_h[..rows])?;
                    self.stream.synchronize()?;
                    for i in 0..rows {
                        sum_nll -= f64::from(tgt_lp_h[i]);
                        sum_entropy += f64::from(ent_h[i]);
                        if top1_h[i] == tgt_slice[i] {
                            top1_correct += 1;
                        }
                    }
                }
            }

            if let (
                Some(reader),
                Some(lp_dev),
                Some((ref_tgt_d, ref_ent_d, kl_fwd_d, kl_rev_d, jsd_d, agree_d, top5_d)),
            ) = (&mut ref_reader, &mut logp_f32_dev, &mut cmp_bufs)
            {
                read_f32_le_slice(reader, &mut logp_host[..rows * vocab])?;
                self.stream.memcpy_htod(
                    &logp_host[..rows * vocab],
                    &mut lp_dev.slice_mut(..rows * vocab),
                )?;
                self.ops.compare_logprobs_f32(
                    &self.stream,
                    &lp_dev.slice(..rows * vocab),
                    &logits_dev.slice(..rows * vocab),
                    &targets_dev.slice(..rows),
                    &mut ref_tgt_d.slice_mut(..rows),
                    &mut target_logp_dev.slice_mut(..rows),
                    &mut ref_ent_d.slice_mut(..rows),
                    &mut entropy_dev.slice_mut(..rows),
                    &mut kl_fwd_d.slice_mut(..rows),
                    &mut kl_rev_d.slice_mut(..rows),
                    &mut jsd_d.slice_mut(..rows),
                    &mut agree_d.slice_mut(..rows),
                    &mut top5_d.slice_mut(..rows),
                    &mut top1_id_dev.slice_mut(..rows),
                    rows,
                    vocab,
                )?;
                self.stream
                    .memcpy_dtoh(&ref_tgt_d.slice(..rows), &mut ref_tgt_lp_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&target_logp_dev.slice(..rows), &mut tgt_lp_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&ref_ent_d.slice(..rows), &mut ref_ent_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&entropy_dev.slice(..rows), &mut ent_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&kl_fwd_d.slice(..rows), &mut kl_fwd_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&kl_rev_d.slice(..rows), &mut kl_rev_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&jsd_d.slice(..rows), &mut jsd_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&agree_d.slice(..rows), &mut agree_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&top5_d.slice(..rows), &mut top5_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&top1_id_dev.slice(..rows), &mut top1_h[..rows])?;
                self.stream.synchronize()?;

                for i in 0..rows {
                    let test_logp = f64::from(tgt_lp_h[i]);
                    let ref_logp = f64::from(ref_tgt_lp_h[i]);
                    sum_nll -= test_logp;
                    sum_entropy += f64::from(ent_h[i]);
                    if top1_h[i] == tgt_slice[i] {
                        top1_correct += 1;
                    }
                    sum_ref_nll -= ref_logp;
                    sum_ref_entropy += f64::from(ref_ent_h[i]);
                    sum_kl_fwd += f64::from(kl_fwd_h[i]);
                    sum_kl_rev += f64::from(kl_rev_h[i]);
                    sum_jsd += f64::from(jsd_h[i]);
                    sum_top1_agree += agree_h[i] as usize;
                    sum_top5_hit += top5_h[i] as usize;
                    abs_nll_diffs.push((ref_logp - test_logp).abs());
                }
            }
        }

        if let Some(mut writer) = save_writer {
            writer.flush()?;
        }

        let n = num_positions as f64;
        let mean_nll = sum_nll / n;
        let ppl = mean_nll.exp();
        let mean_entropy = sum_entropy / n;
        let top1_acc = (top1_correct as f64) / n;

        let comparison = if ref_reader.is_some() {
            let ref_mean_nll = sum_ref_nll / n;
            let ref_ppl = ref_mean_nll.exp();
            abs_nll_diffs.sort_by(f64::total_cmp);
            let mean_abs_nll_diff = abs_nll_diffs.iter().sum::<f64>() / n;
            let p95_idx = ((abs_nll_diffs.len() * 95) / 100).min(abs_nll_diffs.len() - 1);
            let p95_abs_nll_diff = abs_nll_diffs[p95_idx];
            let max_abs_nll_diff = abs_nll_diffs.last().copied().unwrap_or(0.0);
            Some(LogprobComparison {
                ref_mean_nll,
                ref_ppl,
                delta_ppl: ppl - ref_ppl,
                delta_nll: mean_nll - ref_mean_nll,
                ref_mean_entropy: sum_ref_entropy / n,
                kl_fwd: sum_kl_fwd / n,
                kl_rev: sum_kl_rev / n,
                jsd: sum_jsd / n,
                top1_agree: (sum_top1_agree as f64) / n,
                top5_hit: (sum_top5_hit as f64) / n,
                mean_abs_nll_diff,
                p95_abs_nll_diff,
                max_abs_nll_diff,
            })
        } else {
            None
        };

        Ok(SequenceEval {
            num_positions,
            mean_nll,
            ppl,
            mean_entropy,
            top1_acc,
            comparison,
        })
    }

    pub(super) fn mtp_sync_one_from_last_hyper(&mut self, token: u32) -> anyhow::Result<()> {
        let hc_h = self.config.hc_hidden_size();
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
        }
        self.mtp_sync_from_hyper_in(&[token])
    }

    pub(super) fn mtp_sync_from_hyper_in(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let mut tok_view = self.scratch.token_ids.slice_mut(..rows);
        self.stream.memcpy_htod(tokens, &mut tok_view)?;
        let cur_pos = self.mtp.as_ref().expect("mtp present").pos;
        let pos_i32 = i32::try_from(cur_pos)?;
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
        }
        let run_select = (cur_pos + rows) > self.config.indexer_budget;
        if rows <= MAX_QWEN4_VERIFY {
            let skey = (rows, run_select);
            let need_capture = !self
                .mtp
                .as_ref()
                .expect("mtp present")
                .sync_graphs
                .contains_key(&skey);
            if need_capture {
                let label = format!("qwen4_mtp_sync_r{rows}_s{}", usize::from(run_select));
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        rows,
                        false,
                        run_select,
                        false,
                        MtpHeadMode::FullLogits,
                        None,
                        false,
                        false,
                        false,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("mtp present")
                    .sync_graphs
                    .insert(skey, graph);
            }
            self.mtp
                .as_ref()
                .expect("mtp present")
                .sync_graphs
                .launch(&skey)?;
        } else {
            self.mtp_forward(
                rows,
                false,
                run_select,
                false,
                MtpHeadMode::FullLogits,
                None,
                false,
                false,
                false,
            )?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.pos += rows;
        }
        Ok(())
    }

    pub(super) fn mtp_sync_from_hyper_in_mm(
        &mut self,
        tokens: &[u32],
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
    ) -> anyhow::Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let mut tok_view = self.scratch.token_ids.slice_mut(..rows);
        self.stream.memcpy_htod(tokens, &mut tok_view)?;
        let cur_pos = self.mtp.as_ref().expect("mtp present").pos;
        let pos_i32 = i32::try_from(cur_pos)?;
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
        }
        let run_select = (cur_pos + rows) > self.config.indexer_budget;
        self.mtp_forward_mm(
            rows,
            false,
            run_select,
            false,
            MtpHeadMode::FullLogits,
            None,
            false,
            false,
            false,
            visuals,
            mrope,
        )?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos += rows;
        }
        Ok(())
    }

    /// Runs the bundled 1-layer MTP drafter on `mtp.hyper_in[..rows]` and `scratch.token_ids[..rows]`.
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "keeps MTP 1-layer forward and CUDA-graph capture flags explicit"
    )]
    pub(super) fn mtp_forward(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        save_hyper_out: bool,
        head_mode: MtpHeadMode,
        shortlist: Option<(usize, usize)>,
        allow_aux_fork: bool,
        prefer_flashhead: bool,
        from_verify_hyper: bool,
    ) -> anyhow::Result<()> {
        self.mtp_forward_mm(
            rows,
            compute_logits,
            run_select,
            save_hyper_out,
            head_mode,
            shortlist,
            allow_aux_fork,
            prefer_flashhead,
            from_verify_hyper,
            &[],
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "keeps MTP 1-layer forward, visual scatter, 3D M-RoPE, and CUDA-graph capture flags explicit"
    )]
    pub(super) fn mtp_forward_mm(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        save_hyper_out: bool,
        head_mode: MtpHeadMode,
        shortlist: Option<(usize, usize)>,
        allow_aux_fork: bool,
        prefer_flashhead: bool,
        from_verify_hyper: bool,
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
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

        let mtp_w: &Qwen4MtpWeights = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp = self.mtp.as_mut().context("MTP runtime not initialized")?;

        if from_verify_hyper {
            if self.dflash2.is_none() {
                self.stream
                    .memcpy_dtod(&mtp.idx_tail_post0, &mut mtp.state.idx_tail)?;
            }
            let slot = rows - 1;
            self.stream.memcpy_dtod(
                &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                &mut mtp.last_target_hyper,
            )?;
        }

        // 1. Dual-stream input fusion (`residual_linear_shared`):
        //    `e = fc_embedding(rms_norm_1p(embed[tok], pre_fc_norm_embedding))`
        //    `h[s] = fc_hidden(rms_norm_1p(hyper_in[s], pre_fc_norm_hidden[s]))`
        //    `hyper = h[s] + e`
        self.ops.embed_only(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut mtp.embed_in.slice_mut(..rows * h),
            rows,
            h,
        )?;
        for &(dst_row, ref emb, count) in visuals {
            self.ops.scatter_hyper(
                &self.stream,
                emb,
                &mut mtp.embed_in.slice_mut(..rows * h),
                dst_row,
                count,
                h,
                1,
            )?;
        }
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.embed_in.slice(..rows * h),
            &mtp_w.pre_fc_norm_embedding,
            &mut mtp.embed_norm.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;
        let hyper_src = if from_verify_hyper {
            mtp.verify_hyper.slice(..rows * hc_h)
        } else {
            mtp.hyper_in.slice(..rows * hc_h)
        };
        self.ops.rms_norm_1p(
            &self.stream,
            &hyper_src,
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

        // 2. Attention HC pre-mix + QSA layer 0 + HC inject.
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

        let fused_prep_idx = !run_select && (1..=8).contains(&rows) && mrope.is_none();
        if fused_prep_idx && let QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s } = &mut mtp.state.kv {
            let k_comp_ptr = mtp.state.k_comp_cache.device_ptr_mut_u64(&self.stream);
            let idx_fp8 = mtp.state.k_comp_cache.is_fp8();
            self.ops.qsa_prep_kv_idx_k_fp8_raw(
                &self.stream,
                &self.scratch.qkv.slice(..rows * q_dim * 2),
                &self.scratch.k_proj.slice(..rows * kv_dim),
                &self.scratch.v_proj.slice(..rows * kv_dim),
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.q_norm,
                &qsa.k_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                k_q,
                k_s,
                v_q,
                v_s,
                &mut mtp.state.idx_tail,
                k_comp_ptr,
                idx_fp8,
                &mtp.pos_dev,
                rows,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                eps,
                rope_theta,
            )?;
        } else {
            mtp.state.kv.prep_kv_mrope(
                &self.ops,
                &self.stream,
                &self.scratch.qkv.slice(..rows * q_dim * 2),
                &self.scratch.k_proj.slice(..rows * kv_dim),
                &self.scratch.v_proj.slice(..rows * kv_dim),
                &qsa.q_norm,
                &qsa.k_norm,
                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                &mtp.pos_dev,
                None,
                mrope,
                rows,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                eps,
                rope_theta,
            )?;
            let k_comp_ptr = mtp.state.k_comp_cache.device_ptr_mut_u64(&self.stream);
            let idx_fp8 = mtp.state.k_comp_cache.is_fp8();
            self.ops.qsa_indexer_mrope_raw(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_q_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.q_idx,
                &mut mtp.state.idx_tail,
                k_comp_ptr,
                idx_fp8,
                &mut self.scratch.selected_groups,
                &mut self.scratch.idx_scores,
                &mtp.pos_dev,
                mrope,
                rows,
                group_budget,
                self.scratch.max_groups,
                eps,
                rope_theta,
                run_select,
            )?;
        }
        mtp.state.kv.attention(
            &self.ops,
            &self.stream,
            &self.scratch.z_or_q.slice(..rows * q_dim),
            &self.scratch.core_or_gate.slice(..rows * q_dim),
            &self.scratch.selected_groups,
            self.scratch.qsa_host_stage.as_mut(),
            self.scratch.qsa_split.as_mut(),
            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
            &mtp.pos_dev,
            None,
            None,
            rows,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            group_budget,
            !run_select,
        )?;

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

        // Fused Attention HC inject + MLP HC RMSNorm (PDL), then MLP HC pre-mix.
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

        // 3. MLP HC pre-mix + routed MoE + HC inject.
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

        let moe = &mtp_w.moe;
        let use_nvfp4_dedup = matches!(moe.routed, Qwen4MtpRoutedExperts::Nvfp4 { .. })
            && (2..=64).contains(&rows)
            && cfg.num_experts == 256
            && cfg.num_experts_per_tok == 8
            && cfg.moe_intermediate_size == 512
            && h == 2048;
        let mut fused_shared_swiglu = false;
        let mut shared_forked = false;
        let mut did_router = false;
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
            } else if allow_aux_fork
                && rows == 1
                && h == 2048
                && s_inter == 512
                && let (
                    Qwen4DenseMatrix::Fp8(sg_f),
                    Qwen4DenseMatrix::Fp8(su_f),
                    Qwen4DenseMatrix::Fp8(sd_f),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                )
            {
                self.fork_event.record(&self.stream)?;
                self.aux_stream.wait(&self.fork_event)?;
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
                if cfg.num_experts == 256 && cfg.num_experts_per_tok <= 16 {
                    self.ops.moe_router_gemv_top8_bf16(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.router_done,
                        rows,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                    did_router = true;
                } else {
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
                }
            } else {
                if rows == 1
                    && !use_nvfp4_dedup
                    && h == 2048
                    && cfg.num_experts == 256
                    && cfg.num_experts_per_tok <= 16
                {
                    self.ops.moe_router_gemv_top8_bf16(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.router_done,
                        rows,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                    did_router = true;
                } else if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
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
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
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
        let shared_ready = shared_forked.then_some(&self.join_event);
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
                shared_ready,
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
                shared_ready,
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

        if save_hyper_out && !(rows > 1 && compute_logits) {
            self.stream
                .memcpy_dtod(&self.scratch.hyper.slice(..hc_h), &mut mtp.hyper_out)?;
        }

        // 4. Final MTP HC mixer + shared `lm_head` + greedy argmax on the last row only.
        if compute_logits {
            if rows > 1 {
                let last_hc_start = (rows - 1) * hc_h;
                self.stream.memcpy_dtod(
                    &self
                        .scratch
                        .hyper
                        .slice(last_hc_start..last_hc_start + hc_h),
                    &mut mtp.hyper_out,
                )?;
                self.stream
                    .memcpy_dtod(&mtp.hyper_out, &mut self.scratch.hyper.slice_mut(..hc_h))?;
            }
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &mtp_w.final_hc,
                &mut self.scratch,
                1,
            )?;
            let last_hidden = self.scratch.mixed.slice(..h);
            if self.dflash2.is_some() {
                self.stream.memcpy_dtod(&last_hidden, &mut mtp.last_h_mtp)?;
            }
            // Use FlashHead semantic clusters (16K tokens by default) across both greedy and
            // fused-sampled MTP drafting (4x–6x less NVFP4 LM-head bandwidth and compact-sampler
            // work than the 96K static shortlist; 100% lossless via exact target verification).
            // Set `SIPHON_MTP_FLASHHEAD_ALWAYS=0` to revert to the static 96K shortlist.
            let fh_enabled =
                std::env::var("SIPHON_MTP_FLASHHEAD_ALWAYS").ok().as_deref() != Some("0");
            let fh_step1 = std::env::var("SIPHON_MTP_FLASHHEAD_STEP1").ok().as_deref() == Some("1");
            let use_fh = self.dflash2.is_none()
                && mtp.flashhead.is_some()
                && (shortlist.is_none()
                    || ((fh_enabled || (prefer_flashhead && fh_step1))
                        && matches!(head_mode, MtpHeadMode::Greedy | MtpHeadMode::FusedSampled)));
            let did_fused = match head_mode {
                MtpHeadMode::Greedy => {
                    if use_fh && let Some(fh) = &mut mtp.flashhead {
                        let (w, s, s2, vocab_n) = if let Some(nv) = &mtp.nvfp4_lm_head {
                            (&nv.w, &nv.s, &nv.s2, nv.vocab)
                        } else if let Qwen4DenseMatrix::Nvfp4(nv) = &self.weights.lm_head
                            && nv.k == 2048
                        {
                            (&nv.w, &nv.s, &nv.s2, nv.rows)
                        } else {
                            unreachable!("FlashHead only built when NVFP4 lm_head is present")
                        };
                        self.ops.lm_head_nvfp4_flashhead_argmax_1row_conf(
                            &self.stream,
                            &fh.centroids_q,
                            &fh.centroids_s,
                            &fh.cluster_tile_start,
                            &fh.cluster_tile_count,
                            &fh.vocab_id_perm,
                            &mut fh.centroid_scores,
                            &mut fh.active_tiles,
                            w,
                            s,
                            s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            fh.num_clusters,
                            fh.budget_tiles,
                            vocab_n,
                        )?;
                        true
                    } else if let Some(nv_head) = &mtp.nvfp4_lm_head {
                        self.ops.lm_head_nvfp4_argmax_1row_conf(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            nv_head.vocab,
                            shortlist,
                        )?;
                        true
                    } else if let Qwen4DenseMatrix::Nvfp4(nv_head) = &self.weights.lm_head
                        && nv_head.k == 2048
                    {
                        self.ops.lm_head_nvfp4_argmax_1row_conf(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            nv_head.rows,
                            shortlist,
                        )?;
                        true
                    } else {
                        self.linear.lm_head_argmax(
                            &self.stream,
                            &self.ops,
                            &self.weights.lm_head,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut self.scratch.next_token,
                            1,
                        )?
                    }
                }
                MtpHeadMode::FusedSampled => {
                    if use_fh && let Some(fh) = &mut mtp.flashhead {
                        let (w, s, s2, vocab_n) = if let Some(nv) = &mtp.nvfp4_lm_head {
                            (&nv.w, &nv.s, &nv.s2, nv.vocab)
                        } else if let Qwen4DenseMatrix::Nvfp4(nv) = &self.weights.lm_head
                            && nv.k == 2048
                        {
                            (&nv.w, &nv.s, &nv.s2, nv.rows)
                        } else {
                            unreachable!("FlashHead only built when NVFP4 lm_head is present")
                        };
                        self.ops.lm_head_nvfp4_flashhead_sample_1row(
                            &self.stream,
                            &fh.centroids_q,
                            &fh.centroids_s,
                            &fh.cluster_tile_start,
                            &fh.cluster_tile_count,
                            &fh.vocab_id_perm,
                            &mut fh.centroid_scores,
                            &mut fh.active_tiles,
                            &mut fh.cand_ids_scratch,
                            w,
                            s,
                            s2,
                            &last_hidden,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            fh.num_clusters,
                            fh.budget_tiles,
                            vocab_n,
                        )?;
                        true
                    } else if let Some(nv_head) = &mtp.nvfp4_lm_head {
                        self.ops.lm_head_nvfp4_sample_1row(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            None,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            nv_head.vocab,
                            shortlist,
                        )?;
                        true
                    } else if let Qwen4DenseMatrix::Nvfp4(nv_head) = &self.weights.lm_head
                        && nv_head.k == 2048
                    {
                        self.ops.lm_head_nvfp4_sample_1row(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            None,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            nv_head.rows,
                            shortlist,
                        )?;
                        true
                    } else {
                        false
                    }
                }
                MtpHeadMode::FullLogits => false,
            };
            if !did_fused {
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &last_hidden,
                        &mut self.scratch.logits,
                    )],
                    1,
                    &mut self.fp8_scratch,
                )?;
                if head_mode == MtpHeadMode::Greedy {
                    self.ops.argmax_bf16(
                        &self.stream,
                        &self.scratch.logits,
                        &mut self.scratch.next_token,
                        cfg.vocab_size,
                    )?;
                }
            }
            if head_mode != MtpHeadMode::FullLogits {
                self.stream
                    .memcpy_dtod(&self.scratch.next_token, &mut mtp.pending_t1_tok)?;
                if from_verify_hyper && self.dflash2.is_none() {
                    self.stream.memcpy_dtod(
                        &self.scratch.next_token,
                        &mut mtp.draft_tokens_dev.slice_mut(..1),
                    )?;
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
            }
        }

        Ok(())
    }
}
