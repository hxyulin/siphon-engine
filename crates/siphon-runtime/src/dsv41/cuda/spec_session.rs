//! CUDA GPU speculative decoding adapter for DeepSeek-V4.1-Flash delegating the
//! verify/rollback/tree/stats state machine to [`crate::spec_session::SpecSession`].

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;

use super::dfly2::Dsv41CudaDfly2;
use super::dspark::Dsv41CudaDSpark;
use super::engine::{Dsv41CudaEngine, FastStageResult, GpuForwardMode};
use super::graphs::Dsv41CudaGraphStats;
use super::hybrid_moe::Dsv41HybridMoeStats;
use super::state::Dsv41CudaState;
use super::weights::Dsv41CudaMemStats;
use crate::dsv41::pp_net::Dsv41Stage0Client;
use crate::dsv41::spec::{
    CascadeSpecController, DSPARK_ADAPTIVE_EXTEND_PROB, DSPARK_ADAPTIVE_MAX_K,
    DSPARK_ADAPTIVE_STOP_PROB, Dsv41VerifyPolicy, HYBRID_DRAFT_OVERHEAD_COST,
    HYBRID_LOOKUP_MIN_LEN, HYBRID_TOKEN_MARGINAL_COST, apply_dspark_adaptive_tile8,
    apply_dspark_hybrid_adaptive_with_costs, dsv41_pipespec_env_enabled,
    extract_high_conf_dspark_pred_b, predict_pipespec_next_tokens,
    resolve_hybrid_lookup_and_neural_with_burst, select_dspark_tree_branch_adaptive,
    should_use_lookup_direct,
};
use crate::dsv41::{
    Dfly2Config, Dfly2Drafter, Dfly2Weights, Dsv41CaptureOpts, Dsv41Dflash2Bridge, Dsv41SpecMode,
    Dsv41SpecStats,
};
use crate::moe_spec::MoeSpecConfig;
use crate::prompt_lookup::{
    DEFAULT_TILE8_MAX_DRAFT, MAX_LOOKUP_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT, PromptLookupDraft,
};
use crate::spec_session::{
    AltBranchCommit, DraftLogits, DraftProposal, DraftSource, Drafter, LookupDrafter,
    SpecRoundOutcome, SpecSession, VerifyOutput, VerifyTarget,
};

#[expect(
    clippy::large_enum_variant,
    reason = "one-shot drafter source descriptor stored only for reload"
)]
enum Dsv41Dfly2Source {
    StreamingDir(PathBuf),
    InMemory(Dfly2Weights),
}

// ---------------------------------------------------------------------------
// CUDA VerifyTarget + Drafter Adapters for SpecSession
// ---------------------------------------------------------------------------

struct Dsv41CudaTarget {
    engine: Arc<Dsv41CudaEngine>,
    state: Dsv41CudaState,
    stage0_client: Option<Dsv41Stage0Client>,
    pipespec_enabled: bool,
    has_pending_pipespec: bool,
    mode: Dsv41SpecMode,
    dspark_gpu: Option<Dsv41CudaDSpark>,
    dfly2_gpu: Option<Result<Dsv41CudaDfly2>>,
    dfly2_source: Option<Dsv41Dfly2Source>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    last_dflash_taps: Vec<Vec<f32>>,
    pending_stage0_ms: f64,
    pending_stage1_ms: f64,
    pending_rb_verify_ms: f64,
    pending_pipespec_sub: u64,
    pending_pipespec_hits: u64,
}

impl Dsv41CudaTarget {
    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        let use_dspark = self.mode.uses_dspark();
        let use_dfly2 = matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        );
        let capture_dspark_hidden = use_dspark && self.dspark_gpu.is_some();
        let dflash_tap_layers = self
            .dflash2
            .as_ref()
            .map(|b| b.tap_layer_ids().to_vec())
            .unwrap_or_default();
        let capture_dfly2_target_layers = if use_dfly2 {
            self.dfly2_gpu
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .map(|d| d.config().target_index_layers.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden,
            dflash_tap_layers,
            capture_dfly2_target_layers,
            record_rollback_snapshot: record_rollback,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA stage forward helper unifying Remote-PP PipeSpec overlap and local single-pass tree verify"
    )]
    fn forward_stage_internal(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        record_decode_timing: bool,
        tree_branch: Option<usize>,
        pipespec_prefetch: Option<(&[u32], usize, bool)>,
    ) -> Result<FastStageResult> {
        if let Some(ref mut client) = self.stage0_client {
            ensure!(
                tree_branch.is_none(),
                "single-pass tree_branch is only supported on local single-node CUDA stages"
            );
            let t_s0 = Instant::now();
            let boundary =
                if self.pipespec_enabled && record_decode_timing && self.has_pending_pipespec {
                    self.has_pending_pipespec = false;
                    let (b, was_hit) = client.consume_or_forward_tokens(
                        tokens,
                        start_pos,
                        opts.record_rollback_snapshot,
                    )?;
                    if was_hit {
                        self.pending_pipespec_hits += 1;
                    }
                    b
                } else {
                    self.has_pending_pipespec = false;
                    client.forward_tokens(tokens, start_pos, opts.record_rollback_snapshot)?
                };
            let s0_ms = t_s0.elapsed().as_secs_f64() * 1e3;
            if self.pipespec_enabled
                && record_decode_timing
                && let Some((pred_tokens, next_pos, pred_record_rollback)) = pipespec_prefetch
            {
                client.submit_spec_prefetch(pred_tokens, next_pos, pred_record_rollback)?;
                self.pending_pipespec_sub += 1;
                self.has_pending_pipespec = true;
            }
            let t_s1 = Instant::now();
            let res = self.engine.forward_stage_cuda_internal(
                &mut self.state,
                Some(tokens),
                Some(&boundary),
                start_pos,
                opts,
                fwd_mode,
                None,
            )?;
            let s1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
            if record_decode_timing {
                self.pending_stage0_ms += s0_ms;
                self.pending_stage1_ms += s1_ms;
            }
            Ok(res)
        } else {
            self.engine.forward_stage_cuda_internal(
                &mut self.state,
                Some(tokens),
                None,
                start_pos,
                opts,
                fwd_mode,
                tree_branch,
            )
        }
    }

    fn unload_dspark(&mut self) -> Result<()> {
        if let Some(old) = self.dspark_gpu.take() {
            self.engine.gpu().stream().synchronize()?;
            drop(old);
            self.engine.gpu().stream().synchronize()?;
            let _ = self.engine.gpu().trim_mem_pool();
        }
        Ok(())
    }

    fn unload_dfly2(&mut self) -> Result<()> {
        if let Some(old) = self.dfly2_gpu.take() {
            self.engine.gpu().stream().synchronize()?;
            drop(old);
            self.engine.gpu().stream().synchronize()?;
            let _ = self.engine.gpu().trim_mem_pool();
        }
        Ok(())
    }

    fn copy_dspark_tap_row_to_last(&mut self, row_idx: usize) -> Result<()> {
        let row_dim =
            self.engine.config().dspark_target_layer_ids.len() * self.engine.config().hidden_size;
        let off = row_idx * row_dim;
        self.engine.gpu().stream().memcpy_dtod(
            &self.state.scratch.dspark_taps_gpu.slice(off..off + row_dim),
            &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
        )?;
        Ok(())
    }
}

impl VerifyTarget for Dsv41CudaTarget {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }

    fn current_pos(&self) -> usize {
        self.state.seq_len
    }

    fn supports_single_pass_tree(&self) -> bool {
        self.stage0_client.is_none()
    }

    fn reset_target(&mut self) -> Result<()> {
        self.state.reset()?;
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
            client.reset_pipespec_stats();
        }
        self.has_pending_pipespec = false;
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.reset()?;
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.last_dflash_taps.clear();
        self.pending_stage0_ms = 0.0;
        self.pending_stage1_ms = 0.0;
        self.pending_rb_verify_ms = 0.0;
        self.pending_pipespec_sub = 0;
        self.pending_pipespec_hits = 0;
        Ok(())
    }

    fn prefill_target(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        if let Some(Err(ref err)) = self.dfly2_gpu {
            bail!("GPU DFly-2 initialization failed: {err:#}");
        }
        let is_greedy = sampling.temperature <= 0.0;
        let opts = self.capture_opts(false, false);
        let fwd_mode = if is_greedy {
            GpuForwardMode::GpuArgmaxLast
        } else {
            GpuForwardMode::GpuLogitsLast
        };
        let chunk_size = if self.stage0_client.is_none() {
            let win = self.engine.config().sliding_window.max(1);
            if self.engine.has_hybrid_moe() {
                std::env::var("SIPHON_HYBRID_PREFILL_CHUNK")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or_else(|| 256.max(win))
            } else {
                win
            }
        } else {
            prompt.len()
        };
        let vocab = self.engine.config().vocab_size;
        let mut first_tok = 0u32;
        let mut chunk_start = 0usize;
        while chunk_start < prompt.len() {
            let chunk_end = (chunk_start + chunk_size).min(prompt.len());
            let chunk = &prompt[chunk_start..chunk_end];
            let res = self.forward_stage_internal(
                chunk,
                chunk_start,
                &opts,
                fwd_mode,
                false,
                None,
                None,
            )?;
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark_gpu
            {
                if chunk_start == 0 {
                    dspark.seed_prefill_gpu(
                        &self.engine,
                        &self.state.scratch.dspark_taps_gpu,
                        chunk.len(),
                    )?;
                } else {
                    dspark.commit_accepted_gpu(
                        &self.engine,
                        &self.state.scratch.dspark_taps_gpu,
                        chunk.len(),
                        chunk_start,
                    )?;
                }
                if chunk_end == prompt.len() {
                    self.copy_dspark_tap_row_to_last(chunk.len() - 1)?;
                }
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&res.output.dflash_taps, chunk.len(), chunk_start)?;
            }
            if chunk_end == prompt.len() {
                let vo = VerifyOutput {
                    logits: res.output.logits,
                    argmax_tokens: res.argmax_tokens,
                    vocab,
                };
                first_tok = vo.sample_row(0, sampling, rng)?;
            }
            chunk_start = chunk_end;
        }
        Ok(first_tok)
    }

    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        greedy: bool,
    ) -> Result<VerifyOutput> {
        let opts = self.capture_opts(false, false);
        let fwd_mode = if greedy {
            GpuForwardMode::GpuArgmaxLast
        } else {
            GpuForwardMode::GpuLogitsLast
        };
        let res =
            self.forward_stage_internal(&[token], start_pos, &opts, fwd_mode, true, None, None)?;
        self.last_dflash_taps = res.output.dflash_taps;
        Ok(VerifyOutput {
            logits: res.output.logits,
            argmax_tokens: res.argmax_tokens,
            vocab: self.engine.config().vocab_size,
        })
    }

    fn forward_verify(
        &mut self,
        verify_tokens: &[u32],
        start_pos: usize,
        want_logits: bool,
        single_pass_tree_slot: Option<usize>,
        pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput> {
        let opts = self.capture_opts(true, true);
        let verify_mode = if want_logits {
            GpuForwardMode::GpuLogitsAll
        } else {
            GpuForwardMode::GpuArgmaxAll
        };
        let ps = pipespec_pred.map(|(t, pos)| (t, pos, true));
        let res = self.forward_stage_internal(
            verify_tokens,
            start_pos,
            &opts,
            verify_mode,
            true,
            single_pass_tree_slot,
            ps,
        )?;
        self.last_dflash_taps = res.output.dflash_taps;
        Ok(VerifyOutput {
            logits: res.output.logits,
            argmax_tokens: res.argmax_tokens,
            vocab: self.engine.config().vocab_size,
        })
    }

    fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
        let needs_rollback = new_pos < self.state.seq_len;
        self.state.rollback_to(new_pos)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_pos)?;
            self.has_pending_pipespec = false;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.pending_stage0_ms += rb_ms;
            self.pending_rb_verify_ms += rb_ms;
        }
        Ok(())
    }

    fn commit_alt_branch_single_pass(&mut self) -> Result<()> {
        self.state.commit_alt_branch()
    }

    fn drain_target_stats(&mut self, stats: &mut Dsv41SpecStats) {
        stats.stage0_net_ms += std::mem::take(&mut self.pending_stage0_ms);
        stats.stage1_ms += std::mem::take(&mut self.pending_stage1_ms);
        stats.verify_ms += std::mem::take(&mut self.pending_rb_verify_ms);
        stats.pipespec_submitted += std::mem::take(&mut self.pending_pipespec_sub);
        stats.pipespec_hits += std::mem::take(&mut self.pending_pipespec_hits);
    }
}

struct Dsv41CudaDrafter {
    lookup: LookupDrafter,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    base_dspark_block_size: usize,
    hybrid_adaptive_draft: bool,
    hybrid_acc_ema: f32,
    hybrid_low_streak: usize,
    hybrid_skip_countdown: usize,
    last_hybrid_skipped: bool,
    cascade: CascadeSpecController,
}

impl Drafter<Dsv41CudaTarget> for Dsv41CudaDrafter {
    fn is_active(&self) -> bool {
        true
    }

    fn reset(&mut self) -> Result<()> {
        self.lookup.reset_state();
        self.dspark_next_k = self
            .base_dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.hybrid_acc_ema = 2.5;
        self.hybrid_low_streak = 0;
        self.hybrid_skip_countdown = 0;
        self.last_hybrid_skipped = false;
        Ok(())
    }

    fn on_prefill(
        &mut self,
        _target: &mut Dsv41CudaTarget,
        prompt: &[u32],
        first_tok: u32,
    ) -> Result<()> {
        self.lookup.observe_prefill(prompt, first_tok);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches CUDA DSpark, DFly-2, DFlash-2, PromptLookup, Hybrid, and 2-branch Tree drafting"
    )]
    fn propose(
        &mut self,
        target: &mut Dsv41CudaTarget,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        verify_policy: Dsv41VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        if target.mode == Dsv41SpecMode::None {
            return Ok(DraftProposal::empty());
        }
        self.last_hybrid_skipped = false;
        let use_hybrid_adaptive = self.hybrid_adaptive_draft && target.engine.has_hybrid_moe();
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup.burst_max_draft());
        let is_greedy = sampling.temperature <= 0.0;

        match target.mode {
            Dsv41SpecMode::None => Ok(DraftProposal::empty()),
            Dsv41SpecMode::PromptLookup => {
                let lk = self.lookup.probe_burst(None, max_remaining);
                let ok_hybrid = !use_hybrid_adaptive
                    || (lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                        && (lk.is_exact_span || lk.matched_ngram >= 3));
                if !lk.is_empty() && ok_hybrid {
                    let is_burst = lk.len() > tile8_cap;
                    Ok(DraftProposal {
                        tokens: lk.tokens,
                        source: DraftSource::PromptLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    })
                } else {
                    Ok(DraftProposal::empty())
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = target.mode.uses_lookup();
                let initial_lk = if with_lookup {
                    self.lookup.probe_burst(None, max_remaining)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    let is_burst = initial_lk.len() > tile8_cap;
                    return Ok(DraftProposal {
                        tokens: initial_lk.tokens,
                        source: DraftSource::HybridLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    });
                }
                if use_hybrid_adaptive && self.hybrid_skip_countdown > 0 {
                    self.hybrid_skip_countdown -= 1;
                    self.last_hybrid_skipped = true;
                    if with_lookup
                        && initial_lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                        && (initial_lk.is_exact_span || initial_lk.matched_ngram >= 3)
                    {
                        let is_burst = initial_lk.len() > tile8_cap;
                        return Ok(DraftProposal {
                            tokens: initial_lk.tokens,
                            source: DraftSource::HybridLookup,
                            logits: DraftLogits::None,
                            tree_branch: None,
                            top1_probs: Vec::new(),
                            tile_cap: tile8_cap,
                            pipespec_pred_b: None,
                            is_lookup_burst: is_burst,
                        });
                    }
                    return Ok(DraftProposal::empty());
                }

                let base_bsz = target.engine.config().dspark_block_size;
                let tree_max_primary = if target.mode.uses_dspark_tree() {
                    tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                } else {
                    tile8_cap
                };
                let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                let want_pipespec_bonus = target.pipespec_enabled
                    && target.stage0_client.is_some()
                    && is_greedy
                    && verify_policy == Dsv41VerifyPolicy::Exact
                    && max_remaining > req_k + 1;
                let draft_k = if want_pipespec_bonus {
                    (req_k + 1).min(DEFAULT_TILE8_MAX_DRAFT)
                } else {
                    req_k
                };
                let dspark = target
                    .dspark_gpu
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("GPU DSpark drafter not initialized"))?;
                dspark.set_return_stochastic_logits(verify_policy == Dsv41VerifyPolicy::Exact);
                let mut d_out = dspark.draft_block_gpu_with_len(
                    &target.engine,
                    anchor_tok,
                    &target.state.last_dspark_tap_gpu,
                    start_pos - 1,
                    draft_k,
                    sampling.temperature,
                    self.adaptive_conf_threshold,
                    rng,
                )?;
                let mut dspark_pred_b = if want_pipespec_bonus {
                    extract_high_conf_dspark_pred_b(&mut d_out, req_k)
                } else {
                    None
                };
                let raw_t1 = d_out.tokens.first().copied();
                self.dspark_next_k = if use_hybrid_adaptive {
                    let (draft_overhead, marg_cost) = self.cascade.effective_costs();
                    apply_dspark_hybrid_adaptive_with_costs(
                        &mut d_out,
                        base_bsz,
                        tree_max_primary,
                        draft_overhead,
                        marg_cost,
                    )
                } else {
                    apply_dspark_adaptive_tile8(
                        &mut d_out,
                        base_bsz,
                        tree_max_primary,
                        DSPARK_ADAPTIVE_STOP_PROB,
                        DSPARK_ADAPTIVE_EXTEND_PROB,
                    )
                };
                if d_out.tokens.len() < req_k {
                    dspark_pred_b = None;
                }
                let neural_logits_opt =
                    (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                let (tokens, logits, used_lookup) = if with_lookup {
                    if use_hybrid_adaptive
                        && d_out.tokens.is_empty()
                        && let Some(t1) = raw_t1
                    {
                        let hint_lk = self.lookup.probe_burst(Some(t1), max_remaining);
                        if hint_lk.is_exact_span
                            && hint_lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                        {
                            (hint_lk.tokens, None, true)
                        } else {
                            resolve_hybrid_lookup_and_neural_with_burst(
                                self.lookup.lookup(),
                                &initial_lk,
                                &d_out.tokens,
                                neural_logits_opt,
                                tile8_cap,
                                burst_cap,
                                is_greedy,
                            )
                        }
                    } else {
                        resolve_hybrid_lookup_and_neural_with_burst(
                            self.lookup.lookup(),
                            &initial_lk,
                            &d_out.tokens,
                            neural_logits_opt,
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        )
                    }
                } else {
                    let take = d_out.tokens.len().min(tree_max_primary);
                    let ls = (!d_out.logits.is_empty()).then(|| d_out.logits[..take].to_vec());
                    (d_out.tokens[..take].to_vec(), ls, false)
                };

                let tree_branch = if target.mode.uses_dspark_tree()
                    && !used_lookup
                    && !tokens.is_empty()
                    && (is_greedy || target.stage0_client.is_none())
                {
                    let cheap_extra = MoeSpecConfig::from_env().miss_budget.is_some();
                    select_dspark_tree_branch_adaptive(&d_out, tokens.len(), cheap_extra).or_else(
                        || {
                            self.lookup.propose_recycle_branch(
                                anchor_tok,
                                &tokens,
                                &d_out.top1_probs,
                            )
                        },
                    )
                } else {
                    None
                };
                let is_burst = used_lookup && tokens.len() > tile8_cap;
                Ok(DraftProposal {
                    tokens,
                    source: if used_lookup {
                        DraftSource::HybridLookup
                    } else {
                        DraftSource::DSpark
                    },
                    logits: logits.map_or(DraftLogits::None, DraftLogits::FullVocab),
                    tree_branch,
                    top1_probs: d_out.top1_probs,
                    tile_cap: tile8_cap,
                    pipespec_pred_b: if used_lookup { None } else { dspark_pred_b },
                    is_lookup_burst: is_burst,
                })
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let with_lookup = target.mode == Dsv41SpecMode::DFly2WithLookup;
                let initial_lk = if with_lookup {
                    self.lookup.probe_burst(None, max_remaining)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    let is_burst = initial_lk.len() > tile8_cap;
                    return Ok(DraftProposal {
                        tokens: initial_lk.tokens,
                        source: DraftSource::HybridLookup,
                        logits: DraftLogits::None,
                        tree_branch: None,
                        top1_probs: Vec::new(),
                        tile_cap: tile8_cap,
                        pipespec_pred_b: None,
                        is_lookup_burst: is_burst,
                    });
                }
                let dfly = match target.dfly2_gpu.as_mut() {
                    Some(Ok(dr)) => dr,
                    Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                    None => bail!("DFly-2 drafter not attached"),
                };
                let d_out = dfly.draft_block_gpu(
                    &target.engine,
                    &target.state,
                    anchor_tok,
                    start_pos,
                    sampling.temperature,
                    rng,
                )?;
                let neural_logits_opt =
                    (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                let (tokens, logits, used_lookup) = if with_lookup {
                    resolve_hybrid_lookup_and_neural_with_burst(
                        self.lookup.lookup(),
                        &initial_lk,
                        &d_out.tokens,
                        neural_logits_opt,
                        tile8_cap,
                        burst_cap,
                        is_greedy,
                    )
                } else {
                    let take = d_out.tokens.len().min(tile8_cap);
                    let ls = (!d_out.logits.is_empty()).then(|| d_out.logits[..take].to_vec());
                    (d_out.tokens[..take].to_vec(), ls, false)
                };
                let is_burst = used_lookup && tokens.len() > tile8_cap;
                Ok(DraftProposal {
                    tokens,
                    source: if used_lookup {
                        DraftSource::HybridLookup
                    } else {
                        DraftSource::DFly2
                    },
                    logits: logits.map_or(DraftLogits::None, DraftLogits::FullVocab),
                    tree_branch: None,
                    top1_probs: Vec::new(),
                    tile_cap: tile8_cap,
                    pipespec_pred_b: None,
                    is_lookup_burst: is_burst,
                })
            }
            Dsv41SpecMode::DFlash2 => {
                let dflash_cap = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
                let bridge = target
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step = bridge.propose_draft(anchor_tok, start_pos, sampling, rng)?;
                if step.draft_tokens.len() > dflash_cap {
                    step.draft_tokens.truncate(dflash_cap);
                    step.proposal_q_rows.truncate(dflash_cap);
                }
                let cand_ids = bridge.last_cand_ids().map(<[u32]>::to_vec);
                let selector_top_k = bridge.spec().selector_top_k;
                Ok(DraftProposal {
                    tokens: step.draft_tokens,
                    source: DraftSource::DFlash2,
                    logits: DraftLogits::DFlash2 {
                        proposal_q_rows: step.proposal_q_rows,
                        cand_ids,
                        selector_top_k,
                    },
                    tree_branch: None,
                    top1_probs: Vec::new(),
                    tile_cap: dflash_cap,
                    pipespec_pred_b: None,
                    is_lookup_burst: false,
                })
            }
        }
    }

    fn predict_pipespec_next(
        &self,
        target: &Dsv41CudaTarget,
        history: &[u32],
        verify_ids: &[u32],
        max_remaining_next: usize,
        proposal: &DraftProposal,
    ) -> Option<Vec<u32>> {
        if target.pipespec_enabled && target.stage0_client.is_some() {
            predict_pipespec_next_tokens(
                history,
                verify_ids,
                target.mode,
                max_remaining_next,
                self.lookup.burst_max_draft(),
                proposal.pipespec_pred_b,
            )
        } else {
            None
        }
    }

    fn before_two_pass_alt_forward(
        &mut self,
        target: &mut Dsv41CudaTarget,
        start_pos: usize,
        committed_primary: usize,
    ) -> Result<()> {
        if target.mode.uses_dspark()
            && let Some(ref mut dspark) = target.dspark_gpu
        {
            dspark.commit_accepted_gpu(
                &target.engine,
                &target.state.scratch.dspark_taps_gpu,
                committed_primary,
                start_pos,
            )?;
        }
        Ok(())
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut Dsv41CudaTarget,
        start_pos: usize,
        anchor_tok: u32,
        next_tok: u32,
        from_empty_draft: bool,
    ) -> Result<()> {
        if target.mode.uses_dspark()
            && let Some(ref mut dspark) = target.dspark_gpu
        {
            dspark.commit_accepted_gpu(
                &target.engine,
                &target.state.scratch.dspark_taps_gpu,
                1,
                start_pos,
            )?;
            target.copy_dspark_tap_row_to_last(0)?;
        }
        if let Some(ref mut bridge) = target.dflash2 {
            bridge.observe_accepted_taps(&target.last_dflash_taps, 1, start_pos)?;
        }
        let use_hybrid_adaptive = self.hybrid_adaptive_draft && target.engine.has_hybrid_moe();
        if from_empty_draft
            && use_hybrid_adaptive
            && target.mode.uses_dspark()
            && !self.last_hybrid_skipped
        {
            self.hybrid_acc_ema *= 0.75;
            self.hybrid_low_streak += 1;
            if self.hybrid_low_streak >= 3 && self.hybrid_acc_ema < 0.85 {
                self.hybrid_skip_countdown = 4;
            }
        }
        self.lookup
            .observe_single(anchor_tok, next_tok, from_empty_draft);
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut Dsv41CudaTarget,
        start_pos: usize,
        anchor_tok: u32,
        committed_primary: usize,
        alt_commit: AltBranchCommit,
        outcome: &SpecRoundOutcome,
        draft_ms: f64,
    ) -> Result<()> {
        if !outcome.source.is_lookup() && target.mode.uses_dspark() {
            self.cascade.observe_draft(draft_ms);
        }
        if target.mode.uses_dspark()
            && let Some(mut dspark) = target.dspark_gpu.take()
        {
            let commit_res: Result<()> = (|| {
                match alt_commit {
                    AltBranchCommit::SinglePass { primary_k } => {
                        dspark.commit_accepted_gpu(
                            &target.engine,
                            &target.state.scratch.dspark_taps_gpu,
                            committed_primary,
                            start_pos,
                        )?;
                        let row_dim = target.engine.config().dspark_target_layer_ids.len()
                            * target.engine.config().hidden_size;
                        let alt_off = (primary_k + 1) * row_dim;
                        target.engine.gpu().stream().memcpy_dtod(
                            &target
                                .state
                                .scratch
                                .dspark_taps_gpu
                                .slice(alt_off..alt_off + row_dim),
                            &mut target.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                        )?;
                        dspark.commit_accepted_gpu(
                            &target.engine,
                            &target.state.last_dspark_tap_gpu,
                            1,
                            start_pos + committed_primary,
                        )?;
                    }
                    AltBranchCommit::TwoPass => {
                        target.copy_dspark_tap_row_to_last(0)?;
                        dspark.commit_accepted_gpu(
                            &target.engine,
                            &target.state.last_dspark_tap_gpu,
                            1,
                            start_pos + committed_primary,
                        )?;
                    }
                    AltBranchCommit::None => {
                        dspark.commit_accepted_gpu(
                            &target.engine,
                            &target.state.scratch.dspark_taps_gpu,
                            committed_primary,
                            start_pos,
                        )?;
                        target.copy_dspark_tap_row_to_last(committed_primary - 1)?;
                    }
                }
                Ok(())
            })();
            target.dspark_gpu = Some(dspark);
            commit_res?;
        }
        if let Some(ref mut bridge) = target.dflash2 {
            let d = target.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = target
                .last_dflash_taps
                .iter()
                .map(|t| t[..committed_primary * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed_primary, start_pos)?;
        }

        let use_hybrid_adaptive = self.hybrid_adaptive_draft && target.engine.has_hybrid_moe();
        if use_hybrid_adaptive && target.mode.uses_dspark() && !outcome.source.is_lookup() {
            self.hybrid_acc_ema =
                0.75 * self.hybrid_acc_ema + 0.25 * (outcome.accepted_drafts as f32);
            if outcome.accepted_drafts == 0 {
                self.hybrid_low_streak += 1;
                if self.hybrid_low_streak >= 3 && self.hybrid_acc_ema < 0.85 {
                    self.hybrid_skip_countdown = 4;
                }
            } else {
                self.hybrid_low_streak = 0;
                self.hybrid_skip_countdown = 0;
            }
        }

        self.lookup.observe_verified_round(anchor_tok, outcome);
        Ok(())
    }

    fn observe_verify_timing(&mut self, verify_ms: f64, verify_len: usize) {
        self.cascade.observe_verify(verify_ms, verify_len);
    }
}

/// Unified CUDA GPU speculative decoding session backed by [`SpecSession`].
pub struct Dsv41CudaSpecSession {
    inner: SpecSession<Dsv41CudaTarget, Dsv41CudaDrafter>,
}

impl Dsv41CudaSpecSession {
    /// Creates a new CUDA speculative session in `mode` with default greedy sampling and
    /// [`Dsv41VerifyPolicy::Exact`].
    pub fn new(engine: Arc<Dsv41CudaEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let dspark_gpu = if mode.uses_dspark() {
            let mut dr = Dsv41CudaDSpark::new(&engine)?;
            dr.set_cuda_graph_enabled(state.cuda_graph_enabled());
            Some(dr)
        } else {
            None
        };
        let base_bsz = engine.config().dspark_block_size;
        let dspark_next_k = base_bsz.clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        let target = Dsv41CudaTarget {
            engine,
            state,
            stage0_client: None,
            pipespec_enabled: dsv41_pipespec_env_enabled(),
            has_pending_pipespec: false,
            mode,
            dspark_gpu,
            dfly2_gpu: None,
            dfly2_source: None,
            dflash2: None,
            last_dflash_taps: Vec::new(),
            pending_stage0_ms: 0.0,
            pending_stage1_ms: 0.0,
            pending_rb_verify_ms: 0.0,
            pending_pipespec_sub: 0,
            pending_pipespec_hits: 0,
        };
        let drafter = Dsv41CudaDrafter {
            lookup: LookupDrafter::new(mode.uses_lookup(), mode.uses_dspark_tree()),
            adaptive_conf_threshold: None,
            dspark_next_k,
            base_dspark_block_size: base_bsz,
            hybrid_adaptive_draft: true,
            hybrid_acc_ema: 2.5,
            hybrid_low_streak: 0,
            hybrid_skip_countdown: 0,
            last_hybrid_skipped: false,
            cascade: CascadeSpecController::new(
                HYBRID_DRAFT_OVERHEAD_COST,
                match MoeSpecConfig::from_env().miss_budget {
                    Some(0) => 0.14,
                    Some(1..=2) => 0.24,
                    Some(3..=4) => 0.32,
                    _ => HYBRID_TOKEN_MARGINAL_COST,
                },
            ),
        };
        Ok(Self {
            inner: SpecSession::new(target, drafter),
        })
    }

    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.inner.target.state.cuda_graph_enabled()
    }

    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.inner.target.state.set_cuda_graph_enabled(enabled);
        if let Some(ref mut dspark) = self.inner.target.dspark_gpu {
            dspark.set_cuda_graph_enabled(enabled);
        }
    }

    pub fn clear_cuda_graphs(&mut self) {
        self.inner.target.state.clear_cuda_graphs();
        if let Some(ref mut dspark) = self.inner.target.dspark_gpu {
            dspark.clear_cuda_graphs();
        }
    }

    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.inner.target.state.cuda_graph_stats()
    }

    #[must_use]
    pub fn dspark_cuda_graph_stats(&self) -> Option<Dsv41CudaGraphStats> {
        self.inner
            .target
            .dspark_gpu
            .as_ref()
            .map(Dsv41CudaDSpark::cuda_graph_stats)
    }

    #[must_use]
    pub const fn is_dspark_loaded(&self) -> bool {
        self.inner.target.dspark_gpu.is_some()
    }

    #[must_use]
    pub fn is_dfly2_loaded(&self) -> bool {
        matches!(self.inner.target.dfly2_gpu, Some(Ok(_)))
    }

    #[must_use]
    pub fn dfly2_dir(&self) -> Option<&Path> {
        match self.inner.target.dfly2_source.as_ref() {
            Some(Dsv41Dfly2Source::StreamingDir(p)) => Some(p.as_path()),
            _ => None,
        }
    }

    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let cfg = self.inner.target.engine.config();
        ensure!(
            info.stage_start == 0 && info.stage_end == self.inner.target.engine.stage_start(),
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            self.inner.target.engine.stage_start(),
            self.inner.target.engine.stage_end()
        );
        ensure!(
            self.inner.target.engine.stage_end() == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            self.inner.target.engine.stage_end()
        );
        ensure!(
            info.hc_mult == cfg.hc_mult && info.hidden_size == cfg.hidden_size,
            "remote stage0 geometry (hc_mult={}, hidden_size={}) != local (hc_mult={}, hidden_size={})",
            info.hc_mult,
            info.hidden_size,
            cfg.hc_mult,
            cfg.hidden_size
        );
        self.inner.target.stage0_client = Some(client);
        Ok(self)
    }

    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.inner.target.stage0_client.as_mut()
    }

    #[must_use]
    pub const fn pipespec_enabled(&self) -> bool {
        self.inner.target.pipespec_enabled
    }

    pub const fn set_pipespec_enabled(&mut self, enabled: bool) {
        self.inner.target.pipespec_enabled = enabled;
    }

    #[must_use]
    pub const fn with_pipespec(mut self, enabled: bool) -> Self {
        self.inner.target.pipespec_enabled = enabled;
        self
    }

    #[must_use]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "preserves Dsv41SpecSession::with_dfly2 ergonomic builder signature"
    )]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        self.inner.target.dfly2_source =
            Some(Dsv41Dfly2Source::InMemory(drafter.weights().clone()));
        if matches!(
            self.inner.target.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            let _ = self.inner.target.unload_dspark();
            if matches!(self.inner.target.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.inner.drafter.lookup.set_enabled(true);
            }
            self.inner.target.dfly2_gpu = Some(Dsv41CudaDfly2::new(
                &self.inner.target.engine,
                drafter.weights(),
            ));
        }
        self
    }

    pub fn with_cuda_dfly2(mut self, weights: &Dfly2Weights) -> Result<Self> {
        self.inner.target.dfly2_source = Some(Dsv41Dfly2Source::InMemory(weights.clone()));
        if matches!(
            self.inner.target.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.inner.target.unload_dspark()?;
            if matches!(self.inner.target.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.inner.drafter.lookup.set_enabled(true);
            }
            self.inner.target.dfly2_gpu =
                Some(Ok(Dsv41CudaDfly2::new(&self.inner.target.engine, weights)?));
        }
        Ok(self)
    }

    pub fn with_cuda_dfly2_dir(mut self, dir: &Path) -> Result<Self> {
        let _ = Dfly2Config::from_dir(dir)?;
        self.inner.target.dfly2_source = Some(Dsv41Dfly2Source::StreamingDir(dir.to_path_buf()));
        if matches!(
            self.inner.target.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.inner.target.unload_dspark()?;
            let dr = Dsv41CudaDfly2::load_dir_streaming(&self.inner.target.engine, dir)?;
            if matches!(self.inner.target.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.inner.drafter.lookup.set_enabled(true);
            }
            self.inner.target.dfly2_gpu = Some(Ok(dr));
        }
        Ok(self)
    }

    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.inner.target.dflash2 = Some(bridge);
        self
    }

    #[must_use]
    pub const fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.inner.set_sampling(sampling, seed);
        self
    }

    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.inner.set_verify_policy(policy);
        self
    }

    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.inner.set_verify_policy(policy);
    }

    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.inner.verify_policy()
    }

    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.inner.drafter.lookup.set_burst_max_draft(
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT),
        );
    }

    #[must_use]
    pub const fn lookup_burst_max_draft(&self) -> usize {
        self.inner.drafter.lookup.burst_max_draft()
    }

    #[must_use]
    pub const fn with_hybrid_adaptive_draft(mut self, enabled: bool) -> Self {
        self.inner.drafter.hybrid_adaptive_draft = enabled;
        self
    }

    pub const fn set_hybrid_adaptive_draft(&mut self, enabled: bool) {
        self.inner.drafter.hybrid_adaptive_draft = enabled;
    }

    #[must_use]
    pub const fn hybrid_adaptive_draft(&self) -> bool {
        self.inner.drafter.hybrid_adaptive_draft
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.inner.stats()
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.inner.target.mode
    }

    /// Switches speculative decoding mode while enforcing an exclusive GPU drafter slot.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if mode.uses_dspark() {
            self.inner.target.unload_dfly2()?;
            if self.inner.target.dspark_gpu.is_none() {
                let mut dr = Dsv41CudaDSpark::new(&self.inner.target.engine)?;
                dr.set_cuda_graph_enabled(self.inner.target.state.cuda_graph_enabled());
                self.inner.target.dspark_gpu = Some(dr);
            }
        } else if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            self.inner.target.unload_dspark()?;
            match self.inner.target.dfly2_gpu.as_ref() {
                Some(Ok(_)) => {}
                Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                None => match self.inner.target.dfly2_source.as_ref() {
                    Some(Dsv41Dfly2Source::StreamingDir(dir)) => {
                        let dr =
                            Dsv41CudaDfly2::load_dir_streaming(&self.inner.target.engine, dir)?;
                        self.inner.target.dfly2_gpu = Some(Ok(dr));
                    }
                    Some(Dsv41Dfly2Source::InMemory(weights)) => {
                        let dr = Dsv41CudaDfly2::new(&self.inner.target.engine, weights)?;
                        self.inner.target.dfly2_gpu = Some(Ok(dr));
                    }
                    None => {
                        bail!("mode {mode:?} requires an attached DFly-2 drafter (`--dfly2`)")
                    }
                },
            }
        }
        debug_assert!(
            !(self.inner.target.dspark_gpu.is_some() && self.inner.target.dfly2_gpu.is_some()),
            "DSpark and DFly-2 must never both be resident on GPU simultaneously"
        );
        self.inner.target.mode = mode;
        self.inner.drafter.lookup.set_enabled(mode.uses_lookup());
        if mode.uses_dspark_tree() {
            self.inner.drafter.lookup.ensure_recycling_enabled();
        }
        self.reset()
    }

    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.clear_cuda_graphs();
        self.inner.target.engine.reload_kernels_shared(jit_dir)?;
        if let Some(Ok(ref mut dfly)) = self.inner.target.dfly2_gpu {
            if dfly.shares_engine_kernels {
                dfly.rebind_kernels(self.inner.target.engine.kernels());
            } else {
                dfly.reload_kernels(jit_dir)?;
            }
        }
        Ok(())
    }

    pub fn reload_all_kernels(
        &mut self,
        local_jit_dir: Option<&Path>,
        remote_jit_dir: Option<&str>,
    ) -> Result<(f64, Option<f64>)> {
        let t_local = Instant::now();
        self.reload_kernels(local_jit_dir)?;
        let local_ms = t_local.elapsed().as_secs_f64() * 1e3;
        let remote_ms = if let Some(ref mut client) = self.inner.target.stage0_client {
            Some(client.reload_kernels(remote_jit_dir)?)
        } else {
            None
        };
        Ok((local_ms, remote_ms))
    }

    #[must_use]
    pub fn mem_stats(&self) -> Dsv41CudaMemStats {
        let dfly2 = self
            .inner
            .target
            .dfly2_gpu
            .as_ref()
            .and_then(|r| r.as_ref().ok());
        self.inner.target.engine.mem_stats(
            Some(&self.inner.target.state),
            self.inner.target.dspark_gpu.as_ref(),
            dfly2,
        )
    }

    #[must_use]
    pub fn hybrid_moe_stats(&self) -> Option<Dsv41HybridMoeStats> {
        self.inner.target.engine.hybrid_moe_stats()
    }

    pub fn reset_hybrid_moe_stats(&self) {
        self.inner.target.engine.reset_hybrid_moe_stats();
    }

    pub fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.inner.prefill(prompt)
    }

    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        self.inner.step_round(max_remaining)
    }

    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.inner.generate(prompt, max_new_tokens)
    }
}
