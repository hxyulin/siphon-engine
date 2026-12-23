//! Unified Apple Silicon Metal speculative decoding session for DeepSeek-V4.1-Flash supporting
//! Plain, Built-in DSpark, Prompt Lookup, and Hybrid modes with lossless cache rollback.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;

use super::dspark::Dsv41MetalDSpark;
use super::engine::{Dsv41MetalEngine, FastMetalStageResult, MetalForwardMode};
use super::state::Dsv41MetalState;
use super::weights::Dsv41MetalMemStats;
use crate::dflash2_generic::verify_dflash2_greedy;
use crate::dsv41::spec::{
    CascadeSpecController, DSPARK_ADAPTIVE_MAX_K, DSparkTreeBranch, Dsv41VerifyPolicy,
    apply_dspark_metal_adaptive_with_costs, resolve_hybrid_lookup_and_neural_with_burst,
    select_dspark_tree_branch_adaptive, should_use_lookup_direct, verify_full_vocab_coupled,
    verify_relaxed_acceptance,
};
use crate::dsv41::{Dsv41CaptureOpts, Dsv41SpecMode, Dsv41SpecStats};
use crate::host_sampling::sample_logits_host;
use crate::prompt_lookup::{
    DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT, PROMPT_LOOKUP_BURST_MAX_DRAFT,
    PromptLookup, PromptLookupDraft,
};
use crate::sam_lookup::TokenRecyclingTable;

/// Unified Apple Silicon Metal speculative decoding session for DeepSeek-V4.1-Flash.
pub struct Dsv41MetalSpecSession {
    engine: Arc<Dsv41MetalEngine>,
    state: Dsv41MetalState,
    history: Vec<u32>,
    mode: Dsv41SpecMode,
    dspark: Option<Dsv41MetalDSpark>,
    lookup: PromptLookup,
    lookup_burst_max_draft: usize,
    recycle: TokenRecyclingTable,
    sampling: SamplingParams,
    verify_policy: Dsv41VerifyPolicy,
    rng: u64,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    cascade: CascadeSpecController,
    /// Deferred `(start_pos, n_accepted, from_last_tap)` DSpark SWA commit folded into the
    /// start of the next `draft_block_metal_with_pending` command buffer to eliminate a separate
    /// post-verify GPU submit+wait roundtrip.
    pending_dspark_commit: Option<(usize, usize, bool)>,
    anchor_tok: Option<u32>,
    stats: Dsv41SpecStats,
}

impl Dsv41MetalSpecSession {
    /// Creates a new Metal speculative decoding session in `mode` with default greedy sampling.
    pub fn new(engine: Arc<Dsv41MetalEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        ensure!(
            !matches!(
                mode,
                Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup | Dsv41SpecMode::DFlash2
            ),
            "Metal DeepSeek-V4.1 session currently supports Plain, DSpark, PromptLookup, and Hybrid modes (got {mode:?})"
        );
        let state = engine.new_state()?;
        let lookup_enabled = mode.uses_lookup();
        let dspark = if mode.uses_dspark() {
            Some(Dsv41MetalDSpark::new(&engine)?)
        } else {
            None
        };
        let dspark_next_k = engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        // Cap lookup burst width on S=12 pair-LUT MoE where T>8 activates ~50-70 unique
        // experts/layer and degrades verify throughput past the break-even knee.
        let default_burst_cap = if engine.has_t16_gauss_s12() {
            DEFAULT_TILE8_MAX_DRAFT
        } else {
            PROMPT_LOOKUP_BURST_MAX_DRAFT
        };
        let seed_marginal = if engine.has_t16_gauss_s12() {
            0.25
        } else {
            0.11
        };
        Ok(Self {
            engine,
            state,
            history: Vec::new(),
            mode,
            dspark,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT),
            lookup_burst_max_draft: default_burst_cap,
            recycle: TokenRecyclingTable::from_env(mode.uses_dspark_tree()),
            sampling: SamplingParams::default(),
            verify_policy: Dsv41VerifyPolicy::Exact,
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            dspark_next_k,
            cascade: CascadeSpecController::new(0.14, seed_marginal),
            pending_dspark_commit: None,
            anchor_tok: None,
            stats: Dsv41SpecStats::default(),
        })
    }

    #[must_use]
    pub const fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.verify_policy = policy;
        self
    }

    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.verify_policy = policy;
    }

    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.verify_policy
    }

    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.lookup_burst_max_draft =
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT);
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    #[must_use]
    pub fn mem_stats(&self) -> Dsv41MetalMemStats {
        self.engine
            .mem_stats(Some(&self.state), self.dspark.as_ref())
    }

    /// Switches speculative decoding mode and resets sequence state.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if matches!(
            mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup | Dsv41SpecMode::DFlash2
        ) {
            bail!("Metal DeepSeek-V4.1 session does not yet support mode {mode:?}");
        }
        if mode.uses_dspark() && self.dspark.is_none() {
            self.dspark = Some(Dsv41MetalDSpark::new(&self.engine)?);
        }
        self.mode = mode;
        self.lookup = PromptLookup::with_initial_cap(mode.uses_lookup(), DEFAULT_TILE8_MAX_DRAFT);
        if mode.uses_dspark_tree() && !self.recycle.is_enabled() {
            self.recycle = TokenRecyclingTable::from_env(true);
        }
        self.reset();
        Ok(())
    }

    /// Resets Metal KV caches, DSpark SWA rings, lookup index, and stats for a fresh sequence.
    pub fn reset(&mut self) {
        self.state.reset();
        self.history.clear();
        if let Some(ref mut ds) = self.dspark {
            ds.reset();
        }
        self.lookup.reset();
        self.recycle.reset();
        self.dspark_next_k = self
            .engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.pending_dspark_commit = None;
        self.anchor_tok = None;
        self.stats = Dsv41SpecStats::default();
    }

    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden: self.mode.uses_dspark(),
            dflash_tap_layers: Vec::new(),
            capture_dfly2_target_layers: Vec::new(),
            record_rollback_snapshot: record_rollback,
        }
    }

    fn flush_pending_dspark_commit(&mut self) -> Result<()> {
        if let Some((start_pos, n_acc, from_last_tap)) = self.pending_dspark_commit.take()
            && self.mode.uses_dspark()
            && let Some(ref mut dspark) = self.dspark
        {
            let taps = if from_last_tap {
                &self.state.last_dspark_tap
            } else {
                &self.state.scratch.dspark_taps
            };
            dspark.commit_accepted_metal(&self.engine, taps, n_acc, start_pos)?;
        }
        Ok(())
    }

    fn forward_target_with_prefetch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: MetalForwardMode,
        count_time: bool,
        next_engram_prefetch: Option<&[u32]>,
    ) -> Result<FastMetalStageResult> {
        self.flush_pending_dspark_commit()?;
        let t0 = Instant::now();
        let res = self.engine.forward_stage_metal_internal(
            &mut self.state,
            Some(tokens),
            None,
            start_pos,
            opts,
            fwd_mode,
            next_engram_prefetch,
        )?;
        if count_time {
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            self.stats.verify_ms += dt_ms;
            self.cascade.observe_verify(dt_ms, tokens.len());
        }
        Ok(res)
    }

    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: MetalForwardMode,
        count_time: bool,
    ) -> Result<FastMetalStageResult> {
        self.forward_target_with_prefetch(tokens, start_pos, opts, fwd_mode, count_time, None)
    }

    /// Prefills `prompt` on Metal in bounded chunks (default `512` tokens, overridable via
    /// `SIPHON_METAL_PREFILL_CHUNK`), seeds DSpark/lookup, and returns the first generated token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        let prefill_chunk: usize = std::env::var("SIPHON_METAL_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1024);
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        self.reset();
        let is_greedy = self.sampling.temperature <= 0.0;
        let opts = self.capture_opts(false, false);
        let final_mode = if is_greedy {
            MetalForwardMode::GpuArgmaxLast
        } else {
            MetalForwardMode::GpuLogitsLast
        };
        let row_bytes = self.engine.config().dspark_target_layer_ids.len()
            * self.engine.config().hidden_size
            * size_of::<u16>();

        let mut first_tok = 0u32;
        let mut pos = 0usize;
        while pos < prompt.len() {
            let end = (pos + prefill_chunk).min(prompt.len());
            let is_final = end == prompt.len();
            let chunk = &prompt[pos..end];
            let fwd_mode = if is_final {
                final_mode
            } else {
                MetalForwardMode::NoLogits
            };
            let next_prefetch = if is_final {
                None
            } else {
                let next_end = (end + prefill_chunk).min(prompt.len());
                Some(&prompt[end..next_end])
            };
            let res = self.forward_target_with_prefetch(
                chunk,
                pos,
                &opts,
                fwd_mode,
                false,
                next_prefetch,
            )?;

            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark
            {
                dspark.commit_accepted_metal(
                    &self.engine,
                    &self.state.scratch.dspark_taps,
                    chunk.len(),
                    pos,
                )?;
                if is_final {
                    let last_off = (chunk.len() - 1) * row_bytes;
                    self.state.last_dspark_tap.as_bytes_mut()[..row_bytes].copy_from_slice(
                        &self.state.scratch.dspark_taps.as_bytes()[last_off..last_off + row_bytes],
                    );
                }
            }

            if is_final {
                first_tok = if is_greedy {
                    res.argmax_tokens[0]
                } else {
                    let logits = res
                        .output
                        .logits
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
                    sample_logits_host(logits, &self.sampling, &mut self.rng)
                };
            }
            pos = end;
        }

        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        if self.recycle.is_enabled() {
            for win in prompt.windows(2) {
                self.recycle.observe_transition(win[0], win[1]);
            }
            if let Some(&last_p) = prompt.last() {
                self.recycle.observe_transition(last_p, first_tok);
            }
        }
        self.history.extend_from_slice(prompt);
        self.history.push(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    /// Runs one Metal decode/verify round and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Plain, DSpark, PromptLookup, and Hybrid speculative rounds with exact Metal rollback"
    )]
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        let anchor_tok = self
            .anchor_tok
            .ok_or_else(|| anyhow::anyhow!("step_round called before prefill"))?;
        if max_remaining == 0 {
            return Ok(Vec::new());
        }
        let start_pos = self.state.seq_len;
        let vocab = self.engine.config().vocab_size;
        let is_greedy = self.sampling.temperature <= 0.0;

        if self.mode == Dsv41SpecMode::None || max_remaining == 1 {
            let opts = self.capture_opts(false, false);
            let fwd_mode = if is_greedy {
                MetalForwardMode::GpuArgmaxLast
            } else {
                MetalForwardMode::GpuLogitsLast
            };
            let res = self.forward_target(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark
            {
                let row_bytes = self.engine.config().dspark_target_layer_ids.len()
                    * self.engine.config().hidden_size
                    * size_of::<u16>();
                dspark.commit_accepted_metal(
                    &self.engine,
                    &self.state.scratch.dspark_taps,
                    1,
                    start_pos,
                )?;
                self.state.last_dspark_tap.as_bytes_mut()[..row_bytes]
                    .copy_from_slice(&self.state.scratch.dspark_taps.as_bytes()[..row_bytes]);
            }
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let t_draft = Instant::now();
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup_burst_max_draft);
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut tree_branch = None;
        let mut used_lookup = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let lk = self
                    .lookup
                    .draft_burst_with_meta(None, tile8_cap, burst_cap);
                if !lk.is_empty() {
                    draft_tokens = lk.tokens;
                    used_lookup = true;
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = self.mode.uses_lookup();
                let initial_lk = if with_lookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let base_bsz = self.engine.config().dspark_block_size;
                    let tree_max_primary = if self.mode.uses_dspark_tree() {
                        tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                    } else {
                        tile8_cap
                    };
                    let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                    let pending = self.pending_dspark_commit.take().map(|(sp, n, use_last)| {
                        let buf = if use_last {
                            &self.state.last_dspark_tap
                        } else {
                            &self.state.scratch.dspark_taps
                        };
                        (buf, n, sp)
                    });
                    // Overlap front-layer Metal SLRU NVMe warm-prefetch with DSpark GPU drafting!
                    self.engine.prefetch_front_expert_lrus(4);
                    let dspark = self
                        .dspark
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("Metal DSpark drafter not initialized"))?;
                    dspark.set_return_stochastic_logits(
                        self.verify_policy == Dsv41VerifyPolicy::Exact,
                    );
                    let mut d_out = dspark.draft_block_metal_with_pending(
                        &self.engine,
                        anchor_tok,
                        &self.state.last_dspark_tap,
                        start_pos - 1,
                        req_k,
                        self.sampling.temperature,
                        self.adaptive_conf_threshold,
                        &mut self.rng,
                        pending,
                    )?;
                    let (draft_overhead, metal_marginal_cost) = self.cascade.effective_costs();
                    self.dspark_next_k = apply_dspark_metal_adaptive_with_costs(
                        &mut d_out,
                        base_bsz,
                        tree_max_primary,
                        draft_overhead,
                        metal_marginal_cost,
                    );
                    let neural_logits_opt =
                        (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                    if with_lookup {
                        let (toks, logits, lk_used) = resolve_hybrid_lookup_and_neural_with_burst(
                            &self.lookup,
                            &initial_lk,
                            &d_out.tokens,
                            neural_logits_opt,
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        );
                        draft_tokens = toks;
                        draft_logits = logits;
                        used_lookup = lk_used;
                    } else {
                        let take = d_out.tokens.len().min(tree_max_primary);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        if !d_out.logits.is_empty() {
                            draft_logits = Some(d_out.logits[..take].to_vec());
                        }
                    }
                    if self.mode.uses_dspark_tree() && !used_lookup && !draft_tokens.is_empty() {
                        tree_branch =
                            select_dspark_tree_branch_adaptive(&d_out, draft_tokens.len(), false)
                                .or_else(|| {
                                    let mut best_rec: Option<(usize, f32, u32)> = None;
                                    for s in 0..draft_tokens.len() {
                                        let prev = if s == 0 {
                                            anchor_tok
                                        } else {
                                            draft_tokens[s - 1]
                                        };
                                        let p1 = d_out.top1_probs.get(s).copied().unwrap_or(0.5);
                                        if p1 >= 0.85 {
                                            continue;
                                        }
                                        if let Some(alt_token) =
                                            self.recycle.propose_alt_token(prev, draft_tokens[s])
                                            && best_rec.is_none_or(|(_, bp, _)| p1 < bp)
                                        {
                                            best_rec = Some((s, p1, alt_token));
                                        }
                                    }
                                    best_rec.map(|(slot, _, alt_token)| DSparkTreeBranch {
                                        slot,
                                        alt_token,
                                    })
                                });
                    }
                }
            }
            other => bail!("unsupported Metal speculative mode {other:?}"),
        }
        let draft_dt_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        self.stats.draft_ms += draft_dt_ms;
        if !used_lookup && self.mode.uses_dspark() {
            self.cascade.observe_draft(draft_dt_ms);
        }

        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let fwd_mode = if is_greedy {
                MetalForwardMode::GpuArgmaxLast
            } else {
                MetalForwardMode::GpuLogitsLast
            };
            let res = self.forward_target(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark
            {
                let row_bytes = self.engine.config().dspark_target_layer_ids.len()
                    * self.engine.config().hidden_size
                    * size_of::<u16>();
                dspark.commit_accepted_metal(
                    &self.engine,
                    &self.state.scratch.dspark_taps,
                    1,
                    start_pos,
                )?;
                self.state.last_dspark_tap.as_bytes_mut()[..row_bytes]
                    .copy_from_slice(&self.state.scratch.dspark_taps.as_bytes()[..row_bytes]);
            }
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let mut verify_ids = Vec::with_capacity(draft_tokens.len() + 1);
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let opts = self.capture_opts(true, true);
        let verify_mode = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { .. } => MetalForwardMode::GpuLogitsAll,
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    MetalForwardMode::GpuArgmaxAll
                } else {
                    MetalForwardMode::GpuLogitsAll
                }
            }
        };
        let res = self.forward_target(&verify_ids, start_pos, &opts, verify_mode, true)?;

        let mut outcome = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { alpha, min_prob } => {
                let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                verify_relaxed_acceptance(
                    verify_logits,
                    vocab,
                    &draft_tokens,
                    alpha,
                    min_prob,
                    &self.sampling,
                    &mut self.rng,
                )
            }
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    verify_dflash2_greedy(&draft_tokens, &res.argmax_tokens)
                } else {
                    let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                    verify_full_vocab_coupled(
                        verify_logits,
                        vocab,
                        &draft_tokens,
                        draft_logits.as_deref(),
                        &self.sampling,
                        &mut self.rng,
                    )
                }
            }
        };

        let committed_primary = outcome.committed_tokens;
        let row_bytes = self.engine.config().dspark_target_layer_ids.len()
            * self.engine.config().hidden_size
            * size_of::<u16>();

        self.state.rollback_to(start_pos + committed_primary)?;

        let mut committed_alt = false;
        if let Some(branch) = tree_branch {
            self.stats.tree_branches += 1;
            let hit = outcome.accepted_drafts == branch.slot
                && outcome.emitted.get(branch.slot) == Some(&branch.alt_token)
                && outcome.emitted.len() < max_remaining;
            if hit {
                if self.mode.uses_dspark()
                    && let Some(ref mut dspark) = self.dspark
                {
                    dspark.commit_accepted_metal(
                        &self.engine,
                        &self.state.scratch.dspark_taps,
                        committed_primary,
                        start_pos,
                    )?;
                }
                let alt_opts = self.capture_opts(false, false);
                let alt_fwd_mode = if is_greedy {
                    MetalForwardMode::GpuArgmaxLast
                } else {
                    MetalForwardMode::GpuLogitsLast
                };
                let alt_res = self.forward_target(
                    &[branch.alt_token],
                    start_pos + committed_primary,
                    &alt_opts,
                    alt_fwd_mode,
                    true,
                )?;
                let bonus_alt = if is_greedy {
                    alt_res.argmax_tokens[0]
                } else {
                    let alt_logits = alt_res.output.logits.as_ref().expect("alt logits");
                    sample_logits_host(alt_logits, &self.sampling, &mut self.rng)
                };
                outcome.emitted.push(bonus_alt);
                outcome.accepted_drafts += 1;
                outcome.committed_tokens += 1;
                committed_alt = true;
                self.stats.tree_hits += 1;
            }
        }

        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = self.dspark
        {
            if committed_alt {
                self.state.last_dspark_tap.as_bytes_mut()[..row_bytes]
                    .copy_from_slice(&self.state.scratch.dspark_taps.as_bytes()[..row_bytes]);
                self.pending_dspark_commit = Some((start_pos + committed_primary, 1, true));
            } else {
                let last_off = (committed_primary - 1) * row_bytes;
                self.state.last_dspark_tap.as_bytes_mut()[..row_bytes].copy_from_slice(
                    &self.state.scratch.dspark_taps.as_bytes()[last_off..last_off + row_bytes],
                );
                let _ = dspark;
                self.pending_dspark_commit = Some((start_pos, committed_primary, false));
            }
        }

        if used_lookup {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
            if outcome.proposed_drafts > tile8_cap {
                self.stats.lookup_bursts += 1;
            }
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);
        if self.recycle.is_enabled() {
            let mut prev = anchor_tok;
            for &tok in &outcome.emitted {
                self.recycle.observe_transition(prev, tok);
                prev = tok;
            }
        }
        self.history.extend_from_slice(&outcome.emitted);

        self.anchor_tok = outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += outcome.proposed_drafts;
        self.stats.accepted += outcome.accepted_drafts;
        self.stats.total_tokens += outcome.emitted.len();
        Ok(outcome.emitted)
    }

    /// Generates `max_new_tokens` tokens on Apple Silicon Metal following `prompt`.
    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let first = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(first);
        while out.len() < max_new_tokens {
            let rem = max_new_tokens - out.len();
            let chunk = self.step_round(rem)?;
            out.extend_from_slice(&chunk);
        }
        out.truncate(max_new_tokens);
        Ok(out)
    }
}
