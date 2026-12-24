//! Apple Silicon Metal speculative decoding adapter for DeepSeek-V4.1-Flash delegating the
//! verify/rollback/tree/stats state machine to [`crate::spec_session::SpecSession`].

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;

use super::dspark::Dsv41MetalDSpark;
use super::engine::{Dsv41MetalEngine, MetalForwardMode};
use super::state::Dsv41MetalState;
use super::weights::Dsv41MetalMemStats;
use crate::dsv41::spec::{
    CascadeSpecController, DSPARK_ADAPTIVE_MAX_K, Dsv41VerifyPolicy,
    apply_dspark_metal_adaptive_with_costs, resolve_hybrid_lookup_and_neural_with_burst,
    select_dspark_tree_branch_adaptive, should_use_lookup_direct,
};
use crate::dsv41::{Dsv41CaptureOpts, Dsv41SpecMode, Dsv41SpecStats};
use crate::prompt_lookup::{
    DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_MAX_DRAFT, PromptLookupDraft,
};
use crate::spec_session::{
    AltBranchCommit, DraftLogits, DraftProposal, DraftSource, Drafter, LookupDrafter,
    SpecRoundOutcome, SpecSession, VerifyOutput, VerifyTarget,
};

struct Dsv41MetalTarget {
    engine: Arc<Dsv41MetalEngine>,
    state: Dsv41MetalState,
    capture_dspark: bool,
    /// Pending prefill chunk taps committed inside `on_prefill` (since Metal prefill commits each
    /// chunk incrementally during `prefill_target`, we pass `dspark` commitment via a callback or
    /// store it on the target). Wait: Metal prefill chunks commit into `dspark` directly!
    /// To preserve chunk-by-chunk DSpark prefill commit with zero extra tap buffer allocation,
    /// `Dsv41MetalTarget` owns `dspark: Option<Dsv41MetalDSpark>` and `pending_dspark_commit`.
    dspark: Option<Dsv41MetalDSpark>,
    pending_dspark_commit: Option<(usize, usize, bool)>,
}

impl Dsv41MetalTarget {
    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden: self.capture_dspark,
            dflash_tap_layers: Vec::new(),
            capture_dfly2_target_layers: Vec::new(),
            record_rollback_snapshot: record_rollback,
        }
    }

    fn flush_pending_dspark_commit(&mut self) -> Result<()> {
        if let Some((start_pos, n_acc, from_last_tap)) = self.pending_dspark_commit.take()
            && self.capture_dspark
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

    fn copy_tap_to_last(&mut self, row_idx: usize) {
        let row_bytes = self.engine.config().dspark_target_layer_ids.len()
            * self.engine.config().hidden_size
            * size_of::<u16>();
        let off = row_idx * row_bytes;
        self.state.last_dspark_tap.as_bytes_mut()[..row_bytes]
            .copy_from_slice(&self.state.scratch.dspark_taps.as_bytes()[off..off + row_bytes]);
    }
}

impl VerifyTarget for Dsv41MetalTarget {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }

    fn current_pos(&self) -> usize {
        self.state.seq_len
    }

    fn reset_target(&mut self) -> Result<()> {
        self.state.reset();
        if let Some(ref mut ds) = self.dspark {
            ds.reset();
        }
        self.pending_dspark_commit = None;
        Ok(())
    }

    fn prefill_target(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        let prefill_chunk: usize = std::env::var("SIPHON_METAL_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1024);
        let is_greedy = sampling.temperature <= 0.0;
        let opts = self.capture_opts(false, false);
        let final_mode = if is_greedy {
            MetalForwardMode::GpuArgmaxLast
        } else {
            MetalForwardMode::GpuLogitsLast
        };
        let vocab = self.engine.config().vocab_size;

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
            self.flush_pending_dspark_commit()?;
            let res = self.engine.forward_stage_metal_internal(
                &mut self.state,
                Some(chunk),
                None,
                pos,
                &opts,
                fwd_mode,
                next_prefetch,
            )?;

            if self.capture_dspark
                && let Some(ref mut dspark) = self.dspark
            {
                dspark.commit_accepted_metal(
                    &self.engine,
                    &self.state.scratch.dspark_taps,
                    chunk.len(),
                    pos,
                )?;
                if is_final {
                    self.copy_tap_to_last(chunk.len() - 1);
                }
            }

            if is_final {
                let vo = VerifyOutput {
                    logits: res.output.logits,
                    argmax_tokens: res.argmax_tokens,
                    vocab,
                };
                first_tok = vo.sample_row(0, sampling, rng)?;
            }
            pos = end;
        }
        Ok(first_tok)
    }

    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        greedy: bool,
    ) -> Result<VerifyOutput> {
        self.flush_pending_dspark_commit()?;
        let opts = self.capture_opts(false, false);
        let fwd_mode = if greedy {
            MetalForwardMode::GpuArgmaxLast
        } else {
            MetalForwardMode::GpuLogitsLast
        };
        let res = self.engine.forward_stage_metal_internal(
            &mut self.state,
            Some(&[token]),
            None,
            start_pos,
            &opts,
            fwd_mode,
            None,
        )?;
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
        _single_pass_tree_slot: Option<usize>,
        _pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput> {
        self.flush_pending_dspark_commit()?;
        let opts = self.capture_opts(true, true);
        let verify_mode = if want_logits {
            MetalForwardMode::GpuLogitsAll
        } else {
            MetalForwardMode::GpuArgmaxAll
        };
        let res = self.engine.forward_stage_metal_internal(
            &mut self.state,
            Some(verify_tokens),
            None,
            start_pos,
            &opts,
            verify_mode,
            None,
        )?;
        Ok(VerifyOutput {
            logits: res.output.logits,
            argmax_tokens: res.argmax_tokens,
            vocab: self.engine.config().vocab_size,
        })
    }

    fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
        self.state.rollback_to(new_pos)
    }
}

struct Dsv41MetalDrafter {
    mode: Dsv41SpecMode,
    lookup: LookupDrafter,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    base_dspark_block_size: usize,
    cascade: CascadeSpecController,
}

impl Drafter<Dsv41MetalTarget> for Dsv41MetalDrafter {
    fn is_active(&self) -> bool {
        self.mode != Dsv41SpecMode::None
    }

    fn reset(&mut self) -> Result<()> {
        self.lookup.reset_state();
        self.dspark_next_k = self
            .base_dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        Ok(())
    }

    fn on_prefill(
        &mut self,
        _target: &mut Dsv41MetalTarget,
        prompt: &[u32],
        first_tok: u32,
    ) -> Result<()> {
        self.lookup.observe_prefill(prompt, first_tok);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Metal DSpark, PromptLookup, Hybrid, and 2-branch Tree drafting"
    )]
    fn propose(
        &mut self,
        target: &mut Dsv41MetalTarget,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        verify_policy: Dsv41VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup.burst_max_draft());
        let is_greedy = sampling.temperature <= 0.0;

        match self.mode {
            Dsv41SpecMode::None => Ok(DraftProposal::empty()),
            Dsv41SpecMode::PromptLookup => {
                let lk = self.lookup.probe_burst(None, max_remaining);
                if lk.is_empty() {
                    Ok(DraftProposal::empty())
                } else {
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
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = self.mode.uses_lookup();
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

                let base_bsz = target.engine.config().dspark_block_size;
                let tree_max_primary = if self.mode.uses_dspark_tree() {
                    tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                } else {
                    tile8_cap
                };
                let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                let pending = target
                    .pending_dspark_commit
                    .take()
                    .map(|(sp, n, use_last)| {
                        let buf = if use_last {
                            &target.state.last_dspark_tap
                        } else {
                            &target.state.scratch.dspark_taps
                        };
                        (buf, n, sp)
                    });
                target.engine.prefetch_front_expert_lrus(4);
                let dspark = target
                    .dspark
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Metal DSpark drafter not initialized"))?;
                dspark.set_return_stochastic_logits(verify_policy == Dsv41VerifyPolicy::Exact);
                let mut d_out = dspark.draft_block_metal_with_pending(
                    &target.engine,
                    anchor_tok,
                    &target.state.last_dspark_tap,
                    start_pos - 1,
                    req_k,
                    sampling.temperature,
                    self.adaptive_conf_threshold,
                    rng,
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
                    let take = d_out.tokens.len().min(tree_max_primary);
                    let ls = (!d_out.logits.is_empty()).then(|| d_out.logits[..take].to_vec());
                    (d_out.tokens[..take].to_vec(), ls, false)
                };
                let tree_branch = if self.mode.uses_dspark_tree()
                    && !used_lookup
                    && !tokens.is_empty()
                {
                    select_dspark_tree_branch_adaptive(&d_out, tokens.len(), false).or_else(|| {
                        self.lookup
                            .propose_recycle_branch(anchor_tok, &tokens, &d_out.top1_probs)
                    })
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
                    pipespec_pred_b: None,
                    is_lookup_burst: is_burst,
                })
            }
            other => bail!("unsupported Metal speculative mode {other:?}"),
        }
    }

    fn before_two_pass_alt_forward(
        &mut self,
        target: &mut Dsv41MetalTarget,
        start_pos: usize,
        committed_primary: usize,
    ) -> Result<()> {
        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = target.dspark
        {
            dspark.commit_accepted_metal(
                &target.engine,
                &target.state.scratch.dspark_taps,
                committed_primary,
                start_pos,
            )?;
        }
        Ok(())
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut Dsv41MetalTarget,
        start_pos: usize,
        anchor_tok: u32,
        next_tok: u32,
        from_empty_draft: bool,
    ) -> Result<()> {
        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = target.dspark
        {
            dspark.commit_accepted_metal(
                &target.engine,
                &target.state.scratch.dspark_taps,
                1,
                start_pos,
            )?;
            target.copy_tap_to_last(0);
        }
        self.lookup
            .observe_single(anchor_tok, next_tok, from_empty_draft);
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut Dsv41MetalTarget,
        start_pos: usize,
        anchor_tok: u32,
        committed_primary: usize,
        alt_commit: AltBranchCommit,
        outcome: &SpecRoundOutcome,
        draft_ms: f64,
    ) -> Result<()> {
        if !outcome.source.is_lookup() && self.mode.uses_dspark() {
            self.cascade.observe_draft(draft_ms);
        }
        if self.mode.uses_dspark() && target.dspark.is_some() {
            match alt_commit {
                AltBranchCommit::TwoPass => {
                    target.copy_tap_to_last(0);
                    target.pending_dspark_commit = Some((start_pos + committed_primary, 1, true));
                }
                AltBranchCommit::None | AltBranchCommit::SinglePass { .. } => {
                    target.copy_tap_to_last(committed_primary - 1);
                    target.pending_dspark_commit = Some((start_pos, committed_primary, false));
                }
            }
        }
        self.lookup.observe_verified_round(anchor_tok, outcome);
        Ok(())
    }

    fn observe_verify_timing(&mut self, verify_ms: f64, verify_len: usize) {
        self.cascade.observe_verify(verify_ms, verify_len);
    }
}

/// Unified Apple Silicon Metal speculative decoding session backed by [`SpecSession`].
pub struct Dsv41MetalSpecSession {
    inner: SpecSession<Dsv41MetalTarget, Dsv41MetalDrafter>,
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
        let dspark = if mode.uses_dspark() {
            Some(Dsv41MetalDSpark::new(&engine)?)
        } else {
            None
        };
        let base_bsz = engine.config().dspark_block_size;
        let dspark_next_k = base_bsz.clamp(1, DEFAULT_TILE8_MAX_DRAFT);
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
        let mut lookup = LookupDrafter::new(mode.uses_lookup(), mode.uses_dspark_tree());
        lookup.set_burst_max_draft(default_burst_cap);

        let target = Dsv41MetalTarget {
            engine,
            state,
            capture_dspark: mode.uses_dspark(),
            dspark,
            pending_dspark_commit: None,
        };
        let drafter = Dsv41MetalDrafter {
            mode,
            lookup,
            adaptive_conf_threshold: None,
            dspark_next_k,
            base_dspark_block_size: base_bsz,
            cascade: CascadeSpecController::new(0.14, seed_marginal),
        };
        Ok(Self {
            inner: SpecSession::new(target, drafter),
        })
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
        self.inner.drafter.lookup.set_burst_max_draft(max_draft);
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.inner.stats()
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.inner.drafter.mode
    }

    #[must_use]
    pub fn mem_stats(&self) -> Dsv41MetalMemStats {
        self.inner.target.engine.mem_stats(
            Some(&self.inner.target.state),
            self.inner.target.dspark.as_ref(),
        )
    }

    /// Switches speculative decoding mode and resets sequence state.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if matches!(
            mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup | Dsv41SpecMode::DFlash2
        ) {
            bail!("Metal DeepSeek-V4.1 session does not yet support mode {mode:?}");
        }
        if mode.uses_dspark() && self.inner.target.dspark.is_none() {
            self.inner.target.dspark = Some(Dsv41MetalDSpark::new(&self.inner.target.engine)?);
        }
        self.inner.target.capture_dspark = mode.uses_dspark();
        self.inner.drafter.mode = mode;
        self.inner.drafter.lookup.set_enabled(mode.uses_lookup());
        if mode.uses_dspark_tree() {
            self.inner.drafter.lookup.ensure_recycling_enabled();
        }
        self.reset();
        Ok(())
    }

    /// Resets Metal KV caches, DSpark SWA rings, lookup index, and stats for a fresh sequence.
    pub fn reset(&mut self) {
        let _ = self.inner.reset();
    }

    /// Prefills `prompt` on Metal in bounded chunks, seeds DSpark/lookup, and returns the first token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.inner.prefill(prompt)
    }

    /// Runs one Metal decode/verify round and returns `>= 1` newly emitted tokens.
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        self.inner.step_round(max_remaining)
    }

    /// Generates `max_new_tokens` tokens on Apple Silicon Metal following `prompt`.
    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.inner.generate(prompt, max_new_tokens)
    }
}
