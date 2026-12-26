//! [`VerifyTarget`] and [`Dflash2EngineDrafter`] adapters connecting
//! [`GenericDecoderEngine<B>`] to the unified [`crate::spec_session::SpecSession`].

use anyhow::{Result, ensure};
use siphon::SamplingParams;

use super::{DecoderBackend, DecoderKvAddressing, GenericDecoderEngine};
use crate::spec_session::{
    AltBranchCommit, DraftLogits, DraftProposal, DraftSource, Drafter, SpecRoundOutcome,
    VerifyOutput, VerifyPolicy, VerifyTarget,
};

impl<B: DecoderBackend> VerifyTarget for GenericDecoderEngine<B> {
    fn vocab_size(&self) -> usize {
        self.spec.vocab
    }

    fn current_pos(&self) -> usize {
        self.slots[0].pos
    }

    fn reset_target(&mut self) -> Result<()> {
        self.reset_slot(0);
        Ok(())
    }

    fn prefill_target(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        self.backend.prefetch_engram_tokens(prompt);
        let logits = self.prefill(prompt)?;
        let out = VerifyOutput::from_logits(logits, self.spec.vocab);
        out.sample_row(0, sampling, rng)
    }

    fn forward_single(
        &mut self,
        token: u32,
        start_pos: usize,
        greedy: bool,
    ) -> Result<VerifyOutput> {
        ensure!(
            self.slots[0].pos == start_pos,
            "GenericDecoderEngine VerifyTarget start_pos ({start_pos}) != slot 0 pos ({})",
            self.slots[0].pos
        );
        self.backend.prefetch_engram_tokens(&[token]);
        self.grow_slot(0, 1)?;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        self.backend.forward_chunk(
            &[token],
            DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0: start_pos,
                global_base,
                global_limit,
            },
            true,
            true,
            greedy,
        )?;
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        if greedy {
            let tok = self.backend.read_argmax_one()?;
            Ok(VerifyOutput::from_argmax(vec![tok], self.spec.vocab))
        } else {
            let logits = self.backend.read_logits(1)?;
            Ok(VerifyOutput::from_logits(logits, self.spec.vocab))
        }
    }

    fn forward_verify(
        &mut self,
        verify_tokens: &[u32],
        start_pos: usize,
        want_logits: bool,
        single_pass_tree_slot: Option<usize>,
        _pipespec_pred: Option<(&[u32], usize)>,
    ) -> Result<VerifyOutput> {
        ensure!(
            single_pass_tree_slot.is_none(),
            "GenericDecoderEngine does not support single-pass tree verify"
        );
        ensure!(
            self.slots[0].pos == start_pos,
            "GenericDecoderEngine VerifyTarget start_pos ({start_pos}) != slot 0 pos ({})",
            self.slots[0].pos
        );
        let n = verify_tokens.len();
        self.backend.prefetch_engram_tokens(verify_tokens);
        self.grow_slot(0, n)?;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        let run_argmax = !want_logits;
        self.backend.forward_chunk(
            verify_tokens,
            DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0: start_pos,
                global_base,
                global_limit,
            },
            true,
            true,
            run_argmax,
        )?;
        self.slots[0].pos += n;
        self.slots[0].live_tokens.extend_from_slice(verify_tokens);
        if want_logits {
            let logits = self.backend.read_logits(n)?;
            Ok(VerifyOutput::from_logits(logits, self.spec.vocab))
        } else {
            let argmax = self.backend.read_argmax(n)?;
            Ok(VerifyOutput::from_argmax(argmax, self.spec.vocab))
        }
    }

    fn rollback_to(&mut self, new_pos: usize) -> Result<()> {
        let cur_pos = self.slots[0].pos;
        ensure!(
            new_pos <= cur_pos,
            "VerifyTarget::rollback_to: new_pos {new_pos} > current pos {cur_pos}"
        );
        if new_pos == cur_pos {
            return Ok(());
        }
        if cur_pos > self.rewind_window() {
            self.backend.rollback_slot(0, new_pos)?;
        }
        // Truncate `pos`, `live_tokens`, and `host_chunks` without advancing `dflash_ctx_len`,
        // because `SpecSession` calls `on_verify_committed(start_pos, n_commit)` right after.
        self.slots[0].truncate(new_pos);
        Ok(())
    }
}

/// [`Drafter`] adapter driving an attached `DFlash-2` drafter inside [`GenericDecoderEngine<B>`]
/// through the unified [`crate::spec_session::SpecSession`].
#[derive(Debug, Default)]
pub struct Dflash2EngineDrafter;

impl<B: DecoderBackend> Drafter<GenericDecoderEngine<B>> for Dflash2EngineDrafter {
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }

    fn propose(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        anchor_tok: u32,
        _start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        _verify_policy: VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        let Some(spec) = target.backend.dflash_spec() else {
            return Ok(DraftProposal::empty());
        };
        let cap = max_remaining.saturating_sub(1).min(spec.num_draft_tokens);
        if cap == 0 || target.grow_slot(0, cap + 1).is_err() {
            return Ok(DraftProposal::empty());
        }
        let mut step =
            target
                .backend
                .draft_dflash_block(0, anchor_tok, sampling.temperature, rng)?;
        step.draft_tokens.truncate(cap);
        step.proposal_q_rows.truncate(cap);
        let cand_ids = if sampling.temperature > 0.0 {
            let ids = target.backend.read_dflash_cand_ids()?;
            (!ids.is_empty()).then_some(ids)
        } else {
            None
        };
        Ok(DraftProposal {
            tokens: step.draft_tokens,
            source: DraftSource::DFlash2,
            logits: DraftLogits::DFlash2 {
                proposal_q_rows: step.proposal_q_rows,
                cand_ids,
                selector_top_k: spec.selector_top_k,
            },
            tree_branch: None,
            top1_probs: Vec::new(),
            tile_cap: spec.num_draft_tokens,
            pipespec_pred_b: None,
            is_lookup_burst: false,
        })
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        start_pos: usize,
        _anchor_tok: u32,
        _next_tok: u32,
        _from_empty_draft: bool,
    ) -> Result<()> {
        if target.has_dflash() {
            target.backend.commit_dflash_context(0, start_pos, 1)?;
        }
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        start_pos: usize,
        _anchor_tok: u32,
        committed_primary: usize,
        _alt_commit: AltBranchCommit,
        _outcome: &SpecRoundOutcome,
        _draft_ms: f64,
    ) -> Result<()> {
        if target.has_dflash() {
            target
                .backend
                .commit_dflash_context(0, start_pos, committed_primary)?;
        }
        Ok(())
    }
}

/// [`Drafter`] adapter driving an attached `DFly2.1` KV-share / Index-share drafter inside
/// [`GenericDecoderEngine<B>`] through the unified [`crate::spec_session::SpecSession`]
/// (supporting lossless greedy, coupled stochastic, opt-in relaxed, and `HybridDrafter` lookup).
#[derive(Debug, Default)]
pub struct Dfly2EngineDrafter;

impl<B: DecoderBackend> Drafter<GenericDecoderEngine<B>> for Dfly2EngineDrafter {
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }

    fn propose(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        anchor_tok: u32,
        start_pos: usize,
        max_remaining: usize,
        sampling: &SamplingParams,
        _verify_policy: VerifyPolicy,
        rng: &mut u64,
    ) -> Result<DraftProposal> {
        let Some(spec) = target.backend.dfly2_spec() else {
            return Ok(DraftProposal::empty());
        };
        let blk = spec.block_size;
        let max_drafts = blk.saturating_sub(1);
        let cap = max_remaining.saturating_sub(1).min(max_drafts);
        if cap == 0 || start_pos == 0 || target.grow_slot(0, cap + 1).is_err() {
            return Ok(DraftProposal::empty());
        }
        let global_base = target.slots[0].global_base;
        let need_logits = sampling.temperature > 0.0;
        let mut draft = target.backend.draft_dfly2_block(
            0,
            start_pos - 1,
            global_base,
            anchor_tok,
            sampling,
            rng,
            need_logits,
        )?;
        draft.draft_tokens.truncate(cap);
        let k = draft.draft_tokens.len();
        let vocab = target.spec.vocab;
        let logits = if need_logits && draft.draft_logits.len() >= k * vocab {
            DraftLogits::FullVocab(
                (0..k)
                    .map(|i| draft.draft_logits[i * vocab..(i + 1) * vocab].to_vec())
                    .collect(),
            )
        } else {
            DraftLogits::None
        };
        Ok(DraftProposal {
            tokens: draft.draft_tokens,
            source: DraftSource::DFly2,
            logits,
            tree_branch: None,
            top1_probs: draft.confidences.into_iter().take(k).collect(),
            tile_cap: max_drafts,
            pipespec_pred_b: None,
            is_lookup_burst: false,
        })
    }

    fn on_single_step_committed(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        _start_pos: usize,
        _anchor_tok: u32,
        _next_tok: u32,
        _from_empty_draft: bool,
    ) -> Result<()> {
        if target.has_dfly2() {
            target.backend.commit_dfly2_anchor(0, 0);
        }
        Ok(())
    }

    fn on_verify_committed(
        &mut self,
        target: &mut GenericDecoderEngine<B>,
        _start_pos: usize,
        _anchor_tok: u32,
        committed_primary: usize,
        _alt_commit: AltBranchCommit,
        _outcome: &SpecRoundOutcome,
        _draft_ms: f64,
    ) -> Result<()> {
        if target.has_dfly2() && committed_primary > 0 {
            target.backend.commit_dfly2_anchor(0, committed_primary - 1);
        }
        Ok(())
    }
}
