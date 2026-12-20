//! Unified DeepSeek-V4.1-Flash speculative verification runner supporting Plain, DSpark, DFly-2,
//! DFlash-2, standalone Prompt Lookup, and hybrid `DSparkWithLookup` / `DFly2WithLookup` modes
//! with 100% lossless greedy (bit-exact vs plain decode) and coupled stochastic verification.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, ensure};
use siphon::SamplingParams;

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2Stats, Dflash2VerifyOutcome, verify_dflash2_greedy,
        verify_dflash2_stochastic,
    },
    dsv41::{
        cpu::{Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41StageOutput, Dsv41State},
        dfly2::Dfly2Drafter,
        dspark::{DSparkDrafter, DSparkState},
        pp_net::Dsv41Stage0Client,
    },
    host_sampling::{argmax_f32, sample_logits_host, softmax_with_sampling, splitmix64_f32},
    prompt_lookup::{MAX_LOOKUP_DRAFT, PromptLookup},
};

/// Active speculative decoding mode for [`Dsv41SpecSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dsv41SpecMode {
    /// No speculation (plain autoregressive baseline).
    #[default]
    None,
    /// Built-in DSpark drafter (`mtp.0..2`).
    DSpark,
    /// External zero-KV-cache DFly-2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`).
    DFly2,
    /// External DFlash-2 drafter attached via [`Dsv41Dflash2Bridge`].
    DFlash2,
    /// Standalone 7-gram zero-GPU-cost Prompt Lookup drafter.
    PromptLookup,
    /// Hybrid DSpark + Prompt Lookup gated by DSpark's `T1` hint (`5 -> 15 -> 31`).
    DSparkWithLookup,
    /// Hybrid DFly-2 + Prompt Lookup gated by DFly-2's `T1` hint (`6 -> 15 -> 31`).
    DFly2WithLookup,
}

/// Cumulative speculative decoding statistics across a generation session.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dsv41SpecStats {
    pub rounds: usize,
    pub total_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub lookup_rounds: usize,
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    pub dflash2_stats: Dflash2Stats,
    /// Cumulative wall time spent proposing draft tokens across decode rounds (ms).
    pub draft_ms: f64,
    /// Cumulative wall time spent in target forward/verify across decode rounds (ms).
    pub verify_ms: f64,
    /// Cumulative wall time spent in Remote-PP Stage-0 RPC calls across decode rounds (ms).
    pub stage0_net_ms: f64,
    /// Cumulative wall time spent in local Stage-1 execution during Remote-PP decode rounds (ms).
    pub stage1_ms: f64,
}

impl Dsv41SpecStats {
    /// Mean emitted tokens per decode round (`total_tokens / rounds`).
    #[must_use]
    pub fn avg_accept_len(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.total_tokens as f64) / (self.rounds as f64)
        }
    }

    /// Formats a concise per-phase decode timing breakdown:
    /// - Remote-PP (`stage0_net_ms > 0.0`): `draft=X.Xms stage0=Y.Yms stage1=Z.Zms`
    /// - Single-node: `draft=X.Xms verify=Y.Yms`
    #[must_use]
    pub fn format_timing(&self) -> String {
        if self.stage0_net_ms > 0.0 {
            format!(
                "draft={:.1}ms stage0={:.1}ms stage1={:.1}ms",
                self.draft_ms, self.stage0_net_ms, self.stage1_ms
            )
        } else {
            format!(
                "draft={:.1}ms verify={:.1}ms",
                self.draft_ms, self.verify_ms
            )
        }
    }
}

/// Bridge trait connecting any `DFlash-2` drafter consuming `dflash_taps` into [`Dsv41SpecSession`].
pub trait Dsv41Dflash2Bridge {
    /// Draft block geometry (`block_size`, `num_draft_tokens`, `selector_top_k`).
    fn spec(&self) -> Dflash2Spec;
    /// Backbone layer IDs to tap during prefill and verify.
    fn tap_layer_ids(&self) -> &[usize];
    /// Resets any internal drafter state for a new sequence.
    fn reset(&mut self);
    /// Observes accepted target tap activations (`[n_taps][n_accepted * hidden_size]`).
    fn observe_accepted_taps(
        &mut self,
        taps: &[Vec<f32>],
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()>;
    /// Proposes draft tokens from `anchor_tok` at `anchor_pos`.
    fn propose_draft(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep>;
    /// Optional per-slot top-K candidate IDs (`[n_slots * top_k]`) for coupled stochastic verify.
    fn last_cand_ids(&self) -> Option<&[u32]> {
        None
    }
}

/// Lossless coupled rejection sampling verification for full-vocab draft logits (DSpark / DFly-2)
/// or deterministic drafts (`draft_logits = None`, e.g., Prompt Lookup).
#[must_use]
pub fn verify_full_vocab_coupled(
    target_logits: &[f32],
    vocab: usize,
    draft_tokens: &[u32],
    draft_logits: Option<&[Vec<f32>]>,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> Dflash2VerifyOutcome {
    let k = draft_tokens.len();
    if sampling.temperature <= 0.0 {
        let mut target_argmax = Vec::with_capacity(k + 1);
        for i in 0..=k {
            target_argmax.push(argmax_f32(&target_logits[i * vocab..(i + 1) * vocab]));
        }
        return verify_dflash2_greedy(draft_tokens, &target_argmax);
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for (e, &cand) in draft_tokens.iter().enumerate() {
        let p = softmax_with_sampling(&target_logits[e * vocab..(e + 1) * vocab], sampling);
        let q_opt = draft_logits.map(|dl| softmax_with_sampling(&dl[e], sampling));
        let d = cand as usize;
        let p_d = p[d];
        let q_d = q_opt.as_ref().map_or(1.0f32, |q| q[d]).max(1e-30);
        let accept_prob = (p_d / q_d).min(1.0);
        if splitmix64_f32(rng) < accept_prob {
            emitted.push(cand);
            accepted += 1;
        } else {
            // Sample from residual max(0, p - q) normalized.
            let mut resid = vec![0.0f32; vocab];
            let mut sum = 0.0f32;
            if let Some(ref q) = q_opt {
                for v in 0..vocab {
                    let r = (p[v] - q[v]).max(0.0);
                    resid[v] = r;
                    sum += r;
                }
            } else {
                for v in 0..vocab {
                    let qv = if v == d { 1.0 } else { 0.0 };
                    let r = (p[v] - qv).max(0.0);
                    resid[v] = r;
                    sum += r;
                }
            }
            let dist = if sum > 1e-12 {
                let inv = 1.0 / sum;
                for r in &mut resid {
                    *r *= inv;
                }
                &resid
            } else {
                &p
            };
            let u = splitmix64_f32(rng);
            let mut cdf = 0.0f32;
            let mut corr = (vocab - 1) as u32;
            for (v, &prob) in dist.iter().enumerate() {
                cdf += prob;
                if u < cdf {
                    corr = v as u32;
                    break;
                }
            }
            emitted.push(corr);
            break;
        }
    }
    if accepted == k {
        let bonus = sample_logits_host(&target_logits[k * vocab..(k + 1) * vocab], sampling, rng);
        emitted.push(bonus);
    }

    Dflash2VerifyOutcome {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: k,
        committed_tokens: accepted + 1,
    }
}

/// Unified speculative decoding session orchestrating target verification, cache rollback,
/// DSpark, DFly-2, DFlash-2, and Prompt Lookup.
pub struct Dsv41SpecSession {
    engine: Arc<Dsv41CpuEngine>,
    state: Dsv41State,
    stage0_client: Option<Dsv41Stage0Client>,
    mode: Dsv41SpecMode,
    dspark: Option<(DSparkDrafter, DSparkState)>,
    dfly2: Option<Dfly2Drafter>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: PromptLookup,
    sampling: SamplingParams,
    rng: u64,
    adaptive_conf_threshold: Option<f32>,
    anchor_tok: Option<u32>,
    /// Last accepted target main_hidden row (`[n_targets * dim]`) for DSpark drafting.
    last_dspark_main_hidden: Vec<f32>,
    stats: Dsv41SpecStats,
}

/// Alias exported alongside [`Dsv41SpecSession`].
pub type Dsv41SpecRunner = Dsv41SpecSession;

impl Dsv41SpecSession {
    /// Creates a new speculative session in `mode` with default greedy sampling.
    pub fn new(engine: Arc<Dsv41CpuEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let initial_cap = match mode {
            Dsv41SpecMode::DSparkWithLookup => {
                engine.config().dspark_block_size.clamp(2, MAX_LOOKUP_DRAFT)
            }
            Dsv41SpecMode::DFly2WithLookup => 6,
            _ => 7,
        };
        let lookup_enabled = matches!(
            mode,
            Dsv41SpecMode::PromptLookup
                | Dsv41SpecMode::DSparkWithLookup
                | Dsv41SpecMode::DFly2WithLookup
        );
        let dspark = if matches!(
            mode,
            Dsv41SpecMode::DSpark | Dsv41SpecMode::DSparkWithLookup
        ) {
            let dr = DSparkDrafter::new(Arc::clone(engine.weights()))?;
            let st = dr.new_state();
            Some((dr, st))
        } else {
            None
        };
        Ok(Self {
            engine,
            state,
            stage0_client: None,
            mode,
            dspark,
            dfly2: None,
            dflash2: None,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, initial_cap),
            sampling: SamplingParams::default(),
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            anchor_tok: None,
            last_dspark_main_hidden: Vec::new(),
            stats: Dsv41SpecStats::default(),
        })
    }

    /// Attaches a remote Stage-0 TCP client ([`Dsv41Stage0Client`]) for 2-host pipeline-parallel
    /// execution (Host A = Stage 0 `[0..cut)` + NVMe Engram, Host B = local Stage 1 `[cut..N)` +
    /// `lm_head` + `DSpark` / `DFly-2` / `DFlash-2` / `PromptLookup`).
    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let w = self.engine.weights();
        let cfg = &w.config;
        ensure!(
            info.stage_start == 0 && info.stage_end == w.stage_start,
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            w.stage_start,
            w.stage_end
        );
        ensure!(
            w.stage_end == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            w.stage_end
        );
        ensure!(
            info.hc_mult == cfg.hc_mult && info.hidden_size == cfg.hidden_size,
            "remote stage0 geometry (hc_mult={}, hidden_size={}) != local (hc_mult={}, hidden_size={})",
            info.hc_mult,
            info.hidden_size,
            cfg.hc_mult,
            cfg.hidden_size
        );
        self.stage0_client = Some(client);
        Ok(self)
    }

    /// Mutable reference to the attached remote Stage-0 client, if any.
    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.stage0_client.as_mut()
    }

    /// Attaches a [`Dfly2Drafter`] (required for [`Dsv41SpecMode::DFly2`] / `DFly2WithLookup`).
    #[must_use]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        let cap = (drafter.config().block_size - 1).clamp(2, MAX_LOOKUP_DRAFT);
        if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
            self.lookup = PromptLookup::with_initial_cap(true, cap);
        }
        self.dfly2 = Some(drafter);
        self
    }

    /// Attaches a [`Dsv41Dflash2Bridge`] (required for [`Dsv41SpecMode::DFlash2`]).
    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.dflash2 = Some(bridge);
        self
    }

    /// Sets sampling parameters and PRNG seed.
    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    /// Enables adaptive DSpark confidence-head early truncation (`sigmoid(conf[i]) >= thresh`).
    #[must_use]
    pub fn with_adaptive_conf_threshold(mut self, threshold: Option<f32>) -> Self {
        self.adaptive_conf_threshold = threshold;
        self
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn target_state(&self) -> &Dsv41State {
        &self.state
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    /// Switches speculative decoding mode without reloading weights, resetting sequence state.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if matches!(
            mode,
            Dsv41SpecMode::DSpark | Dsv41SpecMode::DSparkWithLookup
        ) && self.dspark.is_none()
        {
            let dr = DSparkDrafter::new(Arc::clone(self.engine.weights()))?;
            let st = dr.new_state();
            self.dspark = Some((dr, st));
        }
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            ensure!(
                self.dfly2.is_some(),
                "mode {mode:?} requires an attached DFly-2 drafter"
            );
        }
        let lookup_enabled = matches!(
            mode,
            Dsv41SpecMode::PromptLookup
                | Dsv41SpecMode::DSparkWithLookup
                | Dsv41SpecMode::DFly2WithLookup
        );
        let initial_cap = match mode {
            Dsv41SpecMode::DSparkWithLookup => self
                .engine
                .weights()
                .config
                .dspark_block_size
                .clamp(2, MAX_LOOKUP_DRAFT),
            Dsv41SpecMode::DFly2WithLookup => self.dfly2.as_ref().map_or(6, |d| {
                (d.config().block_size - 1).clamp(2, MAX_LOOKUP_DRAFT)
            }),
            _ => 7,
        };
        self.mode = mode;
        self.lookup = PromptLookup::with_initial_cap(lookup_enabled, initial_cap);
        self.reset()
    }

    /// Resets target state (including remote Stage 0 if attached), drafter state, lookup index,
    /// and stats for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.state.reset();
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
        }
        if let Some((_, ref mut st)) = self.dspark {
            st.reset();
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset();
        self.anchor_tok = None;
        self.last_dspark_main_hidden.clear();
        self.stats = Dsv41SpecStats::default();
        Ok(())
    }

    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        record_decode_timing: bool,
    ) -> Result<Dsv41StageOutput> {
        if let Some(ref mut client) = self.stage0_client {
            let t_s0 = Instant::now();
            let boundary =
                client.forward_tokens(tokens, start_pos, opts.record_rollback_snapshot)?;
            let s0_ms = t_s0.elapsed().as_secs_f64() * 1e3;
            let t_s1 = Instant::now();
            let out = self.engine.forward_stage(
                &mut self.state,
                Some(tokens),
                Some(&boundary),
                start_pos,
                opts,
            )?;
            let s1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
            if record_decode_timing {
                self.stats.stage0_net_ms += s0_ms;
                self.stats.stage1_ms += s1_ms;
                self.stats.verify_ms += s0_ms + s1_ms;
            }
            Ok(out)
        } else {
            let t_v = Instant::now();
            let out = self
                .engine
                .forward_tokens(&mut self.state, tokens, start_pos, opts)?;
            if record_decode_timing {
                self.stats.verify_ms += t_v.elapsed().as_secs_f64() * 1e3;
            }
            Ok(out)
        }
    }

    fn rollback_target(&mut self, new_len: usize) -> Result<()> {
        let needs_rollback = new_len < self.state.seq_len;
        self.state.rollback_to(new_len)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_len)?;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.stats.stage0_net_ms += rb_ms;
            self.stats.verify_ms += rb_ms;
        }
        Ok(())
    }

    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        let capture_dspark_hidden = self.dspark.is_some();
        let dflash_tap_layers = self
            .dflash2
            .as_ref()
            .map(|b| b.tap_layer_ids().to_vec())
            .unwrap_or_default();
        let capture_dfly2_target_layers = self
            .dfly2
            .as_ref()
            .map(|d| d.config().target_index_layers.clone())
            .unwrap_or_default();
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden,
            dflash_tap_layers,
            capture_dfly2_target_layers,
            record_rollback_snapshot: record_rollback,
        }
    }

    /// Prefills `prompt`, seeds active drafters/lookup, and returns the first generated token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        self.reset()?;
        let opts = self.capture_opts(false, false);
        let out = self.forward_target(prompt, 0, &opts, false)?;
        let logits = out
            .logits
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
        let first_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);

        if let Some((ref drafter, ref mut st)) = self.dspark {
            let mh = out
                .dspark_main_hidden
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing dspark_main_hidden"))?;
            drafter.seed_prefill(st, mh, prompt.len())?;
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            self.last_dspark_main_hidden = mh[(prompt.len() - 1) * row_dim..].to_vec();
        }
        if let Some(ref mut bridge) = self.dflash2 {
            bridge.observe_accepted_taps(&out.dflash_taps, prompt.len(), 0)?;
        }

        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    /// Runs one decode round (plain or speculative) and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 speculative modes cleanly with unified verification and rollback"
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

        // 1. Plain single-token decode (or when only 1 token remains).
        if self.mode == Dsv41SpecMode::None || max_remaining == 1 {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts, true)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            if let Some((ref drafter, ref mut st)) = self.dspark
                && let Some(ref mh) = out.dspark_main_hidden
            {
                drafter.commit_accepted(st, mh, 1, start_pos)?;
                self.last_dspark_main_hidden.clone_from(mh);
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&out.dflash_taps, 1, start_pos)?;
            }
            self.lookup.observe_one(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        // 2. Propose draft tokens according to active mode.
        let t_draft = Instant::now();
        let max_draft = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut dflash_step: Option<Dflash2DraftStep> = None;
        let mut used_lookup = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let mut buf = Vec::new();
                if self.lookup.propose_with_hint(None, max_draft, &mut buf) {
                    draft_tokens = buf;
                    used_lookup = true;
                }
            }
            Dsv41SpecMode::DSpark | Dsv41SpecMode::DSparkWithLookup => {
                let (drafter, st) = self
                    .dspark
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DSpark drafter not initialized"))?;
                let d_out = drafter.draft_block(
                    st,
                    anchor_tok,
                    &self.last_dspark_main_hidden,
                    start_pos - 1,
                    self.sampling.temperature,
                    self.adaptive_conf_threshold,
                    &mut self.rng,
                )?;
                let t1_hint = d_out.tokens.first().copied();
                let mut lookup_buf = Vec::new();
                if self.mode == Dsv41SpecMode::DSparkWithLookup
                    && self
                        .lookup
                        .propose_with_hint(t1_hint, max_draft, &mut lookup_buf)
                {
                    draft_tokens = lookup_buf;
                    used_lookup = true;
                } else {
                    let take = d_out.tokens.len().min(max_draft);
                    draft_tokens = d_out.tokens[..take].to_vec();
                    draft_logits = Some(d_out.logits[..take].to_vec());
                }
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let drafter = self
                    .dfly2
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DFly-2 drafter not attached"))?;
                let target_st = self.engine.build_dfly2_target_state(
                    &self.state,
                    &drafter.config().target_kv_layers,
                    &drafter.config().target_index_layers,
                )?;
                let d_out = drafter.draft_block(
                    anchor_tok,
                    &target_st.last_final_norm_hidden,
                    &target_st.layer_contexts,
                    start_pos,
                    self.sampling.temperature,
                    &mut self.rng,
                )?;
                let t1_hint = d_out.tokens.first().copied();
                let mut lookup_buf = Vec::new();
                if self.mode == Dsv41SpecMode::DFly2WithLookup
                    && self
                        .lookup
                        .propose_with_hint(t1_hint, max_draft, &mut lookup_buf)
                {
                    draft_tokens = lookup_buf;
                    used_lookup = true;
                } else {
                    let take = d_out.tokens.len().min(max_draft);
                    draft_tokens = d_out.tokens[..take].to_vec();
                    draft_logits = Some(d_out.logits[..take].to_vec());
                }
            }
            Dsv41SpecMode::DFlash2 => {
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step =
                    bridge.propose_draft(anchor_tok, start_pos, &self.sampling, &mut self.rng)?;
                if step.draft_tokens.len() > max_draft {
                    step.draft_tokens.truncate(max_draft);
                    step.proposal_q_rows.truncate(max_draft);
                }
                draft_tokens.clone_from(&step.draft_tokens);
                dflash_step = Some(step);
            }
        }
        self.stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1e3;

        // If no draft tokens were proposed (e.g. standalone PromptLookup miss), run plain 1-token step.
        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts, true)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        // 3. Target multi-token verify forward pass with lossless rollback recording.
        let mut verify_ids = Vec::with_capacity(draft_tokens.len() + 1);
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let opts = self.capture_opts(true, true);
        let out = self.forward_target(&verify_ids, start_pos, &opts, true)?;
        let verify_logits = out.logits.as_ref().expect("full verify logits");

        // 4. Lossless verification (greedy or coupled stochastic).
        let outcome = if let Some(ref step) = dflash_step {
            let bridge = self.dflash2.as_ref().expect("dflash2 bridge");
            if self.sampling.temperature <= 0.0 {
                let mut target_argmax = Vec::with_capacity(step.draft_tokens.len() + 1);
                for i in 0..=step.draft_tokens.len() {
                    target_argmax.push(argmax_f32(&verify_logits[i * vocab..(i + 1) * vocab]));
                }
                verify_dflash2_greedy(&step.draft_tokens, &target_argmax)
            } else if let Some(cand_ids) = bridge.last_cand_ids() {
                verify_dflash2_stochastic(
                    verify_logits,
                    cand_ids,
                    &step.draft_tokens,
                    &step.proposal_q_rows,
                    vocab,
                    bridge.spec().selector_top_k,
                    &self.sampling,
                    &mut self.rng,
                )
            } else {
                verify_full_vocab_coupled(
                    verify_logits,
                    vocab,
                    &step.draft_tokens,
                    None,
                    &self.sampling,
                    &mut self.rng,
                )
            }
        } else {
            verify_full_vocab_coupled(
                verify_logits,
                vocab,
                &draft_tokens,
                draft_logits.as_deref(),
                &self.sampling,
                &mut self.rng,
            )
        };

        // 5. Roll back target KV / Compressor / SWA / Engram / DFly-2 state to `start_pos + committed_tokens`.
        let committed = outcome.committed_tokens;
        self.rollback_target(start_pos + committed)?;

        // 6. Update drafters & lookup with the exact accepted prefix.
        if let Some((ref drafter, ref mut st)) = self.dspark
            && let Some(ref mh) = out.dspark_main_hidden
        {
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            drafter.commit_accepted(st, &mh[..committed * row_dim], committed, start_pos)?;
            self.last_dspark_main_hidden =
                mh[(committed - 1) * row_dim..committed * row_dim].to_vec();
        }
        if let Some(ref mut bridge) = self.dflash2 {
            let d = self.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = out
                .dflash_taps
                .iter()
                .map(|t| t[..committed * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed, start_pos)?;
            self.stats.dflash2_stats.record(&outcome);
        }

        if used_lookup {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);

        self.anchor_tok = outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += outcome.proposed_drafts;
        self.stats.accepted += outcome.accepted_drafts;
        self.stats.total_tokens += outcome.emitted.len();

        Ok(outcome.emitted)
    }

    /// Generates exactly `max_new_tokens` tokens following `prompt` (including the first token
    /// predicted after prefill).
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
