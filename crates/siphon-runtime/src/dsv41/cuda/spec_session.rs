//! Unified GPU speculative decoding session (DSpark, DFly-2, DFlash-2, Prompt Lookup, Hybrid).

use super::dfly2::Dsv41CudaDfly2;
use super::dspark::Dsv41CudaDSpark;
use super::engine::{Dsv41CudaEngine, FastStageResult, GpuForwardMode};
use super::graphs::Dsv41CudaGraphStats;
use super::hybrid_moe::Dsv41HybridMoeStats;
use super::state::Dsv41CudaState;
use super::weights::Dsv41CudaMemStats;
use crate::dflash2_generic::{
    Dflash2DraftStep, Dflash2VerifyOutcome, verify_dflash2_greedy, verify_dflash2_stochastic,
};
use crate::dsv41::pp_net::Dsv41Stage0Client;
use crate::dsv41::spec::{
    CascadeSpecController, DSPARK_ADAPTIVE_EXTEND_PROB, DSPARK_ADAPTIVE_MAX_K,
    DSPARK_ADAPTIVE_STOP_PROB, DSparkTreeBranch, Dsv41VerifyPolicy, HYBRID_DRAFT_OVERHEAD_COST,
    HYBRID_LOOKUP_MIN_LEN, HYBRID_TOKEN_MARGINAL_COST, apply_dspark_adaptive_tile8,
    apply_dspark_hybrid_adaptive_with_costs, dsv41_pipespec_env_enabled,
    extract_high_conf_dspark_pred_b, predict_pipespec_next_tokens,
    resolve_hybrid_lookup_and_neural_with_burst, select_dspark_tree_branch_adaptive,
    should_use_lookup_direct, verify_full_vocab_coupled, verify_relaxed_acceptance,
};
use crate::dsv41::{
    Dfly2Config, Dfly2Drafter, Dfly2Weights, Dsv41CaptureOpts, Dsv41Dflash2Bridge, Dsv41SpecMode,
    Dsv41SpecStats,
};
use crate::host_sampling::sample_logits_host;
use crate::moe_spec::MoeSpecConfig;
use crate::prompt_lookup::{
    DEFAULT_TILE8_MAX_DRAFT, MAX_LOOKUP_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT,
    PROMPT_LOOKUP_BURST_MAX_DRAFT, PromptLookup, PromptLookupDraft,
};
use crate::sam_lookup::TokenRecyclingTable;
use anyhow::{Result, bail, ensure};
use siphon::SamplingParams;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

// ---------------------------------------------------------------------------
// 8. GPU Speculative Decoding Session (DSpark, DFly-2, DFlash-2, Prompt Lookup)
// ---------------------------------------------------------------------------

#[expect(
    clippy::large_enum_variant,
    reason = "one-shot drafter source descriptor stored only for reload"
)]
enum Dsv41Dfly2Source {
    StreamingDir(PathBuf),
    InMemory(Dfly2Weights),
}

/// Unified CUDA GPU speculative decoding session for DeepSeek-V4.1-Flash supporting Plain,
/// 100% GPU-resident Built-in DSpark, 100% GPU-resident DFly-2, DFlash-2, standalone Prompt
/// Lookup, and Hybrid modes with 100% lossless GPU cache rollback.
///
/// `dspark_gpu` and `dfly2_gpu` share an **exclusive GPU drafter slot**: switching between DSpark
/// and DFly-2 unloads the currently resident drafter and synchronizes/trims CUDA memory before
/// loading the target drafter so a 121 GiB unified-memory host (DGX Spark) never holds both
/// `~8.4 GiB` drafters simultaneously.
pub struct Dsv41CudaSpecSession {
    pub(super) engine: Arc<Dsv41CudaEngine>,
    pub(super) state: Dsv41CudaState,
    stage0_client: Option<Dsv41Stage0Client>,
    pipespec_enabled: bool,
    has_pending_pipespec: bool,
    history: Vec<u32>,
    pub(super) mode: Dsv41SpecMode,
    dspark_gpu: Option<Dsv41CudaDSpark>,
    dfly2_gpu: Option<Result<Dsv41CudaDfly2>>,
    dfly2_source: Option<Dsv41Dfly2Source>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: PromptLookup,
    lookup_burst_max_draft: usize,
    recycle: TokenRecyclingTable,
    pub(super) sampling: SamplingParams,
    verify_policy: Dsv41VerifyPolicy,
    pub(super) rng: u64,
    pub(super) adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    hybrid_adaptive_draft: bool,
    hybrid_acc_ema: f32,
    hybrid_low_streak: usize,
    hybrid_skip_countdown: usize,
    cascade: CascadeSpecController,
    pub(super) anchor_tok: Option<u32>,
    pub(super) stats: Dsv41SpecStats,
}

impl Dsv41CudaSpecSession {
    /// Creates a new CUDA speculative session in `mode` with default greedy sampling and
    /// [`Dsv41VerifyPolicy::Exact`].
    pub fn new(engine: Arc<Dsv41CudaEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let lookup_enabled = mode.uses_lookup();
        let dspark_gpu = if mode.uses_dspark() {
            let mut dr = Dsv41CudaDSpark::new(&engine)?;
            dr.set_cuda_graph_enabled(state.cuda_graph_enabled());
            Some(dr)
        } else {
            None
        };
        let dspark_next_k = engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        Ok(Self {
            engine,
            state,
            stage0_client: None,
            pipespec_enabled: dsv41_pipespec_env_enabled(),
            has_pending_pipespec: false,
            history: Vec::new(),
            mode,
            dspark_gpu,
            dfly2_gpu: None,
            dfly2_source: None,
            dflash2: None,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT),
            lookup_burst_max_draft: PROMPT_LOOKUP_BURST_MAX_DRAFT,
            recycle: TokenRecyclingTable::from_env(mode.uses_dspark_tree()),
            sampling: SamplingParams::default(),
            verify_policy: Dsv41VerifyPolicy::Exact,
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            dspark_next_k,
            hybrid_adaptive_draft: true,
            hybrid_acc_ema: 2.5,
            hybrid_low_streak: 0,
            hybrid_skip_countdown: 0,
            cascade: CascadeSpecController::new(
                HYBRID_DRAFT_OVERHEAD_COST,
                match MoeSpecConfig::from_env().miss_budget {
                    Some(0) => 0.14,
                    Some(1..=2) => 0.24,
                    Some(3..=4) => 0.32,
                    _ => HYBRID_TOKEN_MARGINAL_COST,
                },
            ),
            anchor_tok: None,
            stats: Dsv41SpecStats::default(),
        })
    }

    /// Returns whether CUDA Graph capture & replay is enabled on this session's target state.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.state.cuda_graph_enabled()
    }

    /// Enables or disables CUDA Graph capture & replay on this session's target state and DSpark drafter.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.state.set_cuda_graph_enabled(enabled);
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.set_cuda_graph_enabled(enabled);
        }
    }

    /// Clears all cached CUDA graphs on this session's target state and DSpark drafter.
    pub fn clear_cuda_graphs(&mut self) {
        self.state.clear_cuda_graphs();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.clear_cuda_graphs();
        }
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this session's target state.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.state.cuda_graph_stats()
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for the GPU DSpark drafter, if loaded.
    #[must_use]
    pub fn dspark_cuda_graph_stats(&self) -> Option<Dsv41CudaGraphStats> {
        self.dspark_gpu
            .as_ref()
            .map(Dsv41CudaDSpark::cuda_graph_stats)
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

    /// Returns `true` if GPU DSpark is currently resident in VRAM.
    #[must_use]
    pub const fn is_dspark_loaded(&self) -> bool {
        self.dspark_gpu.is_some()
    }

    /// Returns `true` if GPU DFly-2 is currently resident in VRAM.
    #[must_use]
    pub fn is_dfly2_loaded(&self) -> bool {
        matches!(self.dfly2_gpu, Some(Ok(_)))
    }

    /// Configured streaming DFly-2 checkpoint directory, if attached via [`Self::with_cuda_dfly2_dir`].
    #[must_use]
    pub fn dfly2_dir(&self) -> Option<&Path> {
        match self.dfly2_source.as_ref() {
            Some(Dsv41Dfly2Source::StreamingDir(p)) => Some(p.as_path()),
            _ => None,
        }
    }

    /// Attaches a remote Stage-0 TCP client ([`Dsv41Stage0Client`]) for 2-host pipeline-parallel
    /// CUDA execution (Host A = Stage 0 `[0..cut)` + NVMe Engram, Host B = local Stage 1 `[cut..N)`
    /// + `lm_head` + GPU `DSpark` / GPU `DFly-2` / `DFlash-2` / `PromptLookup`).
    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let cfg = self.engine.config();
        ensure!(
            info.stage_start == 0 && info.stage_end == self.engine.stage_start(),
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            self.engine.stage_start(),
            self.engine.stage_end()
        );
        ensure!(
            self.engine.stage_end() == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            self.engine.stage_end()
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

    /// Returns whether asynchronous 2-stage `PipeSpec` pipeline overlap is enabled.
    #[must_use]
    pub const fn pipespec_enabled(&self) -> bool {
        self.pipespec_enabled
    }

    /// Enables or disables asynchronous 2-stage `PipeSpec` pipeline overlap on Remote-PP rounds.
    pub const fn set_pipespec_enabled(&mut self, enabled: bool) {
        self.pipespec_enabled = enabled;
    }

    /// Builder configuring asynchronous 2-stage `PipeSpec` pipeline overlap.
    #[must_use]
    pub const fn with_pipespec(mut self, enabled: bool) -> Self {
        self.pipespec_enabled = enabled;
        self
    }

    /// Attaches a DFly-2 drafter, uploading it onto the GPU immediately only when the active mode
    /// uses DFly-2 (otherwise keeping the exclusive GPU drafter slot free until `set_mode`).
    #[must_use]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "preserves Dsv41SpecSession::with_dfly2 ergonomic builder signature"
    )]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        self.dfly2_source = Some(Dsv41Dfly2Source::InMemory(drafter.weights().clone()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            let _ = self.unload_dspark();
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Dsv41CudaDfly2::new(&self.engine, drafter.weights()));
        }
        self
    }

    /// Fallible alternative to [`Self::with_dfly2`], uploading `weights` immediately only when
    /// the active mode uses DFly-2 so DSpark and DFly-2 are never simultaneously resident.
    pub fn with_cuda_dfly2(mut self, weights: &Dfly2Weights) -> Result<Self> {
        self.dfly2_source = Some(Dsv41Dfly2Source::InMemory(weights.clone()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.unload_dspark()?;
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Ok(Dsv41CudaDfly2::new(&self.engine, weights)?));
        }
        Ok(self)
    }

    /// Registers a streaming DFly-2 checkpoint directory and streams it onto GPU immediately only
    /// when the active mode uses DFly-2; otherwise keeps it ready for exclusive-slot lazy load
    /// when switching via [`Self::set_mode`].
    pub fn with_cuda_dfly2_dir(mut self, dir: &Path) -> Result<Self> {
        let _ = Dfly2Config::from_dir(dir)?;
        self.dfly2_source = Some(Dsv41Dfly2Source::StreamingDir(dir.to_path_buf()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.unload_dspark()?;
            let dr = Dsv41CudaDfly2::load_dir_streaming(&self.engine, dir)?;
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Ok(dr));
        }
        Ok(self)
    }

    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.dflash2 = Some(bridge);
        self
    }

    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    /// Builder configuring the opt-in verification acceptance policy (default [`Dsv41VerifyPolicy::Exact`]).
    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.verify_policy = policy;
        self
    }

    /// Sets the active verification acceptance policy (`Exact` or opt-in `Relaxed`).
    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.verify_policy = policy;
    }

    /// Returns the active verification acceptance policy.
    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.verify_policy
    }

    /// Configures the dynamic exact-span `PromptLookup` burst cap (clamped to `7..=24`, default `16`).
    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.lookup_burst_max_draft =
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT);
    }

    /// Returns the configured dynamic exact-span `PromptLookup` burst cap.
    #[must_use]
    pub const fn lookup_burst_max_draft(&self) -> usize {
        self.lookup_burst_max_draft
    }

    /// Builder enabling or disabling Hybrid GPU+CPU DDR5 adaptive draft width control
    /// (default `true`; has no effect when running 100% full-VRAM).
    #[must_use]
    pub const fn with_hybrid_adaptive_draft(mut self, enabled: bool) -> Self {
        self.hybrid_adaptive_draft = enabled;
        self
    }

    /// Enables or disables Hybrid GPU+CPU DDR5 adaptive draft width control.
    pub const fn set_hybrid_adaptive_draft(&mut self, enabled: bool) {
        self.hybrid_adaptive_draft = enabled;
    }

    /// Returns whether Hybrid GPU+CPU DDR5 adaptive draft width control is enabled.
    #[must_use]
    pub const fn hybrid_adaptive_draft(&self) -> bool {
        self.hybrid_adaptive_draft
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    /// Switches speculative decoding mode while enforcing an **exclusive GPU drafter slot**:
    /// - Switching into `DSpark` / `DSparkWithLookup` / `DSparkTree` / `DSparkTreeWithLookup`
    ///   unloads any resident `dfly2_gpu` first (with `stream.synchronize()` + `trim_mem_pool()`)
    ///   before lazily loading `dspark_gpu`.
    /// - Switching into `DFly2` / `DFly2WithLookup` unloads any resident `dspark_gpu` first (with
    ///   `stream.synchronize()` + `trim_mem_pool()`) before lazily loading `dfly2_gpu` from
    ///   `dfly2_source`.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if mode.uses_dspark() {
            self.unload_dfly2()?;
            if self.dspark_gpu.is_none() {
                let mut dr = Dsv41CudaDSpark::new(&self.engine)?;
                dr.set_cuda_graph_enabled(self.state.cuda_graph_enabled());
                self.dspark_gpu = Some(dr);
            }
        } else if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            self.unload_dspark()?;
            match self.dfly2_gpu.as_ref() {
                Some(Ok(_)) => {}
                Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                None => match self.dfly2_source.as_ref() {
                    Some(Dsv41Dfly2Source::StreamingDir(dir)) => {
                        let dr = Dsv41CudaDfly2::load_dir_streaming(&self.engine, dir)?;
                        self.dfly2_gpu = Some(Ok(dr));
                    }
                    Some(Dsv41Dfly2Source::InMemory(weights)) => {
                        let dr = Dsv41CudaDfly2::new(&self.engine, weights)?;
                        self.dfly2_gpu = Some(Ok(dr));
                    }
                    None => {
                        bail!("mode {mode:?} requires an attached DFly-2 drafter (`--dfly2`)")
                    }
                },
            }
        }
        debug_assert!(
            !(self.dspark_gpu.is_some() && self.dfly2_gpu.is_some()),
            "DSpark and DFly-2 must never both be resident on GPU simultaneously"
        );
        let lookup_enabled = mode.uses_lookup();
        self.mode = mode;
        self.lookup = PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT);
        if mode.uses_dspark_tree() && !self.recycle.is_enabled() {
            self.recycle = TokenRecyclingTable::from_env(true);
        }
        self.reset()
    }

    /// Hot-reloads Laminar CUDA kernels across Backbone, DSpark, and DFly-2 via `cuModuleLoadData`
    /// while keeping 100% of resident weights untouched (`< 50 ms`), invalidating all captured
    /// CUDA graphs so subsequent steps re-capture fresh graphs using the reloaded kernels.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.state.clear_cuda_graphs();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.clear_cuda_graphs();
        }
        self.engine.reload_kernels_shared(jit_dir)?;
        if let Some(Ok(ref mut dfly)) = self.dfly2_gpu {
            if dfly.shares_engine_kernels {
                dfly.rebind_kernels(self.engine.kernels());
            } else {
                dfly.reload_kernels(jit_dir)?;
            }
        }
        Ok(())
    }

    /// Hot-reloads local Stage-1 (+ drafter) kernels AND remote Stage-0 kernels (when connected
    /// via [`Self::with_stage0_client`]), returning `(local_ms, remote_stage0_ms)`.
    pub fn reload_all_kernels(
        &mut self,
        local_jit_dir: Option<&Path>,
        remote_jit_dir: Option<&str>,
    ) -> Result<(f64, Option<f64>)> {
        let t_local = Instant::now();
        self.reload_kernels(local_jit_dir)?;
        let local_ms = t_local.elapsed().as_secs_f64() * 1e3;
        let remote_ms = if let Some(ref mut client) = self.stage0_client {
            Some(client.reload_kernels(remote_jit_dir)?)
        } else {
            None
        };
        Ok((local_ms, remote_ms))
    }

    /// Returns exact GPU & host memory residency breakdown across engine, KV/scratch state, and
    /// any loaded GPU drafters (DSpark / DFly-2).
    #[must_use]
    pub fn mem_stats(&self) -> Dsv41CudaMemStats {
        let dfly2 = self.dfly2_gpu.as_ref().and_then(|r| r.as_ref().ok());
        self.engine
            .mem_stats(Some(&self.state), self.dspark_gpu.as_ref(), dfly2)
    }

    /// Returns Hybrid GPU+CPU `T16` MoE residency and hit-rate stats, or `None` if full-VRAM.
    #[must_use]
    pub fn hybrid_moe_stats(&self) -> Option<Dsv41HybridMoeStats> {
        self.engine.hybrid_moe_stats()
    }

    /// Resets per-layer Hybrid GPU+CPU `T16` MoE hit/miss/prefetch counters.
    pub fn reset_hybrid_moe_stats(&self) {
        self.engine.reset_hybrid_moe_stats();
    }

    /// Resets GPU caches (including remote Stage 0 if attached), drafter state, lookup index, and
    /// stats for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.state.reset()?;
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
            client.reset_pipespec_stats();
        }
        self.has_pending_pipespec = false;
        self.history.clear();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.reset()?;
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset();
        self.recycle.reset();
        self.dspark_next_k = self
            .engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.hybrid_acc_ema = 2.5;
        self.hybrid_low_streak = 0;
        self.hybrid_skip_countdown = 0;
        self.anchor_tok = None;
        self.stats = Dsv41SpecStats::default();
        Ok(())
    }

    fn forward_target_fast(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        record_decode_timing: bool,
    ) -> Result<FastStageResult> {
        self.forward_target_fast_with_tree(
            tokens,
            start_pos,
            opts,
            fwd_mode,
            record_decode_timing,
            None,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA stage forward helper unifying Remote-PP PipeSpec overlap and local single-pass tree verify"
    )]
    fn forward_target_fast_with_tree(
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
                        self.stats.pipespec_hits += 1;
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
                self.stats.pipespec_submitted += 1;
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
                self.stats.stage0_net_ms += s0_ms;
                self.stats.stage1_ms += s1_ms;
                self.stats.verify_ms += s0_ms + s1_ms;
            }
            Ok(res)
        } else {
            let t_v = Instant::now();
            let res = self.engine.forward_stage_cuda_internal(
                &mut self.state,
                Some(tokens),
                None,
                start_pos,
                opts,
                fwd_mode,
                tree_branch,
            )?;
            if record_decode_timing {
                let dt_ms = t_v.elapsed().as_secs_f64() * 1e3;
                self.stats.verify_ms += dt_ms;
                self.cascade.observe_verify(dt_ms, tokens.len());
            }
            Ok(res)
        }
    }

    fn rollback_target(&mut self, new_len: usize) -> Result<()> {
        let needs_rollback = new_len < self.state.seq_len;
        self.state.rollback_to(new_len)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_len)?;
            self.has_pending_pipespec = false;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.stats.stage0_net_ms += rb_ms;
            self.stats.verify_ms += rb_ms;
        }
        Ok(())
    }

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

    /// Prefills `prompt` on GPU, seeds GPU-resident drafters/lookup, and returns the first token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        if let Some(Err(ref err)) = self.dfly2_gpu {
            bail!("GPU DFly-2 initialization failed: {err:#}");
        }
        self.reset()?;
        let is_greedy = self.sampling.temperature <= 0.0;
        let opts = self.capture_opts(false, false);
        let fwd_mode = if is_greedy {
            GpuForwardMode::GpuArgmaxLast
        } else {
            GpuForwardMode::GpuLogitsLast
        };
        let chunk_size = if self.stage0_client.is_none() {
            let win = self.engine.config().sliding_window.max(1);
            if self.engine.has_hybrid_moe() {
                // Larger prefill chunks amortize DDR5 expert weight streaming across 2x more tokens
                // per read in hybrid GPU+CPU mode while keeping scratch VRAM low (default 256,
                // overridable via `SIPHON_HYBRID_PREFILL_CHUNK`).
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
        let row_dim =
            self.engine.config().dspark_target_layer_ids.len() * self.engine.config().hidden_size;
        let mut first_tok = 0u32;
        let mut chunk_start = 0usize;
        while chunk_start < prompt.len() {
            let chunk_end = (chunk_start + chunk_size).min(prompt.len());
            let chunk = &prompt[chunk_start..chunk_end];
            let res = self.forward_target_fast(chunk, chunk_start, &opts, fwd_mode, false)?;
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
                    let last_off = (chunk.len() - 1) * row_dim;
                    self.engine.gpu().stream().memcpy_dtod(
                        &self
                            .state
                            .scratch
                            .dspark_taps_gpu
                            .slice(last_off..last_off + row_dim),
                        &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                    )?;
                }
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&res.output.dflash_taps, chunk.len(), chunk_start)?;
            }
            if chunk_end == prompt.len() {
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
            chunk_start = chunk_end;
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

    /// Runs one GPU decode/verify round and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 speculative modes on CUDA GPU with GPU-resident drafters, GPU greedy argmax, and lossless rollback"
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
                GpuForwardMode::GpuArgmaxLast
            } else {
                GpuForwardMode::GpuLogitsLast
            };
            let res = self.forward_target_fast(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark_gpu
            {
                let row_dim = self.engine.config().dspark_target_layer_ids.len()
                    * self.engine.config().hidden_size;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    1,
                    start_pos,
                )?;
                self.engine.gpu().stream().memcpy_dtod(
                    &self.state.scratch.dspark_taps_gpu.slice(0..row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&res.output.dflash_taps, 1, start_pos)?;
            }
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let t_draft = Instant::now();
        let use_hybrid_adaptive = self.hybrid_adaptive_draft && self.engine.has_hybrid_moe();
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup_burst_max_draft);
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut dflash_step: Option<Dflash2DraftStep> = None;
        let mut tree_branch: Option<DSparkTreeBranch> = None;
        let mut dspark_pred_b: Option<u32> = None;
        let mut used_lookup = false;
        let mut hybrid_skipped_draft = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let lk = self
                    .lookup
                    .draft_burst_with_meta(None, tile8_cap, burst_cap);
                let ok_hybrid = !use_hybrid_adaptive
                    || (lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                        && (lk.is_exact_span || lk.matched_ngram >= 3));
                if !lk.is_empty() && ok_hybrid {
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
                } else if use_hybrid_adaptive && self.hybrid_skip_countdown > 0 {
                    // Sustained low-acceptance prose cooldown in hybrid DDR5 mode: skip DSpark
                    // drafting for a few steps to stay at full `T=1` speed, while still honoring
                    // strong `>= 3`-token PromptLookup matches!
                    self.hybrid_skip_countdown -= 1;
                    hybrid_skipped_draft = true;
                    if with_lookup
                        && initial_lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                        && (initial_lk.is_exact_span || initial_lk.matched_ngram >= 3)
                    {
                        draft_tokens = initial_lk.tokens;
                        used_lookup = true;
                    }
                } else {
                    let base_bsz = self.engine.config().dspark_block_size;
                    let tree_max_primary = if self.mode.uses_dspark_tree() {
                        tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                    } else {
                        tile8_cap
                    };
                    let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                    let want_pipespec_bonus = self.pipespec_enabled
                        && self.stage0_client.is_some()
                        && is_greedy
                        && self.verify_policy == Dsv41VerifyPolicy::Exact
                        && max_remaining > req_k + 1;
                    let draft_k = if want_pipespec_bonus {
                        (req_k + 1).min(DEFAULT_TILE8_MAX_DRAFT)
                    } else {
                        req_k
                    };
                    let dspark = self
                        .dspark_gpu
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("GPU DSpark drafter not initialized"))?;
                    dspark.set_return_stochastic_logits(
                        self.verify_policy == Dsv41VerifyPolicy::Exact,
                    );
                    let mut d_out = dspark.draft_block_gpu_with_len(
                        &self.engine,
                        anchor_tok,
                        &self.state.last_dspark_tap_gpu,
                        start_pos - 1,
                        draft_k,
                        self.sampling.temperature,
                        self.adaptive_conf_threshold,
                        &mut self.rng,
                    )?;
                    if want_pipespec_bonus {
                        dspark_pred_b = extract_high_conf_dspark_pred_b(&mut d_out, req_k);
                    }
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
                    if with_lookup {
                        let hint_used = if use_hybrid_adaptive
                            && d_out.tokens.is_empty()
                            && let Some(t1) = raw_t1
                        {
                            let hint_lk =
                                self.lookup
                                    .draft_burst_with_meta(Some(t1), tile8_cap, burst_cap);
                            if hint_lk.is_exact_span
                                && hint_lk.len() >= HYBRID_LOOKUP_MIN_LEN.min(tile8_cap)
                            {
                                draft_tokens = hint_lk.tokens;
                                used_lookup = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !hint_used {
                            let (toks, logits, lk_used) =
                                resolve_hybrid_lookup_and_neural_with_burst(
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
                        }
                    } else {
                        let take = d_out.tokens.len().min(tree_max_primary);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        if !d_out.logits.is_empty() {
                            draft_logits = Some(d_out.logits[..take].to_vec());
                        }
                    }
                    if self.mode.uses_dspark_tree()
                        && !used_lookup
                        && !draft_tokens.is_empty()
                        && (is_greedy || self.stage0_client.is_none())
                    {
                        let cheap_extra = MoeSpecConfig::from_env().miss_budget.is_some();
                        tree_branch = select_dspark_tree_branch_adaptive(
                            &d_out,
                            draft_tokens.len(),
                            cheap_extra,
                        )
                        .or_else(|| {
                            // Multi-slot Token Recycling fallback: pick the lowest-confidence slot
                            // where the zero-FLOP recycling table offers a distinct continuation.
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
                            best_rec
                                .map(|(slot, _, alt_token)| DSparkTreeBranch { slot, alt_token })
                        });
                    }
                }
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let initial_lk = if self.mode == Dsv41SpecMode::DFly2WithLookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if self.mode == Dsv41SpecMode::DFly2WithLookup
                    && should_use_lookup_direct(&initial_lk, tile8_cap)
                {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let dfly = match self.dfly2_gpu.as_mut() {
                        Some(Ok(dr)) => dr,
                        Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                        None => bail!("DFly-2 drafter not attached"),
                    };
                    let d_out = dfly.draft_block_gpu(
                        &self.engine,
                        &self.state,
                        anchor_tok,
                        start_pos,
                        self.sampling.temperature,
                        &mut self.rng,
                    )?;
                    let neural_logits_opt =
                        (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                    if self.mode == Dsv41SpecMode::DFly2WithLookup {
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
                        let take = d_out.tokens.len().min(tile8_cap);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        if !d_out.logits.is_empty() {
                            draft_logits = Some(d_out.logits[..take].to_vec());
                        }
                    }
                }
            }
            Dsv41SpecMode::DFlash2 => {
                let dflash_cap = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step =
                    bridge.propose_draft(anchor_tok, start_pos, &self.sampling, &mut self.rng)?;
                if step.draft_tokens.len() > dflash_cap {
                    step.draft_tokens.truncate(dflash_cap);
                    step.proposal_q_rows.truncate(dflash_cap);
                }
                draft_tokens.clone_from(&step.draft_tokens);
                dflash_step = Some(step);
            }
        }
        let draft_dt_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        self.stats.draft_ms += draft_dt_ms;
        if !used_lookup && self.mode.uses_dspark() {
            self.cascade.observe_draft(draft_dt_ms);
        }

        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let fwd_mode = if is_greedy {
                GpuForwardMode::GpuArgmaxLast
            } else {
                GpuForwardMode::GpuLogitsLast
            };
            let res = self.forward_target_fast(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark_gpu
            {
                let row_dim = self.engine.config().dspark_target_layer_ids.len()
                    * self.engine.config().hidden_size;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    1,
                    start_pos,
                )?;
                self.engine.gpu().stream().memcpy_dtod(
                    &self.state.scratch.dspark_taps_gpu.slice(0..row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&res.output.dflash_taps, 1, start_pos)?;
            }
            if use_hybrid_adaptive && self.mode.uses_dspark() && !hybrid_skipped_draft {
                self.hybrid_acc_ema *= 0.75;
                self.hybrid_low_streak += 1;
                if self.hybrid_low_streak >= 3 && self.hybrid_acc_ema < 0.85 {
                    self.hybrid_skip_countdown = 4;
                }
            }
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let single_pass_tree = tree_branch.filter(|_| self.stage0_client.is_none());
        let primary_k = draft_tokens.len();
        let mut verify_ids =
            Vec::with_capacity(primary_k + 1 + usize::from(single_pass_tree.is_some()));
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        if let Some(br) = single_pass_tree {
            verify_ids.push(br.alt_token);
        }
        let pipespec_pred = if self.pipespec_enabled && self.stage0_client.is_some() {
            predict_pipespec_next_tokens(
                &self.history,
                &verify_ids,
                self.mode,
                max_remaining.saturating_sub(verify_ids.len()),
                self.lookup_burst_max_draft,
                if used_lookup { None } else { dspark_pred_b },
            )
        } else {
            None
        };
        let pipespec_arg = pipespec_pred
            .as_deref()
            .map(|toks| (toks, start_pos + verify_ids.len(), true));
        let opts = self.capture_opts(true, true);
        let verify_mode = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { .. } => GpuForwardMode::GpuLogitsAll,
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    GpuForwardMode::GpuArgmaxAll
                } else {
                    GpuForwardMode::GpuLogitsAll
                }
            }
        };
        let res = self.forward_target_fast_with_tree(
            &verify_ids,
            start_pos,
            &opts,
            verify_mode,
            true,
            single_pass_tree.map(|b| b.slot),
            pipespec_arg,
        )?;

        let mut outcome: Dflash2VerifyOutcome = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { alpha, min_prob } => {
                let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                let drafts = dflash_step
                    .as_ref()
                    .map_or(draft_tokens.as_slice(), |s| s.draft_tokens.as_slice());
                verify_relaxed_acceptance(
                    verify_logits,
                    vocab,
                    drafts,
                    alpha,
                    min_prob,
                    &self.sampling,
                    &mut self.rng,
                )
            }
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    // Greedy verification uses GPU `laminar_argmax_f32` tokens directly (4–32 B DtoH)!
                    let drafts = dflash_step
                        .as_ref()
                        .map_or(draft_tokens.as_slice(), |s| s.draft_tokens.as_slice());
                    verify_dflash2_greedy(drafts, &res.argmax_tokens[..=primary_k])
                } else {
                    let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                    if let Some(ref step) = dflash_step {
                        let bridge = self.dflash2.as_ref().expect("dflash2 bridge");
                        if let Some(cand_ids) = bridge.last_cand_ids() {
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
                    }
                }
            }
        };

        let committed_primary = outcome.committed_tokens;
        let row_dim =
            self.engine.config().dspark_target_layer_ids.len() * self.engine.config().hidden_size;
        let mut committed_alt_single_pass = false;
        let mut committed_alt_remote_pp = false;

        if let Some(branch) = tree_branch {
            self.stats.tree_branches += 1;
            let hit = outcome.accepted_drafts == branch.slot
                && outcome.emitted.get(branch.slot) == Some(&branch.alt_token)
                && outcome.emitted.len() < max_remaining;
            if hit {
                if single_pass_tree.is_some() {
                    // Single-pass GPU tree hit! Zero extra target forward passes!
                    self.state.commit_alt_branch()?;
                    let bonus_alt = if let Some(verify_logits) = res.output.logits.as_ref() {
                        let alt_row =
                            &verify_logits[(primary_k + 1) * vocab..(primary_k + 2) * vocab];
                        sample_logits_host(alt_row, &self.sampling, &mut self.rng)
                    } else {
                        res.argmax_tokens[primary_k + 1]
                    };
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    committed_alt_single_pass = true;
                } else {
                    // Remote-PP fallback: commit primary DSpark taps BEFORE overwriting `dspark_taps_gpu`.
                    self.rollback_target(start_pos + committed_primary)?;
                    if self.mode.uses_dspark()
                        && let Some(ref mut dspark) = self.dspark_gpu
                    {
                        dspark.commit_accepted_gpu(
                            &self.engine,
                            &self.state.scratch.dspark_taps_gpu,
                            committed_primary,
                            start_pos,
                        )?;
                    }
                    let alt_opts = self.capture_opts(false, false);
                    let alt_res = self.forward_target_fast(
                        &[branch.alt_token],
                        start_pos + committed_primary,
                        &alt_opts,
                        GpuForwardMode::GpuArgmaxLast,
                        true,
                    )?;
                    let bonus_alt = alt_res.argmax_tokens[0];
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    committed_alt_remote_pp = true;
                }
                self.stats.tree_hits += 1;
            } else {
                self.rollback_target(start_pos + committed_primary)?;
            }
        } else {
            self.rollback_target(start_pos + committed_primary)?;
        }

        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = self.dspark_gpu
        {
            if committed_alt_single_pass {
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    committed_primary,
                    start_pos,
                )?;
                let alt_off = (primary_k + 1) * row_dim;
                self.engine.gpu().stream().memcpy_dtod(
                    &self
                        .state
                        .scratch
                        .dspark_taps_gpu
                        .slice(alt_off..alt_off + row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.last_dspark_tap_gpu,
                    1,
                    start_pos + committed_primary,
                )?;
            } else if committed_alt_remote_pp {
                self.engine.gpu().stream().memcpy_dtod(
                    &self.state.scratch.dspark_taps_gpu.slice(0..row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.last_dspark_tap_gpu,
                    1,
                    start_pos + committed_primary,
                )?;
            } else {
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    committed_primary,
                    start_pos,
                )?;
                let last_off = (committed_primary - 1) * row_dim;
                self.engine.gpu().stream().memcpy_dtod(
                    &self
                        .state
                        .scratch
                        .dspark_taps_gpu
                        .slice(last_off..last_off + row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
            }
        }
        if let Some(ref mut bridge) = self.dflash2 {
            let d = self.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = res
                .output
                .dflash_taps
                .iter()
                .map(|t| t[..committed_primary * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed_primary, start_pos)?;
            self.stats.dflash2_stats.record(&outcome);
        }

        if use_hybrid_adaptive && self.mode.uses_dspark() && !used_lookup {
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

    /// Generates `max_new_tokens` tokens on GPU following `prompt`.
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
