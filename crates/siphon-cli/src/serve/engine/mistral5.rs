//! Cross-backend Mistral 5 (`NemoChonk`) engine adapter for `siphon serve`.
//!
//! Plugs both [`siphon_runtime::mistral5::Mistral5CudaModel`] (Linux/Windows CUDA) and
//! [`siphon_runtime::metal::Mistral5MetalModel`] (macOS Metal) into Siphon's continuous-batching
//! scheduler ([`super::batch::start_continuous_batch_with_hook`]) through a single generic
//! [`Mistral5Batch`] implementation with `max_batch = 1`, 3-token sequential MTP + GDP rollback,
//! and a bit-exact 2-slot KV+GDP prefix cache (`after_prompt` / `after_turn`).

use anyhow::{Context as _, Result, ensure};
use siphon::{BatchMedia, BatchModel, BatchPrefillResult, SamplingParams, SpecStepOutput};
use siphon_runtime::host_sampling::sample_logits_sparse as sample_logits;

use super::Options;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use super::{Engine, batch::start_continuous_batch_with_hook};
use crate::serve::log::log;

/// Backend-agnostic Mistral 5 prefix snapshot exposing its covered token prefix.
pub(super) trait Mistral5Snapshot {
    fn tokens(&self) -> &[u32];
}

/// Backend-agnostic Mistral 5 runtime surface unified under [`Mistral5Batch`].
pub(super) trait Mistral5EngineModel: Send + 'static {
    type Snapshot: Mistral5Snapshot;

    fn backend_name(&self) -> &'static str;
    fn position(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn reset_state(&mut self) -> Result<()>;
    fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]>;
    fn prefill_mtp_tok(
        &mut self,
        prompt: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<u32>;
    fn step_logits(&mut self, token: u32) -> Result<&[f32]>;
    fn step_mtp_tokens(
        &mut self,
        token: u32,
        k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<Vec<u32>>;
    fn capture_snapshot(&mut self, tokens: Vec<u32>) -> Option<Self::Snapshot>;
    fn restore_and_prefill_logits(
        &mut self,
        snap: &Self::Snapshot,
        suffix: &[u32],
    ) -> Result<&[f32]>;
    fn restore_and_prefill_mtp(
        &mut self,
        snap: &Self::Snapshot,
        suffix: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<Option<u32>>;
}

/// Generic `BatchModel` adapter shared by CUDA and Metal Mistral 5 serving engines.
pub(super) struct Mistral5Batch<M: Mistral5EngineModel> {
    model: M,
    capacity: usize,
    draft_steps: usize,
    rng: u64,
    after_prompt: Option<M::Snapshot>,
    after_turn: Option<M::Snapshot>,
    fed_tokens: Vec<u32>,
    track_exact: bool,
}

impl<M: Mistral5EngineModel> Mistral5Batch<M> {
    pub(super) const fn new(model: M, capacity: usize, draft_steps: usize) -> Self {
        Self {
            model,
            capacity,
            draft_steps,
            rng: 0,
            after_prompt: None,
            after_turn: None,
            fed_tokens: Vec::new(),
            track_exact: false,
        }
    }

    fn best_prefix_match(&self, prompt: &[u32]) -> Option<bool> {
        let turn_len = self
            .after_turn
            .as_ref()
            .filter(|s| {
                let n = s.tokens().len();
                n > 0 && prompt.len() > n && prompt.starts_with(s.tokens())
            })
            .map_or(0, |s| s.tokens().len());
        let prompt_len = self
            .after_prompt
            .as_ref()
            .filter(|s| {
                let n = s.tokens().len();
                n > 0 && prompt.len() > n && prompt.starts_with(s.tokens())
            })
            .map_or(0, |s| s.tokens().len());
        if turn_len == 0 && prompt_len == 0 {
            None
        } else {
            Some(turn_len >= prompt_len)
        }
    }
}

impl<M: Mistral5EngineModel> BatchModel for Mistral5Batch<M> {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        self.model.backend_name()
    }

    fn max_batch(&self) -> usize {
        1
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.draft_steps > 0 && self.model.has_mtp()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        _key: &[u32],
        media: &[BatchMedia<'_>],
        _save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        ensure!(
            slot == 0,
            "{} supports only slot 0 (got {slot})",
            self.model.backend_name()
        );
        ensure!(
            media.is_empty(),
            "multimodal inputs are not supported by the {} backend",
            self.model.backend_name()
        );
        self.rng = sampling.seed;
        let use_mtp = self.has_spec();
        let temp = sampling.temperature;
        let top_p = sampling.top_p;
        let min_p = sampling.min_p;

        let mut cached_tokens = 0usize;
        let mut first_tok_opt = None;
        if let Some(is_after_turn) = self.best_prefix_match(prompt) {
            let snap_opt = if is_after_turn {
                &self.after_turn
            } else {
                &self.after_prompt
            };
            if let Some(snap) = snap_opt.as_ref() {
                let prefix_len = snap.tokens().len();
                let suffix = &prompt[prefix_len..];
                if use_mtp {
                    if let Some(t) = self.model.restore_and_prefill_mtp(
                        snap,
                        suffix,
                        temp,
                        top_p,
                        min_p,
                        &mut self.rng,
                    )? {
                        cached_tokens = prefix_len;
                        first_tok_opt = Some(t);
                    }
                } else {
                    let logits = self.model.restore_and_prefill_logits(snap, suffix)?;
                    cached_tokens = prefix_len;
                    first_tok_opt = Some(sample_logits(logits, temp, top_p, min_p, &mut self.rng));
                }
            }
        }

        let first_token = if let Some(t) = first_tok_opt {
            t
        } else {
            self.model.reset_state()?;
            if use_mtp {
                self.model
                    .prefill_mtp_tok(prompt, temp, top_p, min_p, &mut self.rng)?
            } else {
                let logits = self.model.prefill_logits(prompt)?;
                sample_logits(logits, temp, top_p, min_p, &mut self.rng)
            }
        };

        self.fed_tokens = prompt.to_vec();
        self.track_exact = true;
        self.after_prompt = self.model.capture_snapshot(self.fed_tokens.clone());
        self.after_turn = None;

        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds: 0.0,
            vision_cached: 0,
        })
    }

    fn slot_position(&self, slot: usize) -> usize {
        if slot == 0 { self.model.position() } else { 0 }
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        let k = self.draft_steps.min(max_remaining.saturating_sub(1));
        let tokens = self.model.step_mtp_tokens(
            token,
            k,
            sampling.temperature,
            sampling.top_p,
            sampling.min_p,
            &mut self.rng,
        )?;
        if self.track_exact {
            self.fed_tokens.push(token);
            if tokens.len() > 1 {
                self.fed_tokens
                    .extend_from_slice(&tokens[..tokens.len() - 1]);
            }
            if self.fed_tokens.len() != self.model.position() {
                self.track_exact = false;
            }
        }
        Ok(SpecStepOutput { tokens, drafted: k })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        ensure!(
            slots == [0] && tokens.len() == 1 && samplings.len() == 1,
            "{} supports only single-slot decode on slot 0",
            self.model.backend_name()
        );
        let tok = tokens[0];
        let s = samplings[0];
        let logits = self.model.step_logits(tok)?;
        let next = sample_logits(logits, s.temperature, s.top_p, s.min_p, &mut self.rng);
        if self.track_exact {
            self.fed_tokens.push(tok);
            if self.fed_tokens.len() != self.model.position() {
                self.track_exact = false;
            }
        }
        Ok(vec![next])
    }

    fn release_slot(&mut self, slot: usize) {
        if slot == 0 && self.track_exact && self.fed_tokens.len() == self.model.position() {
            self.after_turn = self
                .model
                .capture_snapshot(std::mem::take(&mut self.fed_tokens));
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda_impl {
    use siphon::Mistral5Config;
    use siphon_runtime::mistral5::{
        DEFAULT_PREFILL_CHUNK, Mistral5CudaModel, Mistral5DensePrecision, Mistral5KvPrecision,
        Mistral5MoePrecision, Mistral5PrefixSnapshot,
    };

    use super::*;

    impl Mistral5Snapshot for Mistral5PrefixSnapshot {
        fn tokens(&self) -> &[u32] {
            Self::tokens(self)
        }
    }

    impl Mistral5EngineModel for Mistral5CudaModel {
        type Snapshot = Mistral5PrefixSnapshot;

        fn backend_name(&self) -> &'static str {
            "mistral5"
        }

        fn position(&self) -> usize {
            Self::position(self)
        }

        fn has_mtp(&self) -> bool {
            Self::has_mtp(self)
        }

        fn reset_state(&mut self) -> Result<()> {
            self.reset()
        }

        fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]> {
            self.prefill(prompt)
        }

        fn prefill_mtp_tok(
            &mut self,
            prompt: &[u32],
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<u32> {
            self.prefill_mtp(prompt, temp, top_p, min_p, rng)
        }

        fn step_logits(&mut self, token: u32) -> Result<&[f32]> {
            self.step(token)
        }

        fn step_mtp_tokens(
            &mut self,
            token: u32,
            k: usize,
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<Vec<u32>> {
            Ok(self.step_mtp(token, k, temp, top_p, min_p, rng)?.tokens)
        }

        fn capture_snapshot(&mut self, tokens: Vec<u32>) -> Option<Self::Snapshot> {
            self.capture_prefix_snapshot(tokens).ok().flatten()
        }

        fn restore_and_prefill_logits(
            &mut self,
            snap: &Self::Snapshot,
            suffix: &[u32],
        ) -> Result<&[f32]> {
            self.restore_prefix_and_prefill(snap, suffix)
        }

        fn restore_and_prefill_mtp(
            &mut self,
            snap: &Self::Snapshot,
            suffix: &[u32],
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<Option<u32>> {
            self.restore_prefix_and_prefill_mtp(snap, suffix, temp, top_p, min_p, rng)
        }
    }

    /// Loads a Mistral 5 checkpoint on NVIDIA CUDA and spawns the serving worker thread.
    pub(in crate::serve::engine) fn start(options: &Options, stop: Vec<u32>) -> Result<Engine> {
        ensure!(
            Mistral5Config::is_mistral5_dir(&options.model_dir),
            "Mistral 5 CUDA engine requires a `params.json` with `hybrid_layer_pattern`"
        );
        let queue_len = options.queue.max(1);
        let greedy = options.greedy;
        let options = options.clone();

        start_continuous_batch_with_hook(
            "siphon-mistral5-cuda",
            queue_len,
            greedy,
            stop,
            None,
            move || load(&options),
            |_, _| {},
        )
    }

    fn load(options: &Options) -> Result<(Mistral5Batch<Mistral5CudaModel>, usize, usize)> {
        let capacity = options.capacity.unwrap_or(65_536).max(1024);
        let default_chunk = if capacity >= 131_072 {
            64
        } else {
            DEFAULT_PREFILL_CHUNK
        };
        let max_chunk = options.prefill_chunk.unwrap_or(default_chunk).clamp(1, 512);
        let quant_manifest =
            siphon_runtime::absvq::SiphonQuantManifest::load_optional(&options.model_dir)?;
        let precision = if options.int8_weights {
            Mistral5DensePrecision::Int8
        } else if options.fp8_weights || options.auto_weights {
            Mistral5DensePrecision::Mxfp8
        } else {
            Mistral5DensePrecision::Bf16
        };
        let kv_precision = if options.kv == "nvfp4-host" {
            Mistral5KvPrecision::Nvfp4Host
        } else if options.kv == "nvfp4" {
            Mistral5KvPrecision::Nvfp4
        } else if options.kv == "bf16" {
            Mistral5KvPrecision::Bf16
        } else {
            quant_manifest
                .as_ref()
                .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
        };
        let moe_precision = Mistral5MoePrecision::from_cli_str(&options.experts);
        let model = Mistral5CudaModel::load_with_options(
            options.gpu_index,
            &options.model_dir,
            capacity,
            max_chunk,
            precision,
            kv_precision,
            moe_precision,
        )
        .context("loading Mistral 5 CUDA model")?;
        let use_mtp = model.has_mtp()
            && !options.draft.eq_ignore_ascii_case("off")
            && !options.draft.eq_ignore_ascii_case("none");
        let draft_steps = if use_mtp { model.mtp_depth() } else { 0 };
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        log!(
            "Mistral 5 CUDA engine ready: {} | dense={:?} | kv={:?} | moe={:?} | mtp_depth={} | weights={gib:.2} GiB | context={capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            draft_steps,
        );

        Ok((
            Mistral5Batch::new(model, capacity, draft_steps),
            capacity,
            1,
        ))
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) use cuda_impl::start;

#[cfg(target_os = "macos")]
mod metal_impl {
    use siphon_runtime::metal::{
        Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MetalModel, Mistral5MoePrecision,
        Mistral5PrefixSnapshot, mistral5::DEFAULT_PREFILL_CHUNK,
    };

    use super::*;

    impl Mistral5Snapshot for Mistral5PrefixSnapshot {
        fn tokens(&self) -> &[u32] {
            Self::tokens(self)
        }
    }

    impl Mistral5EngineModel for Mistral5MetalModel {
        type Snapshot = Mistral5PrefixSnapshot;

        fn backend_name(&self) -> &'static str {
            "mistral5-metal"
        }

        fn position(&self) -> usize {
            Self::position(self)
        }

        fn has_mtp(&self) -> bool {
            Self::has_mtp(self)
        }

        fn reset_state(&mut self) -> Result<()> {
            self.reset();
            Ok(())
        }

        fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]> {
            self.prefill(prompt)
        }

        fn prefill_mtp_tok(
            &mut self,
            prompt: &[u32],
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<u32> {
            self.prefill_mtp(prompt, temp, top_p, min_p, rng)
        }

        fn step_logits(&mut self, token: u32) -> Result<&[f32]> {
            self.step(token)
        }

        fn step_mtp_tokens(
            &mut self,
            token: u32,
            k: usize,
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<Vec<u32>> {
            Ok(self.step_mtp(token, k, temp, top_p, min_p, rng)?.tokens)
        }

        fn capture_snapshot(&mut self, tokens: Vec<u32>) -> Option<Self::Snapshot> {
            self.capture_prefix_snapshot(tokens)
        }

        fn restore_and_prefill_logits(
            &mut self,
            snap: &Self::Snapshot,
            suffix: &[u32],
        ) -> Result<&[f32]> {
            self.restore_prefix_and_prefill(snap, suffix)
        }

        fn restore_and_prefill_mtp(
            &mut self,
            snap: &Self::Snapshot,
            suffix: &[u32],
            temp: f32,
            top_p: f32,
            min_p: f32,
            rng: &mut u64,
        ) -> Result<Option<u32>> {
            self.restore_prefix_and_prefill_mtp(snap, suffix, temp, top_p, min_p, rng)
        }
    }

    pub(in crate::serve::engine) fn load_metal(
        options: &Options,
    ) -> Result<(Mistral5Batch<Mistral5MetalModel>, usize, usize)> {
        let capacity = options.capacity.unwrap_or(32_768).max(1024);
        let max_chunk = options
            .prefill_chunk
            .unwrap_or(DEFAULT_PREFILL_CHUNK)
            .clamp(1, 256);
        let precision = if options.int8_weights {
            Mistral5DensePrecision::Int8
        } else if options.fp8_weights || options.auto_weights {
            Mistral5DensePrecision::Mxfp8
        } else {
            Mistral5DensePrecision::Bf16
        };
        let quant_manifest =
            siphon_runtime::absvq::SiphonQuantManifest::load_optional(&options.model_dir)?;
        let kv_precision = if options.kv == "nvfp4" {
            Mistral5KvPrecision::Nvfp4
        } else if options.kv == "bf16" {
            Mistral5KvPrecision::Bf16
        } else {
            quant_manifest
                .as_ref()
                .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
        };
        let moe_precision = Mistral5MoePrecision::from_cli_str(&options.experts);
        let model = Mistral5MetalModel::load_with_options(
            &options.model_dir,
            capacity,
            max_chunk,
            precision,
            kv_precision,
            moe_precision,
        )
        .context("loading Mistral 5 Metal model")?;
        let use_mtp = model.has_mtp() && !options.draft.eq_ignore_ascii_case("off");
        let draft_steps = if use_mtp { model.mtp_depth() } else { 0 };
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        log!(
            "Metal engine ready: {} | dense={:?} | kv={:?} | moe={:?} | mtp_depth={} | weights={gib:.2} GiB | context={capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            draft_steps,
        );
        Ok((
            Mistral5Batch::new(model, capacity, draft_steps),
            capacity,
            1,
        ))
    }
}

#[cfg(target_os = "macos")]
pub(super) use metal_impl::load_metal;
