//! Mistral 5 (`NemoChonk`) NVIDIA CUDA engine adapter for `siphon serve`.
//!
//! Plugs [`Mistral5CudaModel`] into Siphon's continuous-batching scheduler
//! ([`super::batch::start_continuous_batch_with_hook`]) with `max_batch = 1`, 3-token sequential
//! MTP + GPU GDP rollback, and a bit-exact 2-slot KV+GDP prefix cache (`after_prompt` /
//! `after_turn`) for multi-turn agentic sessions.

use anyhow::{Context as _, ensure};
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, Mistral5Config, SamplingParams, SpecStepOutput,
};
use siphon_runtime::mistral5::{
    DEFAULT_PREFILL_CHUNK, Mistral5CudaModel, Mistral5DensePrecision, Mistral5KvPrecision,
    Mistral5MoePrecision, Mistral5PrefixSnapshot, sample_logits,
};

use super::{Engine, Options, batch::start_continuous_batch_with_hook};
use crate::serve::log::log;

struct Mistral5CudaBatch {
    model: Mistral5CudaModel,
    capacity: usize,
    draft_steps: usize,
    rng: u64,
    after_prompt: Option<Mistral5PrefixSnapshot>,
    after_turn: Option<Mistral5PrefixSnapshot>,
    fed_tokens: Vec<u32>,
    track_exact: bool,
}

impl Mistral5CudaBatch {
    fn best_prefix_match(&self, prompt: &[u32]) -> Option<&Mistral5PrefixSnapshot> {
        [self.after_turn.as_ref(), self.after_prompt.as_ref()]
            .into_iter()
            .flatten()
            .filter(|snap| {
                let n = snap.tokens().len();
                n > 0 && prompt.len() > n && prompt.starts_with(snap.tokens())
            })
            .max_by_key(|snap| snap.tokens().len())
    }
}

impl BatchModel for Mistral5CudaBatch {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        "mistral5"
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

    fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> anyhow::Result<u32> {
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
    ) -> anyhow::Result<BatchPrefillResult> {
        ensure!(
            slot == 0,
            "Mistral 5 CUDA supports only slot 0 (got {slot})"
        );
        ensure!(
            media.is_empty(),
            "multimodal inputs are not supported by the mistral5 CUDA backend"
        );
        self.rng = sampling.seed;
        let use_mtp = self.has_spec();
        let temp = sampling.temperature;
        let top_p = sampling.top_p;
        let min_p = sampling.min_p;

        let mut cached_tokens = 0usize;
        let mut first_tok_opt = None;
        let matched = self.best_prefix_match(prompt).map(|s| {
            std::ptr::eq(
                s,
                self.after_turn.as_ref().map_or(std::ptr::dangling(), |x| x),
            )
        });
        if let Some(is_after_turn) = matched {
            let snap_opt = if is_after_turn {
                &self.after_turn
            } else {
                &self.after_prompt
            };
            if let Some(snap) = snap_opt.as_ref() {
                let prefix_len = snap.tokens().len();
                let suffix = &prompt[prefix_len..];
                if use_mtp {
                    if let Some(t) = self.model.restore_prefix_and_prefill_mtp(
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
                    let logits = self.model.restore_prefix_and_prefill(snap, suffix)?;
                    cached_tokens = prefix_len;
                    first_tok_opt = Some(sample_logits(logits, temp, top_p, min_p, &mut self.rng));
                }
            }
        }

        let first_token = if let Some(t) = first_tok_opt {
            t
        } else {
            self.model.reset()?;
            if use_mtp {
                self.model
                    .prefill_mtp(prompt, temp, top_p, min_p, &mut self.rng)?
            } else {
                let logits = self.model.prefill(prompt)?;
                sample_logits(logits, temp, top_p, min_p, &mut self.rng)
            }
        };

        self.fed_tokens = prompt.to_vec();
        self.track_exact = true;
        self.after_prompt = self
            .model
            .capture_prefix_snapshot(self.fed_tokens.clone())
            .ok()
            .flatten();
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
    ) -> anyhow::Result<SpecStepOutput> {
        let k = self.draft_steps.min(max_remaining.saturating_sub(1));
        let res = self.model.step_mtp(
            token,
            k,
            sampling.temperature,
            sampling.top_p,
            sampling.min_p,
            &mut self.rng,
        )?;
        if self.track_exact {
            self.fed_tokens.push(token);
            if res.tokens.len() > 1 {
                self.fed_tokens
                    .extend_from_slice(&res.tokens[..res.tokens.len() - 1]);
            }
            if self.fed_tokens.len() != self.model.position() {
                self.track_exact = false;
            }
        }
        Ok(SpecStepOutput {
            tokens: res.tokens,
            drafted: k,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        ensure!(
            slots == [0] && tokens.len() == 1 && samplings.len() == 1,
            "Mistral 5 CUDA supports only single-slot decode on slot 0"
        );
        let tok = tokens[0];
        let s = samplings[0];
        let logits = self.model.step(tok)?;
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
                .capture_prefix_snapshot(std::mem::take(&mut self.fed_tokens))
                .ok()
                .flatten();
        }
    }
}

/// Loads a Mistral 5 checkpoint on NVIDIA CUDA and spawns the serving worker thread.
pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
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

fn load(options: &Options) -> anyhow::Result<(Mistral5CudaBatch, usize, usize)> {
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

    let batch = Mistral5CudaBatch {
        model,
        capacity,
        draft_steps,
        rng: 0,
        after_prompt: None,
        after_turn: None,
        fed_tokens: Vec::new(),
        track_exact: false,
    };
    Ok((batch, capacity, 1))
}
