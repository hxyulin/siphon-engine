//! Qwen 4 MoE (`qwen4_moe`) CUDA engine adapter for `siphon serve`.

use std::time::Instant;

use siphon::{
    Checkpoint, Qwen4Config,
    memory::{DEFAULT_MARGIN, gib},
};
use siphon_cuda::{
    Gpu,
    model::Sampling as ModelSampling,
    qwen4::{
        DEFAULT_QWEN4_DFLASH2_DRAFT, DEFAULT_QWEN4_DRAFT, MAX_QWEN4_BATCH, Qwen4Abliteration,
        Qwen4Dflash2Weights, Qwen4KvMode, Qwen4Model, Qwen4Weights,
    },
};

use super::{
    Engine, Options, Sampling,
    batch::{ContinuousBatchBackend, SpecStepOutput, start_continuous_batch},
};
use crate::serve::log::log;

pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    let queue_len = options.queue;
    let options = options.clone();
    start_continuous_batch("qwen4-engine", queue_len, stop, move || load(&options))
}

#[expect(
    clippy::too_many_lines,
    reason = "loads Qwen 4 weights, optional drafter/abliteration, sizes capacity & batch slots, and warms graphs"
)]
fn load(options: &Options) -> anyhow::Result<(Qwen4Model, usize, usize)> {
    let t0 = Instant::now();
    let gpu = Gpu::new(0)?;
    let config = Qwen4Config::load(&options.model_dir)?;
    let checkpoint = Checkpoint::open(&options.model_dir)?;
    let dflash_dir = (!options.fallback)
        .then_some(options.drafter.as_deref())
        .flatten();
    // Dense FP8 quantizes weights in-place layer-by-layer during load (cutting peak VRAM by
    // ~2.8 GiB on 24 GB GPUs), uses FP8 LinearRows / native FP8 Tensor Cores, and preserves
    // DFlash 2 acceptance/PPL.
    let use_fp8 = options.fp8_weights;
    let want_mtp_non_dmtp = !options.fallback
        && dflash_dir.is_none()
        && !options.draft.eq_ignore_ascii_case("off")
        && !options.draft.eq_ignore_ascii_case("none");
    let lm_head_precision = match options.lm_head.as_deref() {
        Some(s) => match s.parse::<siphon::LmHeadFormat>()? {
            siphon::LmHeadFormat::Bf16 => siphon_cuda::qwen4::Qwen4LmHeadPrecision::Bf16,
            siphon::LmHeadFormat::Fp8 => siphon_cuda::qwen4::Qwen4LmHeadPrecision::Fp8,
            siphon::LmHeadFormat::Nvfp4 => siphon_cuda::qwen4::Qwen4LmHeadPrecision::Nvfp4,
        },
        None if use_fp8 => siphon_cuda::qwen4::Qwen4LmHeadPrecision::Fp8,
        None => siphon_cuda::qwen4::Qwen4LmHeadPrecision::Bf16,
    };
    let dense_precision = if use_fp8 {
        siphon_cuda::qwen4::Qwen4DensePrecision::Fp8All
    } else {
        siphon_cuda::qwen4::Qwen4DensePrecision::Bf16
    };
    let ops = if use_fp8
        || lm_head_precision != siphon_cuda::qwen4::Qwen4LmHeadPrecision::Bf16
        || want_mtp_non_dmtp
        || dflash_dir.is_some()
    {
        Some(siphon_cuda::ops::qwen4::Qwen4Ops::load(gpu.context())?)
    } else {
        None
    };
    let mut weights = Qwen4Weights::load_with_options(
        &checkpoint,
        &config,
        gpu.stream(),
        ops.as_ref(),
        dense_precision,
        lm_head_precision,
    )?;
    let mut dflash_weights = if let Some(dir) = dflash_dir {
        Some(Qwen4Dflash2Weights::load(dir, &config, gpu.stream())?)
    } else {
        None
    };
    let is_dmtp = dflash_weights
        .as_ref()
        .is_some_and(siphon_cuda::qwen4::Qwen4Dflash2Weights::is_dmtp);
    let want_mtp = is_dmtp || want_mtp_non_dmtp;
    let has_mtp = if want_mtp {
        weights.load_mtp(
            &checkpoint,
            &config,
            ops.as_ref().expect("ops loaded"),
            gpu.stream(),
        )?
    } else {
        false
    };
    if use_fp8 {
        let ops_ref = ops.as_ref().expect("ops loaded");
        if has_mtp {
            weights.quantize_mtp_fp8_decode(ops_ref, gpu.stream())?;
        }
        if let Some(dfw) = &mut dflash_weights {
            dfw.quantize_fp8_decode(ops_ref, gpu.stream())?;
        }
    }
    gpu.stream().synchronize()?;
    let kv_mode = match options.kv.as_str() {
        "bf16" => Qwen4KvMode::Bf16,
        "fp8-host" => Qwen4KvMode::Fp8Host,
        _ => Qwen4KvMode::Fp8,
    };
    let mem = gpu.memory()?;
    let margin = options.margin.unwrap_or(DEFAULT_MARGIN);
    let has_spec = has_mtp || dflash_weights.is_some();
    let scratch_reserve = if has_spec {
        640usize << 20
    } else {
        256usize << 20
    };
    let avail = mem.free.saturating_sub(margin + scratch_reserve);
    // Fixed per-slot state (GDN conv + default FP16 recurrent state + PLE conv) is ~31.7 MiB/slot;
    // variable per-slot QSA KV + indexer scales with `capacity`.
    let gdn_layers = config.num_linear_attention_layers();
    let fixed_per_slot = gdn_layers
        * (3 * config.linear_conv_dim() * 2 + config.linear_num_value_heads * 128 * 128 * 2)
        + 9 * config.hc_hidden_size() * 2;
    let qsa_layers = config.num_full_attention_layers();
    let qsa_bytes_per_pos = qsa_layers * kv_mode.vram_bytes_per_pos_per_layer(&config);
    let shared_bytes_per_pos =
        usize::from(has_mtp) * kv_mode.vram_bytes_per_pos_per_layer(&config) + 64;
    let requested_streams = options.streams.clamp(1, MAX_QWEN4_BATCH);
    let min_cap = options.capacity.map_or(2048, |c| c.clamp(2048, 8192));
    let mut streams = requested_streams;
    while streams > 1 {
        let need = fixed_per_slot * streams
            + (qsa_bytes_per_pos * streams + shared_bytes_per_pos) * min_cap;
        if need <= avail {
            break;
        }
        streams -= 1;
    }
    let avail_for_kv = avail.saturating_sub(fixed_per_slot * streams.saturating_sub(1));
    let bytes_per_pos = qsa_bytes_per_pos * streams + shared_bytes_per_pos;
    let max_affordable = avail_for_kv / bytes_per_pos.max(1);
    let default_cap_limit = if kv_mode == Qwen4KvMode::Fp8Host {
        524_288
    } else {
        131_072
    };
    let target_cap = options.capacity.map_or_else(
        || max_affordable.min(default_cap_limit),
        |c| c.min(max_affordable),
    );
    let capacity = target_cap.clamp(2048, config.max_position_embeddings);
    let abliteration = if let Some(path) = &options.abliterate {
        Some(Qwen4Abliteration::load(
            gpu.stream(),
            path,
            &config,
            options.abliterate_scale,
        )?)
    } else {
        None
    };
    let mut model = Qwen4Model::new_with_kv(&gpu, config, weights, capacity, kv_mode)?;
    if streams > 1 {
        model.reserve_batch(streams)?;
    }
    if let Some(dfw) = dflash_weights {
        let causal = dfw.is_causal;
        model.attach_dflash2(&gpu, dfw, causal)?;
    }
    if let Some(edit) = abliteration {
        let active = edit.active_layers;
        let sc = edit.scale;
        model.attach_abliteration(Some(edit))?;
        log!("attached Qwen4 abliteration edit ({active} layers, scale={sc:.3})");
    }
    // Warm up dense decode (and DFlash 2 or MTP draft + verify) CUDA graphs once before serving.
    let tok = model.prefill(&[1])?;
    let _ = model.step(tok)?;
    if model.has_dflash2() {
        model.reset()?;
        let tok = model.prefill(&[1, 2])?;
        let _ = model.spec_step_dflash2(tok, DEFAULT_QWEN4_DFLASH2_DRAFT, ModelSampling::GREEDY)?;
        model.warmup_dflash2_graphs(DEFAULT_QWEN4_DFLASH2_DRAFT, ModelSampling::GREEDY)?;
    } else if model.has_mtp() {
        model.reset()?;
        let tok = model.prefill(&[1, 2])?;
        let _ = model.spec_step(tok, DEFAULT_QWEN4_DRAFT, ModelSampling::GREEDY)?;
        model.warmup_mtp_graphs(DEFAULT_QWEN4_DRAFT, ModelSampling::GREEDY)?;
    }
    model.reset()?;
    let after = gpu.memory()?;
    let draft_tag = if model.has_dflash2() {
        " + DFlash2"
    } else if model.has_mtp() {
        " + MTP"
    } else {
        ""
    };
    let ablit_tag = if model.has_abliteration() {
        " + abliterate"
    } else {
        ""
    };
    log!(
        "loaded Qwen4-35B-A3B [{}]{draft_tag}{ablit_tag} (kv={}, streams={streams}) in {:.1} s: capacity {capacity} tokens, {}/{} GiB VRAM free",
        model.format_label(),
        model.kv_mode().label(),
        t0.elapsed().as_secs_f64(),
        gib(after.free),
        gib(after.total),
    );
    Ok((model, capacity, streams))
}

impl ContinuousBatchBackend for Qwen4Model {
    type Sampling = ModelSampling;

    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn max_batch(&self) -> usize {
        Qwen4Model::max_batch(self)
    }

    fn capacity(&self) -> usize {
        Qwen4Model::capacity(self)
    }

    fn has_spec(&self) -> bool {
        self.has_dflash2() || self.has_mtp()
    }

    fn make_sampling(&self, sampling: &Sampling) -> anyhow::Result<Self::Sampling> {
        ModelSampling::new(
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            sampling.seed,
        )
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> anyhow::Result<u32> {
        Qwen4Model::prefill_slot(self, slot, prompt, sampling)
    }

    fn slot_position(&self, slot: usize) -> usize {
        Qwen4Model::slot_position(self, slot)
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> anyhow::Result<SpecStepOutput> {
        let res = if self.has_dflash2() {
            let draft_k = DEFAULT_QWEN4_DFLASH2_DRAFT.min(max_remaining.saturating_sub(1));
            self.spec_step_dflash2(token, draft_k, sampling)?
        } else {
            let draft_k = DEFAULT_QWEN4_DRAFT.min(max_remaining.saturating_sub(1));
            self.spec_step(token, draft_k, sampling)?
        };
        Ok(SpecStepOutput {
            tokens: res.tokens,
            drafted: res.drafted,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        Qwen4Model::step_batch(self, slots, tokens, samplings)
    }
}
