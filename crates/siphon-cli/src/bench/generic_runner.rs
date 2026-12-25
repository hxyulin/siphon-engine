//! Generic decoder benchmark runners (single-device, pipeline-parallel, tensor-parallel,
//! batched decode, speculative decode, parity, and teacher-forcing PPL).

use std::time::Instant;

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
use anyhow::bail;
use anyhow::{Context as _, Result, ensure};
use siphon::{BatchModel, DecoderArchSpec, SamplingParams};
use siphon_runtime::{
    decoder_engine::{DecoderBackend, GenericDecoderEngine},
    host_sampling::sample_logits_host,
};

use crate::serve::chat::Vocab;

use super::{
    Args,
    common::{resolve_generic_load_opts, resolve_generic_prompt},
    parity::{run_batch_parity_check, run_spec_parity_check},
    ppl_eval::run_generic_ppl_eval,
};

/// Builds a multi-device or multi-machine [`siphon_runtime::PipelineDecoderEngine`] and runs the
/// standard generic decoder benchmark / parity / PPL suite on it.
pub(super) fn run_generic_pipeline_bench(args: &Args, backend: siphon::BackendKind) -> Result<()> {
    use crate::serve::engine::registry::{PipelineLoadConfig, load_generic_pipeline};

    let spec = DecoderArchSpec::from_hf_config_json(&args.model_dir)
        .with_context(|| format!("loading model config from {}", args.model_dir.display()))?;
    let max_batch_limit = match backend {
        siphon::BackendKind::Cuda | siphon::BackendKind::Rocm | siphon::BackendKind::Cpu => 16,
        siphon::BackendKind::Metal | siphon::BackendKind::Vulkan => 8,
    };
    let load_opts = resolve_generic_load_opts(args, &spec, max_batch_limit);
    let local_layers = args
        .layers
        .as_deref()
        .map(crate::worker::parse_layer_range)
        .transpose()?;
    let layer_split = args.parsed_layer_split()?;
    let cpu_ram_bytes = args.parsed_cpu_ram_bytes()?;
    let peer_specs = crate::plan::placement::parse_peer_hardware_specs(&args.peer_specs)?;
    let mut model = load_generic_pipeline(&PipelineLoadConfig {
        model_dir: &args.model_dir,
        spec: &spec,
        backend,
        devices: &args.devices,
        default_device: load_opts.device_ordinal,
        pp_peers: &args.pp_peers,
        pp_transport: args.pp_transport_mode(),
        wire_fmt: args.pp_wire_format(),
        layer_split: &layer_split,
        local_layers,
        capacity: load_opts.capacity,
        max_batch: load_opts.max_batch,
        kv_mode: load_opts.kv_mode,
        cpu_ram_bytes,
        peer_specs: &peer_specs,
    })?;
    run_generic_decoder_bench(args, &mut model)
}

/// Builds a same-node multi-GPU CUDA Tensor-Parallel [`GenericTpCudaDecoderModel`] and runs the
/// standard generic decoder benchmark / parity / PPL suite on it.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) fn run_generic_tp_cuda_bench(args: &Args) -> Result<()> {
    use siphon_runtime::decoder_engine::GenericTpCudaDecoderModel;

    let spec = DecoderArchSpec::from_hf_config_json(&args.model_dir)
        .with_context(|| format!("loading model config from {}", args.model_dir.display()))?;
    ensure!(
        spec.is_generic_decoder_supported(),
        "CUDA tensor parallelism currently supports generic decoder checkpoints ({}); got `{}`",
        crate::serve::engine::ModelRegistry::supported_dense_arches().join(", "),
        spec.arch_name
    );
    let load_opts = resolve_generic_load_opts(args, &spec, 16);
    let mut model =
        GenericTpCudaDecoderModel::load_with_options(&args.model_dir, &args.devices, load_opts)?;
    run_generic_decoder_bench(args, &mut model)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(super) fn run_generic_tp_cuda_bench(_args: &Args) -> Result<()> {
    bail!("CUDA tensor parallelism (--parallel tp) requires Linux or Windows with NVIDIA GPUs")
}

/// Shared benchmark, batch-parity, `DFlash-2` parity, and teacher-forcing PPL runner for any
/// dense decoder checkpoint executed through [`GenericDecoderEngine<B>`] (Metal, CUDA, Vulkan,
/// or CPU).
pub(super) fn run_generic_decoder_bench<B: DecoderBackend>(
    args: &Args,
    model: &mut GenericDecoderEngine<B>,
) -> Result<()> {
    let spec = model.arch_spec().clone();
    let (vocab, prompt_ids, stop_ids) = resolve_generic_prompt(args)?;
    ensure!(!prompt_ids.is_empty(), "prompt cannot be empty");

    let batch = if args.check_batch_parity {
        args.batch.clamp(2, model.max_batch())
    } else {
        args.batch.clamp(1, model.max_batch())
    };
    let header = format!(
        "generic `{}` | hidden {} | layers {} | vocab {}",
        spec.arch_name,
        spec.hidden,
        spec.layers.len(),
        spec.vocab,
    );
    let capacity = model.capacity();
    run_decoder_bench_core(
        args,
        &header,
        vocab.as_ref(),
        &prompt_ids,
        &stop_ids,
        capacity,
        batch,
        model,
    )
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete backend-agnostic dense decoder benchmark, batch parity, DFlash-2 parity, and PPL runner"
)]
fn run_decoder_bench_core<B: DecoderBackend>(
    args: &Args,
    model_header: &str,
    vocab: Option<&Vocab>,
    prompt_ids: &[u32],
    stop_ids: &[u32],
    capacity: usize,
    batch: usize,
    model: &mut GenericDecoderEngine<B>,
) -> Result<()> {
    let has_spec = model.has_dflash() || model.has_dfly2();
    let dflash_desc = if batch > 1 && !has_spec {
        "off (batch)"
    } else if model.has_dfly2() {
        "DFly2.1"
    } else if model.has_dflash() {
        args.dflash
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("on")
    } else {
        "off"
    };
    println!("Model: {model_header}");
    println!(
        "Device: {} | KV: {:?} | DFlash-2: {} | Batch: {} | Weights: {:.2} GiB | Prompt: {} tok | Steps: {} | Capacity: {}",
        model.device_name(),
        model.kv_mode(),
        dflash_desc,
        model.max_batch(),
        model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        prompt_ids.len(),
        args.steps,
        capacity,
    );

    let sampling = SamplingParams {
        temperature: args.temp,
        top_p: args.top_p,
        min_p: args.min_p,
        top_k: args.top_k,
        seed: args.seed,
    };
    let greedy_sampling = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        seed: args.seed,
    };

    if args.check_batch_parity || batch > 1 {
        let b = batch.max(2);
        let steps = args.steps.max(1);
        let slots: Vec<usize> = (0..b).collect();
        let samplings = vec![
            if args.temp > 0.0 {
                sampling
            } else {
                greedy_sampling
            };
            b
        ];

        if args.check_batch_parity {
            run_batch_parity_check(model, prompt_ids, b, steps, greedy_sampling)?;
            if args.batch <= 1 {
                return Ok(());
            }
        }

        let t_pre = Instant::now();
        let mut cur_toks = Vec::with_capacity(b);
        for (s, &samp) in samplings.iter().enumerate() {
            let first = model.prefill_slot(s, prompt_ids, samp)?;
            cur_toks.push(first);
        }
        let pre_s = t_pre.elapsed().as_secs_f64();

        let mut slot0_toks = Vec::with_capacity(steps);
        slot0_toks.push(cur_toks[0]);
        let t_dec = Instant::now();
        for _ in 1..steps {
            cur_toks = model.step_batch(&slots, &cur_toks, &samplings)?;
            slot0_toks.push(cur_toks[0]);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        for s in 0..b {
            model.release_slot(s);
        }
        let total_gen = b * steps.saturating_sub(1);
        let agg_tps = total_gen as f64 / dec_s.max(1e-9);
        println!(
            "Prefill (B={b} x {} tok): {:.3}s ({:.1} tok/s agg)",
            prompt_ids.len(),
            pre_s,
            (b * prompt_ids.len()) as f64 / pre_s.max(1e-9),
        );
        println!(
            "Decode (batched B={b}): {total_gen} tok ({} steps/stream) in {dec_s:.3}s | {:.2} tok/s agg ({:.2} tok/s/stream, {:.2} ms/step)",
            steps.saturating_sub(1),
            agg_tps,
            agg_tps / b as f64,
            dec_s * 1000.0 / steps.saturating_sub(1).max(1) as f64,
        );
        if let Some(v) = vocab {
            println!("--- Slot 0 Output ---\n{}", v.decode(&slot0_toks));
        }
        return Ok(());
    }

    if args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some() {
        return run_generic_ppl_eval(prompt_ids, model);
    }

    if args.check_parity && (model.has_dflash() || model.has_dfly2()) {
        run_spec_parity_check(args, vocab, prompt_ids, greedy_sampling, model)?;
    }

    let mut rng = args.seed;
    let t_pre = Instant::now();
    let first_logits = model.prefill(prompt_ids)?;
    let pre_dt = t_pre.elapsed().as_secs_f64();
    let mut generated = Vec::with_capacity(args.steps);
    let mut cur = sample_logits_host(&first_logits, &sampling, &mut rng);
    generated.push(cur);

    let t_dec = Instant::now();
    let (mut total_acc, mut total_prop, mut rounds) = (0usize, 0usize, 0usize);
    if model.has_dfly2() {
        while generated.len() < args.steps && !stop_ids.contains(&cur) {
            let (res, _draft) = model.step_dfly2(cur, &sampling, &mut rng)?;
            rounds += 1;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            for &t in &res.emitted {
                cur = t;
                if generated.len() < args.steps {
                    generated.push(t);
                }
                if stop_ids.contains(&t) {
                    break;
                }
            }
        }
    } else if model.has_dflash() {
        while generated.len() < args.steps && !stop_ids.contains(&cur) {
            let res = model.step_dflash2(cur, &sampling, &mut rng)?;
            rounds += 1;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            for &t in &res.emitted {
                cur = t;
                if generated.len() < args.steps {
                    generated.push(t);
                }
                if stop_ids.contains(&t) {
                    break;
                }
            }
        }
    } else {
        while generated.len() < args.steps && !stop_ids.contains(&cur) {
            cur = if sampling.temperature <= 0.0 {
                model.step_greedy(cur)?
            } else {
                let logits = model.step(cur)?;
                sample_logits_host(&logits, &sampling, &mut rng)
            };
            generated.push(cur);
        }
    }
    let dec_dt = t_dec.elapsed().as_secs_f64();
    let dec_toks = generated.len().saturating_sub(1);
    println!(
        "Prefill: {} tok in {:.3}s ({:.1} tok/s)",
        prompt_ids.len(),
        pre_dt,
        prompt_ids.len() as f64 / pre_dt.max(1e-9),
    );
    if model.has_dfly2() {
        println!(
            "Decode (DFly2.1): {} tok in {:.3}s ({:.2} tok/s) | rounds={} | accept={}/{} ({:.2} tok/round)",
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            rounds,
            total_acc,
            total_prop,
            dec_toks as f64 / rounds.max(1) as f64,
        );
    } else if model.has_dflash() {
        println!(
            "Decode (DFlash-2): {} tok in {:.3}s ({:.2} tok/s) | rounds={} | accept={}/{} ({:.2} tok/round)",
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            rounds,
            total_acc,
            total_prop,
            dec_toks as f64 / rounds.max(1) as f64,
        );
    } else {
        println!(
            "Decode (plain): {} tok in {:.3}s ({:.2} tok/s)",
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
        );
    }
    if args.profile {
        let w_gb = model.total_weight_bytes() as f64 / 1e9;
        let pre_ms_tok = (pre_dt * 1e3) / prompt_ids.len().max(1) as f64;
        let dec_ms_tok = (dec_dt * 1e3) / dec_toks.max(1) as f64;
        let steps_or_rounds = if model.has_dflash() || model.has_dfly2() {
            rounds.max(1)
        } else {
            dec_toks.max(1)
        };
        let eff_bw_gbs = (w_gb * steps_or_rounds as f64) / dec_dt.max(1e-9);
        if model.has_dflash() || model.has_dfly2() {
            let ms_round = (dec_dt * 1e3) / rounds.max(1) as f64;
            let acc_pct = 100.0 * total_acc as f64 / total_prop.max(1) as f64;
            println!(
                "Profile: prefill={pre_ms_tok:.2} ms/tok | decode={dec_ms_tok:.2} ms/tok ({ms_round:.2} ms/round) | accept={acc_pct:.1}% | eff_bw={eff_bw_gbs:.1} GB/s ({w_gb:.2} GB/round)"
            );
        } else {
            println!(
                "Profile: prefill={pre_ms_tok:.2} ms/tok | decode={dec_ms_tok:.2} ms/tok | eff_bw={eff_bw_gbs:.1} GB/s ({w_gb:.2} GB/step)"
            );
        }
    }
    if let Some(v) = vocab {
        println!("--- Output ---\n{}\n--------------", v.decode(&generated));
    }
    Ok(())
}
