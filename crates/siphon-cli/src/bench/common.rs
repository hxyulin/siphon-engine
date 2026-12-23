//! Backend-agnostic benchmark helpers shared across macOS Metal and NVIDIA CUDA runners
//! (token-file parsing, exact FP64 teacher-forcing PPL/KL evaluation, Mistral 5 & Muse Glimmer
//! generic benchmark loops).

use std::{
    fs::{self, File},
    io::{BufRead as _, BufReader, BufWriter, Read as _, Write as _},
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use siphon::{
    BatchModel, DecoderArchSpec, DecoderKvMode, Mistral5Config, SamplingParams, TekkenTokenizer,
    tekken::EOS_ID,
};
use siphon_runtime::{
    decoder_engine::{DecoderBackend, DecoderLoadOptions, GenericDecoderEngine},
    host_sampling::{sample_logits_host, sample_logits_sparse},
    mistral5_engine::{Mistral5Backend, Mistral5Engine},
};

use crate::serve::chat::{Ending, Vocab};

use super::Args;

/// Parses a file containing prompt token IDs as a JSON array (`[1, 2, 3]`) or
/// whitespace/comma-separated integers.
pub(super) fn parse_tokens_file(path: &Path) -> Result<Vec<u32>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<u32>>(trimmed)
            .with_context(|| format!("parsing JSON token array from {}", path.display()))
    } else {
        trimmed
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                p.parse::<u32>()
                    .with_context(|| format!("parsing token {p:?} from {}", path.display()))
            })
            .collect()
    }
}

/// Statistics for one Mistral 5 single-prompt benchmark run.
pub(super) struct RunStats {
    pub tokens: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub stop_reason: &'static str,
    pub mtp_rounds: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
}

/// Result of one Mistral 5 MTP speculative step for [`Mistral5BenchModel`].
pub(super) struct MtpBenchStep {
    pub tokens: Vec<u32>,
    pub drafted: usize,
    pub accepted: usize,
}

/// Backend-agnostic interface over `Mistral5MetalModel` and `Mistral5CudaModel` for `siphon bench`.
pub(super) trait Mistral5BenchModel {
    fn reset_state(&mut self) -> Result<()>;
    fn has_mtp(&self) -> bool;
    fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]>;
    fn step_logits(&mut self, token: u32) -> Result<&[f32]>;
    fn prefill_mtp_tok(
        &mut self,
        prompt: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<u32>;
    fn step_mtp_bench(
        &mut self,
        token: u32,
        k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<MtpBenchStep>;
}

impl<B: Mistral5Backend> Mistral5BenchModel for Mistral5Engine<B> {
    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }

    fn has_mtp(&self) -> bool {
        Self::has_mtp(self)
    }

    fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]> {
        self.prefill(prompt)
    }

    fn step_logits(&mut self, token: u32) -> Result<&[f32]> {
        self.step(token)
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

    fn step_mtp_bench(
        &mut self,
        token: u32,
        k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<MtpBenchStep> {
        let r = self.step_mtp(token, k, temp, top_p, min_p, rng)?;
        Ok(MtpBenchStep {
            tokens: r.tokens,
            drafted: r.drafted,
            accepted: r.accepted,
        })
    }
}

/// Runs one timed Mistral 5 prefill + decode (plain or MTP) pass on any [`Mistral5BenchModel`].
#[expect(clippy::too_many_arguments, reason = "benchmark runner parameters")]
pub(super) fn run_mistral5_one<M: Mistral5BenchModel>(
    model: &mut M,
    prompt_ids: &[u32],
    steps: usize,
    temp: f32,
    top_p: f32,
    min_p: f32,
    mut rng: u64,
    mtp_draft_steps: usize,
) -> Result<RunStats> {
    model.reset_state()?;
    let use_mtp = mtp_draft_steps > 0 && model.has_mtp();
    let t_pre = Instant::now();
    let mut next_tok = if use_mtp {
        model.prefill_mtp_tok(prompt_ids, temp, top_p, min_p, &mut rng)?
    } else {
        let first_logits = model.prefill_logits(prompt_ids)?;
        sample_logits_sparse(first_logits, temp, top_p, min_p, &mut rng)
    };
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(steps);
    generated.push(next_tok);
    let mut stop_reason = "length";
    if next_tok == EOS_ID || steps <= 1 {
        return Ok(RunStats {
            tokens: generated,
            prefill_ms,
            decode_ms: 0.0,
            stop_reason: if next_tok == EOS_ID { "eos" } else { "length" },
            mtp_rounds: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
        });
    }

    let mut mtp_rounds = 0usize;
    let mut mtp_drafted = 0usize;
    let mut mtp_accepted = 0usize;
    let t_dec = Instant::now();
    if use_mtp {
        while generated.len() < steps {
            let remaining = steps - generated.len();
            let k = mtp_draft_steps.min(remaining.saturating_sub(1));
            let res = model.step_mtp_bench(next_tok, k, temp, top_p, min_p, &mut rng)?;
            mtp_rounds += 1;
            mtp_drafted += res.drafted;
            mtp_accepted += res.accepted;
            let mut hit_eos = false;
            for tok in res.tokens {
                generated.push(tok);
                next_tok = tok;
                if tok == EOS_ID {
                    stop_reason = "eos";
                    hit_eos = true;
                    break;
                }
                if generated.len() >= steps {
                    break;
                }
            }
            if hit_eos {
                break;
            }
        }
    } else {
        for _ in 1..steps {
            let logits = model.step_logits(next_tok)?;
            next_tok = sample_logits_sparse(logits, temp, top_p, min_p, &mut rng);
            generated.push(next_tok);
            if next_tok == EOS_ID {
                stop_reason = "eos";
                break;
            }
        }
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    Ok(RunStats {
        tokens: generated,
        prefill_ms,
        decode_ms,
        stop_reason,
        mtp_rounds,
        mtp_drafted,
        mtp_accepted,
    })
}

/// Runs exact full-vocabulary FP64 teacher-forcing PPL, entropy, and optional KL/Top-1/Top-5
/// evaluation against a saved reference log-probability file.
#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "exact full-vocabulary FP64 teacher-forcing PPL and KL evaluation shared across backends"
)]
pub(super) fn run_mistral5_eval_ppl<M: Mistral5BenchModel>(
    model: &mut M,
    tokens: &[u32],
    save_ref: Option<&Path>,
    compare_ref: Option<&Path>,
) -> Result<()> {
    if tokens.len() < 2 {
        bail!("--eval-ppl requires at least 2 prompt tokens");
    }
    model.reset_state()?;
    let mut writer = match save_ref {
        Some(p) => Some(BufWriter::new(
            File::create(p).with_context(|| format!("creating {}", p.display()))?,
        )),
        None => None,
    };
    let mut reader = match compare_ref {
        Some(p) => Some(BufReader::new(
            File::open(p).with_context(|| format!("opening {}", p.display()))?,
        )),
        None => None,
    };

    let n_pos = tokens.len() - 1;
    let t0 = Instant::now();
    let mut nll_sum = 0.0f64;
    let mut ent_sum = 0.0f64;
    let mut ref_nll_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut top1_ok = 0usize;
    let mut top5_ok = 0usize;
    let mut lp_buf: Vec<f32> = Vec::new();
    let mut ref_raw: Vec<u8> = Vec::new();

    for i in 0..n_pos {
        let logits = if i == 0 {
            model.prefill_logits(&tokens[..1])?
        } else {
            model.step_logits(tokens[i])?
        };
        let v_len = logits.len();
        if lp_buf.len() != v_len {
            lp_buf.resize(v_len, 0.0);
            ref_raw.resize(v_len * 4, 0);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f64;
        for &l in logits {
            sum_exp += f64::from(l - max_l).exp();
        }
        let lse = f64::from(max_l) + sum_exp.ln();

        let mut ent = 0.0f64;
        let mut best_q_idx = 0usize;
        let mut best_q_val = f32::NEG_INFINITY;
        for (v, &l) in logits.iter().enumerate() {
            let lp = f64::from(l) - lse;
            let lp32 = lp as f32;
            lp_buf[v] = lp32;
            ent -= lp.exp() * lp;
            if lp32 > best_q_val {
                best_q_val = lp32;
                best_q_idx = v;
            }
        }
        let target = tokens[i + 1] as usize;
        nll_sum += -f64::from(lp_buf[target]);
        ent_sum += ent;

        if let Some(w) = writer.as_mut() {
            for &lp32 in &lp_buf {
                w.write_all(&lp32.to_le_bytes())?;
            }
        }
        if let Some(r) = reader.as_mut() {
            r.read_exact(&mut ref_raw)?;
            let mut kl = 0.0f64;
            let mut top5: [(f32, usize); 5] = [(f32::NEG_INFINITY, 0); 5];
            for (v, &chunk) in ref_raw.as_chunks::<4>().0.iter().enumerate() {
                let r_lp = f32::from_le_bytes(chunk);
                let r_lp64 = f64::from(r_lp);
                let q_lp64 = f64::from(lp_buf[v]);
                kl += r_lp64.exp() * (r_lp64 - q_lp64);
                if r_lp > top5[4].0 {
                    top5[4] = (r_lp, v);
                    let mut k = 4;
                    while k > 0 && top5[k].0 > top5[k - 1].0 {
                        top5.swap(k, k - 1);
                        k -= 1;
                    }
                }
                if v == target {
                    ref_nll_sum += -r_lp64;
                }
            }
            let kl = kl.max(0.0);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if best_q_idx == top5[0].1 {
                top1_ok += 1;
            }
            if top5.iter().any(|&(_, idx)| idx == best_q_idx) {
                top5_ok += 1;
            }
        }
    }
    if let Some(mut w) = writer {
        w.flush()?;
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let mean_nll = nll_sum / n_pos as f64;
    let ppl = mean_nll.exp();
    let mean_ent = ent_sum / n_pos as f64;
    println!(
        "EvalPPL: {n_pos} positions in {:.2}s ({:.1} tok/s) | NLL={mean_nll:.5} | PPL={ppl:.4} | Entropy={mean_ent:.4}",
        elapsed,
        n_pos as f64 / elapsed
    );
    if compare_ref.is_some() {
        let ref_ppl = (ref_nll_sum / n_pos as f64).exp();
        let mean_kl = kl_sum / n_pos as f64;
        let top1_pct = 100.0 * top1_ok as f64 / n_pos as f64;
        let top5_pct = 100.0 * top5_ok as f64 / n_pos as f64;
        println!(
            "EvalKL:  MeanKL={mean_kl:.6} | MaxKL={kl_max:.4} | Top1={top1_pct:.2}% ({top1_ok}/{n_pos}) | Top5={top5_pct:.2}% | RefPPL={ref_ppl:.4} | dPPL={:+.4} ({:+.2}%)",
            ppl - ref_ppl,
            100.0 * (ppl - ref_ppl) / ref_ppl
        );
    }
    Ok(())
}

/// Resolves `--tokens-file`, `--tokens`, or `--prompt` into prompt token IDs and stop IDs
/// through Siphon's architecture-agnostic [`Vocab`] chat renderer.
pub(super) fn resolve_generic_prompt(args: &Args) -> Result<(Option<Vocab>, Vec<u32>, Vec<u32>)> {
    let vocab = Vocab::load(&args.model_dir).ok();
    let prompt_ids: Vec<u32> = if let Some(ref path) = args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(ref s) = args.tokens {
        s.split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()?
    } else if let Some(ref v) = vocab {
        let user = args
            .prompt
            .as_deref()
            .unwrap_or("What is 2 + 2? Answer concisely.");
        let mut msgs = Vec::new();
        if let Some(sys) = args.system.as_deref() {
            msgs.push(serde_json::json!({"role": "system", "content": sys}));
        }
        msgs.push(serde_json::json!({"role": "user", "content": user}));
        let (effort, ending) = match args.reasoning_effort.as_str() {
            "none" => (0.0, Ending::Answer),
            "low" => (0.2, Ending::Generate),
            "medium" => (0.7, Ending::Generate),
            "xhigh" | "max" => (0.99, Ending::Generate),
            _ => (0.9, Ending::Generate),
        };
        v.render_to(&msgs, &[], effort, &ending)
            .map_err(|e| anyhow::anyhow!("rendering chat prompt: {e:?}"))?
    } else {
        vec![1, 2, 3, 4]
    };
    let stop_ids = vocab.as_ref().map_or_else(Vec::new, Vocab::stop_ids);
    Ok((vocab, prompt_ids, stop_ids))
}

/// Resolves generic decoder load options (KV mode, batch size, capacity, device ordinal, and
/// optional DFlash-2 drafter) consistently across CUDA, Metal, Vulkan, CPU, and PP `siphon bench`
/// runners.
pub(super) fn resolve_generic_load_opts<'a>(
    args: &'a Args,
    spec: &DecoderArchSpec,
    max_batch_limit: usize,
) -> DecoderLoadOptions<'a> {
    let is_mg = spec.arch_name == "muse_glimmer";
    let kv_mode = if args.kv == "bf16" {
        DecoderKvMode::Bf16
    } else if args.kv == "nvfp4" || is_mg {
        DecoderKvMode::Nvfp4
    } else {
        DecoderKvMode::Bf16
    };
    let max_batch = if args.check_batch_parity {
        args.batch.clamp(2, max_batch_limit)
    } else {
        args.batch.clamp(1, max_batch_limit)
    };
    let dflash_dir = if max_batch > 1 {
        None
    } else {
        args.dflash.as_deref()
    };
    let prompt_len_est = resolve_generic_prompt(args).map_or(256, |(_, ids, _)| ids.len());
    let capacity = args
        .capacity
        .unwrap_or_else(|| ((prompt_len_est + args.steps + 64) * max_batch).max(4096));
    let (lora_dir, lora_scale) = match &args.lora {
        Some(spec) => (Some(spec.path.as_path()), spec.scale * args.lora_scale),
        None => (None, args.lora_scale),
    };
    DecoderLoadOptions {
        capacity,
        max_batch,
        kv_mode,
        dflash_dir,
        device_ordinal: args.devices.first().copied().unwrap_or(0),
        stage: None,
        lora_dir,
        lora_scale,
    }
}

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

#[derive(Deserialize)]
struct BatchPromptRow {
    id: serde_json::Value,
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct BatchOutputRow {
    id: serde_json::Value,
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    stop_reason: String,
    text: String,
}

/// Shared Mistral 5 benchmark, `--prompts-jsonl` batch evaluation, `--eval-ppl`, and MTP parity
/// runner parameterized over any [`Mistral5Backend`] (CUDA or Metal).
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "complete backend-agnostic Mistral 5 single-prompt, JSONL batch, PPL, and MTP parity runner"
)]
pub(super) fn run_mistral5_bench<B: Mistral5Backend>(
    args: &Args,
    cfg: &Mistral5Config,
    tok: &TekkenTokenizer,
    mtp_enabled: bool,
    load_model: impl FnOnce(usize) -> Result<Mistral5Engine<B>>,
) -> Result<()> {
    let default_effort = (!args.reasoning_effort.eq_ignore_ascii_case("none")
        && !args.reasoning_effort.eq_ignore_ascii_case("off"))
    .then_some(args.reasoning_effort.as_str());
    let is_eval_ppl =
        args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some();

    if let Some(batch_path) = &args.prompts_jsonl {
        let file =
            File::open(batch_path).with_context(|| format!("opening {}", batch_path.display()))?;
        let mut rows = Vec::new();
        for line in BufReader::new(file).lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            rows.push(
                serde_json::from_str::<BatchPromptRow>(trimmed)
                    .with_context(|| format!("parsing JSONL row in {}", batch_path.display()))?,
            );
        }
        let capacity = args.capacity.unwrap_or(8192).max(args.steps + 2048);
        eprintln!("Model: {}", cfg.summary_line());
        let mut model = load_model(capacity)?;
        let mtp_draft_steps = if mtp_enabled && model.has_mtp() {
            args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
        } else {
            0
        };
        eprintln!(
            "Device: {} | Dense: {:?} | KV: {:?} | MoE: {:?} | MTP: {} | Weights: {:.2} GiB | Batch: {} prompts | Capacity: {capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            mtp_draft_steps,
            model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            rows.len(),
        );

        let mut out_writer: Option<BufWriter<File>> = match &args.json_out {
            Some(p) => Some(BufWriter::new(
                File::create(p).with_context(|| format!("creating {}", p.display()))?,
            )),
            None => None,
        };

        for (idx, row) in rows.into_iter().enumerate() {
            let eff = match row.reasoning_effort.as_deref() {
                Some("none") => None,
                Some(other) => Some(other),
                None => default_effort,
            };
            let prompt_ids = tok.encode_chat(
                row.system.as_deref().or(args.system.as_deref()),
                &row.prompt,
                eff,
            );
            let max_steps = row.max_tokens.unwrap_or(args.steps);
            if is_eval_ppl {
                return run_mistral5_eval_ppl(
                    &mut model,
                    &prompt_ids,
                    args.save_ref_logprobs.as_deref(),
                    args.compare_ref_logprobs.as_deref(),
                );
            }

            let stats = run_mistral5_one(
                &mut model,
                &prompt_ids,
                max_steps,
                args.temp,
                args.top_p,
                args.min_p,
                args.seed.wrapping_add(idx as u64),
                mtp_draft_steps,
            )?;
            let gen_ids = stats.tokens;
            let prefill_ms = stats.prefill_ms;
            let decode_ms = stats.decode_ms;
            let stop_reason = stats.stop_reason;
            let decode_steps = gen_ids.len().saturating_sub(1);
            let prefill_tok_s = if prefill_ms > 0.0 {
                prompt_ids.len() as f64 / (prefill_ms / 1000.0)
            } else {
                0.0
            };
            let decode_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
                decode_steps as f64 / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let text = tok.decode(&gen_ids, true);
            let mtp_note = if stats.mtp_rounds > 0 {
                let avg_tok = decode_steps as f64 / stats.mtp_rounds as f64;
                let acc_pct = if stats.mtp_drafted > 0 {
                    100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
                } else {
                    0.0
                };
                format!(" mtp={avg_tok:.2}tok/rnd({acc_pct:.1}%)")
            } else {
                String::new()
            };
            eprintln!(
                "[{:03}] id={} prompt={} gen={} ({stop_reason}) prefill={prefill_ms:.1}ms ({prefill_tok_s:.1} tok/s) decode={decode_tok_s:.2} tok/s{mtp_note}",
                idx + 1,
                row.id,
                prompt_ids.len(),
                gen_ids.len(),
            );
            let record = BatchOutputRow {
                id: row.id,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: gen_ids.len(),
                prefill_ms,
                prefill_tok_s,
                decode_ms,
                decode_tok_s,
                stop_reason: stop_reason.to_owned(),
                text,
            };
            let line = serde_json::to_string(&record)?;
            if let Some(w) = out_writer.as_mut() {
                writeln!(w, "{line}")?;
                w.flush()?;
            } else {
                println!("{line}");
            }
        }
        return Ok(());
    }

    let prompt_ids: Vec<u32> = if let Some(path) = &args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(raw) = &args.tokens {
        raw.split(',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                p.parse::<u32>()
                    .with_context(|| format!("parsing token {p:?}"))
            })
            .collect::<Result<_, _>>()?
    } else {
        let user_text = args
            .prompt
            .as_deref()
            .unwrap_or("What is 2 + 2? Answer concisely.");
        if is_eval_ppl && args.reasoning_effort == "none" && args.system.is_none() {
            let mut ids = vec![1u32];
            ids.extend(tok.encode_text(user_text));
            ids
        } else {
            tok.encode_chat(args.system.as_deref(), user_text, default_effort)
        }
    };

    let capacity = args
        .capacity
        .unwrap_or_else(|| (prompt_ids.len() + args.steps + 128).max(4096));
    println!("Model: {}", cfg.summary_line());
    let mut model = load_model(capacity)?;
    let mtp_draft_steps = if mtp_enabled && model.has_mtp() {
        args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
    } else {
        0
    };
    println!(
        "Device: {} | Dense: {:?} | KV: {:?} | MoE: {:?} | MTP: {} | Weights: {:.2} GiB | Prompt: {} tok | Steps: {} | Capacity: {capacity}",
        model.device_name(),
        model.dense_precision(),
        model.kv_precision(),
        model.moe_precision(),
        mtp_draft_steps,
        model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        prompt_ids.len(),
        args.steps,
    );

    if is_eval_ppl {
        return run_mistral5_eval_ppl(
            &mut model,
            &prompt_ids,
            args.save_ref_logprobs.as_deref(),
            args.compare_ref_logprobs.as_deref(),
        );
    }

    let stats = run_mistral5_one(
        &mut model,
        &prompt_ids,
        args.steps,
        args.temp,
        args.top_p,
        args.min_p,
        args.seed,
        mtp_draft_steps,
    )?;
    let gen_ids = stats.tokens;
    let prefill_ms = stats.prefill_ms;
    let decode_ms = stats.decode_ms;
    let stop_reason = stats.stop_reason;
    let decode_steps = gen_ids.len().saturating_sub(1);
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_ids.len() as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
        decode_steps as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let text = tok.decode(&gen_ids, true);

    println!(
        "Prefill: {} tokens in {prefill_ms:.2} ms ({prefill_tok_s:.1} tok/s)",
        prompt_ids.len()
    );
    println!(
        "Decode:  {decode_steps} tokens in {decode_ms:.2} ms ({decode_tok_s:.2} tok/s, stop={stop_reason})"
    );
    if stats.mtp_rounds > 0 {
        let avg_tok = decode_steps as f64 / stats.mtp_rounds as f64;
        let acc_pct = if stats.mtp_drafted > 0 {
            100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
        } else {
            0.0
        };
        println!(
            "MTP:     rounds={} drafted={} accepted={} ({acc_pct:.1}%) avg_tok/round={avg_tok:.2}",
            stats.mtp_rounds, stats.mtp_drafted, stats.mtp_accepted
        );
    }
    if args.check_parity && mtp_draft_steps > 0 && args.temp <= 0.0 {
        let plain = run_mistral5_one(
            &mut model,
            &prompt_ids,
            args.steps,
            0.0,
            args.top_p,
            args.min_p,
            args.seed,
            0,
        )?;
        let plain_dec = plain.tokens.len().saturating_sub(1);
        let plain_tok_s = if plain.decode_ms > 0.0 && plain_dec > 0 {
            plain_dec as f64 / (plain.decode_ms / 1000.0)
        } else {
            0.0
        };
        let speedup = if plain_tok_s > 0.0 {
            decode_tok_s / plain_tok_s
        } else {
            0.0
        };
        if gen_ids == plain.tokens {
            println!(
                "Parity:  EXACT 100% BIT-IDENTICAL ({} tokens)! Plain={plain_tok_s:.2} tok/s vs MTP={decode_tok_s:.2} tok/s ({speedup:.2}x)",
                gen_ids.len()
            );
        } else {
            let first_diff = gen_ids.iter().zip(&plain.tokens).position(|(a, b)| a != b);
            bail!(
                "MTP greedy parity mismatch at index {first_diff:?} (mtp len={}, plain len={})",
                gen_ids.len(),
                plain.tokens.len()
            );
        }
    }
    println!(
        "Generated IDs ({}): {:?}",
        gen_ids.len(),
        &gen_ids[..gen_ids.len().min(32)]
    );
    println!("--- Output ---\n{text}\n--------------");

    if let Some(path) = &args.json_out {
        let summary = serde_json::json!({
            "model": cfg.summary_line(),
            "device": model.device_name(),
            "prompt_tokens": prompt_ids.len(),
            "generated_tokens": gen_ids.len(),
            "prefill_ms": prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_ms": decode_ms,
            "decode_tok_s": decode_tok_s,
            "stop_reason": stop_reason,
            "generated_ids": gen_ids,
            "text": text,
        });
        fs::write(path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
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
    let dflash_desc = if batch > 1 && !model.has_dflash() {
        "off (batch)"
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
            let parity_steps = steps.min(32);
            let mut ref_prompts: Vec<Vec<u32>> = Vec::with_capacity(b);
            for s in 0..b {
                let keep = prompt_ids.len().saturating_sub(s * 3).max(8);
                ref_prompts.push(prompt_ids[..keep].to_vec());
            }
            let mut ref_seqs: Vec<Vec<u32>> = Vec::with_capacity(b);
            for p in &ref_prompts {
                model.reset();
                let mut seq = Vec::with_capacity(parity_steps);
                let first = model.prefill_slot(0, p, greedy_sampling)?;
                seq.push(first);
                let mut cur = first;
                for _ in 1..parity_steps {
                    cur = model.step_greedy(cur)?;
                    seq.push(cur);
                }
                model.release_slot(0);
                ref_seqs.push(seq);
            }

            let mut cur_toks = Vec::with_capacity(b);
            let mut got_seqs: Vec<Vec<u32>> = vec![Vec::with_capacity(parity_steps); b];
            for (s, p) in ref_prompts.iter().enumerate() {
                let first = model.prefill_slot(s, p, greedy_sampling)?;
                got_seqs[s].push(first);
                cur_toks.push(first);
            }
            let greedy_vec = vec![greedy_sampling; b];
            for _ in 1..parity_steps {
                cur_toks = model.step_batch(&slots, &cur_toks, &greedy_vec)?;
                for (s, &t) in cur_toks.iter().enumerate() {
                    got_seqs[s].push(t);
                }
            }
            for s in 0..b {
                model.release_slot(s);
                ensure!(
                    got_seqs[s] == ref_seqs[s],
                    "`{}` batch parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                    model.arch_spec().arch_name,
                    got_seqs[s],
                    ref_seqs[s]
                );
            }
            println!(
                "Batch parity PASS: B={b} x {parity_steps} steps (heterogeneous prompts) 100% bit-exact"
            );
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
        let t0 = Instant::now();
        let all_logits = model.prefill_all_logits(prompt_ids)?;
        let v_size = model.arch_spec().vocab;
        let n_pos = prompt_ids.len().saturating_sub(1);
        let mut nll_sum = 0.0_f64;
        for p in 0..n_pos {
            let row = &all_logits[p * v_size..(p + 1) * v_size];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_l
                + row
                    .iter()
                    .map(|&x| f64::from(x - max_l).exp())
                    .sum::<f64>()
                    .ln() as f32;
            let target = prompt_ids[p + 1] as usize;
            nll_sum += f64::from(lse - row[target]);
        }
        let mean_nll = nll_sum / n_pos.max(1) as f64;
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "EvalPPL: {n_pos} positions in {dt:.2}s ({:.1} tok/s) | NLL={mean_nll:.5} | PPL={:.4}",
            n_pos as f64 / dt.max(1e-9),
            mean_nll.exp(),
        );
        return Ok(());
    }

    if args.check_parity && model.has_dflash() {
        let parity_steps = args.steps.min(64);
        let mut rng_a = args.seed;
        let mut plain_toks = Vec::with_capacity(parity_steps);
        let first_logits = model.prefill(prompt_ids)?;
        let mut next = sample_logits_host(&first_logits, &greedy_sampling, &mut rng_a);
        plain_toks.push(next);
        for _ in 1..parity_steps {
            next = model.step_greedy(next)?;
            plain_toks.push(next);
        }

        model.reset();
        let mut rng_b = args.seed;
        let mut spec_toks = Vec::with_capacity(parity_steps);
        let first_logits_s = model.prefill(prompt_ids)?;
        let mut anchor = sample_logits_host(&first_logits_s, &greedy_sampling, &mut rng_b);
        spec_toks.push(anchor);
        let (mut total_acc, mut total_prop, mut parity_rounds) = (0usize, 0usize, 0usize);
        while spec_toks.len() < parity_steps {
            let res = model.step_dflash2(anchor, &greedy_sampling, &mut rng_b)?;
            parity_rounds += 1;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            for &t in &res.emitted {
                if spec_toks.len() < parity_steps {
                    spec_toks.push(t);
                }
                anchor = t;
            }
        }
        let matches = plain_toks
            .iter()
            .zip(&spec_toks)
            .filter(|(a, b)| a == b)
            .count();
        let first_diff = plain_toks.iter().zip(&spec_toks).position(|(a, b)| a != b);
        println!(
            "Parity (greedy, {} tok): {}/{} exact matches | first_diff={:?} | accept={}/{} ({:.2} tok/round)",
            parity_steps,
            matches,
            parity_steps,
            first_diff,
            total_acc,
            total_prop,
            (spec_toks.len().saturating_sub(1)) as f64 / parity_rounds.max(1) as f64,
        );
        ensure!(
            matches == parity_steps,
            "DFlash-2 greedy parity mismatch ({matches}/{parity_steps}, first_diff={first_diff:?})"
        );
        model.reset();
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
    if model.has_dflash() {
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
    if model.has_dflash() {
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
        let steps_or_rounds = if model.has_dflash() {
            rounds.max(1)
        } else {
            dec_toks.max(1)
        };
        let eff_bw_gbs = (w_gb * steps_or_rounds as f64) / dec_dt.max(1e-9);
        if model.has_dflash() {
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

/// Resolves `--spec <MODE>[:relaxed[=ALPHA]][:pipespec|:nopipespec]` for DeepSeek-V4.1.
fn resolve_dsv41_spec_options(
    raw: &str,
    has_dfly2: bool,
    has_dspark: bool,
) -> Result<(
    siphon_runtime::dsv41::Dsv41SpecMode,
    siphon_runtime::dsv41::Dsv41VerifyPolicy,
    Option<bool>,
)> {
    use siphon_runtime::dsv41::{Dsv41SpecMode, Dsv41VerifyPolicy};
    let lower = raw.trim().to_ascii_lowercase();
    let mut parts = lower.split(':');
    let mode_str = parts.next().unwrap_or("");
    let mut policy = Dsv41VerifyPolicy::Exact;
    let mut pipespec_override: Option<bool> = None;
    for suffix in parts {
        if suffix == "relaxed" {
            policy = Dsv41VerifyPolicy::RELAXED_DEFAULT;
        } else if let Some(alpha_raw) = suffix.strip_prefix("relaxed=") {
            let alpha: f32 = alpha_raw
                .parse()
                .with_context(|| format!("invalid relaxed alpha `{alpha_raw}` in `{raw}`"))?;
            ensure!(
                (0.0..=1.0).contains(&alpha),
                "relaxed alpha must be in [0.0, 1.0], got {alpha}"
            );
            policy = Dsv41VerifyPolicy::Relaxed {
                alpha,
                min_prob: 0.05,
            };
        } else if matches!(
            suffix,
            "pipespec" | "pipespec=1" | "pipespec=on" | "pipespec=true"
        ) {
            pipespec_override = Some(true);
        } else if matches!(
            suffix,
            "nopipespec" | "pipespec=0" | "pipespec=off" | "pipespec=false"
        ) {
            pipespec_override = Some(false);
        } else {
            bail!("unsupported DeepSeek-V4.1 spec suffix `:{suffix}` in `{raw}`");
        }
    }
    let mode = match mode_str {
        "none" => Dsv41SpecMode::None,
        "dspark" => Dsv41SpecMode::DSpark,
        "dspark-tree" => Dsv41SpecMode::DSparkTree,
        "dfly2" => Dsv41SpecMode::DFly2,
        "dflash2" => Dsv41SpecMode::DFlash2,
        "lookup" => Dsv41SpecMode::PromptLookup,
        "dspark+lookup" => Dsv41SpecMode::DSparkWithLookup,
        "dspark-tree+lookup" => Dsv41SpecMode::DSparkTreeWithLookup,
        "dfly2+lookup" => Dsv41SpecMode::DFly2WithLookup,
        "auto" => {
            if has_dspark {
                Dsv41SpecMode::DSparkWithLookup
            } else if has_dfly2 {
                Dsv41SpecMode::DFly2WithLookup
            } else {
                Dsv41SpecMode::None
            }
        }
        other => bail!("unsupported DeepSeek-V4.1 --spec mode `{other}`"),
    };
    Ok((mode, policy, pipespec_override))
}

fn format_pipespec_suffix(st: &siphon_runtime::dsv41::Dsv41SpecStats) -> String {
    if st.pipespec_submitted > 0 {
        format!(" | pipespec={}/{}", st.pipespec_hits, st.pipespec_submitted)
    } else {
        String::new()
    }
}

/// Benchmarks a DeepSeek-V4.1-Flash checkpoint on CPU or CUDA GPU, supporting single-node
/// execution, multi-device pipeline parallelism (with Laminar auto-split), and all speculative
/// decoding modes (`none`, `dspark`, `dfly2`, `lookup`, `dspark+lookup`, `dfly2+lookup`, `auto`).
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates DeepSeek-V4.1 prompt parsing, single/PP stage loading, CPU/CUDA dispatch, and spec reporting"
)]
pub(super) fn run_dsv41_bench(
    args: &Args,
    backend: siphon::BackendKind,
    kv_explicit: bool,
) -> Result<()> {
    use siphon_runtime::{
        dsv41::{
            Dfly2Drafter, Dfly2Weights, Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine,
            Dsv41ModelWeights, Dsv41SpecMode, Dsv41SpecSession, Dsv41Stage0Client, Dsv41WireFormat,
        },
        engram::resolve_engram_cache_bytes,
    };
    use std::sync::Arc;

    let engram_cache_bytes = resolve_engram_cache_bytes()?;
    let cfg = Dsv41Config::from_dir(&args.model_dir)?;
    let tokenizer: Option<tokenizers::Tokenizer> =
        siphon_runtime::dsv41::remote_shards::read_file_or_http(&args.model_dir, "tokenizer.json")
            .ok()
            .flatten()
            .and_then(|bytes| tokenizers::Tokenizer::from_bytes(&bytes).ok());
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let _ = (
        args.hybrid_vram_gb,
        args.hybrid_slots,
        args.no_hybrid_prefetch,
    );
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let _ = kv_explicit;
    #[cfg(target_os = "macos")]
    let metal_opts = {
        use siphon_runtime::dsv41::Dsv41MetalOptions;
        let mut opts = Dsv41MetalOptions::for_config(&cfg);
        if kv_explicit {
            opts.kv_nvfp4 = args.kv.eq_ignore_ascii_case("nvfp4");
        }
        opts.int8_lm_head = args.lm_head.as_deref() == Some("int8");
        opts.host_embed = !args.gpu_embed;
        if let Some(gb) = args.hybrid_vram_gb {
            ensure!(
                gb.is_finite() && gb >= 0.0,
                "--hybrid-vram-gb must be a non-negative finite number (got {gb})"
            );
            #[expect(
                clippy::cast_sign_loss,
                reason = "gb is validated finite and non-negative above"
            )]
            let bytes = (gb * (1024.0 * 1024.0 * 1024.0)) as u64;
            opts.expert_cache_bytes = Some(bytes);
        }
        opts.expert_cache_slots = args.hybrid_slots;
        opts.expert_cache_prefetch = !args.no_hybrid_prefetch;
        if args.control_sock.is_none()
            && matches!(args.spec.split(':').next(), Some("none" | "lookup"))
        {
            opts.load_dspark = false;
        }
        opts
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let cuda_opts = {
        use siphon_runtime::dsv41::Dsv41CudaOptions;
        let mut opts = Dsv41CudaOptions::for_config(&cfg);
        if kv_explicit {
            opts.kv_nvfp4 = args.kv.eq_ignore_ascii_case("nvfp4");
        }
        opts.int8_lm_head = args.lm_head.as_deref() == Some("int8");
        opts.host_embed = !args.gpu_embed;
        if let Some(gb) = args.hybrid_vram_gb {
            ensure!(
                gb.is_finite() && gb >= 0.0,
                "--hybrid-vram-gb must be a non-negative finite number (got {gb})"
            );
            #[expect(
                clippy::cast_sign_loss,
                reason = "gb is validated finite and non-negative above"
            )]
            let bytes = (gb * (1024.0 * 1024.0 * 1024.0)) as u64;
            opts.hybrid_moe_vram_bytes = Some(bytes);
        }
        opts.hybrid_expert_slots = args.hybrid_slots;
        opts.hybrid_prefetch = !args.no_hybrid_prefetch;
        // Without `--control-sock`, `--spec none`, `--spec lookup`, `--spec dfly2`, and
        // `--spec dfly2+lookup` skip loading DSpark (`mtp.*`), freeing ~7.4 GiB of VRAM for the
        // hybrid T16 GPU expert LRU cache (or an external DFly-2 drafter).
        if args.control_sock.is_none()
            && matches!(
                args.spec.split(':').next(),
                Some("none" | "lookup" | "dfly2" | "dfly2+lookup")
            )
        {
            opts.reserve_dspark_vram = false;
        }
        if let Some(ref dfly_dir) = args.dfly2
            && let Ok(rd) = std::fs::read_dir(dfly_dir)
        {
            let mut dfly_bytes = 0u64;
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "safetensors")
                    && let Ok(m) = entry.metadata()
                {
                    dfly_bytes = dfly_bytes.saturating_add(m.len());
                }
            }
            if dfly_bytes > 0 {
                opts.extra_vram_reserve_bytes = dfly_bytes.saturating_add(256 * 1024 * 1024);
            }
        }
        opts
    };
    let prompt_ids: Vec<u32> = if let Some(path) = &args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(toks) = &args.tokens {
        toks.split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .with_context(|| format!("invalid token id `{s}`"))
            })
            .collect::<Result<Vec<_>>>()?
    } else if let Some(text) = &args.prompt
        && let Some(ref tok) = tokenizer
    {
        encode_dsv41_prompt_text(text.as_str(), tok, cfg.bos_token_id)
            .context("encoding --prompt")?
    } else {
        vec![cfg.bos_token_id, 10, 20, 30, 40, 50, 60, 70]
    };
    ensure!(!prompt_ids.is_empty(), "prompt must be non-empty");

    let sampling = SamplingParams {
        temperature: args.temp,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: args.min_p,
        ..SamplingParams::default()
    };

    // Remote 2-host LAN/RDMA Pipeline Parallelism:
    // Host A (`--pp-peers <hostA:port>` / `--stage0-peer <hostA:port>`) runs Stage 0 `[0..cut)` +
    // NVMe Engram; Host B (this coordinator) runs Stage 1 `[cut..N)` + lm_head + ALL spec modes
    // (`Plain`, `DSpark`, `DFly2`, `DFlash2`, `PromptLookup`, `DSparkWithLookup`, `DFly2WithLookup`).
    if !args.pp_peers.is_empty() {
        ensure!(
            args.pp_peers.len() == 1,
            "DeepSeek-V4.1 remote PP expects exactly one Stage-0 worker in --pp-peers (got {:?})",
            args.pp_peers
        );
        let peer_addr = &args.pp_peers[0];
        let wire_fmt = Dsv41WireFormat::from(args.pp_wire_format());
        // If `--layers` is explicitly given, load Stage 1 locally FIRST so Spark A and Spark B
        // stream their 100+ GiB shards from NVMe 100% in parallel (~2x faster cold start!), then
        // connect to Stage 0 (retrying briefly if Stage 0 is still finishing its load).
        let explicit_stage1 = args
            .layers
            .as_ref()
            .map(|raw| crate::worker::parse_layer_range(raw))
            .transpose()?;
        let mut stage0_client_opt = if explicit_stage1.is_none() {
            Some(Dsv41Stage0Client::connect(peer_addr, wire_fmt)?)
        } else {
            None
        };
        let stage1_range = if let Some(range) = explicit_stage1 {
            Some(range)
        } else {
            let remote = stage0_client_opt
                .as_ref()
                .expect("connected when --layers is omitted")
                .remote_info();
            Some((remote.stage_end, cfg.num_hidden_layers))
        };

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if backend == siphon::BackendKind::Cuda {
            use siphon_runtime::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};
            let dev = args.devices.first().copied().unwrap_or(0);
            let engine = Arc::new(Dsv41CudaEngine::load_dir_streaming_with_options(
                &args.model_dir,
                stage1_range,
                engram_cache_bytes,
                dev,
                cuda_opts,
            )?);
            let stage0_client = if let Some(c) = stage0_client_opt.take() {
                c
            } else {
                let deadline = Instant::now() + std::time::Duration::from_secs(300);
                loop {
                    match Dsv41Stage0Client::connect(peer_addr, wire_fmt) {
                        Ok(c) => break c,
                        Err(err) if Instant::now() < deadline => {
                            std::thread::sleep(std::time::Duration::from_secs(1));
                            let _ = err;
                        }
                        Err(err) => return Err(err),
                    }
                }
            };
            let remote = stage0_client.remote_info();
            let (spec_mode, spec_policy, pipespec_override) =
                resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), engine.has_dspark())?;
            if matches!(
                spec_mode,
                Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
            ) {
                ensure!(
                    args.dfly2.is_some(),
                    "--spec {} requires `--dfly2 <PATH>`",
                    args.spec
                );
            }
            let has_dspark = engine.has_dspark();
            let mut session = Dsv41CudaSpecSession::new(engine, spec_mode)?
                .with_stage0_client(stage0_client)?
                .with_sampling(sampling, args.seed)
                .with_verify_policy(spec_policy)
                .with_hybrid_adaptive_draft(!args.mtp_fixed);
            if let Some(en) = pipespec_override {
                session.set_pipespec_enabled(en);
            }
            if let Some(ref dfly_dir) = args.dfly2 {
                session = session.with_cuda_dfly2_dir(dfly_dir)?;
            }
            eprintln!(
                "DeepSeek-V4.1 Remote-PP (Cuda, {spec_mode:?}, wire={}, pipespec={}, kv_nvfp4={}, int8_lm_head={}, host_embed={}): stage0={peer_addr} [{}..{}) + local [{}..{})",
                wire_fmt.as_str(),
                session.pipespec_enabled(),
                cuda_opts.kv_nvfp4,
                cuda_opts.int8_lm_head,
                cuda_opts.host_embed,
                remote.stage_start,
                remote.stage_end,
                remote.stage_end,
                cfg.num_hidden_layers,
            );
            eprintln!("{}", session.mem_stats().format_summary());
            if let Some(hs) = session.hybrid_moe_stats() {
                eprintln!("{}", hs.format_summary());
            }
            if let Some(ref sock_path) = args.control_sock {
                return serve_dsv41_control_sock(
                    sock_path,
                    Dsv41ControlBackend::Cuda(Box::new(session)),
                    tokenizer.as_ref(),
                    &prompt_ids,
                    args.dfly2.is_some(),
                    has_dspark,
                    cfg.bos_token_id,
                );
            }
            let t_pre = Instant::now();
            let first = session.prefill(&prompt_ids)?;
            let pre_dt = t_pre.elapsed().as_secs_f64();
            let mut generated = vec![first];
            let t_dec = Instant::now();
            while generated.len() < args.steps {
                let chunk = session.step_round(args.steps - generated.len())?;
                generated.extend_from_slice(&chunk);
            }
            generated.truncate(args.steps);
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let dec_toks = generated.len().saturating_sub(1);
            let st = session.stats();
            let ps_note = format_pipespec_suffix(&st);
            println!(
                "DeepSeek-V4.1 CUDA Remote-PP ({spec_mode:?}, wire={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}{ps_note}",
                wire_fmt.as_str(),
                prompt_ids.len(),
                pre_dt,
                prompt_ids.len() as f64 / pre_dt.max(1e-9),
                dec_toks,
                dec_dt,
                dec_toks as f64 / dec_dt.max(1e-9),
                st.rounds,
                st.accepted,
                st.drafted,
                st.avg_accept_len(),
                st.format_timing(),
            );
            if let Some(hs) = session.hybrid_moe_stats() {
                println!("{}", hs.format_summary());
            }
            return Ok(());
        }

        let weights = Arc::new(Dsv41ModelWeights::load_dir(
            &args.model_dir,
            stage1_range,
            engram_cache_bytes,
        )?);
        let stage0_client = match stage0_client_opt.take() {
            Some(c) => c,
            None => Dsv41Stage0Client::connect(peer_addr, wire_fmt)?,
        };
        let remote = stage0_client.remote_info();
        let has_dspark = !weights.mtp.is_empty() && cfg.dspark_block_size > 0;
        let (spec_mode, spec_policy, pipespec_override) =
            resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), has_dspark)?;
        let dfly2_weights = args
            .dfly2
            .as_deref()
            .map(Dfly2Weights::load_dir)
            .transpose()?;
        if matches!(
            spec_mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            ensure!(
                dfly2_weights.is_some(),
                "--spec {} requires `--dfly2 <PATH>`",
                args.spec
            );
        }

        let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights))?);
        let mut session = Dsv41SpecSession::new(engine, spec_mode)?
            .with_stage0_client(stage0_client)?
            .with_sampling(sampling, args.seed)
            .with_verify_policy(spec_policy);
        if let Some(en) = pipespec_override {
            session.set_pipespec_enabled(en);
        }
        if let Some(dw) = dfly2_weights {
            let dr = Dfly2Drafter::new(Arc::clone(&weights), dw)?;
            session = session.with_dfly2(dr);
        }
        eprintln!(
            "DeepSeek-V4.1 Remote-PP ({backend:?}, {spec_mode:?}, wire={}, pipespec={}): stage0={peer_addr} [{}..{}) + local [{}..{})",
            wire_fmt.as_str(),
            session.pipespec_enabled(),
            remote.stage_start,
            remote.stage_end,
            weights.stage_start,
            weights.stage_end
        );
        if let Some(ref sock_path) = args.control_sock {
            return serve_dsv41_control_sock(
                sock_path,
                Dsv41ControlBackend::Cpu(Box::new(session)),
                tokenizer.as_ref(),
                &prompt_ids,
                args.dfly2.is_some(),
                has_dspark,
                cfg.bos_token_id,
            );
        }
        let t_pre = Instant::now();
        let first = session.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = vec![first];
        let t_dec = Instant::now();
        while generated.len() < args.steps {
            let chunk = session.step_round(args.steps - generated.len())?;
            generated.extend_from_slice(&chunk);
        }
        generated.truncate(args.steps);
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let st = session.stats();
        let ps_note = format_pipespec_suffix(&st);
        println!(
            "DeepSeek-V4.1 CPU Remote-PP ({spec_mode:?}, wire={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}{ps_note}",
            wire_fmt.as_str(),
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            st.rounds,
            st.accepted,
            st.drafted,
            st.avg_accept_len(),
            st.format_timing(),
        );
        return Ok(());
    }

    let is_pp = args.devices.len() >= 2;
    if is_pp {
        let spec = DecoderArchSpec::from_hf_config_json(&args.model_dir)?;
        let explicit_split = args.parsed_layer_split()?;
        let cpu_ram_bytes = args.parsed_cpu_ram_bytes()?;
        let peer_specs = crate::plan::placement::parse_peer_hardware_specs(&args.peer_specs)?;
        let counts = if explicit_split.is_empty() {
            crate::plan::placement::auto_layer_split(
                &spec,
                args.devices.len(),
                args.capacity.unwrap_or(32_768),
                cpu_ram_bytes,
                &peer_specs,
            )?
        } else {
            explicit_split
        };
        ensure!(
            counts.len() == args.devices.len()
                && counts.iter().sum::<usize>() == cfg.num_hidden_layers,
            "DeepSeek-V4.1 PP layer split {counts:?} must cover {} layers across {} devices",
            cfg.num_hidden_layers,
            args.devices.len()
        );
        let mut ranges = Vec::with_capacity(counts.len());
        let mut cursor = 0usize;
        for c in counts {
            ranges.push((cursor, cursor + c));
            cursor += c;
        }
        eprintln!(
            "DeepSeek-V4.1 PP bench ({backend:?}): devices={:?} stages={ranges:?} steps={}",
            args.devices, args.steps
        );

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if backend == siphon::BackendKind::Cuda {
            use siphon_runtime::dsv41::Dsv41CudaEngine;
            let mut engines = Vec::with_capacity(ranges.len());
            let mut states = Vec::with_capacity(ranges.len());
            for (&dev, &(s, e)) in args.devices.iter().zip(&ranges) {
                let eng = Dsv41CudaEngine::load_dir_streaming_with_options(
                    &args.model_dir,
                    Some((s, e)),
                    engram_cache_bytes,
                    dev,
                    cuda_opts,
                )?;
                let st = eng.new_state()?;
                engines.push(eng);
                states.push(st);
            }
            let opts = Dsv41CaptureOpts::default();
            let mut rng = args.seed;
            let t_pre = Instant::now();
            let mut boundary = None;
            let mut last_logits = Vec::new();
            for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                let ids = if i == 0 || eng.has_engram() {
                    Some(prompt_ids.as_slice())
                } else {
                    None
                };
                let out = eng.forward_stage_cuda(st, ids, boundary.as_ref(), 0, &opts)?;
                if let Some(l) = out.logits {
                    last_logits = l;
                }
                boundary = Some(out.boundary);
            }
            let pre_dt = t_pre.elapsed().as_secs_f64();
            let mut cur = sample_logits_host(&last_logits, &sampling, &mut rng);
            let mut generated = vec![cur];
            let t_dec = Instant::now();
            for step in 0..args.steps.saturating_sub(1) {
                let pos = prompt_ids.len() + step;
                let mut b = None;
                for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                    let ids = if i == 0 || eng.has_engram() {
                        Some(std::slice::from_ref(&cur))
                    } else {
                        None
                    };
                    let out = eng.forward_stage_cuda(st, ids, b.as_ref(), pos, &opts)?;
                    if let Some(l) = out.logits {
                        last_logits = l;
                    }
                    b = Some(out.boundary);
                }
                cur = sample_logits_host(&last_logits, &sampling, &mut rng);
                generated.push(cur);
            }
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let dec_toks = generated.len().saturating_sub(1);
            println!(
                "DeepSeek-V4.1 CUDA PP ({} stages) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s)",
                engines.len(),
                prompt_ids.len(),
                pre_dt,
                prompt_ids.len() as f64 / pre_dt.max(1e-9),
                dec_toks,
                dec_dt,
                dec_toks as f64 / dec_dt.max(1e-9),
            );
            return Ok(());
        }

        let mut engines = Vec::with_capacity(ranges.len());
        let mut states = Vec::with_capacity(ranges.len());
        for &(s, e) in &ranges {
            let w = Arc::new(Dsv41ModelWeights::load_dir(
                &args.model_dir,
                Some((s, e)),
                engram_cache_bytes,
            )?);
            let eng = Dsv41CpuEngine::new(w)?;
            let st = eng.new_state()?;
            engines.push(eng);
            states.push(st);
        }
        let opts = Dsv41CaptureOpts::default();
        let mut rng = args.seed;
        let t_pre = Instant::now();
        let mut boundary = None;
        let mut last_logits = Vec::new();
        for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
            let ids = if i == 0 || eng.weights().layers.iter().any(|l| l.engram.is_some()) {
                Some(prompt_ids.as_slice())
            } else {
                None
            };
            let out = eng.forward_stage(st, ids, boundary.as_ref(), 0, &opts)?;
            if let Some(l) = out.logits {
                last_logits = l;
            }
            boundary = Some(out.boundary);
        }
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut cur = sample_logits_host(&last_logits, &sampling, &mut rng);
        let mut generated = vec![cur];
        let t_dec = Instant::now();
        for step in 0..args.steps.saturating_sub(1) {
            let pos = prompt_ids.len() + step;
            let mut b = None;
            for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                let ids = if i == 0 || eng.weights().layers.iter().any(|l| l.engram.is_some()) {
                    Some(std::slice::from_ref(&cur))
                } else {
                    None
                };
                let out = eng.forward_stage(st, ids, b.as_ref(), pos, &opts)?;
                if let Some(l) = out.logits {
                    last_logits = l;
                }
                b = Some(out.boundary);
            }
            cur = sample_logits_host(&last_logits, &sampling, &mut rng);
            generated.push(cur);
        }
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        println!(
            "DeepSeek-V4.1 CPU PP ({} stages) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s)",
            engines.len(),
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
        );
        return Ok(());
    }

    // Single-node DeepSeek-V4.1 benchmark (CUDA, Apple Silicon Metal, or CPU) with full speculator support.
    #[cfg(target_os = "macos")]
    if backend == siphon::BackendKind::Metal {
        use siphon_runtime::dsv41::{
            Dsv41CaptureOpts, Dsv41MetalBatchSession, Dsv41MetalEngine, Dsv41MetalSpecSession,
        };
        let is_eval_ppl = args.eval_ppl
            || args.save_ref_logprobs.is_some()
            || args.compare_ref_logprobs.is_some();
        let mut metal_opts = metal_opts;
        if is_eval_ppl {
            metal_opts.load_dspark = false;
        }
        let engine = Arc::new(Dsv41MetalEngine::load_dir_streaming_with_options(
            &args.model_dir,
            0,
            cfg.num_hidden_layers,
            engram_cache_bytes,
            metal_opts,
        )?);
        if is_eval_ppl {
            anyhow::ensure!(
                prompt_ids.len() >= 2,
                "--eval-ppl requires at least 2 prompt tokens"
            );
            eprintln!("{}", engine.mem_stats(None, None).format_summary());
            let mut state = engine.new_state()?;
            let mut writer = match args.save_ref_logprobs.as_deref() {
                Some(p) => Some(BufWriter::new(
                    File::create(p).with_context(|| format!("creating {}", p.display()))?,
                )),
                None => None,
            };
            let mut reader = match args.compare_ref_logprobs.as_deref() {
                Some(p) => Some(BufReader::new(
                    File::open(p).with_context(|| format!("opening {}", p.display()))?,
                )),
                None => None,
            };
            let n_pos = prompt_ids.len() - 1;
            let t0 = Instant::now();
            let mut nll_sum = 0.0_f64;
            let mut ent_sum = 0.0_f64;
            let mut ref_nll_sum = 0.0_f64;
            let mut kl_sum = 0.0_f64;
            let mut kl_max = 0.0_f64;
            let mut top1_ok = 0usize;
            let mut top5_ok = 0usize;
            let mut lp_buf: Vec<f32> = Vec::new();
            let mut ref_raw: Vec<u8> = Vec::new();
            let chunk_size = 256usize;
            let mut pos = 0usize;
            while pos < n_pos {
                let end = (pos + chunk_size).min(n_pos);
                let out = engine.forward_tokens_metal(
                    &mut state,
                    &prompt_ids[pos..end],
                    pos,
                    &Dsv41CaptureOpts {
                        full_logits: true,
                        ..Dsv41CaptureOpts::default()
                    },
                )?;
                let all_logits = out
                    .logits
                    .as_deref()
                    .context("missing full logits from Dsv41MetalEngine")?;
                let v_len = cfg.vocab_size;
                if lp_buf.len() != v_len {
                    lp_buf.resize(v_len, 0.0);
                    ref_raw.resize(v_len * 4, 0);
                }
                for local in 0..(end - pos) {
                    let row = &all_logits[local * v_len..(local + 1) * v_len];
                    let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_exp = 0.0_f64;
                    for &l in row {
                        sum_exp += f64::from(l - max_l).exp();
                    }
                    let lse = f64::from(max_l) + sum_exp.ln();
                    let mut ent = 0.0_f64;
                    let mut best_q_idx = 0usize;
                    let mut best_q_val = f32::NEG_INFINITY;
                    for (v, &l) in row.iter().enumerate() {
                        let lp = f64::from(l) - lse;
                        let lp32 = lp as f32;
                        lp_buf[v] = lp32;
                        ent -= lp.exp() * lp;
                        if lp32 > best_q_val {
                            best_q_val = lp32;
                            best_q_idx = v;
                        }
                    }
                    let target = prompt_ids[pos + local + 1] as usize;
                    nll_sum += -f64::from(lp_buf[target]);
                    ent_sum += ent;
                    if let Some(w) = writer.as_mut() {
                        for &lp32 in &lp_buf {
                            w.write_all(&lp32.to_le_bytes())?;
                        }
                    }
                    if let Some(r) = reader.as_mut() {
                        r.read_exact(&mut ref_raw)?;
                        let mut kl = 0.0_f64;
                        let mut top5: [(f32, usize); 5] = [(f32::NEG_INFINITY, 0); 5];
                        for (v, &chunk) in ref_raw.as_chunks::<4>().0.iter().enumerate() {
                            let r_lp = f32::from_le_bytes(chunk);
                            let r_lp64 = f64::from(r_lp);
                            let q_lp64 = f64::from(lp_buf[v]);
                            kl += r_lp64.exp() * (r_lp64 - q_lp64);
                            if r_lp > top5[4].0 {
                                top5[4] = (r_lp, v);
                                let mut k = 4;
                                while k > 0 && top5[k].0 > top5[k - 1].0 {
                                    top5.swap(k, k - 1);
                                    k -= 1;
                                }
                            }
                            if v == target {
                                ref_nll_sum += -r_lp64;
                            }
                        }
                        let kl = kl.max(0.0);
                        kl_sum += kl;
                        kl_max = kl_max.max(kl);
                        if best_q_idx == top5[0].1 {
                            top1_ok += 1;
                        }
                        if top5.iter().any(|&(_, idx)| idx == best_q_idx) {
                            top5_ok += 1;
                        }
                    }
                }
                pos = end;
            }
            if let Some(mut w) = writer {
                w.flush()?;
            }
            let dt = t0.elapsed().as_secs_f64();
            let mean_nll = nll_sum / n_pos as f64;
            let ppl = mean_nll.exp();
            let mean_ent = ent_sum / n_pos as f64;
            println!(
                "EvalPPL (DeepSeek-V4.1 Metal): {n_pos} positions in {dt:.2}s ({:.1} tok/s) | NLL={mean_nll:.5} | PPL={ppl:.4} | H={mean_ent:.4}",
                n_pos as f64 / dt.max(1e-9),
            );
            if reader.is_some() {
                let ref_ppl = (ref_nll_sum / n_pos as f64).exp();
                let mean_kl = kl_sum / n_pos as f64;
                println!(
                    "  vs ref: PPL_ref={ref_ppl:.4} PPL_test={ppl:.4} delta_PPL={:+.4} | mean_KL={mean_kl:.6} max_KL={kl_max:.4} | top1={:.2}% top5={:.2}%",
                    ppl - ref_ppl,
                    100.0 * top1_ok as f64 / n_pos as f64,
                    100.0 * top5_ok as f64 / n_pos as f64,
                );
            }
            return Ok(());
        }
        if args.batch > 1 {
            let bsz = args.batch;
            let mut batch = Dsv41MetalBatchSession::new(Arc::clone(&engine), bsz)?;
            let t_pre = Instant::now();
            let first0 = batch.prefill_stream(0, &prompt_ids)?;
            let pre_dt = t_pre.elapsed().as_secs_f64();
            for b in 1..bsz {
                batch.clone_stream_state(0, b)?;
            }
            let (kv_b, sc_b) = batch.kv_and_scratch_bytes();
            eprintln!(
                "{} | batch B={bsz} kv={:.2} GiB scratch={:.2} GiB",
                engine.mem_stats(None, None).format_summary(),
                kv_b as f64 / (1024.0 * 1024.0 * 1024.0),
                sc_b as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            let mut cur_toks = vec![first0; bsz];
            let mut history0 = vec![first0];
            let decode_steps = args.steps.saturating_sub(1);
            let t_dec = Instant::now();
            for _ in 0..decode_steps {
                cur_toks = batch.step_batch_greedy(&cur_toks)?;
                history0.push(cur_toks[0]);
            }
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let total_toks = decode_steps * bsz;
            let agg_tps = total_toks as f64 / dec_dt.max(1e-9);
            let per_stream_tps = decode_steps as f64 / dec_dt.max(1e-9);
            let ms_per_step = dec_dt * 1e3 / decode_steps.max(1) as f64;
            println!(
                "DeepSeek-V4.1 Metal Batched (B={bsz}, kv_nvfp4={}, int8_lm_head={}) | Prefill(1x): {} tok in {:.3}s ({:.1} tok/s) | Decode: {} steps x B={} = {} tok in {:.3}s | {:.2} tok/s agg ({:.2} tok/s/stream, {:.2} ms/step)",
                metal_opts.kv_nvfp4,
                metal_opts.int8_lm_head,
                prompt_ids.len(),
                pre_dt,
                prompt_ids.len() as f64 / pre_dt.max(1e-9),
                decode_steps,
                bsz,
                total_toks,
                dec_dt,
                agg_tps,
                per_stream_tps,
                ms_per_step,
            );
            if args.check_batch_parity {
                let mut ref_sess = Dsv41MetalSpecSession::new(engine, Dsv41SpecMode::None)?;
                let ref_first = ref_sess.prefill(&prompt_ids)?;
                let mut ref_hist = vec![ref_first];
                while ref_hist.len() < args.steps {
                    let c = ref_sess.step_round(args.steps - ref_hist.len())?;
                    ref_hist.extend_from_slice(&c);
                }
                ref_hist.truncate(args.steps);
                anyhow::ensure!(
                    history0 == ref_hist,
                    "batch parity mismatch: batch[0]={history0:?} != single={ref_hist:?}"
                );
                println!(
                    "Batch parity check PASSED (exact match across {args_steps} tokens)!",
                    args_steps = ref_hist.len()
                );
            }
            return Ok(());
        }
        let (spec_mode, spec_policy, _pipespec_override) =
            resolve_dsv41_spec_options(&args.spec, false, engine.has_dspark())?;
        let has_dspark = engine.has_dspark();
        let mut session = Dsv41MetalSpecSession::new(Arc::clone(&engine), spec_mode)?
            .with_sampling(sampling, args.seed)
            .with_verify_policy(spec_policy);
        eprintln!("{}", session.mem_stats().format_summary());
        if let Some(ref sock_path) = args.control_sock {
            return serve_dsv41_control_sock(
                sock_path,
                Dsv41ControlBackend::Metal(Box::new(session)),
                tokenizer.as_ref(),
                &prompt_ids,
                false,
                has_dspark,
                cfg.bos_token_id,
            );
        }
        let t_pre = Instant::now();
        let first = session.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = vec![first];
        let t_dec = Instant::now();
        while generated.len() < args.steps {
            let chunk = session.step_round(args.steps - generated.len())?;
            generated.extend_from_slice(&chunk);
        }
        generated.truncate(args.steps);
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let st = session.stats();
        println!(
            "DeepSeek-V4.1 Metal ({spec_mode:?}, kv_nvfp4={}, int8_lm_head={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
            metal_opts.kv_nvfp4,
            metal_opts.int8_lm_head,
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            st.rounds,
            st.accepted,
            st.drafted,
            st.avg_accept_len(),
            st.format_timing(),
        );
        if let Some(lru) = engine.expert_lru_stats() {
            println!("{}", lru.summary_line());
        }
        if args.prompt.is_some()
            && let Some(ref tok) = tokenizer
            && let Ok(text) = tok.decode(&generated, false)
        {
            println!("Output: {text}");
        }
        return Ok(());
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if backend == siphon::BackendKind::Cuda {
        use siphon_runtime::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};
        let dev = args.devices.first().copied().unwrap_or(0);
        let engine = Arc::new(Dsv41CudaEngine::load_dir_streaming_with_options(
            &args.model_dir,
            None,
            engram_cache_bytes,
            dev,
            cuda_opts,
        )?);
        let (spec_mode, spec_policy, pipespec_override) =
            resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), engine.has_dspark())?;
        if matches!(
            spec_mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            ensure!(
                args.dfly2.is_some(),
                "--spec {} requires `--dfly2 <PATH>`",
                args.spec
            );
        }
        let has_dspark = engine.has_dspark();
        let mut session = Dsv41CudaSpecSession::new(engine, spec_mode)?
            .with_sampling(sampling, args.seed)
            .with_verify_policy(spec_policy)
            .with_hybrid_adaptive_draft(!args.mtp_fixed);
        if let Some(en) = pipespec_override {
            session.set_pipespec_enabled(en);
        }
        if let Some(ref dfly_dir) = args.dfly2 {
            session = session.with_cuda_dfly2_dir(dfly_dir)?;
        }
        eprintln!("{}", session.mem_stats().format_summary());
        if let Some(hs) = session.hybrid_moe_stats() {
            eprintln!("{}", hs.format_summary());
        }
        if let Some(ref sock_path) = args.control_sock {
            return serve_dsv41_control_sock(
                sock_path,
                Dsv41ControlBackend::Cuda(Box::new(session)),
                tokenizer.as_ref(),
                &prompt_ids,
                args.dfly2.is_some(),
                has_dspark,
                cfg.bos_token_id,
            );
        }
        let t_pre = Instant::now();
        let first = session.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = vec![first];
        let t_dec = Instant::now();
        while generated.len() < args.steps {
            let chunk = session.step_round(args.steps - generated.len())?;
            generated.extend_from_slice(&chunk);
        }
        generated.truncate(args.steps);
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let st = session.stats();
        println!(
            "DeepSeek-V4.1 CUDA ({spec_mode:?}, kv_nvfp4={}, int8_lm_head={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
            cuda_opts.kv_nvfp4,
            cuda_opts.int8_lm_head,
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            st.rounds,
            st.accepted,
            st.drafted,
            st.avg_accept_len(),
            st.format_timing(),
        );
        if let Some(hs) = session.hybrid_moe_stats() {
            println!("{}", hs.format_summary());
        }
        if args.prompt.is_some()
            && let Some(ref tok) = tokenizer
            && let Ok(text) = tok.decode(&generated, false)
        {
            println!("Output: {text}");
        }
        return Ok(());
    }

    let weights = Arc::new(Dsv41ModelWeights::load_dir(
        &args.model_dir,
        None,
        engram_cache_bytes,
    )?);
    let has_dspark = !weights.mtp.is_empty() && cfg.dspark_block_size > 0;
    let (spec_mode, spec_policy, pipespec_override) =
        resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), has_dspark)?;
    let dfly2_weights = args
        .dfly2
        .as_deref()
        .map(Dfly2Weights::load_dir)
        .transpose()?;
    if matches!(
        spec_mode,
        Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
    ) {
        ensure!(
            dfly2_weights.is_some(),
            "--spec {} requires `--dfly2 <PATH>`",
            args.spec
        );
    }

    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights))?);
    let mut session = Dsv41SpecSession::new(engine, spec_mode)?
        .with_sampling(sampling, args.seed)
        .with_verify_policy(spec_policy);
    if let Some(en) = pipespec_override {
        session.set_pipespec_enabled(en);
    }
    if let Some(dw) = dfly2_weights {
        let dr = Dfly2Drafter::new(Arc::clone(&weights), dw)?;
        session = session.with_dfly2(dr);
    }
    if let Some(ref sock_path) = args.control_sock {
        return serve_dsv41_control_sock(
            sock_path,
            Dsv41ControlBackend::Cpu(Box::new(session)),
            tokenizer.as_ref(),
            &prompt_ids,
            args.dfly2.is_some(),
            has_dspark,
            cfg.bos_token_id,
        );
    }
    let t_pre = Instant::now();
    let first = session.prefill(&prompt_ids)?;
    let pre_dt = t_pre.elapsed().as_secs_f64();
    let mut generated = vec![first];
    let t_dec = Instant::now();
    while generated.len() < args.steps {
        let chunk = session.step_round(args.steps - generated.len())?;
        generated.extend_from_slice(&chunk);
    }
    generated.truncate(args.steps);
    let dec_dt = t_dec.elapsed().as_secs_f64();
    let dec_toks = generated.len().saturating_sub(1);
    let st = session.stats();
    println!(
        "DeepSeek-V4.1 CPU ({spec_mode:?}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
        prompt_ids.len(),
        pre_dt,
        prompt_ids.len() as f64 / pre_dt.max(1e-9),
        dec_toks,
        dec_dt,
        dec_toks as f64 / dec_dt.max(1e-9),
        st.rounds,
        st.accepted,
        st.drafted,
        st.avg_accept_len(),
        st.format_timing(),
    );
    Ok(())
}

enum Dsv41ControlBackend {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Cuda(Box<siphon_runtime::dsv41::Dsv41CudaSpecSession>),
    #[cfg(target_os = "macos")]
    Metal(Box<siphon_runtime::dsv41::Dsv41MetalSpecSession>),
    Cpu(Box<siphon_runtime::dsv41::Dsv41SpecSession>),
}

impl Dsv41ControlBackend {
    fn mem_summary(&self) -> String {
        let base = match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => {
                let mut m = s.mem_stats().format_summary();
                if let Some(hs) = s.hybrid_moe_stats() {
                    m.push_str(" | ");
                    m.push_str(&hs.format_summary());
                }
                m
            }
            #[cfg(target_os = "macos")]
            Self::Metal(s) => s.mem_stats().format_summary(),
            Self::Cpu(_) => "[dsv41-mem] backend=cpu".to_owned(),
        };
        let proc_info = read_proc_meminfo_summary();
        if proc_info.is_empty() {
            base
        } else {
            format!("{base} | {proc_info}")
        }
    }

    fn reload(
        &mut self,
        local_jit_dir: Option<&Path>,
        remote_jit_dir: Option<&str>,
    ) -> Result<(f64, Option<f64>)> {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.reload_all_kernels(local_jit_dir, remote_jit_dir),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => {
                let _ = (local_jit_dir, remote_jit_dir);
                Ok((0.0, None))
            }
            Self::Cpu(s) => {
                let _ = local_jit_dir;
                let remote_ms = if let Some(client) = s.stage0_client_mut() {
                    Some(client.reload_kernels(remote_jit_dir)?)
                } else {
                    None
                };
                Ok((0.0, remote_ms))
            }
        }
    }

    fn pipespec_enabled(&self) -> bool {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.pipespec_enabled(),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => false,
            Self::Cpu(s) => s.pipespec_enabled(),
        }
    }

    fn set_pipespec_enabled(&mut self, enabled: bool) {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.set_pipespec_enabled(enabled),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => {
                let _ = enabled;
            }
            Self::Cpu(s) => s.set_pipespec_enabled(enabled),
        }
    }

    fn run_bench(
        &mut self,
        mode: siphon_runtime::dsv41::Dsv41SpecMode,
        policy: siphon_runtime::dsv41::Dsv41VerifyPolicy,
        pipespec_override: Option<bool>,
        steps: usize,
        prompt_ids: &[u32],
        stop_eos: Option<u32>,
    ) -> Result<(f64, f64, Vec<u32>, siphon_runtime::dsv41::Dsv41SpecStats)> {
        ensure!(steps > 0, "steps must be > 0");
        ensure!(!prompt_ids.is_empty(), "prompt must be non-empty");
        let prev_pipespec = self.pipespec_enabled();
        if let Some(en) = pipespec_override {
            self.set_pipespec_enabled(en);
        }
        let res = match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
            #[cfg(target_os = "macos")]
            Self::Metal(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
            Self::Cpu(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
        };
        if pipespec_override.is_some() {
            self.set_pipespec_enabled(prev_pipespec);
        }
        res
    }
}

fn read_proc_meminfo_summary() -> String {
    #[cfg(target_os = "linux")]
    {
        const KIB_PER_GIB: f64 = 1024.0 * 1024.0;
        let mut parts = Vec::new();
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kib = None;
            let mut avail_kib = None;
            let mut cached_kib = None;
            for line in text.lines() {
                let mut it = line.split_whitespace();
                let Some(key) = it.next() else {
                    continue;
                };
                let val = it.next().and_then(|s| s.parse::<u64>().ok());
                match key {
                    "MemTotal:" => total_kib = val,
                    "MemAvailable:" => avail_kib = val,
                    "Cached:" => cached_kib = val,
                    _ => {}
                }
            }
            if let (Some(tot), Some(avail)) = (total_kib, avail_kib) {
                let used = tot.saturating_sub(avail);
                parts.push(format!(
                    "RAM used={:.2}/{:.2} GiB avail={:.2} GiB",
                    used as f64 / KIB_PER_GIB,
                    tot as f64 / KIB_PER_GIB,
                    avail as f64 / KIB_PER_GIB
                ));
            }
            if let Some(c) = cached_kib {
                parts.push(format!("Cached={:.2} GiB", c as f64 / KIB_PER_GIB));
            }
        }
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:")
                    && let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    parts.push(format!("VmRSS={:.2} GiB", kib as f64 / (1024.0 * 1024.0)));
                    break;
                }
            }
        }
        parts.join(" ")
    }
    #[cfg(not(target_os = "linux"))]
    {
        String::new()
    }
}

fn prompt_has_leading_bos_marker(text: &str) -> bool {
    const BOS_MARKERS: [&str; 3] = ["<｜begin▁of▁sentence｜>", "<s>", "<|begin_of_text|>"];
    BOS_MARKERS.iter().any(|marker| text.starts_with(marker))
}

fn encode_dsv41_prompt_text(
    text: &str,
    tok: &tokenizers::Tokenizer,
    bos_token_id: u32,
) -> Result<Vec<u32>> {
    let add_special_tokens = !prompt_has_leading_bos_marker(text);
    let enc = tok
        .encode(text, add_special_tokens)
        .map_err(|e| anyhow::anyhow!("encoding prompt: {e}"))?;
    let mut ids = enc.get_ids().to_vec();
    if add_special_tokens && ids.len() >= 2 && ids[0] == bos_token_id && ids[1] == bos_token_id {
        ids.remove(0);
    }
    Ok(if ids.is_empty() {
        vec![bos_token_id]
    } else {
        ids
    })
}

fn parse_control_prompt(
    raw_prompt: &str,
    tokenizer: Option<&tokenizers::Tokenizer>,
    default_prompt: &[u32],
    bos_token_id: u32,
) -> Result<Vec<u32>> {
    let trimmed = raw_prompt.trim();
    if trimmed.is_empty() {
        return Ok(default_prompt.to_vec());
    }
    if let Some(csv) = trimmed.strip_prefix("tokens:") {
        let ids: Vec<u32> = csv
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .with_context(|| format!("invalid token id `{s}`"))
            })
            .collect::<Result<_>>()?;
        ensure!(!ids.is_empty(), "empty token list after `tokens:`");
        return Ok(ids);
    }
    let decoded_json: Option<String> = if let Some(json_payload) = trimmed.strip_prefix("json:") {
        let s: String = serde_json::from_str(json_payload.trim())
            .context("parsing JSON-escaped string after `json:`")?;
        Some(s)
    } else {
        None
    };
    let text = decoded_json.as_deref().unwrap_or(trimmed);
    if let Some(tok) = tokenizer {
        return encode_dsv41_prompt_text(text, tok, bos_token_id);
    }
    // Fallback when no `tokenizer.json` exists: accept comma/whitespace-separated integer IDs.
    let ids: Result<Vec<u32>, _> = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(str::parse::<u32>)
        .collect();
    ids.with_context(|| {
        format!("no tokenizer.json in model_dir and prompt `{trimmed}` is not integer token IDs")
    })
}

fn parse_optional_dir_arg(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty() && *s != "-" && !s.eq_ignore_ascii_case("default"))
}

#[cfg(unix)]
#[expect(
    clippy::too_many_lines,
    reason = "persistent Unix domain control socket command dispatcher (`ping`, `mem`, `reload`, `bench`, `quit`)"
)]
fn serve_dsv41_control_sock(
    sock_path: &Path,
    mut backend: Dsv41ControlBackend,
    tokenizer: Option<&tokenizers::Tokenizer>,
    default_prompt: &[u32],
    has_dfly2: bool,
    has_dspark: bool,
    bos_token_id: u32,
) -> Result<()> {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::os::unix::net::UnixListener;

    struct SockCleanup(std::path::PathBuf);
    impl Drop for SockCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    if sock_path.exists() {
        let _ = std::fs::remove_file(sock_path);
    }
    if let Some(parent) = sock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(sock_path)
        .with_context(|| format!("binding control socket {}", sock_path.display()))?;
    let _cleanup = SockCleanup(sock_path.to_path_buf());
    eprintln!(
        "[dsv41-control] listening on {} (commands: ping | mem | pipespec [on|off|1|0] | reload [local_jit_dir] [remote_jit_dir] | bench <mode[:pipespec]> <steps> <prompt...> | quit)",
        sock_path.display()
    );

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[dsv41-control] accept error: {err}");
                continue;
            }
        };
        let mut writer = stream.try_clone()?;
        let reader = BufReader::new(stream);
        let mut should_quit = false;

        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (cmd, rest) = match trimmed.split_once(char::is_whitespace) {
                Some((c, r)) => (c, r.trim()),
                None => (trimmed, ""),
            };
            let reply = match cmd {
                "ping" => "OK pong".to_owned(),
                "mem" => {
                    let summary = backend.mem_summary();
                    eprintln!("{summary}");
                    format!("OK {summary}")
                }
                "pipespec" => {
                    let arg = rest.trim().to_ascii_lowercase();
                    match arg.as_str() {
                        "" | "status" => {
                            format!(
                                "OK pipespec={}",
                                if backend.pipespec_enabled() {
                                    "on"
                                } else {
                                    "off"
                                }
                            )
                        }
                        "1" | "on" | "true" | "yes" => {
                            backend.set_pipespec_enabled(true);
                            "OK pipespec=on".to_owned()
                        }
                        "0" | "off" | "false" | "no" => {
                            backend.set_pipespec_enabled(false);
                            "OK pipespec=off".to_owned()
                        }
                        other => {
                            format!(
                                "ERR invalid pipespec value `{other}` (expected on|off|1|0|status)"
                            )
                        }
                    }
                }
                "reload" => {
                    let mut parts = rest.split_whitespace();
                    let local_arg = parse_optional_dir_arg(parts.next());
                    let remote_arg = parse_optional_dir_arg(parts.next());
                    let t0 = Instant::now();
                    match backend.reload(local_arg.map(Path::new), remote_arg) {
                        Ok((local_ms, Some(remote_ms))) => {
                            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
                            let msg = format!(
                                "OK reloaded in {total_ms:.1} ms (local={local_ms:.1} ms, stage0={remote_ms:.1} ms)"
                            );
                            eprintln!("[dsv41-control] {msg}");
                            msg
                        }
                        Ok((local_ms, None)) => {
                            let msg = format!("OK reloaded in {local_ms:.1} ms");
                            eprintln!("[dsv41-control] {msg}");
                            msg
                        }
                        Err(err) => format!("ERR {err:#}"),
                    }
                }
                "bench" | "gen" => {
                    let stop_eos = if cmd == "gen" {
                        Some(
                            tokenizer
                                .and_then(|t| t.token_to_id("<｜end▁of▁sentence｜>"))
                                .unwrap_or(1),
                        )
                    } else {
                        None
                    };
                    let res = (|| -> Result<String> {
                        let mut parts = rest.splitn(3, char::is_whitespace);
                        let mode_raw = parts.next().filter(|s| !s.is_empty()).ok_or_else(|| {
                            anyhow::anyhow!("usage: {cmd} <mode> <steps> <prompt...>")
                        })?;
                        let steps_raw =
                            parts.next().filter(|s| !s.is_empty()).ok_or_else(|| {
                                anyhow::anyhow!("usage: {cmd} <mode> <steps> <prompt...>")
                            })?;
                        let prompt_raw = parts.next().unwrap_or("");
                        let steps: usize = steps_raw
                            .parse()
                            .with_context(|| format!("invalid steps `{steps_raw}`"))?;
                        let (mode, policy, pipespec_override) =
                            resolve_dsv41_spec_options(mode_raw, has_dfly2, has_dspark)?;
                        let ids = parse_control_prompt(
                            prompt_raw,
                            tokenizer,
                            default_prompt,
                            bos_token_id,
                        )?;
                        let (pre_dt, dec_dt, generated, st) = backend.run_bench(
                            mode,
                            policy,
                            pipespec_override,
                            steps,
                            &ids,
                            stop_eos,
                        )?;
                        let dec_toks = generated.len().saturating_sub(1);
                        let decoded = if let Some(tok) = tokenizer {
                            tok.decode(&generated, false)
                                .unwrap_or_else(|_| format!("{generated:?}"))
                        } else {
                            format!("{generated:?}")
                        };
                        let escaped = serde_json::to_string(&decoded)
                            .unwrap_or_else(|_| format!("{decoded:?}"));
                        let ps_note = format_pipespec_suffix(&st);
                        let extra = format!(
                            " | policy={policy:?} | bursts={} | tree={}/{}{ps_note}",
                            st.lookup_bursts, st.tree_hits, st.tree_branches
                        );
                        Ok(format!(
                            "OK ({mode:?}) | Prefill: {} tok in {pre_dt:.3}s ({:.1} tok/s) | Decode: {dec_toks} tok in {dec_dt:.3}s ({:.2} tok/s) | rounds={} | accept={}/{} ({:.2} tok/round) | timing: {}{extra} | output={escaped}",
                            ids.len(),
                            ids.len() as f64 / pre_dt.max(1e-9),
                            dec_toks as f64 / dec_dt.max(1e-9),
                            st.rounds,
                            st.accepted,
                            st.drafted,
                            st.avg_accept_len(),
                            st.format_timing(),
                        ))
                    })();
                    match res {
                        Ok(msg) => msg,
                        Err(err) => format!("ERR {err:#}"),
                    }
                }
                "quit" => {
                    should_quit = true;
                    "OK bye".to_owned()
                }
                other => {
                    format!(
                        "ERR unknown command `{other}` (expected ping|mem|pipespec|reload|bench|quit)"
                    )
                }
            };
            if writeln!(writer, "{reply}").is_err() || writer.flush().is_err() {
                break;
            }
            if should_quit {
                break;
            }
        }
        if should_quit {
            break;
        }
    }
    eprintln!("[dsv41-control] shutting down cleanly");
    Ok(())
}

#[cfg(not(unix))]
fn serve_dsv41_control_sock(
    _sock_path: &Path,
    _backend: Dsv41ControlBackend,
    _tokenizer: Option<&tokenizers::Tokenizer>,
    _default_prompt: &[u32],
    _has_dfly2: bool,
    _has_dspark: bool,
    _bos_token_id: u32,
) -> Result<()> {
    bail!("--control-sock requires a Unix domain socket (Linux/macOS)")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dsv41_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|begin_of_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<｜begin▁of▁sentence｜>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<｜begin▁of▁sentence｜>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}}
                ],
                "special_tokens": {
                    "<｜begin▁of▁sentence｜>": {"id": "<｜begin▁of▁sentence｜>", "ids": [0], "tokens": ["<｜begin▁of▁sentence｜>"]}
                }
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<｜begin▁of▁sentence｜>": 0,
                    "<s>": 1,
                    "<|begin_of_text|>": 2,
                    "h": 3,
                    "i": 4,
                    "Ċ": 5,
                    "ĉ": 6,
                    "a": 7,
                    "b": 8
                },
                "merges": []
            }
        }"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).expect("valid synthetic tokenizer")
    }

    #[test]
    fn control_prompt_prevents_double_bos_and_decodes_json_multiline() {
        let tok = synthetic_dsv41_tokenizer();
        let default_prompt = [0u32, 3, 4];

        // 1. Plain prompt gets a single prepended BOS.
        let plain = parse_control_prompt("hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(plain, vec![0, 3, 4]);

        // 2. Explicit DeepSeek BOS marker must NOT produce double BOS `[0, 0, ...]`.
        let with_ds_bos =
            parse_control_prompt("<｜begin▁of▁sentence｜>hi", Some(&tok), &default_prompt, 0)
                .unwrap();
        assert_eq!(with_ds_bos, vec![0, 3, 4]);
        assert_ne!(&with_ds_bos[..2], &[0, 0]);

        // 3. `<s>` and `<|begin_of_text|>` also pass `add_special_tokens = false`.
        let with_s = parse_control_prompt("<s>hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(with_s, vec![1, 3, 4]);
        let with_bot =
            parse_control_prompt("<|begin_of_text|>hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(with_bot, vec![2, 3, 4]);

        // 4. `json:` unescapes `\n` (ByteLevel `Ċ` = id 5) and `\t` (`ĉ` = id 6) cleanly
        //    and avoids double-BOS when the decoded string starts with the BOS marker.
        let json_with_bos = parse_control_prompt(
            r#"json:"<｜begin▁of▁sentence｜>a\n\tb""#,
            Some(&tok),
            &default_prompt,
            0,
        )
        .unwrap();
        assert_eq!(json_with_bos, vec![0, 7, 5, 6, 8]);

        let json_plain =
            parse_control_prompt(r#"json:"a\n\tb""#, Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(json_plain, vec![0, 7, 5, 6, 8]);

        // 5. Invalid JSON after `json:` returns an error; `tokens:` continues working.
        assert!(
            parse_control_prompt("json:{not-a-string}", Some(&tok), &default_prompt, 0).is_err()
        );
        let raw_toks =
            parse_control_prompt("tokens:0,7,8", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(raw_toks, vec![0, 7, 8]);
    }

    #[test]
    fn resolve_dsv41_spec_options_parses_pipespec_and_relaxed_suffixes() {
        use siphon_runtime::dsv41::{Dsv41SpecMode, Dsv41VerifyPolicy};

        let (m, p, ps) = resolve_dsv41_spec_options("dspark+lookup:pipespec", false, true).unwrap();
        assert_eq!(m, Dsv41SpecMode::DSparkWithLookup);
        assert_eq!(p, Dsv41VerifyPolicy::Exact);
        assert_eq!(ps, Some(true));

        let (m, p, ps) =
            resolve_dsv41_spec_options("dspark+lookup:nopipespec:relaxed=0.6", false, true)
                .unwrap();
        assert_eq!(m, Dsv41SpecMode::DSparkWithLookup);
        assert_eq!(
            p,
            Dsv41VerifyPolicy::Relaxed {
                alpha: 0.6,
                min_prob: 0.05
            }
        );
        assert_eq!(ps, Some(false));

        let (m, p, ps) = resolve_dsv41_spec_options("lookup", false, true).unwrap();
        assert_eq!(m, Dsv41SpecMode::PromptLookup);
        assert_eq!(p, Dsv41VerifyPolicy::Exact);
        assert_eq!(ps, None);
    }
}
