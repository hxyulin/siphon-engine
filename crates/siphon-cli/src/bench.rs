//! `siphon bench`: benchmark, parity-check, and perplexity/KL evaluation for Qwen 4 MoE checkpoints
//! (official BF16, official FP8-b128, and RadixArk NVFP4).

use std::path::PathBuf;

use clap::{ArgMatches, Command, CommandFactory, FromArgMatches, Parser, ValueHint};

/// Benchmark decode/prefill throughput, speculative parity, or teacher-forcing perplexity.
#[derive(Parser)]
#[command(name = "bench", args_override_self = true)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent benchmark, precision, and parity CLI switches"
)]
struct Args {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_dir: PathBuf,
    /// Optional prebuilt Laminar kernel bundle directory (manifest.json + cubins) to load instead of auto-JIT.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    kernels: Option<PathBuf>,
    /// Comma-separated prompt token IDs.
    #[arg(long, value_name = "IDS")]
    tokens: Option<String>,
    /// File containing prompt token IDs (JSON array or whitespace/comma-separated integers).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    tokens_file: Option<PathBuf>,
    /// Text prompt to encode using the checkpoint's tokenizer (Mistral 5 Tekken v15 chat format on macOS Metal).
    #[arg(long, value_name = "TEXT")]
    prompt: Option<String>,
    /// Optional system prompt used with `--prompt` (Mistral 5 Tekken v15).
    #[arg(long, value_name = "TEXT")]
    system: Option<String>,
    /// Reasoning effort level (`low`, `medium`, `high`, `xhigh`, `max`, or `none`).
    #[arg(long, value_name = "LEVEL", default_value = "high",
          value_parser = ["low", "medium", "high", "xhigh", "max", "none"])]
    reasoning_effort: String,
    /// Batch evaluation JSONL file (`{"id": ..., "prompt": ..., "system": ..., "reasoning_effort": ...}`)
    /// evaluated in a single model load with state reset between prompts (macOS Metal).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    prompts_jsonl: Option<PathBuf>,
    /// Number of tokens to generate (or decode steps per stream in `--batch` mode).
    #[arg(long, value_name = "COUNT", default_value_t = 32)]
    steps: usize,
    /// KV cache capacity in token positions per stream (defaults to max(4096, prompt_len)).
    #[arg(long, value_name = "POSITIONS")]
    capacity: Option<usize>,
    /// KV cache format (bf16, fp8, nvfp4, fp8-host, or nvfp4-host).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8", "nvfp4", "fp8-host", "nvfp4-host"])]
    kv: String,
    /// Mistral 5 routed MoE expert format (`mxfp4`, `nvfp4`, `absvq4d256`, `absvq256`, `absvq8d16`, `absvq4096`, `5090-maxq`, `5090-1m`, or `24g`).
    #[arg(long, value_name = "FORMAT", default_value = "mxfp4",
          value_parser = ["mxfp4", "nvfp4", "absvq4d256", "absvq256", "absvq8d16", "absvq4096", "5090-maxq", "5090-1m", "24g"])]
    experts: String,
    /// PLE n-gram table residency (auto, pinned, or mmap; auto uses zero-pinning SSD mmap below 48 GiB free RAM).
    #[arg(long, value_name = "MODE", default_value = "auto",
          value_parser = ["auto", "pinned", "mmap"])]
    ple: String,
    /// Offload this many tail decoder layers' routed MoE experts to pinned host RAM (0 = all GPU).
    #[arg(long, value_name = "LAYERS", default_value_t = 0)]
    offload_experts: usize,
    /// Execution strategy for offloaded routed MoE experts (`gpu-uva`, `cpu-simd`, `cpu-avx512` alias, or `hybrid` simultaneous dual-bus CPU-SIMD + GPU-UVA).
    #[arg(long, value_name = "MODE", default_value = "gpu-uva",
          value_parser = ["gpu-uva", "cpu-simd", "cpu-avx512", "hybrid"])]
    offload_experts_mode: String,
    /// Optional cap on how many offloaded layers use CPU-SIMD / dual-bus execution in `hybrid` mode
    /// (remaining offloaded tail layers use GPU UVA; omitted = all offloaded layers use dual-bus).
    #[arg(long, value_name = "LAYERS")]
    offload_cpu_layers: Option<usize>,
    /// Number of top-K routed experts per hybrid layer dispatched to host CPU SIMD concurrently
    /// with `top_k - slots` experts on GPU UVA (omitted = auto-tuned split, e.g. 6 CPU + 2 GPU).
    #[arg(long, value_name = "SLOTS")]
    offload_cpu_slots: Option<usize>,
    /// Shorthand for `--offload-experts-mode cpu-simd` (AVX-512 BF16 or AVX2+FMA).
    #[arg(long)]
    cpu_offload_experts: bool,
    /// Back QSA KV and compressed indexer caches with shared CUDA VMM GPU/host page pools.
    #[arg(long)]
    pooled: bool,
    /// GDN recurrent state format (fp16, bf16, fp8, or f32).
    #[arg(long, value_name = "FORMAT", default_value = "fp16",
          value_parser = ["f32", "fp16", "bf16", "fp8"])]
    gdn_state: String,
    /// QSA compressed indexer key cache format (bf16 or fp8; fp8 cuts GPU indexer VRAM ~1.94x).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8"])]
    indexer: String,
    /// Dense weight format (bf16, fp8, int8, nvfp4, or nvfp4-all).
    #[arg(long, value_name = "FORMAT", value_parser = ["bf16", "fp8", "int8", "nvfp4", "nvfp4-all"])]
    weights: Option<String>,
    /// Shorthand for `--weights fp8`.
    #[arg(long)]
    fp8_dense: bool,
    /// Shorthand for `--weights nvfp4`.
    #[arg(long)]
    nvfp4_dense: bool,
    /// Shorthand for `--weights nvfp4-all`.
    #[arg(long)]
    nvfp4_dense_all: bool,
    /// Quantize dense projections to FP8 while keeping sensitive HC/QSA weights in BF16.
    #[arg(long)]
    keep_sensitive_bf16: bool,
    /// LM head precision override (bf16, fp8, int8, or nvfp4).
    #[arg(long, value_name = "FORMAT", value_parser = ["bf16", "fp8", "int8", "nvfp4"])]
    lm_head: Option<String>,
    /// Enable bundled MTP speculative decoding.
    #[arg(long, overrides_with = "no_mtp")]
    mtp: bool,
    /// Disable bundled MTP speculative decoding.
    #[arg(long, overrides_with = "mtp")]
    no_mtp: bool,
    /// Maximum MTP draft steps per speculative round (implies `--mtp`).
    #[arg(long, value_name = "STEPS")]
    mtp_steps: Option<usize>,
    /// Use adaptive MTP speculative draft width + prompt lookup (default when `--mtp` is set).
    #[arg(long, overrides_with = "mtp_fixed")]
    mtp_adaptive: bool,
    /// Use fixed MTP speculative draft width without adaptive width control.
    #[arg(
        long,
        visible_alias = "no-mtp-adaptive",
        overrides_with = "mtp_adaptive"
    )]
    mtp_fixed: bool,
    /// External DFlash 2 drafter directory.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    dflash: Option<PathBuf>,
    /// Number of DFlash 2 draft tokens per round.
    #[arg(long, value_name = "STEPS")]
    dflash_steps: Option<usize>,
    /// Force causal attention for DFlash 2.
    #[arg(long, overrides_with = "dflash_bidir")]
    dflash_causal: bool,
    /// Force bidirectional attention for DFlash 2.
    #[arg(long, overrides_with = "dflash_causal")]
    dflash_bidir: bool,
    /// Sampling temperature (0.0 = greedy).
    #[arg(
        long,
        visible_alias = "temperature",
        value_name = "FLOAT",
        default_value_t = 0.0
    )]
    temp: f32,
    /// Nucleus sampling top-p.
    #[arg(long, value_name = "FLOAT", default_value_t = 0.95)]
    top_p: f32,
    /// Minimum probability threshold relative to the top token (`min_p`, 0.0 disables).
    #[arg(long, value_name = "FLOAT", default_value_t = 0.0)]
    min_p: f32,
    /// Top-k sampling cutoff.
    #[arg(long, value_name = "COUNT", default_value_t = 20)]
    top_k: u32,
    /// RNG seed for stochastic sampling.
    #[arg(long, value_name = "SEED", default_value_t = 42)]
    seed: u64,
    /// Runtime output-space directional ablation file (`edit.safetensors`).
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath)]
    abliterate: Option<PathBuf>,
    /// Multiplier applied to `--abliterate` per-tensor strengths.
    #[arg(long, value_name = "SCALE", default_value_t = 1.0)]
    abliterate_scale: f32,
    /// Concurrent decode streams (`1` = single stream, `2..=256` = batched decode).
    #[arg(long, value_name = "COUNT", default_value_t = 1)]
    batch: usize,
    /// Verify 100% bit-exact parity between batched decode and single-stream decode.
    #[arg(long)]
    check_batch_parity: bool,
    /// Verify 100% bit-exact greedy and coupled-sampling parity between speculative and plain decode.
    #[arg(long)]
    check_parity: bool,
    /// Dump prefill F32 logits to this binary file.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    dump_logits: Option<PathBuf>,
    /// Run teacher-forcing perplexity, entropy, and optional KL evaluation.
    #[arg(long)]
    eval_ppl: bool,
    /// Stream exact F32 full-vocabulary log-probs to this file (implies `--eval-ppl`).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    save_ref_logprobs: Option<PathBuf>,
    /// Compare against a saved F32 full-vocabulary log-probs reference file (implies `--eval-ppl`).
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    compare_ref_logprobs: Option<PathBuf>,
    /// Write JSON evaluation summary to this file.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
    json_out: Option<PathBuf>,
}

/// Defines the `siphon bench` subcommand.
#[must_use]
pub fn command() -> Command {
    Args::command()
}

/// Runs `siphon bench` for arguments parsed by [`command`].
///
/// # Errors
///
/// Returns an error if arguments are invalid, CUDA is unavailable, or execution fails.
pub fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let args = Args::from_arg_matches_mut(&mut matches)?;
    siphon_runtime::jit::set_kernel_bundle_dir(args.kernels.clone());
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        cuda::run(args)
    }
    #[cfg(target_os = "macos")]
    {
        metal::run(&args)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = args;
        anyhow::bail!("siphon bench requires Linux/Windows (CUDA) or macOS (Apple Silicon Metal)")
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use std::{
        fs::{self, File},
        io::{BufRead as _, BufReader, BufWriter, Read as _, Write as _},
        path::Path,
        time::Instant,
    };

    use anyhow::{Context as _, Result, bail};
    use serde::{Deserialize, Serialize};
    use siphon::{Mistral5Config, TekkenTokenizer, tekken::EOS_ID};
    use siphon_runtime::metal::{
        Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MetalModel, Mistral5MoePrecision,
        mistral5::DEFAULT_PREFILL_CHUNK, sample_logits,
    };

    use super::Args;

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

    fn parse_tokens_file(path: &Path) -> Result<Vec<u32>> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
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

    struct RunStats {
        tokens: Vec<u32>,
        prefill_ms: f64,
        decode_ms: f64,
        stop_reason: &'static str,
        mtp_rounds: usize,
        mtp_drafted: usize,
        mtp_accepted: usize,
    }

    #[expect(clippy::too_many_arguments, reason = "benchmark runner parameters")]
    fn run_one(
        model: &mut Mistral5MetalModel,
        prompt_ids: &[u32],
        steps: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        mut rng: u64,
        mtp_draft_steps: usize,
    ) -> Result<RunStats> {
        model.reset();
        let use_mtp = mtp_draft_steps > 0 && model.has_mtp();
        let t_pre = Instant::now();
        let mut next_tok = if use_mtp {
            model.prefill_mtp(prompt_ids, temp, top_p, min_p, &mut rng)?
        } else {
            let first_logits = model.prefill(prompt_ids)?;
            sample_logits(first_logits, temp, top_p, min_p, &mut rng)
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
                let res = model.step_mtp(next_tok, k, temp, top_p, min_p, &mut rng)?;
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
                let logits = model.step(next_tok)?;
                next_tok = sample_logits(logits, temp, top_p, min_p, &mut rng);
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

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "exact full-vocabulary FP64 teacher-forcing PPL and KL evaluation on macOS Metal"
    )]
    fn run_eval_ppl(
        model: &mut Mistral5MetalModel,
        tokens: &[u32],
        save_ref: Option<&Path>,
        compare_ref: Option<&Path>,
    ) -> Result<()> {
        if tokens.len() < 2 {
            bail!("--eval-ppl requires at least 2 prompt tokens");
        }
        model.reset();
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
                model.prefill(&tokens[..1])?
            } else {
                model.step(tokens[i])?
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

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "CLI benchmark and batch evaluation loop for macOS Metal in one entrypoint"
    )]
    pub(super) fn run(args: &Args) -> Result<()> {
        if siphon::detect_model_arch(&args.model_dir).ok() == Some(siphon::ModelArch::MuseGlimmer) {
            return run_muse_glimmer(args);
        }
        if !Mistral5Config::is_mistral5_dir(&args.model_dir) {
            bail!(
                "macOS Metal `siphon bench` currently supports Mistral 5 and Muse Glimmer 1.5; {} is neither",
                args.model_dir.display()
            );
        }

        let cfg = Mistral5Config::load(&args.model_dir)?;
        let tok = TekkenTokenizer::load(&args.model_dir)?;
        let default_effort = if args.reasoning_effort == "none" {
            None
        } else {
            Some(args.reasoning_effort.as_str())
        };
        let dense_precision = if args.weights.as_deref() == Some("int8") {
            Mistral5DensePrecision::Int8
        } else if args.fp8_dense || args.weights.as_deref() == Some("fp8") {
            Mistral5DensePrecision::Mxfp8
        } else {
            Mistral5DensePrecision::Bf16
        };
        let quant_manifest =
            siphon_runtime::absvq::SiphonQuantManifest::load_optional(&args.model_dir)?;
        let kv_precision = if args.kv == "nvfp4-host" {
            Mistral5KvPrecision::Nvfp4Host
        } else if args.kv == "nvfp4" {
            Mistral5KvPrecision::Nvfp4
        } else {
            quant_manifest
                .as_ref()
                .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
        };
        let moe_precision = Mistral5MoePrecision::from_cli_str(&args.experts);
        let mtp_enabled = !args.no_mtp && (args.mtp || args.mtp_steps.is_some());

        // Determine capacity ahead of loading weights.
        if let Some(batch_path) = &args.prompts_jsonl {
            let file = File::open(batch_path)
                .with_context(|| format!("opening {}", batch_path.display()))?;
            let mut rows = Vec::new();
            for line in BufReader::new(file).lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                rows.push(
                    serde_json::from_str::<BatchPromptRow>(trimmed).with_context(|| {
                        format!("parsing JSONL row in {}", batch_path.display())
                    })?,
                );
            }
            let capacity = args.capacity.unwrap_or(8192).max(args.steps + 2048);
            eprintln!("Model: {}", cfg.summary_line());
            let mut model = Mistral5MetalModel::load_with_options(
                &args.model_dir,
                capacity,
                DEFAULT_PREFILL_CHUNK,
                dense_precision,
                kv_precision,
                moe_precision,
            )?;
            let mtp_draft_steps = if mtp_enabled {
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
                if args.eval_ppl
                    || args.save_ref_logprobs.is_some()
                    || args.compare_ref_logprobs.is_some()
                {
                    return run_eval_ppl(
                        &mut model,
                        &prompt_ids,
                        args.save_ref_logprobs.as_deref(),
                        args.compare_ref_logprobs.as_deref(),
                    );
                }

                let stats = run_one(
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

        let is_eval_ppl = args.eval_ppl
            || args.save_ref_logprobs.is_some()
            || args.compare_ref_logprobs.is_some();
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
        let mut model = Mistral5MetalModel::load_with_options(
            &args.model_dir,
            capacity,
            DEFAULT_PREFILL_CHUNK,
            dense_precision,
            kv_precision,
            moe_precision,
        )?;
        let mtp_draft_steps = if mtp_enabled {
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

        if args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some()
        {
            return run_eval_ppl(
                &mut model,
                &prompt_ids,
                args.save_ref_logprobs.as_deref(),
                args.compare_ref_logprobs.as_deref(),
            );
        }

        let stats = run_one(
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
            let plain = run_one(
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

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "complete macOS Metal Muse Glimmer 1.5 benchmark, parity check, and PPL eval"
    )]
    fn run_muse_glimmer(args: &Args) -> Result<()> {
        use siphon::{BatchModel, SamplingParams, muse_glimmer::format_single_turn_prompt};
        use siphon_runtime::metal::{MuseGlimmerKvMode, MuseGlimmerMetalModel, sample_logits};
        use tokenizers::Tokenizer;

        let tok_path = args.model_dir.join("tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", tok_path.display()))?;

        let prompt_ids: Vec<u32> = if let Some(ref s) = args.tokens {
            s.split(',')
                .filter(|x| !x.trim().is_empty())
                .map(|x| x.trim().parse::<u32>())
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            let prompt_text = args
                .prompt
                .as_deref()
                .unwrap_or("Write a concise Python function to compute the nth Fibonacci number using matrix exponentiation.");
            let formatted = format_single_turn_prompt(
                args.system.as_deref(),
                prompt_text,
                Some(&args.reasoning_effort),
            );
            let enc = tok
                .encode(formatted, false)
                .map_err(|e| anyhow::anyhow!("encoding prompt: {e}"))?;
            enc.get_ids().to_vec()
        };

        let kv_mode = if args.kv == "bf16" {
            MuseGlimmerKvMode::Bf16
        } else {
            MuseGlimmerKvMode::Nvfp4
        };
        let batch = args.batch.clamp(1, 8);
        let capacity = args
            .capacity
            .unwrap_or_else(|| ((prompt_ids.len() + args.steps + 64) * batch).max(4096));

        let mut model = MuseGlimmerMetalModel::new_batched(
            &args.model_dir,
            if batch > 1 {
                None
            } else {
                args.dflash.as_deref()
            },
            kv_mode,
            capacity,
            batch,
        )?;
        println!("Model: {}", model.config().summary_line());
        println!(
            "Device: {} | KV: {:?} | DFlash-2: {} | Batch: {} | Weights: {:.2} GiB | Prompt: {} tok | Steps: {} | Capacity: {}",
            model.device_name(),
            model.kv_mode(),
            if batch > 1 {
                "off (batch)"
            } else {
                args.dflash
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("off")
            },
            batch,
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
        let stop_ids = model.config().stop_token_ids.clone();

        // Teacher-forcing PPL evaluation if requested
        if args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some()
        {
            let t0 = Instant::now();
            let all_logits = model.prefill_all_logits(&prompt_ids)?;
            let vocab = model.config().vocab_size;
            let n_pos = prompt_ids.len().saturating_sub(1);
            let mut nll_sum = 0.0_f64;
            for p in 0..n_pos {
                let row = &all_logits[p * vocab..(p + 1) * vocab];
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

        // Plain vs DFlash-2 parity verification if `--check-parity`
        if args.check_parity && model.has_dflash() {
            let parity_steps = args.steps.min(64);
            let mut rng_a = args.seed;
            let mut plain_toks = Vec::with_capacity(parity_steps);
            let first_logits = model.prefill(&prompt_ids)?;
            let mut next = sample_logits(&first_logits, 0.0, 1.0, 0.0, &mut rng_a);
            plain_toks.push(next);
            for _ in 1..parity_steps {
                next = model.step_greedy(next)?;
                plain_toks.push(next);
            }

            model.reset();
            let mut rng_b = args.seed;
            let mut spec_toks = Vec::with_capacity(parity_steps);
            let first_logits_s = model.prefill(&prompt_ids)?;
            let mut anchor = sample_logits(&first_logits_s, 0.0, 1.0, 0.0, &mut rng_b);
            spec_toks.push(anchor);
            let mut total_acc = 0usize;
            let mut total_prop = 0usize;
            while spec_toks.len() < parity_steps {
                let res = model.step_dflash2(anchor, &greedy_sampling, &mut rng_b)?;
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
                (spec_toks.len().saturating_sub(1)) as f64 / ((total_prop as f64 / 15.0).max(1.0)),
            );
            model.reset();
        }

        if batch > 1 {
            let slots: Vec<usize> = (0..batch).collect();
            let samplings = vec![sampling; batch];
            let t_pre = Instant::now();
            let mut cur = Vec::with_capacity(batch);
            for s in 0..batch {
                cur.push(model.prefill_slot(s, &prompt_ids, sampling)?);
            }
            let pre_dt = t_pre.elapsed().as_secs_f64();
            let total_pre = prompt_ids.len() * batch;
            println!(
                "Batch Prefill (B={batch}): {total_pre} tok in {pre_dt:.3}s ({:.1} tok/s)",
                total_pre as f64 / pre_dt.max(1e-9),
            );

            let decode_steps = args.steps.saturating_sub(1);
            let mut slot0_toks = Vec::with_capacity(args.steps);
            slot0_toks.push(cur[0]);
            let t_dec = Instant::now();
            for _ in 0..decode_steps {
                cur = model.step_batch_tokens(&slots, &cur, &samplings)?;
                slot0_toks.push(cur[0]);
            }
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let total_dec = decode_steps * batch;
            let agg_tps = total_dec as f64 / dec_dt.max(1e-9);
            let per_stream_tps = decode_steps as f64 / dec_dt.max(1e-9);
            let ms_per_step = (dec_dt * 1e3) / decode_steps.max(1) as f64;
            println!(
                "Batch Decode (B={batch}): {total_dec} tok ({decode_steps} steps) in {dec_dt:.3}s | {agg_tps:.2} tok/s total | {per_stream_tps:.2} tok/s/stream | {ms_per_step:.2} ms/step",
            );
            if args.check_parity {
                let mut ref_model = MuseGlimmerMetalModel::new(
                    &args.model_dir,
                    None,
                    kv_mode,
                    (prompt_ids.len() + args.steps + 64).max(4096),
                )?;
                let mut rng_r = args.seed;
                let l0 = ref_model.prefill(&prompt_ids)?;
                let mut ref_toks = Vec::with_capacity(args.steps);
                let mut c = sample_logits(&l0, 0.0, 1.0, 0.0, &mut rng_r);
                ref_toks.push(c);
                for _ in 0..decode_steps {
                    c = ref_model.step_greedy(c)?;
                    ref_toks.push(c);
                }
                let matches = slot0_toks
                    .iter()
                    .zip(&ref_toks)
                    .filter(|(a, b)| a == b)
                    .count();
                println!(
                    "Batch Parity (slot 0 vs B=1 greedy): {matches}/{} exact matches",
                    slot0_toks.len()
                );
            }
            let text = tok
                .decode(&slot0_toks, true)
                .unwrap_or_else(|_| format!("{slot0_toks:?}"));
            println!("--- Slot 0 Output ---\n{text}");
            return Ok(());
        }

        // Timed Prefill + Decode
        let mut rng = args.seed;
        let t_pre = Instant::now();
        let first_logits = model.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = Vec::with_capacity(args.steps);
        let mut cur = sample_logits(
            &first_logits,
            sampling.temperature,
            sampling.top_p,
            sampling.min_p,
            &mut rng,
        );
        generated.push(cur);

        let t_dec = Instant::now();
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        let mut rounds = 0usize;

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
                    sample_logits(
                        logits,
                        sampling.temperature,
                        sampling.top_p,
                        sampling.min_p,
                        &mut rng,
                    )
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
        if let Ok(text) = tok.decode(&generated, false) {
            println!("--- Output ---\n{text}\n--------------");
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda {
    use std::{fs, path::Path, time::Instant};

    use anyhow::{Context as _, bail, ensure};
    use siphon::{
        Checkpoint, Mistral5Config, Qwen4Config, TekkenTokenizer,
        models::qwen4::{
            Qwen4CapacityPlan, Qwen4PlanInputs, Qwen4PooledPlan, available_host_ram_bytes,
        },
        tekken::EOS_ID,
    };
    use siphon_runtime::{
        Gpu,
        mistral5::{
            DEFAULT_PREFILL_CHUNK as M5_DEFAULT_PREFILL_CHUNK, Mistral5CudaModel,
            Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MoePrecision,
            sample_logits as m5_sample_logits,
        },
        ops::{qwen4::Qwen4Ops, sample::Sampling},
        qwen4::{
            DEFAULT_QWEN4_DFLASH2_DRAFT, DEFAULT_QWEN4_DRAFT, EvalOptions, MAX_QWEN4_BATCH_VERIFY,
            MAX_QWEN4_VERIFY, Qwen4Abliteration, Qwen4DensePrecision, Qwen4Dflash2Weights,
            Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode, Qwen4KvPools, Qwen4LmHeadPrecision,
            Qwen4Model, Qwen4OffloadMode, Qwen4PleResidency, Qwen4Weights,
        },
        vmm::{PagePool, granularity as vmm_granularity, host_granularity as vmm_host_granularity},
    };

    use super::Args;

    fn parse_tokens_file(path: &Path) -> anyhow::Result<Vec<u32>> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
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

    struct M5RunStats {
        tokens: Vec<u32>,
        prefill_ms: f64,
        decode_ms: f64,
        stop_reason: &'static str,
        mtp_rounds: usize,
        mtp_drafted: usize,
        mtp_accepted: usize,
    }

    #[expect(clippy::too_many_arguments, reason = "benchmark runner parameters")]
    fn run_m5_one(
        model: &mut Mistral5CudaModel,
        prompt_ids: &[u32],
        steps: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        mut rng: u64,
        mtp_draft_steps: usize,
    ) -> anyhow::Result<M5RunStats> {
        model.reset()?;
        let use_mtp = mtp_draft_steps > 0 && model.has_mtp();
        let t_pre = Instant::now();
        let mut next_tok = if use_mtp {
            model.prefill_mtp(prompt_ids, temp, top_p, min_p, &mut rng)?
        } else {
            let first_logits = model.prefill(prompt_ids)?;
            m5_sample_logits(first_logits, temp, top_p, min_p, &mut rng)
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(steps);
        generated.push(next_tok);
        let mut stop_reason = "length";
        if next_tok == EOS_ID || steps <= 1 {
            return Ok(M5RunStats {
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
                let res = model.step_mtp(next_tok, k, temp, top_p, min_p, &mut rng)?;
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
                let logits = model.step(next_tok)?;
                next_tok = m5_sample_logits(logits, temp, top_p, min_p, &mut rng);
                generated.push(next_tok);
                if next_tok == EOS_ID {
                    stop_reason = "eos";
                    break;
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(M5RunStats {
            tokens: generated,
            prefill_ms,
            decode_ms,
            stop_reason,
            mtp_rounds,
            mtp_drafted,
            mtp_accepted,
        })
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "exact full-vocabulary FP64 teacher-forcing PPL and KL evaluation on CUDA"
    )]
    fn run_m5_eval_ppl(
        model: &mut Mistral5CudaModel,
        tokens: &[u32],
        save_ref: Option<&Path>,
        compare_ref: Option<&Path>,
    ) -> anyhow::Result<()> {
        if tokens.len() < 2 {
            anyhow::bail!("--eval-ppl requires at least 2 prompt tokens");
        }
        model.reset()?;
        let mut writer = match save_ref {
            Some(p) => Some(std::io::BufWriter::new(
                fs::File::create(p).with_context(|| format!("creating {}", p.display()))?,
            )),
            None => None,
        };
        let mut reader = match compare_ref {
            Some(p) => Some(std::io::BufReader::new(
                fs::File::open(p).with_context(|| format!("opening {}", p.display()))?,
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
                model.prefill(&tokens[..1])?
            } else {
                model.step(tokens[i])?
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
                use std::io::Write as _;
                for &lp32 in &lp_buf {
                    w.write_all(&lp32.to_le_bytes())?;
                }
            }
            if let Some(r) = reader.as_mut() {
                use std::io::Read as _;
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
            use std::io::Write as _;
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

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "standalone CUDA Mistral 5 benchmark & MTP parity entrypoint"
    )]
    fn run_mistral5_cuda(args: &Args) -> anyhow::Result<()> {
        let cfg = Mistral5Config::load(&args.model_dir)?;
        let tok = TekkenTokenizer::load(&args.model_dir)?;
        let precision = match args.weights.as_deref() {
            Some("bf16") => Mistral5DensePrecision::Bf16,
            Some("int8") => Mistral5DensePrecision::Int8,
            _ => Mistral5DensePrecision::Mxfp8,
        };
        let quant_manifest =
            siphon_runtime::absvq::SiphonQuantManifest::load_optional(&args.model_dir)?;
        let kv_precision = if args.kv == "nvfp4-host" {
            Mistral5KvPrecision::Nvfp4Host
        } else if args.kv == "nvfp4" {
            Mistral5KvPrecision::Nvfp4
        } else {
            quant_manifest
                .as_ref()
                .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
        };
        let moe_precision = Mistral5MoePrecision::from_cli_str(&args.experts);

        let is_eval_ppl = args.eval_ppl
            || args.save_ref_logprobs.is_some()
            || args.compare_ref_logprobs.is_some();
        let prompt_ids: Vec<u32> = if let Some(path) = &args.tokens_file {
            parse_tokens_file(path)?
        } else if let Some(raw) = &args.tokens {
            raw.split(',')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    p.parse::<u32>()
                        .with_context(|| format!("parsing token {p:?}"))
                })
                .collect::<anyhow::Result<Vec<_>>>()?
        } else {
            let prompt_text = args
                .prompt
                .as_deref()
                .unwrap_or("What is 2 + 2? Answer concisely.");
            if is_eval_ppl && args.reasoning_effort == "none" && args.system.is_none() {
                let mut ids = vec![1u32];
                ids.extend(tok.encode_text(prompt_text));
                ids
            } else {
                let effort = (!args.reasoning_effort.eq_ignore_ascii_case("none")
                    && !args.reasoning_effort.eq_ignore_ascii_case("off"))
                .then_some(args.reasoning_effort.as_str());
                tok.encode_chat(args.system.as_deref(), prompt_text, effort)
            }
        };

        let capacity = args
            .capacity
            .unwrap_or(8192)
            .max(prompt_ids.len() + args.steps + 16)
            .max(1024);
        let max_chunk = if capacity >= 131_072 {
            64
        } else {
            M5_DEFAULT_PREFILL_CHUNK.min(capacity)
        };
        let mut model = Mistral5CudaModel::load_with_options(
            0,
            &args.model_dir,
            capacity,
            max_chunk,
            precision,
            kv_precision,
            moe_precision,
        )?;
        let mtp_draft_steps = if model.has_mtp() && !args.no_mtp {
            args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
        } else {
            0
        };
        println!(
            "Mistral 5 CUDA: {} | {} | dense={:?} | kv={:?} | moe={:?} | mtp_k={} | weights={:.2} GiB | prompt={} tok | steps={}",
            cfg.summary_line(),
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
            return run_m5_eval_ppl(
                &mut model,
                &prompt_ids,
                args.save_ref_logprobs.as_deref(),
                args.compare_ref_logprobs.as_deref(),
            );
        }

        let stats = run_m5_one(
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
        let decode_steps = gen_ids.len().saturating_sub(1);
        let prefill_tok_s = if stats.prefill_ms > 0.0 {
            prompt_ids.len() as f64 / (stats.prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if stats.decode_ms > 0.0 && decode_steps > 0 {
            decode_steps as f64 / (stats.decode_ms / 1000.0)
        } else {
            0.0
        };
        let text = tok.decode(&gen_ids, true);

        println!(
            "Prefill: {} tokens in {:.2} ms ({prefill_tok_s:.1} tok/s)",
            prompt_ids.len(),
            stats.prefill_ms
        );
        println!(
            "Decode:  {decode_steps} tokens in {:.2} ms ({decode_tok_s:.2} tok/s, stop={})",
            stats.decode_ms, stats.stop_reason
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
            let plain = run_m5_one(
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
                bail!(
                    "MTP parity mismatch! mtp={:?} vs plain={:?}",
                    &gen_ids[..gen_ids.len().min(32)],
                    &plain.tokens[..plain.tokens.len().min(32)]
                );
            }
        }
        println!("--- Output ---\n{text}\n--------------");
        if let Some(path) = &args.json_out {
            let summary = serde_json::json!({
                "model": cfg.summary_line(),
                "device": model.device_name(),
                "prompt_tokens": prompt_ids.len(),
                "generated_tokens": gen_ids.len(),
                "prefill_ms": stats.prefill_ms,
                "prefill_tok_s": prefill_tok_s,
                "decode_ms": stats.decode_ms,
                "decode_tok_s": decode_tok_s,
                "stop_reason": stats.stop_reason,
                "generated_ids": gen_ids,
                "text": text,
            });
            fs::write(path, serde_json::to_string_pretty(&summary)?)
                .with_context(|| format!("writing {}", path.display()))?;
        }
        Ok(())
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "CLI benchmark, parity, and teacher-forcing evaluation loop in one entrypoint"
    )]
    pub(super) fn run(args: Args) -> anyhow::Result<()> {
        if siphon::detect_model_arch(&args.model_dir).ok() == Some(siphon::ModelArch::MuseGlimmer) {
            return run_muse_glimmer_cuda(&args);
        }
        if Mistral5Config::is_mistral5_dir(&args.model_dir) {
            return run_mistral5_cuda(&args);
        }
        // Default prompt: "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>"
        let mut jit_prewarm = siphon_runtime::jit::ModelJitPrewarm::spawn(&args.model_dir);
        let prompt: Vec<u32> = if let Some(path) = &args.tokens_file {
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
            vec![
                248_045, 846, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 248_046, 198, 248_045,
                74_455, 198, 248_068,
            ]
        };
        ensure!(!prompt.is_empty(), "prompt cannot be empty");

        let steps = args.steps;
        let capacity = args.capacity.unwrap_or_else(|| 4096.max(prompt.len()));
        let kv_mode: Qwen4KvMode = args.kv.parse()?;
        let ple_residency: Qwen4PleResidency = args.ple.parse()?;
        let offload_mode = if args.cpu_offload_experts {
            Qwen4OffloadMode::CpuAvx512
        } else {
            Qwen4OffloadMode::parse(
                &args.offload_experts_mode,
                args.offload_cpu_slots,
                args.offload_cpu_layers,
            )
        };
        let gdn_state_mode: Qwen4GdnStateMode = args.gdn_state.parse()?;
        let indexer_mode: Qwen4IndexerMode = args.indexer.parse()?;
        let fp8_dense =
            args.fp8_dense || args.keep_sensitive_bf16 || args.weights.as_deref() == Some("fp8");
        let int8_dense = args.weights.as_deref() == Some("int8");
        let nvfp4_dense_all = args.nvfp4_dense_all || args.weights.as_deref() == Some("nvfp4-all");
        let nvfp4_dense =
            args.nvfp4_dense || nvfp4_dense_all || args.weights.as_deref() == Some("nvfp4");
        let keep_sensitive_bf16 = args.keep_sensitive_bf16;

        let mut dflash_dir = args.dflash;
        let dflash_steps = args.dflash_steps.unwrap_or(DEFAULT_QWEN4_DFLASH2_DRAFT);
        let dflash_causal = if args.dflash_causal {
            Some(true)
        } else if args.dflash_bidir {
            Some(false)
        } else {
            None
        };
        let mtp_steps = args.mtp_steps.unwrap_or(DEFAULT_QWEN4_DRAFT);
        let mtp_adaptive = !args.mtp_fixed;
        let eval_ppl = args.eval_ppl
            || args.save_ref_logprobs.is_some()
            || args.compare_ref_logprobs.is_some();
        let mut use_mtp = !args.no_mtp
            && (args.mtp || args.mtp_steps.is_some() || args.mtp_adaptive || args.mtp_fixed);
        if args.check_parity && dflash_dir.is_none() {
            use_mtp = true;
        }
        if dflash_dir.is_some() {
            use_mtp = false;
        }
        if eval_ppl {
            use_mtp = false;
            dflash_dir = None;
        }

        let gpu = Gpu::new(0)?;
        let config = Qwen4Config::load(&args.model_dir)?;
        let top_k_experts = config.num_experts_per_tok;
        let t0 = Instant::now();
        let checkpoint = Checkpoint::open(&args.model_dir)?;
        let quant_dense = fp8_dense || int8_dense || nvfp4_dense;
        let lm_head_precision = match args.lm_head.as_deref() {
            Some("nvfp4") => Qwen4LmHeadPrecision::Nvfp4,
            Some("int8") => Qwen4LmHeadPrecision::Int8,
            Some("fp8") => Qwen4LmHeadPrecision::Fp8,
            Some("bf16") => Qwen4LmHeadPrecision::Bf16,
            _ if int8_dense => Qwen4LmHeadPrecision::Int8,
            _ if quant_dense => Qwen4LmHeadPrecision::Fp8,
            _ => Qwen4LmHeadPrecision::Bf16,
        };
        let need_ops_for_load = quant_dense
            || lm_head_precision != Qwen4LmHeadPrecision::Bf16
            || use_mtp
            || dflash_dir.is_some();
        let ops = if need_ops_for_load {
            if let Some(prewarm) = jit_prewarm.take() {
                let _ = prewarm.finish()?;
            }
            Some(Qwen4Ops::load(gpu.context())?)
        } else {
            None
        };
        let dense_precision = if nvfp4_dense_all {
            Qwen4DensePrecision::Nvfp4All
        } else if nvfp4_dense {
            Qwen4DensePrecision::Nvfp4
        } else if int8_dense {
            Qwen4DensePrecision::Int8All
        } else if !fp8_dense {
            Qwen4DensePrecision::Bf16
        } else if keep_sensitive_bf16 {
            Qwen4DensePrecision::Fp8KeepSensitive
        } else {
            Qwen4DensePrecision::Fp8All
        };
        let dense_tag = match dense_precision {
            Qwen4DensePrecision::Bf16 => "",
            Qwen4DensePrecision::Fp8All => "+fp8-dense",
            Qwen4DensePrecision::Fp8KeepSensitive => "+fp8-dense-safe",
            Qwen4DensePrecision::Int8All => "+int8-dense",
            Qwen4DensePrecision::Nvfp4 => "+nvfp4-dense",
            Qwen4DensePrecision::Nvfp4All => "+nvfp4-dense-all",
        };
        let mut weights = Qwen4Weights::load_with_offload_mode(
            &checkpoint,
            &config,
            gpu.stream(),
            ops.as_ref(),
            dense_precision,
            lm_head_precision,
            ple_residency,
            args.offload_experts,
            offload_mode,
        )?;
        let mut dflash_weights = if let Some(dir) = &dflash_dir {
            Some(Qwen4Dflash2Weights::load(dir, &config, gpu.stream())?)
        } else {
            None
        };
        let is_dmtp = dflash_weights
            .as_ref()
            .is_some_and(Qwen4Dflash2Weights::is_dmtp);
        let load_mtp = use_mtp || is_dmtp;
        if load_mtp {
            let loaded = weights.load_mtp(
                &checkpoint,
                &config,
                ops.as_ref().expect("ops loaded"),
                gpu.stream(),
            )?;
            ensure!(loaded, "checkpoint does not contain bundled MTP weights");
        }
        if quant_dense {
            let ops_ref = ops.as_ref().expect("ops loaded");
            if load_mtp {
                if int8_dense {
                    weights.quantize_mtp_int8_decode(ops_ref, gpu.stream())?;
                } else {
                    weights.quantize_mtp_fp8_decode(ops_ref, gpu.stream())?;
                }
            }
            if let Some(dfw) = &mut dflash_weights {
                dfw.quantize_fp8_decode(ops_ref, gpu.stream())?;
            }
        }
        gpu.stream().synchronize()?;
        if let Some(prewarm) = jit_prewarm.take() {
            let _ = prewarm.finish()?;
        }
        // Release load-time Qwen4Ops before Qwen4Model loads its own, and return temporary
        // weight-quantization pool slabs (~970 MiB) to CUDA before allocating KV caches.
        drop(ops);
        gpu.trim_mem_pool()?;
        let load_s = t0.elapsed().as_secs_f64();
        let format_label = weights.format_label();
        let resolved_dflash_causal = dflash_causal
            .unwrap_or_else(|| dflash_weights.as_ref().is_some_and(|dfw| dfw.is_causal));
        let draft_tag = if is_dmtp {
            if resolved_dflash_causal {
                "+DMTP(causal)"
            } else {
                "+DMTP"
            }
        } else if dflash_weights.is_some() {
            if resolved_dflash_causal {
                "+DFlash2(causal)"
            } else {
                "+DFlash2"
            }
        } else if use_mtp {
            "+MTP"
        } else {
            ""
        };
        let lm_head_label = if weights.has_nvfp4_lm_head() {
            "nvfp4"
        } else if weights.lm_head.is_int8() {
            "int8"
        } else if weights.lm_head.is_fp8() {
            "fp8"
        } else {
            "bf16"
        };
        let lm_head_tag = if weights.has_nvfp4_lm_head() {
            "+lm-head-nvfp4"
        } else if weights.lm_head.is_int8() {
            "+lm-head-int8"
        } else {
            ""
        };
        let ple_label = weights
            .layers
            .iter()
            .find_map(|lw| lw.ple.as_ref().map(|p| p.ngram_table.label()))
            .unwrap_or("none");
        let offload_tag = match weights.offloaded_expert_layers() {
            0 => String::new(),
            n => format!("+offload-{n}L({})", offload_mode.label()),
        };
        let mem = gpu.memory()?;
        eprintln!(
            "loaded Qwen4-35B-A3B [{format_label}{dense_tag}{lm_head_tag}{draft_tag}{offload_tag}, ple={ple_label}] in {load_s:.2}s | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            mem.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let abliteration = if let Some(path) = &args.abliterate {
            Some(Qwen4Abliteration::load(
                gpu.stream(),
                path,
                &config,
                args.abliterate_scale,
            )?)
        } else {
            None
        };
        let kv_pools = if args.pooled {
            let kv_host_per_layer = kv_mode.host_bytes_per_pos_per_layer(&config);
            let kv_vram_per_layer =
                kv_mode.vram_bytes_per_pos_per_layer_with_indexer(&config, indexer_mode);
            let (gpu_page, _) = vmm_granularity(gpu.context())?;
            let host_page = if kv_host_per_layer > 0 {
                vmm_host_granularity(gpu.context())?.0
            } else {
                gpu_page
            };
            let host_budget = if kv_host_per_layer > 0 {
                available_host_ram_bytes().map(Qwen4CapacityPlan::default_host_kv_budget)
            } else {
                None
            };
            let gdn_elem_bytes = match gdn_state_mode {
                Qwen4GdnStateMode::F32 => 4,
                Qwen4GdnStateMode::Fp8 => 1,
                Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => 2,
            };
            let plan = Qwen4PooledPlan::estimate(
                &config,
                &Qwen4PlanInputs {
                    available_vram: mem.free,
                    margin: 256usize << 20,
                    scratch_reserve: if use_mtp || dflash_weights.is_some() {
                        960usize << 20
                    } else {
                        512usize << 20
                    },
                    requested_streams: args.batch.max(1),
                    requested_capacity: Some(capacity),
                    has_mtp: use_mtp,
                    kv_vram_bytes_per_pos_per_layer: kv_vram_per_layer,
                    default_cap_limit: capacity,
                    gdn_state_elem_bytes: gdn_elem_bytes,
                },
                kv_host_per_layer,
                host_budget,
                gpu_page,
                host_page,
            );
            let gpu_pool = PagePool::new_device_lazy(gpu.context(), plan.gpu_pool_pages)?;
            let host_pool = if kv_host_per_layer > 0 && plan.host_pool_pages > 0 {
                Some(PagePool::new_host_lazy(
                    gpu.context(),
                    plan.host_pool_pages,
                )?)
            } else {
                None
            };
            eprintln!(
                "VMM KV pools: {} pooled tokens across {} streams (max {}/stream | GPU pool {:.2} GiB [{} pages], host pool {:.2} GiB lazy [{} pages])",
                plan.pooled_tokens,
                plan.streams,
                plan.slot_capacity,
                plan.gpu_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                plan.gpu_pool_pages,
                plan.host_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                plan.host_pool_pages,
            );
            Some(Qwen4KvPools {
                gpu: gpu_pool,
                host: host_pool,
            })
        } else {
            None
        };
        let mut model = Qwen4Model::new_with_pools_and_indexer(
            &gpu,
            config,
            weights,
            capacity,
            kv_mode,
            gdn_state_mode,
            indexer_mode,
            kv_pools,
        )?;
        if use_mtp {
            model.set_mtp_adaptive(mtp_adaptive);
        }
        if let Some(dfw) = dflash_weights {
            model.attach_dflash2(&gpu, dfw, resolved_dflash_causal)?;
        }
        if let Some(edit) = abliteration {
            let active = edit.active_layers;
            let kb = edit.device_bytes() as f64 / 1024.0;
            let sc = edit.scale;
            model.attach_abliteration(Some(edit))?;
            eprintln!("attached abliteration edit: {active} layers, scale={sc:.3} ({kb:.1} KiB)");
        }
        let mem2 = gpu.memory()?;
        let cpu_layers = model.cpu_offload_layers();
        let cpu_tag = match (model.cpu_offload_info(), model.cpu_offload_isa()) {
            (Some((threads, slots)), Some(isa)) => {
                let gpu_slots = top_k_experts.saturating_sub(slots);
                if gpu_slots > 0 {
                    format!(", dual-bus={threads}t/{slots}cpu+{gpu_slots}uva({isa}, {cpu_layers}L)")
                } else {
                    format!(", cpu-moe={threads}t/{slots}exp({isa}, {cpu_layers}L)")
                }
            }
            (Some((threads, slots)), None) => {
                format!(", cpu-moe={threads}t/{slots}exp({cpu_layers}L)")
            }
            (None, _) => String::new(),
        };
        eprintln!(
            "allocated model state (cap={capacity}, kv={}, gdn={}, idx={}{cpu_tag}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            kv_mode.label(),
            gdn_state_mode.label(),
            indexer_mode.label(),
            mem2.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        if eval_ppl {
            let eval_opts = EvalOptions {
                save_ref_logprobs: args.save_ref_logprobs.as_deref(),
                compare_ref_logprobs: args.compare_ref_logprobs.as_deref(),
            };
            let t_eval = Instant::now();
            let res = model.eval_sequence(&prompt, &eval_opts)?;
            let eval_ms = t_eval.elapsed().as_secs_f64() * 1e3;
            let tok_per_s = (res.num_positions as f64) / (eval_ms * 1e-3);

            eprintln!(
                "eval [{format_label}{dense_tag} gdn={}]: {} positions in {eval_ms:.2} ms ({tok_per_s:.1} tok/s) | \
                 NLL={:.6} PPL={:.6} H={:.6} top1_acc={:.2}%",
                gdn_state_mode.label(),
                res.num_positions,
                res.mean_nll,
                res.ppl,
                res.mean_entropy,
                res.top1_acc * 100.0,
            );
            if let Some(cmp) = &res.comparison {
                eprintln!(
                    "  vs ref: PPL_ref={:.6} PPL_test={:.6} delta_PPL={:+.6} delta_NLL={:+.6} | \
                     KL(ref||test)={:.6} KL(test||ref)={:.6} JSD={:.6} | \
                     top1_agree={:.2}% top5_hit={:.2}% | |dNLL| mean={:.5} p95={:.5} max={:.5}",
                    cmp.ref_ppl,
                    res.ppl,
                    cmp.delta_ppl,
                    cmp.delta_nll,
                    cmp.kl_fwd,
                    cmp.kl_rev,
                    cmp.jsd,
                    cmp.top1_agree * 100.0,
                    cmp.top5_hit * 100.0,
                    cmp.mean_abs_nll_diff,
                    cmp.p95_abs_nll_diff,
                    cmp.max_abs_nll_diff,
                );
            }

            let comparison_json = res.comparison.as_ref().map(|cmp| {
                serde_json::json!({
                    "ref_mean_nll": cmp.ref_mean_nll,
                    "ref_ppl": cmp.ref_ppl,
                    "delta_ppl": cmp.delta_ppl,
                    "delta_nll": cmp.delta_nll,
                    "ref_mean_entropy": cmp.ref_mean_entropy,
                    "kl_fwd": cmp.kl_fwd,
                    "kl_rev": cmp.kl_rev,
                    "jsd": cmp.jsd,
                    "top1_agree": cmp.top1_agree,
                    "top5_hit": cmp.top5_hit,
                    "mean_abs_nll_diff": cmp.mean_abs_nll_diff,
                    "p95_abs_nll_diff": cmp.p95_abs_nll_diff,
                    "max_abs_nll_diff": cmp.max_abs_nll_diff,
                })
            });
            let report = serde_json::json!({
                "model_dir": args.model_dir.display().to_string(),
                "format": format_label,
                "fp8_dense": fp8_dense,
                "nvfp4_dense": nvfp4_dense,
                "nvfp4_dense_all": nvfp4_dense_all,
                "gdn_state": gdn_state_mode.label(),
                "indexer": indexer_mode.label(),
                "lm_head": lm_head_label,
                "tokens": prompt.len(),
                "num_positions": res.num_positions,
                "mean_nll": res.mean_nll,
                "ppl": res.ppl,
                "mean_entropy": res.mean_entropy,
                "top1_acc": res.top1_acc,
                "eval_ms": eval_ms,
                "tok_per_s": tok_per_s,
                "comparison": comparison_json,
            });
            let pretty = serde_json::to_string_pretty(&report)?;
            println!("{pretty}");
            if let Some(path) = args.json_out {
                fs::write(&path, format!("{pretty}\n"))
                    .with_context(|| format!("writing JSON report to {}", path.display()))?;
            }
            return Ok(());
        }

        if args.check_parity {
            let check_dflash = model.has_dflash2();
            let draft_k = if check_dflash {
                dflash_steps
            } else {
                mtp_steps
            };
            let kind = if check_dflash { "DFlash2" } else { "MTP" };

            let mut plain = Vec::with_capacity(steps);
            let mut tok = model.prefill(&prompt)?;
            plain.push(tok);
            for _ in 1..steps {
                tok = model.step(tok)?;
                plain.push(tok);
            }
            model.reset()?;
            let mut spec = Vec::with_capacity(steps);
            let mut tok = model.prefill(&prompt)?;
            spec.push(tok);
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;
            let mut rounds = 0usize;
            while spec.len() < steps {
                let res = if check_dflash {
                    model.spec_step_dflash2(tok, draft_k, Sampling::GREEDY)?
                } else {
                    model.spec_step(tok, draft_k, Sampling::GREEDY)?
                };
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                rounds += 1;
                tok = *res.tokens.last().expect("non-empty spec tokens");
                spec.extend_from_slice(&res.tokens);
            }
            spec.truncate(steps);
            let mismatch = plain.iter().zip(spec.iter()).position(|(a, b)| a != b);
            eprintln!(
                "{kind} greedy parity ({steps} tokens, K={draft_k}): rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), tok/round={:.2}",
                100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                ((steps - 1) as f64) / (rounds.max(1) as f64),
            );
            if let Some(pos) = mismatch {
                bail!(
                    "{kind} greedy mismatch at token {pos}: plain={} vs spec={}\nplain={:?}\nspec={:?}",
                    plain[pos],
                    spec[pos],
                    &plain[..plain.len().min(pos + 8)],
                    &spec[..spec.len().min(pos + 8)],
                );
            }
            eprintln!("GREEDY PARITY OK: 100% bit-exact match across all {steps} tokens!");

            // Also verify coupled Gumbel-max sampling parity for both DFlash 2 and bundled MTP.
            {
                let sample_steps = steps.min(32);
                let sampling = Sampling::new(0.7, 20, 0.95, 0.0, 42)?;
                model.reset()?;
                let mut plain_s = Vec::with_capacity(sample_steps);
                let mut tok = model.prefill_sampled(&prompt, sampling)?;
                plain_s.push(tok);
                for _ in 1..sample_steps {
                    tok = model.step_sampled(tok, sampling)?;
                    plain_s.push(tok);
                }
                model.reset()?;
                let mut spec_s = Vec::with_capacity(sample_steps);
                let mut tok = model.prefill_sampled(&prompt, sampling)?;
                spec_s.push(tok);
                let mut s_drafted = 0usize;
                let mut s_accepted = 0usize;
                let mut s_rounds = 0usize;
                while spec_s.len() < sample_steps {
                    let res = if check_dflash {
                        model.spec_step_dflash2(tok, draft_k, sampling)?
                    } else {
                        model.spec_step(tok, draft_k, sampling)?
                    };
                    s_drafted += res.drafted;
                    s_accepted += res.accepted;
                    s_rounds += 1;
                    tok = *res.tokens.last().expect("non-empty spec tokens");
                    spec_s.extend_from_slice(&res.tokens);
                }
                spec_s.truncate(sample_steps);
                let smismatch = plain_s.iter().zip(spec_s.iter()).position(|(a, b)| a != b);
                eprintln!(
                    "{kind} coupled-sampling parity ({sample_steps} tokens, K={draft_k}, T=0.7): rounds={s_rounds}, accepted={s_accepted}/{s_drafted} ({:.1}%), tok/round={:.2}",
                    100.0 * (s_accepted as f64) / (s_drafted.max(1) as f64),
                    ((sample_steps - 1) as f64) / (s_rounds.max(1) as f64),
                );
                if let Some(pos) = smismatch {
                    bail!(
                        "{kind} coupled-sampling mismatch at token {pos}: plain={} vs spec={}\nplain={:?}\nspec={:?}",
                        plain_s[pos],
                        spec_s[pos],
                        &plain_s[..plain_s.len().min(pos + 8)],
                        &spec_s[..spec_s.len().min(pos + 8)],
                    );
                }
                eprintln!(
                    "COUPLED SAMPLING PARITY OK: 100% bit-exact match across all {sample_steps} tokens!"
                );
            }
            model.reset()?;
        }

        if args.check_batch_parity || args.batch > 1 {
            let b = args.batch.max(2);
            let batch_spec = use_mtp && model.has_mtp();
            let batch_k = if batch_spec {
                let max_k = (MAX_QWEN4_BATCH_VERIFY / b).saturating_sub(1);
                ensure!(
                    max_k >= 1,
                    "batch B={b} exceeds MAX_QWEN4_BATCH_VERIFY/2 ({})",
                    MAX_QWEN4_BATCH_VERIFY / 2
                );
                let k = args.mtp_steps.unwrap_or(3.min(max_k));
                ensure!(
                    b * (k + 1) <= MAX_QWEN4_BATCH_VERIFY,
                    "batch B={b} x (K+1)={} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})",
                    k + 1
                );
                model.reserve_batch_spec(b, k)?;
                k
            } else {
                model.reserve_batch(b)?;
                0
            };
            let mem_b = gpu.memory()?;
            if batch_spec {
                eprintln!(
                    "reserved batch-spec B={b} K={batch_k} (verify_rows={}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
                    b * (batch_k + 1),
                    mem_b.free as f64 / (1024.0 * 1024.0 * 1024.0),
                    mem_b.total as f64 / (1024.0 * 1024.0 * 1024.0),
                    mem_b.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            } else {
                eprintln!(
                    "reserved batch B={b} | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
                    mem_b.free as f64 / (1024.0 * 1024.0 * 1024.0),
                    mem_b.total as f64 / (1024.0 * 1024.0 * 1024.0),
                    mem_b.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            let mut slot_prompts: Vec<Vec<u32>> = Vec::with_capacity(b);
            for s in 0..b {
                let mut p = prompt.clone();
                for k in 0..=s {
                    p.push(1000 + u32::try_from((s * 37 + k * 13) % 4096)?);
                }
                slot_prompts.push(p);
            }

            if args.check_batch_parity {
                let parity_steps = steps.min(32);
                let mut refs: Vec<Vec<u32>> = Vec::with_capacity(b);
                for p in &slot_prompts {
                    model.reset()?;
                    let mut seq = Vec::with_capacity(parity_steps);
                    let mut tok = model.prefill(p)?;
                    seq.push(tok);
                    for _ in 1..parity_steps {
                        tok = model.step(tok)?;
                        seq.push(tok);
                    }
                    refs.push(seq);
                }

                let slots: Vec<usize> = (0..b).collect();
                let samplings = vec![Sampling::GREEDY; b];
                let mut cur = Vec::with_capacity(b);
                let mut got: Vec<Vec<u32>> =
                    (0..b).map(|_| Vec::with_capacity(parity_steps)).collect();
                for (s, p) in slot_prompts.iter().enumerate() {
                    let first = model.prefill_slot(s, p, Sampling::GREEDY)?;
                    cur.push(first);
                    got[s].push(first);
                }
                if batch_spec {
                    let mut total_drafted = 0usize;
                    let mut total_accepted = 0usize;
                    let mut rounds = 0usize;
                    while got.iter().any(|g| g.len() < parity_steps) {
                        let step_out = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                        rounds += 1;
                        for (s, r) in step_out.into_iter().enumerate() {
                            total_drafted += r.drafted;
                            total_accepted += r.accepted;
                            cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                            got[s].extend_from_slice(&r.tokens);
                        }
                    }
                    for s in 0..b {
                        got[s].truncate(parity_steps);
                        ensure!(
                            got[s] == refs[s],
                            "batch-spec greedy parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                            got[s],
                            refs[s]
                        );
                    }
                    eprintln!(
                        "batch-spec greedy parity PASS: B={b} K={batch_k} x {parity_steps} steps ({rounds} rounds, acc={total_accepted}/{total_drafted} = {:.1}%) 100% bit-exact",
                        100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                    );

                    // Coupled sampling parity (T=0.7) for batched speculative decoding.
                    let s_steps = parity_steps.min(24);
                    let samp = Sampling::new(0.7, 20, 0.95, 0.0, 42)?;
                    let mut refs_s: Vec<Vec<u32>> = Vec::with_capacity(b);
                    for p in &slot_prompts {
                        model.reset()?;
                        let mut seq = Vec::with_capacity(s_steps);
                        let mut tok = model.prefill_sampled(p, samp)?;
                        seq.push(tok);
                        for _ in 1..s_steps {
                            tok = model.step_sampled(tok, samp)?;
                            seq.push(tok);
                        }
                        refs_s.push(seq);
                    }
                    let samplings_s = vec![samp; b];
                    let mut cur_s = Vec::with_capacity(b);
                    let mut got_s: Vec<Vec<u32>> =
                        (0..b).map(|_| Vec::with_capacity(s_steps)).collect();
                    for (s, p) in slot_prompts.iter().enumerate() {
                        let first = model.prefill_slot(s, p, samp)?;
                        cur_s.push(first);
                        got_s[s].push(first);
                    }
                    let mut s_drafted = 0usize;
                    let mut s_accepted = 0usize;
                    let mut s_rounds = 0usize;
                    while got_s.iter().any(|g| g.len() < s_steps) {
                        let step_out =
                            model.step_batch_spec(&slots, &cur_s, batch_k, &samplings_s)?;
                        s_rounds += 1;
                        for (s, r) in step_out.into_iter().enumerate() {
                            s_drafted += r.drafted;
                            s_accepted += r.accepted;
                            cur_s[s] = *r.tokens.last().expect("non-empty spec tokens");
                            got_s[s].extend_from_slice(&r.tokens);
                        }
                    }
                    for s in 0..b {
                        got_s[s].truncate(s_steps);
                        ensure!(
                            got_s[s] == refs_s[s],
                            "batch-spec coupled-sampling parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                            got_s[s],
                            refs_s[s]
                        );
                    }
                    eprintln!(
                        "batch-spec coupled-sampling parity PASS: B={b} K={batch_k} x {s_steps} steps T=0.7 ({s_rounds} rounds, acc={s_accepted}/{s_drafted} = {:.1}%) 100% bit-exact",
                        100.0 * (s_accepted as f64) / (s_drafted.max(1) as f64),
                    );
                } else {
                    for _ in 1..parity_steps {
                        cur = model.step_batch(&slots, &cur, &samplings)?;
                        for (s, &tok) in cur.iter().enumerate() {
                            got[s].push(tok);
                        }
                    }
                    for s in 0..b {
                        ensure!(
                            got[s] == refs[s],
                            "batch parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                            got[s],
                            refs[s]
                        );
                    }
                    eprintln!(
                        "batch parity PASS: B={b} x {parity_steps} steps (heterogeneous prompts) 100% bit-exact"
                    );
                }
            }

            if args.batch > 1 {
                let slots: Vec<usize> = (0..b).collect();
                let batch_sampling = if args.temp > 0.0 {
                    Sampling::new(args.temp, args.top_k, args.top_p, 0.0, args.seed)?
                } else {
                    Sampling::GREEDY
                };
                let samplings = vec![batch_sampling; b];
                // Keep real prompts intact for speculative throughput (appending random tokens
                // after `<think>` breaks natural continuation and acceptance rates). Parity
                // checks above still exercise fully heterogeneous per-slot prompt lengths.
                let bench_prompts: Vec<&[u32]> = if batch_spec {
                    vec![prompt.as_slice(); b]
                } else {
                    slot_prompts.iter().map(Vec::as_slice).collect()
                };
                let t_pre = Instant::now();
                let mut cur = Vec::with_capacity(b);
                for (s, p) in bench_prompts.iter().enumerate() {
                    cur.push(model.prefill_slot(s, p, batch_sampling)?);
                }
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                let total_pre_toks: usize = bench_prompts.iter().map(|p| p.len()).sum();
                eprintln!(
                    "batch prefill B={b} ({total_pre_toks} tokens) in {pre_ms:.2} ms ({:.1} tok/s)",
                    (total_pre_toks as f64) / (pre_ms * 1e-3),
                );
                if batch_spec {
                    if steps > 1 {
                        // Warm up batched MTP + batched verify CUDA graphs.
                        let res = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                        for (s, r) in res.into_iter().enumerate() {
                            cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                        }
                    }
                    let target_total = steps.saturating_sub(2) * b;
                    let mut emitted_total = 0usize;
                    let mut drafted_total = 0usize;
                    let mut accepted_total = 0usize;
                    let mut rounds = 0usize;
                    let t_dec = Instant::now();
                    while emitted_total < target_total {
                        let res = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                        rounds += 1;
                        for (s, r) in res.into_iter().enumerate() {
                            emitted_total += r.tokens.len();
                            drafted_total += r.drafted;
                            accepted_total += r.accepted;
                            cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                        }
                    }
                    let dec_s = t_dec.elapsed().as_secs_f64();
                    if rounds > 0 {
                        let ms_per_round = (dec_s * 1e3) / (rounds as f64);
                        let tok_per_round = (emitted_total as f64) / ((rounds * b) as f64);
                        let acc_pct =
                            100.0 * (accepted_total as f64) / (drafted_total.max(1) as f64);
                        eprintln!(
                            "batch spec decode B={b} K={batch_k}: {rounds} rounds ({emitted_total} toks, acc={accepted_total}/{drafted_total} {acc_pct:.1}%, {tok_per_round:.2} tok/round/stream) in {:.2} ms ({:.1} tok/s total, {:.1} tok/s/stream, {ms_per_round:.2} ms/round)",
                            dec_s * 1e3,
                            (emitted_total as f64) / dec_s,
                            (emitted_total as f64) / (dec_s * (b as f64)),
                        );
                    }
                } else {
                    if steps > 1 {
                        cur = model.step_batch(&slots, &cur, &samplings)?;
                    }
                    let timed_steps = steps.saturating_sub(2);
                    let t_dec = Instant::now();
                    for _ in 0..timed_steps {
                        cur = model.step_batch(&slots, &cur, &samplings)?;
                    }
                    let dec_s = t_dec.elapsed().as_secs_f64();
                    if timed_steps > 0 {
                        let total_toks = timed_steps * b;
                        let ms_per_step = (dec_s * 1e3) / (timed_steps as f64);
                        eprintln!(
                            "batch decode B={b}: {timed_steps} steps ({total_toks} toks) in {:.2} ms ({:.1} tok/s total, {:.1} tok/s/stream, {ms_per_step:.2} ms/step)",
                            dec_s * 1e3,
                            (total_toks as f64) / dec_s,
                            (timed_steps as f64) / dec_s,
                        );
                    }
                }
                return Ok(());
            }
            model.reset()?;
        }

        let sampling = if args.temp > 0.0 {
            Sampling::new(args.temp, args.top_k, args.top_p, 0.0, args.seed)?
        } else {
            Sampling::GREEDY
        };

        let t_pre = Instant::now();
        let mut next = if sampling.is_greedy() {
            model.prefill(&prompt)?
        } else {
            model.prefill_sampled(&prompt, sampling)?
        };
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "prefill {} tokens in {pre_ms:.2} ms ({:.1} tok/s) -> first token {next}",
            prompt.len(),
            (prompt.len() as f64) / (pre_ms * 1e-3),
        );

        if let Some(path) = args.dump_logits {
            let logits = model.logits_f32()?;
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(&path, &bytes)
                .with_context(|| format!("writing logits to {}", path.display()))?;
            let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("top-5 prefill logits: {:?}", &indexed[..5]);
        }

        let mut generated = Vec::with_capacity(steps);
        generated.push(next);

        if model.has_dflash2() {
            model.warmup_dflash2_graphs(dflash_steps, sampling)?;
            if generated.len() < steps {
                let res = model.spec_step_dflash2(next, dflash_steps, sampling)?;
                next = *res.tokens.last().expect("non-empty spec tokens");
                generated.extend_from_slice(&res.tokens);
            }
            let start_len = generated.len();
            let t_dec = Instant::now();
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;
            let mut rounds = 0usize;
            while generated.len() < steps {
                let res = model.spec_step_dflash2(next, dflash_steps, sampling)?;
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                rounds += 1;
                next = *res.tokens.last().expect("non-empty spec tokens");
                generated.extend_from_slice(&res.tokens);
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let timed_toks = generated.len().saturating_sub(start_len);
            if timed_toks > 0 {
                eprintln!(
                    "DFlash2 decode (K={dflash_steps}, causal={resolved_dflash_causal}): {timed_toks} toks in {:.2} ms ({:.1} tok/s, {:.2} ms/tok) | rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), avg={:.2} tok/round",
                    dec_s * 1e3,
                    (timed_toks as f64) / dec_s,
                    (dec_s * 1e3) / (timed_toks as f64),
                    100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                    (timed_toks as f64) / (rounds.max(1) as f64),
                );
            }
            generated.truncate(steps);
        } else if use_mtp {
            model.warmup_mtp_graphs(mtp_steps, sampling)?;
            if generated.len() < steps {
                let res = model.spec_step(next, mtp_steps, sampling)?;
                next = *res.tokens.last().expect("non-empty spec tokens");
                generated.extend_from_slice(&res.tokens);
            }
            let start_len = generated.len();
            let t_dec = Instant::now();
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;
            let mut rounds = 0usize;
            let mut k_hist = [0usize; MAX_QWEN4_VERIFY];
            while generated.len() < steps {
                let res = model.spec_step(next, mtp_steps, sampling)?;
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                k_hist[res.drafted.min(MAX_QWEN4_VERIFY - 1)] += 1;
                rounds += 1;
                next = *res.tokens.last().expect("non-empty spec tokens");
                generated.extend_from_slice(&res.tokens);
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let timed_toks = generated.len().saturating_sub(start_len);
            if timed_toks > 0 {
                let mode_tag = if mtp_adaptive { "adaptive" } else { "fixed" };
                eprintln!(
                    "MTP decode (K_max={mtp_steps}, {mode_tag}): {timed_toks} toks in {:.2} ms ({:.1} tok/s, {:.2} ms/tok) | rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), avg_k={:.2}, avg={:.2} tok/round",
                    dec_s * 1e3,
                    (timed_toks as f64) / dec_s,
                    (dec_s * 1e3) / (timed_toks as f64),
                    100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                    (total_drafted as f64) / (rounds.max(1) as f64),
                    (timed_toks as f64) / (rounds.max(1) as f64),
                );
                if mtp_adaptive && let Some(st) = model.mtp_adaptive_stats() {
                    let hist_str = k_hist
                        .iter()
                        .enumerate()
                        .filter(|&(_, &c)| c > 0)
                        .map(|(k, &c)| format!("{k}:{c}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    eprintln!(
                        "  MTP adaptive: k_hist=[{hist_str}] | timing(ms): dec1={:.2} v2={:.2} slope={:.2} draft={:.2} commit={:.2} | rate={:.3} tok/ms",
                        st.t_decode_1_ms,
                        st.t_verify_base_ms,
                        st.t_verify_slope_ms,
                        st.t_draft_ms,
                        st.t_phase_c_ms,
                        st.global_tok_per_ms,
                    );
                }
                if let Some(lu) = model.prompt_lookup_stats()
                    && lu.rounds > 0
                {
                    eprintln!(
                        "  Prompt lookup: rounds={}, accepted={}/{} ({:.1}%)",
                        lu.rounds,
                        lu.accepted,
                        lu.drafted,
                        100.0 * (lu.accepted as f64) / (lu.drafted.max(1) as f64),
                    );
                }
                if let Some((branched, wins)) = model.mtp_tree_stats()
                    && branched > 0
                {
                    eprintln!(
                        "  Tree leaf: branched={branched}, leaf_wins={wins} ({:.1}%)",
                        100.0 * (wins as f64) / (branched as f64),
                    );
                }
            }
            generated.truncate(steps);
        } else {
            if steps > 1 {
                next = model.step_sampled(next, sampling)?;
                generated.push(next);
            }

            let t_dec = Instant::now();
            for _ in 2..steps {
                next = model.step_sampled(next, sampling)?;
                generated.push(next);
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let timed_steps = steps.saturating_sub(2);
            if timed_steps > 0 {
                eprintln!(
                    "decode {timed_steps} steps in {:.2} ms ({:.1} tok/s, {:.2} ms/tok)",
                    dec_s * 1e3,
                    (timed_steps as f64) / dec_s,
                    (dec_s * 1e3) / (timed_steps as f64),
                );
            }
        }
        println!(
            "generated_ids={}",
            generated
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        Ok(())
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "complete NVIDIA CUDA Muse Glimmer 1.5 benchmark, parity check, and PPL eval"
    )]
    fn run_muse_glimmer_cuda(args: &Args) -> anyhow::Result<()> {
        use siphon::{SamplingParams, muse_glimmer::format_single_turn_prompt};
        use siphon_runtime::muse_glimmer::{
            MuseGlimmerCudaModel, MuseGlimmerKvMode, sample_logits_host,
        };
        use tokenizers::Tokenizer;

        let tok_path = args.model_dir.join("tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", tok_path.display()))?;

        let prompt_ids: Vec<u32> = if let Some(ref path) = args.tokens_file {
            parse_tokens_file(path)?
        } else if let Some(ref s) = args.tokens {
            s.split(',')
                .filter(|x| !x.trim().is_empty())
                .map(|x| x.trim().parse::<u32>())
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            let prompt_text = args
                .prompt
                .as_deref()
                .unwrap_or("Write a concise Python function to compute the nth Fibonacci number using matrix exponentiation.");
            let formatted = format_single_turn_prompt(
                args.system.as_deref(),
                prompt_text,
                Some(&args.reasoning_effort),
            );
            let enc = tok
                .encode(formatted, false)
                .map_err(|e| anyhow::anyhow!("encoding prompt: {e}"))?;
            enc.get_ids().to_vec()
        };

        let kv_mode = if args.kv == "bf16" {
            MuseGlimmerKvMode::Bf16
        } else {
            MuseGlimmerKvMode::Nvfp4
        };
        let batch = if args.check_batch_parity {
            args.batch.max(2)
        } else {
            args.batch.max(1)
        };
        let capacity = args
            .capacity
            .unwrap_or_else(|| ((prompt_ids.len() + args.steps + 64) * batch).max(4096));

        let mut model = MuseGlimmerCudaModel::new_batched(
            &args.model_dir,
            args.dflash.as_deref(),
            kv_mode,
            capacity,
            batch,
        )?;
        println!("Model: {}", model.config().summary_line());
        println!(
            "Device: {} | KV: {:?} | DFlash-2: {} | Batch: {} | Weights: {:.2} GiB | Prompt: {} tok | Steps: {} | Capacity: {}",
            model.device_name(),
            model.kv_mode(),
            args.dflash
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("off"),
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
        let stop_ids = model.config().stop_token_ids.clone();

        if args.check_batch_parity || batch > 1 {
            use siphon::BatchModel as _;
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
                // Build heterogeneous prompts by taking distinct prefixes/extensions of `prompt_ids`.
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
                    anyhow::ensure!(
                        got_seqs[s] == ref_seqs[s],
                        "Muse Glimmer batch parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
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
                let first = model.prefill_slot(s, &prompt_ids, samp)?;
                cur_toks.push(first);
            }
            let pre_s = t_pre.elapsed().as_secs_f64();

            let t_dec = Instant::now();
            for _ in 1..steps {
                cur_toks = model.step_batch(&slots, &cur_toks, &samplings)?;
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            for s in 0..b {
                model.release_slot(s);
            }
            let total_gen = b * steps.saturating_sub(1);
            let agg_tps = total_gen as f64 / dec_s.max(1e-9);
            let per_stream = agg_tps / b as f64;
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
                per_stream,
                dec_s * 1000.0 / steps.saturating_sub(1).max(1) as f64,
            );
            return Ok(());
        }

        if args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some()
        {
            let t0 = Instant::now();
            let all_logits = model.prefill_all_logits(&prompt_ids)?;
            let vocab = model.config().vocab_size;
            let n_pos = prompt_ids.len().saturating_sub(1);
            let mut nll_sum = 0.0_f64;
            for p in 0..n_pos {
                let row = &all_logits[p * vocab..(p + 1) * vocab];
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
            let first_logits = model.prefill(&prompt_ids)?;
            let mut next = sample_logits_host(&first_logits, &greedy_sampling, &mut rng_a);
            plain_toks.push(next);
            for _ in 1..parity_steps {
                next = model.step_greedy(next)?;
                plain_toks.push(next);
            }

            model.reset();
            let mut rng_b = args.seed;
            let mut spec_toks = Vec::with_capacity(parity_steps);
            let first_logits_s = model.prefill(&prompt_ids)?;
            let mut anchor = sample_logits_host(&first_logits_s, &greedy_sampling, &mut rng_b);
            spec_toks.push(anchor);
            let mut total_acc = 0usize;
            let mut total_prop = 0usize;
            while spec_toks.len() < parity_steps {
                let res = model.step_dflash2(anchor, &greedy_sampling, &mut rng_b)?;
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
                (spec_toks.len().saturating_sub(1)) as f64 / ((total_prop as f64 / 15.0).max(1.0)),
            );
            model.reset();
        }

        let mut rng = args.seed;
        let t_pre = Instant::now();
        let first_logits = model.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = Vec::with_capacity(args.steps);
        let mut cur = sample_logits_host(&first_logits, &sampling, &mut rng);
        generated.push(cur);

        let t_dec = Instant::now();
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        let mut rounds = 0usize;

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
        if let Ok(text) = tok.decode(&generated, false) {
            println!("--- Output ---\n{text}\n--------------");
        }
        Ok(())
    }
}
