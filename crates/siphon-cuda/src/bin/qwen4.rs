//! CLI runner, benchmark, and perplexity/KL evaluator for Qwen 4 MoE checkpoints
//! (official BF16, official FP8-b128, and RadixArk NVFP4).

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen4 requires Linux with CUDA");
}

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    linux::run()
}

#[cfg(target_os = "linux")]
mod linux {
    use std::{
        env, fs,
        path::{Path, PathBuf},
        time::Instant,
    };

    use anyhow::{Context as _, bail, ensure};
    use siphon::{Checkpoint, Qwen4Config};
    use siphon_cuda::{
        Gpu,
        ops::{qwen4::Qwen4Ops, sample::Sampling},
        qwen4::{
            DEFAULT_QWEN4_DFLASH2_DRAFT, DEFAULT_QWEN4_DRAFT, EvalOptions, MAX_QWEN4_DRAFT,
            Qwen4Abliteration, Qwen4DensePrecision, Qwen4Dflash2Weights, Qwen4GdnStateMode,
            Qwen4KvMode, Qwen4LmHeadPrecision, Qwen4Model, Qwen4Weights,
        },
    };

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

    #[expect(
        clippy::too_many_lines,
        reason = "CLI argument parsing, eval mode, and benchmark loop in one entrypoint"
    )]
    pub(super) fn run() -> anyhow::Result<()> {
        let mut args = env::args().skip(1);
        let Some(model_dir) = args.next().map(PathBuf::from) else {
            bail!(
                "usage: qwen4 <model-dir> [--tokens 1,2,3 | --tokens-file <path>] [--steps 64] \
                 [--capacity 4096] [--kv bf16|fp8|fp8-host] [--gdn-state f32|fp16|bf16] \
                 [--fp8-dense | --nvfp4-dense | --nvfp4-dense-all] \
                 [--keep-sensitive-bf16] [--lm-head bf16|fp8|nvfp4] [--mtp | --no-mtp] \
                 [--mtp-steps 7] [--mtp-adaptive | --mtp-fixed] [--dflash <dir>] \
                 [--dflash-steps 7] [--dflash-causal] \
                 [--temp 0.0] [--top-p 0.95] [--top-k 20] [--seed 42] \
                 [--abliterate <edit.safetensors>] [--abliterate-scale 1.0] \
                 [--batch <N>] [--check-batch-parity] \
                 [--check-parity] [--dump-logits <path>] [--eval-ppl] \
                 [--save-ref-logprobs <path>] [--compare-ref-logprobs <path>] [--json-out <path>]"
            );
        };

        // Default prompt: "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>"
        let mut prompt: Vec<u32> = vec![
            248_045, 846, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 248_046, 198, 248_045, 74_455,
            198, 248_068,
        ];
        let mut steps: usize = 32;
        let mut capacity_opt: Option<usize> = None;
        let mut kv_mode = Qwen4KvMode::Bf16;
        let mut gdn_state_mode = Qwen4GdnStateMode::default();
        let mut dump_logits: Option<PathBuf> = None;
        let mut fp8_dense = false;
        let mut nvfp4_dense = false;
        let mut nvfp4_dense_all = false;
        let mut keep_sensitive_bf16 = false;
        let mut lm_head_mode: Option<String> = None;
        let mut use_mtp = false;
        let mut mtp_steps: usize = DEFAULT_QWEN4_DRAFT;
        let mut mtp_adaptive = true;
        let mut dflash_dir: Option<PathBuf> = None;
        let mut dflash_steps: usize = DEFAULT_QWEN4_DFLASH2_DRAFT;
        let mut dflash_causal: Option<bool> = None;
        let mut temperature: f32 = 0.0;
        let mut top_p: f32 = 0.95;
        let mut top_k: u32 = 20;
        let mut seed: u64 = 42;
        let mut abliterate_path: Option<PathBuf> = None;
        let mut abliterate_scale: f32 = 1.0;
        let mut check_parity = false;
        let mut batch_size: usize = 1;
        let mut check_batch_parity = false;
        let mut eval_ppl = false;
        let mut save_ref_logprobs: Option<PathBuf> = None;
        let mut compare_ref_logprobs: Option<PathBuf> = None;
        let mut json_out: Option<PathBuf> = None;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--tokens" => {
                    let s = args
                        .next()
                        .context("--tokens requires a comma-separated list")?;
                    prompt = s
                        .split(',')
                        .filter(|p| !p.is_empty())
                        .map(|p| {
                            p.parse::<u32>()
                                .with_context(|| format!("parsing token {p:?}"))
                        })
                        .collect::<Result<_, _>>()?;
                }
                "--tokens-file" => {
                    let p = PathBuf::from(args.next().context("--tokens-file requires a path")?);
                    prompt = parse_tokens_file(&p)?;
                }
                "--steps" => {
                    steps = args.next().context("--steps requires a number")?.parse()?;
                }
                "--capacity" => {
                    capacity_opt = Some(
                        args.next()
                            .context("--capacity requires a number")?
                            .parse()?,
                    );
                }
                "--kv" => {
                    let s = args
                        .next()
                        .context("--kv requires bf16, fp8, or fp8-host")?;
                    kv_mode = match s.as_str() {
                        "bf16" => Qwen4KvMode::Bf16,
                        "fp8" => Qwen4KvMode::Fp8,
                        "fp8-host" => Qwen4KvMode::Fp8Host,
                        other => {
                            bail!("unknown --kv format {other:?} (expected bf16, fp8, or fp8-host)")
                        }
                    };
                }
                "--gdn-state" => {
                    let s = args
                        .next()
                        .context("--gdn-state requires f32, fp16, or bf16")?;
                    gdn_state_mode = match s.as_str() {
                        "f32" => Qwen4GdnStateMode::F32,
                        "fp16" => Qwen4GdnStateMode::Fp16,
                        "bf16" => Qwen4GdnStateMode::Bf16,
                        other => {
                            bail!(
                                "unknown --gdn-state format {other:?} (expected f32, fp16, or bf16)"
                            )
                        }
                    };
                }
                "--dump-logits" => {
                    dump_logits = Some(PathBuf::from(
                        args.next().context("--dump-logits requires a path")?,
                    ));
                }
                "--fp8-dense" => {
                    fp8_dense = true;
                }
                "--nvfp4-dense" => {
                    nvfp4_dense = true;
                }
                "--nvfp4-dense-all" => {
                    nvfp4_dense = true;
                    nvfp4_dense_all = true;
                }
                "--keep-sensitive-bf16" => {
                    fp8_dense = true;
                    keep_sensitive_bf16 = true;
                }
                "--lm-head" => {
                    let s = args
                        .next()
                        .context("--lm-head requires bf16, fp8, or nvfp4")?;
                    ensure!(
                        matches!(s.as_str(), "bf16" | "fp8" | "nvfp4"),
                        "unknown --lm-head format {s:?} (expected bf16, fp8, or nvfp4)"
                    );
                    lm_head_mode = Some(s);
                }
                "--mtp" => {
                    use_mtp = true;
                }
                "--no-mtp" => {
                    use_mtp = false;
                }
                "--mtp-steps" => {
                    use_mtp = true;
                    mtp_steps = args
                        .next()
                        .context("--mtp-steps requires a number")?
                        .parse()?;
                }
                "--mtp-adaptive" => {
                    use_mtp = true;
                    mtp_adaptive = true;
                }
                "--mtp-fixed" | "--no-mtp-adaptive" => {
                    use_mtp = true;
                    mtp_adaptive = false;
                }
                "--dflash" => {
                    dflash_dir = Some(PathBuf::from(
                        args.next().context("--dflash requires a directory path")?,
                    ));
                }
                "--dflash-steps" => {
                    dflash_steps = args
                        .next()
                        .context("--dflash-steps requires a number")?
                        .parse()?;
                }
                "--dflash-causal" => {
                    dflash_causal = Some(true);
                }
                "--dflash-bidir" => {
                    dflash_causal = Some(false);
                }
                "--temp" | "--temperature" => {
                    temperature = args.next().context("--temp requires a float")?.parse()?;
                }
                "--top-p" => {
                    top_p = args.next().context("--top-p requires a float")?.parse()?;
                }
                "--top-k" => {
                    top_k = args.next().context("--top-k requires a number")?.parse()?;
                }
                "--seed" => {
                    seed = args.next().context("--seed requires a number")?.parse()?;
                }
                "--abliterate" => {
                    abliterate_path = Some(PathBuf::from(
                        args.next()
                            .context("--abliterate requires a path to edit.safetensors")?,
                    ));
                }
                "--abliterate-scale" => {
                    abliterate_scale = args
                        .next()
                        .context("--abliterate-scale requires a float")?
                        .parse()?;
                }
                "--check-parity" => {
                    check_parity = true;
                }
                "--batch" => {
                    batch_size = args.next().context("--batch requires a number")?.parse()?;
                }
                "--check-batch-parity" => {
                    check_batch_parity = true;
                }
                "--eval-ppl" => {
                    eval_ppl = true;
                }
                "--save-ref-logprobs" => {
                    eval_ppl = true;
                    save_ref_logprobs = Some(PathBuf::from(
                        args.next().context("--save-ref-logprobs requires a path")?,
                    ));
                }
                "--compare-ref-logprobs" => {
                    eval_ppl = true;
                    compare_ref_logprobs = Some(PathBuf::from(
                        args.next()
                            .context("--compare-ref-logprobs requires a path")?,
                    ));
                }
                "--json-out" => {
                    json_out = Some(PathBuf::from(
                        args.next().context("--json-out requires a path")?,
                    ));
                }
                other => bail!("unknown flag {other:?}"),
            }
        }
        ensure!(!prompt.is_empty(), "prompt cannot be empty");
        let capacity = capacity_opt.unwrap_or_else(|| 4096.max(prompt.len()));
        if check_parity && dflash_dir.is_none() {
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
        let config = Qwen4Config::load(&model_dir)?;
        let t0 = Instant::now();
        let checkpoint = Checkpoint::open(&model_dir)?;
        let quant_dense = fp8_dense || nvfp4_dense;
        let lm_head_precision = match lm_head_mode.as_deref() {
            Some("nvfp4") => Qwen4LmHeadPrecision::Nvfp4,
            Some("fp8") => Qwen4LmHeadPrecision::Fp8,
            Some("bf16") => Qwen4LmHeadPrecision::Bf16,
            _ if quant_dense => Qwen4LmHeadPrecision::Fp8,
            _ => Qwen4LmHeadPrecision::Bf16,
        };
        let need_ops_for_load = quant_dense
            || lm_head_precision != Qwen4LmHeadPrecision::Bf16
            || use_mtp
            || dflash_dir.is_some();
        let ops = if need_ops_for_load {
            Some(Qwen4Ops::load(gpu.context())?)
        } else {
            None
        };
        let dense_precision = if nvfp4_dense_all {
            Qwen4DensePrecision::Nvfp4All
        } else if nvfp4_dense {
            Qwen4DensePrecision::Nvfp4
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
            Qwen4DensePrecision::Nvfp4 => "+nvfp4-dense",
            Qwen4DensePrecision::Nvfp4All => "+nvfp4-dense-all",
        };
        let mut weights = Qwen4Weights::load_with_options(
            &checkpoint,
            &config,
            gpu.stream(),
            ops.as_ref(),
            dense_precision,
            lm_head_precision,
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
                weights.quantize_mtp_fp8_decode(ops_ref, gpu.stream())?;
            }
            if let Some(dfw) = &mut dflash_weights {
                dfw.quantize_fp8_decode(ops_ref, gpu.stream())?;
            }
        }
        gpu.stream().synchronize()?;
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
        } else if weights.lm_head.is_fp8() {
            "fp8"
        } else {
            "bf16"
        };
        let lm_head_tag = if weights.has_nvfp4_lm_head() {
            "+lm-head-nvfp4"
        } else {
            ""
        };
        let mem = gpu.memory()?;
        eprintln!(
            "loaded Qwen4-35B-A3B [{format_label}{dense_tag}{lm_head_tag}{draft_tag}] in {load_s:.2}s | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            mem.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let abliteration = if let Some(path) = &abliterate_path {
            Some(Qwen4Abliteration::load(
                gpu.stream(),
                path,
                &config,
                abliterate_scale,
            )?)
        } else {
            None
        };
        let mut model =
            Qwen4Model::new_with_options(&gpu, config, weights, capacity, kv_mode, gdn_state_mode)?;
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
        eprintln!(
            "allocated model state (cap={capacity}, kv={}, gdn={}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            kv_mode.label(),
            gdn_state_mode.label(),
            mem2.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        if eval_ppl {
            let eval_opts = EvalOptions {
                save_ref_logprobs: save_ref_logprobs.as_deref(),
                compare_ref_logprobs: compare_ref_logprobs.as_deref(),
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
                "model_dir": model_dir.display().to_string(),
                "format": format_label,
                "fp8_dense": fp8_dense,
                "nvfp4_dense": nvfp4_dense,
                "nvfp4_dense_all": nvfp4_dense_all,
                "gdn_state": gdn_state_mode.label(),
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
            if let Some(path) = json_out {
                fs::write(&path, format!("{pretty}\n"))
                    .with_context(|| format!("writing JSON report to {}", path.display()))?;
            }
            return Ok(());
        }

        if check_parity {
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

        if check_batch_parity || batch_size > 1 {
            let b = batch_size.max(2);
            model.reserve_batch(b)?;
            let mem_b = gpu.memory()?;
            eprintln!(
                "reserved batch B={b} | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
                mem_b.free as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.total as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            let mut slot_prompts: Vec<Vec<u32>> = Vec::with_capacity(b);
            for s in 0..b {
                // Give every slot a distinct prompt suffix & length so PLE, GDN, QSA positions,
                // and MoE routing exercise genuinely heterogeneous multi-stream decoding.
                let mut p = prompt.clone();
                for k in 0..=s {
                    p.push(1000 + u32::try_from((s * 37 + k * 13) % 4096)?);
                }
                slot_prompts.push(p);
            }

            if check_batch_parity {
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

            if batch_size > 1 {
                let slots: Vec<usize> = (0..b).collect();
                let samplings = vec![Sampling::GREEDY; b];
                let t_pre = Instant::now();
                let mut cur = Vec::with_capacity(b);
                for (s, p) in slot_prompts.iter().enumerate() {
                    cur.push(model.prefill_slot(s, p, Sampling::GREEDY)?);
                }
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                let total_pre_toks: usize = slot_prompts.iter().map(Vec::len).sum();
                eprintln!(
                    "batch prefill B={b} ({total_pre_toks} tokens) in {pre_ms:.2} ms ({:.1} tok/s)",
                    (total_pre_toks as f64) / (pre_ms * 1e-3),
                );
                // Warmup 1 batched step (captures CUDA graph for batch size B).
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
                return Ok(());
            }
            model.reset()?;
        }

        let sampling = if temperature > 0.0 {
            Sampling::new(temperature, top_k, top_p, 0.0, seed)?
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

        if let Some(path) = dump_logits {
            let logits = model.logits_f32()?;
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&path, &bytes)
                .with_context(|| format!("writing logits to {}", path.display()))?;
            // Print top-5 logits for quick inspection.
            let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("top-5 prefill logits: {:?}", &indexed[..5]);
        }

        let mut generated = Vec::with_capacity(steps);
        generated.push(next);

        if model.has_dflash2() {
            // Pre-capture verify & all commit graphs (`slot = 0..=K`, `keep = 1..=K + 1`), then
            // run 1 warmup round to capture the DFlash 2 draft graph before timing.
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
            // Pre-capture draft, verify (all adaptive widths), commit, and fused MTP CUDA graphs
            // before timing so dynamic-K width changes never stall inside the timed decode loop.
            model.warmup_mtp_graphs(mtp_steps, sampling)?;
            // Warmup 1 speculative round (primes fused pending T1 and online GPU timing model).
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
            let mut k_hist = [0usize; MAX_QWEN4_DRAFT + 1];
            while generated.len() < steps {
                let res = model.spec_step(next, mtp_steps, sampling)?;
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                k_hist[res.drafted.min(MAX_QWEN4_DRAFT)] += 1;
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
                        .take(mtp_steps.min(MAX_QWEN4_DRAFT) + 1)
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
            // Warmup 1 step (captures CUDA graph)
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
}
