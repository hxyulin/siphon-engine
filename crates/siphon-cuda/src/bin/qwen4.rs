//! CLI runner and benchmark for Qwen 4 MoE NVFP4 checkpoints.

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
    use std::{env, path::PathBuf, time::Instant};

    use anyhow::{Context as _, bail, ensure};
    use siphon::{Checkpoint, Qwen4Config};
    use siphon_cuda::{
        Gpu,
        ops::{qwen4::Qwen4Ops, sample::Sampling},
        qwen4::{DEFAULT_QWEN4_DRAFT, Qwen4Model, Qwen4Weights},
    };

    #[expect(
        clippy::too_many_lines,
        reason = "CLI argument parsing and benchmark loop in one entrypoint"
    )]
    pub(super) fn run() -> anyhow::Result<()> {
        let mut args = env::args().skip(1);
        let Some(model_dir) = args.next().map(PathBuf::from) else {
            bail!(
                "usage: qwen4 <model-dir> [--tokens 1,2,3] [--steps 64] [--capacity 4096] [--dump-logits <path>]"
            );
        };

        // Default prompt: "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>"
        let mut prompt: Vec<u32> = vec![
            248_045, 846, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 248_046, 198, 248_045, 74_455,
            198, 248_068,
        ];
        let mut steps: usize = 32;
        let mut capacity: usize = 4096;
        let mut dump_logits: Option<PathBuf> = None;
        let mut fp8_dense = false;
        let mut use_mtp = false;
        let mut mtp_steps: usize = DEFAULT_QWEN4_DRAFT;
        let mut check_parity = false;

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
                "--steps" => {
                    steps = args.next().context("--steps requires a number")?.parse()?;
                }
                "--capacity" => {
                    capacity = args
                        .next()
                        .context("--capacity requires a number")?
                        .parse()?;
                }
                "--dump-logits" => {
                    dump_logits = Some(PathBuf::from(
                        args.next().context("--dump-logits requires a path")?,
                    ));
                }
                "--fp8-dense" => {
                    fp8_dense = true;
                }
                "--mtp" => {
                    use_mtp = true;
                }
                "--mtp-steps" => {
                    use_mtp = true;
                    mtp_steps = args
                        .next()
                        .context("--mtp-steps requires a number")?
                        .parse()?;
                }
                "--check-parity" => {
                    use_mtp = true;
                    check_parity = true;
                }
                other => bail!("unknown flag {other:?}"),
            }
        }
        ensure!(!prompt.is_empty(), "prompt cannot be empty");

        let gpu = Gpu::new(0)?;
        let config = Qwen4Config::load(&model_dir)?;
        let t0 = Instant::now();
        let checkpoint = Checkpoint::open(&model_dir)?;
        let mut weights = Qwen4Weights::load(&checkpoint, &config, gpu.stream())?;
        let ops = if fp8_dense || use_mtp {
            Some(Qwen4Ops::load(gpu.context())?)
        } else {
            None
        };
        if use_mtp {
            let loaded = weights.load_mtp(
                &checkpoint,
                &config,
                ops.as_ref().expect("ops loaded"),
                gpu.stream(),
            )?;
            ensure!(loaded, "checkpoint does not contain bundled MTP weights");
        }
        if fp8_dense {
            weights.quantize_fp8_decode(
                &config,
                ops.as_ref().expect("ops loaded"),
                gpu.stream(),
            )?;
        }
        gpu.stream().synchronize()?;
        let load_s = t0.elapsed().as_secs_f64();
        let mem = gpu.memory()?;
        eprintln!(
            "loaded Qwen4-35B-A3B-NVFP4{} in {load_s:.2}s | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            if use_mtp { " + MTP" } else { "" },
            mem.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let mut model = Qwen4Model::new(&gpu, config, weights, capacity)?;
        let mem2 = gpu.memory()?;
        eprintln!(
            "allocated model state (cap={capacity}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
            mem2.free as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.total as f64 / (1024.0 * 1024.0 * 1024.0),
            mem2.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        if check_parity {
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
                let res = model.spec_step(tok, mtp_steps, Sampling::GREEDY)?;
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                rounds += 1;
                tok = *res.tokens.last().expect("non-empty spec tokens");
                spec.extend_from_slice(&res.tokens);
            }
            spec.truncate(steps);
            let mismatch = plain.iter().zip(spec.iter()).position(|(a, b)| a != b);
            eprintln!(
                "parity check ({steps} tokens, K={mtp_steps}): rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), tok/round={:.2}",
                100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                ((steps - 1) as f64) / (rounds.max(1) as f64),
            );
            if let Some(pos) = mismatch {
                bail!(
                    "MTP greedy mismatch at token {pos}: plain={} vs spec={}\nplain={:?}\nspec={:?}",
                    plain[pos],
                    spec[pos],
                    &plain[..plain.len().min(pos + 8)],
                    &spec[..spec.len().min(pos + 8)],
                );
            }
            eprintln!("PARITY OK: 100% bit-exact match across all {steps} tokens!");
            model.reset()?;
        }

        let t_pre = Instant::now();
        let mut next = model.prefill(&prompt)?;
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

        if use_mtp {
            // Warmup 1 speculative round (captures MTP draft & target verify CUDA graphs).
            if generated.len() < steps {
                let res = model.spec_step(next, mtp_steps, Sampling::GREEDY)?;
                next = *res.tokens.last().expect("non-empty spec tokens");
                generated.extend_from_slice(&res.tokens);
            }
            let start_len = generated.len();
            let t_dec = Instant::now();
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;
            let mut rounds = 0usize;
            while generated.len() < steps {
                let res = model.spec_step(next, mtp_steps, Sampling::GREEDY)?;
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
                    "MTP decode (K={mtp_steps}): {timed_toks} toks in {:.2} ms ({:.1} tok/s, {:.2} ms/tok) | rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), avg={:.2} tok/round",
                    dec_s * 1e3,
                    (timed_toks as f64) / dec_s,
                    (dec_s * 1e3) / (timed_toks as f64),
                    100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                    (timed_toks as f64) / (rounds.max(1) as f64),
                );
            }
            generated.truncate(steps);
        } else {
            // Warmup 1 step (captures CUDA graph)
            if steps > 1 {
                next = model.step(next)?;
                generated.push(next);
            }

            let t_dec = Instant::now();
            for _ in 2..steps {
                next = model.step(next)?;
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
