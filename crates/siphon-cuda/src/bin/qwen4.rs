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
        ops::qwen4::Qwen4Ops,
        qwen4::{Qwen4Model, Qwen4Weights},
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
                other => bail!("unknown flag {other:?}"),
            }
        }
        ensure!(!prompt.is_empty(), "prompt cannot be empty");

        let gpu = Gpu::new(0)?;
        let config = Qwen4Config::load(&model_dir)?;
        let t0 = Instant::now();
        let checkpoint = Checkpoint::open(&model_dir)?;
        let mut weights = Qwen4Weights::load(&checkpoint, &config, gpu.stream())?;
        if fp8_dense {
            let ops = Qwen4Ops::load(gpu.context())?;
            weights.quantize_fp8_decode(&config, &ops, gpu.stream())?;
        }
        gpu.stream().synchronize()?;
        let load_s = t0.elapsed().as_secs_f64();
        let mem = gpu.memory()?;
        eprintln!(
            "loaded Qwen4-35B-A3B-NVFP4 in {load_s:.2}s | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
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
