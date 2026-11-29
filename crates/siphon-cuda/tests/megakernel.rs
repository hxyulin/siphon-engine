//! Parity tests comparing the `B = 1` Blackwell decode megakernel path against the
//! traced/baseline split-launch step path across `ctx = 0`, `ctx = 4096` (after prefill),
//! taps, and Default FP8 / Fast FP8 / Ultra weight & KV formats.
//!
//! Run on a Blackwell GPU with the checkpoint:
//! ```sh
//! SIPHON_MODEL=$HOME/.local/share/inkling-mini/model \
//!   cargo test --release -p siphon-cuda --test megakernel -- --ignored --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "linux")]

use std::{env, path::PathBuf};

use anyhow::{Context as _, ensure};
use siphon::{Checkpoint, TextConfig};
use siphon_cuda::{
    Gpu,
    model::{Model, PrefillLogits, Trace},
    ops::attention::KvFormat,
    weights::{
        LmHeadFormat, LoadOptions, Mxfp8ExpertFormat, Nvfp4ScaleFormat, OutputProjection,
        WeightFormat, Weights,
    },
};

fn model_dir() -> anyhow::Result<PathBuf> {
    env::var_os("SIPHON_MODEL")
        .map(PathBuf::from)
        .context("set SIPHON_MODEL to run megakernel parity tests")
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = f64::from(v.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let z: f64 = v.iter().map(|&x| (f64::from(x) - m).exp()).sum();
    let lse = m + z.ln();
    v.iter().map(|&x| f64::from(x) - lse).collect()
}

fn check_logits_close(
    label: &str,
    mega: &[f32],
    reference: &[f32],
    kl_tol: f64,
    require_argmax: bool,
) -> anyhow::Result<bool> {
    ensure!(
        mega.len() == reference.len(),
        "{label}: len {} != {}",
        mega.len(),
        reference.len()
    );
    let lp = log_softmax(reference);
    let lq = log_softmax(mega);
    let kl = lp
        .iter()
        .zip(&lq)
        .map(|(&a, &b)| a.exp() * (a - b))
        .sum::<f64>()
        .max(0.0);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
            .0
    };
    let am_m = argmax(mega);
    let am_r = argmax(reference);
    let dlogp = (lp[am_r] - lq[am_r]).abs();
    eprintln!("{label}: kl={kl:.4e}, |dlogp(top1)|={dlogp:.4e}, argmax=({am_m} vs {am_r})");
    if require_argmax {
        ensure!(am_m == am_r, "{label}: argmax mismatch {am_m} != {am_r}");
    }
    ensure!(
        kl <= kl_tol,
        "{label}: KL {kl:.4e} exceeds tolerance {kl_tol:.4e}"
    );
    Ok(am_m == am_r)
}

fn run_parity(
    name: &str,
    opts: LoadOptions,
    kv: KvFormat,
    prefill_len: usize,
    decode_steps: usize,
    require_all_argmax: bool,
) -> anyhow::Result<()> {
    let dir = model_dir()?;
    let config = TextConfig::load(&dir)?;
    let checkpoint = Checkpoint::open(&dir)?;
    let gpu = Gpu::new(0)?;
    let weights = Weights::load_with_options(&checkpoint, &config, &gpu, opts)?;
    let passes = config.loop_config.num_passes;
    let capacity = (prefill_len + decode_steps + 64).max(4096);
    let mut model = Model::with_formats(&gpu, config, weights, passes, capacity, kv, opts.weights)?;

    // Build deterministic prompt tokens.
    let prompt: Vec<u32> = (0..prefill_len.max(1))
        .map(|i| 100 + ((i * 7919 + 17) % 30_000) as u32)
        .collect();
    if prefill_len > 0 {
        let _ = model.prefill(&prompt, 512, PrefillLogits::Last)?;
    }
    let saved = model.save_state()?;

    // 1. Reference path: traced step (uses baseline split-launch kernels).
    let mut inputs = Vec::with_capacity(decode_steps);
    let mut ref_tokens = Vec::with_capacity(decode_steps);
    let mut ref_logits = Vec::with_capacity(decode_steps);
    let mut tok = 42u32;
    let mut trace = Trace::default();
    for _ in 0..decode_steps {
        inputs.push(tok);
        tok = model.step(tok, Some(&mut trace))?;
        ref_tokens.push(tok);
        ref_logits.push(trace.logits.clone());
    }

    // 2. Megakernel path (untraced B=1 step, teacher-forced on the exact same inputs).
    model.restore_state(&saved)?;
    let mut mega_tokens = Vec::with_capacity(decode_steps);
    let mut mega_logits = Vec::with_capacity(decode_steps);
    for &inp in &inputs {
        let out_tok = model.step(inp, None)?;
        mega_tokens.push(out_tok);
        mega_logits.push(model.logits()?);
    }

    let mut matches = 0usize;
    for s in 0..decode_steps {
        if require_all_argmax {
            ensure!(
                mega_tokens[s] == ref_tokens[s],
                "{name} step {s}: token mismatch mega={} vs ref={}",
                mega_tokens[s],
                ref_tokens[s]
            );
        }
        if check_logits_close(
            &format!("{name} step {s} (pos {})", prefill_len + s),
            &mega_logits[s],
            &ref_logits[s],
            1.0e-2,
            require_all_argmax,
        )? {
            matches += 1;
        }
    }
    ensure!(
        matches * 4 >= decode_steps * 3,
        "{name}: top-1 agreement {matches}/{decode_steps} below 75%"
    );

    // 3. Tapped megakernel path: verify step_with_taps matches step(None) and writes valid taps.
    model.restore_state(&saved)?;
    let t_mega = model.step_with_taps(42)?;
    let taps_mega: Vec<f32> = model
        .stream()
        .clone_dtoh(&model.step_taps()?)?
        .into_iter()
        .map(half::bf16::to_f32)
        .collect();
    ensure!(
        t_mega == mega_tokens[0],
        "{name} tapped step: token mismatch {t_mega} != {}",
        mega_tokens[0]
    );
    ensure!(
        taps_mega.iter().all(|v| v.is_finite()) && taps_mega.iter().any(|&v| v != 0.0),
        "{name} tapped step: taps are non-finite or all zero"
    );

    Ok(())
}

#[test]
#[ignore = "requires Inkling 2 Mini checkpoint and Blackwell GPU"]
fn megakernel_parity_default_fp8_ctx0_and_4k() -> anyhow::Result<()> {
    let opts = LoadOptions {
        weights: WeightFormat::Fp8,
        output: OutputProjection::Bf16,
        lm_head: None,
        ..LoadOptions::default()
    };
    run_parity("default-fp8-ctx0", opts, KvFormat::Fp8, 0, 8, true)?;
    run_parity("default-fp8-ctx4k", opts, KvFormat::Fp8, 4096, 4, true)?;
    Ok(())
}

#[test]
#[ignore = "requires Inkling 2 Mini checkpoint and Blackwell GPU"]
fn megakernel_parity_fast_fp8_ctx0_and_4k() -> anyhow::Result<()> {
    let opts = LoadOptions {
        weights: WeightFormat::Fp8,
        output: OutputProjection::Mxfp8,
        lm_head: Some(LmHeadFormat::Nvfp4),
        ..LoadOptions::default()
    };
    run_parity("fast-fp8-ctx0", opts, KvFormat::Fp8, 0, 8, false)?;
    run_parity("fast-fp8-ctx4k", opts, KvFormat::Fp8, 4096, 4, false)?;
    Ok(())
}

#[test]
#[ignore = "requires Inkling 2 Mini checkpoint and Blackwell GPU"]
fn megakernel_parity_ultra_ctx0_and_4k() -> anyhow::Result<()> {
    let opts = LoadOptions {
        weights: WeightFormat::Fp8,
        output: OutputProjection::Mxfp8,
        lm_head: Some(LmHeadFormat::Nvfp4),
        mxfp8_experts: Mxfp8ExpertFormat::Nvfp4,
        nvfp4_scales: Nvfp4ScaleFormat::Offset4,
        ..LoadOptions::default()
    };
    run_parity("ultra-ctx0", opts, KvFormat::Nvfp4G32, 0, 8, false)?;
    run_parity("ultra-ctx4k", opts, KvFormat::Nvfp4G32, 4096, 4, false)?;
    Ok(())
}
