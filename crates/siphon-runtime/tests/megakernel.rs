//! Parity tests comparing the `B = 1` Blackwell decode megakernel path against the
//! traced/baseline split-launch step path across `ctx = 0`, `ctx = 4096` (after prefill),
//! taps, and Default FP8 / Fast FP8 / Ultra weight & KV formats.
//!
//! Run on a Blackwell GPU with the checkpoint:
//! ```sh
//! SIPHON_MODEL=$HOME/.local/share/inkling-mini/model \
//!   cargo test --release -p siphon-runtime --test megakernel -- --ignored --test-threads=1 --nocapture
//! ```

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::{env, path::PathBuf};

use anyhow::{Context as _, ensure};
use siphon::{Checkpoint, TextConfig};
use siphon_runtime::{
    Gpu,
    model::{Accept, Model, PrefillLogits, Trace, VerifyTokens},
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
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end synthetic parity test for both pre-MLP and 3-gate pre-attn zero-gather kernels"
)]
fn megakernel_depth_gate_zerogather_matches_misc() -> anyhow::Result<()> {
    use half::bf16;
    use siphon_runtime::ops::{
        linear_fp8::LinearFp8,
        megakernel::{HIDDEN, Megakernel},
        misc::{DepthGateSlot, Misc},
    };

    const GATE_RANK: usize = 64;
    const EPS: f32 = 1e-6;

    let gpu = Gpu::new(0)?;
    let mega = Megakernel::load(gpu.context())?;
    if !mega.is_supported() {
        return Ok(());
    }
    let stream = gpu.stream();
    let misc = Misc::load(gpu.context())?;
    let linear_fp8 = LinearFp8::load(gpu.context())?;

    let prng_f32 = |n: usize, seed: u32, scale: f32| -> Vec<f32> {
        let mut s = u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
        (0..n)
            .map(|_| {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    };
    let prng_bf16 = |n: usize, seed: u32, scale: f32, bias: f32| -> Vec<bf16> {
        prng_f32(n, seed, scale)
            .into_iter()
            .map(|v| bf16::from_f32(v + bias))
            .collect()
    };

    let mut gates_bf16 = Vec::new();
    let mut gates_fp8 = Vec::new();
    let mut norm_weights = Vec::new();
    let mut inputs_msg = Vec::new();
    for g in 0..3u32 {
        let down = stream.clone_htod(&prng_bf16(GATE_RANK * 2 * HIDDEN, 100 + g * 10, 0.1, 0.0))?;
        let forget = stream.clone_htod(&prng_bf16(HIDDEN * GATE_RANK, 101 + g * 10, 0.1, 0.0))?;
        let gain = stream.clone_htod(&prng_bf16(HIDDEN * GATE_RANK, 102 + g * 10, 0.1, 0.0))?;
        let fp8 = [
            linear_fp8.quantize_any(stream, &down, GATE_RANK, 2 * HIDDEN)?,
            linear_fp8.quantize_any(stream, &forget, HIDDEN, GATE_RANK)?,
            linear_fp8.quantize_any(stream, &gain, HIDDEN, GATE_RANK)?,
        ];
        gates_bf16.push((down, forget, gain));
        gates_fp8.push(fp8);
        norm_weights.push(stream.clone_htod(&prng_bf16(HIDDEN, 103 + g * 10, 0.5, 1.0))?);
        inputs_msg.push(stream.clone_htod(&prng_bf16(HIDDEN, 104 + g * 10, 0.6, 0.0))?);
    }

    let blocks = stream.clone_htod(&prng_f32(3 * HIDDEN, 200, 0.5))?;
    let partial_x = stream.clone_htod(&prng_bf16(HIDDEN, 201, 0.8, 0.0))?;
    let conv_w = stream.clone_htod(&prng_bf16(4 * HIDDEN, 202, 0.3, 0.0))?;
    let conv_hidden = stream.clone_htod(&prng_bf16(HIDDEN, 203, 0.8, 0.0))?;
    let conv_state_init = prng_f32(3 * HIDDEN, 204, 0.6);
    let queries = stream.clone_htod(&prng_f32(3 * HIDDEN, 205, 0.4))?;
    let m_buf = stream.clone_htod(&prng_f32(3 * HIDDEN, 206, 0.7))?;

    // 1. Pre-MLP zero-gather depth gate (1 cluster of 16 blocks).
    let mut ref_conv = stream.clone_htod(&conv_state_init)?;
    let mut ref_res = stream.alloc_zeros::<f32>(HIDDEN)?;
    let mut ref_mlp = stream.alloc_zeros::<bf16>(HIDDEN)?;
    let mut ref_slot = DepthGateSlot {
        down_weight: None,
        input_msg: inputs_msg[0].as_view(),
        forget: &gates_bf16[0].1,
        gain: &gates_bf16[0].2,
        norm_weight: &norm_weights[0],
        normed: ref_mlp.as_view_mut(),
        fp8: Some(&gates_fp8[0]),
    };
    misc.depth_gate_mlp_step(
        stream,
        &blocks.as_view(),
        &partial_x.as_view(),
        &conv_w,
        ref_conv.as_view_mut(),
        Some(&conv_hidden.as_view()),
        ref_res.as_view_mut(),
        &queries.slice(..HIDDEN),
        &mut ref_slot,
        &m_buf.slice(..HIDDEN),
        None,
        EPS,
    )?;

    let mut got_conv = stream.clone_htod(&conv_state_init)?;
    let mut got_res = stream.alloc_zeros::<f32>(HIDDEN)?;
    let mut got_mlp = stream.alloc_zeros::<bf16>(HIDDEN)?;
    mega.depth_gate_mlp_zg_fp8(
        stream,
        &blocks.as_view(),
        &partial_x.as_view(),
        &conv_w,
        got_conv.as_view_mut(),
        Some(&conv_hidden.as_view()),
        got_res.as_view_mut(),
        &queries.slice(..HIDDEN),
        &gates_fp8[0],
        &inputs_msg[0].as_view(),
        &m_buf.slice(..HIDDEN),
        &norm_weights[0],
        &mut got_mlp,
        EPS,
    )?;
    stream.synchronize()?;

    let ref_mlp_h: Vec<bf16> = stream.clone_dtoh(&ref_mlp)?;
    let got_mlp_h: Vec<bf16> = stream.clone_dtoh(&got_mlp)?;
    let max_mlp_diff = ref_mlp_h
        .iter()
        .zip(&got_mlp_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    ensure!(
        max_mlp_diff <= 1e-2,
        "depth_gate_mlp_zg_fp8 max diff {max_mlp_diff}"
    );
    let ref_conv_h: Vec<f32> = stream.clone_dtoh(&ref_conv)?;
    let got_conv_h: Vec<f32> = stream.clone_dtoh(&got_conv)?;
    ensure!(
        ref_conv_h == got_conv_h,
        "depth_gate_mlp_zg_fp8 conv_state mismatch"
    );

    // 2. Pre-attention 3-gate zero-gather depth gate (3 clusters of 16 blocks).
    let mut ref_n = [
        stream.alloc_zeros::<bf16>(HIDDEN)?,
        stream.alloc_zeros::<bf16>(HIDDEN)?,
        stream.alloc_zeros::<bf16>(HIDDEN)?,
    ];
    let mut got_n = [
        stream.alloc_zeros::<bf16>(HIDDEN)?,
        stream.alloc_zeros::<bf16>(HIDDEN)?,
        stream.alloc_zeros::<bf16>(HIDDEN)?,
    ];
    {
        let [r0, r1, r2] = &mut ref_n;
        let mut slots = [
            DepthGateSlot {
                down_weight: None,
                input_msg: inputs_msg[0].as_view(),
                forget: &gates_bf16[0].1,
                gain: &gates_bf16[0].2,
                norm_weight: &norm_weights[0],
                normed: r0.as_view_mut(),
                fp8: Some(&gates_fp8[0]),
            },
            DepthGateSlot {
                down_weight: None,
                input_msg: inputs_msg[1].as_view(),
                forget: &gates_bf16[1].1,
                gain: &gates_bf16[1].2,
                norm_weight: &norm_weights[1],
                normed: r1.as_view_mut(),
                fp8: Some(&gates_fp8[1]),
            },
            DepthGateSlot {
                down_weight: None,
                input_msg: inputs_msg[2].as_view(),
                forget: &gates_bf16[2].1,
                gain: &gates_bf16[2].2,
                norm_weight: &norm_weights[2],
                normed: r2.as_view_mut(),
                fp8: Some(&gates_fp8[2]),
            },
        ];
        misc.depth_gate_step(
            stream,
            &blocks.as_view(),
            &partial_x.as_view(),
            None,
            &queries.as_view(),
            HIDDEN,
            &mut slots,
            &m_buf,
            None,
            EPS,
        )?;
    }
    {
        let [g0, g1, g2] = &mut got_n;
        mega.depth_gate_pre_zg_fp8(
            stream,
            &blocks.as_view(),
            &partial_x.as_view(),
            None,
            &queries.as_view(),
            HIDDEN,
            [&gates_fp8[0], &gates_fp8[1], &gates_fp8[2]],
            [
                inputs_msg[0].as_view(),
                inputs_msg[1].as_view(),
                inputs_msg[2].as_view(),
            ],
            &m_buf.as_view(),
            [&norm_weights[0], &norm_weights[1], &norm_weights[2]],
            [g0, g1, g2],
            EPS,
        )?;
    }
    stream.synchronize()?;

    for g in 0..3 {
        let r: Vec<bf16> = stream.clone_dtoh(&ref_n[g])?;
        let got: Vec<bf16> = stream.clone_dtoh(&got_n[g])?;
        let max_diff = r
            .iter()
            .zip(&got)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        ensure!(
            max_diff <= 1e-2,
            "depth_gate_pre_zg_fp8 gate {g} max diff {max_diff}"
        );
    }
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

#[test]
#[ignore = "requires Inkling 2 Mini checkpoint and CUDA GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "runs GPU reference plus bias-split, calibrated-split, and full-host parity checks"
)]
fn offload_experts_matches_gpu_exact() -> anyhow::Result<()> {
    struct RunOut {
        step_tokens: Vec<u32>,
        step_logits: Vec<f32>,
        verify_out: Vec<u32>,
        verify_logits: Vec<f32>,
        prefill_logits: Vec<f32>,
    }

    let dir = model_dir()?;
    let config = TextConfig::load(&dir)?;
    let checkpoint = Checkpoint::open(&dir)?;
    let passes = config.loop_config.num_passes;
    let prompt: Vec<u32> = (0u32..64)
        .map(|i| 100 + ((i * 7919 + 17) % 30_000))
        .collect();
    let verify_toks = [42u32, 101, 202, 303, 404, 505, 606, 707];

    let run_one = |offload: usize, calibrate: bool| -> anyhow::Result<RunOut> {
        let gpu = Gpu::new(0)?;
        let opts = LoadOptions {
            weights: WeightFormat::Fp8,
            output: OutputProjection::Mxfp8,
            lm_head: Some(LmHeadFormat::Nvfp4),
            prefill_dense_fp8: true,
            mxfp8_experts: Mxfp8ExpertFormat::Nvfp4,
            nvfp4_scales: Nvfp4ScaleFormat::Offset4,
            offload_experts: offload,
        };
        let weights = Weights::load_with_options(&checkpoint, &config, &gpu, opts)?;
        let mut model = Model::with_formats(
            &gpu,
            config.clone(),
            weights,
            passes,
            4096,
            KvFormat::Nvfp4G32,
            opts.weights,
        )?;
        if calibrate {
            let promoted = model.calibrate_offloaded_experts(&prompt, 64)?;
            eprintln!("offload_experts({offload}) calibration promoted {promoted} experts");
        }

        // 1. Deterministic B=1 step (4 tokens from ctx=0): exercises `expert_mlp[_split]`.
        let mut step_tokens = Vec::with_capacity(4);
        let mut tok = 42u32;
        for _ in 0..4 {
            tok = model.step(tok, None)?;
            step_tokens.push(tok);
        }
        let step_logits = model.logits()?;

        // 2. Deterministic W=8 verify from ctx=0: exercises `expert_mlp_rows[_split]`.
        model.reset()?;
        let verdict = model.verify(VerifyTokens::Host(&verify_toks), Accept::Greedy)?;
        let verify_out = vec![u32::try_from(verdict.accepted)?, verdict.next()];
        let verify_logits = model.logits()?;

        // 3. Staged prefill (`ExpertStage::stage_split` + `expert_matmul`): exercises UVA DMA.
        model.reset()?;
        let _ = model.prefill(&prompt, 64, PrefillLogits::Last)?;
        let prefill_logits = model.logits()?;
        Ok(RunOut {
            step_tokens,
            step_logits,
            verify_out,
            verify_logits,
            prefill_logits,
        })
    };

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let gpu_ref = run_one(0, false)?;
    for (label, offload, calibrate) in [
        ("split(4)-bias", 4, false),
        ("split(4)-calibrated", 4, true),
        ("full-nonlooped(12)", 12, false),
    ] {
        let offloaded = run_one(offload, calibrate)?;
        let step_diff = max_diff(&gpu_ref.step_logits, &offloaded.step_logits);
        let verify_diff = max_diff(&gpu_ref.verify_logits, &offloaded.verify_logits);
        let prefill_diff = max_diff(&gpu_ref.prefill_logits, &offloaded.prefill_logits);
        eprintln!(
            "offload_experts {label} vs GPU(0): step max_diff={step_diff:.6e}, \
             verify(W=8) max_diff={verify_diff:.6e}, prefill max_diff={prefill_diff:.6e}, \
             step_tokens={:?} vs {:?}, verify={:?} vs {:?}",
            gpu_ref.step_tokens, offloaded.step_tokens, gpu_ref.verify_out, offloaded.verify_out
        );
        ensure!(
            step_diff == 0.0,
            "{label}: step logit mismatch: max_diff={step_diff}"
        );
        ensure!(
            verify_diff == 0.0,
            "{label}: verify(W=8) logit mismatch: max_diff={verify_diff}"
        );
        ensure!(
            gpu_ref.step_tokens == offloaded.step_tokens,
            "{label}: step token mismatch: {:?} vs {:?}",
            gpu_ref.step_tokens,
            offloaded.step_tokens
        );
        ensure!(
            gpu_ref.verify_out == offloaded.verify_out,
            "{label}: verify mismatch: {:?} vs {:?}",
            gpu_ref.verify_out,
            offloaded.verify_out
        );
        ensure!(
            offloaded.prefill_logits.iter().all(|v| v.is_finite()),
            "{label}: staged prefill produced non-finite logits"
        );
    }
    Ok(())
}
