//! Conv kernels against MLX outputs from `reference/fixtures/conv.py` and CPU references.

#![cfg(any(target_os = "linux", target_os = "windows"))]

mod common;

use common::{
    Fixture, assert_bf16_close, assert_f32_within_ulps, pseudo_random, pseudo_random_bf16,
};
use half::bf16;
use siphon_runtime::{Gpu, ops::conv::Conv};

/// Rows in the fixture's prefill; the decode step is the row after them.
const PREFILL: usize = 10;
const HIDDEN: usize = 2304;
const TOP_K: usize = 8;
/// `sqrt(5.0)` rounded to F32, matching `kShortDivisor` in `conv.cu`.
const SHORT_DIVISOR: f32 = 2.236_068_f32;
/// Chunk sizes for the multi-row tests: chunks of one and two rows reach into the state
/// for more than one row of their window.
const CHUNKS: [usize; 4] = [5, 1, 2, 7];

/// Fails unless every element has the same bits as MLX's, and reports how many differ.
fn assert_f32_exact(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let differing = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    eprintln!("{label}: {differing} of {} elements differ", want.len());
    assert_eq!(differing, 0, "{label}: state differs from MLX");
}

/// CPU reference for one row of `ShortConvolution` on `HIDDEN` channels, updating `state`
/// (`[3, HIDDEN]`) in place and returning the BF16-rounded conv output as F32.
fn short_conv_cpu_step(x: &[f32], weight: &[bf16], state: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; HIDDEN];
    for c in 0..HIDDEN {
        let win = [state[c], state[HIDDEN + c], state[2 * HIDDEN + c], x[c]];
        let mut acc = 0.0f32;
        for k in 0..4 {
            let w = bf16::from_f32(win[k]).to_f32();
            acc += w * weight[c * 4 + k].to_f32();
        }
        let conv = bf16::from_f32(acc).to_f32();
        out[c] = bf16::from_f32((conv + win[3]) / SHORT_DIVISOR).to_f32();
        state[c] = win[1];
        state[HIDDEN + c] = win[2];
        state[2 * HIDDEN + c] = win[3];
    }
    out
}

/// `short_conv_residual_rows` (with `hidden: None`) against MLX's `short_conv_2304` fixture:
/// prefill from a zero state, then one decode row from the carried state.
#[test]
fn short_conv_residual_rows_matches_mlx() -> anyhow::Result<()> {
    let fixture = Fixture::load("conv")?;
    let (x, _) = fixture.bf16("short_conv_2304.x")?;
    let (weight, shape) = fixture.bf16("short_conv_2304.weight")?;
    assert_eq!(shape, [HIDDEN, 4, 1]);

    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let ops = Conv::load(gpu.context())?;
    let weight_dev = stream.clone_htod(&weight)?;
    let mut state = stream.alloc_zeros::<f32>(3 * HIDDEN)?;

    for (step, range) in [("prefill", 0..PREFILL), ("decode", PREFILL..PREFILL + 1)] {
        let rows = range.len();
        let x_dev = stream.clone_htod(&x[range.start * HIDDEN..range.end * HIDDEN])?;
        let mut residual = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
        ops.short_conv_residual_rows(
            stream,
            &x_dev,
            &weight_dev,
            &mut state,
            None,
            &mut residual,
            rows,
        )?;
        let got: Vec<bf16> = stream
            .clone_dtoh(&residual)?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let (want, _) = fixture.bf16(&format!("short_conv_2304.{step}.out"))?;
        assert_bf16_close(&format!("short_conv_2304.{step}.out"), &got, &want, 0);
        let (want, _) = fixture.f32(&format!("short_conv_2304.{step}.state"))?;
        assert_f32_exact(
            &format!("short_conv_2304.{step}.state"),
            &stream.clone_dtoh(&state)?,
            &want,
        );
    }
    Ok(())
}

/// The fused MoE combine, post-MLP conv and residual add against the CPU reference over two
/// decode steps. Same rounded operations, so bit for bit.
#[test]
fn moe_conv_residual_matches_cpu_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let conv = Conv::load(gpu.context())?;
    let weight_h = pseudo_random_bf16(HIDDEN * 4, 3, 0.5, 0.0);
    let weight = stream.clone_htod(&weight_h)?;
    let start = pseudo_random(3 * HIDDEN, 4, 2.0);
    let mut state_fused = stream.clone_htod(&start)?;
    let mut state_ref = start;
    for step in 0..2u32 {
        let experts_h = pseudo_random_bf16(TOP_K * HIDDEN, 30 + step, 2.0, 0.0);
        let routing_h: Vec<f32> = pseudo_random(TOP_K, 40 + step, 1.0)
            .iter()
            .map(|v| v.abs())
            .collect();
        let residual_h = pseudo_random(HIDDEN, 50 + step, 4.0);

        let mut combined = vec![0.0f32; HIDDEN];
        for c in 0..HIDDEN {
            let mut total = 0.0f32;
            for (k, &wk) in routing_h.iter().enumerate() {
                if wk != 0.0 {
                    total += experts_h[k * HIDDEN + c].to_f32() * wk;
                }
            }
            combined[c] = bf16::from_f32(total).to_f32();
        }
        let conv_out = short_conv_cpu_step(&combined, &weight_h, &mut state_ref);
        let want: Vec<bf16> = residual_h
            .iter()
            .zip(&conv_out)
            .map(|(&r, &y)| bf16::from_f32(r + y))
            .collect();

        let experts = stream.clone_htod(&experts_h)?;
        let routing = stream.clone_htod(&routing_h)?;
        let residual = stream.clone_htod(&residual_h)?;
        let mut got = stream.alloc_zeros::<bf16>(HIDDEN)?;
        conv.moe_conv_residual(
            stream,
            &experts,
            &routing,
            &weight,
            &mut state_fused,
            &residual,
            &mut got,
        )?;
        let label = format!("step {step}");
        assert_bf16_close(&label, &stream.clone_dtoh(&got)?, &want, 0);
        assert_f32_within_ulps(
            &format!("{label} state"),
            &stream.clone_dtoh(&state_fused)?,
            &state_ref,
            0,
        );
    }
    Ok(())
}

/// The multi-row post-attention conv against the CPU reference, over chunks of several sizes
/// with one carried state. Same rounded operations, so bit for bit.
#[test]
fn short_conv_residual_rows_match_cpu_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let conv = Conv::load(gpu.context())?;
    let weight_h = pseudo_random_bf16(HIDDEN * 4, 5, 0.5, 0.0);
    let weight = stream.clone_htod(&weight_h)?;
    let start = pseudo_random(3 * HIDDEN, 6, 2.0);
    let mut state_rows = stream.clone_htod(&start)?;
    let mut state_ref = start;
    for (chunk, &rows) in CHUNKS.iter().enumerate() {
        let seed = 60 + 2 * chunk as u32;
        let x = pseudo_random_bf16(rows * HIDDEN, seed, 3.0, 0.0);
        let hidden = pseudo_random_bf16(rows * HIDDEN, seed + 1, 3.0, 0.0);
        // The second chunk starts a block, without the residual input.
        let with_hidden = chunk != 1;
        let mut want = Vec::with_capacity(rows * HIDDEN);
        for r in 0..rows {
            let x_row: Vec<f32> = x[r * HIDDEN..(r + 1) * HIDDEN]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let conv_out = short_conv_cpu_step(&x_row, &weight_h, &mut state_ref);
            if with_hidden {
                let h_row = &hidden[r * HIDDEN..(r + 1) * HIDDEN];
                want.extend(h_row.iter().zip(&conv_out).map(|(h, &y)| h.to_f32() + y));
            } else {
                want.extend(conv_out);
            }
        }
        let x = stream.clone_htod(&x)?;
        let hidden = stream.clone_htod(&hidden)?;
        let mut got = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
        conv.short_conv_residual_rows(
            stream,
            &x,
            &weight,
            &mut state_rows,
            with_hidden.then_some(&hidden as &dyn siphon_runtime::DeviceIn<bf16>),
            &mut got,
            rows,
        )?;
        let label = format!("chunk {chunk} of {rows} rows");
        assert_f32_within_ulps(&label, &stream.clone_dtoh(&got)?, &want, 0);
        assert_f32_within_ulps(
            &format!("{label} state"),
            &stream.clone_dtoh(&state_rows)?,
            &state_ref,
            0,
        );
    }
    Ok(())
}

/// The multi-row MoE combine, post-MLP conv and residual add against one single-row call
/// per row. Bit for bit.
#[test]
fn moe_conv_residual_rows_match_single_rows() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let conv = Conv::load(gpu.context())?;
    let weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 4, 7, 0.5, 0.0))?;
    let start = pseudo_random(3 * HIDDEN, 8, 2.0);
    let mut state_rows = stream.clone_htod(&start)?;
    let mut state_single = stream.clone_htod(&start)?;
    for (chunk, &rows) in CHUNKS.iter().enumerate() {
        let seed = 80 + 3 * chunk as u32;
        let experts = pseudo_random_bf16(rows * TOP_K * HIDDEN, seed, 2.0, 0.0);
        let routing: Vec<f32> = pseudo_random(rows * TOP_K, seed + 1, 1.0)
            .iter()
            .map(|v| v.abs())
            .collect();
        let residual = pseudo_random(rows * HIDDEN, seed + 2, 4.0);
        let mut want = Vec::new();
        for r in 0..rows {
            let e = stream.clone_htod(&experts[r * TOP_K * HIDDEN..(r + 1) * TOP_K * HIDDEN])?;
            let w = stream.clone_htod(&routing[r * TOP_K..(r + 1) * TOP_K])?;
            let res = stream.clone_htod(&residual[r * HIDDEN..(r + 1) * HIDDEN])?;
            let mut out = stream.alloc_zeros::<bf16>(HIDDEN)?;
            conv.moe_conv_residual(stream, &e, &w, &weight, &mut state_single, &res, &mut out)?;
            want.extend(stream.clone_dtoh(&out)?);
        }
        let experts = stream.clone_htod(&experts)?;
        let routing = stream.clone_htod(&routing)?;
        let residual = stream.clone_htod(&residual)?;
        let mut combined = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        let mut got = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        conv.moe_conv_residual_rows(
            stream,
            &experts,
            &routing,
            &weight,
            &mut state_rows,
            &residual,
            &mut combined,
            &mut got,
            rows,
        )?;
        let label = format!("chunk {chunk} of {rows} rows");
        assert_bf16_close(&label, &stream.clone_dtoh(&got)?, &want, 0);
        assert_f32_within_ulps(
            &format!("{label} state"),
            &stream.clone_dtoh(&state_rows)?,
            &stream.clone_dtoh(&state_single)?,
            0,
        );
    }
    Ok(())
}
