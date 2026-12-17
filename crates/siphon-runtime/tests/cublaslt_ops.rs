//! Correctness and CUDA-graph capture tests for the portable `cuBLASLt` GEMM backend.
#![cfg(any(target_os = "linux", target_os = "windows"))]

use half::bf16;
use siphon_runtime::{
    Gpu,
    ops::{cublaslt::CublasLt, linear_fp8::Fp8RawGemm, qwen4::Qwen4Ops},
};

fn det_val(seed: usize) -> f32 {
    let bits = u16::try_from((seed.wrapping_mul(2_654_435_761) >> 16) & 0x3ff).unwrap_or(0);
    (f32::from(bits) / 512.0) - 1.0
}

fn cpu_matmul_bf16(weight: &[bf16], input: &[bf16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += f32::from(input[r * k + j]) * f32::from(weight[c * k + j]);
            }
            out[r * n + c] = acc;
        }
    }
    out
}

#[test]
fn cublaslt_bf16_matches_cpu_and_captures_graph() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let lt = CublasLt::new(stream)?;

    for &(m, n, k) in &[
        (1, 64, 2048),
        (8, 256, 2048),
        (17, 128, 512),
        (64, 512, 2048),
    ] {
        let w_h: Vec<bf16> = (0..n * k)
            .map(|i| bf16::from_f32(det_val(i + 1) * 0.25))
            .collect();
        let x_h: Vec<bf16> = (0..m * k)
            .map(|i| bf16::from_f32(det_val(i + 100_003) * 0.5))
            .collect();
        let w_d = stream.clone_htod(&w_h)?;
        let x_d = stream.clone_htod(&x_h)?;
        let mut out_d = stream.alloc_zeros::<bf16>(m * n)?;

        lt.gemm_bf16(stream, &w_d, &x_d, &mut out_d, m, n, k)?;
        let got = stream.clone_dtoh(&out_d)?;
        let want = cpu_matmul_bf16(&w_h, &x_h, m, n, k);

        let mut max_rel = 0.0f32;
        for (g, w) in got.iter().zip(&want) {
            let err = (f32::from(*g) - w).abs();
            max_rel = max_rel.max(err / w.abs().max(1.0));
        }
        assert!(
            max_rel < 0.01,
            "BF16 cuBLASLt ({m}x{n}x{k}) max_rel={max_rel}"
        );
    }

    // Verify CUDA graph capture + replay works with the cached algorithm and pre-allocated workspace.
    let (m, n, k) = (8, 256, 2048);
    let w_h: Vec<bf16> = (0..n * k)
        .map(|i| bf16::from_f32(det_val(i + 7) * 0.25))
        .collect();
    let x_h: Vec<bf16> = (0..m * k)
        .map(|i| bf16::from_f32(det_val(i + 99) * 0.5))
        .collect();
    let w_d = stream.clone_htod(&w_h)?;
    let x_d = stream.clone_htod(&x_h)?;
    let mut out_eager = stream.alloc_zeros::<bf16>(m * n)?;
    let mut out_graph = stream.alloc_zeros::<bf16>(m * n)?;

    // Warm heuristic cache outside capture, then capture and replay.
    lt.gemm_bf16(stream, &w_d, &x_d, &mut out_eager, m, n, k)?;
    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    lt.gemm_bf16(stream, &w_d, &x_d, &mut out_graph, m, n, k)?;
    let graph = stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
        .expect("captured cuBLASLt graph");
    graph.launch()?;

    let eager_h = stream.clone_dtoh(&out_eager)?;
    let graph_h = stream.clone_dtoh(&out_graph)?;
    assert_eq!(
        eager_h, graph_h,
        "CUDA graph replay must match eager BF16 output"
    );
    Ok(())
}

#[test]
fn cublaslt_fp8_rowwise_matches_cpu_and_captures_graph() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let lt = CublasLt::new(stream)?;
    if !lt.supports_fp8() {
        return Ok(());
    }
    let ops = Qwen4Ops::load(gpu.context())?;
    lt.reserve_fp8_scratch(stream, 2048 * 2048, 2048, 2048 * 512)?;

    for &(m, n, k) in &[
        (1, 256, 2048),
        (8, 512, 2048),
        (17, 256, 512),
        (64, 512, 2048),
    ] {
        let w_h: Vec<bf16> = (0..n * k)
            .map(|i| bf16::from_f32(det_val(i + 13) * 0.25))
            .collect();
        let x_h: Vec<bf16> = (0..m * k)
            .map(|i| bf16::from_f32(det_val(i + 50_021) * 0.5))
            .collect();
        let w_bf_d = stream.clone_htod(&w_h)?;
        let x_d = stream.clone_htod(&x_h)?;
        let mut w_q_d = stream.alloc_zeros::<u8>(n * k)?;
        let mut w_scale_d = stream.alloc_zeros::<f32>(n)?;
        ops.quantize_fp8_rows(stream, &w_bf_d, &mut w_q_d, &mut w_scale_d, n, k)?;

        let mut out_d = stream.alloc_zeros::<bf16>(m * n)?;
        let mut prods = [Fp8RawGemm {
            values: w_q_d.slice(..),
            scales: w_scale_d.slice(..),
            rows: n,
            k,
            x: x_d.slice(..),
            out: out_d.slice_mut(..),
        }];
        lt.gemm_fp8_raw_batch(stream, &ops, &mut prods, m)?;

        let got = stream.clone_dtoh(&out_d)?;
        let want = cpu_matmul_bf16(&w_h, &x_h, m, n, k);
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (g, w) in got.iter().zip(&want) {
            let e = f64::from(f32::from(*g) - *w);
            sum_sq_err += e * e;
            sum_sq_ref += f64::from(*w) * f64::from(*w);
        }
        let rel_rmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
        assert!(
            rel_rmse < 0.05,
            "FP8 rowwise cuBLASLt ({m}x{n}x{k}) rel_rmse={rel_rmse:.4}"
        );
    }

    // Verify CUDA graph capture + replay for FP8 rowwise batch.
    let (m, n, k) = (8, 256, 2048);
    let w_h: Vec<bf16> = (0..n * k)
        .map(|i| bf16::from_f32(det_val(i + 29) * 0.25))
        .collect();
    let x_h: Vec<bf16> = (0..m * k)
        .map(|i| bf16::from_f32(det_val(i + 77) * 0.5))
        .collect();
    let w_bf_d = stream.clone_htod(&w_h)?;
    let x_d = stream.clone_htod(&x_h)?;
    let mut w_q_d = stream.alloc_zeros::<u8>(n * k)?;
    let mut w_scale_d = stream.alloc_zeros::<f32>(n)?;
    ops.quantize_fp8_rows(stream, &w_bf_d, &mut w_q_d, &mut w_scale_d, n, k)?;

    let mut out_eager = stream.alloc_zeros::<bf16>(m * n)?;
    let mut out_graph = stream.alloc_zeros::<bf16>(m * n)?;
    {
        let mut prods = [Fp8RawGemm {
            values: w_q_d.slice(..),
            scales: w_scale_d.slice(..),
            rows: n,
            k,
            x: x_d.slice(..),
            out: out_eager.slice_mut(..),
        }];
        lt.gemm_fp8_raw_batch(stream, &ops, &mut prods, m)?;
    }

    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    {
        let mut prods = [Fp8RawGemm {
            values: w_q_d.slice(..),
            scales: w_scale_d.slice(..),
            rows: n,
            k,
            x: x_d.slice(..),
            out: out_graph.slice_mut(..),
        }];
        lt.gemm_fp8_raw_batch(stream, &ops, &mut prods, m)?;
    }
    let graph = stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
        .expect("captured cuBLASLt FP8 graph");
    graph.launch()?;

    let eager_h = stream.clone_dtoh(&out_eager)?;
    let graph_h = stream.clone_dtoh(&out_graph)?;
    assert_eq!(
        eager_h, graph_h,
        "CUDA graph replay must match eager FP8 output"
    );
    Ok(())
}
