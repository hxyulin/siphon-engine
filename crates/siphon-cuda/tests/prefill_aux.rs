//! Parity tests for the Wave 5 prefill auxiliary surgical winners:
//! - `moe_conv_residual_rows_2304` (29-row x 128-col uint4 tiled conv, 0 ulp bit-exact)
//! - `message_gate_rows_fp8_2304` / `message_gate_rows_2304` persistent-cluster group reuse
//!
//! Run on a GPU host with:
//! ```sh
//! cargo test --release -p siphon-cuda --test prefill_aux
//! ```

#![cfg(target_os = "linux")]

mod common;

use common::{assert_bf16_close, assert_f32_within_ulps, pseudo_random, pseudo_random_bf16};
use cudarc::driver::CudaSlice;
use half::bf16;
use siphon_cuda::{
    Gpu,
    ops::{
        QuantDest, QuantFormat,
        conv::Conv,
        elementwise::Elementwise,
        linear_fp8::{
            Fp8Gemm, Fp8GemmQuantized, Fp8Matrix, Fp8Rows, LinearFp8, Mxfp8Gemm, Mxfp8GemmQuantized,
        },
        misc::{
            GATE_SLOTS, GateNormQuant, GateOut3Buffers, GateOut3BuffersBf16, GateOut3Slot,
            GateRowsSlot, MessageMix, MessageMixBf16, Misc,
        },
        norm::Norm,
        routing::{
            DepthRows, DepthRowsBf16, DepthRowsQuant, DepthRowsQuantBf16, EXPERTS, NormDest,
            QuantNormDest, RouterRowsScratch, Routing, RowsPartial,
        },
    },
};

const HIDDEN: usize = 2304;
const GATE_RANK: usize = 64;
const TOP_K: usize = 8;
const EPS: f32 = 1e-6;

/// `moe_conv_residual_rows` against single-row `moe_conv_residual` across tile boundaries
/// (1, 2, 7, 29, 30, 61, 130 rows) with carried conv state. Bit-for-bit exact.
#[test]
fn moe_conv_residual_rows_parity_wide() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let conv = Conv::load(gpu.context())?;
    let weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 4, 301, 0.5, 0.0))?;
    let start = pseudo_random(3 * HIDDEN, 302, 2.0);
    let mut state_rows = stream.clone_htod(&start)?;
    let mut state_single = stream.clone_htod(&start)?;

    for (chunk, &rows) in [1usize, 2, 7, 29, 30, 61, 130].iter().enumerate() {
        let seed = 400 + 3 * chunk as u32;
        let experts = pseudo_random_bf16(rows * TOP_K * HIDDEN, seed, 2.0, 0.0);
        let routing: Vec<f32> = pseudo_random(rows * TOP_K, seed + 1, 1.0)
            .into_iter()
            .map(f32::abs)
            .collect();
        let residual = pseudo_random(rows * HIDDEN, seed + 2, 4.0);

        let mut want = Vec::with_capacity(rows * HIDDEN);
        for r in 0..rows {
            let e = stream.clone_htod(&experts[r * TOP_K * HIDDEN..(r + 1) * TOP_K * HIDDEN])?;
            let w = stream.clone_htod(&routing[r * TOP_K..(r + 1) * TOP_K])?;
            let res = stream.clone_htod(&residual[r * HIDDEN..(r + 1) * HIDDEN])?;
            let mut out = stream.alloc_zeros::<bf16>(HIDDEN)?;
            conv.moe_conv_residual(stream, &e, &w, &weight, &mut state_single, &res, &mut out)?;
            want.extend(stream.clone_dtoh(&out)?);
        }

        let experts_dev = stream.clone_htod(&experts)?;
        let routing_dev = stream.clone_htod(&routing)?;
        let residual_dev = stream.clone_htod(&residual)?;
        let mut combined = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        let mut got = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        conv.moe_conv_residual_rows(
            stream,
            &experts_dev,
            &routing_dev,
            &weight,
            &mut state_rows,
            &residual_dev,
            &mut combined,
            &mut got,
            rows,
        )?;
        let label = format!("moe_conv_residual_rows chunk {chunk} ({rows} rows)");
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

/// Persistent-cluster `message_gate_rows_fp8_2304` and `message_gate_rows_2304` across
/// multiple 8-row groups (65 and 256 rows, 1 and 3 gates): bit-for-bit identical to
/// single-group launches.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests BF16 and FP8 persistent-cluster row invariance"
)]
fn message_gate_rows_persistent_cluster_parity() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let misc = Misc::load(gpu.context())?;
    let fp8 = LinearFp8::load(gpu.context())?;

    let downs: Vec<CudaSlice<bf16>> = (0..GATE_SLOTS)
        .map(|g| {
            Ok(stream.clone_htod(&pseudo_random_bf16(
                GATE_RANK * 2 * HIDDEN,
                700 + g as u32,
                0.05,
                0.0,
            ))?)
        })
        .collect::<anyhow::Result<_>>()?;
    let forgets: Vec<CudaSlice<bf16>> = (0..GATE_SLOTS)
        .map(|g| {
            Ok(stream.clone_htod(&pseudo_random_bf16(
                HIDDEN * GATE_RANK,
                710 + g as u32,
                0.3,
                0.0,
            ))?)
        })
        .collect::<anyhow::Result<_>>()?;
    let gains: Vec<CudaSlice<bf16>> = (0..GATE_SLOTS)
        .map(|g| {
            Ok(stream.clone_htod(&pseudo_random_bf16(
                HIDDEN * GATE_RANK,
                720 + g as u32,
                0.3,
                0.0,
            ))?)
        })
        .collect::<anyhow::Result<_>>()?;
    let gates_fp8: Vec<[Fp8Matrix; 3]> = (0..GATE_SLOTS)
        .map(|g| {
            Ok([
                fp8.quantize_any(stream, &downs[g], GATE_RANK, 2 * HIDDEN)?,
                fp8.quantize_any(stream, &forgets[g], HIDDEN, GATE_RANK)?,
                fp8.quantize_any(stream, &gains[g], HIDDEN, GATE_RANK)?,
            ])
        })
        .collect::<anyhow::Result<_>>()?;
    let norm_weights: Vec<CudaSlice<bf16>> = (0..GATE_SLOTS)
        .map(|g| Ok(stream.clone_htod(&pseudo_random_bf16(HIDDEN, 730 + g as u32, 0.5, 1.0))?))
        .collect::<anyhow::Result<_>>()?;

    for &(rows, n_gates, use_fp8) in &[
        (65usize, 3usize, true),
        (256, 3, true),
        (256, 1, true),
        (65, 3, false),
    ] {
        let nb = 3;
        let cand = nb + 1;
        let probs_stride = 4 * cand;
        let x_state: Vec<CudaSlice<bf16>> = (0..n_gates)
            .map(|g| {
                Ok(stream.clone_htod(&pseudo_random_bf16(
                    rows * HIDDEN,
                    740 + g as u32,
                    1.5,
                    0.0,
                ))?)
            })
            .collect::<anyhow::Result<_>>()?;
        let x_msg: Vec<CudaSlice<bf16>> = (0..n_gates)
            .map(|g| {
                Ok(stream.clone_htod(&pseudo_random_bf16(
                    rows * HIDDEN,
                    750 + g as u32,
                    1.5,
                    0.0,
                ))?)
            })
            .collect::<anyhow::Result<_>>()?;
        let h_dev = stream.clone_htod(&pseudo_random(rows * HIDDEN, 760, 2.0))?;
        let m_dev = stream.clone_htod(&pseudo_random(rows * HIDDEN, 761, 2.0))?;
        let blocks_host = pseudo_random(nb * rows * HIDDEN, 762, 2.0);
        let blocks_dev = stream.clone_htod(&blocks_host)?;
        let probs_host: Vec<f32> = pseudo_random(rows * probs_stride, 763, 0.5)
            .into_iter()
            .map(f32::abs)
            .collect();
        let probs_dev = stream.clone_htod(&probs_host)?;

        let mut outs: Vec<CudaSlice<f32>> = (0..n_gates)
            .map(|_| Ok(stream.alloc_zeros(rows * HIDDEN)?))
            .collect::<anyhow::Result<_>>()?;
        let mut normeds: Vec<CudaSlice<bf16>> = (0..n_gates)
            .map(|_| Ok(stream.alloc_zeros(rows * HIDDEN)?))
            .collect::<anyhow::Result<_>>()?;
        {
            let mut slots: Vec<GateRowsSlot<'_>> = (0..n_gates)
                .zip(outs.iter_mut())
                .zip(normeds.iter_mut())
                .map(|((g, out), normed)| GateRowsSlot {
                    down: Some(&downs[g]),
                    fp8: use_fp8.then_some(&gates_fp8[g]),
                    forget: &forgets[g],
                    gain: &gains[g],
                    x_state: x_state[g].as_view(),
                    x_message: x_msg[g].as_view(),
                    h: h_dev.as_view(),
                    probs: probs_dev.slice(g * cand..),
                    norm: (&norm_weights[g], normed.as_view_mut()),
                    out: Some(out.as_view_mut()),
                })
                .collect();
            misc.message_gate_rows(
                stream,
                &mut slots,
                [HIDDEN, HIDDEN],
                HIDDEN,
                (&m_dev, HIDDEN),
                &blocks_dev.as_view(),
                probs_stride,
                EPS,
                rows,
            )?;
        }

        // Check representative 8-row slices (first, middle, last) run standalone (1 cluster iter)
        // match the persistent multi-group launch bit for bit.
        for &r0 in &[0usize, 24, rows - rows.min(8)] {
            let chunk = (rows - r0).min(8);
            let mut chunk_blocks = Vec::with_capacity(nb * chunk * HIDDEN);
            for b in 0..nb {
                let start = (b * rows + r0) * HIDDEN;
                chunk_blocks.extend_from_slice(&blocks_host[start..start + chunk * HIDDEN]);
            }
            let chunk_blocks_dev = stream.clone_htod(&chunk_blocks)?;
            let mut ref_outs: Vec<CudaSlice<f32>> = (0..n_gates)
                .map(|_| Ok(stream.alloc_zeros(chunk * HIDDEN)?))
                .collect::<anyhow::Result<_>>()?;
            let mut ref_normeds: Vec<CudaSlice<bf16>> = (0..n_gates)
                .map(|_| Ok(stream.alloc_zeros(chunk * HIDDEN)?))
                .collect::<anyhow::Result<_>>()?;
            {
                let mut slots: Vec<GateRowsSlot<'_>> = (0..n_gates)
                    .zip(ref_outs.iter_mut())
                    .zip(ref_normeds.iter_mut())
                    .map(|((g, out), normed)| GateRowsSlot {
                        down: Some(&downs[g]),
                        fp8: use_fp8.then_some(&gates_fp8[g]),
                        forget: &forgets[g],
                        gain: &gains[g],
                        x_state: x_state[g].slice(r0 * HIDDEN..(r0 + chunk) * HIDDEN),
                        x_message: x_msg[g].slice(r0 * HIDDEN..(r0 + chunk) * HIDDEN),
                        h: h_dev.slice(r0 * HIDDEN..(r0 + chunk) * HIDDEN),
                        probs: probs_dev.slice(r0 * probs_stride + g * cand..),
                        norm: (&norm_weights[g], normed.as_view_mut()),
                        out: Some(out.as_view_mut()),
                    })
                    .collect();
                misc.message_gate_rows(
                    stream,
                    &mut slots,
                    [HIDDEN, HIDDEN],
                    HIDDEN,
                    (&m_dev.slice(r0 * HIDDEN..(r0 + chunk) * HIDDEN), HIDDEN),
                    &chunk_blocks_dev.as_view(),
                    probs_stride,
                    EPS,
                    chunk,
                )?;
            }
            for g in 0..n_gates {
                let full_out = stream.clone_dtoh(&outs[g])?;
                let full_norm = stream.clone_dtoh(&normeds[g])?;
                let span = r0 * HIDDEN..(r0 + chunk) * HIDDEN;
                let label =
                    format!("gate_rows rows={rows} n={n_gates} fp8={use_fp8} r0={r0} g={g}");
                assert_f32_within_ulps(
                    &format!("{label} out"),
                    &full_out[span.clone()],
                    &stream.clone_dtoh(&ref_outs[g])?,
                    0,
                );
                assert_bf16_close(
                    &format!("{label} normed"),
                    &full_norm[span],
                    &stream.clone_dtoh(&ref_normeds[g])?,
                    0,
                );
            }
        }
    }
    Ok(())
}

/// 2-term BF16 tensor-core `moe_router_logits_tc_rows_2304` + warp bitonic
/// `moe_router_route_rows_2304` match single-row `moe_router` across adaptive K-splits
/// (`rows = 64, 65, 512, 2048`), including exact tie-breaking on duplicated expert weights.
#[test]
fn moe_router_rows_tc_parity() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;

    let mut router_host = pseudo_random(EXPERTS * HIDDEN, 901, 0.03);
    // Duplicate pairs of expert weights so ties exercise exact lower-index tie-breaking.
    for e in [3usize, 10, 20, 40] {
        let partner = e ^ 64;
        router_host.copy_within(e * HIDDEN..(e + 1) * HIDDEN, partner * HIDDEN);
    }
    let mut bias_host = pseudo_random(EXPERTS, 902, 0.05);
    for e in [3usize, 10, 20, 40] {
        bias_host[e ^ 64] = bias_host[e];
    }
    let router = stream.clone_htod(&router_host)?;
    let bias = stream.clone_htod(&bias_host)?;

    for &rows in &[64usize, 65, 512, 2048] {
        let x_host = pseudo_random_bf16(rows * HIDDEN, 910 + rows as u32, 1.0, 0.0);
        let x_dev = stream.clone_htod(&x_host)?;
        let mut logits_dev = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
        let mut indices_dev = stream.alloc_zeros::<i32>(rows * TOP_K)?;
        let mut weights_dev = stream.alloc_zeros::<f32>(rows * TOP_K)?;
        let mut scratch = RouterRowsScratch::new(stream, rows)?;
        routing.moe_router_rows(
            stream,
            &x_dev,
            &router,
            &bias,
            &mut logits_dev,
            &mut indices_dev,
            &mut weights_dev,
            &mut scratch,
            8.0,
            rows,
        )?;
        let got_logits = stream.clone_dtoh(&logits_dev)?;
        let got_indices = stream.clone_dtoh(&indices_dev)?;
        let got_weights = stream.clone_dtoh(&weights_dev)?;

        // Check representative rows (start, tile boundaries, end) against single-row F32 router.
        let sample_rows: Vec<usize> = [0, 1, 31, 63, rows / 2, rows - 1]
            .into_iter()
            .filter(|&r| r < rows)
            .collect();
        for r in sample_rows {
            // Reference logits via router_logits F32 + expert_routing directly on the same x_host.
            let x_row_bf16 = stream.clone_htod(&x_host[r * HIDDEN..(r + 1) * HIDDEN])?;
            let mut ref_logits_dev = stream.alloc_zeros::<f32>(EXPERTS)?;
            routing.router_logits(
                stream,
                &x_row_bf16,
                &router,
                &mut ref_logits_dev,
                siphon_cuda::ops::routing::RouterMatmul::F32,
            )?;
            let mut ref_idx_dev = stream.alloc_zeros::<i32>(TOP_K)?;
            let mut ref_w_dev = stream.alloc_zeros::<f32>(TOP_K)?;
            routing.expert_routing(
                stream,
                &ref_logits_dev,
                &bias,
                &mut ref_idx_dev,
                &mut ref_w_dev,
                8.0,
            )?;
            let ref_logits = stream.clone_dtoh(&ref_logits_dev)?;
            let ref_idx = stream.clone_dtoh(&ref_idx_dev)?;
            let ref_w = stream.clone_dtoh(&ref_w_dev)?;

            let gl = &got_logits[r * EXPERTS..(r + 1) * EXPERTS];
            for (e, (&g, &w)) in gl.iter().zip(&ref_logits).enumerate() {
                let err = (g - w).abs();
                assert!(
                    err <= 1e-5,
                    "router_tc rows={rows} row={r} expert={e}: got {g:e}, want {w:e} (err {err:e})"
                );
            }
            let gi = &got_indices[r * TOP_K..(r + 1) * TOP_K];
            let gw = &got_weights[r * TOP_K..(r + 1) * TOP_K];
            let mut gp: Vec<(i32, f32)> = gi.iter().copied().zip(gw.iter().copied()).collect();
            let mut wp: Vec<(i32, f32)> =
                ref_idx.iter().copied().zip(ref_w.iter().copied()).collect();
            gp.sort_by_key(|&(e, _)| e);
            wp.sort_by_key(|&(e, _)| e);
            for k in 0..TOP_K {
                assert_eq!(
                    gp[k].0, wp[k].0,
                    "router_tc rows={rows} row={r}: expert mismatch got={gi:?} want={ref_idx:?}"
                );
                let werr = (gp[k].1 - wp[k].1).abs();
                assert!(
                    werr <= 2e-6,
                    "router_tc rows={rows} row={r} slot={k}: weight got {} want {} (err {werr:e})",
                    gp[k].1,
                    wp[k].1
                );
            }
        }
    }
    Ok(())
}

/// Fused `attention_gate_quant_mxfp8` + `gemm_mxfp8_quantized` matches unfused
/// `attention_gate` + `gemm_mxfp8` bit for bit (0 ULP).
#[test]
fn attention_gate_quant_mxfp8_parity() -> anyhow::Result<()> {
    const Q_DIMS: usize = 24 * 128;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let elem = Elementwise::load(gpu.context())?;
    let fp8 = LinearFp8::load(gpu.context())?;

    let wo_bf16 = stream.clone_htod(&pseudo_random_bf16(HIDDEN * Q_DIMS, 950, 0.05, 0.0))?;
    let wo_mxfp8 = fp8.quantize_mxfp8(stream, &wo_bf16, HIDDEN, Q_DIMS)?;

    for &rows in &[2usize, 33, 130, 512] {
        let attn = stream.clone_htod(&pseudo_random_bf16(
            rows * Q_DIMS,
            951 + rows as u32,
            2.0,
            0.0,
        ))?;
        let gate = stream.clone_htod(&pseudo_random_bf16(
            rows * Q_DIMS,
            961 + rows as u32,
            3.0,
            0.0,
        ))?;

        let mut gated = stream.alloc_zeros::<bf16>(rows * Q_DIMS)?;
        let mut ref_out = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        let mut ref_scratch = Fp8Rows::new(stream, rows * Q_DIMS)?;
        elem.attention_gate(stream, &attn, &gate, &mut gated)?;
        fp8.gemm_mxfp8(
            stream,
            &mut [Mxfp8Gemm {
                weight: &wo_mxfp8,
                x: gated.as_view(),
                out: ref_out.as_view_mut(),
            }],
            rows,
            &mut ref_scratch,
        )?;

        let mut got_out = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        let mut got_scratch = Fp8Rows::new(stream, rows * Q_DIMS)?;
        {
            let mut slots = got_scratch.split_slots_mut(rows, Q_DIMS, 1)?;
            let (mut vals, mut scls) = slots.pop().expect("1 slot");
            elem.attention_gate_quant_mxfp8(stream, &attn, &gate, &mut vals, &mut scls)?;
        }
        fp8.gemm_mxfp8_quantized(
            stream,
            &mut [Mxfp8GemmQuantized {
                weight: &wo_mxfp8,
                x_offset: 0,
                out: got_out.as_view_mut(),
            }],
            rows,
            &got_scratch,
        )?;

        assert_eq!(
            stream.clone_dtoh(got_scratch.values())?,
            stream.clone_dtoh(ref_scratch.values())?,
            "attention_gate_quant_mxfp8 rows={rows}: MXFP8 values"
        );
        assert_eq!(
            stream.clone_dtoh(got_scratch.scales())?,
            stream.clone_dtoh(ref_scratch.scales())?,
            "attention_gate_quant_mxfp8 rows={rows}: MXFP8 scales"
        );
        assert_bf16_close(
            &format!("attention_gate_quant_mxfp8 rows={rows}: gemm_mxfp8 out"),
            &stream.clone_dtoh(&got_out)?,
            &stream.clone_dtoh(&ref_out)?,
            0,
        );
    }
    Ok(())
}

/// Fused strided `depth_attention_rows_quant` (`NQ = 4` message halves at col 2304 + `NQ = 3`
/// state halves at col 0, `dst_stride = 4608`) + `gemm_quantized` matches unfused
/// `depth_attention_rows` -> BF16 `[rows, 4608]` -> `gemm` bit for bit (0 ULP).
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end unfused vs fused strided NQ=4+NQ=3 message-gate parity"
)]
fn depth_attention_rows_quant_strided_nq4_parity() -> anyhow::Result<()> {
    const ROWS: usize = 130;
    const NB: usize = 2;
    if !siphon_cuda::BLOCK_SCALED_MMA {
        return Ok(());
    }
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let fp8 = LinearFp8::load(gpu.context())?;

    let blocks = stream.clone_htod(&pseudo_random(NB * ROWS * HIDDEN, 970, 1.5))?;
    let bank_normed = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 971, 1.5))?;
    let partial_bf16 = stream.clone_htod(&pseudo_random_bf16(ROWS * HIDDEN, 972, 1.5, 0.0))?;
    let q4 = stream.clone_htod(&pseudo_random(4 * HIDDEN, 973, 0.5))?;
    let q3 = stream.clone_htod(&pseudo_random(3 * HIDDEN, 974, 0.5))?;
    let downs_fp8: Vec<Fp8Matrix> = (0..4u32)
        .map(|g| {
            let w = stream.clone_htod(&pseudo_random_bf16(
                GATE_RANK * 2 * HIDDEN,
                980 + g,
                0.05,
                0.0,
            ))?;
            fp8.quantize_any(stream, &w, GATE_RANK, 2 * HIDDEN)
        })
        .collect::<anyhow::Result<_>>()?;

    // Reference: unfused BF16 strided writes + LinearFp8::gemm.
    let mut ref_inputs: [CudaSlice<bf16>; 4] = [
        stream.alloc_zeros(ROWS * 2 * HIDDEN)?,
        stream.alloc_zeros(ROWS * 2 * HIDDEN)?,
        stream.alloc_zeros(ROWS * 2 * HIDDEN)?,
        stream.alloc_zeros(ROWS * 2 * HIDDEN)?,
    ];
    let mut ref_probs = stream.alloc_zeros::<f32>(ROWS * 4 * (NB + 1))?;
    {
        let dests = ref_inputs.each_mut().map(|x| {
            let end = (ROWS - 1) * (2 * HIDDEN) + HIDDEN + HIDDEN;
            Some(NormDest {
                out: x.slice_mut(HIDDEN..end),
                weight: None,
            })
        });
        routing.depth_attention_rows(
            stream,
            DepthRows {
                blocks: blocks.as_view(),
                partial: RowsPartial::Normalized(bank_normed.as_view()),
                normed_partial: None,
                queries: &q4,
                out: None,
                probs: Some(ref_probs.as_view_mut()),
                dests,
                dst_stride: 2 * HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    {
        let [g0, g1, g2, _] = &mut ref_inputs;
        let end = (ROWS - 1) * (2 * HIDDEN) + HIDDEN;
        let [d0, d1, d2] = [g0, g1, g2].map(|g| {
            Some(NormDest {
                out: g.slice_mut(..end),
                weight: None,
            })
        });
        routing.depth_attention_rows(
            stream,
            DepthRows {
                blocks: blocks.as_view(),
                partial: RowsPartial::Bf16(partial_bf16.as_view()),
                normed_partial: None,
                queries: &q3,
                out: None,
                probs: None,
                dests: [d0, d1, d2, None],
                dst_stride: 2 * HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    let mut ref_down = stream.alloc_zeros::<bf16>(3 * ROWS * GATE_RANK)?;
    let mut ref_dense = Fp8Rows::new(stream, 4 * ROWS * 2 * HIDDEN)?;
    {
        let (d0, mut rest) = ref_down.split_at_mut(ROWS * GATE_RANK);
        let (d1, d2) = rest.split_at_mut(ROWS * GATE_RANK);
        fp8.gemm(
            stream,
            &mut [
                Fp8Gemm {
                    weight: &downs_fp8[0],
                    x: ref_inputs[0].as_view(),
                    out: d0,
                },
                Fp8Gemm {
                    weight: &downs_fp8[1],
                    x: ref_inputs[1].as_view(),
                    out: d1,
                },
                Fp8Gemm {
                    weight: &downs_fp8[2],
                    x: ref_inputs[2].as_view(),
                    out: d2,
                },
            ],
            ROWS,
            &mut ref_dense,
        )?;
    }

    // Fused: strided depth_attention_rows_quant directly into Fp8Rows + gemm_quantized.
    let mut got_dense = Fp8Rows::new(stream, 4 * ROWS * 2 * HIDDEN)?;
    let mut got_probs = stream.alloc_zeros::<f32>(ROWS * 4 * (NB + 1))?;
    {
        let [s0, s1, s2, s3]: [_; 4] = got_dense
            .split_slots_range_mut(ROWS, 2 * HIDDEN, 0, 4)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 4 slots"))?;
        let dests = [s0, s1, s2, s3].map(|(values, scales)| {
            Some(QuantNormDest {
                out: None,
                weight: None,
                quant: QuantDest {
                    format: QuantFormat::Mxfp8,
                    values,
                    scales,
                    outer: None,
                },
            })
        });
        routing.depth_attention_rows_quant(
            stream,
            DepthRowsQuant {
                blocks: blocks.as_view(),
                partial: RowsPartial::Normalized(bank_normed.as_view()),
                normed_partial: None,
                queries: &q4,
                out: None,
                probs: Some(got_probs.as_view_mut()),
                dests,
                dst_stride: 2 * HIDDEN,
                quant_col_offset: HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    {
        let [s0, s1, s2]: [_; 3] = got_dense
            .split_slots_range_mut(ROWS, 2 * HIDDEN, 0, 3)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 3 slots"))?;
        let [d0, d1, d2] = [s0, s1, s2].map(|(values, scales)| {
            Some(QuantNormDest {
                out: None,
                weight: None,
                quant: QuantDest {
                    format: QuantFormat::Mxfp8,
                    values,
                    scales,
                    outer: None,
                },
            })
        });
        routing.depth_attention_rows_quant(
            stream,
            DepthRowsQuant {
                blocks: blocks.as_view(),
                partial: RowsPartial::Bf16(partial_bf16.as_view()),
                normed_partial: None,
                queries: &q3,
                out: None,
                probs: None,
                dests: [d0, d1, d2, None],
                dst_stride: 2 * HIDDEN,
                quant_col_offset: 0,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    let mut got_down = stream.alloc_zeros::<bf16>(3 * ROWS * GATE_RANK)?;
    {
        let (d0, mut rest) = got_down.split_at_mut(ROWS * GATE_RANK);
        let (d1, d2) = rest.split_at_mut(ROWS * GATE_RANK);
        let slot_vals = ROWS * 2 * HIDDEN;
        fp8.gemm_quantized(
            stream,
            &mut [
                Fp8GemmQuantized {
                    weight: &downs_fp8[0],
                    x_offset: 0,
                    out: d0,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[1],
                    x_offset: slot_vals,
                    out: d1,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[2],
                    x_offset: 2 * slot_vals,
                    out: d2,
                },
            ],
            ROWS,
            &got_dense,
        )?;
    }

    assert_f32_within_ulps(
        "depth_attention_rows_quant strided nq4 probs",
        &stream.clone_dtoh(&got_probs)?,
        &stream.clone_dtoh(&ref_probs)?,
        0,
    );
    assert_eq!(
        &stream.clone_dtoh(got_dense.values())?[..3 * ROWS * 2 * HIDDEN],
        &stream.clone_dtoh(ref_dense.values())?[..3 * ROWS * 2 * HIDDEN],
        "depth_attention_rows_quant strided nq4 values"
    );
    assert_eq!(
        &stream.clone_dtoh(got_dense.scales())?[..3 * ROWS * 2 * HIDDEN / 32],
        &stream.clone_dtoh(ref_dense.scales())?[..3 * ROWS * 2 * HIDDEN / 32],
        "depth_attention_rows_quant strided nq4 scales"
    );
    assert_bf16_close(
        "depth_attention_rows_quant strided nq4 down",
        &stream.clone_dtoh(&got_down)?,
        &stream.clone_dtoh(&ref_down)?,
        0,
    );
    Ok(())
}

/// Parity of BF16-state depth attention, `unweighted_rms_norm_bf16_to_bf16`, linearized
/// message-bank precompute (`message_bank_quant_gram_bf16` + `message_bank_probs_bf16` +
/// `gemm_quantized_strided` + `message_bank_combine_down_bf16`), and split-down `W_down_L @ x_h + W_down_R @ x_m`
/// against the F32 / concatenated reference path.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end parity across BF16 norm, depth attention, and linearized message bank"
)]
fn bf16_state_depth_attention_and_linearized_message_bank_match_f32() -> anyhow::Result<()> {
    const ROWS: usize = 37;
    const NB: usize = 1;
    const C: usize = NB + 1;
    const LOOPED: usize = 2;
    const SLOTS: usize = 4;

    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let norm = Norm::load(gpu.context())?;
    let routing = Routing::load(gpu.context())?;
    let fp8 = LinearFp8::load(gpu.context())?;

    // 1. unweighted_rms_norm_bf16_to_bf16 vs unweighted_rms_norm_bf16 rounded to BF16.
    let raw_hidden = stream.clone_htod(&pseudo_random_bf16(ROWS * HIDDEN, 9101, 2.0, 0.0))?;
    let mut bank_normed_f32 = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
    let mut bank_normed_bf16 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    norm.unweighted_rms_norm_bf16(stream, &raw_hidden, &mut bank_normed_f32, EPS)?;
    norm.unweighted_rms_norm_bf16_to_bf16(stream, &raw_hidden, &mut bank_normed_bf16, EPS)?;
    let ref_bn: Vec<bf16> = stream
        .clone_dtoh(&bank_normed_f32)?
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    assert_bf16_close(
        "unweighted_rms_norm_bf16_to_bf16",
        &stream.clone_dtoh(&bank_normed_bf16)?,
        &ref_bn,
        0,
    );

    // 2. depth_attention_rows_bf16 (NQ=3) vs F32 depth_attention_rows on BF16-representable inputs.
    let blocks_bf16_host = pseudo_random_bf16(NB * ROWS * HIDDEN, 9102, 1.0, 0.0);
    let blocks_f32_host: Vec<f32> = blocks_bf16_host.iter().map(|x| x.to_f32()).collect();
    let blocks_bf16 = stream.clone_htod(&blocks_bf16_host)?;
    let blocks_f32 = stream.clone_htod(&blocks_f32_host)?;
    let partial_bf16 = stream.clone_htod(&pseudo_random_bf16(ROWS * HIDDEN, 9103, 1.5, 0.0))?;
    let queries3 = stream.clone_htod(&pseudo_random(3 * HIDDEN, 9104, 1.0))?;

    let mut out_f32 = stream.alloc_zeros::<f32>(3 * ROWS * HIDDEN)?;
    let mut out_bf16 = stream.alloc_zeros::<bf16>(3 * ROWS * HIDDEN)?;
    let mut dst_f32 = [
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
    ];
    let mut dst_bf16 = [
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
    ];
    {
        let [d0, d1, d2] = &mut dst_f32;
        routing.depth_attention_rows(
            stream,
            DepthRows {
                blocks: blocks_f32.as_view(),
                partial: RowsPartial::Bf16(partial_bf16.as_view()),
                normed_partial: None,
                queries: &queries3,
                out: Some(out_f32.as_view_mut()),
                probs: None,
                dests: [
                    Some(NormDest {
                        out: d0.as_view_mut(),
                        weight: None,
                    }),
                    Some(NormDest {
                        out: d1.as_view_mut(),
                        weight: None,
                    }),
                    Some(NormDest {
                        out: d2.as_view_mut(),
                        weight: None,
                    }),
                    None,
                ],
                dst_stride: HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    {
        let [d0, d1, d2] = &mut dst_bf16;
        routing.depth_attention_rows_bf16(
            stream,
            DepthRowsBf16 {
                blocks: blocks_bf16.as_view(),
                partial: RowsPartial::Bf16(partial_bf16.as_view()),
                normed_partial: None,
                queries: &queries3,
                out: Some(out_bf16.as_view_mut()),
                probs: None,
                dests: [
                    Some(NormDest {
                        out: d0.as_view_mut(),
                        weight: None,
                    }),
                    Some(NormDest {
                        out: d1.as_view_mut(),
                        weight: None,
                    }),
                    Some(NormDest {
                        out: d2.as_view_mut(),
                        weight: None,
                    }),
                    None,
                ],
                dst_stride: HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    let out_f32_as_bf16: Vec<bf16> = stream
        .clone_dtoh(&out_f32)?
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    assert_bf16_close(
        "depth_attention_rows_bf16 out",
        &stream.clone_dtoh(&out_bf16)?,
        &out_f32_as_bf16,
        0,
    );
    for k in 0..3 {
        assert_bf16_close(
            &format!("depth_attention_rows_bf16 dst[{k}]"),
            &stream.clone_dtoh(&dst_bf16[k])?,
            &stream.clone_dtoh(&dst_f32[k])?,
            0,
        );
    }

    // 3. Linearized message-bank precompute vs per-layer `depth_attention_rows_quant_bf16(NQ=4)`
    //    + strided FP8 GEMM (`W_down_R @ x_m`).
    let msg_queries_host = pseudo_random(LOOPED * SLOTS * HIDDEN, 9105, 1.0);
    let msg_queries = stream.clone_htod(&msg_queries_host)?;
    let downs_fp8: Vec<Fp8Matrix> = (0..LOOPED * SLOTS)
        .map(|i| {
            let w = stream.clone_htod(&pseudo_random_bf16(
                GATE_RANK * 2 * HIDDEN,
                9200 + i as u32,
                0.5,
                0.0,
            ))?;
            fp8.quantize_any(stream, &w, GATE_RANK, 2 * HIDDEN)
        })
        .collect::<anyhow::Result<_>>()?;

    // Reference: per-layer `depth_attention_rows_quant_bf16` (NQ=4) + strided GEMM.
    let mut ref_probs = stream.alloc_zeros::<f32>(LOOPED * ROWS * SLOTS * C)?;
    let mut ref_down_msg = stream.alloc_zeros::<bf16>(LOOPED * SLOTS * ROWS * GATE_RANK)?;
    let mut dense = Fp8Rows::new(stream, ROWS * SLOTS * HIDDEN)?;
    let mh = ROWS * HIDDEN;
    let mr = ROWS * GATE_RANK;
    for l in 0..LOOPED {
        let [s0, s1, s2, s3]: [_; SLOTS] = dense
            .split_slots_range_mut(ROWS, HIDDEN, 0, SLOTS)?
            .try_into()
            .ok()
            .unwrap();
        let [d0, d1, d2, d3] = [s0, s1, s2, s3].map(|(values, scales)| {
            Some(QuantNormDest {
                out: None,
                weight: None,
                quant: QuantDest {
                    format: QuantFormat::Mxfp8,
                    values,
                    scales,
                    outer: None,
                },
            })
        });
        let p_set = ROWS * SLOTS * C;
        routing.depth_attention_rows_quant_bf16(
            stream,
            DepthRowsQuantBf16 {
                blocks: blocks_bf16.as_view(),
                partial: RowsPartial::NormalizedBf16(bank_normed_bf16.as_view()),
                normed_partial: None,
                queries: &msg_queries.slice(l * SLOTS * HIDDEN..(l + 1) * SLOTS * HIDDEN),
                out: None,
                probs: Some(ref_probs.slice_mut(l * p_set..(l + 1) * p_set)),
                dests: [d0, d1, d2, d3],
                dst_stride: HIDDEN,
                quant_col_offset: 0,
                rows: ROWS,
            },
            EPS,
        )?;
        let base = l * SLOTS * mr;
        let mut layer_out = ref_down_msg.slice_mut(base..base + SLOTS * mr);
        let (o0, mut rest) = layer_out.split_at_mut(mr);
        let (o1, mut rest) = rest.split_at_mut(mr);
        let (o2, o3) = rest.split_at_mut(mr);
        fp8.gemm_quantized_strided(
            stream,
            &mut [
                Fp8GemmQuantized {
                    weight: &downs_fp8[l * SLOTS],
                    x_offset: 0,
                    out: o0,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[l * SLOTS + 1],
                    x_offset: mh,
                    out: o1,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[l * SLOTS + 2],
                    x_offset: 2 * mh,
                    out: o2,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[l * SLOTS + 3],
                    x_offset: 3 * mh,
                    out: o3,
                },
            ],
            ROWS,
            HIDDEN,
            HIDDEN,
            &dense,
        )?;
    }

    // Linearized candidate path.
    let mut got_probs = stream.alloc_zeros::<f32>(LOOPED * ROWS * SLOTS * C)?;
    let mut gram = stream.alloc_zeros::<f32>(ROWS * 16)?;
    let mut norm_probs = stream.alloc_zeros::<f32>(LOOPED * SLOTS * ROWS * C)?;
    let mut cand_down = stream.alloc_zeros::<bf16>(C * LOOPED * SLOTS * ROWS * GATE_RANK)?;
    let mut got_down_msg = stream.alloc_zeros::<bf16>(LOOPED * SLOTS * ROWS * GATE_RANK)?;
    {
        let mut q_slots = dense.split_slots_mut(ROWS, C * HIDDEN, 1)?;
        let (mut qv, mut qs) = q_slots.pop().unwrap();
        routing.message_bank_quant_gram_bf16(
            stream,
            &blocks_bf16.as_view(),
            &bank_normed_bf16.as_view(),
            &mut qv,
            &mut qs,
            &mut gram.as_view_mut(),
            ROWS,
        )?;
    }
    routing.message_bank_probs_bf16(
        stream,
        &blocks_bf16.as_view(),
        &bank_normed_bf16.as_view(),
        &msg_queries,
        &gram.as_view(),
        &mut got_probs.as_view_mut(),
        &mut norm_probs.as_view_mut(),
        ROWS,
        EPS,
    )?;
    let slot_rows = LOOPED * SLOTS * ROWS;
    let cand_stride = slot_rows * GATE_RANK;
    for c in 0..C {
        let mut slice = cand_down.slice_mut(c * cand_stride..(c + 1) * cand_stride);
        let (o0, mut r) = slice.split_at_mut(mr);
        let (o1, mut r) = r.split_at_mut(mr);
        let (o2, mut r) = r.split_at_mut(mr);
        let (o3, mut r) = r.split_at_mut(mr);
        let (o4, mut r) = r.split_at_mut(mr);
        let (o5, mut r) = r.split_at_mut(mr);
        let (o6, o7) = r.split_at_mut(mr);
        let x_offset = c * mh;
        fp8.gemm_quantized_strided(
            stream,
            &mut [
                Fp8GemmQuantized {
                    weight: &downs_fp8[0],
                    x_offset,
                    out: o0,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[1],
                    x_offset,
                    out: o1,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[2],
                    x_offset,
                    out: o2,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[3],
                    x_offset,
                    out: o3,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[4],
                    x_offset,
                    out: o4,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[5],
                    x_offset,
                    out: o5,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[6],
                    x_offset,
                    out: o6,
                },
                Fp8GemmQuantized {
                    weight: &downs_fp8[7],
                    x_offset,
                    out: o7,
                },
            ],
            ROWS,
            HIDDEN,
            HIDDEN,
            &dense,
        )?;
    }
    routing.message_bank_combine_down_bf16(
        stream,
        &cand_down.as_view(),
        &norm_probs.as_view(),
        &mut got_down_msg.as_view_mut(),
        slot_rows,
        C,
    )?;

    let ref_p = stream.clone_dtoh(&ref_probs)?;
    let got_p = stream.clone_dtoh(&got_probs)?;
    let max_prob_diff = ref_p
        .iter()
        .zip(&got_p)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_prob_diff < 1e-4,
        "linearized message_bank_probs max diff {max_prob_diff}"
    );
    let ref_dm: Vec<f32> = stream
        .clone_dtoh(&ref_down_msg)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let got_dm: Vec<f32> = stream
        .clone_dtoh(&got_down_msg)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let rms_diff = (ref_dm
        .iter()
        .zip(&got_dm)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        / ref_dm.len() as f32)
        .sqrt();
    let rms_ref = (ref_dm.iter().map(|a| a * a).sum::<f32>() / ref_dm.len() as f32).sqrt();
    // Both paths quantize activations to MXFP8 E4M3 (3 mantissa bits -> ~3.6% pairwise
    // relative RMS noise between Q(a*x + b*y) and a*Q(x) + b*Q(y)).
    assert!(
        rms_diff / rms_ref < 0.05,
        "linearized down_msg relative RMS diff {:.4} (rms_diff={rms_diff:.4}, rms_ref={rms_ref:.4})",
        rms_diff / rms_ref
    );
    Ok(())
}

/// Parity of BF16-state `message_gate_out_rows_3_bf16` (Shared + InPlace + `down_bias`) and
/// `message_gate_out_rows_quant_bf16` (NVFP4 + `down_bias`) against F32 reference paths.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 3-slot and quantized BF16 message-gate paths against F32 reference"
)]
#[expect(
    clippy::similar_names,
    reason = "down_l/down_r and qv/qs/qo mirror split-down and quantized buffer names"
)]
fn bf16_state_message_gate_out_and_down_bias_match_f32() -> anyhow::Result<()> {
    const ROWS: usize = 35;
    const NB: usize = 1;
    const C: usize = NB + 1;

    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let misc = Misc::load(gpu.context())?;

    let down_l_host = pseudo_random_bf16(3 * ROWS * GATE_RANK, 9301, 0.4, 0.0);
    let down_r_host = pseudo_random_bf16(3 * ROWS * GATE_RANK, 9302, 0.4, 0.0);
    let down_sum_host: Vec<bf16> = down_l_host
        .iter()
        .zip(&down_r_host)
        .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
        .collect();
    let down_l = stream.clone_htod(&down_l_host)?;
    let down_r = stream.clone_htod(&down_r_host)?;
    let down_sum = stream.clone_htod(&down_sum_host)?;

    let forgets = [
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9310, 0.25, 0.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9311, 0.25, 0.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9312, 0.25, 0.0))?,
    ];
    let gains = [
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9320, 0.25, 0.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9321, 0.25, 0.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN * GATE_RANK, 9322, 0.25, 0.0))?,
    ];
    let norm_w = [
        stream.clone_htod(&pseudo_random_bf16(HIDDEN, 9330, 0.5, 1.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN, 9331, 0.5, 1.0))?,
        stream.clone_htod(&pseudo_random_bf16(HIDDEN, 9332, 0.5, 1.0))?,
    ];
    let h_bf16_host = pseudo_random_bf16(ROWS * HIDDEN, 9340, 1.0, 0.0);
    let m_bf16_host = pseudo_random_bf16(ROWS * HIDDEN, 9341, 1.0, 0.0);
    let b_bf16_host = pseudo_random_bf16(NB * ROWS * HIDDEN, 9342, 1.0, 0.0);
    let h_f32 = stream.clone_htod(&h_bf16_host.iter().map(|x| x.to_f32()).collect::<Vec<_>>())?;
    let m_f32 = stream.clone_htod(&m_bf16_host.iter().map(|x| x.to_f32()).collect::<Vec<_>>())?;
    let b_f32 = stream.clone_htod(&b_bf16_host.iter().map(|x| x.to_f32()).collect::<Vec<_>>())?;
    let h_bf16 = stream.clone_htod(&h_bf16_host)?;
    let m_bf16 = stream.clone_htod(&m_bf16_host)?;
    let b_bf16 = stream.clone_htod(&b_bf16_host)?;

    let mut probs_host = vec![0.0f32; ROWS * GATE_SLOTS * C];
    for r in 0..ROWS {
        for s in 0..GATE_SLOTS {
            let p0 = 0.35 + 0.05 * (s as f32);
            probs_host[(r * GATE_SLOTS + s) * C] = p0;
            probs_host[(r * GATE_SLOTS + s) * C + 1] = 1.0 - p0;
        }
    }
    let probs = stream.clone_htod(&probs_host)?;
    let mr = ROWS * GATE_RANK;

    // 3-slot Shared BF16 + down_bias vs F32 reference.
    let mut ref_out_f32 = [
        stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
    ];
    let mut ref_normed = [
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
    ];
    {
        let [o0, o1, o2] = &mut ref_out_f32;
        let [n0, n1, n2] = &mut ref_normed;
        let mut slots = [(0, n0), (1, n1), (2, n2)].map(|(i, normed)| GateOut3Slot {
            down: down_sum.slice(i * mr..(i + 1) * mr),
            forget: &forgets[i],
            gain: &gains[i],
            probs: Some(probs.slice(i * C..)),
            norm_weight: &norm_w[i],
            normed: Some(normed.as_view_mut()),
            q_values: None,
            q_scales: None,
        });
        let mut bufs = GateOut3Buffers::Shared {
            h: h_f32.as_view(),
            out: [o0.as_view_mut(), o1.as_view_mut(), o2.as_view_mut()],
        };
        misc.message_gate_out_rows_3(
            stream,
            &mut slots,
            None,
            &mut bufs,
            (&m_f32, HIDDEN),
            Some(&b_f32.as_view()),
            GATE_SLOTS * C,
            None,
            EPS,
            ROWS,
        )?;
    }

    // F32-state `message_gate_out_rows_3` with split `down_l + down_r` matches `down_sum`.
    {
        let mut split_out = [
            stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
            stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
            stream.alloc_zeros::<f32>(ROWS * HIDDEN)?,
        ];
        let mut split_normed = [
            stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
            stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
            stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        ];
        {
            let [o0, o1, o2] = &mut split_out;
            let [n0, n1, n2] = &mut split_normed;
            let mut slots = [(0, n0), (1, n1), (2, n2)].map(|(i, normed)| GateOut3Slot {
                down: down_l.slice(i * mr..(i + 1) * mr),
                forget: &forgets[i],
                gain: &gains[i],
                probs: Some(probs.slice(i * C..)),
                norm_weight: &norm_w[i],
                normed: Some(normed.as_view_mut()),
                q_values: None,
                q_scales: None,
            });
            let biases = [
                down_r.slice(0..mr),
                down_r.slice(mr..2 * mr),
                down_r.slice(2 * mr..3 * mr),
            ];
            let mut bufs = GateOut3Buffers::Shared {
                h: h_f32.as_view(),
                out: [o0.as_view_mut(), o1.as_view_mut(), o2.as_view_mut()],
            };
            misc.message_gate_out_rows_3(
                stream,
                &mut slots,
                Some(&biases),
                &mut bufs,
                (&m_f32, HIDDEN),
                Some(&b_f32.as_view()),
                GATE_SLOTS * C,
                None,
                EPS,
                ROWS,
            )?;
        }
        for k in 0..3 {
            assert_bf16_close(
                &format!("message_gate_out_rows_3 f32 down_bias normed[{k}]"),
                &stream.clone_dtoh(&split_normed[k])?,
                &stream.clone_dtoh(&ref_normed[k])?,
                1,
            );
        }
    }

    let mut got_out_bf16 = [
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
    ];
    let mut got_normed = [
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
        stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
    ];
    {
        let [o0, o1, o2] = &mut got_out_bf16;
        let [n0, n1, n2] = &mut got_normed;
        let mut slots = [(0, n0), (1, n1), (2, n2)].map(|(i, normed)| GateOut3Slot {
            down: down_l.slice(i * mr..(i + 1) * mr),
            forget: &forgets[i],
            gain: &gains[i],
            probs: Some(probs.slice(i * C..)),
            norm_weight: &norm_w[i],
            normed: Some(normed.as_view_mut()),
            q_values: None,
            q_scales: None,
        });
        let biases = [
            down_r.slice(0..mr),
            down_r.slice(mr..2 * mr),
            down_r.slice(2 * mr..3 * mr),
        ];
        let mut bufs = GateOut3BuffersBf16::Shared {
            h: h_bf16.as_view(),
            out: [o0.as_view_mut(), o1.as_view_mut(), o2.as_view_mut()],
        };
        misc.message_gate_out_rows_3_bf16(
            stream,
            &mut slots,
            Some(&biases),
            &mut bufs,
            (&m_bf16, HIDDEN),
            Some(&b_bf16.as_view()),
            GATE_SLOTS * C,
            None,
            EPS,
            ROWS,
        )?;
    }
    for k in 0..3 {
        assert_bf16_close(
            &format!("message_gate_out_rows_3_bf16 normed[{k}]"),
            &stream.clone_dtoh(&got_normed[k])?,
            &stream.clone_dtoh(&ref_normed[k])?,
            2,
        );
    }

    // 1-slot MLP quant + down_bias vs F32 reference (NVFP4 on Blackwell, per-row FP8 on Ada).
    let mut ref_mlp_out = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
    let mut ref_mlp_normed = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    let mut got_mlp_out = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    let mut got_mlp_normed = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    let q_fmt = if siphon_cuda::BLOCK_SCALED_MMA {
        QuantFormat::Nvfp4
    } else {
        QuantFormat::Mxfp8
    };
    let mut ref_qv = stream.alloc_zeros::<u8>(ROWS * q_fmt.value_bytes(HIDDEN))?;
    let mut ref_qs = stream.alloc_zeros::<u8>(ROWS * q_fmt.scale_bytes(HIDDEN))?;
    let mut ref_qo = stream.alloc_zeros::<f32>(ROWS)?;
    let mut got_qv = stream.alloc_zeros::<u8>(ROWS * q_fmt.value_bytes(HIDDEN))?;
    let mut got_qs = stream.alloc_zeros::<u8>(ROWS * q_fmt.scale_bytes(HIDDEN))?;
    let mut got_qo = stream.alloc_zeros::<f32>(ROWS)?;
    misc.message_gate_out_rows_quant(
        stream,
        &down_sum.slice(..mr),
        None,
        &forgets[0],
        &gains[0],
        (&h_f32, HIDDEN),
        (&m_f32, HIDDEN),
        Some(&MessageMix {
            blocks: b_f32.as_view(),
            probs: probs.slice(..),
            probs_stride: GATE_SLOTS * C,
        }),
        &mut ref_mlp_out,
        GateNormQuant {
            weight: &norm_w[0],
            normed: Some(ref_mlp_normed.as_view_mut()),
            quant: QuantDest {
                format: q_fmt,
                values: ref_qv.as_view_mut(),
                scales: ref_qs.as_view_mut(),
                outer: Some(ref_qo.as_view_mut()),
            },
        },
        EPS,
        ROWS,
    )?;

    misc.message_gate_out_rows_quant_bf16(
        stream,
        &down_l.slice(..mr),
        Some(&down_r.slice(..mr)),
        &forgets[0],
        &gains[0],
        (&h_bf16, HIDDEN),
        (&m_bf16, HIDDEN),
        Some(&MessageMixBf16 {
            blocks: b_bf16.as_view(),
            probs: probs.slice(..),
            probs_stride: GATE_SLOTS * C,
        }),
        &mut got_mlp_out,
        GateNormQuant {
            weight: &norm_w[0],
            normed: Some(got_mlp_normed.as_view_mut()),
            quant: QuantDest {
                format: q_fmt,
                values: got_qv.as_view_mut(),
                scales: got_qs.as_view_mut(),
                outer: Some(got_qo.as_view_mut()),
            },
        },
        EPS,
        ROWS,
    )?;
    assert_bf16_close(
        "message_gate_out_rows_quant_bf16 normed",
        &stream.clone_dtoh(&got_mlp_normed)?,
        &stream.clone_dtoh(&ref_mlp_normed)?,
        2,
    );
    let ref_qo_h = stream.clone_dtoh(&ref_qo)?;
    let got_qo_h = stream.clone_dtoh(&got_qo)?;
    let max_qo = ref_qo_h
        .iter()
        .zip(&got_qo_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_qo < 1e-4, "outer scale max diff {max_qo}");
    Ok(())
}
