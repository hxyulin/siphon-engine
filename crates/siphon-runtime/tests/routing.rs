//! Routing and depth attention kernels against MLX outputs from
//! `reference/fixtures/routing.py` and F64 host references.

#![cfg(any(target_os = "linux", target_os = "windows"))]

mod common;

use common::{
    Fixture, assert_bf16_close, assert_f32_within_ulps, pseudo_random, pseudo_random_bf16,
};
use cudarc::driver::CudaSlice;
use half::bf16;
use siphon_runtime::{
    Gpu,
    ops::{
        conv::Conv,
        misc::{MessageMix, Misc},
        routing::{
            DepthRows, DepthStep, EXPERTS, FUSED_MAX_CANDIDATES, MoePruning, NormDest,
            RouterRowsScratch, Routing, RowsBatch, RowsPartial, STEP_ROUTER_ROWS, StepPartial,
            TOP_K,
        },
    },
};

const HIDDEN: usize = 2304;
const ROUTE_SCALE: f32 = 8.0;
const EPS: f32 = 1e-6;

/// The router weight that `router_weight()` in `routing.py` generates, which is too
/// large to store in the fixture.
fn router_weight() -> Vec<f32> {
    let mut weight: Vec<f32> = (0..(EXPERTS * HIDDEN) as u32)
        .map(|i| {
            let mut h = i.wrapping_mul(0x9E37_79B1);
            h ^= h >> 15;
            h = h.wrapping_mul(0x2C1B_3C6D);
            h ^= h >> 12;
            let unit = (h >> 8) as f32 * 2f32.powi(-24);
            (unit - 0.5) * 0.06
        })
        .collect();
    for e in [3, 10, 20, 40] {
        let partner = e ^ 64;
        weight.copy_within(e * HIDDEN..(e + 1) * HIDDEN, partner * HIDDEN);
    }
    weight
}

/// Distance between two finite F32 values in units in the last place.
fn f32_ulps(a: f32, b: f32) -> u32 {
    let key = |v: f32| {
        let bits = v.to_bits().cast_signed();
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

/// Reports how many elements differ and by how much, and fails if any differs by more
/// than `max_abs`.
fn assert_f32_within(label: &str, got: &[f32], want: &[f32], max_abs: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut differing = 0;
    let mut worst_ulps = 0;
    let mut worst_abs = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let abs = (g - w).abs();
        assert!(abs <= max_abs, "{label}[{i}]: got {g:e}, want {w:e}");
        differing += usize::from(g.to_bits() != w.to_bits());
        worst_ulps = worst_ulps.max(f32_ulps(g, w));
        worst_abs = worst_abs.max(abs);
    }
    eprintln!(
        "{label}: {differing} of {} elements differ, by at most {worst_ulps} ulp ({worst_abs:e})",
        want.len()
    );
}

/// Each row's (expert, weight) pairs sorted by expert.
fn pairs_by_expert(indices: &[i32], weights: &[f32]) -> Vec<Vec<(i32, f32)>> {
    indices
        .chunks(TOP_K)
        .zip(weights.chunks(TOP_K))
        .map(|(i, w)| {
            let mut row: Vec<_> = i.iter().copied().zip(w.iter().copied()).collect();
            row.sort_by_key(|&(e, _)| e);
            row
        })
        .collect()
}

#[test]
fn router_weight_generator_matches_fixture() -> anyhow::Result<()> {
    let fixture = Fixture::load("routing")?;
    let (want, _) = fixture.f32("router.weight_rows")?;
    let got: Vec<f32> = router_weight()
        .chunks(HIDDEN)
        .step_by(64)
        .flatten()
        .copied()
        .collect();
    assert_f32_within("router.weight_rows", &got, &want, 0.0);
    Ok(())
}

/// F64 host reference for one row of MoE routing: `logits[e] = dot(x, weight[e])`,
/// sigmoid scores + `bias`, top-8 with lower-index tie-breaking, normalized by `ROUTE_SCALE`.
fn cpu_route_row(x: &[bf16], weight: &[f32], bias: &[f32]) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let logits: Vec<f32> = (0..EXPERTS)
        .map(|e| {
            let row = &weight[e * HIDDEN..(e + 1) * HIDDEN];
            row.iter()
                .zip(x)
                .map(|(&w, xv)| f64::from(w) * xv.to_f64())
                .sum::<f64>() as f32
        })
        .collect();
    let scores: Vec<f64> = logits
        .iter()
        .map(|&l| 1.0 / (1.0 + (-f64::from(l)).exp()))
        .collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| {
        let ba = scores[a] + f64::from(bias[a]);
        let bb = scores[b] + f64::from(bias[b]);
        bb.total_cmp(&ba).then_with(|| a.cmp(&b))
    });
    let top = &order[..TOP_K];
    let total: f64 = top.iter().map(|&e| scores[e]).sum();
    let indices = top
        .iter()
        .map(|&e| i32::try_from(e).expect("expert index fits i32"))
        .collect();
    let weights = top
        .iter()
        .map(|&e| (scores[e] / (total + 1e-20) * f64::from(ROUTE_SCALE)) as f32)
        .collect();
    (logits, indices, weights)
}

fn norm_dest<'a>(
    out: &'a mut CudaSlice<bf16>,
    weight: Option<&'a CudaSlice<bf16>>,
) -> NormDest<'a> {
    NormDest {
        out: out.as_view_mut(),
        weight,
    }
}

/// The single-row step router against MLX's single-row F32 fixture (`router1`) and against
/// the F64 host reference on random rows (including exact ties on duplicated expert weights).
#[test]
fn moe_router_step_matches_reference() -> anyhow::Result<()> {
    let fixture = Fixture::load("routing")?;
    let (bias, _) = fixture.f32("router.bias")?;
    let weight_host = router_weight();
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let router = stream.clone_htod(&weight_host)?;
    let bias_dev = stream.clone_htod(&bias)?;

    // 1. MLX single-row fixture (`router1`, F32 matmul).
    {
        let (hidden, _) = fixture.bf16("router1.hidden")?;
        let (logits_want, _) = fixture.f32("router1.logits")?;
        let (indices_want, _) = fixture.i32("router1.indices")?;
        let (weights_want, _) = fixture.f32("router1.weights")?;
        let x_dev = stream.clone_htod(&hidden)?;
        let mut logits = stream.alloc_zeros::<f32>(EXPERTS)?;
        let mut indices = stream.alloc_zeros::<i32>(TOP_K)?;
        let mut weights = stream.alloc_zeros::<f32>(TOP_K)?;
        routing.moe_router_step(
            stream,
            &x_dev,
            &router,
            &bias_dev,
            &mut logits,
            &mut indices,
            &mut weights,
            ROUTE_SCALE,
        )?;
        assert_f32_within(
            "router1: logits",
            &stream.clone_dtoh(&logits)?,
            &logits_want,
            1e-5,
        );
        let got = pairs_by_expert(&stream.clone_dtoh(&indices)?, &stream.clone_dtoh(&weights)?);
        let want = pairs_by_expert(&indices_want, &weights_want);
        let experts = |p: &[Vec<(i32, f32)>]| -> Vec<i32> { p[0].iter().map(|e| e.0).collect() };
        assert_eq!(experts(&got), experts(&want), "router1: experts");
        let weights_of = |p: &[Vec<(i32, f32)>]| -> Vec<f32> { p[0].iter().map(|e| e.1).collect() };
        assert_f32_within(
            "router1: weights",
            &weights_of(&got),
            &weights_of(&want),
            2e-6,
        );
    }

    // 2. Random BF16 rows against F64 host reference.
    for row in 0..6u32 {
        let x_host = pseudo_random_bf16(HIDDEN, 500 + row, 4.0, 0.0);
        let (logits_want, indices_want, weights_want) = cpu_route_row(&x_host, &weight_host, &bias);
        let x_dev = stream.clone_htod(&x_host)?;
        let mut logits = stream.alloc_zeros::<f32>(EXPERTS)?;
        let mut indices = stream.alloc_zeros::<i32>(TOP_K)?;
        let mut weights = stream.alloc_zeros::<f32>(TOP_K)?;
        routing.moe_router_step(
            stream,
            &x_dev,
            &router,
            &bias_dev,
            &mut logits,
            &mut indices,
            &mut weights,
            ROUTE_SCALE,
        )?;
        let label = format!("row {row}");
        assert_f32_within(
            &format!("{label}: logits"),
            &stream.clone_dtoh(&logits)?,
            &logits_want,
            1e-5,
        );
        let got = pairs_by_expert(&stream.clone_dtoh(&indices)?, &stream.clone_dtoh(&weights)?);
        let want = pairs_by_expert(&indices_want, &weights_want);
        let experts = |p: &[Vec<(i32, f32)>]| -> Vec<i32> { p[0].iter().map(|e| e.0).collect() };
        assert_eq!(experts(&got), experts(&want), "{label}: experts");
        let weights_of = |p: &[Vec<(i32, f32)>]| -> Vec<f32> { p[0].iter().map(|e| e.1).collect() };
        assert_f32_within(
            &format!("{label}: weights"),
            &weights_of(&got),
            &weights_of(&want),
            2e-6,
        );
    }
    Ok(())
}

/// The chunked router against `moe_router_step` run one row at a time: logits within 1e-5
/// (the tiled product sums in another order), the same experts, and weights within 2e-6.
/// 130 rows cover two full row tiles of 64 and a partial one.
#[test]
fn moe_router_rows_matches_single_row() -> anyhow::Result<()> {
    const ROWS: usize = 130;
    let fixture = Fixture::load("routing")?;
    let (bias, _) = fixture.f32("router.bias")?;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let router = stream.clone_htod(&router_weight())?;
    let bias_dev = stream.clone_htod(&bias)?;
    let x_host = pseudo_random_bf16(ROWS * HIDDEN, 700, 4.0, 0.0);

    let mut want = Vec::new();
    for row in 0..ROWS {
        let x_row = stream.clone_htod(&x_host[row * HIDDEN..(row + 1) * HIDDEN])?;
        let mut logits_want = stream.alloc_zeros::<f32>(EXPERTS)?;
        let mut indices_want = stream.alloc_zeros::<i32>(TOP_K)?;
        let mut weights_want = stream.alloc_zeros::<f32>(TOP_K)?;
        routing.moe_router_step(
            stream,
            &x_row,
            &router,
            &bias_dev,
            &mut logits_want,
            &mut indices_want,
            &mut weights_want,
            ROUTE_SCALE,
        )?;
        want.push((
            stream.clone_dtoh(&logits_want)?,
            stream.clone_dtoh(&indices_want)?,
            stream.clone_dtoh(&weights_want)?,
        ));
    }

    let x = stream.clone_htod(&x_host)?;
    let mut logits = stream.alloc_zeros::<f32>(ROWS * EXPERTS)?;
    let mut indices = stream.alloc_zeros::<i32>(ROWS * TOP_K)?;
    let mut weights = stream.alloc_zeros::<f32>(ROWS * TOP_K)?;
    // More rows than the call uses, as in a short last chunk.
    let mut scratch = RouterRowsScratch::new(stream, ROWS + 7)?;
    routing.moe_router_rows(
        stream,
        &x,
        &router,
        &bias_dev,
        &mut logits,
        &mut indices,
        &mut weights,
        &mut scratch,
        ROUTE_SCALE,
        ROWS,
    )?;
    let logits = stream.clone_dtoh(&logits)?;
    let indices = stream.clone_dtoh(&indices)?;
    let weights = stream.clone_dtoh(&weights)?;
    for (row, (logits_want, indices_want, weights_want)) in want.iter().enumerate() {
        let label = format!("row {row}");
        // `moe_router_step` sums across 16 cluster ranks while `moe_router_rows` sums within
        // one block, so F32 logits differ by ~1.5e-5 on scale-4 inputs.
        assert_f32_within(
            &format!("{label}: logits"),
            &logits[row * EXPERTS..(row + 1) * EXPERTS],
            logits_want,
            3e-5,
        );
        let range = row * TOP_K..(row + 1) * TOP_K;
        let got = pairs_by_expert(&indices[range.clone()], &weights[range]);
        let want = pairs_by_expert(indices_want, weights_want);
        let experts = |p: &[Vec<(i32, f32)>]| -> Vec<i32> { p[0].iter().map(|e| e.0).collect() };
        assert_eq!(experts(&got), experts(&want), "{label}: experts");
        let weights_of = |p: &[Vec<(i32, f32)>]| -> Vec<f32> { p[0].iter().map(|e| e.1).collect() };
        assert_f32_within(
            &format!("{label}: weights"),
            &weights_of(&got),
            &weights_of(&want),
            2e-6,
        );
    }
    Ok(())
}

/// Depth-attention outputs for one query set: `out`, `normed` partial, and four destinations.
struct DepthResults {
    out: Vec<f32>,
    normed: Vec<f32>,
    dests: Vec<Vec<bf16>>,
}

/// F64 host reference for depth attention and its RMS-normalized BF16 destinations.
struct DepthRef {
    out: Vec<f64>,
    normed: Vec<f32>,
    dests: Vec<Vec<bf16>>,
}

/// Depth attention in F64 on the host: the `nb` rows of `blocks` and the partial
/// (normalized first if `normalize`) attend for each of the `nq` queries, plus four
/// RMS-normalized BF16 destinations (the first three weighted by `weights`, the fourth
/// unweighted).
fn depth_reference(
    blocks: &[f32],
    partial: &[f32],
    normalize: bool,
    queries: &[f32],
    weights: &[Vec<bf16>],
) -> DepthRef {
    let wide = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
    let mut candidates: Vec<Vec<f64>> = blocks.chunks(HIDDEN).map(wide).collect();
    let mut p = wide(partial);
    if normalize {
        let mean = p.iter().map(|x| x * x).sum::<f64>() / HIDDEN as f64;
        let inv = 1.0 / (mean + f64::from(EPS)).sqrt();
        for x in &mut p {
            *x *= inv;
        }
    }
    let normed: Vec<f32> = p.iter().map(|&x| x as f32).collect();
    candidates.push(p);
    let scale = 1.0 / (HIDDEN as f64).sqrt();
    let nq = queries.len() / HIDDEN;
    let mut out = Vec::with_capacity(queries.len());
    for q in queries.chunks(HIDDEN) {
        let logits: Vec<f64> = candidates
            .iter()
            .map(|c| c.iter().zip(q).map(|(a, &b)| a * f64::from(b)).sum::<f64>() * scale)
            .collect();
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
        let z: f64 = e.iter().sum();
        out.extend((0..HIDDEN).map(|d| {
            candidates
                .iter()
                .zip(&e)
                .map(|(c, w)| c[d] * w / z)
                .sum::<f64>()
        }));
    }
    let dests = (0..4)
        .map(|k| {
            let row = &out[k.min(nq - 1) * HIDDEN..(k.min(nq - 1) + 1) * HIDDEN];
            let mean = row.iter().map(|x| x * x).sum::<f64>() / HIDDEN as f64;
            let inv = 1.0 / (mean + f64::from(EPS)).sqrt();
            (0..HIDDEN)
                .map(|d| {
                    let v = row[d] * inv;
                    let scaled = match weights.get(k) {
                        Some(w) => v * w[d].to_f64(),
                        None => v,
                    };
                    bf16::from_f64(scaled)
                })
                .collect()
        })
        .collect();
    DepthRef { out, normed, dests }
}

fn max_error(got: &[f32], exact: &[f64]) -> f64 {
    got.iter()
        .zip(exact)
        .map(|(&g, &x)| (f64::from(g) - x).abs())
        .fold(0.0, f64::max)
}

/// Checks a depth-attention kernel's results (`got`) against the F64 host reference `exact`.
fn assert_depth_close(
    label: &str,
    got: &DepthResults,
    exact: &DepthRef,
    (floor, normed_ulps): (f64, u64),
) {
    let magnitude = exact.out.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let step_error = max_error(&got.out, &exact.out);
    let bound = magnitude * floor;
    eprintln!("{label}: out error {step_error:.2e}, largest output {magnitude:.2e}");
    assert!(
        step_error <= bound,
        "{label}: out error {step_error:e} exceeds {bound:e}"
    );
    assert_f32_within_ulps(
        &format!("{label}: normed partial"),
        &got.normed,
        &exact.normed,
        normed_ulps,
    );
    let nq = exact.out.len() / HIDDEN;
    for (k, (g, w)) in got.dests.iter().zip(&exact.dests).enumerate() {
        let row = &exact.out[k.min(nq - 1) * HIDDEN..(k.min(nq - 1) + 1) * HIDDEN];
        let rms = (row.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64).sqrt();
        let atol = (2.0 * bound / rms * 1.5) as f32;
        let mut differing = 0;
        for (i, (g, w)) in g.iter().zip(w).enumerate() {
            let (g, w) = (g.to_f32(), w.to_f32());
            let ulp = if w == 0.0 {
                0.0
            } else {
                2f32.powi(w.abs().log2().floor() as i32 - 7)
            };
            assert!(
                (g - w).abs() <= ulp.max(atol),
                "{label}: destination {k}[{i}]: got {g:e}, want {w:e}"
            );
            differing += usize::from(g.to_bits() != w.to_bits());
        }
        eprintln!("{label}: destination {k}: {differing} of {HIDDEN} elements differ");
    }
}

/// The decode depth attention against the F64 host reference (and MLX's output on the
/// unnormalized fixture cases) with up to 5 block states, for every kind of partial, with a
/// batch of three query sets in one launch.
#[test]
#[expect(clippy::too_many_lines, reason = "three partials, three query sets")]
fn depth_attention_step_matches_reference() -> anyhow::Result<()> {
    const BATCH: usize = 3;
    let fixture = Fixture::load("routing")?;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let weights_host: Vec<Vec<bf16>> = (0..3)
        .map(|k| pseudo_random_bf16(HIDDEN, 200 + k, 0.5, 1.0))
        .collect();
    let weights: Vec<CudaSlice<bf16>> = weights_host
        .iter()
        .map(|w| Ok(stream.clone_htod(w)?))
        .collect::<anyhow::Result<_>>()?;
    for (case, inputs) in [
        ("depth_a", "depth_a"),
        ("depth_b", "depth_b"),
        ("depth_c", "depth_c"),
        ("depth_d", "depth_c"),
    ] {
        let (blocks, _) = fixture.f32(&format!("{inputs}.blocks"))?;
        let (partial, _) = fixture.f32(&format!("{inputs}.partial"))?;
        let (queries, _) = fixture.f32(&format!("{case}.queries"))?;
        let (mlx, _) = fixture.f32(&format!("{case}.out"))?;
        let rows = partial.len() / HIDDEN;
        let all_blocks = blocks.len() / partial.len();
        let nb = all_blocks.min(FUSED_MAX_CANDIDATES - 1);
        let nq = queries.len() / HIDDEN;
        let row_blocks: Vec<f32> = (0..nb)
            .flat_map(|i| {
                blocks[i * rows * HIDDEN..(i * rows + 1) * HIDDEN]
                    .iter()
                    .copied()
            })
            .collect();
        let blocks_dev = stream.clone_htod(&row_blocks)?;
        // Query set 0 is the fixture's; the others perturb it.
        let query_sets: Vec<Vec<f32>> = (0..BATCH)
            .map(|b| {
                queries
                    .iter()
                    .zip(pseudo_random(queries.len(), 600 + b as u32, 0.2))
                    .map(|(q, r)| if b == 0 { *q } else { q + r })
                    .collect()
            })
            .collect();
        let all_queries = stream.clone_htod(&query_sets.concat())?;

        let raw: Vec<f32> = partial[..HIDDEN]
            .iter()
            .zip(pseudo_random(HIDDEN, 300, 0.5))
            .map(|(p, r)| 3.0 * p + r)
            .collect();
        let raw_bf16: Vec<bf16> = raw.iter().map(|&v| bf16::from_f32(v)).collect();
        let normalized = stream.clone_htod(&partial[..HIDDEN])?;
        let raw_dev = stream.clone_htod(&raw)?;
        let raw_bf16_dev = stream.clone_htod(&raw_bf16)?;
        let raw_wide: Vec<f32> = raw_bf16.iter().map(|v| v.to_f32()).collect();
        let partial_host = partial[..HIDDEN].to_vec();

        for kind in ["normalized", "f32", "bf16"] {
            let step_partial = match kind {
                "normalized" => StepPartial::Normalized(normalized.as_view()),
                "f32" => StepPartial::F32(raw_dev.as_view()),
                _ => StepPartial::Bf16(raw_bf16_dev.as_view()),
            };
            let mut normed = stream.alloc_zeros::<f32>(HIDDEN)?;
            let mut out = stream.alloc_zeros::<f32>(BATCH * nq * HIDDEN)?;
            // Each destination holds the batch's rows HIDDEN apart.
            let mut dests: Vec<CudaSlice<bf16>> = (0..4)
                .map(|_| Ok(stream.alloc_zeros::<bf16>(BATCH * HIDDEN)?))
                .collect::<anyhow::Result<_>>()?;
            let [d0, d1, d2, d3] = &mut dests[..] else {
                unreachable!()
            };
            routing.depth_attention_step(
                stream,
                DepthStep {
                    blocks: blocks_dev.as_view(),
                    partial: step_partial,
                    normed_partial: Some(normed.as_view_mut()),
                    queries: all_queries.as_view(),
                    batch: BATCH,
                    out: Some(out.as_view_mut()),
                    dests: [
                        Some(norm_dest(d0, Some(&weights[0]))),
                        Some(norm_dest(d1, Some(&weights[1]))),
                        Some(norm_dest(d2, Some(&weights[2]))),
                        Some(norm_dest(d3, None)),
                    ],
                    dst_stride: HIDDEN,
                },
                EPS,
            )?;
            let out = stream.clone_dtoh(&out)?;
            let normed = stream.clone_dtoh(&normed)?;
            let dests: Vec<Vec<bf16>> = dests
                .iter()
                .map(|d| Ok(stream.clone_dtoh(d)?))
                .collect::<anyhow::Result<_>>()?;
            if kind == "normalized" && nb == all_blocks {
                assert_f32_within(
                    &format!("{case} mlx"),
                    &out[..nq * HIDDEN],
                    &mlx[..nq * HIDDEN],
                    1e-6,
                );
            }
            for (b, set) in query_sets.iter().enumerate() {
                let got = DepthResults {
                    out: out[b * nq * HIDDEN..(b + 1) * nq * HIDDEN].to_vec(),
                    normed: normed.clone(),
                    dests: dests
                        .iter()
                        .map(|d| d[b * HIDDEN..(b + 1) * HIDDEN].to_vec())
                        .collect(),
                };
                let exact = match kind {
                    "normalized" => {
                        depth_reference(&row_blocks, &partial_host, false, set, &weights_host)
                    }
                    "f32" => depth_reference(&row_blocks, &raw, true, set, &weights_host),
                    _ => depth_reference(&row_blocks, &raw_wide, true, set, &weights_host),
                };
                assert_depth_close(
                    &format!("{case} {kind} set {b}"),
                    &got,
                    &exact,
                    (2f64.powi(-20), 4),
                );
            }
        }
    }
    Ok(())
}

/// The decode depth attention with the post-attention conv and residual add computed in
/// the kernel, against `short_conv_residual_rows` (rows = 1) and the F64 host reference,
/// over three decode steps, with and without the hidden state. The residual and conv
/// state match bit for bit; the attention results as in the test above.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "conv reference plus F64 depth reference"
)]
fn depth_attention_step_conv_matches_separate_kernels() -> anyhow::Result<()> {
    let fixture = Fixture::load("routing")?;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let conv = Conv::load(gpu.context())?;
    let weights_host: Vec<Vec<bf16>> = (0..3)
        .map(|k| pseudo_random_bf16(HIDDEN, 200 + k, 0.5, 1.0))
        .collect();
    let weights: Vec<CudaSlice<bf16>> = weights_host
        .iter()
        .map(|w| Ok(stream.clone_htod(w)?))
        .collect::<anyhow::Result<_>>()?;
    let (blocks, _) = fixture.f32("depth_b.blocks")?;
    let (partial, _) = fixture.f32("depth_b.partial")?;
    let rows = partial.len() / HIDDEN;
    let nb = (blocks.len() / partial.len()).min(FUSED_MAX_CANDIDATES - 1);
    let row_blocks: Vec<f32> = (0..nb)
        .flat_map(|i| {
            blocks[i * rows * HIDDEN..(i * rows + 1) * HIDDEN]
                .iter()
                .copied()
        })
        .collect();
    let blocks_dev = stream.clone_htod(&row_blocks)?;
    let query_host = pseudo_random(HIDDEN, 700, 1.0);
    let query = stream.clone_htod(&query_host)?;
    let conv_weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 4, 1, 0.5, 0.0))?;
    let start = pseudo_random(3 * HIDDEN, 2, 2.0);
    let mut state_step = stream.clone_htod(&start)?;
    let mut state_want = stream.clone_htod(&start)?;
    for (step, with_hidden) in [(0u32, true), (1, false), (2, true)] {
        let x = stream.clone_htod(&pseudo_random_bf16(HIDDEN, 10 + step, 3.0, 0.0))?;
        let hidden = stream.clone_htod(&pseudo_random_bf16(HIDDEN, 20 + step, 3.0, 0.0))?;
        let mut residual_want = stream.alloc_zeros::<f32>(HIDDEN)?;
        conv.short_conv_residual_rows(
            stream,
            &x,
            &conv_weight,
            &mut state_want,
            with_hidden.then_some(&hidden as &dyn siphon_runtime::DeviceIn<bf16>),
            &mut residual_want,
            1,
        )?;

        let mut residual = stream.alloc_zeros::<f32>(HIDDEN)?;
        let mut normed = stream.alloc_zeros::<f32>(HIDDEN)?;
        let mut out = stream.alloc_zeros::<f32>(HIDDEN)?;
        let mut dests: Vec<CudaSlice<bf16>> = (0..4)
            .map(|_| Ok(stream.alloc_zeros::<bf16>(HIDDEN)?))
            .collect::<anyhow::Result<_>>()?;
        let [d0, d1, d2, d3] = &mut dests[..] else {
            unreachable!()
        };
        routing.depth_attention_step(
            stream,
            DepthStep {
                blocks: blocks_dev.as_view(),
                partial: StepPartial::ConvResidual {
                    x: x.as_view(),
                    weight: &conv_weight,
                    state: state_step.as_view_mut(),
                    hidden: with_hidden.then(|| hidden.as_view()),
                    residual: residual.as_view_mut(),
                },
                normed_partial: Some(normed.as_view_mut()),
                queries: query.as_view(),
                batch: 1,
                out: Some(out.as_view_mut()),
                dests: [
                    Some(norm_dest(d0, Some(&weights[0]))),
                    Some(norm_dest(d1, Some(&weights[1]))),
                    Some(norm_dest(d2, Some(&weights[2]))),
                    Some(norm_dest(d3, None)),
                ],
                dst_stride: 0,
            },
            EPS,
        )?;
        let label = format!("step {step}");
        let residual_want = stream.clone_dtoh(&residual_want)?;
        assert_f32_within_ulps(
            &format!("{label}: residual"),
            &stream.clone_dtoh(&residual)?,
            &residual_want,
            0,
        );
        assert_f32_within_ulps(
            &format!("{label}: state"),
            &stream.clone_dtoh(&state_step)?,
            &stream.clone_dtoh(&state_want)?,
            0,
        );
        let got = DepthResults {
            out: stream.clone_dtoh(&out)?,
            normed: stream.clone_dtoh(&normed)?,
            dests: dests
                .iter()
                .map(|d| Ok(stream.clone_dtoh(d)?))
                .collect::<anyhow::Result<_>>()?,
        };
        let exact = depth_reference(
            &row_blocks,
            &residual_want,
            true,
            &query_host,
            &weights_host,
        );
        assert_depth_close(&label, &got, &exact, (2f64.powi(-20), 4));
    }
    Ok(())
}

/// The multi-row step router against the one-row step router: every row's logits,
/// indices and weights bit for bit, for 1 to 8 rows.
#[test]
fn moe_router_step_rows_matches_step() -> anyhow::Result<()> {
    let fixture = Fixture::load("routing")?;
    let (bias, _) = fixture.f32("router.bias")?;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let router = stream.clone_htod(&router_weight())?;
    let bias_dev = stream.clone_htod(&bias)?;
    let rows_max = STEP_ROUTER_ROWS;
    let x_host = pseudo_random_bf16(rows_max * HIDDEN, 600, 2.0, 0.0);
    // Each row alone through the one-row kernel.
    let mut want = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows_max {
        let x = stream.clone_htod(&x_host[r * HIDDEN..(r + 1) * HIDDEN])?;
        let mut logits = stream.alloc_zeros::<f32>(EXPERTS)?;
        let mut indices = stream.alloc_zeros::<i32>(TOP_K)?;
        let mut weights = stream.alloc_zeros::<f32>(TOP_K)?;
        routing.moe_router_step(
            stream,
            &x,
            &router,
            &bias_dev,
            &mut logits,
            &mut indices,
            &mut weights,
            ROUTE_SCALE,
        )?;
        want.0.extend(stream.clone_dtoh(&logits)?);
        want.1.extend(stream.clone_dtoh(&indices)?);
        want.2.extend(stream.clone_dtoh(&weights)?);
    }
    let to_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for rows in 1..=rows_max {
        let x_rows = stream.clone_htod(&x_host[..rows * HIDDEN])?;
        let mut logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
        let mut indices = stream.alloc_zeros::<i32>(rows * TOP_K)?;
        let mut weights = stream.alloc_zeros::<f32>(rows * TOP_K)?;
        routing.moe_router_step_rows(
            stream,
            &x_rows,
            &router,
            &bias_dev,
            &mut logits,
            &mut indices,
            &mut weights,
            ROUTE_SCALE,
            rows,
        )?;
        assert_eq!(
            to_bits(&stream.clone_dtoh(&logits)?),
            to_bits(&want.0[..rows * EXPERTS]),
            "{rows} rows: logits"
        );
        assert_eq!(
            stream.clone_dtoh(&indices)?,
            want.1[..rows * TOP_K],
            "{rows} rows: indices"
        );
        assert_eq!(
            to_bits(&stream.clone_dtoh(&weights)?),
            to_bits(&want.2[..rows * TOP_K]),
            "{rows} rows: weights"
        );
    }
    Ok(())
}

/// The chunked depth attention against the F64 host reference, for 1 to 5 block states,
/// 1, 3 and 4 queries, and every kind of partial, over 600 rows. Every 37th row and the
/// last are checked against `depth_reference`. Destinations sit 2 x 2304 apart, as halves
/// of the gate inputs. With the conv partial, the residual matches
/// `short_conv_residual_rows` bit for bit.
#[test]
#[expect(clippy::too_many_lines, reason = "four partials, one reference each")]
fn depth_attention_rows_matches_reference() -> anyhow::Result<()> {
    const ROWS: usize = 600;
    const STRIDE: usize = 2 * HIDDEN;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let conv = Conv::load(gpu.context())?;
    let weights_host: Vec<Vec<bf16>> = (0..3)
        .map(|k| pseudo_random_bf16(HIDDEN, 200 + k, 0.5, 1.0))
        .collect();
    let weights: Vec<CudaSlice<bf16>> = weights_host
        .iter()
        .map(|w| Ok(stream.clone_htod(w)?))
        .collect::<anyhow::Result<_>>()?;
    let conv_weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 4, 1, 0.5, 0.0))?;
    let conv_state_host = pseudo_random(3 * HIDDEN, 2, 2.0);
    let conv_state = stream.clone_htod(&conv_state_host)?;
    let raw_host = pseudo_random(ROWS * HIDDEN, 300, 2.0);
    let raw = stream.clone_htod(&raw_host)?;
    let raw_bf16_host: Vec<bf16> = raw_host.iter().map(|&v| bf16::from_f32(v)).collect();
    let raw_bf16 = stream.clone_htod(&raw_bf16_host)?;
    let hidden = stream.clone_htod(&pseudo_random_bf16(ROWS * HIDDEN, 301, 3.0, 0.0))?;
    // The reference residual; the call also shifts its own copy of the state.
    let mut residual_want = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
    conv.short_conv_residual_rows(
        stream,
        &raw_bf16,
        &conv_weight,
        &mut stream.clone_htod(&conv_state_host)?,
        Some(&hidden as &dyn siphon_runtime::DeviceIn<bf16>),
        &mut residual_want,
        ROWS,
    )?;
    let residual_want = stream.clone_dtoh(&residual_want)?;
    let sampled: Vec<usize> = (0..ROWS).step_by(37).chain([ROWS - 1]).collect();

    for nb in 1..FUSED_MAX_CANDIDATES {
        let blocks_host = pseudo_random(nb * ROWS * HIDDEN, 400 + nb as u32, 1.0);
        let blocks = stream.clone_htod(&blocks_host)?;
        for nq in [1, 3, 4] {
            let queries_host = pseudo_random(nq * HIDDEN, 500 + nq as u32, 1.0);
            let queries = stream.clone_htod(&queries_host)?;
            for kind in ["normalized", "f32", "bf16", "conv"] {
                let mut residual = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
                let partial = match kind {
                    "normalized" => RowsPartial::Normalized(raw.as_view()),
                    "f32" => RowsPartial::F32(raw.as_view()),
                    "bf16" => RowsPartial::Bf16(raw_bf16.as_view()),
                    _ => RowsPartial::ConvResidual {
                        x: raw_bf16.as_view(),
                        weight: &conv_weight,
                        state: conv_state.as_view(),
                        hidden: Some(hidden.as_view()),
                        residual: residual.as_view_mut(),
                    },
                };
                let mut normed = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
                let mut out = stream.alloc_zeros::<f32>(ROWS * nq * HIDDEN)?;
                let mut dests: Vec<CudaSlice<bf16>> = (0..4)
                    .map(|_| Ok(stream.alloc_zeros::<bf16>(ROWS * STRIDE)?))
                    .collect::<anyhow::Result<_>>()?;
                let [d0, d1, d2, d3] = &mut dests[..] else {
                    unreachable!()
                };
                routing.depth_attention_rows(
                    stream,
                    DepthRows {
                        blocks: blocks.slice(..nb * ROWS * HIDDEN),
                        partial,
                        normed_partial: Some(normed.as_view_mut()),
                        queries: &queries,
                        out: Some(out.as_view_mut()),
                        probs: None,
                        dests: [
                            Some(norm_dest(d0, Some(&weights[0]))),
                            Some(norm_dest(d1, Some(&weights[1]))),
                            Some(norm_dest(d2, Some(&weights[2]))),
                            Some(norm_dest(d3, None)),
                        ],
                        dst_stride: STRIDE,
                        rows: ROWS,
                    },
                    EPS,
                )?;
                let out = stream.clone_dtoh(&out)?;
                let normed = stream.clone_dtoh(&normed)?;
                let dests: Vec<Vec<bf16>> = dests
                    .iter()
                    .map(|d| Ok(stream.clone_dtoh(d)?))
                    .collect::<anyhow::Result<_>>()?;
                if kind == "conv" {
                    assert_f32_within_ulps(
                        &format!("{nb} blocks, {nq} queries: residual"),
                        &stream.clone_dtoh(&residual)?,
                        &residual_want,
                        0,
                    );
                }
                for &row in &sampled {
                    let rh = row * HIDDEN..(row + 1) * HIDDEN;
                    let row_blocks: Vec<f32> = (0..nb)
                        .flat_map(|i| {
                            blocks_host[(i * ROWS + row) * HIDDEN..(i * ROWS + row + 1) * HIDDEN]
                                .iter()
                                .copied()
                        })
                        .collect();
                    let (partial_host, normalize): (Vec<f32>, bool) = match kind {
                        "normalized" => (raw_host[rh.clone()].to_vec(), false),
                        "f32" => (raw_host[rh.clone()].to_vec(), true),
                        "bf16" => (
                            raw_bf16_host[rh.clone()]
                                .iter()
                                .map(|v| v.to_f32())
                                .collect(),
                            true,
                        ),
                        _ => (residual_want[rh.clone()].to_vec(), true),
                    };
                    let got = DepthResults {
                        out: out[row * nq * HIDDEN..(row + 1) * nq * HIDDEN].to_vec(),
                        normed: normed[rh].to_vec(),
                        dests: dests
                            .iter()
                            .map(|d| d[row * STRIDE..row * STRIDE + HIDDEN].to_vec())
                            .collect(),
                    };
                    let exact = depth_reference(
                        &row_blocks,
                        &partial_host,
                        normalize,
                        &queries_host,
                        &weights_host,
                    );
                    assert_depth_close(
                        &format!("{nb} blocks, {nq} queries, {kind}, row {row}"),
                        &got,
                        &exact,
                        (2f64.powi(-20), 4),
                    );
                }
            }
        }
    }
    Ok(())
}

/// The chunked message gate fed with a message rebuilt from the depth attention's weights
/// against the same gate fed with the depth attention's output rows, bit for bit, for 1
/// and 2 bank states and each of the 4 message slots, over 150 rows.
#[test]
fn message_gate_rebuilds_messages_bit_for_bit() -> anyhow::Result<()> {
    const ROWS: usize = 150;
    const SLOTS: usize = 4;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let misc = Misc::load(gpu.context())?;
    let upload_bf16 = |len: usize, seed: u32, scale: f32| -> anyhow::Result<CudaSlice<bf16>> {
        Ok(stream.clone_htod(&pseudo_random_bf16(len, seed, scale, 0.0))?)
    };
    let normed = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 900, 1.0))?;
    let queries = stream.clone_htod(&pseudo_random(SLOTS * HIDDEN, 901, 1.0))?;
    let h = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 902, 3.0))?;
    let down = upload_bf16(ROWS * 64, 903, 2.0)?;
    let forget = upload_bf16(HIDDEN * 64, 904, 0.3)?;
    let gain = upload_bf16(HIDDEN * 64, 905, 0.3)?;
    let norm_weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN, 906, 0.5, 1.0))?;
    for nb in [1, 2] {
        let bank = stream.clone_htod(&pseudo_random(nb * ROWS * HIDDEN, 910 + nb as u32, 1.0))?;
        let mut messages = stream.alloc_zeros::<f32>(ROWS * SLOTS * HIDDEN)?;
        let mut probs = stream.alloc_zeros::<f32>(ROWS * SLOTS * (nb + 1))?;
        routing.depth_attention_rows(
            stream,
            DepthRows {
                blocks: bank.as_view(),
                partial: RowsPartial::Normalized(normed.as_view()),
                normed_partial: None,
                queries: &queries,
                out: Some(messages.as_view_mut()),
                probs: Some(probs.as_view_mut()),
                dests: [None, None, None, None],
                dst_stride: HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
        for slot in 0..SLOTS {
            let mut results = Vec::new();
            for rebuild in [false, true] {
                let mut out = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
                let mut out_normed = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
                let message = messages.slice(slot * HIDDEN..);
                let (m, m_stride) = if rebuild {
                    (normed.slice(..), HIDDEN)
                } else {
                    (
                        message.slice(..(ROWS - 1) * SLOTS * HIDDEN + HIDDEN),
                        SLOTS * HIDDEN,
                    )
                };
                let mix = MessageMix {
                    blocks: bank.as_view(),
                    probs: probs.slice(slot * (nb + 1)..),
                    probs_stride: SLOTS * (nb + 1),
                };
                misc.message_gate_out_rows(
                    stream,
                    &down,
                    None,
                    &forget,
                    &gain,
                    (&h, HIDDEN),
                    (&m, m_stride),
                    rebuild.then_some(&mix),
                    &mut out,
                    Some((&norm_weight, &mut out_normed)),
                    EPS,
                    ROWS,
                )?;
                results.push((stream.clone_dtoh(&out)?, stream.clone_dtoh(&out_normed)?));
            }
            let label = format!("{nb} bank states, slot {slot}");
            assert_f32_within_ulps(&format!("{label}: out"), &results[1].0, &results[0].0, 0);
            assert_bf16_close(&format!("{label}: normed"), &results[1].1, &results[0].1, 0);
        }
    }
    Ok(())
}

/// Fused `RowsPartial::ConvResidualBatch` inside `depth_attention_rows` must match
/// `Conv::conv_residual_batch` followed by `RowsPartial::F32` bit for bit across single-row
/// batched steps (`rows_per_seq == 1`) and batched verify widths (`2..=8`), with and without
/// `hidden`.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks fused conv_residual_batch against unfused across shapes"
)]
fn depth_attention_rows_conv_residual_batch_matches_unfused() -> anyhow::Result<()> {
    use cudarc::driver::DevicePtr as _;
    use siphon_runtime::ops::spec::BATCH_STATE_WORDS;

    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let conv = Conv::load(gpu.context())?;
    let conv_weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 4, 701, 0.5, 0.0))?;
    let norm_weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN, 702, 0.5, 1.0))?;

    for &(seqs, rows_per_seq, has_hidden) in &[
        (7usize, 1usize, true),
        (4, 2, false),
        (5, 3, true),
        (3, 5, true),
        (4, 8, true),
    ] {
        let rows = seqs * rows_per_seq;
        let proj = stream.clone_htod(&pseudo_random_bf16(rows * HIDDEN, 710, 2.0, 0.0))?;
        let hidden = stream.clone_htod(&pseudo_random_bf16(rows * HIDDEN, 711, 3.0, 0.0))?;
        let conv_states: Vec<CudaSlice<f32>> = (0..seqs)
            .map(|s| Ok(stream.clone_htod(&pseudo_random(3 * HIDDEN, 720 + s as u32, 2.0))?))
            .collect::<anyhow::Result<_>>()?;
        let mut table = vec![0u64; seqs * BATCH_STATE_WORDS];
        for (s, st) in conv_states.iter().enumerate() {
            table[s * BATCH_STATE_WORDS + 4] = st.device_ptr(stream).0;
        }
        let states_dev = stream.clone_htod(&table)?;

        for nb in [1usize, 3, 5] {
            let blocks =
                stream.clone_htod(&pseudo_random(nb * rows * HIDDEN, 730 + nb as u32, 1.0))?;
            let queries = stream.clone_htod(&pseudo_random(HIDDEN, 740, 1.0))?;

            let mut residual_want = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
            conv.conv_residual_batch(
                stream,
                &proj,
                &conv_weight,
                &states_dev.slice(..),
                has_hidden.then(|| hidden.as_view()).as_ref(),
                &mut residual_want,
                rows,
                rows_per_seq,
            )?;
            let mut out_want = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
            let mut dst_want = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
            routing.depth_attention_rows(
                stream,
                DepthRows {
                    blocks: blocks.as_view(),
                    partial: RowsPartial::F32(residual_want.as_view()),
                    normed_partial: None,
                    queries: &queries,
                    out: Some(out_want.as_view_mut()),
                    probs: None,
                    dests: [
                        Some(norm_dest(&mut dst_want, Some(&norm_weight))),
                        None,
                        None,
                        None,
                    ],
                    dst_stride: HIDDEN,
                    rows,
                },
                EPS,
            )?;

            let mut residual_got = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
            let mut out_got = stream.alloc_zeros::<f32>(rows * HIDDEN)?;
            let mut dst_got = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
            routing.depth_attention_rows(
                stream,
                DepthRows {
                    blocks: blocks.as_view(),
                    partial: RowsPartial::ConvResidualBatch {
                        x: proj.as_view(),
                        weight: &conv_weight,
                        states: states_dev.slice(..),
                        rows_per_seq,
                        hidden: has_hidden.then(|| hidden.as_view()),
                        residual: residual_got.as_view_mut(),
                    },
                    normed_partial: None,
                    queries: &queries,
                    out: Some(out_got.as_view_mut()),
                    probs: None,
                    dests: [
                        Some(norm_dest(&mut dst_got, Some(&norm_weight))),
                        None,
                        None,
                        None,
                    ],
                    dst_stride: HIDDEN,
                    rows,
                },
                EPS,
            )?;

            let label = format!("seqs={seqs} w={rows_per_seq} hidden={has_hidden} nb={nb}");
            assert_f32_within_ulps(
                &format!("{label}: residual"),
                &stream.clone_dtoh(&residual_got)?,
                &stream.clone_dtoh(&residual_want)?,
                0,
            );
            assert_f32_within_ulps(
                &format!("{label}: out"),
                &stream.clone_dtoh(&out_got)?,
                &stream.clone_dtoh(&out_want)?,
                0,
            );
            assert_bf16_close(
                &format!("{label}: dst"),
                &stream.clone_dtoh(&dst_got)?,
                &stream.clone_dtoh(&dst_want)?,
                0,
            );
        }
    }
    Ok(())
}

/// Validates [`MoePruning`] parameter bounds and checks dynamic top-k / probability-threshold
/// expert pruning across every top-8 router kernel:
/// - default pruning (`top_k = 8, threshold = 0.0`) is bit-exact against stock routing;
/// - hard `top_k < 8` emits `-1` / `0.0` in pruned slots and renormalizes kept weights;
/// - threshold pruning respects `min_k` and `top_k` and matches bit-for-bit between
///   `moe_router_step_pruned` and `moe_router_step_rows_pruned`.
#[test]
#[expect(clippy::too_many_lines, reason = "covers all five router entry points")]
fn moe_pruning_matches_reference_across_routers() -> anyhow::Result<()> {
    assert!(MoePruning::default().validate().is_ok());
    assert!(!MoePruning::default().is_active());
    for bad in [
        MoePruning {
            top_k: 0,
            threshold: 0.0,
            min_k: 0,
        },
        MoePruning {
            top_k: 9,
            threshold: 0.0,
            min_k: 4,
        },
        MoePruning {
            top_k: 4,
            threshold: 0.0,
            min_k: 0,
        },
        MoePruning {
            top_k: 4,
            threshold: 0.0,
            min_k: 5,
        },
        MoePruning {
            top_k: 8,
            threshold: -0.01,
            min_k: 4,
        },
        MoePruning {
            top_k: 8,
            threshold: 1.01,
            min_k: 4,
        },
        MoePruning {
            top_k: 8,
            threshold: f32::NAN,
            min_k: 4,
        },
    ] {
        assert!(bad.validate().is_err(), "expected {bad:?} to be rejected");
    }

    let fixture = Fixture::load("routing")?;
    let (bias, _) = fixture.f32("router.bias")?;
    let (hidden16, _) = fixture.bf16("router16.hidden")?;
    let rows = hidden16.len() / HIDDEN;

    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;

    let weight_dev = stream.clone_htod(&router_weight())?;
    let bias_dev = stream.clone_htod(&bias)?;
    let hidden_dev = stream.clone_htod(&hidden16)?;
    let single_row_dev = stream.clone_htod(&hidden16[..HIDDEN])?;

    // Stock routing vs default MoePruning must match bit-for-bit.
    let mut stock_logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
    let mut stock_idx = stream.alloc_zeros::<i32>(rows * TOP_K)?;
    let mut stock_w = stream.alloc_zeros::<f32>(rows * TOP_K)?;
    routing.moe_router_step_rows(
        stream,
        &hidden_dev,
        &weight_dev,
        &bias_dev,
        &mut stock_logits,
        &mut stock_idx,
        &mut stock_w,
        ROUTE_SCALE,
        rows,
    )?;
    let stock_idx_h = stream.clone_dtoh(&stock_idx)?;
    let stock_w_h = stream.clone_dtoh(&stock_w)?;

    let mut def_logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
    let mut def_idx = stream.alloc_zeros::<i32>(rows * TOP_K)?;
    let mut def_w = stream.alloc_zeros::<f32>(rows * TOP_K)?;
    routing.moe_router_step_rows_pruned(
        stream,
        &hidden_dev,
        &weight_dev,
        &bias_dev,
        &mut def_logits,
        &mut def_idx,
        &mut def_w,
        ROUTE_SCALE,
        rows,
        MoePruning::default(),
    )?;
    assert_eq!(stream.clone_dtoh(&def_idx)?, stock_idx_h);
    assert_f32_within_ulps(
        "default pruning weights",
        &stream.clone_dtoh(&def_w)?,
        &stock_w_h,
        0,
    );

    // Hard top_k = 4 on fixture hidden rows.
    let hard4 = MoePruning {
        top_k: 4,
        threshold: 0.0,
        min_k: 4,
    };
    assert!(hard4.is_active());
    let mut p_logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
    let mut p_idx = stream.alloc_zeros::<i32>(rows * TOP_K)?;
    let mut p_w = stream.alloc_zeros::<f32>(rows * TOP_K)?;
    routing.moe_router_step_rows_pruned(
        stream,
        &hidden_dev,
        &weight_dev,
        &bias_dev,
        &mut p_logits,
        &mut p_idx,
        &mut p_w,
        ROUTE_SCALE,
        rows,
        hard4,
    )?;
    let p_idx_h = stream.clone_dtoh(&p_idx)?;
    let p_w_h = stream.clone_dtoh(&p_w)?;
    for r in 0..rows {
        let base = r * TOP_K;
        assert_eq!(&p_idx_h[base..base + 4], &stock_idx_h[base..base + 4]);
        assert_eq!(&p_idx_h[base + 4..base + TOP_K], &[-1, -1, -1, -1]);
        for k in 4..TOP_K {
            assert_eq!(p_w_h[base + k].to_bits(), 0.0f32.to_bits());
        }
        let kept_sum: f32 = p_w_h[base..base + 4].iter().sum();
        assert!(
            (kept_sum - ROUTE_SCALE).abs() < 1e-5,
            "row {r}: kept weights sum to {kept_sum}, expected {ROUTE_SCALE}"
        );
    }

    // Synthetic logits with wide score gaps for unambiguous threshold pruning:
    // top 3 scores ~0.953, next 5 scores ~0.047 -> shares ~0.308 vs ~0.015.
    let mut synth_x = vec![bf16::ZERO; HIDDEN];
    synth_x[0] = bf16::from_f32(1.0);
    let mut synth_w = vec![0.0f32; EXPERTS * HIDDEN];
    for e in 0..EXPERTS {
        synth_w[e * HIDDEN] = if e < 3 {
            3.0
        } else if e < 8 {
            -3.0
        } else {
            -10.0
        };
    }
    let synth_x_dev = stream.clone_htod(&synth_x)?;
    let synth_router_dev = stream.clone_htod(&synth_w)?;
    let zero_bias_dev = stream.alloc_zeros::<f32>(EXPERTS)?;
    let mut s_logits = stream.alloc_zeros::<f32>(EXPERTS)?;
    let mut s_idx = stream.alloc_zeros::<i32>(TOP_K)?;
    let mut s_w = stream.alloc_zeros::<f32>(TOP_K)?;
    routing.moe_router_step_pruned(
        stream,
        &synth_x_dev,
        &synth_router_dev,
        &zero_bias_dev,
        &mut s_logits,
        &mut s_idx,
        &mut s_w,
        ROUTE_SCALE,
        MoePruning {
            top_k: 6,
            threshold: 0.10,
            min_k: 2,
        },
    )?;
    let s_idx_h = stream.clone_dtoh(&s_idx)?;
    let s_w_h = stream.clone_dtoh(&s_w)?;
    assert_eq!(s_idx_h, vec![0, 1, 2, -1, -1, -1, -1, -1]);
    for &w in &s_w_h[..3] {
        assert!((w - ROUTE_SCALE / 3.0).abs() < 1e-5);
    }
    for &w in &s_w_h[3..TOP_K] {
        assert_eq!(w.to_bits(), 0.0f32.to_bits());
    }

    // Threshold + top_k across moe_router_step_pruned, moe_router_step_rows_pruned,
    // and moe_router_rows_pruned.
    let dyn_prune = MoePruning {
        top_k: 6,
        threshold: 0.12,
        min_k: 2,
    };

    let mut step_logits = stream.alloc_zeros::<f32>(EXPERTS)?;
    let mut step_idx = stream.alloc_zeros::<i32>(TOP_K)?;
    let mut step_w = stream.alloc_zeros::<f32>(TOP_K)?;
    routing.moe_router_step_pruned(
        stream,
        &single_row_dev,
        &weight_dev,
        &bias_dev,
        &mut step_logits,
        &mut step_idx,
        &mut step_w,
        ROUTE_SCALE,
        dyn_prune,
    )?;

    let mut step_rows_logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
    let mut step_rows_idx = stream.alloc_zeros::<i32>(rows * TOP_K)?;
    let mut step_rows_w = stream.alloc_zeros::<f32>(rows * TOP_K)?;
    routing.moe_router_step_rows_pruned(
        stream,
        &hidden_dev,
        &weight_dev,
        &bias_dev,
        &mut step_rows_logits,
        &mut step_rows_idx,
        &mut step_rows_w,
        ROUTE_SCALE,
        rows,
        dyn_prune,
    )?;

    let mut rows_logits = stream.alloc_zeros::<f32>(rows * EXPERTS)?;
    let mut rows_idx = stream.alloc_zeros::<i32>(rows * TOP_K)?;
    let mut rows_w = stream.alloc_zeros::<f32>(rows * TOP_K)?;
    let mut scratch = RouterRowsScratch::new(stream, rows)?;
    routing.moe_router_rows_pruned(
        stream,
        &hidden_dev,
        &weight_dev,
        &bias_dev,
        &mut rows_logits,
        &mut rows_idx,
        &mut rows_w,
        &mut scratch,
        ROUTE_SCALE,
        rows,
        dyn_prune,
    )?;

    let step_idx_h = stream.clone_dtoh(&step_idx)?;
    let step_w_h = stream.clone_dtoh(&step_w)?;
    let step_rows_idx_h = stream.clone_dtoh(&step_rows_idx)?;
    let step_rows_w_h = stream.clone_dtoh(&step_rows_w)?;
    let rows_idx_h = stream.clone_dtoh(&rows_idx)?;
    let rows_w_h = stream.clone_dtoh(&rows_w)?;

    assert_eq!(&step_rows_idx_h[..TOP_K], &step_idx_h[..]);
    assert_f32_within_ulps(
        "step_rows[0] vs step",
        &step_rows_w_h[..TOP_K],
        &step_w_h,
        0,
    );

    for (label, idx_h, w_h) in [
        ("moe_router_step_rows", &step_rows_idx_h, &step_rows_w_h),
        ("moe_router_rows", &rows_idx_h, &rows_w_h),
    ] {
        for r in 0..rows {
            let base = r * TOP_K;
            let kept = (0..TOP_K).filter(|&k| idx_h[base + k] >= 0).count();
            assert!(
                (dyn_prune.min_k..=dyn_prune.top_k).contains(&kept),
                "{label} row {r}: kept {kept} outside {}..={}",
                dyn_prune.min_k,
                dyn_prune.top_k
            );
            for k in 0..dyn_prune.min_k {
                assert!(idx_h[base + k] >= 0 && w_h[base + k] > 0.0);
            }
            for k in dyn_prune.top_k..TOP_K {
                assert_eq!(idx_h[base + k], -1);
                assert_eq!(w_h[base + k].to_bits(), 0.0f32.to_bits());
            }
            let mut sum = 0.0f32;
            for k in 0..TOP_K {
                if idx_h[base + k] < 0 {
                    assert_eq!(w_h[base + k].to_bits(), 0.0f32.to_bits());
                } else {
                    assert!(w_h[base + k] > 0.0);
                    sum += w_h[base + k];
                }
            }
            assert!(
                (sum - ROUTE_SCALE).abs() < 1e-5,
                "{label} row {r}: sum {sum} != {ROUTE_SCALE}"
            );
        }
    }
    Ok(())
}

/// `depth_attention_rows_batch` with 16 query sets (2D grid `(count, rows)` sharing rows in L2)
/// matches 16 individual `depth_attention_rows` calls bit-for-bit on `probs` and `dests`.
#[test]
fn depth_attention_rows_batch_matches_single() -> anyhow::Result<()> {
    const ROWS: usize = 64;
    const COUNT: usize = 16;
    const NB: usize = 3;
    const NQ: usize = 4;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let blocks = stream.clone_htod(&pseudo_random(NB * ROWS * HIDDEN, 1400, 1.0))?;
    let partial = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 1401, 1.0))?;
    let queries_host = pseudo_random(COUNT * NQ * HIDDEN, 1402, 1.0);
    let queries_all = stream.clone_htod(&queries_host)?;

    let probs_set = ROWS * NQ * (NB + 1);
    let mut probs_batch = stream.alloc_zeros::<f32>(COUNT * probs_set)?;
    let mut dests_batch: Vec<CudaSlice<bf16>> = (0..4)
        .map(|_| Ok(stream.alloc_zeros::<bf16>(COUNT * ROWS * HIDDEN)?))
        .collect::<anyhow::Result<_>>()?;
    let [bd0, bd1, bd2, bd3] = &mut dests_batch[..] else {
        unreachable!()
    };
    routing.depth_attention_rows_batch(
        stream,
        DepthRows {
            blocks: blocks.as_view(),
            partial: RowsPartial::Normalized(partial.as_view()),
            normed_partial: None,
            queries: &queries_all,
            out: None,
            probs: Some(probs_batch.as_view_mut()),
            dests: [
                Some(norm_dest(bd0, None)),
                Some(norm_dest(bd1, None)),
                Some(norm_dest(bd2, None)),
                Some(norm_dest(bd3, None)),
            ],
            dst_stride: HIDDEN,
            rows: ROWS,
        },
        RowsBatch {
            count: COUNT,
            probs_stride: probs_set,
            dst_stride: ROWS * HIDDEN,
        },
        EPS,
    )?;
    let probs_batch = stream.clone_dtoh(&probs_batch)?;
    let dests_batch: Vec<Vec<bf16>> = dests_batch
        .iter()
        .map(|d| Ok(stream.clone_dtoh(d)?))
        .collect::<anyhow::Result<_>>()?;

    for s in 0..COUNT {
        let q = stream.clone_htod(&queries_host[s * NQ * HIDDEN..(s + 1) * NQ * HIDDEN])?;
        let mut probs_one = stream.alloc_zeros::<f32>(probs_set)?;
        let mut dests_one: Vec<CudaSlice<bf16>> = (0..4)
            .map(|_| Ok(stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?))
            .collect::<anyhow::Result<_>>()?;
        let [sd0, sd1, sd2, sd3] = &mut dests_one[..] else {
            unreachable!()
        };
        routing.depth_attention_rows(
            stream,
            DepthRows {
                blocks: blocks.as_view(),
                partial: RowsPartial::Normalized(partial.as_view()),
                normed_partial: None,
                queries: &q,
                out: None,
                probs: Some(probs_one.as_view_mut()),
                dests: [
                    Some(norm_dest(sd0, None)),
                    Some(norm_dest(sd1, None)),
                    Some(norm_dest(sd2, None)),
                    Some(norm_dest(sd3, None)),
                ],
                dst_stride: HIDDEN,
                rows: ROWS,
            },
            EPS,
        )?;
        assert_f32_within_ulps(
            &format!("rows_batch set {s}: probs"),
            &probs_batch[s * probs_set..(s + 1) * probs_set],
            &stream.clone_dtoh(&probs_one)?,
            0,
        );
        for (k, sd) in dests_one.iter().enumerate() {
            assert_bf16_close(
                &format!("rows_batch set {s} dest {k}"),
                &dests_batch[k][s * ROWS * HIDDEN..(s + 1) * ROWS * HIDDEN],
                &stream.clone_dtoh(sd)?,
                0,
            );
        }
    }
    Ok(())
}
