//! Norm kernels against MLX outputs from `reference/fixtures/norm.py`.
//!
//! The kernels copy MLX's summation order, so every comparison requires bit-exact output.

#![cfg(any(target_os = "linux", target_os = "windows"))]

mod common;

use common::{
    Fixture, assert_bf16_close, assert_f32_within_ulps, pseudo_random, pseudo_random_bf16,
};
use cudarc::driver::CudaSlice;
use half::bf16;
use siphon_runtime::{
    BLOCK_SCALED_MMA, Gpu,
    ops::{
        QuantDest, QuantFormat,
        attention::Attention,
        conv::Conv,
        experts::{ExpertFormat, Experts, QuantizedRows},
        linear_fp8::{Fp8Gemm, Fp8GemmQuantized, Fp8Rows, LinearFp8},
        misc::{GateNormQuant, Misc},
        norm::{AttentionPostRows, KvConvWeights, Norm},
        routing::{DepthRows, DepthRowsQuant, NormDest, QuantNormDest, Routing, RowsPartial},
    },
};

const EPS: f32 = 1e-6;
const QK_THRESHOLD: f32 = 22.627_417;
const REL_THRESHOLD: f32 = 8.0;

/// Distance between two F32 values in units in the last place, ordering negatives correctly.
fn f32_ulps(a: f32, b: f32) -> u64 {
    let key = |v: f32| {
        let bits = i64::from(v.to_bits());
        if bits & 0x8000_0000 == 0 {
            bits
        } else {
            0x8000_0000 - bits
        }
    };
    key(a).abs_diff(key(b))
}

/// Fails unless `got` equals `want` bit for bit.
fn assert_f32_exact(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{label}[{i}]: got {g}, want {w} ({} ulps)",
            f32_ulps(g, w)
        );
    }
    eprintln!("{label}: all {} elements bit-exact", want.len());
}

struct Setup {
    fixture: Fixture,
    gpu: Gpu,
    norm: Norm,
}

impl Setup {
    fn new() -> anyhow::Result<Self> {
        let gpu = Gpu::new(0)?;
        let norm = Norm::load(gpu.context())?;
        Ok(Self {
            fixture: Fixture::load("norm")?,
            gpu,
            norm,
        })
    }
}

#[test]
fn rms_norm_matches_mlx() -> anyhow::Result<()> {
    let Setup { fixture, gpu, norm } = Setup::new()?;
    let (x, _) = fixture.bf16("rms_norm.x")?;
    let (weight, _) = fixture.bf16("rms_norm.weight")?;
    let (want, _) = fixture.bf16("rms_norm.out")?;

    let stream = gpu.stream();
    let x_dev = stream.clone_htod(&x)?;
    let weight_dev = stream.clone_htod(&weight)?;
    let mut out_dev = stream.alloc_zeros::<bf16>(x.len())?;
    norm.rms_norm(stream, &x_dev, &weight_dev, &mut out_dev, EPS)?;
    let got = stream.clone_dtoh(&out_dev)?;

    assert_bf16_close("rms_norm", &got, &want, 0);
    Ok(())
}

const HIDDEN: usize = 2304;
const KV: usize = 8 * 128;
const Q_HEADS: usize = 24;
const SHORT_DIVISOR: f32 = 2.236_068;
const DYNAMIC_DIVISOR: f32 = 3.0;

/// The BF16-input unweighted norms (F32 and BF16 output) against an F64 CPU reference.
#[test]
fn unweighted_rms_norm_bf16_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let norm = Norm::load(gpu.context())?;
    let x_host = pseudo_random_bf16(3 * HIDDEN, 7, 4.0, 0.0);
    let want_f32: Vec<f32> = x_host
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .flat_map(|row| {
            let sum_sq: f64 = row
                .iter()
                .map(|v| {
                    let f = f64::from(v.to_f32());
                    f * f
                })
                .sum();
            let scale = (1.0 / (sum_sq / HIDDEN as f64 + f64::from(EPS)).sqrt()) as f32;
            row.iter().map(move |v| v.to_f32() * scale)
        })
        .collect();
    let want_bf16: Vec<bf16> = want_f32.iter().map(|&v| bf16::from_f32(v)).collect();

    // Ones after the output rows must survive the call.
    let x = stream.clone_htod(&x_host)?;
    let end = 3 * HIDDEN;
    let mut out = stream.clone_htod(&vec![1f32; 2 * end])?;
    norm.unweighted_rms_norm_bf16(stream, &x, &mut out.slice_mut(..end), EPS)?;
    let got = stream.clone_dtoh(&out)?;
    assert_f32_within_ulps("f32 rows", &got[..end], &want_f32, 16);
    assert_f32_exact("after the f32 rows", &got[end..], &vec![1.0; end]);

    let mut out = stream.clone_htod(&vec![bf16::ONE; 2 * end])?;
    norm.unweighted_rms_norm_bf16_to_bf16(stream, &x, &mut out.slice_mut(..end), EPS)?;
    let got = stream.clone_dtoh(&out)?;
    assert_bf16_close("bf16 rows", &got[..end], &want_bf16, 1);
    assert_bf16_close("after the bf16 rows", &got[end..], &vec![bf16::ONE; end], 0);
    Ok(())
}

/// CPU reference for one row of static or dynamic K/V conv, shifting `x_raw` into `state`.
fn conv_cpu_row(
    x_raw: &[bf16],
    state: &mut [f32],
    static_weight: Option<&[bf16]>,
    dynamic: Option<(&[bf16], &[f32])>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; KV];
    for c in 0..KV {
        let win = [
            state[c],
            state[KV + c],
            state[2 * KV + c],
            x_raw[c].to_f32(),
        ];
        out[c] = if let Some((dyn_taps, stat_w)) = dynamic {
            let head = c / 128;
            let mut acc = 0.0f32;
            for lag in 0..4 {
                let w = stat_w[lag * KV + c] + dyn_taps[head * 4 + lag].to_f32();
                acc += win[3 - lag] * w;
            }
            bf16::from_f32((acc + win[3]) / DYNAMIC_DIVISOR).to_f32()
        } else {
            let weight = static_weight.expect("static conv weight");
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += bf16::from_f32(win[k]).to_f32() * weight[c * 4 + k].to_f32();
            }
            let conv = bf16::from_f32(acc).to_f32();
            bf16::from_f32((conv + win[3]) / SHORT_DIVISOR).to_f32()
        };
        state[c] = win[1];
        state[KV + c] = win[2];
        state[2 * KV + c] = win[3];
    }
    out
}

/// CPU reference for L2-clipping each `dim`-wide head (with optional per-element `scale` and
/// optional query `tau` log scale).
fn l2_clip_cpu(
    x: &[f32],
    scale: Option<&[bf16]>,
    dim: usize,
    threshold: f32,
    tau: Option<f32>,
) -> Vec<bf16> {
    let mut out = Vec::with_capacity(x.len());
    for (h, head) in x.chunks_exact(dim).enumerate() {
        let scaled: Vec<f32> = head
            .iter()
            .enumerate()
            .map(|(i, &v)| scale.map_or(v, |sc| v * sc[h * dim + i].to_f32()))
            .collect();
        let sum_sq: f64 = scaled.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let factor = (threshold / (sum_sq.sqrt() as f32 + 1e-6)).min(1.0);
        for &v in &scaled {
            let clipped = bf16::from_f32(v * factor);
            out.push(tau.map_or(clipped, |t| bf16::from_f32(clipped.to_f32() * t)));
        }
    }
    out
}

/// The multi-row attention post-processing (`attention_post_rows`, both fused-bias and tiled
/// no-bias paths) against a CPU reference, over chunks of 5, 1, 2 and 7 rows with carried
/// conv states, for static and dynamic convs, with and without log scaling, and its fused
/// relative bias against `Attention::relative_bias_rows` of its relative states.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises static/dynamic convs, log scaling, fused bias and tiled path per chunk"
)]
fn attention_post_rows_match_cpu() -> anyhow::Result<()> {
    const CHUNKS: [usize; 4] = [5, 1, 2, 7];
    // Columns of the relative bias table.
    const EXTENT: usize = 64;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let norm = Norm::load(gpu.context())?;
    let conv = Conv::load(gpu.context())?;
    let attention = Attention::load(gpu.context())?;
    let table = stream.clone_htod(&pseudo_random_bf16(16 * EXTENT, 78, 1.0, 0.0))?;
    let (alpha, n_floor) = (0.1, 8192.0);
    let q_scale_host = pseudo_random_bf16(Q_HEADS * 128, 70, 0.5, 1.0);
    let r_scale_host = pseudo_random_bf16(Q_HEADS * 16, 71, 0.5, 1.0);
    let k_weight_host = pseudo_random_bf16(KV * 4, 72, 0.5, 0.0);
    let v_weight_host = pseudo_random_bf16(KV * 4, 73, 0.5, 0.0);
    let k_static_host = pseudo_random(4 * KV, 74, 0.5);
    let v_static_host = pseudo_random(4 * KV, 75, 0.5);
    let q_scale = stream.clone_htod(&q_scale_host)?;
    let r_scale = stream.clone_htod(&r_scale_host)?;
    let k_weight = stream.clone_htod(&k_weight_host)?;
    let v_weight = stream.clone_htod(&v_weight_host)?;
    let k_static = stream.clone_htod(&k_static_host)?;
    let v_static = stream.clone_htod(&v_static_host)?;
    for (dynamic, log_scale) in [(false, false), (false, true), (true, false), (true, true)] {
        let start_k = pseudo_random(3 * KV, 76, 2.0);
        let start_v = pseudo_random(3 * KV, 77, 2.0);
        let (mut k_state, mut v_state) =
            (stream.clone_htod(&start_k)?, stream.clone_htod(&start_v)?);
        let (mut k_state_ref, mut v_state_ref) = (start_k, start_v);
        // Positions around the log-scaling floor, so tau changes within a chunk.
        let mut position = 8185u32;
        for (chunk, &rows) in CHUNKS.iter().enumerate() {
            let label = format!("dynamic {dynamic}, log scale {log_scale}, chunk {chunk}");
            let seed = 200 + 10 * chunk as u32;
            let k_raw_host = pseudo_random_bf16(rows * KV, seed + 1, 6.0, 0.0);
            let v_raw_host = pseudo_random_bf16(rows * KV, seed + 2, 6.0, 0.0);
            let k_dyn_host = pseudo_random_bf16(rows * 32, seed + 3, 0.5, 0.0);
            let v_dyn_host = pseudo_random_bf16(rows * 32, seed + 4, 0.5, 0.0);
            let q_raw_host = pseudo_random_bf16(rows * Q_HEADS * 128, seed + 5, 3.0, 0.0);
            let r_raw_host = pseudo_random_bf16(rows * Q_HEADS * 16, seed + 6, 3.0, 0.0);

            let mut want: [Vec<bf16>; 4] = Default::default();
            for r in 0..rows {
                let k_conv = conv_cpu_row(
                    &k_raw_host[r * KV..(r + 1) * KV],
                    &mut k_state_ref,
                    (!dynamic).then_some(k_weight_host.as_slice()),
                    dynamic
                        .then_some((&k_dyn_host[r * 32..(r + 1) * 32], k_static_host.as_slice())),
                );
                let v_conv = conv_cpu_row(
                    &v_raw_host[r * KV..(r + 1) * KV],
                    &mut v_state_ref,
                    (!dynamic).then_some(v_weight_host.as_slice()),
                    dynamic
                        .then_some((&v_dyn_host[r * 32..(r + 1) * 32], v_static_host.as_slice())),
                );
                want[0].extend(l2_clip_cpu(&k_conv, None, 128, QK_THRESHOLD, None));
                for head in v_conv.as_chunks::<128>().0 {
                    let sum_sq: f64 = head.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let scale = 1.0 / ((sum_sq / 128.0) as f32 + EPS).sqrt();
                    want[1].extend(head.iter().map(|&v| bf16::from_f32(v * scale)));
                }
                let tau = log_scale.then(|| {
                    let ratio = ((position + r as u32) as f32 + 1.0) / n_floor;
                    1.0 + alpha * ratio.max(1.0).ln()
                });
                let q_row: Vec<f32> = q_raw_host[r * Q_HEADS * 128..(r + 1) * Q_HEADS * 128]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let r_row: Vec<f32> = r_raw_host[r * Q_HEADS * 16..(r + 1) * Q_HEADS * 16]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                want[2].extend(l2_clip_cpu(
                    &q_row,
                    Some(&q_scale_host),
                    128,
                    QK_THRESHOLD,
                    tau,
                ));
                want[3].extend(l2_clip_cpu(
                    &r_row,
                    Some(&r_scale_host),
                    16,
                    REL_THRESHOLD,
                    tau,
                ));
            }

            let (k_raw, v_raw) = (
                stream.clone_htod(&k_raw_host)?,
                stream.clone_htod(&v_raw_host)?,
            );
            let (k_dyn, v_dyn) = (
                stream.clone_htod(&k_dyn_host)?,
                stream.clone_htod(&v_dyn_host)?,
            );
            let (q_raw, r_raw) = (
                stream.clone_htod(&q_raw_host)?,
                stream.clone_htod(&r_raw_host)?,
            );
            let start = stream.clone_htod(&[position])?;
            let mut k: CudaSlice<bf16> = stream.alloc_zeros(rows * KV)?;
            let mut v: CudaSlice<bf16> = stream.alloc_zeros(rows * KV)?;
            let mut q: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * 128)?;
            let mut rel: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * 16)?;
            let mut bias: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * EXTENT)?;
            let make_conv = || {
                if dynamic {
                    KvConvWeights::Dynamic {
                        k_dynamic: k_dyn.as_view(),
                        v_dynamic: v_dyn.as_view(),
                        k_static: &k_static,
                        v_static: &v_static,
                    }
                } else {
                    KvConvWeights::Static {
                        k: &k_weight,
                        v: &v_weight,
                    }
                }
            };
            norm.attention_post_rows(
                stream,
                AttentionPostRows {
                    k_raw: k_raw.as_view(),
                    v_raw: v_raw.as_view(),
                    conv: make_conv(),
                    k_state: &k_state,
                    v_state: &v_state,
                    q_raw: q_raw.as_view(),
                    q_scale: &q_scale,
                    r_raw: r_raw.as_view(),
                    r_scale: &r_scale,
                    k: k.as_view_mut(),
                    v: v.as_view_mut(),
                    q: q.as_view_mut(),
                    r: rel.as_view_mut(),
                    log_scale: log_scale.then_some((start.as_view(), alpha, n_floor)),
                    qk_threshold: QK_THRESHOLD,
                    rel_threshold: REL_THRESHOLD,
                    eps: EPS,
                    bias: Some((&table, bias.as_view_mut())),
                    batch: None,
                },
                rows,
            )?;
            // Also check the tiled no-bias fast path matches the fused-bias path bit for bit.
            let mut k_tiled: CudaSlice<bf16> = stream.alloc_zeros(rows * KV)?;
            let mut v_tiled: CudaSlice<bf16> = stream.alloc_zeros(rows * KV)?;
            let mut q_tiled: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * 128)?;
            let mut rel_tiled: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * 16)?;
            norm.attention_post_rows(
                stream,
                AttentionPostRows {
                    k_raw: k_raw.as_view(),
                    v_raw: v_raw.as_view(),
                    conv: make_conv(),
                    k_state: &k_state,
                    v_state: &v_state,
                    q_raw: q_raw.as_view(),
                    q_scale: &q_scale,
                    r_raw: r_raw.as_view(),
                    r_scale: &r_scale,
                    k: k_tiled.as_view_mut(),
                    v: v_tiled.as_view_mut(),
                    q: q_tiled.as_view_mut(),
                    r: rel_tiled.as_view_mut(),
                    log_scale: log_scale.then_some((start.as_view(), alpha, n_floor)),
                    qk_threshold: QK_THRESHOLD,
                    rel_threshold: REL_THRESHOLD,
                    eps: EPS,
                    bias: None,
                    batch: None,
                },
                rows,
            )?;
            let mut bias_ref: CudaSlice<bf16> = stream.alloc_zeros(rows * Q_HEADS * EXTENT)?;
            attention.relative_bias_rows(stream, &rel, &table, &mut bias_ref)?;
            assert_bf16_close(
                &format!("{label}: bias"),
                &stream.clone_dtoh(&bias)?,
                &stream.clone_dtoh(&bias_ref)?,
                0,
            );
            conv.shift_state(stream, &k_raw, &mut k_state, KV, rows)?;
            conv.shift_state(stream, &v_raw, &mut v_state, KV, rows)?;
            for (name, got, tiled, want) in [
                ("k", &k, &k_tiled, &want[0]),
                ("v", &v, &v_tiled, &want[1]),
                ("q", &q, &q_tiled, &want[2]),
                ("r", &rel, &rel_tiled, &want[3]),
            ] {
                let got_host = stream.clone_dtoh(got)?;
                assert!(
                    got_host.iter().any(|x| x.to_f32() != 0.0),
                    "{label}: {name} is all zero"
                );
                assert_bf16_close(&format!("{label}: {name}"), &got_host, want, 1);
                assert_bf16_close(
                    &format!("{label}: {name} tiled"),
                    &stream.clone_dtoh(tiled)?,
                    &got_host,
                    0,
                );
            }
            for (name, got, want) in [
                ("k state", &k_state, &k_state_ref),
                ("v state", &v_state, &v_state_ref),
            ] {
                assert_f32_within_ulps(
                    &format!("{label}: {name}"),
                    &stream.clone_dtoh(got)?,
                    want,
                    0,
                );
            }
            position += rows as u32;
        }
    }
    Ok(())
}

/// Runs the standalone quantizer matching `format` on BF16 `x` (`[rows, HIDDEN]`) into `out`.
fn quantize_reference(
    stream: &cudarc::driver::CudaStream,
    experts: &Experts,
    x: &CudaSlice<bf16>,
    format: QuantFormat,
    dummy_global_scale: &CudaSlice<f32>,
    out: &mut QuantizedRows,
) -> anyhow::Result<()> {
    if !BLOCK_SCALED_MMA {
        return match format {
            QuantFormat::Mxfp8 => {
                experts.quantize_rows_fp8_per_row(stream, x, HIDDEN, ExpertFormat::Mxfp8, out)
            }
            QuantFormat::Mxfp8Paired => experts.quantize_rows_fp8_per_row(
                stream,
                x,
                HIDDEN,
                ExpertFormat::Nvfp4 {
                    global_scale: dummy_global_scale,
                    scale_base: None,
                },
                out,
            ),
            QuantFormat::Nvfp4 => unreachable!("NVFP4 quantization is sm_120a only"),
        };
    }
    match format {
        QuantFormat::Mxfp8 => experts.quantize_rows(stream, x, HIDDEN, ExpertFormat::Mxfp8, out),
        QuantFormat::Mxfp8Paired => experts.quantize_rows_fp8(
            stream,
            x,
            HIDDEN,
            ExpertFormat::Nvfp4 {
                global_scale: dummy_global_scale,
                scale_base: None,
            },
            out,
        ),
        QuantFormat::Nvfp4 => experts.quantize_rows(
            stream,
            x,
            HIDDEN,
            ExpertFormat::Nvfp4 {
                global_scale: dummy_global_scale,
                scale_base: None,
            },
            out,
        ),
    }
}

/// Asserts that `got` matches `want` bit for bit for `rows` rows of `HIDDEN` in `format`.
fn assert_quant_exact(
    label: &str,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    got: &QuantizedRows,
    got_outer_override: Option<&CudaSlice<f32>>,
    want: &QuantizedRows,
    rows: usize,
    format: QuantFormat,
) -> anyhow::Result<()> {
    let v_len = rows * format.value_bytes(HIDDEN);
    assert_eq!(
        stream.clone_dtoh(&got.values().slice(..v_len))?,
        stream.clone_dtoh(&want.values().slice(..v_len))?,
        "{label}: quantized values"
    );
    if BLOCK_SCALED_MMA {
        let s_len = rows * format.scale_bytes(HIDDEN);
        assert_eq!(
            stream.clone_dtoh(&got.scales().slice(..s_len))?,
            stream.clone_dtoh(&want.scales().slice(..s_len))?,
            "{label}: quantized scales"
        );
        if format == QuantFormat::Nvfp4 {
            let g = stream.clone_dtoh(&got.outer().slice(..rows))?;
            let w = stream.clone_dtoh(&want.outer().slice(..rows))?;
            assert_f32_exact(&format!("{label}: outer scale"), &g, &w);
        }
    } else {
        let g = stream.clone_dtoh(&got_outer_override.unwrap_or(got.outer()).slice(..rows))?;
        let w = stream.clone_dtoh(&want.outer().slice(..rows))?;
        assert_f32_exact(&format!("{label}: per-row outer scale"), &g, &w);
    }
    Ok(())
}

/// Asserts that one slot of `fp8_rows` matches the standalone dense FP8 quantizer
/// (`BLOCK_SCALED_MMA`: bit-exact block-32 values + UE8M0 scales via `want_q`; `sm_89`:
/// bit-exact per-row E4M3 values + F32 scales via `LinearFp8::gemm`'s dense quantizer).
#[expect(
    clippy::too_many_arguments,
    reason = "compares one Fp8Rows slot against standalone dense quantization on sm_120a and sm_89"
)]
fn assert_fp8_slot_matches(
    label: &str,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    fp8_rows: &Fp8Rows,
    want_q: &QuantizedRows,
    linear_fp8: &LinearFp8,
    dummy_weight: &siphon_runtime::ops::linear_fp8::Fp8Matrix,
    ref_bf16: &CudaSlice<bf16>,
    slot: usize,
    rows: usize,
) -> anyhow::Result<()> {
    let slot_vals = rows * HIDDEN;
    let slot_scales = rows * (HIDDEN / 32);
    if BLOCK_SCALED_MMA {
        assert_eq!(
            stream.clone_dtoh(
                &fp8_rows
                    .values()
                    .slice(slot * slot_vals..(slot + 1) * slot_vals)
            )?,
            stream.clone_dtoh(&want_q.values().slice(..slot_vals))?,
            "{label}: values"
        );
        assert_eq!(
            stream.clone_dtoh(
                &fp8_rows
                    .scales()
                    .slice(slot * slot_scales..(slot + 1) * slot_scales)
            )?,
            stream.clone_dtoh(&want_q.scales().slice(..slot_scales))?,
            "{label}: scales"
        );
    } else {
        let mut ref_fp8 = Fp8Rows::new(stream, slot_vals)?;
        let mut dummy_out = stream.alloc_zeros::<bf16>(rows * dummy_weight.rows())?;
        linear_fp8.gemm(
            stream,
            &mut [Fp8Gemm {
                weight: dummy_weight,
                x: ref_bf16.slice(..),
                out: dummy_out.slice_mut(..),
            }],
            rows,
            &mut ref_fp8,
        )?;
        assert_eq!(
            stream.clone_dtoh(
                &fp8_rows
                    .values()
                    .slice(slot * slot_vals..(slot + 1) * slot_vals)
            )?,
            stream.clone_dtoh(&ref_fp8.values().slice(..slot_vals))?,
            "{label}: values"
        );
        let raw_got = stream.clone_dtoh(
            &fp8_rows
                .scales()
                .slice(slot * slot_scales..slot * slot_scales + rows * 4),
        )?;
        let raw_want = stream.clone_dtoh(&ref_fp8.scales().slice(..rows * 4))?;
        let to_f32 = |raw: &[u8]| -> Vec<f32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        };
        assert_f32_within_ulps(
            &format!("{label}: per-row scales"),
            &to_f32(&raw_got),
            &to_f32(&raw_want),
            1,
        );
    }
    Ok(())
}

/// Fused `rms_norm_quant` (BF16 input) matches unfused `rms_norm` + standalone quantization
/// bit for bit across MXFP8, paired MXFP8, and (on Blackwell) NVFP4, both with and without
/// BF16 output, and feeds `LinearFp8::gemm_quantized` identically to `LinearFp8::gemm`.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests all quantization formats and FP8 GEMM"
)]
fn rms_norm_quant_matches_separate() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let norm = Norm::load(gpu.context())?;
    let experts = Experts::load(gpu.context())?;
    let linear_fp8 = LinearFp8::load(gpu.context())?;
    let weight = stream.clone_htod(&pseudo_random_bf16(HIDDEN, 801, 0.5, 1.0))?;
    let dummy_scale = stream.alloc_zeros::<f32>(1)?;
    let formats: Vec<QuantFormat> = if BLOCK_SCALED_MMA {
        vec![
            QuantFormat::Mxfp8,
            QuantFormat::Mxfp8Paired,
            QuantFormat::Nvfp4,
        ]
    } else {
        vec![QuantFormat::Mxfp8, QuantFormat::Mxfp8Paired]
    };

    for rows in [1usize, 17, 64] {
        let seed_off = u32::try_from(rows)?;
        let x_bf16 =
            stream.clone_htod(&pseudo_random_bf16(rows * HIDDEN, 810 + seed_off, 4.0, 0.0))?;
        let mut ref_bf16 = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
        norm.rms_norm(stream, &x_bf16, &weight, &mut ref_bf16, EPS)?;
        let ref_bf16_host = stream.clone_dtoh(&ref_bf16)?;

        let mut want_q = QuantizedRows::new(stream, rows * HIDDEN, rows)?;
        let mut got_q = QuantizedRows::new(stream, rows * HIDDEN, rows)?;
        for &format in &formats {
            quantize_reference(
                stream,
                &experts,
                &ref_bf16,
                format,
                &dummy_scale,
                &mut want_q,
            )?;
            for write_bf16 in [true, false] {
                let mut got_bf16 = stream.alloc_zeros::<bf16>(rows * HIDDEN)?;
                let mut got_outer = stream.alloc_zeros::<f32>(rows)?;
                let mut dest = got_q.as_quant_dest(rows, HIDDEN, format)?;
                if !BLOCK_SCALED_MMA {
                    dest.outer = Some(got_outer.as_view_mut());
                }
                norm.rms_norm_quant(
                    stream,
                    &x_bf16,
                    &weight,
                    write_bf16.then(|| got_bf16.as_view_mut()),
                    dest,
                    EPS,
                )?;
                let label = format!("rms_norm_quant rows={rows} {format:?} bf16={write_bf16}");
                if write_bf16 {
                    assert_bf16_close(&label, &stream.clone_dtoh(&got_bf16)?, &ref_bf16_host, 0);
                }
                assert_quant_exact(
                    &label,
                    stream,
                    &got_q,
                    (!BLOCK_SCALED_MMA).then_some(&got_outer),
                    &want_q,
                    rows,
                    format,
                )?;
            }
        }
    }

    // End-to-end check: `rms_norm_quant` -> `LinearFp8::gemm_quantized` matches
    // `rms_norm` -> `LinearFp8::gemm` bit for bit on both sm_120a and sm_89.
    {
        const M: usize = 35;
        const N: usize = 256;
        let x = stream.clone_htod(&pseudo_random_bf16(M * HIDDEN, 850, 3.0, 0.0))?;
        let w_bf16 = stream.clone_htod(&pseudo_random_bf16(N * HIDDEN, 851, 0.5, 0.0))?;
        let w_fp8 = linear_fp8.quantize(stream, &w_bf16, N, HIDDEN)?;
        let mut normed = stream.alloc_zeros::<bf16>(M * HIDDEN)?;
        norm.rms_norm(stream, &x, &weight, &mut normed, EPS)?;
        let mut scratch_ref = Fp8Rows::new(stream, M * HIDDEN)?;
        let mut want_y = stream.alloc_zeros::<bf16>(M * N)?;
        linear_fp8.gemm(
            stream,
            &mut [Fp8Gemm {
                weight: &w_fp8,
                x: normed.as_view(),
                out: want_y.as_view_mut(),
            }],
            M,
            &mut scratch_ref,
        )?;

        let mut scratch_got = Fp8Rows::new(stream, M * HIDDEN)?;
        {
            let [(values, scales)]: [_; 1] = scratch_got
                .split_slots_mut(M, HIDDEN, 1)?
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected 1 dense slot"))?;
            norm.rms_norm_quant(
                stream,
                &x,
                &weight,
                None,
                QuantDest {
                    format: QuantFormat::Mxfp8,
                    values,
                    scales,
                    outer: None,
                },
                EPS,
            )?;
        }
        let mut got_y = stream.alloc_zeros::<bf16>(M * N)?;
        linear_fp8.gemm_quantized(
            stream,
            &mut [Fp8GemmQuantized {
                weight: &w_fp8,
                x_offset: 0,
                out: got_y.as_view_mut(),
            }],
            M,
            &scratch_got,
        )?;
        assert_bf16_close(
            "rms_norm_quant -> gemm_quantized",
            &stream.clone_dtoh(&got_y)?,
            &stream.clone_dtoh(&want_y)?,
            0,
        );
    }
    Ok(())
}

/// Fused `Routing::depth_attention_rows_quant` (1 and 3 queries) and
/// `Misc::message_gate_out_rows_quant` match unfused norm + standalone quantization bit for
/// bit across MXFP8, paired MXFP8, and (on Blackwell) NVFP4.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests depth attention (nq=1,3) and message gate"
)]
fn fused_depth_and_gate_norm_quant_match_separate() -> anyhow::Result<()> {
    const ROWS: usize = 35;
    const NB: usize = 2;
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let routing = Routing::load(gpu.context())?;
    let misc = Misc::load(gpu.context())?;
    let experts = Experts::load(gpu.context())?;
    let linear_fp8 = LinearFp8::load(gpu.context())?;
    let dummy_w_bf16 = stream.alloc_zeros::<bf16>(32 * HIDDEN)?;
    let dummy_fp8_w = linear_fp8.quantize_any(stream, &dummy_w_bf16, 32, HIDDEN)?;
    let dummy_scale = stream.alloc_zeros::<f32>(1)?;
    let formats: Vec<QuantFormat> = if BLOCK_SCALED_MMA {
        vec![
            QuantFormat::Mxfp8,
            QuantFormat::Mxfp8Paired,
            QuantFormat::Nvfp4,
        ]
    } else {
        vec![QuantFormat::Mxfp8, QuantFormat::Mxfp8Paired]
    };

    let blocks = stream.clone_htod(&pseudo_random(NB * ROWS * HIDDEN, 900, 1.5))?;
    let partial_bf16 = stream.clone_htod(&pseudo_random_bf16(ROWS * HIDDEN, 901, 2.0, 0.0))?;
    let q1 = stream.clone_htod(&pseudo_random(HIDDEN, 902, 1.0))?;
    let q3 = stream.clone_htod(&pseudo_random(3 * HIDDEN, 903, 1.0))?;
    let norm_weights: Vec<CudaSlice<bf16>> = (0..3u32)
        .map(|k| {
            stream
                .clone_htod(&pseudo_random_bf16(HIDDEN, 910 + k, 0.5, 1.0))
                .map_err(anyhow::Error::from)
        })
        .collect::<anyhow::Result<_>>()?;

    // 1. depth_attention_rows_quant (nq = 1): all formats, with and without BF16 output.
    let mut ref_bf16 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    routing.depth_attention_rows(
        stream,
        DepthRows {
            blocks: blocks.as_view(),
            partial: RowsPartial::Bf16(partial_bf16.as_view()),
            normed_partial: None,
            queries: &q1,
            out: None,
            probs: None,
            dests: [
                Some(NormDest {
                    out: ref_bf16.as_view_mut(),
                    weight: Some(&norm_weights[0]),
                }),
                None,
                None,
                None,
            ],
            dst_stride: HIDDEN,
            rows: ROWS,
        },
        EPS,
    )?;
    let ref_bf16_host = stream.clone_dtoh(&ref_bf16)?;
    let mut want_q = QuantizedRows::new(stream, ROWS * HIDDEN, ROWS)?;
    let mut got_q = QuantizedRows::new(stream, ROWS * HIDDEN, ROWS)?;
    for &format in &formats {
        quantize_reference(
            stream,
            &experts,
            &ref_bf16,
            format,
            &dummy_scale,
            &mut want_q,
        )?;
        for write_bf16 in [true, false] {
            let mut got_bf16 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
            let mut got_outer = stream.alloc_zeros::<f32>(ROWS)?;
            let mut quant = got_q.as_quant_dest(ROWS, HIDDEN, format)?;
            if !BLOCK_SCALED_MMA {
                quant.outer = Some(got_outer.as_view_mut());
            }
            routing.depth_attention_rows_quant(
                stream,
                DepthRowsQuant {
                    blocks: blocks.as_view(),
                    partial: RowsPartial::Bf16(partial_bf16.as_view()),
                    normed_partial: None,
                    queries: &q1,
                    out: None,
                    probs: None,
                    dests: [
                        Some(QuantNormDest {
                            out: write_bf16.then(|| got_bf16.as_view_mut()),
                            weight: Some(&norm_weights[0]),
                            quant,
                        }),
                        None,
                        None,
                        None,
                    ],
                    dst_stride: HIDDEN,
                    quant_col_offset: 0,
                    rows: ROWS,
                },
                EPS,
            )?;
            let label = format!("depth_attention_rows_quant nq=1 {format:?} bf16={write_bf16}");
            if write_bf16 {
                assert_bf16_close(&label, &stream.clone_dtoh(&got_bf16)?, &ref_bf16_host, 0);
            }
            assert_quant_exact(
                &label,
                stream,
                &got_q,
                (!BLOCK_SCALED_MMA).then_some(&got_outer),
                &want_q,
                ROWS,
                format,
            )?;
        }
    }

    // 2. depth_attention_rows_quant (nq = 3): 3 MXFP8 destinations into Fp8Rows slots.
    let mut ref_d0 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    let mut ref_d1 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    let mut ref_d2 = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    routing.depth_attention_rows(
        stream,
        DepthRows {
            blocks: blocks.as_view(),
            partial: RowsPartial::Bf16(partial_bf16.as_view()),
            normed_partial: None,
            queries: &q3,
            out: None,
            probs: None,
            dests: [
                Some(NormDest {
                    out: ref_d0.as_view_mut(),
                    weight: Some(&norm_weights[0]),
                }),
                Some(NormDest {
                    out: ref_d1.as_view_mut(),
                    weight: Some(&norm_weights[1]),
                }),
                Some(NormDest {
                    out: ref_d2.as_view_mut(),
                    weight: Some(&norm_weights[2]),
                }),
                None,
            ],
            dst_stride: HIDDEN,
            rows: ROWS,
        },
        EPS,
    )?;
    let mut fp8_rows = Fp8Rows::new(stream, 3 * ROWS * HIDDEN)?;
    {
        let [(v0, s0), (v1, s1), (v2, s2)]: [_; 3] = fp8_rows
            .split_slots_mut(ROWS, HIDDEN, 3)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 3 dense slots"))?;
        routing.depth_attention_rows_quant(
            stream,
            DepthRowsQuant {
                blocks: blocks.as_view(),
                partial: RowsPartial::Bf16(partial_bf16.as_view()),
                normed_partial: None,
                queries: &q3,
                out: None,
                probs: None,
                dests: [
                    Some(QuantNormDest {
                        out: None,
                        weight: Some(&norm_weights[0]),
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values: v0,
                            scales: s0,
                            outer: None,
                        },
                    }),
                    Some(QuantNormDest {
                        out: None,
                        weight: Some(&norm_weights[1]),
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values: v1,
                            scales: s1,
                            outer: None,
                        },
                    }),
                    Some(QuantNormDest {
                        out: None,
                        weight: Some(&norm_weights[2]),
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values: v2,
                            scales: s2,
                            outer: None,
                        },
                    }),
                    None,
                ],
                dst_stride: HIDDEN,
                quant_col_offset: 0,
                rows: ROWS,
            },
            EPS,
        )?;
    }
    for (k, ref_d) in [&ref_d0, &ref_d1, &ref_d2].into_iter().enumerate() {
        quantize_reference(
            stream,
            &experts,
            ref_d,
            QuantFormat::Mxfp8,
            &dummy_scale,
            &mut want_q,
        )?;
        assert_fp8_slot_matches(
            &format!("depth_attention_rows_quant nq=3 slot {k}"),
            stream,
            &fp8_rows,
            &want_q,
            &linear_fp8,
            &dummy_fp8_w,
            ref_d,
            k,
            ROWS,
        )?;
    }

    // 3. message_gate_out_rows_quant: all formats, with and without BF16 normed output.
    let down = stream.clone_htod(&pseudo_random_bf16(ROWS * 64, 920, 2.0, 0.0))?;
    let forget = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 921, 0.3, 0.0))?;
    let gain = stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 922, 0.3, 0.0))?;
    let h = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 923, 3.0))?;
    let m_vec = stream.clone_htod(&pseudo_random(ROWS * HIDDEN, 924, 1.5))?;
    let mut gate_out_ref = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
    let mut gate_norm_ref = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
    misc.message_gate_out_rows(
        stream,
        &down,
        None,
        &forget,
        &gain,
        (&h, HIDDEN),
        (&m_vec, HIDDEN),
        None,
        &mut gate_out_ref,
        Some((&norm_weights[0], &mut gate_norm_ref)),
        EPS,
        ROWS,
    )?;
    let gate_out_ref_host = stream.clone_dtoh(&gate_out_ref)?;
    let gate_norm_ref_host = stream.clone_dtoh(&gate_norm_ref)?;
    for &format in &formats {
        quantize_reference(
            stream,
            &experts,
            &gate_norm_ref,
            format,
            &dummy_scale,
            &mut want_q,
        )?;
        for write_bf16 in [true, false] {
            let mut gate_out = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
            let mut gate_norm = stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?;
            let mut got_outer = stream.alloc_zeros::<f32>(ROWS)?;
            let mut quant = got_q.as_quant_dest(ROWS, HIDDEN, format)?;
            if !BLOCK_SCALED_MMA {
                quant.outer = Some(got_outer.as_view_mut());
            }
            misc.message_gate_out_rows_quant(
                stream,
                &down,
                None,
                &forget,
                &gain,
                (&h, HIDDEN),
                (&m_vec, HIDDEN),
                None,
                &mut gate_out,
                GateNormQuant {
                    weight: &norm_weights[0],
                    normed: write_bf16.then(|| gate_norm.as_view_mut()),
                    quant,
                },
                EPS,
                ROWS,
            )?;
            let label = format!("message_gate_out_rows_quant {format:?} bf16={write_bf16}");
            assert_f32_exact(
                &format!("{label}: out"),
                &stream.clone_dtoh(&gate_out)?,
                &gate_out_ref_host,
            );
            if write_bf16 {
                assert_bf16_close(
                    &format!("{label}: normed"),
                    &stream.clone_dtoh(&gate_norm)?,
                    &gate_norm_ref_host,
                    0,
                );
            }
            assert_quant_exact(
                &label,
                stream,
                &got_q,
                (!BLOCK_SCALED_MMA).then_some(&got_outer),
                &want_q,
                ROWS,
                format,
            )?;
        }
    }

    // 4. message_gate_out_rows_3 (3-slot batched attention-side message gates): matches
    //    3 sequential calls of message_gate_out_rows + standalone quant BIT FOR BIT for
    //    both Shared (sliding) and InPlace (global) buffer layouts, BF16 and MXFP8.
    {
        use siphon_runtime::ops::misc::{GateOut3Buffers, GateOut3Slot, MessageMix};
        const NB: usize = 3;
        let blocks = stream.clone_htod(&pseudo_random(NB * ROWS * HIDDEN, 930, 1.5))?;
        let probs_stride = 4 * (NB + 1);
        let probs_host: Vec<f32> = (0..ROWS * probs_stride)
            .map(|i| 0.1 + ((i * 37) % 17) as f32 * 0.05)
            .collect();
        let probs = stream.clone_htod(&probs_host)?;
        let downs3 = [
            stream.clone_htod(&pseudo_random_bf16(ROWS * 64, 940, 2.0, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(ROWS * 64, 941, 2.0, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(ROWS * 64, 942, 2.0, 0.0))?,
        ];
        let forgets3 = [
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 943, 0.3, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 944, 0.3, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 945, 0.3, 0.0))?,
        ];
        let gains3 = [
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 946, 0.3, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 947, 0.3, 0.0))?,
            stream.clone_htod(&pseudo_random_bf16(HIDDEN * 64, 948, 0.3, 0.0))?,
        ];
        let h3_host = pseudo_random(ROWS * 3 * HIDDEN, 949, 2.5);
        for h_shared in [true, false] {
            let (h_stride, h_slot_stride) = if h_shared {
                (HIDDEN, 0)
            } else {
                (3 * HIDDEN, HIDDEN)
            };
            let h_ref = if h_shared {
                h.clone()
            } else {
                stream.clone_htod(&h3_host)?
            };
            let mut ref_out = stream.alloc_zeros::<f32>(ROWS * HIDDEN)?;
            let mut ref_norms = [
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
            ];
            for k in 0..3 {
                misc.message_gate_out_rows(
                    stream,
                    &downs3[k],
                    None,
                    &forgets3[k],
                    &gains3[k],
                    (&h_ref.slice(k * h_slot_stride..), h_stride),
                    (&m_vec, HIDDEN),
                    Some(&MessageMix {
                        blocks: blocks.as_view(),
                        probs: probs.slice(k * (NB + 1)..),
                        probs_stride,
                    }),
                    &mut ref_out,
                    Some((&norm_weights[k], &mut ref_norms[k])),
                    EPS,
                    ROWS,
                )?;
            }

            let mut batched_norms = [
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
                stream.alloc_zeros::<bf16>(ROWS * HIDDEN)?,
            ];
            let mut out_scratch = stream.alloc_zeros::<f32>(ROWS * 3 * HIDDEN)?;
            let mut in_place_buf = stream.clone_htod(&h3_host)?;
            let (o0, mut rest) = out_scratch.split_at_mut(ROWS * HIDDEN);
            let (o1, o2) = rest.split_at_mut(ROWS * HIDDEN);
            let mut buffers = if h_shared {
                GateOut3Buffers::Shared {
                    h: h.as_view(),
                    out: [o0, o1, o2],
                }
            } else {
                GateOut3Buffers::InPlace {
                    h_and_out: in_place_buf.as_view_mut(),
                }
            };
            let q_slots = fp8_rows.split_slots_mut(ROWS, HIDDEN, 3)?;
            let mut q_iter = q_slots.into_iter();
            let [n0, n1, n2] = &mut batched_norms;
            let (v0, s0) = q_iter.next().unwrap();
            let (v1, s1) = q_iter.next().unwrap();
            let (v2, s2) = q_iter.next().unwrap();
            let mut slots = [
                GateOut3Slot {
                    down: downs3[0].as_view(),
                    forget: &forgets3[0],
                    gain: &gains3[0],
                    probs: Some(probs.slice(0..)),
                    norm_weight: &norm_weights[0],
                    normed: Some(n0.as_view_mut()),
                    q_values: Some(v0),
                    q_scales: Some(s0),
                },
                GateOut3Slot {
                    down: downs3[1].as_view(),
                    forget: &forgets3[1],
                    gain: &gains3[1],
                    probs: Some(probs.slice(NB + 1..)),
                    norm_weight: &norm_weights[1],
                    normed: Some(n1.as_view_mut()),
                    q_values: Some(v1),
                    q_scales: Some(s1),
                },
                GateOut3Slot {
                    down: downs3[2].as_view(),
                    forget: &forgets3[2],
                    gain: &gains3[2],
                    probs: Some(probs.slice(2 * (NB + 1)..)),
                    norm_weight: &norm_weights[2],
                    normed: Some(n2.as_view_mut()),
                    q_values: Some(v2),
                    q_scales: Some(s2),
                },
            ];
            misc.message_gate_out_rows_3(
                stream,
                &mut slots,
                None,
                &mut buffers,
                (&m_vec, HIDDEN),
                Some(&blocks.as_view()),
                probs_stride,
                Some(QuantFormat::Mxfp8),
                EPS,
                ROWS,
            )?;
            for k in 0..3 {
                assert_bf16_close(
                    &format!("message_gate_out_rows_3 h_shared={h_shared} slot {k}: normed"),
                    &stream.clone_dtoh(&batched_norms[k])?,
                    &stream.clone_dtoh(&ref_norms[k])?,
                    0,
                );
                quantize_reference(
                    stream,
                    &experts,
                    &ref_norms[k],
                    QuantFormat::Mxfp8,
                    &dummy_scale,
                    &mut want_q,
                )?;
                assert_fp8_slot_matches(
                    &format!("message_gate_out_rows_3 h_shared={h_shared} slot {k}"),
                    stream,
                    &fp8_rows,
                    &want_q,
                    &linear_fp8,
                    &dummy_fp8_w,
                    &ref_norms[k],
                    k,
                    ROWS,
                )?;
            }
        }
    }
    Ok(())
}
