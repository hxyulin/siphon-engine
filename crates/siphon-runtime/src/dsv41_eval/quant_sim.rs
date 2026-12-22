//! On-the-fly in-memory quantization simulators (NVFP4 dense, INT8, AbsVQ, Hybrid LDLQ).

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_mxfp4_row, dequant_nvfp4_row, quantize_mxfp4_slab_to_absvq4d256,
    },
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::sigmoid_f32,
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight},
    },
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, OutputGainMode,
        encode_expert_weight_hybrid_ldlq,
    },
    dsv41_ldlq_post::{postprocess_f32_quantized_slab, postprocess_nvfp4_quantized_slab},
    dsv41_pack::AutoAbsVqQuantizer,
    nvfp4_host::{E2M1_LUT, bf16_bits_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32},
};

// ---------------------------------------------------------------------------
// On-the-Fly In-Memory Quantization Simulators (NVFP4 Dense, INT8, AbsVQ)
// ---------------------------------------------------------------------------

#[inline]
fn nearest_e2m1_code(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

pub(crate) fn dequant_linear_to_f32(lin: &Dsv41LinearWeight) -> Vec<f32> {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    match lin {
        Dsv41LinearWeight::Fp32 { data, .. } => data.clone(),
        Dsv41LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
            let s_cols = in_dim.div_ceil(32);
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                let s_row = (r / 32) * s_cols;
                let w_row = &weight[r * in_dim..(r + 1) * in_dim];
                let o_row = &mut out[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    let sc = ue8m0_to_f32(scale[s_row + c / 32]);
                    o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
                }
            }
            out
        }
        Dsv41LinearWeight::Nvfp4 {
            weight, scale, gs2, ..
        } => {
            let w_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                crate::absvq::dequant_nvfp4_row(
                    &weight[r * w_stride..(r + 1) * w_stride],
                    &scale[r * s_stride..(r + 1) * s_stride],
                    *gs2,
                    &mut out[r * in_dim..(r + 1) * in_dim],
                );
            }
            out
        }
    }
}

/// Quantizes any [`Dsv41LinearWeight`] with `in_dim % 16 == 0` into a packed ModelOpt
/// [`Dsv41LinearWeight::Nvfp4`] (`weight: [out_dim, in_dim/2]` U8 nibbles,
/// `scale: [out_dim, in_dim/16]` FP8-E4M3, scalar `gs2: f32`), optionally folding analytical
/// variance-preserving output-gain correction (`g = sqrt(||W||_F^2 / <Q, W>)`) into `gs2`
/// (`0.00 bpw` overhead).
pub fn quantize_linear_to_nvfp4_with_gain(
    lin: &Dsv41LinearWeight,
    variance_preserve: bool,
) -> Result<Dsv41LinearWeight> {
    let mut packed = quantize_linear_to_nvfp4(lin)?;
    if variance_preserve {
        let w = dequant_linear_to_f32(lin);
        let q = dequant_linear_to_f32(&packed);
        let (mut energy_w, mut dot_qw) = (0.0_f64, 0.0_f64);
        for (&wv, &qv) in w.iter().zip(&q) {
            let wf = f64::from(wv);
            energy_w += wf * wf;
            dot_qw += f64::from(qv) * wf;
        }
        if dot_qw > 1e-12
            && energy_w > 1e-12
            && let Dsv41LinearWeight::Nvfp4 { ref mut gs2, .. } = packed
        {
            let g = (energy_w / dot_qw).sqrt().clamp(0.90, 1.15) as f32;
            *gs2 *= g;
        }
    }
    Ok(packed)
}

/// Quantizes any [`Dsv41LinearWeight`] with `in_dim % 16 == 0` into a packed ModelOpt
/// [`Dsv41LinearWeight::Nvfp4`] (`weight: [out_dim, in_dim/2]` U8 nibbles,
/// `scale: [out_dim, in_dim/16]` FP8-E4M3, scalar `gs2: f32`).
pub fn quantize_linear_to_nvfp4(lin: &Dsv41LinearWeight) -> Result<Dsv41LinearWeight> {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    anyhow::ensure!(
        in_dim.is_multiple_of(16),
        "NVFP4 dense linear requires in_dim ({in_dim}) to be a multiple of 16"
    );
    let vals = dequant_linear_to_f32(lin);
    let mut tensor_amax = 0.0_f32;
    for &v in &vals {
        let a = v.abs();
        if a.is_finite() && a > tensor_amax {
            tensor_amax = a;
        }
    }
    let w_stride = in_dim / 2;
    let s_stride = in_dim / 16;
    let mut weight = vec![0u8; out_dim * w_stride];
    let mut scale = vec![0u8; out_dim * s_stride];
    if tensor_amax <= 0.0 {
        return Ok(Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2: 1.0_f32,
            out_dim,
            in_dim,
        });
    }
    let gs2 = (tensor_amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
    let inv_gs2 = 1.0_f32 / gs2;

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_rem = weight.as_mut_slice();
        let mut s_rem = scale.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < out_dim {
            let take = chunk_rows.min(out_dim - r0);
            let src_slice = &vals[r0 * in_dim..(r0 + take) * in_dim];
            let (w_chunk, w_next) = w_rem.split_at_mut(take * w_stride);
            let (s_chunk, s_next) = s_rem.split_at_mut(take * s_stride);
            w_rem = w_next;
            s_rem = s_next;
            r0 += take;
            scope.spawn(move || {
                for r in 0..take {
                    let row = &src_slice[r * in_dim..(r + 1) * in_dim];
                    let w_row = &mut w_chunk[r * w_stride..(r + 1) * w_stride];
                    let s_row = &mut s_chunk[r * s_stride..(r + 1) * s_stride];
                    for (blk, s_dst) in s_row.iter_mut().enumerate().take(s_stride) {
                        let c0 = blk * 16;
                        let block = &row[c0..c0 + 16];
                        let mut amax = 0.0_f32;
                        for &v in block {
                            amax = amax.max(v.abs());
                        }
                        if amax <= 0.0 {
                            *s_dst = 0;
                            continue;
                        }
                        let raw_s = (amax / 6.0_f32) * inv_gs2;
                        let s_byte = f32_to_fp8_e4m3(raw_s);
                        *s_dst = s_byte;
                        let sc = fp8_e4m3_to_f32(s_byte) * gs2;
                        if sc <= 0.0 {
                            continue;
                        }
                        let inv_sc = 1.0_f32 / sc;
                        let byte_base = blk * 8;
                        for p in 0..8 {
                            let lo = nearest_e2m1_code(block[p * 2] * inv_sc);
                            let hi = nearest_e2m1_code(block[p * 2 + 1] * inv_sc);
                            w_row[byte_base + p] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                        }
                    }
                }
            });
        }
    });

    Ok(Dsv41LinearWeight::Nvfp4 {
        weight,
        scale,
        gs2,
        out_dim,
        in_dim,
    })
}

/// Simulates exact ModelOpt **NVFP4 (`E2M1` + block-16 `FP8-E4M3` + per-tensor `f32` `gs2`)**
/// in **`H_256` Hadamard-rotated space** (`fwht256(W)` -> NVFP4 -> `fwht256`), returning the exact
/// unrotated dequantized [`Dsv41LinearWeight::Fp32`].
#[must_use]
pub fn simulate_linear_rht_nvfp4(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(256) {
        return simulate_linear_nvfp4(lin);
    }
    let mut vals = dequant_linear_to_f32(lin);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim);
    let chunk_rows = out_dim.div_ceil(n_threads);
    // 1. Forward H_256 FWHT on every row
    std::thread::scope(|scope| {
        let mut rem = vals.as_mut_slice();
        while !rem.is_empty() {
            let take = chunk_rows.min(rem.len() / in_dim);
            let (chunk, next) = rem.split_at_mut(take * in_dim);
            rem = next;
            scope.spawn(move || {
                for r in 0..take {
                    let row = &mut chunk[r * in_dim..(r + 1) * in_dim];
                    for blk in row.as_chunks_mut::<256>().0 {
                        crate::absvq::fwht_256_inplace(blk);
                    }
                }
            });
        }
    });
    // 2. Exact NVFP4 quant/dequant in rotated space
    let rot_lin = Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    };
    let mut sim = simulate_linear_nvfp4(&rot_lin);
    // 3. Inverse H_256 FWHT (orthogonal symmetric: H_256^-1 = H_256)
    if let Dsv41LinearWeight::Fp32 { ref mut data, .. } = sim {
        std::thread::scope(|scope| {
            let mut rem = data.as_mut_slice();
            while !rem.is_empty() {
                let take = chunk_rows.min(rem.len() / in_dim);
                let (chunk, next) = rem.split_at_mut(take * in_dim);
                rem = next;
                scope.spawn(move || {
                    for r in 0..take {
                        let row = &mut chunk[r * in_dim..(r + 1) * in_dim];
                        for blk in row.as_chunks_mut::<256>().0 {
                            crate::absvq::fwht_256_inplace(blk);
                        }
                    }
                });
            }
        });
    }
    sim
}

/// Simulates exact ModelOpt **NVFP4 (`E2M1` + block-16 `FP8-E4M3` + per-tensor `f32` `gs2`)**
/// quantization on any [`Dsv41LinearWeight`] (e.g. dense `wq_b`, `wo_a`, `wo_b`, `shared_experts`),
/// returning the exact dequantized [`Dsv41LinearWeight::Fp32`] with zero extra BF16 rounding.
#[must_use]
pub fn simulate_linear_nvfp4(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    let mut vals = dequant_linear_to_f32(lin);
    let mut tensor_amax = 0.0_f32;
    for &v in &vals {
        let a = v.abs();
        if a.is_finite() && a > tensor_amax {
            tensor_amax = a;
        }
    }
    if tensor_amax <= 0.0 {
        return Dsv41LinearWeight::Fp32 {
            data: vals,
            out_dim,
            in_dim,
        };
    }
    let gs2 = (tensor_amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
    let inv_gs2 = 1.0_f32 / gs2;

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut rem = vals.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < out_dim {
            let take = chunk_rows.min(out_dim - r0);
            let (chunk, next) = rem.split_at_mut(take * in_dim);
            rem = next;
            r0 += take;
            scope.spawn(move || {
                for r in 0..take {
                    let row = &mut chunk[r * in_dim..(r + 1) * in_dim];
                    let mut c = 0usize;
                    while c < in_dim {
                        let c1 = (c + 16).min(in_dim);
                        let mut amax = 0.0_f32;
                        for &v in &row[c..c1] {
                            amax = amax.max(v.abs());
                        }
                        if amax <= 0.0 {
                            c = c1;
                            continue;
                        }
                        let raw_s = (amax / 6.0_f32) * inv_gs2;
                        let s_byte = f32_to_fp8_e4m3(raw_s);
                        let sc = fp8_e4m3_to_f32(s_byte) * gs2;
                        if sc <= 0.0 {
                            for v in &mut row[c..c1] {
                                *v = 0.0;
                            }
                        } else {
                            let inv_sc = 1.0_f32 / sc;
                            for v in &mut row[c..c1] {
                                let code = nearest_e2m1_code(*v * inv_sc);
                                *v = E2M1_LUT[usize::from(code)] * sc;
                            }
                        }
                        c = c1;
                    }
                }
            });
        }
    });

    Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    }
}

/// Simulates exact **`T16K8`** (`4.0625 bpw`, `H_256` FWHT + `S=10` INT8 trellis `K=8`,
/// `128 B codes + 2 B f16 scale` per `256` weights, `~22.5 dB` SQNR — `+3.5 dB` cleaner than
/// NVFP4 while `0.44 bpw` smaller!) quantization on any [`Dsv41LinearWeight`] (e.g. dense
/// `wq_b`, `wo_a`, `wo_b`, `shared_experts`), returning exact dequantized `Dsv41LinearWeight::Fp32`.
///
/// Uses Laminar's canonical GPU `laminar_ldlq_chunk_t16_k8` on CUDA (`~15 ms`/matrix) with
/// parallel multi-core CPU `encode_row_t16(8, ...)` fallback on macOS/CPU hosts.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "handles parallel FWHT + GPU T16K8 encode (or parallel CPU fallback) + parallel T16K8 decode"
)]
pub fn simulate_linear_t16k8(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    if out_dim == 0 || in_dim == 0 {
        return Dsv41LinearWeight::Fp32 {
            data: Vec::new(),
            out_dim,
            in_dim,
        };
    }
    let vals = dequant_linear_to_f32(lin);
    let padded_in = in_dim.next_multiple_of(256);
    let n_chunks = padded_in / 256;
    let row_code_bytes = n_chunks * 128;

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim);
    let chunk_rows = out_dim.div_ceil(n_threads);

    // Try fast GPU `laminar_ldlq_chunk_t16_k8` on CUDA (`~0.1s/layer` vs CPU), else parallel CPU.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let gpu_encoded: Option<(Vec<u8>, Vec<u8>)> = {
        let mut w_rot = vec![0.0_f32; out_dim * padded_in];
        std::thread::scope(|scope| {
            let mut rem = w_rot.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < out_dim {
                let take = chunk_rows.min(out_dim - r0);
                let (part, next) = rem.split_at_mut(take * padded_in);
                rem = next;
                let start = r0;
                r0 += take;
                let vals_ref = &vals;
                scope.spawn(move || {
                    for lr in 0..take {
                        let gr = start + lr;
                        let dst = &mut part[lr * padded_in..(lr + 1) * padded_in];
                        dst[..in_dim].copy_from_slice(&vals_ref[gr * in_dim..(gr + 1) * in_dim]);
                        for ch in 0..n_chunks {
                            let blk: &mut [f32; 256] = (&mut dst[ch * 256..(ch + 1) * 256])
                                .try_into()
                                .expect("256-elem chunk");
                            crate::absvq::fwht_256_inplace(blk);
                        }
                    }
                });
            }
        });
        crate::dsv41_ldlq_gpu::gpu_encode_f32_rot_rows_t16k8(&w_rot, out_dim, padded_in).ok()
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let gpu_encoded: Option<(Vec<u8>, Vec<u8>)> = None;

    let mut out = vec![0.0_f32; out_dim * in_dim];
    if let Some((codes, scales)) = gpu_encoded {
        std::thread::scope(|scope| {
            let mut rem = out.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < out_dim {
                let take = chunk_rows.min(out_dim - r0);
                let (part, next) = rem.split_at_mut(take * in_dim);
                rem = next;
                let start = r0;
                r0 += take;
                let codes_ref = &codes;
                let scales_ref = &scales;
                scope.spawn(move || {
                    let mut s_f16 = vec![f16::ZERO; n_chunks];
                    for lr in 0..take {
                        let gr = start + lr;
                        let c_row = &codes_ref[gr * row_code_bytes..(gr + 1) * row_code_bytes];
                        let s_row = &scales_ref[gr * n_chunks * 2..(gr + 1) * n_chunks * 2];
                        for (dst_s, pair) in s_f16.iter_mut().zip(s_row.as_chunks::<2>().0) {
                            *dst_s = f16::from_le_bytes(*pair);
                        }
                        let deq = crate::t16::dequant_t16_row(c_row, &s_f16, 8, 8);
                        part[lr * in_dim..(lr + 1) * in_dim].copy_from_slice(&deq[..in_dim]);
                    }
                });
            }
        });
    } else {
        std::thread::scope(|scope| {
            let mut rem = out.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < out_dim {
                let take = chunk_rows.min(out_dim - r0);
                let (part, next) = rem.split_at_mut(take * in_dim);
                rem = next;
                let start = r0;
                r0 += take;
                let vals_ref = &vals;
                scope.spawn(move || {
                    let mut padded = vec![0.0_f32; padded_in];
                    let mut codes_row = vec![0u8; row_code_bytes];
                    let mut scales_row = vec![f16::ZERO; n_chunks];
                    for lr in 0..take {
                        let gr = start + lr;
                        padded[..in_dim].copy_from_slice(&vals_ref[gr * in_dim..(gr + 1) * in_dim]);
                        padded[in_dim..].fill(0.0);
                        crate::t16::encode_row_t16(8, &padded, 8, &mut codes_row, &mut scales_row);
                        let deq = crate::t16::dequant_t16_row(&codes_row, &scales_row, 8, 8);
                        part[lr * in_dim..(lr + 1) * in_dim].copy_from_slice(&deq[..in_dim]);
                    }
                });
            }
        });
    }

    Dsv41LinearWeight::Fp32 {
        data: out,
        out_dim,
        in_dim,
    }
}

/// Simulates exact `T16K8` (`4.0625 bpw`) with optional analytical variance-preserving output-gain
/// correction (`g = sqrt(||W||_F^2 / <Q, W>)`).
#[must_use]
pub fn simulate_linear_t16k8_with_gain(
    lin: &Dsv41LinearWeight,
    variance_preserve: bool,
) -> Dsv41LinearWeight {
    let mut sim = simulate_linear_t16k8(lin);
    if variance_preserve && let Dsv41LinearWeight::Fp32 { ref mut data, .. } = sim {
        let w = dequant_linear_to_f32(lin);
        let (mut energy_w, mut dot_qw) = (0.0_f64, 0.0_f64);
        for (&wv, &qv) in w.iter().zip(data.iter()) {
            let wf = f64::from(wv);
            energy_w += wf * wf;
            dot_qw += f64::from(qv) * wf;
        }
        if dot_qw > 1e-12 && energy_w > 1e-12 {
            let g = (energy_w / dot_qw).sqrt().clamp(0.90, 1.15) as f32;
            for v in data.iter_mut() {
                *v *= g;
            }
        }
    }
    sim
}

/// Simulates exact symmetric per-row **INT8** quantization on a [`Dsv41LinearWeight`]
/// (e.g. DSpark `markov_head.{embed,head}`), returning exact dequantized `Dsv41LinearWeight::Fp32`.
#[must_use]
pub fn simulate_linear_int8_per_row(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    let mut vals = dequant_linear_to_f32(lin);
    for r in 0..out_dim {
        let row = &mut vals[r * in_dim..(r + 1) * in_dim];
        let amax = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        if amax <= 0.0 {
            continue;
        }
        let sc = (amax / 127.0_f32).max(1e-12_f32);
        let inv_sc = 1.0_f32 / sc;
        for v in row.iter_mut() {
            let q = (*v * inv_sc).round().clamp(-127.0_f32, 127.0_f32);
            *v = q * sc;
        }
    }
    Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    }
}

/// Converts a single BF16/FP32 expert slab into contiguous ModelOpt NVFP4 so it can share the
/// exact GPU/CPU AbsVQ encoders.
pub(super) fn encode_bf16_experts_to_nvfp4(
    data: &[u16],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let packed_k = in_dim / 2;
    let s_cols = in_dim / 16;
    let mut weight = vec![0u8; num_experts * out_dim * packed_k];
    let mut weight_scale = vec![0u8; num_experts * out_dim * s_cols];
    let mut gs2 = vec![1.0_f32; num_experts];

    for (e, gs2_slot) in gs2.iter_mut().enumerate().take(num_experts) {
        let e_base = e * out_dim * in_dim;
        let e_slice = &data[e_base..e_base + out_dim * in_dim];
        let mut amax = 0.0_f32;
        for &b in e_slice {
            amax = amax.max(bf16_bits_to_f32(b).abs());
        }
        let g = (amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
        *gs2_slot = g;
        let inv_g = 1.0_f32 / g;

        for r in 0..out_dim {
            let gr = e * out_dim + r;
            let row = &data[gr * in_dim..(gr + 1) * in_dim];
            let q_dst = &mut weight[gr * packed_k..(gr + 1) * packed_k];
            let s_dst = &mut weight_scale[gr * s_cols..(gr + 1) * s_cols];
            for b in 0..s_cols {
                let mut b_amax = 0.0_f32;
                for j in 0..16 {
                    b_amax = b_amax.max(bf16_bits_to_f32(row[b * 16 + j]).abs());
                }
                let s_byte = if b_amax <= 0.0 {
                    0u8
                } else {
                    f32_to_fp8_e4m3((b_amax / 6.0_f32) * inv_g)
                };
                s_dst[b] = s_byte;
                let sc = fp8_e4m3_to_f32(s_byte) * g;
                let inv_sc = if sc > 0.0 { 1.0_f32 / sc } else { 0.0_f32 };
                for j in 0..8 {
                    let lo = nearest_e2m1_code(bf16_bits_to_f32(row[b * 16 + j * 2]) * inv_sc);
                    let hi = nearest_e2m1_code(bf16_bits_to_f32(row[b * 16 + j * 2 + 1]) * inv_sc);
                    q_dst[b * 8 + j] = lo | (hi << 4);
                }
            }
        }
    }
    (weight, weight_scale, gs2)
}

/// Dequantizes a single row `(expert_idx, row_in_expert)` of a [`Dsv41ExpertWeight`] into `out`.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches BF16, NVFP4, MXFP4, and all 4 AbsVQ expert formats"
)]
pub(super) fn dequant_expert_row_to_f32(
    w: &Dsv41ExpertWeight,
    expert_idx: usize,
    r: usize,
    out: &mut [f32],
) {
    let in_dim = w.in_dim();
    let out_dim = w.out_dim();
    let gr = expert_idx * out_dim + r;
    match w {
        Dsv41ExpertWeight::Bf16 { data, .. } => {
            let src = &data[gr * in_dim..(gr + 1) * in_dim];
            for (d, &b) in out.iter_mut().zip(src) {
                *d = bf16_bits_to_f32(b);
            }
        }
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => {
            let q_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            dequant_nvfp4_row(
                &weight[gr * q_stride..(gr + 1) * q_stride],
                &weight_scale[gr * s_stride..(gr + 1) * s_stride],
                weight_scale_2[expert_idx],
                out,
            );
        }
        Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => {
            let q_stride = in_dim / 2;
            let s_stride = in_dim / 32;
            dequant_mxfp4_row(
                &weight[gr * q_stride..(gr + 1) * q_stride],
                &scale[gr * s_stride..(gr + 1) * s_stride],
                out,
            );
        }
        Dsv41ExpertWeight::AbsVq4d256 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 96;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq4d256(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_4D256_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::AbsVq4096 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 80;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq4096(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_4096_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::AbsVq8d256 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 64;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let u16_codes: Vec<u16> = codes[gr * q_stride..(gr + 1) * q_stride]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let deq = crate::absvq::dequant_row_absvq256(
                &u16_codes,
                &s_f16,
                ABSVQ_8D256_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::AbsVq8d16 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * 48;
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::absvq::dequant_row_absvq8d16(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                ABSVQ_8D16_CB,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::QtipV2K3 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K4 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K5 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K6 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::QtipV2K7 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let k_bits = match w {
                Dsv41ExpertWeight::QtipV2K3 { .. } => 3u32,
                Dsv41ExpertWeight::QtipV2K4 { .. } => 4u32,
                Dsv41ExpertWeight::QtipV2K5 { .. } => 5u32,
                Dsv41ExpertWeight::QtipV2K6 { .. } => 6u32,
                Dsv41ExpertWeight::QtipV2K7 { .. } => 7u32,
                _ => unreachable!(),
            };
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * crate::qtip::qtip_v2_chunk_bytes(k_bits);
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::qtip::dequant_qtip_v2_row(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                k_bits,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let k_bits = match w {
                Dsv41ExpertWeight::T16K2 { .. } => 2u32,
                Dsv41ExpertWeight::T16K3 { .. } => 3u32,
                Dsv41ExpertWeight::T16K4 { .. } => 4u32,
                Dsv41ExpertWeight::T16K5 { .. } => 5u32,
                Dsv41ExpertWeight::T16K6 { .. } => 6u32,
                Dsv41ExpertWeight::T16K7 { .. } => 7u32,
                Dsv41ExpertWeight::T16K8 { .. } => 8u32,
                _ => unreachable!(),
            };
            let n_chunks = in_dim / 256;
            let q_stride = n_chunks * crate::t16::t16_chunk_bytes(k_bits);
            let s_stride = in_dim >> *group_shift;
            let s_f16: Vec<f16> = scales[gr * s_stride..(gr + 1) * s_stride]
                .iter()
                .map(|&b| f16::from_bits(b))
                .collect();
            let deq = crate::t16::dequant_t16_row(
                &codes[gr * q_stride..(gr + 1) * q_stride],
                &s_f16,
                k_bits,
                *group_shift,
            );
            out.copy_from_slice(&deq);
        }
    }
}

/// Compact encoded AbsVQ slab returned by [`encode_expert_slab_absvq_on_the_fly`].
pub(super) struct EncodedAbsVqSlab {
    pub(super) codes: Vec<u8>,
    pub(super) scales: Vec<u8>,
    pub(super) active_list: Option<Vec<usize>>,
}

/// Encodes `w` into compact AbsVQ (`AbsVq4d256`, `AbsVq4096`, `AbsVq8d256`, or `AbsVq8d16`)
/// bytes using Hybrid Hessian LDLQ when `ldlq_ctx` is `Some` or `auto_quant` (GPU on
/// Linux/Windows, CPU fallback otherwise) when `ldlq_ctx` is `None`, compacting to
/// `active_experts` when strictly fewer than `n_experts`.
#[expect(
    clippy::too_many_lines,
    reason = "handles Hybrid LDLQ dispatch, NVFP4/BF16 source conversion, active-expert compaction, and optional scale refit / output-gain correction"
)]
pub(super) fn encode_expert_slab_absvq_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<EncodedAbsVqSlab> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    ensure!(
        in_dim.is_multiple_of(256),
        "in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
    );

    let active_list: Option<Vec<usize>> = active_experts.and_then(|mask| {
        let list: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(e, &on)| on.then_some(e))
            .collect();
        (list.len() < n_experts).then_some(list)
    });

    if let Some((proj, layer_factors)) = ldlq_ctx {
        let (codes, mut scales) = if let Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } = w
        {
            let want_refit = ldlq_cfg.joint_scale_refit
                && matches!(proj, LdlqExpertProj::W1 | LdlqExpertProj::W3);
            let gpu_gain = if want_refit {
                OutputGainMode::Off
            } else {
                ldlq_cfg.output_gain
            };
            let (c, mut s, gain_applied_on_gpu) = auto_quant
                .quantize_nvfp4_slab_hybrid_ldlq_with_gain(
                    target_fmt,
                    proj,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                    layer_factors,
                    active_list.as_deref(),
                    gpu_gain,
                )?;
            if want_refit || (ldlq_cfg.output_gain != OutputGainMode::Off && !gain_applied_on_gpu) {
                postprocess_nvfp4_quantized_slab(
                    target_fmt,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                    &c,
                    &mut s,
                    active_list.as_deref(),
                    Some((proj, layer_factors)),
                    ldlq_cfg,
                )?;
            }
            (c, s)
        } else {
            let (c, mut s) = encode_expert_weight_hybrid_ldlq(
                w,
                proj,
                target_fmt,
                group_shift,
                layer_factors,
                active_list.as_deref(),
            )?;
            if ldlq_cfg.joint_scale_refit || ldlq_cfg.output_gain != OutputGainMode::Off {
                let ce = active_list.as_ref().map_or(n_experts, Vec::len);
                let mut f32_rows = vec![0.0_f32; ce * out_dim * in_dim];
                for comp_e in 0..ce {
                    let src_e = active_list.as_ref().map_or(comp_e, |al| al[comp_e]);
                    for r in 0..out_dim {
                        let dst = &mut f32_rows
                            [(comp_e * out_dim + r) * in_dim..(comp_e * out_dim + r + 1) * in_dim];
                        dequant_expert_row_to_f32(w, src_e, r, dst);
                    }
                }
                postprocess_f32_quantized_slab(
                    target_fmt,
                    &f32_rows,
                    ce,
                    out_dim,
                    in_dim,
                    group_shift,
                    &c,
                    &mut s,
                    active_list.as_deref(),
                    Some((proj, layer_factors)),
                    ldlq_cfg,
                )?;
            }
            (c, s)
        };
        let _ = &mut scales;
        return Ok(EncodedAbsVqSlab {
            codes,
            scales,
            active_list,
        });
    }

    // Convert source slab to NVFP4 view (zero-copy when already NVFP4!).
    let owned_nvfp4;
    let (nv_q, nv_s, nv_g2): (&[u8], &[u8], &[f32]) = match w {
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => (
            weight.as_slice(),
            weight_scale.as_slice(),
            weight_scale_2.as_slice(),
        ),
        Dsv41ExpertWeight::Bf16 { data, .. } => {
            owned_nvfp4 = encode_bf16_experts_to_nvfp4(data, n_experts, out_dim, in_dim);
            (&owned_nvfp4.0, &owned_nvfp4.1, &owned_nvfp4.2)
        }
        other => {
            let mut bf16_all = vec![0u16; n_experts * out_dim * in_dim];
            let mut frow = vec![0.0_f32; in_dim];
            for e in 0..n_experts {
                for r in 0..out_dim {
                    dequant_expert_row_to_f32(other, e, r, &mut frow);
                    let gr = e * out_dim + r;
                    for (dst, &v) in bf16_all[gr * in_dim..(gr + 1) * in_dim]
                        .iter_mut()
                        .zip(&frow)
                    {
                        *dst = bf16::from_f32(v).to_bits();
                    }
                }
            }
            owned_nvfp4 = encode_bf16_experts_to_nvfp4(&bf16_all, n_experts, out_dim, in_dim);
            (&owned_nvfp4.0, &owned_nvfp4.1, &owned_nvfp4.2)
        }
    };

    let (encoded_codes, mut encoded_scales, gain_applied_on_gpu) =
        if let Some(ref active) = active_list {
            let ce = active.len();
            if ce == 0 {
                (Vec::new(), Vec::new(), true)
            } else {
                let q_exp = out_dim * (in_dim / 2);
                let s_exp = out_dim * (in_dim / 16);
                let mut sub_q = vec![0u8; ce * q_exp];
                let mut sub_s = vec![0u8; ce * s_exp];
                let mut sub_g2 = vec![1.0_f32; ce];
                for (i, &e) in active.iter().enumerate() {
                    sub_q[i * q_exp..(i + 1) * q_exp]
                        .copy_from_slice(&nv_q[e * q_exp..(e + 1) * q_exp]);
                    sub_s[i * s_exp..(i + 1) * s_exp]
                        .copy_from_slice(&nv_s[e * s_exp..(e + 1) * s_exp]);
                    sub_g2[i] = nv_g2[e];
                }
                auto_quant.quantize_nvfp4_slab_with_gain(
                    target_fmt,
                    &sub_q,
                    &sub_s,
                    &sub_g2,
                    ce,
                    out_dim,
                    in_dim,
                    group_shift,
                    ldlq_cfg.output_gain,
                )?
            }
        } else {
            auto_quant.quantize_nvfp4_slab_with_gain(
                target_fmt,
                nv_q,
                nv_s,
                nv_g2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                ldlq_cfg.output_gain,
            )?
        };

    if ldlq_cfg.output_gain != OutputGainMode::Off && !gain_applied_on_gpu {
        postprocess_nvfp4_quantized_slab(
            target_fmt,
            nv_q,
            nv_s,
            nv_g2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            &encoded_codes,
            &mut encoded_scales,
            active_list.as_deref(),
            None,
            ldlq_cfg,
        )?;
    }

    Ok(EncodedAbsVqSlab {
        codes: encoded_codes,
        scales: encoded_scales,
        active_list,
    })
}

/// Quantizes one routed-expert slab on-the-fly in memory to `target_fmt` (`group_shift`) with
/// default post-processing (`OutputGainMode::Off`, `joint_scale_refit = false`).
pub(super) fn quantize_expert_slab_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
) -> Result<Dsv41ExpertWeight> {
    quantize_expert_slab_on_the_fly_with_cfg(
        w,
        target_fmt,
        group_shift,
        auto_quant,
        active_experts,
        ldlq_ctx,
        &Dsv41LdlqConfig::default(),
    )
}

/// Quantizes one routed-expert slab on-the-fly in memory to `target_fmt` (`group_shift`),
/// honoring `ldlq_cfg` (`output_gain`, `joint_scale_refit`) on both LDLQ and data-free paths.
#[expect(
    clippy::too_many_lines,
    reason = "handles Nvfp4/Mxfp4/Bf16 source slabs to AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, QtipV2K3..=K7, and Nvfp4 targets with optional Hybrid LDLQ"
)]
pub(super) fn quantize_expert_slab_on_the_fly_with_cfg(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<Dsv41ExpertWeight> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();

    // Fast path: already in the exact requested format (when not applying LDLQ).
    if ldlq_ctx.is_none() {
        match (w, target_fmt) {
            (Dsv41ExpertWeight::Nvfp4 { .. }, MoeMatrixFormat::Nvfp4)
            | (Dsv41ExpertWeight::Mxfp4 { .. }, MoeMatrixFormat::Mxfp4) => return Ok(w.clone()),
            (
                Dsv41ExpertWeight::AbsVq4d256 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq4d256,
            )
            | (
                Dsv41ExpertWeight::AbsVq4096 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq4096,
            )
            | (
                Dsv41ExpertWeight::AbsVq8d256 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq8d256,
            )
            | (
                Dsv41ExpertWeight::AbsVq8d16 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::AbsVq8d16,
            )
            | (
                Dsv41ExpertWeight::QtipV2K3 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::QtipV2K3,
            )
            | (
                Dsv41ExpertWeight::QtipV2K4 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::QtipV2K4,
            )
            | (
                Dsv41ExpertWeight::QtipV2K5 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::QtipV2K5,
            )
            | (
                Dsv41ExpertWeight::QtipV2K6 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::QtipV2K6,
            )
            | (
                Dsv41ExpertWeight::QtipV2K7 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::QtipV2K7,
            )
            | (
                Dsv41ExpertWeight::T16K2 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K2,
            )
            | (
                Dsv41ExpertWeight::T16K3 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K3,
            )
            | (
                Dsv41ExpertWeight::T16K4 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K4,
            )
            | (
                Dsv41ExpertWeight::T16K5 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K5,
            )
            | (
                Dsv41ExpertWeight::T16K6 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K6,
            )
            | (
                Dsv41ExpertWeight::T16K7 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K7,
            )
            | (
                Dsv41ExpertWeight::T16K8 {
                    group_shift: gs, ..
                },
                MoeMatrixFormat::T16K8,
            ) if *gs == group_shift => return Ok(w.clone()),
            _ => {}
        }
    }

    match target_fmt {
        MoeMatrixFormat::Nvfp4 => {
            if let Dsv41ExpertWeight::Bf16 { data, .. } = w {
                let (weight, weight_scale, weight_scale_2) =
                    encode_bf16_experts_to_nvfp4(data, n_experts, out_dim, in_dim);
                Ok(Dsv41ExpertWeight::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                })
            } else {
                let mut bf16_all = vec![0u16; n_experts * out_dim * in_dim];
                let mut frow = vec![0.0_f32; in_dim];
                for e in 0..n_experts {
                    for r in 0..out_dim {
                        dequant_expert_row_to_f32(w, e, r, &mut frow);
                        let gr = e * out_dim + r;
                        for (dst, &v) in bf16_all[gr * in_dim..(gr + 1) * in_dim]
                            .iter_mut()
                            .zip(&frow)
                        {
                            *dst = bf16::from_f32(v).to_bits();
                        }
                    }
                }
                let (weight, weight_scale, weight_scale_2) =
                    encode_bf16_experts_to_nvfp4(&bf16_all, n_experts, out_dim, in_dim);
                Ok(Dsv41ExpertWeight::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                })
            }
        }
        MoeMatrixFormat::AbsVq4d256
        | MoeMatrixFormat::AbsVq4096
        | MoeMatrixFormat::AbsVq8d256
        | MoeMatrixFormat::AbsVq8d16
        | MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
            ensure!(
                in_dim.is_multiple_of(256),
                "in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
            );
            // Fast MXFP4 -> AbsVq4d256 path (e.g. DSpark / DFly-2) when not using LDLQ.
            if ldlq_ctx.is_none()
                && let Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } = w
                && target_fmt == MoeMatrixFormat::AbsVq4d256
            {
                let (codes, s_bytes) = quantize_mxfp4_slab_to_absvq4d256(
                    weight,
                    scale,
                    n_experts * out_dim,
                    in_dim,
                    group_shift,
                );
                let scales: Vec<u16> = s_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                return Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                });
            }

            let EncodedAbsVqSlab {
                codes: encoded_codes,
                scales: encoded_scales,
                active_list,
            } = encode_expert_slab_absvq_on_the_fly(
                w,
                target_fmt,
                group_shift,
                auto_quant,
                active_experts,
                ldlq_ctx,
                ldlq_cfg,
            )?;

            let row_code_bytes = (in_dim / 256)
                * target_fmt
                    .rotated_chunk_bytes()
                    .expect("AbsVQ/QTIP format has chunk bytes");
            let row_scale_elems = in_dim >> group_shift;

            let (codes, s_bytes) = if let Some(ref active) = active_list {
                let mut codes_full = vec![0u8; n_experts * out_dim * row_code_bytes];
                let mut scales_full = vec![0u8; n_experts * out_dim * row_scale_elems * 2];
                let code_exp = out_dim * row_code_bytes;
                let out_scale_exp = out_dim * row_scale_elems * 2;
                for (i, &e) in active.iter().enumerate() {
                    codes_full[e * code_exp..(e + 1) * code_exp]
                        .copy_from_slice(&encoded_codes[i * code_exp..(i + 1) * code_exp]);
                    scales_full[e * out_scale_exp..(e + 1) * out_scale_exp].copy_from_slice(
                        &encoded_scales[i * out_scale_exp..(i + 1) * out_scale_exp],
                    );
                }
                (codes_full, scales_full)
            } else {
                (encoded_codes, encoded_scales)
            };

            let scales: Vec<u16> = s_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            match target_fmt {
                MoeMatrixFormat::AbsVq4d256 => Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::AbsVq4096 => Ok(Dsv41ExpertWeight::AbsVq4096 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::AbsVq8d256 => Ok(Dsv41ExpertWeight::AbsVq8d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::AbsVq8d16 => Ok(Dsv41ExpertWeight::AbsVq8d16 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::QtipV2K3 => Ok(Dsv41ExpertWeight::QtipV2K3 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::QtipV2K4 => Ok(Dsv41ExpertWeight::QtipV2K4 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::QtipV2K5 => Ok(Dsv41ExpertWeight::QtipV2K5 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::QtipV2K6 => Ok(Dsv41ExpertWeight::QtipV2K6 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::QtipV2K7 => Ok(Dsv41ExpertWeight::QtipV2K7 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K2 => Ok(Dsv41ExpertWeight::T16K2 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K3 => Ok(Dsv41ExpertWeight::T16K3 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K4 => Ok(Dsv41ExpertWeight::T16K4 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K5 => Ok(Dsv41ExpertWeight::T16K5 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K6 => Ok(Dsv41ExpertWeight::T16K6 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K7 => Ok(Dsv41ExpertWeight::T16K7 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                MoeMatrixFormat::T16K8 => Ok(Dsv41ExpertWeight::T16K8 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                }),
                _ => unreachable!(),
            }
        }
        MoeMatrixFormat::Mxfp4 => bail!("on-the-fly quantization to MXFP4 is not supported"),
    }
}

/// Computes which routed experts in `lw.ffn` are selected by at least one token in `x_ffn`
/// (`[seq_len * hidden_size]`).
pub(super) fn detect_active_experts(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    x_ffn: &[f32],
    seq_len: usize,
) -> Vec<bool> {
    let d = cfg.hidden_size;
    let n_exp = lw.ffn.gate_weight.out_dim();
    let (_, topk) = cfg.moe_counts_for_layer(lw.layer_id);
    let top_n = topk.min(n_exp);
    let mut active = vec![false; n_exp];
    let mut scores = vec![0.0_f32; n_exp];
    let inv_t = 1.0 / cfg.gate_temp.max(1e-6);

    for t in 0..seq_len {
        let xt = &x_ffn[t * d..(t + 1) * d];
        lw.ffn.gate_weight.matvec(xt, &mut scores);
        for s in &mut scores {
            *s *= inv_t;
        }
        match cfg.scoring_func {
            Dsv41ScoringFunc::SqrtSoftplus => {
                for s in &mut scores {
                    let sp = if *s > 20.0 {
                        *s
                    } else if *s < -20.0 {
                        s.exp()
                    } else {
                        s.exp().ln_1p()
                    };
                    *s = sp.sqrt();
                }
            }
            Dsv41ScoringFunc::Sigmoid => {
                for s in &mut scores {
                    *s = sigmoid_f32(*s);
                }
            }
            Dsv41ScoringFunc::Softmax => {
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for s in &mut scores {
                    *s /= sum;
                }
            }
        }
        let mut sel: Vec<(usize, f32)> = scores
            .iter()
            .zip(&lw.ffn.gate_bias)
            .enumerate()
            .map(|(i, (&s, &b))| (i, s + b))
            .collect();
        sel.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(exp_id, _) in &sel[..top_n] {
            active[exp_id] = true;
        }
    }
    active
}
