//! On-the-fly in-memory quantization simulators (NVFP4 dense, INT8, AbsVQ, Hybrid LDLQ).

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_mxfp4_row, dequant_nvfp4_row, fwht_256_inplace, quantize_mxfp4_slab_to_absvq4d256,
    },
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::sigmoid_f32,
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight},
    },
    dsv41_ldlq::{LayerLdlqFactors, LdlqExpertProj, encode_expert_weight_hybrid_ldlq},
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

pub(super) fn dequant_linear_to_f32(lin: &Dsv41LinearWeight) -> Vec<f32> {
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
    }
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

/// Fast zero-allocation parallel dequantizer converting GPU/CPU-encoded `AbsVQ-8D-256`
/// (`64 B/chunk`) or `AbsVQ-8D-16` (`48 B/chunk`) slabs directly into a full `[n_experts, out_dim,
/// in_dim]` BF16 buffer (writing only `active_list` experts if compacted, leaving inactive experts
/// zeroed, with zero intermediate heap buffers).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-alloc parallel dequantization of AbsVQ-8D-256/8D-16 slabs directly into BF16 expert slots"
)]
pub(super) fn dequant_absvq8d_slab_to_bf16(
    codes: &[u8],
    s_bytes: &[u8],
    is_16: bool,
    n_experts: usize,
    active_list: Option<&[usize]>,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
) -> Vec<u16> {
    let e_elems = out_dim * in_dim;
    let mut bf16_out = vec![0u16; n_experts * e_elems];
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    if ce == 0 || out_dim == 0 || in_dim == 0 {
        return bf16_out;
    }

    let cb_u8: &[u8] = if is_16 { ABSVQ_8D16_CB } else { ABSVQ_8D256_CB };
    let cb_k = cb_u8.len() / 8;
    let mut cb_f32 = vec![[0.0_f32; 8]; cb_k];
    for (i, dst) in cb_f32.iter_mut().enumerate() {
        for j in 0..8 {
            dst[j] = f32::from(cb_u8[i * 8 + j]) * (1.0 / 64.0);
        }
    }

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * if is_16 { 48 } else { 64 };
    let row_scale_elems = in_dim >> group_shift;
    let row_scale_bytes = row_scale_elems * 2;
    let group_lanes = 1usize << (group_shift - 3);

    // Collect disjoint mutable expert slices directly inside `bf16_out` (zero extra 9 GiB copy).
    let mut dst_experts: Vec<(usize, &mut [u16])> = Vec::with_capacity(ce);
    match active_list {
        Some(active) => {
            let mut active_pos = 0usize;
            for (e, slice) in bf16_out.chunks_exact_mut(e_elems).enumerate() {
                if active_pos < active.len() && active[active_pos] == e {
                    dst_experts.push((active_pos, slice));
                    active_pos += 1;
                }
            }
        }
        None => {
            for (e, slice) in bf16_out.chunks_exact_mut(e_elems).enumerate() {
                dst_experts.push((e, slice));
            }
        }
    }

    let dequant_row =
        |row_codes: &[u8], row_scales: &[u8], row_dst: &mut [u16], cb: &[[f32; 8]]| {
            let mut buf = [0.0_f32; 256];
            for ch in 0..n_chunks {
                if is_16 {
                    let ch_q = &row_codes[ch * 48..(ch + 1) * 48];
                    let mut g_lane = 0usize;
                    while g_lane < 32 {
                        let s_idx = (ch * 256 + g_lane * 8) >> group_shift;
                        let sc = f16::from_bits(u16::from_le_bytes([
                            row_scales[s_idx * 2],
                            row_scales[s_idx * 2 + 1],
                        ]))
                        .to_f32();
                        for lane in g_lane..g_lane + group_lanes {
                            let nib_b = ch_q[lane >> 1];
                            let idx = usize::from(if (lane & 1) != 0 {
                                nib_b >> 4
                            } else {
                                nib_b & 0x0f
                            });
                            let sgn = ch_q[16 + lane];
                            let c = &cb[idx];
                            let base = lane * 8;
                            for j in 0..8 {
                                let mag = c[j] * sc;
                                buf[base + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                            }
                        }
                        g_lane += group_lanes;
                    }
                } else {
                    let ch_q = &row_codes[ch * 64..(ch + 1) * 64];
                    let mut g_lane = 0usize;
                    while g_lane < 32 {
                        let s_idx = (ch * 256 + g_lane * 8) >> group_shift;
                        let sc = f16::from_bits(u16::from_le_bytes([
                            row_scales[s_idx * 2],
                            row_scales[s_idx * 2 + 1],
                        ]))
                        .to_f32();
                        for lane in g_lane..g_lane + group_lanes {
                            let idx = usize::from(ch_q[lane * 2]);
                            let sgn = ch_q[lane * 2 + 1];
                            let c = &cb[idx];
                            let base = lane * 8;
                            for j in 0..8 {
                                let mag = c[j] * sc;
                                buf[base + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                            }
                        }
                        g_lane += group_lanes;
                    }
                }
                fwht_256_inplace(&mut buf);
                let dst_ch = &mut row_dst[ch * 256..(ch + 1) * 256];
                for j in 0..256 {
                    dst_ch[j] = bf16::from_f32(buf[j]).to_bits();
                }
            }
        };

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min((ce * out_dim).max(1));

    if ce >= n_threads {
        let chunk_e = ce.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem = dst_experts.as_mut_slice();
            let cb_ref = cb_f32.as_slice();
            while !rem.is_empty() {
                let take = chunk_e.min(rem.len());
                let (chunk, next) = rem.split_at_mut(take);
                rem = next;
                scope.spawn(move || {
                    for &mut (sub_e, ref mut exp_dst) in chunk {
                        for r in 0..out_dim {
                            let gr = sub_e * out_dim + r;
                            dequant_row(
                                &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes],
                                &s_bytes[gr * row_scale_bytes..(gr + 1) * row_scale_bytes],
                                &mut exp_dst[r * in_dim..(r + 1) * in_dim],
                                cb_ref,
                            );
                        }
                    }
                });
            }
        });
    } else {
        let mut dst_rows: Vec<(usize, &mut [u16])> = Vec::with_capacity(ce * out_dim);
        for (sub_e, exp_dst) in dst_experts {
            for (r, row_slice) in exp_dst.chunks_exact_mut(in_dim).enumerate() {
                dst_rows.push((sub_e * out_dim + r, row_slice));
            }
        }
        let chunk_r = dst_rows.len().div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem = dst_rows.as_mut_slice();
            let cb_ref = cb_f32.as_slice();
            while !rem.is_empty() {
                let take = chunk_r.min(rem.len());
                let (chunk, next) = rem.split_at_mut(take);
                rem = next;
                scope.spawn(move || {
                    for &mut (gr, ref mut row_dst) in chunk {
                        dequant_row(
                            &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes],
                            &s_bytes[gr * row_scale_bytes..(gr + 1) * row_scale_bytes],
                            row_dst,
                            cb_ref,
                        );
                    }
                });
            }
        });
    }

    bf16_out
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
    reason = "handles Hybrid LDLQ dispatch, NVFP4/BF16 source conversion, and active-expert compaction"
)]
pub(super) fn encode_expert_slab_absvq_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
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
        let (codes, scales) = encode_expert_weight_hybrid_ldlq(
            w,
            proj,
            target_fmt,
            group_shift,
            layer_factors,
            active_list.as_deref(),
        )?;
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

    let (encoded_codes, encoded_scales) = if let Some(ref active) = active_list {
        let ce = active.len();
        if ce == 0 {
            (Vec::new(), Vec::new())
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
            auto_quant.quantize_nvfp4_slab(
                target_fmt,
                &sub_q,
                &sub_s,
                &sub_g2,
                ce,
                out_dim,
                in_dim,
                group_shift,
            )?
        }
    } else {
        auto_quant.quantize_nvfp4_slab(
            target_fmt,
            nv_q,
            nv_s,
            nv_g2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
        )?
    };

    Ok(EncodedAbsVqSlab {
        codes: encoded_codes,
        scales: encoded_scales,
        active_list,
    })
}

/// Quantizes one routed-expert slab on-the-fly in memory to `target_fmt` (`group_shift`).
///
/// When `active_experts` is `Some(mask)` and strictly fewer than all experts are active, only
/// experts with `mask[e] == true` are quantized to avoid wasted compute on unrouted experts.
#[expect(
    clippy::too_many_lines,
    reason = "handles Nvfp4/Mxfp4/Bf16 source slabs to AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, and Nvfp4 targets with optional Hybrid LDLQ"
)]
pub(super) fn quantize_expert_slab_on_the_fly(
    w: &Dsv41ExpertWeight,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    auto_quant: &AutoAbsVqQuantizer,
    active_experts: Option<&[bool]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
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
        | MoeMatrixFormat::AbsVq8d16 => {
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
            )?;

            let row_code_bytes = match target_fmt {
                MoeMatrixFormat::AbsVq4d256 => (in_dim / 256) * 96,
                MoeMatrixFormat::AbsVq4096 => (in_dim / 256) * 80,
                MoeMatrixFormat::AbsVq8d256 => (in_dim / 256) * 64,
                MoeMatrixFormat::AbsVq8d16 => (in_dim / 256) * 48,
                _ => unreachable!(),
            };
            let row_scale_elems = in_dim >> group_shift;

            // AbsVQ-8D-256 / AbsVQ-8D-16: fast zero-alloc parallel dequant of GPU-encoded bytes
            // directly into BF16 expert slots (no runtime 8D-256/8D-16 SwiGLU kernels yet).
            if matches!(
                target_fmt,
                MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16
            ) {
                let bf16_out = dequant_absvq8d_slab_to_bf16(
                    &encoded_codes,
                    &encoded_scales,
                    target_fmt == MoeMatrixFormat::AbsVq8d16,
                    n_experts,
                    active_list.as_deref(),
                    out_dim,
                    in_dim,
                    group_shift,
                );
                return Ok(Dsv41ExpertWeight::Bf16 {
                    data: bf16_out,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                });
            }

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
            if target_fmt == MoeMatrixFormat::AbsVq4d256 {
                Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            } else {
                Ok(Dsv41ExpertWeight::AbsVq4096 {
                    codes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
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
