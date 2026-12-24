//! On-the-fly in-memory quantization simulators (NVFP4 dense, INT8, AbsVQ, Hybrid LDLQ).

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};

use crate::{
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, OutputGainMode,
        encode_expert_weight_hybrid_ldlq,
    },
    dsv41_ldlq_post::{postprocess_f32_quantized_slab, postprocess_nvfp4_quantized_slab},
    dsv41_pack::{AutoAbsVqQuantizer, build_quant_expert_weight, expert_weight_format_and_gs},
};
use siphon_runtime::{
    absvq::{MoeMatrixFormat, quantize_mxfp4_slab_to_absvq4d256},
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::sigmoid_f32,
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight},
    },
    nvfp4_host::{E2M1_LUT, bf16_bits_to_f32, fp8_e4m3_to_f32},
};

pub(super) use crate::dsv41_ldlq::dequant_expert_weight_row as dequant_expert_row_to_f32;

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

pub use siphon_runtime::dsv41::weights::{dequant_linear_to_f32, quantize_linear_to_nvfp4};

fn par_rows_mut<F>(buf: &mut [f32], n_rows: usize, stride: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if n_rows == 0 || stride == 0 {
        return;
    }
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let chunk_rows = n_rows.div_ceil(n_threads);
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (ti, chunk) in buf.chunks_mut(chunk_rows * stride).enumerate() {
            let start = ti * chunk_rows;
            scope.spawn(move || f_ref(start, chunk));
        }
    });
}

/// Simulates exact ModelOpt **NVFP4 (`E2M1` + block-16 `FP8-E4M3` + per-tensor `f32` `gs2`)**
/// quantization on any [`Dsv41LinearWeight`] (e.g. dense `wq_b`, `wo_a`, `wo_b`, `shared_experts`),
/// returning the exact dequantized [`Dsv41LinearWeight::Fp32`] with zero extra BF16 rounding.
#[must_use]
pub fn simulate_linear_nvfp4(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let (out_dim, in_dim) = (lin.out_dim(), lin.in_dim());
    let mut vals = dequant_linear_to_f32(lin);
    let tensor_amax = vals
        .iter()
        .copied()
        .map(f32::abs)
        .filter(|a| a.is_finite())
        .fold(0.0_f32, f32::max);
    if tensor_amax <= 0.0 {
        return Dsv41LinearWeight::Fp32 {
            data: vals,
            out_dim,
            in_dim,
        };
    }
    let gs2 = (tensor_amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
    let inv_gs2 = 1.0_f32 / gs2;
    par_rows_mut(&mut vals, out_dim, in_dim, |_, chunk| {
        for row in chunk.chunks_exact_mut(in_dim) {
            for blk in row.chunks_mut(16) {
                let amax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                if amax <= 0.0 {
                    continue;
                }
                let sc = fp8_e4m3_to_f32(f32_to_fp8_e4m3((amax / 6.0_f32) * inv_gs2)) * gs2;
                if sc <= 0.0 {
                    blk.fill(0.0);
                } else {
                    let inv_sc = 1.0_f32 / sc;
                    for v in blk {
                        *v = E2M1_LUT[usize::from(nearest_e2m1_code(*v * inv_sc))] * sc;
                    }
                }
            }
        }
    });
    Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    }
}

/// Simulates exact **`T16K8`** (`4.0625 bpw`, `H_256` FWHT + `S=10` INT8 trellis `K=8`,
/// `128 B codes + 2 B f16 scale` per `256` weights) quantization on any [`Dsv41LinearWeight`],
/// returning exact dequantized `Dsv41LinearWeight::Fp32`.
#[must_use]
pub fn simulate_linear_t16k8(lin: &Dsv41LinearWeight) -> Dsv41LinearWeight {
    let (out_dim, in_dim) = (lin.out_dim(), lin.in_dim());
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

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let gpu_encoded: Option<(Vec<u8>, Vec<u8>)> = {
        let mut w_rot = vec![0.0_f32; out_dim * padded_in];
        par_rows_mut(&mut w_rot, out_dim, padded_in, |start, chunk| {
            for (lr, dst) in chunk.chunks_exact_mut(padded_in).enumerate() {
                let gr = start + lr;
                dst[..in_dim].copy_from_slice(&vals[gr * in_dim..(gr + 1) * in_dim]);
                for blk in dst.as_chunks_mut::<256>().0 {
                    siphon_runtime::absvq::fwht_256_inplace(blk);
                }
            }
        });
        crate::dsv41_ldlq_gpu::gpu_encode_f32_rot_rows_t16k8(&w_rot, out_dim, padded_in).ok()
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let gpu_encoded: Option<(Vec<u8>, Vec<u8>)> = None;

    let mut out = vec![0.0_f32; out_dim * in_dim];
    if let Some((codes, scales)) = gpu_encoded {
        par_rows_mut(&mut out, out_dim, in_dim, |start, chunk| {
            let mut s_f16 = vec![f16::ZERO; n_chunks];
            for (lr, dst) in chunk.chunks_exact_mut(in_dim).enumerate() {
                let gr = start + lr;
                let c_row = &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes];
                let s_row = &scales[gr * n_chunks * 2..(gr + 1) * n_chunks * 2];
                for (dst_s, pair) in s_f16.iter_mut().zip(s_row.as_chunks::<2>().0) {
                    *dst_s = f16::from_le_bytes(*pair);
                }
                dst.copy_from_slice(
                    &siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 8, 8)[..in_dim],
                );
            }
        });
    } else {
        par_rows_mut(&mut out, out_dim, in_dim, |start, chunk| {
            let mut padded = vec![0.0_f32; padded_in];
            let mut codes_row = vec![0u8; row_code_bytes];
            let mut scales_row = vec![f16::ZERO; n_chunks];
            for (lr, dst) in chunk.chunks_exact_mut(in_dim).enumerate() {
                let gr = start + lr;
                padded[..in_dim].copy_from_slice(&vals[gr * in_dim..(gr + 1) * in_dim]);
                padded[in_dim..].fill(0.0);
                siphon_runtime::t16::encode_row_t16(8, &padded, 8, &mut codes_row, &mut scales_row);
                let deq = siphon_runtime::t16::dequant_t16_row(&codes_row, &scales_row, 8, 8);
                dst.copy_from_slice(&deq[..in_dim]);
            }
        });
    }

    Dsv41LinearWeight::Fp32 {
        data: out,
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

fn expert_weight_to_nvfp4_owned(w: &Dsv41ExpertWeight) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let (n_experts, out_dim, in_dim) = (w.num_experts(), w.out_dim(), w.in_dim());
    if let Dsv41ExpertWeight::Bf16 { data, .. } = w {
        return encode_bf16_experts_to_nvfp4(data, n_experts, out_dim, in_dim);
    }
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
    encode_bf16_experts_to_nvfp4(&bf16_all, n_experts, out_dim, in_dim)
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
    let (nv_q, nv_s, nv_g2): (&[u8], &[u8], &[f32]) = if let Dsv41ExpertWeight::Nvfp4 {
        weight,
        weight_scale,
        weight_scale_2,
        ..
    } = w
    {
        (
            weight.as_slice(),
            weight_scale.as_slice(),
            weight_scale_2.as_slice(),
        )
    } else {
        owned_nvfp4 = expert_weight_to_nvfp4_owned(w);
        (&owned_nvfp4.0, &owned_nvfp4.1, &owned_nvfp4.2)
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
    if ldlq_ctx.is_none()
        && let Some((cur_fmt, cur_gs)) = expert_weight_format_and_gs(w)
        && cur_fmt == target_fmt
        && cur_gs.is_none_or(|gs| gs == group_shift)
    {
        return Ok(w.clone());
    }

    match target_fmt {
        MoeMatrixFormat::Nvfp4 => {
            let (weight, weight_scale, weight_scale_2) = expert_weight_to_nvfp4_owned(w);
            Ok(Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                num_experts: n_experts,
                out_dim,
                in_dim,
            })
        }
        fmt if fmt.rotated_chunk_bytes().is_some() => {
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
                return Ok(build_quant_expert_weight(
                    target_fmt,
                    codes,
                    scales,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                ));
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
            Ok(build_quant_expert_weight(
                target_fmt,
                codes,
                scales,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            ))
        }
        MoeMatrixFormat::Mxfp4 => bail!("on-the-fly quantization to MXFP4 is not supported"),
        other => bail!("unsupported on-the-fly target format {other:?}"),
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
