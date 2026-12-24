//! High-throughput CPU SIMD (`x86_64` AVX-512 VNNI+VBMI / `aarch64` NEON dotprod) `T16 S=10`
//! (`MUL=0x9597`) GEMV kernels and persistent low-latency spin-then-park thread pool for
//! overlapped hybrid GPU+CPU MoE execution on `32 GB RTX 5090 + 128 GB DDR5` and Apple Silicon.

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pool;
#[cfg(test)]
mod tests;

use half::f16;
use siphon_kernels::{
    T16_GAUSS_INV_RMS_F32, T16_GAUSS_S10_FLAG, T16_GAUSS_S12_FLAG, T16_S12_STATE_BITS,
    t16_gauss_decode_i8,
};

use crate::absvq::fwht_256_inplace;
use crate::t16::{T16_INV_RMS_F32, T16_STATE_BITS, t16_chunk_bytes, t16_decode_i8};

pub use pool::T16CpuPool;

/// Per-256-chunk FWHT-rotated and symmetrically `i8`-quantized input vector for `T16` CPU SIMD.
#[derive(Debug, Clone, Default)]
pub struct T16QuantInput {
    pub x_i8: Vec<i8>,
    pub x_scales: Vec<f32>,
    pub x_sums: Vec<i32>,
    pub n_chunks: usize,
}

/// Zero-copy borrowed view of one routed `T16` expert (`W1`, `W3`, `W2`) backed by `mmap` or RAM.
#[derive(Debug, Clone, Copy)]
pub struct T16HostExpertView<'a> {
    pub w1_codes: &'a [u8],
    pub w1_scales_le: &'a [u8],
    pub w1_k: u32,
    pub w3_codes: &'a [u8],
    pub w3_scales_le: &'a [u8],
    pub w3_k: u32,
    pub w2_codes: &'a [u8],
    pub w2_scales_le: &'a [u8],
    pub w2_k: u32,
    pub group_shift: u32,
}

// ===========================================================================
// Activation Rotation (FWHT-256) + Symmetric INT8 Quantization
// ===========================================================================

/// Quantizes one 256-element slice (`src[0..256]`) via `H_256` FWHT + symmetric `i8`.
#[inline]
pub(super) fn quantize_t16_chunk(src: &[f32], out_i8: &mut [i8]) -> (f32, i32) {
    debug_assert_eq!(src.len(), 256);
    debug_assert_eq!(out_i8.len(), 256);

    #[cfg(target_arch = "x86_64")]
    if avx512::has_avx512_t16() {
        // SAFETY: runtime feature check verified AVX-512 support; slice lengths are 256.
        return unsafe { avx512::quantize_chunk_fwht_avx512(src, out_i8) };
    }

    let mut blk = [0.0_f32; 256];
    blk.copy_from_slice(src);
    fwht_256_inplace(&mut blk);

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on all aarch64 targets; slice lengths are 256.
    unsafe {
        neon::quantize_chunk_rot_neon(&blk, out_i8)
    }
    #[cfg(not(target_arch = "aarch64"))]
    quantize_chunk_rot_scalar(&blk, out_i8)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn quantize_chunk_rot_scalar(blk: &[f32; 256], out_i8: &mut [i8]) -> (f32, i32) {
    let amax = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if amax == 0.0 {
        out_i8.fill(0);
        return (0.0, 0);
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    let mut sum = 0_i32;
    for (o, &v) in out_i8.iter_mut().zip(blk) {
        #[expect(clippy::cast_possible_truncation, reason = "clamped to [-127, 127]")]
        let q = (v * inv).round().clamp(-127.0, 127.0) as i32;
        #[expect(clippy::cast_possible_truncation, reason = "q in -127..=127")]
        {
            *o = q as i8;
        }
        sum += q;
    }
    (scale, sum)
}

/// Applies per-256-chunk `H_256` FWHT and symmetric `i8` quantization into `dst`.
pub fn quantize_t16_input_into(x: &[f32], dst: &mut T16QuantInput) {
    assert_eq!(
        x.len() % 256,
        0,
        "T16 input length must be a multiple of 256"
    );
    let n_chunks = x.len() / 256;
    dst.n_chunks = n_chunks;
    dst.x_i8.resize(x.len(), 0);
    dst.x_scales.resize(n_chunks, 0.0);
    dst.x_sums.resize(n_chunks, 0);
    for ch in 0..n_chunks {
        let (sc, sum) = quantize_t16_chunk(
            &x[ch * 256..(ch + 1) * 256],
            &mut dst.x_i8[ch * 256..(ch + 1) * 256],
        );
        dst.x_scales[ch] = sc;
        dst.x_sums[ch] = sum;
    }
}

/// Allocates and returns a [`T16QuantInput`] for `x`.
#[must_use]
pub fn quantize_t16_input_f32(x: &[f32]) -> T16QuantInput {
    let mut out = T16QuantInput::default();
    quantize_t16_input_into(x, &mut out);
    out
}

// ===========================================================================
// Scalar Reference & Dispatch
// ===========================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
const fn t16_gauss_mode(group_shift: u32) -> u8 {
    if (group_shift & T16_GAUSS_S12_FLAG) != 0 {
        2
    } else if (group_shift & T16_GAUSS_S10_FLAG) != 0 {
        1
    } else {
        0
    }
}

/// Exact `T16` (`K in 2..=8`) dot product of one packed row against `qx`.
#[must_use]
pub fn dot_t16_row_i8(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    group_shift: u32,
    qx: &T16QuantInput,
) -> f32 {
    let base_gs = group_shift & 0x1FFF_FFFF;
    if base_gs == 8 && (2..=8).contains(&k_bits) {
        #[cfg(target_arch = "x86_64")]
        if avx512::has_avx512_t16() {
            // SAFETY: runtime feature check verified AVX-512 support.
            return unsafe {
                avx512::dot_row_dispatch(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    t16_gauss_mode(group_shift),
                    qx,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if group_shift == 8 {
            return neon::dot_row_dispatch(row_codes, row_scales_le, k_bits, qx);
        }
    }
    dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, group_shift, qx)
}

/// Computes exact `T16` (`K in 2..=8`) dot products of ONE packed row against `qxs.len()` inputs.
///
/// # Safety
/// Every pointer in `qxs` must be valid, non-null, and have `n_chunks` matching `row_codes`.
#[inline]
pub(super) unsafe fn dot_t16_row_multi_i8(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    group_shift: u32,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    debug_assert_eq!(qxs.len(), out.len());
    let m = qxs.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        // SAFETY: caller guarantees `qxs[0]` is valid.
        out[0] = dot_t16_row_i8(row_codes, row_scales_le, k_bits, group_shift, unsafe {
            &*qxs[0]
        });
        return;
    }
    let base_gs = group_shift & 0x1FFF_FFFF;
    if base_gs == 8 && (2..=8).contains(&k_bits) {
        #[cfg(target_arch = "x86_64")]
        if avx512::has_avx512_t16() {
            // SAFETY: runtime feature check verified AVX-512 support; `qxs` pointers valid.
            unsafe {
                avx512::dot_row_multi_dispatch(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    t16_gauss_mode(group_shift),
                    qxs,
                    out,
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if group_shift == 8 {
            // SAFETY: `qxs` pointers valid; NEON is baseline on aarch64.
            unsafe {
                neon::dot_row_multi_dispatch(row_codes, row_scales_le, k_bits, qxs, out);
            }
            return;
        }
    }
    for (j, &qx_ptr) in qxs.iter().enumerate() {
        // SAFETY: caller guarantees every pointer in `qxs` is valid.
        out[j] = dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, group_shift, unsafe {
            &*qx_ptr
        });
    }
}

/// Computes exact `T16` (`K in 2..=8`) dot products of TWO contiguous packed rows against `qxs`.
///
/// # Safety
/// Every pointer in `qxs` must be valid, non-null, and have `n_chunks` matching `codes_2`.
#[inline]
#[expect(clippy::too_many_arguments, reason = "2-row multi-token GEMM helper")]
pub(super) unsafe fn dot_t16_2rows_multi_i8(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    group_shift: u32,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    debug_assert_eq!(qxs.len(), out0.len());
    debug_assert_eq!(qxs.len(), out1.len());
    if qxs.is_empty() {
        return;
    }
    let base_gs = group_shift & 0x1FFF_FFFF;
    if base_gs == 8 && (2..=8).contains(&k_bits) {
        #[cfg(target_arch = "x86_64")]
        if avx512::has_avx512_t16() {
            // SAFETY: runtime feature check verified AVX-512 support; pointers valid.
            unsafe {
                avx512::dot_2rows_multi_dispatch(
                    codes_2,
                    scales_2,
                    row_c,
                    row_s,
                    k_bits,
                    t16_gauss_mode(group_shift),
                    qxs,
                    out0,
                    out1,
                );
            }
            return;
        }
    }
    // SAFETY: caller guarantees `qxs` valid and buffers hold 2 rows.
    unsafe {
        dot_t16_row_multi_i8(
            &codes_2[..row_c],
            &scales_2[..row_s],
            k_bits,
            group_shift,
            qxs,
            out0,
        );
        dot_t16_row_multi_i8(
            &codes_2[row_c..2 * row_c],
            &scales_2[row_s..2 * row_s],
            k_bits,
            group_shift,
            qxs,
            out1,
        );
    }
}

/// Computes 4 contiguous `T16` rows against `qx` simultaneously for activation & table reuse.
#[inline]
pub(super) fn dot_t16_4rows_i8(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    group_shift: u32,
    qx: &T16QuantInput,
) -> [f32; 4] {
    let base_gs = group_shift & 0x1FFF_FFFF;
    if base_gs == 8 && (2..=8).contains(&k_bits) {
        #[cfg(target_arch = "x86_64")]
        if avx512::has_avx512_t16() {
            // SAFETY: runtime feature check verified AVX-512 support.
            return unsafe {
                avx512::dot_4rows_dispatch(
                    codes_4,
                    scales_4,
                    row_c,
                    row_s,
                    k_bits,
                    t16_gauss_mode(group_shift),
                    qx,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if group_shift == 8 {
            return neon::dot_4rows_dispatch(codes_4, scales_4, row_c, row_s, k_bits, qx);
        }
    }
    std::array::from_fn(|i| {
        dot_t16_row_i8_scalar(
            &codes_4[i * row_c..(i + 1) * row_c],
            &scales_4[i * row_s..(i + 1) * row_s],
            k_bits,
            group_shift,
            qx,
        )
    })
}

/// Portable scalar reference `T16` row dot product against `qx`.
#[must_use]
pub fn dot_t16_row_i8_scalar(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    group_shift: u32,
    qx: &T16QuantInput,
) -> f32 {
    let ch_b = t16_chunk_bytes(k_bits);
    let k = k_bits as usize;
    let (k_lo, k_hi) = (k / 2, k - k / 2);
    let is_gauss_s12 = (group_shift & T16_GAUSS_S12_FLAG) != 0;
    let is_gauss = is_gauss_s12 || (group_shift & T16_GAUSS_S10_FLAG) != 0;
    let s_bits = if is_gauss_s12 {
        T16_S12_STATE_BITS as usize
    } else {
        T16_STATE_BITS as usize
    };
    let inv_rms = if is_gauss {
        T16_GAUSS_INV_RMS_F32
    } else {
        T16_INV_RMS_F32
    };
    let gshift = group_shift & 0x1FFF_FFFF;
    let total_bits = 128 * k;
    let scales_per_chunk = 256usize >> gshift;
    let grp_len = 1usize << gshift;
    let mut acc_f32 = 0.0_f32;
    for ch in 0..qx.n_chunks {
        let cb = &row_codes[ch * ch_b..(ch + 1) * ch_b];
        let x_ch = &qx.x_i8[ch * 256..(ch + 1) * 256];
        let x_sc = qx.x_scales[ch];
        let mut pos = 0usize;
        for g in 0..scales_per_chunk {
            let sc_off = (ch * scales_per_chunk + g) * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            let mut dot = 0_i32;
            for (i, &xv) in x_ch[g * grp_len..(g + 1) * grp_len].iter().enumerate() {
                let t = g * grp_len + i;
                let mut st = 0_u32;
                for b in 0..s_bits {
                    let p = (pos + b) % total_bits;
                    st |= u32::from((cb[p >> 3] >> (p & 7)) & 1) << b;
                }
                let qv = if is_gauss {
                    #[expect(clippy::cast_possible_truncation, reason = "s_bits <= 12")]
                    t16_gauss_decode_i8(st, s_bits as u32)
                } else {
                    t16_decode_i8(st)
                };
                dot += i32::from(qv) * i32::from(xv);
                pos += if (t & 1) == 0 { k_lo } else { k_hi };
            }
            #[expect(clippy::cast_precision_loss, reason = "i32 dot product fits f32")]
            {
                acc_f32 += (dot as f32) * (w_sc * x_sc * inv_rms);
            }
        }
    }
    acc_f32
}
