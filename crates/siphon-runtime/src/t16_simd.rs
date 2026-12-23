//! High-throughput CPU SIMD (`x86_64` AVX-512 VNNI+VBMI / `aarch64` NEON dotprod) `T16 S=10`
//! (`MUL=0x9597`) GEMV kernels and persistent low-latency spin-then-park thread pool for
//! overlapped hybrid GPU+CPU MoE execution on `32 GB RTX 5090 + 128 GB DDR5` and Apple Silicon.
//!
//! Public contract (implemented with SIMD fast paths + scalar fallback):
//! - [`quantize_t16_input_f32`] / [`quantize_t16_input_into`]: per-256-chunk `H_256` FWHT +
//!   symmetric `i8` activation quantization + `i32` chunk sum (hoisted once per token across all
//!   CPU-executed experts).
//! - [`dot_t16_row_i8`]: exact `T16` (`K in 2..=8`) row dot product against quantized input.
//! - [`T16CpuPool`]: persistent worker pool executing `W1/W3 -> clipped SwiGLU -> W2 -> weighted
//!   accumulate` over a slice of [`T16HostExpertView`]s with zero per-call thread spawn overhead.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use half::f16;

#[cfg(target_arch = "x86_64")]
use siphon_kernels::T16_GAUSS_LUT_256_I8;
use siphon_kernels::{
    T16_GAUSS_INV_RMS_F32, T16_GAUSS_S10_FLAG, T16_GAUSS_S12_FLAG, T16_S12_STATE_BITS,
    t16_gauss_decode_i8,
};

use crate::absvq::fwht_256_inplace;
use crate::t16::{T16_INV_RMS_F32, T16_STATE_BITS, t16_chunk_bytes, t16_decode_i8};
use crate::t16_simd_affinity::{ensure_t16_caller_pinned, pin_t16_worker};

/// Default spin window before background workers park on the condvar (3 ms keeps workers hot
/// across 260-534 us GPU attention/router gaps between layers while idling at 0% CPU between
/// requests). Overridable via `SIPHON_T16_SPIN_US`.
const DEFAULT_WORKER_SPIN_US: u64 = 3_000;

/// Maximum total 256-element chunks for `PhaseJob::QuantizeChunks` to run inline on the calling
/// thread instead of paying a full-pool cross-CCD barrier wakeup + scale-line false sharing.
const INLINE_QUANTIZE_MAX_CHUNKS: usize = 32;

/// Stack-allocated per-worker row-output buffer capacity for grouped multi-token experts (`m <= 64`).
const GROUPED_STACK_M: usize = 64;

fn default_worker_spin_duration() -> Duration {
    static SPIN: OnceLock<Duration> = OnceLock::new();
    *SPIN.get_or_init(|| {
        let us = std::env::var("SIPHON_T16_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_WORKER_SPIN_US);
        Duration::from_micros(us)
    })
}

/// Per-256-chunk FWHT-rotated and symmetrically `i8`-quantized input vector for `T16` CPU SIMD.
#[derive(Debug, Clone, Default)]
pub struct T16QuantInput {
    /// Quantized rotated activations (`[n_chunks * 256]`).
    pub x_i8: Vec<i8>,
    /// Per-chunk `max(|x_rot|) / 127.0` dequant scale (`[n_chunks]`).
    pub x_scales: Vec<f32>,
    /// Per-chunk sum of `x_i8` (`sum_{j=0}^{255} x_i8[j]`, `[n_chunks]`), used by the exact
    /// unsigned-`u8` VNNI identity `sum((w_u8 - 128) * x_i8) = dpbusd(w_u8, x_i8) - 128 * x_sum`.
    pub x_sums: Vec<i32>,
    /// Number of 256-element chunks (`x.len() / 256`).
    pub n_chunks: usize,
}

/// Zero-copy borrowed view of one routed `T16` expert (`W1`, `W3`, `W2`) backed by `mmap` or RAM.
#[derive(Debug, Clone, Copy)]
pub struct T16HostExpertView<'a> {
    /// `W1` packed codes (`[inter, (d / 256) * t16_chunk_bytes(w1_k)]`).
    pub w1_codes: &'a [u8],
    /// `W1` raw little-endian `f16` scales (`[inter * (d >> group_shift)]` bytes = `2 * count`).
    pub w1_scales_le: &'a [u8],
    /// `W1` trellis bit-width `K in 2..=8`.
    pub w1_k: u32,
    /// `W3` packed codes (`[inter, (d / 256) * t16_chunk_bytes(w3_k)]`).
    pub w3_codes: &'a [u8],
    /// `W3` raw little-endian `f16` scales.
    pub w3_scales_le: &'a [u8],
    /// `W3` trellis bit-width `K in 2..=8`.
    pub w3_k: u32,
    /// `W2` packed codes (`[d, (inter / 256) * t16_chunk_bytes(w2_k)]`).
    pub w2_codes: &'a [u8],
    /// `W2` raw little-endian `f16` scales.
    pub w2_scales_le: &'a [u8],
    /// `W2` trellis bit-width `K in 2..=8`.
    pub w2_k: u32,
    /// Scale group shift (`8` for g256, `7` for g128, `6` for g64).
    pub group_shift: u32,
}

// ===========================================================================
// Activation Rotation (FWHT-256) + Symmetric INT8 Quantization
// ===========================================================================

/// Quantizes one 256-element slice (`src[0..256]`) via `H_256` FWHT + symmetric `i8`, writing
/// into `out_i8[0..256]` and returning `(scale, sum_i8)`.
#[inline]
fn quantize_t16_chunk(src: &[f32], out_i8: &mut [i8]) -> (f32, i32) {
    debug_assert_eq!(src.len(), 256);
    debug_assert_eq!(out_i8.len(), 256);

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_t16() {
            // SAFETY: runtime feature check verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C support;
            // `src` and `out_i8` have 256 elements.
            return unsafe { quantize_chunk_fwht_avx512(src, out_i8) };
        }
    }

    let mut blk = [0.0_f32; 256];
    blk.copy_from_slice(src);
    fwht_256_inplace(&mut blk);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets; `blk` and `out_i8` have 256 elements.
        unsafe { quantize_chunk_rot_neon(&blk, out_i8) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        quantize_chunk_rot_scalar(&blk, out_i8)
    }
}

#[cfg_attr(
    target_arch = "aarch64",
    expect(dead_code, reason = "fallback on non-aarch64")
)]
#[inline]
fn quantize_chunk_rot_scalar(blk: &[f32; 256], out_i8: &mut [i8]) -> (f32, i32) {
    let mut amax = 0.0_f32;
    for &v in blk {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        out_i8.fill(0);
        return (0.0, 0);
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    let mut sum = 0_i32;
    for (o, &v) in out_i8.iter_mut().zip(blk) {
        let q = (v * inv).round().clamp(-127.0, 127.0) as i32;
        *o = q as i8;
        sum += q;
    }
    (scale, sum)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quantize_chunk_rot_neon(blk: &[f32; 256], out_i8: &mut [i8]) -> (f32, i32) {
    use std::arch::aarch64::{
        vabsq_f32, vaddq_s32, vaddvq_s32, vcombine_s8, vcombine_s16, vcvtaq_s32_f32, vdupq_n_f32,
        vdupq_n_s32, vld1q_f32, vmaxq_f32, vmaxq_s32, vmaxvq_f32, vminq_s32, vmovn_s16, vmovn_s32,
        vmulq_f32, vst1q_s8,
    };

    // SAFETY: `blk` has 256 `f32`s and `out_i8` has 256 `i8`s; NEON is baseline on aarch64.
    unsafe {
        let ptr = blk.as_ptr();
        let mut m0 = vdupq_n_f32(0.0);
        let mut m1 = vdupq_n_f32(0.0);
        let mut m2 = vdupq_n_f32(0.0);
        let mut m3 = vdupq_n_f32(0.0);
        for i in (0..256).step_by(16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(ptr.add(i))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(ptr.add(i + 4))));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(ptr.add(i + 8))));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(ptr.add(i + 12))));
        }
        let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if amax == 0.0 {
            out_i8.fill(0);
            return (0.0, 0);
        }
        let scale = amax / 127.0;
        let v_inv = vdupq_n_f32(1.0 / scale);
        let v_lo = vdupq_n_s32(-127);
        let v_hi = vdupq_n_s32(127);
        let mut v_sum = vdupq_n_s32(0);
        let out_ptr = out_i8.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let q0 = vminq_s32(
                vmaxq_s32(
                    vcvtaq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i)), v_inv)),
                    v_lo,
                ),
                v_hi,
            );
            let q1 = vminq_s32(
                vmaxq_s32(
                    vcvtaq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i + 4)), v_inv)),
                    v_lo,
                ),
                v_hi,
            );
            let q2 = vminq_s32(
                vmaxq_s32(
                    vcvtaq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i + 8)), v_inv)),
                    v_lo,
                ),
                v_hi,
            );
            let q3 = vminq_s32(
                vmaxq_s32(
                    vcvtaq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i + 12)), v_inv)),
                    v_lo,
                ),
                v_hi,
            );
            v_sum = vaddq_s32(v_sum, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
            let p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            let packed = vcombine_s8(vmovn_s16(p01), vmovn_s16(p23));
            vst1q_s8(out_ptr.add(i), packed);
        }
        (scale, vaddvq_s32(v_sum))
    }
}

/// In-register AVX-512 16-point Walsh-Hadamard transform (exact strides 1, 2, 4, 8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
fn fwht_16_avx512(mut v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_mask_mov_ps, _mm512_permute_ps, _mm512_shuffle_f32x4, _mm512_sub_ps,
    };
    let s1 = _mm512_permute_ps::<0xB1>(v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s1), 0xAAAA, _mm512_sub_ps(s1, v));
    let s2 = _mm512_permute_ps::<0x4E>(v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s2), 0xCCCC, _mm512_sub_ps(s2, v));
    let s4 = _mm512_shuffle_f32x4::<0xB1>(v, v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s4), 0xF0F0, _mm512_sub_ps(s4, v));
    let s8 = _mm512_shuffle_f32x4::<0x4E>(v, v);
    _mm512_mask_mov_ps(_mm512_add_ps(v, s8), 0xFF00, _mm512_sub_ps(s8, v))
}

/// Fused AVX-512 256-point normalized FWHT (`H_256`) + symmetric `i8` quantization + `i32` sum,
/// keeping all 256 floats in 16 ZMM registers (bit-identical stage order to `fwht_256_inplace`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn quantize_chunk_fwht_avx512(src: &[f32], out_i8: &mut [i8]) -> (f32, i32) {
    use std::arch::x86_64::{
        _mm_storeu_si128, _mm512_abs_ps, _mm512_add_epi32, _mm512_add_ps, _mm512_cvtps_epi32,
        _mm512_cvtsepi32_epi8, _mm512_loadu_ps, _mm512_max_epi32, _mm512_max_ps, _mm512_min_epi32,
        _mm512_mul_ps, _mm512_reduce_add_epi32, _mm512_reduce_max_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_sub_ps,
    };

    // SAFETY: caller verified AVX-512F; `src` and `out_i8` have 256 elements.
    unsafe {
        let ptr = src.as_ptr();
        let mut r = [_mm512_setzero_ps(); 16];
        for (i, slot) in r.iter_mut().enumerate() {
            *slot = fwht_16_avx512(_mm512_loadu_ps(ptr.add(i * 16)));
        }
        // Strides 16, 32, 64, 128 across the 16 ZMM vectors.
        for stride in [1usize, 2, 4, 8] {
            let mut base = 0usize;
            while base < 16 {
                for i in base..base + stride {
                    let lo = r[i];
                    let hi = r[i + stride];
                    r[i] = _mm512_add_ps(lo, hi);
                    r[i + stride] = _mm512_sub_ps(lo, hi);
                }
                base += 2 * stride;
            }
        }
        let v_norm = _mm512_set1_ps(0.0625);
        let mut m0 = _mm512_setzero_ps();
        let mut m1 = _mm512_setzero_ps();
        for i in (0..16).step_by(2) {
            r[i] = _mm512_mul_ps(r[i], v_norm);
            r[i + 1] = _mm512_mul_ps(r[i + 1], v_norm);
            m0 = _mm512_max_ps(m0, _mm512_abs_ps(r[i]));
            m1 = _mm512_max_ps(m1, _mm512_abs_ps(r[i + 1]));
        }
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if amax == 0.0 {
            out_i8.fill(0);
            return (0.0, 0);
        }
        let scale = amax / 127.0;
        let v_inv = _mm512_set1_ps(1.0 / scale);
        let v_lo = _mm512_set1_epi32(-127);
        let v_hi = _mm512_set1_epi32(127);
        let mut v_sum = _mm512_setzero_si512();
        let out_ptr = out_i8.as_mut_ptr();
        for (i, &rv) in r.iter().enumerate() {
            let v = _mm512_mul_ps(rv, v_inv);
            let q = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(v), v_lo), v_hi);
            v_sum = _mm512_add_epi32(v_sum, q);
            let packed = _mm512_cvtsepi32_epi8(q);
            _mm_storeu_si128(out_ptr.add(i * 16).cast(), packed);
        }
        (scale, _mm512_reduce_add_epi32(v_sum))
    }
}

/// Applies per-256-chunk `H_256` FWHT and symmetric `i8` quantization into `dst` (reusing buffers).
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
const fn t16_gauss_mode_from_group_shift(group_shift: u32) -> u8 {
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
        if has_avx512_t16() {
            let gauss_mode = t16_gauss_mode_from_group_shift(group_shift);
            // SAFETY: runtime feature detection verified AVX-512F/BW/VBMI/VNNI.
            return unsafe {
                dot_t16_row_avx512_dispatch(row_codes, row_scales_le, k_bits, gauss_mode, qx)
            };
        }
        #[cfg(target_arch = "aarch64")]
        if group_shift == 8 {
            return dot_t16_row_neon_dispatch(row_codes, row_scales_le, k_bits, qx);
        }
    }
    dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, group_shift, qx)
}

/// Computes exact `T16` (`K in 2..=8`) dot products of ONE packed row against `m = qxs.len()`
/// quantized inputs simultaneously, reading and decoding the weight row from memory only ONCE.
///
/// # Safety
/// Every pointer in `qxs` must be valid, non-null, and have `n_chunks` matching `row_codes`.
#[inline]
unsafe fn dot_t16_row_multi_i8(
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
        // SAFETY: caller guarantees `qxs[0]` is a valid `T16QuantInput`.
        out[0] = dot_t16_row_i8(row_codes, row_scales_le, k_bits, group_shift, unsafe {
            &*qxs[0]
        });
        return;
    }
    let base_gs = group_shift & 0x1FFF_FFFF;
    if base_gs == 8 && (2..=8).contains(&k_bits) {
        #[cfg(target_arch = "x86_64")]
        if has_avx512_t16() {
            let gauss_mode = t16_gauss_mode_from_group_shift(group_shift);
            // SAFETY: runtime feature check verified AVX-512F/BW/VBMI/VNNI; `qxs` pointers valid.
            unsafe {
                dot_t16_row_multi_avx512_dispatch(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    gauss_mode,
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
                dot_t16_row_multi_neon_dispatch(row_codes, row_scales_le, k_bits, qxs, out);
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

/// Computes exact `T16` (`K in 2..=8`) dot products of TWO contiguous packed rows against
/// `m = qxs.len()` quantized inputs simultaneously, reading and decoding each row ONCE while
/// sharing activation loads, permute tables, and dual-row DDR5 memory streams.
///
/// # Safety
/// Every pointer in `qxs` must be valid, non-null, and have `n_chunks` matching `codes_2`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "2-row multi-token GEMM helper sharing precomputed row strides"
)]
unsafe fn dot_t16_2rows_multi_i8(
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
        if has_avx512_t16() {
            let gauss_mode = t16_gauss_mode_from_group_shift(group_shift);
            // SAFETY: runtime feature check verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C; pointers valid.
            unsafe {
                dot_t16_2rows_multi_avx512_dispatch(
                    codes_2, scales_2, row_c, row_s, k_bits, gauss_mode, qxs, out0, out1,
                );
            }
            return;
        }
    }
    // SAFETY: caller guarantees `qxs` pointers are valid and `codes_2`/`scales_2` hold 2 rows.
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
fn dot_t16_4rows_i8(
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
        if has_avx512_t16() {
            let gauss_mode = t16_gauss_mode_from_group_shift(group_shift);
            // SAFETY: runtime feature detection verified AVX-512F/BW/VBMI/VNNI.
            return unsafe {
                dot_t16_4rows_avx512_dispatch(
                    codes_4, scales_4, row_c, row_s, k_bits, gauss_mode, qx,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if group_shift == 8 {
            return dot_t16_4rows_neon_dispatch(codes_4, scales_4, row_c, row_s, k_bits, qx);
        }
    }
    let mut out = [0.0_f32; 4];
    for i in 0..4 {
        out[i] = dot_t16_row_i8_scalar(
            &codes_4[i * row_c..(i + 1) * row_c],
            &scales_4[i * row_s..(i + 1) * row_s],
            k_bits,
            group_shift,
            qx,
        );
    }
    out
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
    let k_lo = k / 2;
    let k_hi = k - k_lo;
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
    let mut acc_f32 = 0.0_f32;
    for ch in 0..qx.n_chunks {
        let cb = &row_codes[ch * ch_b..(ch + 1) * ch_b];
        let x_ch = &qx.x_i8[ch * 256..(ch + 1) * 256];
        let x_sc = qx.x_scales[ch];
        if gshift == 8 {
            let sc_off = ch * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            let mut pos = 0usize;
            let mut dot = 0_i32;
            for (t, &xv) in x_ch.iter().enumerate() {
                let mut st = 0_u32;
                for b in 0..s_bits {
                    let p = (pos + b) % total_bits;
                    st |= u32::from((cb[p >> 3] >> (p & 7)) & 1) << b;
                }
                let qv = if is_gauss {
                    t16_gauss_decode_i8(st, s_bits as u32)
                } else {
                    t16_decode_i8(st)
                };
                dot += i32::from(qv) * i32::from(xv);
                pos += if (t & 1) == 0 { k_lo } else { k_hi };
            }
            acc_f32 += (dot as f32) * (w_sc * x_sc * inv_rms);
        } else {
            let grp_len = 1usize << gshift;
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
                        t16_gauss_decode_i8(st, s_bits as u32)
                    } else {
                        t16_decode_i8(st)
                    };
                    dot += i32::from(qv) * i32::from(xv);
                    pos += if (t & 1) == 0 { k_lo } else { k_hi };
                }
                acc_f32 += (dot as f32) * (w_sc * x_sc * inv_rms);
            }
        }
    }
    acc_f32
}

// ===========================================================================
// x86_64 AVX-512 VNNI + VBMI Fast Path (`group_shift == 8`, `K in 2..=8`)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_t16() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512vbmi2")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
    })
}

/// Horizontally reduces 4 `__m512i` (`i32x16`) accumulators into `[i32; 4]` using AVX2
/// `vphaddd` tree reduction (13 vector ops vs 36 for 4 separate `_mm512_reduce_add_epi32` calls).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[inline]
fn reduce4_i32_avx512(
    a0: std::arch::x86_64::__m512i,
    a1: std::arch::x86_64::__m512i,
    a2: std::arch::x86_64::__m512i,
    a3: std::arch::x86_64::__m512i,
) -> [i32; 4] {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_storeu_si128, _mm256_add_epi32, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_hadd_epi32, _mm512_castsi512_si256,
        _mm512_extracti64x4_epi64,
    };
    let s0 = _mm256_add_epi32(
        _mm512_castsi512_si256(a0),
        _mm512_extracti64x4_epi64::<1>(a0),
    );
    let s1 = _mm256_add_epi32(
        _mm512_castsi512_si256(a1),
        _mm512_extracti64x4_epi64::<1>(a1),
    );
    let s2 = _mm256_add_epi32(
        _mm512_castsi512_si256(a2),
        _mm512_extracti64x4_epi64::<1>(a2),
    );
    let s3 = _mm256_add_epi32(
        _mm512_castsi512_si256(a3),
        _mm512_extracti64x4_epi64::<1>(a3),
    );
    let h01 = _mm256_hadd_epi32(s0, s1);
    let h23 = _mm256_hadd_epi32(s2, s3);
    let h0123 = _mm256_hadd_epi32(h01, h23);
    let sum4 = _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256::<1>(h0123),
    );
    let mut out = [0_i32; 4];
    // SAFETY: `out` is a valid 16-byte buffer.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), sum4) };
    out
}

/// Hardware F16C little-endian `f16` -> `f32` conversion (1 `vcvtph2ps` instruction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_le_to_f32_f16c(ptr: *const u8) -> f32 {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32};
    // SAFETY: caller ensures `ptr` has at least 2 readable bytes.
    let bits = unsafe { std::ptr::read_unaligned(ptr.cast::<u16>()) };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct T16Avx512Table {
    perm_lo: [[u16; 32]; 8],
    perm_hi: [[u16; 32]; 8],
    /// `pos(32*g + lane) & 15` is invariant across `g in 0..8` because `pos(t+32) - pos(t) = 16*K`.
    shift: [u16; 32],
}

#[cfg(target_arch = "x86_64")]
impl T16Avx512Table {
    const fn new(k: usize) -> Self {
        let k_lo = k / 2;
        let ch_w = 8 * k;
        let mut perm_lo = [[0u16; 32]; 8];
        let mut perm_hi = [[0u16; 32]; 8];
        let mut shift = [0u16; 32];
        let mut lane = 0usize;
        while lane < 32 {
            let pos0 = (lane / 2) * k + (lane & 1) * k_lo;
            shift[lane] = (pos0 & 15) as u16;
            lane += 1;
        }
        let mut g = 0usize;
        while g < 8 {
            let mut l = 0usize;
            while l < 32 {
                let t = g * 32 + l;
                let pos = (t / 2) * k + (t & 1) * k_lo;
                let w0 = (pos >> 4) % ch_w;
                let w1 = (w0 + 1) % ch_w;
                perm_lo[g][l] = w0 as u16;
                perm_hi[g][l] = w1 as u16;
                l += 1;
            }
            g += 1;
        }
        Self {
            perm_lo,
            perm_hi,
            shift,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Align64Bytes([u8; 64]);

#[cfg(target_arch = "x86_64")]
const AVX512_PERM_EVEN_BYTES: Align64Bytes = {
    let mut a = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        a[i] = (i * 2) as u8;
        i += 1;
    }
    Align64Bytes(a)
};

#[cfg(target_arch = "x86_64")]
const AVX512_PERM_ODD_BYTES: Align64Bytes = {
    let mut a = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        a[i] = (i * 2 + 1) as u8;
        i += 1;
    }
    Align64Bytes(a)
};

/// 256-entry Gaussian iCDF `u8` (`i8 + 128`) lookup table split across four 64-byte ZMM chunks
/// for 3-instruction AVX-512 VBMI `vpermi2b + vpmovb2m + vpblendmb` `S=10`/`S=12` Gaussian decode.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Align64GaussLut([[u8; 64]; 4]);

#[cfg(target_arch = "x86_64")]
const AVX512_GAUSS_LUT_U8: Align64GaussLut = {
    let mut lut = [[0u8; 64]; 4];
    let mut i = 0usize;
    while i < 256 {
        lut[i / 64][i % 64] = T16_GAUSS_LUT_256_I8[i].cast_unsigned() ^ 0x80;
        i += 1;
    }
    Align64GaussLut(lut)
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
#[inline]
unsafe fn load_chunk_avx512<const K: usize>(
    ptr: *const u8,
    is_last_chunk: bool,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_castsi128_si256, _mm256_loadu_si256, _mm512_castsi128_si512,
        _mm512_castsi256_si512, _mm512_inserti64x4, _mm512_loadu_si512, _mm512_setzero_si512,
    };

    // SAFETY: `ptr` points to a valid `16 * K`-byte chunk; when `!is_last_chunk`, at least
    // `32 * K >= 64` bytes remain from `ptr` (and for `K >= 5`, `32 * K - 64 >= 96 >= 64` bytes
    // remain from `ptr + 64`). When `is_last_chunk`, only exact in-bounds bytes are loaded.
    unsafe {
        match K {
            2 => (
                _mm512_castsi256_si512(_mm256_loadu_si256(ptr.cast())),
                _mm512_setzero_si512(),
            ),
            3 => {
                let v0 = if is_last_chunk {
                    let lo = _mm256_loadu_si256(ptr.cast());
                    let hi = _mm_loadu_si128(ptr.add(32).cast());
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), _mm256_castsi128_si256(hi))
                } else {
                    _mm512_loadu_si512(ptr.cast())
                };
                (v0, _mm512_setzero_si512())
            }
            4 => (_mm512_loadu_si512(ptr.cast()), _mm512_setzero_si512()),
            5 => {
                let v0 = _mm512_loadu_si512(ptr.cast());
                let v1 = if is_last_chunk {
                    _mm512_castsi128_si512(_mm_loadu_si128(ptr.add(64).cast()))
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (v0, v1)
            }
            6 => {
                let v0 = _mm512_loadu_si512(ptr.cast());
                let v1 = if is_last_chunk {
                    _mm512_castsi256_si512(_mm256_loadu_si256(ptr.add(64).cast()))
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (v0, v1)
            }
            7 => {
                let v0 = _mm512_loadu_si512(ptr.cast());
                let v1 = if is_last_chunk {
                    let lo = _mm256_loadu_si256(ptr.add(64).cast());
                    let hi = _mm_loadu_si128(ptr.add(96).cast());
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), _mm256_castsi128_si256(hi))
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (v0, v1)
            }
            8 => (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(64).cast()),
            ),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

/// Decodes 64 `T16` weights (`u8`, offset by +128) from chunk vectors `(v0, v1)` for quarter
/// `q in 0..4` (`g0 = 2*q`, `g1 = 2*q + 1`) using AVX-512 VBMI2 `VPSHRDVW`.
///
/// - `GAUSS == 0`: `S=10` Bates-2 (`0x03FF`, `vpavgb(b_lo, b_hi)`).
/// - `GAUSS == 1`: `S=10` Gaussian (`0x03FF`, 3-instruction AVX-512 VBMI 256-entry LUT on `b_hi`).
/// - `GAUSS == 2`: `S=12` Gaussian (`0x0FFF`, 3-instruction AVX-512 VBMI 256-entry LUT on `b_hi`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot inline AVX-512 micro-kernel keeping all constants in ZMM registers"
)]
fn decode_64_avx512<const K: usize, const GAUSS: u8>(
    v0: std::arch::x86_64::__m512i,
    v1: std::arch::x86_64::__m512i,
    pl0: std::arch::x86_64::__m512i,
    ph0: std::arch::x86_64::__m512i,
    pl1: std::arch::x86_64::__m512i,
    ph1: std::arch::x86_64::__m512i,
    v_shift: std::arch::x86_64::__m512i,
    v_mask: std::arch::x86_64::__m512i,
    v_mul: std::arch::x86_64::__m512i,
    v_even: std::arch::x86_64::__m512i,
    v_odd: std::arch::x86_64::__m512i,
    lut0: std::arch::x86_64::__m512i,
    lut1: std::arch::x86_64::__m512i,
    lut2: std::arch::x86_64::__m512i,
    lut3: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_avg_epu8, _mm512_mask_blend_epi8, _mm512_movepi8_mask,
        _mm512_mullo_epi16, _mm512_permutex2var_epi8, _mm512_permutex2var_epi16,
        _mm512_permutexvar_epi16, _mm512_shrdv_epi16,
    };

    let (lo0, hi0, lo1, hi1) = if K <= 4 {
        (
            _mm512_permutexvar_epi16(pl0, v0),
            _mm512_permutexvar_epi16(ph0, v0),
            _mm512_permutexvar_epi16(pl1, v0),
            _mm512_permutexvar_epi16(ph1, v0),
        )
    } else {
        (
            _mm512_permutex2var_epi16(v0, pl0, v1),
            _mm512_permutex2var_epi16(v0, ph0, v1),
            _mm512_permutex2var_epi16(v0, pl1, v1),
            _mm512_permutex2var_epi16(v0, ph1, v1),
        )
    };
    let s0 = _mm512_and_si512(_mm512_shrdv_epi16(lo0, hi0, v_shift), v_mask);
    let s1 = _mm512_and_si512(_mm512_shrdv_epi16(lo1, hi1, v_shift), v_mask);
    let h0 = _mm512_mullo_epi16(s0, v_mul);
    let h1 = _mm512_mullo_epi16(s1, v_mul);
    let b_hi = _mm512_permutex2var_epi8(h0, v_odd, h1);
    if GAUSS == 0 {
        let b_lo = _mm512_permutex2var_epi8(h0, v_even, h1);
        _mm512_avg_epu8(b_lo, b_hi)
    } else {
        let lo128 = _mm512_permutex2var_epi8(lut0, b_hi, lut1);
        let hi128 = _mm512_permutex2var_epi8(lut2, b_hi, lut3);
        let hi_mask = _mm512_movepi8_mask(b_hi);
        _mm512_mask_blend_epi8(hi_mask, lo128, hi128)
    }
}

/// Decodes 64 `T16` weights (`u8`, offset by +128) and accumulates `dpbusd(acc, w_u8, x_i8)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot inline AVX-512 micro-kernel keeping all constants in ZMM registers"
)]
fn decode_64_and_dpbusd_avx512<const K: usize, const GAUSS: u8>(
    acc: std::arch::x86_64::__m512i,
    v0: std::arch::x86_64::__m512i,
    v1: std::arch::x86_64::__m512i,
    pl0: std::arch::x86_64::__m512i,
    ph0: std::arch::x86_64::__m512i,
    pl1: std::arch::x86_64::__m512i,
    ph1: std::arch::x86_64::__m512i,
    v_shift: std::arch::x86_64::__m512i,
    v_mask: std::arch::x86_64::__m512i,
    v_mul: std::arch::x86_64::__m512i,
    v_even: std::arch::x86_64::__m512i,
    v_odd: std::arch::x86_64::__m512i,
    lut0: std::arch::x86_64::__m512i,
    lut1: std::arch::x86_64::__m512i,
    lut2: std::arch::x86_64::__m512i,
    lut3: std::arch::x86_64::__m512i,
    x_vec: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    let w_u8 = decode_64_avx512::<K, GAUSS>(
        v0, v1, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0, lut1, lut2, lut3,
    );
    std::arch::x86_64::_mm512_dpbusd_epi32(acc, w_u8, x_vec)
}

#[cfg(target_arch = "x86_64")]
struct Avx512Const<const K: usize>;

#[cfg(target_arch = "x86_64")]
impl<const K: usize> Avx512Const<K> {
    const CH_B: usize = 16 * K;
    const TABLE: T16Avx512Table = T16Avx512Table::new(K);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_avx512_k<const K: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qx: &T16QuantInput,
) -> f32 {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_load_si512, _mm512_loadu_si512, _mm512_reduce_add_epi32,
        _mm512_set1_epi16, _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;

    let n_chunks = qx.n_chunks;
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);
    assert!(qx.x_i8.len() >= n_chunks * 256);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let c_base = row_codes.as_ptr();
        let s_base = row_scales_le.as_ptr();
        let x_base = qx.x_i8.as_ptr();
        let mut acc_f32 = 0.0_f32;

        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf + 64).cast());
                }
            }
            let (v0, v1) = load_chunk_avx512::<K>(c_base.add(ch * ch_b), ch + 1 == n_chunks);
            let mut acc = _mm512_setzero_si512();
            let x_ptr = x_base.add(ch * 256);

            for q in 0..4 {
                let pl0 = _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast());
                let ph0 = _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast());
                let pl1 = _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast());
                let ph1 = _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast());
                let x_vec = _mm512_loadu_si512(x_ptr.add(q * 64).cast());
                acc = decode_64_and_dpbusd_avx512::<K, GAUSS>(
                    acc, v0, v1, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3, x_vec,
                );
            }

            let dot = _mm512_reduce_add_epi32(acc) - 128 * qx.x_sums[ch];
            let w_sc = f16_le_to_f32_f16c(s_base.add(ch * 2));
            acc_f32 += (dot as f32) * (w_sc * x_sc * inv_rms);
        }
        acc_f32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_4rows_avx512_k<const K: usize, const GAUSS: u8>(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    qx: &T16QuantInput,
) -> [f32; 4] {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_load_si512, _mm512_loadu_si512, _mm512_set1_epi16,
        _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;

    let n_chunks = qx.n_chunks;
    assert!(row_c >= n_chunks * ch_b);
    assert!(row_s >= n_chunks * 2);
    assert!(codes_4.len() >= 4 * row_c);
    assert!(scales_4.len() >= 4 * row_s);
    assert!(qx.x_i8.len() >= n_chunks * 256);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let r0 = codes_4.as_ptr();
        let r1 = r0.add(row_c);
        let r2 = r0.add(2 * row_c);
        let r3 = r0.add(3 * row_c);
        let s_base = scales_4.as_ptr();
        let x_base = qx.x_i8.as_ptr();
        let mut out = [0.0_f32; 4];

        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let off = ch * ch_b;
            let is_last = ch + 1 == n_chunks;
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(r0.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r1.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r2.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r3.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(r0.add(pf + 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(r1.add(pf + 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(r2.add(pf + 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(r3.add(pf + 64).cast());
                }
            }
            let (c0a, c0b) = load_chunk_avx512::<K>(r0.add(off), is_last);
            let (c1a, c1b) = load_chunk_avx512::<K>(r1.add(off), is_last);
            let (c2a, c2b) = load_chunk_avx512::<K>(r2.add(off), is_last);
            let (c3a, c3b) = load_chunk_avx512::<K>(r3.add(off), is_last);

            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let x_ptr = x_base.add(ch * 256);

            for q in 0..4 {
                let pl0 = _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast());
                let ph0 = _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast());
                let pl1 = _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast());
                let ph1 = _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast());
                let x_vec = _mm512_loadu_si512(x_ptr.add(q * 64).cast());

                a0 = decode_64_and_dpbusd_avx512::<K, GAUSS>(
                    a0, c0a, c0b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3, x_vec,
                );
                a1 = decode_64_and_dpbusd_avx512::<K, GAUSS>(
                    a1, c1a, c1b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3, x_vec,
                );
                a2 = decode_64_and_dpbusd_avx512::<K, GAUSS>(
                    a2, c2a, c2b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3, x_vec,
                );
                a3 = decode_64_and_dpbusd_avx512::<K, GAUSS>(
                    a3, c3a, c3b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3, x_vec,
                );
            }

            let bias = 128 * qx.x_sums[ch];
            let x_sc_rms = x_sc * inv_rms;
            let sc_off = ch * 2;
            let sums = reduce4_i32_avx512(a0, a1, a2, a3);
            for (i, sum_i) in sums.into_iter().enumerate() {
                let dot = sum_i - bias;
                let w_sc = f16_le_to_f32_f16c(s_base.add(i * row_s + sc_off));
                out[i] += (dot as f32) * (w_sc * x_sc_rms);
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_avx512_dispatch_g<const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qx: &T16QuantInput,
) -> f32 {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C.
    unsafe {
        match k_bits {
            2 => dot_t16_row_avx512_k::<2, GAUSS>(row_codes, row_scales_le, qx),
            3 => dot_t16_row_avx512_k::<3, GAUSS>(row_codes, row_scales_le, qx),
            4 => dot_t16_row_avx512_k::<4, GAUSS>(row_codes, row_scales_le, qx),
            5 => dot_t16_row_avx512_k::<5, GAUSS>(row_codes, row_scales_le, qx),
            6 => dot_t16_row_avx512_k::<6, GAUSS>(row_codes, row_scales_le, qx),
            7 => dot_t16_row_avx512_k::<7, GAUSS>(row_codes, row_scales_le, qx),
            8 => dot_t16_row_avx512_k::<8, GAUSS>(row_codes, row_scales_le, qx),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_avx512_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    gauss_mode: u8,
    qx: &T16QuantInput,
) -> f32 {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C.
    unsafe {
        match gauss_mode {
            1 => dot_t16_row_avx512_dispatch_g::<1>(row_codes, row_scales_le, k_bits, qx),
            2 => dot_t16_row_avx512_dispatch_g::<2>(row_codes, row_scales_le, k_bits, qx),
            _ => dot_t16_row_avx512_dispatch_g::<0>(row_codes, row_scales_le, k_bits, qx),
        }
    }
}

/// Decodes ONE packed `T16` weight row ONCE and dots it against `M` (`2..=8`) quantized tokens
/// simultaneously via AVX-512 VNNI+VBMI2 (`M` `dpbusd`s per decoded `w_u8` vector).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_multi_avx512_km<const K: usize, const M: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_dpbusd_epi32, _mm512_load_si512, _mm512_loadu_si512,
        _mm512_reduce_add_epi32, _mm512_set1_epi16, _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;

    // SAFETY: caller guarantees `qxs[0..M]` are valid and share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let c_base = row_codes.as_ptr();
        let s_base = row_scales_le.as_ptr();
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let mut acc_f32 = [0.0_f32; M];

        for ch in 0..n_chunks {
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf + 64).cast());
                }
            }
            let (v0, v1) = load_chunk_avx512::<K>(c_base.add(ch * ch_b), ch + 1 == n_chunks);
            let mut accs = [_mm512_setzero_si512(); M];
            let x_off = ch * 256;

            for q in 0..4 {
                let pl0 = _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast());
                let ph0 = _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast());
                let pl1 = _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast());
                let ph1 = _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast());
                let w_u8 = decode_64_avx512::<K, GAUSS>(
                    v0, v1, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0, lut1,
                    lut2, lut3,
                );
                let q_off = x_off + q * 64;
                for j in 0..M {
                    let x_vec = _mm512_loadu_si512(x_bases[j].add(q_off).cast());
                    accs[j] = _mm512_dpbusd_epi32(accs[j], w_u8, x_vec);
                }
            }

            let w_sc_rms = f16_le_to_f32_f16c(s_base.add(ch * 2)) * inv_rms;
            for j in 0..M {
                let qx = &*qxs[j];
                let dot = _mm512_reduce_add_epi32(accs[j]) - 128 * qx.x_sums[ch];
                acc_f32[j] += (dot as f32) * (w_sc_rms * qx.x_scales[ch]);
            }
        }
        out[..M].copy_from_slice(&acc_f32);
    }
}

/// Decodes ONE packed `T16` weight chunk (256 weights = 4 ZMMs) ONCE and dots against ARBITRARY
/// `m = qxs.len()` tokens (`m >= 7`, e.g. DSpark-7/8 and chunked prefill) with zero re-decoding.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_lines,
    reason = "single-row arbitrary-M AVX-512 single-decode-per-chunk GEMM micro-kernel"
)]
unsafe fn dot_t16_row_multi_avx512_large_k<const K: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_dpbusd_epi32, _mm512_load_si512, _mm512_loadu_si512,
        _mm512_reduce_add_epi32, _mm512_set1_epi16, _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;
    let m = qxs.len();
    // SAFETY: caller guarantees `m >= 1` and all pointers in `qxs` share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);
    out[..m].fill(0.0);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let c_base = row_codes.as_ptr();
        let s_base = row_scales_le.as_ptr();

        for ch in 0..n_chunks {
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(c_base.add(pf + 64).cast());
                }
            }
            let (v0, v1) = load_chunk_avx512::<K>(c_base.add(ch * ch_b), ch + 1 == n_chunks);
            let w0 = decode_64_avx512::<K, GAUSS>(
                v0,
                v1,
                _mm512_load_si512(table.perm_lo[0].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[0].as_ptr().cast()),
                _mm512_load_si512(table.perm_lo[1].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[1].as_ptr().cast()),
                v_shift,
                v_mask,
                v_mul,
                v_even,
                v_odd,
                lut0,
                lut1,
                lut2,
                lut3,
            );
            let w1 = decode_64_avx512::<K, GAUSS>(
                v0,
                v1,
                _mm512_load_si512(table.perm_lo[2].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[2].as_ptr().cast()),
                _mm512_load_si512(table.perm_lo[3].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[3].as_ptr().cast()),
                v_shift,
                v_mask,
                v_mul,
                v_even,
                v_odd,
                lut0,
                lut1,
                lut2,
                lut3,
            );
            let w2 = decode_64_avx512::<K, GAUSS>(
                v0,
                v1,
                _mm512_load_si512(table.perm_lo[4].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[4].as_ptr().cast()),
                _mm512_load_si512(table.perm_lo[5].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[5].as_ptr().cast()),
                v_shift,
                v_mask,
                v_mul,
                v_even,
                v_odd,
                lut0,
                lut1,
                lut2,
                lut3,
            );
            let w3 = decode_64_avx512::<K, GAUSS>(
                v0,
                v1,
                _mm512_load_si512(table.perm_lo[6].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[6].as_ptr().cast()),
                _mm512_load_si512(table.perm_lo[7].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[7].as_ptr().cast()),
                v_shift,
                v_mask,
                v_mul,
                v_even,
                v_odd,
                lut0,
                lut1,
                lut2,
                lut3,
            );
            let w_sc_rms = f16_le_to_f32_f16c(s_base.add(ch * 2)) * inv_rms;
            let x_off = ch * 256;

            let mut j = 0usize;
            while j + 4 <= m {
                let q0 = &*qxs[j];
                let q1 = &*qxs[j + 1];
                let q2 = &*qxs[j + 2];
                let q3 = &*qxs[j + 3];
                let p0 = q0.x_i8.as_ptr().add(x_off);
                let p1 = q1.x_i8.as_ptr().add(x_off);
                let p2 = q2.x_i8.as_ptr().add(x_off);
                let p3 = q3.x_i8.as_ptr().add(x_off);

                let mut a0 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(p0.cast()));
                let mut a1 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(p1.cast()));
                let mut a2 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(p2.cast()));
                let mut a3 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(p3.cast()));

                a0 = _mm512_dpbusd_epi32(a0, w1, _mm512_loadu_si512(p0.add(64).cast()));
                a1 = _mm512_dpbusd_epi32(a1, w1, _mm512_loadu_si512(p1.add(64).cast()));
                a2 = _mm512_dpbusd_epi32(a2, w1, _mm512_loadu_si512(p2.add(64).cast()));
                a3 = _mm512_dpbusd_epi32(a3, w1, _mm512_loadu_si512(p3.add(64).cast()));

                a0 = _mm512_dpbusd_epi32(a0, w2, _mm512_loadu_si512(p0.add(128).cast()));
                a1 = _mm512_dpbusd_epi32(a1, w2, _mm512_loadu_si512(p1.add(128).cast()));
                a2 = _mm512_dpbusd_epi32(a2, w2, _mm512_loadu_si512(p2.add(128).cast()));
                a3 = _mm512_dpbusd_epi32(a3, w2, _mm512_loadu_si512(p3.add(128).cast()));

                a0 = _mm512_dpbusd_epi32(a0, w3, _mm512_loadu_si512(p0.add(192).cast()));
                a1 = _mm512_dpbusd_epi32(a1, w3, _mm512_loadu_si512(p1.add(192).cast()));
                a2 = _mm512_dpbusd_epi32(a2, w3, _mm512_loadu_si512(p2.add(192).cast()));
                a3 = _mm512_dpbusd_epi32(a3, w3, _mm512_loadu_si512(p3.add(192).cast()));

                let d0 = _mm512_reduce_add_epi32(a0) - 128 * q0.x_sums[ch];
                let d1 = _mm512_reduce_add_epi32(a1) - 128 * q1.x_sums[ch];
                let d2 = _mm512_reduce_add_epi32(a2) - 128 * q2.x_sums[ch];
                let d3 = _mm512_reduce_add_epi32(a3) - 128 * q3.x_sums[ch];

                out[j] += (d0 as f32) * (w_sc_rms * q0.x_scales[ch]);
                out[j + 1] += (d1 as f32) * (w_sc_rms * q1.x_scales[ch]);
                out[j + 2] += (d2 as f32) * (w_sc_rms * q2.x_scales[ch]);
                out[j + 3] += (d3 as f32) * (w_sc_rms * q3.x_scales[ch]);
                j += 4;
            }
            while j < m {
                let qj = &*qxs[j];
                let pj = qj.x_i8.as_ptr().add(x_off);
                let mut aj =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, _mm512_loadu_si512(pj.cast()));
                aj = _mm512_dpbusd_epi32(aj, w1, _mm512_loadu_si512(pj.add(64).cast()));
                aj = _mm512_dpbusd_epi32(aj, w2, _mm512_loadu_si512(pj.add(128).cast()));
                aj = _mm512_dpbusd_epi32(aj, w3, _mm512_loadu_si512(pj.add(192).cast()));
                let dj = _mm512_reduce_add_epi32(aj) - 128 * qj.x_sums[ch];
                out[j] += (dj as f32) * (w_sc_rms * qj.x_scales[ch]);
                j += 1;
            }
        }
    }
}

/// Decodes TWO contiguous `T16` weight rows ONCE and dots both against `M` (`2..=6`) tokens
/// simultaneously via AVX-512 VNNI+VBMI2, sharing permute tables & activation loads and doubling
/// DDR5 memory-level parallelism during DSpark verify batches.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_lines,
    reason = "2-row M-token AVX-512 micro-kernel keeping all decode constants and Gaussian LUTs in ZMM registers"
)]
unsafe fn dot_t16_2rows_multi_avx512_km<const K: usize, const M: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_dpbusd_epi32, _mm512_load_si512, _mm512_loadu_si512,
        _mm512_reduce_add_epi32, _mm512_set1_epi16, _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;

    // SAFETY: caller guarantees `qxs[0..M]` are valid and share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_c >= n_chunks * ch_b);
    assert!(row_s >= n_chunks * 2);
    assert!(codes_2.len() >= 2 * row_c);
    assert!(scales_2.len() >= 2 * row_s);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let r0 = codes_2.as_ptr();
        let r1 = r0.add(row_c);
        let s0 = scales_2.as_ptr();
        let s1 = s0.add(row_s);
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let mut acc_f32_0 = [0.0_f32; M];
        let mut acc_f32_1 = [0.0_f32; M];

        for ch in 0..n_chunks {
            let off = ch * ch_b;
            let is_last = ch + 1 == n_chunks;
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(r0.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r1.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(r0.add(pf + 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(r1.add(pf + 64).cast());
                }
            }
            let (c0a, c0b) = load_chunk_avx512::<K>(r0.add(off), is_last);
            let (c1a, c1b) = load_chunk_avx512::<K>(r1.add(off), is_last);
            let mut a0 = [_mm512_setzero_si512(); M];
            let mut a1 = [_mm512_setzero_si512(); M];
            let x_off = ch * 256;

            for q in 0..4 {
                let pl0 = _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast());
                let ph0 = _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast());
                let pl1 = _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast());
                let ph1 = _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast());
                let w0 = decode_64_avx512::<K, GAUSS>(
                    c0a, c0b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3,
                );
                let w1 = decode_64_avx512::<K, GAUSS>(
                    c1a, c1b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3,
                );
                let q_off = x_off + q * 64;
                for j in 0..M {
                    let x_vec = _mm512_loadu_si512(x_bases[j].add(q_off).cast());
                    a0[j] = _mm512_dpbusd_epi32(a0[j], w0, x_vec);
                    a1[j] = _mm512_dpbusd_epi32(a1[j], w1, x_vec);
                }
            }

            let sc_off = ch * 2;
            let w0_sc_rms = f16_le_to_f32_f16c(s0.add(sc_off)) * inv_rms;
            let w1_sc_rms = f16_le_to_f32_f16c(s1.add(sc_off)) * inv_rms;
            let mut j = 0usize;
            while j + 2 <= M {
                let sums = reduce4_i32_avx512(a0[j], a1[j], a0[j + 1], a1[j + 1]);
                let qa = &*qxs[j];
                let qb = &*qxs[j + 1];
                let bias_a = 128 * qa.x_sums[ch];
                let bias_b = 128 * qb.x_sums[ch];
                let xsc_a = qa.x_scales[ch];
                let xsc_b = qb.x_scales[ch];
                acc_f32_0[j] += ((sums[0] - bias_a) as f32) * (w0_sc_rms * xsc_a);
                acc_f32_1[j] += ((sums[1] - bias_a) as f32) * (w1_sc_rms * xsc_a);
                acc_f32_0[j + 1] += ((sums[2] - bias_b) as f32) * (w0_sc_rms * xsc_b);
                acc_f32_1[j + 1] += ((sums[3] - bias_b) as f32) * (w1_sc_rms * xsc_b);
                j += 2;
            }
            if j < M {
                let qx = &*qxs[j];
                let bias = 128 * qx.x_sums[ch];
                let x_sc = qx.x_scales[ch];
                let d0 = _mm512_reduce_add_epi32(a0[j]) - bias;
                let d1 = _mm512_reduce_add_epi32(a1[j]) - bias;
                acc_f32_0[j] += (d0 as f32) * (w0_sc_rms * x_sc);
                acc_f32_1[j] += (d1 as f32) * (w1_sc_rms * x_sc);
            }
        }
        out0[..M].copy_from_slice(&acc_f32_0);
        out1[..M].copy_from_slice(&acc_f32_1);
    }
}

/// Decodes TWO contiguous `T16` weight chunks (2 x 256 weights = 8 ZMMs) ONCE and dots both
/// against arbitrary `m = qxs.len()` (`m >= 7`) tokens, sharing activation loads across both rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_lines,
    reason = "2-row arbitrary-M AVX-512 single-decode-per-chunk GEMM micro-kernel"
)]
unsafe fn dot_t16_2rows_multi_avx512_large_k<const K: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_dpbusd_epi32, _mm512_load_si512, _mm512_loadu_si512,
        _mm512_reduce_add_epi32, _mm512_set1_epi16, _mm512_setzero_si512,
    };

    let ch_b = Avx512Const::<K>::CH_B;
    let table = &Avx512Const::<K>::TABLE;
    let m = qxs.len();
    // SAFETY: caller guarantees `m >= 1` and all pointers in `qxs` share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_c >= n_chunks * ch_b);
    assert!(row_s >= n_chunks * 2);
    assert!(codes_2.len() >= 2 * row_c);
    assert!(scales_2.len() >= 2 * row_s);
    out0[..m].fill(0.0);
    out1[..m].fill(0.0);

    // SAFETY: bounds verified above; `table`, `AVX512_PERM_*`, and `AVX512_GAUSS_LUT_U8` are 64-byte aligned.
    unsafe {
        let v_shift = _mm512_load_si512(table.shift.as_ptr().cast());
        let v_mask = _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF });
        let v_mul = _mm512_set1_epi16(0x9597_u16.cast_signed());
        let v_even = _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast());
        let v_odd = _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast());
        let lut0 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast());
        let lut1 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast());
        let lut2 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast());
        let lut3 = _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast());
        let inv_rms = if GAUSS == 0 {
            T16_INV_RMS_F32
        } else {
            T16_GAUSS_INV_RMS_F32
        };

        let r0 = codes_2.as_ptr();
        let r1 = r0.add(row_c);
        let s0 = scales_2.as_ptr();
        let s1 = s0.add(row_s);

        for ch in 0..n_chunks {
            let off = ch * ch_b;
            let is_last = ch + 1 == n_chunks;
            if ch + 2 < n_chunks {
                let pf = (ch + 2) * ch_b;
                _mm_prefetch::<_MM_HINT_T0>(r0.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r1.add(pf).cast());
                if K >= 5 {
                    _mm_prefetch::<_MM_HINT_T0>(r0.add(pf + 64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(r1.add(pf + 64).cast());
                }
            }
            let (c0a, c0b) = load_chunk_avx512::<K>(r0.add(off), is_last);
            let (c1a, c1b) = load_chunk_avx512::<K>(r1.add(off), is_last);

            let mut w0 = [_mm512_setzero_si512(); 4];
            let mut w1 = [_mm512_setzero_si512(); 4];
            for q in 0..4 {
                let pl0 = _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast());
                let ph0 = _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast());
                let pl1 = _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast());
                let ph1 = _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast());
                w0[q] = decode_64_avx512::<K, GAUSS>(
                    c0a, c0b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3,
                );
                w1[q] = decode_64_avx512::<K, GAUSS>(
                    c1a, c1b, pl0, ph0, pl1, ph1, v_shift, v_mask, v_mul, v_even, v_odd, lut0,
                    lut1, lut2, lut3,
                );
            }

            let sc_off = ch * 2;
            let w0_sc_rms = f16_le_to_f32_f16c(s0.add(sc_off)) * inv_rms;
            let w1_sc_rms = f16_le_to_f32_f16c(s1.add(sc_off)) * inv_rms;
            let x_off = ch * 256;

            let mut j = 0usize;
            while j + 2 <= m {
                let qa = &*qxs[j];
                let qb = &*qxs[j + 1];
                let pa = qa.x_i8.as_ptr().add(x_off);
                let pb = qb.x_i8.as_ptr().add(x_off);

                let xa0 = _mm512_loadu_si512(pa.cast());
                let xb0 = _mm512_loadu_si512(pb.cast());
                let mut a0_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0[0], xa0);
                let mut a1_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1[0], xa0);
                let mut a0_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0[0], xb0);
                let mut a1_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1[0], xb0);

                for q in 1..4 {
                    let xa = _mm512_loadu_si512(pa.add(q * 64).cast());
                    let xb = _mm512_loadu_si512(pb.add(q * 64).cast());
                    a0_a = _mm512_dpbusd_epi32(a0_a, w0[q], xa);
                    a1_a = _mm512_dpbusd_epi32(a1_a, w1[q], xa);
                    a0_b = _mm512_dpbusd_epi32(a0_b, w0[q], xb);
                    a1_b = _mm512_dpbusd_epi32(a1_b, w1[q], xb);
                }

                let sums = reduce4_i32_avx512(a0_a, a1_a, a0_b, a1_b);
                let bias_a = 128 * qa.x_sums[ch];
                let bias_b = 128 * qb.x_sums[ch];
                let xsc_a = qa.x_scales[ch];
                let xsc_b = qb.x_scales[ch];
                out0[j] += ((sums[0] - bias_a) as f32) * (w0_sc_rms * xsc_a);
                out1[j] += ((sums[1] - bias_a) as f32) * (w1_sc_rms * xsc_a);
                out0[j + 1] += ((sums[2] - bias_b) as f32) * (w0_sc_rms * xsc_b);
                out1[j + 1] += ((sums[3] - bias_b) as f32) * (w1_sc_rms * xsc_b);
                j += 2;
            }
            if j < m {
                let qj = &*qxs[j];
                let pj = qj.x_i8.as_ptr().add(x_off);
                let mut a0 = _mm512_setzero_si512();
                let mut a1 = _mm512_setzero_si512();
                for q in 0..4 {
                    let x = _mm512_loadu_si512(pj.add(q * 64).cast());
                    a0 = _mm512_dpbusd_epi32(a0, w0[q], x);
                    a1 = _mm512_dpbusd_epi32(a1, w1[q], x);
                }
                let bias = 128 * qj.x_sums[ch];
                let xsc = qj.x_scales[ch];
                out0[j] += ((_mm512_reduce_add_epi32(a0) - bias) as f32) * (w0_sc_rms * xsc);
                out1[j] += ((_mm512_reduce_add_epi32(a1) - bias) as f32) * (w1_sc_rms * xsc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_multi_avx512_k<const K: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match qxs.len() {
            0 => {}
            1 => out[0] = dot_t16_row_avx512_k::<K, GAUSS>(row_codes, row_scales_le, &*qxs[0]),
            2 => dot_t16_row_multi_avx512_km::<K, 2, GAUSS>(row_codes, row_scales_le, qxs, out),
            3 => dot_t16_row_multi_avx512_km::<K, 3, GAUSS>(row_codes, row_scales_le, qxs, out),
            4 => dot_t16_row_multi_avx512_km::<K, 4, GAUSS>(row_codes, row_scales_le, qxs, out),
            5 => dot_t16_row_multi_avx512_km::<K, 5, GAUSS>(row_codes, row_scales_le, qxs, out),
            6 => dot_t16_row_multi_avx512_km::<K, 6, GAUSS>(row_codes, row_scales_le, qxs, out),
            _ => dot_t16_row_multi_avx512_large_k::<K, GAUSS>(row_codes, row_scales_le, qxs, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_2rows_multi_avx512_k<const K: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match qxs.len() {
            0 => {}
            1 => {
                out0[0] = dot_t16_row_avx512_k::<K, GAUSS>(
                    &codes_2[..row_c],
                    &scales_2[..row_s],
                    &*qxs[0],
                );
                out1[0] = dot_t16_row_avx512_k::<K, GAUSS>(
                    &codes_2[row_c..2 * row_c],
                    &scales_2[row_s..2 * row_s],
                    &*qxs[0],
                );
            }
            2 => dot_t16_2rows_multi_avx512_km::<K, 2, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            3 => dot_t16_2rows_multi_avx512_km::<K, 3, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            4 => dot_t16_2rows_multi_avx512_km::<K, 4, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            5 => dot_t16_2rows_multi_avx512_km::<K, 5, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            6 => dot_t16_2rows_multi_avx512_km::<K, 6, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            _ => dot_t16_2rows_multi_avx512_large_k::<K, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_multi_avx512_dispatch_g<const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match k_bits {
            2 => dot_t16_row_multi_avx512_k::<2, GAUSS>(row_codes, row_scales_le, qxs, out),
            3 => dot_t16_row_multi_avx512_k::<3, GAUSS>(row_codes, row_scales_le, qxs, out),
            4 => dot_t16_row_multi_avx512_k::<4, GAUSS>(row_codes, row_scales_le, qxs, out),
            5 => dot_t16_row_multi_avx512_k::<5, GAUSS>(row_codes, row_scales_le, qxs, out),
            6 => dot_t16_row_multi_avx512_k::<6, GAUSS>(row_codes, row_scales_le, qxs, out),
            7 => dot_t16_row_multi_avx512_k::<7, GAUSS>(row_codes, row_scales_le, qxs, out),
            8 => dot_t16_row_multi_avx512_k::<8, GAUSS>(row_codes, row_scales_le, qxs, out),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_row_multi_avx512_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    gauss_mode: u8,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match gauss_mode {
            1 => {
                dot_t16_row_multi_avx512_dispatch_g::<1>(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    qxs,
                    out,
                );
            }
            2 => {
                dot_t16_row_multi_avx512_dispatch_g::<2>(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    qxs,
                    out,
                );
            }
            _ => {
                dot_t16_row_multi_avx512_dispatch_g::<0>(
                    row_codes,
                    row_scales_le,
                    k_bits,
                    qxs,
                    out,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_arguments,
    reason = "2-row multi-token AVX-512 K-bit dispatcher"
)]
unsafe fn dot_t16_2rows_multi_avx512_dispatch_g<const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match k_bits {
            2 => dot_t16_2rows_multi_avx512_k::<2, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            3 => dot_t16_2rows_multi_avx512_k::<3, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            4 => dot_t16_2rows_multi_avx512_k::<4, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            5 => dot_t16_2rows_multi_avx512_k::<5, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            6 => dot_t16_2rows_multi_avx512_k::<6, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            7 => dot_t16_2rows_multi_avx512_k::<7, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            8 => dot_t16_2rows_multi_avx512_k::<8, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_arguments,
    reason = "2-row multi-token AVX-512 K-bit + Gaussian dispatcher"
)]
unsafe fn dot_t16_2rows_multi_avx512_dispatch(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    gauss_mode: u8,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VBMI2/VNNI/F16C and valid `qxs` pointers.
    unsafe {
        match gauss_mode {
            1 => dot_t16_2rows_multi_avx512_dispatch_g::<1>(
                codes_2, scales_2, row_c, row_s, k_bits, qxs, out0, out1,
            ),
            2 => dot_t16_2rows_multi_avx512_dispatch_g::<2>(
                codes_2, scales_2, row_c, row_s, k_bits, qxs, out0, out1,
            ),
            _ => dot_t16_2rows_multi_avx512_dispatch_g::<0>(
                codes_2, scales_2, row_c, row_s, k_bits, qxs, out0, out1,
            ),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_4rows_avx512_dispatch_g<const GAUSS: u8>(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    qx: &T16QuantInput,
) -> [f32; 4] {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VNNI.
    unsafe {
        match k_bits {
            2 => dot_t16_4rows_avx512_k::<2, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            3 => dot_t16_4rows_avx512_k::<3, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            4 => dot_t16_4rows_avx512_k::<4, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            5 => dot_t16_4rows_avx512_k::<5, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            6 => dot_t16_4rows_avx512_k::<6, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            7 => dot_t16_4rows_avx512_k::<7, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            8 => dot_t16_4rows_avx512_k::<8, GAUSS>(codes_4, scales_4, row_c, row_s, qx),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_t16_4rows_avx512_dispatch(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    gauss_mode: u8,
    qx: &T16QuantInput,
) -> [f32; 4] {
    // SAFETY: caller verified AVX-512F/BW/VBMI/VNNI.
    unsafe {
        match gauss_mode {
            1 => dot_t16_4rows_avx512_dispatch_g::<1>(codes_4, scales_4, row_c, row_s, k_bits, qx),
            2 => dot_t16_4rows_avx512_dispatch_g::<2>(codes_4, scales_4, row_c, row_s, k_bits, qx),
            _ => dot_t16_4rows_avx512_dispatch_g::<0>(codes_4, scales_4, row_c, row_s, k_bits, qx),
        }
    }
}

// ===========================================================================
// aarch64 NEON (+ dotprod) Fast Path (`group_shift == 8`, `K in 2..=8`)
// ===========================================================================

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_aarch64_dotprod() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// Compile-time NEON shuffle & shift tables for one 16-weight block.
///
/// Every 16-weight block `blk in 0..16` starts at exact byte `blk * K` (`8 * blk * K` bits)
/// and spans at most 10 bytes (fits in a single 16-byte `uint8x16_t` window), so these tables
/// are completely invariant across all 16 blocks, all chunks, and all rows.
#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct T16NeonTable {
    tbl_lo_0: [u8; 16],
    tbl_lo_1: [u8; 16],
    tbl_b2_0: [u8; 16],
    tbl_b2_1: [u8; 16],
    neg_shift_0: [i16; 8],
    neg_shift_1: [i16; 8],
    has_bit7_0: bool,
    has_bit7_1: bool,
}

#[cfg(target_arch = "aarch64")]
impl T16NeonTable {
    const fn new(k: usize) -> Self {
        let k_lo = k / 2;
        let mut tbl_lo_0 = [0u8; 16];
        let mut tbl_lo_1 = [0u8; 16];
        let mut tbl_b2_0 = [0xFFu8; 16];
        let mut tbl_b2_1 = [0xFFu8; 16];
        let mut neg_shift_0 = [0i16; 8];
        let mut neg_shift_1 = [0i16; 8];
        let mut has_bit7_0 = false;
        let mut has_bit7_1 = false;

        let mut i = 0usize;
        while i < 8 {
            let pos = (i / 2) * k + (i & 1) * k_lo;
            let byte_idx = (pos >> 3) as u8;
            let bit_off = i16::from_le_bytes([(pos & 7) as u8, 0]);
            tbl_lo_0[2 * i] = byte_idx;
            tbl_lo_0[2 * i + 1] = byte_idx + 1;
            neg_shift_0[i] = -bit_off;
            if bit_off == 7 {
                tbl_b2_0[2 * i] = byte_idx + 2;
                has_bit7_0 = true;
            }
            i += 1;
        }
        let mut j = 0usize;
        while j < 8 {
            let t = 8 + j;
            let pos = (t / 2) * k + (t & 1) * k_lo;
            let byte_idx = (pos >> 3) as u8;
            let bit_off = i16::from_le_bytes([(pos & 7) as u8, 0]);
            tbl_lo_1[2 * j] = byte_idx;
            tbl_lo_1[2 * j + 1] = byte_idx + 1;
            neg_shift_1[j] = -bit_off;
            if bit_off == 7 {
                tbl_b2_1[2 * j] = byte_idx + 2;
                has_bit7_1 = true;
            }
            j += 1;
        }
        Self {
            tbl_lo_0,
            tbl_lo_1,
            tbl_b2_0,
            tbl_b2_1,
            neg_shift_0,
            neg_shift_1,
            has_bit7_0,
            has_bit7_1,
        }
    }
}

#[cfg(target_arch = "aarch64")]
struct NeonConst<const K: usize>;

#[cfg(target_arch = "aarch64")]
impl<const K: usize> NeonConst<K> {
    const CH_B: usize = 16 * K;
    const DIRECT_BLOCKS: usize = (Self::CH_B - 16) / K + 1;
    const TABLE: T16NeonTable = T16NeonTable::new(K);
    const HAS_BIT7_0: bool = Self::TABLE.has_bit7_0;
    const HAS_BIT7_1: bool = Self::TABLE.has_bit7_1;
}

/// Decodes 16 signed `i8` `T16` weights from a 16-byte window `win`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "hot inline NEON micro-kernel keeping all shuffle/shift tables in vector registers"
)]
unsafe fn decode_16_neon<const K: usize>(
    win: std::arch::aarch64::uint8x16_t,
    tbl_lo_0: std::arch::aarch64::uint8x16_t,
    tbl_lo_1: std::arch::aarch64::uint8x16_t,
    tbl_b2_0: std::arch::aarch64::uint8x16_t,
    tbl_b2_1: std::arch::aarch64::uint8x16_t,
    neg_sh_0: std::arch::aarch64::int16x8_t,
    neg_sh_1: std::arch::aarch64::int16x8_t,
    v_mask: std::arch::aarch64::uint16x8_t,
    v_mul: std::arch::aarch64::uint16x8_t,
    v_0x80: std::arch::aarch64::uint8x16_t,
) -> std::arch::aarch64::int8x16_t {
    use std::arch::aarch64::{
        vandq_u16, veorq_u8, vmulq_u16, vorrq_u16, vqtbl1q_u8, vreinterpretq_s8_u8,
        vreinterpretq_u8_u16, vreinterpretq_u16_u8, vrhaddq_u8, vshlq_n_u16, vshlq_u16, vuzp1q_u8,
        vuzp2q_u8,
    };

    // SAFETY: NEON is baseline on all aarch64 targets.
    unsafe {
        let mut s0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, tbl_lo_0)), neg_sh_0);
        if NeonConst::<K>::HAS_BIT7_0 {
            let ex0 = vreinterpretq_u16_u8(vqtbl1q_u8(win, tbl_b2_0));
            s0 = vorrq_u16(s0, vshlq_n_u16::<9>(ex0));
        }
        let h0 = vmulq_u16(vandq_u16(s0, v_mask), v_mul);

        let mut s1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, tbl_lo_1)), neg_sh_1);
        if NeonConst::<K>::HAS_BIT7_1 {
            let ex1 = vreinterpretq_u16_u8(vqtbl1q_u8(win, tbl_b2_1));
            s1 = vorrq_u16(s1, vshlq_n_u16::<9>(ex1));
        }
        let h1 = vmulq_u16(vandq_u16(s1, v_mask), v_mul);

        let h0_b = vreinterpretq_u8_u16(h0);
        let h1_b = vreinterpretq_u8_u16(h1);
        let b_lo = vuzp1q_u8(h0_b, h1_b);
        let b_hi = vuzp2q_u8(h0_b, h1_b);
        let w_u8 = vrhaddq_u8(b_lo, b_hi);
        vreinterpretq_s8_u8(veorq_u8(w_u8, v_0x80))
    }
}

/// Extracts the 16-byte circular wrap window starting at offset `off in 1..16` from `cb_ptr`
/// (`[cb[CH_B-16..CH_B], cb[0..16]]`) using branchless `vqtbl2q_u8` (zero stack stores, zero
/// store-forwarding stalls, minimal live register pressure).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_wrap_win_neon<const K: usize>(
    cb_ptr: *const u8,
    off: usize,
) -> std::arch::aarch64::uint8x16_t {
    use std::arch::aarch64::{uint8x16x2_t, vaddq_u8, vdupq_n_u8, vld1q_u8, vqtbl2q_u8};
    const IOTA: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: `cb_ptr` has `16 * K >= 32` valid bytes; NEON is baseline on aarch64.
    unsafe {
        let tail_lo = vld1q_u8(cb_ptr.add(NeonConst::<K>::CH_B - 16));
        let head_hi = vld1q_u8(cb_ptr);
        let idx = vaddq_u8(vld1q_u8(IOTA.as_ptr()), vdupq_n_u8(off as u8));
        vqtbl2q_u8(uint8x16x2_t(tail_lo, head_hi), idx)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::incompatible_msrv,
    reason = "aarch64 dotprod vdotq_s32 is runtime-dispatched and available on current Rust"
)]
unsafe fn dot_t16_row_neon_dotprod_k<const K: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qx: &T16QuantInput,
) -> f32 {
    use std::arch::aarch64::{
        vaddvq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vld1q_s8, vld1q_s16, vld1q_u8,
    };

    let ch_b = NeonConst::<K>::CH_B;
    let direct_blocks = NeonConst::<K>::DIRECT_BLOCKS;
    let table = &NeonConst::<K>::TABLE;

    let n_chunks = qx.n_chunks;
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);
    assert!(qx.x_i8.len() >= n_chunks * 256);

    // SAFETY: bounds verified above; target_feature enables NEON + dotprod.
    unsafe {
        let tbl_lo_0 = vld1q_u8(table.tbl_lo_0.as_ptr());
        let tbl_lo_1 = vld1q_u8(table.tbl_lo_1.as_ptr());
        let tbl_b2_0 = vld1q_u8(table.tbl_b2_0.as_ptr());
        let tbl_b2_1 = vld1q_u8(table.tbl_b2_1.as_ptr());
        let neg_sh_0 = vld1q_s16(table.neg_shift_0.as_ptr());
        let neg_sh_1 = vld1q_s16(table.neg_shift_1.as_ptr());
        let v_mask = vdupq_n_u16(0x03FF);
        let v_mul = vdupq_n_u16(0x9597);
        let v_0x80 = vdupq_n_u8(0x80);

        let c_base = row_codes.as_ptr();
        let x_base = qx.x_i8.as_ptr();
        let mut acc_f32 = 0.0_f32;

        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let cb_ptr = c_base.add(ch * ch_b);
            let x_ptr = x_base.add(ch * 256);
            let mut acc = vdupq_n_s32(0);

            for blk in 0..direct_blocks {
                let win = vld1q_u8(cb_ptr.add(blk * K));
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                acc = vdotq_s32(acc, w_i8, x_i8);
            }

            for blk in direct_blocks..16 {
                let off = blk * K - (ch_b - 16);
                let win = load_wrap_win_neon::<K>(cb_ptr, off);
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                acc = vdotq_s32(acc, w_i8, x_i8);
            }

            let dot = vaddvq_s32(acc);
            let sc_off = ch * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            acc_f32 += (dot as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
        }
        acc_f32
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::incompatible_msrv,
    clippy::too_many_lines,
    reason = "4-row unrolled aarch64 dotprod GEMV kernel"
)]
unsafe fn dot_t16_4rows_neon_dotprod_k<const K: usize>(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    qx: &T16QuantInput,
) -> [f32; 4] {
    use std::arch::aarch64::{
        vaddvq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vld1q_s8, vld1q_s16, vld1q_u8,
    };

    let ch_b = NeonConst::<K>::CH_B;
    let direct_blocks = NeonConst::<K>::DIRECT_BLOCKS;
    let table = &NeonConst::<K>::TABLE;

    let n_chunks = qx.n_chunks;
    assert!(row_c >= n_chunks * ch_b);
    assert!(row_s >= n_chunks * 2);
    assert!(codes_4.len() >= 4 * row_c);
    assert!(scales_4.len() >= 4 * row_s);
    assert!(qx.x_i8.len() >= n_chunks * 256);

    // SAFETY: bounds verified above; target_feature enables NEON + dotprod.
    unsafe {
        let tbl_lo_0 = vld1q_u8(table.tbl_lo_0.as_ptr());
        let tbl_lo_1 = vld1q_u8(table.tbl_lo_1.as_ptr());
        let tbl_b2_0 = vld1q_u8(table.tbl_b2_0.as_ptr());
        let tbl_b2_1 = vld1q_u8(table.tbl_b2_1.as_ptr());
        let neg_sh_0 = vld1q_s16(table.neg_shift_0.as_ptr());
        let neg_sh_1 = vld1q_s16(table.neg_shift_1.as_ptr());
        let v_mask = vdupq_n_u16(0x03FF);
        let v_mul = vdupq_n_u16(0x9597);
        let v_0x80 = vdupq_n_u8(0x80);

        let r0 = codes_4.as_ptr();
        let r1 = r0.add(row_c);
        let r2 = r0.add(2 * row_c);
        let r3 = r0.add(3 * row_c);
        let x_base = qx.x_i8.as_ptr();
        let mut out = [0.0_f32; 4];

        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let off = ch * ch_b;
            let c0 = r0.add(off);
            let c1 = r1.add(off);
            let c2 = r2.add(off);
            let c3 = r3.add(off);
            let x_ptr = x_base.add(ch * 256);

            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);

            for blk in 0..direct_blocks {
                let b_off = blk * K;
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                let w0 = decode_16_neon::<K>(
                    vld1q_u8(c0.add(b_off)),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w1 = decode_16_neon::<K>(
                    vld1q_u8(c1.add(b_off)),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w2 = decode_16_neon::<K>(
                    vld1q_u8(c2.add(b_off)),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w3 = decode_16_neon::<K>(
                    vld1q_u8(c3.add(b_off)),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                a0 = vdotq_s32(a0, w0, x_i8);
                a1 = vdotq_s32(a1, w1, x_i8);
                a2 = vdotq_s32(a2, w2, x_i8);
                a3 = vdotq_s32(a3, w3, x_i8);
            }

            for blk in direct_blocks..16 {
                let w_off = blk * K - (ch_b - 16);
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                let w0 = decode_16_neon::<K>(
                    load_wrap_win_neon::<K>(c0, w_off),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w1 = decode_16_neon::<K>(
                    load_wrap_win_neon::<K>(c1, w_off),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w2 = decode_16_neon::<K>(
                    load_wrap_win_neon::<K>(c2, w_off),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                let w3 = decode_16_neon::<K>(
                    load_wrap_win_neon::<K>(c3, w_off),
                    tbl_lo_0,
                    tbl_lo_1,
                    tbl_b2_0,
                    tbl_b2_1,
                    neg_sh_0,
                    neg_sh_1,
                    v_mask,
                    v_mul,
                    v_0x80,
                );
                a0 = vdotq_s32(a0, w0, x_i8);
                a1 = vdotq_s32(a1, w1, x_i8);
                a2 = vdotq_s32(a2, w2, x_i8);
                a3 = vdotq_s32(a3, w3, x_i8);
            }

            let sc_off = ch * 2;
            let accs = [a0, a1, a2, a3];
            for (i, acc_v) in accs.into_iter().enumerate() {
                let dot = vaddvq_s32(acc_v);
                let so = i * row_s + sc_off;
                let w_sc = f16::from_le_bytes([scales_4[so], scales_4[so + 1]]).to_f32();
                out[i] += (dot as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
            }
        }
        out
    }
}

/// Baseline NEON fallback (no `dotprod` extension required: `vmull_s8` + `vpadalq_s16`).
#[cfg(target_arch = "aarch64")]
unsafe fn dot_t16_row_neon_nodot_k<const K: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qx: &T16QuantInput,
) -> f32 {
    use std::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vget_low_s8, vld1q_s8, vld1q_s16,
        vld1q_u8, vmull_high_s8, vmull_s8, vpadalq_s16,
    };

    let ch_b = NeonConst::<K>::CH_B;
    let direct_blocks = NeonConst::<K>::DIRECT_BLOCKS;
    let table = &NeonConst::<K>::TABLE;

    let n_chunks = qx.n_chunks;
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);
    assert!(qx.x_i8.len() >= n_chunks * 256);

    // SAFETY: bounds verified above; NEON is baseline on all aarch64 targets.
    unsafe {
        let tbl_lo_0 = vld1q_u8(table.tbl_lo_0.as_ptr());
        let tbl_lo_1 = vld1q_u8(table.tbl_lo_1.as_ptr());
        let tbl_b2_0 = vld1q_u8(table.tbl_b2_0.as_ptr());
        let tbl_b2_1 = vld1q_u8(table.tbl_b2_1.as_ptr());
        let neg_sh_0 = vld1q_s16(table.neg_shift_0.as_ptr());
        let neg_sh_1 = vld1q_s16(table.neg_shift_1.as_ptr());
        let v_mask = vdupq_n_u16(0x03FF);
        let v_mul = vdupq_n_u16(0x9597);
        let v_0x80 = vdupq_n_u8(0x80);

        let c_base = row_codes.as_ptr();
        let x_base = qx.x_i8.as_ptr();
        let mut acc_f32 = 0.0_f32;

        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let cb_ptr = c_base.add(ch * ch_b);
            let x_ptr = x_base.add(ch * 256);
            let mut acc = vdupq_n_s32(0);

            for blk in 0..direct_blocks {
                let win = vld1q_u8(cb_ptr.add(blk * K));
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_i8), vget_low_s8(x_i8)));
                acc = vpadalq_s16(acc, vmull_high_s8(w_i8, x_i8));
            }

            for blk in direct_blocks..16 {
                let off = blk * K - (ch_b - 16);
                let win = load_wrap_win_neon::<K>(cb_ptr, off);
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_i8), vget_low_s8(x_i8)));
                acc = vpadalq_s16(acc, vmull_high_s8(w_i8, x_i8));
            }

            let dot = vaddvq_s32(acc);
            let sc_off = ch * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            acc_f32 += (dot as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
        }
        acc_f32
    }
}

#[cfg(target_arch = "aarch64")]
fn dot_t16_row_neon_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qx: &T16QuantInput,
) -> f32 {
    if has_aarch64_dotprod() {
        // SAFETY: runtime feature check verified `dotprod` support.
        unsafe {
            match k_bits {
                2 => dot_t16_row_neon_dotprod_k::<2>(row_codes, row_scales_le, qx),
                3 => dot_t16_row_neon_dotprod_k::<3>(row_codes, row_scales_le, qx),
                4 => dot_t16_row_neon_dotprod_k::<4>(row_codes, row_scales_le, qx),
                5 => dot_t16_row_neon_dotprod_k::<5>(row_codes, row_scales_le, qx),
                6 => dot_t16_row_neon_dotprod_k::<6>(row_codes, row_scales_le, qx),
                7 => dot_t16_row_neon_dotprod_k::<7>(row_codes, row_scales_le, qx),
                8 => dot_t16_row_neon_dotprod_k::<8>(row_codes, row_scales_le, qx),
                _ => dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, 8, qx),
            }
        }
    } else {
        // SAFETY: baseline NEON is always available on aarch64.
        unsafe {
            match k_bits {
                2 => dot_t16_row_neon_nodot_k::<2>(row_codes, row_scales_le, qx),
                3 => dot_t16_row_neon_nodot_k::<3>(row_codes, row_scales_le, qx),
                4 => dot_t16_row_neon_nodot_k::<4>(row_codes, row_scales_le, qx),
                5 => dot_t16_row_neon_nodot_k::<5>(row_codes, row_scales_le, qx),
                6 => dot_t16_row_neon_nodot_k::<6>(row_codes, row_scales_le, qx),
                7 => dot_t16_row_neon_nodot_k::<7>(row_codes, row_scales_le, qx),
                8 => dot_t16_row_neon_nodot_k::<8>(row_codes, row_scales_le, qx),
                _ => dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, 8, qx),
            }
        }
    }
}

/// Decodes ONE packed `T16` row ONCE and dots it against `M` (`2..=5`) quantized tokens
/// simultaneously via `aarch64` NEON `dotprod` (`M` `vdotq_s32`s per decoded 16 weights).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::incompatible_msrv,
    reason = "aarch64 dotprod vdotq_s32 is runtime-dispatched and available on current Rust"
)]
unsafe fn dot_t16_row_multi_neon_dotprod_km<const K: usize, const M: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddvq_s32, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vld1q_s8, vld1q_s16, vld1q_u8,
    };

    let ch_b = NeonConst::<K>::CH_B;
    let direct_blocks = NeonConst::<K>::DIRECT_BLOCKS;
    let table = &NeonConst::<K>::TABLE;

    // SAFETY: caller guarantees `qxs[0..M]` are valid and share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);

    // SAFETY: bounds verified above; target_feature enables NEON + dotprod.
    unsafe {
        let tbl_lo_0 = vld1q_u8(table.tbl_lo_0.as_ptr());
        let tbl_lo_1 = vld1q_u8(table.tbl_lo_1.as_ptr());
        let tbl_b2_0 = vld1q_u8(table.tbl_b2_0.as_ptr());
        let tbl_b2_1 = vld1q_u8(table.tbl_b2_1.as_ptr());
        let neg_sh_0 = vld1q_s16(table.neg_shift_0.as_ptr());
        let neg_sh_1 = vld1q_s16(table.neg_shift_1.as_ptr());
        let v_mask = vdupq_n_u16(0x03FF);
        let v_mul = vdupq_n_u16(0x9597);
        let v_0x80 = vdupq_n_u8(0x80);

        let c_base = row_codes.as_ptr();
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let mut acc_f32 = [0.0_f32; M];

        for ch in 0..n_chunks {
            let cb_ptr = c_base.add(ch * ch_b);
            let x_off = ch * 256;
            let mut accs = [vdupq_n_s32(0); M];

            for blk in 0..direct_blocks {
                let win = vld1q_u8(cb_ptr.add(blk * K));
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let b_off = x_off + blk * 16;
                for j in 0..M {
                    let x_i8 = vld1q_s8(x_bases[j].add(b_off));
                    accs[j] = vdotq_s32(accs[j], w_i8, x_i8);
                }
            }

            for blk in direct_blocks..16 {
                let off = blk * K - (ch_b - 16);
                let win = load_wrap_win_neon::<K>(cb_ptr, off);
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let b_off = x_off + blk * 16;
                for j in 0..M {
                    let x_i8 = vld1q_s8(x_bases[j].add(b_off));
                    accs[j] = vdotq_s32(accs[j], w_i8, x_i8);
                }
            }

            let sc_off = ch * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            for j in 0..M {
                let dot = vaddvq_s32(accs[j]);
                let qx = &*qxs[j];
                let x_sc = qx.x_scales[ch];
                acc_f32[j] += (dot as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
            }
        }
        out[..M].copy_from_slice(&acc_f32);
    }
}

/// Baseline NEON multi-token fallback (no `dotprod` extension required).
#[cfg(target_arch = "aarch64")]
unsafe fn dot_t16_row_multi_neon_nodot_km<const K: usize, const M: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vget_low_s8, vld1q_s8, vld1q_s16,
        vld1q_u8, vmull_high_s8, vmull_s8, vpadalq_s16,
    };

    let ch_b = NeonConst::<K>::CH_B;
    let direct_blocks = NeonConst::<K>::DIRECT_BLOCKS;
    let table = &NeonConst::<K>::TABLE;

    // SAFETY: caller guarantees `qxs[0..M]` are valid and share `n_chunks`.
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b);
    assert!(row_scales_le.len() >= n_chunks * 2);

    // SAFETY: bounds verified above; NEON is baseline on all aarch64 targets.
    unsafe {
        let tbl_lo_0 = vld1q_u8(table.tbl_lo_0.as_ptr());
        let tbl_lo_1 = vld1q_u8(table.tbl_lo_1.as_ptr());
        let tbl_b2_0 = vld1q_u8(table.tbl_b2_0.as_ptr());
        let tbl_b2_1 = vld1q_u8(table.tbl_b2_1.as_ptr());
        let neg_sh_0 = vld1q_s16(table.neg_shift_0.as_ptr());
        let neg_sh_1 = vld1q_s16(table.neg_shift_1.as_ptr());
        let v_mask = vdupq_n_u16(0x03FF);
        let v_mul = vdupq_n_u16(0x9597);
        let v_0x80 = vdupq_n_u8(0x80);

        let c_base = row_codes.as_ptr();
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let mut acc_f32 = [0.0_f32; M];

        for ch in 0..n_chunks {
            let cb_ptr = c_base.add(ch * ch_b);
            let x_off = ch * 256;
            let mut accs = [vdupq_n_s32(0); M];

            for blk in 0..direct_blocks {
                let win = vld1q_u8(cb_ptr.add(blk * K));
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let b_off = x_off + blk * 16;
                for j in 0..M {
                    let x_i8 = vld1q_s8(x_bases[j].add(b_off));
                    accs[j] = vpadalq_s16(accs[j], vmull_s8(vget_low_s8(w_i8), vget_low_s8(x_i8)));
                    accs[j] = vpadalq_s16(accs[j], vmull_high_s8(w_i8, x_i8));
                }
            }

            for blk in direct_blocks..16 {
                let off = blk * K - (ch_b - 16);
                let win = load_wrap_win_neon::<K>(cb_ptr, off);
                let w_i8 = decode_16_neon::<K>(
                    win, tbl_lo_0, tbl_lo_1, tbl_b2_0, tbl_b2_1, neg_sh_0, neg_sh_1, v_mask, v_mul,
                    v_0x80,
                );
                let b_off = x_off + blk * 16;
                for j in 0..M {
                    let x_i8 = vld1q_s8(x_bases[j].add(b_off));
                    accs[j] = vpadalq_s16(accs[j], vmull_s8(vget_low_s8(w_i8), vget_low_s8(x_i8)));
                    accs[j] = vpadalq_s16(accs[j], vmull_high_s8(w_i8, x_i8));
                }
            }

            let sc_off = ch * 2;
            let w_sc =
                f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
            for j in 0..M {
                let dot = vaddvq_s32(accs[j]);
                let qx = &*qxs[j];
                let x_sc = qx.x_scales[ch];
                acc_f32[j] += (dot as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
            }
        }
        out[..M].copy_from_slice(&acc_f32);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_t16_row_multi_neon_k<const K: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
    use_dotprod: bool,
) {
    let mut off = 0usize;
    let m = qxs.len();
    // SAFETY: caller guarantees valid `qxs` pointers; `use_dotprod` matches CPU capability.
    unsafe {
        while off < m {
            let rem = m - off;
            if use_dotprod {
                match rem {
                    1 => {
                        out[off] =
                            dot_t16_row_neon_dotprod_k::<K>(row_codes, row_scales_le, &*qxs[off]);
                        off += 1;
                    }
                    2 => {
                        dot_t16_row_multi_neon_dotprod_km::<K, 2>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 2],
                            &mut out[off..off + 2],
                        );
                        off += 2;
                    }
                    3 => {
                        dot_t16_row_multi_neon_dotprod_km::<K, 3>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 3],
                            &mut out[off..off + 3],
                        );
                        off += 3;
                    }
                    4 => {
                        dot_t16_row_multi_neon_dotprod_km::<K, 4>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 4],
                            &mut out[off..off + 4],
                        );
                        off += 4;
                    }
                    _ => {
                        dot_t16_row_multi_neon_dotprod_km::<K, 5>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 5],
                            &mut out[off..off + 5],
                        );
                        off += 5;
                    }
                }
            } else {
                match rem {
                    1 => {
                        out[off] =
                            dot_t16_row_neon_nodot_k::<K>(row_codes, row_scales_le, &*qxs[off]);
                        off += 1;
                    }
                    2 => {
                        dot_t16_row_multi_neon_nodot_km::<K, 2>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 2],
                            &mut out[off..off + 2],
                        );
                        off += 2;
                    }
                    3 => {
                        dot_t16_row_multi_neon_nodot_km::<K, 3>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 3],
                            &mut out[off..off + 3],
                        );
                        off += 3;
                    }
                    4 => {
                        dot_t16_row_multi_neon_nodot_km::<K, 4>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 4],
                            &mut out[off..off + 4],
                        );
                        off += 4;
                    }
                    _ => {
                        dot_t16_row_multi_neon_nodot_km::<K, 5>(
                            row_codes,
                            row_scales_le,
                            &qxs[off..off + 5],
                            &mut out[off..off + 5],
                        );
                        off += 5;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_t16_row_multi_neon_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    let use_dotprod = has_aarch64_dotprod();
    // SAFETY: caller guarantees valid `qxs` pointers; NEON is baseline on aarch64.
    unsafe {
        match k_bits {
            2 => dot_t16_row_multi_neon_k::<2>(row_codes, row_scales_le, qxs, out, use_dotprod),
            3 => dot_t16_row_multi_neon_k::<3>(row_codes, row_scales_le, qxs, out, use_dotprod),
            4 => dot_t16_row_multi_neon_k::<4>(row_codes, row_scales_le, qxs, out, use_dotprod),
            5 => dot_t16_row_multi_neon_k::<5>(row_codes, row_scales_le, qxs, out, use_dotprod),
            6 => dot_t16_row_multi_neon_k::<6>(row_codes, row_scales_le, qxs, out, use_dotprod),
            7 => dot_t16_row_multi_neon_k::<7>(row_codes, row_scales_le, qxs, out, use_dotprod),
            8 => dot_t16_row_multi_neon_k::<8>(row_codes, row_scales_le, qxs, out, use_dotprod),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn dot_t16_4rows_neon_dispatch(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    qx: &T16QuantInput,
) -> [f32; 4] {
    if has_aarch64_dotprod() {
        // SAFETY: runtime feature check verified `dotprod` support.
        unsafe {
            match k_bits {
                2 => dot_t16_4rows_neon_dotprod_k::<2>(codes_4, scales_4, row_c, row_s, qx),
                3 => dot_t16_4rows_neon_dotprod_k::<3>(codes_4, scales_4, row_c, row_s, qx),
                4 => dot_t16_4rows_neon_dotprod_k::<4>(codes_4, scales_4, row_c, row_s, qx),
                5 => dot_t16_4rows_neon_dotprod_k::<5>(codes_4, scales_4, row_c, row_s, qx),
                6 => dot_t16_4rows_neon_dotprod_k::<6>(codes_4, scales_4, row_c, row_s, qx),
                7 => dot_t16_4rows_neon_dotprod_k::<7>(codes_4, scales_4, row_c, row_s, qx),
                8 => dot_t16_4rows_neon_dotprod_k::<8>(codes_4, scales_4, row_c, row_s, qx),
                _ => unreachable!("T16 K must be in 2..=8"),
            }
        }
    } else {
        let mut out = [0.0_f32; 4];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = dot_t16_row_neon_dispatch(
                &codes_4[i * row_c..(i + 1) * row_c],
                &scales_4[i * row_s..(i + 1) * row_s],
                k_bits,
                qx,
            );
        }
        out
    }
}

// ===========================================================================
// Low-Latency Persistent Spin-Then-Park Worker Pool (`T16CpuPool`)
// ===========================================================================

/// Exact clipped SwiGLU matching `dsv41/cpu.rs` (`silu(min(g, limit)) * clamp(u, -limit, limit)`).
#[inline]
fn clipped_swiglu_f32(g: f32, u: f32, swiglu_limit: f32) -> f32 {
    let g_c = if swiglu_limit > 0.0 {
        g.min(swiglu_limit)
    } else {
        g
    };
    let u_c = if swiglu_limit > 0.0 {
        u.clamp(-swiglu_limit, swiglu_limit)
    } else {
        u
    };
    (g_c / (1.0 + (-g_c).exp())) * u_c
}

/// One `(active_tok, orig_tok_idx, route_weight)` entry attached to a deduplicated expert group.
#[derive(Clone, Copy)]
struct GroupTokenEntry {
    /// Index into `PoolScratch::qxs` (`0..n_active`).
    active_tok: usize,
    /// Original token index into `xs` / `outs_accum` (`tok_idx * d`).
    tok_idx: usize,
    /// Routing weight applied after `W2`.
    weight: f32,
}

/// Deduplicated unique expert for batched multi-token (`DSpark` verify) execution: reads `W1`,
/// `W3`, and `W2` from DDR5 only ONCE even when `entry_len` (`m >= 2`) tokens share the expert.
#[derive(Clone, Copy)]
struct GroupedExpert {
    w1_ptr_key: usize,
    w2_ptr_key: usize,
    w3_ptr_key: usize,
    view: T16HostExpertView<'static>,
    /// Contiguous range `entry_start..entry_start + entry_len` inside `group_entries`, `hiddens`,
    /// and `qhs`.
    entry_start: usize,
    entry_len: usize,
}

/// Type-erased, `Copy` phase descriptor passed to background workers for the duration of a single
/// synchronous barrier (`dispatch_phase` joins all workers before returning or mutating buffers).
#[derive(Clone, Copy)]
enum PhaseJob {
    Idle,
    /// Phase 1 (single token): `W1`/`W3` + clipped SwiGLU across all `num_experts * (inter / 16)`
    /// 16-row cache-line blocks.
    Phase1Single {
        experts_ptr: *const (T16HostExpertView<'static>, f32),
        num_experts: usize,
        qx_ptr: *const T16QuantInput,
        hiddens_ptr: *mut f32,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
    },
    /// Parallel `H_256` + symmetric `i8` quantization across `n_vecs * (dim / 256)` chunks.
    QuantizeChunks {
        src_ptr: *const f32,
        src_stride: usize,
        /// Optional indirection array of length `n_vecs` mapping `v -> src_index` (null = identity).
        src_indices_ptr: *const usize,
        dst_ptr: *mut T16QuantInput,
        n_vecs: usize,
        n_chunks: usize,
    },
    /// Phase 2 (single token): `W2` + weighted accumulate across `d / 16` 16-row blocks.
    Phase2Single {
        experts_ptr: *const (T16HostExpertView<'static>, f32),
        num_experts: usize,
        qhs_ptr: *const T16QuantInput,
        out_accum_ptr: *mut f32,
        d: usize,
        inter: usize,
    },
    /// Phase 1 (grouped multi-token batch): shards `n_groups * (inter / 16)` blocks; for `m > 1`
    /// tokens sharing an expert, reads & decodes each `W1`/`W3` row ONCE across all `m` tokens.
    Phase1Grouped {
        groups_ptr: *const GroupedExpert,
        n_groups: usize,
        entries_ptr: *const GroupTokenEntry,
        group_qx_ptrs: *const *const T16QuantInput,
        qxs_ptr: *const T16QuantInput,
        hiddens_ptr: *mut f32,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
    },
    /// Phase 2 (grouped multi-token batch): shards `d / 16` blocks (disjoint rows across threads,
    /// zero atomics); for `m > 1` tokens sharing an expert, reads & decodes each `W2` row ONCE.
    Phase2Grouped {
        groups_ptr: *const GroupedExpert,
        n_groups: usize,
        entries_ptr: *const GroupTokenEntry,
        group_qh_ptrs: *const *const T16QuantInput,
        qhs_ptr: *const T16QuantInput,
        outs_accum_ptr: *mut f32,
        d: usize,
        inter: usize,
    },
}

// SAFETY: `PhaseJob` only carries raw pointers to slices/buffers owned or borrowed by the
// coordinator thread for the exact duration of `dispatch_phase`, which synchronizes via
// `job_gen` (Release/SeqCst) and `done_count` (Release/Acquire) before returning.
unsafe impl Send for PhaseJob {}
// SAFETY: workers only read shared inputs and write strictly disjoint output ranges.
unsafe impl Sync for PhaseJob {}

/// Shared coordination state between coordinator (worker 0) and background workers (`1..N`).
struct PoolShared {
    num_threads: usize,
    spin_duration: Duration,
    job_gen: AtomicU64,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    parked_count: AtomicUsize,
    job: UnsafeCell<PhaseJob>,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

// SAFETY: `job` is written exclusively by the single coordinator holding `T16CpuPool::scratch`
// before `job_gen` is incremented, and read by workers only between observing `job_gen` and
// incrementing `done_count`.
unsafe impl Sync for PoolShared {}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct SendQuantPtr(*const T16QuantInput);

// SAFETY: only accessed inside `T16CpuPool` scratch under `Mutex<PoolScratch>` during the exact
// lifetime of `qxs`/`qhs` owned by the same `PoolScratch`.
unsafe impl Send for SendQuantPtr {}

/// Reusable per-pool scratch buffers (guarded by `Mutex` so concurrent callers serialize cleanly
/// and steady-state decode performs zero heap allocations).
#[derive(Default)]
struct PoolScratch {
    qxs: Vec<T16QuantInput>,
    hiddens: Vec<f32>,
    qhs: Vec<T16QuantInput>,
    single_views: Vec<(T16HostExpertView<'static>, f32)>,
    grouped_experts: Vec<GroupedExpert>,
    group_entries: Vec<GroupTokenEntry>,
    group_qx_ptrs: Vec<SendQuantPtr>,
    group_qh_ptrs: Vec<SendQuantPtr>,
    staging_entries: Vec<(usize, GroupTokenEntry)>,
    group_cursors: Vec<usize>,
    active_tok_indices: Vec<usize>,
}

/// Software L1 prefetch for the leading cache lines of an upcoming `T16` code row (`x86_64`).
#[inline]
fn prefetch_t16_row_head(codes: &[u8], row_off: usize, row_c: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        if row_off < codes.len() {
            // SAFETY: `_mm_prefetch` is a non-faulting hint; `row_off < codes.len()`.
            unsafe {
                let p = codes.as_ptr().add(row_off);
                _mm_prefetch::<_MM_HINT_T0>(p.cast());
                if row_c > 64 && row_off + 64 < codes.len() {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast());
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (codes, row_off, row_c);
    }
}

/// Software L1 prefetch for the leading cache lines of 4 contiguous `T16` code rows (`x86_64`).
#[inline]
fn prefetch_t16_4rows_head(codes: &[u8], r_start: usize, row_c: usize) {
    for i in 0..4 {
        prefetch_t16_row_head(codes, (r_start + i) * row_c, row_c);
    }
}

/// Ensures `done_count` is still incremented if a worker unwinds unexpectedly.
struct WorkerDoneGuard<'a>(&'a AtomicUsize);
impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Computes the disjoint `[start, end)` range of `total` items assigned to `tid` of `num_threads`.
#[inline]
const fn shard_range(total: usize, tid: usize, num_threads: usize) -> (usize, usize) {
    let start = (total * tid) / num_threads;
    let end = (total * (tid + 1)) / num_threads;
    (start, end)
}

/// Computes 16 contiguous `W1`/`W3` + clipped SwiGLU rows (`r0..r0 + 16`) for one expert.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inner tile helper operating on precomputed row strides"
)]
fn run_phase1_block16(
    exp: &T16HostExpertView<'_>,
    qx: &T16QuantInput,
    hidden_dst: &mut [f32],
    r0: usize,
    w1_row_c: usize,
    w1_row_s: usize,
    w3_row_c: usize,
    w3_row_s: usize,
    swiglu_limit: f32,
) {
    for sub in (0..16).step_by(4) {
        let r = r0 + sub;
        prefetch_t16_4rows_head(exp.w3_codes, r, w3_row_c);
        let g = dot_t16_4rows_i8(
            &exp.w1_codes[r * w1_row_c..(r + 4) * w1_row_c],
            &exp.w1_scales_le[r * w1_row_s..(r + 4) * w1_row_s],
            w1_row_c,
            w1_row_s,
            exp.w1_k,
            exp.group_shift,
            qx,
        );
        if sub + 4 < 16 {
            prefetch_t16_4rows_head(exp.w1_codes, r + 4, w1_row_c);
        }
        let u = dot_t16_4rows_i8(
            &exp.w3_codes[r * w3_row_c..(r + 4) * w3_row_c],
            &exp.w3_scales_le[r * w3_row_s..(r + 4) * w3_row_s],
            w3_row_c,
            w3_row_s,
            exp.w3_k,
            exp.group_shift,
            qx,
        );
        for i in 0..4 {
            hidden_dst[sub + i] = clipped_swiglu_f32(g[i], u[i], swiglu_limit);
        }
    }
}

/// Accumulates `weight * W2[r_start..r_end] * qh` into `out_dst` (length `r_end - r_start`).
#[inline]
fn run_phase2_range(
    exp: &T16HostExpertView<'_>,
    weight: f32,
    qh: &T16QuantInput,
    out_dst: &mut [f32],
    r_start: usize,
    r_end: usize,
    inter: usize,
) {
    let w2_row_c = (inter / 256) * t16_chunk_bytes(exp.w2_k);
    let w2_row_s = (inter >> (exp.group_shift & 0x1FFF_FFFF)) * 2;
    let mut r = r_start;
    while r < r_end {
        if r + 4 < r_end {
            prefetch_t16_4rows_head(exp.w2_codes, r + 4, w2_row_c);
        }
        let y = dot_t16_4rows_i8(
            &exp.w2_codes[r * w2_row_c..(r + 4) * w2_row_c],
            &exp.w2_scales_le[r * w2_row_s..(r + 4) * w2_row_s],
            w2_row_c,
            w2_row_s,
            exp.w2_k,
            exp.group_shift,
            qh,
        );
        let local = r - r_start;
        for i in 0..4 {
            out_dst[local + i] += weight * y[i];
        }
        r += 4;
    }
}

/// Executes worker `tid`'s disjoint slice of `job`.
#[expect(
    clippy::too_many_lines,
    reason = "central worker phase dispatcher covering 5 compact phase variants"
)]
fn execute_phase_job(job: PhaseJob, tid: usize, num_threads: usize) {
    match job {
        PhaseJob::Idle => {}
        PhaseJob::Phase1Single {
            experts_ptr,
            num_experts,
            qx_ptr,
            hiddens_ptr,
            d,
            inter,
            swiglu_limit,
        } => {
            let blocks_per_exp = inter / 16;
            let (b0, b1) = shard_range(num_experts * blocks_per_exp, tid, num_threads);
            if b0 == b1 {
                return;
            }
            // SAFETY: coordinator validated all slice bounds and keeps buffers alive until join.
            let (experts, qx) = unsafe {
                (
                    std::slice::from_raw_parts(experts_ptr, num_experts),
                    &*qx_ptr,
                )
            };
            let mut blk = b0;
            while blk < b1 {
                let exp_idx = blk / blocks_per_exp;
                let blk_in_exp = blk % blocks_per_exp;
                let end_in_exp = (b1 - exp_idx * blocks_per_exp).min(blocks_per_exp);
                let exp = &experts[exp_idx].0;
                let gshift = exp.group_shift & 0x1FFF_FFFF;
                let w1_row_c = (d / 256) * t16_chunk_bytes(exp.w1_k);
                let w1_row_s = (d >> gshift) * 2;
                let w3_row_c = (d / 256) * t16_chunk_bytes(exp.w3_k);
                let w3_row_s = (d >> gshift) * 2;
                for b in blk_in_exp..end_in_exp {
                    let r0 = b * 16;
                    // SAFETY: each block `b` maps to a unique 16-float slice inside `hiddens`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(hiddens_ptr.add(exp_idx * inter + r0), 16)
                    };
                    run_phase1_block16(
                        exp,
                        qx,
                        dst,
                        r0,
                        w1_row_c,
                        w1_row_s,
                        w3_row_c,
                        w3_row_s,
                        swiglu_limit,
                    );
                }
                blk += end_in_exp - blk_in_exp;
            }
        }
        PhaseJob::QuantizeChunks {
            src_ptr,
            src_stride,
            src_indices_ptr,
            dst_ptr,
            n_vecs,
            n_chunks,
        } => {
            let (c0, c1) = shard_range(n_vecs * n_chunks, tid, num_threads);
            for c in c0..c1 {
                let v = c / n_chunks;
                let ch = c % n_chunks;
                // SAFETY: each `(v, ch)` pair writes exclusively to chunk `ch` of `dst[v]`,
                // which was pre-sized by the coordinator before dispatch.
                unsafe {
                    let src_v = if src_indices_ptr.is_null() {
                        v
                    } else {
                        *src_indices_ptr.add(v)
                    };
                    let src_slice =
                        std::slice::from_raw_parts(src_ptr.add(src_v * src_stride + ch * 256), 256);
                    let q_ptr = dst_ptr.add(v);
                    let out_i8 = std::slice::from_raw_parts_mut(
                        (*q_ptr).x_i8.as_mut_ptr().add(ch * 256),
                        256,
                    );
                    let (sc, sum) = quantize_t16_chunk(src_slice, out_i8);
                    *(*q_ptr).x_scales.as_mut_ptr().add(ch) = sc;
                    *(*q_ptr).x_sums.as_mut_ptr().add(ch) = sum;
                }
            }
        }
        PhaseJob::Phase2Single {
            experts_ptr,
            num_experts,
            qhs_ptr,
            out_accum_ptr,
            d,
            inter,
        } => {
            let (b0, b1) = shard_range(d / 16, tid, num_threads);
            if b0 == b1 {
                return;
            }
            let r_start = b0 * 16;
            let r_end = b1 * 16;
            // SAFETY: `[r_start..r_end)` is strictly disjoint across workers; inputs stay live.
            let (experts, qhs, out_dst) = unsafe {
                (
                    std::slice::from_raw_parts(experts_ptr, num_experts),
                    std::slice::from_raw_parts(qhs_ptr, num_experts),
                    std::slice::from_raw_parts_mut(out_accum_ptr.add(r_start), r_end - r_start),
                )
            };
            for (e, &(exp, weight)) in experts.iter().enumerate() {
                run_phase2_range(&exp, weight, &qhs[e], out_dst, r_start, r_end, inter);
            }
        }
        PhaseJob::Phase1Grouped {
            groups_ptr,
            n_groups,
            entries_ptr,
            group_qx_ptrs,
            qxs_ptr,
            hiddens_ptr,
            d,
            inter,
            swiglu_limit,
        } => {
            let blocks_per_exp = inter / 16;
            // SAFETY: coordinator keeps `grouped_experts`, `group_entries`, `group_qx_ptrs`, `qxs`,
            // and `hiddens` live until all workers join.
            let groups = unsafe { std::slice::from_raw_parts(groups_ptr, n_groups) };

            let run_group_blocks = |grp: GroupedExpert, blk_in_exp: usize, end_in_exp: usize| {
                if blk_in_exp >= end_in_exp {
                    return;
                }
                let exp = &grp.view;
                let gshift = exp.group_shift & 0x1FFF_FFFF;
                let w1_row_c = (d / 256) * t16_chunk_bytes(exp.w1_k);
                let w1_row_s = (d >> gshift) * 2;
                let w3_row_c = (d / 256) * t16_chunk_bytes(exp.w3_k);
                let w3_row_s = (d >> gshift) * 2;

                if grp.entry_len == 1 {
                    // Single-token expert: use the existing 4-row SIMD fast path.
                    // SAFETY: `grp.entry_start` is in bounds of `entries` and `hiddens`.
                    let entry = unsafe { *entries_ptr.add(grp.entry_start) };
                    // SAFETY: `entry.active_tok` is in bounds of `qxs`.
                    let qx = unsafe { &*qxs_ptr.add(entry.active_tok) };
                    for b in blk_in_exp..end_in_exp {
                        let r0 = b * 16;
                        // SAFETY: `(grp.entry_start, r0..r0+16)` is strictly disjoint per worker.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                hiddens_ptr.add(grp.entry_start * inter + r0),
                                16,
                            )
                        };
                        run_phase1_block16(
                            exp,
                            qx,
                            dst,
                            r0,
                            w1_row_c,
                            w1_row_s,
                            w3_row_c,
                            w3_row_s,
                            swiglu_limit,
                        );
                    }
                } else {
                    // Shared expert (`m > 1` tokens): read & decode 2 contiguous W1/W3 rows ONCE
                    // across ALL `m` tokens simultaneously (zero weight re-decoding for any `m`).
                    let m = grp.entry_len;
                    // SAFETY: `entry_start..entry_start + m` is in bounds of `group_qx_ptrs`.
                    let qx_slice = unsafe {
                        std::slice::from_raw_parts(group_qx_ptrs.add(grp.entry_start), m)
                    };
                    let r_start = blk_in_exp * 16;
                    let r_end = end_in_exp * 16;
                    let mut g0_stack = [0.0_f32; GROUPED_STACK_M];
                    let mut g1_stack = [0.0_f32; GROUPED_STACK_M];
                    let mut u0_stack = [0.0_f32; GROUPED_STACK_M];
                    let mut u1_stack = [0.0_f32; GROUPED_STACK_M];
                    let mut heap_buf = if m > GROUPED_STACK_M {
                        vec![0.0_f32; 4 * m]
                    } else {
                        Vec::new()
                    };
                    let (g0, g1, u0, u1): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) =
                        if m <= GROUPED_STACK_M {
                            (
                                &mut g0_stack[..m],
                                &mut g1_stack[..m],
                                &mut u0_stack[..m],
                                &mut u1_stack[..m],
                            )
                        } else {
                            let (ab, cd) = heap_buf.split_at_mut(2 * m);
                            let (a, b) = ab.split_at_mut(m);
                            let (c, d_sl) = cd.split_at_mut(m);
                            (a, b, c, d_sl)
                        };

                    let mut r = r_start;
                    while r < r_end {
                        if r + 2 < r_end {
                            prefetch_t16_row_head(exp.w1_codes, (r + 2) * w1_row_c, w1_row_c);
                            prefetch_t16_row_head(exp.w1_codes, (r + 3) * w1_row_c, w1_row_c);
                            prefetch_t16_row_head(exp.w3_codes, (r + 2) * w3_row_c, w3_row_c);
                            prefetch_t16_row_head(exp.w3_codes, (r + 3) * w3_row_c, w3_row_c);
                        }
                        // SAFETY: `r_start..r_end` is a multiple of 16, so `r + 2 <= r_end` always;
                        // `qx_slice` holds `m` valid `T16QuantInput` pointers.
                        unsafe {
                            dot_t16_2rows_multi_i8(
                                &exp.w1_codes[r * w1_row_c..(r + 2) * w1_row_c],
                                &exp.w1_scales_le[r * w1_row_s..(r + 2) * w1_row_s],
                                w1_row_c,
                                w1_row_s,
                                exp.w1_k,
                                exp.group_shift,
                                qx_slice,
                                g0,
                                g1,
                            );
                            dot_t16_2rows_multi_i8(
                                &exp.w3_codes[r * w3_row_c..(r + 2) * w3_row_c],
                                &exp.w3_scales_le[r * w3_row_s..(r + 2) * w3_row_s],
                                w3_row_c,
                                w3_row_s,
                                exp.w3_k,
                                exp.group_shift,
                                qx_slice,
                                u0,
                                u1,
                            );
                        }
                        for j in 0..m {
                            let h0 = clipped_swiglu_f32(g0[j], u0[j], swiglu_limit);
                            let h1 = clipped_swiglu_f32(g1[j], u1[j], swiglu_limit);
                            // SAFETY: `(grp.entry_start + j, r..r+2)` is unique to this worker.
                            unsafe {
                                let base = hiddens_ptr.add((grp.entry_start + j) * inter + r);
                                *base = h0;
                                *base.add(1) = h1;
                            }
                        }
                        r += 2;
                    }
                }
            };

            if blocks_per_exp >= num_threads {
                // Shard EVERY expert group across all threads with rotating remainder offset so
                // heavy multi-token (`m > 1`) experts never pile onto a subset of workers.
                for (g_idx, &grp) in groups.iter().enumerate() {
                    let eff_tid = (tid + g_idx) % num_threads;
                    let (b0, b1) = shard_range(blocks_per_exp, eff_tid, num_threads);
                    run_group_blocks(grp, b0, b1);
                }
            } else {
                let (b0, b1) = shard_range(n_groups * blocks_per_exp, tid, num_threads);
                let mut blk = b0;
                while blk < b1 {
                    let g_idx = blk / blocks_per_exp;
                    let blk_in_exp = blk % blocks_per_exp;
                    let end_in_exp = (b1 - g_idx * blocks_per_exp).min(blocks_per_exp);
                    run_group_blocks(groups[g_idx], blk_in_exp, end_in_exp);
                    blk += end_in_exp - blk_in_exp;
                }
            }
        }
        PhaseJob::Phase2Grouped {
            groups_ptr,
            n_groups,
            entries_ptr,
            group_qh_ptrs,
            qhs_ptr,
            outs_accum_ptr,
            d,
            inter,
        } => {
            let (b0, b1) = shard_range(d / 16, tid, num_threads);
            if b0 == b1 {
                return;
            }
            let r_start = b0 * 16;
            let r_end = b1 * 16;
            // SAFETY: coordinator keeps all buffers live until join; this worker has exclusive
            // ownership of rows `r_start..r_end` across every token's `outs_accum` slice.
            let groups = unsafe { std::slice::from_raw_parts(groups_ptr, n_groups) };
            let mut y0_stack = [0.0_f32; GROUPED_STACK_M];
            let mut y1_stack = [0.0_f32; GROUPED_STACK_M];
            let mut y_heap = Vec::new();

            for grp in groups {
                let exp = &grp.view;
                if grp.entry_len == 1 {
                    // Single-token expert: use the existing 4-row SIMD fast path.
                    // SAFETY: `grp.entry_start` is in bounds of `entries` and `qhs`.
                    let (entry, qh) = unsafe {
                        (
                            *entries_ptr.add(grp.entry_start),
                            &*qhs_ptr.add(grp.entry_start),
                        )
                    };
                    // SAFETY: rows `r_start..r_end` of `outs_accum[entry.tok_idx]` belong solely
                    // to this worker.
                    let out_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            outs_accum_ptr.add(entry.tok_idx * d + r_start),
                            r_end - r_start,
                        )
                    };
                    run_phase2_range(exp, entry.weight, qh, out_dst, r_start, r_end, inter);
                } else {
                    // Shared expert (`m > 1` tokens): read & decode 2 contiguous W2 rows ONCE
                    // across ALL `m` tokens and accumulate into each token's disjoint rows `r..r+2`.
                    let m = grp.entry_len;
                    let w2_row_c = (inter / 256) * t16_chunk_bytes(exp.w2_k);
                    let w2_row_s = (inter >> (exp.group_shift & 0x1FFF_FFFF)) * 2;
                    // SAFETY: `entry_start..entry_start + m` is in bounds of `group_entries` & `group_qh_ptrs`.
                    let entries =
                        unsafe { std::slice::from_raw_parts(entries_ptr.add(grp.entry_start), m) };
                    let qh_slice = unsafe {
                        std::slice::from_raw_parts(group_qh_ptrs.add(grp.entry_start), m)
                    };
                    let (y0, y1): (&mut [f32], &mut [f32]) = if m <= GROUPED_STACK_M {
                        (&mut y0_stack[..m], &mut y1_stack[..m])
                    } else {
                        if y_heap.len() < 2 * m {
                            y_heap.resize(2 * m, 0.0);
                        }
                        let (a, b) = y_heap[..2 * m].split_at_mut(m);
                        (a, b)
                    };

                    let mut r = r_start;
                    while r < r_end {
                        if r + 2 < r_end {
                            prefetch_t16_row_head(exp.w2_codes, (r + 2) * w2_row_c, w2_row_c);
                            prefetch_t16_row_head(exp.w2_codes, (r + 3) * w2_row_c, w2_row_c);
                        }
                        // SAFETY: `r_start..r_end` is a multiple of 16, so `r + 2 <= r_end` always;
                        // `qh_slice` holds `m` valid `T16QuantInput` pointers.
                        unsafe {
                            dot_t16_2rows_multi_i8(
                                &exp.w2_codes[r * w2_row_c..(r + 2) * w2_row_c],
                                &exp.w2_scales_le[r * w2_row_s..(r + 2) * w2_row_s],
                                w2_row_c,
                                w2_row_s,
                                exp.w2_k,
                                exp.group_shift,
                                qh_slice,
                                y0,
                                y1,
                            );
                        }
                        for (j, &ent) in entries.iter().enumerate() {
                            // SAFETY: rows `r..r+2` inside `r_start..r_end` of every token belong
                            // exclusively to this worker (zero data race, zero atomics).
                            unsafe {
                                let dst = outs_accum_ptr.add(ent.tok_idx * d + r);
                                *dst += ent.weight * y0[j];
                                *dst.add(1) += ent.weight * y1[j];
                            }
                        }
                        r += 2;
                    }
                }
            }
        }
    }
}

fn worker_loop(shared: &PoolShared, tid: usize) {
    pin_t16_worker(tid, shared.num_threads);
    let mut seen_gen = 0_u64;
    loop {
        let mut cur_gen = shared.job_gen.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            let spin_start = Instant::now();
            let mut spins = 0_u32;
            loop {
                if !shared.spin_duration.is_zero() {
                    std::hint::spin_loop();
                    cur_gen = shared.job_gen.load(Ordering::Acquire);
                    if cur_gen != seen_gen || shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    spins = spins.wrapping_add(1);
                }
                if shared.spin_duration.is_zero()
                    || (spins.is_multiple_of(2048) && spin_start.elapsed() >= shared.spin_duration)
                {
                    let mut guard = shared
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    shared.parked_count.fetch_add(1, Ordering::SeqCst);
                    loop {
                        cur_gen = shared.job_gen.load(Ordering::SeqCst);
                        if cur_gen != seen_gen || shared.shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        guard = shared
                            .park_cv
                            .wait(guard)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    shared.parked_count.fetch_sub(1, Ordering::SeqCst);
                    drop(guard);
                    break;
                }
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        seen_gen = cur_gen;

        let _done = WorkerDoneGuard(&shared.done_count);
        // SAFETY: coordinator wrote `job` before incrementing `job_gen` and waits until all
        // `num_threads - 1` workers increment `done_count` before modifying or dropping it.
        let job = unsafe { *shared.job.get() };
        execute_phase_job(job, tid, shared.num_threads);
    }
}

/// Validates slice lengths of one expert view before dispatching across worker threads.
fn validate_expert_view(exp: &T16HostExpertView<'_>, d: usize, inter: usize) {
    let gshift = exp.group_shift & 0x1FFF_FFFF;
    let w1_c = inter * (d / 256) * t16_chunk_bytes(exp.w1_k);
    let w1_s = inter * (d >> gshift) * 2;
    let w3_c = inter * (d / 256) * t16_chunk_bytes(exp.w3_k);
    let w3_s = inter * (d >> gshift) * 2;
    let w2_c = d * (inter / 256) * t16_chunk_bytes(exp.w2_k);
    let w2_s = d * (inter >> gshift) * 2;
    assert!(
        exp.w1_codes.len() >= w1_c && exp.w1_scales_le.len() >= w1_s,
        "W1 slice too small for d={d}, inter={inter}, k={}",
        exp.w1_k
    );
    assert!(
        exp.w3_codes.len() >= w3_c && exp.w3_scales_le.len() >= w3_s,
        "W3 slice too small for d={d}, inter={inter}, k={}",
        exp.w3_k
    );
    assert!(
        exp.w2_codes.len() >= w2_c && exp.w2_scales_le.len() >= w2_s,
        "W2 slice too small for d={d}, inter={inter}, k={}",
        exp.w2_k
    );
}

/// Inserts one validated `(exp, active_tok, tok, weight)` into `scratch`'s deduplicated expert
/// groups (`grouped_experts` + `staging_entries`).
///
/// # Safety
/// Caller MUST clear `scratch.grouped_experts` before the lifetime `'a` of `exp` ends and after
/// all worker threads have joined.
unsafe fn push_grouped_expert(
    scratch: &mut PoolScratch,
    exp: T16HostExpertView<'_>,
    active_tok: usize,
    tok: usize,
    weight: f32,
    d: usize,
    inter: usize,
) {
    validate_expert_view(&exp, d, inter);
    let w1_key = exp.w1_codes.as_ptr() as usize;
    let w2_key = exp.w2_codes.as_ptr() as usize;
    let w3_key = exp.w3_codes.as_ptr() as usize;
    let group_id = if let Some(pos) = scratch.grouped_experts.iter().position(|g| {
        g.w1_ptr_key == w1_key
            && g.w2_ptr_key == w2_key
            && g.w3_ptr_key == w3_key
            && g.view.w1_k == exp.w1_k
            && g.view.w3_k == exp.w3_k
            && g.view.w2_k == exp.w2_k
            && g.view.group_shift == exp.group_shift
    }) {
        scratch.grouped_experts[pos].entry_len += 1;
        pos
    } else {
        let id = scratch.grouped_experts.len();
        // SAFETY: caller guarantees `grouped_experts` is cleared before `'a` ends.
        let view_static: T16HostExpertView<'static> = unsafe { std::mem::transmute(exp) };
        scratch.grouped_experts.push(GroupedExpert {
            w1_ptr_key: w1_key,
            w2_ptr_key: w2_key,
            w3_ptr_key: w3_key,
            view: view_static,
            entry_start: 0,
            entry_len: 1,
        });
        id
    };
    scratch.staging_entries.push((
        group_id,
        GroupTokenEntry {
            active_tok,
            tok_idx: tok,
            weight,
        },
    ));
}

/// Pre-sizes a `T16QuantInput` buffer for `n_chunks` chunks (zero allocation once capacity suffices).
#[inline]
fn prepare_quant_buf(q: &mut T16QuantInput, n_chunks: usize) {
    q.n_chunks = n_chunks;
    q.x_i8.resize(n_chunks * 256, 0);
    q.x_scales.resize(n_chunks, 0.0);
    q.x_sums.resize(n_chunks, 0);
}

/// Persistent CPU worker pool for low-latency `T16` MoE miss execution.
pub struct T16CpuPool {
    num_threads: usize,
    pin_caller: bool,
    shared: Option<Arc<PoolShared>>,
    workers: Vec<JoinHandle<()>>,
    scratch: Mutex<PoolScratch>,
}

impl Drop for T16CpuPool {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.shutdown.store(true, Ordering::SeqCst);
            {
                let _guard = shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                shared.park_cv.notify_all();
            }
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl T16CpuPool {
    /// Returns the process-wide global [`T16CpuPool`].
    #[must_use]
    pub fn global() -> &'static Self {
        static POOL: OnceLock<T16CpuPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let mut pool = Self::new(default_t16_cpu_threads());
            pool.pin_caller = true;
            pool
        })
    }

    /// Creates a pool with `num_threads` workers (the calling thread acts as worker 0, with
    /// `num_threads - 1` persistent spin-then-park background workers).
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        Self::with_spin_duration(num_threads, default_worker_spin_duration())
    }

    /// Creates a pool with `num_threads` workers and an explicit spin-before-park window.
    #[must_use]
    pub fn with_spin_duration(num_threads: usize, spin_duration: Duration) -> Self {
        let num_threads = num_threads.max(1);
        if num_threads == 1 {
            return Self {
                num_threads: 1,
                pin_caller: false,
                shared: None,
                workers: Vec::new(),
                scratch: Mutex::new(PoolScratch::default()),
            };
        }
        let shared = Arc::new(PoolShared {
            num_threads,
            spin_duration,
            job_gen: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked_count: AtomicUsize::new(0),
            job: UnsafeCell::new(PhaseJob::Idle),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("t16-cpu-{tid}"))
                .spawn(move || worker_loop(&s, tid))
                .expect("failed to spawn T16CpuPool worker thread");
            workers.push(handle);
        }
        Self {
            num_threads,
            pin_caller: false,
            shared: Some(shared),
            workers,
            scratch: Mutex::new(PoolScratch::default()),
        }
    }

    /// Active worker thread count.
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `job` synchronously across all `self.num_threads` workers (calling thread = worker 0).
    /// Must only be called while holding `self.scratch`.
    fn dispatch_phase(&self, job: PhaseJob) {
        if self.pin_caller {
            ensure_t16_caller_pinned(self.num_threads);
        }
        if let PhaseJob::QuantizeChunks {
            n_vecs, n_chunks, ..
        } = job
            && n_vecs * n_chunks <= INLINE_QUANTIZE_MAX_CHUNKS.max(self.num_threads)
        {
            execute_phase_job(job, 0, 1);
            return;
        }
        let Some(shared) = &self.shared else {
            execute_phase_job(job, 0, 1);
            return;
        };
        shared.done_count.store(0, Ordering::Relaxed);
        // SAFETY: caller holds `self.scratch` (single coordinator) and previous phase joined.
        unsafe {
            *shared.job.get() = job;
        }
        shared.job_gen.fetch_add(1, Ordering::SeqCst);
        if shared.parked_count.load(Ordering::SeqCst) > 0 {
            let _guard = shared
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.park_cv.notify_all();
        }
        execute_phase_job(job, 0, shared.num_threads);
        let expected = shared.num_threads - 1;
        while shared.done_count.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-token executor sharing PoolScratch across slice and indexed APIs"
    )]
    fn run_single_locked(
        &self,
        scratch: &mut PoolScratch,
        x: &[f32],
        experts_ptr: *const (T16HostExpertView<'static>, f32),
        num_experts: usize,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        out_accum: &mut [f32],
    ) {
        let inter_chunks = inter / 256;

        if scratch.qxs.is_empty() {
            scratch.qxs.push(T16QuantInput::default());
        }
        quantize_t16_input_into(&x[..d], &mut scratch.qxs[0]);

        scratch.hiddens.resize(num_experts * inter, 0.0);
        if scratch.qhs.len() < num_experts {
            scratch.qhs.resize_with(num_experts, T16QuantInput::default);
        }
        for qh in &mut scratch.qhs[..num_experts] {
            prepare_quant_buf(qh, inter_chunks);
        }

        let qx_ptr: *const T16QuantInput = &raw const scratch.qxs[0];

        // Phase 1: parallel W1 + W3 + clipped SwiGLU across all `(expert, 16-row block)`.
        self.dispatch_phase(PhaseJob::Phase1Single {
            experts_ptr,
            num_experts,
            qx_ptr,
            hiddens_ptr: scratch.hiddens.as_mut_ptr(),
            d,
            inter,
            swiglu_limit,
        });

        // Phase 1.5: quantize `hidden` vectors into `qhs` (`dispatch_phase` runs small chunk
        // counts inline on the calling thread without waking workers).
        self.dispatch_phase(PhaseJob::QuantizeChunks {
            src_ptr: scratch.hiddens.as_ptr(),
            src_stride: inter,
            src_indices_ptr: std::ptr::null(),
            dst_ptr: scratch.qhs.as_mut_ptr(),
            n_vecs: num_experts,
            n_chunks: inter_chunks,
        });

        // Phase 2: parallel W2 + weighted accumulate across disjoint `d` 16-row blocks.
        self.dispatch_phase(PhaseJob::Phase2Single {
            experts_ptr,
            num_experts,
            qhs_ptr: scratch.qhs.as_ptr(),
            out_accum_ptr: out_accum.as_mut_ptr(),
            d,
            inter,
        });
    }

    fn run_grouped_locked(
        &self,
        scratch: &mut PoolScratch,
        xs: &[f32],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) {
        // Prefix-sum each group's contiguous slot range and scatter entries (O(N), zero allocs).
        let n_groups = scratch.grouped_experts.len();
        let n_entries = scratch.staging_entries.len();
        let mut cursor = 0usize;
        scratch.group_entries.resize(
            n_entries,
            GroupTokenEntry {
                active_tok: 0,
                tok_idx: 0,
                weight: 0.0,
            },
        );
        let PoolScratch {
            grouped_experts,
            staging_entries,
            group_cursors,
            group_entries,
            ..
        } = &mut *scratch;
        group_cursors.reserve(n_groups);
        for grp in grouped_experts.iter_mut() {
            grp.entry_start = cursor;
            group_cursors.push(cursor);
            cursor += grp.entry_len;
        }
        for &(gid, entry) in staging_entries.iter() {
            let dst = group_cursors[gid];
            group_entries[dst] = entry;
            group_cursors[gid] = dst + 1;
        }

        let n_active = scratch.active_tok_indices.len();
        let d_chunks = d / 256;
        let inter_chunks = inter / 256;

        if scratch.qxs.len() < n_active {
            scratch.qxs.resize_with(n_active, T16QuantInput::default);
        }
        for qx in &mut scratch.qxs[..n_active] {
            prepare_quant_buf(qx, d_chunks);
        }
        scratch.hiddens.resize(n_entries * inter, 0.0);
        if scratch.qhs.len() < n_entries {
            scratch.qhs.resize_with(n_entries, T16QuantInput::default);
        }
        for qh in &mut scratch.qhs[..n_entries] {
            prepare_quant_buf(qh, inter_chunks);
        }

        // Pre-build flat pointer tables once (O(n_entries)) so inner row loops never gather
        // `T16QuantInput` pointers per row and handle arbitrary `m` with zero weight re-decoding.
        scratch.group_qx_ptrs.clear();
        scratch.group_qx_ptrs.reserve(n_entries);
        let qxs_base = scratch.qxs.as_ptr();
        for ent in &scratch.group_entries[..n_entries] {
            // SAFETY: `ent.active_tok < n_active <= scratch.qxs.len()` and `qxs` is not resized
            // for the rest of `run_grouped_locked`.
            scratch
                .group_qx_ptrs
                .push(SendQuantPtr(unsafe { qxs_base.add(ent.active_tok) }));
        }
        scratch.group_qh_ptrs.clear();
        scratch.group_qh_ptrs.reserve(n_entries);
        let hidden_q_base = scratch.qhs.as_ptr();
        for i in 0..n_entries {
            // SAFETY: `i < n_entries <= scratch.qhs.len()` and `qhs` is not resized below.
            scratch
                .group_qh_ptrs
                .push(SendQuantPtr(unsafe { hidden_q_base.add(i) }));
        }

        // Phase 0: quantize all active tokens' inputs ONCE (inline when total chunks <= 32).
        self.dispatch_phase(PhaseJob::QuantizeChunks {
            src_ptr: xs.as_ptr(),
            src_stride: d,
            src_indices_ptr: scratch.active_tok_indices.as_ptr(),
            dst_ptr: scratch.qxs.as_mut_ptr(),
            n_vecs: n_active,
            n_chunks: d_chunks,
        });

        // Phase 1: deduplicated W1/W3 + clipped SwiGLU across all unique experts in 1 barrier.
        self.dispatch_phase(PhaseJob::Phase1Grouped {
            groups_ptr: scratch.grouped_experts.as_ptr(),
            n_groups,
            entries_ptr: scratch.group_entries.as_ptr(),
            group_qx_ptrs: scratch.group_qx_ptrs.as_ptr().cast(),
            qxs_ptr: scratch.qxs.as_ptr(),
            hiddens_ptr: scratch.hiddens.as_mut_ptr(),
            d,
            inter,
            swiglu_limit,
        });

        // Phase 1.5: quantize all `hiddens` (inline when total chunks <= 32).
        self.dispatch_phase(PhaseJob::QuantizeChunks {
            src_ptr: scratch.hiddens.as_ptr(),
            src_stride: inter,
            src_indices_ptr: std::ptr::null(),
            dst_ptr: scratch.qhs.as_mut_ptr(),
            n_vecs: n_entries,
            n_chunks: inter_chunks,
        });

        // Phase 2: deduplicated W2 + weighted accumulate across disjoint `d` blocks in 1 barrier.
        self.dispatch_phase(PhaseJob::Phase2Grouped {
            groups_ptr: scratch.grouped_experts.as_ptr(),
            n_groups,
            entries_ptr: scratch.group_entries.as_ptr(),
            group_qh_ptrs: scratch.group_qh_ptrs.as_ptr().cast(),
            qhs_ptr: scratch.qhs.as_ptr(),
            outs_accum_ptr: outs_accum.as_mut_ptr(),
            d,
            inter,
        });
    }

    /// Executes `W1/W3 -> clipped SwiGLU -> W2` for each `(expert, route_weight)` in `experts` on
    /// input `x` (`[d]`) and **adds** the weighted sum into `out_accum` (`[d]`).
    pub fn run_experts_swiglu_accumulate(
        &self,
        x: &[f32],
        experts: &[(T16HostExpertView<'_>, f32)],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        out_accum: &mut [f32],
    ) {
        if experts.is_empty() {
            return;
        }
        assert!(
            d > 0 && d.is_multiple_of(256),
            "d ({d}) must be a positive multiple of 256"
        );
        assert!(
            inter > 0 && inter.is_multiple_of(256),
            "inter ({inter}) must be a positive multiple of 256"
        );
        assert!(x.len() >= d, "x length ({}) < d ({d})", x.len());
        assert!(
            out_accum.len() >= d,
            "out_accum length ({}) < d ({d})",
            out_accum.len()
        );
        for &(exp, _) in experts {
            validate_expert_view(&exp, d, inter);
        }

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let experts_ptr: *const (T16HostExpertView<'static>, f32) = experts.as_ptr().cast();
        self.run_single_locked(
            &mut scratch,
            x,
            experts_ptr,
            experts.len(),
            d,
            inter,
            swiglu_limit,
            out_accum,
        );
    }

    /// Batched multi-token (`seq_len >= 1`) variant: `xs` is `[seq_len, d]`, `token_experts[tok]`
    /// lists `(expert, weight)` pairs to run on CPU for token `tok`, accumulated into
    /// `outs_accum[tok * d..(tok + 1) * d]`.
    pub fn run_experts_batch_swiglu_accumulate(
        &self,
        xs: &[f32],
        token_experts: &[Vec<(T16HostExpertView<'_>, f32)>],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) {
        let mut active_count = 0usize;
        let mut single_tok = 0usize;
        for (tok, exps) in token_experts.iter().enumerate() {
            if !exps.is_empty() {
                active_count += 1;
                single_tok = tok;
            }
        }
        if active_count == 0 {
            return;
        }
        if active_count == 1 {
            self.run_experts_swiglu_accumulate(
                &xs[single_tok * d..(single_tok + 1) * d],
                &token_experts[single_tok],
                d,
                inter,
                swiglu_limit,
                &mut outs_accum[single_tok * d..(single_tok + 1) * d],
            );
            return;
        }

        assert!(
            d > 0 && d.is_multiple_of(256),
            "d ({d}) must be a positive multiple of 256"
        );
        assert!(
            inter > 0 && inter.is_multiple_of(256),
            "inter ({inter}) must be a positive multiple of 256"
        );
        assert!(
            xs.len() >= token_experts.len() * d,
            "xs length ({}) < seq_len * d ({})",
            xs.len(),
            token_experts.len() * d
        );
        assert!(
            outs_accum.len() >= token_experts.len() * d,
            "outs_accum length ({}) < seq_len * d ({})",
            outs_accum.len(),
            token_experts.len() * d
        );

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.grouped_experts.clear();
        scratch.group_entries.clear();
        scratch.staging_entries.clear();
        scratch.group_cursors.clear();
        scratch.active_tok_indices.clear();

        // Group `(tok_idx, route_weight)` entries by unique expert identity `(w1_ptr, w2_ptr)` so
        // any expert shared by `m > 1` tokens in the verify batch is read from DDR5 only ONCE.
        for (tok, exps) in token_experts.iter().enumerate() {
            if exps.is_empty() {
                continue;
            }
            let active_tok = scratch.active_tok_indices.len();
            scratch.active_tok_indices.push(tok);
            for &(exp, weight) in exps {
                // SAFETY: `grouped_experts` is cleared before returning and all workers join first.
                unsafe {
                    push_grouped_expert(&mut scratch, exp, active_tok, tok, weight, d, inter);
                }
            }
        }

        self.run_grouped_locked(&mut scratch, xs, d, inter, swiglu_limit, outs_accum);
        // Clear lifetime-erased views before returning.
        scratch.grouped_experts.clear();
    }

    /// Zero-allocation batched multi-token variant where `token_expert_ids[tok]` lists
    /// `(expert_id, weight)` pairs resolved through `view_fn` directly into reusable
    /// `PoolScratch` buffers (eliminating per-layer `Vec<Vec<...>>` heap allocations).
    #[expect(
        clippy::too_many_arguments,
        reason = "zero-alloc indexed batch MoE entry point matching run_experts_batch_swiglu_accumulate"
    )]
    pub fn run_experts_indexed_batch_swiglu_accumulate<'a, F>(
        &self,
        xs: &[f32],
        token_expert_ids: &[Vec<(usize, f32)>],
        view_fn: F,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) where
        F: Fn(usize) -> T16HostExpertView<'a>,
    {
        let mut active_count = 0usize;
        let mut single_tok = 0usize;
        for (tok, exps) in token_expert_ids.iter().enumerate() {
            if !exps.is_empty() {
                active_count += 1;
                single_tok = tok;
            }
        }
        if active_count == 0 {
            return;
        }

        assert!(
            d > 0 && d.is_multiple_of(256),
            "d ({d}) must be a positive multiple of 256"
        );
        assert!(
            inter > 0 && inter.is_multiple_of(256),
            "inter ({inter}) must be a positive multiple of 256"
        );
        assert!(
            xs.len() >= token_expert_ids.len() * d,
            "xs length ({}) < seq_len * d ({})",
            xs.len(),
            token_expert_ids.len() * d
        );
        assert!(
            outs_accum.len() >= token_expert_ids.len() * d,
            "outs_accum length ({}) < seq_len * d ({})",
            outs_accum.len(),
            token_expert_ids.len() * d
        );

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if active_count == 1 {
            scratch.single_views.clear();
            for &(exp_id, weight) in &token_expert_ids[single_tok] {
                let exp = view_fn(exp_id);
                validate_expert_view(&exp, d, inter);
                // SAFETY: `'a -> 'static` lifetime erasure is strictly scoped to this call;
                // `single_views` is cleared before returning and all workers join before return.
                let view_static: T16HostExpertView<'static> = unsafe { std::mem::transmute(exp) };
                scratch.single_views.push((view_static, weight));
            }
            let experts_ptr = scratch.single_views.as_ptr();
            let num_experts = scratch.single_views.len();
            self.run_single_locked(
                &mut scratch,
                &xs[single_tok * d..(single_tok + 1) * d],
                experts_ptr,
                num_experts,
                d,
                inter,
                swiglu_limit,
                &mut outs_accum[single_tok * d..(single_tok + 1) * d],
            );
            scratch.single_views.clear();
            return;
        }

        scratch.grouped_experts.clear();
        scratch.group_entries.clear();
        scratch.staging_entries.clear();
        scratch.group_cursors.clear();
        scratch.active_tok_indices.clear();

        for (tok, exps) in token_expert_ids.iter().enumerate() {
            if exps.is_empty() {
                continue;
            }
            let active_tok = scratch.active_tok_indices.len();
            scratch.active_tok_indices.push(tok);
            for &(exp_id, weight) in exps {
                let exp = view_fn(exp_id);
                // SAFETY: `grouped_experts` is cleared before returning and all workers join first.
                unsafe {
                    push_grouped_expert(&mut scratch, exp, active_tok, tok, weight, d, inter);
                }
            }
        }

        self.run_grouped_locked(&mut scratch, xs, d, inter, swiglu_limit, outs_accum);
        scratch.grouped_experts.clear();
    }
}

fn default_t16_cpu_threads() -> usize {
    if let Ok(raw) = std::env::var("SIPHON_T16_CPU_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n > 0
    {
        return n;
    }
    let avail = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        // Apple Silicon mixes fast P-cores with slower E-cores; staying within P-core count
        // (~2/3 of total cores, capped at 12) avoids E-core stragglers at phase barriers.
        if avail >= 8 {
            ((avail * 2) / 3).clamp(4, 12)
        } else {
            avail.max(1)
        }
    }
    #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
    {
        avail.clamp(1, 16)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // On SMT x86 CPUs (e.g. 16C/32T Zen 5 Ryzen 9 9950X3D), physical cores (~half logical
        // threads, capped at 16) saturate DDR5 bandwidth (73.7 GB/s peak) with zero SMT AVX-512
        // pipe contention (1.50x faster DSpark-5 than 24T). Override via SIPHON_T16_CPU_THREADS.
        if avail >= 16 {
            (avail / 2).clamp(8, 16)
        } else {
            avail.max(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::t16::{dequant_t16_row, encode_row_t16};

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_u8(&mut self) -> u8 {
            (self.next_u64() >> 32) as u8
        }

        fn next_f32(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    struct OwnedExpert {
        w1_codes: Vec<u8>,
        w1_scales: Vec<u8>,
        w1_k: u32,
        w3_codes: Vec<u8>,
        w3_scales: Vec<u8>,
        w3_k: u32,
        w2_codes: Vec<u8>,
        w2_scales: Vec<u8>,
        w2_k: u32,
        group_shift: u32,
    }

    impl OwnedExpert {
        fn random(rng: &mut XorShift64, d: usize, inter: usize, k1: u32, k3: u32, k2: u32) -> Self {
            let gen_mat = |rng: &mut XorShift64, rows: usize, cols: usize, k: u32| {
                let row_c = (cols / 256) * t16_chunk_bytes(k);
                let row_s = (cols / 256) * 2;
                let mut codes = vec![0u8; rows * row_c];
                let mut scales = vec![0u8; rows * row_s];
                for b in &mut codes {
                    *b = rng.next_u8();
                }
                for s in scales.as_chunks_mut::<2>().0 {
                    let v = f16::from_f32(rng.next_f32() * 0.08 + 0.02);
                    *s = v.to_le_bytes();
                }
                (codes, scales)
            };
            let (w1_codes, w1_scales) = gen_mat(rng, inter, d, k1);
            let (w3_codes, w3_scales) = gen_mat(rng, inter, d, k3);
            let (w2_codes, w2_scales) = gen_mat(rng, d, inter, k2);
            Self {
                w1_codes,
                w1_scales,
                w1_k: k1,
                w3_codes,
                w3_scales,
                w3_k: k3,
                w2_codes,
                w2_scales,
                w2_k: k2,
                group_shift: 8,
            }
        }

        fn view(&self) -> T16HostExpertView<'_> {
            T16HostExpertView {
                w1_codes: &self.w1_codes,
                w1_scales_le: &self.w1_scales,
                w1_k: self.w1_k,
                w3_codes: &self.w3_codes,
                w3_scales_le: &self.w3_scales,
                w3_k: self.w3_k,
                w2_codes: &self.w2_codes,
                w2_scales_le: &self.w2_scales,
                w2_k: self.w2_k,
                group_shift: self.group_shift,
            }
        }
    }

    fn scales_le_to_f16(bytes: &[u8]) -> Vec<f16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect()
    }

    fn ref_expert_fp32(
        exp: &T16HostExpertView<'_>,
        weight: f32,
        x: &[f32],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        out_accum: &mut [f32],
    ) {
        let w1_code_stride = (d / 256) * t16_chunk_bytes(exp.w1_k);
        let w1_scale_stride = (d >> exp.group_shift) * 2;
        let w3_code_stride = (d / 256) * t16_chunk_bytes(exp.w3_k);
        let w3_scale_stride = (d >> exp.group_shift) * 2;
        let mut hidden = vec![0.0_f32; inter];
        for r in 0..inter {
            let w1_f = dequant_t16_row(
                &exp.w1_codes[r * w1_code_stride..(r + 1) * w1_code_stride],
                &scales_le_to_f16(
                    &exp.w1_scales_le[r * w1_scale_stride..(r + 1) * w1_scale_stride],
                ),
                exp.w1_k,
                exp.group_shift,
            );
            let w3_f = dequant_t16_row(
                &exp.w3_codes[r * w3_code_stride..(r + 1) * w3_code_stride],
                &scales_le_to_f16(
                    &exp.w3_scales_le[r * w3_scale_stride..(r + 1) * w3_scale_stride],
                ),
                exp.w3_k,
                exp.group_shift,
            );
            let g: f32 = w1_f.iter().zip(x).map(|(&a, &b)| a * b).sum();
            let u: f32 = w3_f.iter().zip(x).map(|(&a, &b)| a * b).sum();
            hidden[r] = clipped_swiglu_f32(g, u, swiglu_limit);
        }
        let w2_code_stride = (inter / 256) * t16_chunk_bytes(exp.w2_k);
        let w2_scale_stride = (inter >> exp.group_shift) * 2;
        for r in 0..d {
            let w2_f = dequant_t16_row(
                &exp.w2_codes[r * w2_code_stride..(r + 1) * w2_code_stride],
                &scales_le_to_f16(
                    &exp.w2_scales_le[r * w2_scale_stride..(r + 1) * w2_scale_stride],
                ),
                exp.w2_k,
                exp.group_shift,
            );
            let y: f32 = w2_f.iter().zip(&hidden).map(|(&a, &b)| a * b).sum();
            out_accum[r] += weight * y;
        }
    }

    #[test]
    fn t16_simd_exact_parity_vs_scalar_all_k_and_group_shifts() {
        let mut rng = XorShift64(0xDEAD_BEEF_1234_5678);
        for &n_chunks in &[1usize, 9, 20] {
            let dim = n_chunks * 256;
            let x: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.5).collect();
            let qx = quantize_t16_input_f32(&x);

            for &group_shift in &[6u32, 7, 8] {
                let scales_per_chunk = 256usize >> group_shift;
                for k_bits in 2u32..=8 {
                    let row_c = n_chunks * t16_chunk_bytes(k_bits);
                    let row_s = n_chunks * scales_per_chunk * 2;
                    let mut codes_4 = vec![0u8; 4 * row_c];
                    let mut scales_4 = vec![0u8; 4 * row_s];
                    for b in &mut codes_4 {
                        *b = rng.next_u8();
                    }
                    for s in scales_4.as_chunks_mut::<2>().0 {
                        let v = f16::from_f32(rng.next_f32() * 0.5);
                        *s = v.to_le_bytes();
                    }

                    // Single-row SIMD vs scalar parity
                    for r in 0..4 {
                        let rc = &codes_4[r * row_c..(r + 1) * row_c];
                        let rs = &scales_4[r * row_s..(r + 1) * row_s];
                        let simd = dot_t16_row_i8(rc, rs, k_bits, group_shift, &qx);
                        let scalar = dot_t16_row_i8_scalar(rc, rs, k_bits, group_shift, &qx);
                        let diff = (simd - scalar).abs();
                        assert!(
                            diff <= 1e-5,
                            "single-row mismatch n_chunks={n_chunks} gs={group_shift} K={k_bits} r={r}: simd={simd} scalar={scalar} diff={diff}"
                        );
                        #[cfg(target_arch = "aarch64")]
                        if group_shift == 8 {
                            // SAFETY: baseline NEON is mandatory on aarch64.
                            let nodot = unsafe {
                                match k_bits {
                                    2 => dot_t16_row_neon_nodot_k::<2>(rc, rs, &qx),
                                    3 => dot_t16_row_neon_nodot_k::<3>(rc, rs, &qx),
                                    4 => dot_t16_row_neon_nodot_k::<4>(rc, rs, &qx),
                                    5 => dot_t16_row_neon_nodot_k::<5>(rc, rs, &qx),
                                    6 => dot_t16_row_neon_nodot_k::<6>(rc, rs, &qx),
                                    7 => dot_t16_row_neon_nodot_k::<7>(rc, rs, &qx),
                                    8 => dot_t16_row_neon_nodot_k::<8>(rc, rs, &qx),
                                    _ => unreachable!(),
                                }
                            };
                            assert!(
                                (nodot - scalar).abs() <= 1e-5,
                                "neon-nodot mismatch n_chunks={n_chunks} K={k_bits} r={r}: nodot={nodot} scalar={scalar}"
                            );
                        }
                    }

                    // 4-row SIMD vs scalar parity
                    let simd4 = dot_t16_4rows_i8(
                        &codes_4,
                        &scales_4,
                        row_c,
                        row_s,
                        k_bits,
                        group_shift,
                        &qx,
                    );
                    for (r, &v_simd) in simd4.iter().enumerate() {
                        let rc = &codes_4[r * row_c..(r + 1) * row_c];
                        let rs = &scales_4[r * row_s..(r + 1) * row_s];
                        let v_scalar = dot_t16_row_i8_scalar(rc, rs, k_bits, group_shift, &qx);
                        let diff = (v_simd - v_scalar).abs();
                        assert!(
                            diff <= 1e-5,
                            "4-row mismatch n_chunks={n_chunks} gs={group_shift} K={k_bits} r={r}: simd={v_simd} scalar={v_scalar} diff={diff}"
                        );
                    }

                    // Also verify group_shift < 8 scalar matches dequant_t16_row closely!
                    if n_chunks == 1 && group_shift < 8 {
                        let rc = &codes_4[0..row_c];
                        let rs = &scales_4[0..row_s];
                        let w_f32 = dequant_t16_row(rc, &scales_le_to_f16(rs), k_bits, group_shift);
                        let dot_fp32: f32 = w_f32.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                        let dot_q = dot_t16_row_i8_scalar(rc, rs, k_bits, group_shift, &qx);
                        let err = (dot_q - dot_fp32).abs();
                        let scale_ref = dot_fp32.abs().max(1.0);
                        assert!(
                            err / scale_ref < 0.05,
                            "group_shift={group_shift} K={k_bits} scalar vs fp32: q={dot_q} fp32={dot_fp32}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn t16_simd_parity_vs_fp32_dequant_all_k() {
        let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);
        let dim = 2304usize;
        let n_rows = 32usize;
        let x: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let qx = quantize_t16_input_f32(&x);

        for k_bits in 2u32..=8 {
            let n_chunks = dim / 256;
            let row_c = n_chunks * t16_chunk_bytes(k_bits);
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;

            for _ in 0..n_rows {
                let w: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 0.05).collect();
                let mut codes = vec![0u8; row_c];
                let mut scales = vec![f16::ZERO; n_chunks];
                encode_row_t16(k_bits, &w, 8, &mut codes, &mut scales);
                let scales_le: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();

                let w_deq = dequant_t16_row(&codes, &scales, k_bits, 8);
                let y_ref: f32 = w_deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
                let y_simd = dot_t16_row_i8(&codes, &scales_le, k_bits, 8, &qx);

                let d = f64::from(y_simd) - f64::from(y_ref);
                err_sq += d * d;
                ref_sq += f64::from(y_ref) * f64::from(y_ref);
            }
            let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
            eprintln!("[t16-simd-fp32] K={k_bits}: rel_L2={rel_l2:.5}");
            assert!(
                rel_l2 < 1.5e-2,
                "K={k_bits} rel_L2 ({rel_l2}) exceeds 1.5e-2"
            );
        }
    }

    #[test]
    fn t16_cpu_pool_single_and_batched_parity() {
        let mut rng = XorShift64(0xCAFE_BABE_0001_0002);
        let d = 256usize;
        let inter = 512usize;

        let e0 = OwnedExpert::random(&mut rng, d, inter, 3, 4, 3);
        let e1 = OwnedExpert::random(&mut rng, d, inter, 4, 5, 4);
        let e2 = OwnedExpert::random(&mut rng, d, inter, 5, 3, 5);
        let e3 = OwnedExpert::random(&mut rng, d, inter, 3, 3, 4);
        let owned = [e0, e1, e2, e3];

        for &n_threads in &[1usize, 4, 8] {
            let pool = T16CpuPool::new(n_threads);
            assert_eq!(pool.num_threads(), n_threads);

            for &swiglu_limit in &[0.0_f32, 7.0_f32] {
                // Single-token parity for 1..=4 experts
                for n_exp in 1..=4 {
                    let x: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5).collect();
                    let init_out: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.2).collect();
                    let exps: Vec<(T16HostExpertView<'_>, f32)> = (0..n_exp)
                        .map(|i| (owned[i].view(), 0.25 + 0.15 * (i as f32)))
                        .collect();

                    let mut out_pool = init_out.clone();
                    pool.run_experts_swiglu_accumulate(
                        &x,
                        &exps,
                        d,
                        inter,
                        swiglu_limit,
                        &mut out_pool,
                    );

                    let mut out_ref = init_out;
                    for &(exp, w) in &exps {
                        ref_expert_fp32(&exp, w, &x, d, inter, swiglu_limit, &mut out_ref);
                    }

                    let mut err_sq = 0.0_f64;
                    let mut ref_sq = 0.0_f64;
                    for (&a, &b) in out_pool.iter().zip(&out_ref) {
                        let diff = f64::from(a) - f64::from(b);
                        err_sq += diff * diff;
                        ref_sq += f64::from(b) * f64::from(b);
                    }
                    let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
                    assert!(
                        rel_l2 < 2.0e-2,
                        "pool(T={n_threads}) single-tok n_exp={n_exp} limit={swiglu_limit} rel_L2={rel_l2}"
                    );
                }

                // Batched multi-token (1..=3 tokens, including empty token) parity
                for seq_len in 1..=3 {
                    let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 1.5).collect();
                    let init_outs: Vec<f32> =
                        (0..seq_len * d).map(|_| rng.next_f32() * 0.1).collect();
                    let mut token_experts: Vec<Vec<(T16HostExpertView<'_>, f32)>> =
                        Vec::with_capacity(seq_len);
                    for tok in 0..seq_len {
                        let mut v = Vec::new();
                        if seq_len == 3 && tok == 1 {
                            // Deliberately test an empty token slot in the middle of a batch!
                        } else {
                            let cnt = (tok % 3) + 1;
                            for j in 0..cnt {
                                v.push((owned[(tok + j) % 4].view(), 0.3 + 0.1 * (j as f32)));
                            }
                        }
                        token_experts.push(v);
                    }

                    let mut outs_pool = init_outs.clone();
                    pool.run_experts_batch_swiglu_accumulate(
                        &xs,
                        &token_experts,
                        d,
                        inter,
                        swiglu_limit,
                        &mut outs_pool,
                    );

                    let mut outs_ref = init_outs;
                    for (tok, exps) in token_experts.iter().enumerate() {
                        for &(exp, w) in exps {
                            ref_expert_fp32(
                                &exp,
                                w,
                                &xs[tok * d..(tok + 1) * d],
                                d,
                                inter,
                                swiglu_limit,
                                &mut outs_ref[tok * d..(tok + 1) * d],
                            );
                        }
                    }

                    let mut err_sq = 0.0_f64;
                    let mut ref_sq = 0.0_f64;
                    for (&a, &b) in outs_pool.iter().zip(&outs_ref) {
                        let diff = f64::from(a) - f64::from(b);
                        err_sq += diff * diff;
                        ref_sq += f64::from(b) * f64::from(b);
                    }
                    let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
                    assert!(
                        rel_l2 < 2.0e-2,
                        "pool(T={n_threads}) batch seq_len={seq_len} limit={swiglu_limit} rel_L2={rel_l2}"
                    );
                }
            }
        }
    }

    /// Scalar per-token reference using `dot_t16_row_i8_scalar` for exact batch parity checks.
    fn ref_expert_scalar_i8(
        exp: &T16HostExpertView<'_>,
        weight: f32,
        qx: &T16QuantInput,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        out_accum: &mut [f32],
    ) {
        let w1_code_stride = (d / 256) * t16_chunk_bytes(exp.w1_k);
        let w1_scale_stride = (d >> exp.group_shift) * 2;
        let w3_code_stride = (d / 256) * t16_chunk_bytes(exp.w3_k);
        let w3_scale_stride = (d >> exp.group_shift) * 2;
        let mut hidden = vec![0.0_f32; inter];
        for (r, h) in hidden.iter_mut().enumerate() {
            let g = dot_t16_row_i8_scalar(
                &exp.w1_codes[r * w1_code_stride..(r + 1) * w1_code_stride],
                &exp.w1_scales_le[r * w1_scale_stride..(r + 1) * w1_scale_stride],
                exp.w1_k,
                exp.group_shift,
                qx,
            );
            let u = dot_t16_row_i8_scalar(
                &exp.w3_codes[r * w3_code_stride..(r + 1) * w3_code_stride],
                &exp.w3_scales_le[r * w3_scale_stride..(r + 1) * w3_scale_stride],
                exp.w3_k,
                exp.group_shift,
                qx,
            );
            *h = clipped_swiglu_f32(g, u, swiglu_limit);
        }
        let qh = quantize_t16_input_f32(&hidden);
        let w2_code_stride = (inter / 256) * t16_chunk_bytes(exp.w2_k);
        let w2_scale_stride = (inter >> exp.group_shift) * 2;
        for (r, dst) in out_accum[..d].iter_mut().enumerate() {
            let y = dot_t16_row_i8_scalar(
                &exp.w2_codes[r * w2_code_stride..(r + 1) * w2_code_stride],
                &exp.w2_scales_le[r * w2_scale_stride..(r + 1) * w2_scale_stride],
                exp.w2_k,
                exp.group_shift,
                &qh,
            );
            *dst += weight * y;
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-scenario shared-expert batch parity test covering K=2..=8, m=2..=7, and seq_len=5/7"
    )]
    fn t16_cpu_pool_batch_shared_experts_exact_parity() {
        let mut rng = XorShift64(0x5A5A_1234_ABCD_9876);
        let d = 256usize;
        let inter = 512usize;

        let e0 = OwnedExpert::random(&mut rng, d, inter, 3, 4, 3);
        let e1 = OwnedExpert::random(&mut rng, d, inter, 4, 5, 4);
        let e2 = OwnedExpert::random(&mut rng, d, inter, 5, 3, 5);
        let e3 = OwnedExpert::random(&mut rng, d, inter, 3, 3, 4);
        let e4 = OwnedExpert::random(&mut rng, d, inter, 6, 7, 8);
        let e5 = OwnedExpert::random(&mut rng, d, inter, 2, 3, 4);

        // First verify `dot_t16_row_multi_i8` and `dot_t16_2rows_multi_i8` bit-exactness across
        // all K in 2..=8 and m in 2..=11 (covering both 2..=6 register-tiled and >=7 large-M paths).
        let qxs_test: Vec<T16QuantInput> = (0..11)
            .map(|_| {
                let x: Vec<f32> = (0..512).map(|_| rng.next_f32() * 2.0).collect();
                quantize_t16_input_f32(&x)
            })
            .collect();
        let qx_ptrs: Vec<*const T16QuantInput> = qxs_test.iter().map(std::ptr::from_ref).collect();
        for k_bits in 2u32..=8 {
            let row_c = 2 * t16_chunk_bytes(k_bits);
            let row_s = 2 * 2;
            let codes2: Vec<u8> = (0..2 * row_c).map(|_| rng.next_u8()).collect();
            let mut scales2 = vec![0u8; 2 * row_s];
            for s in scales2.as_chunks_mut::<2>().0 {
                *s = f16::from_f32(rng.next_f32() * 0.4).to_le_bytes();
            }
            let codes = &codes2[..row_c];
            let scales = &scales2[..row_s];
            for m in 2..=11 {
                let mut out_multi = vec![0.0_f32; m];
                let mut out0 = vec![0.0_f32; m];
                let mut out1 = vec![0.0_f32; m];
                // SAFETY: `qx_ptrs[..m]` points to live `qxs_test` elements.
                unsafe {
                    dot_t16_row_multi_i8(codes, scales, k_bits, 8, &qx_ptrs[..m], &mut out_multi);
                    dot_t16_2rows_multi_i8(
                        &codes2,
                        &scales2,
                        row_c,
                        row_s,
                        k_bits,
                        8,
                        &qx_ptrs[..m],
                        &mut out0,
                        &mut out1,
                    );
                }
                for j in 0..m {
                    let want0 = dot_t16_row_i8_scalar(codes, scales, k_bits, 8, &qxs_test[j]);
                    let want1 = dot_t16_row_i8_scalar(
                        &codes2[row_c..2 * row_c],
                        &scales2[row_s..2 * row_s],
                        k_bits,
                        8,
                        &qxs_test[j],
                    );
                    assert!(
                        (out_multi[j] - want0).abs() <= 1e-5,
                        "dot_t16_row_multi_i8 mismatch K={k_bits} m={m} j={j}: got={} want={want0}",
                        out_multi[j]
                    );
                    assert!(
                        (out0[j] - want0).abs() <= 1e-5 && (out1[j] - want1).abs() <= 1e-5,
                        "dot_t16_2rows_multi_i8 mismatch K={k_bits} m={m} j={j}: got=({},{}) want=({want0},{want1})",
                        out0[j],
                        out1[j]
                    );
                }
            }
        }

        // Now test `DSpark` speculative verify batch (`seq_len = 5` with overlapping shared experts,
        // unique experts, and an empty token) + `seq_len = 7` (exceeding 5-token sub-batch width).
        let scenarios: [Vec<Vec<(&OwnedExpert, f32)>>; 2] = [
            // Scenario 0: seq_len = 5, tok 2 empty; e0 shared by 4 toks, e1 by 3, e2 by 2, e3/e4 unique.
            vec![
                vec![(&e0, 0.35), (&e1, 0.25), (&e3, 0.40)],
                vec![(&e1, 0.30), (&e0, 0.50), (&e2, 0.20)],
                vec![],
                vec![(&e0, 0.15), (&e2, 0.45), (&e4, 0.40)],
                vec![(&e0, 0.60), (&e1, 0.20), (&e5, 0.20)],
            ],
            // Scenario 1: seq_len = 7, all active; e0 shared by all 7 tokens (> 5 sub-batch width),
            // e1 shared by 5 tokens, plus unique experts.
            vec![
                vec![(&e0, 0.50), (&e1, 0.50)],
                vec![(&e0, 0.40), (&e1, 0.30), (&e2, 0.30)],
                vec![(&e0, 0.70), (&e3, 0.30)],
                vec![(&e0, 0.25), (&e1, 0.25), (&e4, 0.50)],
                vec![(&e0, 0.60), (&e1, 0.40)],
                vec![(&e0, 0.35), (&e2, 0.65)],
                vec![(&e0, 0.20), (&e1, 0.30), (&e5, 0.50)],
            ],
        ];

        for &n_threads in &[1usize, 4, 8] {
            let pool = T16CpuPool::new(n_threads);
            for &swiglu_limit in &[0.0_f32, 7.0_f32] {
                for (sc_idx, spec) in scenarios.iter().enumerate() {
                    let seq_len = spec.len();
                    let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 1.5).collect();
                    let init_outs: Vec<f32> =
                        (0..seq_len * d).map(|_| rng.next_f32() * 0.25).collect();
                    let token_experts: Vec<Vec<(T16HostExpertView<'_>, f32)>> = spec
                        .iter()
                        .map(|row| row.iter().map(|&(e, w)| (e.view(), w)).collect())
                        .collect();

                    let mut outs_pool = init_outs.clone();
                    pool.run_experts_batch_swiglu_accumulate(
                        &xs,
                        &token_experts,
                        d,
                        inter,
                        swiglu_limit,
                        &mut outs_pool,
                    );

                    let mut outs_ref = init_outs;
                    for (tok, exps) in token_experts.iter().enumerate() {
                        if exps.is_empty() {
                            continue;
                        }
                        let qx = quantize_t16_input_f32(&xs[tok * d..(tok + 1) * d]);
                        for &(exp, w) in exps {
                            ref_expert_scalar_i8(
                                &exp,
                                w,
                                &qx,
                                d,
                                inter,
                                swiglu_limit,
                                &mut outs_ref[tok * d..(tok + 1) * d],
                            );
                        }
                    }

                    let mut max_abs = 0.0_f32;
                    for (&a, &b) in outs_pool.iter().zip(&outs_ref) {
                        let diff = (a - b).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                    }
                    assert!(
                        max_abs <= 1e-4,
                        "shared-expert batch parity failed (T={n_threads}, sc={sc_idx}, limit={swiglu_limit}): max_abs={max_abs}"
                    );
                }
            }
        }
    }

    #[test]
    fn t16_cpu_pool_park_and_wake_lifecycle() {
        let mut rng = XorShift64(0x9988_7766_5544_3322);
        let d = 256usize;
        let inter = 256usize;
        let exp = OwnedExpert::random(&mut rng, d, inter, 3, 3, 4);
        let x: Vec<f32> = (0..d).map(|_| rng.next_f32()).collect();
        let pool = T16CpuPool::with_spin_duration(4, Duration::from_micros(200));

        let mut out1 = vec![0.0_f32; d];
        pool.run_experts_swiglu_accumulate(&x, &[(exp.view(), 1.0)], d, inter, 7.0, &mut out1);

        // Sleep longer than the 200 us spin window so workers park on Condvar, then wake cleanly.
        thread::sleep(Duration::from_millis(5));
        let mut out2 = vec![0.0_f32; d];
        pool.run_experts_swiglu_accumulate(&x, &[(exp.view(), 1.0)], d, inter, 7.0, &mut out2);
        assert_eq!(out1, out2, "park-and-wake output must be bit-identical");
    }

    #[test]
    fn t16_cpu_pool_indexed_batch_and_per_group_sharding_parity() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        // `inter = 512` => `blocks_per_exp = 32 >= num_threads` exercises per-group sharding.
        let d = 512usize;
        let inter = 512usize;
        let experts: Vec<OwnedExpert> = (0u32..5)
            .map(|i| OwnedExpert::random(&mut rng, d, inter, 3 + (i % 2), 3, 4))
            .collect();
        let seq_len = 5usize;
        let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32()).collect();
        // Skewed routing: expert 0 shared by all 5 tokens, experts 1..4 single-token only.
        let token_ids: Vec<Vec<(usize, f32)>> = vec![
            vec![(0, 0.4), (1, 0.6)],
            vec![(0, 0.5), (2, 0.5)],
            vec![(0, 0.3), (3, 0.7)],
            vec![(0, 0.2), (4, 0.8)],
            vec![(0, 0.9)],
        ];
        let token_views: Vec<Vec<(T16HostExpertView<'_>, f32)>> = token_ids
            .iter()
            .map(|row| row.iter().map(|&(id, w)| (experts[id].view(), w)).collect())
            .collect();

        for n_threads in [1usize, 4, 7] {
            let pool = T16CpuPool::with_spin_duration(n_threads, Duration::from_micros(200));
            let mut out_batch = vec![0.0_f32; seq_len * d];
            let mut out_indexed = vec![0.0_f32; seq_len * d];
            pool.run_experts_batch_swiglu_accumulate(
                &xs,
                &token_views,
                d,
                inter,
                7.0,
                &mut out_batch,
            );
            pool.run_experts_indexed_batch_swiglu_accumulate(
                &xs,
                &token_ids,
                |id| experts[id].view(),
                d,
                inter,
                7.0,
                &mut out_indexed,
            );
            assert_eq!(
                out_batch, out_indexed,
                "indexed batch must be bit-identical to slice batch (T={n_threads})"
            );

            // Also verify single-active-token indexed path (`active_count == 1`).
            let single_ids = vec![vec![], vec![(0, 0.5), (2, 0.5)], vec![]];
            let mut out_single_ref = vec![0.0_f32; 3 * d];
            let mut out_single_idx = vec![0.0_f32; 3 * d];
            pool.run_experts_swiglu_accumulate(
                &xs[d..2 * d],
                &[(experts[0].view(), 0.5), (experts[2].view(), 0.5)],
                d,
                inter,
                7.0,
                &mut out_single_ref[d..2 * d],
            );
            pool.run_experts_indexed_batch_swiglu_accumulate(
                &xs[..3 * d],
                &single_ids,
                |id| experts[id].view(),
                d,
                inter,
                7.0,
                &mut out_single_idx,
            );
            assert_eq!(
                out_single_ref, out_single_idx,
                "single-active indexed path must be bit-identical (T={n_threads})"
            );
        }
    }

    #[test]
    #[ignore = "throughput microbenchmark; run with -- --ignored --nocapture"]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained microbenchmark covering L3-hot, cold-DRAM 1/4-exp, and DSpark-5 shared verify"
    )]
    fn t16_simd_throughput_bench() {
        let mut rng = XorShift64(0x0123_4567_89AB_CDEF);
        let d = 2304usize;
        let inter = 5120usize;
        let pool = T16CpuPool::global();
        let x: Vec<f32> = (0..d).map(|_| rng.next_f32()).collect();

        for &k in &[3u32, 4] {
            // 32 distinct experts (~221 MB at K=3, ~292 MB at K=4) to measure true cold-RAM
            // streaming bandwidth beyond L3 / 3D V-Cache, plus single-expert L3-hot latency.
            let n_pool = 32usize;
            let experts: Vec<OwnedExpert> = (0..n_pool)
                .map(|_| OwnedExpert::random(&mut rng, d, inter, k, k, k))
                .collect();
            let bytes_per_exp = experts[0].w1_codes.len()
                + experts[0].w1_scales.len()
                + experts[0].w3_codes.len()
                + experts[0].w3_scales.len()
                + experts[0].w2_codes.len()
                + experts[0].w2_scales.len();

            let mut out = vec![0.0_f32; d];
            // 1. L3-hot single expert
            let hot_exps = [(experts[0].view(), 0.5_f32)];
            for _ in 0..10 {
                out.fill(0.0);
                pool.run_experts_swiglu_accumulate(&x, &hot_exps, d, inter, 7.0, &mut out);
            }
            let hot_iters = 200usize;
            let t0 = Instant::now();
            for _ in 0..hot_iters {
                out.fill(0.0);
                pool.run_experts_swiglu_accumulate(&x, &hot_exps, d, inter, 7.0, &mut out);
            }
            let hot_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "[t16-bench-hot]  threads={} K={k} (1-exp L3-hot, {:.2} MB/exp): {:.3} ms/exp | {:.2} GB/s | out[0]={:.4}",
                pool.num_threads(),
                (bytes_per_exp as f64) / 1e6,
                (hot_s * 1e3) / (hot_iters as f64),
                ((bytes_per_exp as f64) * (hot_iters as f64)) / (hot_s * 1e9),
                out[0],
            );

            // 2. Cold-DRAM streaming: 1-expert/call cycling through 32 experts (> 200 MB)
            let cold_iters = 64usize;
            let t1 = Instant::now();
            for it in 0..cold_iters {
                let exps = [(experts[it % n_pool].view(), 0.5_f32)];
                out.fill(0.0);
                pool.run_experts_swiglu_accumulate(&x, &exps, d, inter, 7.0, &mut out);
            }
            let cold1_s = t1.elapsed().as_secs_f64();
            eprintln!(
                "[t16-bench-cold] threads={} K={k} (1-exp/call, 32-exp ring {:.0} MB): {:.3} ms/exp | {:.2} GB/s",
                pool.num_threads(),
                ((bytes_per_exp * n_pool) as f64) / 1e6,
                (cold1_s * 1e3) / (cold_iters as f64),
                ((bytes_per_exp as f64) * (cold_iters as f64)) / (cold1_s * 1e9),
            );

            // 3. Cold-DRAM streaming: 4-experts/call cycling through 32 experts
            let cold4_calls = 16usize;
            let t2 = Instant::now();
            for c in 0..cold4_calls {
                let b = (c * 4) % n_pool;
                let exps = [
                    (experts[b].view(), 0.25_f32),
                    (experts[(b + 1) % n_pool].view(), 0.25_f32),
                    (experts[(b + 2) % n_pool].view(), 0.25_f32),
                    (experts[(b + 3) % n_pool].view(), 0.25_f32),
                ];
                out.fill(0.0);
                pool.run_experts_swiglu_accumulate(&x, &exps, d, inter, 7.0, &mut out);
            }
            let cold4_s = t2.elapsed().as_secs_f64();
            let total_exps = cold4_calls * 4;
            eprintln!(
                "[t16-bench-cold] threads={} K={k} (4-exp/call, 32-exp ring {:.0} MB): {:.3} ms/exp ({:.3} ms/4-exp) | {:.2} GB/s",
                pool.num_threads(),
                ((bytes_per_exp * n_pool) as f64) / 1e6,
                (cold4_s * 1e3) / (total_exps as f64),
                (cold4_s * 1e3) / (cold4_calls as f64),
                ((bytes_per_exp as f64) * (total_exps as f64)) / (cold4_s * 1e9),
            );

            // 4. Cold-DRAM streaming: 5-token DSpark verify batch sharing 4 unique experts
            // (20 token-expert invocations collapsed to 4 DDR5 expert reads!).
            let xs5: Vec<f32> = (0..5 * d).map(|_| rng.next_f32()).collect();
            let mut outs5 = vec![0.0_f32; 5 * d];
            let verify_calls = 16usize;
            let t3 = Instant::now();
            for c in 0..verify_calls {
                let b = (c * 4) % n_pool;
                let shared: Vec<Vec<(T16HostExpertView<'_>, f32)>> = (0..5)
                    .map(|_| {
                        vec![
                            (experts[b].view(), 0.25_f32),
                            (experts[(b + 1) % n_pool].view(), 0.25_f32),
                            (experts[(b + 2) % n_pool].view(), 0.25_f32),
                            (experts[(b + 3) % n_pool].view(), 0.25_f32),
                        ]
                    })
                    .collect();
                outs5.fill(0.0);
                pool.run_experts_batch_swiglu_accumulate(&xs5, &shared, d, inter, 7.0, &mut outs5);
            }
            let verify_s = t3.elapsed().as_secs_f64();
            let unique_exps = verify_calls * 4;
            let logical_exps = verify_calls * 20;
            eprintln!(
                "[t16-bench-dspark5] threads={} K={k} (5-tok x 4 shared exp = 20 logical / 4 unique): {:.3} ms/round ({:.3} ms/logical-exp) | {:.2} GB/s phys ({:.2} GB/s eff)",
                pool.num_threads(),
                (verify_s * 1e3) / (verify_calls as f64),
                (verify_s * 1e3) / (logical_exps as f64),
                ((bytes_per_exp as f64) * (unique_exps as f64)) / (verify_s * 1e9),
                ((bytes_per_exp as f64) * (logical_exps as f64)) / (verify_s * 1e9),
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies 1-row, 4-row, and multi-token 1r/2r parity across BatesS10/GaussS10/GaussS12 and K=2..=8"
    )]
    fn gauss_s10_and_s12_simd_matches_scalar_all_k_and_batches() {
        struct LocalRng(u64);
        impl LocalRng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                self.0 ^ (self.0 >> 32)
            }
            fn next_f32(&mut self) -> f32 {
                ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
            }
        }
        let mut rng = LocalRng(0x5120_9a05_cafe_1234);
        let d = 512usize;
        let n_chunks = d / 256;
        let qxs: Vec<T16QuantInput> = (0..9)
            .map(|_| {
                let x: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.4).collect();
                quantize_t16_input_f32(&x)
            })
            .collect();
        let qx_ptrs: Vec<*const T16QuantInput> = qxs.iter().map(std::ptr::from_ref).collect();

        for &gs in &[8u32, 8u32 | T16_GAUSS_S10_FLAG, 8u32 | T16_GAUSS_S12_FLAG] {
            for k_bits in 2u32..=8u32 {
                let row_c = n_chunks * t16_chunk_bytes(k_bits);
                let row_s = n_chunks * 2;
                let codes4: Vec<u8> = (0..4 * row_c)
                    .map(|_| (rng.next_u64() & 0xFF) as u8)
                    .collect();
                let mut scales4 = Vec::with_capacity(4 * row_s);
                for _ in 0..4 * n_chunks {
                    let s = f16::from_f32(0.02 + rng.next_f32().abs() * 0.15);
                    scales4.extend_from_slice(&s.to_le_bytes());
                }

                // 1-row and 4-row parity
                let got4 = dot_t16_4rows_i8(&codes4, &scales4, row_c, row_s, k_bits, gs, &qxs[0]);
                for r in 0..4 {
                    let rc = &codes4[r * row_c..(r + 1) * row_c];
                    let rs = &scales4[r * row_s..(r + 1) * row_s];
                    let want = dot_t16_row_i8_scalar(rc, rs, k_bits, gs, &qxs[0]);
                    let got1 = dot_t16_row_i8(rc, rs, k_bits, gs, &qxs[0]);
                    assert!(
                        (got1 - want).abs() <= 1e-4,
                        "1-row mismatch gs={gs:#x} K={k_bits} r={r}: got={got1} want={want}"
                    );
                    assert!(
                        (got4[r] - want).abs() <= 1e-4,
                        "4-row mismatch gs={gs:#x} K={k_bits} r={r}: got={} want={want}",
                        got4[r]
                    );
                }

                // Multi-token 1-row and 2-row parity (`M = 2..=9`)
                for m in [2usize, 3, 5, 6, 7, 9] {
                    let mut out1 = vec![0.0_f32; m];
                    let mut out2_0 = vec![0.0_f32; m];
                    let mut out2_1 = vec![0.0_f32; m];
                    // SAFETY: `qx_ptrs[..m]` are valid pointers to `qxs`.
                    unsafe {
                        dot_t16_row_multi_i8(
                            &codes4[..row_c],
                            &scales4[..row_s],
                            k_bits,
                            gs,
                            &qx_ptrs[..m],
                            &mut out1,
                        );
                        dot_t16_2rows_multi_i8(
                            &codes4[..2 * row_c],
                            &scales4[..2 * row_s],
                            row_c,
                            row_s,
                            k_bits,
                            gs,
                            &qx_ptrs[..m],
                            &mut out2_0,
                            &mut out2_1,
                        );
                    }
                    for j in 0..m {
                        let w0 = dot_t16_row_i8_scalar(
                            &codes4[..row_c],
                            &scales4[..row_s],
                            k_bits,
                            gs,
                            &qxs[j],
                        );
                        let w1 = dot_t16_row_i8_scalar(
                            &codes4[row_c..2 * row_c],
                            &scales4[row_s..2 * row_s],
                            k_bits,
                            gs,
                            &qxs[j],
                        );
                        assert!(
                            (out1[j] - w0).abs() <= 1e-4,
                            "multi-1r mismatch gs={gs:#x} K={k_bits} m={m} j={j}: got={} want={w0}",
                            out1[j]
                        );
                        assert!(
                            (out2_0[j] - w0).abs() <= 1e-4 && (out2_1[j] - w1).abs() <= 1e-4,
                            "multi-2r mismatch gs={gs:#x} K={k_bits} m={m} j={j}: got=({},{}) want=({w0},{w1})",
                            out2_0[j],
                            out2_1[j]
                        );
                    }
                }
            }
        }
    }
}
