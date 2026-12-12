//! Hand-tuned SIMD primitives for ARM64 NEON, x86_64 AVX-512 / AVX2+FMA, and scalar fallback.
//!
//! All public functions dispatch automatically to the best available ISA via [`CpuIsa::detect`],
//! and parallel matrix-vector / matrix-matrix kernels distribute work across CPU cores using
//! `rayon`.

use std::fmt;

use half::f16;
use rayon::prelude::*;

/// Block size for [`DType::Int4`](siphon::graph::DType::Int4) quantized weights.
pub const Q4_BLOCK_SIZE: usize = 32;

/// Byte size of one encoded [`Q4Block`] (`2 B` FP16 scale + `16 B` packed 4-bit nibbles = `18 B`).
pub const Q4_BLOCK_BYTES: usize = 18;

/// Detected host CPU SIMD instruction set architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuIsa {
    /// ARM64 Advanced SIMD (NEON, always available on `aarch64`).
    Neon,
    /// x86_64 AVX-512 Foundation (`avx512f`).
    Avx512,
    /// x86_64 AVX2 + FMA3 (`avx2` + `fma`).
    Avx2Fma,
    /// Portable scalar fallback.
    Scalar,
}

impl CpuIsa {
    /// Detects the widest SIMD instruction set supported by the current CPU at runtime.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                Self::Avx512
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                Self::Avx2Fma
            } else {
                Self::Scalar
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::Scalar
        }
    }

    /// Short lowercase identifier for diagnostics and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Neon => "aarch64-neon",
            Self::Avx512 => "x86_64-avx512f",
            Self::Avx2Fma => "x86_64-avx2-fma",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for CpuIsa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// 32-element 4-bit block-quantized weight block (`4.5 bits/element`, matching `DType::Int4`).
///
/// Layout (18 bytes, 2-byte aligned, identical to `siphon-metal`'s `Q4Block`):
/// - `scale_bits`: IEEE 754 `f16` scale factor stored as little-endian `u16`.
/// - `qs`: 16 bytes using split-half nibble packing:
///   - `qs[i] & 0x0F` encodes element `i` (`0..16`) as unsigned `0..=15`, decoded as `q - 8`.
///   - `qs[i] >> 4` encodes element `i + 16` (`16..32`) as unsigned `0..=15`, decoded as `q - 8`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4Block {
    /// IEEE 754 `f16` block scale factor bits.
    pub scale_bits: u16,
    /// Packed 4-bit unsigned nibbles (bias +8), split-half layout.
    pub qs: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<Q4Block>() == Q4_BLOCK_BYTES);
const _: () = assert!(std::mem::align_of::<Q4Block>() == 2);

impl Q4Block {
    /// Quantizes 32 `f32` weights into a single symmetric `Q4Block` (`q in [-8, +7]`).
    #[must_use]
    pub fn quantize(values: &[f32; Q4_BLOCK_SIZE]) -> Self {
        let mut amax = 0.0_f32;
        for &v in values {
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let scale_f16 = f16::from_f32(scale);

        let mut qs = [0u8; 16];
        for (i, slot) in qs.iter_mut().enumerate() {
            let q_lo = ((values[i] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8).clamp(0, 15);
            let q_hi =
                ((values[i + 16] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8).clamp(0, 15);
            let lo = u8::try_from(q_lo).unwrap_or(0);
            let hi = u8::try_from(q_hi).unwrap_or(0);
            *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }

        Self {
            scale_bits: scale_f16.to_bits(),
            qs,
        }
    }

    /// Dequantizes this block back into 32 `f32` values.
    #[must_use]
    pub fn dequantize(&self) -> [f32; Q4_BLOCK_SIZE] {
        let scale = f16::from_bits(self.scale_bits).to_f32();
        let mut out = [0.0_f32; Q4_BLOCK_SIZE];
        for (i, &byte) in self.qs.iter().enumerate() {
            let lo = i32::from(byte & 0x0F) - 8;
            let hi = i32::from(byte >> 4) - 8;
            out[i] = (lo as f32) * scale;
            out[i + 16] = (hi as f32) * scale;
        }
        out
    }
}

/// Quantizes a row-major `f32` weight matrix `[out_features, in_features]` into packed
/// [`Q4Block`]s. `in_features` must be a multiple of [`Q4_BLOCK_SIZE`] (32).
#[must_use]
pub fn quantize_q4_matrix(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<Q4Block> {
    assert_eq!(weights.len(), out_features * in_features);
    assert!(
        in_features.is_multiple_of(Q4_BLOCK_SIZE),
        "in_features ({in_features}) must be divisible by {Q4_BLOCK_SIZE}"
    );
    let blocks_per_row = in_features / Q4_BLOCK_SIZE;
    let total_blocks = out_features * blocks_per_row;
    let mut blocks = vec![
        Q4Block {
            scale_bits: 0,
            qs: [0; 16],
        };
        total_blocks
    ];

    blocks
        .par_chunks_mut(blocks_per_row)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let src_row = &weights[row * in_features..(row + 1) * in_features];
            for (b, dst) in dst_row.iter_mut().enumerate() {
                let slice = &src_row[b * Q4_BLOCK_SIZE..(b + 1) * Q4_BLOCK_SIZE];
                let arr: &[f32; Q4_BLOCK_SIZE] = slice.try_into().expect("chunk len 32");
                *dst = Q4Block::quantize(arr);
            }
        });

    blocks
}

/// Computes `silu(x) = x / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Computes the tanh approximation of GELU matching `ReferenceCpuBackend`.
#[inline]
#[must_use]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Computes the dot product of two equal-length `f32` slices using the best available SIMD ISA.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and `a.len() == b.len()`.
        unsafe { aarch64_neon::dot_f32_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime and `a.len() == b.len()`.
            return unsafe { x86_simd::dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime and `a.len() == b.len()`.
            return unsafe { x86_simd::dot_f32_avx2(a, b) };
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

/// Computes the dot product between an `f32` input vector and a row of packed [`Q4Block`]s.
#[inline]
#[must_use]
pub fn dot_q4(x: &[f32], blocks: &[Q4Block]) -> f32 {
    debug_assert_eq!(x.len(), blocks.len() * Q4_BLOCK_SIZE);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and lengths match.
        unsafe { aarch64_neon::dot_q4_neon(x, blocks) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime and lengths match.
            return unsafe { x86_simd::dot_q4_avx2(x, blocks) };
        }
        dot_q4_scalar(x, blocks)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_q4_scalar(x, blocks)
    }
}

/// Scalar 4-accumulator dot product fallback.
#[inline]
#[must_use]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Scalar Q4 dot product fallback.
#[inline]
#[must_use]
pub fn dot_q4_scalar(x: &[f32], blocks: &[Q4Block]) -> f32 {
    let mut total = 0.0_f32;
    for (bi, blk) in blocks.iter().enumerate() {
        let scale = f16::from_bits(blk.scale_bits).to_f32();
        let xb = &x[bi * Q4_BLOCK_SIZE..(bi + 1) * Q4_BLOCK_SIZE];
        let mut acc = 0.0_f32;
        for (i, &byte) in blk.qs.iter().enumerate() {
            let lo = (i32::from(byte & 0x0F) - 8) as f32;
            let hi = (i32::from(byte >> 4) - 8) as f32;
            acc += xb[i] * lo + xb[i + 16] * hi;
        }
        total += acc * scale;
    }
    total
}

/// Multi-core SIMD linear projection `out = x @ w^T (+ bias)` for `[rows, in_features]`.
pub fn linear_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
) {
    debug_assert_eq!(x.len(), rows * in_features);
    debug_assert_eq!(w.len(), out_features * in_features);
    debug_assert_eq!(out.len(), rows * out_features);

    if rows == 1 {
        gemv_f32(x, w, bias, out, in_features, out_features);
        return;
    }

    // Parallelize over output rows across all batch*seq rows.
    let work_items = rows * out_features;
    if work_items < 256 || in_features * work_items < 8192 {
        for r in 0..rows {
            let x_row = &x[r * in_features..(r + 1) * in_features];
            let out_row = &mut out[r * out_features..(r + 1) * out_features];
            gemv_f32_single_thread(x_row, w, bias, out_row, in_features, out_features);
        }
        return;
    }

    out.par_chunks_mut(out_features)
        .enumerate()
        .for_each(|(r, out_row)| {
            let x_row = &x[r * in_features..(r + 1) * in_features];
            if rows >= rayon::current_num_threads() {
                gemv_f32_single_thread(x_row, w, bias, out_row, in_features, out_features);
            } else {
                gemv_f32(x_row, w, bias, out_row, in_features, out_features);
            }
        });
}

/// Multi-core SIMD matrix-vector multiply `out[o] = dot(x, w[o]) + bias[o]`.
pub fn gemv_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    in_features: usize,
    out_features: usize,
) {
    debug_assert_eq!(x.len(), in_features);
    debug_assert_eq!(w.len(), out_features * in_features);
    debug_assert_eq!(out.len(), out_features);

    if out_features * in_features < 16_384 {
        gemv_f32_single_thread(x, w, bias, out, in_features, out_features);
        return;
    }

    // Chunk output rows in multiples of 4 so the 4-row register-tiled NEON/AVX kernel hits
    // full DRAM bandwidth while minimizing rayon scheduling overhead.
    let threads = rayon::current_num_threads().max(1);
    let target_chunks = threads * 4;
    let raw_chunk = out_features.div_ceil(target_chunks);
    let chunk_rows = raw_chunk.div_ceil(4).saturating_mul(4).clamp(4, 256);

    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let o_start = chunk_idx * chunk_rows;
            let o_len = out_chunk.len();
            let w_slice = &w[o_start * in_features..(o_start + o_len) * in_features];
            let b_slice = bias.map(|b| &b[o_start..o_start + o_len]);
            gemv_f32_single_thread(x, w_slice, b_slice, out_chunk, in_features, o_len);
        });
}

/// Multi-core SIMD 4-bit block-quantized GEMV `out[o] = dot_q4(x, w_q4[o])`.
pub fn gemv_q4_f32(
    x: &[f32],
    w_q4: &[Q4Block],
    out: &mut [f32],
    in_features: usize,
    out_features: usize,
) {
    debug_assert_eq!(x.len(), in_features);
    debug_assert!(in_features.is_multiple_of(Q4_BLOCK_SIZE));
    let blocks_per_row = in_features / Q4_BLOCK_SIZE;
    debug_assert_eq!(w_q4.len(), out_features * blocks_per_row);
    debug_assert_eq!(out.len(), out_features);

    let threads = rayon::current_num_threads().max(1);
    let chunk_rows = out_features.div_ceil(threads * 4).clamp(4, 256);

    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let o_start = chunk_idx * chunk_rows;
            for (local_o, dst) in out_chunk.iter_mut().enumerate() {
                let o = o_start + local_o;
                let row_blocks = &w_q4[o * blocks_per_row..(o + 1) * blocks_per_row];
                *dst = dot_q4(x, row_blocks);
            }
        });
}

/// Multi-core SIMD fused `Linear + Add`: `out = x @ w^T + residual`.
pub fn fused_linear_add_f32(
    x: &[f32],
    w: &[f32],
    residual: &[f32],
    out: &mut [f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
) {
    debug_assert_eq!(residual.len(), rows * out_features);
    if rows == 1 {
        gemv_f32(x, w, Some(residual), out, in_features, out_features);
        return;
    }
    out.par_chunks_mut(out_features)
        .enumerate()
        .for_each(|(r, out_row)| {
            let x_row = &x[r * in_features..(r + 1) * in_features];
            let res_row = &residual[r * out_features..(r + 1) * out_features];
            gemv_f32_single_thread(x_row, w, Some(res_row), out_row, in_features, out_features);
        });
}

/// Multi-core SIMD fused `Gate + Up + SiluMul`: `out = silu(x @ gate_w^T) * (x @ up_w^T)`.
pub fn fused_gate_up_silu_f32(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    out: &mut [f32],
    rows: usize,
    in_features: usize,
    intermediate_size: usize,
) {
    debug_assert_eq!(x.len(), rows * in_features);
    debug_assert_eq!(gate_w.len(), intermediate_size * in_features);
    debug_assert_eq!(up_w.len(), intermediate_size * in_features);
    debug_assert_eq!(out.len(), rows * intermediate_size);

    let threads = rayon::current_num_threads().max(1);
    let chunk_rows = intermediate_size.div_ceil(threads * 4).clamp(4, 256);

    for r in 0..rows {
        let x_row = &x[r * in_features..(r + 1) * in_features];
        let out_row = &mut out[r * intermediate_size..(r + 1) * intermediate_size];
        if intermediate_size * in_features < 16_384 {
            for (i, dst) in out_row.iter_mut().enumerate() {
                let g = dot_f32(x_row, &gate_w[i * in_features..(i + 1) * in_features]);
                let u = dot_f32(x_row, &up_w[i * in_features..(i + 1) * in_features]);
                *dst = silu(g) * u;
            }
        } else {
            out_row
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let i_start = chunk_idx * chunk_rows;
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let i = i_start + local_i;
                        let g = dot_f32(x_row, &gate_w[i * in_features..(i + 1) * in_features]);
                        let u = dot_f32(x_row, &up_w[i * in_features..(i + 1) * in_features]);
                        *dst = silu(g) * u;
                    }
                });
        }
    }
}

/// Computes `RMSNorm` across `rows` rows of width `cols`.
pub fn rmsnorm_f32(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    rows: usize,
    eps: f32,
    one_plus_weight: bool,
) {
    let cols = x.len() / rows;
    debug_assert_eq!(w.len(), cols);
    debug_assert_eq!(out.len(), x.len());

    let run_row = |row: &[f32], dst: &mut [f32]| {
        let sum_sq = dot_f32(row, row);
        let inv_rms = 1.0 / (sum_sq / (cols as f32) + eps).sqrt();
        rmsnorm_scale_row(row, w, dst, inv_rms, one_plus_weight);
    };

    if rows == 1 {
        run_row(x, out);
    } else {
        out.par_chunks_mut(cols)
            .enumerate()
            .for_each(|(r, dst)| run_row(&x[r * cols..(r + 1) * cols], dst));
    }
}

/// Computes fused `Add + RMSNorm`: `out = RMSNorm(lhs + rhs, w)`.
pub fn fused_add_rmsnorm_f32(
    lhs: &[f32],
    rhs: &[f32],
    w: &[f32],
    out: &mut [f32],
    rows: usize,
    eps: f32,
    one_plus_weight: bool,
) {
    let cols = lhs.len() / rows;
    debug_assert_eq!(lhs.len(), rhs.len());
    debug_assert_eq!(w.len(), cols);
    debug_assert_eq!(out.len(), lhs.len());

    let run_row = |a: &[f32], b: &[f32], dst: &mut [f32]| {
        add_f32(a, b, dst);
        let sum_sq = dot_f32(dst, dst);
        let inv_rms = 1.0 / (sum_sq / (cols as f32) + eps).sqrt();
        rmsnorm_scale_inplace(dst, w, inv_rms, one_plus_weight);
    };

    if rows == 1 {
        run_row(lhs, rhs, out);
    } else {
        out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
            run_row(
                &lhs[r * cols..(r + 1) * cols],
                &rhs[r * cols..(r + 1) * cols],
                dst,
            );
        });
    }
}

/// Elementwise `out[i] = a[i] + b[i]` with SIMD vectorization.
pub fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and lengths match.
        unsafe { aarch64_neon::add_f32_neon(a, b, out) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime and lengths match.
            unsafe { x86_simd::add_f32_avx2(a, b, out) };
            return;
        }
        for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *d = x + y;
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *d = x + y;
        }
    }
}

/// Elementwise `out[i] = a[i] * b[i]` with SIMD vectorization.
pub fn mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and lengths match.
        unsafe { aarch64_neon::mul_f32_neon(a, b, out) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime and lengths match.
            unsafe { x86_simd::mul_f32_avx2(a, b, out) };
            return;
        }
        for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *d = x * y;
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *d = x * y;
        }
    }
}

/// Elementwise `out[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    if out.len() >= 16_384 {
        out.par_chunks_mut(1024)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let start = ci * 1024;
                let g_chunk = &gate[start..start + out_chunk.len()];
                let u_chunk = &up[start..start + out_chunk.len()];
                for ((d, &g), &u) in out_chunk.iter_mut().zip(g_chunk).zip(u_chunk) {
                    *d = silu(g) * u;
                }
            });
    } else {
        for ((d, &g), &u) in out.iter_mut().zip(gate).zip(up) {
            *d = silu(g) * u;
        }
    }
}

/// Elementwise `out[i] = gelu_tanh(x[i])`.
pub fn gelu_f32(x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    if out.len() >= 16_384 {
        out.par_chunks_mut(1024)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let start = ci * 1024;
                let x_chunk = &x[start..start + out_chunk.len()];
                for (d, &v) in out_chunk.iter_mut().zip(x_chunk) {
                    *d = gelu_tanh(v);
                }
            });
    } else {
        for (d, &v) in out.iter_mut().zip(x) {
            *d = gelu_tanh(v);
        }
    }
}

fn gemv_f32_single_thread(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    in_features: usize,
    out_features: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // 4-row tiled NEON GEMV reuses `x` vector loads 4x across 4 output rows.
        let mut o = 0usize;
        while o + 4 <= out_features {
            let w0 = &w[o * in_features..(o + 1) * in_features];
            let w1 = &w[(o + 1) * in_features..(o + 2) * in_features];
            let w2 = &w[(o + 2) * in_features..(o + 3) * in_features];
            let w3 = &w[(o + 3) * in_features..(o + 4) * in_features];
            // SAFETY: NEON is mandatory on aarch64 and all slices have length `in_features`.
            let [d0, d1, d2, d3] = unsafe { aarch64_neon::dot4_f32_neon(x, w0, w1, w2, w3) };
            if let Some(b) = bias {
                out[o] = d0 + b[o];
                out[o + 1] = d1 + b[o + 1];
                out[o + 2] = d2 + b[o + 2];
                out[o + 3] = d3 + b[o + 3];
            } else {
                out[o] = d0;
                out[o + 1] = d1;
                out[o + 2] = d2;
                out[o + 3] = d3;
            }
            o += 4;
        }
        while o < out_features {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let acc = dot_f32(x, w_row);
            out[o] = bias.map_or(acc, |b| acc + b[o]);
            o += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (o, dst) in out.iter_mut().enumerate().take(out_features) {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let acc = dot_f32(x, w_row);
            *dst = bias.map_or(acc, |b| acc + b[o]);
        }
    }
}

fn rmsnorm_scale_row(row: &[f32], w: &[f32], dst: &mut [f32], inv_rms: f32, one_plus_weight: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and lengths match.
        unsafe { aarch64_neon::rmsnorm_scale_neon(row, w, dst, inv_rms, one_plus_weight) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if one_plus_weight {
            for ((d, &x), &wt) in dst.iter_mut().zip(row).zip(w) {
                *d = x * inv_rms * (1.0 + wt);
            }
        } else {
            for ((d, &x), &wt) in dst.iter_mut().zip(row).zip(w) {
                *d = x * inv_rms * wt;
            }
        }
    }
}

fn rmsnorm_scale_inplace(dst: &mut [f32], w: &[f32], inv_rms: f32, one_plus_weight: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and lengths match.
        unsafe { aarch64_neon::rmsnorm_scale_inplace_neon(dst, w, inv_rms, one_plus_weight) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if one_plus_weight {
            for (d, &wt) in dst.iter_mut().zip(w) {
                *d = *d * inv_rms * (1.0 + wt);
            }
        } else {
            for (d, &wt) in dst.iter_mut().zip(w) {
                *d = *d * inv_rms * wt;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_neon {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s8, vdupq_n_u8,
        vfmaq_f32, vget_high_s8, vget_high_s16, vget_low_s8, vget_low_s16, vld1q_f32, vld1q_u8,
        vmovl_s8, vmovl_s16, vmulq_f32, vreinterpretq_s8_u8, vshrq_n_u8, vst1q_f32, vsubq_s8,
    };

    use half::f16;

    use super::{Q4_BLOCK_SIZE, Q4Block};

    /// 4-accumulator unrolled NEON dot product (`16 f32/iter`).
    #[inline]
    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: Caller guarantees `a` and `b` have at least `n` readable f32 elements.
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);

            let mut i = 0usize;
            while i + 16 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                i += 4;
            }

            let sum01 = vaddq_f32(acc0, acc1);
            let sum23 = vaddq_f32(acc2, acc3);
            let mut total = vaddvq_f32(vaddq_f32(sum01, sum23));

            while i < n {
                total += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            total
        }
    }

    /// 4-output-row register-tiled NEON dot product reusing each `x` vector load 4x.
    #[inline]
    pub unsafe fn dot4_f32_neon(
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
    ) -> [f32; 4] {
        let n = x.len();
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        // SAFETY: Caller guarantees all five slices have length `n`.
        unsafe {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut b0 = vdupq_n_f32(0.0);
            let mut b1 = vdupq_n_f32(0.0);
            let mut b2 = vdupq_n_f32(0.0);
            let mut b3 = vdupq_n_f32(0.0);

            let mut i = 0usize;
            while i + 8 <= n {
                let xv0 = vld1q_f32(xp.add(i));
                let xv1 = vld1q_f32(xp.add(i + 4));
                a0 = vfmaq_f32(a0, xv0, vld1q_f32(p0.add(i)));
                b0 = vfmaq_f32(b0, xv1, vld1q_f32(p0.add(i + 4)));
                a1 = vfmaq_f32(a1, xv0, vld1q_f32(p1.add(i)));
                b1 = vfmaq_f32(b1, xv1, vld1q_f32(p1.add(i + 4)));
                a2 = vfmaq_f32(a2, xv0, vld1q_f32(p2.add(i)));
                b2 = vfmaq_f32(b2, xv1, vld1q_f32(p2.add(i + 4)));
                a3 = vfmaq_f32(a3, xv0, vld1q_f32(p3.add(i)));
                b3 = vfmaq_f32(b3, xv1, vld1q_f32(p3.add(i + 4)));
                i += 8;
            }
            while i + 4 <= n {
                let xv = vld1q_f32(xp.add(i));
                a0 = vfmaq_f32(a0, xv, vld1q_f32(p0.add(i)));
                a1 = vfmaq_f32(a1, xv, vld1q_f32(p1.add(i)));
                a2 = vfmaq_f32(a2, xv, vld1q_f32(p2.add(i)));
                a3 = vfmaq_f32(a3, xv, vld1q_f32(p3.add(i)));
                i += 4;
            }

            let mut r0 = vaddvq_f32(vaddq_f32(a0, b0));
            let mut r1 = vaddvq_f32(vaddq_f32(a1, b1));
            let mut r2 = vaddvq_f32(vaddq_f32(a2, b2));
            let mut r3 = vaddvq_f32(vaddq_f32(a3, b3));

            while i < n {
                let xv = *xp.add(i);
                r0 += xv * *p0.add(i);
                r1 += xv * *p1.add(i);
                r2 += xv * *p2.add(i);
                r3 += xv * *p3.add(i);
                i += 1;
            }
            [r0, r1, r2, r3]
        }
    }

    /// NEON 4-bit block-quantized dot product (`32 weights/block`, split-half nibble unpack).
    #[inline]
    pub unsafe fn dot_q4_neon(x: &[f32], blocks: &[Q4Block]) -> f32 {
        let xp = x.as_ptr();
        // SAFETY: Caller guarantees `x.len() == blocks.len() * 32`.
        unsafe {
            let mask_0f = vdupq_n_u8(0x0F);
            let bias_8 = vdupq_n_s8(8);
            let mut total = vdupq_n_f32(0.0);

            for (bi, blk) in blocks.iter().enumerate() {
                let scale = vdupq_n_f32(f16::from_bits(blk.scale_bits).to_f32());
                let raw = vld1q_u8(blk.qs.as_ptr());

                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), bias_8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias_8);

                let lo_s16_0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo_s16_1 = vmovl_s8(vget_high_s8(lo_s8));
                let hi_s16_0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi_s16_1 = vmovl_s8(vget_high_s8(hi_s8));

                let base = xp.add(bi * Q4_BLOCK_SIZE);

                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_0)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_s16_0)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_1)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_s16_1)));

                let f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_0)));
                let f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_s16_0)));
                let f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_1)));
                let f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_s16_1)));

                let mut acc0 = vmulq_f32(f0, vld1q_f32(base));
                let mut acc1 = vmulq_f32(f1, vld1q_f32(base.add(4)));
                let mut acc2 = vmulq_f32(f2, vld1q_f32(base.add(8)));
                let mut acc3 = vmulq_f32(f3, vld1q_f32(base.add(12)));

                acc0 = vfmaq_f32(acc0, f4, vld1q_f32(base.add(16)));
                acc1 = vfmaq_f32(acc1, f5, vld1q_f32(base.add(20)));
                acc2 = vfmaq_f32(acc2, f6, vld1q_f32(base.add(24)));
                acc3 = vfmaq_f32(acc3, f7, vld1q_f32(base.add(28)));

                let block_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
                total = vfmaq_f32(total, block_vec, scale);
            }

            vaddvq_f32(total)
        }
    }

    #[inline]
    pub unsafe fn add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: Caller guarantees equal lengths `n`.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(
                    op.add(i),
                    vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
                );
                vst1q_f32(
                    op.add(i + 4),
                    vaddq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4))),
                );
                vst1q_f32(
                    op.add(i + 8),
                    vaddq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8))),
                );
                vst1q_f32(
                    op.add(i + 12),
                    vaddq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12))),
                );
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    op.add(i),
                    vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
                );
                i += 4;
            }
            while i < n {
                *op.add(i) = *ap.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }

    #[inline]
    pub unsafe fn mul_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: Caller guarantees equal lengths `n`.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(
                    op.add(i),
                    vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
                );
                vst1q_f32(
                    op.add(i + 4),
                    vmulq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4))),
                );
                vst1q_f32(
                    op.add(i + 8),
                    vmulq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8))),
                );
                vst1q_f32(
                    op.add(i + 12),
                    vmulq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12))),
                );
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    op.add(i),
                    vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
                );
                i += 4;
            }
            while i < n {
                *op.add(i) = *ap.add(i) * *bp.add(i);
                i += 1;
            }
        }
    }

    #[inline]
    pub unsafe fn rmsnorm_scale_neon(
        row: &[f32],
        w: &[f32],
        dst: &mut [f32],
        inv_rms: f32,
        one_plus_weight: bool,
    ) {
        let n = row.len();
        let xp = row.as_ptr();
        let wp = w.as_ptr();
        let op = dst.as_mut_ptr();
        // SAFETY: Caller guarantees equal lengths `n`.
        unsafe {
            let vinv = vdupq_n_f32(inv_rms);
            let vone = vdupq_n_f32(1.0);
            let mut i = 0usize;
            if one_plus_weight {
                while i + 4 <= n {
                    let xv = vmulq_f32(vld1q_f32(xp.add(i)), vinv);
                    let wv = vaddq_f32(vone, vld1q_f32(wp.add(i)));
                    vst1q_f32(op.add(i), vmulq_f32(xv, wv));
                    i += 4;
                }
                while i < n {
                    *op.add(i) = *xp.add(i) * inv_rms * (1.0 + *wp.add(i));
                    i += 1;
                }
            } else {
                while i + 4 <= n {
                    let xv = vmulq_f32(vld1q_f32(xp.add(i)), vinv);
                    let wv = vld1q_f32(wp.add(i));
                    vst1q_f32(op.add(i), vmulq_f32(xv, wv));
                    i += 4;
                }
                while i < n {
                    *op.add(i) = *xp.add(i) * inv_rms * *wp.add(i);
                    i += 1;
                }
            }
        }
    }

    #[inline]
    pub unsafe fn rmsnorm_scale_inplace_neon(
        dst: &mut [f32],
        w: &[f32],
        inv_rms: f32,
        one_plus_weight: bool,
    ) {
        let n = dst.len();
        let wp = w.as_ptr();
        let op = dst.as_mut_ptr();
        // SAFETY: Caller guarantees equal lengths `n`.
        unsafe {
            let vinv = vdupq_n_f32(inv_rms);
            let vone = vdupq_n_f32(1.0);
            let mut i = 0usize;
            if one_plus_weight {
                while i + 4 <= n {
                    let xv = vmulq_f32(vld1q_f32(op.add(i)), vinv);
                    let wv = vaddq_f32(vone, vld1q_f32(wp.add(i)));
                    vst1q_f32(op.add(i), vmulq_f32(xv, wv));
                    i += 4;
                }
                while i < n {
                    *op.add(i) = *op.add(i) * inv_rms * (1.0 + *wp.add(i));
                    i += 1;
                }
            } else {
                while i + 4 <= n {
                    let xv = vmulq_f32(vld1q_f32(op.add(i)), vinv);
                    let wv = vld1q_f32(wp.add(i));
                    vst1q_f32(op.add(i), vmulq_f32(xv, wv));
                    i += 4;
                }
                while i < n {
                    *op.add(i) = *op.add(i) * inv_rms * *wp.add(i);
                    i += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_simd {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_cvtss_f32, _mm_hadd_ps, _mm_loadu_si128,
        _mm_movehl_ps, _mm_set1_epi8, _mm_shuffle_ps, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi8,
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_reduce_add_ps, _mm512_setzero_ps,
    };

    use half::f16;

    use super::{Q4_BLOCK_SIZE, Q4Block};

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: AVX2+FMA enabled by target_feature and caller guarantees slice lengths >= n.
        unsafe {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            let mut i = 0usize;
            while i + 32 <= n {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 8)),
                    _mm256_loadu_ps(bp.add(i + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 16)),
                    _mm256_loadu_ps(bp.add(i + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 24)),
                    _mm256_loadu_ps(bp.add(i + 24)),
                    acc3,
                );
                i += 32;
            }
            while i + 8 <= n {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
                i += 8;
            }

            let sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            let lo = _mm256_castps256_ps128(sum);
            let hi = _mm256_extractf128_ps::<1>(sum);
            let v128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehl_ps(v128, v128);
            let sums = _mm_add_ps(v128, shuf);
            let shuf2 = _mm_shuffle_ps::<0x55>(sums, sums);
            let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

            while i < n {
                total += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: AVX-512F enabled by target_feature and caller guarantees slice lengths >= n.
        unsafe {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();

            let mut i = 0usize;
            while i + 64 <= n {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 16)),
                    _mm512_loadu_ps(bp.add(i + 16)),
                    acc1,
                );
                acc2 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 32)),
                    _mm512_loadu_ps(bp.add(i + 32)),
                    acc2,
                );
                acc3 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 48)),
                    _mm512_loadu_ps(bp.add(i + 48)),
                    acc3,
                );
                i += 64;
            }
            while i + 16 <= n {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
                i += 16;
            }

            let sum = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
            let mut total = _mm512_reduce_add_ps(sum);

            while i < n {
                total += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_avx2(x: &[f32], blocks: &[Q4Block]) -> f32 {
        let xp = x.as_ptr();
        // SAFETY: AVX2+FMA enabled by target_feature and `x.len() == blocks.len() * 32`.
        unsafe {
            let mask_0f = _mm_set1_epi8(0x0F);
            let bias_8 = _mm_set1_epi8(8);
            let mut total = _mm256_setzero_ps();

            for (bi, blk) in blocks.iter().enumerate() {
                let scale = _mm256_set1_ps(f16::from_bits(blk.scale_bits).to_f32());
                let raw = _mm_loadu_si128(blk.qs.as_ptr().cast());
                let lo_s8 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), bias_8);
                let hi_s8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), bias_8);

                let base = xp.add(bi * Q4_BLOCK_SIZE);
                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_s8)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_s8)));

                let mut acc0 = _mm256_mul_ps(f0, _mm256_loadu_ps(base));
                let mut acc1 = _mm256_mul_ps(f1, _mm256_loadu_ps(base.add(8)));
                acc0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(base.add(16)), acc0);
                acc1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(base.add(24)), acc1);

                total = _mm256_fmadd_ps(_mm256_add_ps(acc0, acc1), scale, total);
            }

            let lo = _mm256_castps256_ps128(total);
            let hi = _mm256_extractf128_ps::<1>(total);
            let v128 = _mm_add_ps(lo, hi);
            let h1 = _mm_hadd_ps(v128, v128);
            let h2 = _mm_hadd_ps(h1, h1);
            _mm_cvtss_f32(h2)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: AVX2 enabled by target_feature and lengths equal `n`.
        unsafe {
            let mut i = 0usize;
            while i + 8 <= n {
                _mm256_storeu_ps(
                    op.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))),
                );
                i += 8;
            }
            while i < n {
                *op.add(i) = *ap.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn mul_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: AVX2 enabled by target_feature and lengths equal `n`.
        unsafe {
            let mut i = 0usize;
            while i + 8 <= n {
                _mm256_storeu_ps(
                    op.add(i),
                    _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))),
                );
                i += 8;
            }
            while i < n {
                *op.add(i) = *ap.add(i) * *bp.add(i);
                i += 1;
            }
        }
    }
}
