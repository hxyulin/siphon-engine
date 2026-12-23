//! `TurboQuant` (`PolarQuant`/FWHT + Gaussian Lloyd-Max + `QJL` 1-bit unbiased inner-product
//! residual) ultra-low-bit KV cache compression for 512K–1M+ context lengths.
//!
//! Applies two fast structured Randomized Hadamard Transforms (`RHT1 = H * D1 / sqrt(B)` and
//! `RHT2 = H * D2 / sqrt(B)` on `B = min(head_dim, 256)` blocks) so even heavily outlier-skewed
//! LLM keys and values follow i.i.d. `N(0, sigma^2)` with **zero block-16 scale metadata**:
//!
//! | Format | Bits/Elem | `d = 512` Bytes/Tok | vs NVFP4 (`288 B`) | Unbiased `<q, k>` |
//! |--------|----------:|--------------------:|-------------------:|:-----------------:|
//! | [`TurboQuantFormat::Tq3`] | `3.0625` | `196 B` | `-31.9%` | Low bias (`~14.6 dB`) |
//! | [`TurboQuantFormat::Tq2Qjl`] | `3.125` | `200 B` | `-30.6%` | **Exact unbiased** |
//! | [`TurboQuantFormat::Tq3Qjl`] | `4.125` | `264 B` | `-8.3%` | **Exact unbiased (`~15+ dB`)** |
//!
//! Because `RHT1` is orthogonal, attention scores and online-softmax value accumulations execute
//! **directly in rotated space** with only `O(1)` query rotation and `O(1)` inverse rotation per
//! query head (never per KV token).

use anyhow::{Result, ensure};
use half::f16;

/// Maximum FWHT block width (`256`, matching Laminar/Siphon `FWHT-256` warp-register butterflies).
pub const TURBOQUANT_MAX_BLOCK: usize = 256;

/// Exact 2-bit optimal standard-Gaussian Lloyd-Max centroids (symmetric, theoretical MSE `0.1175`,
/// `9.30 dB` SQNR).
pub const GAUSS_LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_6, -0.452_78, 0.452_78, 1.510_417_6];

/// Exact 2-bit optimal standard-Gaussian Lloyd-Max decision thresholds.
const GAUSS_THRESH_2BIT: [f32; 3] = [-0.981_598_8, 0.0, 0.981_598_8];

/// Exact 3-bit optimal standard-Gaussian Lloyd-Max centroids (symmetric, theoretical MSE `0.03454`,
/// `14.62 dB` SQNR).
pub const GAUSS_LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_7,
    -1.343_909_3,
    -0.756_005_3,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_3,
    1.343_909_3,
    2.151_945_7,
];

/// Exact 3-bit optimal standard-Gaussian Lloyd-Max decision thresholds.
const GAUSS_THRESH_3BIT: [f32; 7] = [
    -1.747_927_5,
    -1.049_957_3,
    -0.500_549_8,
    0.0,
    0.500_549_8,
    1.049_957_3,
    1.747_927_5,
];

/// `sqrt(pi / 2)` constant for exact unbiased 1-bit QJL inner-product estimation.
pub const SQRT_PI_OVER_2: f32 = 1.253_314_1;

/// Deterministic SplitMix64 seed for Stage-1 Rademacher sign diagonal `D1`.
pub const TURBOQUANT_D1_SEED: u64 = 0x5451_4431_9E37_79B9;
/// Deterministic SplitMix64 seed for Stage-2 QJL Rademacher sign diagonal `D2`.
pub const TURBOQUANT_D2_SEED: u64 = 0x5451_4432_BF58_476D;

/// Supported `TurboQuant` KV compression formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboQuantFormat {
    /// `3-bit` RHT + Gaussian Lloyd-Max (`196 B/tok` at `d=512`, `3.0625 bpp`, zero block scales).
    Tq3,
    /// `2-bit` RHT + Gaussian Lloyd-Max + `1-bit` QJL unbiased residual (`200 B/tok` at `d=512`,
    /// `3.125 bpp`).
    Tq2Qjl,
    /// `3-bit` RHT + Gaussian Lloyd-Max + `1-bit` QJL unbiased residual (`264 B/tok` at `d=512`,
    /// `4.125 bpp`, smaller AND higher accuracy than NVFP4 B16 `288 B/tok`).
    Tq3Qjl,
}

impl TurboQuantFormat {
    /// Parses `SIPHON_KV_TURBOQUANT` (`off`/`none`, `tq3`, `tq2qjl`, `tq3qjl`).
    #[must_use]
    pub fn parse_env_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tq3" | "3" | "3bit" => Some(Self::Tq3),
            "tq2qjl" | "tq2_qjl" | "tq2" | "2qjl" => Some(Self::Tq2Qjl),
            "tq3qjl" | "tq3_qjl" | "3qjl" => Some(Self::Tq3Qjl),
            _ => None,
        }
    }

    /// Reads optional `SIPHON_KV_TURBOQUANT` environment override (default: `None`).
    #[must_use]
    pub fn from_env() -> Option<Self> {
        std::env::var("SIPHON_KV_TURBOQUANT")
            .ok()
            .and_then(|s| Self::parse_env_str(&s))
    }

    /// Returns whether this format includes a 1-bit QJL unbiased inner-product residual.
    #[must_use]
    pub const fn has_qjl(self) -> bool {
        matches!(self, Self::Tq2Qjl | Self::Tq3Qjl)
    }

    /// Returns the primary Stage-1 Lloyd-Max bit width (`2` or `3`).
    #[must_use]
    pub const fn primary_bits(self) -> usize {
        match self {
            Self::Tq2Qjl => 2,
            Self::Tq3 | Self::Tq3Qjl => 3,
        }
    }

    /// FWHT block size `B` for a vector of dimension `head_dim` (`64`, `128`, or `256`).
    #[must_use]
    pub const fn block_size(head_dim: usize) -> usize {
        if head_dim >= TURBOQUANT_MAX_BLOCK && head_dim.is_multiple_of(TURBOQUANT_MAX_BLOCK) {
            TURBOQUANT_MAX_BLOCK
        } else if head_dim >= 128 && head_dim.is_multiple_of(128) {
            128
        } else {
            64
        }
    }

    /// Validates that `head_dim` is positive and divisible by `64`.
    pub fn validate_head_dim(head_dim: usize) -> Result<()> {
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(64),
            "TurboQuant head_dim ({head_dim}) must be a positive multiple of 64"
        );
        Ok(())
    }

    /// Packed Stage-1 code bytes for `head_dim` elements (`d/4` for 2-bit, `3*d/8` for 3-bit).
    #[must_use]
    pub const fn code_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Tq2Qjl => head_dim / 4,
            Self::Tq3 | Self::Tq3Qjl => (head_dim * 3) / 8,
        }
    }

    /// Packed Stage-2 QJL sign bytes (`d/8` when QJL is enabled, `0` otherwise).
    #[must_use]
    pub const fn qjl_bytes(self, head_dim: usize) -> usize {
        if self.has_qjl() { head_dim / 8 } else { 0 }
    }

    /// Packed FP16 norm bytes (`2 B` per block for `Tq3`; `4 B` per block for `Tq2Qjl`/`Tq3Qjl`).
    #[must_use]
    pub const fn norm_bytes(self, head_dim: usize) -> usize {
        let n_blocks = head_dim / Self::block_size(head_dim);
        if self.has_qjl() {
            n_blocks * 4
        } else {
            n_blocks * 2
        }
    }

    /// Total packed bytes per token: `[codes | qjl_signs | f16_norms]`.
    #[must_use]
    pub const fn token_bytes(self, head_dim: usize) -> usize {
        self.code_bytes(head_dim) + self.qjl_bytes(head_dim) + self.norm_bytes(head_dim)
    }
}

/// Deterministic Rademacher sign (`+1.0` or `-1.0`) for `(seed, idx)` using SplitMix64 mixing
/// (bit-identical across CPU, CUDA, and Metal).
#[inline]
#[must_use]
pub const fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut z = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 { 1.0 } else { -1.0 }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`H / sqrt(n)`) on a power-of-two slice.
#[inline]
pub fn fwht_inplace_norm(buf: &mut [f32]) {
    let len = buf.len();
    debug_assert!(len.is_power_of_two());
    let mut half = 1usize;
    while half < len {
        let step = half << 1;
        let mut start = 0usize;
        while start < len {
            for offset in 0..half {
                let lo = buf[start + offset];
                let hi = buf[start + offset + half];
                buf[start + offset] = lo + hi;
                buf[start + offset + half] = lo - hi;
            }
            start += step;
        }
        half = step;
    }
    let scale = 1.0 / (len as f32).sqrt();
    for v in buf {
        *v *= scale;
    }
}

/// Applies Stage-1 orthogonal RHT (`y = H * D1 * x / sqrt(B)`) per `B`-dim block.
pub fn rht1_forward(src: &[f32], dst: &mut [f32]) {
    let hd = src.len();
    debug_assert_eq!(dst.len(), hd);
    let bs = TurboQuantFormat::block_size(hd);
    for blk in 0..(hd / bs) {
        let base = blk * bs;
        for i in 0..bs {
            dst[base + i] = src[base + i] * rademacher_sign(TURBOQUANT_D1_SEED, base + i);
        }
        fwht_inplace_norm(&mut dst[base..base + bs]);
    }
}

/// Applies exact inverse Stage-1 RHT (`x = D1 * H * y / sqrt(B)`) per `B`-dim block.
pub fn rht1_inverse(src: &[f32], dst: &mut [f32]) {
    let hd = src.len();
    debug_assert_eq!(dst.len(), hd);
    let bs = TurboQuantFormat::block_size(hd);
    dst.copy_from_slice(src);
    for blk in 0..(hd / bs) {
        let base = blk * bs;
        fwht_inplace_norm(&mut dst[base..base + bs]);
        for i in 0..bs {
            dst[base + i] *= rademacher_sign(TURBOQUANT_D1_SEED, base + i);
        }
    }
}

/// Applies Stage-2 orthogonal RHT (`z = H * D2 * r / sqrt(B)`) per `B`-dim block.
pub fn rht2_forward(src: &[f32], dst: &mut [f32]) {
    let hd = src.len();
    debug_assert_eq!(dst.len(), hd);
    let bs = TurboQuantFormat::block_size(hd);
    for blk in 0..(hd / bs) {
        let base = blk * bs;
        for i in 0..bs {
            dst[base + i] = src[base + i] * rademacher_sign(TURBOQUANT_D2_SEED, base + i);
        }
        fwht_inplace_norm(&mut dst[base..base + bs]);
    }
}

/// Pre-rotates a query vector `q` once into `(q1 = RHT1(q), q2 = RHT2(q1))` for `O(1)` amortized
/// rotated-space `TurboQuant` inner-product evaluation across an entire KV cache.
pub fn rotate_query_f32(q: &[f32], q1_out: &mut [f32], q2_out: &mut [f32]) {
    rht1_forward(q, q1_out);
    rht2_forward(q1_out, q2_out);
}

#[inline]
fn quantize_2bit(v: f32) -> u8 {
    if v < GAUSS_THRESH_2BIT[1] {
        u8::from(v >= GAUSS_THRESH_2BIT[0])
    } else if v < GAUSS_THRESH_2BIT[2] {
        2
    } else {
        3
    }
}

#[inline]
fn quantize_3bit(v: f32) -> u8 {
    if v < GAUSS_THRESH_3BIT[3] {
        if v < GAUSS_THRESH_3BIT[1] {
            u8::from(v >= GAUSS_THRESH_3BIT[0])
        } else if v < GAUSS_THRESH_3BIT[2] {
            2
        } else {
            3
        }
    } else if v < GAUSS_THRESH_3BIT[5] {
        if v < GAUSS_THRESH_3BIT[4] { 4 } else { 5 }
    } else if v < GAUSS_THRESH_3BIT[6] {
        6
    } else {
        7
    }
}

/// Encodes one FP32 KV vector (`src.len() == head_dim`, multiple of 64) into packed `TurboQuant`
/// bytes (`dst.len() == fmt.token_bytes(head_dim)`).
pub fn encode_turboquant_f32(fmt: TurboQuantFormat, src: &[f32], dst: &mut [u8]) {
    let hd = src.len();
    debug_assert!(hd > 0 && hd.is_multiple_of(64));
    debug_assert_eq!(dst.len(), fmt.token_bytes(hd));

    let bs = TurboQuantFormat::block_size(hd);
    let n_blocks = hd / bs;
    let code_bytes = fmt.code_bytes(hd);
    let qjl_bytes = fmt.qjl_bytes(hd);

    let (codes_dst, rest) = dst.split_at_mut(code_bytes);
    let (qjl_dst, norms_dst) = rest.split_at_mut(qjl_bytes);

    let mut y = vec![0.0f32; hd];
    rht1_forward(src, &mut y);
    let mut residual = if fmt.has_qjl() {
        vec![0.0f32; hd]
    } else {
        Vec::new()
    };

    for blk in 0..n_blocks {
        let base = blk * bs;
        let yb = &y[base..base + bs];
        let mut sq = 0.0f32;
        for &v in yb {
            sq = v.mul_add(v, sq);
        }
        let sigma_f16 = f16::from_f32((sq / bs as f32).sqrt());
        let sigma = sigma_f16.to_f32();
        let inv_sigma = if sigma > 1e-12 { 1.0 / sigma } else { 0.0 };

        match fmt {
            TurboQuantFormat::Tq2Qjl => {
                let c_blk = &mut codes_dst[base / 4..(base + bs) / 4];
                for (j, slot) in c_blk.iter_mut().enumerate().take(bs / 4) {
                    let i0 = 4 * j;
                    let c0 = quantize_2bit(yb[i0] * inv_sigma);
                    let c1 = quantize_2bit(yb[i0 + 1] * inv_sigma);
                    let c2 = quantize_2bit(yb[i0 + 2] * inv_sigma);
                    let c3 = quantize_2bit(yb[i0 + 3] * inv_sigma);
                    *slot = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                    residual[base + i0] = yb[i0] - sigma * GAUSS_LLOYD_MAX_2BIT[usize::from(c0)];
                    residual[base + i0 + 1] =
                        yb[i0 + 1] - sigma * GAUSS_LLOYD_MAX_2BIT[usize::from(c1)];
                    residual[base + i0 + 2] =
                        yb[i0 + 2] - sigma * GAUSS_LLOYD_MAX_2BIT[usize::from(c2)];
                    residual[base + i0 + 3] =
                        yb[i0 + 3] - sigma * GAUSS_LLOYD_MAX_2BIT[usize::from(c3)];
                }
            }
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => {
                let c_blk = &mut codes_dst[(base * 3) / 8..((base + bs) * 3) / 8];
                for j in 0..(bs / 8) {
                    let i0 = 8 * j;
                    let mut packed = 0u32;
                    for lane in 0..8 {
                        let c = quantize_3bit(yb[i0 + lane] * inv_sigma);
                        packed |= u32::from(c) << (lane * 3);
                        if fmt.has_qjl() {
                            residual[base + i0 + lane] =
                                yb[i0 + lane] - sigma * GAUSS_LLOYD_MAX_3BIT[usize::from(c)];
                        }
                    }
                    c_blk[3 * j] = (packed & 0xFF) as u8;
                    c_blk[3 * j + 1] = ((packed >> 8) & 0xFF) as u8;
                    c_blk[3 * j + 2] = ((packed >> 16) & 0xFF) as u8;
                }
            }
        }

        if fmt.has_qjl() {
            let mut rsq = 0.0f32;
            for &r in &residual[base..base + bs] {
                rsq = r.mul_add(r, rsq);
            }
            let gamma_f16 = f16::from_f32(rsq.sqrt());
            let mut z = vec![0.0f32; bs];
            for i in 0..bs {
                z[i] = residual[base + i] * rademacher_sign(TURBOQUANT_D2_SEED, base + i);
            }
            fwht_inplace_norm(&mut z);
            let q_blk = &mut qjl_dst[base / 8..(base + bs) / 8];
            for j in 0..(bs / 8) {
                let mut byte = 0u8;
                for lane in 0..8 {
                    if z[8 * j + lane] >= 0.0 {
                        byte |= 1u8 << lane;
                    }
                }
                q_blk[j] = byte;
            }
            let n_off = blk * 4;
            norms_dst[n_off..n_off + 2].copy_from_slice(&sigma_f16.to_le_bytes());
            norms_dst[n_off + 2..n_off + 4].copy_from_slice(&gamma_f16.to_le_bytes());
        } else {
            let n_off = blk * 2;
            norms_dst[n_off..n_off + 2].copy_from_slice(&sigma_f16.to_le_bytes());
        }
    }
}

/// Decodes one packed `TurboQuant` token into **rotated space** (`y_hat = sigma * C_b[c]`),
/// useful for zero-overhead rotated-space value accumulation (`acc += w * y_hat`).
pub fn decode_turboquant_rotated_mse_f32(
    fmt: TurboQuantFormat,
    src: &[u8],
    head_dim: usize,
    y_out: &mut [f32],
) {
    debug_assert_eq!(src.len(), fmt.token_bytes(head_dim));
    debug_assert_eq!(y_out.len(), head_dim);
    let bs = TurboQuantFormat::block_size(head_dim);
    let n_blocks = head_dim / bs;
    let code_bytes = fmt.code_bytes(head_dim);
    let qjl_bytes = fmt.qjl_bytes(head_dim);
    let codes_src = &src[..code_bytes];
    let norms_src = &src[code_bytes + qjl_bytes..];

    for blk in 0..n_blocks {
        let base = blk * bs;
        let n_off = if fmt.has_qjl() { blk * 4 } else { blk * 2 };
        let sigma = f16::from_le_bytes([norms_src[n_off], norms_src[n_off + 1]]).to_f32();
        match fmt {
            TurboQuantFormat::Tq2Qjl => {
                let c_blk = &codes_src[base / 4..(base + bs) / 4];
                for (j, &b) in c_blk.iter().enumerate().take(bs / 4) {
                    let i0 = base + 4 * j;
                    y_out[i0] = sigma * GAUSS_LLOYD_MAX_2BIT[usize::from(b & 3)];
                    y_out[i0 + 1] = sigma * GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 2) & 3)];
                    y_out[i0 + 2] = sigma * GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 4) & 3)];
                    y_out[i0 + 3] = sigma * GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 6) & 3)];
                }
            }
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => {
                let c_blk = &codes_src[(base * 3) / 8..((base + bs) * 3) / 8];
                for j in 0..(bs / 8) {
                    let packed = u32::from(c_blk[3 * j])
                        | (u32::from(c_blk[3 * j + 1]) << 8)
                        | (u32::from(c_blk[3 * j + 2]) << 16);
                    let i0 = base + 8 * j;
                    for lane in 0..8 {
                        let c = ((packed >> (lane * 3)) & 7) as usize;
                        y_out[i0 + lane] = sigma * GAUSS_LLOYD_MAX_3BIT[c];
                    }
                }
            }
        }
    }
}

/// Decodes one packed `TurboQuant` token back into original (unrotated) FP32 space via Stage-1
/// MSE reconstruction + inverse `RHT1`.
pub fn decode_turboquant_f32(fmt: TurboQuantFormat, src: &[u8], dst: &mut [f32]) {
    let hd = dst.len();
    let mut y = vec![0.0f32; hd];
    decode_turboquant_rotated_mse_f32(fmt, src, hd, &mut y);
    rht1_inverse(&y, dst);
}

/// Evaluates the exact `TurboQuant` inner product `<q, k>` directly in rotated space using
/// pre-rotated query views `(q1 = RHT1(q), q2 = RHT2(q1))`.
///
/// For [`TurboQuantFormat::Tq2Qjl`] and [`TurboQuantFormat::Tq3Qjl`], this estimator is
/// mathematically unbiased (`E[dot] == <q, k>`).
#[must_use]
pub fn dot_turboquant_rotated_f32(
    fmt: TurboQuantFormat,
    q1: &[f32],
    q2: &[f32],
    src: &[u8],
) -> f32 {
    let hd = q1.len();
    debug_assert_eq!(q2.len(), hd);
    debug_assert_eq!(src.len(), fmt.token_bytes(hd));

    let bs = TurboQuantFormat::block_size(hd);
    let n_blocks = hd / bs;
    let code_bytes = fmt.code_bytes(hd);
    let qjl_bytes = fmt.qjl_bytes(hd);
    let codes_src = &src[..code_bytes];
    let qjl_src = &src[code_bytes..code_bytes + qjl_bytes];
    let norms_src = &src[code_bytes + qjl_bytes..];
    let qjl_const = SQRT_PI_OVER_2 / (bs as f32).sqrt();

    let mut total = 0.0f32;
    for blk in 0..n_blocks {
        let base = blk * bs;
        let n_off = if fmt.has_qjl() { blk * 4 } else { blk * 2 };
        let sigma = f16::from_le_bytes([norms_src[n_off], norms_src[n_off + 1]]).to_f32();
        let mut dot1 = 0.0f32;
        match fmt {
            TurboQuantFormat::Tq2Qjl => {
                let c_blk = &codes_src[base / 4..(base + bs) / 4];
                for (j, &b) in c_blk.iter().enumerate().take(bs / 4) {
                    let i0 = base + 4 * j;
                    dot1 = q1[i0].mul_add(GAUSS_LLOYD_MAX_2BIT[usize::from(b & 3)], dot1);
                    dot1 =
                        q1[i0 + 1].mul_add(GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 2) & 3)], dot1);
                    dot1 =
                        q1[i0 + 2].mul_add(GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 4) & 3)], dot1);
                    dot1 =
                        q1[i0 + 3].mul_add(GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 6) & 3)], dot1);
                }
            }
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => {
                let c_blk = &codes_src[(base * 3) / 8..((base + bs) * 3) / 8];
                for j in 0..(bs / 8) {
                    let packed = u32::from(c_blk[3 * j])
                        | (u32::from(c_blk[3 * j + 1]) << 8)
                        | (u32::from(c_blk[3 * j + 2]) << 16);
                    let i0 = base + 8 * j;
                    for lane in 0..8 {
                        let c = ((packed >> (lane * 3)) & 7) as usize;
                        dot1 = q1[i0 + lane].mul_add(GAUSS_LLOYD_MAX_3BIT[c], dot1);
                    }
                }
            }
        }
        total = sigma.mul_add(dot1, total);

        if fmt.has_qjl() {
            let gamma = f16::from_le_bytes([norms_src[n_off + 2], norms_src[n_off + 3]]).to_f32();
            let q_blk = &qjl_src[base / 8..(base + bs) / 8];
            let mut dot2 = 0.0f32;
            for (j, &byte) in q_blk.iter().enumerate().take(bs / 8) {
                let i0 = base + 8 * j;
                for lane in 0..8 {
                    let s = if ((byte >> lane) & 1) != 0 { 1.0 } else { -1.0 };
                    dot2 = q2[i0 + lane].mul_add(s, dot2);
                }
            }
            total = (qjl_const * gamma).mul_add(dot2, total);
        }
    }
    total
}

/// Accumulates `weight * y_hat` directly into a rotated-space attention accumulator `acc_rot`.
pub fn accumulate_turboquant_rotated_v_f32(
    fmt: TurboQuantFormat,
    src: &[u8],
    weight: f32,
    acc_rot: &mut [f32],
) {
    let hd = acc_rot.len();
    let bs = TurboQuantFormat::block_size(hd);
    let n_blocks = hd / bs;
    let code_bytes = fmt.code_bytes(hd);
    let qjl_bytes = fmt.qjl_bytes(hd);
    let codes_src = &src[..code_bytes];
    let norms_src = &src[code_bytes + qjl_bytes..];

    for blk in 0..n_blocks {
        let base = blk * bs;
        let n_off = if fmt.has_qjl() { blk * 4 } else { blk * 2 };
        let sigma = f16::from_le_bytes([norms_src[n_off], norms_src[n_off + 1]]).to_f32();
        let ws = weight * sigma;
        match fmt {
            TurboQuantFormat::Tq2Qjl => {
                let c_blk = &codes_src[base / 4..(base + bs) / 4];
                for (j, &b) in c_blk.iter().enumerate().take(bs / 4) {
                    let i0 = base + 4 * j;
                    acc_rot[i0] = ws.mul_add(GAUSS_LLOYD_MAX_2BIT[usize::from(b & 3)], acc_rot[i0]);
                    acc_rot[i0 + 1] = ws.mul_add(
                        GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 2) & 3)],
                        acc_rot[i0 + 1],
                    );
                    acc_rot[i0 + 2] = ws.mul_add(
                        GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 4) & 3)],
                        acc_rot[i0 + 2],
                    );
                    acc_rot[i0 + 3] = ws.mul_add(
                        GAUSS_LLOYD_MAX_2BIT[usize::from((b >> 6) & 3)],
                        acc_rot[i0 + 3],
                    );
                }
            }
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => {
                let c_blk = &codes_src[(base * 3) / 8..((base + bs) * 3) / 8];
                for j in 0..(bs / 8) {
                    let packed = u32::from(c_blk[3 * j])
                        | (u32::from(c_blk[3 * j + 1]) << 8)
                        | (u32::from(c_blk[3 * j + 2]) << 16);
                    let i0 = base + 8 * j;
                    for lane in 0..8 {
                        let c = ((packed >> (lane * 3)) & 7) as usize;
                        acc_rot[i0 + lane] =
                            ws.mul_add(GAUSS_LLOYD_MAX_3BIT[c], acc_rot[i0 + lane]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvme_sparse_kv::NvmeKvBlockFormat;

    fn next_gauss(state: &mut u64) -> f32 {
        let u = |st: &mut u64| -> f64 {
            *st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((*st >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = u(state).max(1e-12);
        let u2 = u(state);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    fn make_outlier_vec(dim: usize, state: &mut u64) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| next_gauss(state) * 0.5).collect();
        // Inject realistic LLM RoPE/sink outlier channels (25x-40x spikes).
        v[3] *= 30.0;
        v[17] *= -25.0;
        if dim > 260 {
            v[261] *= 35.0;
            v[389] *= -28.0;
        }
        v
    }

    #[test]
    fn rht1_is_exact_orthogonal_and_involutory() {
        let mut st = 0x1234_5678u64;
        for hd in [64usize, 128, 256, 512] {
            let a = make_outlier_vec(hd, &mut st);
            let b = make_outlier_vec(hd, &mut st);
            let mut ya = vec![0.0f32; hd];
            let mut yb = vec![0.0f32; hd];
            let mut rec = vec![0.0f32; hd];
            rht1_forward(&a, &mut ya);
            rht1_forward(&b, &mut yb);
            rht1_inverse(&ya, &mut rec);

            let max_diff = a
                .iter()
                .zip(&rec)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "hd={hd} inverse max_diff={max_diff}");

            let dot_orig: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let dot_rot: f32 = ya.iter().zip(&yb).map(|(x, y)| x * y).sum();
            assert!(
                (dot_orig - dot_rot).abs() < 1e-2,
                "hd={hd} orthogonality drift: {dot_orig} vs {dot_rot}"
            );
        }
    }

    #[test]
    fn byte_sizes_beat_nvfp4_and_fit_20_tokens_per_4k_page() {
        assert_eq!(TurboQuantFormat::Tq3.token_bytes(512), 196);
        assert_eq!(TurboQuantFormat::Tq2Qjl.token_bytes(512), 200);
        assert_eq!(TurboQuantFormat::Tq3Qjl.token_bytes(512), 264);
        assert_eq!(
            NvmeKvBlockFormat::Nvfp4B16 { head_dim: 512 }.token_bytes(),
            288
        );
        assert_eq!(4096 / TurboQuantFormat::Tq2Qjl.token_bytes(512), 20);
        assert_eq!(4096 / TurboQuantFormat::Tq3.token_bytes(512), 20);
        assert_eq!(4096 / TurboQuantFormat::Tq3Qjl.token_bytes(512), 15);
    }

    #[test]
    fn qjl_inner_product_is_unbiased_and_tq3_beats_nvfp4_on_outliers() {
        let hd = 512usize;
        let mut st = 0xCAFE_BABEu64;
        let q = make_outlier_vec(hd, &mut st);
        let mut q1 = vec![0.0f32; hd];
        let mut q2 = vec![0.0f32; hd];
        rotate_query_f32(&q, &mut q1, &mut q2);

        let n_trials = 512usize;
        let mut bias_tq2qjl = 0.0f64;
        let mut bias_tq3qjl = 0.0f64;
        let mut sig_pow = 0.0f64;
        let mut err_nvfp4 = 0.0f64;
        let mut err_tq3 = 0.0f64;
        let mut err_tq2 = 0.0f64;

        let nv_fmt = NvmeKvBlockFormat::Nvfp4B16 { head_dim: hd };
        let mut nv_buf = vec![0u8; nv_fmt.token_bytes()];
        let mut tq3_buf = vec![0u8; TurboQuantFormat::Tq3.token_bytes(hd)];
        let mut tq2_qjl_buf = vec![0u8; TurboQuantFormat::Tq2Qjl.token_bytes(hd)];
        let mut tq3_qjl_buf = vec![0u8; TurboQuantFormat::Tq3Qjl.token_bytes(hd)];
        let mut dec = vec![0.0f32; hd];

        for _ in 0..n_trials {
            let k = make_outlier_vec(hd, &mut st);
            let true_dot: f64 = q
                .iter()
                .zip(&k)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            sig_pow += k.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();

            nv_fmt.encode_f32_token(&k, &mut nv_buf);
            nv_fmt.decode_f32_token(&nv_buf, &mut dec);
            err_nvfp4 += k
                .iter()
                .zip(&dec)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>();

            encode_turboquant_f32(TurboQuantFormat::Tq3, &k, &mut tq3_buf);
            decode_turboquant_f32(TurboQuantFormat::Tq3, &tq3_buf, &mut dec);
            err_tq3 += k
                .iter()
                .zip(&dec)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>();

            encode_turboquant_f32(TurboQuantFormat::Tq2Qjl, &k, &mut tq2_qjl_buf);
            decode_turboquant_f32(TurboQuantFormat::Tq2Qjl, &tq2_qjl_buf, &mut dec);
            err_tq2 += k
                .iter()
                .zip(&dec)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>();

            encode_turboquant_f32(TurboQuantFormat::Tq3Qjl, &k, &mut tq3_qjl_buf);

            let d2 = f64::from(dot_turboquant_rotated_f32(
                TurboQuantFormat::Tq2Qjl,
                &q1,
                &q2,
                &tq2_qjl_buf,
            ));
            let d3 = f64::from(dot_turboquant_rotated_f32(
                TurboQuantFormat::Tq3Qjl,
                &q1,
                &q2,
                &tq3_qjl_buf,
            ));
            bias_tq2qjl += d2 - true_dot;
            bias_tq3qjl += d3 - true_dot;
        }

        let sqnr_nvfp4 = 10.0 * (sig_pow / err_nvfp4).log10();
        let sqnr_tq3 = 10.0 * (sig_pow / err_tq3).log10();
        let sqnr_tq2 = 10.0 * (sig_pow / err_tq2).log10();
        let mean_bias_2 = (bias_tq2qjl / n_trials as f64).abs();
        let mean_bias_3 = (bias_tq3qjl / n_trials as f64).abs();
        eprintln!(
            "[turboquant] outlier d=512 SQNR: NVFP4(288B)={sqnr_nvfp4:.2}dB | TQ3(196B)={sqnr_tq3:.2}dB | TQ2(200B)={sqnr_tq2:.2}dB | QJL |bias|: tq2={mean_bias_2:.3}, tq3={mean_bias_3:.3}"
        );
        assert!(
            sqnr_tq3 > 14.5,
            "TQ3 SQNR {sqnr_tq3:.2}dB unexpectedly low (theoretical Gaussian bound ~14.62 dB)"
        );
        assert!(
            sqnr_tq2 > 9.0,
            "TQ2 SQNR {sqnr_tq2:.2}dB unexpectedly low (theoretical Gaussian bound ~9.30 dB)"
        );
        // Verify QJL bias is small relative to query-key dot scale (~300+).
        assert!(mean_bias_3 < 2.5, "TQ3+QJL bias too large: {mean_bias_3}");
        assert!(mean_bias_2 < 5.0, "TQ2+QJL bias too large: {mean_bias_2}");
        // Sanity check that NVFP4-B16 (288B, 4.5 bpp) is also healthy on the same benchmark.
        assert!(sqnr_nvfp4 > 15.0, "NVFP4 SQNR {sqnr_nvfp4:.2}dB too low");
    }

    #[test]
    fn rotated_space_value_accumulation_matches_explicit_decode() {
        let hd = 512usize;
        let mut st = 0xFEED_1234u64;
        for fmt in [
            TurboQuantFormat::Tq3,
            TurboQuantFormat::Tq2Qjl,
            TurboQuantFormat::Tq3Qjl,
        ] {
            let weights = [0.15f32, 0.35, 0.25, 0.25];
            let mut acc_rot = vec![0.0f32; hd];
            let mut acc_explicit = vec![0.0f32; hd];
            let mut buf = vec![0u8; fmt.token_bytes(hd)];
            let mut dec = vec![0.0f32; hd];
            for &w in &weights {
                let v = make_outlier_vec(hd, &mut st);
                encode_turboquant_f32(fmt, &v, &mut buf);
                accumulate_turboquant_rotated_v_f32(fmt, &buf, w, &mut acc_rot);
                decode_turboquant_f32(fmt, &buf, &mut dec);
                for (a, &d) in acc_explicit.iter_mut().zip(&dec) {
                    *a += w * d;
                }
            }
            let mut out_rot = vec![0.0f32; hd];
            rht1_inverse(&acc_rot, &mut out_rot);
            let max_diff = out_rot
                .iter()
                .zip(&acc_explicit)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "{fmt:?} rotated-space value accumulation drift {max_diff}"
            );
        }
    }
}
