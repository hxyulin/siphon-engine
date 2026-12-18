//! Universal Gaussian `AbsVQ-8D` vector quantization codebooks, `INT8` per-row dense quantizer,
//! and shared Mistral 5 KV / MoE precision descriptors for both Metal and CUDA backends.

use half::{bf16, f16};

/// Universal 256-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 2 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_256_CB: &[u8; 256 * 8] = include_bytes!("../assets/absvq8d_u8_k256.bin");

/// Universal 4096-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 32 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_4096_CB: &[u8; 4096 * 8] = include_bytes!("../assets/absvq8d_u8_k4096.bin");

/// DSA KV cache storage precision for Mistral 5 (`NemoChonk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mistral5KvPrecision {
    /// Exact BF16 K/V cache (`1,024 B/tok/layer`).
    #[default]
    Bf16,
    /// Block-16 NVFP4 (`E2M1` nibbles + `F16` scales, `320 B/tok/layer`, 3.2x smaller; `KL ~ 0.0058`).
    Nvfp4,
}

/// Routed MoE expert storage precision for Mistral 5 (`NemoChonk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mistral5MoePrecision {
    /// Native checkpoint OCP MXFP4 (`4.25 bpw`, `E2M1` + block-32 `UE8M0`).
    #[default]
    Mxfp4,
    /// Universal `H_256` + `AbsVQ-8D-256` (`2.125 bpw`, `u16` codes + `f16` g128 scales; fits 1M KV in 32 GB).
    AbsVq256,
    /// Universal `H_256` + `AbsVQ-8D-4096` (`2.625 bpw` g128 or `2.5625 bpw` g256, 80B/256w + `f16` scales).
    AbsVq4096,
}

impl Mistral5MoePrecision {
    /// Log2 scale group size (`7` = 128 elements, `8` = 256 elements).
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        match self {
            Self::Mxfp4 => 5,
            Self::AbsVq256 | Self::AbsVq4096 => 7,
        }
    }
}

/// E2M1 dequantization LUT matching OCP MXFP4 / NVFP4.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// In-place normalized 256-point Fast Walsh-Hadamard Transform (`H_256 = H_256^T = H_256^-1`).
pub fn fwht_256_inplace(vec: &mut [f32; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let mut base = 0usize;
        while base < 256 {
            for idx in base..base + stride {
                let lo = vec[idx];
                let hi = vec[idx + stride];
                vec[idx] = lo + hi;
                vec[idx + stride] = lo - hi;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for elem in vec.iter_mut() {
        *elem *= 0.0625;
    }
}

/// Quantizes concatenated BF16 `[rows, k]` slices into per-row symmetric `INT8` (`i8` stored as `u8`)
/// plus per-row `f32` scales (`8.0 bpw`).
///
/// Each input slice `(bytes, rows)` must contain `rows * k * 2` BF16 bytes.
#[must_use]
pub fn quantize_bf16_slices_to_int8_host(
    slices: &[(&[u8], usize)],
    k: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total_rows: usize = slices.iter().map(|&(_, r)| r).sum();
    let mut q_out = vec![0u8; total_rows * k];
    let mut s_out = vec![0.0f32; total_rows];

    // Flatten slice offsets for parallel row quantization.
    let mut row_sources: Vec<(&[u8], usize)> = Vec::with_capacity(total_rows);
    for &(bytes, rows) in slices {
        let row_bytes = k * 2;
        for r in 0..rows {
            row_sources.push((bytes, r * row_bytes));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(total_rows.max(1));
    let chunk_rows = total_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut q_rem = q_out.as_mut_slice();
        let mut s_rem = s_out.as_mut_slice();
        let mut src_idx = 0usize;
        while src_idx < total_rows {
            let take = chunk_rows.min(total_rows - src_idx);
            let (q_chunk, q_next) = q_rem.split_at_mut(take * k);
            let (s_chunk, s_next) = s_rem.split_at_mut(take);
            q_rem = q_next;
            s_rem = s_next;
            let srcs = &row_sources[src_idx..src_idx + take];
            src_idx += take;

            scope.spawn(move || {
                for (local_r, &(bytes, byte_off)) in srcs.iter().enumerate() {
                    let row_b = &bytes[byte_off..byte_off + k * 2];
                    let mut amax = 0.0f32;
                    for c in 0..k {
                        let bits = u16::from_le_bytes([row_b[2 * c], row_b[2 * c + 1]]);
                        amax = amax.max(bf16::from_bits(bits).to_f32().abs());
                    }
                    let sc = (amax / 127.0).max(1e-12);
                    let inv_sc = sc.recip();
                    s_chunk[local_r] = sc;
                    let q_row = &mut q_chunk[local_r * k..(local_r + 1) * k];
                    for c in 0..k {
                        let bits = u16::from_le_bytes([row_b[2 * c], row_b[2 * c + 1]]);
                        let val = bf16::from_bits(bits).to_f32();
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "clamped strictly to [-127, 127]"
                        )]
                        let qi = (val * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        q_row[c] = qi.to_ne_bytes()[0];
                    }
                }
            });
        }
    });

    (q_out, s_out)
}

/// Precomputed float codebook + `0.5 * ||c||^2` for fast nearest-prototype encoding.
pub struct AbsVqCodebook {
    pub k: usize,
    pub vecs: Vec<[f32; 8]>,
    pub half_n2: Vec<f32>,
}

impl AbsVqCodebook {
    /// Builds an encoder codebook from raw `u8` (`scale = 1/64`) prototype bytes.
    #[must_use]
    pub fn from_u8_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len() % 8, 0);
        let k = bytes.len() / 8;
        let mut vecs = Vec::with_capacity(k);
        let mut half_n2 = Vec::with_capacity(k);
        for i in 0..k {
            let mut v = [0.0f32; 8];
            let mut s = 0.0f32;
            for j in 0..8 {
                let f = f32::from(bytes[i * 8 + j]) * (1.0 / 64.0);
                v[j] = f;
                s += f * f;
            }
            vecs.push(v);
            half_n2.push(0.5 * s);
        }
        Self { k, vecs, half_n2 }
    }

    /// Finds `(proto_idx, sign_mask_u8)` minimizing `||u - sgn * cb[idx]||^2`.
    #[must_use]
    pub fn encode_vec8(&self, u: &[f32; 8]) -> (u16, u8) {
        let mut a = [0.0f32; 8];
        let mut sgn = 0u8;
        for j in 0..8 {
            if u[j] < 0.0 {
                sgn |= 1u8 << j;
                a[j] = -u[j];
            } else {
                a[j] = u[j];
            }
        }
        let mut best_score = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for (idx, (c, &hn2)) in self.vecs.iter().zip(self.half_n2.iter()).enumerate() {
            let dot = a[0] * c[0]
                + a[1] * c[1]
                + a[2] * c[2]
                + a[3] * c[3]
                + a[4] * c[4]
                + a[5] * c[5]
                + a[6] * c[6]
                + a[7] * c[7];
            let score = dot - hn2;
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "codebook size <= 4096")]
        (best_idx as u16, sgn)
    }
}

/// Dequantizes a single OCP MXFP4 row (`k` elements, `k % 32 == 0`) into `out`.
pub fn dequant_mxfp4_row(q_row: &[u8], s_row: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let sc = if s_row[b] == 0 {
            0.0
        } else {
            f32::from_bits(u32::from(s_row[b]) << 23)
        };
        let qb = &q_row[b * 16..(b + 1) * 16];
        let ob = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qb[j];
            ob[2 * j] = E2M1_LUT[usize::from(byte & 0xF)] * sc;
            ob[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
        }
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-256` (`u16` codes `[k/8]` + `f16` scales `[k >> group_shift]`).
pub fn encode_row_absvq256(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    codes_out: &mut [u16],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 256);
    let k = row.len();
    assert_eq!(k % 256, 0);
    let group_size = 1usize << group_shift;
    assert!(group_size == 64 || group_size == 128 || group_size == 256);

    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        buf.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut buf);

        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let mut ss = 0.0f32;
            for &x in &buf[g_start..g_start + group_size] {
                ss += x * x;
            }
            #[expect(clippy::cast_precision_loss, reason = "group_size <= 256")]
            let rms = (ss / group_size as f32).sqrt();
            let sc_h = f16::from_f32(rms);
            let sc = sc_h.to_f32();
            scales_out[(ch * 256 + g_start) >> group_shift] = sc_h;
            let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };

            for v8 in 0..(group_size / 8) {
                let off = g_start + v8 * 8;
                let mut u = [0.0f32; 8];
                for j in 0..8 {
                    u[j] = buf[off + j] * inv_sc;
                }
                let (idx, sgn) = cb.encode_vec8(&u);
                codes_out[(ch * 256 + off) / 8] = (idx & 0xFF) | (u16::from(sgn) << 8);
            }
        }
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-4096` (`80B / 256w` packed payload + `f16` scales).
pub fn encode_row_absvq4096(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    payload_out: &mut [u8],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 4096);
    let k = row.len();
    assert_eq!(k % 256, 0);
    let group_size = 1usize << group_shift;
    assert!(group_size == 64 || group_size == 128 || group_size == 256);

    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        buf.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut buf);

        let mut idxs = [0u16; 32];
        let mut sgns = [0u8; 32];

        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let mut ss = 0.0f32;
            for &x in &buf[g_start..g_start + group_size] {
                ss += x * x;
            }
            #[expect(clippy::cast_precision_loss, reason = "group_size <= 256")]
            let rms = (ss / group_size as f32).sqrt();
            let sc_h = f16::from_f32(rms);
            let sc = sc_h.to_f32();
            scales_out[(ch * 256 + g_start) >> group_shift] = sc_h;
            let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };

            for v8 in 0..(group_size / 8) {
                let off = g_start + v8 * 8;
                let lane = off / 8;
                let mut u = [0.0f32; 8];
                for j in 0..8 {
                    u[j] = buf[off + j] * inv_sc;
                }
                let (idx, sgn) = cb.encode_vec8(&u);
                idxs[lane] = idx;
                sgns[lane] = sgn;
            }
        }

        let dst = &mut payload_out[ch * 80..(ch + 1) * 80];
        for p in 0..16 {
            let a = idxs[2 * p];
            let b = idxs[2 * p + 1];
            dst[p * 3] = (a & 0xFF) as u8;
            dst[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
            dst[p * 3 + 2] = (b >> 4) as u8;
        }
        dst[48..80].copy_from_slice(&sgns);
    }
}

/// Exact CPU reference dequantization of an `AbsVQ-8D-256` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq256(
    codes: &[u16],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let k = codes.len() * 8;
    let mut out = vec![0.0f32; k];
    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        for lane in 0..32 {
            let code = codes[ch * 32 + lane];
            let idx = usize::from(code & 0xFF);
            let sgn = (code >> 8) as u8;
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            for j in 0..8 {
                let mag = f32::from(cb_u8[idx * 8 + j]) * sc64;
                buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
            }
        }
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

/// Exact CPU reference dequantization of an `AbsVQ-8D-4096` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq4096(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let n_chunks = payload.len() / 80;
    let mut out = vec![0.0f32; n_chunks * 256];
    for ch in 0..n_chunks {
        let src = &payload[ch * 80..(ch + 1) * 80];
        let mut buf = [0.0f32; 256];
        for lane in 0..32 {
            let p = (lane >> 1) * 3;
            let idx = if (lane & 1) == 0 {
                usize::from(src[p]) | (usize::from(src[p + 1] & 0x0F) << 8)
            } else {
                usize::from(src[p + 1] >> 4) | (usize::from(src[p + 2]) << 4)
            };
            let sgn = src[48 + lane];
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            for j in 0..8 {
                let mag = f32::from(cb_u8[idx * 8 + j]) * sc64;
                buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
            }
        }
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

/// Parallel CPU encoder converting a contiguous MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-8D-256`
/// (`Vec<u8>` raw `u16` LE bytes + `Vec<u8>` raw `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq256(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
    let row_codes = k / 8;
    let row_scales = k >> group_shift;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (c_ch, c_next) = c_rem.split_at_mut(take * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq256(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut c_ch[lr * row_codes..(lr + 1) * row_codes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Parallel CPU encoder converting a contiguous MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-8D-4096`
/// (`80B / 256w` payload bytes + `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq4096(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
    let row_bytes = (k / 256) * 80;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq4096(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_256_is_involutory_and_absvq_roundtrips_high_sqnr() {
        let mut x = [0.0f32; 256];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut x {
            // Deterministic Irwin-Hall ~N(0, 1) pseudo-Gaussian vector (matching LLM weight stats).
            let mut sum = 0.0f32;
            for _ in 0..12 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                #[expect(clippy::cast_precision_loss, reason = "test PRNG")]
                let u = ((st >> 40) as f32) * (1.0 / 16_777_216.0);
                sum += u;
            }
            *v = sum - 6.0;
        }
        let orig = x;
        fwht_256_inplace(&mut x);
        fwht_256_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "fwht involution err {max_err}");

        let cb256 = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
        let mut codes256 = vec![0u16; 32];
        let mut s256 = vec![f16::ZERO; 2];
        encode_row_absvq256(&orig, &cb256, 7, &mut codes256, &mut s256);
        let dq256 = dequant_row_absvq256(&codes256, &s256, ABSVQ_256_CB, 7);
        let sig: f32 = orig.iter().map(|v| v * v).sum();
        let nse256: f32 = orig.iter().zip(&dq256).map(|(a, b)| (a - b).powi(2)).sum();
        let snr256 = 10.0 * (sig / nse256).log10();
        assert!(snr256 > 8.5, "AbsVQ-256 SQNR too low: {snr256:.2} dB");

        let cb4096 = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
        let mut p4096 = vec![0u8; 80];
        let mut s4096 = vec![f16::ZERO; 2];
        encode_row_absvq4096(&orig, &cb4096, 7, &mut p4096, &mut s4096);
        let dq4096 = dequant_row_absvq4096(&p4096, &s4096, ABSVQ_4096_CB, 7);
        let nse4096: f32 = orig.iter().zip(&dq4096).map(|(a, b)| (a - b).powi(2)).sum();
        let snr4096 = 10.0 * (sig / nse4096).log10();
        assert!(
            snr4096 > snr256 + 1.5,
            "AbsVQ-4096 ({snr4096:.2} dB) should beat AbsVQ-256 ({snr256:.2} dB)"
        );
    }
}
