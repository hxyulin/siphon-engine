//! Canonical `T16` Lookup-Free INT8 Trellis (`0 B` LUT, `S=10` 1,024-state tail-biting bitshift
//! trellis, `MUL=0x9597`, `K in {3, 4, 5, 6, 7}`) codec, O(1)-parallel decoder, unweighted
//! Viterbi encoder, and exact `L_diag^2` Viterbi + `L_256`-weighted closed-form scale LDLQ encoder
//! for DeepSeek-V4.1 routed MoE slabs.
//!
//! Bit-exact with Laminar's canonical CUDA (`laminar_ldlq_chunk_t16_k{3,4,5,6,7}`,
//! `laminar_moe_t16_k{3,4,5,6,7}_{gate_up_swiglu,w2_combine}_csr`), Metal, and Rust CPU kernels:
//! - `K = 3`: `48 B / 256w` (`1.5625 bpw` at g256)
//! - `K = 4`: `64 B / 256w` (`2.0625 bpw` at g256)
//! - `K = 5`: `80 B / 256w` (`2.5625 bpw` at g256)
//! - `K = 6`: `96 B / 256w` (`3.0625 bpw` at g256)
//! - `K = 7`: `112 B / 256w` (`3.5625 bpw` at g256)
//! - Zero codebook LUT (`0 B` LUT): hardware-native `(state * 0x9597) & 0xFFFF` byte-average XOR
//!   `0x80` -> signed `int8` for `__dp4a` / `vpavgb` / `vrhaddq_u8`.

use std::sync::OnceLock;

use half::f16;
pub use siphon_kernels::{
    T16_GAUSS_INV_RMS_F32, T16_GAUSS_INV_RMS_F64, T16_GAUSS_LUT_256_I8, T16_GAUSS_S10_FLAG,
    T16_GAUSS_S12_FLAG, T16_INV_RMS_F32, T16_INV_RMS_F64, T16_MUL, T16_S12_STATE_BITS,
    T16_STATE_BITS, t16_decode_i8, t16_gauss_decode_i8,
};

use crate::absvq::{dequant_nvfp4_row, fwht_256_inplace};

/// Number of `T16` (`S=10`) trellis states (`1,024`).
pub const T16_N_STATES: usize = 1 << T16_STATE_BITS;

/// Number of `T16` (`S=12`) trellis states (`4,096`).
pub const T16_S12_N_STATES: usize = 1 << T16_S12_STATE_BITS;

/// Returns packed payload byte count per 256-weight chunk (`32`, `48`, `64`, `80`, `96`, `112`, or `128` bytes).
#[must_use]
pub const fn t16_chunk_bytes(k_bits: u32) -> usize {
    match k_bits {
        2 => 32,
        3 => 48,
        4 => 64,
        5 => 80,
        6 => 96,
        7 => 112,
        8 => 128,
        _ => panic!("T16 only supports k_bits in 2..=8"),
    }
}

/// Cached unit-RMS `f32` decode table for all `1,024` `T16` Bates-2 states (exact match to CUDA `t16_unit_f32`).
#[must_use]
pub fn t16_unit_table_f32() -> &'static [f32; T16_N_STATES] {
    static TABLE: OnceLock<[f32; T16_N_STATES]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|s| f32::from(t16_decode_i8(s as u32)) * T16_INV_RMS_F32)
    })
}

/// Cached unit-RMS `f32` decode table for all `1,024` `S=10` Gaussian `T16` states.
#[must_use]
pub fn t16_gauss_s10_unit_table_f32() -> &'static [f32; T16_N_STATES] {
    static TABLE: OnceLock<[f32; T16_N_STATES]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|s| {
            f32::from(t16_gauss_decode_i8(s as u32, T16_STATE_BITS)) * T16_GAUSS_INV_RMS_F32
        })
    })
}

/// Cached unit-RMS `f32` decode table for all `4,096` `S=12` Gaussian `T16` states.
#[must_use]
pub fn t16_gauss_s12_unit_table_f32() -> &'static [f32; T16_S12_N_STATES] {
    static TABLE: OnceLock<[f32; T16_S12_N_STATES]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|s| {
            f32::from(t16_gauss_decode_i8(s as u32, T16_S12_STATE_BITS)) * T16_GAUSS_INV_RMS_F32
        })
    })
}

/// O(1)-parallel LSB-first circular decode of one 256-weight `T16` chunk in rotated (`H_256`) space.
/// Honors `T16_GAUSS_S10_FLAG` (bit 30) and `T16_GAUSS_S12_FLAG` (bit 29) in `group_shift`.
pub fn dequant_t16_chunk_rot(
    chunk_bytes: &[u8],
    scales: &[f16],
    k_bits: u32,
    group_shift: u32,
    out: &mut [f32; 256],
) {
    let ch_b = t16_chunk_bytes(k_bits);
    assert_eq!(chunk_bytes.len(), ch_b);
    let is_gauss_s12 = (group_shift & T16_GAUSS_S12_FLAG) != 0;
    let is_gauss_s10 = (group_shift & T16_GAUSS_S10_FLAG) != 0;
    let gshift = group_shift & 0x1FFF_FFFF;
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = if is_gauss_s12 {
        T16_S12_STATE_BITS as usize
    } else {
        T16_STATE_BITS as usize
    };
    let total_bits = 128 * k;
    let unit: &[f32] = if is_gauss_s12 {
        t16_gauss_s12_unit_table_f32()
    } else if is_gauss_s10 {
        t16_gauss_s10_unit_table_f32()
    } else {
        t16_unit_table_f32()
    };
    let mut pos = 0usize;
    for (t, dst) in out.iter_mut().enumerate() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let mut st = 0usize;
        for b in 0..s_bits {
            let p = (pos + b) % total_bits;
            let bit = usize::from((chunk_bytes[p >> 3] >> (p & 7)) & 1);
            st |= bit << b;
        }
        let sc = scales[t >> gshift].to_f32();
        *dst = unit[st] * sc;
        pos += k_t;
    }
}

/// Decodes one `T16` row (`codes`, `scales`) and applies inverse `H_256` FWHT per chunk.
#[must_use]
pub fn dequant_t16_row(codes: &[u8], scales: &[f16], k_bits: u32, group_shift: u32) -> Vec<f32> {
    let ch_b = t16_chunk_bytes(k_bits);
    assert_eq!(codes.len() % ch_b, 0);
    let n_chunks = codes.len() / ch_b;
    let gshift = group_shift & 0x1FFF_FFFF;
    let scales_per_chunk = 256usize >> gshift;
    assert_eq!(scales.len(), n_chunks * scales_per_chunk);
    let mut out = vec![0.0_f32; n_chunks * 256];
    for ch in 0..n_chunks {
        let mut buf = [0.0_f32; 256];
        dequant_t16_chunk_rot(
            &codes[ch * ch_b..(ch + 1) * ch_b],
            &scales[ch * scales_per_chunk..(ch + 1) * scales_per_chunk],
            k_bits,
            group_shift,
            &mut buf,
        );
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

/// Fast CPU dot product between an already-rotated (`H_256`) activation vector `x_rot` and one
/// packed `T16` weight row (`codes`, `scales_u16` raw `f16` bits).
#[must_use]
pub fn dot_t16_rot_row(
    x_rot: &[f32],
    codes: &[u8],
    scales_u16: &[u16],
    k_bits: u32,
    group_shift: u32,
) -> f32 {
    let is_gauss_s12 = (group_shift & T16_GAUSS_S12_FLAG) != 0;
    let is_gauss_s10 = (group_shift & T16_GAUSS_S10_FLAG) != 0;
    let gshift = group_shift & 0x1FFF_FFFF;
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = if is_gauss_s12 {
        T16_S12_STATE_BITS as usize
    } else {
        T16_STATE_BITS as usize
    };
    let ch_b = t16_chunk_bytes(k_bits);
    let total_bits = 128 * k;
    let n_chunks = x_rot.len() / 256;
    assert_eq!(codes.len(), n_chunks * ch_b);
    let unit: &[f32] = if is_gauss_s12 {
        t16_gauss_s12_unit_table_f32()
    } else if is_gauss_s10 {
        t16_gauss_s10_unit_table_f32()
    } else {
        t16_unit_table_f32()
    };
    let mut acc = 0.0_f32;
    for ch in 0..n_chunks {
        let bytes = &codes[ch * ch_b..(ch + 1) * ch_b];
        let c0 = ch * 256;
        let mut pos = 0usize;
        for t in 0..256 {
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let mut st = 0usize;
            for b in 0..s_bits {
                let p = (pos + b) % total_bits;
                let bit = usize::from((bytes[p >> 3] >> (p & 7)) & 1);
                st |= bit << b;
            }
            let col = c0 + t;
            let sc = f16::from_bits(scales_u16[col >> gshift]).to_f32();
            acc = (unit[st] * sc).mul_add(x_rot[col], acc);
            pos += k_t;
        }
    }
    acc
}

/// Core 256-weight `T16` (`S=10`, `MUL=0x9597`) radix-factored 1,024-state Viterbi + 32-step
/// Seam-Stitch circular closure + diagonal-weighted closed-form optimal `f16` scale encoder,
/// matching Laminar `laminar_ldlq_chunk_t16_k{3,4,5,6,7}` bit-for-bit.
#[expect(
    clippy::too_many_lines,
    reason = "exact S=10 radix-factored Viterbi + 32-step Seam-Stitch + L_256 closed-form scale matching Laminar CUDA"
)]
fn encode_chunk_t16_core(
    k_bits: u32,
    w_tilde: &[f32; 256],
    l_256: Option<&[f32]>,
    out_chunk: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    let ch_b = t16_chunk_bytes(k_bits);
    assert_eq!(out_chunk.len(), ch_b);
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = T16_STATE_BITS as usize;
    let max_n_lo = 1usize << (s_bits - k_lo);
    let unit = t16_unit_table_f32();

    let l_diag_sq: [f32; 256] = match l_256 {
        Some(lm) => std::array::from_fn(|t| {
            let ld = lm[t * 256 + t];
            ld * ld
        }),
        None => [1.0_f32; 256],
    };

    let sum_sq: f32 = w_tilde.iter().map(|&v| v * v).sum();
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);
    let init_mult: f32 = match k_bits {
        2 => 0.90,
        3 => 1.00,
        4 => 1.03,
        5 => 1.06,
        6..=7 => 1.14,
        _ => 1.20,
    };
    let s_cand = f16::from_f32(rms * init_mult).to_f32().max(1e-7);

    let mut dp = [0.0_f32; T16_N_STATES];
    let mut dp_next = [0.0_f32; T16_N_STATES];
    let mut bp = vec![0u8; 256 * max_n_lo];

    // 32-step circular warmup (t = 31..0) converges tail-biting prior at wrap boundary.
    for t in (0..32).rev() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let n_pred = 1usize << k_t;
        let s_rem = s_bits - k_t;
        let n_lo = 1usize << s_rem;
        let wt = w_tilde[t];
        let ldt = l_diag_sq[t];
        for lo in 0..n_lo {
            let mut best_c = f32::INFINITY;
            for hi in 0..n_pred {
                let c = dp[(hi << s_rem) | lo];
                if c < best_c {
                    best_c = c;
                }
            }
            let st_base = lo << k_t;
            for u in 0..n_pred {
                let st = st_base | u;
                let d = unit[st].mul_add(s_cand, -wt);
                dp_next[st] = (d * d).mul_add(ldt, best_c);
            }
        }
        std::mem::swap(&mut dp, &mut dp_next);
    }

    for t in (0..256).rev() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let n_pred = 1usize << k_t;
        let s_rem = s_bits - k_t;
        let n_lo = 1usize << s_rem;
        let wt = w_tilde[t];
        let ldt = l_diag_sq[t];
        let base_bp = t * max_n_lo;
        for lo in 0..n_lo {
            let mut best_c = f32::INFINITY;
            let mut best_hi = 0u8;
            for hi in 0..n_pred {
                let c = dp[(hi << s_rem) | lo];
                if c < best_c {
                    best_c = c;
                    best_hi = hi as u8;
                }
            }
            bp[base_bp + lo] = best_hi;
            let st_base = lo << k_t;
            for u in 0..n_pred {
                let st = st_base | u;
                let d = unit[st].mul_add(s_cand, -wt);
                dp_next[st] = (d * d).mul_add(ldt, best_c);
            }
        }
        std::mem::swap(&mut dp, &mut dp_next);
    }

    let mut start_s = 0usize;
    let mut min_c = f32::INFINITY;
    for (i, &c) in dp.iter().enumerate() {
        if c < min_c {
            min_c = c;
            start_s = i;
        }
    }
    let mut states = [0usize; 256];
    let mut cur = start_s;
    for (t, slot) in states.iter_mut().enumerate() {
        *slot = cur;
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let s_rem = s_bits - k_t;
        let lo = cur >> k_t;
        cur = (usize::from(bp[t * max_n_lo + lo]) << s_rem) | lo;
    }

    if cur != start_s {
        let s24 = states[24];
        let s232 = states[232];
        dp.fill(f32::INFINITY);
        dp[s24] = 0.0;
        let mut bp_seam = vec![0u8; 48 * max_n_lo];
        for step in 0..48 {
            let t = (23 + 256 - step) & 255;
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let n_pred = 1usize << k_t;
            let s_rem = s_bits - k_t;
            let n_lo = 1usize << s_rem;
            let wt = w_tilde[t];
            let ldt = l_diag_sq[t];
            let base_bp = step * max_n_lo;
            for lo in 0..n_lo {
                let mut best_c = f32::INFINITY;
                let mut best_hi = 0u8;
                for hi in 0..n_pred {
                    let c = dp[(hi << s_rem) | lo];
                    if c < best_c {
                        best_c = c;
                        best_hi = hi as u8;
                    }
                }
                bp_seam[base_bp + lo] = best_hi;
                let st_base = lo << k_t;
                for u in 0..n_pred {
                    let st = st_base | u;
                    let d = unit[st].mul_add(s_cand, -wt);
                    dp_next[st] = (d * d).mul_add(ldt, best_c);
                }
            }
            std::mem::swap(&mut dp, &mut dp_next);
        }
        let mut st = s232;
        for step in (0..48).rev() {
            let t = (23 + 256 - step) & 255;
            states[t] = st;
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let s_rem = s_bits - k_t;
            let lo = st >> k_t;
            st = (usize::from(bp_seam[step * max_n_lo + lo]) << s_rem) | lo;
        }
        debug_assert_eq!(st, s24, "T16 48-step Seam-Stitch must close exact cycle");
    }

    let q_unit: [f32; 256] = std::array::from_fn(|i| unit[states[i]]);
    let (num, den) = if let Some(lm) = l_256 {
        let mut n = 0.0_f64;
        let mut d = 0.0_f64;
        for c in 0..256 {
            let ld = lm[c * 256 + c];
            let wl = f64::from(w_tilde[c] * ld);
            let ql = f64::from(q_unit[c] * ld);
            n += wl * ql;
            d += ql * ql;
        }
        (n, d)
    } else {
        let mut n = 0.0_f64;
        let mut d = 0.0_f64;
        for c in 0..256 {
            n += f64::from(w_tilde[c]) * f64::from(q_unit[c]);
            d += f64::from(q_unit[c]) * f64::from(q_unit[c]);
        }
        (n, d)
    };
    let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
    let sc_h = f16::from_f32(opt_s);

    out_chunk.fill(0);
    let mut bit_pos = 0usize;
    for (t, &st) in states.iter().enumerate() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let u = st & ((1usize << k_t) - 1);
        for b in 0..k_t {
            if ((u >> b) & 1) != 0 {
                out_chunk[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }

    if let Some(q_out) = q_rot_out {
        let sc = sc_h.to_f32();
        for (dst, &qv) in q_out.iter_mut().zip(&q_unit) {
            *dst = qv * sc;
        }
    }
    sc_h
}

/// Encodes one rotated 256-dim target chunk `w_tilde` into `T16` (`K in 3..=7`) using `L_diag^2`-
/// weighted radix-factored 1,024-state Viterbi + 32-step Seam-Stitch + `L_256`-optimal `f16` scale.
#[inline]
pub fn encode_chunk_ldlq_t16(
    k_bits: u32,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    out_chunk: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    encode_chunk_t16_core(k_bits, w_tilde, Some(l_256), out_chunk, q_rot_out)
}

/// Encodes one rotated 256-dim chunk `w_rot` into `T16` (`K in 3..=7`) without Hessian weighting.
#[inline]
pub fn encode_chunk_unweighted_t16(k_bits: u32, w_rot: &[f32; 256], out_chunk: &mut [u8]) -> f16 {
    encode_chunk_t16_core(k_bits, w_rot, None, out_chunk, None)
}

/// Encodes one unrotated `f32` row (`row.len() % 256 == 0`) into `T16` (`K in 3..=7`, `g256`)
/// without Hessian weighting (applies `H_256` per chunk, then unweighted 1,024-state Viterbi).
pub fn encode_row_t16(
    k_bits: u32,
    row: &[f32],
    group_shift: u32,
    out_codes: &mut [u8],
    out_scales: &mut [f16],
) {
    assert_eq!(group_shift, 8, "T16 requires g256 (group_shift == 8)");
    assert!(row.len().is_multiple_of(256));
    let n_chunks = row.len() / 256;
    let ch_b = t16_chunk_bytes(k_bits);
    assert_eq!(out_codes.len(), n_chunks * ch_b);
    assert_eq!(out_scales.len(), n_chunks);
    let mut blk = [0.0_f32; 256];
    for ch in 0..n_chunks {
        blk.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut blk);
        out_scales[ch] =
            encode_chunk_unweighted_t16(k_bits, &blk, &mut out_codes[ch * ch_b..(ch + 1) * ch_b]);
    }
}

/// Parallel CPU encoder converting a contiguous NVFP4 slab (`[n_rows, in_dim]`) into `T16` (`g256`,
/// `K in 3..=7`, returning `(codes_bytes, scales_f16_le_bytes)`).
#[must_use]
pub fn quantize_nvfp4_slab_to_t16(
    k_bits: u32,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(group_shift, 8, "T16 requires g256 (group_shift == 8)");
    assert!(in_dim.is_multiple_of(256));
    let n_chunks = in_dim / 256;
    let ch_b = t16_chunk_bytes(k_bits);
    let row_code_bytes = n_chunks * ch_b;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![0u8; n_rows * n_chunks * 2];
    if n_rows == 0 {
        return (codes, scales);
    }
    let _ = t16_unit_table_f32();
    let q_stride = in_dim / 2;
    let s_stride = in_dim / 16;
    let rows_per_exp = (n_rows / gs2.len().max(1)).max(1);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks * 2);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut frow = vec![0.0_f32; in_dim];
                let mut blk = [0.0_f32; 256];
                for lr in 0..take {
                    let gr = start + lr;
                    let exp_idx = (gr / rows_per_exp).min(gs2.len().saturating_sub(1));
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &nvfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        gs2[exp_idx],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let sc = encode_chunk_unweighted_t16(
                            k_bits,
                            &blk,
                            &mut c_part[lr * row_code_bytes + ch * ch_b
                                ..lr * row_code_bytes + (ch + 1) * ch_b],
                        );
                        let le = sc.to_le_bytes();
                        let s_off = (lr * n_chunks + ch) * 2;
                        s_part[s_off] = le[0];
                        s_part[s_off + 1] = le[1];
                    }
                }
            });
        }
    });
    (codes, scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_normal(state: &mut u64) -> f32 {
        let mut next_u = || {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
        };
        let u1 = next_u().max(1e-7);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    #[test]
    fn t16_unweighted_encode_decode_dot_parity_and_monotonic_sqnr() {
        let mut rng = 0x7160_0001_u64;
        let dim = 512usize;
        let w: Vec<f32> = (0..dim).map(|_| rand_normal(&mut rng) * 0.05).collect();
        let x: Vec<f32> = (0..dim).map(|_| rand_normal(&mut rng)).collect();
        let mut x_rot = x.clone();
        for ch in 0..(dim / 256) {
            let mut blk = [0.0_f32; 256];
            blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
            fwht_256_inplace(&mut blk);
            x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
        }

        let mut prev_sqnr = 0.0_f64;
        for k_bits in 2u32..=8 {
            let ch_b = t16_chunk_bytes(k_bits);
            let n_chunks = dim / 256;
            let mut codes = vec![0u8; n_chunks * ch_b];
            let mut scales = Vec::with_capacity(n_chunks);
            for ch in 0..n_chunks {
                let mut blk = [0.0_f32; 256];
                blk.copy_from_slice(&w[ch * 256..(ch + 1) * 256]);
                fwht_256_inplace(&mut blk);
                let sc = encode_chunk_unweighted_t16(
                    k_bits,
                    &blk,
                    &mut codes[ch * ch_b..(ch + 1) * ch_b],
                );
                scales.push(sc);
            }
            let recon = dequant_t16_row(&codes, &scales, k_bits, 8);
            let scales_u16: Vec<u16> = scales.iter().map(|s| s.to_bits()).collect();
            let dot_rot = dot_t16_rot_row(&x_rot, &codes, &scales_u16, k_bits, 8);
            let dot_ref: f32 = recon.iter().zip(&x).map(|(&a, &b)| a * b).sum();
            assert!(
                (dot_rot - dot_ref).abs() < 1e-4,
                "T16 K={k_bits} dot_rot ({dot_rot}) != dot_ref ({dot_ref})"
            );

            let sig: f64 = w.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let err: f64 = w
                .iter()
                .zip(&recon)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum();
            let sqnr = 10.0 * (sig / err.max(1e-30)).log10();
            eprintln!("[t16-unit] K={k_bits}: SQNR={sqnr:.3} dB");
            assert!(
                sqnr > prev_sqnr + 2.0,
                "T16 K={k_bits} SQNR ({sqnr:.3} dB) should improve >= 2 dB over K-1 ({prev_sqnr:.3} dB)"
            );
            prev_sqnr = sqnr;
        }
    }
}
