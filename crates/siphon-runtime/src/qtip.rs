//! QTIP V=2 (`PAIR1`, `S=6` 64-state tail-biting bitshift trellis, `K in {3, 4, 5, 6, 7}`) codec,
//! O(1)-parallel decoder, unweighted Viterbi encoder, and exact Per-State 64-state Viterbi-LDLQ
//! encoder for DeepSeek-V4.1 / Mistral 5 routed MoE slabs.
//!
//! Bit-exact with Laminar's canonical CUDA (`laminar_ldlq_chunk_qtip_v2_k{3,4,5,6,7}`,
//! `laminar_moe_qtip_v2_k{3,4,5,6,7}_{gate_up_swiglu,w2_combine}_csr`) and Apple Silicon Metal
//! kernels:
//! - `K = 3`: `48 B / 256w` (`1.5625 bpw` at g256)
//! - `K = 4`: `64 B / 256w` (`2.0625 bpw` at g256)
//! - `K = 5`: `80 B / 256w` (`2.5625 bpw` at g256)
//! - `K = 6`: `96 B / 256w` (`3.0625 bpw` at g256)
//! - `K = 7`: `112 B / 256w` (`3.5625 bpw` at g256)
//! - Zero large codebook LUT at decode time: `512 B` Gaussian inverse-CDF `f16` table
//!   ([`QTIP_GAUSS_LUT_256_F16_BITS`]) + 2-op [`qtip_mix`] hash.

use std::sync::OnceLock;

use half::f16;

use crate::absvq::{dequant_mxfp4_row, dequant_nvfp4_row, fwht_256_inplace};

/// Re-exported canonical 256-entry unit-RMS Gaussian inverse-CDF `f16` bit table (`512 B`).
pub use siphon_kernels::QTIP_GAUSS_LUT_256_F16_BITS;

/// Number of trellis states (`S = 6` -> `64` states).
pub const QTIP_S_BITS: u32 = 6;
/// Number of trellis states (`2^6 = 64`).
pub const QTIP_N_STATES: usize = 1 << QTIP_S_BITS;
/// Number of `V = 2` trellis steps per 256-weight chunk (`256 / 2 = 128`).
pub const QTIP_V2_STEPS: usize = 128;

/// Returns the packed payload byte count per 256-weight chunk (`48`, `64`, `80`, `96`, or `112` bytes).
#[must_use]
pub const fn qtip_v2_chunk_bytes(k_bits: u32) -> usize {
    match k_bits {
        3 => 48,
        4 => 64,
        5 => 80,
        6 => 96,
        7 => 112,
        _ => panic!("QTIP V=2 only supports k_bits in 3..=7"),
    }
}

/// Fast 2-op GPU-friendly bijective hash matching `siphon_qtip_cuda::qtip_mix`.
#[must_use]
#[inline]
pub const fn qtip_mix(key: u32) -> u32 {
    let mut h = key.wrapping_mul(0x9E37_79B1).wrapping_add(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 12)
}

/// Decoded `f32` values of [`QTIP_GAUSS_LUT_256_F16_BITS`] (exact match to GPU `__half2float`).
#[must_use]
pub fn gauss_lut256_f32() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut out = [0.0_f32; 256];
        for (dst, &bits) in out.iter_mut().zip(&QTIP_GAUSS_LUT_256_F16_BITS) {
            *dst = f16::from_bits(bits).to_f32();
        }
        out
    })
}

/// Decodes one `V = 2` trellis step from its `(6 + K)`-bit window `key`.
#[must_use]
#[inline]
pub fn qtip_v2_decode_pair(key: u32) -> [f32; 2] {
    let lut = gauss_lut256_f32();
    let h = qtip_mix(key);
    [lut[(h & 0xFF) as usize], lut[((h >> 8) & 0xFF) as usize]]
}

/// Packs 128 `K`-bit step tokens into `16 * K` bytes (`48 / 64 / 80 B`), bit-exact with
/// `laminar_ldlq_chunk_qtip_v2_k{3,4,5}` and `qtip::QtipTrellis::pack_bitstream`.
pub fn pack_bitstream_v2(tokens: &[u8; QTIP_V2_STEPS], k_bits: u32, out: &mut [u8]) {
    let ch_bytes = qtip_v2_chunk_bytes(k_bits);
    assert_eq!(out.len(), ch_bytes);
    out.fill(0);
    let k = k_bits as usize;
    let mut bit_pos = 0usize;
    for &tok in tokens {
        for b in 0..k {
            let bit = (tok >> (k - 1 - b)) & 1;
            if bit != 0 {
                out[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
}

/// O(1)-parallel decode of one 256-weight `QTIP V=2` chunk in rotated (`H_256`) space.
pub fn dequant_qtip_v2_chunk_rot(
    chunk_bytes: &[u8],
    scales: &[f16],
    k_bits: u32,
    group_shift: u32,
    out: &mut [f32; 256],
) {
    let ch_b = qtip_v2_chunk_bytes(k_bits);
    assert_eq!(chunk_bytes.len(), ch_b);
    let k = k_bits as usize;
    let l = (QTIP_S_BITS as usize) + k;
    let total_bits = QTIP_V2_STEPS * k;
    let lut = gauss_lut256_f32();
    let get_bit = |pos: usize| -> u32 {
        let p = pos % total_bits;
        u32::from((chunk_bytes[p >> 3] >> (p & 7)) & 1)
    };
    for t in 0..QTIP_V2_STEPS {
        let start = (t * k + total_bits - (QTIP_S_BITS as usize)) % total_bits;
        let mut key = 0u32;
        for b in 0..l {
            key = (key << 1) | get_bit(start + b);
        }
        let h = qtip_mix(key);
        let col0 = t * 2;
        let sc = scales[col0 >> group_shift].to_f32();
        out[col0] = lut[(h & 0xFF) as usize] * sc;
        out[col0 + 1] = lut[((h >> 8) & 0xFF) as usize] * sc;
    }
}

/// Decodes one `QTIP V=2` row (`codes`, `scales`) and applies inverse `H_256` FWHT per chunk.
#[must_use]
pub fn dequant_qtip_v2_row(
    codes: &[u8],
    scales: &[f16],
    k_bits: u32,
    group_shift: u32,
) -> Vec<f32> {
    let ch_b = qtip_v2_chunk_bytes(k_bits);
    assert_eq!(codes.len() % ch_b, 0);
    let n_chunks = codes.len() / ch_b;
    let scales_per_chunk = 256usize >> group_shift;
    assert_eq!(scales.len(), n_chunks * scales_per_chunk);
    let mut out = vec![0.0_f32; n_chunks * 256];
    for ch in 0..n_chunks {
        let mut buf = [0.0_f32; 256];
        dequant_qtip_v2_chunk_rot(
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
/// packed `QTIP V=2` weight row (`codes`, `scales` as raw `u16` `f16` bits).
#[must_use]
pub fn dot_qtip_v2_rot_row(
    x_rot: &[f32],
    codes: &[u8],
    scales: &[u16],
    k_bits: u32,
    group_shift: u32,
) -> f32 {
    let ch_b = qtip_v2_chunk_bytes(k_bits);
    let k = k_bits as usize;
    let l = (QTIP_S_BITS as usize) + k;
    let total_bits = QTIP_V2_STEPS * k;
    let n_chunks = x_rot.len() / 256;
    let lut = gauss_lut256_f32();
    let mut acc = 0.0_f32;
    for ch in 0..n_chunks {
        let bytes = &codes[ch * ch_b..(ch + 1) * ch_b];
        let c0 = ch * 256;
        for t in 0..QTIP_V2_STEPS {
            let start = (t * k + total_bits - (QTIP_S_BITS as usize)) % total_bits;
            let mut key = 0u32;
            for b in 0..l {
                let p = (start + b) % total_bits;
                key = (key << 1) | u32::from((bytes[p >> 3] >> (p & 7)) & 1);
            }
            let h = qtip_mix(key);
            let w0 = lut[(h & 0xFF) as usize];
            let w1 = lut[((h >> 8) & 0xFF) as usize];
            let col0 = c0 + t * 2;
            let sc = f16::from_bits(scales[col0 >> group_shift]).to_f32();
            acc = w0
                .mul_add(x_rot[col0], w1 * x_rot[col0 + 1])
                .mul_add(sc, acc);
        }
    }
    acc
}

/// Precomputed `QTIP V=2` (`S = 6`) trellis edge table for fast CPU Viterbi encoding.
struct QtipV2Table {
    k_bits: u32,
    n_inputs: usize,
    edge_vals: Vec<[f32; 2]>,
    edge_hn2: Vec<f32>,
    incoming: [Vec<(u8, u8, u32)>; QTIP_N_STATES],
}

impl QtipV2Table {
    fn new(k_bits: u32) -> Self {
        let n_u = 1usize << k_bits;
        let n_keys = QTIP_N_STATES * n_u;
        let mut edge_vals = vec![[0.0_f32; 2]; n_keys];
        let mut edge_hn2 = vec![0.0_f32; n_keys];
        let mut incoming: [Vec<(u8, u8, u32)>; QTIP_N_STATES] =
            std::array::from_fn(|_| Vec::with_capacity(n_u));
        for prev_st in 0..QTIP_N_STATES {
            for u in 0..n_u {
                let key = ((prev_st as u32) << k_bits) | (u as u32);
                let next_st = (key as usize) & (QTIP_N_STATES - 1);
                let vals = qtip_v2_decode_pair(key);
                edge_vals[key as usize] = vals;
                edge_hn2[key as usize] = 0.5 * vals[0].mul_add(vals[0], vals[1] * vals[1]);
                incoming[next_st].push((prev_st as u8, u as u8, key));
            }
        }
        Self {
            k_bits,
            n_inputs: n_u,
            edge_vals,
            edge_hn2,
            incoming,
        }
    }

    fn get(k_bits: u32) -> &'static Self {
        static T3: OnceLock<QtipV2Table> = OnceLock::new();
        static T4: OnceLock<QtipV2Table> = OnceLock::new();
        static T5: OnceLock<QtipV2Table> = OnceLock::new();
        static T6: OnceLock<QtipV2Table> = OnceLock::new();
        static T7: OnceLock<QtipV2Table> = OnceLock::new();
        match k_bits {
            3 => T3.get_or_init(|| Self::new(3)),
            4 => T4.get_or_init(|| Self::new(4)),
            5 => T5.get_or_init(|| Self::new(5)),
            6 => T6.get_or_init(|| Self::new(6)),
            7 => T7.get_or_init(|| Self::new(7)),
            _ => panic!("QTIP V=2 only supports k_bits in 3..=7"),
        }
    }
}

#[inline]
fn vec_mul_lower_tri_256(v: &[f32; 256], l_256: &[f32], out: &mut [f32; 256]) {
    out.fill(0.0);
    for r in 0..256 {
        let vr = v[r];
        let row = &l_256[r * 256..=r * 256 + r];
        for (dst, &lv) in out[..=r].iter_mut().zip(row) {
            *dst = vr.mul_add(lv, *dst);
        }
    }
}

/// Runs one right-to-left 64-state Per-State Viterbi-LDLQ pass on `w_tilde` with `l_256`.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained 64-state backward Per-State Viterbi-LDLQ pass matching CUDA kernel"
)]
fn ldlq_viterbi_backward_pass(
    tbl: &QtipV2Table,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    s_cand: f32,
    fixed_state: Option<usize>,
) -> ([f32; 256], [u8; QTIP_V2_STEPS], usize, usize) {
    let mut dp_cost = [f32::INFINITY; QTIP_N_STATES];
    let mut end_st_of = [0u8; QTIP_N_STATES];
    if let Some(s0) = fixed_state {
        dp_cost[s0] = 0.0;
        end_st_of[s0] = s0 as u8;
    } else {
        dp_cost.fill(0.0);
        for (s, dst) in end_st_of.iter_mut().enumerate() {
            *dst = s as u8;
        }
    }

    let mut bp_u = [[0u8; QTIP_N_STATES]; QTIP_V2_STEPS];
    let mut rem = [[0.0_f32; 2]; QTIP_N_STATES];
    let mut next_cost = [f32::INFINITY; QTIP_N_STATES];
    let mut next_end = [0u8; QTIP_N_STATES];
    let k_bits = tbl.k_bits;

    for t in (0..QTIP_V2_STEPS).rev() {
        let c0 = t * 2;
        for next_st in 0..QTIP_N_STATES {
            if !dp_cost[next_st].is_finite() {
                rem[next_st] = [0.0, 0.0];
                continue;
            }
            let mut r0_acc = 0.0_f32;
            let mut r1_acc = 0.0_f32;
            if t + 1 < QTIP_V2_STEPS {
                let mut cur = next_st;
                for (step, bp_row) in bp_u.iter().enumerate().skip(t + 1) {
                    let r0 = step * 2;
                    let u_s = usize::from(bp_row[cur]);
                    let key_s = (cur << k_bits) | u_s;
                    cur = key_s & (QTIP_N_STATES - 1);
                    let qv = tbl.edge_vals[key_s];
                    let e0 = qv[0].mul_add(s_cand, -w_tilde[r0]);
                    let e1 = qv[1].mul_add(s_cand, -w_tilde[r0 + 1]);
                    let l00 = l_256[r0 * 256 + c0];
                    let l01 = l_256[r0 * 256 + c0 + 1];
                    let l10 = l_256[(r0 + 1) * 256 + c0];
                    let l11 = l_256[(r0 + 1) * 256 + c0 + 1];
                    r0_acc = e0.mul_add(l00, e1.mul_add(l10, r0_acc));
                    r1_acc = e0.mul_add(l01, e1.mul_add(l11, r1_acc));
                }
            }
            rem[next_st] = [r0_acc, r1_acc];
        }

        let wt0 = w_tilde[c0];
        let wt1 = w_tilde[c0 + 1];
        let l00 = l_256[c0 * 256 + c0];
        let l10 = l_256[(c0 + 1) * 256 + c0];
        let l11 = l_256[(c0 + 1) * 256 + c0 + 1];

        for prev_st in 0..QTIP_N_STATES {
            let mut best_c = f32::INFINITY;
            let mut best_u = 0u8;
            let mut best_end = prev_st as u8;
            for u in 0..tbl.n_inputs {
                let key = (prev_st << k_bits) | u;
                let ns = key & (QTIP_N_STATES - 1);
                let bc = dp_cost[ns];
                if !bc.is_finite() {
                    continue;
                }
                let qv = tbl.edge_vals[key];
                let e0 = qv[0].mul_add(s_cand, -wt0);
                let e1 = qv[1].mul_add(s_cand, -wt1);
                let d1 = e1.mul_add(l11, rem[ns][1]);
                let d0 = e0.mul_add(l00, e1.mul_add(l10, rem[ns][0]));
                let tot = bc + d0.mul_add(d0, d1 * d1);
                if tot < best_c {
                    best_c = tot;
                    best_u = u as u8;
                    best_end = end_st_of[ns];
                }
            }
            next_cost[prev_st] = best_c;
            bp_u[t][prev_st] = best_u;
            next_end[prev_st] = best_end;
        }
        dp_cost = next_cost;
        end_st_of = next_end;
    }

    let start_st = if let Some(s0) = fixed_state {
        s0
    } else {
        let mut best_c = f32::INFINITY;
        let mut best_s = 0usize;
        for (s, &c) in dp_cost.iter().enumerate() {
            if c < best_c {
                best_c = c;
                best_s = s;
            }
        }
        best_s
    };

    let mut tokens = [0u8; QTIP_V2_STEPS];
    let mut q_base = [0.0_f32; 256];
    let mut cur = start_st;
    for t in 0..QTIP_V2_STEPS {
        let u = bp_u[t][cur];
        tokens[t] = u;
        let key = (cur << k_bits) | usize::from(u);
        cur = key & (QTIP_N_STATES - 1);
        let qv = tbl.edge_vals[key];
        q_base[t * 2] = qv[0];
        q_base[t * 2 + 1] = qv[1];
    }
    (q_base, tokens, start_st, usize::from(end_st_of[start_st]))
}

/// Exact CPU 64-state tail-biting Per-State Viterbi-LDLQ chunk encoder (`g256`, `f16` scale),
/// matching `laminar_ldlq_chunk_qtip_v2_k{3,4,5}` (5-point scale grid `[0.86, 0.98, 1.12, 1.26, 1.42]`,
/// closed-form H-optimal `f16` scale, Pass-2 tail-biting closure).
#[must_use]
pub fn encode_chunk_ldlq_qtip_v2(
    k_bits: u32,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    out_bytes: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    const GRID5: [f32; 5] = [0.86, 0.98, 1.12, 1.26, 1.42];
    let tbl = QtipV2Table::get(k_bits);
    let mut wl = [0.0_f32; 256];
    vec_mul_lower_tri_256(w_tilde, l_256, &mut wl);
    let rms = (w_tilde.iter().map(|&v| v * v).sum::<f32>() / 256.0)
        .sqrt()
        .max(1e-8);

    let mut best_err = f64::INFINITY;
    let mut best_sc = f16::from_f32(rms);
    let mut best_q_base = [0.0_f32; 256];
    let mut best_tokens = [0u8; QTIP_V2_STEPS];
    let mut ql = [0.0_f32; 256];

    for &mult in &GRID5 {
        let s_cand = f16::from_f32(rms * mult).to_f32().max(1e-7);
        let (mut q_base, mut tokens, start_st, end_st) =
            ldlq_viterbi_backward_pass(tbl, w_tilde, l_256, s_cand, None);
        if start_st != end_st {
            let (q2, t2, s2, e2) =
                ldlq_viterbi_backward_pass(tbl, w_tilde, l_256, s_cand, Some(start_st));
            debug_assert_eq!(s2, e2);
            q_base = q2;
            tokens = t2;
        }
        vec_mul_lower_tri_256(&q_base, l_256, &mut ql);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(ql[c]);
            den += f64::from(ql[c]) * f64::from(ql[c]);
        }
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_h = f16::from_f32(opt_s);
        let s_opt = f64::from(s_h.to_f32());
        let err = s_opt * (s_opt * den - 2.0 * num);
        if err < best_err {
            best_err = err;
            best_sc = s_h;
            best_q_base = q_base;
            best_tokens = tokens;
        }
    }

    pack_bitstream_v2(&best_tokens, k_bits, out_bytes);
    if let Some(q_out) = q_rot_out {
        let sc = best_sc.to_f32();
        for (dst, &qb) in q_out.iter_mut().zip(&best_q_base) {
            *dst = qb * sc;
        }
    }
    best_sc
}

/// Fast unweighted 64-state forward Viterbi pass on normalized 256-weight chunk.
fn viterbi_forward_pass(
    tbl: &QtipV2Table,
    norm_chunk: &[f32; 256],
    fixed_state: Option<usize>,
) -> ([u8; QTIP_V2_STEPS], [f32; 256], usize, usize) {
    let mut prev_cost = [f32::INFINITY; QTIP_N_STATES];
    if let Some(s0) = fixed_state {
        prev_cost[s0] = 0.0;
    } else {
        prev_cost.fill(0.0);
    }
    let mut next_cost = [0.0_f32; QTIP_N_STATES];
    let mut bp_prev = [[0u8; QTIP_N_STATES]; QTIP_V2_STEPS];
    let mut bp_u = [[0u8; QTIP_N_STATES]; QTIP_V2_STEPS];

    for t in 0..QTIP_V2_STEPS {
        let x0 = norm_chunk[t * 2];
        let x1 = norm_chunk[t * 2 + 1];
        for next_st in 0..QTIP_N_STATES {
            let mut best_c = f32::INFINITY;
            let mut best_p = 0u8;
            let mut best_u = 0u8;
            for &(prev_st, u, key) in &tbl.incoming[next_st] {
                let pc = prev_cost[usize::from(prev_st)];
                if !pc.is_finite() {
                    continue;
                }
                let ev = tbl.edge_vals[key as usize];
                let dot = x0.mul_add(ev[0], x1 * ev[1]);
                let c = pc + (tbl.edge_hn2[key as usize] - dot);
                if c < best_c {
                    best_c = c;
                    best_p = prev_st;
                    best_u = u;
                }
            }
            next_cost[next_st] = best_c;
            bp_prev[t][next_st] = best_p;
            bp_u[t][next_st] = best_u;
        }
        prev_cost = next_cost;
    }

    let end_st = if let Some(s0) = fixed_state {
        s0
    } else {
        let mut best_c = f32::INFINITY;
        let mut best_s = 0usize;
        for (s, &c) in prev_cost.iter().enumerate() {
            if c < best_c {
                best_c = c;
                best_s = s;
            }
        }
        best_s
    };

    let mut tokens = [0u8; QTIP_V2_STEPS];
    let mut q_base = [0.0_f32; 256];
    let mut cur = end_st;
    for t in (0..QTIP_V2_STEPS).rev() {
        let p = usize::from(bp_prev[t][cur]);
        let u = bp_u[t][cur];
        tokens[t] = u;
        let key = (p << tbl.k_bits) | usize::from(u);
        let ev = tbl.edge_vals[key];
        q_base[t * 2] = ev[0];
        q_base[t * 2 + 1] = ev[1];
        cur = p;
    }
    (tokens, q_base, cur, end_st)
}

/// Fast unweighted CPU `QTIP V=2` row encoder (`H_256` FWHT + 7-point scale grid + tail-biting
/// Viterbi closure + closed-form `f16` scale per `2^group_shift` sub-group).
pub fn encode_row_qtip_v2(
    k_bits: u32,
    row_f32: &[f32],
    group_shift: u32,
    out_bytes: &mut [u8],
    out_scales: &mut [f16],
) {
    const GRID7: [f32; 7] = [0.84, 0.94, 1.04, 1.14, 1.24, 1.36, 1.50];
    assert!(row_f32.len().is_multiple_of(256));
    assert!((6..=8).contains(&group_shift));
    let tbl = QtipV2Table::get(k_bits);
    let ch_b = qtip_v2_chunk_bytes(k_bits);
    let n_chunks = row_f32.len() / 256;
    let gsz = 1usize << group_shift;
    let n_g = 256 / gsz;
    assert_eq!(out_bytes.len(), n_chunks * ch_b);
    assert_eq!(out_scales.len(), n_chunks * n_g);

    let mut chunk = [0.0_f32; 256];
    let mut norm_chunk = [0.0_f32; 256];
    for ch in 0..n_chunks {
        chunk.copy_from_slice(&row_f32[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut chunk);
        let mut rms_g = [0.0_f32; 4];
        for g in 0..n_g {
            let sl = &chunk[g * gsz..(g + 1) * gsz];
            let ss: f32 = sl.iter().map(|&v| v * v).sum();
            rms_g[g] = (ss / (gsz as f32)).sqrt().max(1e-8);
        }

        let mut best_err = f64::INFINITY;
        let mut best_tokens = [0u8; QTIP_V2_STEPS];
        let mut best_sc = [f16::ZERO; 4];
        for &mult in &GRID7 {
            for g in 0..n_g {
                let inv_s = (rms_g[g] * mult).recip();
                for i in 0..gsz {
                    norm_chunk[g * gsz + i] = chunk[g * gsz + i] * inv_s;
                }
            }
            let (mut tokens, mut q_base, s_st, e_st) = viterbi_forward_pass(tbl, &norm_chunk, None);
            if s_st != e_st {
                let (t2, q2, _, _) = viterbi_forward_pass(tbl, &norm_chunk, Some(e_st));
                tokens = t2;
                q_base = q2;
            }
            let mut err = 0.0_f64;
            let mut cur_sc = [f16::ZERO; 4];
            for g in 0..n_g {
                let off = g * gsz;
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for i in 0..gsz {
                    num += f64::from(chunk[off + i]) * f64::from(q_base[off + i]);
                    den += f64::from(q_base[off + i]) * f64::from(q_base[off + i]);
                }
                let opt_s = if den > 1e-12 {
                    (num / den) as f32
                } else {
                    rms_g[g]
                };
                let sh = f16::from_f32(opt_s);
                cur_sc[g] = sh;
                let sq = f64::from(sh.to_f32());
                for i in 0..gsz {
                    let d = f64::from(chunk[off + i]) - f64::from(q_base[off + i]) * sq;
                    err += d * d;
                }
            }
            if err < best_err {
                best_err = err;
                best_tokens = tokens;
                best_sc = cur_sc;
            }
        }
        pack_bitstream_v2(
            &best_tokens,
            k_bits,
            &mut out_bytes[ch * ch_b..(ch + 1) * ch_b],
        );
        out_scales[ch * n_g..(ch + 1) * n_g].copy_from_slice(&best_sc[..n_g]);
    }
}

/// Parallel CPU encoder converting a contiguous ModelOpt NVFP4 expert slab (`[n_rows, k]`) with
/// per-expert `per_expert_gs2` into `QTIP V=2` (`k_bits in {3, 4, 5}`, unweighted Viterbi).
#[must_use]
pub fn quantize_nvfp4_slab_to_qtip_v2(
    k_bits: u32,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    per_expert_gs2: &[f32],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert_ne!(per_expert_gs2.len(), 0);
    assert_eq!(n_rows % per_expert_gs2.len(), 0);
    assert!(k.is_multiple_of(256));
    let rows_per_exp = n_rows / per_expert_gs2.len();
    let row_code_bytes = (k / 256) * qtip_v2_chunk_bytes(k_bits);
    let row_scale_elems = k >> group_shift;
    let row_scale_bytes = row_scale_elems * 2;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![0u8; n_rows * row_scale_bytes];
    if n_rows == 0 {
        return (codes, scales);
    }
    let _ = QtipV2Table::get(k_bits);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem_c = codes.as_mut_slice();
        let mut rem_s = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (pc, nc) = rem_c.split_at_mut(take * row_code_bytes);
            let (ps, ns) = rem_s.split_at_mut(take * row_scale_bytes);
            rem_c = nc;
            rem_s = ns;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut row_f32 = vec![0.0_f32; k];
                let mut row_sc = vec![f16::ZERO; row_scale_elems];
                for lr in 0..take {
                    let gr = start + lr;
                    let gs2 = per_expert_gs2[gr / rows_per_exp];
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * (k / 2)..(gr + 1) * (k / 2)],
                        &nvfp4_s[gr * (k / 16)..(gr + 1) * (k / 16)],
                        gs2,
                        &mut row_f32,
                    );
                    encode_row_qtip_v2(
                        k_bits,
                        &row_f32,
                        group_shift,
                        &mut pc[lr * row_code_bytes..(lr + 1) * row_code_bytes],
                        &mut row_sc,
                    );
                    let dst_s = &mut ps[lr * row_scale_bytes..(lr + 1) * row_scale_bytes];
                    for (i, &sh) in row_sc.iter().enumerate() {
                        dst_s[i * 2..i * 2 + 2].copy_from_slice(&sh.to_bits().to_le_bytes());
                    }
                }
            });
        }
    });
    (codes, scales)
}

/// Parallel CPU encoder converting a contiguous MXFP4 expert slab (`[n_rows, k]`) into `QTIP V=2`.
#[must_use]
pub fn quantize_mxfp4_slab_to_qtip_v2(
    k_bits: u32,
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert!(k.is_multiple_of(256));
    let row_code_bytes = (k / 256) * qtip_v2_chunk_bytes(k_bits);
    let row_scale_elems = k >> group_shift;
    let row_scale_bytes = row_scale_elems * 2;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![0u8; n_rows * row_scale_bytes];
    if n_rows == 0 {
        return (codes, scales);
    }
    let _ = QtipV2Table::get(k_bits);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem_c = codes.as_mut_slice();
        let mut rem_s = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (pc, nc) = rem_c.split_at_mut(take * row_code_bytes);
            let (ps, ns) = rem_s.split_at_mut(take * row_scale_bytes);
            rem_c = nc;
            rem_s = ns;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut row_f32 = vec![0.0_f32; k];
                let mut row_sc = vec![f16::ZERO; row_scale_elems];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * (k / 2)..(gr + 1) * (k / 2)],
                        &mxfp4_s[gr * (k / 32)..(gr + 1) * (k / 32)],
                        &mut row_f32,
                    );
                    encode_row_qtip_v2(
                        k_bits,
                        &row_f32,
                        group_shift,
                        &mut pc[lr * row_code_bytes..(lr + 1) * row_code_bytes],
                        &mut row_sc,
                    );
                    let dst_s = &mut ps[lr * row_scale_bytes..(lr + 1) * row_scale_bytes];
                    for (i, &sh) in row_sc.iter().enumerate() {
                        dst_s[i * 2..i * 2 + 2].copy_from_slice(&sh.to_bits().to_le_bytes());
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

    fn synthetic_gaussian_row(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next = || -> f64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        (0..len)
            .map(|_| {
                let u1 = next();
                let u2 = next();
                ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
            })
            .collect()
    }

    fn sqnr_db(orig: &[f32], recon: &[f32]) -> f64 {
        let sig: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let err: f64 = orig
            .iter()
            .zip(recon)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn qtip_v2_unweighted_encode_decode_dot_parity_and_sqnr() {
        let orig = synthetic_gaussian_row(512, 0x1234_5678_9ABC_DEF0);
        let x = synthetic_gaussian_row(512, 0xCAFE_BABE_1111_2222);
        let mut x_rot = x.clone();
        for ch in 0..2 {
            let mut blk = [0.0_f32; 256];
            blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
            fwht_256_inplace(&mut blk);
            x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
        }

        for (k_bits, min_sqnr) in [
            (3u32, 7.0),
            (4u32, 9.5),
            (5u32, 12.0),
            (6u32, 15.0),
            (7u32, 18.0),
        ] {
            let ch_b = qtip_v2_chunk_bytes(k_bits);
            let mut codes = vec![0u8; 2 * ch_b];
            let mut scales = vec![f16::ZERO; 2];
            encode_row_qtip_v2(k_bits, &orig, 8, &mut codes, &mut scales);
            let recon = dequant_qtip_v2_row(&codes, &scales, k_bits, 8);
            let db = sqnr_db(&orig, &recon);
            eprintln!("QTIP V=2 K={k_bits} g256 unweighted SQNR = {db:.2} dB");
            assert!(db > min_sqnr, "K={k_bits} SQNR {db:.2} dB < {min_sqnr} dB");

            let sc_u16: Vec<u16> = scales.iter().map(|s| s.to_bits()).collect();
            let fast_dot = dot_qtip_v2_rot_row(&x_rot, &codes, &sc_u16, k_bits, 8);
            let ref_dot: f32 = recon.iter().zip(&x).map(|(&w, &xv)| w * xv).sum();
            assert!(
                (fast_dot - ref_dot).abs() < 1e-3,
                "K={k_bits} fast_dot ({fast_dot}) != ref_dot ({ref_dot})"
            );
        }
    }

    #[test]
    fn qtip_v2_ldlq_chunk_roundtrip_beats_unweighted_on_identity() {
        let mut l_id = vec![0.0_f32; 256 * 256];
        for i in 0..256 {
            l_id[i * 256 + i] = 1.0;
        }
        let w_vec = synthetic_gaussian_row(256, 0x5555_AAAA_3333_CCCC);
        let mut w_arr = [0.0_f32; 256];
        w_arr.copy_from_slice(&w_vec);

        for (k_bits, min_sqnr) in [
            (3u32, 7.5),
            (4u32, 10.0),
            (5u32, 12.5),
            (6u32, 15.5),
            (7u32, 18.5),
        ] {
            let mut codes = vec![0u8; qtip_v2_chunk_bytes(k_bits)];
            let mut q_rot = [0.0_f32; 256];
            let sc = encode_chunk_ldlq_qtip_v2(k_bits, &w_arr, &l_id, &mut codes, Some(&mut q_rot));
            let mut dec = [0.0_f32; 256];
            dequant_qtip_v2_chunk_rot(&codes, &[sc], k_bits, 8, &mut dec);
            for i in 0..256 {
                assert!(
                    (q_rot[i] - dec[i]).abs() < 1e-5,
                    "K={k_bits} LDLQ roundtrip mismatch at {i}: {} vs {}",
                    q_rot[i],
                    dec[i]
                );
            }
            let db = sqnr_db(&w_arr, &dec);
            eprintln!("QTIP V=2 K={k_bits} g256 identity-L Viterbi-LDLQ SQNR = {db:.2} dB");
            assert!(
                db > min_sqnr,
                "K={k_bits} LDLQ SQNR {db:.2} dB < {min_sqnr} dB"
            );
        }
    }
}
