//! Pre-transposed SoA codebooks and intra-chunk right-to-left Hybrid LDLQ encoders for
//! `AbsVQ` (`4d256`, `4096`, `8d256`, `8d16`), `QTIP-V2`, and `T16` routed expert slabs.

use std::sync::OnceLock;

use anyhow::{Result, bail, ensure};
use half::f16;

use super::{
    Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors, LdlqExpertProj, apply_comp_rot_cpu,
    dequant_expert_weight_row,
};
use siphon_runtime::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_nvfp4_row, fwht_256_inplace,
    },
    dsv41::weights::Dsv41ExpertWeight,
};

// ---------------------------------------------------------------------------
// Pre-transposed SoA Codebooks (SIMD-vectorized nearest-prototype search)
// ---------------------------------------------------------------------------

pub(super) struct AbsVq4dSoa {
    c0: [f32; 256],
    c1: [f32; 256],
    c2: [f32; 256],
    c3: [f32; 256],
}

impl AbsVq4dSoa {
    fn get() -> &'static Self {
        static CB: OnceLock<AbsVq4dSoa> = OnceLock::new();
        CB.get_or_init(|| {
            let mut c0 = [0.0f32; 256];
            let mut c1 = [0.0f32; 256];
            let mut c2 = [0.0f32; 256];
            let mut c3 = [0.0f32; 256];
            for k in 0..256 {
                c0[k] = f32::from(ABSVQ_4D256_CB[k * 4]) * (1.0 / 64.0);
                c1[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 1]) * (1.0 / 64.0);
                c2[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 2]) * (1.0 / 64.0);
                c3[k] = f32::from(ABSVQ_4D256_CB[k * 4 + 3]) * (1.0 / 64.0);
            }
            Self { c0, c1, c2, c3 }
        })
    }

    /// Exact right-to-left `L_{j,j}`-metric Block-4 prototype & sign search minimizing
    /// `||(c * s - w_tgt) L_{j,j}||_2^2` over all 256 prototypes (matches Laminar CUDA).
    #[inline]
    fn nearest_l_metric(&self, w_tgt: &[f32; 4], l_256: &[f32], c0: usize, s: f32) -> (usize, u8) {
        let (w0, w1, w2, w3) = (w_tgt[0], w_tgt[1], w_tgt[2], w_tgt[3]);
        let l00 = l_256[c0 * 256 + c0];
        let l10 = l_256[(c0 + 1) * 256 + c0];
        let l11 = l_256[(c0 + 1) * 256 + (c0 + 1)];
        let l20 = l_256[(c0 + 2) * 256 + c0];
        let l21 = l_256[(c0 + 2) * 256 + (c0 + 1)];
        let l22 = l_256[(c0 + 2) * 256 + (c0 + 2)];
        let l30 = l_256[(c0 + 3) * 256 + c0];
        let l31 = l_256[(c0 + 3) * 256 + (c0 + 1)];
        let l32 = l_256[(c0 + 3) * 256 + (c0 + 2)];
        let l33 = l_256[(c0 + 3) * 256 + (c0 + 3)];

        let mut best_d = f32::INFINITY;
        let mut best_idx = 0usize;
        let mut best_sgn = 0u8;
        for ci in 0..256 {
            let mut sgn = 0u8;
            let p3 = self.c3[ci] * s;
            let (e3p, e3m) = (p3 - w3, -p3 - w3);
            let (d3p, d3m) = (e3p * l33, e3m * l33);
            let (e3, mut d_tot) = if d3p * d3p <= d3m * d3m {
                (e3p, d3p * d3p)
            } else {
                sgn |= 8;
                (e3m, d3m * d3m)
            };

            let p2 = self.c2[ci] * s;
            let rem2 = e3 * l32;
            let (e2p, e2m) = (p2 - w2, -p2 - w2);
            let (d2p, d2m) = (e2p.mul_add(l22, rem2), e2m.mul_add(l22, rem2));
            let e2 = if d2p * d2p <= d2m * d2m {
                d_tot = d2p.mul_add(d2p, d_tot);
                e2p
            } else {
                sgn |= 4;
                d_tot = d2m.mul_add(d2m, d_tot);
                e2m
            };

            let p1 = self.c1[ci] * s;
            let rem1 = e3.mul_add(l31, e2 * l21);
            let (e1p, e1m) = (p1 - w1, -p1 - w1);
            let (d1p, d1m) = (e1p.mul_add(l11, rem1), e1m.mul_add(l11, rem1));
            let e1 = if d1p * d1p <= d1m * d1m {
                d_tot = d1p.mul_add(d1p, d_tot);
                e1p
            } else {
                sgn |= 2;
                d_tot = d1m.mul_add(d1m, d_tot);
                e1m
            };

            let p0 = self.c0[ci] * s;
            let rem0 = e3.mul_add(l30, e2.mul_add(l20, e1 * l10));
            let (e0p, e0m) = (p0 - w0, -p0 - w0);
            let (d0p, d0m) = (e0p.mul_add(l00, rem0), e0m.mul_add(l00, rem0));
            if d0p * d0p <= d0m * d0m {
                d_tot = d0p.mul_add(d0p, d_tot);
            } else {
                sgn |= 1;
                d_tot = d0m.mul_add(d0m, d_tot);
            }

            if d_tot < best_d {
                best_d = d_tot;
                best_idx = ci;
                best_sgn = sgn;
            }
        }
        (best_idx, best_sgn)
    }
}

pub(super) struct AbsVq8dSoa {
    k: usize,
    c: [Vec<f32>; 8],
    hn2: Vec<f32>,
}

impl AbsVq8dSoa {
    fn from_u8_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len() % 8, 0);
        let k = bytes.len() / 8;
        let mut c: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0.0f32; k]);
        let mut hn2 = vec![0.0f32; k];
        for i in 0..k {
            let mut n2 = 0.0f32;
            for j in 0..8 {
                let v = f32::from(bytes[i * 8 + j]) * (1.0 / 64.0);
                c[j][i] = v;
                n2 += v * v;
            }
            hn2[i] = 0.5 * n2;
        }
        Self { k, c, hn2 }
    }

    fn get_16() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_8D16_CB))
    }

    fn get_256() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_8D256_CB))
    }

    fn get_4096() -> &'static Self {
        static CB: OnceLock<AbsVq8dSoa> = OnceLock::new();
        CB.get_or_init(|| Self::from_u8_bytes(ABSVQ_4096_CB))
    }

    /// Evaluates one 8D candidate `cand_i` under exact right-to-left `L_{j,j}` sign + Cholesky
    /// metric `||(c * s - w_tgt) L_{j,j}||_2^2`.
    #[inline]
    fn score_l_metric_8d(
        &self,
        cand_i: usize,
        w_tgt: &[f32; 8],
        l_256: &[f32],
        c0: usize,
        s: f32,
    ) -> (f32, u8) {
        let mut ev = [0.0f32; 8];
        let mut d_tot = 0.0f32;
        let mut sgn = 0u8;
        for col in (0..8).rev() {
            let mut rem = 0.0f32;
            for rr in (col + 1)..8 {
                rem = ev[rr].mul_add(l_256[(c0 + rr) * 256 + (c0 + col)], rem);
            }
            let diag = l_256[(c0 + col) * 256 + (c0 + col)];
            let ps = self.c[col][cand_i] * s;
            let wt_c = w_tgt[col];
            let ep = ps - wt_c;
            let em = -ps - wt_c;
            let dp = ep.mul_add(diag, rem);
            let dm = em.mul_add(diag, rem);
            if dp * dp <= dm * dm {
                ev[col] = ep;
                d_tot = dp.mul_add(dp, d_tot);
            } else {
                sgn |= 1u8 << col;
                ev[col] = em;
                d_tot = dm.mul_add(dm, d_tot);
            }
        }
        (d_tot, sgn)
    }

    /// Exact `L_{j,j}`-metric Block-8 search:
    /// - For `K <= 256` (`AbsVq8d16`, `AbsVq8d256`): exhaustive over all prototypes.
    /// - For `K == 4096` (`AbsVq4096`): mirrors the GPU TC kernel's 16 strided 256-entry
    ///   Euclidean buckets (`bucket = (((idx & 63) >> 4) << 2) | ((idx & 7) >> 1)`) and
    ///   re-ranks those 16 candidates with the exact 8-step `L_{j,j}` sign/metric scorer.
    #[inline]
    fn nearest_l_metric(
        &self,
        w_tgt: &[f32; 8],
        l_256: &[f32],
        c0: usize,
        s: f32,
        inv_s: f32,
    ) -> (usize, u8) {
        let mut best_d = f32::INFINITY;
        let mut best_idx = 0usize;
        let mut best_sgn = 0u8;
        if self.k <= 256 {
            for cand_i in 0..self.k {
                let (d_tot, sgn) = self.score_l_metric_8d(cand_i, w_tgt, l_256, c0, s);
                if d_tot < best_d {
                    best_d = d_tot;
                    best_idx = cand_i;
                    best_sgn = sgn;
                }
            }
            return (best_idx, best_sgn);
        }

        // 4096-entry codebook: 16-bucket Euclidean shortlist (exact match to GPU TC shortlist)
        let u0 = w_tgt[0].abs() * inv_s;
        let u1 = w_tgt[1].abs() * inv_s;
        let u2 = w_tgt[2].abs() * inv_s;
        let u3 = w_tgt[3].abs() * inv_s;
        let u4 = w_tgt[4].abs() * inv_s;
        let u5 = w_tgt[5].abs() * inv_s;
        let u6 = w_tgt[6].abs() * inv_s;
        let u7 = w_tgt[7].abs() * inv_s;
        let c0s = self.c[0].as_slice();
        let c1s = self.c[1].as_slice();
        let c2s = self.c[2].as_slice();
        let c3s = self.c[3].as_slice();
        let c4s = self.c[4].as_slice();
        let c5s = self.c[5].as_slice();
        let c6s = self.c[6].as_slice();
        let c7s = self.c[7].as_slice();
        let hn2 = self.hn2.as_slice();

        let mut bucket_best = [f32::NEG_INFINITY; 16];
        let mut bucket_idx = [0usize; 16];
        let mut tile = [0.0f32; 64];
        let mut base = 0usize;
        while base + 64 <= self.k {
            for (t, slot) in tile.iter_mut().enumerate() {
                let idx = base + t;
                let d0 = u0.mul_add(c0s[idx], u1 * c1s[idx]);
                let d1 = u2.mul_add(c2s[idx], u3 * c3s[idx]);
                let d2 = u4.mul_add(c4s[idx], u5 * c5s[idx]);
                let d3 = u6.mul_add(c6s[idx], u7 * c7s[idx]);
                *slot = (d0 + d1) + (d2 + d3) - hn2[idx];
            }
            for (t, &sc) in tile.iter().enumerate() {
                let b = ((t >> 4) << 2) | ((t & 7) >> 1);
                if sc > bucket_best[b] {
                    bucket_best[b] = sc;
                    bucket_idx[b] = base + t;
                }
            }
            base += 64;
        }
        for &cand_i in &bucket_idx {
            let (d_tot, sgn) = self.score_l_metric_8d(cand_i, w_tgt, l_256, c0, s);
            if d_tot < best_d || (d_tot.to_bits() == best_d.to_bits() && cand_i < best_idx) {
                best_d = d_tot;
                best_idx = cand_i;
                best_sgn = sgn;
            }
        }
        (best_idx, best_sgn)
    }

    #[inline]
    fn proto(&self, idx: usize) -> [f32; 8] {
        [
            self.c[0][idx],
            self.c[1][idx],
            self.c[2][idx],
            self.c[3][idx],
            self.c[4][idx],
            self.c[5][idx],
            self.c[6][idx],
            self.c[7][idx],
        ]
    }
}

// ---------------------------------------------------------------------------
// Fast Intra-Chunk Right-to-Left LDLQ Encoders (4d256, 4096, 8d256, 8d16)
// ---------------------------------------------------------------------------

/// Computes `out[c] = sum_{r = c..256} v[r] * l_256[r * 256 + c]` for lower-triangular `l_256`.
#[inline]
fn vec_mul_lower_tri_256(v: &[f32; 256], l_256: &[f32], out: &mut [f32; 256]) {
    out.fill(0.0);
    for r in 0..256 {
        let vr = v[r];
        let l_row = &l_256[r * 256..=r * 256 + r];
        for (dst, &lv) in out[..=r].iter_mut().zip(l_row) {
            *dst = vr.mul_add(lv, *dst);
        }
    }
}

/// Unrolled 4-row `r_acc[0..c0] += sum_{a=0..4} e_j[a] * l_256[(c0 + a) * 256 + 0..c0]`.
#[inline]
fn update_r_acc_4(r_acc: &mut [f32; 256], e_j: &[f32; 4], l_256: &[f32], c0: usize) {
    let (e0, e1, e2, e3) = (e_j[0], e_j[1], e_j[2], e_j[3]);
    let r0 = &l_256[c0 * 256..c0 * 256 + c0];
    let r1 = &l_256[(c0 + 1) * 256..(c0 + 1) * 256 + c0];
    let r2 = &l_256[(c0 + 2) * 256..(c0 + 2) * 256 + c0];
    let r3 = &l_256[(c0 + 3) * 256..(c0 + 3) * 256 + c0];
    for col in 0..c0 {
        let d0 = e0.mul_add(r0[col], e1 * r1[col]);
        let d1 = e2.mul_add(r2[col], e3 * r3[col]);
        r_acc[col] += d0 + d1;
    }
}

/// Unrolled 8-row `r_acc[0..c0] += sum_{a=0..8} e_j[a] * l_256[(c0 + a) * 256 + 0..c0]`.
#[inline]
fn update_r_acc_8(r_acc: &mut [f32; 256], e_j: &[f32; 8], l_256: &[f32], c0: usize) {
    let (e0, e1, e2, e3, e4, e5, e6, e7) = (
        e_j[0], e_j[1], e_j[2], e_j[3], e_j[4], e_j[5], e_j[6], e_j[7],
    );
    let r0 = &l_256[c0 * 256..c0 * 256 + c0];
    let r1 = &l_256[(c0 + 1) * 256..(c0 + 1) * 256 + c0];
    let r2 = &l_256[(c0 + 2) * 256..(c0 + 2) * 256 + c0];
    let r3 = &l_256[(c0 + 3) * 256..(c0 + 3) * 256 + c0];
    let r4 = &l_256[(c0 + 4) * 256..(c0 + 4) * 256 + c0];
    let r5 = &l_256[(c0 + 5) * 256..(c0 + 5) * 256 + c0];
    let r6 = &l_256[(c0 + 6) * 256..(c0 + 6) * 256 + c0];
    let r7 = &l_256[(c0 + 7) * 256..(c0 + 7) * 256 + c0];
    for col in 0..c0 {
        let d0 = e0.mul_add(r0[col], e1 * r1[col]);
        let d1 = e2.mul_add(r2[col], e3 * r3[col]);
        let d2 = e4.mul_add(r4[col], e5 * r5[col]);
        let d3 = e6.mul_add(r6[col], e7 * r7[col]);
        r_acc[col] += (d0 + d1) + (d2 + d3);
    }
}

/// 5-point scale search grid shared by both CPU and Laminar GPU Hybrid LDLQ chunk encoders.
const ABSVQ_LDLQ_SCALE_GRID5: [f32; 5] = [0.84, 0.92, 1.00, 1.08, 1.18];

/// Shared `GRID=5` intra-chunk LDLQ scale search + exact `L`-metric optimal `f16` scale selector.
fn encode_chunk_ldlq_grid5<S: Copy>(
    w_tilde: &[f32; 256],
    l_256: &[f32],
    init_state: S,
    q_rot_out: Option<&mut [f32; 256]>,
    mut encode_at_scale: impl FnMut(f32, &mut [f32; 256], &mut S),
) -> (S, f16) {
    let mut wl = [0.0f32; 256];
    vec_mul_lower_tri_256(w_tilde, l_256, &mut wl);
    let rms = (w_tilde.iter().map(|&v| v * v).sum::<f32>() / 256.0)
        .sqrt()
        .max(1e-8);

    let (mut best_state, mut cur_state) = (init_state, init_state);
    let (mut best_sc, mut best_err) = (f16::from_f32(rms), f64::INFINITY);
    let (mut best_c_signed, mut c_signed, mut cl) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);

    for &mult in &ABSVQ_LDLQ_SCALE_GRID5 {
        let s = f16::from_f32(rms * mult).to_f32();
        encode_at_scale(s, &mut c_signed, &mut cur_state);
        vec_mul_lower_tri_256(&c_signed, l_256, &mut cl);
        let (num, den) = wl
            .iter()
            .zip(&cl)
            .fold((0.0f64, 0.0f64), |(n, d), (&w, &c)| {
                let cf = f64::from(c);
                (n + f64::from(w) * cf, d + cf * cf)
            });
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let s_opt_h = f16::from_f32(if den > 1e-12 { (num / den) as f32 } else { rms });
        let s_opt = s_opt_h.to_f32();
        let err: f64 = cl
            .iter()
            .zip(&wl)
            .map(|(&c, &w)| f64::from(c.mul_add(s_opt, -w)).powi(2))
            .sum();
        if err < best_err {
            (best_err, best_sc, best_state) = (err, s_opt_h, cur_state);
            if q_rot_out.is_some() {
                best_c_signed = c_signed;
            }
        }
    }
    if let Some(q_out) = q_rot_out {
        let s_fin = best_sc.to_f32();
        for (dst, &c) in q_out.iter_mut().zip(&best_c_signed) {
            *dst = c * s_fin;
        }
    }
    (best_state, best_sc)
}

/// Encodes one rotated 256-dim target chunk `w_tilde` into `AbsVq4d256` (`96 B` + `f16` scale)
/// using Block-4 right-to-left LDLQ with `l_256` and `inv_diag_4`.
pub(super) fn encode_chunk_ldlq_4d256(
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_4: &[f32],
    cb: &AbsVq4dSoa,
    out_96: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    let mut r_acc = [0.0f32; 256];
    let ((best_idxs, best_sgns), best_sc) = encode_chunk_ldlq_grid5(
        w_tilde,
        l_256,
        ([0u8; 64], [0u8; 32]),
        q_rot_out,
        |s, c_signed, (cur_idxs, cur_sgns)| {
            r_acc.fill(0.0);
            cur_sgns.fill(0);
            for j in (0..64).rev() {
                let c0 = j * 4;
                let mut w_tgt = [0.0f32; 4];
                if j < 63 {
                    let inv_j = &inv_diag_4[j * 16..(j + 1) * 16];
                    for k in 0..4 {
                        let mut corr = 0.0f32;
                        for a in k..4 {
                            corr = r_acc[c0 + a].mul_add(inv_j[a * 4 + k], corr);
                        }
                        w_tgt[k] = w_tilde[c0 + k] - corr;
                    }
                } else {
                    w_tgt.copy_from_slice(&w_tilde[c0..c0 + 4]);
                }
                let (idx, sgn4) = cb.nearest_l_metric(&w_tgt, l_256, c0, s);
                #[expect(clippy::cast_possible_truncation, reason = "codebook size is 256")]
                {
                    cur_idxs[j] = idx as u8;
                }
                cur_sgns[j >> 1] |= if (j & 1) == 0 { sgn4 } else { sgn4 << 4 };
                let proto = [cb.c0[idx], cb.c1[idx], cb.c2[idx], cb.c3[idx]];
                let mut e_j = [0.0f32; 4];
                for k in 0..4 {
                    let cs = if (sgn4 & (1u8 << k)) != 0 {
                        -proto[k]
                    } else {
                        proto[k]
                    };
                    c_signed[c0 + k] = cs;
                    e_j[k] = cs.mul_add(s, -w_tilde[c0 + k]);
                }
                if j > 0 {
                    update_r_acc_4(&mut r_acc, &e_j, l_256, c0);
                }
            }
        },
    );
    out_96[..64].copy_from_slice(&best_idxs);
    out_96[64..96].copy_from_slice(&best_sgns);
    best_sc
}

/// Encodes one rotated 256-dim target chunk `w_tilde` into any 8D AbsVQ format (`AbsVq4096`,
/// `AbsVq8d256`, or `AbsVq8d16`) using Block-8 right-to-left LDLQ with `l_256` and `inv_diag_8`.
pub(super) fn encode_chunk_ldlq_8d(
    fmt: MoeMatrixFormat,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_8: &[f32],
    cb: &AbsVq8dSoa,
    out_bytes: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    let mut r_acc = [0.0f32; 256];
    let ((best_idxs, best_sgns), best_sc) = encode_chunk_ldlq_grid5(
        w_tilde,
        l_256,
        ([0u16; 32], [0u8; 32]),
        q_rot_out,
        |s, c_signed, (cur_idxs, cur_sgns)| {
            let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
            r_acc.fill(0.0);
            for j in (0..32).rev() {
                let c0 = j * 8;
                let mut w_tgt = [0.0f32; 8];
                if j < 31 {
                    let inv_j = &inv_diag_8[j * 64..(j + 1) * 64];
                    for k in 0..8 {
                        let mut corr = 0.0f32;
                        for a in k..8 {
                            corr = r_acc[c0 + a].mul_add(inv_j[a * 8 + k], corr);
                        }
                        w_tgt[k] = w_tilde[c0 + k] - corr;
                    }
                } else {
                    w_tgt.copy_from_slice(&w_tilde[c0..c0 + 8]);
                }
                let (idx, sgn) = cb.nearest_l_metric(&w_tgt, l_256, c0, s, inv_s);
                #[expect(clippy::cast_possible_truncation, reason = "codebook size <= 4096")]
                {
                    cur_idxs[j] = idx as u16;
                }
                cur_sgns[j] = sgn;
                let proto = cb.proto(idx);
                let mut e_j = [0.0f32; 8];
                for k in 0..8 {
                    let cs = if (sgn & (1u8 << k)) != 0 {
                        -proto[k]
                    } else {
                        proto[k]
                    };
                    c_signed[c0 + k] = cs;
                    e_j[k] = cs.mul_add(s, -w_tilde[c0 + k]);
                }
                if j > 0 {
                    update_r_acc_8(&mut r_acc, &e_j, l_256, c0);
                }
            }
        },
    );

    match fmt {
        MoeMatrixFormat::AbsVq4096 => {
            for p in 0..16 {
                let (a, b) = (best_idxs[2 * p], best_idxs[2 * p + 1]);
                out_bytes[p * 3] = (a & 0xFF) as u8;
                out_bytes[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
                out_bytes[p * 3 + 2] = (b >> 4) as u8;
            }
            out_bytes[48..80].copy_from_slice(&best_sgns);
        }
        MoeMatrixFormat::AbsVq8d256 => {
            for j in 0..32 {
                out_bytes[2 * j] = (best_idxs[j] & 0xFF) as u8;
                out_bytes[2 * j + 1] = best_sgns[j];
            }
        }
        MoeMatrixFormat::AbsVq8d16 => {
            for p in 0..16 {
                out_bytes[p] = ((best_idxs[2 * p] & 0x0F) as u8)
                    | (((best_idxs[2 * p + 1] & 0x0F) as u8) << 4);
            }
            out_bytes[16..48].copy_from_slice(&best_sgns);
        }
        _ => unreachable!("encode_chunk_ldlq_8d only handles 8D AbsVQ formats"),
    }
    best_sc
}

/// Encodes one 256-dim chunk `w_tilde` dispatching to the requested `AbsVq`, `QTIP`, or `T16` format.
#[inline]
pub(crate) fn encode_chunk_ldlq_dispatch(
    fmt: MoeMatrixFormat,
    w_tilde: &[f32; 256],
    l_256: &[f32],
    inv_diag_4: &[f32],
    inv_diag_8: &[f32],
    out_chunk: &mut [u8],
    q_rot_out: Option<&mut [f32; 256]>,
) -> f16 {
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => encode_chunk_ldlq_4d256(
            w_tilde,
            l_256,
            inv_diag_4,
            AbsVq4dSoa::get(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq4096 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_4096(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq8d256 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_256(),
            out_chunk,
            q_rot_out,
        ),
        MoeMatrixFormat::AbsVq8d16 => encode_chunk_ldlq_8d(
            fmt,
            w_tilde,
            l_256,
            inv_diag_8,
            AbsVq8dSoa::get_16(),
            out_chunk,
            q_rot_out,
        ),
        f if let Some(k) = f.qtip_v2_k_bits() => {
            siphon_runtime::qtip::encode_chunk_ldlq_qtip_v2(k, w_tilde, l_256, out_chunk, q_rot_out)
        }
        f if let Some(k) = f.t16_k_bits() => {
            siphon_runtime::t16::encode_chunk_ldlq_t16(k, w_tilde, l_256, out_chunk, q_rot_out)
        }
        _ => unreachable!("encode_chunk_ldlq_dispatch requires an AbsVQ, QTIP, or T16 format"),
    }
}

/// Applies `w_tilde[k] = w_orig[k] - sum_{a = k..256} r_cross[a] * l_diag_inv[a * 256 + k]`.
#[inline]
pub(super) fn apply_cross_chunk_correction(
    w_orig: &[f32],
    r_cross: &[f32],
    l_diag_inv: &[f32],
    w_tilde: &mut [f32; 256],
) {
    w_tilde.copy_from_slice(w_orig);
    for a in 0..256 {
        let ra = r_cross[a];
        let inv_row = &l_diag_inv[a * 256..=a * 256 + a];
        for (wt, &iv) in w_tilde[..=a].iter_mut().zip(inv_row) {
            *wt = (-ra).mul_add(iv, *wt);
        }
    }
}

/// Cache-blocked GEMM update:
/// `r_cross[0..b_rows, 0..b0] += e_orig[0..b_rows, 0..256] @ l_off[256, 0..b0]`,
/// processing 4 rows of `r_cross` simultaneously so `l_off` is streamed once per 4 rows.
pub(super) fn accum_cross_chunk_gemm(
    r_cross: &mut [f32],
    r_stride: usize,
    e_orig: &[f32],
    l_off: &[f32],
    b_rows: usize,
    b0: usize,
) {
    let mut row = 0usize;
    while row + 4 <= b_rows {
        let e0 = &e_orig[row * 256..(row + 1) * 256];
        let e1 = &e_orig[(row + 1) * 256..(row + 2) * 256];
        let e2 = &e_orig[(row + 2) * 256..(row + 3) * 256];
        let e3 = &e_orig[(row + 3) * 256..(row + 4) * 256];
        let (rc0, rest) = r_cross[row * r_stride..].split_at_mut(r_stride);
        let (rc1, rest) = rest.split_at_mut(r_stride);
        let (rc2, rest) = rest.split_at_mut(r_stride);
        let rc3 = &mut rest[..b0];
        let rc0 = &mut rc0[..b0];
        let rc1 = &mut rc1[..b0];
        let rc2 = &mut rc2[..b0];
        for k in 0..256 {
            let (v0, v1, v2, v3) = (e0[k], e1[k], e2[k], e3[k]);
            let l_row = &l_off[k * b0..(k + 1) * b0];
            for col in 0..b0 {
                let lv = l_row[col];
                rc0[col] = v0.mul_add(lv, rc0[col]);
                rc1[col] = v1.mul_add(lv, rc1[col]);
                rc2[col] = v2.mul_add(lv, rc2[col]);
                rc3[col] = v3.mul_add(lv, rc3[col]);
            }
        }
        row += 4;
    }
    while row < b_rows {
        let er = &e_orig[row * 256..(row + 1) * 256];
        let rc = &mut r_cross[row * r_stride..row * r_stride + b0];
        for k in 0..256 {
            let vk = er[k];
            let l_row = &l_off[k * b0..(k + 1) * b0];
            for col in 0..b0 {
                rc[col] = vk.mul_add(l_row[col], rc[col]);
            }
        }
        row += 1;
    }
}

// ---------------------------------------------------------------------------
// Public Full-Dim & Block-256 Slab Quantizers (FP32, NVFP4, Dsv41ExpertWeight)
// ---------------------------------------------------------------------------

/// Quantizes `n_rows` FP32 weight rows (`[n_rows, in_dim]`) into `fmt` (`group_shift == 8`, g256)
/// using right-to-left Full-Dim Cholesky LDLQ (`factors`).
fn warm_absvq_soa(fmt: MoeMatrixFormat) {
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let _ = AbsVq4dSoa::get();
        }
        MoeMatrixFormat::AbsVq4096 => {
            let _ = AbsVq8dSoa::get_4096();
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let _ = AbsVq8dSoa::get_256();
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let _ = AbsVq8dSoa::get_16();
        }
        _ => {}
    }
}

fn scales_f16_to_le_bytes(scales: Vec<f16>) -> Vec<u8> {
    let mut s_bytes = Vec::with_capacity(scales.len() * 2);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    s_bytes
}

#[expect(
    clippy::too_many_lines,
    reason = "parallel right-to-left Full-Dim Cholesky LDLQ encoder with optional cross-layer compensation"
)]
pub(crate) fn quantize_rows_full_ldlq_with<F>(
    fmt: MoeMatrixFormat,
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &FullDimLdlqFactors,
    read_row: F,
) -> Result<(Vec<u8>, Vec<u8>)>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let Some(chunk_bytes) = fmt.rotated_chunk_bytes() else {
        bail!("Full-Dim LDLQ does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim == factors.dim && in_dim.is_multiple_of(256));

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    if n_rows == 0 {
        return Ok((codes, Vec::new()));
    }
    warm_absvq_soa(fmt);

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    let read_ref = &read_row;

    std::thread::scope(|scope| {
        for (ti, (c_part, s_part)) in codes
            .chunks_mut(rows_per_t * row_code_bytes)
            .zip(scales.chunks_mut(rows_per_t * n_chunks))
            .enumerate()
        {
            let (start, take) = (ti * rows_per_t, s_part.len() / n_chunks);
            scope.spawn(move || {
                const TILE_ROWS: usize = 32;
                let mut frow = vec![0.0f32; in_dim];
                let mut w_rot_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut r_cross_tile = vec![0.0f32; TILE_ROWS * in_dim];
                let mut e_orig_tile = vec![0.0f32; TILE_ROWS * 256];
                let mut w_tilde = [0.0f32; 256];
                let mut q_rot = [0.0f32; 256];

                let mut lr0 = 0usize;
                while lr0 < take {
                    let b_rows = TILE_ROWS.min(take - lr0);
                    for br in 0..b_rows {
                        read_ref(start + lr0 + br, &mut frow);
                        let dst_rot = &mut w_rot_tile[br * in_dim..(br + 1) * in_dim];
                        for ch in 0..n_chunks {
                            let mut blk: [f32; 256] =
                                frow[ch * 256..(ch + 1) * 256].try_into().unwrap();
                            fwht_256_inplace(&mut blk);
                            dst_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                        }
                    }
                    if let Some(t_rot) = factors.comp_rot() {
                        apply_comp_rot_cpu(&mut w_rot_tile[..b_rows * in_dim], t_rot, in_dim);
                    }
                    r_cross_tile[..b_rows * in_dim].fill(0.0);

                    for ch in (0..n_chunks).rev() {
                        let b0 = ch * 256;
                        for br in 0..b_rows {
                            let w_orig_ch = &w_rot_tile[br * in_dim + b0..br * in_dim + b0 + 256];
                            if ch + 1 < n_chunks {
                                apply_cross_chunk_correction(
                                    w_orig_ch,
                                    &r_cross_tile[br * in_dim + b0..br * in_dim + b0 + 256],
                                    &factors.l_diag_inv[ch],
                                    &mut w_tilde,
                                );
                            } else {
                                w_tilde.copy_from_slice(w_orig_ch);
                            }
                            let local_r = lr0 + br;
                            let out_chunk = &mut c_part[local_r * row_code_bytes + ch * chunk_bytes
                                ..local_r * row_code_bytes + (ch + 1) * chunk_bytes];
                            s_part[local_r * n_chunks + ch] = encode_chunk_ldlq_dispatch(
                                fmt,
                                &w_tilde,
                                &factors.l_diag[ch],
                                &factors.inv_diag_4[ch],
                                &factors.inv_diag_8[ch],
                                out_chunk,
                                if ch > 0 { Some(&mut q_rot) } else { None },
                            );
                            if ch > 0 {
                                let eo = &mut e_orig_tile[br * 256..(br + 1) * 256];
                                for c in 0..256 {
                                    eo[c] = q_rot[c] - w_orig_ch[c];
                                }
                            }
                        }
                        if ch > 0 {
                            accum_cross_chunk_gemm(
                                &mut r_cross_tile,
                                in_dim,
                                &e_orig_tile,
                                &factors.l_off[ch],
                                b_rows,
                                b0,
                            );
                        }
                    }
                    lr0 += b_rows;
                }
            });
        }
    });
    Ok((codes, scales_f16_to_le_bytes(scales)))
}

pub(crate) fn quantize_rows_block256_ldlq_with<'a, F, G>(
    fmt: MoeMatrixFormat,
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    read_row: F,
    factors_for_row: G,
) -> Result<(Vec<u8>, Vec<u8>)>
where
    F: Fn(usize, &mut [f32]) + Sync,
    G: Fn(usize) -> &'a Block256LdlqFactors + Sync,
{
    let Some(chunk_bytes) = fmt.rotated_chunk_bytes() else {
        bail!("Block-256 LDLQ does not handle {fmt:?}");
    };
    ensure!(
        group_shift == 8,
        "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
    );
    ensure!(in_dim.is_multiple_of(256));

    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    if n_rows == 0 {
        return Ok((codes, Vec::new()));
    }
    warm_absvq_soa(fmt);

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    let (read_ref, fac_ref) = (&read_row, &factors_for_row);

    std::thread::scope(|scope| {
        for (ti, (c_part, s_part)) in codes
            .chunks_mut(rows_per_t * row_code_bytes)
            .zip(scales.chunks_mut(rows_per_t * n_chunks))
            .enumerate()
        {
            let (start, take) = (ti * rows_per_t, s_part.len() / n_chunks);
            scope.spawn(move || {
                let mut frow = vec![0.0f32; in_dim];
                let mut blk = [0.0f32; 256];
                for lr in 0..take {
                    let gr = start + lr;
                    read_ref(gr, &mut frow);
                    let f = fac_ref(gr);
                    for ch in 0..n_chunks {
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let out_chunk = &mut c_part[lr * row_code_bytes + ch * chunk_bytes
                            ..lr * row_code_bytes + (ch + 1) * chunk_bytes];
                        s_part[lr * n_chunks + ch] = encode_chunk_ldlq_dispatch(
                            fmt,
                            &blk,
                            &f.l_diag[ch],
                            &f.inv_diag_4[ch],
                            &f.inv_diag_8[ch],
                            out_chunk,
                            None,
                        );
                    }
                }
            });
        }
    });
    Ok((codes, scales_f16_to_le_bytes(scales)))
}

/// Quantizes `n_rows` FP32 weight rows (`[n_rows, in_dim]`) using Full-Dim right-to-left LDLQ.
pub fn quantize_f32_rows_full_ldlq(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &FullDimLdlqFactors,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(weights.len() == n_rows * in_dim);
    quantize_rows_full_ldlq_with(fmt, n_rows, in_dim, group_shift, factors, |gr, dst| {
        dst.copy_from_slice(&weights[gr * in_dim..(gr + 1) * in_dim]);
    })
}

/// Quantizes `n_rows` FP32 weight rows (`[n_rows, in_dim]`) using intra-chunk Block-256 LDLQ.
pub fn quantize_f32_rows_block256_ldlq(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &Block256LdlqFactors,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(in_dim == factors.dim && weights.len() == n_rows * in_dim);
    quantize_rows_block256_ldlq_with(
        fmt,
        n_rows,
        in_dim,
        group_shift,
        |gr, dst| dst.copy_from_slice(&weights[gr * in_dim..(gr + 1) * in_dim]),
        |_| factors,
    )
}

/// Quantizes a contiguous NVFP4 expert slab (`[n_experts, out_dim, in_dim]`) using Full-Dim LDLQ.
#[expect(
    clippy::too_many_arguments,
    reason = "slab buffers + dimensions + LDLQ factors"
)]
pub fn quantize_nvfp4_slab_full_ldlq(
    fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    factors: &FullDimLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(gs2.len() == n_experts);
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    let (qs, ss) = (in_dim / 2, in_dim / 16);
    quantize_rows_full_ldlq_with(
        fmt,
        ce * out_dim,
        in_dim,
        group_shift,
        factors,
        |out_gr, frow| {
            let src_e = active_list.map_or(out_gr / out_dim, |al| al[out_gr / out_dim]);
            let src_gr = src_e * out_dim + (out_gr % out_dim);
            dequant_nvfp4_row(
                &nvfp4_q[src_gr * qs..(src_gr + 1) * qs],
                &nvfp4_s[src_gr * ss..(src_gr + 1) * ss],
                gs2[src_e],
                frow,
            );
        },
    )
}

/// Quantizes a contiguous NVFP4 `W2` expert slab using per-expert Block-256 LDLQ.
#[expect(
    clippy::too_many_arguments,
    reason = "slab buffers + dimensions + per-expert LDLQ factors"
)]
pub fn quantize_nvfp4_slab_block256_ldlq(
    fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    layer_factors: &LayerLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(in_dim == layer_factors.w2_pooled.dim && gs2.len() == n_experts);
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    let (qs, ss) = (in_dim / 2, in_dim / 16);
    quantize_rows_block256_ldlq_with(
        fmt,
        ce * out_dim,
        in_dim,
        group_shift,
        |out_gr, frow| {
            let src_e = active_list.map_or(out_gr / out_dim, |al| al[out_gr / out_dim]);
            let src_gr = src_e * out_dim + (out_gr % out_dim);
            dequant_nvfp4_row(
                &nvfp4_q[src_gr * qs..(src_gr + 1) * qs],
                &nvfp4_s[src_gr * ss..(src_gr + 1) * ss],
                gs2[src_e],
                frow,
            );
        },
        |out_gr| {
            let src_e = active_list.map_or(out_gr / out_dim, |al| al[out_gr / out_dim]);
            layer_factors.w2_factors_for_expert(src_e)
        },
    )
}

/// Encodes any [`Dsv41ExpertWeight`] (`Nvfp4`, `Bf16`, `Mxfp4`, etc.) into compact AbsVQ bytes
/// using Hybrid Hessian LDLQ (`Full-Dim` for `W1`/`W3`, `Block-256` for `W2`), optionally
/// compacting to `active_list`.
pub fn encode_expert_weight_hybrid_ldlq(
    w: &Dsv41ExpertWeight,
    proj: LdlqExpertProj,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    layer_factors: &LayerLdlqFactors,
    active_list: Option<&[usize]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n_experts = w.num_experts();
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    if let Dsv41ExpertWeight::Nvfp4 {
        weight,
        weight_scale,
        weight_scale_2,
        ..
    } = w
    {
        return match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => quantize_nvfp4_slab_full_ldlq(
                target_fmt,
                weight,
                weight_scale,
                weight_scale_2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                &layer_factors.w13,
                active_list,
            ),
            LdlqExpertProj::W2 => quantize_nvfp4_slab_block256_ldlq(
                target_fmt,
                weight,
                weight_scale,
                weight_scale_2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                layer_factors,
                active_list,
            ),
        };
    }

    // Generic path for Bf16 / Mxfp4 / synthetic test weights: stream rows directly into LDLQ.
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    let read_row = |out_gr: usize, dst: &mut [f32]| {
        let src_e = active_list.map_or(out_gr / out_dim, |al| al[out_gr / out_dim]);
        dequant_expert_weight_row(w, src_e, out_gr % out_dim, dst);
    };
    match proj {
        LdlqExpertProj::W1 | LdlqExpertProj::W3 => quantize_rows_full_ldlq_with(
            target_fmt,
            ce * out_dim,
            in_dim,
            group_shift,
            &layer_factors.w13,
            read_row,
        ),
        LdlqExpertProj::W2 => quantize_rows_block256_ldlq_with(
            target_fmt,
            ce * out_dim,
            in_dim,
            group_shift,
            read_row,
            |out_gr| {
                let src_e = active_list.map_or(out_gr / out_dim, |al| al[out_gr / out_dim]);
                layer_factors.w2_factors_for_expert(src_e)
            },
        ),
    }
}
