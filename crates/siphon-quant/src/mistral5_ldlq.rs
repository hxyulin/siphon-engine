//! Mistral 5 offline MXFP4 -> AbsVQ Hessian LDLQ calibration & encoding helpers,
//! delegating Cholesky factorization and right-to-left chunk encoding to `dsv41_ldlq`.

use std::path::Path;

use anyhow::Result;
use siphon_runtime::absvq::{MoeMatrixFormat, dequant_mxfp4_row, fwht_256_inplace};

use crate::dsv41_ldlq::{
    Block256LdlqFactors, FullDimLdlqFactors, quantize_rows_block256_ldlq_with,
    quantize_rows_full_ldlq_with,
};

pub(crate) const ABSVQ_LDLQ_DAMP: f32 = 0.05;
pub(crate) const ABSVQ_W1_SIGMA_DAMP: f32 = 0.35;
pub(crate) const ABSVQ_W2_GH_DAMP: f32 = 0.10;

pub(crate) const NEMO_GH_W2_BLOCKS: [usize; 23] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 18, 20, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
];
pub(crate) const NEMO_GH_W2_BLOCKS_8D256: [usize; 26] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36,
    37,
];
pub(crate) const NEMO_GH_W2_BLOCKS_V3C: [usize; 25] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
];
pub(crate) const NEMO_V3_W1_8D256_BLOCKS: [usize; 10] = [3, 4, 5, 7, 9, 18, 23, 24, 25, 28];
pub(crate) const NEMO_V3C_W1_4D256_BLOCKS: [usize; 15] =
    [3, 5, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19, 24, 25, 37];
pub(crate) const NEMO_V3C_W2_4D256_BLOCKS: [usize; 3] = [14, 15, 17];

const GH16_U: [f32; 16] = [
    -6.630_878,
    -5.472_225_7,
    -4.492_955,
    -3.600_873_6,
    -2.760_245,
    -1.951_980_4,
    -1.163_829_1,
    -3.867_606_1e-01,
    3.867_606_1e-01,
    1.163_829_1,
    1.951_980_4,
    2.760_245,
    3.600_873_6,
    4.492_955,
    5.472_225_7,
    6.630_878,
];

const GH16_W: [f32; 16] = [
    1.497_814_7e-10,
    1.309_473_2e-07,
    1.530_003_2e-05,
    5.259_849e-04,
    7.266_937_6e-03,
    4.728_475_2e-02,
    1.583_383_7e-01,
    2.865_685_2e-01,
    2.865_685_2e-01,
    1.583_383_7e-01,
    4.728_475_2e-02,
    7.266_937_6e-03,
    5.259_849e-04,
    1.530_003_2e-05,
    1.309_473_2e-07,
    1.497_814_7e-10,
];

/// Loaded shared MoE latent input covariance statistics `(mu_lat, Sigma_lat, Cov_lat)`.
pub(crate) struct LatentCovCalib {
    pub(crate) moe_blocks: Vec<usize>,
    pub(crate) dim: usize,
    pub(crate) mu: Vec<f32>,
    pub(crate) sig: Vec<f32>,
    pub(crate) cov: Vec<f32>,
}

impl LatentCovCalib {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "calibration dimensions and f32 statistics fit cleanly"
    )]
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)?;
        anyhow::ensure!(raw.len() >= 8, "lat_cov file too small");
        let n_moe = u32::from_le_bytes(raw[0..4].try_into()?) as usize;
        let dim = u32::from_le_bytes(raw[4..8].try_into()?) as usize;
        let mut off = 8usize;
        let mut moe_blocks = Vec::with_capacity(n_moe);
        for _ in 0..n_moe {
            moe_blocks.push(u32::from_le_bytes(raw[off..off + 4].try_into()?) as usize);
            off += 4;
        }
        let mut counts = Vec::with_capacity(n_moe);
        for _ in 0..n_moe {
            counts.push(u64::from_le_bytes(raw[off..off + 8].try_into()?) as f64);
            off += 8;
        }
        let mut mu = vec![0.0f32; n_moe * dim];
        for l in 0..n_moe {
            let inv_c = 1.0 / counts[l].max(1.0);
            for i in 0..dim {
                let v = f32::from_le_bytes(raw[off..off + 4].try_into()?);
                off += 4;
                mu[l * dim + i] = (f64::from(v) * inv_c) as f32;
            }
        }
        let mut sig = vec![0.0f32; n_moe * dim * dim];
        let mut cov = vec![0.0f32; n_moe * dim * dim];
        for l in 0..n_moe {
            let inv_c = 1.0 / counts[l].max(1.0);
            let m_l = &mu[l * dim..(l + 1) * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let v = f32::from_le_bytes(raw[off..off + 4].try_into()?);
                    off += 4;
                    let s_ij = (f64::from(v) * inv_c) as f32;
                    let idx = l * dim * dim + i * dim + j;
                    sig[idx] = s_ij;
                    cov[idx] = s_ij - m_l[i] * m_l[j];
                }
            }
        }
        Ok(Self {
            moe_blocks,
            dim,
            mu,
            sig,
            cov,
        })
    }

    pub(crate) fn layer_index(&self, block_idx: usize) -> Option<usize> {
        self.moe_blocks.iter().position(|&b| b == block_idx)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "MXFP4 slab buffers + dimensions + LDLQ hyperparameters"
    )]
    pub(crate) fn quantize_w1_mxfp4_slab_ldlq(
        &self,
        li: usize,
        fmt: MoeMatrixFormat,
        mxfp4_q: &[u8],
        mxfp4_s: &[u8],
        n_rows: usize,
        damp: f32,
        full_cross: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let d = self.dim;
        let h_f64: Vec<f64> = self.sig[li * d * d..(li + 1) * d * d]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let (qs, ss) = (d / 2, d / 32);
        let read_row = |gr: usize, dst: &mut [f32]| {
            dequant_mxfp4_row(
                &mxfp4_q[gr * qs..(gr + 1) * qs],
                &mxfp4_s[gr * ss..(gr + 1) * ss],
                dst,
            );
        };
        if full_cross {
            let factors = FullDimLdlqFactors::from_hessian_f64(&h_f64, d, damp);
            quantize_rows_full_ldlq_with(fmt, n_rows, d, 8, &factors, read_row)
        } else {
            let factors = Block256LdlqFactors::from_full_hessian_f64(&h_f64, d, damp);
            quantize_rows_block256_ldlq_with(fmt, n_rows, d, 8, read_row, |_| &factors)
        }
    }

    pub(crate) fn compute_w2_gh_sqrt_weights(
        &self,
        li: usize,
        w1_q: &[u8],
        w1_s: &[u8],
        n_rows: usize,
        clamp_scale: f32,
    ) -> Vec<f32> {
        let d = self.dim;
        let mu_l = &self.mu[li * d..(li + 1) * d];
        let cov_l = &self.cov[li * d * d..(li + 1) * d * d];
        let inv_clamp = 1.0 / clamp_scale;
        par_map_mxfp4_rows(w1_q, w1_s, n_rows, d, |w_row| {
            let (mut m_z, mut v_z) = (0.0f32, 0.0f32);
            for i in 0..d {
                let wi = w_row[i];
                m_z += wi * mu_l[i];
                let cov_row = &cov_l[i * d..i * d + i];
                let mut dot_c = 0.0f32;
                for j in 0..i {
                    dot_c += cov_row[j] * w_row[j];
                }
                v_z += wi * (2.0 * dot_c + cov_l[i * d + i] * wi);
            }
            let std_z = v_z.max(1e-12).sqrt();
            let mut e_x2 = 0.0f32;
            for k in 0..16 {
                let z = m_z + std_z * GH16_U[k];
                if z > 0.0 {
                    let act = clamp_scale * (z * z * inv_clamp).tanh();
                    e_x2 += GH16_W[k] * act * act;
                }
            }
            e_x2.max(1e-12).sqrt()
        })
    }
}

fn par_map_mxfp4_rows<F>(w_q: &[u8], w_s: &[u8], n_rows: usize, k: usize, f: F) -> Vec<f32>
where
    F: Fn(&[f32]) -> f32 + Sync,
{
    let mut out = vec![0.0f32; n_rows];
    let (q_stride, s_stride) = (k / 2, k / 32);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem = out.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (slice, next) = rem.split_at_mut(take);
            rem = next;
            let start = r0;
            r0 += take;
            let f_ref = &f;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for (lr, slot) in slice.iter_mut().enumerate() {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &w_q[gr * q_stride..(gr + 1) * q_stride],
                        &w_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    *slot = f_ref(&frow);
                }
            });
        }
    });
    out
}

pub(crate) fn compute_w1_row_norm4_from_mxfp4(
    w1_q: &[u8],
    w1_s: &[u8],
    n_rows: usize,
    k: usize,
) -> Vec<f32> {
    par_map_mxfp4_rows(w1_q, w1_s, n_rows, k, |frow| {
        let n2: f64 = frow.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        #[expect(clippy::cast_possible_truncation, reason = "positive norm fits f32")]
        {
            (n2 * n2) as f32
        }
    })
}

/// Builds a `Block256LdlqFactors` from per-chunk diagonal Hessian weights `d_exp` (`[k]`) using
/// the exact Walsh-Hadamard Toeplitz identity `(H_256 diag(d) H_256)[i, j] = (H_256 d)[i ^ j] / 16`.
fn block256_factors_from_diag(d_exp: &[f32], damp: f32) -> Block256LdlqFactors {
    let n_chunks = d_exp.len() / 256;
    let mut rot_blocks = Vec::with_capacity(n_chunks);
    let mut diag_adds = Vec::with_capacity(n_chunks);
    for ch in 0..n_chunks {
        let mut hd: [f32; 256] = d_exp[ch * 256..(ch + 1) * 256].try_into().unwrap();
        let mean_d = (hd.iter().copied().sum::<f32>() / 256.0).max(1e-8);
        diag_adds.push(f64::from(damp * mean_d));
        fwht_256_inplace(&mut hd);
        let mut h_rot = vec![0.0f64; 256 * 256];
        for i in 0..256 {
            for j in 0..256 {
                h_rot[i * 256 + j] = f64::from(hd[i ^ j]) * 0.0625;
            }
        }
        rot_blocks.push(h_rot);
    }
    Block256LdlqFactors::from_rotated_blocks_f64(&rot_blocks, &diag_adds, damp)
}

/// Parallel per-expert diagonal-Hessian Hadamard Block-256 LDLQ encoder (`W2` `8D-256` or `8D-16`).
#[expect(
    clippy::too_many_arguments,
    reason = "MXFP4 slab buffers + per-expert diagonal weights + dimensions"
)]
pub(crate) fn quantize_mxfp4_slab_ldlq_diag(
    fmt: MoeMatrixFormat,
    w2_q: &[u8],
    w2_s: &[u8],
    d_weights: &[f32],
    n_exp: usize,
    rows_per_exp: usize,
    k: usize,
    damp: f32,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    assert_eq!(d_weights.len(), n_exp * k);
    let factors: Vec<Block256LdlqFactors> = (0..n_exp)
        .map(|e| block256_factors_from_diag(&d_weights[e * k..(e + 1) * k], damp))
        .collect();
    let (qs, ss) = (k / 2, k / 32);
    quantize_rows_block256_ldlq_with(
        fmt,
        n_exp * rows_per_exp,
        k,
        8,
        |gr, dst| {
            dequant_mxfp4_row(
                &w2_q[gr * qs..(gr + 1) * qs],
                &w2_s[gr * ss..(gr + 1) * ss],
                dst,
            );
        },
        |gr| &factors[gr / rows_per_exp],
    )
    .expect("valid Mistral 5 AbsVQ LDLQ format")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41_ldlq::{quantize_f32_rows_block256_ldlq, quantize_f32_rows_full_ldlq};
    use half::f16;
    use siphon_runtime::absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, AbsVq4dCodebook, AbsVqCodebook,
        dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256, encode_row_absvq4d256,
        encode_row_absvq8d16, encode_row_absvq256,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies diagonal and full-Hessian Mistral 5 LDLQ SQNR gains across AbsVQ formats"
    )]
    fn mistral5_ldlq_beats_unweighted_on_anisotropic_and_correlated_hessians() {
        let mut orig = [0.0f32; 256];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut orig {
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

        let mut d_aniso = [0.05f32; 256];
        for (i, slot) in d_aniso.iter_mut().enumerate() {
            if (i * 37 + 11) % 5 == 0 {
                *slot = 10.0;
            }
        }
        let cb16 = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
        let (mut p16, mut s16) = (vec![0u8; 48], vec![f16::ZERO; 1]);
        encode_row_absvq8d16(&orig, &cb16, 8, &mut p16, &mut s16);
        let dq16 = dequant_row_absvq8d16(&p16, &s16, ABSVQ_8D16_CB, 8);

        let fac_diag = block256_factors_from_diag(&d_aniso, ABSVQ_LDLQ_DAMP);
        let (p16_ldlq, s16_b) = quantize_f32_rows_block256_ldlq(
            MoeMatrixFormat::AbsVq8d16,
            &orig,
            1,
            256,
            8,
            &fac_diag,
        )
        .unwrap();
        let s16_ldlq = [f16::from_le_bytes([s16_b[0], s16_b[1]])];
        let dq16_ldlq = dequant_row_absvq8d16(&p16_ldlq, &s16_ldlq, ABSVQ_8D16_CB, 8);
        let sig_h: f32 = orig.iter().zip(&d_aniso).map(|(a, d)| a * a * d).sum();
        let nse_base: f32 = orig
            .iter()
            .zip(&dq16)
            .zip(&d_aniso)
            .map(|((a, b), d)| (a - b).powi(2) * d)
            .sum();
        let nse_ldlq: f32 = orig
            .iter()
            .zip(&dq16_ldlq)
            .zip(&d_aniso)
            .map(|((a, b), d)| (a - b).powi(2) * d)
            .sum();
        assert!(10.0 * (sig_h / nse_ldlq).log10() > 10.0 * (sig_h / nse_base).log10() + 1.5);

        let mut h_gen = vec![0.0f64; 256 * 256];
        for i in 0..256 {
            h_gen[i * 256 + i] = f64::from(d_aniso[i]);
            #[expect(clippy::cast_precision_loss, reason = "test index")]
            let (u1, u2) = (((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos());
            for j in 0..256 {
                #[expect(clippy::cast_precision_loss, reason = "test index")]
                let (v1, v2) = (((j as f64) * 0.13).sin(), ((j as f64) * 0.29).cos());
                h_gen[i * 256 + j] += 25.0 * u1 * v1 + 15.0 * u2 * v2;
            }
        }
        let quad = |v: &[f32]| -> f64 {
            (0..256)
                .map(|i| {
                    let vi = f64::from(v[i]);
                    (0..256)
                        .map(|j| vi * h_gen[i * 256 + j] * f64::from(v[j]))
                        .sum::<f64>()
                })
                .sum()
        };
        let sig_g = quad(&orig);
        let diff =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
        let fac_full = FullDimLdlqFactors::from_hessian_f64(&h_gen, 256, ABSVQ_W1_SIGMA_DAMP);

        let cb_4d = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
        let (mut p4d, mut s4d) = (vec![0u8; 96], vec![f16::ZERO; 1]);
        encode_row_absvq4d256(&orig, &cb_4d, 8, &mut p4d, &mut s4d);
        let dq_4d = dequant_row_absvq4d256(&p4d, &s4d, ABSVQ_4D256_CB, 8);
        let (p4_ldlq, s4_b) =
            quantize_f32_rows_full_ldlq(MoeMatrixFormat::AbsVq4d256, &orig, 1, 256, 8, &fac_full)
                .unwrap();
        let dq4_ldlq = dequant_row_absvq4d256(
            &p4_ldlq,
            &[f16::from_le_bytes([s4_b[0], s4_b[1]])],
            ABSVQ_4D256_CB,
            8,
        );
        assert!(
            10.0 * (sig_g / quad(&diff(&orig, &dq4_ldlq))).log10()
                > 10.0 * (sig_g / quad(&diff(&orig, &dq_4d))).log10() + 2.0
        );

        let cb256 = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
        let (mut c8, mut s8) = (vec![0u16; 32], vec![f16::ZERO; 1]);
        encode_row_absvq256(&orig, &cb256, 8, &mut c8, &mut s8);
        let dq8 = dequant_row_absvq256(&c8, &s8, ABSVQ_256_CB, 8);
        let (b8_ldlq, s8_b) =
            quantize_f32_rows_full_ldlq(MoeMatrixFormat::AbsVq8d256, &orig, 1, 256, 8, &fac_full)
                .unwrap();
        let c8_ldlq: Vec<u16> = b8_ldlq
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let dq8_ldlq = dequant_row_absvq256(
            &c8_ldlq,
            &[f16::from_le_bytes([s8_b[0], s8_b[1]])],
            ABSVQ_256_CB,
            8,
        );
        assert!(
            10.0 * (sig_g / quad(&diff(&orig, &dq8_ldlq))).log10()
                > 10.0 * (sig_g / quad(&diff(&orig, &dq8))).log10() + 2.0
        );
    }
}
