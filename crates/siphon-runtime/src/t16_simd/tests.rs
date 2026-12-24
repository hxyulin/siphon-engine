use std::thread;
use std::time::{Duration, Instant};

use half::f16;
use siphon_kernels::{T16_GAUSS_S10_FLAG, T16_GAUSS_S12_FLAG};

use super::{
    T16CpuPool, T16HostExpertView, T16QuantInput, dot_t16_2rows_multi_i8, dot_t16_4rows_i8,
    dot_t16_row_i8, dot_t16_row_i8_scalar, dot_t16_row_multi_i8, pool::clipped_swiglu_f32,
    quantize_t16_input_f32,
};
use crate::t16::{dequant_t16_row, encode_row_t16, t16_chunk_bytes};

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
        #[expect(clippy::cast_precision_loss, reason = "test PRNG")]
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
        let mut gen_mat = |rows: usize, cols: usize, k: u32| {
            let mut codes = vec![0u8; rows * (cols / 256) * t16_chunk_bytes(k)];
            let mut scales = vec![0u8; rows * (cols / 256) * 2];
            for b in &mut codes {
                *b = rng.next_u8();
            }
            for s in scales.as_chunks_mut::<2>().0 {
                *s = f16::from_f32(rng.next_f32() * 0.08 + 0.02).to_le_bytes();
            }
            (codes, scales)
        };
        let (w1_codes, w1_scales) = gen_mat(inter, d, k1);
        let (w3_codes, w3_scales) = gen_mat(inter, d, k3);
        let (w2_codes, w2_scales) = gen_mat(d, inter, k2);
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

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut err_sq, mut ref_sq) = (0.0_f64, 0.0_f64);
    for (&a, &b) in got.iter().zip(want) {
        let d = f64::from(a) - f64::from(b);
        err_sq += d * d;
        ref_sq += f64::from(b) * f64::from(b);
    }
    (err_sq / ref_sq.max(1e-30)).sqrt()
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
    let (w1_c, w1_s) = (
        (d / 256) * t16_chunk_bytes(exp.w1_k),
        (d >> exp.group_shift) * 2,
    );
    let (w3_c, w3_s) = (
        (d / 256) * t16_chunk_bytes(exp.w3_k),
        (d >> exp.group_shift) * 2,
    );
    let mut hidden = vec![0.0_f32; inter];
    for (r, h) in hidden.iter_mut().enumerate() {
        let w1 = dequant_t16_row(
            &exp.w1_codes[r * w1_c..(r + 1) * w1_c],
            &scales_le_to_f16(&exp.w1_scales_le[r * w1_s..(r + 1) * w1_s]),
            exp.w1_k,
            exp.group_shift,
        );
        let w3 = dequant_t16_row(
            &exp.w3_codes[r * w3_c..(r + 1) * w3_c],
            &scales_le_to_f16(&exp.w3_scales_le[r * w3_s..(r + 1) * w3_s]),
            exp.w3_k,
            exp.group_shift,
        );
        let g: f32 = w1.iter().zip(x).map(|(&a, &b)| a * b).sum();
        let u: f32 = w3.iter().zip(x).map(|(&a, &b)| a * b).sum();
        *h = clipped_swiglu_f32(g, u, swiglu_limit);
    }
    let (w2_c, w2_s) = (
        (inter / 256) * t16_chunk_bytes(exp.w2_k),
        (inter >> exp.group_shift) * 2,
    );
    for (r, dst) in out_accum[..d].iter_mut().enumerate() {
        let w2 = dequant_t16_row(
            &exp.w2_codes[r * w2_c..(r + 1) * w2_c],
            &scales_le_to_f16(&exp.w2_scales_le[r * w2_s..(r + 1) * w2_s]),
            exp.w2_k,
            exp.group_shift,
        );
        let y: f32 = w2.iter().zip(&hidden).map(|(&a, &b)| a * b).sum();
        *dst += weight * y;
    }
}

fn ref_expert_scalar_i8(
    exp: &T16HostExpertView<'_>,
    weight: f32,
    qx: &T16QuantInput,
    d: usize,
    inter: usize,
    swiglu_limit: f32,
    out_accum: &mut [f32],
) {
    let (w1_c, w1_s) = (
        (d / 256) * t16_chunk_bytes(exp.w1_k),
        (d >> exp.group_shift) * 2,
    );
    let (w3_c, w3_s) = (
        (d / 256) * t16_chunk_bytes(exp.w3_k),
        (d >> exp.group_shift) * 2,
    );
    let mut hidden = vec![0.0_f32; inter];
    for (r, h) in hidden.iter_mut().enumerate() {
        let g = dot_t16_row_i8_scalar(
            &exp.w1_codes[r * w1_c..(r + 1) * w1_c],
            &exp.w1_scales_le[r * w1_s..(r + 1) * w1_s],
            exp.w1_k,
            exp.group_shift,
            qx,
        );
        let u = dot_t16_row_i8_scalar(
            &exp.w3_codes[r * w3_c..(r + 1) * w3_c],
            &exp.w3_scales_le[r * w3_s..(r + 1) * w3_s],
            exp.w3_k,
            exp.group_shift,
            qx,
        );
        *h = clipped_swiglu_f32(g, u, swiglu_limit);
    }
    let qh = quantize_t16_input_f32(&hidden);
    let (w2_c, w2_s) = (
        (inter / 256) * t16_chunk_bytes(exp.w2_k),
        (inter >> exp.group_shift) * 2,
    );
    for (r, dst) in out_accum[..d].iter_mut().enumerate() {
        let y = dot_t16_row_i8_scalar(
            &exp.w2_codes[r * w2_c..(r + 1) * w2_c],
            &exp.w2_scales_le[r * w2_s..(r + 1) * w2_s],
            exp.w2_k,
            exp.group_shift,
            &qh,
        );
        *dst += weight * y;
    }
}

#[test]
fn t16_simd_exact_parity_vs_scalar_all_k_and_group_shifts() {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    for &n_chunks in &[1usize, 3, 9] {
        let x: Vec<f32> = (0..n_chunks * 256).map(|_| rng.next_f32() * 2.5).collect();
        let qx = quantize_t16_input_f32(&x);
        for &group_shift in &[6u32, 7, 8] {
            for k_bits in 2u32..=8 {
                let row_c = n_chunks * t16_chunk_bytes(k_bits);
                let row_s = ((n_chunks * 256) >> group_shift) * 2;
                let codes_4: Vec<u8> = (0..4 * row_c).map(|_| rng.next_u8()).collect();
                let mut scales_4 = vec![0u8; 4 * row_s];
                for s in scales_4.as_chunks_mut::<2>().0 {
                    *s = f16::from_f32(rng.next_f32() * 0.25).to_le_bytes();
                }
                let simd4 =
                    dot_t16_4rows_i8(&codes_4, &scales_4, row_c, row_s, k_bits, group_shift, &qx);
                for (r, &v_simd4) in simd4.iter().enumerate() {
                    let (rc, rs) = (
                        &codes_4[r * row_c..(r + 1) * row_c],
                        &scales_4[r * row_s..(r + 1) * row_s],
                    );
                    let scalar = dot_t16_row_i8_scalar(rc, rs, k_bits, group_shift, &qx);
                    let simd = dot_t16_row_i8(rc, rs, k_bits, group_shift, &qx);
                    assert!(
                        (simd - scalar).abs() <= 1e-5,
                        "1-row mismatch K={k_bits} gs={group_shift}"
                    );
                    assert!(
                        (v_simd4 - scalar).abs() <= 1e-5,
                        "4-row mismatch K={k_bits} gs={group_shift}"
                    );
                    #[cfg(target_arch = "aarch64")]
                    if group_shift == 8 {
                        let nodot =
                            unsafe { super::neon::dot_row_nodot_dispatch(rc, rs, k_bits, &qx) };
                        assert!(
                            (nodot - scalar).abs() <= 1e-5,
                            "neon-nodot mismatch K={k_bits}"
                        );
                    }
                }
                if n_chunks == 1 && group_shift < 8 {
                    let (rc, rs) = (&codes_4[..row_c], &scales_4[..row_s]);
                    let dot_fp32: f32 =
                        dequant_t16_row(rc, &scales_le_to_f16(rs), k_bits, group_shift)
                            .iter()
                            .zip(&x)
                            .map(|(&a, &b)| a * b)
                            .sum();
                    let dot_q = dot_t16_row_i8_scalar(rc, rs, k_bits, group_shift, &qx);
                    assert!((dot_q - dot_fp32).abs() / dot_fp32.abs().max(1.0) < 0.05);
                }
            }
        }
    }
}

#[test]
fn t16_simd_parity_vs_fp32_dequant_all_k() {
    let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);
    let (dim, n_rows) = (2304usize, 32usize);
    let x: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let qx = quantize_t16_input_f32(&x);
    for k_bits in 2u32..=8 {
        let n_chunks = dim / 256;
        let row_c = n_chunks * t16_chunk_bytes(k_bits);
        let (mut ys, mut refs) = (Vec::with_capacity(n_rows), Vec::with_capacity(n_rows));
        for _ in 0..n_rows {
            let w: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 0.05).collect();
            let (mut codes, mut scales) = (vec![0u8; row_c], vec![f16::ZERO; n_chunks]);
            encode_row_t16(k_bits, &w, 8, &mut codes, &mut scales);
            let scales_le: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            refs.push(
                dequant_t16_row(&codes, &scales, k_bits, 8)
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a * b)
                    .sum(),
            );
            ys.push(dot_t16_row_i8(&codes, &scales_le, k_bits, 8, &qx));
        }
        assert!(
            rel_l2(&ys, &refs) < 1.5e-2,
            "K={k_bits} rel_L2 exceeded 1.5e-2"
        );
    }
}

#[test]
fn t16_cpu_pool_single_and_batched_parity() {
    let mut rng = XorShift64(0xCAFE_BABE_0001_0002);
    let (d, inter) = (256usize, 512usize);
    let owned = [
        OwnedExpert::random(&mut rng, d, inter, 3, 4, 3),
        OwnedExpert::random(&mut rng, d, inter, 4, 5, 4),
        OwnedExpert::random(&mut rng, d, inter, 5, 3, 5),
        OwnedExpert::random(&mut rng, d, inter, 3, 3, 4),
    ];
    for &n_threads in &[1usize, 4, 8] {
        let pool = T16CpuPool::new(n_threads);
        assert_eq!(pool.num_threads(), n_threads);
        for &swiglu_limit in &[0.0_f32, 7.0_f32] {
            for n_exp in 1..=4 {
                let x: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5).collect();
                let init: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.2).collect();
                let exps: Vec<_> = (0..n_exp)
                    .map(|i| (owned[i].view(), 0.25 + 0.15 * (i as f32)))
                    .collect();
                let (mut out_pool, mut out_ref) = (init.clone(), init);
                pool.run_experts_swiglu_accumulate(
                    &x,
                    &exps,
                    d,
                    inter,
                    swiglu_limit,
                    &mut out_pool,
                );
                for &(exp, w) in &exps {
                    ref_expert_fp32(&exp, w, &x, d, inter, swiglu_limit, &mut out_ref);
                }
                assert!(rel_l2(&out_pool, &out_ref) < 2.0e-2);
            }
            for seq_len in 1..=3 {
                let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 1.5).collect();
                let init: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 0.1).collect();
                let token_experts: Vec<Vec<_>> = (0..seq_len)
                    .map(|tok| {
                        if seq_len == 3 && tok == 1 {
                            Vec::new()
                        } else {
                            (0..=(tok % 3))
                                .map(|j| (owned[(tok + j) % 4].view(), 0.3 + 0.1 * (j as f32)))
                                .collect()
                        }
                    })
                    .collect();
                let (mut out_pool, mut out_ref) = (init.clone(), init);
                pool.run_experts_batch_swiglu_accumulate(
                    &xs,
                    &token_experts,
                    d,
                    inter,
                    swiglu_limit,
                    &mut out_pool,
                );
                for (tok, exps) in token_experts.iter().enumerate() {
                    for &(exp, w) in exps {
                        ref_expert_fp32(
                            &exp,
                            w,
                            &xs[tok * d..(tok + 1) * d],
                            d,
                            inter,
                            swiglu_limit,
                            &mut out_ref[tok * d..(tok + 1) * d],
                        );
                    }
                }
                assert!(rel_l2(&out_pool, &out_ref) < 2.0e-2);
            }
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end multi-token batch shared-expert pool parity test"
)]
fn t16_cpu_pool_batch_shared_experts_exact_parity() {
    let mut rng = XorShift64(0x5A5A_1234_ABCD_9876);
    let (d, inter) = (256usize, 512usize);
    let es = [
        OwnedExpert::random(&mut rng, d, inter, 3, 4, 3),
        OwnedExpert::random(&mut rng, d, inter, 4, 5, 4),
        OwnedExpert::random(&mut rng, d, inter, 5, 3, 5),
        OwnedExpert::random(&mut rng, d, inter, 3, 3, 4),
        OwnedExpert::random(&mut rng, d, inter, 6, 7, 8),
        OwnedExpert::random(&mut rng, d, inter, 2, 3, 4),
    ];

    let qxs: Vec<T16QuantInput> = (0..11)
        .map(|_| {
            quantize_t16_input_f32(&(0..512).map(|_| rng.next_f32() * 2.0).collect::<Vec<_>>())
        })
        .collect();
    let qx_ptrs: Vec<*const T16QuantInput> = qxs.iter().map(std::ptr::from_ref).collect();
    for k_bits in 2u32..=8 {
        let (row_c, row_s) = (2 * t16_chunk_bytes(k_bits), 4usize);
        let codes2: Vec<u8> = (0..2 * row_c).map(|_| rng.next_u8()).collect();
        let mut scales2 = vec![0u8; 2 * row_s];
        for s in scales2.as_chunks_mut::<2>().0 {
            *s = f16::from_f32(rng.next_f32() * 0.4).to_le_bytes();
        }
        for m in 2..=11 {
            let (mut out_m, mut out0, mut out1) =
                (vec![0.0_f32; m], vec![0.0_f32; m], vec![0.0_f32; m]);
            unsafe {
                dot_t16_row_multi_i8(
                    &codes2[..row_c],
                    &scales2[..row_s],
                    k_bits,
                    8,
                    &qx_ptrs[..m],
                    &mut out_m,
                );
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
                let w0 =
                    dot_t16_row_i8_scalar(&codes2[..row_c], &scales2[..row_s], k_bits, 8, &qxs[j]);
                let w1 =
                    dot_t16_row_i8_scalar(&codes2[row_c..], &scales2[row_s..], k_bits, 8, &qxs[j]);
                assert!(
                    (out_m[j] - w0).abs() <= 1e-5
                        && (out0[j] - w0).abs() <= 1e-5
                        && (out1[j] - w1).abs() <= 1e-5
                );
            }
        }
    }

    let scenarios: [Vec<Vec<(usize, f32)>>; 2] = [
        vec![
            vec![(0, 0.35), (1, 0.25), (3, 0.40)],
            vec![(1, 0.30), (0, 0.50), (2, 0.20)],
            vec![],
            vec![(0, 0.15), (2, 0.45), (4, 0.40)],
            vec![(0, 0.60), (1, 0.20), (5, 0.20)],
        ],
        vec![
            vec![(0, 0.50), (1, 0.50)],
            vec![(0, 0.40), (1, 0.30), (2, 0.30)],
            vec![(0, 0.70), (3, 0.30)],
            vec![(0, 0.25), (1, 0.25), (4, 0.50)],
            vec![(0, 0.60), (1, 0.40)],
            vec![(0, 0.35), (2, 0.65)],
            vec![(0, 0.20), (1, 0.30), (5, 0.50)],
        ],
    ];
    for &n_threads in &[1usize, 4, 8] {
        let pool = T16CpuPool::new(n_threads);
        for &swiglu_limit in &[0.0_f32, 7.0_f32] {
            for spec in &scenarios {
                let seq_len = spec.len();
                let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 1.5).collect();
                let init: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32() * 0.25).collect();
                let views: Vec<Vec<_>> = spec
                    .iter()
                    .map(|r| r.iter().map(|&(i, w)| (es[i].view(), w)).collect())
                    .collect();
                let (mut out_pool, mut out_ref) = (init.clone(), init);
                pool.run_experts_batch_swiglu_accumulate(
                    &xs,
                    &views,
                    d,
                    inter,
                    swiglu_limit,
                    &mut out_pool,
                );
                for (tok, exps) in views.iter().enumerate() {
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
                            &mut out_ref[tok * d..(tok + 1) * d],
                        );
                    }
                }
                let max_abs = out_pool
                    .iter()
                    .zip(&out_ref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(max_abs <= 1e-4, "shared batch max_abs={max_abs}");
            }
        }
    }
}

#[test]
fn t16_cpu_pool_park_and_wake_lifecycle() {
    let mut rng = XorShift64(0x9988_7766_5544_3322);
    let exp = OwnedExpert::random(&mut rng, 256, 256, 3, 3, 4);
    let x: Vec<f32> = (0..256).map(|_| rng.next_f32()).collect();
    let pool = T16CpuPool::with_spin_duration(4, Duration::from_micros(200));
    let (mut out1, mut out2) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    pool.run_experts_swiglu_accumulate(&x, &[(exp.view(), 1.0)], 256, 256, 7.0, &mut out1);
    thread::sleep(Duration::from_millis(5));
    pool.run_experts_swiglu_accumulate(&x, &[(exp.view(), 1.0)], 256, 256, 7.0, &mut out2);
    assert_eq!(out1, out2);
}

#[test]
fn t16_cpu_pool_indexed_batch_and_per_group_sharding_parity() {
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let (d, inter, seq_len) = (512usize, 512usize, 5usize);
    let experts: Vec<_> = (0u32..5)
        .map(|i| OwnedExpert::random(&mut rng, d, inter, 3 + (i % 2), 3, 4))
        .collect();
    let xs: Vec<f32> = (0..seq_len * d).map(|_| rng.next_f32()).collect();
    let token_ids = vec![
        vec![(0, 0.4), (1, 0.6)],
        vec![(0, 0.5), (2, 0.5)],
        vec![(0, 0.3), (3, 0.7)],
        vec![(0, 0.2), (4, 0.8)],
        vec![(0, 0.9)],
    ];
    let token_views: Vec<Vec<_>> = token_ids
        .iter()
        .map(|r| r.iter().map(|&(id, w)| (experts[id].view(), w)).collect())
        .collect();
    for n_threads in [1usize, 4, 7] {
        let pool = T16CpuPool::with_spin_duration(n_threads, Duration::from_micros(200));
        let (mut out_b, mut out_i) = (vec![0.0_f32; seq_len * d], vec![0.0_f32; seq_len * d]);
        pool.run_experts_batch_swiglu_accumulate(&xs, &token_views, d, inter, 7.0, &mut out_b);
        pool.run_experts_indexed_batch_swiglu_accumulate(
            &xs,
            &token_ids,
            |id| experts[id].view(),
            d,
            inter,
            7.0,
            &mut out_i,
        );
        assert_eq!(out_b, out_i);

        let single_ids = vec![vec![], vec![(0, 0.5), (2, 0.5)], vec![]];
        let (mut ref_s, mut idx_s) = (vec![0.0_f32; 3 * d], vec![0.0_f32; 3 * d]);
        pool.run_experts_swiglu_accumulate(
            &xs[d..2 * d],
            &[(experts[0].view(), 0.5), (experts[2].view(), 0.5)],
            d,
            inter,
            7.0,
            &mut ref_s[d..2 * d],
        );
        pool.run_experts_indexed_batch_swiglu_accumulate(
            &xs[..3 * d],
            &single_ids,
            |id| experts[id].view(),
            d,
            inter,
            7.0,
            &mut idx_s,
        );
        assert_eq!(ref_s, idx_s);
    }
}

#[test]
fn gauss_s10_and_s12_simd_matches_scalar_all_k_and_batches() {
    let mut rng = XorShift64(0x5120_9a05_cafe_1234);
    let (d, n_chunks) = (512usize, 2usize);
    let qxs: Vec<T16QuantInput> = (0..9)
        .map(|_| quantize_t16_input_f32(&(0..d).map(|_| rng.next_f32() * 1.4).collect::<Vec<_>>()))
        .collect();
    let qx_ptrs: Vec<*const T16QuantInput> = qxs.iter().map(std::ptr::from_ref).collect();
    for &gs in &[8u32, 8u32 | T16_GAUSS_S10_FLAG, 8u32 | T16_GAUSS_S12_FLAG] {
        for k_bits in 2u32..=8 {
            let (row_c, row_s) = (n_chunks * t16_chunk_bytes(k_bits), n_chunks * 2);
            let codes4: Vec<u8> = (0..4 * row_c).map(|_| rng.next_u8()).collect();
            let scales4: Vec<u8> = (0..4 * n_chunks)
                .flat_map(|_| f16::from_f32(0.02 + rng.next_f32().abs() * 0.15).to_le_bytes())
                .collect();
            let got4 = dot_t16_4rows_i8(&codes4, &scales4, row_c, row_s, k_bits, gs, &qxs[0]);
            for r in 0..4 {
                let (rc, rs) = (
                    &codes4[r * row_c..(r + 1) * row_c],
                    &scales4[r * row_s..(r + 1) * row_s],
                );
                let want = dot_t16_row_i8_scalar(rc, rs, k_bits, gs, &qxs[0]);
                assert!((dot_t16_row_i8(rc, rs, k_bits, gs, &qxs[0]) - want).abs() <= 1e-4);
                assert!((got4[r] - want).abs() <= 1e-4);
            }
            for m in [2usize, 3, 5, 6, 7, 9] {
                let (mut out1, mut out2_0, mut out2_1) =
                    (vec![0.0_f32; m], vec![0.0_f32; m], vec![0.0_f32; m]);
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
                        (out1[j] - w0).abs() <= 1e-4
                            && (out2_0[j] - w0).abs() <= 1e-4
                            && (out2_1[j] - w1).abs() <= 1e-4
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "throughput microbenchmark; run with -- --ignored --nocapture"]
fn t16_simd_throughput_bench() {
    let mut rng = XorShift64(0x0123_4567_89AB_CDEF);
    let (d, inter, pool) = (2304usize, 5120usize, T16CpuPool::global());
    let x: Vec<f32> = (0..d).map(|_| rng.next_f32()).collect();
    for &k in &[3u32, 4] {
        let experts: Vec<_> = (0..32)
            .map(|_| OwnedExpert::random(&mut rng, d, inter, k, k, k))
            .collect();
        let bytes_per_exp = experts[0].w1_codes.len()
            + experts[0].w1_scales.len()
            + experts[0].w3_codes.len()
            + experts[0].w3_scales.len()
            + experts[0].w2_codes.len()
            + experts[0].w2_scales.len();
        let mut out = vec![0.0_f32; d];
        let t0 = Instant::now();
        for it in 0..64usize {
            out.fill(0.0);
            pool.run_experts_swiglu_accumulate(
                &x,
                &[(experts[it % 32].view(), 0.5)],
                d,
                inter,
                7.0,
                &mut out,
            );
        }
        let s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[t16-bench-cold] threads={} K={k}: {:.3} ms/exp | {:.2} GB/s",
            pool.num_threads(),
            s * 1e3 / 64.0,
            (bytes_per_exp as f64 * 64.0) / (s * 1e9)
        );
    }
}
