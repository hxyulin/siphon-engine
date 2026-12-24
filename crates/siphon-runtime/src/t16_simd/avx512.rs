//! `x86_64` AVX-512 VNNI + VBMI2 `T16` SIMD kernels (`group_shift == 8`, `K in 2..=8`).

use std::arch::x86_64::{
    __m512, __m512i, _MM_HINT_T0, _mm_add_epi32, _mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32,
    _mm_loadu_si128, _mm_prefetch, _mm_storeu_si128, _mm256_add_epi32, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_hadd_epi32, _mm256_loadu_si256,
    _mm512_abs_ps, _mm512_add_epi32, _mm512_add_ps, _mm512_and_si512, _mm512_avg_epu8,
    _mm512_castsi128_si512, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtps_epi32,
    _mm512_cvtsepi32_epi8, _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4,
    _mm512_load_si512, _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mask_blend_epi8,
    _mm512_mask_mov_ps, _mm512_max_epi32, _mm512_max_ps, _mm512_min_epi32, _mm512_movepi8_mask,
    _mm512_mul_ps, _mm512_mullo_epi16, _mm512_permute_ps, _mm512_permutex2var_epi8,
    _mm512_permutex2var_epi16, _mm512_permutexvar_epi16, _mm512_reduce_add_epi32,
    _mm512_reduce_max_ps, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
    _mm512_setzero_si512, _mm512_shrdv_epi16, _mm512_shuffle_f32x4, _mm512_sub_ps,
};
use std::sync::OnceLock;

use siphon_kernels::{T16_GAUSS_INV_RMS_F32, T16_GAUSS_LUT_256_I8};

use super::T16QuantInput;
use crate::t16::T16_INV_RMS_F32;

#[inline]
pub(super) fn has_avx512_t16() -> bool {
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

#[target_feature(enable = "avx512f")]
#[inline]
fn fwht_16_avx512(mut v: __m512) -> __m512 {
    let s1 = _mm512_permute_ps::<0xB1>(v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s1), 0xAAAA, _mm512_sub_ps(s1, v));
    let s2 = _mm512_permute_ps::<0x4E>(v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s2), 0xCCCC, _mm512_sub_ps(s2, v));
    let s4 = _mm512_shuffle_f32x4::<0xB1>(v, v);
    v = _mm512_mask_mov_ps(_mm512_add_ps(v, s4), 0xF0F0, _mm512_sub_ps(s4, v));
    let s8 = _mm512_shuffle_f32x4::<0x4E>(v, v);
    _mm512_mask_mov_ps(_mm512_add_ps(v, s8), 0xFF00, _mm512_sub_ps(s8, v))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
pub(super) unsafe fn quantize_chunk_fwht_avx512(src: &[f32], out_i8: &mut [i8]) -> (f32, i32) {
    unsafe {
        let ptr = src.as_ptr();
        let mut r = [_mm512_setzero_ps(); 16];
        for (i, slot) in r.iter_mut().enumerate() {
            *slot = fwht_16_avx512(_mm512_loadu_ps(ptr.add(i * 16)));
        }
        for stride in [1usize, 2, 4, 8] {
            let mut base = 0usize;
            while base < 16 {
                for i in base..base + stride {
                    let (lo, hi) = (r[i], r[i + stride]);
                    r[i] = _mm512_add_ps(lo, hi);
                    r[i + stride] = _mm512_sub_ps(lo, hi);
                }
                base += 2 * stride;
            }
        }
        let v_norm = _mm512_set1_ps(0.0625);
        let (mut m0, mut m1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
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
        let (v_lo, v_hi) = (_mm512_set1_epi32(-127), _mm512_set1_epi32(127));
        let mut v_sum = _mm512_setzero_si512();
        let out_ptr = out_i8.as_mut_ptr();
        for (i, &rv) in r.iter().enumerate() {
            let q = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(rv, v_inv)), v_lo),
                v_hi,
            );
            v_sum = _mm512_add_epi32(v_sum, q);
            _mm_storeu_si128(out_ptr.add(i * 16).cast(), _mm512_cvtsepi32_epi8(q));
        }
        (scale, _mm512_reduce_add_epi32(v_sum))
    }
}

#[target_feature(enable = "avx2,avx512f")]
#[inline]
fn reduce4_i32_avx512(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> [i32; 4] {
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
    let h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
    let sum4 = _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256::<1>(h0123),
    );
    let mut out = [0_i32; 4];
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), sum4) };
    out
}

#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_le_to_f32_f16c(ptr: *const u8) -> f32 {
    let bits = unsafe { std::ptr::read_unaligned(ptr.cast::<u16>()) };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[repr(C, align(64))]
struct T16Avx512Table {
    perm_lo: [[u16; 32]; 8],
    perm_hi: [[u16; 32]; 8],
    shift: [u16; 32],
}

impl T16Avx512Table {
    const fn new(k: usize) -> Self {
        let (k_lo, ch_w) = (k / 2, 8 * k);
        let (mut perm_lo, mut perm_hi, mut shift) = ([[0u16; 32]; 8], [[0u16; 32]; 8], [0u16; 32]);
        let mut lane = 0usize;
        while lane < 32 {
            shift[lane] = (((lane / 2) * k + (lane & 1) * k_lo) & 15) as u16;
            lane += 1;
        }
        let mut g = 0usize;
        while g < 8 {
            let mut l = 0usize;
            while l < 32 {
                let t = g * 32 + l;
                let w0 = (((t / 2) * k + (t & 1) * k_lo) >> 4) % ch_w;
                perm_lo[g][l] = w0 as u16;
                perm_hi[g][l] = ((w0 + 1) % ch_w) as u16;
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

#[repr(C, align(64))]
struct Align64Bytes([u8; 64]);

const fn make_parity_perm(odd: u8) -> Align64Bytes {
    let mut a = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        a[i] = (i * 2) as u8 + odd;
        i += 1;
    }
    Align64Bytes(a)
}

const AVX512_PERM_EVEN_BYTES: Align64Bytes = make_parity_perm(0);
const AVX512_PERM_ODD_BYTES: Align64Bytes = make_parity_perm(1);

#[repr(C, align(64))]
struct Align64GaussLut([[u8; 64]; 4]);

const AVX512_GAUSS_LUT_U8: Align64GaussLut = {
    let mut lut = [[0u8; 64]; 4];
    let mut i = 0usize;
    while i < 256 {
        lut[i / 64][i % 64] = T16_GAUSS_LUT_256_I8[i].cast_unsigned() ^ 0x80;
        i += 1;
    }
    Align64GaussLut(lut)
};

struct Avx512Const<const K: usize>;
impl<const K: usize> Avx512Const<K> {
    const CH_B: usize = 16 * K;
    const TABLE: T16Avx512Table = T16Avx512Table::new(K);
}

#[derive(Clone, Copy)]
struct DecodeRegs {
    v_shift: __m512i,
    v_mask: __m512i,
    v_mul: __m512i,
    v_even: __m512i,
    v_odd: __m512i,
    lut0: __m512i,
    lut1: __m512i,
    lut2: __m512i,
    lut3: __m512i,
    inv_rms: f32,
}

impl DecodeRegs {
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
    #[inline]
    unsafe fn load<const K: usize, const GAUSS: u8>() -> Self {
        unsafe {
            Self {
                v_shift: _mm512_load_si512(Avx512Const::<K>::TABLE.shift.as_ptr().cast()),
                v_mask: _mm512_set1_epi16(if GAUSS == 2 { 0x0FFF } else { 0x03FF }),
                v_mul: _mm512_set1_epi16(0x9597_u16.cast_signed()),
                v_even: _mm512_load_si512(AVX512_PERM_EVEN_BYTES.0.as_ptr().cast()),
                v_odd: _mm512_load_si512(AVX512_PERM_ODD_BYTES.0.as_ptr().cast()),
                lut0: _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[0].as_ptr().cast()),
                lut1: _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[1].as_ptr().cast()),
                lut2: _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[2].as_ptr().cast()),
                lut3: _mm512_load_si512(AVX512_GAUSS_LUT_U8.0[3].as_ptr().cast()),
                inv_rms: if GAUSS == 0 {
                    T16_INV_RMS_F32
                } else {
                    T16_GAUSS_INV_RMS_F32
                },
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
    #[inline]
    unsafe fn decode_64<const K: usize, const GAUSS: u8>(
        &self,
        v0: __m512i,
        v1: __m512i,
        q: usize,
    ) -> __m512i {
        let table = &Avx512Const::<K>::TABLE;
        let (pl0, ph0, pl1, ph1) = unsafe {
            (
                _mm512_load_si512(table.perm_lo[2 * q].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[2 * q].as_ptr().cast()),
                _mm512_load_si512(table.perm_lo[2 * q + 1].as_ptr().cast()),
                _mm512_load_si512(table.perm_hi[2 * q + 1].as_ptr().cast()),
            )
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
        let s0 = _mm512_and_si512(_mm512_shrdv_epi16(lo0, hi0, self.v_shift), self.v_mask);
        let s1 = _mm512_and_si512(_mm512_shrdv_epi16(lo1, hi1, self.v_shift), self.v_mask);
        let h0 = _mm512_mullo_epi16(s0, self.v_mul);
        let h1 = _mm512_mullo_epi16(s1, self.v_mul);
        let b_hi = _mm512_permutex2var_epi8(h0, self.v_odd, h1);
        if GAUSS == 0 {
            _mm512_avg_epu8(_mm512_permutex2var_epi8(h0, self.v_even, h1), b_hi)
        } else {
            let lo128 = _mm512_permutex2var_epi8(self.lut0, b_hi, self.lut1);
            let hi128 = _mm512_permutex2var_epi8(self.lut2, b_hi, self.lut3);
            _mm512_mask_blend_epi8(_mm512_movepi8_mask(b_hi), lo128, hi128)
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
#[inline]
unsafe fn prefetch_chunk<const K: usize>(base: *const u8, pf: usize) {
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(base.add(pf).cast());
        if K >= 5 {
            _mm_prefetch::<_MM_HINT_T0>(base.add(pf + 64).cast());
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
#[inline]
unsafe fn load_chunk_avx512<const K: usize>(ptr: *const u8, is_last: bool) -> (__m512i, __m512i) {
    unsafe {
        match K {
            2 => (
                _mm512_castsi256_si512(_mm256_loadu_si256(ptr.cast())),
                _mm512_setzero_si512(),
            ),
            3 => {
                let v0 = if is_last {
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(ptr.cast())),
                        _mm256_castsi128_si256(_mm_loadu_si128(ptr.add(32).cast())),
                    )
                } else {
                    _mm512_loadu_si512(ptr.cast())
                };
                (v0, _mm512_setzero_si512())
            }
            4 => (_mm512_loadu_si512(ptr.cast()), _mm512_setzero_si512()),
            5 => {
                let v1 = if is_last {
                    _mm512_castsi128_si512(_mm_loadu_si128(ptr.add(64).cast()))
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (_mm512_loadu_si512(ptr.cast()), v1)
            }
            6 => {
                let v1 = if is_last {
                    _mm512_castsi256_si512(_mm256_loadu_si256(ptr.add(64).cast()))
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (_mm512_loadu_si512(ptr.cast()), v1)
            }
            7 => {
                let v1 = if is_last {
                    _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_loadu_si256(ptr.add(64).cast())),
                        _mm256_castsi128_si256(_mm_loadu_si128(ptr.add(96).cast())),
                    )
                } else {
                    _mm512_loadu_si512(ptr.add(64).cast())
                };
                (_mm512_loadu_si512(ptr.cast()), v1)
            }
            8 => (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(64).cast()),
            ),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_4rows_k<const K: usize, const GAUSS: u8>(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    qx: &T16QuantInput,
) -> [f32; 4] {
    let ch_b = Avx512Const::<K>::CH_B;
    let n_chunks = qx.n_chunks;
    assert!(
        row_c >= n_chunks * ch_b
            && row_s >= n_chunks * 2
            && codes_4.len() >= 4 * row_c
            && scales_4.len() >= 4 * row_s
            && qx.x_i8.len() >= n_chunks * 256
    );
    unsafe {
        let regs = DecodeRegs::load::<K, GAUSS>();
        let r_ptrs = std::array::from_fn::<*const u8, 4, _>(|i| codes_4.as_ptr().add(i * row_c));
        let (s_base, x_base) = (scales_4.as_ptr(), qx.x_i8.as_ptr());
        let mut out = [0.0_f32; 4];
        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let (off, is_last) = (ch * ch_b, ch + 1 == n_chunks);
            if ch + 2 < n_chunks {
                for &rp in &r_ptrs {
                    prefetch_chunk::<K>(rp, (ch + 2) * ch_b);
                }
            }
            let c: [(__m512i, __m512i); 4] =
                std::array::from_fn(|i| load_chunk_avx512::<K>(r_ptrs[i].add(off), is_last));
            let mut a = [_mm512_setzero_si512(); 4];
            let x_ptr = x_base.add(ch * 256);
            for q in 0..4 {
                let x_vec = _mm512_loadu_si512(x_ptr.add(q * 64).cast());
                for i in 0..4 {
                    let w = regs.decode_64::<K, GAUSS>(c[i].0, c[i].1, q);
                    a[i] = _mm512_dpbusd_epi32(a[i], w, x_vec);
                }
            }
            let (bias, x_sc_rms, sc_off) = (128 * qx.x_sums[ch], x_sc * regs.inv_rms, ch * 2);
            for (i, sum_i) in reduce4_i32_avx512(a[0], a[1], a[2], a[3])
                .into_iter()
                .enumerate()
            {
                out[i] += ((sum_i - bias) as f32)
                    * (f16_le_to_f32_f16c(s_base.add(i * row_s + sc_off)) * x_sc_rms);
            }
        }
        out
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_row_multi_km<const K: usize, const M: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    let ch_b = Avx512Const::<K>::CH_B;
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b && row_scales_le.len() >= n_chunks * 2);
    unsafe {
        let regs = DecodeRegs::load::<K, GAUSS>();
        let (c_base, s_base) = (row_codes.as_ptr(), row_scales_le.as_ptr());
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let mut acc_f32 = [0.0_f32; M];
        for ch in 0..n_chunks {
            if ch + 2 < n_chunks {
                prefetch_chunk::<K>(c_base, (ch + 2) * ch_b);
            }
            let (v0, v1) = load_chunk_avx512::<K>(c_base.add(ch * ch_b), ch + 1 == n_chunks);
            let mut accs = [_mm512_setzero_si512(); M];
            let x_off = ch * 256;
            for q in 0..4 {
                let w = regs.decode_64::<K, GAUSS>(v0, v1, q);
                let q_off = x_off + q * 64;
                for j in 0..M {
                    accs[j] = _mm512_dpbusd_epi32(
                        accs[j],
                        w,
                        _mm512_loadu_si512(x_bases[j].add(q_off).cast()),
                    );
                }
            }
            let w_sc_rms = f16_le_to_f32_f16c(s_base.add(ch * 2)) * regs.inv_rms;
            for j in 0..M {
                let qx = &*qxs[j];
                let dot = _mm512_reduce_add_epi32(accs[j]) - 128 * qx.x_sums[ch];
                acc_f32[j] += (dot as f32) * (w_sc_rms * qx.x_scales[ch]);
            }
        }
        out[..M].copy_from_slice(&acc_f32);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_row_multi_large_k<const K: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    let (ch_b, m) = (Avx512Const::<K>::CH_B, qxs.len());
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(row_codes.len() >= n_chunks * ch_b && row_scales_le.len() >= n_chunks * 2);
    out[..m].fill(0.0);
    unsafe {
        let regs = DecodeRegs::load::<K, GAUSS>();
        let (c_base, s_base) = (row_codes.as_ptr(), row_scales_le.as_ptr());
        for ch in 0..n_chunks {
            if ch + 2 < n_chunks {
                prefetch_chunk::<K>(c_base, (ch + 2) * ch_b);
            }
            let (v0, v1) = load_chunk_avx512::<K>(c_base.add(ch * ch_b), ch + 1 == n_chunks);
            let w: [__m512i; 4] = std::array::from_fn(|q| regs.decode_64::<K, GAUSS>(v0, v1, q));
            let w_sc_rms = f16_le_to_f32_f16c(s_base.add(ch * 2)) * regs.inv_rms;
            let x_off = ch * 256;
            let mut j = 0usize;
            while j + 4 <= m {
                let mut acc = [_mm512_setzero_si512(); 4];
                for (q, &wq) in w.iter().enumerate() {
                    for u in 0..4 {
                        let ptr = (*qxs[j + u]).x_i8.as_ptr().add(x_off + q * 64);
                        acc[u] = _mm512_dpbusd_epi32(acc[u], wq, _mm512_loadu_si512(ptr.cast()));
                    }
                }
                for u in 0..4 {
                    let qu = &*qxs[j + u];
                    let du = _mm512_reduce_add_epi32(acc[u]) - 128 * qu.x_sums[ch];
                    out[j + u] += (du as f32) * (w_sc_rms * qu.x_scales[ch]);
                }
                j += 4;
            }
            while j < m {
                let qj = &*qxs[j];
                let pj = qj.x_i8.as_ptr().add(x_off);
                let mut aj = _mm512_setzero_si512();
                for (q, &wq) in w.iter().enumerate() {
                    aj = _mm512_dpbusd_epi32(aj, wq, _mm512_loadu_si512(pj.add(q * 64).cast()));
                }
                out[j] += ((_mm512_reduce_add_epi32(aj) - 128 * qj.x_sums[ch]) as f32)
                    * (w_sc_rms * qj.x_scales[ch]);
                j += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_2rows_multi_km<const K: usize, const M: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let ch_b = Avx512Const::<K>::CH_B;
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(
        row_c >= n_chunks * ch_b
            && row_s >= n_chunks * 2
            && codes_2.len() >= 2 * row_c
            && scales_2.len() >= 2 * row_s
    );
    unsafe {
        let regs = DecodeRegs::load::<K, GAUSS>();
        let (r0, r1) = (codes_2.as_ptr(), codes_2.as_ptr().add(row_c));
        let (s0, s1) = (scales_2.as_ptr(), scales_2.as_ptr().add(row_s));
        let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
        let (mut acc_f32_0, mut acc_f32_1) = ([0.0_f32; M], [0.0_f32; M]);
        for ch in 0..n_chunks {
            let (off, is_last) = (ch * ch_b, ch + 1 == n_chunks);
            if ch + 2 < n_chunks {
                prefetch_chunk::<K>(r0, (ch + 2) * ch_b);
                prefetch_chunk::<K>(r1, (ch + 2) * ch_b);
            }
            let (c0a, c0b) = load_chunk_avx512::<K>(r0.add(off), is_last);
            let (c1a, c1b) = load_chunk_avx512::<K>(r1.add(off), is_last);
            let (mut a0, mut a1) = ([_mm512_setzero_si512(); M], [_mm512_setzero_si512(); M]);
            let x_off = ch * 256;
            for q in 0..4 {
                let w0 = regs.decode_64::<K, GAUSS>(c0a, c0b, q);
                let w1 = regs.decode_64::<K, GAUSS>(c1a, c1b, q);
                let q_off = x_off + q * 64;
                for j in 0..M {
                    let x_vec = _mm512_loadu_si512(x_bases[j].add(q_off).cast());
                    a0[j] = _mm512_dpbusd_epi32(a0[j], w0, x_vec);
                    a1[j] = _mm512_dpbusd_epi32(a1[j], w1, x_vec);
                }
            }
            let w0_sc = f16_le_to_f32_f16c(s0.add(ch * 2)) * regs.inv_rms;
            let w1_sc = f16_le_to_f32_f16c(s1.add(ch * 2)) * regs.inv_rms;
            let mut j = 0usize;
            while j + 2 <= M {
                let sums = reduce4_i32_avx512(a0[j], a1[j], a0[j + 1], a1[j + 1]);
                let (qa, qb) = (&*qxs[j], &*qxs[j + 1]);
                let (ba, bb) = (128 * qa.x_sums[ch], 128 * qb.x_sums[ch]);
                acc_f32_0[j] += ((sums[0] - ba) as f32) * (w0_sc * qa.x_scales[ch]);
                acc_f32_1[j] += ((sums[1] - ba) as f32) * (w1_sc * qa.x_scales[ch]);
                acc_f32_0[j + 1] += ((sums[2] - bb) as f32) * (w0_sc * qb.x_scales[ch]);
                acc_f32_1[j + 1] += ((sums[3] - bb) as f32) * (w1_sc * qb.x_scales[ch]);
                j += 2;
            }
            if j < M {
                let qx = &*qxs[j];
                let bias = 128 * qx.x_sums[ch];
                acc_f32_0[j] +=
                    ((_mm512_reduce_add_epi32(a0[j]) - bias) as f32) * (w0_sc * qx.x_scales[ch]);
                acc_f32_1[j] +=
                    ((_mm512_reduce_add_epi32(a1[j]) - bias) as f32) * (w1_sc * qx.x_scales[ch]);
            }
        }
        out0[..M].copy_from_slice(&acc_f32_0);
        out1[..M].copy_from_slice(&acc_f32_1);
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_2rows_multi_large_k<const K: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let (ch_b, m) = (Avx512Const::<K>::CH_B, qxs.len());
    let n_chunks = unsafe { (*qxs[0]).n_chunks };
    assert!(
        row_c >= n_chunks * ch_b
            && row_s >= n_chunks * 2
            && codes_2.len() >= 2 * row_c
            && scales_2.len() >= 2 * row_s
    );
    out0[..m].fill(0.0);
    out1[..m].fill(0.0);
    unsafe {
        let regs = DecodeRegs::load::<K, GAUSS>();
        let (r0, r1) = (codes_2.as_ptr(), codes_2.as_ptr().add(row_c));
        let (s0, s1) = (scales_2.as_ptr(), scales_2.as_ptr().add(row_s));
        for ch in 0..n_chunks {
            let (off, is_last) = (ch * ch_b, ch + 1 == n_chunks);
            if ch + 2 < n_chunks {
                prefetch_chunk::<K>(r0, (ch + 2) * ch_b);
                prefetch_chunk::<K>(r1, (ch + 2) * ch_b);
            }
            let (c0a, c0b) = load_chunk_avx512::<K>(r0.add(off), is_last);
            let (c1a, c1b) = load_chunk_avx512::<K>(r1.add(off), is_last);
            let w0: [__m512i; 4] = std::array::from_fn(|q| regs.decode_64::<K, GAUSS>(c0a, c0b, q));
            let w1: [__m512i; 4] = std::array::from_fn(|q| regs.decode_64::<K, GAUSS>(c1a, c1b, q));
            let w0_sc = f16_le_to_f32_f16c(s0.add(ch * 2)) * regs.inv_rms;
            let w1_sc = f16_le_to_f32_f16c(s1.add(ch * 2)) * regs.inv_rms;
            let x_off = ch * 256;
            let mut j = 0usize;
            while j + 2 <= m {
                let (qa, qb) = (&*qxs[j], &*qxs[j + 1]);
                let (pa, pb) = (qa.x_i8.as_ptr().add(x_off), qb.x_i8.as_ptr().add(x_off));
                let (mut a0a, mut a1a, mut a0b, mut a1b) = (
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512(),
                );
                for q in 0..4 {
                    let (xa, xb) = (
                        _mm512_loadu_si512(pa.add(q * 64).cast()),
                        _mm512_loadu_si512(pb.add(q * 64).cast()),
                    );
                    a0a = _mm512_dpbusd_epi32(a0a, w0[q], xa);
                    a1a = _mm512_dpbusd_epi32(a1a, w1[q], xa);
                    a0b = _mm512_dpbusd_epi32(a0b, w0[q], xb);
                    a1b = _mm512_dpbusd_epi32(a1b, w1[q], xb);
                }
                let sums = reduce4_i32_avx512(a0a, a1a, a0b, a1b);
                let (ba, bb) = (128 * qa.x_sums[ch], 128 * qb.x_sums[ch]);
                out0[j] += ((sums[0] - ba) as f32) * (w0_sc * qa.x_scales[ch]);
                out1[j] += ((sums[1] - ba) as f32) * (w1_sc * qa.x_scales[ch]);
                out0[j + 1] += ((sums[2] - bb) as f32) * (w0_sc * qb.x_scales[ch]);
                out1[j + 1] += ((sums[3] - bb) as f32) * (w1_sc * qb.x_scales[ch]);
                j += 2;
            }
            if j < m {
                let qj = &*qxs[j];
                let pj = qj.x_i8.as_ptr().add(x_off);
                let (mut a0, mut a1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
                for q in 0..4 {
                    let x = _mm512_loadu_si512(pj.add(q * 64).cast());
                    a0 = _mm512_dpbusd_epi32(a0, w0[q], x);
                    a1 = _mm512_dpbusd_epi32(a1, w1[q], x);
                }
                let bias = 128 * qj.x_sums[ch];
                out0[j] +=
                    ((_mm512_reduce_add_epi32(a0) - bias) as f32) * (w0_sc * qj.x_scales[ch]);
                out1[j] +=
                    ((_mm512_reduce_add_epi32(a1) - bias) as f32) * (w1_sc * qj.x_scales[ch]);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_row_multi_k<const K: usize, const GAUSS: u8>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    unsafe {
        match qxs.len() {
            0 => {}
            1 => dot_row_multi_km::<K, 1, GAUSS>(row_codes, row_scales_le, qxs, out),
            2 => dot_row_multi_km::<K, 2, GAUSS>(row_codes, row_scales_le, qxs, out),
            3 => dot_row_multi_km::<K, 3, GAUSS>(row_codes, row_scales_le, qxs, out),
            4 => dot_row_multi_km::<K, 4, GAUSS>(row_codes, row_scales_le, qxs, out),
            5 => dot_row_multi_km::<K, 5, GAUSS>(row_codes, row_scales_le, qxs, out),
            6 => dot_row_multi_km::<K, 6, GAUSS>(row_codes, row_scales_le, qxs, out),
            _ => dot_row_multi_large_k::<K, GAUSS>(row_codes, row_scales_le, qxs, out),
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
unsafe fn dot_2rows_multi_k<const K: usize, const GAUSS: u8>(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    unsafe {
        match qxs.len() {
            0 => {}
            1 => {
                dot_2rows_multi_km::<K, 1, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            2 => {
                dot_2rows_multi_km::<K, 2, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            3 => {
                dot_2rows_multi_km::<K, 3, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            4 => {
                dot_2rows_multi_km::<K, 4, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            5 => {
                dot_2rows_multi_km::<K, 5, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            6 => {
                dot_2rows_multi_km::<K, 6, GAUSS>(codes_2, scales_2, row_c, row_s, qxs, out0, out1);
            }
            _ => dot_2rows_multi_large_k::<K, GAUSS>(
                codes_2, scales_2, row_c, row_s, qxs, out0, out1,
            ),
        }
    }
}

macro_rules! dispatch_kg {
    ($fn_name:ident, $k_bits:expr, $gauss:expr, $($arg:expr),+) => {{
        macro_rules! inner_k {
            ($g:literal) => {
                match $k_bits {
                    2 => $fn_name::<2, $g>($($arg),+),
                    3 => $fn_name::<3, $g>($($arg),+),
                    4 => $fn_name::<4, $g>($($arg),+),
                    5 => $fn_name::<5, $g>($($arg),+),
                    6 => $fn_name::<6, $g>($($arg),+),
                    7 => $fn_name::<7, $g>($($arg),+),
                    8 => $fn_name::<8, $g>($($arg),+),
                    _ => unreachable!("T16 K must be in 2..=8"),
                }
            };
        }
        match $gauss {
            1 => inner_k!(1),
            2 => inner_k!(2),
            _ => inner_k!(0),
        }
    }};
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
pub(super) unsafe fn dot_row_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    gauss: u8,
    qx: &T16QuantInput,
) -> f32 {
    let ptrs = [std::ptr::from_ref(qx)];
    let mut out = [0.0_f32; 1];
    unsafe {
        dot_row_multi_dispatch(row_codes, row_scales_le, k_bits, gauss, &ptrs, &mut out);
    }
    out[0]
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
pub(super) unsafe fn dot_4rows_dispatch(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    gauss: u8,
    qx: &T16QuantInput,
) -> [f32; 4] {
    unsafe {
        dispatch_kg!(
            dot_4rows_k,
            k_bits,
            gauss,
            codes_4,
            scales_4,
            row_c,
            row_s,
            qx
        )
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
pub(super) unsafe fn dot_row_multi_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    gauss: u8,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    unsafe {
        dispatch_kg!(
            dot_row_multi_k,
            k_bits,
            gauss,
            row_codes,
            row_scales_le,
            qxs,
            out
        );
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vnni,f16c")]
#[expect(
    clippy::too_many_arguments,
    reason = "2-row multi-token AVX-512 dispatcher"
)]
pub(super) unsafe fn dot_2rows_multi_dispatch(
    codes_2: &[u8],
    scales_2: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    gauss: u8,
    qxs: &[*const T16QuantInput],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    unsafe {
        dispatch_kg!(
            dot_2rows_multi_k,
            k_bits,
            gauss,
            codes_2,
            scales_2,
            row_c,
            row_s,
            qxs,
            out0,
            out1
        );
    }
}
