//! `aarch64` NEON (+ optional `dotprod`) `T16` SIMD kernels (`group_shift == 8`, `K in 2..=8`).

use std::arch::aarch64::{
    int8x16_t, int16x8_t, uint8x16_t, uint8x16x2_t, uint16x8_t, vabsq_f32, vaddq_s32, vaddq_u8,
    vaddvq_s32, vandq_u16, vcombine_s8, vcombine_s16, vcvtaq_s32_f32, vdotq_s32, vdupq_n_f32,
    vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, veorq_u8, vget_low_s8, vld1q_f32, vld1q_s8, vld1q_s16,
    vld1q_u8, vmaxq_f32, vmaxq_s32, vmaxvq_f32, vminq_s32, vmovn_s16, vmovn_s32, vmull_high_s8,
    vmull_s8, vmulq_f32, vmulq_u16, vorrq_u16, vpadalq_s16, vqtbl1q_u8, vqtbl2q_u8,
    vreinterpretq_s8_u8, vreinterpretq_u8_u16, vreinterpretq_u16_u8, vrhaddq_u8, vshlq_n_u16,
    vshlq_u16, vst1q_s8, vuzp1q_u8, vuzp2q_u8,
};
use std::sync::OnceLock;

use half::f16;

use super::{T16QuantInput, dot_t16_row_i8_scalar};
use crate::t16::T16_INV_RMS_F32;

#[inline]
fn has_aarch64_dotprod() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[inline]
pub(super) unsafe fn quantize_chunk_rot_neon(blk: &[f32; 256], out_i8: &mut [i8]) -> (f32, i32) {
    // SAFETY: `blk` and `out_i8` have 256 elements; NEON is baseline on aarch64.
    unsafe {
        let ptr = blk.as_ptr();
        let (mut m0, mut m1, mut m2, mut m3) = (
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        );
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
        let (v_lo, v_hi) = (vdupq_n_s32(-127), vdupq_n_s32(127));
        let mut v_sum = vdupq_n_s32(0);
        let out_ptr = out_i8.as_mut_ptr();
        for i in (0..256).step_by(16) {
            let q: [_; 4] = std::array::from_fn(|k| {
                vminq_s32(
                    vmaxq_s32(
                        vcvtaq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i + k * 4)), v_inv)),
                        v_lo,
                    ),
                    v_hi,
                )
            });
            v_sum = vaddq_s32(
                v_sum,
                vaddq_s32(vaddq_s32(q[0], q[1]), vaddq_s32(q[2], q[3])),
            );
            let p01 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
            let p23 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
            vst1q_s8(out_ptr.add(i), vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
        }
        (scale, vaddvq_s32(v_sum))
    }
}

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

impl T16NeonTable {
    const fn new(k: usize) -> Self {
        let k_lo = k / 2;
        let (mut tbl_lo_0, mut tbl_lo_1) = ([0u8; 16], [0u8; 16]);
        let (mut tbl_b2_0, mut tbl_b2_1) = ([0xFFu8; 16], [0xFFu8; 16]);
        let (mut neg_shift_0, mut neg_shift_1) = ([0i16; 8], [0i16; 8]);
        let (mut has_bit7_0, mut has_bit7_1) = (false, false);

        let mut i = 0usize;
        while i < 8 {
            let pos = (i / 2) * k + (i & 1) * k_lo;
            let (byte_idx, bit_off) = ((pos >> 3) as u8, i16::from_le_bytes([(pos & 7) as u8, 0]));
            tbl_lo_0[2 * i] = byte_idx;
            tbl_lo_0[2 * i + 1] = byte_idx + 1;
            neg_shift_0[i] = -bit_off;
            if bit_off == 7 {
                tbl_b2_0[2 * i] = byte_idx + 2;
                has_bit7_0 = true;
            }
            let t = 8 + i;
            let pos1 = (t / 2) * k + (t & 1) * k_lo;
            let (b1, bo1) = ((pos1 >> 3) as u8, i16::from_le_bytes([(pos1 & 7) as u8, 0]));
            tbl_lo_1[2 * i] = b1;
            tbl_lo_1[2 * i + 1] = b1 + 1;
            neg_shift_1[i] = -bo1;
            if bo1 == 7 {
                tbl_b2_1[2 * i] = b1 + 2;
                has_bit7_1 = true;
            }
            i += 1;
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

struct NeonConst<const K: usize>;
impl<const K: usize> NeonConst<K> {
    const CH_B: usize = 16 * K;
    const DIRECT_BLOCKS: usize = (Self::CH_B - 16) / K + 1;
    const TABLE: T16NeonTable = T16NeonTable::new(K);
}

#[derive(Clone, Copy)]
struct NeonRegs {
    tbl_lo_0: uint8x16_t,
    tbl_lo_1: uint8x16_t,
    tbl_b2_0: uint8x16_t,
    tbl_b2_1: uint8x16_t,
    neg_sh_0: int16x8_t,
    neg_sh_1: int16x8_t,
    v_mask: uint16x8_t,
    v_mul: uint16x8_t,
    v_0x80: uint8x16_t,
}

impl NeonRegs {
    #[inline]
    unsafe fn load<const K: usize>() -> Self {
        let t = &NeonConst::<K>::TABLE;
        // SAFETY: NEON is baseline on aarch64 and `T16NeonTable` is static.
        unsafe {
            Self {
                tbl_lo_0: vld1q_u8(t.tbl_lo_0.as_ptr()),
                tbl_lo_1: vld1q_u8(t.tbl_lo_1.as_ptr()),
                tbl_b2_0: vld1q_u8(t.tbl_b2_0.as_ptr()),
                tbl_b2_1: vld1q_u8(t.tbl_b2_1.as_ptr()),
                neg_sh_0: vld1q_s16(t.neg_shift_0.as_ptr()),
                neg_sh_1: vld1q_s16(t.neg_shift_1.as_ptr()),
                v_mask: vdupq_n_u16(0x03FF),
                v_mul: vdupq_n_u16(0x9597),
                v_0x80: vdupq_n_u8(0x80),
            }
        }
    }

    #[inline]
    unsafe fn decode_16<const K: usize>(&self, win: uint8x16_t) -> int8x16_t {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let mut s0 = vshlq_u16(
                vreinterpretq_u16_u8(vqtbl1q_u8(win, self.tbl_lo_0)),
                self.neg_sh_0,
            );
            if NeonConst::<K>::TABLE.has_bit7_0 {
                s0 = vorrq_u16(
                    s0,
                    vshlq_n_u16::<9>(vreinterpretq_u16_u8(vqtbl1q_u8(win, self.tbl_b2_0))),
                );
            }
            let h0 = vreinterpretq_u8_u16(vmulq_u16(vandq_u16(s0, self.v_mask), self.v_mul));

            let mut s1 = vshlq_u16(
                vreinterpretq_u16_u8(vqtbl1q_u8(win, self.tbl_lo_1)),
                self.neg_sh_1,
            );
            if NeonConst::<K>::TABLE.has_bit7_1 {
                s1 = vorrq_u16(
                    s1,
                    vshlq_n_u16::<9>(vreinterpretq_u16_u8(vqtbl1q_u8(win, self.tbl_b2_1))),
                );
            }
            let h1 = vreinterpretq_u8_u16(vmulq_u16(vandq_u16(s1, self.v_mask), self.v_mul));
            let w_u8 = vrhaddq_u8(vuzp1q_u8(h0, h1), vuzp2q_u8(h0, h1));
            vreinterpretq_s8_u8(veorq_u8(w_u8, self.v_0x80))
        }
    }
}

#[inline]
unsafe fn load_wrap_win<const K: usize>(cb_ptr: *const u8, off: usize) -> uint8x16_t {
    const IOTA: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: `cb_ptr` has `16 * K >= 32` valid bytes.
    unsafe {
        let tail_lo = vld1q_u8(cb_ptr.add(NeonConst::<K>::CH_B - 16));
        let head_hi = vld1q_u8(cb_ptr);
        #[expect(clippy::cast_possible_truncation, reason = "off < 16")]
        let idx = vaddq_u8(vld1q_u8(IOTA.as_ptr()), vdupq_n_u8(off as u8));
        vqtbl2q_u8(uint8x16x2_t(tail_lo, head_hi), idx)
    }
}

macro_rules! define_neon_multi {
    ($fn_name:ident, $(#[$meta:meta])* ; $dot_op:expr) => {
        $(#[$meta])*
        unsafe fn $fn_name<const K: usize, const M: usize>(
            row_codes: &[u8],
            row_scales_le: &[u8],
            qxs: &[*const T16QuantInput],
            out: &mut [f32],
        ) {
            let (ch_b, direct_blocks) = (NeonConst::<K>::CH_B, NeonConst::<K>::DIRECT_BLOCKS);
            // SAFETY: caller guarantees `qxs[0..M]` are valid and share `n_chunks`.
            let n_chunks = unsafe { (*qxs[0]).n_chunks };
            assert!(row_codes.len() >= n_chunks * ch_b && row_scales_le.len() >= n_chunks * 2);
            // SAFETY: bounds verified above.
            unsafe {
                let regs = NeonRegs::load::<K>();
                let c_base = row_codes.as_ptr();
                let x_bases: [*const i8; M] = std::array::from_fn(|j| (*qxs[j]).x_i8.as_ptr());
                let mut acc_f32 = [0.0_f32; M];
                let dot_step: fn(std::arch::aarch64::int32x4_t, int8x16_t, int8x16_t) -> std::arch::aarch64::int32x4_t = $dot_op;
                for ch in 0..n_chunks {
                    let (cb_ptr, x_off) = (c_base.add(ch * ch_b), ch * 256);
                    let mut accs = [vdupq_n_s32(0); M];
                    for blk in 0..16 {
                        let win = if blk < direct_blocks {
                            vld1q_u8(cb_ptr.add(blk * K))
                        } else {
                            load_wrap_win::<K>(cb_ptr, blk * K - (ch_b - 16))
                        };
                        let w_i8 = regs.decode_16::<K>(win);
                        let b_off = x_off + blk * 16;
                        for j in 0..M {
                            accs[j] = dot_step(accs[j], w_i8, vld1q_s8(x_bases[j].add(b_off)));
                        }
                    }
                    let sc_off = ch * 2;
                    let w_sc = f16::from_le_bytes([row_scales_le[sc_off], row_scales_le[sc_off + 1]]).to_f32();
                    for j in 0..M {
                        let qx = &*qxs[j];
                        #[expect(clippy::cast_precision_loss, reason = "i32 dot fits f32")]
                        {
                            acc_f32[j] += (vaddvq_s32(accs[j]) as f32) * (w_sc * qx.x_scales[ch] * T16_INV_RMS_F32);
                        }
                    }
                }
                out[..M].copy_from_slice(&acc_f32);
            }
        }
    };
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
#[expect(clippy::incompatible_msrv, reason = "runtime-dispatched dotprod")]
fn dot_step_dotprod(
    acc: std::arch::aarch64::int32x4_t,
    w: int8x16_t,
    x: int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    vdotq_s32(acc, w, x)
}

#[inline]
fn dot_step_nodot(
    mut acc: std::arch::aarch64::int32x4_t,
    w: int8x16_t,
    x: int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    // SAFETY: baseline NEON on aarch64.
    unsafe {
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w), vget_low_s8(x)));
        vpadalq_s16(acc, vmull_high_s8(w, x))
    }
}

define_neon_multi!(
    dot_multi_dotprod_km,
    #[target_feature(enable = "neon,dotprod")]
    ; |a, w, x| dot_step_dotprod(a, w, x)
);
define_neon_multi!(dot_multi_nodot_km, ; dot_step_nodot);

#[cfg(test)]
pub(super) unsafe fn dot_row_nodot_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qx: &T16QuantInput,
) -> f32 {
    let ptrs = [std::ptr::from_ref(qx)];
    let mut out = [0.0_f32; 1];
    // SAFETY: `ptrs` points to live `qx`; baseline NEON on aarch64.
    unsafe {
        match k_bits {
            2 => dot_multi_nodot_km::<2, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            3 => dot_multi_nodot_km::<3, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            4 => dot_multi_nodot_km::<4, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            5 => dot_multi_nodot_km::<5, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            6 => dot_multi_nodot_km::<6, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            7 => dot_multi_nodot_km::<7, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            8 => dot_multi_nodot_km::<8, 1>(row_codes, row_scales_le, &ptrs, &mut out),
            _ => unreachable!(),
        }
    }
    out[0]
}

#[target_feature(enable = "neon,dotprod")]
#[expect(clippy::incompatible_msrv, reason = "runtime-dispatched dotprod")]
unsafe fn dot_4rows_dotprod_k<const K: usize>(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    qx: &T16QuantInput,
) -> [f32; 4] {
    let (ch_b, direct_blocks) = (NeonConst::<K>::CH_B, NeonConst::<K>::DIRECT_BLOCKS);
    let n_chunks = qx.n_chunks;
    assert!(
        row_c >= n_chunks * ch_b
            && row_s >= n_chunks * 2
            && codes_4.len() >= 4 * row_c
            && scales_4.len() >= 4 * row_s
            && qx.x_i8.len() >= n_chunks * 256
    );
    // SAFETY: bounds verified above; `target_feature` enables NEON + dotprod.
    unsafe {
        let regs = NeonRegs::load::<K>();
        let r_ptrs = std::array::from_fn::<*const u8, 4, _>(|i| codes_4.as_ptr().add(i * row_c));
        let x_base = qx.x_i8.as_ptr();
        let mut out = [0.0_f32; 4];
        for (ch, &x_sc) in qx.x_scales.iter().enumerate().take(n_chunks) {
            let off = ch * ch_b;
            let c_ptrs = std::array::from_fn::<*const u8, 4, _>(|i| r_ptrs[i].add(off));
            let x_ptr = x_base.add(ch * 256);
            let mut a = [vdupq_n_s32(0); 4];
            for blk in 0..16 {
                let x_i8 = vld1q_s8(x_ptr.add(blk * 16));
                for i in 0..4 {
                    let win = if blk < direct_blocks {
                        vld1q_u8(c_ptrs[i].add(blk * K))
                    } else {
                        load_wrap_win::<K>(c_ptrs[i], blk * K - (ch_b - 16))
                    };
                    a[i] = vdotq_s32(a[i], regs.decode_16::<K>(win), x_i8);
                }
            }
            let sc_off = ch * 2;
            for (i, acc_v) in a.into_iter().enumerate() {
                let so = i * row_s + sc_off;
                let w_sc = f16::from_le_bytes([scales_4[so], scales_4[so + 1]]).to_f32();
                #[expect(clippy::cast_precision_loss, reason = "i32 dot fits f32")]
                {
                    out[i] += (vaddvq_s32(acc_v) as f32) * (w_sc * x_sc * T16_INV_RMS_F32);
                }
            }
        }
        out
    }
}

unsafe fn dot_multi_k<const K: usize>(
    row_codes: &[u8],
    row_scales_le: &[u8],
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
    use_dotprod: bool,
) {
    let (mut off, m) = (0usize, qxs.len());
    // SAFETY: caller guarantees valid `qxs` pointers and `use_dotprod` matches CPU capability.
    unsafe {
        while off < m {
            let take = (m - off).min(5);
            let (q_sl, o_sl) = (&qxs[off..off + take], &mut out[off..off + take]);
            match (use_dotprod, take) {
                (true, 1) => dot_multi_dotprod_km::<K, 1>(row_codes, row_scales_le, q_sl, o_sl),
                (true, 2) => dot_multi_dotprod_km::<K, 2>(row_codes, row_scales_le, q_sl, o_sl),
                (true, 3) => dot_multi_dotprod_km::<K, 3>(row_codes, row_scales_le, q_sl, o_sl),
                (true, 4) => dot_multi_dotprod_km::<K, 4>(row_codes, row_scales_le, q_sl, o_sl),
                (true, _) => dot_multi_dotprod_km::<K, 5>(row_codes, row_scales_le, q_sl, o_sl),
                (false, 1) => dot_multi_nodot_km::<K, 1>(row_codes, row_scales_le, q_sl, o_sl),
                (false, 2) => dot_multi_nodot_km::<K, 2>(row_codes, row_scales_le, q_sl, o_sl),
                (false, 3) => dot_multi_nodot_km::<K, 3>(row_codes, row_scales_le, q_sl, o_sl),
                (false, 4) => dot_multi_nodot_km::<K, 4>(row_codes, row_scales_le, q_sl, o_sl),
                (false, _) => dot_multi_nodot_km::<K, 5>(row_codes, row_scales_le, q_sl, o_sl),
            }
            off += take;
        }
    }
}

pub(super) fn dot_row_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qx: &T16QuantInput,
) -> f32 {
    if !(2..=8).contains(&k_bits) {
        return dot_t16_row_i8_scalar(row_codes, row_scales_le, k_bits, 8, qx);
    }
    let ptrs = [std::ptr::from_ref(qx)];
    let mut out = [0.0_f32; 1];
    // SAFETY: `ptrs` points to live `qx`.
    unsafe { dot_row_multi_dispatch(row_codes, row_scales_le, k_bits, &ptrs, &mut out) };
    out[0]
}

pub(super) unsafe fn dot_row_multi_dispatch(
    row_codes: &[u8],
    row_scales_le: &[u8],
    k_bits: u32,
    qxs: &[*const T16QuantInput],
    out: &mut [f32],
) {
    let use_dp = has_aarch64_dotprod();
    // SAFETY: caller guarantees valid `qxs` pointers.
    unsafe {
        match k_bits {
            2 => dot_multi_k::<2>(row_codes, row_scales_le, qxs, out, use_dp),
            3 => dot_multi_k::<3>(row_codes, row_scales_le, qxs, out, use_dp),
            4 => dot_multi_k::<4>(row_codes, row_scales_le, qxs, out, use_dp),
            5 => dot_multi_k::<5>(row_codes, row_scales_le, qxs, out, use_dp),
            6 => dot_multi_k::<6>(row_codes, row_scales_le, qxs, out, use_dp),
            7 => dot_multi_k::<7>(row_codes, row_scales_le, qxs, out, use_dp),
            8 => dot_multi_k::<8>(row_codes, row_scales_le, qxs, out, use_dp),
            _ => unreachable!("T16 K must be in 2..=8"),
        }
    }
}

pub(super) fn dot_4rows_dispatch(
    codes_4: &[u8],
    scales_4: &[u8],
    row_c: usize,
    row_s: usize,
    k_bits: u32,
    qx: &T16QuantInput,
) -> [f32; 4] {
    if has_aarch64_dotprod() {
        // SAFETY: runtime feature check verified `dotprod`.
        unsafe {
            match k_bits {
                2 => dot_4rows_dotprod_k::<2>(codes_4, scales_4, row_c, row_s, qx),
                3 => dot_4rows_dotprod_k::<3>(codes_4, scales_4, row_c, row_s, qx),
                4 => dot_4rows_dotprod_k::<4>(codes_4, scales_4, row_c, row_s, qx),
                5 => dot_4rows_dotprod_k::<5>(codes_4, scales_4, row_c, row_s, qx),
                6 => dot_4rows_dotprod_k::<6>(codes_4, scales_4, row_c, row_s, qx),
                7 => dot_4rows_dotprod_k::<7>(codes_4, scales_4, row_c, row_s, qx),
                8 => dot_4rows_dotprod_k::<8>(codes_4, scales_4, row_c, row_s, qx),
                _ => unreachable!("T16 K must be in 2..=8"),
            }
        }
    } else {
        std::array::from_fn(|i| {
            dot_row_dispatch(
                &codes_4[i * row_c..(i + 1) * row_c],
                &scales_4[i * row_s..(i + 1) * row_s],
                k_bits,
                qx,
            )
        })
    }
}
