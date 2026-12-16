// Shared FP8 (E4M3), MXFP8 (UE8M0), and NVFP4 (E2M1 + Four-Over-Six) conversion,
// quantization, and Ada sm_89 E2M1 -> E4M3 LUT decoding helpers.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if !SIPHON_SM89
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "arch.cuh"

namespace siphon_quant {

constexpr float kFp32Max = 3.4028234663852886e38f;

// Two F16 values whose low 7 mantissa bits are zero (as E2M1 and E4M3 values are) widened
// to two BF16 values 2^-112 times as large.
__device__ __forceinline__ uint32_t f16x2_to_scaled_bf16x2(uint32_t u) {
    return ((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),
                               *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// Two E4M3 values (low byte first) as F16x2 bits or float2, exactly.
// On Ada+ (`sm_89+`): native `cvt.rn.f16x2.e4m3x2`.
// On Ampere (`sm_80`/`sm_86`): 4-instruction branchless shift + `hmul2(256.0h)` that is
// 0-ULP bit-exact across all 254 finite E4M3 values (normals, subnormals, and +/-0.0)
// without `<cuda_fp8.h>`'s branchy software CFG.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(bits), __NV_E4M3);
    return uint32_t(h.x) | (uint32_t(h.y) << 16);
#else
    uint32_t p;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(p) : "r"(bits));
    const uint32_t raw = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
    const uint32_t scale256 = 0x5c005c00u;
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&scale256));
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

// Pinned E4M3x2 -> F16x2 conversion: native `cvt.rn.f16x2.e4m3x2` on Ada+ (`sm_89+`),
// 4-instruction branchless `e4m3x2_to_f16x2` on Ampere (`sm_80`/`sm_86`).
__device__ __forceinline__ uint32_t cvt_e4m3x2_f16x2_pin(uint32_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(uint16_t(pair)));
    return out;
#else
    return e4m3x2_to_f16x2(pair);
#endif
}

// Packs 2 or 4 floats / 4 F16s to E4M3 bytes: native `cvt.rn.satfinite.e4m3x2.*` on `sm_89+`,
// 0-ULP software fallback on Ampere `sm_80`/`sm_86`.
__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    return uint16_t(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f32(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
#else
    const uint32_t lo = uint32_t(pack_e4m3x2_f32(a, b));
    const uint32_t hi = uint32_t(pack_e4m3x2_f32(c, d));
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f16x2(uint32_t h0, uint32_t h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
#else
    const uint32_t lo = uint32_t(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
    const uint32_t hi = uint32_t(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
    return lo | (hi << 16);
#endif
}

// Drop-in portable `m16n8k32` E4M3 MMA (F16-acc and F32-acc):
// - On Ada/Hopper/Blackwell (`sm_89+`): single native `mma.sync.aligned.m16n8k32.*.e4m3.e4m3.*`.
// - On Ampere (`sm_80`/`sm_86`): zero-shuffle split into 2x native `mma.sync.aligned.m16n8k16.*.f16.f16.*`
//   (142 TF/s F16-acc on RTX 3090), pairing even K-pairs (lo 16b) and odd K-pairs (hi 16b) identically
//   across A and B fragments for exact dot-product equivalence without lane shuffles.
__device__ __forceinline__ void mma_fp8_m16n8k32_f16_acc(uint32_t& h0, uint32_t& h1,
                                                         const uint32_t (&a)[4], uint32_t b0,
                                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    const uint32_t a0_lo = e4m3x2_to_f16x2(a[0] & 0xffffu);
    const uint32_t a1_lo = e4m3x2_to_f16x2(a[1] & 0xffffu);
    const uint32_t a2_lo = e4m3x2_to_f16x2(a[2] & 0xffffu);
    const uint32_t a3_lo = e4m3x2_to_f16x2(a[3] & 0xffffu);
    const uint32_t b0_lo = e4m3x2_to_f16x2(b0 & 0xffffu);
    const uint32_t b1_lo = e4m3x2_to_f16x2(b1 & 0xffffu);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0_lo), "r"(a1_lo), "r"(a2_lo), "r"(a3_lo), "r"(b0_lo), "r"(b1_lo));
    const uint32_t a0_hi = e4m3x2_to_f16x2(a[0] >> 16);
    const uint32_t a1_hi = e4m3x2_to_f16x2(a[1] >> 16);
    const uint32_t a2_hi = e4m3x2_to_f16x2(a[2] >> 16);
    const uint32_t a3_hi = e4m3x2_to_f16x2(a[3] >> 16);
    const uint32_t b0_hi = e4m3x2_to_f16x2(b0 >> 16);
    const uint32_t b1_hi = e4m3x2_to_f16x2(b1 >> 16);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0_hi), "r"(a1_hi), "r"(a2_hi), "r"(a3_hi), "r"(b0_hi), "r"(b1_hi));
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32_f16_init(uint32_t& h0, uint32_t& h1,
                                                          const uint32_t (&a)[4], uint32_t b0,
                                                          uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t zero = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(zero));
#else
    h0 = 0u;
    h1 = 0u;
    mma_fp8_m16n8k32_f16_acc(h0, h1, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32_f32_acc(float (&c)[4], const uint32_t (&a)[4],
                                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    const uint32_t a0_lo = e4m3x2_to_f16x2(a[0] & 0xffffu);
    const uint32_t a1_lo = e4m3x2_to_f16x2(a[1] & 0xffffu);
    const uint32_t a2_lo = e4m3x2_to_f16x2(a[2] & 0xffffu);
    const uint32_t a3_lo = e4m3x2_to_f16x2(a[3] & 0xffffu);
    const uint32_t b0_lo = e4m3x2_to_f16x2(b0 & 0xffffu);
    const uint32_t b1_lo = e4m3x2_to_f16x2(b1 & 0xffffu);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0_lo), "r"(a1_lo), "r"(a2_lo), "r"(a3_lo), "r"(b0_lo), "r"(b1_lo));
    const uint32_t a0_hi = e4m3x2_to_f16x2(a[0] >> 16);
    const uint32_t a1_hi = e4m3x2_to_f16x2(a[1] >> 16);
    const uint32_t a2_hi = e4m3x2_to_f16x2(a[2] >> 16);
    const uint32_t a3_hi = e4m3x2_to_f16x2(a[3] >> 16);
    const uint32_t b0_hi = e4m3x2_to_f16x2(b0 >> 16);
    const uint32_t b1_hi = e4m3x2_to_f16x2(b1 >> 16);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0_hi), "r"(a1_hi), "r"(a2_hi), "r"(a3_hi), "r"(b0_hi), "r"(b1_hi));
#endif
}

__device__ __forceinline__ uint16_t e4m3_to_f16_bits(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3).x;
#else
    const uint16_t raw = uint16_t((uint32_t(bits & 0x80u) << 8) | (uint32_t(bits & 0x7fu) << 7));
    const __half r = __hmul(__ushort_as_half(raw), __ushort_as_half(uint16_t(0x5c00u)));
    return __half_as_ushort(r);
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
#else
    const uint16_t raw = uint16_t((uint32_t(bits & 0x80u) << 8) | (uint32_t(bits & 0x7fu) << 7));
    return __half2float(__ushort_as_half(raw)) * 256.0f;
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    const uint32_t u = e4m3x2_to_f16x2(pair);
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// UE8M0 scale (`2^(bits - 127)`, with 0 mapped to `2^-127`) as float or as `scale * 2^112`
// duplicated into a BF16x2 pair.
__device__ __forceinline__ float e8m0_to_float(uint32_t bits) {
    return __uint_as_float(bits == 0 ? 0x400000u : bits << 23);
}

__device__ __forceinline__ uint32_t e8m0_scale_pair(uint32_t bits) {
    const uint32_t exp = bits == 0 ? 112u : min(bits + 112u, 255u);
    const uint32_t b = exp << 7;
    return b | (b << 16);
}

// Two E4M3 values (low byte first) as two BF16 values scaled by `scale_pair` (`0x77807780u`
// for unit scale, or `e8m0_scale_pair` for MXFP8).
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_scaled(uint32_t pair, uint32_t scale_pair) {
    const uint32_t r = f16x2_to_scaled_bf16x2(e4m3x2_to_f16x2(pair));
    return bf16x2_mul(r, scale_pair);
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t pair) {
    return e4m3x2_to_bf16x2_scaled(pair, 0x77807780u);
}

// Two E4M3 block scales (low byte, high byte) each multiplied by 2^112 and duplicated into
// a BF16x2 pair (`0x7780` is BF16 2^112), exact for all 254 finite E4M3 values.
__device__ __forceinline__ void e4m3x2_scale_pairs(uint32_t bits, uint32_t& lo_pair,
                                                   uint32_t& hi_pair) {
    const uint32_t scaled = f16x2_to_scaled_bf16x2(e4m3x2_to_f16x2(bits));
    const uint32_t lifted = bf16x2_mul(bf16x2_mul(scaled, 0x77807780u), 0x77807780u);
    const uint32_t lo = lifted & 0xffffu;
    const uint32_t hi = lifted >> 16;
    lo_pair = lo | (lo << 16);
    hi_pair = hi | (hi << 16);
}

// Two E2M1 values (low nibble first) widened to float2 or scaled BF16x2 (2^-112 times value).
__device__ __forceinline__ float2 e2m1x2_to_float2(uint32_t byte) {
#if SIPHON_SM89
    __half2_raw h;
    const uint32_t v = e2m1x2_to_f16x2_sm89(byte);
    h.x = uint16_t(v);
    h.y = uint16_t(v >> 16);
    return __half22float2(__half2(h));
#else
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(uint8_t(byte), __NV_E2M1);
    return __half22float2(__half2(h));
#endif
}

__device__ __forceinline__ uint32_t e2m1x2_to_scaled_bf16x2(uint32_t byte) {
#if SIPHON_SM89
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return (h >> 3) | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
#else
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(uint8_t(byte), __NV_E2M1);
    return f16x2_to_scaled_bf16x2(uint32_t(h.x) | (uint32_t(h.y) << 16));
#endif
}

// Four-Over-Six NVFP4 quantization helpers.
__device__ __forceinline__ float e4m3_round(float x) {
    const __nv_fp8_e4m3 q(x);
    return float(q);
}

__device__ __forceinline__ void load8_bf16_to_f32(const __nv_bfloat16* p, float* x) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_val(float lo_in, float hi_in, float& lo_val,
                                                   float& hi_val) {
#if SIPHON_SM89
    auto code = [](float y) -> uint32_t {
        const float a = fabsf(y);
        const uint32_t c = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                           uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) +
                           uint32_t(a > 5.f);
        return isnan(y) ? 7u : c | (__float_as_uint(y) >> 31 << 3);
    };
    const uint32_t byte = code(lo_in) | (code(hi_in) << 4);
    const float2 vals = e2m1x2_to_float2(byte);
    lo_val = vals.x;
    hi_val = vals.y;
    return byte;
#else
    uint32_t byte;
    uint32_t halves;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; "
        "cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(byte), "=r"(halves)
        : "f"(lo_in), "f"(hi_in));
    const __half2 h = *reinterpret_cast<const __half2*>(&halves);
    lo_val = __low2float(h);
    hi_val = __high2float(h);
    return byte;
#endif
}

template <bool kL2Error>
__device__ __forceinline__ float fp4_candidate(const float (&x)[16], float scale, float inverse,
                                               float outer, uint2& packed) {
    float error[16];
    uint32_t bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv, hv;
        bytes[i] =
            cvt_e2m1x2_val(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse), lv, hv);
        const float d0 = __fsub_rn(__fmul_rn(__fmul_rn(lv, scale), outer), x[2 * i]);
        const float d1 = __fsub_rn(__fmul_rn(__fmul_rn(hv, scale), outer), x[2 * i + 1]);
        if constexpr (kL2Error) {
            error[2 * i] = __fmul_rn(d0, d0);
            error[2 * i + 1] = __fmul_rn(d1, d1);
        } else {
            error[2 * i] = fabsf(d0);
            error[2 * i + 1] = fabsf(d1);
        }
    }
    packed.x = bytes[0] | bytes[1] << 8 | bytes[2] << 16 | bytes[3] << 24;
    packed.y = bytes[4] | bytes[5] << 8 | bytes[6] << 16 | bytes[7] << 24;
#pragma unroll
    for (int width = 8; width >= 1; width /= 2) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            error[i] = __fadd_rn(error[2 * i], error[2 * i + 1]);
        }
    }
    return error[0];
}

template <bool kL2Error>
__device__ __forceinline__ void quantize_block_nvfp4(const __nv_bfloat16* src, float encoder6,
                                                     float encoder4, float decoder,
                                                     float outer_scale, uint8_t* dst_v,
                                                     uint8_t* dst_s) {
    float x[16];
    load8_bf16_to_f32(src, x);
    load8_bf16_to_f32(src + 8, x + 8);
    float block_max = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        block_max = fmaxf(block_max, fabsf(x[i]));
    }
    const float scale6 = e4m3_round(fminf(__fmul_rn(block_max, encoder6), 448.f));
    const float scale4 = e4m3_round(fminf(__fmul_rn(block_max, encoder4), 448.f));
    const float inverse6 = fminf(__fdiv_rn(1.f, __fmul_rn(scale6, decoder)), kFp32Max);
    const float inverse4 = fminf(__fdiv_rn(1.f, __fmul_rn(scale4, decoder)), kFp32Max);
    uint2 packed6, packed4;
    const float error6 = fp4_candidate<kL2Error>(x, scale6, inverse6, outer_scale, packed6);
    const float error4 = fp4_candidate<kL2Error>(x, scale4, inverse4, outer_scale, packed4);
    const bool choose4 = error4 < error6;
    const uint2 packed = choose4 ? packed4 : packed6;
    const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
    *dst_s = scale.__x;
    *reinterpret_cast<uint2*>(dst_v) = packed;
}

template <bool kL2Error>
__device__ __forceinline__ void quantize_row_nvfp4(const __nv_bfloat16* __restrict__ row, int k,
                                                   uint8_t* __restrict__ values,
                                                   uint8_t* __restrict__ scales,
                                                   float* __restrict__ outer) {
    float amax = 0.f;
    for (int b = threadIdx.x % 32; b < k / 16; b += 32) {
        float x[16];
        load8_bf16_to_f32(row + b * 16, x);
        load8_bf16_to_f32(row + b * 16 + 8, x + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(x[i]));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float encoder = fminf(__fdiv_rn(1536.f, amax), kFp32Max);
    const float decoder = __fdiv_rn(1.f, encoder);
    const float outer_scale = __fmul_rn(amax, 1.f / 1536.f);
    if (threadIdx.x % 32 == 0) {
        *outer = outer_scale;
    }
    const float encoder6 = __fmul_rn(encoder, 1.f / 6.f);
    const float encoder4 = __fmul_rn(encoder, 0.25f);
    for (int b = threadIdx.x % 32; b < k / 16; b += 32) {
        quantize_block_nvfp4<kL2Error>(row + b * 16, encoder6, encoder4, decoder, outer_scale,
                                       values + b * 8, scales + b);
    }
}

// Ada sm_89 E2M1x8 -> rounded E4M3x8 LUT table & decode helpers (shared by linear_nvfp4
// and expert_matmul for overflow-proof 660 TFLOP/s f16-acc FP8 MMA).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
    return d;
}

__device__ __forceinline__ uint32_t e4m3_scale_field(uint32_t byte) {
    return max((byte & 0x7fu) >> 3, 1u);
}

#if SIPHON_SM89
constexpr int kSm89Fp4MaxSpread = 10;
constexpr int kSm89Fp4TableEntries = 16 * (kSm89Fp4MaxSpread + 1);

__device__ __forceinline__ void sm89_fp4_table_entry(uint8_t* entry, int index) {
    const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int m = index / (kSm89Fp4MaxSpread + 1);
    const int d = index % (kSm89Fp4MaxSpread + 1);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float w = magnitudes[v] * float(m) * exp2f(float(-1 - d));
        entry[v] = __nv_fp8_e4m3(w).__x;
    }
}

__device__ __forceinline__ void sm89_decode_e2m1x8(uint32_t x, uint2 entry, uint32_t (&rn)[2]) {
    const uint32_t magnitude = x & 0x77777777u;
    const uint32_t up = x << 4;
    const uint32_t sign0 = prmt_b32(up, x, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, x, 0xfbeau) & 0x80808080u;
    rn[0] = prmt_b32(entry.x, entry.y, magnitude) | sign0;
    rn[1] = prmt_b32(entry.x, entry.y, magnitude >> 16) | sign1;
}

__device__ __forceinline__ void sm89_mma_fp8_f16_fma(float (&c)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1, float s0, float s1) {
    uint32_t h0, h1;
    mma_fp8_m16n8k32_f16_init(h0, h1, a, b0, b1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    c[0] = __fmaf_rn(f0.x, s0, c[0]);
    c[1] = __fmaf_rn(f0.y, s0, c[1]);
    c[2] = __fmaf_rn(f1.x, s1, c[2]);
    c[3] = __fmaf_rn(f1.y, s1, c[3]);
}
#endif

}  // namespace siphon_quant
