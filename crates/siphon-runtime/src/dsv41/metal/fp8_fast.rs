//! High-throughput Apple Silicon Metal FP8 (E4M3 + block-32x32 UE8M0) 2-row-per-SG and
//! constant-LUT GEMM kernels for DeepSeek-V4.1 (`wq_a`, `wkv`, `wq_b`, grouped `wo_a`, `wo_b`,
//! `shared_w13`, `shared_w2`, `lm_head`).
//!
//! Key wins over generic K-split / dynamic-branch kernels:
//! - 512-byte `constant half FP8_E4M3_H256[256]` LUT replaces 10-op ALU E4M3 decoding per byte.
//! - Compile-time `template <uint N_TOK>` specializations for EVERY `N_TOK in 1..=8` eliminate
//!   dynamic `if (n_tok >= k)` branches and dead accumulators across all verify batch sizes
//!   (`T = 1..=8`, plus exact `8`-row + remainder split for `T > 8`).
//! - 2 consecutive output rows per simdgroup (8 rows/TG) share the same 32-row UE8M0 scale block
//!   and reuse `x` loads 2x across both rows with ZERO K-split warp imbalance, ZERO threadgroup
//!   memory, and ZERO `threadgroup_barrier`s.

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const FP8_FAST_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

constant half FP8_E4M3_H256[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h,
};

static inline float fp8_ue8m0_f32(uchar bits) {
    uint b = uint(bits);
    return as_type<float>((b == 0u) ? 0x00400000u : (b << 23u));
}

// Exact FP8 E4M3 / 16.0h -> normal half in [-28.0h, 28.0h] (min nonzero = 2^-13 > half normal 2^-14).
// Eliminates half4 dot overflow up to |x| < 585 while keeping full FP16 ALU throughput!
static inline float fp8_ue8m0_mul16_f32(uchar bits) {
    uint b = uint(bits);
    return (b <= 250u)
        ? as_type<float>((b == 0u) ? (4u << 23u) : ((b + 4u) << 23u))
        : (fp8_ue8m0_f32(bits) * 16.0f);
}

static inline half4 fp8_decode4_h_div16(uchar4 w) {
    return half4(
        FP8_E4M3_H256[w.x],
        FP8_E4M3_H256[w.y],
        FP8_E4M3_H256[w.z],
        FP8_E4M3_H256[w.w]
    ) * 0.0625h;
}

static inline float4 fp8_decode4_sc(uchar4 w, float sc) {
    return float4(
        float(FP8_E4M3_H256[w.x]),
        float(FP8_E4M3_H256[w.y]),
        float(FP8_E4M3_H256[w.z]),
        float(FP8_E4M3_H256[w.w])
    ) * sc;
}

static inline float fp8_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ---------------------------------------------------------------------------
// 1. 4-Row-Per-SG Half4-Dot Block-32x32 FP8 GEMM (K % 128 == 0, optional add_inplace)
//    Exact compile-time N_TOK in 1..=8 (zero inner-loop branches, 2x fewer x loads, 2x FP16 ALU).
// ---------------------------------------------------------------------------
struct Fp8Gemm2rParams {
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

template <uint N_TOK>
kernel void dsv41_fp8_b32_gemm_2r_bf16_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant Fp8Gemm2rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = fp8_ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 w0 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            if (p.add_inplace != 0u) {
                y[di0] = bfloat(float(y[di0]) + s0);
                if (ok1) y[di0 + 1ul] = bfloat(float(y[di0 + 1ul]) + s1);
                if (ok2) y[di0 + 2ul] = bfloat(float(y[di0 + 2ul]) + s2);
                if (ok3) y[di0 + 3ul] = bfloat(float(y[di0 + 3ul]) + s3);
            } else {
                y[di0] = bfloat(s0);
                if (ok1) y[di0 + 1ul] = bfloat(s1);
                if (ok2) y[di0 + 2ul] = bfloat(s2);
                if (ok3) y[di0 + 3ul] = bfloat(s3);
            }
        }
    }
}

#define INST_FP8_2R(NT) \
    template [[host_name("dsv41_fp8_b32_gemm_2r_bf16_t" #NT)]] \
    kernel void dsv41_fp8_b32_gemm_2r_bf16_impl<NT>( \
        device const bfloat*, device const uchar*, device const uchar*, device bfloat*, \
        constant Fp8Gemm2rParams&, uint2, uint, uint);

INST_FP8_2R(1)
INST_FP8_2R(2)
INST_FP8_2R(3)
INST_FP8_2R(4)
INST_FP8_2R(5)
INST_FP8_2R(6)
INST_FP8_2R(7)
INST_FP8_2R(8)

// 1b. Fused 4-Row-Per-SG Half4-Dot FP8 GEMM + Interleaved Partial Forward RoPE (for `wq_b`)
struct Fp8Gemm2rRopeParams {
    uint n;
    uint k;
    uint s_stride;
    uint head_dim;
    uint rope_dim;
};

template <uint N_TOK>
kernel void dsv41_fp8_b32_gemm_2r_rope_bf16_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant Fp8Gemm2rRopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f; }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = fp8_ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 w0 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    uint ch0 = n0 % p.head_dim;
    uint ch2 = ch0 + 2u;
    uint rope_start = p.head_dim - p.rope_dim;
    bool do_rope0 = ok1 && (ch0 >= rope_start);
    bool do_rope2 = ok3 && (ch2 >= rope_start);
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (ch0 >= rope_start) ? ((ch0 - rope_start) >> 1u) : 0u;
    uint pair2 = (ch2 >= rope_start) ? ((ch2 - rope_start) >> 1u) : 0u;

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            ulong pos_base = ulong(pos_ids[t_base + i]) * ulong(half_rope);
            if (do_rope0) {
                ulong cs0 = pos_base + ulong(pair0);
                float c0 = cos_tbl[cs0], sn0 = sin_tbl[cs0];
                y[di0]       = bfloat(fma(s0, c0, -s1 * sn0));
                y[di0 + 1ul] = bfloat(fma(s0, sn0, s1 * c0));
            } else {
                y[di0] = bfloat(s0);
                if (ok1) y[di0 + 1ul] = bfloat(s1);
            }
            if (do_rope2) {
                ulong cs2 = pos_base + ulong(pair2);
                float c2 = cos_tbl[cs2], sn2 = sin_tbl[cs2];
                y[di0 + 2ul] = bfloat(fma(s2, c2, -s3 * sn2));
                y[di0 + 3ul] = bfloat(fma(s2, sn2, s3 * c2));
            } else {
                if (ok2) y[di0 + 2ul] = bfloat(s2);
                if (ok3) y[di0 + 3ul] = bfloat(s3);
            }
        }
    }
}

#define INST_FP8_2R_ROPE(NT) \
    template [[host_name("dsv41_fp8_b32_gemm_2r_rope_bf16_t" #NT)]] \
    kernel void dsv41_fp8_b32_gemm_2r_rope_bf16_impl<NT>( \
        device const bfloat*, device const uchar*, device const uchar*, device bfloat*, \
        device const float*, device const float*, device const uint*, \
        constant Fp8Gemm2rRopeParams&, uint2, uint, uint);

INST_FP8_2R_ROPE(1)
INST_FP8_2R_ROPE(2)
INST_FP8_2R_ROPE(3)
INST_FP8_2R_ROPE(4)
INST_FP8_2R_ROPE(5)
INST_FP8_2R_ROPE(6)
INST_FP8_2R_ROPE(7)
INST_FP8_2R_ROPE(8)

// ---------------------------------------------------------------------------
// 2. 4-Row-Per-SG Half4-Dot Grouped FP8 GEMM (`wo_a`, group_in % 128 == 0, o_rank % 4 == 0)
// ---------------------------------------------------------------------------
struct GroupedFp82rParams {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

template <uint N_TOK>
kernel void dsv41_grouped_fp8_2r_bf16_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedFp82rParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.z;
    if (g >= p.o_groups) return;
    uint t_base = tgid.y * N_TOK;
    uint local_n0 = tgid.x * 16u + sg * 4u;
    if (local_n0 >= p.o_rank) return;
    bool ok1 = (local_n0 + 1u) < p.o_rank;
    bool ok2 = (local_n0 + 2u) < p.o_rank;
    bool ok3 = (local_n0 + 3u) < p.o_rank;
    uint out_n0 = g * p.o_rank + local_n0;

    ulong k_u64 = ulong(p.group_in);
    ulong x_stride = ulong(p.o_groups) * k_u64;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    ulong x_base0 = ulong(t_base) * x_stride + ulong(g) * k_u64;
    ulong y_off0 = ulong(t_base) * y_stride + ulong(out_n0);
    ulong w_base0 = ulong(out_n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(out_n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.group_in >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = fp8_ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + x_stride * ulong(i)]));
        }
        half4 w0 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = fp8_decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + y_stride * ulong(i);
            y[di0] = bfloat(s0);
            if (ok1) y[di0 + 1ul] = bfloat(s1);
            if (ok2) y[di0 + 2ul] = bfloat(s2);
            if (ok3) y[di0 + 3ul] = bfloat(s3);
        }
    }
}

#define INST_GROUPED_FP8_2R(NT) \
    template [[host_name("dsv41_grouped_fp8_2r_bf16_t" #NT)]] \
    kernel void dsv41_grouped_fp8_2r_bf16_impl<NT>( \
        device const bfloat*, device const uchar*, device const uchar*, device bfloat*, \
        constant GroupedFp82rParams&, uint3, uint, uint);

INST_GROUPED_FP8_2R(1)
INST_GROUPED_FP8_2R(2)
INST_GROUPED_FP8_2R(3)
INST_GROUPED_FP8_2R(4)
INST_GROUPED_FP8_2R(5)
INST_GROUPED_FP8_2R(6)
INST_GROUPED_FP8_2R(7)
INST_GROUPED_FP8_2R(8)

// ---------------------------------------------------------------------------
// 3. 2-Row-Per-SG Half4-Dot Shared Expert FP8 Gate+Up+ClippedSwiGLU (K % 128 == 0)
// ---------------------------------------------------------------------------
struct Fp8GateUpLutParams {
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

template <uint N_TOK>
kernel void dsv41_fp8_gate_up_swiglu_lut_bf16_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Fp8GateUpLutParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * N_TOK;
    uint out_n0 = tgid.x * 8u + sg * 2u;
    if (out_n0 >= p.n) return;
    bool ok1 = (out_n0 + 1u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(out_n0);
    ulong w_base0 = ulong(out_n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong s_row_base = ulong(out_n0 >> 5u) * ulong(p.s_stride);
    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float g0[N_TOK], g1[N_TOK], u0[N_TOK], u1[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc1 = fp8_ue8m0_mul16_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
        float sc3 = fp8_ue8m0_mul16_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 fg0 = fp8_decode4_h_div16(*(device const uchar4*)(&w1[w_base0 + col64]));
        half4 fg1 = fp8_decode4_h_div16(*(device const uchar4*)(&w1[w_base1 + col64]));
        half4 fu0 = fp8_decode4_h_div16(*(device const uchar4*)(&w3[w_base0 + col64]));
        half4 fu1 = fp8_decode4_h_div16(*(device const uchar4*)(&w3[w_base1 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            g0[i] = fma(float(dot(xv[i], fg0)), sc1, g0[i]);
            g1[i] = fma(float(dot(xv[i], fg1)), sc1, g1[i]);
            u0[i] = fma(float(dot(xv[i], fu0)), sc3, u0[i]);
            u1[i] = fma(float(dot(xv[i], fu1)), sc3, u1[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float gs0 = simd_sum(g0[i]), us0 = simd_sum(u0[i]);
        float gs1 = simd_sum(g1[i]), us1 = simd_sum(u1[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            float gc0 = clamp(gs0, -p.limit, p.limit);
            float uc0 = clamp(us0, -p.limit, p.limit);
            y[di0] = bfloat((gc0 * fp8_sigmoid_f32(gc0)) * uc0);
            if (ok1) {
                float gc1 = clamp(gs1, -p.limit, p.limit);
                float uc1 = clamp(us1, -p.limit, p.limit);
                y[di0 + 1ul] = bfloat((gc1 * fp8_sigmoid_f32(gc1)) * uc1);
            }
        }
    }
}

#define INST_FP8_GATE_UP(NT) \
    template [[host_name("dsv41_fp8_gate_up_swiglu_lut_bf16_t" #NT)]] \
    kernel void dsv41_fp8_gate_up_swiglu_lut_bf16_impl<NT>( \
        device const bfloat*, device const uchar*, device const uchar*, \
        device const uchar*, device const uchar*, device bfloat*, \
        constant Fp8GateUpLutParams&, uint2, uint, uint);

INST_FP8_GATE_UP(1)
INST_FP8_GATE_UP(2)
INST_FP8_GATE_UP(3)
INST_FP8_GATE_UP(4)
INST_FP8_GATE_UP(5)
INST_FP8_GATE_UP(6)
INST_FP8_GATE_UP(7)
INST_FP8_GATE_UP(8)

// ---------------------------------------------------------------------------
// 4. 2-Row-Per-SG Rowwise INT8 LM Head GEMM (K % 128 == 0, exact N_TOK in 1..=8)
//    Reads 662 MB INT8 LM head ONCE for any T in 1..=8 with zero branch spills!
// ---------------------------------------------------------------------------
struct Int8RowwiseT8Params {
    uint n;
    uint k;
};

template <uint N_TOK>
kernel void dsv41_gemv_int8_rowwise_t8_f32_impl(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant Int8RowwiseT8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 8u + sg * 2u;
    uint n1 = n0 + 1u;
    bool ok0 = (n0 < p.n);
    bool ok1 = (n1 < p.n);
    if (!ok0) return;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong y_off1 = y_off0 + 1ul;
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    float sc0 = w_scale[n0];
    float sc1 = ok1 ? w_scale[n1] : 0.0f;
    uint elem_off = lane << 2u;

    float a[N_TOK];
    float b[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a[i] = 0.0f;
        b[i] = 0.0f;
    }

    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        float4 wa = float4(*(device const char4*)(w_q + w_base0 + col));
        float4 wb = float4(*(device const char4*)(w_q + w_base1 + col));
        ulong xo = x_base0 + col;
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            float4 xv = float4(*(device const bfloat4*)(x + xo + k_u64 * ulong(i)));
            a[i] += dot(xv, wa);
            b[i] += dot(xv, wb);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float sa = simd_sum(a[i]) * sc0;
        float sb = simd_sum(b[i]) * sc1;
        if (lane == 0u) {
            y_f32[y_off0 + n_u64 * ulong(i)] = sa;
            if (ok1) {
                y_f32[y_off1 + n_u64 * ulong(i)] = sb;
            }
        }
    }
}

#define INST_INT8_T8(NT) \
    template [[host_name("dsv41_gemv_int8_rowwise_t8_f32_t" #NT)]] \
    kernel void dsv41_gemv_int8_rowwise_t8_f32_impl<NT>( \
        device const bfloat*, device const char*, device const float*, device float*, \
        constant Int8RowwiseT8Params&, uint2, uint, uint);

INST_INT8_T8(1)
INST_INT8_T8(2)
INST_INT8_T8(3)
INST_INT8_T8(4)
INST_INT8_T8(5)
INST_INT8_T8(6)
INST_INT8_T8(7)
INST_INT8_T8(8)

// ---------------------------------------------------------------------------
// 5. Fused T=1 Rowwise INT8 GEMV + F32 Base Logits Add (DSpark Markov Head, K % 128 == 0)
//    Eliminates intermediate `markov_bias_f32` buffer write/read + 1 barrier per slot!
// ---------------------------------------------------------------------------
kernel void dsv41_gemv_int8_rowwise_add_base_f32(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const float* base_f32 [[buffer(3)]],
    device float* y_f32 [[buffer(4)]],
    constant Int8RowwiseT8Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    uint elem_off = lane << 2u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        half4 xv = half4(*(device const bfloat4*)(x + col));
        a0 += float(dot(xv, half4(*(device const char4*)(w_q + w_base0 + col))));
        a1 += float(dot(xv, half4(*(device const char4*)(w_q + w_base1 + col))));
        a2 += float(dot(xv, half4(*(device const char4*)(w_q + w_base2 + col))));
        a3 += float(dot(xv, half4(*(device const char4*)(w_q + w_base3 + col))));
    }

    float s0 = simd_sum(a0) * w_scale[n0];
    float s1 = simd_sum(a1) * (ok1 ? w_scale[n0 + 1u] : 0.0f);
    float s2 = simd_sum(a2) * (ok2 ? w_scale[n0 + 2u] : 0.0f);
    float s3 = simd_sum(a3) * (ok3 ? w_scale[n0 + 3u] : 0.0f);
    if (lane == 0u) {
        y_f32[n0] = base_f32[n0] + s0;
        if (ok1) y_f32[n0 + 1u] = base_f32[n0 + 1u] + s1;
        if (ok2) y_f32[n0 + 2u] = base_f32[n0 + 2u] + s2;
        if (ok3) y_f32[n0 + 3u] = base_f32[n0 + 3u] + s3;
    }
}

// ---------------------------------------------------------------------------
// 6. Specialized BF16 GEMM -> F32 * scale (MoE Router GEMM, K % 128 == 0, N_TOK in 1..=8)
// ---------------------------------------------------------------------------
struct Bf16GemmScaleFastParams {
    uint n;
    uint k;
    float scale;
};

template <uint N_TOK>
kernel void dsv41_bf16_gemm_f32_scale_fast_impl(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant Bf16GemmScaleFastParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * N_TOK;
    uint out_n = tgid.x * 4u + sg;
    if (out_n >= p.n) return;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);
    ulong w_base = ulong(out_n) * k_u64;
    uint elem_off = lane << 2u;

    float acc[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        acc[i] = 0.0f;
    }

    if (N_TOK == 1u && (p.k & 255u) == 0u) {
        float acc_a = 0.0f;
        uint e0 = lane << 3u;
        for (uint c = 0u; c < p.k; c += 256u) {
            ulong col = ulong(c + e0);
            float4 w0 = float4(*(device const bfloat4*)(w + w_base + col));
            float4 w1 = float4(*(device const bfloat4*)(w + w_base + col + 4ul));
            float4 x0 = float4(*(device const bfloat4*)(x + x_base0 + col));
            float4 x1 = float4(*(device const bfloat4*)(x + x_base0 + col + 4ul));
            acc_a += dot(x0, w0) + dot(x1, w1);
        }
        float s = simd_sum(acc_a) * p.scale;
        if (lane == 0u) {
            y_f32[y_off] = s;
        }
        return;
    }

    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        float4 wv = float4(*(device const bfloat4*)(w + w_base + col));
        ulong xo = x_base0 + col;
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            float4 xv = float4(*(device const bfloat4*)(x + xo + k_u64 * ulong(i)));
            acc[i] += dot(xv, wv);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s = simd_sum(acc[i]) * p.scale;
        if (lane == 0u) {
            y_f32[y_off + n_u64 * ulong(i)] = s;
        }
    }
}

#define INST_BF16_SCALE(NT) \
    template [[host_name("dsv41_bf16_gemm_f32_scale_fast_t" #NT)]] \
    kernel void dsv41_bf16_gemm_f32_scale_fast_impl<NT>( \
        device const bfloat*, device const bfloat*, device float*, \
        constant Bf16GemmScaleFastParams&, uint2, uint, uint);

INST_BF16_SCALE(1)
INST_BF16_SCALE(2)
INST_BF16_SCALE(3)
INST_BF16_SCALE(4)
INST_BF16_SCALE(5)
INST_BF16_SCALE(6)
INST_BF16_SCALE(7)
INST_BF16_SCALE(8)

// ---------------------------------------------------------------------------
// 6. Metal 4 Neural Accelerator FP8-B32-UE8M0 Prefill GEMMs (M >= 24, K % 64 == 0)
//    Double-buffered bfloat s_w preserves full UE8M0 exponent range (1e-38..3e38)
//    and saturates M5 Max Neural Accelerators (~35-47 TFLOPS, 5x-7x vs scalar t8).
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400
struct Fp8GemmM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

template <uint BM, uint BN, uint BK>
kernel void dsv41_fp8_b32_gemm_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant Fp8GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup bfloat s_w_all[2 * BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(BK, BN));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all + BN * BK, dextents<int, 2>(BK, BN));
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = fp8_ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(w_row_g) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[wv.x]),
                    float(FP8_E4M3_H256[wv.y]),
                    float(FP8_E4M3_H256[wv.z]),
                    float(FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                ulong di = ulong(gm) * nu + ulong(gn);
                float v = c_coop[i];
                y[di] = (p.add_inplace != 0u) ? bfloat(float(y[di]) + v) : bfloat(v);
            }
        }
    }
}

template [[host_name("dsv41_fp8_b32_gemm_m4_64x32x64")]]
kernel void dsv41_fp8_b32_gemm_m4_impl<64u, 32u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant Fp8GemmM4Params&, uint2, uint);
template [[host_name("dsv41_fp8_b32_gemm_m4_128x64x64")]]
kernel void dsv41_fp8_b32_gemm_m4_impl<128u, 64u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant Fp8GemmM4Params&, uint2, uint);

struct Fp8GemmM4RopeParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint head_dim;
    uint rope_dim;
};

kernel void dsv41_fp8_b32_gemm_m4_64x32x64_rope(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant Fp8GemmM4RopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup bfloat s_w_all[2 * BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(BK, BN));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all + BN * BK, dextents<int, 2>(BK, BN));
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    uint w_row_l = tid >> 2u;
    uint w_col_l = (tid & 3u) * 16u;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = fp8_ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(w_row_g) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[wv.x]),
                    float(FP8_E4M3_H256[wv.y]),
                    float(FP8_E4M3_H256[wv.z]),
                    float(FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong nu = ulong(p.n);
    uint ch0 = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    if (p.rope_dim > 0u && ch0 + BN > rope_start) {
        // Reuse 8 KiB `s_w_all` (== 64 * 32 floats) to rotate adjacent tail (2j, 2j+1) pairs cleanly.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_c = (threadgroup float*)s_w_all;
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_c, dextents<int, 2>(int(BN), int(BM)));
        c_coop.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_rope = p.rope_dim >> 1u;
        uint pairs_per_row = BN >> 1u; // 16
        uint m_lim = min(BM, p.m - m0);
        for (uint pidx = tid; pidx < m_lim * pairs_per_row; pidx += 128u) {
            uint lm = pidx >> 4u;
            uint lp = pidx & 15u;
            uint gn = n0 + lp * 2u;
            if (gn < p.n) {
                float a = s_c[lm * BN + lp * 2u];
                float b = s_c[lm * BN + lp * 2u + 1u];
                uint ch = ch0 + lp * 2u;
                if (ch >= rope_start && gn + 1u < p.n) {
                    ulong cs_idx = ulong(pos_ids[m0 + lm]) * ulong(half_rope) + ulong((ch - rope_start) >> 1u);
                    float c = cos_tbl[cs_idx];
                    float s = sin_tbl[cs_idx];
                    float ra = fma(a, c, -b * s);
                    float rb = fma(a, s,  b * c);
                    a = ra; b = rb;
                }
                ulong di = ulong(m0 + lm) * nu + ulong(gn);
                y[di] = bfloat(a);
                if (gn + 1u < p.n) y[di + 1ul] = bfloat(b);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                uint gm = m0 + uint(idx[1]);
                uint gn = n0 + uint(idx[0]);
                if (gm < p.m && gn < p.n) {
                    y[ulong(gm) * nu + ulong(gn)] = bfloat(c_coop[i]);
                }
            }
        }
    }
}

struct GroupedFp8M4Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

template <uint BM, uint BN, uint BK>
kernel void dsv41_grouped_fp8_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedFp8M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint g = tgid.z;
    uint m0 = tgid.y * BM;
    uint local_n0 = tgid.x * BN;
    if (g >= p.o_groups || m0 >= p.m || local_n0 >= p.o_rank) return;

    threadgroup bfloat s_w_all[2 * BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    uint x_stride = p.o_groups * p.group_in;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(x_stride),
        dextents<int, 2>(int(x_stride), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(BK, BN));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w_all + BN * BK, dextents<int, 2>(BK, BN));
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint local_row = local_n0 + w_row_l;
    uint out_row = g * p.o_rank + local_row;
    ulong ku = ulong(p.group_in);
    ulong s_row = ulong(out_row >> 5u) * ulong(p.s_stride);
    uint g_x_off = g * p.group_in;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.group_in; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (local_row < p.o_rank && k_col < p.group_in) {
            float sf = fp8_ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(out_row) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[wv.x]),
                    float(FP8_E4M3_H256[wv.y]),
                    float(FP8_E4M3_H256[wv.z]),
                    float(FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(g_x_off + k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    uint g_y_off = g * p.o_rank;
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint ln = local_n0 + uint(idx[0]);
            if (gm < p.m && ln < p.o_rank) {
                y[ulong(gm) * y_stride + ulong(g_y_off + ln)] = bfloat(c_coop[i]);
            }
        }
    }
}

template [[host_name("dsv41_grouped_fp8_m4_64x32x64")]]
kernel void dsv41_grouped_fp8_m4_impl<64u, 32u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GroupedFp8M4Params&, uint3, uint);
template [[host_name("dsv41_grouped_fp8_m4_128x64x64")]]
kernel void dsv41_grouped_fp8_m4_impl<128u, 64u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GroupedFp8M4Params&, uint3, uint);

struct Fp8GateUpM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

template <uint BM, uint BN, uint BK>
kernel void dsv41_fp8_gate_up_swiglu_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Fp8GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup bfloat s_wg[BN * BK];
    threadgroup bfloat s_wu[BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tBg = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wg, dextents<int, 2>(BK, BN));
    auto tBu = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wu, dextents<int, 2>(BK, BN));
    auto cg = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBg), float>();
    auto cu = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* dg4 = (threadgroup bfloat4*)(&s_wg[w_row_l * BK + w_col_l]);
        threadgroup bfloat4* du4 = (threadgroup bfloat4*)(&s_wu[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            ulong s_idx = s_row + ulong(k_col >> 5u);
            float sf1 = fp8_ue8m0_f32(s1[s_idx]);
            float sf3 = fp8_ue8m0_f32(s3[s_idx]);
            ulong w_off = ulong(w_row_g) * ku + ulong(k_col);
            device const uchar4* g4 = (device const uchar4*)(w1 + w_off);
            device const uchar4* u4 = (device const uchar4*)(w3 + w_off);
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 gv = g4[j];
                uchar4 uv = u4[j];
                dg4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[gv.x]),
                    float(FP8_E4M3_H256[gv.y]),
                    float(FP8_E4M3_H256[gv.z]),
                    float(FP8_E4M3_H256[gv.w])
                ) * sf1);
                du4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[uv.x]),
                    float(FP8_E4M3_H256[uv.y]),
                    float(FP8_E4M3_H256[uv.z]),
                    float(FP8_E4M3_H256[uv.w])
                ) * sf3);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                dg4[j] = bfloat4(0.0bf);
                du4[j] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        op.run(tA, tBg, cg);
        op.run(tA, tBu, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) {
            auto idx = cg.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                float gc = clamp(cg[i], -p.limit, p.limit);
                float uc = clamp(cu[i], -p.limit, p.limit);
                y[ulong(gm) * nu + ulong(gn)] = bfloat((gc * fp8_sigmoid_f32(gc)) * uc);
            }
        }
    }
}

template [[host_name("dsv41_fp8_gate_up_swiglu_m4_64x32x64")]]
kernel void dsv41_fp8_gate_up_swiglu_m4_impl<64u, 32u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device bfloat*,
    constant Fp8GateUpM4Params&, uint2, uint);
template [[host_name("dsv41_fp8_gate_up_swiglu_m4_128x64x64")]]
kernel void dsv41_fp8_gate_up_swiglu_m4_impl<128u, 64u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device bfloat*,
    constant Fp8GateUpM4Params&, uint2, uint);

// 7. Metal 4 Neural Accelerator INT8 Rowwise LM Head (BM=64, BN=32, BK=64, half s_w_all)
struct Int8RowwiseM4Params {
    uint m;
    uint n;
    uint k;
};

kernel void dsv41_gemm_int8_rowwise_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant Int8RowwiseM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup half s_w_all[2 * 32 * 64];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(64, 32));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all + 32 * 64, dextents<int, 2>(64, 32));
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    uint row_in_iter = tid >> 4u;
    uint col4 = (tid & 15u) * 4u;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        threadgroup half* sw = s_w_all + buf * (32u * 64u);
        #pragma unroll
        for (uint r0 = 0u; r0 < 32u; r0 += 8u) {
            uint r = r0 + row_in_iter;
            uint gn = n0 + r;
            threadgroup half4* dst = (threadgroup half4*)(&sw[r * 64u + col4]);
            *dst = (gn < p.n)
                ? half4(*(device const char4*)(w_q + ulong(gn) * ulong(p.k) + ulong(k0 + col4)))
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tW0, cc);
        else           op.run(tA, tW1, cc);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * w_scale[gn];
            }
        }
    }
}

// 8. Metal 4 Direct-Device BF16 GEMM -> F32 * scale (Router / Indexer, ZERO TG memory!)
struct Bf16GemmScaleM4Params {
    uint m;
    uint n;
    uint k;
    float scale;
};

kernel void dsv41_bf16_gemm_f32_scale_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant Bf16GemmScaleM4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(32u, p.n - n0)))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * p.scale;
            }
        }
    }
}

// 9. Metal 4 Split-K Direct-Device BF16 mHC Projection + Row Sum-Squares
//    Reads `h` ONCE instead of 25x (cuts 80x mhc_proj at T=512 from 43.1 ms -> ~3.5 ms!).
struct MhcProjM4Params {
    uint m;
    uint mix_hc;
    uint hc_dim;
    uint k_split;
};

kernel void dsv41_mhc_proj_m4_64x32x64(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* fn_w [[buffer(1)]],
    device float* mixes_out [[buffer(2)]],
    constant MhcProjM4Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    uint split = tgid.z;
    if (m0 >= p.m || n0 >= p.mix_hc || split >= p.k_split) return;

    uint chunk_k = p.hc_dim / p.k_split;
    uint k_start = split * chunk_k;
    uint k_end = k_start + chunk_k;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(h) + ulong(m0) * ulong(p.hc_dim),
        dextents<int, 2>(int(p.hc_dim), int(min(64u, p.m - m0)))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(fn_w) + ulong(n0) * ulong(p.hc_dim),
        dextents<int, 2>(int(p.hc_dim), int(min(32u, p.mix_hc - n0)))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }

    ulong out_stride = ulong(p.mix_hc + 1u);
    ulong ks64 = ulong(p.k_split);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.mix_hc) {
                mixes_out[(ulong(gm) * out_stride + ulong(gn)) * ks64 + ulong(split)] = cc[i];
            }
        }
    }
}

kernel void dsv41_mhc_row_sumsq_bf16(
    device const bfloat* h [[buffer(0)]],
    device float* mixes_out [[buffer(1)]],
    constant MhcProjM4Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    uint tok = tgid.x;
    uint split = tgid.y;
    if (tok >= p.m || split >= p.k_split) return;
    uint chunk_k = p.hc_dim / p.k_split;
    uint k_start = split * chunk_k;
    uint k_end = k_start + chunk_k;
    ulong row_base = ulong(tok) * ulong(p.hc_dim);
    float acc = 0.0f;
    uint elem_off = tid << 2u;
    for (uint c = k_start; c < k_end; c += 1024u) {
        if (c + elem_off < k_end) {
            float4 v = float4(*(device const bfloat4*)(h + row_base + ulong(c + elem_off)));
            acc += dot(v, v);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) s_red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        ulong out_stride = ulong(p.mix_hc + 1u);
        ulong ks64 = ulong(p.k_split);
        mixes_out[(ulong(tok) * out_stride + ulong(p.mix_hc)) * ks64 + ulong(split)] = tot;
    }
}
#endif
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GemmM4Params {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    add_inplace: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedFp8M4Params {
    m: u32,
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GateUpM4Params {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    limit: f32,
}

/// Minimum token batch size at which Metal 4 Neural Accelerator FP8 GEMMs replace scalar `t8`.
const FP8_M4_MIN_M: usize = 12;

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8Gemm2rParams {
    n: u32,
    k: u32,
    s_stride: u32,
    add_inplace: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8Gemm2rRopeParams {
    n: u32,
    k: u32,
    s_stride: u32,
    head_dim: u32,
    rope_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GemmM4RopeParams {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    head_dim: u32,
    rope_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedFp82rParams {
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GateUpLutParams {
    n: u32,
    k: u32,
    s_stride: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Int8RowwiseM4Params {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16GemmScaleM4Params {
    m: u32,
    n: u32,
    k: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcProjM4Params {
    m: u32,
    mix_hc: u32,
    hc_dim: u32,
    k_split: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Int8RowwiseT8Params {
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16GemmScaleFastParams {
    n: u32,
    k: u32,
    scale: f32,
}

fn build_t1_to_t8(dev: &MetalDevice, lib: &MetalLibrary, base: &str) -> Result<[MetalPipeline; 8]> {
    Ok([
        dev.create_pipeline(lib, &format!("{base}_t1"))?,
        dev.create_pipeline(lib, &format!("{base}_t2"))?,
        dev.create_pipeline(lib, &format!("{base}_t3"))?,
        dev.create_pipeline(lib, &format!("{base}_t4"))?,
        dev.create_pipeline(lib, &format!("{base}_t5"))?,
        dev.create_pipeline(lib, &format!("{base}_t6"))?,
        dev.create_pipeline(lib, &format!("{base}_t7"))?,
        dev.create_pipeline(lib, &format!("{base}_t8"))?,
    ])
}

pub(super) struct Dsv41MetalFp8Fast {
    _lib: MetalLibrary,
    gemm_2r_bf16: [MetalPipeline; 8],
    gemm_2r_rope_bf16: [MetalPipeline; 8],
    grouped_2r_bf16: [MetalPipeline; 8],
    gate_up_swiglu_lut_bf16: [MetalPipeline; 8],
    gemm_m4_64x32: Option<MetalPipeline>,
    gemm_m4_64x32_rope: Option<MetalPipeline>,
    gemm_m4_128x64: Option<MetalPipeline>,
    grouped_m4_64x32: Option<MetalPipeline>,
    grouped_m4_128x64: Option<MetalPipeline>,
    gate_up_m4_64x32: Option<MetalPipeline>,
    gate_up_m4_128x64: Option<MetalPipeline>,
    gemv_int8_rowwise_t8_f32: [MetalPipeline; 8],
    gemm_int8_rowwise_m4_64x32: Option<MetalPipeline>,
    gemv_int8_rowwise_add_base_f32: MetalPipeline,
    bf16_gemm_f32_scale_fast: [MetalPipeline; 8],
    bf16_gemm_f32_scale_m4_64x32: Option<MetalPipeline>,
    mhc_proj_m4_64x32: Option<MetalPipeline>,
    mhc_row_sumsq_bf16: Option<MetalPipeline>,
}

impl Dsv41MetalFp8Fast {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(FP8_FAST_MSL)
            .context("compiling DeepSeek-V4.1 fast FP8 Metal kernels")?;
        let is_m4 = lib.is_metal4();
        let opt_m4 = |name: &str| -> Result<Option<MetalPipeline>> {
            if is_m4 {
                Ok(Some(dev.create_pipeline(&lib, name)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gemm_2r_bf16: build_t1_to_t8(dev, &lib, "dsv41_fp8_b32_gemm_2r_bf16")?,
            gemm_2r_rope_bf16: build_t1_to_t8(dev, &lib, "dsv41_fp8_b32_gemm_2r_rope_bf16")?,
            grouped_2r_bf16: build_t1_to_t8(dev, &lib, "dsv41_grouped_fp8_2r_bf16")?,
            gate_up_swiglu_lut_bf16: build_t1_to_t8(
                dev,
                &lib,
                "dsv41_fp8_gate_up_swiglu_lut_bf16",
            )?,
            gemm_m4_64x32: opt_m4("dsv41_fp8_b32_gemm_m4_64x32x64")?,
            gemm_m4_64x32_rope: opt_m4("dsv41_fp8_b32_gemm_m4_64x32x64_rope")?,
            gemm_m4_128x64: opt_m4("dsv41_fp8_b32_gemm_m4_128x64x64")?,
            grouped_m4_64x32: opt_m4("dsv41_grouped_fp8_m4_64x32x64")?,
            grouped_m4_128x64: opt_m4("dsv41_grouped_fp8_m4_128x64x64")?,
            gate_up_m4_64x32: opt_m4("dsv41_fp8_gate_up_swiglu_m4_64x32x64")?,
            gate_up_m4_128x64: opt_m4("dsv41_fp8_gate_up_swiglu_m4_128x64x64")?,
            gemv_int8_rowwise_t8_f32: build_t1_to_t8(dev, &lib, "dsv41_gemv_int8_rowwise_t8_f32")?,
            gemm_int8_rowwise_m4_64x32: opt_m4("dsv41_gemm_int8_rowwise_m4_64x32x64")?,
            gemv_int8_rowwise_add_base_f32: dev
                .create_pipeline(&lib, "dsv41_gemv_int8_rowwise_add_base_f32")?,
            bf16_gemm_f32_scale_fast: build_t1_to_t8(dev, &lib, "dsv41_bf16_gemm_f32_scale_fast")?,
            bf16_gemm_f32_scale_m4_64x32: opt_m4("dsv41_bf16_gemm_f32_scale_m4_64x32x64")?,
            mhc_proj_m4_64x32: opt_m4("dsv41_mhc_proj_m4_64x32x64")?,
            mhc_row_sumsq_bf16: opt_m4("dsv41_mhc_row_sumsq_bf16")?,
            _lib: lib,
        })
    }

    pub(super) const fn has_mhc_proj_m4(&self) -> bool {
        self.mhc_proj_m4_64x32.is_some() && self.mhc_row_sumsq_bf16.is_some()
    }

    /// Fused `wq_b` FP8 GEMM + interleaved partial forward `RoPE` (`m < 192` uses fused `t1..t8`
    /// or Metal 4 `64x32x64_rope`, returning `true`; `m >= 192` returns `false` so caller uses
    /// `128x64` M4 + standalone `rope_q`).
    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused FP8 GEMM + partial RoPE ABI"
    )]
    pub(super) fn try_gemm_2r_bf16_rope(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        head_dim: usize,
        rope_dim: usize,
    ) -> bool {
        if m == 0
            || n == 0
            || m >= 192
            || !head_dim.is_multiple_of(32)
            || !rope_dim.is_multiple_of(2)
        {
            return false;
        }
        if ((m >= FP8_M4_MIN_M && n >= 4096) || m >= 48)
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.gemm_m4_64x32_rope
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, scale, y, cos_tbl, sin_tbl, pos_ids],
                Some(&Fp8GemmM4RopeParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    s_stride: s_stride as u32,
                    head_dim: head_dim as u32,
                    rope_dim: rope_dim as u32,
                }),
            );
            return true;
        }
        if !k.is_multiple_of(128) {
            return false;
        }
        let mut t = 0usize;
        while t < m {
            let chunk = (m - t).min(8);
            let n_tiles = if chunk == 8 { (m - t) / 8 } else { 1 };
            let rows = n_tiles * chunk;
            let x_off = x.1 + (t * k * size_of::<u16>()) as u64;
            let y_off = y.1 + (t * n * size_of::<u16>()) as u64;
            let p_off = pos_ids.1 + (t * size_of::<u32>()) as u64;
            cmd.dispatch(
                &self.gemm_2r_rope_bf16[chunk - 1],
                ((n as u32).div_ceil(16), n_tiles as u32, 1),
                (128, 1, 1),
                &[
                    (x.0, x_off),
                    w,
                    scale,
                    (y.0, y_off),
                    cos_tbl,
                    sin_tbl,
                    (pos_ids.0, p_off),
                ],
                Some(&Fp8Gemm2rRopeParams {
                    n: n as u32,
                    k: k as u32,
                    s_stride: s_stride as u32,
                    head_dim: head_dim as u32,
                    rope_dim: rope_dim as u32,
                }),
            );
            t += rows;
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "2-row-per-SG FP8 GEMM params"
    )]
    pub(super) fn gemm_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        add_inplace: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if ((m >= FP8_M4_MIN_M && n >= 4096) || m >= 48) && k.is_multiple_of(64) {
            let m4_cfg = if m >= 192 {
                self.gemm_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.gemm_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
                    (128, 1, 1),
                    &[x, w, scale, y],
                    Some(&Fp8GemmM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        s_stride: s_stride as u32,
                        add_inplace: u32::from(add_inplace),
                    }),
                );
                return;
            }
        }
        let params = Fp8Gemm2rParams {
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            add_inplace: u32::from(add_inplace),
        };
        let gx = (n as u32).div_ceil(16);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gemm_2r_bf16[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w, scale, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gemm_2r_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w, scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "2-row-per-SG grouped FP8 params")]
    pub(super) fn grouped_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        s_stride: usize,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        if m >= FP8_M4_MIN_M && group_in.is_multiple_of(64) {
            let m4_cfg = if m >= 192 {
                self.grouped_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.grouped_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    (
                        (o_rank as u32).div_ceil(bn),
                        (m as u32).div_ceil(bm),
                        o_groups as u32,
                    ),
                    (128, 1, 1),
                    &[x, w, scale, y],
                    Some(&GroupedFp8M4Params {
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        s_stride: s_stride as u32,
                    }),
                );
                return;
            }
        }
        let params = GroupedFp82rParams {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            s_stride: s_stride as u32,
        };
        let gx = (o_rank as u32).div_ceil(16);
        let gz = o_groups as u32;
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.grouped_2r_bf16[7],
                (gx, full_tiles as u32, gz),
                (128, 1, 1),
                &[x, w, scale, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (
                x.0,
                x.1 + (row_off * o_groups * group_in * size_of::<u16>()) as u64,
            );
            let y_rem = (
                y.0,
                y.1 + (row_off * o_groups * o_rank * size_of::<u16>()) as u64,
            );
            cmd.dispatch(
                &self.grouped_2r_bf16[rem - 1],
                (gx, 1, gz),
                (128, 1, 1),
                &[x_rem, w, scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "LUT FP8 gate+up+swiglu params"
    )]
    pub(super) fn gate_up_swiglu_lut_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w1: (&MetalBuffer, u64),
        s1: (&MetalBuffer, u64),
        w3: (&MetalBuffer, u64),
        s3: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        limit: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        if m >= 24 && k.is_multiple_of(64) {
            let m4_cfg = if m >= 192 {
                self.gate_up_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                self.gate_up_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            };
            if let Some((pso, bm, bn)) = m4_cfg {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
                    (128, 1, 1),
                    &[x, w1, s1, w3, s3, y],
                    Some(&Fp8GateUpM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        s_stride: s_stride as u32,
                        limit: eff_limit,
                    }),
                );
                return;
            }
        }
        let params = Fp8GateUpLutParams {
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            limit: eff_limit,
        };
        let gx = (n as u32).div_ceil(8);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gate_up_swiglu_lut_bf16[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w1, s1, w3, s3, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gate_up_swiglu_lut_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w1, s1, w3, s3, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "T_TILE=8 rowwise INT8 GEMM params"
    )]
    pub(super) fn gemv_int8_rowwise_t8_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w_q: (&MetalBuffer, u64),
        w_scale: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= FP8_M4_MIN_M
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.gemm_int8_rowwise_m4_64x32
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w_q, w_scale, y_f32],
                Some(&Int8RowwiseM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                }),
            );
            return;
        }
        let params = Int8RowwiseT8Params {
            n: n as u32,
            k: k as u32,
        };
        let gx = (n as u32).div_ceil(8);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.gemv_int8_rowwise_t8_f32[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w_q, w_scale, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.gemv_int8_rowwise_t8_f32[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w_q, w_scale, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "fused markov GEMV+add params")]
    pub(super) fn gemv_int8_rowwise_add_base_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w_q: (&MetalBuffer, u64),
        w_scale: (&MetalBuffer, u64),
        base_f32: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        n: usize,
        k: usize,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.gemv_int8_rowwise_add_base_f32,
            ((n as u32).div_ceil(16), 1, 1),
            (128, 1, 1),
            &[x, w_q, w_scale, base_f32, y_f32],
            Some(&Int8RowwiseT8Params {
                n: n as u32,
                k: k as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "specialized BF16 router GEMM params"
    )]
    pub(super) fn bf16_gemm_f32_scale_fast(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        scale: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 64
            && k.is_multiple_of(64)
            && let Some(ref pso) = self.bf16_gemm_f32_scale_m4_64x32
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, y_f32],
                Some(&Bf16GemmScaleM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    scale,
                }),
            );
            return;
        }
        let params = Bf16GemmScaleFastParams {
            n: n as u32,
            k: k as u32,
            scale,
        };
        let gx = (n as u32).div_ceil(4);
        let full_tiles = m / 8;
        let rem = m % 8;
        if full_tiles > 0 {
            cmd.dispatch(
                &self.bf16_gemm_f32_scale_fast[7],
                (gx, full_tiles as u32, 1),
                (128, 1, 1),
                &[x, w, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full_tiles * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.bf16_gemm_f32_scale_fast[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "Metal 4 Split-K mHC proj+rms")]
    pub(super) fn mhc_proj_rms_m4_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h: (&MetalBuffer, u64),
        fn_w: (&MetalBuffer, u64),
        mixes_and_rms_out: (&MetalBuffer, u64),
        m: usize,
        mix_hc: usize,
        hc_dim: usize,
    ) {
        if m == 0 {
            return;
        }
        let k_split: u32 = if hc_dim >= 4096 { 4 } else { 1 };
        let params = MhcProjM4Params {
            m: m as u32,
            mix_hc: mix_hc as u32,
            hc_dim: hc_dim as u32,
            k_split,
        };
        if let (Some(pso_proj), Some(pso_ss)) = (
            self.mhc_proj_m4_64x32.as_ref(),
            self.mhc_row_sumsq_bf16.as_ref(),
        ) {
            cmd.dispatch(
                pso_proj,
                (
                    (mix_hc as u32).div_ceil(32),
                    (m as u32).div_ceil(64),
                    k_split,
                ),
                (128, 1, 1),
                &[h, fn_w, mixes_and_rms_out],
                Some(&params),
            );
            cmd.dispatch(
                pso_ss,
                (m as u32, k_split, 1),
                (256, 1, 1),
                &[h, mixes_and_rms_out],
                Some(&params),
            );
        }
    }
}
