//! High-throughput Apple Silicon Metal FP8 (E4M3 + block-32x32 UE8M0) 2-row-per-SG and
//! constant-LUT GEMM kernels for DeepSeek-V4.1 (`wq_b`, grouped `wo_a`, `shared_w13`, `shared_w2`).
//!
//! Key wins over 4-way K-split / scalar-ALU FP8 kernels:
//! - 512-byte `constant half FP8_E4M3_H256[256]` LUT replaces 10-op ALU E4M3 decoding per byte.
//! - 2 consecutive output rows per simdgroup (8 rows/TG) share the same 32-row UE8M0 scale block
//!   and reuse `x` loads 2x across both rows with ZERO K-split warp imbalance (critical for
//!   `wq_b` `K=1280` where `n_blk_k=40` leaves 2 of 4 warps 33% idle under `step=16` K-split!),
//!   ZERO threadgroup memory, and ZERO `threadgroup_barrier`s.

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const FP8_FAST_MSL: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup>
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
// 1. 2-Row-Per-SG Block-32x32 FP8 GEMM (for M >= 2, K % 128 == 0; also optional add_y)
//    Grid = (ceil(N / 8), ceil(M / 8), 1), TG = (128, 1, 1).
//    Both rows (out_n0, out_n0 + 1) share 1 UE8M0 scale load and 1 x load per token!
// ---------------------------------------------------------------------------
struct Fp8Gemm2rParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

#define EMIT_ROW_STORE(acc_v, y_idx, ok_flag) \
    { \
        float _s = simd_sum(acc_v); \
        if ((ok_flag) && lane == 0u) { \
            ulong _di = (y_idx); \
            y[_di] = (p.add_inplace != 0u) ? bfloat(float(y[_di]) + _s) : bfloat(_s); \
        } \
    }

kernel void dsv41_fp8_b32_gemm_2r_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant Fp8Gemm2rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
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
    ulong s_row_base = ulong(n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 5u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc = fp8_ue8m0_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            uchar4 wa = *(device const uchar4*)(&w[w_base0 + col64]);
            uchar4 wb = *(device const uchar4*)(&w[w_base1 + col64]);
            float4 fwa = fp8_decode4_sc(wa, sc);
            float4 fwb = fp8_decode4_sc(wb, sc);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo]));
            a0 += dot(x0, fwa); b0 += dot(x0, fwb);
            float4 x1 = float4(*(device const bfloat4*)(&x[xo + k_u64]));
            a1 += dot(x1, fwa); b1 += dot(x1, fwb);
            float4 x2 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 2ul]));
            a2 += dot(x2, fwa); b2 += dot(x2, fwb);
            float4 x3 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 3ul]));
            a3 += dot(x3, fwa); b3 += dot(x3, fwb);
            float4 x4 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 4ul]));
            a4 += dot(x4, fwa); b4 += dot(x4, fwb);
        }
        EMIT_ROW_STORE(a0, y_off0, ok0);
        EMIT_ROW_STORE(a1, y_off0 + n_u64, ok0);
        EMIT_ROW_STORE(a2, y_off0 + n_u64 * 2ul, ok0);
        EMIT_ROW_STORE(a3, y_off0 + n_u64 * 3ul, ok0);
        EMIT_ROW_STORE(a4, y_off0 + n_u64 * 4ul, ok0);
        EMIT_ROW_STORE(b0, y_off1, ok1);
        EMIT_ROW_STORE(b1, y_off1 + n_u64, ok1);
        EMIT_ROW_STORE(b2, y_off1 + n_u64 * 2ul, ok1);
        EMIT_ROW_STORE(b3, y_off1 + n_u64 * 3ul, ok1);
        EMIT_ROW_STORE(b4, y_off1 + n_u64 * 4ul, ok1);
    } else if (n_tok == 8u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc = fp8_ue8m0_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fwa = fp8_decode4_sc(*(device const uchar4*)(&w[w_base0 + col64]), sc);
            float4 fwb = fp8_decode4_sc(*(device const uchar4*)(&w[w_base1 + col64]), sc);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); a0 += dot(x0, fwa); b0 += dot(x0, fwb);
            float4 x1 = float4(*(device const bfloat4*)(&x[xo + k_u64])); a1 += dot(x1, fwa); b1 += dot(x1, fwb);
            float4 x2 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 2ul])); a2 += dot(x2, fwa); b2 += dot(x2, fwb);
            float4 x3 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 3ul])); a3 += dot(x3, fwa); b3 += dot(x3, fwb);
            float4 x4 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 4ul])); a4 += dot(x4, fwa); b4 += dot(x4, fwb);
            float4 x5 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 5ul])); a5 += dot(x5, fwa); b5 += dot(x5, fwb);
            float4 x6 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 6ul])); a6 += dot(x6, fwa); b6 += dot(x6, fwb);
            float4 x7 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 7ul])); a7 += dot(x7, fwa); b7 += dot(x7, fwb);
        }
        EMIT_ROW_STORE(a0, y_off0, ok0); EMIT_ROW_STORE(b0, y_off1, ok1);
        EMIT_ROW_STORE(a1, y_off0 + n_u64, ok0); EMIT_ROW_STORE(b1, y_off1 + n_u64, ok1);
        EMIT_ROW_STORE(a2, y_off0 + n_u64 * 2ul, ok0); EMIT_ROW_STORE(b2, y_off1 + n_u64 * 2ul, ok1);
        EMIT_ROW_STORE(a3, y_off0 + n_u64 * 3ul, ok0); EMIT_ROW_STORE(b3, y_off1 + n_u64 * 3ul, ok1);
        EMIT_ROW_STORE(a4, y_off0 + n_u64 * 4ul, ok0); EMIT_ROW_STORE(b4, y_off1 + n_u64 * 4ul, ok1);
        EMIT_ROW_STORE(a5, y_off0 + n_u64 * 5ul, ok0); EMIT_ROW_STORE(b5, y_off1 + n_u64 * 5ul, ok1);
        EMIT_ROW_STORE(a6, y_off0 + n_u64 * 6ul, ok0); EMIT_ROW_STORE(b6, y_off1 + n_u64 * 6ul, ok1);
        EMIT_ROW_STORE(a7, y_off0 + n_u64 * 7ul, ok0); EMIT_ROW_STORE(b7, y_off1 + n_u64 * 7ul, ok1);
    } else {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc = fp8_ue8m0_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fwa = fp8_decode4_sc(*(device const uchar4*)(&w[w_base0 + col64]), sc);
            float4 fwb = fp8_decode4_sc(*(device const uchar4*)(&w[w_base1 + col64]), sc);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); a0 += dot(x0, fwa); b0 += dot(x0, fwb);
            if (n_tok >= 2u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64])); a1 += dot(xv, fwa); b1 += dot(xv, fwb); }
            if (n_tok >= 3u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 2ul])); a2 += dot(xv, fwa); b2 += dot(xv, fwb); }
            if (n_tok >= 4u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 3ul])); a3 += dot(xv, fwa); b3 += dot(xv, fwb); }
            if (n_tok >= 5u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 4ul])); a4 += dot(xv, fwa); b4 += dot(xv, fwb); }
            if (n_tok >= 6u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 5ul])); a5 += dot(xv, fwa); b5 += dot(xv, fwb); }
            if (n_tok >= 7u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 6ul])); a6 += dot(xv, fwa); b6 += dot(xv, fwb); }
        }
        EMIT_ROW_STORE(a0, y_off0, ok0); EMIT_ROW_STORE(b0, y_off1, ok1);
        if (n_tok >= 2u) { EMIT_ROW_STORE(a1, y_off0 + n_u64, ok0); EMIT_ROW_STORE(b1, y_off1 + n_u64, ok1); }
        if (n_tok >= 3u) { EMIT_ROW_STORE(a2, y_off0 + n_u64 * 2ul, ok0); EMIT_ROW_STORE(b2, y_off1 + n_u64 * 2ul, ok1); }
        if (n_tok >= 4u) { EMIT_ROW_STORE(a3, y_off0 + n_u64 * 3ul, ok0); EMIT_ROW_STORE(b3, y_off1 + n_u64 * 3ul, ok1); }
        if (n_tok >= 5u) { EMIT_ROW_STORE(a4, y_off0 + n_u64 * 4ul, ok0); EMIT_ROW_STORE(b4, y_off1 + n_u64 * 4ul, ok1); }
        if (n_tok >= 6u) { EMIT_ROW_STORE(a5, y_off0 + n_u64 * 5ul, ok0); EMIT_ROW_STORE(b5, y_off1 + n_u64 * 5ul, ok1); }
        if (n_tok >= 7u) { EMIT_ROW_STORE(a6, y_off0 + n_u64 * 6ul, ok0); EMIT_ROW_STORE(b6, y_off1 + n_u64 * 6ul, ok1); }
    }
}

// ---------------------------------------------------------------------------
// 2. 2-Row-Per-SG Grouped FP8 GEMM (`wo_a`, group_in % 128 == 0, o_rank % 2 == 0)
// ---------------------------------------------------------------------------
struct GroupedFp82rParams {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

kernel void dsv41_grouped_fp8_2r_bf16(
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
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint local_n0 = tgid.x * 8u + sg * 2u;
    if (local_n0 >= p.o_rank) return;
    uint local_n1 = local_n0 + 1u;
    bool ok1 = (local_n1 < p.o_rank);
    uint out_n0 = g * p.o_rank + local_n0;

    ulong k_u64 = ulong(p.group_in);
    ulong x_stride = ulong(p.o_groups) * k_u64;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    ulong x_base0 = ulong(t_base) * x_stride + ulong(g) * k_u64;
    ulong y_off0 = ulong(t_base) * y_stride + ulong(out_n0);
    ulong y_off1 = y_off0 + 1ul;
    ulong w_base0 = ulong(out_n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong s_row_base = ulong(out_n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.group_in >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 5u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc = fp8_ue8m0_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fwa = fp8_decode4_sc(*(device const uchar4*)(&w[w_base0 + col64]), sc);
            float4 fwb = fp8_decode4_sc(*(device const uchar4*)(&w[w_base1 + col64]), sc);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); a0 += dot(x0, fwa); b0 += dot(x0, fwb);
            float4 x1 = float4(*(device const bfloat4*)(&x[xo + x_stride])); a1 += dot(x1, fwa); b1 += dot(x1, fwb);
            float4 x2 = float4(*(device const bfloat4*)(&x[xo + x_stride * 2ul])); a2 += dot(x2, fwa); b2 += dot(x2, fwb);
            float4 x3 = float4(*(device const bfloat4*)(&x[xo + x_stride * 3ul])); a3 += dot(x3, fwa); b3 += dot(x3, fwb);
            float4 x4 = float4(*(device const bfloat4*)(&x[xo + x_stride * 4ul])); a4 += dot(x4, fwa); b4 += dot(x4, fwb);
        }
        float sa0 = simd_sum(a0), sa1 = simd_sum(a1), sa2 = simd_sum(a2), sa3 = simd_sum(a3), sa4 = simd_sum(a4);
        float sb0 = simd_sum(b0), sb1 = simd_sum(b1), sb2 = simd_sum(b2), sb3 = simd_sum(b3), sb4 = simd_sum(b4);
        if (lane == 0u) {
            y[y_off0] = bfloat(sa0); y[y_off0 + y_stride] = bfloat(sa1);
            y[y_off0 + y_stride * 2ul] = bfloat(sa2); y[y_off0 + y_stride * 3ul] = bfloat(sa3);
            y[y_off0 + y_stride * 4ul] = bfloat(sa4);
            if (ok1) {
                y[y_off1] = bfloat(sb0); y[y_off1 + y_stride] = bfloat(sb1);
                y[y_off1 + y_stride * 2ul] = bfloat(sb2); y[y_off1 + y_stride * 3ul] = bfloat(sb3);
                y[y_off1 + y_stride * 4ul] = bfloat(sb4);
            }
        }
    } else {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc = fp8_ue8m0_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fwa = fp8_decode4_sc(*(device const uchar4*)(&w[w_base0 + col64]), sc);
            float4 fwb = fp8_decode4_sc(*(device const uchar4*)(&w[w_base1 + col64]), sc);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); a0 += dot(x0, fwa); b0 += dot(x0, fwb);
            if (n_tok >= 2u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride])); a1 += dot(xv, fwa); b1 += dot(xv, fwb); }
            if (n_tok >= 3u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 2ul])); a2 += dot(xv, fwa); b2 += dot(xv, fwb); }
            if (n_tok >= 4u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 3ul])); a3 += dot(xv, fwa); b3 += dot(xv, fwb); }
            if (n_tok >= 5u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 4ul])); a4 += dot(xv, fwa); b4 += dot(xv, fwb); }
            if (n_tok >= 6u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 5ul])); a5 += dot(xv, fwa); b5 += dot(xv, fwb); }
            if (n_tok >= 7u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 6ul])); a6 += dot(xv, fwa); b6 += dot(xv, fwb); }
            if (n_tok >= 8u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + x_stride * 7ul])); a7 += dot(xv, fwa); b7 += dot(xv, fwb); }
        }
        #define WRITE_G(av, bv, t_i) \
            { float _sa = simd_sum(av), _sb = simd_sum(bv); if (lane == 0u) { y[y_off0 + y_stride * ulong(t_i)] = bfloat(_sa); if (ok1) y[y_off1 + y_stride * ulong(t_i)] = bfloat(_sb); } }
        WRITE_G(a0, b0, 0u);
        if (n_tok >= 2u) WRITE_G(a1, b1, 1u);
        if (n_tok >= 3u) WRITE_G(a2, b2, 2u);
        if (n_tok >= 4u) WRITE_G(a3, b3, 3u);
        if (n_tok >= 5u) WRITE_G(a4, b4, 4u);
        if (n_tok >= 6u) WRITE_G(a5, b5, 5u);
        if (n_tok >= 7u) WRITE_G(a6, b6, 6u);
        if (n_tok >= 8u) WRITE_G(a7, b7, 7u);
    }
}

// ---------------------------------------------------------------------------
// 3. LUT-Accelerated Shared Expert FP8 Gate+Up+ClippedSwiGLU (K % 128 == 0)
// ---------------------------------------------------------------------------
struct Fp8GateUpLutParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

#define WRITE_SWIGLU_LUT(gacc, uacc, y_idx) \
    { \
        float _gs = simd_sum(gacc); \
        float _us = simd_sum(uacc); \
        if (lane == 0u) { \
            float _gc = clamp(_gs, -p.limit, p.limit); \
            float _uc = clamp(_us, -p.limit, p.limit); \
            y[(y_idx)] = bfloat((_gc * fp8_sigmoid_f32(_gc)) * _uc); \
        } \
    }

kernel void dsv41_fp8_gate_up_swiglu_lut_bf16(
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
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint out_n = tgid.x * 4u + sg;
    if (out_n >= p.n) return;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);
    ulong w_base = ulong(out_n) * k_u64;
    ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 1u) {
        float g0 = 0.0f, u0 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc1 = fp8_ue8m0_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
            float sc3 = fp8_ue8m0_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fg = fp8_decode4_sc(*(device const uchar4*)(&w1[w_base + col64]), sc1);
            float4 fu = fp8_decode4_sc(*(device const uchar4*)(&w3[w_base + col64]), sc3);
            float4 xv = float4(*(device const bfloat4*)(&x[x_base0 + col64]));
            g0 += dot(xv, fg);
            u0 += dot(xv, fu);
        }
        WRITE_SWIGLU_LUT(g0, u0, y_off);
    } else if (n_tok == 5u) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc1 = fp8_ue8m0_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
            float sc3 = fp8_ue8m0_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fg = fp8_decode4_sc(*(device const uchar4*)(&w1[w_base + col64]), sc1);
            float4 fu = fp8_decode4_sc(*(device const uchar4*)(&w3[w_base + col64]), sc3);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); g0 += dot(x0, fg); u0 += dot(x0, fu);
            float4 x1 = float4(*(device const bfloat4*)(&x[xo + k_u64])); g1 += dot(x1, fg); u1 += dot(x1, fu);
            float4 x2 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 2ul])); g2 += dot(x2, fg); u2 += dot(x2, fu);
            float4 x3 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 3ul])); g3 += dot(x3, fg); u3 += dot(x3, fu);
            float4 x4 = float4(*(device const bfloat4*)(&x[xo + k_u64 * 4ul])); g4 += dot(x4, fg); u4 += dot(x4, fu);
        }
        WRITE_SWIGLU_LUT(g0, u0, y_off);
        WRITE_SWIGLU_LUT(g1, u1, y_off + n_u64);
        WRITE_SWIGLU_LUT(g2, u2, y_off + n_u64 * 2ul);
        WRITE_SWIGLU_LUT(g3, u3, y_off + n_u64 * 3ul);
        WRITE_SWIGLU_LUT(g4, u4, y_off + n_u64 * 4ul);
    } else {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
        for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
            float sc1 = fp8_ue8m0_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
            float sc3 = fp8_ue8m0_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
            ulong col64 = ulong((bk4 << 5u) + elem_off);
            float4 fg = fp8_decode4_sc(*(device const uchar4*)(&w1[w_base + col64]), sc1);
            float4 fu = fp8_decode4_sc(*(device const uchar4*)(&w3[w_base + col64]), sc3);
            ulong xo = x_base0 + col64;
            float4 x0 = float4(*(device const bfloat4*)(&x[xo])); g0 += dot(x0, fg); u0 += dot(x0, fu);
            if (n_tok >= 2u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64])); g1 += dot(xv, fg); u1 += dot(xv, fu); }
            if (n_tok >= 3u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 2ul])); g2 += dot(xv, fg); u2 += dot(xv, fu); }
            if (n_tok >= 4u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 3ul])); g3 += dot(xv, fg); u3 += dot(xv, fu); }
            if (n_tok >= 5u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 4ul])); g4 += dot(xv, fg); u4 += dot(xv, fu); }
            if (n_tok >= 6u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 5ul])); g5 += dot(xv, fg); u5 += dot(xv, fu); }
            if (n_tok >= 7u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 6ul])); g6 += dot(xv, fg); u6 += dot(xv, fu); }
            if (n_tok >= 8u) { float4 xv = float4(*(device const bfloat4*)(&x[xo + k_u64 * 7ul])); g7 += dot(xv, fg); u7 += dot(xv, fu); }
        }
        WRITE_SWIGLU_LUT(g0, u0, y_off);
        if (n_tok >= 2u) WRITE_SWIGLU_LUT(g1, u1, y_off + n_u64);
        if (n_tok >= 3u) WRITE_SWIGLU_LUT(g2, u2, y_off + n_u64 * 2ul);
        if (n_tok >= 4u) WRITE_SWIGLU_LUT(g3, u3, y_off + n_u64 * 3ul);
        if (n_tok >= 5u) WRITE_SWIGLU_LUT(g4, u4, y_off + n_u64 * 4ul);
        if (n_tok >= 6u) WRITE_SWIGLU_LUT(g5, u5, y_off + n_u64 * 5ul);
        if (n_tok >= 7u) WRITE_SWIGLU_LUT(g6, u6, y_off + n_u64 * 6ul);
        if (n_tok >= 8u) WRITE_SWIGLU_LUT(g7, u7, y_off + n_u64 * 7ul);
    }
}

// ---------------------------------------------------------------------------
// 4. 2-Row-Per-SG T_TILE=8 Rowwise INT8 LM Head GEMM (K % 128 == 0, M >= 2)
//    Fixes T_TILE=4 double-read penalty at M=5 (reads 662 MB LM head ONCE, not twice!).
// ---------------------------------------------------------------------------
struct Int8RowwiseT8Params {
    uint m;
    uint n;
    uint k;
};

#define WRITE_INT8_F32(acc_v, sc_v, y_idx, ok_flag) \
    { \
        float _s = simd_sum(acc_v) * (sc_v); \
        if ((ok_flag) && lane == 0u) y_f32[(y_idx)] = _s; \
    }

kernel void dsv41_gemv_int8_rowwise_t8_f32(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant Int8RowwiseT8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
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

    if (n_tok == 5u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
        for (uint c = 0u; c < p.k; c += 128u) {
            ulong col = ulong(c + elem_off);
            half4 wa = half4(*(device const char4*)(w_q + w_base0 + col));
            half4 wb = half4(*(device const char4*)(w_q + w_base1 + col));
            ulong xo = x_base0 + col;
            half4 x0 = half4(*(device const bfloat4*)(x + xo));
            a0 += float(dot(x0, wa)); b0 += float(dot(x0, wb));
            half4 x1 = half4(*(device const bfloat4*)(x + xo + k_u64));
            a1 += float(dot(x1, wa)); b1 += float(dot(x1, wb));
            half4 x2 = half4(*(device const bfloat4*)(x + xo + k_u64 * 2ul));
            a2 += float(dot(x2, wa)); b2 += float(dot(x2, wb));
            half4 x3 = half4(*(device const bfloat4*)(x + xo + k_u64 * 3ul));
            a3 += float(dot(x3, wa)); b3 += float(dot(x3, wb));
            half4 x4 = half4(*(device const bfloat4*)(x + xo + k_u64 * 4ul));
            a4 += float(dot(x4, wa)); b4 += float(dot(x4, wb));
        }
        WRITE_INT8_F32(a0, sc0, y_off0, ok0); WRITE_INT8_F32(b0, sc1, y_off1, ok1);
        WRITE_INT8_F32(a1, sc0, y_off0 + n_u64, ok0); WRITE_INT8_F32(b1, sc1, y_off1 + n_u64, ok1);
        WRITE_INT8_F32(a2, sc0, y_off0 + n_u64 * 2ul, ok0); WRITE_INT8_F32(b2, sc1, y_off1 + n_u64 * 2ul, ok1);
        WRITE_INT8_F32(a3, sc0, y_off0 + n_u64 * 3ul, ok0); WRITE_INT8_F32(b3, sc1, y_off1 + n_u64 * 3ul, ok1);
        WRITE_INT8_F32(a4, sc0, y_off0 + n_u64 * 4ul, ok0); WRITE_INT8_F32(b4, sc1, y_off1 + n_u64 * 4ul, ok1);
    } else {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        for (uint c = 0u; c < p.k; c += 128u) {
            ulong col = ulong(c + elem_off);
            half4 wa = half4(*(device const char4*)(w_q + w_base0 + col));
            half4 wb = half4(*(device const char4*)(w_q + w_base1 + col));
            ulong xo = x_base0 + col;
            half4 x0 = half4(*(device const bfloat4*)(x + xo)); a0 += float(dot(x0, wa)); b0 += float(dot(x0, wb));
            if (n_tok >= 2u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64)); a1 += float(dot(xv, wa)); b1 += float(dot(xv, wb)); }
            if (n_tok >= 3u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 2ul)); a2 += float(dot(xv, wa)); b2 += float(dot(xv, wb)); }
            if (n_tok >= 4u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 3ul)); a3 += float(dot(xv, wa)); b3 += float(dot(xv, wb)); }
            if (n_tok >= 5u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 4ul)); a4 += float(dot(xv, wa)); b4 += float(dot(xv, wb)); }
            if (n_tok >= 6u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 5ul)); a5 += float(dot(xv, wa)); b5 += float(dot(xv, wb)); }
            if (n_tok >= 7u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 6ul)); a6 += float(dot(xv, wa)); b6 += float(dot(xv, wb)); }
            if (n_tok >= 8u) { half4 xv = half4(*(device const bfloat4*)(x + xo + k_u64 * 7ul)); a7 += float(dot(xv, wa)); b7 += float(dot(xv, wb)); }
        }
        WRITE_INT8_F32(a0, sc0, y_off0, ok0); WRITE_INT8_F32(b0, sc1, y_off1, ok1);
        if (n_tok >= 2u) { WRITE_INT8_F32(a1, sc0, y_off0 + n_u64, ok0); WRITE_INT8_F32(b1, sc1, y_off1 + n_u64, ok1); }
        if (n_tok >= 3u) { WRITE_INT8_F32(a2, sc0, y_off0 + n_u64 * 2ul, ok0); WRITE_INT8_F32(b2, sc1, y_off1 + n_u64 * 2ul, ok1); }
        if (n_tok >= 4u) { WRITE_INT8_F32(a3, sc0, y_off0 + n_u64 * 3ul, ok0); WRITE_INT8_F32(b3, sc1, y_off1 + n_u64 * 3ul, ok1); }
        if (n_tok >= 5u) { WRITE_INT8_F32(a4, sc0, y_off0 + n_u64 * 4ul, ok0); WRITE_INT8_F32(b4, sc1, y_off1 + n_u64 * 4ul, ok1); }
        if (n_tok >= 6u) { WRITE_INT8_F32(a5, sc0, y_off0 + n_u64 * 5ul, ok0); WRITE_INT8_F32(b5, sc1, y_off1 + n_u64 * 5ul, ok1); }
        if (n_tok >= 7u) { WRITE_INT8_F32(a6, sc0, y_off0 + n_u64 * 6ul, ok0); WRITE_INT8_F32(b6, sc1, y_off1 + n_u64 * 6ul, ok1); }
        if (n_tok >= 8u) { WRITE_INT8_F32(a7, sc0, y_off0 + n_u64 * 7ul, ok0); WRITE_INT8_F32(b7, sc1, y_off1 + n_u64 * 7ul, ok1); }
    }
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8Gemm2rParams {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    add_inplace: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedFp82rParams {
    m: u32,
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GateUpLutParams {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Int8RowwiseT8Params {
    m: u32,
    n: u32,
    k: u32,
}

pub(super) struct Dsv41MetalFp8Fast {
    _lib: MetalLibrary,
    gemm_2r_bf16: MetalPipeline,
    grouped_2r_bf16: MetalPipeline,
    gate_up_swiglu_lut_bf16: MetalPipeline,
    gemv_int8_rowwise_t8_f32: MetalPipeline,
}

impl Dsv41MetalFp8Fast {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(FP8_FAST_MSL)
            .context("compiling DeepSeek-V4.1 fast FP8 Metal kernels")?;
        Ok(Self {
            gemm_2r_bf16: dev.create_pipeline(&lib, "dsv41_fp8_b32_gemm_2r_bf16")?,
            grouped_2r_bf16: dev.create_pipeline(&lib, "dsv41_grouped_fp8_2r_bf16")?,
            gate_up_swiglu_lut_bf16: dev
                .create_pipeline(&lib, "dsv41_fp8_gate_up_swiglu_lut_bf16")?,
            gemv_int8_rowwise_t8_f32: dev
                .create_pipeline(&lib, "dsv41_gemv_int8_rowwise_t8_f32")?,
            _lib: lib,
        })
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
        cmd.dispatch(
            &self.gemm_2r_bf16,
            ((n as u32).div_ceil(8), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w, scale, y],
            Some(&Fp8Gemm2rParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                s_stride: s_stride as u32,
                add_inplace: u32::from(add_inplace),
            }),
        );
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
        cmd.dispatch(
            &self.grouped_2r_bf16,
            (
                (o_rank as u32).div_ceil(8),
                (m as u32).div_ceil(8),
                o_groups as u32,
            ),
            (128, 1, 1),
            &[x, w, scale, y],
            Some(&GroupedFp82rParams {
                m: m as u32,
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
                s_stride: s_stride as u32,
            }),
        );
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
        cmd.dispatch(
            &self.gate_up_swiglu_lut_bf16,
            ((n as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w1, s1, w3, s3, y],
            Some(&Fp8GateUpLutParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                s_stride: s_stride as u32,
                limit: eff_limit,
            }),
        );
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
        cmd.dispatch(
            &self.gemv_int8_rowwise_t8_f32,
            ((n as u32).div_ceil(8), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w_q, w_scale, y_f32],
            Some(&Int8RowwiseT8Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            }),
        );
    }
}
