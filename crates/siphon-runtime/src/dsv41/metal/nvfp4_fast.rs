//! High-throughput Apple Silicon Metal `NVFP4` (`E2M1` + block-16 `FP8-E4M3` + scalar `gs2`)
//! dense projection kernels for DeepSeek-V4.1 (`wq_b + RoPE`, grouped `wo_a`, `wo_b`, fused
//! `shared_w13 + SwiGLU`, `shared_w2`, `wq_a`, `wkv`, `lm_head`, and `DSpark` dense layers).
//!
//! Key Apple Silicon micro-architectural optimizations (microbenched at `517 GB/s` T=1 and
//! `423 GB/s` T=6 on M5 Max `wo_b [5120, 8192]`):
//! - **32-byte `threadgroup half lut[16]`** E2M1 table (pre-scaled by `0.25h` so block-16 `half4`
//!   dots never overflow up to `|x| <= 2730`; `4.0f * gs2` is folded into the final scalar multiply):
//!   eliminates both non-uniform `constant`-cache serialization (`4.1x` faster at T=1!) and heavy
//!   ALU bit-select overhead.
//! - **Branchless pure-ALU `FP8-E4M3 -> float`** block-16 scale decode (`3` register ops, 0 LUT).
//! - **2-pointer base + stride addressing** (`wp0`, `sp0`) + **4 rows/SG (`T=1..7`) / 2 rows/SG (`T=8`)**
//!   keeps register count below Apple GPU's occupancy cliff with zero spills across `T=1..=8`.
//! - Single-dispatch grouped `wo_a` eliminates `320` dispatches + `960` barriers/step; fused
//!   `wq_b + tail RoPE` eliminates `40` dispatches + `40` barriers/step; fused `shared_w13`
//!   overlaps concurrently with `T16` routed experts.

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const NVFP4_FAST_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

static inline float nvfp4_e4m3_to_f32(uchar b) {
    uint exp = (uint(b) >> 3u) & 0x0Fu;
    uint man = uint(b) & 0x07u;
    ushort hbits = ushort(((exp + 8u) << 10u) | (man << 7u));
    half hv = (exp == 0u) ? (half(man) * 0.001953125h) : as_type<half>(hbits);
    return float(hv);
}

static inline void nvfp4_init_tg_lut(threadgroup half* lut, uint tid) {
    if (tid < 16u) {
        constexpr half kE2M1Q[16] = {
            0.0h, 0.125h, 0.25h, 0.375h, 0.5h, 0.75h, 1.0h, 1.5h,
            -0.0h, -0.125h, -0.25h, -0.375h, -0.5h, -0.75h, -1.0h, -1.5h,
        };
        lut[tid] = kE2M1Q[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline half4 nvfp4_decode4_tg(uint packed4, threadgroup const half* lut) {
    return half4(
        lut[packed4 & 0xFu],
        lut[(packed4 >> 4u) & 0xFu],
        lut[(packed4 >> 8u) & 0xFu],
        lut[(packed4 >> 12u) & 0xFu]
    );
}

static inline void nvfp4_decode8_tg(
    uint w_u32,
    threadgroup const half* lut,
    thread half4& w0,
    thread half4& w1
) {
    w0 = nvfp4_decode4_tg(w_u32, lut);
    w1 = nvfp4_decode4_tg(w_u32 >> 16u, lut);
}

static inline float nvfp4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ---------------------------------------------------------------------------
// 1. 4-Row-Per-SG (T=1..7) & 2-Row-Per-SG (T=8) NVFP4 GEMM (K % 256 == 0)
// ---------------------------------------------------------------------------
struct Nvfp4Gemm4rParams {
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

template <uint N_TOK, bool OUT_F32>
kernel void dsv41_nvfp4_gemm_4r_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant Nvfp4Gemm4rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;
    uint ok2 = (n0 + 2u < p.n) ? 1u : 0u;
    uint ok3 = (n0 + 3u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong w2_off = ulong(ok2) * (2ul * ws);
    ulong w3_off = ulong(ok3) * (3ul * ws);
    ulong s1_off = ulong(ok1) * ss;
    ulong s2_off = ulong(ok2) * (2ul * ss);
    ulong s3_off = ulong(ok3) * (3ul * ss);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w2_off + wo), lut, w0, w1);
        float sf2 = nvfp4_e4m3_to_f32(sp0[s2_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w3_off + wo), lut, w0, w1);
        float sf3 = nvfp4_e4m3_to_f32(sp0[s3_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (OUT_F32) {
                device float* yf = (device float*)y_void;
                yf[base] = v0;
                if (ok1 != 0u) yf[base + 1ul] = v1;
                if (ok2 != 0u) yf[base + 2ul] = v2;
                if (ok3 != 0u) yf[base + 3ul] = v3;
            } else {
                device bfloat* yb = (device bfloat*)y_void;
                if (p.add_inplace != 0u) {
                    yb[base] = bfloat(float(yb[base]) + v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(float(yb[base + 1ul]) + v1);
                    if (ok2 != 0u) yb[base + 2ul] = bfloat(float(yb[base + 2ul]) + v2);
                    if (ok3 != 0u) yb[base + 3ul] = bfloat(float(yb[base + 3ul]) + v3);
                } else {
                    yb[base] = bfloat(v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(v1);
                    if (ok2 != 0u) yb[base + 2ul] = bfloat(v2);
                    if (ok3 != 0u) yb[base + 3ul] = bfloat(v3);
                }
            }
        }
    }
}

template <uint N_TOK, bool OUT_F32>
kernel void dsv41_nvfp4_gemm_2r_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant Nvfp4Gemm4rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (OUT_F32) {
                device float* yf = (device float*)y_void;
                yf[base] = v0;
                if (ok1 != 0u) yf[base + 1ul] = v1;
            } else {
                device bfloat* yb = (device bfloat*)y_void;
                if (p.add_inplace != 0u) {
                    yb[base] = bfloat(float(yb[base]) + v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(float(yb[base + 1ul]) + v1);
                } else {
                    yb[base] = bfloat(v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(v1);
                }
            }
        }
    }
}

#define INST_NVFP4_4R_BF16(T) \
template [[host_name("dsv41_nvfp4_gemm_4r_h4_bf16_t" #T)]] \
kernel void dsv41_nvfp4_gemm_4r_tg_impl<T, false>( \
    device const bfloat*, device const uchar*, device const uchar*, device void*, \
    constant Nvfp4Gemm4rParams&, uint2, uint, uint, uint);
INST_NVFP4_4R_BF16(1)
INST_NVFP4_4R_BF16(2)
INST_NVFP4_4R_BF16(3)
INST_NVFP4_4R_BF16(4)
INST_NVFP4_4R_BF16(5)
INST_NVFP4_4R_BF16(6)
INST_NVFP4_4R_BF16(7)
template [[host_name("dsv41_nvfp4_gemm_4r_h4_bf16_t8")]]
kernel void dsv41_nvfp4_gemm_2r_tg_impl<8u, false>(
    device const bfloat*, device const uchar*, device const uchar*, device void*,
    constant Nvfp4Gemm4rParams&, uint2, uint, uint, uint);

#define INST_NVFP4_4R_F32(T) \
template [[host_name("dsv41_nvfp4_gemm_4r_h4_f32_t" #T)]] \
kernel void dsv41_nvfp4_gemm_4r_tg_impl<T, true>( \
    device const bfloat*, device const uchar*, device const uchar*, device void*, \
    constant Nvfp4Gemm4rParams&, uint2, uint, uint, uint);
INST_NVFP4_4R_F32(1)
INST_NVFP4_4R_F32(2)
INST_NVFP4_4R_F32(3)
INST_NVFP4_4R_F32(4)
INST_NVFP4_4R_F32(5)
INST_NVFP4_4R_F32(6)
INST_NVFP4_4R_F32(7)
template [[host_name("dsv41_nvfp4_gemm_4r_h4_f32_t8")]]
kernel void dsv41_nvfp4_gemm_2r_tg_impl<8u, true>(
    device const bfloat*, device const uchar*, device const uchar*, device void*,
    constant Nvfp4Gemm4rParams&, uint2, uint, uint, uint);

// ---------------------------------------------------------------------------
// 2. Fused 4-Row-Per-SG (T=1..7) & 2-Row-Per-SG (T=8) NVFP4 GEMM + Tail RoPE
// ---------------------------------------------------------------------------
struct Nvfp4Gemm4rRopeParams {
    uint n;
    uint k;
    float gs2;
    uint head_dim;
    uint rope_dim;
};

template <uint N_TOK>
kernel void dsv41_nvfp4_gemm_4r_rope_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant Nvfp4Gemm4rRopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + ws + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + 2ul * ws + wo), lut, w0, w1);
        float sf2 = nvfp4_e4m3_to_f32(sp0[2ul * ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + 3ul * ws + wo), lut, w0, w1);
        float sf3 = nvfp4_e4m3_to_f32(sp0[3ul * ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    bool apply_rope = d_in_head >= rope_start;
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (d_in_head - rope_start) >> 1u;
    uint pair1 = pair0 + 1u;
    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (apply_rope) {
                uint pos = pos_ids[m_base + t];
                ulong ro0 = ulong(pos) * ulong(half_rope) + ulong(pair0);
                ulong ro1 = ulong(pos) * ulong(half_rope) + ulong(pair1);
                float c0 = cos_tbl[ro0], s0 = sin_tbl[ro0];
                float c1 = cos_tbl[ro1], s1 = sin_tbl[ro1];
                y[base]       = bfloat(v0 * c0 - v1 * s0);
                y[base + 1ul] = bfloat(v0 * s0 + v1 * c0);
                y[base + 2ul] = bfloat(v2 * c1 - v3 * s1);
                y[base + 3ul] = bfloat(v2 * s1 + v3 * c1);
            } else {
                y[base]       = bfloat(v0);
                y[base + 1ul] = bfloat(v1);
                y[base + 2ul] = bfloat(v2);
                y[base + 3ul] = bfloat(v3);
            }
        }
    }
}

template <uint N_TOK>
kernel void dsv41_nvfp4_gemm_2r_rope_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant Nvfp4Gemm4rRopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + ws + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    bool apply_rope = d_in_head >= rope_start;
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (d_in_head - rope_start) >> 1u;
    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (apply_rope) {
                uint pos = pos_ids[m_base + t];
                ulong ro0 = ulong(pos) * ulong(half_rope) + ulong(pair0);
                float c0 = cos_tbl[ro0], s0 = sin_tbl[ro0];
                y[base]       = bfloat(v0 * c0 - v1 * s0);
                y[base + 1ul] = bfloat(v0 * s0 + v1 * c0);
            } else {
                y[base]       = bfloat(v0);
                y[base + 1ul] = bfloat(v1);
            }
        }
    }
}

#define INST_NVFP4_4R_ROPE(T) \
template [[host_name("dsv41_nvfp4_gemm_4r_h4_rope_bf16_t" #T)]] \
kernel void dsv41_nvfp4_gemm_4r_rope_tg_impl<T>( \
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*, \
    device const float*, device const float*, device const uint*, \
    constant Nvfp4Gemm4rRopeParams&, uint2, uint, uint, uint);
INST_NVFP4_4R_ROPE(1)
INST_NVFP4_4R_ROPE(2)
INST_NVFP4_4R_ROPE(3)
INST_NVFP4_4R_ROPE(4)
INST_NVFP4_4R_ROPE(5)
INST_NVFP4_4R_ROPE(6)
INST_NVFP4_4R_ROPE(7)
template [[host_name("dsv41_nvfp4_gemm_4r_h4_rope_bf16_t8")]]
kernel void dsv41_nvfp4_gemm_2r_rope_tg_impl<8u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    device const float*, device const float*, device const uint*,
    constant Nvfp4Gemm4rRopeParams&, uint2, uint, uint, uint);

// ---------------------------------------------------------------------------
// 3. Single-Dispatch Grouped NVFP4 GEMM (`wo_a`, 4r T=1..7, 2r T=8)
// ---------------------------------------------------------------------------
struct GroupedNvfp44rParams {
    uint o_groups;
    uint o_rank;
    uint group_in;
    float gs2;
};

template <uint N_TOK>
kernel void dsv41_grouped_nvfp4_4r_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedNvfp44rParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint g = tgid.z;
    uint local_n0 = tgid.x * 16u + sg * 4u;
    if (g >= p.o_groups || local_n0 >= p.o_rank) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (local_n0 + 1u < p.o_rank) ? 1u : 0u;
    uint ok2 = (local_n0 + 2u < p.o_rank) ? 1u : 0u;
    uint ok3 = (local_n0 + 3u < p.o_rank) ? 1u : 0u;

    uint out_n0 = g * p.o_rank + local_n0;
    ulong ku = ulong(p.group_in);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    ulong x_stride = ulong(p.o_groups) * ku;
    ulong g_x_off = ulong(g) * ku;

    device const uchar* wp0 = w + ulong(out_n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(out_n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong w2_off = ulong(ok2) * (2ul * ws);
    ulong w3_off = ulong(ok3) * (3ul * ws);
    ulong s1_off = ulong(ok1) * ss;
    ulong s2_off = ulong(ok2) * (2ul * ss);
    ulong s3_off = ulong(ok3) * (3ul * ss);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.group_in >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * x_stride + g_x_off + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w2_off + wo), lut, w0, w1);
        float sf2 = nvfp4_e4m3_to_f32(sp0[s2_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w3_off + wo), lut, w0, w1);
        float sf3 = nvfp4_e4m3_to_f32(sp0[s3_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * y_stride + ulong(out_n0);
            y[base] = bfloat(v0);
            if (ok1 != 0u) y[base + 1ul] = bfloat(v1);
            if (ok2 != 0u) y[base + 2ul] = bfloat(v2);
            if (ok3 != 0u) y[base + 3ul] = bfloat(v3);
        }
    }
}

template <uint N_TOK>
kernel void dsv41_grouped_nvfp4_2r_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedNvfp44rParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint g = tgid.z;
    uint local_n0 = tgid.x * 8u + sg * 2u;
    if (g >= p.o_groups || local_n0 >= p.o_rank) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (local_n0 + 1u < p.o_rank) ? 1u : 0u;

    uint out_n0 = g * p.o_rank + local_n0;
    ulong ku = ulong(p.group_in);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    ulong x_stride = ulong(p.o_groups) * ku;
    ulong g_x_off = ulong(g) * ku;

    device const uchar* wp0 = w + ulong(out_n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(out_n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.group_in >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * x_stride + g_x_off + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        nvfp4_decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = nvfp4_e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = nvfp4_e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * y_stride + ulong(out_n0);
            y[base] = bfloat(v0);
            if (ok1 != 0u) y[base + 1ul] = bfloat(v1);
        }
    }
}

#define INST_GROUPED_NVFP4_4R(T) \
template [[host_name("dsv41_grouped_nvfp4_4r_h4_bf16_t" #T)]] \
kernel void dsv41_grouped_nvfp4_4r_tg_impl<T>( \
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*, \
    constant GroupedNvfp44rParams&, uint3, uint, uint, uint);
INST_GROUPED_NVFP4_4R(1)
INST_GROUPED_NVFP4_4R(2)
INST_GROUPED_NVFP4_4R(3)
INST_GROUPED_NVFP4_4R(4)
INST_GROUPED_NVFP4_4R(5)
INST_GROUPED_NVFP4_4R(6)
INST_GROUPED_NVFP4_4R(7)
template [[host_name("dsv41_grouped_nvfp4_4r_h4_bf16_t8")]]
kernel void dsv41_grouped_nvfp4_2r_tg_impl<8u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GroupedNvfp44rParams&, uint3, uint, uint, uint);

// ---------------------------------------------------------------------------
// 4. Fused Shared-Expert NVFP4 Gate+Up+Clipped-SwiGLU (2 rows/SG, 8 rows/TG)
// ---------------------------------------------------------------------------
struct Nvfp4GateUpParams {
    uint n;
    uint k;
    float gs1;
    float gs3;
    float limit;
};

template <uint N_TOK>
kernel void dsv41_nvfp4_gate_up_swiglu_2r_tg_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Nvfp4GateUpParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* g0p = w1 + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* u0p = w3 + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sg0p = s1 + ulong(n0) * ss + ulong(lane >> 1u);
    device const uchar* su0p = s3 + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float ag0[N_TOK], ag1[N_TOK], au0[N_TOK], au1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1v;
        nvfp4_decode8_tg(*(device const uint*)(g0p + wo), lut, w0, w1v);
        float sfg0 = nvfp4_e4m3_to_f32(sg0p[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            ag0[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfg0, ag0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(u0p + wo), lut, w0, w1v);
        float sfu0 = nvfp4_e4m3_to_f32(su0p[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            au0[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfu0, au0[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(g0p + w1_off + wo), lut, w0, w1v);
        float sfg1 = nvfp4_e4m3_to_f32(sg0p[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            ag1[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfg1, ag1[t]);
        }
        nvfp4_decode8_tg(*(device const uint*)(u0p + w1_off + wo), lut, w0, w1v);
        float sfu1 = nvfp4_e4m3_to_f32(su0p[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            au1[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfu1, au1[t]);
        }
    }

    float g_scale = 4.0f * p.gs1;
    float u_scale = 4.0f * p.gs3;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float gv0 = min(simd_sum(ag0[t]) * g_scale, p.limit);
        float uv0 = clamp(simd_sum(au0[t]) * u_scale, -p.limit, p.limit);
        float gv1 = min(simd_sum(ag1[t]) * g_scale, p.limit);
        float uv1 = clamp(simd_sum(au1[t]) * u_scale, -p.limit, p.limit);
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            y[base] = bfloat((gv0 * nvfp4_sigmoid_f32(gv0)) * uv0);
            if (ok1 != 0u) {
                y[base + 1ul] = bfloat((gv1 * nvfp4_sigmoid_f32(gv1)) * uv1);
            }
        }
    }
}

#define INST_NVFP4_GU_2R(T) \
template [[host_name("dsv41_nvfp4_gate_up_swiglu_2r_h4_bf16_t" #T)]] \
kernel void dsv41_nvfp4_gate_up_swiglu_2r_tg_impl<T>( \
    device const bfloat*, device const uchar*, device const uchar*, \
    device const uchar*, device const uchar*, device bfloat*, \
    constant Nvfp4GateUpParams&, uint2, uint, uint, uint);
INST_NVFP4_GU_2R(1)
INST_NVFP4_GU_2R(2)
INST_NVFP4_GU_2R(3)
INST_NVFP4_GU_2R(4)
INST_NVFP4_GU_2R(5)
INST_NVFP4_GU_2R(6)
INST_NVFP4_GU_2R(7)
INST_NVFP4_GU_2R(8)

// ---------------------------------------------------------------------------
// 5. Metal 4 Neural Accelerator Prefill NVFP4 Kernels (Apple10 `matmul2d`, m >= 24)
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400

static inline void nvfp4_unpack16_to_bf4(
    device const uchar* w_ptr,
    float sf_gs2,
    threadgroup const half* lut,
    threadgroup bfloat4* dst
) {
    uint v0 = *(device const uint*)(w_ptr);
    uint v1 = *(device const uint*)(w_ptr + 4u);
    float s4 = 4.0f * sf_gs2;
    half4 h0, h1, h2, h3;
    nvfp4_decode8_tg(v0, lut, h0, h1);
    nvfp4_decode8_tg(v1, lut, h2, h3);
    dst[0] = bfloat4(float4(h0) * s4);
    dst[1] = bfloat4(float4(h1) * s4);
    dst[2] = bfloat4(float4(h2) * s4);
    dst[3] = bfloat4(float4(h3) * s4);
}

struct Nvfp4GemmM4Params {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

template <uint BM, uint BN, uint BK, bool OUT_F32>
kernel void dsv41_nvfp4_gemm_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant Nvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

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
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                float sf = nvfp4_e4m3_to_f32(sc[s_row_base + ulong(kc >> 4u)]) * p.gs2;
                nvfp4_unpack16_to_bf4(w + w_row_base + ulong(kc >> 1u), sf, lut, sw4 + b * 4u);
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
                if (OUT_F32) {
                    ((device float*)y_void)[di] = v;
                } else {
                    device bfloat* yb = (device bfloat*)y_void;
                    yb[di] = (p.add_inplace != 0u) ? bfloat(float(yb[di]) + v) : bfloat(v);
                }
            }
        }
    }
}

template [[host_name("dsv41_nvfp4_gemm_m4_64x32x64")]]
kernel void dsv41_nvfp4_gemm_m4_impl<64u, 32u, 64u, false>(
    device const bfloat*, device const uchar*, device const uchar*, device void*,
    constant Nvfp4GemmM4Params&, uint2, uint);
template [[host_name("dsv41_nvfp4_gemm_m4_128x64x64")]]
kernel void dsv41_nvfp4_gemm_m4_impl<128u, 64u, 64u, false>(
    device const bfloat*, device const uchar*, device const uchar*, device void*,
    constant Nvfp4GemmM4Params&, uint2, uint);
template [[host_name("dsv41_nvfp4_gemm_m4_64x32x64_f32")]]
kernel void dsv41_nvfp4_gemm_m4_impl<64u, 32u, 64u, true>(
    device const bfloat*, device const uchar*, device const uchar*, device void*,
    constant Nvfp4GemmM4Params&, uint2, uint);

struct Nvfp4GemmM4RopeParams {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint head_dim;
    uint rope_dim;
};

kernel void dsv41_nvfp4_gemm_m4_64x32x64_rope(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant Nvfp4GemmM4RopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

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
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = nvfp4_e4m3_to_f32(sc[s_row_base + ulong(k_col >> 4u)]) * p.gs2;
            nvfp4_unpack16_to_bf4(w + w_row_base + ulong(k_col >> 1u), sf, lut, sw4);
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

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    ulong nu = ulong(p.n);
    if (d_in_head >= rope_start) {
        threadgroup float* s_out = (threadgroup float*)(s_w_all);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                s_out[uint(idx[1]) * BN + uint(idx[0])] = c_coop[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_rope = p.rope_dim >> 1u;
        uint pair_base = (d_in_head - rope_start) >> 1u;
        for (uint p_idx = tid; p_idx < BM * (BN >> 1u); p_idx += 128u) {
            uint lm = p_idx >> 4u;
            uint lp = p_idx & 15u;
            uint gm = m0 + lm;
            uint gn = n0 + lp * 2u;
            if (gm < p.m && gn + 1u < p.n) {
                uint pos = pos_ids[gm];
                ulong ro = ulong(pos) * ulong(half_rope) + ulong(pair_base + lp);
                float cv = cos_tbl[ro];
                float sv = sin_tbl[ro];
                float x0 = s_out[lm * BN + lp * 2u];
                float x1 = s_out[lm * BN + lp * 2u + 1u];
                ulong di = ulong(gm) * nu + ulong(gn);
                y[di]       = bfloat(x0 * cv - x1 * sv);
                y[di + 1ul] = bfloat(x0 * sv + x1 * cv);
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

struct GroupedNvfp4M4Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    float gs2;
};

template <uint BM, uint BN, uint BK>
kernel void dsv41_grouped_nvfp4_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedNvfp4M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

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
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint local_row = local_n0 + w_row_l;
    uint out_row = g * p.o_rank + local_row;
    ulong w_stride = ulong(p.group_in) >> 1u;
    ulong s_stride = ulong(p.group_in) >> 4u;
    ulong w_row_base = ulong(out_row) * w_stride;
    ulong s_row_base = ulong(out_row) * s_stride;
    uint g_x_off = g * p.group_in;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.group_in; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (local_row < p.o_rank && k_col < p.group_in) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                float sf = nvfp4_e4m3_to_f32(sc[s_row_base + ulong(kc >> 4u)]) * p.gs2;
                nvfp4_unpack16_to_bf4(w + w_row_base + ulong(kc >> 1u), sf, lut, sw4 + b * 4u);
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

template [[host_name("dsv41_grouped_nvfp4_m4_64x32x64")]]
kernel void dsv41_grouped_nvfp4_m4_impl<64u, 32u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GroupedNvfp4M4Params&, uint3, uint);
template [[host_name("dsv41_grouped_nvfp4_m4_128x64x64")]]
kernel void dsv41_grouped_nvfp4_m4_impl<128u, 64u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*,
    constant GroupedNvfp4M4Params&, uint3, uint);

struct Nvfp4GateUpM4Params {
    uint m;
    uint n;
    uint k;
    float gs1;
    float gs3;
    float limit;
};

template <uint BM, uint BN, uint BK>
kernel void dsv41_nvfp4_gate_up_swiglu_m4_impl(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Nvfp4GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    nvfp4_init_tg_lut(lut, tid);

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
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* dg4 = (threadgroup bfloat4*)(&s_wg[w_row_l * BK + w_col_l]);
        threadgroup bfloat4* du4 = (threadgroup bfloat4*)(&s_wu[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                ulong si = s_row_base + ulong(kc >> 4u);
                ulong wi = w_row_base + ulong(kc >> 1u);
                float sf1 = nvfp4_e4m3_to_f32(s1[si]) * p.gs1;
                float sf3 = nvfp4_e4m3_to_f32(s3[si]) * p.gs3;
                nvfp4_unpack16_to_bf4(w1 + wi, sf1, lut, dg4 + b * 4u);
                nvfp4_unpack16_to_bf4(w3 + wi, sf3, lut, du4 + b * 4u);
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
                float gc = min(cg[i], p.limit);
                float uc = clamp(cu[i], -p.limit, p.limit);
                y[ulong(gm) * nu + ulong(gn)] = bfloat((gc * nvfp4_sigmoid_f32(gc)) * uc);
            }
        }
    }
}

template [[host_name("dsv41_nvfp4_gate_up_swiglu_m4_64x32x64")]]
kernel void dsv41_nvfp4_gate_up_swiglu_m4_impl<64u, 32u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device bfloat*,
    constant Nvfp4GateUpM4Params&, uint2, uint);
template [[host_name("dsv41_nvfp4_gate_up_swiglu_m4_128x64x64")]]
kernel void dsv41_nvfp4_gate_up_swiglu_m4_impl<128u, 64u, 64u>(
    device const bfloat*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device bfloat*,
    constant Nvfp4GateUpM4Params&, uint2, uint);
#endif
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4Gemm4rParams {
    n: u32,
    k: u32,
    gs2: f32,
    add_inplace: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4Gemm4rRopeParams {
    n: u32,
    k: u32,
    gs2: f32,
    head_dim: u32,
    rope_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedNvfp44rParams {
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    gs2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4GateUpParams {
    n: u32,
    k: u32,
    gs1: f32,
    gs3: f32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4GemmM4Params {
    m: u32,
    n: u32,
    k: u32,
    gs2: f32,
    add_inplace: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4GemmM4RopeParams {
    m: u32,
    n: u32,
    k: u32,
    gs2: f32,
    head_dim: u32,
    rope_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedNvfp4M4Params {
    m: u32,
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    gs2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4GateUpM4Params {
    m: u32,
    n: u32,
    k: u32,
    gs1: f32,
    gs3: f32,
    limit: f32,
}

pub(super) struct Dsv41MetalNvfp4Fast {
    _lib: MetalLibrary,
    gemm_4r_bf16: [MetalPipeline; 8],
    gemm_4r_f32: [MetalPipeline; 8],
    gemm_4r_rope_bf16: [MetalPipeline; 8],
    grouped_4r_bf16: [MetalPipeline; 8],
    gate_up_2r_bf16: [MetalPipeline; 8],
    gemm_m4_64x32: Option<MetalPipeline>,
    gemm_m4_128x64: Option<MetalPipeline>,
    gemm_m4_64x32_f32: Option<MetalPipeline>,
    gemm_m4_64x32_rope: Option<MetalPipeline>,
    grouped_m4_64x32: Option<MetalPipeline>,
    grouped_m4_128x64: Option<MetalPipeline>,
    gate_up_m4_64x32: Option<MetalPipeline>,
    gate_up_m4_128x64: Option<MetalPipeline>,
}

impl Dsv41MetalNvfp4Fast {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(NVFP4_FAST_MSL)
            .context("compiling DeepSeek-V4.1 NVFP4 fast Metal kernels")?;
        let compile_arr = |prefix: &str| -> Result<[MetalPipeline; 8]> {
            let mut v = Vec::with_capacity(8);
            for t in 1..=8 {
                v.push(dev.create_pipeline(&lib, &format!("{prefix}{t}"))?);
            }
            v.try_into()
                .map_err(|_| anyhow::anyhow!("failed to pack 8 pipelines for {prefix}"))
        };
        let is_m4 = lib.is_metal4();
        let opt_m4 = |name: &str| -> Result<Option<MetalPipeline>> {
            if is_m4 {
                Ok(Some(dev.create_pipeline(&lib, name)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            gemm_4r_bf16: compile_arr("dsv41_nvfp4_gemm_4r_h4_bf16_t")?,
            gemm_4r_f32: compile_arr("dsv41_nvfp4_gemm_4r_h4_f32_t")?,
            gemm_4r_rope_bf16: compile_arr("dsv41_nvfp4_gemm_4r_h4_rope_bf16_t")?,
            grouped_4r_bf16: compile_arr("dsv41_grouped_nvfp4_4r_h4_bf16_t")?,
            gate_up_2r_bf16: compile_arr("dsv41_nvfp4_gate_up_swiglu_2r_h4_bf16_t")?,
            gemm_m4_64x32: opt_m4("dsv41_nvfp4_gemm_m4_64x32x64")?,
            gemm_m4_128x64: opt_m4("dsv41_nvfp4_gemm_m4_128x64x64")?,
            gemm_m4_64x32_f32: opt_m4("dsv41_nvfp4_gemm_m4_64x32x64_f32")?,
            gemm_m4_64x32_rope: opt_m4("dsv41_nvfp4_gemm_m4_64x32x64_rope")?,
            grouped_m4_64x32: opt_m4("dsv41_grouped_nvfp4_m4_64x32x64")?,
            grouped_m4_128x64: opt_m4("dsv41_grouped_nvfp4_m4_128x64x64")?,
            gate_up_m4_64x32: opt_m4("dsv41_nvfp4_gate_up_swiglu_m4_64x32x64")?,
            gate_up_m4_128x64: opt_m4("dsv41_nvfp4_gate_up_swiglu_m4_128x64x64")?,
            _lib: lib,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "NVFP4 4r/M4 GEMM BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn gemm_4r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
        add_inplace: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 24 && k.is_multiple_of(64) {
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
                    &[x, w, sc, y],
                    Some(&Nvfp4GemmM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs2,
                        add_inplace: u32::from(add_inplace),
                    }),
                );
                return;
            }
        }
        let params = Nvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: u32::from(add_inplace),
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_bf16[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_bf16[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "NVFP4 LM head F32 GEMM BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn gemm_4r_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m >= 24
            && k.is_multiple_of(64)
            && let Some(pso) = self.gemm_m4_64x32_f32.as_ref()
        {
            cmd.dispatch(
                pso,
                ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                (128, 1, 1),
                &[x, w, sc, y_f32],
                Some(&Nvfp4GemmM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs2,
                    add_inplace: 0,
                }),
            );
            return;
        }
        let params = Nvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_f32[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y_f32],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y_f32.0, y_f32.1 + (row_off * n * size_of::<f32>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_f32[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused NVFP4 wq_b + RoPE BLAS ABI (x, w, y, m, n, k)"
    )]
    pub(super) fn try_gemm_4r_bf16_rope(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
        head_dim: usize,
        rope_dim: usize,
    ) -> bool {
        if m == 0
            || n == 0
            || !k.is_multiple_of(256)
            || !n.is_multiple_of(4)
            || !head_dim.is_multiple_of(4)
            || !rope_dim.is_multiple_of(4)
            || rope_dim == 0
            || rope_dim > head_dim
        {
            return false;
        }
        if m >= 24 {
            if head_dim.is_multiple_of(32)
                && rope_dim.is_multiple_of(32)
                && let Some(pso) = self.gemm_m4_64x32_rope.as_ref()
            {
                cmd.dispatch(
                    pso,
                    ((n as u32).div_ceil(32), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                    &[x, w, sc, y, cos_tbl, sin_tbl, pos_ids],
                    Some(&Nvfp4GemmM4RopeParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs2,
                        head_dim: head_dim as u32,
                        rope_dim: rope_dim as u32,
                    }),
                );
                return true;
            }
            return false;
        }
        let params = Nvfp4Gemm4rRopeParams {
            n: n as u32,
            k: k as u32,
            gs2,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
        };
        let gx_4r = (n as u32).div_ceil(16);
        let gx_2r = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gemm_4r_rope_bf16[7],
                (gx_2r, full as u32, 1),
                (128, 1, 1),
                &[x, w, sc, y, cos_tbl, sin_tbl, pos_ids],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            let pos_rem = (pos_ids.0, pos_ids.1 + (row_off * size_of::<u32>()) as u64);
            cmd.dispatch(
                &self.gemm_4r_rope_bf16[rem - 1],
                (gx_4r, 1, 1),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem, cos_tbl, sin_tbl, pos_rem],
                Some(&params),
            );
        }
        true
    }

    #[expect(clippy::too_many_arguments, reason = "grouped NVFP4 wo_a ABI")]
    pub(super) fn grouped_4r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        sc: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        gs2: f32,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        if m >= 24 && group_in.is_multiple_of(64) {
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
                    &[x, w, sc, y],
                    Some(&GroupedNvfp4M4Params {
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        gs2,
                    }),
                );
                return;
            }
        }
        let params = GroupedNvfp44rParams {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            gs2,
        };
        let gx_4r = (o_rank as u32).div_ceil(16);
        let gx_2r = (o_rank as u32).div_ceil(8);
        let x_stride = o_groups * group_in;
        let y_stride = o_groups * o_rank;
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.grouped_4r_bf16[7],
                (gx_2r, full as u32, o_groups as u32),
                (128, 1, 1),
                &[x, w, sc, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * x_stride * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * y_stride * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.grouped_4r_bf16[rem - 1],
                (gx_4r, 1, o_groups as u32),
                (128, 1, 1),
                &[x_rem, w, sc, y_rem],
                Some(&params),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused NVFP4 Gate+Up+SwiGLU BLAS ABI (x, y, m, n, k)"
    )]
    pub(super) fn gate_up_swiglu_2r_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w1: (&MetalBuffer, u64),
        s1: (&MetalBuffer, u64),
        gs1: f32,
        w3: (&MetalBuffer, u64),
        s3: (&MetalBuffer, u64),
        gs3: f32,
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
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
                    Some(&Nvfp4GateUpM4Params {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        gs1,
                        gs3,
                        limit: eff_limit,
                    }),
                );
                return;
            }
        }
        let params = Nvfp4GateUpParams {
            n: n as u32,
            k: k as u32,
            gs1,
            gs3,
            limit: eff_limit,
        };
        let gx = (n as u32).div_ceil(8);
        let full = m / 8;
        let rem = m % 8;
        if full > 0 {
            cmd.dispatch(
                &self.gate_up_2r_bf16[7],
                (gx, full as u32, 1),
                (128, 1, 1),
                &[x, w1, s1, w3, s3, y],
                Some(&params),
            );
        }
        if rem > 0 {
            let row_off = full * 8;
            let x_rem = (x.0, x.1 + (row_off * k * size_of::<u16>()) as u64);
            let y_rem = (y.0, y.1 + (row_off * n * size_of::<u16>()) as u64);
            cmd.dispatch(
                &self.gate_up_2r_bf16[rem - 1],
                (gx, 1, 1),
                (128, 1, 1),
                &[x_rem, w1, s1, w3, s3, y_rem],
                Some(&params),
            );
        }
    }
}
