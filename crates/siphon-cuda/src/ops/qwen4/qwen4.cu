// CUDA kernels for Qwen 4 MoE (`qwen4_moe`):
// - Token embedding gather + 4-stream hyper-connection expansion
// - Gemma-style 1-centered grouped RMSNorm (`(1 + w) * norm(x)`)
// - 4-stream Gated Residual Hyper-Connections (HC) mix & broadcast-inject
// - Per-Layer N-gram Embedding (PLE): n-gram hashing + UVA FP8 gather from pinned host RAM,
//   dot-product sqrt-signed gating, dilated causal depthwise conv1d + residual add
// - Gated DeltaNet: causal depthwise conv1d + SiLU, register-resident F32 gated delta rule
//   recurrence (exact for both decode B=1 and chunked prefill), gated RMSNorm (`sigmoid`/`silu`)
// - Qwen Sparse Attention (QSA): Q/gate split + QK norm + partial RoPE + KV cache store,
//   4-token group indexer compression + exact radix top-k group selection, dense & sparse
//   causal GQA + fused sigmoid output gate
// - Qwen4 MoE: top-k softmax router, shared-expert SwiGLU, ModelOpt NVFP4 routed experts
//   (decode B=1 and expert-grouped prefill)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "arch.cuh"
#include "pdl.cuh"
#include "ptx_common.cuh"
#include "quant_common.cuh"
#include "race.cuh"

namespace {

using siphon_quant::e2m1x2_to_float2;
using siphon_quant::e4m3x2_to_float2;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ float round_bf16_f32(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
    const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
    const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 packed, float (&v)[8]) {
    v[0] = bf16_lo(packed.x);
    v[1] = bf16_hi(packed.x);
    v[2] = bf16_lo(packed.y);
    v[3] = bf16_hi(packed.y);
    v[4] = bf16_lo(packed.z);
    v[5] = bf16_hi(packed.z);
    v[6] = bf16_lo(packed.w);
    v[7] = bf16_hi(packed.w);
}

__device__ __forceinline__ uint4 pack_bf16x8_f32(const float (&v)[8]) {
    return make_uint4(pack_bf16x2_f32(v[0], v[1]), pack_bf16x2_f32(v[2], v[3]),
                      pack_bf16x2_f32(v[4], v[5]), pack_bf16x2_f32(v[6], v[7]));
}

__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf_fast(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
    return siphon_quant::e4m3_to_f32(bits);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double block_sum_1024_f64(double v, double* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double tot = smem[lane];
        tot = warp_sum_f64(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint32_t block_sum_1024_u32(uint32_t v, uint32_t* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_u32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t tot = smem[lane];
        tot = warp_sum_u32(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    acc = fmaf(bf16_lo(a.x), bf16_lo(b.x), acc);
    acc = fmaf(bf16_hi(a.x), bf16_hi(b.x), acc);
    acc = fmaf(bf16_lo(a.y), bf16_lo(b.y), acc);
    acc = fmaf(bf16_hi(a.y), bf16_hi(b.y), acc);
    acc = fmaf(bf16_lo(a.z), bf16_lo(b.z), acc);
    acc = fmaf(bf16_hi(a.z), bf16_hi(b.z), acc);
    acc = fmaf(bf16_lo(a.w), bf16_lo(b.w), acc);
    acc = fmaf(bf16_hi(a.w), bf16_hi(b.w), acc);
    return acc;
}

__device__ __forceinline__ void cp_async16_cg_w(void* dst, const void* src, uint64_t pol) {
#if SIPHON_SM89
    siphon_ptx::cp_async16_cg_evict(dst, src, pol);
#else
    (void)pol;
    siphon_ptx::cp_async16_cg(dst, src);
#endif
}

__device__ __forceinline__ uint4 load_weight_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_weight_u4_evict(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 load_kv_u4_evict_256b(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 load_kv_u4_evict(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 load_kv_u2_evict(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t f32_to_e2m1_code(float y) {
    const float a = fabsf(y);
    const uint32_t c = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                       uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) +
                       uint32_t(a > 5.0f);
    return isnan(y) ? 7u : (c | ((__float_as_uint(y) >> 31) << 3));
}

__device__ __forceinline__ uint8_t pack_e2m1x2_f32(float lo, float hi) {
#if SIPHON_SM89
    return static_cast<uint8_t>(f32_to_e2m1_code(lo) | (f32_to_e2m1_code(hi) << 4));
#else
    uint32_t b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(b);
#endif
}

__device__ __forceinline__ uint2 e2m1x8_to_e4m3x8(uint32_t w) {
    // Bit-exact E2M1x8 -> E4M3x8 using 4 PRMT instructions (0 branches, 0 memory):
    // magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> E4M3 {0x00,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c}.
    using siphon_quant::prmt_b32;
    const uint32_t mag = w & 0x77777777u;
    const uint32_t up = w << 4;
    const uint32_t sign0 = prmt_b32(up, w, 0x5140u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, w, 0x7362u) & 0x80808080u;
    const uint32_t e0 = prmt_b32(0x3c383000u, 0x4c484440u, mag) | sign0;
    const uint32_t e1 = prmt_b32(0x3c383000u, 0x4c484440u, mag >> 16) | sign1;
    return make_uint2(e0, e1);
}

__device__ __forceinline__ uint4 e2m1x16_to_e4m3x16(uint2 w) {
    const uint2 lo = e2m1x8_to_e4m3x8(w.x);
    const uint2 hi = e2m1x8_to_e4m3x8(w.y);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 load_weight_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 load_weight_u2_evict(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u16(void* p, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Per-head FP8 E4M3 GDN recurrent state layout (`128x128` uint8 data + `128` FP32 v-col scales).
constexpr uint64_t kGdnFp8HeadBytes = 128ull * 128ull + 128ull * sizeof(float);  // 16,896 B

// Guard against subnormal scales where `1.0f / sc` would overflow to `+inf` and poison zeros to NaN.
__device__ __forceinline__ float gdn_fp8_col_scale(float col_max) {
    return (col_max > 1e-30f) ? (col_max * (1.0f / 448.0f)) : 0.0f;
}

__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float2 unpack_e4m3x2_scaled(uint16_t raw, float s0, float s1) {
    const float2 v = e4m3x2_to_float2(raw);
    return make_float2(v.x * s0, v.y * s1);
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f32(float a, float b, float c, float d) {
    const uint32_t lo = pack_e4m3x2_f32(a, b);
    const uint32_t hi = pack_e4m3x2_f32(c, d);
    return lo | (hi << 16);
}

__device__ __forceinline__ float4 unpack_e4m3x4_scaled(uint32_t raw, float4 sc) {
    const float2 lo = e4m3x2_to_float2(raw & 0xffffu);
    const float2 hi = e4m3x2_to_float2(raw >> 16);
    return make_float4(lo.x * sc.x, lo.y * sc.y, hi.x * sc.z, hi.y * sc.w);
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

template <bool kBf16>
__device__ __forceinline__ float unpack_state1(uint16_t raw) {
    if constexpr (kBf16) {
        return bf16_to_f32(__ushort_as_bfloat16(raw));
    } else {
        return __half2float(__ushort_as_half(raw));
    }
}

template <bool kBf16>
__device__ __forceinline__ float round_state1(float v) {
    if constexpr (kBf16) {
        return bf16_to_f32(f32_to_bf16(v));
    } else {
        return __half2float(__float2half_rn(v));
    }
}

template <bool kBf16>
__device__ __forceinline__ float2 unpack_state2(uint32_t raw) {
    if constexpr (kBf16) {
        return make_float2(bf16_lo(raw), bf16_hi(raw));
    } else {
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    }
}

template <bool kBf16>
__device__ __forceinline__ uint32_t pack_state2(float a, float b) {
    if constexpr (kBf16) {
        return pack_bf16x2_f32(a, b);
    } else {
        const __half2 h = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ float dot16_e4m3_bf16(const uint32_t* xp, uint4 wv) {
    float acc = 0.0f;
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
        const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
        acc = fmaf(bf16_lo(xp[j * 2]), f0.x, acc);
        acc = fmaf(bf16_hi(xp[j * 2]), f0.y, acc);
        acc = fmaf(bf16_lo(xp[j * 2 + 1]), f1.x, acc);
        acc = fmaf(bf16_hi(xp[j * 2 + 1]), f1.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < 8 ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ int mrope_pair_pos(int i, int pt, int ph, int pw) {
    // Qwen 4 interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`, rotary_dim = 64 -> 32 pairs):
    //   H: i % 3 == 1             (11 pairs: 1, 4, ..., 31)
    //   W: i % 3 == 2 && i < 30   (10 pairs: 2, 5, ..., 29)
    //   T: otherwise              (11 pairs: 0, 3, ..., 30)
    const int rem = i % 3;
    if (rem == 1) return ph;
    if (rem == 2 && i < 30) return pw;
    return pt;
}

__device__ __forceinline__ void apply_partial_rope_64(float* x_rot, int pos, float rope_theta) {
    // Rotates indices [0..64): pair (i, i + 32) for i in 0..32 with inv_freq = theta^(-2i/64).
    // Uses F64 angle + sincos to preserve exact phase up to 1M+ token positions.
    const int i = threadIdx.x;
    if (i < 32) {
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 64.0);
        double sd, cd;
        sincos(static_cast<double>(pos) * inv_freq, &sd, &cd);
        const float s = static_cast<float>(sd);
        const float c = static_cast<float>(cd);
        const float x0 = x_rot[i];
        const float x1 = x_rot[i + 32];
        x_rot[i] = fmaf(x0, c, -x1 * s);
        x_rot[i + 32] = fmaf(x1, c, x0 * s);
    }
}

__device__ __forceinline__ void apply_partial_mrope_64(float* x_rot, int pt, int ph, int pw,
                                                       float rope_theta) {
    const int i = threadIdx.x;
    if (i < 32) {
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 64.0);
        const int p = mrope_pair_pos(i, pt, ph, pw);
        double sd, cd;
        sincos(static_cast<double>(p) * inv_freq, &sd, &cd);
        const float s = static_cast<float>(sd);
        const float c = static_cast<float>(cd);
        const float x0 = x_rot[i];
        const float x1 = x_rot[i + 32];
        x_rot[i] = fmaf(x0, c, -x1 * s);
        x_rot[i + 32] = fmaf(x1, c, x0 * s);
    }
}

// Scatters `[count, hidden]` BF16 visual embeddings into all `hc_count` hyper-connection streams
// of `hyper[(dst_row..dst_row + count), 0..hc_count, hidden]` (or into a flat `[rows, hidden]`
// buffer such as `mtp.embed_in` when `hc_count == 1`).
// Grid: (count, 1, 1), Block: 256 (`hidden` must be a multiple of 8).
extern "C" __global__ void qwen4_scatter_hyper(const __nv_bfloat16* __restrict__ src,
                                               __nv_bfloat16* __restrict__ dst, int dst_row,
                                               int count, int hidden, int hc_count) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= count) return;
    const int vec8 = hidden >> 3;
    const uint4* s_row = reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(r) * hidden);
    for (int i = static_cast<int>(threadIdx.x); i < vec8; i += static_cast<int>(blockDim.x)) {
        const uint4 v = s_row[i];
        for (int s = 0; s < hc_count; ++s) {
            const uint64_t out_off =
                (static_cast<uint64_t>(dst_row + r) * hc_count + s) * hidden;
            reinterpret_cast<uint4*>(dst + out_off)[i] = v;
        }
    }
}

__device__ __forceinline__ uint4 e2m1x8_to_bf16x8(uint32_t w) {
    // Bit-exact E2M1x8 -> BF16x8 (top 16 bits of IEEE-754 F32) using full-rate INT32 PRMT/LOP3
    // with ZERO slow F2F.F32.F16 conversion instructions on both Ada (sm_89) and Blackwell.
    // Magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> BF16 hi bytes {00,3f,3f,3f,40,40,40,40}
    // and lo bytes {00,00,80,c0,00,40,80,c0}.
    using siphon_quant::prmt_b32;
    const uint32_t mag = w & 0x77777777u;
    const uint32_t up = w << 4;
    const uint32_t sign0 = prmt_b32(up, w, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, w, 0xfbeau) & 0x80808080u;
    const uint32_t hi0 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag) | sign0;
    const uint32_t lo0 = prmt_b32(0xc0800000u, 0xc0804000u, mag);
    const uint32_t hi1 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag >> 16) | sign1;
    const uint32_t lo1 = prmt_b32(0xc0800000u, 0xc0804000u, mag >> 16);
    return make_uint4(prmt_b32(lo0, hi0, 0x5140u), prmt_b32(lo0, hi0, 0x7362u),
                      prmt_b32(lo1, hi1, 0x5140u), prmt_b32(lo1, hi1, 0x7362u));
}

__device__ __forceinline__ void e4m3x2_bf16_pairs(uint32_t bits, uint32_t& lo_pair,
                                                  uint32_t& hi_pair) {
    const uint32_t pair = siphon_quant::e4m3x2_to_bf16x2(bits);
    const uint32_t lo = pair & 0xffffu;
    const uint32_t hi = pair >> 16;
    lo_pair = lo | (lo << 16);
    hi_pair = hi | (hi << 16);
}

#if SIPHON_SM89
__device__ __forceinline__ uint4 e2m1x8_to_bf16x8_sm89(uint32_t w) {
    return e2m1x8_to_bf16x8(w);
}
#endif

__device__ __forceinline__ float dot16_e2m1_bf16(const uint32_t* x_bf16x2, const uint32_t w0,
                                                 const uint32_t w1) {
    // 16 values = 8 packed E2M1 bytes (w0, w1) dotted with 16 BF16 values (2 x LDS.128 uint4)
    // using 4-way ILP accumulators (4x shorter FMA latency chain vs single serial chain).
    const uint4 x0 = reinterpret_cast<const uint4*>(x_bf16x2)[0];
    const uint4 x1 = reinterpret_cast<const uint4*>(x_bf16x2)[1];
#if SIPHON_SM89
    const uint4 bw0 = e2m1x8_to_bf16x8_sm89(w0);
    float a0 = fmaf(bf16_lo(x0.x), bf16_lo(bw0.x), 0.0f);
    float a1 = fmaf(bf16_hi(x0.x), bf16_hi(bw0.x), 0.0f);
    float a2 = fmaf(bf16_lo(x0.y), bf16_lo(bw0.y), 0.0f);
    float a3 = fmaf(bf16_hi(x0.y), bf16_hi(bw0.y), 0.0f);
    a0 = fmaf(bf16_lo(x0.z), bf16_lo(bw0.z), a0);
    a1 = fmaf(bf16_hi(x0.z), bf16_hi(bw0.z), a1);
    a2 = fmaf(bf16_lo(x0.w), bf16_lo(bw0.w), a2);
    a3 = fmaf(bf16_hi(x0.w), bf16_hi(bw0.w), a3);

    const uint4 bw1 = e2m1x8_to_bf16x8_sm89(w1);
    a0 = fmaf(bf16_lo(x1.x), bf16_lo(bw1.x), a0);
    a1 = fmaf(bf16_hi(x1.x), bf16_hi(bw1.x), a1);
    a2 = fmaf(bf16_lo(x1.y), bf16_lo(bw1.y), a2);
    a3 = fmaf(bf16_hi(x1.y), bf16_hi(bw1.y), a3);
    a0 = fmaf(bf16_lo(x1.z), bf16_lo(bw1.z), a0);
    a1 = fmaf(bf16_hi(x1.z), bf16_hi(bw1.z), a1);
    a2 = fmaf(bf16_lo(x1.w), bf16_lo(bw1.w), a2);
    a3 = fmaf(bf16_hi(x1.w), bf16_hi(bw1.w), a3);
    return (a0 + a1) + (a2 + a3);
#else
    const float2 w00 = e2m1x2_to_float2(w0 & 0xffu);
    const float2 w01 = e2m1x2_to_float2((w0 >> 8) & 0xffu);
    const float2 w02 = e2m1x2_to_float2((w0 >> 16) & 0xffu);
    const float2 w03 = e2m1x2_to_float2(w0 >> 24);
    const float2 w10 = e2m1x2_to_float2(w1 & 0xffu);
    const float2 w11 = e2m1x2_to_float2((w1 >> 8) & 0xffu);
    const float2 w12 = e2m1x2_to_float2((w1 >> 16) & 0xffu);
    const float2 w13 = e2m1x2_to_float2(w1 >> 24);

    float a0 = fmaf(bf16_lo(x0.x), w00.x, 0.0f);
    float a1 = fmaf(bf16_hi(x0.x), w00.y, 0.0f);
    float a2 = fmaf(bf16_lo(x0.y), w01.x, 0.0f);
    float a3 = fmaf(bf16_hi(x0.y), w01.y, 0.0f);
    a0 = fmaf(bf16_lo(x0.z), w02.x, a0);
    a1 = fmaf(bf16_hi(x0.z), w02.y, a1);
    a2 = fmaf(bf16_lo(x0.w), w03.x, a2);
    a3 = fmaf(bf16_hi(x0.w), w03.y, a3);
    a0 = fmaf(bf16_lo(x1.x), w10.x, a0);
    a1 = fmaf(bf16_hi(x1.x), w10.y, a1);
    a2 = fmaf(bf16_lo(x1.y), w11.x, a2);
    a3 = fmaf(bf16_hi(x1.y), w11.y, a3);
    a0 = fmaf(bf16_lo(x1.z), w12.x, a0);
    a1 = fmaf(bf16_hi(x1.z), w12.y, a1);
    a2 = fmaf(bf16_lo(x1.w), w13.x, a2);
    a3 = fmaf(bf16_hi(x1.w), w13.y, a3);
    return (a0 + a1) + (a2 + a3);
#endif
}

__device__ __forceinline__ void mma_fp8_f16_init_sm89(uint32_t& h0, uint32_t& h1,
                                                      const uint32_t (&a)[4], uint32_t b0,
                                                      uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_init(h0, h1, a, b0, b1);
}

__device__ __forceinline__ void mma_fp8_f16_acc_sm89(uint32_t& h0, uint32_t& h1,
                                                     const uint32_t (&a)[4], uint32_t b0,
                                                     uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_acc(h0, h1, a, b0, b1);
}

__device__ __forceinline__ void mma_f16_m16n8k16_init_sm89(uint32_t& h0, uint32_t& h1, uint32_t a0,
                                                           uint32_t a1, uint32_t a2, uint32_t a3,
                                                           uint32_t b0, uint32_t b1) {
    const uint32_t zero = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, "
        "{%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

__device__ __forceinline__ void mma_f16_m16n8k16_acc_sm89(uint32_t& h0, uint32_t& h1, uint32_t a0,
                                                          uint32_t a1, uint32_t a2, uint32_t a3,
                                                          uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, "
        "{%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_scaled_sm89(uint32_t pair16, __half2 scale_h2) {
    const uint32_t u = siphon_quant::e4m3x2_to_f16x2(pair16);
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&u), scale_h2);
    return *reinterpret_cast<const uint32_t*>(&prod);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_scaled_sm89(uint32_t pair, float scale) {
    const __half2 h = __floats2half2_rn(bf16_lo(pair) * scale, bf16_hi(pair) * scale);
    return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Embedding gather + 4-stream hyper-connection expansion
// ---------------------------------------------------------------------------

// Gathers `embed[token_ids[r], d]` from mapped host memory ONCE per row with vectorized
// 16-byte (`uint4`) loads when `hidden % 8 == 0`, and repeats across all `hc_count` streams.
// Grid: (rows, ceil((hidden / 8) / 256)) when aligned, else (rows, ceil(hc_count * hidden / 256)), Block: 256.
extern "C" __global__ void qwen4_embed_repeat(const __nv_bfloat16* __restrict__ embed,
                                              const uint32_t* __restrict__ token_ids,
                                              __nv_bfloat16* __restrict__ out, int rows,
                                              int hidden, int hc_count) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint64_t tok = token_ids[r];
    if ((hidden & 7) == 0) {
        const int vec8 = hidden >> 3;
        const int v = blockIdx.y * blockDim.x + threadIdx.x;
        if (v >= vec8) return;
        const uint4 val = reinterpret_cast<const uint4*>(embed + tok * hidden)[v];
        const uint64_t row_base = static_cast<uint64_t>(r) * hc_count * hidden;
        for (int s = 0; s < hc_count; ++s) {
            reinterpret_cast<uint4*>(out + row_base + static_cast<uint64_t>(s) * hidden)[v] = val;
        }
        return;
    }
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int hc_hidden = hc_count * hidden;
    if (idx >= hc_hidden) return;
    const int d = idx % hidden;
    out[static_cast<uint64_t>(r) * hc_hidden + idx] = embed[tok * hidden + d];
}

// Gathers `embed[token_ids[r], d]` from mapped host memory without HC expansion (for MTP).
// Grid: (rows, ceil(hidden / 256)), Block: 256.
extern "C" __global__ void qwen4_embed_only(const __nv_bfloat16* __restrict__ embed,
                                            const uint32_t* __restrict__ token_ids,
                                            __nv_bfloat16* __restrict__ out, int rows,
                                            int hidden) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows || d >= hidden) return;
    const uint64_t tok = token_ids[r];
    out[static_cast<uint64_t>(r) * hidden + d] = embed[tok * hidden + d];
}

// Fuses MTP projected hidden streams (`[rows, hc_count, hidden]`) with projected token embedding
// (`[rows, hidden]`): `out[r, s, d] = bf16(h_proj[r, s, d] + e_proj[r, d])`.
// Grid: (rows, ceil(hc_count * hidden / 256)), Block: 256.
extern "C" __global__ void qwen4_mtp_fuse_add(const __nv_bfloat16* __restrict__ h_proj,
                                              const __nv_bfloat16* __restrict__ e_proj,
                                              __nv_bfloat16* __restrict__ out, int rows,
                                              int hidden, int hc_count) {
    const int r = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int hc_hidden = hc_count * hidden;
    if (r >= rows || idx >= hc_hidden) return;
    const int d = idx % hidden;
    const uint64_t off = static_cast<uint64_t>(r) * hc_hidden + idx;
    const float hv = bf16_to_f32(h_proj[off]);
    const float ev = bf16_to_f32(e_proj[static_cast<uint64_t>(r) * hidden + d]);
    out[off] = f32_to_bf16(hv + ev);
}

namespace {

template <int R>
__device__ __forceinline__ void tiny_gemv_bf16_rows_impl(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, int n, int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= n) return;

    __shared__ float s_part[R][8];
    const int k_vec8 = k >> 3;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int i = tid; i < k_vec8; i += blockDim.x) {
        const uint4 wq = w_v4[i];
        const float w0 = bf16_lo(wq.x), w1 = bf16_hi(wq.x);
        const float w2 = bf16_lo(wq.y), w3 = bf16_hi(wq.y);
        const float w4 = bf16_lo(wq.z), w5 = bf16_hi(wq.z);
        const float w6 = bf16_lo(wq.w), w7 = bf16_hi(wq.w);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 xq = __ldg(&x_v4[r * k_vec8 + i]);
            float a = acc[r];
            a = fmaf(bf16_lo(xq.x), w0, a);
            a = fmaf(bf16_hi(xq.x), w1, a);
            a = fmaf(bf16_lo(xq.y), w2, a);
            a = fmaf(bf16_hi(xq.y), w3, a);
            a = fmaf(bf16_lo(xq.z), w4, a);
            a = fmaf(bf16_hi(xq.z), w5, a);
            a = fmaf(bf16_lo(xq.w), w6, a);
            a = fmaf(bf16_hi(xq.w), w7, a);
            acc[r] = a;
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) s_part[r][warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float tot = lane < 8 ? s_part[r][lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) {
                out[static_cast<uint64_t>(r) * n + row] = f32_to_bf16(tot);
            }
        }
    }
}

}  // namespace

// Fast small-N (`n <= 64`), small-batch (`rows in 1..=8`) BF16 GEMV for `hc.block_inject`
// (`[4, 8192]`), `gdn.in_proj_a/b` (`[32, 2048]`), and `moe.shared_expert_gate` (`[1, 2048]`).
// Produces bit-identical results across `rows = 1..=8` with ~6x lower latency than WMMA GEMM.
// Grid: n, Block: 256.
extern "C" __global__ void qwen4_tiny_gemv_bf16_rows(const __nv_bfloat16* __restrict__ w,
                                                     const __nv_bfloat16* __restrict__ x,
                                                     __nv_bfloat16* __restrict__ out, int rows,
                                                     int n, int k) {
    switch (rows) {
        case 1: tiny_gemv_bf16_rows_impl<1>(w, x, out, n, k); break;
        case 2: tiny_gemv_bf16_rows_impl<2>(w, x, out, n, k); break;
        case 3: tiny_gemv_bf16_rows_impl<3>(w, x, out, n, k); break;
        case 4: tiny_gemv_bf16_rows_impl<4>(w, x, out, n, k); break;
        case 5: tiny_gemv_bf16_rows_impl<5>(w, x, out, n, k); break;
        case 6: tiny_gemv_bf16_rows_impl<6>(w, x, out, n, k); break;
        case 7: tiny_gemv_bf16_rows_impl<7>(w, x, out, n, k); break;
        case 8: tiny_gemv_bf16_rows_impl<8>(w, x, out, n, k); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// 2. Gemma-style 1-centered grouped RMSNorm & Hyper-Connections
// ---------------------------------------------------------------------------

// `out = bf16((x_f32 * rsqrt(mean(x_f32^2) + eps)) * (1.0f + w_f32))`
// Grid: total_groups, Block: 256.

// In-place `down = bf16(silu(down / hc_count))` and optional `inj_w = 2 * sigmoid(inj / hc_count)`.
// Grid: ceil(rows * hc_lowrank / 256), Block: 256.
extern "C" __global__ void qwen4_hc_silu_div(__nv_bfloat16* __restrict__ down,
                                             const __nv_bfloat16* __restrict__ inj_logits,
                                             float* __restrict__ inj_w, int rows, int hc_lowrank,
                                             int hc_count) {
    pdl_trigger();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const int total_down = rows * hc_lowrank;
    if (idx < total_down) {
        down[idx] = f32_to_bf16(siluf(bf16_to_f32(down[idx]) * inv_hc));
    }
    if (inj_logits != nullptr && inj_w != nullptr) {
        const int total_inj = rows * hc_count;
        if (idx < total_inj) {
            inj_w[idx] = 2.0f * sigmoidf_fast(bf16_to_f32(inj_logits[idx]) * inv_hc);
        }
    }
}

// Fused sm_89 prefill `hc_silu_div` + per-row Ada FP8 quantization (`kSm89DenseMax = 1.125f`) for
// `hc_lowrank = 256, hc_count = 4`, plus optional `inj_w = 2 * sigmoid(inj_logits * 0.25f)`.
// Grid: rows, Block: 256.
extern "C" __global__ void qwen4_hc_silu_div_fp8_sm89(
    const __nv_bfloat16* __restrict__ down, const __nv_bfloat16* __restrict__ inj_logits,
    uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s_bytes, float* __restrict__ inj_w,
    int rows) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const float v = round_bf16_f32(siluf(bf16_to_f32(down[static_cast<uint64_t>(r) * 256 + tid]) * 0.25f));

    float mx = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float bm = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        }
        if (tid == 0) s_max[0] = bm;
    }
    __syncthreads();

    constexpr float kSm89DenseMax = 1.125f;
    const float amax = s_max[0];
    if (tid == 0) {
        reinterpret_cast<float*>(x_s_bytes)[r] = amax / kSm89DenseMax;
    }
    const float inv = (amax > 0.0f) ? __fdiv_rn(kSm89DenseMax, amax) : 0.0f;
    x_q[static_cast<uint64_t>(r) * 256 + tid] = __nv_fp8_e4m3(v * inv).__x;

    if (inj_logits != nullptr && inj_w != nullptr && tid < 4) {
        const uint64_t ioff = static_cast<uint64_t>(r) * 4 + tid;
        inj_w[ioff] = 2.0f * sigmoidf_fast(bf16_to_f32(inj_logits[ioff]) * 0.25f);
    }
}

// Fused prefill FP8 HC `input_mix_up` (`[rows, 256] @ [8192, 256]^T`) + `hc_mix`:
// eliminates 100% of `up_logits [rows, 8192]` DRAM write/read traffic (`5.56 GB` saved at L=2048).
// Pins `x_q[64, 256]` in SMEM once across all 4 streams and double-buffers `up_q[64, 128]` with
// `cp.async`, running native `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` on both
// Ada (`sm_89`, 660 TFLOP/s) and Blackwell (`sm_120a`, 838 TFLOP/s).
// Grid: (ceil(rows / 64), 32), Block: 128 (2x2 warps). Static SMEM: 32,768 B (3 CTAs/SM).
extern "C" __global__ __launch_bounds__(128, 3) void qwen4_hc_up_mix_prefill_fp8(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_s_bytes,
    const uint8_t* __restrict__ up_q, const float* __restrict__ up_s,
    const __nv_bfloat16* __restrict__ hyper_normed, __nv_bfloat16* __restrict__ mixed, int rows) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async16_cg_zfill;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::smem_addr;

    constexpr int kBm = 64;
    constexpr int kBn = 64;
    constexpr int kBk = 128;
    constexpr int kHidden = 2048;

    const int r_base = static_cast<int>(blockIdx.x) * kBm;
    const int d_base = static_cast<int>(blockIdx.y) * kBn;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..1
    const int wn = warp & 1;   // 0..1
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3

    __shared__ __align__(16) uint8_t smem_a[2][kBm * kBk];
    __shared__ __align__(16) uint8_t smem_b[2][kBn * kBk];

    auto swiz = [](int row, int chunk) -> int { return row * kBk + ((chunk ^ (row & 7)) << 4); };

    const int base_row = tid >> 3;  // 0..15
    const int chunk = tid & 7;      // 0..7
    const uint32_t sa_addr0 = smem_addr(smem_a[0]);
    const uint32_t sa_addr1 = smem_addr(smem_a[1]);
    const uint32_t sb_addr0 = smem_addr(smem_b[0]);
    const uint32_t sb_addr1 = smem_addr(smem_b[1]);

    auto load_a = [&](int k_st, uint32_t dst_base) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = base_row + i * 16;
            const int gr = r_base + row;
            const bool live = gr < rows;
            const uint8_t* src =
                x_q + static_cast<uint64_t>(live ? gr : 0) * 256 + k_st * kBk + chunk * 16;
            cp_async16_cg_zfill(dst_base + swiz(row, chunk), src, live ? 16 : 0);
        }
    };

    auto load_b = [&](int b_idx, int s, int k_st) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = base_row + i * 16;
            const uint8_t* src =
                up_q + static_cast<uint64_t>(s * kHidden + d_base + row) * 256 + k_st * kBk +
                chunk * 16;
            cp_async16_cg(smem_b[b_idx] + swiz(row, chunk), src);
        }
    };

    // Pin all of x_q[64, 256] once + prefetch stream 0 k_stage 0.
    load_a(0, sa_addr0);
    load_a(1, sa_addr1);
    load_b(0, 0, 0);
    cp_async_commit();

    const float* x_s = reinterpret_cast<const float*>(x_s_bytes);
    float x_sc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = r_base + wm * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        x_sc[mi][0] = (r0 < rows) ? __ldg(x_s + r0) : 0.0f;
        x_sc[mi][1] = (r1 < rows) ? __ldg(x_s + r1) : 0.0f;
    }

    float mix_acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            mix_acc[mi][ni][0] = 0.0f;
            mix_acc[mi][ni][1] = 0.0f;
            mix_acc[mi][ni][2] = 0.0f;
            mix_acc[mi][ni][3] = 0.0f;
        }
    }

    const int a_row = wm * 32 + (lane & 15);
    const int b_row = wn * 32 + (lane & 7) + ((lane >> 4) * 8);

    auto run_stage = [&](uint32_t sa_base, uint32_t sb_base, uint32_t (&hacc)[2][4][2]) {
        uint32_t af[2][4];
        uint32_t bf[4][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int a_ch = 2 * kk + (lane >> 4);
            const int b_ch = 2 * kk + ((lane >> 3) & 1);
            ldmatrix_x4(af[0], sa_base + swiz(a_row, a_ch));
            ldmatrix_x4(af[1], sa_base + swiz(a_row + 16, a_ch));
#pragma unroll
            for (int nj = 0; nj < 4; nj += 2) {
                uint32_t r[4];
                ldmatrix_x4(r, sb_base + swiz(b_row + nj * 8, b_ch));
                bf[nj][0] = r[0];
                bf[nj][1] = r[1];
                bf[nj + 1][0] = r[2];
                bf[nj + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kk == 0) {
                        mma_fp8_f16_init_sm89(hacc[mi][ni][0], hacc[mi][ni][1], af[mi], bf[ni][0],
                                              bf[ni][1]);
                    } else {
                        mma_fp8_f16_acc_sm89(hacc[mi][ni][0], hacc[mi][ni][1], af[mi], bf[ni][0],
                                             bf[ni][1]);
                    }
                }
            }
        }
    };

#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        // Stage k_st = 0 (smem_a[0], smem_b[0]); overlap load of (s, k_st=1) into smem_b[1].
        cp_async_wait<0>();
        __syncthreads();
        load_b(1, s, 1);
        cp_async_commit();

        uint32_t hacc0[2][4][2];
        run_stage(sa_addr0, sb_addr0, hacc0);

        float up_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float2 f0 =
                    __half22float2(*reinterpret_cast<const __half2*>(&hacc0[mi][ni][0]));
                const float2 f1 =
                    __half22float2(*reinterpret_cast<const __half2*>(&hacc0[mi][ni][1]));
                up_acc[mi][ni][0] = f0.x;
                up_acc[mi][ni][1] = f0.y;
                up_acc[mi][ni][2] = f1.x;
                up_acc[mi][ni][3] = f1.y;
            }
        }

        // Stage k_st = 1 (smem_a[1], smem_b[1]); overlap load of (s+1, k_st=0) into smem_b[0].
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1 < 4) {
            load_b(0, s + 1, 0);
            cp_async_commit();
        }

        uint32_t hacc1[2][4][2];
        run_stage(sa_addr1, sb_addr1, hacc1);

        // Fused epilogue for stream `s` (overlapped with next stream's cp.async!).
        const float* up_s_stream = up_s + s * kHidden;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = d_base + wn * 32 + ni * 8 + 2 * t;
            const float ws0 = __ldg(up_s_stream + c0);
            const float ws1 = __ldg(up_s_stream + c0 + 1);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float2 f0 =
                    __half22float2(*reinterpret_cast<const __half2*>(&hacc1[mi][ni][0]));
                const float2 f1 =
                    __half22float2(*reinterpret_cast<const __half2*>(&hacc1[mi][ni][1]));
                const int r0 = r_base + wm * 32 + mi * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < rows) {
                    const uint32_t hn0 = *reinterpret_cast<const uint32_t*>(
                        hyper_normed + (static_cast<uint64_t>(r0) * 4 + s) * kHidden + c0);
                    const float u00 =
                        round_bf16_f32((up_acc[mi][ni][0] + f0.x) * x_sc[mi][0] * ws0);
                    const float u01 =
                        round_bf16_f32((up_acc[mi][ni][1] + f0.y) * x_sc[mi][0] * ws1);
                    mix_acc[mi][ni][0] = fmaf(sigmoidf_fast(u00), bf16_lo(hn0), mix_acc[mi][ni][0]);
                    mix_acc[mi][ni][1] = fmaf(sigmoidf_fast(u01), bf16_hi(hn0), mix_acc[mi][ni][1]);
                }
                if (r1 < rows) {
                    const uint32_t hn1 = *reinterpret_cast<const uint32_t*>(
                        hyper_normed + (static_cast<uint64_t>(r1) * 4 + s) * kHidden + c0);
                    const float u10 =
                        round_bf16_f32((up_acc[mi][ni][2] + f1.x) * x_sc[mi][1] * ws0);
                    const float u11 =
                        round_bf16_f32((up_acc[mi][ni][3] + f1.y) * x_sc[mi][1] * ws1);
                    mix_acc[mi][ni][2] = fmaf(sigmoidf_fast(u10), bf16_lo(hn1), mix_acc[mi][ni][2]);
                    mix_acc[mi][ni][3] = fmaf(sigmoidf_fast(u11), bf16_hi(hn1), mix_acc[mi][ni][3]);
                }
            }
        }
    }

    // Store `mixed[r, d] = bf16(0.25f * sum_s sigmoid(up[r, s, d]) * hyper_normed[r, s, d])`.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = r_base + wm * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = d_base + wn * 32 + ni * 8 + 2 * t;
            if (r0 < rows) {
                *reinterpret_cast<uint32_t*>(mixed + static_cast<uint64_t>(r0) * kHidden + c0) =
                    pack_bf16x2_f32(mix_acc[mi][ni][0] * 0.25f, mix_acc[mi][ni][1] * 0.25f);
            }
            if (r1 < rows) {
                *reinterpret_cast<uint32_t*>(mixed + static_cast<uint64_t>(r1) * kHidden + c0) =
                    pack_bf16x2_f32(mix_acc[mi][ni][2] * 0.25f, mix_acc[mi][ni][3] * 0.25f);
            }
        }
    }
}

namespace {

template <int R>
__device__ __forceinline__ void hc_down_fp8_rows_impl(
    const uint8_t* __restrict__ down_q, const float* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    __nv_bfloat16* __restrict__ down_out, float* __restrict__ inj_w_out, int lr, int hc_count,
    int hc_h, float (&s_red)[8][8]) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = row >= lr;
    if (is_inj && (inject_w == nullptr || (row - lr) >= hc_count)) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    const int k_vec8 = hc_h >> 3;
    const uint4* hn_v4 = reinterpret_cast<const uint4*>(hn);

    if (is_inj) {
        const uint4* w_v4 =
            reinterpret_cast<const uint4*>(inject_w + static_cast<uint64_t>(row - lr) * hc_h);
        if (hc_h == 8192) {
            // Preload all 4 BF16 weight chunks (read-only) before `pdl_wait()`.
            const uint4 wv0 = load_weight_u4(w_v4 + tid);
            const uint4 wv1 = load_weight_u4(w_v4 + tid + 256);
            const uint4 wv2 = load_weight_u4(w_v4 + tid + 512);
            const uint4 wv3 = load_weight_u4(w_v4 + tid + 768);
            pdl_wait();
            pdl_trigger();
            const uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = tid + j * 256;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 xv = hn_v4[static_cast<uint64_t>(r) * k_vec8 + v];
                    acc[r] = dot8_bf16_u4(xv, wvs[j], acc[r]);
                }
            }
        } else {
            pdl_wait();
            pdl_trigger();
            for (int v = tid; v < k_vec8; v += 256) {
                const uint4 wv = load_weight_u4(w_v4 + v);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 xv = hn_v4[static_cast<uint64_t>(r) * k_vec8 + v];
                    acc[r] = dot8_bf16_u4(xv, wv, acc[r]);
                }
            }
        }
    } else {
        const int k_vec16 = hc_h >> 4;
        const uint4* w_v4 =
            reinterpret_cast<const uint4*>(down_q + static_cast<uint64_t>(row) * hc_h);
        const float row_scale = __ldg(down_s + row);
        auto accum_chunk = [&](const uint4 wv, int v) {
            const float2 w00 = e4m3x2_to_float2(wv.x & 0xffffu);
            const float2 w01 = e4m3x2_to_float2(wv.x >> 16);
            const float2 w10 = e4m3x2_to_float2(wv.y & 0xffffu);
            const float2 w11 = e4m3x2_to_float2(wv.y >> 16);
            const float2 w20 = e4m3x2_to_float2(wv.z & 0xffffu);
            const float2 w21 = e4m3x2_to_float2(wv.z >> 16);
            const float2 w30 = e4m3x2_to_float2(wv.w & 0xffffu);
            const float2 w31 = e4m3x2_to_float2(wv.w >> 16);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint64_t xoff = static_cast<uint64_t>(r) * k_vec8 + static_cast<uint64_t>(v) * 2;
                const uint4 xa = hn_v4[xoff];
                const uint4 xb = hn_v4[xoff + 1];
                float a = acc[r];
                a = fmaf(bf16_lo(xa.x), w00.x, a);
                a = fmaf(bf16_hi(xa.x), w00.y, a);
                a = fmaf(bf16_lo(xa.y), w01.x, a);
                a = fmaf(bf16_hi(xa.y), w01.y, a);
                a = fmaf(bf16_lo(xa.z), w10.x, a);
                a = fmaf(bf16_hi(xa.z), w10.y, a);
                a = fmaf(bf16_lo(xa.w), w11.x, a);
                a = fmaf(bf16_hi(xa.w), w11.y, a);
                a = fmaf(bf16_lo(xb.x), w20.x, a);
                a = fmaf(bf16_hi(xb.x), w20.y, a);
                a = fmaf(bf16_lo(xb.y), w21.x, a);
                a = fmaf(bf16_hi(xb.y), w21.y, a);
                a = fmaf(bf16_lo(xb.z), w30.x, a);
                a = fmaf(bf16_hi(xb.z), w30.y, a);
                a = fmaf(bf16_lo(xb.w), w31.x, a);
                a = fmaf(bf16_hi(xb.w), w31.y, a);
                acc[r] = a;
            }
        };
        if (hc_h == 8192) {
            // Preload both FP8 weight chunks (read-only) before `pdl_wait()`.
            const uint4 wv0 = load_weight_u4(w_v4 + tid);
            const uint4 wv1 = load_weight_u4(w_v4 + tid + 256);
            pdl_wait();
            pdl_trigger();
            accum_chunk(wv0, tid);
            accum_chunk(wv1, tid + 256);
        } else {
            pdl_wait();
            pdl_trigger();
            for (int v = tid; v < k_vec16; v += 256) {
                accum_chunk(load_weight_u4(w_v4 + v), v);
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float ws = warp_sum(acc[r]);
            if (lane == 0) s_red[r][warp] = ws;
        }
        __syncthreads();

        if (warp == 0 && lane < R) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[lane][w];
            const float inv_hc = 1.0f / static_cast<float>(hc_count);
            const float v = bf16_to_f32(f32_to_bf16(sum * row_scale));
            down_out[lane * lr + row] = f32_to_bf16(siluf(v * inv_hc));
        }
        return;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) s_red[r][warp] = ws;
    }
    __syncthreads();

    if (warp == 0 && lane < R) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[lane][w];
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        const float v = bf16_to_f32(f32_to_bf16(sum));
        inj_w_out[lane * hc_count + (row - lr)] = 2.0f * sigmoidf_fast(v * inv_hc);
    }
}

}  // namespace

// Fused HC down projection (FP8 `[lr, hc_h]`) + optional BF16 `block_inject` (`[hc_count, hc_h]`)
// + `hc_silu_div` for small batches (`rows` in 1..=8).
// Launches `lr + hc_count` (= 260) CTAs of 256 threads at 3 CTAs/SM (66 regs, 256 B SMEM).
// Grid: lr + (inject_w ? hc_count : 0), Block: 256.
extern "C" __global__ void qwen4_hc_down_fp8_rows(
    const uint8_t* __restrict__ down_q, const float* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    __nv_bfloat16* __restrict__ down_out, float* __restrict__ inj_w_out, int rows, int lr,
    int hc_count, int hc_h) {
    __shared__ float s_red[8][8];
    switch (rows) {
        case 1: hc_down_fp8_rows_impl<1>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 2: hc_down_fp8_rows_impl<2>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 3: hc_down_fp8_rows_impl<3>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 4: hc_down_fp8_rows_impl<4>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 5: hc_down_fp8_rows_impl<5>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 6: hc_down_fp8_rows_impl<6>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 7: hc_down_fp8_rows_impl<7>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        case 8: hc_down_fp8_rows_impl<8>(down_q, down_s, inject_w, hn, down_out, inj_w_out, lr, hc_count, hc_h, s_red); break;
        default: break;
    }
}

namespace {

}  // namespace

// Tensor-Core split-K HC down projection (`[256, 8192]` FP8) + optional BF16 `block_inject`
// (`[4, 8192]`) for `rows` in `1..=8` (`rows`) or `9..=16` (`rows16`).
// Grid: (16 + (inject_w ? 1 : 0), 8), Block: 128 (4 warps).

// Fuses `sigmoid(up)` and mean across `hc_count` streams:
// `mixed[r, d] = bf16(mean_{s=0..hc_count-1}(sigmoid(up[r, s, d]) * hyper_normed[r, s, d]))`.
// Vectorized `uint4` (8 dims/thread) when `hidden % 8 == 0`.
// Grid: (rows, ceil((hidden / 8) / 256)) when aligned, else (rows, ceil(hidden / 256)), Block: 256.
extern "C" __global__ void qwen4_hc_mix(const __nv_bfloat16* __restrict__ up_logits,
                                        const __nv_bfloat16* __restrict__ hyper_normed,
                                        __nv_bfloat16* __restrict__ mixed, int rows, int hidden,
                                        int hc_count) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    pdl_trigger();
    const uint64_t row_base = static_cast<uint64_t>(r) * hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    if ((hidden & 7) == 0) {
        const int vec8 = hidden >> 3;
        const int v = blockIdx.y * blockDim.x + threadIdx.x;
        if (v >= vec8) return;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < hc_count; ++s) {
            const uint64_t s_off = row_base + static_cast<uint64_t>(s) * hidden;
            const uint4 uq = reinterpret_cast<const uint4*>(up_logits + s_off)[v];
            const uint4 hq = reinterpret_cast<const uint4*>(hyper_normed + s_off)[v];
            acc[0] = fmaf(sigmoidf_fast(bf16_lo(uq.x)), bf16_lo(hq.x), acc[0]);
            acc[1] = fmaf(sigmoidf_fast(bf16_hi(uq.x)), bf16_hi(hq.x), acc[1]);
            acc[2] = fmaf(sigmoidf_fast(bf16_lo(uq.y)), bf16_lo(hq.y), acc[2]);
            acc[3] = fmaf(sigmoidf_fast(bf16_hi(uq.y)), bf16_hi(hq.y), acc[3]);
            acc[4] = fmaf(sigmoidf_fast(bf16_lo(uq.z)), bf16_lo(hq.z), acc[4]);
            acc[5] = fmaf(sigmoidf_fast(bf16_hi(uq.z)), bf16_hi(hq.z), acc[5]);
            acc[6] = fmaf(sigmoidf_fast(bf16_lo(uq.w)), bf16_lo(hq.w), acc[6]);
            acc[7] = fmaf(sigmoidf_fast(bf16_hi(uq.w)), bf16_hi(hq.w), acc[7]);
        }
        auto pack = [](float a, float b) -> uint32_t {
            const __nv_bfloat16 lo = f32_to_bf16(a);
            const __nv_bfloat16 hi = f32_to_bf16(b);
            const uint16_t lo_u = *reinterpret_cast<const uint16_t*>(&lo);
            const uint16_t hi_u = *reinterpret_cast<const uint16_t*>(&hi);
            return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);
        };
        uint4 res;
        res.x = pack(acc[0] * inv_hc, acc[1] * inv_hc);
        res.y = pack(acc[2] * inv_hc, acc[3] * inv_hc);
        res.z = pack(acc[4] * inv_hc, acc[5] * inv_hc);
        res.w = pack(acc[6] * inv_hc, acc[7] * inv_hc);
        reinterpret_cast<uint4*>(mixed + static_cast<uint64_t>(r) * hidden)[v] = res;
        return;
    }
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const uint64_t off = row_base + static_cast<uint64_t>(s) * hidden + d;
        const float w = sigmoidf_fast(bf16_to_f32(up_logits[off]));
        acc = fmaf(w, bf16_to_f32(hyper_normed[off]), acc);
    }
    mixed[static_cast<uint64_t>(r) * hidden + d] = f32_to_bf16(acc * inv_hc);
}

// Fused `qwen4_hc_mix` that recomputes `bf16(hyper * inv_rms * (1 + norm_w))` on the fly so
// `qwen4_hc_inject_rms_norm_1p_prefill_mxfp8` can skip writing the 64 MiB `hyper_normed` buffer.
// 0-ULP bit-exact with `qwen4_hc_mix(up_logits, hyper_normed)`.
// Grid: (rows, ceil((hidden / 8) / 256)), Block: 256.
extern "C" __global__ void qwen4_hc_mix_from_hyper(
    const __nv_bfloat16* __restrict__ up_logits, const __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ norm_w, const float* __restrict__ inv_rms,
    __nv_bfloat16* __restrict__ mixed, int rows, int hidden, int hc_count, int weight_len) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    pdl_trigger();
    const uint64_t row_base = static_cast<uint64_t>(r) * hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const int vec8 = hidden >> 3;
    const int v = blockIdx.y * blockDim.x + threadIdx.x;
    if (v >= vec8) return;
    auto norm1 = [](float hv, float wv, float ir) -> float {
        return bf16_to_f32(f32_to_bf16(hv * ir * (1.0f + wv)));
    };
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < hc_count; ++s) {
        const uint64_t s_off = row_base + static_cast<uint64_t>(s) * hidden;
        const int w_base = static_cast<int>((static_cast<uint64_t>(s) * hidden) % weight_len);
        const float ir = inv_rms[static_cast<uint64_t>(r) * hc_count + s];
        const uint4 uq = reinterpret_cast<const uint4*>(up_logits + s_off)[v];
        const uint4 hq = reinterpret_cast<const uint4*>(hyper + s_off)[v];
        const uint4 wq = reinterpret_cast<const uint4*>(norm_w + w_base)[v];
        acc[0] = fmaf(sigmoidf_fast(bf16_lo(uq.x)), norm1(bf16_lo(hq.x), bf16_lo(wq.x), ir), acc[0]);
        acc[1] = fmaf(sigmoidf_fast(bf16_hi(uq.x)), norm1(bf16_hi(hq.x), bf16_hi(wq.x), ir), acc[1]);
        acc[2] = fmaf(sigmoidf_fast(bf16_lo(uq.y)), norm1(bf16_lo(hq.y), bf16_lo(wq.y), ir), acc[2]);
        acc[3] = fmaf(sigmoidf_fast(bf16_hi(uq.y)), norm1(bf16_hi(hq.y), bf16_hi(wq.y), ir), acc[3]);
        acc[4] = fmaf(sigmoidf_fast(bf16_lo(uq.z)), norm1(bf16_lo(hq.z), bf16_lo(wq.z), ir), acc[4]);
        acc[5] = fmaf(sigmoidf_fast(bf16_hi(uq.z)), norm1(bf16_hi(hq.z), bf16_hi(wq.z), ir), acc[5]);
        acc[6] = fmaf(sigmoidf_fast(bf16_lo(uq.w)), norm1(bf16_lo(hq.w), bf16_lo(wq.w), ir), acc[6]);
        acc[7] = fmaf(sigmoidf_fast(bf16_hi(uq.w)), norm1(bf16_hi(hq.w), bf16_hi(wq.w), ir), acc[7]);
    }
    auto pack = [](float a, float b) -> uint32_t {
        const __nv_bfloat16 lo = f32_to_bf16(a);
        const __nv_bfloat16 hi = f32_to_bf16(b);
        const uint16_t lo_u = *reinterpret_cast<const uint16_t*>(&lo);
        const uint16_t hi_u = *reinterpret_cast<const uint16_t*>(&hi);
        return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);
    };
    uint4 res;
    res.x = pack(acc[0] * inv_hc, acc[1] * inv_hc);
    res.y = pack(acc[2] * inv_hc, acc[3] * inv_hc);
    res.z = pack(acc[4] * inv_hc, acc[5] * inv_hc);
    res.w = pack(acc[6] * inv_hc, acc[7] * inv_hc);
    reinterpret_cast<uint4*>(mixed + static_cast<uint64_t>(r) * hidden)[v] = res;
}

// Residual broadcast-inject in place:
// `hyper[r, s, d] = bf16(hyper[r, s, d] + block_out[r, d] * inj_w[r, s])`.
// Grid: (rows, ceil(hc_count * hidden / 256)), Block: 256.

// Prefill fused HC residual inject + RMSNorm-1p + per-32 MXFP8 quantization + optional 4-row
// `block_inject` BF16 projection (`hidden == 2048`, `hc_count == 4`, `rows > 8`).
// Processes all 4 streams of row `r` in 1 CTA: reads `block_out[r]` ONCE (4x less reads),
// quantizes `hyper_normed[r, 0..4, 2048]` directly from registers into MXFP8 `(x_q, x_s)`
// (eliminating `[rows, 8192]` quantize_rows_mxfp8), and computes `next_inj_logits[r, 0..4]`
// directly from registers (eliminating `[rows, 8192] x [4, 8192]^T` BF16 GEMM).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_hc_inject_rms_norm_1p_prefill_mxfp8(
    __nv_bfloat16* __restrict__ hyper, const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inj_w, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ hyper_normed, float* __restrict__ inv_rms_out,
    uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s,
    const __nv_bfloat16* __restrict__ block_inject_w,
    __nv_bfloat16* __restrict__ next_inj_logits, int rows, int weight_len, float eps) {
    constexpr int kHidden = 2048;
    constexpr int kHc = 4;
    constexpr int kHcHidden = kHidden * kHc;  // 8192
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    __shared__ float smem[8];
    __shared__ float smem_inj[4][8];

    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
        const __nv_bfloat16 a = f32_to_bf16(lo);
        const __nv_bfloat16 b = f32_to_bf16(hi);
        const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);
        const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);
        return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);
    };
    auto pack_norm = [&](uint32_t xp, uint32_t wp, float inv_rms) -> uint32_t {
        return pack_bf16x2(bf16_lo(xp) * inv_rms * (1.0f + bf16_lo(wp)),
                           bf16_hi(xp) * inv_rms * (1.0f + bf16_hi(wp)));
    };
#if !SIPHON_SM89
    auto pack_fp8x4 = [](float a, float b, float c, float d, float inv) -> uint32_t {
        float v0 = __fmul_rn(a, inv), v1 = __fmul_rn(b, inv);
        float v2 = __fmul_rn(c, inv), v3 = __fmul_rn(d, inv);
        v0 = (v0 != v0) ? v0 : fminf(fmaxf(v0, -448.0f), 448.0f);
        v1 = (v1 != v1) ? v1 : fminf(fmaxf(v1, -448.0f), 448.0f);
        v2 = (v2 != v2) ? v2 : fminf(fmaxf(v2, -448.0f), 448.0f);
        v3 = (v3 != v3) ? v3 : fminf(fmaxf(v3, -448.0f), 448.0f);
        const uint32_t lo2 = static_cast<uint32_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
        const uint32_t hi2 = static_cast<uint32_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3));
        return lo2 | (hi2 << 16);
    };
#endif

    // Load `block_out[r, :]` ONCE for all 4 streams.
    const uint4 bq =
        reinterpret_cast<const uint4*>(block_out + static_cast<uint64_t>(r) * kHidden)[tid];
    const float b0 = bf16_lo(bq.x), b1 = bf16_hi(bq.x);
    const float b2 = bf16_lo(bq.y), b3 = bf16_hi(bq.y);
    const float b4 = bf16_lo(bq.z), b5 = bf16_hi(bq.z);
    const float b6 = bf16_lo(bq.w), b7 = bf16_hi(bq.w);

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t row_hc_base = static_cast<uint64_t>(r) * kHcHidden;
#if SIPHON_SM89
    uint4 res_s[kHc];
    float row_amax = 0.0f;
#endif

#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        const uint64_t h_base = row_hc_base + static_cast<uint64_t>(s) * kHidden;
        const int w_base = static_cast<int>((static_cast<uint64_t>(s) * kHidden) % weight_len);
        uint4* hv = reinterpret_cast<uint4*>(hyper + h_base);
        const uint4* wv = reinterpret_cast<const uint4*>(norm_w + w_base);
        uint4* ov = reinterpret_cast<uint4*>(hyper_normed + h_base);

        const float iw = inj_w[r * kHc + s];
        const uint4 hq = hv[tid];
        const uint4 ww = wv[tid];

        uint4 nh;
        nh.x = pack_bf16x2(fmaf(b0, iw, bf16_lo(hq.x)), fmaf(b1, iw, bf16_hi(hq.x)));
        nh.y = pack_bf16x2(fmaf(b2, iw, bf16_lo(hq.y)), fmaf(b3, iw, bf16_hi(hq.y)));
        nh.z = pack_bf16x2(fmaf(b4, iw, bf16_lo(hq.z)), fmaf(b5, iw, bf16_hi(hq.z)));
        nh.w = pack_bf16x2(fmaf(b6, iw, bf16_lo(hq.w)), fmaf(b7, iw, bf16_hi(hq.w)));
        hv[tid] = nh;

        const float a0 = bf16_lo(nh.x), a1 = bf16_hi(nh.x);
        const float a2 = bf16_lo(nh.y), a3 = bf16_hi(nh.y);
        const float a4 = bf16_lo(nh.z), a5 = bf16_hi(nh.z);
        const float a6 = bf16_lo(nh.w), a7 = bf16_hi(nh.w);
        float sum_sq = a0 * a0;
        sum_sq = fmaf(a1, a1, sum_sq);
        sum_sq = fmaf(a2, a2, sum_sq);
        sum_sq = fmaf(a3, a3, sum_sq);
        sum_sq = fmaf(a4, a4, sum_sq);
        sum_sq = fmaf(a5, a5, sum_sq);
        sum_sq = fmaf(a6, a6, sum_sq);
        sum_sq = fmaf(a7, a7, sum_sq);
        const float inv_rms =
            rsqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(kHidden) + eps);

        uint4 res;
        res.x = pack_norm(nh.x, ww.x, inv_rms);
        res.y = pack_norm(nh.y, ww.y, inv_rms);
        res.z = pack_norm(nh.z, ww.z, inv_rms);
        res.w = pack_norm(nh.w, ww.w, inv_rms);
        if (hyper_normed != nullptr) {
            ov[tid] = res;
        }
        if (inv_rms_out != nullptr && tid == 0) {
            inv_rms_out[static_cast<uint64_t>(r) * kHc + s] = inv_rms;
        }

        // Unpack BF16-rounded values so FP8/MXFP8 quantization and block_inject match standalone ops.
        const float f0 = bf16_lo(res.x), f1 = bf16_hi(res.x);
        const float f2 = bf16_lo(res.y), f3 = bf16_hi(res.y);
        const float f4 = bf16_lo(res.z), f5 = bf16_hi(res.z);
        const float f6 = bf16_lo(res.w), f7 = bf16_hi(res.w);

        if (x_q != nullptr) {
            const float local_amax =
                fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                      fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
#if SIPHON_SM89
            res_s[s] = res;
            row_amax = fmaxf(row_amax, local_amax);
#else
            float amax = local_amax;
            // 4 consecutive threads x 8 elems = 32 contiguous elements = 1 MXFP8 block.
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float raw = __fmul_rn(amax, 1.0f / 448.0f);
            const float min_scale = 0x1p-127f;
            int exponent = ((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23;
            exponent = raw <= min_scale ? 0 : min(exponent, 254);
            exponent = raw != raw ? 255 : exponent;
            const float scale = fmaxf(__int_as_float(exponent << 23), min_scale);
            float inverse = (exponent == 0) ? 0x1p127f : __frcp_rn(scale);
            inverse = (exponent == 255) ? 0.0f : inverse;

            uint2 q_out;
            q_out.x = pack_fp8x4(f0, f1, f2, f3, inverse);
            q_out.y = pack_fp8x4(f4, f5, f6, f7, inverse);
            reinterpret_cast<uint2*>(x_q + h_base)[tid] = q_out;
            if ((tid & 3) == 0) {
                x_s[(h_base >> 5) + (tid >> 2)] = static_cast<uint8_t>(exponent);
            }
#endif
        }

        if (block_inject_w != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 wj = reinterpret_cast<const uint4*>(
                    block_inject_w + static_cast<uint64_t>(j) * kHcHidden +
                    static_cast<uint64_t>(s) * kHidden)[tid];
                float acc = inj_acc[j];
                acc = fmaf(f0, bf16_lo(wj.x), acc);
                acc = fmaf(f1, bf16_hi(wj.x), acc);
                acc = fmaf(f2, bf16_lo(wj.y), acc);
                acc = fmaf(f3, bf16_hi(wj.y), acc);
                acc = fmaf(f4, bf16_lo(wj.z), acc);
                acc = fmaf(f5, bf16_hi(wj.z), acc);
                acc = fmaf(f6, bf16_lo(wj.w), acc);
                acc = fmaf(f7, bf16_hi(wj.w), acc);
                inj_acc[j] = acc;
            }
        }
    }

#if SIPHON_SM89
    if (x_q != nullptr) {
        // Per-row E4M3 quantization matching `linear_fp8.cu::quantize_row_fp8_dense`
        // (`kSm89DenseMax = 1.125f`, 1 F32 scale per row in `reinterpret_cast<float*>(x_s)[r]`).
        const int warp = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
        }
        if (lane == 0) smem[warp] = row_amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? smem[lane] : 0.0f;
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();
        const float amax = smem[0];
        constexpr float kSm89DenseMax = 1.125f;
        if (tid == 0) {
            reinterpret_cast<float*>(x_s)[r] = amax / kSm89DenseMax;
        }
        const float inv = (amax > 0.0f) ? __fdiv_rn(kSm89DenseMax, amax) : 0.0f;
        auto pack4_sm89 = [](uint32_t p0, uint32_t p1, float s_inv) -> uint32_t {
            const float2 f0 = make_float2(bf16_lo(p0) * s_inv, bf16_hi(p0) * s_inv);
            const float2 f1 = make_float2(bf16_lo(p1) * s_inv, bf16_hi(p1) * s_inv);
            const uint32_t lo2 =
                static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
            const uint32_t hi2 =
                static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
            return lo2 | (hi2 << 16);
        };
#pragma unroll
        for (int s = 0; s < kHc; ++s) {
            const uint64_t h_base = row_hc_base + static_cast<uint64_t>(s) * kHidden;
            const uint4 rs = res_s[s];
            reinterpret_cast<uint2*>(x_q + h_base)[tid] =
                make_uint2(pack4_sm89(rs.x, rs.y, inv), pack4_sm89(rs.z, rs.w, inv));
        }
    }
#endif

    if (block_inject_w != nullptr) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ws = warp_sum(inj_acc[j]);
            if (lane == 0) smem_inj[j][warp] = ws;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = ((smem_inj[tid][0] + smem_inj[tid][1]) +
                               (smem_inj[tid][2] + smem_inj[tid][3])) +
                              ((smem_inj[tid][4] + smem_inj[tid][5]) +
                               (smem_inj[tid][6] + smem_inj[tid][7]));
            next_inj_logits[static_cast<uint64_t>(r) * 4 + tid] = f32_to_bf16(tot);
        }
    }
}

// Fused HC `silu(down / 4)` + optional `inj_w = 2 * sigmoid(inj_logits / 4)` +
// `input_mix_up [4 * hidden, 256]` + `hc_mix` for `rows = 1..=8`, `hc_count = 4`, `hc_lowrank = 256`.
// Supports programmatic dependent launch (PDL): streams all 4 weight rows per warp before
// `pdl_wait()`, triggers the following projection, and runs all `rows` epilogues in parallel
// across lanes `0..rows-1`.
// Grid: ceil(hidden / 8), Block: 256 (8 warps, 1 warp per output dim `d`).
extern "C" __global__ void qwen4_hc_up_mix_bf16(
    const __nv_bfloat16* __restrict__ weight, const __nv_bfloat16* down,
    const __nv_bfloat16* inj_logits, const __nv_bfloat16* hyper_normed, float* inj_w,
    __nv_bfloat16* mixed, int rows, int hidden, int pdl) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp;
    const bool live = d < hidden;

    // Preload all 4 streams' 256-wide BF16 weight rows (1 uint4 per lane) before `pdl_wait()`.
    const uint64_t d_safe = static_cast<uint64_t>(live ? d : 0);
    const uint64_t h_u64 = static_cast<uint64_t>(hidden);
    const uint4 w0 = live ? load_weight_u4(weight + (0 * h_u64 + d_safe) * 256 + lane * 8)
                          : make_uint4(0, 0, 0, 0);
    const uint4 w1 = live ? load_weight_u4(weight + (1 * h_u64 + d_safe) * 256 + lane * 8)
                          : make_uint4(0, 0, 0, 0);
    const uint4 w2 = live ? load_weight_u4(weight + (2 * h_u64 + d_safe) * 256 + lane * 8)
                          : make_uint4(0, 0, 0, 0);
    const uint4 w3 = live ? load_weight_u4(weight + (3 * h_u64 + d_safe) * 256 + lane * 8)
                          : make_uint4(0, 0, 0, 0);

    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();

    __shared__ __align__(16) __nv_bfloat16 sdown[8][256];
    for (int r = 0; r < rows; ++r) {
        sdown[r][tid] = f32_to_bf16(siluf(bf16_to_f32(down[r * 256 + tid]) * 0.25f));
    }
    if (blockIdx.x == 0 && inj_logits != nullptr && inj_w != nullptr && tid < rows * 4) {
        inj_w[tid] = 2.0f * sigmoidf_fast(bf16_to_f32(inj_logits[tid]) * 0.25f);
    }
    __syncthreads();
    if (!live) return;

    float my_a0 = 0.0f, my_a1 = 0.0f, my_a2 = 0.0f, my_a3 = 0.0f;
    for (int r = 0; r < rows; ++r) {
        const uint4 xv = reinterpret_cast<const uint4*>(&sdown[r][0])[lane];
        const float a0 = warp_sum(dot8_bf16_u4(xv, w0, 0.0f));
        const float a1 = warp_sum(dot8_bf16_u4(xv, w1, 0.0f));
        const float a2 = warp_sum(dot8_bf16_u4(xv, w2, 0.0f));
        const float a3 = warp_sum(dot8_bf16_u4(xv, w3, 0.0f));
        if (lane == r) {
            my_a0 = a0;
            my_a1 = a1;
            my_a2 = a2;
            my_a3 = a3;
        }
    }

    if (lane < rows) {
        const int r = lane;
        const uint64_t row_base = static_cast<uint64_t>(r) * 4 * h_u64 + d_safe;
        float acc = 0.0f;
        acc = fmaf(sigmoidf_fast(bf16_to_f32(f32_to_bf16(my_a0))),
                   bf16_to_f32(hyper_normed[row_base + 0 * h_u64]), acc);
        acc = fmaf(sigmoidf_fast(bf16_to_f32(f32_to_bf16(my_a1))),
                   bf16_to_f32(hyper_normed[row_base + 1 * h_u64]), acc);
        acc = fmaf(sigmoidf_fast(bf16_to_f32(f32_to_bf16(my_a2))),
                   bf16_to_f32(hyper_normed[row_base + 2 * h_u64]), acc);
        acc = fmaf(sigmoidf_fast(bf16_to_f32(f32_to_bf16(my_a3))),
                   bf16_to_f32(hyper_normed[row_base + 3 * h_u64]), acc);
        mixed[static_cast<uint64_t>(r) * h_u64 + d_safe] = f32_to_bf16(acc * 0.25f);
    }
}

// ---------------------------------------------------------------------------
// 3. Per-Layer N-gram Embedding (PLE)
// ---------------------------------------------------------------------------

// Hashes bigrams & trigrams (ngram_size=3, 16 heads) and gathers FP8-E4M3 rows directly
// from mapped host memory `ple_table` (`[total_vocab, ple_head_dim]`).
// Grid: (rows, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_fp8(
    const uint8_t* __restrict__ ple_table, float ple_weight_scale,
    const uint32_t* __restrict__ token_ids, const int64_t* __restrict__ token_hist,
    const int64_t* __restrict__ multipliers, const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets, __nv_bfloat16* __restrict__ out,
    const int32_t* branch_parent_ptr, int rows, int heads_per_ngram, int ple_head_dim,
    int64_t eos_id) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= rows || h >= ngram_heads || d >= ple_head_dim) return;

    // Virtual token_history = [hist[0], hist[1], token_ids[0], ..., token_ids[rows - 1]].
    auto hist_at = [&](int idx) -> int64_t {
        return idx < 2 ? token_hist[idx] : static_cast<int64_t>(token_ids[idx - 2]);
    };
    const int p = r + 2;
    const int64_t t0 = hist_at(p);
    int64_t t1;
    int64_t t2;
    if (branch_parent_ptr != nullptr && r == rows - 1) {
        const int bp = branch_parent_ptr[0];
        t1 = hist_at(bp + 2);
        t2 = (t1 == eos_id) ? eos_id : hist_at(bp + 1);
    } else {
        t1 = hist_at(p - 1);
        t2 = (t1 == eos_id) ? eos_id : hist_at(p - 2);
    }

    const int64_t m0 = multipliers[0];
    const int64_t m1 = multipliers[1];
    const int64_t m2 = multipliers[2];
    int64_t mixed = (t0 * m0) ^ (t1 * m1);
    if (h >= heads_per_ngram) {
        mixed ^= (t2 * m2);
    }
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    const uint8_t fp8_byte = ple_table[row_id * ple_head_dim + d];
    const float val = e4m3_to_f32(fp8_byte) * ple_weight_scale;
    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        f32_to_bf16(val);
}

// Vectorized prefill PLE FP8 gather for `ple_head_dim == 128` (`rows > 8`): uses a capped
// grid-stride loop (e.g. 16 CTAs x 4 warps = 64 warps) so PCIe gather overlaps Layer 0 on
// `aux_stream` without stealing SM slots from Layer 0 GEMMs/GDN. Lane 0 computes the 64-bit
// hash/mod once per warp; all 32 lanes issue one coalesced 128B PCIe read (`uint32_t`) and
// one 256B BF16 store (`uint2`).
// Grid: (min(16, ceil(rows * ngram_heads / 4)), 1, 1), Block: 128 (4 warps).
extern "C" __global__ void qwen4_ple_gather_fp8_vec4(
    const uint8_t* __restrict__ ple_table, float ple_weight_scale,
    const uint32_t* __restrict__ token_ids, const int64_t* __restrict__ token_hist,
    const int64_t* __restrict__ multipliers, const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets, __nv_bfloat16* __restrict__ out, int rows,
    int heads_per_ngram, int64_t eos_id) {
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ngram_heads = 2 * heads_per_ngram;
    const int total_pairs = rows * ngram_heads;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_in_cta;
    const int stride_warps = static_cast<int>(gridDim.x) * 4;

    const int64_t m0 = multipliers[0];
    const int64_t m1 = multipliers[1];
    const int64_t m2 = multipliers[2];
    const int64_t h0 = token_hist[0];
    const int64_t h1 = token_hist[1];

    for (int pair = global_warp; pair < total_pairs; pair += stride_warps) {
        const int r = pair / ngram_heads;
        const int h = pair - r * ngram_heads;
        uint64_t row_id = 0;
        if (lane == 0) {
            auto hist_at = [&](int idx) -> int64_t {
                if (idx == 0) return h0;
                if (idx == 1) return h1;
                return static_cast<int64_t>(token_ids[idx - 2]);
            };
            const int p = r + 2;
            const int64_t t0 = hist_at(p);
            const int64_t t1 = hist_at(p - 1);
            const int64_t t2 = (t1 == eos_id) ? eos_id : hist_at(p - 2);

            int64_t mixed = (t0 * m0) ^ (t1 * m1);
            if (h >= heads_per_ngram) {
                mixed ^= (t2 * m2);
            }
            const int64_t mod = head_vocab_sizes[h];
            int64_t rem = mixed % mod;
            if (rem < 0) rem += mod;
            row_id = static_cast<uint64_t>(rem + head_offsets[h]);
        }
        row_id = __shfl_sync(0xffffffffu, row_id, 0);

        const uint32_t fp8_4 = reinterpret_cast<const uint32_t*>(ple_table + row_id * 128)[lane];
        const float v0 = e4m3_to_f32(static_cast<uint8_t>(fp8_4 & 0xffu)) * ple_weight_scale;
        const float v1 = e4m3_to_f32(static_cast<uint8_t>((fp8_4 >> 8) & 0xffu)) * ple_weight_scale;
        const float v2 = e4m3_to_f32(static_cast<uint8_t>((fp8_4 >> 16) & 0xffu)) * ple_weight_scale;
        const float v3 = e4m3_to_f32(static_cast<uint8_t>((fp8_4 >> 24) & 0xffu)) * ple_weight_scale;

        uint2 out_v;
        out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v0))) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v1))) << 16);
        out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v2))) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v3))) << 16);
        reinterpret_cast<uint2*>(out + static_cast<uint64_t>(r) * (ngram_heads * 128) +
                                 h * 128)[lane] = out_v;
    }
}

// Hashes bigrams & trigrams (ngram_size=3, 16 heads) and gathers BF16 rows directly
// from mapped host memory `ple_table` (`[total_vocab, ple_head_dim]`).
// Grid: (rows, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_bf16(
    const __nv_bfloat16* __restrict__ ple_table, const uint32_t* __restrict__ token_ids,
    const int64_t* __restrict__ token_hist, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_vocab_sizes, const int64_t* __restrict__ head_offsets,
    __nv_bfloat16* __restrict__ out, const int32_t* branch_parent_ptr, int rows,
    int heads_per_ngram, int ple_head_dim, int64_t eos_id) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= rows || h >= ngram_heads || d >= ple_head_dim) return;

    auto hist_at = [&](int idx) -> int64_t {
        return idx < 2 ? token_hist[idx] : static_cast<int64_t>(token_ids[idx - 2]);
    };
    const int p = r + 2;
    const int64_t t0 = hist_at(p);
    int64_t t1;
    int64_t t2;
    if (branch_parent_ptr != nullptr && r == rows - 1) {
        const int bp = branch_parent_ptr[0];
        t1 = hist_at(bp + 2);
        t2 = (t1 == eos_id) ? eos_id : hist_at(bp + 1);
    } else {
        t1 = hist_at(p - 1);
        t2 = (t1 == eos_id) ? eos_id : hist_at(p - 2);
    }

    const int64_t m0 = multipliers[0];
    const int64_t m1 = multipliers[1];
    const int64_t m2 = multipliers[2];
    int64_t mixed = (t0 * m0) ^ (t1 * m1);
    if (h >= heads_per_ngram) {
        mixed ^= (t2 * m2);
    }
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        ple_table[row_id * ple_head_dim + d];
}

// Dequantizes CPU-staged FP8-E4M3 PLE rows from a small pinned `HostMapped` buffer directly
// into `out` (`[rows, ple_dim]` BF16) with bit-identical math to `qwen4_ple_gather_fp8`.
// Grid: ceil((total_elems / 4) / 256), Block: 256.
extern "C" __global__ void qwen4_ple_dequant_staged_fp8(const uint8_t* __restrict__ staged_fp8,
                                                        float ple_weight_scale,
                                                        __nv_bfloat16* __restrict__ out,
                                                        int total_elems) {
    const int vec_idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int base = vec_idx * 4;
    if (base + 3 < total_elems) {
        const uint32_t packed = reinterpret_cast<const uint32_t*>(staged_fp8)[vec_idx];
        const float v0 = e4m3_to_f32(packed & 0xffu) * ple_weight_scale;
        const float v1 = e4m3_to_f32((packed >> 8) & 0xffu) * ple_weight_scale;
        const float v2 = e4m3_to_f32((packed >> 16) & 0xffu) * ple_weight_scale;
        const float v3 = e4m3_to_f32(packed >> 24) * ple_weight_scale;
        uint2 out_v;
        out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v0))) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v1))) << 16);
        out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v2))) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(v3))) << 16);
        reinterpret_cast<uint2*>(out)[vec_idx] = out_v;
    } else {
        for (int i = base; i < total_elems; ++i) {
            out[i] = f32_to_bf16(e4m3_to_f32(staged_fp8[i]) * ple_weight_scale);
        }
    }
}

// Copies CPU-staged BF16 PLE rows from a small pinned `HostMapped` buffer into `out`.
// Grid: ceil((total_elems / 8) / 256), Block: 256.
extern "C" __global__ void qwen4_ple_copy_staged_bf16(const __nv_bfloat16* __restrict__ staged_bf16,
                                                      __nv_bfloat16* __restrict__ out,
                                                      int total_elems) {
    const int vec_idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int base = vec_idx * 8;
    if (base + 7 < total_elems) {
        reinterpret_cast<uint4*>(out)[vec_idx] =
            reinterpret_cast<const uint4*>(staged_bf16)[vec_idx];
    } else {
        for (int i = base; i < total_elems; ++i) {
            out[i] = staged_bf16[i];
        }
    }
}

// Updates the 2-token PLE history buffer after `qwen4_ple_gather_fp8` finishes reading it.
// Grid: 1, Block: 1.
extern "C" __global__ void qwen4_ple_update_hist(const uint32_t* __restrict__ token_ids,
                                                 int64_t* __restrict__ token_hist, int rows) {
    if (rows <= 0) return;
    if (rows == 1) {
        token_hist[0] = token_hist[1];
        token_hist[1] = static_cast<int64_t>(token_ids[0]);
    } else {
        token_hist[0] = static_cast<int64_t>(token_ids[rows - 2]);
        token_hist[1] = static_cast<int64_t>(token_ids[rows - 1]);
    }
}

// PLE stream gating:
// `g = dot(key_normed[r, s], query_normed[r, s]) / sqrt(hidden)`
// `g = copysign(sqrt(max(|g|, 1e-6)), g)`
// `gated_value[r, s, d] = bf16(sigmoid(g) * value[r, d])`
// Grid: rows * hc_count, Block: 256.
extern "C" __global__ void qwen4_ple_gate(const __nv_bfloat16* __restrict__ key_normed,
                                          const __nv_bfloat16* __restrict__ query_normed,
                                          const __nv_bfloat16* __restrict__ value,
                                          __nv_bfloat16* __restrict__ gated_value, int rows,
                                          int hidden, int hc_count) {
    const int rs = blockIdx.x;
    if (rs >= rows * hc_count) return;
    __shared__ float smem[8];
    const int r = rs / hc_count;
    const uint64_t base = static_cast<uint64_t>(rs) * hidden;
    const uint64_t v_base = static_cast<uint64_t>(r) * hidden;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dot = fmaf(bf16_to_f32(key_normed[base + d]), bf16_to_f32(query_normed[base + d]), dot);
    }
    const float g_raw = block_sum_256(dot, smem) * rsqrtf(static_cast<float>(hidden));
    const float g_mag = sqrtf(fmaxf(fabsf(g_raw), 1e-6f));
    const float g = g_raw > 0.0f ? g_mag : (g_raw < 0.0f ? -g_mag : 0.0f);
    const float sig = sigmoidf_fast(g);

    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        gated_value[base + d] = f32_to_bf16(sig * bf16_to_f32(value[v_base + d]));
    }
}

// Dilated causal depthwise conv1d (`kernel_size=4, dilation=3, state_len=9`) + SiLU + residual add:
// `hidden_states[r, c] += gated_value[r, c] + silu(conv1d(gated_value_normed)[r, c])`,
// updating `conv_state[0..9, c]` in place.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_add(
    __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ gated_value,
    const __nv_bfloat16* __restrict__ x_normed, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ conv_state, int rows, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    float s[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        s[i] = bf16_to_f32(conv_state[static_cast<uint64_t>(i) * channels + c]);
    }

    for (int r = 0; r < rows; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x_normed[off]);
        // Dilation = 3: taps at t-9 (s[0]), t-6 (s[3]), t-3 (s[6]), t (x_cur).
        const float acc = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x_cur)));
        const float conv_out = siluf(acc);
        const float h_in = bf16_to_f32(hidden_states[off]);
        const float gv = bf16_to_f32(gated_value[off]);
        hidden_states[off] = f32_to_bf16(h_in + gv + conv_out);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = s[i + 1];
        }
        s[8] = x_cur;
    }

#pragma unroll
    for (int i = 0; i < 9; ++i) {
        conv_state[static_cast<uint64_t>(i) * channels + c] = f32_to_bf16(s[i]);
    }
}

// Parallel prefill dilated causal depthwise conv1d (`kernel_size=4, dilation=3, state_len=9`)
// + SiLU + residual add into `hidden_states` (read-only on `conv_state`). Each CTA handles up to
// 8 consecutive rows and 256 channels, amortizing weight loads while staying bit-exact with
// `qwen4_ple_dilated_conv_add`. Follow with `qwen4_ple_dilated_conv_update_state`.
// Grid: (ceil(rows / 8), ceil(channels / 256)), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_add_parallel(
    __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ gated_value,
    const __nv_bfloat16* __restrict__ x_normed, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ conv_state, int rows, int channels) {
    constexpr int kRowsPerBlock = 8;
    const int r_base = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    auto tap = [&](int idx) -> float {
        if (idx < 0) {
            return bf16_to_f32(conv_state[static_cast<uint64_t>(idx + 9) * channels + c]);
        }
        return bf16_to_f32(x_normed[static_cast<uint64_t>(idx) * channels + c]);
    };

    const int r_end = min(rows, r_base + kRowsPerBlock);
    for (int r = r_base; r < r_end; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x_normed[off]);
        const float acc = fmaf(w0, tap(r - 9), fmaf(w1, tap(r - 6), fmaf(w2, tap(r - 3), w3 * x_cur)));
        const float conv_out = siluf(acc);
        const float h_in = bf16_to_f32(hidden_states[off]);
        const float gv = bf16_to_f32(gated_value[off]);
        hidden_states[off] = f32_to_bf16(h_in + gv + conv_out);
    }
}

// Advances `conv_state[9, channels]` after `qwen4_ple_dilated_conv_add_parallel` for `rows` tokens.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_update_state(
    const __nv_bfloat16* __restrict__ x_normed, __nv_bfloat16* __restrict__ conv_state, int rows,
    int channels) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    __nv_bfloat16 s[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int src = rows - 9 + t;
        s[t] = src < 0 ? conv_state[static_cast<uint64_t>(src + 9) * channels + c]
                       : x_normed[static_cast<uint64_t>(src) * channels + c];
    }
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        conv_state[static_cast<uint64_t>(t) * channels + c] = s[t];
    }
}

// ---------------------------------------------------------------------------
// 4. Gated DeltaNet (30 linear-attention layers)
// ---------------------------------------------------------------------------

// Causal depthwise conv1d (`kernel_size=4, state_len=3`) + SiLU, updating `conv_state[3, channels]`.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_gdn_conv1d_silu(const __nv_bfloat16* x,
                                                 const __nv_bfloat16* __restrict__ weight,
                                                 __nv_bfloat16* conv_state,
                                                 __nv_bfloat16* __restrict__ out, int rows,
                                                 int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // Preload read-only conv weights before `pdl_wait()`.
    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);
    pdl_wait();
    pdl_trigger();

    float s0 = bf16_to_f32(conv_state[0 * static_cast<uint64_t>(channels) + c]);
    float s1 = bf16_to_f32(conv_state[1 * static_cast<uint64_t>(channels) + c]);
    float s2 = bf16_to_f32(conv_state[2 * static_cast<uint64_t>(channels) + c]);

    for (int r = 0; r < rows; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x[off]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x_cur)));
        out[off] = f32_to_bf16(siluf(acc));
        s0 = s1;
        s1 = s2;
        s2 = x_cur;
    }

    conv_state[0 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s0);
    conv_state[1 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s1);
    conv_state[2 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s2);
}

// Parallel prefill causal depthwise conv1d (`kernel_size=4, state_len=3`) + SiLU (read-only
// on `conv_state`). Vectorized `uint4` (8 channels/thread, 32 rows/CTA) when `channels % 8 == 0`
// for 16-byte coalesced DRAM loads/stores and 4x lower halo overhead (9.4% vs 37.5%).
// Follow with `qwen4_gdn_conv1d_update_state` to advance `conv_state[3, channels]`.
// Grid: (ceil(rows / 32), ceil((channels / 8) / 256)) when aligned, else (ceil(rows / 32), ceil(channels / 256)), Block: 256.
extern "C" __global__ void qwen4_gdn_conv1d_silu_parallel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ conv_state, __nv_bfloat16* __restrict__ out, int rows,
    int channels) {
    constexpr int kRowsPerBlock = 32;
    const int r_base = static_cast<int>(blockIdx.x) * kRowsPerBlock;
    if (r_base >= rows) return;
    const int r_end = min(rows, r_base + kRowsPerBlock);

    if ((channels & 7) == 0) {
        const int vec8 = channels >> 3;
        const int v = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
        if (v >= vec8) return;
        const int c0 = v * 8;
        // Load 8 channels x 4 taps = 32 bf16 weights = 4 uint4s (16 regs).
        const uint4* wv = reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(c0) * 4);
        const uint4 wp0 = wv[0];  // ch 0 (x,y), ch 1 (z,w)
        const uint4 wp1 = wv[1];  // ch 2 (x,y), ch 3 (z,w)
        const uint4 wp2 = wv[2];  // ch 4 (x,y), ch 5 (z,w)
        const uint4 wp3 = wv[3];  // ch 6 (x,y), ch 7 (z,w)

        auto load_row = [&](int idx) -> uint4 {
            if (idx < 0) {
                return reinterpret_cast<const uint4*>(
                    conv_state + static_cast<uint64_t>(idx + 3) * channels)[v];
            }
            return reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(idx) * channels)[v];
        };
        auto pack2 = [](float a, float b) -> uint32_t {
            const __nv_bfloat16 lo = f32_to_bf16(a);
            const __nv_bfloat16 hi = f32_to_bf16(b);
            const uint16_t lo_u = *reinterpret_cast<const uint16_t*>(&lo);
            const uint16_t hi_u = *reinterpret_cast<const uint16_t*>(&hi);
            return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);
        };
        auto conv_ch = [](uint32_t w01, uint32_t w23, float a0, float a1, float a2,
                          float a3) -> float {
            const float acc = fmaf(bf16_lo(w01), a0,
                                   fmaf(bf16_hi(w01), a1, fmaf(bf16_lo(w23), a2, bf16_hi(w23) * a3)));
            return siluf(acc);
        };

        uint4 s0 = load_row(r_base - 3);
        uint4 s1 = load_row(r_base - 2);
        uint4 s2 = load_row(r_base - 1);
        for (int r = r_base; r < r_end; ++r) {
            const uint4 xc = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r) * channels)[v];
            uint4 ov;
            ov.x = pack2(
                conv_ch(wp0.x, wp0.y, bf16_lo(s0.x), bf16_lo(s1.x), bf16_lo(s2.x), bf16_lo(xc.x)),
                conv_ch(wp0.z, wp0.w, bf16_hi(s0.x), bf16_hi(s1.x), bf16_hi(s2.x), bf16_hi(xc.x)));
            ov.y = pack2(
                conv_ch(wp1.x, wp1.y, bf16_lo(s0.y), bf16_lo(s1.y), bf16_lo(s2.y), bf16_lo(xc.y)),
                conv_ch(wp1.z, wp1.w, bf16_hi(s0.y), bf16_hi(s1.y), bf16_hi(s2.y), bf16_hi(xc.y)));
            ov.z = pack2(
                conv_ch(wp2.x, wp2.y, bf16_lo(s0.z), bf16_lo(s1.z), bf16_lo(s2.z), bf16_lo(xc.z)),
                conv_ch(wp2.z, wp2.w, bf16_hi(s0.z), bf16_hi(s1.z), bf16_hi(s2.z), bf16_hi(xc.z)));
            ov.w = pack2(
                conv_ch(wp3.x, wp3.y, bf16_lo(s0.w), bf16_lo(s1.w), bf16_lo(s2.w), bf16_lo(xc.w)),
                conv_ch(wp3.z, wp3.w, bf16_hi(s0.w), bf16_hi(s1.w), bf16_hi(s2.w), bf16_hi(xc.w)));
            reinterpret_cast<uint4*>(out + static_cast<uint64_t>(r) * channels)[v] = ov;
            s0 = s1;
            s1 = s2;
            s2 = xc;
        }
        return;
    }

    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    auto tap = [&](int idx) -> float {
        if (idx < 0) {
            return bf16_to_f32(conv_state[static_cast<uint64_t>(idx + 3) * channels + c]);
        }
        return bf16_to_f32(x[static_cast<uint64_t>(idx) * channels + c]);
    };
    float s0 = tap(r_base - 3);
    float s1 = tap(r_base - 2);
    float s2 = tap(r_base - 1);
    for (int r = r_base; r < r_end; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x[off]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x_cur)));
        out[off] = f32_to_bf16(siluf(acc));
        s0 = s1;
        s1 = s2;
        s2 = x_cur;
    }
}

// Advances `conv_state[3, channels]` after `qwen4_gdn_conv1d_silu_parallel` for `rows` tokens.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_gdn_conv1d_update_state(const __nv_bfloat16* __restrict__ x,
                                                         __nv_bfloat16* __restrict__ conv_state,
                                                         int rows, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    __nv_bfloat16 s[3];
    for (int t = 0; t < 3; ++t) {
        const int src = rows - 3 + t;
        s[t] = src < 0 ? conv_state[static_cast<uint64_t>(src + 3) * channels + c]
                       : x[static_cast<uint64_t>(src) * channels + c];
    }
    conv_state[0 * static_cast<uint64_t>(channels) + c] = s[0];
    conv_state[1 * static_cast<uint64_t>(channels) + c] = s[1];
    conv_state[2 * static_cast<uint64_t>(channels) + c] = s[2];
}

// Register-resident exact F32 gated delta rule recurrence for decode (`rows == 1`) and
// small-batch (`rows < 32`). Each block owns 1 value head `h` and 16 `v`-columns (`v_tile in 0..8`):
// 4 warps = 128 threads (`8` k-groups x `16` v-cols), each thread holds `s_reg[16]`
// (`k_rows = kg*16..+16`). Launches 256 CTAs (100% SM utilization on RTX 5090, 1.50 waves) and
// matches `qwen4_gdn_recurrence_verify_record` and `qwen4_gdn_commit_replay` bit-for-bit.
// State layout: `S[num_v_heads, 128 (k), 128 (v)]` in F32.
// Grid: num_v_heads * 8 (= 256), Block: 128.
extern "C" __global__ void qwen4_gdn_recurrence(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = blockIdx.x >> 3;
    const int v_tile = blockIdx.x & 7;
    if (h >= num_v_heads) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;     // 0..7
    const int vc = tid & 15;     // 0..15
    const int v_col = v_tile * 16 + vc;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][16];
    __shared__ float smem_red_out[8][16];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    // Preload read-only head scalars before `pdl_wait()`.
    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    float* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];
    }

    constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        smem_q[tid] = q_raw * q_inv;
        smem_k[tid] = k_raw * k_inv;
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        const float v_val = bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);

        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part);
        }
        smem_red[kg][vc] = kv_part;
        __syncthreads();
        const float kv_mem =
            ((smem_red[0][vc] + smem_red[1][vc]) + (smem_red[2][vc] + smem_red[3][vc])) +
            ((smem_red[4][vc] + smem_red[5][vc]) + (smem_red[6][vc] + smem_red[7][vc]));
        const float delta = (v_val - kv_mem) * beta;

        float out_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);
            out_part = fmaf(s_reg[j], smem_q[k_base + j], out_part);
        }
        smem_red_out[kg][vc] = out_part;
        __syncthreads();
        if (kg == 0) {
            const float out_val =
                ((smem_red_out[0][vc] + smem_red_out[1][vc]) +
                 (smem_red_out[2][vc] + smem_red_out[3][vc])) +
                ((smem_red_out[4][vc] + smem_red_out[5][vc]) +
                 (smem_red_out[6][vc] + smem_red_out[7][vc]));
            core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] =
                f32_to_bf16(out_val);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];
    }
}

// Chunkwise parallel Tensor Core (`mma.sync.aligned.m16n8k16`) Gated DeltaNet prefill (`C = 32`).
// Keeps the F32 `[128, 32]` state tile resident in warp MMA accumulator registers across all
// 32-token chunks (`Grid = num_v_heads * 4 = 128` CTAs: 1.0 wave on both sm_89 and sm_120a,
// halving redundant Q/K/M/P/T work vs 256 CTAs), using 8 warps for 2x parallel GEMM/WY work,
// coalesced `uint2` Q/K/V loads, and precomputed per-chunk `s_exp_tail`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 1) void qwen4_gdn_prefill_chunk32(
    const __nv_bfloat16* __restrict__ conv_qkv, const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    using siphon_ptx::ldmatrix_x2;
    using siphon_ptx::ldmatrix_x2_trans;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kChunk = 32;
    constexpr int kVTile = 32;
    constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)
    constexpr float kLog2E = 1.4426950408889634f;

    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;
    const int v_col_base = v_tile * kVTile;

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    // Static SMEM = 47,616 B (< 48 KiB, fits every arch without dynamic SMEM opt-in).
    __shared__ __align__(16) __nv_bfloat16 s_q[kChunk][136];
    __shared__ __align__(16) __nv_bfloat16 s_k[kChunk][136];
    __shared__ __align__(16) union {
        __nv_bfloat16 sbf[kHeadDim][40];
        struct {
            float m[kChunk][33];
            float p[kChunk][33];
        } mp;
    } s_work;
    __shared__ float s_t[kChunk][33];
    __shared__ __align__(16) union {
        float tmp[16][17];
        __nv_bfloat16 u[kChunk][40];
    } s_tu;
    __shared__ float s_v[kChunk][33];
    __shared__ float s_y[kChunk][33];
    __shared__ float s_qs[kChunk][33];
    __shared__ float s_beta[kChunk];
    __shared__ float s_gamma[kChunk];
    __shared__ float s_exp_g[kChunk];
    __shared__ float s_exp_tail[kChunk];

    auto pack_bf16x2_f = [](float lo, float hi) -> uint32_t {
        const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
        const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };

    // Load warp's F32 [16, 32] block of state S into MMA accumulator layout s_reg[4][4].
    float* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float s_reg[4][4];
    const int s_kr0 = warp * 16 + g;
    const int s_kr1 = s_kr0 + 8;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int vc = v_col_base + n * 8 + 2 * t;
        s_reg[n][0] = s_head[s_kr0 * kHeadDim + vc];
        s_reg[n][1] = s_head[s_kr0 * kHeadDim + vc + 1];
        s_reg[n][2] = s_head[s_kr1 * kHeadDim + vc];
        s_reg[n][3] = s_head[s_kr1 * kHeadDim + vc + 1];
    }

    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 8;
    const int ldm_tr_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_tr_dim = ((lane >> 3) & 1) * 8;
    const int ldm_b_row = lane & 7;
    const int ldm_b_col = ((lane >> 3) & 1) * 8;

    for (int r_base = 0; r_base < rows; r_base += kChunk) {
        const int c_len = min(kChunk, rows - r_base);

        // 1. Coalesced load & L2-normalize Q[32, 128], K[32, 128], V[32, 32], beta/gamma/exp_tail,
        //    and stage BF16 copy of current state S into s_work.sbf[128][40].
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r = warp * 4 + sub;
            const int d0 = lane * 4;
            if (r < c_len) {
                const __nv_bfloat16* row_qkv =
                    conv_qkv + static_cast<uint64_t>(r_base + r) * qkv_stride;
                const uint2 qraw = *reinterpret_cast<const uint2*>(row_qkv + kh * kHeadDim + d0);
                const uint2 kraw =
                    *reinterpret_cast<const uint2*>(row_qkv + key_dim + kh * kHeadDim + d0);
                const float q0 = bf16_lo(qraw.x), q1 = bf16_hi(qraw.x);
                const float q2 = bf16_lo(qraw.y), q3 = bf16_hi(qraw.y);
                const float k0 = bf16_lo(kraw.x), k1 = bf16_hi(kraw.x);
                const float k2 = bf16_lo(kraw.y), k3 = bf16_hi(kraw.y);
                const float q_sq = fmaf(q3, q3, fmaf(q2, q2, fmaf(q1, q1, q0 * q0)));
                const float k_sq = fmaf(k3, k3, fmaf(k2, k2, fmaf(k1, k1, k0 * k0)));
                const float q_inv = rsqrtf(warp_sum(q_sq) + 1e-6f) * kQScale;
                const float k_inv = rsqrtf(warp_sum(k_sq) + 1e-6f);
                *reinterpret_cast<uint2*>(&s_q[r][d0]) =
                    make_uint2(pack_bf16x2_f(q0 * q_inv, q1 * q_inv),
                               pack_bf16x2_f(q2 * q_inv, q3 * q_inv));
                *reinterpret_cast<uint2*>(&s_k[r][d0]) =
                    make_uint2(pack_bf16x2_f(k0 * k_inv, k1 * k_inv),
                               pack_bf16x2_f(k2 * k_inv, k3 * k_inv));
            } else {
                const uint2 z = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_q[r][d0]) = z;
                *reinterpret_cast<uint2*>(&s_k[r][d0]) = z;
            }
        }

        // Load V[32, 32] with coalesced uint2 (4 bf16/thread, 256 threads = 1024 elems).
        {
            const int r = tid >> 3;         // 0..31
            const int c0 = (tid & 7) << 2;  // 0, 4, ..., 28
            if (r < c_len) {
                const uint2 vraw = *reinterpret_cast<const uint2*>(
                    conv_qkv + static_cast<uint64_t>(r_base + r) * qkv_stride + 2 * key_dim +
                    h * kHeadDim + v_col_base + c0);
                s_v[r][c0 + 0] = bf16_lo(vraw.x);
                s_v[r][c0 + 1] = bf16_hi(vraw.x);
                s_v[r][c0 + 2] = bf16_lo(vraw.y);
                s_v[r][c0 + 3] = bf16_hi(vraw.y);
            } else {
                s_v[r][c0 + 0] = 0.0f;
                s_v[r][c0 + 1] = 0.0f;
                s_v[r][c0 + 2] = 0.0f;
                s_v[r][c0 + 3] = 0.0f;
            }
        }

        if (warp == 0) {
            float alpha = 0.0f;
            float beta = 0.0f;
            if (lane < c_len) {
                const uint64_t off = static_cast<uint64_t>(r_base + lane) * num_v_heads + h;
                beta = sigmoidf_fast(bf16_to_f32(b_in[off]));
                alpha = neg_a * softplusf(bf16_to_f32(a_in[off]) + dt_b);
            }
            s_beta[lane] = beta;
            float gam = alpha;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float other = __shfl_up_sync(0xffffffffu, gam, off);
                if (lane >= off) gam += other;
            }
            const float gam_last = __shfl_sync(0xffffffffu, gam, c_len - 1);
            s_gamma[lane] = gam;
            s_exp_g[lane] = (lane < c_len) ? exp2f(gam * kLog2E) : 0.0f;
            s_exp_tail[lane] = (lane < c_len) ? exp2f((gam_last - gam) * kLog2E) : 0.0f;
        }

#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = n * 8 + 2 * t;
            s_work.sbf[s_kr0][vc] = f32_to_bf16(s_reg[n][0]);
            s_work.sbf[s_kr0][vc + 1] = f32_to_bf16(s_reg[n][1]);
            s_work.sbf[s_kr1][vc] = f32_to_bf16(s_reg[n][2]);
            s_work.sbf[s_kr1][vc + 1] = f32_to_bf16(s_reg[n][3]);
        }
        __syncthreads();

        // 2. Tensor Core GEMM: warps 0..3 compute Y[32,32] = K * S, warps 4..7 compute QS = Q * S.
        {
            const bool is_q = warp >= 4;
            const int w4 = warp & 3;
            const int r_tile = (w4 >> 1) * 16;
            const int n_base = (w4 & 1) * 2;
            const auto& src = is_q ? s_q : s_k;
            auto& dst = is_q ? s_qs : s_y;
            float acc[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&src[r_tile + ldm_row][kk * 16 + ldm_col]));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(
                        b, smem_addr(&s_work.sbf[kk * 16 + (lane & 15)][(n_base + n) * 8]));
                    mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c0 = (n_base + n) * 8 + 2 * t;
                dst[r_tile + g][c0] = acc[n][0];
                dst[r_tile + g][c0 + 1] = acc[n][1];
                dst[r_tile + g + 8][c0] = acc[n][2];
                dst[r_tile + g + 8][c0 + 1] = acc[n][3];
            }
        }
        __syncthreads();

        // 3. Tensor Core GEMM: warps 0..3 compute M = tril(K*K^T)*beta*Gamma,
        //    warps 4..7 compute P = tril(Q*K^T)*Gamma (2x faster per warp than 4-warp version).
        {
            const bool is_p = warp >= 4;
            const int w4 = warp & 3;
            const int r_tile = (w4 >> 1) * 16;
            const int n_base = (w4 & 1) * 2;
            const auto& src = is_p ? s_q : s_k;
            float acc[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&src[r_tile + ldm_row][kk * 16 + ldm_col]));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    ldmatrix_x2(
                        b, smem_addr(&s_k[(n_base + n) * 8 + ldm_b_row][kk * 16 + ldm_b_col]));
                    mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
            const float gam0 = s_gamma[row0];
            const float gam1 = s_gamma[row1];
            const float sc_row0 = is_p ? 1.0f : s_beta[row0];
            const float sc_row1 = is_p ? 1.0f : s_beta[row1];
            auto& out_mp = is_p ? s_work.mp.p : s_work.mp.m;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col0 = (n_base + n) * 8 + 2 * t;
                const int col1 = col0 + 1;
                float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
                if (is_p ? (col0 <= row0) : (col0 < row0)) {
                    v00 = acc[n][0] * sc_row0 * exp2f((gam0 - s_gamma[col0]) * kLog2E);
                }
                if (is_p ? (col1 <= row0) : (col1 < row0)) {
                    v01 = acc[n][1] * sc_row0 * exp2f((gam0 - s_gamma[col1]) * kLog2E);
                }
                if (is_p ? (col0 <= row1) : (col0 < row1)) {
                    v10 = acc[n][2] * sc_row1 * exp2f((gam1 - s_gamma[col0]) * kLog2E);
                }
                if (is_p ? (col1 <= row1) : (col1 < row1)) {
                    v11 = acc[n][3] * sc_row1 * exp2f((gam1 - s_gamma[col1]) * kLog2E);
                }
                out_mp[row0][col0] = v00;
                out_mp[row0][col1] = v01;
                out_mp[row1][col0] = v10;
                out_mp[row1][col1] = v11;
            }
        }
        __syncthreads();

        // 4. Exact F32 block-8 WY inversion `T = (I + M)^-1`, then 256-thread parallel
        //    `U = T * rhs`, `O = exp(gamma) * QS + P * U`, and vectorized `K -> Khat`.
        for (int idx = tid; idx < kChunk * kVTile; idx += 256) {
            const int r = idx >> 5;
            const int c = idx & 31;
            s_v[r][c] = (r < c_len) ? (s_beta[r] * (s_v[r][c] - s_exp_g[r] * s_y[r][c])) : 0.0f;
        }
        if (warp < 4 && lane < 8) {
            const int b0 = warp * 8;
            const int c = lane;
            const float t0 = (c == 0) ? 1.0f : 0.0f;
            float t1 = (c == 1) ? 1.0f : 0.0f;
            if (c < 1) t1 = -s_work.mp.m[b0 + 1][b0 + 0] * t0;
            float t2 = (c == 2) ? 1.0f : 0.0f;
            if (c < 2) {
                t2 = -(s_work.mp.m[b0 + 2][b0 + 0] * t0 + s_work.mp.m[b0 + 2][b0 + 1] * t1);
            }
            float t3 = (c == 3) ? 1.0f : 0.0f;
            if (c < 3) {
                t3 = -(s_work.mp.m[b0 + 3][b0 + 0] * t0 + s_work.mp.m[b0 + 3][b0 + 1] * t1 +
                       s_work.mp.m[b0 + 3][b0 + 2] * t2);
            }
            float t4 = (c == 4) ? 1.0f : 0.0f;
            if (c < 4) {
                t4 = -(s_work.mp.m[b0 + 4][b0 + 0] * t0 + s_work.mp.m[b0 + 4][b0 + 1] * t1 +
                       s_work.mp.m[b0 + 4][b0 + 2] * t2 + s_work.mp.m[b0 + 4][b0 + 3] * t3);
            }
            float t5 = (c == 5) ? 1.0f : 0.0f;
            if (c < 5) {
                t5 = -(s_work.mp.m[b0 + 5][b0 + 0] * t0 + s_work.mp.m[b0 + 5][b0 + 1] * t1 +
                       s_work.mp.m[b0 + 5][b0 + 2] * t2 + s_work.mp.m[b0 + 5][b0 + 3] * t3 +
                       s_work.mp.m[b0 + 5][b0 + 4] * t4);
            }
            float t6 = (c == 6) ? 1.0f : 0.0f;
            if (c < 6) {
                t6 = -(s_work.mp.m[b0 + 6][b0 + 0] * t0 + s_work.mp.m[b0 + 6][b0 + 1] * t1 +
                       s_work.mp.m[b0 + 6][b0 + 2] * t2 + s_work.mp.m[b0 + 6][b0 + 3] * t3 +
                       s_work.mp.m[b0 + 6][b0 + 4] * t4 + s_work.mp.m[b0 + 6][b0 + 5] * t5);
            }
            float t7 = (c == 7) ? 1.0f : 0.0f;
            if (c < 7) {
                t7 = -(s_work.mp.m[b0 + 7][b0 + 0] * t0 + s_work.mp.m[b0 + 7][b0 + 1] * t1 +
                       s_work.mp.m[b0 + 7][b0 + 2] * t2 + s_work.mp.m[b0 + 7][b0 + 3] * t3 +
                       s_work.mp.m[b0 + 7][b0 + 4] * t4 + s_work.mp.m[b0 + 7][b0 + 5] * t5 +
                       s_work.mp.m[b0 + 7][b0 + 6] * t6);
            }
            s_t[b0 + 0][b0 + c] = t0;
            s_t[b0 + 1][b0 + c] = t1;
            s_t[b0 + 2][b0 + c] = t2;
            s_t[b0 + 3][b0 + c] = t3;
            s_t[b0 + 4][b0 + c] = t4;
            s_t[b0 + 5][b0 + c] = t5;
            s_t[b0 + 6][b0 + c] = t6;
            s_t[b0 + 7][b0 + c] = t7;
        }
        __syncthreads();

        // 4b. Off-diagonal 8x8 blocks: T_{10} = -T_{11} M_{10} T_{00} and T_{32} = -T_{33} M_{32} T_{22}.
        if (tid < 128) {
            const int blk = tid >> 6;
            const int local = tid & 63;
            const int r = local >> 3;
            const int c = local & 7;
            const int r_hi = (blk * 2 + 1) * 8;
            const int c_lo = (blk * 2) * 8;
            float w = 0.0f;
            for (int k = c; k < 8; ++k) {
                w = fmaf(s_work.mp.m[r_hi + r][c_lo + k], s_t[c_lo + k][c_lo + c], w);
            }
            s_tu.tmp[blk * 8 + r][c] = w;
        }
        __syncthreads();
        if (tid < 128) {
            const int blk = tid >> 6;
            const int local = tid & 63;
            const int r = local >> 3;
            const int c = local & 7;
            const int r_hi = (blk * 2 + 1) * 8;
            const int c_lo = (blk * 2) * 8;
            float val = 0.0f;
            for (int k = 0; k <= r; ++k) {
                val = fmaf(-s_t[r_hi + r][r_hi + k], s_tu.tmp[blk * 8 + k][c], val);
            }
            s_t[r_hi + r][c_lo + c] = val;
        }
        __syncthreads();

        // 4c. Bottom-left 16x16 block: T_{HL} = -T_{HH} M_{HL} T_{LL}.
        if (tid < 128) {
            const int r0 = tid >> 4;
            const int c = tid & 15;
            float w0 = 0.0f, w1 = 0.0f;
            for (int k = c; k < 16; ++k) {
                const float tk = s_t[k][c];
                w0 = fmaf(s_work.mp.m[16 + r0][k], tk, w0);
                w1 = fmaf(s_work.mp.m[24 + r0][k], tk, w1);
            }
            s_tu.tmp[r0][c] = w0;
            s_tu.tmp[r0 + 8][c] = w1;
        }
        __syncthreads();
        if (tid < 128) {
            const int r0 = tid >> 4;
            const int c = tid & 15;
            float v0 = 0.0f, v1 = 0.0f;
            for (int k = 0; k <= r0; ++k) {
                v0 = fmaf(-s_t[16 + r0][16 + k], s_tu.tmp[k][c], v0);
            }
            for (int k = 0; k <= r0 + 8; ++k) {
                v1 = fmaf(-s_t[24 + r0][16 + k], s_tu.tmp[k][c], v1);
            }
            s_t[16 + r0][c] = v0;
            s_t[24 + r0][c] = v1;
        }
        __syncthreads();

        // 4d. All 256 threads compute U = T * rhs, O = exp(gamma) * QS + P * U, and K -> Khat.
        const float decay_chunk = s_exp_g[c_len - 1];
        {
            const int r_off = tid >> 5;  // 0..7
            const int c = tid & 31;      // 0..31
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r = pass * 8 + r_off;
                float u_val = s_v[r][c];
                for (int s = 0; s < r; ++s) {
                    u_val = fmaf(s_t[r][s], s_v[s][c], u_val);
                }
                s_y[r][c] = u_val;
                s_tu.u[r][c] = (r < c_len) ? f32_to_bf16(u_val) : __ushort_as_bfloat16(0u);
            }
        }
        __syncthreads();
        {
            const int r_off = tid >> 5;  // 0..7
            const int c = tid & 31;      // 0..31
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r = pass * 8 + r_off;
                if (r < c_len) {
                    float o_val = s_exp_g[r] * s_qs[r][c];
                    for (int s = 0; s <= r; ++s) {
                        o_val = fmaf(s_work.mp.p[r][s], s_y[s][c], o_val);
                    }
                    core_out[static_cast<uint64_t>(r_base + r) * value_dim + h * kHeadDim +
                             v_col_base + c] = f32_to_bf16(o_val);
                }
            }
        }
        // Vectorized K -> Khat scaling using precomputed s_exp_tail[r] (zero exp2f in loop).
        for (int idx = tid; idx < kChunk * 32; idx += 256) {
            const int r = idx >> 5;
            const int d0 = (idx & 31) << 2;
            if (r < c_len) {
                const float sc = s_exp_tail[r];
                const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[r][d0]);
                *reinterpret_cast<uint2*>(&s_k[r][d0]) = make_uint2(
                    pack_bf16x2_f(bf16_lo(kv.x) * sc, bf16_hi(kv.x) * sc),
                    pack_bf16x2_f(bf16_lo(kv.y) * sc, bf16_hi(kv.y) * sc));
            } else {
                *reinterpret_cast<uint2*>(&s_k[r][d0]) = make_uint2(0u, 0u);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] *= decay_chunk;
            s_reg[n][1] *= decay_chunk;
            s_reg[n][2] *= decay_chunk;
            s_reg[n][3] *= decay_chunk;
        }
        __syncthreads();

        // 5. Update F32 state in registers: S[128, 32] += Khat^T[128, 32] * U[32, 32].
        const int k_row_base = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int tok_base = kk * 16;
            uint32_t a[4];
            ldmatrix_x4_trans(a, smem_addr(&s_k[tok_base + ldm_tr_tok][k_row_base + ldm_tr_dim]));
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_tu.u[tok_base + (lane & 15)][n * 8]));
                mma_bf16_m16n8k16(s_reg[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int vc = v_col_base + n * 8 + 2 * t;
        s_head[s_kr0 * kHeadDim + vc] = s_reg[n][0];
        s_head[s_kr0 * kHeadDim + vc + 1] = s_reg[n][1];
        s_head[s_kr1 * kHeadDim + vc] = s_reg[n][2];
        s_head[s_kr1 * kHeadDim + vc + 1] = s_reg[n][3];
    }
}

// ---------------------------------------------------------------------------
// 3-stage Chunk-64 Tensor Core Gated DeltaNet prefill (`rows >= 64`):
//   Stage 1 (`qwen4_gdn_chunk64_wy`):    100% parallel over `(chunk, v_head)` (1024 CTAs at 2K).
//                                        Normalizes Q/K, builds M, exact F32 64x64 WY inverse T,
//                                        and computes W = T*(beta*exp(g)*K), U0 = T*(beta*V).
//   Stage 2 (`qwen4_gdn_chunk64_state`): Sequential scan across chunks (32 chunks at 2K) with
//                                        only 3 Tensor Core GEMMs/chunk (`U = U0 - W*S`,
//                                        `QS = exp(g)*(Q*S)`, `S = decay*S + Khat^T*U`).
//   Stage 3 (`qwen4_gdn_chunk64_out`):   100% parallel over `(chunk, v_head)` (1024 CTAs at 2K).
//                                        Computes `P = tril(Q*K^T)*exp(g_i-g_j)` and
//                                        `O = QS + P*U` via Tensor Cores.
// Scratch tensors are head-major `[num_heads, rows, 128]` for contiguous 16 KiB chunk access.
// ---------------------------------------------------------------------------

// Stage 1: Grid: (ceil(rows / 64), num_v_heads), Block: 256 (8 warps), Dynamic SMEM: 50,176 B.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_gdn_chunk64_wy(
    const __nv_bfloat16* __restrict__ conv_qkv, const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ q_norm_buf,
    __nv_bfloat16* __restrict__ k_norm_buf, __nv_bfloat16* __restrict__ w_buf,
    __nv_bfloat16* __restrict__ u_buf, float* __restrict__ gamma_buf,
    float* __restrict__ exp_g_buf, float* __restrict__ exp_tail_buf, int rows, int num_k_heads,
    int num_v_heads) {
    using siphon_ptx::ldmatrix_x2;
    using siphon_ptx::ldmatrix_x2_trans;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kChunk = 64;
    constexpr float kQScale = 0.08838834764831845f;  // 1 / sqrt(128)
    constexpr float kLog2E = 1.4426950408889634f;

    const int chunk_idx = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int r_base = chunk_idx * kChunk;
    if (r_base >= rows || h >= num_v_heads) return;
    const int c_len = min(kChunk, rows - r_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int group_size = num_v_heads / num_k_heads;
    const int kh = h / group_size;
    const bool write_qk = (h % group_size) == 0;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    // Dynamic SMEM layout (50,176 B -> 2 CTAs/SM on both sm_89 and sm_120a):
    //   [0 .. 16384):      s_kv[64][128] bf16 (XOR-swizzled)
    //   [16384 .. 32768):  s_m[64][64] f32 (upper-right [0..32][32..64] = s_tmp; later s_t_bf)
    //   [32768 .. 49152):  s_t[64][64] f32
    //   [49152 .. 50176):  s_beta[64], s_gamma[64], s_exp_g[64], pad[64] f32
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __nv_bfloat16* s_kv = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float* s_m = reinterpret_cast<float*>(smem_raw + 16384);
    float* s_t = reinterpret_cast<float*>(smem_raw + 32768);
    float* s_beta = reinterpret_cast<float*>(smem_raw + 49152);
    float* s_gamma = s_beta + 64;
    float* s_exp_g = s_gamma + 64;
    __nv_bfloat16* s_t_bf = reinterpret_cast<__nv_bfloat16*>(s_m);

    auto swiz = [](int row, int col) -> int { return col ^ ((row & 7) << 3); };
    auto pack_bf16x2_f = [](float lo, float hi) -> uint32_t {
        const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
        const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };

    // 1. Load & L2-normalize Q and K; store K_norm into swizzled s_kv and Q_norm/K_norm globally.
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int r = warp * 8 + sub;
        const int d0 = lane * 4;
        if (r < c_len) {
            const __nv_bfloat16* row_qkv =
                conv_qkv + static_cast<uint64_t>(r_base + r) * qkv_stride;
            const uint2 kraw =
                *reinterpret_cast<const uint2*>(row_qkv + key_dim + kh * kHeadDim + d0);
            const float k0 = bf16_lo(kraw.x), k1 = bf16_hi(kraw.x);
            const float k2 = bf16_lo(kraw.y), k3 = bf16_hi(kraw.y);
            const float k_sq = fmaf(k3, k3, fmaf(k2, k2, fmaf(k1, k1, k0 * k0)));
            const float k_inv = rsqrtf(warp_sum(k_sq) + 1e-6f);
            const uint2 k_pk = make_uint2(pack_bf16x2_f(k0 * k_inv, k1 * k_inv),
                                          pack_bf16x2_f(k2 * k_inv, k3 * k_inv));
            *reinterpret_cast<uint2*>(&s_kv[r * kHeadDim + swiz(r, d0)]) = k_pk;
            if (write_qk) {
                const uint64_t qk_off =
                    (static_cast<uint64_t>(kh) * rows + (r_base + r)) * kHeadDim + d0;
                *reinterpret_cast<uint2*>(k_norm_buf + qk_off) = k_pk;
                const uint2 qraw = *reinterpret_cast<const uint2*>(row_qkv + kh * kHeadDim + d0);
                const float q0 = bf16_lo(qraw.x), q1 = bf16_hi(qraw.x);
                const float q2 = bf16_lo(qraw.y), q3 = bf16_hi(qraw.y);
                const float q_sq = fmaf(q3, q3, fmaf(q2, q2, fmaf(q1, q1, q0 * q0)));
                const float q_inv = rsqrtf(warp_sum(q_sq) + 1e-6f) * kQScale;
                *reinterpret_cast<uint2*>(q_norm_buf + qk_off) =
                    make_uint2(pack_bf16x2_f(q0 * q_inv, q1 * q_inv),
                               pack_bf16x2_f(q2 * q_inv, q3 * q_inv));
            }
        } else {
            *reinterpret_cast<uint2*>(&s_kv[r * kHeadDim + swiz(r, d0)]) = make_uint2(0u, 0u);
        }
    }

    // Compute beta, cumulative gamma, exp_g, exp_tail for all 64 tokens in warp 0 (2 x 32 passes).
    if (warp == 0) {
        float a0 = 0.0f, b0 = 0.0f;
        if (lane < c_len) {
            const uint64_t off = static_cast<uint64_t>(r_base + lane) * num_v_heads + h;
            b0 = sigmoidf_fast(bf16_to_f32(b_in[off]));
            a0 = neg_a * softplusf(bf16_to_f32(a_in[off]) + dt_b);
        }
        float gam0 = a0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, gam0, off);
            if (lane >= off) gam0 += other;
        }
        const float sum0 = __shfl_sync(0xffffffffu, gam0, 31);

        const int idx1 = 32 + lane;
        float a1 = 0.0f, b1 = 0.0f;
        if (idx1 < c_len) {
            const uint64_t off = static_cast<uint64_t>(r_base + idx1) * num_v_heads + h;
            b1 = sigmoidf_fast(bf16_to_f32(b_in[off]));
            a1 = neg_a * softplusf(bf16_to_f32(a_in[off]) + dt_b);
        }
        float gam1 = a1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, gam1, off);
            if (lane >= off) gam1 += other;
        }
        gam1 += sum0;

        const float gam_last = (c_len <= 32) ? __shfl_sync(0xffffffffu, gam0, c_len - 1)
                                             : __shfl_sync(0xffffffffu, gam1, c_len - 33);
        const float eg0 = (lane < c_len) ? exp2f(gam0 * kLog2E) : 0.0f;
        const float eg1 = (idx1 < c_len) ? exp2f(gam1 * kLog2E) : 0.0f;
        s_beta[lane] = b0;
        s_beta[idx1] = b1;
        s_gamma[lane] = gam0;
        s_gamma[idx1] = gam1;
        s_exp_g[lane] = eg0;
        s_exp_g[idx1] = eg1;

        const uint64_t h_base = static_cast<uint64_t>(h) * rows + r_base;
        if (lane < c_len) {
            gamma_buf[h_base + lane] = gam0;
            exp_g_buf[h_base + lane] = eg0;
            exp_tail_buf[h_base + lane] = exp2f((gam_last - gam0) * kLog2E);
        }
        if (idx1 < c_len) {
            gamma_buf[h_base + idx1] = gam1;
            exp_g_buf[h_base + idx1] = eg1;
            exp_tail_buf[h_base + idx1] = exp2f((gam_last - gam1) * kLog2E);
        }
    }
    __syncthreads();

    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 8;
    const int ldm_b_row = lane & 7;
    const int ldm_b_col = ((lane >> 3) & 1) * 8;

    // 2. Tensor Core GEMM: M[64, 64] = tril(K * K^T) * beta * exp(g_i - g_j).
    {
        const int wm = warp >> 1;  // 0..3
        const int wn = warp & 1;   // 0..1
        const int r_tile = wm * 16;
        const int c_tile = wn * 32;
        if (c_tile < r_tile + 16) {
            float acc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                const int ar = r_tile + ldm_row;
                ldmatrix_x4(a, smem_addr(&s_kv[ar * kHeadDim + swiz(ar, kk * 16 + ldm_col)]));
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (c_tile + n * 8 < r_tile + 16) {
                        uint32_t b[2];
                        const int br = c_tile + n * 8 + ldm_b_row;
                        ldmatrix_x2(
                            b, smem_addr(&s_kv[br * kHeadDim + swiz(br, kk * 16 + ldm_b_col)]));
                        mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                    }
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
            const float gam0 = s_gamma[row0];
            const float gam1 = s_gamma[row1];
            const float b0 = s_beta[row0];
            const float b1 = s_beta[row1];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col0 = c_tile + n * 8 + 2 * t;
                const int col1 = col0 + 1;
                s_m[row0 * 64 + col0] =
                    (col0 < row0) ? (acc[n][0] * b0 * exp2f((gam0 - s_gamma[col0]) * kLog2E))
                                  : 0.0f;
                s_m[row0 * 64 + col1] =
                    (col1 < row0) ? (acc[n][1] * b0 * exp2f((gam0 - s_gamma[col1]) * kLog2E))
                                  : 0.0f;
                s_m[row1 * 64 + col0] =
                    (col0 < row1) ? (acc[n][2] * b1 * exp2f((gam1 - s_gamma[col0]) * kLog2E))
                                  : 0.0f;
                s_m[row1 * 64 + col1] =
                    (col1 < row1) ? (acc[n][3] * b1 * exp2f((gam1 - s_gamma[col1]) * kLog2E))
                                  : 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Exact F32 4-level block lower-triangular inversion T = (I + M)^{-1} (`64 x 64`).
    // Level 1: 8 diagonal 8x8 blocks (all 8 warps in parallel, 8 lanes/warp).
    if (lane < 8) {
        const int b0 = warp * 8;
        const int c = lane;
        const float t0 = (c == 0) ? 1.0f : 0.0f;
        float t1 = (c == 1) ? 1.0f : 0.0f;
        if (c < 1) t1 = -s_m[(b0 + 1) * 64 + (b0 + 0)] * t0;
        float t2 = (c == 2) ? 1.0f : 0.0f;
        if (c < 2) {
            t2 = -(s_m[(b0 + 2) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 2) * 64 + (b0 + 1)] * t1);
        }
        float t3 = (c == 3) ? 1.0f : 0.0f;
        if (c < 3) {
            t3 = -(s_m[(b0 + 3) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 3) * 64 + (b0 + 1)] * t1 +
                   s_m[(b0 + 3) * 64 + (b0 + 2)] * t2);
        }
        float t4 = (c == 4) ? 1.0f : 0.0f;
        if (c < 4) {
            t4 = -(s_m[(b0 + 4) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 4) * 64 + (b0 + 1)] * t1 +
                   s_m[(b0 + 4) * 64 + (b0 + 2)] * t2 + s_m[(b0 + 4) * 64 + (b0 + 3)] * t3);
        }
        float t5 = (c == 5) ? 1.0f : 0.0f;
        if (c < 5) {
            t5 = -(s_m[(b0 + 5) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 5) * 64 + (b0 + 1)] * t1 +
                   s_m[(b0 + 5) * 64 + (b0 + 2)] * t2 + s_m[(b0 + 5) * 64 + (b0 + 3)] * t3 +
                   s_m[(b0 + 5) * 64 + (b0 + 4)] * t4);
        }
        float t6 = (c == 6) ? 1.0f : 0.0f;
        if (c < 6) {
            t6 = -(s_m[(b0 + 6) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 6) * 64 + (b0 + 1)] * t1 +
                   s_m[(b0 + 6) * 64 + (b0 + 2)] * t2 + s_m[(b0 + 6) * 64 + (b0 + 3)] * t3 +
                   s_m[(b0 + 6) * 64 + (b0 + 4)] * t4 + s_m[(b0 + 6) * 64 + (b0 + 5)] * t5);
        }
        float t7 = (c == 7) ? 1.0f : 0.0f;
        if (c < 7) {
            t7 = -(s_m[(b0 + 7) * 64 + (b0 + 0)] * t0 + s_m[(b0 + 7) * 64 + (b0 + 1)] * t1 +
                   s_m[(b0 + 7) * 64 + (b0 + 2)] * t2 + s_m[(b0 + 7) * 64 + (b0 + 3)] * t3 +
                   s_m[(b0 + 7) * 64 + (b0 + 4)] * t4 + s_m[(b0 + 7) * 64 + (b0 + 5)] * t5 +
                   s_m[(b0 + 7) * 64 + (b0 + 6)] * t6);
        }
        s_t[(b0 + 0) * 64 + (b0 + c)] = t0;
        s_t[(b0 + 1) * 64 + (b0 + c)] = t1;
        s_t[(b0 + 2) * 64 + (b0 + c)] = t2;
        s_t[(b0 + 3) * 64 + (b0 + c)] = t3;
        s_t[(b0 + 4) * 64 + (b0 + c)] = t4;
        s_t[(b0 + 5) * 64 + (b0 + c)] = t5;
        s_t[(b0 + 6) * 64 + (b0 + c)] = t6;
        s_t[(b0 + 7) * 64 + (b0 + c)] = t7;
    }
    __syncthreads();

    // Level 2: 4 off-diagonal 8x8 blocks (all 256 threads, tmp in dead upper-right s_m[0..32][32..64]).
    {
        const int blk = tid >> 6;  // 0..3
        const int local = tid & 63;
        const int r = local >> 3;
        const int c = local & 7;
        const int r_hi = (blk * 2 + 1) * 8;
        const int c_lo = (blk * 2) * 8;
        float w = 0.0f;
        for (int k = c; k < 8; ++k) {
            w = fmaf(s_m[(r_hi + r) * 64 + (c_lo + k)], s_t[(c_lo + k) * 64 + (c_lo + c)], w);
        }
        s_m[(blk * 8 + r) * 64 + (32 + c)] = w;
    }
    __syncthreads();
    {
        const int blk = tid >> 6;
        const int local = tid & 63;
        const int r = local >> 3;
        const int c = local & 7;
        const int r_hi = (blk * 2 + 1) * 8;
        const int c_lo = (blk * 2) * 8;
        float val = 0.0f;
        for (int k = 0; k <= r; ++k) {
            val = fmaf(-s_t[(r_hi + r) * 64 + (r_hi + k)], s_m[(blk * 8 + k) * 64 + (32 + c)], val);
        }
        s_t[(r_hi + r) * 64 + (c_lo + c)] = val;
    }
    __syncthreads();

    // Level 3: 2 off-diagonal 16x16 blocks (all 256 threads, 2 rows/thread).
    {
        const int blk = tid >> 7;  // 0..1
        const int local = tid & 127;
        const int r0 = local >> 4;  // 0..7
        const int c = local & 15;   // 0..15
        const int r_hi = blk * 32 + 16;
        const int c_lo = blk * 32;
        float w0 = 0.0f, w1 = 0.0f;
        for (int k = c; k < 16; ++k) {
            const float tk = s_t[(c_lo + k) * 64 + (c_lo + c)];
            w0 = fmaf(s_m[(r_hi + r0) * 64 + (c_lo + k)], tk, w0);
            w1 = fmaf(s_m[(r_hi + r0 + 8) * 64 + (c_lo + k)], tk, w1);
        }
        s_m[(blk * 16 + r0) * 64 + (32 + c)] = w0;
        s_m[(blk * 16 + r0 + 8) * 64 + (32 + c)] = w1;
    }
    __syncthreads();
    {
        const int blk = tid >> 7;
        const int local = tid & 127;
        const int r0 = local >> 4;
        const int c = local & 15;
        const int r_hi = blk * 32 + 16;
        const int c_lo = blk * 32;
        float v0 = 0.0f, v1 = 0.0f;
        for (int k = 0; k <= r0; ++k) {
            v0 = fmaf(-s_t[(r_hi + r0) * 64 + (r_hi + k)], s_m[(blk * 16 + k) * 64 + (32 + c)], v0);
        }
        for (int k = 0; k <= r0 + 8; ++k) {
            v1 = fmaf(-s_t[(r_hi + r0 + 8) * 64 + (r_hi + k)], s_m[(blk * 16 + k) * 64 + (32 + c)],
                      v1);
        }
        s_t[(r_hi + r0) * 64 + (c_lo + c)] = v0;
        s_t[(r_hi + r0 + 8) * 64 + (c_lo + c)] = v1;
    }
    __syncthreads();

    // Level 4: bottom-left 32x32 block T_{HL} = -T_{HH} M_{HL} T_{LL} (all 256 threads, 4 rows/thread).
    {
        const int r0 = tid >> 5;  // 0..7
        const int c = tid & 31;   // 0..31
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        for (int k = c; k < 32; ++k) {
            const float tk = s_t[k * 64 + c];
            w0 = fmaf(s_m[(32 + r0) * 64 + k], tk, w0);
            w1 = fmaf(s_m[(40 + r0) * 64 + k], tk, w1);
            w2 = fmaf(s_m[(48 + r0) * 64 + k], tk, w2);
            w3 = fmaf(s_m[(56 + r0) * 64 + k], tk, w3);
        }
        s_m[(r0 + 0) * 64 + (32 + c)] = w0;
        s_m[(r0 + 8) * 64 + (32 + c)] = w1;
        s_m[(r0 + 16) * 64 + (32 + c)] = w2;
        s_m[(r0 + 24) * 64 + (32 + c)] = w3;
    }
    __syncthreads();
    {
        const int r0 = tid >> 5;
        const int c = tid & 31;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int k = 0; k <= r0; ++k) {
            v0 = fmaf(-s_t[(32 + r0) * 64 + (32 + k)], s_m[k * 64 + (32 + c)], v0);
        }
        for (int k = 0; k <= r0 + 8; ++k) {
            v1 = fmaf(-s_t[(40 + r0) * 64 + (32 + k)], s_m[k * 64 + (32 + c)], v1);
        }
        for (int k = 0; k <= r0 + 16; ++k) {
            v2 = fmaf(-s_t[(48 + r0) * 64 + (32 + k)], s_m[k * 64 + (32 + c)], v2);
        }
        for (int k = 0; k <= r0 + 24; ++k) {
            v3 = fmaf(-s_t[(56 + r0) * 64 + (32 + k)], s_m[k * 64 + (32 + c)], v3);
        }
        s_t[(32 + r0) * 64 + c] = v0;
        s_t[(40 + r0) * 64 + c] = v1;
        s_t[(48 + r0) * 64 + c] = v2;
        s_t[(56 + r0) * 64 + c] = v3;
    }
    __syncthreads();

    // Pack lower-triangular T[64, 64] into swizzled BF16 s_t_bf (reusing dead s_m) and scale
    // s_kv in-place by `beta * exp_g` for W = T * (beta * exp(g) * K).
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int r = idx >> 5;
        const int col0 = (idx & 31) << 1;
        const float v0 = (col0 <= r) ? s_t[r * 64 + col0] : 0.0f;
        const float v1 = (col0 + 1 <= r) ? s_t[r * 64 + col0 + 1] : 0.0f;
        *reinterpret_cast<uint32_t*>(&s_t_bf[r * 64 + swiz(r, col0)]) = pack_bf16x2_f(v0, v1);
    }
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int r = warp * 8 + sub;
        const int d0 = lane * 4;
        const float sc = s_beta[r] * s_exp_g[r];
        uint2* kv_ptr = reinterpret_cast<uint2*>(&s_kv[r * kHeadDim + swiz(r, d0)]);
        const uint2 kv = *kv_ptr;
        *kv_ptr = make_uint2(pack_bf16x2_f(bf16_lo(kv.x) * sc, bf16_hi(kv.x) * sc),
                             pack_bf16x2_f(bf16_lo(kv.y) * sc, bf16_hi(kv.y) * sc));
    }
    __syncthreads();

    // 4. Tensor Core GEMM: W[64, 128] = T_bf[64, 64] * K_scaled[64, 128] -> w_buf (head-major).
    const int wm = warp >> 1;  // 0..3
    const int wn = warp & 1;   // 0..1
    const int r_tile = wm * 16;
    const int d_tile = wn * 64;
    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f;
            acc[n][1] = 0.0f;
            acc[n][2] = 0.0f;
            acc[n][3] = 0.0f;
        }
        for (int kk = 0; kk <= wm; ++kk) {
            uint32_t a[4];
            const int ar = r_tile + ldm_row;
            ldmatrix_x4(a, smem_addr(&s_t_bf[ar * 64 + swiz(ar, kk * 16 + ldm_col)]));
            const int br = kk * 16 + (lane & 15);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_kv[br * kHeadDim + swiz(br, d_tile + n * 8)]));
                mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        const int row0 = r_tile + g;
        const int row1 = row0 + 8;
        const uint64_t h_base = static_cast<uint64_t>(h) * rows + r_base;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = d_tile + n * 8 + 2 * t;
            if (row0 < c_len) {
                *reinterpret_cast<uint32_t*>(w_buf + (h_base + row0) * kHeadDim + c0) =
                    pack_bf16x2_f(acc[n][0], acc[n][1]);
            }
            if (row1 < c_len) {
                *reinterpret_cast<uint32_t*>(w_buf + (h_base + row1) * kHeadDim + c0) =
                    pack_bf16x2_f(acc[n][2], acc[n][3]);
            }
        }
    }
    __syncthreads();

    // 5. Load V[64, 128] scaled by beta into s_kv, then U0[64, 128] = T_bf * V_scaled -> u_buf.
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int r = warp * 8 + sub;
        const int d0 = lane * 4;
        if (r < c_len) {
            const float b = s_beta[r];
            const uint2 vraw = *reinterpret_cast<const uint2*>(
                conv_qkv + static_cast<uint64_t>(r_base + r) * qkv_stride + 2 * key_dim +
                h * kHeadDim + d0);
            *reinterpret_cast<uint2*>(&s_kv[r * kHeadDim + swiz(r, d0)]) =
                make_uint2(pack_bf16x2_f(bf16_lo(vraw.x) * b, bf16_hi(vraw.x) * b),
                           pack_bf16x2_f(bf16_lo(vraw.y) * b, bf16_hi(vraw.y) * b));
        } else {
            *reinterpret_cast<uint2*>(&s_kv[r * kHeadDim + swiz(r, d0)]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f;
            acc[n][1] = 0.0f;
            acc[n][2] = 0.0f;
            acc[n][3] = 0.0f;
        }
        for (int kk = 0; kk <= wm; ++kk) {
            uint32_t a[4];
            const int ar = r_tile + ldm_row;
            ldmatrix_x4(a, smem_addr(&s_t_bf[ar * 64 + swiz(ar, kk * 16 + ldm_col)]));
            const int br = kk * 16 + (lane & 15);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_kv[br * kHeadDim + swiz(br, d_tile + n * 8)]));
                mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        const int row0 = r_tile + g;
        const int row1 = row0 + 8;
        const uint64_t h_base = static_cast<uint64_t>(h) * rows + r_base;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = d_tile + n * 8 + 2 * t;
            if (row0 < c_len) {
                *reinterpret_cast<uint32_t*>(u_buf + (h_base + row0) * kHeadDim + c0) =
                    pack_bf16x2_f(acc[n][0], acc[n][1]);
            }
            if (row1 < c_len) {
                *reinterpret_cast<uint32_t*>(u_buf + (h_base + row1) * kHeadDim + c0) =
                    pack_bf16x2_f(acc[n][2], acc[n][3]);
            }
        }
    }
}

// Stage 2: Recurrent chunk-64 state scan across chunks with double-buffered `cp.async`
// pipelining of W / Q_norm / K_norm behind Tensor Core MMAs.
// Keeps F32 state S[128, 32] in warp MMA registers (`s_reg[4][4]`) across all 64-token chunks.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps). Static SMEM: 48,640 B (< 48 KiB, 0 spills).
namespace {

// kStateFmt: 0 = F32, 1 = FP16, 2 = BF16.
template <int kStateFmt>
__device__ __forceinline__ void gdn_chunk64_state_impl(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, void* __restrict__ state_raw, int rows, int num_k_heads,
    int num_v_heads) {
    using siphon_ptx::cp_async16_ca_zfill;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::ldmatrix_x2_trans;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kChunk = 64;
    constexpr int kVTile = 32;

    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kh = h / (num_v_heads / num_k_heads);
    const int v_col_base = v_tile * kVTile;

    __shared__ __align__(16) __nv_bfloat16 s_a[2][kChunk][kHeadDim];  // Double-buffered (32,768 B)
    __shared__ __align__(16) __nv_bfloat16 s_sbf[kHeadDim][40];       // 10,240 B
    __shared__ __align__(16) __nv_bfloat16 s_u[kChunk][40];           // 5,120 B
    __shared__ float s_eg[kChunk];
    __shared__ float s_et[kChunk];

    auto swiz = [](int row, int col) -> int { return col ^ ((row & 7) << 3); };
    auto pack_bf16x2_f = [](float lo, float hi) -> uint32_t {
        const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
        const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };

    float s_reg[4][4];
    const int s_kr0 = warp * 16 + g;
    const int s_kr1 = s_kr0 + 8;
    if constexpr (kStateFmt == 0) {
        const float* s_head =
            reinterpret_cast<const float*>(state_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            s_reg[n][0] = s_head[s_kr0 * kHeadDim + vc];
            s_reg[n][1] = s_head[s_kr0 * kHeadDim + vc + 1];
            s_reg[n][2] = s_head[s_kr1 * kHeadDim + vc];
            s_reg[n][3] = s_head[s_kr1 * kHeadDim + vc + 1];
        }
    } else if constexpr (kStateFmt == 3) {
        const uint8_t* s_head =
            reinterpret_cast<const uint8_t*>(state_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        const float* s_scales = reinterpret_cast<const float*>(s_head + kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            const float sc0 = s_scales[vc];
            const float sc1 = s_scales[vc + 1];
            const float2 r0 = unpack_e4m3x2_scaled(
                *reinterpret_cast<const uint16_t*>(s_head + s_kr0 * kHeadDim + vc), sc0, sc1);
            const float2 r1 = unpack_e4m3x2_scaled(
                *reinterpret_cast<const uint16_t*>(s_head + s_kr1 * kHeadDim + vc), sc0, sc1);
            s_reg[n][0] = r0.x;
            s_reg[n][1] = r0.y;
            s_reg[n][2] = r1.x;
            s_reg[n][3] = r1.y;
        }
    } else {
        const uint16_t* s_head = reinterpret_cast<const uint16_t*>(state_raw) +
                                 static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
        constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            const float2 r0 = unpack_state2<kBf16>(
                *reinterpret_cast<const uint32_t*>(s_head + s_kr0 * kHeadDim + vc));
            const float2 r1 = unpack_state2<kBf16>(
                *reinterpret_cast<const uint32_t*>(s_head + s_kr1 * kHeadDim + vc));
            s_reg[n][0] = r0.x;
            s_reg[n][1] = r0.y;
            s_reg[n][2] = r1.x;
            s_reg[n][3] = r1.y;
        }
    }

    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 8;
    const int ldm_tr_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_tr_dim = ((lane >> 3) & 1) * 8;
    const int wm = warp >> 1;  // 0..3
    const int wn = warp & 1;   // 0..1
    const int r_tile = wm * 16;
    const int n_base = wn * 2;
    const int cp_d0 = (lane & 15) * 8;
    const int cp_r_off = warp * 8 + (lane >> 4);

    const uint64_t kh_row_base = static_cast<uint64_t>(kh) * rows;
    const uint64_t vh_row_base = static_cast<uint64_t>(h) * rows;

    auto issue_tile_cp_async = [&](int dst_buf, const __nv_bfloat16* src_base, uint64_t row_base_h,
                                   int r_base_c, int c_len_c) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r = cp_r_off + sub * 2;
            const int valid = (r < c_len_c) ? 16 : 0;
            const __nv_bfloat16* src =
                src_base + (row_base_h + r_base_c + (r < c_len_c ? r : 0)) * kHeadDim + cp_d0;
            cp_async16_ca_zfill(&s_a[dst_buf][r][swiz(r, cp_d0)], src, valid);
        }
        cp_async_commit();
    };

    // Prefetch chunk 0's W into s_a[0].
    int buf = 0;
    issue_tile_cp_async(0, w_buf, vh_row_base, 0, min(kChunk, rows));

    for (int r_base = 0; r_base < rows; r_base += kChunk) {
        const int c_len = min(kChunk, rows - r_base);
        const int nxt = buf ^ 1;

        // 1. Stage BF16 copy of S, load exp_g/exp_tail, and overlap Q_norm prefetch into s_a[nxt].
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = n * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(&s_sbf[s_kr0][vc]) =
                pack_bf16x2_f(s_reg[n][0], s_reg[n][1]);
            *reinterpret_cast<uint32_t*>(&s_sbf[s_kr1][vc]) =
                pack_bf16x2_f(s_reg[n][2], s_reg[n][3]);
        }
        if (tid < kChunk) {
            s_eg[tid] = (tid < c_len) ? exp_g_buf[vh_row_base + r_base + tid] : 0.0f;
            s_et[tid] = (tid < c_len) ? exp_tail_buf[vh_row_base + r_base + tid] : 0.0f;
        }
        issue_tile_cp_async(nxt, q_norm_buf, kh_row_base, r_base, c_len);
        cp_async_wait<1>();
        __syncthreads();

        // 2. U[64, 32] = U0[64, 32] - W[64, 128] * S[128, 32] (overlapped with Q_norm load).
        {
            float acc[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                const int ar = r_tile + ldm_row;
                ldmatrix_x4(a, smem_addr(&s_a[buf][ar][swiz(ar, kk * 16 + ldm_col)]));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(b, smem_addr(&s_sbf[kk * 16 + (lane & 15)][(n_base + n) * 8]));
                    mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c_loc = (n_base + n) * 8 + 2 * t;
                const int c_glb = v_col_base + c_loc;
                if (row0 < c_len) {
                    uint32_t* u_ptr = reinterpret_cast<uint32_t*>(
                        u_buf + (vh_row_base + r_base + row0) * kHeadDim + c_glb);
                    const uint32_t u0_pk = *u_ptr;
                    const uint32_t u_pk =
                        pack_bf16x2_f(bf16_lo(u0_pk) - acc[n][0], bf16_hi(u0_pk) - acc[n][1]);
                    *u_ptr = u_pk;
                    *reinterpret_cast<uint32_t*>(&s_u[row0][c_loc]) = u_pk;
                } else {
                    *reinterpret_cast<uint32_t*>(&s_u[row0][c_loc]) = 0u;
                }
                if (row1 < c_len) {
                    uint32_t* u_ptr = reinterpret_cast<uint32_t*>(
                        u_buf + (vh_row_base + r_base + row1) * kHeadDim + c_glb);
                    const uint32_t u0_pk = *u_ptr;
                    const uint32_t u_pk =
                        pack_bf16x2_f(bf16_lo(u0_pk) - acc[n][2], bf16_hi(u0_pk) - acc[n][3]);
                    *u_ptr = u_pk;
                    *reinterpret_cast<uint32_t*>(&s_u[row1][c_loc]) = u_pk;
                } else {
                    *reinterpret_cast<uint32_t*>(&s_u[row1][c_loc]) = 0u;
                }
            }
        }
        __syncthreads();

        // 3. Issue K_norm prefetch into s_a[buf], wait for Q_norm in s_a[nxt], compute QS.
        issue_tile_cp_async(buf, k_norm_buf, kh_row_base, r_base, c_len);
        cp_async_wait<1>();
        __syncthreads();
        {
            float acc[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                const int ar = r_tile + ldm_row;
                ldmatrix_x4(a, smem_addr(&s_a[nxt][ar][swiz(ar, kk * 16 + ldm_col)]));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(b, smem_addr(&s_sbf[kk * 16 + (lane & 15)][(n_base + n) * 8]));
                    mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
            const float eg0 = s_eg[row0];
            const float eg1 = s_eg[row1];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c_glb = v_col_base + (n_base + n) * 8 + 2 * t;
                if (row0 < c_len) {
                    *reinterpret_cast<uint32_t*>(qs_buf + (vh_row_base + r_base + row0) * kHeadDim +
                                                 c_glb) =
                        pack_bf16x2_f(eg0 * acc[n][0], eg0 * acc[n][1]);
                }
                if (row1 < c_len) {
                    *reinterpret_cast<uint32_t*>(qs_buf + (vh_row_base + r_base + row1) * kHeadDim +
                                                 c_glb) =
                        pack_bf16x2_f(eg1 * acc[n][2], eg1 * acc[n][3]);
                }
            }
        }
        __syncthreads();

        // 4. Prefetch next chunk's W into s_a[nxt], wait for K_norm in s_a[buf], scale -> Khat.
        const bool has_next = (r_base + kChunk) < rows;
        if (has_next) {
            issue_tile_cp_async(nxt, w_buf, vh_row_base, r_base + kChunk,
                                min(kChunk, rows - (r_base + kChunk)));
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int r = warp * 8 + sub;
            const int d0 = lane * 4;
            const float sc = s_et[r];
            uint2* kp = reinterpret_cast<uint2*>(&s_a[buf][r][swiz(r, d0)]);
            const uint2 kv = *kp;
            *kp = make_uint2(pack_bf16x2_f(bf16_lo(kv.x) * sc, bf16_hi(kv.x) * sc),
                             pack_bf16x2_f(bf16_lo(kv.y) * sc, bf16_hi(kv.y) * sc));
        }
        const float decay_chunk = s_eg[c_len - 1];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] *= decay_chunk;
            s_reg[n][1] *= decay_chunk;
            s_reg[n][2] *= decay_chunk;
            s_reg[n][3] *= decay_chunk;
        }
        __syncthreads();

        // 5. State update: S[128, 32] += Khat^T[128, 64] * U[64, 32] (overlapped with next W load).
        const int k_row_base = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int tok_base = kk * 16;
            uint32_t a[4];
            const int atok = tok_base + ldm_tr_tok;
            ldmatrix_x4_trans(a, smem_addr(&s_a[buf][atok][swiz(atok, k_row_base + ldm_tr_dim)]));
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_u[tok_base + (lane & 15)][n * 8]));
                mma_bf16_m16n8k16(s_reg[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        __syncthreads();
        buf = nxt;
    }

    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(state_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            s_head[s_kr0 * kHeadDim + vc] = s_reg[n][0];
            s_head[s_kr0 * kHeadDim + vc + 1] = s_reg[n][1];
            s_head[s_kr1 * kHeadDim + vc] = s_reg[n][2];
            s_head[s_kr1 * kHeadDim + vc + 1] = s_reg[n][3];
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(state_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        // Reuse dead `s_a[0]` SMEM for `[8 warps][32 v_cols]` per-column amax reduction.
        float* smem_amax = reinterpret_cast<float*>(&s_a[0][0][0]);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float m0 = fmaxf(fabsf(s_reg[n][0]), fabsf(s_reg[n][2]));
            float m1 = fmaxf(fabsf(s_reg[n][1]), fabsf(s_reg[n][3]));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
            if (g == 0) {
                const int cl = n * 8 + 2 * t;
                smem_amax[warp * 32 + cl] = m0;
                smem_amax[warp * 32 + cl + 1] = m1;
            }
        }
        __syncthreads();
        if (tid < 32) {
            float am = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                am = fmaxf(am, smem_amax[w * 32 + tid]);
            }
            const float sc = gdn_fp8_col_scale(am);
            s_scales[v_col_base + tid] = sc;
            smem_amax[tid] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int cl = n * 8 + 2 * t;
            const int vc = v_col_base + cl;
            const float inv0 = smem_amax[cl];
            const float inv1 = smem_amax[cl + 1];
            *reinterpret_cast<uint16_t*>(s_head + s_kr0 * kHeadDim + vc) =
                pack_e4m3x2_f32(s_reg[n][0] * inv0, s_reg[n][1] * inv1);
            *reinterpret_cast<uint16_t*>(s_head + s_kr1 * kHeadDim + vc) =
                pack_e4m3x2_f32(s_reg[n][2] * inv0, s_reg[n][3] * inv1);
        }
    } else {
        uint16_t* s_head = reinterpret_cast<uint16_t*>(state_raw) +
                           static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
        constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(s_head + s_kr0 * kHeadDim + vc) =
                pack_state2<kBf16>(s_reg[n][0], s_reg[n][1]);
            *reinterpret_cast<uint32_t*>(s_head + s_kr1 * kHeadDim + vc) =
                pack_state2<kBf16>(s_reg[n][2], s_reg[n][3]);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_gdn_chunk64_state(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, float* __restrict__ state, int rows, int num_k_heads,
    int num_v_heads) {
    gdn_chunk64_state_impl<0>(q_norm_buf, k_norm_buf, w_buf, u_buf, qs_buf, exp_g_buf, exp_tail_buf,
                              state, rows, num_k_heads, num_v_heads);
}

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_gdn_chunk64_state_fp16(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, uint16_t* __restrict__ state, int rows, int num_k_heads,
    int num_v_heads) {
    gdn_chunk64_state_impl<1>(q_norm_buf, k_norm_buf, w_buf, u_buf, qs_buf, exp_g_buf, exp_tail_buf,
                              state, rows, num_k_heads, num_v_heads);
}

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_gdn_chunk64_state_bf16(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, uint16_t* __restrict__ state, int rows, int num_k_heads,
    int num_v_heads) {
    gdn_chunk64_state_impl<2>(q_norm_buf, k_norm_buf, w_buf, u_buf, qs_buf, exp_g_buf, exp_tail_buf,
                              state, rows, num_k_heads, num_v_heads);
}

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_gdn_chunk64_state_fp8(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, uint8_t* __restrict__ state, int rows, int num_k_heads,
    int num_v_heads) {
    gdn_chunk64_state_impl<3>(q_norm_buf, k_norm_buf, w_buf, u_buf, qs_buf, exp_g_buf, exp_tail_buf,
                              state, rows, num_k_heads, num_v_heads);
}

// Stage 3: Intra-chunk output O = QS + tril(Q*K^T)*exp(g_i-g_j) * U via Tensor Cores.
// Grid: (ceil(rows / 64), num_v_heads), Block: 256 (8 warps). Static SMEM: 41,216 B (2 CTAs/SM).
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_gdn_chunk64_out(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ u_buf, const __nv_bfloat16* __restrict__ qs_buf,
    const float* __restrict__ gamma_buf, __nv_bfloat16* __restrict__ core_out, int rows,
    int num_k_heads, int num_v_heads) {
    using siphon_ptx::ldmatrix_x2;
    using siphon_ptx::ldmatrix_x2_trans;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kChunk = 64;
    constexpr float kLog2E = 1.4426950408889634f;

    const int chunk_idx = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int r_base = chunk_idx * kChunk;
    if (r_base >= rows || h >= num_v_heads) return;
    const int c_len = min(kChunk, rows - r_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kh = h / (num_v_heads / num_k_heads);
    const int value_dim = num_v_heads * kHeadDim;

    __shared__ __align__(16) __nv_bfloat16 s_qu[kChunk][kHeadDim];  // XOR-swizzled (16,384 B)
    __shared__ __align__(16) __nv_bfloat16 s_k[kChunk][kHeadDim];   // XOR-swizzled (16,384 B)
    __shared__ __align__(16) __nv_bfloat16 s_p[kChunk][kChunk];     // XOR-swizzled (8,192 B)
    __shared__ float s_gamma[kChunk];

    auto swiz = [](int row, int col) -> int { return col ^ ((row & 7) << 3); };
    auto pack_bf16x2_f = [](float lo, float hi) -> uint32_t {
        const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
        const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };

    const uint64_t kh_base = static_cast<uint64_t>(kh) * rows + r_base;
    const uint64_t vh_base = static_cast<uint64_t>(h) * rows + r_base;

    // 1. Load Q_norm, K_norm, gamma into SMEM.
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int r = warp * 8 + sub;
        const int d0 = lane * 4;
        if (r < c_len) {
            *reinterpret_cast<uint2*>(&s_qu[r][swiz(r, d0)]) =
                *reinterpret_cast<const uint2*>(q_norm_buf + (kh_base + r) * kHeadDim + d0);
            *reinterpret_cast<uint2*>(&s_k[r][swiz(r, d0)]) =
                *reinterpret_cast<const uint2*>(k_norm_buf + (kh_base + r) * kHeadDim + d0);
        } else {
            *reinterpret_cast<uint2*>(&s_qu[r][swiz(r, d0)]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_k[r][swiz(r, d0)]) = make_uint2(0u, 0u);
        }
    }
    if (tid < kChunk) {
        s_gamma[tid] = (tid < c_len) ? gamma_buf[vh_base + tid] : 0.0f;
    }
    __syncthreads();

    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 8;
    const int ldm_b_row = lane & 7;
    const int ldm_b_col = ((lane >> 3) & 1) * 8;
    const int wm = warp >> 1;  // 0..3
    const int wn = warp & 1;   // 0..1
    const int r_tile = wm * 16;

    // 2. Tensor Core GEMM: P[64, 64] = tril(Q * K^T) * exp(g_i - g_j) -> swizzled s_p.
    {
        const int c_tile = wn * 32;
        if (c_tile < r_tile + 16) {
            float acc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4];
                const int ar = r_tile + ldm_row;
                ldmatrix_x4(a, smem_addr(&s_qu[ar][swiz(ar, kk * 16 + ldm_col)]));
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (c_tile + n * 8 < r_tile + 16) {
                        uint32_t b[2];
                        const int br = c_tile + n * 8 + ldm_b_row;
                        ldmatrix_x2(b, smem_addr(&s_k[br][swiz(br, kk * 16 + ldm_b_col)]));
                        mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                    }
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
            const float gam0 = s_gamma[row0];
            const float gam1 = s_gamma[row1];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col0 = c_tile + n * 8 + 2 * t;
                const int col1 = col0 + 1;
                const float p00 =
                    (col0 <= row0) ? (acc[n][0] * exp2f((gam0 - s_gamma[col0]) * kLog2E)) : 0.0f;
                const float p01 =
                    (col1 <= row0) ? (acc[n][1] * exp2f((gam0 - s_gamma[col1]) * kLog2E)) : 0.0f;
                const float p10 =
                    (col0 <= row1) ? (acc[n][2] * exp2f((gam1 - s_gamma[col0]) * kLog2E)) : 0.0f;
                const float p11 =
                    (col1 <= row1) ? (acc[n][3] * exp2f((gam1 - s_gamma[col1]) * kLog2E)) : 0.0f;
                *reinterpret_cast<uint32_t*>(&s_p[row0][swiz(row0, col0)]) =
                    pack_bf16x2_f(p00, p01);
                *reinterpret_cast<uint32_t*>(&s_p[row1][swiz(row1, col0)]) =
                    pack_bf16x2_f(p10, p11);
            }
        } else {
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col0 = c_tile + n * 8 + 2 * t;
                *reinterpret_cast<uint32_t*>(&s_p[row0][swiz(row0, col0)]) = 0u;
                *reinterpret_cast<uint32_t*>(&s_p[row1][swiz(row1, col0)]) = 0u;
            }
        }
    }
    __syncthreads();

    // 3. Overwrite s_qu with U[64, 128] from u_buf.
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int r = warp * 8 + sub;
        const int d0 = lane * 4;
        if (r < c_len) {
            *reinterpret_cast<uint2*>(&s_qu[r][swiz(r, d0)]) =
                *reinterpret_cast<const uint2*>(u_buf + (vh_base + r) * kHeadDim + d0);
        } else {
            *reinterpret_cast<uint2*>(&s_qu[r][swiz(r, d0)]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 4. Tensor Core GEMM: O[64, 128] = QS[64, 128] + P[64, 64] * U[64, 128] -> core_out.
    {
        const int d_tile = wn * 64;
        const int row0 = r_tile + g;
        const int row1 = row0 + 8;
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = d_tile + n * 8 + 2 * t;
            if (row0 < c_len) {
                const uint32_t qs0 =
                    *reinterpret_cast<const uint32_t*>(qs_buf + (vh_base + row0) * kHeadDim + c0);
                acc[n][0] = bf16_lo(qs0);
                acc[n][1] = bf16_hi(qs0);
            } else {
                acc[n][0] = 0.0f;
                acc[n][1] = 0.0f;
            }
            if (row1 < c_len) {
                const uint32_t qs1 =
                    *reinterpret_cast<const uint32_t*>(qs_buf + (vh_base + row1) * kHeadDim + c0);
                acc[n][2] = bf16_lo(qs1);
                acc[n][3] = bf16_hi(qs1);
            } else {
                acc[n][2] = 0.0f;
                acc[n][3] = 0.0f;
            }
        }
        for (int kk = 0; kk <= wm; ++kk) {
            uint32_t a[4];
            const int ar = r_tile + ldm_row;
            ldmatrix_x4(a, smem_addr(&s_p[ar][swiz(ar, kk * 16 + ldm_col)]));
            const int br = kk * 16 + (lane & 15);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_qu[br][swiz(br, d_tile + n * 8)]));
                mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = d_tile + n * 8 + 2 * t;
            if (row0 < c_len) {
                *reinterpret_cast<uint32_t*>(
                    core_out + static_cast<uint64_t>(r_base + row0) * value_dim + h * kHeadDim +
                    c0) = pack_bf16x2_f(acc[n][0], acc[n][1]);
            }
            if (row1 < c_len) {
                *reinterpret_cast<uint32_t*>(
                    core_out + static_cast<uint64_t>(r_base + row1) * value_dim + h * kHeadDim +
                    c0) = pack_bf16x2_f(acc[n][2], acc[n][3]);
            }
        }
    }
}

// `Qwen4MoeTextRMSNormGated`: RMSNorm(x, eps) -> bf16 * weight (NO +1!) * act(gate_f32).
// Vectorized 1-warp-per-head (`uint2` = 4 BF16s/lane, 0 SMEM, 0 `__syncthreads()`, PDL).
// Supports 1 warp/CTA (`Block = 32`) for small `total_heads` and 4 warps/CTA (`Block = 128`)
// for larger batches (`total_heads >= 128`). `use_sigmoid != 0` uses sigmoid, else silu.
// Grid: ceil(total_heads / warps_per_cta), Block: 32 or 128.
extern "C" __global__ void qwen4_rms_norm_gated(const __nv_bfloat16* x,
                                                const __nv_bfloat16* gate,
                                                const __nv_bfloat16* __restrict__ weight,
                                                __nv_bfloat16* __restrict__ out, int total_heads,
                                                float eps, int use_sigmoid) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int idx = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (idx >= total_heads) return;

    // Preload read-only norm weight + earlier-stage `gate` (`z_in`, written by `in_proj_z` before
    // `conv1d` and `gdn_recurrence`) and evaluate the activation (`silu`/`sigmoid`) before
    // `pdl_wait()`, hiding both global reads and 4 `expf` calls behind the GDN recurrence.
    const uint64_t head_base = static_cast<uint64_t>(idx) * 128;
    const uint2 wv = reinterpret_cast<const uint2*>(weight)[lane];
    uint2 gv;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(gv.x), "=r"(gv.y)
                 : "l"(reinterpret_cast<const uint2*>(gate + head_base) + lane)
                 : "memory");
    const float g0 = bf16_lo(gv.x), g1 = bf16_hi(gv.x);
    const float g2 = bf16_lo(gv.y), g3 = bf16_hi(gv.y);
    const float act0 = use_sigmoid ? sigmoidf_fast(g0) : siluf(g0);
    const float act1 = use_sigmoid ? sigmoidf_fast(g1) : siluf(g1);
    const float act2 = use_sigmoid ? sigmoidf_fast(g2) : siluf(g2);
    const float act3 = use_sigmoid ? sigmoidf_fast(g3) : siluf(g3);
    pdl_wait();
    pdl_trigger();

    const uint2 xv = reinterpret_cast<const uint2*>(x + head_base)[lane];

    const float x0 = bf16_lo(xv.x), x1 = bf16_hi(xv.x);
    const float x2 = bf16_lo(xv.y), x3 = bf16_hi(xv.y);
    const float sum_sq = warp_sum(fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0))));
    const float inv_rms = rsqrtf(sum_sq / 128.0f + eps);

    auto norm_elem = [&](float xi, float wi, float act) -> __nv_bfloat16 {
        const float n = bf16_to_f32(f32_to_bf16(xi * inv_rms));
        const float sc = bf16_to_f32(f32_to_bf16(wi * n));
        return f32_to_bf16(sc * act);
    };
    const __nv_bfloat16 o0 = norm_elem(x0, bf16_lo(wv.x), act0);
    const __nv_bfloat16 o1 = norm_elem(x1, bf16_hi(wv.x), act1);
    const __nv_bfloat16 o2 = norm_elem(x2, bf16_lo(wv.y), act2);
    const __nv_bfloat16 o3 = norm_elem(x3, bf16_hi(wv.y), act3);

    uint2 out_v;
    out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(o0)) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(o1)) << 16);
    out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(o2)) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(o3)) << 16);
    reinterpret_cast<uint2*>(out + head_base)[lane] = out_v;
}

// Vectorized prefill `Qwen4MoeTextRMSNormGated` (`uint2` = 4 BF16s/lane, 1 warp = 1 head of 128,
// ZERO `__syncthreads()`!) with optional fused MXFP8 quantization (`x_q != nullptr`, skipping
// the dead BF16 write to `out` when `out == nullptr`).
// Grid: ceil(total_heads / 4), Block: 128 (4 warps).
extern "C" __global__ void qwen4_rms_norm_gated_vec4(
    const __nv_bfloat16* x, const __nv_bfloat16* gate,
    const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ x_q, uint8_t* __restrict__ x_s, int total_heads, float eps,
    int use_sigmoid) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const uint2 wv = (idx < total_heads) ? reinterpret_cast<const uint2*>(weight)[lane]
                                         : make_uint2(0u, 0u);
    pdl_wait();
    pdl_trigger();
    if (idx >= total_heads) return;

    const uint64_t head_base = static_cast<uint64_t>(idx) * 128;
    const uint2 xv = reinterpret_cast<const uint2*>(x + head_base)[lane];
    const uint2 gv = reinterpret_cast<const uint2*>(gate + head_base)[lane];

    const float x0 = bf16_lo(xv.x), x1 = bf16_hi(xv.x);
    const float x2 = bf16_lo(xv.y), x3 = bf16_hi(xv.y);
    const float sum_sq = warp_sum(fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0))));
    const float inv_rms = rsqrtf(sum_sq / 128.0f + eps);

    auto norm_elem = [&](float xi, float wi, float gi) -> __nv_bfloat16 {
        const float n = bf16_to_f32(f32_to_bf16(xi * inv_rms));
        const float sc = bf16_to_f32(f32_to_bf16(wi * n));
        const float act = use_sigmoid ? sigmoidf_fast(gi) : siluf(gi);
        return f32_to_bf16(sc * act);
    };
    const __nv_bfloat16 o0 = norm_elem(x0, bf16_lo(wv.x), bf16_lo(gv.x));
    const __nv_bfloat16 o1 = norm_elem(x1, bf16_hi(wv.x), bf16_hi(gv.x));
    const __nv_bfloat16 o2 = norm_elem(x2, bf16_lo(wv.y), bf16_lo(gv.y));
    const __nv_bfloat16 o3 = norm_elem(x3, bf16_hi(wv.y), bf16_hi(gv.y));

    if (out != nullptr) {
        uint2 out_v;
        out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(o0)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o1)) << 16);
        out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(o2)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o3)) << 16);
        reinterpret_cast<uint2*>(out + head_base)[lane] = out_v;
    }

    if (x_q != nullptr) {
        const float f0 = bf16_to_f32(o0), f1 = bf16_to_f32(o1);
        const float f2 = bf16_to_f32(o2), f3 = bf16_to_f32(o3);
        // 8 consecutive lanes x 4 elems = 32 contiguous elements = 1 MXFP8 block.
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float raw = __fmul_rn(amax, 1.0f / 448.0f);
        const float min_scale = 0x1p-127f;
        int exponent = ((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23;
        exponent = raw <= min_scale ? 0 : min(exponent, 254);
        exponent = raw != raw ? 255 : exponent;
        const float scale = fmaxf(__int_as_float(exponent << 23), min_scale);
        float inverse = (exponent == 0) ? 0x1p127f : __frcp_rn(scale);
        inverse = (exponent == 255) ? 0.0f : inverse;

        float v0 = __fmul_rn(f0, inverse), v1 = __fmul_rn(f1, inverse);
        float v2 = __fmul_rn(f2, inverse), v3 = __fmul_rn(f3, inverse);
        v0 = (v0 != v0) ? v0 : fminf(fmaxf(v0, -448.0f), 448.0f);
        v1 = (v1 != v1) ? v1 : fminf(fmaxf(v1, -448.0f), 448.0f);
        v2 = (v2 != v2) ? v2 : fminf(fmaxf(v2, -448.0f), 448.0f);
        v3 = (v3 != v3) ? v3 : fminf(fmaxf(v3, -448.0f), 448.0f);
        const uint32_t lo2 = static_cast<uint32_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
        const uint32_t hi2 = static_cast<uint32_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3));
        reinterpret_cast<uint32_t*>(x_q + head_base)[lane] = lo2 | (hi2 << 16);
        if ((lane & 7) == 0) {
            x_s[(head_base >> 5) + (lane >> 3)] = static_cast<uint8_t>(exponent);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Qwen Sparse Attention (QSA) & Indexer
// ---------------------------------------------------------------------------

// Splits `q_proj_out [rows, num_q_heads, 512]` into Q (normed + partial RoPE 64) and gate,
// norms + partial RoPEs K and writes K & V into the layer's KV cache at `pos = *pos_ptr + r`.
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256 (= head_dim).
extern "C" __global__ void qwen4_qsa_prep_kv(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_proj_out,
    const __nv_bfloat16* __restrict__ v_proj_out, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ start_pos_ptr,
    const int32_t* branch_parent_ptr, const int32_t* rope_delta_ptr, const int32_t* mrope_t,
    const int32_t* mrope_h, const int32_t* mrope_w, int rows, int num_q_heads, int num_kv_heads,
    float eps, float rope_theta) {
    constexpr int kHeadDim = 256;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || d >= kHeadDim) return;

    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int pos = start_pos + r;
    const int rope_pos =
        ((branch_parent_ptr != nullptr && r == rows - 1) ? (start_pos + branch_parent_ptr[0] + 1)
                                                        : pos) +
        rope_delta;
    const bool use_mrope = (mrope_t != nullptr);
    const int pt = use_mrope ? mrope_t[r] : rope_pos;
    const int ph = use_mrope ? mrope_h[r] : rope_pos;
    const int pw = use_mrope ? mrope_w[r] : rope_pos;

    if (bh < num_q_heads) {
        const uint64_t in_base =
            (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d]))));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        apply_partial_mrope_64(rot_buf, pt, ph, pw, rope_theta);
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base =
            (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;
        v_cache[cache_base + d] = v_proj_out[in_base + d];

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d]))));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        apply_partial_mrope_64(rot_buf, pt, ph, pw, rope_theta);
        __syncthreads();
        k_cache[cache_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : kn);
    }
}

// Per-32-element group FP8-E4M3 variant of `qwen4_qsa_prep_kv`: writes quantized K/V bytes
// (`[cap, num_kv_heads, 256]`) and BF16 group scales (`[cap, num_kv_heads, 8]`) to either GPU
// VRAM or page-locked, device-mapped host RAM (`HostMapped`).
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256 (= head_dim = 8 warps of 32).

// Per-32-element group NVFP4 (E2M1) variant of `qwen4_qsa_prep_kv_fp8`: writes packed E2M1
// bytes (`[cap, num_kv_heads, 128]`, half of FP8) and BF16 group scales (`[cap, num_kv_heads, 8]`)
// to `HostMapped` RAM (or GPU VRAM), halving host RAM and PCIe transfer bytes.
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_nvfp4(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, const int32_t* start_pos_ptr,
    const int32_t* branch_parent_ptr, const int32_t* rope_delta_ptr, int rows, int num_q_heads,
    int num_kv_heads, float eps, float rope_theta) {
    constexpr int kHeadDim = 256;
    constexpr int kPackedDim = kHeadDim / 2;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || d >= kHeadDim) return;

    const float qnw = (bh < num_q_heads) ? (1.0f + bf16_to_f32(q_norm_w[d])) : 0.0f;
    const float knw =
        (bh >= num_q_heads && bh < num_q_heads + num_kv_heads) ? (1.0f + bf16_to_f32(k_norm_w[d]))
                                                               : 0.0f;
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();
    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int pos = start_pos + r;
    const int rope_pos =
        ((branch_parent_ptr != nullptr && r == rows - 1) ? (start_pos + branch_parent_ptr[0] + 1)
                                                        : pos) +
        rope_delta;
    float rope_s = 0.0f;
    float rope_c = 1.0f;
    if (d < 32) {
        double sd, cd;
        sincos(static_cast<double>(rope_pos) * inv_freq, &sd, &cd);
        rope_s = static_cast<float>(sd);
        rope_c = static_cast<float>(cd);
    }

    if (bh < num_q_heads) {
        const uint64_t in_base =
            (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * qnw));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int warp = d >> 5;
        const int lane = d & 31;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base =
            (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kPackedDim;
        const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

        const float vv = bf16_to_f32(v_proj_out[in_base + d]);
        const float v_amax = warp_max(fabsf(vv));
        const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 6.0f, 1e-12f));
        const float v_inv = 1.0f / fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
        const float vv_hi = __shfl_xor_sync(0xffffffffu, vv, 1);
        if ((lane & 1) == 0) {
            v_q_cache[cache_base + (d >> 1)] = pack_e2m1x2_f32(vv * v_inv, vv_hi * v_inv);
        }
        if (lane == 0) v_s_cache[scale_base + warp] = v_s_bf16;

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * knw));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        const float kf = d < 64 ? rot_buf[d] : kn;
        const float k_amax = warp_max(fabsf(kf));
        const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 6.0f, 1e-12f));
        const float k_inv = 1.0f / fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
        const float kf_hi = __shfl_xor_sync(0xffffffffu, kf, 1);
        if ((lane & 1) == 0) {
            k_q_cache[cache_base + (d >> 1)] = pack_e2m1x2_f32(kf * k_inv, kf_hi * k_inv);
        }
        if (lane == 0) k_s_cache[scale_base + warp] = k_s_bf16;
    }
}

// Fused QSA `prep_kv_fp8` + `indexer_update_k` for dense decode/verify (`rows <= 8`, `!run_select`):
// adds 1 extra CTA (`bh == num_q_heads + num_kv_heads`, `r == 0`, `d < 128`) running exact
// sequential `qwen4_qsa_indexer_update_k`, eliminating the `aux_stream` fork/join and 10 kernel
// launches per step while preserving an unbroken PDL chain into QSA attention.
// Grid: (rows, num_q_heads + num_kv_heads + 1), Block: 256.
// FP8 compressed indexer key cache layout: 8 groups (32 tokens) per 1,056-byte superblock
// (33 exact 32-byte L2 sectors, 32-byte aligned):
//   bytes [0..1024):   8 x 128 E4M3 elements (128B per group, 16B aligned)
//   bytes [1024..1056): 8 x f32 per-group absmax/448 scales (32B sector)
// Total: 132 B/group = 33 B/tok/layer = 330 B/tok across 10 QSA layers (~1.94x smaller than BF16).
constexpr uint64_t kIdxFp8BlockBytes = 1056ull;

__device__ __forceinline__ uint4 e4m3x8_to_bf16x8(uint2 raw) {
    using siphon_quant::e4m3x2_to_bf16x2;
    return make_uint4(
        e4m3x2_to_bf16x2(raw.x & 0xffffu),
        e4m3x2_to_bf16x2(raw.x >> 16),
        e4m3x2_to_bf16x2(raw.y & 0xffffu),
        e4m3x2_to_bf16x2(raw.y >> 16));
}

template <bool kFp8Idx>
__device__ __forceinline__ void store_k_comp_group(
    void* __restrict__ k_comp_cache, int g, int d, float val, float* smem4) {
    if constexpr (!kFp8Idx) {
        reinterpret_cast<__nv_bfloat16*>(k_comp_cache)[static_cast<uint64_t>(g) * 128 + d] =
            f32_to_bf16(val);
    } else {
        const int warp = d >> 5;
        const int lane = d & 31;
        const float wm = warp_max(fabsf(val));
        if (lane == 0) smem4[warp] = wm;
        __syncthreads();
        const float gmax = fmaxf(fmaxf(smem4[0], smem4[1]), fmaxf(smem4[2], smem4[3]));
        const float scale = fmaxf(gmax * (1.0f / 448.0f), 1e-12f);
        const float inv_scale = 1.0f / scale;
        const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
        const int sub = g & 7;
        uint8_t* base = reinterpret_cast<uint8_t*>(k_comp_cache) + blk_off;
        base[static_cast<uint64_t>(sub) * 128 + d] = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3));
        if (d == 0) {
            reinterpret_cast<float*>(base + 1024)[sub] = scale;
        }
    }
}

// Quantizes a single 128-dim BF16 leaf compressed indexer key into FP8 group `g`.
// Grid: 1, Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_write_leaf_fp8(
    const __nv_bfloat16* __restrict__ leaf_k_comp, uint8_t* __restrict__ k_comp_fp8, int g) {
    const int d = static_cast<int>(threadIdx.x);
    if (d >= 128) return;
    __shared__ float smem[4];
    store_k_comp_group<true>(k_comp_fp8, g, d, bf16_to_f32(leaf_k_comp[d]), smem);
}

template <bool kFp8Idx>
__device__ __forceinline__ void qsa_prep_kv_idx_k_fp8_body(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, __nv_bfloat16* idx_tail,
    void* __restrict__ k_comp_cache, const int32_t* start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    constexpr int kHeadDim = 256;
    constexpr int kIdxDim = 128;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || d >= kHeadDim) return;

    const int kv_end = num_q_heads + num_kv_heads;
    const bool is_idx = (bh == kv_end);
    if (is_idx && r > 0) return;

    const float qnw = (bh < num_q_heads) ? (1.0f + bf16_to_f32(q_norm_w[d])) : 0.0f;
    const float knw =
        (bh >= num_q_heads && bh < kv_end) ? (1.0f + bf16_to_f32(k_norm_w[d])) : 0.0f;
    const float idx_k_ln =
        (is_idx && d < kIdxDim) ? (1.0f + bf16_to_f32(idx_k_ln_w[d])) : 0.0f;
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;

    if (is_idx) {
        const int warp = d >> 5;
        const int lane = d & 31;
        for (int rr = 0; rr < rows; ++rr) {
            const int pos = start_pos + rr;
            const int slot = pos & 3;
            if (d < kIdxDim) {
                idx_tail[slot * kIdxDim + d] =
                    idx_qk[static_cast<uint64_t>(rr) * (5 * kIdxDim) + 4 * kIdxDim + d];
            }
            if (slot == 3) {
                float km = 0.0f;
                if (d < kIdxDim) {
                    const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[1 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[2 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[3 * kIdxDim + d]));
                    km = bf16_to_f32(f32_to_bf16(mean_v));
                    const float wsum = warp_sum(km * km);
                    if (lane == 0) smem[warp] = wsum;
                }
                __syncthreads();
                float kn = 0.0f;
                if (d < kIdxDim) {
                    const float inv_rms =
                        rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
                    kn = bf16_to_f32(f32_to_bf16(km * inv_rms * idx_k_ln));
                    if (d < 64) rot_buf[d] = kn;
                }
                __syncthreads();
                const int g = pos >> 2;
                if (d < 32) {
                    double sd, cd;
                    sincos(static_cast<double>(g * 4 + rope_delta) * inv_freq, &sd, &cd);
                    const float s = static_cast<float>(sd);
                    const float c = static_cast<float>(cd);
                    const float x0 = rot_buf[d];
                    const float x1 = rot_buf[d + 32];
                    rot_buf[d] = fmaf(x0, c, -x1 * s);
                    rot_buf[d + 32] = fmaf(x1, c, x0 * s);
                }
                __syncthreads();
                if constexpr (!kFp8Idx) {
                    if (d < kIdxDim) {
                        reinterpret_cast<__nv_bfloat16*>(
                            k_comp_cache)[static_cast<uint64_t>(g) * kIdxDim + d] =
                            f32_to_bf16(d < 64 ? rot_buf[d] : kn);
                    }
                } else {
                    const float out_v = (d < kIdxDim) ? (d < 64 ? rot_buf[d] : kn) : 0.0f;
                    if (d < kIdxDim) {
                        const float wm = warp_max(fabsf(out_v));
                        if (lane == 0) smem[warp] = wm;
                    }
                    __syncthreads();
                    if (d < kIdxDim) {
                        const float gmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                        const float scale = fmaxf(gmax * (1.0f / 448.0f), 1e-12f);
                        const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
                        const int sub = g & 7;
                        uint8_t* base = reinterpret_cast<uint8_t*>(k_comp_cache) + blk_off;
                        base[static_cast<uint64_t>(sub) * 128 + d] = static_cast<uint8_t>(
                            __nv_cvt_float_to_fp8(out_v / scale, __NV_SATFINITE, __NV_E4M3));
                        if (d == 0) reinterpret_cast<float*>(base + 1024)[sub] = scale;
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    const int pos = start_pos + r;
    float rope_s = 0.0f;
    float rope_c = 1.0f;
    if (d < 32) {
        double sd, cd;
        sincos(static_cast<double>(pos + rope_delta) * inv_freq, &sd, &cd);
        rope_s = static_cast<float>(sd);
        rope_c = static_cast<float>(cd);
    }

    if (bh < num_q_heads) {
        const uint64_t in_base =
            (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * qnw));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int warp = d >> 5;
        const int lane = d & 31;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base =
            (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;
        const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

        const float vv = bf16_to_f32(v_proj_out[in_base + d]);
        const float v_amax = warp_max(fabsf(vv));
        const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 448.0f, 1e-12f));
        const float v_s = fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
        v_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(vv / v_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) v_s_cache[scale_base + warp] = v_s_bf16;

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * knw));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        const float kf = d < 64 ? rot_buf[d] : kn;
        const float k_amax = warp_max(fabsf(kf));
        const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 448.0f, 1e-12f));
        const float k_s = fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
        k_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(kf / k_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) k_s_cache[scale_base + warp] = k_s_bf16;
    }
}

extern "C" __global__ void qwen4_qsa_prep_kv_idx_k_fp8(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, __nv_bfloat16* idx_tail,
    __nv_bfloat16* __restrict__ k_comp_cache, const int32_t* start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    qsa_prep_kv_idx_k_fp8_body<false>(
        q_proj_out, k_proj_out, v_proj_out, idx_qk, q_norm_w, k_norm_w, idx_k_ln_w, q_out,
        gate_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, idx_tail, k_comp_cache,
        start_pos_ptr, rope_delta_ptr, rows, num_q_heads, num_kv_heads, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_prep_kv_idx_k_fp8_idxfp8(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, __nv_bfloat16* idx_tail,
    uint8_t* __restrict__ k_comp_cache, const int32_t* start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    qsa_prep_kv_idx_k_fp8_body<true>(
        q_proj_out, k_proj_out, v_proj_out, idx_qk, q_norm_w, k_norm_w, idx_k_ln_w, q_out,
        gate_out, k_q_cache, k_s_cache, v_q_cache, v_s_cache, idx_tail, k_comp_cache,
        start_pos_ptr, rope_delta_ptr, rows, num_q_heads, num_kv_heads, eps, rope_theta);
}

// Fused QSA indexer query prep (`blockIdx.x < rows * 4`) + sequential key tail/group update
// (`blockIdx.x == rows * 4`) for small batches (`rows < 4`, decode/verify) in sparse mode.
// Saves 1 kernel launch + serial dependency per QSA layer while staying bit-exact.
// Grid: rows * 4 + 1, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_prep_q_update_k_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    const __nv_bfloat16* __restrict__ k_ln_w, __nv_bfloat16* __restrict__ q_idx_out,
    __nv_bfloat16* idx_tail, void* __restrict__ k_comp_cache,
    const int32_t* start_pos_ptr, const int32_t* rope_delta_ptr, int rows, float eps,
    float rope_theta) {
    constexpr int kDim = 128;
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int q_blocks = rows * 4;
    if (bid > q_blocks || d >= kDim) return;

    const float ln_w =
        1.0f + bf16_to_f32((bid < q_blocks) ? q_ln_w[d] : k_ln_w[d]);
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < q_blocks) {
        const int r = bid >> 2;
        const int h = bid & 3;
        const int pos = start_pos + r;
        const float qv = bf16_to_f32(idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + h * kDim + d]);
        const float wsum = warp_sum(qv * qv);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * ln_w));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            double sd, cd;
            sincos(static_cast<double>(pos + rope_delta) * inv_freq, &sd, &cd);
            const float rope_s = static_cast<float>(sd);
            const float rope_c = static_cast<float>(cd);
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_idx_out[static_cast<uint64_t>(bid) * kDim + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        for (int r = 0; r < rows; ++r) {
            const int pos = start_pos + r;
            const int slot = pos & 3;
            idx_tail[slot * kDim + d] =
                idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
            if (slot == 3) {
                const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                              bf16_to_f32(idx_tail[1 * kDim + d]) +
                                              bf16_to_f32(idx_tail[2 * kDim + d]) +
                                              bf16_to_f32(idx_tail[3 * kDim + d]));
                const float km = bf16_to_f32(f32_to_bf16(mean_v));
                const float wsum = warp_sum(km * km);
                if (lane == 0) smem[warp] = wsum;
                __syncthreads();
                const float inv_rms =
                    rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
                const float kn = bf16_to_f32(f32_to_bf16(km * inv_rms * ln_w));
                if (d < 64) rot_buf[d] = kn;
                __syncthreads();
                const int g = pos >> 2;
                if (d < 32) {
                    double sd, cd;
                    sincos(static_cast<double>(g * 4 + rope_delta) * inv_freq, &sd, &cd);
                    const float s = static_cast<float>(sd);
                    const float c = static_cast<float>(cd);
                    const float x0 = rot_buf[d];
                    const float x1 = rot_buf[d + 32];
                    rot_buf[d] = fmaf(x0, c, -x1 * s);
                    rot_buf[d + 32] = fmaf(x1, c, x0 * s);
                }
                __syncthreads();
                store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_prep_q_update_k(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    const __nv_bfloat16* __restrict__ k_ln_w, __nv_bfloat16* __restrict__ q_idx_out,
    __nv_bfloat16* idx_tail, __nv_bfloat16* __restrict__ k_comp_cache,
    const int32_t* start_pos_ptr, const int32_t* rope_delta_ptr, int rows, float eps,
    float rope_theta) {
    qsa_indexer_prep_q_update_k_body<false>(
        idx_qk, q_ln_w, k_ln_w, q_idx_out, idx_tail, k_comp_cache, start_pos_ptr, rope_delta_ptr,
        rows, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_prep_q_update_k_fp8(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    const __nv_bfloat16* __restrict__ k_ln_w, __nv_bfloat16* __restrict__ q_idx_out,
    __nv_bfloat16* idx_tail, uint8_t* __restrict__ k_comp_cache,
    const int32_t* start_pos_ptr, const int32_t* rope_delta_ptr, int rows, float eps,
    float rope_theta) {
    qsa_indexer_prep_q_update_k_body<true>(
        idx_qk, q_ln_w, k_ln_w, q_idx_out, idx_tail, k_comp_cache, start_pos_ptr, rope_delta_ptr,
        rows, eps, rope_theta);
}

// Prefill-optimized QSA Q/K/V prep (1 CTA per row, 8 warps, 1 warp per 256-dim head):
// computes FP64 RoPE sin/cos ONCE per row (18x fewer FP64 pow+sincos), uses coalesced uint4
// loads/stores & uint2 FP8 cache stores, and performs RMSNorm + partial RoPE via warp shuffles.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_fp8_prefill(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_proj_out,
    const __nv_bfloat16* __restrict__ v_proj_out, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, const int32_t* __restrict__ start_pos_ptr,
    const int32_t* rope_delta_ptr, const int32_t* mrope_t, const int32_t* mrope_h,
    const int32_t* mrope_w, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    constexpr int kHeadDim = 256;
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = start_pos_ptr[0] + r;
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;

    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ uint4 s_qw[32];
    __shared__ uint4 s_kw[32];

    if (warp == 0) {
        s_qw[lane] = reinterpret_cast<const uint4*>(q_norm_w)[lane];
    } else if (warp == 1) {
        s_kw[lane] = reinterpret_cast<const uint4*>(k_norm_w)[lane];
    } else if (warp == 2) {
        const int rpos = (mrope_t != nullptr)
                             ? mrope_pair_pos(lane, mrope_t[r], mrope_h[r], mrope_w[r])
                             : (pos + rope_delta);
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * lane) / 64.0);
        double sd, cd;
        sincos(static_cast<double>(rpos) * inv_freq, &sd, &cd);
        s_sin[lane] = static_cast<float>(sd);
        s_cos[lane] = static_cast<float>(cd);
    }
    __syncthreads();

    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
        const __nv_bfloat16 a = f32_to_bf16(lo);
        const __nv_bfloat16 b = f32_to_bf16(hi);
        const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);
        const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);
        return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);
    };
    auto pack_fp8x4 = [](float a, float b, float c, float d, float s) -> uint32_t {
        const uint32_t b0 =
            static_cast<uint32_t>(__nv_cvt_float_to_fp8(a / s, __NV_SATFINITE, __NV_E4M3));
        const uint32_t b1 =
            static_cast<uint32_t>(__nv_cvt_float_to_fp8(b / s, __NV_SATFINITE, __NV_E4M3));
        const uint32_t b2 =
            static_cast<uint32_t>(__nv_cvt_float_to_fp8(c / s, __NV_SATFINITE, __NV_E4M3));
        const uint32_t b3 =
            static_cast<uint32_t>(__nv_cvt_float_to_fp8(d / s, __NV_SATFINITE, __NV_E4M3));
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    const int total_heads = num_q_heads + num_kv_heads;
    for (int bh = warp; bh < total_heads; bh += 8) {
        if (bh < num_q_heads) {
            const uint64_t in_base =
                (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
            const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
            reinterpret_cast<uint4*>(gate_out + out_base)[lane] =
                reinterpret_cast<const uint4*>(q_proj_out + in_base + kHeadDim)[lane];

            const uint4 q4 = reinterpret_cast<const uint4*>(q_proj_out + in_base)[lane];
            const uint4 w4 = s_qw[lane];
            float qv[8] = {bf16_lo(q4.x), bf16_hi(q4.x), bf16_lo(q4.y), bf16_hi(q4.y),
                           bf16_lo(q4.z), bf16_hi(q4.z), bf16_lo(q4.w), bf16_hi(q4.w)};
            float wv[8] = {bf16_lo(w4.x), bf16_hi(w4.x), bf16_lo(w4.y), bf16_hi(w4.y),
                           bf16_lo(w4.z), bf16_hi(w4.z), bf16_lo(w4.w), bf16_hi(w4.w)};
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq = fmaf(qv[k], qv[k], sum_sq);
            const float inv_rms = rsqrtf(warp_sum(sum_sq) / static_cast<float>(kHeadDim) + eps);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                qv[k] = bf16_to_f32(f32_to_bf16(qv[k] * inv_rms * (1.0f + wv[k])));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0xffffffffu, qv[k], 4);
                if (lane < 8) {
                    const int ri = (lane & 3) * 8 + k;
                    const float s = s_sin[ri];
                    const float c = s_cos[ri];
                    qv[k] = (lane < 4) ? fmaf(qv[k], c, -partner * s) : fmaf(qv[k], c, partner * s);
                }
            }
            uint4 res;
            res.x = pack_bf16x2(qv[0], qv[1]);
            res.y = pack_bf16x2(qv[2], qv[3]);
            res.z = pack_bf16x2(qv[4], qv[5]);
            res.w = pack_bf16x2(qv[6], qv[7]);
            reinterpret_cast<uint4*>(q_out + out_base)[lane] = res;
        } else {
            const int kh = bh - num_q_heads;
            const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
            const uint64_t cache_base =
                (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;
            const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

            // Value FP8 quantization (group size 32 = 4 lanes x 8 elems).
            const uint4 v4 = reinterpret_cast<const uint4*>(v_proj_out + in_base)[lane];
            float vv[8] = {bf16_lo(v4.x), bf16_hi(v4.x), bf16_lo(v4.y), bf16_hi(v4.y),
                           bf16_lo(v4.z), bf16_hi(v4.z), bf16_lo(v4.w), bf16_hi(v4.w)};
            float v_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) v_amax = fmaxf(v_amax, fabsf(vv[k]));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 1));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 2));
            const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 448.0f, 1e-12f));
            const float v_s = fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
            uint2 v_packed;
            v_packed.x = pack_fp8x4(vv[0], vv[1], vv[2], vv[3], v_s);
            v_packed.y = pack_fp8x4(vv[4], vv[5], vv[6], vv[7], v_s);
            reinterpret_cast<uint2*>(v_q_cache + cache_base)[lane] = v_packed;
            if ((lane & 3) == 0) v_s_cache[scale_base + (lane >> 2)] = v_s_bf16;

            // Key RMSNorm + partial RoPE + FP8 quantization.
            const uint4 k4 = reinterpret_cast<const uint4*>(k_proj_out + in_base)[lane];
            const uint4 kw4 = s_kw[lane];
            float kv[8] = {bf16_lo(k4.x), bf16_hi(k4.x), bf16_lo(k4.y), bf16_hi(k4.y),
                           bf16_lo(k4.z), bf16_hi(k4.z), bf16_lo(k4.w), bf16_hi(k4.w)};
            float kw[8] = {bf16_lo(kw4.x), bf16_hi(kw4.x), bf16_lo(kw4.y), bf16_hi(kw4.y),
                           bf16_lo(kw4.z), bf16_hi(kw4.z), bf16_lo(kw4.w), bf16_hi(kw4.w)};
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq = fmaf(kv[k], kv[k], sum_sq);
            const float inv_rms = rsqrtf(warp_sum(sum_sq) / static_cast<float>(kHeadDim) + eps);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                kv[k] = bf16_to_f32(f32_to_bf16(kv[k] * inv_rms * (1.0f + kw[k])));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0xffffffffu, kv[k], 4);
                if (lane < 8) {
                    const int ri = (lane & 3) * 8 + k;
                    const float s = s_sin[ri];
                    const float c = s_cos[ri];
                    kv[k] = (lane < 4) ? fmaf(kv[k], c, -partner * s) : fmaf(kv[k], c, partner * s);
                }
            }
            float k_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) k_amax = fmaxf(k_amax, fabsf(kv[k]));
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 1));
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 2));
            const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 448.0f, 1e-12f));
            const float k_s = fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
            uint2 k_packed;
            k_packed.x = pack_fp8x4(kv[0], kv[1], kv[2], kv[3], k_s);
            k_packed.y = pack_fp8x4(kv[4], kv[5], kv[6], kv[7], k_s);
            reinterpret_cast<uint2*>(k_q_cache + cache_base)[lane] = k_packed;
            if ((lane & 3) == 0) k_s_cache[scale_base + (lane >> 2)] = k_s_bf16;
        }
    }
}

// Prefill-optimized QSA Q/K/V prep for NVFP4-g32 host/GPU KV cache (`128 B` per KV head).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_nvfp4_prefill(
    const __nv_bfloat16* __restrict__ q_proj_out, const __nv_bfloat16* __restrict__ k_proj_out,
    const __nv_bfloat16* __restrict__ v_proj_out, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, const int32_t* __restrict__ start_pos_ptr,
    const int32_t* rope_delta_ptr, const int32_t* mrope_t, const int32_t* mrope_h,
    const int32_t* mrope_w, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    constexpr int kHeadDim = 256;
    constexpr int kPackedDim = kHeadDim / 2;
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = start_pos_ptr[0] + r;
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;

    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ uint4 s_qw[32];
    __shared__ uint4 s_kw[32];

    if (warp == 0) {
        s_qw[lane] = reinterpret_cast<const uint4*>(q_norm_w)[lane];
    } else if (warp == 1) {
        s_kw[lane] = reinterpret_cast<const uint4*>(k_norm_w)[lane];
    } else if (warp == 2) {
        const int rpos = (mrope_t != nullptr)
                             ? mrope_pair_pos(lane, mrope_t[r], mrope_h[r], mrope_w[r])
                             : (pos + rope_delta);
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * lane) / 64.0);
        double sd, cd;
        sincos(static_cast<double>(rpos) * inv_freq, &sd, &cd);
        s_sin[lane] = static_cast<float>(sd);
        s_cos[lane] = static_cast<float>(cd);
    }
    __syncthreads();

    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
        const __nv_bfloat16 a = f32_to_bf16(lo);
        const __nv_bfloat16 b = f32_to_bf16(hi);
        const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);
        const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);
        return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);
    };
    auto pack_e2m1x8 = [](const float (&v)[8], float inv) -> uint32_t {
        const uint32_t b0 = pack_e2m1x2_f32(v[0] * inv, v[1] * inv);
        const uint32_t b1 = pack_e2m1x2_f32(v[2] * inv, v[3] * inv);
        const uint32_t b2 = pack_e2m1x2_f32(v[4] * inv, v[5] * inv);
        const uint32_t b3 = pack_e2m1x2_f32(v[6] * inv, v[7] * inv);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    const int total_heads = num_q_heads + num_kv_heads;
    for (int bh = warp; bh < total_heads; bh += 8) {
        if (bh < num_q_heads) {
            const uint64_t in_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
            const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
            const uint4 q4 = reinterpret_cast<const uint4*>(q_proj_out + in_base)[lane];
            const uint4 g4 = reinterpret_cast<const uint4*>(q_proj_out + in_base + kHeadDim)[lane];
            reinterpret_cast<uint4*>(gate_out + out_base)[lane] = g4;

            const uint4 qw4 = s_qw[lane];
            float qv[8] = {bf16_lo(q4.x), bf16_hi(q4.x), bf16_lo(q4.y), bf16_hi(q4.y),
                           bf16_lo(q4.z), bf16_hi(q4.z), bf16_lo(q4.w), bf16_hi(q4.w)};
            float qw[8] = {bf16_lo(qw4.x), bf16_hi(qw4.x), bf16_lo(qw4.y), bf16_hi(qw4.y),
                           bf16_lo(qw4.z), bf16_hi(qw4.z), bf16_lo(qw4.w), bf16_hi(qw4.w)};
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq = fmaf(qv[k], qv[k], sum_sq);
            const float inv_rms = rsqrtf(warp_sum(sum_sq) / static_cast<float>(kHeadDim) + eps);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                qv[k] = bf16_to_f32(f32_to_bf16(qv[k] * inv_rms * (1.0f + qw[k])));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0xffffffffu, qv[k], 4);
                if (lane < 8) {
                    const int ri = (lane & 3) * 8 + k;
                    const float s = s_sin[ri];
                    const float c = s_cos[ri];
                    qv[k] = (lane < 4) ? fmaf(qv[k], c, -partner * s) : fmaf(qv[k], c, partner * s);
                }
            }
            uint4 res;
            res.x = pack_bf16x2(qv[0], qv[1]);
            res.y = pack_bf16x2(qv[2], qv[3]);
            res.z = pack_bf16x2(qv[4], qv[5]);
            res.w = pack_bf16x2(qv[6], qv[7]);
            reinterpret_cast<uint4*>(q_out + out_base)[lane] = res;
        } else {
            const int kh = bh - num_q_heads;
            const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
            const uint64_t cache_base =
                (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kPackedDim;
            const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

            const uint4 v4 = reinterpret_cast<const uint4*>(v_proj_out + in_base)[lane];
            float vv[8] = {bf16_lo(v4.x), bf16_hi(v4.x), bf16_lo(v4.y), bf16_hi(v4.y),
                           bf16_lo(v4.z), bf16_hi(v4.z), bf16_lo(v4.w), bf16_hi(v4.w)};
            float v_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) v_amax = fmaxf(v_amax, fabsf(vv[k]));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 1));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 2));
            const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 6.0f, 1e-12f));
            const float v_inv = 1.0f / fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
            reinterpret_cast<uint32_t*>(v_q_cache + cache_base)[lane] = pack_e2m1x8(vv, v_inv);
            if ((lane & 3) == 0) v_s_cache[scale_base + (lane >> 2)] = v_s_bf16;

            const uint4 k4 = reinterpret_cast<const uint4*>(k_proj_out + in_base)[lane];
            const uint4 kw4 = s_kw[lane];
            float kv[8] = {bf16_lo(k4.x), bf16_hi(k4.x), bf16_lo(k4.y), bf16_hi(k4.y),
                           bf16_lo(k4.z), bf16_hi(k4.z), bf16_lo(k4.w), bf16_hi(k4.w)};
            float kw[8] = {bf16_lo(kw4.x), bf16_hi(kw4.x), bf16_lo(kw4.y), bf16_hi(kw4.y),
                           bf16_lo(kw4.z), bf16_hi(kw4.z), bf16_lo(kw4.w), bf16_hi(kw4.w)};
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq = fmaf(kv[k], kv[k], sum_sq);
            const float inv_rms = rsqrtf(warp_sum(sum_sq) / static_cast<float>(kHeadDim) + eps);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                kv[k] = bf16_to_f32(f32_to_bf16(kv[k] * inv_rms * (1.0f + kw[k])));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0xffffffffu, kv[k], 4);
                if (lane < 8) {
                    const int ri = (lane & 3) * 8 + k;
                    const float s = s_sin[ri];
                    const float c = s_cos[ri];
                    kv[k] = (lane < 4) ? fmaf(kv[k], c, -partner * s) : fmaf(kv[k], c, partner * s);
                }
            }
            float k_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) k_amax = fmaxf(k_amax, fabsf(kv[k]));
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 1));
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 2));
            const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 6.0f, 1e-12f));
            const float k_inv = 1.0f / fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
            reinterpret_cast<uint32_t*>(k_q_cache + cache_base)[lane] = pack_e2m1x8(kv, k_inv);
            if ((lane & 3) == 0) k_s_cache[scale_base + (lane >> 2)] = k_s_bf16;
        }
    }
}

// Prepares QSA indexer queries (`q_layernorm` + partial RoPE 64) into `q_idx_out [rows, 4, 128]`.
// Grid: rows * 4, Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_prep_q(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    __nv_bfloat16* __restrict__ q_idx_out, const int32_t* start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int rh = blockIdx.x;
    const int d = threadIdx.x;
    if (rh >= rows * 4 || d >= kDim) return;
    pdl_wait();
    pdl_trigger();
    const int r = rh >> 2;
    const int h = rh & 3;
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int pos = start_pos_ptr[0] + r + rope_delta;

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const float qv = bf16_to_f32(idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + h * kDim + d]);
    const int warp = d >> 5;
    const int lane = d & 31;
    const float wsum = warp_sum(qv * qv);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
    const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * (1.0f + bf16_to_f32(q_ln_w[d]))));
    if (d < 64) rot_buf[d] = qn;
    __syncthreads();
    apply_partial_rope_64(rot_buf, pos, rope_theta);
    __syncthreads();
    q_idx_out[static_cast<uint64_t>(rh) * kDim + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
}

// Prefill-optimized QSA indexer query prep (1 CTA per row, 4 warps = 4 indexer heads):
// computes FP64 RoPE sin/cos ONCE per row (4x fewer FP64 pow+sincos), uses coalesced uint2
// loads/stores and warp-shuffle RMSNorm + partial RoPE.
// Grid: (rows, 1, 1), Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_prep_q_prefill(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    __nv_bfloat16* __restrict__ q_idx_out, const int32_t* __restrict__ start_pos_ptr,
    const int32_t* rope_delta_ptr, const int32_t* mrope_t, const int32_t* mrope_h,
    const int32_t* mrope_w, int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const int warp = tid >> 5;  // 0..3 = indexer head h
    const int lane = tid & 31;  // 0..31 -> 4 dims/lane = 128 dims
    const int pos = start_pos_ptr[0] + r;
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;

    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ uint2 s_w[32];
    if (warp == 0) {
        s_w[lane] = reinterpret_cast<const uint2*>(q_ln_w)[lane];
    } else if (warp == 1) {
        const int rpos = (mrope_t != nullptr)
                             ? mrope_pair_pos(lane, mrope_t[r], mrope_h[r], mrope_w[r])
                             : (pos + rope_delta);
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * lane) / 64.0);
        double sd, cd;
        sincos(static_cast<double>(rpos) * inv_freq, &sd, &cd);
        s_sin[lane] = static_cast<float>(sd);
        s_cos[lane] = static_cast<float>(cd);
    }
    __syncthreads();

    const uint2 q2 =
        reinterpret_cast<const uint2*>(idx_qk + static_cast<uint64_t>(r) * (5 * kDim) +
                                       warp * kDim)[lane];
    const uint2 w2 = s_w[lane];
    float qv[4] = {bf16_lo(q2.x), bf16_hi(q2.x), bf16_lo(q2.y), bf16_hi(q2.y)};
    float wv[4] = {bf16_lo(w2.x), bf16_hi(w2.x), bf16_lo(w2.y), bf16_hi(w2.y)};
    float sum_sq = fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3])));
    const float inv_rms = rsqrtf(warp_sum(sum_sq) / 128.0f + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        qv[k] = bf16_to_f32(f32_to_bf16(qv[k] * inv_rms * (1.0f + wv[k])));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float partner = __shfl_xor_sync(0xffffffffu, qv[k], 8);
        if (lane < 16) {
            const int ri = (lane & 7) * 4 + k;
            const float s = s_sin[ri];
            const float c = s_cos[ri];
            qv[k] = (lane < 8) ? fmaf(qv[k], c, -partner * s) : fmaf(qv[k], c, partner * s);
        }
    }
    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
        const __nv_bfloat16 a = f32_to_bf16(lo);
        const __nv_bfloat16 b = f32_to_bf16(hi);
        const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);
        const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);
        return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);
    };
    uint2 res;
    res.x = pack_bf16x2(qv[0], qv[1]);
    res.y = pack_bf16x2(qv[2], qv[3]);
    reinterpret_cast<uint2*>(q_idx_out + static_cast<uint64_t>(r * 4 + warp) * kDim)[lane] = res;
}

// Parallel prefill QSA indexer key group compression (read-only on `idx_tail`):
// computes all completed 4-token groups `g in [start_pos >> 2, (start_pos + rows) >> 2)` in
// parallel across blocks. Follow with `qwen4_qsa_indexer_update_tail` to update `idx_tail`.
// Grid: (rows + 3) / 4, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_groups_body(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail, void* __restrict__ k_comp_cache,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* rope_delta_ptr,
    const int32_t* mrope_t, const int32_t* mrope_h, const int32_t* mrope_w, int mrope_base,
    int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int d = threadIdx.x;
    if (d >= kDim) return;

    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int g_start = start_pos >> 2;
    const int g_end = (start_pos + rows) >> 2;
    const int g = g_start + static_cast<int>(blockIdx.x);
    if (g >= g_end) return;

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int warp = d >> 5;
    const int lane = d & 31;

    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int pos = g * 4 + s;
        const __nv_bfloat16 v =
            pos < start_pos
                ? idx_tail[s * kDim + d]
                : idx_qk[static_cast<uint64_t>(pos - start_pos) * (5 * kDim) + 4 * kDim + d];
        sum += bf16_to_f32(v);
    }
    const float km = bf16_to_f32(f32_to_bf16(0.25f * sum));
    const float wsum = warp_sum(km * km);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
    const float kn = bf16_to_f32(f32_to_bf16(km * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
    if (d < 64) rot_buf[d] = kn;
    __syncthreads();
    const int g_pos = g * 4;
    if (mrope_t != nullptr && g_pos >= mrope_base) {
        const int mi = g_pos - mrope_base;
        apply_partial_mrope_64(rot_buf, mrope_t[mi], mrope_h[mi], mrope_w[mi], rope_theta);
    } else {
        apply_partial_rope_64(rot_buf, g_pos + rope_delta, rope_theta);
    }
    __syncthreads();
    store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_groups(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail, __nv_bfloat16* __restrict__ k_comp_cache,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* rope_delta_ptr,
    const int32_t* mrope_t, const int32_t* mrope_h, const int32_t* mrope_w, int mrope_base,
    int rows, float eps, float rope_theta) {
    qsa_indexer_update_k_groups_body<false>(
        idx_qk, k_ln_w, idx_tail, k_comp_cache, start_pos_ptr, rope_delta_ptr, mrope_t, mrope_h,
        mrope_w, mrope_base, rows, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_groups_fp8(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail, uint8_t* __restrict__ k_comp_cache,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* rope_delta_ptr,
    const int32_t* mrope_t, const int32_t* mrope_h, const int32_t* mrope_w, int mrope_base,
    int rows, float eps, float rope_theta) {
    qsa_indexer_update_k_groups_body<true>(
        idx_qk, k_ln_w, idx_tail, k_comp_cache, start_pos_ptr, rope_delta_ptr, mrope_t, mrope_h,
        mrope_w, mrope_base, rows, eps, rope_theta);
}

// Updates `idx_tail[4, 128]` after `qwen4_qsa_indexer_update_k_groups` for `rows` tokens.
// Grid: 1, Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_update_tail(
    const __nv_bfloat16* __restrict__ idx_qk, __nv_bfloat16* __restrict__ idx_tail,
    const int32_t* __restrict__ start_pos_ptr, int rows) {
    constexpr int kDim = 128;
    const int d = threadIdx.x;
    if (d >= kDim || rows <= 0) return;

    const int start_pos = start_pos_ptr[0];
    const int first = rows > 4 ? (rows - 4) : 0;
    for (int r = first; r < rows; ++r) {
        const int slot = (start_pos + r) & 3;
        idx_tail[slot * kDim + d] =
            idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
    }
}

// Scores all complete groups `g in 0..((pos + 1) / 4)` for each query row `r` when
// `num_complete > group_budget (512)`, and writes top-512 group IDs into `selected_groups[r, 512]`
// using an exact 4-pass 8-bit radix select over non-negative F32 scores.
// Grid: rows, Block: 256.
extern "C" __global__ void qwen4_qsa_indexer_select(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ k_comp_cache,
    int32_t* __restrict__ selected_groups, float* __restrict__ score_scratch,
    const int32_t* __restrict__ start_pos_ptr, int rows, int group_budget, int max_groups) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;

    const int pos = start_pos_ptr[0] + r;
    const int num_complete = (pos + 1) >> 2;
    if (num_complete <= group_budget) return;

    __shared__ float smem_q[4][128];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_write_gt;
    __shared__ int32_t s_write_eq;

    // Load the 4 indexer query heads (512 floats) into SMEM.
    for (int i = tid; i < 512; i += 256) {
        smem_q[i >> 7][i & 127] = bf16_to_f32(q_idx[static_cast<uint64_t>(r) * 512 + i]);
    }
    __syncthreads();

    float* scores = score_scratch + static_cast<uint64_t>(r) * max_groups;
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    // Score every complete group: 1 thread per group.
    for (int g = tid; g < num_complete; g += 256) {
        const __nv_bfloat16* kg = k_comp_cache + static_cast<uint64_t>(g) * 128;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float kv = bf16_to_f32(kg[i]);
            d0 = fmaf(smem_q[0][i], kv, d0);
            d1 = fmaf(smem_q[1][i], kv, d1);
            d2 = fmaf(smem_q[2][i], kv, d2);
            d3 = fmaf(smem_q[3][i], kv, d3);
        }
        const float sc =
            (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * kScale;
        scores[g] = sc;
    }
    __syncthreads();

    // 4-pass 8-bit MSB-first radix select to find exact `group_budget`-th largest key.
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = group_budget;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (int g = tid; g < num_complete; g += 256) {
            const uint32_t key = __float_as_uint(scores[g]);
            if ((key & mask) == pref) {
                const uint32_t bucket = (key >> shift) & 0xffu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_remaining;
            for (int b = 255; b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt >= rem) {
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    s_remaining = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) {
        s_write_gt = 0;
        s_write_eq = 0;
    }
    __syncthreads();

    int32_t* out_g = selected_groups + static_cast<uint64_t>(r) * group_budget;
    // Pass 1: count strictly greater to know how many equal-threshold items we need.
    for (int g = tid; g < num_complete; g += 256) {
        const uint32_t key = __float_as_uint(scores[g]);
        if (key > thresh) {
            const int dst = atomicAdd(&s_write_gt, 1);
            if (dst < group_budget) out_g[dst] = g;
        }
    }
    __syncthreads();

    const int gt_cnt = s_write_gt;
    const int need_eq = group_budget - gt_cnt;
    if (need_eq > 0) {
        for (int g = tid; g < num_complete; g += 256) {
            const uint32_t key = __float_as_uint(scores[g]);
            if (key == thresh) {
                const int idx = atomicAdd(&s_write_eq, 1);
                if (idx < need_eq) out_g[gt_cnt + idx] = g;
            }
        }
    }
}

// Parallel multi-block QSA indexer scoring pass: tiles up to 8 query rows in SMEM and streams
// `k_comp_cache[g, 128]` with coalesced 16-lane `uint4` reads (256 B per half-warp).
// Fixed grid (`gridDim.x` capped independent of runtime `*start_pos_ptr`) for CUDA-graph safety.
// Grid: (g_blocks, ceil(rows / 8), 1), Block: 256 (16 half-warps of 16 lanes).
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_body(
    const __nv_bfloat16* q_idx, const void* k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    pdl_wait();
    pdl_trigger();
    const int r_base = static_cast<int>(blockIdx.y) * 8;
    const int rb_cnt = min(8, rows - r_base);
    if (rb_cnt <= 0) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int max_complete = (start_pos + r_base + rb_cnt) >> 2;
    if (max_complete <= group_budget) return;

    __shared__ __align__(16) uint4 smem_q[8][4][16];
    const int tid = threadIdx.x;
    const int total_q_vecs = rb_cnt * 64;
    const uint4* q_base_ptr =
        reinterpret_cast<const uint4*>(q_idx + static_cast<uint64_t>(r_base) * 512);
    for (int i = tid; i < total_q_vecs; i += 256) {
        const int rr = i >> 6;
        const int h = (i >> 4) & 3;
        const int v = i & 15;
        smem_q[rr][h][v] = q_base_ptr[i];
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int g_stride = static_cast<int>(gridDim.x) * 16;
    const uint64_t pol = siphon_ptx::evict_first_policy();

    for (int g = static_cast<int>(blockIdx.x) * 16 + hw; g < max_complete; g += g_stride) {
        uint4 kv;
        float g_scale = 1.0f;
        if constexpr (!kFp8Idx) {
            kv = load_kv_u4_evict_256b(
                reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                    static_cast<uint64_t>(g) * 128) +
                    hl,
                pol);
        } else {
            const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
            const int sub = g & 7;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
            const uint2 raw = load_kv_u2_evict(
                base + static_cast<uint64_t>(sub) * 128 + hl * 8, pol);
            kv = e4m3x8_to_bf16x8(raw);
            if (hl == 0) {
                g_scale = reinterpret_cast<const float*>(base + 1024)[sub];
            }
        }
        for (int rr = 0; rr < rb_cnt; ++rr) {
            float d0 = dot8_bf16_u4(smem_q[rr][0][hl], kv, 0.0f);
            float d1 = dot8_bf16_u4(smem_q[rr][1][hl], kv, 0.0f);
            float d2 = dot8_bf16_u4(smem_q[rr][2][hl], kv, 0.0f);
            float d3 = dot8_bf16_u4(smem_q[rr][3][hl], kv, 0.0f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
                d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
                d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
                d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
            }
            if (hl == 0) {
                const int r = r_base + rr;
                const int r_complete = (start_pos + r + 1) >> 2;
                if (r_complete > group_budget && g < r_complete) {
                    const float sc =
                        (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) *
                        (kScale * g_scale);
                    score_scratch[static_cast<uint64_t>(r) * max_groups + g] = sc;
                }
            }
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_score(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    qsa_indexer_score_body<false>(
        q_idx, k_comp_cache, score_scratch, start_pos_ptr, row_offset, rows, group_budget,
        max_groups);
}

extern "C" __global__ void qwen4_qsa_indexer_score_fp8(
    const __nv_bfloat16* q_idx, const uint8_t* k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    qsa_indexer_score_body<true>(
        q_idx, k_comp_cache, score_scratch, start_pos_ptr, row_offset, rows, group_budget,
        max_groups);
}

// Tensor Core QSA indexer scoring pass (`mma.m16n8k16`) for prefill (`rows >= 16`):
// 1 CTA = 4 warps = 16 query rows (`64` Q vectors `[16, 4, 128]`) x 64 key groups per step.
// Each warp keeps its 4 query rows (`16 x 128` Q) resident in 32 registers across the entire
// key-group sweep, streams `K[64, 128]` through 17.4 KiB SMEM, and fuses ReLU + 4-head sum
// in registers via 2 warp shuffles (`xor 4`, `xor 8`).
// Grid: (g_blocks, ceil(rows / 16), 1), Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_tc_body(
    const __nv_bfloat16* __restrict__ q_idx, const void* __restrict__ k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* __restrict__ start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    const int r_base = static_cast<int>(blockIdx.y) * 16;
    const int rb_cnt = min(16, rows - r_base);
    if (rb_cnt <= 0) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int max_complete = (start_pos + r_base + rb_cnt) >> 2;
    if (max_complete <= group_budget) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gr = lane >> 2;  // 0..7
    const int t = lane & 3;    // 0..3

    // Shared 17.4 KiB staging tile: first loads Q[64, 128] into per-warp registers, then
    // streams K[64, 128] tiles across the key-group sweep (stride 136 = bank-conflict-free).
    __shared__ __align__(16) __nv_bfloat16 s_buf[64][136];
    __shared__ float s_kscale[kFp8Idx ? 64 : 1];

    const int total_q_rows = rb_cnt * 4;
#pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        const int qr = i >> 4;
        const int qv = i & 15;
        reinterpret_cast<uint4*>(s_buf[qr])[qv] =
            (qr < total_q_rows)
                ? reinterpret_cast<const uint4*>(
                      q_idx + static_cast<uint64_t>(r_base * 4 + qr) * 128)[qv]
                : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int q_ldm_row = warp * 16 + (lane & 15);
    const int q_ldm_col_off = (lane >> 4) * 8;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4(q_reg[ks], smem_addr(&s_buf[q_ldm_row][ks * 16 + q_ldm_col_off]));
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int k_ldm_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_ldm_col_off = ((lane >> 3) & 1) * 8;
    const int g_stride = static_cast<int>(gridDim.x) * 64;

    const int r_lo = r_base + warp * 4 + (gr >> 2);
    const int r_hi = r_lo + 2;
    const int rc_lo = (r_lo < rows) ? ((start_pos + r_lo + 1) >> 2) : 0;
    const int rc_hi = (r_hi < rows) ? ((start_pos + r_hi + 1) >> 2) : 0;
    const bool en_lo = (r_lo < rows) && (rc_lo > group_budget);
    const bool en_hi = (r_hi < rows) && (rc_hi > group_budget);

    auto reduce4 = [](float v) -> float {
        v = fmaxf(0.0f, v);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        return v * kScale;
    };

    for (int g_base = static_cast<int>(blockIdx.x) * 64; g_base < max_complete;
         g_base += g_stride) {
        if constexpr (!kFp8Idx) {
#pragma unroll
            for (int i = tid; i < 64 * 16; i += 128) {
                const int kg = i >> 4;
                const int kv = i & 15;
                const int g_idx = g_base + kg;
                reinterpret_cast<uint4*>(s_buf[kg])[kv] =
                    (g_idx < max_complete)
                        ? reinterpret_cast<const uint4*>(
                              reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                              static_cast<uint64_t>(g_idx) * 128)[kv]
                        : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            if (tid < 64) {
                const int g_idx = g_base + tid;
                if (g_idx < max_complete) {
                    const uint64_t blk_off = static_cast<uint64_t>(g_idx >> 3) * kIdxFp8BlockBytes;
                    s_kscale[tid] = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off + 1024)[g_idx & 7];
                } else {
                    s_kscale[tid] = 0.0f;
                }
            }
#pragma unroll
            for (int i = tid; i < 64 * 16; i += 128) {
                const int kg = i >> 4;
                const int kv = i & 15;
                const int g_idx = g_base + kg;
                uint4 dst_v = make_uint4(0u, 0u, 0u, 0u);
                if (g_idx < max_complete) {
                    const uint64_t blk_off = static_cast<uint64_t>(g_idx >> 3) * kIdxFp8BlockBytes;
                    const uint8_t* base =
                        reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
                    const uint2 raw = reinterpret_cast<const uint2*>(
                        base + static_cast<uint64_t>(g_idx & 7) * 128)[kv];
                    dst_v = e4m3x8_to_bf16x8(raw);
                }
                reinterpret_cast<uint4*>(s_buf[kg])[kv] = dst_v;
            }
        }
        __syncthreads();

#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int k_row = nb * 16 + k_ldm_row_off;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b[4];
                ldmatrix_x4(b, smem_addr(&s_buf[k_row][ks * 16 + k_ldm_col_off]));
                mma_bf16_m16n8k16(d0, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b[0],
                                  b[1]);
                mma_bf16_m16n8k16(d1, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b[2],
                                  b[3]);
            }
            const float s00 = reduce4(d0[0]);
            const float s01 = reduce4(d0[1]);
            const float s02 = reduce4(d0[2]);
            const float s03 = reduce4(d0[3]);
            const float s10 = reduce4(d1[0]);
            const float s11 = reduce4(d1[1]);
            const float s12 = reduce4(d1[2]);
            const float s13 = reduce4(d1[3]);

            if ((gr & 3) == 0) {
                const int lg0 = nb * 16 + 2 * t;
                const int lg1 = lg0 + 8;
                const int g0 = g_base + lg0;
                const int g1 = g_base + lg1;
                const float sc_g0 = kFp8Idx ? s_kscale[lg0] : 1.0f;
                const float sc_g0p = kFp8Idx ? s_kscale[lg0 + 1] : 1.0f;
                const float sc_g1 = kFp8Idx ? s_kscale[lg1] : 1.0f;
                const float sc_g1p = kFp8Idx ? s_kscale[lg1 + 1] : 1.0f;
                if (en_lo) {
                    float* dst = score_scratch + static_cast<uint64_t>(r_lo) * max_groups;
                    if (g0 < rc_lo) dst[g0] = s00 * sc_g0;
                    if (g0 + 1 < rc_lo) dst[g0 + 1] = s01 * sc_g0p;
                    if (g1 < rc_lo) dst[g1] = s10 * sc_g1;
                    if (g1 + 1 < rc_lo) dst[g1 + 1] = s11 * sc_g1p;
                }
                if (en_hi) {
                    float* dst = score_scratch + static_cast<uint64_t>(r_hi) * max_groups;
                    if (g0 < rc_hi) dst[g0] = s02 * sc_g0;
                    if (g0 + 1 < rc_hi) dst[g0 + 1] = s03 * sc_g0p;
                    if (g1 < rc_hi) dst[g1] = s12 * sc_g1;
                    if (g1 + 1 < rc_hi) dst[g1 + 1] = s13 * sc_g1p;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_qsa_indexer_score_tc(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* __restrict__ start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    qsa_indexer_score_tc_body<false>(
        q_idx, k_comp_cache, score_scratch, start_pos_ptr, row_offset, rows, group_budget,
        max_groups);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_qsa_indexer_score_tc_fp8(
    const __nv_bfloat16* __restrict__ q_idx, const uint8_t* __restrict__ k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* __restrict__ start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    qsa_indexer_score_tc_body<true>(
        q_idx, k_comp_cache, score_scratch, start_pos_ptr, row_offset, rows, group_budget,
        max_groups);
}

// 1024-thread exact 4-pass 8-bit MSB-first radix top-k over pre-computed `score_scratch[r, :]`,
// using parallel 8-warp reverse bucket scan (eliminating 4x256 serial loops) and register key
// caching for `num_complete <= 4096` (up to 16K context).
// Grid: rows, Block: 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void qwen4_qsa_indexer_topk(
    const float* score_scratch, int32_t* __restrict__ selected_groups,
    const int32_t* start_pos_ptr, int row_offset, int rows, int group_budget,
    int max_groups) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;

    const int pos = start_pos_ptr[0] + row_offset + r;
    const int num_complete = (pos + 1) >> 2;
    if (num_complete <= group_budget) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_warp_cnt[32];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* scores = score_scratch + static_cast<uint64_t>(r) * max_groups;
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = group_budget;
    }
    __syncthreads();

    // Cache up to `kCacheWaves * 1024` keys per thread in registers (64K context)
    // to eliminate 5 redundant global memory passes over `score_scratch`.
    // Must use static loop bounds + `#pragma unroll` so `k_cache` stays in registers (0 spills).
    constexpr int kCacheWaves = 16;
    const int num_waves = (num_complete + 1023) >> 10;
    const bool cached = num_waves <= kCacheWaves;
    uint32_t k_cache[kCacheWaves];
    if (cached) {
#pragma unroll
        for (int c = 0; c < kCacheWaves; ++c) {
            if (c < num_waves) {
                const int g = c * 1024 + tid;
                k_cache[c] = (g < num_complete) ? __float_as_uint(scores[g]) : 0u;
            }
        }
    }

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        auto hist_add_warp = [&](bool valid, uint32_t key) {
            const bool active_b = valid && ((key & mask) == pref);
            const uint32_t act_mask = __ballot_sync(0xffffffffu, active_b);
            if (active_b) {
                const uint32_t bucket = (key >> shift) & 0xffu;
                const uint32_t peers = __match_any_sync(act_mask, bucket);
                if (__ffs(peers) - 1 == lane) {
                    atomicAdd(&hist[bucket], __popc(peers));
                }
            }
        };
        if (cached) {
#pragma unroll
            for (int c = 0; c < kCacheWaves; ++c) {
                if (c < num_waves) {
                    const int g = c * 1024 + tid;
                    hist_add_warp(g < num_complete, k_cache[c]);
                }
            }
        } else {
            for (int g_base = 0; g_base < num_complete; g_base += 1024) {
                const int g = g_base + tid;
                const uint32_t key = (g < num_complete) ? __float_as_uint(scores[g]) : 0u;
                hist_add_warp(g < num_complete, key);
            }
        }
        __syncthreads();

        // Parallel 8-warp reverse prefix sum over `hist[255..0]`.
        uint32_t val = 0u;
        uint32_t scan = 0u;
        if (tid < 256) {
            val = hist[255 - tid];
            scan = val;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t o = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += o;
            }
            if (lane == 31) s_warp_cnt[warp] = static_cast<int32_t>(scan);
        }
        __syncthreads();
        if (warp == 0) {
            int32_t wv = (lane < 8) ? s_warp_cnt[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t o = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += o;
            }
            if (lane < 8) s_warp_cnt[lane] = wv;
        }
        __syncthreads();
        if (tid < 256) {
            const int32_t w_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
            const int32_t incl = w_base + static_cast<int32_t>(scan);
            const int32_t excl = incl - static_cast<int32_t>(val);
            const int32_t rem = s_remaining;
            if (excl < rem && incl >= rem) {
                const uint32_t b = 255u - static_cast<uint32_t>(tid);
                s_prefix = pref | (b << shift);
                s_remaining = rem - excl;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    int32_t* out_g = selected_groups + static_cast<uint64_t>(r) * group_budget;

    // Deterministic coalesced wave compaction in ascending group-index order (zero atomics).
    auto compact_wave = [&](int g, bool is_match, int& total, int dst_base, int limit) {
        if (!__syncthreads_or(is_match)) return;
        const uint32_t w_mask = __ballot_sync(0xffffffffu, is_match);
        if (lane == 0) s_warp_cnt[warp] = __popc(w_mask);
        __syncthreads();
        if (warp == 0) {
            int v = s_warp_cnt[lane];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int other = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) v += other;
            }
            s_warp_cnt[lane] = v;
        }
        __syncthreads();
        if (is_match) {
            const int w_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
            const int l_off = __popc(w_mask & ((1u << lane) - 1u));
            const int idx = total + w_off + l_off;
            if (idx < limit) out_g[dst_base + idx] = g;
        }
        total += s_warp_cnt[31];
        __syncthreads();
    };

    int gt_total = 0;
    if (cached) {
#pragma unroll
        for (int c = 0; c < kCacheWaves; ++c) {
            if (c < num_waves) {
                const int g = c * 1024 + tid;
                const bool is_gt = (g < num_complete) && (k_cache[c] > thresh);
                compact_wave(g, is_gt, gt_total, 0, group_budget);
            }
        }
    } else {
        for (int g_base = 0; g_base < num_complete; g_base += 1024) {
            const int g = g_base + tid;
            const bool is_gt = (g < num_complete) && (__float_as_uint(scores[g]) > thresh);
            compact_wave(g, is_gt, gt_total, 0, group_budget);
        }
    }

    const int need_eq = group_budget - gt_total;
    if (need_eq > 0) {
        int eq_total = 0;
        if (cached) {
#pragma unroll
            for (int c = 0; c < kCacheWaves; ++c) {
                if (c < num_waves && eq_total < need_eq) {
                    const int g = c * 1024 + tid;
                    const bool is_eq = (g < num_complete) && (k_cache[c] == thresh);
                    compact_wave(g, is_eq, eq_total, gt_total, need_eq);
                }
            }
        } else {
            for (int g_base = 0; g_base < num_complete && eq_total < need_eq; g_base += 1024) {
                const int g = g_base + tid;
                const bool is_eq = (g < num_complete) && (__float_as_uint(scores[g]) == thresh);
                compact_wave(g, is_eq, eq_total, gt_total, need_eq);
            }
        }
    }
}

// Causal GQA (`16Q / 2KV, head_dim = 256`) + fused `* sigmoid(gate)`.
// Supports both dense mode (`num_complete <= group_budget`) and sparse indexed mode
// (`selected_groups[r, 512]` + tail tokens).
// 8 warps split the KV dimension stride-8 with ZERO `__syncthreads()` inside the KV loop;
// each lane holds 8 contiguous head dims (`uint4` vectorized K/V loads), followed by one
// cross-warp online-softmax merge at the end.
// Grid: (rows, num_q_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_attention(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int rows, int num_q_heads, int num_kv_heads,
    int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows || qh >= num_q_heads || tid >= kHeadDim) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const int pos = start_pos_ptr[0] + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel = sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget)
                                : nullptr;

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int tail_start = num_complete * 4;
    for (int idx = warp; idx < total_keys; idx += 8) {
        int k_pos;
        if (!sparse) {
            k_pos = idx;
        } else if (idx < group_budget * 4) {
            k_pos = sel[idx >> 2] * 4 + (idx & 3);
        } else {
            k_pos = tail_start + (idx - group_budget * 4);
        }
        const uint64_t kv_base = (static_cast<uint64_t>(k_pos) * num_kv_heads + kh) * kHeadDim;
        const uint4 k_vec = reinterpret_cast<const uint4*>(k_cache + kv_base)[lane];
        float dot = q_r[0] * bf16_lo(k_vec.x);
        dot = fmaf(q_r[1], bf16_hi(k_vec.x), dot);
        dot = fmaf(q_r[2], bf16_lo(k_vec.y), dot);
        dot = fmaf(q_r[3], bf16_hi(k_vec.y), dot);
        dot = fmaf(q_r[4], bf16_lo(k_vec.z), dot);
        dot = fmaf(q_r[5], bf16_hi(k_vec.z), dot);
        dot = fmaf(q_r[6], bf16_lo(k_vec.w), dot);
        dot = fmaf(q_r[7], bf16_hi(k_vec.w), dot);
        dot = warp_sum(dot);

        const uint4 v_vec = reinterpret_cast<const uint4*>(v_cache + kv_base)[lane];
        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = fmaf(l_i, alpha, p);
        o_r[0] = fmaf(o_r[0], alpha, p * bf16_lo(v_vec.x));
        o_r[1] = fmaf(o_r[1], alpha, p * bf16_hi(v_vec.x));
        o_r[2] = fmaf(o_r[2], alpha, p * bf16_lo(v_vec.y));
        o_r[3] = fmaf(o_r[3], alpha, p * bf16_hi(v_vec.y));
        o_r[4] = fmaf(o_r[4], alpha, p * bf16_lo(v_vec.z));
        o_r[5] = fmaf(o_r[5], alpha, p * bf16_hi(v_vec.z));
        o_r[6] = fmaf(o_r[6], alpha, p * bf16_lo(v_vec.w));
        o_r[7] = fmaf(o_r[7], alpha, p * bf16_hi(v_vec.w));
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][d0 + j] = o_r[j];
    }
    __syncthreads();

    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale = expf(s_m[w] - m_all);
            l_all = fmaf(s_l[w], scale, l_all);
            o_all = fmaf(s_o[w][tid], scale, o_all);
        }
    }

    const uint64_t q_off = q_row_base + tid;
    const float out_val =
        (l_all > 0.0f ? (o_all / l_all) : 0.0f) * sigmoidf_fast(bf16_to_f32(gate[q_off]));
    attn_out[q_off] = f32_to_bf16(out_val);
    pdl_trigger();
}

// Per-32-element group FP8-E4M3 variant of `qwen4_qsa_attention`: reads 256-byte coalesced
// FP8 K/V vectors (`uint2` per lane) + BF16 group scales from GPU VRAM or `HostMapped` RAM.
// Grid: (rows, num_q_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_attention_fp8(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_cache, const __nv_bfloat16* __restrict__ k_s_cache,
    const uint8_t* __restrict__ v_q_cache, const __nv_bfloat16* __restrict__ v_s_cache,
    const int32_t* __restrict__ selected_groups, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int rows, int num_q_heads, int num_kv_heads,
    int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows || qh >= num_q_heads || tid >= kHeadDim) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const int pos = start_pos_ptr[0] + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel = sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget)
                                : nullptr;

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int tail_start = num_complete * 4;
    for (int idx = warp; idx < total_keys; idx += 8) {
        int k_pos;
        if (!sparse) {
            k_pos = idx;
        } else if (idx < group_budget * 4) {
            k_pos = sel[idx >> 2] * 4 + (idx & 3);
        } else {
            k_pos = tail_start + (idx - group_budget * 4);
        }
        const uint64_t head_idx = static_cast<uint64_t>(k_pos) * num_kv_heads + kh;
        const uint64_t kv_base = head_idx * kHeadDim;
        const uint64_t s_off = head_idx * 8 + grp;

        const uint2 kq = reinterpret_cast<const uint2*>(k_q_cache + kv_base)[lane];
        const float ks = bf16_to_f32(k_s_cache[s_off]);
        const float2 k0 = e4m3x2_to_float2(kq.x & 0xffffu);
        const float2 k1 = e4m3x2_to_float2(kq.x >> 16);
        const float2 k2 = e4m3x2_to_float2(kq.y & 0xffffu);
        const float2 k3 = e4m3x2_to_float2(kq.y >> 16);
        float dot = q_r[0] * k0.x;
        dot = fmaf(q_r[1], k0.y, dot);
        dot = fmaf(q_r[2], k1.x, dot);
        dot = fmaf(q_r[3], k1.y, dot);
        dot = fmaf(q_r[4], k2.x, dot);
        dot = fmaf(q_r[5], k2.y, dot);
        dot = fmaf(q_r[6], k3.x, dot);
        dot = fmaf(q_r[7], k3.y, dot);
        dot = warp_sum(dot * ks);

        const uint2 vq = reinterpret_cast<const uint2*>(v_q_cache + kv_base)[lane];
        const float vs = bf16_to_f32(v_s_cache[s_off]);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        const float ps = p * vs;
        const float2 v0 = e4m3x2_to_float2(vq.x & 0xffffu);
        const float2 v1 = e4m3x2_to_float2(vq.x >> 16);
        const float2 v2 = e4m3x2_to_float2(vq.y & 0xffffu);
        const float2 v3 = e4m3x2_to_float2(vq.y >> 16);
        l_i = fmaf(l_i, alpha, p);
        o_r[0] = fmaf(o_r[0], alpha, ps * v0.x);
        o_r[1] = fmaf(o_r[1], alpha, ps * v0.y);
        o_r[2] = fmaf(o_r[2], alpha, ps * v1.x);
        o_r[3] = fmaf(o_r[3], alpha, ps * v1.y);
        o_r[4] = fmaf(o_r[4], alpha, ps * v2.x);
        o_r[5] = fmaf(o_r[5], alpha, ps * v2.y);
        o_r[6] = fmaf(o_r[6], alpha, ps * v3.x);
        o_r[7] = fmaf(o_r[7], alpha, ps * v3.y);
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][d0 + j] = o_r[j];
    }
    __syncthreads();

    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale = expf(s_m[w] - m_all);
            l_all = fmaf(s_l[w], scale, l_all);
            o_all = fmaf(s_o[w][tid], scale, o_all);
        }
    }

    const uint64_t q_off = q_row_base + tid;
    const float out_val =
        (l_all > 0.0f ? (o_all / l_all) : 0.0f) * sigmoidf_fast(bf16_to_f32(gate[q_off]));
    attn_out[q_off] = f32_to_bf16(out_val);
    pdl_trigger();
}

// Deduplicates `selected_groups[rows, group_budget]` (for `rows <= 8`, `group_budget <= 512`,
// so at most 4096 entries) into `unique_groups[0..U]` and writes remapped slot indices into
// `remapped_sel[rows, group_budget]`. When any row in the tile is dense (`min_complete <= budget`),
// sets `*num_unique_out = 0` to signal contiguous staging of `[0..start_pos + rows)`.
// Grid: 1, Block: 256.
extern "C" __global__ void qwen4_qsa_stage_dedup_groups(
    const int32_t* __restrict__ selected_groups, int32_t* __restrict__ unique_groups,
    int32_t* __restrict__ remapped_sel, int32_t* __restrict__ num_unique_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int group_budget) {
    constexpr int kTableSize = 6144;
    const int tid = threadIdx.x;
    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    if (min_complete <= group_budget) {
        if (tid == 0) num_unique_out[0] = 0;
        return;
    }

    if (rows == 1) {
        for (int i = tid; i < group_budget; i += 256) {
            unique_groups[i] = selected_groups[i];
            remapped_sel[i] = i;
        }
        if (tid == 0) num_unique_out[0] = group_budget;
        return;
    }

    __shared__ int32_t ht_key[kTableSize];
    __shared__ int16_t ht_val[kTableSize];
    __shared__ int32_t s_count;

    for (int i = tid; i < kTableSize; i += 256) {
        ht_key[i] = -1;
    }
    if (tid == 0) s_count = 0;
    __syncthreads();

    const int total = rows * group_budget;
    // Pass 1: insert unique group IDs and assign dense slot indices.
    for (int idx = tid; idx < total; idx += 256) {
        const int g = selected_groups[idx];
        uint32_t h = (static_cast<uint32_t>(g) * 2654435761u) % static_cast<uint32_t>(kTableSize);
        while (true) {
            const int prev = atomicCAS(&ht_key[h], -1, g);
            if (prev == -1) {
                const int u = atomicAdd(&s_count, 1);
                unique_groups[u] = g;
                ht_val[h] = static_cast<int16_t>(u);
                break;
            }
            if (prev == g) break;
            h = (h + 1u == static_cast<uint32_t>(kTableSize)) ? 0u : (h + 1u);
        }
    }
    __syncthreads();

    // Pass 2: look up remapped slot index for every `(row, slot)` entry.
    for (int idx = tid; idx < total; idx += 256) {
        const int g = selected_groups[idx];
        uint32_t h = (static_cast<uint32_t>(g) * 2654435761u) % static_cast<uint32_t>(kTableSize);
        while (ht_key[h] != g) {
            h = (h + 1u == static_cast<uint32_t>(kTableSize)) ? 0u : (h + 1u);
        }
        remapped_sel[idx] = static_cast<int32_t>(ht_val[h]);
    }
    if (tid == 0) num_unique_out[0] = s_count;
}

// Wide lock-free epoch-stamped group deduplication for prefill (`rows` up to 256, `rows * 512`
// up to 131,072 entries). Uses `epoch_stamp[max_groups]` + `group_to_slot[max_groups]` in device
// memory so there is no 48 KiB SMEM hash-table limit and no per-tile memset.
// Grid: 1, Block: 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void qwen4_qsa_stage_dedup_groups_wide(
    const int32_t* __restrict__ selected_groups, int32_t* __restrict__ unique_groups,
    int32_t* __restrict__ remapped_sel, int32_t* __restrict__ num_unique_out,
    uint32_t* __restrict__ epoch_stamp, int32_t* __restrict__ group_to_slot,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int group_budget,
    uint32_t epoch) {
    const int tid = threadIdx.x;
    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    if (min_complete <= group_budget) {
        if (tid == 0) num_unique_out[0] = 0;
        return;
    }

    __shared__ int32_t s_count;
    if (tid == 0) s_count = 0;
    __syncthreads();

    const int total = rows * group_budget;
    for (int idx = tid; idx < total; idx += 1024) {
        const int g = selected_groups[idx];
        if (atomicExch(&epoch_stamp[g], epoch) != epoch) {
            const int u = atomicAdd(&s_count, 1);
            unique_groups[u] = g;
            group_to_slot[g] = u;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 1024) {
        remapped_sel[idx] = group_to_slot[selected_groups[idx]];
    }
    if (tid == 0) num_unique_out[0] = s_count;
}

// Copies active FP8-g32 K/V tokens from `HostMapped` pinned host RAM into a small reusable GPU
// staging buffer so `qwen4_qsa_attention_fp8_staged` hits GPU L2 across all Q heads and rows.
// Requires `num_kv_heads == 2, head_dim == 256` (512 B = 32 uint4 per token; 32 B = 2 uint4 scales).
// Grid: 256, Block: 256 (8 warps/block).
extern "C" __global__ void qwen4_qsa_stage_kv_fp8(
    const uint8_t* __restrict__ k_q_host, const __nv_bfloat16* __restrict__ k_s_host,
    const uint8_t* __restrict__ v_q_host, const __nv_bfloat16* __restrict__ v_s_host,
    uint8_t* __restrict__ k_q_stage, __nv_bfloat16* __restrict__ k_s_stage,
    uint8_t* __restrict__ v_q_stage, __nv_bfloat16* __restrict__ v_s_stage,
    const int32_t* __restrict__ unique_groups, const int32_t* __restrict__ num_unique_dev,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int group_budget) {
    const int warp = (static_cast<int>(blockIdx.x) * 8) + (threadIdx.x >> 5);
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int lane = threadIdx.x & 31;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int end_pos = start_pos + rows;
    const int min_complete = (start_pos + 1) >> 2;

    const uint4* kq_src = reinterpret_cast<const uint4*>(k_q_host);
    const uint4* vq_src = reinterpret_cast<const uint4*>(v_q_host);
    const uint4* ks_src = reinterpret_cast<const uint4*>(k_s_host);
    const uint4* vs_src = reinterpret_cast<const uint4*>(v_s_host);
    uint4* kq_dst = reinterpret_cast<uint4*>(k_q_stage);
    uint4* vq_dst = reinterpret_cast<uint4*>(v_q_stage);
    uint4* ks_dst = reinterpret_cast<uint4*>(k_s_stage);
    uint4* vs_dst = reinterpret_cast<uint4*>(v_s_stage);

    auto copy_tok = [&](uint64_t src_t, uint64_t dst_t) {
        kq_dst[dst_t * 32 + lane] = kq_src[src_t * 32 + lane];
        vq_dst[dst_t * 32 + lane] = vq_src[src_t * 32 + lane];
        if (lane < 2) {
            ks_dst[dst_t * 2 + lane] = ks_src[src_t * 2 + lane];
            vs_dst[dst_t * 2 + lane] = vs_src[src_t * 2 + lane];
        }
    };

    if (min_complete <= group_budget) {
        for (int t = warp; t < end_pos; t += total_warps) {
            copy_tok(static_cast<uint64_t>(t), static_cast<uint64_t>(t));
        }
        return;
    }

    const int num_u = num_unique_dev[0];
    const int grp_toks = num_u * 4;
    const int tail_base = min_complete * 4;
    const int tail_toks = max(0, end_pos - tail_base);
    const int total_toks = grp_toks + tail_toks;
    for (int dst_t = warp; dst_t < total_toks; dst_t += total_warps) {
        int src_t;
        if (dst_t < grp_toks) {
            src_t = unique_groups[dst_t >> 2] * 4 + (dst_t & 3);
        } else {
            src_t = tail_base + (dst_t - grp_toks);
        }
        copy_tok(static_cast<uint64_t>(src_t), static_cast<uint64_t>(dst_t));
    }
}

// NVFP4-g32 Host-KV staging kernel: reads packed 4-bit E2M1 K/V from `HostMapped` RAM at HALF
// the PCIe bandwidth (`256 B/tok` vs `512 B/tok` for FP8), unpacks E2M1 -> bit-exact E4M3 in
// registers via 4-instruction PRMT, and writes `QsaHostStage`'s existing FP8 GPU staging buffers.
// Grid: 256, Block: 256 (8 warps/block).
extern "C" __global__ void qwen4_qsa_stage_kv_nvfp4(
    const uint8_t* __restrict__ k_q_host, const __nv_bfloat16* __restrict__ k_s_host,
    const uint8_t* __restrict__ v_q_host, const __nv_bfloat16* __restrict__ v_s_host,
    uint8_t* __restrict__ k_q_stage, __nv_bfloat16* __restrict__ k_s_stage,
    uint8_t* __restrict__ v_q_stage, __nv_bfloat16* __restrict__ v_s_stage,
    const int32_t* __restrict__ unique_groups, const int32_t* __restrict__ num_unique_dev,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int group_budget) {
    const int warp = (static_cast<int>(blockIdx.x) * 8) + (threadIdx.x >> 5);
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int lane = threadIdx.x & 31;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int end_pos = start_pos + rows;
    const int min_complete = (start_pos + 1) >> 2;

    const uint2* kq_src = reinterpret_cast<const uint2*>(k_q_host);
    const uint2* vq_src = reinterpret_cast<const uint2*>(v_q_host);
    const uint4* ks_src = reinterpret_cast<const uint4*>(k_s_host);
    const uint4* vs_src = reinterpret_cast<const uint4*>(v_s_host);
    uint4* kq_dst = reinterpret_cast<uint4*>(k_q_stage);
    uint4* vq_dst = reinterpret_cast<uint4*>(v_q_stage);
    uint4* ks_dst = reinterpret_cast<uint4*>(k_s_stage);
    uint4* vs_dst = reinterpret_cast<uint4*>(v_s_stage);

    auto copy_tok = [&](uint64_t src_t, uint64_t dst_t) {
        kq_dst[dst_t * 32 + lane] = e2m1x16_to_e4m3x16(kq_src[src_t * 32 + lane]);
        vq_dst[dst_t * 32 + lane] = e2m1x16_to_e4m3x16(vq_src[src_t * 32 + lane]);
        if (lane < 2) {
            ks_dst[dst_t * 2 + lane] = ks_src[src_t * 2 + lane];
            vs_dst[dst_t * 2 + lane] = vs_src[src_t * 2 + lane];
        }
    };

    if (min_complete <= group_budget) {
        for (int t = warp; t < end_pos; t += total_warps) {
            copy_tok(static_cast<uint64_t>(t), static_cast<uint64_t>(t));
        }
        return;
    }

    const int num_u = num_unique_dev[0];
    const int grp_toks = num_u * 4;
    const int tail_base = min_complete * 4;
    const int tail_toks = max(0, end_pos - tail_base);
    const int total_toks = grp_toks + tail_toks;
    for (int dst_t = warp; dst_t < total_toks; dst_t += total_warps) {
        int src_t;
        if (dst_t < grp_toks) {
            src_t = unique_groups[dst_t >> 2] * 4 + (dst_t & 3);
        } else {
            src_t = tail_base + (dst_t - grp_toks);
        }
        copy_tok(static_cast<uint64_t>(src_t), static_cast<uint64_t>(dst_t));
    }
}

// Staged GPU-L2 variant of `qwen4_qsa_attention_fp8` reading from `qwen4_qsa_stage_kv_fp8`'s
// compact device staging buffer.
// Grid: (rows, num_q_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_attention_fp8_staged(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_stage, const __nv_bfloat16* __restrict__ k_s_stage,
    const uint8_t* __restrict__ v_q_stage, const __nv_bfloat16* __restrict__ v_s_stage,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows || qh >= num_q_heads || tid >= kHeadDim) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = min_complete > group_budget;
    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel =
        sparse ? ((staged_sparse ? remapped_sel : selected_groups) +
                  static_cast<uint64_t>(r) * group_budget)
               : nullptr;
    const int tail_stage_base =
        staged_sparse ? (num_unique_dev[0] * 4 + (num_complete - min_complete) * 4)
                      : (num_complete * 4);

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = warp; idx < total_keys; idx += 8) {
        int k_pos;
        if (!sparse) {
            k_pos = idx;
        } else if (idx < group_budget * 4) {
            k_pos = sel[idx >> 2] * 4 + (idx & 3);
        } else {
            k_pos = tail_stage_base + (idx - group_budget * 4);
        }
        const uint64_t head_idx = static_cast<uint64_t>(k_pos) * num_kv_heads + kh;
        const uint64_t kv_base = head_idx * kHeadDim;
        const uint64_t s_off = head_idx * 8 + grp;

        const uint2 kq = reinterpret_cast<const uint2*>(k_q_stage + kv_base)[lane];
        const float ks = bf16_to_f32(k_s_stage[s_off]);
        const float2 k0 = e4m3x2_to_float2(kq.x & 0xffffu);
        const float2 k1 = e4m3x2_to_float2(kq.x >> 16);
        const float2 k2 = e4m3x2_to_float2(kq.y & 0xffffu);
        const float2 k3 = e4m3x2_to_float2(kq.y >> 16);
        float dot = q_r[0] * k0.x;
        dot = fmaf(q_r[1], k0.y, dot);
        dot = fmaf(q_r[2], k1.x, dot);
        dot = fmaf(q_r[3], k1.y, dot);
        dot = fmaf(q_r[4], k2.x, dot);
        dot = fmaf(q_r[5], k2.y, dot);
        dot = fmaf(q_r[6], k3.x, dot);
        dot = fmaf(q_r[7], k3.y, dot);
        dot = warp_sum(dot * ks);

        const uint2 vq = reinterpret_cast<const uint2*>(v_q_stage + kv_base)[lane];
        const float vs = bf16_to_f32(v_s_stage[s_off]);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        const float ps = p * vs;
        const float2 v0 = e4m3x2_to_float2(vq.x & 0xffffu);
        const float2 v1 = e4m3x2_to_float2(vq.x >> 16);
        const float2 v2 = e4m3x2_to_float2(vq.y & 0xffffu);
        const float2 v3 = e4m3x2_to_float2(vq.y >> 16);
        l_i = fmaf(l_i, alpha, p);
        o_r[0] = fmaf(o_r[0], alpha, ps * v0.x);
        o_r[1] = fmaf(o_r[1], alpha, ps * v0.y);
        o_r[2] = fmaf(o_r[2], alpha, ps * v1.x);
        o_r[3] = fmaf(o_r[3], alpha, ps * v1.y);
        o_r[4] = fmaf(o_r[4], alpha, ps * v2.x);
        o_r[5] = fmaf(o_r[5], alpha, ps * v2.y);
        o_r[6] = fmaf(o_r[6], alpha, ps * v3.x);
        o_r[7] = fmaf(o_r[7], alpha, ps * v3.y);
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][d0 + j] = o_r[j];
    }
    __syncthreads();

    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale = expf(s_m[w] - m_all);
            l_all = fmaf(s_l[w], scale, l_all);
            o_all = fmaf(s_o[w][tid], scale, o_all);
        }
    }

    const uint64_t q_off = q_row_base + tid;
    const float out_val =
        (l_all > 0.0f ? (o_all / l_all) : 0.0f) * sigmoidf_fast(bf16_to_f32(gate[q_off]));
    attn_out[q_off] = f32_to_bf16(out_val);
    pdl_trigger();
}

namespace {

template <int kGqaHeads>
__device__ __forceinline__ void qsa_attention_fp8_gqa_impl(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = static_cast<int>(blockIdx.x);
    const int q_group = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    if (r >= rows) return;

    const int q_per_kv = num_q_heads / num_kv_heads;
    const int groups_per_kv = q_per_kv / kGqaHeads;
    const int kh = q_group / groups_per_kv;
    const int qh = q_group * kGqaHeads + warp;
    if (qh >= num_q_heads) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel =
        sparse ? ((staged_sparse ? remapped_sel : selected_groups) +
                  static_cast<uint64_t>(r) * group_budget)
               : nullptr;
    const int tail_stage_base =
        staged_sparse ? (num_unique_dev[0] * 4 + (num_complete - min_complete) * 4)
                      : (num_complete * 4);

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    // Bank-conflict-free transposed SMEM tile: [token][elem_in_lane][lane].
    __shared__ float s_k[kGqaHeads][8][32];
    __shared__ float s_v[kGqaHeads][8][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int base = 0; base < total_keys; base += kGqaHeads) {
        const int idx = base + warp;
        if (idx < total_keys) {
            int k_pos;
            if (!sparse) {
                k_pos = idx;
            } else if (idx < group_budget * 4) {
                k_pos = sel[idx >> 2] * 4 + (idx & 3);
            } else {
                k_pos = tail_stage_base + (idx - group_budget * 4);
            }
            const uint64_t head_idx = static_cast<uint64_t>(k_pos) * num_kv_heads + kh;
            const uint64_t kv_base = head_idx * kHeadDim;
            const uint64_t s_off = head_idx * 8 + grp;

            const uint2 kq = reinterpret_cast<const uint2*>(k_q_buf + kv_base)[lane];
            const float ks = bf16_to_f32(k_s_buf[s_off]);
            const float2 k0 = e4m3x2_to_float2(kq.x & 0xffffu);
            const float2 k1 = e4m3x2_to_float2(kq.x >> 16);
            const float2 k2 = e4m3x2_to_float2(kq.y & 0xffffu);
            const float2 k3 = e4m3x2_to_float2(kq.y >> 16);
            s_k[warp][0][lane] = k0.x * ks;
            s_k[warp][1][lane] = k0.y * ks;
            s_k[warp][2][lane] = k1.x * ks;
            s_k[warp][3][lane] = k1.y * ks;
            s_k[warp][4][lane] = k2.x * ks;
            s_k[warp][5][lane] = k2.y * ks;
            s_k[warp][6][lane] = k3.x * ks;
            s_k[warp][7][lane] = k3.y * ks;

            const uint2 vq = reinterpret_cast<const uint2*>(v_q_buf + kv_base)[lane];
            const float vs = bf16_to_f32(v_s_buf[s_off]);
            const float2 v0 = e4m3x2_to_float2(vq.x & 0xffffu);
            const float2 v1 = e4m3x2_to_float2(vq.x >> 16);
            const float2 v2 = e4m3x2_to_float2(vq.y & 0xffffu);
            const float2 v3 = e4m3x2_to_float2(vq.y >> 16);
            s_v[warp][0][lane] = v0.x * vs;
            s_v[warp][1][lane] = v0.y * vs;
            s_v[warp][2][lane] = v1.x * vs;
            s_v[warp][3][lane] = v1.y * vs;
            s_v[warp][4][lane] = v2.x * vs;
            s_v[warp][5][lane] = v2.y * vs;
            s_v[warp][6][lane] = v3.x * vs;
            s_v[warp][7][lane] = v3.y * vs;
        }
        __syncthreads();

        const int valid = min(kGqaHeads, total_keys - base);
        float dots[kGqaHeads];
        float m_new = m_i;
#pragma unroll
        for (int t = 0; t < kGqaHeads; ++t) {
            if (t < valid) {
                float dot = q_r[0] * s_k[t][0][lane];
                dot = fmaf(q_r[1], s_k[t][1][lane], dot);
                dot = fmaf(q_r[2], s_k[t][2][lane], dot);
                dot = fmaf(q_r[3], s_k[t][3][lane], dot);
                dot = fmaf(q_r[4], s_k[t][4][lane], dot);
                dot = fmaf(q_r[5], s_k[t][5][lane], dot);
                dot = fmaf(q_r[6], s_k[t][6][lane], dot);
                dot = fmaf(q_r[7], s_k[t][7][lane], dot);
                dot = warp_sum(dot);
                dots[t] = dot;
                m_new = fmaxf(m_new, dot);
            }
        }
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        l_i *= alpha;
#pragma unroll
        for (int j = 0; j < 8; ++j) o_r[j] *= alpha;
#pragma unroll
        for (int t = 0; t < kGqaHeads; ++t) {
            if (t < valid) {
                const float p = expf(dots[t] - m_new);
                l_i += p;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_r[j] = fmaf(p, s_v[t][j][lane], o_r[j]);
                }
            }
        }
        m_i = m_new;
        __syncthreads();
    }

    const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
    const uint4 g_vec = reinterpret_cast<const uint4*>(gate + q_row_base)[lane];
    auto pack2 = [inv_l](float a, float b, uint32_t gpair) -> uint32_t {
        const __nv_bfloat16 ba = f32_to_bf16((a * inv_l) * sigmoidf_fast(bf16_lo(gpair)));
        const __nv_bfloat16 bb = f32_to_bf16((b * inv_l) * sigmoidf_fast(bf16_hi(gpair)));
        const uint16_t ua = *reinterpret_cast<const uint16_t*>(&ba);
        const uint16_t ub = *reinterpret_cast<const uint16_t*>(&bb);
        return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
    };
    uint4 out_vec;
    out_vec.x = pack2(o_r[0], o_r[1], g_vec.x);
    out_vec.y = pack2(o_r[2], o_r[3], g_vec.y);
    out_vec.z = pack2(o_r[4], o_r[5], g_vec.z);
    out_vec.w = pack2(o_r[6], o_r[7], g_vec.w);
    reinterpret_cast<uint4*>(attn_out + q_row_base)[lane] = out_vec;
    pdl_trigger();
}

}  // namespace

// GQA-4 shared-KV FP8 QSA attention (4 Q-heads per CTA sharing dequantized K/V tiles in SMEM).
// Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`).
// Grid: (rows, num_q_heads / 4), Block: 128.
extern "C" __global__ __launch_bounds__(128) void qwen4_qsa_attention_fp8_staged_gqa4(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    qsa_attention_fp8_gqa_impl<4>(q, gate, k_q_buf, k_s_buf, v_q_buf, v_s_buf, selected_groups,
                                  remapped_sel, num_unique_dev, attn_out, start_pos_ptr, row_offset,
                                  rows, num_q_heads, num_kv_heads, group_budget);
}

// Hybrid FP8-Score (`m16n8k32`) + Lifted-BF16-Value (`m16n8k16`) GQA-8 FP8 QSA attention:
// - Quantizes Q[8, 256] once per CTA per 32-dim scale group into E4M3 (`s_q_u32`).
// - Score GEMM uses coalesced `uint4` (`ldg.128`) K_fp8 prefetch into XOR-swizzled SMEM +
//   `ldmatrix.x4` + FP8 `mma.sync.aligned.m16n8k32` (ZERO K dequant, 2x Tensor Core rate).
// - Value GEMM uses coalesced `uint4` V_fp8 prefetch + single-HMUL2 lifted `e4m3x2_to_bf16x2_scaled`
//   + `ldmatrix.x4.trans` + `m16n8k16`.
// Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`),
// and compiles cleanly on both sm_89 and sm_120a with 0 spills.
// Grid: (rows, num_kv_heads), Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 4) void qwen4_qsa_attention_fp8_staged_gqa8(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;  // (1 / sqrt(256)) * log2(e)
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows || kh >= num_kv_heads) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int q_head_base = kh * 8;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel =
        sparse ? ((staged_sparse ? remapped_sel : selected_groups) +
                  static_cast<uint64_t>(r) * group_budget)
               : nullptr;
    const int tail_stage_base =
        staged_sparse ? (num_unique_dev[0] * 4 + (num_complete - min_complete) * 4)
                      : (num_complete * 4);

    // Compact bank-conflict-free SMEM (~21.4 KiB total, 4 CTAs/SM; exact BF16 Q so zero Q
    // quantization error, and per-warp double-buffered BF16 K/V tiles with lifted single-HMUL2
    // FP8->BF16 dequant):
    __shared__ __align__(16) __nv_bfloat16 s_q_bf16[8][264];
    __shared__ __nv_bfloat16 s_p[4][8][24];
    __shared__ __align__(16) __nv_bfloat16 s_kv[4][2][16][40];
    __shared__ __align__(16) __nv_bfloat16 s_ks[4][16][8];
    __shared__ int32_t s_kpos[4][16];
    __shared__ float s_merge_m[4];
    __shared__ float s_merge_l[4];
    __shared__ float s_merge_o[4][kHeadDim];

    // 1. Cooperatively load BF16 Q[8, 256] into SMEM via coalesced uint4 (4 warps x 2 heads).
    const uint64_t q_group_base = (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int h_loc = warp * 2 + sub;
        reinterpret_cast<uint4*>(s_q_bf16[h_loc])[lane] =
            reinterpret_cast<const uint4*>(q + q_group_base + h_loc * kHeadDim)[lane];
    }
    __syncthreads();

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int kv_tok = lane >> 1;  // 0..15 (coalesced uint4 FP8 loads)
    const int kv_half = lane & 1;  // 0 or 1 (16-dim half of 32-dim scale group)
    const int ldm_k_row = lane & 15;
    const int ldm_k_col = (lane >> 4) * 8;
    const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_v_dim = ((lane >> 3) & 1) * 8;

    for (int base = warp * 16; base < total_keys; base += 64) {
        if (lane < 16) {
            const int idx = base + lane;
            int kp = -1;
            if (idx < total_keys) {
                if (!sparse) {
                    kp = idx;
                } else if (idx < group_budget * 4) {
                    kp = sel[idx >> 2] * 4 + (idx & 3);
                } else {
                    kp = tail_stage_base + (idx - group_budget * 4);
                }
            }
            s_kpos[warp][lane] = kp;
            *reinterpret_cast<uint4*>(s_ks[warp][lane]) =
                (kp >= 0) ? *reinterpret_cast<const uint4*>(
                                k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();

        const int tv = s_kpos[warp][kv_tok];
        const uint64_t kv_head =
            tv >= 0 ? (static_cast<uint64_t>(tv) * num_kv_heads + kh) : 0ull;
        const uint8_t* kq_ptr = k_q_buf + kv_head * kHeadDim;
        const uint8_t* vq_ptr = v_q_buf + kv_head * kHeadDim;

        // 2. Exact BF16 Score GEMM: K_bf16[16, 256] x Q_bf16[8, 256]^T -> S^T[16, 8] with
        //    double-buffered SMEM and lifted single-HMUL2 FP8->BF16 dequant.
        uint4 cur_q = (tv >= 0) ? reinterpret_cast<const uint4*>(kq_ptr)[kv_half]
                                : make_uint4(0u, 0u, 0u, 0u);
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = reinterpret_cast<const uint4*>(kq_ptr + (grp + 1) * 32)[kv_half];
            }
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv[warp][buf][kv_tok][kv_half * 16]);
            if (tv >= 0) {
                const uint32_t su = __bfloat16_as_ushort(s_ks[warp][kv_tok][grp]);
                const uint32_t sp = bf16x2_mul(su | (su << 16), 0x77807780u);
                uint4 d0, d1;
                d0.x = e4m3x2_to_bf16x2_scaled(cur_q.x & 0xffffu, sp);
                d0.y = e4m3x2_to_bf16x2_scaled(cur_q.x >> 16, sp);
                d0.z = e4m3x2_to_bf16x2_scaled(cur_q.y & 0xffffu, sp);
                d0.w = e4m3x2_to_bf16x2_scaled(cur_q.y >> 16, sp);
                d1.x = e4m3x2_to_bf16x2_scaled(cur_q.z & 0xffffu, sp);
                d1.y = e4m3x2_to_bf16x2_scaled(cur_q.z >> 16, sp);
                d1.z = e4m3x2_to_bf16x2_scaled(cur_q.w & 0xffffu, sp);
                d1.w = e4m3x2_to_bf16x2_scaled(cur_q.w >> 16, sp);
                dst_u4[0] = d0;
                dst_u4[1] = d1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k_off = grp * 32 + sub * 16;
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&s_kv[warp][buf][ldm_k_row][sub * 16 + ldm_k_col]));
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q_bf16[g][k_off + 2 * t]);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t*>(&s_q_bf16[g][k_off + 8 + 2 * t]);
                mma_bf16_m16n8k16(s_acc, a[0], a[1], a[2], a[3], b0, b1);
            }
            cur_q = nxt_q;
        }

        // 3. Online softmax across 16 tokens for heads (2*t, 2*t + 1).
        const int tok0 = s_kpos[warp][g];
        const int tok1 = s_kpos[warp][g + 8];
        const float sc0 = tok0 >= 0 ? (s_acc[0] * kScaleLog2E) : -FLT_MAX;
        const float sc1 = tok0 >= 0 ? (s_acc[1] * kScaleLog2E) : -FLT_MAX;
        const float sc2 = tok1 >= 0 ? (s_acc[2] * kScaleLog2E) : -FLT_MAX;
        const float sc3 = tok1 >= 0 ? (s_acc[3] * kScaleLog2E) : -FLT_MAX;

        float m_tile0 = fmaxf(sc0, sc2);
        float m_tile1 = fmaxf(sc1, sc3);
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

        const float m_new0 = fmaxf(m_h[0], m_tile0);
        const float m_new1 = fmaxf(m_h[1], m_tile1);
        const bool need_rescale = (m_new0 > m_h[0]) || (m_new1 > m_h[1]);
        float alpha0 = 1.0f;
        float alpha1 = 1.0f;
        if (__any_sync(0xffffffffu, need_rescale)) {
            alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
            alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                o_acc[dk][0] *= alpha0;
                o_acc[dk][2] *= alpha0;
                o_acc[dk][1] *= alpha1;
                o_acc[dk][3] *= alpha1;
            }
        }

        const float p0 = tok0 >= 0 ? exp2f(sc0 - m_new0) : 0.0f;
        const float p1 = tok0 >= 0 ? exp2f(sc1 - m_new1) : 0.0f;
        const float p2 = tok1 >= 0 ? exp2f(sc2 - m_new0) : 0.0f;
        const float p3 = tok1 >= 0 ? exp2f(sc3 - m_new1) : 0.0f;

        float sum_p0 = p0 + p2;
        float sum_p1 = p1 + p3;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

        l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
        l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
        m_h[0] = m_new0;
        m_h[1] = m_new1;

        s_p[warp][2 * t][g] = f32_to_bf16(p0);
        s_p[warp][2 * t + 1][g] = f32_to_bf16(p1);
        s_p[warp][2 * t][g + 8] = f32_to_bf16(p2);
        s_p[warp][2 * t + 1][g + 8] = f32_to_bf16(p3);
        if (lane < 16) {
            const int kp = s_kpos[warp][lane];
            *reinterpret_cast<uint4*>(s_ks[warp][lane]) =
                (kp >= 0) ? *reinterpret_cast<const uint4*>(
                                v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][2 * t]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][2 * t + 8]);

        // 4. Value GEMM: V^T[256, 16] x P^T[16, 8] -> O^T[256, 8] with double-buffered SMEM
        //    and lifted single-HMUL2 FP8->BF16 dequant.
        uint4 cur_q_v = (tv >= 0) ? reinterpret_cast<const uint4*>(vq_ptr)[kv_half]
                                  : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = reinterpret_cast<const uint4*>(vq_ptr + (grp + 1) * 32)[kv_half];
            }
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv[warp][buf][kv_tok][kv_half * 16]);
            if (tv >= 0) {
                const uint32_t su = __bfloat16_as_ushort(s_ks[warp][kv_tok][grp]);
                const uint32_t sp = bf16x2_mul(su | (su << 16), 0x77807780u);
                uint4 d0, d1;
                d0.x = e4m3x2_to_bf16x2_scaled(cur_q_v.x & 0xffffu, sp);
                d0.y = e4m3x2_to_bf16x2_scaled(cur_q_v.x >> 16, sp);
                d0.z = e4m3x2_to_bf16x2_scaled(cur_q_v.y & 0xffffu, sp);
                d0.w = e4m3x2_to_bf16x2_scaled(cur_q_v.y >> 16, sp);
                d1.x = e4m3x2_to_bf16x2_scaled(cur_q_v.z & 0xffffu, sp);
                d1.y = e4m3x2_to_bf16x2_scaled(cur_q_v.z >> 16, sp);
                d1.z = e4m3x2_to_bf16x2_scaled(cur_q_v.w & 0xffffu, sp);
                d1.w = e4m3x2_to_bf16x2_scaled(cur_q_v.w >> 16, sp);
                dst_u4[0] = d0;
                dst_u4[1] = d1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a, smem_addr(&s_kv[warp][buf][ldm_v_tok][sub * 16 + ldm_v_dim]));
                mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], pb0, pb1);
            }
            cur_q_v = nxt_q;
        }
    }

    // 5. Final 4-warp online-softmax merge + fused `* sigmoid(gate)` store per Q head.
    // Static indexing of `o_acc` via `sub_h ? ... : ...` keeps all 64 accumulators in registers
    // (0 bytes stack frame / local memory).
    for (int h = 0; h < 8; ++h) {
        const int want_t = h >> 1;
        const int sub_h = h & 1;
        if (t == want_t) {
            if (g == 0) {
                s_merge_m[warp] = sub_h ? m_h[1] : m_h[0];
                s_merge_l[warp] = sub_h ? l_h[1] : l_h[0];
            }
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                s_merge_o[warp][dk * 16 + g] = sub_h ? o_acc[dk][1] : o_acc[dk][0];
                s_merge_o[warp][dk * 16 + g + 8] = sub_h ? o_acc[dk][3] : o_acc[dk][2];
            }
        }
        __syncthreads();

        float m_all = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_merge_l[w] > 0.0f) m_all = fmaxf(m_all, s_merge_m[w]);
        }
        float l_all = 0.0f;
        float w_sc[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_sc[w] = (s_merge_l[w] > 0.0f) ? exp2f(s_merge_m[w] - m_all) : 0.0f;
            l_all = fmaf(s_merge_l[w], w_sc[w], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const uint64_t q_row_base =
            (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kHeadDim;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int d = tid + pass * 128;
            float o_all = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                o_all = fmaf(s_merge_o[w][d], w_sc[w], o_all);
            }
            const float out_val = (o_all * inv_l) * sigmoidf_fast(bf16_to_f32(gate[q_row_base + d]));
            attn_out[q_row_base + d] = f32_to_bf16(out_val);
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Multi-query (8 adjacent query rows / CTA) group-union sparse QSA FP8 attention for GQA-8
// (`num_q_heads = 16, num_kv_heads = 2, head_dim = 256, compress_ratio = 4`):
// - Each of the 8 warps owns 1 complete query row (`r = r_block * 8 + warp`, 8 GQA heads) ->
//   ZERO cross-warp merge epilogue, identical grid (`ceil(rows / 8), 2`) to `dense_gqa8`.
// - Builds an exact 8-bit per-group union mask across the 8 adjacent queries in 512-group
//   windows (`2,048` tokens/window, streaming arbitrarily long contexts), sharing K/V loads
//   and native hardware `cvt.rn.f16x2.e4m3x2` dequants across all 8 queries (up to 8x less
//   L2/DRAM + dequant work) and running 2x peak F16-acc FP16-MMA (`m16n8k16.f16.f16.f16.f16`).
// - Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`),
//   and fits in 49,108 B static SMEM (< 48 KiB -> 2 CTAs/SM) with 0 spills on sm_89 and sm_120a.
// Grid: (ceil(rows / 8), num_kv_heads), Block: 256 (8 warps).
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_qsa_attention_fp8_sparse_q8_gqa8(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 256;
    constexpr float kLog2E = 1.4426950408889634f;

    const int r_block = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads) return;

    const int warp = tid >> 5;  // 0..7 -> query row `r = r_block * 8 + warp`
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = r_block * 8;
    const int r = r_base + warp;
    const int q_head_base = kh * 8;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int num_unique = staged_sparse ? num_unique_dev[0] : 0;
    const int cta_rows_end = min(r_base + 8, rows);
    const int max_grp_idx = staged_sparse ? num_unique : ((start_pos + cta_rows_end) >> 2);

    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse_w = (r < rows) && (num_complete > group_budget);
    const int32_t* sel_w =
        sparse_w ? ((staged_sparse ? remapped_sel : selected_groups) +
                    static_cast<uint64_t>(r) * group_budget)
                 : nullptr;

    __shared__ __align__(16) __half s_q_f16[8][8][264];  // 33,792 B
    __shared__ __align__(16) __half s_kv_f16[32][136];   //  8,704 B
    __shared__ __align__(16) __half s_ks[32][8];         //    512 B
    __shared__ __align__(16) __half s_vs[32][8];         //    512 B
    __shared__ uint32_t s_mask_u32[1024];                //  4,096 B (4096 groups/window, 8b/grp)
    __shared__ uint32_t s_batch[136];                    //    544 B ((grp_id << 8) | qmask)
    __shared__ int32_t s_kpos[32];                       //    128 B
    __shared__ uint8_t s_kmask[32];                      //     32 B
    __shared__ int s_warp_cnt[4];                        //     16 B
    __shared__ uint32_t s_slice_mask;                    //      4 B (32 x 128-group slice presence)
    __shared__ int s_tail_cnt;                           //      4 B

    // 1. Each warp loads its own pre-scaled F16 query row Q[8, 256] (`Q * 1/sqrt(256)`).
    if (r < rows) {
        const uint64_t q_group_base =
            (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
#pragma unroll
        for (int h_loc = 0; h_loc < 8; ++h_loc) {
            const uint4 qv =
                reinterpret_cast<const uint4*>(q + q_group_base + h_loc * kHeadDim)[lane];
            reinterpret_cast<uint4*>(s_q_f16[warp][h_loc])[lane] = make_uint4(
                bf16x2_to_f16x2_scaled_sm89(qv.x, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.y, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.z, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.w, 0.0625f));
        }
    }

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const uint8_t my_bit = static_cast<uint8_t>(1u << warp);
    const int v_tok = tid >> 3;
    const int v_chunk = tid & 7;
    const int v_grp_loc = v_chunk >> 1;
    const int v_h16 = v_chunk & 1;

    int win_base = 0;
    int cur_win_base = 0;
    uint32_t active_slices = 0u;
    int batch_cnt = 0;
    int batch_pos = 0;
    bool tail_done = false;

    while (true) {
        // Refill `s_batch` until we have >= 8 union groups (32 keys) or all windows are drained.
        while ((batch_cnt - batch_pos) < 8 && (active_slices != 0u || win_base < max_grp_idx)) {
            if (active_slices == 0u) {
                cur_win_base = win_base;
                win_base += 4096;
                reinterpret_cast<uint4*>(s_mask_u32)[tid] = make_uint4(0u, 0u, 0u, 0u);
                if (tid == 0) {
                    s_slice_mask = 0u;
                }
                __syncthreads();
                uint32_t local_sbit = 0u;
                if (r < rows) {
                    if (sparse_w) {
                        for (int i = lane; i < group_budget; i += 32) {
                            const int grp_id = sel_w[i];
                            const int lg = grp_id - cur_win_base;
                            if (static_cast<unsigned>(lg) < 4096u) {
                                atomicOr(&s_mask_u32[lg >> 2], 1u << (((lg & 3) << 3) + warp));
                                local_sbit |= 1u << (lg >> 7);
                            }
                        }
                    } else {
                        const int lim = min(4096, max(0, num_complete - cur_win_base));
                        for (int lg = lane; lg < lim; lg += 32) {
                            atomicOr(&s_mask_u32[lg >> 2], 1u << (((lg & 3) << 3) + warp));
                            local_sbit |= 1u << (lg >> 7);
                        }
                    }
                }
                // Warp-reduce `local_sbit` and merge into CTA `s_slice_mask`.
                local_sbit |= __shfl_xor_sync(0xffffffffu, local_sbit, 16);
                local_sbit |= __shfl_xor_sync(0xffffffffu, local_sbit, 8);
                local_sbit |= __shfl_xor_sync(0xffffffffu, local_sbit, 4);
                local_sbit |= __shfl_xor_sync(0xffffffffu, local_sbit, 2);
                local_sbit |= __shfl_xor_sync(0xffffffffu, local_sbit, 1);
                if (lane == 0 && local_sbit != 0u) {
                    atomicOr(&s_slice_mask, local_sbit);
                }
                __syncthreads();
                active_slices = s_slice_mask;
                if (active_slices == 0u) continue;
            }

            const int slice = __ffs(active_slices) - 1;
            active_slices &= active_slices - 1u;

            const int rem = batch_cnt - batch_pos;
            if (batch_pos > 0) {
                const uint32_t keep_val = (tid < rem) ? s_batch[batch_pos + tid] : 0u;
                __syncthreads();
                if (tid < rem) s_batch[tid] = keep_val;
            }

            uint32_t m = 0u;
            if (tid < 128) {
                const uint32_t mw = s_mask_u32[slice * 32 + (tid >> 2)];
                m = (mw >> ((tid & 3) * 8)) & 0xffu;
            }
            const uint32_t bm = __ballot_sync(0xffffffffu, m != 0u);
            if (warp < 4 && lane == 0) {
                s_warp_cnt[warp] = __popc(bm);
            }
            __syncthreads();

            if (tid < 128 && m != 0u) {
                int w_off = rem + __popc(bm & ((1u << lane) - 1u));
                if (warp > 0) w_off += s_warp_cnt[0];
                if (warp > 1) w_off += s_warp_cnt[1];
                if (warp > 2) w_off += s_warp_cnt[2];
                s_batch[w_off] =
                    (static_cast<uint32_t>(cur_win_base + slice * 128 + tid) << 8) | m;
            }
            batch_cnt = rem + s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
            batch_pos = 0;
            __syncthreads();
        }

        // Populate `s_kpos[0..31]` and `s_kmask[0..31]` for the next 32-key tile.
        if (batch_pos < batch_cnt) {
            const int take_g = min(8, batch_cnt - batch_pos);
            if (tid < 32) {
                const int gi = tid >> 2;
                if (gi < take_g) {
                    const uint32_t pk = s_batch[batch_pos + gi];
                    s_kpos[tid] = static_cast<int>(pk >> 8) * 4 + (tid & 3);
                    s_kmask[tid] = static_cast<uint8_t>(pk & 0xffu);
                } else {
                    s_kpos[tid] = -1;
                    s_kmask[tid] = 0u;
                }
            }
            batch_pos += take_g;
            __syncthreads();
        } else if (!tail_done) {
            tail_done = true;
            if (tid == 0) {
                int nt = 0;
                for (int w = 0; w < 8; ++w) {
                    const int rw = r_base + w;
                    if (rw >= rows) continue;
                    const int pw = start_pos + rw;
                    const int ncw = (pw + 1) >> 2;
                    const int tc = (pw + 1) & 3;
                    const int tb = staged_sparse ? (num_unique * 4 + (ncw - min_complete) * 4)
                                                 : (ncw * 4);
                    for (int j = 0; j < tc; ++j) {
                        const int kp = tb + j;
                        int found = -1;
                        for (int u = 0; u < nt; ++u) {
                            if (s_kpos[u] == kp) {
                                found = u;
                                break;
                            }
                        }
                        if (found >= 0) {
                            s_kmask[found] |= static_cast<uint8_t>(1u << w);
                        } else {
                            s_kpos[nt] = kp;
                            s_kmask[nt] = static_cast<uint8_t>(1u << w);
                            ++nt;
                        }
                    }
                }
                for (int u = nt; u < 32; ++u) {
                    s_kpos[u] = -1;
                    s_kmask[u] = 0u;
                }
                s_tail_cnt = nt;
            }
            __syncthreads();
            if (s_tail_cnt == 0) break;
        } else {
            break;
        }

        // 2. Load BOTH K scales (tid 0..31) and V scales (tid 32..63) in a single barrier.
        if (tid < 32) {
            const int kp = s_kpos[tid];
            if (kp >= 0) {
                const uint4 ks_bf = *reinterpret_cast<const uint4*>(
                    k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 64) {
            const int kt = tid - 32;
            const int kp = s_kpos[kt];
            if (kp >= 0) {
                const uint4 vs_bf = *reinterpret_cast<const uint4*>(
                    v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int kv_kp = s_kpos[v_tok];
        const uint64_t kv_kh_idx =
            (kv_kp >= 0) ? (static_cast<uint64_t>(kv_kp) * num_kv_heads + kh) : 0ull;

        const bool v00 = (r < rows) && ((s_kmask[g] & my_bit) != 0);
        const bool v01 = (r < rows) && ((s_kmask[g + 8] & my_bit) != 0);
        const bool v10 = (r < rows) && ((s_kmask[16 + g] & my_bit) != 0);
        const bool v11 = (r < rows) && ((s_kmask[24 + g] & my_bit) != 0);
        const bool active0 = (__ballot_sync(0xffffffffu, v00 || v01) != 0u);
        const bool active1 = (__ballot_sync(0xffffffffu, v10 || v11) != 0u);
        const bool warp_active = active0 || active1;

        float s_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint64_t kv_base0 = kv_kh_idx * kHeadDim + v_grp_loc * 32 + v_h16 * 16;
        uint4 qk_cur = (kv_kp >= 0) ? *reinterpret_cast<const uint4*>(k_q_buf + kv_base0)
                                    : make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_pref = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_chunk * 16]);
            if (kv_kp >= 0) {
                const __half2 sc = __half2half2(s_ks[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncthreads();

            // Software-pipeline next global KV load in parallel with Q@K^T MMA (+ softmax).
            if (half_d == 0) {
                if (kv_kp >= 0) {
                    qk_cur = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 128);
                }
            } else {
                if (kv_kp >= 0) {
                    qv_pref = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0);
                }
            }

            const int ldm_k_row = lane & 15;
            const int ldm_k_col = (lane >> 4) * 8;
            if (active0 && active1) {
                uint32_t sh00 = 0u, sh01 = 0u, sh10 = 0u, sh11 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a0[4], a1[4];
                    ldmatrix_x4(a0, smem_addr(&s_kv_f16[ldm_k_row][sub_k * 16 + ldm_k_col]));
                    ldmatrix_x4(a1, smem_addr(&s_kv_f16[16 + ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], b0, b1);
                        mma_f16_m16n8k16_init_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], b0, b1);
                        mma_f16_m16n8k16_acc_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    }
                }
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh00));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh01));
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh10));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh11));
                s_acc0[0] += f00.x;
                s_acc0[1] += f00.y;
                s_acc0[2] += f01.x;
                s_acc0[3] += f01.y;
                s_acc1[0] += f10.x;
                s_acc1[1] += f10.y;
                s_acc1[2] += f11.x;
                s_acc1[3] += f11.y;
            } else if (active0) {
                uint32_t sh0 = 0u, sh1 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a0[4];
                    ldmatrix_x4(a0, smem_addr(&s_kv_f16[ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    }
                }
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                s_acc0[0] += f00.x;
                s_acc0[1] += f00.y;
                s_acc0[2] += f01.x;
                s_acc0[3] += f01.y;
            } else if (active1) {
                uint32_t sh0 = 0u, sh1 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, smem_addr(&s_kv_f16[16 + ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    }
                }
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                s_acc1[0] += f10.x;
                s_acc1[1] += f10.y;
                s_acc1[2] += f11.x;
                s_acc1[3] += f11.y;
            }
            __syncthreads();
        }

        // 3. Per-warp masked Online Softmax.
        uint32_t pb0_0 = 0u, pb1_0 = 0u, pb0_1 = 0u, pb1_1 = 0u;
        if (warp_active) {
            const float sc00 = v00 ? (s_acc0[0] * kLog2E) : -FLT_MAX;
            const float sc01 = v00 ? (s_acc0[1] * kLog2E) : -FLT_MAX;
            const float sc02 = v01 ? (s_acc0[2] * kLog2E) : -FLT_MAX;
            const float sc03 = v01 ? (s_acc0[3] * kLog2E) : -FLT_MAX;
            const float sc10 = v10 ? (s_acc1[0] * kLog2E) : -FLT_MAX;
            const float sc11 = v10 ? (s_acc1[1] * kLog2E) : -FLT_MAX;
            const float sc12 = v11 ? (s_acc1[2] * kLog2E) : -FLT_MAX;
            const float sc13 = v11 ? (s_acc1[3] * kLog2E) : -FLT_MAX;

            float m_tile0 = fmaxf(fmaxf(sc00, sc02), fmaxf(sc10, sc12));
            float m_tile1 = fmaxf(fmaxf(sc01, sc03), fmaxf(sc11, sc13));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

            const float m_new0 = fmaxf(m_h[0], m_tile0);
            const float m_new1 = fmaxf(m_h[1], m_tile1);
            const bool need_rescale = (m_new0 > m_h[0]) || (m_new1 > m_h[1]);
            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            if (__any_sync(0xffffffffu, need_rescale)) {
                alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
                alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    o_acc[dk][0] *= alpha0;
                    o_acc[dk][2] *= alpha0;
                    o_acc[dk][1] *= alpha1;
                    o_acc[dk][3] *= alpha1;
                }
            }

            const float p00 = v00 ? exp2f(sc00 - m_new0) : 0.0f;
            const float p01 = v00 ? exp2f(sc01 - m_new1) : 0.0f;
            const float p02 = v01 ? exp2f(sc02 - m_new0) : 0.0f;
            const float p03 = v01 ? exp2f(sc03 - m_new1) : 0.0f;
            const float p10 = v10 ? exp2f(sc10 - m_new0) : 0.0f;
            const float p11 = v10 ? exp2f(sc11 - m_new1) : 0.0f;
            const float p12 = v11 ? exp2f(sc12 - m_new0) : 0.0f;
            const float p13 = v11 ? exp2f(sc13 - m_new1) : 0.0f;

            float sum_p0 = (p00 + p02) + (p10 + p12);
            float sum_p1 = (p01 + p03) + (p11 + p13);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

            l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
            l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
            m_h[0] = m_new0;
            m_h[1] = m_new1;

            // Warp-register transpose of P (8x32 FP16) into MMA B-fragments (0 SMEM!).
            const __half2 q0_h = __floats2half2_rn(p00, p01);
            const __half2 q1_h = __floats2half2_rn(p02, p03);
            const __half2 q2_h = __floats2half2_rn(p10, p11);
            const __half2 q3_h = __floats2half2_rn(p12, p13);
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(&q0_h);
            const uint32_t q1 = *reinterpret_cast<const uint32_t*>(&q1_h);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(&q2_h);
            const uint32_t q3 = *reinterpret_cast<const uint32_t*>(&q3_h);
            const int src_a = (2 * t) * 4 + (g >> 1);
            const int src_b = src_a + 4;
            const uint32_t sel_p = (g & 1) ? 0x7632u : 0x5410u;
            pb0_0 = __byte_perm(__shfl_sync(0xffffffffu, q0, src_a),
                                __shfl_sync(0xffffffffu, q0, src_b), sel_p);
            pb1_0 = __byte_perm(__shfl_sync(0xffffffffu, q1, src_a),
                                __shfl_sync(0xffffffffu, q1, src_b), sel_p);
            pb0_1 = __byte_perm(__shfl_sync(0xffffffffu, q2, src_a),
                                __shfl_sync(0xffffffffu, q2, src_b), sel_p);
            pb1_1 = __byte_perm(__shfl_sync(0xffffffffu, q3, src_a),
                                __shfl_sync(0xffffffffu, q3, src_b), sel_p);
        }

        // 4. Cooperative V dequant + F16-MMA in two 128-dim passes (pipelined global loads).
#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_chunk * 16]);
            if (kv_kp >= 0) {
                const __half2 sc = __half2half2(s_vs[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncthreads();

            if (half_d == 0 && kv_kp >= 0) {
                qv_pref = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 128);
            }

            if (warp_active) {
                const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
                const int ldm_v_dim = ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int sub_d = 0; sub_d < 8; ++sub_d) {
                    const int dk = half_d * 8 + sub_d;
                    uint32_t oh0 = 0u, oh1 = 0u;
                    if (active0) {
                        uint32_t a0[4];
                        ldmatrix_x4_trans(
                            a0, smem_addr(&s_kv_f16[ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                        mma_f16_m16n8k16_init_sm89(oh0, oh1, a0[0], a0[1], a0[2], a0[3], pb0_0,
                                                   pb1_0);
                    }
                    if (active1) {
                        uint32_t a1[4];
                        ldmatrix_x4_trans(
                            a1, smem_addr(&s_kv_f16[16 + ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                        if (active0) {
                            mma_f16_m16n8k16_acc_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1,
                                                      pb1_1);
                        } else {
                            mma_f16_m16n8k16_init_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1,
                                                       pb1_1);
                        }
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                    o_acc[dk][0] += f0.x;
                    o_acc[dk][1] += f0.y;
                    o_acc[dk][2] += f1.x;
                    o_acc[dk][3] += f1.y;
                }
            }
            __syncthreads();
        }
    }

    // 5. Direct per-warp epilogue: normalize + `* sigmoid(gate)` + store.
    if (r < rows) {
        const float inv_l0 = (l_h[0] > 0.0f) ? (1.0f / l_h[0]) : 0.0f;
        const float inv_l1 = (l_h[1] > 0.0f) ? (1.0f / l_h[1]) : 0.0f;
        const uint64_t row_base = static_cast<uint64_t>(r) * num_q_heads;
        const uint64_t h0_base = (row_base + (q_head_base + 2 * t)) * kHeadDim;
        const uint64_t h1_base = (row_base + (q_head_base + 2 * t + 1)) * kHeadDim;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int d0 = dk * 16 + g;
            const int d1 = d0 + 8;
            attn_out[h0_base + d0] = f32_to_bf16((o_acc[dk][0] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d0])));
            attn_out[h0_base + d1] = f32_to_bf16((o_acc[dk][2] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d1])));
            attn_out[h1_base + d0] = f32_to_bf16((o_acc[dk][1] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d0])));
            attn_out[h1_base + d1] = f32_to_bf16((o_acc[dk][3] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d1])));
        }
    }
}

// 4-row Sparse FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 4` rows/CTA, `Bc = 32` union keys/tile,
// 4 warps = 128 threads, 31.5 KiB SMEM -> 3 CTAs/SM):
// - Tighter 4-query union reduces tile count and idle-warp K/V work at long context (16K-128K).
// - 4-bit group bitmask packs 8,192 groups (32,768 tokens) into the same 4 KiB window with a
//   64-bit slice presence mask so 32K prompts scan `selected_groups` only once per CTA.
// Grid: (ceil(rows / 4), num_kv_heads), Block: 128 (4 warps).
extern "C" __global__ __launch_bounds__(128, 3) void qwen4_qsa_attention_fp8_sparse_q4_gqa8(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 256;
    constexpr float kLog2E = 1.4426950408889634f;

    const int r_block = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads) return;

    const int warp = tid >> 5;  // 0..3 -> query row `r = r_block * 4 + warp`
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = r_block * 4;
    const int r = r_base + warp;
    const int q_head_base = kh * 8;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int num_unique = staged_sparse ? num_unique_dev[0] : 0;
    const int cta_rows_end = min(r_base + 4, rows);
    const int max_grp_idx = staged_sparse ? num_unique : ((start_pos + cta_rows_end) >> 2);

    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse_w = (r < rows) && (num_complete > group_budget);
    const int32_t* sel_w =
        sparse_w ? ((staged_sparse ? remapped_sel : selected_groups) +
                    static_cast<uint64_t>(r) * group_budget)
                 : nullptr;

    __shared__ __align__(16) __half s_q_f16[4][8][264];  // 16,896 B
    __shared__ __align__(16) __half s_kv_f16[32][136];   //  8,704 B
    __shared__ __align__(16) __half s_ks[32][8];         //    512 B
    __shared__ __align__(16) __half s_vs[32][8];         //    512 B
    __shared__ uint32_t s_mask_u32[1024];                //  4,096 B (8192 groups/window, 4b/grp)
    __shared__ uint32_t s_batch[136];                    //    544 B
    __shared__ int32_t s_kpos[32];                       //    128 B
    __shared__ uint8_t s_kmask[32];                      //     32 B
    __shared__ int s_warp_cnt[4];                        //     16 B
    __shared__ uint32_t s_slice_mask[2];                 //      8 B (64 x 128-group slices)
    __shared__ int s_tail_cnt;                           //      4 B

    if (r < rows) {
        const uint64_t q_group_base =
            (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
#pragma unroll
        for (int h_loc = 0; h_loc < 8; ++h_loc) {
            const uint4 qv =
                reinterpret_cast<const uint4*>(q + q_group_base + h_loc * kHeadDim)[lane];
            reinterpret_cast<uint4*>(s_q_f16[warp][h_loc])[lane] = make_uint4(
                bf16x2_to_f16x2_scaled_sm89(qv.x, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.y, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.z, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.w, 0.0625f));
        }
    }

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const uint8_t my_bit = static_cast<uint8_t>(1u << warp);
    const int v_tok = tid >> 2;      // 0..31 (32 key tokens)
    const int v_grp_loc = tid & 3;   // 0..3  (4 x 32-dim scale groups = 128 dims)

    int win_base = 0;
    int cur_win_base = 0;
    uint32_t active_lo = 0u;
    uint32_t active_hi = 0u;
    int batch_cnt = 0;
    int batch_pos = 0;
    bool tail_done = false;

    while (true) {
        while ((batch_cnt - batch_pos) < 8 &&
               ((active_lo | active_hi) != 0u || win_base < max_grp_idx)) {
            if ((active_lo | active_hi) == 0u) {
                cur_win_base = win_base;
                win_base += 8192;
                reinterpret_cast<uint4*>(s_mask_u32)[tid] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(s_mask_u32)[tid + 128] = make_uint4(0u, 0u, 0u, 0u);
                if (tid < 2) {
                    s_slice_mask[tid] = 0u;
                }
                __syncthreads();
                uint32_t sbit_lo = 0u;
                uint32_t sbit_hi = 0u;
                if (r < rows) {
                    if (sparse_w) {
                        for (int i = lane; i < group_budget; i += 32) {
                            const int grp_id = sel_w[i];
                            const int lg = grp_id - cur_win_base;
                            if (static_cast<unsigned>(lg) < 8192u) {
                                atomicOr(&s_mask_u32[lg >> 3], 1u << (((lg & 7) << 2) + warp));
                                const int sl = lg >> 7;
                                if (sl < 32) {
                                    sbit_lo |= 1u << sl;
                                } else {
                                    sbit_hi |= 1u << (sl - 32);
                                }
                            }
                        }
                    } else {
                        const int lim = min(8192, max(0, num_complete - cur_win_base));
                        for (int lg = lane; lg < lim; lg += 32) {
                            atomicOr(&s_mask_u32[lg >> 3], 1u << (((lg & 7) << 2) + warp));
                            const int sl = lg >> 7;
                            if (sl < 32) {
                                sbit_lo |= 1u << sl;
                            } else {
                                sbit_hi |= 1u << (sl - 32);
                            }
                        }
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sbit_lo |= __shfl_xor_sync(0xffffffffu, sbit_lo, off);
                    sbit_hi |= __shfl_xor_sync(0xffffffffu, sbit_hi, off);
                }
                if (lane == 0) {
                    if (sbit_lo != 0u) atomicOr(&s_slice_mask[0], sbit_lo);
                    if (sbit_hi != 0u) atomicOr(&s_slice_mask[1], sbit_hi);
                }
                __syncthreads();
                active_lo = s_slice_mask[0];
                active_hi = s_slice_mask[1];
                if ((active_lo | active_hi) == 0u) continue;
            }

            int slice;
            if (active_lo != 0u) {
                slice = __ffs(active_lo) - 1;
                active_lo &= active_lo - 1u;
            } else {
                slice = 32 + (__ffs(active_hi) - 1);
                active_hi &= active_hi - 1u;
            }

            const int rem = batch_cnt - batch_pos;
            if (batch_pos > 0) {
                const uint32_t keep_val = (tid < rem) ? s_batch[batch_pos + tid] : 0u;
                __syncthreads();
                if (tid < rem) s_batch[tid] = keep_val;
            }

            const uint32_t mw = s_mask_u32[slice * 16 + (tid >> 3)];
            const uint32_t m = (mw >> ((tid & 7) * 4)) & 0xfu;
            const uint32_t bm = __ballot_sync(0xffffffffu, m != 0u);
            if (lane == 0) {
                s_warp_cnt[warp] = __popc(bm);
            }
            __syncthreads();

            if (m != 0u) {
                int w_off = rem + __popc(bm & ((1u << lane) - 1u));
                if (warp > 0) w_off += s_warp_cnt[0];
                if (warp > 1) w_off += s_warp_cnt[1];
                if (warp > 2) w_off += s_warp_cnt[2];
                s_batch[w_off] =
                    (static_cast<uint32_t>(cur_win_base + slice * 128 + tid) << 8) | m;
            }
            batch_cnt = rem + s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
            batch_pos = 0;
            __syncthreads();
        }

        if (batch_pos < batch_cnt) {
            const int take_g = min(8, batch_cnt - batch_pos);
            if (tid < 32) {
                const int gi = tid >> 2;
                if (gi < take_g) {
                    const uint32_t pk = s_batch[batch_pos + gi];
                    s_kpos[tid] = static_cast<int>(pk >> 8) * 4 + (tid & 3);
                    s_kmask[tid] = static_cast<uint8_t>(pk & 0xffu);
                } else {
                    s_kpos[tid] = -1;
                    s_kmask[tid] = 0u;
                }
            }
            batch_pos += take_g;
            __syncthreads();
        } else if (!tail_done) {
            tail_done = true;
            if (tid == 0) {
                int nt = 0;
                for (int w = 0; w < 4; ++w) {
                    const int rw = r_base + w;
                    if (rw >= rows) continue;
                    const int pw = start_pos + rw;
                    const int ncw = (pw + 1) >> 2;
                    const int tc = (pw + 1) & 3;
                    const int tb = staged_sparse ? (num_unique * 4 + (ncw - min_complete) * 4)
                                                 : (ncw * 4);
                    for (int j = 0; j < tc; ++j) {
                        const int kp = tb + j;
                        int found = -1;
                        for (int u = 0; u < nt; ++u) {
                            if (s_kpos[u] == kp) {
                                found = u;
                                break;
                            }
                        }
                        if (found >= 0) {
                            s_kmask[found] |= static_cast<uint8_t>(1u << w);
                        } else {
                            s_kpos[nt] = kp;
                            s_kmask[nt] = static_cast<uint8_t>(1u << w);
                            ++nt;
                        }
                    }
                }
                for (int u = nt; u < 32; ++u) {
                    s_kpos[u] = -1;
                    s_kmask[u] = 0u;
                }
                s_tail_cnt = nt;
            }
            __syncthreads();
            if (s_tail_cnt == 0) break;
        } else {
            break;
        }

        if (tid < 32) {
            const int kp = s_kpos[tid];
            if (kp >= 0) {
                const uint4 ks_bf = *reinterpret_cast<const uint4*>(
                    k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 64) {
            const int kt = tid - 32;
            const int kp = s_kpos[kt];
            if (kp >= 0) {
                const uint4 vs_bf = *reinterpret_cast<const uint4*>(
                    v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int kv_kp = s_kpos[v_tok];
        const uint64_t kv_kh_idx =
            (kv_kp >= 0) ? (static_cast<uint64_t>(kv_kp) * num_kv_heads + kh) : 0ull;

        const bool v00 = (r < rows) && ((s_kmask[g] & my_bit) != 0);
        const bool v01 = (r < rows) && ((s_kmask[g + 8] & my_bit) != 0);
        const bool v10 = (r < rows) && ((s_kmask[16 + g] & my_bit) != 0);
        const bool v11 = (r < rows) && ((s_kmask[24 + g] & my_bit) != 0);
        const bool active0 = (__ballot_sync(0xffffffffu, v00 || v01) != 0u);
        const bool active1 = (__ballot_sync(0xffffffffu, v10 || v11) != 0u);
        const bool warp_active = active0 || active1;

        float s_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint64_t kv_base0 = kv_kh_idx * kHeadDim + v_grp_loc * 32;
        uint4 qk_cur0 = (kv_kp >= 0) ? *reinterpret_cast<const uint4*>(k_q_buf + kv_base0)
                                     : make_uint4(0u, 0u, 0u, 0u);
        uint4 qk_cur1 = (kv_kp >= 0) ? *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 16)
                                     : make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_pref0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_pref1 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_grp_loc * 32]);
            if (kv_kp >= 0) {
                const __half2 sc = __half2half2(s_ks[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur0.w >> 16, sc));
                dst_u4[2] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.y >> 16, sc));
                dst_u4[3] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk_cur1.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
                dst_u4[2] = z;
                dst_u4[3] = z;
            }
            __syncthreads();

            if (half_d == 0) {
                if (kv_kp >= 0) {
                    qk_cur0 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 128);
                    qk_cur1 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 144);
                }
            } else {
                if (kv_kp >= 0) {
                    qv_pref0 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0);
                    qv_pref1 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 16);
                }
            }

            const int ldm_k_row = lane & 15;
            const int ldm_k_col = (lane >> 4) * 8;
            if (active0 && active1) {
                uint32_t sh00 = 0u, sh01 = 0u, sh10 = 0u, sh11 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a0[4], a1[4];
                    ldmatrix_x4(a0, smem_addr(&s_kv_f16[ldm_k_row][sub_k * 16 + ldm_k_col]));
                    ldmatrix_x4(a1, smem_addr(&s_kv_f16[16 + ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], b0, b1);
                        mma_f16_m16n8k16_init_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], b0, b1);
                        mma_f16_m16n8k16_acc_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    }
                }
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh00));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh01));
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh10));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh11));
                s_acc0[0] += f00.x;
                s_acc0[1] += f00.y;
                s_acc0[2] += f01.x;
                s_acc0[3] += f01.y;
                s_acc1[0] += f10.x;
                s_acc1[1] += f10.y;
                s_acc1[2] += f11.x;
                s_acc1[3] += f11.y;
            } else if (active0) {
                uint32_t sh0 = 0u, sh1 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a0[4];
                    ldmatrix_x4(a0, smem_addr(&s_kv_f16[ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    }
                }
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                s_acc0[0] += f00.x;
                s_acc0[1] += f00.y;
                s_acc0[2] += f01.x;
                s_acc0[3] += f01.y;
            } else if (active1) {
                uint32_t sh0 = 0u, sh1 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, smem_addr(&s_kv_f16[16 + ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    }
                }
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                s_acc1[0] += f10.x;
                s_acc1[1] += f10.y;
                s_acc1[2] += f11.x;
                s_acc1[3] += f11.y;
            }
            __syncthreads();
        }

        uint32_t pb0_0 = 0u, pb1_0 = 0u, pb0_1 = 0u, pb1_1 = 0u;
        if (warp_active) {
            const float sc00 = v00 ? (s_acc0[0] * kLog2E) : -FLT_MAX;
            const float sc01 = v00 ? (s_acc0[1] * kLog2E) : -FLT_MAX;
            const float sc02 = v01 ? (s_acc0[2] * kLog2E) : -FLT_MAX;
            const float sc03 = v01 ? (s_acc0[3] * kLog2E) : -FLT_MAX;
            const float sc10 = v10 ? (s_acc1[0] * kLog2E) : -FLT_MAX;
            const float sc11 = v10 ? (s_acc1[1] * kLog2E) : -FLT_MAX;
            const float sc12 = v11 ? (s_acc1[2] * kLog2E) : -FLT_MAX;
            const float sc13 = v11 ? (s_acc1[3] * kLog2E) : -FLT_MAX;

            float m_tile0 = fmaxf(fmaxf(sc00, sc02), fmaxf(sc10, sc12));
            float m_tile1 = fmaxf(fmaxf(sc01, sc03), fmaxf(sc11, sc13));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

            const float m_new0 = fmaxf(m_h[0], m_tile0);
            const float m_new1 = fmaxf(m_h[1], m_tile1);
            const bool need_rescale = (m_new0 > m_h[0]) || (m_new1 > m_h[1]);
            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            if (__any_sync(0xffffffffu, need_rescale)) {
                alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
                alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    o_acc[dk][0] *= alpha0;
                    o_acc[dk][2] *= alpha0;
                    o_acc[dk][1] *= alpha1;
                    o_acc[dk][3] *= alpha1;
                }
            }

            const float p00 = v00 ? exp2f(sc00 - m_new0) : 0.0f;
            const float p01 = v00 ? exp2f(sc01 - m_new1) : 0.0f;
            const float p02 = v01 ? exp2f(sc02 - m_new0) : 0.0f;
            const float p03 = v01 ? exp2f(sc03 - m_new1) : 0.0f;
            const float p10 = v10 ? exp2f(sc10 - m_new0) : 0.0f;
            const float p11 = v10 ? exp2f(sc11 - m_new1) : 0.0f;
            const float p12 = v11 ? exp2f(sc12 - m_new0) : 0.0f;
            const float p13 = v11 ? exp2f(sc13 - m_new1) : 0.0f;

            float sum_p0 = (p00 + p02) + (p10 + p12);
            float sum_p1 = (p01 + p03) + (p11 + p13);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

            l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
            l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
            m_h[0] = m_new0;
            m_h[1] = m_new1;

            const __half2 q0_h = __floats2half2_rn(p00, p01);
            const __half2 q1_h = __floats2half2_rn(p02, p03);
            const __half2 q2_h = __floats2half2_rn(p10, p11);
            const __half2 q3_h = __floats2half2_rn(p12, p13);
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(&q0_h);
            const uint32_t q1 = *reinterpret_cast<const uint32_t*>(&q1_h);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(&q2_h);
            const uint32_t q3 = *reinterpret_cast<const uint32_t*>(&q3_h);
            const int src_a = (2 * t) * 4 + (g >> 1);
            const int src_b = src_a + 4;
            const uint32_t sel_p = (g & 1) ? 0x7632u : 0x5410u;
            pb0_0 = __byte_perm(__shfl_sync(0xffffffffu, q0, src_a),
                                __shfl_sync(0xffffffffu, q0, src_b), sel_p);
            pb1_0 = __byte_perm(__shfl_sync(0xffffffffu, q1, src_a),
                                __shfl_sync(0xffffffffu, q1, src_b), sel_p);
            pb0_1 = __byte_perm(__shfl_sync(0xffffffffu, q2, src_a),
                                __shfl_sync(0xffffffffu, q2, src_b), sel_p);
            pb1_1 = __byte_perm(__shfl_sync(0xffffffffu, q3, src_a),
                                __shfl_sync(0xffffffffu, q3, src_b), sel_p);
        }

#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_grp_loc * 32]);
            if (kv_kp >= 0) {
                const __half2 sc = __half2half2(s_vs[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref0.w >> 16, sc));
                dst_u4[2] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.y >> 16, sc));
                dst_u4[3] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv_pref1.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
                dst_u4[2] = z;
                dst_u4[3] = z;
            }
            __syncthreads();

            if (half_d == 0 && kv_kp >= 0) {
                qv_pref0 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 128);
                qv_pref1 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 144);
            }

            if (warp_active) {
                const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
                const int ldm_v_dim = ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int sub_d = 0; sub_d < 8; ++sub_d) {
                    const int dk = half_d * 8 + sub_d;
                    uint32_t oh0 = 0u, oh1 = 0u;
                    if (active0) {
                        uint32_t a0[4];
                        ldmatrix_x4_trans(
                            a0, smem_addr(&s_kv_f16[ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                        mma_f16_m16n8k16_init_sm89(oh0, oh1, a0[0], a0[1], a0[2], a0[3], pb0_0,
                                                   pb1_0);
                    }
                    if (active1) {
                        uint32_t a1[4];
                        ldmatrix_x4_trans(
                            a1, smem_addr(&s_kv_f16[16 + ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                        if (active0) {
                            mma_f16_m16n8k16_acc_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1,
                                                      pb1_1);
                        } else {
                            mma_f16_m16n8k16_init_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1,
                                                       pb1_1);
                        }
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                    o_acc[dk][0] += f0.x;
                    o_acc[dk][1] += f0.y;
                    o_acc[dk][2] += f1.x;
                    o_acc[dk][3] += f1.y;
                }
            }
            __syncthreads();
        }
    }

    if (r < rows) {
        const float inv_l0 = (l_h[0] > 0.0f) ? (1.0f / l_h[0]) : 0.0f;
        const float inv_l1 = (l_h[1] > 0.0f) ? (1.0f / l_h[1]) : 0.0f;
        const uint64_t row_base = static_cast<uint64_t>(r) * num_q_heads;
        const uint64_t h0_base = (row_base + (q_head_base + 2 * t)) * kHeadDim;
        const uint64_t h1_base = (row_base + (q_head_base + 2 * t + 1)) * kHeadDim;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int d0 = dk * 16 + g;
            const int d1 = d0 + 8;
            attn_out[h0_base + d0] = f32_to_bf16((o_acc[dk][0] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d0])));
            attn_out[h0_base + d1] = f32_to_bf16((o_acc[dk][2] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d1])));
            attn_out[h1_base + d0] = f32_to_bf16((o_acc[dk][1] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d0])));
            attn_out[h1_base + d1] = f32_to_bf16((o_acc[dk][3] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d1])));
        }
    }
}

// Multi-row Dense Causal FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 8` rows/CTA, `Bc = 32`
// keys/step, 8 warps = 256 threads):
// - All 8 warps cooperatively load K_fp8[32, 256] (8x less KV bandwidth) and dequantize V_bf16
//   in two 128-dim passes (8x less V bandwidth & 8x less dequant ALU).
// - Each warp owns 1 complete query row (8 Q heads) -> ZERO cross-warp merge epilogue.
// - Reverse block order (`r_block = gridDim.x - 1 - blockIdx.x`) schedules longest causal rows
//   first for optimal SM load balance.
// Requires `!sparse` for all rows in the chunk (`start_pos + rows <= group_budget * 4`).
// Grid: (ceil(rows / 8), num_kv_heads), Block: 256 (8 warps). Static SMEM: 33,792 B (2 CTAs/SM).
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_qsa_attention_fp8_dense_gqa8(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    __nv_bfloat16* __restrict__ attn_out, const int32_t* __restrict__ start_pos_ptr, int rows,
    int num_q_heads, int num_kv_heads) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    constexpr float kLog2E = 1.4426950408889634f;

    const int r_block = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 -> query row `r = r_block * 8 + warp`
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = r_block * 8;
    const int r = r_base + warp;
    const int q_head_base = kh * 8;

    const int start_pos = start_pos_ptr[0];
    const int pos = start_pos + r;
    const int cta_max_keys = min(start_pos + r_base + 8, start_pos + rows);

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    // Fast F16-acc FP16-MMA path (both sm_89 and sm_120a): 48,640 B static SMEM (< 48 KiB ->
    // 2 CTAs/SM), 2x peak MMA throughput (`m16n8k16.f16.f16.f16.f16`), native hardware
    // `cvt.rn.f16x2.e4m3x2` dequant, and merged K/V scale loads (-2 `__syncthreads()`/tile).
    __shared__ __align__(16) __half s_q_f16[8][8][264];
    __shared__ __align__(16) __half s_kv_f16[32][136];
    __shared__ __align__(16) __half s_ks[32][8];
    __shared__ __align__(16) __half s_vs[32][8];
    __shared__ __half s_p[8][8][40];

    if (r < rows) {
        const uint64_t q_group_base =
            (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
#pragma unroll
        for (int h_loc = 0; h_loc < 8; ++h_loc) {
            const uint4 qv =
                reinterpret_cast<const uint4*>(q + q_group_base + h_loc * kHeadDim)[lane];
            reinterpret_cast<uint4*>(s_q_f16[warp][h_loc])[lane] = make_uint4(
                bf16x2_to_f16x2_scaled_sm89(qv.x, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.y, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.z, 0.0625f),
                bf16x2_to_f16x2_scaled_sm89(qv.w, 0.0625f));
        }
    }

    const int v_tok = tid >> 3;
    const int v_chunk = tid & 7;
    const int v_grp_loc = v_chunk >> 1;
    const int v_h16 = v_chunk & 1;

    for (int base = 0; base < cta_max_keys; base += 32) {
        // Load BOTH K scales (tid 0..31) and V scales (tid 32..63) in a single barrier.
        if (tid < 32) {
            const int kp = base + tid;
            if (kp < cta_max_keys) {
                const uint4 ks_bf = *reinterpret_cast<const uint4*>(
                    k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(ks_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 64) {
            const int kt = tid - 32;
            const int kp = base + kt;
            if (kp < cta_max_keys) {
                const uint4 vs_bf = *reinterpret_cast<const uint4*>(
                    v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.x, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.y, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.z, 1.0f),
                    bf16x2_to_f16x2_scaled_sm89(vs_bf.w, 1.0f));
            } else {
                *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int kv_kp = base + v_tok;
        const uint64_t kv_kh_idx =
            (kv_kp < cta_max_keys) ? (static_cast<uint64_t>(kv_kp) * num_kv_heads + kh) : 0ull;

        float s_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_chunk * 16]);
            if (kv_kp < cta_max_keys) {
                const uint4 qk = *reinterpret_cast<const uint4*>(k_q_buf + kv_kh_idx * kHeadDim +
                                                                 grp * 32 + v_h16 * 16);
                const __half2 sc = __half2half2(s_ks[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qk.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qk.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncthreads();

            if (r < rows && base <= pos) {
                const int ldm_k_row = lane & 15;
                const int ldm_k_col = (lane >> 4) * 8;
                uint32_t sh0 = 0u, sh1 = 0u;
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a0[4];
                    ldmatrix_x4(a0, smem_addr(&s_kv_f16[ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], b0, b1);
                    }
                }
                {
                    const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                    s_acc0[0] += f00.x;
                    s_acc0[1] += f00.y;
                    s_acc0[2] += f01.x;
                    s_acc0[3] += f01.y;
                }
#pragma unroll
                for (int sub_k = 0; sub_k < 8; ++sub_k) {
                    const int k_off = half_d * 128 + sub_k * 16;
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 2 * t]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&s_q_f16[warp][g][k_off + 8 + 2 * t]);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, smem_addr(&s_kv_f16[16 + ldm_k_row][sub_k * 16 + ldm_k_col]));
                    if (sub_k == 0) {
                        mma_f16_m16n8k16_init_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    } else {
                        mma_f16_m16n8k16_acc_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], b0, b1);
                    }
                }
                {
                    const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
                    const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
                    s_acc1[0] += f10.x;
                    s_acc1[1] += f10.y;
                    s_acc1[2] += f11.x;
                    s_acc1[3] += f11.y;
                }
            }
            __syncthreads();
        }

        uint32_t pb0_0 = 0u, pb1_0 = 0u, pb0_1 = 0u, pb1_1 = 0u;
        if (r < rows && base <= pos) {
            const bool v00 = (base + g) <= pos;
            const bool v01 = (base + g + 8) <= pos;
            const bool v10 = (base + 16 + g) <= pos;
            const bool v11 = (base + 24 + g) <= pos;
            const float sc00 = v00 ? (s_acc0[0] * kLog2E) : -FLT_MAX;
            const float sc01 = v00 ? (s_acc0[1] * kLog2E) : -FLT_MAX;
            const float sc02 = v01 ? (s_acc0[2] * kLog2E) : -FLT_MAX;
            const float sc03 = v01 ? (s_acc0[3] * kLog2E) : -FLT_MAX;
            const float sc10 = v10 ? (s_acc1[0] * kLog2E) : -FLT_MAX;
            const float sc11 = v10 ? (s_acc1[1] * kLog2E) : -FLT_MAX;
            const float sc12 = v11 ? (s_acc1[2] * kLog2E) : -FLT_MAX;
            const float sc13 = v11 ? (s_acc1[3] * kLog2E) : -FLT_MAX;

            float m_tile0 = fmaxf(fmaxf(sc00, sc02), fmaxf(sc10, sc12));
            float m_tile1 = fmaxf(fmaxf(sc01, sc03), fmaxf(sc11, sc13));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

            const float m_new0 = fmaxf(m_h[0], m_tile0);
            const float m_new1 = fmaxf(m_h[1], m_tile1);
            const bool need_rescale = (m_new0 > m_h[0]) || (m_new1 > m_h[1]);
            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            if (__any_sync(0xffffffffu, need_rescale)) {
                alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
                alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    o_acc[dk][0] *= alpha0;
                    o_acc[dk][2] *= alpha0;
                    o_acc[dk][1] *= alpha1;
                    o_acc[dk][3] *= alpha1;
                }
            }

            const float p00 = v00 ? exp2f(sc00 - m_new0) : 0.0f;
            const float p01 = v00 ? exp2f(sc01 - m_new1) : 0.0f;
            const float p02 = v01 ? exp2f(sc02 - m_new0) : 0.0f;
            const float p03 = v01 ? exp2f(sc03 - m_new1) : 0.0f;
            const float p10 = v10 ? exp2f(sc10 - m_new0) : 0.0f;
            const float p11 = v10 ? exp2f(sc11 - m_new1) : 0.0f;
            const float p12 = v11 ? exp2f(sc12 - m_new0) : 0.0f;
            const float p13 = v11 ? exp2f(sc13 - m_new1) : 0.0f;

            float sum_p0 = (p00 + p02) + (p10 + p12);
            float sum_p1 = (p01 + p03) + (p11 + p13);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

            l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
            l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
            m_h[0] = m_new0;
            m_h[1] = m_new1;

            s_p[warp][2 * t][g] = __float2half_rn(p00);
            s_p[warp][2 * t + 1][g] = __float2half_rn(p01);
            s_p[warp][2 * t][g + 8] = __float2half_rn(p02);
            s_p[warp][2 * t + 1][g + 8] = __float2half_rn(p03);
            s_p[warp][2 * t][16 + g] = __float2half_rn(p10);
            s_p[warp][2 * t + 1][16 + g] = __float2half_rn(p11);
            s_p[warp][2 * t][24 + g] = __float2half_rn(p12);
            s_p[warp][2 * t + 1][24 + g] = __float2half_rn(p13);
            __syncwarp();
            pb0_0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][2 * t]);
            pb1_0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][2 * t + 8]);
            pb0_1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][16 + 2 * t]);
            pb1_1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][g][16 + 2 * t + 8]);
        }

#pragma unroll
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int grp = half_d * 4 + v_grp_loc;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&s_kv_f16[v_tok][v_chunk * 16]);
            if (kv_kp < cta_max_keys) {
                const uint4 qv = *reinterpret_cast<const uint4*>(v_q_buf + kv_kh_idx * kHeadDim +
                                                                 grp * 32 + v_h16 * 16);
                const __half2 sc = __half2half2(s_vs[v_tok][grp]);
                dst_u4[0] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.y >> 16, sc));
                dst_u4[1] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(qv.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(qv.w >> 16, sc));
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[0] = z;
                dst_u4[1] = z;
            }
            __syncthreads();

            if (r < rows && base <= pos) {
                const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
                const int ldm_v_dim = ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int sub_d = 0; sub_d < 8; ++sub_d) {
                    const int dk = half_d * 8 + sub_d;
                    uint32_t a0[4];
                    ldmatrix_x4_trans(a0,
                                      smem_addr(&s_kv_f16[ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                    uint32_t oh0, oh1;
                    mma_f16_m16n8k16_init_sm89(oh0, oh1, a0[0], a0[1], a0[2], a0[3], pb0_0, pb1_0);
                    uint32_t a1[4];
                    ldmatrix_x4_trans(
                        a1, smem_addr(&s_kv_f16[16 + ldm_v_tok][sub_d * 16 + ldm_v_dim]));
                    mma_f16_m16n8k16_acc_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1, pb1_1);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                    o_acc[dk][0] += f0.x;
                    o_acc[dk][1] += f0.y;
                    o_acc[dk][2] += f1.x;
                    o_acc[dk][3] += f1.y;
                }
            }
            __syncthreads();
        }
    }

    // 5. Direct per-warp epilogue: normalize + `* sigmoid(gate)` + store (ZERO cross-warp merge!).
    if (r < rows) {
        const float inv_l0 = (l_h[0] > 0.0f) ? (1.0f / l_h[0]) : 0.0f;
        const float inv_l1 = (l_h[1] > 0.0f) ? (1.0f / l_h[1]) : 0.0f;
        const uint64_t row_base = static_cast<uint64_t>(r) * num_q_heads;
        const uint64_t h0_base = (row_base + (q_head_base + 2 * t)) * kHeadDim;
        const uint64_t h1_base = (row_base + (q_head_base + 2 * t + 1)) * kHeadDim;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int d0 = dk * 16 + g;
            const int d1 = d0 + 8;
            attn_out[h0_base + d0] = f32_to_bf16((o_acc[dk][0] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d0])));
            attn_out[h0_base + d1] = f32_to_bf16((o_acc[dk][2] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d1])));
            attn_out[h1_base + d0] = f32_to_bf16((o_acc[dk][1] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d0])));
            attn_out[h1_base + d1] = f32_to_bf16((o_acc[dk][3] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d1])));
        }
    }
    pdl_trigger();
}

// Split-KV Tensor Core (`mma.sync.aligned.m16n8k16`) GQA-8 FP8 QSA attention for small batches
// (`rows = 1..8`, decode & speculative verify). Splits the key dimension across `kSplits = 32`
// CTAs per `(row, kv_head)` (64 CTAs for B=1, 512 CTAs for W=8), sharing each FP8 KV load across
// all 8 Q heads (8x less KV bandwidth than per-head scalar attention) with identical split math
// for `rows = 1` and `rows = 2..8` (100% bit-exact row invariance).
namespace {

template <bool kNvfp4 = false, bool kDirect = false>
__device__ __forceinline__ void qsa_attention_fp8_split_gqa8_body(
    const __nv_bfloat16* q, const uint8_t* k_q_buf,
    const __nv_bfloat16* k_s_buf, const uint8_t* v_q_buf,
    const __nv_bfloat16* v_s_buf, const int32_t* sel,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const __nv_bfloat16* gate, __nv_bfloat16* __restrict__ attn_out, int r,
    int kh, int split, int pos, bool sparse, int tail_stage_base, int num_q_heads,
    int num_kv_heads, int group_budget, int leaf_self_idx = -1, int leaf_self_slot = -1,
    int num_splits = 64) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    const int kSplits = kDirect ? 1 : num_splits;
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)
    const int tid = static_cast<int>(threadIdx.x);
    const int q_head_base = kh * 8;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);

    if constexpr (!kDirect) {
        if (split * 32 >= total_keys) {
            if (tid < 8) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + tid)) * kSplits + split;
                part_m[ml_off] = -FLT_MAX;
                part_l[ml_off] = 0.0f;
            }
            return;
        }
    }

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    __shared__ union {
        struct {
            uint32_t s_q[8][132];
            __nv_bfloat16 s_p[2][8][24];
            __align__(16) __nv_bfloat16 s_kv[2][2][16][40];
            int32_t s_kpos[2][16];
        } main;
        // 8 heads x 260 floats (16B aligned for float4, 260 % 32 == 4 -> bank-conflict-free).
        __align__(16) float merge_o[8][260];
    } smem;
    __shared__ float s_merge_m[2][8];
    __shared__ float s_merge_l[2][8];
    __shared__ float s_l_all[8];

    const uint64_t q_group_base = (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + q_group_base);
#pragma unroll
    for (int i = tid; i < 8 * 32; i += 64) {
        reinterpret_cast<uint4*>(&smem.main.s_q[i >> 5][(i & 31) * 4])[0] = q_u4[i];
    }
    __syncthreads();

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int kv_tok = lane >> 1;
    const int kv_half = lane & 1;
    const int ldm_k_row = lane & 15;
    const int ldm_k_col = (lane >> 4) * 8;
    const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_v_dim = ((lane >> 3) & 1) * 8;

    auto scale_pair_lifted = [&](const uint4& s_all, int grp) -> uint32_t {
        const uint32_t word = (grp < 2) ? s_all.x : (grp < 4) ? s_all.y : (grp < 6) ? s_all.z : s_all.w;
        const uint32_t su = (grp & 1) ? (word >> 16) : (word & 0xffffu);
        return bf16x2_mul(su | (su << 16), 0x77807780u);
    };
    auto dequant_store_prefetched = [&](int buf, const uint4& qv, uint32_t sp_lifted, int tv) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(&smem.main.s_kv[warp][buf][kv_tok][kv_half * 16]);
        if (tv >= 0) {
            uint4 d0, d1;
            d0.x = e4m3x2_to_bf16x2_scaled(qv.x & 0xffffu, sp_lifted);
            d0.y = e4m3x2_to_bf16x2_scaled(qv.x >> 16, sp_lifted);
            d0.z = e4m3x2_to_bf16x2_scaled(qv.y & 0xffffu, sp_lifted);
            d0.w = e4m3x2_to_bf16x2_scaled(qv.y >> 16, sp_lifted);
            d1.x = e4m3x2_to_bf16x2_scaled(qv.z & 0xffffu, sp_lifted);
            d1.y = e4m3x2_to_bf16x2_scaled(qv.z >> 16, sp_lifted);
            d1.z = e4m3x2_to_bf16x2_scaled(qv.w & 0xffffu, sp_lifted);
            d1.w = e4m3x2_to_bf16x2_scaled(qv.w >> 16, sp_lifted);
            dst_u4[0] = d0;
            dst_u4[1] = d1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[0] = z;
            dst_u4[1] = z;
        }
    };

    for (int base = split * 32 + warp * 16; base < total_keys; base += kSplits * 32) {
        if (lane < 16) {
            const int idx = base + lane;
            int kp = -1;
            if (idx < total_keys) {
                if (!sparse) {
                    kp = (idx == leaf_self_idx) ? leaf_self_slot : idx;
                } else if (idx < group_budget * 4) {
                    kp = sel[idx >> 2] * 4 + (idx & 3);
                } else {
                    kp = tail_stage_base + (idx - group_budget * 4);
                }
            }
            smem.main.s_kpos[warp][lane] = kp;
        }
        __syncwarp();

        const int tv = smem.main.s_kpos[warp][kv_tok];
        const uint64_t kv_head =
            tv >= 0 ? (static_cast<uint64_t>(tv) * num_kv_heads + kh) : 0ull;
        constexpr int kHeadBytes = kNvfp4 ? (kHeadDim / 2) : kHeadDim;
        constexpr int kGrpBytes = kNvfp4 ? 16 : 32;
        constexpr int kHalfBytes = kNvfp4 ? 8 : 16;
        const uint8_t* kq_ptr = k_q_buf + kv_head * kHeadBytes;
        const __nv_bfloat16* ks_ptr = k_s_buf + kv_head * 8;
        const uint8_t* vq_ptr = v_q_buf + kv_head * kHeadBytes;
        const __nv_bfloat16* vs_ptr = v_s_buf + kv_head * 8;

        auto load_q_chunk = [&](const uint8_t* ptr) -> uint4 {
            if constexpr (kNvfp4) {
                return e2m1x16_to_e4m3x16(load_kv_u2_evict(ptr, pol));
            } else {
                return load_kv_u4_evict_256b(ptr, pol);
            }
        };

        const uint4 ks_all =
            (tv >= 0) ? load_kv_u4_evict(ks_ptr, pol) : make_uint4(0u, 0u, 0u, 0u);
        uint4 cur_q = (tv >= 0) ? load_q_chunk(kq_ptr + kv_half * kHalfBytes)
                                : make_uint4(0u, 0u, 0u, 0u);
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = load_q_chunk(kq_ptr + (grp + 1) * kGrpBytes + kv_half * kHalfBytes);
            }
            dequant_store_prefetched(buf, cur_q, scale_pair_lifted(ks_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&smem.main.s_kv[warp][buf][ldm_k_row][sub * 16 + ldm_k_col]));
                const uint32_t b0 = smem.main.s_q[g][kk * 8 + t];
                const uint32_t b1 = smem.main.s_q[g][kk * 8 + t + 4];
                mma_bf16_m16n8k16(s_acc, a[0], a[1], a[2], a[3], b0, b1);
            }
            cur_q = nxt_q;
        }

        // Preload V scales + first V chunk before softmax so HBM latency overlaps softmax math.
        const uint4 vs_all =
            (tv >= 0) ? load_kv_u4_evict(vs_ptr, pol) : make_uint4(0u, 0u, 0u, 0u);
        cur_q = (tv >= 0) ? load_q_chunk(vq_ptr + kv_half * kHalfBytes)
                          : make_uint4(0u, 0u, 0u, 0u);

        const int tok0 = smem.main.s_kpos[warp][g];
        const int tok1 = smem.main.s_kpos[warp][g + 8];
        const float sc0 = tok0 >= 0 ? (s_acc[0] * kScaleLog2E) : -FLT_MAX;
        const float sc1 = tok0 >= 0 ? (s_acc[1] * kScaleLog2E) : -FLT_MAX;
        const float sc2 = tok1 >= 0 ? (s_acc[2] * kScaleLog2E) : -FLT_MAX;
        const float sc3 = tok1 >= 0 ? (s_acc[3] * kScaleLog2E) : -FLT_MAX;

        float m_tile0 = fmaxf(sc0, sc2);
        float m_tile1 = fmaxf(sc1, sc3);
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

        const float m_new0 = fmaxf(m_h[0], m_tile0);
        const float m_new1 = fmaxf(m_h[1], m_tile1);
        const float alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
        const float alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            o_acc[dk][0] *= alpha0;
            o_acc[dk][2] *= alpha0;
            o_acc[dk][1] *= alpha1;
            o_acc[dk][3] *= alpha1;
        }

        const float p0 = tok0 >= 0 ? exp2f(sc0 - m_new0) : 0.0f;
        const float p1 = tok0 >= 0 ? exp2f(sc1 - m_new1) : 0.0f;
        const float p2 = tok1 >= 0 ? exp2f(sc2 - m_new0) : 0.0f;
        const float p3 = tok1 >= 0 ? exp2f(sc3 - m_new1) : 0.0f;

        float sum_p0 = p0 + p2;
        float sum_p1 = p1 + p3;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

        l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
        l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
        m_h[0] = m_new0;
        m_h[1] = m_new1;

        smem.main.s_p[warp][2 * t][g] = f32_to_bf16(p0);
        smem.main.s_p[warp][2 * t + 1][g] = f32_to_bf16(p1);
        smem.main.s_p[warp][2 * t][g + 8] = f32_to_bf16(p2);
        smem.main.s_p[warp][2 * t + 1][g + 8] = f32_to_bf16(p3);
        __syncwarp();
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t + 8]);

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = load_q_chunk(vq_ptr + (grp + 1) * kGrpBytes + kv_half * kHalfBytes);
            }
            dequant_store_prefetched(buf, cur_q, scale_pair_lifted(vs_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a, smem_addr(&smem.main.s_kv[warp][buf][ldm_v_tok][sub * 16 + ldm_v_dim]));
                mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], pb0, pb1);
            }
            cur_q = nxt_q;
        }
    }

    // 3-barrier unioned-SMEM merge + coalesced writeback across all 8 heads (was 16 barriers).
    if (g == 0) {
        s_merge_m[warp][2 * t] = m_h[0];
        s_merge_m[warp][2 * t + 1] = m_h[1];
        s_merge_l[warp][2 * t] = l_h[0];
        s_merge_l[warp][2 * t + 1] = l_h[1];
    }
    __syncthreads();

    if (warp == 0) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            smem.merge_o[h0][dk * 16 + g] = o_acc[dk][0];
            smem.merge_o[h0][dk * 16 + g + 8] = o_acc[dk][2];
            smem.merge_o[h1][dk * 16 + g] = o_acc[dk][1];
            smem.merge_o[h1][dk * 16 + g + 8] = o_acc[dk][3];
        }
    }
    __syncthreads();

    if (warp == 1) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
        const float l0_0 = s_merge_l[0][h0], l1_0 = s_merge_l[1][h0];
        const float l0_1 = s_merge_l[0][h1], l1_1 = s_merge_l[1][h1];
        float m_all0 = -FLT_MAX;
        if (l0_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[0][h0]);
        if (l1_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[1][h0]);
        const float w0_0 = (l0_0 > 0.0f) ? exp2f(s_merge_m[0][h0] - m_all0) : 0.0f;
        const float w1_0 = (l1_0 > 0.0f) ? exp2f(s_merge_m[1][h0] - m_all0) : 0.0f;
        const float l_all0 = fmaf(l0_0, w0_0, l1_0 * w1_0);

        float m_all1 = -FLT_MAX;
        if (l0_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[0][h1]);
        if (l1_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[1][h1]);
        const float w0_1 = (l0_1 > 0.0f) ? exp2f(s_merge_m[0][h1] - m_all1) : 0.0f;
        const float w1_1 = (l1_1 > 0.0f) ? exp2f(s_merge_m[1][h1] - m_all1) : 0.0f;
        const float l_all1 = fmaf(l0_1, w0_1, l1_1 * w1_1);

        if (g == 0) {
            if constexpr (!kDirect) {
                const uint64_t ml0 =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h0)) * kSplits + split;
                const uint64_t ml1 = ml0 + kSplits;
                part_m[ml0] = m_all0;
                part_l[ml0] = l_all0;
                part_m[ml1] = m_all1;
                part_l[ml1] = l_all1;
            }
            s_l_all[h0] = l_all0;
            s_l_all[h1] = l_all1;
        }
        if (l1_0 > 0.0f || l1_1 > 0.0f) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int d0 = dk * 16 + g;
                const int d8 = d0 + 8;
                smem.merge_o[h0][d0] = fmaf(smem.merge_o[h0][d0], w0_0, o_acc[dk][0] * w1_0);
                smem.merge_o[h0][d8] = fmaf(smem.merge_o[h0][d8], w0_0, o_acc[dk][2] * w1_0);
                smem.merge_o[h1][d0] = fmaf(smem.merge_o[h1][d0], w0_1, o_acc[dk][1] * w1_1);
                smem.merge_o[h1][d8] = fmaf(smem.merge_o[h1][d8], w0_1, o_acc[dk][3] * w1_1);
            }
        }
    }
    __syncthreads();

    if constexpr (kDirect) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float l_all = s_l_all[h];
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float4 o4 = reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            const uint64_t q_off =
                (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kHeadDim + tid * 4;
            const uint2 g_raw = *reinterpret_cast<const uint2*>(gate + q_off);
            const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g_raw);
            __nv_bfloat16 out4[4];
            out4[0] = f32_to_bf16((o4.x * inv_l) * sigmoidf_fast(bf16_to_f32(gp[0])));
            out4[1] = f32_to_bf16((o4.y * inv_l) * sigmoidf_fast(bf16_to_f32(gp[1])));
            out4[2] = f32_to_bf16((o4.z * inv_l) * sigmoidf_fast(bf16_to_f32(gp[2])));
            out4[3] = f32_to_bf16((o4.w * inv_l) * sigmoidf_fast(bf16_to_f32(gp[3])));
            *reinterpret_cast<uint2*>(attn_out + q_off) = *reinterpret_cast<const uint2*>(out4);
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (s_l_all[h] > 0.0f) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kSplits + split;
                reinterpret_cast<float4*>(part_o + ml_off * kHeadDim)[tid] =
                    reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            }
        }
    }
}

// PCIe-coalesced batched Host-KV GQA-8 attention body for NVFP4 (`kNvfp4=true`: 128B aligned
// 8-lane `uint4` bursts with V preloaded across K-MMA + Softmax, 12.0 KiB SMEM -> 8 CTAs/SM)
// and FP8 (`kNvfp4=false`: 256B aligned 16-lane `uint4` bursts, 16.0 KiB SMEM -> 6 CTAs/SM).
// Eliminates uncoalesced 16B/32B scattered PCIe reads and `L2::256B`/`L1::no_allocate` sysmem
// sector amplification. Supports both split-KV (`kDirect=false`) and direct single-split writeback
// (`kDirect=true`, zero `part_o` traffic and zero `reduce_n` launch).
template <bool kNvfp4, bool kDirect>
__device__ __forceinline__ void qsa_attention_host_gqa8_body(
    const __nv_bfloat16* q, const uint8_t* k_q_buf,
    const __nv_bfloat16* k_s_buf, const uint8_t* v_q_buf,
    const __nv_bfloat16* v_s_buf, const int32_t* sel,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const __nv_bfloat16* gate, __nv_bfloat16* __restrict__ attn_out, int r,
    int kh, int split, int pos, bool sparse, int tail_stage_base, int num_q_heads,
    int num_kv_heads, int group_budget, int num_splits) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    constexpr int kRawCols = kNvfp4 ? 8 : 16;  // uint4s per token head (128B NVFP4, 256B FP8)
    const int kSplits = kDirect ? 1 : num_splits;
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)
    const int tid = static_cast<int>(threadIdx.x);
    const int q_head_base = kh * 8;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);

    if constexpr (!kDirect) {
        if (split * 32 >= total_keys) {
            if (tid < 8) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + tid)) * kSplits + split;
                part_m[ml_off] = -FLT_MAX;
                part_l[ml_off] = 0.0f;
            }
            return;
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    __shared__ union {
        struct {
            uint32_t s_q[8][132];
            __nv_bfloat16 s_p[2][8][24];
            __align__(16) __nv_bfloat16 s_kv[2][16][40];
            __align__(16) uint4 s_raw[2][16][kRawCols];
            __align__(16) uint4 s_sc[2][16];
            int32_t s_kpos[2][16];
        } main;
        __align__(16) float merge_o[8][260];
    } smem;
    __shared__ float s_merge_m[2][8];
    __shared__ float s_merge_l[2][8];
    __shared__ float s_l_all[8];

    const uint64_t q_group_base = (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + q_group_base);
#pragma unroll
    for (int i = tid; i < 8 * 32; i += 64) {
        reinterpret_cast<uint4*>(&smem.main.s_q[i >> 5][(i & 31) * 4])[0] = q_u4[i];
    }
    __syncthreads();

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int kv_tok = lane >> 1;
    const int kv_half = lane & 1;
    const int ldm_k_row = lane & 15;
    const int ldm_k_col = (lane >> 4) * 8;
    const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_v_dim = ((lane >> 3) & 1) * 8;

    auto scale_pair_lifted = [&](const uint4& s_all, int grp) -> uint32_t {
        const uint32_t word = (grp < 2) ? s_all.x : (grp < 4) ? s_all.y : (grp < 6) ? s_all.z : s_all.w;
        const uint32_t su = (grp & 1) ? (word >> 16) : (word & 0xffffu);
        return bf16x2_mul(su | (su << 16), 0x77807780u);
    };
    auto dequant_store_smem = [&](const uint4& qv, uint32_t sp_lifted, int tv) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(&smem.main.s_kv[warp][kv_tok][kv_half * 16]);
        if (tv >= 0) {
            uint4 d0, d1;
            d0.x = e4m3x2_to_bf16x2_scaled(qv.x & 0xffffu, sp_lifted);
            d0.y = e4m3x2_to_bf16x2_scaled(qv.x >> 16, sp_lifted);
            d0.z = e4m3x2_to_bf16x2_scaled(qv.y & 0xffffu, sp_lifted);
            d0.w = e4m3x2_to_bf16x2_scaled(qv.y >> 16, sp_lifted);
            d1.x = e4m3x2_to_bf16x2_scaled(qv.z & 0xffffu, sp_lifted);
            d1.y = e4m3x2_to_bf16x2_scaled(qv.z >> 16, sp_lifted);
            d1.z = e4m3x2_to_bf16x2_scaled(qv.w & 0xffffu, sp_lifted);
            d1.w = e4m3x2_to_bf16x2_scaled(qv.w >> 16, sp_lifted);
            dst_u4[0] = d0;
            dst_u4[1] = d1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[0] = z;
            dst_u4[1] = z;
        }
    };
    auto unpack_raw_grp = [&](int grp) -> uint4 {
        if constexpr (kNvfp4) {
            const uint4 raw = smem.main.s_raw[warp][kv_tok][grp ^ (kv_tok & 7)];
            const uint2 half_w = (kv_half == 0) ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
            return e2m1x16_to_e4m3x16(half_w);
        } else {
            return smem.main.s_raw[warp][kv_tok][(grp * 2 + kv_half) ^ (kv_tok & 7)];
        }
    };

    const int base_start = split * 32 + warp * 16;
    const int base_step = kSplits * 32;
    auto fill_kpos = [&](int base_pos) {
        if (lane < 16) {
            const int idx = base_pos + lane;
            int kp = -1;
            if (idx < total_keys) {
                if (!sparse) {
                    kp = idx;
                } else if (idx < group_budget * 4) {
                    kp = sel[idx >> 2] * 4 + (idx & 3);
                } else {
                    kp = tail_stage_base + (idx - group_budget * 4);
                }
            }
            smem.main.s_kpos[warp][lane] = kp;
        }
        __syncwarp();
    };

    uint4 pf_raw[kNvfp4 ? 4 : 1];
    uint4 pf_sc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kNvfp4) {
        if (base_start < total_keys) {
            fill_kpos(base_start);
            const int t_in_4 = lane >> 3;  // 0..3
            const int c_u4 = lane & 7;     // 0..7 (8 lanes x 16B = 128B aligned burst)
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                const int kp = smem.main.s_kpos[warp][tok];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_raw[t4] = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 128)[c_u4];
                } else {
                    pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                }
            }
        }
    }

    for (int base = base_start; base < total_keys; base += base_step) {
        // Store prefetched K (NVFP4) or load K coalesced (FP8), then issue V preload.
        if constexpr (kNvfp4) {
            const int t_in_4 = lane >> 3;
            const int c_u4 = lane & 7;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = pf_raw[t4];
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
            // Issue all 4 coalesced 128B V loads + V scales immediately so V's PCIe roundtrip
            // overlaps all 8 K-MMAs and online softmax!
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                const int kp = smem.main.s_kpos[warp][tok];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_raw[t4] = reinterpret_cast<const uint4*>(v_q_buf + kv_head * 128)[c_u4];
                } else {
                    pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            pf_sc = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(v_s_buf + kv_head * 8);
                }
            }
        } else {
            fill_kpos(base);
            const int t_in_2 = lane >> 4;  // 0..1
            const int c_u4 = lane & 15;    // 0..15 (16 lanes x 16B = 256B aligned burst)
            uint4 ks_reg = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    ks_reg = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                }
            }
#pragma unroll
            for (int t2 = 0; t2 < 8; ++t2) {
                const int tok = t2 * 2 + t_in_2;
                const int kp = smem.main.s_kpos[warp][tok];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    v = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 256)[c_u4];
                }
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = v;
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = ks_reg;
            }
        }
        __syncwarp();

        const int tv = smem.main.s_kpos[warp][kv_tok];
        const uint4 ks_all = smem.main.s_sc[warp][kv_tok];
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const uint4 qv = (tv >= 0) ? unpack_raw_grp(grp) : make_uint4(0u, 0u, 0u, 0u);
            dequant_store_smem(qv, scale_pair_lifted(ks_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&smem.main.s_kv[warp][ldm_k_row][sub * 16 + ldm_k_col]));
                const uint32_t b0 = smem.main.s_q[g][kk * 8 + t];
                const uint32_t b1 = smem.main.s_q[g][kk * 8 + t + 4];
                mma_bf16_m16n8k16(s_acc, a[0], a[1], a[2], a[3], b0, b1);
            }
        }

        if constexpr (!kNvfp4) {
            // `s_raw` and `s_sc` are dead after K-MMA; load V coalesced 256B bursts before softmax.
            const int t_in_2 = lane >> 4;
            const int c_u4 = lane & 15;
            pf_sc = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(v_s_buf + kv_head * 8);
                }
            }
#pragma unroll
            for (int t2 = 0; t2 < 8; ++t2) {
                const int tok = t2 * 2 + t_in_2;
                const int kp = smem.main.s_kpos[warp][tok];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    v = reinterpret_cast<const uint4*>(v_q_buf + kv_head * 256)[c_u4];
                }
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = v;
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
        }

        const int tok0 = smem.main.s_kpos[warp][g];
        const int tok1 = smem.main.s_kpos[warp][g + 8];
        const float sc0 = tok0 >= 0 ? (s_acc[0] * kScaleLog2E) : -FLT_MAX;
        const float sc1 = tok0 >= 0 ? (s_acc[1] * kScaleLog2E) : -FLT_MAX;
        const float sc2 = tok1 >= 0 ? (s_acc[2] * kScaleLog2E) : -FLT_MAX;
        const float sc3 = tok1 >= 0 ? (s_acc[3] * kScaleLog2E) : -FLT_MAX;

        float m_tile0 = fmaxf(sc0, sc2);
        float m_tile1 = fmaxf(sc1, sc3);
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

        const float m_new0 = fmaxf(m_h[0], m_tile0);
        const float m_new1 = fmaxf(m_h[1], m_tile1);
        const float alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
        const float alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            o_acc[dk][0] *= alpha0;
            o_acc[dk][2] *= alpha0;
            o_acc[dk][1] *= alpha1;
            o_acc[dk][3] *= alpha1;
        }

        const float p0 = tok0 >= 0 ? exp2f(sc0 - m_new0) : 0.0f;
        const float p1 = tok0 >= 0 ? exp2f(sc1 - m_new1) : 0.0f;
        const float p2 = tok1 >= 0 ? exp2f(sc2 - m_new0) : 0.0f;
        const float p3 = tok1 >= 0 ? exp2f(sc3 - m_new1) : 0.0f;

        float sum_p0 = p0 + p2;
        float sum_p1 = p1 + p3;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

        l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
        l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
        m_h[0] = m_new0;
        m_h[1] = m_new1;

        smem.main.s_p[warp][2 * t][g] = f32_to_bf16(p0);
        smem.main.s_p[warp][2 * t + 1][g] = f32_to_bf16(p1);
        smem.main.s_p[warp][2 * t][g + 8] = f32_to_bf16(p2);
        smem.main.s_p[warp][2 * t + 1][g + 8] = f32_to_bf16(p3);
        if constexpr (kNvfp4) {
            const int t_in_4 = lane >> 3;
            const int c_u4 = lane & 7;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = pf_raw[t4];
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
            // Software-pipeline NEXT tile's K across current tile's 8 V-MMAs!
            const int next_base = base + base_step;
            if (next_base < total_keys) {
                fill_kpos(next_base);
#pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    const int tok = t4 * 4 + t_in_4;
                    const int kp = smem.main.s_kpos[warp][tok];
                    if (kp >= 0) {
                        const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                        pf_raw[t4] = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 128)[c_u4];
                    } else {
                        pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                pf_sc = make_uint4(0u, 0u, 0u, 0u);
                if (lane < 16) {
                    const int kp = smem.main.s_kpos[warp][lane];
                    if (kp >= 0) {
                        const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                        pf_sc = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                    }
                }
            }
        }
        __syncwarp();
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t + 8]);
        const uint4 vs_all = smem.main.s_sc[warp][kv_tok];

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const uint4 qv = (tv >= 0) ? unpack_raw_grp(grp) : make_uint4(0u, 0u, 0u, 0u);
            dequant_store_smem(qv, scale_pair_lifted(vs_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a, smem_addr(&smem.main.s_kv[warp][ldm_v_tok][sub * 16 + ldm_v_dim]));
                mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], pb0, pb1);
            }
        }
    }

    if (g == 0) {
        s_merge_m[warp][2 * t] = m_h[0];
        s_merge_m[warp][2 * t + 1] = m_h[1];
        s_merge_l[warp][2 * t] = l_h[0];
        s_merge_l[warp][2 * t + 1] = l_h[1];
    }
    __syncthreads();

    if (warp == 0) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            smem.merge_o[h0][dk * 16 + g] = o_acc[dk][0];
            smem.merge_o[h0][dk * 16 + g + 8] = o_acc[dk][2];
            smem.merge_o[h1][dk * 16 + g] = o_acc[dk][1];
            smem.merge_o[h1][dk * 16 + g + 8] = o_acc[dk][3];
        }
    }
    __syncthreads();

    if (warp == 1) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
        const float l0_0 = s_merge_l[0][h0], l1_0 = s_merge_l[1][h0];
        const float l0_1 = s_merge_l[0][h1], l1_1 = s_merge_l[1][h1];
        float m_all0 = -FLT_MAX;
        if (l0_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[0][h0]);
        if (l1_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[1][h0]);
        const float w0_0 = (l0_0 > 0.0f) ? exp2f(s_merge_m[0][h0] - m_all0) : 0.0f;
        const float w1_0 = (l1_0 > 0.0f) ? exp2f(s_merge_m[1][h0] - m_all0) : 0.0f;
        const float l_all0 = fmaf(l0_0, w0_0, l1_0 * w1_0);

        float m_all1 = -FLT_MAX;
        if (l0_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[0][h1]);
        if (l1_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[1][h1]);
        const float w0_1 = (l0_1 > 0.0f) ? exp2f(s_merge_m[0][h1] - m_all1) : 0.0f;
        const float w1_1 = (l1_1 > 0.0f) ? exp2f(s_merge_m[1][h1] - m_all1) : 0.0f;
        const float l_all1 = fmaf(l0_1, w0_1, l1_1 * w1_1);

        if (g == 0) {
            if constexpr (!kDirect) {
                const uint64_t ml0 =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h0)) * kSplits + split;
                const uint64_t ml1 = ml0 + kSplits;
                part_m[ml0] = m_all0;
                part_l[ml0] = l_all0;
                part_m[ml1] = m_all1;
                part_l[ml1] = l_all1;
            }
            s_l_all[h0] = l_all0;
            s_l_all[h1] = l_all1;
        }
        if (l1_0 > 0.0f || l1_1 > 0.0f) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int d0 = dk * 16 + g;
                const int d8 = d0 + 8;
                smem.merge_o[h0][d0] = fmaf(smem.merge_o[h0][d0], w0_0, o_acc[dk][0] * w1_0);
                smem.merge_o[h0][d8] = fmaf(smem.merge_o[h0][d8], w0_0, o_acc[dk][2] * w1_0);
                smem.merge_o[h1][d0] = fmaf(smem.merge_o[h1][d0], w0_1, o_acc[dk][1] * w1_1);
                smem.merge_o[h1][d8] = fmaf(smem.merge_o[h1][d8], w0_1, o_acc[dk][3] * w1_1);
            }
        }
    }
    __syncthreads();

    if constexpr (kDirect) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float l_all = s_l_all[h];
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float4 o4 = reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            const uint64_t q_off =
                (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kHeadDim + tid * 4;
            const uint2 g_raw = *reinterpret_cast<const uint2*>(gate + q_off);
            const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g_raw);
            __nv_bfloat16 out4[4];
            out4[0] = f32_to_bf16((o4.x * inv_l) * sigmoidf_fast(bf16_to_f32(gp[0])));
            out4[1] = f32_to_bf16((o4.y * inv_l) * sigmoidf_fast(bf16_to_f32(gp[1])));
            out4[2] = f32_to_bf16((o4.z * inv_l) * sigmoidf_fast(bf16_to_f32(gp[2])));
            out4[3] = f32_to_bf16((o4.w * inv_l) * sigmoidf_fast(bf16_to_f32(gp[3])));
            *reinterpret_cast<uint2*>(attn_out + q_off) = *reinterpret_cast<const uint2*>(out4);
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (s_l_all[h] > 0.0f) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kSplits + split;
                reinterpret_cast<float4*>(part_o + ml_off * kHeadDim)[tid] =
                    reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            }
        }
    }
}

}  // namespace

// Grid: (rows, num_kv_heads, 64), Block: 64 (2 warps).

// Multi-slot batched variant of `qwen4_qsa_attention_fp8_split_gqa8` with adaptive `num_splits`
// (64 for B<=8 -> 100% 0-ULP bit-exact with B=1; 16/8/4 for B=16/32/<64).
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 8) void qwen4_qsa_attention_fp8_split_gqa8_batch(
    const __nv_bfloat16* q, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const int32_t* slot_ids, const int32_t* positions, int batch,
    int num_q_heads, int num_kv_heads, int group_budget, int num_splits) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    if (r >= batch || kh >= num_kv_heads || split >= num_splits) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_fp8_split_gqa8_body<false, false>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, part_m, part_l, part_o,
        nullptr, nullptr, r, kh, split, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, -1, -1, num_splits);
    pdl_trigger();
}

// Single-split direct GPU FP8 batched QSA attention (`B >= 64`): writes `* sigmoid(gate)`
// directly to `attn_out`, eliminating `part_m/l/o` DRAM traffic and the `split_reduce_n` kernel.
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 8) void qwen4_qsa_attention_fp8_direct_gqa8_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    __nv_bfloat16* __restrict__ attn_out, const int32_t* slot_ids, const int32_t* positions,
    int batch, int num_q_heads, int num_kv_heads, int group_budget) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    if (r >= batch || kh >= num_kv_heads) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_fp8_split_gqa8_body<false, true>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, nullptr, nullptr, nullptr,
        gate, attn_out, r, kh, 0, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, -1, -1, 1);
    pdl_trigger();
}

// Multi-slot batched Host-KV FP8 split-KV variant using coalesced 256B PCIe bursts.
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 6) void qwen4_qsa_attention_fp8_host_split_gqa8_batch(
    const __nv_bfloat16* q, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const int32_t* slot_ids, const int32_t* positions, int batch,
    int num_q_heads, int num_kv_heads, int group_budget, int num_splits) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    if (r >= batch || kh >= num_kv_heads || split >= num_splits) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_host_gqa8_body<false, false>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, part_m, part_l, part_o,
        nullptr, nullptr, r, kh, split, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, num_splits);
    pdl_trigger();
}

// Single-split direct Host-KV FP8 batched QSA attention (`B >= 64`) using coalesced 256B PCIe bursts.
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 6) void qwen4_qsa_attention_fp8_host_direct_gqa8_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    __nv_bfloat16* __restrict__ attn_out, const int32_t* slot_ids, const int32_t* positions,
    int batch, int num_q_heads, int num_kv_heads, int group_budget) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    if (r >= batch || kh >= num_kv_heads) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_host_gqa8_body<false, true>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, nullptr, nullptr, nullptr,
        gate, attn_out, r, kh, 0, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, 1);
    pdl_trigger();
}

// Multi-slot batched NVFP4-g32 Host-KV variant reading packed 4-bit E2M1 KV via coalesced 128B
// PCIe bursts (0-ULP bit-exact with staged single-stream when `num_splits = 64`).
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 6) void qwen4_qsa_attention_nvfp4_split_gqa8_batch(
    const __nv_bfloat16* q, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const int32_t* slot_ids, const int32_t* positions, int batch,
    int num_q_heads, int num_kv_heads, int group_budget, int num_splits) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    if (r >= batch || kh >= num_kv_heads || split >= num_splits) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_host_gqa8_body<true, false>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, part_m, part_l, part_o,
        nullptr, nullptr, r, kh, split, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, num_splits);
    pdl_trigger();
}

// Single-split direct Host-KV NVFP4-g32 batched QSA attention (`B >= 64`): coalesced 128B PCIe
// bursts + direct `* sigmoid(gate)` writeback (zero `part_o` traffic, zero `reduce_n` launch).
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).
extern "C" __global__ __launch_bounds__(64, 6) void qwen4_qsa_attention_nvfp4_direct_gqa8_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* selected_groups,
    __nv_bfloat16* __restrict__ attn_out, const int32_t* slot_ids, const int32_t* positions,
    int batch, int num_q_heads, int num_kv_heads, int group_budget) {
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    if (r >= batch || kh >= num_kv_heads) {
        pdl_trigger();
        return;
    }

    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;
    const int tail_stage_base = num_complete * 4;

    qsa_attention_host_gqa8_body<true, true>(
        q, reinterpret_cast<const uint8_t*>(k_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(k_s_ptrs[slot]),
        reinterpret_cast<const uint8_t*>(v_q_ptrs[slot]),
        reinterpret_cast<const __nv_bfloat16*>(v_s_ptrs[slot]), sel, nullptr, nullptr, nullptr,
        gate, attn_out, r, kh, 0, pos, sparse, tail_stage_base, num_q_heads, num_kv_heads,
        group_budget, 1);
    pdl_trigger();
}

// Reduces the 64 split-KV partials from `qwen4_qsa_attention_fp8_split_gqa8` in deterministic
// ascending split order and applies `* sigmoid(gate)`.
// 8 CTAs/head (32 dims/CTA, 1 warp = 32 threads, zero SMEM, zero __syncthreads()) -> 128 CTAs at
// T=1 with 8-way pipelined loads for sparse mode (100% 0-ULP bit-exact ascending FMA order).
// Grid: (rows, num_q_heads, 8), Block: 32.

// Adaptive-split (`num_splits <= 32`) variant of `qwen4_qsa_attention_fp8_split_reduce`
// for batched decode (`B >= 16`), cutting `part_o` DRAM reads 4x-32x.
// Grid: (rows, num_q_heads, 8), Block: 32.
extern "C" __global__ __launch_bounds__(32, 16) void qwen4_qsa_attention_fp8_split_reduce_n(
    const float* part_m, const float* part_l, const float* part_o, const __nv_bfloat16* gate,
    __nv_bfloat16* __restrict__ attn_out, int rows, int num_q_heads, int num_splits) {
    pdl_wait();
    pdl_trigger();
    constexpr int kHeadDim = 256;
    const int r = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int dtile = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows || qh >= num_q_heads || dtile >= 8 || tid >= 32) return;

    const uint64_t head_idx = static_cast<uint64_t>(r) * num_q_heads + qh;
    const uint64_t ml_base = head_idx * static_cast<uint64_t>(num_splits);

    const bool in_range = tid < num_splits;
    const float m0 = in_range ? part_m[ml_base + tid] : -FLT_MAX;
    const float l0 = in_range ? part_l[ml_base + tid] : 0.0f;
    const bool a0 = in_range && (l0 > 0.0f);
    const uint32_t mask0 = __ballot_sync(0xffffffffu, a0);
    const float m_all = warp_max(a0 ? m0 : -FLT_MAX);

    const float w0 = a0 ? exp2f(m0 - m_all) : 0.0f;
    const float l_all = warp_sum(l0 * w0);
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    const int d = dtile * 32 + tid;
    const float* po = part_o + ml_base * kHeadDim + d;
    float o_all = 0.0f;

    if (mask0 == 1u) {
        o_all = fmaf(__shfl_sync(0xffffffffu, w0, 0), po[0], 0.0f);
    } else {
        uint32_t m_lo = mask0;
        while (m_lo != 0u) {
            const int s = __ffs(m_lo) - 1;
            m_lo &= m_lo - 1u;
            o_all = fmaf(__shfl_sync(0xffffffffu, w0, s), po[s * kHeadDim], o_all);
        }
    }
    const uint64_t q_off = head_idx * kHeadDim + d;
    const float out_val = (o_all * inv_l) * sigmoidf_fast(bf16_to_f32(gate[q_off]));
    attn_out[q_off] = f32_to_bf16(out_val);
}

// ---------------------------------------------------------------------------
// 6. Qwen4 MoE: Router, Shared Expert SwiGLU, NVFP4 Routed Experts
// ---------------------------------------------------------------------------

// Softmax over `num_experts` (<= 256) logits -> parallel top-k `(expert_id, norm_weight)`.
// Grid: rows, Block: 256.
extern "C" __global__ void qwen4_moe_router(const __nv_bfloat16* __restrict__ logits,
                                            int32_t* __restrict__ topk_ids,
                                            float* __restrict__ topk_weights, int rows,
                                            int num_experts, int top_k, int norm_topk) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;

    __shared__ float s_max[8];
    __shared__ int32_t s_id[8];
    __shared__ float s_sum[8];
    __shared__ int32_t s_ids[16];
    __shared__ float s_ws[16];
    __shared__ int32_t s_win_id;

    const bool active = tid < num_experts;
    const float v = active ? bf16_to_f32(logits[static_cast<uint64_t>(r) * num_experts + tid])
                           : -FLT_MAX;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float wm = warp_max(v);
    if (lane == 0) s_max[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_max[lane] : -FLT_MAX;
        m = warp_max(m);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float e = active ? expf(v - s_max[0]) : 0.0f;
    const float total = block_sum_256(e, s_sum);
    float prob = active ? (e / total) : -2.0f;

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = prob;
        int32_t bi = tid;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_max[warp] = bv;
            s_id[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = lane < 8 ? s_max[lane] : -2.0f;
            int32_t gi = lane < 8 ? s_id[lane] : num_experts;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, offset);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                s_win_id = gi;
                s_ids[k] = gi;
                s_ws[k] = gv;
                w_sum += gv;
            }
        }
        __syncthreads();
        if (tid == s_win_id) {
            prob = -2.0f;
        }
    }

    if (tid == 0) {
        const float inv = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[r * top_k + k] = s_ids[k];
            // Match PyTorch line 723: router_top_value.to(bf16).
            topk_weights[r * top_k + k] = bf16_to_f32(f32_to_bf16(s_ws[k] * inv));
        }
    }
}

// Fast single-warp (32-thread, 0-barrier, 0-SMEM) softmax + top-k router for `num_experts == 256`
// and `top_k <= 16`. Each lane owns 8 contiguous experts (`uint4` load).
// Grid: rows, Block: 32.
extern "C" __global__ void qwen4_moe_router_256(const __nv_bfloat16* logits,
                                                int32_t* __restrict__ topk_ids,
                                                float* __restrict__ topk_weights, int rows,
                                                int top_k, int norm_topk) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x;

    const uint4 q =
        reinterpret_cast<const uint4*>(logits + static_cast<uint64_t>(r) * 256)[lane];
    float v[8] = {
        bf16_lo(q.x), bf16_hi(q.x), bf16_lo(q.y), bf16_hi(q.y),
        bf16_lo(q.z), bf16_hi(q.z), bf16_lo(q.w), bf16_hi(q.w),
    };
    float lm = v[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) lm = fmaxf(lm, v[j]);
    const float gmax = warp_max(lm);

    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = expf(v[j] - gmax);
        lsum += v[j];
    }
    const float inv_total = 1.0f / warp_sum(lsum);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_total;

    const int base_id = lane * 8;
    int32_t my_id = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float bv = v[0];
        int32_t bi = base_id;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (v[j] > bv) {
                bv = v[j];
                bi = base_id + j;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == k) {
            my_id = bi;
            my_w = bv;
        }
        w_sum += bv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (base_id + j == bi) {
                v[j] = -2.0f;
            }
        }
    }

    if (lane < top_k) {
        const float inv = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        topk_ids[r * top_k + lane] = my_id;
        topk_weights[r * top_k + lane] = bf16_to_f32(f32_to_bf16(my_w * inv));
    }
}

// 512-byte coalesced `cp.async` + `128-bit` `LDS.128`/`LDG.128` Tensor Core (`mma.sync.m16n8k16`,
// `A = W [kTileRows, 16]`, `B = x [1..16, 16]^T`) PDL BF16 projection for `K = 2048` (`GDN a+b`
// and `MoE router + shared_gate`), `rows = 1..=16`. Preloads 100% of weights into SMEM before
// `pdl_wait()` with `kTileRows = 4` (16 KiB SMEM, 65 CTAs for 257 / 16 CTAs for 64) for both
// `rows <= 8` (`kNT = 1`) and `rows = 9..=16` (`kNT = 2`), 0-ULP bit-exact across `rows = 1..=16`.
// Grid: ceil((n0 + n1) / 4), Block: 256 (8 warps K-split, 256 K/warp).
namespace {

template <int kTileRows, int kNT, bool kEarlyTrigger = true>
__device__ __forceinline__ void small_bf16_k2048_rows_impl(
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out0, __nv_bfloat16* __restrict__ out1,
    int rows, int n0, int n1) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 2 || kTileRows == 4 || kTileRows == 8,
                  "kTileRows must be 2, 4, or 8");
    constexpr int kCopies = kTileRows / 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * (kNT * 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[8][2][kTileRows][16];  // 16 KiB (kTileRows=4) or 32 KiB (kTileRows=8)
        float red[8][32][2 * kNT];
    } smem;

    const int total_n = n0 + n1;
    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const uint8_t* w_ptrs[kCopies];
#pragma unroll
    for (int q = 0; q < kCopies; ++q) {
        const int r = q * 2 + r_parity;
        const int clamped = min(g_row0 + r, total_n - 1);
        const __nv_bfloat16* wb = (clamped < n0) ? w0 : w1;
        const int lr = (clamped < n0) ? clamped : (clamped - n0);
        w_ptrs[q] = reinterpret_cast<const uint8_t*>(wb + static_cast<uint64_t>(lr) * 2048) +
                    c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = warp + si * 8;
#pragma unroll
        for (int q = 0; q < kCopies; ++q) {
            const int r = q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[warp][si][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };
    issue(0);
    issue(1);

    if (rows > 0) {
        pdl_wait();
    }
    if constexpr (kEarlyTrigger) {
        pdl_trigger();
    }

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * 2048)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < 2; ++si) {
        const int stage = warp + si * 8;
        uint4 xv[kNT][4];
        if constexpr (kNT > 1) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 4 * j + t;
                    xv[nt][j] =
                        live[nt] ? xv4[nt][stage * 16 + c] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (si == 0) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = (kTileRows == 8 || g < kTileRows)
                                ? smem.w[warp][si][g][c ^ (g & 3)]
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint4 x_cur =
                    (kNT > 1)
                        ? xv[nt][j]
                        : (live[nt] ? xv4[nt][stage * 16 + c] : make_uint4(0u, 0u, 0u, 0u));
                mma_bf16_m16n8k16(acc[nt], a.x, 0u, a.y, 0u, x_cur.x, x_cur.y);
                mma_bf16_m16n8k16(acc[nt], a.z, 0u, a.w, 0u, x_cur.z, x_cur.w);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][2 * nt] = acc[nt][0];
        smem.red[warp][lane][2 * nt + 1] = acc[nt][1];
    }
    __syncthreads();

    if (warp == 0 && (kTileRows == 8 || g < kTileRows)) {
        const int out_r = g_row0 + g;
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float sum0 =
                ((smem.red[0][lane][2 * nt] + smem.red[1][lane][2 * nt]) +
                 (smem.red[2][lane][2 * nt] + smem.red[3][lane][2 * nt])) +
                ((smem.red[4][lane][2 * nt] + smem.red[5][lane][2 * nt]) +
                 (smem.red[6][lane][2 * nt] + smem.red[7][lane][2 * nt]));
            const float sum1 =
                ((smem.red[0][lane][2 * nt + 1] + smem.red[1][lane][2 * nt + 1]) +
                 (smem.red[2][lane][2 * nt + 1] + smem.red[3][lane][2 * nt + 1])) +
                ((smem.red[4][lane][2 * nt + 1] + smem.red[5][lane][2 * nt + 1]) +
                 (smem.red[6][lane][2 * nt + 1] + smem.red[7][lane][2 * nt + 1]));
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (out_r < n0) {
                if (tok0 < rows) out0[static_cast<uint64_t>(tok0) * n0 + out_r] = f32_to_bf16(sum0);
                if (tok1 < rows) out0[static_cast<uint64_t>(tok1) * n0 + out_r] = f32_to_bf16(sum1);
            } else if (out_r < n0 + n1) {
                const int lr = out_r - n0;
                if (tok0 < rows) out1[static_cast<uint64_t>(tok0) * n1 + lr] = f32_to_bf16(sum0);
                if (tok1 < rows) out1[static_cast<uint64_t>(tok1) * n1 + lr] = f32_to_bf16(sum1);
            }
        }
    }
}

template <int kNT>
__device__ __forceinline__ void shared_gate_up_swiglu_fp8_rows_impl(
    const uint8_t* __restrict__ gate_q, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_q, const float* __restrict__ up_s, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ act_out, int rows, int inter) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    const int g_row0 = static_cast<int>(blockIdx.x) * 4;
    const int row_base = static_cast<int>(blockIdx.y) * (kNT * 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = warp >> 2;
    const int ks = warp & 3;

    __shared__ union {
        uint4 w[8][2][4][16];  // 16 KiB
        float red[2][4][32][2 * kNT];
    } smem;

    const uint8_t* w_base = is_up ? up_q : gate_q;
    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const uint8_t* w_ptrs[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = q * 2 + r_parity;
        const int clamped = min(g_row0 + r, inter - 1);
        w_ptrs[q] = w_base + static_cast<uint64_t>(clamped) * 2048 + c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = ks + si * 4;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int r = q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[warp][si][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };
    issue(0);
    issue(1);

    const int out_r = g_row0 + g;
    const float gs = (warp == 0 && g < 4) ? __ldg(gate_s + min(out_r, inter - 1)) : 0.0f;
    const float us = (warp == 0 && g < 4) ? __ldg(up_s + min(out_r, inter - 1)) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * 2048)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < 2; ++si) {
        const int stage = ks + si * 4;
        if (si == 0) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            const uint4 a =
                (g < 4) ? smem.w[warp][si][g][c ^ (g & 3)] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            uint4 xa[kNT], xb[kNT];
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                xa[nt] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);
                xb[nt] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const uint32_t x0 =
                        (q == 0) ? xa[nt].x : (q == 1) ? xa[nt].z : (q == 2) ? xb[nt].x : xb[nt].z;
                    const uint32_t x1 =
                        (q == 0) ? xa[nt].y : (q == 1) ? xa[nt].w : (q == 2) ? xb[nt].y : xb[nt].w;
                    mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[is_up][ks][lane][2 * nt] = acc[nt][0];
        smem.red[is_up][ks][lane][2 * nt + 1] = acc[nt][1];
    }
    __syncthreads();

    if (warp == 0 && g < 4 && out_r < inter) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float g0 = ((smem.red[0][0][lane][2 * nt] + smem.red[0][1][lane][2 * nt]) +
                              (smem.red[0][2][lane][2 * nt] + smem.red[0][3][lane][2 * nt])) *
                             gs;
            const float u0 = ((smem.red[1][0][lane][2 * nt] + smem.red[1][1][lane][2 * nt]) +
                              (smem.red[1][2][lane][2 * nt] + smem.red[1][3][lane][2 * nt])) *
                             us;
            const float g1 =
                ((smem.red[0][0][lane][2 * nt + 1] + smem.red[0][1][lane][2 * nt + 1]) +
                 (smem.red[0][2][lane][2 * nt + 1] + smem.red[0][3][lane][2 * nt + 1])) *
                gs;
            const float u1 =
                ((smem.red[1][0][lane][2 * nt + 1] + smem.red[1][1][lane][2 * nt + 1]) +
                 (smem.red[1][2][lane][2 * nt + 1] + smem.red[1][3][lane][2 * nt + 1])) *
                us;
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < rows) {
                const float g0_bf = bf16_to_f32(f32_to_bf16(g0));
                const float u0_bf = bf16_to_f32(f32_to_bf16(u0));
                act_out[static_cast<uint64_t>(tok0) * inter + out_r] =
                    f32_to_bf16(siluf(g0_bf) * u0_bf);
            }
            if (tok1 < rows) {
                const float g1_bf = bf16_to_f32(f32_to_bf16(g1));
                const float u1_bf = bf16_to_f32(f32_to_bf16(u1));
                act_out[static_cast<uint64_t>(tok1) * inter + out_r] =
                    f32_to_bf16(siluf(g1_bf) * u1_bf);
            }
        }
    }
}

}  // namespace

// Fast 1-CTA-per-row BF16 dot product (`N = 1, K = 2048`) for batched `shared_expert_gate`
// (`rows > 8`): launches `rows` CTAs instead of `ceil(rows / 16)` (e.g. 128 CTAs vs 8 at B=128)
// and preloads the single 4 KiB weight row into registers before `pdl_wait()`.
// Grid: (rows, 1, 1), Block: 128 (4 warps x 512 K-elements).
extern "C" __global__ __launch_bounds__(128, 8) void qwen4_small_bf16_k2048_n1_batch(
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ out0, int rows) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const uint4* wv = reinterpret_cast<const uint4*>(w0);
    const uint4 wa = __ldg(wv + tid);
    const uint4 wb = __ldg(wv + tid + 128);

    pdl_wait();
    pdl_trigger();

    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r) * 2048);
    const uint4 xa = xv[tid];
    const uint4 xb = xv[tid + 128];

    auto dot8 = [](uint4 w, uint4 v) -> float {
        float acc = 0.0f;
        acc = fmaf(bf16_lo(w.x), bf16_lo(v.x), acc);
        acc = fmaf(bf16_hi(w.x), bf16_hi(v.x), acc);
        acc = fmaf(bf16_lo(w.y), bf16_lo(v.y), acc);
        acc = fmaf(bf16_hi(w.y), bf16_hi(v.y), acc);
        acc = fmaf(bf16_lo(w.z), bf16_lo(v.z), acc);
        acc = fmaf(bf16_hi(w.z), bf16_hi(v.z), acc);
        acc = fmaf(bf16_lo(w.w), bf16_lo(v.w), acc);
        acc = fmaf(bf16_hi(w.w), bf16_hi(v.w), acc);
        return acc;
    };
    float sum = warp_sum(dot8(wa, xa) + dot8(wb, xb));
    __shared__ float smem[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        out0[r] = f32_to_bf16((smem[0] + smem[1]) + (smem[2] + smem[3]));
    }
}

// Fused MoE router BF16 GEMV (`[256, 2048]` + `[1, 2048]` shared_expert_gate) + softmax/top-K
// selection (`rows <= 8`, `num_experts == 256`, `top_k <= 16`). Uses `kTileRows = 8` (33 CTAs,
// fits alongside forked `shared_gate_up` without SM contention) + self-resetting L2 atomic
// counter so the last finishing CTA fires `pdl_trigger()` and runs exact warp-parallel
// softmax/top-K with zero extra kernel launch or memset (100% 0-ULP bit-exact).
// Grid: (33, 1, 1), Block: 256 (8 warps).
extern "C" __global__ void qwen4_moe_router_gemv_top8_bf16(
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* x, __nv_bfloat16* router_logits, __nv_bfloat16* __restrict__ shared_gate,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, uint32_t* done_counter,
    int rows, int top_k, int norm_topk) {
    small_bf16_k2048_rows_impl<8, 1, false>(w0, w1, x, router_logits, shared_gate, rows, 256, 1);

    __syncthreads();
    __shared__ int s_is_last;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(done_counter, 1u) + 1u;
        if (done == 33u) {
            atomicExch(done_counter, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (!s_is_last) return;
    pdl_trigger();
    const int r = tid >> 5;
    const int lane = tid & 31;
    if (r >= rows) return;

    const uint4* lg4 =
        reinterpret_cast<const uint4*>(router_logits + static_cast<uint64_t>(r) * 256) + lane;
    uint4 q;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                 : "l"(lg4));
    float v[8] = {
        bf16_lo(q.x), bf16_hi(q.x), bf16_lo(q.y), bf16_hi(q.y),
        bf16_lo(q.z), bf16_hi(q.z), bf16_lo(q.w), bf16_hi(q.w),
    };
    float lm = v[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) lm = fmaxf(lm, v[j]);
    const float gmax = warp_max(lm);

    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = expf(v[j] - gmax);
        lsum += v[j];
    }
    const float inv_total = 1.0f / warp_sum(lsum);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_total;

    const int base_id = lane * 8;
    int32_t my_id = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float bv = v[0];
        int32_t bi = base_id;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (v[j] > bv) {
                bv = v[j];
                bi = base_id + j;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == k) {
            my_id = bi;
            my_w = bv;
        }
        w_sum += bv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (base_id + j == bi) {
                v[j] = -2.0f;
            }
        }
    }

    if (lane < top_k) {
        const float inv = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        topk_ids[r * top_k + lane] = my_id;
        topk_weights[r * top_k + lane] = bf16_to_f32(f32_to_bf16(my_w * inv));
    }
}

// High-occupancy B=1 fused BF16 MoE router (`[256, 2048]` + `[1, 2048]` shared_gate) + top-8
// softmax. Launches 257 CTAs (1 row/CTA, 128 threads = 4 warps) to saturate all 170 SMs on
// RTX 5090 (vs 33 CTAs in `qwen4_moe_router_gemv_top8_bf16`) and preloads all 1.05 MB of BF16
// weights before `pdl_wait()` using non-`.nc` evict-first loads.
// Grid: (257, 1, 1), Block: 128 (4 warps).

// 512-byte coalesced `cp.async` + `128-bit` `LDS.128`/`LDG.128` Tensor Core (`mma.sync.m16n8k16`,
// `A = W [4, 16]`, `B = x [1..16, 16]^T`) PDL fused shared-expert `gate_proj` + `up_proj` + SwiGLU.
// Grid: inter / 4 (= 128), Block: 256 (8 warps: 4 gate + 4 up).
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_shared_gate_up_swiglu_fp8_rows(
    const uint8_t* __restrict__ gate_q, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_q, const float* __restrict__ up_s, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ act_out, int rows, int inter) {
    shared_gate_up_swiglu_fp8_rows_impl<1>(gate_q, gate_s, up_q, up_s, x, act_out, rows, inter);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_shared_gate_up_swiglu_fp8_rows16(
    const uint8_t* __restrict__ gate_q, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_q, const float* __restrict__ up_s, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ act_out, int rows, int inter) {
    shared_gate_up_swiglu_fp8_rows_impl<2>(gate_q, gate_s, up_q, up_s, x, act_out, rows, inter);
}

namespace {

template <int K, int Warps, int kSlots, int kTileRows, int kNT>
__device__ __forceinline__ void linear_fp8_mma_rows_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kCopiesPerWarp = kTileRows / 2;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[Warps][kSlots][kTileRows][16];
        float red[Warps][32][kAccRegs * kNT];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const uint8_t* w_ptrs[kCopiesPerWarp];
#pragma unroll
    for (int q = 0; q < kCopiesPerWarp; ++q) {
        const int r = q * 2 + r_parity;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < kCopiesPerWarp; ++q) {
            const int r = q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
        uint4 xa[kNT][4], xb[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const int x_off = stage * 32 + 2 * c;
                xa[nt][j] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);
                xb[nt][j] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[warp][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[warp][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2(bw[q] >> 16);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa[nt][j].x
                                            : (q == 1) ? xa[nt][j].z
                                            : (q == 2) ? xb[nt][j].x
                                                       : xb[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa[nt][j].y
                                            : (q == 1) ? xa[nt][j].w
                                            : (q == 2) ? xb[nt][j].y
                                                       : xb[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa[nt][j].x
                                            : (q == 1) ? xa[nt][j].z
                                            : (q == 2) ? xb[nt][j].x
                                                       : xb[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa[nt][j].y
                                            : (q == 1) ? xa[nt][j].w
                                            : (q == 2) ? xb[nt][j].y
                                                       : xb[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
        smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
        if constexpr (kTileRows == 16) {
            smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
            smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            float sum0 = smem.red[0][lane][nt * kAccRegs + 0];
            float sum1 = smem.red[0][lane][nt * kAccRegs + 1];
            float sum2 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 2] : 0.0f;
            float sum3 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 3] : 0.0f;
#pragma unroll
            for (int w = 1; w < Warps; ++w) {
                sum0 += smem.red[w][lane][nt * kAccRegs + 0];
                sum1 += smem.red[w][lane][nt * kAccRegs + 1];
                if constexpr (kTileRows == 16) {
                    sum2 += smem.red[w][lane][nt * kAccRegs + 2];
                    sum3 += smem.red[w][lane][nt * kAccRegs + 3];
                }
            }
            const int tok0 = nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < rows) {
                store_out(tok0, out_ra, sum0 * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok0, out_rb, sum2 * sc_b);
                }
            }
            if (tok1 < rows) {
                store_out(tok1, out_ra, sum1 * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok1, out_rb, sum3 * sc_b);
                }
            }
        }
    }
}

template <int KWarps>
__device__ __forceinline__ void sync_pair_bar(int kw) {
    if constexpr (KWarps == 2) {
        if (kw == 0) {
            asm volatile("bar.sync 1, 64;" ::: "memory");
        } else {
            asm volatile("bar.sync 2, 64;" ::: "memory");
        }
    } else if constexpr (KWarps == 4) {
        // Nested 2-way branches prevent ptxas from emitting an indirect jump table (`BRX`).
        if ((kw & 2) == 0) {
            if ((kw & 1) == 0) {
                asm volatile("bar.sync 1, 64;" ::: "memory");
            } else {
                asm volatile("bar.sync 2, 64;" ::: "memory");
            }
        } else {
            if ((kw & 1) == 0) {
                asm volatile("bar.sync 3, 64;" ::: "memory");
            } else {
                asm volatile("bar.sync 4, 64;" ::: "memory");
            }
        }
    }
}

// Warp-pair `nt`-split FP8 Tensor Core kernel for `rows = 9..=16` (`kTileRows = 16`):
// `KWarps` pairs of warps (`2 * KWarps` warps total): warp `kw` computes tokens `0..7` (`nt=0`)
// and warp `kw + KWarps` computes tokens `8..15` (`nt=1`), sharing the same SMEM weight ring
// (`smem.w[kw][kSlots][16][16]`) via compile-time named barrier `bar.sync 1..KWarps, 64`. Doubles
// warp parallelism and halves per-thread register pressure with 0 extra SMEM and 100% bit-exact K-order.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][16][16];
        float red[2][KWarps][32][4];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    // nt=0 loads rows 0..7; nt=1 loads rows 8..15 into the shared ring `smem.w[kw]`.
    const int row_half_base = nt * 8;
    const uint8_t* w_ptrs[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = row_half_base + q * 2 + r_parity;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = row_half_base + q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (kw == 0) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 a8 = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    smem.red[nt][kw][lane][2] = acc[2];
    smem.red[nt][kw][lane][3] = acc[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = smem.red[nt][0][lane][2];
        float sum3 = smem.red[nt][0][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            sum2 += smem.red[nt][w][lane][2];
            sum3 += smem.red[nt][w][lane][3];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            store_out(tok0, out_rb, sum2 * sc_b);
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            store_out(tok1, out_rb, sum3 * sc_b);
        }
    }
}

// 32-row (`kT = 2`) FP8 Tensor Core projection for `K = 2048`, `rows = 2..=8` (`kNT = 1`,
// `Warps = 2`, `kSlots = 2`, 32 KiB SMEM): halves `x` L2 reads while keeping 308..384 CTAs
// across all 170 SMs. 100% bit-exact with `rows = 1`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_kt2_b8_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][32][16];
        float red[KWarps][32][8];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const bool aligned32 = (((n0 | n1 | n2 | n3) & 31) == 0) && (g_row0 + 31 < total_n);
    const uint8_t* aligned_base = aligned32 ? (select_w_row(g_row0 + r_parity) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned32) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (2 * K) + stage * 256, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 256 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const float sc0a = load_scale(g_row0 + g);
    const float sc0b = load_scale(g_row0 + g + 8);
    const float sc1a = load_scale(g_row0 + g + 16);
    const float sc1b = load_scale(g_row0 + g + 24);

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const bool live = g < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(g) * K) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a0v = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 b0v = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
            const uint32_t bw0[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw0[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw0[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw0[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw0[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc0, a0, a1, a2, a3, x0, x1);
            }
            const uint4 a1v = smem.w[kw][sl][g + 16][c ^ ((g + 16) & 3)];
            const uint4 b1v = smem.w[kw][sl][g + 24][c ^ ((g + 24) & 3)];
            const uint32_t aw1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
            const uint32_t bw1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw1[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw1[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw1[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw1[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc1, a0, a1, a2, a3, x0, x1);
            }
        }
        __syncwarp();
    }

    __syncthreads();
    smem.red[kw][lane][0] = acc0[0];
    smem.red[kw][lane][1] = acc0[1];
    smem.red[kw][lane][2] = acc0[2];
    smem.red[kw][lane][3] = acc0[3];
    smem.red[kw][lane][4] = acc1[0];
    smem.red[kw][lane][5] = acc1[1];
    smem.red[kw][lane][6] = acc1[2];
    smem.red[kw][lane][7] = acc1[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem.red[0][lane][i];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem.red[w][lane][i];
        }
        const int tok0 = 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, g_row0 + g, s[0] * sc0a);
            store_out(tok0, g_row0 + g + 8, s[2] * sc0b);
            store_out(tok0, g_row0 + g + 16, s[4] * sc1a);
            store_out(tok0, g_row0 + g + 24, s[6] * sc1b);
        }
        if (tok1 < rows) {
            store_out(tok1, g_row0 + g, s[1] * sc0a);
            store_out(tok1, g_row0 + g + 8, s[3] * sc0b);
            store_out(tok1, g_row0 + g + 16, s[5] * sc1a);
            store_out(tok1, g_row0 + g + 24, s[7] * sc1b);
        }
    }
}

// 32-row (`kT = 2`) warp-pair `nt`-split FP8 Tensor Core projection for `K = 2048`,
// `rows = 9..=16`: halves `x` L2 reads (`49 MB -> 24.5 MB`) with 32 KiB SMEM, 3 barriers,
// 12 warps/SM, and 100% bit-exact K-order with `rows = 1`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_kt2_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 32;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][32][16];
        float red[2][KWarps][32][8];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const int row_half_base = nt * 16;
    const bool aligned32 = (((n0 | n1 | n2 | n3) & 31) == 0) && (g_row0 + 31 < total_n);
    const uint8_t* aligned_base =
        aligned32 ? (select_w_row(g_row0 + row_half_base + r_parity) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned32) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = row_half_base + q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (2 * K) + stage * 256, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = row_half_base + q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 256 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const float sc0a = load_scale(g_row0 + g);
    const float sc0b = load_scale(g_row0 + g + 8);
    const float sc1a = load_scale(g_row0 + g + 16);
    const float sc1b = load_scale(g_row0 + g + 24);

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a0v = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 b0v = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
            const uint32_t bw0[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw0[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw0[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw0[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw0[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc0, a0, a1, a2, a3, x0, x1);
            }
            const uint4 a1v = smem.w[kw][sl][g + 16][c ^ ((g + 16) & 3)];
            const uint4 b1v = smem.w[kw][sl][g + 24][c ^ ((g + 24) & 3)];
            const uint32_t aw1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
            const uint32_t bw1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw1[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw1[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw1[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw1[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc1, a0, a1, a2, a3, x0, x1);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc0[0];
    smem.red[nt][kw][lane][1] = acc0[1];
    smem.red[nt][kw][lane][2] = acc0[2];
    smem.red[nt][kw][lane][3] = acc0[3];
    smem.red[nt][kw][lane][4] = acc1[0];
    smem.red[nt][kw][lane][5] = acc1[1];
    smem.red[nt][kw][lane][6] = acc1[2];
    smem.red[nt][kw][lane][7] = acc1[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem.red[nt][0][lane][i];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem.red[nt][w][lane][i];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, g_row0 + g, s[0] * sc0a);
            store_out(tok0, g_row0 + g + 8, s[2] * sc0b);
            store_out(tok0, g_row0 + g + 16, s[4] * sc1a);
            store_out(tok0, g_row0 + g + 24, s[6] * sc1b);
        }
        if (tok1 < rows) {
            store_out(tok1, g_row0 + g, s[1] * sc0a);
            store_out(tok1, g_row0 + g + 8, s[3] * sc0b);
            store_out(tok1, g_row0 + g + 16, s[5] * sc1a);
            store_out(tok1, g_row0 + g + 24, s[7] * sc1b);
        }
    }
}

#if SIPHON_SM89
// Fast bit-exact E4M3x2 -> BF16x2 conversion for Ada/Ampere (`sm_89`/`sm_86`):
// saves one `LOP3` per pair vs `((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u)` because
// `((u >> 3) & 0x0fff0fffu) | (u & 0x80008000u)` fuses cleanly into `SHF + LOP3.LUT`.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_sm89_fast(uint32_t pair) {
    const uint32_t u = siphon_quant::e4m3x2_to_f16x2(pair);
    const uint32_t r = ((u >> 3) & 0x0fff0fffu) | (u & 0x80008000u);
    return siphon_quant::bf16x2_mul(r, 0x77807780u);
}

// 128-byte-per-stage (`1` exact L2 cache line per row, 4 rows per `cp.async`) low-SMEM
// Tensor Core (`mma.sync.m16n8k16`) FP8 projection for `sm_89` / `sm_86`.
// Halves/thirds SMEM vs the 256B `sm_120a` ring (`8 KiB` for K=2048, `16 KiB` for K=4096,
// `4 KiB` for K=512), cuts register usage from `76–102` to `40–46` (0 spills), and hits
// `975 GB/s` (96.7% of RTX 4090 peak DRAM BW) with 100% bit-exact K-order across `rows=1..=8`.
template <int K, int Warps, int kSlots, int kTileRows>
__device__ __forceinline__ void linear_fp8_mma_128b_rows_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 128;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kCopiesPerWarp = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[Warps][kSlots][kTileRows][8];
        float red[Warps][32][kAccRegs];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 7;
    const int r_grp = lane >> 3;
    const bool aligned_tile =
        (((n0 | n1 | n2 | n3) & (kTileRows - 1)) == 0) && (g_row0 + kTileRows - 1 < total_n);
    const uint8_t* aligned_base =
        aligned_tile ? (select_w_row(g_row0 + r_grp) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned_tile) {
#pragma unroll
            for (int q = 0; q < kCopiesPerWarp; ++q) {
                const int r = q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (4 * K) + stage * 128, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < kCopiesPerWarp; ++q) {
                const int r = q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 128 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const bool live = g < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(g) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
        uint4 xa[2], xb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 16 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[warp][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[warp][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2_sm89_fast(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2_sm89_fast(bw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, 0u, a2, 0u, x0, x1);
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    smem.red[warp][lane][0] = acc[0];
    smem.red[warp][lane][1] = acc[1];
    if constexpr (kTileRows == 16) {
        smem.red[warp][lane][2] = acc[2];
        smem.red[warp][lane][3] = acc[3];
    }
    __syncthreads();

    if (warp == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[0][lane][0];
        float sum1 = smem.red[0][lane][1];
        float sum2 = (kTileRows == 16) ? smem.red[0][lane][2] : 0.0f;
        float sum3 = (kTileRows == 16) ? smem.red[0][lane][3] : 0.0f;
#pragma unroll
        for (int w = 1; w < Warps; ++w) {
            sum0 += smem.red[w][lane][0];
            sum1 += smem.red[w][lane][1];
            if constexpr (kTileRows == 16) {
                sum2 += smem.red[w][lane][2];
                sum3 += smem.red[w][lane][3];
            }
        }
        const int tok0 = 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok0, out_rb, sum2 * sc_b);
            }
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok1, out_rb, sum3 * sc_b);
            }
        }
    }
}

// Warp-pair `nt`-split 128B-stage FP8 Tensor Core projection for `rows = 9..=128` on `sm_89`/`sm_86`,
// matching `linear_fp8_mma_128b_rows_impl` bit-for-bit across every `(K, KWarps, kSlots, kTileRows)`.
template <int K, int KWarps, int kSlots, int kTileRows>
__device__ __forceinline__ void linear_fp8_mma_128b_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 128;
    constexpr int kStagesPerWarp = kStages / KWarps;
    constexpr int kHalfRows = kTileRows / 2;
    constexpr int kCopiesHalf = kHalfRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][kTileRows][8];
        float red[2][KWarps][32][kAccRegs];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 7;
    const int r_grp = lane >> 3;
    const int row_half_base = nt * kHalfRows;
    const bool aligned_tile =
        (((n0 | n1 | n2 | n3) & (kTileRows - 1)) == 0) && (g_row0 + kTileRows - 1 < total_n);
    const uint8_t* aligned_base =
        aligned_tile ? (select_w_row(g_row0 + row_half_base + r_grp) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned_tile) {
#pragma unroll
            for (int q = 0; q < kCopiesHalf; ++q) {
                const int r = row_half_base + q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (4 * K) + stage * 128, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < kCopiesHalf; ++q) {
                const int r = row_half_base + q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 128 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (kw == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        uint4 xa[2], xb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 16 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2_sm89_fast(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2_sm89_fast(bw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, 0u, a2, 0u, x0, x1);
                }
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    if constexpr (kTileRows == 16) {
        smem.red[nt][kw][lane][2] = acc[2];
        smem.red[nt][kw][lane][3] = acc[3];
    }
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = (kTileRows == 16) ? smem.red[nt][0][lane][2] : 0.0f;
        float sum3 = (kTileRows == 16) ? smem.red[nt][0][lane][3] : 0.0f;
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            if constexpr (kTileRows == 16) {
                sum2 += smem.red[nt][w][lane][2];
                sum3 += smem.red[nt][w][lane][3];
            }
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok0, out_rb, sum2 * sc_b);
            }
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok1, out_rb, sum3 * sc_b);
            }
        }
    }
}
#endif

}  // namespace

// 512-byte coalesced `cp.async` + `128-bit` `LDS.128`/`LDG.128` Tensor Core (`mma.sync.m16n8k16`,
// `A = W`, `B = x`) PDL FP8 projection for `K in {512, 2048, 4096}`, `rows in 1..=8` (`warp_rows`)
// or `9..=16` (`warp_rows16`, bit-exact with `rows = 1`).
// On `sm_89`/`sm_86` (`SIPHON_SM89`), uses 128-byte-per-stage low-SMEM rings (`4/8/16 KiB`) with
// `40–46` regs and identical K-order across `rows = 1..=128`.
extern "C" __global__ void qwen4_linear_fp8_k512_warp_rows(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows_impl<512, 2, 2, 8>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows_impl<512, 2, 1, 8, 1>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k512_warp_rows_b8(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows_impl<512, 2, 2, 8>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows_impl<512, 2, 1, 16, 1>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k512_warp_rows16(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows16_split_impl<512, 2, 2, 8>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows16_split_impl<512, 2, 1>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k2048_warp_rows_b8(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows_impl<2048, 2, 2, 16>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_kt2_b8_impl<2048, 2, 2>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k2048_warp_rows16(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows16_split_impl<2048, 2, 2, 16>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_kt2_rows16_split_impl<2048, 2, 2>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k4096_warp_rows(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows_impl<4096, 4, 2, 16>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows_impl<4096, 4, 3, 8, 1>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k4096_warp_rows_b8(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows_impl<4096, 4, 2, 16>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows_impl<4096, 4, 3, 16, 1>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

extern "C" __global__ void qwen4_linear_fp8_k4096_warp_rows16(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
#if SIPHON_SM89
    linear_fp8_mma_128b_rows16_split_impl<4096, 4, 2, 16>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#else
    linear_fp8_mma_rows16_split_impl<4096, 4, 3>(w0, s0, o0, n0, w1, s1, o1, n1, w2, s2, o2, n2, w3, s3, o3, n3, x, rows);
#endif
}

// Fused multi-row (`rows = 2..64`, `num_experts = 256`, `top_k = 8`) softmax top-k router +
// deterministic ascending-ID expert deduplication across all `rows` tokens.
// Emits bit-exact `topk_ids`/`topk_weights`, plus compacted unique active experts (`12` u32s =
// `3` uint4s per unique expert `u < U`, `U <= min(rows * 8, 256)`):
//   `dedup_meta[12*u + 0] = (k_act << 16) | expert_id`
//   `dedup_meta[12*u + 1] = row_mask_lo` (rows 0..31)
//   `dedup_meta[12*u + 2] = row_mask_hi` (rows 32..63)
//   `dedup_meta[12*u + 3] = 0`
//   `dedup_meta[12*u + 4..11] = packed_slots[0..7]` (8 rows/word, 4 bits/row)
//   `dedup_count[0] = U`.
// Grid: 1, Block: clamp(rows, 8, 32) * 32 (1 warp/row up to 32 warps; loops for rows 33..64).

// Shared expert SwiGLU: `out[i] = bf16(silu(gate[i]) * up[i])`.
// Grid: ceil((total / 8) / 256) when aligned, else ceil(total / 256), Block: 256.
extern "C" __global__ void qwen4_swiglu(const __nv_bfloat16* gate,
                                        const __nv_bfloat16* up,
                                        __nv_bfloat16* __restrict__ out, int total) {
    pdl_wait();
    pdl_trigger();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((total & 7) == 0) {
        const int vec8 = total >> 3;
        if (idx >= vec8) return;
        const uint4 g = reinterpret_cast<const uint4*>(gate)[idx];
        const uint4 u = reinterpret_cast<const uint4*>(up)[idx];
        auto pack = [](uint32_t gp, uint32_t up_p) -> uint32_t {
            const __nv_bfloat16 a = f32_to_bf16(siluf(bf16_lo(gp)) * bf16_lo(up_p));
            const __nv_bfloat16 b = f32_to_bf16(siluf(bf16_hi(gp)) * bf16_hi(up_p));
            const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);
            const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);
            return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);
        };
        uint4 res;
        res.x = pack(g.x, u.x);
        res.y = pack(g.y, u.y);
        res.z = pack(g.z, u.z);
        res.w = pack(g.w, u.w);
        reinterpret_cast<uint4*>(out)[idx] = res;
        return;
    }
    if (idx >= total) return;
    out[idx] = f32_to_bf16(siluf(bf16_to_f32(gate[idx])) * bf16_to_f32(up[idx]));
}

template <bool kTriggerPdl = false>
__device__ __forceinline__ void experts_gate_up_nvfp4_body(
    const __nv_bfloat16* x_row, int e, const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ gate_s, const float* __restrict__ gate_s2,
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ mid_row, int inter, int hidden) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * (blockDim.x >> 5) + warp;
    const int groups = hidden >> 4;
    const uint64_t w_row_bytes = static_cast<uint64_t>(hidden >> 1);
    const uint64_t s_row_bytes = static_cast<uint64_t>(hidden >> 4);

    // Issue all 4 uint4 evict-first weight loads + scales upfront (4x DRAM MLP) in parallel
    // with staging `sx` (4 KiB) + `__syncthreads()`.
    uint4 gw0, gw1, uw0, uw1;
    uint16_t gsc0 = 0, gsc1 = 0, usc0 = 0, usc1 = 0;
    float g_s2 = 0.0f, u_s2 = 0.0f;
    if (groups == 128) {
        const uint64_t pol = siphon_ptx::evict_first_policy();
        const uint64_t row_idx = static_cast<uint64_t>(e) * inter + min(n, inter - 1);
        const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w + row_idx * w_row_bytes);
        const uint4* uw4 = reinterpret_cast<const uint4*>(up_w + row_idx * w_row_bytes);
        const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gate_s + row_idx * s_row_bytes);
        const uint16_t* us2 = reinterpret_cast<const uint16_t*>(up_s + row_idx * s_row_bytes);
        gw0 = load_weight_u4_evict(gw4 + lane, pol);
        gw1 = load_weight_u4_evict(gw4 + lane + 32, pol);
        uw0 = load_weight_u4_evict(uw4 + lane, pol);
        uw1 = load_weight_u4_evict(uw4 + lane + 32, pol);
        gsc0 = __ldg(gs2 + lane);
        gsc1 = __ldg(gs2 + lane + 32);
        usc0 = __ldg(us2 + lane);
        usc1 = __ldg(us2 + lane + 32);
        g_s2 = __ldg(gate_s2 + e);
        u_s2 = __ldg(up_s2 + e);
    }

    __shared__ __align__(16) uint32_t sx[1024];  // 2048 bf16 = 4 KiB
    const int k_vec8 = hidden >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();
    if (n >= inter) {
        if constexpr (kTriggerPdl) pdl_trigger();
        return;
    }

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (groups == 128) {
        const int g0 = lane * 2;
        const int g1 = (lane + 32) * 2;
        g_acc = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], gw0.x, gw0.y), e4m3_to_f32(gsc0 & 0xffu), g_acc);
        g_acc = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], gw0.z, gw0.w), e4m3_to_f32(gsc0 >> 8), g_acc);
        g_acc = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], gw1.x, gw1.y), e4m3_to_f32(gsc1 & 0xffu), g_acc);
        g_acc = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], gw1.z, gw1.w), e4m3_to_f32(gsc1 >> 8), g_acc);

        u_acc = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], uw0.x, uw0.y), e4m3_to_f32(usc0 & 0xffu), u_acc);
        u_acc = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], uw0.z, uw0.w), e4m3_to_f32(usc0 >> 8), u_acc);
        u_acc = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], uw1.x, uw1.y), e4m3_to_f32(usc1 & 0xffu), u_acc);
        u_acc = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], uw1.z, uw1.w), e4m3_to_f32(usc1 >> 8), u_acc);
        g_acc = warp_sum(g_acc) * g_s2;
        u_acc = warp_sum(u_acc) * u_s2;
    } else {
        const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;
        const uint2* gw = reinterpret_cast<const uint2*>(gate_w + row_idx * w_row_bytes);
        const uint8_t* gs = gate_s + row_idx * s_row_bytes;
        const uint2* uw = reinterpret_cast<const uint2*>(up_w + row_idx * w_row_bytes);
        const uint8_t* us = up_s + row_idx * s_row_bytes;
        for (int grp = lane; grp < groups; grp += 32) {
            const uint32_t* xp = &sx[grp * 8];
            const uint2 gv = load_weight_u2(gw + grp);
            const uint2 uv = load_weight_u2(uw + grp);
            g_acc = fmaf(dot16_e2m1_bf16(xp, gv.x, gv.y), e4m3_to_f32(__ldg(gs + grp)), g_acc);
            u_acc = fmaf(dot16_e2m1_bf16(xp, uv.x, uv.y), e4m3_to_f32(__ldg(us + grp)), u_acc);
        }
        g_acc = warp_sum(g_acc) * gate_s2[e];
        u_acc = warp_sum(u_acc) * up_s2[e];
    }

    if constexpr (kTriggerPdl) {
        pdl_trigger();
    }
    if (lane == 0) {
        const float g_bf = bf16_to_f32(f32_to_bf16(g_acc));
        const float u_bf = bf16_to_f32(f32_to_bf16(u_acc));
        mid_row[n] = f32_to_bf16(siluf(g_bf) * u_bf);
    }
}

__device__ __forceinline__ void experts_down_combine_nvfp4_body(
    const __nv_bfloat16* mid_row, const int32_t* ids_row,
    const float* w_row, const uint8_t* __restrict__ down_w,
    const uint8_t* __restrict__ down_s, const float* __restrict__ down_s2,
    const __nv_bfloat16* shared_out_row, __nv_bfloat16 shared_gate_val,
    __nv_bfloat16* __restrict__ out_row, int d, int top_k, int inter, int hidden) {
    const int lane = threadIdx.x & 31;

    // Stage mid[top_k, inter] (8 * 512 bf16 = 8 KiB) via coalesced uint4 loads.
    __shared__ __align__(16) uint32_t smid[2048];
    const int total_v4 = (top_k * inter) >> 3;
    const uint4* mid_v4 = reinterpret_cast<const uint4*>(mid_row);
    uint4* smid_v4 = reinterpret_cast<uint4*>(smid);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        smid_v4[i] = mid_v4[i];
    }
    __syncthreads();
    if (d >= hidden) return;

    const uint64_t w_row_bytes = static_cast<uint64_t>(inter >> 1);
    const uint64_t s_row_bytes = static_cast<uint64_t>(inter >> 4);
    const int groups = inter >> 4;  // 512 / 16 = 32 -> 16 uint4s per row!

    float total = 0.0f;
    if (top_k == 8 && groups == 32) {
        // 32 lanes = 1 group/lane: issue all 8 experts' uint2 evict-first loads upfront (8x MLP,
        // ~40 regs -> 100% occupancy). Matches `qwen4_experts_down_nvfp4_dedup` bit-for-bit.
        const uint64_t pol = siphon_ptx::evict_first_policy();
        uint2 dw_r[8];
        uint8_t ds_r[8];
        float s2_r[8];
        float tw_r[8];
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int e = ids_row[slot];
            const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
            dw_r[slot] = load_weight_u2_evict(
                reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes) + lane, pol);
            ds_r[slot] = __ldg(down_s + row_idx * s_row_bytes + lane);
            s2_r[slot] = __ldg(down_s2 + e);
            tw_r[slot] = w_row[slot];
        }
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const uint32_t* mp = &smid[slot * (inter >> 1) + lane * 8];
            const float dot = dot16_e2m1_bf16(mp, dw_r[slot].x, dw_r[slot].y);
            const float acc = warp_sum(dot * e4m3_to_f32(ds_r[slot])) * s2_r[slot];
            const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
            total = fmaf(exp_bf, tw_r[slot], total);
        }
    } else {
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = ids_row[slot];
            const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
            const uint2* dw = reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes);
            const uint8_t* ds = down_s + row_idx * s_row_bytes;
            const uint32_t* mp = &smid[slot * (inter >> 1)];

            float acc = 0.0f;
            for (int grp = lane; grp < groups; grp += 32) {
                const uint2 dv = load_weight_u2(dw + grp);
                acc = fmaf(dot16_e2m1_bf16(&mp[grp * 8], dv.x, dv.y), e4m3_to_f32(__ldg(ds + grp)),
                           acc);
            }
            acc = warp_sum(acc) * down_s2[e];
            const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
            total = fmaf(exp_bf, w_row[slot], total);
        }
    }

    if (lane == 0) {
        const float sg = sigmoidf_fast(bf16_to_f32(shared_gate_val));
        const float sh = bf16_to_f32(shared_out_row[d]);
        out_row[d] = f32_to_bf16(fmaf(sg, sh, total));
    }
}

// Decode (B=1) NVFP4 routed expert gate + up + SwiGLU (`K = 2048, N = 512, top_k = 8`).
// Zero-SMEM, barrier-free direct-L1 `x` path (`4 KiB` broadcasts from L1 across all warps).
// Triggers PDL right after `pdl_wait()` (when `topk_ids` from `moe_router` is visible) so
// `qwen4_experts_down_combine_nvfp4_decode` can immediately overlap its 4.72 MB `down_w` preload.
// Grid: (top_k * ceil(inter / 4), 1, 1) = (1024, 1, 1), Block: 128 (4 warps, 1 row/warp).

// Cacheable pinned host doorbell shared with `crates/siphon-cuda/src/ops/cpu_moe/cpu_moe_avx512.cpp`.
struct alignas(64) Qwen4CpuMoeDoorbell {
    alignas(64) uint32_t req_seq;
    uint32_t layer_idx;
    uint32_t start_slot;
    uint32_t num_slots;
    uint32_t inter;
    uint32_t hidden;
    alignas(64) uint32_t done_seq;
    alignas(64) int32_t topk_ids[16];
    alignas(64) float topk_weights[16];
    alignas(64) uint16_t x_bf16[4096];
    alignas(64) float out_f32[4096];
};

static_assert(offsetof(Qwen4CpuMoeDoorbell, req_seq) == 0, "req_seq offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, done_seq) == 64, "done_seq offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, topk_ids) == 128, "topk_ids offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, topk_weights) == 192, "topk_weights offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, x_bf16) == 256, "x_bf16 offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, out_f32) == 8448, "out_f32 offset");

// Copies B=1 `x[hidden]` + `topk_ids[start_slot..start_slot+num_slots]` + `topk_weights` into the
// pinned `HostMapped` doorbell and rings `req_seq` with system-scope release so the CPU AVX-512
// worker pool wakes in ~1.5 us while `aux_stream` runs `shared_expert` in parallel.
// Safe inside CUDA graphs: increments device-resident `seq_counter` on every graph replay.
// Grid: (1, 1, 1), Block: 128.
extern "C" __global__ void qwen4_cpu_moe_doorbell_send(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    uint32_t* seq_counter, uint8_t* doorbell_bytes, int layer_idx, int start_slot, int num_slots,
    int inter, int hidden) {
    pdl_wait();
    pdl_trigger();
    auto* db = reinterpret_cast<Qwen4CpuMoeDoorbell*>(doorbell_bytes);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec8 = hidden >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);
    uint4* dst_v4 = reinterpret_cast<uint4*>(db->x_bf16);
    for (int i = tid; i < n_vec8; i += 128) {
        dst_v4[i] = x_v4[i];
    }
    if (tid < num_slots) {
        db->topk_ids[tid] = topk_ids[start_slot + tid];
        db->topk_weights[tid] = topk_weights[start_slot + tid];
    }
    if (tid == 0) {
        db->layer_idx = static_cast<uint32_t>(layer_idx);
        db->start_slot = static_cast<uint32_t>(start_slot);
        db->num_slots = static_cast<uint32_t>(num_slots);
        db->inter = static_cast<uint32_t>(inter);
        db->hidden = static_cast<uint32_t>(hidden);
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t seq = (*seq_counter) + 1u;
        *seq_counter = seq;
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&db->req_seq), "r"(seq)
                     : "memory");
    }
}

// Spins on `doorbell->done_seq == *seq_counter` (`ld.acquire.sys`), reads the FP32 CPU MoE output
// (`ld.relaxed.sys.global.v4.f32`), and combines it with `sigmoid(shared_gate) * shared_out`
// (when `accumulate_out == 0`) or adds it onto GPU's partial `out` (when `accumulate_out != 0`).
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void qwen4_cpu_moe_wait_combine(
    const uint32_t* seq_counter, const uint8_t* doorbell_bytes, const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate, __nv_bfloat16* out, int hidden, int accumulate_out) {
    const auto* db = reinterpret_cast<const Qwen4CpuMoeDoorbell*>(doorbell_bytes);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const uint32_t expected = *seq_counter;
        uint32_t done = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(done)
                         : "l"(&db->done_seq)
                         : "memory");
        } while (done != expected);
    }
    __syncthreads();

    const float sg = accumulate_out ? 0.0f : sigmoidf_fast(bf16_to_f32(shared_gate[0]));
    const float* cpu_out = db->out_f32;
    for (int d = tid * 4; d < hidden; d += 256 * 4) {
        float4 cv;
        asm volatile("ld.relaxed.sys.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(cv.x), "=f"(cv.y), "=f"(cv.z), "=f"(cv.w)
                     : "l"(cpu_out + d)
                     : "memory");
        if (accumulate_out) {
            const uint2 prev = *reinterpret_cast<const uint2*>(out + d);
            uint2 res;
            res.x = pack_bf16x2_f32(bf16_lo(prev.x) + cv.x, bf16_hi(prev.x) + cv.y);
            res.y = pack_bf16x2_f32(bf16_lo(prev.y) + cv.z, bf16_hi(prev.y) + cv.w);
            *reinterpret_cast<uint2*>(out + d) = res;
        } else {
            const uint2 sh = *reinterpret_cast<const uint2*>(shared_out + d);
            uint2 res;
            res.x = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.x), cv.x), fmaf(sg, bf16_hi(sh.x), cv.y));
            res.y = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.y), cv.z), fmaf(sg, bf16_hi(sh.y), cv.w));
            *reinterpret_cast<uint2*>(out + d) = res;
        }
    }
}

// Deduplicated multi-row (`rows = 2..64`, `hidden = 2048`, `inter = 512`, `top_k = 8`) NVFP4
// routed expert gate + up + SwiGLU (SIMT path for `rows <= 8`, 100% bit-exact with `T=1` `decode`).
// Grid: (inter / 8 = 64, max_unique <= 256), Block: 256 (8 warps).

// Deterministic slot-order (`0..7`) reduction of `down_part[rows, 8, hidden]` + fused
// `+ sigmoid(shared_gate[r]) * shared_out[r, d]`. Vectorized `uint4` (8 dims/thread).
// Grid: (rows, hidden / 256), Block: 32.
extern "C" __global__ void qwen4_experts_reduce_shared(
    const __nv_bfloat16* down_part, const float* topk_weights,
    const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate,
    __nv_bfloat16* __restrict__ out, int rows, int hidden) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int v = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int vec8 = hidden >> 3;
    if (v >= vec8) return;

    // Preload `topk_weights`, `shared_gate`, and `shared_out` (all produced before `experts_down`)
    // ahead of `pdl_wait()` using non-`.CONSTANT` global loads so PDL hides them behind `down`.
    float4 tw_lo, tw_hi;
    const float4* tw4 = reinterpret_cast<const float4*>(topk_weights + r * 8);
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(tw_lo.x), "=f"(tw_lo.y), "=f"(tw_lo.z), "=f"(tw_lo.w)
                 : "l"(tw4)
                 : "memory");
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(tw_hi.x), "=f"(tw_hi.y), "=f"(tw_hi.z), "=f"(tw_hi.w)
                 : "l"(tw4 + 1)
                 : "memory");
    uint16_t sg_bits;
    asm volatile("ld.global.u16 %0, [%1];"
                 : "=h"(sg_bits)
                 : "l"(reinterpret_cast<const uint16_t*>(shared_gate + r))
                 : "memory");
    uint4 sh;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(sh.x), "=r"(sh.y), "=r"(sh.z), "=r"(sh.w)
                 : "l"(reinterpret_cast<const uint4*>(
                           shared_out + static_cast<uint64_t>(r) * hidden) +
                       v)
                 : "memory");
    const float sg = sigmoidf_fast(bf16_to_f32(__ushort_as_bfloat16(sg_bits)));

    pdl_wait();
    pdl_trigger();

    const float tw[8] = {tw_lo.x, tw_lo.y, tw_lo.z, tw_lo.w, tw_hi.x, tw_hi.y, tw_hi.z, tw_hi.w};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const float w = tw[slot];
        const uint4 dp = reinterpret_cast<const uint4*>(
            down_part + static_cast<uint64_t>(r * 8 + slot) * hidden)[v];
        acc[0] = fmaf(bf16_lo(dp.x), w, acc[0]);
        acc[1] = fmaf(bf16_hi(dp.x), w, acc[1]);
        acc[2] = fmaf(bf16_lo(dp.y), w, acc[2]);
        acc[3] = fmaf(bf16_hi(dp.y), w, acc[3]);
        acc[4] = fmaf(bf16_lo(dp.z), w, acc[4]);
        acc[5] = fmaf(bf16_hi(dp.z), w, acc[5]);
        acc[6] = fmaf(bf16_lo(dp.w), w, acc[6]);
        acc[7] = fmaf(bf16_hi(dp.w), w, acc[7]);
    }
    auto pack = [](float a, float b) -> uint32_t {
        const __nv_bfloat16 lo = f32_to_bf16(a);
        const __nv_bfloat16 hi = f32_to_bf16(b);
        return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
               (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
    };
    uint4 res;
    res.x = pack(fmaf(sg, bf16_lo(sh.x), acc[0]), fmaf(sg, bf16_hi(sh.x), acc[1]));
    res.y = pack(fmaf(sg, bf16_lo(sh.y), acc[2]), fmaf(sg, bf16_hi(sh.y), acc[3]));
    res.z = pack(fmaf(sg, bf16_lo(sh.z), acc[4]), fmaf(sg, bf16_hi(sh.z), acc[5]));
    res.w = pack(fmaf(sg, bf16_lo(sh.w), acc[6]), fmaf(sg, bf16_hi(sh.w), acc[7]));
    reinterpret_cast<uint4*>(out + static_cast<uint64_t>(r) * hidden)[v] = res;
}

// Multi-row (`rows = 2..8`) NVFP4 routed expert gate + up + SwiGLU.
// Grid: (rows * top_k, inter / 4), Block: 128.
extern "C" __global__ void qwen4_experts_gate_up_nvfp4_rows(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ gate_w, const uint8_t* __restrict__ gate_s,
    const float* __restrict__ gate_s2, const uint8_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s, const float* __restrict__ up_s2,
    __nv_bfloat16* __restrict__ mid, int rows, int top_k, int inter, int hidden) {
    const int pair = blockIdx.x;
    const int r = pair / top_k;
    if (r >= rows) return;
    experts_gate_up_nvfp4_body(x + static_cast<uint64_t>(r) * hidden, topk_ids[pair], gate_w,
                               gate_s, gate_s2, up_w, up_s, up_s2,
                               mid + static_cast<uint64_t>(pair) * inter, inter, hidden);
}

// Multi-row (`rows = 2..8`) NVFP4 routed expert down projection + combine + shared expert fuse.
// Grid: (rows, hidden / 4), Block: 128.
extern "C" __global__ void qwen4_experts_down_combine_nvfp4_rows(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ down_w,
    const uint8_t* __restrict__ down_s, const float* __restrict__ down_s2,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out, int rows, int top_k, int inter, int hidden) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int d = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    experts_down_combine_nvfp4_body(
        mid + static_cast<uint64_t>(r) * top_k * inter, topk_ids + r * top_k,
        topk_weights + r * top_k, down_w, down_s, down_s2,
        shared_out + static_cast<uint64_t>(r) * hidden, shared_gate[r],
        out + static_cast<uint64_t>(r) * hidden, d, top_k, inter, hidden);
}

// Packs `verify_tokens = [root_token, draft_tokens[0..k], optional leaf_token]` and writes
// `pos_dev[0] = start_pos` and `branch_parent_dev[0] = branch_parent` in ONE GPU kernel launch,
// replacing 4 pageable H2D copies + 1 D2D copy between MTP draft and target verify.
// When `last_draft_tok != nullptr && k > 0`, also reads `last_draft_tok[0]` into both
// `draft_tokens[k - 1]` and `verify_tokens[k]` (eliminating the trailing draft D2D copy).
// Grid: 1, Block: 32.
extern "C" __global__ void qwen4_pack_mtp_verify_tokens(
    uint32_t root_token, uint32_t* draft_tokens, const uint32_t* last_draft_tok,
    uint32_t* __restrict__ verify_tokens, int32_t* __restrict__ pos_dev,
    int32_t* __restrict__ branch_parent_dev, int32_t start_pos, int k, int has_leaf,
    uint32_t leaf_token, int32_t branch_parent) {
    pdl_wait();
    pdl_trigger();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        verify_tokens[0] = root_token;
        pos_dev[0] = start_pos;
        if (branch_parent_dev != nullptr) {
            branch_parent_dev[0] = branch_parent;
        }
    } else if (tid <= k) {
        if (tid == k && last_draft_tok != nullptr) {
            const uint32_t t = last_draft_tok[0];
            draft_tokens[k - 1] = t;
            verify_tokens[k] = t;
        } else {
            verify_tokens[tid] = draft_tokens[tid - 1];
        }
    } else if (has_leaf && tid == k + 1) {
        verify_tokens[tid] = leaf_token;
    }
}

// Single-kernel inter-draft chaining for MTP Phase A: copies `hyper_out -> hyper_in` (`hc_h` BF16),
// feeds `pending_t1_tok -> token_ids[0]`, records `pending_t1_tok -> draft_tokens[prev_draft_slot]`
// (when `prev_draft_slot >= 0`), and updates `mtp_pos_dev` + optional `mtp_sample_pos_dev`.
// Replaces 5–6 separate H2D/D2D memcpys between consecutive MTP draft steps.
// Grid: 4, Block: 256.
extern "C" __global__ void qwen4_mtp_chain_step(
    const __nv_bfloat16* hyper_out, __nv_bfloat16* __restrict__ hyper_in,
    const uint32_t* pending_t1_tok, uint32_t* __restrict__ token_ids,
    uint32_t* __restrict__ draft_tokens, int32_t* __restrict__ mtp_pos_dev,
    int32_t* __restrict__ mtp_sample_pos_dev, int hc_h, int prev_draft_slot, int32_t cur_mtp_pos,
    int32_t cur_sample_pos, int32_t rope_delta) {
    pdl_wait();
    pdl_trigger();
    const int gtid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int vec8 = hc_h >> 3;
    const int stride = static_cast<int>(gridDim.x) * 256;
    const uint4* src = reinterpret_cast<const uint4*>(hyper_out);
    uint4* dst = reinterpret_cast<uint4*>(hyper_in);
    for (int i = gtid; i < vec8; i += stride) {
        dst[i] = src[i];
    }
    if (gtid == 0) {
        const uint32_t tok = pending_t1_tok[0];
        token_ids[0] = tok;
        if (prev_draft_slot >= 0 && draft_tokens != nullptr) {
            draft_tokens[prev_draft_slot] = tok;
        }
        mtp_pos_dev[0] = cur_mtp_pos;
        mtp_pos_dev[1] = rope_delta;
        if (mtp_sample_pos_dev != nullptr) {
            mtp_sample_pos_dev[0] = cur_sample_pos;
            mtp_sample_pos_dev[1] = rope_delta;
        }
    }
}

// GPU-side speculative acceptance + Phase C input staging (1 warp, PDL-chained after verify).
// Compares `draft_tokens[0..drafted)` against `target_preds[0..drafted]`, computes `accepted` and
// `keep = accepted + 1`, writes `slot_dev[0] = accepted`, updates `ple_hist_out[0..2]`, stages
// `emitted[0..keep)` into `token_ids_out` plus `mtp_pos_dev` / `mtp_sample_pos_dev` for zero-copy
// `MTP_FUSED` launch, and packs `[accepted, keep, emitted[0..keep), last_conf_bits]` into
// `accept_out_dev` for a single 44-byte pinned D2H readback.
// Grid: 1, Block: 32.
extern "C" __global__ void qwen4_spec_accept(
    uint32_t root_token, const uint32_t* draft_tokens, const uint32_t* target_preds,
    const float* last_conf_dev, int drafted, int32_t old_pos, int32_t post0_mtp_pos,
    int32_t rope_delta, int64_t ple_hist0, int64_t ple_hist1, int32_t* __restrict__ slot_dev,
    int64_t* __restrict__ ple_hist_out, uint32_t* __restrict__ token_ids_out,
    int32_t* __restrict__ mtp_pos_dev, int32_t* __restrict__ mtp_sample_pos_dev,
    uint32_t* __restrict__ accept_out_dev) {
    pdl_wait();
    pdl_trigger();
    if (threadIdx.x != 0) return;

    int acc = 0;
    while (acc < drafted && target_preds[acc] == draft_tokens[acc]) {
        acc++;
    }
    const int keep = acc + 1;
    slot_dev[0] = acc;

    int64_t h0 = ple_hist0;
    int64_t h1 = ple_hist1;
    h0 = h1;
    h1 = static_cast<int64_t>(root_token);
    for (int i = 0; i < acc; ++i) {
        const uint32_t t = draft_tokens[i];
        h0 = h1;
        h1 = static_cast<int64_t>(t);
        token_ids_out[i] = t;
        accept_out_dev[2 + i] = t;
    }
    const uint32_t bonus = target_preds[acc];
    token_ids_out[acc] = bonus;
    accept_out_dev[2 + acc] = bonus;

    ple_hist_out[0] = h0;
    ple_hist_out[1] = h1;

    accept_out_dev[0] = static_cast<uint32_t>(acc);
    accept_out_dev[1] = static_cast<uint32_t>(keep);
    if (last_conf_dev != nullptr) {
        accept_out_dev[10] = __float_as_uint(last_conf_dev[0]);
    }
    if (mtp_pos_dev != nullptr) {
        mtp_pos_dev[0] = post0_mtp_pos;
        mtp_pos_dev[1] = rope_delta;
    }
    if (mtp_sample_pos_dev != nullptr) {
        mtp_sample_pos_dev[0] = old_pos + keep;
        mtp_sample_pos_dev[1] = rope_delta;
    }
}

// Single-launch batched QSA `idx_tail` + PLE `conv` + PLE `token_hist` post-verify commit.
// Replaces 10+ separate D2D memcpys + H2D `token_hist` copy inside `commit_graphs` (~30 us -> <2 us).
// `qsa_ptrs`: `[num_qsa * 2]` u64 pairs `[src_hist_base, dst_idx_tail]`.
// `ple_ptrs`: `[num_ple * 3]` u64 triples `[src_conv_hist_base, dst_conv, dst_token_hist]`.
// When `slot_ptr != nullptr`, reads `slot = slot_ptr[0]` from device memory (zero host sync).
// Grid: num_qsa + num_ple * 8, Block: 256.
extern "C" __global__ void qwen4_qsa_ple_commit_batch(
    const uint64_t* __restrict__ qsa_ptrs, int num_qsa, int qsa_tail_elems,
    const uint64_t* __restrict__ ple_ptrs, int num_ple, int ple_conv_elems,
    const int64_t* __restrict__ ple_hist_dev, int slot, const int32_t* __restrict__ slot_ptr) {
    pdl_trigger();
    const int eff_slot = (slot_ptr != nullptr) ? slot_ptr[0] : slot;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (b < num_qsa) {
        const uint64_t* qp = qsa_ptrs + static_cast<uint64_t>(b) * 2;
        const __nv_bfloat16* src =
            reinterpret_cast<const __nv_bfloat16*>(qp[0]) +
            static_cast<uint64_t>(eff_slot) * qsa_tail_elems;
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(qp[1]);
        const int vec8 = qsa_tail_elems >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < vec8; i += 256) {
            dv[i] = sv[i];
        }
        return;
    }

    const int pb = b - num_qsa;
    const int ple_idx = pb >> 3;
    const int tile = pb & 7;
    if (ple_idx >= num_ple) return;

    const uint64_t* pp = ple_ptrs + static_cast<uint64_t>(ple_idx) * 3;
    const __nv_bfloat16* src =
        reinterpret_cast<const __nv_bfloat16*>(pp[0]) +
        static_cast<uint64_t>(eff_slot) * ple_conv_elems;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pp[1]);
    const int vec8 = ple_conv_elems >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = reinterpret_cast<uint4*>(dst);
    const int gtid = tile * 256 + tid;
    for (int i = gtid; i < vec8; i += 8 * 256) {
        dv[i] = sv[i];
    }
    if (tile == 0 && tid < 2 && ple_hist_dev != nullptr && pp[2] != 0ull) {
        int64_t* th_dst = reinterpret_cast<int64_t*>(pp[2]);
        th_dst[tid] = ple_hist_dev[tid];
    }
}

// Packs `verify_tokens = [root_token, draft_ids[0..k]]` and writes `pos_dev[0] = start_pos`
// directly on GPU so DFlash 2 draft and target verify CUDA graphs run back-to-back with zero
// mid-round CPU synchronization.
// Grid: 1, Block: 32.
extern "C" __global__ void qwen4_pack_verify_tokens(uint32_t root_token,
                                                    const int32_t* __restrict__ draft_ids,
                                                    uint32_t* __restrict__ verify_tokens,
                                                    int32_t* __restrict__ pos_dev,
                                                    int32_t start_pos, int k) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        verify_tokens[0] = root_token;
        pos_dev[0] = start_pos;
    } else if (tid <= k) {
        verify_tokens[tid] = static_cast<uint32_t>(draft_ids[tid - 1]);
    }
}

// Packs `verify_tokens = [root_token, *t1_ptr, tail_ids[0..tail_k]]` and writes
// `pos_dev[0] = start_pos` directly on GPU for zero-sync DMTP (MTP T1 + DFlash2 tail) verify.
// Grid: 1, Block: 32.
extern "C" __global__ void qwen4_pack_dmtp_verify_tokens(uint32_t root_token,
                                                         const uint32_t* __restrict__ t1_ptr,
                                                         const int32_t* __restrict__ tail_ids,
                                                         uint32_t* __restrict__ verify_tokens,
                                                         int32_t* __restrict__ pos_dev,
                                                         int32_t start_pos, int tail_k) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        verify_tokens[0] = root_token;
        pos_dev[0] = start_pos;
    } else if (tid == 1) {
        verify_tokens[1] = t1_ptr[0];
    } else if (tid < 2 + tail_k) {
        verify_tokens[tid] = static_cast<uint32_t>(tail_ids[tid - 2]);
    }
}

// Vectorized device argmax over `[vocab]` BF16 logits into `out_id[0]` (for greedy decode).
// Grid: 1, Block: 1024 (32 warps, uint4 8-BF16 loads).
extern "C" __global__ void qwen4_argmax_bf16(const __nv_bfloat16* __restrict__ logits,
                                             uint32_t* __restrict__ out_id, int vocab) {
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    auto consider = [&](float v, uint32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    };

    const int vec8 = vocab >> 3;
    const uint4* lv = reinterpret_cast<const uint4*>(logits);
    for (int i = tid; i < vec8; i += blockDim.x) {
        const uint4 q = lv[i];
        const uint32_t base = static_cast<uint32_t>(i << 3);
        consider(bf16_lo(q.x), base + 0);
        consider(bf16_hi(q.x), base + 1);
        consider(bf16_lo(q.y), base + 2);
        consider(bf16_hi(q.y), base + 3);
        consider(bf16_lo(q.z), base + 4);
        consider(bf16_hi(q.z), base + 5);
        consider(bf16_lo(q.w), base + 6);
        consider(bf16_hi(q.w), base + 7);
    }
    for (int i = (vec8 << 3) + tid; i < vocab; i += blockDim.x) {
        consider(bf16_to_f32(logits[i]), static_cast<uint32_t>(i));
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = s_val[lane];
        uint32_t bi = s_idx[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) out_id[0] = bi;
    }
}

// Increments `*pos_ptr += delta` on device (keeps CUDA graph capture free of H2D copies).
extern "C" __global__ void qwen4_add_i32(int32_t* __restrict__ ptr, int32_t delta) {
    ptr[0] += delta;
}

// ---------------------------------------------------------------------------
// 7. Per-row FP8-E4M3 dense weight quantization & high-bandwidth decode GEMV
// ---------------------------------------------------------------------------

// Quantizes a row-major BF16 weight `[rows, k]` into E4M3 `[rows, k]` + per-row F32 scale.
// Grid: rows, Block: 256.
extern "C" __global__ void qwen4_quantize_fp8_rows(const __nv_bfloat16* __restrict__ src,
                                                   uint8_t* __restrict__ dst_q,
                                                   float* __restrict__ dst_scale, int rows,
                                                   int k) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;

    __shared__ float s_max[8];
    const uint64_t base = static_cast<uint64_t>(r) * k;
    float amax = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(src[base + i])));
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    amax = warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_max[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float scale = s_max[0] > 0.0f ? (s_max[0] / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) dst_scale[r] = scale;
    for (int i = tid; i < k; i += blockDim.x) {
        const float v = bf16_to_f32(src[base + i]) * inv_scale;
        dst_q[base + i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

namespace {

template <bool kL2Error>
__device__ __forceinline__ void quantize_block_nvfp4_f32(const float (&x)[16], float encoder6,
                                                         float encoder4, float decoder,
                                                         float outer_scale, uint8_t* dst_v,
                                                         uint8_t* dst_s) {
    float block_max = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        block_max = fmaxf(block_max, fabsf(x[i]));
    }
    const float scale6 = siphon_quant::e4m3_round(fminf(__fmul_rn(block_max, encoder6), 448.f));
    const float scale4 = siphon_quant::e4m3_round(fminf(__fmul_rn(block_max, encoder4), 448.f));
    const float inverse6 = fminf(__fdiv_rn(1.f, __fmul_rn(scale6, decoder)), siphon_quant::kFp32Max);
    const float inverse4 = fminf(__fdiv_rn(1.f, __fmul_rn(scale4, decoder)), siphon_quant::kFp32Max);
    uint2 packed6, packed4;
    const float error6 =
        siphon_quant::fp4_candidate<kL2Error>(x, scale6, inverse6, outer_scale, packed6);
    const float error4 =
        siphon_quant::fp4_candidate<kL2Error>(x, scale4, inverse4, outer_scale, packed4);
    const bool choose4 = error4 < error6;
    const uint2 packed = choose4 ? packed4 : packed6;
    const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
    *dst_s = scale.__x;
    *reinterpret_cast<uint2*>(dst_v) = packed;
}

}  // namespace

// Quantizes BF16 routed experts `[experts, rows_per_expert, k]` into ModelOpt NVFP4 format
// (Four-Over-Six L2-optimal E2M1 pairs + E4M3 group-16 scales + per-expert F32 outer scale `s2`).
// Grid: experts, Block: 256.
extern "C" __global__ void qwen4_quantize_nvfp4_experts(const __nv_bfloat16* __restrict__ src,
                                                        uint8_t* __restrict__ dst_w,
                                                        uint8_t* __restrict__ dst_s,
                                                        float* __restrict__ dst_s2, int experts,
                                                        int rows_per_expert, int k) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= experts) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_max[8];
    const uint64_t e_elems = static_cast<uint64_t>(rows_per_expert) * k;
    const __nv_bfloat16* e_src = src + static_cast<uint64_t>(e) * e_elems;
    const uint4* src_v4 = reinterpret_cast<const uint4*>(e_src);
    const uint64_t total_v4 = e_elems >> 3;

    float amax = 0.0f;
    for (uint64_t i = tid; i < total_v4; i += 256) {
        const uint4 v = src_v4[i];
        amax = fmaxf(amax, fabsf(bf16_lo(v.x)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.x)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.y)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.y)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.z)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.z)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.w)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.w)));
    }
    amax = warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_max[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float e_amax = s_max[0];
    const float encoder =
        e_amax > 0.0f ? fminf(__fdiv_rn(1536.f, e_amax), siphon_quant::kFp32Max) : 0.0f;
    const float decoder = e_amax > 0.0f ? __fdiv_rn(1.f, encoder) : 0.0f;
    const float outer_scale = __fmul_rn(e_amax, 1.f / 1536.f);
    if (tid == 0) dst_s2[e] = outer_scale;

    const float encoder6 = __fmul_rn(encoder, 1.f / 6.f);
    const float encoder4 = __fmul_rn(encoder, 0.25f);
    const uint64_t total_blocks = e_elems >> 4;
    uint8_t* e_w = dst_w + static_cast<uint64_t>(e) * (e_elems >> 1);
    uint8_t* e_s = dst_s + static_cast<uint64_t>(e) * total_blocks;
    for (uint64_t b = tid; b < total_blocks; b += 256) {
        siphon_quant::quantize_block_nvfp4<true>(e_src + b * 16, encoder6, encoder4, decoder,
                                                 outer_scale, e_w + b * 8, e_s + b);
    }
}

// Quantizes BF16 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
// Grid: ceil(rows / 4), Block: 128 (4 warps, 1 warp per row).
extern "C" __global__ void qwen4_quantize_nvfp4_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                                          uint8_t* __restrict__ dst_w,
                                                          uint8_t* __restrict__ dst_s,
                                                          float* __restrict__ dst_s2, int rows,
                                                          int k) {
    const int r = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (r >= rows) return;
    siphon_quant::quantize_row_nvfp4<true>(
        src + static_cast<uint64_t>(r) * k, k, dst_w + static_cast<uint64_t>(r) * (k >> 1),
        dst_s + static_cast<uint64_t>(r) * (k >> 4), dst_s2 + r);
}

// Quantizes per-row FP8-E4M3 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
// Grid: ceil(rows / 4), Block: 128 (4 warps, 1 warp per row).
extern "C" __global__ void qwen4_quantize_nvfp4_rows_fp8(const uint8_t* __restrict__ src_q,
                                                         const float* __restrict__ src_s,
                                                         uint8_t* __restrict__ dst_w,
                                                         uint8_t* __restrict__ dst_s,
                                                         float* __restrict__ dst_s2, int rows,
                                                         int k) {
    const int r = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (r >= rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blocks = k >> 4;
    const float rscale = __ldg(src_s + r);
    const uint4* row_v4 = reinterpret_cast<const uint4*>(src_q + static_cast<uint64_t>(r) * k);

    float amax = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const uint4 qv = row_v4[b];
        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
            const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
            amax = fmaxf(amax, fabsf(f0.x * rscale));
            amax = fmaxf(amax, fabsf(f0.y * rscale));
            amax = fmaxf(amax, fabsf(f1.x * rscale));
            amax = fmaxf(amax, fabsf(f1.y * rscale));
        }
    }
    amax = warp_max(amax);
    const float encoder =
        amax > 0.0f ? fminf(__fdiv_rn(1536.f, amax), siphon_quant::kFp32Max) : 0.0f;
    const float decoder = amax > 0.0f ? __fdiv_rn(1.f, encoder) : 0.0f;
    const float outer_scale = __fmul_rn(amax, 1.f / 1536.f);
    if (lane == 0) dst_s2[r] = outer_scale;

    const float encoder6 = __fmul_rn(encoder, 1.f / 6.f);
    const float encoder4 = __fmul_rn(encoder, 0.25f);
    uint8_t* w_out = dst_w + static_cast<uint64_t>(r) * (k >> 1);
    uint8_t* s_out = dst_s + static_cast<uint64_t>(r) * blocks;
    for (int b = lane; b < blocks; b += 32) {
        const uint4 qv = row_v4[b];
        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        float x[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
            const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
            x[j * 4 + 0] = f0.x * rscale;
            x[j * 4 + 1] = f0.y * rscale;
            x[j * 4 + 2] = f1.x * rscale;
            x[j * 4 + 3] = f1.y * rscale;
        }
        quantize_block_nvfp4_f32<true>(x, encoder6, encoder4, decoder, outer_scale, w_out + b * 8,
                                       s_out + b);
    }
}

// High-bandwidth PDL 1-row NVFP4 draft/target LM head (`K = 2048`) emitting per-16-row tile
// `(max_logit, argmax_idx, sum_exp)` partials. Supports full vocab (`head_limit == vocab`) or
// two-range shortlist `[0..head_limit) U [tail_start..vocab)` for fast MTP drafting with zero
// extra VRAM (e.g. top-64K BPE merges + Qwen 4 special tokens `[248000..248320)`).
// Grid: ceil(head_limit / 16) + ceil((vocab - tail_start) / 16), Block: 256.

// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) writing L2-resident compact BF16 logits
// (`[tiles * 16]`) and per-16-row tile maxima (`partial_vals[tile]`) for single-CTA coupled
// Gumbel-max sampling (`qwen4_sample_compact_1row`). Supports full vocab (`head_limit == vocab`)
// or two-range shortlist `[0..head_limit) U [tail_start..vocab)`.
// Grid: ceil(head_limit / 16) + ceil((vocab - tail_start) / 16), Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_lm_head_nvfp4_logits_1row(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ s2, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ compact_logits, float* __restrict__ partial_vals, int vocab,
    int head_limit, int tail_start) {
    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int head_tiles = (head_limit + 15) >> 4;
    const bool in_head = tile < head_tiles;
    const int row_base = in_head ? (tile * 16) : (tail_start + (tile - head_tiles) * 16);
    const int row_end = in_head ? head_limit : vocab;
    const int r0 = row_base + warp * 2;
    const int r1 = r0 + 1;
    const bool valid0 = r0 < row_end;
    const bool valid1 = r1 < row_end;
    const uint64_t c0 = static_cast<uint64_t>(min(r0, row_end - 1));
    const uint64_t c1 = static_cast<uint64_t>(min(r1, row_end - 1));

    // Preload all 4 uint4 evict-first weight chunks + scales before `pdl_wait()` (read-only).
    const uint64_t pol = siphon_ptx::evict_first_policy();
    const uint4* w0p = reinterpret_cast<const uint4*>(weight + c0 * 1024);
    const uint4* w1p = reinterpret_cast<const uint4*>(weight + c1 * 1024);
    const uint16_t* s0p = reinterpret_cast<const uint16_t*>(scales + c0 * 128);
    const uint16_t* s1p = reinterpret_cast<const uint16_t*>(scales + c1 * 128);

    const uint4 w0a = load_weight_u4_evict(w0p + lane, pol);
    const uint4 w0b = load_weight_u4_evict(w0p + lane + 32, pol);
    const uint4 w1a = load_weight_u4_evict(w1p + lane, pol);
    const uint4 w1b = load_weight_u4_evict(w1p + lane + 32, pol);
    const uint16_t sc0a = __ldg(s0p + lane);
    const uint16_t sc0b = __ldg(s0p + lane + 32);
    const uint16_t sc1a = __ldg(s1p + lane);
    const uint16_t sc1b = __ldg(s1p + lane + 32);
    const float s2_0 = __ldg(s2 + c0);
    const float s2_1 = __ldg(s2 + c1);
    asm volatile("" : : "r"(w0a.x), "r"(w0b.x), "r"(w1a.x), "r"(w1b.x), "f"(s2_0), "f"(s2_1));

    pdl_wait();
    pdl_trigger();

    __shared__ __align__(16) uint32_t sx[1024];  // 2048 bf16 = 4 KiB
    __shared__ float s_logit[16];
    reinterpret_cast<uint4*>(sx)[tid] = reinterpret_cast<const uint4*>(x)[tid];
    __syncthreads();

    const int g0 = lane * 2;
    const int g1 = (lane + 32) * 2;
    float acc0 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w0a.x, w0a.y), e4m3_to_f32(sc0a & 0xffu), 0.0f);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w0a.z, w0a.w), e4m3_to_f32(sc0a >> 8), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w0b.x, w0b.y), e4m3_to_f32(sc0b & 0xffu), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w0b.z, w0b.w), e4m3_to_f32(sc0b >> 8), acc0);

    float acc1 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w1a.x, w1a.y), e4m3_to_f32(sc1a & 0xffu), 0.0f);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w1a.z, w1a.w), e4m3_to_f32(sc1a >> 8), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w1b.x, w1b.y), e4m3_to_f32(sc1b & 0xffu), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w1b.z, w1b.w), e4m3_to_f32(sc1b >> 8), acc1);

    const float v0 = valid0 ? (warp_sum(acc0) * s2_0) : -INFINITY;
    const float v1 = valid1 ? (warp_sum(acc1) * s2_1) : -INFINITY;
    if (lane == 0) {
        s_logit[warp * 2] = v0;
        s_logit[warp * 2 + 1] = v1;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const float lv = s_logit[lane];
        compact_logits[tile * 16 + lane] = f32_to_bf16(lv);
        float bv = lv;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            bv = fmaxf(bv, __shfl_xor_sync(0xffffu, bv, offset));
        }
        if (lane == 0) {
            partial_vals[tile] = bv;
        }
    }
}

// Single-CTA PDL coupled Gumbel-max sampler over compact L2-resident BF16 logits emitted by
// `qwen4_lm_head_nvfp4_logits_1row`. Prunes >98.5% of tiles using `partial_vals[tile]`, runs
// an in-SMEM 2048-bin histogram for `temperature / top_k / top_p / min_p`, and draws using the
// exact `race.cuh` exponential race (`x_i / T - ln E_i`) coupled to `sample_pos_dev[0]`.
// Grid: 1, Block: 512.
extern "C" __global__ __launch_bounds__(512, 1) void qwen4_sample_compact_1row(
    const __nv_bfloat16* compact_logits, const float* partial_vals,
    const int* cand_ids, const race::DraftRace* race_cfg, const int* sample_pos_dev,
    uint32_t* __restrict__ out_id, float* __restrict__ out_conf, int tiles, int vocab,
    int head_limit, int tail_start, int cand_count) {
    constexpr int kBins = 2048;
    constexpr float kMaxDist = 16.0f;
    constexpr float kBinScale = 128.0f;  // 2048 / 16.0
    constexpr int kMaxSurvTiles = 1024;

    __shared__ uint32_t s_count[kBins];
    __shared__ float s_prob[kBins];
    __shared__ int s_tiles[kMaxSurvTiles];
    __shared__ float s_warp_f[16];
    __shared__ int s_warp_i[16];
    __shared__ float s_warp_l[16];
    __shared__ float s_gmax;
    __shared__ float s_total_se;
    __shared__ int s_n_tiles;
    __shared__ int s_cutoff_bin;
    __shared__ race::DraftRace s_race;
    __shared__ unsigned s_pos;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    if (tid == 0) {
        s_race = *race_cfg;
        s_pos = static_cast<unsigned>(max(sample_pos_dev[0], 0));
        s_n_tiles = 0;
    }
    for (int b = tid; b < kBins; b += 512) {
        s_count[b] = 0u;
        s_prob[b] = 0.0f;
    }

    // Pass 1: global max across tile maxima (`partial_vals[0..tiles)`).
    float tmax = -INFINITY;
    for (int t = tid; t < tiles; t += 512) {
        tmax = fmaxf(tmax, partial_vals[t]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, offset));
    }
    if (lane == 0) s_warp_f[warp] = tmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? s_warp_f[lane] : -INFINITY;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
        }
        if (lane == 0) s_gmax = m;
    }
    __syncthreads();

    const float gmax = s_gmax;
    const float temp = fmaxf(s_race.temperature, 1e-5f);
    const float inv_t = 1.0f / temp;
    float cut = gmax - kMaxDist * temp;
    if (s_race.min_p > 0.0f) {
        cut = fmaxf(cut, gmax + temp * logf(s_race.min_p));
    }

    // Pass 2: gather tiles whose max logit reaches `cut`.
    for (int t = tid; t < tiles; t += 512) {
        if (partial_vals[t] >= cut) {
            const int slot = atomicAdd(&s_n_tiles, 1);
            if (slot < kMaxSurvTiles) {
                s_tiles[slot] = t;
            }
        }
    }
    __syncthreads();

    // Pass 2b (cold path): when many tiles survive (`s_n_tiles > 64`), tighten `cut` via a fast
    // 256-bin coarse tile-max histogram so flat distributions never overflow `kMaxSurvTiles` and
    // `top_k > 0` prunes redundant tiles before Pass 3/4.
    if (s_n_tiles > 64 && (s_race.top_k > 0 || s_n_tiles > kMaxSurvTiles)) {
        constexpr int kCoarseBins = 256;
        constexpr float kCoarseScale = 16.0f;  // 256 / 16.0
        for (int t = tid; t < tiles; t += 512) {
            const float pv = partial_vals[t];
            if (pv >= cut) {
                const float dist = fmaxf((gmax - pv) * inv_t, 0.0f);
                const int bin = min(static_cast<int>(dist * kCoarseScale), kCoarseBins - 1);
                atomicAdd(&s_count[bin], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int b_cut = kCoarseBins - 1;
            uint32_t cum = 0u;
            if (s_race.top_k > 0) {
                const uint32_t tk = static_cast<uint32_t>(s_race.top_k);
                for (int b = 0; b < kCoarseBins; ++b) {
                    cum += s_count[b];
                    if (cum >= tk) {
                        b_cut = b;
                        break;
                    }
                }
            }
            if (s_n_tiles > kMaxSurvTiles) {
                uint32_t cum_cap = 0u;
                int b_cap = 0;
                for (int b = 0; b < kCoarseBins; ++b) {
                    if (cum_cap + s_count[b] > static_cast<uint32_t>(kMaxSurvTiles)) {
                        b_cap = (b > 0) ? (b - 1) : 0;
                        break;
                    }
                    cum_cap += s_count[b];
                    b_cap = b;
                }
                if (b_cap < b_cut) b_cut = b_cap;
            }
            s_cutoff_bin = b_cut;
            s_n_tiles = 0;
        }
        __syncthreads();
        const int b_cut = s_cutoff_bin;
        if (b_cut < kCoarseBins - 2) {
            const int pad = (s_race.top_k > 0) ? 2 : 1;
            cut = fmaxf(cut, gmax - (static_cast<float>(b_cut + pad) / kCoarseScale) * temp);
        }
        if (tid < kCoarseBins) {
            s_count[tid] = 0u;
        }
        __syncthreads();
        for (int t = tid; t < tiles; t += 512) {
            if (partial_vals[t] >= cut) {
                const int slot = atomicAdd(&s_n_tiles, 1);
                if (slot < kMaxSurvTiles) {
                    s_tiles[slot] = t;
                }
            }
        }
        __syncthreads();
    }

    const bool use_tile_list = (s_n_tiles <= kMaxSurvTiles);
    const int active_tiles = use_tile_list ? s_n_tiles : tiles;
    const int head_tiles = (head_limit + 15) >> 4;
    const int total_slots = active_tiles * 16;

    auto resolve_id = [&](int tile_idx, int sub) -> int {
        if (cand_ids != nullptr) {
            const int pos = tile_idx * 16 + sub;
            if (pos >= cand_count) return -1;
            const int id = cand_ids[pos];
            return (id >= 0 && id < vocab) ? id : -1;
        }
        const bool in_head = tile_idx < head_tiles;
        const int id =
            in_head ? (tile_idx * 16 + sub) : (tail_start + (tile_idx - head_tiles) * 16 + sub);
        const int row_end = in_head ? head_limit : vocab;
        return (id < row_end) ? id : -1;
    };

    // Pass 3: build 2048-bin histogram over surviving tokens + exact total `sum_exp`.
    float local_se = 0.0f;
    for (int s = tid; s < total_slots; s += 512) {
        const int tile_idx = use_tile_list ? s_tiles[s >> 4] : (s >> 4);
        const int sub = s & 15;
        const int orig_id = resolve_id(tile_idx, sub);
        if (orig_id < 0) continue;
        const float lv = bf16_to_f32(compact_logits[tile_idx * 16 + sub]);
        if (lv >= cut && isfinite(lv)) {
            const float dist = fmaxf((gmax - lv) * inv_t, 0.0f);
            const float w = expf(-dist);
            local_se += w;
            const int bin = min(static_cast<int>(dist * kBinScale), kBins - 1);
            atomicAdd(&s_count[bin], 1u);
            atomicAdd(&s_prob[bin], w);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_se += __shfl_xor_sync(0xffffffffu, local_se, offset);
    }
    if (lane == 0) s_warp_f[warp] = local_se;
    // 2-level 16-warp parallel prefix scan over 2048 bins (each warp sums 128 bins).
    uint32_t w_cnt = 0u;
    float w_prb = 0.0f;
    const int bin_base = warp * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = bin_base + j * 32 + lane;
        w_cnt += s_count[b];
        w_prb += s_prob[b];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        w_cnt += __shfl_xor_sync(0xffffffffu, w_cnt, offset);
        w_prb += __shfl_xor_sync(0xffffffffu, w_prb, offset);
    }
    if (lane == 0) {
        s_warp_i[warp] = static_cast<int>(w_cnt);
        s_warp_l[warp] = w_prb;
    }
    __syncthreads();
    if (warp == 0) {
        float se = (lane < 16) ? s_warp_f[lane] : 0.0f;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            se += __shfl_xor_sync(0xffffffffu, se, offset);
        }
        if (lane == 0) {
            const float total_se = fmaxf(se, 1e-30f);
            s_total_se = total_se;

            const uint32_t tk = (s_race.top_k > 0) ? static_cast<uint32_t>(s_race.top_k) : 0u;
            const bool use_tp = (s_race.top_p > 0.0f && s_race.top_p < 1.0f);
            const float tp_target = s_race.top_p * total_se;
            int cut_bin = kBins - 1;
            uint32_t cum_c = 0u;
            float cum_p = 0.0f;
            int hit_w = -1;
            for (int w = 0; w < 16; ++w) {
                const uint32_t wc = static_cast<uint32_t>(s_warp_i[w]);
                const float wp = s_warp_l[w];
                if ((tk > 0u && cum_c + wc >= tk) || (use_tp && cum_p + wp >= tp_target)) {
                    hit_w = w;
                    break;
                }
                cum_c += wc;
                cum_p += wp;
            }
            if (hit_w >= 0) {
                const int b0 = hit_w * 128;
                const int b1 = b0 + 128;
                for (int b = b0; b < b1; ++b) {
                    cum_c += s_count[b];
                    cum_p += s_prob[b];
                    if ((tk > 0u && cum_c >= tk) || (use_tp && cum_p >= tp_target)) {
                        cut_bin = b;
                        break;
                    }
                }
            }
            s_cutoff_bin = cut_bin;
        }
    }
    __syncthreads();

    // Pass 4: coupled Gumbel-max exponential race over filtered survivors.
    const int cutoff_bin = s_cutoff_bin;
    const unsigned long long key = race::draw_key(s_race.seed_lo, s_race.seed_hi, s_pos);
    float best_score = -INFINITY;
    int best_id = INT_MAX;
    float best_logit = -INFINITY;

    for (int s = tid; s < total_slots; s += 512) {
        const int tile_idx = use_tile_list ? s_tiles[s >> 4] : (s >> 4);
        const int sub = s & 15;
        const int orig_id = resolve_id(tile_idx, sub);
        if (orig_id < 0) continue;
        const float lv = bf16_to_f32(compact_logits[tile_idx * 16 + sub]);
        if (lv >= cut && isfinite(lv)) {
            const float dist = fmaxf((gmax - lv) * inv_t, 0.0f);
            const int bin = min(static_cast<int>(dist * kBinScale), kBins - 1);
            if (bin <= cutoff_bin) {
                const float score = lv * inv_t + race::race_boost(key, orig_id);
                if (siphon_ptx::argmax_better(score, orig_id, best_score, best_id)) {
                    best_score = score;
                    best_id = orig_id;
                    best_logit = lv;
                }
            }
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float os = __shfl_xor_sync(0xffffffffu, best_score, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_id, offset);
        const float ol = __shfl_xor_sync(0xffffffffu, best_logit, offset);
        if (siphon_ptx::argmax_better(os, oi, best_score, best_id)) {
            best_score = os;
            best_id = oi;
            best_logit = ol;
        }
    }
    if (lane == 0) {
        s_warp_f[warp] = best_score;
        s_warp_i[warp] = best_id;
        s_warp_l[warp] = best_logit;
    }
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < 16) ? s_warp_f[lane] : -INFINITY;
        int bi = (lane < 16) ? s_warp_i[lane] : INT_MAX;
        float bl = (lane < 16) ? s_warp_l[lane] : -INFINITY;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bs, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, offset);
            if (siphon_ptx::argmax_better(os, oi, bs, bi)) {
                bs = os;
                bi = oi;
                bl = ol;
            }
        }
        if (lane == 0) {
            out_id[0] = (bi == INT_MAX) ? 0u : static_cast<uint32_t>(bi);
            if (out_conf != nullptr) {
                const float prob =
                    isfinite(bl) ? (expf(-fmaxf((gmax - bl) * inv_t, 0.0f)) / s_total_se) : 0.0f;
                out_conf[0] = prob;
            }
        }
    }
}

// ============================================================================
// FlashHead: clustered draft LM head (spherical K-means tile selection +
// coalesced 16-row NVFP4 GEMV over top-scored semantic clusters).
// ============================================================================

// Load-time helper: dequantizes NVFP4 `[rows, 2048]` rows into unit-L2-normalized BF16 rows
// for GPU spherical K-means clustering. Grid: `rows`, Block: 256.
extern "C" __global__ void qwen4_dequant_nvfp4_unit_rows(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ s2, __nv_bfloat16* __restrict__ out_unit, int rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 2048 elements = 128 NVFP4 blocks of 16. 256 threads -> each thread handles 8 elements
    // (half a block: 4 bytes = 1 uint32_t).
    const int block_idx = tid >> 1;  // 0..127
    const int half_sel = tid & 1;    // 0: elems 0..7, 1: elems 8..15
    const uint64_t r64 = static_cast<uint64_t>(row);
    const uint32_t packed =
        reinterpret_cast<const uint32_t*>(weight + r64 * 1024 + block_idx * 8)[half_sel];
    const uint8_t sc_byte = scales[r64 * 128 + block_idx];
    const float scale = e4m3_to_f32(sc_byte) * s2[row];

    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = static_cast<uint8_t>((packed >> (j * 8)) & 0xffu);
        const float2 p = e2m1x2_to_float2(b);
        vals[j * 2] = p.x * scale;
        vals[j * 2 + 1] = p.y * scale;
        sq = fmaf(vals[j * 2], vals[j * 2], sq);
        sq = fmaf(vals[j * 2 + 1], vals[j * 2 + 1], sq);
    }

    __shared__ float s_sq[8];
    sq = warp_sum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, off);
        }
        if (lane == 0) s_sq[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();

    const float inv_norm = s_sq[0];
    __nv_bfloat16* dst = out_unit + r64 * 2048 + tid * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[j] = f32_to_bf16(vals[j] * inv_norm);
    }
}

// Load-time helper: L2-normalizes BF16 `[rows, 2048]` rows into unit-norm BF16 rows.
// Grid: `rows`, Block: 256.
extern "C" __global__ void qwen4_unit_norm_bf16_rows(const __nv_bfloat16* __restrict__ src,
                                                     __nv_bfloat16* __restrict__ out_unit,
                                                     int rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t r64 = static_cast<uint64_t>(row);

    const uint4 raw = reinterpret_cast<const uint4*>(src + r64 * 2048)[tid];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vals[j * 2] = bf16_lo(words[j]);
        vals[j * 2 + 1] = bf16_hi(words[j]);
        sq = fmaf(vals[j * 2], vals[j * 2], sq);
        sq = fmaf(vals[j * 2 + 1], vals[j * 2 + 1], sq);
    }
    __shared__ float s_sq[8];
    sq = warp_sum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, off);
        }
        if (lane == 0) s_sq[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    const float inv_norm = s_sq[0];
    uint4 out_v;
    out_v.x = pack_bf16x2_f32(vals[0] * inv_norm, vals[1] * inv_norm);
    out_v.y = pack_bf16x2_f32(vals[2] * inv_norm, vals[3] * inv_norm);
    out_v.z = pack_bf16x2_f32(vals[4] * inv_norm, vals[5] * inv_norm);
    out_v.w = pack_bf16x2_f32(vals[6] * inv_norm, vals[7] * inv_norm);
    reinterpret_cast<uint4*>(out_unit + r64 * 2048)[tid] = out_v;
}

// Single-CTA PDL cluster selector for FlashHead: sorts `num_clusters <= 2048` centroid dot
// products descending via in-SMEM bitonic sort and emits physical tile indices into
// `active_tiles[0..budget_tiles)` until the fixed tile budget is filled.
// Grid: 1, Block: 256.
// Fast 1-CTA PDL FlashHead tile selector (~3 us vs 28 us 2048-element bitonic sort):
// uses a 256-bin score histogram over `centroid_scores[0..num_clusters)` to accept all clusters
// strictly above the tile-budget cutoff bin in O(1) barriers without sorting, then sorts only the
// small boundary bin (`b_cut`) by score so tile selection matches exact top-scored clusters.
// Grid: 1, Block: 256.
extern "C" __global__ __launch_bounds__(256, 1) void qwen4_flashhead_pick_tiles(
    const __nv_bfloat16* centroid_scores, const int* cluster_tile_start,
    const int* cluster_tile_count, int* __restrict__ active_tiles, int num_clusters,
    int budget_tiles) {
    constexpr int kMaxC = 2048;
    constexpr int kBins = 256;
    __shared__ float s_val[kMaxC];
    __shared__ uint16_t s_cnt[kMaxC];
    __shared__ uint16_t s_tstart[kMaxC];
    __shared__ uint8_t s_bin[kMaxC];
    __shared__ int s_bin_tiles[kBins];
    __shared__ int s_out_start[kMaxC];
    __shared__ uint16_t s_out_cnt[kMaxC];
    __shared__ int s_out_tbase[kMaxC];
    __shared__ float s_wmax[8];
    __shared__ float s_wmin[8];
    __shared__ int s_cut_bin;
    __shared__ int s_picked_above;
    __shared__ int s_bnd_n;
    __shared__ int s_picked_total;
    __shared__ uint16_t s_bnd_cid[kMaxC];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    // Pass 1: load finite scores + tile counts + tile starts in parallel and find `[min_v, max_v]`.
    s_bin_tiles[tid] = 0;
    float lmax = -INFINITY;
    float lmin = INFINITY;
    for (int i = tid; i < num_clusters; i += 256) {
        const float v = bf16_to_f32(centroid_scores[i]);
        const bool ok = isfinite(v);
        s_val[i] = ok ? v : -INFINITY;
        s_cnt[i] = static_cast<uint16_t>(cluster_tile_count[i]);
        s_tstart[i] = static_cast<uint16_t>(cluster_tile_start[i]);
        if (ok) {
            lmax = fmaxf(lmax, v);
            lmin = fminf(lmin, v);
        }
    }
    lmax = warp_max(lmax);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
    }
    if (lane == 0) {
        s_wmax[warp] = lmax;
        s_wmin[warp] = lmin;
    }
    __syncthreads();
    if (warp == 0) {
        float gmax = (lane < 8) ? s_wmax[lane] : -INFINITY;
        float gmin = (lane < 8) ? s_wmin[lane] : INFINITY;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
            gmin = fminf(gmin, __shfl_xor_sync(0xffffffffu, gmin, off));
        }
        if (lane == 0) {
            s_wmax[0] = gmax;
            s_wmin[0] = gmin;
            s_picked_above = 0;
            s_bnd_n = 0;
        }
    }
    __syncthreads();

    // Pass 2: 256-bin descending tile-count histogram (`bin = 0` is highest score).
    const float gmax = s_wmax[0];
    const float gmin = s_wmin[0];
    const float span = fmaxf(gmax - gmin, 1e-6f);
    const float inv_span = static_cast<float>(kBins - 1) / span;
    for (int i = tid; i < num_clusters; i += 256) {
        const float v = s_val[i];
        const int b = isfinite(v) ? min(max(static_cast<int>((gmax - v) * inv_span), 0), kBins - 1)
                                  : (kBins - 1);
        s_bin[i] = static_cast<uint8_t>(b);
        atomicAdd(&s_bin_tiles[b], static_cast<int>(s_cnt[i]));
    }
    __syncthreads();

    // Pass 3: 8-warp parallel prefix sum over 256 bins to find exact cutoff bin `s_cut_bin`.
    int bt = s_bin_tiles[tid];
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, bt, off);
        if (lane >= off) bt += up;
    }
    if (lane == 31) s_out_start[warp] = bt;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? s_out_start[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_out_start[lane] = ws;
    }
    __syncthreads();
    const int cum_bin = bt + ((warp > 0) ? s_out_start[warp - 1] : 0);
    s_bin_tiles[tid] = cum_bin;
    __syncthreads();
    // Parallel first-bin >= budget_tiles across all 256 threads (1 ballot per warp).
    {
        const uint32_t ge_mask = __ballot_sync(0xffffffffu, cum_bin >= budget_tiles);
        if (lane == 0) {
            s_out_start[warp] = (ge_mask != 0u) ? (warp * 32 + __ffs(static_cast<int>(ge_mask)) - 1)
                                                : kBins;
        }
    }
    __syncthreads();
    if (warp == 0) {
        int bmin = (lane < 8) ? s_out_start[lane] : kBins;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bmin = min(bmin, __shfl_xor_sync(0xffffffffu, bmin, off));
        }
        if (lane == 0) {
            s_cut_bin = min(bmin, kBins - 1);
        }
    }
    __syncthreads();

    // Pass 4: compact strictly-above clusters (`bin < cut_b`) and boundary clusters (`bin == cut_b`).
    const int cut_b = s_cut_bin;
    for (int i = tid; i < num_clusters; i += 256) {
        const int b = static_cast<int>(s_bin[i]);
        if (b < cut_b) {
            const int idx = atomicAdd(&s_picked_above, 1);
            s_out_tbase[idx] = i;
        } else if (b == cut_b) {
            const int idx = atomicAdd(&s_bnd_n, 1);
            s_bnd_cid[idx] = static_cast<uint16_t>(i);
        }
    }
    __syncthreads();

    // Pass 5: lane 0 computes prefix offsets for strictly-above clusters from SMEM `s_tstart`,
    // then greedily picks highest-scored boundary clusters until `budget_tiles` is filled.
    if (tid == 0) {
        const int n_above = s_picked_above;
        const int n_bnd = s_bnd_n;
        int acc = 0;
        int picked = 0;
        for (int i = 0; i < n_above && acc < budget_tiles; ++i) {
            const int cid = s_out_tbase[i];
            const int cnt = static_cast<int>(s_cnt[cid]);
            const int take = min(cnt, budget_tiles - acc);
            s_out_start[picked] = acc;
            s_out_cnt[picked] = static_cast<uint16_t>(take);
            s_out_tbase[picked] = static_cast<int>(s_tstart[cid]);
            acc += take;
            picked += 1;
        }
        // Selection-pick top boundary clusters until budget is filled (typically 1–8 clusters).
        for (int pick = 0; pick < n_bnd && acc < budget_tiles; ++pick) {
            int best_j = pick;
            int best_c = static_cast<int>(s_bnd_cid[pick]);
            float best_v = s_val[best_c];
            for (int j = pick + 1; j < n_bnd; ++j) {
                const int cj = static_cast<int>(s_bnd_cid[j]);
                const float vj = s_val[cj];
                if (vj > best_v || (vj == best_v && cj < best_c)) {
                    best_v = vj;
                    best_c = cj;
                    best_j = j;
                }
            }
            if (best_j != pick) {
                const uint16_t tmp = s_bnd_cid[pick];
                s_bnd_cid[pick] = static_cast<uint16_t>(best_c);
                s_bnd_cid[best_j] = tmp;
            }
            const int cnt = static_cast<int>(s_cnt[best_c]);
            const int take = min(cnt, budget_tiles - acc);
            s_out_start[picked] = acc;
            s_out_cnt[picked] = static_cast<uint16_t>(take);
            s_out_tbase[picked] = static_cast<int>(s_tstart[best_c]);
            acc += take;
            picked += 1;
        }
        s_picked_total = picked;
    }
    __syncthreads();

    const int picked = s_picked_total;
    for (int t = tid; t < budget_tiles; t += 256) {
        int lo = 0;
        int hi = picked - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (s_out_start[mid] <= t) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const int offset = t - s_out_start[lo];
        active_tiles[t] =
            (lo < picked && offset < static_cast<int>(s_out_cnt[lo])) ? (s_out_tbase[lo] + offset) : -1;
    }
}

// Fused PDL 1-row NVFP4 FlashHead LM head (`K = 2048`) + per-16-row tile argmax + `sum_exp`.
// Each CTA reads one selected cluster tile `phys_tile = active_tiles[blockIdx.x]`, looks up the
// 16 original vocab row IDs in `vocab_id_perm[phys_tile * 16 .. +16)`, and executes coalesced
// 512-byte warp loads against the unpermuted NVFP4 `lm_head`.
// Grid: `budget_tiles`, Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_lm_head_nvfp4_flashhead_argmax_1row(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ s2, const __nv_bfloat16* x, const int* active_tiles,
    const int* vocab_id_perm, float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs, float* __restrict__ partial_vals2,
    int* __restrict__ partial_idxs2, float* __restrict__ partial_sum_exp, int vocab) {
    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    const int phys_tile = active_tiles[tile];
    if (phys_tile < 0) {
        if (tid == 0) {
            partial_vals[tile] = -INFINITY;
            partial_idxs[tile] = INT_MAX;
            if (partial_vals2 != nullptr) {
                partial_vals2[tile] = -INFINITY;
                partial_idxs2[tile] = INT_MAX;
            }
            if (partial_sum_exp != nullptr) partial_sum_exp[tile] = 0.0f;
        }
        return;
    }

    const int perm_base = phys_tile * 16;
    const int r0 = vocab_id_perm[perm_base + warp * 2];
    const int r1 = vocab_id_perm[perm_base + warp * 2 + 1];
    const bool valid0 = (r0 >= 0 && r0 < vocab);
    const bool valid1 = (r1 >= 0 && r1 < vocab);
    const uint64_t c0 = static_cast<uint64_t>(valid0 ? r0 : 0);
    const uint64_t c1 = static_cast<uint64_t>(valid1 ? r1 : 0);

    __shared__ __align__(16) uint32_t sx[1024];  // 2048 bf16 = 4 KiB
    __shared__ float s_logit[16];
    __shared__ int s_id[16];
    reinterpret_cast<uint4*>(sx)[tid] = reinterpret_cast<const uint4*>(x)[tid];
    __syncthreads();

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const uint4* w0p = reinterpret_cast<const uint4*>(weight + c0 * 1024);
    const uint4* w1p = reinterpret_cast<const uint4*>(weight + c1 * 1024);
    const uint16_t* s0p = reinterpret_cast<const uint16_t*>(scales + c0 * 128);
    const uint16_t* s1p = reinterpret_cast<const uint16_t*>(scales + c1 * 128);

    const uint4 w0a = load_weight_u4_evict(w0p + lane, pol);
    const uint4 w0b = load_weight_u4_evict(w0p + lane + 32, pol);
    const uint4 w1a = load_weight_u4_evict(w1p + lane, pol);
    const uint4 w1b = load_weight_u4_evict(w1p + lane + 32, pol);
    const uint16_t sc0a = __ldg(s0p + lane);
    const uint16_t sc0b = __ldg(s0p + lane + 32);
    const uint16_t sc1a = __ldg(s1p + lane);
    const uint16_t sc1b = __ldg(s1p + lane + 32);
    const float s2_0 = __ldg(s2 + c0);
    const float s2_1 = __ldg(s2 + c1);

    const int g0 = lane * 2;
    const int g1 = (lane + 32) * 2;
    float acc0 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w0a.x, w0a.y), e4m3_to_f32(sc0a & 0xffu), 0.0f);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w0a.z, w0a.w), e4m3_to_f32(sc0a >> 8), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w0b.x, w0b.y), e4m3_to_f32(sc0b & 0xffu), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w0b.z, w0b.w), e4m3_to_f32(sc0b >> 8), acc0);

    float acc1 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w1a.x, w1a.y), e4m3_to_f32(sc1a & 0xffu), 0.0f);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w1a.z, w1a.w), e4m3_to_f32(sc1a >> 8), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w1b.x, w1b.y), e4m3_to_f32(sc1b & 0xffu), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w1b.z, w1b.w), e4m3_to_f32(sc1b >> 8), acc1);

    const float v0 = valid0 ? (warp_sum(acc0) * s2_0) : -INFINITY;
    const float v1 = valid1 ? (warp_sum(acc1) * s2_1) : -INFINITY;
    if (lane == 0) {
        s_logit[warp * 2] = v0;
        s_logit[warp * 2 + 1] = v1;
        s_id[warp * 2] = valid0 ? r0 : INT_MAX;
        s_id[warp * 2 + 1] = valid1 ? r1 : INT_MAX;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const float lv = s_logit[lane];
        const int idx = s_id[lane];
        float bv = lv;
        int bi = idx;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffu, bv, offset);
            const int oi = __shfl_xor_sync(0xffffu, bi, offset);
            if (siphon_ptx::argmax_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const float tile_max = __shfl_sync(0xffffu, bv, 0);
        const int best_i = __shfl_sync(0xffffu, bi, 0);
        if (partial_vals2 != nullptr) {
            float bv2 = (idx != best_i && idx != INT_MAX) ? lv : -INFINITY;
            int bi2 = (idx != best_i && idx != INT_MAX) ? idx : INT_MAX;
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffu, bv2, offset);
                const int oi = __shfl_xor_sync(0xffffu, bi2, offset);
                if (siphon_ptx::argmax_better(ov, oi, bv2, bi2)) {
                    bv2 = ov;
                    bi2 = oi;
                }
            }
            if (lane == 0) {
                partial_vals2[tile] = bv2;
                partial_idxs2[tile] = bi2;
            }
        }
        if (partial_sum_exp != nullptr) {
            float se = (idx != INT_MAX) ? expf(lv - tile_max) : 0.0f;
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                se += __shfl_xor_sync(0xffffu, se, offset);
            }
            if (lane == 0) {
                partial_vals[tile] = tile_max;
                partial_idxs[tile] = bi;
                partial_sum_exp[tile] = se;
            }
        } else if (lane == 0) {
            partial_vals[tile] = tile_max;
            partial_idxs[tile] = bi;
        }
    }
}

// Fused PDL 1-row NVFP4 FlashHead LM head (`K = 2048`) writing compact BF16 logits +
// original vocab IDs (`cand_ids`) + per-tile max (`partial_vals`) for `qwen4_sample_compact_1row`.
// Grid: `budget_tiles`, Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_lm_head_nvfp4_flashhead_logits_1row(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ s2, const __nv_bfloat16* x, const int* active_tiles,
    const int* vocab_id_perm, __nv_bfloat16* __restrict__ compact_logits,
    int* __restrict__ cand_ids, float* __restrict__ partial_vals, int vocab) {
    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    const int phys_tile = active_tiles[tile];
    if (phys_tile < 0) {
        if (warp == 0 && lane < 16) {
            compact_logits[tile * 16 + lane] = f32_to_bf16(-INFINITY);
            cand_ids[tile * 16 + lane] = -1;
            if (lane == 0) partial_vals[tile] = -INFINITY;
        }
        return;
    }

    const int perm_base = phys_tile * 16;
    const int r0 = vocab_id_perm[perm_base + warp * 2];
    const int r1 = vocab_id_perm[perm_base + warp * 2 + 1];
    const bool valid0 = (r0 >= 0 && r0 < vocab);
    const bool valid1 = (r1 >= 0 && r1 < vocab);
    const uint64_t c0 = static_cast<uint64_t>(valid0 ? r0 : 0);
    const uint64_t c1 = static_cast<uint64_t>(valid1 ? r1 : 0);

    __shared__ __align__(16) uint32_t sx[1024];
    __shared__ float s_logit[16];
    __shared__ int s_id[16];
    reinterpret_cast<uint4*>(sx)[tid] = reinterpret_cast<const uint4*>(x)[tid];
    __syncthreads();

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const uint4* w0p = reinterpret_cast<const uint4*>(weight + c0 * 1024);
    const uint4* w1p = reinterpret_cast<const uint4*>(weight + c1 * 1024);
    const uint16_t* s0p = reinterpret_cast<const uint16_t*>(scales + c0 * 128);
    const uint16_t* s1p = reinterpret_cast<const uint16_t*>(scales + c1 * 128);

    const uint4 w0a = load_weight_u4_evict(w0p + lane, pol);
    const uint4 w0b = load_weight_u4_evict(w0p + lane + 32, pol);
    const uint4 w1a = load_weight_u4_evict(w1p + lane, pol);
    const uint4 w1b = load_weight_u4_evict(w1p + lane + 32, pol);
    const uint16_t sc0a = __ldg(s0p + lane);
    const uint16_t sc0b = __ldg(s0p + lane + 32);
    const uint16_t sc1a = __ldg(s1p + lane);
    const uint16_t sc1b = __ldg(s1p + lane + 32);
    const float s2_0 = __ldg(s2 + c0);
    const float s2_1 = __ldg(s2 + c1);

    const int g0 = lane * 2;
    const int g1 = (lane + 32) * 2;
    float acc0 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w0a.x, w0a.y), e4m3_to_f32(sc0a & 0xffu), 0.0f);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w0a.z, w0a.w), e4m3_to_f32(sc0a >> 8), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w0b.x, w0b.y), e4m3_to_f32(sc0b & 0xffu), acc0);
    acc0 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w0b.z, w0b.w), e4m3_to_f32(sc0b >> 8), acc0);

    float acc1 = fmaf(dot16_e2m1_bf16(&sx[g0 * 8], w1a.x, w1a.y), e4m3_to_f32(sc1a & 0xffu), 0.0f);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g0 + 1) * 8], w1a.z, w1a.w), e4m3_to_f32(sc1a >> 8), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[g1 * 8], w1b.x, w1b.y), e4m3_to_f32(sc1b & 0xffu), acc1);
    acc1 = fmaf(dot16_e2m1_bf16(&sx[(g1 + 1) * 8], w1b.z, w1b.w), e4m3_to_f32(sc1b >> 8), acc1);

    const float v0 = valid0 ? (warp_sum(acc0) * s2_0) : -INFINITY;
    const float v1 = valid1 ? (warp_sum(acc1) * s2_1) : -INFINITY;
    if (lane == 0) {
        s_logit[warp * 2] = v0;
        s_logit[warp * 2 + 1] = v1;
        s_id[warp * 2] = valid0 ? r0 : -1;
        s_id[warp * 2 + 1] = valid1 ? r1 : -1;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const float lv = s_logit[lane];
        compact_logits[tile * 16 + lane] = f32_to_bf16(lv);
        cand_ids[tile * 16 + lane] = s_id[lane];
        float bv = lv;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            bv = fmaxf(bv, __shfl_xor_sync(0xffffu, bv, offset));
        }
        if (lane == 0) {
            partial_vals[tile] = bv;
        }
    }
}

// Load-time helper: gathers `n` BF16 rows of width 2048 from `src` by `row_ids[0..n)`.
// Grid: `n`, Block: 256.
extern "C" __global__ void qwen4_gather_bf16_rows(const __nv_bfloat16* __restrict__ src,
                                                  const uint32_t* __restrict__ row_ids,
                                                  __nv_bfloat16* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t r = static_cast<uint64_t>(row_ids[i]);
    reinterpret_cast<uint4*>(dst + static_cast<uint64_t>(i) * 2048)[tid] =
        reinterpret_cast<const uint4*>(src + r * 2048)[tid];
}

// Load-time helper: vectorized `uint4` split-N centroid accumulation for small `k <= 64`.
// Each CTA `(c = blockIdx.x, sp = blockIdx.y)` accumulates all 2048 dims (256 threads x 8 BF16)
// for centroid `c` across its contiguous row slice in registers, writing directly when `splits == 1`
// or doing a single coalesced `atomicAdd` per dim when `splits > 1`.
// Grid: (k, splits, 1), Block: 256.
extern "C" __global__ void qwen4_flashhead_accum_centroids_smallk(
    const __nv_bfloat16* __restrict__ rows, const uint32_t* __restrict__ assign,
    float* __restrict__ centroids_f32, uint32_t* __restrict__ counts, int n, int k) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= k) return;
    const int sp = static_cast<int>(blockIdx.y);
    const int splits = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t target = static_cast<uint32_t>(c);

    const int chunk_rows = (n + splits - 1) / splits;
    const int row_start = sp * chunk_rows;
    const int row_end = min(n, row_start + chunk_rows);
    if (row_start >= row_end) {
        if (splits == 1) {
            float* dst = centroids_f32 + static_cast<uint64_t>(c) * 2048 + tid * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = 0.0f;
            if (tid == 0) counts[c] = 0u;
        }
        return;
    }

    __shared__ uint32_t s_match_mask[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cnt = 0u;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int base = row_start; base < row_end; base += 256) {
        const int len = min(256, row_end - base);
        const bool is_match = (tid < len) && (assign[base + tid] == target);
        const uint32_t mask = __ballot_sync(0xffffffffu, is_match);
        if (lane == 0) {
            s_match_mask[warp] = mask;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t m = s_match_mask[w];
            while (m != 0u) {
                const int bit = __ffs(static_cast<int>(m)) - 1;
                m &= (m - 1u);
                const int r = base + w * 32 + bit;
                const uint4 raw = reinterpret_cast<const uint4*>(
                    rows + static_cast<uint64_t>(r) * 2048)[tid];
                acc[0] += bf16_lo(raw.x);
                acc[1] += bf16_hi(raw.x);
                acc[2] += bf16_lo(raw.y);
                acc[3] += bf16_hi(raw.y);
                acc[4] += bf16_lo(raw.z);
                acc[5] += bf16_hi(raw.z);
                acc[6] += bf16_lo(raw.w);
                acc[7] += bf16_hi(raw.w);
                cnt += 1u;
            }
        }
        __syncthreads();
    }

    float* dst = centroids_f32 + static_cast<uint64_t>(c) * 2048 + tid * 8;
    if (splits == 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = acc[j];
        if (tid == 0) counts[c] = cnt;
    } else if (cnt > 0u) {
#pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&dst[j], acc[j]);
        if (tid == 0) atomicAdd(&counts[c], cnt);
    }
}

// Load-time helper: accumulates BF16 `[n, 2048]` rows into F32 `centroids_f32[assign[i], :]`
// and increments `counts[assign[i]]` using a bounded grid-stride loop for large `k > 64`.
// Grid: min(n, 2048), Block: 256.
extern "C" __global__ void qwen4_flashhead_accum_centroids(const __nv_bfloat16* __restrict__ rows,
                                                           const uint32_t* __restrict__ assign,
                                                           float* __restrict__ centroids_f32,
                                                           uint32_t* __restrict__ counts, int n,
                                                           int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x);
    for (int i = static_cast<int>(blockIdx.x); i < n; i += stride) {
        const int c = static_cast<int>(assign[i]);
        if (c < 0 || c >= k) continue;
        if (tid == 0) atomicAdd(&counts[c], 1u);
        const uint4 raw =
            reinterpret_cast<const uint4*>(rows + static_cast<uint64_t>(i) * 2048)[tid];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float* dst = centroids_f32 + static_cast<uint64_t>(c) * 2048 + tid * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(&dst[j * 2], bf16_lo(words[j]));
            atomicAdd(&dst[j * 2 + 1], bf16_hi(words[j]));
        }
    }
}

// Load-time helper: L2-normalizes F32 `centroids_f32[k, 2048]` into BF16 `centroids_bf16[k, 2048]`.
// Empty clusters (`counts[c] == 0`) copy fallback row `rows[c % n]`. Grid: `k`, Block: 256.
extern "C" __global__ void qwen4_flashhead_norm_centroids(const float* __restrict__ centroids_f32,
                                                          const uint32_t* __restrict__ counts,
                                                          const __nv_bfloat16* __restrict__ rows,
                                                          __nv_bfloat16* __restrict__ centroids_bf16,
                                                          int k, int n) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= k) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (counts[c] == 0u) {
        const uint64_t fb = static_cast<uint64_t>((c * 1315423911u) % static_cast<uint32_t>(n));
        reinterpret_cast<uint4*>(centroids_bf16 + static_cast<uint64_t>(c) * 2048)[tid] =
            reinterpret_cast<const uint4*>(rows + fb * 2048)[tid];
        return;
    }
    const float* src = centroids_f32 + static_cast<uint64_t>(c) * 2048 + tid * 8;
    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = src[j];
        sq = fmaf(vals[j], vals[j], sq);
    }
    __shared__ float s_sq[8];
    sq = warp_sum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffu, tot, off);
        }
        if (lane == 0) s_sq[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    const float inv_norm = s_sq[0];
    uint4 out_v;
    out_v.x = pack_bf16x2_f32(vals[0] * inv_norm, vals[1] * inv_norm);
    out_v.y = pack_bf16x2_f32(vals[2] * inv_norm, vals[3] * inv_norm);
    out_v.z = pack_bf16x2_f32(vals[4] * inv_norm, vals[5] * inv_norm);
    out_v.w = pack_bf16x2_f32(vals[6] * inv_norm, vals[7] * inv_norm);
    reinterpret_cast<uint4*>(centroids_bf16 + static_cast<uint64_t>(c) * 2048)[tid] = out_v;
}

// Multi-row (`rows = 1..=16`) fused PDL NVFP4 LM head (`K = 2048`) + per-16-row tile argmax
// using Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (both `sm_120a` and
// `sm_89`). Each CTA processes `128` vocab rows (8 warps x 16 vocab rows/warp, 1,940 CTAs total),
// staging `x` ONCE per K=128 stage into bank-conflict-free SMEM shared across all 128 vocab rows
// (64x lower L2 traffic for `x` vs 16-row CTAs) and double-buffering `W` via `cp.async.cg.evict`
// (20–24 KiB SMEM = 4 CTAs/SM = 32 warps/SM, 0 cross-warp reduction). Each warp emits one 16-row
// partial `(max, argmax)` matching `partial_vals[col * ceil(vocab / 16) + tile]`.
// Grid: ceil(vocab / 128), Block: 256 (8 warps x 16 vocab rows/warp).
namespace {

}  // namespace

// Multi-row NVFP4 LM head (`K = 2048`) emitting BF16 logits `[rows, vocab]` using Tensor Core
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (3-stage `cp.async`, PDL, 0 spills),
// 0-ULP bit-exact with `qwen4_lm_head_nvfp4_argmax_rows`.
// Grid: (ceil(vocab / 128), ceil(rows / 8), 1), Block: 256 (8 warps x 16 vocab rows/warp).
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_lm_head_nvfp4_rows(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ s2, const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ out, int rows, int vocab) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async16_cg_evict;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::evict_first_policy;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    constexpr int kStages = 3;
    constexpr int kMaxRows = 8;
    const int cta_tile = static_cast<int>(blockIdx.x);
    const int r_base = static_cast<int>(blockIdx.y) * kMaxRows;
    const int rb_cnt = min(kMaxRows, rows - r_base);
    if (rb_cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = (cta_tile * 8 + warp) * 16;

    __shared__ union {
        uint4 w[kStages][8][16][4];
        __nv_bfloat16 out[kMaxRows][128];
    } smem_w;
    __shared__ uint4 s_x[kStages][kMaxRows][16];

    const uint64_t pol = evict_first_policy();
    auto issue_w = [&](int stage, int slot) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int idx = q * 32 + lane;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int row = min(r0 + r, vocab - 1);
            cp_async16_cg_evict(
                &smem_w.w[slot][warp][r][c ^ (r & 3)],
                weight + static_cast<uint64_t>(row) * 1024 + stage * 64 + c * 16, pol);
        }
    };

    const int xr0 = tid >> 4;  // 0..15
    const int xc = tid & 15;   // 0..15 (uint4 index in K=128 stage)
    const int sx_idx = (((xc & 3) << 2) | (xc >> 2)) ^ ((xr0 & 1) << 2);
    auto issue_x = [&](int stage, int slot) {
        if (xr0 < kMaxRows) {
            if (xr0 < rb_cnt) {
                cp_async16_cg(
                    &s_x[slot][xr0][sx_idx],
                    x + static_cast<uint64_t>(r_base + xr0) * 2048 + stage * 128 + xc * 8);
            } else if (stage == 0) {
#pragma unroll
                for (int sl = 0; sl < kStages; ++sl) {
                    s_x[sl][xr0][sx_idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    // Preload stage 0 read-only weights + outer/block scales before `pdl_wait()`.
    issue_w(0, 0);
    cp_async_commit();

    const int row0 = r0 + g;
    const int row8 = row0 + 8;
    const uint64_t c0 = static_cast<uint64_t>(min(row0, vocab - 1));
    const uint64_t c8 = static_cast<uint64_t>(min(row8, vocab - 1));
    const float s2_0 = __ldg(s2 + c0);
    const float s2_1 = __ldg(s2 + c8);
    const uint16_t* sc0_ptr = reinterpret_cast<const uint16_t*>(scales + c0 * 128);
    const uint16_t* sc8_ptr = reinterpret_cast<const uint16_t*>(scales + c8 * 128);
    uint16_t sc0_0 = __ldg(sc0_ptr + t);
    uint16_t sc8_0 = __ldg(sc8_ptr + t);

    pdl_wait();
    pdl_trigger();

    // Prime pipeline: finish stage 0 (`x`) and launch stage 1 (`w` + `x`) before waiting.
    issue_x(0, 0);
    cp_async_commit();
    issue_w(1, 1);
    issue_x(1, 1);
    cp_async_commit();
    uint16_t sc0_1 = __ldg(sc0_ptr + 4 + t);
    uint16_t sc8_1 = __ldg(sc8_ptr + 4 + t);
    cp_async_wait<1>();
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int w_swiz = t ^ (g & 3);
    const int x_swiz = (g & 1) << 2;

#pragma unroll 1
    for (int stage = 0; stage < 16; ++stage) {
        const int cur = stage % kStages;
        uint16_t sc0_2 = 0u;
        uint16_t sc8_2 = 0u;
        if (stage + 2 < 16) {
            const int nxt2 = (stage + 2) % kStages;
            issue_w(stage + 2, nxt2);
            issue_x(stage + 2, nxt2);
            cp_async_commit();
            sc0_2 = __ldg(sc0_ptr + (stage + 2) * 4 + t);
            sc8_2 = __ldg(sc8_ptr + (stage + 2) * 4 + t);
        }

        const uint4 a = smem_w.w[cur][warp][g][w_swiz];
        const uint4 a8 = smem_w.w[cur][warp][g + 8][w_swiz];
        uint32_t sg0, sg1, sg8_0, sg8_1;
        e4m3x2_scale_pairs(sc0_0, sg0, sg1);
        e4m3x2_scale_pairs(sc8_0, sg8_0, sg8_1);
        const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
        const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t sg = (q < 2) ? sg0 : sg1;
            const uint32_t sg8 = (q < 2) ? sg8_0 : sg8_1;
            const int sx_col = (q * 4 + t) ^ x_swiz;
            const uint4 xq = s_x[cur][g][sx_col];
            {
                const uint32_t a0 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(aw[q]), sg);
                const uint32_t a1 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(bw[q]), sg8);
                const uint32_t a2 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(aw[q] >> 8), sg);
                const uint32_t a3 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(bw[q] >> 8), sg8);
                mma_bf16_m16n8k16(acc, a0, a1, a2, a3, xq.x, xq.y);
            }
            {
                const uint32_t a0 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(aw[q] >> 16), sg);
                const uint32_t a1 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(bw[q] >> 16), sg8);
                const uint32_t a2 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(aw[q] >> 24), sg);
                const uint32_t a3 = bf16x2_mul(e2m1x2_to_scaled_bf16x2(bw[q] >> 24), sg8);
                mma_bf16_m16n8k16(acc, a0, a1, a2, a3, xq.z, xq.w);
            }
        }

        sc0_0 = sc0_1;
        sc8_0 = sc8_1;
        sc0_1 = sc0_2;
        sc8_1 = sc8_2;
        if (stage + 2 < 16) {
            cp_async_wait<1>();
            __syncthreads();
        } else if (stage + 1 < 16) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Stage `[rb_cnt, 128]` BF16 logits through SMEM for 100% coalesced global writes.
    __syncthreads();
    const int c0_loc = 2 * t;
    const int c1_loc = c0_loc + 1;
    const int w_col0 = warp * 16 + g;
    const int w_col8 = w_col0 + 8;
    if (c0_loc < rb_cnt) {
        smem_w.out[c0_loc][w_col0] = f32_to_bf16(acc[0] * s2_0);
        smem_w.out[c0_loc][w_col8] = f32_to_bf16(acc[2] * s2_1);
    }
    if (c1_loc < rb_cnt) {
        smem_w.out[c1_loc][w_col0] = f32_to_bf16(acc[1] * s2_0);
        smem_w.out[c1_loc][w_col8] = f32_to_bf16(acc[3] * s2_1);
    }
    __syncthreads();

    const int cta_v0 = cta_tile * 128;
    const int row_half = tid >> 7;
    const int v_loc = tid & 127;
    const int v_idx = cta_v0 + v_loc;
    if (v_idx < vocab) {
        for (int rr = row_half; rr < rb_cnt; rr += 2) {
            out[static_cast<uint64_t>(r_base + rr) * vocab + v_idx] = smem_w.out[rr][v_loc];
        }
    }
}

// PDL reduction of `[count]` tile `(max, argmax, sum_exp)` partials into `(out_id[0], out_conf[0])`,
// where `out_conf[0] = 1 / sum_j exp(logit[j] - max_logit)` is the exact full-vocab top-1 probability.
// Grid: 1, Block: 256.
extern "C" __global__ void qwen4_argmax_partials_conf(
    const float* vals, const int* idxs, const float* vals2, const int* idxs2,
    const float* sum_exp, uint32_t* __restrict__ out_id, float* __restrict__ out_conf,
    uint32_t* __restrict__ out_meta, int count) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ float s_val2[8];
    __shared__ int s_idx2[8];
    __shared__ float s_gmax;
    __shared__ float s_gmax2;
    __shared__ int s_gidx2;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();

    float best_v = -INFINITY;
    int best_i = INT_MAX;
    float sec_v = -INFINITY;
    int sec_i = INT_MAX;
    auto consider = [&](float v, int idx) {
        if (idx == INT_MAX) return;
        if (siphon_ptx::argmax_better(v, idx, best_v, best_i)) {
            if (best_i != idx) {
                sec_v = best_v;
                sec_i = best_i;
            }
            best_v = v;
            best_i = idx;
        } else if (idx != best_i && siphon_ptx::argmax_better(v, idx, sec_v, sec_i)) {
            sec_v = v;
            sec_i = idx;
        }
    };
    const int nvecs = count >> 2;
    const float4* vv = reinterpret_cast<const float4*>(vals);
    const int4* iv = reinterpret_cast<const int4*>(idxs);
    for (int v = tid; v < nvecs; v += 256) {
        const float4 fq = vv[v];
        const int4 iq = iv[v];
        consider(fq.x, iq.x);
        consider(fq.y, iq.y);
        consider(fq.z, iq.z);
        consider(fq.w, iq.w);
    }
    const int tail = (nvecs << 2) + tid;
    if (tail < count) consider(vals[tail], idxs[tail]);
    if (vals2 != nullptr) {
        const float4* vv2 = reinterpret_cast<const float4*>(vals2);
        const int4* iv2 = reinterpret_cast<const int4*>(idxs2);
        for (int v = tid; v < nvecs; v += 256) {
            const float4 fq = vv2[v];
            const int4 iq = iv2[v];
            consider(fq.x, iq.x);
            consider(fq.y, iq.y);
            consider(fq.z, iq.z);
            consider(fq.w, iq.w);
        }
        if (tail < count) consider(vals2[tail], idxs2[tail]);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi1 = __shfl_xor_sync(0xffffffffu, best_i, offset);
        const float ov2 = __shfl_xor_sync(0xffffffffu, sec_v, offset);
        const int oi2 = __shfl_xor_sync(0xffffffffu, sec_i, offset);
        consider(ov1, oi1);
        consider(ov2, oi2);
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_val2[warp] = sec_v;
        s_idx2[warp] = sec_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_val[lane] : -INFINITY;
        best_i = (lane < 8) ? s_idx[lane] : INT_MAX;
        sec_v = (lane < 8) ? s_val2[lane] : -INFINITY;
        sec_i = (lane < 8) ? s_idx2[lane] : INT_MAX;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov1 = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int oi1 = __shfl_xor_sync(0xffffffffu, best_i, offset);
            const float ov2 = __shfl_xor_sync(0xffffffffu, sec_v, offset);
            const int oi2 = __shfl_xor_sync(0xffffffffu, sec_i, offset);
            consider(ov1, oi1);
            consider(ov2, oi2);
        }
        if (lane == 0) {
            out_id[0] = static_cast<uint32_t>(best_i);
            s_gmax = best_v;
            s_gmax2 = sec_v;
            s_gidx2 = sec_i;
        }
    }
    __syncthreads();

    const float gmax = s_gmax;
    float local_se = 0.0f;
    const float4* sv = reinterpret_cast<const float4*>(sum_exp);
    for (int v = tid; v < nvecs; v += 256) {
        const float4 fq = vv[v];
        const float4 sq = sv[v];
        local_se = fmaf(sq.x, expf(fq.x - gmax), local_se);
        local_se = fmaf(sq.y, expf(fq.y - gmax), local_se);
        local_se = fmaf(sq.z, expf(fq.z - gmax), local_se);
        local_se = fmaf(sq.w, expf(fq.w - gmax), local_se);
    }
    if (tail < count) {
        local_se = fmaf(sum_exp[tail], expf(vals[tail] - gmax), local_se);
    }
    const float total_se = block_sum_256(local_se, s_val);
    if (tid == 0) {
        const float inv_se = (total_se > 0.0f) ? (1.0f / total_se) : 0.0f;
        out_conf[0] = inv_se;
        if (out_meta != nullptr) {
            const uint32_t t1 = out_id[0];
            const uint32_t t2 = (s_gidx2 != INT_MAX) ? static_cast<uint32_t>(s_gidx2) : t1;
            const float c2 = (s_gidx2 != INT_MAX && total_se > 0.0f)
                                 ? (expf(s_gmax2 - gmax) * inv_se)
                                 : 0.0f;
            *reinterpret_cast<uint4*>(out_meta) =
                make_uint4(t1, __float_as_uint(inv_se), t2, __float_as_uint(c2));
        }
    }
}

// High-bandwidth decode (B=1) FP8-E4M3 GEMV: `out[n] = bf16(scale[n] * dot(w[n, :], x[:]))`.
// Supports any `k` multiple of 16 up to 8192 (16 KiB dynamic SMEM for `x`).
// Launch configuration adapts to matrix shape:
// - `rows_per_warp == 1` with `blockDim.x == 32` for small `n` (maximizes SM occupancy).
// - `rows_per_warp == 4` with `blockDim.x == 128` (16 rows/block) for large `n` (amortizes `x`
//   SMEM staging & reads by 4x and keeps 4 independent FP8 weight streams in flight per warp).
extern "C" __global__ void qwen4_gemv_fp8(const uint8_t* __restrict__ w,
                                          const float* __restrict__ scale,
                                          const __nv_bfloat16* __restrict__ x,
                                          __nv_bfloat16* __restrict__ out, int n, int k,
                                          int rows_per_warp) {
    extern __shared__ uint32_t sx[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;

    // Vectorized uint4 staging of x[k] into SMEM (k % 16 == 0 => k_vec8 % 2 == 0).
    const int k_vec8 = k >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();

    const int vec16 = k >> 4;
    if (rows_per_warp == 4) {
        const int row0 = (blockIdx.x * warps_per_block + warp) * 4;
        if (row0 >= n) return;
        const int valid = min(4, n - row0);
        const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row0) * k);
        const uint4* w1 = valid > 1 ? (w0 + vec16) : w0;
        const uint4* w2 = valid > 2 ? (w0 + 2 * vec16) : w0;
        const uint4* w3 = valid > 3 ? (w0 + 3 * vec16) : w0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int v = lane; v < vec16; v += 32) {
            const uint32_t* xp = &sx[v * 8];
            const float x0 = bf16_lo(xp[0]), x1 = bf16_hi(xp[0]);
            const float x2 = bf16_lo(xp[1]), x3 = bf16_hi(xp[1]);
            const float x4 = bf16_lo(xp[2]), x5 = bf16_hi(xp[2]);
            const float x6 = bf16_lo(xp[3]), x7 = bf16_hi(xp[3]);
            const float x8 = bf16_lo(xp[4]), x9 = bf16_hi(xp[4]);
            const float xa = bf16_lo(xp[5]), xb = bf16_hi(xp[5]);
            const float xc = bf16_lo(xp[6]), xd = bf16_hi(xp[6]);
            const float xe = bf16_lo(xp[7]), xf = bf16_hi(xp[7]);

            auto dot16 = [&](const uint4 wv, float acc) -> float {
                float2 f0 = e4m3x2_to_float2(wv.x & 0xffffu);
                float2 f1 = e4m3x2_to_float2(wv.x >> 16);
                acc = fmaf(x0, f0.x, acc); acc = fmaf(x1, f0.y, acc);
                acc = fmaf(x2, f1.x, acc); acc = fmaf(x3, f1.y, acc);
                f0 = e4m3x2_to_float2(wv.y & 0xffffu);
                f1 = e4m3x2_to_float2(wv.y >> 16);
                acc = fmaf(x4, f0.x, acc); acc = fmaf(x5, f0.y, acc);
                acc = fmaf(x6, f1.x, acc); acc = fmaf(x7, f1.y, acc);
                f0 = e4m3x2_to_float2(wv.z & 0xffffu);
                f1 = e4m3x2_to_float2(wv.z >> 16);
                acc = fmaf(x8, f0.x, acc); acc = fmaf(x9, f0.y, acc);
                acc = fmaf(xa, f1.x, acc); acc = fmaf(xb, f1.y, acc);
                f0 = e4m3x2_to_float2(wv.w & 0xffffu);
                f1 = e4m3x2_to_float2(wv.w >> 16);
                acc = fmaf(xc, f0.x, acc); acc = fmaf(xd, f0.y, acc);
                acc = fmaf(xe, f1.x, acc); acc = fmaf(xf, f1.y, acc);
                return acc;
            };
            const uint4 q0 = w0[v];
            const uint4 q1 = w1[v];
            const uint4 q2 = w2[v];
            const uint4 q3 = w3[v];
            a0 = dot16(q0, a0);
            a1 = dot16(q1, a1);
            a2 = dot16(q2, a2);
            a3 = dot16(q3, a3);
        }
        a0 = warp_sum(a0) * scale[row0];
        a1 = warp_sum(a1) * scale[min(row0 + 1, n - 1)];
        a2 = warp_sum(a2) * scale[min(row0 + 2, n - 1)];
        a3 = warp_sum(a3) * scale[min(row0 + 3, n - 1)];
        if (lane == 0) {
            out[row0] = f32_to_bf16(a0);
            if (valid > 1) out[row0 + 1] = f32_to_bf16(a1);
            if (valid > 2) out[row0 + 2] = f32_to_bf16(a2);
            if (valid > 3) out[row0 + 3] = f32_to_bf16(a3);
        }
        return;
    }

    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= n) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);
    float acc = 0.0f;
    for (int v = lane; v < vec16; v += 32) {
        const uint4 wv = w_row[v];
        const uint32_t* xp = &sx[v * 8];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
            const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
            acc = fmaf(bf16_lo(xp[j * 2]), f0.x, acc);
            acc = fmaf(bf16_hi(xp[j * 2]), f0.y, acc);
            acc = fmaf(bf16_lo(xp[j * 2 + 1]), f1.x, acc);
            acc = fmaf(bf16_hi(xp[j * 2 + 1]), f1.y, acc);
        }
    }
    acc = warp_sum(acc) * scale[row];
    if (lane == 0) {
        out[row] = f32_to_bf16(acc);
    }
}

// ---------------------------------------------------------------------------
// 8. Bundled MTP drafter & speculative multi-token verify kernels
// ---------------------------------------------------------------------------

namespace {

template <int R>
__device__ __forceinline__ void gemv_fp8_rows_impl(
    const uint8_t* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= n) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);
    const int vec16 = k >> 4;
    const int k_vec8 = k >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int v = lane; v < vec16; v += 32) {
        const uint4 wv = w_row[v];
        const float2 w00 = e4m3x2_to_float2(wv.x & 0xffffu);
        const float2 w01 = e4m3x2_to_float2(wv.x >> 16);
        const float2 w10 = e4m3x2_to_float2(wv.y & 0xffffu);
        const float2 w11 = e4m3x2_to_float2(wv.y >> 16);
        const float2 w20 = e4m3x2_to_float2(wv.z & 0xffffu);
        const float2 w21 = e4m3x2_to_float2(wv.z >> 16);
        const float2 w30 = e4m3x2_to_float2(wv.w & 0xffffu);
        const float2 w31 = e4m3x2_to_float2(wv.w >> 16);

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 xa = __ldg(&x_v4[r * k_vec8 + v * 2]);
            const uint4 xb = __ldg(&x_v4[r * k_vec8 + v * 2 + 1]);
            float a = acc[r];
            a = fmaf(bf16_lo(xa.x), w00.x, a);
            a = fmaf(bf16_hi(xa.x), w00.y, a);
            a = fmaf(bf16_lo(xa.y), w01.x, a);
            a = fmaf(bf16_hi(xa.y), w01.y, a);
            a = fmaf(bf16_lo(xa.z), w10.x, a);
            a = fmaf(bf16_hi(xa.z), w10.y, a);
            a = fmaf(bf16_lo(xa.w), w11.x, a);
            a = fmaf(bf16_hi(xa.w), w11.y, a);
            a = fmaf(bf16_lo(xb.x), w20.x, a);
            a = fmaf(bf16_hi(xb.x), w20.y, a);
            a = fmaf(bf16_lo(xb.y), w21.x, a);
            a = fmaf(bf16_hi(xb.y), w21.y, a);
            a = fmaf(bf16_lo(xb.z), w30.x, a);
            a = fmaf(bf16_hi(xb.z), w30.y, a);
            a = fmaf(bf16_lo(xb.w), w31.x, a);
            a = fmaf(bf16_hi(xb.w), w31.y, a);
            acc[r] = a;
        }
    }

    const float sc = scale[row];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float val = warp_sum(acc[r]) * sc;
        if (lane == 0) {
            out[static_cast<uint64_t>(r) * n + row] = f32_to_bf16(val);
        }
    }
}

}  // namespace

// Small-batch (`rows` in 1..=8) FP8-E4M3 GEMV: reads each FP8 weight once across all `rows`.
// Used for speculative verify (amortizes 40-layer dense & `lm_head` HBM traffic), MTP `fc_hidden`,
// and DFlash 2 projections (including `fc` with `k = 10240`, which exceeds `qwen4_gemv_fp8` SMEM).
// Grid: ceil(n / warps_per_block), Block: 32 (n <= 1024) or 128 (n > 1024).
extern "C" __global__ void qwen4_gemv_fp8_rows(const uint8_t* __restrict__ w,
                                               const float* __restrict__ scale,
                                               const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int rows, int n,
                                               int k) {
    switch (rows) {
        case 1: gemv_fp8_rows_impl<1>(w, scale, x, out, n, k); break;
        case 2: gemv_fp8_rows_impl<2>(w, scale, x, out, n, k); break;
        case 3: gemv_fp8_rows_impl<3>(w, scale, x, out, n, k); break;
        case 4: gemv_fp8_rows_impl<4>(w, scale, x, out, n, k); break;
        case 5: gemv_fp8_rows_impl<5>(w, scale, x, out, n, k); break;
        case 6: gemv_fp8_rows_impl<6>(w, scale, x, out, n, k); break;
        case 7: gemv_fp8_rows_impl<7>(w, scale, x, out, n, k); break;
        case 8: gemv_fp8_rows_impl<8>(w, scale, x, out, n, k); break;
        default: break;
    }
}

// Per-row FP8 routed expert gate + up + SwiGLU for MTP (`rows >= 1`, `K = 2048, N = 512`).
// Grid: (rows * top_k, inter / 4), Block: 128.
extern "C" __global__ void qwen4_mtp_experts_gate_up_fp8(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ gate_q, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_q, const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ mid, int rows, int top_k, int inter, int hidden) {
    const int pair = blockIdx.x;
    const int r = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * (blockDim.x >> 5) + warp;
    if (r >= rows || n >= inter) return;

    __shared__ uint32_t sx[1024];  // 2048 bf16 = 4 KiB
    const int k_vec8 = hidden >> 3;
    const uint4* x_v4 =
        reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r) * hidden);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();

    const int e = topk_ids[pair];
    const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;
    const uint4* gw = reinterpret_cast<const uint4*>(gate_q + row_idx * hidden);
    const uint4* uw = reinterpret_cast<const uint4*>(up_q + row_idx * hidden);

    const int vec16 = hidden >> 4;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int v = lane; v < vec16; v += 32) {
        const uint32_t* xp = &sx[v * 8];
        const uint4 gq = gw[v];
        const uint4 uq = uw[v];
        const uint32_t gwords[4] = {gq.x, gq.y, gq.z, gq.w};
        const uint32_t uwords[4] = {uq.x, uq.y, uq.z, uq.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_lo(xp[j * 2]);
            const float x1 = bf16_hi(xp[j * 2]);
            const float x2 = bf16_lo(xp[j * 2 + 1]);
            const float x3 = bf16_hi(xp[j * 2 + 1]);
            const float2 gf0 = e4m3x2_to_float2(gwords[j] & 0xffffu);
            const float2 gf1 = e4m3x2_to_float2(gwords[j] >> 16);
            const float2 uf0 = e4m3x2_to_float2(uwords[j] & 0xffffu);
            const float2 uf1 = e4m3x2_to_float2(uwords[j] >> 16);
            g_acc = fmaf(x0, gf0.x, g_acc);
            g_acc = fmaf(x1, gf0.y, g_acc);
            g_acc = fmaf(x2, gf1.x, g_acc);
            g_acc = fmaf(x3, gf1.y, g_acc);
            u_acc = fmaf(x0, uf0.x, u_acc);
            u_acc = fmaf(x1, uf0.y, u_acc);
            u_acc = fmaf(x2, uf1.x, u_acc);
            u_acc = fmaf(x3, uf1.y, u_acc);
        }
    }
    g_acc = warp_sum(g_acc) * gate_s[row_idx];
    u_acc = warp_sum(u_acc) * up_s[row_idx];

    if (lane == 0) {
        const float g_bf = bf16_to_f32(f32_to_bf16(g_acc));
        const float u_bf = bf16_to_f32(f32_to_bf16(u_acc));
        mid[static_cast<uint64_t>(pair) * inter + n] = f32_to_bf16(siluf(g_bf) * u_bf);
    }
}

// Per-row FP8 routed expert down projection + combine + shared expert fuse for MTP.
// Grid: (rows, hidden / 4), Block: 128.
extern "C" __global__ void qwen4_mtp_experts_down_combine_fp8(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ down_q,
    const float* __restrict__ down_s, const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate, __nv_bfloat16* __restrict__ out, int rows,
    int top_k, int inter, int hidden) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.y * 4 + warp;
    if (r >= rows || d >= hidden) return;

    __shared__ uint32_t smid[2048];  // 8 * 512 bf16 = 8 KiB
    const int total_v4 = (top_k * inter) >> 3;
    const uint4* mid_v4 =
        reinterpret_cast<const uint4*>(mid + static_cast<uint64_t>(r) * top_k * inter);
    uint4* smid_v4 = reinterpret_cast<uint4*>(smid);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        smid_v4[i] = mid_v4[i];
    }
    __syncthreads();

    const int vec16 = inter >> 4;
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = topk_ids[r * top_k + slot];
        const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
        const uint4* dw = reinterpret_cast<const uint4*>(down_q + row_idx * inter);
        const uint32_t* mp = &smid[slot * (inter >> 1)];

        float acc = 0.0f;
        for (int v = lane; v < vec16; v += 32) {
            const uint4 wv = dw[v];
            const uint32_t* xp = &mp[v * 8];
            const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
                const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
                acc = fmaf(bf16_lo(xp[j * 2]), f0.x, acc);
                acc = fmaf(bf16_hi(xp[j * 2]), f0.y, acc);
                acc = fmaf(bf16_lo(xp[j * 2 + 1]), f1.x, acc);
                acc = fmaf(bf16_hi(xp[j * 2 + 1]), f1.y, acc);
            }
        }
        acc = warp_sum(acc) * down_s[row_idx];
        const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
        total = fmaf(exp_bf, topk_weights[r * top_k + slot], total);
    }

    if (lane == 0) {
        const float sg = sigmoidf_fast(bf16_to_f32(shared_gate[r]));
        const float sh = bf16_to_f32(shared_out[static_cast<uint64_t>(r) * hidden + d]);
        out[static_cast<uint64_t>(r) * hidden + d] = f32_to_bf16(fmaf(sg, sh, total));
    }
}

// Batched vectorized argmax over `[rows, vocab]` BF16 logits into `out_ids[rows]`.
// Grid: rows, Block: 1024.
extern "C" __global__ void qwen4_argmax_bf16_rows(const __nv_bfloat16* __restrict__ logits,
                                                  uint32_t* __restrict__ out_ids, int rows,
                                                  int vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* row_logits = logits + static_cast<uint64_t>(r) * vocab;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    auto consider = [&](float v, uint32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    };

    const int vec8 = vocab >> 3;
    if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0) {
        const uint4* lv = reinterpret_cast<const uint4*>(row_logits);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 q = lv[i];
            const uint32_t base = static_cast<uint32_t>(i << 3);
            consider(bf16_lo(q.x), base + 0);
            consider(bf16_hi(q.x), base + 1);
            consider(bf16_lo(q.y), base + 2);
            consider(bf16_hi(q.y), base + 3);
            consider(bf16_lo(q.z), base + 4);
            consider(bf16_hi(q.z), base + 5);
            consider(bf16_lo(q.w), base + 6);
            consider(bf16_hi(q.w), base + 7);
        }
        for (int i = (vec8 << 3) + tid; i < vocab; i += blockDim.x) {
            consider(bf16_to_f32(row_logits[i]), static_cast<uint32_t>(i));
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            consider(bf16_to_f32(row_logits[i]), static_cast<uint32_t>(i));
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = s_val[lane];
        uint32_t bi = s_idx[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) out_ids[r] = bi;
    }
}

// Fast 1-warp-per-row argmax over `[rows, vocab]` BF16 logits for small `vocab <= 256`
// (used by FlashHead spherical K-means with `k in 2..=64`), bit-exact with `qwen4_argmax_bf16_rows`.
// Grid: ceil(rows / 8), Block: 256 (8 warps = 8 rows/CTA).
extern "C" __global__ void qwen4_argmax_bf16_rows_small(const __nv_bfloat16* __restrict__ logits,
                                                        uint32_t* __restrict__ out_ids, int rows,
                                                        int vocab) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= rows) return;

    const __nv_bfloat16* row_logits = logits + static_cast<uint64_t>(r) * vocab;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (int i = lane; i < vocab; i += 32) {
        const float v = bf16_to_f32(row_logits[i]);
        const uint32_t idx = static_cast<uint32_t>(i);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        out_ids[r] = best_i;
    }
}

// PDL reduction of `[rows, stride]` (val, idx) partials from `rows_*_argmax` into `out_ids[rows]`.
// Grid: rows, Block: 256.

// Read-only verify variant of PLE dilated causal conv1d: reads `conv_in` without mutating it
// and writes each post-token state `r in 0..rows` to `conv_hist[r, 9, channels]`.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_add_verify(
    __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ gated_value,
    const __nv_bfloat16* __restrict__ x_normed, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ conv_in, __nv_bfloat16* __restrict__ conv_hist,
    const int32_t* branch_parent_ptr, int rows, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    float s[9];
    float s_bp[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        s[i] = bf16_to_f32(conv_in[static_cast<uint64_t>(i) * channels + c]);
    }

    const uint64_t stride = 9ull * channels;
    for (int r = 0; r < rows; ++r) {
        if (has_branch && r == rows - 1) {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                s[i] = s_bp[i];
            }
        }
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x_normed[off]);
        const float acc = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x_cur)));
        const float conv_out = siluf(acc);
        const float h_in = bf16_to_f32(hidden_states[off]);
        const float gv = bf16_to_f32(gated_value[off]);
        hidden_states[off] = f32_to_bf16(h_in + gv + conv_out);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = s[i + 1];
        }
        s[8] = x_cur;
        if (has_branch && r == bp) {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                s_bp[i] = s[i];
            }
        }

        __nv_bfloat16* dst = conv_hist + static_cast<uint64_t>(r) * stride;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            dst[static_cast<uint64_t>(i) * channels + c] = f32_to_bf16(s[i]);
        }
    }
}

// Read-only verify variant of GDN conv1d+SiLU: writes post-token states to `conv_hist[rows, 3, C]`.
// Grid: ceil(channels / 256), Block: 256.
extern "C" __global__ void qwen4_gdn_conv1d_silu_verify(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* conv_in, __nv_bfloat16* __restrict__ conv_hist,
    __nv_bfloat16* __restrict__ out, const int32_t* branch_parent_ptr, int rows, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // Preload read-only conv weights, previous-step `conv_in`, and round-constant `branch_parent`
    // before `pdl_wait()` so they overlap with `in_proj_qkv` / `in_proj_z`.
    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    float s0 = bf16_to_f32(conv_in[0 * static_cast<uint64_t>(channels) + c]);
    float s1 = bf16_to_f32(conv_in[1 * static_cast<uint64_t>(channels) + c]);
    float s2 = bf16_to_f32(conv_in[2 * static_cast<uint64_t>(channels) + c]);
    asm volatile("" : : "f"(s0), "f"(s1), "f"(s2));
    pdl_wait();
    pdl_trigger();

    float s0_bp = s0, s1_bp = s1, s2_bp = s2;

    const uint64_t stride = 3ull * channels;
    for (int r = 0; r < rows; ++r) {
        if (has_branch && r == rows - 1) {
            s0 = s0_bp;
            s1 = s1_bp;
            s2 = s2_bp;
        }
        const uint64_t off = static_cast<uint64_t>(r) * channels + c;
        const float x_cur = bf16_to_f32(x[off]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x_cur)));
        out[off] = f32_to_bf16(siluf(acc));
        s0 = s1;
        s1 = s2;
        s2 = x_cur;
        if (has_branch && r == bp) {
            s0_bp = s0;
            s1_bp = s1;
            s2_bp = s2;
        }
        __nv_bfloat16* dst = conv_hist + static_cast<uint64_t>(r) * stride;
        dst[0 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s0);
        dst[1 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s1);
        dst[2 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s2);
    }
}

// Read-only verify variant of GDN recurrence: reads `state_in` without mutating it, writes each
// post-token recurrent state to `state_hist[r, num_v_heads, 128, 128]`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).
extern "C" __global__ void qwen4_gdn_recurrence_verify(
    const __nv_bfloat16* __restrict__ conv_qkv, const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const float* __restrict__ state_in,
    float* __restrict__ state_hist, __nv_bfloat16* __restrict__ core_out, int rows,
    int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = blockIdx.x >> 2;
    const int v_tile = blockIdx.x & 3;
    if (h >= num_v_heads) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_col = v_tile * 32 + lane;
    const int k_base = warp * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);
    const uint64_t layer_elems = static_cast<uint64_t>(num_v_heads) * head_elems;
    const float* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = s_in_head[(k_base + j) * kHeadDim + v_col];
    }

    constexpr float kQScale = 0.08838834764831845f;

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (tid < kHeadDim) {
            q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
            k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
            const float q_sq = warp_sum(q_raw * q_raw);
            const float k_sq = warp_sum(k_raw * k_raw);
            if (lane == 0) {
                smem_qnorm[warp] = q_sq;
                smem_knorm[warp] = k_sq;
            }
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float q_inv =
                rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) *
                kQScale;
            const float k_inv =
                rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
            smem_q[tid] = q_raw * q_inv;
            smem_k[tid] = k_raw * k_inv;
        }
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        const float v_val = bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);

        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part);
        }
        smem_red[warp][lane] = kv_part;
        __syncthreads();
        const float kv_mem =
            ((smem_red[0][lane] + smem_red[1][lane]) + (smem_red[2][lane] + smem_red[3][lane])) +
            ((smem_red[4][lane] + smem_red[5][lane]) + (smem_red[6][lane] + smem_red[7][lane]));
        const float delta = (v_val - kv_mem) * beta;

        float out_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);
            out_part = fmaf(s_reg[j], smem_q[k_base + j], out_part);
        }
        smem_red[warp][lane] = out_part;
        __syncthreads();
        if (warp == 0) {
            const float out_val =
                ((smem_red[0][lane] + smem_red[1][lane]) +
                 (smem_red[2][lane] + smem_red[3][lane])) +
                ((smem_red[4][lane] + smem_red[5][lane]) +
                 (smem_red[6][lane] + smem_red[7][lane]));
            core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] =
                f32_to_bf16(out_val);
        }

        float* s_dst_head =
            state_hist + static_cast<uint64_t>(r) * layer_elems + static_cast<uint64_t>(h) * head_elems;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_dst_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];
        }
        __syncthreads();
    }
}

// Zero-snapshot read-only verify variant of GDN recurrence: reads `state_in` ONCE, overlaps
// warp-parallel precomputation of all `rows <= 8` `(q_norm, k_norm, decay, beta)` with the
// `state_in` DRAM load, and uses double-buffered `smem_red` to cut barriers from 32 to 17.
// 100% bit-exact with `qwen4_gdn_recurrence`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).
extern "C" __global__ void qwen4_gdn_recurrence_verify_record(
    const __nv_bfloat16* __restrict__ conv_qkv, const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const float* __restrict__ state_in,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, const int32_t* branch_parent_ptr, int rows,
    int num_k_heads, int num_v_heads) {
    pdl_trigger();
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_col = v_tile * 32 + lane;
    const int k_base = warp * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[8][kHeadDim];
    __shared__ float smem_k[8][kHeadDim];
    __shared__ float smem_decay[8];
    __shared__ float smem_beta[8];
    __shared__ float smem_red_kv[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_s_bp[256][16];
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    // Issue all 16 state_in DRAM loads first so warp-parallel q/k norm + decay/beta overlap them.
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);
    const float* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = s_in_head[(k_base + j) * kHeadDim + v_col];
    }

    constexpr float kQScale = 0.08838834764831845f;

    // Tile verify rows in 8-row chunks so SMEM stays identical while supporting `rows <= 16`.
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int chunk = min(8, rows - r0);
        // Warp `lr` (`0..chunk-1`) precomputes row `r0 + lr`'s L2-normalized Q/K (exact 4-segment
        // sum order matching `qwen4_gdn_recurrence`), decay, and beta in parallel with zero barriers.
        if (warp < chunk) {
            const int lr = warp;
            const int r = r0 + lr;
            const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
            const __nv_bfloat16* q_ptr = row_qkv + kh * kHeadDim;
            const __nv_bfloat16* k_ptr = row_qkv + key_dim + kh * kHeadDim;
            const float q0 = bf16_to_f32(q_ptr[lane]);
            const float q1 = bf16_to_f32(q_ptr[lane + 32]);
            const float q2 = bf16_to_f32(q_ptr[lane + 64]);
            const float q3 = bf16_to_f32(q_ptr[lane + 96]);
            const float k0 = bf16_to_f32(k_ptr[lane]);
            const float k1 = bf16_to_f32(k_ptr[lane + 32]);
            const float k2 = bf16_to_f32(k_ptr[lane + 64]);
            const float k3 = bf16_to_f32(k_ptr[lane + 96]);

            const float qs0 = warp_sum(q0 * q0);
            const float qs1 = warp_sum(q1 * q1);
            const float qs2 = warp_sum(q2 * q2);
            const float qs3 = warp_sum(q3 * q3);
            const float ks0 = warp_sum(k0 * k0);
            const float ks1 = warp_sum(k1 * k1);
            const float ks2 = warp_sum(k2 * k2);
            const float ks3 = warp_sum(k3 * k3);

            const float q_inv = rsqrtf(qs0 + qs1 + qs2 + qs3 + 1e-6f) * kQScale;
            const float k_inv = rsqrtf(ks0 + ks1 + ks2 + ks3 + 1e-6f);
            smem_q[lr][lane] = q0 * q_inv;
            smem_q[lr][lane + 32] = q1 * q_inv;
            smem_q[lr][lane + 64] = q2 * q_inv;
            smem_q[lr][lane + 96] = q3 * q_inv;
            const float kn0 = k0 * k_inv;
            const float kn1 = k1 * k_inv;
            const float kn2 = k2 * k_inv;
            const float kn3 = k3 * k_inv;
            smem_k[lr][lane] = kn0;
            smem_k[lr][lane + 32] = kn1;
            smem_k[lr][lane + 64] = kn2;
            smem_k[lr][lane + 96] = kn3;
            if (v_tile == 0 && (h % kv_ratio) == 0) {
                float* rk = rec_k + (static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim;
                rk[lane] = kn0;
                rk[lane + 32] = kn1;
                rk[lane + 64] = kn2;
                rk[lane + 96] = kn3;
            }
            const float v_val = bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);
            rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col] = v_val;
            if (lane == 0) {
                const float beta =
                    sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
                const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
                const float decay = expf(neg_a * softplusf(a_val + dt_b));
                smem_decay[lr] = decay;
                smem_beta[lr] = beta;
                if (v_tile == 0) {
                    const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
                    rec_db[db_off] = decay;
                    rec_db[db_off + 1] = beta;
                }
            }
        }
        __syncthreads();

        for (int lr = 0; lr < chunk; ++lr) {
            const int r = r0 + lr;
            const float decay = smem_decay[lr];
            const float beta = smem_beta[lr];
            const float v_val = bf16_to_f32(
                conv_qkv[static_cast<uint64_t>(r) * qkv_stride + 2 * key_dim + h * kHeadDim + v_col]);
            const float* sk = &smem_k[lr][k_base];
            const float* sq = &smem_q[lr][k_base];

            float kv_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] *= decay;
                kv_part = fmaf(s_reg[j], sk[j], kv_part);
            }
            smem_red_kv[warp][lane] = kv_part;
            __syncthreads();
            const float kv_mem =
                ((smem_red_kv[0][lane] + smem_red_kv[1][lane]) +
                 (smem_red_kv[2][lane] + smem_red_kv[3][lane])) +
                ((smem_red_kv[4][lane] + smem_red_kv[5][lane]) +
                 (smem_red_kv[6][lane] + smem_red_kv[7][lane]));
            const float delta = (v_val - kv_mem) * beta;

            float out_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] = fmaf(sk[j], delta, s_reg[j]);
                out_part = fmaf(s_reg[j], sq[j], out_part);
            }
            smem_red_out[warp][lane] = out_part;
            __syncthreads();
            if (warp == 0) {
                const float out_val =
                    ((smem_red_out[0][lane] + smem_red_out[1][lane]) +
                     (smem_red_out[2][lane] + smem_red_out[3][lane])) +
                    ((smem_red_out[4][lane] + smem_red_out[5][lane]) +
                     (smem_red_out[6][lane] + smem_red_out[7][lane]));
                core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] =
                    f32_to_bf16(out_val);
            }
            if (has_branch && r == bp) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smem_s_bp[tid][j] = s_reg[j];
                }
            }
            if (has_branch && r + 1 == rows - 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_reg[j] = smem_s_bp[tid][j];
                }
            }
        }
        if (r0 + 8 < rows) {
            __syncthreads();
        }
    }
}

// In-place post-verify GDN state commit: replays `keep` (`1..=8`) recorded `(k, v, decay, beta)`
// updates onto `state` in-place AND fuses the `conv` rollback copy (`3 * conv_dim` BF16) to
// eliminate 30 separate D2D memcpy launches.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).
extern "C" __global__ void qwen4_gdn_commit_replay(
    const float* __restrict__ rec_k, const float* __restrict__ rec_v,
    const float* __restrict__ rec_db, float* __restrict__ state,
    const __nv_bfloat16* __restrict__ conv_src, __nv_bfloat16* __restrict__ conv_dst,
    int conv_elems, int keep, int num_k_heads, int num_v_heads) {
    pdl_trigger();
    constexpr int kHeadDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (conv_src != nullptr && conv_dst != nullptr) {
        const int vec8 = conv_elems >> 3;
        const int gtid = b * 256 + tid;
        const int stride = static_cast<int>(gridDim.x) * 256;
        const uint4* cs = reinterpret_cast<const uint4*>(conv_src);
        uint4* cd = reinterpret_cast<uint4*>(conv_dst);
        for (int i = gtid; i < vec8; i += stride) {
            cd[i] = cs[i];
        }
    }
    const int h = b >> 2;
    const int v_tile = b & 3;
    if (h >= num_v_heads) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_col = v_tile * 32 + lane;
    const int k_base = warp * 16;
    const int kh = h / (num_v_heads / num_k_heads);

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];

    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);
    float* s_head = state + static_cast<uint64_t>(h) * head_elems;
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];
    }

    for (int r = 0; r < keep; ++r) {
        if (tid < kHeadDim) {
            smem_k[tid] = rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid];
        }
        const float v_val = rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col];
        const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
        const float decay = rec_db[db_off];
        const float beta = rec_db[db_off + 1];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] *= decay;
            kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part);
        }
        smem_red[warp][lane] = kv_part;
        __syncthreads();
        const float kv_mem =
            ((smem_red[0][lane] + smem_red[1][lane]) + (smem_red[2][lane] + smem_red[3][lane])) +
            ((smem_red[4][lane] + smem_red[5][lane]) + (smem_red[6][lane] + smem_red[7][lane]));
        const float delta = (v_val - kv_mem) * beta;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];
    }
}

// Batched post-verify GDN state commit across ALL `num_layers` GDN layers in ONE kernel launch
// (eliminates 30 sequential graph-node launches and ~62 us/round of inter-launch GPU idle gaps).
// Each entry in `layer_ptrs` is 6 device addresses:
//   [0]=rec_k, [1]=rec_v, [2]=rec_db, [3]=state, [4]=conv_hist_base, [5]=conv_dst.
// Grid: (num_v_heads * 8, num_layers or 1), Block: 128 (4 warps = 8 k-groups x 16 v-cols).
extern "C" __global__ void qwen4_gdn_commit_replay_batch(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    pdl_trigger();
    if (slot_ptr != nullptr) {
        slot = slot_ptr[0];
        keep = slot + 1;
    }
    constexpr int kHeadDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;
    const int h = b >> 3;
    const int v_tile = b & 7;
    const int kg = tid >> 4;
    const int vc = tid & 15;
    const int v_col = v_tile * 16 + vc;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][16];

    for (int layer = static_cast<int>(blockIdx.y); layer < num_layers;
         layer += static_cast<int>(gridDim.y)) {
        const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
        const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
        const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
        const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
        float* __restrict__ state = reinterpret_cast<float*>(lp[3]);
        const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
        __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);

        if (conv_hist != nullptr && conv_dst != nullptr) {
            const __nv_bfloat16* conv_src =
                conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;
            const int vec8 = conv_elems >> 3;
            const int gtid = b * 128 + tid;
            const int stride = static_cast<int>(gridDim.x) * 128;
            const uint4* cs = reinterpret_cast<const uint4*>(conv_src);
            uint4* cd = reinterpret_cast<uint4*>(conv_dst);
            for (int i = gtid; i < vec8; i += stride) {
                cd[i] = cs[i];
            }
        }

        if (h >= num_v_heads) continue;

        float* s_head = state + static_cast<uint64_t>(h) * head_elems;
        float s_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];
        }

        for (int r = 0; r < keep; ++r) {
            const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;
            smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];
            const float v_val =
                rec_v[(static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col];
            const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;
            const float decay = rec_db[db_off];
            const float beta = rec_db[db_off + 1];
            __syncthreads();

            float kv_part = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] *= decay;
                kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part);
            }
            smem_red[kg][vc] = kv_part;
            __syncthreads();
            const float kv_mem =
                ((smem_red[0][vc] + smem_red[1][vc]) + (smem_red[2][vc] + smem_red[3][vc])) +
                ((smem_red[4][vc] + smem_red[5][vc]) + (smem_red[6][vc] + smem_red[7][vc]));
            const float delta = (v_val - kv_mem) * beta;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);
            }
            __syncthreads();
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];
        }
    }
}

// Read-only verify variant of QSA indexer key updater: reads `idx_tail_in` without mutating it
// and saves each post-token tail to `idx_tail_hist[r, 4, 128]`.
// Grid: 1, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_verify_body(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail_in, __nv_bfloat16* __restrict__ idx_tail_hist,
    void* __restrict__ k_comp_cache, __nv_bfloat16* __restrict__ leaf_k_comp_out,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* branch_parent_ptr,
    const int32_t* rope_delta_ptr, int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int d = threadIdx.x;
    if (d >= kDim) return;

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    const int warp = d >> 5;
    const int lane = d & 31;

    __nv_bfloat16 t[4];
    __nv_bfloat16 t_bp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        t[i] = idx_tail_in[i * kDim + d];
    }

    for (int r = 0; r < rows; ++r) {
        const bool is_leaf = has_branch && (r == rows - 1);
        if (is_leaf) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t[i] = t_bp[i];
            }
        }
        const int pos = is_leaf ? (start_pos + bp + 1) : (start_pos + r);
        const int slot = pos & 3;
        t[slot] = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        if (slot == 3) {
            const float mean_v = 0.25f * (bf16_to_f32(t[0]) + bf16_to_f32(t[1]) +
                                          bf16_to_f32(t[2]) + bf16_to_f32(t[3]));
            const float km = bf16_to_f32(f32_to_bf16(mean_v));
            const float wsum = warp_sum(km * km);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms =
                rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn =
                bf16_to_f32(f32_to_bf16(km * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            const float out_v = d < 64 ? rot_buf[d] : kn;
            if (is_leaf) {
                if (leaf_k_comp_out != nullptr) leaf_k_comp_out[d] = f32_to_bf16(out_v);
            } else {
                store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, out_v, smem);
            }
            __syncthreads();
        }
        if (has_branch && r == bp) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t_bp[i] = t[i];
            }
        }
        __nv_bfloat16* dst = idx_tail_hist + static_cast<uint64_t>(r) * (4 * kDim);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i * kDim + d] = t[i];
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_verify(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail_in, __nv_bfloat16* __restrict__ idx_tail_hist,
    __nv_bfloat16* __restrict__ k_comp_cache, __nv_bfloat16* __restrict__ leaf_k_comp_out,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* branch_parent_ptr,
    const int32_t* rope_delta_ptr, int rows, float eps, float rope_theta) {
    qsa_indexer_update_k_verify_body<false>(
        idx_qk, k_ln_w, idx_tail_in, idx_tail_hist, k_comp_cache, leaf_k_comp_out, start_pos_ptr,
        branch_parent_ptr, rope_delta_ptr, rows, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_verify_fp8(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail_in, __nv_bfloat16* __restrict__ idx_tail_hist,
    uint8_t* __restrict__ k_comp_cache, __nv_bfloat16* __restrict__ leaf_k_comp_out,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* branch_parent_ptr,
    const int32_t* rope_delta_ptr, int rows, float eps, float rope_theta) {
    qsa_indexer_update_k_verify_body<true>(
        idx_qk, k_ln_w, idx_tail_in, idx_tail_hist, k_comp_cache, leaf_k_comp_out, start_pos_ptr,
        branch_parent_ptr, rope_delta_ptr, rows, eps, rope_theta);
}

// ---------------------------------------------------------------------------
// 9. Official BF16 & Block-128x128 FP8 Routed MoE Expert Kernels
// ---------------------------------------------------------------------------

// Decode (B=1) stacked BF16 routed expert gate + up + SwiGLU.
// `gate_up_w` layout: `[num_experts, 2 * inter, hidden]` (first `inter` rows = gate, next = up).
// Grid: (top_k, ceil(inter / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_gate_up_bf16_decode(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ gate_up_w, __nv_bfloat16* __restrict__ mid, int inter,
    int hidden) {
    const int slot = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * (blockDim.x >> 5) + warp;

    __shared__ uint32_t sx[1024];  // up to 2048 bf16 = 4 KiB
    const int k_vec8 = hidden >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();
    if (n >= inter) return;

    const int e = topk_ids[slot];
    const uint64_t e_row_base = static_cast<uint64_t>(e) * (2 * inter);
    const uint4* gw = reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + n) * hidden);
    const uint4* uw =
        reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + inter + n) * hidden);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int i = lane; i < k_vec8; i += 32) {
        const uint4 xq = sx_v4[i];
        g_acc = dot8_bf16_u4(xq, gw[i], g_acc);
        u_acc = dot8_bf16_u4(xq, uw[i], u_acc);
    }
    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float g_bf = bf16_to_f32(f32_to_bf16(g_acc));
        const float u_bf = bf16_to_f32(f32_to_bf16(u_acc));
        mid[static_cast<uint64_t>(slot) * inter + n] = f32_to_bf16(siluf(g_bf) * u_bf);
    }
}

// Prefill (`rows > 1`) stacked BF16 routed expert gate + up + SwiGLU.
// Grid: (rows * top_k, ceil(inter / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_gate_up_bf16_rows(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ gate_up_w, __nv_bfloat16* __restrict__ mid, int rows,
    int top_k, int inter, int hidden) {
    const int pair = blockIdx.x;
    const int r = pair / top_k;
    if (r >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * (blockDim.x >> 5) + warp;

    __shared__ uint32_t sx[1024];
    const int k_vec8 = hidden >> 3;
    const uint4* x_v4 =
        reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r) * hidden);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();
    if (n >= inter) return;

    const int e = topk_ids[pair];
    const uint64_t e_row_base = static_cast<uint64_t>(e) * (2 * inter);
    const uint4* gw = reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + n) * hidden);
    const uint4* uw =
        reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + inter + n) * hidden);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int i = lane; i < k_vec8; i += 32) {
        const uint4 xq = sx_v4[i];
        g_acc = dot8_bf16_u4(xq, gw[i], g_acc);
        u_acc = dot8_bf16_u4(xq, uw[i], u_acc);
    }
    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float g_bf = bf16_to_f32(f32_to_bf16(g_acc));
        const float u_bf = bf16_to_f32(f32_to_bf16(u_acc));
        mid[static_cast<uint64_t>(pair) * inter + n] = f32_to_bf16(siluf(g_bf) * u_bf);
    }
}

// Decode (B=1) BF16 routed expert down projection + combine + shared expert fuse.
// Grid: ceil(hidden / 4), Block: 128.
extern "C" __global__ void qwen4_experts_down_combine_bf16_decode(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out, int top_k, int inter, int hidden) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;

    __shared__ uint32_t smid[2048];
    const int total_v4 = (top_k * inter) >> 3;
    const uint4* mid_v4 = reinterpret_cast<const uint4*>(mid);
    uint4* smid_v4 = reinterpret_cast<uint4*>(smid);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        smid_v4[i] = mid_v4[i];
    }
    __syncthreads();
    if (d >= hidden) return;

    const int inter_vec8 = inter >> 3;
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = topk_ids[slot];
        const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
        const uint4* dw = reinterpret_cast<const uint4*>(down_w + row_idx * inter);
        const uint4* mp = reinterpret_cast<const uint4*>(&smid[slot * (inter >> 1)]);

        float acc = 0.0f;
        for (int i = lane; i < inter_vec8; i += 32) {
            acc = dot8_bf16_u4(mp[i], dw[i], acc);
        }
        acc = warp_sum(acc);
        const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
        total = fmaf(exp_bf, topk_weights[slot], total);
    }

    if (lane == 0) {
        const float sg = sigmoidf_fast(bf16_to_f32(shared_gate[0]));
        const float sh = bf16_to_f32(shared_out[d]);
        out[d] = f32_to_bf16(fmaf(sg, sh, total));
    }
}

// Prefill (`rows > 1`) BF16 routed expert down projection + combine + shared expert fuse.
// Grid: (rows, ceil(hidden / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_down_combine_bf16_rows(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out, int rows, int top_k, int inter, int hidden) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.y * 4 + warp;

    __shared__ uint32_t smid[2048];
    const int total_v4 = (top_k * inter) >> 3;
    const uint4* mid_v4 =
        reinterpret_cast<const uint4*>(mid + static_cast<uint64_t>(r) * top_k * inter);
    uint4* smid_v4 = reinterpret_cast<uint4*>(smid);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        smid_v4[i] = mid_v4[i];
    }
    __syncthreads();
    if (d >= hidden) return;

    const int inter_vec8 = inter >> 3;
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = topk_ids[r * top_k + slot];
        const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
        const uint4* dw = reinterpret_cast<const uint4*>(down_w + row_idx * inter);
        const uint4* mp = reinterpret_cast<const uint4*>(&smid[slot * (inter >> 1)]);

        float acc = 0.0f;
        for (int i = lane; i < inter_vec8; i += 32) {
            acc = dot8_bf16_u4(mp[i], dw[i], acc);
        }
        acc = warp_sum(acc);
        const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
        total = fmaf(exp_bf, topk_weights[r * top_k + slot], total);
    }

    if (lane == 0) {
        const float sg = sigmoidf_fast(bf16_to_f32(shared_gate[r]));
        const float sh = bf16_to_f32(shared_out[static_cast<uint64_t>(r) * hidden + d]);
        out[static_cast<uint64_t>(r) * hidden + d] = f32_to_bf16(fmaf(sg, sh, total));
    }
}

__device__ __forceinline__ void experts_gate_up_fp8_b128_body(
    const __nv_bfloat16* __restrict__ x_row, int e, const uint8_t* __restrict__ gate_w,
    const float* __restrict__ gate_s, const uint8_t* __restrict__ up_w,
    const float* __restrict__ up_s, __nv_bfloat16* __restrict__ mid_row, int inter, int hidden) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * (blockDim.x >> 5) + warp;

    __shared__ __align__(16) uint32_t sx[1024];
    const int k_vec8 = hidden >> 3;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);
    uint4* sx_v4 = reinterpret_cast<uint4*>(sx);
    for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) {
        sx_v4[i] = x_v4[i];
    }
    __syncthreads();
    if (n >= inter) return;

    const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;
    const uint4* gw = reinterpret_cast<const uint4*>(gate_w + row_idx * hidden);
    const uint4* uw = reinterpret_cast<const uint4*>(up_w + row_idx * hidden);
    const int n_blocks = (inter + 127) >> 7;
    const int k_blocks = (hidden + 127) >> 7;
    const uint64_t s_row_base = (static_cast<uint64_t>(e) * n_blocks + (n >> 7)) * k_blocks;

    const int vec16 = hidden >> 4;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (vec16 == 128) {
        // 4 uint4 chunks per lane: issue all 8 streaming uint4 loads + scales upfront (4x MLP).
        uint4 gw_r[4], uw_r[4];
        float gs_r[4], us_r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = lane + i * 32;
            const int k_blk = v >> 3;
            gw_r[i] = load_weight_u4(gw + v);
            uw_r[i] = load_weight_u4(uw + v);
            gs_r[i] = __ldg(gate_s + s_row_base + k_blk);
            us_r[i] = __ldg(up_s + s_row_base + k_blk);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = lane + i * 32;
            const uint32_t* xp = &sx[v * 8];
            g_acc = fmaf(dot16_e4m3_bf16(xp, gw_r[i]), gs_r[i], g_acc);
            u_acc = fmaf(dot16_e4m3_bf16(xp, uw_r[i]), us_r[i], u_acc);
        }
    } else {
        for (int v = lane; v < vec16; v += 32) {
            const uint32_t* xp = &sx[v * 8];
            const int k_blk = v >> 3;
            g_acc = fmaf(dot16_e4m3_bf16(xp, load_weight_u4(gw + v)),
                         __ldg(gate_s + s_row_base + k_blk), g_acc);
            u_acc = fmaf(dot16_e4m3_bf16(xp, load_weight_u4(uw + v)),
                         __ldg(up_s + s_row_base + k_blk), u_acc);
        }
    }
    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float g_bf = bf16_to_f32(f32_to_bf16(g_acc));
        const float u_bf = bf16_to_f32(f32_to_bf16(u_acc));
        mid_row[n] = f32_to_bf16(siluf(g_bf) * u_bf);
    }
}

__device__ __forceinline__ void experts_down_combine_fp8_b128_body(
    const __nv_bfloat16* __restrict__ mid_row, const int32_t* __restrict__ ids_row,
    const float* __restrict__ w_row, const uint8_t* __restrict__ down_w,
    const float* __restrict__ down_s, const __nv_bfloat16* __restrict__ shared_out_row,
    __nv_bfloat16 shared_gate_val, __nv_bfloat16* __restrict__ out_row, int d, int top_k, int inter,
    int hidden) {
    const int lane = threadIdx.x & 31;

    __shared__ __align__(16) uint32_t smid[2048];
    const int total_v4 = (top_k * inter) >> 3;
    const uint4* mid_v4 = reinterpret_cast<const uint4*>(mid_row);
    uint4* smid_v4 = reinterpret_cast<uint4*>(smid);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        smid_v4[i] = mid_v4[i];
    }
    __syncthreads();
    if (d >= hidden) return;

    const int n_blocks = (hidden + 127) >> 7;
    const int k_blocks = (inter + 127) >> 7;
    const int vec16 = inter >> 4;
    float total = 0.0f;

    if (top_k == 8 && vec16 == 32) {
        // 2 batches of 4 experts: preload 4 uint4 weights + scales per batch (4x DRAM MLP).
        const int d_blk = d >> 7;
        const int k_blk = lane >> 3;
#pragma unroll
        for (int b = 0; b < 8; b += 4) {
            uint4 dw_r[4];
            float ds_r[4];
            float tw_r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = b + j;
                const int e = ids_row[slot];
                const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
                dw_r[j] = load_weight_u4(
                    reinterpret_cast<const uint4*>(down_w + row_idx * inter) + lane);
                const uint64_t s_row_base =
                    (static_cast<uint64_t>(e) * n_blocks + d_blk) * k_blocks;
                ds_r[j] = __ldg(down_s + s_row_base + k_blk);
                tw_r[j] = w_row[slot];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = b + j;
                const uint32_t* mp = &smid[slot * (inter >> 1) + lane * 8];
                const float acc = warp_sum(dot16_e4m3_bf16(mp, dw_r[j]) * ds_r[j]);
                const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
                total = fmaf(exp_bf, tw_r[j], total);
            }
        }
    } else {
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = ids_row[slot];
            const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;
            const uint4* dw = reinterpret_cast<const uint4*>(down_w + row_idx * inter);
            const uint64_t s_row_base = (static_cast<uint64_t>(e) * n_blocks + (d >> 7)) * k_blocks;
            const uint32_t* mp = &smid[slot * (inter >> 1)];

            float acc = 0.0f;
            for (int v = lane; v < vec16; v += 32) {
                acc = fmaf(dot16_e4m3_bf16(&mp[v * 8], load_weight_u4(dw + v)),
                           __ldg(down_s + s_row_base + (v >> 3)), acc);
            }
            acc = warp_sum(acc);
            const float exp_bf = bf16_to_f32(f32_to_bf16(acc));
            total = fmaf(exp_bf, w_row[slot], total);
        }
    }

    if (lane == 0) {
        const float sg = sigmoidf_fast(bf16_to_f32(shared_gate_val));
        const float sh = bf16_to_f32(shared_out_row[d]);
        out_row[d] = f32_to_bf16(fmaf(sg, sh, total));
    }
}

// Decode (B=1) block-128x128 FP8-E4M3 routed expert gate + up + SwiGLU.
// `weight_scale_inv` layout: `[num_experts, ceil(inter/128), ceil(hidden/128)]`.
// Grid: (top_k, ceil(inter / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_gate_up_fp8_b128_decode(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ mid, int inter, int hidden) {
    const int slot = blockIdx.x;
    experts_gate_up_fp8_b128_body(x, topk_ids[slot], gate_w, gate_s, up_w, up_s,
                                  mid + static_cast<uint64_t>(slot) * inter, inter, hidden);
}

// Multi-row (`rows = 2..8`) block-128x128 FP8-E4M3 routed expert gate + up + SwiGLU.
// Grid: (rows * top_k, ceil(inter / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_gate_up_fp8_b128_rows(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_s,
    __nv_bfloat16* __restrict__ mid, int rows, int top_k, int inter, int hidden) {
    const int pair = blockIdx.x;
    const int r = pair / top_k;
    if (r >= rows) return;
    experts_gate_up_fp8_b128_body(x + static_cast<uint64_t>(r) * hidden, topk_ids[pair], gate_w,
                                  gate_s, up_w, up_s, mid + static_cast<uint64_t>(pair) * inter,
                                  inter, hidden);
}

// Decode (B=1) block-128x128 FP8-E4M3 routed expert down projection + combine + shared fuse.
// Grid: ceil(hidden / 4), Block: 128.
extern "C" __global__ void qwen4_experts_down_combine_fp8_b128_decode(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ down_w,
    const float* __restrict__ down_s, const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate, __nv_bfloat16* __restrict__ out, int top_k,
    int inter, int hidden) {
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5);
    experts_down_combine_fp8_b128_body(mid, topk_ids, topk_weights, down_w, down_s, shared_out,
                                       shared_gate[0], out, d, top_k, inter, hidden);
}

// Multi-row (`rows = 2..8`) block-128x128 FP8-E4M3 routed expert down projection + combine + fuse.
// Grid: (rows, ceil(hidden / 4)), Block: 128.
extern "C" __global__ void qwen4_experts_down_combine_fp8_b128_rows(
    const __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ down_w,
    const float* __restrict__ down_s, const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate, __nv_bfloat16* __restrict__ out, int rows,
    int top_k, int inter, int hidden) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int d = blockIdx.y * 4 + (threadIdx.x >> 5);
    experts_down_combine_fp8_b128_body(
        mid + static_cast<uint64_t>(r) * top_k * inter, topk_ids + r * top_k,
        topk_weights + r * top_k, down_w, down_s, shared_out + static_cast<uint64_t>(r) * hidden,
        shared_gate[r], out + static_cast<uint64_t>(r) * hidden, d, top_k, inter, hidden);
}

// ---------------------------------------------------------------------------
// 10. Teacher-forcing Perplexity, Entropy, Log-Prob Dump & Exact Full-Vocab KL
// ---------------------------------------------------------------------------

// Exact F32/F64 log-softmax evaluation over `[rows, vocab]` BF16 logits.
// Writes per-row `target_logp`, Shannon `entropy`, `top1_id`, `top1_logp`, and optionally full
// `[rows, vocab]` F32 log-probs when `out_logp != nullptr`.
// Grid: rows, Block: 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void qwen4_log_softmax_eval(
    const __nv_bfloat16* __restrict__ logits, const uint32_t* __restrict__ targets,
    float* __restrict__ out_logp, float* __restrict__ out_target_logp,
    float* __restrict__ out_entropy, uint32_t* __restrict__ out_top1_id,
    float* __restrict__ out_top1_logp, int rows, int vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    __shared__ double s_d[32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_logits = logits + static_cast<uint64_t>(r) * vocab;
    const bool aligned8 = ((vocab & 7) == 0);

    // Pass 1: find max logit and argmax token ID.
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    auto consider = [&](float v, uint32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    };

    if (aligned8) {
        const int vec8 = vocab >> 3;
        const uint4* lv = reinterpret_cast<const uint4*>(row_logits);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 q = lv[i];
            const uint32_t base = static_cast<uint32_t>(i << 3);
            consider(bf16_lo(q.x), base + 0);
            consider(bf16_hi(q.x), base + 1);
            consider(bf16_lo(q.y), base + 2);
            consider(bf16_hi(q.y), base + 3);
            consider(bf16_lo(q.z), base + 4);
            consider(bf16_hi(q.z), base + 5);
            consider(bf16_lo(q.w), base + 6);
            consider(bf16_hi(q.w), base + 7);
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            consider(bf16_to_f32(row_logits[i]), static_cast<uint32_t>(i));
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = s_val[lane];
        uint32_t bi = s_idx[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[0] = bv;
            s_idx[0] = bi;
        }
    }
    __syncthreads();

    const float max_val = s_val[0];
    const uint32_t top1_id = s_idx[0];

    // Pass 2: sum exp(x - max) and (x - max) * exp(x - max) in F64 for exact logZ and entropy.
    double sum_e = 0.0;
    double sum_de = 0.0;
    auto acc_exp = [&](float x) {
        const float d = x - max_val;
        const double e = static_cast<double>(expf(d));
        sum_e += e;
        sum_de += static_cast<double>(d) * e;
    };

    if (aligned8) {
        const int vec8 = vocab >> 3;
        const uint4* lv = reinterpret_cast<const uint4*>(row_logits);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 q = lv[i];
            acc_exp(bf16_lo(q.x));
            acc_exp(bf16_hi(q.x));
            acc_exp(bf16_lo(q.y));
            acc_exp(bf16_hi(q.y));
            acc_exp(bf16_lo(q.z));
            acc_exp(bf16_hi(q.z));
            acc_exp(bf16_lo(q.w));
            acc_exp(bf16_hi(q.w));
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            acc_exp(bf16_to_f32(row_logits[i]));
        }
    }

    sum_e = block_sum_1024_f64(sum_e, s_d);
    sum_de = block_sum_1024_f64(sum_de, s_d);
    const double log_z = log(sum_e);
    const double lse = static_cast<double>(max_val) + log_z;

    // Pass 3 (optional): materialize exact F32 full-vocab log-probs.
    if (out_logp != nullptr) {
        float* row_out = out_logp + static_cast<uint64_t>(r) * vocab;
        if (aligned8) {
            const int vec8 = vocab >> 3;
            const uint4* lv = reinterpret_cast<const uint4*>(row_logits);
            float4* ov = reinterpret_cast<float4*>(row_out);
            for (int i = tid; i < vec8; i += blockDim.x) {
                const uint4 q = lv[i];
                float4 a, b;
                a.x = static_cast<float>(static_cast<double>(bf16_lo(q.x)) - lse);
                a.y = static_cast<float>(static_cast<double>(bf16_hi(q.x)) - lse);
                a.z = static_cast<float>(static_cast<double>(bf16_lo(q.y)) - lse);
                a.w = static_cast<float>(static_cast<double>(bf16_hi(q.y)) - lse);
                b.x = static_cast<float>(static_cast<double>(bf16_lo(q.z)) - lse);
                b.y = static_cast<float>(static_cast<double>(bf16_hi(q.z)) - lse);
                b.z = static_cast<float>(static_cast<double>(bf16_lo(q.w)) - lse);
                b.w = static_cast<float>(static_cast<double>(bf16_hi(q.w)) - lse);
                ov[i * 2] = a;
                ov[i * 2 + 1] = b;
            }
        } else {
            for (int i = tid; i < vocab; i += blockDim.x) {
                row_out[i] = static_cast<float>(static_cast<double>(bf16_to_f32(row_logits[i])) - lse);
            }
        }
    }

    if (tid == 0) {
        const uint32_t tgt = targets[r];
        const float tgt_logit =
            (tgt < static_cast<uint32_t>(vocab)) ? bf16_to_f32(row_logits[tgt]) : 0.0f;
        out_target_logp[r] = static_cast<float>(static_cast<double>(tgt_logit) - lse);
        out_entropy[r] = static_cast<float>(fmax(0.0, log_z - sum_de / sum_e));
        out_top1_id[r] = top1_id;
        out_top1_logp[r] = static_cast<float>(static_cast<double>(max_val) - lse);
    }
}

// Exact full-vocabulary comparison between saved F32 reference log-probs `[rows, vocab]` and
// test BF16 logits `[rows, vocab]`: computes exact forward KL(ref || test), reverse KL(test || ref),
// Jensen-Shannon divergence, ref/test target log-probs, ref/test entropies, top-1 agreement, and
// top-5 containment (whether argmax(ref) is among top-5 of test).
// Grid: rows, Block: 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void qwen4_compare_logprobs_f32(
    const float* __restrict__ ref_logp, const __nv_bfloat16* __restrict__ test_logits,
    const uint32_t* __restrict__ targets, float* __restrict__ out_ref_target_logp,
    float* __restrict__ out_test_target_logp, float* __restrict__ out_ref_entropy,
    float* __restrict__ out_test_entropy, float* __restrict__ out_kl_fwd,
    float* __restrict__ out_kl_rev, float* __restrict__ out_jsd,
    uint32_t* __restrict__ out_top1_agree, uint32_t* __restrict__ out_top5_hit,
    uint32_t* __restrict__ out_test_top1_id, int rows, int vocab) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_tval[32];
    __shared__ uint32_t s_tidx[32];
    __shared__ float s_rval[32];
    __shared__ uint32_t s_ridx[32];
    __shared__ double s_d[32];
    __shared__ uint32_t s_u[32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row_ref = ref_logp + static_cast<uint64_t>(r) * vocab;
    const __nv_bfloat16* row_test = test_logits + static_cast<uint64_t>(r) * vocab;
    const bool aligned8 = ((vocab & 7) == 0);

    // Pass 1: find argmax & max of both test_logits and ref_logp.
    float t_best_v = -FLT_MAX;
    uint32_t t_best_i = 0u;
    float r_best_v = -FLT_MAX;
    uint32_t r_best_i = 0u;
    auto consider_t = [&](float v, uint32_t idx) {
        if (v > t_best_v || (v == t_best_v && idx < t_best_i)) {
            t_best_v = v;
            t_best_i = idx;
        }
    };
    auto consider_r = [&](float v, uint32_t idx) {
        if (v > r_best_v || (v == r_best_v && idx < r_best_i)) {
            r_best_v = v;
            r_best_i = idx;
        }
    };

    if (aligned8) {
        const int vec8 = vocab >> 3;
        const uint4* tv = reinterpret_cast<const uint4*>(row_test);
        const float4* rv = reinterpret_cast<const float4*>(row_ref);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 tq = tv[i];
            const float4 ra = rv[i * 2];
            const float4 rb = rv[i * 2 + 1];
            const uint32_t base = static_cast<uint32_t>(i << 3);
            consider_t(bf16_lo(tq.x), base + 0);
            consider_t(bf16_hi(tq.x), base + 1);
            consider_t(bf16_lo(tq.y), base + 2);
            consider_t(bf16_hi(tq.y), base + 3);
            consider_t(bf16_lo(tq.z), base + 4);
            consider_t(bf16_hi(tq.z), base + 5);
            consider_t(bf16_lo(tq.w), base + 6);
            consider_t(bf16_hi(tq.w), base + 7);
            consider_r(ra.x, base + 0);
            consider_r(ra.y, base + 1);
            consider_r(ra.z, base + 2);
            consider_r(ra.w, base + 3);
            consider_r(rb.x, base + 4);
            consider_r(rb.y, base + 5);
            consider_r(rb.z, base + 6);
            consider_r(rb.w, base + 7);
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            const uint32_t u = static_cast<uint32_t>(i);
            consider_t(bf16_to_f32(row_test[i]), u);
            consider_r(row_ref[i], u);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float otv = __shfl_xor_sync(0xffffffffu, t_best_v, offset);
        const uint32_t oti = __shfl_xor_sync(0xffffffffu, t_best_i, offset);
        if (otv > t_best_v || (otv == t_best_v && oti < t_best_i)) {
            t_best_v = otv;
            t_best_i = oti;
        }
        const float orv = __shfl_xor_sync(0xffffffffu, r_best_v, offset);
        const uint32_t ori = __shfl_xor_sync(0xffffffffu, r_best_i, offset);
        if (orv > r_best_v || (orv == r_best_v && ori < r_best_i)) {
            r_best_v = orv;
            r_best_i = ori;
        }
    }
    if (lane == 0) {
        s_tval[warp] = t_best_v;
        s_tidx[warp] = t_best_i;
        s_rval[warp] = r_best_v;
        s_ridx[warp] = r_best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = s_tval[lane];
        uint32_t ti = s_tidx[lane];
        float rv = s_rval[lane];
        uint32_t ri = s_ridx[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float otv = __shfl_xor_sync(0xffffffffu, tv, offset);
            const uint32_t oti = __shfl_xor_sync(0xffffffffu, ti, offset);
            if (otv > tv || (otv == tv && oti < ti)) {
                tv = otv;
                ti = oti;
            }
            const float orv = __shfl_xor_sync(0xffffffffu, rv, offset);
            const uint32_t ori = __shfl_xor_sync(0xffffffffu, ri, offset);
            if (orv > rv || (orv == rv && ori < ri)) {
                rv = orv;
                ri = ori;
            }
        }
        if (lane == 0) {
            s_tval[0] = tv;
            s_tidx[0] = ti;
            s_ridx[0] = ri;
        }
    }
    __syncthreads();

    const float test_max = s_tval[0];
    const uint32_t test_top1 = s_tidx[0];
    const uint32_t ref_top1 = s_ridx[0];
    const float test_at_ref_top1 = bf16_to_f32(row_test[ref_top1]);

    // Pass 2: sum exp(test - test_max) and count test tokens strictly ranking ahead of ref_top1.
    double sum_e = 0.0;
    uint32_t greater_cnt = 0u;
    auto pass2_item = [&](float x, uint32_t idx) {
        sum_e += static_cast<double>(expf(x - test_max));
        if (x > test_at_ref_top1 || (x == test_at_ref_top1 && idx < ref_top1)) {
            greater_cnt += 1u;
        }
    };

    if (aligned8) {
        const int vec8 = vocab >> 3;
        const uint4* tv = reinterpret_cast<const uint4*>(row_test);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 tq = tv[i];
            const uint32_t base = static_cast<uint32_t>(i << 3);
            pass2_item(bf16_lo(tq.x), base + 0);
            pass2_item(bf16_hi(tq.x), base + 1);
            pass2_item(bf16_lo(tq.y), base + 2);
            pass2_item(bf16_hi(tq.y), base + 3);
            pass2_item(bf16_lo(tq.z), base + 4);
            pass2_item(bf16_hi(tq.z), base + 5);
            pass2_item(bf16_lo(tq.w), base + 6);
            pass2_item(bf16_hi(tq.w), base + 7);
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            pass2_item(bf16_to_f32(row_test[i]), static_cast<uint32_t>(i));
        }
    }

    sum_e = block_sum_1024_f64(sum_e, s_d);
    const uint32_t total_greater = block_sum_1024_u32(greater_cnt, s_u);
    const double lse_test = static_cast<double>(test_max) + log(sum_e);

    // Pass 3: accumulate exact full-vocab KL(ref || test), KL(test || ref), JSD, and entropies.
    double kl_fwd = 0.0;
    double kl_rev = 0.0;
    double jsd = 0.0;
    double ref_ent = 0.0;
    double test_ent = 0.0;
    auto pass3_pair = [&](float ref_lp_f, float test_logit_f) {
        const double lp_r = static_cast<double>(ref_lp_f);
        const double lp_t = static_cast<double>(test_logit_f) - lse_test;
        const double p_r = static_cast<double>(expf(ref_lp_f));
        const double p_t = static_cast<double>(expf(static_cast<float>(lp_t)));
        if (p_r > 0.0) {
            kl_fwd += p_r * (lp_r - lp_t);
            ref_ent -= p_r * lp_r;
        }
        if (p_t > 0.0) {
            kl_rev += p_t * (lp_t - lp_r);
            test_ent -= p_t * lp_t;
        }
        const double m = 0.5 * (p_r + p_t);
        if (m > 1e-30) {
            const double log_m = log(m);
            double term = 0.0;
            if (p_r > 0.0) term += p_r * (lp_r - log_m);
            if (p_t > 0.0) term += p_t * (lp_t - log_m);
            jsd += 0.5 * term;
        }
    };

    if (aligned8) {
        const int vec8 = vocab >> 3;
        const uint4* tv = reinterpret_cast<const uint4*>(row_test);
        const float4* rv = reinterpret_cast<const float4*>(row_ref);
        for (int i = tid; i < vec8; i += blockDim.x) {
            const uint4 tq = tv[i];
            const float4 ra = rv[i * 2];
            const float4 rb = rv[i * 2 + 1];
            pass3_pair(ra.x, bf16_lo(tq.x));
            pass3_pair(ra.y, bf16_hi(tq.x));
            pass3_pair(ra.z, bf16_lo(tq.y));
            pass3_pair(ra.w, bf16_hi(tq.y));
            pass3_pair(rb.x, bf16_lo(tq.z));
            pass3_pair(rb.y, bf16_hi(tq.z));
            pass3_pair(rb.z, bf16_lo(tq.w));
            pass3_pair(rb.w, bf16_hi(tq.w));
        }
    } else {
        for (int i = tid; i < vocab; i += blockDim.x) {
            pass3_pair(row_ref[i], bf16_to_f32(row_test[i]));
        }
    }

    kl_fwd = block_sum_1024_f64(kl_fwd, s_d);
    kl_rev = block_sum_1024_f64(kl_rev, s_d);
    jsd = block_sum_1024_f64(jsd, s_d);
    ref_ent = block_sum_1024_f64(ref_ent, s_d);
    test_ent = block_sum_1024_f64(test_ent, s_d);

    if (tid == 0) {
        const uint32_t tgt = targets[r];
        const bool valid_tgt = tgt < static_cast<uint32_t>(vocab);
        out_ref_target_logp[r] = valid_tgt ? row_ref[tgt] : 0.0f;
        out_test_target_logp[r] =
            valid_tgt ? static_cast<float>(static_cast<double>(bf16_to_f32(row_test[tgt])) - lse_test)
                      : 0.0f;
        out_ref_entropy[r] = static_cast<float>(fmax(0.0, ref_ent));
        out_test_entropy[r] = static_cast<float>(fmax(0.0, test_ent));
        out_kl_fwd[r] = static_cast<float>(fmax(0.0, kl_fwd));
        out_kl_rev[r] = static_cast<float>(fmax(0.0, kl_rev));
        out_jsd[r] = static_cast<float>(fmax(0.0, jsd));
        out_top1_agree[r] = (ref_top1 == test_top1) ? 1u : 0u;
        out_top5_hit[r] = (total_greater < 5u) ? 1u : 0u;
        out_test_top1_id[r] = test_top1;
    }
}

// ---------------------------------------------------------------------------
// 11. Qwen 4 DFlash 2 Speculative Drafter Kernels
// ---------------------------------------------------------------------------

namespace {

// 2-tap grouped dynamic convolution over 8 contiguous channels [c0 .. c0 + 7] (all inside
// conv group `c0 / conv_group`, `conv_group = 16`), bit-exact with `draft.cu`'s `conv_vec8`.
__device__ __forceinline__ void dflash2_conv_vec8(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* coef, int side,
                                                  const float (&b0)[8], const float (&b1)[8],
                                                  int row, int c0, int hidden, int conv_group,
                                                  float (&out)[8]) {
    const int conv_groups = hidden / conv_group;
    const int conv_coeffs = 4 * conv_groups;  // 2 sides * 2 taps * conv_groups
    const __nv_bfloat16* d = coef + static_cast<uint64_t>(row) * conv_coeffs +
                             static_cast<uint64_t>(side) * (2 * conv_groups);
    const int g = c0 / conv_group;
    const float d0 = bf16_to_f32(d[g]);
    float x0[8];
    unpack_bf16x8_f32(
        *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(row) * hidden + c0), x0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __fmul_rn(__fadd_rn(b0[i], d0), x0[i]);
    }
    if (row > 0) {
        const float d1 = bf16_to_f32(d[conv_groups + g]);
        float x1[8];
        unpack_bf16x8_f32(
            *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(row - 1) * hidden + c0), x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = fmaf(__fadd_rn(b1[i], d1), x1[i], out[i]);
        }
    }
}

// Per-head standard RMSNorm (NO +1) rounded to BF16, then NeoX half-rotation RoPE with
// BF16 cosine/sine and BF16-rounded products/sums (matching `draft.cu`'s `kRopeBf16Ops`).
// Block: 64 threads (`head_dim = 128`, thread i rotates elements i and i + 64).
__device__ __forceinline__ void dflash2_norm_rope_head_128(const __nv_bfloat16* in,
                                                           __nv_bfloat16* out,
                                                           const __nv_bfloat16* weight,
                                                           const float* inv_freq, int pos,
                                                           float eps) {
    constexpr int kHeadDim = 128;
    constexpr int kHalf = 64;
    __shared__ float partial[2];
    const int i = threadIdx.x;
    const float x1 = bf16_to_f32(in[i]);
    const float x2 = bf16_to_f32(in[i + kHalf]);
    const float s = warp_sum(fmaf(x1, x1, x2 * x2));
    if ((i & 31) == 0) partial[i >> 5] = s;
    __syncthreads();
    const float inv = 1.0f / sqrtf((partial[0] + partial[1]) / static_cast<float>(kHeadDim) + eps);
    const float n1 = round_bf16_f32(__fmul_rn(__fmul_rn(x1, inv), bf16_to_f32(weight[i])));
    const float n2 = round_bf16_f32(__fmul_rn(__fmul_rn(x2, inv), bf16_to_f32(weight[i + kHalf])));
    double sin_d, cos_d;
    sincos(static_cast<double>(pos) * static_cast<double>(inv_freq[i]), &sin_d, &cos_d);
    const float sin_f = round_bf16_f32(static_cast<float>(sin_d));
    const float cos_f = round_bf16_f32(static_cast<float>(cos_d));
    out[i] = f32_to_bf16(
        __fsub_rn(round_bf16_f32(__fmul_rn(n1, cos_f)), round_bf16_f32(__fmul_rn(n2, sin_f))));
    out[i + kHalf] = f32_to_bf16(
        __fadd_rn(round_bf16_f32(__fmul_rn(n2, cos_f)), round_bf16_f32(__fmul_rn(n1, sin_f))));
}

}  // namespace

// Copies a single-stream hidden state `[rows, hidden]` (e.g. `post_next_hc_mix` output)
// into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_copy_tap(const __nv_bfloat16* __restrict__ src,
                                          __nv_bfloat16* __restrict__ taps, int rows, int hidden,
                                          int num_taps, int tap_idx) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint64_t src_base = static_cast<uint64_t>(r) * hidden;
    const uint64_t dst_base = (static_cast<uint64_t>(r) * num_taps + tap_idx) * hidden;
    if ((hidden & 7) == 0) {
        const int vec8 = hidden >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src + src_base);
        uint4* dv = reinterpret_cast<uint4*>(taps + dst_base);
        for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
            dv[i] = sv[i];
        }
        return;
    }
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        taps[dst_base + d] = src[src_base + d];
    }
}

// Collapses 4-stream hyper-connection hidden state `[rows, hc_count, hidden]` via unweighted F32
// arithmetic mean into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_hc_mean_tap(const __nv_bfloat16* __restrict__ hyper,
                                             __nv_bfloat16* __restrict__ taps, int rows,
                                             int hidden, int hc_count, int num_taps, int tap_idx) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const uint64_t src_row = static_cast<uint64_t>(r) * hc_count * hidden;
    const uint64_t dst_base = (static_cast<uint64_t>(r) * num_taps + tap_idx) * hidden;

    if ((hidden & 7) == 0) {
        const int vec8 = hidden >> 3;
        uint4* dst = reinterpret_cast<uint4*>(taps + dst_base);
        for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < hc_count; ++s) {
                const uint4 q =
                    reinterpret_cast<const uint4*>(hyper + src_row + static_cast<uint64_t>(s) * hidden)[i];
                acc[0] += bf16_lo(q.x);
                acc[1] += bf16_hi(q.x);
                acc[2] += bf16_lo(q.y);
                acc[3] += bf16_hi(q.y);
                acc[4] += bf16_lo(q.z);
                acc[5] += bf16_hi(q.z);
                acc[6] += bf16_lo(q.w);
                acc[7] += bf16_hi(q.w);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= inv_hc;
            dst[i] = pack_bf16x8_f32(acc);
        }
        return;
    }

    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < hc_count; ++s) {
            acc += bf16_to_f32(hyper[src_row + static_cast<uint64_t>(s) * hidden + d]);
        }
        taps[dst_base + d] = f32_to_bf16(acc * inv_hc);
    }
}

// Standard RMSNorm for DFlash 2: `out = bf16((x_f32 * inv_rms) * w_f32)` (NO `+ 1.0f`).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_dflash2_rms_norm(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* __restrict__ w,
                                                  __nv_bfloat16* __restrict__ out, int rows,
                                                  int hidden, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    pdl_wait();
    pdl_trigger();
    __shared__ float smem[8];
    const uint64_t base = static_cast<uint64_t>(r) * hidden;

    float sum_sq = 0.0f;
    if ((hidden & 7) == 0) {
        const int vec8 = hidden >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x + base);
        for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
            float v[8];
            unpack_bf16x8_f32(xv[i], v);
#pragma unroll
            for (int j = 0; j < 8; ++j) sum_sq = fmaf(v[j], v[j], sum_sq);
        }
        const float inv =
            1.0f / sqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(hidden) + eps);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4* ov = reinterpret_cast<uint4*>(out + base);
        for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
            float v[8], wf[8];
            unpack_bf16x8_f32(xv[i], v);
            unpack_bf16x8_f32(wv[i], wf);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], inv), wf[j]);
            ov[i] = pack_bf16x8_f32(v);
        }
        return;
    }

    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = bf16_to_f32(x[base + d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv = 1.0f / sqrtf(block_sum_256(sum_sq, smem) / static_cast<float>(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = bf16_to_f32(x[base + d]);
        out[base + d] = f32_to_bf16(__fmul_rn(__fmul_rn(v, inv), bf16_to_f32(w[d])));
    }
}

// Builds DFlash 2 block input `[block_size, hidden]`:
// row 0 = raw `embed[*anchor_ptr]` (NO embed_norm), rows `1..block_size` = raw `embed[mask_token_id]`.
// Grid: (block_size, ceil(hidden / 256), 1), Block: 256.
extern "C" __global__ void qwen4_dflash2_block_input(const int32_t* anchor_ptr,
                                                     const __nv_bfloat16* __restrict__ embed,
                                                     int vocab, int mask_token_id,
                                                     __nv_bfloat16* __restrict__ out,
                                                     int block_size, int hidden) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= block_size || d >= hidden) return;
    pdl_wait();
    pdl_trigger();
    const int32_t tok = (r == 0) ? anchor_ptr[0] : mask_token_id;
    const bool valid = tok >= 0 && tok < vocab;
    out[static_cast<uint64_t>(r) * hidden + d] =
        valid ? embed[static_cast<uint64_t>(tok) * hidden + d] : f32_to_bf16(0.0f);
}

// Builds DMTP dual-anchor block input `[block_size, hc_count, hidden]`:
// - row 0 = `embed[*anchor_ptr]`
// - row 1 = `bf16(embed[*t1_ptr] + t1_delta)` (low-rank MTP residual on T1 only)
// - rows `2..block_size` = `embed[mask_token_id]`
// Repeats each row across `hc_count` hyper-connection streams and writes
// `select_control[2] = *t1_ptr` so the candidate selector anchors on T1 with zero CPU sync.
// Grid: (block_size, ceil(hidden / 256), 1), Block: 256.
extern "C" __global__ void qwen4_dmtp_block_input(const int32_t* __restrict__ anchor_ptr,
                                                  const uint32_t* __restrict__ t1_ptr,
                                                  const __nv_bfloat16* __restrict__ t1_delta,
                                                  const __nv_bfloat16* __restrict__ embed,
                                                  int vocab, int mask_token_id,
                                                  __nv_bfloat16* __restrict__ out,
                                                  int32_t* __restrict__ select_control,
                                                  int block_size, int hidden, int hc_count) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= block_size || d >= hidden) return;
    const uint32_t t1_u = t1_ptr[0];
    if (r == 0 && d == 0 && select_control != nullptr) {
        select_control[2] = static_cast<int32_t>(t1_u);
    }
    const int32_t tok = (r == 0) ? anchor_ptr[0]
                        : (r == 1) ? static_cast<int32_t>(t1_u)
                                   : mask_token_id;
    const bool valid = tok >= 0 && tok < vocab;
    __nv_bfloat16 val =
        valid ? embed[static_cast<uint64_t>(tok) * hidden + d] : f32_to_bf16(0.0f);
    if (r == 1) {
        val = f32_to_bf16(__fadd_rn(bf16_to_f32(val), bf16_to_f32(t1_delta[d])));
    }
    const uint64_t row_base = static_cast<uint64_t>(r) * hc_count * hidden + d;
    for (int s = 0; s < hc_count; ++s) {
        out[row_base + static_cast<uint64_t>(s) * hidden] = val;
    }
}

// DFlash 2 2-tap grouped dynamic convolution for `side` (0 = input mix, 1 = output mix).
// When `clip_abs > 0.0f`, clamps output elements to `[-clip_abs, clip_abs]` (for `clip_mlp_output`).
// `x`: BF16 `[rows, hidden]`, `coef`: BF16 `[rows, 4 * (hidden / conv_group)]`,
// `base_kernel`: BF16 `[2, 2, hidden]`, `out`: BF16 `[rows, hidden]`.
// Grid: (rows, 1, 1), Block: 256. Requires `hidden % 8 == 0` and `conv_group % 8 == 0`.
extern "C" __global__ void qwen4_dflash2_conv(const __nv_bfloat16* x,
                                              const __nv_bfloat16* coef, int side,
                                              const __nv_bfloat16* __restrict__ base_kernel,
                                              __nv_bfloat16* __restrict__ out, int rows,
                                              int hidden, int conv_group, float clip_abs) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    pdl_wait();
    pdl_trigger();
    const int vec8 = hidden >> 3;
    const __nv_bfloat16* b = base_kernel + static_cast<uint64_t>(side) * 2 * hidden;
    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        const int c0 = i * 8;
        float b0[8], b1[8], v[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + c0), b0);
        if (row > 0) {
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + hidden + c0), b1);
        }
        dflash2_conv_vec8(x, coef, side, b0, b1, row, c0, hidden, conv_group, v);
        if (clip_abs > 0.0f) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = fminf(fmaxf(v[j], -clip_abs), clip_abs);
            }
        }
        *reinterpret_cast<uint4*>(out + static_cast<uint64_t>(row) * hidden + c0) =
            pack_bf16x8_f32(v);
    }
}

// DFlash 2 fused side-1 output convolution + residual add + standard RMSNorm (NO +1),
// bit-exact with `draft_conv_add_rms_norm` in `draft.cu`.
// Grid: (rows, 1, 1), Block: 256. Requires `hidden % 8 == 0` and `conv_group % 8 == 0`.
extern "C" __global__ void qwen4_dflash2_conv_add_rms_norm(
    const __nv_bfloat16* x, const __nv_bfloat16* coef,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int rows,
    int hidden, int conv_group, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    const int vec8 = hidden >> 3;
    const __nv_bfloat16* b = base_kernel + static_cast<uint64_t>(2) * hidden;

    if (vec8 == 256) {
        // Fast single-pass path for `hidden = 2048` (each of 256 threads owns 8 channels).
        // Preload read-only `base_kernel` and `norm_w` before `pdl_wait()`.
        const int c0 = threadIdx.x * 8;
        float b0[8], b1[8], w[8], v[8], res[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + c0), b0);
        if (row > 0) {
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + hidden + c0), b1);
        }
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(norm_w + c0), w);
        pdl_wait();
        pdl_trigger();
        dflash2_conv_vec8(x, coef, 1, b0, b1, row, c0, hidden, conv_group, v);
        const uint64_t base_idx = static_cast<uint64_t>(row) * hidden + c0;
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(residual + base_idx), res);
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __fadd_rn(res[i], round_bf16_f32(v[i]));
            sq = fmaf(v[i], v[i], sq);
        }
        *reinterpret_cast<uint4*>(residual + base_idx) = pack_bf16x8_f32(v);
        const float inv =
            1.0f / sqrtf(block_sum_256(sq, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __fmul_rn(__fmul_rn(v[i], inv), w[i]);
        }
        *reinterpret_cast<uint4*>(out + base_idx) = pack_bf16x8_f32(v);
        return;
    }

    pdl_wait();
    pdl_trigger();
    float sq = 0.0f;
    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        const int c0 = i * 8;
        float b0[8], b1[8], v[8], res[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + c0), b0);
        if (row > 0) {
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(b + hidden + c0), b1);
        }
        dflash2_conv_vec8(x, coef, 1, b0, b1, row, c0, hidden, conv_group, v);
        const uint64_t base_idx = static_cast<uint64_t>(row) * hidden + c0;
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(residual + base_idx), res);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __fadd_rn(res[j], round_bf16_f32(v[j]));
            sq = fmaf(v[j], v[j], sq);
        }
        *reinterpret_cast<uint4*>(residual + base_idx) = pack_bf16x8_f32(v);
    }
    const float inv = 1.0f / sqrtf(block_sum_256(sq, smem) / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        const int c0 = i * 8;
        const uint64_t base_idx = static_cast<uint64_t>(row) * hidden + c0;
        float res[8], w[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(residual + base_idx), res);
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(norm_w + c0), w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            res[j] = __fmul_rn(__fmul_rn(res[j], inv), w[j]);
        }
        *reinterpret_cast<uint4*>(out + base_idx) = pack_bf16x8_f32(res);
    }
}

// DFlash 2 per-head standard RMSNorm + NeoX RoPE (head_dim = 128) + sliding ring KV store.
// When `q != nullptr`, norms + rotates Q heads in-place AND norms + rotates K & stores K/V.
// When `q == nullptr`, only norms + rotates K & stores K/V (context commit).
// Grid: (rows, (q != nullptr ? q_heads : 0) + kv_heads, 1), Block: 64.
extern "C" __global__ void qwen4_dflash2_rope_store(
    __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, const float* __restrict__ inv_freq,
    __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
    const int32_t* start_pos_ptr, int rows, int q_heads, int kv_heads, int ring_slots,
    float eps) {
    constexpr int kHeadDim = 128;
    constexpr int kHalf = 64;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int i = threadIdx.x;
    if (r >= rows || i >= kHalf) return;
    pdl_wait();
    pdl_trigger();

    const int pos = start_pos_ptr[0] + r;
    const int active_q = (q != nullptr) ? q_heads : 0;
    if (bh < active_q) {
        __nv_bfloat16* q_head = q + (static_cast<uint64_t>(r) * q_heads + bh) * kHeadDim;
        dflash2_norm_rope_head_128(q_head, q_head, q_norm, inv_freq, pos, eps);
        return;
    }

    const int kh = bh - active_q;
    if (kh >= kv_heads) return;
    // If a single launch spans more than `ring_slots` rows, earlier rows would be overwritten
    // by `r + ring_slots` — skip them to avoid concurrent writes to the same ring slot.
    if (r + ring_slots < rows) return;
    const uint64_t in_off = (static_cast<uint64_t>(r) * kv_heads + kh) * kHeadDim;
    const int slot = pos % ring_slots;
    const uint64_t ring_off = (static_cast<uint64_t>(slot) * kv_heads + kh) * kHeadDim;
    dflash2_norm_rope_head_128(k + in_off, k_ring + ring_off, k_norm, inv_freq, pos, eps);
    v_ring[ring_off + i] = v[in_off + i];
    v_ring[ring_off + i + kHalf] = v[in_off + i + kHalf];
}

// DFlash 2 sliding-window GQA block attention (`head_dim = 128`, `q_heads = 16`, `kv_heads = 2`,
// `sliding_window = 2048`, `ring_slots = 2056`).
// For anchor `P = *start_pos_ptr`, row `r in 0..rows` attends to `[max(0, P + r - (window - 1)), end_k)`
// where `end_k = causal_block ? (P + r + 1) : (P + rows)`.
// Each CTA processes up to 8 query rows for one Q-head (8x less K/V ring traffic than 1-row CTAs).
// 8 warps split the KV window in 16-token tiles with zero `__syncthreads()` inside the KV loop,
// using `cp.async` + `ldmatrix` + Tensor Core `mma_bf16_m16n8k16` for both `K @ Q^T` and split-BF16
// `V^T @ (P_hi + P_lo)^T` (15-bit mantissa accuracy on P, <1e-4 vs F32 CPU reference), followed by
// one cross-warp online-softmax merge in SMEM.
// Grid: (ceil(rows / 8), q_heads, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_dflash2_attention(
    const __nv_bfloat16* q, const __nv_bfloat16* k_ring,
    const __nv_bfloat16* v_ring, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* start_pos_ptr, int rows, int q_heads, int kv_heads,
    int sliding_window, int ring_slots, int causal_block) {
    using siphon_ptx::cp_async16_cg_zfill;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kStride = 136;  // 272 B = 68 banks (4 mod 32) -> 0 bank conflicts on ldmatrix/s_q
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    const int row_base = static_cast<int>(blockIdx.x) * 8;
    const int qh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row_base >= rows || qh >= q_heads) return;

    pdl_wait();
    pdl_trigger();

    const int tile_rows = min(8, rows - row_base);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kh = qh / (q_heads / kv_heads);
    const int anchor_pos = start_pos_ptr[0];
    const int cta_k_start = max(0, anchor_pos + row_base - (sliding_window - 1));
    const int cta_k_end =
        (causal_block != 0) ? (anchor_pos + row_base + tile_rows) : (anchor_pos + rows);

    // 34,816 B + 6,144 B + 2,176 B = 43,136 B (< 48 KiB -> 2 CTAs/SM on sm_89 & sm_120a).
    __shared__ __align__(16) union {
        __nv_bfloat16 kv[8][16][kStride];
        float red_o[8][8][kHeadDim];
    } smem;
    __shared__ __align__(16) union {
        __nv_bfloat16 p[2][8][8][24];
        struct {
            float m[8][8];
            float l[8][8];
        } red;
    } smem_p;
    __shared__ __align__(16) __nv_bfloat16 s_q[8][kStride];

    // Cooperatively load up to 8 Q rows into SMEM (zero-padding inactive rows).
    const int qr = tid >> 4;
    const int qc = tid & 15;
    if (qr < 8) {
        if (qr < tile_rows) {
            const uint64_t q_off =
                (static_cast<uint64_t>(row_base + qr) * q_heads + qh) * kHeadDim;
            reinterpret_cast<uint4*>(s_q[qr])[qc] = reinterpret_cast<const uint4*>(q + q_off)[qc];
        } else {
            reinterpret_cast<uint4*>(s_q[qr])[qc] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int r0 = row_base + 2 * t;
    const int r1 = r0 + 1;
    const int my_k_start0 = max(0, anchor_pos + r0 - (sliding_window - 1));
    const int my_k_end0 = (causal_block != 0) ? (anchor_pos + r0 + 1) : (anchor_pos + rows);
    const int my_k_start1 = max(0, anchor_pos + r1 - (sliding_window - 1));
    const int my_k_end1 = (causal_block != 0) ? (anchor_pos + r1 + 1) : (anchor_pos + rows);

    float m_i0 = -INFINITY;
    float l_i0 = 0.0f;
    float m_i1 = -INFINITY;
    float l_i1 = 0.0f;
    float o_acc[8][4];
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int cp_tok_half = lane >> 4;
    const int cp_col = lane & 15;
    const int k_ldm_row = lane & 15;
    const int k_ldm_col8 = (lane >> 4) * 8;
    const int v_ldm_row = (lane & 7) + 8 * (lane >> 4);
    const int v_ldm_col8 = ((lane >> 3) & 1) * 8;

    auto copy_kv_tile = [&](const __nv_bfloat16* ring, int tile_k, int base_slot) {
#pragma unroll
        for (int q_it = 0; q_it < 8; ++q_it) {
            const int tok = q_it * 2 + cp_tok_half;
            const int kp = tile_k + tok;
            const bool valid = kp < cta_k_end;
            int slot = 0;
            if (valid) {
                if (ring_slots >= 16) {
                    slot = base_slot + tok;
                    if (slot >= ring_slots) slot -= ring_slots;
                } else {
                    slot = kp % ring_slots;
                }
            }
            const uint64_t kv_off =
                (static_cast<uint64_t>(slot) * kv_heads + kh) * kHeadDim + cp_col * 8;
            cp_async16_cg_zfill(smem_addr(&smem.kv[warp][tok][cp_col * 8]), ring + kv_off,
                                valid ? 16 : 0);
        }
        cp_async_commit();
    };

    for (int tile_k = cta_k_start + warp * 16; tile_k < cta_k_end; tile_k += 128) {
        const int base_slot = tile_k % ring_slots;
        copy_kv_tile(k_ring, tile_k, base_slot);
        cp_async_wait<0>();
        __syncwarp();

        // S[16, 8] = K[16, 128] @ Q^T[128, 8]
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k_step = 0; k_step < 8; ++k_step) {
            uint32_t a[4];
            ldmatrix_x4(a, smem_addr(&smem.kv[warp][k_ldm_row][k_step * 16 + k_ldm_col8]));
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_q[g][k_step * 16 + 2 * t]);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(&s_q[g][k_step * 16 + 8 + 2 * t]);
            mma_bf16_m16n8k16(s, a[0], a[1], a[2], a[3], b0, b1);
        }

        // Done reading K from `smem.kv[warp]`: launch V `cp.async` to overlap with softmax.
        __syncwarp();
        copy_kv_tile(v_ring, tile_k, base_slot);

        const int k0 = tile_k + g;
        const int k8 = tile_k + g + 8;
        s[0] = (r0 < rows && k0 >= my_k_start0 && k0 < my_k_end0) ? __fmul_rn(s[0], kScale)
                                                                  : -INFINITY;
        s[1] = (r1 < rows && k0 >= my_k_start1 && k0 < my_k_end1) ? __fmul_rn(s[1], kScale)
                                                                  : -INFINITY;
        s[2] = (r0 < rows && k8 >= my_k_start0 && k8 < my_k_end0) ? __fmul_rn(s[2], kScale)
                                                                  : -INFINITY;
        s[3] = (r1 < rows && k8 >= my_k_start1 && k8 < my_k_end1) ? __fmul_rn(s[3], kScale)
                                                                  : -INFINITY;

        float m_tile0 = fmaxf(s[0], s[2]);
        float m_tile1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, off));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, off));
        }

        const bool has0 = m_tile0 > -INFINITY;
        const float m_new0 = has0 ? fmaxf(m_i0, m_tile0) : m_i0;
        const float alpha0 = has0 ? ((l_i0 > 0.0f) ? expf(m_i0 - m_new0) : 0.0f) : 1.0f;
        const float p0 = (has0 && s[0] > -INFINITY) ? expf(s[0] - m_new0) : 0.0f;
        const float p2 = (has0 && s[2] > -INFINITY) ? expf(s[2] - m_new0) : 0.0f;
        float l_tile0 = p0 + p2;
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, off);
        }
        if (has0) {
            l_i0 = fmaf(l_i0, alpha0, l_tile0);
            m_i0 = m_new0;
            if (alpha0 != 1.0f) {
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    o_acc[dk][0] *= alpha0;
                    o_acc[dk][2] *= alpha0;
                }
            }
        }

        const bool has1 = m_tile1 > -INFINITY;
        const float m_new1 = has1 ? fmaxf(m_i1, m_tile1) : m_i1;
        const float alpha1 = has1 ? ((l_i1 > 0.0f) ? expf(m_i1 - m_new1) : 0.0f) : 1.0f;
        const float p1 = (has1 && s[1] > -INFINITY) ? expf(s[1] - m_new1) : 0.0f;
        const float p3 = (has1 && s[3] > -INFINITY) ? expf(s[3] - m_new1) : 0.0f;
        float l_tile1 = p1 + p3;
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, off);
        }
        if (has1) {
            l_i1 = fmaf(l_i1, alpha1, l_tile1);
            m_i1 = m_new1;
            if (alpha1 != 1.0f) {
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    o_acc[dk][1] *= alpha1;
                    o_acc[dk][3] *= alpha1;
                }
            }
        }

        const __nv_bfloat16 p0_hi = f32_to_bf16(p0);
        const __nv_bfloat16 p1_hi = f32_to_bf16(p1);
        const __nv_bfloat16 p2_hi = f32_to_bf16(p2);
        const __nv_bfloat16 p3_hi = f32_to_bf16(p3);
        const __nv_bfloat16 p0_lo = f32_to_bf16(p0 - bf16_to_f32(p0_hi));
        const __nv_bfloat16 p1_lo = f32_to_bf16(p1 - bf16_to_f32(p1_hi));
        const __nv_bfloat16 p2_lo = f32_to_bf16(p2 - bf16_to_f32(p2_hi));
        const __nv_bfloat16 p3_lo = f32_to_bf16(p3 - bf16_to_f32(p3_hi));

        smem_p.p[0][warp][2 * t][g] = p0_hi;
        smem_p.p[0][warp][2 * t][g + 8] = p2_hi;
        smem_p.p[0][warp][2 * t + 1][g] = p1_hi;
        smem_p.p[0][warp][2 * t + 1][g + 8] = p3_hi;
        smem_p.p[1][warp][2 * t][g] = p0_lo;
        smem_p.p[1][warp][2 * t][g + 8] = p2_lo;
        smem_p.p[1][warp][2 * t + 1][g] = p1_lo;
        smem_p.p[1][warp][2 * t + 1][g + 8] = p3_lo;

        cp_async_wait<0>();
        __syncwarp();

        // O^T[128, 8] += V^T[128, 16] @ (P_hi^T + P_lo^T)[16, 8]
        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&smem_p.p[0][warp][g][2 * t]);
        const uint32_t b1_hi =
            *reinterpret_cast<const uint32_t*>(&smem_p.p[0][warp][g][8 + 2 * t]);
        const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&smem_p.p[1][warp][g][2 * t]);
        const uint32_t b1_lo =
            *reinterpret_cast<const uint32_t*>(&smem_p.p[1][warp][g][8 + 2 * t]);
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            uint32_t a[4];
            ldmatrix_x4_trans(a, smem_addr(&smem.kv[warp][v_ldm_row][dk * 16 + v_ldm_col8]));
            mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], b0_hi, b1_hi);
            mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], b0_lo, b1_lo);
        }
        __syncwarp();
    }

    __syncthreads();
    if (g == 0) {
        smem_p.red.m[warp][2 * t] = m_i0;
        smem_p.red.l[warp][2 * t] = l_i0;
        smem_p.red.m[warp][2 * t + 1] = m_i1;
        smem_p.red.l[warp][2 * t + 1] = l_i1;
    }
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        smem.red_o[warp][2 * t][dk * 16 + g] = o_acc[dk][0];
        smem.red_o[warp][2 * t + 1][dk * 16 + g] = o_acc[dk][1];
        smem.red_o[warp][2 * t][dk * 16 + g + 8] = o_acc[dk][2];
        smem.red_o[warp][2 * t + 1][dk * 16 + g + 8] = o_acc[dk][3];
    }
    __syncthreads();

    if (warp < tile_rows) {
        const int r = warp;
        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (smem_p.red.l[w][r] > 0.0f) m_all = fmaxf(m_all, smem_p.red.m[w][r]);
        }
        float sc[8];
        float l_all = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (smem_p.red.l[w][r] > 0.0f) {
                sc[w] = expf(smem_p.red.m[w][r] - m_all);
                l_all = fmaf(smem_p.red.l[w][r], sc[w], l_all);
            } else {
                sc[w] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const uint64_t out_row_base =
            (static_cast<uint64_t>(row_base + r) * q_heads + qh) * kHeadDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            float o_all = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                o_all = fmaf(smem.red_o[w][r][d], sc[w], o_all);
            }
            attn_out[out_row_base + d] = f32_to_bf16(o_all * inv_l);
        }
    }
}

// DMTP per-head Gemma `+1` RMSNorm + 64-dim partial NeoX RoPE (`head_dim = 256`,
// `rotary_percent = 0.25`) + sliding-ring or full KV store.
// When `q != nullptr`, norms + rotates Q heads in-place AND norms + rotates K & stores K/V.
// When `q == nullptr`, only norms + rotates K & stores K/V (context commit).
// Grid: (rows, (q != nullptr ? q_heads : 0) + kv_heads, 1), Block: 256.
extern "C" __global__ void qwen4_dflash2_rope_store_256(
    __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring, const int32_t* __restrict__ start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, int q_heads, int kv_heads, int ring_slots, float eps,
    float rope_theta) {
    constexpr int kHeadDim = 256;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || d >= kHeadDim) return;

    __shared__ float s_red[8];
    __shared__ float s_x[kHeadDim];
    const int pos = start_pos_ptr[0] + r;
    const int rope_pos = pos + ((rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0);
    const int active_q = (q != nullptr) ? q_heads : 0;

    if (bh < active_q) {
        __nv_bfloat16* q_head = q + (static_cast<uint64_t>(r) * q_heads + bh) * kHeadDim;
        const float xv = bf16_to_f32(q_head[d]);
        const float inv =
            rsqrtf(block_sum_256(xv * xv, s_red) / static_cast<float>(kHeadDim) + eps);
        s_x[d] = xv * inv * (1.0f + bf16_to_f32(q_norm[d]));
        __syncthreads();
        apply_partial_rope_64(s_x, rope_pos, rope_theta);
        __syncthreads();
        q_head[d] = f32_to_bf16(s_x[d]);
        return;
    }

    const int kh = bh - active_q;
    if (kh >= kv_heads) return;
    if (r + ring_slots < rows) return;
    const uint64_t in_off = (static_cast<uint64_t>(r) * kv_heads + kh) * kHeadDim;
    const int slot = pos % ring_slots;
    const uint64_t ring_off = (static_cast<uint64_t>(slot) * kv_heads + kh) * kHeadDim;
    const float xv = bf16_to_f32(k[in_off + d]);
    const float inv = rsqrtf(block_sum_256(xv * xv, s_red) / static_cast<float>(kHeadDim) + eps);
    s_x[d] = xv * inv * (1.0f + bf16_to_f32(k_norm[d]));
    __syncthreads();
    apply_partial_rope_64(s_x, rope_pos, rope_theta);
    __syncthreads();
    k_ring[ring_off + d] = f32_to_bf16(s_x[d]);
    v_ring[ring_off + d] = v[in_off + d];
}

// DMTP sliding-window or full GQA block attention (`head_dim = 256`, `kScale = 1/sqrt(256) = 0.0625`)
// with optional fused sigmoid output gate (`attn_out = attn * sigmoid(gate)`).
// 8 warps split the key range stride-8; each lane owns 8 contiguous dims (`uint4` coalesced loads).
// Grid: (rows, q_heads, 1), Block: 256.
extern "C" __global__ void qwen4_dflash2_attention_256_gated(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_ring, const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ attn_out, const int32_t* __restrict__ start_pos_ptr, int rows,
    int q_heads, int kv_heads, int sliding_window, int ring_slots, int causal_block) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows || qh >= q_heads) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = qh / (q_heads / kv_heads);
    const int anchor_pos = start_pos_ptr[0];
    const int q_pos = anchor_pos + r;
    const int k_start = (sliding_window > 0) ? max(0, q_pos - (sliding_window - 1)) : 0;
    const int k_end = causal_block != 0 ? (q_pos + 1) : (anchor_pos + rows);

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    float qv[8];
    unpack_bf16x8_f32(q_vec, qv);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float ov[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_pos = k_start + warp; k_pos < k_end; k_pos += 8) {
        const int slot = (ring_slots > 0) ? (k_pos % ring_slots) : k_pos;
        const uint64_t kv_base = (static_cast<uint64_t>(slot) * kv_heads + kh) * kHeadDim;
        const uint4 k_vec = reinterpret_cast<const uint4*>(k_ring + kv_base)[lane];
        float kv[8];
        unpack_bf16x8_f32(k_vec, kv);
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], kv[j], dot);
        dot = __fmul_rn(warp_sum(dot), kScale);

        const uint4 v_vec = reinterpret_cast<const uint4*>(v_ring + kv_base)[lane];
        float vv[8];
        unpack_bf16x8_f32(v_vec, vv);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_i = fmaf(l_i, alpha, p);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(ov[j], alpha, p * vv[j]);
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) s_o[warp][d0 + j] = ov[j];
    __syncthreads();

    float m_all = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale = expf(s_m[w] - m_all);
            l_all = fmaf(s_l[w], scale, l_all);
            o_all = fmaf(s_o[w][tid], scale, o_all);
        }
    }
    float res = l_all > 0.0f ? (o_all / l_all) : 0.0f;
    if (gate != nullptr) {
        res *= sigmoidf_fast(bf16_to_f32(gate[q_row_base + tid]));
    }
    attn_out[q_row_base + tid] = f32_to_bf16(res);
    pdl_trigger();
}

// In-place output-space directional projection (abliteration):
//   y[row] <- y[row] - strength * sum_{r=0..rank-1} (b_r . y[row]) * b_r
// where `y` is `[rows, hidden]` BF16 and `basis` is `[rank, hidden]` F32 (row-major).
// Computing every dot product against the original `y[row]` guarantees exact
// `y - s * B (B^T y)` even if `B` is not strictly orthonormal.
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void qwen4_project_out_basis(__nv_bfloat16* y,
                                                   const float* __restrict__ basis, int rows,
                                                   int hidden, int rank, float strength) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows || rank <= 0 || strength == 0.0f) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float smem[8];

    if (hidden == 2048) {
        // Preload rank-0 basis vector (read-only) before `pdl_wait()` to overlap with upstream GEMV.
        const float4* b0_v4 = reinterpret_cast<const float4*>(basis);
        const float4 b0_pre0 = __ldg(b0_v4 + tid * 2);
        const float4 b0_pre1 = __ldg(b0_v4 + tid * 2 + 1);
        pdl_wait();
        pdl_trigger();

        uint4* y_v4 = reinterpret_cast<uint4*>(y + static_cast<uint64_t>(row) * 2048);
        const uint4 y_raw = y_v4[tid];
        const float orig[8] = {
            bf16_lo(y_raw.x), bf16_hi(y_raw.x), bf16_lo(y_raw.y), bf16_hi(y_raw.y),
            bf16_lo(y_raw.z), bf16_hi(y_raw.z), bf16_lo(y_raw.w), bf16_hi(y_raw.w),
        };
        float acc[8] = {orig[0], orig[1], orig[2], orig[3], orig[4], orig[5], orig[6], orig[7]};

        for (int r = 0; r < rank; ++r) {
            float4 b0, b1;
            if (r == 0) {
                b0 = b0_pre0;
                b1 = b0_pre1;
            } else {
                const float4* b_v4 =
                    reinterpret_cast<const float4*>(basis + static_cast<uint64_t>(r) * 2048);
                b0 = __ldg(b_v4 + tid * 2);
                b1 = __ldg(b_v4 + tid * 2 + 1);
            }
            float partial = orig[0] * b0.x;
            partial = fmaf(orig[1], b0.y, partial);
            partial = fmaf(orig[2], b0.z, partial);
            partial = fmaf(orig[3], b0.w, partial);
            partial = fmaf(orig[4], b1.x, partial);
            partial = fmaf(orig[5], b1.y, partial);
            partial = fmaf(orig[6], b1.z, partial);
            partial = fmaf(orig[7], b1.w, partial);
            const float dot = block_sum_256(partial, smem);
            __syncthreads();
            const float coeff = -strength * dot;
            acc[0] = fmaf(coeff, b0.x, acc[0]);
            acc[1] = fmaf(coeff, b0.y, acc[1]);
            acc[2] = fmaf(coeff, b0.z, acc[2]);
            acc[3] = fmaf(coeff, b0.w, acc[3]);
            acc[4] = fmaf(coeff, b1.x, acc[4]);
            acc[5] = fmaf(coeff, b1.y, acc[5]);
            acc[6] = fmaf(coeff, b1.z, acc[6]);
            acc[7] = fmaf(coeff, b1.w, acc[7]);
        }

        auto pack2 = [](float a, float b) -> uint32_t {
            const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const uint32_t*>(&p);
        };
        uint4 out_v4;
        out_v4.x = pack2(acc[0], acc[1]);
        out_v4.y = pack2(acc[2], acc[3]);
        out_v4.z = pack2(acc[4], acc[5]);
        out_v4.w = pack2(acc[6], acc[7]);
        y_v4[tid] = out_v4;
        return;
    }

    pdl_wait();
    pdl_trigger();
    // General fallback for arbitrary hidden sizes (rank <= 32).
    __shared__ float s_coeffs[32];
    __nv_bfloat16* y_row = y + static_cast<uint64_t>(row) * hidden;
    const int capped_rank = rank < 32 ? rank : 32;
    for (int r = 0; r < capped_rank; ++r) {
        const float* b_row = basis + static_cast<uint64_t>(r) * hidden;
        float partial = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            partial = fmaf(bf16_to_f32(y_row[d]), b_row[d], partial);
        }
        const float dot = block_sum_256(partial, smem);
        if (tid == 0) {
            s_coeffs[r] = -strength * dot;
        }
        __syncthreads();
    }
    for (int d = tid; d < hidden; d += 256) {
        float val = bf16_to_f32(y_row[d]);
        for (int r = 0; r < capped_rank; ++r) {
            val = fmaf(s_coeffs[r], basis[static_cast<uint64_t>(r) * hidden + d], val);
        }
        y_row[d] = f32_to_bf16(val);
    }
    pdl_trigger();
}

// Applies per-row input scales and per-column weight scales to an unscaled F32 GEMM output
// (`out[r, c] = bf16(raw[r, c] * x_scale[r] * w_scale[c])`), used by the portable cuBLASLt FP8
// fallback on architectures without hardware `OUTER_VEC_32F` epilogue scaling.
// Grid: ceil(m * n / 256), Block: 256.
extern "C" __global__ void qwen4_scale_f32_to_bf16(const float* __restrict__ raw,
                                                   const float* __restrict__ x_scale,
                                                   const float* __restrict__ w_scale,
                                                   __nv_bfloat16* __restrict__ out, int m, int n) {
    const uint64_t idx =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<uint64_t>(n));
    const int c = static_cast<int>(idx - static_cast<uint64_t>(r) * static_cast<uint64_t>(n));
    out[idx] = f32_to_bf16(raw[idx] * (x_scale[r] * w_scale[c]));
}

// ---------------------------------------------------------------------------
// 8. Multi-slot Batched Decode Stateful Kernels (`batch` independent sequences)
// ---------------------------------------------------------------------------

// Batched PLE gather (FP8): 1 token per independent slot `slot_ids[r]`.
// Grid: (batch, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_fp8_batch(
    const uint8_t* __restrict__ ple_table, float ple_weight_scale,
    const uint32_t* __restrict__ token_ids, const uint64_t* __restrict__ hist_ptrs,
    const int32_t* __restrict__ slot_ids, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_vocab_sizes, const int64_t* __restrict__ head_offsets,
    __nv_bfloat16* __restrict__ out, int batch, int heads_per_ngram, int ple_head_dim,
    int64_t eos_id) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= batch || h >= ngram_heads || d >= ple_head_dim) return;

    const int64_t* token_hist = reinterpret_cast<const int64_t*>(hist_ptrs[slot_ids[r]]);
    const int64_t t0 = static_cast<int64_t>(token_ids[r]);
    const int64_t t1 = token_hist[1];
    const int64_t t2 = (t1 == eos_id) ? eos_id : token_hist[0];

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= heads_per_ngram) mixed ^= (t2 * multipliers[2]);
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    const uint8_t fp8_byte = ple_table[row_id * ple_head_dim + d];
    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        f32_to_bf16(e4m3_to_f32(fp8_byte) * ple_weight_scale);
}

// Batched PLE gather (BF16): 1 token per independent slot `slot_ids[r]`.
// Grid: (batch, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_bf16_batch(
    const __nv_bfloat16* __restrict__ ple_table, const uint32_t* __restrict__ token_ids,
    const uint64_t* __restrict__ hist_ptrs, const int32_t* __restrict__ slot_ids,
    const int64_t* __restrict__ multipliers, const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets, __nv_bfloat16* __restrict__ out, int batch,
    int heads_per_ngram, int ple_head_dim, int64_t eos_id) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= batch || h >= ngram_heads || d >= ple_head_dim) return;

    const int64_t* token_hist = reinterpret_cast<const int64_t*>(hist_ptrs[slot_ids[r]]);
    const int64_t t0 = static_cast<int64_t>(token_ids[r]);
    const int64_t t1 = token_hist[1];
    const int64_t t2 = (t1 == eos_id) ? eos_id : token_hist[0];

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= heads_per_ngram) mixed ^= (t2 * multipliers[2]);
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        ple_table[row_id * ple_head_dim + d];
}

// Batched PLE 2-token history update across `batch` independent slots.
// Grid: 1, Block: 32.
extern "C" __global__ void qwen4_ple_update_hist_batch(const uint32_t* __restrict__ token_ids,
                                                       const uint64_t* __restrict__ hist_ptrs,
                                                       const int32_t* __restrict__ slot_ids,
                                                       int batch) {
    for (int r = static_cast<int>(threadIdx.x); r < batch; r += static_cast<int>(blockDim.x)) {
        int64_t* token_hist = reinterpret_cast<int64_t*>(hist_ptrs[slot_ids[r]]);
        token_hist[0] = token_hist[1];
        token_hist[1] = static_cast<int64_t>(token_ids[r]);
    }
}

// Batched PLE dilated causal depthwise conv1d + SiLU + residual add (1 step per slot).
// Grid: (batch, ceil(channels / 256)), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_add_batch(
    __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ gated_value,
    const __nv_bfloat16* __restrict__ x_normed, const __nv_bfloat16* __restrict__ weight,
    const uint64_t* __restrict__ conv_ptrs, const int32_t* __restrict__ slot_ids, int batch,
    int channels) {
    const int r = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (r >= batch || c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    __nv_bfloat16* conv_state = reinterpret_cast<__nv_bfloat16*>(conv_ptrs[slot_ids[r]]);
    float s[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        s[i] = bf16_to_f32(conv_state[static_cast<uint64_t>(i) * channels + c]);
    }
    const uint64_t off = static_cast<uint64_t>(r) * channels + c;
    const float x_cur = bf16_to_f32(x_normed[off]);
    const float acc = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x_cur)));
    const float conv_out = siluf(acc);
    const float h_in = bf16_to_f32(hidden_states[off]);
    const float gv = bf16_to_f32(gated_value[off]);
    hidden_states[off] = f32_to_bf16(h_in + gv + conv_out);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        conv_state[static_cast<uint64_t>(i) * channels + c] = f32_to_bf16(s[i + 1]);
    }
    conv_state[8 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(x_cur);
}

// Batched Gated DeltaNet causal depthwise conv1d + SiLU (1 step per independent slot, PDL).
// Zero-SMEM, zero-barrier vectorized `uint4` (8 BF16 channels/thread, 1024 channels/CTA, direct
// raw `uint4` state shift without F32 round-trip) when `channels % 8 == 0`, with scalar fallback
// otherwise. 0-ULP bit-exact with `qwen4_gdn_conv1d_silu`.
// Grid: (ceil(channels / 1024), batch) with Block 128 when aligned, else (ceil(channels / 256), batch) Block 256.
extern "C" __global__ void qwen4_gdn_conv1d_silu_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
    const uint64_t* __restrict__ conv_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out, int batch, int channels) {
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if ((channels & 7) == 0) {
        const int vec8_total = channels >> 3;
        const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        if (r >= batch || c8 >= vec8_total) return;

        // Preload read-only conv weights directly into registers before `pdl_wait()` (0 SMEM,
        // 0 barriers so CTAs co-reside freely with `linear_fp8_k2048` under PDL).
        const uint4* w4 = reinterpret_cast<const uint4*>(weight) + c8 * 4;
        const uint4 wv0 = __ldg(w4 + 0);
        const uint4 wv1 = __ldg(w4 + 1);
        const uint4 wv2 = __ldg(w4 + 2);
        const uint4 wv3 = __ldg(w4 + 3);
        asm volatile("" : : "r"(wv0.x), "r"(wv1.x), "r"(wv2.x), "r"(wv3.x));

        pdl_wait();
        pdl_trigger();

        uint4* conv_u4 = reinterpret_cast<uint4*>(conv_ptrs[slot_ids[r]]);
        const uint64_t row_u4 = static_cast<uint64_t>(vec8_total);
        const uint4 s0_v = conv_u4[0 * row_u4 + c8];
        const uint4 s1_v = conv_u4[1 * row_u4 + c8];
        const uint4 s2_v = conv_u4[2 * row_u4 + c8];
        const uint4 x_v =
            reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r) * channels)[c8];

        auto conv_pair = [](uint32_t s0p, uint32_t s1p, uint32_t s2p, uint32_t xp,
                            uint4 wp) -> uint32_t {
            const float a0 = fmaf(
                bf16_lo(wp.x), bf16_lo(s0p),
                fmaf(bf16_hi(wp.x), bf16_lo(s1p),
                     fmaf(bf16_lo(wp.y), bf16_lo(s2p), bf16_hi(wp.y) * bf16_lo(xp))));
            const float a1 = fmaf(
                bf16_lo(wp.z), bf16_hi(s0p),
                fmaf(bf16_hi(wp.z), bf16_hi(s1p),
                     fmaf(bf16_lo(wp.w), bf16_hi(s2p), bf16_hi(wp.w) * bf16_hi(xp))));
            return pack_bf16x2_f32(siluf(a0), siluf(a1));
        };

        uint4 out_v;
        out_v.x = conv_pair(s0_v.x, s1_v.x, s2_v.x, x_v.x, wv0);
        out_v.y = conv_pair(s0_v.y, s1_v.y, s2_v.y, x_v.y, wv1);
        out_v.z = conv_pair(s0_v.z, s1_v.z, s2_v.z, x_v.z, wv2);
        out_v.w = conv_pair(s0_v.w, s1_v.w, s2_v.w, x_v.w, wv3);

        reinterpret_cast<uint4*>(out + static_cast<uint64_t>(r) * channels)[c8] = out_v;
        conv_u4[0 * row_u4 + c8] = s1_v;
        conv_u4[1 * row_u4 + c8] = s2_v;
        conv_u4[2 * row_u4 + c8] = x_v;
        return;
    }

    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    if (r >= batch || c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);
    pdl_wait();
    pdl_trigger();

    __nv_bfloat16* conv_state = reinterpret_cast<__nv_bfloat16*>(conv_ptrs[slot_ids[r]]);
    const float s0 = bf16_to_f32(conv_state[0 * static_cast<uint64_t>(channels) + c]);
    const float s1 = bf16_to_f32(conv_state[1 * static_cast<uint64_t>(channels) + c]);
    const float s2 = bf16_to_f32(conv_state[2 * static_cast<uint64_t>(channels) + c]);

    const uint64_t off = static_cast<uint64_t>(r) * channels + c;
    const float x_cur = bf16_to_f32(x[off]);
    const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x_cur)));
    out[off] = f32_to_bf16(siluf(acc));

    conv_state[0 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s1);
    conv_state[1 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(s2);
    conv_state[2 * static_cast<uint64_t>(channels) + c] = f32_to_bf16(x_cur);
}

// Batched Gated DeltaNet exact F32 recurrence (1 step per independent slot, PDL, bit-exact with B=1).
// Uses `float2` (`LDG.E.EF.64` / `STG.E.EF.64`) streaming (`.cs`) 128-byte cache-line coalesced
// state access across 32 v-cols/CTA (`Grid = (num_v_heads * 4, batch)`), avoiding 96 MiB L2
// thrashing across 30 GDN layers while preserving 5 CTAs/SM occupancy.
// Grid: (num_v_heads * 4, batch), Block: 128.
__device__ __forceinline__ float2 ld_global_cs_f2(const float* p) {
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_f2(float* p, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v.x), "f"(v.y) : "memory");
}

extern "C" __global__ void qwen4_gdn_recurrence_batch(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ core_out, int batch, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= batch || h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;     // 0..7 (8 k-groups of 16 k-rows)
    const int vc2 = tid & 15;    // 0..15 (16 float2 pairs = 32 v-cols = 128 B coalesced)
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    float* state = reinterpret_cast<float*>(state_ptrs[slot_ids[r]]);
    float* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = ld_global_cs_f2(s_head + (k_base + j) * kHeadDim + v_col0);
    }

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
    const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
    const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        smem_qnorm[warp] = q_sq;
        smem_knorm[warp] = k_sq;
    }
    __syncthreads();
    const float q_inv =
        rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
    const float k_inv =
        rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
    smem_q[tid] = q_raw * q_inv;
    smem_k[tid] = k_raw * k_inv;
    __syncthreads();

    const float beta =
        sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
    const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
    const float decay = expf(neg_a * softplusf(a_val + dt_b));
    const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;
    const float v_val0 = bf16_to_f32(v_ptr[0]);
    const float v_val1 = bf16_to_f32(v_ptr[1]);

    float kv_part0 = 0.0f;
    float kv_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        s_reg[j].x *= decay;
        s_reg[j].y *= decay;
        kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
        kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
    }
    smem_red[kg][vc2 * 2] = kv_part0;
    smem_red[kg][vc2 * 2 + 1] = kv_part1;
    __syncthreads();
    const float kv_mem0 =
        ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
         (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
        ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
         (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
    const float kv_mem1 =
        ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
         (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
        ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
         (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
    const float delta0 = (v_val0 - kv_mem0) * beta;
    const float delta1 = (v_val1 - kv_mem1) * beta;

    float out_part0 = 0.0f;
    float out_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        const float qj = smem_q[k_base + j];
        s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
        s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
        out_part0 = fmaf(s_reg[j].x, qj, out_part0);
        out_part1 = fmaf(s_reg[j].y, qj, out_part1);
    }
    smem_red_out[kg][vc2 * 2] = out_part0;
    smem_red_out[kg][vc2 * 2 + 1] = out_part1;
    __syncthreads();
    if (kg == 0) {
        const float out_val0 =
            ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
             (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
            ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
             (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
        const float out_val1 =
            ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
             (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
            ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
             (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
        __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
        dst[0] = f32_to_bf16(out_val0);
        dst[1] = f32_to_bf16(out_val1);
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_f2(s_head + (k_base + j) * kHeadDim + v_col0, s_reg[j]);
    }
}

// Batched QSA KV prep (BF16 KV cache): per-slot `positions[r]` and `k_ptrs`/`v_ptrs`.
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_batch(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, const uint64_t* k_ptrs,
    const uint64_t* v_ptrs, const int32_t* slot_ids,
    const int32_t* positions, const int32_t* rope_deltas, int batch, int num_q_heads,
    int num_kv_heads, float eps, float rope_theta) {
    constexpr int kHeadDim = 256;
    const int r = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= batch || d >= kHeadDim) return;

    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int pos = positions[r];
    const int rope_pos = pos + ((rope_deltas != nullptr) ? rope_deltas[r] : 0);

    if (bh < num_q_heads) {
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d]))));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        apply_partial_rope_64(rot_buf, rope_pos, rope_theta);
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int slot = slot_ids[r];
        __nv_bfloat16* k_cache = reinterpret_cast<__nv_bfloat16*>(k_ptrs[slot]);
        __nv_bfloat16* v_cache = reinterpret_cast<__nv_bfloat16*>(v_ptrs[slot]);
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;

        v_cache[cache_base + d] = v_proj_out[in_base + d];
        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d]))));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        apply_partial_rope_64(rot_buf, rope_pos, rope_theta);
        __syncthreads();
        k_cache[cache_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : kn);
    }
}

// Batched QSA KV prep (FP8 KV cache): per-slot `positions[r]` and per-slot FP8 KV pointers.
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_fp8_batch(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* slot_ids,
    const int32_t* positions, const int32_t* rope_deltas, int batch, int num_q_heads,
    int num_kv_heads, float eps, float rope_theta) {
    constexpr int kHeadDim = 256;
    const int r = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= batch || d >= kHeadDim) return;

    pdl_wait();
    pdl_trigger();
    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int pos = positions[r];
    const int rope_pos = pos + ((rope_deltas != nullptr) ? rope_deltas[r] : 0);

    if (bh < num_q_heads) {
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d]))));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        apply_partial_rope_64(rot_buf, rope_pos, rope_theta);
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int slot = slot_ids[r];
        uint8_t* k_q_cache = reinterpret_cast<uint8_t*>(k_q_ptrs[slot]);
        __nv_bfloat16* k_s_cache = reinterpret_cast<__nv_bfloat16*>(k_s_ptrs[slot]);
        uint8_t* v_q_cache = reinterpret_cast<uint8_t*>(v_q_ptrs[slot]);
        __nv_bfloat16* v_s_cache = reinterpret_cast<__nv_bfloat16*>(v_s_ptrs[slot]);
        const int warp = d >> 5;
        const int lane = d & 31;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;
        const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

        const float vv = bf16_to_f32(v_proj_out[in_base + d]);
        const float v_amax = warp_max(fabsf(vv));
        const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 448.0f, 1e-12f));
        const float v_s = fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
        v_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(vv / v_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) v_s_cache[scale_base + warp] = v_s_bf16;

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d]))));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        apply_partial_rope_64(rot_buf, rope_pos, rope_theta);
        __syncthreads();
        const float kf = d < 64 ? rot_buf[d] : kn;
        const float k_amax = warp_max(fabsf(kf));
        const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 448.0f, 1e-12f));
        const float k_s = fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
        k_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(kf / k_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) k_s_cache[scale_base + warp] = k_s_bf16;
    }
}

// Batched QSA KV prep (NVFP4-g32 KV cache): per-slot `positions[r]` and per-slot packed E2M1
// KV pointers (`128 B` per KV head, half of FP8).
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_prep_kv_nvfp4_batch(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, const uint64_t* k_q_ptrs,
    const uint64_t* k_s_ptrs, const uint64_t* v_q_ptrs,
    const uint64_t* v_s_ptrs, const int32_t* slot_ids,
    const int32_t* positions, const int32_t* rope_deltas, int batch, int num_q_heads,
    int num_kv_heads, float eps, float rope_theta) {
    constexpr int kHeadDim = 256;
    constexpr int kPackedDim = kHeadDim / 2;
    const int r = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= batch || d >= kHeadDim) return;

    const float qnw = (bh < num_q_heads) ? (1.0f + bf16_to_f32(q_norm_w[d])) : 0.0f;
    const float knw =
        (bh >= num_q_heads && bh < num_q_heads + num_kv_heads) ? (1.0f + bf16_to_f32(k_norm_w[d]))
                                                               : 0.0f;
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();
    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int pos = positions[r];
    const int rope_pos = pos + ((rope_deltas != nullptr) ? rope_deltas[r] : 0);
    float rope_s = 0.0f;
    float rope_c = 1.0f;
    if (d < 32) {
        double sd, cd;
        sincos(static_cast<double>(rope_pos) * inv_freq, &sd, &cd);
        rope_s = static_cast<float>(sd);
        rope_c = static_cast<float>(cd);
    }

    if (bh < num_q_heads) {
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * qnw));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int slot = slot_ids[r];
        uint8_t* k_q_cache = reinterpret_cast<uint8_t*>(k_q_ptrs[slot]);
        __nv_bfloat16* k_s_cache = reinterpret_cast<__nv_bfloat16*>(k_s_ptrs[slot]);
        uint8_t* v_q_cache = reinterpret_cast<uint8_t*>(v_q_ptrs[slot]);
        __nv_bfloat16* v_s_cache = reinterpret_cast<__nv_bfloat16*>(v_s_ptrs[slot]);
        const int warp = d >> 5;
        const int lane = d & 31;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base =
            (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kPackedDim;
        const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

        const float vv = bf16_to_f32(v_proj_out[in_base + d]);
        const float v_amax = warp_max(fabsf(vv));
        const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 6.0f, 1e-12f));
        const float v_inv = 1.0f / fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
        const float vv_hi = __shfl_xor_sync(0xffffffffu, vv, 1);
        if ((lane & 1) == 0) {
            v_q_cache[cache_base + (d >> 1)] = pack_e2m1x2_f32(vv * v_inv, vv_hi * v_inv);
        }
        if (lane == 0) v_s_cache[scale_base + warp] = v_s_bf16;

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * knw));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        const float kf = d < 64 ? rot_buf[d] : kn;
        const float k_amax = warp_max(fabsf(kf));
        const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 6.0f, 1e-12f));
        const float k_inv = 1.0f / fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
        const float kf_hi = __shfl_xor_sync(0xffffffffu, kf, 1);
        if ((lane & 1) == 0) {
            k_q_cache[cache_base + (d >> 1)] = pack_e2m1x2_f32(kf * k_inv, kf_hi * k_inv);
        }
        if (lane == 0) k_s_cache[scale_base + warp] = k_s_bf16;
    }
}

// Batched QSA indexer query prep using per-row `positions[r]`.
// Grid: batch * 4, Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_prep_q_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    __nv_bfloat16* __restrict__ q_idx_out, const int32_t* __restrict__ positions,
    const int32_t* rope_deltas, int batch, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int rh = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (rh >= batch * 4 || d >= kDim) return;
    pdl_wait();
    pdl_trigger();
    const int r = rh >> 2;
    const int h = rh & 3;
    const int pos = positions[r] + ((rope_deltas != nullptr) ? rope_deltas[r] : 0);

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const float qv = bf16_to_f32(idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + h * kDim + d]);
    const int warp = d >> 5;
    const int lane = d & 31;
    const float wsum = warp_sum(qv * qv);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
    const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * (1.0f + bf16_to_f32(q_ln_w[d]))));
    if (d < 64) rot_buf[d] = qn;
    __syncthreads();
    apply_partial_rope_64(rot_buf, pos, rope_theta);
    __syncthreads();
    q_idx_out[static_cast<uint64_t>(rh) * kDim + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
}

// Batched QSA indexer key update across `batch` independent slots (1 token per slot).
// Grid: batch, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_batch_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const int32_t* rope_deltas, int batch, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[r] : 0;
    __nv_bfloat16* idx_tail = reinterpret_cast<__nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);

    const int tail_slot = pos & 3;
    idx_tail[tail_slot * kDim + d] = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
    if (tail_slot == 3) {
        const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                      bf16_to_f32(idx_tail[1 * kDim + d]) +
                                      bf16_to_f32(idx_tail[2 * kDim + d]) +
                                      bf16_to_f32(idx_tail[3 * kDim + d]));
        const int warp = d >> 5;
        const int lane = d & 31;
        const float wsum = warp_sum(mean_v * mean_v);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
        const float kn =
            bf16_to_f32(f32_to_bf16(mean_v * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        const int g = pos >> 2;
        apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
        __syncthreads();
        store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
    }
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const int32_t* rope_deltas, int batch, float eps, float rope_theta) {
    qsa_indexer_update_k_batch_body<false>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, positions, rope_deltas, batch, eps,
        rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_batch_fp8(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const int32_t* rope_deltas, int batch, float eps, float rope_theta) {
    qsa_indexer_update_k_batch_body<true>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, positions, rope_deltas, batch, eps,
        rope_theta);
}

// Batched QSA indexer score across `rows` independent slots starting at `row_offset`.
// Grid: (g_blocks, rows), Block: 256.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_batch_body(
    const __nv_bfloat16* __restrict__ q_idx, const uint64_t* __restrict__ k_comp_ptrs,
    float* __restrict__ score_scratch, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions, int row_offset, int rows, int group_budget,
    int max_groups) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int row = row_offset + r;
    const int pos = positions[row];
    const int num_complete = (pos + 1) >> 2;
    if (num_complete <= group_budget) return;

    const void* k_comp_cache = reinterpret_cast<const void*>(k_comp_ptrs[slot_ids[row]]);
    __shared__ __align__(16) uint4 smem_q[4][16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        const uint4* q_base_ptr =
            reinterpret_cast<const uint4*>(q_idx + static_cast<uint64_t>(row) * 512);
        smem_q[tid >> 4][tid & 15] = q_base_ptr[tid];
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int g_stride = static_cast<int>(gridDim.x) * 16;

    for (int g = static_cast<int>(blockIdx.x) * 16 + hw; g < num_complete; g += g_stride) {
        uint4 kv;
        float g_scale = 1.0f;
        if constexpr (!kFp8Idx) {
            kv = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                static_cast<uint64_t>(g) * 128)[hl];
        } else {
            const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
            const int sub = g & 7;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
            const uint2 raw =
                reinterpret_cast<const uint2*>(base + static_cast<uint64_t>(sub) * 128)[hl];
            kv = e4m3x8_to_bf16x8(raw);
            if (hl == 0) {
                g_scale = reinterpret_cast<const float*>(base + 1024)[sub];
            }
        }
        float d0 = dot8_bf16_u4(smem_q[0][hl], kv, 0.0f);
        float d1 = dot8_bf16_u4(smem_q[1][hl], kv, 0.0f);
        float d2 = dot8_bf16_u4(smem_q[2][hl], kv, 0.0f);
        float d3 = dot8_bf16_u4(smem_q[3][hl], kv, 0.0f);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
            d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
            d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
            d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
        }
        if (hl == 0) {
            const float sc =
                (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) *
                (kScale * g_scale);
            score_scratch[static_cast<uint64_t>(r) * max_groups + g] = sc;
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_score_batch(
    const __nv_bfloat16* __restrict__ q_idx, const uint64_t* __restrict__ k_comp_ptrs,
    float* __restrict__ score_scratch, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions, int row_offset, int rows, int group_budget,
    int max_groups) {
    qsa_indexer_score_batch_body<false>(
        q_idx, k_comp_ptrs, score_scratch, slot_ids, positions, row_offset, rows, group_budget,
        max_groups);
}

extern "C" __global__ void qwen4_qsa_indexer_score_batch_fp8(
    const __nv_bfloat16* __restrict__ q_idx, const uint64_t* __restrict__ k_comp_ptrs,
    float* __restrict__ score_scratch, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions, int row_offset, int rows, int group_budget,
    int max_groups) {
    qsa_indexer_score_batch_body<true>(
        q_idx, k_comp_ptrs, score_scratch, slot_ids, positions, row_offset, rows, group_budget,
        max_groups);
}

// Batched QSA indexer radix top-k using per-row `positions[row_offset + r]` (100% bit-exact with B=1).
// Grid: rows, Block: 1024.
extern "C" __global__ __launch_bounds__(1024, 1) void qwen4_qsa_indexer_topk_batch(
    const float* __restrict__ score_scratch, int32_t* __restrict__ selected_groups,
    const int32_t* __restrict__ positions, int row_offset, int rows, int group_budget,
    int max_groups) {
    pdl_trigger();
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    const int row = row_offset + r;

    const int pos = positions[row];
    const int num_complete = (pos + 1) >> 2;
    if (num_complete <= group_budget) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_warp_cnt[32];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* scores = score_scratch + static_cast<uint64_t>(r) * max_groups;
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = group_budget;
    }
    __syncthreads();

    const bool cached = num_complete <= 4096;
    uint32_t k_cache[4];
    if (cached) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int g = c * 1024 + tid;
            k_cache[c] = (g < num_complete) ? __float_as_uint(scores[g]) : 0u;
        }
    }

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (32 - pass * 8));
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        if (cached) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int g = c * 1024 + tid;
                if (g < num_complete) {
                    const uint32_t key = k_cache[c];
                    if ((key & mask) == pref) {
                        atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
                    }
                }
            }
        } else {
            for (int g = tid; g < num_complete; g += 1024) {
                const uint32_t key = __float_as_uint(scores[g]);
                if ((key & mask) == pref) {
                    atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
                }
            }
        }
        __syncthreads();

        uint32_t val = 0u;
        uint32_t scan = 0u;
        if (tid < 256) {
            val = hist[255 - tid];
            scan = val;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t o = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += o;
            }
            if (lane == 31) s_warp_cnt[warp] = static_cast<int32_t>(scan);
        }
        __syncthreads();
        if (warp == 0) {
            int32_t wv = (lane < 8) ? s_warp_cnt[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t o = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += o;
            }
            if (lane < 8) s_warp_cnt[lane] = wv;
        }
        __syncthreads();
        if (tid < 256) {
            const int32_t w_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
            const int32_t incl = w_base + static_cast<int32_t>(scan);
            const int32_t excl = incl - static_cast<int32_t>(val);
            const int32_t rem = s_remaining;
            if (excl < rem && incl >= rem) {
                const uint32_t b = 255u - static_cast<uint32_t>(tid);
                s_prefix = pref | (b << shift);
                s_remaining = rem - excl;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    int32_t* out_g = selected_groups + static_cast<uint64_t>(row) * group_budget;

    int gt_total = 0;
    for (int c = 0, g_base = 0; g_base < num_complete; ++c, g_base += 1024) {
        const int g = g_base + tid;
        const bool is_gt =
            (g < num_complete) && ((cached ? k_cache[c] : __float_as_uint(scores[g])) > thresh);
        if (!__syncthreads_or(is_gt)) continue;
        const uint32_t w_mask = __ballot_sync(0xffffffffu, is_gt);
        if (lane == 0) s_warp_cnt[warp] = __popc(w_mask);
        __syncthreads();
        if (warp == 0) {
            int v = s_warp_cnt[lane];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int other = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) v += other;
            }
            s_warp_cnt[lane] = v;
        }
        __syncthreads();
        if (is_gt) {
            const int w_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
            const int l_off = __popc(w_mask & ((1u << lane) - 1u));
            const int dst = gt_total + w_off + l_off;
            if (dst < group_budget) out_g[dst] = g;
        }
        gt_total += s_warp_cnt[31];
        __syncthreads();
    }

    const int need_eq = group_budget - gt_total;
    if (need_eq > 0) {
        int eq_total = 0;
        for (int c = 0, g_base = 0; g_base < num_complete && eq_total < need_eq;
             ++c, g_base += 1024) {
            const int g = g_base + tid;
            const bool is_eq = (g < num_complete) &&
                               ((cached ? k_cache[c] : __float_as_uint(scores[g])) == thresh);
            if (!__syncthreads_or(is_eq)) continue;
            const uint32_t w_mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_warp_cnt[warp] = __popc(w_mask);
            __syncthreads();
            if (warp == 0) {
                int v = s_warp_cnt[lane];
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int other = __shfl_up_sync(0xffffffffu, v, off);
                    if (lane >= off) v += other;
                }
                s_warp_cnt[lane] = v;
            }
            __syncthreads();
            if (is_eq) {
                const int w_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
                const int l_off = __popc(w_mask & ((1u << lane) - 1u));
                const int dst = gt_total + eq_total + w_off + l_off;
                if (dst < group_budget) out_g[dst] = g;
            }
            eq_total += s_warp_cnt[31];
            __syncthreads();
        }
    }
}

// Batched BF16 QSA attention across `batch` independent slots (bit-exact with `qwen4_qsa_attention`).
// Grid: (batch, num_q_heads), Block: 256.
extern "C" __global__ void qwen4_qsa_attention_batch(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint64_t* __restrict__ k_ptrs, const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ selected_groups, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions, int batch,
    int num_q_heads, int num_kv_heads, int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;
    const int r = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= batch || qh >= num_q_heads || tid >= kHeadDim) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const int slot = slot_ids[r];
    const int pos = positions[r];
    const __nv_bfloat16* k_cache = reinterpret_cast<const __nv_bfloat16*>(k_ptrs[slot]);
    const __nv_bfloat16* v_cache = reinterpret_cast<const __nv_bfloat16*>(v_ptrs[slot]);
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel =
        sparse ? (selected_groups + static_cast<uint64_t>(r) * group_budget) : nullptr;

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int tail_start = num_complete * 4;
    for (int idx = warp; idx < total_keys; idx += 8) {
        int k_pos;
        if (!sparse) {
            k_pos = idx;
        } else if (idx < group_budget * 4) {
            k_pos = sel[idx >> 2] * 4 + (idx & 3);
        } else {
            k_pos = tail_start + (idx - group_budget * 4);
        }
        const uint64_t kv_base = (static_cast<uint64_t>(k_pos) * num_kv_heads + kh) * kHeadDim;
        const uint4 k_vec = reinterpret_cast<const uint4*>(k_cache + kv_base)[lane];
        float dot = q_r[0] * bf16_lo(k_vec.x);
        dot = fmaf(q_r[1], bf16_hi(k_vec.x), dot);
        dot = fmaf(q_r[2], bf16_lo(k_vec.y), dot);
        dot = fmaf(q_r[3], bf16_hi(k_vec.y), dot);
        dot = fmaf(q_r[4], bf16_lo(k_vec.z), dot);
        dot = fmaf(q_r[5], bf16_hi(k_vec.z), dot);
        dot = fmaf(q_r[6], bf16_lo(k_vec.w), dot);
        dot = fmaf(q_r[7], bf16_hi(k_vec.w), dot);
        dot = warp_sum(dot);

        const uint4 v_vec = reinterpret_cast<const uint4*>(v_cache + kv_base)[lane];
        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = fmaf(l_i, alpha, p);
        o_r[0] = fmaf(o_r[0], alpha, p * bf16_lo(v_vec.x));
        o_r[1] = fmaf(o_r[1], alpha, p * bf16_hi(v_vec.x));
        o_r[2] = fmaf(o_r[2], alpha, p * bf16_lo(v_vec.y));
        o_r[3] = fmaf(o_r[3], alpha, p * bf16_hi(v_vec.y));
        o_r[4] = fmaf(o_r[4], alpha, p * bf16_lo(v_vec.z));
        o_r[5] = fmaf(o_r[5], alpha, p * bf16_hi(v_vec.z));
        o_r[6] = fmaf(o_r[6], alpha, p * bf16_lo(v_vec.w));
        o_r[7] = fmaf(o_r[7], alpha, p * bf16_hi(v_vec.w));
        m_i = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    const int d0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) s_o[warp][d0 + j] = o_r[j];
    __syncthreads();

    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale = expf(s_m[w] - m_all);
            l_all += s_l[w] * scale;
            o_all = fmaf(s_o[w][tid], scale, o_all);
        }
    }
    const float out_val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const float g_val = sigmoidf_fast(bf16_to_f32(gate[q_row_base + tid]));
    attn_out[q_row_base + tid] = f32_to_bf16(out_val * g_val);
}

// ============================================================================
// NVFP4-4o6 Dense Projection Kernels (Ada sm_89 & Blackwell sm_120a)
// ============================================================================
// Uses exact BF16 scaled E2M1xE4M3 decoding (`e2m1x2_to_scaled_bf16x2` * `e4m3x2_scale_pairs`)
// with `mma.sync.aligned.m16n8k16` Tensor Cores and per-row F32 outer scale `s2`.
// Every kernel preloads only read-only weights/scales before `pdl_wait()`, supports `blockIdx.y`
// row tiling for `rows > 16` (`eval_sequence` & prefill), and preserves bit-exact K-order across
// `rows = 1`, `rows = 2..=8`, `rows = 9..=16`, and `rows > 16`.

namespace {

template <int kTileRows>
struct __align__(16) Nvfp4StageBuf {
    uint2 w[kTileRows][16];    // kTileRows x 128 B (256 E2M1 elements per row)
    uint8_t s[kTileRows][16];  // kTileRows x 16 B (16 E4M3 group-16 scales per row)
};

template <int K, int Warps, int kSlots, int kTileRows, int kNT>
__device__ __forceinline__ void linear_nvfp4_mma_rows_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kWCopies = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * (8 * kNT);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<kTileRows> st[Warps][kSlots];
        float red[Warps][32][kAccRegs * kNT];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = cr;
        if (cr >= n0) {
            wb = w1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            wb = w2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            wb = w3;
            lr = cr - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * (K / 2);
    };
    auto select_s_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return sb + static_cast<uint64_t>(lr) * (K / 16);
    };
    auto load_s2 = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s2_0;
        int lr = cr;
        if (cr >= n0) {
            sb = s2_1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2_2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s2_3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const uint8_t* w_ptrs[kWCopies];
#pragma unroll
    for (int q = 0; q < kWCopies; ++q) {
        const int r = q * 4 + r_w;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_w * 16;
    }
    const uint8_t* s_ptr = (lane < kTileRows) ? select_s_row(g_row0 + lane) : nullptr;

    auto issue = [&](int si) {
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < kWCopies; ++q) {
            const int r = q * 4 + r_w;
            cp_async16_cg_w(&smem.st[warp][sl].w[r][2 * (c_w ^ (r & 7))], w_ptrs[q] + stage * 128,
                            pol);
        }
        if (lane < kTileRows) {
            cp_async16_cg_w(&smem.st[warp][sl].s[lane][0], s_ptr + stage * 16, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch =
        (kSlots >= kStagesPerWarp) ? kStagesPerWarp : ((kSlots > 1) ? (kSlots - 1) : 1);
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_s2(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_s2(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1 && kPrefetch < kStagesPerWarp) {
            if (si + kPrefetch < kStagesPerWarp) {
                issue(si + kPrefetch);
            }
        }
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
        uint4 xa[kNT][4], xb[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const int x_off = stage * 32 + 2 * c;
                xa[nt][j] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);
                xb[nt][j] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int pending = min(
            kStagesPerWarp - 1 - si,
            (kPrefetch >= kStagesPerWarp) ? (kStagesPerWarp - 1) : (kSlots - 1));
        if (pending >= 3) {
            cp_async_wait<3>();
        } else if (pending == 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint2 wa = smem.st[warp][sl].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
            const uint32_t sa = smem.st[warp][sl].s[g][c];
            if constexpr (kTileRows == 16) {
                const uint2 wb = smem.st[warp][sl].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
                const uint32_t sb = smem.st[warp][sl].s[g + 8][c];
                uint32_t sc_ap, sc_bp;
                e4m3x2_bf16_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                    const uint4 dwb = e2m1x8_to_bf16x8(half == 0 ? wb.x : wb.y);
                    const uint32_t a0_0 = bf16x2_mul(dwa.x, sc_ap);
                    const uint32_t a1_0 = bf16x2_mul(dwb.x, sc_bp);
                    const uint32_t a2_0 = bf16x2_mul(dwa.y, sc_ap);
                    const uint32_t a3_0 = bf16x2_mul(dwb.y, sc_bp);
                    const uint32_t a0_1 = bf16x2_mul(dwa.z, sc_ap);
                    const uint32_t a1_1 = bf16x2_mul(dwb.z, sc_bp);
                    const uint32_t a2_1 = bf16x2_mul(dwa.w, sc_ap);
                    const uint32_t a3_1 = bf16x2_mul(dwb.w, sc_bp);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint4 xv = (half == 0) ? xa[nt][j] : xb[nt][j];
                        mma_bf16_m16n8k16(acc[nt], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
                        mma_bf16_m16n8k16(acc[nt], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
                    }
                }
            } else {
                uint32_t sc_ap, sc_unused;
                e4m3x2_bf16_pairs(sa, sc_ap, sc_unused);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                    const uint32_t a0_0 = bf16x2_mul(dwa.x, sc_ap);
                    const uint32_t a2_0 = bf16x2_mul(dwa.y, sc_ap);
                    const uint32_t a0_1 = bf16x2_mul(dwa.z, sc_ap);
                    const uint32_t a2_1 = bf16x2_mul(dwa.w, sc_ap);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint4 xv = (half == 0) ? xa[nt][j] : xb[nt][j];
                        mma_bf16_m16n8k16(acc[nt], a0_0, 0u, a2_0, 0u, xv.x, xv.y);
                        mma_bf16_m16n8k16(acc[nt], a0_1, 0u, a2_1, 0u, xv.z, xv.w);
                    }
                }
            }
        }
        __syncwarp();
    }

    auto store_out = [&](int tok, int r, float val) {
        const __nv_bfloat16 bv = f32_to_bf16(val);
        if (r < n0) {
            o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
        } else if (r < n0 + n1) {
            o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
        } else if (r < n0 + n1 + n2) {
            o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
        } else if (r < n0 + n1 + n2 + n3) {
            o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
        }
    };

    if constexpr (Warps == 1) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < rows) {
                store_out(tok0, out_ra, acc[nt][0] * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok0, out_rb, acc[nt][2] * sc_b);
                }
            }
            if (tok1 < rows) {
                store_out(tok1, out_ra, acc[nt][1] * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok1, out_rb, acc[nt][3] * sc_b);
                }
            }
        }
    } else {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
            smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
            if constexpr (kTileRows == 16) {
                smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
                smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
            }
        }
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                float sum0 = smem.red[0][lane][nt * kAccRegs + 0];
                float sum1 = smem.red[0][lane][nt * kAccRegs + 1];
                float sum2 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 2] : 0.0f;
                float sum3 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 3] : 0.0f;
#pragma unroll
                for (int w = 1; w < Warps; ++w) {
                    sum0 += smem.red[w][lane][nt * kAccRegs + 0];
                    sum1 += smem.red[w][lane][nt * kAccRegs + 1];
                    if constexpr (kTileRows == 16) {
                        sum2 += smem.red[w][lane][nt * kAccRegs + 2];
                        sum3 += smem.red[w][lane][nt * kAccRegs + 3];
                    }
                }
                const int tok0 = row_base + nt * 8 + 2 * t;
                const int tok1 = tok0 + 1;
                if (tok0 < rows) {
                    store_out(tok0, out_ra, sum0 * sc_a);
                    if constexpr (kTileRows == 16) {
                        store_out(tok0, out_rb, sum2 * sc_b);
                    }
                }
                if (tok1 < rows) {
                    store_out(tok1, out_ra, sum1 * sc_a);
                    if constexpr (kTileRows == 16) {
                        store_out(tok1, out_rb, sum3 * sc_b);
                    }
                }
            }
        }
    }
}

// Warp-pair `nt`-split NVFP4 Tensor Core kernel for `rows >= 9` (`kTileRows = 16`, 16 tokens/CTA,
// tiled over `blockIdx.y` for `eval_sequence` & prefill). 100% bit-exact with `rows = 1..=8`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_nvfp4_mma_rows16_split_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<16> st[KWarps][kSlots];
        float red[2][KWarps][32][4];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = cr;
        if (cr >= n0) {
            wb = w1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            wb = w2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            wb = w3;
            lr = cr - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * (K / 2);
    };
    auto select_s_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return sb + static_cast<uint64_t>(lr) * (K / 16);
    };
    auto load_s2 = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s2_0;
        int lr = cr;
        if (cr >= n0) {
            sb = s2_1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2_2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s2_3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const int row_half_base = nt * 8;
    const uint8_t* w_ptrs[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = row_half_base + q * 4 + r_w;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_w * 16;
    }
    const uint8_t* s_ptr = (lane < 8) ? select_s_row(g_row0 + row_half_base + lane) : nullptr;

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int r = row_half_base + q * 4 + r_w;
            cp_async16_cg_w(&smem.st[kw][sl].w[r][2 * (c_w ^ (r & 7))], w_ptrs[q] + stage * 128,
                            pol);
        }
        if (lane < 8) {
            cp_async16_cg_w(&smem.st[kw][sl].s[row_half_base + lane][0], s_ptr + stage * 16, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_s2(out_ra) : 0.0f;
    const float sc_b = (kw == 0) ? load_s2(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint2 wa = smem.st[kw][sl].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
            const uint2 wb = smem.st[kw][sl].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
            const uint32_t sa = smem.st[kw][sl].s[g][c];
            const uint32_t sb = smem.st[kw][sl].s[g + 8][c];
            uint32_t sc_ap, sc_bp;
            e4m3x2_bf16_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                const uint4 dwb = e2m1x8_to_bf16x8(half == 0 ? wb.x : wb.y);
                const uint4 xv = (half == 0) ? xa[j] : xb[j];
                mma_bf16_m16n8k16(acc, bf16x2_mul(dwa.x, sc_ap), bf16x2_mul(dwb.x, sc_bp),
                                  bf16x2_mul(dwa.y, sc_ap), bf16x2_mul(dwb.y, sc_bp), xv.x, xv.y);
                mma_bf16_m16n8k16(acc, bf16x2_mul(dwa.z, sc_ap), bf16x2_mul(dwb.z, sc_bp),
                                  bf16x2_mul(dwa.w, sc_ap), bf16x2_mul(dwb.w, sc_bp), xv.z, xv.w);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    smem.red[nt][kw][lane][2] = acc[2];
    smem.red[nt][kw][lane][3] = acc[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = smem.red[nt][0][lane][2];
        float sum3 = smem.red[nt][0][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            sum2 += smem.red[nt][w][lane][2];
            sum3 += smem.red[nt][w][lane][3];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            store_out(tok0, out_rb, sum2 * sc_b);
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            store_out(tok1, out_rb, sum3 * sc_b);
        }
    }
}

template <int kTileRows, int kNT>
__device__ __forceinline__ void hc_down_splitk_nvfp4_rows_impl(
    const uint8_t* __restrict__ down_w, const uint8_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    float* __restrict__ partials, int rows, int stride) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kDownTiles = 256 / kTileRows;
    constexpr int kWCopies = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool is_inj = tile >= kDownTiles;
    const int k_base = sp * 1024 + warp * 256;

    __shared__ union {
        Nvfp4StageBuf<kTileRows> nv[4];
        uint4 w_inj[4][4][32];
        float red[4][32][kAccRegs * kNT];
    } smem;

    const uint64_t pol = siphon_ptx::evict_first_policy();
    if (!is_inj) {
        const int base_row = tile * kTileRows;
        const int c_w = lane & 7;
        const int r_w = lane >> 3;
#pragma unroll
        for (int q = 0; q < kWCopies; ++q) {
            const int r = q * 4 + r_w;
            cp_async16_cg_w(&smem.nv[warp].w[r][2 * (c_w ^ (r & 7))],
                            down_w + static_cast<uint64_t>(base_row + r) * 4096 + (k_base >> 1) +
                                c_w * 16,
                            pol);
        }
        if (lane < kTileRows) {
            cp_async16_cg_w(&smem.nv[warp].s[lane][0],
                            down_s + static_cast<uint64_t>(base_row + lane) * 512 + (k_base >> 4),
                            pol);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 32 + lane;
            const int r = idx >> 5;
            const int c = idx & 31;
            cp_async16_cg_w(&smem.w_inj[warp][r][c ^ (r & 3)],
                            inject_w + static_cast<uint64_t>(r) * 8192 + k_base + c * 8, pol);
        }
    }
    cp_async_commit();
    pdl_wait();
    pdl_trigger();

    const int row_base = static_cast<int>(blockIdx.z) * (kNT * 8);
    const uint4* hn_row[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        hn_row[nt] =
            live[nt] ? reinterpret_cast<const uint4*>(hn + static_cast<uint64_t>(r_idx) * 8192 + k_base)
                     : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    uint4 xa_pre[kNT][4], xb_pre[kNT][4];
    if constexpr (kTileRows == 16) {
        if (!is_inj) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 4 * j + t;
                    xa_pre[nt][j] = live[nt] ? hn_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
                    xb_pre[nt][j] = live[nt] ? hn_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    cp_async_wait<0>();
    __syncwarp();

    if (!is_inj) {
        if constexpr (kTileRows == 16) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint2 wa = smem.nv[warp].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
                const uint2 wb = smem.nv[warp].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
                const uint32_t sa = smem.nv[warp].s[g][c];
                const uint32_t sb = smem.nv[warp].s[g + 8][c];
                uint32_t sc_ap, sc_bp;
                e4m3x2_scale_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t waw = (q < 2) ? wa.x : wa.y;
                    const uint32_t wbw = (q < 2) ? wb.x : wb.y;
                    const int sh = (q & 1) * 16;
                    const uint32_t a0 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                    const uint32_t a1 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> sh) & 0xffu), sc_bp);
                    const uint32_t a2 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                    const uint32_t a3 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> (sh + 8)) & 0xffu), sc_bp);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa_pre[nt][j].x
                                            : (q == 1) ? xa_pre[nt][j].z
                                            : (q == 2) ? xb_pre[nt][j].x
                                                       : xb_pre[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa_pre[nt][j].y
                                            : (q == 1) ? xa_pre[nt][j].w
                                            : (q == 2) ? xb_pre[nt][j].y
                                                       : xb_pre[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint2 wa = smem.nv[warp].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
                const uint32_t sa = smem.nv[warp].s[g][c];
                uint32_t sc_ap, sc_unused;
                e4m3x2_scale_pairs(sa, sc_ap, sc_unused);
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const uint4 xa = live[nt] ? hn_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xb = live[nt] ? hn_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t waw = (q < 2) ? wa.x : wa.y;
                        const int sh = (q & 1) * 16;
                        const uint32_t a0 =
                            bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                        const uint32_t a2 =
                            bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                        const uint32_t x0 =
                            (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
                        const uint32_t x1 =
                            (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
                        mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
                    }
                }
            }
        }
    } else {
        const int row_a = (g < 4) ? g : 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w_inj[warp][row_a][c ^ (row_a & 3)];
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint4 xv = live[nt] ? hn_row[nt][c] : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16_m16n8k16(acc[nt], a.x, a.x, a.y, a.y, xv.x, xv.y);
                mma_bf16_m16n8k16(acc[nt], a.z, a.z, a.w, a.w, xv.z, xv.w);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
        smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
        if constexpr (kTileRows == 16) {
            smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
            smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float s0 = smem.red[0][lane][nt * kAccRegs + 0] + smem.red[1][lane][nt * kAccRegs + 0] +
                             smem.red[2][lane][nt * kAccRegs + 0] + smem.red[3][lane][nt * kAccRegs + 0];
            const float s1 = smem.red[0][lane][nt * kAccRegs + 1] + smem.red[1][lane][nt * kAccRegs + 1] +
                             smem.red[2][lane][nt * kAccRegs + 1] + smem.red[3][lane][nt * kAccRegs + 1];
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (!is_inj) {
                const int base_row = tile * kTileRows;
                if (tok0 < rows) {
                    partials[(static_cast<uint64_t>(tok0) * stride + base_row + g) * 8 + sp] = s0;
                }
                if (tok1 < rows) {
                    partials[(static_cast<uint64_t>(tok1) * stride + base_row + g) * 8 + sp] = s1;
                }
                if constexpr (kTileRows == 16) {
                    const float s2 =
                        smem.red[0][lane][nt * kAccRegs + 2] + smem.red[1][lane][nt * kAccRegs + 2] +
                        smem.red[2][lane][nt * kAccRegs + 2] + smem.red[3][lane][nt * kAccRegs + 2];
                    const float s3 =
                        smem.red[0][lane][nt * kAccRegs + 3] + smem.red[1][lane][nt * kAccRegs + 3] +
                        smem.red[2][lane][nt * kAccRegs + 3] + smem.red[3][lane][nt * kAccRegs + 3];
                    if (tok0 < rows) {
                        partials[(static_cast<uint64_t>(tok0) * stride + base_row + g + 8) * 8 + sp] = s2;
                    }
                    if (tok1 < rows) {
                        partials[(static_cast<uint64_t>(tok1) * stride + base_row + g + 8) * 8 + sp] = s3;
                    }
                }
            } else if (g < 4) {
                if (tok0 < rows) {
                    partials[(static_cast<uint64_t>(tok0) * stride + 256 + g) * 8 + sp] = s0;
                }
                if (tok1 < rows) {
                    partials[(static_cast<uint64_t>(tok1) * stride + 256 + g) * 8 + sp] = s1;
                }
            }
        }
    }
}

template <int kNT>
__device__ __forceinline__ void hc_up_mix_nvfp4_rows_impl(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const float* __restrict__ down_s2, const float* down_partials,
    const __nv_bfloat16* pre_down, const __nv_bfloat16* hyper_normed,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inj_w_out, int rows, int stride) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    constexpr int kMaxRows = kNT * 8;
    const int d0 = static_cast<int>(blockIdx.x) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<8> up[4];      // 4,608 B
        float mix[4][kMaxRows][9];   // 1.15 KiB
    } smem;
    __shared__ __align__(16) __nv_bfloat16 s_down[kMaxRows][256];
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][kMaxRows][8];

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = q * 4 + r_w;
        cp_async16_cg_w(&smem.up[s].w[r][2 * (c_w ^ (r & 7))],
                        up_w + (static_cast<uint64_t>(s) * 2048 + d0 + r) * 128 + c_w * 16, pol);
    }
    if (lane < 8) {
        cp_async16_cg_w(&smem.up[s].s[lane][0],
                        up_s + (static_cast<uint64_t>(s) * 2048 + d0 + lane) * 16, pol);
    }
    cp_async_commit();
    const float ds0 = (pre_down == nullptr) ? __ldg(down_s2 + tid) : 0.0f;
    const float ds1 = (pre_down == nullptr) ? __ldg(down_s2 + tid + 128) : 0.0f;
    const float sc_a = __ldg(up_s2 + s * 2048 + d0 + g);

    pdl_wait();
    pdl_trigger();

    const uint64_t s_off = static_cast<uint64_t>(s) * 2048 + d0;
    if (lane < rows) {
        cp_async16_cg(&s_hn[s][lane][0],
                      hyper_normed + static_cast<uint64_t>(lane) * 8192 + s_off);
    }
    cp_async_commit();

    if (pre_down != nullptr) {
        const uint4* pd4 = reinterpret_cast<const uint4*>(pre_down);
        uint4* sd4 = reinterpret_cast<uint4*>(&s_down[0][0]);
        const int total_u4 = rows * 32;
        for (int i = tid; i < total_u4; i += 128) {
            sd4[i] = pd4[i];
        }
    } else {
        const float4* dp4 = reinterpret_cast<const float4*>(down_partials);
        for (int r = 0; r < rows; ++r) {
            const uint64_t row_base = static_cast<uint64_t>(r) * stride * 2;
            const float4 a0 = dp4[row_base + tid * 2];
            const float4 b0 = dp4[row_base + tid * 2 + 1];
            const float sum0 = (a0.x + a0.y) + (a0.z + a0.w) + (b0.x + b0.y) + (b0.z + b0.w);
            const float v0 = bf16_to_f32(f32_to_bf16(sum0 * ds0));
            s_down[r][tid] = f32_to_bf16(siluf(v0 * 0.25f));

            const float4 a1 = dp4[row_base + (tid + 128) * 2];
            const float4 b1 = dp4[row_base + (tid + 128) * 2 + 1];
            const float sum1 = (a1.x + a1.y) + (a1.z + a1.w) + (b1.x + b1.y) + (b1.z + b1.w);
            const float v1 = bf16_to_f32(f32_to_bf16(sum1 * ds1));
            s_down[r][tid + 128] = f32_to_bf16(siluf(v1 * 0.25f));
        }
        if (blockIdx.x == 0 && inj_w_out != nullptr && tid < rows * 4) {
            const int r = tid >> 2;
            const int st = tid & 3;
            const uint64_t off = (static_cast<uint64_t>(r) * stride + 256 + st) * 2;
            const float4 a = dp4[off];
            const float4 b = dp4[off + 1];
            const float sum = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            const float v = bf16_to_f32(f32_to_bf16(sum));
            inj_w_out[r * 4 + st] = 2.0f * sigmoidf_fast(v * 0.25f);
        }
    }

    cp_async_wait<1>();
    __syncthreads();

    const uint4* sd_row[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = nt * 8 + g;
        live[nt] = r_idx < rows;
        sd_row[nt] = live[nt] ? reinterpret_cast<const uint4*>(&s_down[r_idx][0]) : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * j + t;
        const uint2 wa = smem.up[s].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
        const uint32_t sa = smem.up[s].s[g][c];
        uint32_t sc_ap, sc_unused;
        e4m3x2_scale_pairs(sa, sc_ap, sc_unused);
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const uint4 xa = live[nt] ? sd_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = live[nt] ? sd_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t waw = (q < 2) ? wa.x : wa.y;
                const int sh = (q & 1) * 16;
                const uint32_t a0 =
                    bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                const uint32_t a2 =
                    bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                const uint32_t x0 = (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
                const uint32_t x1 = (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
                mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            const float u0 = bf16_to_f32(f32_to_bf16(acc[nt][0] * sc_a));
            smem.mix[s][tok0][g] = sigmoidf_fast(u0) * bf16_to_f32(s_hn[s][tok0][g]);
        }
        if (tok1 < rows) {
            const float u1 = bf16_to_f32(f32_to_bf16(acc[nt][1] * sc_a));
            smem.mix[s][tok1][g] = sigmoidf_fast(u1) * bf16_to_f32(s_hn[s][tok1][g]);
        }
    }
    __syncthreads();

    const int r = tid >> 3;
    const int ld = tid & 7;
    if (r < rows) {
        const float avg =
            (smem.mix[0][r][ld] + smem.mix[1][r][ld] + smem.mix[2][r][ld] + smem.mix[3][r][ld]) *
            0.25f;
        mixed[static_cast<uint64_t>(r) * 2048 + d0 + ld] = f32_to_bf16(avg);
    }
}

__device__ __forceinline__ void hc_up_mix_nvfp4_rows16_split_impl(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const __nv_bfloat16* pre_down,
    const __nv_bfloat16* hyper_normed, __nv_bfloat16* __restrict__ mixed, int rows) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    const int d0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tile_rows = min(16, rows - row_base);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = warp >> 2;
    const int s = warp & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<16> up[4];   // 9,216 B
        float mix[4][16][17];
    } smem;
    __shared__ __align__(16) __nv_bfloat16 s_down[16][256];
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][16][16];

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const int row_half_base = nt * 8;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = row_half_base + q * 4 + r_w;
        cp_async16_cg_w(&smem.up[s].w[r][2 * (c_w ^ (r & 7))],
                        up_w + (static_cast<uint64_t>(s) * 2048 + d0 + r) * 128 + c_w * 16, pol);
    }
    if (lane < 8) {
        cp_async16_cg_w(&smem.up[s].s[row_half_base + lane][0],
                        up_s + (static_cast<uint64_t>(s) * 2048 + d0 + row_half_base + lane) * 16,
                        pol);
    }
    cp_async_commit();
    const float sc_a = __ldg(up_s2 + s * 2048 + d0 + g);
    const float sc_b = __ldg(up_s2 + s * 2048 + d0 + g + 8);

    pdl_wait();
    pdl_trigger();

    const uint64_t s_off = static_cast<uint64_t>(s) * 2048 + d0 + nt * 8;
    if (lane < tile_rows) {
        cp_async16_cg(&s_hn[s][lane][nt * 8],
                      hyper_normed + static_cast<uint64_t>(row_base + lane) * 8192 + s_off);
    }
    cp_async_commit();

    const uint4* pd4 = reinterpret_cast<const uint4*>(pre_down + static_cast<uint64_t>(row_base) * 256);
    uint4* sd4 = reinterpret_cast<uint4*>(&s_down[0][0]);
    const int total_u4 = tile_rows * 32;
    for (int i = tid; i < total_u4; i += 256) {
        sd4[i] = pd4[i];
    }

    cp_async_wait<1>();
    __syncthreads();

    const int r_idx = nt * 8 + g;
    const bool live = r_idx < tile_rows;
    const uint4* sd_row = live ? reinterpret_cast<const uint4*>(&s_down[r_idx][0]) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * j + t;
        const uint2 wa = smem.up[s].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
        const uint2 wb = smem.up[s].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
        const uint32_t sa = smem.up[s].s[g][c];
        const uint32_t sb = smem.up[s].s[g + 8][c];
        uint32_t sc_ap, sc_bp;
        e4m3x2_scale_pairs(sa | (sb << 8), sc_ap, sc_bp);
        const uint4 xa = live ? sd_row[2 * c] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xb = live ? sd_row[2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t waw = (q < 2) ? wa.x : wa.y;
            const uint32_t wbw = (q < 2) ? wb.x : wb.y;
            const int sh = (q & 1) * 16;
            const uint32_t a0 = bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
            const uint32_t a1 = bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> sh) & 0xffu), sc_bp);
            const uint32_t a2 =
                bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
            const uint32_t a3 =
                bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> (sh + 8)) & 0xffu), sc_bp);
            const uint32_t x0 = (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
            const uint32_t x1 = (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
            mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    const int tok0 = nt * 8 + 2 * t;
    const int tok1 = tok0 + 1;
    if (tok0 < tile_rows) {
        const float u0a = bf16_to_f32(f32_to_bf16(acc[0] * sc_a));
        const float u0b = bf16_to_f32(f32_to_bf16(acc[2] * sc_b));
        smem.mix[s][tok0][g] = sigmoidf_fast(u0a) * bf16_to_f32(s_hn[s][tok0][g]);
        smem.mix[s][tok0][g + 8] = sigmoidf_fast(u0b) * bf16_to_f32(s_hn[s][tok0][g + 8]);
    }
    if (tok1 < tile_rows) {
        const float u1a = bf16_to_f32(f32_to_bf16(acc[1] * sc_a));
        const float u1b = bf16_to_f32(f32_to_bf16(acc[3] * sc_b));
        smem.mix[s][tok1][g] = sigmoidf_fast(u1a) * bf16_to_f32(s_hn[s][tok1][g]);
        smem.mix[s][tok1][g + 8] = sigmoidf_fast(u1b) * bf16_to_f32(s_hn[s][tok1][g + 8]);
    }
    __syncthreads();

    const int r = tid >> 4;
    const int ld = tid & 15;
    if (r < tile_rows) {
        const float avg =
            (smem.mix[0][r][ld] + smem.mix[1][r][ld] + smem.mix[2][r][ld] + smem.mix[3][r][ld]) *
            0.25f;
        mixed[static_cast<uint64_t>(row_base + r) * 2048 + d0 + ld] = f32_to_bf16(avg);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(32, 8) void qwen4_linear_nvfp4_k256_rows(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    linear_nvfp4_mma_rows_impl<256, 1, 1, 16, 1>(w0, s0, s2_0, o0, n0, w1, s1, s2_1, o1, n1,
                                                 w2, s2, s2_2, o2, n2, w3, s3, s2_3, o3, n3, x, rows);
}

extern "C" __global__ __launch_bounds__(32, 8) void qwen4_linear_nvfp4_k256_rows16(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    linear_nvfp4_mma_rows_impl<256, 1, 1, 16, 2>(w0, s0, s2_0, o0, n0, w1, s1, s2_1, o1, n1,
                                                 w2, s2, s2_2, o2, n2, w3, s3, s2_3, o3, n3, x, rows);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_linear_nvfp4_k8192_rows16(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    linear_nvfp4_mma_rows16_split_impl<8192, 4, 2>(w0, s0, s2_0, o0, n0, w1, s1, s2_1, o1, n1,
                                                   w2, s2, s2_2, o2, n2, w3, s3, s2_3, o3, n3, x, rows);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_down_splitk_nvfp4_rows(
    const uint8_t* __restrict__ down_w, const uint8_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    float* __restrict__ partials, int rows, int stride) {
    hc_down_splitk_nvfp4_rows_impl<8, 1>(down_w, down_s, inject_w, hn, partials, rows, stride);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_down_splitk_nvfp4_rows16(
    const uint8_t* __restrict__ down_w, const uint8_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    float* __restrict__ partials, int rows, int stride) {
    hc_down_splitk_nvfp4_rows_impl<16, 2>(down_w, down_s, inject_w, hn, partials, rows, stride);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_up_mix_nvfp4_rows(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const float* __restrict__ down_s2, const float* down_partials,
    const __nv_bfloat16* pre_down, const __nv_bfloat16* hyper_normed,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inj_w_out, int rows, int stride) {
    hc_up_mix_nvfp4_rows_impl<1>(up_w, up_s, up_s2, down_s2, down_partials, pre_down, hyper_normed,
                                 mixed, inj_w_out, rows, stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_hc_up_mix_nvfp4_rows16(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const __nv_bfloat16* pre_down,
    const __nv_bfloat16* hyper_normed, __nv_bfloat16* __restrict__ mixed, int rows) {
    hc_up_mix_nvfp4_rows16_split_impl(up_w, up_s, up_s2, pre_down, hyper_normed, mixed, rows);
}

// ============================================================================
// FP16 / BF16 Gated DeltaNet Recurrent State Kernels
// ============================================================================
// Halves GDN recurrent state VRAM (60 -> 30 MiB/stream) and DRAM traffic (1.92 -> 0.96 GB/step at
// B=16) while performing the exact FP32 DeltaNet recurrence in registers. Multi-token loops round
// state through FP16/BF16 after each step so B=1, MTP verify, B=2..16 batch, and eval_sequence
// remain 100% bit-exact with one another.

namespace {

// Single-stream decode & short-chunk (`rows < 64`) GDN recurrence with FP16/BF16 state storage.
// Grid: num_v_heads * 4 (= 128), Block: 128 (8 k-groups x 16 uint32 pairs = 32 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint16_t* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
    }

    constexpr float kQScale = 0.08838834764831845f;

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        smem_q[tid] = q_raw * q_inv;
        smem_k[tid] = k_raw * k_inv;
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;
        const float v_val0 = bf16_to_f32(v_ptr[0]);
        const float v_val1 = bf16_to_f32(v_ptr[1]);

        float kv_part0 = 0.0f;
        float kv_part1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
            kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
        }
        smem_red[kg][vc2 * 2] = kv_part0;
        smem_red[kg][vc2 * 2 + 1] = kv_part1;
        __syncthreads();
        const float kv_mem0 =
            ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
             (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
            ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
             (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
        const float kv_mem1 =
            ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
             (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
            ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
             (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
        const float delta0 = (v_val0 - kv_mem0) * beta;
        const float delta1 = (v_val1 - kv_mem1) * beta;

        float out_part0 = 0.0f;
        float out_part1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            const float qj = smem_q[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            out_part0 = fmaf(s_reg[j].x, qj, out_part0);
            out_part1 = fmaf(s_reg[j].y, qj, out_part1);
        }
        smem_red_out[kg][vc2 * 2] = out_part0;
        smem_red_out[kg][vc2 * 2 + 1] = out_part1;
        __syncthreads();
        if (kg == 0) {
            const float out_val0 =
                ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
                 (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
                ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
                 (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
            const float out_val1 =
                ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
                 (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
                ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
                 (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
            __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
            dst[0] = f32_to_bf16(out_val0);
            dst[1] = f32_to_bf16(out_val1);
        }
        if (r + 1 < rows) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                         pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
    }
}

// Read-only verify variant for FP16/BF16 GDN recurrent state.
// Grid: num_v_heads * 4 (= 128), Block: 128 (8 k-groups x 16 uint32 pairs = 32 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_verify_record_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint16_t* state_in,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, const int32_t* branch_parent_ptr, int rows,
    int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[8][kHeadDim];
    __shared__ float smem_k[8][kHeadDim];
    __shared__ float smem_v[8][32];
    __shared__ float smem_decay[8];
    __shared__ float smem_beta[8];
    __shared__ float smem_red_kv[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ uint32_t smem_s_bp[128][16];

    // Preload read-only per-head parameters, round-constant `branch_parent`, and read-only
    // `state_in` (1 MiB/layer) BEFORE `pdl_wait()` so state DRAM reads overlap `conv1d_silu_verify`.
    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);
    const uint16_t* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] =
            unpack_state2<kBf16>(ld_global_cs_u32(s_in_head + (k_base + j) * kHeadDim + v_col0));
    }
    asm volatile(""
                 :
                 : "f"(s_reg[0].x), "f"(s_reg[4].x), "f"(s_reg[8].x), "f"(s_reg[12].x));
    pdl_wait();
    pdl_trigger();

    constexpr float kQScale = 0.08838834764831845f;
    const int v_col_lane = v_tile * 32 + lane;

    // Tile verify rows in 8-row chunks so SMEM stays at 19 KiB while supporting `rows <= 16`.
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int chunk = min(8, rows - r0);
        for (int lr = warp; lr < chunk; lr += 4) {
            const int r = r0 + lr;
            const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
            const __nv_bfloat16* q_ptr = row_qkv + kh * kHeadDim;
            const __nv_bfloat16* k_ptr = row_qkv + key_dim + kh * kHeadDim;
            const float q0 = bf16_to_f32(q_ptr[lane]);
            const float q1 = bf16_to_f32(q_ptr[lane + 32]);
            const float q2 = bf16_to_f32(q_ptr[lane + 64]);
            const float q3 = bf16_to_f32(q_ptr[lane + 96]);
            const float k0 = bf16_to_f32(k_ptr[lane]);
            const float k1 = bf16_to_f32(k_ptr[lane + 32]);
            const float k2 = bf16_to_f32(k_ptr[lane + 64]);
            const float k3 = bf16_to_f32(k_ptr[lane + 96]);

            const float qs0 = warp_sum(q0 * q0);
            const float qs1 = warp_sum(q1 * q1);
            const float qs2 = warp_sum(q2 * q2);
            const float qs3 = warp_sum(q3 * q3);
            const float ks0 = warp_sum(k0 * k0);
            const float ks1 = warp_sum(k1 * k1);
            const float ks2 = warp_sum(k2 * k2);
            const float ks3 = warp_sum(k3 * k3);

            const float q_inv = rsqrtf(qs0 + qs1 + qs2 + qs3 + 1e-6f) * kQScale;
            const float k_inv = rsqrtf(ks0 + ks1 + ks2 + ks3 + 1e-6f);
            smem_q[lr][lane] = q0 * q_inv;
            smem_q[lr][lane + 32] = q1 * q_inv;
            smem_q[lr][lane + 64] = q2 * q_inv;
            smem_q[lr][lane + 96] = q3 * q_inv;
            const float kn0 = k0 * k_inv;
            const float kn1 = k1 * k_inv;
            const float kn2 = k2 * k_inv;
            const float kn3 = k3 * k_inv;
            smem_k[lr][lane] = kn0;
            smem_k[lr][lane + 32] = kn1;
            smem_k[lr][lane + 64] = kn2;
            smem_k[lr][lane + 96] = kn3;
            if (v_tile == 0 && (h % kv_ratio) == 0) {
                float* rk = rec_k + (static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim;
                rk[lane] = kn0;
                rk[lane + 32] = kn1;
                rk[lane + 64] = kn2;
                rk[lane + 96] = kn3;
            }
            const float v_val = bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col_lane]);
            smem_v[lr][lane] = v_val;
            rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col_lane] = v_val;
            if (lane == 0) {
                const float beta =
                    sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
                const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
                const float decay = expf(neg_a * softplusf(a_val + dt_b));
                smem_decay[lr] = decay;
                smem_beta[lr] = beta;
                if (v_tile == 0) {
                    const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
                    rec_db[db_off] = decay;
                    rec_db[db_off + 1] = beta;
                }
            }
        }
        __syncthreads();

        for (int lr = 0; lr < chunk; ++lr) {
            const int r = r0 + lr;
            const float decay = smem_decay[lr];
            const float beta = smem_beta[lr];
            const float v_val0 = smem_v[lr][vc2 * 2];
            const float v_val1 = smem_v[lr][vc2 * 2 + 1];
            const float* sk = &smem_k[lr][k_base];
            const float* sq = &smem_q[lr][k_base];

            float kv_part0 = 0.0f;
            float kv_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = sk[j];
                s_reg[j].x *= decay;
                s_reg[j].y *= decay;
                kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
                kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
            }
            smem_red_kv[kg][vc2 * 2] = kv_part0;
            smem_red_kv[kg][vc2 * 2 + 1] = kv_part1;
            __syncthreads();
            const float kv_mem0 =
                ((smem_red_kv[0][vc2 * 2] + smem_red_kv[1][vc2 * 2]) +
                 (smem_red_kv[2][vc2 * 2] + smem_red_kv[3][vc2 * 2])) +
                ((smem_red_kv[4][vc2 * 2] + smem_red_kv[5][vc2 * 2]) +
                 (smem_red_kv[6][vc2 * 2] + smem_red_kv[7][vc2 * 2]));
            const float kv_mem1 =
                ((smem_red_kv[0][vc2 * 2 + 1] + smem_red_kv[1][vc2 * 2 + 1]) +
                 (smem_red_kv[2][vc2 * 2 + 1] + smem_red_kv[3][vc2 * 2 + 1])) +
                ((smem_red_kv[4][vc2 * 2 + 1] + smem_red_kv[5][vc2 * 2 + 1]) +
                 (smem_red_kv[6][vc2 * 2 + 1] + smem_red_kv[7][vc2 * 2 + 1]));
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;

            float out_part0 = 0.0f;
            float out_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = sk[j];
                const float qj = sq[j];
                s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
                s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
                out_part0 = fmaf(s_reg[j].x, qj, out_part0);
                out_part1 = fmaf(s_reg[j].y, qj, out_part1);
            }
            smem_red_out[kg][vc2 * 2] = out_part0;
            smem_red_out[kg][vc2 * 2 + 1] = out_part1;
            __syncthreads();
            if (kg == 0) {
                const float out_val0 =
                    ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
                     (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
                    ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
                     (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
                const float out_val1 =
                    ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
                     (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
                    ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
                     (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
                __nv_bfloat16* dst =
                    core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
                dst[0] = f32_to_bf16(out_val0);
                dst[1] = f32_to_bf16(out_val1);
            }
            if (r + 1 < rows) {
                const bool save_bp = has_branch && (r == bp);
                const bool load_bp = has_branch && (r + 1 == rows - 1);
                if (load_bp) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        s_reg[j] = unpack_state2<kBf16>(smem_s_bp[tid][j]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const uint32_t packed = pack_state2<kBf16>(s_reg[j].x, s_reg[j].y);
                        if (save_bp) smem_s_bp[tid][j] = packed;
                        s_reg[j] = unpack_state2<kBf16>(packed);
                    }
                }
            }
        }
        if (r0 + 8 < rows) {
            __syncthreads();
        }
    }
}

// Batched post-verify GDN state commit across all GDN layers for FP16/BF16 state.
// Grid: (num_v_heads * 4, num_layers or 1), Block: 128.
template <bool kBf16>
__device__ __forceinline__ void gdn_commit_replay_batch_u16_impl(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    pdl_trigger();
    if (slot_ptr != nullptr) {
        slot = slot_ptr[0];
        keep = slot + 1;
    }
    constexpr int kHeadDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;
    const int h = b >> 2;
    const int v_tile = b & 3;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];

    for (int layer = static_cast<int>(blockIdx.y); layer < num_layers;
         layer += static_cast<int>(gridDim.y)) {
        const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
        const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
        const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
        const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
        uint16_t* __restrict__ state = reinterpret_cast<uint16_t*>(lp[3]);
        const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
        __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);

        if (conv_hist != nullptr && conv_dst != nullptr) {
            const __nv_bfloat16* conv_src =
                conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;
            const int vec8 = conv_elems >> 3;
            const int gtid = b * 128 + tid;
            const int stride = static_cast<int>(gridDim.x) * 128;
            const uint4* cs = reinterpret_cast<const uint4*>(conv_src);
            uint4* cd = reinterpret_cast<uint4*>(conv_dst);
            for (int i = gtid; i < vec8; i += stride) {
                cd[i] = cs[i];
            }
        }

        if (h >= num_v_heads) continue;

        uint16_t* s_head = state + static_cast<uint64_t>(h) * head_elems;
        float2 s_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] =
                unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
        }

        for (int r = 0; r < keep; ++r) {
            const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;
            smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];
            const float* rv =
                rec_v + (static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col0;
            const float v_val0 = rv[0];
            const float v_val1 = rv[1];
            const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;
            const float decay = rec_db[db_off];
            const float beta = rec_db[db_off + 1];
            __syncthreads();

            float kv_part0 = 0.0f;
            float kv_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x *= decay;
                s_reg[j].y *= decay;
                kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
                kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
            }
            smem_red[kg][vc2 * 2] = kv_part0;
            smem_red[kg][vc2 * 2 + 1] = kv_part1;
            __syncthreads();
            const float kv_mem0 =
                ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
                 (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
                ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
                 (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
            const float kv_mem1 =
                ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
                 (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
                ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
                 (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
                s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            }
            if (r + 1 < keep) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_reg[j] = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                             pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
        }
        if (layer + static_cast<int>(gridDim.y) < num_layers) {
            __syncthreads();
        }
    }
}

// Batched decode (`B = 2..16`) GDN recurrence with vectorized `uint2` `.cs` (128B coalesced per
// half-warp) FP16/BF16 state loads & stores.
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 uint2 quads = 64 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_batch_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ core_out, int batch, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int v_tile = static_cast<int>(blockIdx.x) & 1;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= batch || h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];
    __shared__ float smem_red_out[8][64];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    uint16_t* state = reinterpret_cast<uint16_t*>(state_ptrs[slot_ids[r]]);
    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float4 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
        const float2 p0 = unpack_state2<kBf16>(raw.x);
        const float2 p1 = unpack_state2<kBf16>(raw.y);
        s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
    }

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
    const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
    const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        smem_qnorm[warp] = q_sq;
        smem_knorm[warp] = k_sq;
    }
    __syncthreads();
    const float q_inv =
        rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
    const float k_inv =
        rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
    smem_q[tid] = q_raw * q_inv;
    smem_k[tid] = k_raw * k_inv;
    __syncthreads();

    const float beta =
        sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
    const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
    const float decay = expf(neg_a * softplusf(a_val + dt_b));
    const uint2 v_raw =
        *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);
    const float v0 = bf16_lo(v_raw.x);
    const float v1 = bf16_hi(v_raw.x);
    const float v2 = bf16_lo(v_raw.y);
    const float v3 = bf16_hi(v_raw.y);

    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        s_reg[j].x *= decay;
        s_reg[j].y *= decay;
        s_reg[j].z *= decay;
        s_reg[j].w *= decay;
        kv0 = fmaf(s_reg[j].x, kj, kv0);
        kv1 = fmaf(s_reg[j].y, kj, kv1);
        kv2 = fmaf(s_reg[j].z, kj, kv2);
        kv3 = fmaf(s_reg[j].w, kj, kv3);
    }
    const int c0 = vc4 * 4;
    smem_red[kg][c0 + 0] = kv0;
    smem_red[kg][c0 + 1] = kv1;
    smem_red[kg][c0 + 2] = kv2;
    smem_red[kg][c0 + 3] = kv3;
    __syncthreads();

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;
    const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;
    const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;
    const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        const float qj = smem_q[k_base + j];
        s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
        s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
        s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
        s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
        o0 = fmaf(s_reg[j].x, qj, o0);
        o1 = fmaf(s_reg[j].y, qj, o1);
        o2 = fmaf(s_reg[j].z, qj, o2);
        o3 = fmaf(s_reg[j].w, qj, o3);
    }
    smem_red_out[kg][c0 + 0] = o0;
    smem_red_out[kg][c0 + 1] = o1;
    smem_red_out[kg][c0 + 2] = o2;
    smem_red_out[kg][c0 + 3] = o3;
    __syncthreads();

    if (kg == 0) {
        const uint2 packed_out = make_uint2(
            pack_bf16x2_f32(red8(smem_red_out, c0 + 0), red8(smem_red_out, c0 + 1)),
            pack_bf16x2_f32(red8(smem_red_out, c0 + 2), red8(smem_red_out, c0 + 3)));
        *reinterpret_cast<uint2*>(core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim +
                                  v_col0) = packed_out;
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint2 packed = make_uint2(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y),
                                        pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
        st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0, packed);
    }
}

// 3-in-1 single-token decode GDN step: fuses `gdn_conv1d_silu` + `gdn_recurrence_{fp16,bf16}` +
// `rms_norm_gated` into ONE PDL kernel (eliminating 60 kernel launches/step across 30 GDN layers,
// 100% 0-ULP bit-exact). Uses per-key-head `qk_done[kh]` (last-of-8 updates Q/K conv_state
// race-free; V slice is disjoint across CTAs) and per-value-head `head_done[h]` (last-of-4 runs
// exact 1-warp `rms_norm_gated` reading L2-coherent `core_out`).
// Grid: num_v_heads * 4 (= 128), Block: 128.
template <bool kBf16>
__device__ __forceinline__ void gdn_fused_step_u16_impl(
    const __nv_bfloat16* raw_qkv, const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* conv_state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const __nv_bfloat16* x_mixed, const __nv_bfloat16* __restrict__ w_b,
    const __nv_bfloat16* __restrict__ w_a,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* z_in, const __nv_bfloat16* __restrict__ norm_w, uint16_t* state,
    __nv_bfloat16* core_out, __nv_bfloat16* __restrict__ normed_out, uint32_t* qk_done,
    uint32_t* head_done, int num_k_heads, int num_v_heads, float eps, int use_sigmoid) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int conv_dim = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_v[32];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];
    __shared__ float smem_ba[8];
    __shared__ int s_qk_last;
    __shared__ int s_head_last;

    // Preload read-only weights plus previous-step `state` (1 MiB/layer), `conv_state`,
    // and fused `in_proj_b`/`in_proj_a` dot products against `x_mixed` before `pdl_wait()`
    // so everything overlaps `in_proj_qkv`/`in_proj_z` with zero aux_stream fork/join.
    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    float fused_beta = 0.0f;
    float fused_decay = 0.0f;
    if (x_mixed != nullptr) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_mixed);
        const uint4* bv = reinterpret_cast<const uint4*>(w_b + static_cast<uint64_t>(h) * 2048);
        const uint4* av = reinterpret_cast<const uint4*>(w_a + static_cast<uint64_t>(h) * 2048);
        const uint4 x0 = xv[tid];
        const uint4 x1 = xv[tid + 128];
        const uint4 b0 = __ldg(bv + tid);
        const uint4 b1 = __ldg(bv + tid + 128);
        const uint4 a0 = __ldg(av + tid);
        const uint4 a1 = __ldg(av + tid + 128);
        auto dot8 = [](uint4 w, uint4 v) -> float {
            float acc = fmaf(bf16_lo(w.x), bf16_lo(v.x), 0.0f);
            acc = fmaf(bf16_hi(w.x), bf16_hi(v.x), acc);
            acc = fmaf(bf16_lo(w.y), bf16_lo(v.y), acc);
            acc = fmaf(bf16_hi(w.y), bf16_hi(v.y), acc);
            acc = fmaf(bf16_lo(w.z), bf16_lo(v.z), acc);
            acc = fmaf(bf16_hi(w.z), bf16_hi(v.z), acc);
            acc = fmaf(bf16_lo(w.w), bf16_lo(v.w), acc);
            acc = fmaf(bf16_hi(w.w), bf16_hi(v.w), acc);
            return acc;
        };
        const float bs = warp_sum(dot8(b0, x0) + dot8(b1, x1));
        const float as = warp_sum(dot8(a0, x0) + dot8(a1, x1));
        if (lane == 0) {
            smem_ba[warp] = bs;
            smem_ba[4 + warp] = as;
        }
        __syncthreads();
        const float b_f = bf16_to_f32(
            f32_to_bf16((smem_ba[0] + smem_ba[1]) + (smem_ba[2] + smem_ba[3])));
        const float a_f = bf16_to_f32(
            f32_to_bf16((smem_ba[4] + smem_ba[5]) + (smem_ba[6] + smem_ba[7])));
        fused_beta = sigmoidf_fast(b_f);
        fused_decay = expf(neg_a * softplusf(a_f + dt_b));
    }
    const int c_q = kh * kHeadDim + tid;
    const int c_k = key_dim + kh * kHeadDim + tid;
    const int c_v = 2 * key_dim + h * kHeadDim + v_tile * 32 + tid;
    const uint2 cw_q = reinterpret_cast<const uint2*>(conv_w)[c_q];
    const uint2 cw_k = reinterpret_cast<const uint2*>(conv_w)[c_k];
    const uint2 cw_v =
        (tid < 32) ? reinterpret_cast<const uint2*>(conv_w)[c_v] : make_uint2(0u, 0u);
    const uint2 norm_wv =
        (warp == 0) ? reinterpret_cast<const uint2*>(norm_w)[lane] : make_uint2(0u, 0u);

    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
    }
    const uint64_t cstride = static_cast<uint64_t>(conv_dim);
    const __nv_bfloat16 qs0 = conv_state[0 * cstride + c_q];
    const __nv_bfloat16 qs1 = conv_state[1 * cstride + c_q];
    const __nv_bfloat16 qs2 = conv_state[2 * cstride + c_q];
    const __nv_bfloat16 ks0 = conv_state[0 * cstride + c_k];
    const __nv_bfloat16 ks1 = conv_state[1 * cstride + c_k];
    const __nv_bfloat16 ks2 = conv_state[2 * cstride + c_k];
    const __nv_bfloat16 vs0 = (tid < 32) ? conv_state[0 * cstride + c_v] : f32_to_bf16(0.0f);
    const __nv_bfloat16 vs1 = (tid < 32) ? conv_state[1 * cstride + c_v] : f32_to_bf16(0.0f);
    const __nv_bfloat16 vs2 = (tid < 32) ? conv_state[2 * cstride + c_v] : f32_to_bf16(0.0f);
    asm volatile(""
                 :
                 : "f"(s_reg[0].x), "f"(s_reg[4].x), "f"(s_reg[8].x), "f"(s_reg[12].x),
                   "h"(__bfloat16_as_ushort(qs0)), "h"(__bfloat16_as_ushort(ks0)),
                   "f"(fused_beta), "f"(fused_decay));

    pdl_wait();

    const __nv_bfloat16 qx = raw_qkv[c_q];
    const float q_acc = fmaf(bf16_lo(cw_q.x), bf16_to_f32(qs0),
                             fmaf(bf16_hi(cw_q.x), bf16_to_f32(qs1),
                                  fmaf(bf16_lo(cw_q.y), bf16_to_f32(qs2),
                                       bf16_hi(cw_q.y) * bf16_to_f32(qx))));
    const float q_raw = bf16_to_f32(f32_to_bf16(siluf(q_acc)));

    const __nv_bfloat16 kx = raw_qkv[c_k];
    const float k_acc = fmaf(bf16_lo(cw_k.x), bf16_to_f32(ks0),
                             fmaf(bf16_hi(cw_k.x), bf16_to_f32(ks1),
                                  fmaf(bf16_lo(cw_k.y), bf16_to_f32(ks2),
                                       bf16_hi(cw_k.y) * bf16_to_f32(kx))));
    const float k_raw = bf16_to_f32(f32_to_bf16(siluf(k_acc)));

    if (tid < 32) {
        const __nv_bfloat16 vx = raw_qkv[c_v];
        const float v_acc = fmaf(bf16_lo(cw_v.x), bf16_to_f32(vs0),
                                 fmaf(bf16_hi(cw_v.x), bf16_to_f32(vs1),
                                      fmaf(bf16_lo(cw_v.y), bf16_to_f32(vs2),
                                           bf16_hi(cw_v.y) * bf16_to_f32(vx))));
        smem_v[tid] = bf16_to_f32(f32_to_bf16(siluf(v_acc)));
        // V slice is disjoint across all CTAs -> safe immediate in-place update.
        conv_state[0 * cstride + c_v] = vs1;
        conv_state[1 * cstride + c_v] = vs2;
        conv_state[2 * cstride + c_v] = vx;
    }

    constexpr float kQScale = 0.08838834764831845f;
    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        smem_qnorm[warp] = q_sq;
        smem_knorm[warp] = k_sq;
    }
    __syncthreads();

    // All 128 threads of this CTA have read `conv_state[c_q/c_k]`; last CTA for `kh` updates it.
    if (tid == 0) {
        const uint32_t target = static_cast<uint32_t>(kv_ratio * 4);
        const uint32_t done = atomicAdd(qk_done + kh, 1u) + 1u;
        if (done == target) {
            atomicExch(qk_done + kh, 0u);
            s_qk_last = 1;
        } else {
            s_qk_last = 0;
        }
    }
    const float q_inv =
        rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
    const float k_inv =
        rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
    smem_q[tid] = q_raw * q_inv;
    smem_k[tid] = k_raw * k_inv;
    __syncthreads();

    if (s_qk_last) {
        conv_state[0 * cstride + c_q] = qs1;
        conv_state[1 * cstride + c_q] = qs2;
        conv_state[2 * cstride + c_q] = qx;
        conv_state[0 * cstride + c_k] = ks1;
        conv_state[1 * cstride + c_k] = ks2;
        conv_state[2 * cstride + c_k] = kx;
    }

    const float beta =
        (x_mixed != nullptr) ? fused_beta : sigmoidf_fast(bf16_to_f32(b_in[h]));
    const float decay = (x_mixed != nullptr)
                            ? fused_decay
                            : expf(neg_a * softplusf(bf16_to_f32(a_in[h]) + dt_b));
    const float v_val0 = smem_v[vc2 * 2];
    const float v_val1 = smem_v[vc2 * 2 + 1];

    float kv_part0 = 0.0f;
    float kv_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        s_reg[j].x *= decay;
        s_reg[j].y *= decay;
        kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
        kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
    }
    smem_red[kg][vc2 * 2] = kv_part0;
    smem_red[kg][vc2 * 2 + 1] = kv_part1;
    __syncthreads();
    const float kv_mem0 =
        ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
         (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
        ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
         (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
    const float kv_mem1 =
        ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
         (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
        ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
         (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
    const float delta0 = (v_val0 - kv_mem0) * beta;
    const float delta1 = (v_val1 - kv_mem1) * beta;

    float out_part0 = 0.0f;
    float out_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        const float qj = smem_q[k_base + j];
        s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
        s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
        out_part0 = fmaf(s_reg[j].x, qj, out_part0);
        out_part1 = fmaf(s_reg[j].y, qj, out_part1);
    }
    smem_red_out[kg][vc2 * 2] = out_part0;
    smem_red_out[kg][vc2 * 2 + 1] = out_part1;
    __syncthreads();
    if (kg == 0) {
        const float out_val0 =
            ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
             (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
            ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
             (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
        const float out_val1 =
            ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
             (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
            ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
             (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
        __nv_bfloat16* dst = core_out + h * kHeadDim + v_col0;
        dst[0] = f32_to_bf16(out_val0);
        dst[1] = f32_to_bf16(out_val1);
    }

    // Fence ONLY the 256 B `core_out` slice in L2 before `atomicAdd(head_done)` so the last CTA
    // starts `rms_norm_gated` immediately while the 1 MiB DRAM `s_head` writebacks stream out.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(head_done + h, 1u) + 1u;
        if (done == 4u) {
            atomicExch(head_done + h, 0u);
            s_head_last = 1;
        } else {
            s_head_last = 0;
        }
    }
    __syncthreads();

    pdl_trigger();
    if (s_head_last && warp == 0) {
        const uint64_t head_base = static_cast<uint64_t>(h) * kHeadDim;
        const uint2* x_ptr = reinterpret_cast<const uint2*>(core_out + head_base) + lane;
        uint2 xv;
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                     : "=r"(xv.x), "=r"(xv.y)
                     : "l"(x_ptr));
        const uint2 gv = reinterpret_cast<const uint2*>(z_in + head_base)[lane];

        const float x0 = bf16_lo(xv.x), x1 = bf16_hi(xv.x);
        const float x2 = bf16_lo(xv.y), x3 = bf16_hi(xv.y);
        const float sum_sq = warp_sum(fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0))));
        const float inv_rms = rsqrtf(sum_sq / 128.0f + eps);

        auto norm_elem = [&](float xi, float wi, float gi) -> __nv_bfloat16 {
            const float n = bf16_to_f32(f32_to_bf16(xi * inv_rms));
            const float sc = bf16_to_f32(f32_to_bf16(wi * n));
            const float act = use_sigmoid ? sigmoidf_fast(gi) : siluf(gi);
            return f32_to_bf16(sc * act);
        };
        const __nv_bfloat16 o0 = norm_elem(x0, bf16_lo(norm_wv.x), bf16_lo(gv.x));
        const __nv_bfloat16 o1 = norm_elem(x1, bf16_hi(norm_wv.x), bf16_hi(gv.x));
        const __nv_bfloat16 o2 = norm_elem(x2, bf16_lo(norm_wv.y), bf16_lo(gv.y));
        const __nv_bfloat16 o3 = norm_elem(x3, bf16_hi(norm_wv.y), bf16_hi(gv.y));

        uint2 out_v;
        out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(o0)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o1)) << 16);
        out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(o2)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o3)) << 16);
        reinterpret_cast<uint2*>(normed_out + head_base)[lane] = out_v;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                         pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
    }
}

}  // namespace

extern "C" __global__ void qwen4_gdn_recurrence_fp16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint16_t* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    gdn_recurrence_u16_impl<false>(conv_qkv, b_in, a_in, a_log, dt_bias, state, core_out, rows,
                                   num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_bf16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint16_t* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    gdn_recurrence_u16_impl<true>(conv_qkv, b_in, a_in, a_log, dt_bias, state, core_out, rows,
                                  num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_fp16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint16_t* state_in,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, const int32_t* branch_parent_ptr, int rows,
    int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_u16_impl<false>(conv_qkv, b_in, a_in, a_log, dt_bias, state_in,
                                                 rec_k, rec_v, rec_db, core_out, branch_parent_ptr,
                                                 rows, num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_bf16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint16_t* state_in,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, const int32_t* branch_parent_ptr, int rows,
    int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_u16_impl<true>(conv_qkv, b_in, a_in, a_log, dt_bias, state_in,
                                                rec_k, rec_v, rec_db, core_out, branch_parent_ptr,
                                                rows, num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_commit_replay_batch_fp16(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    gdn_commit_replay_batch_u16_impl<false>(layer_ptrs, num_layers, slot, conv_elems, keep,
                                            leaf_row, num_k_heads, num_v_heads, slot_ptr);
}

extern "C" __global__ void qwen4_gdn_commit_replay_batch_bf16(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    gdn_commit_replay_batch_u16_impl<true>(layer_ptrs, num_layers, slot, conv_elems, keep, leaf_row,
                                           num_k_heads, num_v_heads, slot_ptr);
}

extern "C" __global__ void qwen4_gdn_recurrence_batch_fp16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ core_out, int batch, int num_k_heads, int num_v_heads) {
    gdn_recurrence_batch_u16_impl<false>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs, slot_ids,
                                         core_out, batch, num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_batch_bf16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ core_out, int batch, int num_k_heads, int num_v_heads) {
    gdn_recurrence_batch_u16_impl<true>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs, slot_ids,
                                        core_out, batch, num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_fused_step_fp16(
    const __nv_bfloat16* raw_qkv, const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* conv_state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const __nv_bfloat16* x_mixed, const __nv_bfloat16* __restrict__ w_b,
    const __nv_bfloat16* __restrict__ w_a,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* z_in, const __nv_bfloat16* __restrict__ norm_w, uint16_t* state,
    __nv_bfloat16* core_out, __nv_bfloat16* __restrict__ normed_out, uint32_t* qk_done,
    uint32_t* head_done, int num_k_heads, int num_v_heads, float eps, int use_sigmoid) {
    gdn_fused_step_u16_impl<false>(raw_qkv, conv_w, conv_state, b_in, a_in, x_mixed, w_b, w_a,
                                   a_log, dt_bias, z_in, norm_w, state, core_out, normed_out,
                                   qk_done, head_done, num_k_heads, num_v_heads, eps, use_sigmoid);
}

extern "C" __global__ void qwen4_gdn_fused_step_bf16(
    const __nv_bfloat16* raw_qkv, const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* conv_state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const __nv_bfloat16* x_mixed, const __nv_bfloat16* __restrict__ w_b,
    const __nv_bfloat16* __restrict__ w_a,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* z_in, const __nv_bfloat16* __restrict__ norm_w, uint16_t* state,
    __nv_bfloat16* core_out, __nv_bfloat16* __restrict__ normed_out, uint32_t* qk_done,
    uint32_t* head_done, int num_k_heads, int num_v_heads, float eps, int use_sigmoid) {
    gdn_fused_step_u16_impl<true>(raw_qkv, conv_w, conv_state, b_in, a_in, x_mixed, w_b, w_a,
                                  a_log, dt_bias, z_in, norm_w, state, core_out, normed_out,
                                  qk_done, head_done, num_k_heads, num_v_heads, eps, use_sigmoid);
}

// ---------------------------------------------------------------------------
// Dynamic per-v-column E4M3 FP8 GDN state kernels (`16,896 B/head` = `15.47 MiB/stream`,
// ~2x lower DRAM traffic and VRAM than FP16 state; all 6 kernels use identical per-v-column
// dynamic scaling so prefill, B=1 fused step, verify/commit, and B=2..128 batch match bit-for-bit).
// ---------------------------------------------------------------------------

extern "C" __global__ void qwen4_gdn_recurrence_fp8(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint8_t* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    uint8_t* s_head = state + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
    float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
    const float sc0_in = s_scales[v_col0];
    const float sc1_in = s_scales[v_col0 + 1];
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = unpack_e4m3x2_scaled(
            ld_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0), sc0_in, sc1_in);
    }

    auto red8_max = [](const float (&arr)[8][32], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    constexpr float kQScale = 0.08838834764831845f;
    float final_sc0 = sc0_in;
    float final_sc1 = sc1_in;
    float final_inv0 = (sc0_in > 0.0f) ? (1.0f / sc0_in) : 0.0f;
    float final_inv1 = (sc1_in > 0.0f) ? (1.0f / sc1_in) : 0.0f;

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        smem_q[tid] = q_raw * q_inv;
        smem_k[tid] = k_raw * k_inv;
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;
        const float v_val0 = bf16_to_f32(v_ptr[0]);
        const float v_val1 = bf16_to_f32(v_ptr[1]);

        float kv_part0 = 0.0f;
        float kv_part1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
            kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
        }
        smem_red[kg][vc2 * 2] = kv_part0;
        smem_red[kg][vc2 * 2 + 1] = kv_part1;
        __syncthreads();
        const float kv_mem0 =
            ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
             (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
            ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
             (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
        const float kv_mem1 =
            ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
             (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
            ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
             (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
        const float delta0 = (v_val0 - kv_mem0) * beta;
        const float delta1 = (v_val1 - kv_mem1) * beta;

        float out_part0 = 0.0f;
        float out_part1 = 0.0f;
        float amax0 = 0.0f;
        float amax1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            const float qj = smem_q[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            out_part0 = fmaf(s_reg[j].x, qj, out_part0);
            out_part1 = fmaf(s_reg[j].y, qj, out_part1);
            amax0 = fmaxf(amax0, fabsf(s_reg[j].x));
            amax1 = fmaxf(amax1, fabsf(s_reg[j].y));
        }
        smem_red_out[kg][vc2 * 2] = out_part0;
        smem_red_out[kg][vc2 * 2 + 1] = out_part1;
        __syncthreads();
        smem_red[kg][vc2 * 2] = amax0;
        smem_red[kg][vc2 * 2 + 1] = amax1;
        if (kg == 0) {
            const float out_val0 =
                ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
                 (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
                ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
                 (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
            const float out_val1 =
                ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
                 (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
                ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
                 (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
            __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
            dst[0] = f32_to_bf16(out_val0);
            dst[1] = f32_to_bf16(out_val1);
        }
        __syncthreads();
        const float col_max0 = red8_max(smem_red, vc2 * 2);
        const float col_max1 = red8_max(smem_red, vc2 * 2 + 1);
        final_sc0 = gdn_fp8_col_scale(col_max0);
        final_sc1 = gdn_fp8_col_scale(col_max1);
        final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;
        final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;
        if (r + 1 < rows) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] = unpack_e4m3x2_scaled(
                    pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1), final_sc0,
                    final_sc1);
            }
            __syncthreads();
        }
    }

    if (kg == 0) {
        s_scales[v_col0] = final_sc0;
        s_scales[v_col0 + 1] = final_sc1;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0,
                         pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1));
    }
}

extern "C" __global__ void qwen4_gdn_commit_replay_batch_fp8(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    pdl_trigger();
    if (slot_ptr != nullptr) {
        slot = slot_ptr[0];
        keep = slot + 1;
    }
    constexpr int kHeadDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;
    const int h = b >> 2;
    const int v_tile = b & 3;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];

    auto red8_max = [](const float (&arr)[8][32], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    for (int layer = static_cast<int>(blockIdx.y); layer < num_layers;
         layer += static_cast<int>(gridDim.y)) {
        const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
        const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
        const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
        const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
        uint8_t* __restrict__ state = reinterpret_cast<uint8_t*>(lp[3]);
        const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
        __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);

        if (conv_hist != nullptr && conv_dst != nullptr) {
            const __nv_bfloat16* conv_src =
                conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;
            const int vec8 = conv_elems >> 3;
            const int gtid = b * 128 + tid;
            const int stride = static_cast<int>(gridDim.x) * 128;
            const uint4* cs = reinterpret_cast<const uint4*>(conv_src);
            uint4* cd = reinterpret_cast<uint4*>(conv_dst);
            for (int i = gtid; i < vec8; i += stride) {
                cd[i] = cs[i];
            }
        }

        if (h >= num_v_heads) continue;

        uint8_t* s_head = state + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        float final_sc0 = s_scales[v_col0];
        float final_sc1 = s_scales[v_col0 + 1];
        float final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;
        float final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;
        float2 s_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = unpack_e4m3x2_scaled(
                ld_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0), final_sc0, final_sc1);
        }

        for (int r = 0; r < keep; ++r) {
            const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;
            smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];
            const float* rv =
                rec_v + (static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col0;
            const float v_val0 = rv[0];
            const float v_val1 = rv[1];
            const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;
            const float decay = rec_db[db_off];
            const float beta = rec_db[db_off + 1];
            __syncthreads();

            float kv_part0 = 0.0f;
            float kv_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x *= decay;
                s_reg[j].y *= decay;
                kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
                kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
            }
            smem_red[kg][vc2 * 2] = kv_part0;
            smem_red[kg][vc2 * 2 + 1] = kv_part1;
            __syncthreads();
            const float kv_mem0 =
                ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
                 (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
                ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
                 (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
            const float kv_mem1 =
                ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
                 (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
                ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
                 (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;
            float amax0 = 0.0f;
            float amax1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
                s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
                amax0 = fmaxf(amax0, fabsf(s_reg[j].x));
                amax1 = fmaxf(amax1, fabsf(s_reg[j].y));
            }
            __syncthreads();
            smem_red[kg][vc2 * 2] = amax0;
            smem_red[kg][vc2 * 2 + 1] = amax1;
            __syncthreads();
            const float col_max0 = red8_max(smem_red, vc2 * 2);
            const float col_max1 = red8_max(smem_red, vc2 * 2 + 1);
            final_sc0 = gdn_fp8_col_scale(col_max0);
            final_sc1 = gdn_fp8_col_scale(col_max1);
            final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;
            final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;
            if (r + 1 < keep) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_reg[j] = unpack_e4m3x2_scaled(
                        pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1),
                        final_sc0, final_sc1);
                }
                __syncthreads();
            }
        }

        if (kg == 0) {
            s_scales[v_col0] = final_sc0;
            s_scales[v_col0 + 1] = final_sc1;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0,
                             pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1));
        }
        if (layer + static_cast<int>(gridDim.y) < num_layers) {
            __syncthreads();
        }
    }
}

// Batched decode (`B = 2..128`) GDN recurrence with dynamic per-v-column E4M3 FP8 state
// (`uint32_t` `.cs` loads/stores = 2x less DRAM traffic than FP16 state).
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 uint32 quads = 64 v-cols/CTA).

// ---------------------------------------------------------------------------
// Batched speculative verification & multi-slot commit kernels (`B` streams x `w` rows).
// ---------------------------------------------------------------------------

// Read-only batched verify PLE gather (FP8): `B` streams x `w` sequential tokens per stream.
// Grid: (batch * w, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_fp8_batch_verify(
    const uint8_t* __restrict__ ple_table, float ple_weight_scale,
    const uint32_t* __restrict__ token_ids, const uint64_t* __restrict__ hist_ptrs,
    const int32_t* __restrict__ slot_ids, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_vocab_sizes, const int64_t* __restrict__ head_offsets,
    __nv_bfloat16* __restrict__ out, int batch, int w, int heads_per_ngram, int ple_head_dim,
    int64_t eos_id) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= batch * w || h >= ngram_heads || d >= ple_head_dim) return;

    const int b = r / w;
    const int j = r - b * w;
    const int base = b * w;
    const int64_t* token_hist = reinterpret_cast<const int64_t*>(hist_ptrs[slot_ids[b]]);
    const int64_t t0 = static_cast<int64_t>(token_ids[base + j]);
    const int64_t t1 = (j == 0) ? token_hist[1] : static_cast<int64_t>(token_ids[base + j - 1]);
    const int64_t t2 = (t1 == eos_id)
                           ? eos_id
                           : ((j == 0) ? token_hist[0]
                                       : ((j == 1) ? token_hist[1]
                                                   : static_cast<int64_t>(token_ids[base + j - 2])));

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= heads_per_ngram) mixed ^= (t2 * multipliers[2]);
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    const uint8_t fp8_byte = ple_table[row_id * ple_head_dim + d];
    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        f32_to_bf16(e4m3_to_f32(fp8_byte) * ple_weight_scale);
}

// Read-only batched verify PLE gather (BF16): `B` streams x `w` sequential tokens per stream.
// Grid: (batch * w, ngram_heads), Block: 128 (= ple_head_dim).
extern "C" __global__ void qwen4_ple_gather_bf16_batch_verify(
    const __nv_bfloat16* __restrict__ ple_table, const uint32_t* __restrict__ token_ids,
    const uint64_t* __restrict__ hist_ptrs, const int32_t* __restrict__ slot_ids,
    const int64_t* __restrict__ multipliers, const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets, __nv_bfloat16* __restrict__ out, int batch, int w,
    int heads_per_ngram, int ple_head_dim, int64_t eos_id) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int ngram_heads = 2 * heads_per_ngram;
    if (r >= batch * w || h >= ngram_heads || d >= ple_head_dim) return;

    const int b = r / w;
    const int j = r - b * w;
    const int base = b * w;
    const int64_t* token_hist = reinterpret_cast<const int64_t*>(hist_ptrs[slot_ids[b]]);
    const int64_t t0 = static_cast<int64_t>(token_ids[base + j]);
    const int64_t t1 = (j == 0) ? token_hist[1] : static_cast<int64_t>(token_ids[base + j - 1]);
    const int64_t t2 = (t1 == eos_id)
                           ? eos_id
                           : ((j == 0) ? token_hist[0]
                                       : ((j == 1) ? token_hist[1]
                                                   : static_cast<int64_t>(token_ids[base + j - 2])));

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= heads_per_ngram) mixed ^= (t2 * multipliers[2]);
    const int64_t mod = head_vocab_sizes[h];
    int64_t rem = mixed % mod;
    if (rem < 0) rem += mod;
    const uint64_t row_id = static_cast<uint64_t>(rem + head_offsets[h]);

    out[static_cast<uint64_t>(r) * (ngram_heads * ple_head_dim) + h * ple_head_dim + d] =
        ple_table[row_id * ple_head_dim + d];
}

// Read-only batched verify PLE dilated causal conv1d + SiLU + residual add (`B` streams x `w` rows).
// Also saves `x_normed` into `x_hist` so post-verify commit can advance `conv_state` by `keep[b]`.
// Grid: (batch, ceil(channels / 256)), Block: 256.
extern "C" __global__ void qwen4_ple_dilated_conv_add_batch_verify(
    __nv_bfloat16* __restrict__ hidden_states, const __nv_bfloat16* __restrict__ gated_value,
    const __nv_bfloat16* __restrict__ x_normed, const __nv_bfloat16* __restrict__ weight,
    const uint64_t* __restrict__ conv_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ x_hist, int batch, int w, int channels) {
    const int b = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (b >= batch || c >= channels) return;

    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);

    const __nv_bfloat16* conv_state = reinterpret_cast<const __nv_bfloat16*>(conv_ptrs[slot_ids[b]]);
    float s[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        s[i] = bf16_to_f32(conv_state[static_cast<uint64_t>(i) * channels + c]);
    }
    for (int j = 0; j < w; ++j) {
        const uint64_t off = static_cast<uint64_t>(b * w + j) * channels + c;
        const __nv_bfloat16 x_bf = x_normed[off];
        x_hist[off] = x_bf;
        const float x_cur = bf16_to_f32(x_bf);
        const float acc = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x_cur)));
        const float conv_out = siluf(acc);
        const float h_in = bf16_to_f32(hidden_states[off]);
        const float gv = bf16_to_f32(gated_value[off]);
        hidden_states[off] = f32_to_bf16(h_in + gv + conv_out);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = s[i + 1];
        }
        s[8] = x_cur;
    }
}

// Post-verify commit for PLE `conv_state` and `token_hist` with per-stream `keep_per_stream[b]`.
// Grid: (batch, ceil(channels / 256)), Block: 256.
extern "C" __global__ void qwen4_ple_commit_batch(
    const __nv_bfloat16* __restrict__ x_hist, const uint32_t* __restrict__ token_ids,
    const uint64_t* __restrict__ conv_ptrs, const uint64_t* __restrict__ hist_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ keep_per_stream, int batch,
    int w, int channels) {
    const int b = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (b >= batch || c >= channels) return;

    const int slot = slot_ids[b];
    const int keep = keep_per_stream[b];
    if (c == 0) {
        int64_t* token_hist = reinterpret_cast<int64_t*>(hist_ptrs[slot]);
        int64_t h0 = token_hist[0];
        int64_t h1 = token_hist[1];
        for (int j = 0; j < keep; ++j) {
            h0 = h1;
            h1 = static_cast<int64_t>(token_ids[b * w + j]);
        }
        token_hist[0] = h0;
        token_hist[1] = h1;
    }

    __nv_bfloat16* conv_state = reinterpret_cast<__nv_bfloat16*>(conv_ptrs[slot]);
    const int keep_old = max(0, 9 - keep);
    for (int i = 0; i < keep_old; ++i) {
        conv_state[static_cast<uint64_t>(i) * channels + c] =
            conv_state[static_cast<uint64_t>(i + keep) * channels + c];
    }
    const int hist_start = max(0, keep - 9);
    for (int i = keep_old; i < 9; ++i) {
        const int j = hist_start + (i - keep_old);
        conv_state[static_cast<uint64_t>(i) * channels + c] =
            x_hist[static_cast<uint64_t>(b * w + j) * channels + c];
    }
}

// Read-only batched verify GDN conv1d + SiLU (`B` streams x `w` sequential rows per stream).
// Saves raw `x` into `raw_qkv_hist` so post-verify commit can advance `conv_state` by `keep[b]`.
// Grid: (ceil(channels / 1024), batch), Block: 128 when channels % 8 == 0.
extern "C" __global__ void qwen4_gdn_conv1d_silu_batch_verify(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
    const uint64_t* __restrict__ conv_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ raw_qkv_hist, __nv_bfloat16* __restrict__ out, int batch, int w,
    int channels) {
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if ((channels & 7) == 0) {
        const int vec8_total = channels >> 3;
        const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        if (b >= batch || c8 >= vec8_total) return;

        const uint4* w4 = reinterpret_cast<const uint4*>(weight) + c8 * 4;
        const uint4 wv0 = __ldg(w4 + 0);
        const uint4 wv1 = __ldg(w4 + 1);
        const uint4 wv2 = __ldg(w4 + 2);
        const uint4 wv3 = __ldg(w4 + 3);
        asm volatile("" : : "r"(wv0.x), "r"(wv1.x), "r"(wv2.x), "r"(wv3.x));

        pdl_wait();
        pdl_trigger();

        const uint4* conv_u4 = reinterpret_cast<const uint4*>(conv_ptrs[slot_ids[b]]);
        const uint64_t row_u4 = static_cast<uint64_t>(vec8_total);
        uint4 s0_v = conv_u4[0 * row_u4 + c8];
        uint4 s1_v = conv_u4[1 * row_u4 + c8];
        uint4 s2_v = conv_u4[2 * row_u4 + c8];

        auto conv_pair = [](uint32_t s0p, uint32_t s1p, uint32_t s2p, uint32_t xp,
                            uint4 wp) -> uint32_t {
            const float a0 = fmaf(
                bf16_lo(wp.x), bf16_lo(s0p),
                fmaf(bf16_hi(wp.x), bf16_lo(s1p),
                     fmaf(bf16_lo(wp.y), bf16_lo(s2p), bf16_hi(wp.y) * bf16_lo(xp))));
            const float a1 = fmaf(
                bf16_lo(wp.z), bf16_hi(s0p),
                fmaf(bf16_hi(wp.z), bf16_hi(s1p),
                     fmaf(bf16_lo(wp.w), bf16_hi(s2p), bf16_hi(wp.w) * bf16_hi(xp))));
            return pack_bf16x2_f32(siluf(a0), siluf(a1));
        };

        for (int j = 0; j < w; ++j) {
            const uint64_t row_off = static_cast<uint64_t>(b * w + j) * channels;
            const uint4 x_v = reinterpret_cast<const uint4*>(x + row_off)[c8];
            reinterpret_cast<uint4*>(raw_qkv_hist + row_off)[c8] = x_v;
            uint4 out_v;
            out_v.x = conv_pair(s0_v.x, s1_v.x, s2_v.x, x_v.x, wv0);
            out_v.y = conv_pair(s0_v.y, s1_v.y, s2_v.y, x_v.y, wv1);
            out_v.z = conv_pair(s0_v.z, s1_v.z, s2_v.z, x_v.z, wv2);
            out_v.w = conv_pair(s0_v.w, s1_v.w, s2_v.w, x_v.w, wv3);
            reinterpret_cast<uint4*>(out + row_off)[c8] = out_v;
            s0_v = s1_v;
            s1_v = s2_v;
            s2_v = x_v;
        }
        return;
    }

    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    if (b >= batch || c >= channels) return;
    const float w0 = bf16_to_f32(weight[c * 4 + 0]);
    const float w1 = bf16_to_f32(weight[c * 4 + 1]);
    const float w2 = bf16_to_f32(weight[c * 4 + 2]);
    const float w3 = bf16_to_f32(weight[c * 4 + 3]);
    pdl_wait();
    pdl_trigger();

    const __nv_bfloat16* conv_state = reinterpret_cast<const __nv_bfloat16*>(conv_ptrs[slot_ids[b]]);
    float s0 = bf16_to_f32(conv_state[0 * static_cast<uint64_t>(channels) + c]);
    float s1 = bf16_to_f32(conv_state[1 * static_cast<uint64_t>(channels) + c]);
    float s2 = bf16_to_f32(conv_state[2 * static_cast<uint64_t>(channels) + c]);
    for (int j = 0; j < w; ++j) {
        const uint64_t off = static_cast<uint64_t>(b * w + j) * channels + c;
        const __nv_bfloat16 x_bf = x[off];
        raw_qkv_hist[off] = x_bf;
        const float xv = bf16_to_f32(x_bf);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * xv)));
        out[off] = f32_to_bf16(siluf(acc));
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
}

namespace {

// Read-only batched verify GDN recurrence for `B` streams x `w` sequential rows per stream.
// `kStateFmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 threads = 64 v-cols/CTA, 4 v-cols/thread).
template <int kStateFmt>
__device__ __forceinline__ void gdn_recurrence_verify_record_batch_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int v_tile = static_cast<int>(blockIdx.x) & 1;
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch || h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];
    __shared__ float smem_red_out[8][64];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    const uint64_t s_ptr_raw = state_ptrs[slot_ids[b]];
    float4 s_reg[16];
    if constexpr (kStateFmt == 0) {
        const float* s_head =
            reinterpret_cast<const float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
    } else if constexpr (kStateFmt == 3) {
        const uint8_t* s_head =
            reinterpret_cast<const uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        const float* s_scales = reinterpret_cast<const float*>(s_head + kHeadDim * kHeadDim);
        const float4 sc_in = *reinterpret_cast<const float4*>(s_scales + v_col0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = unpack_e4m3x4_scaled(
                ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_in);
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        const uint16_t* s_head = reinterpret_cast<const uint16_t*>(s_ptr_raw) +
                                 static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
            const float2 p0 = unpack_state2<kBf16>(raw.x);
            const float2 p1 = unpack_state2<kBf16>(raw.y);
            s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
        }
    }

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    auto red8_max = [&](float (&arr)[8][64], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    constexpr float kQScale = 0.08838834764831845f;
    const int c0 = vc4 * 4;

    for (int step = 0; step < w; ++step) {
        const int r = b * w + step;
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        const float qn = q_raw * q_inv;
        const float kn = k_raw * k_inv;
        smem_q[tid] = qn;
        smem_k[tid] = kn;
        if (v_tile == 0 && (h % kv_ratio) == 0) {
            rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid] = kn;
        }
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        if (v_tile == 0 && tid == 0) {
            const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
            rec_db[db_off] = decay;
            rec_db[db_off + 1] = beta;
        }
        const uint2 v_raw =
            *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);
        const float v0 = bf16_lo(v_raw.x);
        const float v1 = bf16_hi(v_raw.x);
        const float v2 = bf16_lo(v_raw.y);
        const float v3 = bf16_hi(v_raw.y);
        if (kg == 0) {
            float* rv = rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0;
            *reinterpret_cast<float4*>(rv) = make_float4(v0, v1, v2, v3);
        }

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            s_reg[j].z *= decay;
            s_reg[j].w *= decay;
            kv0 = fmaf(s_reg[j].x, kj, kv0);
            kv1 = fmaf(s_reg[j].y, kj, kv1);
            kv2 = fmaf(s_reg[j].z, kj, kv2);
            kv3 = fmaf(s_reg[j].w, kj, kv3);
        }
        smem_red[kg][c0 + 0] = kv0;
        smem_red[kg][c0 + 1] = kv1;
        smem_red[kg][c0 + 2] = kv2;
        smem_red[kg][c0 + 3] = kv3;
        __syncthreads();

        const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;
        const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;
        const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;
        const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            const float qj = smem_q[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
            s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
            o0 = fmaf(s_reg[j].x, qj, o0);
            o1 = fmaf(s_reg[j].y, qj, o1);
            o2 = fmaf(s_reg[j].z, qj, o2);
            o3 = fmaf(s_reg[j].w, qj, o3);
            if constexpr (kStateFmt == 3) {
                am0 = fmaxf(am0, fabsf(s_reg[j].x));
                am1 = fmaxf(am1, fabsf(s_reg[j].y));
                am2 = fmaxf(am2, fabsf(s_reg[j].z));
                am3 = fmaxf(am3, fabsf(s_reg[j].w));
            }
        }
        smem_red_out[kg][c0 + 0] = o0;
        smem_red_out[kg][c0 + 1] = o1;
        smem_red_out[kg][c0 + 2] = o2;
        smem_red_out[kg][c0 + 3] = o3;
        __syncthreads();
        if (kg == 0) {
            const float out0 = red8(smem_red_out, c0 + 0);
            const float out1 = red8(smem_red_out, c0 + 1);
            const float out2 = red8(smem_red_out, c0 + 2);
            const float out3 = red8(smem_red_out, c0 + 3);
            __nv_bfloat16* dst =
                core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
            *reinterpret_cast<uint2*>(dst) =
                make_uint2(pack_bf16x2_f32(out0, out1), pack_bf16x2_f32(out2, out3));
        }

        if (step + 1 < w) {
            if constexpr (kStateFmt == 1 || kStateFmt == 2) {
                constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 p0 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                    const float2 p1 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
                    s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
                }
                __syncthreads();
            } else if constexpr (kStateFmt == 3) {
                smem_red[kg][c0 + 0] = am0;
                smem_red[kg][c0 + 1] = am1;
                smem_red[kg][c0 + 2] = am2;
                smem_red[kg][c0 + 3] = am3;
                __syncthreads();
                const float m0 = red8_max(smem_red, c0 + 0);
                const float m1 = red8_max(smem_red, c0 + 1);
                const float m2 = red8_max(smem_red, c0 + 2);
                const float m3 = red8_max(smem_red, c0 + 3);
                const float4 sc =
                    make_float4(gdn_fp8_col_scale(m0), gdn_fp8_col_scale(m1),
                                gdn_fp8_col_scale(m2), gdn_fp8_col_scale(m3));
                const float inv0 = (sc.x > 0.0f) ? (1.0f / sc.x) : 0.0f;
                const float inv1 = (sc.y > 0.0f) ? (1.0f / sc.y) : 0.0f;
                const float inv2 = (sc.z > 0.0f) ? (1.0f / sc.z) : 0.0f;
                const float inv3 = (sc.w > 0.0f) ? (1.0f / sc.w) : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t pk = pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1,
                                                        s_reg[j].z * inv2, s_reg[j].w * inv3);
                    s_reg[j] = unpack_e4m3x4_scaled(pk, sc);
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }
}

// Single-launch post-verify GDN commit across all GDN layers and all `B` streams with
// heterogeneous `keep_per_stream[b]` (`1..=w`). Updates both `conv_state` (from `raw_qkv_hist`)
// and recurrent `state` (replaying `rec_k/rec_v/rec_db`).
// `layer_ptrs`: `num_gdn_layers * 6` u64s: `[rec_k, rec_v, rec_db, state_ptrs_arr, raw_qkv_hist, conv_ptrs_arr]`.
// Grid: (num_v_heads * 2, batch, num_gdn_layers), Block: 128.
template <int kStateFmt>
__device__ __forceinline__ void gdn_commit_replay_multi_slot_impl(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int block_x = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    if (b >= batch) return;

    const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
    const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
    const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
    const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
    const uint64_t* __restrict__ state_ptrs = reinterpret_cast<const uint64_t*>(lp[3]);
    const __nv_bfloat16* __restrict__ raw_qkv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
    const uint64_t* __restrict__ conv_ptrs = reinterpret_cast<const uint64_t*>(lp[5]);

    const int slot = slot_ids[b];
    const int keep = keep_per_stream[b];
    const int tid = static_cast<int>(threadIdx.x);

    // 1. Shift conv_state[slot] (`[3, conv_dim]` BF16) by `keep` rows using `raw_qkv_hist[b*w ..]`.
    if ((conv_dim & 7) == 0) {
        const int vec8_total = conv_dim >> 3;
        const int gtid = block_x * 128 + tid;
        const int stride = static_cast<int>(gridDim.x) * 128;
        uint4* conv_u4 = reinterpret_cast<uint4*>(conv_ptrs[slot]);
        const uint64_t row_u4 = static_cast<uint64_t>(vec8_total);
        for (int c8 = gtid; c8 < vec8_total; c8 += stride) {
            const uint4 o1 = conv_u4[1 * row_u4 + c8];
            const uint4 o2 = conv_u4[2 * row_u4 + c8];
            auto load_hist = [&](int j) -> uint4 {
                return reinterpret_cast<const uint4*>(
                    raw_qkv_hist + static_cast<uint64_t>(b * w + j) * conv_dim)[c8];
            };
            uint4 n0, n1, n2;
            if (keep == 1) {
                n0 = o1;
                n1 = o2;
                n2 = load_hist(0);
            } else if (keep == 2) {
                n0 = o2;
                n1 = load_hist(0);
                n2 = load_hist(1);
            } else {
                n0 = load_hist(keep - 3);
                n1 = load_hist(keep - 2);
                n2 = load_hist(keep - 1);
            }
            conv_u4[0 * row_u4 + c8] = n0;
            conv_u4[1 * row_u4 + c8] = n1;
            conv_u4[2 * row_u4 + c8] = n2;
        }
    }

    // 2. Replay `0..keep` onto recurrent state of `slot`.
    const int h = block_x >> 1;
    const int v_tile = block_x & 1;
    if (h >= num_v_heads) return;

    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int c0 = vc4 * 4;

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];

    const uint64_t s_ptr_raw = state_ptrs[slot];
    float4 s_reg[16];
    float4 sc_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        sc_out = *reinterpret_cast<const float4*>(s_scales + v_col0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = unpack_e4m3x4_scaled(
                ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_out);
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        uint16_t* s_head =
            reinterpret_cast<uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
            const float2 p0 = unpack_state2<kBf16>(raw.x);
            const float2 p1 = unpack_state2<kBf16>(raw.y);
            s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
        }
    }

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    auto red8_max = [&](float (&arr)[8][64], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    for (int step = 0; step < keep; ++step) {
        const int r = b * w + step;
        smem_k[tid] = rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid];
        const float4 vv = *reinterpret_cast<const float4*>(
            rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0);
        const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
        const float decay = rec_db[db_off];
        const float beta = rec_db[db_off + 1];
        __syncthreads();

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            s_reg[j].z *= decay;
            s_reg[j].w *= decay;
            kv0 = fmaf(s_reg[j].x, kj, kv0);
            kv1 = fmaf(s_reg[j].y, kj, kv1);
            kv2 = fmaf(s_reg[j].z, kj, kv2);
            kv3 = fmaf(s_reg[j].w, kj, kv3);
        }
        smem_red[kg][c0 + 0] = kv0;
        smem_red[kg][c0 + 1] = kv1;
        smem_red[kg][c0 + 2] = kv2;
        smem_red[kg][c0 + 3] = kv3;
        __syncthreads();

        const float delta0 = (vv.x - red8(smem_red, c0 + 0)) * beta;
        const float delta1 = (vv.y - red8(smem_red, c0 + 1)) * beta;
        const float delta2 = (vv.z - red8(smem_red, c0 + 2)) * beta;
        const float delta3 = (vv.w - red8(smem_red, c0 + 3)) * beta;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
            s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
            if constexpr (kStateFmt == 3) {
                am0 = fmaxf(am0, fabsf(s_reg[j].x));
                am1 = fmaxf(am1, fabsf(s_reg[j].y));
                am2 = fmaxf(am2, fabsf(s_reg[j].z));
                am3 = fmaxf(am3, fabsf(s_reg[j].w));
            }
        }
        if constexpr (kStateFmt == 3) {
            __syncthreads();
            smem_red[kg][c0 + 0] = am0;
            smem_red[kg][c0 + 1] = am1;
            smem_red[kg][c0 + 2] = am2;
            smem_red[kg][c0 + 3] = am3;
            __syncthreads();
            const float m0 = red8_max(smem_red, c0 + 0);
            const float m1 = red8_max(smem_red, c0 + 1);
            const float m2 = red8_max(smem_red, c0 + 2);
            const float m3 = red8_max(smem_red, c0 + 3);
            sc_out = make_float4(gdn_fp8_col_scale(m0), gdn_fp8_col_scale(m1),
                                 gdn_fp8_col_scale(m2), gdn_fp8_col_scale(m3));
            if (step + 1 < keep) {
                const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;
                const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;
                const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;
                const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t pk = pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1,
                                                        s_reg[j].z * inv2, s_reg[j].w * inv3);
                    s_reg[j] = unpack_e4m3x4_scaled(pk, sc_out);
                }
                __syncthreads();
            }
        } else if (step + 1 < keep) {
            if constexpr (kStateFmt == 1 || kStateFmt == 2) {
                constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 p0 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                    const float2 p1 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
                    s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            sp[0] = s_reg[j].x;
            sp[1] = s_reg[j].y;
            sp[2] = s_reg[j].z;
            sp[3] = s_reg[j].w;
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;
        const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;
        const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;
        const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;
        if (kg == 0) {
            *reinterpret_cast<float4*>(s_scales + v_col0) = sc_out;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u32(
                s_head + (k_base + j) * kHeadDim + v_col0,
                pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2,
                                s_reg[j].w * inv3));
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        uint16_t* s_head =
            reinterpret_cast<uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0,
                            make_uint2(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y),
                                       pack_state2<kBf16>(s_reg[j].z, s_reg[j].w)));
        }
    }
}

}  // namespace

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_batch_f32(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_batch_impl<0>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs,
                                               slot_ids, rec_k, rec_v, rec_db, core_out, batch, w,
                                               num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_batch_fp16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_batch_impl<1>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs,
                                               slot_ids, rec_k, rec_v, rec_db, core_out, batch, w,
                                               num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_batch_bf16(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_batch_impl<2>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs,
                                               slot_ids, rec_k, rec_v, rec_db, core_out, batch, w,
                                               num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_recurrence_verify_record_batch_fp8(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    gdn_recurrence_verify_record_batch_impl<3>(conv_qkv, b_in, a_in, a_log, dt_bias, state_ptrs,
                                               slot_ids, rec_k, rec_v, rec_db, core_out, batch, w,
                                               num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_commit_replay_multi_slot_f32(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    gdn_commit_replay_multi_slot_impl<0>(layer_ptrs, slot_ids, keep_per_stream, batch, w, conv_dim,
                                         num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_commit_replay_multi_slot_fp16(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    gdn_commit_replay_multi_slot_impl<1>(layer_ptrs, slot_ids, keep_per_stream, batch, w, conv_dim,
                                         num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_commit_replay_multi_slot_bf16(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    gdn_commit_replay_multi_slot_impl<2>(layer_ptrs, slot_ids, keep_per_stream, batch, w, conv_dim,
                                         num_k_heads, num_v_heads);
}

extern "C" __global__ void qwen4_gdn_commit_replay_multi_slot_fp8(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    gdn_commit_replay_multi_slot_impl<3>(layer_ptrs, slot_ids, keep_per_stream, batch, w, conv_dim,
                                         num_k_heads, num_v_heads);
}

// Read-only batched verify QSA indexer key update (`B` streams x `w` sequential positions).
// Writes completed `k_comp` groups and saves `idx_k` into `idx_k_hist` without mutating `idx_tail`.
// Grid: batch, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_batch_verify_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, __nv_bfloat16* __restrict__ idx_k_hist, int batch, int w, float eps,
    float rope_theta) {
    constexpr int kDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    __shared__ __nv_bfloat16 s_tail[4][kDim];
    const int slot = slot_ids[b];
    const int base_pos = base_positions[b];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[b] : 0;
    const __nv_bfloat16* idx_tail = reinterpret_cast<const __nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        s_tail[t][d] = idx_tail[t * kDim + d];
    }
    const float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int j = 0; j < w; ++j) {
        const int r = b * w + j;
        const int pos = base_pos + j;
        const int tail_slot = pos & 3;
        const __nv_bfloat16 kv = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        idx_k_hist[static_cast<uint64_t>(r) * kDim + d] = kv;
        s_tail[tail_slot][d] = kv;
        if (tail_slot == 3) {
            const float mean_v =
                0.25f * (bf16_to_f32(s_tail[0][d]) + bf16_to_f32(s_tail[1][d]) +
                         bf16_to_f32(s_tail[2][d]) + bf16_to_f32(s_tail[3][d]));
            const float wsum = warp_sum(mean_v * mean_v);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn = bf16_to_f32(f32_to_bf16(mean_v * inv_rms * kw));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
            __syncthreads();
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_batch_verify(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, __nv_bfloat16* __restrict__ idx_k_hist, int batch, int w, float eps,
    float rope_theta) {
    qsa_indexer_update_k_batch_verify_body<false>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, base_positions, rope_deltas, idx_k_hist,
        batch, w, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_batch_verify_fp8(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, __nv_bfloat16* __restrict__ idx_k_hist, int batch, int w, float eps,
    float rope_theta) {
    qsa_indexer_update_k_batch_verify_body<true>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, base_positions, rope_deltas, idx_k_hist,
        batch, w, eps, rope_theta);
}

// Single-launch post-verify commit of QSA `idx_tail` across all QSA layers and `B` streams.
// `layer_ptrs`: `num_qsa_layers * 2` u64s: `[tail_ptrs_arr, idx_k_hist]`.
// Grid: (batch, num_qsa_layers), Block: 128.
extern "C" __global__ void qwen4_qsa_indexer_commit_batch(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ base_positions, const int32_t* __restrict__ keep_per_stream,
    int batch, int w) {
    constexpr int kDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || d >= kDim) return;

    const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 2;
    const uint64_t* tail_ptrs = reinterpret_cast<const uint64_t*>(lp[0]);
    const __nv_bfloat16* idx_k_hist = reinterpret_cast<const __nv_bfloat16*>(lp[1]);
    __nv_bfloat16* idx_tail = reinterpret_cast<__nv_bfloat16*>(tail_ptrs[slot_ids[b]]);
    const int base_pos = base_positions[b];
    const int keep = keep_per_stream[b];
    for (int j = 0; j < keep; ++j) {
        const int tail_slot = (base_pos + j) & 3;
        idx_tail[tail_slot * kDim + d] = idx_k_hist[static_cast<uint64_t>(b * w + j) * kDim + d];
    }
}

// Ragged batched QSA indexer key update (for variable-length per-stream MTP sync).
// Grid: batch, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_ragged_batch_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_counts, int batch, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int slot = slot_ids[b];
    const int base_pos = base_positions[b];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[b] : 0;
    const int r0 = row_starts[b];
    const int cnt = row_counts[b];
    __nv_bfloat16* idx_tail = reinterpret_cast<__nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);
    const float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int j = 0; j < cnt; ++j) {
        const int r = r0 + j;
        const int pos = base_pos + j;
        const int tail_slot = pos & 3;
        idx_tail[tail_slot * kDim + d] =
            idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        if (tail_slot == 3) {
            const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                          bf16_to_f32(idx_tail[1 * kDim + d]) +
                                          bf16_to_f32(idx_tail[2 * kDim + d]) +
                                          bf16_to_f32(idx_tail[3 * kDim + d]));
            const float wsum = warp_sum(mean_v * mean_v);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn = bf16_to_f32(f32_to_bf16(mean_v * inv_rms * kw));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
            __syncthreads();
        }
    }
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_ragged_batch(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_counts, int batch, float eps, float rope_theta) {
    qsa_indexer_update_k_ragged_batch_body<false>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, base_positions, rope_deltas, row_starts,
        row_counts, batch, eps, rope_theta);
}

extern "C" __global__ void qwen4_qsa_indexer_update_k_ragged_batch_fp8(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_counts, int batch, float eps, float rope_theta) {
    qsa_indexer_update_k_ragged_batch_body<true>(
        idx_qk, k_ln_w, tail_ptrs, k_comp_ptrs, slot_ids, base_positions, rope_deltas, row_starts,
        row_counts, batch, eps, rope_theta);
}

// Gather `count` BF16 rows (`row_elems` multiple of 8) by row index: `dst[i] = src[src_rows[i]]`.
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.
extern "C" __global__ void qwen4_batch_gather_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                                        __nv_bfloat16* __restrict__ dst,
                                                        const int32_t* __restrict__ src_rows,
                                                        int count, int row_elems) {
    const int i = static_cast<int>(blockIdx.x);
    const int vec8 = row_elems >> 3;
    const int c8 = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (i >= count || c8 >= vec8) return;
    const int sr = src_rows[i];
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src) + static_cast<uint64_t>(sr) * vec8;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst) + static_cast<uint64_t>(i) * vec8;
    dst_u4[c8] = src_u4[c8];
}

// Gather (`to_slot == 0`: `packed[i] = ptr_table[slot_ids[i]]`) or scatter
// (`to_slot != 0`: `ptr_table[slot_ids[i]] = packed[packed_rows[i]]`) BF16 rows (`row_elems % 8 == 0`).
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.
extern "C" __global__ void qwen4_batch_ptr_copy_bf16(const uint64_t* __restrict__ ptr_table,
                                                     const int32_t* __restrict__ slot_ids,
                                                     __nv_bfloat16* packed,
                                                     const int32_t* __restrict__ packed_rows,
                                                     int count, int row_elems, int to_slot) {
    const int i = static_cast<int>(blockIdx.x);
    const int vec8 = row_elems >> 3;
    const int c8 = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (i >= count || c8 >= vec8) return;
    uint4* slot_u4 = reinterpret_cast<uint4*>(ptr_table[slot_ids[i]]);
    if (to_slot == 0) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(packed) + static_cast<uint64_t>(i) * vec8;
        dst_u4[c8] = slot_u4[c8];
    } else {
        const int pr = packed_rows[i];
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(packed) + static_cast<uint64_t>(pr) * vec8;
        slot_u4[c8] = src_u4[c8];
    }
}

// Copy per-slot BF16 buffers (`row_elems % 8 == 0`): `dst_ptrs[s] = src_ptrs[s]` for `s = slot_ids[i]`.
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.
extern "C" __global__ void qwen4_batch_ptr_pair_copy_bf16(const uint64_t* __restrict__ src_ptrs,
                                                          const uint64_t* __restrict__ dst_ptrs,
                                                          const int32_t* __restrict__ slot_ids,
                                                          int count, int row_elems) {
    const int i = static_cast<int>(blockIdx.x);
    const int vec8 = row_elems >> 3;
    const int c8 = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (i >= count || c8 >= vec8) return;
    const int s = slot_ids[i];
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_ptrs[s]);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_ptrs[s]);
    dst_u4[c8] = src_u4[c8];
}

// Pack `[root_tokens[i], draft_steps[0*batch + i], ..., draft_steps[(k-1)*batch + i]]` into
// `out_verify_tokens[i * (k + 1) + j]` on GPU so greedy batched drafting needs zero host syncs.
// Grid: 1, Block: 256.
extern "C" __global__ void qwen4_pack_batch_verify_tokens(
    const uint32_t* __restrict__ root_tokens, const uint32_t* __restrict__ draft_steps,
    uint32_t* __restrict__ out_verify_tokens, int batch, int k_draft) {
    const int w = k_draft + 1;
    const int total = batch * w;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += 256) {
        const int i = idx / w;
        const int j = idx - i * w;
        out_verify_tokens[idx] =
            (j == 0) ? root_tokens[i] : draft_steps[(j - 1) * batch + i];
    }
}

// ===========================================================================
// Native Per-Row Symmetric INT8 Dense Projection Kernels (Ampere sm_80/sm_86,
// Ada sm_89, Blackwell sm_120a):
// - `qwen4_quantize_int8_rows`: per-row symmetric INT8 (`[-127, 127]`, F32 scale)
// - `qwen4_linear_int8_dp4a_1row`: multi-segment B=1 fused-SMEM-quant `dp4a` GEMV
// - `qwen4_lm_head_int8_argmax_1row`: fused B=1 K=2048 INT8 `dp4a` LM head + argmax
// - `qwen4_linear_int8_dp4a_rows`: multi-segment `m=1..=32` `dp4a` (bit-exact with m=1)
// - `qwen4_gemm_int8_tc_64x128`: native `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
// ===========================================================================

namespace qwen4_int8 {

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t quant4_bf16_to_i8x4(uint32_t b01, uint32_t b23, float inv) {
    int q0 = __float2int_rn(bf16_lo(b01) * inv);
    int q1 = __float2int_rn(bf16_hi(b01) * inv);
    int q2 = __float2int_rn(bf16_lo(b23) * inv);
    int q3 = __float2int_rn(bf16_hi(b23) * inv);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ int32_t dot16_dp4a(uint4 wv, uint4 xv, int32_t acc) {
    acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc);
    acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc);
    acc = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc);
    acc = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc);
    return acc;
}

__device__ __forceinline__ float quantize_x_1row_to_smem(const __nv_bfloat16* x, int8_t* x_q,
                                                         float* warp_buf, int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec8 = k >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    float amax = 0.0f;
    for (int idx = tid; idx < vec8; idx += 256) {
        const uint4 v = x_u4[idx];
        amax = fmaxf(amax, fabsf(bf16_lo(v.x)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.x)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.y)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.y)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.z)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.z)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.w)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.w)));
    }
    amax = warp_max_f32(amax);
    if (lane == 0) warp_buf[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? warp_buf[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) warp_buf[0] = m;
    }
    __syncthreads();
    const float row_max = warp_buf[0];
    const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
    const float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    uint2* dst_u2 = reinterpret_cast<uint2*>(x_q);
    for (int idx = tid; idx < vec8; idx += 256) {
        const uint4 v = x_u4[idx];
        dst_u2[idx] = make_uint2(quant4_bf16_to_i8x4(v.x, v.y, inv),
                                 quant4_bf16_to_i8x4(v.z, v.w, inv));
    }
    __syncthreads();
    return scale;
}

}  // namespace qwen4_int8

// Quantize BF16 `[rows, k]` (`k % 8 == 0`) to per-row symmetric INT8 (`[-127, 127]`) + F32 scale.
// Grid: ceil(rows / 8), Block: 256 (8 warps, 1 warp per row).
extern "C" __global__ void qwen4_quantize_int8_rows(const __nv_bfloat16* __restrict__ src,
                                                    int8_t* __restrict__ dst_q,
                                                    float* __restrict__ dst_scale, int rows,
                                                    int k) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) return;

    const int vec8 = k >> 3;
    const uint4* src_u4 =
        reinterpret_cast<const uint4*>(src) + static_cast<uint64_t>(row) * vec8;
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_q) + static_cast<uint64_t>(row) * vec8;

    float amax = 0.0f;
    for (int idx = lane; idx < vec8; idx += 32) {
        const uint4 v = src_u4[idx];
        amax = fmaxf(amax, fabsf(bf16_lo(v.x)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.x)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.y)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.y)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.z)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.z)));
        amax = fmaxf(amax, fabsf(bf16_lo(v.w)));
        amax = fmaxf(amax, fabsf(bf16_hi(v.w)));
    }
    amax = qwen4_int8::warp_max_f32(amax);
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) dst_scale[row] = scale;

    for (int idx = lane; idx < vec8; idx += 32) {
        const uint4 v = src_u4[idx];
        dst_u2[idx] = make_uint2(qwen4_int8::quant4_bf16_to_i8x4(v.x, v.y, inv),
                                 qwen4_int8::quant4_bf16_to_i8x4(v.z, v.w, inv));
    }
}

// Multi-segment (`1..=4`) B=1 native INT8 `dp4a` GEMV with fused SMEM BF16->INT8 input quant.
// Requires `k % 16 == 0` and `k <= 8192`. Dynamic SMEM: `k` bytes.
// Grid: sum(ceil(rows_s / 16)), Block: 256 (8 warps x 2 rows/warp = 16 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_linear_int8_dp4a_1row(
    const __nv_bfloat16* x, uint64_t w0, uint64_t s0, uint64_t o0, int n0, uint64_t w1,
    uint64_t s1, uint64_t o1, int n1, uint64_t w2, uint64_t s2, uint64_t o2, int n2, uint64_t w3,
    uint64_t s3, uint64_t o3, int n3, int num_segs, int k) {
    extern __shared__ int8_t smem_x_q[];
    __shared__ float warp_buf[8];

    int cta = static_cast<int>(blockIdx.x);
    int n_rows = n0;
    uint64_t w_addr = w0;
    uint64_t s_addr = s0;
    uint64_t o_addr = o0;
    int b0 = (n0 + 15) >> 4;
    if (cta >= b0 && num_segs > 1) {
        cta -= b0;
        n_rows = n1;
        w_addr = w1;
        s_addr = s1;
        o_addr = o1;
        int b1 = (n1 + 15) >> 4;
        if (cta >= b1 && num_segs > 2) {
            cta -= b1;
            n_rows = n2;
            w_addr = w2;
            s_addr = s2;
            o_addr = o2;
            int b2 = (n2 + 15) >> 4;
            if (cta >= b2 && num_segs > 3) {
                cta -= b2;
                n_rows = n3;
                w_addr = w3;
                s_addr = s3;
                o_addr = o3;
            }
        }
    }

    const int8_t* __restrict__ w_base = reinterpret_cast<const int8_t*>(w_addr);
    const float* __restrict__ s_base = reinterpret_cast<const float*>(s_addr);
    __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);

    const float x_scale = qwen4_int8::quantize_x_1row_to_smem(x, smem_x_q, warp_buf, k);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0 = cta * 16 + warp * 2;
    const int r1 = r0 + 1;
    const bool v0 = (r0 < n_rows);
    const bool v1 = (r1 < n_rows);
    if (!v0) return;

    const int8_t* w_row0 = w_base + static_cast<uint64_t>(r0) * k;
    const int8_t* w_row1 = v1 ? (w_base + static_cast<uint64_t>(r1) * k) : w_row0;

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    const int vec16 = k >> 4;
    const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);
    for (int idx = lane; idx < vec16; idx += 32) {
        const uint4 xv = xq_u4[idx];
        const uint4 wv0 = qwen4_int8::ld_cs_u4(w_row0 + (idx << 4));
        acc0 = qwen4_int8::dot16_dp4a(wv0, xv, acc0);
        if (v1) {
            const uint4 wv1 = qwen4_int8::ld_cs_u4(w_row1 + (idx << 4));
            acc1 = qwen4_int8::dot16_dp4a(wv1, xv, acc1);
        }
    }
    acc0 = qwen4_int8::warp_sum_i32(acc0);
    if (v1) acc1 = qwen4_int8::warp_sum_i32(acc1);

    if (lane == 0) {
        o_base[r0] = __float2bfloat16_rn(static_cast<float>(acc0) * (x_scale * s_base[r0]));
        if (v1) {
            o_base[r1] = __float2bfloat16_rn(static_cast<float>(acc1) * (x_scale * s_base[r1]));
        }
    }
}

// Fused B=1 K=2048 INT8 `dp4a` target LM head + per-CTA tile argmax (16 vocab rows/CTA).
// Grid: ceil(vocab / 16), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_lm_head_int8_argmax_1row(
    const int8_t* __restrict__ w, const float* __restrict__ w_scale, const __nv_bfloat16* x,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs, int vocab) {
    __shared__ int8_t smem_x_q[2048];
    __shared__ float warp_buf[8];
    __shared__ float smem_max[8];
    __shared__ int32_t smem_idx[8];

    const float x_scale = qwen4_int8::quantize_x_1row_to_smem(x, smem_x_q, warp_buf, 2048);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int r1 = r0 + 1;
    const bool v0 = (r0 < vocab);
    const bool v1 = (r1 < vocab);

    float best_v = -FLT_MAX;
    int32_t best_i = vocab;
    if (v0) {
        const int8_t* w_row0 = w + static_cast<uint64_t>(r0) * 2048;
        const int8_t* w_row1 = v1 ? (w + static_cast<uint64_t>(r1) * 2048) : w_row0;
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane;
            const uint4 xv = xq_u4[idx];
            const uint4 wv0 = qwen4_int8::ld_cs_u4(w_row0 + (idx << 4));
            acc0 = qwen4_int8::dot16_dp4a(wv0, xv, acc0);
            if (v1) {
                const uint4 wv1 = qwen4_int8::ld_cs_u4(w_row1 + (idx << 4));
                acc1 = qwen4_int8::dot16_dp4a(wv1, xv, acc1);
            }
        }
        acc0 = qwen4_int8::warp_sum_i32(acc0);
        if (v1) acc1 = qwen4_int8::warp_sum_i32(acc1);
        if (lane == 0) {
            const float val0 = static_cast<float>(acc0) * (x_scale * w_scale[r0]);
            best_v = val0;
            best_i = r0;
            if (v1) {
                const float val1 = static_cast<float>(acc1) * (x_scale * w_scale[r1]);
                if (val1 > best_v) {
                    best_v = val1;
                    best_i = r1;
                }
            }
        }
    }
    if (lane == 0) {
        smem_max[warp] = best_v;
        smem_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_max[lane] : -FLT_MAX;
        int32_t id = (lane < 8) ? smem_idx[lane] : vocab;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            partial_vals[blockIdx.x] = v;
            partial_idxs[blockIdx.x] = id;
        }
    }
}

// Multi-segment (`1..=4`) `m = 1..=32` native INT8 `dp4a` GEMV sharing pre-quantized `x_q[m, k]`.
// Reads each weight row once per 8 batch rows; integer `dp4a` addition is associative, so results
// are bit-exact between `m = 1` and `m = 2..=32`.
// Grid: sum(ceil(rows_s / 8)), Block: 256 (8 warps, 1 output row per warp).
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_linear_int8_dp4a_rows(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale, uint64_t w0, uint64_t s0,
    uint64_t o0, int n0, uint64_t w1, uint64_t s1, uint64_t o1, int n1, uint64_t w2, uint64_t s2,
    uint64_t o2, int n2, uint64_t w3, uint64_t s3, uint64_t o3, int n3, int num_segs, int m,
    int k) {
    int cta = static_cast<int>(blockIdx.x);
    int n_rows = n0;
    uint64_t w_addr = w0;
    uint64_t s_addr = s0;
    uint64_t o_addr = o0;
    int b0_cnt = (n0 + 7) >> 3;
    if (cta >= b0_cnt && num_segs > 1) {
        cta -= b0_cnt;
        n_rows = n1;
        w_addr = w1;
        s_addr = s1;
        o_addr = o1;
        int b1_cnt = (n1 + 7) >> 3;
        if (cta >= b1_cnt && num_segs > 2) {
            cta -= b1_cnt;
            n_rows = n2;
            w_addr = w2;
            s_addr = s2;
            o_addr = o2;
            int b2_cnt = (n2 + 7) >> 3;
            if (cta >= b2_cnt && num_segs > 3) {
                cta -= b2_cnt;
                n_rows = n3;
                w_addr = w3;
                s_addr = s3;
                o_addr = o3;
            }
        }
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = cta * 8 + warp;
    if (row >= n_rows) return;

    const int8_t* __restrict__ w_row =
        reinterpret_cast<const int8_t*>(w_addr) + static_cast<uint64_t>(row) * k;
    const float w_sc = reinterpret_cast<const float*>(s_addr)[row];
    __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);
    const int vec16 = k >> 4;

    for (int b0 = 0; b0 < m; b0 += 8) {
        const int sub = min(8, m - b0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int idx = lane; idx < vec16; idx += 32) {
            const uint4 wv = qwen4_int8::ld_cs_u4(w_row + (idx << 4));
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < sub) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x_q + static_cast<uint64_t>(b0 + b) * k + (idx << 4));
                    acc[b] = qwen4_int8::dot16_dp4a(wv, xv, acc[b]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < sub) {
                const int32_t sum = qwen4_int8::warp_sum_i32(acc[b]);
                if (lane == 0) {
                    const int bi = b0 + b;
                    o_base[static_cast<uint64_t>(bi) * n_rows + row] =
                        __float2bfloat16_rn(static_cast<float>(sum) * (x_scale[bi] * w_sc));
                }
            }
        }
    }
}

// Native INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`):
// `out[m, n] = bf16((x_q[m, k] @ w_q[n, k]^T) * x_scale[m] * w_scale[n])`.
// Tile: 64M x 128N x 32K, 2-stage cp.async double-buffered with zero-bank-conflict stride=48 B
// (18,432 B static SMEM -> 4 CTAs/SM on Ampere/Ada/Blackwell). Requires `k % 32 == 0`.
// Grid: (ceil(n / 128), ceil(m / 64)), Block: 256 (8 warps: 2M x 4N).
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_gemm_int8_tc_64x128(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_q, const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out, int m, int n, int k) {
    constexpr int kTileM = 64;
    constexpr int kTileN = 128;
    constexpr int kTileK = 32;
    constexpr int kStride = 48;  // 16B-aligned, 12*g + t (mod 32) -> 0 bank conflicts!

    __shared__ __align__(16) int8_t smem_a[2][kTileM * kStride];
    __shared__ __align__(16) int8_t smem_b[2][kTileN * kStride];

    const int tile_m0 = static_cast<int>(blockIdx.y) * kTileM;
    const int tile_n0 = static_cast<int>(blockIdx.x) * kTileN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;  // 0..1 (32 rows each = 2 x 16)
    const int warp_n = warp & 3;   // 0..3 (32 cols each = 4 x 8)
    const int g = lane >> 2;       // 0..7
    const int t = lane & 3;        // 0..3

    auto load_stage = [&](int stage, int k0) {
        // 128 threads load 64x32 A (16B each), all 256 threads load 128x32 B (16B each).
        if (tid < 128) {
            const int ar = tid >> 1;
            const int ac = (tid & 1) << 4;
            const int gr = tile_m0 + ar;
            const bool valid = (gr < m);
            const uint32_t dst =
                static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[stage][ar * kStride + ac]));
            const int8_t* src =
                valid ? (x_q + static_cast<uint64_t>(gr) * k + k0 + ac) : x_q;
            const int sz = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :
                         : "r"(dst), "l"(src), "r"(sz)
                         : "memory");
        }
        {
            const int br = tid >> 1;
            const int bc = (tid & 1) << 4;
            const int gr = tile_n0 + br;
            const bool valid = (gr < n);
            const uint32_t dst =
                static_cast<uint32_t>(__cvta_generic_to_shared(&smem_b[stage][br * kStride + bc]));
            const int8_t* src =
                valid ? (w_q + static_cast<uint64_t>(gr) * k + k0 + bc) : w_q;
            const int sz = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :
                         : "r"(dst), "l"(src), "r"(sz)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int32_t acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    const int num_k = k / kTileK;
    if (num_k <= 0) return;

    load_stage(0, 0);
    int stage = 0;

    for (int kt = 0; kt < num_k; ++kt) {
        if (kt + 1 < num_k) {
            load_stage(stage ^ 1, (kt + 1) * kTileK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const int8_t* sa = smem_a[stage];
        const int8_t* sb = smem_b[stage];

        uint32_t a_frag[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int row0 = warp_m * 32 + mi * 16 + g;
            const int row1 = row0 + 8;
            a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(sa + row0 * kStride + t * 4);
            a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(sa + row1 * kStride + t * 4);
            a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(sa + row0 * kStride + 16 + t * 4);
            a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(sa + row1 * kStride + 16 + t * 4);
        }

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = warp_n * 32 + ni * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sb + col0 * kStride + t * 4);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(sb + col0 * kStride + 16 + t * 4);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1]), "+r"(acc[mi][ni][2]),
                      "+r"(acc[mi][ni][3])
                    : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]),
                      "r"(a_frag[mi][3]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
        stage ^= 1;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = tile_m0 + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        const float xs0 = (r0 < m) ? x_scale[r0] : 0.0f;
        const float xs1 = (r1 < m) ? x_scale[r1] : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = tile_n0 + warp_n * 32 + ni * 8 + t * 2;
            const int c1 = c0 + 1;
            const float ws0 = (c0 < n) ? w_scale[c0] : 0.0f;
            const float ws1 = (c1 < n) ? w_scale[c1] : 0.0f;
            if (r0 < m) {
                if (c0 < n) {
                    out[static_cast<uint64_t>(r0) * n + c0] =
                        __float2bfloat16_rn(static_cast<float>(acc[mi][ni][0]) * (xs0 * ws0));
                }
                if (c1 < n) {
                    out[static_cast<uint64_t>(r0) * n + c1] =
                        __float2bfloat16_rn(static_cast<float>(acc[mi][ni][1]) * (xs0 * ws1));
                }
            }
            if (r1 < m) {
                if (c0 < n) {
                    out[static_cast<uint64_t>(r1) * n + c0] =
                        __float2bfloat16_rn(static_cast<float>(acc[mi][ni][2]) * (xs1 * ws0));
                }
                if (c1 < n) {
                    out[static_cast<uint64_t>(r1) * n + c1] =
                        __float2bfloat16_rn(static_cast<float>(acc[mi][ni][3]) * (xs1 * ws1));
                }
            }
        }
    }
}
