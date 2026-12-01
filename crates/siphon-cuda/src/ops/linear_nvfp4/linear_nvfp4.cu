// Matrix-vector products `out = W @ x` with NVFP4 (E2M1) weights, BF16 inputs and
// outputs, and F32 accumulation, for decode, plus a fused greedy LM-head argmax variant
// (`gemv_nvfp4_k2304_argmax`) and BF16 -> NVFP4 quantization kernels.
//
// A weight matrix [rows, k] is stored in one buffer, with `padded_rows` being `rows`
// rounded up to a multiple of 32 (padding rows are zero):
// - E2M1 pairs [padded_rows, k / 2], row-major, low nibble even column;
// - E4M3 block scales [padded_rows, k / 16], one per 16 values;
// - F32 outer scales [padded_rows], one per row, `amax(|w[r]|) / 1536`.
//
// Each 16-value block picks between the E4M3 scale that maps its maximum to 6 and the one
// that maps it to 4, keeping the one with the smaller sum of squared errors (Four Over
// Six, matching `quantize_row_nvfp4` in expert_matmul.cu).
//
// Shared memory stores `x` transposed across the 4 `uint4` halves of each 32-element chunk
// (`xs[h * (K / 32) + p]`), so consecutive lanes accessing consecutive chunks `p` hit
// distinct 4-bank groups with zero bank conflicts and zero extra shared memory.
//
// With programmatic dependent launch, the kernel issues its read-only weight, block-scale
// and outer-scale loads before pdl_wait, and reads x only after it.

#include "arch.cuh"
#include "pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if !SIPHON_SM89
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cstdint>

namespace {

constexpr int kMaxSegments = 8;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr float kFp32Max = 3.4028234663852886e38f;

struct Segment {
    const uint8_t* w;
    const uint8_t* scale;
    const float* outer;
    const __nv_bfloat16* x;
    __nv_bfloat16* out;
    int rows;
    // Blocks of this segment and every segment before it.
    int block_end;
};
static_assert(sizeof(Segment) == 48, "Segment matches Rust layout and pdl_audit.py");

struct Batch {
    Segment seg[kMaxSegments];
    int count;
    // Nonzero when launched with programmatic dependent launch.
    int pdl;
};

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 load_weight_stream(const uint4* p, uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ uint32_t load_scale_u16_stream(const uint16_t* p, uint64_t policy) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v)
                 : "l"(p), "l"(policy));
    return v;
}

// Streams weights and scales past L1: each byte is read once per step.
__device__ __forceinline__ uint4 load_weight(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t load_scale_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float load_outer(const float* p) {
    float v;
    asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

// Two E2M1 values, low nibble first, widened exactly through F16.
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

__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(pair), __NV_E4M3)));
}

// Sums 8 E2M1 weights in `w` times 8 BF16 inputs in `xv` into two F32 accumulators to
// hide FMA latency.
__device__ __forceinline__ void dot8_split(uint32_t w, uint4 xv, float& acc0, float& acc1) {
    const float2 a = e2m1x2_to_float2(w);
    const float2 b = e2m1x2_to_float2(w >> 8);
    const float2 c = e2m1x2_to_float2(w >> 16);
    const float2 d = e2m1x2_to_float2(w >> 24);
    acc0 = fmaf(lo(xv.x), a.x, acc0);
    acc1 = fmaf(hi(xv.x), a.y, acc1);
    acc0 = fmaf(lo(xv.y), b.x, acc0);
    acc1 = fmaf(hi(xv.y), b.y, acc1);
    acc0 = fmaf(lo(xv.z), c.x, acc0);
    acc1 = fmaf(hi(xv.z), c.y, acc1);
    acc0 = fmaf(lo(xv.w), d.x, acc0);
    acc1 = fmaf(hi(xv.w), d.y, acc1);
}

// Dot product of 32 E2M1 weights (two 16-value scale groups in `w` and `s`) with 32 BF16
// inputs stored transposed in `xs` at chunk `p` (stride `kRowChunks` between the 4 uint4s).
template <int kRowChunks>
__device__ __forceinline__ float dot32(uint4 w, uint32_t s, const uint4* xs, int p) {
    const float2 sc = e4m3x2_to_float2(s);
    const float s0 = sc.x;
    const float s1 = sc.y;
    float g0a = 0.f, g0b = 0.f;
    dot8_split(w.x, xs[p], g0a, g0b);
    dot8_split(w.y, xs[kRowChunks + p], g0a, g0b);
    float g1a = 0.f, g1b = 0.f;
    dot8_split(w.z, xs[2 * kRowChunks + p], g1a, g1b);
    dot8_split(w.w, xs[3 * kRowChunks + p], g1a, g1b);
    return fmaf(s1, g1a + g1b, s0 * (g0a + g0b));
}

// Loads `K` BF16 inputs from `x_ptr` into `xs` transposed by `h = i & 3` so `dot32`
// accesses across consecutive chunks `p` are bank-conflict-free.
template <int K>
__device__ __forceinline__ void load_x_smem(const __nv_bfloat16* x_ptr, uint4* xs) {
    constexpr int kRowChunks = K / 32;
    constexpr int kXUnits = K / 8;
    constexpr int kXPerThread = (kXUnits + kThreads - 1) / kThreads;
    const auto* x = reinterpret_cast<const uint4*>(x_ptr);
    uint4 xv[kXPerThread];
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
        const int u = threadIdx.x + i * kThreads;
        if (u < kXUnits) {
            xv[i] = x[u];
        }
    }
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
        const int u = threadIdx.x + i * kThreads;
        if (u < kXUnits) {
            xs[(u & 3) * kRowChunks + (u >> 2)] = xv[i];
        }
    }
}

// Reduces R per-lane row accumulators across a warp so lane r < R holds row r's sum.
// For R == 4, packs rows into lane % 4 in 2 exchanges + 3 butterfly steps (7 shfls vs 20),
// shared by gemv_nvfp4 and gemv_nvfp4_argmax to preserve bit-for-bit parity.
template <int R>
__device__ __forceinline__ float reduce_rows_warp(float (&acc)[R], int lane) {
    if constexpr (R == 4) {
        const float p0 = ((lane & 1) ? acc[1] : acc[0]) +
                         __shfl_xor_sync(0xffffffffu, (lane & 1) ? acc[0] : acc[1], 1);
        const float p1 = ((lane & 1) ? acc[3] : acc[2]) +
                         __shfl_xor_sync(0xffffffffu, (lane & 1) ? acc[2] : acc[3], 1);
        float mine = ((lane & 2) ? p1 : p0) +
                     __shfl_xor_sync(0xffffffffu, (lane & 2) ? p0 : p1, 2);
#pragma unroll
        for (int offset = 16; offset >= 4; offset /= 2) {
            mine += __shfl_xor_sync(0xffffffffu, mine, offset);
        }
        return mine;
    } else {
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
#pragma unroll
            for (int offset = 16; offset >= 1; offset /= 2) {
                acc[rr] += __shfl_xor_sync(0xffffffffu, acc[rr], offset);
            }
        }
        float mine = acc[0];
#pragma unroll
        for (int rr = 1; rr < R; ++rr) {
            mine = lane == rr ? acc[rr] : mine;
        }
        return mine;
    }
}

// True if (a, ia) beats (b, ib) under argmax_f32's rule: larger value wins, ties go to
// the smaller index, and NaN beats every number (first NaN wins).
__device__ __forceinline__ bool argmax_better(float a, int ia, float b, int ib) {
    const bool a_nan = isnan(a);
    const bool b_nan = isnan(b);
    if (a_nan || b_nan) {
        return a_nan && (!b_nan || ia < ib);
    }
    return a > b || (a == b && ia < ib);
}

// K inputs per row, R rows per warp, V 16-byte weight loads per lane.
template <int K, int R, int V>
__device__ void gemv_nvfp4(const Batch& b, uint4* xs) {
    constexpr int kRowChunks = K / 32;
    constexpr int kWarpChunks = R * kRowChunks;
    static_assert(kWarpChunks == 32 * V, "a warp's rows fill its loads exactly");
    constexpr int kRowsPerBlock = kWarps * R;

    int s = 0;
    int block_begin = 0;
    while (s + 1 < b.count && int(blockIdx.x) >= b.seg[s].block_end) {
        block_begin = b.seg[s].block_end;
        ++s;
    }
    const Segment& seg = b.seg[s];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row0 = (int(blockIdx.x) - block_begin) * kRowsPerBlock + warp * R;
    const auto* w = reinterpret_cast<const uint4*>(seg.w + size_t(row0) * (K / 2));
    const auto* sc = reinterpret_cast<const uint16_t*>(seg.scale + size_t(row0) * (K / 16));

    uint4 wv[V];
    uint32_t sv[V];
#pragma unroll
    for (int v = 0; v < V; ++v) {
        const int j = v * 32 + lane;
        wv[v] = load_weight(w + j);
        sv[v] = load_scale_u16(sc + j);
    }
    const float outer = lane < R ? load_outer(seg.outer + row0 + lane) : 0.f;

    if (b.pdl) {
        pdl_wait();
    }
    pdl_trigger();

    load_x_smem<K>(seg.x, xs);
    __syncthreads();

    float acc[R] = {};
#pragma unroll
    for (int v = 0; v < V; ++v) {
        const int j = v * 32 + lane;
        const int r = j / kRowChunks;
        const int p = j - r * kRowChunks;
        const float d = dot32<kRowChunks>(wv[v], sv[v], xs, p);
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (rr * kRowChunks <= v * 32 + 31 && (rr + 1) * kRowChunks > v * 32) {
                acc[rr] += r == rr ? d : 0.f;
            }
        }
    }
    const float mine = reduce_rows_warp<R>(acc, lane);
    const int row = row0 + lane;
    if (lane < R && row < seg.rows) {
        seg.out[row] = __float2bfloat16_rn(outer * mine);
    }
}

// Single-product greedy LM head with fused block-strided argmax: each block loads `x`
// into shared memory once, strides across tiles of `kWarps * R` rows (16 rows for K=2304),
// rounds each logit to BF16 (matching `gemv_nvfp4` bit for bit), masks `row < vocab`, and
// writes one `(max_val, max_idx)` partial per block for `argmax_partials`.
template <int K, int R, int V>
__device__ void gemv_nvfp4_argmax(const uint8_t* weight, const uint8_t* scales,
                                  const float* outer_ptr, const __nv_bfloat16* x_in,
                                  float* partial_vals, int* partial_idxs, int vocab, int pdl,
                                  uint4* xs) {
    constexpr int kRowChunks = K / 32;
    constexpr int kWarpChunks = R * kRowChunks;
    static_assert(kWarpChunks == 32 * V, "a warp's rows fill its loads exactly");
    constexpr int kRowsPerBlock = kWarps * R;

    __shared__ float warp_vals[kWarps];
    __shared__ int warp_idxs[kWarps];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int total_tiles = (vocab + kRowsPerBlock - 1) / kRowsPerBlock;
    const uint64_t policy = evict_first_policy();

    // Preload the block's first tile of read-only weights and scales before pdl_wait.
    // On sm_89 (no PDL), stream chunks on the fly inside the loop to cut register pressure
    // from 92 -> 48 regs/thread and double occupancy (5 -> 10 CTAs/SM).
    int tile = int(blockIdx.x);
#if !SIPHON_SM89
    int row0 = tile * kRowsPerBlock + warp * R;
    uint4 wv[V];
    uint32_t sv[V];
    float outer = 0.f;
    if (tile < total_tiles) {
        const auto* w = reinterpret_cast<const uint4*>(weight + size_t(row0) * (K / 2));
        const auto* sc = reinterpret_cast<const uint16_t*>(scales + size_t(row0) * (K / 16));
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int j = v * 32 + lane;
            wv[v] = load_weight_stream(w + j, policy);
            sv[v] = load_scale_u16_stream(sc + j, policy);
        }
        outer = lane < R ? load_outer(outer_ptr + row0 + lane) : 0.f;
    }
#endif

    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();

    load_x_smem<K>(x_in, xs);
    __syncthreads();

    float best_v = -INFINITY;
    int best_i = INT_MAX;

    while (tile < total_tiles) {
#if SIPHON_SM89
        const int row0 = tile * kRowsPerBlock + warp * R;
        const auto* w = reinterpret_cast<const uint4*>(weight + size_t(row0) * (K / 2));
        const auto* sc = reinterpret_cast<const uint16_t*>(scales + size_t(row0) * (K / 16));
        const float outer = lane < R ? load_outer(outer_ptr + row0 + lane) : 0.f;
        float acc[R] = {};
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int j = v * 32 + lane;
            const uint4 w_cur = load_weight_stream(w + j, policy);
            const uint32_t s_cur = load_scale_u16_stream(sc + j, policy);
            const int r = j / kRowChunks;
            const int p = j - r * kRowChunks;
            const float d = dot32<kRowChunks>(w_cur, s_cur, xs, p);
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr * kRowChunks <= v * 32 + 31 && (rr + 1) * kRowChunks > v * 32) {
                    acc[rr] += r == rr ? d : 0.f;
                }
            }
        }
        const float mine = reduce_rows_warp<R>(acc, lane);
        const int row = row0 + lane;
        if (lane < R && row < vocab) {
            const float v = __bfloat162float(__float2bfloat16_rn(outer * mine));
            if (argmax_better(v, row, best_v, best_i)) {
                best_v = v;
                best_i = row;
            }
        }
        tile += int(gridDim.x);
#else
        float acc[R] = {};
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int j = v * 32 + lane;
            const int r = j / kRowChunks;
            const int p = j - r * kRowChunks;
            const float d = dot32<kRowChunks>(wv[v], sv[v], xs, p);
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr * kRowChunks <= v * 32 + 31 && (rr + 1) * kRowChunks > v * 32) {
                    acc[rr] += r == rr ? d : 0.f;
                }
            }
        }
        const float mine = reduce_rows_warp<R>(acc, lane);
        const int row = row0 + lane;
        if (lane < R && row < vocab) {
            const float v = __bfloat162float(__float2bfloat16_rn(outer * mine));
            if (argmax_better(v, row, best_v, best_i)) {
                best_v = v;
                best_i = row;
            }
        }

        tile += int(gridDim.x);
        if (tile < total_tiles) {
            row0 = tile * kRowsPerBlock + warp * R;
            const auto* w = reinterpret_cast<const uint4*>(weight + size_t(row0) * (K / 2));
            const auto* sc = reinterpret_cast<const uint16_t*>(scales + size_t(row0) * (K / 16));
#pragma unroll
            for (int v = 0; v < V; ++v) {
                const int j = v * 32 + lane;
                wv[v] = load_weight_stream(w + j, policy);
                sv[v] = load_scale_u16_stream(sc + j, policy);
            }
            outer = lane < R ? load_outer(outer_ptr + row0 + lane) : 0.f;
        }
#endif
    }

    // Reduce across lanes 0..R-1 (all lanes >= R hold (-INFINITY, INT_MAX)).
#pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        warp_vals[warp] = best_v;
        warp_idxs[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = lane < kWarps ? warp_vals[lane] : -INFINITY;
        best_i = lane < kWarps ? warp_idxs[lane] : INT_MAX;
#pragma unroll
        for (int offset = kWarps / 2; offset >= 1; offset /= 2) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (argmax_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            partial_vals[blockIdx.x] = best_v;
            partial_idxs[blockIdx.x] = best_i;
        }
    }
}

// Quantization helpers (Four Over Six, matching expert_matmul.cu).

__device__ __forceinline__ float e4m3_round(float x) {
    const __nv_fp8_e4m3 q(x);
    return float(q);
}

__device__ __forceinline__ uint32_t cvt_e2m1x2(float lo_in, float hi_in, float& lo_val,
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

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* x) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ float fp4_candidate(const float (&x)[16], float scale, float inverse,
                                               float outer, uint2& packed) {
    float error[16];
    uint32_t bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv, hv;
        bytes[i] = cvt_e2m1x2(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse), lv, hv);
        const float d0 = __fsub_rn(__fmul_rn(__fmul_rn(lv, scale), outer), x[2 * i]);
        const float d1 = __fsub_rn(__fmul_rn(__fmul_rn(hv, scale), outer), x[2 * i + 1]);
        error[2 * i] = __fmul_rn(d0, d0);
        error[2 * i + 1] = __fmul_rn(d1, d1);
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

__device__ void quantize_row_nvfp4(const __nv_bfloat16* __restrict__ row, int k,
                                   uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                                   float* __restrict__ outer) {
    float amax = 0.f;
    for (int b = threadIdx.x % 32; b < k / 16; b += 32) {
        float x[16];
        load8(row + b * 16, x);
        load8(row + b * 16 + 8, x + 8);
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
        float x[16];
        load8(row + b * 16, x);
        load8(row + b * 16 + 8, x + 8);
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
        const float error6 = fp4_candidate(x, scale6, inverse6, outer_scale, packed6);
        const float error4 = fp4_candidate(x, scale4, inverse4, outer_scale, packed4);
        const bool choose4 = error4 < error6;
        const uint2 packed = choose4 ? packed4 : packed6;
        const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
        scales[b] = scale.__x;
        *reinterpret_cast<uint2*>(values + b * 8) = packed;
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_evict_first(void* dst, const void* src, int src_bytes,
                                                       uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(
                     smem_addr(dst)),
                 "l"(src), "r"(src_bytes), "l"(policy));
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8_ca(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}

// Byte offset of 16-byte unit `u` (0..3) of row `row` in a 64-byte-wide swizzled SMEM stage.
__device__ __forceinline__ int q_offset(int row, int u) {
    return row * 64 + ((u ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

#if SIPHON_SM89
constexpr int kSm89MaxSpread = 10;
constexpr int kSm89TableEntries = 16 * (kSm89MaxSpread + 1);

__device__ __forceinline__ int sm89_weight_offset(int row, int u) {
    return row * 32 + ((u ^ ((row >> 2) & 1)) << 4);
}

__device__ __forceinline__ int sm89_input_offset(int row, int u) {
    return row * 64 + ((u ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ uint32_t sm89_prmt(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
    return d;
}

__device__ __forceinline__ uint32_t sm89_scale_field(uint32_t byte) {
    return max((byte & 0x7fu) >> 3, 1u);
}

// Builds the Ada E2M1x8 -> rounded E4M3x8 decode table entry for significand `m` and exponent
// gap `d`, scaled by 1/8 (|w| <= 45.0) so `32 * |w| * |b| <= 32 * 45 * 44 = 63,360 < 65,504`
// is overflow-proof for Ada's 660 TFLOP/s f16-acc FP8 MMA.
__device__ __forceinline__ void sm89_table_entry(uint8_t* entry, int index) {
    const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int m = index / (kSm89MaxSpread + 1);
    const int d = index % (kSm89MaxSpread + 1);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float w = magnitudes[v] * float(m) * exp2f(float(-1 - d));
        entry[v] = __nv_fp8_e4m3(w).__x;
    }
}

__device__ __forceinline__ void sm89_decode_e2m1x8(uint32_t x, uint2 entry, uint32_t (&rn)[2]) {
    const uint32_t magnitude = x & 0x77777777u;
    const uint32_t up = x << 4;
    const uint32_t sign0 = sm89_prmt(up, x, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = sm89_prmt(up, x, 0xfbeau) & 0x80808080u;
    rn[0] = sm89_prmt(entry.x, entry.y, magnitude) | sign0;
    rn[1] = sm89_prmt(entry.x, entry.y, magnitude >> 16) | sign1;
}

__device__ __forceinline__ void sm89_mma_fp8_f16_fma(float (&c)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1, float s0, float s1) {
    uint32_t h0, h1;
    const uint32_t zero = 0u;
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(zero));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    c[0] = __fmaf_rn(f0.x, s0, c[0]);
    c[1] = __fmaf_rn(f0.y, s0, c[1]);
    c[2] = __fmaf_rn(f1.x, s1, c[2]);
    c[3] = __fmaf_rn(f1.y, s1, c[3]);
}
#else
// Blackwell block-scaled NVFP4 MMA: M=16, N=8, K=64 (four 16-element UE4M3 scale blocks),
// A scales from quad lanes t=0,1 (`tidA=0`), B scales from quad lane t=0 (`tidB=0`).
__device__ __forceinline__ void mma_fp4_t0(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                           uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        "e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%14,%15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(0)), "h"(uint16_t(0)), "r"(scale_b), "h"(uint16_t(0)), "h"(uint16_t(0)));
}
#endif

}  // namespace

// Entry points by k: the launcher picks one. Dynamic shared memory: k * 2 bytes.
#define GEMV_NVFP4_ENTRY(name, K, R, V)                                                    \
    extern "C" __global__ void __launch_bounds__(kThreads)                                 \
    name(const __grid_constant__ Batch batch) {                                            \
        extern __shared__ uint4 x_smem[];                                                  \
        gemv_nvfp4<K, R, V>(batch, x_smem);                                                \
    }

// LM head & attention input projections (16 rows/block, 4 rows/warp, 9 exact loads/lane).
GEMV_NVFP4_ENTRY(gemv_nvfp4_k2304, 2304, 4, 9)
// Attention output projection (8 rows/block, 2 rows/warp, 6 exact loads/lane).
GEMV_NVFP4_ENTRY(gemv_nvfp4_k3072, 3072, 2, 6)

// Fused greedy B=1 LM head argmax (16 rows/tile, 4 rows/warp, 9 exact loads/lane).
extern "C" __global__ void __launch_bounds__(kThreads)
gemv_nvfp4_k2304_argmax(const uint8_t* weight, const uint8_t* scales, const float* outer,
                        const __nv_bfloat16* x_in, float* partial_vals, int* partial_idxs,
                        int vocab, int pdl) {
    extern __shared__ uint4 x_smem[];
    gemv_nvfp4_argmax<2304, 4, 9>(weight, scales, outer, x_in, partial_vals, partial_idxs,
                                  vocab, pdl, x_smem);
}

// Quantizes a BF16 matrix [rows, k] to the NVFP4 layout above: one warp per row, 4 rows
// per block. `k` must be a multiple of 32. The caller zeroes the padding rows.
extern "C" __global__ void __launch_bounds__(kThreads)
quantize_nvfp4_rows(const __nv_bfloat16* __restrict__ w, int rows, int k,
                    uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                    float* __restrict__ outer) {
    const int row = blockIdx.x * kWarps + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_nvfp4(w + size_t(row) * k, k, values + size_t(row) * (k / 2),
                           scales + size_t(row) * (k / 16), outer + row);
    }
}

// Quantizes `rows` indexed rows (`ids[0..rows]`) of BF16 matrix `w` into rows
// `dst_offset..dst_offset + rows` of an Nvfp4Matrix buffer (for dynamic draft shortlists).
extern "C" __global__ void __launch_bounds__(kThreads)
quantize_nvfp4_rows_indexed(const __nv_bfloat16* __restrict__ w, const int* __restrict__ ids,
                            int rows, int k, int dst_offset, uint8_t* __restrict__ values,
                            uint8_t* __restrict__ scales, float* __restrict__ outer) {
    const int r = blockIdx.x * kWarps + threadIdx.x / 32;
    if (r < rows) {
        const int src_row = ids[r];
        const int dst_row = dst_offset + r;
        quantize_row_nvfp4(w + size_t(src_row) * k, k, values + size_t(dst_row) * (k / 2),
                           scales + size_t(dst_row) * (k / 16), outer + dst_row);
    }
}

// One-row-per-CTA PDL-aware BF16 -> NVFP4 activation quantizer (Four Over Six, 128 threads/CTA,
// grid = (m, 1, 1)). `k` must be a multiple of 128.
// `x` intentionally omits `__restrict__` so nvcc does not emit non-coherent `LDG.E.CONSTANT`
// loads that could be hoisted across `pdl_wait()`.
extern "C" __global__ void __launch_bounds__(128)
quantize_nvfp4_acts(const __nv_bfloat16* x, int m, int k,
                    uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                    float* __restrict__ outer, int pdl) {
    pdl_trigger();
    if (pdl) {
        pdl_wait();
    }
    const int row = int(blockIdx.x);
    if (row >= m) {
        return;
    }
    const int tid = int(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int blocks = k / 16;
    const __nv_bfloat16* src = x + size_t(row) * k;

    float amax = 0.f;
    for (int b = tid; b < blocks; b += 128) {
        float vals[16];
        load8(src + b * 16, vals);
        load8(src + b * 16 + 8, vals + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    __shared__ float warp_max[4];
    if (lane == 0) {
        warp_max[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float m4 = lane < 4 ? warp_max[lane] : 0.f;
        m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 2));
        m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 1));
        if (lane == 0) {
            warp_max[0] = m4;
        }
    }
    __syncthreads();

    const float row_amax = warp_max[0];
#if SIPHON_SM89
    (void)scales;
    // Per-row paired-order E4M3 quantization scaled to `[-44, 44]` so Ada's 660 TFLOP/s
    // f16-acc FP8 MMA (`gemm_nvfp4_64x128[_argmax]`) never overflows F16.
    constexpr float kMaxFp8 = 44.f;
    const float outer_scale = row_amax > 0.f ? __fmul_rn(row_amax, 1.f / kMaxFp8) : 0.f;
    const float inv = row_amax > 0.f ? __fdiv_rn(kMaxFp8, row_amax) : 0.f;
    if (tid == 0) {
        outer[row] = outer_scale;
    }
    auto pack4_u4 = [](uint32_t p0, uint32_t p1, float s) -> uint32_t {
        const float2 f0 = make_float2(__uint_as_float(p0 << 16) * s,
                                      __uint_as_float(p0 & 0xffff0000u) * s);
        const float2 f1 = make_float2(__uint_as_float(p1 << 16) * s,
                                      __uint_as_float(p1 & 0xffff0000u) * s);
        const uint32_t lo2 = uint32_t(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
        const uint32_t hi2 = uint32_t(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
        return lo2 | (hi2 << 16);
    };
    const int blocks32 = k / 32;
    uint8_t* dst_v = values + size_t(row) * k;
    for (int b = tid; b < blocks32; b += 128) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src + b * 32);
        uint32_t words[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = src4[q];
            words[2 * q] = pack4_u4(v.x, v.y, inv);
            words[2 * q + 1] = pack4_u4(v.z, v.w, inv);
        }
        uint4* dst4 = reinterpret_cast<uint4*>(dst_v + b * 32);
        dst4[0] = make_uint4(words[0], words[2], words[4], words[6]);
        dst4[1] = make_uint4(words[1], words[3], words[5], words[7]);
    }
#else
    const float encoder = fminf(__fdiv_rn(1536.f, row_amax), kFp32Max);
    const float decoder = __fdiv_rn(1.f, encoder);
    const float outer_scale = __fmul_rn(row_amax, 1.f / 1536.f);
    if (tid == 0) {
        outer[row] = outer_scale;
    }
    const float encoder6 = __fmul_rn(encoder, 1.f / 6.f);
    const float encoder4 = __fmul_rn(encoder, 0.25f);
    uint8_t* dst_v = values + size_t(row) * (k / 2);
    uint8_t* dst_s = scales + size_t(row) * (k / 16);
    for (int b = tid; b < blocks; b += 128) {
        float vals[16];
        load8(src + b * 16, vals);
        load8(src + b * 16 + 8, vals + 8);
        float block_max = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            block_max = fmaxf(block_max, fabsf(vals[i]));
        }
        const float scale6 = e4m3_round(fminf(__fmul_rn(block_max, encoder6), 448.f));
        const float scale4 = e4m3_round(fminf(__fmul_rn(block_max, encoder4), 448.f));
        const float inverse6 = fminf(__fdiv_rn(1.f, __fmul_rn(scale6, decoder)), kFp32Max);
        const float inverse4 = fminf(__fdiv_rn(1.f, __fmul_rn(scale4, decoder)), kFp32Max);
        uint2 packed6, packed4;
        const float error6 = fp4_candidate(vals, scale6, inverse6, outer_scale, packed6);
        const float error4 = fp4_candidate(vals, scale4, inverse4, outer_scale, packed4);
        const bool choose4 = error4 < error6;
        const uint2 packed = choose4 ? packed4 : packed6;
        const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
        dst_s[b] = scale.__x;
        *reinterpret_cast<uint2*>(dst_v + b * 8) = packed;
    }
#endif
}

// Native Blackwell block-scaled NVFP4 Tensor Core LM head with fused tile-argmax epilogue.
// Tile: 64 rows (M) x 128 vocab cols (N) x 128 K-elements (3 stages, 41,472 B dynamic SMEM ->
// 2 CTAs/SM = 16 warps/SM). Grid: ceil(m / 64) * ceil(vocab / 128) blocks; `k` multiple of 128.
// Preloads stage 0 of read-only weights and block scales before `pdl_wait()`.
// Activation pointers omit `__restrict__` so nvcc does not emit `LDG.E.CONSTANT` across PDL.
// Native Blackwell `mxf4nvf4` Tensor Core `64 x 128` GEMM (`out = x @ W^T`):
// - `kArgmax = true`: fuses BF16-rounded tile-argmax into `(partial_vals, partial_idxs)`
//   for `argmax_partials` (greedy LM head).
// - `kArgmax = false`: writes BF16 `[m, ld]` (`0..n` columns) directly for sampled /
//   `--spec-beta` batched verify and batched decode (`m > 32`).
// Activation pointers omit `__restrict__` so nvcc does not emit `LDG.E.CONSTANT` across PDL.
template <bool kArgmax>
__device__ __forceinline__ void gemm_nvfp4_64x128_impl(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale, const uint8_t* x_values, const uint8_t* x_scales,
    const float* x_outer, __nv_bfloat16* __restrict__ out, float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs, int m, int n, int ld, int k, int pdl) {
#if SIPHON_SM89
    (void)x_scales;
    // Ada `sm_89` 660 TFLOP/s FP8 Tensor Core `64 x 128` NVFP4 GEMM:
    // 8 warps own 16 vocab columns each (`A = W [128, k]` decoded E2M1 -> scaled E4M3 via table,
    // `B = X [64, k]` per-row paired E4M3). Loads 256 K-elements (`128 B/row` W + `16 B/row`
    // scales) per 4-stage chunk in coalesced 128-byte GDDR6X bursts (8 threads/row, 4 rows/warp)
    // into a 2-slot W+scale ring (36,864 B) with a 2-slot `k=64` X ring (8,192 B) + 1,408 B table
    // = 46,464 B smem (2 CTAs/SM with 100% carveout).
    constexpr int kBm = 64;
    constexpr int kBn = 128;
    constexpr int kBk = 64;
    constexpr int kWSubBytes = kBn * (kBk / 2);       // 4,096 per k=64 sub-stage
    constexpr int kWChunkBytes = 4 * kWSubBytes;      // 16,384 (128 B/row = 256 K-elems)
    constexpr int kScaleSlotBytes = kBn * 16;         // 2,048 (16 B/row = 256 K-elems)
    constexpr int kXStageBytes = kBm * kBk;           // 4,096
    constexpr int kScaleOff = 2 * kWChunkBytes;       // 32,768
    constexpr int kXOff = kScaleOff + 2 * kScaleSlotBytes;  // 36,864
    constexpr int kTableOff = kXOff + 2 * kXStageBytes;     // 45,056

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float sh_x_outer[kBm];

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int g = lane / 4;
    const int t = lane % 4;
    const int col0 = warp * 16;

    const int tiles_m = (m + kBm - 1) / kBm;
    const int tiles_n = (n + kBn - 1) / kBn;
    const int n_tile = int(blockIdx.x) / tiles_m;
    const int m_tile = int(blockIdx.x) - n_tile * tiles_m;
    const int m0 = m_tile * kBm;
    const int n0 = n_tile * kBn;
    const int stages = k / kBk;
    const int chunks = (stages + 3) / 4;

    if (tid < kSm89TableEntries) {
        sm89_table_entry(smem + kTableOff + tid * 8, tid);
    }

    const size_t val_row_bytes = size_t(k / 2);
    const size_t sc_row_bytes = size_t(k / 16);
    const uint64_t policy = evict_first_policy();
    const bool evict_w = (tiles_m == 1);

    // 8 contiguous threads per weight row -> 128 B coalesced DRAM burst per row, 4 rows/warp.
    const int w_r_base = tid >> 3;
    const int w_u8 = tid & 7;
    const int w_sub4 = w_u8 >> 1;
    const int w_u2 = w_u8 & 1;

    const bool s_lane = tid < kBn;
    const bool s_v = s_lane && ((n0 + tid) < n);
    const uint8_t* s_src = scales + size_t(s_v ? (n0 + tid) : 0) * sc_row_bytes;

    auto load_w_chunk = [&](int g4, int w_slot) {
        uint8_t* w_base = smem + w_slot * kWChunkBytes;
        const int col_byte_off = g4 * 128 + w_u8 * 16;
        const int col_rem = int(val_row_bytes) - col_byte_off;
        const int w_bytes_ok = col_rem >= 16 ? 16 : max(col_rem, 0);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = w_r_base + q * 32;
            const bool v = (n0 + r) < n;
            const uint8_t* src = weight + size_t(v ? (n0 + r) : 0) * val_row_bytes + col_byte_off;
            uint8_t* dst = w_base + w_sub4 * kWSubBytes + sm89_weight_offset(r, w_u2);
            if (evict_w) {
                cp_async16_evict_first(dst, src, v ? w_bytes_ok : 0, policy);
            } else {
                cp_async16_ca(dst, src, v ? w_bytes_ok : 0);
            }
        }
        if (s_lane) {
            const int sc_off = g4 * 16;
            const int sc_rem = int(sc_row_bytes) - sc_off;
            const int sc_bytes = s_v ? (sc_rem >= 16 ? 16 : max(sc_rem, 0)) : 0;
            uint8_t* sc_dst = smem + kScaleOff + w_slot * kScaleSlotBytes + tid * 16;
            cp_async16_ca(sc_dst, s_src + sc_off, sc_bytes);
        }
    };

    if (chunks > 0) {
        load_w_chunk(0, 0);
    }
    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();

    if (tid < kBm) {
        const int r = m0 + tid;
        sh_x_outer[tid] = r < m ? x_outer[r] : 0.f;
    }

    const int x_row = tid >> 2;
    const int x_u = tid & 3;
    const int x_dst_off = sm89_input_offset(x_row, x_u);
    const bool x_v = (m0 + x_row) < m;
    const uint8_t* x_src = x_values + size_t(x_v ? (m0 + x_row) : 0) * k + x_u * 16;

    auto load_x_stage = [&](int s, int x_slot) {
        uint8_t* dst = smem + kXOff + x_slot * kXStageBytes + x_dst_off;
        cp_async16_ca(dst, x_src + size_t(s) * 64, x_v ? 16 : 0);
    };

    if (stages > 0) {
        load_x_stage(0, 0);
    }
    cp_async_commit();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            acc[j][v] = 0.f;
        }
    }

    const uint32_t smem0 = smem_addr(smem);
    const uint2* const table = reinterpret_cast<const uint2*>(smem + kTableOff);
    const int a_row = col0 + (lane % 8) + 8 * ((lane / 8) % 2);
    const int b_pair = (lane % 8) + 8 * (lane / 16);
    const int a_u = lane / 16;
    const int b_u_half = (lane / 8) % 2;
    const int group_shift = t < 2 ? 0 : 8;

    auto compute_sub = [&](int w_slot, int sub4, int x_slot) {
        const uint32_t w_addr =
            smem0 + uint32_t(w_slot * kWChunkBytes + sub4 * kWSubBytes);
        const uint32_t x_addr = smem0 + uint32_t(kXOff + x_slot * kXStageBytes);
        uint32_t r[4];
        ldmatrix_x4(r, w_addr + sm89_weight_offset(a_row, a_u));
        const uint32_t* sc_u32 =
            reinterpret_cast<const uint32_t*>(smem + kScaleOff + w_slot * kScaleSlotBytes);
        const uint32_t scale_words[2] = {sc_u32[(col0 + g) * 4 + sub4],
                                         sc_u32[(col0 + g + 8) * 4 + sub4]};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t a_rn[4];
            float row_scale[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t pair = scale_words[h] >> (16 * sub);
                const uint32_t field =
                    max(sm89_scale_field(pair & 0xffu), sm89_scale_field((pair >> 8) & 0xffu));
                const uint32_t sc = (pair >> group_shift) & 0x7fu;
                const uint32_t m_sig = (sc & 7u) | (sc >= 8u ? 8u : 0u);
                const uint32_t gap =
                    min(field - sm89_scale_field(sc), uint32_t(kSm89MaxSpread));
                uint32_t rn[2];
                sm89_decode_e2m1x8(r[2 * sub + h], table[m_sig * (kSm89MaxSpread + 1) + gap], rn);
                a_rn[h] = rn[0];
                a_rn[2 + h] = rn[1];
                row_scale[h] = __uint_as_float((field + 127u - 9u) << 23);
            }
            uint32_t b[2][4];
            ldmatrix_x4(b[0], x_addr + sm89_input_offset(b_pair, 2 * sub + b_u_half));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cur = q & 1;
                if (q + 1 < 4) {
                    ldmatrix_x4(b[cur ^ 1],
                                x_addr + sm89_input_offset(b_pair + 16 * (q + 1),
                                                           2 * sub + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    sm89_mma_fp8_f16_fma(acc[2 * q + h], a_rn, b[cur][2 * h], b[cur][2 * h + 1],
                                         row_scale[0], row_scale[1]);
                }
            }
        }
    };

    for (int g4 = 0; g4 < chunks; ++g4) {
        const int w_slot = g4 & 1;
        const int s_base = g4 * 4;
#pragma unroll
        for (int sub4 = 0; sub4 < 4; ++sub4) {
            const int s = s_base + sub4;
            if (s < stages) {
                cp_async_wait<0>();
                __syncthreads();
                const int x_slot = sub4 & 1;
                if (s + 1 < stages) {
                    load_x_stage(s + 1, x_slot ^ 1);
                }
                if (sub4 == 3 && g4 + 1 < chunks) {
                    // Commit next W chunk (started at sub4 == 2) together with next X[0].
                    cp_async_commit();
                } else {
                    cp_async_commit();
                    if (sub4 == 2 && g4 + 1 < chunks) {
                        // Start next 128 B/row W chunk early so it overlaps sub4 == 2 & 3.
                        load_w_chunk(g4 + 1, w_slot ^ 1);
                    }
                }
                compute_sub(w_slot, sub4, x_slot);
            }
        }
    }

    const int c0 = n0 + col0 + g;
    const int c1 = c0 + 8;
    const float sw0 = c0 < n ? global_scale[c0] : 0.f;
    const float sw1 = c1 < n ? global_scale[c1] : 0.f;

    cp_async_wait<0>();
    __syncthreads();

    if constexpr (!kArgmax) {
        // Stage BF16 `[64, 128]` into SMEM (padded stride 136 -> 17,408 B <= 27,520 B) for
        // coalesced global stores along `n`.
        constexpr int kOutStride = kBn + 8;
        auto* sh_out = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lr0 = 8 * j + 2 * t;
            const int lr1 = lr0 + 1;
            const float xo0 = sh_x_outer[lr0];
            const float xo1 = sh_x_outer[lr1];
            sh_out[lr0 * kOutStride + col0 + g] = __float2bfloat16_rn(acc[j][0] * (xo0 * sw0));
            sh_out[lr1 * kOutStride + col0 + g] = __float2bfloat16_rn(acc[j][1] * (xo1 * sw0));
            sh_out[lr0 * kOutStride + col0 + g + 8] = __float2bfloat16_rn(acc[j][2] * (xo0 * sw1));
            sh_out[lr1 * kOutStride + col0 + g + 8] = __float2bfloat16_rn(acc[j][3] * (xo1 * sw1));
        }
        __syncthreads();
        // 256 threads store 64 rows x 64 bf16x2 pairs = 4,096 pairs (16 pairs/thread).
        const int col_pair = (tid & 63) * 2;
        const int col_g = n0 + col_pair;
        const int r_base = tid >> 6;
        if (col_g < n) {
            const bool pair_ok = (col_g + 1) < n;
#pragma unroll
            for (int ri = 0; ri < 16; ++ri) {
                const int lr = r_base + ri * 4;
                const int row = m0 + lr;
                if (row < m) {
                    __nv_bfloat16* const dst = out + size_t(row) * ld + col_g;
                    if (pair_ok) {
                        *reinterpret_cast<__nv_bfloat162*>(dst) =
                            *reinterpret_cast<const __nv_bfloat162*>(sh_out + lr * kOutStride +
                                                                     col_pair);
                    } else {
                        dst[0] = sh_out[lr * kOutStride + col_pair];
                    }
                }
            }
        }
        return;
    }

    auto* sh_vals = reinterpret_cast<float*>(smem);
    auto* sh_idxs = reinterpret_cast<int*>(smem + kBm * 8 * sizeof(float));

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int lr0 = 8 * j + 2 * t;
        const int lr1 = lr0 + 1;
        const float xo0 = sh_x_outer[lr0];
        const float xo1 = sh_x_outer[lr1];

        float bv0 = -INFINITY;
        int bi0 = INT_MAX;
        float bv1 = -INFINITY;
        int bi1 = INT_MAX;
        if (c0 < n) {
            if (m0 + lr0 < m) {
                bv0 = __bfloat162float(__float2bfloat16_rn(acc[j][0] * (xo0 * sw0)));
                bi0 = c0;
            }
            if (m0 + lr1 < m) {
                bv1 = __bfloat162float(__float2bfloat16_rn(acc[j][1] * (xo1 * sw0)));
                bi1 = c0;
            }
        }
        if (c1 < n) {
            if (m0 + lr0 < m) {
                const float v = __bfloat162float(__float2bfloat16_rn(acc[j][2] * (xo0 * sw1)));
                if (argmax_better(v, c1, bv0, bi0)) {
                    bv0 = v;
                    bi0 = c1;
                }
            }
            if (m0 + lr1 < m) {
                const float v = __bfloat162float(__float2bfloat16_rn(acc[j][3] * (xo1 * sw1)));
                if (argmax_better(v, c1, bv1, bi1)) {
                    bv1 = v;
                    bi1 = c1;
                }
            }
        }
        // Reduce across the 8 `g` values (same `t`, 16 vocab columns owned by this warp).
#pragma unroll
        for (int offset = 4; offset <= 16; offset *= 2) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, offset);
            const int oi0 = __shfl_xor_sync(0xffffffffu, bi0, offset);
            if (argmax_better(ov0, oi0, bv0, bi0)) {
                bv0 = ov0;
                bi0 = oi0;
            }
            const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, offset);
            const int oi1 = __shfl_xor_sync(0xffffffffu, bi1, offset);
            if (argmax_better(ov1, oi1, bv1, bi1)) {
                bv1 = ov1;
                bi1 = oi1;
            }
        }
        if (g == 0) {
            sh_vals[lr0 * 8 + warp] = bv0;
            sh_idxs[lr0 * 8 + warp] = bi0;
            sh_vals[lr1 * 8 + warp] = bv1;
            sh_idxs[lr1 * 8 + warp] = bi1;
        }
    }
    __syncthreads();
    if (tid < kBm) {
        const int row = m0 + tid;
        if (row < m) {
            float best_v = sh_vals[tid * 8 + 0];
            int best_i = sh_idxs[tid * 8 + 0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float ov = sh_vals[tid * 8 + w];
                const int oi = sh_idxs[tid * 8 + w];
                if (argmax_better(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            const size_t dst = size_t(row) * tiles_n + n_tile;
            partial_vals[dst] = best_v;
            partial_idxs[dst] = best_i;
        }
    }
#else
    constexpr int kBm = 64;
    constexpr int kBn = 128;
    constexpr int kBk = 128;
    constexpr int kWarpsN = 4;
    constexpr int kMi = 2;
    constexpr int kNi = 4;
    constexpr int kStages = 3;
    constexpr int kAValBytes = kBm * (kBk / 2);      // 4,096
    constexpr int kBValBytes = kBn * (kBk / 2);      // 8,192
    constexpr int kAScaleBytes = kBm * (kBk / 16);   // 512
    constexpr int kBScaleBytes = kBn * (kBk / 16);   // 1,024
    constexpr int kStageBytes = kAValBytes + kBValBytes + kAScaleBytes + kBScaleBytes;  // 13,824

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float sh_x_outer[kBm];

    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int g = lane / 4;
    const int t = lane % 4;

    const int tiles_n = (n + kBn - 1) / kBn;
    const int m_tile = int(blockIdx.x) / tiles_n;
    const int n_tile = int(blockIdx.x) - m_tile * tiles_n;
    const int m0 = m_tile * kBm;
    const int n0 = n_tile * kBn;
    const int stages = k / kBk;

    const size_t val_row_bytes = size_t(k / 2);
    const size_t sc_row_bytes = size_t(k / 16);
    const uint64_t policy = evict_first_policy();

    const int copy_row = tid >> 2;
    const int copy_u = tid & 3;
    const int copy_dst = q_offset(copy_row, copy_u);

    const int b_row0 = n0 + copy_row;
    const int b_row1 = n0 + copy_row + 64;
    const bool b_v0 = b_row0 < n;
    const bool b_v1 = b_row1 < n;
    const uint8_t* b_src0 = weight + size_t(b_v0 ? b_row0 : 0) * val_row_bytes + copy_u * 16;
    const uint8_t* b_src1 = weight + size_t(b_v1 ? b_row1 : 0) * val_row_bytes + copy_u * 16;

    const bool b_sc_lane = tid >= 64 && tid < 192;
    const int b_sc_row = n0 + (tid - 64);
    const bool b_sc_v = b_sc_lane && (b_sc_row < n);
    const uint8_t* b_sc_src = scales + size_t(b_sc_v ? b_sc_row : 0) * sc_row_bytes;

    auto load_b = [&](int s, int st) {
        uint8_t* base = smem + st * kStageBytes;
        const size_t v_off = size_t(s) * 64;
        cp_async16_evict_first(base + kAValBytes + copy_dst, b_src0 + v_off, b_v0 ? 16 : 0, policy);
        cp_async16_evict_first(base + kAValBytes + 4096 + copy_dst, b_src1 + v_off, b_v1 ? 16 : 0,
                               policy);
        if (b_sc_lane) {
            cp_async8_ca(base + kAValBytes + kBValBytes + kAScaleBytes + (tid - 64) * 8,
                         b_sc_src + size_t(s) * 8, b_sc_v ? 8 : 0);
        }
    };

    // Preload stage 0 of read-only weights & scales before waiting on `quantize_nvfp4_acts`.
    if (stages > 0) {
        load_b(0, 0);
    }

    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();

    if (tid < kBm) {
        const int r = m0 + tid;
        sh_x_outer[tid] = r < m ? x_outer[r] : 0.f;
    }

    const int a_row_g = m0 + copy_row;
    const bool a_v = a_row_g < m;
    const uint8_t* a_src = x_values + size_t(a_v ? a_row_g : 0) * val_row_bytes + copy_u * 16;
    const bool a_sc_lane = tid < kBm;
    const int a_sc_row = m0 + tid;
    const bool a_sc_v = a_sc_lane && (a_sc_row < m);
    const uint8_t* a_sc_src = x_scales + size_t(a_sc_v ? a_sc_row : 0) * sc_row_bytes;

    auto load_a = [&](int s, int st) {
        uint8_t* base = smem + st * kStageBytes;
        cp_async16_ca(base + copy_dst, a_src + size_t(s) * 64, a_v ? 16 : 0);
        if (a_sc_lane) {
            cp_async8_ca(base + kAValBytes + kBValBytes + tid * 8, a_sc_src + size_t(s) * 8,
                         a_sc_v ? 8 : 0);
        }
    };

    if (stages > 0) {
        load_a(0, 0);
    }
    cp_async_commit();
    if (stages > 1) {
        load_b(1, 1);
        load_a(1, 1);
    }
    cp_async_commit();

    const int a_ld_row0 = wm * 32 + (lane % 8) + 8 * ((lane / 8) % 2);
    const int b_ld_row0 = wn * 32 + (lane % 8) + 8 * (lane / 16);
    const int a_sc_idx0 = wm * 32 + g + 8 * (t & 1);
    const int b_sc_idx0 = wn * 32 + g;
    const int a_ld_u_half = lane / 16;
    const int b_ld_u_half = (lane / 8) % 2;

    float acc[kMi][kNi][4];
#pragma unroll
    for (int mi = 0; mi < kMi; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNi; ++ni)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc[mi][ni][v] = 0.f;
            }

    const uint32_t smem0 = smem_addr(smem);
    for (int s0 = 0; s0 < stages; s0 += kStages) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            const int s = s0 + st;
            if (s < stages) {
                cp_async_wait<kStages - 2>();
                __syncthreads();
                const int next_s = s + kStages - 1;
                if (next_s < stages) {
                    const int next_st = (st + kStages - 1) % kStages;
                    load_b(next_s, next_st);
                    load_a(next_s, next_st);
                }
                cp_async_commit();

                const uint32_t st_addr = smem0 + uint32_t(st * kStageBytes);
                const uint32_t a_addr = st_addr;
                const uint32_t b_addr = st_addr + kAValBytes;
                const auto* a_sc_u32 = reinterpret_cast<const uint32_t*>(
                    smem + st * kStageBytes + kAValBytes + kBValBytes);
                const auto* b_sc_u32 = reinterpret_cast<const uint32_t*>(
                    smem + st * kStageBytes + kAValBytes + kBValBytes + kAScaleBytes);

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    uint32_t a[kMi][4];
                    uint32_t sa[kMi];
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        ldmatrix_x4(a[mi], a_addr + q_offset(a_ld_row0 + 16 * mi,
                                                             2 * sub + a_ld_u_half));
                        sa[mi] = a_sc_u32[(a_sc_idx0 + 16 * mi) * 2 + sub];
                    }
                    uint32_t b[2][4];
                    uint32_t sb[kNi];
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        ldmatrix_x4(b[q], b_addr + q_offset(b_ld_row0 + 16 * q,
                                                            2 * sub + b_ld_u_half));
                    }
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        sb[ni] = b_sc_u32[(b_sc_idx0 + 8 * ni) * 2 + sub];
                    }
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int ni = 2 * q + h;
#pragma unroll
                            for (int mi = 0; mi < kMi; ++mi) {
                                mma_fp4_t0(acc[mi][ni], a[mi], b[q][2 * h], b[q][2 * h + 1],
                                           sa[mi], sb[ni]);
                            }
                        }
                    }
                }
            }
        }
    }

    float s0_w[kNi];
    float s1_w[kNi];
#pragma unroll
    for (int ni = 0; ni < kNi; ++ni) {
        const int col = n0 + wn * 32 + ni * 8 + 2 * t;
        if (col < n) {
            if (col + 1 < n) {
                const float2 s2 = *reinterpret_cast<const float2*>(global_scale + col);
                s0_w[ni] = s2.x;
                s1_w[ni] = s2.y;
            } else {
                s0_w[ni] = global_scale[col];
                s1_w[ni] = 0.f;
            }
        } else {
            s0_w[ni] = 0.f;
            s1_w[ni] = 0.f;
        }
    }

    if constexpr (!kArgmax) {
        cp_async_wait<0>();
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int local_row = wm * 32 + mi * 16 + g + 8 * h;
                const int row = m0 + local_row;
                if (row < m) {
                    const float xo = sh_x_outer[local_row];
                    __nv_bfloat16* const dst = out + size_t(row) * ld;
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        const int col = n0 + wn * 32 + ni * 8 + 2 * t;
                        if (col < n) {
                            const float v0 = acc[mi][ni][2 * h] * (xo * s0_w[ni]);
                            if (col + 1 < n) {
                                const float v1 = acc[mi][ni][2 * h + 1] * (xo * s1_w[ni]);
                                *reinterpret_cast<__nv_bfloat162*>(dst + col) =
                                    __floats2bfloat162_rn(v0, v1);
                            } else {
                                dst[col] = __float2bfloat16_rn(v0);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Drain any final async group before reusing SMEM for tile-argmax reduction.
    cp_async_wait<0>();
    __syncthreads();

    auto* sh_vals = reinterpret_cast<float*>(smem);
    auto* sh_idxs = reinterpret_cast<int*>(smem + kBm * kWarpsN * sizeof(float));

#pragma unroll
    for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int local_row = wm * 32 + mi * 16 + g + 8 * h;
            const int row = m0 + local_row;
            float best_v = -INFINITY;
            int best_i = INT_MAX;
            if (row < m) {
                const float xo = sh_x_outer[local_row];
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    const int col = n0 + wn * 32 + ni * 8 + 2 * t;
                    if (col < n) {
                        const float v0 = __bfloat162float(
                            __float2bfloat16_rn(acc[mi][ni][2 * h] * (xo * s0_w[ni])));
                        if (argmax_better(v0, col, best_v, best_i)) {
                            best_v = v0;
                            best_i = col;
                        }
                        if (col + 1 < n) {
                            const float v1 = __bfloat162float(
                                __float2bfloat16_rn(acc[mi][ni][2 * h + 1] * (xo * s1_w[ni])));
                            if (argmax_better(v1, col + 1, best_v, best_i)) {
                                best_v = v1;
                                best_i = col + 1;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int offset = 1; offset <= 2; offset *= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
                if (argmax_better(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (t == 0) {
                sh_vals[local_row * kWarpsN + wn] = best_v;
                sh_idxs[local_row * kWarpsN + wn] = best_i;
            }
        }
    }
    __syncthreads();
    if (tid < kBm) {
        const int row = m0 + tid;
        if (row < m) {
            float best_v = sh_vals[tid * kWarpsN + 0];
            int best_i = sh_idxs[tid * kWarpsN + 0];
#pragma unroll
            for (int w = 1; w < kWarpsN; ++w) {
                const float ov = sh_vals[tid * kWarpsN + w];
                const int oi = sh_idxs[tid * kWarpsN + w];
                if (argmax_better(ov, oi, best_v, best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            const size_t dst = size_t(row) * tiles_n + n_tile;
            partial_vals[dst] = best_v;
            partial_idxs[dst] = best_i;
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_nvfp4_64x128_argmax(const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
                         const float* __restrict__ global_scale, const uint8_t* x_values,
                         const uint8_t* x_scales, const float* x_outer,
                         float* __restrict__ partial_vals, int* __restrict__ partial_idxs, int m,
                         int vocab, int k, int pdl) {
    gemm_nvfp4_64x128_impl<true>(weight, scales, global_scale, x_values, x_scales, x_outer, nullptr,
                                 partial_vals, partial_idxs, m, vocab, 0, k, pdl);
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_nvfp4_64x128(const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
                  const float* __restrict__ global_scale, const uint8_t* x_values,
                  const uint8_t* x_scales, const float* x_outer, __nv_bfloat16* __restrict__ out,
                  int m, int n, int ld, int k, int pdl) {
    gemm_nvfp4_64x128_impl<false>(weight, scales, global_scale, x_values, x_scales, x_outer, out,
                                  nullptr, nullptr, m, n, ld, k, pdl);
}
