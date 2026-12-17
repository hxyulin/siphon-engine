// Fast native INT8 dense operators included from `linear.cu`:
// - `int8_quantize_rows_{w1,w4}`: single-pass register-cached BF16 -> per-row symmetric INT8
//   quantizer (`[-127, 127]`, F32 scale) reading global BF16 input once for all `K <= 8192`.
// - `int8_gemm_tc_{128x128,64x128,64x64}`: 3-stage 1-barrier `cp.async.cg` + XOR-swizzled
//   `ldmatrix.x4` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with fused
//   `x_scale[m] * scales[n]` vectorized BF16 epilogue.
// - `int8_gemv_1row_{l16_r2,l32_w4,s8,s2,wide8,wide32}`: multi-segment (1..=4) B=1 `dp4a` GEMV
//   with adaptive SM occupancy (1-32 rows/CTA), `L2::evict_first` weight streaming, Blackwell
//   PDL weight preloading before `pdl_wait()`, and single-pass BF16->INT8 SMEM quantization.
// - `int8_lm_head_argmax_1row`: persistent-wave B=1 K=2048 INT8 `dp4a` LM head + argmax with
//   PDL preload and 1x SMEM quantization per resident CTA.
// - `int8_rows_dp4a_{s8,s2,wide}`: multi-segment (1..=4) small-M (`m = 1..=15`) `dp4a` rows
//   with adaptive CTA occupancy, `L2::evict_first`, and PDL weight preloading.

#pragma once

#include <cuda_bf16.h>
#include <cfloat>
#include <cstdint>

#include "arch.cuh"
#include "pdl.cuh"
#include "ptx_common.cuh"

namespace linear_int8 {

using siphon_ptx::evict_first_policy;

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v, int width = 32) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        if (off < width) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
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

__device__ __forceinline__ uint4 ld_w_evict_u4(const void* p, uint64_t policy) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ int32_t dot16_dp4a(uint4 wv, uint4 xv, int32_t acc) {
    acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc);
    acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc);
    acc = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc);
    acc = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc);
    return acc;
}

// Quantize BF16 `x[0..k]` to `x_q[0..k]` in SMEM, caching up to 4 uint4s per thread in registers
// so `k <= 8192` reads global `x` only ONCE instead of twice.
template <int kThreads>
__device__ __forceinline__ float quantize_x_1row_to_smem(const __nv_bfloat16* x, int8_t* x_q,
                                                         float* warp_buf, int k) {
    constexpr int kWarps = kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec8 = k >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint2* dst_u2 = reinterpret_cast<uint2*>(x_q);

    uint4 cached[4];
    float amax = 0.0f;
    if (vec8 <= 4 * kThreads) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * kThreads + tid;
            if (idx < vec8) {
                const uint4 v = x_u4[idx];
                cached[r] = v;
                amax = fmaxf(amax, fabsf(bf16_lo(v.x)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.x)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.y)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.y)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.z)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.z)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.w)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.w)));
            }
        }
    } else {
        for (int idx = tid; idx < vec8; idx += kThreads) {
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
    }
    amax = warp_max_f32(amax);
    if (lane == 0) warp_buf[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < kWarps) ? warp_buf[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) warp_buf[0] = m;
    }
    __syncthreads();
    const float row_max = warp_buf[0];
    const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
    const float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (vec8 <= 4 * kThreads) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = r * kThreads + tid;
            if (idx < vec8) {
                const uint4 v = cached[r];
                dst_u2[idx] = make_uint2(quant4_bf16_to_i8x4(v.x, v.y, inv),
                                         quant4_bf16_to_i8x4(v.z, v.w, inv));
            }
        }
    } else {
        for (int idx = tid; idx < vec8; idx += kThreads) {
            const uint4 v = x_u4[idx];
            dst_u2[idx] = make_uint2(quant4_bf16_to_i8x4(v.x, v.y, inv),
                                     quant4_bf16_to_i8x4(v.z, v.w, inv));
        }
    }
    __syncthreads();
    return scale;
}

// ===========================================================================
// 0. Single-pass register-cached BF16 -> per-row symmetric INT8 quantizer
// ===========================================================================
// `kWarpsPerRow = 1` (8 rows/CTA, caches up to 4 uint4s = 1024 BF16 elems per row in regs)
// `kWarpsPerRow = 4` (2 rows/CTA, caches up to 8 uint4s = 8192 BF16 elems per row in regs)
template <int kWarpsPerRow, int kMaxRegVecs>
__device__ __forceinline__ void int8_quantize_rows_impl(const __nv_bfloat16* __restrict__ src,
                                                        int8_t* __restrict__ dst_q,
                                                        float* __restrict__ dst_scale, int rows,
                                                        int k) {
    constexpr int kRowsPerCta = 8 / kWarpsPerRow;
    constexpr int kThreadsPerRow = kWarpsPerRow * 32;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_row = warp / kWarpsPerRow;
    const int sub_warp = warp % kWarpsPerRow;
    const int sub = sub_warp * 32 + lane;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + local_row;
    const bool live = (row < rows);

    const int vec8 = k >> 3;
    const uint4* src_u4 =
        reinterpret_cast<const uint4*>(src) + static_cast<uint64_t>(live ? row : 0) * vec8;
    uint2* dst_u2 =
        reinterpret_cast<uint2*>(dst_q) + static_cast<uint64_t>(live ? row : 0) * vec8;

    uint4 reg_v[kMaxRegVecs];
    float amax = 0.0f;
    const bool fits_regs = (vec8 <= kMaxRegVecs * kThreadsPerRow);
    if (fits_regs) {
#pragma unroll
        for (int r = 0; r < kMaxRegVecs; ++r) {
            const int idx = r * kThreadsPerRow + sub;
            if (live && idx < vec8) {
                const uint4 v = src_u4[idx];
                reg_v[r] = v;
                amax = fmaxf(amax, fabsf(bf16_lo(v.x)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.x)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.y)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.y)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.z)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.z)));
                amax = fmaxf(amax, fabsf(bf16_lo(v.w)));
                amax = fmaxf(amax, fabsf(bf16_hi(v.w)));
            }
        }
    } else if (live) {
        for (int idx = sub; idx < vec8; idx += kThreadsPerRow) {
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
    }
    amax = warp_max_f32(amax);
    if constexpr (kWarpsPerRow > 1) {
        __shared__ float smem_max[kRowsPerCta][kWarpsPerRow];
        if (lane == 0) smem_max[local_row][sub_warp] = amax;
        __syncthreads();
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsPerRow; ++w) {
            m = fmaxf(m, smem_max[local_row][w]);
        }
        amax = m;
    }
    if (!live) return;
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (sub == 0) dst_scale[row] = scale;

    if (fits_regs) {
#pragma unroll
        for (int r = 0; r < kMaxRegVecs; ++r) {
            const int idx = r * kThreadsPerRow + sub;
            if (idx < vec8) {
                const uint4 v = reg_v[r];
                dst_u2[idx] = make_uint2(quant4_bf16_to_i8x4(v.x, v.y, inv),
                                         quant4_bf16_to_i8x4(v.z, v.w, inv));
            }
        }
    } else {
        for (int idx = sub; idx < vec8; idx += kThreadsPerRow) {
            const uint4 v = src_u4[idx];
            dst_u2[idx] = make_uint2(quant4_bf16_to_i8x4(v.x, v.y, inv),
                                     quant4_bf16_to_i8x4(v.z, v.w, inv));
        }
    }
}

// ===========================================================================
// 1. High-throughput INT8 Tensor Core GEMM (3-stage 1-barrier cp.async + ldmatrix.x4)
// ===========================================================================
// Swizzle 16-byte chunk `c` (0..3) of 64-byte row `r` for 0 bank conflicts on both
// `cp.async.cg` and `ldmatrix.x4.m8n8.shared.b16`.
__device__ __forceinline__ int swizzle_64(int row, int chunk) {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

template <int kTileM, int kTileN, int kWarpM, int kWarpN, int kStages>
__device__ __forceinline__ void int8_gemm_tc_impl(const int8_t* __restrict__ x_q,
                                                  const float* __restrict__ x_scale,
                                                  const int8_t* __restrict__ weight,
                                                  const float* __restrict__ scales,
                                                  __nv_bfloat16* __restrict__ out, int m, int n,
                                                  int k, uint8_t* dyn_smem) {
    constexpr int kTileK = 64;
    constexpr int kWarpsM = kTileM / kWarpM;
    constexpr int kWarpsN = kTileN / kWarpN;
    constexpr int kThreads = kWarpsM * kWarpsN * 32;
    constexpr int kSubM = kWarpM / 16;
    constexpr int kSubN = kWarpN / 8;
    static_assert(kStages == 3, "1-barrier pipeline assumes 3 stages");
    static_assert(kSubN % 2 == 0, "kSubN must be even for paired ldmatrix.x4 B loads");
    constexpr int kAVecs = (kTileM * kTileK) / 16;
    constexpr int kBVecs = (kTileN * kTileK) / 16;
    static_assert(kAVecs % kThreads == 0 && kBVecs % kThreads == 0, "exact thread cover");

    uint8_t* smem_a = dyn_smem;
    uint8_t* smem_b = dyn_smem + kStages * kTileM * kTileK;

    // 8-row CTA group swizzle for L2 locality on large prefill GEMMs.
    constexpr int kGroupM = 8;
    const int grid_m = static_cast<int>(gridDim.y);
    const int grid_n = static_cast<int>(gridDim.x);
    const int linear = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kGroupM * grid_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * kGroupM;
    const int gm = min(grid_m - first_m, kGroupM);
    const int rem = linear - group_id * group_size;
    const int tile_m0 = (first_m + (rem % gm)) * kTileM;
    const int tile_n0 = (rem / gm) * kTileN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int g = lane >> 2;
    const int t = lane & 3;

    auto load_stage = [&](int stage, int k0) {
        uint8_t* dst_a = smem_a + stage * (kTileM * kTileK);
        uint8_t* dst_b = smem_b + stage * (kTileN * kTileK);
#pragma unroll
        for (int it = 0; it < kAVecs / kThreads; ++it) {
            const int v = it * kThreads + tid;
            const int r = v >> 2;
            const int c = v & 3;
            const int gr = tile_m0 + r;
            const bool valid = (gr < m);
            const uint32_t dst =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst_a + swizzle_64(r, c)));
            const int8_t* src =
                valid ? (x_q + static_cast<uint64_t>(gr) * k + k0 + (c << 4)) : x_q;
            const int sz = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :
                         : "r"(dst), "l"(src), "r"(sz)
                         : "memory");
        }
#pragma unroll
        for (int it = 0; it < kBVecs / kThreads; ++it) {
            const int v = it * kThreads + tid;
            const int r = v >> 2;
            const int c = v & 3;
            const int gr = tile_n0 + r;
            const bool valid = (gr < n);
            const uint32_t dst =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst_b + swizzle_64(r, c)));
            const int8_t* src =
                valid ? (weight + static_cast<uint64_t>(gr) * k + k0 + (c << 4)) : weight;
            const int sz = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :
                         : "r"(dst), "l"(src), "r"(sz)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int32_t acc[kSubM][kSubN][4];
#pragma unroll
    for (int mi = 0; mi < kSubM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kSubN; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    const int num_k = k / kTileK;
    if (num_k <= 0) return;

    // Prologue: enqueue stages 0 and 1 (2 groups in flight; stage 2 is free).
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < num_k) {
            load_stage(s, s * kTileK);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }

    // Main loop: 1 `__syncthreads()` per K=64 stage.
    // Waiting to 1 group guarantees `cur = kt % 3` is complete; `__syncthreads()` guarantees both
    // visibility of `cur` AND completion of all reads from `(kt - 1) % 3 == (kt + 2) % 3`, so
    // `load_stage((kt + 2) % 3)` safely overlaps 100% with the 32 MMAs on `cur`.
    for (int kt = 0; kt < num_k; ++kt) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const int cur = kt % 3;
        const int next_kt = kt + 2;
        if (next_kt < num_k) {
            load_stage(next_kt % 3, next_kt * kTileK);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint8_t* sa = smem_a + cur * (kTileM * kTileK);
        const uint8_t* sb = smem_b + cur * (kTileN * kTileK);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks * 2;
            uint32_t a_frag[kSubM][4];
#pragma unroll
            for (int mi = 0; mi < kSubM; ++mi) {
                const int a_r = warp_m * kWarpM + mi * 16 + (lane & 15);
                const int a_c = c0 + (lane >> 4);
                const uint32_t a_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(sa + swizzle_64(a_r, a_c)));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]), "=r"(a_frag[mi][2]),
                               "=r"(a_frag[mi][3])
                             : "r"(a_addr));
            }
#pragma unroll
            for (int np = 0; np < kSubN / 2; ++np) {
                const int ni0 = np * 2;
                const int b_r = warp_n * kWarpN + ni0 * 8 + ((lane >> 4) << 3) + (lane & 7);
                const int b_c = c0 + ((lane >> 3) & 1);
                const uint32_t b_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(sb + swizzle_64(b_r, b_c)));
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                             : "r"(b_addr));
#pragma unroll
                for (int mi = 0; mi < kSubM; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(acc[mi][ni0][0]), "+r"(acc[mi][ni0][1]), "+r"(acc[mi][ni0][2]),
                          "+r"(acc[mi][ni0][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]),
                          "r"(a_frag[mi][3]), "r"(b0), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(acc[mi][ni0 + 1][0]), "+r"(acc[mi][ni0 + 1][1]),
                          "+r"(acc[mi][ni0 + 1][2]), "+r"(acc[mi][ni0 + 1][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]),
                          "r"(a_frag[mi][3]), "r"(b2), "r"(b3));
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    // Preload N-scales for this warp's columns (each lane owns 2 adjacent columns per ni).
    float sb0_arr[kSubN];
    float sb1_arr[kSubN];
#pragma unroll
    for (int ni = 0; ni < kSubN; ++ni) {
        const int c0 = tile_n0 + warp_n * kWarpN + ni * 8 + t * 2;
        sb0_arr[ni] = (c0 < n) ? __ldg(&scales[c0]) : 0.0f;
        sb1_arr[ni] = (c0 + 1 < n) ? __ldg(&scales[c0 + 1]) : 0.0f;
    }

#pragma unroll
    for (int mi = 0; mi < kSubM; ++mi) {
        const int r0 = tile_m0 + warp_m * kWarpM + mi * 16 + g;
        const int r1 = r0 + 8;
        const float sa0 = (r0 < m) ? x_scale[r0] : 0.0f;
        const float sa1 = (r1 < m) ? x_scale[r1] : 0.0f;
        const bool even_n = (n & 1) == 0;
#pragma unroll
        for (int ni = 0; ni < kSubN; ++ni) {
            const int c0 = tile_n0 + warp_n * kWarpN + ni * 8 + t * 2;
            const float sb0 = sb0_arr[ni];
            const float sb1 = sb1_arr[ni];
            if (r0 < m && c0 < n) {
                const float v0 = static_cast<float>(acc[mi][ni][0]) * (sa0 * sb0);
                if (c0 + 1 < n) {
                    const float v1 = static_cast<float>(acc[mi][ni][1]) * (sa0 * sb1);
                    if (even_n) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out + static_cast<uint64_t>(r0) * n + c0) =
                            __floats2bfloat162_rn(v0, v1);
                    } else {
                        out[static_cast<uint64_t>(r0) * n + c0] = __float2bfloat16_rn(v0);
                        out[static_cast<uint64_t>(r0) * n + c0 + 1] = __float2bfloat16_rn(v1);
                    }
                } else {
                    out[static_cast<uint64_t>(r0) * n + c0] = __float2bfloat16_rn(v0);
                }
            }
            if (r1 < m && c0 < n) {
                const float v2 = static_cast<float>(acc[mi][ni][2]) * (sa1 * sb0);
                if (c0 + 1 < n) {
                    const float v3 = static_cast<float>(acc[mi][ni][3]) * (sa1 * sb1);
                    if (even_n) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            out + static_cast<uint64_t>(r1) * n + c0) =
                            __floats2bfloat162_rn(v2, v3);
                    } else {
                        out[static_cast<uint64_t>(r1) * n + c0] = __float2bfloat16_rn(v2);
                        out[static_cast<uint64_t>(r1) * n + c0 + 1] = __float2bfloat16_rn(v3);
                    }
                } else {
                    out[static_cast<uint64_t>(r1) * n + c0] = __float2bfloat16_rn(v2);
                }
            }
        }
    }
}

// ===========================================================================
// 2. Adaptive PDL Multi-Segment B=1 INT8 dp4a GEMV (with R rows/subgroup reuse)
// ===========================================================================
// L lanes x S warps compute `R` consecutive output rows per subgroup, sharing each `xq_u4`
// SMEM load across all `R` rows (`R = 1` for split/small-N, `R = 2` for K=256, `R = 4` for
// large-N `N > 4096` -> 4x fewer redundant `x` quantizations and SMEM reads).
// NOTE: `pdl_wait()` runs after weight preload; `pdl_trigger()` is NOT called early before
// output store so downstream Qwen4 kernels with pre-wait reads never race or contend for SMs.
template <int L, int S, int kWarps, int R, int kPreload>
__device__ __forceinline__ void int8_gemv_1row_impl(
    const __nv_bfloat16* x, const int8_t* weight0, const float* s0, __nv_bfloat16* o0, int n0,
    const int8_t* weight1, const float* s1, __nv_bfloat16* o1, int n1, const int8_t* weight2,
    const float* s2, __nv_bfloat16* o2, int n2, const int8_t* weight3, const float* s3,
    __nv_bfloat16* o3, int n3, int num_segs, int k, int pdl, int8_t* smem_x_q) {
    constexpr int kThreads = kWarps * 32;
    constexpr int kSubgroupsPerWarp = 32 / L;
    constexpr int kRowsPerCta = (kWarps / S) * kSubgroupsPerWarp * R;
    constexpr int kStride = S * L;
    static_assert(kWarps % S == 0 && 32 % L == 0, "divisible geometry");
    static_assert(S == 1 || R == 1, "R > 1 only used when S == 1");

    int cta = static_cast<int>(blockIdx.x);
    int n_rows = n0;
    const int8_t* w_base = weight0;
    const float* s_base = s0;
    __nv_bfloat16* o_base = o0;
    const int b0 = (n0 + kRowsPerCta - 1) / kRowsPerCta;
    if (cta >= b0 && num_segs > 1) {
        cta -= b0;
        n_rows = n1;
        w_base = weight1;
        s_base = s1;
        o_base = o1;
        const int b1 = (n1 + kRowsPerCta - 1) / kRowsPerCta;
        if (cta >= b1 && num_segs > 2) {
            cta -= b1;
            n_rows = n2;
            w_base = weight2;
            s_base = s2;
            o_base = o2;
            const int b2 = (n2 + kRowsPerCta - 1) / kRowsPerCta;
            if (cta >= b2 && num_segs > 3) {
                cta -= b2;
                n_rows = n3;
                w_base = weight3;
                s_base = s3;
                o_base = o3;
            }
        }
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub = (warp % S) * L + (lane % L);
    const int base_row = cta * kRowsPerCta + ((warp / S) * kSubgroupsPerWarp + (lane / L)) * R;
    const int vec16 = k >> 4;
    const uint64_t policy = evict_first_policy();

    // Preload read-only weights before `pdl_wait()` so DRAM latency overlaps upstream kernels.
    uint4 wv[R][kPreload];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = base_row + r;
        const bool live = row < n_rows;
        const int8_t* w_row = w_base + static_cast<uint64_t>(live ? row : 0) * k;
#pragma unroll
        for (int v = 0; v < kPreload; ++v) {
            const int idx = v * kStride + sub;
            if (live && idx < vec16) {
                wv[r][v] = ld_w_evict_u4(w_row + (idx << 4), policy);
            } else {
                wv[r][v] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    if (pdl) {
        pdl_wait();
    }

    __shared__ float warp_buf[kWarps];
    const float x_scale = quantize_x_1row_to_smem<kThreads>(x, smem_x_q, warp_buf, k);
    const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);

    int32_t acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0;
    }
#pragma unroll
    for (int v = 0; v < kPreload; ++v) {
        const int idx = v * kStride + sub;
        if (idx < vec16) {
            const uint4 xv = xq_u4[idx];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (base_row + r < n_rows) {
                    acc[r] = dot16_dp4a(wv[r][v], xv, acc[r]);
                }
            }
        }
    }
    for (int base = kPreload * kStride; base < vec16; base += kPreload * kStride) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = base_row + r;
            const bool live = row < n_rows;
            const int8_t* w_row = w_base + static_cast<uint64_t>(live ? row : 0) * k;
#pragma unroll
            for (int v = 0; v < kPreload; ++v) {
                const int idx = base + v * kStride + sub;
                if (live && idx < vec16) {
                    wv[r][v] = ld_w_evict_u4(w_row + (idx << 4), policy);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < kPreload; ++v) {
            const int idx = base + v * kStride + sub;
            if (idx < vec16) {
                const uint4 xv = xq_u4[idx];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (base_row + r < n_rows) {
                        acc[r] = dot16_dp4a(wv[r][v], xv, acc[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = warp_sum_i32(acc[r], L);
    }
    if constexpr (S > 1) {
        __shared__ int32_t partial[kWarps][kSubgroupsPerWarp];
        if ((lane % L) == 0) {
            partial[warp][lane / L] = acc[0];
        }
        __syncthreads();
        if (base_row < n_rows && (warp % S) == 0 && (lane % L) == 0) {
            int32_t total = acc[0];
#pragma unroll
            for (int w = 1; w < S; ++w) {
                total += partial[warp + w][lane / L];
            }
            o_base[base_row] =
                __float2bfloat16_rn(static_cast<float>(total) * (x_scale * s_base[base_row]));
        }
    } else {
        if ((lane % L) == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = base_row + r;
                if (row < n_rows) {
                    o_base[row] =
                        __float2bfloat16_rn(static_cast<float>(acc[r]) * (x_scale * s_base[row]));
                }
            }
        }
    }
}

// ===========================================================================
// 3. Adaptive PDL Multi-Segment small-M INT8 dp4a Rows (`m = 1..=15`)
// ===========================================================================
template <int S, int kWarps, int kPreload>
__device__ __forceinline__ void int8_rows_dp4a_impl(
    const int8_t* x_q, const float* x_scale, const int8_t* weight0, const float* s0,
    __nv_bfloat16* o0, int n0, const int8_t* weight1, const float* s1, __nv_bfloat16* o1, int n1,
    const int8_t* weight2, const float* s2, __nv_bfloat16* o2, int n2, const int8_t* weight3,
    const float* s3, __nv_bfloat16* o3, int n3, int num_segs, int m, int k, int pdl) {
    constexpr int kRowsPerCta = kWarps / S;
    constexpr int kStride = S * 32;
    static_assert(kWarps % S == 0, "kWarps divisible by S");

    int cta = static_cast<int>(blockIdx.x);
    int n_rows = n0;
    const int8_t* w_base = weight0;
    const float* s_base = s0;
    __nv_bfloat16* o_base = o0;
    const int b0_cnt = (n0 + kRowsPerCta - 1) / kRowsPerCta;
    if (cta >= b0_cnt && num_segs > 1) {
        cta -= b0_cnt;
        n_rows = n1;
        w_base = weight1;
        s_base = s1;
        o_base = o1;
        const int b1_cnt = (n1 + kRowsPerCta - 1) / kRowsPerCta;
        if (cta >= b1_cnt && num_segs > 2) {
            cta -= b1_cnt;
            n_rows = n2;
            w_base = weight2;
            s_base = s2;
            o_base = o2;
            const int b2_cnt = (n2 + kRowsPerCta - 1) / kRowsPerCta;
            if (cta >= b2_cnt && num_segs > 3) {
                cta -= b2_cnt;
                n_rows = n3;
                w_base = weight3;
                s_base = s3;
                o_base = o3;
            }
        }
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_row = warp / S;
    const int sub_warp = warp % S;
    const int sub = sub_warp * 32 + lane;
    const int row = cta * kRowsPerCta + local_row;
    const bool live = row < n_rows;
    const int vec16 = k >> 4;
    const int8_t* w_row = w_base + static_cast<uint64_t>(live ? row : 0) * k;
    const uint64_t policy = evict_first_policy();

    uint4 wv[kPreload];
#pragma unroll
    for (int v = 0; v < kPreload; ++v) {
        const int idx = v * kStride + sub;
        if (live && idx < vec16) {
            wv[v] = ld_w_evict_u4(w_row + (idx << 4), policy);
        } else {
            wv[v] = make_uint4(0, 0, 0, 0);
        }
    }
    if (pdl) {
        pdl_wait();
    }

    const float w_sc = live ? s_base[row] : 0.0f;
    __shared__ int32_t red[kRowsPerCta][S][8];

    const bool fits_regs = (vec16 <= kPreload * kStride);
    for (int mb = 0; mb < m; mb += 8) {
        const int sub_m = min(8, m - mb);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (fits_regs) {
#pragma unroll
            for (int v = 0; v < kPreload; ++v) {
                const int idx = v * kStride + sub;
                if (live && idx < vec16) {
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        if (b < sub_m) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(
                                x_q + static_cast<uint64_t>(mb + b) * k + (idx << 4));
                            acc[b] = dot16_dp4a(wv[v], xv, acc[b]);
                        }
                    }
                }
            }
        } else {
            for (int idx = sub; idx < vec16; idx += kStride) {
                const uint4 cur_w =
                    live ? ld_w_evict_u4(w_row + (idx << 4), policy) : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < sub_m) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            x_q + static_cast<uint64_t>(mb + b) * k + (idx << 4));
                        acc[b] = dot16_dp4a(cur_w, xv, acc[b]);
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < sub_m) {
                acc[b] = warp_sum_i32(acc[b]);
            }
        }
        if constexpr (S > 1) {
            if (lane == 0) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < sub_m) {
                        red[local_row][sub_warp][b] = acc[b];
                    }
                }
            }
            __syncthreads();
            if (live && sub_warp == 0 && lane == 0) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < sub_m) {
                        int32_t total = acc[b];
#pragma unroll
                        for (int w = 1; w < S; ++w) {
                            total += red[local_row][w][b];
                        }
                        const int bi = mb + b;
                        o_base[static_cast<uint64_t>(bi) * n_rows + row] =
                            __float2bfloat16_rn(static_cast<float>(total) * (x_scale[bi] * w_sc));
                    }
                }
            }
            if (mb + 8 < m) {
                __syncthreads();
            }
        } else {
            if (live && lane == 0) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < sub_m) {
                        const int bi = mb + b;
                        o_base[static_cast<uint64_t>(bi) * n_rows + row] =
                            __float2bfloat16_rn(static_cast<float>(acc[b]) * (x_scale[bi] * w_sc));
                    }
                }
            }
        }
    }
}

}  // namespace linear_int8

// ---- Single-Pass INT8 Activation Quantizer Entry Points ----
extern "C" __global__ void __launch_bounds__(256) int8_quantize_rows_w1(
    const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst_q,
    float* __restrict__ dst_scale, int rows, int k) {
    linear_int8::int8_quantize_rows_impl<1, 4>(src, dst_q, dst_scale, rows, k);
}

extern "C" __global__ void __launch_bounds__(256) int8_quantize_rows_w4(
    const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst_q,
    float* __restrict__ dst_scale, int rows, int k) {
    linear_int8::int8_quantize_rows_impl<4, 8>(src, dst_q, dst_scale, rows, k);
}

// ---- INT8 Tensor Core GEMM Entry Points ----
#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(256, 1) int8_gemm_tc_128x128(
#else
extern "C" __global__ void __launch_bounds__(256, 2) int8_gemm_tc_128x128(
#endif
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    const int8_t* __restrict__ weight, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int m, int n, int k) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    linear_int8::int8_gemm_tc_impl<128, 128, 64, 32, 3>(x_q, x_scale, weight, scales, out, m, n, k,
                                                        dyn_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2) int8_gemm_tc_64x128(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    const int8_t* __restrict__ weight, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int m, int n, int k) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    linear_int8::int8_gemm_tc_impl<64, 128, 32, 64, 3>(x_q, x_scale, weight, scales, out, m, n, k,
                                                       dyn_smem);
}

extern "C" __global__ void __launch_bounds__(128, 4) int8_gemm_tc_64x64(
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    const int8_t* __restrict__ weight, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int m, int n, int k) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    linear_int8::int8_gemm_tc_impl<64, 64, 32, 32, 3>(x_q, x_scale, weight, scales, out, m, n, k,
                                                      dyn_smem);
}

// ---- Adaptive B=1 INT8 dp4a GEMV Entry Points ----
#define INT8_GEMV_1ROW_ENTRY(name, L, S, kWarps, R, kPreload, kMinBlk)                        \
    extern "C" __global__ void __launch_bounds__((kWarps) * 32, kMinBlk) name(                \
        const __nv_bfloat16* x, const int8_t* weight0, const float* s0, __nv_bfloat16* o0,    \
        int n0, const int8_t* weight1, const float* s1, __nv_bfloat16* o1, int n1,            \
        const int8_t* weight2, const float* s2, __nv_bfloat16* o2, int n2,                    \
        const int8_t* weight3, const float* s3, __nv_bfloat16* o3, int n3, int num_segs,      \
        int k, int pdl) {                                                                     \
        extern __shared__ __align__(16) int8_t smem_x_q[];                                    \
        linear_int8::int8_gemv_1row_impl<L, S, kWarps, R, kPreload>(                          \
            x, weight0, s0, o0, n0, weight1, s1, o1, n1, weight2, s2, o2, n2, weight3, s3,    \
            o3, n3, num_segs, k, pdl, smem_x_q);                                              \
    }

INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_l16_r2, 16, 1, 8, 2, 1, 4)
INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_l32_w4, 32, 1, 4, 1, 1, 4)
INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_s8, 32, 8, 8, 1, 2, 4)
INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_s2, 32, 2, 8, 1, 4, 4)
INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_wide8, 32, 1, 8, 1, 4, 4)
INT8_GEMV_1ROW_ENTRY(int8_gemv_1row_wide32, 32, 1, 8, 4, 1, 3)

// ---- Adaptive small-M INT8 dp4a Rows Entry Points ----
#define INT8_ROWS_DP4A_ENTRY(name, S, kWarps, kPreload)                                       \
    extern "C" __global__ void __launch_bounds__((kWarps) * 32, 4) name(                      \
        const int8_t* x_q, const float* x_scale, const int8_t* weight0, const float* s0,      \
        __nv_bfloat16* o0, int n0, const int8_t* weight1, const float* s1, __nv_bfloat16* o1, \
        int n1, const int8_t* weight2, const float* s2, __nv_bfloat16* o2, int n2,            \
        const int8_t* weight3, const float* s3, __nv_bfloat16* o3, int n3, int num_segs,      \
        int m, int k, int pdl) {                                                              \
        linear_int8::int8_rows_dp4a_impl<S, kWarps, kPreload>(                                \
            x_q, x_scale, weight0, s0, o0, n0, weight1, s1, o1, n1, weight2, s2, o2, n2,      \
            weight3, s3, o3, n3, num_segs, m, k, pdl);                                        \
    }

INT8_ROWS_DP4A_ENTRY(int8_rows_dp4a_s8, 8, 8, 2)
INT8_ROWS_DP4A_ENTRY(int8_rows_dp4a_s2, 2, 8, 4)
INT8_ROWS_DP4A_ENTRY(int8_rows_dp4a_wide, 1, 8, 4)

// ---- Persistent-Wave PDL B=1 K=2048 INT8 LM Head + Argmax ----
extern "C" __global__ void __launch_bounds__(256, 4) int8_lm_head_argmax_1row(
    const int8_t* __restrict__ weight, const float* __restrict__ scales,
    const __nv_bfloat16* x, float* __restrict__ partial_vals, int32_t* __restrict__ partial_idxs,
    int vocab, int pdl) {
    __shared__ __align__(16) int8_t smem_x_q[2048];
    __shared__ float warp_buf[8];
    __shared__ float smem_max[8];
    __shared__ int32_t smem_idx[8];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_tiles = (vocab + 7) >> 3;
    const uint64_t policy = linear_int8::evict_first_policy();

    const int first_row = static_cast<int>(blockIdx.x) * 8 + warp;
    const bool first_live = (first_row < vocab);
    const int8_t* w0 = weight + static_cast<uint64_t>(first_live ? first_row : 0) * 2048;
    uint4 wv0[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 32 + lane;
        wv0[it] = first_live ? linear_int8::ld_w_evict_u4(w0 + (idx << 4), policy)
                             : make_uint4(0, 0, 0, 0);
    }

    if (pdl) {
        pdl_wait();
    }

    const float x_scale = linear_int8::quantize_x_1row_to_smem<256>(x, smem_x_q, warp_buf, 2048);
    const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);

    float best_v = -FLT_MAX;
    int32_t best_i = vocab;

    if (first_live) {
        int32_t acc = 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            acc = linear_int8::dot16_dp4a(wv0[it], xq_u4[it * 32 + lane], acc);
        }
        acc = linear_int8::warp_sum_i32(acc);
        if (lane == 0) {
            best_v = static_cast<float>(acc) * (x_scale * __ldg(&scales[first_row]));
            best_i = first_row;
        }
    }

    for (int tile = static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x);
         tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row = tile * 8 + warp;
        if (row < vocab) {
            const int8_t* w_row = weight + static_cast<uint64_t>(row) * 2048;
            uint4 wv[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                wv[it] = linear_int8::ld_w_evict_u4(w_row + ((it * 32 + lane) << 4), policy);
            }
            int32_t acc = 0;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                acc = linear_int8::dot16_dp4a(wv[it], xq_u4[it * 32 + lane], acc);
            }
            acc = linear_int8::warp_sum_i32(acc);
            if (lane == 0) {
                const float val = static_cast<float>(acc) * (x_scale * __ldg(&scales[row]));
                if (val > best_v || (val == best_v && row < best_i)) {
                    best_v = val;
                    best_i = row;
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
