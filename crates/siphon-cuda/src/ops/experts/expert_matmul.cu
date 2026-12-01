// Expert-grouped NVFP4 and MXFP8 matrix products for prefill.
//
// `expert_matvec` (experts.cu) reads each (row, slot) pair's expert weights
// separately. With many rows, most of those reads repeat: 512 rows make 4,096
// reads of at most 128 distinct experts. These kernels group the pairs by
// expert first, so each CTA reads one expert's weight tile once and applies it
// to up to 64 of that expert's inputs.
//
// 1. `expert_group` counts the pairs per expert, takes a prefix sum, writes
//    the pairs sorted by expert (`perm`) and a list of tiles of at most 64
//    pairs of one expert (128 for the quantized products below). The grouping
//    depends only on the ids, so one serves both projections of a layer.
// 2. `expert_gemm_*` runs one CTA per (tile, 128 output columns). It streams
//    its weight and scale tile into L2 ahead of use. Then, 64 input values
//    at a time, it copies the raw weight bytes, their scales and the tile's
//    BF16 inputs to shared memory with `cp.async`, decodes the weights to BF16,
//    and multiplies with BF16 `mma.sync.m16n8k16` into F32 accumulators. One
//    more row of CTAs fills the output rows of ids outside `[0, experts)` with
//    NaN.
//
// The weights are the MMA's A operand (16 output columns per fragment) and the
// inputs the B operand (8 pairs per fragment), so a tile with few pairs skips
// whole 8-pair fragments instead of padding to 16 or 64.
//
// Decoding is exact. An E2M1 value has 2 significant bits and an E4M3 value 4,
// so their product has at most 6, and E4M3 times a power of two keeps 4. BF16
// holds 8. The products with the BF16 inputs are then exact in the tensor
// cores, and only the F32 accumulation order differs from `expert_matvec`.
// NVFP4's per-expert global scale multiplies each result once, as in
// `expert_matvec`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>

#include "mlx_ops.cuh"
#include "mxfp6.cuh"
#include "arch.cuh"
#include "mxfp8.cuh"
#include "quant_epilogue.cuh"

namespace {

constexpr int kSlots = 8;
// Output columns (weight rows) per CTA, 16 per warp.
constexpr int kTileN = 128;
// Pairs per tile for BF16-activation GEMMs: 64 keeps accumulators at 32 registers/thread
// (0 spills, 115-120 regs/thread, 2 CTAs/SM, 3 pipeline stages), beating 128-pair tiles by
// 15-26% on Blackwell despite twice as many tiles. Quantized GEMMs use `kQTileT = 128`.
constexpr int kTileT = 64;
// Input values per pipeline stage.
constexpr int kTileK = 64;
constexpr int kWarps = kTileN / 16;
constexpr int kThreads = kWarps * 32;
// Largest expert count `expert_group` supports.
constexpr int kMaxExperts = 1024;
constexpr int kGroupThreads = 1024;
// Largest pair count `expert_group` supports: 4096 rows of 8 slots.
constexpr int kMaxPairs = 32768;
constexpr int kGroupRounds = kMaxPairs / kGroupThreads;
// `F8E4M3_MAX * F4E2M1_MAX`, as in experts.cu.
constexpr float kNvfp4ScaleEnc = 448.f * 6.f;

__device__ uint32_t smem_addr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}

// Copies 4 or 8 bytes.
template <int kBytes>
__device__ void cp_async_small(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "n"(kBytes));
}

// Copies `src_bytes` (0 or 16) and zero-fills the rest of 16 bytes.
__device__ void cp_async16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(src_bytes));
}

#if SIPHON_SM89
__device__ __forceinline__ void cp_async16_l2_128b(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)),
                 "l"(src), "r"(src_bytes));
}
#endif

// 128-byte opaque CUtensorMap matching CUDA driver ABI (`alignas(128)`).
struct alignas(128) TensorMap {
    uint64_t opaque[16];
};

#if !SIPHON_SM89
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "wait_w_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra wait_w_%=;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const TensorMap* tmap, int32_t c0,
                                            int32_t c1, uint32_t bar_smem) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst_smem),
        "l"(tmap), "r"(c0), "r"(c1), "r"(bar_smem)
        : "memory");
}
#endif

// Copies `src_bytes` (0 or 16) with L2 `evict_first` cache policy so single-use streaming
// weights/inputs in `w2` do not evict the L2-resident combine buffer.
__device__ __forceinline__ void cp_async16_evict_first(void* dst, const void* src, int src_bytes) {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(
                     smem_addr(dst)),
                 "l"(src), "r"(src_bytes), "l"(policy));
}

// Starts loading `bytes` (a multiple of 16, 16-byte aligned) into L2. Ada has no bulk
// prefetch, so there it prefetches each 128-byte line the range touches.
__device__ void prefetch_l2_bulk(const void* src, uint32_t bytes) {
#if SIPHON_SM89
    const auto* p = static_cast<const char*>(src);
    for (uint32_t line = 0; line < bytes; line += 128) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + line) : "memory");
    }
#else
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}

__device__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int kPending>
__device__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}

__device__ uint32_t pack_bf16x2(float2 v) {
    const __nv_bfloat162 b = __float22bfloat162_rn(v);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// Two E2M1 values (one byte, low nibble first) times an E4M3 scale, as BF16x2.
// The product is exact in half precision: at most 6 significant bits, and
// magnitudes between 2^-10 and 2688.
__device__ uint32_t decode_e2m1x2(uint32_t byte, __half2 scale) {
#if SIPHON_SM89
    __half2_raw raw;
    const uint32_t v = e2m1x2_to_f16x2_sm89(byte);
    raw.x = uint16_t(v);
    raw.y = uint16_t(v >> 16);
    const __half2 w = __half2(raw);
#else
    const __half2 w = __half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(byte), __NV_E2M1));
#endif
    return pack_bf16x2(__half22float2(__hmul2(w, scale)));
}

// Two E4M3 values (low byte first) times an E8M0 scale, as BF16x2.
__device__ uint32_t decode_e4m3x2(uint32_t bytes, float scale) {
    const float2 w =
        __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(bytes), __NV_E4M3)));
    return pack_bf16x2(make_float2(w.x * scale, w.y * scale));
}

// E8M0 to float. 0 stands for 2^-127, which `expert_matvec`'s flushing
// multiply turns into zero, so it decodes to zero here.
__device__ float e8m0(uint32_t bits) {
    return __uint_as_float(bits << 23);
}

__device__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Inclusive sum over the block's threads, for `kGroupThreads` threads.
__device__ int block_scan(int v, int* warp_sums) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int other = __shfl_up_sync(0xffffffffu, v, offset);
        v += lane >= offset ? other : 0;
    }
    if (lane == 31) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        int s = warp_sums[lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const int other = __shfl_up_sync(0xffffffffu, s, offset);
            s += lane >= offset ? other : 0;
        }
        warp_sums[lane] = s;
    }
    __syncthreads();
    return v + (warp > 0 ? warp_sums[warp - 1] : 0);
}

// Shared memory of one pipeline stage: weight bytes, then inputs.
template <bool kFp4, bool kScale4 = false>
struct Stage {
    static constexpr int kWeightRow = kFp4 ? kTileK / 2 : kTileK;
    static constexpr int kWeight = kTileN * kWeightRow;
    // 64 BF16 inputs (128 bytes) per pair, with 16-byte units swapped in pairs
    // on odd pairs so that the B-fragment loads are free of bank conflicts.
    static constexpr int kInput = kTileT * kTileK * 2;
    static constexpr int kBytes = kWeight + kInput;
    // Scale bytes of one weight row for an aligned pair of chunks: 8 NVFP4
    // groups (4 packed bytes with 4-bit offsets) or 4 MXFP8 groups. They load
    // with every even chunk into a ring of their own after the stages.
    static constexpr int kScaleRow = kScale4 ? 4 : (kFp4 ? 8 : 4);
    static constexpr int kScaleSlot = kTileN * kScaleRow;
};

#if !SIPHON_SM89
// Reconstructs four E4M3 block scales (in a uint32_t) from two packed bytes of
// 4-bit offsets subtracted from the row's E4M3 base scale (`base >= off_i`).
__device__ __forceinline__ uint32_t unpack_scale4_quad(uint32_t packed16, uint32_t base) {
    const uint32_t b4 = base * 0x01010101u;
    const uint32_t off = (packed16 & 0x0fu) | ((packed16 & 0xf0u) << 4) |
                         ((packed16 & 0x0f00u) << 8) | ((packed16 & 0xf000u) << 12);
    return b4 - off;
}
#endif

// Slots in the scale ring: a pair of chunks holds its slot until its second
// chunk is used, while up to `kStages - 1` later chunks load.
template <int kStages>
__host__ __device__ constexpr int scale_slots() {
    return (kStages + 2) / 2;
}

template <bool kFp4, int kStages, bool kScale4 = false>
__host__ __device__ constexpr int gemm_shared_bytes() {
    using S = Stage<kFp4, kScale4>;
    return kStages * S::kBytes + scale_slots<kStages>() * S::kScaleSlot;
}

// The output values per pair of an `expert_gemm_*` kernel with n product
// columns: n, or n / 2 with `kSwiglu`.
template <bool kSwiglu>
__device__ int out_width(int n) {
    return kSwiglu ? n / 2 : n;
}

// The work of the extra row of CTAs: NaN output rows for the pairs with
// unknown ids, which `expert_group` put last in `perm`.
template <bool kSwiglu, int kBlockThreads = kThreads>
__device__ void nan_rows(__nv_bfloat16* __restrict__ out, const int* __restrict__ perm,
                         const int* __restrict__ group_counts, int n, int n0) {
    const __nv_bfloat16 nan = __float2bfloat16(__int_as_float(0x7fc00000));
    const int out_n = out_width<kSwiglu>(n);
    const int out0 = out_width<kSwiglu>(n0);
    const int out_columns = out_width<kSwiglu>(min(kTileN, n - n0));
    const int valid = group_counts[1];
    for (int i = valid * kTileN + int(threadIdx.x); i < group_counts[2] * kTileN;
         i += kBlockThreads) {
        if (i % kTileN < out_columns) {
            out[size_t(perm[i / kTileN]) * out_n + out0 + i % kTileN] = nan;
        }
    }
}

// Row stride, in BF16 values, of the epilogue's [pair][column] staging.
constexpr int kOutStride = kTileN + 8;

__device__ __forceinline__ void red_add_f32(float* dst, float v) {
    asm volatile("red.global.add.f32 [%0], %1;" ::"l"(dst), "f"(v) : "memory");
}

__device__ __forceinline__ void red_add_f16x2(__half* dst, uint32_t v) {
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" ::"l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t pack_f16x2(float2 v) {
    const __half2 h = __float22half2_rn(v);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if !SIPHON_SM89
__device__ __forceinline__ void red_add_f32x4(float* dst, float v0, float v1, float v2, float v3) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "f"(v0), "f"(v1),
                 "f"(v2), "f"(v3)
                 : "memory");
}

__device__ __forceinline__ void red_add_f16x8(__half* dst, uint32_t v0, uint32_t v1, uint32_t v2,
                                              uint32_t v3) {
    asm volatile("red.global.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(v0),
                 "r"(v1), "r"(v2), "r"(v3)
                 : "memory");
}
#endif

// NaN propagation for the fused FP16 weighted-combine epilogue (`kCombineF16 = true`).
template <int kBlockThreads = kThreads>
__device__ void nan_rows_combine_f16(__half* __restrict__ out_f16,
                                     const float* __restrict__ router_weights,
                                     const int* __restrict__ perm,
                                     const int* __restrict__ group_counts, int n, int n0) {
    const uint32_t nan2 = 0x7e007e00u;
    const int columns = min(kTileN, n - n0);
    const int valid = group_counts[1];
    const int total = group_counts[2];
    for (int pos = valid; pos < total; ++pos) {
        const int pair_idx = perm[pos];
        const float rw = router_weights[pair_idx];
        if (rw != 0.f) {
            const int row = pair_idx / kSlots;
            __half* const dst = out_f16 + size_t(row) * n + n0;
            for (int col = int(threadIdx.x) * 2; col < columns; col += kBlockThreads * 2) {
                red_add_f16x2(dst + col, nan2);
            }
        }
    }
}

// Fused FP16 weighted-combine epilogue for `w2`: halves L2 atomic RMW bandwidth and buffer
// size while retaining FP16's 10-bit mantissa (3 guard bits past BF16), using
// `red.global.add.noftz.v4.f16x2` on sm_90+/sm_120a and `red.global.add.noftz.f16x2` on sm_89.
template <int kBlockThreads = kThreads>
__device__ __noinline__ void write_tile_combine_f16(const __nv_bfloat16* staged,
                                                    __half* __restrict__ out_f16,
                                                    const float* __restrict__ router_weights,
                                                    const int* __restrict__ pairs, int count, int n,
                                                    int n0) {
    static_assert(kBlockThreads == 256, "16 half-warps of 16 threads");
    const int columns = min(kTileN, n - n0);
    const int tid = int(threadIdx.x);
    const int lane16 = tid & 15;
    const int group16 = tid >> 4;
    const int col = lane16 * 8;
    const bool valid_col = col < columns;
    for (int base = 0; base < count; base += 16) {
        const int p = base + group16;
        if (p >= count) {
            break;
        }
        const int pair_idx = pairs[p];
        const float rw = router_weights[pair_idx];
        if (rw == 0.f || !valid_col) {
            continue;
        }
        const int row = pair_idx / kSlots;
        __half* const dst = out_f16 + size_t(row) * n + n0 + col;
        const uint4 raw = *reinterpret_cast<const uint4*>(staged + p * kOutStride + col);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        const uint32_t h0 = pack_f16x2(make_float2(__fmul_rn(f0.x, rw), __fmul_rn(f0.y, rw)));
        const uint32_t h1 = pack_f16x2(make_float2(__fmul_rn(f1.x, rw), __fmul_rn(f1.y, rw)));
        const uint32_t h2 = pack_f16x2(make_float2(__fmul_rn(f2.x, rw), __fmul_rn(f2.y, rw)));
        const uint32_t h3 = pack_f16x2(make_float2(__fmul_rn(f3.x, rw), __fmul_rn(f3.y, rw)));
#if SIPHON_SM89
        red_add_f16x2(dst + 0, h0);
        red_add_f16x2(dst + 2, h1);
        red_add_f16x2(dst + 4, h2);
        red_add_f16x2(dst + 6, h3);
#else
        red_add_f16x8(dst, h0, h1, h2, h3);
#endif
    }
}

// NaN propagation for the fused weighted-combine epilogue (`kCombine = true`): for each
// unknown expert id in `perm[valid..total)` whose router weight is nonzero (or NaN),
// atomically reduces a quiet NaN into that token's combined F32 row (race-free with
// concurrent valid-expert CTAs). Pruned slots (`rw == 0.f`) are skipped cleanly.
template <int kBlockThreads = kThreads>
__device__ void nan_rows_combine(float* __restrict__ out_f32,
                                 const float* __restrict__ router_weights,
                                 const int* __restrict__ perm,
                                 const int* __restrict__ group_counts, int n, int n0) {
    const float nan = __int_as_float(0x7fc00000);
    const int columns = min(kTileN, n - n0);
    const int valid = group_counts[1];
    const int total = group_counts[2];
    for (int pos = valid; pos < total; ++pos) {
        const int pair_idx = perm[pos];
        const float rw = router_weights[pair_idx];
        if (rw != 0.f) {
            const int row = pair_idx / kSlots;
            float* const dst = out_f32 + size_t(row) * n + n0;
            for (int col = int(threadIdx.x); col < columns; col += kBlockThreads) {
                red_add_f32(dst + col, nan);
            }
        }
    }
}

// Fused weighted-combine epilogue for `w2`: multiplies each pair's staged BF16 output row
// by `router_weights[pair_idx]` and atomically accumulates into `out_f32[row, n0..n0+128]`
// (`row = pair_idx / 8`), eliminating the `[m, 8, n]` BF16 intermediate write/read.
// Marked `__noinline__` so epilogue temporaries never extend live ranges across the MMA loop.
template <int kBlockThreads = kThreads>
__device__ __noinline__ void write_tile_combine(const __nv_bfloat16* staged,
                                                float* __restrict__ out_f32,
                                                const float* __restrict__ router_weights,
                                                const int* __restrict__ pairs, int count, int n,
                                                int n0) {
    static_assert(kBlockThreads == 256, "16 half-warps of 16 threads");
    const int columns = min(kTileN, n - n0);
    const int tid = int(threadIdx.x);
    const int lane16 = tid & 15;
    const int group16 = tid >> 4;
    for (int base = 0; base < count; base += 16) {
        const int p = base + group16;
        if (p >= count) {
            break;
        }
        const int pair_idx = pairs[p];
        const float rw = router_weights[pair_idx];
        if (rw == 0.f) {
            continue;
        }
        const int row = pair_idx / kSlots;
        float* const dst = out_f32 + size_t(row) * n + n0;
        const __nv_bfloat16* const src = staged + p * kOutStride;
#if SIPHON_SM89
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int col = pass * 16 + lane16;
            if (col < columns) {
                red_add_f32(dst + col, __fmul_rn(__bfloat162float(src[col]), rw));
            }
        }
#else
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col = pass * 64 + lane16 * 4;
            if (col < columns) {
                const uint2 raw = *reinterpret_cast<const uint2*>(src + col);
                const float2 f0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                red_add_f32x4(dst + col, __fmul_rn(f0.x, rw), __fmul_rn(f0.y, rw),
                              __fmul_rn(f1.x, rw), __fmul_rn(f1.y, rw));
            }
        }
#endif
    }
}

// The end of a CTA's epilogue, after it staged its BF16 results as
// [pair][column] in shared memory (`staged`, `kOutStride` apart): writes each
// pair's output row with wide stores, the products or with `kSwiglu` the
// softcapped SwiGLU of each (gate, up) column pair. `pairs` holds the tile's
// flat pair indices.
template <bool kSwiglu, int kBlockThreads = kThreads>
__device__ __noinline__ void write_tile(const __nv_bfloat16* staged, __nv_bfloat16* __restrict__ out,
                                        const int* __restrict__ pairs, int count, int n, int n0,
                                        float gate_softcap, float up_softcap) {
    const int out_n = out_width<kSwiglu>(n);
    const int out0 = out_width<kSwiglu>(n0);
    const int columns = min(kTileN, n - n0);
    for (int unit = threadIdx.x; unit < count * (kTileN / 8); unit += kBlockThreads) {
        const int pair = unit / (kTileN / 8);
        const int part = unit % (kTileN / 8);
        if (part * 8 < columns) {
            const uint4 v = *reinterpret_cast<const uint4*>(staged + pair * kOutStride + part * 8);
            __nv_bfloat16* dst = out + size_t(pairs[pair]) * out_n + out0;
            if constexpr (kSwiglu) {
                // Four (gate, up) pairs, as `softcapped_swiglu_bf16` reads them.
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                __nv_bfloat16 act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 gu =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
                    act[i] = softcapped_swiglu(gu.x, gu.y, gate_softcap, up_softcap);
                }
                *reinterpret_cast<uint2*>(dst + part * 4) = *reinterpret_cast<const uint2*>(act);
            } else {
                *reinterpret_cast<uint4*>(dst + part * 8) = v;
            }
        }
    }
}

// NaN/invalid-id rows for the fused quantized SwiGLU epilogues (`kQuantOut = true`):
// zero-fills each unknown pair's quantized value/scale/outer slots deterministically.
// The following `w2` GEMM writes BF16 NaN directly for unknown ids without reading them.
template <bool kFp4, int kBlockThreads = kThreads>
__device__ void nan_rows_q(uint8_t* __restrict__ out_val, uint8_t* __restrict__ out_scl,
                           float* __restrict__ out_outer, const int* __restrict__ perm,
                           const int* __restrict__ group_counts, int n, int n0) {
    const int out_n = n / 2;
    const int out0 = n0 / 2;
    const int out_cols = min(kTileN / 2, out_n - out0);
    const int valid = group_counts[1];
    const int total = group_counts[2];
    const int val_stride = kFp4 ? out_n / 2 : out_n;
    const int val0 = kFp4 ? out0 / 2 : out0;
    const int val_bytes = kFp4 ? out_cols / 2 : out_cols;
    const int scl_stride = kFp4 ? out_n / 16 : out_n / 32;
    const int scl0 = kFp4 ? out0 / 16 : out0 / 32;
    const int scl_bytes = kFp4 ? out_cols / 16 : out_cols / 32;
    for (int pos = valid; pos < total; ++pos) {
        const int p = perm[pos];
        for (int b = int(threadIdx.x); b < val_bytes; b += kBlockThreads) {
            out_val[size_t(p) * val_stride + val0 + b] = 0u;
        }
        for (int b = int(threadIdx.x); b < scl_bytes; b += kBlockThreads) {
            out_scl[size_t(p) * scl_stride + scl0 + b] = 0u;
        }
        if constexpr (kFp4) {
            if (n0 == 0 && threadIdx.x == 0) {
                out_outer[p] = 0.f;
            }
        }
    }
}

// Fast hardware SwiGLU for the fused NVFP4 epilogue: uses sm_75+ `tanh.approx.f32`,
// `__expf`, `__frcp_rn`, and precomputed reciprocals of the softcaps (< 1e-6 relative
// error vs `softcapped_swiglu`, orders of magnitude below BF16/E2M1 quantization).
__device__ __forceinline__ float fast_softcapped_swiglu_f32(float gate, float up, float gate_cap,
                                                            float inv_gate_cap, float up_cap,
                                                            float inv_up_cap) {
    float tg;
    float tu;
    asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(gate * inv_gate_cap));
    asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(up * inv_up_cap));
    const float sig = __frcp_rn(1.f + __expf(-gate));
    return __bfloat162float(__float2bfloat16((tg * gate_cap * sig) * (tu * up_cap)));
}

// Packs two F32 values to one E2M1 byte (`lo` in low nibble) and returns both
// dequantized F32 values via `cvt.rn.f16x2.e2m1x2` for fast Four-Over-Six MAE selection.
__device__ __forceinline__ uint32_t pack_e2m1x2_dq(float lo, float hi, float& lo_dq, float& hi_dq) {
    uint32_t byte;
    uint32_t halves;
#if SIPHON_SM89
    __trap();
    byte = halves = 0u;
#else
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; "
        "cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(byte), "=r"(halves)
        : "f"(lo), "f"(hi));
#endif
    const __half2 h = *reinterpret_cast<const __half2*>(&halves);
    lo_dq = __low2float(h);
    hi_dq = __high2float(h);
    return byte;
}

// Fused softcapped SwiGLU + activation quantization epilogue from BF16 `staged`
// (`[pair][column]`, `kOutStride` apart) directly into `QuantizedRows` (`out_val`,
// `out_scl`, and for NVFP4 `out_outer`), skipping the BF16 `act` round-trip and separate
// `quantize_rows_*` launch.
//
// Marked `__noinline__` so the epilogue's constants and temporary shuffles never
// extend live ranges across the MMA K-mainloop (keeping 0 register spills in both
// `expert_gemm_q_nvfp4_swiglu_q` and `expert_gemm_q_mxfp8_swiglu_q`).
//
// Each 16-thread half-warp owns one pair's 64 SwiGLU columns (16 threads x 4 values =
// one uint4 load of 8 BF16 (gate, up) values per thread):
// - NVFP4 (`kFp4 = true`): 4 quads of 4 lanes quantize 4 blocks of 16 elements using
//   Four-Over-Six MAE under a fixed outer scale derived from the exact mathematical
//   bound `cap = gate_softcap * up_softcap` (`outer_scale = cap / 1536`, `scale6 =
//   e4m3(block_max * 256 / cap)`, `scale4 = e4m3(block_max * 384 / cap)`). Because
//   `|softcapped_swiglu| <= cap` strictly, both candidates stay within E4M3's 448 ceiling
//   with full normal range and zero cross-tile global max reduction.
// - MXFP8 (`kFp4 = false`, natural or `kPaired` for `expert_gemm_q8`): 2 octets of 8
//   lanes quantize 2 blocks of 32 elements bit-for-bit identically to `quantize_rows_mxfp8`
//   / `quantize_rows_fp8`.
template <bool kFp4, bool kPaired, int kBlockThreads = kThreads>
__device__ __noinline__ void write_tile_swiglu_quant(
    const __nv_bfloat16* staged, uint8_t* __restrict__ out_val, uint8_t* __restrict__ out_scl,
    float* __restrict__ out_outer, const int* __restrict__ pairs, int count, int n, int n0,
    float gate_softcap, float up_softcap) {
    static_assert(kBlockThreads == 256, "16 half-warps of 16 threads");
    const int out_n = n / 2;
    const int out0 = n0 / 2;
    const int out_cols = min(kTileN / 2, out_n - out0);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int lane16 = tid & 15;
    const int group16 = tid >> 4;
    const bool valid_col = lane16 * 4 < out_cols;

    float inv_gate_cap = 0.f;
    float inv_up_cap = 0.f;
    float enc6 = 0.f;
    float enc4 = 0.f;
    float outer_scale = 0.f;
    if constexpr (kFp4) {
        inv_gate_cap = __fdiv_rn(1.f, gate_softcap);
        inv_up_cap = __fdiv_rn(1.f, up_softcap);
        const float cap = __fmul_rn(gate_softcap, up_softcap);
        enc6 = __fdiv_rn(256.f, cap);
        enc4 = __fdiv_rn(384.f, cap);
        outer_scale = __fmul_rn(cap, 1.f / 1536.f);
    }

    for (int base_pair = 0; base_pair < count; base_pair += 16) {
        const int pair = base_pair + group16;
        const bool valid_pair = pair < count;
        const uint4 v =
            valid_col
                ? *reinterpret_cast<const uint4*>(
                      staged + (valid_pair ? pair : 0) * kOutStride + lane16 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gu =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
            if constexpr (kFp4) {
                x[i] = fast_softcapped_swiglu_f32(gu.x, gu.y, gate_softcap, inv_gate_cap,
                                                  up_softcap, inv_up_cap);
            } else {
                x[i] = __bfloat162float(softcapped_swiglu(gu.x, gu.y, gate_softcap, up_softcap));
            }
        }

        if constexpr (kFp4) {
            const int sub4 = lane16 & 3;
            const int b4 = lane16 >> 2;
            float block_max = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffffu, block_max, 1));
            block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffffu, block_max, 2));

            // Candidate 6 (max mapped to 6) and Candidate 4 (max mapped to 4).
            const __nv_fp8_e4m3 s6_fp8(fminf(__fmul_rn(block_max, enc6), 448.f));
            const float s6_outer = __fmul_rn(float(s6_fp8), outer_scale);
            const float inv6 = s6_outer > 0.f ? __frcp_rn(s6_outer) : 0.f;
            float dq0, dq1, dq2, dq3;
            const uint32_t b6_0 =
                pack_e2m1x2_dq(__fmul_rn(x[0], inv6), __fmul_rn(x[1], inv6), dq0, dq1);
            const uint32_t b6_1 =
                pack_e2m1x2_dq(__fmul_rn(x[2], inv6), __fmul_rn(x[3], inv6), dq2, dq3);
            const float err6 =
                (fabsf(fmaf(dq0, s6_outer, -x[0])) + fabsf(fmaf(dq1, s6_outer, -x[1]))) +
                (fabsf(fmaf(dq2, s6_outer, -x[2])) + fabsf(fmaf(dq3, s6_outer, -x[3])));

            const __nv_fp8_e4m3 s4_fp8(fminf(__fmul_rn(block_max, enc4), 448.f));
            const float s4_outer = __fmul_rn(float(s4_fp8), outer_scale);
            const float inv4 = s4_outer > 0.f ? __frcp_rn(s4_outer) : 0.f;
            const uint32_t b4_0 =
                pack_e2m1x2_dq(__fmul_rn(x[0], inv4), __fmul_rn(x[1], inv4), dq0, dq1);
            const uint32_t b4_1 =
                pack_e2m1x2_dq(__fmul_rn(x[2], inv4), __fmul_rn(x[3], inv4), dq2, dq3);
            const float err4 =
                (fabsf(fmaf(dq0, s4_outer, -x[0])) + fabsf(fmaf(dq1, s4_outer, -x[1]))) +
                (fabsf(fmaf(dq2, s4_outer, -x[2])) + fabsf(fmaf(dq3, s4_outer, -x[3])));

            // Single quad reduction on `(err4 - err6)` selects 4 iff strictly better.
            float diff = err4 - err6;
            diff += __shfl_xor_sync(0xffffffffu, diff, 1);
            diff += __shfl_xor_sync(0xffffffffu, diff, 2);
            const bool use4 = diff < 0.f;
            const uint32_t packed16 = use4 ? (b4_0 | (b4_1 << 8)) : (b6_0 | (b6_1 << 8));
            const uint32_t scale_byte = uint32_t(use4 ? s4_fp8.__x : s6_fp8.__x);

            const int base4 = lane & ~3;
            const uint32_t p1 = __shfl_sync(0xffffffffu, packed16, base4 + 1);
            const uint32_t p2 = __shfl_sync(0xffffffffu, packed16, base4 + 2);
            const uint32_t p3 = __shfl_sync(0xffffffffu, packed16, base4 + 3);
            const uint2 packed_val = make_uint2(packed16 | (p1 << 16), p2 | (p3 << 16));

            if (valid_pair) {
                const int pair_idx = pairs[pair];
                if (sub4 == 0 && valid_col) {
                    *reinterpret_cast<uint2*>(out_val + size_t(pair_idx) * (out_n / 2) +
                                              (out0 / 2) + b4 * 8) = packed_val;
                }
            }

            const int base16 = lane & ~15;
            const uint32_t s1 = __shfl_sync(0xffffffffu, scale_byte, base16 + 4);
            const uint32_t s2 = __shfl_sync(0xffffffffu, scale_byte, base16 + 8);
            const uint32_t s3 = __shfl_sync(0xffffffffu, scale_byte, base16 + 12);

            if (valid_pair) {
                const int pair_idx = pairs[pair];
                if (out_cols == 64) {
                    if (lane16 == 0) {
                        *reinterpret_cast<uint32_t*>(out_scl + size_t(pair_idx) * (out_n / 16) +
                                                     (out0 / 16)) =
                            scale_byte | (s1 << 8) | (s2 << 16) | (s3 << 24);
                    }
                } else if (sub4 == 0 && valid_col) {
                    out_scl[size_t(pair_idx) * (out_n / 16) + (out0 / 16) + b4] =
                        uint8_t(scale_byte);
                }
                if (n0 == 0 && lane16 == 0) {
                    out_outer[pair_idx] = outer_scale;
                }
            }
        } else {
#if SIPHON_SM89
            // Per-row E4M3 with fixed exact SwiGLU bound `cap = gate_softcap * up_softcap`
            // so each 64-column CTA writes paired/natural E4M3 directly with zero cross-tile
            // reduction (matching the NVFP4 fused epilogue above).
            const int sub8 = lane16 & 7;
            const int b8 = lane16 >> 3;
            constexpr float kMaxFp8 = kPaired ? 44.f : 448.f;
            const float cap = __fmul_rn(gate_softcap, up_softcap);
            const float outer_scale_fp8 = __fmul_rn(cap, 1.f / kMaxFp8);
            const float inv_fp8 = __fdiv_rn(kMaxFp8, cap);
            const float2 f0 = make_float2(__fmul_rn(x[0], inv_fp8), __fmul_rn(x[1], inv_fp8));
            const float2 f1 = make_float2(__fmul_rn(x[2], inv_fp8), __fmul_rn(x[3], inv_fp8));
            const uint32_t lo2 = uint32_t(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
            const uint32_t hi2 = uint32_t(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
            const uint32_t word = lo2 | (hi2 << 16);
            if (valid_pair && valid_col) {
                const int pair_idx = pairs[pair];
                const int block32 = out0 / 32 + b8;
                const int dst_w = kPaired ? ((sub8 & 1) * 4 + (sub8 >> 1)) : sub8;
                reinterpret_cast<uint32_t*>(out_val + size_t(pair_idx) * out_n +
                                            size_t(block32) * 32)[dst_w] = word;
                if (n0 == 0 && lane16 == 0 && out_outer != nullptr) {
                    out_outer[pair_idx] = outer_scale_fp8;
                }
            }
#else
            const int sub8 = lane16 & 7;
            const int b8 = lane16 >> 3;
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                amax = fmaxf(amax, fabsf(x[i]));
            }
#pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
            }
            const float raw = __fmul_rn(amax, 1.f / 448.f);
            const float min_scale = 0x1p-127f;
            int exponent = ((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23;
            exponent = raw <= min_scale ? 0 : min(exponent, 254);
            exponent = raw != raw ? 255 : exponent;
            const float scale = fmaxf(__int_as_float(exponent << 23), min_scale);
            float inverse = exponent == 0 ? 0x1p127f : __frcp_rn(scale);
            inverse = exponent == 255 ? 0.f : inverse;
            uint32_t word = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = __fmul_rn(x[i], inverse);
                val = val != val ? val : fminf(fmaxf(val, -448.f), 448.f);
                const __nv_fp8_e4m3 q(val);
                word |= uint32_t(q.__x) << (8 * i);
            }
            if (valid_pair && valid_col) {
                const int pair_idx = pairs[pair];
                const int block32 = out0 / 32 + b8;
                if (sub8 == 0) {
                    out_scl[size_t(pair_idx) * (out_n / 32) + block32] = uint8_t(exponent);
                }
                const int dst_w = kPaired ? ((sub8 & 1) * 4 + (sub8 >> 1)) : sub8;
                reinterpret_cast<uint32_t*>(out_val + size_t(pair_idx) * out_n +
                                            size_t(block32) * 32)[dst_w] = word;
            }
#endif
        }
    }
}

// One CTA: 128 output columns of one tile of pairs. Each warp owns 16 output
// columns and all 64 pairs. With `kSwiglu`, the columns interleave gate (even)
// and up (odd) values, and the CTA writes the softcapped SwiGLU of each pair of
// BF16 results instead: n / 2 outputs per pair.
//
// The K dimension is permuted inside each 64-value stage so that each lane
// loads its fragments with wide shared loads. Lane (g, t) = (lane / 4,
// lane % 4) holds MMA k pairs t and t + 4 of each 16-value step. In step s
// those pairs stand for input values 16t + 4s + {0, 1} and 16t + 4s + {2, 3}.
// Over the four steps, a lane reads values [16t, 16t + 16): 8 bytes of a
// NVFP4 weight row, 16 of an MXFP8 one, and 32 of an input row. Weights and
// inputs use the same permutation, so the dot products are unchanged. Those
// 16 values also share one scale.
//
// Shared memory is `gemm_shared_bytes` dynamic bytes and no static ones; two
// CTAs fit in an SM's 100 KiB when that is at most 50,176 bytes, since the
// driver reserves 1 KiB per CTA.
template <bool kFp4, int kStages, bool kSwiglu, bool kScale4 = false, bool kCombine = false>
__device__ void expert_gemm(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ weight,
                            const uint8_t* __restrict__ scales,
                            const uint8_t* __restrict__ scale_base,
                            const float* __restrict__ global_scale, __nv_bfloat16* __restrict__ out,
                            const int* __restrict__ perm, const int4* __restrict__ tiles,
                            const int* __restrict__ group_counts, int n, int k, int inputs_per_row,
                            float gate_softcap, float up_softcap,
                            float* __restrict__ out_f32 = nullptr,
                            const float* __restrict__ router_weights = nullptr) {
    using S = Stage<kFp4, kScale4>;
    const int tile_count = group_counts[0];
    const int n0 = blockIdx.x * kTileN;
    const int tid = threadIdx.x;
    if (int(blockIdx.y) == tile_count) {
        if constexpr (kCombine) {
            nan_rows_combine(out_f32, router_weights, perm, group_counts, n, n0);
        } else {
            nan_rows<kSwiglu>(out, perm, group_counts, n, n0);
        }
        return;
    }
    if (int(blockIdx.y) > tile_count) {
        return;
    }
    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const scale_ring = smem + kStages * S::kBytes;

    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g = lane / 4;
    const int t = lane % 4;

    // Source rows for this thread's cp.async units, fixed across stages. Compact bitmasks
    // and constant strides keep register count below 128/thread with 0 spills so 2 CTAs
    // fit per SM.
    constexpr int kWeightUnits = S::kWeight / 16 / kThreads;
    const size_t weight_row_bytes = kFp4 ? k / 2 : k;
    const uint8_t* weight_src[kWeightUnits];
    uint32_t weight_valid_mask = 0;
#pragma unroll
    for (int i = 0; i < kWeightUnits; ++i) {
        const int unit = tid + i * kThreads;
        const int row = unit / (S::kWeightRow / 16);
        const int part = unit % (S::kWeightRow / 16);
        const bool valid = n0 + row < n;
        weight_valid_mask |= uint32_t(valid) << i;
        weight_src[i] = valid ? weight + (size_t(expert) * n + n0 + row) * weight_row_bytes + part * 16
                              : weight;
    }
    const int weight_dst0 = tid * 16;

    // Pair fragments holding at least one real pair, rounded up to the dispatched
    // fragment count so padded fragments load zero inputs cleanly.
    const int fragments = (count + 7) / 8;
    const int active_frags = fragments <= 4 ? fragments : ((fragments + 1) & ~1);
    constexpr int kInputUnits = S::kInput / 16 / kThreads;
    const __nv_bfloat16* input_src[kInputUnits];
    const int input_pair0 = tid / 8;
    const int input_part = tid % 8;
    const int input_dst0 = S::kWeight + input_pair0 * 128 + (input_part ^ (input_pair0 & 1)) * 16;
    uint32_t input_valid_mask = 0;
    uint32_t input_load_mask = 0;
#pragma unroll
    for (int i = 0; i < kInputUnits; ++i) {
        const int pair = input_pair0 + 32 * i;
        // Pairs past `count` reuse the first pair's row; their inputs load as
        // zeros and their results are dropped.
        const int entry = perm[start + (pair < count ? pair : 0)];
        const int input = inputs_per_row == 1 ? entry / kSlots : entry;
        input_src[i] = x + size_t(input) * k + input_part * 8;
        input_valid_mask |= uint32_t(pair < count) << i;
        input_load_mask |= uint32_t(pair < active_frags * 8) << i;
    }
    const size_t scale_row_bytes = k / (kScale4 ? 32 : (kFp4 ? 16 : 32));
    // Threads below kTileN copy the scales of weight row `tid`.
    const bool scale_load = tid < kTileN && n0 + tid < n;
    const uint8_t* scale_src =
        scales + (size_t(expert) * n + n0 + min(tid, kTileN - 1)) * scale_row_bytes;

    const bool last_tile =
        int(blockIdx.y) + 1 >= tile_count || tiles[blockIdx.y + 1].x != expert;
    auto load_stage = [&](int chunk, int stage) {
        uint8_t* base = smem + stage * S::kBytes;
        const int k0 = chunk * kTileK;
        if (chunk % 2 == 0 && scale_load) {
            const int slot = chunk / 2 % scale_slots<kStages>();
            cp_async_small<S::kScaleRow>(scale_ring + slot * S::kScaleSlot + tid * S::kScaleRow,
                                         scale_src + chunk / 2 * S::kScaleRow);
        }
#pragma unroll
        for (int i = 0; i < kWeightUnits; ++i) {
            const int bytes = (weight_valid_mask >> i & 1) ? 16 : 0;
            if constexpr (kCombine) {
                if (last_tile) {
                    cp_async16_evict_first(base + weight_dst0 + i * 4096,
                                           weight_src[i] + (kFp4 ? k0 / 2 : k0), bytes);
                } else {
                    cp_async16(base + weight_dst0 + i * 4096,
                               weight_src[i] + (kFp4 ? k0 / 2 : k0), bytes);
                }
            } else {
                cp_async16(base + weight_dst0 + i * 4096, weight_src[i] + (kFp4 ? k0 / 2 : k0),
                           bytes);
            }
        }
#pragma unroll
        for (int i = 0; i < kInputUnits; ++i) {
            if (input_load_mask >> i & 1) {
                cp_async16(base + input_dst0 + i * 4096, input_src[i] + k0,
                           (input_valid_mask >> i & 1) ? 16 : 0);
            }
        }
    };

    // Stream an expert's weights and scales into L2 only on its first tile. For NVFP4, a
    // warp's 16 contiguous rows are at most 18 KiB (54 MB across 376 resident CTAs, well
    // inside the 96-128 MB L2), so one bulk prefetch per warp avoids per-segment loop
    // overhead in the K-loop. MXFP8 weights are 2x larger and keep 256-byte segments.
    constexpr int kSegmentBytes = 256;
    constexpr int kSegmentChunks = kSegmentBytes / S::kWeightRow;
    const bool first_tile = blockIdx.y == 0 || tiles[blockIdx.y - 1].x != expert;
    const bool warp_active = n0 + warp * 16 < n;
    const size_t warp_first_row = size_t(expert) * n + n0 + warp * 16;
    auto prefetch_segment = [&](int segment) {
        if constexpr (!kFp4) {
            const int offset = segment * kSegmentBytes;
            if (first_tile && warp_active && lane == 0 && offset < int(weight_row_bytes)) {
                const uint32_t bytes = min(kSegmentBytes, int(weight_row_bytes) - offset);
                for (int r = 0; r < 16; ++r) {
                    prefetch_l2_bulk(weight + (warp_first_row + r) * weight_row_bytes + offset, bytes);
                }
            }
        }
    };
    if (first_tile && warp_active && lane == 0) {
        prefetch_l2_bulk(scales + warp_first_row * scale_row_bytes,
                         uint32_t(16 * scale_row_bytes));
        if constexpr (kFp4) {
            prefetch_l2_bulk(weight + warp_first_row * weight_row_bytes,
                             uint32_t(16 * weight_row_bytes));
        }
    }
    prefetch_segment(0);
    prefetch_segment(1);

    const int chunks = k / kTileK;
    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[j][i] = 0.f;
        }
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < chunks) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const int row0 = warp * 16 + g;
    uint32_t base_lo = 0u;
    uint32_t base_hi = 0u;
    if constexpr (kScale4) {
        if (warp_active) {
            base_lo = n0 + row0 < n ? scale_base[size_t(expert) * n + n0 + row0] : 0u;
            base_hi = n0 + row0 + 8 < n ? scale_base[size_t(expert) * n + n0 + row0 + 8] : 0u;
        }
    }

    // One chunk's MMAs over the first `kFragments` pair fragments. Split into two 32-value
    // halves (s = 0,1 with v0, then s = 2,3 with v1) so only 8 weight registers and 8
    // double-buffered input registers are live at once, keeping accumulation order identical
    // while hiding LDS.128 latency behind the two MMAs of each fragment.
    auto compute = [&]<int kFragments>(int chunk, int stage) {
        const uint8_t* base = smem + stage * S::kBytes;
        // The lane's 16 values of rows `row0` and `row0 + 8` share one scale:
        // NVFP4 group 4c + t or MXFP8 group 2c + t / 2 of chunk c.
        const uint8_t* scale_slot =
            scale_ring + chunk / 2 % scale_slots<kStages>() * S::kScaleSlot +
            (kScale4 ? 2 * (chunk % 2) + (t >> 1) : (kFp4 ? 4 * (chunk % 2) + t : 2 * (chunk % 2) + t / 2));
        const uint32_t raw_lo = scale_slot[row0 * S::kScaleRow];
        const uint32_t raw_hi = scale_slot[(row0 + 8) * S::kScaleRow];
        const uint32_t scale_lo = kScale4 ? (base_lo - ((raw_lo >> (4 * (t & 1))) & 0xfu)) : raw_lo;
        const uint32_t scale_hi = kScale4 ? (base_hi - ((raw_hi >> (4 * (t & 1))) & 0xfu)) : raw_hi;

        const uint4* inputs = reinterpret_cast<const uint4*>(base + S::kWeight);
        const int swap = g & 1;
        const uint4* in0 = inputs + g * 8 + ((2 * t) ^ swap);
        const uint4* in1 = inputs + g * 8 + ((2 * t + 1) ^ swap);

        auto run_half = [&](const uint32_t (&a)[2][4], const uint4* in_ptr) {
            uint4 v[2];
            v[0] = in_ptr[0];
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const int cur = j & 1;
                if (j + 1 < kFragments) {
                    v[cur ^ 1] = in_ptr[(j + 1) * 64];
                }
                mma_bf16(acc[j], a[0], v[cur].x, v[cur].y);
                mma_bf16(acc[j], a[1], v[cur].z, v[cur].w);
            }
        };

        if constexpr (kFp4) {
            const __half2 s_lo =
                __half2half2(__half(__nv_cvt_fp8_to_halfraw(scale_lo, __NV_E4M3)));
            const __half2 s_hi =
                __half2half2(__half(__nv_cvt_fp8_to_halfraw(scale_hi, __NV_E4M3)));
            const uint2 w_lo = *reinterpret_cast<const uint2*>(base + row0 * S::kWeightRow + 8 * t);
            const uint2 w_hi =
                *reinterpret_cast<const uint2*>(base + (row0 + 8) * S::kWeightRow + 8 * t);
            uint32_t a[2][4];
            a[0][0] = decode_e2m1x2(w_lo.x, s_lo);
            a[0][1] = decode_e2m1x2(w_hi.x, s_hi);
            a[0][2] = decode_e2m1x2(w_lo.x >> 8, s_lo);
            a[0][3] = decode_e2m1x2(w_hi.x >> 8, s_hi);
            a[1][0] = decode_e2m1x2(w_lo.x >> 16, s_lo);
            a[1][1] = decode_e2m1x2(w_hi.x >> 16, s_hi);
            a[1][2] = decode_e2m1x2(w_lo.x >> 24, s_lo);
            a[1][3] = decode_e2m1x2(w_hi.x >> 24, s_hi);
            run_half(a, in0);
            a[0][0] = decode_e2m1x2(w_lo.y, s_lo);
            a[0][1] = decode_e2m1x2(w_hi.y, s_hi);
            a[0][2] = decode_e2m1x2(w_lo.y >> 8, s_lo);
            a[0][3] = decode_e2m1x2(w_hi.y >> 8, s_hi);
            a[1][0] = decode_e2m1x2(w_lo.y >> 16, s_lo);
            a[1][1] = decode_e2m1x2(w_hi.y >> 16, s_hi);
            a[1][2] = decode_e2m1x2(w_lo.y >> 24, s_lo);
            a[1][3] = decode_e2m1x2(w_hi.y >> 24, s_hi);
            run_half(a, in1);
        } else {
            const float s_lo = e8m0(scale_lo);
            const float s_hi = e8m0(scale_hi);
            const uint4 w_lo = *reinterpret_cast<const uint4*>(base + row0 * S::kWeightRow + 16 * t);
            const uint4 w_hi =
                *reinterpret_cast<const uint4*>(base + (row0 + 8) * S::kWeightRow + 16 * t);
            uint32_t a[2][4];
            a[0][0] = decode_e4m3x2(w_lo.x, s_lo);
            a[0][1] = decode_e4m3x2(w_hi.x, s_hi);
            a[0][2] = decode_e4m3x2(w_lo.x >> 16, s_lo);
            a[0][3] = decode_e4m3x2(w_hi.x >> 16, s_hi);
            a[1][0] = decode_e4m3x2(w_lo.y, s_lo);
            a[1][1] = decode_e4m3x2(w_hi.y, s_hi);
            a[1][2] = decode_e4m3x2(w_lo.y >> 16, s_lo);
            a[1][3] = decode_e4m3x2(w_hi.y >> 16, s_hi);
            run_half(a, in0);
            a[0][0] = decode_e4m3x2(w_lo.z, s_lo);
            a[0][1] = decode_e4m3x2(w_hi.z, s_hi);
            a[0][2] = decode_e4m3x2(w_lo.z >> 16, s_lo);
            a[0][3] = decode_e4m3x2(w_hi.z >> 16, s_hi);
            a[1][0] = decode_e4m3x2(w_lo.w, s_lo);
            a[1][1] = decode_e4m3x2(w_hi.w, s_hi);
            a[1][2] = decode_e4m3x2(w_lo.w >> 16, s_lo);
            a[1][3] = decode_e4m3x2(w_hi.w >> 16, s_hi);
            run_half(a, in1);
        }
    };

    // The main loop, unrolled over the stages so that buffer offsets are
    // constants, and compiled once per fragment count so that the MMAs of
    // different fragments interleave without branches between them.
    auto main_loop = [&]<int kFragments>() {
        for (int chunk0 = 0; chunk0 < chunks; chunk0 += kStages) {
#pragma unroll
            for (int stage = 0; stage < kStages; ++stage) {
                const int chunk = chunk0 + stage;
                if (chunk < chunks) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = chunk + kStages - 1;
                    if (next < chunks) {
                        load_stage(next, (stage + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    if constexpr (!kFp4) {
                        if (chunk % kSegmentChunks == 0 && chunk > 0) {
                            prefetch_segment(chunk / kSegmentChunks + 1);
                        }
                    }
                    if (warp_active) {
                        compute.template operator()<kFragments>(chunk, stage);
                    }
                }
            }
        }
    };
    if (fragments <= 1) {
        main_loop.template operator()<1>();
    } else if (fragments <= 2) {
        main_loop.template operator()<2>();
    } else if (fragments <= 3) {
        main_loop.template operator()<3>();
    } else if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }
    cp_async_wait<0>();
    __syncthreads();

    // Stage the BF16 results as [pair][column] so each pair's output row is
    // written with 16-byte stores.
    __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
    if (warp_active) {
        float scale = 1.f;
        if constexpr (kFp4) {
            scale = __fdiv_rn(global_scale[expert], kNvfp4ScaleEnc);
        }
#pragma unroll
        for (int j = 0; j < kTileT / 8; ++j) {
            const int pair = j * 8 + 2 * t;
            staged[pair * kOutStride + row0] = __float2bfloat16(acc[j][0] * scale);
            staged[(pair + 1) * kOutStride + row0] = __float2bfloat16(acc[j][1] * scale);
            staged[pair * kOutStride + row0 + 8] = __float2bfloat16(acc[j][2] * scale);
            staged[(pair + 1) * kOutStride + row0 + 8] = __float2bfloat16(acc[j][3] * scale);
        }
    }
    __syncthreads();
    if constexpr (kCombine) {
        write_tile_combine(staged, out_f32, router_weights, perm + start, count, n, n0);
    } else {
        write_tile<kSwiglu>(staged, out, perm + start, count, n, n0, gate_softcap, up_softcap);
    }
}

// ---------------------------------------------------------------------------
// Quantized activations (opt-in): the checkpoint's `required_activation_
// quantization` for the expert inputs, multiplied with block-scaled FP4 and
// FP8 tensor-core MMAs on the raw weights.
//
// `quantize_rows_*` quantizes each BF16 input row once, following vLLM's
// Inkling kernels (`vllm/models/inkling2/nvidia/ops/nvfp4.py` and `mxfp8.py`):
// - NVFP4: E2M1 values in blocks of 16 with E4M3 block scales, under a per-row
//   ("per_token") outer scale amax / 1536. Each block tries the scale that maps
//   its max to 6 and the one that maps it to 4, and keeps the one with the
//   smaller sum of absolute reconstruction errors ("fouroversix_mae"), 6 on
//   ties.
// - MXFP8: E4M3 values in blocks of 32 with a UE8M0 scale, the block's amax /
//   448 rounded up to a power of two.
// Both round to nearest even with saturation.
//
// Values and scales are stored per row in natural order: k / 2 (NVFP4) or k
// (MXFP8) value bytes, and k / 16 E4M3 or k / 32 UE8M0 scale bytes.

constexpr float kFp32Max = 3.4028234663852886e38f;

__device__ float e4m3_round(float x) {
    const __nv_fp8_e4m3 q(x);  // cvt.rn.satfinite
    return float(q);
}

// Two values rounded to E2M1 (cvt.rn.satfinite): the byte (`lo` in the low
// nibble) and both rounded values.
__device__ uint32_t e2m1x2(float lo, float hi, float& lo_value, float& hi_value) {
    uint32_t byte;
    uint32_t halves;
#if SIPHON_SM89
    __trap();
    byte = halves = 0;
#else
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; "
        "cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(byte), "=r"(halves)
        : "f"(lo), "f"(hi));
#endif
    const __half2 h = *reinterpret_cast<const __half2*>(&halves);
    lo_value = __low2float(h);
    hi_value = __high2float(h);
    return byte;
}

// One NVFP4 block candidate with block scale `scale` (an E4M3 value) and
// `inverse`: its 8 bytes, and its error summed pairwise as vLLM's
// `_block_error` does.
__device__ float fp4_candidate(const float (&x)[16], float scale, float inverse, float outer,
                               uint2& packed) {
    float error[16];
    uint32_t bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lo, hi;
        bytes[i] = e2m1x2(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse), lo, hi);
        error[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(lo, scale), outer), x[2 * i]));
        error[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(hi, scale), outer), x[2 * i + 1]));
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

// Max |x| over a warp's row, every lane taking blocks of `kBlock` values.
template <int kBlock>
__device__ float row_amax(const __nv_bfloat16* row, int k) {
    float amax = 0.f;
    for (int b = threadIdx.x % 32; b < k / kBlock; b += 32) {
#pragma unroll
        for (int i = 0; i < kBlock; i += 8) {
            float x[8];
            load8(row + b * kBlock + i, x);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(x[j]));
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    return amax;
}

// NVFP4: one warp per row.
__device__ void quantize_row_nvfp4(const __nv_bfloat16* __restrict__ row, int k,
                                   uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                                   float* __restrict__ outer) {
    const float amax = row_amax<16>(row, k);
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

// The quantized GEMM, structured like CUTLASS's sm_120 grouped block-scaled
// GEMM: tiles of 128 pairs by 128 output columns, so that an expert's weights
// stream from L2 about once per call instead of once per 64 pairs. 8 warps
// split the tile 4 ways along the columns and 2 ways along the pairs; each
// warp owns 32 columns and 64 pairs, and loads its fragments with `ldmatrix`.
//
// A pipeline stage holds two MMA k steps, 64 bytes, of each of the 128 weight
// rows and 128 pairs: each L2 request then covers two sectors, and the L2's
// request rate binds less. The four 16-byte units of each row are XOR-swizzled
// so that the 8 rows one `ldmatrix` reads fall in distinct banks. Scales load
// into a ring of 2 slots of 16 bytes per row, each slot covering 4 NVFP4 k
// steps (4 E4M3 bytes per step) or 16 MXFP8 k steps (one E8M0 byte), in
// pieces of 8 (NVFP4) or 4 (MXFP8) bytes as their steps come up. Two stages
// and two CTAs per SM.
constexpr int kQTileT = 128;
constexpr int kQRowBytes = 64;
constexpr int kQStageSteps = kQRowBytes / 32;
constexpr int kQRows = kTileN + kQTileT;
constexpr int kQSlots = 2;
constexpr int kQSlotRow = 16;
#if SIPHON_SM89
constexpr int kQStages = 2;
constexpr int kQStageBytes = kQRows * kQRowBytes;
constexpr int kQShared = kQStages * kQStageBytes + kQSlots * kQRows * kQSlotRow;
#else
// Blackwell sm_120a asymmetric 3-stage TMA weight ring (24,576 B) + 2-stage gathered input ring
// (16,384 B) + 2 scale slots (8,192 B) + 128B mbarriers = 49,280 B dynamic (+ 512 B pair_outer
// = 49,792 B <= 50,688 B -> 2 CTAs/SM = 16 warps/SM with 2-stage-ahead TMA weight prefetch!).
constexpr int kQWStages = 3;
constexpr int kQXStages = 2;
constexpr int kQWStageBytes = kTileN * kQRowBytes;
constexpr int kQXStageBytes = kQTileT * kQRowBytes;
constexpr int kQXBase = kQWStages * kQWStageBytes;
constexpr int kQSlotsBase = kQXBase + kQXStages * kQXStageBytes;
constexpr int kQBarsBase = kQSlotsBase + kQSlots * kQRows * kQSlotRow;
constexpr int kQShared = kQBarsBase + 128;
#endif
static_assert(kQTileT * kOutStride * 2 <= kQShared, "the epilogue staging fits");

template <bool kFp4>
struct QFormat {
    // k steps per scale slot; bytes and k steps of one scale piece per row;
    // values per scale.
    static constexpr int kSlotSteps = kFp4 ? 4 : 16;
    static constexpr int kPiece = kFp4 ? 8 : 4;
    static constexpr int kPieceSteps = kFp4 ? 2 : 4;
    static constexpr int kGroup = kFp4 ? 16 : 32;
};

// Byte offset of 16-byte unit `u` (0 to 3) of row `row` in a stage.
__device__ __forceinline__ int q_offset(int row, int u) {
    return row * kQRowBytes + ((u ^ (row >> 1 & 3)) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Block-scaled FP4 and FP8 MMAs with F32 accumulation (sm_120a), and unscaled
// FP8 MMA (`m16n8k32.row.col.f32.e4m3.e4m3.f32`, 330 TFLOP/s) for Ada `sm_89`.
// Lanes t = 0 and 1 of each quad pass the A scales of rows g and g + 8. The B
// scales of column g come from lane `kThreadB` of each quad (NVFP4: four E4M3
// bytes, one per 16 values), or from byte `kByte` of every lane's register
// (MXFP8: one E8M0 byte per 32 values, A scales too).
#if SIPHON_SM89
__device__ __forceinline__ void mma_fp8_fma_sm89(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                                 uint32_t b1, float s0, float s1) {
    float d0, d1, d2, d3;
    const float zero = 0.f;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(zero));
    c[0] = __fmaf_rn(d0, s0, c[0]);
    c[1] = __fmaf_rn(d1, s0, c[1]);
    c[2] = __fmaf_rn(d2, s1, c[2]);
    c[3] = __fmaf_rn(d3, s1, c[3]);
}

__device__ __forceinline__ void mma_fp8_f16_fma_sm89(float (&c)[4], const uint32_t (&a)[4],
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

__device__ __forceinline__ void mma_fp8_f16_init_sm89(uint32_t& h0, uint32_t& h1,
                                                      const uint32_t (&a)[4], uint32_t b0,
                                                      uint32_t b1) {
    const uint32_t zero = 0u;
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(zero));
}

__device__ __forceinline__ void mma_fp8_f16_acc_sm89(uint32_t& h0, uint32_t& h1,
                                                     const uint32_t (&a)[4], uint32_t b0,
                                                     uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <int kThreadB>
__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                            uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
#if SIPHON_SM89
    __trap();
#else
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        "e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%14,%15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(0)), "h"(uint16_t(0)), "r"(scale_b), "h"(uint16_t(0)),
          "h"(uint16_t(kThreadB)));
#endif
}

template <int kByte>
__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                            uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
#if SIPHON_SM89
    __trap();
#else
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
        "e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%14,%15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(kByte)), "h"(uint16_t(0)), "r"(scale_b), "h"(uint16_t(kByte)),
          "h"(uint16_t(0)));
#endif
}

// One CTA of the quantized GEMM: 128 output columns of one tile of up to 128
// pairs of one expert. `xq`, `xq_scales` and `xq_outer` hold the quantized
// inputs; `xq_outer` (NVFP4 only) is each input row's outer scale. On sm_120a,
// uses asymmetric 3-stage 2D TMA weights + 2-stage `cp.async` gathered inputs.
template <bool kFp4, bool kSwiglu, bool kQuantOut = false, bool kCombine = false,
          bool kCombineF16 = false>
__device__ void expert_gemm_q(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xq_scales,
                              const float* __restrict__ xq_outer,
                              const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
                              const float* __restrict__ global_scale,
                              __nv_bfloat16* __restrict__ out, const int* __restrict__ perm,
                              const int4* __restrict__ tiles, const int* __restrict__ group_counts,
                              const TensorMap& w_tmap, int n, int k, int inputs_per_row,
                              float gate_softcap, float up_softcap,
                              uint8_t* __restrict__ out_val = nullptr,
                              uint8_t* __restrict__ out_scl = nullptr,
                              float* __restrict__ out_outer = nullptr,
                              float* __restrict__ out_f32 = nullptr,
                              const float* __restrict__ router_weights = nullptr) {
    using F = QFormat<kFp4>;
    const int tile_count = group_counts[0];
    const int n0 = int(blockIdx.x) * kTileN;
    const int tid = int(threadIdx.x);
    if (int(blockIdx.y) == tile_count) {
        if constexpr (kQuantOut) {
            nan_rows_q<kFp4>(out_val, out_scl, out_outer, perm, group_counts, n, n0);
        } else if constexpr (kCombineF16) {
            nan_rows_combine_f16(reinterpret_cast<__half*>(out), router_weights, perm, group_counts,
                                 n, n0);
        } else if constexpr (kCombine) {
            nan_rows_combine(out_f32, router_weights, perm, group_counts, n, n0);
        } else {
            nan_rows<kSwiglu>(out, perm, group_counts, n, n0);
        }
        return;
    }
    if (int(blockIdx.y) > tile_count) {
        return;
    }

    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;

    // Keep dynamic `q_smem` 128-byte aligned (static `pair_outer` is 512 B = 4 * 128 B).
    extern __shared__ __align__(128) uint8_t q_smem[];
    uint8_t* const smem = q_smem;
    const uint32_t smem0 = smem_addr(smem);
    const size_t row_bytes = kFp4 ? k / 2 : k;
    const int stages = int(row_bytes) / kQRowBytes;
#if SIPHON_SM89
    uint8_t* const slots = smem + kQStages * kQStageBytes;
    (void)w_tmap;
#else
    uint8_t* const slots = smem + kQSlotsBase;
    uint64_t* const w_bar = reinterpret_cast<uint64_t*>(smem + kQBarsBase);
    (void)weight;
    const int32_t w_row0 = expert * n + n0;
    auto load_w = [&](int index, int w_stage) {
        if (tid == 0) {
            const uint32_t bar = smem_addr(&w_bar[w_stage]);
            mbar_arrive_expect_tx(bar, uint32_t(kQWStageBytes));
            tma_load_2d(smem0 + w_stage * kQWStageBytes, &w_tmap, index * kQRowBytes, w_row0, bar);
        }
    };
    // Thread 0 is the sole producer & waiter on `w_bar`, so it initializes the mbarriers and
    // fires the first 2 weight TMA stages immediately (no extra __syncthreads()!) in parallel
    // with `perm` / `xq_outer` gathers by all other threads.
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kQWStages; ++s) {
            mbar_init(smem_addr(&w_bar[s]), 1u);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (0 < stages) {
            load_w(0, 0);
        }
        if (1 < stages) {
            load_w(1, 1);
        }
    }
#endif
    __shared__ float pair_outer[kQTileT];

    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g = lane / 4;
    const int t = lane % 4;
    const int col0 = warp % 4 * 32;
    const int pair0 = warp / 4 * 64;

    const size_t scale_row_bytes = k / F::kGroup;
#if !SIPHON_SM89
    const bool scale_vec16 = kFp4 && (scale_row_bytes % 16 == 0);
#endif
    const bool scale_vec8 = !kFp4 && (scale_row_bytes % 8 == 0);
    const int copy_unit = tid % 4;
    const uint32_t dst0 = uint32_t(q_offset(tid / 4, copy_unit));
    const int a_row = col0 + lane % 8 + 8 * (lane / 8 % 2);
#if SIPHON_SM89
    const int b_pair = kTileN + pair0 + lane % 8 + 8 * (lane / 16);
#else
    const int b_pair_local = pair0 + lane % 8 + 8 * (lane / 16);
    const int scale_row = col0 + g + 8 * (t & 1);
    const int scale_pair = kTileN + pair0 + lane;
#endif

    auto input_of = [&](int pair) {
        const int entry = perm[start + (pair < count ? pair : 0)];
        return inputs_per_row == 1 ? entry / kSlots : entry;
    };

    const int active_pairs = min((count + 7) & ~7, kQTileT);
#if SIPHON_SM89
    const uint8_t* weight_src[2];
    int weight_bytes[2];
    const uint8_t* input_src[2];
    int input_bytes[2];
    uint32_t input_load_mask = 0u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = tid / 4 + 64 * i;
        const bool valid = n0 + row < n;
        weight_bytes[i] = valid ? 16 : 0;
        weight_src[i] = weight + (size_t(expert) * n + n0 + (valid ? row : 0)) * row_bytes +
                        copy_unit * 16;
        input_src[i] = xq + size_t(input_of(row)) * row_bytes + copy_unit * 16;
        input_bytes[i] = row < count ? 16 : 0;
        input_load_mask |= uint32_t(row < active_pairs) << i;
    }
    const bool scale_load = tid < kTileN ? (n0 + tid < n) : (tid - kTileN < active_pairs);
#else
    // Pack input byte-offsets (32-bit; max buffer is 32,768 pairs * 2,304 B = 75 MiB << 4 GiB)
    // and load/valid/scale flags into a single register, adding the loop-variant offset in 32-bit
    // so ptxas avoids hoisting 64-bit input pointers across the K-loop.
    uint32_t input_off[2];
    uint32_t copy_mask = 0u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = tid / 4 + 64 * i;
        input_off[i] = uint32_t(size_t(input_of(row)) * row_bytes + size_t(copy_unit * 16));
        copy_mask |= uint32_t(row < count) << i;
        copy_mask |= uint32_t(row < active_pairs) << (2 + i);
    }
    const bool scale_load_flag = tid < kTileN ? (n0 + tid < n) : (tid - kTileN < active_pairs);
    copy_mask |= uint32_t(scale_load_flag) << 4;
    copy_mask |= uint32_t(scale_vec16) << 5;
    copy_mask |= uint32_t(scale_vec8) << 6;
#endif
    const uint8_t* scale_src =
        tid < kTileN
            ? scales + (size_t(expert) * n + n0 + (n0 + tid < n ? tid : 0)) * scale_row_bytes
            : xq_scales + size_t(input_of(tid - kTileN)) * scale_row_bytes;
    if ((kFp4 || SIPHON_SM89) && tid < kQTileT) {
        pair_outer[tid] = xq_outer[input_of(tid)];
    }

#if !SIPHON_SM89
    if (((tile.w & 1) != 0) && n0 + warp * 16 < n && lane == 0) {
        const size_t warp_first_row = size_t(expert) * n + n0 + warp * 16;
        prefetch_l2_bulk(scales + warp_first_row * scale_row_bytes,
                         uint32_t(16 * scale_row_bytes));
    }

    auto load_xs = [&](int index, int x_stage) {
        const int step = index * kQStageSteps;
        if ((copy_mask >> 4) & 1u) {
            uint8_t* slot_row =
                slots + step / F::kSlotSteps % kQSlots * (kQRows * kQSlotRow) + tid * kQSlotRow;
            if ((copy_mask >> 5) & 1u) {
                if (step % 4 == 0) {
                    cp_async16(slot_row, scale_src + (step / 4) * 16, 16);
                }
            } else if ((copy_mask >> 6) & 1u) {
                if (step % 8 == 0) {
                    cp_async_small<8>(slot_row + (step % 16 / 8) * 8,
                                      scale_src + (step / 8) * 8);
                }
            } else if (step % F::kPieceSteps == 0) {
                const int piece = step / F::kPieceSteps;
                uint8_t* dst = slot_row + step % F::kSlotSteps / F::kPieceSteps * F::kPiece;
                cp_async_small<F::kPiece>(dst, scale_src + piece * F::kPiece);
            }
        }
        uint8_t* const xbase = smem + kQXBase + x_stage * kQXStageBytes;
        const uint32_t offset = uint32_t(index * kQRowBytes);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if ((copy_mask >> (2 + i)) & 1u) {
                const uint8_t* const src = xq + size_t(input_off[i] + offset);
                const int bytes = ((copy_mask >> i) & 1u) ? 16 : 0;
                if constexpr (kCombine || kCombineF16) {
                    cp_async16_evict_first(xbase + dst0 + i * 4096, src, bytes);
                } else {
                    cp_async16(xbase + dst0 + i * 4096, src, bytes);
                }
            }
        }
    };
#else
    auto load_stage = [&](int index, int stage) {
        uint8_t* base = smem + stage * kQStageBytes;
        const int step = index * kQStageSteps;
        if (scale_load && tid < kTileN) {
            uint8_t* slot_row =
                slots + step / F::kSlotSteps % kQSlots * (kQRows * kQSlotRow) + tid * kQSlotRow;
            if (scale_vec8) {
                if (step % 8 == 0) {
                    cp_async_small<8>(slot_row + (step % 16 / 8) * 8,
                                      scale_src + (step / 8) * 8);
                }
            } else if (step % F::kPieceSteps == 0) {
                const int piece = step / F::kPieceSteps;
                uint8_t* dst = slot_row + step % F::kSlotSteps / F::kPieceSteps * F::kPiece;
                cp_async_small<F::kPiece>(dst, scale_src + piece * F::kPiece);
            }
        }
        const int offset = index * kQRowBytes;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(base + dst0 + i * 4096, weight_src[i] + offset, weight_bytes[i]);
            if ((input_load_mask >> i) & 1u) {
                cp_async16(base + dst0 + 8192 + i * 4096, input_src[i] + offset, input_bytes[i]);
            }
        }
    };
#endif

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                acc[i][j][v] = 0.f;
            }

#if SIPHON_SM89
#pragma unroll
    for (int s = 0; s < kQStages - 1; ++s) {
        if (s < stages) {
            load_stage(s, s);
        }
        cp_async_commit();
    }
#else
    if (0 < stages) {
        load_xs(0, 0);
    }
    cp_async_commit();
#endif

    auto compute_stage = [&]<int kFragments, int kSub0, int kSub1>(int step, int w_stage,
                                                                   int x_stage) {
#if SIPHON_SM89
        (void)x_stage;
        if constexpr (kFp4) {
            __trap();
        } else {
            const uint32_t base = smem0 + w_stage * kQStageBytes;
            const uint8_t* slot =
                slots + step / F::kSlotSteps % kQSlots * (kQRows * kQSlotRow);
            const int word = step % 16 / 4;
            const uint32_t sa_lo0 =
                *reinterpret_cast<const uint32_t*>(slot + (col0 + g) * kQSlotRow + 4 * word);
            const uint32_t sa_hi0 = *reinterpret_cast<const uint32_t*>(
                slot + (col0 + g + 8) * kQSlotRow + 4 * word);
            const uint32_t sa_lo1 = *reinterpret_cast<const uint32_t*>(
                slot + (col0 + 16 + g) * kQSlotRow + 4 * word);
            const uint32_t sa_hi1 = *reinterpret_cast<const uint32_t*>(
                slot + (col0 + 16 + g + 8) * kQSlotRow + 4 * word);

            auto run_sub = [&]<int kSub>(int sub) {
                uint32_t a[2][4];
                ldmatrix_x4(a[0], base + q_offset(a_row, 2 * sub + lane / 16));
                ldmatrix_x4(a[1], base + q_offset(a_row + 16, 2 * sub + lane / 16));
                const float s_lo[2] = {e8m0((sa_lo0 >> (8 * kSub)) & 0xffu),
                                       e8m0((sa_lo1 >> (8 * kSub)) & 0xffu)};
                const float s_hi[2] = {e8m0((sa_hi0 >> (8 * kSub)) & 0xffu),
                                       e8m0((sa_hi1 >> (8 * kSub)) & 0xffu)};
                constexpr int kQCount = (kFragments + 1) / 2;
                uint32_t b[2][4];
                ldmatrix_x4(b[0], base + q_offset(b_pair, 2 * sub + lane / 8 % 2));
#pragma unroll
                for (int q = 0; q < kQCount; ++q) {
                    const int cur = q & 1;
                    if (q + 1 < kQCount) {
                        ldmatrix_x4(b[cur ^ 1], base + q_offset(b_pair + 16 * (q + 1),
                                                                2 * sub + lane / 8 % 2));
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * q + h;
                        if (j < kFragments) {
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                mma_fp8_fma_sm89(acc[i][j], a[i], b[cur][2 * h],
                                                 b[cur][2 * h + 1], s_lo[i], s_hi[i]);
                            }
                        }
                    }
                }
            };
            run_sub.template operator()<kSub0>(0);
            run_sub.template operator()<kSub1>(1);
        }
#else
        const uint32_t w_base = smem0 + w_stage * kQWStageBytes;
        const uint32_t x_base = smem0 + kQXBase + x_stage * kQXStageBytes;
        const uint8_t* slot = slots + step / F::kSlotSteps % kQSlots * (kQRows * kQSlotRow);
        uint32_t sb[8];
        uint32_t sa_fp8[2] = {};
        if constexpr (kFp4) {
            uint32_t r[4];
            ldmatrix_x4(r, smem_addr(slot) + scale_pair * kQSlotRow);
            sb[0] = r[0]; sb[1] = r[1]; sb[2] = r[2]; sb[3] = r[3];
            if constexpr (kFragments > 4) {
                ldmatrix_x4(r, smem_addr(slot) + (scale_pair + 32) * kQSlotRow);
                sb[4] = r[0]; sb[5] = r[1]; sb[6] = r[2]; sb[7] = r[3];
            }
        } else {
            const int word = step % 16 / 4;
            sa_fp8[0] =
                *reinterpret_cast<const uint32_t*>(slot + scale_row * kQSlotRow + 4 * word);
            sa_fp8[1] = *reinterpret_cast<const uint32_t*>(
                slot + (scale_row + 16) * kQSlotRow + 4 * word);
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                sb[j] = *reinterpret_cast<const uint32_t*>(
                    slot + (kTileN + pair0 + 8 * j + g) * kQSlotRow + 4 * word);
            }
        }

        auto run_sub = [&]<int kSub>(int sub_step, int sub) {
            uint32_t a[2][4];
            ldmatrix_x4(a[0], w_base + q_offset(a_row, 2 * sub + lane / 16));
            ldmatrix_x4(a[1], w_base + q_offset(a_row + 16, 2 * sub + lane / 16));
            uint32_t sa[2];
            if constexpr (kFp4) {
                const int word = sub_step % 4;
                sa[0] =
                    *reinterpret_cast<const uint32_t*>(slot + scale_row * kQSlotRow + 4 * word);
                sa[1] = *reinterpret_cast<const uint32_t*>(
                    slot + (scale_row + 16) * kQSlotRow + 4 * word);
            } else {
                sa[0] = sa_fp8[0];
                sa[1] = sa_fp8[1];
            }
            constexpr int kQCount = (kFragments + 1) / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], x_base + q_offset(b_pair_local, 2 * sub + lane / 8 % 2));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                x_base + q_offset(b_pair_local + 16 * (q + 1),
                                                  2 * sub + lane / 8 % 2));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + h;
                    if (j < kFragments) {
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            if constexpr (kFp4) {
                                mma_fp4<kSub>(acc[i][j], a[i], b[cur][2 * h], b[cur][2 * h + 1],
                                              sa[i], sb[j]);
                            } else {
                                mma_fp8<kSub>(acc[i][j], a[i], b[cur][2 * h], b[cur][2 * h + 1],
                                              sa[i], sb[j]);
                            }
                        }
                    }
                }
            }
        };

        run_sub.template operator()<kSub0>(step, 0);
        run_sub.template operator()<kSub1>(step + 1, 1);
#endif
    };

    const int fragments = min(max((count - pair0 + 7) / 8, 0), 8);
    auto main_loop = [&]<int kFragments>() {
#if SIPHON_SM89
        for (int index0 = 0; index0 < stages; index0 += kQStages) {
#pragma unroll
            for (int stage = 0; stage < kQStages; ++stage) {
                const int index = index0 + stage;
                if (index < stages) {
                    cp_async_wait<kQStages - 2>();
                    __syncthreads();
                    const int next = index + kQStages - 1;
                    if (next < stages) {
                        load_stage(next, (stage + kQStages - 1) % kQStages);
                    }
                    cp_async_commit();
                    if constexpr (kFragments > 0) {
                        const int step = index * kQStageSteps;
                        if (stage % 2 == 0) {
                            compute_stage.template operator()<kFragments, 0, 1>(step, stage, stage);
                        } else {
                            compute_stage.template operator()<kFragments, 2, 3>(step, stage, stage);
                        }
                    }
                }
            }
        }
#else
        // Unroll by 2 (matching kQXStages=2 and MMA scale byte parity) while tracking the
        // 3-stage TMA weight ring with 2 registers so the kernel stays <= 128 regs / 0 spills.
        int wst = 0;
        uint32_t w_phase = 0u;
        for (int index0 = 0; index0 < stages; index0 += 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int index = index0 + u;
                if (index < stages) {
                    const int cur_wst = wst;
                    const uint32_t cur_phase = w_phase;
                    const int next_w_slot = cur_wst == 0 ? 2 : cur_wst - 1;
                    if (++wst == 3) {
                        wst = 0;
                        w_phase ^= 1u;
                    }
                    cp_async_wait<0>();
                    if (tid == 0) {
                        mbar_wait(smem_addr(&w_bar[cur_wst]), cur_phase);
                    }
                    __syncthreads();
                    if (index + 2 < stages) {
                        load_w(index + 2, next_w_slot);
                    }
                    if (index + 1 < stages) {
                        load_xs(index + 1, u ^ 1);
                    }
                    cp_async_commit();
                    if constexpr (kFragments > 0) {
                        const int step = index * kQStageSteps;
                        if (u == 0) {
                            compute_stage.template operator()<kFragments, 0, 1>(step, cur_wst, u);
                        } else {
                            compute_stage.template operator()<kFragments, 2, 3>(step, cur_wst, u);
                        }
                    }
                }
            }
        }
#endif
    };
    switch (fragments) {
        case 0: main_loop.template operator()<0>(); break;
        case 1: main_loop.template operator()<1>(); break;
        case 2: main_loop.template operator()<2>(); break;
        case 3: main_loop.template operator()<3>(); break;
        case 4: main_loop.template operator()<4>(); break;
        case 5: main_loop.template operator()<5>(); break;
        case 6: main_loop.template operator()<6>(); break;
        case 7: main_loop.template operator()<7>(); break;
        default: main_loop.template operator()<8>(); break;
    }
    cp_async_wait<0>();
    __syncthreads();

    __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
    // Reload tile metadata and thread coordinates in the epilogue (matching `expert_gemm_q8`)
    // so they are dead during the K-loop and `expert_gemm_q_nvfp4_*` stay spill-free / minimal.
    const int4 ep_tile = tiles[blockIdx.y];
    const int ep_expert = ep_tile.x;
    const int ep_start = ep_tile.y;
    const int ep_count = ep_tile.z;
    const int ep_tid = int(threadIdx.x);
    const int ep_lane = ep_tid % 32;
    const int ep_warp = ep_tid / 32;
    const int ep_g = ep_lane / 4;
    const int ep_t = ep_lane % 4;
    const int ep_col0 = ep_warp % 4 * 32;
    const int ep_pair0 = ep_warp / 4 * 64;
    float w_scale = 1.f;
    if constexpr (kFp4) {
        w_scale = __fdiv_rn(global_scale[ep_expert], kNvfp4ScaleEnc);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pair = ep_pair0 + j * 8 + 2 * ep_t;
        float s0 = 1.f;
        float s1 = 1.f;
        if constexpr (kFp4) {
            s0 = __fmul_rn(pair_outer[pair], w_scale);
            s1 = __fmul_rn(pair_outer[pair + 1], w_scale);
        }
#if SIPHON_SM89
        if constexpr (!kFp4) {
            s0 = pair_outer[pair];
            s1 = pair_outer[pair + 1];
        }
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = ep_col0 + 16 * i + ep_g;
            staged[pair * kOutStride + col] = __float2bfloat16(acc[i][j][0] * s0);
            staged[(pair + 1) * kOutStride + col] = __float2bfloat16(acc[i][j][1] * s1);
            staged[pair * kOutStride + col + 8] = __float2bfloat16(acc[i][j][2] * s0);
            staged[(pair + 1) * kOutStride + col + 8] = __float2bfloat16(acc[i][j][3] * s1);
        }
    }
    __syncthreads();
    if constexpr (kQuantOut) {
        write_tile_swiglu_quant<kFp4, false>(staged, out_val, out_scl, out_outer, perm + ep_start,
                                             ep_count, n, n0, gate_softcap, up_softcap);
    } else if constexpr (kCombineF16) {
        write_tile_combine_f16(staged, reinterpret_cast<__half*>(out), router_weights,
                               perm + ep_start, ep_count, n, n0);
    } else if constexpr (kCombine) {
        write_tile_combine(staged, out_f32, router_weights, perm + ep_start, ep_count, n, n0);
    } else {
        write_tile<kSwiglu>(staged, out, perm + ep_start, ep_count, n, n0, gate_softcap,
                            up_softcap);
    }
}

// ---------------------------------------------------------------------------
// FP8 activations for the NVFP4 experts (opt-in): E2M1 weights with their E4M3
// scale per 16 values, against MXFP8 inputs (E4M3 values, a UE8M0 scale per 32;
// `quantize_rows_fp8`), on the block-scaled FP8 MMA (`kind::mxf8f6f4`,
// m16n8k32), whose scales are UE8M0 per 32 values.
//
// An E2M1 value times its E4M3 scale has up to 6 significant bits, more than
// E4M3's 4. So each weight w is split into two E4M3 values, w = 2^e (hi +
// lo / 16), where 2^e, one per weight row and 32 values, is the larger of the
// two group scales' powers of two divided by 32, hi is w / 2^e truncated to 4
// significant bits, and lo the rest times 16. Each k step of 32 runs one MMA
// on hi with A scale 2^e and one on lo with A scale 2^(e - 4), both
// accumulating in F32, with the input's UE8M0 scale as B scale. The split is
// exact while the two group scales of a block are within a factor of 2^10 of
// each other (as E4M3 exponents, a subnormal counting as 2^-6), so that every
// part stays inside E4M3's normal range; `nvfp4_scale_spread` checks it. The
// checkpoint's largest ratio is 2^5. Every product is then exact, and the sums
// are F32, as for the BF16 inputs.
//
// Write a scale as M 2^(f - 10), with M its 4-bit significand (0 to 15) and f
// its exponent field (a subnormal taking field 1), and let F be the larger
// field of the block's two scales. Then w / 2^e = v M 2^(2 - (F - f)) for the
// E2M1 magnitude v, with e = F - 12. hi and lo bytes thus depend only on v, M
// and the gap F - f, so each CTA first builds a table of them in shared memory:
// for each M and gap, 8 hi and 8 lo bytes indexed by the E2M1 magnitude. A
// lane decodes its 8 values with `prmt` lookups into its row's entry and adds
// each nibble's sign.
//
// Tiles of 128 weight rows by 128 pairs as in `expert_gemm_q`, two CTAs per
// SM, but each of the 8 warps takes 16 columns and all 128 pairs, so that each
// weight is decoded once. A stage holds 64 k values: 32 bytes of each weight
// row and 64 of each input row, in 3 stages. Lane (g, t) loads
// bytes 4t..4t+3 of a weight row's 16-byte unit, values 8t..8t+7 of the k step,
// all of one group (t / 2), and decodes them into A registers a0 (values
// 8t..8t+3) and a2 (8t+4..8t+7) of rows g and g + 8. `quantize_rows_fp8`
// stores each input block so that the same lane's B registers hold the same
// values.
//
// Scales load into the ring of `expert_gemm_q`: a slot of 16 bytes per row
// covers 4 stages (256 values): 16 E4M3 weight scales, or 8 UE8M0 input scales
// in its first 8 bytes. Pieces of 2 stages load with every even stage.
#if SIPHON_SM89
// sm_89 uses per-row F32 input scales in `pair_outer`, so input scale slots are unused
// and the decode table only needs the 8-byte rounded E4M3 half. Trimming both drops
// dynamic+static shared memory to 42,880 B (<= 50 KiB -> 2 CTAs/SM on Ada).
constexpr int kQ8TileT = kQTileT;
constexpr int kQ8Stages = 3;
constexpr int kQ8ScaleRows = kTileN;
constexpr int kQ8TableEntryBytes = 8;
#else
constexpr int kQ8TileT = kQTileT;
constexpr int kQ8Stages = 3;
constexpr int kQ8ScaleRows = kQRows;
constexpr int kQ8TableEntryBytes = 16;
#endif
constexpr int kQ8WeightRow = 32;
constexpr int kQ8InputRow = 64;
constexpr int kQ8Weights = kTileN * kQ8WeightRow;
constexpr int kQ8StageBytes = kQ8Weights + kQ8TileT * kQ8InputRow;
// Largest exponent difference of the two E4M3 scales of a 32-value block for
// which the split is exact, and the decode table's entries: 16 significands
// by gaps 0 to kQ8MaxSpread (8 bytes each on sm_89, 16 bytes on sm_120a).
constexpr int kQ8MaxSpread = 10;
constexpr int kQ8TableEntries = 16 * (kQ8MaxSpread + 1);
constexpr int kQ8Slots = 2;
constexpr int kQ8Table = kQ8Stages * kQ8StageBytes + kQ8Slots * kQ8ScaleRows * kQSlotRow;
constexpr int kQ8Shared = kQ8Table + kQ8TableEntries * kQ8TableEntryBytes;
static_assert(kQ8TileT * kOutStride * 2 <= kQ8Table, "the epilogue staging fits");

// Byte offsets in a stage of 16-byte unit `u` of weight row `row` (u < 2) and of
// input row `pair` (u < 4), swizzled so that the 8 rows one `ldmatrix` reads
// fall in distinct banks.
__device__ __forceinline__ int q8_weight_offset(int row, int u) {
    return row * kQ8WeightRow + ((u ^ (row >> 2 & 1)) << 4);
}

__device__ __forceinline__ int q8_input_offset(int pair, int u) {
    return kQ8Weights + pair * kQ8InputRow + ((u ^ (pair >> 1 & 3)) << 4);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
    return d;
}

// The decode table entry of significand M and gap d, as thread `M (kQ8MaxSpread
// + 1) + d` builds it: for each E2M1 magnitude v (0, 0.5, 1, 1.5, 2, 3, 4, 6),
// the E4M3 bytes of hi = v M 2^(2 - d) truncated to 4 significant bits (bytes
// 0-7) and of lo = 16 (v M 2^(2 - d) - hi) (bytes 8-15). Both are exact: the
// product has at most 6 significant bits and lies in E4M3's normal range for
// d up to kQ8MaxSpread when M is 8 or more (a normal scale).
template <bool kScale4 = false>
__device__ void q8_table_entry(uint8_t* entry, int index) {
    const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
#if SIPHON_SM89
    if constexpr (kScale4) {
        // Constant per-row scale_base path: gap in {0, 1, 2}, indexed as (d << 4) | m.
        // Scaled by 1/16 (|w| <= 22.5) so 2 K=32 steps (K=64 = 1 stage) stay
        // <= 63,360 < 65,504 in f16-acc FP8 MMA without per-step scaling.
        const int d = index >> 4;
        const int m = index & 15;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float w = magnitudes[v] * float(m) * exp2f(float(-2 - d));
            entry[v] = __nv_fp8_e4m3(w).__x;
        }
        return;
    }
#endif
    const int m = index / (kQ8MaxSpread + 1);
    const int d = index % (kQ8MaxSpread + 1);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
#if SIPHON_SM89
        // Single-pass rounded E4M3 weight scaled by 1/8 (|w| <= 45.0) so
        // 32 * |w| * |b| <= 32 * 45 * 44 = 63,360 < 65,504 (overflow-proof
        // for Ada's 660 TFLOP/s f16-acc FP8 MMA).
        const float w = magnitudes[v] * float(m) * exp2f(float(-1 - d));
        entry[v] = __nv_fp8_e4m3(w).__x;
#else
        const float w = magnitudes[v] * float(m) * exp2f(float(2 - d));
        // Truncated to 3 mantissa bits.
        const float hi = __uint_as_float(__float_as_uint(w) & 0xfff00000u);
        entry[v] = __nv_fp8_e4m3(hi).__x;
        entry[8 + v] = __nv_fp8_e4m3((w - hi) * 16.f).__x;
#endif
    }
}

// E4M3 exponent field of a scale byte, a subnormal taking field 1.
__device__ __forceinline__ uint32_t scale_field(uint32_t byte) {
    return max((byte & 0x7fu) >> 3, 1u);
}

#if SIPHON_SM89
// Single-pass E2M1x8 -> rounded E4M3x8 decode through the 8-byte table entry ({rn0, rn1}).
__device__ __forceinline__ void decode_e2m1x8_sm89(uint32_t x, uint2 entry, uint32_t (&rn)[2]) {
    const uint32_t magnitude = x & 0x77777777u;
    const uint32_t up = x << 4;
    const uint32_t sign0 = prmt(up, x, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt(up, x, 0xfbeau) & 0x80808080u;
    rn[0] = prmt(entry.x, entry.y, magnitude) | sign0;
    rn[1] = prmt(entry.x, entry.y, magnitude >> 16) | sign1;
}
#else
// The 8 E2M1 weights of one lane's row (a word, low nibble first) through the
// decode table entry {hi0, hi1, lo0, lo1}: hi of values 0-3 in `hi[0]`, 4-7 in
// `hi[1]`, and lo.
__device__ __forceinline__ void split_e2m1x8(uint32_t x, uint4 entry, uint32_t (&hi)[2],
                                             uint32_t (&lo)[2]) {
    const uint32_t magnitude = x & 0x77777777u;
    // Byte i of `up` has the sign of nibble 2i in its top bit, byte i of x that
    // of nibble 2i + 1; prmt's sign mode spreads them to bytes.
    const uint32_t up = x << 4;
    const uint32_t sign0 = prmt(up, x, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt(up, x, 0xfbeau) & 0x80808080u;
    hi[0] = prmt(entry.x, entry.y, magnitude) | sign0;
    hi[1] = prmt(entry.x, entry.y, magnitude >> 16) | sign1;
    lo[0] = prmt(entry.z, entry.w, magnitude) | sign0;
    lo[1] = prmt(entry.z, entry.w, magnitude >> 16) | sign1;
}

// c += a b, block-scaled FP8: the A scales of rows g and g + 8 from byte 0 of
// lanes 4g and 4g + 1's `scale_a`, the B scales of column g from byte 0 of lane
// 4g's `scale_b`.
__device__ __forceinline__ void mma_fp8_scaled(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                               uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
        "e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, "
        "{%11,%11}, {%12}, {%11,%11};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(0)), "r"(scale_b));
}
#endif

// One CTA of the FP8-activation NVFP4 GEMM: 128 output columns of one tile of
// up to 128 pairs of one expert. `xq` and `xq_scales` come from
// `quantize_rows_fp8`.
template <bool kSwiglu, bool kQuantOut = false, bool kScale4 = false, bool kCombine = false,
          bool kCombineF16 = false>
__device__ void expert_gemm_q8(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xq_scales,
                               const float* __restrict__ xq_outer,
                               const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scales,
                               const uint8_t* __restrict__ scale_base,
                               const float* __restrict__ global_scale,
                               __nv_bfloat16* __restrict__ out, const int* __restrict__ perm,
                               const int4* __restrict__ tiles, const int* __restrict__ group_counts,
                               int n, int k, int inputs_per_row, float gate_softcap,
                               float up_softcap, uint8_t* __restrict__ out_val = nullptr,
                               uint8_t* __restrict__ out_scl = nullptr,
                               float* __restrict__ out_outer = nullptr,
                               float* __restrict__ out_f32 = nullptr,
                               const float* __restrict__ router_weights = nullptr) {
    const int tile_count = group_counts[0];
    const int n0 = blockIdx.x * kTileN;
    const int tid = threadIdx.x;
    if (int(blockIdx.y) == tile_count) {
        if constexpr (kQuantOut) {
            nan_rows_q<false>(out_val, out_scl, out_outer, perm, group_counts, n, n0);
        } else if constexpr (kCombineF16) {
            nan_rows_combine_f16(reinterpret_cast<__half*>(out), router_weights, perm, group_counts,
                                 n, n0);
        } else if constexpr (kCombine) {
            nan_rows_combine(out_f32, router_weights, perm, group_counts, n, n0);
        } else {
            nan_rows<kSwiglu>(out, perm, group_counts, n, n0);
        }
        return;
    }
    if (int(blockIdx.y) > tile_count) {
        return;
    }
    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const slots = smem + kQ8Stages * kQ8StageBytes;
#if SIPHON_SM89
    const uint2* const table = reinterpret_cast<const uint2*>(smem + kQ8Table);
    __shared__ float pair_outer[kQ8TileT];
#else
    const uint4* const table = reinterpret_cast<const uint4*>(smem + kQ8Table);
    (void)xq_outer;
#endif
    // The main loop's first barrier publishes the table (and `pair_outer` on sm_89).
#if SIPHON_SM89
    constexpr int kTableCount = kScale4 ? 48 : kQ8TableEntries;
    if (tid < kTableCount) {
        q8_table_entry<kScale4>(smem + kQ8Table + kQ8TableEntryBytes * tid, tid);
    }
#else
    if (tid < kQ8TableEntries) {
        q8_table_entry<false>(smem + kQ8Table + kQ8TableEntryBytes * tid, tid);
    }
#endif

    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g = lane / 4;
    const int t = lane % 4;
    // This warp's 16 columns; it takes all `kQ8TileT` pairs.
    const int col0 = warp * 16;

    const size_t weight_row_bytes = k / 2;
    auto input_of = [&](int pair) {
        const int entry = perm[start + (pair < count ? pair : 0)];
        return inputs_per_row == 1 ? entry / kSlots : entry;
    };
#if SIPHON_SM89
    if (tid < kQ8TileT) {
        pair_outer[tid] = xq_outer[input_of(tid)];
    }
#endif

    // Each thread copies unit tid % 2 of weight row tid / 2, unit tid % 4 of
    // pairs tid / 4 (and tid / 4 + 64 on sm_120a), and the scale pieces of row tid.
    const int weight_row = tid / 2;
    const bool weight_valid = n0 + weight_row < n;
    const uint8_t* weight_src =
        weight + (size_t(expert) * n + n0 + (weight_valid ? weight_row : 0)) * weight_row_bytes +
        tid % 2 * 16;
    const uint32_t weight_dst = q8_weight_offset(weight_row, tid % 2);
#if SIPHON_SM89
    const int fragments = (count + 7) / 8;
    const int active_pairs = min(((fragments + 1) & ~1) * 8, kQ8TileT);
    const uint32_t input_dst0 = q8_input_offset(tid / 4, tid % 4);
    uint32_t input_off[2];
    uint32_t copy_mask = uint32_t(weight_valid);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int pair = tid / 4 + 64 * i;
        input_off[i] = uint32_t(size_t(input_of(pair)) * k + tid % 4 * 16);
        copy_mask |= uint32_t(pair < count) << (1 + i);
        copy_mask |= uint32_t(pair < active_pairs) << (3 + i);
    }
    const uint8_t* scale_src =
        scales + (size_t(expert) * n + n0 + (tid < kTileN && n0 + tid < n ? tid : 0)) *
                     (kScale4 ? (k / 32) : (k / 16));
#else
    const int weight_bytes = weight_valid ? 16 : 0;
    const uint8_t* input_src[2];
    uint32_t input_dst[2];
    int input_bytes[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int pair = tid / 4 + 64 * i;
        input_src[i] = xq + size_t(input_of(pair)) * k + tid % 4 * 16;
        input_dst[i] = q8_input_offset(pair, tid % 4);
        input_bytes[i] = pair < count ? 16 : 0;
    }
    const bool weight_scales = tid < kTileN;
    const uint8_t* scale_src =
        weight_scales
            ? scales + (size_t(expert) * n + n0 + (n0 + tid < n ? tid : 0)) *
                           (kScale4 ? (k / 32) : (k / 16))
            : xq_scales + size_t(input_of(tid - kTileN)) * (k / 32);
#endif

    const bool last_tile =
        int(blockIdx.y) + 1 >= tile_count || tiles[blockIdx.y + 1].x != expert;
#if SIPHON_SM89
    const bool first_tile = (tile.w & 1) != 0;
    // Bit 5: thread promotes 32B weight fetches to full 128B L2 lines on first_tile.
    // Bit 6: single-tile expert (safe to evict_first on the final 32B sector of each 128B line).
    copy_mask |= (uint32_t(first_tile && ((tid & 1) == 0) && weight_valid) << 5) |
                 (uint32_t(first_tile && last_tile) << 6);
#endif
    auto load_stage = [&](int index, int stage) {
        uint8_t* base = smem + stage * kQ8StageBytes;
#if SIPHON_SM89
        if (index % 2 == 0 && tid < kTileN) {
            uint8_t* dst =
                slots + index / 4 % kQ8Slots * (kQ8ScaleRows * kQSlotRow) + tid * kQSlotRow;
            const int half = index % 4 / 2;
            if constexpr (kScale4) {
                cp_async_small<4>(dst + 4 * half, scale_src + index / 2 * 4);
            } else {
                cp_async_small<8>(dst + 8 * half, scale_src + index / 2 * 8);
            }
        }
        const int w_bytes = (copy_mask & 1u) ? 16 : 0;
        if (((copy_mask >> 5) & 1u) && (index & 3) == 0) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(weight_src + index * kQ8WeightRow)
                         : "memory");
        }
        if (((copy_mask >> 6) & 1u) && (index & 3) == 3) {
            cp_async16_evict_first(base + weight_dst, weight_src + index * kQ8WeightRow, w_bytes);
        } else {
            cp_async16_l2_128b(base + weight_dst, weight_src + index * kQ8WeightRow, w_bytes);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if ((copy_mask >> (3 + i)) & 1u) {
                const int i_bytes = ((copy_mask >> (1 + i)) & 1u) ? 16 : 0;
                const uint8_t* src = xq + size_t(input_off[i]) + index * kQ8InputRow;
                if constexpr (kCombine || kCombineF16) {
                    if ((index & 1) == 1) {
                        cp_async16_evict_first(base + input_dst0 + 4096 * i, src, i_bytes);
                    } else {
                        cp_async16_l2_128b(base + input_dst0 + 4096 * i, src, i_bytes);
                    }
                } else {
                    cp_async16_l2_128b(base + input_dst0 + 4096 * i, src, i_bytes);
                }
            }
        }
#else
        if (index % 2 == 0) {
            uint8_t* dst =
                slots + index / 4 % kQ8Slots * (kQ8ScaleRows * kQSlotRow) + tid * kQSlotRow;
            const int half = index % 4 / 2;
            if (weight_scales) {
                if constexpr (kScale4) {
                    cp_async_small<4>(dst + 4 * half, scale_src + index / 2 * 4);
                } else {
                    cp_async_small<8>(dst + 8 * half, scale_src + index / 2 * 8);
                }
            } else {
                cp_async_small<4>(dst + 4 * half, scale_src + index / 2 * 4);
            }
        }
        if constexpr (kCombine || kCombineF16) {
            if (last_tile) {
                cp_async16_evict_first(base + weight_dst, weight_src + index * kQ8WeightRow,
                                       weight_bytes);
            } else {
                cp_async16(base + weight_dst, weight_src + index * kQ8WeightRow, weight_bytes);
            }
        } else {
            cp_async16(base + weight_dst, weight_src + index * kQ8WeightRow, weight_bytes);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if constexpr (kCombine || kCombineF16) {
                cp_async16_evict_first(base + input_dst[i], input_src[i] + index * kQ8InputRow,
                                       input_bytes[i]);
            } else {
                cp_async16(base + input_dst[i], input_src[i] + index * kQ8InputRow, input_bytes[i]);
            }
        }
#endif
    };

    const int stages = k / 64;
    constexpr int kQ8Frags = kQ8TileT / 8;
    float acc[kQ8Frags][4];
#pragma unroll
    for (int j = 0; j < kQ8Frags; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            acc[j][v] = 0.f;
        }
#pragma unroll
    for (int s = 0; s < kQ8Stages - 1; ++s) {
        if (s < stages) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const uint32_t smem0 = smem_addr(smem);
    // ldmatrix rows: weight rows col0 + lane % 8 + 8 (lane / 8 % 2), unit lane /
    // 16, both k steps of the stage; input pairs 16q + lane % 8 + 8 (lane / 16),
    // unit 2s + lane / 8 % 2.
    const int a_row = col0 + lane % 8 + 8 * (lane / 8 % 2);
    const int b_pair = lane % 8 + 8 * (lane / 16);
    // The scale byte of this lane's group within a pair of group scales.
    const int group_shift = t < 2 ? 0 : 8;
#if SIPHON_SM89
    uint32_t base_rows = 0u;
    if constexpr (kScale4) {
        const uint32_t b0 =
            (n0 + col0 + g < n) ? scale_base[size_t(expert) * n + n0 + col0 + g] : 0u;
        const uint32_t b1 =
            (n0 + col0 + g + 8 < n) ? scale_base[size_t(expert) * n + n0 + col0 + g + 8] : 0u;
        base_rows = b0 | (b1 << 8);
    }
#else
    uint32_t base_row[2] = {0u, 0u};
    if constexpr (kScale4) {
        base_row[0] = (n0 + col0 + g < n) ? scale_base[size_t(expert) * n + n0 + col0 + g] : 0u;
        base_row[1] =
            (n0 + col0 + g + 8 < n) ? scale_base[size_t(expert) * n + n0 + col0 + g + 8] : 0u;
    }
#endif

    // One stage: 2 k steps.
    auto compute = [&]<int kFragments, int kStage>(int index) {
        const uint32_t base = smem0 + kStage * kQ8StageBytes;
        const uint8_t* slot = slots + index / 4 % kQ8Slots * (kQ8ScaleRows * kQSlotRow);
        uint32_t r[4];
        ldmatrix_x4(r, base + q8_weight_offset(a_row, lane / 16));
#if SIPHON_SM89
        if constexpr (kScale4) {
            const uint32_t p16[2] = {
                *reinterpret_cast<const uint16_t*>(slot + (col0 + g) * kQSlotRow + (index % 4) * 2),
                *reinterpret_cast<const uint16_t*>(slot + (col0 + g + 8) * kQSlotRow +
                                                   (index % 4) * 2),
            };
            const uint32_t br[2] = {base_rows & 0xffu, (base_rows >> 8) & 0xffu};
            const uint32_t bf[2] = {scale_field(br[0]), scale_field(br[1])};
            const int nib_shift = t < 2 ? 0 : 4;
            uint32_t a0[4];
            uint32_t a1[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t off0 = (p16[h] >> nib_shift) & 0xfu;
                const uint32_t s0 = (br[h] - off0) & 0x7fu;
                const uint32_t m0 = (s0 & 7u) | (s0 >= 8u ? 8u : 0u);
                const uint32_t g0 = bf[h] - scale_field(s0);
                uint32_t rn0[2];
                decode_e2m1x8_sm89(r[h], table[(g0 << 4) | m0], rn0);
                a0[h] = rn0[0];
                a0[2 + h] = rn0[1];

                const uint32_t off1 = (p16[h] >> (8 + nib_shift)) & 0xfu;
                const uint32_t s1 = (br[h] - off1) & 0x7fu;
                const uint32_t m1 = (s1 & 7u) | (s1 >= 8u ? 8u : 0u);
                const uint32_t g1 = bf[h] - scale_field(s1);
                uint32_t rn1[2];
                decode_e2m1x8_sm89(r[2 + h], table[(g1 << 4) | m1], rn1);
                a1[h] = rn1[0];
                a1[2 + h] = rn1[1];
            }
            constexpr int kQCount = kFragments / 2;
            const int u0 = lane / 8 % 2;
            uint32_t prev_h0a = 0u, prev_h1a = 0u, prev_h0b = 0u, prev_h1b = 0u;
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                uint32_t b0[4];
                uint32_t b1[4];
                ldmatrix_x4(b0, base + q8_input_offset(b_pair + 16 * q, u0));
                ldmatrix_x4(b1, base + q8_input_offset(b_pair + 16 * q, 2 + u0));
                uint32_t h0a, h1a, h0b, h1b;
                mma_fp8_f16_init_sm89(h0a, h1a, a0, b0[0], b0[1]);
                mma_fp8_f16_init_sm89(h0b, h1b, a0, b0[2], b0[3]);
                if (q > 0) {
                    const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h0a));
                    const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h1a));
                    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h0b));
                    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h1b));
                    acc[2 * (q - 1)][0] += fa0.x;
                    acc[2 * (q - 1)][1] += fa0.y;
                    acc[2 * (q - 1)][2] += fa1.x;
                    acc[2 * (q - 1)][3] += fa1.y;
                    acc[2 * (q - 1) + 1][0] += fb0.x;
                    acc[2 * (q - 1) + 1][1] += fb0.y;
                    acc[2 * (q - 1) + 1][2] += fb1.x;
                    acc[2 * (q - 1) + 1][3] += fb1.y;
                }
                mma_fp8_f16_acc_sm89(h0a, h1a, a1, b1[0], b1[1]);
                mma_fp8_f16_acc_sm89(h0b, h1b, a1, b1[2], b1[3]);
                prev_h0a = h0a;
                prev_h1a = h1a;
                prev_h0b = h0b;
                prev_h1b = h1b;
            }
            {
                const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h0a));
                const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h1a));
                const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h0b));
                const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_h1b));
                acc[2 * (kQCount - 1)][0] += fa0.x;
                acc[2 * (kQCount - 1)][1] += fa0.y;
                acc[2 * (kQCount - 1)][2] += fa1.x;
                acc[2 * (kQCount - 1)][3] += fa1.y;
                acc[2 * (kQCount - 1) + 1][0] += fb0.x;
                acc[2 * (kQCount - 1) + 1][1] += fb0.y;
                acc[2 * (kQCount - 1) + 1][2] += fb1.x;
                acc[2 * (kQCount - 1) + 1][3] += fb1.y;
            }
        } else {
            uint32_t scale_words[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                scale_words[h] = *reinterpret_cast<const uint32_t*>(
                    slot + (col0 + g + 8 * h) * kQSlotRow + (index % 4) * 4);
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a_rn[4];
                float row_scale[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t pair = scale_words[h] >> (16 * s);
                    const uint32_t field =
                        max(scale_field(pair & 0xffu), scale_field(pair >> 8 & 0xffu));
                    const uint32_t scale = pair >> group_shift & 0x7fu;
                    const uint32_t m = (scale & 7u) | (scale >= 8u ? 8u : 0u);
                    const uint32_t gap = min(field - scale_field(scale), uint32_t(kQ8MaxSpread));
                    uint32_t rn[2];
                    decode_e2m1x8_sm89(r[2 * s + h], table[m * (kQ8MaxSpread + 1) + gap], rn);
                    a_rn[h] = rn[0];
                    a_rn[2 + h] = rn[1];
                    row_scale[h] = __uint_as_float((field + 127u - 9u) << 23);
                }
                constexpr int kQCount = kFragments / 2;
                uint32_t b[2][4];
                ldmatrix_x4(b[0], base + q8_input_offset(b_pair, 2 * s + lane / 8 % 2));
#pragma unroll
                for (int q = 0; q < kQCount; ++q) {
                    const int cur = q & 1;
                    if (q + 1 < kQCount) {
                        ldmatrix_x4(b[cur ^ 1], base + q8_input_offset(b_pair + 16 * (q + 1),
                                                                       2 * s + lane / 8 % 2));
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * q + h;
                        mma_fp8_f16_fma_sm89(acc[j], a_rn, b[cur][2 * h], b[cur][2 * h + 1],
                                             row_scale[0], row_scale[1]);
                    }
                }
            }
        }
#else
        // The stage's 4 weight scales of rows g and g + 8.
        uint32_t scale_words[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (kScale4) {
                const uint32_t p16 = *reinterpret_cast<const uint16_t*>(
                    slot + (col0 + g + 8 * h) * kQSlotRow + (index % 4) * 2);
                scale_words[h] = unpack_scale4_quad(p16, base_row[h]);
            } else {
                scale_words[h] = *reinterpret_cast<const uint32_t*>(
                    slot + (col0 + g + 8 * h) * kQSlotRow + (index % 4) * 4);
            }
        }
        const uint8_t* input_scales = slot + (kTileN + g) * kQSlotRow + index % 4 * 2;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            // hi and lo A fragments and A scales for k step s.
            uint32_t a_hi[4];
            uint32_t a_lo[4];
            uint32_t field[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // The two group scales of row g + 8h for this k step, the larger
                // field, and this lane's scale's significand and gap.
                const uint32_t pair = scale_words[h] >> (16 * s);
                field[h] = max(scale_field(pair & 0xffu), scale_field(pair >> 8 & 0xffu));
                const uint32_t scale = pair >> group_shift & 0x7fu;
                const uint32_t m = (scale & 7u) | (scale >= 8u ? 8u : 0u);
                const uint32_t gap = min(field[h] - scale_field(scale), uint32_t(kQ8MaxSpread));
                uint32_t hi[2];
                uint32_t lo[2];
                split_e2m1x8(r[2 * s + h], table[m * (kQ8MaxSpread + 1) + gap], hi, lo);
                a_hi[h] = hi[0];
                a_hi[2 + h] = hi[1];
                a_lo[h] = lo[0];
                a_lo[2 + h] = lo[1];
            }
            // 2^e = 2^(field - 7) / 32 as UE8M0, for row g (lane t = 0) or g + 8
            // (lane t = 1); lo carries a factor of 16.
            const uint32_t scale_hi = (t & 1 ? field[1] : field[0]) + 127 - 12;
            const uint32_t scale_lo = scale_hi - 4;
            constexpr int kQCount = kFragments / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + q8_input_offset(b_pair, 2 * s + lane / 8 % 2));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + q8_input_offset(b_pair + 16 * (q + 1), 2 * s + lane / 8 % 2));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + h;
                    // The input scale of pair 8j + g.
                    const uint32_t scale_b = input_scales[8 * j * kQSlotRow + s];
                    mma_fp8_scaled(acc[j], a_hi, b[cur][2 * h], b[cur][2 * h + 1], scale_hi,
                                   scale_b);
                    mma_fp8_scaled(acc[j], a_lo, b[cur][2 * h], b[cur][2 * h + 1], scale_lo,
                                   scale_b);
                }
            }
        }
#endif
    };

    // Pair fragments holding at least one real pair, rounded up to a multiple
    // of 4; the extra fragments multiply zero inputs. (Multiples of 2 ran
    // slower.)
#if !SIPHON_SM89
    const int fragments = (count + 7) / 8;
#endif
    auto main_loop = [&]<int kFragments>() {
        auto step_stage = [&]<int kStage>(int index0) {
            const int index = index0 + kStage;
            if (index < stages) {
                cp_async_wait<kQ8Stages - 2>();
                __syncthreads();
                const int next = index + kQ8Stages - 1;
                if (next < stages) {
                    load_stage(next, (kStage + kQ8Stages - 1) % kQ8Stages);
                }
                cp_async_commit();
                compute.template operator()<kFragments, kStage>(index);
            }
        };
        for (int index0 = 0; index0 < stages; index0 += kQ8Stages) {
            step_stage.template operator()<0>(index0);
            step_stage.template operator()<1>(index0);
            step_stage.template operator()<2>(index0);
            if constexpr (kQ8Stages == 4) {
                step_stage.template operator()<3>(index0);
            }
        }
    };
#if SIPHON_SM89
    if (fragments <= 2) {
        main_loop.template operator()<2>();
    } else if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 6) {
        main_loop.template operator()<6>();
    } else if (fragments <= 8) {
        main_loop.template operator()<8>();
    } else if (fragments <= 10) {
        main_loop.template operator()<10>();
    } else if (fragments <= 12) {
        main_loop.template operator()<12>();
    } else if (fragments <= 14) {
        main_loop.template operator()<14>();
    } else {
        main_loop.template operator()<16>();
    }
#else
    if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 8) {
        main_loop.template operator()<8>();
    } else if (fragments <= 12) {
        main_loop.template operator()<12>();
    } else {
        main_loop.template operator()<16>();
    }
#endif
    cp_async_wait<0>();
    __syncthreads();

    __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
#if SIPHON_SM89
    const int4 ep_tile = tiles[blockIdx.y];
    const int ep_expert = ep_tile.x;
    const int ep_start = ep_tile.y;
    const int ep_count = ep_tile.z;
    const float w_scale = __fdiv_rn(global_scale[ep_expert], kNvfp4ScaleEnc);
    float ws0 = w_scale;
    float ws1 = w_scale;
    if constexpr (kScale4) {
        ws0 = __fmul_rn(w_scale,
                        __uint_as_float((scale_field(base_rows & 0xffu) + 127u - 8u) << 23));
        ws1 = __fmul_rn(w_scale,
                        __uint_as_float((scale_field((base_rows >> 8) & 0xffu) + 127u - 8u) << 23));
    }
#else
    const int ep_start = start;
    const int ep_count = count;
    const float w_scale = __fdiv_rn(global_scale[expert], kNvfp4ScaleEnc);
#endif
#pragma unroll
    for (int j = 0; j < kQ8Frags; ++j) {
        const int pair = j * 8 + 2 * t;
        const int col = col0 + g;
#if SIPHON_SM89
        const float po0 = pair_outer[pair];
        const float po1 = pair_outer[pair + 1];
        staged[pair * kOutStride + col] = __float2bfloat16(acc[j][0] * __fmul_rn(po0, ws0));
        staged[(pair + 1) * kOutStride + col] = __float2bfloat16(acc[j][1] * __fmul_rn(po1, ws0));
        staged[pair * kOutStride + col + 8] = __float2bfloat16(acc[j][2] * __fmul_rn(po0, ws1));
        staged[(pair + 1) * kOutStride + col + 8] =
            __float2bfloat16(acc[j][3] * __fmul_rn(po1, ws1));
#else
        staged[pair * kOutStride + col] = __float2bfloat16(acc[j][0] * w_scale);
        staged[(pair + 1) * kOutStride + col] = __float2bfloat16(acc[j][1] * w_scale);
        staged[pair * kOutStride + col + 8] = __float2bfloat16(acc[j][2] * w_scale);
        staged[(pair + 1) * kOutStride + col + 8] = __float2bfloat16(acc[j][3] * w_scale);
#endif
    }
    __syncthreads();
    if constexpr (kQuantOut) {
        write_tile_swiglu_quant<false, true>(staged, out_val, out_scl, out_outer, perm + ep_start,
                                             ep_count, n, n0, gate_softcap, up_softcap);
    } else if constexpr (kCombineF16) {
        write_tile_combine_f16(staged, reinterpret_cast<__half*>(out), router_weights,
                               perm + ep_start, ep_count, n, n0);
    } else if constexpr (kCombine) {
        write_tile_combine(staged, out_f32, router_weights, perm + ep_start, ep_count, n, n0);
    } else {
        write_tile<kSwiglu>(staged, out, perm + ep_start, ep_count, n, n0, gate_softcap,
                            up_softcap);
    }
}

#if SIPHON_SM89
// Per-row E4M3 quantization for sm_89 Ada FP8 tensor-core expert GEMMs:
// one F32 scale (`amax / 448`) per row in `*outer`, and E4M3 values in
// natural (`kPaired = false`, MXFP8 weights) or paired (`kPaired = true`,
// NVFP4 weights) word order.
template <bool kPaired>
__device__ void quantize_row_fp8_per_row(const __nv_bfloat16* __restrict__ row, int k,
                                         uint8_t* __restrict__ values,
                                         float* __restrict__ outer) {
    const int lane = threadIdx.x & 31;
    const int blocks = k / 32;
    auto pack4_u4 = [](uint32_t p0, uint32_t p1, float inv) -> uint32_t {
        const float2 f0 = make_float2(__uint_as_float(p0 << 16) * inv,
                                      __uint_as_float(p0 & 0xffff0000u) * inv);
        const float2 f1 = make_float2(__uint_as_float(p1 << 16) * inv,
                                      __uint_as_float(p1 & 0xffff0000u) * inv);
        const uint32_t lo2 = uint32_t(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
        const uint32_t hi2 = uint32_t(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
        return lo2 | (hi2 << 16);
    };
    constexpr float kMaxFp8 = kPaired ? 44.f : 448.f;
    // Fast single-pass path for k <= 3072 (<= 3 blocks of 32 BF16s per lane = 12 uint4s).
    if (blocks <= 96) {
        uint4 buf[3][4];
        float amax = 0.f;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int b = lane + 32 * it;
            if (b < blocks) {
                const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 v = src[q];
                    buf[it][q] = v;
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        amax = fmaxf(amax, fabsf(__uint_as_float(w[j] << 16)));
                        amax = fmaxf(amax, fabsf(__uint_as_float(w[j] & 0xffff0000u)));
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale = amax > 0.f ? __fmul_rn(amax, 1.f / kMaxFp8) : 0.f;
        const float inv = amax > 0.f ? __fdiv_rn(kMaxFp8, amax) : 0.f;
        if (lane == 0) {
            *outer = scale;
        }
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int b = lane + 32 * it;
            if (b < blocks) {
                uint32_t words[8];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 v = buf[it][q];
                    words[2 * q] = pack4_u4(v.x, v.y, inv);
                    words[2 * q + 1] = pack4_u4(v.z, v.w, inv);
                }
                uint4* dst = reinterpret_cast<uint4*>(values + b * 32);
                if constexpr (kPaired) {
                    dst[0] = make_uint4(words[0], words[2], words[4], words[6]);
                    dst[1] = make_uint4(words[1], words[3], words[5], words[7]);
                } else {
                    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
                    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
                }
            }
        }
        return;
    }
    float amax = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = src[q];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax = fmaxf(amax, fabsf(__uint_as_float(w[j] << 16)));
                amax = fmaxf(amax, fabsf(__uint_as_float(w[j] & 0xffff0000u)));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax > 0.f ? __fmul_rn(amax, 1.f / kMaxFp8) : 0.f;
    const float inv = amax > 0.f ? __fdiv_rn(kMaxFp8, amax) : 0.f;
    if (lane == 0) {
        *outer = scale;
    }
    for (int b = lane; b < blocks; b += 32) {
        const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
        uint32_t words[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = src[q];
            words[2 * q] = pack4_u4(v.x, v.y, inv);
            words[2 * q + 1] = pack4_u4(v.z, v.w, inv);
        }
        uint4* dst = reinterpret_cast<uint4*>(values + b * 32);
        if constexpr (kPaired) {
            dst[0] = make_uint4(words[0], words[2], words[4], words[6]);
            dst[1] = make_uint4(words[1], words[3], words[5], words[7]);
        } else {
            dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
            dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
        }
    }
}
#endif

}  // namespace

// Groups the `entries` (row, slot) pairs of `indices` by expert.
//
// Writes `perm[i]`, the flat index `row * 8 + slot` of the i-th pair in expert
// order, and `tiles[i] = {expert, first position in perm, pairs, 0}` for each
// run of at most `tile_pairs` (64 or 128) pairs of one expert, ordered by
// expert. Pairs with an id outside `[0, experts)` come last in `perm`, in no
// particular order, and get no tile. `group_counts` receives the number of
// tiles, the number of pairs with known ids, and `entries`. One block of 1024
// threads; at most 32,768 pairs (4096 rows) and 1024 experts.
extern "C" __global__ void __launch_bounds__(kGroupThreads)
    expert_group(const int32_t* __restrict__ indices, int entries, int experts, int tile_pairs,
                 int32_t* __restrict__ perm, int4* __restrict__ tiles,
                 int32_t* __restrict__ group_counts) {
    static_assert(kGroupRounds % 2 == 0, "even rounds for 16-bit register packing");
    static_assert(kMaxPairs <= 65536, "ranks fit in uint16_t");
    __shared__ int count[kMaxExperts];
    __shared__ int first[kMaxExperts];
    __shared__ int warp_sums[32];
    __shared__ int invalid_count;
    __shared__ int valid_count;
    const int tid = threadIdx.x;

    // Count: keep only packed uint16_t ranks (16 registers, 0 spills at 1024 threads)
    // and re-read L1/L2-cached `indices` during scatter.
    for (int e = tid; e < kMaxExperts; e += kGroupThreads) {
        count[e] = 0;
    }
    if (tid == 0) {
        invalid_count = 0;
    }
    __syncthreads();

    uint32_t rank_pair[kGroupRounds / 2];
    auto count_one = [&](int i) -> uint32_t {
        if (i >= entries) {
            return 0u;
        }
        const int id = indices[i];
        if (id >= 0 && id < experts) {
            return uint32_t(atomicAdd(&count[id], 1));
        }
        return uint32_t(atomicAdd(&invalid_count, 1));
    };
#pragma unroll
    for (int p = 0; p < kGroupRounds / 2; ++p) {
        const uint32_t r0 = count_one((2 * p) * kGroupThreads + tid);
        const uint32_t r1 = count_one((2 * p + 1) * kGroupThreads + tid);
        rank_pair[p] = (r0 & 0xffffu) | (r1 << 16);
    }
    __syncthreads();

    // Natural expert order keeps hot (compute-bound) and cold (DRAM-bound) experts mixed
    // proportionally so Tensor Cores and DRAM overlap, while preserving contiguous weight
    // memory order across experts.
    const int pairs = tid < experts ? count[tid] : 0;
    const int pair_end = block_scan(pairs, warp_sums);
    if (tid == kGroupThreads - 1) {
        valid_count = pair_end;
    }
    __syncthreads();
    const int expert_tiles = (pairs + tile_pairs - 1) / tile_pairs;
    const int tile_end = block_scan(expert_tiles, warp_sums);
    const int pair_start = pair_end - pairs;
    const int tile_start = tile_end - expert_tiles;
    if (tid < experts) {
        first[tid] = pair_start;
        for (int j = 0; j < expert_tiles; ++j) {
            tiles[tile_start + j] = make_int4(tid, pair_start + j * tile_pairs,
                                              min(tile_pairs, pairs - j * tile_pairs),
                                              j == 0 ? 1 : 0);
        }
    }
    if (tid == kGroupThreads - 1) {
        group_counts[0] = tile_end;
        group_counts[1] = pair_end;
        group_counts[2] = entries;
    }
    __syncthreads();

    // Scatter.
    auto scatter_one = [&](int i, int r) {
        if (i >= entries) {
            return;
        }
        const int id = indices[i];
        if (id >= 0 && id < experts) {
            perm[first[id] + r] = i;
        } else {
            perm[valid_count + r] = i;
        }
    };
#pragma unroll
    for (int p = 0; p < kGroupRounds / 2; ++p) {
        const int r0 = int(rank_pair[p] & 0xffffu);
        const int r1 = int(rank_pair[p] >> 16);
        scatter_one((2 * p) * kGroupThreads + tid, r0);
        scatter_one((2 * p + 1) * kGroupThreads + tid, r1);
    }
}

// Arguments, shared by the GEMM kernels:
// - `x`, `weight`, `scales`, `global_scale`, `out`, `inputs_per_row`: as for
//   `expert_matvec_*` in experts.cu;
// - `perm`, `tiles`, `group_counts`: written by `expert_group`;
// - `gate_softcap`, `up_softcap`: the SwiGLU caps of the `_swiglu` kernels,
//   which write `[pairs, n / 2]`; the others ignore them.
// Grid: (ceil(n / 128), an upper bound on the tile count plus one); the row
// of blocks at the tile count writes the NaN rows, and later rows exit. Needs
// `gemm_shared_bytes` of dynamic shared memory: 38,912 bytes for NVFP4 and
// 50,176 for MXFP8 (3 stages, 64 pairs/tile, 2 CTAs/SM). n must be a multiple
// of 16 and k of 128.
#define EXPERT_GEMM(name, fp4, stages, swiglu)                                                    \
    static_assert(gemm_shared_bytes<fp4, stages, false>() <= 50176);                              \
    static_assert(kTileT * kOutStride * 2 <= gemm_shared_bytes<fp4, stages, false>());            \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                     \
        name(const __nv_bfloat16* x, const uint8_t* weight, const uint8_t* scales,                \
             const float* global_scale, __nv_bfloat16* out, const int* perm, const int4* tiles,   \
             const int* group_counts, int n, int k, int inputs_per_row, float gate_softcap,       \
             float up_softcap) {                                                                  \
        expert_gemm<fp4, stages, swiglu, false>(x, weight, scales, nullptr, global_scale, out,    \
                                                perm, tiles, group_counts, n, k, inputs_per_row,  \
                                                gate_softcap, up_softcap);                        \
    }

#define EXPERT_GEMM_S4(name, stages, swiglu)                                                      \
    static_assert(gemm_shared_bytes<true, stages, true>() <= 50176);                              \
    static_assert(kTileT * kOutStride * 2 <= gemm_shared_bytes<true, stages, true>());            \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                     \
        name(const __nv_bfloat16* x, const uint8_t* weight, const uint8_t* scales,                \
             const uint8_t* scale_base, const float* global_scale, __nv_bfloat16* out,            \
             const int* perm, const int4* tiles, const int* group_counts, int n, int k,           \
             int inputs_per_row, float gate_softcap, float up_softcap) {                          \
        expert_gemm<true, stages, swiglu, true>(x, weight, scales, scale_base, global_scale, out, \
                                                perm, tiles, group_counts, n, k, inputs_per_row,  \
                                                gate_softcap, up_softcap);                        \
    }

EXPERT_GEMM(expert_gemm_nvfp4, true, 3, false)
EXPERT_GEMM(expert_gemm_mxfp8, false, 3, false)
EXPERT_GEMM(expert_gemm_nvfp4_swiglu, true, 3, true)
EXPERT_GEMM(expert_gemm_mxfp8_swiglu, false, 3, true)
EXPERT_GEMM_S4(expert_gemm_nvfp4_s4, 3, false)
EXPERT_GEMM_S4(expert_gemm_nvfp4_s4_swiglu, 3, true)

#define EXPERT_GEMM_COMBINE(name, fp4, stages)                                                    \
    static_assert(gemm_shared_bytes<fp4, stages, false>() <= 50176);                              \
    static_assert(kTileT * kOutStride * 2 <= gemm_shared_bytes<fp4, stages, false>());            \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                     \
        name(const __nv_bfloat16* x, const uint8_t* weight, const uint8_t* scales,                \
             const float* global_scale, float* out_f32, const float* router_weights,              \
             const int* perm, const int4* tiles, const int* group_counts, int n, int k,           \
             int inputs_per_row) {                                                                \
        expert_gemm<fp4, stages, false, false, true>(x, weight, scales, nullptr, global_scale,    \
                                                     nullptr, perm, tiles, group_counts, n, k,    \
                                                     inputs_per_row, 0.f, 0.f, out_f32,           \
                                                     router_weights);                             \
    }

#define EXPERT_GEMM_S4_COMBINE(name, stages)                                                      \
    static_assert(gemm_shared_bytes<true, stages, true>() <= 50176);                              \
    static_assert(kTileT * kOutStride * 2 <= gemm_shared_bytes<true, stages, true>());            \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                     \
        name(const __nv_bfloat16* x, const uint8_t* weight, const uint8_t* scales,                \
             const uint8_t* scale_base, const float* global_scale, float* out_f32,                \
             const float* router_weights, const int* perm, const int4* tiles,                     \
             const int* group_counts, int n, int k, int inputs_per_row) {                         \
        expert_gemm<true, stages, false, true, true>(x, weight, scales, scale_base, global_scale, \
                                                     nullptr, perm, tiles, group_counts, n, k,    \
                                                     inputs_per_row, 0.f, 0.f, out_f32,           \
                                                     router_weights);                             \
    }

EXPERT_GEMM_COMBINE(expert_gemm_nvfp4_combine, true, 3)
EXPERT_GEMM_COMBINE(expert_gemm_mxfp8_combine, false, 3)
EXPERT_GEMM_S4_COMBINE(expert_gemm_nvfp4_s4_combine, 3)

// Quantizes `rows` BF16 rows of k values (`x`, `[rows, k]`) for the quantized
// GEMMs: `values` `[rows, k / 2]` (NVFP4) or `[rows, k]` (MXFP8) in the stored
// word order, `scales` `[rows, k / 16]` or `[rows, k / 32]`, and for NVFP4
// `outer` `[rows]`. One warp per row, 8 rows per block of 256 threads. k must be
// a multiple of 32.
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_nvfp4(const __nv_bfloat16* __restrict__ x, int rows, int k,
                        uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                        float* __restrict__ outer) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_nvfp4(x + size_t(row) * k, k, values + size_t(row) * (k / 2),
                           scales + size_t(row) * (k / 16), outer + row);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_mxfp8(const __nv_bfloat16* __restrict__ x, int rows, int k,
                        uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                        float* __restrict__ outer) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_mxfp8<false>(x + size_t(row) * k, k, values + size_t(row) * k,
                                  scales + size_t(row) * (k / 32));
    }
}

// `quantize_rows_mxfp8` with each block of 32 values in the order that
// `expert_gemm_q8_*` loads, for the NVFP4 experts with FP8 activations.
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_fp8(const __nv_bfloat16* __restrict__ x, int rows, int k,
                      uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                      float* __restrict__ outer) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_mxfp8<true>(x + size_t(row) * k, k, values + size_t(row) * k,
                                 scales + size_t(row) * (k / 32));
    }
}

#if SIPHON_SM89
// Per-row E4M3 quantization for sm_89 Ada FP8 expert GEMMs (natural order for
// MXFP8 experts, paired order for NVFP4 experts).
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_fp8_per_row_natural(const __nv_bfloat16* __restrict__ x, int rows, int k,
                                      uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                                      float* __restrict__ outer) {
    (void)scales;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_fp8_per_row<false>(x + size_t(row) * k, k, values + size_t(row) * k,
                                        outer + row);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_fp8_per_row_paired(const __nv_bfloat16* __restrict__ x, int rows, int k,
                                     uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                                     float* __restrict__ outer) {
    (void)scales;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_fp8_per_row<true>(x + size_t(row) * k, k, values + size_t(row) * k,
                                       outer + row);
    }
}
#endif

#if SIPHON_SM89
constexpr int kQMinBlocks = 1;
constexpr int kQMaxShared = 50688;
constexpr int kQMxfp6MinBlocks = 1;
constexpr int kQ8MinBlocks = 1;
constexpr int kQ8S4MinBlocks = 2;
#else
constexpr int kQMinBlocks = 2;
constexpr int kQMaxShared = 50688;
constexpr int kQMxfp6MinBlocks = 2;
constexpr int kQ8MinBlocks = 2;
constexpr int kQ8S4MinBlocks = 2;
#endif

// The quantized GEMMs: `expert_gemm_*` with `quantize_rows_*` inputs (`xq`, `xq_scales`,
// `xq_outer`) in place of `x`, over a grouping with tiles of 128 pairs. On sm_120a, uses
// 3-stage 2D TMA weights (`w_tmap`, `SWIZZLE_64B`) + 2-stage `cp.async` gathered inputs
// (49,280 B dynamic + 512 B static = 49,792 B <= 50,688 B -> 2 CTAs/SM = 16 warps/SM).
#define EXPERT_GEMM_Q(name, fp4, swiglu)                                                          \
    static_assert(kQShared + kQTileT * 4 <= kQMaxShared);                                         \
    extern "C" __global__ void __launch_bounds__(kThreads, kQMinBlocks)                           \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const float* global_scale,             \
             __nv_bfloat16* out, const int* perm, const int4* tiles, const int* group_counts,     \
             const __grid_constant__ TensorMap w_tmap, int n, int k, int inputs_per_row,          \
             float gate_softcap, float up_softcap) {                                              \
        expert_gemm_q<fp4, swiglu>(xq, xq_scales, xq_outer, weight, scales, global_scale, out,    \
                                   perm, tiles, group_counts, w_tmap, n, k, inputs_per_row,       \
                                   gate_softcap, up_softcap);                                     \
    }

#if !SIPHON_SM89
EXPERT_GEMM_Q(expert_gemm_q_nvfp4, true, false)
EXPERT_GEMM_Q(expert_gemm_q_nvfp4_swiglu, true, true)
#endif
EXPERT_GEMM_Q(expert_gemm_q_mxfp8, false, false)
EXPERT_GEMM_Q(expert_gemm_q_mxfp8_swiglu, false, true)

// Quantized GEMMs with fused SwiGLU + quantized activation epilogue (`QuantizedRows`
// output directly for `w2`, eliminating the BF16 intermediate write/read and
// `quantize_rows_*` launch).
#define EXPERT_GEMM_Q_SWIGLU_Q(name, fp4)                                                         \
    static_assert(kQShared + kQTileT * 4 <= kQMaxShared);                                         \
    extern "C" __global__ void __launch_bounds__(kThreads, kQMinBlocks)                           \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const float* global_scale,             \
             uint8_t* out_val, uint8_t* out_scl, float* out_outer, const int* perm,               \
             const int4* tiles, const int* group_counts,                                          \
             const __grid_constant__ TensorMap w_tmap, int n, int k, int inputs_per_row,          \
             float gate_softcap, float up_softcap) {                                              \
        expert_gemm_q<fp4, true, true>(xq, xq_scales, xq_outer, weight, scales, global_scale,     \
                                       nullptr, perm, tiles, group_counts, w_tmap, n, k,          \
                                       inputs_per_row, gate_softcap, up_softcap, out_val,         \
                                       out_scl, out_outer);                                       \
    }

#if !SIPHON_SM89
EXPERT_GEMM_Q_SWIGLU_Q(expert_gemm_q_nvfp4_swiglu_q, true)
#endif
EXPERT_GEMM_Q_SWIGLU_Q(expert_gemm_q_mxfp8_swiglu_q, false)

// Quantized GEMMs with fused weighted-combine epilogue into zero-initialized F32 `[m, n]`.
#define EXPERT_GEMM_Q_COMBINE(name, fp4)                                                          \
    static_assert(kQShared + kQTileT * 4 <= kQMaxShared);                                         \
    extern "C" __global__ void __launch_bounds__(kThreads, kQMinBlocks)                           \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const float* global_scale,             \
             float* out_f32, const float* router_weights, const int* perm, const int4* tiles,     \
             const int* group_counts, const __grid_constant__ TensorMap w_tmap, int n, int k,     \
             int inputs_per_row) {                                                                \
        expert_gemm_q<fp4, false, false, true>(xq, xq_scales, xq_outer, weight, scales,           \
                                               global_scale, nullptr, perm, tiles, group_counts,  \
                                               w_tmap, n, k, inputs_per_row, 0.f, 0.f, nullptr,   \
                                               nullptr, nullptr, out_f32, router_weights);        \
    }

#if !SIPHON_SM89
EXPERT_GEMM_Q_COMBINE(expert_gemm_q_nvfp4_combine, true)
#endif
EXPERT_GEMM_Q_COMBINE(expert_gemm_q_mxfp8_combine, false)

// Quantized GEMMs with fused FP16 weighted-combine epilogue (`red.global.add.noftz.v4.f16x2`
// on sm_90+/sm_120a) into zero-initialized FP16 `[m, n]`.
#define EXPERT_GEMM_Q_COMBINE_F16(name, fp4)                                                      \
    static_assert(kQShared + kQTileT * 4 <= kQMaxShared);                                         \
    extern "C" __global__ void __launch_bounds__(kThreads, kQMinBlocks)                           \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const float* global_scale,             \
             __half* out_f16, const float* router_weights, const int* perm, const int4* tiles,    \
             const int* group_counts, const __grid_constant__ TensorMap w_tmap, int n, int k,     \
             int inputs_per_row) {                                                                \
        expert_gemm_q<fp4, false, false, false, true>(                                            \
            xq, xq_scales, xq_outer, weight, scales, global_scale,                                \
            reinterpret_cast<__nv_bfloat16*>(out_f16), perm, tiles, group_counts, w_tmap, n, k,   \
            inputs_per_row, 0.f, 0.f, nullptr, nullptr, nullptr, nullptr, router_weights);        \
    }

#if !SIPHON_SM89
EXPERT_GEMM_Q_COMBINE_F16(expert_gemm_q_nvfp4_combine_f16, true)
#endif
EXPERT_GEMM_Q_COMBINE_F16(expert_gemm_q_mxfp8_combine_f16, false)

// The NVFP4 GEMMs with FP8 activations: `expert_gemm_q_nvfp4` with
// `quantize_rows_fp8` inputs. Needs `kQ8Shared` (47,872) bytes of dynamic shared
// memory, k a multiple of 128, and weight scales that `nvfp4_scale_spread`
// passes.
#define EXPERT_GEMM_Q8(name, swiglu)                                                              \
    static_assert(kQ8Shared + kQTileT * 4 <= 50176);                                              \
    extern "C" __global__ void __launch_bounds__(kThreads, kQ8MinBlocks)                          \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const float* global_scale,             \
             __nv_bfloat16* out, const int* perm, const int4* tiles, const int* group_counts,     \
             int n, int k, int inputs_per_row, float gate_softcap, float up_softcap) {            \
        expert_gemm_q8<swiglu, false, false>(xq, xq_scales, xq_outer, weight, scales, nullptr,    \
                                             global_scale, out, perm, tiles, group_counts, n, k,  \
                                             inputs_per_row, gate_softcap, up_softcap);           \
    }

#define EXPERT_GEMM_Q8_S4(name, swiglu)                                                           \
    static_assert(kQ8Shared + kQTileT * 4 <= 50176);                                              \
    extern "C" __global__ void __launch_bounds__(kThreads, kQ8S4MinBlocks)                        \
        name(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,                  \
             const uint8_t* weight, const uint8_t* scales, const uint8_t* scale_base,             \
             const float* global_scale, __nv_bfloat16* out, const int* perm, const int4* tiles,   \
             const int* group_counts, int n, int k, int inputs_per_row, float gate_softcap,       \
             float up_softcap) {                                                                  \
        expert_gemm_q8<swiglu, false, true>(xq, xq_scales, xq_outer, weight, scales, scale_base,  \
                                            global_scale, out, perm, tiles, group_counts, n, k,   \
                                            inputs_per_row, gate_softcap, up_softcap);            \
    }

EXPERT_GEMM_Q8(expert_gemm_q8_nvfp4, false)
EXPERT_GEMM_Q8(expert_gemm_q8_nvfp4_swiglu, true)
EXPERT_GEMM_Q8_S4(expert_gemm_q8_nvfp4_s4, false)
EXPERT_GEMM_Q8_S4(expert_gemm_q8_nvfp4_s4_swiglu, true)

extern "C" __global__ void __launch_bounds__(kThreads, kQ8MinBlocks)
    expert_gemm_q8_nvfp4_swiglu_q(const uint8_t* xq, const uint8_t* xq_scales,
                                  const float* xq_outer, const uint8_t* weight,
                                  const uint8_t* scales, const float* global_scale,
                                  uint8_t* out_val, uint8_t* out_scl, float* out_outer,
                                  const int* perm, const int4* tiles, const int* group_counts,
                                  int n, int k, int inputs_per_row, float gate_softcap,
                                  float up_softcap) {
    expert_gemm_q8<true, true, false>(xq, xq_scales, xq_outer, weight, scales, nullptr,
                                      global_scale, nullptr, perm, tiles, group_counts, n, k,
                                      inputs_per_row, gate_softcap, up_softcap, out_val, out_scl,
                                      out_outer);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQ8S4MinBlocks)
    expert_gemm_q8_nvfp4_s4_swiglu_q(const uint8_t* xq, const uint8_t* xq_scales,
                                     const float* xq_outer, const uint8_t* weight,
                                     const uint8_t* scales, const uint8_t* scale_base,
                                     const float* global_scale, uint8_t* out_val, uint8_t* out_scl,
                                     float* out_outer, const int* perm, const int4* tiles,
                                     const int* group_counts, int n, int k, int inputs_per_row,
                                     float gate_softcap, float up_softcap) {
    expert_gemm_q8<true, true, true>(xq, xq_scales, xq_outer, weight, scales, scale_base,
                                     global_scale, nullptr, perm, tiles, group_counts, n, k,
                                     inputs_per_row, gate_softcap, up_softcap, out_val, out_scl,
                                     out_outer);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQ8MinBlocks)
    expert_gemm_q8_nvfp4_combine(const uint8_t* xq, const uint8_t* xq_scales,
                                 const float* xq_outer, const uint8_t* weight,
                                 const uint8_t* scales, const float* global_scale,
                                 float* out_f32, const float* router_weights, const int* perm,
                                 const int4* tiles, const int* group_counts, int n, int k,
                                 int inputs_per_row) {
    expert_gemm_q8<false, false, false, true>(xq, xq_scales, xq_outer, weight, scales, nullptr,
                                              global_scale, nullptr, perm, tiles, group_counts, n,
                                              k, inputs_per_row, 0.f, 0.f, nullptr, nullptr,
                                              nullptr, out_f32, router_weights);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQ8S4MinBlocks)
    expert_gemm_q8_nvfp4_s4_combine(const uint8_t* xq, const uint8_t* xq_scales,
                                    const float* xq_outer, const uint8_t* weight,
                                    const uint8_t* scales, const uint8_t* scale_base,
                                    const float* global_scale, float* out_f32,
                                    const float* router_weights, const int* perm,
                                    const int4* tiles, const int* group_counts, int n, int k,
                                    int inputs_per_row) {
    expert_gemm_q8<false, false, true, true>(xq, xq_scales, xq_outer, weight, scales, scale_base,
                                             global_scale, nullptr, perm, tiles, group_counts, n, k,
                                             inputs_per_row, 0.f, 0.f, nullptr, nullptr, nullptr,
                                             out_f32, router_weights);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQ8MinBlocks)
    expert_gemm_q8_nvfp4_combine_f16(const uint8_t* xq, const uint8_t* xq_scales,
                                     const float* xq_outer, const uint8_t* weight,
                                     const uint8_t* scales, const float* global_scale,
                                     __half* out_f16, const float* router_weights, const int* perm,
                                     const int4* tiles, const int* group_counts, int n, int k,
                                     int inputs_per_row) {
    expert_gemm_q8<false, false, false, false, true>(
        xq, xq_scales, xq_outer, weight, scales, nullptr, global_scale,
        reinterpret_cast<__nv_bfloat16*>(out_f16), perm, tiles, group_counts, n, k, inputs_per_row,
        0.f, 0.f, nullptr, nullptr, nullptr, nullptr, router_weights);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQ8S4MinBlocks)
    expert_gemm_q8_nvfp4_s4_combine_f16(const uint8_t* xq, const uint8_t* xq_scales,
                                        const float* xq_outer, const uint8_t* weight,
                                        const uint8_t* scales, const uint8_t* scale_base,
                                        const float* global_scale, __half* out_f16,
                                        const float* router_weights, const int* perm,
                                        const int4* tiles, const int* group_counts, int n, int k,
                                        int inputs_per_row) {
    expert_gemm_q8<false, false, true, false, true>(
        xq, xq_scales, xq_outer, weight, scales, scale_base, global_scale,
        reinterpret_cast<__nv_bfloat16*>(out_f16), perm, tiles, group_counts, n, k, inputs_per_row,
        0.f, 0.f, nullptr, nullptr, nullptr, nullptr, router_weights);
}

// Counts the NVFP4 group scales (`scales`, `count` pairs of E4M3 bytes, one
// pair per 32-value block) for which `expert_gemm_q8_*` would not be exact
// into `*bad`: a nonzero scale whose gap to the block's larger exponent field
// passes kQ8MaxSpread, or whose smallest product, 0.5 M 2^(2 - gap), falls
// below E4M3's normal range (only possible for a subnormal scale).
extern "C" __global__ void __launch_bounds__(256)
    nvfp4_scale_spread(const uint16_t* __restrict__ scales, size_t count, unsigned* bad) {
    unsigned local = 0;
    for (size_t i = blockIdx.x * size_t(256) + threadIdx.x; i < count; i += size_t(gridDim.x) * 256) {
        const uint32_t pair = scales[i];
        const uint32_t field = max(scale_field(pair & 0xffu), scale_field(pair >> 8 & 0xffu));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t scale = pair >> (8 * h) & 0x7fu;
            const uint32_t m = (scale & 7u) | (scale >= 8u ? 8u : 0u);
            const int gap = int(field - scale_field(scale));
            // 0.5 M 2^(2 - gap) >= 2^-6, that is M 2^(7 - gap) >= 1.
            local += m != 0 && (gap > kQ8MaxSpread || (m << 7) < (1u << gap));
        }
    }
    if (local) {
        atomicAdd(bad, local);
    }
}

namespace {

// MXFP6 E2M3 (2-plane lo4 + hi2) BF16-activation GEMM: 64 k-values/stage
// (`lo4` 128x32 = 4096 B, `hi2` 128x16 = 2048 B, BF16 `inputs` 64x128 = 8192 B),
// 3 stages + 2 UE8M0 scale slots (128x4 B) = 44,032 B <= 50,176 B.
constexpr int kMxfp6Lo4Bytes = kTileN * (kTileK / 2);
constexpr int kMxfp6Hi2Bytes = kTileN * (kTileK / 4);
constexpr int kMxfp6WeightBytes = kMxfp6Lo4Bytes + kMxfp6Hi2Bytes;
constexpr int kMxfp6StageBytes = kMxfp6WeightBytes + kTileT * kTileK * 2;
constexpr int kMxfp6ScaleRow = 4;
constexpr int kMxfp6ScaleSlot = kTileN * kMxfp6ScaleRow;
constexpr int kMxfp6Shared = 3 * kMxfp6StageBytes + scale_slots<3>() * kMxfp6ScaleSlot;
static_assert(kMxfp6Shared <= 50176, "MXFP6 BF16 GEMM fits 2 CTAs/SM");
static_assert(kTileT * kOutStride * 2 <= kMxfp6Shared, "epilogue staging fits");

template <bool kSwiglu, bool kCombine = false>
__device__ void expert_gemm_mxfp6_impl(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi2, const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ perm, const int4* __restrict__ tiles,
    const int* __restrict__ group_counts, int n, int k, int inputs_per_row, float gate_softcap,
    float up_softcap, float* __restrict__ out_f32 = nullptr,
    const float* __restrict__ router_weights = nullptr) {
    constexpr int kStages = 3;
    const int tile_count = group_counts[0];
    const int n0 = blockIdx.x * kTileN;
    const int tid = threadIdx.x;
    if (int(blockIdx.y) == tile_count) {
        if constexpr (kCombine) {
            nan_rows_combine(out_f32, router_weights, perm, group_counts, n, n0);
        } else {
            nan_rows<kSwiglu>(out, perm, group_counts, n, n0);
        }
        return;
    }
    if (int(blockIdx.y) > tile_count) {
        return;
    }
    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const scale_ring = smem + kStages * kMxfp6StageBytes;

    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const size_t lo4_row_bytes = size_t(k) / 2;
    const size_t hi2_row_bytes = size_t(k) / 4;
    const size_t scale_row_bytes = size_t(k) / 32;

    // 256 threads copy 128 x 32 B lo4 (1 unit/thread) + 128 x 16 B hi2 (tid < 128).
    const int lo_row = tid / 2;
    const int lo_part = tid % 2;
    const bool lo_valid = n0 + lo_row < n;
    const uint8_t* lo_src =
        lo_valid ? w_lo4 + (size_t(expert) * n + n0 + lo_row) * lo4_row_bytes + lo_part * 16
                 : w_lo4;
    const int lo_dst = tid * 16;
    const bool hi_load = tid < kTileN;
    const bool hi_valid = hi_load && (n0 + tid < n);
    const uint8_t* hi_src =
        hi_valid ? w_hi2 + (size_t(expert) * n + n0 + tid) * hi2_row_bytes : w_hi2;
    const int hi_dst = kMxfp6Lo4Bytes + tid * 16;

    const int fragments = (count + 7) / 8;
    const int active_frags = fragments <= 4 ? fragments : ((fragments + 1) & ~1);
    constexpr int kInputUnits = (kTileT * kTileK * 2) / 16 / kThreads;
    const __nv_bfloat16* input_src[kInputUnits];
    const int input_pair0 = tid / 8;
    const int input_part = tid % 8;
    const int input_dst0 =
        kMxfp6WeightBytes + input_pair0 * 128 + (input_part ^ (input_pair0 & 1)) * 16;
    uint32_t input_valid_mask = 0;
    uint32_t input_load_mask = 0;
#pragma unroll
    for (int i = 0; i < kInputUnits; ++i) {
        const int pair = input_pair0 + 32 * i;
        const int entry = perm[start + (pair < count ? pair : 0)];
        const int input = inputs_per_row == 1 ? entry / kSlots : entry;
        input_src[i] = x + size_t(input) * k + input_part * 8;
        input_valid_mask |= uint32_t(pair < count) << i;
        input_load_mask |= uint32_t(pair < active_frags * 8) << i;
    }
    const bool scale_load = tid < kTileN && n0 + tid < n;
    const uint8_t* scale_src =
        scales + (size_t(expert) * n + n0 + min(tid, kTileN - 1)) * scale_row_bytes;

    auto load_stage = [&](int chunk, int stage) {
        uint8_t* base = smem + stage * kMxfp6StageBytes;
        const int k0 = chunk * kTileK;
        if (chunk % 2 == 0 && scale_load) {
            const int slot = chunk / 2 % scale_slots<kStages>();
            cp_async_small<kMxfp6ScaleRow>(
                scale_ring + slot * kMxfp6ScaleSlot + tid * kMxfp6ScaleRow,
                scale_src + chunk / 2 * kMxfp6ScaleRow);
        }
        cp_async16(base + lo_dst, lo_src + k0 / 2, lo_valid ? 16 : 0);
        if (hi_load) {
            cp_async16(base + hi_dst, hi_src + k0 / 4, hi_valid ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < kInputUnits; ++i) {
            if (input_load_mask >> i & 1) {
                cp_async16(base + input_dst0 + i * 4096, input_src[i] + k0,
                           (input_valid_mask >> i & 1) ? 16 : 0);
            }
        }
    };

    const bool warp_active = n0 + warp * 16 < n;
    const int chunks = k / kTileK;
    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < chunks) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const int row0 = warp * 16 + g;
    auto compute = [&]<int kFragments>(int chunk, int stage) {
        const uint8_t* base = smem + stage * kMxfp6StageBytes;
        const uint8_t* scale_slot = scale_ring +
                                    chunk / 2 % scale_slots<kStages>() * kMxfp6ScaleSlot +
                                    2 * (chunk % 2) + t / 2;
        const float s_lo = e8m0(scale_slot[row0 * kMxfp6ScaleRow]);
        const float s_hi = e8m0(scale_slot[(row0 + 8) * kMxfp6ScaleRow]);

        const uint4* inputs = reinterpret_cast<const uint4*>(base + kMxfp6WeightBytes);
        const int swap = g & 1;
        const uint4* in0 = inputs + g * 8 + ((2 * t) ^ swap);
        const uint4* in1 = inputs + g * 8 + ((2 * t + 1) ^ swap);

        auto run_half = [&](const uint32_t (&a)[2][4], const uint4* in_ptr) {
            uint4 v[2];
            v[0] = in_ptr[0];
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const int cur = j & 1;
                if (j + 1 < kFragments) {
                    v[cur ^ 1] = in_ptr[(j + 1) * 64];
                }
                mma_bf16(acc[j], a[0], v[cur].x, v[cur].y);
                mma_bf16(acc[j], a[1], v[cur].z, v[cur].w);
            }
        };

        const uint2 lo_w_lo = *reinterpret_cast<const uint2*>(base + row0 * 32 + 8 * t);
        const uint2 lo_w_hi = *reinterpret_cast<const uint2*>(base + (row0 + 8) * 32 + 8 * t);
        const uint32_t hi_w_lo =
            *reinterpret_cast<const uint32_t*>(base + kMxfp6Lo4Bytes + row0 * 16 + 4 * t);
        const uint32_t hi_w_hi =
            *reinterpret_cast<const uint32_t*>(base + kMxfp6Lo4Bytes + (row0 + 8) * 16 + 4 * t);

        uint32_t a[2][4];
        {
            const uint32_t lo0 = mxfp6::e2m3x4_to_e4m3x4(lo_w_lo.x & 0xffffu, hi_w_lo & 0xffu);
            const uint32_t hi0 = mxfp6::e2m3x4_to_e4m3x4(lo_w_hi.x & 0xffffu, hi_w_hi & 0xffu);
            const uint32_t lo1 =
                mxfp6::e2m3x4_to_e4m3x4(lo_w_lo.x >> 16, (hi_w_lo >> 8) & 0xffu);
            const uint32_t hi1 =
                mxfp6::e2m3x4_to_e4m3x4(lo_w_hi.x >> 16, (hi_w_hi >> 8) & 0xffu);
            a[0][0] = decode_e4m3x2(lo0, s_lo);
            a[0][1] = decode_e4m3x2(hi0, s_hi);
            a[0][2] = decode_e4m3x2(lo0 >> 16, s_lo);
            a[0][3] = decode_e4m3x2(hi0 >> 16, s_hi);
            a[1][0] = decode_e4m3x2(lo1, s_lo);
            a[1][1] = decode_e4m3x2(hi1, s_hi);
            a[1][2] = decode_e4m3x2(lo1 >> 16, s_lo);
            a[1][3] = decode_e4m3x2(hi1 >> 16, s_hi);
            run_half(a, in0);
        }
        {
            const uint32_t lo0 =
                mxfp6::e2m3x4_to_e4m3x4(lo_w_lo.y & 0xffffu, (hi_w_lo >> 16) & 0xffu);
            const uint32_t hi0 =
                mxfp6::e2m3x4_to_e4m3x4(lo_w_hi.y & 0xffffu, (hi_w_hi >> 16) & 0xffu);
            const uint32_t lo1 = mxfp6::e2m3x4_to_e4m3x4(lo_w_lo.y >> 16, hi_w_lo >> 24);
            const uint32_t hi1 = mxfp6::e2m3x4_to_e4m3x4(lo_w_hi.y >> 16, hi_w_hi >> 24);
            a[0][0] = decode_e4m3x2(lo0, s_lo);
            a[0][1] = decode_e4m3x2(hi0, s_hi);
            a[0][2] = decode_e4m3x2(lo0 >> 16, s_lo);
            a[0][3] = decode_e4m3x2(hi0 >> 16, s_hi);
            a[1][0] = decode_e4m3x2(lo1, s_lo);
            a[1][1] = decode_e4m3x2(hi1, s_hi);
            a[1][2] = decode_e4m3x2(lo1 >> 16, s_lo);
            a[1][3] = decode_e4m3x2(hi1 >> 16, s_hi);
            run_half(a, in1);
        }
    };

    auto main_loop = [&]<int kFragments>() {
        for (int chunk0 = 0; chunk0 < chunks; chunk0 += kStages) {
#pragma unroll
            for (int stage = 0; stage < kStages; ++stage) {
                const int chunk = chunk0 + stage;
                if (chunk < chunks) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = chunk + kStages - 1;
                    if (next < chunks) {
                        load_stage(next, (stage + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    if (warp_active) {
                        compute.template operator()<kFragments>(chunk, stage);
                    }
                }
            }
        }
    };
    if (fragments <= 1) {
        main_loop.template operator()<1>();
    } else if (fragments <= 2) {
        main_loop.template operator()<2>();
    } else if (fragments <= 3) {
        main_loop.template operator()<3>();
    } else if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }
    cp_async_wait<0>();
    __syncthreads();

    __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
    if (warp_active) {
#pragma unroll
        for (int j = 0; j < kTileT / 8; ++j) {
            const int pair = j * 8 + 2 * t;
            staged[pair * kOutStride + row0] = __float2bfloat16(acc[j][0]);
            staged[(pair + 1) * kOutStride + row0] = __float2bfloat16(acc[j][1]);
            staged[pair * kOutStride + row0 + 8] = __float2bfloat16(acc[j][2]);
            staged[(pair + 1) * kOutStride + row0 + 8] = __float2bfloat16(acc[j][3]);
        }
    }
    __syncthreads();
    if constexpr (kCombine) {
        write_tile_combine(staged, out_f32, router_weights, perm + start, count, n, n0);
    } else {
        write_tile<kSwiglu>(staged, out, perm + start, count, n, n0, gate_softcap, up_softcap);
    }
}

// MXFP6 E2M3 (2-plane lo4 + hi2) FP8-activation GEMM: exact E2M3 -> E4M3 decode into
// single-pass Ada `mma_fp8_fma_sm89` (`sm_89`) or Blackwell `mma_fp8` (`sm_120a`).
constexpr int kQMxfp6Stages = 2;
constexpr int kQMxfp6Slots = 2;
constexpr int kQMxfp6StageBytes = kMxfp6WeightBytes + kQTileT * kQRowBytes;
constexpr int kQMxfp6Shared = kQMxfp6Stages * kQMxfp6StageBytes + kQMxfp6Slots * kQRows * kQSlotRow;
static_assert(kQMxfp6Shared <= 50176, "MXFP6 quantized GEMM fits 2 CTAs/SM");

template <bool kSwiglu, bool kCombine = false>
__device__ void expert_gemm_q_mxfp6_impl(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xq_scales,
    const float* __restrict__ xq_outer, const uint8_t* __restrict__ w_lo4,
    const uint8_t* __restrict__ w_hi2, const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, const int* __restrict__ perm, const int4* __restrict__ tiles,
    const int* __restrict__ group_counts, int n, int k, int inputs_per_row, float gate_softcap,
    float up_softcap, float* __restrict__ out_f32 = nullptr,
    const float* __restrict__ router_weights = nullptr) {
    using F = QFormat<false>;
    const int tile_count = group_counts[0];
    const int n0 = blockIdx.x * kTileN;
    const int tid = threadIdx.x;
    if (int(blockIdx.y) == tile_count) {
        if constexpr (kCombine) {
            nan_rows_combine(out_f32, router_weights, perm, group_counts, n, n0);
        } else {
            nan_rows<kSwiglu>(out, perm, group_counts, n, n0);
        }
        return;
    }
    if (int(blockIdx.y) > tile_count) {
        return;
    }
    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const slots = smem + kQMxfp6Stages * kQMxfp6StageBytes;
    __shared__ float pair_outer[kQTileT];

    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g = lane / 4;
    const int t = lane % 4;
    const int col0 = warp % 4 * 32;
    const int pair0 = warp / 4 * 64;

    const size_t lo4_row_bytes = size_t(k) / 2;
    const size_t hi2_row_bytes = size_t(k) / 4;
    const size_t scale_row_bytes = size_t(k) / 32;
    auto input_of = [&](int pair) {
        const int entry = perm[start + (pair < count ? pair : 0)];
        return inputs_per_row == 1 ? entry / kSlots : entry;
    };

    const int lo_row = tid / 2;
    const int lo_part = tid % 2;
    const bool lo_valid = n0 + lo_row < n;
    const uint8_t* lo_src =
        w_lo4 + (size_t(expert) * n + n0 + (lo_valid ? lo_row : 0)) * lo4_row_bytes + lo_part * 16;
    const int lo_dst = tid * 16;
    const bool hi_load = tid < kTileN;
    const bool hi_valid = hi_load && (n0 + tid < n);
    const uint8_t* hi_src =
        w_hi2 + (size_t(expert) * n + n0 + (hi_valid ? tid : 0)) * hi2_row_bytes;
    const int hi_dst = kMxfp6Lo4Bytes + tid * 16;

    const int copy_unit = tid % 4;
    const uint8_t* input_src[2];
    uint32_t input_dst[2];
    int input_bytes[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = tid / 4 + 64 * i;
        input_src[i] = xq + size_t(input_of(row)) * size_t(k) + copy_unit * 16;
        input_dst[i] = kMxfp6WeightBytes + q_offset(row, copy_unit);
        input_bytes[i] = row < count ? 16 : 0;
    }
    const uint8_t* scale_src =
        tid < kTileN ? scales + (size_t(expert) * n + n0 + (n0 + tid < n ? tid : 0)) * scale_row_bytes
                     : xq_scales + size_t(input_of(tid - kTileN)) * scale_row_bytes;
#if SIPHON_SM89
    if (tid < kQTileT) {
        pair_outer[tid] = xq_outer[input_of(tid)];
    }
#else
    (void)xq_outer;
    (void)pair_outer;
#endif

    auto load_stage = [&](int index, int stage) {
        uint8_t* base = smem + stage * kQMxfp6StageBytes;
        const int step = index * kQStageSteps;
        if (step % F::kPieceSteps == 0) {
#if SIPHON_SM89
            if (tid < kTileN) {
                const int piece = step / F::kPieceSteps;
                uint8_t* dst = slots + step / F::kSlotSteps % kQMxfp6Slots * (kQRows * kQSlotRow) +
                               tid * kQSlotRow + step % F::kSlotSteps / F::kPieceSteps * F::kPiece;
                cp_async_small<F::kPiece>(dst, scale_src + piece * F::kPiece);
            }
#else
            const int piece = step / F::kPieceSteps;
            uint8_t* dst = slots + step / F::kSlotSteps % kQMxfp6Slots * (kQRows * kQSlotRow) +
                           tid * kQSlotRow + step % F::kSlotSteps / F::kPieceSteps * F::kPiece;
            cp_async_small<F::kPiece>(dst, scale_src + piece * F::kPiece);
#endif
        }
        cp_async16(base + lo_dst, lo_src + index * 32, lo_valid ? 16 : 0);
        if (hi_load) {
            cp_async16(base + hi_dst, hi_src + index * 16, hi_valid ? 16 : 0);
        }
        const int in_off = index * kQRowBytes;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(base + input_dst[i], input_src[i] + in_off, input_bytes[i]);
        }
    };

    const int stages = k / kQRowBytes;
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;

#pragma unroll
    for (int s = 0; s < kQMxfp6Stages - 1; ++s) {
        if (s < stages) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const uint32_t smem0 = smem_addr(smem);
    const int b_pair = pair0 + lane % 8 + 8 * (lane / 16);
#if !SIPHON_SM89
    const int scale_row = col0 + g + 8 * (t & 1);
#endif

    auto load_a_mxfp6 = [&](const uint8_t* stage_ptr, int row_base, int sub, uint32_t (&a_out)[4]) {
        const uint8_t* lo_r0 = stage_ptr + row_base * 32 + 16 * sub;
        const uint8_t* lo_r1 = stage_ptr + (row_base + 8) * 32 + 16 * sub;
        const uint8_t* hi_r0 = stage_ptr + kMxfp6Lo4Bytes + row_base * 16 + 8 * sub;
        const uint8_t* hi_r1 = stage_ptr + kMxfp6Lo4Bytes + (row_base + 8) * 16 + 8 * sub;
        const uint32_t l0 = *reinterpret_cast<const uint16_t*>(lo_r0 + 2 * t);
        const uint32_t l1 = *reinterpret_cast<const uint16_t*>(lo_r1 + 2 * t);
        const uint32_t l2 = *reinterpret_cast<const uint16_t*>(lo_r0 + 8 + 2 * t);
        const uint32_t l3 = *reinterpret_cast<const uint16_t*>(lo_r1 + 8 + 2 * t);
        a_out[0] = mxfp6::e2m3x4_to_e4m3x4(l0, hi_r0[t]);
        a_out[1] = mxfp6::e2m3x4_to_e4m3x4(l1, hi_r1[t]);
        a_out[2] = mxfp6::e2m3x4_to_e4m3x4(l2, hi_r0[4 + t]);
        a_out[3] = mxfp6::e2m3x4_to_e4m3x4(l3, hi_r1[4 + t]);
    };

    auto compute_stage = [&]<int kFragments, int kSub0, int kSub1>(int step, int stage) {
        const uint8_t* stage_ptr = smem + stage * kQMxfp6StageBytes;
        const uint32_t in_base = smem0 + stage * kQMxfp6StageBytes + kMxfp6WeightBytes;
        const uint8_t* slot = slots + step / F::kSlotSteps % kQMxfp6Slots * (kQRows * kQSlotRow);
        const int word = step % 16 / 4;
#if SIPHON_SM89
        const uint32_t sa_lo0 =
            *reinterpret_cast<const uint32_t*>(slot + (col0 + g) * kQSlotRow + 4 * word);
        const uint32_t sa_hi0 =
            *reinterpret_cast<const uint32_t*>(slot + (col0 + g + 8) * kQSlotRow + 4 * word);
        const uint32_t sa_lo1 =
            *reinterpret_cast<const uint32_t*>(slot + (col0 + 16 + g) * kQSlotRow + 4 * word);
        const uint32_t sa_hi1 =
            *reinterpret_cast<const uint32_t*>(slot + (col0 + 16 + g + 8) * kQSlotRow + 4 * word);
        auto run_sub = [&]<int kSub>(int sub) {
            uint32_t a[2][4];
            load_a_mxfp6(stage_ptr, col0 + g, sub, a[0]);
            load_a_mxfp6(stage_ptr, col0 + 16 + g, sub, a[1]);
            const float s_lo[2] = {e8m0((sa_lo0 >> (8 * kSub)) & 0xffu),
                                   e8m0((sa_lo1 >> (8 * kSub)) & 0xffu)};
            const float s_hi[2] = {e8m0((sa_hi0 >> (8 * kSub)) & 0xffu),
                                   e8m0((sa_hi1 >> (8 * kSub)) & 0xffu)};
            constexpr int kQCount = (kFragments + 1) / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], in_base + q_offset(b_pair, 2 * sub + lane / 8 % 2));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                in_base + q_offset(b_pair + 16 * (q + 1), 2 * sub + lane / 8 % 2));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + h;
                    if (j < kFragments) {
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            mma_fp8_fma_sm89(acc[i][j], a[i], b[cur][2 * h], b[cur][2 * h + 1],
                                             s_lo[i], s_hi[i]);
                        }
                    }
                }
            }
        };
        run_sub.template operator()<kSub0>(0);
        run_sub.template operator()<kSub1>(1);
#else
        const uint32_t sa_fp8[2] = {
            *reinterpret_cast<const uint32_t*>(slot + scale_row * kQSlotRow + 4 * word),
            *reinterpret_cast<const uint32_t*>(slot + (scale_row + 16) * kQSlotRow + 4 * word),
        };
        uint32_t sb[8];
#pragma unroll
        for (int j = 0; j < kFragments; ++j) {
            sb[j] = *reinterpret_cast<const uint32_t*>(
                slot + (kTileN + pair0 + 8 * j + g) * kQSlotRow + 4 * word);
        }
        auto run_sub = [&]<int kSub>(int sub) {
            uint32_t a[2][4];
            load_a_mxfp6(stage_ptr, col0 + g, sub, a[0]);
            load_a_mxfp6(stage_ptr, col0 + 16 + g, sub, a[1]);
            constexpr int kQCount = (kFragments + 1) / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], in_base + q_offset(b_pair, 2 * sub + lane / 8 % 2));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                in_base + q_offset(b_pair + 16 * (q + 1), 2 * sub + lane / 8 % 2));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + h;
                    if (j < kFragments) {
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            mma_fp8<kSub>(acc[i][j], a[i], b[cur][2 * h], b[cur][2 * h + 1],
                                          sa_fp8[i], sb[j]);
                        }
                    }
                }
            }
        };
        run_sub.template operator()<kSub0>(0);
        run_sub.template operator()<kSub1>(1);
#endif
    };

    const int fragments = min(max((count - pair0 + 7) / 8, 0), 8);
    auto main_loop = [&]<int kFragments>() {
        for (int index0 = 0; index0 < stages; index0 += kQMxfp6Stages) {
#pragma unroll
            for (int stage = 0; stage < kQMxfp6Stages; ++stage) {
                const int index = index0 + stage;
                if (index < stages) {
                    cp_async_wait<kQMxfp6Stages - 2>();
                    __syncthreads();
                    const int next = index + kQMxfp6Stages - 1;
                    if (next < stages) {
                        load_stage(next, (stage + kQMxfp6Stages - 1) % kQMxfp6Stages);
                    }
                    cp_async_commit();
                    if constexpr (kFragments > 0) {
                        const int step = index * kQStageSteps;
                        if (stage % 2 == 0) {
                            compute_stage.template operator()<kFragments, 0, 1>(step, stage);
                        } else {
                            compute_stage.template operator()<kFragments, 2, 3>(step, stage);
                        }
                    }
                }
            }
        }
    };
    switch (fragments) {
        case 0: main_loop.template operator()<0>(); break;
        case 1: main_loop.template operator()<1>(); break;
        case 2: main_loop.template operator()<2>(); break;
        case 3: main_loop.template operator()<3>(); break;
        case 4: main_loop.template operator()<4>(); break;
        case 5: main_loop.template operator()<5>(); break;
        case 6: main_loop.template operator()<6>(); break;
        case 7: main_loop.template operator()<7>(); break;
        default: main_loop.template operator()<8>(); break;
    }
    cp_async_wait<0>();
    __syncthreads();

    __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pair = pair0 + j * 8 + 2 * t;
#if SIPHON_SM89
        const float s0 = pair_outer[pair];
        const float s1 = pair_outer[pair + 1];
#else
        const float s0 = 1.f;
        const float s1 = 1.f;
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = col0 + 16 * i + g;
            staged[pair * kOutStride + col] = __float2bfloat16(acc[i][j][0] * s0);
            staged[(pair + 1) * kOutStride + col] = __float2bfloat16(acc[i][j][1] * s1);
            staged[pair * kOutStride + col + 8] = __float2bfloat16(acc[i][j][2] * s0);
            staged[(pair + 1) * kOutStride + col + 8] = __float2bfloat16(acc[i][j][3] * s1);
        }
    }
    __syncthreads();
    if constexpr (kCombine) {
        write_tile_combine(staged, out_f32, router_weights, perm + start, count, n, n0);
    } else {
        write_tile<kSwiglu>(staged, out, perm + start, count, n, n0, gate_softcap, up_softcap);
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads, 2)
    expert_gemm_mxfp6(const __nv_bfloat16* x, const uint8_t* w_lo4, const uint8_t* w_hi2,
                      const uint8_t* scales, __nv_bfloat16* out, const int* perm, const int4* tiles,
                      const int* group_counts, int n, int k, int inputs_per_row, float gate_softcap,
                      float up_softcap) {
    expert_gemm_mxfp6_impl<false>(x, w_lo4, w_hi2, scales, out, perm, tiles, group_counts, n, k,
                                  inputs_per_row, gate_softcap, up_softcap);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
    expert_gemm_mxfp6_swiglu(const __nv_bfloat16* x, const uint8_t* w_lo4, const uint8_t* w_hi2,
                             const uint8_t* scales, __nv_bfloat16* out, const int* perm,
                             const int4* tiles, const int* group_counts, int n, int k,
                             int inputs_per_row, float gate_softcap, float up_softcap) {
    expert_gemm_mxfp6_impl<true>(x, w_lo4, w_hi2, scales, out, perm, tiles, group_counts, n, k,
                                 inputs_per_row, gate_softcap, up_softcap);
}

extern "C" __global__ void __launch_bounds__(kThreads, 2)
    expert_gemm_mxfp6_combine(const __nv_bfloat16* x, const uint8_t* w_lo4, const uint8_t* w_hi2,
                              const uint8_t* scales, float* out_f32, const float* router_weights,
                              const int* perm, const int4* tiles, const int* group_counts, int n,
                              int k, int inputs_per_row) {
    expert_gemm_mxfp6_impl<false, true>(x, w_lo4, w_hi2, scales, nullptr, perm, tiles,
                                        group_counts, n, k, inputs_per_row, 0.f, 0.f, out_f32,
                                        router_weights);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQMxfp6MinBlocks)
    expert_gemm_q_mxfp6(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,
                        const uint8_t* w_lo4, const uint8_t* w_hi2, const uint8_t* scales,
                        __nv_bfloat16* out, const int* perm, const int4* tiles,
                        const int* group_counts, int n, int k, int inputs_per_row,
                        float gate_softcap, float up_softcap) {
    expert_gemm_q_mxfp6_impl<false>(xq, xq_scales, xq_outer, w_lo4, w_hi2, scales, out, perm, tiles,
                                    group_counts, n, k, inputs_per_row, gate_softcap, up_softcap);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQMxfp6MinBlocks)
    expert_gemm_q_mxfp6_swiglu(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,
                               const uint8_t* w_lo4, const uint8_t* w_hi2, const uint8_t* scales,
                               __nv_bfloat16* out, const int* perm, const int4* tiles,
                               const int* group_counts, int n, int k, int inputs_per_row,
                               float gate_softcap, float up_softcap) {
    expert_gemm_q_mxfp6_impl<true>(xq, xq_scales, xq_outer, w_lo4, w_hi2, scales, out, perm, tiles,
                                   group_counts, n, k, inputs_per_row, gate_softcap, up_softcap);
}

extern "C" __global__ void __launch_bounds__(kThreads, kQMxfp6MinBlocks)
    expert_gemm_q_mxfp6_combine(const uint8_t* xq, const uint8_t* xq_scales, const float* xq_outer,
                                const uint8_t* w_lo4, const uint8_t* w_hi2, const uint8_t* scales,
                                float* out_f32, const float* router_weights, const int* perm,
                                const int4* tiles, const int* group_counts, int n, int k,
                                int inputs_per_row) {
    expert_gemm_q_mxfp6_impl<false, true>(xq, xq_scales, xq_outer, w_lo4, w_hi2, scales, nullptr,
                                          perm, tiles, group_counts, n, k, inputs_per_row, 0.f, 0.f,
                                          out_f32, router_weights);
}
