// Matrix-vector products `out = W @ x` with FP8 E4M3 weights, BF16 inputs and outputs,
// and F32 accumulation, for decode. Also the kernel that quantizes BF16 weights to that
// format.
//
// A weight matrix [rows, k] is stored as E4M3 bytes [padded_rows, k], row-major, followed
// by one F32 scale per padded row, padded_rows being rows rounded up to a multiple of 32.
// Padding rows are zero. Row r holds round_e4m3(w / scale[r]) with scale[r] =
// amax(|w[r]|) / 448, so the largest weight of each row maps to E4M3's largest value.
//
// One launch runs a batch of up to kMaxSegments products that share k, as the BF16 GEMV in
// linear.cu does. A block of kWarps warps owns 2 kWarps consecutive rows, and each warp two
// rows, which are contiguous in memory: its 32 lanes read them as k / 8 sixteen-byte
// vectors, V = k / 256 per lane, so every load instruction covers 512 contiguous bytes. The
// padding keeps every load in bounds without a check.
//
// Each lane widens its weights exactly (E4M3 to F16 to F32), multiplies them with x and
// sums in F32 in order; a row's lanes then reduce with a butterfly shuffle, and the row's
// scale multiplies the F32 sum once before it rounds to BF16.
//
// With programmatic dependent launch (the launcher picks it per call), the kernel issues
// its weight and scale loads, which no kernel writes, before pdl_wait, and reads x only
// after it. It triggers after the wait, as linear.cu's GEMV does.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cstdint>

#include "mxfp8.cuh"
#include "pdl.cuh"
#include "ptx_common.cuh"
#include "quant_common.cuh"

namespace {

using siphon_ptx::evict_first_policy;
using siphon_quant::e4m3x2_to_float2;
using siphon_quant::e8m0_to_float;

constexpr int kMaxSegments = 8;
// Four warps per block beat eight and two in the decode step: 3.05 ms against 3.10 ms.
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kRowsPerWarp = 2;
constexpr float kE4m3Max = 448.f;

struct Segment {
    const uint8_t* w;
    // Per-row F32 scales (`const float*`) for gemv_fp8, or per-32 UE8M0 scales
    // (`const uint8_t*`, `[padded_rows, K / 32]`) for gemv_mxfp8.
    const void* scale;
    const __nv_bfloat16* x;
    __nv_bfloat16* out;
    int rows;
    // Blocks of this segment and every segment before it.
    int block_end;
};

struct Batch {
    Segment seg[kMaxSegments];
    int count;
    // Nonzero when launched with programmatic dependent launch.
    int pdl;
};

// Streams weights past L1 and marks L2 evict-first so consumed dense weights do not evict
// prefetched next-kernel weights or KV cache.
__device__ __forceinline__ uint4 load_weight(const uint4* p, uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ float load_scale(const float* p) {
    float v;
    asm volatile("ld.global.nc.L1::no_allocate.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t load_scale_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

// acc + dot(4 E4M3 weights in `w`, 4 BF16 inputs in `x01`, `x23`).
__device__ __forceinline__ float dot4(uint32_t w, uint32_t x01, uint32_t x23, float acc) {
    const float2 a = e4m3x2_to_float2(w & 0xffffu);
    const float2 b = e4m3x2_to_float2(w >> 16);
    acc = fmaf(a.x, lo(x01), acc);
    acc = fmaf(a.y, hi(x01), acc);
    acc = fmaf(b.x, lo(x23), acc);
    acc = fmaf(b.y, hi(x23), acc);
    return acc;
}

// Shared-memory slot of the input's 16-byte unit u. A lane reads the two units of its
// segment, 32 bytes past the previous lane's, so plain slots put two lanes of each
// quarter warp in one bank; swapping the units of every other group of 8 spreads them.
// With the input's loads issued together (see gemv_fp8), a step took 2.737 instead of
// 2.756 ms at context 0 and 3.261 instead of 3.286 ms at 32K.
__device__ __forceinline__ int x_slot(int u) { return u ^ ((u >> 3) & 1); }

// Pinned E4M3x2 -> F16x2 conversion (volatile prevents ptxas from sinking it past pdl_wait
// without adding a memory clobber).
__device__ __forceinline__ uint32_t cvt_e4m3x2_h2_pin(uint32_t pair) {
    return siphon_quant::cvt_e4m3x2_f16x2_pin(pair);
}

__device__ __forceinline__ float dot4_h2(uint32_t a_bits, uint32_t b_bits,
                                         uint32_t x01, uint32_t x23, float acc) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&a_bits));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&b_bits));
    acc = fmaf(a.x, lo(x01), acc);
    acc = fmaf(a.y, hi(x01), acc);
    acc = fmaf(b.x, lo(x23), acc);
    acc = fmaf(b.y, hi(x23), acc);
    return acc;
}

__device__ __forceinline__ float dot16_h2(const uint32_t (&h)[8], const uint4* xs, int seg,
                                          float acc) {
    const uint4 x0 = xs[x_slot(2 * seg)];
    const uint4 x1 = xs[x_slot(2 * seg + 1)];
    acc = dot4_h2(h[0], h[1], x0.x, x0.y, acc);
    acc = dot4_h2(h[2], h[3], x0.z, x0.w, acc);
    acc = dot4_h2(h[4], h[5], x1.x, x1.y, acc);
    acc = dot4_h2(h[6], h[7], x1.z, x1.w, acc);
    return acc;
}

__device__ __forceinline__ void pre_cvt_chunk(uint4 w, uint32_t (&h)[8]) {
    h[0] = cvt_e4m3x2_h2_pin(w.x & 0xffffu);
    h[1] = cvt_e4m3x2_h2_pin(w.x >> 16);
    h[2] = cvt_e4m3x2_h2_pin(w.y & 0xffffu);
    h[3] = cvt_e4m3x2_h2_pin(w.y >> 16);
    h[4] = cvt_e4m3x2_h2_pin(w.z & 0xffffu);
    h[5] = cvt_e4m3x2_h2_pin(w.z >> 16);
    h[6] = cvt_e4m3x2_h2_pin(w.w & 0xffffu);
    h[7] = cvt_e4m3x2_h2_pin(w.w >> 16);
}

// acc + dot(16 E4M3 weights, the 16 BF16 inputs of segment `seg` of `xs`, units 2 seg and
// 2 seg + 1).
__device__ __forceinline__ float dot16(uint4 w, const uint4* xs, int seg, float acc) {
    const uint4 x0 = xs[x_slot(2 * seg)];
    const uint4 x1 = xs[x_slot(2 * seg + 1)];
    acc = dot4(w.x, x0.x, x0.y, acc);
    acc = dot4(w.y, x0.z, x0.w, acc);
    acc = dot4(w.z, x1.x, x1.y, acc);
    acc = dot4(w.w, x1.z, x1.w, acc);
    return acc;
}

// K inputs per row, V 16-byte loads per lane.
// - `kMxfp8 == false`: per-row F32 scales (`const float*`).
// - `kMxfp8 == true`: per-32 UE8M0 block scales (`const uint8_t*`, `[padded_rows, K / 32]`).
template <bool kMxfp8, int K, int V>
__device__ void gemv_impl(const Batch& b, __nv_bfloat16* x_smem) {
    constexpr int R = kRowsPerWarp;
    static_assert(R * K == 512 * V, "a warp's rows fill its loads exactly");
    static_assert(!kMxfp8 || K % 512 == 0, "each row fills whole warp stripes so scale words align");
    constexpr int kRowsPerBlock = kWarps * R;
    constexpr int kRowVecs = K / 16;
    constexpr int kRowStripes = kRowVecs / 32;
    constexpr int kRowScales = K / 32;
    constexpr int kWarpScaleWords = R * kRowScales / 4;
    static_assert(!kMxfp8 || kWarpScaleWords <= 64,
                  "a warp's scales fit in two u32 registers per lane");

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
    const auto* w = reinterpret_cast<const uint4*>(seg.w + size_t(row0) * K);
    const uint64_t policy = evict_first_policy();

    // FP8 pre-converts the first 5 weight chunks for K=2304 (fits 64-reg budget, 0 spills);
    // MXFP8 pre-converts all V chunks and pre-shuffles UE8M0 scales during the PDL lead window.
    constexpr int kPre = kMxfp8 ? V : ((V == 9) ? 5 : 0);
    uint4 wv[V];
#pragma unroll
    for (int v = 0; v < V; ++v) {
        wv[v] = load_weight(w + v * 32 + lane, policy);
    }

    float scale = 1.f;
    float sc_f[kMxfp8 ? V : 1];
    uint32_t wh[kPre > 0 ? kPre : 1][8];
    if constexpr (!kMxfp8) {
        // Lane r < R loads the scale of row r; padding rows have scales too.
        scale = lane < R ? load_scale(static_cast<const float*>(seg.scale) + row0 + lane) : 0.f;
        if constexpr (kPre > 0) {
#pragma unroll
            for (int v = 0; v < kPre; ++v) {
                pre_cvt_chunk(wv[v], wh[v]);
            }
        }
    } else {
        const auto* s_ptr = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(seg.scale) + size_t(row0) * kRowScales);
        const uint32_t sc0 = lane < kWarpScaleWords ? load_scale_u32(s_ptr + lane) : 0u;
        const uint32_t sc1 =
            lane + 32 < kWarpScaleWords ? load_scale_u32(s_ptr + 32 + lane) : 0u;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            pre_cvt_chunk(wv[v], wh[v]);
        }
        const int lane_word = lane >> 3;
        const int byte_shift = ((lane >> 1) & 3) * 8;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int word_base = v * 4;
            const uint32_t word =
                word_base < 32
                    ? __shfl_sync(0xffffffffu, sc0, word_base + lane_word)
                    : __shfl_sync(0xffffffffu, sc1, (word_base - 32) + lane_word);
            sc_f[v] = e8m0_to_float((word >> byte_shift) & 0xffu);
        }
    }

    // Triggering before the wait cost 50 us per step: the next kernel's blocks then take
    // SM slots while this one still needs them. ptxas moves read-only loads freely across
    // griddepcontrol.wait and placed an unconditional wait before them; a branch keeps it
    // after the loads.
    if (b.pdl) {
        pdl_wait();
    }
    pdl_trigger();

    // Every load of x before any store, so the loads overlap.
    const auto* x = reinterpret_cast<const uint4*>(seg.x);
    auto* xs = reinterpret_cast<uint4*>(x_smem);
    constexpr int kXUnits = K / 8;
    constexpr int kXPerThread = (kXUnits + kThreads - 1) / kThreads;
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
            xs[x_slot(u)] = xv[i];
        }
    }
    __syncthreads();

    float acc[R] = {};
    if constexpr (!kMxfp8) {
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int j = v * 32 + lane;
            const int r = j / kRowVecs;
            const float d = (kPre > 0 && v < kPre)
                                ? dot16_h2(wh[v < kPre ? v : 0], xs, j - r * kRowVecs, 0.f)
                                : dot16(wv[v], xs, j - r * kRowVecs, 0.f);
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                // Rows this load touches: the select folds away where r is known.
                if (rr * kRowVecs <= v * 32 + 31 && (rr + 1) * kRowVecs > v * 32) {
                    acc[rr] += r == rr ? d : 0.f;
                }
            }
        }
    } else {
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const int r = v / kRowStripes;
            const int seg_base = (v % kRowStripes) * 32;
            const float d = dot16_h2(wh[v], xs, seg_base + lane, 0.f);
            acc[r] = fmaf(sc_f[v], d, acc[r]);
        }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int offset = 16; offset >= 1; offset /= 2) {
            acc[rr] += __shfl_xor_sync(0xffffffffu, acc[rr], offset);
        }
    }
    // Lane r stores row r.
    float mine = acc[0];
#pragma unroll
    for (int rr = 1; rr < R; ++rr) {
        mine = lane == rr ? acc[rr] : mine;
    }
    const int row = row0 + lane;
    if (lane < R && row < seg.rows) {
        seg.out[row] = __float2bfloat16_rn(kMxfp8 ? mine : scale * mine);
    }
}

}  // namespace

// Entry points by k: the launcher picks one. Dynamic shared memory: k * 2 bytes.
#define GEMV_ENTRY(name, mxfp8, K, V)                                                      \
    extern "C" __global__ void __launch_bounds__(kThreads)                                 \
    name(const __grid_constant__ Batch batch) {                                            \
        extern __shared__ uint4 x_smem[];                                                  \
        gemv_impl<mxfp8, K, V>(batch, reinterpret_cast<__nv_bfloat16*>(x_smem));           \
    }

// The attention input projections and the LM head.
GEMV_ENTRY(gemv_fp8_k2304, false, 2304, 9)
// The output projection.
GEMV_ENTRY(gemv_fp8_k3072, false, 3072, 12)
GEMV_ENTRY(gemv_mxfp8_k3072, true, 3072, 12)

// Quantizes a BF16 matrix [rows, k] to the layout above: one block per row writes the
// row's E4M3 bytes to q [rows, k] and its scale to scale[row]. The caller zeroes the
// padding rows. An all-zero row gets scale 0 and zero bytes. Each byte is w / scale
// rounded to the nearest E4M3 value, ties to even, saturated to +-448.
extern "C" __global__ void __launch_bounds__(kThreads)
quantize_e4m3_rows(const __nv_bfloat16* __restrict__ w, int k, uint8_t* __restrict__ q,
                   float* __restrict__ scale) {
    __shared__ float warp_max[kWarps];
    const int row = blockIdx.x;
    const __nv_bfloat16* src = w + size_t(row) * k;
    float amax = 0.f;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    if (threadIdx.x % 32 == 0) {
        warp_max[threadIdx.x / 32] = amax;
    }
    __syncthreads();
    amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) {
        amax = fmaxf(amax, warp_max[i]);
    }
    const float s = amax / kE4m3Max;
    if (threadIdx.x == 0) {
        scale[row] = s;
    }
    uint8_t* dst = q + size_t(row) * k;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        const float v = s > 0.f ? __bfloat162float(src[i]) / s : 0.f;
        dst[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

// ---------------------------------------------------------------------------
// Matrix products `out = x @ W^T` on FP8 tensor cores, for prefill (opt-in): W is an FP8
// matrix in the layout above, x is [m, k] BF16 quantized by `quantize_rows_mxfp8_dense`
// to MXFP8 (E4M3 values, a UE8M0 scale per 32, see mxfp8.cuh), out is [m, n] BF16.
//
// Each product of 32 values runs on the block-scaled FP8 MMA (`kind::mxf8f6f4`, m16n8k32,
// F32 accumulators) with the input's scales as A scales and B scales 1, so the sums are
// exact products of the E4M3 values in F32; the weight row's F32 scale multiplies each
// sum once before it rounds to BF16, as the FP8 GEMV does.
//
// One launch runs up to kMaxProducts products that share m and k. A block of 8 warps
// computes one 128 x 128 tile of one product, m fastest so that blocks sharing a weight
// tile run together; each warp 64 rows by 32 columns. A stage holds 128 values of each
// of the tile's x and W rows and the x rows' 4 scales, in 3 stages, with rows XOR-swizzled
// in 16-byte chunks so that ldmatrix reads are free of bank conflicts. Rows past m and n
// load as zeros, and stores past them are skipped.

namespace gemm8 {

constexpr int kMaxProducts = 8;
constexpr int kBk = 128;

struct Product {
    const uint8_t* w;
    // Per-row F32 scales (`const float*`) when `!kBlockScaleB`, or per-32 UE8M0 scales
    // (`const uint8_t*`, `[n, k / 32]`) when `kBlockScaleB`.
    const void* w_scale;
    const uint8_t* x;
    const uint8_t* x_scale;
    __nv_bfloat16* out;
    int n;
    // Tiles of this product and every product before it.
    int tile_end;
};

struct Batch {
    Product p[kMaxProducts];
    int count;
    int m;
    int k;
    int pdl;
    // Row stride of weight matrix `p.w` in elements (`0` means `k`).
    int w_stride;
};

using siphon_ptx::TensorMap;
using siphon_ptx::argmax_better;
using siphon_ptx::cp_async_commit;
using siphon_ptx::cp_async_wait;
using siphon_ptx::evict_first_policy;
using siphon_ptx::ldmatrix_x4;
using siphon_ptx::smem_addr;
#if !SIPHON_SM89
using siphon_ptx::cp_async_mbar_arrive;
using siphon_ptx::mbar_arrive;
using siphon_ptx::mbar_arrive_expect_tx;
using siphon_ptx::mbar_init;
using siphon_ptx::mbar_wait;
using siphon_ptx::tma_load_2d;
#endif

struct alignas(128) TmaBatch {
    TensorMap tmap_w[kMaxProducts];
    TensorMap tmap_x[kMaxProducts];
    Batch b;
    float* partials;
    uint32_t* flags;
    int total_tiles;
    int dp_tiles;
};

struct SplitKBatch {
    Product p[kMaxProducts];
    float* partials;
    uint32_t* counters;
    int count;
    int m;
    int k;
    int pdl;
    // Row stride of weight matrix `p.w` in elements (`0` means `k`).
    int w_stride;
};

struct QuantItem {
    const __nv_bfloat16* x;
    uint8_t* values;
    uint8_t* scales;
};

struct QuantBatch {
    QuantItem item[kMaxProducts];
    int count;
    int rows;
    int k;
    int pdl;
};

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    siphon_ptx::cp_async16_cg_zfill(dst, src, valid ? 16 : 0);
}

__device__ __forceinline__ void cp_async16_evict(uint32_t dst, const void* src, bool valid,
                                                 uint64_t policy) {
    siphon_ptx::cp_async16_cg_evict_zfill(dst, src, valid ? 16 : 0, policy);
}

__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {
    siphon_ptx::cp_async4_ca_zfill(dst, src, valid ? 4 : 0);
}

// c += a b: on sm_120a, block-scaled MMA with A scales of rows g and g + 8 from byte kByte
// of lanes 4g and 4g + 1's `scale_a` (and B scales from `scale_b` if `kBlockScaleB`, else 1).
// On sm_89, native Ada FP8 MMA when `!kBlockScaleB` (per-row F32 input and weight scales
// multiply in the epilogue); `kBlockScaleB` traps on sm_89.
template <int kByte, bool kBlockScaleB>
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                    uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
#if SIPHON_SM89
    (void)scale_a;
    (void)scale_b;
    if constexpr (kBlockScaleB) {
        (void)c;
        (void)a;
        (void)b0;
        (void)b1;
        __trap();
    } else {
        siphon_quant::mma_fp8_m16n8k32_f32_acc(c, a, b0, b1);
    }
#else
    if constexpr (kBlockScaleB) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
            "e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
            "{%13}, {%11,%12};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
              "h"(uint16_t(kByte)), "h"(uint16_t(0)), "r"(scale_b));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
            "e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
            "{%13}, {%12,%12};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
              "h"(uint16_t(kByte)), "h"(uint16_t(0)), "r"(0x7f7f7f7fu));
    }
#endif
}

#if SIPHON_SM89
// Per-row activation quantization ceiling for sm_89 Ada FP8 dense GEMMs: 1.125f is the largest
// E4M3 value satisfying 128 * 1.125 * 448 = 64,512 < 65,504 (F16 max), allowing an entire
// 128-element K stage (4x m16n8k32 MMAs) to accumulate in F16 at Ada's full 660 TF/s rate with
// a single F16->F32 promotion per stage and zero in-loop rescaling instructions.
constexpr float kSm89DenseMax = 1.125f;
#endif

__device__ __forceinline__ void mma_fp8_f16_init(uint32_t& h0, uint32_t& h1,
                                                 const uint32_t (&a)[4], uint32_t b0,
                                                 uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_init(h0, h1, a, b0, b1);
}

__device__ __forceinline__ void mma_fp8_f16_acc(uint32_t& h0, uint32_t& h1,
                                                const uint32_t (&a)[4], uint32_t b0,
                                                uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_acc(h0, h1, a, b0, b1);
}

// 2D L2-aware CTA swizzle: groups `kGroupM` consecutive M-tiles across N so concurrent SMs
// form a compact square-ish working set and reuse A tiles in L2 across waves.
__device__ __forceinline__ void swizzle_tile_2d(int local_tile, int tiles_m, int tiles_n,
                                                int& out_m_tile, int& out_n_tile) {
    constexpr int kGroupM = 8;
    const int tiles_per_group = kGroupM * tiles_n;
    const int group_id = local_tile / tiles_per_group;
    const int first_m = group_id * kGroupM;
    const int group_m = min(kGroupM, tiles_m - first_m);
    const int in_group = local_tile - group_id * tiles_per_group;
    out_m_tile = first_m + (in_group % group_m);
    out_n_tile = in_group / group_m;
}

// Warp-local SMEM-staged coalesced 128-bit (`uint4`) BF16 epilogue (0 bank conflicts, 0 cross-warp
// barriers, 64B/96B/128B full-sector row stores eliminating L2 RMW promotion misses).
// Requires `epi_w` to hold `8 * kWarpCols` BF16 elements (`kWarpCols == 32, 48, or 64`).
template <int kMi, int kNi, int kWarpRows, int kWarpCols, bool kBlockScaleB, bool kHasRowScale>
__device__ __forceinline__ void store_bf16_coalesced(
    __nv_bfloat16* __restrict__ out, const void* __restrict__ w_scale,
    const float* __restrict__ x_scale_f32, const float (&res)[kMi][kNi][4],
    __nv_bfloat16* __restrict__ epi_w, int m, int n, int m0, int n0, int wm, int wn, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_col0 = n0 + wn * kWarpCols;
    if constexpr (kWarpCols == 16 || kWarpCols == 32 || kWarpCols == 48 || kWarpCols == 64) {
        if ((n & 7) == 0 && warp_col0 + kWarpCols <= n) {
            const uint4* const epi_u4 = reinterpret_cast<const uint4*>(epi_w);
            // Preload `w_scale` once across all (mi, h) iterations when register budget allows
            // (`kNi <= 4`), cutting epilogue L1TEX global loads 4x and hiding load latency.
            constexpr bool kCacheWScale = !kBlockScaleB && (kNi <= 4);
            float2 ws_cache[kCacheWScale ? kNi : 1];
            if constexpr (kCacheWScale) {
                const auto* const w_scale_f32 = static_cast<const float*>(w_scale);
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    ws_cache[ni] = *reinterpret_cast<const float2*>(
                        w_scale_f32 + warp_col0 + ni * 8 + 2 * t);
                }
            }
#pragma unroll
            for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row_base = m0 + wm * kWarpRows + mi * 16 + 8 * h;
                    if (row_base >= m) {
                        continue;
                    }
                    const float rscale =
                        (kHasRowScale && row_base + g < m) ? x_scale_f32[row_base + g] : 1.f;
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        float s0 = 1.f;
                        float s1 = 1.f;
                        if constexpr (kCacheWScale) {
                            s0 = ws_cache[ni].x;
                            s1 = ws_cache[ni].y;
                        } else if constexpr (!kBlockScaleB) {
                            const float2 s2 = *reinterpret_cast<const float2*>(
                                static_cast<const float*>(w_scale) + warp_col0 + ni * 8 + 2 * t);
                            s0 = s2.x;
                            s1 = s2.y;
                        }
                        const float v0 = kHasRowScale ? ((res[mi][ni][2 * h] * rscale) * s0)
                                                      : (res[mi][ni][2 * h] * s0);
                        const float v1 = kHasRowScale ? ((res[mi][ni][2 * h + 1] * rscale) * s1)
                                                      : (res[mi][ni][2 * h + 1] * s1);
                        const int c_swiz = (kWarpCols == 64)
                                               ? (ni ^ g)
                                               : ((kWarpCols == 48 || kWarpCols == 16)
                                                      ? (ni ^ ((g >> 2) & 1))
                                                      : (ni ^ (g >> 1)));
                        *reinterpret_cast<__nv_bfloat162*>(epi_w + g * kWarpCols + c_swiz * 8 +
                                                           2 * t) =
                            __floats2bfloat162_rn(v0, v1);
                    }
                    __syncwarp();
                    if constexpr (kWarpCols == 64) {
                        const int er = lane >> 3;  // 0..3
                        const int ec = lane & 7;   // 0..7 (8 x 16B = 128B cache line/row)
#pragma unroll
                        for (int rb = 0; rb < 2; ++rb) {
                            const int lr = rb * 4 + er;
                            const int gr = row_base + lr;
                            if (gr < m) {
                                *reinterpret_cast<uint4*>(out + size_t(gr) * n + warp_col0 +
                                                          ec * 8) = epi_u4[lr * 8 + (ec ^ lr)];
                            }
                        }
                    } else if constexpr (kWarpCols == 48) {
                        if (lane < 24) {
                            const int er = lane / 6;  // 0..3
                            const int ec = lane % 6;  // 0..5 (6 x 16B = 96B = three 32B sectors)
#pragma unroll
                            for (int rb = 0; rb < 2; ++rb) {
                                const int lr = rb * 4 + er;
                                const int gr = row_base + lr;
                                if (gr < m) {
                                    *reinterpret_cast<uint4*>(out + size_t(gr) * n + warp_col0 +
                                                              ec * 8) = epi_u4[lr * 6 + (ec ^ rb)];
                                }
                            }
                        }
                    } else if constexpr (kWarpCols == 16) {
                        if (lane < 16) {
                            const int lr = lane >> 1;  // 0..7
                            const int ec = lane & 1;   // 0..1 (2 x 16B = 32B = one 32B sector)
                            const int gr = row_base + lr;
                            if (gr < m) {
                                *reinterpret_cast<uint4*>(out + size_t(gr) * n + warp_col0 +
                                                          ec * 8) =
                                    epi_u4[lr * 2 + (ec ^ (lr >> 2))];
                            }
                        }
                    } else {
                        const int lr = lane >> 2;  // 0..7
                        const int ec = lane & 3;   // 0..3 (4 x 16B = 64B = two 32B sectors/row)
                        const int gr = row_base + lr;
                        if (gr < m) {
                            *reinterpret_cast<uint4*>(out + size_t(gr) * n + warp_col0 + ec * 8) =
                                epi_u4[lr * 4 + (ec ^ (lr >> 1))];
                        }
                    }
                    __syncwarp();
                }
            }
            return;
        }
    }
    // Ragged tail or narrow-warp fallback.
#pragma unroll
    for (int ni = 0; ni < kNi; ++ni) {
        const int col = warp_col0 + ni * 8 + 2 * t;
        if (col >= n) {
            continue;
        }
        const bool second = col + 1 < n;
        float s0 = 1.f;
        float s1 = 1.f;
        if constexpr (!kBlockScaleB) {
            const auto* w_scale_f32 = static_cast<const float*>(w_scale);
            if (second) {
                const float2 s2 = *reinterpret_cast<const float2*>(w_scale_f32 + col);
                s0 = s2.x;
                s1 = s2.y;
            } else {
                s0 = w_scale_f32[col];
                s1 = 0.f;
            }
        }
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * kWarpRows + mi * 16 + g + 8 * h;
                if (row >= m) {
                    continue;
                }
                __nv_bfloat16* dst_row = out + size_t(row) * n + col;
                const float rscale = kHasRowScale ? x_scale_f32[row] : 1.f;
                const float v0 =
                    kHasRowScale ? ((res[mi][ni][2 * h] * rscale) * s0) : (res[mi][ni][2 * h] * s0);
                const float v1 = kHasRowScale ? ((res[mi][ni][2 * h + 1] * rscale) * s1)
                                              : (res[mi][ni][2 * h + 1] * s1);
                if (second && n % 2 == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(dst_row) = __floats2bfloat162_rn(v0, v1);
                } else {
                    dst_row[0] = __float2bfloat16_rn(v0);
                    if (second) {
                        dst_row[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
    }
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a [rows, 128] byte tile.
__device__ __forceinline__ int offset(int row, int chunk) {
    return row * kBk + ((chunk ^ (row & 7)) << 4);
}

// Byte offset of 16-byte chunk `chunk` (0..3) of row `row` in a [rows, 64] byte tile
// with hardware TMA `CU_TENSOR_MAP_SWIZZLE_64B` (`Swizzle<2, 4, 3>`).
__device__ __forceinline__ int offset64(int row, int chunk) {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

// Blackwell sm_120a Persistent Stream-K TMA + warp-specialized dense FP8/MXFP8 GEMM:
// - `num_ctas` persistent CTAs (`min(sms, total_tiles)`) partition `total_tiles * (k / 128)`
//   K-units evenly for ~99.5% wave efficiency across all shapes (eliminating partial-wave tails
//   on W_o and QKV). Since `total_tiles >= num_ctas`, every split tile has at most 2 CTAs
//   (owner `cta` and helper `cta + 1`), reduced deterministically in F32 via `partials`/`flags`.
// - `kWarpsM * kWarpsN` dedicated compute warps (zero global loads, zero `__syncthreads()` in
//   the K-loop; `bar.sync 1` synchronizes only consumer warps during split-tile reduction).
// - 1 dedicated producer warp issuing 2D hardware-swizzled TMA (`SWIZZLE_64B`, `kBk = 64`)
//   seamlessly across tile boundaries so next-tile loads overlap with the previous epilogue.
#if !SIPHON_SM89
template <int kBm, int kBn, int kWarpsM, int kWarpsN, int kStages, bool kBlockScaleB>
__device__ void gemm_tma_ws(const TmaBatch& tb, uint8_t* smem) {
    constexpr int kTmaBk = 64;
    constexpr int kConsWarps = kWarpsM * kWarpsN;
    constexpr int kConsThreads = 32 * kConsWarps;
    constexpr int kWarpRows = kBm / kWarpsM;
    constexpr int kWarpCols = kBn / kWarpsN;
    constexpr int kMi = kWarpRows / 16;
    constexpr int kNi = kWarpCols / 8;
    constexpr int kAcc = kMi * kNi;
    constexpr int kStageA = kBm * kTmaBk;
    constexpr int kStageB = kBn * kTmaBk;
    constexpr int kStageBytes = kStageA + kStageB;
    constexpr int kScaleSlots = 4;
    constexpr int kScaleA = kBm * 4;
    constexpr int kScaleB = kBlockScaleB ? kBn * 4 : 0;
    constexpr int kScaleSlotBytes = kScaleA + kScaleB;
    constexpr int kBarsOffset = kStages * kStageBytes + kScaleSlots * kScaleSlotBytes;
    constexpr int kEpiWarpBytes = 8 * kWarpCols * 2;
    constexpr int kEpiOffset = kBarsOffset + 128;
    static_assert(kStageBytes % 128 == 0 && kScaleSlotBytes % 128 == 0,
                  "128B alignment for TMA destinations and mbarriers");
    static_assert(kEpiOffset + kConsWarps * kEpiWarpBytes <= 101376,
                  "TMA WS + coalesced epilogue shared memory fits 1 CTA/SM");
    static_assert(kBm % 32 == 0 && kBn % 32 == 0, "producer warp covers scales evenly");

    const Batch& b = tb.b;
    const int m = b.m, k = b.k;
    const int tiles_m = (m + kBm - 1) / kBm;
    const int k_iters = k / 128;  // k % 128 == 0; 1 Stream-K unit = 2 TMA k64 stages
    const int num_ctas = int(gridDim.x);
    const int cta = int(blockIdx.x);
    const int dp_tiles = tb.dp_tiles;
    const int sk_tiles = tb.total_tiles - dp_tiles;
    const int64_t sk_iters = int64_t(sk_tiles) * k_iters;
    const int sk_begin = sk_tiles > 0 ? int((sk_iters * cta) / num_ctas) : 0;
    const int sk_end = sk_tiles > 0 ? int((sk_iters * (cta + 1)) / num_ctas) : 0;
    if (cta >= dp_tiles && sk_begin >= sk_end) {
        return;
    }

    auto decode_tile = [&](int tile_id, int& out_s, int& out_m0, int& out_n0) {
        int s = 0;
        int tile_begin = 0;
        while (s + 1 < b.count && tile_id >= b.p[s].tile_end) {
            tile_begin = b.p[s].tile_end;
            ++s;
        }
        const int local_tile = tile_id - tile_begin;
        const int tiles_n = (b.p[s].n + kBn - 1) / kBn;
        int mt, nt;
        swizzle_tile_2d(local_tile, tiles_m, tiles_n, mt, nt);
        out_s = s;
        out_m0 = mt * kBm;
        out_n0 = nt * kBn;
    };

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t smem0 = smem_addr(smem);
    uint64_t* const full_bar = reinterpret_cast<uint64_t*>(smem + kBarsOffset);
    uint64_t* const empty_bar = full_bar + kStages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbar_init(smem_addr(&full_bar[st]), 2u);
            mbar_init(smem_addr(&empty_bar[st]), uint32_t(kConsWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (warp == kConsWarps) {
        // Dedicated TMA + MXFP8 scale producer warp, streaming across tiles.
        if (b.pdl) {
            pdl_wait();
        }
        pdl_trigger();
        constexpr int kScaleLoadsA = kBm / 32;
        constexpr int kScaleLoadsB = kBn / 32;
        const size_t scale_stride = size_t(k / 32);

        int st = 0;
        uint32_t empty_phase = 0u;
        int sslot = 0;
        int gstep = 0;

        // Unified single loop over DP tiles followed by Stream-K tail chunks (avoids inlining
        // duplicate loop bodies and minimizes register pressure).
        int dp_tid = cta;
        int cur_iter = sk_begin;
        while (dp_tid < dp_tiles || cur_iter < sk_end) {
            int tile_id, k_it0, k_it1;
            if (dp_tid < dp_tiles) {
                tile_id = dp_tid;
                k_it0 = 0;
                k_it1 = k_iters;
                dp_tid += num_ctas;
            } else {
                const int local_tile = cur_iter / k_iters;
                k_it0 = cur_iter - local_tile * k_iters;
                const int tile_end_iter = (local_tile + 1) * k_iters;
                k_it1 = min(sk_end, tile_end_iter) - local_tile * k_iters;
                cur_iter += (k_it1 - k_it0);
                tile_id = dp_tiles + local_tile;
            }

            int s, m0, n0;
            decode_tile(tile_id, s, m0, n0);
            const Product& p = b.p[s];
            const int n = p.n;
            const auto* ws = kBlockScaleB ? static_cast<const uint8_t*>(p.w_scale) : nullptr;

            for (int it = k_it0; it < k_it1; ++it) {
                // Even k64 stage + 4B block scales for this k128 iter. Arrive `fbar0` as soon as
                // cp.async scales complete (BEFORE waiting on `empty_bar[st1]`) so consumers wake
                // up immediately when `st0`'s TMA lands without stalling behind `st1`.
                if (gstep >= kStages) {
                    mbar_wait(smem_addr(&empty_bar[st]), empty_phase);
                }
                const uint32_t fbar0 = smem_addr(&full_bar[st]);
                if (lane == 0) {
                    mbar_arrive_expect_tx(fbar0, uint32_t(kStageBytes));
                    tma_load_2d(smem0 + st * kStageBytes, &tb.tmap_x[s], (2 * it) * kTmaBk, m0,
                                fbar0);
                    tma_load_2d(smem0 + st * kStageBytes + kStageA, &tb.tmap_w[s],
                                (2 * it) * kTmaBk, n0, fbar0);
                }
                const uint32_t sbase = smem0 + kStages * kStageBytes + sslot * kScaleSlotBytes;
#pragma unroll
                for (int i = 0; i < kScaleLoadsA; ++i) {
                    const int row = lane + 32 * i;
                    const bool ok = m0 + row < m;
                    cp_async4(sbase + 4 * row,
                              p.x_scale + size_t(ok ? m0 + row : 0) * scale_stride + it * 4, ok);
                }
                if constexpr (kBlockScaleB) {
#pragma unroll
                    for (int i = 0; i < kScaleLoadsB; ++i) {
                        const int row = lane + 32 * i;
                        const bool ok = n0 + row < n;
                        cp_async4(sbase + kScaleA + 4 * row,
                                  ws + size_t(ok ? n0 + row : 0) * scale_stride + it * 4, ok);
                    }
                }
                cp_async_commit();
                cp_async_wait<0>();
                __syncwarp();
                if (lane == 0) {
                    mbar_arrive(fbar0);
                }
                if (++st == kStages) {
                    st = 0;
                    if (gstep >= kStages) {
                        empty_phase ^= 1u;
                    }
                }
                ++gstep;
                sslot = (sslot + 1) & (kScaleSlots - 1);

                // Odd k64 TMA: scales for this k128 iter are already in SMEM, so arrive `fbar1`
                // immediately upon TMA issue.
                if (gstep >= kStages) {
                    mbar_wait(smem_addr(&empty_bar[st]), empty_phase);
                }
                const uint32_t fbar1 = smem_addr(&full_bar[st]);
                if (lane == 0) {
                    mbar_arrive_expect_tx(fbar1, uint32_t(kStageBytes));
                    tma_load_2d(smem0 + st * kStageBytes, &tb.tmap_x[s], (2 * it + 1) * kTmaBk, m0,
                                fbar1);
                    tma_load_2d(smem0 + st * kStageBytes + kStageA, &tb.tmap_w[s],
                                (2 * it + 1) * kTmaBk, n0, fbar1);
                    mbar_arrive(fbar1);
                }
                if (++st == kStages) {
                    st = 0;
                    if (gstep >= kStages) {
                        empty_phase ^= 1u;
                    }
                }
                ++gstep;
            }
        }
        return;
    }

    // Consumer warps (`0 .. kConsWarps - 1`).
    const int wn = warp % kWarpsN;
    const int wm = warp / kWarpsN;
    const int a_row = wm * kWarpRows + lane % 16;
    const int b_row = wn * kWarpCols + lane % 8 + lane / 16 * 8;
    const int scale_row = wm * kWarpRows + lane / 4 + 8 * (lane % 2);
    const int g = lane / 4;

    int st = 0;
    uint32_t full_phase = 0u;
    int sslot = 0;

    int dp_tid = cta;
    int cur_iter = sk_begin;
    while (dp_tid < dp_tiles || cur_iter < sk_end) {
        int tile_id, k_it0, k_it1, sk_tile_end_iter;
        if (dp_tid < dp_tiles) {
            tile_id = dp_tid;
            k_it0 = 0;
            k_it1 = k_iters;
            sk_tile_end_iter = 0;
            dp_tid += num_ctas;
        } else {
            const int local_tile = cur_iter / k_iters;
            k_it0 = cur_iter - local_tile * k_iters;
            sk_tile_end_iter = (local_tile + 1) * k_iters;
            k_it1 = min(sk_end, sk_tile_end_iter) - local_tile * k_iters;
            cur_iter += (k_it1 - k_it0);
            tile_id = dp_tiles + local_tile;
        }

        int s, m0, n0;
        decode_tile(tile_id, s, m0, n0);
        const Product& p = b.p[s];
        const int n = p.n;
        const bool warp_active = m0 + wm * kWarpRows < m && n0 + wn * kWarpCols < n;

        float acc[kMi][kNi][4] = {};

        auto compute_k64 = [&]<int kB0, int kB1>(int stage, int cur_sslot,
                                                 const uint32_t (&sa)[kMi],
                                                 const uint32_t (&sb)[kNi <= 4 ? kNi : 1]) {
            const uint32_t base = smem0 + stage * kStageBytes;
            if constexpr (kNi <= 4) {
                (void)cur_sslot;
                uint32_t af[2][kMi][4];
                uint32_t bf[2][kNi][2];
                auto load_ab = [&](int buf, int sub) {
#pragma unroll
                    for (int nj = 0; nj < kNi; nj += 2) {
                        uint32_t r[4];
                        ldmatrix_x4(r,
                                    base + kStageA + offset64(b_row + nj * 8, 2 * sub + lane / 8 % 2));
                        bf[buf][nj][0] = r[0];
                        bf[buf][nj][1] = r[1];
                        bf[buf][nj + 1][0] = r[2];
                        bf[buf][nj + 1][1] = r[3];
                    }
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        ldmatrix_x4(af[buf][mi],
                                    base + offset64(a_row + mi * 16, 2 * sub + lane / 16));
                    }
                };
                load_ab(0, 0);
                load_ab(1, 1);
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        uint32_t sb_val = 0x7f7f7f7fu;
                        if constexpr (kBlockScaleB && kNi <= 4) {
                            sb_val = sb[ni];
                        }
                        mma<kB0, kBlockScaleB>(acc[mi][ni], af[0][mi], bf[0][ni][0], bf[0][ni][1],
                                               sa[mi], sb_val);
                    }
                }
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        uint32_t sb_val = 0x7f7f7f7fu;
                        if constexpr (kBlockScaleB && kNi <= 4) {
                            sb_val = sb[ni];
                        }
                        mma<kB1, kBlockScaleB>(acc[mi][ni], af[1][mi], bf[1][ni][0], bf[1][ni][1],
                                               sa[mi], sb_val);
                    }
                }
            } else {
                // `128x192` path (`4x4+1` = 544 threads, kNi == 6, kWarpCols == 48, 96-reg budget,
                // 4 warps/SMSP, 0 stack spills): single B-pair `b[4]` per nj = 0,2,4.
                (void)sb;
                const uint32_t* const b_sc =
                    kBlockScaleB ? reinterpret_cast<const uint32_t*>(
                                       smem + kStages * kStageBytes + cur_sslot * kScaleSlotBytes +
                                       kScaleA)
                                 : nullptr;
                (void)b_sc;
                auto run_sub = [&]<int kByte>(int sub) {
                    uint32_t af[kMi][4];
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        ldmatrix_x4(af[mi], base + offset64(a_row + mi * 16, 2 * sub + lane / 16));
                    }
#pragma unroll
                    for (int nj = 0; nj < kNi; nj += 2) {
                        uint32_t b[4];
                        ldmatrix_x4(b, base + kStageA +
                                           offset64(b_row + nj * 8, 2 * sub + lane / 8 % 2));
                        uint32_t sb0 = 0x7f7f7f7fu;
                        uint32_t sb1 = 0x7f7f7f7fu;
                        if constexpr (kBlockScaleB) {
                            const int lc0 = wn * kWarpCols + nj * 8 + g;
                            const int lc1 = lc0 + 8;
                            sb0 = n0 + lc0 < n ? b_sc[lc0] : 0x7f7f7f7fu;
                            sb1 = n0 + lc1 < n ? b_sc[lc1] : 0x7f7f7f7fu;
                        }
#pragma unroll
                        for (int mi = 0; mi < kMi; ++mi) {
                            mma<kByte, kBlockScaleB>(acc[mi][nj], af[mi], b[0], b[1], sa[mi], sb0);
                            mma<kByte, kBlockScaleB>(acc[mi][nj + 1], af[mi], b[2], b[3], sa[mi],
                                                     sb1);
                        }
                    }
                };
                run_sub.template operator()<kB0>(0);
                run_sub.template operator()<kB1>(1);
            }
        };

        for (int it = k_it0; it < k_it1; ++it) {
            const int cur_sslot = sslot;
            sslot = (sslot + 1) & (kScaleSlots - 1);

            // Even k64 stage (kByte = 0, 1)
            const int st0 = st;
            const uint32_t ph0 = full_phase;
            if (++st == kStages) {
                st = 0;
                full_phase ^= 1u;
            }
            mbar_wait(smem_addr(&full_bar[st0]), ph0);
            uint32_t sa[kMi] = {};
            uint32_t sb[kNi <= 4 ? kNi : 1] = {};
            if (warp_active) {
                const uint32_t* a_sc = reinterpret_cast<const uint32_t*>(
                    smem + kStages * kStageBytes + cur_sslot * kScaleSlotBytes);
#pragma unroll
                for (int mi = 0; mi < kMi; ++mi) {
                    sa[mi] = a_sc[scale_row + 16 * mi];
                }
                if constexpr (kBlockScaleB && kNi <= 4) {
                    const uint32_t* b_sc = reinterpret_cast<const uint32_t*>(
                        smem + kStages * kStageBytes + cur_sslot * kScaleSlotBytes + kScaleA);
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        const int local_col = wn * kWarpCols + ni * 8 + g;
                        sb[ni] = n0 + local_col < n ? b_sc[local_col] : 0x7f7f7f7fu;
                    }
                }
                compute_k64.template operator()<0, 1>(st0, cur_sslot, sa, sb);
            }
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(smem_addr(&empty_bar[st0]));
            }

            // Odd k64 stage (kByte = 2, 3), reusing `sa` (and `sb` for kNi <= 4) in registers.
            const int st1 = st;
            const uint32_t ph1 = full_phase;
            if (++st == kStages) {
                st = 0;
                full_phase ^= 1u;
            }
            mbar_wait(smem_addr(&full_bar[st1]), ph1);
            if (warp_active) {
                compute_k64.template operator()<2, 3>(st1, cur_sslot, sa, sb);
            }
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(smem_addr(&empty_bar[st1]));
            }
        }

        // Hybrid DP + Stream-K epilogue (producer warp is already prefetching the next tile!):
        if (k_it0 > 0) {
            float4* const dst4 =
                reinterpret_cast<float4*>(tb.partials) + size_t(cta) * (kConsThreads * kAcc);
#pragma unroll
            for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    dst4[(mi * kNi + ni) * kConsThreads + tid] =
                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
            __threadfence();
            asm volatile("bar.sync 1, %0;" ::"n"(kConsThreads) : "memory");
            if (tid == 0) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(&tb.flags[cta]), "r"(1u)
                             : "memory");
            }
            continue;
        }

        if (k_it1 < k_iters) {
            int covered = k_it1;
            int helper = cta + 1;
            while (covered < k_iters) {
                if (tid == 0) {
                    uint32_t v = 0u;
                    do {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                     : "=r"(v)
                                     : "l"(&tb.flags[helper])
                                     : "memory");
                    } while (v == 0u);
                }
                asm volatile("bar.sync 1, %0;" ::"n"(kConsThreads) : "memory");
                const float4* const src4 =
                    reinterpret_cast<const float4*>(tb.partials) +
                    size_t(helper) * (kConsThreads * kAcc);
#pragma unroll
                for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        const float4 v = __ldcg(&src4[(mi * kNi + ni) * kConsThreads + tid]);
                        acc[mi][ni][0] += v.x;
                        acc[mi][ni][1] += v.y;
                        acc[mi][ni][2] += v.z;
                        acc[mi][ni][3] += v.w;
                    }
                }
                asm volatile("bar.sync 1, %0;" ::"n"(kConsThreads) : "memory");
                if (tid == 0) {
                    tb.flags[helper] = 0u;
                }
                const int h_begin = int((sk_iters * helper) / num_ctas);
                const int h_end = int((sk_iters * (helper + 1)) / num_ctas);
                covered += min(h_end, sk_tile_end_iter) - h_begin;
                ++helper;
            }
        }

        if (!warp_active) {
            continue;
        }
        __nv_bfloat16* const epi_w =
            reinterpret_cast<__nv_bfloat16*>(smem + kEpiOffset + warp * kEpiWarpBytes);
        store_bf16_coalesced<kMi, kNi, kWarpRows, kWarpCols, kBlockScaleB, false>(
            p.out, p.w_scale, nullptr, acc, epi_w, m, n, m0, n0, wm, wn, lane);
    }
}
#endif

template <int kV>
struct KTag {
    static constexpr int value = kV;
};

// Unified FP8/MXFP8 tensor-core GEMM:
// - `kSplitK = false, kArgmax = false`: standard batched GEMM (`gemm_fp8_*`, `gemm_mxfp8_*`).
// - `kSplitK = true`: deterministic split-K across `gridDim.y` for narrow batches (`m <= 64`),
//   accumulating splits in fixed `0..split_k-1` order on the last-arriving CTA.
// - `kArgmax = true`: single-product LM head with fused BF16-rounded tile-argmax into
//   `(partial_vals, partial_idxs)` for `argmax_partials`.
template <int kBm, int kBn, int kWarpsM, int kWarpsN, int kStages, bool kBlockScaleB,
          bool kSplitK = false, bool kArgmax = false, typename BatchT = Batch>
__device__ void gemm(const BatchT& b, uint8_t* smem, float* partial_vals = nullptr,
                     int* partial_idxs = nullptr) {
    static_assert(!(kSplitK && kArgmax), "split-K argmax is unused");
    constexpr int kThreads = 32 * kWarpsM * kWarpsN;
    constexpr int kWarpRows = kBm / kWarpsM;
    constexpr int kWarpCols = kBn / kWarpsN;
    constexpr int kMi = kWarpRows / 16;
    constexpr int kNi = kWarpCols / 8;
    constexpr int kAcc = kMi * kNi;
    constexpr int kStageA = kBm * kBk;
    constexpr int kStageB = kBn * kBk;
#if SIPHON_SM89
    constexpr int kStageScales = 0;
#else
    constexpr int kStageScales = kBm * 4;
#endif
    // Stage MXFP8 B scales in shared memory whenever it does not reduce occupancy (128x128,
    // 64x128, 64x32, 32x64 fit their target CTA/SM budget; 64x64 keeps 49,152 B for 2 CTAs/SM
    // and software-pipelines B scales 1 stage ahead in registers).
    constexpr bool kStageBScales = kBlockScaleB && !(kBm == 64 && kBn == 64);
    constexpr int kStageScalesB = kStageBScales ? kBn * 4 : 0;
    constexpr int kStage = kStageA + kStageB + kStageScales + kStageScalesB;
    constexpr int kSmemBytes = kStages * kStage;
    constexpr int kCopyRows = kThreads / 8;
    constexpr int kLoadsA = kBm / kCopyRows;
    constexpr int kLoadsB = kBn / kCopyRows;
    static_assert(kSmemBytes <= 101376, "one block fits in an SM's shared memory");
    static_assert(kBm % (16 * kWarpsM) == 0 && kBn % (16 * kWarpsN) == 0,
                  "whole 16 x 16 warp slices");
    static_assert(kBm % kCopyRows == 0 && kBn % kCopyRows == 0, "threads share copies evenly");
    static_assert(kThreads >= kBm, "one thread per A row for scale copies");
    static_assert(!kStageBScales || kThreads >= kBn, "one thread per B row for scale copies");
    static_assert(!kArgmax || kBm * kWarpsN * (sizeof(float) + sizeof(int)) <= kSmemBytes,
                  "tile argmax partials fit shared memory");

    const int block = int(blockIdx.x);
    int s = 0;
    int tile_begin = 0;
    if constexpr (!kArgmax) {
        while (s + 1 < b.count && block >= b.p[s].tile_end) {
            tile_begin = b.p[s].tile_end;
            ++s;
        }
    }
    const Product& p = b.p[s];
    const int m = b.m, n = p.n, k = b.k;
    const int tiles_m = (m + kBm - 1) / kBm;
    const int tiles_n = (n + kBn - 1) / kBn;
    const int tile = block - tile_begin;
    int m_tile, n_tile;
    if constexpr (kArgmax) {
        m_tile = tile % tiles_m;
        n_tile = tile / tiles_m;
    } else {
        swizzle_tile_2d(tile, tiles_m, tiles_n, m_tile, n_tile);
    }
    const int m0 = m_tile * kBm;
    const int n0 = n_tile * kBn;

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int wn = warp % kWarpsN;
    const int wm = warp / kWarpsN;
    const bool warp_active = m0 + wm * kWarpRows < m && n0 + wn * kWarpCols < n;

    // Copies: each thread kLoadsA chunks of x rows and kLoadsB of W rows per stage (rows
    // tid / 8 + kCopyRows * i, chunk tid % 8), and threads below kBm the 4 scales of x row tid.
    const int chunk = tid % 8;
    const int base_row = tid / 8;
    uint32_t a_dst[kLoadsA];
    uint32_t b_dst[kLoadsB];
    uint32_t a_live = 0;
    uint32_t b_live = 0;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
        const int row = base_row + kCopyRows * i;
        a_dst[i] = offset(row, chunk);
        a_live |= uint32_t(m0 + row < m) << i;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
        const int row = base_row + kCopyRows * i;
        b_dst[i] = offset(row, chunk);
        b_live |= uint32_t(n0 + row < n) << i;
    }
    const int wk = b.w_stride > 0 ? b.w_stride : k;
    const uint8_t* const a_base = p.x + size_t(m0 + base_row) * k + chunk * 16;
    const uint8_t* const b_base = p.w + size_t(n0 + base_row) * wk + chunk * 16;
    const size_t copy_stride_a = size_t(kCopyRows) * k;
    const size_t copy_stride_b = size_t(kCopyRows) * wk;
#if !SIPHON_SM89
    const bool scale_ok = tid < kBm && m0 + tid < m;
    const uint8_t* scale_src = p.x_scale + size_t(scale_ok ? m0 + tid : 0) * (k / 32);
#endif
    const bool b_scale_ok = kStageBScales && tid < kBn && n0 + tid < n;
    const uint8_t* b_scale_src =
        kStageBScales
            ? static_cast<const uint8_t*>(p.w_scale) + size_t(b_scale_ok ? n0 + tid : 0) * (k / 32)
            : nullptr;

    const uint32_t smem0 = smem_addr(smem);
    const bool evict_b = kSplitK || (m <= kBm);
    const uint64_t b_policy = evict_b ? evict_first_policy() : 0ull;
    auto load_b = [&](int stage, int step) {
        const uint32_t base = smem0 + stage * kStage;
        const int k0 = step * kBk;
#pragma unroll
        for (int i = 0; i < kLoadsB; ++i) {
            const bool live = (b_live >> i) & 1;
            const void* src = (live ? b_base + i * copy_stride_b : p.w) + k0;
            if (evict_b) {
                cp_async16_evict(base + kStageA + b_dst[i], src, live, b_policy);
            } else {
                cp_async16(base + kStageA + b_dst[i], src, live);
            }
        }
        if constexpr (kStageBScales) {
            if (tid < kBn) {
                cp_async4(base + kStageA + kStageB + kStageScales + 4 * tid,
                          b_scale_src + step * 4, b_scale_ok);
            }
        }
    };
    auto load_a = [&](int stage, int step) {
        const uint32_t base = smem0 + stage * kStage;
        const int k0 = step * kBk;
#pragma unroll
        for (int i = 0; i < kLoadsA; ++i) {
            const bool live = (a_live >> i) & 1;
            cp_async16(base + a_dst[i], (live ? a_base + i * copy_stride_a : p.x) + k0, live);
        }
#if !SIPHON_SM89
        if (tid < kBm) {
            cp_async4(base + kStageA + kStageB + 4 * tid, scale_src + step * 4, scale_ok);
        }
#endif
    };
    auto load = [&](int stage, int step) {
        load_a(stage, step);
        load_b(stage, step);
    };

    const int a_row = wm * kWarpRows + lane % 16;
    const int b_row = wn * kWarpCols + lane % 8 + lane / 16 * 8;
#if !SIPHON_SM89
    const int scale_row = wm * kWarpRows + lane / 4 + 8 * (lane % 2);
#endif

    const int total_steps = k / kBk;
    const int split_id = kSplitK ? int(blockIdx.y) : 0;
    const int split_k = kSplitK ? int(gridDim.y) : 1;
    const int step_begin = kSplitK ? (total_steps * split_id) / split_k : 0;
    const int step_end = kSplitK ? (total_steps * (split_id + 1)) / split_k : total_steps;
    const int local_steps = step_end - step_begin;

    float acc[kMi][kNi][4] = {};
    if (b.pdl) {
        if (local_steps > 0) {
            load_b(0, step_begin);
        }
        pdl_wait();
        pdl_trigger();
        if (local_steps > 0) {
            load_a(0, step_begin);
        }
        cp_async_commit();
#pragma unroll
        for (int st = 1; st < kStages - 1; ++st) {
            if (st < local_steps) {
                load(st, step_begin + st);
            }
            cp_async_commit();
        }
    } else {
        pdl_trigger();
#pragma unroll
        for (int st = 0; st < kStages - 1; ++st) {
            if (st < local_steps) {
                load(st, step_begin + st);
            }
            cp_async_commit();
        }
    }

    // For unstaged MXFP8 (64x64, keeping 49,920 B for 2 CTAs/SM), software-pipeline `sb`
    // one step ahead in registers so global scale loads overlap completely with the MMAs.
#if SIPHON_SM89
    uint2 sb_pipe2[kNi] = {};
    auto prefetch_sb2 = [&](uint2 (&dst)[kNi], int step) {
        if constexpr (kBlockScaleB && !kStageBScales) {
            const auto* b_scales = static_cast<const uint8_t*>(p.w_scale);
            const size_t scale_stride = size_t(k / 32);
            const int t = lane % 4;
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                const int b_row0 = n0 + wn * kWarpCols + ni * 8 + 2 * t;
                const uint32_t s0 =
                    b_row0 < n ? __ldg(reinterpret_cast<const uint32_t*>(
                                     b_scales + size_t(b_row0) * scale_stride + step * 4))
                               : 0x7f7f7f7fu;
                const uint32_t s1 =
                    b_row0 + 1 < n ? __ldg(reinterpret_cast<const uint32_t*>(
                                         b_scales + size_t(b_row0 + 1) * scale_stride + step * 4))
                                   : 0x7f7f7f7fu;
                dst[ni] = make_uint2(s0, s1);
            }
        }
    };
    if constexpr (kBlockScaleB && !kStageBScales) {
        if (warp_active && local_steps > 0) {
            prefetch_sb2(sb_pipe2, step_begin);
        }
    }
#else
    uint32_t sb_pipe[kNi] = {};
    auto prefetch_sb = [&](uint32_t (&dst)[kNi], int step) {
        if constexpr (kBlockScaleB && !kStageBScales) {
            const auto* b_scales = static_cast<const uint8_t*>(p.w_scale);
            const size_t scale_stride = size_t(k / 32);
            const int g = lane / 4;
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                const int b_scale_row = n0 + wn * kWarpCols + ni * 8 + g;
                dst[ni] = b_scale_row < n
                              ? __ldg(reinterpret_cast<const uint32_t*>(
                                    b_scales + size_t(b_scale_row) * scale_stride + step * 4))
                              : 0x7f7f7f7fu;
            }
        }
    };
    if constexpr (kBlockScaleB && !kStageBScales) {
        if (warp_active && local_steps > 0) {
            prefetch_sb(sb_pipe, step_begin);
        }
    }
#endif

    auto compute_stage = [&](int stage, int ls) {
        const uint32_t base = smem0 + stage * kStage;
        uint32_t sa[kMi] = {};
#if !SIPHON_SM89
        const uint32_t* scales =
            reinterpret_cast<const uint32_t*>(smem + stage * kStage + kStageA + kStageB);
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
            sa[mi] = scales[scale_row + 16 * mi];
        }
        uint32_t sb[kNi] = {};
        if constexpr (kStageBScales) {
            const uint32_t* b_scales_s = reinterpret_cast<const uint32_t*>(
                smem + stage * kStage + kStageA + kStageB + kStageScales);
            const int g = lane / 4;
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                const int local_col = wn * kWarpCols + ni * 8 + g;
                sb[ni] = n0 + local_col < n ? b_scales_s[local_col] : 0x7f7f7f7fu;
            }
        } else if constexpr (kBlockScaleB) {
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                sb[ni] = sb_pipe[ni];
            }
            if (ls + 1 < local_steps) {
                prefetch_sb(sb_pipe, step_begin + ls + 1);
            }
        }
#else
        uint2 sb2[kNi] = {};
        if constexpr (kStageBScales) {
            const uint32_t* b_scales_s = reinterpret_cast<const uint32_t*>(
                smem + stage * kStage + kStageA + kStageB + kStageScales);
            const int t = lane % 4;
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                const int local_col = wn * kWarpCols + ni * 8 + 2 * t;
                const uint2 pair = *reinterpret_cast<const uint2*>(b_scales_s + local_col);
                sb2[ni] = make_uint2(n0 + local_col < n ? pair.x : 0x7f7f7f7fu,
                                     n0 + local_col + 1 < n ? pair.y : 0x7f7f7f7fu);
            }
        } else if constexpr (kBlockScaleB) {
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                sb2[ni] = sb_pipe2[ni];
            }
            if (ls + 1 < local_steps) {
                prefetch_sb2(sb_pipe2, step_begin + ls + 1);
            }
        } else {
            (void)ls;
        }
#endif
        // Double-buffer A and B fragments across the four k32 slices so ldmatrix latency
        // hides behind the FP8 MMAs of the previous slice.
        auto load_bf = [&](uint32_t (&bf)[kNi][2], int kk_idx) {
#pragma unroll
            for (int nj = 0; nj < kNi; nj += 2) {
                uint32_t r[4];
                ldmatrix_x4(r, base + kStageA + offset(b_row + nj * 8, 2 * kk_idx + lane / 8 % 2));
                bf[nj][0] = r[0];
                bf[nj][1] = r[1];
                bf[nj + 1][0] = r[2];
                bf[nj + 1][1] = r[3];
            }
        };
        auto load_af = [&](uint32_t (&af)[kMi][4], int kk_idx) {
#pragma unroll
            for (int mi = 0; mi < kMi; ++mi) {
                ldmatrix_x4(af[mi], base + offset(a_row + mi * 16, 2 * kk_idx + lane / 16));
            }
        };
        uint32_t bf[2][kNi][2];
        uint32_t af[2][kMi][4];
#if SIPHON_SM89
        uint32_t hacc[kMi][kNi][2];
#endif
        load_bf(bf[0], 0);
        load_af(af[0], 0);
        auto run_k = [&](auto tag) {
            constexpr int kK = decltype(tag)::value;
            constexpr int cur = kK & 1;
            constexpr int nxt = cur ^ 1;
            if constexpr (kK + 1 < 4) {
                load_bf(bf[nxt], kK + 1);
                load_af(af[nxt], kK + 1);
            }
#if SIPHON_SM89
            if constexpr (kBlockScaleB) {
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    const float s0 = e8m0_to_float((sb2[ni].x >> (8 * kK)) & 0xffu);
                    const float s1 = e8m0_to_float((sb2[ni].y >> (8 * kK)) & 0xffu);
#pragma unroll
                    for (int mi = 0; mi < kMi; ++mi) {
                        uint32_t h0, h1;
                        mma_fp8_f16_init(h0, h1, af[cur][mi], bf[cur][ni][0], bf[cur][ni][1]);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                        acc[mi][ni][0] = fmaf(f0.x, s0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(f0.y, s1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(f1.x, s0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(f1.y, s1, acc[mi][ni][3]);
                    }
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        if constexpr (kK == 0) {
                            mma_fp8_f16_init(hacc[mi][ni][0], hacc[mi][ni][1], af[cur][mi],
                                             bf[cur][ni][0], bf[cur][ni][1]);
                        } else {
                            mma_fp8_f16_acc(hacc[mi][ni][0], hacc[mi][ni][1], af[cur][mi],
                                            bf[cur][ni][0], bf[cur][ni][1]);
                        }
                        if constexpr (kK == 3) {
                            const float2 f0 =
                                __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][0]));
                            const float2 f1 =
                                __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][1]));
                            acc[mi][ni][0] += f0.x;
                            acc[mi][ni][1] += f0.y;
                            acc[mi][ni][2] += f1.x;
                            acc[mi][ni][3] += f1.y;
                        }
                    }
                }
            }
#else
            {
#pragma unroll
                for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        mma<kK, kBlockScaleB>(acc[mi][ni], af[cur][mi], bf[cur][ni][0],
                                              bf[cur][ni][1], sa[mi],
                                              kBlockScaleB ? sb[ni] : 0x7f7f7f7fu);
                    }
                }
            }
#endif
        };
        run_k(KTag<0>{});
        run_k(KTag<1>{});
        run_k(KTag<2>{});
        run_k(KTag<3>{});
    };

    for (int ls0 = 0; ls0 < local_steps; ls0 += kStages) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            const int ls = ls0 + st;
            if (ls < local_steps) {
                cp_async_wait<kStages - 2>();
                __syncthreads();
                const int next = ls + kStages - 1;
                if (next < local_steps) {
                    load((st + kStages - 1) % kStages, step_begin + next);
                }
                cp_async_commit();
                if (warp_active) {
                    compute_stage(st, ls);
                }
            }
        }
    }

    const int g = lane / 4, t = lane % 4;
    if constexpr (kArgmax) {
        // Drain all async copies before reusing shared memory for the warp tile merge.
        cp_async_wait<0>();
        __syncthreads();

        float* sh_vals = reinterpret_cast<float*>(smem);
        int* sh_idxs = reinterpret_cast<int*>(smem + kBm * kWarpsN * sizeof(float));
        const auto* scales = static_cast<const float*>(p.w_scale);
        float s0[kNi], s1[kNi];
#pragma unroll
        for (int ni = 0; ni < kNi; ++ni) {
            const int col = n0 + wn * kWarpCols + ni * 8 + 2 * t;
            s0[ni] = col < n ? scales[col] : 0.f;
            s1[ni] = col + 1 < n ? scales[col + 1] : 0.f;
        }
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int local_row = wm * kWarpRows + mi * 16 + g + 8 * h;
                const int row = m0 + local_row;
                float best_v = -INFINITY;
                int best_i = INT_MAX;
                if (row < m) {
#if SIPHON_SM89
                    const float rscale = reinterpret_cast<const float*>(p.x_scale)[row];
#endif
#pragma unroll
                    for (int ni = 0; ni < kNi; ++ni) {
                        const int col = n0 + wn * kWarpCols + ni * 8 + 2 * t;
                        if (col < n) {
#if SIPHON_SM89
                            const float v0 = __bfloat162float(
                                __float2bfloat16_rn((acc[mi][ni][2 * h] * rscale) * s0[ni]));
#else
                            const float v0 =
                                __bfloat162float(__float2bfloat16_rn(acc[mi][ni][2 * h] * s0[ni]));
#endif
                            if (argmax_better(v0, col, best_v, best_i)) {
                                best_v = v0;
                                best_i = col;
                            }
                            if (col + 1 < n) {
#if SIPHON_SM89
                                const float v1 = __bfloat162float(__float2bfloat16_rn(
                                    (acc[mi][ni][2 * h + 1] * rscale) * s1[ni]));
#else
                                const float v1 = __bfloat162float(
                                    __float2bfloat16_rn(acc[mi][ni][2 * h + 1] * s1[ni]));
#endif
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
        return;
    }

    auto store_bf16 = [&](const float (&res)[kMi][kNi][4]) {
        // Reuse dynamic SMEM (after draining async copies) for bank-conflict-free coalesced
        // 128-bit `uint4` epilogue stores (eliminates 50% sector waste & L2 RMW misses).
        constexpr int kEpiWarpBytes = 8 * kWarpCols * 2;
        static_assert(kWarpsM * kWarpsN * kEpiWarpBytes <= kSmemBytes,
                      "reused SMEM holds coalesced epilogue staging");
        __nv_bfloat16* const epi_w =
            reinterpret_cast<__nv_bfloat16*>(smem + warp * kEpiWarpBytes);
#if SIPHON_SM89
        const auto* x_scale_f32 = reinterpret_cast<const float*>(p.x_scale);
        store_bf16_coalesced<kMi, kNi, kWarpRows, kWarpCols, kBlockScaleB, true>(
            p.out, p.w_scale, x_scale_f32, res, epi_w, m, n, m0, n0, wm, wn, lane);
#else
        store_bf16_coalesced<kMi, kNi, kWarpRows, kWarpCols, kBlockScaleB, false>(
            p.out, p.w_scale, nullptr, res, epi_w, m, n, m0, n0, wm, wn, lane);
#endif
    };

    if constexpr (!kSplitK) {
        cp_async_wait<0>();
        __syncthreads();
        if (!warp_active) {
            return;
        }
        store_bf16(acc);
    } else {
        auto* partials4 = reinterpret_cast<float4*>(b.partials);
        const size_t my_slot = size_t(block) * split_k + split_id;
        float4* my_dst = partials4 + my_slot * (kThreads * kAcc);
        if (warp_active) {
#pragma unroll
            for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    my_dst[(mi * kNi + ni) * kThreads + tid] = make_float4(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        cp_async_wait<0>();
        __threadfence();
        __syncthreads();
        __shared__ int sm_last;
        if (tid == 0) {
            const uint32_t done = atomicAdd(&b.counters[block], 1u);
            sm_last = (done == uint32_t(split_k - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm_last) {
            return;
        }
        if (tid == 0) {
            b.counters[block] = 0u;
        }
        if (!warp_active) {
            return;
        }

        float sum[kMi][kNi][4] = {};
        for (int sid = 0; sid < split_k; ++sid) {
            const float4* sp = partials4 + (size_t(block) * split_k + sid) * (kThreads * kAcc);
#pragma unroll
            for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kNi; ++ni) {
                    float4 v;
                    if (sid == split_id) {
                        v = make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]);
                    } else {
                        const float4* src = sp + (mi * kNi + ni) * kThreads + tid;
                        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                     : "l"(src));
                    }
                    sum[mi][ni][0] += v.x;
                    sum[mi][ni][1] += v.y;
                    sum[mi][ni][2] += v.z;
                    sum[mi][ni][3] += v.w;
                }
            }
        }
        store_bf16(sum);
    }
}

#if SIPHON_SM89
// Ada sm_89 4-stage k64 wide-tile FP8 GEMM (`128x256`, 4x4 = 16 warps = 512 threads, 98,304 B SMEM):
// - +33% arithmetic intensity vs 128x128 (25% less DRAM/L2 traffic) and 3-stage in-flight cp.async!
// - Exact integer wave counts on 128 SMs for N = 2048..8192 + full 128B coalesced epilogue stores.
template <int kBm, int kBn, int kWarpsM, int kWarpsN, int kStages>
__device__ void gemm_k64_sm89(const Batch& b, uint8_t* smem) {
    constexpr int kBk64 = 64;
    constexpr int kThreads = 32 * kWarpsM * kWarpsN;
    constexpr int kWarpRows = kBm / kWarpsM;
    constexpr int kWarpCols = kBn / kWarpsN;
    constexpr int kMi = kWarpRows / 16;
    constexpr int kNi = kWarpCols / 8;
    constexpr int kStageA = kBm * kBk64;
    constexpr int kStageB = kBn * kBk64;
    constexpr int kStage = kStageA + kStageB;
    constexpr int kSmemBytes = kStages * kStage;
    constexpr int kCopyRows = kThreads / 4;
    constexpr int kLoadsA = kBm / kCopyRows;
    constexpr int kLoadsB = kBn / kCopyRows;
    static_assert(kSmemBytes <= 101376, "sm89 k64 wide tile fits in 100 KiB SMEM");
    static_assert(kBm % kCopyRows == 0 && kBn % kCopyRows == 0, "even cp.async row distribution");

    const int block = int(blockIdx.x);
    int s = 0;
    int tile_begin = 0;
    while (s + 1 < b.count && block >= b.p[s].tile_end) {
        tile_begin = b.p[s].tile_end;
        ++s;
    }
    const Product& p = b.p[s];
    const int m = b.m, n = p.n, k = b.k;
    const int tiles_m = (m + kBm - 1) / kBm;
    const int tiles_n = (n + kBn - 1) / kBn;
    int m_tile, n_tile;
    swizzle_tile_2d(block - tile_begin, tiles_m, tiles_n, m_tile, n_tile);
    const int m0 = m_tile * kBm;
    const int n0 = n_tile * kBn;

    // Park CTA-uniform epilogue metadata in SMEM so the K-loop never keeps m0/n0/s/out pointers
    // live across the 64-register accumulator array -> guaranteed 0 stack spills on sm_89.
    __shared__ int sm_epi_meta[3];
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        sm_epi_meta[0] = s;
        sm_epi_meta[1] = m0;
        sm_epi_meta[2] = n0;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wn = warp % kWarpsN;
    const int wm = warp / kWarpsN;
    const bool warp_active = m0 + wm * kWarpRows < m && n0 + wn * kWarpCols < n;

    const int chunk = tid & 3;
    const int base_row = tid >> 2;
    const uint32_t live_mask = uint32_t((m0 + base_row) < m) |
                               (uint32_t((n0 + base_row) < n) << 1) |
                               (uint32_t((n0 + base_row + 128) < n) << 2);
    const int wk = b.w_stride > 0 ? b.w_stride : k;
    const uint8_t* const a_src0 =
        (live_mask & 1u) ? (p.x + size_t(m0 + base_row) * k + chunk * 16) : p.x;
    const uint8_t* const b_src0 =
        (live_mask & 2u) ? (p.w + size_t(n0 + base_row) * wk + chunk * 16) : p.w;
    const uint8_t* const b_src1 =
        (live_mask & 4u) ? (p.w + size_t(n0 + base_row + 128) * wk + chunk * 16) : p.w;
    const uint32_t smem0 = smem_addr(smem);

    auto load = [&](int stage, int step) {
        const uint32_t base = smem0 + stage * kStage;
        const int k0 = step * kBk64;
        cp_async16(base + offset64(base_row, chunk), a_src0 + k0, (live_mask & 1u) != 0u);
        cp_async16(base + kStageA + offset64(base_row, chunk), b_src0 + k0, (live_mask & 2u) != 0u);
        cp_async16(base + kStageA + offset64(base_row + 128, chunk), b_src1 + k0,
                   (live_mask & 4u) != 0u);
    };

    const int local_steps = k / kBk64;
    float acc[kMi][kNi][4] = {};
    pdl_trigger();
#pragma unroll
    for (int st = 0; st < kStages - 1; ++st) {
        if (st < local_steps) {
            load(st, st);
        }
        cp_async_commit();
    }

    const int a_row = wm * kWarpRows + (lane & 15);
    const int b_row = wn * kWarpCols + (lane & 7) + ((lane >> 4) * 8);
    auto compute_stage = [&](int stage) {
        const uint32_t base = smem0 + stage * kStage;
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
            uint32_t af0[4], af1[4];
            ldmatrix_x4(af0, base + offset64(a_row + mi * 16, lane >> 4));
            ldmatrix_x4(af1, base + offset64(a_row + mi * 16, 2 + (lane >> 4)));
#pragma unroll
            for (int nj = 0; nj < kNi; nj += 2) {
                uint32_t b[4];
                uint32_t h00, h01, h10, h11;
                ldmatrix_x4(b, base + kStageA + offset64(b_row + nj * 8, (lane >> 3) & 1));
                mma_fp8_f16_init(h00, h01, af0, b[0], b[1]);
                mma_fp8_f16_init(h10, h11, af0, b[2], b[3]);
                ldmatrix_x4(b, base + kStageA + offset64(b_row + nj * 8, 2 + ((lane >> 3) & 1)));
                mma_fp8_f16_acc(h00, h01, af1, b[0], b[1]);
                mma_fp8_f16_acc(h10, h11, af1, b[2], b[3]);
                const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h00));
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h10));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h11));
                acc[mi][nj][0] += f00.x;
                acc[mi][nj][1] += f00.y;
                acc[mi][nj][2] += f01.x;
                acc[mi][nj][3] += f01.y;
                acc[mi][nj + 1][0] += f10.x;
                acc[mi][nj + 1][1] += f10.y;
                acc[mi][nj + 1][2] += f11.x;
                acc[mi][nj + 1][3] += f11.y;
            }
        }
    };

    for (int ls0 = 0; ls0 < local_steps; ls0 += kStages) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            const int ls = ls0 + st;
            if (ls < local_steps) {
                cp_async_wait<kStages - 2>();
                __syncthreads();
                const int next = ls + kStages - 1;
                if (next < local_steps) {
                    load((st + kStages - 1) & (kStages - 1), next);
                }
                cp_async_commit();
                if (warp_active) {
                    compute_stage(st);
                }
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();
    if (!warp_active) {
        return;
    }
    const int epi_s = sm_epi_meta[0];
    const int epi_m0 = sm_epi_meta[1];
    const int epi_n0 = sm_epi_meta[2];
    const Product& ep = b.p[epi_s];
    constexpr int kEpiWarpBytes = 8 * kWarpCols * 2;
    static_assert(kWarpsM * kWarpsN * kEpiWarpBytes <= kSmemBytes,
                  "reused SMEM holds coalesced epilogue staging");
    __nv_bfloat16* const epi_w = reinterpret_cast<__nv_bfloat16*>(smem + warp * kEpiWarpBytes);
    const auto* x_scale_f32 = reinterpret_cast<const float*>(ep.x_scale);
    store_bf16_coalesced<kMi, kNi, kWarpRows, kWarpCols, false, true>(
        ep.out, ep.w_scale, x_scale_f32, acc, epi_w, b.m, ep.n, epi_m0, epi_n0, wm, wn, lane);
}
#endif

}  // namespace gemm8

// The FP8 GEMM entry points (per-row F32 weight scales). Grid: one block per tile of every
// product; k must be a multiple of 128.
// - gemm_fp8_128x128: 99,840 bytes dynamic shared memory, 1 CTA/SM, for large prefill batches.
// - gemm_fp8_64x64:   49,920 bytes dynamic shared memory, 2 CTAs/SM, for medium/narrow batches.
// - gemm_fp8_32x64:   37,248 bytes dynamic shared memory, 2 CTAs/SM, for m <= 32 (4 active warps).
#if SIPHON_SM89
// On sm_89 Ada, 4x4 warps (512 threads, ~96 regs, 98,304 B SMEM) doubles warp occupancy from
// 8 -> 16 warps/SM (4 warps/SMSP) while keeping 2 cp.async loads/thread per matrix.
extern "C" __global__ void __launch_bounds__(512, 1)
    gemm_fp8_128x128(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<128, 128, 4, 4, 3, false>(batch, gemm8_smem);
}

// Ada sm_89 deterministic split-K 128x128 FP8 GEMM for tall-K narrow-N projections (e.g.
// `hc.down` M=2048, K=8192, N=256: 32 tiles * split_k=4 = 128 CTAs, halving L2 traffic vs 64x64).
extern "C" __global__ void __launch_bounds__(512, 1)
    gemm_fp8_128x128_splitk(const __grid_constant__ gemm8::SplitKBatch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<128, 128, 4, 4, 3, false, true>(batch, gemm8_smem);
}

// Ada sm_89 wide-N 4-stage k64 FP8 GEMM (128x256, 512 threads, 98,304 B SMEM, 1 CTA/SM).
// Dispatched only on compute capability >= 8.9 (native Ada FP8 MMA); Ampere sm_86 uses
// `gemm_fp8_128x128` to avoid emulated-FP8 register pressure.
extern "C" __global__ void __launch_bounds__(512, 1)
    gemm_fp8_128x256(const __grid_constant__ gemm8::Batch batch) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm_k64_sm89<128, 256, 4, 4, 4>(batch, gemm8_smem);
#else
    (void)batch;
#endif
}
#else
extern "C" __global__ void __launch_bounds__(256, 1)
    gemm_fp8_128x128(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<128, 128, 2, 4, 3, false>(batch, gemm8_smem);
}
#endif

extern "C" __global__ void __launch_bounds__(256, 1)
    gemm_fp8_64x128(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 128, 2, 4, 3, false>(batch, gemm8_smem);
}

#if SIPHON_SM89
// On sm_89 Ada, 4x4 warps (512 threads, ~48 regs, 49,152 B SMEM, 2 CTAs/SM) quadruples warp
// occupancy on 128-tile shapes like `hc.down` (`M=2048, N=256`): 16 warps/SM instead of 4!
extern "C" __global__ void __launch_bounds__(512, 2)
    gemm_fp8_64x64(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 64, 4, 4, 3, false>(batch, gemm8_smem);
}
#else
extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_fp8_64x64(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 64, 2, 2, 3, false>(batch, gemm8_smem);
}
#endif

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_fp8_64x32(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 32, 2, 2, 3, false>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_fp8_64x32_splitk(const __grid_constant__ gemm8::SplitKBatch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 32, 2, 2, 3, false, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_fp8_32x64(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<32, 64, 1, 4, 3, false>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_fp8_32x64_splitk(const __grid_constant__ gemm8::SplitKBatch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<32, 64, 1, 4, 3, false, true>(batch, gemm8_smem);
}

// Fused FP8 GEMM + tile-argmax entry point for the LM head (m > 32). Grid: ceil(m / 128) *
// ceil(vocab / 128) blocks; dynamic shared memory 99,840 bytes (3 stages of 128 x 128).
extern "C" __global__ void __launch_bounds__(256, 1)
    gemm_fp8_128x128_argmax(const uint8_t* weight, const float* scales, const uint8_t* x,
                            const uint8_t* x_scale, float* partial_vals, int* partial_idxs,
                            int m, int vocab, int k) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::Batch batch{};
    batch.p[0] = {weight, scales, x, x_scale, nullptr, vocab, 0};
    batch.count = 1;
    batch.m = m;
    batch.k = k;
    batch.pdl = 0;
    batch.w_stride = 0;
    gemm8::gemm<128, 128, 2, 4, 3, false, false, true>(batch, gemm8_smem, partial_vals,
                                                       partial_idxs);
}

// MXFP8 block-scaled GEMM entry points (per-32 UE8M0 weight scales, e.g. W_o).
// 128x128 (101,376 B), 64x128 (76,032 B), and 32x64[_splitk] (38,016 B) stage B scales
// asynchronously in shared memory; 64x64 keeps 49,920 B (2 CTAs/SM) and software-pipelines
// B scales one stage ahead in registers.
extern "C" __global__ void __launch_bounds__(256, 1)
    gemm_mxfp8_128x128(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<128, 128, 2, 4, 3, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(256, 1)
    gemm_mxfp8_64x128(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 128, 2, 4, 3, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_mxfp8_64x64(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 64, 2, 2, 3, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_mxfp8_64x32(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 32, 2, 2, 3, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_mxfp8_64x32_splitk(const __grid_constant__ gemm8::SplitKBatch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<64, 32, 2, 2, 3, true, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_mxfp8_32x64(const __grid_constant__ gemm8::Batch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<32, 64, 1, 4, 3, true>(batch, gemm8_smem);
}

extern "C" __global__ void __launch_bounds__(128, 2)
    gemm_mxfp8_32x64_splitk(const __grid_constant__ gemm8::SplitKBatch batch) {
    extern __shared__ __align__(16) uint8_t gemm8_smem[];
    gemm8::gemm<32, 64, 1, 4, 3, true, true>(batch, gemm8_smem);
}

#if !SIPHON_SM89
// Blackwell sm_120a Persistent Hybrid DP + Stream-K TMA warp-specialized FP8/MXFP8 GEMMs:
// - 128x128: 16 consumer warps (4x4) + 1 TMA producer warp = 544 threads, 5 stages of k64
//   + 128B mbarriers + 8,192B coalesced epilogue (92,288B FP8 / 94,336B MXFP8).
// - 128x192: 16 consumer warps (4x4, kWarpCols=48 -> kNi=6, 96 regs, 0 spills, 4 warps/SMSP)
//   + 1 TMA producer warp = 544 threads, 4 stages of k64 + 128B mbarriers + 12,288B coalesced
//   epilogue (96,384B FP8 / 99,456B MXFP8).
extern "C" __global__ void __launch_bounds__(544, 1)
    gemm_fp8_tma_128x128(const __grid_constant__ gemm8::TmaBatch batch) {
    extern __shared__ __align__(128) uint8_t tma_smem[];
    gemm8::gemm_tma_ws<128, 128, 4, 4, 5, false>(batch, tma_smem);
}

extern "C" __global__ void __launch_bounds__(544, 1)
    gemm_mxfp8_tma_128x128(const __grid_constant__ gemm8::TmaBatch batch) {
    extern __shared__ __align__(128) uint8_t tma_smem[];
    gemm8::gemm_tma_ws<128, 128, 4, 4, 5, true>(batch, tma_smem);
}

extern "C" __global__ void __launch_bounds__(544, 1)
    gemm_fp8_tma_128x192(const __grid_constant__ gemm8::TmaBatch batch) {
    extern __shared__ __align__(128) uint8_t tma_smem[];
    gemm8::gemm_tma_ws<128, 192, 4, 4, 4, false>(batch, tma_smem);
}

extern "C" __global__ void __launch_bounds__(544, 1)
    gemm_mxfp8_tma_128x192(const __grid_constant__ gemm8::TmaBatch batch) {
    extern __shared__ __align__(128) uint8_t tma_smem[];
    gemm8::gemm_tma_ws<128, 192, 4, 4, 4, true>(batch, tma_smem);
}
#endif

// Quantizes `rows` BF16 rows of k values (`x`) to MXFP8: E4M3 `values` [rows, k] and UE8M0
// `scales` [rows, k / 32]. One warp per row, 8 rows per block of 256 threads; k must be a
// multiple of 32. Used for MXFP8 weights (W_o) on all targets and dense inputs on sm_120a.
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_mxfp8_dense(const __nv_bfloat16* __restrict__ x, int rows, int k,
                              uint8_t* __restrict__ values, uint8_t* __restrict__ scales) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows) {
        quantize_row_mxfp8<false>(x + size_t(row) * k, k, values + size_t(row) * k,
                                  scales + size_t(row) * (k / 32));
    }
}

#if !SIPHON_SM89
// Batched PDL-aware MXFP8 activation quantizer: quantizes `batch.count` distinct `[rows, k]`
// BF16 inputs in one launch (`gridDim = (ceil(rows/8), count, 1)`), waiting on PDL before
// reading `x` and triggering PDL early so the follow-on FP8/MXFP8 GEMM can preload weights.
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_mxfp8_dense_batch(const __grid_constant__ gemm8::QuantBatch batch) {
    pdl_trigger();
    if (batch.pdl) {
        pdl_wait();
    }
    const int idx = int(blockIdx.y);
    const int row = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    if (idx < batch.count && row < batch.rows) {
        const gemm8::QuantItem& it = batch.item[idx];
        quantize_row_mxfp8<false>(it.x + size_t(row) * batch.k, batch.k,
                                  it.values + size_t(row) * batch.k,
                                  it.scales + size_t(row) * (batch.k / 32));
    }
}

// One-row-per-CTA batched MXFP8 activation quantizer for narrow batches (`rows <= 128`):
// `gridDim = (rows, count, 1)`, 128 threads/CTA (each thread quantizes 32 elements, so
// k <= 4096 finishes in a single parallel pass across all SMs).
extern "C" __global__ void __launch_bounds__(128)
    quantize_rows_mxfp8_dense_batch_row(const __grid_constant__ gemm8::QuantBatch batch) {
    pdl_trigger();
    if (batch.pdl) {
        pdl_wait();
    }
    const int idx = int(blockIdx.y);
    const int row = int(blockIdx.x);
    if (idx < batch.count && row < batch.rows) {
        const gemm8::QuantItem& it = batch.item[idx];
        const __nv_bfloat16* src = it.x + size_t(row) * batch.k;
        uint8_t* dst_v = it.values + size_t(row) * batch.k;
        uint8_t* dst_s = it.scales + size_t(row) * (batch.k / 32);
        const int blocks = batch.k / 32;
        for (int b = int(threadIdx.x); b < blocks; b += 128) {
            quantize_block_mxfp8<false>(src, b, dst_v, dst_s);
        }
    }
}

#else
// Quantizes one BF16 row of k values (`x[row]`) to per-row E4M3 `values[row]` and one F32
// scale in `scales[row]` (fits in `k / 32 >= 4` bytes per row for k >= 128).
// Used by sm_89's native Ada FP8 dense GEMM (`gemm_fp8_*`).
static __device__ __forceinline__ void quantize_row_fp8_dense(const __nv_bfloat16* __restrict__ x,
                                                              int row, int k,
                                                              uint8_t* __restrict__ values,
                                                              uint8_t* __restrict__ scales) {
    const int lane = threadIdx.x % 32;
    const auto* src = reinterpret_cast<const uint4*>(x + size_t(row) * k);
    auto* dst = reinterpret_cast<uint2*>(values + size_t(row) * k);
    const int vecs = k / 8;
    const auto pack4 = [](uint32_t p0, uint32_t p1, float inv) -> uint32_t {
        const float2 f0 = make_float2(lo(p0) * inv, hi(p0) * inv);
        const float2 f1 = make_float2(lo(p1) * inv, hi(p1) * inv);
        const uint32_t lo2 = uint32_t(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
        const uint32_t hi2 = uint32_t(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
        return lo2 | (hi2 << 16);
    };
    // Single-pass register-cached path for k <= 3072 (<= 12 uint4s per lane).
    if (vecs <= 384) {
        uint4 buf[12];
        float amax = 0.f;
#pragma unroll
        for (int it = 0; it < 12; ++it) {
            const int i = lane + 32 * it;
            if (i < vecs) {
                const uint4 v = src[i];
                buf[it] = v;
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    amax = fmaxf(amax, fabsf(lo(words[w])));
                    amax = fmaxf(amax, fabsf(hi(words[w])));
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset >= 1; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        const float s = amax / gemm8::kSm89DenseMax;
        const float inv = amax > 0.f ? __fdiv_rn(gemm8::kSm89DenseMax, amax) : 0.f;
        if (lane == 0) {
            reinterpret_cast<float*>(scales)[row] = s;
        }
#pragma unroll
        for (int it = 0; it < 12; ++it) {
            const int i = lane + 32 * it;
            if (i < vecs) {
                const uint4 v = buf[it];
                dst[i] = make_uint2(pack4(v.x, v.y, inv), pack4(v.z, v.w, inv));
            }
        }
        return;
    }
    float amax = 0.f;
    for (int i = lane; i < vecs; i += 32) {
        const uint4 v = src[i];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            amax = fmaxf(amax, fabsf(lo(words[w])));
            amax = fmaxf(amax, fabsf(hi(words[w])));
        }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float s = amax / gemm8::kSm89DenseMax;
    const float inv = amax > 0.f ? __fdiv_rn(gemm8::kSm89DenseMax, amax) : 0.f;
    if (lane == 0) {
        reinterpret_cast<float*>(scales)[row] = s;
    }
    for (int i = lane; i < vecs; i += 32) {
        const uint4 v = src[i];
        dst[i] = make_uint2(pack4(v.x, v.y, inv), pack4(v.z, v.w, inv));
    }
}

// Quantizes `rows` BF16 rows of k values (`x`) to per-row E4M3 `values` [rows, k] and one
// F32 scale per row in `scales` [rows] (fits in `k / 32 >= 4` bytes per row for k >= 128).
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_fp8_dense(const __nv_bfloat16* __restrict__ x, int rows, int k,
                            uint8_t* __restrict__ values, uint8_t* __restrict__ scales) {
    const int row = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
    if (row < rows) {
        quantize_row_fp8_dense(x, row, k, values, scales);
    }
}

// Batched per-row FP8 activation quantizer for sm_89: quantizes `batch.count` distinct
// `[rows, k]` BF16 inputs in one launch (`gridDim = (ceil(rows / warps), count, 1)`).
extern "C" __global__ void __launch_bounds__(256)
    quantize_rows_fp8_dense_batch(const __grid_constant__ gemm8::QuantBatch batch) {
    pdl_trigger();
    if (batch.pdl) {
        pdl_wait();
    }
    const int idx = int(blockIdx.y);
    const int row = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
    if (idx < batch.count && row < batch.rows) {
        const gemm8::QuantItem& it = batch.item[idx];
        quantize_row_fp8_dense(it.x, row, batch.k, it.values, it.scales);
    }
}
#endif
