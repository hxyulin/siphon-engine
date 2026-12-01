// MoE expert routing and depth attention.
//
// Each kernel repeats the floating-point operations of the MLX Metal kernel it
// replaces, in the same order, so that results round the same way: MLX's GEMV
// (mlx/backend/metal/kernels/gemv.h), `expert_routing` in
// mlx_lm/kernels/expert_routing.py and `depth_attention` in
// mlx_lm/models/inkling2/kernels.py. Probes of those kernels on the M5 Max
// that made the reference fixtures showed:
//   - Metal contracts `a += b * c` into a fused multiply-add.
//   - simd_sum is an xor butterfly over lane offsets 1, 2, 4, 8, 16.
//   - Float division is correctly rounded.
//   - exp and precise::exp are built on the hardware exp2, which is not
//     correctly rounded; see apple_exp2 below.

#include <cuda_bf16.h>
#include <cstdint>

#include "cluster_sm89.cuh"
#include "pdl.cuh"
#include "quant_epilogue.cuh"

namespace {

constexpr int kHidden = 2304;
constexpr int kExperts = 128;
constexpr int kTopK = 8;
// MLX's _ROUTER_SCORE_EPS, rounded to F32 as MLX passes it.
constexpr float kScoreEps = 1e-20f;

// simd_sum on Apple GPUs: every lane ends with the same xor-butterfly sum.
__device__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

#if SIPHON_FAST_MATH
__device__ __forceinline__ float apple_exp2(float x) { return exp2f(x); }
__device__ __forceinline__ float apple_fast_exp(float x) { return __expf(x); }
__device__ __forceinline__ float apple_precise_exp(float x) { return __expf(x); }
#else
// The Apple GPU exp2, as measured on 17.8 million inputs with normal results.
// The hardware floors x to 23 fraction bits, x = n + j / 2^23, and returns
// 2^n * T[j]; inputs in (-2^-23, 0) return 1. T[j] equals the correctly
// rounded exp2(j / 2^23) for 64% of the 2^23 entries and is one ulp above it
// for the rest. That table is not available here, so the correctly rounded
// value stands in for it and results can be one ulp low. Results outside the
// normal range were not measured and fall back to exp2f.
__device__ float apple_exp2(float x) {
    if (!(fabsf(x) < 126.f)) {
        return exp2f(x);
    }
    if (x < 0.f && x > -0x1p-23f) {
        return 1.f;
    }
    const auto fixed = static_cast<int64_t>(floor(static_cast<double>(x) * 0x1p23));
    const int n = static_cast<int>(fixed >> 23);
    const int j = static_cast<int>(fixed & ((1 << 23) - 1));
    const auto t = static_cast<float>(exp2(static_cast<double>(j) * 0x1p-23));
    return ldexpf(t, n);
}

// metal::exp in MLX's fast-math build: exp2 of the F32 product x * log2(e).
__device__ float apple_fast_exp(float x) {
    return apple_exp2(__fmul_rn(x, 1.4426950408889634f));
}

// metal::precise::exp: exp2 of the rounded product, corrected by the
// product's rounding error. Matched Metal on the same 17.8 million inputs,
// given exact exp2 results.
__device__ float apple_precise_exp(float x) {
    const float log2e = 1.44269502162933349609375f;
    const float log2e_lo = 1.925963033500011079013347625732421875e-8f;
    const float ln2 = 0.693147180559945309f;
    const float hi = __fmul_rn(x, log2e);
    const float lo = fmaf(x, log2e_lo, fmaf(x, log2e, -hi));
    const float e = apple_exp2(hi);
    return fmaf(e, __fmul_rn(lo, ln2), e);
}
#endif

}  // namespace

// Threads per router logit: MLX's GEMV for a 128 x 2304 matrix runs 8
// simdgroups across the inner dimension, 4 elements per lane.
constexpr int kLogitsThreads = 256;

// logits[row, e] = dot(F32(hidden[row]), weight[e]) for a [rows, 2304] BF16
// `hidden` and a [128, 2304] F32 `weight`, one block per (row, expert). Sums in
// the order of MLX's GEMV (BN = 8, SN = 32, TN = 4), which MLX uses for a
// single row. With `truncate_tf32` set, weight mantissas are cut to 10 bits
// first, as MLX's GEMM on the M5 does for two or more rows; that GEMM's
// summation order is unknown, so those logits can differ by an ulp.
extern "C" __global__ void __launch_bounds__(kLogitsThreads)
router_logits_2304(const __nv_bfloat16* hidden, const float* weight, float* logits, int truncate_tf32) {
    constexpr int kWarps = kLogitsThreads / 32;
    constexpr int kPerLane = 4;
    constexpr int kStride = kLogitsThreads * kPerLane;
    __shared__ float warp_dots[kWarps];
    const int row = blockIdx.x;
    const int e = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const __nv_bfloat16* x = hidden + size_t(row) * kHidden;
    const float* w = weight + size_t(e) * kHidden;

    float acc = 0.f;
    for (int k0 = threadIdx.x * kPerLane; k0 < kHidden; k0 += kStride) {
#pragma unroll
        for (int t = 0; t < kPerLane; ++t) {
            float wk = w[k0 + t];
            if (truncate_tf32) {
                wk = __uint_as_float(__float_as_uint(wk) & 0xffffe000u);
            }
            acc = fmaf(wk, __bfloat162float(x[k0 + t]), acc);
        }
    }
    // simd_shuffle_down reduction: only lane 0's sum is used.
    for (int offset = 16; offset > 0; offset /= 2) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        warp_dots[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = warp_dots[0];
        for (int s = 1; s < kWarps; ++s) {
            total += warp_dots[s];
        }
        logits[size_t(row) * kExperts + e] = total;
    }
}

// Top-8 of sigmoid(logits) + bias over 128 experts per row, with weights
// score / (sum of the 8 scores + eps) * route_scale. One warp per row; lane l
// holds experts l, l + 32, l + 64 and l + 96. Experts come out in selection
// order: highest biased score first, ties to the lower index.
extern "C" __global__ void expert_routing_128_top8(const float* logits, const float* bias, int32_t* indices,
                                                   float* weights, int rows, float route_scale,
                                                   int max_k, int min_k, float prune_threshold) {
    constexpr int kPerLane = kExperts / 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const float* r = logits + size_t(row) * kExperts;

    float score[kPerLane];
    float biased[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        const float x = r[e];
        // Metal's form of the sigmoid: exp of |x| cannot overflow to inf/inf.
        const float y = 1.f / (1.f + apple_precise_exp(fabsf(x)));
        score[i] = x < 0 ? y : 1.f - y;
        biased[i] = score[i] + bias[e];
    }

    float w[kTopK];
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int best_e = kExperts;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int e = lane + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = best;
        for (int offset = 16; offset > 0; offset /= 2) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
        }
        int winner = best == top ? best_e : kExperts;
        for (int offset = 16; offset > 0; offset /= 2) {
            winner = min(winner, __shfl_xor_sync(0xffffffffu, winner, offset));
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + 32 * i == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        // One lane holds the score and the rest hold zero, so the sum is exact.
        w[k] = warp_sum(s);
        if (lane == 0) {
            indices[size_t(row) * kTopK + k] = winner;
        }
    }

    if (lane == 0) {
        if (max_k == kTopK && prune_threshold <= 0.f) {
            float total = 0.f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                total = w[k] + total;
            }
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                weights[size_t(row) * kTopK + k] = w[k] / (total + kScoreEps) * route_scale;
            }
        } else {
            float total_all = 0.f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                total_all = w[k] + total_all;
            }
            const float denom_all = total_all + kScoreEps;
            float kept_total = 0.f;
            bool kept[kTopK];
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                kept[k] = k < max_k && (k < min_k || (w[k] / denom_all) >= prune_threshold);
                if (kept[k]) {
                    kept_total = w[k] + kept_total;
                }
            }
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                if (kept[k]) {
                    weights[size_t(row) * kTopK + k] = w[k] / (kept_total + kScoreEps) * route_scale;
                } else {
                    indices[size_t(row) * kTopK + k] = -1;
                    weights[size_t(row) * kTopK + k] = 0.f;
                }
            }
        }
    }
}

// Threads per row in MLX's depth_attention launch, row_threads(2304) in
// mlx_lm/kernels/common.py. The dot products' summation order depends on it.
constexpr int kDepthThreads = 288;

// For each row, nq queries attend over nb + 1 candidate states: `blocks`
// ([nb, rows, 2304]) then `partial` ([rows, 2304]). out is [rows, nq, 2304].
// Each (candidate, query) dot product is summed the way the Metal kernel sums
// it: per thread over d = tid, tid + 288, ..., then across each warp, then
// across the 9 warps in order. Dynamic shared memory holds
// (nb + 1) * nq * 10 floats.
extern "C" __global__ void __launch_bounds__(kDepthThreads)
depth_attention_2304(const float* blocks, const float* partial, const float* queries, float* out, int nb, int nq,
                     float scale) {
    constexpr int kWarps = kDepthThreads / 32;
    extern __shared__ float smem[];
    const int n = nb + 1;
    float* warp_dots = smem;                // [n * nq][kWarps]
    float* probs = smem + n * nq * kWarps;  // [n * nq]

    const int row = blockIdx.x;
    const int rows = gridDim.x;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    auto state = [&](int i, int d) {
        return i < nb ? blocks[(size_t(i) * rows + row) * kHidden + d] : partial[size_t(row) * kHidden + d];
    };

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < nq; ++j) {
            float acc = 0.f;
            for (int d = threadIdx.x; d < kHidden; d += kDepthThreads) {
                acc = fmaf(state(i, d), queries[size_t(j) * kHidden + d], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                warp_dots[(i * nq + j) * kWarps + warp] = acc;
            }
        }
    }
    __syncthreads();

    // Softmax over the n candidates of each query.
    if (threadIdx.x < nq) {
        const int j = threadIdx.x;
        float m = -INFINITY;
        for (int i = 0; i < n; ++i) {
            float t = 0.f;
            for (int s = 0; s < kWarps; ++s) {
                t += warp_dots[(i * nq + j) * kWarps + s];
            }
            probs[i * nq + j] = t * scale;
            m = fmaxf(m, probs[i * nq + j]);
        }
        float z = 0.f;
        for (int i = 0; i < n; ++i) {
            probs[i * nq + j] = apple_fast_exp(probs[i * nq + j] - m);
            z += probs[i * nq + j];
        }
        for (int i = 0; i < n; ++i) {
            probs[i * nq + j] /= z;
        }
    }
    __syncthreads();

    for (int d = threadIdx.x; d < kHidden; d += kDepthThreads) {
        for (int j = 0; j < nq; ++j) {
            float o = 0.f;
            for (int i = 0; i < n; ++i) {
                o = fmaf(probs[i * nq + j], state(i, d), o);
            }
            out[(size_t(row) * nq + j) * kHidden + d] = o;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused single-row kernels for decode. Each keeps the summation order of the
// separate kernels it replaces, so results differ from theirs only where exp and
// rsqrt round differently (by an ulp, for a small share of inputs).
// ---------------------------------------------------------------------------

namespace {

constexpr int kDepthWarps = kDepthThreads / 32;
constexpr int kDepthPer = kHidden / kDepthThreads;
static_assert(kHidden % kDepthThreads == 0, "threads cover the row");
// The unweighted and weighted RMS norm kernels in norm.cu run 576 threads of 4
// elements. A block of 288 threads repeats their sums as virtual threads t and
// t + 288; virtual warps w and w + 9 then fall on real warp w.
constexpr int kNormVirtualWarps = 2 * kDepthWarps;
constexpr int kFusedMaxCandidates = 6;
constexpr int kFusedMaxQueries = 4;
constexpr int kFusedDots = kFusedMaxCandidates * kFusedMaxQueries;
constexpr int kDests = 4;

// The norm kernels' sum of squares of a 2304 row, given this thread's two runs of 4:
// elements 4t.. (a) and 4(t + 288).. (b). Every thread gets the total. `vw` is a
// [kNormVirtualWarps] shared array that no other thread reads concurrently.
__device__ float norm_sum_squares(const float (&a)[4], const float (&b)[4], float* vw) {
    float pa = 0.f;
    float pb = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pa = fmaf(a[i], a[i], pa);
        pb = fmaf(b[i], b[i], pb);
    }
    pa = warp_sum(pa);
    pb = warp_sum(pb);
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        vw[threadIdx.x / 32] = pa;
        vw[threadIdx.x / 32 + kDepthWarps] = pb;
    }
    __syncthreads();
    return warp_sum(lane < kNormVirtualWarps ? vw[lane] : 0.f);
}

// 1 / sqrt(mean + eps) with two correctly rounded float operations. The norm kernels
// round a double rsqrt once instead; the two differ by at most one ulp.
__device__ float inv_rms_f32(float sum_squares, float eps) {
#if SIPHON_FAST_MATH
    return rsqrtf(sum_squares / static_cast<float>(kHidden) + eps);
#else
    return 1.f / sqrtf(sum_squares / static_cast<float>(kHidden) + eps);
#endif
}

// MLX's fast-math exp, exp2(x * log2(e)) with the product rounded, through CUDA's
// exp2f rather than apple_exp2's FP64 emulation of the Apple table.
__device__ float fast_exp(float x) {
#if SIPHON_FAST_MATH
    return __expf(x);
#else
    return exp2f(__fmul_rn(x, 1.4426950408889634f));
#endif
}

__device__ void load4(const float* p, float (&v)[4]) {
    const float4 t = *reinterpret_cast<const float4*>(p);
    v[0] = t.x;
    v[1] = t.y;
    v[2] = t.z;
    v[3] = t.w;
}

__device__ void load4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 packed = *reinterpret_cast<const uint2*>(p);
    const auto* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(vals[i]);
    }
}

__device__ void store4(__nv_bfloat16* p, const float (&v)[4]) {
    uint2 packed;
    auto* vals = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __float2bfloat16(v[i]);
    }
    *reinterpret_cast<uint2*>(p) = packed;
}

}  // namespace

// Depth attention for one row with the RMS norms around it, in one block.
//
// The candidates are the nb rows of `blocks` and the partial state. The partial
// is `partial_f32` or, if null, `partial_bf16` widened; with normalize_partial
// it first gets an unweighted RMS norm. `normed_partial`, if not null, receives
// the partial as used. The nq queries give out[j] = sum_i softmax_i(scale *
// candidate_i . query_j) * candidate_i, written to `out` if not null.
//
// Each non-null dst[k] receives row min(k, nq - 1) of the output after an RMS
// norm, multiplied by weight[k] if that is not null, rounded to BF16: MLX's
// `norm(x).astype(bfloat16)` for an F32 x.
//
// Sums follow depth_attention_2304 and the norm kernels. All loads are issued
// up front, which the separate kernel, looping over candidates and queries,
// did not do.
//
// `block_stride` is the distance between block states.
namespace {

__device__ __forceinline__ void
depth_attention_fused_row(const float* blocks, int block_stride, int nb, const float* partial_f32,
                          const __nv_bfloat16* partial_bf16, int normalize_partial, float* normed_partial,
                          const float* __restrict__ queries, int nq, float* out, __nv_bfloat16* dst0,
                          __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3,
                          const __nv_bfloat16* weight0, const __nv_bfloat16* weight1,
                          const __nv_bfloat16* weight2, const __nv_bfloat16* weight3, float eps,
                          float scale) {
    __shared__ float warp_dots[kFusedDots][kDepthWarps];
    __shared__ float probs[kFusedDots];
    __shared__ float vw[kFusedMaxQueries + 1][kNormVirtualWarps];
    __shared__ float rows[kFusedMaxQueries][kHidden];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int n = nb + 1;
    __nv_bfloat16* const dst[kDests] = {dst0, dst1, dst2, dst3};
    const __nv_bfloat16* const weight[kDests] = {weight0, weight1, weight2, weight3};
    // Element m of this thread in the dot layout is d = t + 288 m, as in depth_attention_2304.
    float q[kFusedMaxQueries][kDepthPer];
    float s[kFusedMaxCandidates][kDepthPer];
#pragma unroll
    for (int m = 0; m < kDepthPer; ++m) {
#pragma unroll
        for (int j = 0; j < kFusedMaxQueries; ++j) {
            q[j][m] = j < nq ? queries[size_t(j) * kHidden + t + m * kDepthThreads] : 0.f;
        }
    }
    pdl_trigger();
    pdl_wait();
#pragma unroll
    for (int m = 0; m < kDepthPer; ++m) {
        const int d = t + m * kDepthThreads;
        const float pd = partial_f32 != nullptr ? partial_f32[d] : __bfloat162float(partial_bf16[d]);
#pragma unroll
        for (int i = 0; i < kFusedMaxCandidates; ++i) {
            s[i][m] = i < nb ? blocks[size_t(i) * block_stride + d] : (i == nb ? pd : 0.f);
        }
    }
    // The partial's scale; a select per candidate keeps s in registers.
    float inv_p = 1.f;
    if (normalize_partial) {
        // The norm kernels' layout: elements 4t.. and 4(t + 288)...
        float a[4];
        float b[4];
        const int ca = 4 * t;
        const int cb = 4 * (t + kDepthThreads);
        if (partial_f32 != nullptr) {
            load4(partial_f32 + ca, a);
            load4(partial_f32 + cb, b);
        } else {
            load4(partial_bf16 + ca, a);
            load4(partial_bf16 + cb, b);
        }
        const float inv = inv_rms_f32(norm_sum_squares(a, b, vw[kFusedMaxQueries]), eps);
        inv_p = inv;
        if (normed_partial != nullptr) {
            *reinterpret_cast<float4*>(normed_partial + ca) = make_float4(a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv);
            *reinterpret_cast<float4*>(normed_partial + cb) = make_float4(b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv);
        }
    }
#pragma unroll
    for (int i = 0; i < kFusedMaxCandidates; ++i) {
        const float f = i == nb ? inv_p : 1.f;
#pragma unroll
        for (int m = 0; m < kDepthPer; ++m) {
            s[i][m] *= f;
        }
    }
    if (!normalize_partial && normed_partial != nullptr) {
#pragma unroll
        for (int m = 0; m < kDepthPer; ++m) {
            const int d = t + m * kDepthThreads;
            normed_partial[d] = partial_f32 != nullptr ? partial_f32[d] : __bfloat162float(partial_bf16[d]);
        }
    }

#pragma unroll
    for (int i = 0; i < kFusedMaxCandidates; ++i) {
#pragma unroll
        for (int j = 0; j < kFusedMaxQueries; ++j) {
            if (i < n && j < nq) {
                float acc = 0.f;
#pragma unroll
                for (int m = 0; m < kDepthPer; ++m) {
                    acc = fmaf(s[i][m], q[j][m], acc);
                }
                acc = warp_sum(acc);
                if (lane == 0) {
                    warp_dots[i * kFusedMaxQueries + j][warp] = acc;
                }
            }
        }
    }
    __syncthreads();

    // Softmax over the candidates of each query, with depth_attention_2304's sums: warp j
    // takes query j and lane i candidate i. The maximum does not depend on order; lane 0
    // adds the exponentials in candidate order.
    if (warp < nq) {
        const int j = warp;
        const int i = lane;
        float logit = -INFINITY;
        if (i < n) {
            float tot = 0.f;
            for (int w = 0; w < kDepthWarps; ++w) {
                tot += warp_dots[i * kFusedMaxQueries + j][w];
            }
            logit = tot * scale;
        }
        float mx = logit;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
        }
        const float e = i < n ? fast_exp(logit - mx) : 0.f;
        float z = 0.f;
#pragma unroll
        for (int c = 0; c < kFusedMaxCandidates; ++c) {
            const float ec = __shfl_sync(0xffffffffu, e, c);
            if (c < n) {
                z += ec;
            }
        }
        if (i < n) {
            probs[i * kFusedMaxQueries + j] = e / z;
        }
    }
    __syncthreads();

    // Rows that some destination normalizes.
    unsigned normed_rows = 0;
#pragma unroll
    for (int k = 0; k < kDests; ++k) {
        if (dst[k] != nullptr) {
            normed_rows |= 1u << min(k, nq - 1);
        }
    }
#pragma unroll
    for (int j = 0; j < kFusedMaxQueries; ++j) {
        if (j >= nq) {
            continue;
        }
#pragma unroll
        for (int m = 0; m < kDepthPer; ++m) {
            const int d = t + m * kDepthThreads;
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < kFusedMaxCandidates; ++i) {
                if (i < n) {
                    o = fmaf(probs[i * kFusedMaxQueries + j], s[i][m], o);
                }
            }
            if (out != nullptr) {
                out[size_t(j) * kHidden + d] = o;
            }
            if (normed_rows & (1u << j)) {
                rows[j][d] = o;
            }
        }
    }
    if (normed_rows == 0) {
        return;
    }
    __syncthreads();
    const int ca = 4 * t;
    const int cb = 4 * (t + kDepthThreads);
    // The norm kernels' sums for every normalized row, sharing one barrier.
    float ra[kFusedMaxQueries][4];
    float rb[kFusedMaxQueries][4];
#pragma unroll
    for (int j = 0; j < kFusedMaxQueries; ++j) {
        if (!(normed_rows & (1u << j))) {
            continue;
        }
        float pa = 0.f;
        float pb = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ra[j][i] = rows[j][ca + i];
            rb[j][i] = rows[j][cb + i];
            pa = fmaf(ra[j][i], ra[j][i], pa);
            pb = fmaf(rb[j][i], rb[j][i], pb);
        }
        pa = warp_sum(pa);
        pb = warp_sum(pb);
        if (lane == 0) {
            vw[j][warp] = pa;
            vw[j][warp + kDepthWarps] = pb;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kFusedMaxQueries; ++j) {
        if (!(normed_rows & (1u << j))) {
            continue;
        }
        const float (&a)[4] = ra[j];
        const float (&b)[4] = rb[j];
        const float inv = inv_rms_f32(warp_sum(lane < kNormVirtualWarps ? vw[j][lane] : 0.f), eps);
#pragma unroll
        for (int k = 0; k < kDests; ++k) {
            if (dst[k] == nullptr || min(k, nq - 1) != j) {
                continue;
            }
            float ya[4];
            float yb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ya[i] = a[i] * inv;
                yb[i] = b[i] * inv;
            }
            if (weight[k] != nullptr) {
                float wa[4];
                float wb[4];
                load4(weight[k] + ca, wa);
                load4(weight[k] + cb, wb);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ya[i] *= wa[i];
                    yb[i] *= wb[i];
                }
            }
            store4(dst[k] + ca, ya);
            store4(dst[k] + cb, yb);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kDepthThreads)
depth_attention_fused_2304(const float* blocks, int nb, const float* partial_f32,
                           const __nv_bfloat16* partial_bf16, int normalize_partial, float* normed_partial,
                           const float* __restrict__ queries, int nq, float* out, __nv_bfloat16* dst0,
                           __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3,
                           const __nv_bfloat16* weight0, const __nv_bfloat16* weight1,
                           const __nv_bfloat16* weight2, const __nv_bfloat16* weight3, float eps,
                           float scale) {
    depth_attention_fused_row(blocks, kHidden, nb, partial_f32, partial_bf16, normalize_partial, normed_partial,
                              queries, nq, out, dst0, dst1, dst2, dst3, weight0, weight1, weight2, weight3, eps,
                              scale);
}

namespace {

constexpr int kRouterThreads = kDepthThreads;
constexpr int kExpertsPerBlock = 2;
constexpr int kRouterBlocks = kExperts / kExpertsPerBlock;
// router_logits_2304's layout: thread t < 256 sums columns 4t + 1024 c + 0..3.
constexpr int kGemvChunks = (kHidden + kLogitsThreads * 4 - 1) / (kLogitsThreads * 4);

}  // namespace

namespace {

// Finalizes slot `t` (0..kTopK) after top-8 selection into `indices` and `top`:
// - Default (`max_k == 8 && prune_threshold <= 0.f`): runs the exact unpruned loop.
// - Otherwise: keeps slot `k` iff `k < max_k && (k < min_k || top[k] / (sum_all + eps) >= prune_threshold)`,
//   sets pruned slots to `indices[t] = -1, weights[t] = 0.f`, and renormalizes kept slots.
__device__ __forceinline__ void finalize_top8(const float (&top)[kTopK], int32_t* indices,
                                              float* weights, int t, float route_scale,
                                              int max_k, int min_k, float prune_threshold) {
    if (max_k == kTopK && prune_threshold <= 0.f) {
        float total = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            total = top[k] + total;
        }
        weights[t] = top[t] / (total + kScoreEps) * route_scale;
    } else {
        float total_all = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            total_all = top[k] + total_all;
        }
        const float denom_all = total_all + kScoreEps;
        float kept_total = 0.f;
        bool keep_t = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const bool keep = k < max_k && (k < min_k || (top[k] / denom_all) >= prune_threshold);
            if (keep) {
                kept_total = top[k] + kept_total;
            }
            if (k == t) {
                keep_t = keep;
            }
        }
        if (keep_t) {
            weights[t] = top[t] / (kept_total + kScoreEps) * route_scale;
        } else {
            indices[t] = -1;
            weights[t] = 0.f;
        }
    }
}

// The top-8 routing of expert_routing_128_top8 for one row of 128 logits, with the
// sigmoid through CUDA's expf. Every thread of the block must call it.
__device__ __forceinline__ void route_top8(const float* logits, const float* __restrict__ bias, int32_t* indices,
                                           float* weights, float route_scale,
                                           int max_k, int min_k, float prune_threshold) {
    // Each expert's rank among the biased scores, ties to the lower index, picks the top 8
    // without sequential rounds.
    __shared__ float biased[kExperts];
    __shared__ float score[kExperts];
    __shared__ float top[kTopK];
    const int e = threadIdx.x;
    if (e < kExperts) {
        const float l = __ldcg(logits + e);
        // Metal's form of the sigmoid: exp of |x| cannot overflow to inf/inf.
        const float y = 1.f / (1.f + expf(fabsf(l)));
        score[e] = l < 0 ? y : 1.f - y;
        biased[e] = score[e] + bias[e];
    }
    __syncthreads();
    if (e < kExperts) {
        const float mine = biased[e];
        int rank = 0;
#pragma unroll 8
        for (int other = 0; other < kExperts; ++other) {
            const float b = biased[other];
            rank += b > mine || (b == mine && other < e);
        }
        if (rank < kTopK) {
            indices[rank] = e;
            top[rank] = score[e];
        }
    }
    __syncthreads();
    if (threadIdx.x < kTopK) {
        finalize_top8(top, indices, weights, threadIdx.x, route_scale, max_k, min_k, prune_threshold);
    }
}

}  // namespace

// The MoE input norm and router for one row: x_out = bf16(rms_norm(x) * norm_weight),
// logits = F32(x_out) @ router.T, then the top-8 routing of expert_routing_128_top8.
// The norm and the logits sum as rms_norm_f32_2304 and router_logits_2304 do; the
// sigmoid uses CUDA's expf.
//
// Each block computes the norm itself and the logits of two experts. The last block
// to finish, found with `counter`, routes. `counter` must start at 0; the last block
// resets it, so the kernel can run again from a graph.
namespace {

__device__ __forceinline__ void
moe_router_row(const float* x, const __nv_bfloat16* __restrict__ norm_weight, float eps,
               const float* __restrict__ router, const float* __restrict__ bias,
               __nv_bfloat16* x_out, float* logits, int32_t* indices, float* weights,
               unsigned* counter, float route_scale, int max_k, int min_k, float prune_threshold) {
    __shared__ float vw[kNormVirtualWarps];
    __shared__ float xs[kHidden];
    __shared__ float warp_dots[kExpertsPerBlock][kLogitsThreads / 32];
    __shared__ bool last;
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int e0 = blockIdx.x * kExpertsPerBlock;

    float4 w[kExpertsPerBlock][kGemvChunks];
#pragma unroll
    for (int e = 0; e < kExpertsPerBlock; ++e) {
#pragma unroll
        for (int c = 0; c < kGemvChunks; ++c) {
            const int k0 = t * 4 + c * kLogitsThreads * 4;
            w[e][c] = t < kLogitsThreads && k0 < kHidden
                          ? *reinterpret_cast<const float4*>(router + size_t(e0 + e) * kHidden + k0)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const int ca = 4 * t;
    const int cb = 4 * (t + kRouterThreads);
    float wa[4];
    float wb[4];
    load4(norm_weight + ca, wa);
    load4(norm_weight + cb, wb);
    pdl_trigger();
    pdl_wait();
    float a[4];
    float b[4];
    load4(x + ca, a);
    load4(x + cb, b);
    const float inv = inv_rms_f32(norm_sum_squares(a, b, vw), eps);
    float ya[4];
    float yb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ya[i] = __bfloat162float(__float2bfloat16((a[i] * inv) * wa[i]));
        yb[i] = __bfloat162float(__float2bfloat16((b[i] * inv) * wb[i]));
        xs[ca + i] = ya[i];
        xs[cb + i] = yb[i];
    }
    if (blockIdx.x == 0) {
        store4(x_out + ca, ya);
        store4(x_out + cb, yb);
    }
    __syncthreads();

    if (t < kLogitsThreads) {
        float acc[kExpertsPerBlock] = {};
#pragma unroll
        for (int c = 0; c < kGemvChunks; ++c) {
            const int k0 = t * 4 + c * kLogitsThreads * 4;
            if (k0 < kHidden) {
#pragma unroll
                for (int e = 0; e < kExpertsPerBlock; ++e) {
                    const float wv[4] = {w[e][c].x, w[e][c].y, w[e][c].z, w[e][c].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[e] = fmaf(wv[i], xs[k0 + i], acc[e]);
                    }
                }
            }
        }
#pragma unroll
        for (int e = 0; e < kExpertsPerBlock; ++e) {
            for (int offset = 16; offset > 0; offset /= 2) {
                acc[e] += __shfl_down_sync(0xffffffffu, acc[e], offset);
            }
            if (lane == 0) {
                warp_dots[e][warp] = acc[e];
            }
        }
    }
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int e = 0; e < kExpertsPerBlock; ++e) {
            float total = warp_dots[e][0];
            for (int s = 1; s < kLogitsThreads / 32; ++s) {
                total += warp_dots[e][s];
            }
            logits[e0 + e] = total;
        }
        __threadfence();
        last = atomicAdd(counter, 1u) == kRouterBlocks - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();

    route_top8(logits, bias, indices, weights, route_scale, max_k, min_k, prune_threshold);
    if (threadIdx.x == 0) {
        *counter = 0;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kRouterThreads)
moe_router_2304(const float* x, const __nv_bfloat16* __restrict__ norm_weight, float eps,
                const float* __restrict__ router, const float* __restrict__ bias,
                __nv_bfloat16* x_out, float* logits, int32_t* indices, float* weights,
                unsigned* counter, float route_scale, int max_k, int min_k, float prune_threshold) {
    moe_router_row(x, norm_weight, eps, router, bias, x_out, logits, indices, weights, counter, route_scale,
                   max_k, min_k, prune_threshold);
}

// ---------------------------------------------------------------------------
// The router for the rows of a chunk, from rows that are already normalized (the kernel
// before writes them as a weighted RMS norm destination): logits = F32(x) @ router.T as a
// tiled F32 matrix product split along the inner dimension, then the top-8 routing of
// moe_router_2304. The logits sum in their own order, so they differ from
// moe_router_2304's by F32 rounding.
// ---------------------------------------------------------------------------

namespace {

constexpr int kRouterTileRows = 64;
constexpr int kRouterTileK = 16;
constexpr int kRouterTileThreads = 256;
// Each thread holds 4 rows (4 tr + 0..3) by 8 experts (4 te + 0..3 and 64 + 4 te + 0..3).
constexpr int kRouterRowGroups = kRouterTileRows / 4;
constexpr int kRouterExpertGroups = kRouterTileThreads / kRouterRowGroups;
static_assert(kRouterExpertGroups * 8 == kExperts, "threads cover the experts");
// The x tile holds [k][row], padded so that the transposing stores spread over banks.
constexpr int kRouterXPitch = kRouterTileRows + 4;

}  // namespace

// partials[s, row, e] = sum over k in slice s of x[row, k] * router[e, k], for the
// [rows, 2304] BF16 x and the [128, 2304] F32 router. Slice s is columns
// s * slice .. (s + 1) * slice, a multiple of 16. Grid: (ceil(rows / 64), 2304 / slice),
// 256 threads.
extern "C" __global__ void __launch_bounds__(kRouterTileThreads)
moe_router_logits_rows_2304(const __nv_bfloat16* x, const float* __restrict__ router,
                            float* partials, int rows, int slice) {
    __shared__ __align__(16) float xs[2][kRouterTileK][kRouterXPitch];
    __shared__ __align__(16) float ws[2][kRouterTileK][kExperts];
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x * kRouterTileRows;
    const int k0 = blockIdx.y * slice;
    const int tiles = slice / kRouterTileK;
    const int tr = tid / kRouterExpertGroups;
    const int te = tid % kRouterExpertGroups;

    // Loader roles. x: thread i takes row i / 4 and columns 4 (i % 4) .. of the tile.
    // router: thread i takes experts i / 4 and 64 + i / 4, columns 4 (i % 4) ...
    const int xr = tid / 4;
    const int xk = tid % 4 * 4;
    const bool x_valid = r0 + xr < rows;
    const __nv_bfloat16* xp = x + size_t(x_valid ? r0 + xr : 0) * kHidden + k0 + xk;
    const int we = tid / 4;
    const int wk = tid % 4 * 4;
    const float* wp0 = router + size_t(we) * kHidden + k0 + wk;
    const float* wp1 = router + size_t(we + 64) * kHidden + k0 + wk;

    float4 w0 = *reinterpret_cast<const float4*>(wp0);
    float4 w1 = *reinterpret_cast<const float4*>(wp1);
    pdl_trigger();
    pdl_wait();
    uint2 xv = x_valid ? *reinterpret_cast<const uint2*>(xp) : make_uint2(0, 0);

    const auto stage = [&](int buf) {
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xs[buf][xk + j][xr] = __bfloat162float(xb[j]);
        }
        const float a[4] = {w0.x, w0.y, w0.z, w0.w};
        const float b[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ws[buf][wk + j][we] = a[j];
            ws[buf][wk + j][we + 64] = b[j];
        }
    };
    stage(0);
    __syncthreads();

    float acc[4][8] = {};
    for (int tile = 0; tile < tiles; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < tiles) {
            const int off = (tile + 1) * kRouterTileK;
            w0 = *reinterpret_cast<const float4*>(wp0 + off);
            w1 = *reinterpret_cast<const float4*>(wp1 + off);
            xv = x_valid ? *reinterpret_cast<const uint2*>(xp + off) : make_uint2(0, 0);
        }
#pragma unroll
        for (int k = 0; k < kRouterTileK; ++k) {
            const float4 xa = *reinterpret_cast<const float4*>(&xs[buf][k][4 * tr]);
            const float4 wa = *reinterpret_cast<const float4*>(&ws[buf][k][4 * te]);
            const float4 wb = *reinterpret_cast<const float4*>(&ws[buf][k][64 + 4 * te]);
            const float xr4[4] = {xa.x, xa.y, xa.z, xa.w};
            const float we8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(xr4[i], we8[j], acc[i][j]);
                }
            }
        }
        if (tile + 1 < tiles) {
            stage(buf ^ 1);
        }
        __syncthreads();
    }

    float* out = partials + size_t(blockIdx.y) * rows * kExperts;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + 4 * tr + i;
        if (row < rows) {
            float* o = out + size_t(row) * kExperts;
            *reinterpret_cast<float4*>(o + 4 * te) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            *reinterpret_cast<float4*>(o + 64 + 4 * te) =
                make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
        }
    }
}

namespace {

__device__ __forceinline__ uint32_t router_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void router_cp16_z(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(router_smem_addr(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void router_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(router_smem_addr(p)));
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Splits 4 F32 weights into 2 packed BF16 pairs (hi = bf16_rn(w), lo = bf16_rn(w - hi)).
__device__ __forceinline__ void split_f32x4_bf16x2(float4 v, uint32_t& hi0, uint32_t& hi1,
                                                   uint32_t& lo0, uint32_t& lo1) {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
    const float2 hf0 = __bfloat1622float2(h0);
    const float2 hf1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __floats2bfloat162_rn(v.x - hf0.x, v.y - hf0.y);
    const __nv_bfloat162 l1 = __floats2bfloat162_rn(v.z - hf1.x, v.w - hf1.y);
    hi0 = *reinterpret_cast<const uint32_t*>(&h0);
    hi1 = *reinterpret_cast<const uint32_t*>(&h1);
    lo0 = *reinterpret_cast<const uint32_t*>(&l0);
    lo1 = *reinterpret_cast<const uint32_t*>(&l1);
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    const float norm = (f == 0.f) ? 0.f : f;
    const uint32_t u = __float_as_uint(norm);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// Sorts 32 (key, val) pairs across a warp in descending key order (15 shuffles).
__device__ __forceinline__ void warp_bitonic_sort_desc(uint64_t& key, float& val) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = (lane & k) == 0;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t o_key = __shfl_xor_sync(0xffffffffu, key, j);
            const float o_val = __shfl_xor_sync(0xffffffffu, val, j);
            const bool want_max = ((lane & j) == 0) == dir;
            if (want_max ? (o_key > key) : (o_key < key)) {
                key = o_key;
                val = o_val;
            }
        }
    }
}

}  // namespace

// Tensor-core router logits: partials[s, row, e] = sum over k in slice s of
// F32(x[row, k]) * router[e, k] using 2-term BF16 MMA (w = w_hi + w_lo split once during
// SMEM staging -> 16-bit mantissa precision, < 1e-5 vs F32, 0 inner-loop conversions,
// 4x tensor-core throughput of TF32). `slice` must be a multiple of 32. Grid:
// (ceil(rows / 64), 2304 / slice), 256 threads (4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256)
moe_router_logits_tc_rows_2304(const __nv_bfloat16* x, const float* __restrict__ router,
                               float* partials, int rows, int slice) {
    constexpr int kBm = 64;
    constexpr int kBk = 32;
    // Swizzled 16-byte chunks: chunk `c ^ ((row >> 1) & 3)` gives 0-conflict ldmatrix.x4.
    // Total SMEM: 2 * (64 + 128 + 128) * 64 = 40,960 bytes (fits 2 blocks/SM).
    __shared__ __align__(16) uint4 xs[2][kBm][4];
    __shared__ __align__(16) uint4 ws_hi[2][kExperts][4];
    __shared__ __align__(16) uint4 ws_lo[2][kExperts][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int m_base = warp_m * 16;
    const int n_base = warp_n * 64;

    const int r0 = int(blockIdx.x) * kBm;
    const int k0 = int(blockIdx.y) * slice;
    const int tiles = slice / kBk;

    // Loader roles:
    // - x: 256 threads = 64 rows x 4 chunks of 8 BF16 (1 cp.async.16 per thread).
    // - router: 256 threads = 64 expert pairs (e, e + 64) x 4 chunks of 8 F32 (4 float4/thread).
    const int xr = tid >> 2;
    const int xc = tid & 3;
    const int xc_swz = xc ^ ((xr >> 1) & 3);
    const bool x_valid = r0 + xr < rows;
    const int x_bytes = x_valid ? 16 : 0;
    const __nv_bfloat16* x_row = x + size_t(x_valid ? r0 + xr : 0) * kHidden;

    const int we = tid >> 2;
    const int wc = tid & 3;
    const int wc_swz = wc ^ ((we >> 1) & 3);
    const float* w_ptr0 = router + size_t(we) * kHidden + wc * 8;
    const float* w_ptr1 = router + size_t(we + 64) * kHidden + wc * 8;

    auto load_w = [&](int k_off, float4& a0, float4& a1, float4& b0, float4& b1) {
        a0 = *reinterpret_cast<const float4*>(w_ptr0 + k_off);
        a1 = *reinterpret_cast<const float4*>(w_ptr0 + k_off + 4);
        b0 = *reinterpret_cast<const float4*>(w_ptr1 + k_off);
        b1 = *reinterpret_cast<const float4*>(w_ptr1 + k_off + 4);
    };
    auto store_w = [&](int buf, float4 a0, float4 a1, float4 b0, float4 b1) {
        uint4 h0, l0, h1, l1;
        split_f32x4_bf16x2(a0, h0.x, h0.y, l0.x, l0.y);
        split_f32x4_bf16x2(a1, h0.z, h0.w, l0.z, l0.w);
        split_f32x4_bf16x2(b0, h1.x, h1.y, l1.x, l1.y);
        split_f32x4_bf16x2(b1, h1.z, h1.w, l1.z, l1.w);
        ws_hi[buf][we][wc_swz] = h0;
        ws_lo[buf][we][wc_swz] = l0;
        ws_hi[buf][we + 64][wc_swz] = h1;
        ws_lo[buf][we + 64][wc_swz] = l1;
    };

    // Issue read-only router stage 0 loads before pdl_wait(); x loads start after wait.
    float4 wa0, wa1, wb0, wb1;
    load_w(k0, wa0, wa1, wb0, wb1);
    if (rows > 0) {
        pdl_wait();
    }
    router_cp16_z(&xs[0][xr][xc_swz], x_row + k0 + xc * 8, x_bytes);
    asm volatile("cp.async.commit_group;" ::: "memory");
    store_w(0, wa0, wa1, wb0, wb1);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[8][4] = {};
    for (int tile = 0; tile < tiles; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < tiles) {
            const int next_k = k0 + (tile + 1) * kBk;
            router_cp16_z(&xs[buf ^ 1][xr][xc_swz], x_row + next_k + xc * 8, x_bytes);
            asm volatile("cp.async.commit_group;" ::: "memory");
            load_w(next_k, wa0, wa1, wb0, wb1);
        }

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a[4];
            const int ar = m_base + (lane & 15);
            const int ac = (2 * kh + (lane >> 4)) ^ ((ar >> 1) & 3);
            router_ldmatrix_x4(a, &xs[buf][ar][ac]);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nr = n_base + pair * 16 + ((lane >> 4) * 8) + (lane & 7);
                const int nc = (2 * kh + ((lane >> 3) & 1)) ^ ((nr >> 1) & 3);
                uint32_t bh[4];
                uint32_t bl[4];
                router_ldmatrix_x4(bh, &ws_hi[buf][nr][nc]);
                router_ldmatrix_x4(bl, &ws_lo[buf][nr][nc]);
                mma_bf16_16816(acc[2 * pair], a, bh[0], bh[1]);
                mma_bf16_16816(acc[2 * pair], a, bl[0], bl[1]);
                mma_bf16_16816(acc[2 * pair + 1], a, bh[2], bh[3]);
                mma_bf16_16816(acc[2 * pair + 1], a, bl[2], bl[3]);
            }
        }

        if (tile + 1 < tiles) {
            store_w(buf ^ 1, wa0, wa1, wb0, wb1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    // Trigger successor right before writing partials so route_rows overlaps bias loads with stores.
    pdl_trigger();

    float* out = partials + size_t(blockIdx.y) * rows * kExperts;
    const int row0 = r0 + m_base + g;
    const int row1 = r0 + m_base + g + 8;
    if (row0 < rows) {
        float* o0 = out + size_t(row0) * kExperts + n_base + 2 * t;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<float2*>(o0 + ni * 8) = make_float2(acc[ni][0], acc[ni][1]);
        }
    }
    if (row1 < rows) {
        float* o1 = out + size_t(row1) * kExperts + n_base + 2 * t;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<float2*>(o1 + ni * 8) = make_float2(acc[ni][2], acc[ni][3]);
        }
    }
}

// For each row (blockIdx.x), logits[row, e] = the sum of the `splits` partials in order,
// then exact top-8 routing via 2-level warp bitonic sort (1 __syncthreads(), no __ldcg
// round-trip) into indices and weights ([rows, 8]). 128 threads (4 warps).
extern "C" __global__ void __launch_bounds__(kExperts)
moe_router_route_rows_2304(const float* partials, int splits, const float* __restrict__ bias,
                           float* logits, int32_t* indices, float* weights, int rows, float route_scale,
                           int max_k, int min_k, float prune_threshold) {
    __shared__ uint64_t top_key[32];
    __shared__ float top_val[32];
    const size_t row = blockIdx.x;
    const int e = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;

    // Load read-only bias before pdl_wait().
    const float b = bias[e];
    pdl_trigger();
    if (rows > 0) {
        pdl_wait();
    }
    float total = 0.f;
    if (splits == 0) {
        total = __ldcs(&logits[row * kExperts + e]);
    } else {
        for (int s = 0; s < splits; ++s) {
            total += __ldcs(&partials[(size_t(s) * rows + row) * kExperts + e]);
        }
        logits[row * kExperts + e] = total;
    }

    // Metal's form of the sigmoid: exp of |x| cannot overflow to inf/inf.
    const float y = 1.f / (1.f + expf(fabsf(total)));
    const float sc = total < 0.f ? y : 1.f - y;
    const float bs = sc + b;
    uint64_t key = (uint64_t(float_to_ordered(bs)) << 32) | uint32_t(kExperts - 1 - e);
    float val = sc;
    warp_bitonic_sort_desc(key, val);
    if (lane < kTopK) {
        top_key[warp * kTopK + lane] = key;
        top_val[warp * kTopK + lane] = val;
    }
    __syncthreads();
    if (warp == 0) {
        key = top_key[lane];
        val = top_val[lane];
        warp_bitonic_sort_desc(key, val);
        float top[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            top[k] = __shfl_sync(0xffffffffu, val, k);
        }
        if (lane < kTopK) {
            int32_t* row_idx = indices + row * kTopK;
            row_idx[lane] = (kExperts - 1) - int(key & 0xffffffffu);
            finalize_top8(top, row_idx, weights + row * kTopK, lane, route_scale, max_k, min_k,
                          prune_threshold);
        }
    }
}

// ---------------------------------------------------------------------------
// Decode kernels with their own summation order. They keep F32 accumulation and round
// to BF16 where the kernels above do, but sum in an order chosen for latency, so their
// results differ from the kernels above by F32 rounding.
// ---------------------------------------------------------------------------

namespace {

constexpr int kStepThreads = 288;
constexpr int kStepWarps = kStepThreads / 32;
constexpr int kStepBlocks = 5;
constexpr int kStepQueries = 4;
// Slot of the partial among the candidates, after the block states.
constexpr int kStepPartial = kStepBlocks;
// Index of the partial's sum of squares among the values of the first reduction; the
// dot of candidate i and query j is value 4 i + j.
constexpr int kStepSquares = (kStepPartial + 1) * kStepQueries;
static_assert(kStepSquares < 32, "the first reduction fits a warp");
static_assert(kStepThreads * 8 == kHidden, "two runs of 4 per thread cover the row");

// How depth_attention_step_2304 and depth_attention_rows_2304 get their partial candidate.
enum StepPartial : int {
    // An F32 row, already normalized.
    kPartialNormalized = 0,
    // An F32 row that gets an unweighted RMS norm.
    kPartialF32 = 1,
    // A BF16 row, widened, that gets an unweighted RMS norm.
    kPartialBf16 = 2,
    // The post-attention conv and residual add of short_conv_residual_2304, then an
    // unweighted RMS norm.
    kPartialConvResidual = 3,
    // Batched post-attention conv and residual add (conv_residual_batch_2304): each
    // sequence of `rows_per_seq` rows reads its post-attention conv state from word 4
    // of `conv_states`.
    kPartialConvResidualBatch = 4,
    // A BF16 row, already normalized (widened to F32 without re-normalizing).
    kPartialNormalizedBf16 = 5,
};

// Words per sequence in a batched step's state table (see conv.cu).
constexpr int kBatchStateWords = 6;

constexpr float kShortConvDivisor = static_cast<float>(2.23606797749979);  // sqrt(K + 1)

// x / kShortConvDivisor, correctly rounded, without the slow-path call of a general
// division: the product with the rounded reciprocal, corrected once by its exact
// remainder. It equals __fdiv_rn(x, kShortConvDivisor) for every x of every binade
// checked exhaustively, 2^-100 to 2^99; the division scales exactly by powers of two
// between them. copysignf keeps the sign of a zero x.
__device__ __forceinline__ float div_short_conv(float x) {
    const float r = 1.f / kShortConvDivisor;
    const float q = __fmul_rn(x, r);
    return copysignf(fmaf(fmaf(-q, kShortConvDivisor, x), r, q), x);
}

// Each lane passes 32 values; lane l gets the warp's sum of value l, in 31 shuffles.
__device__ __forceinline__ float warp_transpose_sum(float (&v)[32]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int half = 16; half >= 1; half /= 2) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, half);
        }
    }
    return v[0];
}

__device__ __forceinline__ void load8(const float* p, int ca, int cb, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p + ca);
    const float4 b = *reinterpret_cast<const float4*>(p + cb);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
}

__device__ __forceinline__ void store8(float* p, int ca, int cb, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p + ca) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + cb) = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void unpack_bf16x4(uint2 packed, float* v) {
    const auto* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(vals[i]);
    }
}

__device__ __forceinline__ float round_to_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Pulls the line holding p into L2. L2 is coherent, so this is safe before pdl_wait even
// for data an earlier kernel is still writing: it only turns a later load's DRAM access
// into an L2 hit.
__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

}  // namespace

// Depth attention for one row with the norms around it, as depth_attention_fused_2304,
// for decode. Thread t holds elements 4t.. and 4(t + 288).. of every row, loaded as
// vectors. The dot products, the partial's sum of squares and the output norms are
// summed per thread, then across each warp, then across the 9 warps in order; the
// partial's scale multiplies its dot products instead of its elements. Every warp
// computes the softmax itself, so the kernel has two block barriers.
//
// `mode` picks the partial (see StepPartial). With kPartialConvResidual, `partial_bf16`
// is the attention output x, and the kernel computes residual = f32(conv_hidden) +
// f32(short_conv(x)) (or f32(short_conv(x)) for a null conv_hidden) with conv_weight
// ([2304, 4] BF16) and conv_state ([3, 2304] F32, updated in place), as
// short_conv_residual_2304 does, and writes it to `residual`.
//
// Block b of the grid takes queries + b * query_stride and writes out + b * out_stride
// and dst_k + b * dst_stride, over the same candidates; only block 0 writes
// normed_partial, residual and conv_state. Destination k receives output row
// min(k, nq - 1) after an RMS norm, times weight_k if that is not null, as BF16.
extern "C" __global__ void __launch_bounds__(kStepThreads)
depth_attention_step_2304(const float* blocks, int nb, const float* partial_f32,
                          const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,
                          float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,
                          float* normed_partial, const float* __restrict__ queries, int nq, int query_stride,
                          float* out, int out_stride, __nv_bfloat16* dst0, __nv_bfloat16* dst1,
                          __nv_bfloat16* dst2, __nv_bfloat16* dst3, int dst_stride,
                          const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,
                          const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3,
                          float eps, float scale) {
    __shared__ float red[kStepWarps][32];
    __shared__ float red_norm[kStepQueries][kStepWarps];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int ca = 4 * t;
    const int cb = 4 * (t + kStepThreads);
    const size_t b = blockIdx.x;
    __nv_bfloat16* const dst[kDests] = {dst0, dst1, dst2, dst3};
    const __nv_bfloat16* const weight[kDests] = {weight0, weight1, weight2, weight3};

    // Weights first: they do not depend on earlier kernels.
    float q[kStepQueries][8];
#pragma unroll
    for (int j = 0; j < kStepQueries; ++j) {
        if (j < nq) {
            load8(queries + b * query_stride + size_t(j) * kHidden, ca, cb, q[j]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                q[j][e] = 0.f;
            }
        }
    }
    uint2 wpack[kDests][2];
#pragma unroll
    for (int k = 0; k < kDests; ++k) {
        if (dst[k] != nullptr && weight[k] != nullptr) {
            wpack[k][0] = *reinterpret_cast<const uint2*>(weight[k] + ca);
            wpack[k][1] = *reinterpret_cast<const uint2*>(weight[k] + cb);
        }
    }
    // The conv taps of this thread's 8 channels, 4 per channel.
    uint4 taps[4];
    if (mode == kPartialConvResidual) {
        const uint4* wa = reinterpret_cast<const uint4*>(conv_weight + 4 * ca);
        const uint4* wb = reinterpret_cast<const uint4*>(conv_weight + 4 * cb);
        taps[0] = wa[0];
        taps[1] = wa[1];
        taps[2] = wb[0];
        taps[3] = wb[1];
    }
#if !SIPHON_SM89
    // The inputs that earlier kernels write may have left L2 since; one thread per line.
    // On sm_89 `pdl_wait()` is a no-op, so these prefetches run immediately before the loads
    // and only waste issue slots.
    if (t % 8 == 0) {
        for (int i = 0; i < nb; ++i) {
            prefetch_l2(blocks + size_t(i) * kHidden + ca);
            prefetch_l2(blocks + size_t(i) * kHidden + cb);
        }
        if (mode == kPartialConvResidual) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                prefetch_l2(conv_state + size_t(k) * kHidden + ca);
                prefetch_l2(conv_state + size_t(k) * kHidden + cb);
            }
        }
        if (partial_f32 != nullptr) {
            prefetch_l2(partial_f32 + ca);
            prefetch_l2(partial_f32 + cb);
        }
    }
    if (t % 16 == 0) {
        if (partial_bf16 != nullptr) {
            prefetch_l2(partial_bf16 + ca);
            prefetch_l2(partial_bf16 + cb);
        }
        if (conv_hidden != nullptr) {
            prefetch_l2(conv_hidden + ca);
            prefetch_l2(conv_hidden + cb);
        }
    }
#endif
    pdl_trigger();
    pdl_wait();

    // Every load before any store, so that none waits for another.
    float s[kStepBlocks][8];
#pragma unroll
    for (int i = 0; i < kStepBlocks; ++i) {
        if (i < nb) {
            load8(blocks + size_t(i) * kHidden, ca, cb, s[i]);
        }
    }
    float p[8];
    // The conv's new state rows, stored at the end.
    float x[8];
    float win[3][8];
    if (mode == kPartialConvResidual) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + ca), x);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + cb), x + 4);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            load8(conv_state + size_t(k) * kHidden, ca, cb, win[k]);
        }
        float hid[8];
        if (conv_hidden != nullptr) {
            unpack_bf16x4(*reinterpret_cast<const uint2*>(conv_hidden + ca), hid);
            unpack_bf16x4(*reinterpret_cast<const uint2*>(conv_hidden + cb), hid + 4);
        }
        const auto* w = reinterpret_cast<const __nv_bfloat16*>(taps);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            // short_conv in conv_step.cuh: taps in order, oldest row first, each product
            // and sum rounded on its own.
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(win[k][e]), __bfloat162float(w[4 * e + k])));
            }
            acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(x[e]), __bfloat162float(w[4 * e + 3])));
            const float y = round_to_bf16(div_short_conv(__fadd_rn(round_to_bf16(acc), x[e])));
            p[e] = conv_hidden != nullptr ? __fadd_rn(hid[e], y) : y;
        }
    } else if (mode == kPartialBf16) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + ca), p);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + cb), p + 4);
    } else {
        load8(partial_f32, ca, cb, p);
    }

    // First reduction: every dot product, and the partial's sum of squares.
    float v[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        v[k] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < kStepQueries; ++j) {
        if (j >= nq) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < kStepBlocks; ++i) {
            if (i < nb) {
                float acc = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc = fmaf(s[i][e], q[j][e], acc);
                }
                v[4 * i + j] = acc;
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc = fmaf(p[e], q[j][e], acc);
        }
        v[4 * kStepPartial + j] = acc;
    }
    if (mode != kPartialNormalized) {
        float acc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc = fmaf(p[e], p[e], acc);
        }
        v[kStepSquares] = acc;
    }
    red[warp][lane] = warp_transpose_sum(v);
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kStepWarps; ++w) {
        total += red[w][lane];
    }
    const float squares = __shfl_sync(0xffffffffu, total, kStepSquares);
    const float inv_p = mode == kPartialNormalized ? 1.f : inv_rms_f32(squares, eps);

    // Softmax over the candidates of each query: lane 4 i + j holds candidate i of query j.
    const int ci = lane / 4;
    const int qj = lane % 4;
    const bool valid = qj < nq && (ci < nb || ci == kStepPartial);
    const float logit = valid ? (ci == kStepPartial ? total * inv_p : total) * scale : -INFINITY;
    float mx = logit;
#pragma unroll
    for (int offset = 4; offset < 32; offset *= 2) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
    }
    const float ex = valid ? fast_exp(logit - mx) : 0.f;
    float z = ex;
#pragma unroll
    for (int offset = 4; offset < 32; offset *= 2) {
        z += __shfl_xor_sync(0xffffffffu, z, offset);
    }
    const float prob = valid ? ex / z : 0.f;

    // Output rows. The partial's scale folds into its weights.
    float o[kStepQueries][8];
#pragma unroll
    for (int j = 0; j < kStepQueries; ++j) {
        float pr[kStepBlocks + 1];
#pragma unroll
        for (int i = 0; i <= kStepBlocks; ++i) {
            pr[i] = __shfl_sync(0xffffffffu, prob, 4 * i + j);
        }
        const float pp = pr[kStepPartial] * inv_p;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kStepBlocks; ++i) {
                if (i < nb) {
                    acc = fmaf(pr[i], s[i][e], acc);
                }
            }
            o[j][e] = fmaf(pp, p[e], acc);
        }
        if (j < nq && out != nullptr) {
            store8(out + b * out_stride + size_t(j) * kHidden, ca, cb, o[j]);
        }
    }
    if (mode == kPartialConvResidual && b == 0) {
        store8(residual, ca, cb, p);
        store8(conv_state, ca, cb, win[1]);
        store8(conv_state + kHidden, ca, cb, win[2]);
        store8(conv_state + 2 * kHidden, ca, cb, x);
    }
    if (normed_partial != nullptr && b == 0) {
        float np[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            np[e] = p[e] * inv_p;
        }
        store8(normed_partial, ca, cb, np);
    }

    unsigned normed_rows = 0;
#pragma unroll
    for (int k = 0; k < kDests; ++k) {
        if (dst[k] != nullptr) {
            normed_rows |= 1u << min(k, nq - 1);
        }
    }
    if (normed_rows == 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < kStepQueries; ++j) {
        if (normed_rows & (1u << j)) {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc = fmaf(o[j][e], o[j][e], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                red_norm[j][warp] = acc;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kStepQueries; ++j) {
        if (!(normed_rows & (1u << j))) {
            continue;
        }
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kStepWarps; ++w) {
            sum += red_norm[j][w];
        }
        const float inv = inv_rms_f32(sum, eps);
#pragma unroll
        for (int k = 0; k < kDests; ++k) {
            if (dst[k] == nullptr || min(k, nq - 1) != j) {
                continue;
            }
            float y[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                y[e] = o[j][e] * inv;
            }
            if (weight[k] != nullptr) {
                float w[8];
                unpack_bf16x4(wpack[k][0], w);
                unpack_bf16x4(wpack[k][1], w + 4);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    y[e] *= w[e];
                }
            }
            __nv_bfloat16* d = dst[k] + b * dst_stride;
            const float ya[4] = {y[0], y[1], y[2], y[3]};
            const float yb[4] = {y[4], y[5], y[6], y[7]};
            store4(d + ca, ya);
            store4(d + cb, yb);
        }
    }
}

namespace {

// Cluster helpers for moe_router_step_2304: one-way stores into another block's shared
// memory that complete on that block's mbarrier, so the receiver waits on its own barrier
// instead of a cluster barrier round trip.
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_rank() {
#if !SIPHON_CLUSTER16
    // Both cluster kernels run clusters of kClusterRouterBlocks.
    return blockIdx.x % 16;
#else
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
#endif
}

// Address `a` of this block's shared memory in block `rank` of the cluster.
#if SIPHON_CLUSTER16
__device__ __forceinline__ uint32_t cluster_addr(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
#endif

// The sum of the router dot products of one row, as moe_router_step_rows_2304 adds them:
// virtual thread t = 32 w + lane of a 288-thread block sums its 8 products in order
// (elements 4t.. then 4(t + 288)..), each virtual warp w adds with warp_sum, and the 9
// warp sums add in order. Lane `lane` holds the router row's elements at chunks lane + 32 i
// (4 floats each), the first 9 for the 4t.. runs and the last 9 for the 4(t + 288).. runs.
__device__ __forceinline__ float router_logit(const float4 (&w)[2 * kStepWarps], const __nv_bfloat16* x,
                                              int lane) {
    float total = 0.f;
#pragma unroll
    for (int v = 0; v < kStepWarps; ++v) {
        float xa[4], xb[4];
        unpack_bf16x4(*reinterpret_cast<const uint2*>(x + 4 * (lane + 32 * v)), xa);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(x + 4 * (lane + 32 * v + kStepThreads)), xb);
        const float4 a = w[v];
        const float4 b = w[v + kStepWarps];
        float acc = 0.f;
        acc = fmaf(a.x, xa[0], acc);
        acc = fmaf(a.y, xa[1], acc);
        acc = fmaf(a.z, xa[2], acc);
        acc = fmaf(a.w, xa[3], acc);
        acc = fmaf(b.x, xb[0], acc);
        acc = fmaf(b.y, xb[1], acc);
        acc = fmaf(b.z, xb[2], acc);
        acc = fmaf(b.w, xb[3], acc);
        total += warp_sum(acc);
    }
    return total;
}

// warp_sum's xor butterfly (offsets 1, 2, 4, 8, 16) of 32 values at once, in 31
// shuffles: lane l gets the sum of value bitreverse5(l). Each step adds the same pairs of
// partial sums as warp_sum's step of that offset, so every sum equals warp_sum's bit for
// bit. Step s keeps the lower half of the values in lanes whose bit s is clear and the
// upper half in the others.
__device__ __forceinline__ float warp_butterfly_transpose(float (&v)[32]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int offset = 1 << s;
        const int half = 16 >> s;
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
        }
    }
    return v[0];
}

__device__ __forceinline__ int bitreverse5(int x) {
    return int(__brev(unsigned(x)) >> 27);
}

// The router sums of virtual warp `vw` (of router_logit's 9) for R rows of x [R, 2304]
// and the 8 experts whose router rows the block holds: lane `lane` holds expert j's
// elements 4 (lane + 32 vw).. in w[j] and 4 (lane + 32 vw + 288).. in w[8 + j], and loads
// the same elements of each row of x once for all 8 experts. Each (row, expert) pair's
// 8 products add in router_logit's order, and the warp sums of all R * 8 pairs come from
// warp_butterfly_transpose, 32 at a time. Pair i = 8 r + j's sum goes to sums[i].
template <int R>
__device__ __forceinline__ void router_sums_rows(const float4 (&w)[16], const __nv_bfloat16* x, int lane,
                                                 int vw, float* sums) {
    constexpr int kSums = R * 8;
    constexpr int kGroups = (kSums + 31) / 32;
    float xa[R][4], xb[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const __nv_bfloat16* xr = x + size_t(r) * kHidden;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(xr + 4 * (lane + 32 * vw)), xa[r]);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(xr + 4 * (lane + 32 * vw + kStepThreads)), xb[r]);
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        float v[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int i = 32 * g + k;
            v[k] = 0.f;
            if (i < kSums) {
                const int r = i / 8;
                const float4 a = w[i % 8];
                const float4 b = w[8 + i % 8];
                float acc = 0.f;
                acc = fmaf(a.x, xa[r][0], acc);
                acc = fmaf(a.y, xa[r][1], acc);
                acc = fmaf(a.z, xa[r][2], acc);
                acc = fmaf(a.w, xa[r][3], acc);
                acc = fmaf(b.x, xb[r][0], acc);
                acc = fmaf(b.y, xb[r][1], acc);
                acc = fmaf(b.z, xb[r][2], acc);
                acc = fmaf(b.w, xb[r][3], acc);
                v[k] = acc;
            }
        }
        const float sum = warp_butterfly_transpose(v);
        const int i = 32 * g + bitreverse5(lane);
        if (i < kSums) {
            sums[i] = sum;
        }
    }
}

constexpr int kClusterRouterBlocks = 16;
constexpr int kClusterRouterWarps = kExperts / kClusterRouterBlocks;
constexpr int kClusterRouterThreads = 32 * kClusterRouterWarps;
static_assert(kClusterRouterThreads == 2 * kExperts, "two threads per expert rank it");
static_assert(kClusterRouterBlocks == 16, "cluster_rank on sm_89");

#if !SIPHON_CLUSTER16
// Every block's static shared memory, for up to 32 clusters (256 rows, matching STEP_ROUTER_ROWS).
__device__ sm89::Mailboxes<32 * kClusterRouterBlocks, 8192> router_mail;
#endif

}  // namespace

// The router for one BF16 row x that is already normalized: logits = F32(x) @ router.T,
// then the top-8 routing of moe_router_2304, as one cluster of 16 blocks of 8 warps.
// Warp w of block r takes expert 8 r + w: its lanes hold the whole router row, loaded
// before pdl_wait, and sum the logit exactly as moe_router_step_rows_2304 does. Each
// block sends its 8 logits to block 0 with two st.async stores, and block 0 routes: each
// expert's rank among the biased scores, ties to the lower index, counted by two threads
// over half the experts each, as route_top8 does.
extern "C" __global__ void SIPHON_CLUSTER16_DIMS(kClusterRouterBlocks) __launch_bounds__(kClusterRouterThreads)
moe_router_step_2304(const __nv_bfloat16* x, const float* __restrict__ router, const float* __restrict__ bias,
                     float* logits, int32_t* indices, float* weights, float route_scale,
                     int max_k, int min_k, float prune_threshold) {
    __shared__ __align__(16) float all[kExperts];
    __shared__ __align__(16) float mine[kClusterRouterWarps];
    __shared__ __align__(8) uint64_t arrived;
    __shared__ float biased[kExperts];
    __shared__ float score[kExperts];
    __shared__ int ranks[kClusterRouterThreads];
    __shared__ float top[kTopK];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const uint32_t rank = cluster_rank();
    const uint32_t barrier = smem_addr(&arrived);
#if SIPHON_CLUSTER16
    if (t == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(barrier) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (rank == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
                         "r"(uint32_t(kExperts * sizeof(float)))
                         : "memory");
        }
    }
    // Every block arrives now and waits before its first remote store, so block 0's
    // barrier is ready by then.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif

    const int e = int(rank) * kClusterRouterWarps + warp;
    const auto* row = reinterpret_cast<const float4*>(router + size_t(e) * kHidden);
    float4 w[2 * kStepWarps];
#pragma unroll
    for (int i = 0; i < 2 * kStepWarps; ++i) {
        w[i] = row[lane + 32 * i];
    }
    const float b = rank == 0 && t < kExperts ? bias[t] : 0.f;
    pdl_trigger();
    pdl_wait();

    const float logit = router_logit(w, x, lane);
    if (lane == 0) {
        mine[warp] = logit;
    }
    __syncthreads();
#if !SIPHON_CLUSTER16
    if (t < kClusterRouterWarps / 4) {
        const float4 v = reinterpret_cast<const float4*>(mine)[t];
        router_mail.send<4>(kClusterRouterBlocks, 0, smem_addr(all + rank * kClusterRouterWarps + 4 * t), barrier,
                            {__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)});
    }
    if (rank != 0) {
        return;
    }
    router_mail.wait<true>(kClusterRouterBlocks, barrier, all, sizeof(all));
#else
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (t < kClusterRouterWarps / 4) {
        const float4 v = reinterpret_cast<const float4*>(mine)[t];
        const uint32_t dst = cluster_addr(smem_addr(all + rank * kClusterRouterWarps + 4 * t), 0);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(dst),
                     "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                     "r"(__float_as_uint(v.w)), "r"(cluster_addr(barrier, 0))
                     : "memory");
    }
    if (rank != 0) {
        return;
    }
    asm volatile(
        "{\n .reg .pred p;\n wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        " @!p bra wait;\n}" ::"r"(barrier)
        : "memory");
#endif

    // route_top8 on the gathered logits.
    if (t < kExperts) {
        const float l = all[t];
        logits[t] = l;
        // Metal's form of the sigmoid: exp of |x| cannot overflow to inf/inf.
        const float y = 1.f / (1.f + expf(fabsf(l)));
        score[t] = l < 0 ? y : 1.f - y;
        biased[t] = score[t] + b;
    }
    __syncthreads();
    {
        const int me = t % kExperts;
        const int half = t / kExperts;
        const float my = biased[me];
        int r = 0;
#pragma unroll 8
        for (int other = half * kExperts / 2; other < (half + 1) * kExperts / 2; ++other) {
            const float o = biased[other];
            r += o > my || (o == my && other < me);
        }
        ranks[t] = r;
    }
    __syncthreads();
    if (t < kExperts) {
        const int r = ranks[t] + ranks[t + kExperts];
        if (r < kTopK) {
            indices[r] = t;
            top[r] = score[t];
        }
    }
    __syncthreads();
    if (t < kTopK) {
        finalize_top8(top, indices, weights, t, route_scale, max_k, min_k, prune_threshold);
    }
}

// moe_router_step_2304 for 1 to kStepRouterRows rows of a step, such as a speculative
// verify: each row's logits sum exactly as moe_router_step_2304 sums one row's, so each
// row's logits, indices and weights equal a one-row call's bit for bit, for every row
// count. The same cluster of 16 blocks, block b holding the router rows of experts
// 8 b .. 8 b + 7, but with 9 warps: warp v takes virtual warp v of router_logit for all 8
// experts and every row (router_sums_rows), so each element of x loads once per block.
// The 9 warp sums of each (row, expert) pair add in router_logit's order, each block sends
// its 8 logits of row r to block r, and block r routes row r as moe_router_step_2304's
// block 0 routes its row. Above 8 rows, cluster y (blockIdx.y) takes rows 8 y .. 8 y + 7
// the same way.
constexpr int kStepRouterRows = 8;
static_assert(kStepRouterRows <= kClusterRouterBlocks, "a block per row routes");
constexpr int kRowsRouterThreads = kStepThreads;
static_assert(kRowsRouterThreads >= 2 * kExperts, "two threads per expert rank it");

extern "C" __global__ void SIPHON_CLUSTER16_DIMS(kClusterRouterBlocks) __launch_bounds__(kRowsRouterThreads)
moe_router_step_rows_2304(const __nv_bfloat16* x, int rows, const float* __restrict__ router,
                          const float* __restrict__ bias, float* logits, int32_t* indices,
                          float* weights, float route_scale, int max_k, int min_k, float prune_threshold) {
    constexpr int kPairs = kStepRouterRows * kClusterRouterWarps;
    __shared__ __align__(16) float all[kExperts];
    __shared__ __align__(16) float mine[kStepRouterRows][kClusterRouterWarps];
    __shared__ float sums[kStepWarps][kPairs];
    __shared__ __align__(8) uint64_t arrived;
    __shared__ float biased[kExperts];
    __shared__ float score[kExperts];
    __shared__ int ranks[2 * kExperts];
    __shared__ float top[kTopK];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const uint32_t rank = cluster_rank();
    const uint32_t barrier = smem_addr(&arrived);
    // This cluster's rows.
    {
        const int row0 = int(blockIdx.y) * kStepRouterRows;
        x += size_t(row0) * kHidden;
        logits += size_t(row0) * kExperts;
        indices += size_t(row0) * kTopK;
        weights += size_t(row0) * kTopK;
        rows = min(rows - row0, kStepRouterRows);
    }
    // Block `rank` routes row `rank`, if there is one.
    const bool routes = int(rank) < rows;
#if SIPHON_CLUSTER16
    if (t == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(barrier) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (routes) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
                         "r"(uint32_t(kExperts * sizeof(float)))
                         : "memory");
        }
    }
    // Every block arrives now and waits before its first remote store, so the routing
    // blocks' barriers are ready by then.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif

    // w[j], w[8 + j]: expert 8 rank + j's elements of virtual warp `warp`.
    float4 w[2 * kClusterRouterWarps];
#pragma unroll
    for (int j = 0; j < kClusterRouterWarps; ++j) {
        const auto* row =
            reinterpret_cast<const float4*>(router + size_t(int(rank) * kClusterRouterWarps + j) * kHidden);
        w[j] = row[lane + 32 * warp];
        w[kClusterRouterWarps + j] = row[lane + 32 * warp + kStepThreads];
    }
    const float b = routes && t < kExperts ? bias[t] : 0.f;
    pdl_trigger();
    pdl_wait();

    // A ladder of comparisons rather than a switch, whose jump table scripts/pdl_audit.py
    // cannot follow.
    float* my_sums = sums[warp];
    if (rows <= 4) {
        if (rows <= 2) {
            if (rows <= 1) {
                router_sums_rows<1>(w, x, lane, warp, my_sums);
            } else {
                router_sums_rows<2>(w, x, lane, warp, my_sums);
            }
        } else if (rows <= 3) {
            router_sums_rows<3>(w, x, lane, warp, my_sums);
        } else {
            router_sums_rows<4>(w, x, lane, warp, my_sums);
        }
    } else if (rows <= 6) {
        if (rows <= 5) {
            router_sums_rows<5>(w, x, lane, warp, my_sums);
        } else {
            router_sums_rows<6>(w, x, lane, warp, my_sums);
        }
    } else if (rows <= 7) {
        router_sums_rows<7>(w, x, lane, warp, my_sums);
    } else {
        router_sums_rows<8>(w, x, lane, warp, my_sums);
    }
    __syncthreads();
    if (t < kClusterRouterWarps * rows) {
        float total = 0.f;
#pragma unroll
        for (int v = 0; v < kStepWarps; ++v) {
            total += sums[v][t];
        }
        mine[t / kClusterRouterWarps][t % kClusterRouterWarps] = total;
    }
    __syncthreads();
#if !SIPHON_CLUSTER16
    if (t < 2 * rows) {
        const int r = t / 2;
        const int q = t % 2;
        const float4 v = reinterpret_cast<const float4*>(mine[r])[q];
        router_mail.send<4>(kClusterRouterBlocks, r, smem_addr(all + rank * kClusterRouterWarps + 4 * q), barrier,
                            {__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)});
    }
    if (!routes) {
        return;
    }
    router_mail.wait<true>(kClusterRouterBlocks, barrier, all, sizeof(all));
#else
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    // Thread 2 r + q sends this block's logits 4 q .. 4 q + 3 of row r to block r.
    if (t < 2 * rows) {
        const int r = t / 2;
        const int q = t % 2;
        const float4 v = reinterpret_cast<const float4*>(mine[r])[q];
        const uint32_t dst = cluster_addr(smem_addr(all + rank * kClusterRouterWarps + 4 * q), uint32_t(r));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(dst),
                     "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                     "r"(__float_as_uint(v.w)), "r"(cluster_addr(barrier, uint32_t(r)))
                     : "memory");
    }
    if (!routes) {
        return;
    }
    asm volatile(
        "{\n .reg .pred p;\n wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        " @!p bra wait;\n}" ::"r"(barrier)
        : "memory");
#endif

    // route_top8 on row `rank`'s gathered logits.
    const int r = int(rank);
    if (t < kExperts) {
        const float l = all[t];
        logits[r * kExperts + t] = l;
        // Metal's form of the sigmoid: exp of |x| cannot overflow to inf/inf.
        const float y = 1.f / (1.f + expf(fabsf(l)));
        score[t] = l < 0 ? y : 1.f - y;
        biased[t] = score[t] + b;
    }
    __syncthreads();
    if (t < 2 * kExperts) {
        const int me = t % kExperts;
        const int half = t / kExperts;
        const float my = biased[me];
        int rk = 0;
#pragma unroll 8
        for (int other = half * kExperts / 2; other < (half + 1) * kExperts / 2; ++other) {
            const float o = biased[other];
            rk += o > my || (o == my && other < me);
        }
        ranks[t] = rk;
    }
    __syncthreads();
    if (t < kExperts) {
        const int rk = ranks[t] + ranks[t + kExperts];
        if (rk < kTopK) {
            indices[r * kTopK + rk] = t;
            top[rk] = score[t];
        }
    }
    __syncthreads();
    if (t < kTopK) {
        finalize_top8(top, indices + r * kTopK, weights + r * kTopK, t, route_scale, max_k, min_k,
                      prune_threshold);
    }
}

namespace {

// Compact variant of `router_sums_rows<R>` for R = 1..2 (at most 16 sums = one 16-value
// butterfly): keeps every element of `v[16]` in registers (0-byte stack frame, 0 STL/LDL)
// while preserving exact `router_logit` FMA and warp_sum order.
__device__ __forceinline__ float warp_butterfly_transpose16(float (&v)[16]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int offset = 1 << s;
        const int half = 8 >> s;
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
        }
    }
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 16);
}

template <int R>
__device__ __forceinline__ void router_sums_rows_compact(const float4 (&w)[16],
                                                         const __nv_bfloat16* x, int lane, int vw,
                                                         float* sums) {
    static_assert(R == 1 || R == 2, "compact form handles 1..2 rows in one 16-value butterfly");
    constexpr int kSums = R * 8;
    float v[16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float xa[4], xb[4];
        const __nv_bfloat16* xr = x + size_t(r) * kHidden;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(xr + 4 * (lane + 32 * vw)), xa);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(xr + 4 * (lane + 32 * vw + kStepThreads)),
                      xb);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 a = w[j];
            const float4 b = w[8 + j];
            float acc = 0.f;
            acc = fmaf(a.x, xa[0], acc);
            acc = fmaf(a.y, xa[1], acc);
            acc = fmaf(a.z, xa[2], acc);
            acc = fmaf(a.w, xa[3], acc);
            acc = fmaf(b.x, xb[0], acc);
            acc = fmaf(b.y, xb[1], acc);
            acc = fmaf(b.z, xb[2], acc);
            acc = fmaf(b.w, xb[3], acc);
            v[8 * r + j] = acc;
        }
    }
#pragma unroll
    for (int k = kSums; k < 16; ++k) {
        v[k] = 0.f;
    }
    const float sum = warp_butterfly_transpose16(v);
    if (lane < 16) {
        const int i = int(__brev(unsigned(lane)) >> 28);
        if (i < kSums) {
            sums[i] = sum;
        }
    }
}

}  // namespace

// Zero-mailbox exact `router_logit` logits pass for `!SIPHON_CLUSTER16` GPUs (`sm_89` and
// non-GB202 Blackwell). Grid `(16, ceil(rows / rows_per_block), 1)`, block `288` threads (9 warps).
// Each CTA holds 8 experts' F32 router rows in registers (loaded before `pdl_wait()`), streams
// `rows_per_block` rows of `x` in 2-row chunks (0-byte stack, 0 spills, 2 CTAs/SM) with exact
// `router_logit` summation order, and writes `logits[row, 8*bx .. 8*bx+7]` directly to L2 for
// `moe_router_route_rows_2304(splits=0)`.
extern "C" __global__ void __launch_bounds__(kRowsRouterThreads, 2)
moe_router_step_logits_rows_2304(const __nv_bfloat16* x, int rows, int rows_per_block,
                                 const float* __restrict__ router, float* logits) {
    __shared__ float sums[kStepWarps][2 * kClusterRouterWarps];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int eb = int(blockIdx.x);
    const int row0 = int(blockIdx.y) * rows_per_block;
    const int count = min(rows - row0, rows_per_block);

    float4 w[2 * kClusterRouterWarps];
#pragma unroll
    for (int j = 0; j < kClusterRouterWarps; ++j) {
        const auto* row =
            reinterpret_cast<const float4*>(router + size_t(eb * kClusterRouterWarps + j) * kHidden);
        w[j] = row[lane + 32 * warp];
        w[kClusterRouterWarps + j] = row[lane + 32 * warp + kStepThreads];
    }
    pdl_trigger();
    pdl_wait();

    if (count <= 0) {
        return;
    }
    x += size_t(row0) * kHidden;
    logits += size_t(row0) * kExperts + eb * kClusterRouterWarps;
    float* my_sums = sums[warp];

    for (int off = 0; off < count; off += 2) {
        const int chunk = min(count - off, 2);
        const __nv_bfloat16* xc = x + size_t(off) * kHidden;
        if (chunk == 2) {
            router_sums_rows_compact<2>(w, xc, lane, warp, my_sums);
        } else {
            router_sums_rows_compact<1>(w, xc, lane, warp, my_sums);
        }
        __syncthreads();
        if (t < kClusterRouterWarps * chunk) {
            float total = 0.f;
#pragma unroll
            for (int v = 0; v < kStepWarps; ++v) {
                total += sums[v][t];
            }
            const int r = t / kClusterRouterWarps;
            const int j = t % kClusterRouterWarps;
            logits[size_t(off + r) * kExperts + j] = total;
        }
        if (off + 2 < count) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Depth attention for the rows of a chunk, in the order of depth_attention_step_2304
// rather than MLX's: thread t holds elements 4t.. and 4(t + 288).. of every row, and each
// sum runs per thread, then across each warp, then across the 9 warps in order. Results
// differ from depth_attention_fused_2304 by F32 rounding.
//
// One kernel per block count NB and query count NQ, so that each holds only the registers
// it needs. A block loads the queries once, then takes rows blockIdx.x,
// blockIdx.x + gridDim.x, and so on.
//
// Pointers to data that earlier kernels write are not __restrict__ here and in the router
// below: a const __restrict__ pointer lets nvcc load through the non-coherent path, and
// ptxas may move such loads above pdl_wait, before the data is written.
// ---------------------------------------------------------------------------

namespace {

// Sums v[0 .. V) across the warp, V a power of two: lane l gets the sum of v[l % V], in
// log2(V) + (5 - log2(V)) steps of xor shuffles.
template <int V>
__device__ __forceinline__ float warp_transpose_sum_n(float (&v)[V]) {
    static_assert(V >= 1 && V <= 32 && (V & (V - 1)) == 0, "V is a power of two up to 32");
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int half = V / 2; half >= 1; half /= 2) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, half);
        }
    }
    float s = v[0];
#pragma unroll
    for (int offset = V; offset < 32; offset *= 2) {
        s += __shfl_xor_sync(0xffffffffu, s, offset);
    }
    return s;
}

constexpr int kRowsThreads = 576;
constexpr int kRowsWarps = kRowsThreads / 32;
static_assert(kRowsThreads * 4 == kHidden, "one float4 per thread covers the row");

#if !SIPHON_SM89
// Vectorized 0-ULP bit-exact MXFP8 quantization of 4 floats (`2x cvt.rn.satfinite.e4m3x2.f32`).
__device__ __forceinline__ void quantize_vec4_mxfp8_fast(const float (&x)[4], int block32, int sub8,
                                                         bool paired, uint8_t* q_values_row,
                                                         uint8_t* q_scales_row) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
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
    if (sub8 == 0) {
        q_scales_row[block32] = uint8_t(exponent);
    }
    const uint32_t lo = uint32_t(__nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(x[0], inverse), __fmul_rn(x[1], inverse)), __NV_SATFINITE, __NV_E4M3));
    const uint32_t hi = uint32_t(__nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(x[2], inverse), __fmul_rn(x[3], inverse)), __NV_SATFINITE, __NV_E4M3));
    const int dst_w = paired ? ((sub8 & 1) * 4 + (sub8 >> 1)) : sub8;
    reinterpret_cast<uint32_t*>(q_values_row + size_t(block32) * 32)[dst_w] = lo | (hi << 16);
}
#endif

__device__ __forceinline__ void load4_cs(const float* p, float (&v)[4]) {
    const float4 a = __ldcs(reinterpret_cast<const float4*>(p));
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
}

__device__ __forceinline__ void load4_cs(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 packed = __ldcs(reinterpret_cast<const uint2*>(p));
    unpack_bf16x4(packed, v);
}

__device__ __forceinline__ void store4_state(float* p, float a, float b, float c, float d) {
    *reinterpret_cast<float4*>(p) = make_float4(a, b, c, d);
}

__device__ __forceinline__ void store4_state(__nv_bfloat16* p, float a, float b, float c, float d) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(a, b));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(c, d));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p) = packed;
}

template <int NB, int NQ, bool kQuant = false, typename StateT = float>
__device__ __forceinline__ void
depth_attention_rows(const StateT* blocks, int block_stride, const float* partial_f32,
                     const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,
                     const float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,
                     const unsigned long long* conv_states, int rows_per_seq,
                     StateT* normed_partial, const float* __restrict__ queries, StateT* out, float* probs,
                     __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3,
                     int dst_stride,
                     const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,
                     const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3,
                     float eps, float scale, int batch_count, int probs_batch, int dst_batch,
                     uint8_t* q_val0 = nullptr, uint8_t* q_val1 = nullptr, uint8_t* q_val2 = nullptr,
                     uint8_t* q_val3 = nullptr, uint8_t* q_scl0 = nullptr, uint8_t* q_scl1 = nullptr,
                     uint8_t* q_scl2 = nullptr, uint8_t* q_scl3 = nullptr, float* q_out0 = nullptr,
                     float* q_out1 = nullptr, float* q_out2 = nullptr, float* q_out3 = nullptr,
                     int q_mode = 0) {
    constexpr int kCandidates = NB + 1;
    // Per-query slot width in warp reduction: NB + 1 candidates + 1 squares slot (query 0).
    constexpr int kSlotStride = NB <= 2 ? 4 : 8;
    constexpr int kRedSlots = NQ * kSlotStride;
    static_assert(NB + 2 <= kSlotStride, "candidates and squares fit one query slot");
    static_assert(kRedSlots <= 32, "all query slots fit one warp");
    __shared__ float red[kRowsWarps][kRedSlots];
    __shared__ float red_norm[NQ][kRowsWarps];
    __shared__ float red_amax[kQuant ? kRowsWarps : 1];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int c = 4 * t;
    // 2D grid (batch_count, rows): adjacent blocks in x cover the same row across query sets,
    // sharing `blocks[row]` and `partial[row]` in L2 when batch_count > 1, with no division
    // or branch before `pdl_wait`.
    const int row = int(blockIdx.y);
    const size_t batch = size_t(blockIdx.x);
    queries += batch * NQ * kHidden;

    // Query 0 first: read-only weight, safe before pdl_wait; queries 1..NQ-1 hit L1.
    float q0[4];
    load4(queries + c, q0);
    pdl_trigger();
    // A branch keeps ptxas from placing the wait before the query load (see pdl.cuh).
    if (batch_count > 0) {
        pdl_wait();
    }

    if (probs != nullptr) {
        probs += batch * probs_batch;
    }
    __nv_bfloat16* const dst[kDests] = {
        dst0 != nullptr ? dst0 + batch * dst_batch : nullptr, dst1 != nullptr ? dst1 + batch * dst_batch : nullptr,
        dst2 != nullptr ? dst2 + batch * dst_batch : nullptr, dst3 != nullptr ? dst3 + batch * dst_batch : nullptr};
    const __nv_bfloat16* const weight[kDests] = {weight0, weight1, weight2, weight3};
    uint8_t* const q_val[kDests] = {q_val0, q_val1, q_val2, q_val3};
    uint8_t* const q_scl[kDests] = {q_scl0, q_scl1, q_scl2, q_scl3};
    float* const q_out[kDests] = {q_out0, q_out1, q_out2, q_out3};
    unsigned normed_rows = 0;
#pragma unroll
    for (int k = 0; k < kDests; ++k) {
        if (dst[k] != nullptr || (kQuant && q_val[k] != nullptr)) {
            normed_rows |= 1u << min(k, NQ - 1);
        }
    }

    const size_t at = size_t(row) * kHidden;
    float s[NB][4];
    // For single-query prefill steps (NQ == 1, batch_count == 1), the next kernel is a GEMM
    // that does not read `blocks`; streaming loads (`L2::evict_first`) keep the outputs
    // (`q_val`, `dst`, `residual`, `normed_partial`) pinned in L2.
    const bool stream_blocks = (NQ == 1) && (batch_count == 1);
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        if (stream_blocks) {
            load4_cs(blocks + size_t(i) * block_stride + at + c, s[i]);
        } else {
            load4(blocks + size_t(i) * block_stride + at + c, s[i]);
        }
    }
    float p[4];
    const bool conv_mode = mode == kPartialConvResidual || mode == kPartialConvResidualBatch;
    if (conv_mode) {
        // short_conv_residual_rows_2304 / conv_residual_batch_2304 for this row, streamed
        // one tap at a time to keep register count low while preserving bit-exact rounding.
        const bool batched = mode == kPartialConvResidualBatch;
        const int seq = batched ? row / rows_per_seq : 0;
        const int local = batched ? row % rows_per_seq : row;
        const int first = batched ? seq * rows_per_seq : 0;
        const float* row_state =
            batched ? reinterpret_cast<const float*>(conv_states[size_t(seq) * kBatchStateWords + 4]) : conv_state;
        const uint4* wp = reinterpret_cast<const uint4*>(conv_weight + 4 * c);
        const uint4 taps_arr[2] = {wp[0], wp[1]};
        const auto* w = reinterpret_cast<const __nv_bfloat16*>(taps_arr);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float x_cur[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float wrow[4];
            const int r = local - 3 + k;
            if (r >= 0) {
                load4(partial_bf16 + size_t(first + r) * kHidden + c, wrow);
            } else {
                load4(row_state + size_t(3 + r) * kHidden + c, wrow);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    wrow[e] = round_to_bf16(wrow[e]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[e] = __fadd_rn(acc[e], __fmul_rn(wrow[e], __bfloat162float(w[4 * e + k])));
                if (k == 3) {
                    x_cur[e] = wrow[e];
                }
            }
        }
        float hid[4];
        if (conv_hidden != nullptr) {
            load4_cs(conv_hidden + at + c, hid);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float y = round_to_bf16(div_short_conv(__fadd_rn(round_to_bf16(acc[e]), x_cur[e])));
            p[e] = conv_hidden != nullptr ? __fadd_rn(hid[e], y) : y;
        }
        *reinterpret_cast<float4*>(residual + at + c) = make_float4(p[0], p[1], p[2], p[3]);
    } else if (mode == kPartialBf16 || mode == kPartialNormalizedBf16) {
        load4(partial_bf16 + at + c, p);
    } else {
        load4(partial_f32 + at + c, p);
    }

    const bool partial_normalized = mode == kPartialNormalized || mode == kPartialNormalizedBf16;
    // First reduction: one query at a time into red[warp][j * kSlotStride + 0..kSlotStride-1],
    // with the partial's sum of squares at j = 0, slot NB + 1.
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        float qj[4];
        if (j == 0) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                qj[e] = q0[e];
            }
        } else {
            load4(queries + size_t(j) * kHidden + c, qj);
        }
        float v[kSlotStride];
#pragma unroll
        for (int k = 0; k < kSlotStride; ++k) {
            v[k] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(s[i][e], qj[e], acc);
            }
            v[i] = acc;
        }
        {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(p[e], qj[e], acc);
            }
            v[NB] = acc;
        }
        if (j == 0 && !partial_normalized) {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(p[e], p[e], acc);
            }
            v[NB + 1] = acc;
        }
        const float ws = warp_transpose_sum_n<kSlotStride>(v);
        if (lane < kSlotStride) {
            red[warp][j * kSlotStride + lane] = ws;
        }
    }
    __syncthreads();

    float total = 0.f;
    if (lane < kRedSlots) {
#pragma unroll
        for (int w = 0; w < kRowsWarps; ++w) {
            total += red[w][lane];
        }
    }
    const float squares = __shfl_sync(0xffffffffu, total, NB + 1);
    const float inv_p = partial_normalized ? 1.f : inv_rms_f32(squares, eps);

    // Softmax over each query's candidates: lane j * kSlotStride + i holds candidate i of
    // query j, so XOR offsets < kSlotStride stay strictly within each query's lane group.
    const int qj = lane / kSlotStride;
    const int ci = lane % kSlotStride;
    const bool valid = qj < NQ && ci <= NB;
    const float logit = valid ? (ci == NB ? total * inv_p : total) * scale : -INFINITY;
    float mx = logit;
#pragma unroll
    for (int offset = 1; offset < kSlotStride; offset *= 2) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
    }
    const float ex = valid ? fast_exp(logit - mx) : 0.f;
    float z = ex;
#pragma unroll
    for (int offset = 1; offset < kSlotStride; offset *= 2) {
        z += __shfl_xor_sync(0xffffffffu, z, offset);
    }
    const float prob = valid ? ex / z : 0.f;

    // Output rows. The partial's scale folds into its weight.
    float o[NQ][4];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        float pr[kCandidates];
#pragma unroll
        for (int i = 0; i < kCandidates; ++i) {
            pr[i] = __shfl_sync(0xffffffffu, prob, j * kSlotStride + i);
        }
        const float pp = pr[NB] * inv_p;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                acc = fmaf(pr[i], s[i][e], acc);
            }
            o[j][e] = fmaf(pp, p[e], acc);
        }
        if (out != nullptr) {
            store4_state(out + (size_t(row) * NQ + j) * kHidden + c, o[j][0], o[j][1], o[j][2], o[j][3]);
        }
        if (probs != nullptr && t == 0) {
            float* pj = probs + (size_t(row) * NQ + j) * kCandidates;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                pj[i] = pr[i];
            }
            pj[NB] = pp;
        }
    }
    if (normed_partial != nullptr) {
        store4_state(normed_partial + at + c, p[0] * inv_p, p[1] * inv_p, p[2] * inv_p, p[3] * inv_p);
    }
    if (normed_rows == 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        if (normed_rows & (1u << j)) {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(o[j][e], o[j][e], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                red_norm[j][warp] = acc;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        if (!(normed_rows & (1u << j))) {
            continue;
        }
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kRowsWarps; ++w) {
            sum += red_norm[j][w];
        }
        const float inv = inv_rms_f32(sum, eps);
#pragma unroll
        for (int k = 0; k < kDests; ++k) {
            const bool want_q = kQuant && q_val[k] != nullptr;
            if ((dst[k] == nullptr && !want_q) || min(k, NQ - 1) != j) {
                continue;
            }
            float y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                y[e] = o[j][e] * inv;
            }
            if (weight[k] != nullptr) {
                float w[4];
                load4(weight[k] + c, w);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    y[e] *= w[e];
                }
            }
            if constexpr (kQuant) {
                uint2 pa;
                auto* ba = reinterpret_cast<__nv_bfloat16*>(&pa);
                float qa[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ba[e] = __float2bfloat16(y[e]);
                    qa[e] = __bfloat162float(ba[e]);
                }
                if (dst[k] != nullptr) {
                    *reinterpret_cast<uint2*>(dst[k] + size_t(row) * dst_stride + c) = pa;
                }
                if (want_q) {
                    if (q_mode == quant_epilogue::kQuantMxfp8 ||
                        q_mode == quant_epilogue::kQuantMxfp8Paired) {
                        const bool paired = q_mode == quant_epilogue::kQuantMxfp8Paired;
#if SIPHON_SM89
                        float local_max = fmaxf(fmaxf(fabsf(qa[0]), fabsf(qa[1])),
                                                fmaxf(fabsf(qa[2]), fabsf(qa[3])));
                        local_max = quant_epilogue::warp_max(local_max);
                        if (lane == 0) {
                            red_amax[warp] = local_max;
                        }
                        __syncthreads();
                        const float row_amax =
                            quant_epilogue::warp_max(lane < kRowsWarps ? red_amax[lane] : 0.f);
                        const float max_fp8 = paired ? 44.f
                                                     : (q_out[k] != nullptr
                                                            ? 448.f
                                                            : quant_epilogue::kSm89DenseFp8Max);
                        const float inv = row_amax > 0.f ? __fdiv_rn(max_fp8, row_amax) : 0.f;
                        if (t == 0) {
                            if (q_out[k] != nullptr) {
                                q_out[k][row] =
                                    row_amax > 0.f ? __fmul_rn(row_amax, 1.f / max_fp8) : 0.f;
                            } else {
                                reinterpret_cast<float*>(q_scl[k])[row] = row_amax / max_fp8;
                            }
                        }
                        uint8_t* qv = q_val[k] + size_t(row) * dst_stride;
                        quant_epilogue::quantize_vec4_fp8_per_row(qa, inv, t / 8, lane % 8, paired,
                                                                  qv);
                        __syncthreads();
#else
                        uint8_t* qv = q_val[k] + size_t(row) * dst_stride;
                        uint8_t* qs = q_scl[k] + size_t(row) * (dst_stride / 32);
                        quantize_vec4_mxfp8_fast(qa, t / 8, lane % 8, paired, qv, qs);
#endif
                    } else if (q_mode == quant_epilogue::kQuantNvfp4) {
                        float local_max = 0.f;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            local_max = fmaxf(local_max, fabsf(qa[e]));
                        }
                        local_max = quant_epilogue::warp_max(local_max);
                        if (lane == 0) {
                            red_amax[warp] = local_max;
                        }
                        __syncthreads();
                        float row_amax = 0.f;
#pragma unroll
                        for (int w = 0; w < kRowsWarps; ++w) {
                            row_amax = fmaxf(row_amax, red_amax[w]);
                        }
                        if (t == 0) {
                            q_out[k][row] = __fmul_rn(row_amax, 1.f / 1536.f);
                        }
                        uint8_t* qv = q_val[k] + size_t(row) * (kHidden / 2);
                        uint8_t* qs = q_scl[k] + size_t(row) * (kHidden / 16);
                        quant_epilogue::quantize_vec4_nvfp4(qa, row_amax, t / 4, lane % 4, qv, qs);
                        __syncthreads();
                    }
                }
            } else {
                store4(dst[k] + size_t(row) * dst_stride + c, y);
            }
        }
    }
}

}  // namespace

// depth_attention_rows_2304_<NB>_<NQ>: NB block states ([NB] runs of [rows, 2304],
// block_stride apart) and the partial attend for NQ queries, for each of `rows` rows.
// `mode` picks the partial as in depth_attention_step_2304; with kPartialConvResidual,
// partial_bf16 is the attention output [rows, 2304], conv_state ([3, 2304] F32, only
// read) holds the rows before the chunk, and each row's residual goes to `residual`.
// With kPartialConvResidualBatch, each sequence of `rows_per_seq` rows reads its
// post-attention conv state from word 4 of `conv_states` ([seqs * 6] device addresses).
// out is [rows, NQ, 2304]. probs, if not null, receives each output's weights
// ([rows, NQ, NB + 1]): out = fmaf(w_NB, partial, sum over i < NB of w_i * block_i, the
// products chained by fmaf in order from 0), with the partial as given, for kernels that
// rebuild an output from its candidates. Destination k receives output row
// min(k, NQ - 1) after an RMS norm, times weight_k if that is not null, as BF16 rows
// dst_stride apart.
//
// Grid is 2D (batch_count, rows): block (x, y) handles batch = x, row = y, so adjacent
// blocks in x share `blocks[row]` and `partial[row]` in L2. Batch b reads queries +
// b * NQ * 2304 and writes probs + b * probs_batch and dst_k + b * dst_batch. out,
// normed_partial and residual take one batch only.
#define DEPTH_ATTENTION_ROWS(NB, NQ)                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) depth_attention_rows_2304_##NB##_##NQ(       \
        const float* blocks, int block_stride, const float* partial_f32,                                       \
        const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,            \
        const float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,                             \
        const unsigned long long* conv_states, int rows_per_seq,                                                \
        float* normed_partial, const float* __restrict__ queries, float* out, float* probs,                     \
        __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3, int dst_stride,    \
        const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,                  \
        const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3, float eps,       \
        float scale, int batch_count, int probs_batch, int dst_batch) {                                        \
        depth_attention_rows<NB, NQ, false>(                                                                    \
            blocks, block_stride, partial_f32, partial_bf16, mode, conv_weight, conv_state, conv_hidden,        \
            residual, conv_states, rows_per_seq, normed_partial, queries, out, probs, dst0, dst1, dst2, dst3,   \
            dst_stride, weight0, weight1, weight2, weight3, eps, scale, batch_count, probs_batch, dst_batch);   \
    }

#define DEPTH_ATTENTION_ROWS_Q(NQ) \
    DEPTH_ATTENTION_ROWS(1, NQ)    \
    DEPTH_ATTENTION_ROWS(2, NQ)    \
    DEPTH_ATTENTION_ROWS(3, NQ)    \
    DEPTH_ATTENTION_ROWS(4, NQ)    \
    DEPTH_ATTENTION_ROWS(5, NQ)

DEPTH_ATTENTION_ROWS_Q(1)
DEPTH_ATTENTION_ROWS_Q(3)
DEPTH_ATTENTION_ROWS_Q(4)

// depth_attention_rows_quant_2304_<NB>_<NQ>: depth_attention_rows with fused MXFP8 / NVFP4
// quantization in the RMSNorm epilogue for up to 4 destinations (NQ = 1, 3 or 4), writing
// quantized activations directly from registers (at row stride `dst_stride` for MXFP8) and
// BF16 only when dst_k is non-null.
#define DEPTH_ATTENTION_ROWS_QUANT(NB, NQ)                                                                      \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) depth_attention_rows_quant_2304_##NB##_##NQ( \
        const float* blocks, int block_stride, const float* partial_f32,                                       \
        const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,            \
        const float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,                             \
        const unsigned long long* conv_states, int rows_per_seq,                                                \
        float* normed_partial, const float* __restrict__ queries, float* out, float* probs,                     \
        __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3, int dst_stride,    \
        const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,                  \
        const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3, float eps,       \
        float scale, int batch_count, int probs_batch, int dst_batch, uint8_t* q_val0, uint8_t* q_val1,        \
        uint8_t* q_val2, uint8_t* q_val3, uint8_t* q_scl0, uint8_t* q_scl1, uint8_t* q_scl2, uint8_t* q_scl3,  \
        float* q_out0, float* q_out1, float* q_out2, float* q_out3, int q_mode) {                              \
        depth_attention_rows<NB, NQ, true>(                                                                     \
            blocks, block_stride, partial_f32, partial_bf16, mode, conv_weight, conv_state, conv_hidden,        \
            residual, conv_states, rows_per_seq, normed_partial, queries, out, probs, dst0, dst1, dst2, dst3,   \
            dst_stride, weight0, weight1, weight2, weight3, eps, scale, batch_count, probs_batch, dst_batch,    \
            q_val0, q_val1, q_val2, q_val3, q_scl0, q_scl1, q_scl2, q_scl3, q_out0, q_out1, q_out2, q_out3,    \
            q_mode);                                                                                            \
    }

#define DEPTH_ATTENTION_ROWS_QUANT_Q(NQ) \
    DEPTH_ATTENTION_ROWS_QUANT(1, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT(2, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT(3, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT(4, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT(5, NQ)

DEPTH_ATTENTION_ROWS_QUANT_Q(1)
DEPTH_ATTENTION_ROWS_QUANT_Q(3)
DEPTH_ATTENTION_ROWS_QUANT_Q(4)

// Non-invariant prefill BF16-state variants: `blocks`, `normed_partial`, and `out` are BF16
// (halving inter-layer state DRAM/L2 traffic) while all dot products, softmax, weighted sums,
// and RMS norms accumulate in F32 in registers.
#define DEPTH_ATTENTION_ROWS_BF16(NB, NQ)                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) depth_attention_rows_bf16_2304_##NB##_##NQ(       \
        const __nv_bfloat16* blocks, int block_stride, const float* partial_f32,                                    \
        const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,                 \
        const float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,                                 \
        const unsigned long long* conv_states, int rows_per_seq,                                                    \
        __nv_bfloat16* normed_partial, const float* __restrict__ queries, __nv_bfloat16* out, float* probs,         \
        __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3, int dst_stride,         \
        const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,                       \
        const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3, float eps,            \
        float scale, int batch_count, int probs_batch, int dst_batch) {                                             \
        depth_attention_rows<NB, NQ, false, __nv_bfloat16>(                                                         \
            blocks, block_stride, partial_f32, partial_bf16, mode, conv_weight, conv_state, conv_hidden,            \
            residual, conv_states, rows_per_seq, normed_partial, queries, out, probs, dst0, dst1, dst2, dst3,       \
            dst_stride, weight0, weight1, weight2, weight3, eps, scale, batch_count, probs_batch, dst_batch);       \
    }

#define DEPTH_ATTENTION_ROWS_BF16_Q(NQ) \
    DEPTH_ATTENTION_ROWS_BF16(1, NQ)    \
    DEPTH_ATTENTION_ROWS_BF16(2, NQ)    \
    DEPTH_ATTENTION_ROWS_BF16(3, NQ)    \
    DEPTH_ATTENTION_ROWS_BF16(4, NQ)    \
    DEPTH_ATTENTION_ROWS_BF16(5, NQ)

DEPTH_ATTENTION_ROWS_BF16_Q(1)
DEPTH_ATTENTION_ROWS_BF16_Q(3)

#define DEPTH_ATTENTION_ROWS_QUANT_BF16(NB, NQ)                                                                      \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) depth_attention_rows_quant_bf16_2304_##NB##_##NQ( \
        const __nv_bfloat16* blocks, int block_stride, const float* partial_f32,                                    \
        const __nv_bfloat16* partial_bf16, int mode, const __nv_bfloat16* __restrict__ conv_weight,                 \
        const float* conv_state, const __nv_bfloat16* conv_hidden, float* residual,                                 \
        const unsigned long long* conv_states, int rows_per_seq,                                                    \
        __nv_bfloat16* normed_partial, const float* __restrict__ queries, __nv_bfloat16* out, float* probs,         \
        __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2, __nv_bfloat16* dst3, int dst_stride,         \
        const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,                       \
        const __nv_bfloat16* __restrict__ weight2, const __nv_bfloat16* __restrict__ weight3, float eps,            \
        float scale, int batch_count, int probs_batch, int dst_batch, uint8_t* q_val0, uint8_t* q_val1,             \
        uint8_t* q_val2, uint8_t* q_val3, uint8_t* q_scl0, uint8_t* q_scl1, uint8_t* q_scl2, uint8_t* q_scl3,       \
        float* q_out0, float* q_out1, float* q_out2, float* q_out3, int q_mode) {                                   \
        depth_attention_rows<NB, NQ, true, __nv_bfloat16>(                                                          \
            blocks, block_stride, partial_f32, partial_bf16, mode, conv_weight, conv_state, conv_hidden,            \
            residual, conv_states, rows_per_seq, normed_partial, queries, out, probs, dst0, dst1, dst2, dst3,       \
            dst_stride, weight0, weight1, weight2, weight3, eps, scale, batch_count, probs_batch, dst_batch,        \
            q_val0, q_val1, q_val2, q_val3, q_scl0, q_scl1, q_scl2, q_scl3, q_out0, q_out1, q_out2, q_out3,         \
            q_mode);                                                                                                \
    }

#define DEPTH_ATTENTION_ROWS_QUANT_BF16_Q(NQ) \
    DEPTH_ATTENTION_ROWS_QUANT_BF16(1, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT_BF16(2, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT_BF16(3, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT_BF16(4, NQ)    \
    DEPTH_ATTENTION_ROWS_QUANT_BF16(5, NQ)

DEPTH_ATTENTION_ROWS_QUANT_BF16_Q(1)
DEPTH_ATTENTION_ROWS_QUANT_BF16_Q(3)
DEPTH_ATTENTION_ROWS_QUANT_BF16_Q(4)

// ---------------------------------------------------------------------------
// Linearized message-bank precompute for non-invariant BF16 prefill:
//   x_m[l, s, r] = inv_rms[l, s, r] * sum_c p[l, s, r, c] * cand[c, r]
//   W_down_R[l, s] @ x_m = sum_c (p * inv_rms) * (W_down_R[l, s] @ cand[c])
// Reads `bank` + `bank_normed` once per pass instead of once per layer/visit.
// ---------------------------------------------------------------------------

namespace {

template <int NB>
__device__ __forceinline__ void
message_bank_quant_gram_bf16_impl(const __nv_bfloat16* blocks, int block_stride,
                                  const __nv_bfloat16* bank_normed, uint8_t* q_values,
                                  uint8_t* q_scales, float* gram, int rows) {
    constexpr int kC = NB + 1;
    static_assert(kC <= 4, "at most 4 candidates fit the 4x4 Gram matrix");
    __shared__ float red[kRowsWarps][16];
    const int row = int(blockIdx.x);
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int col = 4 * t;
    pdl_trigger();
    if (rows > 0) {
        pdl_wait();
    }
    const size_t at = size_t(row) * kHidden;
    float cand[kC][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        load4(blocks + size_t(i) * block_stride + at + col, cand[i]);
    }
    load4(bank_normed + at + col, cand[NB]);
#if SIPHON_SM89
    __shared__ float red_amax[kC][kRowsWarps];
#pragma unroll
    for (int i = 0; i < kC; ++i) {
        float m = fmaxf(fmaxf(fabsf(cand[i][0]), fabsf(cand[i][1])),
                        fmaxf(fabsf(cand[i][2]), fabsf(cand[i][3])));
        m = quant_epilogue::warp_max(m);
        if (lane == 0) {
            red_amax[i][warp] = m;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kC; ++i) {
        const float row_amax =
            quant_epilogue::warp_max(lane < kRowsWarps ? red_amax[i][lane] : 0.f);
        const float inv =
            row_amax > 0.f ? __fdiv_rn(quant_epilogue::kSm89DenseFp8Max, row_amax) : 0.f;
        if (t == 0) {
            reinterpret_cast<float*>(q_scales + size_t(i) * rows * (kHidden / 32))[row] =
                row_amax / quant_epilogue::kSm89DenseFp8Max;
        }
        uint8_t* qv = q_values + (size_t(i) * rows + row) * kHidden;
        quant_epilogue::quantize_vec4_fp8_per_row(cand[i], inv, t / 8, lane % 8, false, qv);
    }
#else
#pragma unroll
    for (int i = 0; i < kC; ++i) {
        uint8_t* qv = q_values + (size_t(i) * rows + row) * kHidden;
        uint8_t* qs = q_scales + (size_t(i) * rows + row) * (kHidden / 32);
        quantize_vec4_mxfp8_fast(cand[i], t / 8, lane % 8, false, qv, qs);
    }
#endif
    float v[16] = {};
#pragma unroll
    for (int i = 0; i < kC; ++i) {
#pragma unroll
        for (int j = 0; j < kC; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(cand[i][e], cand[j][e], acc);
            }
            v[i * 4 + j] = acc;
        }
    }
    const float ws = warp_transpose_sum_n<16>(v);
    if (lane < 16) {
        red[warp][lane] = ws;
    }
    __syncthreads();
    if (t < 16) {
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < kRowsWarps; ++w) {
            total += red[w][t];
        }
        gram[size_t(row) * 16 + t] = total;
    }
}

__device__ __forceinline__ void router_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(router_smem_addr(p)));
}

template <int NB>
__device__ __forceinline__ void
message_bank_probs_bf16_impl(const __nv_bfloat16* blocks, int block_stride,
                             const __nv_bfloat16* bank_normed, const float* __restrict__ queries,
                             const float* gram, float* probs, float* norm_probs, int rows,
                             int num_queries, float eps, float scale) {
    constexpr int kC = NB + 1;
    constexpr int kBm = 16;
    constexpr int kBn = 48;
    constexpr int kBk = 32;
    constexpr int kTiles = kHidden / kBk;  // 72
    // Double-buffered swizzled 16-byte chunks (`c ^ ((r >> 1) & 3)`): 0-conflict ldmatrix.
    // Total SMEM for C=2: 2 * (2*16 + 48 + 48) * 64 = 16,384 bytes (fits 4+ CTAs/SM).
    __shared__ __align__(16) uint4 xs[2][kC][kBm][4];
    __shared__ __align__(16) uint4 ws_hi[2][kBn][4];
    __shared__ __align__(16) uint4 ws_lo[2][kBn][4];

    const int tid = threadIdx.x;  // 0..191 (6 warps)
    const int warp = tid >> 5;    // 0..5 (8 queries per warp -> 48 queries total)
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int r0 = int(blockIdx.x) * kBm;
    const int q0 = int(blockIdx.y) * kBn;

    // Query loader: 192 threads = 48 queries x 4 chunks of 8 F32 (2 float4s per thread).
    const int wq = tid >> 2;
    const int wc = tid & 3;
    const int wc_swz = wc ^ ((wq >> 1) & 3);
    const bool q_valid = (q0 + wq) < num_queries;
    const float* q_ptr = queries + size_t(q_valid ? q0 + wq : 0) * kHidden + wc * 8;

    // Candidate loader: threads 0..63 = 16 rows x 4 chunks of 8 BF16 (1 cp.async per candidate).
    const int xr = tid >> 2;
    const int xc = tid & 3;
    const int xc_swz = xc ^ ((xr >> 1) & 3);
    const bool x_loader = tid < (kBm * 4);
    const bool x_valid = x_loader && (r0 + xr) < rows;
    const int x_bytes = x_valid ? 16 : 0;
    const size_t x_row_off = size_t(x_valid ? r0 + xr : 0) * kHidden + xc * 8;

    auto load_q = [&](int k_off, float4& a0, float4& a1) {
        if (q_valid) {
            a0 = *reinterpret_cast<const float4*>(q_ptr + k_off);
            a1 = *reinterpret_cast<const float4*>(q_ptr + k_off + 4);
        } else {
            a0 = make_float4(0.f, 0.f, 0.f, 0.f);
            a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_q = [&](int buf, float4 a0, float4 a1) {
        uint4 h0, l0;
        split_f32x4_bf16x2(a0, h0.x, h0.y, l0.x, l0.y);
        split_f32x4_bf16x2(a1, h0.z, h0.w, l0.z, l0.w);
        ws_hi[buf][wq][wc_swz] = h0;
        ws_lo[buf][wq][wc_swz] = l0;
    };
    auto copy_x = [&](int buf, int k_off) {
        if (x_loader) {
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                router_cp16_z(&xs[buf][i][xr][xc_swz],
                              blocks + size_t(i) * block_stride + x_row_off + k_off, x_bytes);
            }
            router_cp16_z(&xs[buf][NB][xr][xc_swz], bank_normed + x_row_off + k_off, x_bytes);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Preload read-only queries stage 0 before pdl_wait(); candidate loads start after wait.
    float4 qa0, qa1;
    load_q(0, qa0, qa1);
    pdl_trigger();
    if (rows > 0) {
        pdl_wait();
    }
    copy_x(0, 0);
    store_q(0, qa0, qa1);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[kC][4] = {};
    const int ar = lane & 15;
    const int nr = 8 * warp + (lane & 7);
    for (int tile = 0; tile < kTiles; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < kTiles) {
            const int next_k = (tile + 1) * kBk;
            copy_x(buf ^ 1, next_k);
            load_q(next_k, qa0, qa1);
        }

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int nc = (2 * kh + ((lane >> 3) & 1)) ^ ((nr >> 1) & 3);
            uint32_t bh0, bh1, bl0, bl1;
            router_ldmatrix_x2(bh0, bh1, &ws_hi[buf][nr][nc]);
            router_ldmatrix_x2(bl0, bl1, &ws_lo[buf][nr][nc]);
            const int ac = (2 * kh + (lane >> 4)) ^ ((ar >> 1) & 3);
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                uint32_t a[4];
                router_ldmatrix_x4(a, &xs[buf][c][ar][ac]);
                mma_bf16_16816(acc[c], a, bh0, bh1);
                mma_bf16_16816(acc[c], a, bl0, bl1);
            }
        }

        if (tile + 1 < kTiles) {
            store_q(buf ^ 1, qa0, qa1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    // Each thread holds all C logits for 2 rows (`r0 + g`, `r0 + g + 8`) x 2 queries (`8*warp + 2*t + {0,1}`).
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = r0 + g + 8 * half;
        if (row >= rows) {
            continue;
        }
        const float* g_row = gram + size_t(row) * 16;
        float g_mat[kC][kC];
#pragma unroll
        for (int i = 0; i < kC; ++i) {
#pragma unroll
            for (int j = 0; j < kC; ++j) {
                g_mat[i][j] = g_row[i * 4 + j];
            }
        }
#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int q_idx = q0 + 8 * warp + 2 * t + qi;
            if (q_idx >= num_queries) {
                continue;
            }
            float logits[kC];
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                logits[c] = acc[c][2 * half + qi] * scale;
                mx = fmaxf(mx, logits[c]);
            }
            float ex[kC];
            float z = 0.f;
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                ex[c] = fast_exp(logits[c] - mx);
                z += ex[c];
            }
            float p[kC];
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                p[c] = ex[c] / z;
            }
            const int layer = q_idx / 4;
            const int slot = q_idx % 4;
            float* dst_p = probs + (size_t(layer) * rows + row) * (4 * kC) + slot * kC;
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                dst_p[c] = p[c];
            }
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kC; ++i) {
#pragma unroll
                for (int j = 0; j < kC; ++j) {
                    ss = fmaf(p[i] * p[j], g_mat[i][j], ss);
                }
            }
            const float inv = inv_rms_f32(ss, eps);
            float* dst_np = norm_probs + (size_t(q_idx) * rows + row) * kC;
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                dst_np[c] = p[c] * inv;
            }
        }
    }
}

}  // namespace

#define MESSAGE_BANK_LINEAR_KERNELS(NB)                                                                        \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) message_bank_quant_gram_bf16_2304_##NB(     \
        const __nv_bfloat16* blocks, int block_stride, const __nv_bfloat16* bank_normed, uint8_t* q_values,    \
        uint8_t* q_scales, float* gram, int rows) {                                                            \
        message_bank_quant_gram_bf16_impl<NB>(blocks, block_stride, bank_normed, q_values, q_scales, gram,     \
                                              rows);                                                           \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(192, 2) message_bank_probs_bf16_2304_##NB(                    \
        const __nv_bfloat16* blocks, int block_stride, const __nv_bfloat16* bank_normed,                       \
        const float* __restrict__ queries, const float* gram, float* probs, float* norm_probs, int rows,       \
        int num_queries, float eps, float scale) {                                                             \
        message_bank_probs_bf16_impl<NB>(blocks, block_stride, bank_normed, queries, gram, probs, norm_probs,  \
                                         rows, num_queries, eps, scale);                                       \
    }

MESSAGE_BANK_LINEAR_KERNELS(1)
MESSAGE_BANK_LINEAR_KERNELS(2)
MESSAGE_BANK_LINEAR_KERNELS(3)

extern "C" __global__ void __launch_bounds__(256)
message_bank_combine_down_bf16(const __nv_bfloat16* cand_down, const float* norm_probs, __nv_bfloat16* out,
                               int total_rows, int c_count) {
    pdl_trigger();
    if (total_rows > 0) {
        pdl_wait();
    }
    const int tid = threadIdx.x;
    const int r = int(blockIdx.x) * 32 + tid / 8;
    const int d8 = (tid % 8) * 8;
    if (r >= total_rows) {
        return;
    }
    float acc[8] = {};
    const float* w_row = norm_probs + size_t(r) * c_count;
    for (int c = 0; c < c_count; ++c) {
        const float w = w_row[c];
        const uint4 packed =
            *reinterpret_cast<const uint4*>(cand_down + (size_t(c) * total_rows + r) * 64 + d8);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
        acc[0] = fmaf(w, p0.x, acc[0]);
        acc[1] = fmaf(w, p0.y, acc[1]);
        acc[2] = fmaf(w, p1.x, acc[2]);
        acc[3] = fmaf(w, p1.y, acc[3]);
        acc[4] = fmaf(w, p2.x, acc[4]);
        acc[5] = fmaf(w, p2.y, acc[5]);
        acc[6] = fmaf(w, p3.x, acc[6]);
        acc[7] = fmaf(w, p3.y, acc[7]);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&b0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&b1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&b2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(out + size_t(r) * 64 + d8) = out_v;
}
