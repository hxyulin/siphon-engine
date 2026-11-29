// Kernels of the DSpark draft (`mtp.safetensors`), following the numerics of vLLM's
// draft (`models/inkling2/nvidia/dspark.py` and `ops/dspark.py`) and of
// `reference/dspark.py`:
// - RMSNorms sum squares in F32 and round once to BF16. The fused add-norm stores
//   the residual sum rounded to BF16 but normalizes the unrounded F32 sum.
// - The per-head Q and K norms round to BF16 before RoPE. RoPE is NeoX style (first
//   half against second half) in F32 with theta 1e6, and rounds once.
// - `silu(gate) * up` runs in F32 and rounds once.
// - The Markov gate rounds every operation to BF16, and the logits are
//   bf16(30 tanh(bf16(base + bias) / 30)) with bias = bf16(fold_bias + fold_weight z).
// The products themselves run through the GEMM and GEMV kernels of linear.cu.
//
// Unlike the target's kernels these do not copy MLX's summation order: the draft is
// checked against the reference within its BF16 noise, not bit for bit.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstdint>

#include "pdl.cuh"
#include "race.cuh"

namespace {

constexpr int kHidden = 2304;
constexpr int kHeadDim = 128;
constexpr int kHalf = kHeadDim / 2;
constexpr int kKvHeads = 8;
constexpr int kGroup = 3;  // query heads per KV head
constexpr int kBlock = 8;  // rows of a draft block
constexpr int kTaps = 4;
constexpr int kRank = 256;
constexpr int kRowThreads = 256;
constexpr int kRowVec = kHidden / kRowThreads;  // 9 elements per thread, strided
static_assert(kHidden % kRowThreads == 0, "rows split evenly over the threads");

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Sum over a block of `kRowThreads` threads, returned to every thread.
__device__ float block_sum(float v) {
    __shared__ float partial[kRowThreads / 32];
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) {
        partial[threadIdx.x / 32] = v;
    }
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kRowThreads / 32; ++w) {
        total += partial[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float inv_rms(float sum_squares, int n, float eps) {
    return 1.f / sqrtf(sum_squares / static_cast<float>(n) + eps);
}

// Writes bf16(v * inv_rms(v) * w) for one 2304-wide row held as 9 values per thread, with
// preloaded weights `w`.
__device__ void store_normed_row_w(const float (&v)[kRowVec], const float (&w)[kRowVec],
                                   __nv_bfloat16* out, float eps) {
    float squares = 0.f;
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        squares = fmaf(v[i], v[i], squares);
    }
    const float inv = inv_rms(block_sum(squares), kHidden, eps);
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        out[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v[i], inv), w[i]));
    }
}

// Writes bf16(v * inv_rms(v) * weight) for one 2304-wide row held as 9 values per thread.
__device__ void store_normed_row(const float (&v)[kRowVec], const __nv_bfloat16* weight,
                                 __nv_bfloat16* out, float eps) {
    float w[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        w[i] = bf(weight[threadIdx.x + i * kRowThreads]);
    }
    store_normed_row_w(v, w, out, eps);
}

// Copies one 2304-wide BF16 row across `kRowThreads` threads, using 16-byte loads/stores
// when both pointers are 16-byte aligned.
__device__ __forceinline__ void copy_hidden_row(const __nv_bfloat16* src, __nv_bfloat16* dst) {
    static_assert(kHidden % 8 == 0, "hidden divides uint4");
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) {
        constexpr int kVec = kHidden / 8;
        const auto* s = reinterpret_cast<const uint4*>(src);
        auto* d = reinterpret_cast<uint4*>(dst);
        for (int c = threadIdx.x; c < kVec; c += kRowThreads) {
            d[c] = s[c];
        }
        return;
    }
    for (int c = threadIdx.x; c < kHidden; c += kRowThreads) {
        dst[c] = src[c];
    }
}

// The argmax rule of vLLM's `greedy_argmax`: NaN counts as -inf, ties go to the first index.
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) {
    a = isnan(a) ? -INFINITY : a;
    b = isnan(b) ? -INFINITY : b;
    return a > b || (a == b && ia < ib);
}

}  // namespace

namespace {

// One row of draft_mix_rms_norm: x is BF16 [4, 2304], out BF16 [2304].
__device__ void mix_row(const __nv_bfloat16* x, const float* alpha, const __nv_bfloat16* weight,
                        __nv_bfloat16* out, float eps) {
    float a[kTaps];
#pragma unroll
    for (int j = 0; j < kTaps; ++j) {
        a[j] = alpha[j];
    }
    float v[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < kTaps; ++j) {
            m = fmaf(bf(x[j * kHidden + c]), a[j], m);
        }
        v[i] = m;
    }
    store_normed_row(v, weight, out, eps);
}

}  // namespace

// out[r] = rms_norm(sum_j alpha[j] * taps[r, j]; weight) for taps BF16 [rows, 4, 2304]:
// the draft's softmax mix of the four target features. One block per row.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_mix_rms_norm(const __nv_bfloat16* taps, const float* alpha, const __nv_bfloat16* weight,
                   __nv_bfloat16* out, float eps) {
    const size_t row = blockIdx.x;
    mix_row(taps + row * kTaps * kHidden, alpha, weight, out + row * kHidden, eps);
}

// For each row of [rows, 2304] BF16 matrices: sum = residual + x in F32,
// residual = bf16(sum), out = rms_norm(sum; weight). With x null, the residual is only
// read and normalized.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_add_rms_norm(const __nv_bfloat16* x, __nv_bfloat16* residual,
                   const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* out, float eps) {
    float w[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        w[i] = bf(weight[threadIdx.x + i * kRowThreads]);
    }
    if (residual != nullptr) {
        pdl_wait();
    }
    pdl_trigger();
    const size_t base = size_t(blockIdx.x) * kHidden;
    float v[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const size_t c = base + threadIdx.x + i * kRowThreads;
        v[i] = bf(residual[c]);
        if (x != nullptr) {
            v[i] = __fadd_rn(v[i], bf(x[c]));
            residual[c] = __float2bfloat16_rn(v[i]);
        }
    }
    store_normed_row_w(v, w, out + base, eps);
}

// The block's input rows, BF16 [8, 2304]: row 0 is rms_norm(embed[anchor]; embed_norm),
// the anchor's normalized target embedding, and rows 1 to 7 are mask_embed. One block
// per row. An anchor outside [0, vocab) gives a zero embedding.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_block_input(const int32_t* anchor, const __nv_bfloat16* __restrict__ embed, int32_t vocab,
                  const __nv_bfloat16* __restrict__ embed_norm,
                  const __nv_bfloat16* __restrict__ mask_embed, __nv_bfloat16* out, float eps) {
    __nv_bfloat16* row = out + size_t(blockIdx.x) * kHidden;
    if (blockIdx.x > 0) {
        __nv_bfloat16 m[kRowVec];
#pragma unroll
        for (int i = 0; i < kRowVec; ++i) {
            m[i] = mask_embed[threadIdx.x + i * kRowThreads];
        }
        if (anchor != nullptr) {
            pdl_wait();
        }
        pdl_trigger();
#pragma unroll
        for (int i = 0; i < kRowVec; ++i) {
            row[threadIdx.x + i * kRowThreads] = m[i];
        }
        return;
    }
    float w[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        w[i] = bf(embed_norm[threadIdx.x + i * kRowThreads]);
    }
    if (anchor != nullptr) {
        pdl_wait();
    }
    pdl_trigger();
    const int32_t id = *anchor;
    const bool valid = id >= 0 && id < vocab;
    float v[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        v[i] = valid ? bf(embed[size_t(id) * kHidden + c]) : 0.f;
    }
    store_normed_row_w(v, w, row, eps);
}

namespace {

// RoPE arithmetic of norm_rope_head, as `Rope` in src/ops/draft.rs.
constexpr int kRopeF32 = 0;                         // F32 cosine and sine, F32 arithmetic
[[maybe_unused]] constexpr int kRopeBf16Table = 1;  // BF16 cosine and sine, F32 arithmetic
constexpr int kRopeBf16Ops = 2;                     // BF16 cosine and sine, every product and sum rounded

// Stores x rounded to BF16, or for an E4M3 cache then rounded to the nearest E4M3 value,
// ties to even, as the target's kv_append_fp8 rounds its BF16 keys and values.
__device__ __forceinline__ void put(__nv_bfloat16* out, float x) { *out = __float2bfloat16_rn(x); }
__device__ __forceinline__ void put(uint8_t* out, float x) {
    *out = uint8_t(__nv_cvt_float_to_fp8(round_bf16(x), __NV_SATFINITE, __NV_E4M3));
}

// Per-head RMSNorm of the 128 values at `in` with `weight`, rounded to BF16, then NeoX
// RoPE at `position`, written to `out`, which may equal `in`. A block of 64 threads:
// thread i rotates elements i and i + 64. With kRopeBf16Table the cosine and sine are
// rounded to BF16 first, as a BF16 RoPE table holds them (the 2DSD runner's DFlash
// draft, and Transformers' Qwen3 rotary embedding it was trained with). kRopeBf16Ops
// also rounds each product and the sum to BF16, as BF16 tensor arithmetic does
// (SGLang's table_qk_norm_rope with a BF16 table, and Transformers in BF16).
template <typename Out>
__device__ void norm_rope_head(const __nv_bfloat16* in, Out* out, const __nv_bfloat16* weight,
                               const float* inv_freq, int32_t position, float eps,
                               int rope = kRopeF32) {
    __shared__ float partial[kHalf / 32];
    const int i = threadIdx.x;
    const float x1 = bf(in[i]);
    const float x2 = bf(in[i + kHalf]);
    const float s = warp_sum(fmaf(x1, x1, x2 * x2));
    if (i % 32 == 0) {
        partial[i / 32] = s;
    }
    __syncthreads();
    const float inv = inv_rms(partial[0] + partial[1], kHeadDim, eps);
    const float n1 = round_bf16(__fmul_rn(__fmul_rn(x1, inv), bf(weight[i])));
    const float n2 = round_bf16(__fmul_rn(__fmul_rn(x2, inv), bf(weight[i + kHalf])));
    float sin_f, cos_f;
    sincosf(__fmul_rn(static_cast<float>(position), inv_freq[i]), &sin_f, &cos_f);
    if (rope != kRopeF32) {
        sin_f = round_bf16(sin_f);
        cos_f = round_bf16(cos_f);
    }
    if (rope == kRopeBf16Ops) {
        put(out + i,
            __fsub_rn(round_bf16(__fmul_rn(n1, cos_f)), round_bf16(__fmul_rn(n2, sin_f))));
        put(out + i + kHalf,
            __fadd_rn(round_bf16(__fmul_rn(n2, cos_f)), round_bf16(__fmul_rn(n1, sin_f))));
        return;
    }
    put(out + i, __fsub_rn(__fmul_rn(n1, cos_f), __fmul_rn(n2, sin_f)));
    put(out + i + kHalf, __fadd_rn(__fmul_rn(n2, cos_f), __fmul_rn(n1, sin_f)));
}

// The key head at `k` through norm_rope_head into a cache row at `cache_k`, and the value
// head at `v` copied beside it into `cache_v`, as BF16 or, with `fp8`, as E4M3 of the
// BF16 values. One block of 64 threads.
__device__ void rope_store_head(const __nv_bfloat16* k, const __nv_bfloat16* v, void* cache_k,
                                void* cache_v, size_t dst, bool fp8,
                                const __nv_bfloat16* k_norm, const float* inv_freq,
                                int32_t position, float eps, int rope) {
    if (fp8) {
        norm_rope_head(k, static_cast<uint8_t*>(cache_k) + dst, k_norm, inv_freq, position, eps,
                       rope);
        for (int i = threadIdx.x; i < kHeadDim; i += kHalf) {
            put(static_cast<uint8_t*>(cache_v) + dst + i, bf(v[i]));
        }
        return;
    }
    norm_rope_head(k, static_cast<__nv_bfloat16*>(cache_k) + dst, k_norm, inv_freq, position, eps,
                   rope);
    for (int i = threadIdx.x; i < kHeadDim; i += kHalf) {
        static_cast<__nv_bfloat16*>(cache_v)[dst + i] = v[i];
    }
}

}  // namespace

// In place on the leading `heads` 128-wide heads of each row of x (row stride
// `row_stride` elements): per-head RMSNorm with `weight`, rounded to BF16, then NeoX
// RoPE at position `start + row`. inv_freq is F32 [64], theta^(-2i/128). `rope` picks
// the arithmetic (see norm_rope_head). Grid (rows, heads), 64 threads: thread i rotates
// elements i and i + 64.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_head_norm_rope(__nv_bfloat16* x, int32_t row_stride, const __nv_bfloat16* weight,
                     const float* inv_freq, int32_t start, float eps, int32_t rope) {
    __nv_bfloat16* head = x + size_t(blockIdx.x) * row_stride + blockIdx.y * kHeadDim;
    norm_rope_head(head, head, weight, inv_freq, start + static_cast<int32_t>(blockIdx.x), eps,
                   rope);
}

// 8 BF16 values as 8 E4M3 values, each rounded as `put` rounds it.
__device__ __forceinline__ uint2 bf16x8_to_e4m3(uint4 x) {
    const uint32_t w[4] = {x.x, x.y, x.z, x.w};
    uint32_t packed[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(__uint_as_float(w[2 * i] << 16), __uint_as_float(w[2 * i] & 0xffff0000u)),
            __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(__uint_as_float(w[2 * i + 1] << 16),
                        __uint_as_float(w[2 * i + 1] & 0xffff0000u)),
            __NV_SATFINITE, __NV_E4M3);
        packed[i] = (lo & 0xffffu) | (hi << 16);
    }
    return make_uint2(packed[0], packed[1]);
}

// Copies rows of keys and values (BF16 [rows, 1024] with row stride `row_stride`) into
// the caches ([slots, 1024], BF16, or E4M3 with `fp8`): row r goes to slot
// (start + r) mod slots. One block per row, 128 threads of 8 elements.
extern "C" __global__ void __launch_bounds__(128)
draft_store_kv(const __nv_bfloat16* k, const __nv_bfloat16* v, int32_t row_stride, void* cache_k,
               void* cache_v, int32_t start, int32_t slots, int32_t fp8) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    const size_t slot = size_t((start + static_cast<int32_t>(blockIdx.x)) % slots);
    const size_t src = size_t(blockIdx.x) * row_stride + threadIdx.x * 8;
    const size_t dst = slot * kWidth + threadIdx.x * 8;
    const uint4 kx = *reinterpret_cast<const uint4*>(k + src);
    const uint4 vx = *reinterpret_cast<const uint4*>(v + src);
    if (fp8 != 0) {
        *reinterpret_cast<uint2*>(static_cast<uint8_t*>(cache_k) + dst) = bf16x8_to_e4m3(kx);
        *reinterpret_cast<uint2*>(static_cast<uint8_t*>(cache_v) + dst) = bf16x8_to_e4m3(vx);
        return;
    }
    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(cache_k) + dst) = kx;
    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(cache_v) + dst) = vx;
}

namespace {

constexpr int kAttnThreads = kBlock * 32;     // one warp per block row
constexpr int kMaxGroup = 4;                  // query heads per KV head, at most
constexpr int kKeyChunk = 32;                 // one key per lane
constexpr int kMaxSplits = 128;               // MAX_ATTENTION_SPLITS in src/ops/draft.rs
constexpr int kMinKeysPerSplit = 128;         // MIN_KEYS_PER_SPLIT in src/ops/draft.rs
#if SIPHON_SM89
// On sm_89 (128 SMs, 2 CTAs/SM = 256 active CTAs), 128 keys/split gives 17 splits (136 CTAs,
// 1 wave) for DFlash 2's 2056-key window instead of 33 splits (264 CTAs, 2.06 waves).
constexpr int kG4MinKeysPerSplit = 128;       // G4_MIN_KEYS_PER_SPLIT in src/ops/draft.rs
#else
constexpr int kG4MinKeysPerSplit = 64;        // G4_MIN_KEYS_PER_SPLIT in src/ops/draft.rs
#endif
constexpr int kKeyStride = kHeadDim + 8;      // BF16 elements per key row in shared memory
// Dynamic shared memory of draft_attention with G query heads per KV head,
// attention_smem in src/ops/draft.rs.
constexpr int attention_smem(int group) {
    return 4 * kBlock * group * kHeadDim + 2 * 2 * kKeyChunk * kKeyStride +
           2 * 2 * kKeyChunk * kHeadDim + 16 * kBlock * kKeyChunk;
}
static_assert(attention_smem(kGroup) == 50176, "attention_smem in src/ops/draft.rs");
static_assert(attention_smem(kMaxGroup) == 54272, "attention_smem in src/ops/draft.rs");

// The keys of each split of a block attention over `keys` keys, as attention_splits in
// src/ops/draft.rs: a multiple of 32, at least `min_per_split`, capped to at most `max_splits`.
__device__ __forceinline__ int keys_per_split(int keys, int max_splits = kMaxSplits,
                                              int min_per_split = kMinKeysPerSplit) {
    const int per = max((keys + max_splits - 1) / max_splits, min_per_split);
    return (per + 31) / 32 * 32;
}

// The first key position and the key count of a block attention. With `control`
// ([start, rows, anchor], the round's inputs) the block sits at start + rows and a
// window of `window` positions (0: all) precedes it; otherwise `first` and `keys` hold.
__device__ __forceinline__ void attention_range(const int32_t* control, int32_t window,
                                                int32_t& first, int32_t& keys) {
    if (control != nullptr) {
        const int32_t position = control[0] + control[1];
        first = window > 0 ? max(position - window, 0) : 0;
        keys = position + kBlock - first;
    }
}

__device__ __forceinline__ float bf_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ void cp_async16(void* smem, const void* global) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(global) : "memory");
}

__device__ __forceinline__ void cp_async16_z(void* smem, const void* global, bool valid) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(global),
                 "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return uint32_t(a) | (uint32_t(b) << 16);
}

// Widens 16 E4M3 values to BF16, exactly, writing the low 8 BF16s to `out_lo` and the high
// 8 BF16s to `out_hi` (each 16-byte aligned; supports swizzled shared-memory chunks).
__device__ __forceinline__ void widen_e4m3x16_split(uint4 raw, __nv_bfloat16* out_lo,
                                                    __nv_bfloat16* out_hi) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t pairs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t two = (words[i / 2] >> (16 * (i % 2))) & 0xffffu;
        const float2 f = __half22float2(
            __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(two), __NV_E4M3)));
        pairs[i] = (__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xffff0000u);
    }
    *reinterpret_cast<uint4*>(out_lo) = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    *reinterpret_cast<uint4*>(out_hi) = make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

constexpr int kTcAttnThreads = 128;  // 4 warps = 2 query-halves x 2 K-warps
constexpr int kTcAttnSmem = 32768;   // K [2][32][128] + V [2][32][128] BF16, swizzled
static_assert(kTcAttnSmem == 2 * 2 * 32 * kHeadDim * sizeof(__nv_bfloat16),
              "TC attention shared memory size");

// Tensor-Core (m16n8k16 BF16) block attention for DFlash 2 (G = 4, 32 query rows per KV head).
// 4 warps (128 threads): warp 0/1 own K-chunk 0 (keys c0..c0+31) for Q rows 0..15 / 16..31;
// warp 2/3 own K-chunk 1 (keys c0+32..c0+63) for Q rows 0..15 / 16..31.
// Shared memory is 32 KiB (2 blocks/SM on sm_120a / sm_89).
template <bool FP8, bool kSingleSplit, bool kPdl, int kMinPerSplit = kMinKeysPerSplit>
__device__ __forceinline__ void attention_split_g4_tc(
    const __nv_bfloat16* q, const void* cache_k, const void* cache_v, int32_t slots,
    const int32_t* control, int32_t window, int32_t row_window, int32_t first, int32_t keys,
    float* partial_out, float* partial_stats, int32_t max_splits, __nv_bfloat16* direct_out) {
    constexpr int kG = kMaxGroup;
    constexpr int kQueryRows = kBlock * kG;  // 32
    constexpr int kWarpKeys = 32;
    constexpr int kStepKeys = 2 * kWarpKeys;  // 64 keys per iteration across 2 K-warps

    extern __shared__ __align__(16) unsigned char smem[];
    auto& ks = *reinterpret_cast<__nv_bfloat16 (*)[2][kWarpKeys][kHeadDim]>(smem);
    auto& vs = *reinterpret_cast<__nv_bfloat16 (*)[2][kWarpKeys][kHeadDim]>(
        smem + 2 * kWarpKeys * kHeadDim * sizeof(__nv_bfloat16));

    if constexpr (kPdl) {
        pdl_wait();
        pdl_trigger();
    }
    attention_range(control, window, first, keys);
    const int kv = blockIdx.x;
    int split = 0;
    int begin = 0;
    int end = keys;
    if constexpr (!kSingleSplit) {
        const int per_split = keys_per_split(keys, max_splits, kMinPerSplit);
        const int splits = (keys + per_split - 1) / per_split;
        split = blockIdx.y;
        if (split >= splits) {
            return;
        }
        begin = split * per_split;
        end = min(keys, begin + per_split);
    }

    const int t = threadIdx.x;
    const int warp = t / 32;
    const int lane = t % 32;
    const int q_half = warp & 1;   // 0: rows 0..15, 1: rows 16..31
    const int k_warp = warp >> 1;  // 0: keys 0..31, 1: keys 32..63
    const int g = lane / 4;        // 0..7
    const int u = lane % 4;        // 0..3
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    // Load this warp's 16 x 128 BF16 query tile directly into m16n8k16 A-fragments.
    const int r0 = q_half * 16 + g;
    const int r8 = r0 + 8;
    const __nv_bfloat16* qp0 =
        q + (size_t(r0 / kG) * kG * kKvHeads + kv * kG + (r0 % kG)) * kHeadDim;
    const __nv_bfloat16* qp8 =
        q + (size_t(r8 / kG) * kG * kKvHeads + kv * kG + (r8 % kG)) * kHeadDim;
    uint32_t qf[8][4];
#pragma unroll
    for (int ks_i = 0; ks_i < 8; ++ks_i) {
        qf[ks_i][0] = *reinterpret_cast<const uint32_t*>(qp0 + 16 * ks_i + 2 * u);
        qf[ks_i][1] = *reinterpret_cast<const uint32_t*>(qp8 + 16 * ks_i + 2 * u);
        qf[ks_i][2] = *reinterpret_cast<const uint32_t*>(qp0 + 16 * ks_i + 2 * u + 8);
        qf[ks_i][3] = *reinterpret_cast<const uint32_t*>(qp8 + 16 * ks_i + 2 * u + 8);
    }

    // Per-token sliding window lower bound for rows r0 and r8.
    int32_t row_first0 = INT32_MIN;
    int32_t row_first8 = INT32_MIN;
    if (control != nullptr && row_window > 0) {
        const int32_t base_pos = control[0] + control[1] - (row_window - 1);
        row_first0 = base_pos + (r0 / kG);
        row_first8 = base_pos + (r8 / kG);
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    }
    float row_max0 = -INFINITY, row_sum0 = 0.f;
    float row_max8 = -INFINITY, row_sum8 = 0.f;

    // Cooperative K/V loader: each 64-thread half (k_warp = 0 or 1) loads 32 keys x 128 dims
    // into ks[k_warp] and vs[k_warp] with 16-byte XOR swizzling (chunk ^ (key & 7)).
    const int tid_half = t & 63;
    const int ld_key = tid_half / 2;   // 0..31
    const int ld_side = tid_half & 1;  // 0: dims 0..63, 1: dims 64..127

    const int k_ld_row_base = (lane % 8) + 8 * (lane / 16);
    const int k_ld_chunk_sub = (lane / 8) & 1;
    const int v_ld_row_sub = (lane % 8) + 8 * ((lane / 8) & 1);
    const int v_ld_chunk_sub = lane / 16;

    for (int c0 = begin; c0 < end; c0 += kStepKeys) {
        const int base_key = c0 + k_warp * kWarpKeys;
        const int n_warp = max(0, min(kWarpKeys, end - base_key));
        const bool ld_valid = ld_key < n_warp;
        const size_t ld_slot = ld_valid ? size_t((first + base_key + ld_key) % slots) : 0;
        const size_t ld_head_off = (ld_slot * kKvHeads + kv) * kHeadDim;
        if constexpr (FP8) {
            const auto* ck = static_cast<const uint8_t*>(cache_k) + ld_head_off;
            const auto* cv = static_cast<const uint8_t*>(cache_v) + ld_head_off;
            const uint4 zero4 = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const int d16 = ld_side * 4 + q4;  // 0..7 (groups of 16 elements)
                const uint4 kr =
                    ld_valid ? *reinterpret_cast<const uint4*>(ck + d16 * 16) : zero4;
                const uint4 vr =
                    ld_valid ? *reinterpret_cast<const uint4*>(cv + d16 * 16) : zero4;
                const int c_lo = (2 * d16) ^ (ld_key & 7);
                const int c_hi = (2 * d16 + 1) ^ (ld_key & 7);
                widen_e4m3x16_split(kr, &ks[k_warp][ld_key][c_lo * 8],
                                    &ks[k_warp][ld_key][c_hi * 8]);
                widen_e4m3x16_split(vr, &vs[k_warp][ld_key][c_lo * 8],
                                    &vs[k_warp][ld_key][c_hi * 8]);
            }
        } else {
            const auto* ck = static_cast<const __nv_bfloat16*>(cache_k) + ld_head_off;
            const auto* cv = static_cast<const __nv_bfloat16*>(cache_v) + ld_head_off;
#pragma unroll
            for (int c8 = 0; c8 < 8; ++c8) {
                const int chunk = ld_side * 8 + c8;
                const int sw = chunk ^ (ld_key & 7);
                cp_async16_z(&ks[k_warp][ld_key][sw * 8], ck + chunk * 8, ld_valid);
                cp_async16_z(&vs[k_warp][ld_key][sw * 8], cv + chunk * 8, ld_valid);
            }
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncthreads();

        if (n_warp > 0) {
            // S = Q @ K^T: [16, 32] across 4 n-tiles of 8 keys.
            float s[4][4] = {};
#pragma unroll
            for (int ks_i = 0; ks_i < 8; ++ks_i) {
                const int k_chunk = 2 * ks_i + k_ld_chunk_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int m_row = nt2 * 16 + k_ld_row_base;
                    uint32_t kb[4];
                    ldmatrix_x4(kb, &ks[k_warp][m_row][(k_chunk ^ (m_row & 7)) * 8]);
                    mma_m16n8k16_bf16(s[2 * nt2], qf[ks_i][0], qf[ks_i][1], qf[ks_i][2],
                                      qf[ks_i][3], kb[0], kb[1]);
                    mma_m16n8k16_bf16(s[2 * nt2 + 1], qf[ks_i][0], qf[ks_i][1], qf[ks_i][2],
                                      qf[ks_i][3], kb[2], kb[3]);
                }
            }

            // Mask & online softmax across the 4 lanes sharing row r0 / r8 (lanes g*4 + 0..3).
            float m0 = -INFINITY;
            float m8 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = nt * 8 + 2 * u;
                const int k1 = k0 + 1;
                const int32_t p0 = first + base_key + k0;
                const int32_t p1 = first + base_key + k1;
                const bool v0_r0 = k0 < n_warp && p0 >= row_first0;
                const bool v1_r0 = k1 < n_warp && p1 >= row_first0;
                const bool v0_r8 = k0 < n_warp && p0 >= row_first8;
                const bool v1_r8 = k1 < n_warp && p1 >= row_first8;
                s[nt][0] = v0_r0 ? __fmul_rn(s[nt][0], scale) : -INFINITY;
                s[nt][1] = v1_r0 ? __fmul_rn(s[nt][1], scale) : -INFINITY;
                s[nt][2] = v0_r8 ? __fmul_rn(s[nt][2], scale) : -INFINITY;
                s[nt][3] = v1_r8 ? __fmul_rn(s[nt][3], scale) : -INFINITY;
                m0 = fmaxf(m0, fmaxf(s[nt][0], s[nt][1]));
                m8 = fmaxf(m8, fmaxf(s[nt][2], s[nt][3]));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 1));
            m8 = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 2));

            const float new_m0 = fmaxf(row_max0, m0);
            const float new_m8 = fmaxf(row_max8, m8);
            const float base0 = new_m0 == -INFINITY ? 0.f : new_m0;
            const float base8 = new_m8 == -INFINITY ? 0.f : new_m8;
            const float corr0 = row_max0 == -INFINITY ? 0.f : expf(__fsub_rn(row_max0, base0));
            const float corr8 = row_max8 == -INFINITY ? 0.f : expf(__fsub_rn(row_max8, base8));
            row_max0 = new_m0;
            row_max8 = new_m8;

            float sum0_loc = 0.f;
            float sum8_loc = 0.f;
            uint32_t pa[2][4];
            uint32_t pa_lo[2][4];
            auto pack_split = [](float a, float b, uint32_t& hi, uint32_t& lo) {
                const __nv_bfloat16 ah = __float2bfloat16_rn(a);
                const __nv_bfloat16 bh = __float2bfloat16_rn(b);
                const __nv_bfloat16 al = __float2bfloat16_rn(__fsub_rn(a, __bfloat162float(ah)));
                const __nv_bfloat16 bl = __float2bfloat16_rn(__fsub_rn(b, __bfloat162float(bh)));
                hi = uint32_t(__bfloat16_as_ushort(ah)) |
                     (uint32_t(__bfloat16_as_ushort(bh)) << 16);
                lo = uint32_t(__bfloat16_as_ushort(al)) |
                     (uint32_t(__bfloat16_as_ushort(bl)) << 16);
            };
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float p00 = s[nt][0] == -INFINITY ? 0.f : expf(__fsub_rn(s[nt][0], base0));
                const float p01 = s[nt][1] == -INFINITY ? 0.f : expf(__fsub_rn(s[nt][1], base0));
                const float p80 = s[nt][2] == -INFINITY ? 0.f : expf(__fsub_rn(s[nt][2], base8));
                const float p81 = s[nt][3] == -INFINITY ? 0.f : expf(__fsub_rn(s[nt][3], base8));
                sum0_loc += p00 + p01;
                sum8_loc += p80 + p81;
                const int kstep = nt >> 1;
                const int sub = nt & 1;
                pack_split(p00, p01, pa[kstep][2 * sub], pa_lo[kstep][2 * sub]);
                pack_split(p80, p81, pa[kstep][2 * sub + 1], pa_lo[kstep][2 * sub + 1]);
            }
            sum0_loc += __shfl_xor_sync(0xffffffffu, sum0_loc, 1);
            sum0_loc += __shfl_xor_sync(0xffffffffu, sum0_loc, 2);
            sum8_loc += __shfl_xor_sync(0xffffffffu, sum8_loc, 1);
            sum8_loc += __shfl_xor_sync(0xffffffffu, sum8_loc, 2);
            row_sum0 = fmaf(row_sum0, corr0, sum0_loc);
            row_sum8 = fmaf(row_sum8, corr8, sum8_loc);

            if (corr0 != 1.f || corr8 != 1.f) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o[i][0] *= corr0;
                    o[i][1] *= corr0;
                    o[i][2] *= corr8;
                    o[i][3] *= corr8;
                }
            }

            // O += (P_hi + P_lo) @ V: 16-bit mantissa accuracy on P while reusing vb[0..3].
#pragma unroll
            for (int kstep = 0; kstep < 2; ++kstep) {
                const int v_row = kstep * 16 + v_ld_row_sub;
                const int v_sw = v_row & 7;
#pragma unroll
                for (int nd2 = 0; nd2 < 8; ++nd2) {
                    const int v_chunk = 2 * nd2 + v_ld_chunk_sub;
                    uint32_t vb[4];
                    ldmatrix_x4_trans(vb, &vs[k_warp][v_row][(v_chunk ^ v_sw) * 8]);
                    mma_m16n8k16_bf16(o[2 * nd2], pa[kstep][0], pa[kstep][1], pa[kstep][2],
                                      pa[kstep][3], vb[0], vb[1]);
                    mma_m16n8k16_bf16(o[2 * nd2], pa_lo[kstep][0], pa_lo[kstep][1],
                                      pa_lo[kstep][2], pa_lo[kstep][3], vb[0], vb[1]);
                    mma_m16n8k16_bf16(o[2 * nd2 + 1], pa[kstep][0], pa[kstep][1], pa[kstep][2],
                                      pa[kstep][3], vb[2], vb[3]);
                    mma_m16n8k16_bf16(o[2 * nd2 + 1], pa_lo[kstep][0], pa_lo[kstep][1],
                                      pa_lo[kstep][2], pa_lo[kstep][3], vb[2], vb[3]);
                }
            }
        }
        __syncthreads();
    }

    // Merge the 2 K-warps (k_warp = 1 -> SMEM, k_warp = 0 merges and writes out).
    auto& merge_o = *reinterpret_cast<float (*)[kQueryRows][kHeadDim]>(smem);
    auto& merge_m = *reinterpret_cast<float (*)[kQueryRows]>(
        smem + kQueryRows * kHeadDim * sizeof(float));
    auto& merge_s = *reinterpret_cast<float (*)[kQueryRows]>(
        smem + kQueryRows * kHeadDim * sizeof(float) + kQueryRows * sizeof(float));

    if (k_warp == 1) {
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            *reinterpret_cast<float2*>(&merge_o[r0][nd * 8 + 2 * u]) =
                make_float2(o[nd][0], o[nd][1]);
            *reinterpret_cast<float2*>(&merge_o[r8][nd * 8 + 2 * u]) =
                make_float2(o[nd][2], o[nd][3]);
        }
        if (u == 0) {
            merge_m[r0] = row_max0;
            merge_s[r0] = row_sum0;
            merge_m[r8] = row_max8;
            merge_s[r8] = row_sum8;
        }
    }
    __syncthreads();

    if (k_warp == 0) {
        const float m1_0 = merge_m[r0], s1_0 = merge_s[r0];
        const float m1_8 = merge_m[r8], s1_8 = merge_s[r8];
        const float fm0 = fmaxf(row_max0, m1_0);
        const float fm8 = fmaxf(row_max8, m1_8);
        const float fb0 = fm0 == -INFINITY ? 0.f : fm0;
        const float fb8 = fm8 == -INFINITY ? 0.f : fm8;
        const float w0_0 = row_max0 == -INFINITY ? 0.f : expf(__fsub_rn(row_max0, fb0));
        const float w1_0 = m1_0 == -INFINITY ? 0.f : expf(__fsub_rn(m1_0, fb0));
        const float w0_8 = row_max8 == -INFINITY ? 0.f : expf(__fsub_rn(row_max8, fb8));
        const float w1_8 = m1_8 == -INFINITY ? 0.f : expf(__fsub_rn(m1_8, fb8));
        const float fs0 = fmaf(row_sum0, w0_0, __fmul_rn(s1_0, w1_0));
        const float fs8 = fmaf(row_sum8, w0_8, __fmul_rn(s1_8, w1_8));

        if constexpr (kSingleSplit) {
            const float inv0 = 1.f / fs0;
            const float inv8 = 1.f / fs8;
            __nv_bfloat16* dst0 =
                direct_out + (size_t(r0 / kG) * kG * kKvHeads + kv * kG + (r0 % kG)) * kHeadDim;
            __nv_bfloat16* dst8 =
                direct_out + (size_t(r8 / kG) * kG * kKvHeads + kv * kG + (r8 % kG)) * kHeadDim;
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                const float2 b0 = *reinterpret_cast<const float2*>(&merge_o[r0][nd * 8 + 2 * u]);
                const float2 b8 = *reinterpret_cast<const float2*>(&merge_o[r8][nd * 8 + 2 * u]);
                const float v00 = fmaf(o[nd][0], w0_0, __fmul_rn(b0.x, w1_0)) * inv0;
                const float v01 = fmaf(o[nd][1], w0_0, __fmul_rn(b0.y, w1_0)) * inv0;
                const float v80 = fmaf(o[nd][2], w0_8, __fmul_rn(b8.x, w1_8)) * inv8;
                const float v81 = fmaf(o[nd][3], w0_8, __fmul_rn(b8.y, w1_8)) * inv8;
                *reinterpret_cast<uint32_t*>(dst0 + nd * 8 + 2 * u) = pack_bf16x2(v00, v01);
                *reinterpret_cast<uint32_t*>(dst8 + nd * 8 + 2 * u) = pack_bf16x2(v80, v81);
            }
        } else {
            const size_t base = (size_t(split) * kKvHeads + kv) * kQueryRows;
            float* po0 = partial_out + (base + r0) * kHeadDim;
            float* po8 = partial_out + (base + r8) * kHeadDim;
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                const float2 b0 = *reinterpret_cast<const float2*>(&merge_o[r0][nd * 8 + 2 * u]);
                const float2 b8 = *reinterpret_cast<const float2*>(&merge_o[r8][nd * 8 + 2 * u]);
                *reinterpret_cast<float2*>(po0 + nd * 8 + 2 * u) = make_float2(
                    fmaf(o[nd][0], w0_0, __fmul_rn(b0.x, w1_0)),
                    fmaf(o[nd][1], w0_0, __fmul_rn(b0.y, w1_0)));
                *reinterpret_cast<float2*>(po8 + nd * 8 + 2 * u) = make_float2(
                    fmaf(o[nd][2], w0_8, __fmul_rn(b8.x, w1_8)),
                    fmaf(o[nd][3], w0_8, __fmul_rn(b8.y, w1_8)));
            }
            if (u == 0) {
                partial_stats[(base + r0) * 2] = fm0;
                partial_stats[(base + r0) * 2 + 1] = fs0;
                partial_stats[(base + r8) * 2] = fm8;
                partial_stats[(base + r8) * 2 + 1] = fs8;
            }
        }
    }
}

// Widens 16 E4M3 values to BF16, exactly, into 16 BF16 values at `out` (16-byte aligned).
__device__ __forceinline__ void widen_e4m3x16(uint4 raw, __nv_bfloat16* out) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t pairs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t two = (words[i / 2] >> (16 * (i % 2))) & 0xffffu;
        const float2 f = __half22float2(
            __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(two), __NV_E4M3)));
        // Every E4M3 value is a BF16 value, so the top halves are exact.
        pairs[i] = (__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xffff0000u);
    }
    auto* dst = reinterpret_cast<uint4*>(out);
    dst[0] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    dst[1] = make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
}

// One split of the block attention: the 8 rows' queries (BF16 [8, G * 8 * 128], after
// norm and RoPE) of KV head blockIdx.x against keys at positions
// first + split * keys_per_split, up to first + keys. Position p sits in cache slot
// p mod slots (caches BF16 [slots, 8, 128]). Writes the unnormalized F32 output
// [8 G, 128] and the row max and sum [8 G, 2] of the split. Query row r is token r / G,
// head G * blockIdx.x + r % G. Scale 128^-0.5.
//
// With `control` not null, `first` and `keys` come from the round's position (see
// attention_range) and blocks past the split count exit. With `row_window` above zero
// as well, block row j sees only keys at or after P + j - (row_window - 1), for the
// block at P: a window of `row_window` positions ending at the row itself, as a sliding
// layer's mask gives each query. Warp w holds the G query rows of token w and lane j key
// j of each chunk of 32. The arithmetic per query row is a fixed sequence, with every
// product and sum rounded on its own: per chunk of 32 keys, sequential F32 dot products
// over the 128 dimensions, the running max, the sum of the exponentials in key order,
// and the output rescaled then accumulated in key order. Splits depend only on the key
// count.
//
// With FP8, the caches hold E4M3 values (bytes [slots, 8, 128]). Each thread loads 16
// bytes of the next chunk's keys and values into registers before the current chunk's
// arithmetic and widens them exactly to BF16 into shared memory after it, so the
// arithmetic is the BF16 cache's over the widened values.
// With kSingleSplit, one block covers all keys 0..keys, normalizes value / sum directly in
// registers, and writes BF16 `direct_out` [8, G * 8 * 128], skipping partial buffers and
// combine. With kPdl false, the caller already ran pdl_wait() and pdl_trigger().
template <int G, bool FP8, bool kSingleSplit = false, bool kPdl = true>
__device__ __forceinline__ void attention_split(const __nv_bfloat16* q, const void* cache_k,
                                                const void* cache_v, int32_t slots,
                                                const int32_t* control, int32_t window,
                                                int32_t row_window, int32_t first, int32_t keys,
                                                float* partial_out, float* partial_stats,
                                                int32_t max_splits = kMaxSplits,
                                                __nv_bfloat16* direct_out = nullptr) {
    constexpr int kQueryRows = kBlock * G;
    // Dynamic shared memory, attention_smem(G) bytes: the queries, two chunks of keys and
    // values, and each warp's exponentials (one per query row).
    extern __shared__ __align__(16) unsigned char smem[];
    auto& qs = *reinterpret_cast<float (*)[kQueryRows][kHeadDim]>(smem);
    auto& ks = *reinterpret_cast<__nv_bfloat16 (*)[2][kKeyChunk][kKeyStride]>(
        smem + sizeof(float) * kQueryRows * kHeadDim);
    auto& vs = *reinterpret_cast<__nv_bfloat16 (*)[2][kKeyChunk][kHeadDim]>(
        smem + sizeof(float) * kQueryRows * kHeadDim + 2 * 2 * kKeyChunk * kKeyStride);
    auto& ps = *reinterpret_cast<float4 (*)[kBlock][kKeyChunk]>(
        smem + sizeof(float) * kQueryRows * kHeadDim + 2 * 2 * kKeyChunk * kKeyStride +
        2 * 2 * kKeyChunk * kHeadDim);

    if constexpr (kPdl) {
        pdl_wait();
        pdl_trigger();
    }
    attention_range(control, window, first, keys);
    const int kv = blockIdx.x;
    int split = 0;
    int begin = 0;
    int end = keys;
    if constexpr (!kSingleSplit) {
        const int per_split = keys_per_split(keys, max_splits);
        const int splits = (keys + per_split - 1) / per_split;
        split = blockIdx.y;
        if (split >= splits) {
            return;
        }
        begin = split * per_split;
        end = min(keys, begin + per_split);
    }
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));
    // The first key position the warp's block row sees.
    int32_t row_first = 0;
    if (control != nullptr && row_window > 0) {
        row_first = control[0] + control[1] + warp - (row_window - 1);
    }
    // BF16: each thread copies 16-byte pieces, key t / 16 (and 16 more), piece t % 16.
    auto load_chunk = [&](int c0, int buf) {
        const int n = min(kKeyChunk, end - c0);
        const auto* ck = static_cast<const __nv_bfloat16*>(cache_k);
        const auto* cv = static_cast<const __nv_bfloat16*>(cache_v);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int key = t / 16 + half * 16;
            const int piece = t % 16;
            if (key < n) {
                const size_t slot = size_t((first + c0 + key) % slots);
                const size_t off = (slot * kKvHeads + kv) * kHeadDim + piece * 8;
                cp_async16(&ks[buf][key][piece * 8], ck + off);
                cp_async16(&vs[buf][key][piece * 8], cv + off);
            }
        }
        cp_async_commit();
    };
    // FP8: each thread loads 16 values of key t / 8, piece t % 8, of the keys and values.
    static_assert(kAttnThreads * 16 == kKeyChunk * kHeadDim, "one piece per thread");
    const int fp8_key = t / 8, fp8_piece = t % 8;
    uint4 k_raw = make_uint4(0, 0, 0, 0), v_raw = make_uint4(0, 0, 0, 0);
    auto load_fp8 = [&](int c0) {
        if (fp8_key < min(kKeyChunk, end - c0)) {
            const size_t slot = size_t((first + c0 + fp8_key) % slots);
            const size_t off = (slot * kKvHeads + kv) * kHeadDim + fp8_piece * 16;
            k_raw = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache_k) + off);
            v_raw = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache_v) + off);
        }
    };
    auto store_fp8 = [&](int c0, int buf) {
        if (fp8_key < min(kKeyChunk, end - c0)) {
            widen_e4m3x16(k_raw, &ks[buf][fp8_key][fp8_piece * 16]);
            widen_e4m3x16(v_raw, &vs[buf][fp8_key][fp8_piece * 16]);
        }
    };
    if constexpr (FP8) {
        load_fp8(begin);
        store_fp8(begin, 0);
    } else {
        load_chunk(begin, 0);
    }

    for (int idx = t; idx < kQueryRows * kHeadDim; idx += kAttnThreads) {
        const int r = idx / kHeadDim, d = idx % kHeadDim;
        const int token = r / G, head = kv * G + r % G;
        qs[r][d] = bf(q[size_t(token) * G * kKvHeads * kHeadDim + head * kHeadDim + d]);
    }

    float row_max[G], row_sum[G], acc[G][4];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.f;
        }
    }

    int buf = 0;
    for (int c0 = begin; c0 < end; c0 += kKeyChunk, buf ^= 1) {
        const int n = min(kKeyChunk, end - c0);
        if constexpr (FP8) {
            if (c0 + kKeyChunk < end) {
                load_fp8(c0 + kKeyChunk);
            }
        } else if (c0 + kKeyChunk < end) {
            load_chunk(c0 + kKeyChunk, buf ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Scores of key `lane` against the warp's G query rows.
        const bool visible = lane < n && first + c0 + lane >= row_first;
        float s[G];
        {
            float dot[G];
#pragma unroll
            for (int i = 0; i < G; ++i) {
                dot[i] = 0.f;
            }
            if (lane < n) {
                const __nv_bfloat16* kr = ks[buf][lane];
#pragma unroll 2
                for (int dd = 0; dd < kHeadDim; dd += 8) {
                    const uint4 kv8 = *reinterpret_cast<const uint4*>(kr + dd);
                    const float kval[8] = {bf_lo(kv8.x), bf_hi(kv8.x), bf_lo(kv8.y), bf_hi(kv8.y),
                                           bf_lo(kv8.z), bf_hi(kv8.z), bf_lo(kv8.w), bf_hi(kv8.w)};
#pragma unroll
                    for (int i = 0; i < G; ++i) {
                        const float* qr = &qs[warp * G + i][dd];
                        const float4 qa = *reinterpret_cast<const float4*>(qr);
                        const float4 qb = *reinterpret_cast<const float4*>(qr + 4);
                        const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            dot[i] = fmaf(qv[e], kval[e], dot[i]);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                s[i] = visible ? __fmul_rn(dot[i], scale) : -INFINITY;
            }
        }

        float correction[G];
        float4 p4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float* p = &p4.x;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            float chunk_max = s[i];
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                chunk_max = fmaxf(chunk_max, __shfl_xor_sync(0xffffffffu, chunk_max, offset));
            }
            const float m = fmaxf(row_max[i], chunk_max);
            // A row that has seen no visible key yet keeps a zero output and sum.
            const float base = m == -INFINITY ? 0.f : m;
            correction[i] = expf(__fsub_rn(row_max[i], base));
            p[i] = visible ? expf(__fsub_rn(s[i], base)) : 0.f;
            row_max[i] = m;
        }
        ps[warp][lane] = p4;
        __syncwarp();
        {
            float sum[G];
#pragma unroll
            for (int i = 0; i < G; ++i) {
                sum[i] = __fmul_rn(row_sum[i], correction[i]);
            }
#pragma unroll 8
            for (int key = 0; key < kKeyChunk; ++key) {
                const float4 pk = ps[warp][key];
                const float pv[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                for (int i = 0; i < G; ++i) {
                    sum[i] = __fadd_rn(sum[i], pv[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                row_sum[i] = sum[i];
            }
        }

        // Lane j accumulates dimensions 4j to 4j + 3 of the G rows.
#pragma unroll
        for (int i = 0; i < G; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = __fmul_rn(acc[i][j], correction[i]);
            }
        }
        for (int key = 0; key < n; ++key) {
            const float4 pk = ps[warp][key];
            const float pv[4] = {pk.x, pk.y, pk.z, pk.w};
            const uint2 v4 = *reinterpret_cast<const uint2*>(&vs[buf][key][4 * lane]);
            const float v[4] = {bf_lo(v4.x), bf_hi(v4.x), bf_lo(v4.y), bf_hi(v4.y)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < G; ++i) {
                    acc[i][j] = fmaf(pv[i], v[j], acc[i][j]);
                }
            }
        }
        // The other buffer was last read before the previous chunk's closing barrier.
        if constexpr (FP8) {
            if (c0 + kKeyChunk < end) {
                store_fp8(c0 + kKeyChunk, buf ^ 1);
            }
        }
        __syncthreads();
    }

    if constexpr (kSingleSplit) {
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int head = kv * G + i;
            const uint16_t b0 =
                __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][0] / row_sum[i]));
            const uint16_t b1 =
                __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][1] / row_sum[i]));
            const uint16_t b2 =
                __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][2] / row_sum[i]));
            const uint16_t b3 =
                __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][3] / row_sum[i]));
            *reinterpret_cast<uint2*>(direct_out + size_t(warp) * G * kKvHeads * kHeadDim +
                                      head * kHeadDim + 4 * lane) =
                make_uint2(uint32_t(b0) | (uint32_t(b1) << 16),
                           uint32_t(b2) | (uint32_t(b3) << 16));
        }
    } else {
        const size_t base = (size_t(split) * kKvHeads + kv) * kQueryRows;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const size_t r = base + warp * G + i;
            *reinterpret_cast<float4*>(&partial_out[r * kHeadDim + 4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if (lane == 0) {
                partial_stats[r * 2] = row_max[i];
                partial_stats[r * 2 + 1] = row_sum[i];
            }
        }
    }
}

}  // namespace

// attention_split with 3 query heads per KV head (the bundled draft and 2DSD's DFlash
// draft).
extern "C" __global__ void __launch_bounds__(kAttnThreads)
draft_attention(const __nv_bfloat16* q, const void* cache_k, const void* cache_v, int32_t slots,
                const int32_t* control, int32_t window, int32_t row_window, int32_t first,
                int32_t keys, float* partial_out, float* partial_stats) {
    attention_split<kGroup, false>(q, cache_k, cache_v, slots, control, window, row_window,
                                   first, keys, partial_out, partial_stats);
}

// draft_attention over E4M3 caches.
extern "C" __global__ void __launch_bounds__(kAttnThreads)
draft_attention_fp8(const __nv_bfloat16* q, const void* cache_k, const void* cache_v,
                    int32_t slots, const int32_t* control, int32_t window, int32_t row_window,
                    int32_t first, int32_t keys, float* partial_out, float* partial_stats) {
    attention_split<kGroup, true>(q, cache_k, cache_v, slots, control, window, row_window, first,
                                  keys, partial_out, partial_stats);
}

// attention_split with 4 query heads per KV head (DFlash 2), Tensor-Core MMA, 64-key splits.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4(const __nv_bfloat16* q, const void* cache_k, const void* cache_v,
                   int32_t slots, const int32_t* control, int32_t window, int32_t row_window,
                   int32_t first, int32_t keys, float* partial_out, float* partial_stats) {
    attention_split_g4_tc<false, false, true, kG4MinKeysPerSplit>(
        q, cache_k, cache_v, slots, control, window, row_window, first, keys, partial_out,
        partial_stats, kMaxSplits, nullptr);
}

// draft_attention_g4 over E4M3 caches (DFlash 2 with FP8 KV), Tensor-Core MMA, 64-key splits.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4_fp8(const __nv_bfloat16* q, const void* cache_k, const void* cache_v,
                       int32_t slots, const int32_t* control, int32_t window, int32_t row_window,
                       int32_t first, int32_t keys, float* partial_out, float* partial_stats) {
    attention_split_g4_tc<true, false, true, kG4MinKeysPerSplit>(
        q, cache_k, cache_v, slots, control, window, row_window, first, keys, partial_out,
        partial_stats, kMaxSplits, nullptr);
}

namespace {

constexpr int kCombineThreads = 128;  // 4 warps splitting `splits` with float4 loads
constexpr int kCombineWarps = kCombineThreads / 32;

// 4-warp parallel combine (128 threads per (kv, r)):
// - Warp 0 computes the max, per-split softmax weights `cw[s] = expf(stat - m)`, and `sum`
//   across its 32 lanes in parallel into shared memory.
// - All 4 warps split `0..splits` (strided by 4), each lane loading float4 (4 dims) per split.
// - Warps 1..3 reduce into warp 0 via 1.5 KiB SMEM, then warp 0 stores uint2 (4 BF16s).
__device__ __forceinline__ void combine_block_row(const float* partial_out,
                                                  const float* partial_stats, int splits, int kv,
                                                  int r, int query_rows, int group,
                                                  __nv_bfloat16* out_base) {
    __shared__ float cw[kMaxSplits];
    __shared__ float s_sum;
    __shared__ float4 warp_acc[kCombineWarps - 1][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (warp == 0) {
        float m = -INFINITY;
        for (int s = lane; s < splits; s += 32) {
            const size_t row = (size_t(s) * kKvHeads + kv) * query_rows + r;
            m = fmaxf(m, partial_stats[row * 2]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
        }
        float sum_loc = 0.f;
        for (int s = lane; s < splits; s += 32) {
            const size_t row = (size_t(s) * kKvHeads + kv) * query_rows + r;
            const float stat = partial_stats[row * 2];
            const float w = stat == -INFINITY ? 0.f : expf(stat - m);
            cw[s] = w;
            sum_loc = fmaf(partial_stats[row * 2 + 1], w, sum_loc);
        }
        const float sum = warp_sum(sum_loc);
        if (lane == 0) {
            s_sum = sum;
        }
    }
    __syncthreads();

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = warp; s < splits; s += kCombineWarps) {
        const float w = cw[s];
        const size_t row = (size_t(s) * kKvHeads + kv) * query_rows + r;
        const float4 po =
            *reinterpret_cast<const float4*>(&partial_out[row * kHeadDim + 4 * lane]);
        acc.x = fmaf(po.x, w, acc.x);
        acc.y = fmaf(po.y, w, acc.y);
        acc.z = fmaf(po.z, w, acc.z);
        acc.w = fmaf(po.w, w, acc.w);
    }
    if (warp > 0) {
        warp_acc[warp - 1][lane] = acc;
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < kCombineWarps - 1; ++w) {
            const float4 other = warp_acc[w][lane];
            acc.x += other.x;
            acc.y += other.y;
            acc.z += other.z;
            acc.w += other.w;
        }
        const float sum = s_sum;
        const int token = r / group, head = kv * group + r % group;
        const uint32_t lo = pack_bf16x2(acc.x / sum, acc.y / sum);
        const uint32_t hi = pack_bf16x2(acc.z / sum, acc.w / sum);
        *reinterpret_cast<uint2*>(
            out_base + size_t(token) * group * kKvHeads * kHeadDim + head * kHeadDim + 4 * lane) =
            make_uint2(lo, hi);
    }
}

}  // namespace

// Combines the splits of draft_attention[_g4] into out, BF16 [8, group * 8 * 128]. Grid (8
// KV heads, 8 * group query rows), 128 threads (4 warps per row).
extern "C" __global__ void __launch_bounds__(kCombineThreads)
draft_attention_combine(const float* partial_out, const float* partial_stats,
                        const int32_t* control, int32_t window, int32_t first, int32_t keys,
                        int32_t group, __nv_bfloat16* out) {
    pdl_wait();
    pdl_trigger();
    attention_range(control, window, first, keys);
    const int min_per = group == kMaxGroup ? kG4MinKeysPerSplit : kMinKeysPerSplit;
    const int per_split = keys_per_split(keys, kMaxSplits, min_per);
    const int splits = (keys + per_split - 1) / per_split;
    combine_block_row(partial_out, partial_stats, splits, blockIdx.x, blockIdx.y, kBlock * group,
                      group, out);
}

namespace {

__device__ __forceinline__ uint16_t silu_mul_bf16_bits(float g, float u) {
    const float silu = __fdiv_rn(g, __fadd_rn(1.f, expf(-g)));
    return __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(silu, u)));
}

__device__ __forceinline__ uint32_t silu_mul_pair(uint32_t g_pair, uint32_t u_pair) {
    const uint32_t lo = silu_mul_bf16_bits(bf_lo(g_pair), bf_lo(u_pair));
    const uint32_t hi = silu_mul_bf16_bits(bf_hi(g_pair), bf_hi(u_pair));
    return lo | (hi << 16);
}

}  // namespace

// out = bf16(silu(gate) * up) over n elements, in F32 with IEEE exp and division.
extern "C" __global__ void draft_silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                          __nv_bfloat16* out, size_t n) {
    pdl_wait();
    pdl_trigger();
    if ((n & 7u) == 0 &&
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
          reinterpret_cast<uintptr_t>(out)) &
         15u) == 0) {
        const size_t vec_n = n / 8;
        const auto* gv = reinterpret_cast<const uint4*>(gate);
        const auto* uv = reinterpret_cast<const uint4*>(up);
        auto* ov = reinterpret_cast<uint4*>(out);
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n;
             i += size_t(gridDim.x) * blockDim.x) {
            const uint4 g = gv[i];
            const uint4 u = uv[i];
            ov[i] = make_uint4(silu_mul_pair(g.x, u.x), silu_mul_pair(g.y, u.y),
                               silu_mul_pair(g.z, u.z), silu_mul_pair(g.w, u.w));
        }
        return;
    }
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x) {
        const float g = bf(gate[i]);
        const float silu = __fdiv_rn(g, __fadd_rn(1.f, expf(-g)));
        out[i] = __float2bfloat16_rn(__fmul_rn(silu, bf(up[i])));
    }
}

// The inputs of the Markov head's context product, F32 [7, 4608]: row i is
// [y[i + 1]; f], the draft output of mask row i + 1 and the head's mixed taps, widened.
extern "C" __global__ void draft_markov_context_input(const __nv_bfloat16* y,
                                                      const __nv_bfloat16* f, float* out) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x;
    for (int c = threadIdx.x; c < 2 * kHidden; c += blockDim.x) {
        const float v = c < kHidden ? bf(y[size_t(row + 1) * kHidden + c]) : bf(f[c - kHidden]);
        out[size_t(row) * 2 * kHidden + c] = v;
    }
}

// Starts the Markov loop: step_in, F32 [512], becomes [0; markov_w1[anchor]], the zero
// state and the anchor's token embedding. One block of 256 threads.
extern "C" __global__ void __launch_bounds__(kRank)
draft_markov_init(const int32_t* anchor, const __nv_bfloat16* w1, int32_t vocab,
                  float* step_in) {
    const int32_t id = *anchor;
    const bool valid = id >= 0 && id < vocab;
    step_in[threadIdx.x] = 0.f;
    step_in[kRank + threadIdx.x] = valid ? bf(w1[size_t(id) * kRank + threadIdx.x]) : 0.f;
}

// One Markov gate: r = (context + bias) + raw (all F32 [768]: the step's [y; f] product,
// the rnn_proj bias and the [state; w1] product). Reads the state from step_in[0:256],
// replaces it with the new state, and writes the latent tanh(out) to latent (F32
// [256]). Every operation rounds to BF16, as the reference's BF16 torch ops do.
extern "C" __global__ void __launch_bounds__(kRank)
draft_markov_gate(const float* raw, const float* context, const float* bias, float* step_in,
                  float* latent) {
    const int j = threadIdx.x;
    float r[3];
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        const int c = part * kRank + j;
        r[part] = round_bf16(__fadd_rn(__fadd_rn(context[c], bias[c]), raw[c]));
    }
    const float state = step_in[j];
    const float sigma = round_bf16(__fdiv_rn(1.f, __fadd_rn(1.f, expf(-r[0]))));
    const float keep = round_bf16(__fmul_rn(sigma, state));
    const float update = round_bf16(__fmul_rn(round_bf16(__fsub_rn(1.f, sigma)),
                                              round_bf16(tanhf(r[1]))));
    step_in[j] = round_bf16(__fadd_rn(keep, update));
    latent[j] = round_bf16(tanhf(r[2]));
}

// The Markov logits of one step and the first pass of their argmax. For column c below
// vocab: bias = bf16(fold_bias[c] + acc[c]), where acc is the F32 product
// fold_weight · latent, then logit = bf16(30 tanh(bf16(base[c] + bias) / 30)). Writes
// the logits to `logits` if it is not null, and each block's best (value, index) to
// partial_value and partial_index.
extern "C" __global__ void __launch_bounds__(256)
draft_markov_logits(const __nv_bfloat16* base, const __nv_bfloat16* fold_bias, const float* acc,
                    int32_t vocab, float softcap, __nv_bfloat16* logits, float* partial_value,
                    int32_t* partial_index) {
    __shared__ float best_value[256];
    __shared__ int32_t best_index[256];
    float value = -INFINITY;
    int32_t index = INT32_MAX;
    for (int32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < vocab;
         c += gridDim.x * blockDim.x) {
        const float bias = round_bf16(__fadd_rn(bf(fold_bias[c]), acc[c]));
        const float total = round_bf16(__fadd_rn(bf(base[c]), bias));
        const __nv_bfloat16 logit =
            __float2bfloat16_rn(__fmul_rn(tanhf(__fdiv_rn(total, softcap)), softcap));
        if (logits != nullptr) {
            logits[c] = logit;
        }
        if (better(bf(logit), c, value, index)) {
            value = bf(logit);
            index = c;
        }
    }
    best_value[threadIdx.x] = value;
    best_index[threadIdx.x] = index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const int o = threadIdx.x + stride;
            if (better(best_value[o], best_index[o], best_value[threadIdx.x],
                       best_index[threadIdx.x])) {
                best_value[threadIdx.x] = best_value[o];
                best_index[threadIdx.x] = best_index[o];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial_value[blockIdx.x] = best_value[0];
        partial_index[blockIdx.x] = best_index[0];
    }
}

// The second argmax pass: reduces `count` partials to the step's draft id, written to
// *id, and puts that token's markov_w1 row into step_in[256:512] for the next step. One
// block of 256 threads.
extern "C" __global__ void __launch_bounds__(kRank)
draft_markov_pick(const float* partial_value, const int32_t* partial_index, int32_t count,
                  int32_t* id, const __nv_bfloat16* w1, float* step_in) {
    __shared__ float best_value[kRank];
    __shared__ int32_t best_index[kRank];
    float value = -INFINITY;
    int32_t index = INT32_MAX;
    for (int i = threadIdx.x; i < count; i += kRank) {
        if (better(partial_value[i], partial_index[i], value, index)) {
            value = partial_value[i];
            index = partial_index[i];
        }
    }
    best_value[threadIdx.x] = value;
    best_index[threadIdx.x] = index;
    __syncthreads();
    for (int stride = kRank / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const int o = threadIdx.x + stride;
            if (better(best_value[o], best_index[o], best_value[threadIdx.x],
                       best_index[threadIdx.x])) {
                best_value[threadIdx.x] = best_value[o];
                best_index[threadIdx.x] = best_index[o];
            }
        }
        __syncthreads();
    }
    const int32_t token = best_index[0] == INT32_MAX ? 0 : best_index[0];
    if (threadIdx.x == 0) {
        *id = token;
    }
    step_in[kRank + threadIdx.x] = bf(w1[size_t(token) * kRank + threadIdx.x]);
}

namespace {

constexpr int kFoldRows = 16;
constexpr int kFoldK = 16;

}  // namespace

// fold_weight = bf16(lm_head · hidden_out) for lm_head BF16 [rows, 2304] and hidden_out
// BF16 [2304, 256], summed in F64 and rounded to F32, then to BF16, as vLLM's fold
// (torch rounds a double to BF16 through float). Grid ceil(rows / 16), 256 threads, one
// output column each.
extern "C" __global__ void __launch_bounds__(kRank)
draft_fold_weight(const __nv_bfloat16* lm_head, int32_t rows, const __nv_bfloat16* hidden_out,
                  __nv_bfloat16* fold_weight) {
    __shared__ double us[kFoldRows][kFoldK];
    __shared__ double hs[kFoldK][kRank];
    const int row0 = blockIdx.x * kFoldRows;
    const int j = threadIdx.x;
    double acc[kFoldRows];
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) {
        acc[r] = 0.0;
    }
    for (int k0 = 0; k0 < kHidden; k0 += kFoldK) {
        __syncthreads();
        {
            const int r = j / kFoldK, k = j % kFoldK;
            us[r][k] = row0 + r < rows ? double(bf(lm_head[size_t(row0 + r) * kHidden + k0 + k]))
                                       : 0.0;
        }
#pragma unroll
        for (int k = 0; k < kFoldK; ++k) {
            hs[k][j] = double(bf(hidden_out[size_t(k0 + k) * kRank + j]));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kFoldK; ++k) {
            const double h = hs[k][j];
#pragma unroll
            for (int r = 0; r < kFoldRows; ++r) {
                acc[r] = fma(us[r][k], h, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) {
        if (row0 + r < rows) {
            fold_weight[size_t(row0 + r) * kRank + j] =
                __float2bfloat16_rn(static_cast<float>(acc[r]));
        }
    }
}

// fold_bias = bf16(lm_head · hidden_out_bias) in F64, one warp per row of lm_head.
extern "C" __global__ void __launch_bounds__(256)
draft_fold_bias(const __nv_bfloat16* lm_head, int32_t rows, const __nv_bfloat16* bias,
                __nv_bfloat16* fold_bias) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    double acc = 0.0;
    for (int c = lane; c < kHidden; c += 32) {
        acc = fma(double(bf(lm_head[size_t(row) * kHidden + c])), double(bf(bias[c])), acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        fold_bias[row] = __float2bfloat16_rn(static_cast<float>(acc));
    }
}

// ---------------------------------------------------------------------------------------
// The round from device inputs. `control` is I32 [3]: the first position the round
// commits, the number of positions it commits (0 to 8) and the anchor token. The block
// sits right after the committed positions. These kernels run inside a CUDA graph, so
// nothing about a round's position reaches them from the host. Each is launched with
// programmatic dependent launch and reads the outputs of earlier kernels only after
// pdl_wait(), never through __restrict__ pointers.

namespace {

__device__ __forceinline__ int32_t control_rows(const int32_t* control) {
    return min(max(control[1], 0), kBlock);
}

// A draft step's pick when the request samples. Draft `step` (0-based) goes to verify row
// step + 1 and is kept when it equals the target's draw from verify row `step`, which
// takes position P + step + 1 for the anchor's position P = control[0] + control_rows
// (Model::start_verify). The draft then takes the best of logit / T plus the target's
// noise for that position (race.cuh) instead of its argmax. With no race, or temperature
// 0, `on` is false and scores are the logits.
struct StepRace {
    bool on = false;
    float inv_t = 1.f;
    unsigned long long key = 0;

    // The noisy score of `token`, in sample_race's arithmetic, without contraction.
    __device__ __forceinline__ float noisy(float logit, int32_t token) const {
        return __fadd_rn(__fmul_rn(logit, inv_t), race::race_boost(key, token));
    }

    // The score the argmax compares: the logit, or with the race on its noisy score, or
    // -inf when even the largest noise cannot reach `best`.
    __device__ __forceinline__ float score(float logit, int32_t token, float best) const {
        if (!on) {
            return logit;
        }
        if (__fmul_rn(logit, inv_t) + race::kMaxBoost < best) {
            return -INFINITY;
        }
        return noisy(logit, token);
    }

    // The term of the confidence's sum for a logit at most `softcap`: exp(logit - cap), at
    // temperature 1 whatever the request's. softmax(logit / T) for T below 1 overstates
    // how often the target keeps a coupled draft, and the width policy then verifies too
    // many rows (docs/engine.md, Speculative sampling).
    __device__ __forceinline__ float weight(float logit, float softcap) const {
        return __expf(logit - softcap);
    }
};

// Reads the race after pdl_wait: `control` comes from the round's first kernel.
__device__ __forceinline__ StepRace step_race(const race::DraftRace* r, const int32_t* control,
                                              int32_t step) {
    StepRace s;
    if (r == nullptr || control == nullptr) {
        return s;
    }
    const race::DraftRace d = *r;
    if (!(d.temperature > 0.f)) {
        return s;
    }
    s.on = true;
    s.inv_t = 1.f / d.temperature;
    const int32_t position = control[0] + control_rows(control) + step + 1;
    s.key = race::draw_key(d.seed_lo, d.seed_hi, static_cast<unsigned>(position));
    return s;
}

// Streams weights past L1, as linear.cu does.
__device__ __forceinline__ uint4 load_weight(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

// acc + dot(8 BF16 weights, x[8 i .. 8 i + 8]) in order, as linear.cu's F32-input GEMV.
__device__ __forceinline__ float dot8(uint4 w, const float* x, int i, float acc) {
    const float4 a = reinterpret_cast<const float4*>(x)[2 * i];
    const float4 b = reinterpret_cast<const float4*>(x)[2 * i + 1];
    acc = fmaf(lo(w.x), a.x, acc);
    acc = fmaf(hi(w.x), a.y, acc);
    acc = fmaf(lo(w.y), a.z, acc);
    acc = fmaf(hi(w.y), a.w, acc);
    acc = fmaf(lo(w.z), b.x, acc);
    acc = fmaf(hi(w.z), b.y, acc);
    acc = fmaf(lo(w.w), b.z, acc);
    acc = fmaf(hi(w.w), b.w, acc);
    return acc;
}

// The butterfly sum over a warp of linear.cu's GEMV, the same value in every lane.
__device__ __forceinline__ float butterfly(float acc) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset /= 2) {
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

}  // namespace

// *dst = value. One thread.
extern "C" __global__ void draft_set_i32(int32_t* dst, int32_t value) { *dst = value; }

// Writes the round's inputs after a verify that kept *kept drafts: control = [start,
// min(*kept + 1, max_rows), *anchor]. One thread.
extern "C" __global__ void draft_set_control_kept(int32_t* control, int32_t start,
                                                  const int32_t* kept, int32_t max_rows,
                                                  const int32_t* anchor) {
    pdl_wait();
    pdl_trigger();
    control[0] = start;
    control[1] = min(max(*kept, 0) + 1, max_rows);
    control[2] = *anchor;
}

// Writes the round's inputs: control = [start, rows, *anchor]. One thread.
extern "C" __global__ void draft_set_control(int32_t* control, int32_t start, int32_t rows,
                                             const int32_t* anchor) {
    control[0] = start;
    control[1] = rows;
    control[2] = *anchor;
}

// The tap mixes of the round's committed rows: for row r below control[1] and layer l
// below 3, mixed[l, r] = mix(taps[r], alpha[l], norm_l), as draft_mix_rms_norm. The last
// committed row's Markov mix goes to f. Grid (8 rows, 4 mixes), 256 threads.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_commit_mix(const __nv_bfloat16* taps, const int32_t* control, const float* alpha,
                 const __nv_bfloat16* norm0, const __nv_bfloat16* norm1,
                 const __nv_bfloat16* norm2, const __nv_bfloat16* norm3,
                 __nv_bfloat16* mixed, __nv_bfloat16* f, float eps) {
    pdl_wait();
    pdl_trigger();
    const int rows = control_rows(control);
    const int row = blockIdx.x, mix = blockIdx.y;
    if (row >= rows || (mix == kTaps - 1 && row != rows - 1)) {
        return;
    }
    const __nv_bfloat16* norms[kTaps] = {norm0, norm1, norm2, norm3};
    __nv_bfloat16* out =
        mix == kTaps - 1 ? f : mixed + (size_t(mix) * kBlock + row) * kHidden;
    mix_row(taps + size_t(row) * kTaps * kHidden, alpha + mix * kTaps, norms[mix], out, eps);
}

// The round's context keys and values: for row r below control[1], KV head h and layer
// l, the key head of ctx_k[l, r] gets draft_head_norm_rope's norm and RoPE at position
// start + r and lands in cache slot (start + r) mod slots, with the value head of
// ctx_v[l, r] beside it. Layer l's cache is E4M3 if bit l of `fp8_layers` is set, else
// BF16. Layer 1 skips positions at or past its slots. Grid (8 rows, 8 heads, 3 layers),
// 64 threads.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_commit_rope_store(const __nv_bfloat16* ctx_k, const __nv_bfloat16* ctx_v,
                        const int32_t* control, const float* inv_freq, float eps,
                        const __nv_bfloat16* k_norm0, const __nv_bfloat16* k_norm1,
                        const __nv_bfloat16* k_norm2, void* cache_k0, void* cache_v0,
                        int32_t slots0, void* cache_k1, void* cache_v1, int32_t slots1,
                        void* cache_k2, void* cache_v2, int32_t slots2, int32_t fp8_layers) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    pdl_wait();
    pdl_trigger();
    const int rows = control_rows(control);
    const int row = blockIdx.x, head = blockIdx.y, layer = blockIdx.z;
    if (row >= rows) {
        return;
    }
    const int32_t position = control[0] + row;
    const __nv_bfloat16* norms[3] = {k_norm0, k_norm1, k_norm2};
    void* caches_k[3] = {cache_k0, cache_k1, cache_k2};
    void* caches_v[3] = {cache_v0, cache_v1, cache_v2};
    const int32_t slots[3] = {slots0, slots1, slots2};
    if (position < 0 || (layer == 1 && position >= slots[1])) {
        return;
    }
    const size_t src = (size_t(layer) * kBlock + row) * kWidth + head * kHeadDim;
    const size_t dst = size_t(position % slots[layer]) * kWidth + head * kHeadDim;
    rope_store_head(ctx_k + src, ctx_v + src, caches_k[layer], caches_v[layer], dst,
                    (fp8_layers >> layer & 1) != 0, norms[layer], inv_freq, position, eps,
                    kRopeF32);
}

// The block's queries, keys and values at the round's position P = start + rows: the
// `q_heads` query heads of each row of q get draft_head_norm_rope's norm and RoPE at
// P + row in place; the 8 key heads of each row of k get them on their way to cache slot
// (P + row) mod slots, with the value heads of v beside them; the cache is E4M3 with
// `fp8`, else BF16. With `limit` set, positions at or past `slots` are skipped. `rope`
// picks the RoPE arithmetic (see norm_rope_head). Grid (8 rows, q_heads + 8 heads), 64
// threads.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_block_rope_store(__nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const int32_t* control, const float* inv_freq, float eps,
                       const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, void* cache_k,
                       void* cache_v, int32_t slots, int32_t limit, int32_t rope,
                       int32_t q_heads, int32_t fp8) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x, head = blockIdx.y;
    const int32_t position = control[0] + control_rows(control) + row;
    if (head < q_heads) {
        __nv_bfloat16* x = q + size_t(row) * q_heads * kHeadDim + head * kHeadDim;
        norm_rope_head(x, x, q_norm, inv_freq, position, eps, rope);
        return;
    }
    const int g = head - q_heads;
    if (position < 0 || (limit != 0 && position >= slots)) {
        return;
    }
    const size_t src = size_t(row) * kWidth + g * kHeadDim;
    const size_t dst = size_t(position % slots) * kWidth + g * kHeadDim;
    rope_store_head(k + src, v + src, cache_k, cache_v, dst, fp8 != 0, k_norm, inv_freq, position,
                    eps, rope);
}

// The layers of draft_dflash_commit_rope_store, as `DflashCommit` in src/ops/draft.rs.
constexpr int kDflashMaxLayers = 16;
struct DflashCommit {
    const __nv_bfloat16* ctx_k;
    const __nv_bfloat16* ctx_v;
    const int32_t* control;
    const float* inv_freq;
    const __nv_bfloat16* k_norm[kDflashMaxLayers];
    void* cache_k[kDflashMaxLayers];
    void* cache_v[kDflashMaxLayers];
    int32_t slots[kDflashMaxLayers];
    float eps;
    int32_t ring;  // nonzero: position p goes to slot p mod slots; else positions past slots are skipped
    int32_t rope;  // the RoPE arithmetic of norm_rope_head
    int32_t fp8_layers;  // bit l set: layer l's cache is E4M3, else BF16
};

// The round's context keys and values of a DFlash draft: for row r below control[1], KV
// head h and layer l, the key head of ctx_k[l, r] gets draft_head_norm_rope's norm
// (layer l's k_norm) and RoPE (arithmetic `rope`) at position start + r and lands in
// slot start + r of layer l's cache (E4M3 if bit l of `fp8_layers` is set, else BF16),
// with the value head of ctx_v[l, r] beside it. With
// `ring` the slot is the position mod the cache's slots; otherwise positions at or past
// them are skipped. Grid (8 rows, 8 heads, layers), 64 threads.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_dflash_commit_rope_store(const __grid_constant__ DflashCommit c) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    pdl_wait();
    pdl_trigger();
    const int rows = control_rows(c.control);
    const int row = blockIdx.x, head = blockIdx.y, layer = blockIdx.z;
    if (row >= rows) {
        return;
    }
    const int32_t position = c.control[0] + row;
    if (position < 0 || (c.ring == 0 && position >= c.slots[layer])) {
        return;
    }
    const size_t src = (size_t(layer) * kBlock + row) * kWidth + head * kHeadDim;
    const size_t dst = size_t(position % c.slots[layer]) * kWidth + head * kHeadDim;
    rope_store_head(c.ctx_k + src, c.ctx_v + src, c.cache_k[layer], c.cache_v[layer], dst,
                    (c.fp8_layers >> layer & 1) != 0, c.k_norm[layer], c.inv_freq, position,
                    c.eps, c.rope);
}

namespace {

constexpr int kStepWarps = 8;
constexpr int kStepBlocks = kRank / kStepWarps;  // one warp per state element
static_assert(kStepBlocks == 32, "STEP_BLOCKS in src/ops/draft.rs");

// The best (value, index) pair of a warp under `better`, in every lane.
__device__ __forceinline__ void warp_best(float& value, int32_t& index) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const float v = __shfl_xor_sync(0xffffffffu, value, offset);
        const int32_t i = __shfl_xor_sync(0xffffffffu, index, offset);
        if (better(v, i, value, index)) {
            value = v;
            index = i;
        }
    }
}

// Sums v over the block into out[blockIdx.x]; `shared` holds a value per warp.
__device__ __forceinline__ void block_partial_sum(float v, float* shared, float* out) {
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) {
        shared[threadIdx.x / 32] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int w = 0; w < int(blockDim.x / 32); ++w) {
            total += shared[w];
        }
        out[blockIdx.x] = total;
    }
}

// The largest v over the block into out[blockIdx.x]; `shared` holds a value per warp.
__device__ __forceinline__ void block_partial_max(float v, float* shared, float* out) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    if (threadIdx.x % 32 == 0) {
        shared[threadIdx.x / 32] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < int(blockDim.x / 32); ++w) {
            v = fmaxf(v, shared[w]);
        }
        out[blockIdx.x] = v;
    }
}

}  // namespace

static_assert(kRank == kRowThreads, "draft_dflash_step: one thread per Markov rank");

// One step of a DFlash draft's vanilla Markov head, or with step == steps only the last
// pick. Picks the previous token: the anchor (control[2]) at step 0, otherwise the argmax
// of `count` partials from draft_markov_fold_raw, written to ids[step - 1]. Below `steps`
// it then writes latent = w1[token] widened to F32, and confidence[step], the confidence
// head's acceptance probability of the draft this step picks: sigmoid(bf16(bf16(conf_w ·
// [y[step + 1]; w1[token]]) + conf_b)), as the 2DSD runner rounds it. A token outside
// [0, vocab) has a zero embedding. One block of 256 threads.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_dflash_step(int32_t step, int32_t steps, const float* partial_value,
                  const int32_t* partial_index, int32_t count, const int32_t* control,
                  int32_t* ids, const __nv_bfloat16* w1, int32_t vocab, const __nv_bfloat16* y,
                  const __nv_bfloat16* conf_w, float conf_b, float* latent, float* confidence) {
    __shared__ int32_t picked;
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp == 0) {
        int32_t token;
        if (step == 0) {
            token = control[2];
        } else {
            float value = -INFINITY;
            int32_t index = INT32_MAX;
            for (int i = lane; i < count; i += 32) {
                if (better(partial_value[i], partial_index[i], value, index)) {
                    value = partial_value[i];
                    index = partial_index[i];
                }
            }
            warp_best(value, index);
            token = index == INT32_MAX ? 0 : index;
        }
        if (lane == 0) {
            picked = token >= 0 && token < vocab ? token : -1;
            if (step > 0) {
                ids[step - 1] = token;
            }
        }
    }
    __syncthreads();
    if (step >= steps) {
        return;
    }
    const int32_t token = picked;
    const int t = threadIdx.x;
    const float e = token >= 0 ? bf(w1[size_t(token) * kRank + t]) : 0.f;
    latent[t] = e;
    const __nv_bfloat16* row = y + size_t(step + 1) * kHidden;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const int c = t + i * kRowThreads;
        acc = fmaf(bf(row[c]), bf(conf_w[c]), acc);
    }
    acc = fmaf(e, bf(conf_w[kHidden + t]), acc);
    const float logit = round_bf16(__fadd_rn(round_bf16(block_sum(acc)), conf_b));
    if (t == 0) {
        confidence[step] = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-logit)));
    }
}

// One Markov step, or with step == steps only the last pick. Picks the previous step's
// token: the anchor (control[2]) at step 0, otherwise the argmax of `count` partials
// from draft_markov_fold, written to ids[step - 1], with its confidence, the softmax
// probability exp(logit - cap) / sum of the `count` partial sums, at most 1, written to
// confidence[step - 1]. When the request samples (`race`, see StepRace), the partials
// hold noisy scores, and the confidence is the largest probability under softmax(logit)
// instead, exp(peak - cap) / sum, from each block's largest logit in partial_peak. Then, for state element j (one warp
// each), the three rnn_proj rows j, 256 + j and 512 + j times [state; w1[token]] with
// linear.cu's split GEMV order, and the gate of draft_markov_gate: writes the new state
// to state_out and the latent to latent. state_in is unused at step 0, where the state
// is zero. Grid 32, 256 threads.
extern "C" __global__ void __launch_bounds__(kStepWarps * 32)
draft_markov_step(int32_t pdl, int32_t step, int32_t steps, const float* partial_value,
                  const int32_t* partial_index, const float* partial_sum, int32_t count,
                  float softcap, float* confidence, const int32_t* control,
                  int32_t* ids, const __nv_bfloat16* w1, int32_t vocab,
                  const __nv_bfloat16* rnn_state, const float* context, const float* bias,
                  const float* state_in, float* state_out, float* latent,
                  const float* partial_peak, const race::DraftRace* race) {
    constexpr int kK = 2 * kRank;  // rnn_state is [768, 512]
    __shared__ __align__(16) float x[kK];
    __shared__ int32_t picked;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int j = blockIdx.x * kStepWarps + warp;
    const bool pick_only = step >= steps;

    // Weight loads first: no kernel writes them. A branch keeps pdl_wait after them.
    uint4 w[3][2];
#pragma unroll
    for (int part = 0; part < 3; ++part) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            w[part][h] = pick_only ? make_uint4(0, 0, 0, 0)
                                   : load_weight(rnn_state + size_t(part * kRank + j) * kK +
                                                 (h * 32 + lane) * 8);
        }
    }
    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();

    if (warp == 0) {
        int32_t token;
        bool valid = true;
        if (step == 0) {
            token = control[2];
            valid = token >= 0 && token < vocab;
        } else {
            const bool sampled = race != nullptr && race->temperature > 0.f;
            float value = -INFINITY;
            int32_t index = INT32_MAX;
            float total = 0.f;
            float peak = -INFINITY;
            for (int i = lane; i < count; i += 32) {
                if (better(partial_value[i], partial_index[i], value, index)) {
                    value = partial_value[i];
                    index = partial_index[i];
                }
                total += partial_sum[i];
                if (sampled) {
                    peak = fmaxf(peak, partial_peak[i]);
                }
            }
            warp_best(value, index);
            total = warp_sum(total);
            token = index == INT32_MAX ? 0 : index;
            if (sampled) {
#pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
                }
            }
            if (lane == 0 && blockIdx.x == 0) {
                const float p = __expf((sampled ? peak : value) - softcap) / total;
                confidence[step - 1] = total > 0.f ? fminf(p, 1.f) : 0.f;
            }
        }
        if (lane == 0) {
            picked = valid ? token : -1;
            if (step > 0 && blockIdx.x == 0) {
                ids[step - 1] = token;
            }
        }
    }
    __syncthreads();
    if (pick_only) {
        return;
    }
    const int32_t token = picked;
    for (int i = threadIdx.x; i < kRank; i += kStepWarps * 32) {
        x[i] = step == 0 ? 0.f : state_in[i];
        x[kRank + i] = token >= 0 ? bf(w1[size_t(token) * kRank + i]) : 0.f;
    }
    __syncthreads();

    // linear.cu's split GEMV for k = 512: warps 0 and 1 of a row's block each sum one
    // 16-byte vector per lane, the first warp adds the second's sum, then six zero sums.
    float raw[3];
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        const float a = butterfly(dot8(w[part][0], x, lane, 0.f));
        const float b = butterfly(dot8(w[part][1], x, 32 + lane, 0.f));
        float sum = a + b;
#pragma unroll
        for (int zero = 0; zero < kStepWarps - 2; ++zero) {
            sum += 0.f;
        }
        raw[part] = sum;
    }
    if (lane != 0) {
        return;
    }
    float r[3];
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        const int c = part * kRank + j;
        r[part] = round_bf16(__fadd_rn(__fadd_rn(context[c], bias[c]), raw[part]));
    }
    const float state = x[j];
    const float sigma = round_bf16(__fdiv_rn(1.f, __fadd_rn(1.f, expf(-r[0]))));
    const float keep = round_bf16(__fmul_rn(sigma, state));
    const float update = round_bf16(__fmul_rn(round_bf16(__fsub_rn(1.f, sigma)),
                                              round_bf16(tanhf(r[1]))));
    state_out[j] = round_bf16(__fadd_rn(keep, update));
    latent[j] = round_bf16(tanhf(r[2]));
}

namespace {

constexpr int kFoldWarps = 8;
constexpr int kFoldGroup = 16;  // rows a warp sums at once, one 16-byte load per lane each

}  // namespace

// One Markov step's logits and the first pass of their argmax, fused with the product
// fold_weight · latent (fold_weight BF16 [rows, 256], latent F32 [256]): each row sums
// as linear.cu's F32-input GEMV for k = 256, then logit = bf16(cap tanh(bf16(base +
// bf16(fold_bias + acc)) / cap)) as draft_markov_logits. Writes the logits below `vocab`
// to `logits` if it is not null, each block's best (value, index) to partial_value
// and partial_index, and each block's sum of exp(logit - cap) to partial_sum. With
// `reverse` set, the warps walk the rows from the end, so consecutive steps meet the rows
// the previous one read last while they are still in L2. When the request samples
// (`race` with `control` and `step`, see StepRace), the values are noisy scores, and each
// block's largest logit goes to partial_peak.
extern "C" __global__ void __launch_bounds__(kFoldWarps * 32)
draft_markov_fold(int32_t pdl, int32_t reverse, const __nv_bfloat16* fold_weight,
                  const __nv_bfloat16* fold_bias, const __nv_bfloat16* base, const float* latent,
                  int32_t vocab, float softcap, __nv_bfloat16* logits, float* partial_value,
                  int32_t* partial_index, float* partial_sum, const race::DraftRace* race,
                  const int32_t* control, int32_t step, float* partial_peak) {
    __shared__ __align__(16) float z[kRank];
    __shared__ float warp_sums[kFoldWarps];
    __shared__ float warp_peaks[kFoldWarps];
    __shared__ float best_value[kFoldWarps];
    __shared__ int32_t best_index[kFoldWarps];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int groups = (vocab + kFoldGroup - 1) / kFoldGroup;
    const int stride = gridDim.x * kFoldWarps;
    const int first = blockIdx.x * kFoldWarps + warp;
    auto group_of = [&](int g) { return reverse ? groups - 1 - g : g; };
    // Rows past the end load the last row, so no load sits behind a branch; their sums
    // go unused.
    auto load = [&](int g, uint4 (&wv)[kFoldGroup]) {
        const int row0 = group_of(g) * kFoldGroup;
#pragma unroll
        for (int i = 0; i < kFoldGroup; ++i) {
            wv[i] = load_weight(fold_weight + size_t(min(row0 + i, vocab - 1)) * kRank + lane * 8);
        }
    };

    uint4 wv[kFoldGroup];
    if (first < groups) {
        load(first, wv);
    }
    if (pdl) {
        pdl_wait();
    }
    pdl_trigger();
    const StepRace r = step_race(race, control, step);
    z[threadIdx.x] = latent[threadIdx.x];
    __syncthreads();

    float value = -INFINITY;
    int32_t index = INT32_MAX;
    float sum = 0.f;
    float peak = -INFINITY;
    for (int g = first; g < groups; g += stride) {
        float mine = 0.f;
#pragma unroll
        for (int i = 0; i < kFoldGroup; ++i) {
            const float acc = butterfly(dot8(wv[i], z, lane, 0.f));
            if (lane == i) {
                mine = acc;
            }
        }
        const int c = group_of(g) * kFoldGroup + lane;
        if (g + stride < groups) {
            load(g + stride, wv);
        }
        if (lane < kFoldGroup && c < vocab) {
            const float bias = round_bf16(__fadd_rn(bf(fold_bias[c]), mine));
            const float total = round_bf16(__fadd_rn(bf(base[c]), bias));
            const __nv_bfloat16 logit =
                __float2bfloat16_rn(__fmul_rn(tanhf(__fdiv_rn(total, softcap)), softcap));
            if (logits != nullptr) {
                logits[c] = logit;
            }
            sum += r.weight(bf(logit), softcap);
            peak = fmaxf(peak, bf(logit));
            const float score = r.score(bf(logit), c, value);
            if (better(score, c, value, index)) {
                value = score;
                index = c;
            }
        }
    }
    block_partial_sum(sum, warp_sums, partial_sum);
    if (r.on) {
        block_partial_max(peak, warp_peaks, partial_peak);
    }
    warp_best(value, index);
    if (lane == 0) {
        best_value[warp] = value;
        best_index[warp] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kFoldWarps; ++w) {
            if (better(best_value[w], best_index[w], value, index)) {
                value = best_value[w];
                index = best_index[w];
            }
        }
        partial_value[blockIdx.x] = value;
        partial_index[blockIdx.x] = index;
    }
}

// ---------------------------------------------------------------------------------------
// Approximations. A draft token changes only how often the target accepts, so the draft
// may trade its numerics for time: FP8 weights, and a head over a shortlist of tokens.

namespace {

constexpr float kE4m3Max = 448.f;

__device__ __forceinline__ float2 e4m3x2(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// The 16 E4M3 values of a 16-byte vector, widened.
__device__ __forceinline__ void e4m3x16(uint4 v, float (&w)[16]) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = e4m3x2(words[i] & 0xffffu);
        const float2 b = e4m3x2(words[i] >> 16);
        w[4 * i] = a.x;
        w[4 * i + 1] = a.y;
        w[4 * i + 2] = b.x;
        w[4 * i + 3] = b.y;
    }
}

}  // namespace

// Quantizes rows of a BF16 matrix [*, k] to E4M3 with one F32 scale per row, as
// linear_fp8.cu's quantize_e4m3_rows: row r of the output (at first + r) is source row
// ids[r], or r without ids. One block of 256 threads per row.
extern "C" __global__ void __launch_bounds__(256)
draft_quantize_rows(const __nv_bfloat16* w, int32_t k, const int32_t* ids, int32_t first,
                    uint8_t* q, float* scale) {
    __shared__ float warp_max[8];
    const int row = blockIdx.x;
    const __nv_bfloat16* src = w + size_t(ids != nullptr ? ids[row] : row) * k;
    float amax = 0.f;
    for (int i = threadIdx.x; i < k; i += 256) {
        amax = fmaxf(amax, fabsf(bf(src[i])));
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
    for (int i = 1; i < 8; ++i) {
        amax = fmaxf(amax, warp_max[i]);
    }
    const float s = amax / kE4m3Max;
    if (threadIdx.x == 0) {
        scale[first + row] = s;
    }
    uint8_t* dst = q + size_t(first + row) * k;
    for (int i = threadIdx.x; i < k; i += 256) {
        const float v = s > 0.f ? bf(src[i]) / s : 0.f;
        dst[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

// dst[first + r] = src[ids[r]] for rows of k BF16 elements. One block per row.
extern "C" __global__ void draft_gather_rows(const __nv_bfloat16* src, int32_t k,
                                             const int32_t* ids, int32_t first,
                                             __nv_bfloat16* dst) {
    const size_t from = size_t(ids[blockIdx.x]) * k;
    const size_t to = size_t(first + blockIdx.x) * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[to + i] = src[from + i];
    }
}

namespace {

constexpr int kF8Tile = 3072;  // input columns staged in shared memory at once
constexpr int kF8MaxM = 8;     // input rows
constexpr int kF8Rows = 2;     // weight rows per warp
constexpr int kF8Loads = kF8Tile / 16 / 32;  // 16-byte loads per lane and row per tile
constexpr int kF8MaxSegments = 10;
// Dynamic shared memory of draft_gemm_fp8, F8_SMEM in src/ops/draft.rs.
constexpr int kF8Smem = kF8MaxM * kF8Tile * 2;
static_assert(kF8Smem == 49152, "F8_SMEM in src/ops/draft.rs");

struct F8Segment {
    const uint8_t* w;
    const float* scale;
    __nv_bfloat16* out;
    int rows;
    int ld;  // elements between output rows
    // Row groups of this segment and every segment before it.
    int block_end;
};

struct F8Batch {
    F8Segment seg[kF8MaxSegments];
    const __nv_bfloat16* x;
    int count;
    int m;
    int k;
};

// Stages columns t0 .. t0 + len of the first m rows of x (row stride k) in xs, zeroing
// rows m to 7.
__device__ __forceinline__ void stage_x(__nv_bfloat16* xs, const __nv_bfloat16* x, int m, int k,
                                        int t0, int len) {
    const int vecs = len / 8;
    for (int i = threadIdx.x; i < kF8MaxM * vecs; i += blockDim.x) {
        const int r = i / vecs, c = i % vecs;
        const uint4 v = r < m ? *reinterpret_cast<const uint4*>(x + size_t(r) * k + t0 + c * 8)
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(xs + r * kF8Tile + c * 8) = v;
    }
}

}  // namespace

// out[i, n] = bf16(scale[n] * sum_j x[i, j] w[n, j]) for up to 8 input rows x (BF16
// [m, k]) and E4M3 weights w [rows, k] with one F32 scale per row, for up to 10 products
// that share x. A group of 16 weight rows is one warp's 2 rows for each of 8 warps; each
// warp sums its rows against all input rows, 16 columns per lane load, and lanes reduce
// with a butterfly. The blocks loop over the groups. x sits in shared memory: staged
// once when k is at most 3072, otherwise in tiles of 3072 columns per group. k is a
// multiple of 16.
extern "C" __global__ void __launch_bounds__(256, 2)
draft_gemm_fp8(const __grid_constant__ F8Batch b) {
    extern __shared__ __align__(16) unsigned char f8_smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(f8_smem);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int k = b.k;
    const bool once = k <= kF8Tile;
    const int groups = b.seg[b.count - 1].block_end;
    pdl_wait();
    pdl_trigger();
    if (once) {
        stage_x(xs, b.x, b.m, k, 0, k);
        __syncthreads();
    }
    for (int group = blockIdx.x; group < groups; group += gridDim.x) {
        int s = 0;
        int group_begin = 0;
        while (s + 1 < b.count && group >= b.seg[s].block_end) {
            group_begin = b.seg[s].block_end;
            ++s;
        }
        const F8Segment& seg = b.seg[s];
        const int row0 = ((group - group_begin) * 8 + warp) * kF8Rows;
        float acc[kF8Rows][kF8MaxM];
#pragma unroll
        for (int r = 0; r < kF8Rows; ++r) {
#pragma unroll
            for (int i = 0; i < kF8MaxM; ++i) {
                acc[r][i] = 0.f;
            }
        }
        for (int t0 = 0; t0 < k; t0 += kF8Tile) {
            const int len = min(kF8Tile, k - t0);
            const int chunks = len / 16;
            uint4 wv[kF8Rows][kF8Loads];
            // Out-of-range rows and chunks load the last ones, so no load sits behind a
            // branch; their products go unused.
#pragma unroll
            for (int r = 0; r < kF8Rows; ++r) {
                const size_t row = min(row0 + r, seg.rows - 1);
#pragma unroll
                for (int j = 0; j < kF8Loads; ++j) {
                    const int c = min(lane + 32 * j, chunks - 1);
                    wv[r][j] = load_weight(seg.w + row * k + t0 + c * 16);
                }
            }
            if (!once) {
                __syncthreads();
                stage_x(xs, b.x, b.m, k, t0, len);
                __syncthreads();
            }
#pragma unroll
            for (int j = 0; j < kF8Loads; ++j) {
                const int c = lane + 32 * j;
                if (c >= chunks) {
                    break;
                }
                float w[kF8Rows][16];
#pragma unroll
                for (int r = 0; r < kF8Rows; ++r) {
                    e4m3x16(wv[r][j], w[r]);
                }
#pragma unroll
                for (int i = 0; i < kF8MaxM; ++i) {
                    const __nv_bfloat16* xr = xs + i * kF8Tile + c * 16;
                    const uint4 xa = *reinterpret_cast<const uint4*>(xr);
                    const uint4 xb = *reinterpret_cast<const uint4*>(xr + 8);
                    const float xv[16] = {lo(xa.x), hi(xa.x), lo(xa.y), hi(xa.y),
                                          lo(xa.z), hi(xa.z), lo(xa.w), hi(xa.w),
                                          lo(xb.x), hi(xb.x), lo(xb.y), hi(xb.y),
                                          lo(xb.z), hi(xb.z), lo(xb.w), hi(xb.w)};
#pragma unroll
                    for (int r = 0; r < kF8Rows; ++r) {
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            acc[r][i] = fmaf(w[r][e], xv[e], acc[r][i]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kF8Rows; ++r) {
#pragma unroll
            for (int i = 0; i < kF8MaxM; ++i) {
                acc[r][i] = butterfly(acc[r][i]);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kF8Rows; ++r) {
                const int row = row0 + r;
                if (row < seg.rows) {
                    const float sc = seg.scale[row];
#pragma unroll
                    for (int i = 0; i < kF8MaxM; ++i) {
                        if (i < b.m) {
                            seg.out[size_t(i) * seg.ld + row] =
                                __float2bfloat16_rn(acc[r][i] * sc);
                        }
                    }
                }
            }
        }
    }
}

namespace {

// A Markov logit from its pre-cap total: bf16(cap tanh(total / cap)).
__device__ __forceinline__ float step_logit(float total, float softcap) {
    return bf(__float2bfloat16_rn(__fmul_rn(tanhf(__fdiv_rn(total, softcap)), softcap)));
}

// Reduces each thread's best (value, index) over the block into partial[blockIdx.x].
__device__ void fold_partial(float value, int32_t index, float* best_value, int32_t* best_index,
                             float* partial_value, int32_t* partial_index) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    warp_best(value, index);
    if (lane == 0) {
        best_value[warp] = value;
        best_index[warp] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < int(blockDim.x / 32); ++w) {
            if (better(best_value[w], best_index[w], value, index)) {
                value = best_value[w];
                index = best_index[w];
            }
        }
        partial_value[blockIdx.x] = value;
        partial_index[blockIdx.x] = index;
    }
}

}  // namespace

namespace {

// The body of draft_markov_fold_any and draft_markov_fold_raw. Without kCapped the logit
// is the uncapped bf16(base[n] + bf16(fold_bias[n] + acc)) and the sums stay zero.
template <bool kCapped>
__device__ __forceinline__ void fold_any(const void* weight, const float* scale,
                                         const __nv_bfloat16* fold_bias,
                                         const __nv_bfloat16* base, const float* latent,
                                         int32_t rows, const int32_t* count,
                                         const int32_t* map, float softcap,
                                         float* partial_value, int32_t* partial_index,
                                         float* partial_sum, const race::DraftRace* race,
                                         const int32_t* control, int32_t step,
                                         float* partial_peak) {
    __shared__ __align__(16) float z[kRank];
    __shared__ float warp_sums[kFoldWarps];
    __shared__ float warp_peaks[kFoldWarps];
    __shared__ float best_value[kFoldWarps];
    __shared__ int32_t best_index[kFoldWarps];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    pdl_wait();
    pdl_trigger();
    if (count != nullptr) {
        rows = *count;
    }
    const StepRace r = step_race(race, control, step);
    z[threadIdx.x] = latent[threadIdx.x];
    __syncthreads();
    const bool fp8 = scale != nullptr;
    const int groups = (rows + kFoldGroup - 1) / kFoldGroup;
    const int stride = gridDim.x * kFoldWarps;
    float value = -INFINITY;
    int32_t index = INT32_MAX;
    float sum = 0.f;
    float peak = -INFINITY;
    for (int g = blockIdx.x * kFoldWarps + warp; g < groups; g += stride) {
        const int row0 = g * kFoldGroup;
        float mine = 0.f;
        if (fp8) {
            // A row is 256 bytes: lanes 0-15 take 16 bytes each, lanes 16-31 the next row.
            uint4 wv[kFoldGroup / 2];
#pragma unroll
            for (int i = 0; i < kFoldGroup / 2; ++i) {
                const int row = min(row0 + 2 * i + lane / 16, rows - 1);
                wv[i] = load_weight(static_cast<const uint8_t*>(weight) + size_t(row) * kRank +
                                    (lane % 16) * 16);
            }
#pragma unroll
            for (int i = 0; i < kFoldGroup / 2; ++i) {
                float w[16];
                e4m3x16(wv[i], w);
                float acc = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    acc = fmaf(w[e], z[(lane % 16) * 16 + e], acc);
                }
#pragma unroll
                for (int offset = 8; offset >= 1; offset /= 2) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, offset);
                }
                // Lane 0 holds row 2i, lane 16 row 2i + 1.
                const float other = __shfl_sync(0xffffffffu, acc, 16);
                if (lane == 2 * i) {
                    mine = acc;
                }
                if (lane == 2 * i + 1) {
                    mine = other;
                }
            }
        } else {
            uint4 wv[kFoldGroup];
#pragma unroll
            for (int i = 0; i < kFoldGroup; ++i) {
                wv[i] = load_weight(static_cast<const __nv_bfloat16*>(weight) +
                                    size_t(min(row0 + i, rows - 1)) * kRank + lane * 8);
            }
#pragma unroll
            for (int i = 0; i < kFoldGroup; ++i) {
                const float acc = butterfly(dot8(wv[i], z, lane, 0.f));
                if (lane == i) {
                    mine = acc;
                }
            }
        }
        const int n = row0 + lane;
        if (lane < kFoldGroup && n < rows) {
            if (fp8) {
                mine *= scale[n];
            }
            const float bias = round_bf16(__fadd_rn(bf(fold_bias[n]), mine));
            const float total = round_bf16(__fadd_rn(bf(base[n]), bias));
            float logit = total;
            if constexpr (kCapped) {
                logit = step_logit(total, softcap);
                sum += r.weight(logit, softcap);
                peak = fmaxf(peak, logit);
            }
            const int32_t token = map != nullptr ? map[n] : n;
            const float score = r.score(logit, token, value);
            if (better(score, token, value, index)) {
                value = score;
                index = token;
            }
        }
    }
    block_partial_sum(sum, warp_sums, partial_sum);
    if (r.on) {
        block_partial_max(peak, warp_peaks, partial_peak);
    }
    fold_partial(value, index, best_value, best_index, partial_value, partial_index);
}

}  // namespace

// One Markov step's logits and the first pass of their argmax over head rows that are
// FP8, a shortlist, or both: row n's fold product is sum_j w[n, j] latent[j], times
// scale[n] when the weights are E4M3 (`scale` not null), else BF16. Then logit =
// bf16(cap tanh(bf16(base[n] + bf16(fold_bias[n] + acc)) / cap)). The rows are
// `rows` or, with `count` not null, *count; row n stands for token map[n], or n without
// a map. Each block writes its best (value, token) pair and its sum of exp(logit - cap)
// to the partials. When the request samples (`race`, as draft_markov_fold), the values
// are noisy scores of the tokens, and each block's largest logit goes to partial_peak.
extern "C" __global__ void __launch_bounds__(kFoldWarps * 32)
draft_markov_fold_any(const void* weight, const float* scale, const __nv_bfloat16* fold_bias,
                      const __nv_bfloat16* base, const float* latent, int32_t rows,
                      const int32_t* count, const int32_t* map, float softcap,
                      float* partial_value, int32_t* partial_index, float* partial_sum,
                      const race::DraftRace* race, const int32_t* control, int32_t step,
                      float* partial_peak) {
    fold_any<true>(weight, scale, fold_bias, base, latent, rows, count, map, softcap,
                   partial_value, partial_index, partial_sum, race, control, step,
                   partial_peak);
}

// draft_markov_fold_any without the softcap, for a head whose argmax reads the uncapped
// logits (the 2DSD runner's DSpark drafts): logit = bf16(base[n] + bf16(fold_bias[n] +
// acc)). The softcap is monotone, but in BF16 it maps neighbouring logits to one value,
// which changes the first-index tie-break. The partial sums are zero.
extern "C" __global__ void __launch_bounds__(kFoldWarps * 32)
draft_markov_fold_raw(const void* weight, const float* scale, const __nv_bfloat16* fold_bias,
                      const __nv_bfloat16* base, const float* latent, int32_t rows,
                      const int32_t* count, const int32_t* map, float* partial_value,
                      int32_t* partial_index, float* partial_sum) {
    fold_any<false>(weight, scale, fold_bias, base, latent, rows, count, map, 1.f,
                    partial_value, partial_index, partial_sum, nullptr, nullptr, 0, nullptr);
}

// ---------------------------------------------------------------------------------------
// The exact Markov argmax, pruned. A step's logit of row c is
// L(acc_c) = logit(bf16(base_c + bf16(fold_bias_c + acc_c))), acc_c = fold_weight[c] · z,
// and each operation is monotone in acc_c. An E4M3 copy of the fold, which stays in L2
// across the steps, gives an estimate ã_c with |acc_c - ã_c| <= err_c: the L1 norm of the
// row's quantization residual (the latent is a BF16 tanh, |z_k| <= 1), plus room for the
// F32 rounding of both sums. So L(ã_c - err_c) <= L_c <= L(ã_c + err_c). With L* the
// largest lower bound, a row whose upper bound is below L* has a smaller logit than some
// other row and cannot be the argmax, ties included. Each bound widens by one BF16 step,
// so a tanhf that is not monotone by an ulp cannot drop the argmax. Only the remaining
// rows get the exact BF16 product, in draft_markov_fold's arithmetic, so the argmax is the
// one draft_markov_fold finds.

namespace {

// The next BF16 value above or below v, a BF16 value.
__device__ __forceinline__ float bf16_up(float v) {
    uint32_t b = __float_as_uint(v) >> 16;
    b = b == 0x8000u ? 0x0001u : (b & 0x8000u) ? b - 1 : b + 1;
    return __uint_as_float(b << 16);
}

__device__ __forceinline__ float bf16_down(float v) {
    uint32_t b = __float_as_uint(v) >> 16;
    b = b == 0x0000u ? 0x8001u : (b & 0x8000u) ? b + 1 : b - 1;
    return __uint_as_float(b << 16);
}

// The logit of row c when its fold product is a.
__device__ __forceinline__ float logit_at(float base, float fold_bias, float a, float softcap) {
    const float bias = round_bf16(__fadd_rn(fold_bias, a));
    return step_logit(round_bf16(__fadd_rn(base, bias)), softcap);
}

}  // namespace

// err[c] for the pruned argmax: sum_k |w[c, k] - scale[c] q[c, k]| + 2^-18 sum_k |w[c, k]|,
// in F64 and rounded up, for the BF16 fold w and its E4M3 copy (q, scale). One warp per
// row.
extern "C" __global__ void __launch_bounds__(256)
draft_fold_error(const __nv_bfloat16* w, const uint8_t* q, const float* scale, int32_t rows,
                 float* err) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    double residual = 0.0, norm = 0.0;
    const double s = scale[row];
    for (int k = lane; k < kRank; k += 32) {
        const double wv = bf(w[size_t(row) * kRank + k]);
        const __half_raw h = __nv_cvt_fp8_to_halfraw(q[size_t(row) * kRank + k], __NV_E4M3);
        const double qv = __half2float(*reinterpret_cast<const __half*>(&h));
        residual += fabs(wv - s * qv);
        norm += fabs(wv);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        residual += __shfl_xor_sync(0xffffffffu, residual, offset);
        norm += __shfl_xor_sync(0xffffffffu, norm, offset);
    }
    if (lane == 0) {
        err[row] = __double2float_ru(residual + norm * 0x1p-18);
    }
}

// The bounds of one step's logits from the E4M3 fold (q, scale) and err: writes each
// row's upper bound to upper[c] and each block's largest lower bound to
// lower[blockIdx.x], and each block's sum of exp(logit - cap) over the estimates' logits
// to partial_sum[blockIdx.x], for the confidence. A warp takes 32 rows at a time: a row is 256 bytes, so lanes 0-15
// load 16 bytes each of one row and lanes 16-31 of the next, and after the sums lane j
// finishes row j with coalesced loads of its scale, error, base logit and fold bias.
// With `reverse` set, the warps walk the rows from the end, so consecutive steps meet the
// rows the previous one read last while they are still in L2. When the request samples
// (`race`, see StepRace), both bounds become bounds of the noisy score: each widens by a
// BF16 step first, as draft_markov_exact widens greedy bounds, then takes sample_race's
// scaling and the row's noise. The rounded product and sum are monotone, so the bounds
// hold for the exact row's noisy score, and the pruning stays exact. Each block's largest
// estimated logit goes to partial_peak.
// Grid FOLD_BLOCKS, 256 threads.
extern "C" __global__ void __launch_bounds__(kFoldWarps * 32)
draft_markov_bound(int32_t reverse, const uint8_t* q, const float* scale, const float* err,
                   const __nv_bfloat16* fold_bias, const __nv_bfloat16* base,
                   const float* latent, int32_t vocab, float softcap, float* upper,
                   float* lower, float* partial_sum, const race::DraftRace* race,
                   const int32_t* control, int32_t step, float* partial_peak) {
    constexpr int kRowsPerGroup = 32;
    constexpr int kPairs = kRowsPerGroup / 2;
    __shared__ __align__(16) float z[kRank];
    __shared__ float block_lower[kFoldWarps];
    __shared__ float warp_sums[kFoldWarps];
    __shared__ float warp_peaks[kFoldWarps];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int groups = (vocab + kRowsPerGroup - 1) / kRowsPerGroup;
    const int stride = gridDim.x * kFoldWarps;
    pdl_wait();
    pdl_trigger();
    const StepRace r = step_race(race, control, step);
    z[threadIdx.x] = latent[threadIdx.x];
    __syncthreads();
    float zl[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        zl[e] = z[(lane % 16) * 16 + e];
    }
    float best = -INFINITY;
    float sum = 0.f;
    float peak = -INFINITY;
    for (int g = blockIdx.x * kFoldWarps + warp; g < groups; g += stride) {
        const int row0 = (reverse ? groups - 1 - g : g) * kRowsPerGroup;
        // Rows past the end read the last row, so no load sits behind a branch.
        const int c = min(row0 + lane, vocab - 1);
        const float sc = scale[c], e = err[c];
        const float b = bf(base[c]), fb = bf(fold_bias[c]);
        float mine = 0.f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 wv[kPairs / 2];
#pragma unroll
            for (int i = 0; i < kPairs / 2; ++i) {
                const int row = min(row0 + 2 * (half * kPairs / 2 + i) + lane / 16, vocab - 1);
                wv[i] = load_weight(q + size_t(row) * kRank + (lane % 16) * 16);
            }
#pragma unroll
            for (int i = 0; i < kPairs / 2; ++i) {
                float w[16];
                e4m3x16(wv[i], w);
                float a = 0.f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    a = fmaf(w[k], zl[k], a);
                }
#pragma unroll
                for (int offset = 8; offset >= 1; offset /= 2) {
                    a += __shfl_xor_sync(0xffffffffu, a, offset);
                }
                // Lanes 0-15 hold row 2p, lanes 16-31 row 2p + 1, for pair p.
                const int p = half * kPairs / 2 + i;
                const float v = __shfl_sync(0xffffffffu, a, (lane % 2) * 16);
                if (lane / 2 == p) {
                    mine = v;
                }
            }
        }
        if (row0 + lane < vocab) {
            const float estimate = mine * sc;
            const float low = logit_at(b, fb, estimate - e, softcap);
            const float high = logit_at(b, fb, estimate + e, softcap);
            const float mid = logit_at(b, fb, estimate, softcap);
            if (r.on) {
                const float noise = race::race_boost(r.key, row0 + lane);
                best = fmaxf(best, __fadd_rn(__fmul_rn(bf16_down(low), r.inv_t), noise));
                upper[row0 + lane] = __fadd_rn(__fmul_rn(bf16_up(high), r.inv_t), noise);
                peak = fmaxf(peak, mid);
            } else {
                best = fmaxf(best, low);
                upper[row0 + lane] = high;
            }
            sum += r.weight(mid, softcap);
        }
    }
    block_partial_sum(sum, warp_sums, partial_sum);
    if (r.on) {
        block_partial_max(peak, warp_peaks, partial_peak);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, offset));
    }
    if (lane == 0) {
        block_lower[warp] = best;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kFoldWarps; ++w) {
            best = fmaxf(best, block_lower[w]);
        }
        lower[blockIdx.x] = best;
    }
}

// The exact argmax of one step over the rows draft_markov_bound leaves in the running:
// those whose upper bound, one BF16 step up, reaches the largest of the `count` lower
// bounds, one BF16 step down. Each such row gets draft_markov_fold's arithmetic. Writes
// each block's best (value, index) to the partials. When the request samples (`race`),
// the bounds are of noisy scores and already widened (draft_markov_bound), and the
// values are noisy scores. Grid FOLD_BLOCKS, 256 threads.
extern "C" __global__ void __launch_bounds__(kFoldWarps * 32)
draft_markov_exact(const __nv_bfloat16* fold_weight, const __nv_bfloat16* fold_bias,
                   const __nv_bfloat16* base, const float* latent, const float* upper,
                   const float* lower, int32_t count, int32_t vocab, float softcap,
                   float* partial_value, int32_t* partial_index, const race::DraftRace* race,
                   const int32_t* control, int32_t step) {
    __shared__ __align__(16) float z[kRank];
    __shared__ float floor_s;
    __shared__ float best_value[kFoldWarps];
    __shared__ int32_t best_index[kFoldWarps];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    pdl_wait();
    pdl_trigger();
    const StepRace r = step_race(race, control, step);
    z[threadIdx.x] = latent[threadIdx.x];
    if (warp == 0) {
        float m = -INFINITY;
        for (int i = lane; i < count; i += 32) {
            m = fmaxf(m, lower[i]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
        }
        if (lane == 0) {
            floor_s = r.on ? m : bf16_down(m);
        }
    }
    __syncthreads();
    const float floor = floor_s;
    float value = -INFINITY;
    int32_t index = INT32_MAX;
    const int stride = gridDim.x * kFoldWarps * 32;
    for (int c0 = (blockIdx.x * kFoldWarps + warp) * 32; c0 < vocab; c0 += stride) {
        const int c = c0 + lane;
        const bool keep = c < vocab && (r.on ? upper[c] : bf16_up(upper[c])) >= floor;
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        while (mask != 0) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1;
            const int row = c0 + bit;
            const uint4 w = load_weight(fold_weight + size_t(row) * kRank + lane * 8);
            const float acc = butterfly(dot8(w, z, lane, 0.f));
            if (lane == bit) {
                const float bias = round_bf16(__fadd_rn(bf(fold_bias[row]), acc));
                const float total = round_bf16(__fadd_rn(bf(base[row]), bias));
                const float logit = bf(
                    __float2bfloat16_rn(__fmul_rn(tanhf(__fdiv_rn(total, softcap)), softcap)));
                const float score = r.on ? r.noisy(logit, row) : logit;
                if (better(score, row, value, index)) {
                    value = score;
                    index = row;
                }
            }
        }
    }
    fold_partial(value, index, best_value, best_index, partial_value, partial_index);
}

// ---------------------------------------------------------------------------------------
// DFlash 2: the block convolutions, the top-16 candidates and the selector's walk. The
// numerics follow SGLang's DFlash 2 kernels: the convolutions run in F32 and round once,
// the selector's correction is a BF16 product of BF16 factors.

namespace {

constexpr int kConvGroup = 16;                          // channels per coefficient
constexpr int kConvGroups = kHidden / kConvGroup;       // 144
constexpr int kConvTaps = 2;
constexpr int kConvCoefficients = 2 * kConvTaps * kConvGroups;  // 576 per row
constexpr int kConvThreads = 96;                        // 96 threads x 8 = 768 channels/block (3 blocks/row)
constexpr int kConvNormThreads = 288;                   // 288 threads x 8 = 2304 channels/block
static_assert(kConvNormThreads * 8 == kHidden, "288 threads cover 2304 channels via uint4");
static_assert(kConvThreads * 8 * 3 == kHidden, "3 blocks of 96 threads cover 2304 channels");

__device__ __forceinline__ void unpack_bf16x8(uint4 packed, float (&v)[8]) {
    const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = bf_lo(w[i]);
        v[2 * i + 1] = bf_hi(w[i]);
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
    return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                      pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

// Computes 8 contiguous channels [c0 .. c0 + 7] (all inside conv group c0 / 16) of the
// two-tap convolution with preloaded base tap vectors `b0` and `b1`, bit-exact with F32
// products and sums.
__device__ __forceinline__ void conv_vec8(const __nv_bfloat16* x, const __nv_bfloat16* coef,
                                          int side, const float (&b0)[8], const float (&b1)[8],
                                          int row, int c0, float (&out)[8]) {
    const __nv_bfloat16* d = coef + size_t(row) * kConvCoefficients + side * kConvTaps * kConvGroups;
    const int g = c0 / kConvGroup;
    const float d0 = bf(d[g]);
    float x0[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(x + size_t(row) * kHidden + c0), x0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __fmul_rn(__fadd_rn(b0[i], d0), x0[i]);
    }
    if (row > 0) {
        const float d1 = bf(d[kConvGroups + g]);
        float x1[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x + size_t(row - 1) * kHidden + c0), x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = fmaf(__fadd_rn(b1[i], d1), x1[i], out[i]);
        }
    }
}

// Block sum over kConvNormThreads (288 = 9 warps) threads.
__device__ __forceinline__ float block_sum_288(float v) {
    __shared__ float partial[kConvNormThreads / 32];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) {
        partial[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kConvNormThreads / 32; ++w) {
        total += partial[w];
    }
    return total;
}

}  // namespace

// out = bf16(conv(x)) with side `side` of the coefficients, for the 8 rows of x (BF16 [8, 2304]).
// Grid: (8, 3, 1), 96 threads (24 blocks total, 8 contiguous channels per thread via uint4).
// Preloads read-only `conv_weight` before `pdl_wait()`.
extern "C" __global__ void __launch_bounds__(kConvThreads)
draft_conv(const __nv_bfloat16* x, const __nv_bfloat16* coef, int32_t side,
           const __nv_bfloat16* __restrict__ conv_weight, __nv_bfloat16* out) {
    const int row = blockIdx.x;
    const int c0 = (int(blockIdx.y) * kConvThreads + threadIdx.x) * 8;
    const __nv_bfloat16* b = conv_weight + size_t(side) * kConvTaps * kHidden;
    float b0[8], b1[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(b + c0), b0);
    if (row > 0) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(b + kHidden + c0), b1);
    }
    pdl_wait();
    pdl_trigger();
    float v[8];
    conv_vec8(x, coef, side, b0, b1, row, c0, v);
    *reinterpret_cast<uint4*>(out + size_t(row) * kHidden + c0) = pack_bf16x8(v);
}

// Output convolution fused with residual add and RMSNorm. Grid: (8, 1, 1), 288 threads
// (8 contiguous channels per thread via uint4). Preloads `conv_weight` and `weight` before `pdl_wait()`.
extern "C" __global__ void __launch_bounds__(kConvNormThreads)
draft_conv_add_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* coef,
                        const __nv_bfloat16* __restrict__ conv_weight, __nv_bfloat16* residual,
                        const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* out, float eps) {
    const int row = blockIdx.x;
    const int c0 = threadIdx.x * 8;
    const __nv_bfloat16* b = conv_weight + size_t(1) * kConvTaps * kHidden;
    float b0[8], b1[8], w[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(b + c0), b0);
    if (row > 0) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(b + kHidden + c0), b1);
    }
    unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + c0), w);
    pdl_wait();
    pdl_trigger();
    float v[8], res[8];
    conv_vec8(x, coef, 1, b0, b1, row, c0, v);
    const size_t base_index = size_t(row) * kHidden + c0;
    unpack_bf16x8(*reinterpret_cast<const uint4*>(residual + base_index), res);
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __fadd_rn(res[i], round_bf16(v[i]));
        sq = fmaf(v[i], v[i], sq);
    }
    *reinterpret_cast<uint4*>(residual + base_index) = pack_bf16x8(v);
    const float inv = inv_rms(block_sum_288(sq), kHidden, eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __fmul_rn(__fmul_rn(v[i], inv), w[i]);
    }
    *reinterpret_cast<uint4*>(out + base_index) = pack_bf16x8(v);
}

namespace {

constexpr int kTopK = 16;
constexpr int kTopkPer = 8;                            // values per thread
constexpr int kTopkThreads = 256;
constexpr int kTopkSpan = kTopkPer * kTopkThreads;     // values per block of the first pass
constexpr int kTopkWarps = kTopkThreads / 32;
constexpr int kEmptyId = INT32_MAX;

// Sorts a thread's values best first: larger, ties to the smaller id.
template <int N>
__device__ __forceinline__ void sort_desc(float (&v)[N], int32_t (&id)[N]) {
#pragma unroll
    for (int i = 1; i < N; ++i) {
#pragma unroll
        for (int j = i; j > 0; --j) {
            if (better(v[j], id[j], v[j - 1], id[j - 1])) {
                const float tv = v[j];
                v[j] = v[j - 1];
                v[j - 1] = tv;
                const int32_t ti = id[j];
                id[j] = id[j - 1];
                id[j - 1] = ti;
            }
        }
    }
}

// The best of the warp's list heads, in 16 rounds: each round the warp finds the best
// head and its lane drops it. Lane r holds round r's pick on return. Lists are sorted.
template <int N>
__device__ __forceinline__ void warp_top16(float (&v)[N], int32_t (&id)[N], float& out_v,
                                           int32_t& out_id) {
    const int lane = threadIdx.x % 32;
    out_v = -INFINITY;
    out_id = kEmptyId;
#pragma unroll 1
    for (int round = 0; round < kTopK; ++round) {
        float bv = v[0];
        int32_t bi = id[0];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == round) {
            out_v = bv;
            out_id = bi;
        }
        if (id[0] == bi && bi != kEmptyId) {
#pragma unroll
            for (int k = 0; k + 1 < N; ++k) {
                v[k] = v[k + 1];
                id[k] = id[k + 1];
            }
            v[N - 1] = -INFINITY;
            id[N - 1] = kEmptyId;
        }
    }
}

// The 16 best of the block's per-thread values, best first, into out_v and out_id
// (written by threads 0 to 15). Ids are distinct apart from kEmptyId.
__device__ void block_top16(float (&v)[kTopkPer], int32_t (&id)[kTopkPer], float* out_v,
                            int32_t* out_id) {
    __shared__ float wv[kTopkWarps * kTopK];
    __shared__ int32_t wi[kTopkWarps * kTopK];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    sort_desc(v, id);
    float pv;
    int32_t pi;
    warp_top16(v, id, pv, pi);
    if (lane < kTopK) {
        wv[warp * kTopK + lane] = pv;
        wi[warp * kTopK + lane] = pi;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int kPer = kTopkWarps * kTopK / 32;
        float lv[kPer];
        int32_t li[kPer];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            lv[k] = wv[lane + 32 * k];
            li[k] = wi[lane + 32 * k];
        }
        sort_desc(lv, li);
        warp_top16(lv, li, pv, pi);
        if (lane < kTopK) {
            out_v[lane] = pv;
            out_id[lane] = pi;
        }
    }
}

}  // namespace

// First pass of the top 16 of each row of BF16 logits: row blockIdx.y of `logits` (row
// stride `ld`) holds n values, or min(n, *count) with `count`; value i stands for token
// map[i] with `map`, else token i. Block b keeps the 16 best of values
// b * 2048 .. b * 2048 + 2047 in part_v and part_id [rows, gridDim.x, 16], best first,
// larger values first and ties to the smaller token; NaN counts as -inf.
extern "C" __global__ void __launch_bounds__(kTopkThreads)
draft_topk_partial(const __nv_bfloat16* logits, int32_t ld, int32_t n, const int32_t* count,
                   const int32_t* map, float* part_v, int32_t* part_id) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.y;
    const int limit = count != nullptr ? min(n, *count) : n;
    float v[kTopkPer];
    int32_t id[kTopkPer];
#pragma unroll
    for (int k = 0; k < kTopkPer; ++k) {
        const int i = blockIdx.x * kTopkSpan + k * kTopkThreads + threadIdx.x;
        if (i < limit) {
            const float x = bf(logits[size_t(row) * ld + i]);
            v[k] = isnan(x) ? -INFINITY : x;
            id[k] = map != nullptr ? map[i] : i;
        } else {
            v[k] = -INFINITY;
            id[k] = kEmptyId;
        }
    }
    const size_t out = (size_t(row) * gridDim.x + blockIdx.x) * kTopK;
    block_top16(v, id, part_v + out, part_id + out);
}

// Second pass: the 16 best of each row's `parts` first-pass values (at most 2048), best
// first, into values and ids [rows, 16]. One block per row.
extern "C" __global__ void __launch_bounds__(kTopkThreads)
draft_topk_merge(const float* part_v, const int32_t* part_id, int32_t parts, float* values,
                 int32_t* ids) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x;
    float v[kTopkPer];
    int32_t id[kTopkPer];
#pragma unroll
    for (int k = 0; k < kTopkPer; ++k) {
        const int i = k * kTopkThreads + threadIdx.x;
        if (i < parts) {
            v[k] = part_v[size_t(row) * parts + i];
            id[k] = part_id[size_t(row) * parts + i];
        } else {
            v[k] = -INFINITY;
            id[k] = kEmptyId;
        }
    }
    block_top16(v, id, values + size_t(row) * kTopK, ids + size_t(row) * kTopK);
}

namespace {
constexpr int kSelectWarps = kTopK;  // one warp per candidate
constexpr int kSelectSteps = kBlock - 1;
}  // namespace

// Filters DFlash 2's kTopK (=16) candidate logits in warp 0 registers using vLLM order
// (temperature * temp_scale -> top_k -> top_p -> min_p), writing normalized filtered
// probabilities `q_out[0..kTopK-1]` (0.f for filtered-out candidates) into shared memory
// and returning `inv_t = 1 / (temperature * temp_scale)`.
__device__ __forceinline__ float select_filter_16(const float* score, const race::DraftRace& d,
                                                  float* q_out) {
    const int lane = threadIdx.x & 31;
    const float alpha = (d.temp_scale > 0.f) ? d.temp_scale : 1.f;
    const float inv_t = 1.f / __fmul_rn(d.temperature, alpha);

    float sv = lane < kTopK ? score[lane] : -INFINITY;
    int32_t si = lane;

#pragma unroll
    for (int size = 2; size <= kTopK; size <<= 1) {
        const bool dir = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, sv, stride);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, si, stride);
            if (lane < kTopK) {
                const bool is_upper = (lane & stride) != 0;
                const bool want_better = dir ? !is_upper : is_upper;
                if (want_better ? better(ov, oi, sv, si) : better(sv, si, ov, oi)) {
                    sv = ov;
                    si = oi;
                }
            }
        }
    }

    const float top = __shfl_sync(0xffffffffu, sv, 0);
    bool keep = (lane < kTopK) && isfinite(sv);

    if (d.top_k > 0 && d.top_k < kTopK) {
        const float kth = __shfl_sync(0xffffffffu, sv, d.top_k - 1);
        keep = keep && (sv >= kth);
    }

    if (d.top_p < 1.f && isfinite(top)) {
        const float w = keep ? expf((sv - top) * inv_t) : 0.f;
        float tot = w;
#pragma unroll
        for (int offset = 8; offset >= 1; offset >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, offset);
        }
        float pref = w;
#pragma unroll
        for (int offset = 1; offset < kTopK; offset <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, pref, offset);
            if (lane < kTopK && lane >= offset) {
                pref += up;
            }
        }
        float strictly_above = pref - w;
#pragma unroll
        for (int offset = 1; offset < kTopK; offset <<= 1) {
            const float prev_v = __shfl_up_sync(0xffffffffu, sv, offset);
            const float prev_a = __shfl_up_sync(0xffffffffu, strictly_above, offset);
            if (lane < kTopK && lane >= offset && prev_v == sv) {
                strictly_above = prev_a;
            }
        }
        const float cutoff = d.top_p * tot;
        keep = (lane == 0 && isfinite(sv)) || (keep && strictly_above < cutoff);
    }

    if (d.min_p > 0.f && isfinite(top)) {
        keep = (lane == 0 && isfinite(sv)) || (keep && expf((sv - top) * inv_t) >= d.min_p);
    }

    const float w_kept = (keep && isfinite(top)) ? expf((sv - top) * inv_t) : 0.f;
    float q_tot = w_kept;
#pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        q_tot += __shfl_xor_sync(0xffffffffu, q_tot, offset);
    }
    const float qp = (q_tot > 0.f) ? (w_kept / q_tot) : (lane == 0 ? 1.f : 0.f);
    if (lane < kTopK) {
        q_out[si] = qp;
    }
    __syncwarp();
    return inv_t;
}

// The selector's greedy walk over `steps` draft rows (1 to 7). Row e has candidates
// ids[e, 0..16] with logits unary[e, ..] (F32 [steps, 16], best first) and the hidden
// projection hp[e] (BF16 [steps, 256]). Its predecessor t is the anchor (control[2]) for
// e = 0, else the token picked at e - 1. Candidate c scores
//   s = softcap tanh((unary[e, c] + bf16(sum_r bf16(pred[t, r] hp[e, r]) succ[c, r])) / softcap)
// with F32 sums; the walk picks the largest, ties to the earlier candidate, and its
// softmax probability over the 16 scores is the draft's confidence. Writes draft_ids and
// confidence [steps], and optionally normalized filtered probabilities q_probs [steps, 16].
// When the request samples (`race`, see DraftRace), warp 0 filters the 16 candidates by
// (top_k, top_p, min_p) at T_draft = temperature * temp_scale before the coupled Gumbel-Max
// race, while confidence remains the largest probability under softmax(s) at T=1.
extern "C" __global__ void __launch_bounds__(kSelectWarps * 32)
draft_select(const int32_t* cand, const float* unary, const __nv_bfloat16* hp,
             const __nv_bfloat16* predecessor, const __nv_bfloat16* successor, int32_t vocab,
             const int32_t* control, int32_t steps, float softcap, int32_t* draft_ids,
             float* confidence, float* q_probs, const race::DraftRace* race) {
    __shared__ float product[kRank];
    __shared__ float score[kTopK];
    __shared__ float boost[kTopK];
    __shared__ float q_sh[kTopK];
    __shared__ int32_t chosen;
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    auto row = [&](const __nv_bfloat16* table, int32_t id) {
        return id >= 0 && id < vocab
                   ? *reinterpret_cast<const uint4*>(table + size_t(id) * kRank + lane * 8)
                   : zero;
    };
    uint4 succ[kSelectSteps], pred[kSelectSteps];
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        succ[e] = e < steps ? row(successor, cand[e * kTopK + warp]) : zero;
        pred[e] = e == 0     ? (warp == 0 ? row(predecessor, control[2]) : zero)
                  : e < steps ? row(predecessor, cand[(e - 1) * kTopK + warp])
                              : zero;
    }
    if (threadIdx.x == 0) {
        chosen = 0;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        if (e >= steps) {
            break;
        }
        // The predecessor's row times the hidden projection, rounded to BF16.
        if (warp == chosen) {
            const uint4 h = *reinterpret_cast<const uint4*>(hp + size_t(e) * kRank + lane * 8);
            const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
            const uint32_t aw[4] = {pred[e].x, pred[e].y, pred[e].z, pred[e].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                product[lane * 8 + 2 * k] = round_bf16(__fmul_rn(bf_lo(aw[k]), bf_lo(hw[k])));
                product[lane * 8 + 2 * k + 1] = round_bf16(__fmul_rn(bf_hi(aw[k]), bf_hi(hw[k])));
            }
        }
        __syncthreads();
        const uint32_t sw[4] = {succ[e].x, succ[e].y, succ[e].z, succ[e].w};
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot = fmaf(product[lane * 8 + 2 * k], bf_lo(sw[k]), dot);
            dot = fmaf(product[lane * 8 + 2 * k + 1], bf_hi(sw[k]), dot);
        }
        dot = warp_sum(dot);
        const StepRace r = step_race(race, control, e);
        if (lane == 0) {
            const int32_t id = cand[e * kTopK + warp];
            const float s = __fadd_rn(unary[e * kTopK + warp], round_bf16(dot));
            const bool valid = id >= 0 && id < vocab;
            score[warp] = valid ? __fmul_rn(softcap, tanhf(__fdiv_rn(s, softcap))) : -INFINITY;
            if (r.on) {
                boost[warp] = valid ? race::race_boost(r.key, id) : -INFINITY;
            }
        }
        __syncthreads();
        if (warp == 0 && r.on) {
            const float inv_t = select_filter_16(score, *race, q_sh);
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            const float qp = lane < kTopK ? q_sh[lane] : 0.f;
            float bv = (lane < kTopK && qp > 0.f)
                           ? __fadd_rn(__fmul_rn(s, inv_t), boost[lane])
                           : -INFINITY;
            int32_t bi = lane;
            float top = s;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
            }
            const float sum = warp_sum(
                lane < kTopK && s != -INFINITY ? expf(s - top) : 0.f);
            if (q_probs != nullptr && lane < kTopK) {
                q_probs[e * kTopK + lane] = qp;
            }
            if (lane == 0) {
                draft_ids[e] = cand[e * kTopK + bi];
                confidence[e] = 1.f / sum;
                chosen = bi;
            }
        } else if (warp == 0) {
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            float bv = s;
            int32_t bi = lane;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float sum = warp_sum(lane < kTopK && s != -INFINITY ? expf(s - bv) : 0.f);
            if (q_probs != nullptr && lane < kTopK) {
                q_probs[e * kTopK + lane] = (lane == bi) ? 1.f : 0.f;
            }
            if (lane == 0) {
                draft_ids[e] = cand[e * kTopK + bi];
                confidence[e] = 1.f / sum;
                chosen = bi;
            }
        }
        __syncthreads();
    }
}

// Tree-aware variant of draft_select: identical primary greedy/coupled walk over `steps`
// rows, plus records the runner-up candidate `alt_ids[e]` (distinct from `draft_ids[e]`),
// its softmax probability `alt_conf[e]` over the 16 candidates, and optional normalized
// filtered probabilities `q_probs[e, 0..16]` at every step e.
extern "C" __global__ void __launch_bounds__(kSelectWarps * 32)
draft_select_top2(const int32_t* cand, const float* unary, const __nv_bfloat16* hp,
                  const __nv_bfloat16* predecessor, const __nv_bfloat16* successor, int32_t vocab,
                  const int32_t* control, int32_t steps, float softcap, int32_t* draft_ids,
                  float* confidence, int32_t* alt_ids, float* alt_conf, float* q_probs,
                  const race::DraftRace* race) {
    __shared__ float product[kRank];
    __shared__ float score[kTopK];
    __shared__ float boost[kTopK];
    __shared__ float q_sh[kTopK];
    __shared__ int32_t chosen;
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    auto row = [&](const __nv_bfloat16* table, int32_t id) {
        return id >= 0 && id < vocab
                   ? *reinterpret_cast<const uint4*>(table + size_t(id) * kRank + lane * 8)
                   : zero;
    };
    uint4 succ[kSelectSteps], pred[kSelectSteps];
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        succ[e] = e < steps ? row(successor, cand[e * kTopK + warp]) : zero;
        pred[e] = e == 0     ? (warp == 0 ? row(predecessor, control[2]) : zero)
                  : e < steps ? row(predecessor, cand[(e - 1) * kTopK + warp])
                              : zero;
    }
    if (threadIdx.x == 0) {
        chosen = 0;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        if (e >= steps) {
            break;
        }
        if (warp == chosen) {
            const uint4 h = *reinterpret_cast<const uint4*>(hp + size_t(e) * kRank + lane * 8);
            const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
            const uint32_t aw[4] = {pred[e].x, pred[e].y, pred[e].z, pred[e].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                product[lane * 8 + 2 * k] = round_bf16(__fmul_rn(bf_lo(aw[k]), bf_lo(hw[k])));
                product[lane * 8 + 2 * k + 1] = round_bf16(__fmul_rn(bf_hi(aw[k]), bf_hi(hw[k])));
            }
        }
        __syncthreads();
        const uint32_t sw[4] = {succ[e].x, succ[e].y, succ[e].z, succ[e].w};
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot = fmaf(product[lane * 8 + 2 * k], bf_lo(sw[k]), dot);
            dot = fmaf(product[lane * 8 + 2 * k + 1], bf_hi(sw[k]), dot);
        }
        dot = warp_sum(dot);
        const StepRace r = step_race(race, control, e);
        if (lane == 0) {
            const int32_t id = cand[e * kTopK + warp];
            const float s = __fadd_rn(unary[e * kTopK + warp], round_bf16(dot));
            const bool valid = id >= 0 && id < vocab;
            score[warp] = valid ? __fmul_rn(softcap, tanhf(__fdiv_rn(s, softcap))) : -INFINITY;
            if (r.on) {
                boost[warp] = valid ? race::race_boost(r.key, id) : -INFINITY;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            float key = s;
            float key_all = s;
            if (r.on) {
                const float inv_t = select_filter_16(score, *race, q_sh);
                const float qp = lane < kTopK ? q_sh[lane] : 0.f;
                key_all = (lane < kTopK && isfinite(s))
                              ? __fadd_rn(__fmul_rn(s, inv_t), boost[lane])
                              : -INFINITY;
                key = (lane < kTopK && qp > 0.f) ? key_all : -INFINITY;
            }
            float bv = key;
            int32_t bi = lane;
            float top = s;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
            }
            const float sum = warp_sum(
                lane < kTopK && s != -INFINITY ? expf(s - top) : 0.f);
            // Second-best kept candidate excluding `bi`, falling back to unfiltered runner-up.
            float bv2 = (lane < kTopK && lane != bi) ? key : -INFINITY;
            int32_t bi2 = (lane < kTopK && lane != bi && isfinite(key)) ? lane : kTopK;
            float fb2 = (lane < kTopK && lane != bi) ? key_all : -INFINITY;
            int32_t fbi2 = (lane < kTopK && lane != bi && isfinite(key_all)) ? lane : kTopK;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv2, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi2, offset);
                if (better(ov, oi, bv2, bi2)) {
                    bv2 = ov;
                    bi2 = oi;
                }
                const float fov = __shfl_xor_sync(0xffffffffu, fb2, offset);
                const int32_t foi = __shfl_xor_sync(0xffffffffu, fbi2, offset);
                if (better(fov, foi, fb2, fbi2)) {
                    fb2 = fov;
                    fbi2 = foi;
                }
            }
            if (bi2 >= kTopK) {
                bi2 = fbi2;
            }
            if (q_probs != nullptr && lane < kTopK) {
                q_probs[e * kTopK + lane] = r.on ? q_sh[lane] : ((lane == bi) ? 1.f : 0.f);
            }
            if (lane == 0) {
                const int32_t id1 = cand[e * kTopK + bi];
                const int32_t id2 = bi2 < kTopK ? cand[e * kTopK + bi2] : id1;
                draft_ids[e] = id1;
                confidence[e] = sum > 0.f ? 1.f / sum : 0.f;
                alt_ids[e] = id2;
                const float s2 = bi2 < kTopK ? score[bi2] : -INFINITY;
                alt_conf[e] = (sum > 0.f && s2 != -INFINITY) ? expf(s2 - top) / sum : 0.f;
                chosen = bi;
            }
        }
        __syncthreads();
    }
}

// Rolls out the secondary branch of length `k2` starting at `branch_step` (0..steps-1)
// with first secondary token `alt_first` (already chosen at `branch_step`), producing
// conditioned continuation tokens `branch_ids[0..k2]` (where `branch_ids[0] = alt_first`)
// and optional normalized filtered probabilities `branch_q_probs[t, 0..16]` for `t = 1..k2`
// using DFlash 2's bigram selector over the already-computed `cand`, `unary` and `hp`.
extern "C" __global__ void __launch_bounds__(kSelectWarps * 32)
draft_select_branch(const int32_t* cand, const float* unary, const __nv_bfloat16* hp,
                    const __nv_bfloat16* predecessor, const __nv_bfloat16* successor, int32_t vocab,
                    const int32_t* control, int32_t branch_step, int32_t alt_first, int32_t k2,
                    int32_t max_steps, float softcap, int32_t* branch_ids, float* branch_q_probs,
                    const race::DraftRace* race) {
    __shared__ float product[kRank];
    __shared__ float score[kTopK];
    __shared__ float boost[kTopK];
    __shared__ float q_sh[kTopK];
    __shared__ int32_t cur_token;
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    auto row = [&](const __nv_bfloat16* table, int32_t id) {
        return id >= 0 && id < vocab
                   ? *reinterpret_cast<const uint4*>(table + size_t(id) * kRank + lane * 8)
                   : zero;
    };
    if (threadIdx.x == 0) {
        branch_ids[0] = alt_first;
        cur_token = alt_first;
    }
    __syncthreads();
    for (int t = 1; t < k2; ++t) {
        const int e = branch_step + t;
        if (e >= max_steps) {
            break;
        }
        if (warp == 0) {
            const uint4 h = *reinterpret_cast<const uint4*>(hp + size_t(e) * kRank + lane * 8);
            const uint4 a = row(predecessor, cur_token);
            const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                product[lane * 8 + 2 * k] = round_bf16(__fmul_rn(bf_lo(aw[k]), bf_lo(hw[k])));
                product[lane * 8 + 2 * k + 1] = round_bf16(__fmul_rn(bf_hi(aw[k]), bf_hi(hw[k])));
            }
        }
        __syncthreads();
        const int32_t cid = cand[e * kTopK + warp];
        const uint4 srow = row(successor, cid);
        const uint32_t sw[4] = {srow.x, srow.y, srow.z, srow.w};
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot = fmaf(product[lane * 8 + 2 * k], bf_lo(sw[k]), dot);
            dot = fmaf(product[lane * 8 + 2 * k + 1], bf_hi(sw[k]), dot);
        }
        dot = warp_sum(dot);
        const StepRace r = step_race(race, control, e);
        if (lane == 0) {
            const float s = __fadd_rn(unary[e * kTopK + warp], round_bf16(dot));
            const bool valid = cid >= 0 && cid < vocab;
            score[warp] = valid ? __fmul_rn(softcap, tanhf(__fdiv_rn(s, softcap))) : -INFINITY;
            if (r.on) {
                boost[warp] = valid ? race::race_boost(r.key, cid) : -INFINITY;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            float key = s;
            if (r.on) {
                const float inv_t = select_filter_16(score, *race, q_sh);
                const float qp = lane < kTopK ? q_sh[lane] : 0.f;
                key = (lane < kTopK && qp > 0.f)
                          ? __fadd_rn(__fmul_rn(s, inv_t), boost[lane])
                          : -INFINITY;
            }
            float bv = key;
            int32_t bi = lane;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (branch_q_probs != nullptr && lane < kTopK) {
                branch_q_probs[t * kTopK + lane] = r.on ? q_sh[lane] : ((lane == bi) ? 1.f : 0.f);
            }
            if (lane == 0) {
                const int32_t picked = cand[e * kTopK + bi];
                branch_ids[t] = picked;
                cur_token = picked;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------
// Batched DFlash 2: B sequences (1..=32) drafted concurrently, each with an 8-row block
// (8 * B <= 256 rows total) and its own per-layer sliding KV rings addressed through
// cache_table [seqs, layers, 2] (pairs of (cache_k, cache_v) device pointers).

// Writes controls[seq] = [starts[seq], min(max(results[seq * result_stride], 0) + 1, max_rows),
// anchors[seq]] for every sequence after a batched verify. Grid: (seqs, 1, 1), 1 thread.
extern "C" __global__ void draft_set_control_kept_batch(
    int32_t* controls, const int32_t* starts, const int32_t* results, int32_t result_stride,
    int32_t max_rows, const int32_t* anchors) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.x;
    const int32_t kept = results[size_t(seq) * result_stride];
    int32_t* c = controls + size_t(seq) * 3;
    c[0] = starts[seq];
    c[1] = min(max(kept, 0) + 1, max_rows);
    c[2] = anchors[seq];
}

// Kernel parameter for draft_dflash_commit_rope_store_batch, as DflashBatchCommit in
// src/ops/draft.rs.
struct DflashBatchCommit {
    const __nv_bfloat16* ctx_k;
    const __nv_bfloat16* ctx_v;
    const int32_t* controls;
    const float* inv_freq;
    const __nv_bfloat16* k_norm[kDflashMaxLayers];
    const unsigned long long* cache_table;
    int32_t slots;
    int32_t width;
    int32_t seqs;
    int32_t layers;
    float eps;
    int32_t rope;
    int32_t fp8;
};

// Commits up to `width` verified rows per sequence into each sequence's per-layer sliding
// rings. ctx_k and ctx_v are [layers, seqs * width, 1024] BF16. Grid: (width, 8, seqs * layers),
// 64 threads.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_dflash_commit_rope_store_batch(const __grid_constant__ DflashBatchCommit c) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    pdl_wait();
    pdl_trigger();
    const int seq = static_cast<int>(blockIdx.z) / c.layers;
    const int layer = static_cast<int>(blockIdx.z) % c.layers;
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int32_t* ctrl = c.controls + size_t(seq) * 3;
    if (row >= control_rows(ctrl)) {
        return;
    }
    const int32_t position = ctrl[0] + row;
    if (position < 0) {
        return;
    }
    const size_t src =
        ((size_t(layer) * c.seqs + size_t(seq)) * c.width + size_t(row)) * kWidth + head * kHeadDim;
    const size_t dst = size_t(position % c.slots) * kWidth + head * kHeadDim;
    const size_t entry = (size_t(seq) * c.layers + size_t(layer)) * 2;
    void* ck = reinterpret_cast<void*>(c.cache_table[entry]);
    void* cv = reinterpret_cast<void*>(c.cache_table[entry + 1]);
    rope_store_head(c.ctx_k + src, c.ctx_v + src, ck, cv, dst, c.fp8 != 0, c.k_norm[layer],
                    c.inv_freq, position, c.eps, c.rope);
}

// Batched draft_block_input: out is [seqs, 8, 2304]. Row 0 of sequence seq is the normed
// embedding of controls[seq * 3 + 2], rows 1..7 are mask_embed. Grid: (8, seqs, 1), 256 threads.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_block_input_batch(const int32_t* controls, const __nv_bfloat16* embed, int32_t vocab,
                        const __nv_bfloat16* embed_norm, const __nv_bfloat16* mask_embed,
                        __nv_bfloat16* out, float eps) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    const int seq = blockIdx.y;
    __nv_bfloat16* row = out + (size_t(seq) * kBlock + r) * kHidden;
    if (r > 0) {
        copy_hidden_row(mask_embed, row);
        return;
    }
    const int32_t id = controls[size_t(seq) * 3 + 2];
    const bool valid = id >= 0 && id < vocab;
    float v[kRowVec];
#pragma unroll
    for (int i = 0; i < kRowVec; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        v[i] = valid ? bf(embed[size_t(id) * kHidden + c]) : 0.f;
    }
    store_normed_row(v, embed_norm, row, eps);
}

// Batched DFlash 2 input convolution over seqs independent 8-row blocks.
// Grid: (8, seqs, 1), 288 threads (8 contiguous channels per thread via uint4).
extern "C" __global__ void __launch_bounds__(kConvNormThreads)
draft_conv_batch(const __nv_bfloat16* x, const __nv_bfloat16* coef, int32_t side,
                 const __nv_bfloat16* __restrict__ conv_weight, __nv_bfloat16* out) {
    const int row = blockIdx.x;
    const int seq = blockIdx.y;
    const int c0 = threadIdx.x * 8;
    const __nv_bfloat16* b = conv_weight + size_t(side) * kConvTaps * kHidden;
    float b0[8], b1[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(b + c0), b0);
    if (row > 0) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(b + kHidden + c0), b1);
    }
    pdl_wait();
    pdl_trigger();
    const size_t x_off = size_t(seq) * kBlock * kHidden;
    const size_t c_off = size_t(seq) * kBlock * kConvCoefficients;
    float v[8];
    conv_vec8(x + x_off, coef + c_off, side, b0, b1, row, c0, v);
    *reinterpret_cast<uint4*>(out + x_off + size_t(row) * kHidden + c0) = pack_bf16x8(v);
}

// Batched DFlash 2 output convolution fused with residual add and RMSNorm over seqs
// independent 8-row blocks. Grid: (8, seqs, 1), 288 threads.
extern "C" __global__ void __launch_bounds__(kConvNormThreads)
draft_conv_add_rms_norm_batch(const __nv_bfloat16* x, const __nv_bfloat16* coef,
                              const __nv_bfloat16* __restrict__ conv_weight, __nv_bfloat16* residual,
                              const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* out, float eps) {
    const int row = blockIdx.x;
    const int seq = blockIdx.y;
    const int c0 = threadIdx.x * 8;
    const __nv_bfloat16* b = conv_weight + size_t(1) * kConvTaps * kHidden;
    float b0[8], b1[8], w[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(b + c0), b0);
    if (row > 0) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(b + kHidden + c0), b1);
    }
    unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + c0), w);
    pdl_wait();
    pdl_trigger();
    const size_t x_off = size_t(seq) * kBlock * kHidden;
    const size_t c_off = size_t(seq) * kBlock * kConvCoefficients;
    float v[8], res[8];
    conv_vec8(x + x_off, coef + c_off, 1, b0, b1, row, c0, v);
    const size_t base_index = x_off + size_t(row) * kHidden + c0;
    unpack_bf16x8(*reinterpret_cast<const uint4*>(residual + base_index), res);
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __fadd_rn(res[i], round_bf16(v[i]));
        sq = fmaf(v[i], v[i], sq);
    }
    *reinterpret_cast<uint4*>(residual + base_index) = pack_bf16x8(v);
    const float inv = inv_rms(block_sum_288(sq), kHidden, eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __fmul_rn(__fmul_rn(v[i], inv), w[i]);
    }
    *reinterpret_cast<uint4*>(out + base_index) = pack_bf16x8(v);
}

// Batched draft_block_rope_store for seqs independent 8-row blocks into per-sequence
// sliding rings at layer `layer`. Grid: (8, q_heads + 8, seqs), 64 threads.
extern "C" __global__ void __launch_bounds__(kHalf)
draft_block_rope_store_batch(__nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const int32_t* controls, const float* inv_freq, float eps,
                             const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                             const unsigned long long* cache_table, int32_t layer, int32_t layers,
                             int32_t slots, int32_t rope, int32_t q_heads, int32_t fp8) {
    constexpr int kWidth = kKvHeads * kHeadDim;
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int seq = blockIdx.z;
    const int32_t* ctrl = controls + size_t(seq) * 3;
    const int32_t position = ctrl[0] + control_rows(ctrl) + row;
    const size_t row_idx = size_t(seq) * kBlock + row;
    if (head < q_heads) {
        __nv_bfloat16* x = q + row_idx * q_heads * kHeadDim + head * kHeadDim;
        norm_rope_head(x, x, q_norm, inv_freq, position, eps, rope);
        return;
    }
    const int g = head - q_heads;
    if (position < 0) {
        return;
    }
    const size_t src = row_idx * kWidth + g * kHeadDim;
    const size_t dst = size_t(position % slots) * kWidth + g * kHeadDim;
    const size_t entry = (size_t(seq) * layers + size_t(layer)) * 2;
    void* ck = reinterpret_cast<void*>(cache_table[entry]);
    void* cv = reinterpret_cast<void*>(cache_table[entry + 1]);
    rope_store_head(k + src, v + src, ck, cv, dst, fp8 != 0, k_norm, inv_freq, position, eps, rope);
}

// Batched DFlash 2 block attention (G=4, BF16 rings, split-K), Tensor-Core MMA.
// Grid: (8, max_splits, seqs), 128 threads, 32 KiB SMEM.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4_batch(const __nv_bfloat16* q, const unsigned long long* cache_table,
                         int32_t layer, int32_t layers, int32_t slots, const int32_t* controls,
                         int32_t window, int32_t row_window, int32_t max_splits,
                         float* partial_out, float* partial_stats) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.z;
    const size_t entry = (size_t(seq) * layers + size_t(layer)) * 2;
    const void* ck = reinterpret_cast<const void*>(cache_table[entry]);
    const void* cv = reinterpret_cast<const void*>(cache_table[entry + 1]);
    const size_t q_off = size_t(seq) * kBlock * kMaxGroup * kKvHeads * kHeadDim;
    const size_t p_rows = size_t(seq) * max_splits * kKvHeads * kBlock * kMaxGroup;
    attention_split_g4_tc<false, false, false, kMinKeysPerSplit>(
        q + q_off, ck, cv, slots, controls + size_t(seq) * 3, window, row_window, 0, 0,
        partial_out + p_rows * kHeadDim, partial_stats + p_rows * 2, max_splits, nullptr);
}

// Batched DFlash 2 block attention (G=4, E4M3 FP8 rings, split-K), Tensor-Core MMA.
// Grid: (8, max_splits, seqs), 128 threads, 32 KiB SMEM.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4_batch_fp8(const __nv_bfloat16* q, const unsigned long long* cache_table,
                             int32_t layer, int32_t layers, int32_t slots, const int32_t* controls,
                             int32_t window, int32_t row_window, int32_t max_splits,
                             float* partial_out, float* partial_stats) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.z;
    const size_t entry = (size_t(seq) * layers + size_t(layer)) * 2;
    const void* ck = reinterpret_cast<const void*>(cache_table[entry]);
    const void* cv = reinterpret_cast<const void*>(cache_table[entry + 1]);
    const size_t q_off = size_t(seq) * kBlock * kMaxGroup * kKvHeads * kHeadDim;
    const size_t p_rows = size_t(seq) * max_splits * kKvHeads * kBlock * kMaxGroup;
    attention_split_g4_tc<true, false, false, kMinKeysPerSplit>(
        q + q_off, ck, cv, slots, controls + size_t(seq) * 3, window, row_window, 0, 0,
        partial_out + p_rows * kHeadDim, partial_stats + p_rows * 2, max_splits, nullptr);
}

// Batched DFlash 2 block attention (G=4, BF16 rings, fused single-split no-combine), Tensor-Core MMA.
// Grid: (8, 1, seqs), 128 threads, 32 KiB SMEM.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4_batch_nosplit(const __nv_bfloat16* q, const unsigned long long* cache_table,
                                 int32_t layer, int32_t layers, int32_t slots,
                                 const int32_t* controls, int32_t window, int32_t row_window,
                                 __nv_bfloat16* out) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.z;
    const size_t entry = (size_t(seq) * layers + size_t(layer)) * 2;
    const void* ck = reinterpret_cast<const void*>(cache_table[entry]);
    const void* cv = reinterpret_cast<const void*>(cache_table[entry + 1]);
    const size_t q_off = size_t(seq) * kBlock * kMaxGroup * kKvHeads * kHeadDim;
    attention_split_g4_tc<false, true, false, kMinKeysPerSplit>(
        q + q_off, ck, cv, slots, controls + size_t(seq) * 3, window, row_window, 0, 0,
        nullptr, nullptr, 1, out + q_off);
}

// Batched DFlash 2 block attention (G=4, E4M3 FP8 rings, fused single-split no-combine), Tensor-Core MMA.
// Grid: (8, 1, seqs), 128 threads, 32 KiB SMEM.
extern "C" __global__ void __launch_bounds__(kTcAttnThreads, 2)
draft_attention_g4_batch_nosplit_fp8(const __nv_bfloat16* q, const unsigned long long* cache_table,
                                     int32_t layer, int32_t layers, int32_t slots,
                                     const int32_t* controls, int32_t window, int32_t row_window,
                                     __nv_bfloat16* out) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.z;
    const size_t entry = (size_t(seq) * layers + size_t(layer)) * 2;
    const void* ck = reinterpret_cast<const void*>(cache_table[entry]);
    const void* cv = reinterpret_cast<const void*>(cache_table[entry + 1]);
    const size_t q_off = size_t(seq) * kBlock * kMaxGroup * kKvHeads * kHeadDim;
    attention_split_g4_tc<true, true, false, kMinKeysPerSplit>(
        q + q_off, ck, cv, slots, controls + size_t(seq) * 3, window, row_window, 0, 0,
        nullptr, nullptr, 1, out + q_off);
}

// Batched draft_attention_combine for seqs blocks. Grid: (8, 8 * group, seqs), 128 threads (4 warps).
// `max_splits` matches the split cap passed to `draft_attention_g4_batch[_fp8]`.
extern "C" __global__ void __launch_bounds__(kCombineThreads)
draft_attention_combine_batch(const float* partial_out, const float* partial_stats,
                              const int32_t* controls, int32_t window, int32_t max_splits,
                              int32_t group, __nv_bfloat16* out) {
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.z;
    const int32_t* ctrl = controls + size_t(seq) * 3;
    int32_t first = 0, keys = 0;
    attention_range(ctrl, window, first, keys);
    const int per_split = keys_per_split(keys, max_splits);
    const int splits = (keys + per_split - 1) / per_split;
    const int query_rows = kBlock * group;
    const size_t p_base = size_t(seq) * max_splits * kKvHeads * query_rows;
    const size_t out_off = size_t(seq) * kBlock * group * kKvHeads * kHeadDim;
    combine_block_row(partial_out + p_base * kHeadDim, partial_stats + p_base * 2, splits,
                      blockIdx.x, blockIdx.y, query_rows, group, out + out_off);
}

// Copies rows 1..=steps of each sequence's 8-row block in y [seqs, 8, 2304] into contiguous
// out [seqs * steps, 2304]. Grid: (steps, seqs, 1), 256 threads.
extern "C" __global__ void __launch_bounds__(kRowThreads)
draft_gather_mask_rows(const __nv_bfloat16* y, __nv_bfloat16* out, int32_t steps) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x;
    const int seq = blockIdx.y;
    const __nv_bfloat16* src = y + (size_t(seq) * kBlock + e + 1) * kHidden;
    __nv_bfloat16* dst = out + (size_t(seq) * steps + e) * kHidden;
    copy_hidden_row(src, dst);
}

// Batched DFlash 2 selector walk over seqs sequences, each with `steps` (1..7) draft rows.
// Writes draft_ids [seqs, steps], confidence [seqs, steps], optionally normalized filtered
// probabilities q_probs [seqs, steps, 16], and (if non-null) verify_tokens [seqs, steps + 1]
// with each sequence's anchor at column 0 and drafts at columns 1..=steps.
// Grid: (seqs, 1, 1), 512 threads (16 warps).
extern "C" __global__ void __launch_bounds__(kSelectWarps * 32)
draft_select_batch(const int32_t* cand, const float* unary, const __nv_bfloat16* hp,
                   const __nv_bfloat16* predecessor, const __nv_bfloat16* successor, int32_t vocab,
                   const int32_t* controls, int32_t steps, float softcap, int32_t* draft_ids,
                   float* confidence, float* q_probs, int32_t* verify_tokens,
                   const race::DraftRace* races) {
    __shared__ float product[kRank];
    __shared__ float score[kTopK];
    __shared__ float boost[kTopK];
    __shared__ float q_sh[kTopK];
    __shared__ int32_t chosen;
    pdl_wait();
    pdl_trigger();
    const int seq = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int32_t* seq_cand = cand + size_t(seq) * steps * kTopK;
    const float* seq_unary = unary + size_t(seq) * steps * kTopK;
    const __nv_bfloat16* seq_hp = hp + size_t(seq) * steps * kRank;
    const int32_t* ctrl = controls + size_t(seq) * 3;
    const race::DraftRace* seq_race = races != nullptr ? races + seq : nullptr;
    int32_t* seq_ids = draft_ids + size_t(seq) * steps;
    float* seq_conf = confidence + size_t(seq) * steps;
    float* seq_q = q_probs != nullptr ? q_probs + size_t(seq) * steps * kTopK : nullptr;
    int32_t* seq_vtoks = verify_tokens != nullptr ? verify_tokens + size_t(seq) * (steps + 1) : nullptr;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    auto row = [&](const __nv_bfloat16* table, int32_t id) {
        return id >= 0 && id < vocab
                   ? *reinterpret_cast<const uint4*>(table + size_t(id) * kRank + lane * 8)
                   : zero;
    };
    uint4 succ[kSelectSteps], pred[kSelectSteps];
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        succ[e] = e < steps ? row(successor, seq_cand[e * kTopK + warp]) : zero;
        pred[e] = e == 0     ? (warp == 0 ? row(predecessor, ctrl[2]) : zero)
                  : e < steps ? row(predecessor, seq_cand[(e - 1) * kTopK + warp])
                              : zero;
    }
    if (threadIdx.x == 0) {
        chosen = 0;
        if (seq_vtoks != nullptr) {
            seq_vtoks[0] = ctrl[2];
        }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < kSelectSteps; ++e) {
        if (e >= steps) {
            break;
        }
        if (warp == chosen) {
            const uint4 h = *reinterpret_cast<const uint4*>(seq_hp + size_t(e) * kRank + lane * 8);
            const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
            const uint32_t aw[4] = {pred[e].x, pred[e].y, pred[e].z, pred[e].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                product[lane * 8 + 2 * k] = round_bf16(__fmul_rn(bf_lo(aw[k]), bf_lo(hw[k])));
                product[lane * 8 + 2 * k + 1] = round_bf16(__fmul_rn(bf_hi(aw[k]), bf_hi(hw[k])));
            }
        }
        __syncthreads();
        const uint32_t sw[4] = {succ[e].x, succ[e].y, succ[e].z, succ[e].w};
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dot = fmaf(product[lane * 8 + 2 * k], bf_lo(sw[k]), dot);
            dot = fmaf(product[lane * 8 + 2 * k + 1], bf_hi(sw[k]), dot);
        }
        dot = warp_sum(dot);
        const StepRace r = step_race(seq_race, ctrl, e);
        if (lane == 0) {
            const int32_t id = seq_cand[e * kTopK + warp];
            const float s = __fadd_rn(seq_unary[e * kTopK + warp], round_bf16(dot));
            const bool valid = id >= 0 && id < vocab;
            score[warp] = valid ? __fmul_rn(softcap, tanhf(__fdiv_rn(s, softcap))) : -INFINITY;
            if (r.on) {
                boost[warp] = valid ? race::race_boost(r.key, id) : -INFINITY;
            }
        }
        __syncthreads();
        if (warp == 0 && r.on) {
            const float inv_t = select_filter_16(score, *seq_race, q_sh);
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            const float qp = lane < kTopK ? q_sh[lane] : 0.f;
            float bv = (lane < kTopK && qp > 0.f)
                           ? __fadd_rn(__fmul_rn(s, inv_t), boost[lane])
                           : -INFINITY;
            int32_t bi = lane;
            float top = s;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
            }
            const float sum = warp_sum(
                lane < kTopK && s != -INFINITY ? expf(s - top) : 0.f);
            if (seq_q != nullptr && lane < kTopK) {
                seq_q[e * kTopK + lane] = qp;
            }
            if (lane == 0) {
                const int32_t picked = seq_cand[e * kTopK + bi];
                seq_ids[e] = picked;
                seq_conf[e] = 1.f / sum;
                if (seq_vtoks != nullptr) {
                    seq_vtoks[e + 1] = picked;
                }
                chosen = bi;
            }
        } else if (warp == 0) {
            const float s = lane < kTopK ? score[lane] : -INFINITY;
            float bv = s;
            int32_t bi = lane;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float sum = warp_sum(lane < kTopK && s != -INFINITY ? expf(s - bv) : 0.f);
            if (seq_q != nullptr && lane < kTopK) {
                seq_q[e * kTopK + lane] = (lane == bi) ? 1.f : 0.f;
            }
            if (lane == 0) {
                const int32_t picked = seq_cand[e * kTopK + bi];
                seq_ids[e] = picked;
                seq_conf[e] = 1.f / sum;
                if (seq_vtoks != nullptr) {
                    seq_vtoks[e + 1] = picked;
                }
                chosen = bi;
            }
        }
        __syncthreads();
    }
}
