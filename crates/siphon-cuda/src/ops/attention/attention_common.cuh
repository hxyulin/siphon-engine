#pragma once

// Decode attention with relative-position bias, attention sinks and KV caches.
//
// Shapes are those of every Inkling layer: 24 query heads, 8 KV heads (GQA
// groups of 3), head dim 128, relative width 16.
//
// KV cache layout: keys and values are separate buffers of shape [slots, 8, 128],
// so appending one token writes one contiguous row into each. The elements are
// BF16, or E4M3 for an FP8 global cache (see `kv_append_fp8`).
// A sliding layer's cache is a ring of `slots` = window entries and position p
// lives in slot p mod slots. A global layer's cache stores position p in slot p
// and never wraps. Both cases share one rule: at query position p the cache
// holds n = min(p + 1, slots) keys in slots 0..n-1, and slot s holds the key at
// distance (p - s) mod slots. This matches MLX's RotatingKVCache and KVCache
// when they are fed one token at a time.
//
// `relative_bias` is bit-exact with MLX: its BF16 matmul for M = 24, K = 16
// sums the 16 exact products as a fixed tree, found by probing it with
// cancelling inputs: pairs (k, k + 1), then pair k with pair k + 8, then the
// four results in order. The PTX .rn.ftz helpers keep nvcc from fusing or
// reordering that tree; .ftz because MLX flushes subnormals.
//
// `decode_attention_bf16` and `decode_attention_fp8` compute, for each query
// head h with KV head g:
//   q' = scale * q                          (F32)
//   score_s = q' . k_s + bias[h, d_s]       (bias only for distance d_s < extent)
//   out = sum_s e^(score_s) v_s / (e^sink + sum_s e^(score_s))
// over the keys with distance below the window (all of them for a global
// layer). It is memory bound, so it reads each KV head once for its 3 query
// heads and keeps enough loads in flight to stream the cache at DRAM speed.
// Only the summation order differs from MLX's sdpa_vector; every sum is F32.
// The FP8 variant runs the same arithmetic on the cache values decoded exactly
// to F32, over tiles of 64 keys so that a tile holds the same 16 KiB.
//
// `decode_step_bf16` and `decode_step_fp8` run one layer's whole decode step
// between its projections and its output projection in one launch, with the
// results of the separate kernels: attention_post_bf16 (norm.cu),
// relative_bias_bf16, kv_append_*, decode_attention_* and attention_gate_bf16
// (elementwise.cu).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cstdint>

#include "conv_step.cuh"
#include "packed.cuh"
#include "pdl.cuh"
#include "ptx_common.cuh"
#include "quant_common.cuh"

namespace {

constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kHeadDim = 128;
constexpr int kRelDim = 16;
constexpr int kKvRow = kKvHeads * kHeadDim;

// Decode attention tiling. A block of 4 warps handles one KV head over one
// contiguous range of cache slots (a split), in tiles of 32 BF16 or 64 E4M3
// keys.
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
// Dims of a key each warp multiplies in the score phase.
constexpr int kWarpDims = kHeadDim / kWarps;
// Split rows the partial buffers hold per query head. The launcher keeps the
// grid's split count at or below this.
constexpr int kMaxSplits = 64;
// Split rows for the all-8-KV-heads contiguous streaming NVFP4 decode kernel
// (`MAX_WIDE_SPLITS` in src/ops/attention/mod.rs), 1 CTA/SM with 32-key double-buffered tiles.
constexpr int kMaxWideSplits = 256;
constexpr int kWideWarps = kKvHeads;
constexpr int kWideThreads = kWideWarps * 32;
constexpr int kWideTile = 32;
constexpr int kWideStages = 2;

__device__ __forceinline__ float fadd(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fmul(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fast_exp(float x) {
    return exp2f(x * 1.4426950408889634f);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// The 8 BF16 values packed in a 16-byte word, as F32.
__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float (&v)[8]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(words[i] << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ void unpack_bf16x4(uint2 raw, float (&v)[4]) {
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xffff0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xffff0000u);
}

// Two E4M3 values (the low byte is the first) as F32, exact.
__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    return siphon_quant::e4m3x2_to_float2(pair);
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t raw, float (&v)[4]) {
    const float2 a = e4m3x2_to_float2(raw & 0xffffu);
    const float2 b = e4m3x2_to_float2(raw >> 16);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
}

// The 16 E4M3 values packed in a 16-byte word, as F32.
__device__ __forceinline__ void unpack_e4m3x16(uint4 raw, float (&v)[16]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float w[4];
        unpack_e4m3x4(words[i], w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[4 * i + j] = w[j];
        }
    }
}

// Four floats rounded to E4M3 (nearest even, saturated to +-448), first value
// in the low byte.
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}

// Cache element formats of decode attention. `Elem` is the stored type, `kTile`
// the keys per tile and `kChunkElems` the elements in 16 bytes. `unpack_chunk`
// decodes 16 bytes and `unpack4` the 4 elements at `p`.
struct Bf16Format {
    using Elem = __nv_bfloat16;
    static constexpr bool kFp4 = false;
    static constexpr int kFp4Scales = kHeadDim / 16;
    static constexpr int kFp4RowBytes = kKvHeads * (kHeadDim / 2 + kFp4Scales);
    static constexpr int kTile = 32;
    static constexpr int kChunkElems = 8;
    // Elems of one head's row, and of the 16-byte chunk at which chunk c starts.
    static constexpr int kRowElems = kHeadDim;
    static constexpr int kChunkStride = 8;
    __device__ static void unpack_chunk(uint4 raw, float (&v)[kChunkElems]) { unpack_bf16x8(raw, v); }
    __device__ static void unpack4(const Elem* p, float (&v)[4]) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(p), v);
    }
    // Stores one BF16 value as it is.
    __device__ static void store1(Elem* p, __nv_bfloat16 x) { *p = x; }
    // Stores 4 values that are already BF16 values.
    __device__ static void store4(Elem* p, const float (&v)[4]) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(p) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
};

struct Fp8Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = false;
    static constexpr int kFp4Scales = kHeadDim / 16;
    static constexpr int kFp4RowBytes = kKvHeads * (kHeadDim / 2 + kFp4Scales);
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 16;
    static constexpr int kRowElems = kHeadDim;
    static constexpr int kChunkStride = 16;
    __device__ static void unpack_chunk(uint4 raw, float (&v)[kChunkElems]) { unpack_e4m3x16(raw, v); }
    __device__ static void unpack4(const Elem* p, float (&v)[4]) {
        unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(p), v);
    }
    // Stores 4 BF16 values rounded to E4M3 as kv_append_fp8 does.
    __device__ static void store4(Elem* p, const float (&v)[4]) {
        *reinterpret_cast<uint32_t*>(p) = pack_e4m3x4(v[0], v[1], v[2], v[3]);
    }
    // Stores one BF16 value rounded to E4M3 as kv_append_fp8 does.
    __device__ static void store1(Elem* p, __nv_bfloat16 x) {
        uint16_t packed;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(__bfloat162float(x)), "f"(0.f));
        *p = uint8_t(packed & 0xffu);
    }
};

// `Fp8Format` for the prefill attention that multiplies on FP8 tensor cores
// (`prefill_attention_fp8_mma`).
struct Fp8MmaFormat : Fp8Format {};

template <class F>
struct IsFp8Mma {
    static constexpr bool value = false;
};
template <>
struct IsFp8Mma<Fp8MmaFormat> {
    static constexpr bool value = true;
};

// NVFP4 global caches (`KvFormat::Nvfp4`). Each slot holds kFp4Row = 576 bytes per
// buffer: the 8 heads' E2M1 values, 64 bytes each with element 2i in the low nibble of
// byte i, then the 8 heads' E4M3 scales, 8 each, one per 16 elements. An element is its
// E2M1 value times its group's scale. The appends round each group as kv_round_bf16's
// NVFP4 mode does: scale E4M3(amax / 6) to nearest, values E2M1(x / scale) to nearest
// even, saturated at 6. Rounding an already rounded group again gives the same bytes
// (its largest element is 6 times the scale), so the verify and prefill paths round
// their rows to NVFP4 values in BF16 first (kv_round_bf16) and every reader sees one
// value per element. Attention decodes exactly: an E2M1 value times an E4M3 scale has
// at most 6 significant bits and lies in F16's normal range.
constexpr int kFp4HeadBytes = kHeadDim / 2;
constexpr int kFp4HeadScales = kHeadDim / 16;
constexpr int kFp4G32HeadScales = kHeadDim / 32;
constexpr int kFp4Data = kKvHeads * kFp4HeadBytes;
constexpr int kFp4Row = kKvHeads * (kFp4HeadBytes + kFp4HeadScales);
constexpr int kFp4G32Row = kKvHeads * (kFp4HeadBytes + kFp4G32HeadScales);

__device__ __forceinline__ size_t fp4_data(unsigned slot, int head) {
    return size_t(slot) * kFp4Row + head * kFp4HeadBytes;
}

__device__ __forceinline__ size_t fp4_scales(unsigned slot, int head) {
    return size_t(slot) * kFp4Row + kFp4Data + head * kFp4HeadScales;
}

template <class F>
__device__ __forceinline__ size_t fp4_data_f(unsigned slot, int head) {
    return size_t(slot) * F::kFp4RowBytes + head * kFp4HeadBytes;
}

template <class F>
__device__ __forceinline__ size_t fp4_scales_f(unsigned slot, int head) {
    return size_t(slot) * F::kFp4RowBytes + kFp4Data + head * F::kFp4Scales;
}

#if SIPHON_SM89
// Fast Ada E2M1x2 -> F16x2 decode using IMAD to pack both nibble selectors and both sign
// bits simultaneously (3 fewer instructions per pair than separate shifts/masks).
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_fast_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x77u) * 0x110u) & 0x7070u;
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    const uint32_t sign = ((byte & 0x88u) * 0x01001000u) & 0x80008000u;
    return h | sign;
}

// Fast 8-nibble E2M1 word -> F16x2 unpacker for sm_89 (4 ALU ops per byte: PRMT + PRMT +
// PRMT + LOP3 0xF8, bit-identical to `e2m1x2_to_f16x2_fast_sm89`).
struct E2m1WordF16Sm89 {
    uint32_t w;
    uint32_t w4;
    uint32_t m_lo;
    uint32_t m_hi;

    __device__ __forceinline__ explicit E2m1WordF16Sm89(uint32_t word)
        : w(word), w4(word << 4), m_lo(w4 & 0x70707070u), m_hi(word & 0x70707070u) {}

    template <int kByte>
    __device__ __forceinline__ uint32_t pair() const {
        constexpr uint32_t kMagSel = ((4u + kByte) << 4) | uint32_t(kByte);
        constexpr uint32_t kSgnSel = ((4u + kByte) << 12) | (uint32_t(kByte) << 4);
        const uint32_t sel = __byte_perm(m_lo, m_hi, kMagSel);
        uint32_t h;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel));
        const uint32_t s = __byte_perm(w4, w, kSgnSel);
        uint32_t res;
        asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(res) : "r"(h), "r"(s), "r"(0x80008000u));
        return res;
    }
};

// Word-level transposed unpacker for adjacent E2M1 key words (w0 = key k, w1 = key k+1) on sm_89:
// precomputes nibble magnitude/sign views once per 32-bit word pair so each byte decodes directly
// into transposed F16x2 pairs `even = (k_lo, (k+1)_lo)` and `odd = (k_hi, (k+1)_hi)` in 8 ops.
struct E2m1PairWordSm89 {
    uint32_t w0;
    uint32_t w1;
    uint32_t w0_4;
    uint32_t w1_4;
    uint32_t e0;
    uint32_t e1;
    uint32_t o0;
    uint32_t o1;

    __device__ __forceinline__ E2m1PairWordSm89(uint32_t a, uint32_t b)
        : w0(a),
          w1(b),
          w0_4(a << 4),
          w1_4(b << 4),
          e0(w0_4 & 0x70707070u),
          e1(w1_4 & 0x70707070u),
          o0(a & 0x70707070u),
          o1(b & 0x70707070u) {}

    template <int kByte>
    __device__ __forceinline__ void trans(uint32_t& even, uint32_t& odd) const {
        constexpr uint32_t kMagSel = ((4u + kByte) << 4) | uint32_t(kByte);
        constexpr uint32_t kSgnSel = ((4u + kByte) << 12) | (uint32_t(kByte) << 4);
        const uint32_t sel_e = __byte_perm(e0, e1, kMagSel);
        const uint32_t sel_o = __byte_perm(o0, o1, kMagSel);
        uint32_t he, ho;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(he) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel_e));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(ho) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel_o));
        const uint32_t se = __byte_perm(w0_4, w1_4, kSgnSel);
        const uint32_t so = __byte_perm(w0, w1, kSgnSel);
        asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(even) : "r"(he), "r"(se), "r"(0x80008000u));
        asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(odd) : "r"(ho), "r"(so), "r"(0x80008000u));
    }
};

// Decodes two E2M1 bytes from adjacent keys (b0 = key k, b1 = key k+1) directly into
// transposed F16x2 pairs: `even = (k_lo, (k+1)_lo)` and `odd = (k_hi, (k+1)_hi)`.
__device__ __forceinline__ void e2m1_pair_trans_sm89(uint32_t b0, uint32_t b1, uint32_t& even, uint32_t& odd) {
    const uint32_t sel_e = ((b0 & 0x07u) << 4) | ((b1 & 0x07u) << 12);
    const uint32_t sel_o = (b0 & 0x70u) | ((b1 & 0x70u) << 8);
    uint32_t he, ho;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(he) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel_e));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(ho) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(sel_o));
    even = he | ((b0 & 0x08u) << 12) | ((b1 & 0x08u) << 28);
    odd = ho | ((b0 & 0x80u) << 8) | ((b1 & 0x80u) << 24);
}
#endif

// Four bytes of E2M1 pairs as four F16 pairs, byte i's low nibble in the low half of
// word i.
__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t raw, uint32_t (&h)[4]) {
#if SIPHON_SM89
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i] = e2m1x2_to_f16x2_fast_sm89(raw >> (8 * i));
    }
#else
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(raw));
#endif
}

// Two bytes of E2M1 pairs (low 16 bits of `raw`) as two F16 pairs.
__device__ __forceinline__ void e2m1x4_to_f16x4(uint32_t raw, uint32_t (&h)[2]) {
#if SIPHON_SM89
    h[0] = e2m1x2_to_f16x2_fast_sm89(raw);
    h[1] = e2m1x2_to_f16x2_fast_sm89(raw >> 8);
#else
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n}"
        : "=r"(h[0]), "=r"(h[1])
        : "r"(raw));
#endif
}

// Two IEEE F16 values (with no subnormals, as E2M1 decoded to F16 guarantees) converted to
// F32 * 2^-112 via pure bit-shifts, eliminating all F2F.F32.F16 instructions in decode_step_fp4.
__device__ __forceinline__ float2 f16x2_to_f32x2_m112(uint32_t u) {
    const uint32_t lo = ((u & 0x8000u) << 16) | ((u & 0x7fffu) << 13);
    const uint32_t hi = (u & 0x80000000u) | ((u & 0x7fff0000u) >> 3);
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

#if SIPHON_SM89
// Two E2M1 values (low byte of `byte`, low nibble first) directly to F32 * 2^-112 via
// PRMT magnitude LUT + pure bit-shifts, skipping F16 sign insertion/re-extraction and
// eliminating all F2F.F32.F16 instructions in decode_step_fp4[_g32].
__device__ __forceinline__ float2 e2m1x2_to_f32x2_m112_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x77u) * 0x110u) & 0x7070u;
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    const uint32_t lo = ((h & 0xffffu) << 13) | ((byte & 0x8u) << 28);
    const uint32_t hi = ((h & 0xffff0000u) >> 3) | ((byte & 0x80u) << 24);
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

// Finite E4M3 scale byte to `float(s) * 2^kExpShift` (for kExpShift = 56 or 112) via
// hardware E4M3->F16 + integer exponent shift (every finite E4M3 value is normal or zero
// in F16, so this is bit-identical to `e4m3_value(s) * ldexpf(1.f, kExpShift)` with zero
// F2F and zero FMUL).
template <int kExpShift>
__device__ __forceinline__ float e4m3_to_f32_scaled_sm89(uint8_t s) {
    const uint32_t h = uint32_t(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3).x);
    const uint32_t mag = h & 0x7fffu;
    const uint32_t add = uint32_t(112 + kExpShift) << 23;
    const uint32_t f = mag == 0u ? 0u : (((mag << 13) + add) | ((h & 0x8000u) << 16));
    return __uint_as_float(f);
}

// Two finite E4M3 scales (low byte, high byte) to `float2 * 2^kExpShift` using a single
// packed E4M3x2->F16x2 conversion and integer exponent shifts.
template <int kExpShift>
__device__ __forceinline__ float2 e4m3x2_to_f32x2_scaled_sm89(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3);
    const uint32_t add = uint32_t(112 + kExpShift) << 23;
    const uint32_t m0 = uint32_t(h.x) & 0x7fffu;
    const uint32_t m1 = uint32_t(h.y) & 0x7fffu;
    const uint32_t f0 = m0 == 0u ? 0u : (((m0 << 13) + add) | ((uint32_t(h.x) & 0x8000u) << 16));
    const uint32_t f1 = m1 == 0u ? 0u : (((m1 << 13) + add) | ((uint32_t(h.y) & 0x8000u) << 16));
    return make_float2(__uint_as_float(f0), __uint_as_float(f1));
}
// The E2M1 code of `y`, as cvt.rn.satfinite.e2m1x2.f32 rounds it: to nearest, ties to the
// even code, saturated at 6, sign kept, NaN to 6. Ada has no E2M1 converter. The
// magnitude's code is the number of rounding thresholds it reaches.
__device__ __forceinline__ uint32_t e2m1_code_sm89(float y) {
    const float a = fabsf(y);
    const uint32_t code = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                          uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.f);
    return isnan(y) ? 7u : code | (__float_as_uint(y) >> 31 << 3);
}
#endif

// Eight values, already divided by their scale, as four bytes of E2M1 pairs.
__device__ __forceinline__ uint32_t pack_e2m1x8(const float (&x)[8]) {
#if SIPHON_SM89
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r |= e2m1_code_sm89(x[i]) << (4 * i);
    }
    return r;
#else
    uint32_t r;
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\ncvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(r)
        : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    return r;
#endif
}

__device__ __forceinline__ uint8_t fp4_scale_of(float amax) {
    return __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float e4m3_value(uint8_t s) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3)));
}

__device__ __forceinline__ __half2 e4m3_half2(uint8_t s) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
    return __halves2half2(h, h);
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t x, __half2 s) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&x), s);
    return *reinterpret_cast<const uint32_t*>(&r);
}

// A group of 16 values, x[i] the value of element i, as 8 bytes of E2M1 pairs and its
// scale byte.
__device__ __forceinline__ uint2 fp4_group(const float (&x)[16], uint8_t& scale) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    scale = fp4_scale_of(amax);
    const float s = e4m3_value(scale);
    float q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q[i] = s == 0.f ? 0.f : __fdiv_rn(x[i], s);
    }
    const float lo[8] = {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
    const float hi[8] = {q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]};
    return make_uint2(pack_e2m1x8(lo), pack_e2m1x8(hi));
}

// A group of 32 values, x[i] the value of element i, as 16 bytes of E2M1 pairs and its
// single E4M3 scale byte (`KvFormat::Nvfp4G32`, 544 B/slot).
__device__ __forceinline__ uint4 fp4_group32(const float (&x)[32], uint8_t& scale) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    scale = fp4_scale_of(amax);
    const float s = e4m3_value(scale);
    float q[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        q[i] = s == 0.f ? 0.f : __fdiv_rn(x[i], s);
    }
    const float q0[8] = {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
    const float q1[8] = {q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]};
    const float q2[8] = {q[16], q[17], q[18], q[19], q[20], q[21], q[22], q[23]};
    const float q3[8] = {q[24], q[25], q[26], q[27], q[28], q[29], q[30], q[31]};
    return make_uint4(pack_e2m1x8(q0), pack_e2m1x8(q1), pack_e2m1x8(q2), pack_e2m1x8(q3));
}

// Loads 16 or 32 BF16 values from `src` and quantizes them into one NVFP4 group + E4M3 scale.
__device__ __forceinline__ uint2 pack_fp4_group16(const __nv_bfloat16* src, uint8_t& scale) {
    float lo[8];
    float hi[8];
    float vals[16];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(src), lo);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), hi);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = lo[i];
        vals[8 + i] = hi[i];
    }
    return fp4_group(vals, scale);
}

__device__ __forceinline__ uint4 pack_fp4_group32(const __nv_bfloat16* src, uint8_t& scale) {
    float vals[32];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float tmp[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8 * q), tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[8 * q + j] = tmp[j];
        }
    }
    return fp4_group32(vals, scale);
}

// Shared per-row KV store helpers for kv_append[_rows[_packed]]_{bf16,fp8,fp4,fp4_g32}.
__device__ __forceinline__ void kv_store_row_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                                  __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                                                  size_t src_row, unsigned slot) {
    const size_t i = threadIdx.x * 8;
    const size_t src = src_row * kKvRow + i;
    const size_t dst = size_t(slot) * kKvRow + i;
    *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k + src);
    *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v + src);
}

__device__ __forceinline__ void kv_store_row_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                                 uint8_t* k_cache, uint8_t* v_cache,
                                                 size_t src_row, unsigned slot) {
    const size_t i = threadIdx.x * 8;
    const size_t src = src_row * kKvRow + i;
    const size_t dst = size_t(slot) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + src), x);
    *reinterpret_cast<uint2*>(k_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + src), x);
    *reinterpret_cast<uint2*>(v_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

template <class F>
__device__ __forceinline__ void kv_store_row_fp4(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                                 uint8_t* k_cache, uint8_t* v_cache,
                                                 size_t src_row, unsigned slot) {
    const int head = threadIdx.x / F::kFp4Scales;
    const int group = threadIdx.x % F::kFp4Scales;
    const size_t src = src_row * kKvRow + threadIdx.x * F::kFp4Group;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const __nv_bfloat16* x = kv == 0 ? k : v;
        uint8_t* cache = kv == 0 ? k_cache : v_cache;
        uint8_t scale;
        if constexpr (F::kFp4Group == 32) {
            *reinterpret_cast<uint4*>(cache + fp4_data_f<F>(slot, head) + group * 16) =
                pack_fp4_group32(x + src, scale);
        } else {
            *reinterpret_cast<uint2*>(cache + fp4_data_f<F>(slot, head) + group * 8) =
                pack_fp4_group16(x + src, scale);
        }
        cache[fp4_scales_f<F>(slot, head) + group] = scale;
    }
}

// The 32 elements of a 16-byte chunk times their two groups' scales, as F32.
__device__ __forceinline__ void unpack_fp4x32(uint4 raw, uint8_t s0, uint8_t s1, float (&v)[32]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#if SIPHON_SM89
    const float sc0 = e4m3_to_f32_scaled_sm89<112>(s0);
    const float sc1 = e4m3_to_f32_scaled_sm89<112>(s1);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float s = w < 2 ? sc0 : sc1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = e2m1x2_to_f32x2_m112_sm89(words[w] >> (8 * i));
            v[8 * w + 2 * i] = f.x * s;
            v[8 * w + 2 * i + 1] = f.y * s;
        }
    }
#else
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        e2m1x8_to_f16x8(words[w], h);
        const float s = e4m3_value(w < 2 ? s0 : s1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
            v[8 * w + 2 * i] = f.x * s;
            v[8 * w + 2 * i + 1] = f.y * s;
        }
    }
#endif
}

// The NVFP4 cache format of decode attention, prefill and the rows kernels. Tiles hold
// the raw bytes, kRowElems per head row, and the scales beside them.
struct Fp4Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = true;
    static constexpr int kFp4Group = 16;
    static constexpr int kFp4Scales = kFp4HeadScales;
    static constexpr int kFp4RowBytes = kFp4Row;
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 32;
    static constexpr int kRowElems = kFp4HeadBytes;
    static constexpr int kChunkStride = 16;
};

// Group-32 NVFP4 cache format (`KvFormat::Nvfp4G32`, 544 B/slot: 4 E4M3 scales per head).
struct Fp4G32Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = true;
    static constexpr int kFp4Group = 32;
    static constexpr int kFp4Scales = kFp4G32HeadScales;
    static constexpr int kFp4RowBytes = kFp4G32Row;
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 32;
    static constexpr int kRowElems = kFp4HeadBytes;
    static constexpr int kChunkStride = 16;
};

// `Fp4Format` / `Fp4G32Format` for the prefill attention that multiplies Q K^T on Blackwell's
// native NVFP4 tensor cores (`kind::mxf4nvf4`, m16n8k64) and P V on block-scaled
// FP8 tensor cores (`kind::mxf8f6f4`, m16n8k32) (`prefill_attention_fp4[_g32]_mma`).
struct Fp4MmaFormat : Fp4Format {};
struct Fp4G32MmaFormat : Fp4G32Format {};

template <class F>
struct IsFp4Mma {
    static constexpr bool value = false;
};
template <>
struct IsFp4Mma<Fp4MmaFormat> {
    static constexpr bool value = true;
};
template <>
struct IsFp4Mma<Fp4G32MmaFormat> {
    static constexpr bool value = true;
};

// Streaming L2 eviction policy: KV cache slabs read once per step should evict first so
// they do not displace reusable weights and activations from L2.
__device__ __forceinline__ uint64_t l2_evict_first() { return siphon_ptx::evict_first_policy(); }

// Copies 4/8/16 bytes from global to shared memory without blocking, or zero-fills when invalid.
__device__ __forceinline__ void copy_async4(void* dst, const void* src, bool valid) {
    siphon_ptx::cp_async4_ca_zfill(siphon_ptx::smem_addr(dst), src, valid ? 4 : 0);
}

__device__ __forceinline__ void copy_async8(void* dst, const void* src, bool valid) {
    siphon_ptx::cp_async8_ca_zfill(dst, src, valid ? 8 : 0);
}

template <int kBytes>
__device__ __forceinline__ void copy_async_scales(void* dst, const void* src, bool valid) {
    if constexpr (kBytes == 4) {
        copy_async4(dst, src, valid);
    } else {
        copy_async8(dst, src, valid);
    }
}

// atomicAdd with acquire and release semantics at GPU scope.
__device__ __forceinline__ unsigned atomic_add_acq_rel(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void copy_async16(void* dst, const void* src, bool valid) {
    siphon_ptx::cp_async16_cg_zfill(siphon_ptx::smem_addr(dst), src, valid ? 16 : 0);
}

__device__ __forceinline__ void copy_async16_evict(void* dst, const void* src, bool valid, uint64_t policy) {
    siphon_ptx::cp_async16_cg_evict_zfill(siphon_ptx::smem_addr(dst), src, valid ? 16 : 0, policy);
}

__device__ __forceinline__ void copy_async_commit() { siphon_ptx::cp_async_commit(); }
__device__ __forceinline__ void copy_async_wait_all() { siphon_ptx::cp_async_wait<0>(); }

#if SIPHON_SM89
__device__ __forceinline__ void decode_mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void copy_async_wait_one() { siphon_ptx::cp_async_wait<1>(); }

template <class F>
struct alignas(16) DecodeShared {
    static constexpr int kTile = F::kTile;
    // NVFP4 tiles are half the byte size of FP8 (8.7 KB vs 16.4 KB): use a 4-stage ring on
    // sm_89 and a 3-stage ring on sm_120a to match FP8's in-flight byte depth per SM.
    static constexpr int kStages = F::kFp4 ? (SIPHON_SM89 ? 4 : 3) : 2;
    // 16-byte chunks in one key or value head.
    static constexpr int kChunks = kHeadDim / F::kChunkElems;
    // Staged key and value tiles, [kTile, 128] each. Key rows are
    // swizzled so concurrent shared-memory reads hit distinct banks.
    typename F::Elem k[kStages][kTile * F::kRowElems];
    typename F::Elem v[kStages][kTile * F::kRowElems];
    // NVFP4: each tile row's 4 or 8 scale bytes (stubs otherwise).
    static constexpr int kScaleTile = F::kFp4 ? kTile * F::kFp4Scales : 16;
    uint8_t ks[kStages][kScaleTile];
    uint8_t vs[kStages][kScaleTile];
    // Per-warp partial scores over each warp's quarter of the dims.
    float scores[kWarps][kGroup][kTile];
    // Softmax weights of the tile's keys for the 3 heads, padded to 4.
    float4 weights[kTile];
    // Rescale factor of each head's accumulators for the current tile.
    float factor[kGroup];
    // Combined softmax denominator of each head, in the combining block.
    float total[kGroup];
    // Fused step only: the 3 scaled queries, the 3 relative states, and the
    // new key and value of the block's KV head in the cache format.
    float q[kGroup][kHeadDim];
    float rel[kGroup][kRelDim];
    alignas(16) typename F::Elem new_k[F::kRowElems];
    alignas(16) typename F::Elem new_v[F::kRowElems];
    alignas(8) uint8_t new_ks[F::kFp4Scales];
    alignas(8) uint8_t new_vs[F::kFp4Scales];
    bool last;
};

template <class F>
__device__ __forceinline__ int decode_k_chunk(int chunk, int row) {
    constexpr int kChunks = DecodeShared<F>::kChunks;
    if constexpr (F::kFp4 && SIPHON_SM89) {
        // 8 consecutive rows (g = 0..7 in mma.sync.m16n8k16) map to 8 distinct 4-bank quads.
        return chunk ^ ((row >> 1) & 3);
    } else {
        return chunk ^ (row % kChunks);
    }
}

// Starts copying the key and value tile that begins at slot `first`. Slots at
// or past `end` read as zeros. When `evict_first` is true (global KV caches),
// uses `L2::evict_first` so streaming long KV slabs does not displace weights
// from L2.
template <class F>
__device__ __forceinline__ void load_tile(DecodeShared<F>& sm, int stage, const typename F::Elem* k_cache,
                                          const typename F::Elem* v_cache, int kv_head, unsigned first,
                                          unsigned end, bool evict_first = false) {
    constexpr int kTile = F::kTile;
    constexpr int kChunks = DecodeShared<F>::kChunks;
    constexpr int kElems = F::kChunkStride;
    constexpr int kRow = F::kRowElems;
    const uint64_t policy = evict_first ? l2_evict_first() : 0ull;
#pragma unroll
    for (int k = 0; k < kTile * kChunks / kThreads; ++k) {
        const int i = threadIdx.x + k * kThreads;
        const int row = i / kChunks;
        const int chunk = i % kChunks;
        const unsigned slot = first + row;
        const bool valid = slot < end;
        const size_t offset = F::kFp4 ? fp4_data_f<F>(valid ? slot : 0, kv_head) + chunk * kElems
                                      : size_t(valid ? slot : 0) * kKvRow + kv_head * kHeadDim + chunk * kElems;
        if (evict_first) {
            copy_async16_evict(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems],
                               k_cache + offset, valid, policy);
            copy_async16_evict(&sm.v[stage][row * kRow + chunk * kElems], v_cache + offset, valid, policy);
        } else {
            copy_async16(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems], k_cache + offset, valid);
            copy_async16(&sm.v[stage][row * kRow + chunk * kElems], v_cache + offset, valid);
        }
    }
    if constexpr (F::kFp4) {
        // Thread t < kTile copies row t's key scales, thread kTile + t its value scales.
        // Never mark scales L2::evict_first: 4 (g16) or 8 (g32) KV heads share each
        // 32-/64-byte L2 sector, so keeping normal retention avoids 4x-8x sector overfetch.
        static_assert(2 * kTile <= kThreads);
        const int row = threadIdx.x % kTile;
        const unsigned slot = first + row;
        const bool valid = slot < end;
        const size_t offset = fp4_scales_f<F>(valid ? slot : 0, kv_head);
        if (threadIdx.x < kTile) {
            copy_async_scales<F::kFp4Scales>(&sm.ks[stage][row * F::kFp4Scales], k_cache + offset, valid);
        } else if (threadIdx.x < 2 * kTile) {
            copy_async_scales<F::kFp4Scales>(&sm.vs[stage][row * F::kFp4Scales], v_cache + offset, valid);
        }
    }
    copy_async_commit();
}

// sum_k r[k] * t[k] for the 16 relative dims, summed as MLX's BF16 matmul does
// (see the top). Products of two BF16 values are exact in F32.
__device__ __forceinline__ float relative_bias_dot(const float (&r)[kRelDim], const float (&t)[kRelDim]) {
    float x[kRelDim];
#pragma unroll
    for (int k = 0; k < kRelDim; ++k) {
        x[k] = fmul(r[k], t[k]);
    }
    float pair[kRelDim / 2];
#pragma unroll
    for (int k = 0; k < kRelDim / 2; ++k) {
        pair[k] = fadd(x[2 * k], x[2 * k + 1]);
    }
    float quad[kRelDim / 4];
#pragma unroll
    for (int k = 0; k < kRelDim / 4; ++k) {
        quad[k] = fadd(pair[k], pair[k + kRelDim / 4]);
    }
    return fadd(fadd(fadd(quad[0], quad[1]), quad[2]), quad[3]);
}


__device__ __forceinline__ float fsub(float a, float b) {
    float r;
    asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fdiv(float a, float b) {
    float r;
    asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// MLX's Metal sigmoid: y = 1 / (1 + exp(|x|)), and 1 - y for positive x.
__device__ __forceinline__ float mlx_sigmoid(float x) {
    const float y = fdiv(1.f, fadd(1.f, expf(fabsf(x))));
    return x < 0.f ? y : fsub(1.f, y);
}

// Round to nearest even, flushing subnormal inputs as MLX's cast does.
__device__ __forceinline__ __nv_bfloat16 to_bf16_ftz(float x) {
    return __float2bfloat16(fabsf(x) < FLT_MIN ? copysignf(0.f, x) : x);
}

constexpr float kLog2e = 1.4426950408889634f;
// The softmax weights and sums carry a factor of 2^15, which cancels in O / l,
// so that F16 weights keep full precision down to 2^-29 of the largest one
// instead of 2^-14. The largest weight, 2^15, stays below F16's 65504.
constexpr float kPScaleLog2 = 15.f;
constexpr float kPScale = 32768.f;

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    siphon_ptx::ldmatrix_x4(r, siphon_ptx::smem_addr(p));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(siphon_ptx::smem_addr(p)));
}

// c += a b for a 16x16 BF16 A fragment, a 16x8 BF16 B fragment and F32 c.
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    siphon_ptx::mma_bf16_m16n8k16(c, a[0], a[1], a[2], a[3], b0, b1);
}

// 2^x, flushing subnormal results to zero; -inf gives 0.
__device__ __forceinline__ float exp2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// c += a b for a 16x16 F16 A fragment, a 16x8 F16 B fragment and F32 c.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// A BF16 pair as an F16 pair: exact for magnitudes from 2^-14 to 65504, and
// within 2^-25 below.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t x) {
    return pack_f16x2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Two E4M3 values (first in the low byte) as a BF16 pair, exact.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t pair) {
    const float2 f = e4m3x2_to_float2(pair);
    return pack_bf16x2(f.x, f.y);
}

// Two E4M3 values (first in the low byte) as an F16 pair, exact.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t pair) {
    return siphon_quant::e4m3x2_to_f16x2(pair);
}

}  // namespace
