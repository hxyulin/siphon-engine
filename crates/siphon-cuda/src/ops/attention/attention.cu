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

// Two E4M3 values (the low byte is the first) as F32, exact: the hardware
// converts E4M3 pairs to F16 pairs.
__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3)));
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
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// Copies 4 bytes from global to shared memory without blocking, or writes 4 zero bytes
// when `valid` is false.
__device__ __forceinline__ void copy_async4(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(shared), "l"(src), "r"(valid ? 4 : 0));
}

// Copies 8 bytes from global to shared memory without blocking, or writes 8 zero bytes
// when `valid` is false.
__device__ __forceinline__ void copy_async8(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(shared), "l"(src), "r"(valid ? 8 : 0));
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

// Copies 16 bytes from global to shared memory without blocking, or writes 16
// zero bytes when `valid` is false.
__device__ __forceinline__ void copy_async16(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void copy_async16_evict(void* dst, const void* src, bool valid, uint64_t policy) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(shared), "l"(src),
                 "r"(valid ? 16 : 0), "l"(policy));
}

__device__ __forceinline__ void copy_async_commit() {
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void copy_async_wait_all() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

#if SIPHON_SM89
__device__ __forceinline__ void decode_mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void copy_async_wait_one() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
}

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

}  // namespace

// bias[h, r] = sum_k rel[h, k] * table[k, r] for rel [24, 16] and table
// [16, extent], written as BF16 [24, extent]. One thread per output.
extern "C" __global__ void __launch_bounds__(256)
relative_bias_bf16(const __nv_bfloat16* rel, const __nv_bfloat16* table, __nv_bfloat16* bias, int extent) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    if (r >= extent) {
        return;
    }
    float a[kRelDim];
    float b[kRelDim];
#pragma unroll
    for (int k = 0; k < kRelDim; ++k) {
        a[k] = __bfloat162float(rel[h * kRelDim + k]);
        b[k] = __bfloat162float(table[size_t(k) * extent + r]);
    }
    bias[h * extent + r] = __float2bfloat16(relative_bias_dot(a, b));
}

// The bias of `rows` = gridDim.x rows at once: rel [rows, 24, 16] and table
// [16, extent] give bias [rows, 24, extent], each value as relative_bias_bf16
// computes it, bit for bit. Block i takes row i. Thread t keeps table columns
// 4t..4t+3 (and those 4 * blockDim.x further on) in registers and computes
// them for all 24 heads, writing 4 values at a time. `extent` is a multiple
// of 4.
extern "C" __global__ void __launch_bounds__(256)
relative_bias_rows_bf16(const __nv_bfloat16* rel, const __nv_bfloat16* table, __nv_bfloat16* bias, int extent) {
    __shared__ __align__(16) float rel_s[kHeads * kRelDim];
    const size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < kHeads * kRelDim; i += blockDim.x) {
        rel_s[i] = __bfloat162float(rel[row * kHeads * kRelDim + i]);
    }
    __syncthreads();
    for (int c = 4 * threadIdx.x; c < extent; c += 4 * blockDim.x) {
        float t[4][kRelDim];
#pragma unroll
        for (int k = 0; k < kRelDim; ++k) {
            float v[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(table + size_t(k) * extent + c), v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t[j][k] = v[j];
            }
        }
#pragma unroll 2
        for (int h = 0; h < kHeads; ++h) {
            float r[kRelDim];
#pragma unroll
            for (int k = 0; k < kRelDim; k += 4) {
                const float4 x = *reinterpret_cast<const float4*>(&rel_s[h * kRelDim + k]);
                r[k] = x.x;
                r[k + 1] = x.y;
                r[k + 2] = x.z;
                r[k + 3] = x.w;
            }
            uint32_t packed[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const __nv_bfloat162 pair =
                    __floats2bfloat162_rn(relative_bias_dot(r, t[2 * j]), relative_bias_dot(r, t[2 * j + 1]));
                packed[j] = *reinterpret_cast<const uint32_t*>(&pair);
            }
            *reinterpret_cast<uint2*>(bias + (row * kHeads + h) * extent + c) = make_uint2(packed[0], packed[1]);
        }
    }
}

// Writes one token's k and v ([8, 128] each) into the caches ([slots, 8, 128])
// at slot *position mod slots. One block of 128 threads, 8 elements per thread.
extern "C" __global__ void __launch_bounds__(128)
kv_append_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
               const unsigned* position, unsigned slots) {
    const size_t i = threadIdx.x * 8;
    const size_t dst = size_t(*position % slots) * kKvRow + i;
    *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k + i);
    *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v + i);
}

// The FP8 variant of `kv_append_bf16`: rounds each BF16 value to E4M3, nearest
// even and saturated to +-448, without a scale. Keys are L2-clipped to norm
// sqrt(512) and values RMS-normed per head, so no element exceeds 22.7 and
// saturation never happens. E4M3 keeps 3 mantissa bits (relative error at most
// 2^-4) down to 2^-6; smaller elements round to multiples of 2^-9.
extern "C" __global__ void __launch_bounds__(128)
kv_append_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k_cache, uint8_t* v_cache,
              const unsigned* position, unsigned slots) {
    const size_t i = threadIdx.x * 8;
    const size_t dst = size_t(*position % slots) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + i), x);
    *reinterpret_cast<uint2*>(k_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + i), x);
    *reinterpret_cast<uint2*>(v_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

namespace {

// The helpers below repeat those of the same names in norm.cu and
// elementwise.cu, so that the fused decode step rounds exactly as
// attention_post_bf16 and attention_gate_bf16 do.

// Metal's `simd_sum`: a butterfly over lane offsets 1, 2, 4, 8, 16.
__device__ __forceinline__ float warp_sum_metal(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// `states * min(threshold / (norm + 1e-6), 1)` with MLX's F32 constants.
__device__ __forceinline__ float l2_clip_factor(float sum_squares, float threshold) {
    const float norm = __fsqrt_rn(sum_squares);
    return fminf(__fdiv_rn(threshold, __fadd_rn(norm, 1e-6f)), 1.f);
}

// The L2 clip's sum for one 128-wide head: each lane adds its 4 rounded
// squares, then a warp sum.
__device__ __forceinline__ float l2_sum_128(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(v[i], v[i]));
    }
    return warp_sum_metal(acc);
}

__device__ __forceinline__ float fma_sum_squares(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(v[i], v[i], acc);
    }
    return acc;
}

__device__ __forceinline__ float inv_rms_f32(float sum_squares, int n, float eps) {
    return 1.f / sqrtf(sum_squares / static_cast<float>(n) + eps);
}

// The `FullAttention` query scale at `position`.
__device__ __forceinline__ float log_scale_tau(uint32_t position, float alpha, float n_floor) {
    const float pos = float(position);
    const float ratio = fmaxf(__fdiv_rn(__fadd_rn(pos, 1.f), n_floor), 1.f);
    return __fadd_rn(1.f, __fmul_rn(alpha, __logf(ratio)));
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

// conv_step::short_conv_window with the channel's 4 taps in registers: the
// BF16 output as F32.
__device__ __forceinline__ float short_conv_taps(const float (&win)[conv_step::kKernel],
                                                 const float (&taps)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < conv_step::kKernel; ++k) {
        acc = __fadd_rn(acc, __fmul_rn(conv_step::round_bf16(win[k]), taps[k]));
    }
    const float conv = conv_step::round_bf16(acc);
    return conv_step::round_bf16(
        __fdiv_rn(__fadd_rn(conv, win[conv_step::kKernel - 1]), conv_step::kShortDivisor));
}

// conv_step::dynamic_conv_window with the channel's F32 static weights and the
// row's BF16 dynamic taps, per lag, in registers: the BF16 output as F32.
__device__ __forceinline__ float dynamic_conv_taps(const float (&win)[conv_step::kKernel],
                                                   const float (&statics)[conv_step::kKernel],
                                                   const float (&dynamic)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
        const float w = __fadd_rn(statics[lag], dynamic[lag]);
        acc = __fadd_rn(acc, __fmul_rn(win[conv_step::kKernel - 1 - lag], w));
    }
    return conv_step::round_bf16(
        __fdiv_rn(__fadd_rn(acc, win[conv_step::kKernel - 1]), conv_step::kDynamicDivisor));
}

// Inputs of the fused decode step (`decode_step_bf16`) beyond those of decode
// attention: those of attention_post_bf16, the bias table, the gate and the
// caches to append to.
template <class F>
struct StepInputs {
    const __nv_bfloat16* k_raw;
    const __nv_bfloat16* v_raw;
    const __nv_bfloat16* k_weight;
    const __nv_bfloat16* v_weight;
    const __nv_bfloat16* k_dynamic;
    const __nv_bfloat16* v_dynamic;
    const float* k_static;
    const float* v_static;
    float* k_state;
    float* v_state;
    const __nv_bfloat16* q_raw;
    const __nv_bfloat16* q_scale;
    const __nv_bfloat16* r_raw;
    const __nv_bfloat16* r_scale;
    const __nv_bfloat16* table;
    const __nv_bfloat16* gate;
    typename F::Elem* k_cache;
    typename F::Elem* v_cache;
    int log_scale;
    float alpha;
    float n_floor;
    float qk_threshold;
    float rel_threshold;
    float eps;
};

// Table columns [16] of this lane's keys in the tile that starts at slot
// `first`, as BF16 bits: key lane + 32 j at distance d < extent gets
// table[:, d]. Other entries are left alone; the score phase skips their
// bias. The bits stay unconverted so that nothing waits for the loads until
// the score phase.
template <int kLaneKeys>
__device__ __forceinline__ void load_columns(unsigned short (&columns)[kLaneKeys][kRelDim], const __nv_bfloat16* table,
                                             unsigned extent, unsigned first, unsigned end, unsigned newest,
                                             unsigned slots, int lane) {
#pragma unroll
    for (int j = 0; j < kLaneKeys; ++j) {
        const unsigned slot = first + lane + 32 * j;
        const unsigned distance = (newest + slots - slot) % slots;
        if (slot < end && distance < extent) {
#pragma unroll
            for (int k = 0; k < kRelDim; ++k) {
                columns[j][k] = __bfloat16_as_ushort(table[size_t(k) * extent + distance]);
            }
        }
    }
}

// Writes the step's new key and value row of this block's KV head over row
// `row` of the tile in `stage`. Each thread rewrites the chunks it copied in
// load_tile, after its own copies have landed, so the barrier that follows
// publishes them with the rest of the tile.
template <class F>
__device__ __forceinline__ void patch_tile(DecodeShared<F>& sm, int stage, int row) {
    constexpr int kChunks = DecodeShared<F>::kChunks;
    constexpr int kElems = F::kChunkStride;
    constexpr int kRow = F::kRowElems;
#pragma unroll
    for (int k = 0; k < F::kTile * kChunks / kThreads; ++k) {
        const int i = threadIdx.x + k * kThreads;
        if (i / kChunks == row) {
            const int chunk = i % kChunks;
            *reinterpret_cast<uint4*>(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_k[chunk * kElems]);
            *reinterpret_cast<uint4*>(&sm.v[stage][row * kRow + chunk * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_v[chunk * kElems]);
        }
    }
    if constexpr (F::kFp4) {
        // The threads that copied row `row`'s scales in load_tile.
        if constexpr (F::kFp4Scales == 4) {
            if (threadIdx.x == row) {
                *reinterpret_cast<uint32_t*>(&sm.ks[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint32_t*>(sm.new_ks);
            } else if (threadIdx.x == F::kTile + row) {
                *reinterpret_cast<uint32_t*>(&sm.vs[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint32_t*>(sm.new_vs);
            }
        } else {
            if (threadIdx.x == row) {
                *reinterpret_cast<uint2*>(&sm.ks[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint2*>(sm.new_ks);
            } else if (threadIdx.x == F::kTile + row) {
                *reinterpret_cast<uint2*>(&sm.vs[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint2*>(sm.new_vs);
            }
        }
    }
}

// Decode attention of one token over a KV cache, for all 24 query heads.
//
// Block (g, j) handles KV head g = blockIdx.x and its query heads 3g..3g+2
// over split j = blockIdx.y of the cache slots. The n = min(p + 1, slots) live
// slots are cut into gridDim.y contiguous splits of whole tiles; splits past
// the last live slot hold no keys, and their blocks exit at once. The launch
// therefore stays the same at every position p = *position_ptr, and a captured
// graph serves them all.
//
// Within a block, for each tile of T = 32 (BF16) or 64 (E4M3) keys:
// 1. Warp w multiplies dims 32w..32w+31 of the 3 queries with the T keys,
//    lane l taking keys l, l + 32, ...
// 2. Warp h < 3 adds the 4 partial scores and the bias of head h, and updates
//    head h's running max over the split. Lane l keeps a running sum over its
//    own keys.
// 3. Every warp rescales its accumulators [3 heads, 4 dims per lane] by the
//    change in each head's max, then adds the weighted values of T / 4 of the
//    tile's keys.
// The next tile's copy runs during the current tile's arithmetic.
//
// Each block writes its unnormalized output, max and sum per head to
// partial_out[h, j, 128], partial_max[h, j] and partial_sum[h, j] (F32). The
// last block of KV head g to finish, counted in counters[g], combines the
// splits of heads 3g..3g+2 into out[h, 128] and resets counters[g] to zero for
// the next call. The sink enters split 0 as a key with score sinks[h] and a
// zero value.
//
// `slots` is the cache size, `window` the sliding window (0 for none) and
// `extent` the bias table width.
//
// With kStep, the block also does the work of the kernels around attention in
// a decode step (see decode_step_bf16), from `step`: q and bias are unused.
template <class F, bool kStep>
__device__ __forceinline__ void decode_attention(const __nv_bfloat16* q, const typename F::Elem* k_cache,
                                                 const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                                 const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                                 float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                                                 const unsigned* position_ptr, unsigned slots, unsigned window,
                                                 unsigned extent, float scale, const StepInputs<F>& step) {
    constexpr int kTile = F::kTile;
    // Keys of a tile each lane scores, and each warp accumulates in the value
    // phase.
    constexpr int kLaneKeys = kTile / 32;
    constexpr int kWarpKeys = kTile / kWarps;
    constexpr int kElems = F::kChunkElems;
    constexpr int kChunks = DecodeShared<F>::kChunks;
    __shared__ DecodeShared<F> sm;
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int splits = gridDim.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // The 3 query heads of this block are rows head0..head0+2.
    const int head0 = kv_head * kGroup;
    // Score and softmax state of head h = warp, for warps 0..2.
    const int head = head0 + min(warp, kGroup - 1);
    // With kStep: the relative head of lane l < 3 of warp 2, and the key and
    // value channels c0..c0+3 that each lane of warp 3 computes in the
    // appending block. Index kv is 0 for the key, 1 for the value.
    const int rel_head = head0 + min(lane, kGroup - 1);
    const int c0 = kv_head * kHeadDim + lane * 4;
    const bool is_kv_warp = warp == kWarps - 1;
    const bool is_rel_warp = warp == kGroup - 1;

    // Position is written by the previous step (never by the preceding QKV projections), so
    // inactive split blocks exit immediately before issuing weight loads or waiting on PDL.
    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned newest = position % slots;
    // Slots per split: an even share of n, rounded up to whole tiles.
    const unsigned share = (n + splits - 1) / splits;
    const unsigned chunk = (share + kTile - 1) / kTile * kTile;
    const int used = (n + chunk - 1) / chunk;
    if (split >= used) {
        return;
    }
    const unsigned begin = split * chunk;
    const unsigned end = min(begin + chunk, n);
    const int tiles = (end - begin + kTile - 1) / kTile;
    // With kStep, only the block whose split holds the newest slot appends and updates conv.
    const bool appends = kStep && newest - begin < end - begin;

    // With kStep, the weights load first, since they do not depend on the preceding QKV
    // projections. Warp 3 loads the conv weights only in the appending block: 16 BF16 taps
    // [channel, tap] for a static conv, the F32 static weights [lag, channel] for a dynamic one.
    const bool dynamic = step.k_dynamic != nullptr;
    uint2 q_scale_raw;
    uint2 r_scale_raw[kRelDim / 4];
    uint4 taps_raw[2][2];
    float4 statics[2][conv_step::kKernel];
    if constexpr (kStep) {
        q_scale_raw = *reinterpret_cast<const uint2*>(step.q_scale + head * kHeadDim + lane * 4);
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_scale_raw[i] = *reinterpret_cast<const uint2*>(step.r_scale + rel_head * kRelDim + 4 * i);
        }
        if (appends && is_kv_warp) {
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                if (dynamic) {
                    const float* weights = kv == 0 ? step.k_static : step.v_static;
#pragma unroll
                    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                        statics[kv][lag] = *reinterpret_cast<const float4*>(weights + lag * kKvRow + c0);
                    }
                } else {
                    const __nv_bfloat16* weights = kv == 0 ? step.k_weight : step.v_weight;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        taps_raw[kv][i] = *reinterpret_cast<const uint4*>(weights + c0 * conv_step::kKernel + 8 * i);
                    }
                }
            }
        }
    }

    // With kStep, warp 3 loads the raw inputs, conv states [3 rows] and dynamic taps of its
    // key (index 0) and value (1) channels only in the appending block.
    uint16_t gate_raw[kGroup];
    uint2 q_raw;
    uint2 r_raw[kRelDim / 4];
    uint2 x_raw[2];
    float4 state[2][conv_step::kKernel - 1];
    uint2 dynamic_raw[2];
    if constexpr (kStep) {
        // The output projection after this kernel launches with PDL; triggering here lets
        // it launch once every active block has started, 0.04 ms per decode step.
        pdl_trigger();
        pdl_wait();
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            gate_raw[h] = __bfloat16_as_ushort(step.gate[(head0 + h) * kHeadDim + threadIdx.x]);
        }
        q_raw = *reinterpret_cast<const uint2*>(step.q_raw + head * kHeadDim + lane * 4);
        if (is_rel_warp) {
#pragma unroll
            for (int i = 0; i < kRelDim / 4; ++i) {
                r_raw[i] = *reinterpret_cast<const uint2*>(step.r_raw + rel_head * kRelDim + 4 * i);
            }
        }
        if (appends && is_kv_warp) {
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                x_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? step.k_raw : step.v_raw) + c0);
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    state[kv][k] =
                        *reinterpret_cast<const float4*>((kv == 0 ? step.k_state : step.v_state) + k * kKvRow + c0);
                }
                if (dynamic) {
                    dynamic_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? step.k_dynamic : step.v_dynamic) +
                                                                      kv_head * conv_step::kKernel);
                }
            }
        }
    }

    constexpr int kStages = DecodeShared<F>::kStages;
    constexpr bool kFp4Mma = F::kFp4 && SIPHON_SM89;
    const bool evict_first = window == 0;
    load_tile(sm, 0, k_cache, v_cache, kv_head, begin, end, evict_first);
    if constexpr (kStages > 2) {
#pragma unroll
        for (int s = 1; s < kStages - 1; ++s) {
            if (s < tiles) {
                load_tile(sm, s, k_cache, v_cache, kv_head, begin + s * kTile, end, evict_first);
            }
        }
    }

    // Whether any slot in tile `[tile_first .. tile_first + kTile - 1]` can have distance < extent.
    const auto tile_may_have_bias = [&](unsigned tile_first) {
        return window != 0 || newest < extent || tile_first + unsigned(kTile) > newest - extent;
    };

    // This warp's quarter of the 3 scaled queries (`qf` on sm_89 NVFP4 uses 4 regs instead of
    // 96 and omits live `rel`/`columns` regs so 4 blocks/SM fit at <= 128 regs/thread).
    float qs[kFp4Mma ? 1 : kGroup][kFp4Mma ? 1 : kWarpDims];
    uint32_t qf[2][2] = {};
    // With kStep: head `head`'s relative state, the table columns of this
    // lane's keys in the current tile, and the output gates (the sigmoids)
    // of this thread's dims.
    float rel[kFp4Mma ? 1 : kRelDim];
    unsigned short columns[kFp4Mma ? 1 : kLaneKeys][kFp4Mma ? 1 : kRelDim];
    float gate[kGroup];
    if constexpr (kStep) {
        if constexpr (!kFp4Mma) {
            if (warp < kGroup && tile_may_have_bias(begin)) {
                load_columns(columns, step.table, extent, begin, end, newest, slots, lane);
            }
        }
        const float tau = step.log_scale ? log_scale_tau(position, step.alpha, step.n_floor) : 1.f;
        // bf16(x * tau) as log_scale_bf16 does it, or x unchanged.
        const auto scaled = [&](float x) {
            return step.log_scale ? conv_step::round_bf16(__fmul_rn(x, tau)) : x;
        };
        if (warp < kGroup) {
            // The query of head `head`: scaled L2 clip and log scale.
            float s[4];
            float sc[4];
            unpack_bf16x4(q_raw, s);
            unpack_bf16x4(q_scale_raw, sc);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[i] = __fmul_rn(s[i], sc[i]);
            }
            const float factor = l2_clip_factor(l2_sum_128(s), step.qk_threshold);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sm.q[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
            }
        }
        if (is_rel_warp && lane < kGroup) {
            // The relative state of head head0 + lane, summed in order as
            // l2_clip_bf16_16 does.
            float s[kRelDim];
#pragma unroll
            for (int i = 0; i < kRelDim / 4; ++i) {
                float part[4];
                float sc[4];
                unpack_bf16x4(r_raw[i], part);
                unpack_bf16x4(r_scale_raw[i], sc);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[4 * i + j] = __fmul_rn(part[j], sc[j]);
                }
            }
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kRelDim; ++i) {
                acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
            }
            const float factor = l2_clip_factor(acc, step.rel_threshold);
#pragma unroll
            for (int i = 0; i < kRelDim; ++i) {
                sm.rel[lane][i] = scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
            }
        }
        if (appends && is_kv_warp) {
            // The convs, then the L2 clip of the key and the RMS norm of the
            // value, rounded to BF16, then stored in the cache format.
            // win[kv][i]: channel c0 + i's window, oldest row first.
            float win[2][4][conv_step::kKernel];
            float y[2][4];
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                float x[4];
                unpack_bf16x4(x_raw[kv], x);
                float taps[16];
                float lag_taps[conv_step::kKernel];
                if (dynamic) {
                    unpack_bf16x4(dynamic_raw[kv], lag_taps);
                } else {
                    float half[8];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unpack_bf16x8(taps_raw[kv][i], half);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            taps[8 * i + j] = half[j];
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto element = [i](float4 v) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
#pragma unroll
                    for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                        win[kv][i][k] = element(state[kv][k]);
                    }
                    win[kv][i][conv_step::kKernel - 1] = x[i];
                    if (dynamic) {
                        float lag_statics[conv_step::kKernel];
#pragma unroll
                        for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                            lag_statics[lag] = element(statics[kv][lag]);
                        }
                        y[kv][i] = dynamic_conv_taps(win[kv][i], lag_statics, lag_taps);
                    } else {
                        const float channel_taps[conv_step::kKernel] = {taps[4 * i], taps[4 * i + 1],
                                                                        taps[4 * i + 2], taps[4 * i + 3]};
                        y[kv][i] = short_conv_taps(win[kv][i], channel_taps);
                    }
                }
            }
            const float factor = l2_clip_factor(l2_sum_128(y[0]), step.qk_threshold);
            const float norm = inv_rms_f32(warp_sum_metal(fma_sum_squares(y[1])), kHeadDim, step.eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[0][i] = conv_step::round_bf16(__fmul_rn(y[0][i], factor));
                y[1][i] = conv_step::round_bf16(y[1][i] * norm);
            }
            if constexpr (F::kFp4) {
                // Lanes 4i..4i+3 (g16) or 8i..8i+7 (g32) hold group i of the head.
#pragma unroll
                for (int kv = 0; kv < 2; ++kv) {
                    float amax = fmaxf(fmaxf(fabsf(y[kv][0]), fabsf(y[kv][1])), fmaxf(fabsf(y[kv][2]), fabsf(y[kv][3])));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    if constexpr (F::kFp4Group == 32) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    }
                    const uint8_t s8 = fp4_scale_of(amax);
                    const float sc = e4m3_value(s8);
                    float x[8] = {};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        x[i] = sc == 0.f ? 0.f : __fdiv_rn(y[kv][i], sc);
                    }
                    const auto code = uint16_t(pack_e2m1x8(x) & 0xffffu);
                    uint8_t* cache = kv == 0 ? step.k_cache : step.v_cache;
                    *reinterpret_cast<uint16_t*>(cache + fp4_data_f<F>(newest, kv_head) + 2 * lane) = code;
                    *reinterpret_cast<uint16_t*>((kv == 0 ? sm.new_k : sm.new_v) + 2 * lane) = code;
                    constexpr int kGroupLanes = F::kFp4Group / 4;
                    if (lane % kGroupLanes == 0) {
                        cache[fp4_scales_f<F>(newest, kv_head) + lane / kGroupLanes] = s8;
                        (kv == 0 ? sm.new_ks : sm.new_vs)[lane / kGroupLanes] = s8;
                    }
                }
            } else {
                const size_t row = size_t(newest) * kKvRow + c0;
                F::store4(step.k_cache + row, y[0]);
                F::store4(step.v_cache + row, y[1]);
                F::store4(sm.new_k + lane * 4, y[0]);
                F::store4(sm.new_v + lane * 4, y[1]);
            }
            // Shift the raw inputs into the conv states.
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    *reinterpret_cast<float4*>((kv == 0 ? step.k_state : step.v_state) + k * kKvRow + c0) =
                        make_float4(win[kv][0][k + 1], win[kv][1][k + 1], win[kv][2][k + 1], win[kv][3][k + 1]);
                }
            }
        }
        // Warp 3 takes its gates in the softmax phase of the first tile, where
        // it waits anyway.
        if (!is_kv_warp) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                gate[h] = mlx_sigmoid(__uint_as_float(unsigned(gate_raw[h]) << 16));
            }
        }
        __syncthreads();
        if constexpr (kFp4Mma) {
            const int g = lane / 4;
            const int t = lane % 4;
            if (g < kGroup) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int d0 = warp * kWarpDims + ks * 16 + 2 * t;
                    const __half2 h0 = __floats2half2_rn(sm.q[g][d0], sm.q[g][d0 + 1]);
                    const __half2 h1 = __floats2half2_rn(sm.q[g][d0 + 8], sm.q[g][d0 + 9]);
                    qf[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                    qf[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
#pragma unroll
                for (int c = 0; c < kWarpDims; ++c) {
                    qs[h][c] = sm.q[h][warp * kWarpDims + c];
                }
            }
#pragma unroll
            for (int k = 0; k < kRelDim; ++k) {
                rel[k] = sm.rel[min(warp, kGroup - 1)][k];
            }
        }
    } else if constexpr (!kFp4Mma) {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
#pragma unroll
            for (int c = 0; c < kWarpDims / 8; ++c) {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(q + (head0 + h) * kHeadDim + warp * kWarpDims + c * 8);
                float vals[8];
                unpack_bf16x8(raw, vals);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qs[h][c * 8 + i] = scale * vals[i];
                }
            }
        }
    }

    if constexpr (F::kFp4 && !kFp4Mma) {
        // Pre-scale qs by 2^+56 once so QK dot products can decode E2M1 directly to
        // F32 * 2^-112 via bit-shifts (zero F2F) and fold 2^+56 into the group scale.
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
#pragma unroll
            for (int c = 0; c < kWarpDims; ++c) {
                qs[h][c] *= 0x1p56f;
            }
        }
    }
    float m = -FLT_MAX;
    float sum = 0.f;
    if (split == 0) {
        m = __bfloat162float(sinks[head]);
        sum = lane == 0 ? 1.f : 0.f;
    }
    float o[kGroup][4] = {};

    for (int t = 0; t < tiles; ++t) {
        const int stage = t % kStages;
        const unsigned first = begin + t * kTile;
        if constexpr (kStages == 4) {
            const int rem = tiles - 1 - t;
            if (rem >= 2) {
                asm volatile("cp.async.wait_group 2;" ::: "memory");
            } else if (rem == 1) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                copy_async_wait_all();
            }
        } else if constexpr (kStages == 3) {
            if (t + 1 < tiles) {
                copy_async_wait_one();
            } else {
                copy_async_wait_all();
            }
        } else {
            copy_async_wait_all();
        }
        if (appends && newest - first < unsigned(kTile)) {
            patch_tile(sm, stage, int(newest - first));
        }
        __syncthreads();
        if (t + kStages - 1 < tiles) {
            load_tile(sm, (t + kStages - 1) % kStages, k_cache, v_cache, kv_head,
                      first + (kStages - 1) * kTile, end, evict_first);
        }

        // 1. Partial scores of keys `0..kTile-1` over this warp's 32 dims.
        if constexpr (kFp4Mma) {
#if SIPHON_SM89
            const int g = lane / 4;
            const int t = lane % 4;
            const int sh = 8 * t;
#pragma unroll
            for (int rt = 0; rt < kTile / 16; ++rt) {
                const int r0 = rt * 16 + g;
                const int r1 = r0 + 8;
                const uint4 v0 = *reinterpret_cast<const uint4*>(
                    sm.k[stage] + r0 * F::kRowElems + decode_k_chunk<F>(warp, r0) * 16);
                const uint4 v1 = *reinterpret_cast<const uint4*>(
                    sm.k[stage] + r1 * F::kRowElems + decode_k_chunk<F>(warp, r1) * 16);
                if constexpr (F::kFp4Group == 32) {
                    float acc[4] = {};
                    decode_mma_f16(acc, e2m1x2_to_f16x2_sm89(v0.x >> sh), e2m1x2_to_f16x2_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.y >> sh), e2m1x2_to_f16x2_sm89(v1.y >> sh), qf[0][0],
                                   qf[0][1]);
                    decode_mma_f16(acc, e2m1x2_to_f16x2_sm89(v0.z >> sh), e2m1x2_to_f16x2_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.w >> sh), e2m1x2_to_f16x2_sm89(v1.w >> sh), qf[1][0],
                                   qf[1][1]);
                    if (t < 2) {
                        const float s0 = e4m3_to_f32_scaled_sm89<0>(sm.ks[stage][r0 * F::kFp4Scales + warp]);
                        const float s1 = e4m3_to_f32_scaled_sm89<0>(sm.ks[stage][r1 * F::kFp4Scales + warp]);
                        if (t == 0) {
                            sm.scores[warp][0][r0] = acc[0] * s0;
                            sm.scores[warp][1][r0] = acc[1] * s0;
                            sm.scores[warp][0][r1] = acc[2] * s1;
                            sm.scores[warp][1][r1] = acc[3] * s1;
                        } else {
                            sm.scores[warp][2][r0] = acc[0] * s0;
                            sm.scores[warp][2][r1] = acc[2] * s1;
                        }
                    }
                } else {
                    float acc0[4] = {};
                    float acc1[4] = {};
                    decode_mma_f16(acc0, e2m1x2_to_f16x2_sm89(v0.x >> sh), e2m1x2_to_f16x2_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.y >> sh), e2m1x2_to_f16x2_sm89(v1.y >> sh), qf[0][0],
                                   qf[0][1]);
                    decode_mma_f16(acc1, e2m1x2_to_f16x2_sm89(v0.z >> sh), e2m1x2_to_f16x2_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.w >> sh), e2m1x2_to_f16x2_sm89(v1.w >> sh), qf[1][0],
                                   qf[1][1]);
                    if (t < 2) {
                        const uint8_t* sc0 = &sm.ks[stage][r0 * F::kFp4Scales + 2 * warp];
                        const uint8_t* sc1 = &sm.ks[stage][r1 * F::kFp4Scales + 2 * warp];
                        const float2 f0 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc0[0]) | (uint32_t(sc0[1]) << 8));
                        const float2 f1 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc1[0]) | (uint32_t(sc1[1]) << 8));
                        if (t == 0) {
                            sm.scores[warp][0][r0] = fmaf(acc0[0], f0.x, acc1[0] * f0.y);
                            sm.scores[warp][1][r0] = fmaf(acc0[1], f0.x, acc1[1] * f0.y);
                            sm.scores[warp][0][r1] = fmaf(acc0[2], f1.x, acc1[2] * f1.y);
                            sm.scores[warp][1][r1] = fmaf(acc0[3], f1.x, acc1[3] * f1.y);
                        } else {
                            sm.scores[warp][2][r0] = fmaf(acc0[0], f0.x, acc1[0] * f0.y);
                            sm.scores[warp][2][r1] = fmaf(acc0[2], f1.x, acc1[2] * f1.y);
                        }
                    }
                }
            }
#endif
        } else {
#pragma unroll
        for (int j = 0; j < kLaneKeys; ++j) {
            const int row = lane + 32 * j;
            const typename F::Elem* keys = sm.k[stage] + row * F::kRowElems;
            float acc[kGroup] = {};
            if constexpr (F::kFp4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(keys + (warp ^ (row % kChunks)) * 16);
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                if constexpr (F::kFp4Group == 32) {
                    // Chunk `warp` holds this warp's 32 dims, all sharing one E4M3 scale.
                    float dot[kGroup] = {};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
#pragma unroll
                            for (int h = 0; h < kGroup; ++h) {
                                dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                                dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                            }
                        }
                    }
                    const float s0 = e4m3_value(sm.ks[stage][row * F::kFp4Scales + warp]) * 0x1p56f;
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = dot[h] * s0;
                    }
                } else {
                    // Chunk `warp` holds this warp's 32 dims, with scales 2 warp and 2 warp + 1.
                    // Factor each 16-element group's E4M3 scale out of the inner dot product
                    // (6 scale muls per key instead of 32) and decode 8 values at a time.
                    const uint8_t* sc = &sm.ks[stage][row * F::kFp4Scales + 2 * warp];
                    float dot0[kGroup] = {};
                    float dot1[kGroup] = {};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        float (&dot)[kGroup] = w < 2 ? dot0 : dot1;
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
#pragma unroll
                            for (int h = 0; h < kGroup; ++h) {
                                dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                                dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                            }
                        }
                    }
                    const float2 sc2 = e4m3x2_to_float2(uint32_t(sc[0]) | (uint32_t(sc[1]) << 8));
                    const float s0 = sc2.x * 0x1p56f;
                    const float s1 = sc2.y * 0x1p56f;
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = fmaf(dot0[h], s0, dot1[h] * s1);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < (F::kFp4 ? 0 : kWarpDims / kElems); ++c) {
                const int chunk_index = warp * (kWarpDims / kElems) + c;
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(keys + (chunk_index ^ (row % kChunks)) * F::kChunkStride);
                float kv[kElems];
                if constexpr (!F::kFp4) {
                    F::unpack_chunk(raw, kv);
                }
#pragma unroll
                for (int i = 0; i < kElems; ++i) {
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = fmaf(qs[h][c * kElems + i], kv[i], acc[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                sm.scores[warp][h][row] = acc[h];
            }
        }
        }
        __syncthreads();

        // 2. Softmax weights of head `warp`.
        if (warp < kGroup) {
            float score[kLaneKeys];
            const bool plain_tile = window == 0 && first + unsigned(kTile) <= end && !tile_may_have_bias(first);
            if (plain_tile) {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    score[j] = (sm.scores[0][warp][row] + sm.scores[1][warp][row]) +
                               (sm.scores[2][warp][row] + sm.scores[3][warp][row]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    const unsigned slot = first + row;
                    const unsigned distance = window == 0 ? newest - slot : (newest + slots - slot) % slots;
                    score[j] = -INFINITY;
                    if (slot < end && (window == 0 || distance < window)) {
                        score[j] = (sm.scores[0][warp][row] + sm.scores[1][warp][row]) +
                                   (sm.scores[2][warp][row] + sm.scores[3][warp][row]);
                        if (distance < extent) {
                            if constexpr (kStep) {
                                float column[kRelDim];
                                if constexpr (kFp4Mma) {
                                    float r_loc[kRelDim];
#pragma unroll
                                    for (int k = 0; k < kRelDim; ++k) {
                                        r_loc[k] = sm.rel[warp][k];
                                        column[k] = __bfloat162float(step.table[size_t(k) * extent + distance]);
                                    }
                                    score[j] += conv_step::round_bf16(relative_bias_dot(r_loc, column));
                                } else {
#pragma unroll
                                    for (int k = 0; k < kRelDim; ++k) {
                                        column[k] = __uint_as_float(unsigned(columns[j][k]) << 16);
                                    }
                                    score[j] += conv_step::round_bf16(relative_bias_dot(rel, column));
                                }
                            } else {
                                score[j] += __bfloat162float(bias[head * extent + distance]);
                            }
                        }
                    }
                }
            }
            if constexpr (kStep && !kFp4Mma) {
                if (t + 1 < tiles && tile_may_have_bias(first + kTile)) {
                    load_columns(columns, step.table, extent, first + kTile, end, newest, slots, lane);
                }
            }
            float tile_max = score[0];
#pragma unroll
            for (int j = 1; j < kLaneKeys; ++j) {
                tile_max = fmaxf(tile_max, score[j]);
            }
            const float new_m = fmaxf(m, warp_max(tile_max));
            const float factor = fast_exp(m - new_m);
#pragma unroll
            for (int j = 0; j < kLaneKeys; ++j) {
                const float weight = fast_exp(score[j] - new_m);
                sum = j == 0 ? fmaf(sum, factor, weight) : sum + weight;
                reinterpret_cast<float*>(&sm.weights[lane + 32 * j])[warp] = weight;
            }
            m = new_m;
            if (lane == 0) {
                sm.factor[warp] = factor;
            }
        } else if (kStep && t == 0) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                gate[h] = mlx_sigmoid(__uint_as_float(unsigned(gate_raw[h]) << 16));
            }
        }
        __syncthreads();

        // 3. Weighted values of keys 8w..8w+7, dims 4l..4l+3.
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float factor = sm.factor[h];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[h][i] *= factor;
            }
        }
        const typename F::Elem* values = sm.v[stage];
#pragma unroll
        for (int r = warp * kWarpKeys; r < (warp + 1) * kWarpKeys; ++r) {
            float4 w = sm.weights[r];
            float v[4];
            if constexpr (F::kFp4) {
                constexpr int kGroupLanes = F::kFp4Group / 4;
#if SIPHON_SM89
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(values + r * kFp4HeadBytes + 2 * lane);
                const float sc = e4m3_to_f32_scaled_sm89<112>(sm.vs[stage][r * F::kFp4Scales + lane / kGroupLanes]);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
#else
                uint32_t hh[2];
                e2m1x4_to_f16x4(*reinterpret_cast<const uint16_t*>(values + r * kFp4HeadBytes + 2 * lane), hh);
                const float sc = e4m3_value(sm.vs[stage][r * F::kFp4Scales + lane / kGroupLanes]) * 0x1p112f;
                const float2 a = f16x2_to_f32x2_m112(hh[0]);
                const float2 b = f16x2_to_f32x2_m112(hh[1]);
#endif
                v[0] = a.x;
                v[1] = a.y;
                v[2] = b.x;
                v[3] = b.y;
                w.x *= sc;
                w.y *= sc;
                w.z *= sc;
            } else {
                F::unpack4(values + r * kHeadDim + lane * 4, v);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[0][i] = fmaf(w.x, v[i], o[0][i]);
                o[1][i] = fmaf(w.y, v[i], o[1][i]);
                o[2][i] = fmaf(w.z, v[i], o[2][i]);
            }
        }
    }

    // Sum the 4 warps' accumulators. When a single split covers the whole context (`used == 1`),
    // normalize and apply the output gate directly from shared memory, skipping global partials,
    // atomic counter synchronization, `__ldcg` readbacks, and the second reduction (0-ULP exact).
    __syncthreads();
    static_assert(sizeof(sm.k) >= kWarps * kGroup * kHeadDim * sizeof(float));
    auto* reduce = reinterpret_cast<float(*)[kGroup][kHeadDim]>(&sm.k[0][0]);
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            reduce[warp][h][lane * 4 + i] = o[h][i];
        }
    }
    if (used == 1) {
        if (warp < kGroup) {
            sum = warp_sum(sum);
            if (lane == 0) {
                sm.total[warp] = sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float* r = &reduce[0][h][threadIdx.x];
            const float value =
                (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
            const float total = sm.total[h];
            const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
            if constexpr (kStep) {
                out[(head0 + h) * kHeadDim + threadIdx.x] =
                    to_bf16_ftz(fmul(__bfloat162float(attn), gate[h]));
            } else {
                out[(head0 + h) * kHeadDim + threadIdx.x] = attn;
            }
        }
        return;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const float* r = &reduce[0][h][threadIdx.x];
        const float value = (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
        partial_out[(size_t(head0 + h) * kMaxSplits + split) * kHeadDim + threadIdx.x] = value;
    }
    if (warp < kGroup) {
        sum = warp_sum(sum);
        if (lane == 0) {
            partial_max[head * kMaxSplits + split] = m;
            partial_sum[head * kMaxSplits + split] = sum;
        }
    }

    // Count finished blocks; the last one of this KV head combines. The
    // barrier orders the block's partial stores before thread 0's release,
    // and its acquire before the other threads' loads after the second
    // barrier.
    __syncthreads();
    if (threadIdx.x == 0) {
        sm.last = atomic_add_acq_rel(&counters[kv_head], 1u) == unsigned(used - 1);
    }
    __syncthreads();
    if (!sm.last) {
        return;
    }

    // Up to kFastSplits splits, the partial outputs load together with the
    // maxes and sums: warp w takes splits w, w + 4, ... for dims 4l..4l+3.
    constexpr int kFastSplits = 16;
    float4 parts[kFastSplits / kWarps][kGroup];
    if (used <= kFastSplits) {
#pragma unroll
        for (int i = 0; i < kFastSplits / kWarps; ++i) {
            const int j = warp + kWarps * i;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                parts[i][h] = j < used ? __ldcg(reinterpret_cast<const float4*>(
                                             partial_out + (size_t(head0 + h) * kMaxSplits + j) * kHeadDim) +
                                         lane)
                                       : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }

    // Rescale factors of the used splits, per head, and the combined sums.
    auto* factors = reinterpret_cast<float(*)[kMaxSplits]>(sm.v[0]);
    if (warp < kGroup) {
        float maxs[2];
        float sums[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = lane + 32 * i;
            maxs[i] = j < used ? __ldcg(&partial_max[head * kMaxSplits + j]) : -FLT_MAX;
            sums[i] = j < used ? __ldcg(&partial_sum[head * kMaxSplits + j]) : 0.f;
        }
        const float m = warp_max(fmaxf(maxs[0], maxs[1]));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float factor = lane + 32 * i < used ? fast_exp(maxs[i] - m) : 0.f;
            factors[warp][lane + 32 * i] = factor;
            sum = fmaf(factor, sums[i], sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            sm.total[warp] = sum;
        }
    }
    __syncthreads();

    // Warp w sums splits w, w + 4, ... for dims 4l..4l+3 of each head.
    float c[kGroup][4] = {};
    const auto accumulate = [&](int h, int j, float4 p) {
        const float factor = factors[h][j];
        c[h][0] = fmaf(factor, p.x, c[h][0]);
        c[h][1] = fmaf(factor, p.y, c[h][1]);
        c[h][2] = fmaf(factor, p.z, c[h][2]);
        c[h][3] = fmaf(factor, p.w, c[h][3]);
    };
    if (used <= kFastSplits) {
#pragma unroll
        for (int i = 0; i < kFastSplits / kWarps; ++i) {
            const int j = warp + kWarps * i;
            if (j < used) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    accumulate(h, j, parts[i][h]);
                }
            }
        }
    } else {
        for (int j = warp; j < used; j += kWarps) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                accumulate(h, j, __ldcg(reinterpret_cast<const float4*>(
                                            partial_out + (size_t(head0 + h) * kMaxSplits + j) * kHeadDim) +
                                        lane));
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            reduce[warp][h][lane * 4 + i] = c[h][i];
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const float* r = &reduce[0][h][threadIdx.x];
        const float value = (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
        const float total = sm.total[h];
        const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
        if constexpr (kStep) {
            // attention_gate_bf16.
            out[(head0 + h) * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), gate[h]));
        } else {
            out[(head0 + h) * kHeadDim + threadIdx.x] = attn;
        }
    }
    if (threadIdx.x == 0) {
        counters[kv_head] = 0;
    }
}

// The fused decode step of one layer; see decode_step_bf16.
template <class F>
__device__ __forceinline__ void decode_step(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* k_static, const float* v_static, float* k_state, float* v_state, const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale,
    const __nv_bfloat16* table, const __nv_bfloat16* sinks, const __nv_bfloat16* gate, typename F::Elem* k_cache,
    typename F::Elem* v_cache, float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
    __nv_bfloat16* out, const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    const StepInputs<F> step{k_raw,   v_raw,   k_weight, v_weight, k_dynamic, v_dynamic, k_static,
                             v_static, k_state, v_state,  q_raw,    q_scale,   r_raw,     r_scale,
                             table,   gate,    k_cache,  v_cache,  log_scale, alpha,     n_floor,
                             qk_threshold, rel_threshold, eps};
    decode_attention<F, true>(nullptr, k_cache, v_cache, nullptr, sinks, partial_out, partial_max, partial_sum,
                              counters, out, position, slots, window, extent, scale, step);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
decode_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                      float* partial_sum, unsigned* counters, __nv_bfloat16* out, const unsigned* position_ptr,
                      unsigned slots, unsigned window, unsigned extent, float scale) {
    decode_attention<Bf16Format, false>(q, k_cache, v_cache, bias, sinks, partial_out, partial_max, partial_sum,
                                        counters, out, position_ptr, slots, window, extent, scale, {});
}

// `decode_attention_bf16` over E4M3 caches written by `kv_append_fp8`.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_attention_fp8(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                     const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                     float* partial_sum, unsigned* counters, __nv_bfloat16* out, const unsigned* position_ptr,
                     unsigned slots, unsigned window, unsigned extent, float scale) {
    decode_attention<Fp8Format, false>(q, k_cache, v_cache, bias, sinks, partial_out, partial_max, partial_sum,
                                       counters, out, position_ptr, slots, window, extent, scale, {});
}

// One layer's decode step from its projections to the input of the output
// projection, in one launch: attention_post_bf16, relative_bias_bf16,
// kv_append_bf16, decode_attention_bf16 and attention_gate_bf16 in sequence,
// with the same results bit for bit.
//
// None of them needs a grid-wide barrier: each attention block recomputes the
// post-processed query and relative state of its 3 heads (a few hundred
// values), computes the bias of its keys from the table, and the block whose
// split holds the newest slot computes KV head g's new key and value, updates
// the conv states of their channels, writes them to the cache and patches its
// shared copy of that tile. No other block reads the newest slot. The
// combining block applies the gate.
//
// Launched with PDL after the projections. Before pdl_wait a block reads only
// weights and the position, so the previous kernel must not write the
// position.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_step_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                 const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                 const float* k_static, const float* v_static, float* k_state, float* v_state,
                 const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                 const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                 const __nv_bfloat16* gate, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, float* partial_out,
                 float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                 const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                 float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Bf16Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                            v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                            partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                            log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with an E4M3 cache, appending as `kv_append_fp8`.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_step_fp8(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                const float* k_static, const float* v_static, float* k_state, float* v_state,
                const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp8Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                           v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                           partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                           log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with an NVFP4 cache, appending each group as kv_append_rows_fp4.
extern "C" __global__ void __launch_bounds__(kThreads, 2)
decode_step_fp4(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                const float* k_static, const float* v_static, float* k_state, float* v_state,
                const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp4Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                           v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                           partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                           log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with a group-32 NVFP4 cache (`KvFormat::Nvfp4G32`, 544 B/slot).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
decode_step_fp4_g32(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                    const float* k_static, const float* v_static, float* k_state, float* v_state,
                    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                    const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                    const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                    float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                    const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp4G32Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                              v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                              partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                              log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

namespace {

// All-8-KV-heads contiguous streaming decode step for long global NVFP4 / NVFP4-G32 caches.
//
// In an NVFP4 (576 B/slot) or NVFP4-G32 (544 B/slot) cache, all 8 KV heads' scales share
// one or two 32-byte DRAM sectors per slot. Streaming one KV head per CTA forces scattered
// 4B/8B `cp.async.ca` scale loads and relies on cross-SM L2 sharing across heads, which
// degrades at 512K-1M context. By placing all 8 KV heads in one 8-warp (256-thread) CTA
// (warp w owns KV head w and its 3 query heads), each tile of `kWideTile = 16` slots is a
// single contiguous linear stream of `16 * kFp4RowBytes` bytes (`9,216 B` or `8,704 B` per
// K/V buffer), loaded exclusively with 16-byte `cp.async.cg.L2::evict_first`:
//   - 100% DRAM sector efficiency (zero scale amplification, zero L1 thrashing)
//   - Zero cross-CTA L2 scale dependency (immune to SM skew at 1M context)
//   - Q.K, softmax, and P.V run entirely warp-locally with 1 `__syncthreads()` per tile
//   - `qs` takes 48 regs/thread -> 2 CTAs/SM (16 warps/SM), 340 CTAs = exact 2.0/SM wave
template <class F>
struct alignas(16) DecodeWideShared {
    static constexpr int kRowBytes = F::kFp4RowBytes;
    static constexpr int kTileBytes = kWideTile * kRowBytes;
    alignas(16) uint8_t k[kWideStages][kTileBytes];
    alignas(16) uint8_t v[kWideStages][kTileBytes];
    alignas(16) float q_tmp[kWideWarps][kHeadDim];
    alignas(16) float rel[kHeads][kRelDim];
    alignas(16) uint8_t new_k[kRowBytes];
    alignas(16) uint8_t new_v[kRowBytes];
};

template <class F>
__device__ __forceinline__ void load_tile_wide(uint8_t* dst_k, uint8_t* dst_v, const uint8_t* k_cache,
                                               const uint8_t* v_cache, unsigned first, unsigned end,
                                               bool evict_first) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kRowChunks = kRowBytes / 16;
    constexpr int kTotalChunks = kWideTile * kRowChunks;
    const uint64_t policy = evict_first ? l2_evict_first() : 0ull;
    const size_t base = size_t(first) * kRowBytes;
    const unsigned live_rows = first < end ? min(end - first, unsigned(kWideTile)) : 0u;
    if (live_rows == unsigned(kWideTile)) {
#if SIPHON_SM89
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, true, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, true);
            }
        }
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_v + c * 16, v_cache + off, true, policy);
            } else {
                copy_async16(dst_v + c * 16, v_cache + off, true);
            }
        }
#else
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, true, policy);
                copy_async16_evict(dst_v + c * 16, v_cache + off, true, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, true);
                copy_async16(dst_v + c * 16, v_cache + off, true);
            }
        }
#endif
    } else {
        const int valid_chunks = int(live_rows) * kRowChunks;
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const bool valid = c < valid_chunks;
            const size_t off = valid ? base + size_t(c) * 16 : 0;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, valid, policy);
                copy_async16_evict(dst_v + c * 16, v_cache + off, valid, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, valid);
                copy_async16(dst_v + c * 16, v_cache + off, valid);
            }
        }
    }
    copy_async_commit();
}

template <class F>
__device__ __forceinline__ void patch_tile_wide(DecodeWideShared<F>& sm, int stage, int row) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kRowChunks = kRowBytes / 16;
    if (threadIdx.x < kRowChunks) {
        const int off = threadIdx.x * 16;
        *reinterpret_cast<uint4*>(sm.k[stage] + row * kRowBytes + off) =
            *reinterpret_cast<const uint4*>(sm.new_k + off);
        *reinterpret_cast<uint4*>(sm.v[stage] + row * kRowBytes + off) =
            *reinterpret_cast<const uint4*>(sm.new_v + off);
    }
}

template <class F>
__device__ __forceinline__ void decode_step_wide(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* k_static, const float* v_static, float* k_state, float* v_state, const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale,
    const __nv_bfloat16* table, const __nv_bfloat16* sinks, const __nv_bfloat16* gate, uint8_t* k_cache,
    uint8_t* v_cache, float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
    __nv_bfloat16* out, const unsigned* position_ptr, unsigned slots, unsigned window, unsigned extent,
    int log_scale, float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kGroupLanes = F::kFp4Group / 4;
    extern __shared__ __align__(16) char wide_smem[];
    auto& sm = *reinterpret_cast<DecodeWideShared<F>*>(wide_smem);

    const int split = blockIdx.y;
    const int splits = gridDim.y;

    // Exit unused splits immediately before weight loads or pdl_wait (saves overhead at short
    // contexts where `used << splits`). `*position_ptr` is written before the pass.
    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned total_tiles = (n + kWideTile - 1) / kWideTile;
    const int used = int(min(total_tiles, unsigned(splits)));
    if (split >= used) {
        return;
    }
    // Cyclic (striped) tile assignment: split `s` takes tiles `s, s + used, s + 2*used, ...`.
    // Spreads the 64 biased tiles (`distance < 1024`) across 64 distinct SMs (at most 1 biased
    // tile per SM instead of 64 on the last SM) and sweeps all SMs together through DRAM/VMM
    // pages for minimal TLB pressure.
    const int tiles = int((total_tiles - 1u - unsigned(split)) / unsigned(used) + 1u);

    const int warp = threadIdx.x / 32;  // KV head 0..7
    const int lane = threadIdx.x % 32;
    const int head0 = warp * kGroup;
    const int c0 = warp * kHeadDim + lane * 4;
    const bool dynamic = k_dynamic != nullptr;

    // Preload weights before pdl_wait.
    uint2 q_scale_raw[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        q_scale_raw[h] = *reinterpret_cast<const uint2*>(q_scale + (head0 + h) * kHeadDim + lane * 4);
    }
    uint2 r_scale_raw[kRelDim / 4];
    if (lane < kGroup) {
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_scale_raw[i] = *reinterpret_cast<const uint2*>(r_scale + (head0 + lane) * kRelDim + 4 * i);
        }
    }

    const unsigned newest = position % slots;
    if (n <= 4096u) {
        pdl_trigger();
    }
    pdl_wait();

    const unsigned newest_tile = newest / kWideTile;
    const bool appends = newest < n && int(newest_tile % unsigned(used)) == split;
    const bool evict_first = window == 0;
    const unsigned stride_slots = unsigned(used) * kWideTile;

    // Issue the first 32-key tile copy immediately (35-37 KB in flight per SM) while
    // computing q, rel, and (if appending) k/v.
    const unsigned first0 = unsigned(split) * kWideTile;
    load_tile_wide<F>(sm.k[0], sm.v[0], k_cache, v_cache, first0, n, evict_first);

    const float tau = log_scale ? log_scale_tau(position, alpha, n_floor) : 1.f;
    const auto scaled = [&](float x) { return log_scale ? conv_step::round_bf16(__fmul_rn(x, tau)) : x; };

#if SIPHON_SM89
    // Each warp computes its 3 query heads into `sm.q_tmp[warp]` and packs them as F16x2
    // fragments `qf[8][2]` (16 regs/thread vs 48 for F32 `qs`) for Ada's F16 Tensor Core
    // `decode_mma_f16` (`m16n8k16` -> F32).
    const int g_mma = lane >> 2;
    const int t_mma = lane & 3;
    uint32_t qf[kHeadDim / 16][2] = {};
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const uint2 q_raw_h = *reinterpret_cast<const uint2*>(q_raw + (head0 + h) * kHeadDim + lane * 4);
        float s[4];
        float sc[4];
        unpack_bf16x4(q_raw_h, s);
        unpack_bf16x4(q_scale_raw[h], sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm.q_tmp[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
        __syncwarp();
        if (g_mma == h) {
#pragma unroll
            for (int ks = 0; ks < kHeadDim / 16; ++ks) {
                const int d0 = ks * 16 + 2 * t_mma;
                const __half2 h0 = __floats2half2_rn(sm.q_tmp[warp][d0], sm.q_tmp[warp][d0 + 1]);
                const __half2 h1 = __floats2half2_rn(sm.q_tmp[warp][d0 + 8], sm.q_tmp[warp][d0 + 9]);
                qf[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                qf[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        __syncwarp();
    }
#else
    // Each warp computes its 3 query heads and distributes dims 16*g..16*g+15 (g = lane & 7)
    // into `qs[3][16]`, pre-scaled by 2^+56 for zero-F2F bit-shift E2M1 decoding.
    const int g = lane & 7;
    const int kl = lane >> 3;
    float qs[kGroup][16];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const uint2 q_raw_h = *reinterpret_cast<const uint2*>(q_raw + (head0 + h) * kHeadDim + lane * 4);
        float s[4];
        float sc[4];
        unpack_bf16x4(q_raw_h, s);
        unpack_bf16x4(q_scale_raw[h], sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm.q_tmp[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor))) * 0x1p56f;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[h][i] = sm.q_tmp[warp][16 * g + i];
        }
        __syncwarp();
    }
#endif

    // Relative state of the 3 heads of this warp (lanes 0..2).
    if (lane < kGroup) {
        float s[kRelDim];
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            float part[4];
            float sc[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(r_raw + (head0 + lane) * kRelDim + 4 * i), part);
            unpack_bf16x4(r_scale_raw[i], sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[4 * i + j] = __fmul_rn(part[j], sc[j]);
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) {
            acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
        }
        const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) {
            sm.rel[head0 + lane][i] = scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
    }

    // Appending split: all 8 warps compute their own KV head's conv, norm, NVFP4 quant, and
    // cache append in parallel, and stage the contiguous row in sm.new_k / sm.new_v.
    if (appends) {
        float win[2][4][conv_step::kKernel];
        float y[2][4];
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float x[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>((kv == 0 ? k_raw : v_raw) + c0), x);
            float4 st[conv_step::kKernel - 1];
#pragma unroll
            for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                st[k] = *reinterpret_cast<const float4*>((kv == 0 ? k_state : v_state) + k * kKvRow + c0);
            }
            float taps[16];
            float lag_taps[conv_step::kKernel];
            float4 statics[conv_step::kKernel];
            if (dynamic) {
                unpack_bf16x4(
                    *reinterpret_cast<const uint2*>((kv == 0 ? k_dynamic : v_dynamic) + warp * conv_step::kKernel),
                    lag_taps);
                const float* weights = kv == 0 ? k_static : v_static;
#pragma unroll
                for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                    statics[lag] = *reinterpret_cast<const float4*>(weights + lag * kKvRow + c0);
                }
            } else {
                const __nv_bfloat16* weights = kv == 0 ? k_weight : v_weight;
                float half[8];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(weights + c0 * conv_step::kKernel + 8 * i), half);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        taps[8 * i + j] = half[j];
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto element = [i](float4 v) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    win[kv][i][k] = element(st[k]);
                }
                win[kv][i][conv_step::kKernel - 1] = x[i];
                if (dynamic) {
                    float lag_statics[conv_step::kKernel];
#pragma unroll
                    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                        lag_statics[lag] = element(statics[lag]);
                    }
                    y[kv][i] = dynamic_conv_taps(win[kv][i], lag_statics, lag_taps);
                } else {
                    const float channel_taps[conv_step::kKernel] = {taps[4 * i], taps[4 * i + 1], taps[4 * i + 2],
                                                                    taps[4 * i + 3]};
                    y[kv][i] = short_conv_taps(win[kv][i], channel_taps);
                }
            }
        }
        const float factor = l2_clip_factor(l2_sum_128(y[0]), qk_threshold);
        const float norm = inv_rms_f32(warp_sum_metal(fma_sum_squares(y[1])), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[0][i] = conv_step::round_bf16(__fmul_rn(y[0][i], factor));
            y[1][i] = conv_step::round_bf16(y[1][i] * norm);
        }
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float amax = fmaxf(fmaxf(fabsf(y[kv][0]), fabsf(y[kv][1])), fmaxf(fabsf(y[kv][2]), fabsf(y[kv][3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if constexpr (F::kFp4Group == 32) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            }
            const uint8_t s8 = fp4_scale_of(amax);
            const float sc = e4m3_value(s8);
            float x[8] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = sc == 0.f ? 0.f : __fdiv_rn(y[kv][i], sc);
            }
            const auto code = uint16_t(pack_e2m1x8(x) & 0xffffu);
            uint8_t* cache = kv == 0 ? k_cache : v_cache;
            uint8_t* sm_row = kv == 0 ? sm.new_k : sm.new_v;
            *reinterpret_cast<uint16_t*>(cache + fp4_data_f<F>(newest, warp) + 2 * lane) = code;
            *reinterpret_cast<uint16_t*>(sm_row + warp * kFp4HeadBytes + 2 * lane) = code;
            if (lane % kGroupLanes == 0) {
                cache[fp4_scales_f<F>(newest, warp) + lane / kGroupLanes] = s8;
                sm_row[kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes] = s8;
            }
        }
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
            for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                *reinterpret_cast<float4*>((kv == 0 ? k_state : v_state) + k * kKvRow + c0) =
                    make_float4(win[kv][0][k + 1], win[kv][1][k + 1], win[kv][2][k + 1], win[kv][3][k + 1]);
            }
        }
    }
    __syncthreads();

    float m[kGroup];
    float sum[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        if (split == 0) {
            m[h] = __bfloat162float(sinks[head0 + h]);
            sum[h] = lane == 0 ? 1.f : 0.f;
        } else {
            m[h] = -FLT_MAX;
            sum[h] = 0.f;
        }
    }
    float o[kGroup][4] = {};

    const auto tile_may_have_bias = [&](unsigned tile_first) {
        return window != 0 || newest < extent || tile_first + unsigned(kWideTile) > newest - extent;
    };
#if SIPHON_SM89
    const int my_key = lane;
#else
    const int my_key = 4 * g + kl;
#endif

    for (int t = 0; t < tiles; ++t) {
        const int stage = t & 1;
        const unsigned first = first0 + unsigned(t) * stride_slots;
        copy_async_wait_all();
        if (appends && first <= newest && newest - first < unsigned(kWideTile)) {
            __syncthreads();
            patch_tile_wide<F>(sm, stage, int(newest - first));
        }
        __syncthreads();
        if (t + 1 < tiles) {
            load_tile_wide<F>(sm.k[1 - stage], sm.v[1 - stage], k_cache, v_cache, first + stride_slots, n,
                              evict_first);
        }

        // 1. Warp-local Q.K over kWideTile = 32 keys (-> 1 key/lane in `key_score`).
        float key_score[kGroup];
        const uint8_t* k_tile = sm.k[stage];
#if SIPHON_SM89
        const int sh = 8 * t_mma;
        float tot[2][4] = {};
#pragma unroll
        for (int rt = 0; rt < kWideTile / 16; ++rt) {
            const int r0 = rt * 16 + g_mma;
            const int r1 = r0 + 8;
            const uint8_t* row0 = k_tile + r0 * kRowBytes;
            const uint8_t* row1 = k_tile + r1 * kRowBytes;
#pragma unroll
            for (int sg = 0; sg < kHeadDim / 32; ++sg) {
                const uint4 v0 = *reinterpret_cast<const uint4*>(row0 + warp * kFp4HeadBytes + sg * 16);
                const uint4 v1 = *reinterpret_cast<const uint4*>(row1 + warp * kFp4HeadBytes + sg * 16);
                if constexpr (F::kFp4Group == 32) {
                    float acc[4] = {};
                    decode_mma_f16(acc, e2m1x2_to_f16x2_fast_sm89(v0.x >> sh), e2m1x2_to_f16x2_fast_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.y >> sh), e2m1x2_to_f16x2_fast_sm89(v1.y >> sh),
                                   qf[2 * sg][0], qf[2 * sg][1]);
                    decode_mma_f16(acc, e2m1x2_to_f16x2_fast_sm89(v0.z >> sh), e2m1x2_to_f16x2_fast_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.w >> sh), e2m1x2_to_f16x2_fast_sm89(v1.w >> sh),
                                   qf[2 * sg + 1][0], qf[2 * sg + 1][1]);
                    if (t_mma < 2) {
                        const uint32_t s_pair =
                            uint32_t(row0[kFp4Data + warp * F::kFp4Scales + sg]) |
                            (uint32_t(row1[kFp4Data + warp * F::kFp4Scales + sg]) << 8);
                        const float2 sf = e4m3x2_to_f32x2_scaled_sm89<0>(s_pair);
                        tot[rt][0] = fmaf(acc[0], sf.x, tot[rt][0]);
                        tot[rt][1] = fmaf(acc[1], sf.x, tot[rt][1]);
                        tot[rt][2] = fmaf(acc[2], sf.y, tot[rt][2]);
                        tot[rt][3] = fmaf(acc[3], sf.y, tot[rt][3]);
                    }
                } else {
                    float acc0[4] = {};
                    float acc1[4] = {};
                    decode_mma_f16(acc0, e2m1x2_to_f16x2_fast_sm89(v0.x >> sh), e2m1x2_to_f16x2_fast_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.y >> sh), e2m1x2_to_f16x2_fast_sm89(v1.y >> sh),
                                   qf[2 * sg][0], qf[2 * sg][1]);
                    decode_mma_f16(acc1, e2m1x2_to_f16x2_fast_sm89(v0.z >> sh), e2m1x2_to_f16x2_fast_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.w >> sh), e2m1x2_to_f16x2_fast_sm89(v1.w >> sh),
                                   qf[2 * sg + 1][0], qf[2 * sg + 1][1]);
                    if (t_mma < 2) {
                        const uint8_t* sc0 = row0 + kFp4Data + warp * F::kFp4Scales + 2 * sg;
                        const uint8_t* sc1 = row1 + kFp4Data + warp * F::kFp4Scales + 2 * sg;
                        const float2 f0 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc0[0]) | (uint32_t(sc0[1]) << 8));
                        const float2 f1 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc1[0]) | (uint32_t(sc1[1]) << 8));
                        tot[rt][0] = fmaf(acc0[0], f0.x, fmaf(acc1[0], f0.y, tot[rt][0]));
                        tot[rt][1] = fmaf(acc0[1], f0.x, fmaf(acc1[1], f0.y, tot[rt][1]));
                        tot[rt][2] = fmaf(acc0[2], f1.x, fmaf(acc1[2], f1.y, tot[rt][2]));
                        tot[rt][3] = fmaf(acc0[3], f1.x, fmaf(acc1[3], f1.y, tot[rt][3]));
                    }
                }
            }
        }
        {
            const int src01 = (lane & 7) << 2;
            const int src2 = src01 | 1;
            const bool hi8 = (lane & 8) != 0;
            const bool hi16 = lane >= 16;
            const float h0_00 = __shfl_sync(0xffffffffu, tot[0][0], src01);
            const float h0_01 = __shfl_sync(0xffffffffu, tot[0][2], src01);
            const float h0_10 = __shfl_sync(0xffffffffu, tot[1][0], src01);
            const float h0_11 = __shfl_sync(0xffffffffu, tot[1][2], src01);
            key_score[0] = hi16 ? (hi8 ? h0_11 : h0_10) : (hi8 ? h0_01 : h0_00);
            const float h1_00 = __shfl_sync(0xffffffffu, tot[0][1], src01);
            const float h1_01 = __shfl_sync(0xffffffffu, tot[0][3], src01);
            const float h1_10 = __shfl_sync(0xffffffffu, tot[1][1], src01);
            const float h1_11 = __shfl_sync(0xffffffffu, tot[1][3], src01);
            key_score[1] = hi16 ? (hi8 ? h1_11 : h1_10) : (hi8 ? h1_01 : h1_00);
            const float h2_00 = __shfl_sync(0xffffffffu, tot[0][0], src2);
            const float h2_01 = __shfl_sync(0xffffffffu, tot[0][2], src2);
            const float h2_10 = __shfl_sync(0xffffffffu, tot[1][0], src2);
            const float h2_11 = __shfl_sync(0xffffffffu, tot[1][2], src2);
            key_score[2] = hi16 ? (hi8 ? h2_11 : h2_10) : (hi8 ? h2_01 : h2_00);
        }
#else
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            key_score[h] = -INFINITY;
        }
#pragma unroll
        for (int it = 0; it < kWideTile / 4; ++it) {
            const int r = 4 * it + kl;
            const uint8_t* row_ptr = k_tile + r * kRowBytes;
            const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + warp * kFp4HeadBytes + g * 8);
            float dot[kGroup] = {};
            uint32_t hh[4];
            e2m1x8_to_f16x8(raw.x, hh);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = f16x2_to_f32x2_m112(hh[i]);
                const int d0 = 2 * i;
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                    dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                }
            }
            e2m1x8_to_f16x8(raw.y, hh);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = f16x2_to_f32x2_m112(hh[i]);
                const int d0 = 8 + 2 * i;
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                    dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                }
            }
            const int s_idx = F::kFp4Group == 32 ? (g >> 1) : g;
            const float s0 = e4m3_value(row_ptr[kFp4Data + warp * F::kFp4Scales + s_idx]) * 0x1p56f;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                float v = dot[h] * s0;
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (g == it) {
                    key_score[h] = v;
                }
            }
        }
#endif

        // 2. Boundary mask + relative bias (at most 1 biased tile per SM via cyclic striping).
        const bool plain_tile = window == 0 && first + unsigned(kWideTile) <= n && !tile_may_have_bias(first);
        if (!plain_tile) {
            const unsigned slot = first + unsigned(my_key);
            const unsigned distance = window == 0 ? newest - slot : (newest + slots - slot) % slots;
            if (slot >= n || (window != 0 && distance >= window)) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    key_score[h] = -INFINITY;
                }
            } else if (distance < extent) {
                float column[kRelDim];
#pragma unroll
                for (int k = 0; k < kRelDim; ++k) {
                    column[k] = __bfloat162float(table[size_t(k) * extent + distance]);
                }
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    float rel_h[kRelDim];
#pragma unroll
                    for (int k = 0; k < kRelDim; ++k) {
                        rel_h[k] = sm.rel[head0 + h][k];
                    }
                    key_score[h] += conv_step::round_bf16(relative_bias_dot(rel_h, column));
                }
            }
        }

        float w_key[kGroup];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float new_m = fmaxf(m[h], warp_max(key_score[h]));
            const float factor = fast_exp(m[h] - new_m);
            const float wt = fast_exp(key_score[h] - new_m);
            sum[h] = fmaf(sum[h], factor, wt);
            m[h] = new_m;
            w_key[h] = wt;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[h][i] *= factor;
            }
        }

        // 3. Warp-local P.V over kWideTile = 32 keys (lane l owns dims 4l..4l+3).
        const uint8_t* v_tile = sm.v[stage];
#if SIPHON_SM89
#pragma unroll
        for (int r = 0; r < kWideTile; r += 2) {
            const uint8_t* rp0 = v_tile + r * kRowBytes;
            const uint8_t* rp1 = v_tile + (r + 1) * kRowBytes;
            const int s_off = kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes;
            const float2 sc2 = e4m3x2_to_f32x2_scaled_sm89<112>(uint32_t(rp0[s_off]) | (uint32_t(rp1[s_off]) << 8));
            {
                const float wx = __shfl_sync(0xffffffffu, w_key[0], r) * sc2.x;
                const float wy = __shfl_sync(0xffffffffu, w_key[1], r) * sc2.x;
                const float wz = __shfl_sync(0xffffffffu, w_key[2], r) * sc2.x;
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(rp0 + warp * kFp4HeadBytes + 2 * lane);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
                o[0][0] = fmaf(wx, a.x, o[0][0]);
                o[0][1] = fmaf(wx, a.y, o[0][1]);
                o[0][2] = fmaf(wx, b.x, o[0][2]);
                o[0][3] = fmaf(wx, b.y, o[0][3]);
                o[1][0] = fmaf(wy, a.x, o[1][0]);
                o[1][1] = fmaf(wy, a.y, o[1][1]);
                o[1][2] = fmaf(wy, b.x, o[1][2]);
                o[1][3] = fmaf(wy, b.y, o[1][3]);
                o[2][0] = fmaf(wz, a.x, o[2][0]);
                o[2][1] = fmaf(wz, a.y, o[2][1]);
                o[2][2] = fmaf(wz, b.x, o[2][2]);
                o[2][3] = fmaf(wz, b.y, o[2][3]);
            }
            {
                const float wx = __shfl_sync(0xffffffffu, w_key[0], r + 1) * sc2.y;
                const float wy = __shfl_sync(0xffffffffu, w_key[1], r + 1) * sc2.y;
                const float wz = __shfl_sync(0xffffffffu, w_key[2], r + 1) * sc2.y;
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(rp1 + warp * kFp4HeadBytes + 2 * lane);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
                o[0][0] = fmaf(wx, a.x, o[0][0]);
                o[0][1] = fmaf(wx, a.y, o[0][1]);
                o[0][2] = fmaf(wx, b.x, o[0][2]);
                o[0][3] = fmaf(wx, b.y, o[0][3]);
                o[1][0] = fmaf(wy, a.x, o[1][0]);
                o[1][1] = fmaf(wy, a.y, o[1][1]);
                o[1][2] = fmaf(wy, b.x, o[1][2]);
                o[1][3] = fmaf(wy, b.y, o[1][3]);
                o[2][0] = fmaf(wz, a.x, o[2][0]);
                o[2][1] = fmaf(wz, a.y, o[2][1]);
                o[2][2] = fmaf(wz, b.x, o[2][2]);
                o[2][3] = fmaf(wz, b.y, o[2][3]);
            }
        }
#else
#pragma unroll
        for (int r = 0; r < kWideTile; ++r) {
            const int src_lane = (r & 3) * 8 + (r >> 2);
            float wx = __shfl_sync(0xffffffffu, w_key[0], src_lane);
            float wy = __shfl_sync(0xffffffffu, w_key[1], src_lane);
            float wz = __shfl_sync(0xffffffffu, w_key[2], src_lane);
            const uint8_t* row_ptr = v_tile + r * kRowBytes;
            uint32_t hh[2];
            e2m1x4_to_f16x4(*reinterpret_cast<const uint16_t*>(row_ptr + warp * kFp4HeadBytes + 2 * lane), hh);
            const float sc = e4m3_value(row_ptr[kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes]) * 0x1p112f;
            const float2 a = f16x2_to_f32x2_m112(hh[0]);
            const float2 b = f16x2_to_f32x2_m112(hh[1]);
            wx *= sc;
            wy *= sc;
            wz *= sc;
            o[0][0] = fmaf(wx, a.x, o[0][0]);
            o[0][1] = fmaf(wx, a.y, o[0][1]);
            o[0][2] = fmaf(wx, b.x, o[0][2]);
            o[0][3] = fmaf(wx, b.y, o[0][3]);
            o[1][0] = fmaf(wy, a.x, o[1][0]);
            o[1][1] = fmaf(wy, a.y, o[1][1]);
            o[1][2] = fmaf(wy, b.x, o[1][2]);
            o[1][3] = fmaf(wy, b.y, o[1][3]);
            o[2][0] = fmaf(wz, a.x, o[2][0]);
            o[2][1] = fmaf(wz, a.y, o[2][1]);
            o[2][2] = fmaf(wz, b.x, o[2][2]);
            o[2][3] = fmaf(wz, b.y, o[2][3]);
        }
#endif
    }

    if (n > 4096u) {
        pdl_trigger();
    }

    // Write this split's partials for all 24 query heads (3 per warp); `decode_combine_wide`
    // combines all 24 heads in parallel across 24 SMs immediately after via PDL.
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const int head = head0 + h;
        *reinterpret_cast<float4*>(partial_out + (size_t(head) * kMaxWideSplits + split) * kHeadDim + 4 * lane) =
            make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        const float total_sum = warp_sum(sum[h]);
        if (lane == 0) {
            partial_max[head * kMaxWideSplits + split] = m[h];
            partial_sum[head * kMaxWideSplits + split] = total_sum;
        }
    }
}

}  // namespace

// Parallel 24-block combine + output gate for `decode_step_fp4[_g32]_wide`.
// Block `head = blockIdx.x` (0..23) of 8 warps (256 threads) combines all `used` splits of
// query head `head` in parallel across 24 SMs (~3-4 us vs ~70 us on 1 SM), then applies the
// output gate and triggers PDL for the output projection.
extern "C" __global__ void __launch_bounds__(256)
decode_combine_wide(const float* partial_out, const float* partial_max, const float* partial_sum,
                    const __nv_bfloat16* gate, __nv_bfloat16* out, const unsigned* position_ptr, unsigned slots,
                    int splits) {
    constexpr int kCombineWarps = 8;
    __shared__ float factors[kMaxWideSplits];
    __shared__ float reduce[kCombineWarps][kHeadDim];
    __shared__ float sm_total;

    const int head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned total_tiles = (n + kWideTile - 1) / kWideTile;
    const int used = int(min(total_tiles, unsigned(splits)));

    pdl_trigger();
    pdl_wait();

    if (used == 1) {
        if (threadIdx.x < kHeadDim) {
            const float val = __ldcg(&partial_out[size_t(head) * kMaxWideSplits * kHeadDim + threadIdx.x]);
            const float total = __ldcg(&partial_sum[head * kMaxWideSplits]);
            const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? val : val / total);
            const float g = __uint_as_float(unsigned(__bfloat16_as_ushort(gate[head * kHeadDim + threadIdx.x])) << 16);
            out[head * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(g)));
        }
        return;
    }

    if (warp == 0) {
        constexpr int kSteps = kMaxWideSplits / 32;
        float mj_arr[kSteps];
        float sj_arr[kSteps];
        float mx = -FLT_MAX;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = lane + 32 * s;
            const bool valid = j < used;
            mj_arr[s] = valid ? __ldcg(&partial_max[head * kMaxWideSplits + j]) : -FLT_MAX;
            sj_arr[s] = valid ? __ldcg(&partial_sum[head * kMaxWideSplits + j]) : 0.f;
            mx = fmaxf(mx, mj_arr[s]);
        }
        mx = warp_max(mx);
        float total = 0.f;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = lane + 32 * s;
            if (j < used) {
                const float fj = fast_exp(mj_arr[s] - mx);
                factors[j] = fj;
                total = fmaf(fj, sj_arr[s], total);
            }
        }
        total = warp_sum(total);
        if (lane == 0) {
            sm_total = total;
        }
    }
    float g_sig = 0.f;
    if (threadIdx.x < kHeadDim) {
        const float g_val =
            __uint_as_float(unsigned(__bfloat16_as_ushort(gate[head * kHeadDim + threadIdx.x])) << 16);
        g_sig = mlx_sigmoid(g_val);
    }
    __syncthreads();

    float c[4] = {};
    const float4* p_base = reinterpret_cast<const float4*>(partial_out + size_t(head) * kMaxWideSplits * kHeadDim);
    for (int j = warp; j < used; j += kCombineWarps) {
        const float fj = factors[j];
        const float4 p = __ldcg(p_base + j * 32 + lane);
        c[0] = fmaf(fj, p.x, c[0]);
        c[1] = fmaf(fj, p.y, c[1]);
        c[2] = fmaf(fj, p.z, c[2]);
        c[3] = fmaf(fj, p.w, c[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        reduce[warp][4 * lane + i] = c[i];
    }
    __syncthreads();

    if (threadIdx.x < kHeadDim) {
        const float lo = (reduce[0][threadIdx.x] + reduce[1][threadIdx.x]) +
                         (reduce[2][threadIdx.x] + reduce[3][threadIdx.x]);
        const float hi = (reduce[4][threadIdx.x] + reduce[5][threadIdx.x]) +
                         (reduce[6][threadIdx.x] + reduce[7][threadIdx.x]);
        const float val = lo + hi;
        const float total = sm_total;
        const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? val : val / total);
        out[head * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), g_sig));
    }
}

extern "C" __global__ void __launch_bounds__(kWideThreads, 1)
decode_step_fp4_wide(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                     const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                     const float* k_static, const float* v_static, float* k_state, float* v_state,
                     const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                     const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                     const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                     float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                     const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                     float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step_wide<Fp4Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                                v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                                partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                                log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

extern "C" __global__ void __launch_bounds__(kWideThreads, 1)
decode_step_fp4_g32_wide(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                         const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic,
                         const __nv_bfloat16* v_dynamic, const float* k_static, const float* v_static,
                         float* k_state, float* v_state, const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale,
                         const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale, const __nv_bfloat16* table,
                         const __nv_bfloat16* sinks, const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache,
                         float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                         __nv_bfloat16* out, const unsigned* position, unsigned slots, unsigned window,
                         unsigned extent, int log_scale, float alpha, float n_floor, float qk_threshold,
                         float rel_threshold, float eps, float scale) {
    decode_step_wide<Fp4G32Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                                   v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                                   partial_out, partial_max, partial_sum, counters, out, position, slots, window,
                                   extent, log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

static_assert(sizeof(DecodeWideShared<Fp4Format>) == 80512);
static_assert(sizeof(DecodeWideShared<Fp4G32Format>) == 76352);

// Chunked prefill: attention of m consecutive query rows, at positions
// start..start+m-1, over a KV cache plus the chunk's own keys.
//
// Row i sees exactly what a decode step at position start + i sees after its
// append: keys at positions max(0, start + i - window + 1)..start + i (from 0
// for a global layer), with the same bias, sink and scale. Positions below
// `cache_end` come from the cache, at slot p mod slots. Positions from
// `cache_end` on come from the chunk's input rows k_in and v_in, row p - start.
// The launcher passes cache_end = start for a sliding cache, whose ring the
// chunk's append would overwrite, and appends after this kernel; it appends
// first and passes cache_end = start + m for a global cache, which never wraps.
// A chunk may be longer than the window: its late rows then read only input
// rows.
//
// Tensor cores do both products with mma.sync.m16n8k16 and F32 accumulators:
// S = Q K^T in BF16 and O += P V in F16, and the softmax runs online in F32
// (exp2 domain). The 3 query heads of KV head g share its keys, so they form
// the M dimension together: M row 3i + h is query row i, head 3g + h. A block
// of 8 warps takes 128 M rows, 16 per warp, and walks their key range in tiles
// of 64 keys, copying tile t + 1 while it computes tile t. Each warp copies the
// bias of its own rows for the next tile once it has read the current one.
// Tiles that every row sees in full skip the mask, and tiles beyond the bias
// extent skip the bias. E4M3 tiles are copied to a staging buffer and decoded
// with the hardware converter in shared memory, keys to BF16 and values to
// F16; decoding is exact. The block needs 84 KB of shared memory and up to 255
// registers per thread, so one block runs per SM.
//
// Differences from decode attention, all inside F32 rounding except the
// second: the scale multiplies the F32 dot product instead of q, and P is
// rounded to F16 for the P V product (relative error at most 2^-11 per weight
// down to 2^-29 of the largest weight, an eighth of BF16's 2^-8, at the same
// tensor-core rate). V converts to F16 exactly from magnitude 2^-14 up, and
// within 2^-25 below. The softmax denominator sums the F32 weights.
//
// Schedule: one block per SM, persistent. A unit is (block of 128 M rows, KV
// head), and its work items are its key tiles. The items of all units, in
// order, are cut into min(gridDim.x, items) contiguous ranges of equal length
// (within one tile), one per block, so every SM computes the same number of
// tiles. A block walks its range one segment (the part of one unit inside the
// range) at a time. A segment that covers its whole unit writes `out`
// directly. Otherwise it writes its unnormalized output, max and sum (log2
// domain) to a partial slot, and the last segment of the unit to finish,
// counted in counters, reads back all of the unit's partials, its own
// included, combines them in block order and writes `out`. Nothing
// waits for another block, so the schedule cannot deadlock when fewer blocks
// fit. Block b holds items begin(b)..begin(b + 1) - 1, and item x lies in block
// max{b : begin(b) <= x}. Only the first and last segment of a block can be
// partial; they use slots 2b and 2b + 1.
//
// `prefill_attention_fp8_mma` (opt-in) runs both products of an E4M3 cache on
// the block-scaled FP8 MMA (`kind::mxf8f6f4`, m16n8k32, F32 accumulators):
// - S = Q K^T: the queries are quantized per row and 32 dims to MXFP8 (E4M3
//   values, a UE8M0 scale, the block's amax / 448 rounded up to a power of
//   two) when a segment loads them; the scales go into the MMA. The keys are
//   the cache's E4M3 bytes, read with ldmatrix from the staged tile.
// - O += P V: the softmax weights carry a factor of 2^8 instead of 2^15, so
//   that the largest is 256, and round to E4M3. The values are the cache's
//   bytes, transposed in shared memory to [dim][key] for the B operand into two
//   ping-pong stages so warp skewing overlaps tensor-core products with SFU
//   softmax. Within each block of 32 keys, MMA k position 4t + j (and 16 + 4t +
//   j) holds key 8 (j / 2) + 2t + j % 2 (and 16 more), the keys a lane holds in
//   the S fragments, so the weights pack into A registers without shuffles; the
//   transpose stores the values in the same order.
// The softmax and its denominator stay F32. Only the rounding of the queries
// and the weights to E4M3 differs from `prefill_attention_fp8`.
//
// `prefill_attention_fp4_mma` (opt-in) accelerates NVFP4 global caches on
// Blackwell (`sm_120a`):
// - S = Q K^T: runs directly on native NVFP4 tensor cores (`kind::mxf4nvf4`,
//   scale_vec::4X, m16n8k64, F32 accumulators) with ZERO key dequantization.
//   The keys stay in their cache layout (64 bytes of E2M1 + 8 UE4M3 scales per
//   row, swizzled for conflict-free ldmatrix). Queries are quantized once per
//   segment in registers to per-16 E2M1 + UE4M3 scales under a per-row F32
//   outer scale folded into the softmax score scale.
// - O += P V: decodes and transposes the staged NVFP4 values directly into
//   two ping-pong [128, 64] E4M3 tiles and multiplies with `mma_fp8` (m16n8k32)
//   using warp skewing, preserving full E4M3 precision for softmax weights P
//   while balancing tensor-core and SFU throughput.

namespace {

constexpr int kPrefillKeys = 64;
// Most blocks of M rows per KV head: 4096 rows of 3 heads in blocks of 128.
constexpr int kPrefillMaxBlocks = 96;
// 64 consecutive distances span at most 9 aligned chunks of 8 bias values.
constexpr int kBiasChunks = kPrefillKeys / 8 + 1;
constexpr int kBiasStride = kBiasChunks * 8;
constexpr float kLog2e = 1.4426950408889634f;
// The softmax weights and sums carry a factor of 2^15, which cancels in O / l,
// so that F16 weights keep full precision down to 2^-29 of the largest one
// instead of 2^-14. The largest weight, 2^15, stays below F16's 65504.
constexpr float kPScaleLog2 = 15.f;
constexpr float kPScale = 32768.f;
// The FP8 MMA variant's factor: the largest weight, 256, stays below E4M3's
// 448, and weights down to 2^-14 of it keep E4M3's full precision.
constexpr float kPScaleLog2Fp8 = 8.f;
constexpr float kPScaleFp8 = 256.f;

// Byte offset of 16-byte unit `unit` of key `row` in a staged [64, 128] E4M3
// tile of the FP8 MMA variant: keys XOR their row, so that the 8 rows one
// ldmatrix reads fall in distinct banks; values XOR bits 1-2 and 4 of the row,
// for the transpose's reads.
__device__ __forceinline__ int k8_offset(int row, int unit) {
    return row * kHeadDim + ((unit ^ (row & 7)) << 4);
}

__device__ __forceinline__ int v8_offset(int row, int unit) {
    return row * kHeadDim + ((unit ^ ((row >> 1 & 3) | (row >> 2 & 4))) << 4);
}

// Byte offset of 16-byte unit `unit` (0..3) of key `row` (0..63) in a staged
// [64, 64] NVFP4 tile: XOR with (row >> 1) & 3 so that the 8 rows an ldmatrix
// reads fall in distinct banks (matches `q_offset` in expert_matmul.cu).
__device__ __forceinline__ int k4_offset(int row, int unit) {
    return row * kFp4HeadBytes + ((unit ^ ((row >> 1) & 3)) << 4);
}

// Byte offset of 16-byte unit `unit` (4 per row) of dim `row` in the
// transposed [128, 64] value tile.
__device__ __forceinline__ int vt_offset(int row, int unit) {
    return row * kPrefillKeys + ((unit ^ (row >> 1 & 3)) << 4);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
    return d;
}

__device__ __forceinline__ uint32_t f16x4_to_e4m3x4(uint32_t h0, uint32_t h1) {
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
}

// c += a b, block-scaled NVFP4 with F32 accumulators: lanes t = 0 and 1 of each
// quad pass the A scales (4 UE4M3 bytes, one per 16 values) of rows g and g + 8;
// lane `kThreadB` of each quad passes the B scales of column g.
template <int kThreadB>
__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                        uint32_t scale_a, uint32_t scale_b) {
#if SIPHON_SM89
    __trap();
#else
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        "e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, "
        "{%11, %12}, {%13}, {%14, %15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "h"(uint16_t(0)),
          "h"(uint16_t(0)), "r"(scale_b), "h"(uint16_t(0)), "h"(uint16_t(kThreadB)));
#endif
}

#if SIPHON_SM89
// Ada 660 TF/s FP8 MMA with F16 accumulator (2x throughput of F32-acc mma_fp8).
// d[0] holds (c[0], c[1]) as f16x2, d[1] holds (c[2], c[3]) as f16x2.
__device__ __forceinline__ void mma_fp8_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Fast Ada E2M1x8 * E4M3_scale -> E4M3x8 decode via a 1 KiB SMEM LUT (`uint2 lut[128]`
// indexed by unsigned E4M3 scale `s & 0x7fu`): 6 integer ops per 8 nibbles with zero
// software-emulated FP8 conversions, zero HMUL2, and zero branches.
__device__ __forceinline__ void e2m1x8_scale_to_e4m3x8_lut_sm89(uint32_t raw, uint2 entry,
                                                                uint32_t& e_lo, uint32_t& e_hi) {
    const uint32_t magnitude = raw & 0x77777777u;
    const uint32_t up = raw << 4;
    const uint32_t sign0 = prmt(up, raw, 0x5140u) & 0x80808080u;
    const uint32_t sign1 = prmt(up, raw, 0x7362u) & 0x80808080u;
    e_lo = prmt(entry.x, entry.y, magnitude) | sign0;
    e_hi = prmt(entry.x, entry.y, magnitude >> 16) | sign1;
}
#endif

// c += a b, FP8 E4M3 with F32 accumulators: on sm_120a, block-scaled MMA with A scales of
// rows g and g + 8 from byte 0 of lanes 4g and 4g + 1's `scale_a`, B scales 1; on sm_89,
// native Ada FP8 MMA (per-head-row Q scale folded into `row_score_scale`, unscaled K/V/P).
__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                        uint32_t scale_a) {
#if SIPHON_SM89
    (void)scale_a;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %11}, {%12}, {%11, %11};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "h"(uint16_t(0)),
          "r"(0x7f7f7f7fu));
#endif
}

// Element offset of 16-byte chunk `chunk` of row `row` in a [rows, 128] BF16
// tile. The XOR spreads the 8 rows an ldmatrix reads over distinct banks.
__device__ __forceinline__ int swizzle(int row, int chunk) {
    return row * kHeadDim + ((chunk ^ (row & 7)) << 3);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// c += a b for a 16x16 BF16 A fragment, a 16x8 BF16 B fragment and F32 c.
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3);
    return uint32_t(h.x) | uint32_t(h.y) << 16;
}

// The 16 E4M3 values in `raw` as two 16-byte chunks of F16.
__device__ __forceinline__ void e4m3x16_to_f16(uint4 raw, uint4& lo, uint4& hi) {
    lo = make_uint4(e4m3x2_to_f16x2(raw.x & 0xffffu), e4m3x2_to_f16x2(raw.x >> 16), e4m3x2_to_f16x2(raw.y & 0xffffu),
                    e4m3x2_to_f16x2(raw.y >> 16));
    hi = make_uint4(e4m3x2_to_f16x2(raw.z & 0xffffu), e4m3x2_to_f16x2(raw.z >> 16), e4m3x2_to_f16x2(raw.w & 0xffffu),
                    e4m3x2_to_f16x2(raw.w >> 16));
}

// The 16 E4M3 values in `raw` as two 16-byte chunks of BF16.
__device__ __forceinline__ void e4m3x16_to_bf16(uint4 raw, uint4& lo, uint4& hi) {
    lo = make_uint4(e4m3x2_to_bf16x2(raw.x & 0xffffu), e4m3x2_to_bf16x2(raw.x >> 16),
                    e4m3x2_to_bf16x2(raw.y & 0xffffu), e4m3x2_to_bf16x2(raw.y >> 16));
    hi = make_uint4(e4m3x2_to_bf16x2(raw.z & 0xffffu), e4m3x2_to_bf16x2(raw.z >> 16),
                    e4m3x2_to_bf16x2(raw.w & 0xffffu), e4m3x2_to_bf16x2(raw.w >> 16));
}

template <class F, int kWarps>
struct alignas(16) PrefillShared {
    static constexpr bool kFp8 = sizeof(typename F::Elem) == 1;
    static constexpr bool kMma8 = IsFp8Mma<F>::value;
    static constexpr bool kMma4 = IsFp4Mma<F>::value;
    static constexpr bool kMmaLow = kMma8 || kMma4;
    static constexpr int kRows = 16 * kWarps;
    // BF16 key and value tiles, [64, 128] swizzled: two stages; for Fp8Format /
    // Fp4Format one tile that each staged tile is decoded into; for Fp8MmaFormat
    // and Fp4MmaFormat, `k` holds two ping-pong stages of the transposed [128, 64]
    // E4M3 value tile so warp skewing overlaps tensor-core MMA with SFU softmax.
    static constexpr int kStages = (kFp8 && !kMmaLow) ? 1 : 2;
    static constexpr int kKTile = kMmaLow ? kPrefillKeys * kHeadDim / 2 : kPrefillKeys * kHeadDim;
#if SIPHON_SM89
    // On sm_89, Fp4MmaFormat decodes staged NVFP4 keys into swizzled [64, 128] E4M3 in `v[0]`
    // so both Q K^T and P V run on native Ada FP8 MMA (`m16n8k32`).
    static constexpr int kVTile = kMma4 ? kPrefillKeys * kHeadDim / 2 : (kMmaLow ? 16 : kPrefillKeys * kHeadDim);
#else
    static constexpr int kVTile = kMmaLow ? 16 : kPrefillKeys * kHeadDim;
#endif
    __nv_bfloat16 k[kStages][kKTile];
    __nv_bfloat16 v[kStages][kVTile];
    // Raw cache staging tiles: [64, 128] for E4M3, [64, 64+scales] for NVFP4 (stub
    // for BF16).
    static constexpr int kStaged =
        F::kFp4 ? kPrefillKeys * (kFp4HeadBytes + F::kFp4Scales) : (kFp8 ? kPrefillKeys * kHeadDim : 16);
    uint8_t k8[2][kStaged];
    uint8_t v8[2][kStaged];
    // Bias values of each M row for the tile's distances: 9 aligned chunks
    // starting at the chunk that holds the smallest distance. Each warp loads
    // and reads only its own 16 rows.
    __nv_bfloat16 bias[kRows * kBiasStride];
    // tiles[b]: work items of all KV heads of the blocks of M rows before b.
    unsigned tiles[kPrefillMaxBlocks + 1];
    bool last;
};

// The keys of one block of M rows: positions lo..hi-1, those below a_end in
// a_tiles tiles from the cache and those from b_lo on from the input rows.
struct PrefillRange {
    unsigned r_lo;
    unsigned r_hi;
    unsigned lo;
    unsigned hi;
    unsigned a_end;
    unsigned a_tiles;
    unsigned b_lo;
    unsigned tiles;
};

// One tile of keys: positions p0..min(p0 + 64, end) - 1, from the input rows
// or the cache. `full` means every M row of the block sees every key, `biased`
// that some row has a key closer than the bias extent, and `near` that every
// row's keys all are.
struct PrefillTile {
    unsigned p0;
    unsigned end;
    bool input;
    bool full;
    bool biased;
    bool near;
};

// A block's part of one unit: items begin.., tiles t_begin..t_end - 1 of the
// unit's range.tiles, which start at item unit_begin.
struct PrefillSegment {
    PrefillRange range;
    unsigned begin;
    unsigned unit_begin;
    unsigned t_begin;
    unsigned t_end;
    int block_m;
    int kv_head;
};

template <class F, int kWarps>
__device__ __forceinline__ void prefill_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                                                  const __nv_bfloat16* v_in, const typename F::Elem* k_cache,
                                                  const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                                  const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                                                  const unsigned* start_ptr, unsigned rows, unsigned slots,
                                                  unsigned window, unsigned extent, unsigned input_keys, float scale,
                                                  const __nv_bfloat16* rel_table_t = nullptr) {
    using Shared = PrefillShared<F, kWarps>;
    constexpr int kThreads = kWarps * 32;
    constexpr int kRows = Shared::kRows;
    constexpr bool kFp8 = Shared::kFp8;
    constexpr bool kMma8 = Shared::kMma8;
    constexpr bool kMma4 = Shared::kMma4;
    constexpr bool kMmaLow = Shared::kMmaLow;
    constexpr float kPLog2 = kMmaLow ? kPScaleLog2Fp8 : kPScaleLog2;
    constexpr float kP = kMmaLow ? kPScaleFp8 : kPScale;
    // Floats of one partial slot: [kWarps, 16 n-tiles, 32 lanes] float4 of
    // output fragments, then the max and the sum of each M row.
    constexpr int kSlot = kRows * (kHeadDim + 2);
    extern __shared__ __align__(16) unsigned char prefill_smem[];
    Shared& sm = *reinterpret_cast<Shared*>(prefill_smem);

    const unsigned start = *start_ptr;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const unsigned total_m = rows * kGroup;
    const int blocks_m = int((total_m + kRows - 1) / kRows);
    const unsigned cache_end = input_keys ? start : start + rows;

    auto range_of = [&](int block_m) {
        PrefillRange r;
        const unsigned m0 = block_m * kRows;
        r.r_lo = m0 / kGroup;
        r.r_hi = (min(m0 + kRows, total_m) - 1) / kGroup;
        r.hi = start + r.r_hi + 1;
        r.lo = window != 0 && start + r.r_lo + 1 > window ? start + r.r_lo + 1 - window : 0;
        r.a_end = min(r.hi, cache_end);
        r.a_tiles = r.a_end > r.lo ? (r.a_end - r.lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.b_lo = max(r.lo, cache_end);
        const unsigned b_tiles = r.hi > r.b_lo ? (r.hi - r.b_lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.tiles = r.a_tiles + b_tiles;
        return r;
    };

    constexpr bool kWaveLock = !SIPHON_SM89 && kMmaLow;

    // For `kWaveLock`, sm.tiles[b] holds prefix sum of range_of(0..b-1).tiles for a
    // single KV head; otherwise it holds prefix sum * kKvHeads (original Stream-K).
    // Lane l of warp 0 counts 4 blocks (4l..4l+3, covering up to 128 >= kPrefillMaxBlocks)
    // and the warp scans.
    if (warp == 0) {
        unsigned c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = 4 * lane + k;
            if (b < blocks_m) {
                c[k] = kWaveLock ? range_of(b).tiles : range_of(b).tiles * kKvHeads;
            }
        }
        const unsigned sum4 = c[0] + c[1] + c[2] + c[3];
        unsigned inclusive = sum4;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const unsigned v = __shfl_up_sync(0xffffffffu, inclusive, offset);
            inclusive += lane >= offset ? v : 0;
        }
        const unsigned exclusive = inclusive - sum4;
        const unsigned p[4] = {
            exclusive,
            exclusive + c[0],
            exclusive + c[0] + c[1],
            exclusive + c[0] + c[1] + c[2],
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = 4 * lane + k;
            if (b <= blocks_m) {
                sm.tiles[b] = p[k];
            }
        }
#if !SIPHON_SM89
        if constexpr (kMmaLow) {
            if (lane == 0) {
                uint64_t* vt_bars = reinterpret_cast<uint64_t*>(sm.v[0]);
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(&vt_bars[0]))), "r"(kThreads)
                             : "memory");
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(&vt_bars[1]))), "r"(kThreads)
                             : "memory");
            }
        }
        if constexpr (kWaveLock) {
            __syncwarp();
            if (lane == 0) {
                const unsigned one_head = sm.tiles[blocks_m];
                const unsigned total = one_head * kKvHeads;
                const unsigned grid = min(gridDim.x, total);
                const unsigned total_units = unsigned(blocks_m) * kKvHeads;
                const bool use_waves = (window == 0) && (start >= 8u * rows) && (total_units >= grid);
                const unsigned full_waves = use_waves ? (total_units / grid) : 0u;
                const unsigned full_units = full_waves * grid;
                const unsigned tail_offset =
                    use_waves ? (full_units / unsigned(blocks_m)) * one_head + sm.tiles[full_units % unsigned(blocks_m)]
                              : 0u;
                const unsigned sk_total = total - tail_offset;
                const unsigned sk_grid = min(grid, sk_total);
                unsigned* wm = reinterpret_cast<unsigned*>(sm.v[kWaveLock ? 1 : 0]);
                wm[0] = one_head;
                wm[1] = full_waves;
                wm[2] = tail_offset;
                wm[3] = sk_total;
                wm[4] = sk_grid;
                wm[5] = grid;
            }
        }
#endif
    }
    __syncthreads();

    // Every block that takes part gets at least one item, so each segment's
    // block holds a piece of its unit.
    // For `kWaveLock` at long context (global attention, start >= 8 * rows,
    // total_units >= grid), schedule complete waves of KV-head-major units in
    // lockstep so all `blocks_m` CTAs of each KV head march through `t = 0..T-1`
    // together (sharing KV cache lines in L2), then Stream-K the remaining tail
    // units across all SMs for zero tail imbalance. Metadata lives in `sm.v[1]`
    // so zero extra registers stay live across the inner tile loop.
    const unsigned* wm = kWaveLock ? reinterpret_cast<const unsigned*>(sm.v[kWaveLock ? 1 : 0]) : nullptr;
    const unsigned total = kWaveLock ? wm[3] : sm.tiles[blocks_m];
    const unsigned grid = kWaveLock ? wm[5] : min(gridDim.x, total);
    if (blockIdx.x >= grid) {
        return;
    }
    const unsigned sk_grid = kWaveLock ? wm[4] : grid;
    auto begin_of = [&](unsigned b) { return unsigned((unsigned long long)b * total / sk_grid); };
    auto block_of = [&](unsigned x) { return unsigned(((unsigned long long)(x + 1) * sk_grid - 1) / total); };
    const bool has_tail = !kWaveLock || (total > 0 && blockIdx.x < sk_grid);
    const unsigned my_begin = has_tail ? begin_of(blockIdx.x) : 0u;
    const unsigned my_end = has_tail ? begin_of(blockIdx.x + 1) : 0u;
    const float score_scale = scale * kLog2e;

    auto wave_seg = [&](unsigned w) {
        const unsigned g_sz = wm[5];
        const unsigned u = (w & 1u) ? (w * g_sz + (g_sz - 1u - blockIdx.x)) : (w * g_sz + blockIdx.x);
        PrefillSegment g;
        g.kv_head = int(u / unsigned(blocks_m));
        g.block_m = int(u % unsigned(blocks_m));
        g.range = range_of(g.block_m);
        g.unit_begin = 0;
        g.begin = 0;
        g.t_begin = 0;
        g.t_end = g.range.tiles;
        return g;
    };

    // The Stream-K segment that starts at item x in [0, total).
    int block_m = 0;
    auto segment_at = [&](unsigned x) {
        PrefillSegment g;
        if constexpr (kWaveLock) {
            if (wm[1] > 0u) {
                const unsigned one_head = wm[0];
                const unsigned tail_offset = wm[2];
                const unsigned gx = has_tail ? (tail_offset + x) : 0u;
                const int g_head = int(gx / one_head);
                const unsigned rem = gx - unsigned(g_head) * one_head;
                int lo = 0;
                int hi = blocks_m;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (sm.tiles[mid] <= rem) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                g.block_m = lo;
                g.kv_head = g_head;
                g.range = range_of(lo);
                g.unit_begin = unsigned(g_head) * one_head + sm.tiles[lo] - tail_offset;
                g.begin = x;
                g.t_begin = x - g.unit_begin;
                g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
                return g;
            }
            while (sm.tiles[block_m + 1] * kKvHeads <= x) {
                ++block_m;
            }
            g.block_m = block_m;
            g.range = range_of(block_m);
            const unsigned bm_start = sm.tiles[block_m] * kKvHeads;
            g.kv_head = int((x - bm_start) / g.range.tiles);
            g.unit_begin = bm_start + g.kv_head * g.range.tiles;
            g.begin = x;
            g.t_begin = x - g.unit_begin;
            g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
        } else {
            while (sm.tiles[block_m + 1] <= x) {
                ++block_m;
            }
            g.block_m = block_m;
            g.range = range_of(block_m);
            g.kv_head = int((x - sm.tiles[block_m]) / g.range.tiles);
            g.unit_begin = sm.tiles[block_m] + g.kv_head * g.range.tiles;
            g.begin = x;
            g.t_begin = x - g.unit_begin;
            g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
        }
        return g;
    };

    auto tile_at = [&](const PrefillSegment& g, unsigned t) {
        const PrefillRange& range = g.range;
        PrefillTile tile;
        tile.input = t >= range.a_tiles;
        tile.p0 = tile.input ? range.b_lo + (t - range.a_tiles) * kPrefillKeys : range.lo + t * kPrefillKeys;
        tile.end = tile.input ? range.hi : range.a_end;
        const unsigned last = tile.p0 + kPrefillKeys - 1;
        tile.full = last < tile.end && last <= start + range.r_lo &&
                    (window == 0 || start + range.r_hi - tile.p0 < window);
        tile.biased = int(start + range.r_lo) - int(last) < int(extent);
        tile.near = start + range.r_hi - tile.p0 < extent;
        return tile;
    };

    // Copies one BF16 [64, 128] tile of keys or values from `src` into `dst`,
    // swizzled, as thread `thread` of `threads`.
    auto copy_bf16 = [&](const PrefillSegment& g, const PrefillTile& tile, __nv_bfloat16* dst,
                         const __nv_bfloat16* src, int thread, int threads) {
        const unsigned first = tile.input ? tile.p0 - start : tile.p0 % slots;
        const unsigned wrap = tile.input ? 0xffffffffu : slots;
        constexpr int kChunks = kHeadDim / 8;
        const int chunk = thread % kChunks;
#pragma unroll 4
        for (int row = thread / kChunks; row < kPrefillKeys; row += threads / kChunks) {
            const bool valid = tile.p0 + row < tile.end;
            unsigned source = first + row;
            source = source >= wrap ? source - wrap : source;
            const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 8;
            copy_async16(&dst[swizzle(row, chunk)], src + offset, valid);
        }
    };

    // Starts copying a tile's keys and values into stage `stage`.
    auto load = [&](const PrefillSegment& g, const PrefillTile& tile, int stage) {
        // Source row of the tile's first key, and the ring size it wraps at.
        // A tile has fewer keys than the ring has slots, so it wraps at most
        // once.
        const unsigned first = tile.input ? tile.p0 - start : tile.p0 % slots;
        const unsigned wrap = tile.input ? 0xffffffffu : slots;
        if constexpr (F::kFp4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            if (tile.input) {
                // For sliding rings (`tile.input`), pack the chunk's new BF16 keys/values
                // into NVFP4 in shared memory so the ring is only updated after prefill
                // attention finishes reading wrapped slots.
                if constexpr (F::kFp4Group == 32) {
                    auto pack_group32 = [](const __nv_bfloat16* src, uint8_t& scale) {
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
                    };
#pragma unroll
                    for (int i = threadIdx.x; i < kPrefillKeys * F::kFp4Scales; i += kThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint4 kd = make_uint4(0, 0, 0, 0);
                        uint4 vd = make_uint4(0, 0, 0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 32;
                            kd = pack_group32(k_in + offset, ks);
                            vd = pack_group32(v_in + offset, vs);
                        }
                        const int dst_off =
                            kMma4 ? k4_offset(row, group) : row * kFp4HeadBytes + group * 16;
                        *reinterpret_cast<uint4*>(&sm.k8[stage][dst_off]) = kd;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][dst_off]) = vd;
                        sm.k8[stage][kScalesAt + row * F::kFp4Scales + group] = ks;
                        sm.v8[stage][kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                } else {
                    auto pack_group = [](const __nv_bfloat16* src, uint8_t& scale) {
                        float lo[8], hi[8], vals[16];
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src), lo);
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), hi);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] = lo[i];
                            vals[8 + i] = hi[i];
                        }
                        return fp4_group(vals, scale);
                    };
#pragma unroll
                    for (int i = threadIdx.x; i < kPrefillKeys * F::kFp4Scales; i += kThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint2 kd = make_uint2(0, 0);
                        uint2 vd = make_uint2(0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 16;
                            kd = pack_group(k_in + offset, ks);
                            vd = pack_group(v_in + offset, vs);
                        }
                        const int dst_off =
                            kMma4 ? k4_offset(row, group / 2) + (group % 2) * 8
                                  : row * kFp4HeadBytes + group * 8;
                        *reinterpret_cast<uint2*>(&sm.k8[stage][dst_off]) = kd;
                        *reinterpret_cast<uint2*>(&sm.v8[stage][dst_off]) = vd;
                        sm.k8[stage][kScalesAt + row * F::kFp4Scales + group] = ks;
                        sm.v8[stage][kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                }
            } else {
                // 4 chunks of 32 E2M1 values per row (swizzled for `kMma4`'s ldmatrix,
                // unswizzled for F16 decode), then the row's 4 or 8 scales after the tile's data.
                constexpr int kChunks = kFp4HeadBytes / 16;
                const int chunk = threadIdx.x % kChunks;
#pragma unroll
                for (int row = threadIdx.x / kChunks; row < kPrefillKeys; row += kThreads / kChunks) {
                    const bool valid = tile.p0 + row < tile.end;
                    unsigned source = first + row;
                    source = source >= wrap ? source - wrap : source;
                    const unsigned slot = valid ? source : 0;
                    const size_t offset = fp4_data_f<F>(slot, g.kv_head) + chunk * 16;
                    const int dst_off = kMma4 ? k4_offset(row, chunk) : row * kFp4HeadBytes + chunk * 16;
                    copy_async16(&sm.k8[stage][dst_off], k_cache + offset, valid);
                    copy_async16(&sm.v8[stage][dst_off], v_cache + offset, valid);
                    if (chunk == 0) {
                        const size_t scales = fp4_scales_f<F>(slot, g.kv_head);
                        copy_async_scales<F::kFp4Scales>(&sm.k8[stage][kScalesAt + row * F::kFp4Scales],
                                                         k_cache + scales, valid);
                    } else if (chunk == 1) {
                        const size_t scales = fp4_scales_f<F>(slot, g.kv_head);
                        copy_async_scales<F::kFp4Scales>(&sm.v8[stage][kScalesAt + row * F::kFp4Scales],
                                                         v_cache + scales, valid);
                    }
                }
            }
        } else if constexpr (kFp8) {
            // 8 chunks of 16 E4M3 values per row. For sliding rings (`tile.input`):
            // - `input_keys == 2`: `k_in`/`v_in` hold pre-packed E4M3 rows (`kv_pack_fp8_rows`),
            //   loaded asynchronously via `cp.async` just like `k_cache`/`v_cache`.
            // - `input_keys == 1`: fallback BF16 on-the-fly conversion into shared memory.
            constexpr int kChunks = kHeadDim / 16;
            const int chunk = threadIdx.x % kChunks;
            const uint8_t* k_src = tile.input ? reinterpret_cast<const uint8_t*>(k_in) : k_cache;
            const uint8_t* v_src = tile.input ? reinterpret_cast<const uint8_t*>(v_in) : v_cache;
#pragma unroll
            for (int row = threadIdx.x / kChunks; row < kPrefillKeys; row += kThreads / kChunks) {
                const bool valid = tile.p0 + row < tile.end;
                unsigned source = first + row;
                source = source >= wrap ? source - wrap : source;
                if (tile.input && input_keys == 1) {
                    uint4 kk = make_uint4(0, 0, 0, 0);
                    uint4 vv = make_uint4(0, 0, 0, 0);
                    if (valid) {
                        const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                        auto pack16 = [](const __nv_bfloat16* src) {
                            float a[8], b[8];
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src), a);
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), b);
                            return make_uint4(pack_e4m3x4(a[0], a[1], a[2], a[3]),
                                              pack_e4m3x4(a[4], a[5], a[6], a[7]),
                                              pack_e4m3x4(b[0], b[1], b[2], b[3]),
                                              pack_e4m3x4(b[4], b[5], b[6], b[7]));
                        };
                        kk = pack16(k_in + offset);
                        vv = pack16(v_in + offset);
                    }
                    if constexpr (kMma8) {
                        *reinterpret_cast<uint4*>(&sm.k8[stage][k8_offset(row, chunk)]) = kk;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][v8_offset(row, chunk)]) = vv;
                    } else {
                        *reinterpret_cast<uint4*>(&sm.k8[stage][row * kHeadDim + chunk * 16]) = kk;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][row * kHeadDim + chunk * 16]) = vv;
                    }
                } else {
                    const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                    if constexpr (kMma8) {
                        copy_async16(&sm.k8[stage][k8_offset(row, chunk)], k_src + offset, valid);
                        copy_async16(&sm.v8[stage][v8_offset(row, chunk)], v_src + offset, valid);
                    } else {
                        copy_async16(&sm.k8[stage][row * kHeadDim + chunk * 16], k_src + offset, valid);
                        copy_async16(&sm.v8[stage][row * kHeadDim + chunk * 16], v_src + offset, valid);
                    }
                }
            }
        } else {
            copy_bf16(g, tile, sm.k[stage], tile.input ? k_in : reinterpret_cast<const __nv_bfloat16*>(k_cache),
                      threadIdx.x, kThreads);
            copy_bf16(g, tile, sm.v[stage], tile.input ? v_in : reinterpret_cast<const __nv_bfloat16*>(v_cache),
                      threadIdx.x, kThreads);
        }
        copy_async_commit();
    };

    // Starts copying the bias of this warp's 16 rows for a tile: lane l copies
    // chunks l, l + 32, ... of the rows' 9 chunks each.
    auto load_bias = [&](const PrefillSegment& g, const PrefillTile& tile) {
        const unsigned m0 = g.block_m * kRows;
        const int top = int(tile.p0) + kPrefillKeys - 1;
#pragma unroll
        for (int i = lane; i < 16 * kBiasChunks; i += 32) {
            const int row = warp * 16 + i / kBiasChunks;
            const int c = i % kBiasChunks;
            const unsigned mg = m0 + row;
            const unsigned r = mg / kGroup;
            const int chunk = ((int(start + r) - top) >> 3) + c;
            const bool valid = mg < total_m && chunk >= 0 && (chunk + 1) * 8 <= int(extent);
            const __nv_bfloat16* src =
                bias + (size_t(r) * kHeads + g.kv_head * kGroup + mg % kGroup) * extent + chunk * 8;
            copy_async16(&sm.bias[row * kBiasStride + c * 8], valid ? src : bias, valid);
        }
        copy_async_commit();
    };

    // Fused relative bias (`rel_table_t != nullptr`): `bias` holds `rel` ([rows, 24, 16]) and
    // `rel_table_t` holds the transposed `[extent, 16]` table. Each warp keeps its 16x16 BF16
    // `rel` fragment in 4 registers per lane and computes `sm.bias` for the tile's 72 distances
    // via 9 `mma_bf16` instructions, eliminating `relative_bias_rows_bf16` and bias DRAM traffic.
    uint32_t ra[4];
    auto load_rel = [&](const PrefillSegment& g) {
        const int row_g = lane / 4;
        const int col_t = lane % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + row_g + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* r_row = bias + head * kRelDim + 2 * col_t;
            ra[i] = valid ? *reinterpret_cast<const uint32_t*>(r_row) : 0u;
            ra[2 + i] = valid ? *reinterpret_cast<const uint32_t*>(r_row + 8) : 0u;
        }
    };
    auto compute_bias = [&](const PrefillSegment& g, const PrefillTile& tile) {
        const int row_g = lane / 4;
        const int col_t = lane % 4;
        const unsigned m0 = g.block_m * kRows;
        const int d0 = int(start + (m0 + warp * 16) / kGroup) - int(tile.p0 + kPrefillKeys - 1);
#pragma unroll
        for (int c = 0; c < kBiasChunks; ++c) {
            const int col = d0 + 8 * c + row_g;
            const bool valid = col >= 0 && col < int(extent);
            const __nv_bfloat16* t_row = rel_table_t + size_t(valid ? col : 0) * kRelDim + 2 * col_t;
            const uint32_t b0 = valid ? *reinterpret_cast<const uint32_t*>(t_row) : 0u;
            const uint32_t b1 = valid ? *reinterpret_cast<const uint32_t*>(t_row + 8) : 0u;
            float bc[4] = {};
            mma_bf16(bc, ra, b0, b1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.bias[(warp * 16 + row_g) * kBiasStride + 8 * c + 2 * col_t]) =
                __floats2bfloat162_rn(bc[0], bc[1]);
            *reinterpret_cast<__nv_bfloat162*>(&sm.bias[(warp * 16 + row_g + 8) * kBiasStride + 8 * c + 2 * col_t]) =
                __floats2bfloat162_rn(bc[2], bc[3]);
        }
        __syncwarp();
    };

    // Query A fragments of a segment: register j of k-step s holds row (j & 1),
    // dims 16s + 2(lane % 4) + 8(j >> 1) and the next. The FP8 MMA variant
    // holds E4M3 fragments instead: register j of k-step s holds row (j & 1),
    // dims 32s + 4(lane % 4) + 16(j >> 1) and the next 3, and qs[s] the UE8M0
    // scale of row g (lane t = 0) or g + 8 (lane t = 1) for those 32 dims.
    // The FP4 MMA variant holds E2M1 fragments: register j of k-step ks holds
    // row (j & 1), dims 64*ks + 8*(lane % 4) + 32*(j >> 1) and the next 7,
    // qs4[ks] the 4 packed UE4M3 scales of row g (t = 0) or g + 8 (t = 1), and
    // q_outer[i] the per-row outer scale folded into `row_score_scale`.
    uint32_t qa[kMmaLow ? 1 : kHeadDim / 16][4];
#if SIPHON_SM89
    uint32_t qa8[kMmaLow ? kHeadDim / 32 : 1][4];
    uint32_t qs[kMmaLow ? kHeadDim / 32 : 1];
#else
    uint32_t qa8[kMma8 ? kHeadDim / 32 : 1][4];
    uint32_t qs[kMma8 ? kHeadDim / 32 : 1];
    uint32_t qa4[kMma4 ? kHeadDim / 64 : 1][4];
    uint32_t qs4[kMma4 ? kHeadDim / 64 : 1];
#endif
    float q_outer[2] = {1.f, 1.f};
#if !SIPHON_SM89
    auto load_q4 = [&](const PrefillSegment& g) {
        uint32_t scale_packed[2][kHeadDim / 64];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 8;
            float x[2][2][8];
            float gmax[2][2];
            float row_amax = 0.f;
#pragma unroll
            for (int ks = 0; ks < kHeadDim / 64; ++ks) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 raw =
                        valid ? *reinterpret_cast<const uint4*>(row + 64 * ks + 32 * h) : make_uint4(0, 0, 0, 0);
                    unpack_bf16x8(raw, x[ks][h]);
                    float am = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        am = fmaxf(am, fabsf(x[ks][h][j]));
                    }
                    // Lanes (t=0,1) hold group 0/2 (16 dims); lanes (t=2,3) hold group 1/3.
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    gmax[ks][h] = am;
                    row_amax = fmaxf(row_amax, am);
                }
            }
            row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 2));
            // Per-row outer scale maps the row's largest group scale (amax / 6) to 256,
            // below E4M3's 448, keeping small groups in E4M3's normal range.
            const float enc = row_amax > 0.f ? fminf(__fdiv_rn(1536.f, row_amax), 1e35f) : 0.f;
            q_outer[i] = enc > 0.f ? __fdiv_rn(1.f, enc) : 0.f;
#pragma unroll
            for (int ks = 0; ks < kHeadDim / 64; ++ks) {
                uint8_t sc[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    sc[h] = fp4_scale_of(gmax[ks][h] * enc);
                    const float sv = e4m3_value(sc[h]);
                    const float inv = sv == 0.f ? 0.f : __fdiv_rn(enc, sv);
                    float scaled[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        scaled[j] = x[ks][h][j] * inv;
                    }
                    qa4[ks][2 * h + i] = pack_e2m1x8(scaled);
                }
                const uint32_t s0 = sc[0];
                const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
                const uint32_t s2 = sc[1];
                const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s2, 2);
                scale_packed[i][ks] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
#pragma unroll
        for (int ks = 0; ks < kHeadDim / 64; ++ks) {
            qs4[ks] = (lane & 1) ? scale_packed[1][ks] : scale_packed[0][ks];
        }
    };
#endif
    auto load_q8 = [&](const PrefillSegment& g) {
#if SIPHON_SM89
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
            float x[kHeadDim / 32][8];
            float amax = 0.f;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[s][j] = lo4[j];
                    x[s][4 + j] = hi4[j];
                    amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = __fmul_rn(amax, 1.f / 448.f);
            const float inv = amax > 0.f ? __fdiv_rn(448.f, amax) : 0.f;
            q_outer[i] = sc;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                qa8[s][i] = pack_e4m3x4(x[s][0] * inv, x[s][1] * inv, x[s][2] * inv, x[s][3] * inv);
                qa8[s][2 + i] = pack_e4m3x4(x[s][4] * inv, x[s][5] * inv, x[s][6] * inv, x[s][7] * inv);
            }
        }
#pragma unroll
        for (int s = 0; s < kHeadDim / 32; ++s) {
            qs[s] = 0x7f7f7f7fu;
        }
#else
        uint32_t scale[2][kHeadDim / 32];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float x[8];
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
                float amax = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = lo4[j];
                    x[4 + j] = hi4[j];
                    amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                }
                // The quad holds the row's 32 dims of this block.
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                // UE8M0 of amax / 448 rounded up, as quantize_rows_mxfp8; at
                // least 2^-126, so that its inverse is finite.
                const float raw = __fmul_rn(amax, 1.f / 448.f);
                const int exponent = max(((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23, 1);
                const float inverse = __int_as_float((254 - exponent) << 23);
                scale[i][s] = unsigned(exponent);
                qa8[s][i] = pack_e4m3x4(x[0] * inverse, x[1] * inverse, x[2] * inverse, x[3] * inverse);
                qa8[s][2 + i] = pack_e4m3x4(x[4] * inverse, x[5] * inverse, x[6] * inverse, x[7] * inverse);
            }
        }
#pragma unroll
        for (int s = 0; s < kHeadDim / 32; ++s) {
            qs[s] = lane & 1 ? scale[1][s] : scale[0][s];
        }
#endif
    };
    auto load_q = [&](const PrefillSegment& g) {
#if SIPHON_SM89
        if constexpr (kMmaLow) {
            load_q8(g);
        } else {
#else
        if constexpr (kMma4) {
            load_q4(g);
        } else if constexpr (kMma8) {
            load_q8(g);
        } else {
#endif
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
                const bool valid = mg < total_m;
                const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
                const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 2;
#pragma unroll
                for (int s = 0; s < kHeadDim / 16; ++s) {
                    uint32_t lo = valid ? *reinterpret_cast<const uint32_t*>(row + 16 * s) : 0;
                    uint32_t hi = valid ? *reinterpret_cast<const uint32_t*>(row + 16 * s + 8) : 0;
                    if constexpr (F::kFp4) {
                        lo = bf16x2_to_f16x2(lo);
                        hi = bf16x2_to_f16x2(hi);
                    }
                    qa[s][i] = lo;
                    qa[s][2 + i] = hi;
                }
            }
        }
    };

    // O += P V in F16 for one tile, P as A fragments: k-step kk covers keys
    // 16kk..16kk+15. BF16 values convert to F16 in registers; E4M3 values were
    // decoded to F16.
    auto pv = [&](float (&o)[kHeadDim / 8][4], const uint32_t (&pa)[kPrefillKeys / 16][4],
                  const __nv_bfloat16* values) {
#pragma unroll
        for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < kHeadDim / 16; ++dp) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, values + swizzle(kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 2 * dp + (lane >> 4)));
                if constexpr (!kFp8) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        b[i] = bf16x2_to_f16x2(b[i]);
                    }
                }
                mma_f16(o[2 * dp], pa[kk], b[0], b[1]);
                mma_f16(o[2 * dp + 1], pa[kk], b[2], b[3]);
            }
        }
    };

    // O += P V on FP8 for one tile, P as E4M3 A fragments: k-step kk covers
    // keys 32kk..32kk+31 in the order of the transposed values in `vt`.
    // Double-buffer `ldmatrix_x4` for `kMma8` (wins +8% global / -8 us sliding);
    // keep single `b[4]` for `kMma4` so 255-reg scheduling stays unserialized.
    auto pv8 = [&](float (&o)[kHeadDim / 8][4], const uint32_t (&pa)[kPrefillKeys / 32][4], const uint8_t* vt) {
        if constexpr (kMma8) {
            constexpr int kDps = kHeadDim / 16;
            constexpr int kSteps = (kPrefillKeys / 32) * kDps;
            const int sub_lane = (lane & 7) + 8 * (lane >> 4);
            const int k_bit = (lane >> 3) & 1;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], vt + vt_offset(sub_lane, k_bit));
#pragma unroll
            for (int step = 0; step < kSteps; ++step) {
                const int cur = step & 1;
                if (step + 1 < kSteps) {
                    const int n_kk = (step + 1) / kDps;
                    const int n_dp = (step + 1) % kDps;
                    ldmatrix_x4(b[cur ^ 1], vt + vt_offset(n_dp * 16 + sub_lane, 2 * n_kk + k_bit));
                }
                const int kk = step / kDps;
                const int dp = step % kDps;
                mma_fp8(o[2 * dp], pa[kk], b[cur][0], b[cur][1], 0x7f7f7f7fu);
                mma_fp8(o[2 * dp + 1], pa[kk], b[cur][2], b[cur][3], 0x7f7f7f7fu);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < kPrefillKeys / 32; ++kk) {
#pragma unroll
                for (int dp = 0; dp < kHeadDim / 16; ++dp) {
                    uint32_t b[4];
                    const int dim = dp * 16 + (lane & 7) + 8 * (lane >> 4);
                    ldmatrix_x4(b, vt + vt_offset(dim, 2 * kk + ((lane >> 3) & 1)));
                    mma_fp8(o[2 * dp], pa[kk], b[0], b[1], 0x7f7f7f7fu);
                    mma_fp8(o[2 * dp + 1], pa[kk], b[2], b[3], 0x7f7f7f7fu);
                }
            }
        }
    };

    // BF16, FP8-MMA and FP4-MMA blocks run the two halves of their warps half a
    // tile apart: warps 4-7 ("late" warps) compute each tile's P V at the start
    // of the next tile. Each scheduler holds warp w and w + 4, so one warp's
    // scores and softmax run while the other's products keep the tensor cores
    // busy. BF16 late warps read `sm.v[1 - stage]` directly, so they sync on
    // barrier 1 before refilling it; FP8-MMA and FP4-MMA keep two transposed
    // value stages in `sm.k[0..1]`, so `load(next, 1 - stage)` never conflicts.
    constexpr bool kSkewBf16 = !kFp8;
    constexpr bool kSkewLow = kMmaLow;
    constexpr bool kSkew = kSkewBf16 || kSkewLow;
#if SIPHON_SM89
    constexpr bool kPipeLow = false;
#else
    // On Blackwell (sm_120a), overlap V decode+transpose with tensor-core MMA
    // using per-stage mbarriers instead of a second __syncthreads() per tile.
    constexpr bool kPipeLow = kMmaLow;
#endif
    const bool late = kSkew && warp >= kWarps / 2;
    uint32_t pending[kMmaLow ? 1 : kPrefillKeys / 16][4];
    uint32_t pending8[kMmaLow ? kPrefillKeys / 32 : 1][4];
    bool has_pending = false;
    unsigned vt_phase0 = 0u;
    unsigned vt_phase1 = 0u;

    auto vt_arrive = [&](int st) {
#if !SIPHON_SM89
        uint64_t* vt_bars = reinterpret_cast<uint64_t*>(sm.v[0]);
        const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&vt_bars[st]));
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
#else
        (void)st;
#endif
    };
    auto vt_wait = [&](int st, unsigned phase) {
#if !SIPHON_SM89
        uint64_t* vt_bars = reinterpret_cast<uint64_t*>(sm.v[0]);
        const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&vt_bars[st]));
        asm volatile(
            "{\n.reg .pred p;\n"
            "wait_vt_%=:\n"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra wait_vt_%=;\n}"
            :: "r"(bar), "r"(phase)
            : "memory");
#else
        (void)st;
        (void)phase;
#endif
    };

    // Transposes (kMma8) or decodes+transposes (kMma4) `sm.v8[st]` into `sm.k[st]`.
    // For kMma4 on sm_120a, uses conflict-free LDS.64 + 2-scale fp8x2 convert +
    // warp quad-swap + conflict-free STS.32 (zero stack frame, zero coalescing loss).
    auto prepare_vt = [&](int st) {
        if constexpr (kMma8) {
            const int t_lane = lane % 4;
            const int base_key = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 2 * t_lane;
            const int position = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 4 * t_lane;
            uint8_t* vt_dst = reinterpret_cast<uint8_t*>(sm.k[st]);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int quad = 2 * (warp + kWarps * it) + lane / 16;
                uint32_t w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = base_key + 8 * (j / 2) + j % 2;
                    w[j] = *reinterpret_cast<const uint32_t*>(&sm.v8[st][v8_offset(key, quad / 4) + 4 * (quad % 4)]);
                }
                const uint32_t t0 = prmt(w[0], w[1], 0x5140u);
                const uint32_t t1 = prmt(w[2], w[3], 0x5140u);
                const uint32_t t2 = prmt(w[0], w[1], 0x7362u);
                const uint32_t t3 = prmt(w[2], w[3], 0x7362u);
                const uint32_t out4[4] = {prmt(t0, t1, 0x5410u), prmt(t0, t1, 0x7632u), prmt(t2, t3, 0x5410u),
                                          prmt(t2, t3, 0x7632u)};
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int dim = 4 * quad + d;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(dim, position / 16) + position % 16) = out4[d];
                }
            }
        } else if constexpr (kMma4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            const int kk = warp >> 2;
            const int unit = warp & 3;
            const int t_lane = lane & 3;
            const int half_unit = (lane >> 2) & 1;
            const int odd = (lane >> 3) & 1;
            const int h_half = (lane >> 4) & 1;
            const int key0 = 32 * kk + 16 * h_half + 2 * t_lane + odd;
            const int key1 = key0 + 8;
            const uint8_t* v4 = sm.v8[st];
            uint8_t* vt_dst = reinterpret_cast<uint8_t*>(sm.k[st]);

            const uint2 raw0 = *reinterpret_cast<const uint2*>(&v4[k4_offset(key0, unit) + 8 * half_unit]);
            const uint2 raw1 = *reinterpret_cast<const uint2*>(&v4[k4_offset(key1, unit) + 8 * half_unit]);
            const int group = (F::kFp4Group == 16) ? (2 * unit + half_unit) : unit;
            const uint32_t s0 = v4[kScalesAt + key0 * F::kFp4Scales + group];
            const uint32_t s1 = v4[kScalesAt + key1 * F::kFp4Scales + group];
            const __half2 sc01 =
                __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(s0 | (s1 << 8)), __NV_E4M3));
            const __half2 sc0 = __low2half2(sc01);
            const __half2 sc1 = __high2half2(sc01);

            uint32_t e0[4], e1[4];
            {
                uint32_t h[4];
                e2m1x8_to_f16x8(raw0.x, h);
                e0[0] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc0), hmul2_bits(h[1], sc0));
                e0[1] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc0), hmul2_bits(h[3], sc0));
                e2m1x8_to_f16x8(raw0.y, h);
                e0[2] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc0), hmul2_bits(h[1], sc0));
                e0[3] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc0), hmul2_bits(h[3], sc0));
                e2m1x8_to_f16x8(raw1.x, h);
                e1[0] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc1), hmul2_bits(h[1], sc1));
                e1[1] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc1), hmul2_bits(h[3], sc1));
                e2m1x8_to_f16x8(raw1.y, h);
                e1[2] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc1), hmul2_bits(h[1], sc1));
                e1[3] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc1), hmul2_bits(h[3], sc1));
            }

            const uint32_t r0_a = __shfl_xor_sync(0xffffffffu, odd ? e0[0] : e0[2], 8);
            const uint32_t r0_b = __shfl_xor_sync(0xffffffffu, odd ? e0[1] : e0[3], 8);
            const uint32_t r1_a = __shfl_xor_sync(0xffffffffu, odd ? e1[0] : e1[2], 8);
            const uint32_t r1_b = __shfl_xor_sync(0xffffffffu, odd ? e1[1] : e1[3], 8);

            const uint32_t qa_k[4] = {odd ? r0_a : e0[0], odd ? e0[2] : r0_a, odd ? r1_a : e1[0], odd ? e1[2] : r1_a};
            const uint32_t qb_k[4] = {odd ? r0_b : e0[1], odd ? e0[3] : r0_b, odd ? r1_b : e1[1], odd ? e1[3] : r1_b};

            const int unit_vt = 2 * kk + h_half;
            const int sub_vt = 4 * t_lane;
            const int base_dim0 = 32 * unit + 16 * half_unit + 8 * odd;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int qi = iter ^ half_unit;
                const uint32_t w0 = qi == 0 ? qa_k[0] : qb_k[0];
                const uint32_t w1 = qi == 0 ? qa_k[1] : qb_k[1];
                const uint32_t w2 = qi == 0 ? qa_k[2] : qb_k[2];
                const uint32_t w3 = qi == 0 ? qa_k[3] : qb_k[3];
                const uint32_t t0 = prmt(w0, w1, 0x5140u);
                const uint32_t t1 = prmt(w2, w3, 0x5140u);
                const uint32_t t2 = prmt(w0, w1, 0x7362u);
                const uint32_t t3 = prmt(w2, w3, 0x7362u);
                const uint32_t o0 = prmt(t0, t1, 0x5410u);
                const uint32_t o1 = prmt(t0, t1, 0x7632u);
                const uint32_t o2 = prmt(t2, t3, 0x5410u);
                const uint32_t o3 = prmt(t2, t3, 0x7632u);
                const int bdim = base_dim0 + 4 * qi;
                *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + odd, unit_vt) + sub_vt) = odd ? o1 : o0;
                *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (1 ^ odd), unit_vt) + sub_vt) = odd ? o0 : o1;
                *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (2 ^ odd), unit_vt) + sub_vt) = odd ? o3 : o2;
                *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (3 ^ odd), unit_vt) + sub_vt) = odd ? o2 : o3;
            }
        }
    };

    // The first segment's first tile, bias and queries. Each later segment's
    // are copied during the last tile of the segment before it.
    // For `kWaveLock`, `wave_rem` counts remaining full-wave segments (0 = Stream-K tail).
    unsigned wave_rem = kWaveLock ? wm[1] : 0u;
    PrefillSegment seg = (kWaveLock && wave_rem > 0u) ? wave_seg(0) : segment_at(my_begin);
    int stage = 0;
    {
        const PrefillTile first = tile_at(seg, seg.t_begin);
        load(seg, first, 0);
        if (rel_table_t == nullptr && first.biased) {
            load_bias(seg, first);
        }
        load_q(seg);
    }

    for (;;) {
        const bool has_next =
            kWaveLock ? (wave_rem > 1u || (wave_rem == 1u ? has_tail : (seg.unit_begin + seg.t_end < my_end)))
                      : (seg.unit_begin + seg.t_end < my_end);
        const PrefillSegment next_seg =
            (kWaveLock && wave_rem > 1u)
                ? wave_seg(wm[1] - wave_rem + 1u)
                : segment_at((kWaveLock && wave_rem == 1u) ? my_begin
                                                           : (has_next ? seg.unit_begin + seg.t_end : seg.begin));
        const unsigned m0 = seg.block_m * kRows;
        const int kv_head = seg.kv_head;
        if (rel_table_t != nullptr) {
            load_rel(seg);
        }

        // This thread's two M rows: local rows 16w + lane/4 and 8 below it.
        int local[2];
        bool valid_row[2];
        unsigned position[2];
        size_t row_head[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            local[i] = warp * 16 + lane / 4 + 8 * i;
            const unsigned mg = m0 + local[i];
            valid_row[i] = mg < total_m;
            const unsigned r = valid_row[i] ? mg / kGroup : 0;
            position[i] = start + r;
            row_head[i] = size_t(r) * kHeads + kv_head * kGroup + mg % kGroup;
        }

        float m[2];
        float l[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            m[i] = -FLT_MAX;
            l[i] = 0.f;
            if (seg.t_begin == 0) {
                m[i] = valid_row[i] ? __bfloat162float(sinks[row_head[i]]) * kLog2e : 0.f;
                l[i] = lane % 4 == 0 ? kP : 0.f;
            }
        }
        float o[kHeadDim / 8][4] = {};
        // Capture this segment's score scale before `load_q(next_seg)` updates `q_outer`
        // on the segment's last tile.
        constexpr bool kHasQOuter = kMma4 || (SIPHON_SM89 && kMma8);
        const float row_score_scale[2] = {
            kHasQOuter ? score_scale * q_outer[0] : score_scale,
            kHasQOuter ? score_scale * q_outer[1] : score_scale,
        };

        for (unsigned t = seg.t_begin; t < seg.t_end; ++t) {
            const PrefillTile tile = tile_at(seg, t);
            copy_async_wait_all();
            __syncthreads();
            // The next tile, of this segment or the next one.
            const bool last_tile = t + 1 == seg.t_end;
            const bool more = !last_tile || has_next;
            const PrefillSegment& next_owner = last_tile ? next_seg : seg;
            const PrefillTile next = tile_at(next_owner, last_tile ? next_seg.t_begin : t + 1);
            if constexpr (kSkewBf16) {
                if (more) {
                    copy_bf16(next_owner, next, sm.k[1 - stage],
                              next.input ? k_in : reinterpret_cast<const __nv_bfloat16*>(k_cache), threadIdx.x,
                              kThreads);
                    copy_async_commit();
                }
                if (late) {
                    if (has_pending) {
                        pv(o, pending, sm.v[1 - stage]);
                        has_pending = false;
                    }
                    // Every late warp is done with the values in stage 1 - stage.
                    asm volatile("bar.sync 1, %0;" ::"r"(kThreads / 2) : "memory");
                    if (more) {
                        copy_bf16(next_owner, next, sm.v[1 - stage],
                                  next.input ? v_in : reinterpret_cast<const __nv_bfloat16*>(v_cache),
                                  threadIdx.x - kThreads / 2, kThreads / 2);
                        copy_async_commit();
                    }
                }
            } else if (more) {
                load(next_owner, next, 1 - stage);
            }
            if constexpr (kPipeLow) {
                // Early warps prepare `vt[stage]` immediately while late warps run the
                // previous tile's P V on tensor cores, then late warps prepare their half
                // of `vt[stage]` while early warps run Q K^T + softmax. One mbarrier
                // replaces the second __syncthreads() per tile.
                if (!late) {
                    prepare_vt(stage);
                    vt_arrive(stage);
                } else {
                    if (has_pending) {
                        pv8(o, pending8, reinterpret_cast<const uint8_t*>(sm.k[1 - stage]));
                        has_pending = false;
                    }
                    prepare_vt(stage);
                    vt_arrive(stage);
                }
            } else if constexpr (kMma8) {
                prepare_vt(stage);
                __syncthreads();
            } else if constexpr (kMma4) {
                // Decodes and transposes the staged NVFP4 values directly into [dim][key]
                // E4M3 in stage `stage`, matching `pv8`'s key order. Each quad of 4 dims
                // lies inside one 16-dim NVFP4 scale group (`quad / 4`) and occupies 2 bytes.
                constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
                const int t = lane % 4;
                const int base_key = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 2 * t;
                const int position = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 4 * t;
                const uint8_t* v4 = sm.v8[stage];
                uint8_t* vt_dst = reinterpret_cast<uint8_t*>(sm.k[stage]);
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int quad = 2 * (warp + kWarps * it) + lane / 16;
                    const int unit = quad / 8;
                    const int sub = 2 * (quad % 8);
                    const int group = quad / (F::kFp4Group / 4);
                    uint32_t w[4];
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int key0 = base_key + 8 * p;
                        const int key1 = key0 + 1;
                        const uint16_t r0 = *reinterpret_cast<const uint16_t*>(&v4[k4_offset(key0, unit) + sub]);
                        const uint16_t r1 = *reinterpret_cast<const uint16_t*>(&v4[k4_offset(key1, unit) + sub]);
                        uint32_t h[4];
                        e2m1x8_to_f16x8(uint32_t(r0) | (uint32_t(r1) << 16), h);
                        const __half2 sc0 = e4m3_half2(v4[kScalesAt + key0 * F::kFp4Scales + group]);
                        const __half2 sc1 = e4m3_half2(v4[kScalesAt + key1 * F::kFp4Scales + group]);
                        w[2 * p] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc0), hmul2_bits(h[1], sc0));
                        w[2 * p + 1] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc1), hmul2_bits(h[3], sc1));
                    }
                    const uint32_t t0 = prmt(w[0], w[1], 0x5140u);
                    const uint32_t t1 = prmt(w[2], w[3], 0x5140u);
                    const uint32_t t2 = prmt(w[0], w[1], 0x7362u);
                    const uint32_t t3 = prmt(w[2], w[3], 0x7362u);
                    const uint32_t out4[4] = {prmt(t0, t1, 0x5410u), prmt(t0, t1, 0x7632u), prmt(t2, t3, 0x5410u),
                                              prmt(t2, t3, 0x7632u)};
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const int dim = 4 * quad + d;
                        *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(dim, position / 16) + position % 16) = out4[d];
                    }
                }
#if SIPHON_SM89
                // Decode staged NVFP4 keys (`sm.k8[stage]`) into swizzled [64, 128] E4M3 in `sm.v[0]`
                // so S = Q K^T runs on Ada's 330 TF/s native FP8 MMA alongside P V.
                const uint8_t* k4 = sm.k8[stage];
                uint8_t* k8_dst = reinterpret_cast<uint8_t*>(sm.v[0]);
                for (int i = threadIdx.x; i < kPrefillKeys * kFp4HeadScales; i += kThreads) {
                    const int row = i / kFp4HeadScales;
                    const int group = i % kFp4HeadScales;
                    const int s_group = group / (F::kFp4Group / 16);
                    const uint2 raw = *reinterpret_cast<const uint2*>(&k4[k4_offset(row, group / 2) + (group % 2) * 8]);
                    const __half2 sc = e4m3_half2(k4[kScalesAt + row * F::kFp4Scales + s_group]);
                    uint32_t lo[4];
                    uint32_t hi[4];
                    e2m1x8_to_f16x8(raw.x, lo);
                    e2m1x8_to_f16x8(raw.y, hi);
                    const uint4 packed = make_uint4(
                        f16x4_to_e4m3x4(hmul2_bits(lo[0], sc), hmul2_bits(lo[1], sc)),
                        f16x4_to_e4m3x4(hmul2_bits(lo[2], sc), hmul2_bits(lo[3], sc)),
                        f16x4_to_e4m3x4(hmul2_bits(hi[0], sc), hmul2_bits(hi[1], sc)),
                        f16x4_to_e4m3x4(hmul2_bits(hi[2], sc), hmul2_bits(hi[3], sc)));
                    *reinterpret_cast<uint4*>(k8_dst + k8_offset(row, group)) = packed;
                }
#endif
                __syncthreads();
            } else if constexpr (F::kFp4) {
                // Each group of 16 elements decodes directly to two F16 chunks for both K and V.
                constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
                for (int i = threadIdx.x; i < kPrefillKeys * kFp4HeadScales; i += kThreads) {
                    const int row = i / kFp4HeadScales;
                    const int group = i % kFp4HeadScales;
                    const int s_group = group / (F::kFp4Group / 16);
#pragma unroll
                    for (int kv = 0; kv < 2; ++kv) {
                        const uint8_t* staged = kv == 0 ? sm.k8[stage] : sm.v8[stage];
                        const uint2 raw = *reinterpret_cast<const uint2*>(&staged[row * kFp4HeadBytes + group * 8]);
                        const __half2 sc = e4m3_half2(staged[kScalesAt + row * F::kFp4Scales + s_group]);
                        uint32_t h[8];
                        uint32_t lo[4];
                        uint32_t hi[4];
                        e2m1x8_to_f16x8(raw.x, lo);
                        e2m1x8_to_f16x8(raw.y, hi);
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            h[w] = hmul2_bits(lo[w], sc);
                            h[4 + w] = hmul2_bits(hi[w], sc);
                        }
                        __nv_bfloat16* dst = kv == 0 ? sm.k[0] : sm.v[0];
                        *reinterpret_cast<uint4*>(&dst[swizzle(row, 2 * group)]) = make_uint4(h[0], h[1], h[2], h[3]);
                        *reinterpret_cast<uint4*>(&dst[swizzle(row, 2 * group + 1)]) =
                            make_uint4(h[4], h[5], h[6], h[7]);
                    }
                }
                __syncthreads();
            } else if constexpr (kFp8) {
                for (int i = threadIdx.x; i < kPrefillKeys * 8; i += kThreads) {
                    const int row = i / 8;
                    const int chunk = i % 8;
                    uint4 lo4;
                    uint4 hi4;
                    e4m3x16_to_bf16(*reinterpret_cast<const uint4*>(&sm.k8[stage][row * kHeadDim + chunk * 16]), lo4,
                                    hi4);
                    *reinterpret_cast<uint4*>(&sm.k[0][swizzle(row, 2 * chunk)]) = lo4;
                    *reinterpret_cast<uint4*>(&sm.k[0][swizzle(row, 2 * chunk + 1)]) = hi4;
                    e4m3x16_to_f16(*reinterpret_cast<const uint4*>(&sm.v8[stage][row * kHeadDim + chunk * 16]), lo4,
                                   hi4);
                    *reinterpret_cast<uint4*>(&sm.v[0][swizzle(row, 2 * chunk)]) = lo4;
                    *reinterpret_cast<uint4*>(&sm.v[0][swizzle(row, 2 * chunk + 1)]) = hi4;
                }
                __syncthreads();
            }
            if constexpr (kSkewLow && !kPipeLow) {
                // Late warps finish the previous tile's P V from `sm.k[1 - stage]` while
                // early warps start this tile's Q K^T and softmax.
                if (late && has_pending) {
                    pv8(o, pending8, reinterpret_cast<const uint8_t*>(sm.k[1 - stage]));
                    has_pending = false;
                }
            }
            const __nv_bfloat16* keys = sm.k[kFp8 ? 0 : stage];
            const __nv_bfloat16* values = sm.v[kFp8 ? 0 : stage];

            // S = Q K^T: n-tile n holds keys 8n..8n+7.
            float s[kPrefillKeys / 8][4] = {};
#if SIPHON_SM89
            if constexpr (kMmaLow) {
                const uint8_t* keys8 = kMma4 ? reinterpret_cast<const uint8_t*>(sm.v[0]) : sm.k8[stage];
#pragma unroll
                for (int ks = 0; ks < kHeadDim / 32; ++ks) {
#pragma unroll
                    for (int np = 0; np < kPrefillKeys / 16; ++np) {
                        uint32_t b[4];
                        const int key = np * 16 + (lane & 7) + 8 * (lane >> 4);
                        ldmatrix_x4(b, keys8 + k8_offset(key, 2 * ks + ((lane >> 3) & 1)));
                        mma_fp8(s[2 * np], qa8[ks], b[0], b[1], qs[ks]);
                        mma_fp8(s[2 * np + 1], qa8[ks], b[2], b[3], qs[ks]);
                    }
                }
            } else {
#else
            if constexpr (kMma4) {
                const uint8_t* keys4 = sm.k8[stage];
                constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
                const int g = lane / 4;
                const int t = lane % 4;
                // Lane (g, t=0) loads ks=0 scales (bytes 0..3) of key 8n + g;
                // lane (g, t=1) loads ks=1 scales (bytes 4..7). Conflict-free.
                uint32_t sb[kPrefillKeys / 8];
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
                    if constexpr (F::kFp4Group == 32) {
                        const uint32_t pair = *reinterpret_cast<const uint16_t*>(
                            keys4 + kScalesAt + (8 * n + g) * F::kFp4Scales + 2 * (t & 1));
                        const uint32_t lo = pair & 0xffu;
                        const uint32_t hi = pair >> 8;
                        sb[n] = lo | (lo << 8) | (hi << 16) | (hi << 24);
                    } else {
                        sb[n] = *reinterpret_cast<const uint32_t*>(
                            keys4 + kScalesAt + (8 * n + g) * F::kFp4Scales + 4 * (t & 1));
                    }
                }
#pragma unroll
                for (int np = 0; np < kPrefillKeys / 16; ++np) {
                    uint32_t b[4];
                    const int key = np * 16 + (lane & 7) + 8 * (lane >> 4);
                    ldmatrix_x4(b, keys4 + k4_offset(key, (lane >> 3) & 1));
                    mma_fp4<0>(s[2 * np], qa4[0], b[0], b[1], qs4[0], sb[2 * np]);
                    mma_fp4<0>(s[2 * np + 1], qa4[0], b[2], b[3], qs4[0], sb[2 * np + 1]);
                }
#pragma unroll
                for (int np = 0; np < kPrefillKeys / 16; ++np) {
                    uint32_t b[4];
                    const int key = np * 16 + (lane & 7) + 8 * (lane >> 4);
                    ldmatrix_x4(b, keys4 + k4_offset(key, 2 + ((lane >> 3) & 1)));
                    mma_fp4<1>(s[2 * np], qa4[1], b[0], b[1], qs4[1], sb[2 * np]);
                    mma_fp4<1>(s[2 * np + 1], qa4[1], b[2], b[3], qs4[1], sb[2 * np + 1]);
                }
            } else if constexpr (kMma8) {
                const uint8_t* keys8 = sm.k8[stage];
                constexpr int kNps = kPrefillKeys / 16;
                constexpr int kSteps = (kHeadDim / 32) * kNps;
                const int key_lane = (lane & 7) + 8 * (lane >> 4);
                const int k_bit = (lane >> 3) & 1;
                uint32_t b[2][4];
                ldmatrix_x4(b[0], keys8 + k8_offset(key_lane, k_bit));
#pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const int cur = step & 1;
                    if (step + 1 < kSteps) {
                        const int n_ks = (step + 1) / kNps;
                        const int n_np = (step + 1) % kNps;
                        ldmatrix_x4(b[cur ^ 1], keys8 + k8_offset(n_np * 16 + key_lane, 2 * n_ks + k_bit));
                    }
                    const int ks = step / kNps;
                    const int np = step % kNps;
                    mma_fp8(s[2 * np], qa8[ks], b[cur][0], b[cur][1], qs[ks]);
                    mma_fp8(s[2 * np + 1], qa8[ks], b[cur][2], b[cur][3], qs[ks]);
                }
            } else {
#endif
#pragma unroll
                for (int ks = 0; ks < kHeadDim / 16; ++ks) {
#pragma unroll
                    for (int np = 0; np < kPrefillKeys / 16; ++np) {
                        uint32_t b[4];
                        ldmatrix_x4(b, keys + swizzle(np * 16 + (lane >> 4) * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
                        if constexpr (F::kFp4) {
                            mma_f16(s[2 * np], qa[ks], b[0], b[1]);
                            mma_f16(s[2 * np + 1], qa[ks], b[2], b[3]);
                        } else {
                            mma_bf16(s[2 * np], qa[ks], b[0], b[1]);
                            mma_bf16(s[2 * np + 1], qa[ks], b[2], b[3]);
                        }
                    }
                }
            }
            // The queries are spent after the segment's last Q K^T; start
            // loading the next segment's.
            if (last_tile && has_next) {
                load_q(next_seg);
            }

            // Scores in the log2 domain, with bias and mask. Element e of n-tile n
            // is row e / 2, key 8n + 2(lane % 4) + e % 2.
            // Element (n, e) of row i has its bias at bias_base[i] - 8n - e % 2.
            if (rel_table_t != nullptr && tile.biased) {
                compute_bias(seg, tile);
            }
            const __nv_bfloat16* bias_base[2];
            const int warp_d0 = int(start + (m0 + warp * 16) / kGroup) - int(tile.p0 + kPrefillKeys - 1);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (rel_table_t != nullptr) {
                    const int off = valid_row[i] ? (int(position[i]) - int(tile.p0) - warp_d0) : (kPrefillKeys - 1);
                    bias_base[i] = sm.bias + local[i] * kBiasStride + off - (lane % 4) * 2;
                } else {
                    const int first = int(position[i]) - int(tile.p0 + kPrefillKeys - 1);
                    bias_base[i] = sm.bias + local[i] * kBiasStride + (first & 7) + kPrefillKeys - 1 - (lane % 4) * 2;
                }
            }
            const bool fast_unbiased = tile.full && !tile.biased;
            if (!fast_unbiased) {
                if (tile.full && tile.near) {
#pragma unroll
                    for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float b = __bfloat162float(bias_base[e / 2][-(n * 8 + e % 2)]);
                            s[n][e] = fmaf(b, kLog2e, s[n][e] * row_score_scale[e / 2]);
                        }
                    }
                } else {
#pragma unroll
                    for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e / 2;
                            const int j = n * 8 + (lane % 4) * 2 + e % 2;
                            const unsigned p = tile.p0 + j;
                            const unsigned distance = position[i] - p;
                            const bool visible = p < tile.end && p <= position[i] && (window == 0 || distance < window);
                            float x = s[n][e] * row_score_scale[i];
                            if (tile.biased && distance < extent) {
                                x = fmaf(__bfloat162float(bias_base[i][-(n * 8 + e % 2)]), kLog2e, x);
                            }
                            s[n][e] = visible ? x : -INFINITY;
                        }
                    }
                }
            }

            // This warp has read its bias rows; copy the next tile's while the
            // softmax and P V run.
            if (rel_table_t == nullptr && more && next.biased) {
                __syncwarp();
                load_bias(next_owner, next);
            }

            // Online softmax over the row's 4 lanes. Binary-tree fmaxf and decoupled
            // exp2/sum break long fixed-latency RAW chains (`stalled_wait`).
            auto row_max8 = [&](int i) {
                const float a0 = fmaxf(s[0][2 * i], s[0][2 * i + 1]);
                const float a1 = fmaxf(s[1][2 * i], s[1][2 * i + 1]);
                const float a2 = fmaxf(s[2][2 * i], s[2][2 * i + 1]);
                const float a3 = fmaxf(s[3][2 * i], s[3][2 * i + 1]);
                const float a4 = fmaxf(s[4][2 * i], s[4][2 * i + 1]);
                const float a5 = fmaxf(s[5][2 * i], s[5][2 * i + 1]);
                const float a6 = fmaxf(s[6][2 * i], s[6][2 * i + 1]);
                const float a7 = fmaxf(s[7][2 * i], s[7][2 * i + 1]);
                return fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
            };
            float factor[2];
            if (fast_unbiased) {
                float mx0 = row_max8(0);
                float mx1 = row_max8(1);
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                const float nm0 = fmaxf(m[0], mx0 * row_score_scale[0]);
                const float nm1 = fmaxf(m[1], mx1 * row_score_scale[1]);
                factor[0] = exp2_ftz(m[0] - nm0);
                factor[1] = exp2_ftz(m[1] - nm1);
                m[0] = nm0;
                m[1] = nm1;
            } else {
                float mx0 = fmaxf(m[0], row_max8(0));
                float mx1 = fmaxf(m[1], row_max8(1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                factor[0] = exp2_ftz(m[0] - mx0);
                factor[1] = exp2_ftz(m[1] - mx1);
                m[0] = mx0;
                m[1] = mx1;
            }
            // Weights times kPScale, so that F16 keeps weights down to 2^-29 of the
            // row's largest at full precision.
            const float offset[2] = {m[0] - kPLog2, m[1] - kPLog2};
            if (fast_unbiased) {
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s[n][e] = exp2_ftz(fmaf(s[n][e], row_score_scale[e / 2], -offset[e / 2]));
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s[n][e] = exp2_ftz(s[n][e] - offset[e / 2]);
                    }
                }
            }
            float sum[2] = {0.f, 0.f};
#pragma unroll
            for (int n = 0; n < kPrefillKeys / 8; ++n) {
                sum[0] += s[n][0] + s[n][1];
                sum[1] += s[n][2] + s[n][3];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                l[i] = fmaf(l[i], factor[i], sum[i]);
            }
            if (!__all_sync(0xffffffffu, factor[0] == 1.f)) {
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][0] *= factor[0];
                    o[n][1] *= factor[0];
                }
            }
            if (!__all_sync(0xffffffffu, factor[1] == 1.f)) {
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][2] *= factor[1];
                    o[n][3] *= factor[1];
                }
            }

            if constexpr (kMmaLow) {
                // A register j of k-step kk: row j % 2, n-tiles 4kk + 2 (j / 2)
                // and 4kk + 2 (j / 2) + 1.
                uint32_t pa8[kPrefillKeys / 32][4];
#pragma unroll
                for (int kk = 0; kk < kPrefillKeys / 32; ++kk) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int n = 4 * kk + 2 * (j / 2);
                        const int e = 2 * (j % 2);
                        pa8[kk][j] = pack_e4m3x4(s[n][e], s[n][e + 1], s[n + 1][e], s[n + 1][e + 1]);
                    }
                }
                if (late) {
#pragma unroll
                    for (int kk = 0; kk < kPrefillKeys / 32; ++kk) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            pending8[kk][j] = pa8[kk][j];
                        }
                    }
                    has_pending = true;
                } else {
                    if constexpr (kPipeLow) {
                        vt_wait(stage, stage == 0 ? vt_phase0 : vt_phase1);
                    }
                    pv8(o, pa8, reinterpret_cast<const uint8_t*>(sm.k[stage]));
                }
            } else {
                uint32_t pa[kPrefillKeys / 16][4];
#pragma unroll
                for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
                    pa[kk][0] = pack_f16x2(s[2 * kk][0], s[2 * kk][1]);
                    pa[kk][1] = pack_f16x2(s[2 * kk][2], s[2 * kk][3]);
                    pa[kk][2] = pack_f16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                    pa[kk][3] = pack_f16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                }
                if (late) {
#pragma unroll
                    for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            pending[kk][i] = pa[kk][i];
                        }
                    }
                    has_pending = true;
                } else {
                    pv(o, pa, values);
                }
            }
            if constexpr (kPipeLow) {
                if (stage == 0) {
                    vt_phase0 ^= 1u;
                } else {
                    vt_phase1 ^= 1u;
                }
            }
            stage ^= 1;
        }
        // The late warps' last tile, whose values sit in the stage before the
        // next segment's.
        if (has_pending) {
            if constexpr (kSkewLow) {
                if constexpr (kPipeLow) {
                    const int prev = 1 - stage;
                    vt_wait(prev, (prev == 0 ? vt_phase0 : vt_phase1) ^ 1u);
                }
                pv8(o, pending8, reinterpret_cast<const uint8_t*>(sm.k[1 - stage]));
            } else {
                pv(o, pending, sm.v[1 - stage]);
            }
            has_pending = false;
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }

        if (seg.t_begin != 0 || seg.t_end != seg.range.tiles) {
            // A partial segment: store it, and continue with the next segment
            // unless this is the unit's last to finish.
            float* slot = partials + size_t(2 * blockIdx.x + (seg.begin != my_begin)) * kSlot;
            float4* slot_o = reinterpret_cast<float4*>(slot) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                __stcg(slot_o + n * 32, make_float4(o[n][0], o[n][1], o[n][2], o[n][3]));
            }
            if (lane % 4 == 0) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    __stcg(slot + kRows * kHeadDim + local[i], m[i]);
                    __stcg(slot + kRows * kHeadDim + kRows + local[i], l[i]);
                }
            }
            // The barrier orders every thread's stores before thread 0's
            // release, and thread 0's acquire before every thread's loads.
            __syncthreads();
            unsigned* counter = &counters[seg.block_m * kKvHeads + kv_head];
            const unsigned first_block = block_of(seg.unit_begin);
            const unsigned last_block = block_of(seg.unit_begin + seg.range.tiles - 1);
            if (threadIdx.x == 0) {
                __threadfence();
                sm.last = atomicAdd(counter, 1u) == last_block - first_block;
                __threadfence();
            }
            __syncthreads();
            const bool combine = sm.last;
            if (combine) {
                // Fold the unit's partials in block order, this block's own read back
                // like the others, so that the sum order does not depend on which
                // block finishes last.
                {
                    const float* first = partials + size_t(2 * first_block + (seg.unit_begin > begin_of(first_block))) * kSlot;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        m[i] = __ldcg(first + kRows * kHeadDim + local[i]);
                        l[i] = __ldcg(first + kRows * kHeadDim + kRows + local[i]);
                    }
                    const float4* first_o = reinterpret_cast<const float4*>(first) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(first_o + n * 32);
                        o[n][0] = p.x;
                        o[n][1] = p.y;
                        o[n][2] = p.z;
                        o[n][3] = p.w;
                    }
                }
                for (unsigned b = first_block + 1; b <= last_block; ++b) {
                    const float* other = partials + size_t(2 * b + (seg.unit_begin > begin_of(b))) * kSlot;
                    float own[2];
                    float theirs[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float mo = __ldcg(other + kRows * kHeadDim + local[i]);
                        const float lo = __ldcg(other + kRows * kHeadDim + kRows + local[i]);
                        const float mx = fmaxf(m[i], mo);
                        own[i] = exp2_ftz(m[i] - mx);
                        theirs[i] = exp2_ftz(mo - mx);
                        m[i] = mx;
                        l[i] = fmaf(l[i], own[i], lo * theirs[i]);
                    }
                    const float4* other_o =
                        reinterpret_cast<const float4*>(other) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(other_o + n * 32);
                        o[n][0] = fmaf(o[n][0], own[0], p.x * theirs[0]);
                        o[n][1] = fmaf(o[n][1], own[0], p.y * theirs[0]);
                        o[n][2] = fmaf(o[n][2], own[1], p.z * theirs[1]);
                        o[n][3] = fmaf(o[n][3], own[1], p.w * theirs[1]);
                    }
                }
                if (threadIdx.x == 0) {
                    *counter = 0;
                }
            }
            // sm.last is read; the next segment may set it again.
            __syncthreads();
            if (!combine) {
                if (!has_next) {
                    break;
                }
                if constexpr (kWaveLock) {
                    if (wave_rem > 0u) {
                        --wave_rem;
                    }
                }
                seg = next_seg;
                continue;
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!valid_row[i]) {
                continue;
            }
            const float inv = 1.f / l[i];
            __nv_bfloat16* dst = out + row_head[i] * kHeadDim + (lane % 4) * 2;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                *reinterpret_cast<__nv_bfloat162*>(dst + 8 * n) =
                    __floats2bfloat162_rn(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
            }
        }
        if (!has_next) {
            break;
        }
        if constexpr (kWaveLock) {
            if (wave_rem > 0u) {
                --wave_rem;
            }
        }
        seg = next_seg;
    }
}

constexpr int kPrefillWarps = 8;

// ============================================================================
// Warp-Specialized 12-Warp Prefill Attention
// (8 Consumer Warps in 2 Warpgroups + 4 Producer/Prep Warps in 1 Warpgroup)
// ============================================================================
// On sm_120a: uses dynamic register reallocation (`setmaxnreg.inc 208` for Consumers,
// `setmaxnreg.dec 88` for Producer -> 3 warps/scheduler, 64,512 <= 65,536 regs/SM)
// and mbarrier-synchronized K/VT ring (`k_ring`, `vt_ring`) + 2-stage V staging.
// On sm_89: uses static 168 regs/thread (`__launch_bounds__(384, 1)`), hardware-sleeping
// named barriers (`bar.arrive`/`bar.sync`), a 3-stage E4M3 K/VT ring (with Producer
// decoding NVFP4 K+V into E4M3 concurrently with Consumers), and Ada's 660 TF/s F16-acc
// FP8 MMA for P V.
constexpr int kWsConsumerWarps = 8;
constexpr int kWsProducerWarps = 4;
constexpr int kWsWarps = kWsConsumerWarps + kWsProducerWarps;
constexpr int kWsThreads = kWsWarps * 32;

#if !SIPHON_SM89
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned phase) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n.reg .pred p;\n"
        "wait_ws_mbar_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n"
        "@!p bra wait_ws_mbar_%=;\n}"
        :: "r"(addr), "r"(phase)
        : "memory");
}
#endif

__device__ __forceinline__ void ws_tile_ready_arrive(uint64_t* bars, int stage) {
#if SIPHON_SM89
    (void)bars;
    // Separate per-warpgroup tile_ready barriers (5..7 for WG0, 8..10 for WG1, count=256)
    // so Consumer WG0 and WG1 stay half a tile apart (overlapping TC with SFU/softmax)
    // instead of re-synchronizing into lockstep on every tile.
    const unsigned id0 = 5u + unsigned(stage);
    const unsigned id1 = 8u + unsigned(stage);
    asm volatile("bar.arrive %0, %1;" :: "r"(id0), "n"(kWsProducerWarps * 32 + 128) : "memory");
    asm volatile("bar.arrive %0, %1;" :: "r"(id1), "n"(kWsProducerWarps * 32 + 128) : "memory");
#else
    mbar_arrive(&bars[stage]);
#endif
}

__device__ __forceinline__ void ws_tile_ready_wait(uint64_t* bars, int stage, unsigned phase, int wg) {
#if SIPHON_SM89
    (void)bars;
    (void)phase;
    const unsigned id = (wg == 0 ? 5u : 8u) + unsigned(stage);
    asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(kWsProducerWarps * 32 + 128) : "memory");
#else
    (void)wg;
    mbar_wait(&bars[stage], phase);
#endif
}

__device__ __forceinline__ void ws_slot_done_arrive(uint64_t* bars, int stage) {
#if SIPHON_SM89
    (void)bars;
    const unsigned id = 12u + unsigned(stage);
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "n"(kWsThreads) : "memory");
#else
    mbar_arrive(&bars[stage]);
#endif
}

__device__ __forceinline__ void ws_slot_done_wait(uint64_t* bars, int stage, unsigned phase) {
#if SIPHON_SM89
    (void)bars;
    (void)phase;
    const unsigned id = 12u + unsigned(stage);
    asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(kWsThreads) : "memory");
#else
    mbar_wait(&bars[stage], phase);
#endif
}

template <int kId, int kCount>
__device__ __forceinline__ void bar_sync() {
    asm volatile("bar.sync %0, %1;" :: "n"(kId), "n"(kCount) : "memory");
}

template <int kId, int kCount>
__device__ __forceinline__ void bar_arrive() {
    asm volatile("bar.arrive %0, %1;" :: "n"(kId), "n"(kCount) : "memory");
}

struct PrefillWsSched {
    const unsigned* tiles;
    const unsigned* wm;
    unsigned start;
    unsigned rows;
    unsigned slots;
    unsigned window;
    unsigned extent;
    unsigned total_m;
    int blocks_m;
    unsigned cache_end;
    unsigned total;
    unsigned sk_grid;
    bool has_tail;
    unsigned my_begin;
    unsigned my_end;
    int block_m_cursor;

    __device__ __forceinline__ void init(const unsigned* tiles_ptr, const unsigned* wm_ptr, unsigned start_,
                                         unsigned rows_, unsigned slots_, unsigned window_, unsigned extent_,
                                         unsigned input_keys_) {
        tiles = tiles_ptr;
        wm = wm_ptr;
        start = start_;
        rows = rows_;
        slots = slots_;
        window = window_;
        extent = extent_;
        total_m = rows * kGroup;
        blocks_m = int((total_m + 127) / 128);
        cache_end = input_keys_ ? start : start + rows;
        total = wm[3];
        sk_grid = wm[4];
        has_tail = total > 0 && blockIdx.x < sk_grid;
        my_begin = has_tail ? begin_of(blockIdx.x) : 0u;
        my_end = has_tail ? begin_of(blockIdx.x + 1) : 0u;
        block_m_cursor = 0;
    }

    __device__ __forceinline__ unsigned begin_of(unsigned b) const {
        return unsigned((unsigned long long)b * total / sk_grid);
    }

    __device__ __forceinline__ unsigned block_of(unsigned x) const {
        return unsigned(((unsigned long long)(x + 1) * sk_grid - 1) / total);
    }

    __device__ __forceinline__ PrefillRange range_of(int bm) const {
        PrefillRange r;
        const unsigned m0 = bm * 128u;
        r.r_lo = m0 / kGroup;
        r.r_hi = (min(m0 + 128u, total_m) - 1) / kGroup;
        r.hi = start + r.r_hi + 1;
        r.lo = window != 0 && start + r.r_lo + 1 > window ? start + r.r_lo + 1 - window : 0;
        r.a_end = min(r.hi, cache_end);
        r.a_tiles = r.a_end > r.lo ? (r.a_end - r.lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.b_lo = max(r.lo, cache_end);
        const unsigned b_tiles = r.hi > r.b_lo ? (r.hi - r.b_lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.tiles = r.a_tiles + b_tiles;
        return r;
    }

    __device__ __forceinline__ PrefillSegment wave_seg(unsigned w) const {
        const unsigned g_sz = wm[5];
        const unsigned u = (w & 1u) ? (w * g_sz + (g_sz - 1u - blockIdx.x)) : (w * g_sz + blockIdx.x);
        PrefillSegment g;
        g.kv_head = int(u / unsigned(blocks_m));
        g.block_m = int(u % unsigned(blocks_m));
        g.range = range_of(g.block_m);
        g.unit_begin = 0;
        g.begin = 0;
        g.t_begin = 0;
        g.t_end = g.range.tiles;
        return g;
    }

    __device__ __forceinline__ PrefillSegment segment_at(unsigned x) {
        PrefillSegment g;
        if (wm[1] > 0u) {
            const unsigned one_head = wm[0];
            const unsigned tail_offset = wm[2];
            const unsigned gx = has_tail ? (tail_offset + x) : 0u;
            const int g_head = int(gx / one_head);
            const unsigned rem = gx - unsigned(g_head) * one_head;
            int lo = 0;
            int hi = blocks_m;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (tiles[mid] <= rem) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            g.block_m = lo;
            g.kv_head = g_head;
            g.range = range_of(lo);
            g.unit_begin = unsigned(g_head) * one_head + tiles[lo] - tail_offset;
            g.begin = x;
            g.t_begin = x - g.unit_begin;
            g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
            return g;
        }
        while (tiles[block_m_cursor + 1] * kKvHeads <= x) {
            ++block_m_cursor;
        }
        g.block_m = block_m_cursor;
        g.range = range_of(block_m_cursor);
        const unsigned bm_start = tiles[block_m_cursor] * kKvHeads;
        g.kv_head = int((x - bm_start) / g.range.tiles);
        g.unit_begin = bm_start + g.kv_head * g.range.tiles;
        g.begin = x;
        g.t_begin = x - g.unit_begin;
        g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
        return g;
    }

    __device__ __forceinline__ PrefillTile tile_at(const PrefillSegment& g, unsigned t) const {
        const PrefillRange& range = g.range;
        PrefillTile tile;
        tile.input = t >= range.a_tiles;
        tile.p0 = tile.input ? range.b_lo + (t - range.a_tiles) * kPrefillKeys : range.lo + t * kPrefillKeys;
        tile.end = tile.input ? range.hi : range.a_end;
        const unsigned last = tile.p0 + kPrefillKeys - 1;
        tile.full = last < tile.end && last <= start + range.r_lo &&
                    (window == 0 || start + range.r_hi - tile.p0 < window);
        tile.biased = int(start + range.r_lo) - int(last) < int(extent);
        tile.near = start + range.r_hi - tile.p0 < extent;
        return tile;
    }

    __device__ __forceinline__ bool has_next_seg(unsigned wave_rem, const PrefillSegment& seg) const {
        return wave_rem > 1u || (wave_rem == 1u ? has_tail : (seg.unit_begin + seg.t_end < my_end));
    }

    __device__ __forceinline__ PrefillSegment next_segment(unsigned wave_rem, const PrefillSegment& seg,
                                                           bool has_next) {
        if (wave_rem > 1u) {
            return wave_seg(wm[1] - wave_rem + 1u);
        }
        if (wave_rem == 1u) {
            return has_tail ? segment_at(my_begin) : seg;
        }
        return segment_at(has_next ? seg.unit_begin + seg.t_end : seg.begin);
    }

    // End of the guaranteed-unbiased, full, in-cache prefix `[seg.t_begin, fast_end)` for
    // global attention (`window == 0`, `cache_end == start + rows`). Leaves at least the
    // last tile for the general tail loop so the fast loop needs zero `last_tile` checks.
    __device__ __forceinline__ unsigned fast_end_of(const PrefillSegment& g) const {
        if (window != 0 || g.range.lo != 0 || g.t_end <= g.t_begin + 1) {
            return g.t_begin;
        }
        const int max_unbiased = int(start + g.range.r_lo) - int(extent);
        if (max_unbiased < kPrefillKeys - 1) {
            return g.t_begin;
        }
        const unsigned fast_tiles = unsigned(max_unbiased - (kPrefillKeys - 1)) / kPrefillKeys + 1u;
        const unsigned lim = min(min(g.t_end - 1u, g.range.a_tiles), fast_tiles);
        return lim > g.t_begin ? lim : g.t_begin;
    }
};

template <class F>
struct alignas(16) PrefillWsShared {
    static constexpr int kRows = 16 * kWsConsumerWarps;
#if SIPHON_SM89
    static constexpr int kStages = 3;
    static constexpr int kKBytes = kPrefillKeys * kHeadDim;
    static constexpr int kRawBytes =
        F::kFp4 ? kPrefillKeys * (kFp4HeadBytes + F::kFp4Scales) : kPrefillKeys * kHeadDim;
    static constexpr int kKStageBytes = F::kFp4 ? kRawBytes : 16;
    static constexpr int kVtBytes = kPrefillKeys * kHeadDim;
    alignas(16) uint8_t k_ring[kStages][kKBytes];
    alignas(16) uint8_t vt_ring[kStages][kVtBytes];
    alignas(16) uint8_t v_stage[2][kRawBytes];
    alignas(16) uint8_t k_stage[2][kKStageBytes];
#else
    static constexpr int kStages = F::kFp4 ? 4 : 3;
    static constexpr int kKBytes =
        F::kFp4 ? kPrefillKeys * (kFp4HeadBytes + F::kFp4Scales) : kPrefillKeys * kHeadDim;
    static constexpr int kVtBytes = kPrefillKeys * kHeadDim;
    alignas(16) uint8_t k_ring[kStages][kKBytes];
    alignas(16) uint8_t vt_ring[kStages][kVtBytes];
    alignas(16) uint8_t v_stage[2][kKBytes];
#endif
    alignas(16) __nv_bfloat16 bias[kRows * kBiasStride];
    alignas(8) uint64_t tile_ready[kStages];
    alignas(8) uint64_t slot_done[kStages];
    unsigned tiles[kPrefillMaxBlocks + 1];
    unsigned wm[8];
#if SIPHON_SM89
    // CTA-uniform consumer schedule & current segment kept in SMEM on sm_89 so the
    // 12-warp consumer frees ~30 registers/thread and avoids spilling inside tile loops.
    PrefillWsSched c_sched;
    PrefillSegment c_seg;
    unsigned c_wave_rem;
    // 1 KiB E2M1_mag * E4M3_scale -> E4M3 LUT for sm_89 FP4 producer decode.
    alignas(8) uint2 fp4_lut[F::kFp4 ? 128 : 1];
#endif
    bool last;
};

template <class F>
__device__ __forceinline__ void prefill_ws_producer(const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                                                 const uint8_t* k_cache, const uint8_t* v_cache, unsigned start,
                                                 unsigned rows, unsigned slots, unsigned window, unsigned extent,
                                                 unsigned input_keys) {
#if !SIPHON_SM89
    asm volatile("setmaxnreg.dec.sync.aligned.u32 88;" ::: "memory");
#endif
    using Shared = PrefillWsShared<F>;
    constexpr int kStages = Shared::kStages;
    constexpr bool kMma8 = IsFp8Mma<F>::value;
    constexpr bool kMma4 = IsFp4Mma<F>::value;
    constexpr int kPThreads = kWsProducerWarps * 32;
    extern __shared__ __align__(16) unsigned char prefill_smem[];
    Shared& sm = *reinterpret_cast<Shared*>(prefill_smem);

    const int p_tid = int(threadIdx.x) - kWsConsumerWarps * 32;
    const int p_warp = p_tid >> 5;
    const int lane = p_tid & 31;

    PrefillWsSched sched = {};
    sched.init(sm.tiles, sm.wm, start, rows, slots, window, extent, input_keys);

    // Fast global in-cache full-tile load (zero wrap/valid/input branches).
    auto issue_load_fast = [&](int kv_head, unsigned p0, uint8_t* k_dst, uint8_t* v_dst) {
        if constexpr (F::kFp4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            constexpr int kChunks = kFp4HeadBytes / 16;
            const int chunk = p_tid % kChunks;
#pragma unroll
            for (int row = p_tid / kChunks; row < kPrefillKeys; row += kPThreads / kChunks) {
                const unsigned slot = p0 + row;
                const size_t offset = fp4_data_f<F>(slot, kv_head) + chunk * 16;
                const int dst_off = k4_offset(row, chunk);
                copy_async16(&k_dst[dst_off], k_cache + offset, true);
                copy_async16(&v_dst[dst_off], v_cache + offset, true);
                if (chunk == 0) {
                    copy_async_scales<F::kFp4Scales>(&k_dst[kScalesAt + row * F::kFp4Scales],
                                                     k_cache + fp4_scales_f<F>(slot, kv_head), true);
                } else if (chunk == 1) {
                    copy_async_scales<F::kFp4Scales>(&v_dst[kScalesAt + row * F::kFp4Scales],
                                                     v_cache + fp4_scales_f<F>(slot, kv_head), true);
                }
            }
        } else {
            constexpr int kChunks = kHeadDim / 16;
            const int chunk = p_tid % kChunks;
#pragma unroll
            for (int row = p_tid / kChunks; row < kPrefillKeys; row += kPThreads / kChunks) {
                const size_t offset = size_t(p0 + row) * kKvRow + kv_head * kHeadDim + chunk * 16;
                copy_async16(&k_dst[k8_offset(row, chunk)], k_cache + offset, true);
                copy_async16(&v_dst[v8_offset(row, chunk)], v_cache + offset, true);
            }
        }
        copy_async_commit();
    };

    auto issue_load = [&](const PrefillSegment& g, const PrefillTile& tile, uint8_t* k_dst, uint8_t* v_dst) {
        const unsigned first = tile.input ? tile.p0 - start : tile.p0 % slots;
        const unsigned wrap = tile.input ? 0xffffffffu : slots;
        if constexpr (F::kFp4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            if (tile.input) {
                if constexpr (F::kFp4Group == 32) {
                    auto pack_group32 = [](const __nv_bfloat16* src, uint8_t& scale) {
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
                    };
#pragma unroll
                    for (int i = p_tid; i < kPrefillKeys * F::kFp4Scales; i += kPThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint4 kd = make_uint4(0, 0, 0, 0);
                        uint4 vd = make_uint4(0, 0, 0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 32;
                            kd = pack_group32(k_in + offset, ks);
                            vd = pack_group32(v_in + offset, vs);
                        }
                        const int dst_off = k4_offset(row, group);
                        *reinterpret_cast<uint4*>(&k_dst[dst_off]) = kd;
                        *reinterpret_cast<uint4*>(&v_dst[dst_off]) = vd;
                        k_dst[kScalesAt + row * F::kFp4Scales + group] = ks;
                        v_dst[kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                } else {
                    auto pack_group = [](const __nv_bfloat16* src, uint8_t& scale) {
                        float lo[8], hi[8], vals[16];
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src), lo);
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), hi);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] = lo[i];
                            vals[8 + i] = hi[i];
                        }
                        return fp4_group(vals, scale);
                    };
#pragma unroll
                    for (int i = p_tid; i < kPrefillKeys * F::kFp4Scales; i += kPThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint2 kd = make_uint2(0, 0);
                        uint2 vd = make_uint2(0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 16;
                            kd = pack_group(k_in + offset, ks);
                            vd = pack_group(v_in + offset, vs);
                        }
                        const int dst_off = k4_offset(row, group / 2) + (group % 2) * 8;
                        *reinterpret_cast<uint2*>(&k_dst[dst_off]) = kd;
                        *reinterpret_cast<uint2*>(&v_dst[dst_off]) = vd;
                        k_dst[kScalesAt + row * F::kFp4Scales + group] = ks;
                        v_dst[kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                }
            } else {
                constexpr int kChunks = kFp4HeadBytes / 16;
                const int chunk = p_tid % kChunks;
#pragma unroll
                for (int row = p_tid / kChunks; row < kPrefillKeys; row += kPThreads / kChunks) {
                    const bool valid = tile.p0 + row < tile.end;
                    unsigned source = first + row;
                    source = source >= wrap ? source - wrap : source;
                    const unsigned slot = valid ? source : 0;
                    const size_t offset = fp4_data_f<F>(slot, g.kv_head) + chunk * 16;
                    const int dst_off = k4_offset(row, chunk);
                    copy_async16(&k_dst[dst_off], k_cache + offset, valid);
                    copy_async16(&v_dst[dst_off], v_cache + offset, valid);
                    if (chunk == 0) {
                        const size_t scales = fp4_scales_f<F>(slot, g.kv_head);
                        copy_async_scales<F::kFp4Scales>(&k_dst[kScalesAt + row * F::kFp4Scales], k_cache + scales,
                                                         valid);
                    } else if (chunk == 1) {
                        const size_t scales = fp4_scales_f<F>(slot, g.kv_head);
                        copy_async_scales<F::kFp4Scales>(&v_dst[kScalesAt + row * F::kFp4Scales], v_cache + scales,
                                                         valid);
                    }
                }
            }
        } else {
            constexpr int kChunks = kHeadDim / 16;
            const int chunk = p_tid % kChunks;
            const uint8_t* k_src = tile.input ? reinterpret_cast<const uint8_t*>(k_in) : k_cache;
            const uint8_t* v_src = tile.input ? reinterpret_cast<const uint8_t*>(v_in) : v_cache;
#pragma unroll
            for (int row = p_tid / kChunks; row < kPrefillKeys; row += kPThreads / kChunks) {
                const bool valid = tile.p0 + row < tile.end;
                unsigned source = first + row;
                source = source >= wrap ? source - wrap : source;
                if (tile.input && input_keys == 1) {
                    uint4 kk = make_uint4(0, 0, 0, 0);
                    uint4 vv = make_uint4(0, 0, 0, 0);
                    if (valid) {
                        const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                        auto pack16 = [](const __nv_bfloat16* src) {
                            float a[8], b[8];
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src), a);
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), b);
                            return make_uint4(pack_e4m3x4(a[0], a[1], a[2], a[3]),
                                              pack_e4m3x4(a[4], a[5], a[6], a[7]),
                                              pack_e4m3x4(b[0], b[1], b[2], b[3]),
                                              pack_e4m3x4(b[4], b[5], b[6], b[7]));
                        };
                        kk = pack16(k_in + offset);
                        vv = pack16(v_in + offset);
                    }
                    *reinterpret_cast<uint4*>(&k_dst[k8_offset(row, chunk)]) = kk;
                    *reinterpret_cast<uint4*>(&v_dst[v8_offset(row, chunk)]) = vv;
                } else {
                    const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                    copy_async16(&k_dst[k8_offset(row, chunk)], k_src + offset, valid);
                    copy_async16(&v_dst[v8_offset(row, chunk)], v_src + offset, valid);
                }
            }
        }
        copy_async_commit();
    };

    auto prepare_vt_128 = [&](const uint8_t* v_src, uint8_t* vt_dst) {
        if constexpr (kMma8) {
            const int t_lane = lane % 4;
            const int base_key = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 2 * t_lane;
            const int position = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 4 * t_lane;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int quad = 2 * (p_warp + kWsProducerWarps * it) + lane / 16;
                uint32_t w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = base_key + 8 * (j / 2) + j % 2;
                    w[j] = *reinterpret_cast<const uint32_t*>(&v_src[v8_offset(key, quad / 4) + 4 * (quad % 4)]);
                }
                const uint32_t t0 = prmt(w[0], w[1], 0x5140u);
                const uint32_t t1 = prmt(w[2], w[3], 0x5140u);
                const uint32_t t2 = prmt(w[0], w[1], 0x7362u);
                const uint32_t t3 = prmt(w[2], w[3], 0x7362u);
                const uint32_t out4[4] = {prmt(t0, t1, 0x5410u), prmt(t0, t1, 0x7632u), prmt(t2, t3, 0x5410u),
                                          prmt(t2, t3, 0x7632u)};
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int dim = 4 * quad + d;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(dim, position / 16) + position % 16) = out4[d];
                }
            }
        } else if constexpr (kMma4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            const int unit = p_warp;
            const int t_lane = lane & 3;
            const int half_unit = (lane >> 2) & 1;
            const int odd = (lane >> 3) & 1;
            const int h_half = (lane >> 4) & 1;
            const int group = (F::kFp4Group == 16) ? (2 * unit + half_unit) : unit;
            const int sub_vt = 4 * t_lane;
            const int base_dim0 = 32 * unit + 16 * half_unit + 8 * odd;
            const int key0_a = 16 * h_half + 2 * t_lane + odd;
            const int key1_a = key0_a + 8;
            const int key0_b = 32 + key0_a;
            const int key1_b = 32 + key1_a;
            // Prefetch both halves' LDS upfront to overlap LDS latency with ALU/FMA decode.
            uint2 raw0 = *reinterpret_cast<const uint2*>(&v_src[k4_offset(key0_a, unit) + 8 * half_unit]);
            uint2 raw1 = *reinterpret_cast<const uint2*>(&v_src[k4_offset(key1_a, unit) + 8 * half_unit]);
            uint32_t s0 = v_src[kScalesAt + key0_a * F::kFp4Scales + group];
            uint32_t s1 = v_src[kScalesAt + key1_a * F::kFp4Scales + group];
            const uint2 next_raw0 = *reinterpret_cast<const uint2*>(&v_src[k4_offset(key0_b, unit) + 8 * half_unit]);
            const uint2 next_raw1 = *reinterpret_cast<const uint2*>(&v_src[k4_offset(key1_b, unit) + 8 * half_unit]);
            const uint32_t next_s0 = v_src[kScalesAt + key0_b * F::kFp4Scales + group];
            const uint32_t next_s1 = v_src[kScalesAt + key1_b * F::kFp4Scales + group];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                if (kk == 1) {
                    raw0 = next_raw0;
                    raw1 = next_raw1;
                    s0 = next_s0;
                    s1 = next_s1;
                }
#if SIPHON_SM89
                const uint2 lut0 = sm.fp4_lut[s0 & 0x7fu];
                const uint2 lut1 = sm.fp4_lut[s1 & 0x7fu];

                uint32_t e0[4], e1[4];
                e2m1x8_scale_to_e4m3x8_lut_sm89(raw0.x, lut0, e0[0], e0[1]);
                e2m1x8_scale_to_e4m3x8_lut_sm89(raw0.y, lut0, e0[2], e0[3]);
                e2m1x8_scale_to_e4m3x8_lut_sm89(raw1.x, lut1, e1[0], e1[1]);
                e2m1x8_scale_to_e4m3x8_lut_sm89(raw1.y, lut1, e1[2], e1[3]);
#else
                const __half2 sc01 =
                    __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(s0 | (s1 << 8)), __NV_E4M3));
                const __half2 sc0 = __low2half2(sc01);
                const __half2 sc1 = __high2half2(sc01);

                uint32_t e0[4], e1[4];
                {
                    uint32_t h[4];
                    e2m1x8_to_f16x8(raw0.x, h);
                    e0[0] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc0), hmul2_bits(h[1], sc0));
                    e0[1] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc0), hmul2_bits(h[3], sc0));
                    e2m1x8_to_f16x8(raw0.y, h);
                    e0[2] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc0), hmul2_bits(h[1], sc0));
                    e0[3] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc0), hmul2_bits(h[3], sc0));
                    e2m1x8_to_f16x8(raw1.x, h);
                    e1[0] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc1), hmul2_bits(h[1], sc1));
                    e1[1] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc1), hmul2_bits(h[3], sc1));
                    e2m1x8_to_f16x8(raw1.y, h);
                    e1[2] = f16x4_to_e4m3x4(hmul2_bits(h[0], sc1), hmul2_bits(h[1], sc1));
                    e1[3] = f16x4_to_e4m3x4(hmul2_bits(h[2], sc1), hmul2_bits(h[3], sc1));
                }
#endif

                const uint32_t r0_a = __shfl_xor_sync(0xffffffffu, odd ? e0[0] : e0[2], 8);
                const uint32_t r0_b = __shfl_xor_sync(0xffffffffu, odd ? e0[1] : e0[3], 8);
                const uint32_t r1_a = __shfl_xor_sync(0xffffffffu, odd ? e1[0] : e1[2], 8);
                const uint32_t r1_b = __shfl_xor_sync(0xffffffffu, odd ? e1[1] : e1[3], 8);

                const uint32_t qa_k[4] = {odd ? r0_a : e0[0], odd ? e0[2] : r0_a, odd ? r1_a : e1[0],
                                          odd ? e1[2] : r1_a};
                const uint32_t qb_k[4] = {odd ? r0_b : e0[1], odd ? e0[3] : r0_b, odd ? r1_b : e1[1],
                                          odd ? e1[3] : r1_b};

                const int unit_vt = 2 * kk + h_half;
#pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const int qi = iter ^ half_unit;
                    const uint32_t w0 = qi == 0 ? qa_k[0] : qb_k[0];
                    const uint32_t w1 = qi == 0 ? qa_k[1] : qb_k[1];
                    const uint32_t w2 = qi == 0 ? qa_k[2] : qb_k[2];
                    const uint32_t w3 = qi == 0 ? qa_k[3] : qb_k[3];
                    const uint32_t t0 = prmt(w0, w1, 0x5140u);
                    const uint32_t t1 = prmt(w2, w3, 0x5140u);
                    const uint32_t t2 = prmt(w0, w1, 0x7362u);
                    const uint32_t t3 = prmt(w2, w3, 0x7362u);
                    const uint32_t o0 = prmt(t0, t1, 0x5410u);
                    const uint32_t o1 = prmt(t0, t1, 0x7632u);
                    const uint32_t o2 = prmt(t2, t3, 0x5410u);
                    const uint32_t o3 = prmt(t2, t3, 0x7632u);
                    const int bdim = base_dim0 + 4 * qi;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + odd, unit_vt) + sub_vt) = odd ? o1 : o0;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (1 ^ odd), unit_vt) + sub_vt) =
                        odd ? o0 : o1;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (2 ^ odd), unit_vt) + sub_vt) =
                        odd ? o3 : o2;
                    *reinterpret_cast<uint32_t*>(vt_dst + vt_offset(bdim + (3 ^ odd), unit_vt) + sub_vt) =
                        odd ? o2 : o3;
                }
            }
        }
    };

#if SIPHON_SM89
    // On sm_89, decode staged NVFP4 keys (`k_stage`, swizzled with `k4_offset`) into swizzled
    // `[64, 128]` E4M3 (`k_ring`, swizzled with `k8_offset`) across the 4 producer warps via the
    // 1 KiB SMEM PRMT LUT (zero software FP8 conversions, zero HMUL2, zero branches).
    auto decode_k_128 = [&](const uint8_t* k_src, uint8_t* k_dst) {
        if constexpr (F::kFp4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            const int row0 = p_tid >> 2;
            const int row1 = row0 + 32;
            const int chunk = p_tid & 3;
            const uint4 raw0 = *reinterpret_cast<const uint4*>(&k_src[k4_offset(row0, chunk)]);
            const uint4 raw1 = *reinterpret_cast<const uint4*>(&k_src[k4_offset(row1, chunk)]);
            if constexpr (F::kFp4Group == 32) {
                const uint2 lut[2] = {
                    sm.fp4_lut[k_src[kScalesAt + row0 * F::kFp4Scales + chunk] & 0x7fu],
                    sm.fp4_lut[k_src[kScalesAt + row1 * F::kFp4Scales + chunk] & 0x7fu],
                };
                const uint4 raws[2] = {raw0, raw1};
                const int rows_k[2] = {row0, row1};
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].x, lut[it], e0, e1);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].y, lut[it], e2, e3);
                    *reinterpret_cast<uint4*>(&k_dst[k8_offset(rows_k[it], 2 * chunk)]) = make_uint4(e0, e1, e2, e3);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].z, lut[it], e4, e5);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].w, lut[it], e6, e7);
                    *reinterpret_cast<uint4*>(&k_dst[k8_offset(rows_k[it], 2 * chunk + 1)]) =
                        make_uint4(e4, e5, e6, e7);
                }
            } else {
                const uint4 raws[2] = {raw0, raw1};
                const int rows_k[2] = {row0, row1};
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint16_t sp = *reinterpret_cast<const uint16_t*>(
                        &k_src[kScalesAt + rows_k[it] * F::kFp4Scales + 2 * chunk]);
                    const uint2 lut0 = sm.fp4_lut[sp & 0x7fu];
                    const uint2 lut1 = sm.fp4_lut[(sp >> 8) & 0x7fu];
                    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].x, lut0, e0, e1);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].y, lut0, e2, e3);
                    *reinterpret_cast<uint4*>(&k_dst[k8_offset(rows_k[it], 2 * chunk)]) = make_uint4(e0, e1, e2, e3);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].z, lut1, e4, e5);
                    e2m1x8_scale_to_e4m3x8_lut_sm89(raws[it].w, lut1, e6, e7);
                    *reinterpret_cast<uint4*>(&k_dst[k8_offset(rows_k[it], 2 * chunk + 1)]) =
                        make_uint4(e4, e5, e6, e7);
                }
            }
        }
    };
#endif

    unsigned wave_rem = sm.wm[1];
    PrefillSegment seg = wave_rem > 0u ? sched.wave_seg(0) : sched.segment_at(sched.my_begin);
    int stage = 0;
    unsigned phase = 0u;
    int v_st = 0;
    unsigned tile_idx = 0u;

    constexpr bool kStageK = SIPHON_SM89 && F::kFp4;

    // Prologue: issue first tile's async load into stage 0 (or k_stage 0), v_stage 0.
    {
        const PrefillTile first = sched.tile_at(seg, seg.t_begin);
#if SIPHON_SM89
        uint8_t* first_k = kStageK ? sm.k_stage[0] : sm.k_ring[0];
#else
        uint8_t* first_k = sm.k_ring[0];
#endif
        issue_load(seg, first, first_k, sm.v_stage[0]);
    }

    for (;;) {
        const bool has_next = sched.has_next_seg(wave_rem, seg);
        const PrefillSegment next_seg = sched.next_segment(wave_rem, seg, has_next);
        const unsigned t_fast_end = sched.fast_end_of(seg);
        const int kv_head = seg.kv_head;
        for (unsigned t = seg.t_begin; t < t_fast_end; ++t) {
            const int n_stage = (stage + 1 == kStages) ? 0 : (stage + 1);
            const unsigned n_phase = (stage + 1 == kStages) ? (phase ^ 1u) : phase;
            if constexpr (!kStageK) {
                if (tile_idx + 1 >= unsigned(kStages)) {
                    ws_slot_done_wait(sm.slot_done, n_stage, n_phase ^ 1u);
                }
            }
#if SIPHON_SM89
            uint8_t* next_k = kStageK ? sm.k_stage[v_st ^ 1] : sm.k_ring[n_stage];
#else
            uint8_t* next_k = sm.k_ring[n_stage];
#endif
            if (t + 1 < t_fast_end) {
                issue_load_fast(kv_head, (t + 1) * kPrefillKeys, next_k, sm.v_stage[v_st ^ 1]);
            } else {
                const PrefillTile next = sched.tile_at(seg, t + 1);
                issue_load(seg, next, next_k, sm.v_stage[v_st ^ 1]);
            }
            copy_async_wait_one();
            bar_sync<4, kPThreads>();
            if constexpr (kStageK) {
                if (tile_idx >= unsigned(kStages)) {
                    ws_slot_done_wait(sm.slot_done, stage, phase ^ 1u);
                }
#if SIPHON_SM89
                decode_k_128(sm.k_stage[v_st], sm.k_ring[stage]);
#endif
            }
            prepare_vt_128(sm.v_stage[v_st], sm.vt_ring[stage]);
            ws_tile_ready_arrive(sm.tile_ready, stage);
            bar_sync<4, kPThreads>();
            if (++stage == kStages) {
                stage = 0;
                phase ^= 1u;
            }
            v_st ^= 1;
            ++tile_idx;
        }
        for (unsigned t = t_fast_end; t < seg.t_end; ++t) {
            const bool last_tile = t + 1 == seg.t_end;
            const bool more = !last_tile || has_next;
            if (more) {
                const int n_stage = (stage + 1 == kStages) ? 0 : (stage + 1);
                const unsigned n_phase = (stage + 1 == kStages) ? (phase ^ 1u) : phase;
                if constexpr (!kStageK) {
                    if (tile_idx + 1 >= unsigned(kStages)) {
                        ws_slot_done_wait(sm.slot_done, n_stage, n_phase ^ 1u);
                    }
                }
                const PrefillSegment& next_owner = last_tile ? next_seg : seg;
                const PrefillTile next = sched.tile_at(next_owner, last_tile ? next_seg.t_begin : t + 1);
#if SIPHON_SM89
                uint8_t* next_k = kStageK ? sm.k_stage[v_st ^ 1] : sm.k_ring[n_stage];
#else
                uint8_t* next_k = sm.k_ring[n_stage];
#endif
                issue_load(next_owner, next, next_k, sm.v_stage[v_st ^ 1]);
                copy_async_wait_one();
            } else {
                copy_async_wait_all();
            }
            bar_sync<4, kPThreads>();
            if constexpr (kStageK) {
                if (tile_idx >= unsigned(kStages)) {
                    ws_slot_done_wait(sm.slot_done, stage, phase ^ 1u);
                }
#if SIPHON_SM89
                decode_k_128(sm.k_stage[v_st], sm.k_ring[stage]);
#endif
            }
            prepare_vt_128(sm.v_stage[v_st], sm.vt_ring[stage]);
            ws_tile_ready_arrive(sm.tile_ready, stage);
            bar_sync<4, kPThreads>();
            if (++stage == kStages) {
                stage = 0;
                phase ^= 1u;
            }
            v_st ^= 1;
            ++tile_idx;
        }
        if (!has_next) {
            break;
        }
        if (wave_rem > 0u) {
            --wave_rem;
        }
        seg = next_seg;
    }
}

template <class F>
__device__ __forceinline__ void prefill_ws_consumer(const __nv_bfloat16* q, const __nv_bfloat16* bias,
                                                 const __nv_bfloat16* sinks, float* partials, unsigned* counters,
                                                 __nv_bfloat16* out, unsigned start, unsigned rows, unsigned slots,
                                                 unsigned window, unsigned extent, unsigned input_keys, float scale,
                                                 const __nv_bfloat16* rel_table_t) {
#if !SIPHON_SM89
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
#endif
    using Shared = PrefillWsShared<F>;
    constexpr int kStages = Shared::kStages;
    constexpr bool kMma8 = IsFp8Mma<F>::value;
    constexpr bool kMma4 = IsFp4Mma<F>::value;
    (void)kMma8;
    constexpr int kCThreads = kWsConsumerWarps * 32;
    constexpr int kRows = Shared::kRows;
    constexpr int kSlot = kRows * (kHeadDim + 2);
#if SIPHON_SM89
    // On sm_89, P V runs on Ada's 660 TF/s F16-acc FP8 MMA (2x throughput of F32-acc).
    // Each 32-key half-tile's weights are normalized to sum to 128 in E4M3:
    //   - 100% overflow-proof: |sum_{32} p_j * v_j| <= 128 * 448 = 57,344 < 65,504;
    //   - full E4M3 precision down to 2^-16 of the half-tile mass for both peaked and
    //     diffuse attention, plus F32 `tscale` on off-peak tiles.
    constexpr float kPScaleLog2Ws = 0.f;
    constexpr float kPScaleWs = 1.f;
#else
    constexpr float kPScaleLog2Ws = kPScaleLog2Fp8;
    constexpr float kPScaleWs = kPScaleFp8;
#endif
    extern __shared__ __align__(16) unsigned char prefill_smem[];
    Shared& sm = *reinterpret_cast<Shared*>(prefill_smem);

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int wg = warp >> 2;
    (void)wg;

#if SIPHON_SM89
    PrefillWsSched& sched = sm.c_sched;
    if (threadIdx.x == 0) {
        sched.init(sm.tiles, sm.wm, start, rows, slots, window, extent, input_keys);
        sm.c_wave_rem = sm.wm[1];
        sm.c_seg = sm.c_wave_rem > 0u ? sched.wave_seg(0) : sched.segment_at(sched.my_begin);
    }
    bar_sync<0, kCThreads>();
    PrefillSegment& seg = sm.c_seg;
    const unsigned total_m = rows * kGroup;
#else
    PrefillWsSched sched = {};
    sched.init(sm.tiles, sm.wm, start, rows, slots, window, extent, input_keys);
    const unsigned total_m = sched.total_m;
#endif
    const float score_scale = scale * kLog2e;

    uint32_t ra[4];
    auto load_rel = [&](const PrefillSegment& g) {
        const int row_g = lane / 4;
        const int col_t = lane % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + row_g + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* r_row = bias + head * kRelDim + 2 * col_t;
            ra[i] = valid ? *reinterpret_cast<const uint32_t*>(r_row) : 0u;
            ra[2 + i] = valid ? *reinterpret_cast<const uint32_t*>(r_row + 8) : 0u;
        }
    };
    auto compute_bias = [&](const PrefillSegment& g, const PrefillTile& tile) {
        const int row_g = lane / 4;
        const int col_t = lane % 4;
        const unsigned m0 = g.block_m * kRows;
        const int d0 = int(start + (m0 + warp * 16) / kGroup) - int(tile.p0 + kPrefillKeys - 1);
#pragma unroll
        for (int c = 0; c < kBiasChunks; ++c) {
            const int col = d0 + 8 * c + row_g;
            const bool valid = col >= 0 && col < int(extent);
            const __nv_bfloat16* t_row = rel_table_t + size_t(valid ? col : 0) * kRelDim + 2 * col_t;
            const uint32_t b0 = valid ? *reinterpret_cast<const uint32_t*>(t_row) : 0u;
            const uint32_t b1 = valid ? *reinterpret_cast<const uint32_t*>(t_row + 8) : 0u;
            float bc[4] = {};
            mma_bf16(bc, ra, b0, b1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.bias[(warp * 16 + row_g) * kBiasStride + 8 * c + 2 * col_t]) =
                __floats2bfloat162_rn(bc[0], bc[1]);
            *reinterpret_cast<__nv_bfloat162*>(&sm.bias[(warp * 16 + row_g + 8) * kBiasStride + 8 * c + 2 * col_t]) =
                __floats2bfloat162_rn(bc[2], bc[3]);
        }
        __syncwarp();
    };
    auto load_bias = [&](const PrefillSegment& g, const PrefillTile& tile) {
        const unsigned m0 = g.block_m * kRows;
        const int top = int(tile.p0) + kPrefillKeys - 1;
#pragma unroll
        for (int i = lane; i < 16 * kBiasChunks; i += 32) {
            const int row = warp * 16 + i / kBiasChunks;
            const int c = i % kBiasChunks;
            const unsigned mg = m0 + row;
            const unsigned r = mg / kGroup;
            const int chunk = ((int(start + r) - top) >> 3) + c;
            const bool valid = mg < total_m && chunk >= 0 && (chunk + 1) * 8 <= int(extent);
            const __nv_bfloat16* src =
                bias + (size_t(r) * kHeads + g.kv_head * kGroup + mg % kGroup) * extent + chunk * 8;
            copy_async16(&sm.bias[row * kBiasStride + c * 8], valid ? src : bias, valid);
        }
        copy_async_commit();
    };

#if SIPHON_SM89
    uint32_t qa8[kHeadDim / 32][4];
    float q_outer[2] = {1.f, 1.f};

    // Two-pass L1-cached Q load avoids holding a 32-float staging array in registers
    // so the 12-warp sm_89 kernel stays within 168 regs/thread with zero spills.
    auto load_q = [&](const PrefillSegment& g) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
            float amax = 0.f;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            // Scale Q per row to [-1.75, 1.75] (= 448 * 2^-8, exact power-of-2 shift of 448
            // so normal E4M3 mantissas match mxfp8_queries bit-for-bit). Accumulating 2 k-steps
            // (64 dims) per F16-acc MMA is 100% overflow-proof (64 * 1.75 * 448 = 50,176 < 65,504).
            const float sc = __fmul_rn(amax, 1.f / 1.75f);
            const float inv = amax > 0.f ? __fdiv_rn(1.75f, amax) : 0.f;
            q_outer[i] = sc;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
                qa8[s][i] = pack_e4m3x4(lo4[0] * inv, lo4[1] * inv, lo4[2] * inv, lo4[3] * inv);
                qa8[s][2 + i] = pack_e4m3x4(hi4[0] * inv, hi4[1] * inv, hi4[2] * inv, hi4[3] * inv);
            }
        }
    };
#else
    uint32_t qa8[kMma8 ? kHeadDim / 32 : 1][4];
    uint32_t qs[kMma8 ? kHeadDim / 32 : 1];
    uint32_t qa4[kMma4 ? kHeadDim / 64 : 1][4];
    uint32_t qs4[kMma4 ? kHeadDim / 64 : 1];
    float q_outer[2] = {1.f, 1.f};

    auto load_q = [&](const PrefillSegment& g) {
        if constexpr (kMma4) {
            uint32_t scale_packed[2][kHeadDim / 64];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
                const bool valid = mg < total_m;
                const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
                const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 8;
                float x[2][2][8];
                float gmax[2][2];
                float row_amax = 0.f;
#pragma unroll
                for (int ks = 0; ks < kHeadDim / 64; ++ks) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 raw =
                            valid ? *reinterpret_cast<const uint4*>(row + 64 * ks + 32 * h) : make_uint4(0, 0, 0, 0);
                        unpack_bf16x8(raw, x[ks][h]);
                        float am = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            am = fmaxf(am, fabsf(x[ks][h][j]));
                        }
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        gmax[ks][h] = am;
                        row_amax = fmaxf(row_amax, am);
                    }
                }
                row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 2));
                const float enc = row_amax > 0.f ? fminf(__fdiv_rn(1536.f, row_amax), 1e35f) : 0.f;
                q_outer[i] = enc > 0.f ? __fdiv_rn(1.f, enc) : 0.f;
#pragma unroll
                for (int ks = 0; ks < kHeadDim / 64; ++ks) {
                    uint8_t sc[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        sc[h] = fp4_scale_of(gmax[ks][h] * enc);
                        const float sv = e4m3_value(sc[h]);
                        const float inv = sv == 0.f ? 0.f : __fdiv_rn(enc, sv);
                        float scaled[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scaled[j] = x[ks][h][j] * inv;
                        }
                        qa4[ks][2 * h + i] = pack_e2m1x8(scaled);
                    }
                    const uint32_t s0 = sc[0];
                    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
                    const uint32_t s2 = sc[1];
                    const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s2, 2);
                    scale_packed[i][ks] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
#pragma unroll
            for (int ks = 0; ks < kHeadDim / 64; ++ks) {
                qs4[ks] = (lane & 1) ? scale_packed[1][ks] : scale_packed[0][ks];
            }
        } else {
            uint32_t scale_q[2][kHeadDim / 32];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
                const bool valid = mg < total_m;
                const size_t head = size_t(valid ? mg / kGroup : 0) * kHeads + g.kv_head * kGroup + mg % kGroup;
                const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
#pragma unroll
                for (int s = 0; s < kHeadDim / 32; ++s) {
                    float x[8], lo4[4], hi4[4];
                    unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                    unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
                    float amax = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        x[j] = lo4[j];
                        x[4 + j] = hi4[j];
                        amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float raw = __fmul_rn(amax, 1.f / 448.f);
                    const int exponent = max(((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23, 1);
                    const float inverse = __int_as_float((254 - exponent) << 23);
                    scale_q[i][s] = unsigned(exponent);
                    qa8[s][i] = pack_e4m3x4(x[0] * inverse, x[1] * inverse, x[2] * inverse, x[3] * inverse);
                    qa8[s][2 + i] = pack_e4m3x4(x[4] * inverse, x[5] * inverse, x[6] * inverse, x[7] * inverse);
                }
            }
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                qs[s] = lane & 1 ? scale_q[1][s] : scale_q[0][s];
            }
        }
    };
#endif

#if !SIPHON_SM89
    unsigned wave_rem = sm.wm[1];
    PrefillSegment seg = wave_rem > 0u ? sched.wave_seg(0) : sched.segment_at(sched.my_begin);
    load_q(seg);
    bool stagger_ready = true;
#endif
    int stage = 0;
    unsigned phase = 0u;

    for (;;) {
#if SIPHON_SM89
        load_q(seg);
        const bool has_next = sched.has_next_seg(sm.c_wave_rem, seg);
#else
        const bool has_next = sched.has_next_seg(wave_rem, seg);
        const PrefillSegment next_seg = sched.next_segment(wave_rem, seg, has_next);
#endif
        const unsigned m0 = seg.block_m * kRows;
        const int kv_head = seg.kv_head;
        if (rel_table_t != nullptr) {
            load_rel(seg);
        }

        int local[2];
        bool valid_row[2];
        unsigned position[2];
#if !SIPHON_SM89
        size_t row_head[2];
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            local[i] = warp * 16 + lane / 4 + 8 * i;
            const unsigned mg = m0 + local[i];
            valid_row[i] = mg < total_m;
            const unsigned r = valid_row[i] ? mg / kGroup : 0;
            position[i] = start + r;
#if !SIPHON_SM89
            row_head[i] = size_t(r) * kHeads + kv_head * kGroup + mg % kGroup;
#endif
        }

        float m[2];
        float l[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            m[i] = -FLT_MAX;
            l[i] = 0.f;
            if (seg.t_begin == 0) {
#if SIPHON_SM89
                const unsigned mg = m0 + local[i];
                const unsigned r = valid_row[i] ? mg / kGroup : 0;
                const size_t rh = size_t(r) * kHeads + kv_head * kGroup + mg % kGroup;
                m[i] = valid_row[i] ? __bfloat162float(sinks[rh]) * kLog2e : 0.f;
                l[i] = kPScaleWs;
#else
                m[i] = valid_row[i] ? __bfloat162float(sinks[row_head[i]]) * kLog2e : 0.f;
                l[i] = lane % 4 == 0 ? kPScaleWs : 0.f;
#endif
            }
        }
        float o[kHeadDim / 8][4] = {};
        constexpr bool kHasQOuter = kMma4 || SIPHON_SM89;
        const float row_score_scale[2] = {
            kHasQOuter ? score_scale * q_outer[0] : score_scale,
            kHasQOuter ? score_scale * q_outer[1] : score_scale,
        };

        const int sub_lane = (lane & 7) + 8 * (lane >> 4);
        const int k_bit = (lane >> 3) & 1;

        auto run_qk = [&](float (&s)[kPrefillKeys / 8][4], int st) {
#if !SIPHON_SM89
            if constexpr (kMma4) {
                const uint8_t* keys4 = sm.k_ring[st];
                constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
                const int g = lane / 4;
                const int tl = lane % 4;
                uint32_t b[2][4];
                ldmatrix_x4(b[0], keys4 + k4_offset(sub_lane, k_bit));
                uint32_t sb[kPrefillKeys / 8];
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
                    if constexpr (F::kFp4Group == 32) {
                        const uint32_t pair = *reinterpret_cast<const uint16_t*>(
                            keys4 + kScalesAt + (8 * n + g) * F::kFp4Scales + 2 * (tl & 1));
                        const uint32_t lo = pair & 0xffu;
                        const uint32_t hi = pair >> 8;
                        sb[n] = lo | (lo << 8) | (hi << 16) | (hi << 24);
                    } else {
                        sb[n] = *reinterpret_cast<const uint32_t*>(
                            keys4 + kScalesAt + (8 * n + g) * F::kFp4Scales + 4 * (tl & 1));
                    }
                }
#pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int cur = step & 1;
                    if (step + 1 < 8) {
                        const int n_ks = (step + 1) >> 2;
                        const int n_np = (step + 1) & 3;
                        ldmatrix_x4(b[cur ^ 1], keys4 + k4_offset(n_np * 16 + sub_lane, n_ks * 2 + k_bit));
                    }
                    const int np = step & 3;
                    if (step < 4) {
                        mma_fp4<0>(s[2 * np], qa4[0], b[cur][0], b[cur][1], qs4[0], sb[2 * np]);
                        mma_fp4<0>(s[2 * np + 1], qa4[0], b[cur][2], b[cur][3], qs4[0], sb[2 * np + 1]);
                    } else {
                        mma_fp4<1>(s[2 * np], qa4[1], b[cur][0], b[cur][1], qs4[1], sb[2 * np]);
                        mma_fp4<1>(s[2 * np + 1], qa4[1], b[cur][2], b[cur][3], qs4[1], sb[2 * np + 1]);
                    }
                }
            } else {
#endif
                const uint8_t* keys8 = sm.k_ring[st];
                constexpr int kNps = kPrefillKeys / 16;
                constexpr int kSteps = (kHeadDim / 32) * kNps;
                uint32_t b[2][4];
                ldmatrix_x4(b[0], keys8 + k8_offset(sub_lane, k_bit));
#if SIPHON_SM89
                uint32_t s16[kPrefillKeys / 8][2] = {};
#pragma unroll
                for (int step = 0; step < 8; ++step) {
                    const int cur = step & 1;
                    const int n_ks = (step + 1) / kNps;
                    const int n_np = (step + 1) % kNps;
                    ldmatrix_x4(b[cur ^ 1], keys8 + k8_offset(n_np * 16 + sub_lane, n_ks * 2 + k_bit));
                    const int ks = step / kNps;
                    const int np = step % kNps;
                    mma_fp8_f16(s16[2 * np], qa8[ks], b[cur][0], b[cur][1]);
                    mma_fp8_f16(s16[2 * np + 1], qa8[ks], b[cur][2], b[cur][3]);
                }
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s16[n][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s16[n][1]));
                    s[n][0] = f0.x;
                    s[n][1] = f0.y;
                    s[n][2] = f1.x;
                    s[n][3] = f1.y;
                    s16[n][0] = 0u;
                    s16[n][1] = 0u;
                }
#pragma unroll
                for (int step = 8; step < kSteps; ++step) {
                    const int cur = step & 1;
                    if (step + 1 < kSteps) {
                        const int n_ks = (step + 1) / kNps;
                        const int n_np = (step + 1) % kNps;
                        ldmatrix_x4(b[cur ^ 1], keys8 + k8_offset(n_np * 16 + sub_lane, n_ks * 2 + k_bit));
                    }
                    const int ks = step / kNps;
                    const int np = step % kNps;
                    mma_fp8_f16(s16[2 * np], qa8[ks], b[cur][0], b[cur][1]);
                    mma_fp8_f16(s16[2 * np + 1], qa8[ks], b[cur][2], b[cur][3]);
                }
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s16[n][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s16[n][1]));
                    s[n][0] += f0.x;
                    s[n][1] += f0.y;
                    s[n][2] += f1.x;
                    s[n][3] += f1.y;
                }
#else
#pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const int cur = step & 1;
                    if (step + 1 < kSteps) {
                        const int n_ks = (step + 1) / kNps;
                        const int n_np = (step + 1) % kNps;
                        ldmatrix_x4(b[cur ^ 1], keys8 + k8_offset(n_np * 16 + sub_lane, n_ks * 2 + k_bit));
                    }
                    const int ks = step / kNps;
                    const int np = step % kNps;
                    mma_fp8(s[2 * np], qa8[ks], b[cur][0], b[cur][1], qs[ks]);
                    mma_fp8(s[2 * np + 1], qa8[ks], b[cur][2], b[cur][3], qs[ks]);
                }
#endif
#if !SIPHON_SM89
            }
#endif
        };

#if SIPHON_SM89
        // Fused 64-key P V on Ada's 660 TF/s F16-acc FP8 MMA, 2-way unrolled across `dp`
        // (4 independent F16 accumulators d0a/d1a/d0b/d1b) so `pa1` never stalls on `pa0`'s
        // QMMA write latency even when WG0 and WG1 are staggered.
        auto pv_fused_f16 = [&](const uint32_t (&pa0)[4], const uint32_t (&pa1)[4], const uint8_t* vt_st,
                                float om0, float om1) {
            uint32_t vb0a[4], vb0b[4], vb1a[4], vb1b[4];
            ldmatrix_x4(vb0a, vt_st + vt_offset(sub_lane, k_bit));
            ldmatrix_x4(vb0b, vt_st + vt_offset(16 + sub_lane, k_bit));
            ldmatrix_x4(vb1a, vt_st + vt_offset(sub_lane, 2 + k_bit));
            ldmatrix_x4(vb1b, vt_st + vt_offset(16 + sub_lane, 2 + k_bit));
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int dp = 2 * pair;
                uint32_t d0a[2] = {0u, 0u};
                uint32_t d1a[2] = {0u, 0u};
                uint32_t d0b[2] = {0u, 0u};
                uint32_t d1b[2] = {0u, 0u};
                mma_fp8_f16(d0a, pa0, vb0a[0], vb0a[1]);
                mma_fp8_f16(d1a, pa0, vb0a[2], vb0a[3]);
                if (pair + 1 < 4) {
                    ldmatrix_x4(vb0a, vt_st + vt_offset((dp + 2) * 16 + sub_lane, k_bit));
                }
                mma_fp8_f16(d0b, pa0, vb0b[0], vb0b[1]);
                mma_fp8_f16(d1b, pa0, vb0b[2], vb0b[3]);
                if (pair + 1 < 4) {
                    ldmatrix_x4(vb0b, vt_st + vt_offset((dp + 3) * 16 + sub_lane, k_bit));
                }
                mma_fp8_f16(d0a, pa1, vb1a[0], vb1a[1]);
                mma_fp8_f16(d1a, pa1, vb1a[2], vb1a[3]);
                if (pair + 1 < 4) {
                    ldmatrix_x4(vb1a, vt_st + vt_offset((dp + 2) * 16 + sub_lane, 2 + k_bit));
                }
                mma_fp8_f16(d0b, pa1, vb1b[0], vb1b[1]);
                mma_fp8_f16(d1b, pa1, vb1b[2], vb1b[3]);
                if (pair + 1 < 4) {
                    ldmatrix_x4(vb1b, vt_st + vt_offset((dp + 3) * 16 + sub_lane, 2 + k_bit));
                }
                auto acc = [&](float (&dst)[4], const uint32_t (&d)[2]) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
                    dst[0] = fmaf(om0, f0.x, dst[0]);
                    dst[1] = fmaf(om0, f0.y, dst[1]);
                    dst[2] = fmaf(om1, f1.x, dst[2]);
                    dst[3] = fmaf(om1, f1.y, dst[3]);
                };
                acc(o[2 * dp], d0a);
                acc(o[2 * dp + 1], d1a);
                acc(o[2 * dp + 2], d0b);
                acc(o[2 * dp + 3], d1b);
            }
        };
#endif

        auto row_max8 = [](const float (&s)[kPrefillKeys / 8][4], int i) {
            const float a0 = fmaxf(s[0][2 * i], s[0][2 * i + 1]);
            const float a1 = fmaxf(s[1][2 * i], s[1][2 * i + 1]);
            const float a2 = fmaxf(s[2][2 * i], s[2][2 * i + 1]);
            const float a3 = fmaxf(s[3][2 * i], s[3][2 * i + 1]);
            const float a4 = fmaxf(s[4][2 * i], s[4][2 * i + 1]);
            const float a5 = fmaxf(s[5][2 * i], s[5][2 * i + 1]);
            const float a6 = fmaxf(s[6][2 * i], s[6][2 * i + 1]);
            const float a7 = fmaxf(s[7][2 * i], s[7][2 * i + 1]);
            return fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
        };

        const unsigned t_fast_end = sched.fast_end_of(seg);

        // Fast unbiased full-tile prefix loop: zero tile_at/bias/mask/last_tile branches.
        // - For kMma4 on sm_120a (4-stage ring): full software-pipelined loop deferring kk=1 of
        //   tile (t-1)'s P V into tile t; overlaps all 32 SFU exp2_ftz with 32 P V Tensor Core MMAs.
        // - For kMma8 (or all formats on sm_89, 3-stage ring): non-deferred loop with initial
        //   half-tile stagger so Producer always retains 2 free ring slots while overlapping
        //   second-half exp2+pack.
        constexpr bool kUseDeferredLoop = !SIPHON_SM89 && kMma4;
        if constexpr (kUseDeferredLoop) {
#if !SIPHON_SM89
            bool has_prev_pv = false;
            int prev_stage = 0;
            uint32_t pa1_prev[4] = {};
            for (unsigned t = seg.t_begin; t < t_fast_end; ++t) {
                ws_tile_ready_wait(sm.tile_ready, stage, phase, wg);
                float s[kPrefillKeys / 8][4] = {};
                run_qk(s, stage);

                float mx0 = row_max8(s, 0);
                float mx1 = row_max8(s, 1);
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                const float nm0 = fmaxf(m[0], mx0 * row_score_scale[0]);
                const float nm1 = fmaxf(m[1], mx1 * row_score_scale[1]);
                const float factor0 = exp2_ftz(m[0] - nm0);
                const float factor1 = exp2_ftz(m[1] - nm1);
                m[0] = nm0;
                m[1] = nm1;
                const float off0 = nm0 - kPScaleLog2Fp8;
                const float off1 = nm1 - kPScaleLog2Fp8;

                uint32_t vb[2][4];
                if (has_prev_pv) {
                    const uint8_t* prev_vt = sm.vt_ring[prev_stage];
                    ldmatrix_x4(vb[0], prev_vt + vt_offset(sub_lane, 2 + k_bit));
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        const int cur = dp & 1;
                        if (dp + 1 < 8) {
                            ldmatrix_x4(vb[cur ^ 1], prev_vt + vt_offset((dp + 1) * 16 + sub_lane, 2 + k_bit));
                        }
                        const int sn = dp >> 1;
                        if ((dp & 1) == 0) {
                            s[sn][0] = exp2_ftz(fmaf(s[sn][0], row_score_scale[0], -off0));
                            s[sn][1] = exp2_ftz(fmaf(s[sn][1], row_score_scale[0], -off0));
                        } else {
                            s[sn][2] = exp2_ftz(fmaf(s[sn][2], row_score_scale[1], -off1));
                            s[sn][3] = exp2_ftz(fmaf(s[sn][3], row_score_scale[1], -off1));
                        }
                        mma_fp8(o[2 * dp], pa1_prev, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                        mma_fp8(o[2 * dp + 1], pa1_prev, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
                    }
                    ws_slot_done_arrive(sm.slot_done, prev_stage);
                } else {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        s[n][0] = exp2_ftz(fmaf(s[n][0], row_score_scale[0], -off0));
                        s[n][1] = exp2_ftz(fmaf(s[n][1], row_score_scale[0], -off0));
                        s[n][2] = exp2_ftz(fmaf(s[n][2], row_score_scale[1], -off1));
                        s[n][3] = exp2_ftz(fmaf(s[n][3], row_score_scale[1], -off1));
                    }
                }

                if (!__all_sync(0xffffffffu, factor0 == 1.f)) {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        o[n][0] *= factor0;
                        o[n][1] *= factor0;
                    }
                }
                if (!__all_sync(0xffffffffu, factor1 == 1.f)) {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        o[n][2] *= factor1;
                        o[n][3] *= factor1;
                    }
                }

                const uint8_t* cur_vt = sm.vt_ring[stage];
                ldmatrix_x4(vb[0], cur_vt + vt_offset(sub_lane, k_bit));
                const float sum0_0 =
                    (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
                const float sum0_1 =
                    (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]) + ((s[2][2] + s[2][3]) + (s[3][2] + s[3][3]));
                const uint32_t pa0[4] = {
                    pack_e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]),
                    pack_e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]),
                    pack_e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]),
                    pack_e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int cur = dp & 1;
                    if (dp + 1 < 8) {
                        ldmatrix_x4(vb[cur ^ 1], cur_vt + vt_offset((dp + 1) * 16 + sub_lane, k_bit));
                    }
                    const int sn = 4 + (dp >> 1);
                    if ((dp & 1) == 0) {
                        s[sn][0] = exp2_ftz(fmaf(s[sn][0], row_score_scale[0], -off0));
                        s[sn][1] = exp2_ftz(fmaf(s[sn][1], row_score_scale[0], -off0));
                    } else {
                        s[sn][2] = exp2_ftz(fmaf(s[sn][2], row_score_scale[1], -off1));
                        s[sn][3] = exp2_ftz(fmaf(s[sn][3], row_score_scale[1], -off1));
                    }
                    mma_fp8(o[2 * dp], pa0, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                    mma_fp8(o[2 * dp + 1], pa0, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
                }
                const float sum1_0 =
                    (s[4][0] + s[4][1]) + (s[5][0] + s[5][1]) + ((s[6][0] + s[6][1]) + (s[7][0] + s[7][1]));
                const float sum1_1 =
                    (s[4][2] + s[4][3]) + (s[5][2] + s[5][3]) + ((s[6][2] + s[6][3]) + (s[7][2] + s[7][3]));
                l[0] = fmaf(l[0], factor0, sum0_0 + sum1_0);
                l[1] = fmaf(l[1], factor1, sum0_1 + sum1_1);
                pa1_prev[0] = pack_e4m3x4(s[4][0], s[4][1], s[5][0], s[5][1]);
                pa1_prev[1] = pack_e4m3x4(s[4][2], s[4][3], s[5][2], s[5][3]);
                pa1_prev[2] = pack_e4m3x4(s[6][0], s[6][1], s[7][0], s[7][1]);
                pa1_prev[3] = pack_e4m3x4(s[6][2], s[6][3], s[7][2], s[7][3]);
                prev_stage = stage;
                has_prev_pv = true;

                if (++stage == kStages) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
            if (has_prev_pv) {
                const uint8_t* prev_vt = sm.vt_ring[prev_stage];
                uint32_t vb[2][4];
                ldmatrix_x4(vb[0], prev_vt + vt_offset(sub_lane, 2 + k_bit));
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int cur = dp & 1;
                    if (dp + 1 < 8) {
                        ldmatrix_x4(vb[cur ^ 1], prev_vt + vt_offset((dp + 1) * 16 + sub_lane, 2 + k_bit));
                    }
                    mma_fp8(o[2 * dp], pa1_prev, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                    mma_fp8(o[2 * dp + 1], pa1_prev, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
                }
                ws_slot_done_arrive(sm.slot_done, prev_stage);
            }
#endif
        } else {
            for (unsigned t = seg.t_begin; t < t_fast_end; ++t) {
                ws_tile_ready_wait(sm.tile_ready, stage, phase, wg);
#if SIPHON_SM89
                if (t == seg.t_begin && wg == 1) {
                    bar_sync<1, kCThreads>();
                }
#else
                const bool do_fast_stagger = (t == seg.t_begin) && stagger_ready;
                if (do_fast_stagger && wg == 1) {
                    bar_sync<1, kCThreads>();
                }
#endif
                float s[kPrefillKeys / 8][4] = {};
                run_qk(s, stage);
#if SIPHON_SM89
                if (t == seg.t_begin && wg == 0) {
                    bar_arrive<1, kCThreads>();
                }
#else
                if (do_fast_stagger) {
                    if (wg == 0) {
                        bar_arrive<1, kCThreads>();
                    }
                    stagger_ready = false;
                }
#endif
                float mx0 = row_max8(s, 0);
                float mx1 = row_max8(s, 1);
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                const float tm0 = mx0 * row_score_scale[0];
                const float tm1 = mx1 * row_score_scale[1];
                const float nm0 = fmaxf(m[0], tm0);
                const float nm1 = fmaxf(m[1], tm1);
                const float factor0 = exp2_ftz(m[0] - nm0);
                const float factor1 = exp2_ftz(m[1] - nm1);
                m[0] = nm0;
                m[1] = nm1;
#if SIPHON_SM89
                const float tscale0 = exp2_ftz(tm0 - nm0);
                const float tscale1 = exp2_ftz(tm1 - nm1);
                const float off0 = tm0 - kPScaleLog2Ws;
                const float off1 = tm1 - kPScaleLog2Ws;
#else
                const float off0 = nm0 - kPScaleLog2Ws;
                const float off1 = nm1 - kPScaleLog2Ws;
#endif

                if (!__all_sync(0xffffffffu, factor0 == 1.f)) {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        o[n][0] *= factor0;
                        o[n][1] *= factor0;
                    }
                }
                if (!__all_sync(0xffffffffu, factor1 == 1.f)) {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        o[n][2] *= factor1;
                        o[n][3] *= factor1;
                    }
                }

#if SIPHON_SM89
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][0] = exp2_ftz(fmaf(s[n][0], row_score_scale[0], -off0));
                    s[n][1] = exp2_ftz(fmaf(s[n][1], row_score_scale[0], -off0));
                    s[n][2] = exp2_ftz(fmaf(s[n][2], row_score_scale[1], -off1));
                    s[n][3] = exp2_ftz(fmaf(s[n][3], row_score_scale[1], -off1));
                }
                float sum_0 = ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1]) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]))) +
                              ((s[4][0] + s[4][1]) + (s[5][0] + s[5][1]) + ((s[6][0] + s[6][1]) + (s[7][0] + s[7][1])));
                float sum_1 = ((s[0][2] + s[0][3]) + (s[1][2] + s[1][3]) + ((s[2][2] + s[2][3]) + (s[3][2] + s[3][3]))) +
                              ((s[4][2] + s[4][3]) + (s[5][2] + s[5][3]) + ((s[6][2] + s[6][3]) + (s[7][2] + s[7][3])));
                sum_0 += __shfl_xor_sync(0xffffffffu, sum_0, 1);
                sum_1 += __shfl_xor_sync(0xffffffffu, sum_1, 1);
                sum_0 += __shfl_xor_sync(0xffffffffu, sum_0, 2);
                sum_1 += __shfl_xor_sync(0xffffffffu, sum_1, 2);
                const float pm0 = fminf(__fdividef(128.f, fmaxf(sum_0, 1e-30f)), 1e30f);
                const float pm1 = fminf(__fdividef(128.f, fmaxf(sum_1, 1e-30f)), 1e30f);
                const float om0 = tscale0 * (sum_0 * (1.f / 128.f));
                const float om1 = tscale1 * (sum_1 * (1.f / 128.f));
                l[0] = fmaf(l[0], factor0, tscale0 * sum_0);
                l[1] = fmaf(l[1], factor1, tscale1 * sum_1);
                const uint32_t pa0[4] = {
                    pack_e4m3x4(s[0][0] * pm0, s[0][1] * pm0, s[1][0] * pm0, s[1][1] * pm0),
                    pack_e4m3x4(s[0][2] * pm1, s[0][3] * pm1, s[1][2] * pm1, s[1][3] * pm1),
                    pack_e4m3x4(s[2][0] * pm0, s[2][1] * pm0, s[3][0] * pm0, s[3][1] * pm0),
                    pack_e4m3x4(s[2][2] * pm1, s[2][3] * pm1, s[3][2] * pm1, s[3][3] * pm1),
                };
                const uint32_t pa1[4] = {
                    pack_e4m3x4(s[4][0] * pm0, s[4][1] * pm0, s[5][0] * pm0, s[5][1] * pm0),
                    pack_e4m3x4(s[4][2] * pm1, s[4][3] * pm1, s[5][2] * pm1, s[5][3] * pm1),
                    pack_e4m3x4(s[6][0] * pm0, s[6][1] * pm0, s[7][0] * pm0, s[7][1] * pm0),
                    pack_e4m3x4(s[6][2] * pm1, s[6][3] * pm1, s[7][2] * pm1, s[7][3] * pm1),
                };
                pv_fused_f16(pa0, pa1, sm.vt_ring[stage], om0, om1);
#else
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s[n][0] = exp2_ftz(fmaf(s[n][0], row_score_scale[0], -off0));
                    s[n][1] = exp2_ftz(fmaf(s[n][1], row_score_scale[0], -off0));
                    s[n][2] = exp2_ftz(fmaf(s[n][2], row_score_scale[1], -off1));
                    s[n][3] = exp2_ftz(fmaf(s[n][3], row_score_scale[1], -off1));
                }
                const float sum0_0 =
                    (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
                const float sum0_1 =
                    (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]) + ((s[2][2] + s[2][3]) + (s[3][2] + s[3][3]));
                const uint32_t pa0[4] = {
                    pack_e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]),
                    pack_e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]),
                    pack_e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]),
                    pack_e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3]),
                };
                const uint8_t* vt_st = sm.vt_ring[stage];
                uint32_t vb[2][4];
                ldmatrix_x4(vb[0], vt_st + vt_offset(sub_lane, k_bit));
                float sum1_0 = 0.f, sum1_1 = 0.f;
                uint32_t pa1[4];
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int cur = dp & 1;
                    if (dp + 1 < 8) {
                        ldmatrix_x4(vb[cur ^ 1], vt_st + vt_offset((dp + 1) * 16 + sub_lane, k_bit));
                    }
                    if (dp < 4) {
                        const int sn = 4 + dp;
                        s[sn][0] = exp2_ftz(fmaf(s[sn][0], row_score_scale[0], -off0));
                        s[sn][1] = exp2_ftz(fmaf(s[sn][1], row_score_scale[0], -off0));
                        s[sn][2] = exp2_ftz(fmaf(s[sn][2], row_score_scale[1], -off1));
                        s[sn][3] = exp2_ftz(fmaf(s[sn][3], row_score_scale[1], -off1));
                    } else if (dp == 4) {
                        sum1_0 = (s[4][0] + s[4][1]) + (s[5][0] + s[5][1]);
                        pa1[0] = pack_e4m3x4(s[4][0], s[4][1], s[5][0], s[5][1]);
                    } else if (dp == 5) {
                        sum1_1 = (s[4][2] + s[4][3]) + (s[5][2] + s[5][3]);
                        pa1[1] = pack_e4m3x4(s[4][2], s[4][3], s[5][2], s[5][3]);
                    } else if (dp == 6) {
                        sum1_0 += (s[6][0] + s[6][1]) + (s[7][0] + s[7][1]);
                        pa1[2] = pack_e4m3x4(s[6][0], s[6][1], s[7][0], s[7][1]);
                    } else {
                        sum1_1 += (s[6][2] + s[6][3]) + (s[7][2] + s[7][3]);
                        pa1[3] = pack_e4m3x4(s[6][2], s[6][3], s[7][2], s[7][3]);
                    }
                    mma_fp8(o[2 * dp], pa0, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                    mma_fp8(o[2 * dp + 1], pa0, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
                }
                ldmatrix_x4(vb[0], vt_st + vt_offset(sub_lane, 2 + k_bit));
                l[0] = fmaf(l[0], factor0, sum0_0 + sum1_0);
                l[1] = fmaf(l[1], factor1, sum0_1 + sum1_1);
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int cur = dp & 1;
                    if (dp + 1 < 8) {
                        ldmatrix_x4(vb[cur ^ 1], vt_st + vt_offset((dp + 1) * 16 + sub_lane, 2 + k_bit));
                    }
                    mma_fp8(o[2 * dp], pa1, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                    mma_fp8(o[2 * dp + 1], pa1, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
                }
#endif
                ws_slot_done_arrive(sm.slot_done, stage);

                if (++stage == kStages) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
            if (t_fast_end > seg.t_begin) {
                bar_sync<0, kCThreads>();
#if !SIPHON_SM89
                stagger_ready = true;
#endif
            }
        }

        for (unsigned t = t_fast_end; t < seg.t_end; ++t) {
            const PrefillTile tile = sched.tile_at(seg, t);
#if !SIPHON_SM89
            const bool last_tile = t + 1 == seg.t_end;
#endif

            if (rel_table_t == nullptr && tile.biased) {
                load_bias(seg, tile);
            }
            ws_tile_ready_wait(sm.tile_ready, stage, phase, wg);
#if SIPHON_SM89
            if (t == t_fast_end && t_fast_end == seg.t_begin && wg == 1) {
                bar_sync<1, kCThreads>();
            }
#else
            const bool do_tail_stagger = (t == t_fast_end) && stagger_ready;
            if (do_tail_stagger && wg == 1) {
                bar_sync<1, kCThreads>();
            }
#endif
            float s[kPrefillKeys / 8][4] = {};
            run_qk(s, stage);
#if SIPHON_SM89
            if (t == t_fast_end && t_fast_end == seg.t_begin && wg == 0) {
                bar_arrive<1, kCThreads>();
            }
#else
            if (do_tail_stagger) {
                if (wg == 0) {
                    bar_arrive<1, kCThreads>();
                }
                stagger_ready = false;
            }
            if (last_tile && has_next) {
                load_q(next_seg);
            }
#endif

            const bool fast_unbiased = tile.full && !tile.biased;
            if (!fast_unbiased) {
                if (tile.biased) {
                    if (rel_table_t != nullptr) {
                        compute_bias(seg, tile);
                    } else {
                        copy_async_wait_all();
                        __syncwarp();
                    }
                }
                const __nv_bfloat16* bias_base[2];
                const int warp_d0 = int(start + (m0 + warp * 16) / kGroup) - int(tile.p0 + kPrefillKeys - 1);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (rel_table_t != nullptr) {
                        const int off = valid_row[i] ? (int(position[i]) - int(tile.p0) - warp_d0) : (kPrefillKeys - 1);
                        bias_base[i] = sm.bias + local[i] * kBiasStride + off - (lane % 4) * 2;
                    } else {
                        const int first = int(position[i]) - int(tile.p0 + kPrefillKeys - 1);
                        bias_base[i] =
                            sm.bias + local[i] * kBiasStride + (first & 7) + kPrefillKeys - 1 - (lane % 4) * 2;
                    }
                }
                if (tile.full && tile.near) {
#pragma unroll
                    for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float b = __bfloat162float(bias_base[e / 2][-(n * 8 + e % 2)]);
                            s[n][e] = fmaf(b, kLog2e, s[n][e] * row_score_scale[e / 2]);
                        }
                    }
                } else {
#pragma unroll
                    for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e / 2;
                            const int j = n * 8 + (lane % 4) * 2 + e % 2;
                            const unsigned p = tile.p0 + j;
                            const unsigned distance = position[i] - p;
                            const bool visible = p < tile.end && p <= position[i] && (window == 0 || distance < window);
                            float x = s[n][e] * row_score_scale[i];
                            if (tile.biased && distance < extent) {
                                x = fmaf(__bfloat162float(bias_base[i][-(n * 8 + e % 2)]), kLog2e, x);
                            }
                            s[n][e] = visible ? x : -INFINITY;
                        }
                    }
                }
            }

            float factor[2];
#if SIPHON_SM89
            float tscale[2];
            float offset[2];
#else
            float offset[2];
#endif
            if (fast_unbiased) {
                float mx0 = row_max8(s, 0);
                float mx1 = row_max8(s, 1);
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                const float tm0 = mx0 * row_score_scale[0];
                const float tm1 = mx1 * row_score_scale[1];
                const float nm0 = fmaxf(m[0], tm0);
                const float nm1 = fmaxf(m[1], tm1);
                factor[0] = exp2_ftz(m[0] - nm0);
                factor[1] = exp2_ftz(m[1] - nm1);
                m[0] = nm0;
                m[1] = nm1;
#if SIPHON_SM89
                tscale[0] = exp2_ftz(tm0 - nm0);
                tscale[1] = exp2_ftz(tm1 - nm1);
                offset[0] = tm0 - kPScaleLog2Ws;
                offset[1] = tm1 - kPScaleLog2Ws;
#else
                offset[0] = m[0] - kPScaleLog2Ws;
                offset[1] = m[1] - kPScaleLog2Ws;
#endif
            } else {
                float tm0 = row_max8(s, 0);
                float tm1 = row_max8(s, 1);
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                const float nm0 = fmaxf(m[0], tm0);
                const float nm1 = fmaxf(m[1], tm1);
                factor[0] = exp2_ftz(m[0] - nm0);
                factor[1] = exp2_ftz(m[1] - nm1);
                m[0] = nm0;
                m[1] = nm1;
#if SIPHON_SM89
                tscale[0] = exp2_ftz(tm0 - nm0);
                tscale[1] = exp2_ftz(tm1 - nm1);
                offset[0] = (tm0 == -INFINITY ? 0.f : tm0) - kPScaleLog2Ws;
                offset[1] = (tm1 == -INFINITY ? 0.f : tm1) - kPScaleLog2Ws;
#else
                offset[0] = m[0] - kPScaleLog2Ws;
                offset[1] = m[1] - kPScaleLog2Ws;
#endif
            }
            if (!__all_sync(0xffffffffu, factor[0] == 1.f)) {
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][0] *= factor[0];
                    o[n][1] *= factor[0];
                }
            }
            if (!__all_sync(0xffffffffu, factor[1] == 1.f)) {
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    o[n][2] *= factor[1];
                    o[n][3] *= factor[1];
                }
            }
#if SIPHON_SM89
            if (fast_unbiased) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][0] = exp2_ftz(fmaf(s[n][0], row_score_scale[0], -offset[0]));
                    s[n][1] = exp2_ftz(fmaf(s[n][1], row_score_scale[0], -offset[0]));
                    s[n][2] = exp2_ftz(fmaf(s[n][2], row_score_scale[1], -offset[1]));
                    s[n][3] = exp2_ftz(fmaf(s[n][3], row_score_scale[1], -offset[1]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s[n][0] = exp2_ftz(s[n][0] - offset[0]);
                    s[n][1] = exp2_ftz(s[n][1] - offset[0]);
                    s[n][2] = exp2_ftz(s[n][2] - offset[1]);
                    s[n][3] = exp2_ftz(s[n][3] - offset[1]);
                }
            }
            float sum_0 = ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1]) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]))) +
                          ((s[4][0] + s[4][1]) + (s[5][0] + s[5][1]) + ((s[6][0] + s[6][1]) + (s[7][0] + s[7][1])));
            float sum_1 = ((s[0][2] + s[0][3]) + (s[1][2] + s[1][3]) + ((s[2][2] + s[2][3]) + (s[3][2] + s[3][3]))) +
                          ((s[4][2] + s[4][3]) + (s[5][2] + s[5][3]) + ((s[6][2] + s[6][3]) + (s[7][2] + s[7][3])));
            sum_0 += __shfl_xor_sync(0xffffffffu, sum_0, 1);
            sum_1 += __shfl_xor_sync(0xffffffffu, sum_1, 1);
            sum_0 += __shfl_xor_sync(0xffffffffu, sum_0, 2);
            sum_1 += __shfl_xor_sync(0xffffffffu, sum_1, 2);
            const float pm0 = fminf(__fdividef(128.f, fmaxf(sum_0, 1e-30f)), 1e30f);
            const float pm1 = fminf(__fdividef(128.f, fmaxf(sum_1, 1e-30f)), 1e30f);
            const float om0 = tscale[0] * (sum_0 * (1.f / 128.f));
            const float om1 = tscale[1] * (sum_1 * (1.f / 128.f));
            l[0] = fmaf(l[0], factor[0], tscale[0] * sum_0);
            l[1] = fmaf(l[1], factor[1], tscale[1] * sum_1);
            const uint32_t pa0[4] = {
                pack_e4m3x4(s[0][0] * pm0, s[0][1] * pm0, s[1][0] * pm0, s[1][1] * pm0),
                pack_e4m3x4(s[0][2] * pm1, s[0][3] * pm1, s[1][2] * pm1, s[1][3] * pm1),
                pack_e4m3x4(s[2][0] * pm0, s[2][1] * pm0, s[3][0] * pm0, s[3][1] * pm0),
                pack_e4m3x4(s[2][2] * pm1, s[2][3] * pm1, s[3][2] * pm1, s[3][3] * pm1),
            };
            const uint32_t pa1[4] = {
                pack_e4m3x4(s[4][0] * pm0, s[4][1] * pm0, s[5][0] * pm0, s[5][1] * pm0),
                pack_e4m3x4(s[4][2] * pm1, s[4][3] * pm1, s[5][2] * pm1, s[5][3] * pm1),
                pack_e4m3x4(s[6][0] * pm0, s[6][1] * pm0, s[7][0] * pm0, s[7][1] * pm0),
                pack_e4m3x4(s[6][2] * pm1, s[6][3] * pm1, s[7][2] * pm1, s[7][3] * pm1),
            };
            pv_fused_f16(pa0, pa1, sm.vt_ring[stage], om0, om1);
#else
            if (fast_unbiased) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s[n][0] = exp2_ftz(fmaf(s[n][0], row_score_scale[0], -offset[0]));
                    s[n][1] = exp2_ftz(fmaf(s[n][1], row_score_scale[0], -offset[0]));
                    s[n][2] = exp2_ftz(fmaf(s[n][2], row_score_scale[1], -offset[1]));
                    s[n][3] = exp2_ftz(fmaf(s[n][3], row_score_scale[1], -offset[1]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s[n][0] = exp2_ftz(s[n][0] - offset[0]);
                    s[n][1] = exp2_ftz(s[n][1] - offset[0]);
                    s[n][2] = exp2_ftz(s[n][2] - offset[1]);
                    s[n][3] = exp2_ftz(s[n][3] - offset[1]);
                }
            }
            const float sum0_0 =
                (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
            const float sum0_1 =
                (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]) + ((s[2][2] + s[2][3]) + (s[3][2] + s[3][3]));
            const uint32_t pa0[4] = {
                pack_e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]),
                pack_e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]),
                pack_e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]),
                pack_e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3]),
            };
            const uint8_t* vt_st = sm.vt_ring[stage];
            uint32_t vb[2][4];
            ldmatrix_x4(vb[0], vt_st + vt_offset(sub_lane, k_bit));
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int cur = dp & 1;
                if (dp + 1 < 8) {
                    ldmatrix_x4(vb[cur ^ 1], vt_st + vt_offset((dp + 1) * 16 + sub_lane, k_bit));
                }
                const int sn = 4 + (dp >> 1);
                if (fast_unbiased) {
                    if ((dp & 1) == 0) {
                        s[sn][0] = exp2_ftz(fmaf(s[sn][0], row_score_scale[0], -offset[0]));
                        s[sn][1] = exp2_ftz(fmaf(s[sn][1], row_score_scale[0], -offset[0]));
                    } else {
                        s[sn][2] = exp2_ftz(fmaf(s[sn][2], row_score_scale[1], -offset[1]));
                        s[sn][3] = exp2_ftz(fmaf(s[sn][3], row_score_scale[1], -offset[1]));
                    }
                } else {
                    if ((dp & 1) == 0) {
                        s[sn][0] = exp2_ftz(s[sn][0] - offset[0]);
                        s[sn][1] = exp2_ftz(s[sn][1] - offset[0]);
                    } else {
                        s[sn][2] = exp2_ftz(s[sn][2] - offset[1]);
                        s[sn][3] = exp2_ftz(s[sn][3] - offset[1]);
                    }
                }
                mma_fp8(o[2 * dp], pa0, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                mma_fp8(o[2 * dp + 1], pa0, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
            }
            ldmatrix_x4(vb[0], vt_st + vt_offset(sub_lane, 2 + k_bit));
            const float sum1_0 =
                (s[4][0] + s[4][1]) + (s[5][0] + s[5][1]) + ((s[6][0] + s[6][1]) + (s[7][0] + s[7][1]));
            const float sum1_1 =
                (s[4][2] + s[4][3]) + (s[5][2] + s[5][3]) + ((s[6][2] + s[6][3]) + (s[7][2] + s[7][3]));
            l[0] = fmaf(l[0], factor[0], sum0_0 + sum1_0);
            l[1] = fmaf(l[1], factor[1], sum0_1 + sum1_1);
            const uint32_t pa1[4] = {
                pack_e4m3x4(s[4][0], s[4][1], s[5][0], s[5][1]),
                pack_e4m3x4(s[4][2], s[4][3], s[5][2], s[5][3]),
                pack_e4m3x4(s[6][0], s[6][1], s[7][0], s[7][1]),
                pack_e4m3x4(s[6][2], s[6][3], s[7][2], s[7][3]),
            };
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int cur = dp & 1;
                if (dp + 1 < 8) {
                    ldmatrix_x4(vb[cur ^ 1], vt_st + vt_offset((dp + 1) * 16 + sub_lane, 2 + k_bit));
                }
                mma_fp8(o[2 * dp], pa1, vb[cur][0], vb[cur][1], 0x7f7f7f7fu);
                mma_fp8(o[2 * dp + 1], pa1, vb[cur][2], vb[cur][3], 0x7f7f7f7fu);
            }
#endif
            ws_slot_done_arrive(sm.slot_done, stage);

            if (++stage == kStages) {
                stage = 0;
                phase ^= 1u;
            }
        }

#if !SIPHON_SM89
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
#endif

        if (seg.t_begin != 0 || seg.t_end != seg.range.tiles) {
            float* slot = partials + size_t(2 * blockIdx.x + (seg.begin != sched.my_begin)) * kSlot;
            float4* slot_o = reinterpret_cast<float4*>(slot) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                __stcg(slot_o + n * 32, make_float4(o[n][0], o[n][1], o[n][2], o[n][3]));
            }
            if (lane % 4 == 0) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    __stcg(slot + kRows * kHeadDim + local[i], m[i]);
                    __stcg(slot + kRows * kHeadDim + kRows + local[i], l[i]);
                }
            }
            bar_sync<0, kCThreads>();
            unsigned* counter = &counters[seg.block_m * kKvHeads + kv_head];
            const unsigned first_block = sched.block_of(seg.unit_begin);
            const unsigned last_block = sched.block_of(seg.unit_begin + seg.range.tiles - 1);
            if (threadIdx.x == 0) {
                __threadfence();
                sm.last = atomicAdd(counter, 1u) == last_block - first_block;
                __threadfence();
            }
            bar_sync<0, kCThreads>();
            const bool combine = sm.last;
            if (combine) {
                {
                    const float* first =
                        partials + size_t(2 * first_block + (seg.unit_begin > sched.begin_of(first_block))) * kSlot;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        m[i] = __ldcg(first + kRows * kHeadDim + local[i]);
                        l[i] = __ldcg(first + kRows * kHeadDim + kRows + local[i]);
                    }
                    const float4* first_o = reinterpret_cast<const float4*>(first) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(first_o + n * 32);
                        o[n][0] = p.x;
                        o[n][1] = p.y;
                        o[n][2] = p.z;
                        o[n][3] = p.w;
                    }
                }
                for (unsigned b = first_block + 1; b <= last_block; ++b) {
                    const float* other = partials + size_t(2 * b + (seg.unit_begin > sched.begin_of(b))) * kSlot;
                    float own[2];
                    float theirs[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float mo = __ldcg(other + kRows * kHeadDim + local[i]);
                        const float lo = __ldcg(other + kRows * kHeadDim + kRows + local[i]);
                        const float mx = fmaxf(m[i], mo);
                        own[i] = exp2_ftz(m[i] - mx);
                        theirs[i] = exp2_ftz(mo - mx);
                        m[i] = mx;
                        l[i] = fmaf(l[i], own[i], lo * theirs[i]);
                    }
                    const float4* other_o =
                        reinterpret_cast<const float4*>(other) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(other_o + n * 32);
                        o[n][0] = fmaf(o[n][0], own[0], p.x * theirs[0]);
                        o[n][1] = fmaf(o[n][1], own[0], p.y * theirs[0]);
                        o[n][2] = fmaf(o[n][2], own[1], p.z * theirs[1]);
                        o[n][3] = fmaf(o[n][3], own[1], p.w * theirs[1]);
                    }
                }
                if (threadIdx.x == 0) {
                    *counter = 0;
                }
            }
            bar_sync<0, kCThreads>();
#if !SIPHON_SM89
            stagger_ready = true;
#endif
            if (!combine) {
                if (!has_next) {
                    break;
                }
#if SIPHON_SM89
                if (threadIdx.x == 0) {
                    const unsigned w = sm.c_wave_rem;
                    sm.c_seg = sched.next_segment(w, seg, true);
                    if (w > 0u) {
                        sm.c_wave_rem = w - 1u;
                    }
                }
                bar_sync<0, kCThreads>();
#else
                if (wave_rem > 0u) {
                    --wave_rem;
                }
                seg = next_seg;
#endif
                continue;
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!valid_row[i]) {
                continue;
            }
            const float inv = 1.f / l[i];
#if SIPHON_SM89
            const unsigned mg = m0 + local[i];
            const size_t rh = size_t(mg / kGroup) * kHeads + kv_head * kGroup + mg % kGroup;
            __nv_bfloat16* dst = out + rh * kHeadDim + (lane % 4) * 2;
#else
            __nv_bfloat16* dst = out + row_head[i] * kHeadDim + (lane % 4) * 2;
#endif
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                *reinterpret_cast<__nv_bfloat162*>(dst + 8 * n) =
                    __floats2bfloat162_rn(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
            }
        }
        if (!has_next) {
            break;
        }
#if SIPHON_SM89
        bar_sync<0, kCThreads>();
        if (threadIdx.x == 0) {
            const unsigned w = sm.c_wave_rem;
            sm.c_seg = sched.next_segment(w, seg, true);
            if (w > 0u) {
                sm.c_wave_rem = w - 1u;
            }
        }
        bar_sync<0, kCThreads>();
#else
        if (wave_rem > 0u) {
            --wave_rem;
        }
        seg = next_seg;
#endif
    }
}

template <class F>
__device__ __forceinline__ void prefill_attention_ws(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                                                     const __nv_bfloat16* v_in, const uint8_t* k_cache,
                                                     const uint8_t* v_cache, const __nv_bfloat16* bias,
                                                     const __nv_bfloat16* sinks, float* partials, unsigned* counters,
                                                     __nv_bfloat16* out, const unsigned* start_ptr, unsigned rows,
                                                     unsigned slots, unsigned window, unsigned extent,
                                                     unsigned input_keys, float scale,
                                                     const __nv_bfloat16* rel_table_t) {
    using Shared = PrefillWsShared<F>;
    extern __shared__ __align__(16) unsigned char prefill_smem[];
    Shared& sm = *reinterpret_cast<Shared*>(prefill_smem);

    const unsigned start = *start_ptr;
    const unsigned total_m = rows * kGroup;
    const int blocks_m = int((total_m + 127) / 128);
    const unsigned cache_end = input_keys ? start : start + rows;

    if (threadIdx.x < 32) {
        const int lane = int(threadIdx.x);
        auto range_tiles = [&](int bm) {
            const unsigned m0 = bm * 128u;
            const unsigned r_lo = m0 / kGroup;
            const unsigned r_hi = (min(m0 + 128u, total_m) - 1) / kGroup;
            const unsigned hi = start + r_hi + 1;
            const unsigned lo = window != 0 && start + r_lo + 1 > window ? start + r_lo + 1 - window : 0;
            const unsigned a_end = min(hi, cache_end);
            const unsigned a_tiles = a_end > lo ? (a_end - lo + kPrefillKeys - 1) / kPrefillKeys : 0;
            const unsigned b_lo = max(lo, cache_end);
            const unsigned b_tiles = hi > b_lo ? (hi - b_lo + kPrefillKeys - 1) / kPrefillKeys : 0;
            return a_tiles + b_tiles;
        };
        unsigned c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = 4 * lane + k;
            if (b < blocks_m) {
                c[k] = range_tiles(b);
            }
        }
        const unsigned sum4 = c[0] + c[1] + c[2] + c[3];
        unsigned inclusive = sum4;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const unsigned v = __shfl_up_sync(0xffffffffu, inclusive, offset);
            inclusive += lane >= offset ? v : 0;
        }
        const unsigned exclusive = inclusive - sum4;
        const unsigned p[4] = {
            exclusive,
            exclusive + c[0],
            exclusive + c[0] + c[1],
            exclusive + c[0] + c[1] + c[2],
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = 4 * lane + k;
            if (b <= blocks_m) {
                sm.tiles[b] = p[k];
            }
        }
        __syncwarp();
        if (lane == 0) {
            const unsigned one_head = sm.tiles[blocks_m];
            const unsigned total = one_head * kKvHeads;
            const unsigned grid = min(gridDim.x, total);
            const unsigned total_units = unsigned(blocks_m) * kKvHeads;
            const bool use_waves = (window == 0) && (start >= 8u * rows) && (total_units >= grid);
            const unsigned full_waves = use_waves ? (total_units / grid) : 0u;
            const unsigned full_units = full_waves * grid;
            const unsigned tail_offset =
                use_waves ? (full_units / unsigned(blocks_m)) * one_head + sm.tiles[full_units % unsigned(blocks_m)]
                          : 0u;
            const unsigned sk_total = total - tail_offset;
            const unsigned sk_grid = min(grid, sk_total);
            sm.wm[0] = one_head;
            sm.wm[1] = full_waves;
            sm.wm[2] = tail_offset;
            sm.wm[3] = sk_total;
            sm.wm[4] = sk_grid;
            sm.wm[5] = grid;
#if !SIPHON_SM89
#pragma unroll
            for (int s = 0; s < Shared::kStages; ++s) {
                mbar_init(&sm.tile_ready[s], kWsProducerWarps * 32);
                mbar_init(&sm.slot_done[s], kWsConsumerWarps * 32);
            }
#endif
        }
    }
#if SIPHON_SM89
    if constexpr (F::kFp4) {
        if (threadIdx.x < 128) {
            const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            __nv_fp8_e4m3 raw_s;
            raw_s.__x = static_cast<__nv_fp8_storage_t>(threadIdx.x);
            const float s = threadIdx.x < 127 ? float(raw_s) : 0.f;
            uint8_t bytes[8];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                bytes[v] = __nv_cvt_float_to_fp8(magnitudes[v] * s, __NV_SATFINITE, __NV_E4M3);
            }
            sm.fp4_lut[threadIdx.x] = *reinterpret_cast<const uint2*>(bytes);
        }
    }
#endif
    __syncthreads();
    if (blockIdx.x >= sm.wm[5]) {
        return;
    }
    if (threadIdx.x >= kWsConsumerWarps * 32) {
        prefill_ws_producer<F>(k_in, v_in, k_cache, v_cache, start, rows, slots, window, extent, input_keys);
    } else {
        prefill_ws_consumer<F>(q, bias, sinks, partials, counters, out, start, rows, slots, window, extent, input_keys,
                               scale, rel_table_t);
    }
}

}  // namespace

// Writes `rows` = gridDim.x tokens' k and v ([rows, 8, 128] each) into the
// caches at slots (*start + i) mod slots, as `rows` calls of kv_append_bf16
// would: when rows exceeds slots, only the last `slots` rows, which those
// calls leave behind. One block of 128 threads per token.
extern "C" __global__ void __launch_bounds__(128)
kv_append_rows_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_cache,
                    __nv_bfloat16* v_cache, const unsigned* start, unsigned slots) {
    if (blockIdx.x + slots < gridDim.x) {
        return;
    }
    const size_t i = threadIdx.x * 8;
    const size_t src = size_t(blockIdx.x) * kKvRow + i;
    const size_t dst = size_t((*start + blockIdx.x) % slots) * kKvRow + i;
    *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k + src);
    *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v + src);
}

// Pre-packs `[rows, kKvRow]` BF16 keys and values into E4M3 once per sliding-window
// prefill chunk so `prefill_attention_fp8_mma` (`input_keys == 2`) streams them via
// `cp.async` instead of re-converting every BF16 row on the fly for each Q-block.
extern "C" __global__ void __launch_bounds__(128)
kv_pack_fp8_rows(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k8, uint8_t* v8) {
    const size_t i = threadIdx.x * 8;
    const size_t off = size_t(blockIdx.x) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + off), x);
    *reinterpret_cast<uint2*>(k8 + off) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + off), x);
    *reinterpret_cast<uint2*>(v8 + off) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

// The FP8 variant of `kv_append_rows_bf16`, rounding as `kv_append_fp8`.
extern "C" __global__ void __launch_bounds__(128)
kv_append_rows_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k_cache, uint8_t* v_cache,
                   const unsigned* start, unsigned slots) {
    if (blockIdx.x + slots < gridDim.x) {
        return;
    }
    const size_t i = threadIdx.x * 8;
    const size_t src = size_t(blockIdx.x) * kKvRow + i;
    const size_t dst = size_t((*start + blockIdx.x) % slots) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + src), x);
    *reinterpret_cast<uint2*>(k_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + src), x);
    *reinterpret_cast<uint2*>(v_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

// The NVFP4 variant of `kv_append_rows_bf16`: thread i of a row's 64 rounds group i
// (16 elements of head i / 8) of its key and value as kv_round_bf16's NVFP4 mode does.
extern "C" __global__ void __launch_bounds__(64)
kv_append_rows_fp4(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k_cache, uint8_t* v_cache,
                   const unsigned* start, unsigned slots) {
    if (blockIdx.x + slots < gridDim.x) {
        return;
    }
    const int head = threadIdx.x / kFp4HeadScales;
    const int group = threadIdx.x % kFp4HeadScales;
    const size_t src = size_t(blockIdx.x) * kKvRow + threadIdx.x * 16;
    const unsigned slot = (*start + blockIdx.x) % slots;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const __nv_bfloat16* x = kv == 0 ? k : v;
        float lo[8];
        float hi[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src), lo);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src + 8), hi);
        float vals[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = lo[i];
            vals[8 + i] = hi[i];
        }
        uint8_t scale;
        const uint2 data = fp4_group(vals, scale);
        uint8_t* cache = kv == 0 ? k_cache : v_cache;
        *reinterpret_cast<uint2*>(cache + fp4_data(slot, head) + group * 8) = data;
        cache[fp4_scales(slot, head) + group] = scale;
    }
}

// Group-32 NVFP4 variant of `kv_append_rows_fp4` (544 B/slot): 32 threads per row
// (8 heads x 4 groups of 32 elements).
extern "C" __global__ void __launch_bounds__(32)
kv_append_rows_fp4_g32(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k_cache, uint8_t* v_cache,
                       const unsigned* start, unsigned slots) {
    if (blockIdx.x + slots < gridDim.x) {
        return;
    }
    const int head = threadIdx.x / kFp4G32HeadScales;
    const int group = threadIdx.x % kFp4G32HeadScales;
    const size_t src = size_t(blockIdx.x) * kKvRow + threadIdx.x * 32;
    const unsigned slot = (*start + blockIdx.x) % slots;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const __nv_bfloat16* x = kv == 0 ? k : v;
        float vals[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float tmp[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src + 8 * q), tmp);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[8 * q + j] = tmp[j];
            }
        }
        uint8_t scale;
        const uint4 data = fp4_group32(vals, scale);
        uint8_t* cache = kv == 0 ? k_cache : v_cache;
        *reinterpret_cast<uint4*>(cache + fp4_data_f<Fp4G32Format>(slot, head) + group * 16) = data;
        cache[fp4_scales_f<Fp4G32Format>(slot, head) + group] = scale;
    }
}

// `prefill_attention_bf16` over NVFP4 caches (global and sliding rings with `input_keys == 1`).
extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_fp4(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                      const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                      const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                      const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                      unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention<Fp4Format, kPrefillWarps>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials,
                                                counters, out, start, rows, slots, window, extent, input_keys,
                                                scale, rel_table_t);
}

// `prefill_attention_fp4` over group-32 NVFP4 caches (`KvFormat::Nvfp4G32`, 544 B/slot).
extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_fp4_g32(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                          const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                          const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                          const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                          unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention<Fp4G32Format, kPrefillWarps>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials,
                                                   counters, out, start, rows, slots, window, extent, input_keys,
                                                   scale, rel_table_t);
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                       const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const __nv_bfloat16* bias,
                       const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                       const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                       unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention<Bf16Format, kPrefillWarps>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials,
                                                 counters, out, start, rows, slots, window, extent, input_keys,
                                                 scale, rel_table_t);
}

// `prefill_attention_bf16` over E4M3 caches. Every key comes from the cache
// (input_keys must be 0).
extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_fp8(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                      const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                      const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                      const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                      unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention<Fp8Format, kPrefillWarps>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials,
                                                counters, out, start, rows, slots, window, extent, input_keys,
                                                scale, rel_table_t);
}

// `prefill_attention_fp8` with both products on FP8 tensor cores (warp-specialized
// 12-warp kernel on both sm_89 and sm_120a).
extern "C" __global__ void __launch_bounds__(kWsThreads, 1)
prefill_attention_fp8_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                          const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                          const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                          const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                          unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention_ws<Fp8MmaFormat>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials, counters, out, start,
                                       rows, slots, window, extent, input_keys, scale, rel_table_t);
}

extern "C" __global__ void __launch_bounds__(kWsThreads, 1)
prefill_attention_fp4_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                          const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                          const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                          const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                          unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention_ws<Fp4MmaFormat>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials, counters, out, start,
                                       rows, slots, window, extent, input_keys, scale, rel_table_t);
}

extern "C" __global__ void __launch_bounds__(kWsThreads, 1)
prefill_attention_fp4_g32_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
                              const uint8_t* k_cache, const uint8_t* v_cache, const __nv_bfloat16* bias,
                              const __nv_bfloat16* sinks, float* partials, unsigned* counters, __nv_bfloat16* out,
                              const unsigned* start, unsigned rows, unsigned slots, unsigned window, unsigned extent,
                              unsigned input_keys, float scale, const __nv_bfloat16* rel_table_t) {
    prefill_attention_ws<Fp4G32MmaFormat>(q, k_in, v_in, k_cache, v_cache, bias, sinks, partials, counters, out, start,
                                          rows, slots, window, extent, input_keys, scale, rel_table_t);
}
#if SIPHON_SM89
static_assert(sizeof(PrefillWsShared<Fp8MmaFormat>) <= 89088);
static_assert(sizeof(PrefillWsShared<Fp4MmaFormat>) <= 89088);
static_assert(sizeof(PrefillWsShared<Fp4G32MmaFormat>) <= 89088);
#else
static_assert(sizeof(PrefillWsShared<Fp8MmaFormat>) <= 86016);
static_assert(sizeof(PrefillWsShared<Fp4MmaFormat>) <= 86016);
static_assert(sizeof(PrefillWsShared<Fp4G32MmaFormat>) <= 86016);
#endif

// The launcher passes PREFILL_SHARED_BYTES of dynamic shared memory.
static_assert(sizeof(PrefillShared<Bf16Format, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp8Format, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp8MmaFormat, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp4Format, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp4MmaFormat, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp4G32Format, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp4G32MmaFormat, kPrefillWarps>) <= 84432);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4HeadScales) <= PrefillShared<Fp4Format, kPrefillWarps>::kStaged);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4HeadScales) <= PrefillShared<Fp4MmaFormat, kPrefillWarps>::kStaged);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4G32HeadScales) <= PrefillShared<Fp4G32Format, kPrefillWarps>::kStaged);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4G32HeadScales) <= PrefillShared<Fp4G32MmaFormat, kPrefillWarps>::kStaged);

// ---------------------------------------------------------------------------
// Ragged packed multi-slice prefill KV append & flash attention: runs across
// all S variable-length slices (1 <= S <= 64, sum(row_len) <= 4096) in one
// persistent grid launch so short slices saturate every SM concurrently.
// ---------------------------------------------------------------------------

namespace {

// Upper bound on sum_s ceil(row_len[s] * 3 / 128) across S <= 64 slices totaling <= 4096
// rows: at most 64 + 95 = 159 blocks, rounded up to 192 (6 blocks per warp-0 lane).
constexpr int kPrefillPackedMaxBlocks = 192;

template <class F, int kWarps>
struct alignas(16) PrefillPackedShared {
    static constexpr bool kFp8 = sizeof(typename F::Elem) == 1;
    static constexpr bool kMma8 = IsFp8Mma<F>::value;
    static constexpr int kRows = 16 * kWarps;
    static constexpr int kStages = kFp8 ? 1 : 2;
    static constexpr int kKTile = kMma8 ? kPrefillKeys * kHeadDim / 2 : kPrefillKeys * kHeadDim;
    static constexpr int kVTile = kMma8 ? 16 : kPrefillKeys * kHeadDim;
    __nv_bfloat16 k[kStages][kKTile];
    __nv_bfloat16 v[kStages][kVTile];
    static constexpr int kStaged = kFp8 ? kPrefillKeys * kHeadDim : 16;
    uint8_t k8[2][kStaged];
    uint8_t v8[2][kStaged];
    __nv_bfloat16 bias[kRows * kBiasStride];
    unsigned tiles[kPrefillPackedMaxBlocks + 1];
    uint16_t block_desc[kPrefillPackedMaxBlocks];
    bool last;
};

struct PrefillPackedSegment {
    PrefillRange range;
    unsigned begin;
    unsigned unit_begin;
    unsigned t_begin;
    unsigned t_end;
    unsigned row_start;
    unsigned rows;
    unsigned start;
    unsigned state_idx;
    int gblock;
    int block_m;
    int kv_head;
};

template <class F, int kWarps>
__device__ __forceinline__ void prefill_attention_packed(
    const __nv_bfloat16* q, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const unsigned long long* states, const PackedSlice* slices, const uint32_t* block_descs,
    const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partials, unsigned* counters,
    __nv_bfloat16* out, unsigned total_blocks_m, unsigned slots, unsigned window, unsigned extent,
    unsigned input_keys, float scale) {
    using Shared = PrefillPackedShared<F, kWarps>;
    constexpr int kThreads = kWarps * 32;
    constexpr int kRows = Shared::kRows;
    constexpr bool kFp8 = Shared::kFp8;
    constexpr bool kMma8 = Shared::kMma8;
    constexpr float kPLog2 = kMma8 ? kPScaleLog2Fp8 : kPScaleLog2;
    constexpr float kP = kMma8 ? kPScaleFp8 : kPScale;
    constexpr int kSlot = kRows * (kHeadDim + 2);
    extern __shared__ __align__(16) unsigned char prefill_packed_smem[];
    Shared& sm = *reinterpret_cast<Shared*>(prefill_packed_smem);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    auto range_of = [&](const PackedSlice& sl, int block_m) {
        PrefillRange r;
        const unsigned total_m = sl.row_len * kGroup;
        const unsigned cache_end = input_keys ? sl.kv_start : sl.kv_start + sl.row_len;
        const unsigned m0 = unsigned(block_m) * kRows;
        r.r_lo = m0 / kGroup;
        r.r_hi = (min(m0 + kRows, total_m) - 1) / kGroup;
        r.hi = sl.kv_start + r.r_hi + 1;
        r.lo = window != 0 && sl.kv_start + r.r_lo + 1 > window
                   ? sl.kv_start + r.r_lo + 1 - window
                   : 0;
        r.a_end = min(r.hi, cache_end);
        r.a_tiles = r.a_end > r.lo ? (r.a_end - r.lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.b_lo = max(r.lo, cache_end);
        const unsigned b_tiles = r.hi > r.b_lo ? (r.hi - r.b_lo + kPrefillKeys - 1) / kPrefillKeys : 0;
        r.tiles = r.a_tiles + b_tiles;
        return r;
    };

    // Warp 0 scans the tile counts across all `total_blocks_m <= 192` global blocks
    // (6 blocks per lane), storing prefix sums in `sm.tiles` and descriptors in `sm.block_desc`.
    if (warp == 0) {
        unsigned c[6] = {0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int gb = 6 * lane + k;
            if (gb < int(total_blocks_m)) {
                const uint32_t desc = block_descs[gb];
                sm.block_desc[gb] = uint16_t(desc);
                const int si = int(desc & 0xffu);
                const int bm = int(desc >> 8);
                c[k] = range_of(slices[si], bm).tiles * kKvHeads;
            }
        }
        const unsigned sum6 = c[0] + c[1] + c[2] + c[3] + c[4] + c[5];
        unsigned inclusive = sum6;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const unsigned v = __shfl_up_sync(0xffffffffu, inclusive, offset);
            inclusive += lane >= offset ? v : 0;
        }
        const unsigned exclusive = inclusive - sum6;
        unsigned running = exclusive;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int gb = 6 * lane + k;
            if (gb <= int(total_blocks_m)) {
                sm.tiles[gb] = running;
            }
            running += c[k];
        }
        if (lane == 31 && total_blocks_m == kPrefillPackedMaxBlocks) {
            sm.tiles[kPrefillPackedMaxBlocks] = inclusive;
        }
    }
    __syncthreads();

    const unsigned total = sm.tiles[total_blocks_m];
    const unsigned grid = min(gridDim.x, total);
    if (blockIdx.x >= grid) {
        return;
    }
    auto begin_of = [&](unsigned b) { return unsigned((unsigned long long)b * total / grid); };
    auto block_of = [&](unsigned x) { return unsigned(((unsigned long long)(x + 1) * grid - 1) / total); };
    const unsigned my_begin = begin_of(blockIdx.x);
    const unsigned my_end = begin_of(blockIdx.x + 1);
    const float score_scale = scale * kLog2e;

    int gblock = 0;
    auto segment_at = [&](unsigned x) {
        PrefillPackedSegment g;
        while (sm.tiles[gblock + 1] <= x) {
            ++gblock;
        }
        const uint16_t desc = sm.block_desc[gblock];
        const int si = int(desc & 0xffu);
        const int bm = int(desc >> 8);
        const PackedSlice sl = slices[si];
        g.gblock = gblock;
        g.block_m = bm;
        g.row_start = sl.row_start;
        g.rows = sl.row_len;
        g.start = sl.kv_start;
        g.state_idx = sl.state_idx;
        g.range = range_of(sl, bm);
        g.kv_head = int((x - sm.tiles[gblock]) / g.range.tiles);
        g.unit_begin = sm.tiles[gblock] + g.kv_head * g.range.tiles;
        g.begin = x;
        g.t_begin = x - g.unit_begin;
        g.t_end = min(my_end, g.unit_begin + g.range.tiles) - g.unit_begin;
        return g;
    };

    auto tile_at = [&](const PrefillPackedSegment& g, unsigned t) {
        const PrefillRange& range = g.range;
        PrefillTile tile;
        tile.input = t >= range.a_tiles;
        tile.p0 = tile.input ? range.b_lo + (t - range.a_tiles) * kPrefillKeys : range.lo + t * kPrefillKeys;
        tile.end = tile.input ? range.hi : range.a_end;
        const unsigned last = tile.p0 + kPrefillKeys - 1;
        tile.full = last < tile.end && last <= g.start + range.r_lo &&
                    (window == 0 || g.start + range.r_hi - tile.p0 < window);
        tile.biased = int(g.start + range.r_lo) - int(last) < int(extent);
        tile.near = g.start + range.r_hi - tile.p0 < extent;
        return tile;
    };

    auto k_cache_of = [&](const PrefillPackedSegment& g) {
        return reinterpret_cast<const typename F::Elem*>(states[size_t(g.state_idx) * 6 + 0]);
    };
    auto v_cache_of = [&](const PrefillPackedSegment& g) {
        return reinterpret_cast<const typename F::Elem*>(states[size_t(g.state_idx) * 6 + 1]);
    };
    auto k_in_of = [&](const PrefillPackedSegment& g) { return k_in + size_t(g.row_start) * kKvRow; };
    auto v_in_of = [&](const PrefillPackedSegment& g) { return v_in + size_t(g.row_start) * kKvRow; };

    auto copy_bf16 = [&](const PrefillPackedSegment& g, const PrefillTile& tile, __nv_bfloat16* dst,
                         const __nv_bfloat16* src, int thread, int threads) {
        const unsigned first = tile.input ? tile.p0 - g.start : tile.p0 % slots;
        const unsigned wrap = tile.input ? 0xffffffffu : slots;
        constexpr int kChunks = kHeadDim / 8;
        const int chunk = thread % kChunks;
#pragma unroll 4
        for (int row = thread / kChunks; row < kPrefillKeys; row += threads / kChunks) {
            const bool valid = tile.p0 + row < tile.end;
            unsigned source = first + row;
            source = source >= wrap ? source - wrap : source;
            const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 8;
            copy_async16(&dst[swizzle(row, chunk)], src + offset, valid);
        }
    };

    auto load = [&](const PrefillPackedSegment& g, const PrefillTile& tile, int stage) {
        const unsigned first = tile.input ? tile.p0 - g.start : tile.p0 % slots;
        const unsigned wrap = tile.input ? 0xffffffffu : slots;
        const typename F::Elem* kc = k_cache_of(g);
        const typename F::Elem* vc = v_cache_of(g);
        if constexpr (F::kFp4) {
            constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
            if (tile.input) {
                const __nv_bfloat16* kin = k_in_of(g);
                const __nv_bfloat16* vin = v_in_of(g);
                if constexpr (F::kFp4Group == 32) {
                    auto pack_group32 = [](const __nv_bfloat16* src, uint8_t& scale) {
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
                    };
#pragma unroll
                    for (int i = threadIdx.x; i < kPrefillKeys * F::kFp4Scales; i += kThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint4 kd = make_uint4(0, 0, 0, 0);
                        uint4 vd = make_uint4(0, 0, 0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 32;
                            kd = pack_group32(kin + offset, ks);
                            vd = pack_group32(vin + offset, vs);
                        }
                        *reinterpret_cast<uint4*>(&sm.k8[stage][row * kFp4HeadBytes + group * 16]) = kd;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][row * kFp4HeadBytes + group * 16]) = vd;
                        sm.k8[stage][kScalesAt + row * F::kFp4Scales + group] = ks;
                        sm.v8[stage][kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                } else {
                    auto pack_group = [](const __nv_bfloat16* src, uint8_t& scale) {
                        float lo[8], hi[8], vals[16];
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src), lo);
                        unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), hi);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] = lo[i];
                            vals[8 + i] = hi[i];
                        }
                        return fp4_group(vals, scale);
                    };
#pragma unroll
                    for (int i = threadIdx.x; i < kPrefillKeys * F::kFp4Scales; i += kThreads) {
                        const int row = i / F::kFp4Scales;
                        const int group = i % F::kFp4Scales;
                        const bool valid = tile.p0 + row < tile.end;
                        uint2 kd = make_uint2(0, 0);
                        uint2 vd = make_uint2(0, 0);
                        uint8_t ks = 0;
                        uint8_t vs = 0;
                        if (valid) {
                            const unsigned source = first + row;
                            const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + group * 16;
                            kd = pack_group(kin + offset, ks);
                            vd = pack_group(vin + offset, vs);
                        }
                        *reinterpret_cast<uint2*>(&sm.k8[stage][row * kFp4HeadBytes + group * 8]) = kd;
                        *reinterpret_cast<uint2*>(&sm.v8[stage][row * kFp4HeadBytes + group * 8]) = vd;
                        sm.k8[stage][kScalesAt + row * F::kFp4Scales + group] = ks;
                        sm.v8[stage][kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                }
            } else {
                constexpr int kChunks = kFp4HeadBytes / 16;
                const int chunk = threadIdx.x % kChunks;
#pragma unroll
                for (int row = threadIdx.x / kChunks; row < kPrefillKeys; row += kThreads / kChunks) {
                    const bool valid = tile.p0 + row < tile.end;
                    unsigned source = first + row;
                    source = source >= wrap ? source - wrap : source;
                    const unsigned slot = valid ? source : 0;
                    const size_t offset = fp4_data_f<F>(slot, g.kv_head) + chunk * 16;
                    copy_async16(&sm.k8[stage][row * kFp4HeadBytes + chunk * 16], kc + offset, valid);
                    copy_async16(&sm.v8[stage][row * kFp4HeadBytes + chunk * 16], vc + offset, valid);
                    if (chunk == 0) {
                        const size_t scales = fp4_scales_f<F>(slot, g.kv_head);
                        copy_async_scales<F::kFp4Scales>(&sm.k8[stage][kScalesAt + row * F::kFp4Scales],
                                                         kc + scales, valid);
                        copy_async_scales<F::kFp4Scales>(&sm.v8[stage][kScalesAt + row * F::kFp4Scales],
                                                         vc + scales, valid);
                    }
                }
            }
        } else if constexpr (kFp8) {
            constexpr int kChunks = kHeadDim / 16;
            const int chunk = threadIdx.x % kChunks;
            const __nv_bfloat16* kin = k_in_of(g);
            const __nv_bfloat16* vin = v_in_of(g);
#pragma unroll
            for (int row = threadIdx.x / kChunks; row < kPrefillKeys; row += kThreads / kChunks) {
                const bool valid = tile.p0 + row < tile.end;
                unsigned source = first + row;
                source = source >= wrap ? source - wrap : source;
                if (tile.input) {
                    uint4 kk = make_uint4(0, 0, 0, 0);
                    uint4 vv = make_uint4(0, 0, 0, 0);
                    if (valid) {
                        const size_t offset = size_t(source) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                        auto pack16 = [](const __nv_bfloat16* src) {
                            float a[8], b[8];
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src), a);
                            unpack_bf16x8(*reinterpret_cast<const uint4*>(src + 8), b);
                            return make_uint4(pack_e4m3x4(a[0], a[1], a[2], a[3]),
                                              pack_e4m3x4(a[4], a[5], a[6], a[7]),
                                              pack_e4m3x4(b[0], b[1], b[2], b[3]),
                                              pack_e4m3x4(b[4], b[5], b[6], b[7]));
                        };
                        kk = pack16(kin + offset);
                        vv = pack16(vin + offset);
                    }
                    if constexpr (kMma8) {
                        *reinterpret_cast<uint4*>(&sm.k8[stage][k8_offset(row, chunk)]) = kk;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][v8_offset(row, chunk)]) = vv;
                    } else {
                        *reinterpret_cast<uint4*>(&sm.k8[stage][row * kHeadDim + chunk * 16]) = kk;
                        *reinterpret_cast<uint4*>(&sm.v8[stage][row * kHeadDim + chunk * 16]) = vv;
                    }
                } else {
                    const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                    if constexpr (kMma8) {
                        copy_async16(&sm.k8[stage][k8_offset(row, chunk)], kc + offset, valid);
                        copy_async16(&sm.v8[stage][v8_offset(row, chunk)], vc + offset, valid);
                    } else {
                        copy_async16(&sm.k8[stage][row * kHeadDim + chunk * 16], kc + offset, valid);
                        copy_async16(&sm.v8[stage][row * kHeadDim + chunk * 16], vc + offset, valid);
                    }
                }
            }
        } else {
            copy_bf16(g, tile, sm.k[stage], tile.input ? k_in_of(g) : reinterpret_cast<const __nv_bfloat16*>(kc),
                      threadIdx.x, kThreads);
            copy_bf16(g, tile, sm.v[stage], tile.input ? v_in_of(g) : reinterpret_cast<const __nv_bfloat16*>(vc),
                      threadIdx.x, kThreads);
        }
        copy_async_commit();
    };

    auto load_bias = [&](const PrefillPackedSegment& g, const PrefillTile& tile) {
        const unsigned total_m = g.rows * kGroup;
        const unsigned m0 = g.block_m * kRows;
        const int top = int(tile.p0) + kPrefillKeys - 1;
#pragma unroll
        for (int i = lane; i < 16 * kBiasChunks; i += 32) {
            const int row = warp * 16 + i / kBiasChunks;
            const int c = i % kBiasChunks;
            const unsigned mg = m0 + row;
            const unsigned r = mg / kGroup;
            const int chunk = ((int(g.start + r) - top) >> 3) + c;
            const bool valid = mg < total_m && chunk >= 0 && (chunk + 1) * 8 <= int(extent);
            const __nv_bfloat16* src =
                bias + (size_t(g.row_start + r) * kHeads + g.kv_head * kGroup + mg % kGroup) * extent + chunk * 8;
            copy_async16(&sm.bias[row * kBiasStride + c * 8], valid ? src : bias, valid);
        }
        copy_async_commit();
    };

    uint32_t qa[kMma8 ? 1 : kHeadDim / 16][4];
    uint32_t qa8[kMma8 ? kHeadDim / 32 : 1][4];
    uint32_t qs[kMma8 ? kHeadDim / 32 : 1];
    float q_outer[2] = {1.f, 1.f};
    auto load_q8 = [&](const PrefillPackedSegment& g) {
        const unsigned total_m = g.rows * kGroup;
#if SIPHON_SM89
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head =
                size_t(g.row_start + (valid ? mg / kGroup : 0)) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
            float x[kHeadDim / 32][8];
            float amax = 0.f;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[s][j] = lo4[j];
                    x[s][4 + j] = hi4[j];
                    amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = __fmul_rn(amax, 1.f / 448.f);
            const float inv = amax > 0.f ? __fdiv_rn(448.f, amax) : 0.f;
            q_outer[i] = sc;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                qa8[s][i] = pack_e4m3x4(x[s][0] * inv, x[s][1] * inv, x[s][2] * inv, x[s][3] * inv);
                qa8[s][2 + i] = pack_e4m3x4(x[s][4] * inv, x[s][5] * inv, x[s][6] * inv, x[s][7] * inv);
            }
        }
#pragma unroll
        for (int s = 0; s < kHeadDim / 32; ++s) {
            qs[s] = 0x7f7f7f7fu;
        }
#else
        uint32_t scale[2][kHeadDim / 32];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
            const bool valid = mg < total_m;
            const size_t head =
                size_t(g.row_start + (valid ? mg / kGroup : 0)) * kHeads + g.kv_head * kGroup + mg % kGroup;
            const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 4;
#pragma unroll
            for (int s = 0; s < kHeadDim / 32; ++s) {
                float x[8];
                float lo4[4];
                float hi4[4];
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s) : make_uint2(0, 0), lo4);
                unpack_bf16x4(valid ? *reinterpret_cast<const uint2*>(row + 32 * s + 16) : make_uint2(0, 0), hi4);
                float amax = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = lo4[j];
                    x[4 + j] = hi4[j];
                    amax = fmaxf(amax, fmaxf(fabsf(lo4[j]), fabsf(hi4[j])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float raw = __fmul_rn(amax, 1.f / 448.f);
                const int exponent = max(((__float_as_int(raw) + 0x007fffff) & 0x7f800000) >> 23, 1);
                const float inverse = __int_as_float((254 - exponent) << 23);
                scale[i][s] = unsigned(exponent);
                qa8[s][i] = pack_e4m3x4(x[0] * inverse, x[1] * inverse, x[2] * inverse, x[3] * inverse);
                qa8[s][2 + i] = pack_e4m3x4(x[4] * inverse, x[5] * inverse, x[6] * inverse, x[7] * inverse);
            }
        }
#pragma unroll
        for (int s = 0; s < kHeadDim / 32; ++s) {
            qs[s] = lane & 1 ? scale[1][s] : scale[0][s];
        }
#endif
    };
    auto load_q = [&](const PrefillPackedSegment& g) {
        if constexpr (kMma8) {
            load_q8(g);
        } else {
            const unsigned total_m = g.rows * kGroup;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned mg = g.block_m * kRows + warp * 16 + lane / 4 + 8 * i;
                const bool valid = mg < total_m;
                const size_t head =
                    size_t(g.row_start + (valid ? mg / kGroup : 0)) * kHeads + g.kv_head * kGroup + mg % kGroup;
                const __nv_bfloat16* row = q + head * kHeadDim + (lane % 4) * 2;
#pragma unroll
                for (int s = 0; s < kHeadDim / 16; ++s) {
                    uint32_t lo = valid ? *reinterpret_cast<const uint32_t*>(row + 16 * s) : 0;
                    uint32_t hi = valid ? *reinterpret_cast<const uint32_t*>(row + 16 * s + 8) : 0;
                    if constexpr (F::kFp4) {
                        lo = bf16x2_to_f16x2(lo);
                        hi = bf16x2_to_f16x2(hi);
                    }
                    qa[s][i] = lo;
                    qa[s][2 + i] = hi;
                }
            }
        }
    };

    auto pv = [&](float (&o)[kHeadDim / 8][4], const uint32_t (&pa)[kPrefillKeys / 16][4],
                  const __nv_bfloat16* values) {
#pragma unroll
        for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < kHeadDim / 16; ++dp) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, values + swizzle(kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 2 * dp + (lane >> 4)));
                if constexpr (!kFp8) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        b[i] = bf16x2_to_f16x2(b[i]);
                    }
                }
                mma_f16(o[2 * dp], pa[kk], b[0], b[1]);
                mma_f16(o[2 * dp + 1], pa[kk], b[2], b[3]);
            }
        }
    };

    auto pv8 = [&](float (&o)[kHeadDim / 8][4], const uint32_t (&pa)[kPrefillKeys / 32][4]) {
#pragma unroll
        for (int kk = 0; kk < kPrefillKeys / 32; ++kk) {
#pragma unroll
            for (int dp = 0; dp < kHeadDim / 16; ++dp) {
                uint32_t b[4];
                const int dim = dp * 16 + (lane & 7) + 8 * (lane >> 4);
                ldmatrix_x4(b, reinterpret_cast<const uint8_t*>(sm.k[0]) + vt_offset(dim, 2 * kk + ((lane >> 3) & 1)));
                mma_fp8(o[2 * dp], pa[kk], b[0], b[1], 0x7f7f7f7fu);
                mma_fp8(o[2 * dp + 1], pa[kk], b[2], b[3], 0x7f7f7f7fu);
            }
        }
    };

    constexpr bool kSkew = !kFp8;
    const bool late = kSkew && warp >= kWarps / 2;
    uint32_t pending[kPrefillKeys / 16][4];
    bool has_pending = false;

    PrefillPackedSegment seg = segment_at(my_begin);
    int stage = 0;
    {
        const PrefillTile first = tile_at(seg, seg.t_begin);
        load(seg, first, 0);
        if (first.biased) {
            load_bias(seg, first);
        }
        load_q(seg);
    }

    for (;;) {
        const bool has_next = seg.unit_begin + seg.t_end < my_end;
        const PrefillPackedSegment next_seg = segment_at(has_next ? seg.unit_begin + seg.t_end : seg.begin);
        const unsigned total_m = seg.rows * kGroup;
        const unsigned m0 = seg.block_m * kRows;
        const int kv_head = seg.kv_head;

        int local[2];
        bool valid_row[2];
        unsigned position[2];
        size_t row_head[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            local[i] = warp * 16 + lane / 4 + 8 * i;
            const unsigned mg = m0 + local[i];
            valid_row[i] = mg < total_m;
            const unsigned r = valid_row[i] ? mg / kGroup : 0;
            position[i] = seg.start + r;
            row_head[i] = size_t(seg.row_start + r) * kHeads + kv_head * kGroup + mg % kGroup;
        }

        float m[2];
        float l[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            m[i] = -FLT_MAX;
            l[i] = 0.f;
            if (seg.t_begin == 0) {
                m[i] = valid_row[i] ? __bfloat162float(sinks[row_head[i]]) * kLog2e : 0.f;
                l[i] = lane % 4 == 0 ? kP : 0.f;
            }
        }
        float o[kHeadDim / 8][4] = {};
        constexpr bool kHasQOuter = SIPHON_SM89 && kMma8;
        const float row_score_scale[2] = {
            kHasQOuter ? score_scale * q_outer[0] : score_scale,
            kHasQOuter ? score_scale * q_outer[1] : score_scale,
        };

        for (unsigned t = seg.t_begin; t < seg.t_end; ++t) {
            const PrefillTile tile = tile_at(seg, t);
            copy_async_wait_all();
            __syncthreads();
            const bool last_tile = t + 1 == seg.t_end;
            const bool more = !last_tile || has_next;
            const PrefillPackedSegment& next_owner = last_tile ? next_seg : seg;
            const PrefillTile next = tile_at(next_owner, last_tile ? next_seg.t_begin : t + 1);
            if constexpr (kSkew) {
                if (more) {
                    copy_bf16(next_owner, next, sm.k[1 - stage],
                              next.input ? k_in_of(next_owner)
                                         : reinterpret_cast<const __nv_bfloat16*>(k_cache_of(next_owner)),
                              threadIdx.x, kThreads);
                    copy_async_commit();
                }
                if (late) {
                    if (has_pending) {
                        pv(o, pending, sm.v[1 - stage]);
                        has_pending = false;
                    }
                    asm volatile("bar.sync 1, %0;" ::"r"(kThreads / 2) : "memory");
                    if (more) {
                        copy_bf16(next_owner, next, sm.v[1 - stage],
                                  next.input ? v_in_of(next_owner)
                                             : reinterpret_cast<const __nv_bfloat16*>(v_cache_of(next_owner)),
                                  threadIdx.x - kThreads / 2, kThreads / 2);
                        copy_async_commit();
                    }
                }
            } else if (more) {
                load(next_owner, next, 1 - stage);
            }
            if constexpr (kMma8) {
                const int tt = lane % 4;
                const int base_key = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 2 * tt;
                const int pos = 32 * (lane / 8 % 2) + 16 * (lane / 4 % 2) + 4 * tt;
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int quad = 2 * (warp + kWarps * it) + lane / 16;
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int key = base_key + 8 * (j / 2) + j % 2;
                        w[j] = *reinterpret_cast<const uint32_t*>(&sm.v8[stage][v8_offset(key, quad / 4) + 4 * (quad % 4)]);
                    }
                    const uint32_t t0 = prmt(w[0], w[1], 0x5140u);
                    const uint32_t t1 = prmt(w[2], w[3], 0x5140u);
                    const uint32_t t2 = prmt(w[0], w[1], 0x7362u);
                    const uint32_t t3 = prmt(w[2], w[3], 0x7362u);
                    const uint32_t out4[4] = {prmt(t0, t1, 0x5410u), prmt(t0, t1, 0x7632u), prmt(t2, t3, 0x5410u),
                                              prmt(t2, t3, 0x7632u)};
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const int dim = 4 * quad + d;
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sm.k[0]) + vt_offset(dim, pos / 16) +
                                                     pos % 16) = out4[d];
                    }
                }
                __syncthreads();
            } else if constexpr (F::kFp4) {
                constexpr int kScalesAt = kPrefillKeys * kFp4HeadBytes;
                for (int i = threadIdx.x; i < kPrefillKeys * kFp4HeadScales; i += kThreads) {
                    const int row = i / kFp4HeadScales;
                    const int group = i % kFp4HeadScales;
                    const int s_group = group / (F::kFp4Group / 16);
#pragma unroll
                    for (int kv = 0; kv < 2; ++kv) {
                        const uint8_t* staged = kv == 0 ? sm.k8[stage] : sm.v8[stage];
                        const uint2 raw = *reinterpret_cast<const uint2*>(&staged[row * kFp4HeadBytes + group * 8]);
                        const __half2 sc = e4m3_half2(staged[kScalesAt + row * F::kFp4Scales + s_group]);
                        uint32_t h[8];
                        uint32_t lo[4];
                        uint32_t hi[4];
                        e2m1x8_to_f16x8(raw.x, lo);
                        e2m1x8_to_f16x8(raw.y, hi);
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            h[w] = hmul2_bits(lo[w], sc);
                            h[4 + w] = hmul2_bits(hi[w], sc);
                        }
                        __nv_bfloat16* dst = kv == 0 ? sm.k[0] : sm.v[0];
                        *reinterpret_cast<uint4*>(&dst[swizzle(row, 2 * group)]) = make_uint4(h[0], h[1], h[2], h[3]);
                        *reinterpret_cast<uint4*>(&dst[swizzle(row, 2 * group + 1)]) =
                            make_uint4(h[4], h[5], h[6], h[7]);
                    }
                }
                __syncthreads();
            } else if constexpr (kFp8) {
                for (int i = threadIdx.x; i < kPrefillKeys * 8; i += kThreads) {
                    const int row = i / 8;
                    const int chunk = i % 8;
                    uint4 lo4;
                    uint4 hi4;
                    e4m3x16_to_bf16(*reinterpret_cast<const uint4*>(&sm.k8[stage][row * kHeadDim + chunk * 16]), lo4,
                                    hi4);
                    *reinterpret_cast<uint4*>(&sm.k[0][swizzle(row, 2 * chunk)]) = lo4;
                    *reinterpret_cast<uint4*>(&sm.k[0][swizzle(row, 2 * chunk + 1)]) = hi4;
                    e4m3x16_to_f16(*reinterpret_cast<const uint4*>(&sm.v8[stage][row * kHeadDim + chunk * 16]), lo4,
                                   hi4);
                    *reinterpret_cast<uint4*>(&sm.v[0][swizzle(row, 2 * chunk)]) = lo4;
                    *reinterpret_cast<uint4*>(&sm.v[0][swizzle(row, 2 * chunk + 1)]) = hi4;
                }
                __syncthreads();
            }
            const __nv_bfloat16* keys = sm.k[kFp8 ? 0 : stage];
            const __nv_bfloat16* values = sm.v[kFp8 ? 0 : stage];

            float s[kPrefillKeys / 8][4] = {};
            if constexpr (kMma8) {
                const uint8_t* keys8 = sm.k8[stage];
#pragma unroll
                for (int ks = 0; ks < kHeadDim / 32; ++ks) {
#pragma unroll
                    for (int np = 0; np < kPrefillKeys / 16; ++np) {
                        uint32_t b[4];
                        const int key = np * 16 + (lane & 7) + 8 * (lane >> 4);
                        ldmatrix_x4(b, keys8 + k8_offset(key, 2 * ks + ((lane >> 3) & 1)));
                        mma_fp8(s[2 * np], qa8[ks], b[0], b[1], qs[ks]);
                        mma_fp8(s[2 * np + 1], qa8[ks], b[2], b[3], qs[ks]);
                    }
                }
            }
#pragma unroll
            for (int ks = 0; ks < (kMma8 ? 0 : kHeadDim / 16); ++ks) {
#pragma unroll
                for (int np = 0; np < kPrefillKeys / 16; ++np) {
                    uint32_t b[4];
                    ldmatrix_x4(b, keys + swizzle(np * 16 + (lane >> 4) * 8 + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
                    if constexpr (F::kFp4) {
                        mma_f16(s[2 * np], qa[ks], b[0], b[1]);
                        mma_f16(s[2 * np + 1], qa[ks], b[2], b[3]);
                    } else {
                        mma_bf16(s[2 * np], qa[ks], b[0], b[1]);
                        mma_bf16(s[2 * np + 1], qa[ks], b[2], b[3]);
                    }
                }
            }
            if (last_tile && has_next) {
                load_q(next_seg);
            }

            const __nv_bfloat16* bias_base[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int first = int(position[i]) - int(tile.p0 + kPrefillKeys - 1);
                bias_base[i] = sm.bias + local[i] * kBiasStride + (first & 7) + kPrefillKeys - 1 - (lane % 4) * 2;
            }
            if (tile.full && !tile.biased) {
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s[n][e] *= row_score_scale[e / 2];
                    }
                }
            } else if (tile.full && tile.near) {
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float b = __bfloat162float(bias_base[e / 2][-(n * 8 + e % 2)]);
                        s[n][e] = fmaf(b, kLog2e, s[n][e] * row_score_scale[e / 2]);
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e / 2;
                        const int j = n * 8 + (lane % 4) * 2 + e % 2;
                        const unsigned p = tile.p0 + j;
                        const unsigned distance = position[i] - p;
                        const bool visible = p < tile.end && p <= position[i] && (window == 0 || distance < window);
                        float x = s[n][e] * row_score_scale[i];
                        if (tile.biased && distance < extent) {
                            x = fmaf(__bfloat162float(bias_base[i][-(n * 8 + e % 2)]), kLog2e, x);
                        }
                        s[n][e] = visible ? x : -INFINITY;
                    }
                }
            }

            if (more && next.biased) {
                __syncwarp();
                load_bias(next_owner, next);
            }

            float factor[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = m[i];
#pragma unroll
                for (int n = 0; n < kPrefillKeys / 8; ++n) {
                    mx = fmaxf(mx, fmaxf(s[n][2 * i], s[n][2 * i + 1]));
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                factor[i] = exp2_ftz(m[i] - mx);
                m[i] = mx;
            }
            const float offset[2] = {m[0] - kPLog2, m[1] - kPLog2};
            float sum[2] = {0.f, 0.f};
#pragma unroll
            for (int n = 0; n < kPrefillKeys / 8; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s[n][e] = exp2_ftz(s[n][e] - offset[e / 2]);
                    sum[e / 2] += s[n][e];
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                l[i] = fmaf(l[i], factor[i], sum[i]);
            }
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                o[n][0] *= factor[0];
                o[n][1] *= factor[0];
                o[n][2] *= factor[1];
                o[n][3] *= factor[1];
            }

            if constexpr (kMma8) {
                uint32_t pa8[kPrefillKeys / 32][4];
#pragma unroll
                for (int kk = 0; kk < kPrefillKeys / 32; ++kk) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int n = 4 * kk + 2 * (j / 2);
                        const int e = 2 * (j % 2);
                        pa8[kk][j] = pack_e4m3x4(s[n][e], s[n][e + 1], s[n + 1][e], s[n + 1][e + 1]);
                    }
                }
                pv8(o, pa8);
            } else {
                uint32_t pa[kPrefillKeys / 16][4];
#pragma unroll
                for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
                    pa[kk][0] = pack_f16x2(s[2 * kk][0], s[2 * kk][1]);
                    pa[kk][1] = pack_f16x2(s[2 * kk][2], s[2 * kk][3]);
                    pa[kk][2] = pack_f16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                    pa[kk][3] = pack_f16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                }
                if (late) {
#pragma unroll
                    for (int kk = 0; kk < kPrefillKeys / 16; ++kk) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            pending[kk][i] = pa[kk][i];
                        }
                    }
                    has_pending = true;
                } else {
                    pv(o, pa, values);
                }
            }
            stage ^= 1;
        }
        if (has_pending) {
            pv(o, pending, sm.v[1 - stage]);
            has_pending = false;
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }

        if (seg.t_begin != 0 || seg.t_end != seg.range.tiles) {
            float* slot = partials + size_t(2 * blockIdx.x + (seg.begin != my_begin)) * kSlot;
            float4* slot_o = reinterpret_cast<float4*>(slot) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                __stcg(slot_o + n * 32, make_float4(o[n][0], o[n][1], o[n][2], o[n][3]));
            }
            if (lane % 4 == 0) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    __stcg(slot + kRows * kHeadDim + local[i], m[i]);
                    __stcg(slot + kRows * kHeadDim + kRows + local[i], l[i]);
                }
            }
            __syncthreads();
            unsigned* counter = &counters[seg.gblock * kKvHeads + kv_head];
            const unsigned first_block = block_of(seg.unit_begin);
            const unsigned last_block = block_of(seg.unit_begin + seg.range.tiles - 1);
            if (threadIdx.x == 0) {
                __threadfence();
                sm.last = atomicAdd(counter, 1u) == last_block - first_block;
                __threadfence();
            }
            __syncthreads();
            const bool combine = sm.last;
            if (combine) {
                {
                    const float* first =
                        partials + size_t(2 * first_block + (seg.unit_begin > begin_of(first_block))) * kSlot;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        m[i] = __ldcg(first + kRows * kHeadDim + local[i]);
                        l[i] = __ldcg(first + kRows * kHeadDim + kRows + local[i]);
                    }
                    const float4* first_o = reinterpret_cast<const float4*>(first) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(first_o + n * 32);
                        o[n][0] = p.x;
                        o[n][1] = p.y;
                        o[n][2] = p.z;
                        o[n][3] = p.w;
                    }
                }
                for (unsigned b = first_block + 1; b <= last_block; ++b) {
                    const float* other = partials + size_t(2 * b + (seg.unit_begin > begin_of(b))) * kSlot;
                    float own[2];
                    float theirs[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float mo = __ldcg(other + kRows * kHeadDim + local[i]);
                        const float lo = __ldcg(other + kRows * kHeadDim + kRows + local[i]);
                        const float mx = fmaxf(m[i], mo);
                        own[i] = exp2_ftz(m[i] - mx);
                        theirs[i] = exp2_ftz(mo - mx);
                        m[i] = mx;
                        l[i] = fmaf(l[i], own[i], lo * theirs[i]);
                    }
                    const float4* other_o =
                        reinterpret_cast<const float4*>(other) + warp * (kHeadDim / 8) * 32 + lane;
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const float4 p = __ldcg(other_o + n * 32);
                        o[n][0] = fmaf(o[n][0], own[0], p.x * theirs[0]);
                        o[n][1] = fmaf(o[n][1], own[0], p.y * theirs[0]);
                        o[n][2] = fmaf(o[n][2], own[1], p.z * theirs[1]);
                        o[n][3] = fmaf(o[n][3], own[1], p.w * theirs[1]);
                    }
                }
                if (threadIdx.x == 0) {
                    *counter = 0;
                }
            }
            __syncthreads();
            if (!combine) {
                if (!has_next) {
                    break;
                }
                seg = next_seg;
                continue;
            }
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!valid_row[i]) {
                continue;
            }
            const float inv = 1.f / l[i];
            __nv_bfloat16* dst = out + row_head[i] * kHeadDim + (lane % 4) * 2;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                *reinterpret_cast<__nv_bfloat162*>(dst + 8 * n) =
                    __floats2bfloat162_rn(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
            }
        }
        if (!has_next) {
            break;
        }
        seg = next_seg;
    }
}

}  // namespace

// Ragged packed multi-slice KV append across all `m = gridDim.x` rows: each row appends
// into its own slice's KV cache (words 0 and 1 of `states`) at `(kv_start + local) % slots`,
// skipping overwritten rows when a slice's length exceeds `slots`.
extern "C" __global__ void __launch_bounds__(128)
kv_append_rows_packed_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v,
                           const unsigned long long* states, const PackedSlice* slices,
                           int num_slices, unsigned slots) {
    const uint32_t row = blockIdx.x;
    const int si = find_packed_slice(slices, num_slices, row);
    const PackedSlice sl = slices[si];
    const uint32_t local = row - sl.row_start;
    if (local + slots < sl.row_len) {
        return;
    }
    __nv_bfloat16* k_cache = reinterpret_cast<__nv_bfloat16*>(states[size_t(sl.state_idx) * 6 + 0]);
    __nv_bfloat16* v_cache = reinterpret_cast<__nv_bfloat16*>(states[size_t(sl.state_idx) * 6 + 1]);
    const size_t i = threadIdx.x * 8;
    const size_t src = size_t(row) * kKvRow + i;
    const size_t dst = size_t((sl.kv_start + local) % slots) * kKvRow + i;
    *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k + src);
    *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v + src);
}

extern "C" __global__ void __launch_bounds__(128)
kv_append_rows_packed_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v,
                          const unsigned long long* states, const PackedSlice* slices,
                          int num_slices, unsigned slots) {
    const uint32_t row = blockIdx.x;
    const int si = find_packed_slice(slices, num_slices, row);
    const PackedSlice sl = slices[si];
    const uint32_t local = row - sl.row_start;
    if (local + slots < sl.row_len) {
        return;
    }
    uint8_t* k_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 0]);
    uint8_t* v_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 1]);
    const size_t i = threadIdx.x * 8;
    const size_t src = size_t(row) * kKvRow + i;
    const size_t dst = size_t((sl.kv_start + local) % slots) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + src), x);
    *reinterpret_cast<uint2*>(k_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + src), x);
    *reinterpret_cast<uint2*>(v_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

extern "C" __global__ void __launch_bounds__(64)
kv_append_rows_packed_fp4(const __nv_bfloat16* k, const __nv_bfloat16* v,
                          const unsigned long long* states, const PackedSlice* slices,
                          int num_slices, unsigned slots) {
    const uint32_t row = blockIdx.x;
    const int si = find_packed_slice(slices, num_slices, row);
    const PackedSlice sl = slices[si];
    const uint32_t local = row - sl.row_start;
    if (local + slots < sl.row_len) {
        return;
    }
    uint8_t* k_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 0]);
    uint8_t* v_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 1]);
    const int head = threadIdx.x / kFp4HeadScales;
    const int group = threadIdx.x % kFp4HeadScales;
    const size_t src = size_t(row) * kKvRow + threadIdx.x * 16;
    const unsigned slot = (sl.kv_start + local) % slots;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const __nv_bfloat16* x = kv == 0 ? k : v;
        float lo[8];
        float hi[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src), lo);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src + 8), hi);
        float vals[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = lo[i];
            vals[8 + i] = hi[i];
        }
        uint8_t scale;
        const uint2 data = fp4_group(vals, scale);
        uint8_t* cache = kv == 0 ? k_cache : v_cache;
        *reinterpret_cast<uint2*>(cache + fp4_data(slot, head) + group * 8) = data;
        cache[fp4_scales(slot, head) + group] = scale;
    }
}

extern "C" __global__ void __launch_bounds__(32)
kv_append_rows_packed_fp4_g32(const __nv_bfloat16* k, const __nv_bfloat16* v,
                              const unsigned long long* states, const PackedSlice* slices,
                              int num_slices, unsigned slots) {
    const uint32_t row = blockIdx.x;
    const int si = find_packed_slice(slices, num_slices, row);
    const PackedSlice sl = slices[si];
    const uint32_t local = row - sl.row_start;
    if (local + slots < sl.row_len) {
        return;
    }
    uint8_t* k_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 0]);
    uint8_t* v_cache = reinterpret_cast<uint8_t*>(states[size_t(sl.state_idx) * 6 + 1]);
    const int head = threadIdx.x / kFp4G32HeadScales;
    const int group = threadIdx.x % kFp4G32HeadScales;
    const size_t src = size_t(row) * kKvRow + threadIdx.x * 32;
    const unsigned slot = (sl.kv_start + local) % slots;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const __nv_bfloat16* x = kv == 0 ? k : v;
        float vals[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float tmp[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(x + src + 8 * q), tmp);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[8 * q + j] = tmp[j];
            }
        }
        uint8_t scale;
        const uint4 data = fp4_group32(vals, scale);
        uint8_t* cache = kv == 0 ? k_cache : v_cache;
        *reinterpret_cast<uint4*>(cache + fp4_data_f<Fp4G32Format>(slot, head) + group * 16) = data;
        cache[fp4_scales_f<Fp4G32Format>(slot, head) + group] = scale;
    }
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_packed_fp4(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                             const __nv_bfloat16* v_in, const unsigned long long* states,
                             const PackedSlice* slices, const uint32_t* block_descs,
                             const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                             float* partials, unsigned* counters, __nv_bfloat16* out,
                             unsigned total_blocks_m, unsigned slots, unsigned window,
                             unsigned extent, unsigned input_keys, float scale) {
    prefill_attention_packed<Fp4Format, kPrefillWarps>(
        q, k_in, v_in, states, slices, block_descs, bias, sinks, partials, counters, out,
        total_blocks_m, slots, window, extent, input_keys, scale);
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_packed_fp4_g32(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                                 const __nv_bfloat16* v_in, const unsigned long long* states,
                                 const PackedSlice* slices, const uint32_t* block_descs,
                                 const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                                 float* partials, unsigned* counters, __nv_bfloat16* out,
                                 unsigned total_blocks_m, unsigned slots, unsigned window,
                                 unsigned extent, unsigned input_keys, float scale) {
    prefill_attention_packed<Fp4G32Format, kPrefillWarps>(
        q, k_in, v_in, states, slices, block_descs, bias, sinks, partials, counters, out,
        total_blocks_m, slots, window, extent, input_keys, scale);
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_packed_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                              const __nv_bfloat16* v_in, const unsigned long long* states,
                              const PackedSlice* slices, const uint32_t* block_descs,
                              const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                              float* partials, unsigned* counters, __nv_bfloat16* out,
                              unsigned total_blocks_m, unsigned slots, unsigned window,
                              unsigned extent, unsigned input_keys, float scale) {
    prefill_attention_packed<Bf16Format, kPrefillWarps>(
        q, k_in, v_in, states, slices, block_descs, bias, sinks, partials, counters, out,
        total_blocks_m, slots, window, extent, input_keys, scale);
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_packed_fp8(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                             const __nv_bfloat16* v_in, const unsigned long long* states,
                             const PackedSlice* slices, const uint32_t* block_descs,
                             const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                             float* partials, unsigned* counters, __nv_bfloat16* out,
                             unsigned total_blocks_m, unsigned slots, unsigned window,
                             unsigned extent, unsigned input_keys, float scale) {
    prefill_attention_packed<Fp8Format, kPrefillWarps>(
        q, k_in, v_in, states, slices, block_descs, bias, sinks, partials, counters, out,
        total_blocks_m, slots, window, extent, input_keys, scale);
}

extern "C" __global__ void __launch_bounds__(kPrefillWarps * 32)
prefill_attention_packed_fp8_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_in,
                                 const __nv_bfloat16* v_in, const unsigned long long* states,
                                 const PackedSlice* slices, const uint32_t* block_descs,
                                 const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                                 float* partials, unsigned* counters, __nv_bfloat16* out,
                                 unsigned total_blocks_m, unsigned slots, unsigned window,
                                 unsigned extent, unsigned input_keys, float scale) {
    prefill_attention_packed<Fp8MmaFormat, kPrefillWarps>(
        q, k_in, v_in, states, slices, block_descs, bias, sinks, partials, counters, out,
        total_blocks_m, slots, window, extent, input_keys, scale);
}

// The launcher passes PREFILL_PACKED_SHARED_BYTES of dynamic shared memory.
static_assert(sizeof(PrefillPackedShared<Bf16Format, kPrefillWarps>) <= 85248);
static_assert(sizeof(PrefillPackedShared<Fp8Format, kPrefillWarps>) <= 85248);
static_assert(sizeof(PrefillPackedShared<Fp8MmaFormat, kPrefillWarps>) <= 85248);
static_assert(sizeof(PrefillPackedShared<Fp4Format, kPrefillWarps>) <= 85248);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4HeadScales) <=
              PrefillPackedShared<Fp4Format, kPrefillWarps>::kStaged);


// ---------------------------------------------------------------------------
// Attention of the 1 to 8 rows of a step, such as a speculative verify, at positions
// p0 .. p0 + m - 1 (p0 = *start), before their keys and values are appended. Row j
// attends causally over the keys at positions up to p0 + j within the window, as a
// decode step at that position would after appending, with the relative bias and sink of
// its own row.
//
// Each row's keys split by their distance d from the row. The keys at d >= 8 come from
// the cache as it is: the rows' new keys sit at d <= 7 from every row that sees them, so
// these keys are the same whichever rows the call holds. Two extra blocks per KV head (the
// recent blocks, rows 0 .. 3 and 4 .. 7) take d = 0 .. 7 and the sink, reading each key
// from the cache or, for the rows' own keys, from k_new and v_new rounded as the append
// rounds them. An earlier row still sees the old entry of the slot a later row's key goes
// to, at d >= slots - 7, when the ring has fewer than window + m - 1 slots.
//
// The other kRowsBlocks blocks of a KV head cut the cache slots into splits of 64 by
// absolute slot: block b takes splits b, b + kRowsBlocks, and so on, up to the last live
// slot. Warp w of a block takes keys 16 w .. 16 w + 15 of each of its splits, in a chunk,
// with its own copies in flight and its own running max, sums and outputs. Per chunk it
// computes S^T = K Q^T and O^T += V^T P^T with mma.sync.m16n8k16 and F32 accumulators.
// The query rows of the KV head (3 heads x m rows, qi = 3 j + h) are the N dimension, in
// ceil(3 m / 8) tiles of 8, so that the keys fill the M dimension of S and the head dims
// that of O. Numerics follow prefill attention: S in BF16 for a BF16 cache and in F16 for
// an E4M3 cache (E4M3 converts to F16 exactly, and a BF16 query is exact in F16 from
// 2^-14 up), the scale multiplies the F32 dot product, and P V runs in F16 with weights
// scaled by 2^15 and values converted to F16. The softmax sums add the F32 weights. The
// block merges its 4 warps in a fixed order and writes one partial output, max and sum
// per query row. The last blocks of the KV head to finish add the partials of the blocks
// in order, then the row's recent partial (rows_combine).
//
// Keys a row must not see score -inf and weigh exactly zero, so their products add
// exact zeros, and blocks without any of its keys leave max -FLT_MAX, sum 0 and output 0,
// which add nothing. Every element of S and of O^T depends only on its query row's column
// of Q and P and the chunk's keys, and each key's place in a chunk depends only on its
// slot. So a row's result depends only on its position, its query and the cache, never
// on m or the other rows: a call of one row at position p0 + j gives it bit for bit.
// ---------------------------------------------------------------------------

namespace {

constexpr int kRowsMax = 8;
// Query rows per KV head: 3 heads of up to 8 rows.
constexpr int kRowsQueries = kGroup * kRowsMax;
constexpr int kRowsWarps = 4;
constexpr int kRowsThreads = kRowsWarps * 32;
// Keys per warp chunk, the M dimension of one mma tile, and slots per split.
constexpr int kRowsChunk = 16;
constexpr int kRowsSplitSlots = kRowsWarps * kRowsChunk;
// Split blocks per KV head, and the partials per query row: theirs and the recent one.
constexpr int kRowsBlocks = 32;
constexpr int kRowsParts = kRowsBlocks + 1;
// Recent blocks per KV head, one row per warp.
constexpr int kRowsRecentBlocks = 2;
// Distances the recent blocks take. A row sees the new keys of rows before it at
// distances up to kRowsMax - 1.
constexpr int kRowsRecent = 8;
static_assert(kRowsRecent >= kRowsMax && kRowsRecent == 8);

// Chunks each warp keeps in flight: one for BF16 (each warp refills its key and value
// tiles as soon as it has read them), three for E4M3, within two blocks per SM.
template <class F>
struct RowsStages;
template <>
struct RowsStages<Bf16Format> {
    static constexpr int kValue = 1;
};
template <>
struct RowsStages<Fp8Format> {
#if SIPHON_SM89
    // On sm_89 (100 KiB SMEM/SM), 2 stages = 32 KiB/CTA fits 3 CTAs/SM (12 warps/SM) for
    // NT=1/batch kernels and preserves 36 KiB L1 cache for NT=2/3 (vs 48 KiB -> 2 CTAs/SM
    // and only 4 KiB L1). Sliding windows (1024 slots / 16 splits = 1 chunk/warp) never use
    // a 3rd stage anyway.
    static constexpr int kValue = 2;
#else
    static constexpr int kValue = 3;
#endif
};
template <>
struct RowsStages<Fp4Format> {
    static constexpr int kValue = 3;
};
template <>
struct RowsStages<Fp4G32Format> {
    static constexpr int kValue = 3;
};

template <class F>
struct alignas(16) RowsShared {
    static constexpr int kStages = RowsStages<F>::kValue;
    // Each warp's key and value chunks, [16, 128], 16-byte chunk c of row r at c ^ (r & 7);
    // NVFP4: [16, 64] bytes, chunk c of row r at c ^ (r & 3), then [16, 4 or 8] scales.
    static constexpr int kTileElems =
        F::kFp4 ? kRowsChunk * (kFp4HeadBytes + F::kFp4Scales) : kRowsChunk * kHeadDim;
    typename F::Elem k[kRowsWarps][kStages][kTileElems];
    typename F::Elem v[kRowsWarps][kStages][kTileElems];
};
// Where a warp's NVFP4 tile keeps its scales.
constexpr int kRowsFp4Scales = kRowsChunk * kFp4HeadBytes;

// What a split block keeps in the chunks' place once its warps are done: two sums of
// scaled warp outputs, and each warp's max and sum per query row.
// Element (qi, dim) of a sum sits at column rows_merge_column(dim) of row qi: the padding
// and the XOR keep the lanes of a warp, which hold 8 dims 16 apart, on distinct banks.
constexpr int kRowsMergeStride = kHeadDim + 4;
__device__ __forceinline__ int rows_merge_column(int dim) {
    return dim ^ ((dim >> 4) & 7);
}
struct RowsMerge {
    float o[2][kRowsQueries][kRowsMergeStride];
    float m[kRowsWarps][kRowsQueries];
    float l[kRowsWarps][kRowsQueries];
};
static_assert(sizeof(RowsMerge) <= sizeof(RowsShared<Bf16Format>));

// What a combining block keeps in shared memory: its arrival order among the KV head's
// blocks, and the rescale factor of every partial and the combined sum of up to kRowsWarps
// query rows at once. On non-GB202 GPUs (`!SIPHON_CLUSTER16`: all sm_89 Ada cards and
// smaller sm_120a Blackwell cards), 12 combiners x 2 queries lets sliding-window
// attention_rows launch fewer blocks/head (e.g. 16 split + 2 recent = 18 blocks/head,
// 144 blocks = 1 exact wave on 128 SMs). On GB202 (`SIPHON_CLUSTER16=1`, 170-188 SMs),
// 24 combiners x 1 query keeps 1 query/combiner for all W=1..8 while `ops/attention.rs`
// clamps sliding `rows_blocks` to `max(19, 3 * rows)` (1 wave for W=1..7).
#if !SIPHON_CLUSTER16
constexpr int kRowsCombineQueries = 2;
constexpr int kRowsCombiners = 12;
#else
constexpr int kRowsCombineQueries = 1;
constexpr int kRowsCombiners = 24;
#endif
struct RowsCombine {
    float factor[kRowsWarps][kRowsParts];
    float total[kRowsWarps];
    unsigned arrival;
};
static_assert(kRowsCombiners * kRowsCombineQueries == kRowsQueries);

// Four BF16 values rounded as the cache stores and reads them back.
template <class F>
__device__ __forceinline__ void rows_cache_values4(float (&v)[4]) {
    if constexpr (sizeof(typename F::Elem) == 1 && !F::kFp4) {
        unpack_e4m3x4(pack_e4m3x4(v[0], v[1], v[2], v[3]), v);
    }
}

template <int N>
__device__ __forceinline__ void copy_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// The 8x8 B16 matrix of a fragment, transposed.
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
    uint32_t r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a warp's [16, 128] chunk tile.
template <class F>
__device__ __forceinline__ int rows_offset(int row, int chunk) {
    if constexpr (F::kFp4) {
        return row * kFp4HeadBytes + ((chunk ^ (row & 3)) << 4);
    }
    constexpr int kRowBytes = kHeadDim * int(sizeof(typename F::Elem));
    return row * kRowBytes + ((chunk ^ (row & 7)) << 4);
}

// Starts copying the 16 keys or values of KV head `kv_head` from slot `first` into a
// warp's tile; slots at or past `end` read as zeros. Every lane of the warp calls it.
template <class F>
__device__ __forceinline__ void rows_copy_chunk(typename F::Elem* dst, const typename F::Elem* cache, int kv_head,
                                                unsigned first, unsigned end, int lane) {
    const uint64_t policy = l2_evict_first();
    if constexpr (F::kFp4) {
        // 4 data chunks per row, two per lane, and lanes 0 .. 15 copy row lane's scales.
        constexpr int kChunks = kFp4HeadBytes / 16;
#pragma unroll
        for (int k = 0; k < kRowsChunk * kChunks / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = i / kChunks;
            const int chunk = i % kChunks;
            const unsigned slot = first + row;
            const bool valid = slot < end;
            copy_async16_evict(reinterpret_cast<char*>(dst) + rows_offset<F>(row, chunk),
                               cache + fp4_data_f<F>(valid ? slot : 0, kv_head) + chunk * 16, valid, policy);
        }
        if (lane < kRowsChunk) {
            const unsigned slot = first + lane;
            const bool valid = slot < end;
            // Keep scales at normal L2 priority so sibling KV-head CTAs share the 32-/64-B sector.
            copy_async_scales<F::kFp4Scales>(
                reinterpret_cast<char*>(dst) + kRowsFp4Scales + lane * F::kFp4Scales,
                cache + fp4_scales_f<F>(valid ? slot : 0, kv_head), valid);
        }
        return;
    }
    constexpr int kChunks = kHeadDim * int(sizeof(typename F::Elem)) / 16;
    constexpr int kElems = 16 / int(sizeof(typename F::Elem));
#pragma unroll
    for (int k = 0; k < kRowsChunk * kChunks / 32; ++k) {
        const int i = lane + 32 * k;
        const int row = i / kChunks;
        const int chunk = i % kChunks;
        const unsigned slot = first + row;
        const bool valid = slot < end;
        const size_t offset = size_t(valid ? slot : 0) * kKvRow + kv_head * kHeadDim + chunk * kElems;
        copy_async16_evict(reinterpret_cast<char*>(dst) + rows_offset<F>(row, chunk), cache + offset, valid, policy);
    }
}

// Distance from slot `slot` to a row's newest slot in a cache of `slots` slots.
__device__ __forceinline__ unsigned rows_distance(unsigned newest, unsigned slot, unsigned slots) {
    return newest >= slot ? newest - slot : newest + slots - slot;
}

// Four cache elements as loaded, and as F32.
template <class F>
struct RowsRaw4;
template <>
struct RowsRaw4<Bf16Format> {
    using Type = uint2;
    __device__ static void unpack(uint2 raw, float (&v)[4]) { unpack_bf16x4(raw, v); }
};
template <>
struct RowsRaw4<Fp8Format> {
    using Type = uint32_t;
    __device__ static void unpack(uint32_t raw, float (&v)[4]) { unpack_e4m3x4(raw, v); }
};
template <>
struct RowsRaw4<Fp4Format> {
    using Type = uint32_t;
    // Two bytes of E2M1 pairs, then the scale.
    __device__ static void unpack(uint32_t raw, float (&v)[4]) {
#if SIPHON_SM89
        const float sc = e4m3_to_f32_scaled_sm89<112>(uint8_t(raw >> 16));
        const float2 a = e2m1x2_to_f32x2_m112_sm89(raw);
        const float2 b = e2m1x2_to_f32x2_m112_sm89(raw >> 8);
#else
        uint32_t h[2];
        e2m1x4_to_f16x4(raw & 0xffffu, h);
        const float sc = e4m3_value(uint8_t(raw >> 16));
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
#endif
        v[0] = a.x * sc;
        v[1] = a.y * sc;
        v[2] = b.x * sc;
        v[3] = b.y * sc;
    }
};
template <>
struct RowsRaw4<Fp4G32Format> : RowsRaw4<Fp4Format> {};

// A recent block: each row's keys at distances 0 .. 7 and its sink. Warp w of recent block
// r takes row 4 r + w. Lane l scores key d = l % 8 over dims 32 (l / 8) .. 32 (l / 8) + 31
// for the 3 heads, adds the 4 parts by a butterfly, and adds the weighted values of dims
// 4 l .. 4 l + 3 over d = 0 .. 7 in order. Writes partial kRowsBlocks of each query row.
// Every load goes out first, from both places a key or value may come from (row 0 or slot 0
// where one does not apply), so that the block waits for memory once.
template <class F, bool kDirectCombine = false, bool kTree = false>
__device__ __forceinline__ void rows_recent(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                            const __nv_bfloat16* v_new, const typename F::Elem* k_cache,
                                            const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                            const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                            float* partial_sum, unsigned start, int rows, unsigned slots,
                                            unsigned window, unsigned extent, float scale, int recent_block,
                                            const RowsMerge* mg = nullptr, __nv_bfloat16* out = nullptr,
                                            const __nv_bfloat16* gate = nullptr,
                                            const uint32_t* tree_depth = nullptr,
                                            const int* tree_attn_anc = nullptr) {
    using Raw4 = typename RowsRaw4<F>::Type;
    constexpr int kElems = F::kChunkElems;
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int head0 = kv_head * kGroup;
    const int d = lane % kRowsRecent;
    const int part = lane / kRowsRecent;
    static_assert(kRowsRecentBlocks * kRowsWarps == kRowsMax);
    const int j = recent_block * kRowsWarps + warp;
    if (j >= rows) {
        return;
    }
    const int row_depth = kTree ? int(tree_depth[j]) : j;
    const unsigned position = start + unsigned(row_depth);
    const unsigned newest = position % slots;
    // Whether key `dist` exists, whether it is a row's new key, and its slot otherwise.
    const auto exists = [&](int dist) { return unsigned(dist) <= position && (window == 0 || unsigned(dist) < window); };
    const auto old_slot = [&](int dist) {
        return exists(dist) && dist > row_depth ? (newest >= unsigned(dist) ? newest - dist : newest + slots - dist) : 0u;
    };
    const auto anc_row = [&](int dist) {
        if constexpr (kTree) {
            return tree_attn_anc[j * kRowsRecent + dist];
        } else {
            return dist <= j ? j - dist : -1;
        }
    };

    uint4 key_new[4];
    uint4 key_old[32 / kElems];
    uint16_t key_old_scales = 0;
    uint4 q_raw[kGroup][4];
    unsigned short bias_raw[kGroup];
    unsigned short sink_raw[kGroup];
    uint2 value_new[kRowsRecent];
    Raw4 value_old[kRowsRecent];
    {
        const int anc_d = anc_row(d);
        const __nv_bfloat16* src = k_new + (size_t(anc_d >= 0 ? anc_d : 0) * kKvHeads + kv_head) * kHeadDim + 32 * part;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            key_new[c] = *reinterpret_cast<const uint4*>(src + 8 * c);
        }
        if constexpr (F::kFp4) {
            key_old[0] = *reinterpret_cast<const uint4*>(k_cache + fp4_data_f<F>(old_slot(d), kv_head) + 16 * part);
            if constexpr (F::kFp4Group == 32) {
                const uint8_t s = k_cache[fp4_scales_f<F>(old_slot(d), kv_head) + part];
                key_old_scales = uint16_t(s) | (uint16_t(s) << 8);
            } else {
                key_old_scales =
                    *reinterpret_cast<const uint16_t*>(k_cache + fp4_scales_f<F>(old_slot(d), kv_head) + 2 * part);
            }
        } else {
            const typename F::Elem* old = k_cache + size_t(old_slot(d)) * kKvRow + kv_head * kHeadDim + 32 * part;
#pragma unroll
            for (int c = 0; c < 32 / kElems; ++c) {
                key_old[c] = *reinterpret_cast<const uint4*>(old + kElems * c);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const size_t query = size_t(j) * kHeads + head0 + h;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            q_raw[h][c] = *reinterpret_cast<const uint4*>(q + query * kHeadDim + 32 * part + 8 * c);
        }
        bias_raw[h] = __bfloat16_as_ushort(bias[query * extent + min(unsigned(d), extent - 1)]);
        sink_raw[h] = __bfloat16_as_ushort(sinks[query]);
    }
#pragma unroll
    for (int key_d = 0; key_d < kRowsRecent; ++key_d) {
        const int anc_kd = anc_row(key_d);
        value_new[key_d] = *reinterpret_cast<const uint2*>(
            v_new + (size_t(anc_kd >= 0 ? anc_kd : 0) * kKvHeads + kv_head) * kHeadDim + 4 * lane);
        if constexpr (F::kFp4) {
            // Two data bytes in the low half, the group's scale above them.
            constexpr int kGroupLanes = F::kFp4Group / 4;
            value_old[key_d] =
                Raw4(*reinterpret_cast<const uint16_t*>(v_cache + fp4_data_f<F>(old_slot(key_d), kv_head) + 2 * lane)) |
                Raw4(v_cache[fp4_scales_f<F>(old_slot(key_d), kv_head) + lane / kGroupLanes]) << 16;
        } else {
            value_old[key_d] = *reinterpret_cast<const Raw4*>(v_cache + size_t(old_slot(key_d)) * kKvRow +
                                                              kv_head * kHeadDim + 4 * lane);
        }
    }

    // Key d of this row, dims 32 part .. 32 part + 31, as attention reads it.
    float key[32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float lo[4], hi[4];
        unpack_bf16x4(make_uint2(key_new[c].x, key_new[c].y), lo);
        unpack_bf16x4(make_uint2(key_new[c].z, key_new[c].w), hi);
        rows_cache_values4<F>(lo);
        rows_cache_values4<F>(hi);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            key[8 * c + e] = lo[e];
            key[8 * c + 4 + e] = hi[e];
        }
    }
    if (d > row_depth) {
        if constexpr (F::kFp4) {
            unpack_fp4x32(key_old[0], uint8_t(key_old_scales & 0xffu), uint8_t(key_old_scales >> 8), key);
        } else {
#pragma unroll
            for (int c = 0; c < 32 / kElems; ++c) {
                float v[kElems];
                F::unpack_chunk(key_old[c], v);
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    key[kElems * c + e] = v[e];
                }
            }
        }
    }
    float weight[kGroup];
    float row_max[kGroup];
    float row_sum[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        float dot = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v[8];
            unpack_bf16x8(q_raw[h][c], v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot = fmaf(v[e], key[8 * c + e], dot);
            }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        float score = -INFINITY;
        if (exists(d)) {
            score = dot * scale;
            if (unsigned(d) < extent) {
                score += __uint_as_float(unsigned(bias_raw[h]) << 16);
            }
        }
        float mx = score;
#pragma unroll
        for (int offset = 1; offset < kRowsRecent; offset *= 2) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
        }
        const float sink = __uint_as_float(unsigned(sink_raw[h]) << 16);
        row_max[h] = fmaxf(mx, sink);
        weight[h] = exp2_ftz(fmaf(score - row_max[h], kLog2e, kPScaleLog2));
        float total = weight[h];
#pragma unroll
        for (int offset = 1; offset < kRowsRecent; offset *= 2) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
        row_sum[h] = total + exp2_ftz(fmaf(sink - row_max[h], kLog2e, kPScaleLog2));
    }
    // Weighted values of dims 4 lane .. 4 lane + 3. A key that does not exist weighs 0.
    float o[kGroup][4] = {};
#pragma unroll
    for (int key_d = 0; key_d < kRowsRecent; ++key_d) {
        float v[4];
        if (key_d <= row_depth) {
            unpack_bf16x4(value_new[key_d], v);
            rows_cache_values4<F>(v);
        } else {
            RowsRaw4<F>::unpack(value_old[key_d], v);
        }
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float w = __shfl_sync(0xffffffffu, weight[h], key_d);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[h][e] = fmaf(w, v[e], o[h][e]);
            }
        }
    }
    if constexpr (kDirectCombine) {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const int qi = j * kGroup + h;
            const float recent_m = __shfl_sync(0xffffffffu, row_max[h], 0);
            const float recent_l = __shfl_sync(0xffffffffu, row_sum[h], 0);
            const size_t query = size_t(j) * kHeads + head0 + h;
            const size_t at_base = query * kHeadDim + 4 * lane;
            if (mg != nullptr) {
                const float split_m = mg->m[0][qi];
                const float split_l = mg->l[0][qi];
                const float largest = fmaxf(split_m, recent_m);
                const float split_factor = exp2_ftz((split_m - largest) * kLog2e);
                const float recent_factor = exp2_ftz((recent_m - largest) * kLog2e);
                const float total = fmaf(recent_factor, recent_l, fmaf(split_factor, split_l, 0.f));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float split_v = mg->o[0][qi][rows_merge_column(4 * lane + e)];
                    const float value = fmaf(recent_factor, o[h][e], fmaf(split_factor, split_v, 0.f));
                    const __nv_bfloat16 attn = __float2bfloat16(value / total);
                    const size_t at = at_base + e;
                    out[at] = gate != nullptr
                                  ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                                  : attn;
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const __nv_bfloat16 attn = __float2bfloat16(o[h][e] / recent_l);
                    const size_t at = at_base + e;
                    out[at] = gate != nullptr
                                  ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                                  : attn;
                }
            }
        }
    } else {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const size_t query = size_t(j) * kHeads + head0 + h;
            *reinterpret_cast<float4*>(partial_out + (query * kRowsParts + kRowsBlocks) * kHeadDim + 4 * lane) =
                make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            if (lane == 0) {
                partial_max[query * kRowsParts + kRowsBlocks] = row_max[h];
                partial_sum[query * kRowsParts + kRowsBlocks] = row_sum[h];
            }
        }
    }
}

// An acquire load at GPU scope.
__device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Appends row `row` of KV head `kv_head` from `k_new`/`v_new` into `dst_k`/`dst_v`
// (at slot `row` for tree staging, or `(start + row) % slots` otherwise). All 128 threads
// (`d = threadIdx.x`) participate uniformly; for NVFP4/NVFP4-G32, each group of 16 or 32
// lanes cooperates via warp shuffles (1 element/thread, bit-exact with `fp4_group` /
// `fp4_group32` and `kv_append_rows_fp4[_g32]`).
template <class F, bool kTree>
__device__ __forceinline__ void rows_append_kv(const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                                               typename F::Elem* dst_k, typename F::Elem* dst_v, int kv_head,
                                               unsigned start, unsigned slots, int row) {
    const int d = threadIdx.x;
    const size_t channel = size_t(kv_head) * kHeadDim + d;
    const unsigned slot_idx = kTree ? unsigned(row) : (start + unsigned(row)) % slots;
    if constexpr (F::kFp4) {
        const int lane = d & 31;
#pragma unroll 1
        for (int kv = 0; kv < 2; ++kv) {
            const float x = __bfloat162float((kv == 0 ? k_new : v_new)[size_t(row) * kKvRow + channel]);
            float amax = fabsf(x);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            if constexpr (F::kFp4Group == 32) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            }
            const uint8_t sc = fp4_scale_of(amax);
            const float s = e4m3_value(sc);
            const float q = s == 0.f ? 0.f : __fdiv_rn(x, s);
#if SIPHON_SM89
            uint32_t c = e2m1_code_sm89(q);
            c |= __shfl_xor_sync(0xffffffffu, c, 1) << 4;
            c |= __shfl_xor_sync(0xffffffffu, c, 2) << 8;
            c |= __shfl_xor_sync(0xffffffffu, c, 4) << 16;
#else
            const float q1 = __shfl_xor_sync(0xffffffffu, q, 1);
            const float q2 = __shfl_xor_sync(0xffffffffu, q, 2);
            const float q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
            uint16_t h16;
            asm("{\n.reg .b8 b0, b1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                "mov.b16 %0, {b0, b1};\n}"
                : "=h"(h16)
                : "f"(q), "f"(q1), "f"(q2), "f"(q3));
            const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, uint32_t(h16), 4);
            const uint32_t c = uint32_t(h16) | (hi16 << 16);
#endif
            typename F::Elem* cache = kv == 0 ? dst_k : dst_v;
            if ((lane & 7) == 0) {
                *reinterpret_cast<uint32_t*>(cache + fp4_data_f<F>(slot_idx, kv_head) + d / 2) = c;
            }
            if ((d & (F::kFp4Group - 1)) == 0) {
                cache[fp4_scales_f<F>(slot_idx, kv_head) + d / F::kFp4Group] = sc;
            }
        }
    } else {
        const size_t dst = size_t(slot_idx) * kKvRow + channel;
        F::store1(dst_k + dst, k_new[size_t(row) * kKvRow + channel]);
        F::store1(dst_v + dst, v_new[size_t(row) * kKvRow + channel]);
    }
}

// The combine of the partials of the KV head blockIdx.x, for its query row `combiner`. Each query row's partials (split blocks 0 ..
// used - 1, then the recent partial) are scaled by e^(their max - the largest max) and
// summed in that order, then the output is divided by the sum and rounded to BF16. With a
// non-null `gate`, the output is then gated as attention_gate_bf16 in elementwise.cu does.
// Then the key and value of the KV head's rows go to slot (*start + row) mod slots, as
// kv_append_rows does: every block of the KV head has finished reading the caches, and the
// other KV heads read other channels.
//
// Split blocks `used` and later hold no keys: their partials are max -FLT_MAX, sum 0 and
// output 0, which add exactly nothing, so they are not read.
template <class F, bool kSingleCombiner = false, bool kTree = false>
__device__ __forceinline__ void rows_combine(RowsCombine& sm, const float* partial_out, const float* partial_max,
                                             const float* partial_sum, __nv_bfloat16* out,
                                             const __nv_bfloat16* gate, const __nv_bfloat16* k_new,
                                             const __nv_bfloat16* v_new, typename F::Elem* k_cache,
                                             typename F::Elem* v_cache, unsigned start, int rows,
                                             unsigned slots, int used, int combiner, int combiners,
                                             typename F::Elem* k_stage = nullptr,
                                             typename F::Elem* v_stage = nullptr) {
    static_assert(kRowsBlocks == 32 && kRowsThreads == kHeadDim && kRowsWarps >= kRowsCombineQueries);
    static_assert(kRowsCombiners >= kRowsMax);
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int queries = kGroup * rows;
    const int d = threadIdx.x;
    const auto compute_factors = [&](int slot, size_t query) {
        const float m = lane < used ? __ldcg(&partial_max[query * kRowsParts + lane]) : -FLT_MAX;
        const float s = lane < used ? __ldcg(&partial_sum[query * kRowsParts + lane]) : 0.f;
        const float recent_max = __ldcg(&partial_max[query * kRowsParts + kRowsBlocks]);
        const float recent_sum = __ldcg(&partial_sum[query * kRowsParts + kRowsBlocks]);
        const float largest = fmaxf(warp_max(m), recent_max);
        const float factor = exp2_ftz((m - largest) * kLog2e);
        const float recent_factor = exp2_ftz((recent_max - largest) * kLog2e);
        sm.factor[slot][lane] = factor;
        float total = 0.f;
#pragma unroll
        for (int b = 0; b < kRowsBlocks; ++b) {
            total = fmaf(__shfl_sync(0xffffffffu, factor, b), __shfl_sync(0xffffffffu, s, b), total);
        }
        total = fmaf(recent_factor, recent_sum, total);
        if (lane == 0) {
            sm.factor[slot][kRowsBlocks] = recent_factor;
            sm.total[slot] = total;
        }
    };
    const auto finish_query = [&](int slot, size_t query, float value) {
        value = fmaf(sm.factor[slot][kRowsBlocks],
                     __ldcg(&partial_out[(query * kRowsParts + kRowsBlocks) * kHeadDim + d]), value);
        const float total = sm.total[slot];
        const __nv_bfloat16 attn = __float2bfloat16(value / total);
        const size_t at = query * kHeadDim + d;
        out[at] = gate != nullptr
                      ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                      : attn;
    };
    typename F::Elem* const dst_k = kTree ? k_stage : k_cache;
    typename F::Elem* const dst_v = kTree ? v_stage : v_cache;
    if constexpr (kSingleCombiner) {
        // Single-block combine for batched decode / multi-row verify: up to 4 query rows per
        // iteration (one warp per query row for factor reduction), interleaving partial loads
        // across active query rows with branch-free inner loops for higher L2 MLP and
        // bit-exact summation order.
        for (int qi0 = 0; qi0 < queries; qi0 += kRowsWarps) {
            const int qi_w = qi0 + warp;
            if (qi_w < queries) {
                const size_t query = size_t(qi_w / kGroup) * kHeads + kv_head * kGroup + qi_w % kGroup;
                compute_factors(warp, query);
            }
            __syncthreads();
            const int batch_q = min(kRowsWarps, queries - qi0);
            const auto q_of = [&](int j) {
                const int qi = qi0 + j;
                return size_t(qi / kGroup) * kHeads + kv_head * kGroup + qi % kGroup;
            };
            if (batch_q == 3) {
                const size_t q0 = q_of(0), q1 = q_of(1), q2 = q_of(2);
                float v0 = 0.f, v1 = 0.f, v2 = 0.f;
                int b = 0;
                for (; b + 1 < used; b += 2) {
                    const float p0a = __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]);
                    const float p1a = __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]);
                    const float p2a = __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]);
                    const float p0b = __ldcg(&partial_out[(q0 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p1b = __ldcg(&partial_out[(q1 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p2b = __ldcg(&partial_out[(q2 * kRowsParts + b + 1) * kHeadDim + d]);
                    v0 = fmaf(sm.factor[0][b], p0a, v0);
                    v1 = fmaf(sm.factor[1][b], p1a, v1);
                    v2 = fmaf(sm.factor[2][b], p2a, v2);
                    v0 = fmaf(sm.factor[0][b + 1], p0b, v0);
                    v1 = fmaf(sm.factor[1][b + 1], p1b, v1);
                    v2 = fmaf(sm.factor[2][b + 1], p2b, v2);
                }
                if (b < used) {
                    v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                    v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
                    v2 = fmaf(sm.factor[2][b], __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]), v2);
                }
                finish_query(0, q0, v0);
                finish_query(1, q1, v1);
                finish_query(2, q2, v2);
            } else if (batch_q == 4) {
                const size_t q0 = q_of(0), q1 = q_of(1), q2 = q_of(2), q3 = q_of(3);
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                int b = 0;
                for (; b + 1 < used; b += 2) {
                    const float p0a = __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]);
                    const float p1a = __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]);
                    const float p2a = __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]);
                    const float p3a = __ldcg(&partial_out[(q3 * kRowsParts + b) * kHeadDim + d]);
                    const float p0b = __ldcg(&partial_out[(q0 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p1b = __ldcg(&partial_out[(q1 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p2b = __ldcg(&partial_out[(q2 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p3b = __ldcg(&partial_out[(q3 * kRowsParts + b + 1) * kHeadDim + d]);
                    v0 = fmaf(sm.factor[0][b], p0a, v0);
                    v1 = fmaf(sm.factor[1][b], p1a, v1);
                    v2 = fmaf(sm.factor[2][b], p2a, v2);
                    v3 = fmaf(sm.factor[3][b], p3a, v3);
                    v0 = fmaf(sm.factor[0][b + 1], p0b, v0);
                    v1 = fmaf(sm.factor[1][b + 1], p1b, v1);
                    v2 = fmaf(sm.factor[2][b + 1], p2b, v2);
                    v3 = fmaf(sm.factor[3][b + 1], p3b, v3);
                }
                if (b < used) {
                    v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                    v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
                    v2 = fmaf(sm.factor[2][b], __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]), v2);
                    v3 = fmaf(sm.factor[3][b], __ldcg(&partial_out[(q3 * kRowsParts + b) * kHeadDim + d]), v3);
                }
                finish_query(0, q0, v0);
                finish_query(1, q1, v1);
                finish_query(2, q2, v2);
                finish_query(3, q3, v3);
            } else {
                for (int j = 0; j < batch_q; ++j) {
                    const size_t qj = q_of(j);
                    float vj = 0.f;
                    for (int b = 0; b < used; ++b) {
                        vj = fmaf(sm.factor[j][b], __ldcg(&partial_out[(qj * kRowsParts + b) * kHeadDim + d]), vj);
                    }
                    finish_query(j, qj, vj);
                }
            }
            if (qi0 + kRowsWarps < queries) {
                __syncthreads();
            }
        }
        if (dst_k != nullptr) {
            for (int row = 0; row < rows; ++row) {
                rows_append_kv<F, kTree>(k_new, v_new, dst_k, dst_v, kv_head, start, slots, row);
            }
        }
        return;
    }
    // This block's query rows j are qi = combiner + j * combiners.
    const auto query_of = [&](int j) {
        const int qi = combiner + j * combiners;
        return size_t(qi / kGroup) * kHeads + kv_head * kGroup + qi % kGroup;
    };
    const auto owns = [&](int j) { return combiner + j * combiners < queries; };
    if (warp < kRowsCombineQueries && owns(warp)) {
        compute_factors(warp, query_of(warp));
    }
    __syncthreads();
    if constexpr (kRowsCombineQueries == 2) {
        if (owns(1)) {
            const size_t q0 = query_of(0), q1 = query_of(1);
            float v0 = 0.f, v1 = 0.f;
            for (int b = 0; b < used; ++b) {
                v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
            }
            finish_query(0, q0, v0);
            finish_query(1, q1, v1);
        } else if (owns(0)) {
            const size_t q0 = query_of(0);
            float v0 = 0.f;
            for (int b = 0; b < used; ++b) {
                v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
            }
            finish_query(0, q0, v0);
        }
    } else {
#pragma unroll
        for (int j = 0; j < kRowsCombineQueries; ++j) {
            if (owns(j)) {
                const size_t qj = query_of(j);
                float vj = 0.f;
                for (int b = 0; b < used; ++b) {
                    vj = fmaf(sm.factor[j][b], __ldcg(&partial_out[(qj * kRowsParts + b) * kHeadDim + d]), vj);
                }
                finish_query(j, qj, vj);
            }
        }
    }
    // Since combiners = min(3 * rows, kRowsCombiners) >= rows (for rows <= kRowsMax = 8),
    // combiners 0 .. rows - 1 each append one row in parallel with a single call site.
    if (dst_k != nullptr && combiner < rows) {
        rows_append_kv<F, kTree>(k_new, v_new, dst_k, dst_v, kv_head, start, slots, combiner);
    }
}

// A split block: see the section comment. NT is the number of 8-column tiles of query
// rows, ceil(3 m / 8). Strides splits by `split_stride` (1..=kRowsBlocks). With
// kWritePartials = true, writes the block's partials of every query row; with
// kWritePartials = false (single-block no-split fast path), leaves the merged output, max
// and sum in `RowsMerge::o[0]`, `m[0]` and `l[0]` in shared memory.
template <class F, int NT, bool kWritePartials = true, bool kTree = false>
__device__ __forceinline__ void rows_split(const __nv_bfloat16* q, const typename F::Elem* k_cache,
                                           const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                           float* partial_out, float* partial_max, float* partial_sum,
                                           unsigned start, int rows, unsigned slots, unsigned window,
                                           unsigned extent, float scale, unsigned live, int block, int split_stride,
                                           char* smem, const uint32_t* tree_depth = nullptr) {
    constexpr bool kFp8 = sizeof(typename F::Elem) == 1;
    constexpr int kStages = RowsStages<F>::kValue;
    auto& sm = *reinterpret_cast<RowsShared<F>*>(smem);
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;
    const int head0 = kv_head * kGroup;
    const int queries = kGroup * rows;

    // Chunk k of this warp starts at slot chunk_first(k); it has chunks below `live`.
    const auto chunk_first = [&](int k) {
        return unsigned(block + k * split_stride) * kRowsSplitSlots + unsigned(warp * kRowsChunk);
    };
    int chunks = 0;
    while (chunk_first(chunks) < live) {
        ++chunks;
    }
    // The host uploads the start before the pass, and no kernel of the pass writes this
    // visit's cache before its attention: the rows append after it. So the first chunk
    // copies before pdl_wait, while the previous kernel still runs. Copying all three E4M3
    // chunks early slowed the projections before the attention by as much as it saved.
    constexpr int kEarly = 1;
#pragma unroll
    for (int k = 0; k < kStages; ++k) {
        if (k == kEarly) {
            pdl_wait();
        }
        if (k < chunks) {
            rows_copy_chunk<F>(sm.k[warp][k], k_cache, kv_head, chunk_first(k), live, lane);
        }
        copy_async_commit();
        if (k < chunks) {
            rows_copy_chunk<F>(sm.v[warp][k], v_cache, kv_head, chunk_first(k), live, lane);
        }
        copy_async_commit();
    }
    if constexpr (kEarly == kStages) {
        pdl_wait();
    }

    // B fragments of the queries, for n-tile j's column g (query row 8 j + g) and k-step
    // ks. E4M3 tiles: lane (g, t) holds dims 32 t .. 32 t + 31 in F16, k-step ks taking dims
    // 32 t + 4 ks .. + 3, so that each lane reads 32 contiguous bytes of a key. BF16 tiles:
    // the standard fragment, dims 16 ks + 2 t, + 1, + 8, + 9.
    uint32_t qf[NT][8][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int qi = 8 * j + g;
        const __nv_bfloat16* qp = q + (size_t(qi / kGroup) * kHeads + head0 + qi % kGroup) * kHeadDim;
        if constexpr (kFp8) {
            uint4 raw[4] = {};
            if (qi < queries) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    raw[c] = *reinterpret_cast<const uint4*>(qp + 32 * t + 8 * c);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
                qf[j][2 * c][0] = bf16x2_to_f16x2(w[0]);
                qf[j][2 * c][1] = bf16x2_to_f16x2(w[1]);
                qf[j][2 * c + 1][0] = bf16x2_to_f16x2(w[2]);
                qf[j][2 * c + 1][1] = bf16x2_to_f16x2(w[3]);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qf[j][ks][0] = qi < queries ? *reinterpret_cast<const uint32_t*>(qp + 16 * ks + 2 * t) : 0u;
                qf[j][ks][1] = qi < queries ? *reinterpret_cast<const uint32_t*>(qp + 16 * ks + 2 * t + 8) : 0u;
            }
        }
    }

    // Each lane's two columns per n-tile, 8 j + 2 t + e: query row, newest slot, live
    // slots and bias row.
    unsigned newest[NT][2];
    unsigned live_slots[NT][2];
    unsigned bias_row[NT][2];
    bool valid[NT][2];
    const unsigned first_newest = start % slots;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qi = 8 * j + 2 * t + e;
            const unsigned row = unsigned(qi / kGroup);
            const unsigned row_depth = (kTree && qi < queries) ? tree_depth[row] : row;
            valid[j][e] = qi < queries;
            newest[j][e] =
                first_newest + row_depth < slots ? first_newest + row_depth : first_newest + row_depth - slots;
            live_slots[j][e] = min(start + row_depth + 1, slots);
            bias_row[j][e] = unsigned((qi / kGroup) * kHeads + head0 + qi % kGroup) * extent;
        }
    }

    // O^T fragments: o[j][i] holds dims dim_of(i, g) and dim_of(i, g + 8) of columns 2 t and
    // 2 t + 1 of n-tile j.
    float o[NT][8][4];
    float m[NT][2];
    float l[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            m[j][e] = -FLT_MAX;
            l[j][e] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                o[j][i][r] = 0.f;
            }
        }
    }

    for (int k = 0; k < chunks; ++k) {
        const int stage = k % kStages;
        const unsigned first = chunk_first(k);
        // Chunks that every row sees in full, beyond the bias extent, skip the mask and bias.
        const bool plain = window == 0 && first + unsigned(kRowsChunk - 1) + max(extent, unsigned(kRowsRecent)) <= start;
        // Bias of element (key g + 8 (r / 2), column 2 t + r % 2), loaded before the scores.
        unsigned short bias_raw[NT][4];
        unsigned distance[NT][4];
        if (!plain) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int e = r % 2;
                    const unsigned slot = first + unsigned(g + 8 * (r / 2));
                    distance[j][r] = rows_distance(newest[j][e], slot, slots);
                    bias_raw[j][r] = 0;
                    if (valid[j][e] && distance[j][r] < extent) {
                        bias_raw[j][r] = __bfloat16_as_ushort(bias[bias_row[j][e] + distance[j][r]]);
                    }
                }
            }
        }

        copy_async_wait<2 * kStages - 1>();
        __syncwarp();
        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[j][r] = 0.f;
            }
        }
        if constexpr (F::kFp4) {
            // Rows g and g + 8, dims 32 t .. 32 t + 31: chunk t and scales 2 t, 2 t + 1 (g16) or t (g32).
            // K-step ks takes dims 32 t + 4 ks .. + 3, as in the E4M3 layout: bytes 2 ks and 2 ks + 1.
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const uint4 ra = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, t));
            const uint4 rb = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, t));
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(tile) + kRowsFp4Scales;
            __half2 sa[2];
            __half2 sb[2];
            if constexpr (F::kFp4Group == 32) {
                sa[0] = sa[1] = e4m3_half2(sc[g * F::kFp4Scales + t]);
                sb[0] = sb[1] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + t]);
            } else {
                sa[0] = e4m3_half2(sc[g * F::kFp4Scales + 2 * t]);
                sa[1] = e4m3_half2(sc[g * F::kFp4Scales + 2 * t + 1]);
                sb[0] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + 2 * t]);
                sb[1] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + 2 * t + 1]);
            }
            const uint32_t wa[4] = {ra.x, ra.y, ra.z, ra.w};
            const uint32_t wb[4] = {rb.x, rb.y, rb.z, rb.w};
#if SIPHON_SM89
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const E2m1WordF16Sm89 ad(wa[w]);
                const E2m1WordF16Sm89 bd(wb[w]);
                const __half2 sa_w = sa[w / 2];
                const __half2 sb_w = sb[w / 2];
                {
                    const uint32_t a[4] = {hmul2_bits(ad.pair<0>(), sa_w), hmul2_bits(bd.pair<0>(), sb_w),
                                           hmul2_bits(ad.pair<1>(), sa_w), hmul2_bits(bd.pair<1>(), sb_w)};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][2 * w][0], qf[j][2 * w][1]);
                    }
                }
                {
                    const uint32_t a[4] = {hmul2_bits(ad.pair<2>(), sa_w), hmul2_bits(bd.pair<2>(), sb_w),
                                           hmul2_bits(ad.pair<3>(), sa_w), hmul2_bits(bd.pair<3>(), sb_w)};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][2 * w + 1][0], qf[j][2 * w + 1][1]);
                    }
                }
            }
#else
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int ks = 2 * w + half;
                    uint32_t ha[2];
                    uint32_t hb[2];
                    e2m1x4_to_f16x4(wa[w] >> (16 * half), ha);
                    e2m1x4_to_f16x4(wb[w] >> (16 * half), hb);
                    const uint32_t a[4] = {hmul2_bits(ha[0], sa[w / 2]), hmul2_bits(hb[0], sb[w / 2]),
                                           hmul2_bits(ha[1], sa[w / 2]), hmul2_bits(hb[1], sb[w / 2])};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                    }
                }
            }
#endif
        } else if constexpr (kFp8) {
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const uint4 a0 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, 2 * t));
            const uint4 a1 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, 2 * t + 1));
            const uint4 b0 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, 2 * t));
            const uint4 b1 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, 2 * t + 1));
            const uint32_t lo[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t hi[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t a[4] = {e4m3x2_to_f16x2(lo[ks] & 0xffffu), e4m3x2_to_f16x2(hi[ks] & 0xffffu),
                                       e4m3x2_to_f16x2(lo[ks] >> 16), e4m3x2_to_f16x2(hi[ks] >> 16)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                }
            }
        } else {
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const int row = lane % 8 + 8 * ((lane / 8) % 2);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a[4];
                ldmatrix_x4(a, tile + rows_offset<F>(row, 2 * ks + lane / 16));
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_bf16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                }
            }
        }
        __syncwarp();
        if (k + kStages < chunks) {
            rows_copy_chunk<F>(sm.k[warp][stage], k_cache, kv_head, chunk_first(k + kStages), live, lane);
        }
        copy_async_commit();

        // Online softmax per column over the chunk's 16 keys: lanes g = 0 .. 7 hold them.
        float p[NT][4];
        float factor[NT][2];
        bool rescale = false;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float score[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = 2 * h + e;
                    score[h] = s[j][r] * scale;
                    if (!plain) {
                        const unsigned slot = first + unsigned(g + 8 * h);
                        const unsigned dist = distance[j][r];
                        const bool sees = valid[j][e] && slot < live_slots[j][e] && dist >= unsigned(kRowsRecent) &&
                                          (window == 0 || dist < window);
                        if (!sees) {
                            score[h] = -INFINITY;
                        } else if (dist < extent) {
                            score[h] += __uint_as_float(unsigned(bias_raw[j][r]) << 16);
                        }
                    }
                }
                float most = fmaxf(score[0], score[1]);
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 4));
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 8));
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 16));
                const float new_m = fmaxf(m[j][e], most);
                factor[j][e] = exp2_ftz((m[j][e] - new_m) * kLog2e);
                rescale |= factor[j][e] != 1.f;
                p[j][e] = exp2_ftz(fmaf(score[0] - new_m, kLog2e, kPScaleLog2));
                p[j][2 + e] = exp2_ftz(fmaf(score[1] - new_m, kLog2e, kPScaleLog2));
                l[j][e] = fmaf(l[j][e], factor[j][e], p[j][e] + p[j][2 + e]);
                m[j][e] = new_m;
            }
        }
        // Rescaling by exactly 1 changes nothing, so only chunks that raise a max rescale.
        if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        o[j][i][r] *= factor[j][r % 2];
                    }
                }
            }
        }
        // P^T as B fragments: the C fragment's 8x8 blocks of keys g and g + 8, transposed.
        uint32_t pb[NT][2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            pb[j][0] = movmatrix_trans(pack_f16x2(p[j][0], p[j][1]));
            pb[j][1] = movmatrix_trans(pack_f16x2(p[j][2], p[j][3]));
        }

        copy_async_wait<2 * kStages - 1>();
        __syncwarp();
        if constexpr (F::kFp4) {
            // As the E4M3 layout: m-tile i holds dims 16 g + i and 16 g + 8 + i, here group g of
            // keys 2 t, 2 t + 1, 2 t + 8 and 2 t + 9, 8 bytes in half g % 2 of chunk g / 2.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(tile) + kRowsFp4Scales;
            const int keys[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
#if SIPHON_SM89
            // Decode and transpose adjacent keys directly on the fly (eliminating 32
            // __byte_perm transposes and the 32-register vals[4][8] live array).
            uint2 raw[4];
            uint8_t sc_b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                raw[k] = *reinterpret_cast<const uint2*>(tile + rows_offset<F>(keys[k], g / 2) + 8 * (g % 2));
                sc_b[k] = sc[keys[k] * F::kFp4Scales + g / (F::kFp4Group / 16)];
            }
            const __half2_raw sc01_r = __nv_cvt_fp8x2_to_halfraw2(
                __nv_fp8x2_storage_t(uint32_t(sc_b[0]) | (uint32_t(sc_b[1]) << 8)), __NV_E4M3);
            const __half2_raw sc23_r = __nv_cvt_fp8x2_to_halfraw2(
                __nv_fp8x2_storage_t(uint32_t(sc_b[2]) | (uint32_t(sc_b[3]) << 8)), __NV_E4M3);
            const __half2 sc01 = *reinterpret_cast<const __half2*>(&sc01_r);
            const __half2 sc23 = *reinterpret_cast<const __half2*>(&sc23_r);
            const E2m1PairWordSm89 p01_lo(raw[0].x, raw[1].x);
            const E2m1PairWordSm89 p01_hi(raw[0].y, raw[1].y);
            const E2m1PairWordSm89 p23_lo(raw[2].x, raw[3].x);
            const E2m1PairWordSm89 p23_hi(raw[2].y, raw[3].y);
            auto emit_v_byte = [&]<int kByte>() {
                uint32_t e01_lo, o01_lo, e01_hi, o01_hi;
                uint32_t e23_lo, o23_lo, e23_hi, o23_hi;
                p01_lo.trans<kByte>(e01_lo, o01_lo);
                p01_hi.trans<kByte>(e01_hi, o01_hi);
                p23_lo.trans<kByte>(e23_lo, o23_lo);
                p23_hi.trans<kByte>(e23_hi, o23_hi);
                const uint32_t a0[4] = {hmul2_bits(e01_lo, sc01), hmul2_bits(e01_hi, sc01),
                                        hmul2_bits(e23_lo, sc23), hmul2_bits(e23_hi, sc23)};
                const uint32_t a1[4] = {hmul2_bits(o01_lo, sc01), hmul2_bits(o01_hi, sc01),
                                        hmul2_bits(o23_lo, sc23), hmul2_bits(o23_hi, sc23)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][2 * kByte], a0, pb[j][0], pb[j][1]);
                    mma_f16(o[j][2 * kByte + 1], a1, pb[j][0], pb[j][1]);
                }
            };
            emit_v_byte.template operator()<0>();
            emit_v_byte.template operator()<1>();
            emit_v_byte.template operator()<2>();
            emit_v_byte.template operator()<3>();
#else
            // vals[k][w]: F16 pairs of dims 16 g + 2 w, + 1 of key k, scaled.
            uint32_t vals[4][8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint2 raw =
                    *reinterpret_cast<const uint2*>(tile + rows_offset<F>(keys[k], g / 2) + 8 * (g % 2));
                const __half2 scale2 = e4m3_half2(sc[keys[k] * F::kFp4Scales + g / (F::kFp4Group / 16)]);
                uint32_t lo[4];
                uint32_t hi[4];
                e2m1x8_to_f16x8(raw.x, lo);
                e2m1x8_to_f16x8(raw.y, hi);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    vals[k][w] = hmul2_bits(lo[w], scale2);
                    vals[k][4 + w] = hmul2_bits(hi[w], scale2);
                }
            }
            // F16 pair of dim 16 g + d of keys k and k + 1, the first key in the low half.
            const auto pair = [&](int k, int dim) {
                return __byte_perm(vals[k][dim / 2], vals[k + 1][dim / 2], dim % 2 ? 0x7632u : 0x5410u);
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t a[4] = {pair(0, i), pair(0, 8 + i), pair(2, i), pair(2, 8 + i)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
#endif
        } else if constexpr (kFp8) {
            // A fragments of V^T: m-tile i holds dims 16 g + i and 16 g + 8 + i of row g, from
            // chunk g of keys 2 t, 2 t + 1, 2 t + 8 and 2 t + 9.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const uint4 va = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t, g));
            const uint4 vb = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 1, g));
            const uint4 vc = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 8, g));
            const uint4 vd = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 9, g));
            const uint32_t wa[4] = {va.x, va.y, va.z, va.w};
            const uint32_t wb[4] = {vb.x, vb.y, vb.z, vb.w};
            const uint32_t wc[4] = {vc.x, vc.y, vc.z, vc.w};
            const uint32_t wd[4] = {vd.x, vd.y, vd.z, vd.w};
            // Byte i of two keys' chunks as an E4M3 pair, first key in the low byte.
            uint32_t ab[8];
            uint32_t cd[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                ab[2 * w] = __byte_perm(wa[w], wb[w], 0x5140);
                ab[2 * w + 1] = __byte_perm(wa[w], wb[w], 0x7362);
                cd[2 * w] = __byte_perm(wc[w], wd[w], 0x5140);
                cd[2 * w + 1] = __byte_perm(wc[w], wd[w], 0x7362);
            }
            const auto pair = [](const uint32_t(&x)[8], int i) { return (x[i / 2] >> (16 * (i % 2))) & 0xffffu; };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t a[4] = {e4m3x2_to_f16x2(pair(ab, i)), e4m3x2_to_f16x2(pair(ab, 8 + i)),
                                       e4m3x2_to_f16x2(pair(cd, i)), e4m3x2_to_f16x2(pair(cd, 8 + i))};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
        } else {
            // A fragments of V^T: m-tile i holds dims 16 i + g and 16 i + 8 + g.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const int row = lane % 8 + 8 * (lane / 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t a[4];
                ldmatrix_x4_trans(a, tile + rows_offset<F>(row, 2 * i + (lane / 8) % 2));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a[r] = bf16x2_to_f16x2(a[r]);
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
        }
        __syncwarp();
        if (k + kStages < chunks) {
            rows_copy_chunk<F>(sm.v[warp][stage], v_cache, kv_head, chunk_first(k + kStages), live, lane);
        }
        copy_async_commit();
    }

    // Each column's sum over lanes g = 0 .. 7.
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 4);
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 8);
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 16);
        }
    }
    copy_async_wait_all();
    __syncthreads();

    // Merge the warps: each scales its outputs and sum by e^(its max - the block's max);
    // the outputs add as (o0 + o2) + (o1 + o3), the sums in warp order.
    auto& mg = *reinterpret_cast<RowsMerge*>(smem);
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int qi = 8 * j + 2 * t + e;
                mg.m[warp][qi] = m[j][e];
                mg.l[warp][qi] = l[j][e];
            }
        }
    }
    __syncthreads();
    float scale_w[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qi = 8 * j + 2 * t + e;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            scale_w[j][e] = exp2_ftz((m[j][e] - most) * kLog2e);
        }
    }
    const auto dim_of = [&](int i, int row) { return kFp8 ? 16 * (row % 8) + 8 * (row / 8) + i : 16 * i + row; };
    const auto store = [&](bool add) {
        float(&dst)[kRowsQueries][kRowsMergeStride] = mg.o[warp % 2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if constexpr (NT == 1) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int qi = 2 * t + e;
                    if (qi < queries) {
                        const float sw = scale_w[0][e];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int r = 2 * h + e;
                                const int dim = rows_merge_column(dim_of(i, g + 8 * h));
                                const float x = o[0][i][r] * sw;
                                dst[qi][dim] = add ? dst[qi][dim] + x : x;
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int qi = 8 * j + 2 * t + r % 2;
                        const int dim = rows_merge_column(dim_of(i, g + 8 * (r / 2)));
                        const float x = o[j][i][r] * scale_w[j][r % 2];
                        dst[qi][dim] = add ? dst[qi][dim] + x : x;
                    }
                }
            }
        }
    };
    if (warp < 2) {
        store(false);
    }
    __syncthreads();
    if (warp >= 2) {
        store(true);
    }
    __syncthreads();
    const int d = threadIdx.x;
    const int column = rows_merge_column(d);
    if constexpr (kWritePartials) {
        for (int qi = 0; qi < queries; ++qi) {
            const size_t query = size_t(qi / kGroup) * kHeads + head0 + qi % kGroup;
            partial_out[(query * kRowsParts + block) * kHeadDim + d] = mg.o[0][qi][column] + mg.o[1][qi][column];
        }
        if (threadIdx.x < queries) {
            const int qi = threadIdx.x;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kRowsWarps; ++w) {
                total = fmaf(exp2_ftz((mg.m[w][qi] - most) * kLog2e), mg.l[w][qi], total);
            }
            const size_t query = size_t(qi / kGroup) * kHeads + head0 + qi % kGroup;
            partial_max[query * kRowsParts + block] = most;
            partial_sum[query * kRowsParts + block] = total;
        }
    } else {
        for (int qi = 0; qi < queries; ++qi) {
            mg.o[0][qi][column] += mg.o[1][qi][column];
        }
        if (threadIdx.x < queries) {
            const int qi = threadIdx.x;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kRowsWarps; ++w) {
                total = fmaf(exp2_ftz((mg.m[w][qi] - most) * kLog2e), mg.l[w][qi], total);
            }
            mg.m[0][qi] = most;
            mg.l[0][qi] = total;
        }
    }
}

template <class F, int NT, bool kSingleCombiner = false, bool kTree = false>
__device__ __forceinline__ void attention_rows(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                               const __nv_bfloat16* v_new, typename F::Elem* k_cache,
                                               typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                               const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                               float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                                               const __nv_bfloat16* gate, const unsigned* start_ptr, int rows,
                                               unsigned slots, unsigned window, unsigned extent, float scale,
                                               int split_blocks, char* smem, const uint32_t* tree_depth = nullptr,
                                               const int* tree_attn_anc = nullptr,
                                               typename F::Elem* k_stage = nullptr,
                                               typename F::Elem* v_stage = nullptr) {
    const int kv_head = blockIdx.x;
    // Place the short recent blocks first (indices 0 .. recent_blocks - 1) and split blocks
    // after them so when the grid exceeds one wave, recent blocks launch and exit within a
    // few microseconds instead of stalling in wave 2 while combiners spin-wait.
    // For batched kernels (`kSingleCombiner = true`), a positive `split_blocks` selects
    // `(kv_head, seq, split)` so all sequences' recent blocks finish first in 1-wave grids;
    // a negative `split_blocks` passes `-split_blocks` with `(kv_head, split, seq)` so
    // multi-wave grids stream each sequence contiguously and combine early.
    const bool split_in_z = kSingleCombiner && split_blocks > 0;
    const int sb = split_blocks > 0 ? split_blocks : -split_blocks;
    const int y = split_in_z ? int(blockIdx.z) : int(blockIdx.y);
    const unsigned blocks = split_in_z ? gridDim.z : gridDim.y;
    const int recent_blocks = int(blocks) - sb;
    const int block = y < recent_blocks ? kRowsBlocks + y : y - recent_blocks;
    const int queries = kGroup * rows;
    if constexpr (!F::kFp4) {
        pdl_trigger();
    }
    const unsigned start = *start_ptr;
    // Live slots of the cache: in tree mode only prefix slots below `start` hold keys
    // (new tree keys are staged separately and never written to the cache during forward).
    const unsigned live = kTree ? min(start, slots) : min(start + unsigned(rows), slots);
    // Split blocks with any key: those whose first split starts below the live slots.
    const int used = min(sb, int((live + kRowsSplitSlots - 1) / kRowsSplitSlots));
    if (block >= kRowsBlocks) {
        pdl_wait();
        rows_recent<F, false, kTree>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out, partial_max,
                                     partial_sum, start, rows, slots, window, extent, scale, block - kRowsBlocks,
                                     nullptr, nullptr, nullptr, tree_depth, tree_attn_anc);
    } else if (block < used) {
        rows_split<F, NT, true, kTree>(q, k_cache, v_cache, bias, partial_out, partial_max, partial_sum, start, rows,
                                       slots, window, extent, scale, live, block, sb, smem, tree_depth);
    } else {
        pdl_wait();
    }
    if constexpr (F::kFp4) {
        pdl_trigger();
    }

    __syncthreads();
    auto& combine = *reinterpret_cast<RowsCombine*>(smem);
    if constexpr (kSingleCombiner) {
        if (threadIdx.x == 0) {
            combine.arrival = atomic_add_acq_rel(&counters[kv_head], 1u);
        }
        __syncthreads();
        if (combine.arrival != blocks - 1) {
            return;
        }
        rows_combine<F, true, kTree>(combine, partial_out, partial_max, partial_sum, out, gate, k_new, v_new, k_cache,
                                     v_cache, start, rows, slots, used, 0, 1, k_stage, v_stage);
        __syncthreads();
        if (threadIdx.x == 0) {
            counters[kv_head] = 0;
        }
        return;
    }

    // Count finished blocks. The last `combiners` to finish share the KV head's combine;
    // all but the very last wait until every block has counted. At most 23 blocks per KV
    // head wait, and every other block leaves once counted, so a block that has not started yet gets
    // an SM; the next kernel, which waits for this one, launches only once every block of
    // this one has started, so it takes none of their SMs first. The barrier
    // orders the block's partial stores before thread 0's release, and its acquire before
    // the other threads' loads after the second barrier. counters[kv_head] counts the
    // arrivals and counters[8 + kv_head] the finished combiners; the last combiner resets
    // both for the next call.
    const int combiners = min(queries, kRowsCombiners);
    if (threadIdx.x == 0) {
        const unsigned arrival = atomic_add_acq_rel(&counters[kv_head], 1u);
        if (arrival >= blocks - unsigned(combiners) && arrival != blocks - 1) {
            while (load_acquire(&counters[kv_head]) != blocks) {
                __nanosleep(64);
            }
        }
        combine.arrival = arrival;
    }
    __syncthreads();
    const int combiner = int(combine.arrival) - int(blocks - unsigned(combiners));
    if (combiner < 0) {
        return;
    }
    rows_combine<F, false, kTree>(combine, partial_out, partial_max, partial_sum, out, gate, k_new, v_new, k_cache,
                                  v_cache, start, rows, slots, used, combiner, combiners, k_stage, v_stage);
    __syncthreads();
    if (threadIdx.x == 0 && atomic_add_acq_rel(&counters[kKvHeads + kv_head], 1u) == unsigned(combiners - 1)) {
        counters[kv_head] = 0;
        counters[kKvHeads + kv_head] = 0;
    }
}

// Fused single-block no-split attention for large batches (when `seqs * kKvHeads` already
// saturates the GPU's SMs): one block per (kv_head, seq) streams all cache slots (stride 1),
// keeps the merged split result in shared memory (`RowsMerge`), runs `rows_recent` in
// registers with direct combine into `out`, and appends `k_new` and `v_new` to the caches.
// Zero partial-buffer traffic, zero atomic counters, zero spin-waiting.
template <class F, int NT>
__device__ __forceinline__ void attention_rows_nosplit(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, typename F::Elem* k_cache,
    typename F::Elem* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, __nv_bfloat16* out,
    const __nv_bfloat16* gate, const unsigned* start_ptr, int rows, unsigned slots, unsigned window,
    unsigned extent, float scale, char* smem) {
    const int kv_head = blockIdx.x;
    pdl_trigger();
    const unsigned start = *start_ptr;
    const unsigned live = min(start + unsigned(rows), slots);
    // Any row has a key at distance >= kRowsRecent iff the last row's position >= kRowsRecent.
    const bool has_far = start + unsigned(rows - 1) >= unsigned(kRowsRecent);
    auto& mg = *reinterpret_cast<RowsMerge*>(smem);
    if (has_far) {
        rows_split<F, NT, false>(q, k_cache, v_cache, bias, nullptr, nullptr, nullptr, start, rows, slots, window,
                                 extent, scale, live, 0, 1, smem);
        __syncthreads();
    } else {
        pdl_wait();
    }
    const int recent_blocks = (rows + kRowsWarps - 1) / kRowsWarps;
    for (int rb = 0; rb < recent_blocks; ++rb) {
        rows_recent<F, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, nullptr, nullptr, nullptr, start, rows,
                             slots, window, extent, scale, rb, has_far ? &mg : nullptr, out, gate);
    }
    // Wait until every warp finishes reading the caches before appending the rows' new keys
    // and values (a sliding ring's new slot may be read by another row of the same call).
    __syncthreads();
    if (k_cache != nullptr) {
        for (int row = 0; row < rows; ++row) {
            rows_append_kv<F, false>(k_new, v_new, k_cache, v_cache, kv_head, start, slots, row);
        }
    }
}

}  // namespace

// The attention of `rows` rows (see above), combined and appended by the last blocks of
// each KV head to finish (rows_combine). q: [rows, 24, 128]; k_new, v_new: the rows' keys and
// values, [rows, 8, 128], not yet in the cache; bias: [rows, 24, extent]; sinks: [rows,
// 24]; partials: [rows * 24, kRowsParts] of 128, 1 and 1 floats; counters: 16 zeros,
// left zero; out and gate (or null): [rows, 24, 128]. Grid (8, kRowsBlocks +
// kRowsRecentBlocks), 128 threads, sizeof(RowsShared<F>) bytes of dynamic shared memory.
// `attention_rows_<format>_<NT>` takes rows with ceil(3 rows / 8) = NT.
#define ATTENTION_ROWS(NT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_bf16_##NT(                  \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, __nv_bfloat16* k_cache, \
        __nv_bfloat16* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,       \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Bf16Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,              \
                                       partial_max, partial_sum, counters, out, gate, start, rows, slots,        \
                                       window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);    \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_fp8_##NT(                   \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp8Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,               \
                                      partial_max, partial_sum, counters, out, gate, start, rows, slots,         \
                                      window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);     \
    }

ATTENTION_ROWS(1)
ATTENTION_ROWS(2)
ATTENTION_ROWS(3)

// The NVFP4 and NVFP4-G32 variants of attention_rows, `attention_rows_fp4[_g32]_<NT>`.
// On sm_89, NT=1 fits 3 CTAs/SM (26-27 KiB smem, <=168 regs); enforce minBlocks=3 so
// ptxas keeps 3-block occupancy instead of drifting to ~172 regs.
#define ATTENTION_ROWS_FP4(NT, MIN_BLKS)                                                                      \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_rows_fp4_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp4Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,               \
                                      partial_max, partial_sum, counters, out, gate, start, rows, slots,         \
                                      window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_rows_fp4_g32_##NT(         \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp4G32Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,            \
                                         partial_max, partial_sum, counters, out, gate, start, rows, slots,      \
                                         window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);  \
    }

#if SIPHON_SM89
ATTENTION_ROWS_FP4(1, 3)
#else
ATTENTION_ROWS_FP4(1, 2)
#endif
ATTENTION_ROWS_FP4(2, 2)
ATTENTION_ROWS_FP4(3, 2)

// Tree-verify attention (`attention_rows_tree_{bf16,fp8,fp4}_<NT>`): each row attends over
// the committed prefix (`k_cache`, `v_cache`) plus its own tree ancestors (`tree_attn_anc`)
// at true sequence position `*start + tree_depth[row]`, and stages its native-format K/V
// into `k_stage`, `v_stage` (`[8, row_bytes]`) instead of mutating the caches.
#define ATTENTION_ROWS_TREE(NT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_bf16_##NT(                    \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, __nv_bfloat16* k_cache,     \
        __nv_bfloat16* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,          \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, __nv_bfloat16* k_stage, __nv_bfloat16* v_stage) {     \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Bf16Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,    \
                                                    partial_max, partial_sum, counters, out, gate, start, rows,     \
                                                    slots, window, extent, scale,                                   \
                                                    int(gridDim.y) - kRowsRecentBlocks, rows_smem,                  \
                                                    tree_depth, tree_attn_anc, k_stage, v_stage);                   \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp8_##NT(                     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp8Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,     \
                                                   partial_max, partial_sum, counters, out, gate, start, rows,      \
                                                   slots, window, extent, scale,                                    \
                                                   int(gridDim.y) - kRowsRecentBlocks, rows_smem,                   \
                                                   tree_depth, tree_attn_anc, k_stage, v_stage);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp4_##NT(                     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp4Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,     \
                                                   partial_max, partial_sum, counters, out, gate, start, rows,      \
                                                   slots, window, extent, scale,                                    \
                                                   int(gridDim.y) - kRowsRecentBlocks, rows_smem,                   \
                                                   tree_depth, tree_attn_anc, k_stage, v_stage);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp4_g32_##NT(                 \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp4G32Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,  \
                                                      partial_max, partial_sum, counters, out, gate, start, rows,   \
                                                      slots, window, extent, scale,                                 \
                                                      int(gridDim.y) - kRowsRecentBlocks, rows_smem,                \
                                                      tree_depth, tree_attn_anc, k_stage, v_stage);                 \
    }

ATTENTION_ROWS_TREE(1)
ATTENTION_ROWS_TREE(2)
ATTENTION_ROWS_TREE(3)

// Words per row of a batched step's state table (see `BATCH_STATE_WORDS` in ops/spec.rs):
// the device addresses of the row's key cache, value cache, and key, value,
// post-attention and post-MLP conv states.
constexpr int kBatchStateWords = 6;

// The attention of a batched step: row z of the batch (blockIdx.z), each from its own
// sequence, attends from its query into its own cache at its own position, as
// attention_rows does for one row, and appends its key and value there. states: the
// rows' state tables, [rows, kBatchStateWords] addresses; positions: [rows]. q, k_new,
// v_new, bias, sinks, gate and out are [rows, ...] as in attention_rows; each row takes
// its own 24 query rows of the partials and its own 16 counters ([rows, 16]).
// Each instance launches `split_blocks` split blocks (1..=kRowsBlocks, striding cache splits
// by `split_blocks`) and the first recent block (row 0), using single-block combine
// (`kSingleCombiner = true`) so zero blocks ever spin-wait and any `split_blocks >= 1` is
// valid. With `split_blocks == slots.div_ceil(64).clamp(1, 32)`, results are bit-identical
// to `attention_rows`.
// Grid (8, rows, split_blocks + 1), 128 threads, sizeof(RowsShared<F>) bytes of dynamic
// shared memory.
template <class F>
__device__ __forceinline__ void attention_batch(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                                const __nv_bfloat16* v_new, const unsigned long long* states,
                                                const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                                                float* partial_out, float* partial_max, float* partial_sum,
                                                unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,
                                                const unsigned* positions, unsigned slots, unsigned window,
                                                unsigned extent, float scale, int split_blocks, char* smem) {
    const size_t z = split_blocks > 0 ? blockIdx.y : blockIdx.z;
    const size_t q_at = z * kHeads * kHeadDim;
    const size_t kv_at = z * kKvRow;
    const size_t query0 = z * kHeads * kRowsParts;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows<F, 1, true>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                               bias + z * kHeads * extent, sinks + z * kHeads, partial_out + query0 * kHeadDim,
                               partial_max + query0, partial_sum + query0, counters + z * 2 * kKvHeads, out + q_at,
                               gate != nullptr ? gate + q_at : nullptr, positions + z, 1, slots, window, extent,
                               scale, split_blocks, smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                     const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                     float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                     __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                     unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Bf16Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                                counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                                rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp8(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                    float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                    unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp8Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                               counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                               rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp4(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                    float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                    unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp4Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                               counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                               rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp4_g32(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                        unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp4G32Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                                  counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                                  rows_smem);
}

// Batched multi-row verify attention: sequence z (blockIdx.z) verifies `rows` (1..=8)
// consecutive tokens starting at `positions[z]` in its own cache (`states[z * 6 + {0,1}]`).
// Uses single-block combine (kSingleCombiner = true) so zero blocks ever spin-wait and
// `split_blocks` may be below `3 * rows` (e.g. 16 for 1,024-slot sliding rings).
// Grid (8, seqs, split_blocks + ceil(rows / 4)), 128 threads, sizeof(RowsShared<F>) smem.
template <class F, int NT>
__device__ __forceinline__ void attention_batch_verify(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,
    float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,
    const unsigned* positions, int rows, unsigned slots, unsigned window, unsigned extent, float scale,
    int split_blocks, char* smem) {
    const size_t z = split_blocks > 0 ? blockIdx.y : blockIdx.z;
    const size_t row0 = z * size_t(rows);
    const size_t q_at = row0 * kHeads * kHeadDim;
    const size_t kv_at = row0 * kKvRow;
    const size_t query0 = row0 * kHeads * kRowsParts;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows<F, NT, true>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                                bias + row0 * kHeads * extent, sinks + row0 * kHeads,
                                partial_out + query0 * kHeadDim, partial_max + query0, partial_sum + query0,
                                counters + z * 2 * kKvHeads, out + q_at,
                                gate != nullptr ? gate + q_at : nullptr, positions + z, rows, slots, window,
                                extent, scale, split_blocks, smem);
}

#define ATTENTION_BATCH_VERIFY(NT)                                                                             \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_bf16_##NT(            \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Bf16Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, \
                                               partial_sum, counters, out, gate, positions, rows, slots,       \
                                               window, extent, scale, split_blocks, rows_smem);                \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp8_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp8Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max,  \
                                              partial_sum, counters, out, gate, positions, rows, slots,        \
                                              window, extent, scale, split_blocks, rows_smem);                 \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp4_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp4Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max,  \
                                              partial_sum, counters, out, gate, positions, rows, slots,        \
                                              window, extent, scale, split_blocks, rows_smem);                 \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp4_g32_##NT(         \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp4G32Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out,            \
                                                 partial_max, partial_sum, counters, out, gate, positions,     \
                                                 rows, slots, window, extent, scale, split_blocks, rows_smem); \
    }

ATTENTION_BATCH_VERIFY(1)
ATTENTION_BATCH_VERIFY(2)
ATTENTION_BATCH_VERIFY(3)

// Fused single-block no-split batched attention (both decode `rows == 1` and verify
// `rows == 1..=8`): one CTA per `(kv_head, seq)` reads all cache slots + recent keys,
// combines in shared memory/registers, writes `out` (with optional `gate`), and appends
// `k_new, v_new`. Zero partial-buffer traffic and zero atomic counters.
// Grid (8, 1, seqs), 128 threads, sizeof(RowsShared<F>) smem.
template <class F, int NT>
__device__ __forceinline__ void attention_batch_nosplit(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,
    unsigned window, unsigned extent, float scale, char* smem) {
    const size_t z = blockIdx.z;
    const size_t row0 = z * size_t(rows);
    const size_t q_at = row0 * kHeads * kHeadDim;
    const size_t kv_at = row0 * kKvRow;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows_nosplit<F, NT>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                                  bias + row0 * kHeads * extent, sinks + row0 * kHeads, out + q_at,
                                  gate != nullptr ? gate + q_at : nullptr, positions + z, rows, slots, window,
                                  extent, scale, smem);
}

#define ATTENTION_BATCH_NOSPLIT(NT, MIN_BLKS)                                                                    \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_bf16_##NT(     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Bf16Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,     \
                                                rows, slots, window, extent, scale, rows_smem);                 \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp8_##NT(      \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp8Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,      \
                                               rows, slots, window, extent, scale, rows_smem);                  \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp4_##NT(      \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp4Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,      \
                                               rows, slots, window, extent, scale, rows_smem);                  \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp4_g32_##NT(  \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp4G32Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,   \
                                                  rows, slots, window, extent, scale, rows_smem);               \
    }

#if SIPHON_SM89
ATTENTION_BATCH_NOSPLIT(1, 3)
#else
ATTENTION_BATCH_NOSPLIT(1, 2)
#endif
ATTENTION_BATCH_NOSPLIT(2, 2)
ATTENTION_BATCH_NOSPLIT(3, 2)

// The launcher passes these as the dynamic shared memory of the four kernels.
static_assert(sizeof(RowsShared<Bf16Format>) == 32768);
#if SIPHON_SM89
static_assert(sizeof(RowsShared<Fp8Format>) == 32768);
#else
static_assert(sizeof(RowsShared<Fp8Format>) == 49152);
#endif
static_assert(sizeof(RowsShared<Fp4Format>) == 27648);
static_assert(sizeof(RowsShared<Fp4G32Format>) == 26112);
static_assert(sizeof(RowsMerge) <= sizeof(RowsShared<Fp4G32Format>));
static_assert(sizeof(RowsCombine) <= sizeof(RowsShared<Fp4G32Format>));

// Rounds a global cache's keys and values through a 4-bit format and back, in place,
// to measure what a 4-bit cache would cost in quality (`KvQuant` on the host). The
// storage stays BF16, which holds every rounded value exactly for NVFP4 and to 8
// significant bits for q4_0. Row r is row *start + r of k and v, or row r without
// start; each row is [8 heads, 128]. One warp per head of one row of k (blockIdx.y
// 0) or v (1); lane l holds elements 4l .. 4l + 3.
//
// mode 1, NVFP4: per 16 elements, scale s = E4M3(amax / 6) rounded to nearest, each
// element E2M1(x / s) rounded to nearest, ties to even, saturated to +-6.
// mode 2, q4_0 as llama.cpp's quantize_row_q4_0: per 32 elements, d = m / -8 for the
// signed element m of largest magnitude, q = min(15, floor(x / d + 8.5)), value
// (q - 8) * F16(d).
// With rotate, each head goes through the orthonormal 128-point Hadamard transform
// before rounding and back after, as if queries and outputs were rotated the same way
// and the cache stored rotated keys and values.
namespace {

__device__ __forceinline__ float e2m1_round(float y) {
    const float a = fabsf(y);
    float r;
    if (a <= 0.25f) {
        r = 0.f;
    } else if (a < 0.75f) {
        r = 0.5f;
    } else if (a <= 1.25f) {
        r = 1.f;
    } else if (a < 1.75f) {
        r = 1.5f;
    } else if (a <= 2.5f) {
        r = 2.f;
    } else if (a < 3.5f) {
        r = 3.f;
    } else if (a <= 5.f) {
        r = 4.f;
    } else {
        r = 6.f;
    }
    return copysignf(r, y);
}

// The orthonormal Hadamard transform (Sylvester order) of the warp's 128 elements;
// its own inverse.
__device__ __forceinline__ void hadamard128(float (&x)[4]) {
    const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2;
    x[2] = a0 - a2;
    x[1] = a1 + a3;
    x[3] = a1 - a3;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, x[j], m);
            x[j] = (lane & m) ? o - x[j] : x[j] + o;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= 0.08838834764831845f;
    }
}

__device__ __forceinline__ void round_nvfp4(float (&x)[4]) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = s == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[j], s)) * s;
    }
}

__device__ __forceinline__ void round_nvfp4_g32(float (&x)[4]) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = s == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[j], s)) * s;
    }
}

__device__ __forceinline__ void round_q4_0(float (&x)[4]) {
    float m = x[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        if (fabsf(x[j]) > fabsf(m)) {
            m = x[j];
        }
    }
#pragma unroll
    for (unsigned o = 1; o < 8; o <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, m, o);
        // Ties keep the earlier element, as llama.cpp's scan does.
        const bool lower = (threadIdx.x & o) != 0;
        if (fabsf(other) > fabsf(m) || (fabsf(other) == fabsf(m) && lower)) {
            m = other;
        }
    }
    const float d = m / -8.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const float dh = __half2float(__float2half_rn(d));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = min(15, int(x[j] * id + 8.5f));
        x[j] = float(q - 8) * dh;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
kv_round_bf16(__nv_bfloat16* k, __nv_bfloat16* v, const unsigned* start, unsigned first, int mode, int rotate,
              int which) {
    // Everything this kernel reads comes from earlier kernels. It never triggers early, so
    // the next kernel starts after it ends.
    pdl_wait();
    if (!(which & (1 << blockIdx.y))) {
        return;
    }
    const unsigned row = blockIdx.x + first + (start ? *start : 0u);
    __nv_bfloat16* base = (blockIdx.y == 0 ? k : v) + size_t(row) * kKvRow + (threadIdx.x / 32) * kHeadDim +
                          (threadIdx.x & 31u) * 4;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(base[j]);
    }
    if (rotate) {
        hadamard128(x);
    }
    if (mode == 1) {
        round_nvfp4(x);
    } else if (mode == 2) {
        round_q4_0(x);
    } else if (mode == 4) {
        round_nvfp4_g32(x);
    } else {
        unpack_e4m3x4(pack_e4m3x4(x[0], x[1], x[2], x[3]), x);
    }
    if (rotate) {
        hadamard128(x);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        base[j] = __float2bfloat16_rn(x[j]);
    }
}

// Rounds keys per channel instead of per token, as KIVI quantizes them: each group of
// 16 (mode 1, NVFP4) or 32 (mode 2, q4_0) consecutive rows from row `first` shares one
// scale per channel. One thread per group and channel of k ([rows, 1024]).
extern "C" __global__ void __launch_bounds__(256)
kv_round_channels_bf16(__nv_bfloat16* k, unsigned first, unsigned groups, int mode) {
    pdl_wait();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * kKvRow) {
        return;
    }
    const int rows = mode == 1 ? 16 : 32;
    __nv_bfloat16* base = k + (size_t(first) + size_t(i / kKvRow) * rows) * kKvRow + i % kKvRow;
    float x[32];
    float amax = 0.f, m = 0.f;
    for (int r = 0; r < rows; ++r) {
        x[r] = __bfloat162float(base[size_t(r) * kKvRow]);
        if (fabsf(x[r]) > fabsf(m)) {
            m = x[r];
        }
        amax = fmaxf(amax, fabsf(x[r]));
    }
    if (mode == 1) {
        const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
        const float sc = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
        for (int r = 0; r < rows; ++r) {
            x[r] = sc == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[r], sc)) * sc;
        }
    } else {
        const float d = m / -8.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        const float dh = __half2float(__float2half_rn(d));
        for (int r = 0; r < rows; ++r) {
            x[r] = float(min(15, int(x[r] * id + 8.5f)) - 8) * dh;
        }
    }
    for (int r = 0; r < rows; ++r) {
        base[size_t(r) * kKvRow] = __float2bfloat16_rn(x[r]);
    }
}
