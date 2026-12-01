#include "attention_common.cuh"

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
    static constexpr int kRows = 16 * kWarps;
    // BF16 key and value tiles, [64, 128] swizzled: two stages; for Fp8Format /
    // Fp4Format one tile that each staged tile is decoded into.
    static constexpr int kStages = kFp8 ? 1 : 2;
    static constexpr int kKTile = kPrefillKeys * kHeadDim;
    static constexpr int kVTile = kPrefillKeys * kHeadDim;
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
    constexpr float kPLog2 = kPScaleLog2;
    constexpr float kP = kPScale;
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

    // sm.tiles[b] holds prefix sum * kKvHeads of range_of(0..b-1).tiles (Stream-K).
    // Lane l of warp 0 counts 4 blocks (4l..4l+3, covering up to 128 >= kPrefillMaxBlocks)
    // and the warp scans.
    if (warp == 0) {
        unsigned c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = 4 * lane + k;
            if (b < blocks_m) {
                c[k] = range_of(b).tiles * kKvHeads;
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
    }
    __syncthreads();

    // Every block that takes part gets at least one item, so each segment's
    // block holds a piece of its unit.
    const unsigned total = sm.tiles[blocks_m];
    const unsigned grid = min(gridDim.x, total);
    if (blockIdx.x >= grid) {
        return;
    }
    auto begin_of = [&](unsigned b) { return unsigned((unsigned long long)b * total / grid); };
    auto block_of = [&](unsigned x) { return unsigned(((unsigned long long)(x + 1) * grid - 1) / total); };
    const unsigned my_begin = begin_of(blockIdx.x);
    const unsigned my_end = begin_of(blockIdx.x + 1);
    const float score_scale = scale * kLog2e;

    // The Stream-K segment that starts at item x in [0, total).
    int block_m = 0;
    auto segment_at = [&](unsigned x) {
        PrefillSegment g;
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
                        const int dst_off = row * kFp4HeadBytes + group * 16;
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
                        const int dst_off = row * kFp4HeadBytes + group * 8;
                        *reinterpret_cast<uint2*>(&sm.k8[stage][dst_off]) = kd;
                        *reinterpret_cast<uint2*>(&sm.v8[stage][dst_off]) = vd;
                        sm.k8[stage][kScalesAt + row * F::kFp4Scales + group] = ks;
                        sm.v8[stage][kScalesAt + row * F::kFp4Scales + group] = vs;
                    }
                }
            } else {
                // 4 chunks of 32 E2M1 values per row (unswizzled for F16 decode), then the
                // row's 4 or 8 scales after the tile's data.
                constexpr int kChunks = kFp4HeadBytes / 16;
                const int chunk = threadIdx.x % kChunks;
#pragma unroll
                for (int row = threadIdx.x / kChunks; row < kPrefillKeys; row += kThreads / kChunks) {
                    const bool valid = tile.p0 + row < tile.end;
                    unsigned source = first + row;
                    source = source >= wrap ? source - wrap : source;
                    const unsigned slot = valid ? source : 0;
                    const size_t offset = fp4_data_f<F>(slot, g.kv_head) + chunk * 16;
                    const int dst_off = row * kFp4HeadBytes + chunk * 16;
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
                    *reinterpret_cast<uint4*>(&sm.k8[stage][row * kHeadDim + chunk * 16]) = kk;
                    *reinterpret_cast<uint4*>(&sm.v8[stage][row * kHeadDim + chunk * 16]) = vv;
                } else {
                    const size_t offset = size_t(valid ? source : 0) * kKvRow + g.kv_head * kHeadDim + chunk * 16;
                    copy_async16(&sm.k8[stage][row * kHeadDim + chunk * 16], k_src + offset, valid);
                    copy_async16(&sm.v8[stage][row * kHeadDim + chunk * 16], v_src + offset, valid);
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
    // dims 16s + 2(lane % 4) + 8(j >> 1) and the next.
    uint32_t qa[kHeadDim / 16][4];
    auto load_q = [&](const PrefillSegment& g) {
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

    // BF16 blocks run the two halves of their warps half a tile apart: warps 4-7 ("late"
    // warps) compute each tile's P V at the start of the next tile so one warp's scores
    // and softmax run while the other's products keep the tensor cores busy. BF16 late
    // warps read `sm.v[1 - stage]` directly, so they sync on barrier 1 before refilling it.
    constexpr bool kSkewBf16 = !kFp8;
    const bool late = kSkewBf16 && warp >= kWarps / 2;
    uint32_t pending[kPrefillKeys / 16][4];
    bool has_pending = false;

    // The first segment's first tile, bias and queries. Each later segment's
    // are copied during the last tile of the segment before it.
    PrefillSegment seg = segment_at(my_begin);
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
        const bool has_next = seg.unit_begin + seg.t_end < my_end;
        const PrefillSegment next_seg = segment_at(has_next ? seg.unit_begin + seg.t_end : seg.begin);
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
            if constexpr (F::kFp4) {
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
            const __nv_bfloat16* keys = sm.k[kFp8 ? 0 : stage];
            const __nv_bfloat16* values = sm.v[kFp8 ? 0 : stage];

            // S = Q K^T: n-tile n holds keys 8n..8n+7.
            float s[kPrefillKeys / 8][4] = {};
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
                            s[n][e] = fmaf(b, kLog2e, s[n][e] * score_scale);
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
                            float x = s[n][e] * score_scale;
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
                const float nm0 = fmaxf(m[0], mx0 * score_scale);
                const float nm1 = fmaxf(m[1], mx1 * score_scale);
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
                        s[n][e] = exp2_ftz(fmaf(s[n][e], score_scale, -offset[e / 2]));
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
            stage ^= 1;
        }
        // The late warps' last tile, whose values sit in the stage before the
        // next segment's.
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
static_assert(sizeof(PrefillShared<Fp4Format, kPrefillWarps>) <= 84432);
static_assert(sizeof(PrefillShared<Fp4G32Format, kPrefillWarps>) <= 84432);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4HeadScales) <= PrefillShared<Fp4Format, kPrefillWarps>::kStaged);
static_assert(kPrefillKeys * (kFp4HeadBytes + kFp4G32HeadScales) <= PrefillShared<Fp4G32Format, kPrefillWarps>::kStaged);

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
