// Persistent low-latency CPU SIMD worker thread pool (AVX-512 BF16 with AVX2 + FMA fallback)
// for host-offloaded Qwen 4 NVFP4 routed MoE experts (`gate_proj`, `up_proj`, SwiGLU, `down_proj`,
// router-weighted combine).
//
// Compiled only on Linux x86_64 via `crates/siphon-cuda/build.rs`. Hot functions use explicit
// `__attribute__((target(...)))` multiversioning so the object links safely on any x86_64 machine
// and dispatches at runtime via `siphon_cpu_moe_supported()` (honoring `SIPHON_CPU_MOE_ISA`).

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

constexpr int MAX_THREADS = 64;
constexpr int MAX_TOPK = 16;
constexpr int MAX_HIDDEN = 4096;
constexpr int MAX_INTER = 2048;
constexpr uint64_t IDLE_SPIN_NS = 5000000ULL;  // 5 ms active spin before sleeping

// Must match `CpuMoeDoorbell` in `crates/siphon-cuda/src/ops/qwen4/qwen4.cu` and `cpu_moe.rs`.
struct alignas(64) CpuMoeDoorbell {
    alignas(64) uint32_t req_seq;
    uint32_t layer_idx;
    uint32_t start_slot;
    uint32_t num_slots;
    uint32_t inter;
    uint32_t hidden;
    alignas(64) uint32_t done_seq;
    alignas(64) int32_t topk_ids[MAX_TOPK];
    alignas(64) float topk_weights[MAX_TOPK];
    alignas(64) uint16_t x_bf16[MAX_HIDDEN];
    alignas(64) float out_f32[MAX_HIDDEN];
};

static_assert(offsetof(CpuMoeDoorbell, req_seq) == 0, "req_seq offset");
static_assert(offsetof(CpuMoeDoorbell, done_seq) == 64, "done_seq offset");
static_assert(offsetof(CpuMoeDoorbell, topk_ids) == 128, "topk_ids offset");
static_assert(offsetof(CpuMoeDoorbell, topk_weights) == 192, "topk_weights offset");
static_assert(offsetof(CpuMoeDoorbell, x_bf16) == 256, "x_bf16 offset");
static_assert(offsetof(CpuMoeDoorbell, out_f32) == 8448, "out_f32 offset");

struct CpuMoeLayerDesc {
    const uint8_t* gate_w;
    const uint8_t* gate_s;
    const float* gate_s2;
    const uint8_t* up_w;
    const uint8_t* up_s;
    const float* up_s2;
    const uint8_t* down_w;
    const uint8_t* down_s;
    const float* down_s2;
    uint32_t num_experts;
    uint32_t inter;
    uint32_t hidden;
};

enum CpuMoeIsa : int {
    CPU_MOE_ISA_NONE = 0,
    CPU_MOE_ISA_AVX2_FMA = 1,
    CPU_MOE_ISA_AVX512_BF16 = 2,
};

static constexpr float E2M1_F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact 2x-scaled signed int8 LUT for AVX2 `vpshufb`: `E2M1_X2_I8[n] * (0.5 * E4M3_scale)` is
// bit-exact in FP32 for every NVFP4 nibble and every E4M3 scale byte.
alignas(32) static constexpr int8_t E2M1_X2_I8_32[32] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

alignas(64) static uint8_t E2M1_BF16_LO_64[64];
alignas(64) static uint8_t E2M1_BF16_HI_64[64];
alignas(64) static float E4M3_F32[256];
alignas(64) static float E4M3_HALF_F32[256];
static std::atomic<bool> g_luts_init{false};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void init_luts() {
    if (g_luts_init.load(std::memory_order_acquire)) return;
    uint8_t lo[16], hi[16];
    for (int i = 0; i < 16; ++i) {
        uint16_t bf = f32_to_bf16(E2M1_F32[i]);
        lo[i] = static_cast<uint8_t>(bf & 0xFFu);
        hi[i] = static_cast<uint8_t>(bf >> 8);
    }
    for (int lane = 0; lane < 4; ++lane) {
        memcpy(E2M1_BF16_LO_64 + lane * 16, lo, 16);
        memcpy(E2M1_BF16_HI_64 + lane * 16, hi, 16);
    }
    for (int i = 0; i < 256; ++i) {
        int s = (i >> 7) & 1;
        int e = (i >> 3) & 0xF;
        int m = i & 0x7;
        float v = 0.0f;
        if (e == 0) {
            v = ldexpf(static_cast<float>(m) / 8.0f, -6);
        } else if (e == 15 && m == 7) {
            v = 0.0f;
        } else {
            v = ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
        }
        E4M3_F32[i] = s ? -v : v;
        E4M3_HALF_F32[i] = 0.5f * E4M3_F32[i];
    }
    g_luts_init.store(true, std::memory_order_release);
}

static inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static void pin_thread(int cpu_id) {
    if (cpu_id < 0) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

// Discover physical core primary CPUs first, then SMT siblings, up to `max_out`.
// Writes the number of primary physical cores into `*out_primary`.
static int discover_cpus(int* out_cpus, int max_out, int* out_primary) {
    long n_online = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_online <= 0) n_online = 1;
    if (n_online > 256) n_online = 256;

    int primary[256];
    int n_primary = 0;
    int secondary[256];
    int n_secondary = 0;

    for (int c = 0; c < static_cast<int>(n_online); ++c) {
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE* f = fopen(path, "r");
        int first_sib = c;
        if (f != nullptr) {
            if (fscanf(f, "%d", &first_sib) != 1) {
                first_sib = c;
            }
            fclose(f);
        }
        if (first_sib == c) {
            primary[n_primary++] = c;
        } else {
            secondary[n_secondary++] = c;
        }
    }

    int count = 0;
    for (int i = 0; i < n_primary && count < max_out; ++i) {
        out_cpus[count++] = primary[i];
    }
    *out_primary = count;
    for (int i = 0; i < n_secondary && count < max_out; ++i) {
        out_cpus[count++] = secondary[i];
    }
    return count;
}

// Reorder `x_in[0..K]` in 64-element blocks for zero-cross-lane `vpshufb + unpacklo/hi`.
static inline void pack_x_for_vpshufb(const uint16_t* __restrict__ x_in,
                                      uint16_t* __restrict__ x_out, int K) {
    for (int k = 0; k < K; k += 64) {
        uint16_t* x0 = x_out + k;
        uint16_t* x1 = x_out + k + 32;
        for (int j = 0; j < 8; ++j) {
            x0[0 + j] = x_in[k + 0 + 2 * j];
            x0[8 + j] = x_in[k + 32 + 2 * j];
            x0[16 + j] = x_in[k + 0 + 2 * j + 1];
            x0[24 + j] = x_in[k + 32 + 2 * j + 1];

            x1[0 + j] = x_in[k + 16 + 2 * j];
            x1[8 + j] = x_in[k + 48 + 2 * j];
            x1[16 + j] = x_in[k + 16 + 2 * j + 1];
            x1[24 + j] = x_in[k + 48 + 2 * j + 1];
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,fma")))
static inline void dot_nvfp4_fast_4rows(const uint8_t* __restrict__ w_base,
                                        const uint8_t* __restrict__ s_base,
                                        const uint16_t* __restrict__ x_packed, int K,
                                        __m512i lut_lo, __m512i lut_hi, float out4[4]) {
    const int w_stride = K >> 1;
    const int s_stride = K >> 4;
    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + w_stride;
    const uint8_t* w2 = w_base + 2 * w_stride;
    const uint8_t* w3 = w_base + 3 * w_stride;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + s_stride;
    const uint8_t* s2 = s_base + 2 * s_stride;
    const uint8_t* s3 = s_base + 3 * s_stride;

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __mmask16 mask_g23 = 0xF0F0;

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    for (int k = 0; k < K; k += 64) {
        __m512bh xv0 = reinterpret_cast<__m512bh>(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_packed + k)));
        __m512bh xv1 = reinterpret_cast<__m512bh>(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_packed + k + 32)));
        const int kb = k >> 1;
        const int g = k >> 4;
        if (kb + 192 < w_stride) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + kb + 192), _MM_HINT_T0);
        }

#define STEP64(WR, SR, ACC)                                                                        \
    do {                                                                                           \
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((WR) + kb));             \
        __m256i lo_n = _mm256_and_si256(raw, mask0f);                                              \
        __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);                        \
        __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(lo_n), hi_n, 1);                   \
        __m512i blo = _mm512_shuffle_epi8(lut_lo, nib);                                            \
        __m512i bhi = _mm512_shuffle_epi8(lut_hi, nib);                                            \
        __m512bh wf0 = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi8(blo, bhi));                 \
        __m512bh wf1 = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi8(blo, bhi));                 \
        __m512 p0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wf0, xv0);                               \
        __m512 p1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wf1, xv1);                               \
        __m512 sc02 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(E4M3_F32[(SR)[g + 0]]), mask_g23,  \
                                                 _mm_load_ss(&E4M3_F32[(SR)[g + 2]]));             \
        __m512 sc13 = _mm512_mask_broadcastss_ps(_mm512_set1_ps(E4M3_F32[(SR)[g + 1]]), mask_g23,  \
                                                 _mm_load_ss(&E4M3_F32[(SR)[g + 3]]));             \
        (ACC) = _mm512_fmadd_ps(p0, sc02, (ACC));                                                  \
        (ACC) = _mm512_fmadd_ps(p1, sc13, (ACC));                                                  \
    } while (0)

        STEP64(w0, s0, acc0);
        STEP64(w1, s1, acc1);
        STEP64(w2, s2, acc2);
        STEP64(w3, s3, acc3);
#undef STEP64
    }
    out4[0] = _mm512_reduce_add_ps(acc0);
    out4[1] = _mm512_reduce_add_ps(acc1);
    out4[2] = _mm512_reduce_add_ps(acc2);
    out4[3] = _mm512_reduce_add_ps(acc3);
}

// Pack `x_in[0..K]` (BF16) into FP32 even/odd halves per 16-element NVFP4 scale group for AVX2.
static inline void pack_x_for_avx2(const uint16_t* __restrict__ x_in,
                                   float* __restrict__ x_out, int K) {
    for (int k = 0; k < K; k += 16) {
        float* xe = x_out + k;
        float* xo = x_out + k + 8;
        for (int j = 0; j < 8; ++j) {
            xe[j] = bf16_to_f32(x_in[k + 2 * j]);
            xo[j] = bf16_to_f32(x_in[k + 2 * j + 1]);
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline void dot_nvfp4_avx2_4rows(const uint8_t* __restrict__ w_base,
                                        const uint8_t* __restrict__ s_base,
                                        const float* __restrict__ x_packed, int K,
                                        __m256i lut_i8, float out4[4]) {
    const int w_stride = K >> 1;
    const int s_stride = K >> 4;
    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + w_stride;
    const uint8_t* w2 = w_base + 2 * w_stride;
    const uint8_t* w3 = w_base + 3 * w_stride;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + s_stride;
    const uint8_t* s2 = s_base + 2 * s_stride;
    const uint8_t* s3 = s_base + 3 * s_stride;

    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int k = 0; k < K; k += 32) {
        const __m256 xe0 = _mm256_load_ps(x_packed + k + 0);
        const __m256 xo0 = _mm256_load_ps(x_packed + k + 8);
        const __m256 xe1 = _mm256_load_ps(x_packed + k + 16);
        const __m256 xo1 = _mm256_load_ps(x_packed + k + 24);
        const int kb = k >> 1;
        const int g = k >> 4;
        if (kb + 192 < w_stride) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + kb + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + kb + 192), _MM_HINT_T0);
        }

#define STEP32_AVX2(WR, SR, ACC)                                                                   \
    do {                                                                                           \
        __m128i raw128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((WR) + kb));             \
        __m128i hi_shift = _mm_srli_epi16(raw128, 4);                                              \
        __m256i nib = _mm256_and_si256(_mm256_set_m128i(hi_shift, raw128), mask0f);                \
        __m256i wi8 = _mm256_shuffle_epi8(lut_i8, nib);                                            \
        __m128i w_lo = _mm256_castsi256_si128(wi8);                                                \
        __m128i w_hi = _mm256_extracti128_si256(wi8, 1);                                           \
        __m256 we0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo));                               \
        __m256 wo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi));                               \
        __m256 p0 = _mm256_fmadd_ps(wo0, xo0, _mm256_mul_ps(we0, xe0));                            \
        (ACC) = _mm256_fmadd_ps(p0, _mm256_broadcast_ss(&E4M3_HALF_F32[(SR)[g + 0]]), (ACC));      \
        __m256 we1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8)));            \
        __m256 wo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8)));            \
        __m256 p1 = _mm256_fmadd_ps(wo1, xo1, _mm256_mul_ps(we1, xe1));                            \
        (ACC) = _mm256_fmadd_ps(p1, _mm256_broadcast_ss(&E4M3_HALF_F32[(SR)[g + 1]]), (ACC));      \
    } while (0)

        STEP32_AVX2(w0, s0, acc0);
        STEP32_AVX2(w1, s1, acc1);
        STEP32_AVX2(w2, s2, acc2);
        STEP32_AVX2(w3, s3, acc3);
#undef STEP32_AVX2
    }
    out4[0] = hsum256_ps(acc0);
    out4[1] = hsum256_ps(acc1);
    out4[2] = hsum256_ps(acc2);
    out4[3] = hsum256_ps(acc3);
}

struct SpinBarrier {
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<uint32_t> generation{0};

    inline void wait(int nthreads, uint32_t& local_gen) {
        uint32_t target = local_gen + 1u;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthreads - 1) {
            arrived.store(0, std::memory_order_relaxed);
            generation.store(target, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) != target) {
                _mm_pause();
            }
        }
        local_gen = target;
    }
};

struct CpuMoePool;

struct WorkerArg {
    CpuMoePool* pool;
    int tid;
    int cpu_id;
};

struct CpuMoePool {
    CpuMoeDoorbell* doorbell;
    CpuMoeLayerDesc* layers;
    uint32_t num_layers;
    int num_threads;
    bool use_avx512 = false;
    int cpus[MAX_THREADS];
    pthread_t threads[MAX_THREADS];
    WorkerArg args[MAX_THREADS];

    // Synchronization between coordinator (tid=0) and workers (tid=1..num_threads-1)
    alignas(64) std::atomic<uint64_t> work_epoch{0};
    alignas(64) std::atomic<uint32_t> stop_flag{0};
    alignas(64) std::atomic<uint32_t> workers_sleep_req{0};
    pthread_mutex_t sleep_mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t sleep_cv = PTHREAD_COND_INITIALIZER;

    SpinBarrier mid_barrier;
    SpinBarrier done_barrier;

    // Active job parameters (written by tid=0 before incrementing `work_epoch`, read-only by all)
    alignas(64) uint32_t job_layer = 0;
    uint32_t job_num_slots = 0;
    uint32_t job_inter = 0;
    uint32_t job_hidden = 0;
    int32_t job_ids[MAX_TOPK] = {};
    float job_weights[MAX_TOPK] = {};

    // Packed activations: BF16 for AVX-512 BF16 path, FP32 even/odd for AVX2+FMA path.
    alignas(64) uint16_t x_packed[MAX_HIDDEN];
    alignas(64) uint16_t mid_packed[MAX_TOPK][MAX_INTER];
    alignas(64) float x_f32[MAX_HIDDEN];
    alignas(64) float mid_f32[MAX_TOPK][MAX_INTER];
};

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,fma")))
static void execute_job_slice(CpuMoePool* pool, int tid, uint32_t& mid_gen, uint32_t& done_gen) {
    const uint32_t layer_idx = pool->job_layer;
    const int num_slots = static_cast<int>(pool->job_num_slots);
    const int inter = static_cast<int>(pool->job_inter);
    const int hidden = static_cast<int>(pool->job_hidden);
    const int nthreads = pool->num_threads;

    if (layer_idx >= pool->num_layers || pool->layers[layer_idx].gate_w == nullptr ||
        num_slots <= 0 || num_slots > MAX_TOPK || inter <= 0 || inter > MAX_INTER ||
        hidden <= 0 || hidden > MAX_HIDDEN || (inter & 63) != 0 || (hidden & 63) != 0) {
        pool->mid_barrier.wait(nthreads, mid_gen);
        pool->done_barrier.wait(nthreads, done_gen);
        return;
    }

    const CpuMoeLayerDesc& L = pool->layers[layer_idx];
    const size_t gu_w_expert = static_cast<size_t>(inter) * static_cast<size_t>(hidden >> 1);
    const size_t gu_s_expert = static_cast<size_t>(inter) * static_cast<size_t>(hidden >> 4);
    const size_t dn_w_expert = static_cast<size_t>(hidden) * static_cast<size_t>(inter >> 1);
    const size_t dn_s_expert = static_cast<size_t>(hidden) * static_cast<size_t>(inter >> 4);

    const __m512i lut_lo = _mm512_load_si512(E2M1_BF16_LO_64);
    const __m512i lut_hi = _mm512_load_si512(E2M1_BF16_HI_64);

    // Phase 1: Gate + Up + exact BF16-rounded SwiGLU, writing directly into `mid_packed[slot]`.
    // Partition in 4-row chunks across `(slot, inter/4)` so each thread streams contiguous rows.
    const int inter4 = inter >> 2;
    const int total_gu4 = num_slots * inter4;
    const int gu_start = (total_gu4 * tid) / nthreads;
    const int gu_end = (total_gu4 * (tid + 1)) / nthreads;

    for (int c = gu_start; c < gu_end; ++c) {
        const int slot = c / inter4;
        const int i = (c - slot * inter4) << 2;
        const int e = pool->job_ids[slot];
        const size_t w_off = static_cast<size_t>(e) * gu_w_expert +
                             static_cast<size_t>(i) * static_cast<size_t>(hidden >> 1);
        const size_t s_off = static_cast<size_t>(e) * gu_s_expert +
                             static_cast<size_t>(i) * static_cast<size_t>(hidden >> 4);

        float g_vals[4], u_vals[4];
        dot_nvfp4_fast_4rows(L.gate_w + w_off, L.gate_s + s_off, pool->x_packed, hidden, lut_lo,
                             lut_hi, g_vals);
        dot_nvfp4_fast_4rows(L.up_w + w_off, L.up_s + s_off, pool->x_packed, hidden, lut_lo,
                             lut_hi, u_vals);

        const float g_s2 = L.gate_s2[e];
        const float u_s2 = L.up_s2[e];

        // Map `i..i+3` (4 contiguous elements within one 16-element group) directly into
        // `pack_x_for_vpshufb` order so zero repack pass or second barrier is needed!
        const int k_block = i & ~63;
        const int grp = (i & 63) >> 4;
        const int j = (i & 15) >> 1;
        const int base = k_block + ((grp & 1) ? 32 : 0) + ((grp >> 1) ? 8 : 0);
        uint16_t* dst = pool->mid_packed[slot];

        auto swiglu_bf16 = [](float gv, float uv) -> uint16_t {
            float gb = bf16_to_f32(f32_to_bf16(gv));
            float ub = bf16_to_f32(f32_to_bf16(uv));
            float act = (gb / (1.0f + expf(-gb))) * ub;
            return f32_to_bf16(act);
        };

        dst[base + j] = swiglu_bf16(g_vals[0] * g_s2, u_vals[0] * u_s2);
        dst[base + 16 + j] = swiglu_bf16(g_vals[1] * g_s2, u_vals[1] * u_s2);
        dst[base + j + 1] = swiglu_bf16(g_vals[2] * g_s2, u_vals[2] * u_s2);
        dst[base + 16 + j + 1] = swiglu_bf16(g_vals[3] * g_s2, u_vals[3] * u_s2);
    }

    pool->mid_barrier.wait(nthreads, mid_gen);

    // Phase 2: Down projection + exact per-expert BF16 rounding + router-weighted sum.
    // Expert-outer / row-inner loop streams a contiguous slice of each expert's `down_w`
    // (32 KiB per expert for H=2048, 16 threads) while accumulating into an L1-hot local buffer.
    const int hidden4 = hidden >> 2;
    const int h4_start = (hidden4 * tid) / nthreads;
    const int h4_end = (hidden4 * (tid + 1)) / nthreads;
    const int h_start = h4_start << 2;
    const int h_count = (h4_end - h4_start) << 2;

    if (h_count > 0) {
        alignas(64) float local_acc[MAX_HIDDEN];
        memset(local_acc, 0, static_cast<size_t>(h_count) * sizeof(float));

        for (int slot = 0; slot < num_slots; ++slot) {
            const int e = pool->job_ids[slot];
            const float rw = pool->job_weights[slot];
            const float d_s2 = L.down_s2[e];
            const uint8_t* dw_e = L.down_w + static_cast<size_t>(e) * dn_w_expert;
            const uint8_t* ds_e = L.down_s + static_cast<size_t>(e) * dn_s_expert;
            const uint16_t* mp = pool->mid_packed[slot];

            for (int lh = 0; lh < h_count; lh += 4) {
                const int h = h_start + lh;
                float vals[4];
                dot_nvfp4_fast_4rows(dw_e + static_cast<size_t>(h) * static_cast<size_t>(inter >> 1),
                                     ds_e + static_cast<size_t>(h) * static_cast<size_t>(inter >> 4),
                                     mp, inter, lut_lo, lut_hi, vals);
                local_acc[lh + 0] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[0] * d_s2)), rw, local_acc[lh + 0]);
                local_acc[lh + 1] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[1] * d_s2)), rw, local_acc[lh + 1]);
                local_acc[lh + 2] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[2] * d_s2)), rw, local_acc[lh + 2]);
                local_acc[lh + 3] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[3] * d_s2)), rw, local_acc[lh + 3]);
            }
        }

        memcpy(pool->doorbell->out_f32 + h_start, local_acc,
               static_cast<size_t>(h_count) * sizeof(float));
    }

    pool->done_barrier.wait(nthreads, done_gen);
}

__attribute__((target("avx2,fma")))
static void execute_job_slice_avx2(CpuMoePool* pool, int tid, uint32_t& mid_gen,
                                   uint32_t& done_gen) {
    const uint32_t layer_idx = pool->job_layer;
    const int num_slots = static_cast<int>(pool->job_num_slots);
    const int inter = static_cast<int>(pool->job_inter);
    const int hidden = static_cast<int>(pool->job_hidden);
    const int nthreads = pool->num_threads;

    if (layer_idx >= pool->num_layers || pool->layers[layer_idx].gate_w == nullptr ||
        num_slots <= 0 || num_slots > MAX_TOPK || inter <= 0 || inter > MAX_INTER ||
        hidden <= 0 || hidden > MAX_HIDDEN || (inter & 63) != 0 || (hidden & 63) != 0) {
        pool->mid_barrier.wait(nthreads, mid_gen);
        pool->done_barrier.wait(nthreads, done_gen);
        return;
    }

    const CpuMoeLayerDesc& L = pool->layers[layer_idx];
    const size_t gu_w_expert = static_cast<size_t>(inter) * static_cast<size_t>(hidden >> 1);
    const size_t gu_s_expert = static_cast<size_t>(inter) * static_cast<size_t>(hidden >> 4);
    const size_t dn_w_expert = static_cast<size_t>(hidden) * static_cast<size_t>(inter >> 1);
    const size_t dn_s_expert = static_cast<size_t>(hidden) * static_cast<size_t>(inter >> 4);

    const __m256i lut_i8 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(E2M1_X2_I8_32));

    // Phase 1: Gate + Up + exact BF16-rounded SwiGLU, writing directly into `mid_f32[slot]`
    // in per-16-group even/odd layout so zero repack pass or second barrier is needed.
    const int inter4 = inter >> 2;
    const int total_gu4 = num_slots * inter4;
    const int gu_start = (total_gu4 * tid) / nthreads;
    const int gu_end = (total_gu4 * (tid + 1)) / nthreads;

    for (int c = gu_start; c < gu_end; ++c) {
        const int slot = c / inter4;
        const int i = (c - slot * inter4) << 2;
        const int e = pool->job_ids[slot];
        const size_t w_off = static_cast<size_t>(e) * gu_w_expert +
                             static_cast<size_t>(i) * static_cast<size_t>(hidden >> 1);
        const size_t s_off = static_cast<size_t>(e) * gu_s_expert +
                             static_cast<size_t>(i) * static_cast<size_t>(hidden >> 4);

        float g_vals[4], u_vals[4];
        dot_nvfp4_avx2_4rows(L.gate_w + w_off, L.gate_s + s_off, pool->x_f32, hidden, lut_i8,
                             g_vals);
        dot_nvfp4_avx2_4rows(L.up_w + w_off, L.up_s + s_off, pool->x_f32, hidden, lut_i8, u_vals);

        const float g_s2 = L.gate_s2[e];
        const float u_s2 = L.up_s2[e];

        const int grp_base = i & ~15;
        const int j = (i & 15) >> 1;
        float* dst = pool->mid_f32[slot];

        auto swiglu_bf16_f32 = [](float gv, float uv) -> float {
            float gb = bf16_to_f32(f32_to_bf16(gv));
            float ub = bf16_to_f32(f32_to_bf16(uv));
            float act = (gb / (1.0f + expf(-gb))) * ub;
            return bf16_to_f32(f32_to_bf16(act));
        };

        dst[grp_base + j] = swiglu_bf16_f32(g_vals[0] * g_s2, u_vals[0] * u_s2);
        dst[grp_base + 8 + j] = swiglu_bf16_f32(g_vals[1] * g_s2, u_vals[1] * u_s2);
        dst[grp_base + j + 1] = swiglu_bf16_f32(g_vals[2] * g_s2, u_vals[2] * u_s2);
        dst[grp_base + 8 + j + 1] = swiglu_bf16_f32(g_vals[3] * g_s2, u_vals[3] * u_s2);
    }

    pool->mid_barrier.wait(nthreads, mid_gen);

    // Phase 2: Down projection + exact per-expert BF16 rounding + router-weighted sum.
    const int hidden4 = hidden >> 2;
    const int h4_start = (hidden4 * tid) / nthreads;
    const int h4_end = (hidden4 * (tid + 1)) / nthreads;
    const int h_start = h4_start << 2;
    const int h_count = (h4_end - h4_start) << 2;

    if (h_count > 0) {
        alignas(64) float local_acc[MAX_HIDDEN];
        memset(local_acc, 0, static_cast<size_t>(h_count) * sizeof(float));

        for (int slot = 0; slot < num_slots; ++slot) {
            const int e = pool->job_ids[slot];
            const float rw = pool->job_weights[slot];
            const float d_s2 = L.down_s2[e];
            const uint8_t* dw_e = L.down_w + static_cast<size_t>(e) * dn_w_expert;
            const uint8_t* ds_e = L.down_s + static_cast<size_t>(e) * dn_s_expert;
            const float* mp = pool->mid_f32[slot];

            for (int lh = 0; lh < h_count; lh += 4) {
                const int h = h_start + lh;
                float vals[4];
                dot_nvfp4_avx2_4rows(
                    dw_e + static_cast<size_t>(h) * static_cast<size_t>(inter >> 1),
                    ds_e + static_cast<size_t>(h) * static_cast<size_t>(inter >> 4), mp, inter,
                    lut_i8, vals);
                local_acc[lh + 0] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[0] * d_s2)), rw, local_acc[lh + 0]);
                local_acc[lh + 1] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[1] * d_s2)), rw, local_acc[lh + 1]);
                local_acc[lh + 2] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[2] * d_s2)), rw, local_acc[lh + 2]);
                local_acc[lh + 3] =
                    fmaf(bf16_to_f32(f32_to_bf16(vals[3] * d_s2)), rw, local_acc[lh + 3]);
            }
        }

        memcpy(pool->doorbell->out_f32 + h_start, local_acc,
               static_cast<size_t>(h_count) * sizeof(float));
    }

    pool->done_barrier.wait(nthreads, done_gen);
}

static inline void execute_job_dispatch(CpuMoePool* pool, int tid, uint32_t& mid_gen,
                                        uint32_t& done_gen) {
    if (pool->use_avx512) {
        execute_job_slice(pool, tid, mid_gen, done_gen);
    } else {
        execute_job_slice_avx2(pool, tid, mid_gen, done_gen);
    }
}

static void* worker_main(void* raw_arg) {
    auto* wa = static_cast<WorkerArg*>(raw_arg);
    CpuMoePool* pool = wa->pool;
    const int tid = wa->tid;
    pin_thread(wa->cpu_id);

    uint32_t mid_gen = 0;
    uint32_t done_gen = 0;

    if (tid == 0) {
        // Coordinator thread: polls GPU doorbell, packs x, dispatches all threads, releases done.
        CpuMoeDoorbell* db = pool->doorbell;
        uint32_t last_seq = __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE);
        uint64_t last_active_ns = monotonic_ns();
        uint64_t epoch = 0;
        uint32_t spin_count = 0;

        while (pool->stop_flag.load(std::memory_order_acquire) == 0) {
            uint32_t seq = __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE);
            if (seq == last_seq) {
                _mm_pause();
                if ((++spin_count & 4095u) == 0) {
                    if (monotonic_ns() - last_active_ns > IDLE_SPIN_NS) {
                        if (pool->workers_sleep_req.load(std::memory_order_relaxed) == 0) {
                            pthread_mutex_lock(&pool->sleep_mtx);
                            pool->workers_sleep_req.store(1, std::memory_order_release);
                            pthread_mutex_unlock(&pool->sleep_mtx);
                        }
                        usleep(200);
                    }
                }
                continue;
            }

            // New request from GPU!
            last_seq = seq;
            spin_count = 0;

            pool->job_layer = db->layer_idx;
            pool->job_num_slots = db->num_slots;
            pool->job_inter = db->inter;
            pool->job_hidden = db->hidden;
            const int nslots = static_cast<int>(pool->job_num_slots);
            for (int s = 0; s < nslots && s < MAX_TOPK; ++s) {
                pool->job_ids[s] = db->topk_ids[s];
                pool->job_weights[s] = db->topk_weights[s];
            }
            if (pool->job_hidden <= MAX_HIDDEN && (pool->job_hidden & 63) == 0) {
                if (pool->use_avx512) {
                    pack_x_for_vpshufb(db->x_bf16, pool->x_packed,
                                       static_cast<int>(pool->job_hidden));
                } else {
                    pack_x_for_avx2(db->x_bf16, pool->x_f32, static_cast<int>(pool->job_hidden));
                }
            }

            // Wake workers
            epoch += 1;
            if (pool->workers_sleep_req.load(std::memory_order_relaxed) != 0) {
                pthread_mutex_lock(&pool->sleep_mtx);
                pool->workers_sleep_req.store(0, std::memory_order_release);
                pool->work_epoch.store(epoch, std::memory_order_release);
                pthread_cond_broadcast(&pool->sleep_cv);
                pthread_mutex_unlock(&pool->sleep_mtx);
            } else {
                pool->work_epoch.store(epoch, std::memory_order_release);
            }

            execute_job_dispatch(pool, 0, mid_gen, done_gen);

            // Publish completion to GPU across PCIe!
            __atomic_store_n(&db->done_seq, seq, __ATOMIC_RELEASE);
            last_active_ns = monotonic_ns();
        }
    } else {
        uint64_t local_epoch = 0;
        while (true) {
            while (true) {
                if (pool->work_epoch.load(std::memory_order_acquire) != local_epoch) {
                    break;
                }
                if (pool->stop_flag.load(std::memory_order_acquire) != 0) {
                    return nullptr;
                }
                if (pool->workers_sleep_req.load(std::memory_order_acquire) != 0) {
                    pthread_mutex_lock(&pool->sleep_mtx);
                    while (pool->work_epoch.load(std::memory_order_acquire) == local_epoch &&
                           pool->stop_flag.load(std::memory_order_acquire) == 0 &&
                           pool->workers_sleep_req.load(std::memory_order_acquire) != 0) {
                        pthread_cond_wait(&pool->sleep_cv, &pool->sleep_mtx);
                    }
                    pthread_mutex_unlock(&pool->sleep_mtx);
                } else {
                    _mm_pause();
                }
            }
            if (pool->stop_flag.load(std::memory_order_acquire) != 0) {
                return nullptr;
            }
            local_epoch = pool->work_epoch.load(std::memory_order_acquire);
            execute_job_dispatch(pool, tid, mid_gen, done_gen);
        }
    }
    return nullptr;
}

static int resolve_cpu_moe_isa() {
    __builtin_cpu_init();
    const bool has_avx512 =
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bf16") &&
        __builtin_cpu_supports("fma");
    const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");

    const char* override_isa = getenv("SIPHON_CPU_MOE_ISA");
    if (override_isa != nullptr && override_isa[0] != '\0') {
        if (strcmp(override_isa, "avx2") == 0 || strcmp(override_isa, "avx2-fma") == 0) {
            return has_avx2 ? CPU_MOE_ISA_AVX2_FMA : CPU_MOE_ISA_NONE;
        }
        if (strcmp(override_isa, "avx512") == 0 || strcmp(override_isa, "avx512-bf16") == 0) {
            return has_avx512 ? CPU_MOE_ISA_AVX512_BF16 : CPU_MOE_ISA_NONE;
        }
    }
    if (has_avx512) return CPU_MOE_ISA_AVX512_BF16;
    if (has_avx2) return CPU_MOE_ISA_AVX2_FMA;
    return CPU_MOE_ISA_NONE;
}

}  // namespace

extern "C" {

int siphon_cpu_moe_supported() { return resolve_cpu_moe_isa(); }

const char* siphon_cpu_moe_isa_name(const void* handle) {
    if (handle != nullptr) {
        return static_cast<const CpuMoePool*>(handle)->use_avx512 ? "avx512-bf16" : "avx2-fma";
    }
    switch (resolve_cpu_moe_isa()) {
        case CPU_MOE_ISA_AVX512_BF16:
            return "avx512-bf16";
        case CPU_MOE_ISA_AVX2_FMA:
            return "avx2-fma";
        default:
            return "none";
    }
}

size_t siphon_cpu_moe_doorbell_bytes() { return sizeof(CpuMoeDoorbell); }

void* siphon_cpu_moe_create(void* doorbell_ptr, const CpuMoeLayerDesc* layers, uint32_t num_layers,
                            int requested_threads) {
    const int isa = resolve_cpu_moe_isa();
    if (isa == CPU_MOE_ISA_NONE || doorbell_ptr == nullptr || layers == nullptr ||
        num_layers == 0) {
        return nullptr;
    }
    init_luts();

    int avail_cpus[MAX_THREADS];
    int n_primary = 0;
    int n_avail = discover_cpus(avail_cpus, MAX_THREADS, &n_primary);
    int nthreads = requested_threads;
    if (nthreads <= 0) {
        const char* env_t = getenv("SIPHON_CPU_MOE_THREADS");
        if (env_t != nullptr && env_t[0] != '\0') {
            nthreads = atoi(env_t);
        }
    }
    if (nthreads <= 0) {
        // Leave 2 physical cores free for the CUDA driver, main thread, and OS interrupts so
        // spin barriers never stall on OS preemption (empirical sweet spot on 16c 9950X3D/5950X:
        // 14t saturates dual-channel DDR4/DDR5 with zero preemption jitter).
        int def_t = (n_primary > 4) ? (n_primary - 2) : n_primary;
        nthreads = (def_t < 14) ? def_t : 14;
    }
    if (nthreads > n_avail) nthreads = n_avail;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    if (nthreads < 1) nthreads = 1;

    void* mem = nullptr;
    if (posix_memalign(&mem, 64, sizeof(CpuMoePool)) != 0 || mem == nullptr) {
        return nullptr;
    }
    auto* pool = new (mem) CpuMoePool();
    pool->doorbell = static_cast<CpuMoeDoorbell*>(doorbell_ptr);
    pool->num_layers = num_layers;
    pool->num_threads = nthreads;
    pool->use_avx512 = (isa == CPU_MOE_ISA_AVX512_BF16);
    pool->layers = static_cast<CpuMoeLayerDesc*>(malloc(sizeof(CpuMoeLayerDesc) * num_layers));
    if (pool->layers == nullptr) {
        pool->~CpuMoePool();
        free(pool);
        return nullptr;
    }
    memcpy(pool->layers, layers, sizeof(CpuMoeLayerDesc) * num_layers);

    for (int t = 0; t < nthreads; ++t) {
        pool->cpus[t] = avail_cpus[t];
        pool->args[t] = WorkerArg{pool, t, avail_cpus[t]};
    }

    for (int t = 0; t < nthreads; ++t) {
        if (pthread_create(&pool->threads[t], nullptr, worker_main, &pool->args[t]) != 0) {
            pool->stop_flag.store(1, std::memory_order_release);
            pthread_mutex_lock(&pool->sleep_mtx);
            pthread_cond_broadcast(&pool->sleep_cv);
            pthread_mutex_unlock(&pool->sleep_mtx);
            for (int j = 0; j < t; ++j) {
                pthread_join(pool->threads[j], nullptr);
            }
            free(pool->layers);
            pool->~CpuMoePool();
            free(pool);
            return nullptr;
        }
    }
    return pool;
}

int siphon_cpu_moe_num_threads(const void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<const CpuMoePool*>(handle)->num_threads;
}

void siphon_cpu_moe_destroy(void* handle) {
    if (handle == nullptr) return;
    auto* pool = static_cast<CpuMoePool*>(handle);
    pthread_mutex_lock(&pool->sleep_mtx);
    pool->stop_flag.store(1, std::memory_order_release);
    pthread_cond_broadcast(&pool->sleep_cv);
    pthread_mutex_unlock(&pool->sleep_mtx);

    for (int t = 0; t < pool->num_threads; ++t) {
        pthread_join(pool->threads[t], nullptr);
    }
    pthread_cond_destroy(&pool->sleep_cv);
    pthread_mutex_destroy(&pool->sleep_mtx);
    free(pool->layers);
    pool->~CpuMoePool();
    free(pool);
}

}  // extern "C"
