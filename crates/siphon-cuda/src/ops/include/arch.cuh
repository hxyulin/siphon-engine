// The target the kernels are built for.
//
// - Blackwell (`sm_120a`, RTX 50-series and RTX PRO Blackwell) has PDL, TMA, portable
//   thread-block clusters (<= 8 CTAs), L2 bulk prefetches, and block-scaled MMA.
//   `SIPHON_CLUSTER16=1` (default on GB202: RTX 5090 and RTX PRO 6000, 16 SMs/GPC) also
//   enables non-portable 16-block clusters for the gate and router kernels; `SIPHON_CLUSTER16=0`
//   (RTX 5080, 5070 Ti, 5070, 5060 Ti, 10-12 SMs/GPC) carries those 16-block exchanges through
//   global-memory mailboxes (`cluster_sm89.cuh`) while keeping every other Blackwell feature
//   (PDL, TMA, portable <=8 clusters, block-scaled MMA) intact.
// - Ada (`sm_89`, RTX 40-series) lacks PDL, thread-block clusters, bulk prefetches into L2,
//   and block-scaled MMA, so `SIPHON_SM89=1` (and `SIPHON_CLUSTER16=0`) selects Ada
//   replacements.

#pragma once

#if !defined(SIPHON_SM89)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define SIPHON_SM89 1
#else
#define SIPHON_SM89 0
#endif
#endif

#if SIPHON_SM89
#undef SIPHON_CLUSTER16
#define SIPHON_CLUSTER16 0
#elif !defined(SIPHON_CLUSTER16)
#define SIPHON_CLUSTER16 1
#endif

#if SIPHON_SM89
#include <cstdint>

// Two E2M1 values (the low byte of `byte`, low nibble first) as F16x2 bits, exactly. Ada has
// no E2M1 converter, and CUDA's fallback goes through E2M3 in software. The F16 forms of
// the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 differ only in their high byte, so one
// byte permute looks up both high bytes, and the sign bits move to bits 15 and 31.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
}
#endif

// __cluster_dims__(x, 1, 1) for portable clusters (x <= 8) where clusters exist.
#if SIPHON_SM89
#define SIPHON_CLUSTER_DIMS(x)
#else
#define SIPHON_CLUSTER_DIMS(x) __cluster_dims__(x, 1, 1)
#endif

// __cluster_dims__(x, 1, 1) for non-portable 16-block clusters (GB202 only).
#if SIPHON_CLUSTER16
#define SIPHON_CLUSTER16_DIMS(x) __cluster_dims__(x, 1, 1)
#else
#define SIPHON_CLUSTER16_DIMS(x)
#endif
