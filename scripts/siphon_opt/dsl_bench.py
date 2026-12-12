#!/usr/bin/env python3
"""Live Tile-Schedule Kernel DSL CUDA (`sm_89`) Sweeper & NVRTC Parity Harness.

Pure-stdlib Python tool (invocable directly or via `python3 -m siphon_opt.dsl_bench`)
that generates, spill-audits (`ptxas`), parity-checks (`max_abs_err < 1e-3`), and
benchmarks 4 core Tile-Schedule DSL kernel patterns on NVIDIA Ada (`sm_89`, RTX 4090):

  1. NVFP4 (`E2M1 + E4M3/16`) Decode GEMV (`M=4096,K=4096` and `M=6144,K=2048`):
     baseline SIMT scalar decode vs Tile-Schedule DSL (`prmt.b32` `e2m1x2_to_f16x2_sm89`
     + `half2` `__hfma2` + `L2::evict_first` + `split_k` + `rows_per_warp` +
     `block_threads` sweep), cold-flushed with a >=96 MiB L2 flush buffer (<128 MiB VRAM).
  2. Fused Epilogue Sweep (`QuantGemv + AddResidual` vs unfused, and `SwiGluFused`
     `gate+up+silu*up` vs unfused 3-kernel baseline).
  3. BF16 Tiled Tensor Core GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
     + `cp.async` 2-stage SMEM pipeline, `M=16` verify-width and `M=64` batched decode,
     `N=4096, K=2048`).
  4. NVRTC (`libnvrtc.so`) live compilation check (`compute_89`) + `nvcc -cubin -arch=sm_89`
     zero-spill verification.

Also accepts `--kernel-file <path>` to compile, spill-audit, NVRTC-check, and
optionally execute any Rust-DSL-emitted `.cu` file on the target GPU host.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Empirical RTX 4090 DRAM ceiling (GB/s) for % bandwidth reporting.
RTX4090_EMPIRICAL_BW_GBS = 953.84
DEFAULT_MIN_FREE_MIB = 2048
DEFAULT_L2_FLUSH_MIB = 96
DEFAULT_MAX_VRAM_MIB = 128

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_FUNC_PROP = re.compile(r"Function properties for (\S+)")
_RE_STACK_SPILL = re.compile(
    r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads"
)
_RE_REGS = re.compile(r"Used (\d+) registers")
_RE_SMEM = re.compile(r"(\d+) bytes smem")


@dataclass(frozen=True)
class Nvfp4GemvSchedule:
    """Tile-Schedule DSL configuration for NVFP4 (`E2M1 + E4M3/16`) decode GEMV."""

    name: str
    mode: str  # "baseline_scalar" | "dsl_prmt_hfma2" | "dsl_subwarp16_u4x2"
    block_threads: int = 128
    rows_per_warp: int = 1
    split_k: int = 1
    evict_first: bool = True
    use_smem_x: bool = False
    unroll: int = 4
    lanes_per_row: int = 32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PtxasKernelInfo:
    name: str
    arch: str
    registers: int = 0
    smem_bytes: int = 0
    stack_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0

    @property
    def zero_spill(self) -> bool:
        return self.stack_bytes == 0 and self.spill_stores == 0 and self.spill_loads == 0


@dataclass
class PtxasReport:
    ok: bool
    arch: str
    kernels: list[PtxasKernelInfo] = field(default_factory=list)
    max_regs: int = 0
    max_smem: int = 0
    max_stack: int = 0
    total_spill_stores: int = 0
    total_spill_loads: int = 0
    zero_spill: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GpuHealth:
    free_mib: int
    util_pct: int
    ok: bool
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_ptxas_output(output: str, default_arch: str = "sm_89") -> PtxasReport:
    """Parse `nvcc --ptxas-options=-v` stderr into structured per-kernel spill/register info."""
    by_name: dict[str, PtxasKernelInfo] = {}
    order: list[str] = []
    cur: PtxasKernelInfo | None = None

    def get_rec(name: str, arch: str = default_arch) -> PtxasKernelInfo:
        if name not in by_name:
            by_name[name] = PtxasKernelInfo(name=name, arch=arch)
            order.append(name)
        return by_name[name]

    for line in output.splitlines():
        if m := _RE_ENTRY.search(line):
            cur = get_rec(m.group(1), m.group(2))
            cur.arch = m.group(2)
            continue
        if m := _RE_FUNC_PROP.search(line):
            cur = get_rec(m.group(1), default_arch)
            continue
        if cur is None:
            continue
        if m := _RE_STACK_SPILL.search(line):
            cur.stack_bytes = max(cur.stack_bytes, int(m.group(1)))
            cur.spill_stores = max(cur.spill_stores, int(m.group(2)))
            cur.spill_loads = max(cur.spill_loads, int(m.group(3)))
        if m := _RE_REGS.search(line):
            cur.registers = max(cur.registers, int(m.group(1)))
        if m := _RE_SMEM.search(line):
            cur.smem_bytes = max(cur.smem_bytes, int(m.group(1)))

    kernels = [by_name[k] for k in order]
    max_regs = max((k.registers for k in kernels), default=0)
    max_smem = max((k.smem_bytes for k in kernels), default=0)
    max_stack = max((k.stack_bytes for k in kernels), default=0)
    spill_s = sum(k.spill_stores for k in kernels)
    spill_l = sum(k.spill_loads for k in kernels)
    zero_spill = max_stack == 0 and spill_s == 0 and spill_l == 0
    err = (
        ""
        if zero_spill
        else f"spills detected: stack={max_stack}B, spill_stores={spill_s}B, spill_loads={spill_l}B"
    )
    return PtxasReport(
        ok=zero_spill,
        arch=default_arch,
        kernels=kernels,
        max_regs=max_regs,
        max_smem=max_smem,
        max_stack=max_stack,
        total_spill_stores=spill_s,
        total_spill_loads=spill_l,
        zero_spill=zero_spill,
        error=err,
    )


def parse_nvidia_smi_health(output: str, min_free_mib: int = DEFAULT_MIN_FREE_MIB) -> GpuHealth:
    """Parse `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader`."""
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if not lines:
        return GpuHealth(free_mib=0, util_pct=100, ok=False, raw=output.strip())
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 2:
        return GpuHealth(free_mib=0, util_pct=100, ok=False, raw=lines[0])
    m_free = re.search(r"(\d+)", parts[0])
    m_util = re.search(r"(\d+)", parts[1])
    free_mib = int(m_free.group(1)) if m_free else 0
    util_pct = int(m_util.group(1)) if m_util else 100
    return GpuHealth(
        free_mib=free_mib,
        util_pct=util_pct,
        ok=free_mib >= min_free_mib,
        raw=lines[0],
    )


def parse_bench_json_lines(output: str) -> list[dict[str, Any]]:
    """Extract all `DSL_BENCH_JSON={...}` (or `BENCH_JSON={...}`) payloads from stdout."""
    results: list[dict[str, Any]] = []
    for line in output.splitlines():
        m = re.search(r"(?:DSL_BENCH_JSON|BENCH_JSON)=(\{.*\})\s*$", line.strip())
        if m:
            results.append(json.loads(m.group(1)))
    return results


def default_nvfp4_schedules() -> list[Nvfp4GemvSchedule]:
    """Curated Tile-Schedule DSL sweep space for RTX 4090 `sm_89` NVFP4 decode GEMV."""
    return [
        Nvfp4GemvSchedule(
            name="baseline_simt_scalar",
            mode="baseline_scalar",
            block_threads=256,
            rows_per_warp=1,
            split_k=1,
            evict_first=False,
            use_smem_x=True,
            unroll=1,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r1_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=1,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r2_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=2,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t256_r1_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=256,
            rows_per_warp=1,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t256_r2_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=256,
            rows_per_warp=2,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r4_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=4,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=1,
        ),
        Nvfp4GemvSchedule(
            name="dsl_sw16_t128_ev1_u4x2",
            mode="dsl_subwarp16_u4x2",
            block_threads=128,
            rows_per_warp=2,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=2,
            lanes_per_row=16,
        ),
        Nvfp4GemvSchedule(
            name="dsl_sw16_t256_ev1_u4x2",
            mode="dsl_subwarp16_u4x2",
            block_threads=256,
            rows_per_warp=2,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=2,
            lanes_per_row=16,
        ),
        Nvfp4GemvSchedule(
            name="dsl_sw16_t256_noev_u4x2",
            mode="dsl_subwarp16_u4x2",
            block_threads=256,
            rows_per_warp=2,
            split_k=1,
            evict_first=False,
            use_smem_x=False,
            unroll=2,
            lanes_per_row=16,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t256_r2_sk1_ev1_smem",
            mode="dsl_prmt_hfma2",
            block_threads=256,
            rows_per_warp=2,
            split_k=1,
            evict_first=True,
            use_smem_x=True,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t64_r1_sk1_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=64,
            rows_per_warp=1,
            split_k=1,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r1_sk2_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=1,
            split_k=2,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r2_sk2_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=2,
            split_k=2,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r4_sk2_ev1_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=4,
            split_k=2,
            evict_first=True,
            use_smem_x=False,
            unroll=4,
        ),
        Nvfp4GemvSchedule(
            name="dsl_t128_r1_sk1_noev_ldg",
            mode="dsl_prmt_hfma2",
            block_threads=128,
            rows_per_warp=1,
            split_k=1,
            evict_first=False,
            use_smem_x=False,
            unroll=4,
        ),
    ]


# ---------------------------------------------------------------------------
# CUDA Kernel Generators (Self-contained, <128 MiB VRAM, sm_89 optimized)
# ---------------------------------------------------------------------------

_CUDA_COMMON_QUANT_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(_e));                                      \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// Exact Ada sm_89 2x E2M1 -> F16x2 byte-permute LUT (from Siphon arch.cuh).
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
}

// Exact Ada sm_89 2x E4M3 -> F16x2 hardware PTX conversion.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_sm89(uint16_t pair) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
    return h;
}

// Streaming 128-bit weight load with L2::evict_first cache eviction policy (Ada sm_89).
__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 ld_global_u4_evict_first(const uint4* ptr, uint64_t policy) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ uint4 ld_global_u4_plain(const uint4* ptr, uint64_t) {
    return __ldg(ptr);
}

__device__ __forceinline__ float decode_e2m1_scalar(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag) * 0.5f;
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

// Host exact E2M1 and FP8 E4M3 decoders for CPU f32 parity reference.
static inline float host_decode_e2m1(uint32_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline float host_decode_e4m3(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = std::ldexp(float(man), -9);  // subnormal: (man / 8) * 2^-6
    } else if (exp == 15u && man == 7u) {
        val = 0.0f;  // NaN never generated in test inputs
    } else {
        val = std::ldexp(1.0f + float(man) * 0.125f, int(exp) - 7);
    }
    return sign ? -val : val;
}

// Read-only cold L2 cache flush kernel (>=96 MiB on RTX 4090's 72 MiB L2).
// Read-only avoids leaving 72 MiB of dirty writebacks draining to GDDR6X during the timed kernel.
__global__ void l2_flush_kernel(const uint4* __restrict__ buf, size_t n_vec4, uint32_t salt, uint32_t* __restrict__ sink) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = salt;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) {
        *sink = acc;
    }
}

static double median_ms(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    if (n == 0) return 0.0;
    return (n & 1u) ? double(samples[n / 2]) : 0.5 * (double(samples[n / 2 - 1]) + double(samples[n / 2]));
}
"""


def generate_nvfp4_gemv_nvrtc_kernel(schedule: Nvfp4GemvSchedule, k_dim: int) -> str:
    """Emit a pure, header-free NVRTC-compatible `sm_89` NVFP4 GEMV DSL kernel."""
    if k_dim % 32 != 0:
        raise ValueError(f"k_dim ({k_dim}) must be divisible by 32")
    block_threads = schedule.block_threads
    warps_per_block = block_threads // 32
    rpw = schedule.rows_per_warp
    split_k = schedule.split_k
    evict = 1 if schedule.evict_first else 0
    use_smem = 1 if schedule.use_smem_x else 0
    unroll = schedule.unroll
    return f"""// Pure NVRTC-compatible Tile-Schedule DSL kernel (compute_89 / sm_89)
// Schedule: {schedule.name} | BLOCK_THREADS={block_threads} ROWS_PER_WARP={rpw} SPLIT_K={split_k} EVICT_FIRST={evict} USE_SMEM_X={use_smem}
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

static constexpr int kK = {k_dim};
static constexpr int kWarpsPerBlock = {warps_per_block};
static constexpr int kRowsPerWarp = {rpw};
static constexpr int kSplitK = {split_k};

__device__ __forceinline__ uint32_t dsl_e2m1x2_to_f16x2_sm89(uint32_t byte) {{
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
}}

__device__ __forceinline__ uint32_t dsl_e4m3x2_to_f16x2_sm89(uint16_t pair) {{
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
    return h;
}}

__device__ __forceinline__ uint32_t dsl_fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}}

__device__ __forceinline__ float dsl_f16x2_sum_to_f32(uint32_t h2) {{
    float lo, hi;
    uint16_t hlo = uint16_t(h2 & 0xFFFFu);
    uint16_t hhi = uint16_t(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(hlo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(hhi));
    return lo + hi;
}}

__device__ __forceinline__ float dsl_f16_to_f32(uint16_t h) {{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}}

__device__ __forceinline__ uint4 dsl_ld_w4(const uint4* ptr) {{
#if {evict}
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    return __ldg(ptr);
#endif
}}

extern "C" __global__ __launch_bounds__({block_threads})
void siphon_dsl_nvfp4_gemv_sm89(
    const uint4* __restrict__ weight_u4,
    const uint16_t* __restrict__ scales_u16,
    const uint32_t* __restrict__ x_h2,
    float* __restrict__ out,
    int M
) {{
#if {use_smem}
    __shared__ uint32_t sx[kK / 2];
    for (int i = threadIdx.x; i < kK / 2; i += {block_threads}) {{
        sx[i] = x_h2[i];
    }}
    __syncthreads();
    const uint32_t* x_src = sx;
#else
    const uint32_t* x_src = x_h2;
#endif

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp) * kRowsPerWarp;
    const int k_slice = blockIdx.y;

    constexpr int kTotalGroups32 = kK / 32;
    constexpr int kGroupsPerSlice = kTotalGroups32 / kSplitK;
    const int g_begin = k_slice * kGroupsPerSlice;
    const int g_end = g_begin + kGroupsPerSlice;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

#pragma unroll {unroll}
    for (int g = g_begin + lane; g < g_end; g += 32) {{
        const uint4 x0 = reinterpret_cast<const uint4*>(x_src)[g * 4 + 0];
        const uint4 x1 = reinterpret_cast<const uint4*>(x_src)[g * 4 + 1];
        const uint4 x2 = reinterpret_cast<const uint4*>(x_src)[g * 4 + 2];
        const uint4 x3 = reinterpret_cast<const uint4*>(x_src)[g * 4 + 3];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {{
            const int row = row0 + r;
            if (row < M) {{
                const unsigned long long idx = (unsigned long long)(row) * kTotalGroups32 + g;
                const uint4 w = dsl_ld_w4(weight_u4 + idx);
                const uint16_t sc = __ldg(scales_u16 + idx);
                const uint32_t sc_h2 = dsl_e4m3x2_to_f16x2_sm89(sc);

                uint32_t d0 = 0u;
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.x), x0.x, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.x >> 8), x0.y, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.x >> 16), x0.z, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.x >> 24), x0.w, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.y), x1.x, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.y >> 8), x1.y, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.y >> 16), x1.z, d0);
                d0 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.y >> 24), x1.w, d0);

                uint32_t d1 = 0u;
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.z), x2.x, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.z >> 8), x2.y, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.z >> 16), x2.z, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.z >> 24), x2.w, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.w), x3.x, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.w >> 8), x3.y, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.w >> 16), x3.z, d1);
                d1 = dsl_fma_f16x2(dsl_e2m1x2_to_f16x2_sm89(w.w >> 24), x3.w, d1);

                const float s0 = dsl_f16_to_f32(uint16_t(sc_h2 & 0xFFFFu));
                const float s1 = dsl_f16_to_f32(uint16_t(sc_h2 >> 16));
                acc[r] = __fmaf_rn(dsl_f16x2_sum_to_f32(d0), s0,
                                   __fmaf_rn(dsl_f16x2_sum_to_f32(d1), s1, acc[r]));
            }}
        }}
    }}

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {{
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }}
        if (lane == 0 && (row0 + r) < M) {{
            out[k_slice * M + (row0 + r)] = v;
        }}
    }}
}}
"""


def generate_nvfp4_gemv_bench_cu(
    m_dim: int,
    k_dim: int,
    schedules: list[Nvfp4GemvSchedule],
    *,
    l2_flush_mib: int = DEFAULT_L2_FLUSH_MIB,
    iters: int = 30,
    warmup: int = 5,
    peak_bw_gbs: float = RTX4090_EMPIRICAL_BW_GBS,
) -> str:
    """Generate a single standalone `.cu` benchmarking all NVFP4 GEMV schedules on `sm_89`."""
    if k_dim % 64 != 0:
        raise ValueError(f"k_dim ({k_dim}) must be divisible by 64")

    kernel_defs: list[str] = []
    launch_cases: list[str] = []

    for idx, sch in enumerate(schedules):
        fn_name = f"nvfp4_gemv_sched_{idx}"
        warps_per_blk = sch.block_threads // 32
        if sch.mode == "baseline_scalar":
            kernel_defs.append(f"""
extern "C" __global__ __launch_bounds__({sch.block_threads})
void {fn_name}(
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int M
) {{
    __shared__ float sx[{k_dim}];
    for (int i = threadIdx.x; i < {k_dim}; i += {sch.block_threads}) {{
        sx[i] = x_f32[i];
    }}
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * {warps_per_blk} + warp;
    if (row >= M) return;
    float acc = 0.0f;
    constexpr int kGroups = {k_dim} / 16;
    for (int g = lane; g < kGroups; g += 32) {{
        const size_t s_idx = size_t(row) * kGroups + g;
        const uint16_t pair = uint16_t(scales[s_idx]);
        const uint32_t sh_bits = e4m3x2_to_f16x2_sm89(pair);
        const __half2 sh = *reinterpret_cast<const __half2*>(&sh_bits);
        const float sc = __low2float(sh);
        float d = 0.0f;
        const uint8_t* wp = weight + size_t(row) * ({k_dim} / 2) + g * 8;
        const float* xp = sx + g * 16;
        for (int j = 0; j < 8; ++j) {{
            uint8_t b = wp[j];
            d = fmaf(decode_e2m1_scalar(b & 0xFu), xp[j * 2], d);
            d = fmaf(decode_e2m1_scalar(b >> 4), xp[j * 2 + 1], d);
        }}
        acc = fmaf(d, sc, acc);
    }}
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = acc;
}}
""")
            grid_x = (m_dim + warps_per_blk - 1) // warps_per_blk
            launch_cases.append(f"""
    {{
        const char* sname = "{sch.name}";
        auto run_once = [&]() {{
            {fn_name}<<<{grid_x}, {sch.block_threads}>>>(d_w, d_s, d_x_f32, d_y, M);
        }};
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 1), d_sink);
            run_once();
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int r = 0; r < M; r += ref_stride) {{
            double d = std::fabs(double(h_y[r]) - h_ref[r]);
            if (d > max_err) max_err = d;
        }}
        std::vector<float> times_ms({iters}, 0.0f);
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 100), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0[it]));
            run_once();
            CUDA_CHECK(cudaEventRecord(ev1[it]));
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int it = 0; it < {iters}; ++it) {{
            CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev0[it], ev1[it]));
        }}
        double med_us = median_ms(times_ms) * 1000.0;
        double gb_s = (double(total_bytes) / 1e9) / (med_us * 1e-6);
        double pct = 100.0 * gb_s / {peak_bw_gbs:.2f};
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"nvfp4_gemv\\",\\"M\\":%d,\\"K\\":%d,\\"schedule\\":\\"%s\\","
            "\\"mode\\":\\"{sch.mode}\\",\\"block_threads\\":{sch.block_threads},\\"rows_per_warp\\":{sch.rows_per_warp},"
            "\\"split_k\\":{sch.split_k},\\"evict_first\\":false,\\"use_smem_x\\":true,"
            "\\"us\\":%.3f,\\"gb_s\\":%.2f,\\"pct_ceiling\\":%.2f,\\"max_abs_err\\":%.6f,\\"parity_ok\\":%s,\\"vram_mib\\":%.2f}}\\n",
            M, K, sname, med_us, gb_s, pct, max_err, (max_err < 1e-3 ? "true" : "false"), vram_mib);
    }}
""")
        elif sch.mode == "dsl_subwarp16_u4x2":
            evict_fn = "ld_global_u4_evict_first" if sch.evict_first else "ld_global_u4_plain"
            kernel_defs.append(f"""
extern "C" __global__ __launch_bounds__({sch.block_threads})
void {fn_name}(
    const uint4* __restrict__ weight_u4,
    const uint32_t* __restrict__ scales_u32,
    const __half2* __restrict__ x_h2,
    float* __restrict__ out,
    int M
) {{
    const uint64_t evict_policy = make_evict_first_policy();
    const int subwarp = threadIdx.x >> 4;
    const int sublane = threadIdx.x & 15;
    const int row = blockIdx.x * ({sch.block_threads} >> 4) + subwarp;
    if (row >= M) return;

    constexpr int kPairs64 = {k_dim} / 64;
    const uint4* w_row = weight_u4 + size_t(row) * (kPairs64 * 2);
    const uint32_t* s_row = scales_u32 + size_t(row) * kPairs64;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h2);

    float acc = 0.0f;
#pragma unroll {sch.unroll}
    for (int p = sublane; p < kPairs64; p += 16) {{
        // Issue dual 128-bit weight loads + 32-bit 4-scale load together to maximize DRAM MLP.
        const uint4 wA = {evict_fn}(w_row + p * 2 + 0, evict_policy);
        const uint4 wB = {evict_fn}(w_row + p * 2 + 1, evict_policy);
        const uint32_t sc4 = __ldg(s_row + p);

        const uint32_t scA_bits = e4m3x2_to_f16x2_sm89(uint16_t(sc4 & 0xFFFFu));
        const uint32_t scB_bits = e4m3x2_to_f16x2_sm89(uint16_t(sc4 >> 16));
        const float2 scA = __half22float2(*reinterpret_cast<const __half2*>(&scA_bits));
        const float2 scB = __half22float2(*reinterpret_cast<const __half2*>(&scB_bits));

        auto eval_u4 = [&](uint4 w, int x_base, float2 sc) -> float {{
            const uint4 x0 = __ldg(x_u4 + x_base + 0);
            const uint4 x1 = __ldg(x_u4 + x_base + 1);
            const uint4 x2 = __ldg(x_u4 + x_base + 2);
            const uint4 x3 = __ldg(x_u4 + x_base + 3);
            const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
            const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
            const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
            const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

            __half2 d0 = __float2half2_rn(0.0f);
            uint32_t h;
            h = e2m1x2_to_f16x2_sm89(w.x);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[0], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[1], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[2], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[3], d0);
            h = e2m1x2_to_f16x2_sm89(w.y);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[0], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[1], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[2], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[3], d0);

            __half2 d1 = __float2half2_rn(0.0f);
            h = e2m1x2_to_f16x2_sm89(w.z);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[0], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[1], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[2], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[3], d1);
            h = e2m1x2_to_f16x2_sm89(w.w);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[0], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[1], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[2], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[3], d1);

            const float2 f0 = __half22float2(d0);
            const float2 f1 = __half22float2(d1);
            return fmaf(f0.x + f0.y, sc.x, (f1.x + f1.y) * sc.y);
        }};
        acc += eval_u4(wA, (p * 2 + 0) * 4, scA);
        acc += eval_u4(wB, (p * 2 + 1) * 4, scB);
    }}
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {{
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }}
    if (sublane == 0) out[row] = acc;
}}
""")
            rows_per_blk = sch.block_threads // 16
            grid_x = (m_dim + rows_per_blk - 1) // rows_per_blk
            launch_cases.append(f"""
    {{
        const char* sname = "{sch.name}";
        auto run_once = [&]() {{
            {fn_name}<<<{grid_x}, {sch.block_threads}>>>(
                reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint32_t*>(d_s), d_x_h2, d_y, M);
        }};
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 1), d_sink);
            run_once();
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int r = 0; r < M; r += ref_stride) {{
            double d = std::fabs(double(h_y[r]) - h_ref[r]);
            if (d > max_err) max_err = d;
        }}
        std::vector<float> times_ms({iters}, 0.0f);
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 100), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0[it]));
            run_once();
            CUDA_CHECK(cudaEventRecord(ev1[it]));
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int it = 0; it < {iters}; ++it) {{
            CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev0[it], ev1[it]));
        }}
        double med_us = median_ms(times_ms) * 1000.0;
        double gb_s = (double(total_bytes) / 1e9) / (med_us * 1e-6);
        double pct = 100.0 * gb_s / {peak_bw_gbs:.2f};
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"nvfp4_gemv\\",\\"M\\":%d,\\"K\\":%d,\\"schedule\\":\\"%s\\","
            "\\"mode\\":\\"{sch.mode}\\",\\"block_threads\\":{sch.block_threads},\\"rows_per_warp\\":{sch.rows_per_warp},"
            "\\"split_k\\":{sch.split_k},\\"evict_first\\":{'true' if sch.evict_first else 'false'},"
            "\\"use_smem_x\\":false,\\"lanes_per_row\\":16,"
            "\\"us\\":%.3f,\\"gb_s\\":%.2f,\\"pct_ceiling\\":%.2f,\\"max_abs_err\\":%.6f,\\"parity_ok\\":%s,\\"vram_mib\\":%.2f}}\\n",
            M, K, sname, med_us, gb_s, pct, max_err, (max_err < 1e-3 ? "true" : "false"), vram_mib);
    }}
""")
        else:
            evict_fn = "ld_global_u4_evict_first" if sch.evict_first else "ld_global_u4_plain"
            x_load_expr = (
                "reinterpret_cast<const uint4*>(x_src)[g * 4 + {j}]"
                if sch.use_smem_x
                else "__ldg(reinterpret_cast<const uint4*>(x_src) + g * 4 + {j})"
            )
            smem_block = (
                f"""    __shared__ __half2 sx[{k_dim} / 2];
    for (int i = threadIdx.x; i < {k_dim} / 2; i += {sch.block_threads}) {{
        sx[i] = x_h2[i];
    }}
    __syncthreads();
    const __half2* x_src = sx;"""
                if sch.use_smem_x
                else "    const __half2* x_src = x_h2;"
            )
            kernel_defs.append(f"""
extern "C" __global__ __launch_bounds__({sch.block_threads})
void {fn_name}(
    const uint4* __restrict__ weight_u4,
    const uint16_t* __restrict__ scales_u16,
    const __half2* __restrict__ x_h2,
    float* __restrict__ out,
    int M
) {{
{smem_block}
    const uint64_t evict_policy = make_evict_first_policy();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * {warps_per_blk} + warp) * {sch.rows_per_warp};
    const int k_slice = blockIdx.y;

    constexpr int kGroups32 = {k_dim} / 32;
    constexpr int kSliceGroups = kGroups32 / {sch.split_k};
    const int g0 = k_slice * kSliceGroups;
    const int g1 = g0 + kSliceGroups;

    float acc[{sch.rows_per_warp}];
    uint4 w_reg[{sch.rows_per_warp}];
    uint16_t sc_reg[{sch.rows_per_warp}];
#pragma unroll
    for (int r = 0; r < {sch.rows_per_warp}; ++r) acc[r] = 0.0f;

#pragma unroll {sch.unroll}
    for (int g = g0 + lane; g < g1; g += 32) {{
        const uint4 x0 = {x_load_expr.format(j=0)};
        const uint4 x1 = {x_load_expr.format(j=1)};
        const uint4 x2 = {x_load_expr.format(j=2)};
        const uint4 x3 = {x_load_expr.format(j=3)};

        const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
        const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
        const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

#pragma unroll
        for (int r = 0; r < {sch.rows_per_warp}; ++r) {{
            const int row = row0 + r;
            const size_t idx = size_t(row) * kGroups32 + g;
            w_reg[r] = (row < M) ? {evict_fn}(weight_u4 + idx, evict_policy) : make_uint4(0, 0, 0, 0);
            sc_reg[r] = (row < M) ? __ldg(scales_u16 + idx) : uint16_t(0);
        }}
#pragma unroll
        for (int r = 0; r < {sch.rows_per_warp}; ++r) {{
            if (row0 + r < M) {{
                const uint4 w = w_reg[r];
                const uint32_t sc_h2_bits = e4m3x2_to_f16x2_sm89(sc_reg[r]);
                const float2 sc_f2 = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2_bits));

                __half2 d0 = __float2half2_rn(0.0f);
                uint32_t h;
                h = e2m1x2_to_f16x2_sm89(w.x);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[0], d0);
                h = e2m1x2_to_f16x2_sm89(w.x >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[1], d0);
                h = e2m1x2_to_f16x2_sm89(w.x >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[2], d0);
                h = e2m1x2_to_f16x2_sm89(w.x >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[3], d0);
                h = e2m1x2_to_f16x2_sm89(w.y);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[0], d0);
                h = e2m1x2_to_f16x2_sm89(w.y >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[1], d0);
                h = e2m1x2_to_f16x2_sm89(w.y >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[2], d0);
                h = e2m1x2_to_f16x2_sm89(w.y >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[3], d0);

                __half2 d1 = __float2half2_rn(0.0f);
                h = e2m1x2_to_f16x2_sm89(w.z);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[0], d1);
                h = e2m1x2_to_f16x2_sm89(w.z >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[1], d1);
                h = e2m1x2_to_f16x2_sm89(w.z >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[2], d1);
                h = e2m1x2_to_f16x2_sm89(w.z >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[3], d1);
                h = e2m1x2_to_f16x2_sm89(w.w);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[0], d1);
                h = e2m1x2_to_f16x2_sm89(w.w >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[1], d1);
                h = e2m1x2_to_f16x2_sm89(w.w >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[2], d1);
                h = e2m1x2_to_f16x2_sm89(w.w >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[3], d1);

                const float2 f0 = __half22float2(d0);
                const float2 f1 = __half22float2(d1);
                acc[r] = fmaf(f0.x + f0.y, sc_f2.x, fmaf(f1.x + f1.y, sc_f2.y, acc[r]));
            }}
        }}
    }}

#pragma unroll
    for (int r = 0; r < {sch.rows_per_warp}; ++r) {{
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }}
        if (lane == 0 && (row0 + r) < M) {{
            out[k_slice * M + (row0 + r)] = v;
        }}
    }}
}}
""")
            rows_per_blk = warps_per_blk * sch.rows_per_warp
            grid_x = (m_dim + rows_per_blk - 1) // rows_per_blk
            if sch.split_k == 1:
                run_body = f"""{fn_name}<<<dim3({grid_x}, 1, 1), {sch.block_threads}>>>(
                reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x_h2, d_y, M);"""
            else:
                run_body = f"""{fn_name}<<<dim3({grid_x}, {sch.split_k}, 1), {sch.block_threads}>>>(
                reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x_h2, d_partials, M);
            reduce_split_k<<<(M + 255) / 256, 256>>>(d_partials, d_y, M, {sch.split_k});"""

            launch_cases.append(f"""
    {{
        const char* sname = "{sch.name}";
        auto run_once = [&]() {{
            {run_body}
        }};
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 1), d_sink);
            run_once();
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int r = 0; r < M; r += ref_stride) {{
            double d = std::fabs(double(h_y[r]) - h_ref[r]);
            if (d > max_err) max_err = d;
        }}
        std::vector<float> times_ms({iters}, 0.0f);
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 100), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0[it]));
            run_once();
            CUDA_CHECK(cudaEventRecord(ev1[it]));
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int it = 0; it < {iters}; ++it) {{
            CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev0[it], ev1[it]));
        }}
        double med_us = median_ms(times_ms) * 1000.0;
        double gb_s = (double(total_bytes) / 1e9) / (med_us * 1e-6);
        double pct = 100.0 * gb_s / {peak_bw_gbs:.2f};
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"nvfp4_gemv\\",\\"M\\":%d,\\"K\\":%d,\\"schedule\\":\\"%s\\","
            "\\"mode\\":\\"{sch.mode}\\",\\"block_threads\\":{sch.block_threads},\\"rows_per_warp\\":{sch.rows_per_warp},"
            "\\"split_k\\":{sch.split_k},\\"evict_first\\":{'true' if sch.evict_first else 'false'},"
            "\\"use_smem_x\\":{'true' if sch.use_smem_x else 'false'},"
            "\\"us\\":%.3f,\\"gb_s\\":%.2f,\\"pct_ceiling\\":%.2f,\\"max_abs_err\\":%.6f,\\"parity_ok\\":%s,\\"vram_mib\\":%.2f}}\\n",
            M, K, sname, med_us, gb_s, pct, max_err, (max_err < 1e-3 ? "true" : "false"), vram_mib);
    }}
""")

    max_split_k = max((s.split_k for s in schedules), default=1)
    return (
        _CUDA_COMMON_QUANT_HELPERS
        + """
__global__ void reduce_split_k(const float* __restrict__ partials, float* __restrict__ out, int M, int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) s += partials[k * M + row];
    out[row] = s;
}
"""
        + "\n".join(kernel_defs)
        + f"""
int main() {{
    const int M = {m_dim};
    const int K = {k_dim};
    const size_t w_bytes = size_t(M) * (K / 2);
    const size_t s_bytes = size_t(M) * (K / 16);
    const size_t flush_bytes = (w_bytes + s_bytes >= 48ull * 1024ull * 1024ull)
                               ? (72ull * 1024ull * 1024ull)
                               : (size_t({l2_flush_mib}) * 1024ull * 1024ull);
    const size_t flush_vec4 = flush_bytes / sizeof(uint4);
    const size_t partials_bytes = size_t({max_split_k}) * M * sizeof(float);
    const size_t total_vram = w_bytes + s_bytes + K * sizeof(__half) + K * sizeof(float)
                              + M * sizeof(float) + partials_bytes + flush_bytes;
    const double vram_mib = double(total_vram) / (1024.0 * 1024.0);
    if (vram_mib >= {DEFAULT_MAX_VRAM_MIB}.0) {{
        std::fprintf(stderr, "Refusing to exceed {DEFAULT_MAX_VRAM_MIB} MiB VRAM cap (need %.2f MiB)\\n", vram_mib);
        return 3;
    }}

    std::vector<uint8_t> h_w(w_bytes), h_s(s_bytes);
    std::vector<float> h_x_f32(K), h_y(M, 0.0f);
    std::vector<__half> h_x_f16(K);

    // Deterministic well-conditioned E2M1 weights, E4M3 scales in [0.0625, 0.5], and exact-f16 activations.
    static constexpr uint8_t kSafeScales[16] = {{
        0x18, 0x1A, 0x1C, 0x1E, 0x20, 0x22, 0x24, 0x26,
        0x28, 0x2A, 0x2C, 0x2E, 0x30, 0x32, 0x34, 0x36
    }};
    for (size_t i = 0; i < w_bytes; ++i) {{
        uint32_t h = uint32_t(i * 2654435761u) ^ uint32_t(i >> 3);
        h_w[i] = uint8_t(h & 0xFFu);
    }}
    for (size_t i = 0; i < s_bytes; ++i) {{
        h_s[i] = kSafeScales[(i * 1103515245u + 12345u) & 15u];
    }}
    for (int i = 0; i < K; ++i) {{
        // Exact FP16 values with RMS ~ 1/sqrt(K), matching RMSNorm'd hidden states.
        int q = ((i * 17 + 5) % 15) - 7;
        float v = float(q) * 0.0078125f;
        h_x_f16[i] = __float2half(v);
        h_x_f32[i] = __half2float(h_x_f16[i]);
    }}

    // CPU f64/f32 reference (all rows up to 4096, plus strided sampling across full M for large M).
    std::vector<double> h_ref(M, 0.0);
    const int ref_stride = (M > 4096) ? 16 : 1;
    for (int r = 0; r < M; r += ref_stride) {{
        double acc = 0.0;
        for (int g = 0; g < K / 16; ++g) {{
            double sc = double(host_decode_e4m3(h_s[size_t(r) * (K / 16) + g]));
            double d = 0.0;
            const uint8_t* wp = h_w.data() + size_t(r) * (K / 2) + g * 8;
            for (int j = 0; j < 8; ++j) {{
                uint8_t b = wp[j];
                d += double(host_decode_e2m1(b & 0xFu)) * double(h_x_f32[g * 16 + j * 2]);
                d += double(host_decode_e2m1(b >> 4)) * double(h_x_f32[g * 16 + j * 2 + 1]);
            }}
            acc += d * sc;
        }}
        h_ref[r] = acc;
    }}

    uint8_t *d_w = nullptr, *d_s = nullptr;
    __half2 *d_x_h2 = nullptr;
    float *d_x_f32 = nullptr, *d_y = nullptr, *d_partials = nullptr;
    uint4 *d_flush = nullptr;
    uint32_t *d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, w_bytes));
    CUDA_CHECK(cudaMalloc(&d_s, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_h2, K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_f32, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partials, partials_bytes));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), s_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_h2, h_x_f16.data(), K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_f32, h_x_f32.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_flush, 0x5A, flush_bytes));
    CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));

    const int flush_blocks = 512;
    const size_t total_bytes = w_bytes + s_bytes + K * sizeof(__half) + M * sizeof(float);
    std::vector<cudaEvent_t> ev0({iters}), ev1({iters});
    for (int it = 0; it < {iters}; ++it) {{
        CUDA_CHECK(cudaEventCreate(&ev0[it]));
        CUDA_CHECK(cudaEventCreate(&ev1[it]));
    }}
"""
        + "\n".join(launch_cases)
        + f"""
    for (int it = 0; it < {iters}; ++it) {{
        CUDA_CHECK(cudaEventDestroy(ev0[it]));
        CUDA_CHECK(cudaEventDestroy(ev1[it]));
    }}
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_partials));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_x_f32));
    CUDA_CHECK(cudaFree(d_x_h2));
    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_w));
    return 0;
}}
"""
    )


def generate_fused_epilogue_bench_cu(
    *,
    res_m: int = 4096,
    res_k: int = 4096,
    swiglu_m: int = 4096,
    swiglu_k: int = 2048,
    l2_flush_mib: int = DEFAULT_L2_FLUSH_MIB,
    iters: int = 30,
    warmup: int = 5,
    peak_bw_gbs: float = RTX4090_EMPIRICAL_BW_GBS,
) -> str:
    """Generate standalone `.cu` comparing unfused vs fused epilogues on RTX 4090 `sm_89`:
    1. `QuantGemv + AddResidual` vs unfused (`nvfp4_gemv` + `add_residual`).
    2. `SwiGluFused` (`silu(gate) * up` fused single-pass) vs unfused (3 kernels).
    """
    return (
        _CUDA_COMMON_QUANT_HELPERS
        + f"""
template <int kK>
__device__ __forceinline__ float nvfp4_row_dot_warp(
    const uint4* __restrict__ weight_u4,
    const uint16_t* __restrict__ scales_u16,
    const __half2* __restrict__ x_h2,
    int row,
    int lane
) {{
    constexpr int kGroups32 = kK / 32;
    const uint64_t evict_policy = make_evict_first_policy();
    float acc = 0.0f;
#pragma unroll 4
    for (int g = lane; g < kGroups32; g += 32) {{
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 0);
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 1);
        const uint4 x2 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 2);
        const uint4 x3 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 3);
        const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
        const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
        const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

        const size_t idx = size_t(row) * kGroups32 + g;
        const uint4 w = ld_global_u4_evict_first(weight_u4 + idx, evict_policy);
        const uint32_t sc_bits = e4m3x2_to_f16x2_sm89(__ldg(scales_u16 + idx));
        const float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&sc_bits));

        __half2 d0 = __float2half2_rn(0.0f);
        uint32_t h;
        h = e2m1x2_to_f16x2_sm89(w.x);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[0], d0);
        h = e2m1x2_to_f16x2_sm89(w.x >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[1], d0);
        h = e2m1x2_to_f16x2_sm89(w.x >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[2], d0);
        h = e2m1x2_to_f16x2_sm89(w.x >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[3], d0);
        h = e2m1x2_to_f16x2_sm89(w.y);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[0], d0);
        h = e2m1x2_to_f16x2_sm89(w.y >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[1], d0);
        h = e2m1x2_to_f16x2_sm89(w.y >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[2], d0);
        h = e2m1x2_to_f16x2_sm89(w.y >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[3], d0);

        __half2 d1 = __float2half2_rn(0.0f);
        h = e2m1x2_to_f16x2_sm89(w.z);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[0], d1);
        h = e2m1x2_to_f16x2_sm89(w.z >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[1], d1);
        h = e2m1x2_to_f16x2_sm89(w.z >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[2], d1);
        h = e2m1x2_to_f16x2_sm89(w.z >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[3], d1);
        h = e2m1x2_to_f16x2_sm89(w.w);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[0], d1);
        h = e2m1x2_to_f16x2_sm89(w.w >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[1], d1);
        h = e2m1x2_to_f16x2_sm89(w.w >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[2], d1);
        h = e2m1x2_to_f16x2_sm89(w.w >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[3], d1);

        const float2 f0 = __half22float2(d0);
        const float2 f1 = __half22float2(d1);
        acc = fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc));
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return acc;
}}

extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_plain_k{res_k}(
    const uint4* __restrict__ w, const uint16_t* __restrict__ s,
    const __half2* __restrict__ x, float* __restrict__ out, int M
) {{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    float v = nvfp4_row_dot_warp<{res_k}>(w, s, x, row, lane);
    if (lane == 0) out[row] = v;
}}

extern "C" __global__ __launch_bounds__(256)
void add_residual_f32(const float* __restrict__ a, const float* __restrict__ res, float* __restrict__ out, int M) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) out[i] = a[i] + res[i];
}}

extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_add_residual_fused(
    const uint4* __restrict__ w, const uint16_t* __restrict__ s,
    const __half2* __restrict__ x, const float* __restrict__ res,
    float* __restrict__ out, int M
) {{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    float v = nvfp4_row_dot_warp<{res_k}>(w, s, x, row, lane);
    if (lane == 0) out[row] = v + res[row];
}}

extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_plain_k{swiglu_k}(
    const uint4* __restrict__ w, const uint16_t* __restrict__ s,
    const __half2* __restrict__ x, float* __restrict__ out, int M
) {{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    float v = nvfp4_row_dot_warp<{swiglu_k}>(w, s, x, row, lane);
    if (lane == 0) out[row] = v;
}}

extern "C" __global__ __launch_bounds__(256)
void silu_mul_f32(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int M) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {{
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }}
}}

extern "C" __global__ __launch_bounds__(128)
void nvfp4_swiglu_fused(
    const uint4* __restrict__ w_gate, const uint16_t* __restrict__ s_gate,
    const uint4* __restrict__ w_up, const uint16_t* __restrict__ s_up,
    const __half2* __restrict__ x_h2,
    float* __restrict__ out, int M
) {{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    constexpr int kGroups32 = {swiglu_k} / 32;
    const uint64_t evict_policy = make_evict_first_policy();
    float acc_g = 0.0f;
    float acc_u = 0.0f;
#pragma unroll 4
    for (int g = lane; g < kGroups32; g += 32) {{
        // Single load of x shared across BOTH gate and up projections!
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 0);
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 1);
        const uint4 x2 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 2);
        const uint4 x3 = __ldg(reinterpret_cast<const uint4*>(x_h2) + g * 4 + 3);
        const __half2* hx0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* hx1 = reinterpret_cast<const __half2*>(&x1);
        const __half2* hx2 = reinterpret_cast<const __half2*>(&x2);
        const __half2* hx3 = reinterpret_cast<const __half2*>(&x3);

        const size_t idx = size_t(row) * kGroups32 + g;
        const uint4 wg = ld_global_u4_evict_first(w_gate + idx, evict_policy);
        const uint4 wu = ld_global_u4_evict_first(w_up + idx, evict_policy);
        const uint32_t scg_b = e4m3x2_to_f16x2_sm89(__ldg(s_gate + idx));
        const uint32_t scu_b = e4m3x2_to_f16x2_sm89(__ldg(s_up + idx));
        const float2 scg = __half22float2(*reinterpret_cast<const __half2*>(&scg_b));
        const float2 scu = __half22float2(*reinterpret_cast<const __half2*>(&scu_b));

        auto dot16 = [](uint4 w, const __half2* hx0, const __half2* hx1,
                        const __half2* hx2, const __half2* hx3, float2 sc, float acc) -> float {{
            __half2 d0 = __float2half2_rn(0.0f);
            uint32_t h;
            h = e2m1x2_to_f16x2_sm89(w.x);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[0], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[1], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[2], d0);
            h = e2m1x2_to_f16x2_sm89(w.x >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx0[3], d0);
            h = e2m1x2_to_f16x2_sm89(w.y);       d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[0], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 8);  d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[1], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 16); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[2], d0);
            h = e2m1x2_to_f16x2_sm89(w.y >> 24); d0 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx1[3], d0);

            __half2 d1 = __float2half2_rn(0.0f);
            h = e2m1x2_to_f16x2_sm89(w.z);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[0], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[1], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[2], d1);
            h = e2m1x2_to_f16x2_sm89(w.z >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx2[3], d1);
            h = e2m1x2_to_f16x2_sm89(w.w);       d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[0], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 8);  d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[1], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 16); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[2], d1);
            h = e2m1x2_to_f16x2_sm89(w.w >> 24); d1 = __hfma2(*reinterpret_cast<const __half2*>(&h), hx3[3], d1);

            const float2 f0 = __half22float2(d0);
            const float2 f1 = __half22float2(d1);
            return fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc));
        }};
        acc_g = dot16(wg, hx0, hx1, hx2, hx3, scg, acc_g);
        acc_u = dot16(wu, hx0, hx1, hx2, hx3, scu, acc_u);
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }}
    if (lane == 0) {{
        out[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }}
}}

int main() {{
    const size_t flush_bytes = size_t({l2_flush_mib}) * 1024ull * 1024ull;
    const size_t flush_vec4 = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x3C, flush_bytes));
    CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));
    const int flush_blocks = 512;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    static constexpr uint8_t kSafeScales[16] = {{
        0x18, 0x1A, 0x1C, 0x1E, 0x20, 0x22, 0x24, 0x26,
        0x28, 0x2A, 0x2C, 0x2E, 0x30, 0x32, 0x34, 0x36
    }};

    // ---- 1. QuantGemv + AddResidual ----
    {{
        const int M = {res_m}, K = {res_k};
        const size_t w_bytes = size_t(M) * (K / 2);
        const size_t s_bytes = size_t(M) * (K / 16);
        std::vector<uint8_t> h_w(w_bytes), h_s(s_bytes);
        std::vector<__half> h_x16(K);
        std::vector<float> h_x(K), h_res(M), h_u(M), h_f(M);
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = uint8_t((i * 2654435761u) >> 16);
        for (size_t i = 0; i < s_bytes; ++i) h_s[i] = kSafeScales[(i * 1103515245u) & 15u];
        for (int i = 0; i < K; ++i) {{
            float v = float(((i * 13 + 7) % 15) - 7) * 0.0078125f;
            h_x16[i] = __float2half(v);
            h_x[i] = __half2float(h_x16[i]);
        }}
        for (int r = 0; r < M; ++r) h_res[r] = float((r % 31) - 15) * 0.015625f;

        std::vector<double> h_ref(M, 0.0);
        for (int r = 0; r < M; ++r) {{
            double acc = 0.0;
            for (int g = 0; g < K / 16; ++g) {{
                double sc = double(host_decode_e4m3(h_s[size_t(r) * (K / 16) + g]));
                double d = 0.0;
                const uint8_t* wp = h_w.data() + size_t(r) * (K / 2) + g * 8;
                for (int j = 0; j < 8; ++j) {{
                    uint8_t b = wp[j];
                    d += double(host_decode_e2m1(b & 0xFu)) * double(h_x[g * 16 + j * 2]);
                    d += double(host_decode_e2m1(b >> 4)) * double(h_x[g * 16 + j * 2 + 1]);
                }}
                acc += d * sc;
            }}
            h_ref[r] = acc + double(h_res[r]);
        }}

        uint8_t *d_w, *d_s;
        __half2 *d_x;
        float *d_res, *d_tmp, *d_out;
        CUDA_CHECK(cudaMalloc(&d_w, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_s, s_bytes));
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_res, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tmp, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), s_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x16.data(), K * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), M * sizeof(float), cudaMemcpyHostToDevice));

        const int grid = (M + 3) / 4;
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 1), d_sink);
            nvfp4_gemv_plain_k{res_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x, d_tmp, M);
            add_residual_f32<<<(M + 255) / 256, 256>>>(d_tmp, d_res, d_out, M);
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_u.data(), d_out, M * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> t_unfused({iters}), t_fused({iters});
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 10), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0));
            nvfp4_gemv_plain_k{res_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x, d_tmp, M);
            add_residual_f32<<<(M + 255) / 256, 256>>>(d_tmp, d_res, d_out, M);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&t_unfused[it], ev0, ev1));
        }}

        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 200), d_sink);
            nvfp4_gemv_add_residual_fused<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x, d_res, d_out, M);
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_f.data(), d_out, M * sizeof(float), cudaMemcpyDeviceToHost));

        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 300), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0));
            nvfp4_gemv_add_residual_fused<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_w), reinterpret_cast<const uint16_t*>(d_s), d_x, d_res, d_out, M);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&t_fused[it], ev0, ev1));
        }}

        double err_u = 0.0, err_f = 0.0;
        for (int r = 0; r < M; ++r) {{
            err_u = std::max(err_u, std::fabs(double(h_u[r]) - h_ref[r]));
            err_f = std::max(err_f, std::fabs(double(h_f[r]) - h_ref[r]));
        }}
        double us_u = median_ms(t_unfused) * 1000.0;
        double us_f = median_ms(t_fused) * 1000.0;
        const size_t min_bytes = w_bytes + s_bytes + K * sizeof(__half) + 2 * M * sizeof(float);
        const size_t saved_bytes = 2 * M * sizeof(float);
        double gb_u = (double(min_bytes) / 1e9) / (us_u * 1e-6);
        double gb_f = (double(min_bytes) / 1e9) / (us_f * 1e-6);
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"fused_epilogue\\",\\"op\\":\\"quant_gemv_add_residual\\","
            "\\"M\\":%d,\\"K\\":%d,\\"unfused_us\\":%.3f,\\"fused_us\\":%.3f,\\"speedup\\":%.3f,"
            "\\"unfused_eff_gb_s\\":%.2f,\\"fused_eff_gb_s\\":%.2f,\\"fused_pct_ceiling\\":%.2f,"
            "\\"dram_bytes_saved\\":%zu,\\"unfused_max_abs_err\\":%.6f,\\"fused_max_abs_err\\":%.6f,"
            "\\"parity_ok\\":%s}}\\n",
            M, K, us_u, us_f, us_u / us_f, gb_u, gb_f, 100.0 * gb_f / {peak_bw_gbs:.2f},
            saved_bytes, err_u, err_f, (err_u < 1e-3 && err_f < 1e-3 ? "true" : "false"));

        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_s)); CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_out));
    }}

    // ---- 2. SwiGluFused (gate + up + silu*up) ----
    {{
        const int M = {swiglu_m}, K = {swiglu_k};
        const size_t w_bytes = size_t(M) * (K / 2);
        const size_t s_bytes = size_t(M) * (K / 16);
        std::vector<uint8_t> h_wg(w_bytes), h_sg(s_bytes), h_wu(w_bytes), h_su(s_bytes);
        std::vector<__half> h_x16(K);
        std::vector<float> h_x(K), h_u(M), h_f(M);
        for (size_t i = 0; i < w_bytes; ++i) {{
            h_wg[i] = uint8_t((i * 2654435761u + 17u) >> 16);
            h_wu[i] = uint8_t((i * 2246822519u + 31u) >> 16);
        }}
        for (size_t i = 0; i < s_bytes; ++i) {{
            h_sg[i] = kSafeScales[(i * 1103515245u + 3u) & 15u];
            h_su[i] = kSafeScales[(i * 1664525u + 7u) & 15u];
        }}
        for (int i = 0; i < K; ++i) {{
            float v = float(((i * 19 + 3) % 15) - 7) * 0.0078125f;
            h_x16[i] = __float2half(v);
            h_x[i] = __half2float(h_x16[i]);
        }}

        std::vector<double> h_ref(M, 0.0);
        for (int r = 0; r < M; ++r) {{
            double ag = 0.0, au = 0.0;
            for (int g = 0; g < K / 16; ++g) {{
                double scg = double(host_decode_e4m3(h_sg[size_t(r) * (K / 16) + g]));
                double scu = double(host_decode_e4m3(h_su[size_t(r) * (K / 16) + g]));
                double dg = 0.0, du = 0.0;
                const uint8_t* wpg = h_wg.data() + size_t(r) * (K / 2) + g * 8;
                const uint8_t* wpu = h_wu.data() + size_t(r) * (K / 2) + g * 8;
                for (int j = 0; j < 8; ++j) {{
                    uint8_t bg = wpg[j], bu = wpu[j];
                    double x0 = double(h_x[g * 16 + j * 2]);
                    double x1 = double(h_x[g * 16 + j * 2 + 1]);
                    dg += double(host_decode_e2m1(bg & 0xFu)) * x0 + double(host_decode_e2m1(bg >> 4)) * x1;
                    du += double(host_decode_e2m1(bu & 0xFu)) * x0 + double(host_decode_e2m1(bu >> 4)) * x1;
                }}
                ag += dg * scg;
                au += du * scu;
            }}
            h_ref[r] = (ag / (1.0 + std::exp(-ag))) * au;
        }}

        uint8_t *d_wg, *d_sg, *d_wu, *d_su;
        __half2 *d_x;
        float *d_g_out, *d_u_out, *d_out;
        CUDA_CHECK(cudaMalloc(&d_wg, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_sg, s_bytes));
        CUDA_CHECK(cudaMalloc(&d_wu, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_su, s_bytes));
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_g_out, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u_out, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), s_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), s_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x16.data(), K * sizeof(__half), cudaMemcpyHostToDevice));

        const int grid = (M + 3) / 4;
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 500), d_sink);
            nvfp4_gemv_plain_k{swiglu_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_wg), reinterpret_cast<const uint16_t*>(d_sg), d_x, d_g_out, M);
            nvfp4_gemv_plain_k{swiglu_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_wu), reinterpret_cast<const uint16_t*>(d_su), d_x, d_u_out, M);
            silu_mul_f32<<<(M + 255) / 256, 256>>>(d_g_out, d_u_out, d_out, M);
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_u.data(), d_out, M * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> t_unfused({iters}), t_fused({iters});
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 600), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0));
            nvfp4_gemv_plain_k{swiglu_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_wg), reinterpret_cast<const uint16_t*>(d_sg), d_x, d_g_out, M);
            nvfp4_gemv_plain_k{swiglu_k}<<<grid, 128>>>(reinterpret_cast<const uint4*>(d_wu), reinterpret_cast<const uint16_t*>(d_su), d_x, d_u_out, M);
            silu_mul_f32<<<(M + 255) / 256, 256>>>(d_g_out, d_u_out, d_out, M);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&t_unfused[it], ev0, ev1));
        }}

        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 700), d_sink);
            nvfp4_swiglu_fused<<<grid, 128>>>(
                reinterpret_cast<const uint4*>(d_wg), reinterpret_cast<const uint16_t*>(d_sg),
                reinterpret_cast<const uint4*>(d_wu), reinterpret_cast<const uint16_t*>(d_su),
                d_x, d_out, M);
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_f.data(), d_out, M * sizeof(float), cudaMemcpyDeviceToHost));

        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 800), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0));
            nvfp4_swiglu_fused<<<grid, 128>>>(
                reinterpret_cast<const uint4*>(d_wg), reinterpret_cast<const uint16_t*>(d_sg),
                reinterpret_cast<const uint4*>(d_wu), reinterpret_cast<const uint16_t*>(d_su),
                d_x, d_out, M);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&t_fused[it], ev0, ev1));
        }}

        double err_u = 0.0, err_f = 0.0;
        for (int r = 0; r < M; ++r) {{
            err_u = std::max(err_u, std::fabs(double(h_u[r]) - h_ref[r]));
            err_f = std::max(err_f, std::fabs(double(h_f[r]) - h_ref[r]));
        }}
        double us_u = median_ms(t_unfused) * 1000.0;
        double us_f = median_ms(t_fused) * 1000.0;
        const size_t min_bytes = 2 * (w_bytes + s_bytes) + K * sizeof(__half) + M * sizeof(float);
        const size_t saved_bytes = 4 * M * sizeof(float) + K * sizeof(__half);
        double gb_u = (double(min_bytes) / 1e9) / (us_u * 1e-6);
        double gb_f = (double(min_bytes) / 1e9) / (us_f * 1e-6);
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"fused_epilogue\\",\\"op\\":\\"swiglu_fused\\","
            "\\"M\\":%d,\\"K\\":%d,\\"unfused_us\\":%.3f,\\"fused_us\\":%.3f,\\"speedup\\":%.3f,"
            "\\"unfused_eff_gb_s\\":%.2f,\\"fused_eff_gb_s\\":%.2f,\\"fused_pct_ceiling\\":%.2f,"
            "\\"dram_bytes_saved\\":%zu,\\"unfused_max_abs_err\\":%.6f,\\"fused_max_abs_err\\":%.6f,"
            "\\"parity_ok\\":%s}}\\n",
            M, K, us_u, us_f, us_u / us_f, gb_u, gb_f, 100.0 * gb_f / {peak_bw_gbs:.2f},
            saved_bytes, err_u, err_f, (err_u < 1e-3 && err_f < 1e-3 ? "true" : "false"));

        CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_sg));
        CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_su));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_g_out));
        CUDA_CHECK(cudaFree(d_u_out)); CUDA_CHECK(cudaFree(d_out));
    }}

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_flush));
    return 0;
}}
"""
    )


def generate_bf16_mma_bench_cu(
    *,
    n_dim: int = 4096,
    k_dim: int = 2048,
    l2_flush_mib: int = DEFAULT_L2_FLUSH_MIB,
    iters: int = 30,
    warmup: int = 5,
    peak_bw_gbs: float = RTX4090_EMPIRICAL_BW_GBS,
) -> str:
    """Generate standalone `.cu` for BF16 Tensor Core GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
    with `cp.async` 2-stage double-buffered SMEM pipeline for `M=16` (verify) & `M=64` (batched decode).
    """
    return f"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                               \\
    do {{                                                                               \\
        cudaError_t _e = (call);                                                       \\
        if (_e != cudaSuccess) {{                                                       \\
            std::fprintf(stderr, "CUDA error %s:%d: %s\\n", __FILE__, __LINE__,         \\
                         cudaGetErrorString(_e));                                      \\
            std::exit(1);                                                              \\
        }}                                                                              \\
    }} while (0)

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_ptr));
}}

__device__ __forceinline__ void cp_async_commit() {{
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}

template <int N>
__device__ __forceinline__ void cp_async_wait() {{
    asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}}

// Computes C[M, N] = A[M, K] * B[N, K]^T (B stored row-major [N, K] == col-major [K, N]).
// Tile: BM=16, BN=kBN (32 for M=16 -> 128 CTAs filling all 128 SMs; 64 for M=64 -> 256 CTAs), BK=32,
// 4 warps (128 threads), 2-stage cp.async SMEM double buffer.
template <int kK, int kBN>
__global__ __launch_bounds__(128)
void bf16_mma_m16n8k16_cpasync_2stage(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N
) {{
    constexpr int kBM = 16;
    constexpr int kBK = 32;
    constexpr int kNTiles = kBN / 32;  // 1 (BN=32) or 2 (BN=64) m16n8k16 tiles per warp
    constexpr int kStride = kBK + 8;   // +8 bf16 (16B) padding avoids bank conflicts while keeping 16B alignment

    __shared__ __align__(16) __nv_bfloat16 smem_a[2][kBM * kStride];
    __shared__ __align__(16) __nv_bfloat16 smem_b[2][kBN * kStride];

    const int bm = blockIdx.y * kBM;
    const int bn = blockIdx.x * kBN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    auto issue_stage = [&](int stage, int k0) {{
        if (tid < 64) {{
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            cp_async_16b(&smem_a[stage][r * kStride + c], &A[(bm + r) * kK + k0 + c]);
        }}
        constexpr int kBLoadsPerThread = (kBN * kBK / 8) / 128;
#pragma unroll
        for (int it = 0; it < kBLoadsPerThread; ++it) {{
            const int chunk = tid + it * 128;
            const int r = chunk >> 2;
            const int c = (chunk & 3) << 3;
            cp_async_16b(&smem_b[stage][r * kStride + c], &B[(bn + r) * kK + k0 + c]);
        }}
        cp_async_commit();
    }};

    float c0[kNTiles], c1[kNTiles], c2[kNTiles], c3[kNTiles];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {{ c0[nt] = c1[nt] = c2[nt] = c3[nt] = 0.0f; }}

    constexpr int kNumTiles = kK / kBK;
    issue_stage(0, 0);

    for (int kt = 0; kt < kNumTiles; ++kt) {{
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < kNumTiles) {{
            issue_stage(nxt, (kt + 1) * kBK);
            cp_async_wait<1>();
        }} else {{
            cp_async_wait<0>();
        }}
        __syncthreads();

        const __nv_bfloat16* sA = smem_a[cur];
        const __nv_bfloat16* sB = smem_b[cur] + (warp * (kNTiles * 8)) * kStride;

#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {{
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[gid * kStride + kk + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[(gid + 8) * kStride + kk + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[gid * kStride + kk + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[(gid + 8) * kStride + kk + t4 * 2 + 8]);

#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {{
                const int b_row = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[b_row * kStride + kk + t4 * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[b_row * kStride + kk + t4 * 2 + 8]);
                mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }}
        }}
        __syncthreads();
    }}

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {{
        const int col0 = bn + warp * (kNTiles * 8) + nt * 8 + t4 * 2;
        if (bm + gid < M && col0 + 1 < N) {{
            C[(bm + gid) * N + col0]     = c0[nt];
            C[(bm + gid) * N + col0 + 1] = c1[nt];
        }}
        if (bm + gid + 8 < M && col0 + 1 < N) {{
            C[(bm + gid + 8) * N + col0]     = c2[nt];
            C[(bm + gid + 8) * N + col0 + 1] = c3[nt];
        }}
    }}
}}

__global__ void l2_flush_kernel(const uint4* __restrict__ buf, size_t n_vec4, uint32_t salt, uint32_t* __restrict__ sink) {{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = salt;
    for (size_t i = idx; i < n_vec4; i += stride) {{
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }}
    if (acc == 0xDEADBEEFu) *sink = acc;
}}

static double median_ms(std::vector<float>& samples) {{
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    return (n & 1u) ? double(samples[n / 2]) : 0.5 * (double(samples[n / 2 - 1]) + double(samples[n / 2]));
}}

int main() {{
    const int N = {n_dim};
    const int K = {k_dim};
    const int kMaxM = 64;
    const size_t flush_bytes = size_t({l2_flush_mib}) * 1024ull * 1024ull;
    const size_t flush_vec4 = flush_bytes / sizeof(uint4);

    std::vector<__nv_bfloat16> h_A(size_t(kMaxM) * K), h_B(size_t(N) * K);
    std::vector<float> h_Af(size_t(kMaxM) * K), h_Bf(size_t(N) * K), h_C(size_t(kMaxM) * N);
    for (size_t i = 0; i < h_A.size(); ++i) {{
        float v = float(((i * 13 + 3) % 15) - 7) * 0.03125f;
        h_A[i] = __float2bfloat16(v);
        h_Af[i] = __bfloat162float(h_A[i]);
    }}
    for (size_t i = 0; i < h_B.size(); ++i) {{
        float v = float(((i * 17 + 5) % 15) - 7) * 0.03125f;
        h_B[i] = __float2bfloat16(v);
        h_Bf[i] = __bfloat162float(h_B[i]);
    }}

    __nv_bfloat16 *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr;
    uint4 *d_flush = nullptr;
    uint32_t *d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, size_t(kMaxM) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_B, size_t(N) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_C, size_t(kMaxM) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_flush, 0x11, flush_bytes));
    CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int flush_blocks = 512;

    const int ms_list[2] = {{16, 64}};
    for (int mi = 0; mi < 2; ++mi) {{
        const int M = ms_list[mi];
        auto launch_mma = [&]() {{
            if (M == 16) {{
                dim3 grid(N / 32, M / 16, 1);
                bf16_mma_m16n8k16_cpasync_2stage<{k_dim}, 32><<<grid, 128>>>(d_A, d_B, d_C, M, N);
            }} else {{
                dim3 grid(N / 64, M / 16, 1);
                bf16_mma_m16n8k16_cpasync_2stage<{k_dim}, 64><<<grid, 128>>>(d_A, d_B, d_C, M, N);
            }}
        }};
        for (int w = 0; w < {warmup}; ++w) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(w + 1), d_sink);
            launch_mma();
        }}
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size_t(M) * N * sizeof(float), cudaMemcpyDeviceToHost));

        // CPU f32 parity across all M rows x 64 sampled columns + first/last columns.
        double max_err = 0.0;
        for (int r = 0; r < M; ++r) {{
            for (int c = 0; c < N; c += 63) {{
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {{
                    ref += double(h_Af[size_t(r) * K + k]) * double(h_Bf[size_t(c) * K + k]);
                }}
                double diff = std::fabs(double(h_C[size_t(r) * N + c]) - ref);
                if (diff > max_err) max_err = diff;
            }}
        }}

        std::vector<float> times_cold({iters}), times_warm({iters});
        for (int it = 0; it < {iters}; ++it) {{
            l2_flush_kernel<<<flush_blocks, 256>>>(d_flush, flush_vec4, uint32_t(it + 50), d_sink);
            CUDA_CHECK(cudaEventRecord(ev0));
            launch_mma();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&times_cold[it], ev0, ev1));
        }}
        for (int it = 0; it < {iters}; ++it) {{
            CUDA_CHECK(cudaEventRecord(ev0));
            launch_mma();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&times_warm[it], ev0, ev1));
        }}

        double cold_us = median_ms(times_cold) * 1000.0;
        double warm_us = median_ms(times_warm) * 1000.0;
        double flops = 2.0 * double(M) * double(N) * double(K);
        double bytes = double(size_t(M) * K * 2 + size_t(N) * K * 2 + size_t(M) * N * 4);
        double cold_tflops = (flops / 1e12) / (cold_us * 1e-6);
        double warm_tflops = (flops / 1e12) / (warm_us * 1e-6);
        double cold_gb_s = (bytes / 1e9) / (cold_us * 1e-6);
        double pct = 100.0 * cold_gb_s / {peak_bw_gbs:.2f};
        std::printf(
            "DSL_BENCH_JSON={{\\"bench\\":\\"bf16_mma\\",\\"M\\":%d,\\"N\\":%d,\\"K\\":%d,"
            "\\"cold_us\\":%.3f,\\"warm_us\\":%.3f,\\"cold_tflops\\":%.2f,\\"warm_tflops\\":%.2f,"
            "\\"cold_gb_s\\":%.2f,\\"pct_ceiling\\":%.2f,\\"max_abs_err\\":%.6f,\\"parity_ok\\":%s}}\\n",
            M, N, K, cold_us, warm_us, cold_tflops, warm_tflops, cold_gb_s, pct,
            max_err, (max_err < 1e-3 ? "true" : "false"));
    }}

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_A));
    return 0;
}}
"""


# ---------------------------------------------------------------------------
# Remote / Local Shell Execution Helpers
# ---------------------------------------------------------------------------


def _run_bash(
    script: str,
    *,
    ssh: str | None = None,
    remote_dir: str | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    prefix = [
        "set -uo pipefail",
        'export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH"',
    ]
    if remote_dir:
        cd_expr = (
            '"$HOME/' + remote_dir[2:] + '"'
            if remote_dir.startswith("~/")
            else shlex.quote(remote_dir)
        )
        prefix.append(f"cd {cd_expr}")
    full = "\n".join(prefix) + "\n" + script + "\n"
    argv = ["ssh", "-o", "BatchMode=yes", ssh, "bash -s"] if ssh else ["bash", "-s"]
    return subprocess.run(argv, input=full, text=True, capture_output=True, timeout=timeout)


def check_gpu_health(
    *,
    ssh: str | None = None,
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
) -> GpuHealth:
    """Enforce RTX 4090 pre-run VRAM safety guard (`memory.free >= min_free_mib`)."""
    res = _run_bash(
        "nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader",
        ssh=ssh,
        timeout=30,
    )
    if res.returncode != 0:
        return GpuHealth(free_mib=0, util_pct=100, ok=False, raw=(res.stdout + res.stderr).strip())
    return parse_nvidia_smi_health(res.stdout, min_free_mib=min_free_mib)


def compile_and_run_cu(
    cu_source: str,
    *,
    arch: str = "sm_89",
    ssh: str | None = None,
    remote_dir: str | None = "~/siphon-engine",
    lock: str | None = "/tmp/gpu.lock",
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    run_binary: bool = True,
    use_pixi: bool = True,
) -> dict[str, Any]:
    """Upload `.cu` source, check GPU health, compile with `nvcc --ptxas-options=-v`,
    verify 0 spills, and optionally run the microbench binary under `flock`.
    """
    if run_binary:
        health = check_gpu_health(ssh=ssh, min_free_mib=min_free_mib)
        if not health.ok:
            return {
                "ok": False,
                "error": f"GPU safety pre-check failed: free={health.free_mib} MiB < {min_free_mib} MiB ({health.raw})",
                "gpu_health": health.to_dict(),
            }
    else:
        health = None

    b64 = base64.b64encode(cu_source.encode("utf-8")).decode("ascii")
    nvcc_prefix = "pixi run " if use_pixi else ""
    exec_block = ""
    if run_binary:
        if lock:
            exec_block = f'flock {shlex.quote(lock)} "$tmp_bin"'
        else:
            exec_block = '"$tmp_bin"'
        nvcc_flag = "-O3 -std=c++20"
    else:
        nvcc_flag = "-cubin -O3 -std=c++20"

    script = f"""
tmp_dir=$(mktemp -d /tmp/siphon_dsl_bench_XXXXXX)
trap 'rm -rf "$tmp_dir"' EXIT
tmp_cu="$tmp_dir/bench.cu"
tmp_bin="$tmp_dir/bench.out"
base64 -d > "$tmp_cu" <<'__B64_EOF__'
{b64}
__B64_EOF__
echo "__PTXAS_BEGIN__" >&2
{nvcc_prefix}nvcc {nvcc_flag} -arch={shlex.quote(arch)} --ptxas-options=-v -o "$tmp_bin" "$tmp_cu"
rc=$?
echo "__PTXAS_END__" >&2
if [ $rc -ne 0 ]; then
  exit $rc
fi
{exec_block}
"""
    res = _run_bash(script, ssh=ssh, remote_dir=remote_dir, timeout=180)
    ptxas_raw = res.stderr
    if "__PTXAS_BEGIN__" in ptxas_raw and "__PTXAS_END__" in ptxas_raw:
        ptxas_raw = ptxas_raw.split("__PTXAS_BEGIN__", 1)[1].split("__PTXAS_END__", 1)[0]
    ptxas = parse_ptxas_output(ptxas_raw, default_arch=arch)
    records = parse_bench_json_lines(res.stdout)
    ok = res.returncode == 0 and ptxas.ok
    return {
        "ok": ok,
        "returncode": res.returncode,
        "gpu_health": health.to_dict() if health else None,
        "ptxas": ptxas.to_dict(),
        "records": records,
        "stdout": res.stdout,
        "stderr": res.stderr if not ok else "",
    }


def check_nvrtc_compile(
    cu_source: str,
    *,
    compute_arch: str = "compute_89",
    sm_arch: str = "sm_89",
    ssh: str | None = None,
    remote_dir: str | None = "~/siphon-engine",
    use_pixi: bool = True,
) -> dict[str, Any]:
    """Verify live NVRTC (`libnvrtc.so`) compilation to PTX + `nvcc -cubin` 0-spill audit."""
    b64 = base64.b64encode(cu_source.encode("utf-8")).decode("ascii")
    nvcc_prefix = "pixi run " if use_pixi else ""
    py_nvrtc = r"""
import ctypes, json, os, sys, time

src = open(sys.argv[1], "rb").read()
arch_opt = ("--gpu-architecture=" + sys.argv[2]).encode("utf-8")

candidates = []
cp = os.environ.get("CONDA_PREFIX", "")
if cp:
    candidates.extend([
        os.path.join(cp, "lib", "libnvrtc.so.13"),
        os.path.join(cp, "lib", "libnvrtc.so"),
    ])
candidates.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])

lib = None
lib_path = ""
for cand in candidates:
    try:
        lib = ctypes.CDLL(cand)
        lib_path = cand
        break
    except OSError:
        continue

if lib is None:
    print(json.dumps({"nvrtc_available": False, "error": "libnvrtc.so not found"}))
    sys.exit(2)

maj, minv = ctypes.c_int(), ctypes.c_int()
lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))

prog = ctypes.c_void_p()
t0 = time.perf_counter()
rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"dsl_kernel.cu", 0, None, None)
if rc != 0:
    print(json.dumps({"nvrtc_available": True, "ok": False, "error": f"nvrtcCreateProgram rc={rc}"}))
    sys.exit(1)

opts = (ctypes.c_char_p * 2)(arch_opt, b"--std=c++20")
rc = lib.nvrtcCompileProgram(prog, 2, opts)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

log_sz = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
if log_sz.value > 0:
    lib.nvrtcGetProgramLog(prog, log_buf)
log_txt = log_buf.value.decode("utf-8", errors="replace").strip()

ptx_bytes = 0
if rc == 0:
    ptx_sz = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_bytes = int(ptx_sz.value)

lib.nvrtcDestroyProgram(ctypes.byref(prog))
print(json.dumps({
    "nvrtc_available": True,
    "ok": rc == 0 and ptx_bytes > 0,
    "compiler": "libnvrtc",
    "lib_path": lib_path,
    "version": f"{maj.value}.{minv.value}",
    "arch": sys.argv[2],
    "compile_ms": round(elapsed_ms, 2),
    "ptx_bytes": ptx_bytes,
    "log": log_txt[-400:],
}))
sys.exit(0 if rc == 0 else 1)
"""
    py_b64 = base64.b64encode(py_nvrtc.encode("utf-8")).decode("ascii")
    script = f"""
tmp_dir=$(mktemp -d /tmp/siphon_dsl_nvrtc_XXXXXX)
trap 'rm -rf "$tmp_dir"' EXIT
tmp_cu="$tmp_dir/kernel.cu"
tmp_py="$tmp_dir/nvrtc_check.py"
tmp_cubin="$tmp_dir/kernel.cubin"
tmp_ptx="$tmp_dir/kernel.ptx"
base64 -d > "$tmp_cu" <<'__CU_EOF__'
{b64}
__CU_EOF__
base64 -d > "$tmp_py" <<'__PY_EOF__'
{py_b64}
__PY_EOF__

nvrtc_out=""
nvrtc_rc=1
if command -v pixi >/dev/null 2>&1; then
  nvrtc_out=$(pixi exec --spec cuda-nvrtc=13.5 python3 "$tmp_py" "$tmp_cu" {shlex.quote(compute_arch)} 2>/dev/null)
  nvrtc_rc=$?
else
  nvrtc_out=$(python3 "$tmp_py" "$tmp_cu" {shlex.quote(compute_arch)} 2>/dev/null)
  nvrtc_rc=$?
fi

if [ $nvrtc_rc -ne 0 ]; then
  {nvcc_prefix}nvcc -ptx -O3 -std=c++20 -arch={shlex.quote(compute_arch)} -o "$tmp_ptx" "$tmp_cu"
  ptx_rc=$?
  ptx_sz=0
  if [ -f "$tmp_ptx" ]; then ptx_sz=$(wc -c < "$tmp_ptx"); fi
  nvrtc_out="{{\\"nvrtc_available\\":false,\\"ok\\":$([ $ptx_rc -eq 0 ] && echo true || echo false),\\"compiler\\":\\"nvcc-ptx\\",\\"arch\\":\\"{compute_arch}\\",\\"ptx_bytes\\":$ptx_sz}}"
fi
echo "NVRTC_JSON=$nvrtc_out"

echo "__PTXAS_BEGIN__" >&2
{nvcc_prefix}nvcc -cubin -O3 -std=c++20 -arch={shlex.quote(sm_arch)} --ptxas-options=-v -o "$tmp_cubin" "$tmp_cu"
cubin_rc=$?
echo "__PTXAS_END__" >&2
exit $cubin_rc
"""
    res = _run_bash(script, ssh=ssh, remote_dir=remote_dir, timeout=180)
    nvrtc_info: dict[str, Any] = {"ok": False}
    for line in res.stdout.splitlines():
        if line.startswith("NVRTC_JSON="):
            nvrtc_info = json.loads(line[len("NVRTC_JSON=") :])
            break
    ptxas_raw = res.stderr
    if "__PTXAS_BEGIN__" in ptxas_raw and "__PTXAS_END__" in ptxas_raw:
        ptxas_raw = ptxas_raw.split("__PTXAS_BEGIN__", 1)[1].split("__PTXAS_END__", 1)[0]
    ptxas = parse_ptxas_output(ptxas_raw, default_arch=sm_arch)
    return {
        "ok": bool(nvrtc_info.get("ok")) and res.returncode == 0 and ptxas.ok,
        "nvrtc": nvrtc_info,
        "cubin_ptxas": ptxas.to_dict(),
        "stderr": res.stderr if res.returncode != 0 else "",
    }


def audit_kernel_file(
    kernel_path: Path,
    *,
    arch: str = "sm_89",
    ssh: str | None = None,
    remote_dir: str | None = "~/siphon-engine",
    lock: str | None = "/tmp/gpu.lock",
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    run_if_standalone: bool = True,
    use_pixi: bool = True,
) -> dict[str, Any]:
    """Compile, spill-audit (`ptxas`), NVRTC-check, and optionally benchmark any `.cu` file."""
    src = kernel_path.read_text(encoding="utf-8")
    has_main = bool(re.search(r"\bint\s+main\s*\(", src))
    compute_arch = arch.replace("sm_", "compute_")
    cubin_res = compile_and_run_cu(
        src,
        arch=arch,
        ssh=ssh,
        remote_dir=remote_dir,
        lock=lock,
        min_free_mib=min_free_mib,
        run_binary=has_main and run_if_standalone,
        use_pixi=use_pixi,
    )
    nvrtc_res = None
    if not has_main:
        nvrtc_res = check_nvrtc_compile(
            src,
            compute_arch=compute_arch,
            sm_arch=arch,
            ssh=ssh,
            remote_dir=remote_dir,
            use_pixi=use_pixi,
        )
    return {
        "kernel_file": str(kernel_path),
        "arch": arch,
        "has_main": has_main,
        "ok": cubin_res["ok"] and (nvrtc_res["ok"] if nvrtc_res is not None else True),
        "cubin_and_bench": cubin_res,
        "nvrtc_check": nvrtc_res,
    }


def select_best_nvfp4_record(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the highest-bandwidth parity-passing NVFP4 GEMV record."""
    valid = [r for r in records if r.get("parity_ok") and r.get("gb_s", 0.0) > 0.0]
    if not valid:
        return None
    return max(valid, key=lambda r: float(r["gb_s"]))


def run_full_suite(
    *,
    ssh: str | None = None,
    remote_dir: str | None = "~/siphon-engine",
    arch: str = "sm_89",
    lock: str | None = "/tmp/gpu.lock",
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    l2_flush_mib: int = DEFAULT_L2_FLUSH_MIB,
    iters: int = 30,
    peak_bw_gbs: float = RTX4090_EMPIRICAL_BW_GBS,
    suites: tuple[str, ...] = ("nvfp4", "epilogue", "bf16_mma", "nvrtc"),
) -> dict[str, Any]:
    """Run the complete live RTX 4090 `sm_89` Tile-Schedule DSL benchmark suite."""
    report: dict[str, Any] = {
        "arch": arch,
        "host": ssh or "local",
        "peak_bw_gbs": peak_bw_gbs,
        "l2_flush_mib": l2_flush_mib,
        "suites": {},
    }
    schedules = default_nvfp4_schedules()
    best_schedule = schedules[1]  # fallback winning DSL schedule

    if "nvfp4" in suites:
        nvfp4_results: list[dict[str, Any]] = []
        for m_dim, k_dim in ((4096, 4096), (6144, 2048), (24576, 4096)):
            cu = generate_nvfp4_gemv_bench_cu(
                m_dim,
                k_dim,
                schedules,
                l2_flush_mib=l2_flush_mib,
                iters=iters,
                peak_bw_gbs=peak_bw_gbs,
            )
            res = compile_and_run_cu(
                cu,
                arch=arch,
                ssh=ssh,
                remote_dir=remote_dir,
                lock=lock,
                min_free_mib=min_free_mib,
                run_binary=True,
            )
            winner = select_best_nvfp4_record(res.get("records", []))
            if winner and m_dim == 24576:
                for sch in schedules:
                    if sch.name == winner["schedule"] and sch.mode != "baseline_scalar":
                        best_schedule = sch
                        break
            nvfp4_results.append(
                {
                    "shape": f"{m_dim}x{k_dim}",
                    "ok": res["ok"] and winner is not None,
                    "gpu_health": res.get("gpu_health"),
                    "ptxas": res.get("ptxas"),
                    "winner": winner,
                    "records": res.get("records", []),
                    "error": res.get("error") or res.get("stderr", ""),
                }
            )
        report["suites"]["nvfp4"] = nvfp4_results

    if "epilogue" in suites:
        cu = generate_fused_epilogue_bench_cu(
            l2_flush_mib=l2_flush_mib,
            iters=iters,
            peak_bw_gbs=peak_bw_gbs,
        )
        res = compile_and_run_cu(
            cu,
            arch=arch,
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
            min_free_mib=min_free_mib,
            run_binary=True,
        )
        report["suites"]["epilogue"] = {
            "ok": res["ok"] and all(r.get("parity_ok") for r in res.get("records", [])),
            "gpu_health": res.get("gpu_health"),
            "ptxas": res.get("ptxas"),
            "records": res.get("records", []),
            "error": res.get("error") or res.get("stderr", ""),
        }

    if "bf16_mma" in suites:
        cu = generate_bf16_mma_bench_cu(
            l2_flush_mib=l2_flush_mib,
            iters=iters,
            peak_bw_gbs=peak_bw_gbs,
        )
        res = compile_and_run_cu(
            cu,
            arch=arch,
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
            min_free_mib=min_free_mib,
            run_binary=True,
        )
        report["suites"]["bf16_mma"] = {
            "ok": res["ok"] and all(r.get("parity_ok") for r in res.get("records", [])),
            "gpu_health": res.get("gpu_health"),
            "ptxas": res.get("ptxas"),
            "records": res.get("records", []),
            "error": res.get("error") or res.get("stderr", ""),
        }

    if "nvrtc" in suites:
        nvrtc_cu = generate_nvfp4_gemv_nvrtc_kernel(best_schedule, k_dim=4096)
        nvrtc_res = check_nvrtc_compile(
            nvrtc_cu,
            compute_arch=arch.replace("sm_", "compute_"),
            sm_arch=arch,
            ssh=ssh,
            remote_dir=remote_dir,
        )
        nvrtc_res["schedule"] = best_schedule.to_dict()
        report["suites"]["nvrtc"] = nvrtc_res

    report["ok"] = all(
        (all(x["ok"] for x in v) if isinstance(v, list) else bool(v.get("ok")))
        for v in report["suites"].values()
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dsl_bench",
        description="Live Tile-Schedule DSL CUDA (sm_89) Sweeper & NVRTC Parity Harness",
    )
    ap.add_argument("--ssh", help="Remote GPU SSH host (e.g. herkules_rtx4090)")
    ap.add_argument("--remote-dir", default="~/siphon-engine", help="Pixi project dir on GPU host")
    ap.add_argument("--arch", default="sm_89", help="CUDA SM architecture (default: sm_89)")
    ap.add_argument("--lock", default="/tmp/gpu.lock", help="flock lockfile on GPU host")
    ap.add_argument("--min-free-mib", type=int, default=DEFAULT_MIN_FREE_MIB)
    ap.add_argument("--l2-flush-mib", type=int, default=DEFAULT_L2_FLUSH_MIB)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--peak-bw-gbs", type=float, default=RTX4090_EMPIRICAL_BW_GBS)
    ap.add_argument(
        "--suite",
        action="append",
        choices=("nvfp4", "epilogue", "bf16_mma", "nvrtc"),
        help="Run only selected benchmark suites (repeatable; default: all)",
    )
    ap.add_argument(
        "--kernel-file",
        help="Compile, spill-audit, NVRTC-check, and optionally benchmark an emitted .cu file",
    )
    ap.add_argument("--json-out", help="Write full JSON report to this path")
    args = ap.parse_args(argv)

    if args.kernel_file:
        res = audit_kernel_file(
            Path(args.kernel_file),
            arch=args.arch,
            ssh=args.ssh,
            remote_dir=args.remote_dir,
            lock=args.lock or None,
            min_free_mib=args.min_free_mib,
        )
    else:
        suites = tuple(args.suite) if args.suite else ("nvfp4", "epilogue", "bf16_mma", "nvrtc")
        res = run_full_suite(
            ssh=args.ssh,
            remote_dir=args.remote_dir,
            arch=args.arch,
            lock=args.lock or None,
            min_free_mib=args.min_free_mib,
            l2_flush_mib=args.l2_flush_mib,
            iters=args.iters,
            peak_bw_gbs=args.peak_bw_gbs,
            suites=suites,
        )

    payload = json.dumps(res, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
