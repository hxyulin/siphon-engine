---
name: siphon-cuda-dev
description: >
  Develop, profile, verify, and benchmark Siphon (`crates/siphon-runtime`, `crates/siphon-kernels`)
  and Laminar-emitted CUDA/Metal/Vulkan kernels on Blackwell (`sm_120a` RTX 5090 / RTX PRO 6000,
  `sm_121a` DGX Spark GB10), Ada (`sm_89` RTX 4090), Ampere (`sm_86`/`sm_80`), and Apple Silicon.
  Use when optimizing decode, prefill, batched decode, speculative verify, or DFlash-2 kernels;
  inspecting PTX/SASS/registers/spills via `laminar audit`; running `nsys`, `ncu`, `siphon bench`,
  or multi-backend parity tests; or syncing worktrees to a remote Linux GPU host.
---

# Siphon Kernel Development, Verification & Profiling

Playbook for modifying, auditing, profiling, and verifying kernels across **Laminar** (`/Users/hxyulin/dev/projects/laminar`) and **Siphon** (`crates/siphon-kernels`, `crates/siphon-runtime`, `crates/siphon-cli`).
See root `AGENTS.md` for workspace ownership, host locks, SSH/pixi rules, and required lint/test gates.

## 1. Where Kernels Live (Zero Handwritten `.cu`/`.metal`/`.comp` in Siphon)

All GPU and CPU kernels are defined declaratively in **Laminar** (`stdlib/core_ops.lam`, `stdlib/mistral5.lam`, and `crates/laminar-core/src/dsl/`) and JIT-compiled/cached on demand by `siphon-kernels`:
- **Canonical generic decoder ops** (`laminar_*`): `laminar/stdlib/core_ops.lam` + `BlockIr` (`lower_to_block_ir*.rs`, `emit_block_{cuda,metal,vulkan,keel}.rs`) + specialized Tensor Core / Metal 4 / Vulkan subgroup emitters (`lower_*_{cuda,metal,vulkan}.rs`).
- **Siphon side**: `crates/siphon-kernels/src/{catalog,emit,jit,nvrtc,target}.rs` selects the minimal canonical bundle from `DecoderArchSpec`, compiles on demand into `~/.cache/siphon/laminar/`, and validates ABI lockstep against `siphon-runtime`.
- **Never** add model-specific kernel aliases or handwritten `.cu`/`.metal` files to `siphon-engine`.

## 2. Fast Kernel Audit: Spills, Registers, Memory Model & PDL (`laminar audit`)

Use Laminar's built-in static + PTX/SASS auditor instead of legacy standalone scripts:

```sh
# 1. Static 4-pass memory-model & race verifier across all BlockIr kernels (local macOS or Linux)
laminar audit --verify-lowered

# 2. Full CUDA cubin compile + PTX/SASS spill & PDL audit on Talos (0B stack, 0B spills, 0 PDL hazards)
laminar audit stdlib/core_ops.lam --target rtx5090
laminar audit stdlib/core_ops.lam --target rtx4090
laminar audit stdlib/core_ops.lam --target dgx-spark

# 3. Stress-test FP64 numerical oracle parity across backends
laminar verify --stress --target metal
laminar verify --stress --target cuda
laminar verify --stress --target vulkan --validate
```

Key checks:
- Target **0 bytes stack frame / 0 spill stores / 0 spill loads** on all hot kernels across `sm_120a`, `sm_121a`, and `sm_89`.
- Always compile Blackwell with `-arch=sm_120a` (RTX 5090 / PRO 6000) or `-arch=sm_121a` (DGX Spark GB10, `SIPHON_CLUSTER16=0`) — block-scaled FP4/MXFP8 MMA requires the `a` suffix.
- Guard Blackwell-only PTX (`mma.sync...block_scale`, TMA, cluster ops) with `#if !SIPHON_SM89` and `__CUDA_ARCH__ >= 1200` (never `== 1200`, so `sm_121a` / `1210` stays enabled).
- **PDL safety**: No load from a buffer written by an earlier kernel may execute before `pdl_wait()` (`griddepcontrol.wait` / SASS `ACQBULK`), and never use `__ldg` / `ld.global.nc` (`.CONSTANT`) on mutable buffers.
- Disassemble SASS directly when needed: `pixi exec --spec cuda-cuobjdump=13.5 cuobjdump -sass /tmp/kernel.cubin`.

## 3. Profiling Inside CUDA Graphs (`nsys` & `ncu`)

### Nsight Systems (`nsys`)
- **Always pass `--cuda-graph-trace=node`** — without it, CUDA-graph decode/verify passes collapse into opaque `cudaGraphLaunch` calls.
- Always serialize GPU runs with `flock /tmp/gpu.lock` and invoke through `pixi run`:
  ```sh
  flock /tmp/gpu.lock pixi run nsys profile --cuda-graph-trace=node \
    -t cuda -o /tmp/trace --force-overwrite true \
    target/release/siphon bench "$MODEL_DIR" --backend cuda --context 4096 --steps 64
  pixi run nsys stats --report cuda_gpu_kern_sum --force-export=true /tmp/trace.nsys-rep
  ```
- For Inkling 2 / gap-trace analysis:
  ```sh
  pixi run python3 scripts/gaps/gap_trace.py /tmp/trace.sqlite 20 --skip 5 --top 30
  ```
  *(Note: `gap_trace.py` takes positional `<report.sqlite> <steps>`, not `--steps`.)*

### Nsight Compute (`ncu`)
```sh
flock /tmp/gpu.lock pixi run ncu --set full -k 'regex:my_kernel' --launch-count 3 \
  -o /tmp/prof target/release/siphon bench "$MODEL_DIR" --backend cuda --steps 8
pixi run ncu -i /tmp/prof.ncu-rep --page details --csv > /tmp/prof.csv
pixi run python3 scripts/gaps/ncu_summary.py /tmp/prof.csv
```

## 4. Standard Benchmark & Multi-Backend Parity Commands

### Generic Decoder & Flagship Benchmarks (`siphon bench`)
`siphon bench` takes positional `<MODEL_DIR>` (NOT `--model`):
```sh
# Generic decoder (CUDA / Metal / Vulkan / CPU)
target/release/siphon bench "$MODEL_DIR" --backend cuda --kv nvfp4 --context 4096 --steps 128
target/release/siphon bench "$MODEL_DIR" --backend vulkan --kv bf16 --context 4096 --steps 64
target/release/siphon bench "$MODEL_DIR" --backend metal --kv nvfp4 --context 4096 --steps 64

# With DFlash-2 drafter
target/release/siphon bench "$MODEL_DIR" --backend cuda --drafter "$DFLASH_DIR" --kv nvfp4 --steps 128

# Qwen4-35B-A3B
target/release/siphon bench "$QWEN4_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16
```

### Multi-Backend End-to-End Parity Tests (No Checkpoints Needed)
```sh
# Full 4-way synthetic parity (RustCpu == Metal == CUDA == Vulkan) + ABI lockstep + Mistral5 + Nemotron-H
flock /tmp/gpu.lock pixi run cargo test --release -p siphon-runtime --features vulkan --lib -- --test-threads=1
```

### Inkling 2 Mini Legacy Harness (`bench` / `eval`)
```sh
target/release/bench "$SIPHON_MODEL" --contexts 0,4096,32768,131072 --steps 200 --weights fp8 --kv fp8
target/release/eval "$SIPHON_MODEL" "$CAPTURE" --weights fp8 --kv fp8
```

## 5. Hardware Lessons Learned

- **Blackwell (`sm_120a`, RTX 5090 — 170 SMs, `1,697.5 GB/s` empirical ceiling)**:
  - Do not replace `B=1` CUDA graphs with a monolithic persistent `grid_barrier` megakernel — CUDA graphs + PDL weight preloading + side-stream L2 prefetch already overlap ~500–800 µs/step and keep GEMV occupancy high (`~6.3` CTAs/SM vs `1`).
  - Keep `pdl_trigger()` timing asymmetric: small kernels (`moe_router`, 16 CTAs) benefit from early triggers; huge downstream GEMVs can starve concurrent prefetch if triggered too early — always A/B with `nsys`.
- **DGX Spark (`sm_121a`, GB10 — 48 SMs, 128 GB unified LPDDR5X @ `273 GB/s`)**:
  - Supports native Blackwell block-scaled FP4/MXFP8 MMA (`__CUDA_ARCH__ == 1210`) and PDL, but does **not** support GB202 `cluster16` (`SIPHON_CLUSTER16=0`).
  - Strongly memory-bandwidth-bound at `B=1` — 4-bit NVFP4/MXFP4 weight compression and unified-memory zero-copy avoidance are the primary speed levers.
- **Vulkan 1.4 (`--features vulkan`)**:
  - Always use `DEVICE_LOCAL` VRAM buffers (not `HOST_VISIBLE` BAR memory), persistent recorded command buffers (`VulkanGraph`), vectorized `uvec4`/`uvec2` loads, `GL_KHR_shader_subgroup_*` reductions, and bucketed Split-K attention so all SMs stay saturated at long context.
- **Keep `B=1` & verify parity exact**: run the full synthetic 4-way parity suite (and `--test verify -- --ignored --test-threads=1` for Inkling 2 changes) before committing.
