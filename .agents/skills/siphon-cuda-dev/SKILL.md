---
name: siphon-cuda-dev
description: >
  Develop, profile, and benchmark CUDA kernels in Siphon (`crates/siphon-cuda`) on
  Blackwell (`sm_120a`, RTX 5090 / RTX PRO 6000) and Ada (`sm_89`, RTX 4090).
  Use when optimizing decode, prefill, batched decode, speculative verify, or DFlash 2
  draft kernels; inspecting PTX/SASS/registers/spills; running `nsys`, `ncu`, `pdl_audit.py`,
  `bench`, or `eval`; or syncing worktrees to a remote Linux GPU host.
---

# Siphon CUDA Kernel Development & Profiling

Playbook for modifying, profiling, and verifying kernels in `crates/siphon-cuda`.
See root `AGENTS.md` for workspace names, remote SSH/pixi rules, and required lint/test gates.

## 1. Fast Compile, Register & Spill Inspection (`ptxas` / `cuobjdump`)

Before rebuilding the whole Rust crate, iterate on a single `.cu` file directly with `nvcc`:

```sh
# Check sm_120a register count, spills (lmem/stack), SMEM, and barriers
pixi run nvcc -cubin -O3 -std=c++20 -lineinfo -arch=sm_120a \
  -I crates/siphon-cuda/src/ops/include --ptxas-options=-v \
  crates/siphon-cuda/src/ops/<group>/<file>.cu -o /tmp/test.cubin

# Check sm_89 compilation of the same file (must compile with 0 warnings/errors)
pixi run nvcc -cubin -O3 -std=c++20 -lineinfo -arch=sm_89 \
  -I crates/siphon-cuda/src/ops/include \
  crates/siphon-cuda/src/ops/<group>/<file>.cu -o /tmp/test_sm89.cubin

# Disassemble SASS (`cuobjdump` is not in pixi.toml; invoke via pixi exec)
pixi exec --spec cuda-cuobjdump=13.5 cuobjdump -sass /tmp/test.cubin
```

Key checks:
- Target **0 bytes stack frame / 0 spill stores / 0 spill loads** on all hot kernels.
- Always pass `-arch=sm_120a` (not `sm_120`) — Blackwell block-scaled MMA (`mxf4nvf4`, `mxf8f6f4`) and `tcgen05` require the `a` suffix.
- Guard all `sm_120a`-only PTX (`mma.sync...block_scale`, TMA `cp.async.bulk.tensor`, cluster ops) with `#if !SIPHON_SM89`.

## 2. Profiling Inside CUDA Graphs (`nsys` & `ncu`)

### Nsight Systems (`nsys`)
- **Always pass `--cuda-graph-trace=node`** — without it, decode and verify CUDA graphs appear as single opaque `cudaGraphLaunch` blobs with no per-kernel breakdown.
- Always run via `pixi run nsys` (and inside `flock /tmp/gpu.lock` when sharing a GPU):
  ```sh
  flock /tmp/gpu.lock pixi run nsys profile --cuda-graph-trace=node \
    -t cuda -o /tmp/trace --force-overwrite true \
    target/release/bench "$SIPHON_MODEL" --contexts 0 --steps 20 --warmup 5 \
    --weights fp8 --output-projection mxfp8 --lm-head nvfp4 --kv fp8
  pixi run nsys stats --report cuda_gpu_kern_sum --force-export=true /tmp/trace.nsys-rep
  ```
- Export SQLite and analyze main-chain vs idle gaps vs side-stream `prefetch_l2_paced`:
  ```sh
  pixi run python3 scripts/gaps/gap_trace.py /tmp/trace.sqlite 20 --skip 5 --top 30
  ```
  (Note: `gap_trace.py` takes positional `<report.sqlite> <steps>`, NOT `--steps`.)

### Nsight Compute (`ncu`)
- For per-kernel SOL/occupancy/warp-stall summaries:
  ```sh
  flock /tmp/gpu.lock pixi run ncu --set full -k 'regex:my_kernel' --launch-count 3 \
    -o /tmp/prof target/release/bench ...
  pixi run ncu -i /tmp/prof.ncu-rep --page details --csv > /tmp/prof.csv
  pixi run python3 scripts/gaps/ncu_summary.py /tmp/prof.csv
  ```
- For cold-cache DRAM byte accounting with `scripts/gaps/ncu_bytes.py`, collect with `--cache-control all` and metrics `gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum`.

## 3. PDL Safety Audit (`scripts/pdl_audit.py`)

Any kernel launched with `KernelArgs::launch_pdl` MUST obey Blackwell Programmatic Dependent Launch ordering:
- No load from a buffer written by an earlier kernel may execute before `pdl_wait()` (`griddepcontrol.wait` / SASS `ACQBULK`).
- Never use `__ldg` / `ld.global.nc` (`.CONSTANT`) on buffers written earlier in the pass — `ptxas` may hoist `.CONSTANT` loads above `pdl_wait()`.
- Audit edited files directly (fast — compiles only the named `.cu` files):
  ```sh
  pixi run python3 scripts/pdl_audit.py megakernel draft norm spec
  ```
- If you add a new PDL kernel that legitimately preloads a host-written metadata buffer (e.g. `position`, `start`, `states`) before `pdl_wait()`, document why and add it to `READ_ONLY_PER_KERNEL` / `ADDRESS_TABLES` in `scripts/pdl_audit.py`.

## 4. Standard Benchmark & Quality Gate Commands

### Plain `B=1` Decode
```sh
# Default FP8
target/release/bench "$SIPHON_MODEL" --contexts 0,4096,32768,131072 --steps 200 \
  --weights fp8 --kv fp8

# Fast FP8 (MXFP8 W_o, NVFP4 LM head)
target/release/bench "$SIPHON_MODEL" --contexts 0,4096,32768,131072 --steps 200 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 --kv fp8

# Ultra (NVFP4 + 4-bit scales + NVFP4-G32 KV)
target/release/bench "$SIPHON_MODEL" --contexts 0,4096,32768,131072 --steps 200 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --mxfp8-experts nvfp4 --nvfp4-scales 4bit --kv nvfp4-g32
```

### Prefill
```sh
target/release/bench "$SIPHON_MODEL" --prefill 4096,16384,65536 --chunk 2560 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --prefill-dense fp8 --expert-activations fp8 --prefill-attention fp4 --kv nvfp4-g32
```

### Speculative Decoding (DFlash 2) & Verify Width Sweep
```sh
# Adaptive DFlash 2 greedy
target/release/bench "$SIPHON_MODEL" --prompt "$CAPTURE" --spec auto --steps 256 \
  --drafter "$SIPHON_DFLASH" --weights fp8 --output-projection mxfp8 --lm-head nvfp4 --kv fp8

# Per-width W=1..8 verify timing
target/release/bench "$SIPHON_MODEL" --prompt "$CAPTURE" --verify-widths \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --mxfp8-experts nvfp4 --nvfp4-scales 4bit --kv nvfp4-g32
```

### Quality Gates (`eval`)
```sh
# Plain decode gate
target/release/eval "$SIPHON_MODEL" "$CAPTURE" --weights fp8 --kv fp8

# Verify-8 gate
target/release/eval "$SIPHON_MODEL" "$CAPTURE" --weights fp8 --output-projection mxfp8 --kv fp8 --verify 8

# Prefill gate
target/release/eval "$SIPHON_MODEL" "$CAPTURE" --weights fp8 --output-projection mxfp8 \
  --prefill 2560 --prefill-dense fp8 --expert-activations fp8 --prefill-attention fp4 --kv nvfp4-g32
```

## 5. Blackwell (`sm_120a`) Architectural Lessons Learned

Avoid repeating experiments that hit hard hardware limits on RTX 5090 (170 SMs, `1,697.5 GB/s` empirical streaming DRAM ceiling):

- **Do not replace the `B=1` CUDA graph with a monolithic persistent `grid_barrier` megakernel.** Siphon's `B=1` graph already hides ~500–800 µs/step via Blackwell PDL weight preloading + concurrent 32-CTA side-stream `prefetch_l2_paced`. Persistent megakernels serialize PDL overlap and crush GEMV occupancy (`1` vs `6.3` CTAs/SM), running 1.7–2.2× slower (`4.2–5.4 ms` vs `2.5 ms`).
- **Keep `pdl_trigger()` timing asymmetric where needed:**
  - Triggering a huge downstream GEMV (e.g., 1,075-CTA QKV or `W_o`) before `pdl_wait()` can starve concurrent 32-CTA `prefetch_l2_paced` or contend with upstream attention; verify with A/B `bench` + `nsys`.
  - Small kernels (`moe_router`, 16 CTAs) benefit from early upstream `pdl_trigger()` so their weights preload before the producer finishes.
- **Verify `W=8` `expert_mlp_rows_nvfp4_s4_3` is already at ~99.1% empirical DRAM ceiling (`1,693 GB/s`),** and `moe_conv_residual_step_rows_2304` / `message_gate_rows` are already ~97.5% PDL-overlapped — fusing across those boundaries does not save wall time.
- **Keep `B=1` `W=1..8` verify bit-exact (`0.000e0` max diff):** always run `--test verify -- --ignored --test-threads=1` after touching any verify or attention-rows kernel.
