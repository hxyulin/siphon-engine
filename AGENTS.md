# AGENTS.md — Siphon Engine

**Siphon** is a generic, high-performance native Rust LLM inference engine powered by [**Laminar**](https://github.com/hxyulin/laminar) across NVIDIA CUDA (`sm_120a`, `sm_121a`, `sm_89`, `sm_86`, `sm_80`), Apple Metal (`Metal 4` Neural Accelerators + `MSL 3.1`), Vulkan 1.3/1.4 (`--features vulkan`), and pure-Rust CPU (`RustCpuRuntime`).

## Architectural Boundary vs. Laminar (`/Users/hxyulin/dev/projects/laminar`)

- **Laminar owns**: `.lam` tile-schedule DSL, `BlockIr` + 4-pass memory-model verifier, canonical `stdlib/core_ops.lam` & `stdlib/mistral5.lam`, multi-backend codegen (CUDA / Metal / Vulkan / Level Zero / pure-Rust CPU / opt-in Keel JIT), `laminar audit` (PTX + SASS spill & PDL audit), and `laminar verify` (FP64 oracle parity).
- **Siphon owns**: Zero handwritten `.cu`/`.metal`/`.comp` files. Siphon owns declarative model specs (`DecoderArchSpec`), generic safetensors weight loading (`ShardIndex`, `DeviceAllocator`, `WeightNameScheme`), `GenericDecoderEngine<B: DecoderBackend>`, KV/GDN/Mamba-2 cache & prefix-snapshot pools, continuous batching, speculative decoding (MTP / DFlash-2 / prompt lookup), multi-device parallelism (PP / LAN TCP / TP / DP), and OpenAI/Anthropic/Responses HTTP serving.
- **Generic-first rule**: New model architectures belong in `DecoderArchSpec` + `GenericDecoderEngine<B>` using canonical `laminar_*` ops — never introduce model-specific kernel aliases (`mg_*`, `ml5_*`, `nemotron_*`) or per-model engine silos.
- **Zero default Vulkan/Keel bloat**: Keep `siphon-runtime` default builds 100% `ash`-free and `keel`-free (`cargo tree -p siphon-runtime | grep -cE '\b(ash|keel)\b'` must remain `0`; `laminar-runtime` stays `default-features = false` in workspace `Cargo.toml`).

---

## Host & Locking Protocols

### Local macOS (`Axiom`, Apple M5 Max — 128 GiB Unified)
Wrap heavy Cargo builds, Clippy, and tests with `~/.local/bin/keel-lock`:
- Shared lock for builds / Clippy / tests:
  ```sh
  ~/.local/bin/keel-lock -s siphon-<label> -- cargo test --release --workspace
  ```
- Exclusive lock for timed macOS Metal/CPU benchmarks:
  ```sh
  ~/.local/bin/keel-lock -x siphon-<label> -- target/release/siphon bench ...
  ```
- Edits, `cargo fmt`, and light reads run unlocked.

### Remote Linux/CUDA GPU Host (`hxyulin_talos` — RTX 5090 `sm_120a`, 32 GB VRAM, Vulkan 1.4)
- **Use `scripts/remote.sh`** (handles `rsync`, remote `fish` shells, `PATH`, `pixi run`, env forwarding, and optional `--lock <file>`):
  ```sh
  scripts/remote.sh [--checkout | --no-sync] [--lock /tmp/gpu.lock] <host> <remote-dir> <cmd...>
  ```
- **If running manual `ssh` commands**:
  - Always pipe into **`ssh -o BatchMode=yes <host> 'bash -s' <<'EOF'`** — remote login shells may be `fish`.
  - Always put pixi/cargo on `PATH`: `export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"`.
  - Invoke CUDA tools through **`pixi run`** (`pixi run cargo ...`, `pixi run nvcc ...`, `pixi run nsys ...`, `pixi run ncu ...`).
  - `cuobjdump` runs via `pixi exec --spec cuda-cuobjdump=13.5 cuobjdump ...`.
- **Never copy or symlink `.pixi/` between directories.** Always exclude `.pixi`, `/target`, `/target-sm89`, `/target-c0`, and `/.git` when syncing.
- **Serialize live GPU workloads** with `flock /tmp/gpu.lock ...` and always pass `-- --test-threads=1` for GPU tests so parallel model loads do not OOM 32 GB VRAM.
- **Do NOT disturb `herkules_rtx4090`** unless explicitly asked (it runs a persistent production `siphon` service).

---

## 3-Tier Verification & Proof System

Siphon + Laminar use a layered **3-Tier Verification & Proof System** (see also [`CONTRIBUTING.md`](CONTRIBUTING.md)):

- **Tier 1 — Laminar Kernel Proof (~5–10 s, in `laminar`)**:
  - `laminar prove` + per-kernel `perf_ledger.<target>.json`: guard canaries (OOB detection), FP64 oracle numerical parity, PTX/SASS 0-spill & PDL audit, and latency regression gate.
- **Tier 2 — Siphon Mini-Model Simulator & Real CLI/HTTP E2E (<15 s, zero multi-GB checkpoints)**:
  - Exercises real on-disk `config.json` + `model.safetensors` loading (`DecoderArchSpec` + `ShardIndex` + `GenericDecoderEngine`) across Qwen 3 (Dense GQA + QK-Norm), Gemma 3 (SWA + Global + softcap), Muse Glimmer NVFP4 + DFlash-2, and Nemotron-H (Mamba-2 + ReLU² MoE) with multi-backend parity vs `RustCpuRuntime`, prefix-cache restore + negative control, multi-slot batch isolation, rollback integrity, and live `siphon bench` + `siphon serve` HTTP/SSE:
  ```sh
  cargo test --release -p siphon-runtime --test e2e_simulator -- --test-threads=1
  cargo test --release -p siphon-cli --test e2e_cli_serve -- --test-threads=1
  ```
  - Full unit + synthetic parity across all features (including Vulkan when enabled):
  ```sh
  cargo test --release -p siphon-runtime --features vulkan --lib -- --test-threads=1
  ```
- **Tier 3 — Full-Checkpoint Release Gate (`#[ignore]`, multi-GB checkpoints)**:
  - Run at release/milestone boundaries or when changing quantization, KV cache, attention, or long-context paths (`prefix`, `images`, `prefill`, `verify`, `batch`, `spec` with `-- --ignored --test-threads=1` plus `SIPHON_MODEL`, optional `SIPHON_DFLASH`, `SIPHON_CAPTURE`, `SIPHON_TAPS`, `SIPHON_DSPARK_REF`, `SIPHON_DFLASH_REF`):
  ```sh
  SIPHON_MODEL="$MODEL" SIPHON_DFLASH="$DFLASH" \
    pixi run cargo test --release -p siphon-runtime --test verify -- --ignored --test-threads=1
  ```

---

## Mandatory Verification Gates

### Fast Iteration vs. Final Push Gate & Token/Turn Efficiency
To avoid redundant full-workspace rebuilds, multi-SSH roundtrips, and high input/output token burn during development:
- **Minimize Cargo turns & compile time**: During edits, use `cargo check -p <crate> --tests` (fast typecheck, no codegen) and targeted unit tests (`cargo test --release -p <crate> --lib <filter>`). For verification, chain `cargo fmt --all -- --check && cargo clippy ... && cargo test ...` into a single `keel-lock` invocation instead of separate turns.
- **Batch remote Talos work into ONE SSH script**: `rsync` once, then run all Linux/CUDA checks (`clippy`, `sm_89`, `c0`, `flock /tmp/gpu.lock` tests, live benchmarks) inside a single `ssh -o BatchMode=yes hxyulin_talos 'bash -s' <<'EOF'` script (never 5–10 separate `scripts/remote.sh` turns).
- **Keep files small & modular (<= ~1,500 lines) to save read/write tokens**: Do NOT append new features into giant monoliths (`dsv41/cuda.rs`, `dsv41_eval.rs`, `absvq.rs`, `model/prefill.rs`). Put new subsystems in focused submodules (e.g. `dsv41/<feature>.rs`), locate symbols with `rg -n` before reading only tight `StartLine`/`EndLine` slices with `read_file`, and batch multiple hunks per file into one `edit_file(Edits=[...])` call.
- **Reuse active subagents** via follow-up messages when iterating on the same module, and keep scopes focused (3–5 tightly-coupled items).
- **Final push / release gate (once before pushing)**: run the full matrix below.

Run all applicable gates before committing or reporting completion:

1. **Formatting & Dependency Hygiene**:
   ```sh
   cargo fmt --all -- --check
   test "$(cargo tree -p siphon-runtime | grep -cE '\b(ash|keel)\b' || true)" -eq 0
   ```
2. **Clippy (`-D warnings`, `clippy::pedantic`)** — prefer `#[expect(clippy::..., reason = "...")]` over `#[allow(...)]`:
   - Local macOS:
     ```sh
     ~/.local/bin/keel-lock -s siphon-verify -- cargo clippy --workspace --all-targets -- -D warnings
     ~/.local/bin/keel-lock -s siphon-verify -- cargo clippy -p siphon-runtime --features vulkan --all-targets -- -D warnings
     ```
   - Linux/CUDA (check all 4 targets when touching `siphon-kernels`, `siphon-runtime`, or `siphon-cli`):
     - `pixi run cargo clippy --workspace --all-targets -- -D warnings` (`sm_120a`)
     - `pixi run cargo clippy -p siphon-runtime --features vulkan --all-targets -- -D warnings` (`sm_120a + vulkan`)
     - `SIPHON_CUDA_ARCH=sm_89 CARGO_TARGET_DIR=target-sm89 pixi run cargo clippy --workspace --all-targets -- -D warnings`
     - `SIPHON_CLUSTER16=0 CARGO_TARGET_DIR=target-c0 pixi run cargo clippy --workspace --all-targets -- -D warnings`
3. **Tests**:
   - Local macOS: `cargo test --release --workspace` + `cargo test --release -p siphon-runtime --features vulkan --lib`
   - Linux/CUDA (when touching CUDA/Vulkan runtime or bumping Laminar): `flock /tmp/gpu.lock pixi run cargo test --release -p siphon-runtime --features vulkan --lib -- --test-threads=1`, then the kernel and op integration suites, which `--lib` skips (about 2 min, no checkpoint; `linear_fp8` takes 5.5 min more, so run it when touching FP8 products):
     ```sh
     flock /tmp/gpu.lock pixi run cargo test --release -p siphon-runtime --features vulkan \
       $(ls crates/siphon-runtime/tests/*.rs | grep -v linear_fp8 | sed 's|.*/\(.*\)\.rs|--test \1|') \
       -- --test-threads=1
     ```
   - Checkpoint suites (when touching prefill, the prefix cache or speculation): `prefix`, `images`, `prefill`, `verify`, `batch` and `spec` with `-- --ignored`, as under [3-Tier Verification & Proof System](#3-tier-verification--proof-system).
4. **Commit conventions & dirty-worktree hygiene**:
   - `prek` enforces Conventional Commits (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`) and `cargo fmt --all -- --check`.
   - Never run blind `git checkout -- <file>` on files that may contain pre-existing edits; check `git diff` first.
