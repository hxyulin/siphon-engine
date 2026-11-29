# AGENTS.md — Siphon Engine

Concise operating rules and gotchas for coding agents working in this repository.
For CUDA kernel optimization, profiling (`nsys`/`ncu`/`ptxas`), and Blackwell/Ada benchmarking recipes, also read `.agents/skills/siphon-cuda-dev/SKILL.md`.

## 1. Workspace Layout & Exact Names

- `crates/siphon/` → package name is **`siphon-engine`** (NOT `siphon` — use `cargo test -p siphon-engine`).
- `crates/siphon-cuda/` → package **`siphon-cuda`** (Linux + CUDA only; stubbed on macOS).
  - Binaries: `bench`, `eval`, `parity`, `kvdiff`, `smallm` (NOT `siphon-bench`).
  - Kernels: `crates/siphon-cuda/kernels/*.cu`, compiled at build time by `crates/siphon-cuda/build.rs`.
- `crates/siphon-cli/` → package **`siphon-cli`**, binary **`siphon`**.
- `crates/siphon-mlx/` → package **`siphon-mlx`** (Apple Silicon backend).

## 2. Remote Linux/CUDA Host Workflow

Development often happens on macOS with builds/tests/benchmarks synced to a Linux GPU host.

- **Use `scripts/remote.sh`** (handles `rsync`, remote `fish` shells, `PATH`, `pixi run`, env forwarding, and optional `--lock <file>`):
  ```sh
  scripts/remote.sh [--no-sync] [--lock /tmp/gpu.lock] <host> <remote-dir> <cmd...>
  ```
- **If running manual `ssh` commands:**
  - Always pipe into **`ssh -o BatchMode=yes <host> 'bash -s' <<'EOF'`** — remote login shells may be `fish`, which breaks bash heredocs, `$'...'`, `$|`, and `${...}`.
  - Always put pixi/cargo on `PATH`: `export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"`.
  - Always invoke CUDA tools through **`pixi run`** (`pixi run cargo ...`, `pixi run nvcc ...`, `pixi run nsys ...`, `pixi run ncu ...`). Never assume `/usr/local/cuda/bin` or global `nsys`/`nvcc` exists on `PATH`.
  - `cuobjdump` is not in `pixi.toml`; run it via `pixi exec --spec cuda-cuobjdump=13.5 cuobjdump ...` (matching CUDA 13.5).
- **Never copy or symlink `.pixi/` between directories.** Pixi environments are non-relocatable (`the environment directory has moved`). Always exclude `.pixi`, `/target`, `/target-sm89`, and `/.git` when `rsync`ing.
- **Remote synced directories have no `.git`.** Run all `git` commands locally, never on the remote synced copy.
- **Serialize GPU workloads** with `flock /tmp/gpu.lock ...` when multiple agents or jobs share a GPU.

## 3. Running Tests Without OOM or Silent Skips

- **Always pass `-- --test-threads=1` for GPU checkpoint/model tests** (`megakernel`, `verify`, `batch`, `spec_tree`, `draft_batch`, `prefix`, `determinism`, etc.). Running multiple model-loading tests in parallel exhausts 32 GB VRAM (`CUDA_ERROR_OUT_OF_MEMORY`).
- **Checkpoint tests are `#[ignore]`** and require `-- --ignored --test-threads=1` plus environment variables:
  - `SIPHON_MODEL`: Inkling 2 Mini checkpoint directory
  - `SIPHON_DFLASH`: DFlash 2 drafter directory (optional for non-spec tests)
  - `SIPHON_CAPTURE`: reference `.safetensors` capture path (default looks in `reference/out/`)
  - `SIPHON_TAPS` / `SIPHON_DSPARK_REF` / `SIPHON_DFLASH_REF`: required by specialized parity tests
- Example:
  ```sh
  SIPHON_MODEL="$MODEL" SIPHON_DFLASH="$DFLASH" \
    pixi run cargo test --release -p siphon-cuda --test verify -- --ignored --test-threads=1
  ```

## 4. Mandatory Verification Gates

Run all applicable gates before committing or reporting completion:

1. **Formatting:** `cargo fmt --all -- --check` (enforced by `prek` pre-commit hook).
2. **Clippy (`-D warnings`):**
   - Local: `cargo clippy --workspace --all-targets -- -D warnings`
   - Linux/CUDA: `pixi run cargo clippy --workspace --all-targets -- -D warnings`
   - Repo uses `clippy::pedantic`; prefer `#[expect(clippy::..., reason = "...")]` over `#[allow(...)]`.
3. **`sm_89` (RTX 4090) zero-warning compile check** whenever touching `crates/siphon-cuda`:
   ```sh
   SIPHON_CUDA_ARCH=sm_89 CARGO_TARGET_DIR=target-sm89 \
     pixi run cargo check --workspace --all-targets
   ```
   - Use a separate `CARGO_TARGET_DIR=target-sm89` so you do not overwrite `sm_120a` artifacts.
   - Guard Blackwell-only PTX (block-scaled MMA, TMA, cluster ops) with `#if !SIPHON_SM89` in `.cu` and `#[cfg(not(sm89))]` / `!cfg!(sm89)` in Rust.
   - Note: `sm_120a` (not `sm_120`) is required for Blackwell block-scaled MMA (`mxf4nvf4`, `mxf8f6f4`).
4. **PDL SASS audit** whenever touching CUDA kernels launched with `launch_pdl`:
   ```sh
   pixi run python3 scripts/pdl_audit.py <file_stem_or_kernel_name>...
   ```
   - Accepts `.cu` file stems/names (e.g. `megakernel draft norm`) or exact kernel names.
   - Exits non-zero if a filter matches 0 kernels or any checked kernel fails.
5. **Commit conventions:** `prek` enforces Conventional Commits (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`).
6. **Dirty-worktree hygiene:** Never run blind `git checkout -- <file>` on files that may contain pre-existing unstaged edits from outside your task; check `git diff` first.

## 5. `bench` and `eval` CLI Quick Reference

Both binaries support `-h` / `--help` to print all flags. Common pitfalls:

- **Positional `<model-dir>`** (NOT `--model <dir>`).
- **KV formats:** `--kv bf16|fp8|nvfp4|nvfp4-all|nvfp4-g32|nvfp4-g32-all|mixed` (NOT `--kv fp4`).
- **Prefill chunk flag:** `--chunk N` (NOT `--prefill-chunk`).
- **Drafter path flag:** `--drafter <dir>` (NOT `--draft-dir`).
- **`--spec` and `--verify-widths` require `--prompt <capture.safetensors>`.**
- **DFlash 2 drafter requires `--passes 3`** (default) because its tap visits `[5, 23, 41]` assume 48 visits; `--passes 1` will error.
- **Max fixed spec drafts:** `--spec 7` (1 anchor + 7 drafts = `VERIFY_ROWS = 8`), or `--spec auto`.
- **Disable `B=1` fused megakernel path for A/B comparison:** `SIPHON_NO_MEGAKERNEL=1`.
