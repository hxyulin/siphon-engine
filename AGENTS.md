# AGENTS.md
## Remote Linux/CUDA Host Workflow

Development often happens on macOS with builds/tests/benchmarks synced to a Linux GPU host.

- **Default to the main checkout on the remote host** when working independently. Use a separate worktree only when the user asks.
- **Use `scripts/remote.sh`** (handles `rsync`, remote `fish` shells, `PATH`, `pixi run`, env forwarding, and optional `--lock <file>`):
  ```sh
  scripts/remote.sh [--checkout | --no-sync] [--lock /tmp/gpu.lock] <host> <remote-dir> <cmd...>
  ```
- **If running manual `ssh` commands:**
  - Always pipe into **`ssh -o BatchMode=yes <host> 'bash -s' <<'EOF'`** — remote login shells may be `fish`, which breaks bash heredocs, `$'...'`, `$|`, and `${...}`.
  - Always put pixi/cargo on `PATH`: `export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"`.
  - Always invoke CUDA tools through **`pixi run`** (`pixi run cargo ...`, `pixi run nvcc ...`, `pixi run nsys ...`, `pixi run ncu ...`). Never assume `/usr/local/cuda/bin` or global `nsys`/`nvcc` exists on `PATH`.
  - `cuobjdump` is not in `pixi.toml`; run it via `pixi exec --spec cuda-cuobjdump=13.5 cuobjdump ...` (matching CUDA 13.5).
- **Never copy or symlink `.pixi/` between directories.** Pixi environments are non-relocatable (`the environment directory has moved`). Always exclude `.pixi`, `/target`, `/target-sm89`, `/target-c0`, and `/.git` when `rsync`ing.
- **Use `--checkout` for real remote Git worktrees.** By default the script syncs local edits into a dedicated mirror directory. Give each local worktree its own mirror and keep benchmark artifacts outside it because the mirror uses `rsync --delete`. `--no-sync` reuses an existing mirror.
- **Serialize GPU workloads** with `flock /tmp/gpu.lock ...` when multiple agents or jobs share a GPU.

## Running Tests Without OOM or Silent Skips

- **Always pass `-- --test-threads=1` for GPU checkpoint/model tests** (`megakernel`, `verify`, `batch`, `spec_tree`, `draft_batch`, `prefix`, `determinism`, etc.). Running multiple model-loading tests in parallel exhausts 32 GB VRAM (`CUDA_ERROR_OUT_OF_MEMORY`).
- **Checkpoint tests are `#[ignore]`** and require `-- --ignored --test-threads=1` plus environment variables:
  - `SIPHON_MODEL`: Inkling 2 Mini checkpoint directory
  - `SIPHON_DFLASH`: DFlash 2 drafter directory (optional for non-spec tests)
  - `SIPHON_CAPTURE`: reference `.safetensors` capture path (default looks in `reference/out/`)
  - `SIPHON_TAPS` / `SIPHON_DSPARK_REF` / `SIPHON_DFLASH_REF`: required by specialized parity tests
- Example:
  ```sh
  SIPHON_MODEL="$MODEL" SIPHON_DFLASH="$DFLASH" \
    pixi run cargo test --release -p siphon-runtime --test verify -- --ignored --test-threads=1
  ```

## Mandatory Verification Gates

Run all applicable gates before committing or reporting completion:

1. **Formatting:** `cargo fmt --all -- --check` (enforced by `prek` pre-commit hook).
2. **Clippy (`-D warnings`):**
   - Local: `cargo clippy --workspace --all-targets -- -D warnings`
   - Linux/CUDA (check all 3 targets when touching kernels or `siphon-runtime`):
     - `pixi run cargo clippy --workspace --all-targets -- -D warnings` (`sm_120a`)
     - `SIPHON_CUDA_ARCH=sm_89 CARGO_TARGET_DIR=target-sm89 pixi run cargo clippy --workspace --all-targets -- -D warnings`
     - `SIPHON_CLUSTER16=0 CARGO_TARGET_DIR=target-c0 pixi run cargo clippy --workspace --all-targets -- -D warnings`
   - Repo uses `clippy::pedantic`; prefer `#[expect(clippy::..., reason = "...")]` over `#[allow(...)]`.
3. **Commit conventions:** `prek` enforces Conventional Commits (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`).
4. **Dirty-worktree hygiene:** Never run blind `git checkout -- <file>` on files that may contain pre-existing unstaged edits from outside your task; check `git diff` first.
