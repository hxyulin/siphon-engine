# Contributing to Siphon

Thank you for contributing to **Siphon**! Siphon is a generic, native Rust LLM inference engine powered by [**Laminar**](https://github.com/hxyulin/laminar) with zero handwritten `.cu` / `.metal` / `.comp` kernel files.

## Architectural Guidelines

- **Generic-first**: Add new model architectures declaratively in `DecoderArchSpec` + `GenericDecoderEngine<B>` using canonical `laminar_*` ops rather than per-model engine silos or model-specific kernel aliases.
- **Zero default Vulkan/Keel bloat**: Keep default `siphon-runtime` builds free of `ash` and `keel` (`cargo tree -p siphon-runtime | grep -cE '\b(ash|keel)\b'` must remain `0`).
- **Modular code**: Keep source files focused and under ~1,500 lines; place new subsystems in dedicated submodules.
- **Clean lints**: Use `#[expect(clippy::..., reason = "...")]` instead of `#[allow(...)]`; CI enforces `cargo clippy --workspace --all-targets -- -D warnings`.

## 3-Tier Verification & Proof System

Siphon + Laminar use a fast, layered **3-Tier Verification & Proof System** so contributors get deterministic correctness and regression coverage in seconds without downloading multi-GB checkpoints on every edit.

| Tier | Scope | What It Proves | Typical Runtime | When to Run |
| --- | --- | --- | ---: | --- |
| **Tier 1: Kernel Proof** *(Laminar)* | `laminar prove` + per-kernel `perf_ledger.<target>.json` | Out-of-bounds guard canaries, FP64 oracle numerical parity, PTX/SASS 0-spill & PDL audit, and per-kernel latency regression gate | ~5–10 s | Any `.lam` kernel, schedule, or Laminar bump |
| **Tier 2: Mini-Model Simulator & CLI/HTTP E2E** *(Siphon)* | `e2e_simulator` + `e2e_cli_serve` (zero checkpoints) | Real `config.json` + `model.safetensors` loading across Qwen 3, Gemma 3 (SWA+Global+softcap), Muse Glimmer NVFP4 + DFlash-2, and Nemotron-H (Mamba-2+MoE); `RustCpu == Metal/CUDA/Vulkan` parity; prefix-cache restore + negative control; multi-slot batch isolation; rollback integrity; live `siphon bench` and `siphon serve` HTTP/SSE | <15 s | **Every PR and local edit** |
| **Tier 3: Full-Checkpoint Release Gate** | `#[ignore]` integration suites (`prefix`, `images`, `prefill`, `verify`, `batch`, `spec`) | Real production multi-GB checkpoint parity, long-context KV spill, vision, and speculative acceptance on target GPUs | Minutes | Release/milestone boundaries, or when changing quantization, KV cache, attention, or long-context paths |

### Running Tier 2 Locally (Fast Default Gate)

No external checkpoints or downloads are required:

```sh
# Formatting & dependency hygiene
cargo fmt --all -- --check
test "$(cargo tree -p siphon-runtime | grep -cE '\b(ash|keel)\b' || true)" -eq 0

# Workspace Clippy (-D warnings, pedantic)
cargo clippy --workspace --all-targets -- -D warnings

# Tier 2a: Mini-Model Simulator (CPU + native GPU when available)
cargo test --release -p siphon-runtime --test e2e_simulator -- --test-threads=1

# Tier 2b: Real CLI (`siphon bench`) + HTTP/SSE (`siphon serve`) E2E
cargo test --release -p siphon-cli --test e2e_cli_serve -- --test-threads=1
```

On Apple Silicon macOS machines using `keel-lock`, wrap heavy Cargo builds/tests with `~/.local/bin/keel-lock -s siphon-verify -- ...`. On Linux CUDA hosts, invoke Cargo through `pixi run` and serialize GPU tests with `flock /tmp/gpu.lock`.

### Running Tier 3 (Full-Checkpoint Gate)

Checkpoint tests are marked `#[ignore]` and require `SIPHON_MODEL` (plus optional `SIPHON_DFLASH`, `SIPHON_CAPTURE`, `SIPHON_TAPS`):

```sh
SIPHON_MODEL="$MODEL" SIPHON_DFLASH="$DFLASH" \
  pixi run cargo test --release -p siphon-runtime \
    --test prefix --test images --test prefill --test verify --test batch --test spec \
    -- --ignored --test-threads=1
```

## Pre-Commit Hooks & Commit Style

Install [prek](https://prek.j178.dev/) and run `prek install`. Siphon enforces **Conventional Commits** (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`) and `cargo fmt --all -- --check`.

See [`AGENTS.md`](AGENTS.md) for host-specific CUDA (`sm_120a`, `sm_89`, `c0`), Vulkan, and Metal verification matrices.
