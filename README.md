# Siphon

Siphon runs Qwen4-35B-A3B NVFP4 on a single RTX 5090. It fits a **1,048,576-token context in 32 GiB VRAM**, reaches **2,820 tok/s** lossless single-stream decode (adaptive MTP + 3-tier prompt lookup), prefills at **46.3K tok/s** (4K) / **36.0K tok/s** (128K) via Blackwell TMA Stream-K NVFP4 Tensor Cores, and reaches **12,040 tok/s** (novel math) / **13,368 tok/s** (edit) with batched speculative decoding (`8,331 tok/s` at 2M aggregate Host-KV context). With 128 GB of system RAM, pinned FP8 KV raises planned concurrent capacity to **about 8.4 million tokens**.

> **Interactive Engineering Deep Dive:** [12,000 tok/s and 2M-Token Context for Qwen4-35B-A3B on a Single RTX 5090](https://hxyulin.github.io/siphon-engine/) — interactive step-through kernel diagrams, live VRAM/Host-RAM planner, benchmark explorer, and GDN mantissa decay simulator (source in [`site/`](site/)).

![Siphon Qwen4-35B-A3B showcase on one RTX 5090](docs/img/siphon-qwen4-showcase.svg)

[![License MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange?logo=rust)](https://www.rust-lang.org)
[![CUDA 13.5](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Image build](https://github.com/hxyulin/siphon-engine/actions/workflows/image.yml/badge.svg)](https://github.com/hxyulin/siphon-engine/actions/workflows/image.yml)

- A native Rust and handwritten CUDA runtime with Blackwell (`sm_120a`) and Ada (`sm_89`) kernels. On Linux it runs without Python, PyTorch, vLLM, or TensorRT-LLM. The reported Qwen4 checkpoint load took under seven seconds.
- Lossless speculative decoding with bundled MTP and adaptive prompt lookup, plus support for external DFlash 2 drafters. Qwen4 parity runs matched plain decode token for token in greedy mode and with coupled sampling at temperature 0.7.
- `siphon serve` exposes OpenAI-compatible and Anthropic-compatible APIs with continuous batching, tool calling, multimodal image/video (`--vision`), host-RAM prefix caching, and batched MTP speculative decoding (`--preset balanced|throughput|latency|low-vram`). Siphon also serves Inkling 2 Mini on CUDA and Apple Silicon (MLX).

## CUDA performance

Qwen4-35B-A3B NVFP4 on one RTX 5090 (32 GiB VRAM, 128 GB system RAM). Measured with `siphon bench` using `--weights nvfp4 --kv fp8 --gdn-state fp16 --lm-head nvfp4` unless noted.

| Workload | Throughput |
| --- | ---: |
| Plain single-stream decode | 505.4 tok/s (1.98 ms/tok) |
| Plain decode, 1M GPU KV capacity reserved, short prompt | 503.2 tok/s (0.30 GiB VRAM free) |
| Adaptive MTP, novel code / unit tests | 928.7 / 937.2 tok/s |
| Adaptive MTP, math reasoning | 1,024.9 tok/s |
| Adaptive MTP and 3-tier prompt lookup (`w=32`), code edit / proofreading | 2,781.3 / 2,828.3 tok/s |
| Prefill, NVFP4 TMA Stream-K, 4K / 32K / 128K | 46,335 / 40,639 / 36,004 tok/s |
| Batched decode, 128 streams, GPU KV (4K/stream) | 6,845 tok/s aggregate (53.5 tok/s/stream) |
| Batched decode, 128 streams, host KV (16K/stream, 2.1M total) | 4,814 tok/s aggregate (37.6 tok/s/stream) |
| **GPQA Diamond accuracy (`siphon serve`, 198 Q, `B=64`, `nvfp4-host` KV, FP8 dense, MTP `K=3`, 64K cap)** | **`175/198` (88.38%) vs. 86.9% published** (`0` loops, `526.6 tok/s` agg) |

See the [Qwen4 guide](docs/qwen4.md) for all workloads, accuracy evaluation vs. reference, memory estimates, and serving presets.

## Quick start

Download a prebuilt binary from [GitHub Releases](https://github.com/hxyulin/siphon-engine/releases) (no CUDA Toolkit required, only the NVIDIA driver), install via `cargo install siphon-cli` (with CUDA 13.5 `nvcc`), or build from the repository root with Rust, `pixi`, and `hf`. Set `QWEN4_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4"` in your shell for the checkpoint download. [Installation and download details](docs/install.md#qwen4-on-linux).

### Single user, 1M context with MTP

This runs the unified `siphon` binary (`siphon bench` for quick benchmarks, or `siphon serve` for an HTTP server) with adaptive MTP and 1,048,576 positions reserved using pinned host KV.

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$QWEN4_MODEL_DIR"
pixi run cargo build --release -p siphon-cli
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8-host --gdn-state fp16 --streams 1 --context 1048576
```

### Multi-stream HTTP server (up to 128 streams)

This starts a local OpenAI + Anthropic-compatible server with 128 concurrent streams (4,096 positions each on GPU KV). For longer per-stream contexts, use the [16-stream 512K host-offload preset](docs/qwen4.md#16-stream-512k-host-offload-server).

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$QWEN4_MODEL_DIR"
pixi run cargo build --release -p siphon-cli
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --streams 128 --context 4096 --draft off --queue 128
```

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 2 + 2?"}],"reasoning_effort":"none","max_tokens":32}'
```

## Inkling 2 Mini

Download the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and set `MODEL_DIR` to its local directory.

| Platform | Backend |
| --- | --- |
| Linux with Blackwell (`sm_120a`, RTX 50-series / RTX PRO Blackwell) or Ada (`sm_89`, RTX 40-series) | CUDA with speculative decoding, batching, prefix caching, host expert offloading (12–16 GB GPUs), and image inputs |
| Apple Silicon macOS | MLX-LM baseline for one text request at a time |

| GPU | Speculative code<br>Greedy / sampled | Prefill<br>4K prompt | Batched decode<br>32 streams | Single-stream context<br>NVFP4 KV |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 885 / 715 tok/s | 34,316 tok/s | 2,145 tok/s | 1,048,576 |
| RTX PRO 6000 Blackwell | 883 / 706 tok/s | 36,053 tok/s | 2,176 tok/s | 1,048,576 |
| RTX 4090 | 601 / 446 tok/s | 15,608 tok/s | 1,480 tok/s | 1,048,576 |

Sampled decode uses temperature 0.8 and lossless speculation. Batched decode reports aggregate throughput. Configurations and longer-context results are in the [CUDA benchmarks](docs/performance.md#supported-gpus).

### Linux with CUDA

Install a CUDA 13.5-compatible driver and [pixi](https://pixi.sh). Run the commands below from the repository root.

```sh
pixi run cargo build --release -p siphon-cli
target/release/siphon serve "$MODEL_DIR"
```

The build auto-detects the local GPU architecture (`sm_120a` on RTX 50-series, `sm_89` on RTX 40-series, and portable clusters on non-GB202 Blackwell cards such as RTX 5080 / 5070 Ti). When cross-compiling or building in a container without a GPU attached, pass `SIPHON_CUDA_ARCH=sm_89` (for Ada) or `SIPHON_CLUSTER16=0` (for non-GB202 Blackwell). See [installation](docs/install.md#linux-with-cuda) for Docker and source builds.

### Apple Silicon

Install [uv](https://docs.astral.sh/uv/) to set up the MLX runtime.

```sh
uv sync --project reference --locked
export SIPHON_MLX_PYTHON="$PWD/reference/.venv/bin/python"
cargo run --release -p siphon-cli -- serve "$MODEL_DIR"
```

### Send a request

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 2 + 2?"}],"reasoning_effort":"none","max_tokens":32}'
```

## Documentation

- [Qwen4-35B-A3B](docs/qwen4.md) covers architecture, benchmarks, memory planning, and deployment presets.
- [Installation and CLI](docs/install.md) covers builds, the memory planner, and shell completions.
- [Server reference](docs/server.md) and [client setup](docs/clients.md) cover API routes and configuration.
- [GPU recipes](docs/recipes.md) and [performance results](docs/performance.md) cover CUDA tuning and measured throughput.
- [Engine internals](docs/engine.md) covers architecture, [batching](docs/batching.md), and [vision](docs/vision.md).
- [Conversation archives](docs/archives.md) covers optional JSONL deduplication and compression.

## Development

Install [prek](https://prek.j178.dev/) and run `prek install` to enable the pre-commit and Conventional Commits hooks. If a hook fixes whitespace or line endings, stage the fixes before retrying the commit.

The hooks check formatting on changed Rust files and type-check all workspace targets and features for the host when Rust sources or Cargo inputs change. Run `prek run --all-files` to audit all files or `prek run --stage manual cargo-fmt` to audit workspace formatting alone. On Linux, use `pixi run git commit` or `pixi run prek run --all-files` to put the CUDA toolkit on the hook's path.

## License

Licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Contributions are dual licensed under the same terms unless you state otherwise.
