# Siphon

Siphon is a native Rust inference engine for dense and hybrid Mixture-of-Experts models (**Muse Glimmer 1.5 30B + DFlash-2**, **Qwen4-35B-A3B** in `NVFP4` and `HINT4XL`, **Mistral 5 / NemoChonk-Nano-95B-A7B**, and **Inkling 2 Mini**). Built on [Laminar](https://github.com/hxyulin/laminar), 100% of device kernels are emitted from Laminar descriptors and **JIT-compiled & cached on demand by default** (zero handwritten `.cu`/`.metal` files and zero embedded GPU binaries, with optional relocatable `--kernels` packs and `--features aot-embed`). It runs natively on **Blackwell (`sm_120a`)**, **Ada (`sm_89`)**, and **Ampere (`sm_86` RTX 3090 / `sm_80` A100)** via in-process `libnvrtc` JIT with zero cuBLAS fallback, and natively on **Apple Silicon Metal** (**Metal 4 Neural Accelerators** on M5+ with automatic MSL 3.1 fallback on M1–M4) on macOS with zero Python/PyTorch/MLX runtime.

> **Interactive Engineering Deep Dive:** [12,000 tok/s and 2M-Token Context for Qwen4-35B-A3B on a Single RTX 5090](https://hxyulin.github.io/siphon-engine/) — step-through kernel diagrams, live VRAM/Host-RAM planner, benchmark explorer, and GDN decay simulator (source in [`site/`](site/)).

[![License MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange?logo=rust)](https://www.rust-lang.org)
[![CUDA 13.5](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Image build](https://github.com/hxyulin/siphon-engine/actions/workflows/image.yml/badge.svg)](https://github.com/hxyulin/siphon-engine/actions/workflows/image.yml)

- **Native multi-arch CUDA (`sm_120a`, `sm_89`, `sm_86`, `sm_80`):** Blackwell warp-specialized TMA Stream-K NVFP4 Tensor Cores, Ada FP8/INT8 Tensor Cores, and Ampere native INT8 Tensor Cores + 0-ULP branchless 4-instruction E4M3 decode (achieving **98.2% of RTX 4090 plain decode** on an RTX 3090).
- **100% resident on 24 GB GPUs — choice of `NVFP4` or near-FP8 `HINT4XL`:** `NVFP4` delivers peak decode (`505 tok/s` on 5090, `224 tok/s` on 3090) and fits a **1,048,576-token GPU KV context** on a single 32 GB RTX 5090 (`8.4M` tokens with 128 GB pinned host RAM). [`HINT4XL`](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4XL) runs 4.625-bpw LUT experts on full-rate **INT8 Tensor Cores** + fused `dp4a`, reaching **near-FP8 quality** (`0.0351` mean KL vs. `0.0322` 8-bit FP8 — **26–31% lower KL** than NVFP4) and **+36.7% faster 4K prefill than NVFP4 on RTX 3090**.
- **Lossless speculative decoding:** Bundled adaptive MTP + 3-tier prompt lookup (`w = 32`, up to **2,828 tok/s** on edit workloads) and external DFlash 2 drafters, verified bit-exact in greedy and coupled sampling.
- **Production HTTP server (`siphon serve`):** OpenAI-compatible and Anthropic-compatible APIs, continuous batching (up to 128 streams), batched MTP (`K = 3`), host-RAM prefix caching, tool calling, multimodal image/video (`--vision`), and presets (`--preset balanced|throughput|latency|low-vram`).

## Qwen4-35B-A3B benchmarks

All runs below are 100% resident in VRAM (zero expert offload) with `kv=fp8`, `gdn-state=fp16`.

### Cross-GPU summary (`siphon bench`, `B = 1`)

| GPU & Arch | Checkpoint / Config | Pool VRAM | 4K Prefill | Plain Decode | Adaptive MTP |
| --- | --- | ---: | ---: | ---: | ---: |
| **RTX 5090** (`sm_120a`, 32 GB) | `NVFP4` TMA (`nvfp4` head) | 18.29 GiB | **46,335 tok/s** | **532.9 tok/s** (`1.88 ms`) | **929–2,828 tok/s** |
| **RTX 5090** (`sm_120a`, 32 GB) | `HINT4XL` (`dp4a`, near-FP8) | 19.53 GiB | 39,583 tok/s | 395.9 tok/s (`2.53 ms`) | — |
| **RTX 4090** (`sm_89`, 24 GB) | `NVFP4` (`fp8` dense) | 19.07 GiB | 22,297 tok/s* | 227.6 tok/s (`4.39 ms`) | ~350–450 tok/s |
| **RTX 4090** (`sm_89`, 24 GB) | `HINT4XL` (`dp4a`, near-FP8) | 19.53 GiB | **22,373 tok/s** | **228.7 tok/s** (`4.37 ms`) | **524.2 tok/s** |
| **RTX 3090** (`sm_86`, 24 GB) | `HINT4XL` (`nvfp4-all` + INT8 TC) | 18.62 GiB | 7,632 tok/s | 220.7 tok/s (`4.53 ms`) | **485.4 tok/s** |
| **RTX 3090** (`sm_86`, 24 GB) | `NVFP4-all` (`nvfp4` head) | 19.14 GiB | 6,857 tok/s† | **223.6 tok/s** (`4.47 ms`) | 393.4 tok/s |
| **RTX 3090** (`sm_86`, 24 GB) | `HINT4XL` (`fp8` + INT8 TC) | 20.10 GiB | **9,370 tok/s** | 180.7–182.9 tok/s (`5.5 ms`) | 345.7 tok/s |

*\*RTX 4090 NVFP4 prefill measured at 16K tokens. †RTX 3090 NVFP4 4K prefill measured with `--weights nvfp4`.*

### Long-context, batching, and accuracy on RTX 5090 (32 GB VRAM, 128 GB RAM)

| Workload | Result |
| --- | ---: |
| Plain decode, 1,048,576 GPU KV reserved (short prompt) | **503.2 tok/s** (`0.30 GiB` VRAM free) |
| Adaptive MTP — novel code / unit tests / math | **928.7 / 937.2 / 1,024.9 tok/s** |
| Adaptive MTP + 3-tier prompt lookup (`w = 32`), code edit / proofreading | **2,781.3 / 2,828.3 tok/s** |
| Prefill, NVFP4 TMA Stream-K, 4K / 8K / 32K / 128K | **46,335 / 45,940 / 46,000 / 36,004 tok/s** |
| Batched decode, 128 streams, GPU KV (4K/stream) | **6,845 tok/s** agg (`53.5 tok/s/stream`) |
| Batched decode, 128 streams, host KV (16K/stream, 2.1M total) | **4,814 tok/s** agg (`37.6 tok/s/stream`) |
| Batched speculative decode (novel math / edit / 2M Host-KV) | **12,040 / 13,368 / 8,331 tok/s** agg |
| **GPQA Diamond (`siphon serve`, 198 Q, `B = 64`, `nvfp4-host` KV, MTP `K = 3`, 64K cap)** | **`175/198` (88.38%) vs. 86.9% published** (`0` loops) |

See the [Qwen4 guide](docs/qwen4.md) for full workload tables, exact BF16-referenced KL divergence across `NVFP4` and `HINT4XL`, memory sizing, and serving presets.

## Quick start

Download a prebuilt binary from [GitHub Releases](https://github.com/hxyulin/siphon-engine/releases) (only the NVIDIA driver is needed at runtime), install with `cargo install siphon-cli` (requires CUDA 13.5 `nvcc`), or build from source with Rust 1.89+ and [pixi](https://pixi.sh):

```sh
export QWEN4_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$QWEN4_MODEL_DIR"
pixi run cargo build --release -p siphon-cli
```

Source builds compile zero GPU code by default (`siphon` JIT-compiles & caches only the loaded model's kernels on first run into `~/.cache/siphon/laminar/`, overlapped with weight loading). For offline/air-gapped hosts, generate a separate relocatable bundle with `siphon kernels pack --model "$QWEN4_MODEL_DIR" --out ./kernels` and pass `--kernels ./kernels`, or opt into static cubin embedding with `--features aot-embed`. Override target arch with `SIPHON_CUDA_ARCH=sm_86|sm_89|sm_120a`. See [installation details](docs/install.md).

### RTX 5090 (32 GB) — single-user 1M context or 128-stream server

```sh
# Single user with adaptive MTP and 1M context (pinned host KV)
target/release/siphon serve "$QWEN4_MODEL_DIR" \
  --weights nvfp4 --lm-head nvfp4 --kv fp8-host --gdn-state fp16 \
  --streams 1 --context 1048576

# Multi-stream HTTP server (128 streams x 4K on GPU KV)
target/release/siphon serve "$QWEN4_MODEL_DIR" \
  --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 \
  --streams 128 --context 4096 --draft off --queue 128
```

### RTX 4090 / RTX 3090 (24 GB) — NVFP4 (peak decode) or HINT4XL (near-FP8 quality)

```sh
# Peak decode on 24 GB (393 tok/s MTP / 224 tok/s plain on RTX 3090)
target/release/siphon serve "$QWEN4_MODEL_DIR" \
  --weights nvfp4-all --lm-head nvfp4 --kv fp8 --gdn-state fp16 \
  --ple mmap --streams 1 --context 16384

# Near-FP8 quality + native INT8 Tensor Core prefill (HINT4XL)
SIPHON_PLE_DIR="$QWEN4_MODEL_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights fp8 --lm-head fp8 --kv fp8 --gdn-state fp16 \
  --ple mmap --streams 1 --context 8192
```

### Send a request

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 2 + 2?"}],"reasoning_effort":"none","max_tokens":32}'
```

## Muse Glimmer 1.5 (`30B-NVFP4` + `DFlash-2` + `--vision` + 1M NVFP4 KV) on CUDA & Metal 4

Siphon natively runs **Muse Glimmer 1.5 30B** (`W4A16_NVFP4`, 52 layers: 39 SWA-2048 + 13 global NoPE with gated attention, plus its 50-layer MXFP8/NVFP4 perception vision encoder via `--vision`) with **DFlash-2** block-16 speculative decoding, **1,048,576-token NVFP4 KV cache** (`3.73 GiB` KV VRAM), GQA-16 BF16 Tensor Core FlashAttention/FlashDecoding, GPU-side `top_k`/`top_p` verify sampling, and exact in-place prefix caching (`90 MiB` SWA/DFlash snapshot) across **NVIDIA CUDA (`sm_120a` / `sm_89`)** and **Apple Silicon Metal** (**Metal 4 Neural Accelerators** via `mpp::tensor_ops::matmul2d` on M5+, automatic MSL 3.1 fallback on M1–M4).

| Device | Precision & KV | Plain Decode (`M=1`) | DFlash-2 (`M=16`) | 22K Prefill (Cold / Cached) | Context / VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **RTX 5090** (`sm_120a`, 32 GB) | `W4A16` decode · 1-PFLOPS QAT `W4A4` prefill · `NVFP4` KV | **97.2 tok/s** · **185 / 367 / 723 tok/s** (`B=2/4/8`) | **406 tok/s** · **298 tok/s @ 22K** · **407–576 tok/s** tool-call | **10,105 tok/s** (4K) · **7,902 tok/s** (22K) / **`38.5 ms`** cached | **1M–3.5M + `--vision`** (`21.9 GiB` @ 1M peak) |
| **RTX 4090** (`sm_89`, 24 GB) | Exact `W4A16_NVFP4` · `NVFP4` KV | **55.8–56.4 tok/s** | **238 tok/s** · **125 tok/s @ 22K** · **289–401 tok/s** tool-call | **1,967 tok/s** (22K) / **`58.9 ms`** cached | **1M + `--vision` (`B=1..4`)** (`<=22.0 GiB` 4K peak) · **1.55M max** |
| **Apple M5 Max** (128 GB, **Metal 4 NA**) | Exact `W4A16_NVFP4` · `NVFP4` KV | **33.6 tok/s** | **60.0 tok/s** · **84–99 tok/s** tool-call | `287 tok/s` prefill | Auto MSL 3.1 fallback (`M1–M4`) |

```sh
# NVIDIA RTX 5090 (32 GB) — DFlash-2 + Vision + 1M–3.5M NVFP4 KV + continuous batching
pixi run cargo build --release -p siphon-cli
target/release/siphon serve /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv nvfp4 --context 1048576 --streams 4 --vision

# NVIDIA RTX 4090 (24 GB) — DFlash-2 + Vision + full 1M NVFP4 KV + 4 streams (<=22.0 GiB worst-case 4K peak)
target/release/siphon serve /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv nvfp4 --context 1048576 --streams 4 --vision

# Apple Silicon Mac (M5+ uses Metal 4 Neural Accelerators automatically)
cargo build --release -p siphon-cli
target/release/siphon serve /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --backend metal --drafter /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant --kv nvfp4
```

## Mistral 5 (`NemoChonk-Nano-95B-A7B`) on CUDA & Apple Silicon Metal

Siphon natively serves [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on both **NVIDIA CUDA (`sm_120a` / `sm_89` / `sm_80`+)** and **Apple Silicon Metal (`MSL 3.1`)** from Laminar's unified `stdlib/mistral5.lam` kernel suite — supporting 72-layer hybrid GDP + DSA sparse attention + 512-expert MXFP4 MoE, OCP MXFP8 dense quantization (`--weights fp8`, **51.9 GiB** resident), lossless 3-token sequential MTP with GPU GDP rollback (100% bit-exact greedy parity), native Tekken v15 `[THINK]` + streaming parallel `[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`, and bit-exact 2-slot KV+GDP prefix caching.

| Device | Precision | Plain Decode | Lossless 3-Token MTP | HTTP Server (`siphon serve`) |
| --- | --- | ---: | ---: | ---: |
| **RTX PRO 6000 Blackwell** (96 GB, `sm_120a`) | MXFP4 routed + MXFP8 dense (`51.9 GiB`) | **157.6 tok/s** | **189.6–248.9 tok/s** (`100%` bit-exact) | OpenAI tool-call **223.6–248.9 tok/s** (`13s` load) |
| **RTX PRO 6000 Blackwell** (96 GB, `sm_120a`) | MXFP4 routed + BF16 dense (`55.7 GiB`) | **113.5 tok/s** | **140.8 tok/s** (`1.24×`, `100%` bit-exact) | — |
| **Apple M5 Max** (128 GB, 40-core Metal) | MXFP4 routed + MXFP8 dense | **41.8 tok/s** | **68.6–80.8 tok/s** (`1.76–1.88×`) | OpenAI SSE **70.6 tok/s** · Anthropic **65.5 tok/s** |

```sh
# NVIDIA CUDA (single 96 GB RTX PRO 6000 — 100% resident in VRAM, 13s load)
pixi run cargo build --release -p siphon-cli
target/release/siphon serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --weights fp8 --context 65536

# Apple Silicon Metal (128 GB M-series unified memory)
cargo build --release -p siphon-cli
target/release/siphon serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --backend metal --weights fp8 --context 49152
```

## Inkling 2 Mini

Siphon also serves [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on Linux CUDA (`sm_120a`, `sm_89`, `sm_86`, `sm_80`, with host expert offloading for 12–16 GB cards) and Apple Silicon macOS (MLX-LM single-stream baseline).

| GPU | Speculative code<br>greedy / `T = 0.8` | Prefill<br>4K prompt | Batched decode<br>32 streams | Single-stream context<br>NVFP4 KV |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 (`sm_120a`) | 885 / 715 tok/s | 34,316 tok/s | 2,145 tok/s | 1,048,576 |
| RTX PRO 6000 Blackwell (`sm_120a`) | 883 / 706 tok/s | 36,053 tok/s | 2,176 tok/s | 1,048,576 |
| RTX 4090 (`sm_89`) | 601 / 446 tok/s | 15,608 tok/s | 1,480 tok/s | 1,048,576 |

```sh
# Linux CUDA
pixi run cargo build --release -p siphon-cli
target/release/siphon serve "$MODEL_DIR"

# Apple Silicon (MLX-LM baseline)
uv sync --project reference --locked
export SIPHON_MLX_PYTHON="$PWD/reference/.venv/bin/python"
cargo run --release -p siphon-cli -- serve "$MODEL_DIR"
```

## Documentation

- [Qwen4-35B-A3B guide](docs/qwen4.md) — architecture, NVFP4 & HINT4XL benchmarks, GPQA Diamond evaluation, memory planning, and presets.
- [Hardware recipes](docs/recipes.md) — copy-pasteable `siphon serve` recipes for RTX 5090, RTX PRO 6000, RTX 4090, RTX 3090, and 12–16 GB GPUs.
- [Installation and CLI](docs/install.md) — prebuilt binaries, source/cross-arch builds, `siphon plan`, `siphon bench`, and shell completions.
- [Performance results](docs/performance.md) — full Qwen4 and Inkling 2 Mini throughput breakdowns.
- [Server reference](docs/server.md) and [client setup](docs/clients.md) — OpenAI/Anthropic routes, tool calling, and client configs.
- [Engine internals](docs/engine.md), [batching](docs/batching.md), [vision](docs/vision.md), and [conversation archives](docs/archives.md).

## Development

Install [prek](https://prek.j178.dev/) and run `prek install` to enable formatting, type-checking, and Conventional Commits hooks. On Linux, run `pixi run git commit` or `pixi run prek run --all-files` so CUDA tools are on `PATH`.

## License

Licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Contributions are dual licensed under the same terms unless you state otherwise.
