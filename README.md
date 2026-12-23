# Siphon

**Siphon** is a generic, high-performance native Rust LLM inference engine powered by [**Laminar**](https://github.com/hxyulin/laminar) — built to load **arbitrary HuggingFace model architectures** at near-silicon roofline with **zero Python, zero PyTorch, zero handwritten GPU kernel files, and zero per-model silos**.

Instead of writing a bespoke C++/CUDA engine for every new model release, Siphon parses `config.json` into a declarative `DecoderArchSpec` (composing GQA/MQA, SWA/Global hybrids, Mamba-2/SSM layers, QK-Norm, Gated Attention, Dense & Routed MoE SwiGLU/ReLU², Logit Softcap, Vision, and DFlash-2/MTP speculation) and executes it through a unified `GenericDecoderEngine<B>` backed by Laminar's verified, on-demand JIT-compiled canonical kernels across:

- **NVIDIA CUDA** — Blackwell (`sm_120a` RTX 5090 / RTX PRO 6000, `sm_121a` DGX Spark GB10), Ada (`sm_89` RTX 4090), Ampere (`sm_86` RTX 3090 / `sm_80` A100) via in-process `libnvrtc` JIT with 0-byte register spills and statically audited PDL.
- **Apple Silicon Metal** — **Metal 4 Neural Accelerators** (`mpp::tensor_ops::matmul2d`) on M5+ with automatic `MSL 3.1` fallback on M1–M4.
- **Vulkan 1.3 / 1.4** (`--features vulkan`, 0 `ash` deps in default builds) — `DEVICE_LOCAL` VRAM, persistent `VulkanGraph` command buffers, vectorized NVFP4 GEMVs, subgroup reductions, and bucketed Split-K attention.
- **CPU** — Pure-Rust verified reference & execution runtime (`RustCpuRuntime`), with multi-backend numerical parity (`CPU == Metal == CUDA == Vulkan == ROCm`, bounded ULP/KL + same-path reproducibility).

> **Engineering Writeups:** [One Engine, Any Architecture — Siphon + Laminar Deep Dive](https://hxyulin.github.io/siphon-engine/) · [Qwen4-35B-A3B: 12,040 tok/s & 2M Context on One RTX 5090](https://hxyulin.github.io/siphon-engine/qwen4.html) (source in [`site/`](site/)).

[![License MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange?logo=rust)](https://www.rust-lang.org)
[![CUDA 13.5](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Image build](https://github.com/hxyulin/siphon-engine/actions/workflows/image.yml/badge.svg)](https://github.com/hxyulin/siphon-engine)

## Highlights

- **Declarative, arbitrary-model loading (`GenericDecoderEngine` + `DecoderArchSpec`)**: Runs Llama 3, Qwen 2.5/3, Gemma 2/3, Mistral, Muse Glimmer 1.5 (30B SWA+Global hybrid + Vision + DFlash-2), and NVIDIA Nemotron-H / Cascade-3 (52-layer Mamba-2 + ReLU² MoE + NoPE GQA) through **one shared engine** across CUDA, Metal, Vulkan, and CPU — plus specialized Laminar-backed engines for frontier architectures (**Qwen4-35B-A3B**, **Mistral 5 / NemoChonk-Nano-95B-A7B**, **Inkling 2 Mini**).
- **Zero handwritten `.cu`/`.metal`/`.comp` files**: 100% of device kernels are lowered from Laminar's declarative `.lam` specs and 4-pass verified `BlockIr`, JIT-compiled & content-hashed into `~/.cache/siphon/laminar/` on first load (with relocatable `siphon kernels pack` bundles and optional `--features aot-embed`).
- **Extreme quantization & memory efficiency**: Native `BF16`, `FP8`, `MXFP8`, `NVFP4` (`W4A16` decode + Blackwell `W4A4` prefill), `MXFP4`, `INT8`, `HINT4XL` (4.625-bpw near-FP8 quality on INT8 Tensor Cores), and `AbsVQ`, plus `NVFP4`/`FP8` KV caches, host-RAM KV spill (`1M–8.4M` context), and exact SWA/Mamba-2 prefix-cache snapshots.
- **Lossless speculative decoding**: Adaptive MTP, 3-tier prompt lookup (`w = 32`, up to **2,828 tok/s**), and external **DFlash-2** block-16 drafters — verified lossless in greedy and coupled sampling.
- **Production HTTP server (`siphon serve`)**: OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`) and Anthropic-compatible (`/v1/messages`) APIs, continuous batching (up to 128 streams), prefix caching, tool calling, multimodal vision (`--vision`), and multi-device scaling (same-node multi-GPU & cross-LAN pipeline parallelism).

## Verified Cross-Model & Multi-Backend Benchmarks

### Generic Decoder Engine (`GenericDecoderEngine` — zero per-model kernel silos)

| Model & Architecture | Device & Backend | Precision & KV | Plain Decode (`M=1`) | Speculative / Batched | Prefill / Context |
| --- | --- | --- | ---: | ---: | ---: |
| **Muse Glimmer 1.5 30B** *(52L SWA+Global + Vision)* | **RTX 5090** (`sm_120a` CUDA) | `W4A16` + `W4A4` prefill · `NVFP4` KV | **97.2 tok/s** | **406–576 tok/s** DFlash-2 · **723 tok/s** (`B=8`) | **10,105 tok/s** (4K) · **1M–3.5M** ctx |
| **Muse Glimmer 1.5 30B** *(52L SWA+Global)* | **RTX 5090** (**Vulkan 1.4**, `DEVICE_LOCAL`) | `NVFP4` · `BF16` KV + Split-K | **64.6 tok/s** (`60.6` @ 2.1K) | — | **452 tok/s** prefill (4.5× over baseline) |
| **Muse Glimmer 1.5 30B** *(52L SWA+Global + Vision)* | **RTX 4090** (`sm_89` CUDA) | `W4A16_NVFP4` · `NVFP4` KV | **56.4 tok/s** | **238–401 tok/s** DFlash-2 | **1,967 tok/s** (22K) · **1M** (`<=22 GiB`) |
| **Muse Glimmer 1.5 30B** *(52L SWA+Global)* | **Apple M5 Max** (**Metal 4 NA**) | `W4A16_NVFP4` · `NVFP4` KV | **33.6 tok/s** | **60–99 tok/s** DFlash-2 | Auto MSL 3.1 fallback (`M1–M4`) |
| **Nemotron-Labs-Cascade-3-30B-A3B** *(52L Mamba-2 + ReLU² MoE + NoPE GQA)* | **Apple M5 Max** (Metal) · **CUDA / Vulkan / CPU** | `BF16` (58.2 GiB) · 4-way exact parity | **13.7 tok/s** (unoptimized BF16) | Exact Mamba-2 prefix snapshots | Added via 6 canonical Laminar ops |

### Flagship Hybrid MoE Architectures

| Model | Device & Backend | Config | Pool VRAM | 4K Prefill | Plain Decode | Speculative / Batched |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | **RTX 5090** (`sm_120a`) | `NVFP4` TMA (`nvfp4` head, `fp8` KV) | 18.29 GiB | **46,335 tok/s** | **532.9 tok/s** | **929–2,828 tok/s** MTP · **12,040–13,368 tok/s** (`B=128`) |
| **Qwen4-35B-A3B** | **RTX 4090** (`sm_89`) | `HINT4XL` (`dp4a`, near-FP8 KL) | 19.53 GiB | **22,373 tok/s** | **228.7 tok/s** | **524.2 tok/s** MTP |
| **Qwen4-35B-A3B** | **RTX 3090** (`sm_86`) | `NVFP4-all` / `HINT4XL` INT8 TC | 18.6–19.1 GiB | **7,632–9,370 tok/s** | **220.7–223.6 tok/s** | **485.4 tok/s** MTP (`98.2%` of 4090 plain decode) |
| **Mistral 5 / NemoChonk-Nano-95B-A7B** | **RTX PRO 6000** (`sm_120a`) | `MXFP4` MoE + `MXFP8` dense | 51.9 GiB | — | **157.6 tok/s** | **189.6–248.9 tok/s** 3-tok MTP (`100%` bit-exact) |
| **Mistral 5 / NemoChonk-Nano-95B-A7B** | **Apple M5 Max** (Metal) | `MXFP4` MoE + `MXFP8` dense | Unified | — | **41.8 tok/s** | **68.6–80.8 tok/s** 3-tok MTP |
| **Inkling 2 Mini** | **RTX 5090** (`sm_120a`) | `FP8` + `NVFP4` KV | Resident | **34,316 tok/s** | — | **885 tok/s** spec · **2,145 tok/s** (`B=32`) · **1M** ctx |

> **Qwen4-35B-A3B GPQA Diamond (`siphon serve`, 198 Q, `B = 64`, `nvfp4-host` KV, MTP `K = 3`, 64K cap):** **`175/198` (88.38%)** vs. `86.9%` published (`0` loops).

## Quick Start

Download a prebuilt binary from [GitHub Releases](https://github.com/hxyulin/siphon-engine/releases) or build from source (Rust 1.89+, [pixi](https://pixi.sh) on Linux CUDA):

```sh
# Linux CUDA (sm_120a, sm_121a DGX Spark, sm_89, sm_86, sm_80 — auto-detected)
pixi run cargo build --release -p siphon-cli

# Apple Silicon macOS (Metal 4 NA on M5+, automatic MSL 3.1 on M1–M4)
cargo build --release -p siphon-cli

# Opt-in Vulkan 1.3/1.4 backend (Linux or macOS)
cargo build --release -p siphon-cli --features vulkan
```

Source builds compile **zero GPU binaries** by default: `siphon` JIT-compiles & caches only the loaded model's canonical Laminar kernels on first run (overlapped with weight loading). For air-gapped hosts, pre-pack a relocatable bundle with `siphon kernels pack --model <DIR> --out ./kernels` and pass `--kernels ./kernels`, or opt into static cubins via `--features aot-embed`.

### Serve Any Supported Model

```sh
# Arbitrary HuggingFace decoder / hybrid model (Llama 3, Qwen 3, Gemma 3, Nemotron-H, Muse Glimmer)
target/release/siphon serve /path/to/model --backend cuda   # or --backend metal | vulkan | cpu

# Muse Glimmer 1.5 30B — DFlash-2 + Vision + 1M NVFP4 KV (RTX 5090 or RTX 4090)
target/release/siphon serve /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv nvfp4 --context 1048576 --streams 4 --vision

# Qwen4-35B-A3B — 1M context on a single 32 GB RTX 5090
target/release/siphon serve /path/to/Qwen4-35B-A3B-NVFP4 \
  --weights nvfp4 --lm-head nvfp4 --kv fp8-host --gdn-state fp16 \
  --streams 1 --context 1048576

# Mistral 5 / NemoChonk-Nano-95B-A7B — CUDA (96 GB) or Apple Silicon (128 GB)
target/release/siphon serve /path/to/NemoChonk-Nano-95B-A7B-Preview --weights fp8 --context 65536
```

### Send a Request

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":64}'
```

## Documentation

- [Architecture & Adding New Models](docs/architecture.md) — `DecoderArchSpec`, `GenericDecoderEngine<B>`, Laminar canonical kernel pipeline, and 4-way backend parity.
- [Qwen4-35B-A3B guide](docs/qwen4.md) — NVFP4 & HINT4XL benchmarks, KL divergence, GPQA Diamond evaluation, and memory sizing.
- [Hardware recipes](docs/recipes.md) — ready-to-run `siphon serve` recipes for RTX 5090, RTX PRO 6000, RTX 4090, RTX 3090, and 12–16 GB cards.
- [Installation and CLI](docs/install.md) — prebuilt binaries, cross-arch builds, `siphon plan`, `siphon bench`, `siphon kernels`, and shell completions.
- [Performance results](docs/performance.md), [Server reference](docs/server.md), [Client setup](docs/clients.md), [Engine internals](docs/engine.md), [Batching](docs/batching.md), [Vision](docs/vision.md), and [Conversation archives](docs/archives.md).

## Development

Install [prek](https://prek.j178.dev/) and run `prek install` to enable formatting, `cargo check`, and Conventional Commits hooks. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the **3-Tier Verification & Proof System** (Tier 1 Laminar `laminar prove`, Tier 2 `<15s` Siphon mini-model simulator + live CLI/HTTP E2E, Tier 3 full-checkpoint release gate) and [`AGENTS.md`](AGENTS.md) for host-specific macOS/Linux verification matrices.

## License

Licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Contributions are dual licensed under the same terms unless you state otherwise.
