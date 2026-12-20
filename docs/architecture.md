# Architecture: Loading Arbitrary Models at Silicon Roofline

Siphon is a **generic, high-performance native Rust inference engine** built on top of [**Laminar**](https://github.com/hxyulin/laminar). Instead of maintaining per-model C++/CUDA/Metal rewrites, Siphon separates **what a model computes** (a declarative `DecoderArchSpec` parsed from `config.json`) from **how it runs on silicon** (Laminar's verified canonical kernel suite + `GenericDecoderEngine<B>`).

## Core Design: Declarative Specs + Zero-Silo Generic Engine

```text
HuggingFace Checkpoint (config.json + *.safetensors)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ crates/siphon (host-only, zero GPU deps)                 │
│  • DecoderArchSpec: per-layer Mixer × FFN × Norm × RoPE  │
│  • WeightNameScheme + QuantFormat (BF16/FP8/MXFP8/NVFP4) │
│  • Memory planner, prefix hashing, sampling, spec trees  │
└───────────────────────────┬──────────────────────────────┘
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│ crates/siphon-kernels        │  │ crates/siphon-runtime        │
│  • CanonicalBundleSpec from  │  │  • GenericDecoderEngine<B>   │
│    DecoderArchSpec           │  │  • 4 Backends:               │
│  • On-demand Laminar JIT     │  │    CUDA (sm_80..sm_121a)     │
│    into ~/.cache/siphon/     │  │    Metal (Metal 4 / MSL 3.1) │
│  • Verified BlockIr + ABI    │  │    Vulkan 1.3/1.4 (opt-in)   │
│    lockstep checks           │  │    Pure-Rust CPU             │
└──────────────────────────────┘  │  • Multi-Device PP/LAN/TP    │
                                  │  • Prefix KV/SWA/Mamba pool  │
                                  └─────────────┬────────────────┘
                                                │ impl BatchModel
                                                ▼
                                  ┌──────────────────────────────┐
                                  │ crates/siphon-cli            │
                                  │  • siphon serve / bench /    │
                                  │    plan / inspect / worker   │
                                  │  • OpenAI, Anthropic,        │
                                  │    Responses HTTP/SSE APIs   │
                                  │  • Multi-GPU DP router       │
                                  └──────────────────────────────┘
```

### Why Arbitrary Models Work Without Per-Model Kernel Silos

Every standard and hybrid autoregressive model decomposes into orthogonal per-layer descriptors in `DecoderArchSpec` (`crates/siphon/src/arch_spec.rs`):

| Axis | Generic Primitives Supported |
|---|---|
| **Sequence Mixer (`MixerSpec`)** | Standard GQA/MQA/MHA, Sliding-Window + Global hybrids, NoPE layers, QK-Norm, Gated Attention, Interleaved/Partial RoPE + YaRN, **Mamba-2 SSD** (`conv1d_silu` + state-space scan + gated RMSNorm), `None` (FFN-only layers) |
| **Feed-Forward (`FfnSpec`)** | Dense SwiGLU / GeGLU / ReLU², Routed MoE (Softmax or Sigmoid+Bias Top-K, SwiGLU or ReLU², optional Shared Expert), `None` (mixer-only layers) |
| **Normalization (`NormKind`)** | Pre-norm RMSNorm, Pre+Post RMSNorm (Gemma 2/3, Muse Glimmer), `+1` weight offset, residual scaling |
| **Quantization (`LinearWeight`)** | BF16, FP8 (block-128 & tensor), OCP MXFP8, NVFP4 (`W4A16` decode + Blackwell `W4A4` prefill), INT8, MXFP4 / AbsVQ / HINT4XL |
| **KV & State Cache** | BF16 / FP8 / NVFP4 paged KV spans, ring-buffered SWA + exact SWA/Mamba-2 prefix snapshots (`SwaPrefixSnapshot`), continuous batching |
| **Speculative Decoding** | Generic DFlash-2 block drafters (`dflash2_generic.rs`), adaptive MTP, 3-tier prompt lookup |

From any `DecoderArchSpec`, `siphon-kernels` derives a minimal `CanonicalBundleSpec` (e.g., 14–20 canonical `laminar_*` ops) and JIT-compiles **only the kernels that model actually uses** via Laminar — with zero handwritten `.cu`, `.metal`, or `.comp` files in `siphon-engine`.

## Crate Responsibilities

| Crate | Package Name | Owns | Does Not Own |
|---|---|---|---|
| `crates/siphon` | `siphon-engine` | `ModelArch`, `DecoderArchSpec`, `WeightNameScheme`, `ModelCapabilities`, safetensors mmap (`Checkpoint`), runtime traits (`BatchModel`, `SamplingParams`, `SpecStepOutput`), memory planners, prefix hashing, coupled sampling & spec trees. | GPU driver bindings, HTTP/SSE serving, tokenizers. |
| `crates/siphon-kernels` | `siphon-kernels` | Canonical Laminar kernel catalog (`CanonicalBundleSpec`), build-time/runtime kernel emission, in-process NVRTC/Metal/Vulkan JIT caching, relocatable `--kernels` bundles. | Device memory management, request scheduling, HTTP serving. |
| `crates/siphon-runtime` | `siphon-runtime` | `GenericDecoderEngine<B>` across CUDA (`sm_80`..`sm_121a`), Metal (Metal 4 NA / MSL 3.1), Vulkan 1.3/1.4 (`--features vulkan`, `DEVICE_LOCAL` + `VulkanGraph` + Split-K), and pure-Rust CPU; `SharedKvSpanPool`; multi-device PP / LAN TCP / CUDA TP; specialized flagship engines (`Qwen4Model`, `Mistral5Engine`, `Inkling2` `Model`); DFlash-2 & MTP drafters; vision encoders. | HTTP server, OpenAI/Anthropic protocol translation. |
| `crates/siphon-cli` | `siphon-cli` | `siphon` CLI (`serve`, `bench`, `plan`, `inspect`, `kernels`, `worker`, `archive`, `completions`), public Rust SDK (`siphon_cli::{Siphon, ChatRequest, ...}`), OpenAI / Anthropic / Responses HTTP APIs, chat templates & streaming `<think>` / `<tool_call>` parsers, continuous batching scheduler, multi-GPU DP prefix-aware router. | Weight formats or low-level device kernels. |

## Multi-Backend Verification & Parity

Every canonical `laminar_*` operator is verified across all 4 backends:
- **Laminar compile-time & runtime checks**: 4-pass `BlockIr` memory-model/race verifier (`laminar audit --verify-lowered`), PTX + SASS 0-byte spill & PDL audit (`laminar audit --target rtx5090|rtx4090|dgx-spark`), Vulkan `spirv-val` + `VK_LAYER_KHRONOS_validation`, and 99/99 FP64 oracle stress tests.
- **Siphon 4-way end-to-end parity**: Synthetic multi-layer safetensors checkpoints verify **exact greedy token & logit parity** across `RustCpu == Metal == CUDA == Vulkan` for dense GQA, SWA+Global hybrids, NVFP4 weights/KV, and Mamba-2 + ReLU² MoE (`Nemotron-H`), plus bit-exact multi-turn prefix-cache snapshot save/restore.

## Adding a New Model Architecture

For any architecture expressible via existing `MixerSpec` / `FfnSpec` / `NormKind` primitives (Llama, Qwen 2.5/3, Gemma 2/3, Mistral, DeepSeek-style dense/MoE, Muse Glimmer, Nemotron-H Mamba-2 + ReLU² MoE, etc.), adding full **CUDA + Metal + Vulkan + CPU** support takes **zero new backend engines**:

1. **Declare `DecoderArchSpec` + `WeightNameScheme` in `crates/siphon/src/arch_spec.rs`** (and detect `ModelArch` in `arch.rs`).
2. **If a brand-new math primitive is needed** (e.g., Mamba-2 SSD scan or a new activation): add the generic canonical `laminar_*` op once in Laminar (`stdlib/core_ops.lam` + `BlockIr`), verify FP64 parity across backends, and wire it into `GenericDecoderEngine<B>`.
3. **Chat framing (if non-standard)**: reuse `ChatProtocol::{ChatMl, Llama3, Gemma, Tekken, DeepSeek, Inkling}` in `crates/siphon-cli/src/serve/chat.rs` or add one variant + parser round-trip test.

Continuous batching, prefix-cache reuse, SWA/Mamba snapshots, OpenAI/Anthropic/Responses HTTP APIs, `siphon bench`, `siphon serve`, and multi-device Pipeline Parallelism work automatically across all 4 backends.

## Flagship Specialized Engines

For frontier architectures with deeply custom fused structures beyond standard decoder layers, Siphon also retains thin specialized engines built on the same Laminar kernel compiler and `BatchModel` contract:
- **Qwen4-35B-A3B** (`qwen4/`): 4-stream Hyper-Connections, fused GDN linear recurrence, QSA sparse indexer, PLE host-mmap offloading, NVFP4 TMA Stream-K & HINT4XL INT8 TC, batched MTP `K=3`.
- **Mistral 5 / NemoChonk-Nano-95B-A7B** (`mistral5/`, `metal/mistral5.rs`): 72-layer hybrid GDP + DSA sparse attention + 512-expert MXFP4 MoE + MXFP8/AbsVQ dense quantization + lossless 3-token MTP.
- **Inkling 2 Mini** (`model.rs`, `draft.rs`): looped AttnRes + short-conv + DSpark / DFlash-2 tree speculation.
