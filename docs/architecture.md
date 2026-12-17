# Crate Ownership and Adding Model Architectures

Siphon is structured into four lean crates so host-side checkpoint metadata, memory planning, and runtime contracts live in `siphon`, cross-platform Laminar kernel emission & JIT caching live in `siphon-kernels`, GPU execution lives in `siphon-runtime` (CUDA on Linux/Windows, Apple Silicon Metal on macOS), and `siphon-cli` stays focused on CLI commands and HTTP serving.

## Crate Responsibilities

| Crate | Package Name | Owns | Does Not Own |
|---|---|---|---|
| `crates/siphon` | `siphon-engine` | Architecture detection (`arch::ModelArch`, `ModelConfig`, `ModelCapabilities`), safetensors mmap (`Checkpoint`), shared runtime traits (`runtime::{BatchModel, SamplingParams, SpecStepOutput, BackendKind}`), per-architecture configs & host memory planners (`models::{inkling2, qwen4, transformer}`), prefix hashing, coupled race & spec trees. | GPU driver bindings, HTTP/SSE serving, tokenizers. |
| `crates/siphon-kernels` | `siphon-kernels` | Cross-platform Laminar kernel catalog, Mode A build-time source/binding emission, and Mode B model-driven JIT cache + relocatable `--kernels` bundle packer (CUDA, Metal, Vulkan, CPU). | Device memory management, request scheduling, HTTP serving. |
| `crates/siphon-runtime` | `siphon-runtime` | Cross-platform GPU runtime (`Gpu`, `vmm`, `metal::MetalRuntime`), JIT-first kernel loading (`jit.rs`, `--kernels`), typed operator launchers (`ops/`), per-architecture model implementations (Inkling 2 Mini, Qwen 4 MoE), speculative drafters (`DSpark`, `MTP`, `DFlash 2`), benchmark/parity binaries. | HTTP server, OpenAI/Anthropic protocol translation. |
| `crates/siphon-cli` | `siphon-cli` | `siphon` CLI (`inspect`, `plan`, `serve`, `archive`, `completions`), public Rust SDK (`siphon_cli::{Siphon, ChatRequest, ChatMessage, chat, parse, stop, engine}`), OpenAI / Anthropic / Responses HTTP APIs, chat protocols (`ChatProtocol`: Inkling, ChatML, Llama 3, Gemma, DeepSeek, Generic), and the shared continuous-batching worker loop (`serve::engine::batch`) driving any `siphon::BatchModel`. | Model weight formats or CUDA kernel details. |

## Rust Library API

Siphon exposes both low-level and high-level Rust APIs:

- **`siphon` (`siphon-engine`):** host-side `ModelConfig`, `ModelArch`, `ModelCapabilities`, `Checkpoint`, `BatchModel`, `SamplingParams`, `SpecStepOutput`, `Qwen4CapacityPlan`, and `TransformerConfig`.
- **`siphon-runtime`:** direct backend runtime structs (`Model`, `Qwen4Model`, `metal::MetalRuntime`).
- **`siphon-cli` (library + binary):**
  - `siphon_cli::{Siphon, ChatRequest, ChatMessage, ChatResponse, EngineOptions}`: high-level chat & streaming SDK (`Siphon::load` for native CUDA/MLX, or `Siphon::from_batch_model` for any custom `BatchModel`).
  - `siphon_cli::{chat::Vocab, parse::Parser, stop::Stops, SamplingDefaults}`: standalone tokenizer, chat template rendering, streaming `<think>` / `<tool_call>` parsing, and stop-string filtering.

## CUDA Kernel Transferability Tiers

When adding a new architecture on CUDA (`crates/siphon-runtime/src/ops/`), kernels fall into three tiers:

1. **Directly reusable (arbitrary dimensions, zero tuning):** `ops::cublaslt` (BF16/FP8/NVFP4 GEMMs), `ops::linear_rows` (prefill/batched Tensor Core GEMMs), `ops::linear_{fp8,nvfp4}::quantize_any`, `ops::norm`, `ops::elementwise`, `ops::sample`, and `ops::spec`.
2. **Template-instantiated (add a `K`/`D`/`GQA` instantiation, ~85–90% of peak):** warp-row FP8/NVFP4 GEMVs (`template<int K>`), GQA FlashAttention (`HEAD_DIM ∈ {64, 128, 256}`, `GQA ∈ {1, 2, 4, 8}`), and routed MoE GEMMs (`E`, `top_k`, `inter`).
3. **Architecture-specific fusions & GPU wave/PDL tuning (final ~10–15% of `B=1` speed):** model-unique structures (Inkling looped AttnRes + short-conv; Qwen 4 4-stream HC + fused GDN + QSA sparse indexer + PLE) and SM-specific wave sizing / late-PDL / L2 prefetch pacing.

## Adding a New Model Architecture

Adding a new model family (for example, `Llama 3`, `Qwen 3`, `Qwen 3 MoE`, or `DeepSeek V3`) follows three clean steps:

### 1. Register Config, Capabilities, and Memory Sizing in `crates/siphon`

- Add a config/planner module under `crates/siphon/src/models/<arch>.rs` (or reuse `models::transformer::TransformerConfig` for standard GQA dense/MoE transformers).
- Add the variant to `ModelArch` and `ModelConfig` in `crates/siphon/src/arch.rs`, update `detect_model_arch_str`, and declare its `ModelCapabilities` (`serve_cuda`, `serve_mlx`, `vision`, `abliterate`, `max_batch`, etc.).
- Once registered, `siphon inspect`, `siphon plan`, `siphon serve --backend mlx`, and CLI capability checks work automatically.

### 2. Chat Framing & Output Parsing (if needed)

`crates/siphon-cli/src/serve/chat.rs` and `parse.rs` auto-detect the tokenizer's `ChatProtocol`:

- `ChatProtocol::Inkling` — `<|message_model|>`, `<|content_*|>`, `<|end_message|>`
- `ChatProtocol::ChatMl` — `<|im_start|>` / `<|im_end|>` with optional `<think>` and `<tool_call>` (covers Qwen 2.5, Qwen 3, Qwen 4, and generic ChatML)
- `ChatProtocol::Llama3` — `<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`

If a new model uses a different special-token framing, add a variant to `ChatProtocol` and wire its `render_*` / `push_*` methods with a round-trip unit test in `parse.rs`.

### 3. Implement `siphon::BatchModel` in the Target Backend

- Implement `siphon::runtime::BatchModel` for the loaded model struct (see `crates/siphon-cli/src/serve/engine/qwen4.rs` for the Qwen 4 adapter).
- Wire one match arm in `crates/siphon-cli/src/serve/engine.rs` (`cuda::start`) calling `batch::start_continuous_batch(...)` and flip `serve_cuda: true` in `ModelArch::capabilities`.
- Continuous batching, solo speculative decoding on slot 0, graceful drain, client cancellation, and HTTP/SSE streaming all work without touching `serve/openai.rs`, `serve/anthropic.rs`, or `serve/engine/batch.rs`.

## Planned Follow-Up Cleanups (Linux GPU Verification Needed)

- **Remove `cudarc` from `siphon-cli`:** Move Inkling 2's CUDA event/vision/engine loop behind a facade in `siphon-runtime` (matching `engine/qwen4.rs`'s thin adapter) so `siphon-cli` depends only on `siphon` + backend facades.
- **Unify `siphon-runtime` model namespace:** Group Inkling 2 (`model.rs`, `weights.rs`, `draft.rs`, `spec.rs`, `vision.rs`) alongside `qwen4/` under `siphon-runtime/src/models/{inkling2, qwen4, ...}` while keeping shared `gpu`, `vmm`, and `ops` at the crate root.
- **Optional `siphon-chat` crate:** If `siphon-runtime` binaries (`bench`, `eval`, `qwen4`) or external Rust callers need tokenizer/chat rendering without `axum`/`tokio`, extract `serve/{chat,parse,stop}.rs` into `crates/siphon-chat`.
