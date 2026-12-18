# Changelog

All notable changes to **Siphon** are documented in this file.

## [0.3.0] — 2026-12-18

### Highlights
- **100% Laminar-emitted GPU kernels (zero handwritten `.cu` / `.metal` files in Siphon):** All CUDA (`sm_120a`, `sm_89`, `sm_86`, `sm_80`) and Apple Silicon Metal (MSL 3.1) kernels are now emitted directly from [Laminar](https://github.com/hxyulin/laminar) descriptors and JIT-compiled & cached on demand (`~/.cache/siphon/laminar/`), overlapped with checkpoint weight loading. Includes in-process `libnvrtc` CUDA JIT, relocatable `--kernels` bundles, a single portable CUDA binary via runtime `GpuArchCaps`, and cross-platform tactic autotuning (`siphon kernels tune`).
- **Mistral 5 (`NemoChonk-Nano-95B-A7B`) native CUDA & Apple Silicon Metal runtimes + HTTP server:**
  - Full 72-layer hybrid GDP + DSA sparse attention + 512-expert MXFP4 MoE + OCP MXFP8 dense quantization (`--weights fp8`, **51.9 GiB** resident) emitted from Laminar's unified 25-kernel `stdlib/mistral5.lam` across both **NVIDIA CUDA (`sm_120a` / `sm_89` / `sm_80`+)** and **Apple Silicon Metal (`MSL 3.1`)**.
  - **RTX PRO 6000 Blackwell (96 GB, single GPU, 13s load):** **157.6 tok/s** plain decode / **189.6–248.9 tok/s** lossless 3-token MTP (**100% bit-exact** greedy parity over 256 tokens; BF16 dense **113.5 / 140.8 tok/s**).
  - **Apple M5 Max (128 GB, 40-core Metal):** **41.8 tok/s** plain decode / **68.6–80.8 tok/s** lossless 3-token MTP (`1.76–1.88×`), OpenAI SSE **70.6 tok/s** & Anthropic **65.5 tok/s**.
  - **Native Tekken v15 chat, reasoning & tool calling in `siphon serve`:** Official `InstructTokenizerV15` framing (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[THINK]`/`[/THINK]`, streaming parallel `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`), OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` support, and **bit-exact 2-slot KV+GDP prefix caching** on both CUDA and Metal (verified live in `pi` with **96–98% token reuse** and OpenAI `cached_tokens` reporting).
- **Qwen4-35B-A3B CUDA prefill & decode speedups + host-KV determinism:**
  - **RTX 5090 flagship NVFP4:** **532.9 tok/s** plain decode (`1.88 ms/tok`, up from `505.4 tok/s`), **45,940 tok/s** 8K prefill, and **46,000 tok/s** 32K prefill (`712.3 ms`, up from `40,639 tok/s` / `+13.2%`).
  - Wired `256×192` cooperative TMA FP8 GEMM, 288-thread `128×128` TMA FP8 GEMM, `mbar_wait_sleep` + odd-k64 TMA overlap, 512-col L2-tiled NVFP4 expert down-projection with fused slice combine, VRAM-cached embeddings (with `>= 4 GiB` headroom guard), and `aux_stream` overlap for GDN `in_proj_b/a` + FP8 shared-expert MLP.
  - **Bit-exact `--kv fp8-host` determinism:** Replaced atomic host-KV group deduplication with deterministic ballot+scan and in-place Batcher odd-even mergesort (`0.0` max logit diff across repeated `--kv fp8-host` and GPU `--kv fp8` runs).
- **Crate consolidation:** Renamed `siphon-cuda` to cross-platform `siphon-runtime`, removed legacy `siphon-mlx` and handwritten `siphon-metal` leaf crates, and introduced `siphon-kernels` for model-driven cross-platform kernel emission & caching.

## [0.2.1] — 2026-12-17
- Optimized MTP verify `linear_rows`, `sm_120a`/`sm_89` INT8 dense kernels, HINT4XL PDL & k128 MoE kernels, mmap PLE overlap, and `sm_89` FP8 `warp_rows`.

## [0.2.0] — 2026-12-17
- Added `sm_86` (RTX 3090) & `sm_80` (A100) native INT8 Tensor Core support, `HINT4XL` 4.625-bpw near-FP8 mode, and Docker git dependency support.

## [0.1.0] — 2026-12-10
- Initial public release of Siphon with Qwen4-35B-A3B NVFP4 & Inkling 2 Mini CUDA runtimes, continuous batching, MTP/DFlash speculative decoding, and 1M–8.4M token KV context.
