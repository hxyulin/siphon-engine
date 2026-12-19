# Changelog

All notable changes to **Siphon** are documented in this file.

## [0.3.1] — 2026-12-19

### Highlights
- **Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-NVFP4`) + DFlash-2 speculative decoding + 1M NVFP4 KV cache on CUDA & Apple Silicon Metal:**
  - Full 52-layer hybrid SWA-2048 + global NoPE attention + gated attention + ModelOpt `W4A16_NVFP4` runtime emitted from Laminar's unified 30-kernel `stdlib/muse_glimmer.lam` (zero spills / 0 `LDL`/`STL` on `sm_120a` & `sm_89`).
  - **NVIDIA RTX 5090 (32 GB, `sm_120a`):** **97.2 tok/s** plain decode, **184.6 / 366.9 / 723.1 tok/s agg** batched dense decode (`B = 2 / 4 / 8`, 93–95% linear scaling; **614.0 tok/s** at `B = 8 × 4K`), **406.2 tok/s** DFlash-2 (**64/64 exact greedy parity** including at `4K` SWA-2048 wrap), **10,105 tok/s** 4K / **8,429 tok/s** 16K / **7,902 tok/s** 22K cold prefill (2-stage `cp.async` `BM=128` Blackwell QAT `W4A4` kernels up to `1,068 TFLOPS`), **`38.5 ms`** cached multi-turn TTFT (`99.7%` cached), **213–298 tok/s** at 22K context, **407–576 tok/s** live tool calling, and up to **3.5M–3.8M aggregate GPU NVFP4 KV context** (`21.9 GiB` 4K-vision peak at 1M).
  - **NVIDIA RTX 4090 (24 GB, `sm_89`):** **55.8–56.4 tok/s** plain decode (~92% memory-bandwidth ceiling), **238.0–238.4 tok/s** DFlash-2, **1,967 tok/s** cold 22K prefill (`M=64` `W4A16` BF16 TC at `132 TFLOPS`), **`58.9 ms`** cached multi-turn TTFT, **111–125 tok/s** at 22K context, **289–401 tok/s** live tool calling, and **formally proven full 1M NVFP4 KV + `--vision` (even 4096-token 4K images) + DFlash-2 + 4 concurrent streams** inside **24 GB VRAM** (`<= 22.03 GiB` worst-case peak, `>= 1.53 GiB` spare; up to **1.55M** max aggregate context at `B = 1`).
  - **Continuous batching, formal 24 GB VRAM proof & SWA-2048+32 fix:** Wired `MuseGlimmerCudaModel` into Siphon's `BatchModel` continuous-batching scheduler (`serve/engine/batch.rs`) with dynamic shared global KV pooling, multi-savepoint host-RAM SWA prefix snapshot LRU (preventing side-channel cache misses), lossless `-1.86 GiB` worst-case VRAM reductions (host-resident `embed_tokens` + DFlash selector codebooks + SWA snapshots, chunked `N=2048` ViT MLP + aliased & auto-released `VisionScratch`), static `MuseGlimmerVramBudget` runtime verification, and SWA-2048+32 (`2080`) ring slack eliminating draft-rejection SWA overwrites at `pos >= 2048` on both CUDA and Metal.
  - **Apple M5 Max (128 GB, Metal 4 Neural Accelerators):** Automatic **Metal 4.0 `mpp::tensor_ops::matmul2d`** hardware Neural Accelerator acceleration on Apple M5+ (with seamless fallback to MSL 3.1 on M1–M4 / `SIPHON_METAL3=1`): **33.6 tok/s** plain decode (~95% practical ceiling), **60.0 tok/s** DFlash-2 (`78.8 ms/rd`, **1.79×** faster than plain decode), **84–99 tok/s** live `siphon serve` tool calling, **286.7 tok/s** prefill, and **64/64 exact greedy parity**.
  - **Long-context, sampling, prefix caching & vision:** Upgraded `mg_gqa_attn_{bf16,nvfp4_splitk}` and `mg_dflash_attn_bf16` to 4-warp GQA-16 BF16 Tensor Core FlashAttention/FlashDecoding (`5.5–9.9×` faster), added `M=64` `W4A16` + Blackwell `W4A4` prefill GEMMs (`chunk=512`), GPU-side `mg_sample_topkp_dflash_f32` coupled rejection sampling (`170 µs`, `124 B` DtoH vs `12.93 MB`), exact in-place KV + `90 MiB` SWA/DFlash prefix caching (image-hash-aware), and Muse Glimmer 1.5's 50-layer MXFP8/NVFP4 perception vision encoder (`--vision`, `1.61 GiB` VRAM, OpenAI `image_url` + Anthropic `image` blocks).
  - **Muse Glimmer 1.5 `siphon serve` protocol:** Recipient-routed reasoning/commentary/user/ATEM XML tool-call parsing verified end-to-end across OpenAI (`/v1/chat/completions`, SSE streaming, forced `tool_choice`, multi-turn tool results) and Anthropic (`/v1/messages` thinking + `tool_use`), including `reasoning_effort` → `Reasoning strength` mapping and `<|end_of_text|>` + `<|eot|>` stop handling.
  - Exact 0-ULP `k256` Split-K `W4A16` CUDA Tensor Core kernels (`1,581–1,615 GB/s` on `mlp_down`, `o_proj`, `qkvg`, and fused `gate_up_swiglu`), fused DFlash-2 `qkv` & `gate_up_swiglu`, 1-warp zero-barrier attention, and GPU-side greedy argmax across `siphon bench` and `siphon serve`.
- **Mistral 5 (`NemoChonk-Nano-95B-A7B`) 32 GB VRAM & 1M–2M context support:**
  - Added full-768 `Sigma_lat` & `GH^0.5` LDLQ quantization recipes (`24G` / `32G` / `1M` variants) and `Int4` VRAM + `Fp8Host` DSA indexer unlocking 1M–2M context on 32 GB GPUs.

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
