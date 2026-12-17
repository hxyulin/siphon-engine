# Qwen4-35B-A3B on Siphon

One RTX 5090 with 32 GiB VRAM can reserve the full 1,048,576-token context in GPU memory and decode a short prompt at 503.2 tok/s (`0.30 GiB` free). With 128 GB of system RAM, offloading FP8 keys and values to pinned memory brings the planned aggregate capacity to about 8.4 million tokens across multiple streams. On 24 GB cards (RTX 4090 `sm_89` and RTX 3090 `sm_86`), both `NVFP4` and near-FP8 `HINT4XL` fit 100% resident with zero expert offload.

## Architecture

Qwen4-35B-A3B has 40 language-model layers, arranged as ten repetitions of three Gated DeltaNet layers and one Qwen Sparse Attention layer. Each layer routes a token to eight of 256 experts and also runs a shared expert. The PLE and bundled MTP layers contribute additional weights beyond the 35B base model. [RadixArk checkpoint and architecture](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4).

| Component | How Siphon runs it |
| --- | --- |
| 30 Gated DeltaNet (GDN) layers | Each stream carries a fixed-size recurrent matrix and convolution history. FP16 state storage uses about 30 MiB per stream for the recurrent matrices, with updates computed in FP32. |
| 10 Qwen Sparse Attention (QSA) layers | An indexer ranks context positions. Decode reads up to 2,048 selected K/V positions per layer. With host KV, compressed indexer keys stay on the GPU. |
| Mixture of experts (MoE) | NVFP4 expert weights reduce resident weight memory. Grouped expert kernels combine routed work across rows for prefill and batched decode. |
| Per-layer n-gram embedding (PLE) | The FP8 n-gram table supplies bigram and trigram features at the second layer. Its convolution adds a small fixed state per stream. |
| Multi-token prediction (MTP) | The bundled layer drafts novel continuations adaptively. 3-tier prompt lookup (`7 → 15 → 31`) drafts up to 31 tokens from matching text, so the target can verify up to 32 rows (`MAX_QWEN4_VERIFY = 32`) in one lossless round. Siphon can also load a compatible DFlash 2 drafter. |

The Linux runtime is a native Rust binary backed by Laminar kernels JIT-compiled and cached on demand (with optional separate `--kernels` packs or `--features aot-embed`). It requires an NVIDIA driver and model files at runtime. Checkpoint weight loading took under 7 seconds in the reported setup. KV allocation and graph warmup contribute separately to time until the server is ready.

Blackwell (`sm_120a`) uses warp-specialized TMA Stream-K (`128×192`, `128×128`) and deterministic Split-K (`64×128`) native `mxf4nvf4` Tensor Core instructions for the NVFP4 dense path, outperforming FP8 dense prefill at every context length (`4K` through `128K`). The kernel audit (`scripts/pdl_audit.py` + `cuobjdump`) verifies zero programmatic dependent launch (PDL) failures across all 213 audited kernels and zero register spills (`STACK:0 LOCAL:0`) on both `sm_120a` and `sm_89`. The HTTP server (`siphon serve`) exposes OpenAI-compatible and Anthropic-compatible text, tool calling, multimodal image/video (`--vision`), zero-VRAM host-RAM prefix caching, and batched MTP speculative decoding (`K=3` up to 64 streams; plain continuous batching up to 128 streams).

## Benchmarks

The runs used one RTX 5090, 128 GB of system RAM, and the Qwen4-35B-A3B NVFP4 checkpoint. `siphon bench` used `--weights nvfp4 --kv fp8 --gdn-state fp16 --lm-head nvfp4`, with changes shown below. Decode throughput counts generated tokens after prefill. Reserved capacity is the size of the KV allocation. Filled context is the number of input tokens in that allocation.

### Single-stream decode

| KV | Reserved capacity | Input | Plain | Adaptive MTP |
| --- | ---: | --- | ---: | ---: |
| GPU FP8 | 4,096 | Short prompt | 505.4 tok/s (1.98 ms/tok) | See workloads below |
| GPU FP8 | 1,048,576 | Short prompt | 503.2 tok/s (1.99 ms/tok) | — |
| Host FP8 | 1,048,576 | Short prompt | 479.8 tok/s | 919.8 tok/s |
| GPU FP8 | 135,168 | 128K filled | 418.6 tok/s | — |
| Host FP8 | 1,048,576 | 128K filled | 337.4 tok/s | 575.1 tok/s |

The all-GPU 1M run reported 29.73 GiB used in the CUDA pool and 0.30 GiB free on the device. The host-KV 128K run reported 9.96 GiB free.

### Adaptive MTP and 3-tier prompt lookup (`w = 32`)

The parity runs matched 100% of output tokens from plain decode at the same target precision and sampling settings, for both greedy decoding (256 tokens) and coupled sampling at temperature 0.7 (32 tokens), across both FP8-dense and NVFP4-dense configurations. With coupled sampling, the draft and target use the same randomness for each position and target verification controls every emitted token.

| Workload | Decode | ms/tok | Output tokens | Lookup acceptance | Tokens/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Novel prose | 741.8 tok/s | 1.35 | 254 | — | 2.54 |
| Novel code | 928.7 tok/s | 1.08 | 257 | — | 3.29 |
| Write unit tests for existing code (4.3K input) | 937.2 tok/s | 1.07 | 513 | 63.9% | 3.61 |
| Math reasoning | 1,024.9 tok/s | 0.98 | 259 | — | 3.87 |
| Extract structured JSON from Rust source | 1,423.5 tok/s | 0.70 | 508 | 58.7% | 6.86 |
| Refactor `prompt_lookup.rs` (4.3K-token input) | 1,963.2 tok/s | 0.51 | 516 | 88.3% | 12.59 |
| Code edit (`edit.txt`, 1.1K-token input) | 2,781.3 tok/s | 0.36 | 281 | 100.0% | 21.62 |
| Proofread `AGENTS.md` (1.1K-token input) | 2,828.3 tok/s | 0.35 | 511 | 100.0% | 24.33 |

The last three tasks preserve long spans of the input, allowing 3-tier prompt lookup (`7 → 15 → 31`) to ramp up to 32-token verification rounds. Use the novel-code and unit-test rows for generation that mostly writes new text.

### Prefill

Blackwell TMA Stream-K NVFP4 (`--weights nvfp4`) now outperforms FP8 dense (`--weights fp8`) at every prompt length while using ~0.6 GiB less VRAM (`18.29 GiB` vs `18.86 GiB` model weights).

| Prompt tokens | FP8 dense time | FP8 dense tok/s | NVFP4 TMA time | NVFP4 TMA tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 91.36 ms | 44,832 | 88.40 ms | 46,335 |
| 16,384 | 401.74 ms | 40,783 | 387.51 ms | 42,280 |
| 32,768 | 834.97 ms | 39,245 | 806.32 ms | 40,639 |
| 130,869 | 3,762.87 ms | 34,779 | 3,634.87 ms | 36,004 |

### Batched decode

Plain batched decode steps in `siphon bench` (`--weights nvfp4 --kv fp8|fp8-host --gdn-state fp16 --lm-head nvfp4`). `B` is the number of active concurrent streams. `B = 8` also passes 100% bit-exact heterogeneous batch parity against single-stream decode.

| KV | Capacity per stream | B | Aggregate tok/s | Tok/s per stream | ms/step | Free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU FP8 | 4,096 | 8 | 1,901 | 237.6 | 4.21 | 10.49 GiB |
| GPU FP8 | 4,096 | 16 | 2,868 | 179.3 | 5.58 | 9.93 GiB |
| GPU FP8 | 4,096 | 32 | 4,074 | 127.3 | 7.85 | 8.77 GiB |
| GPU FP8 | 4,096 | 64 | 5,267 | 82.3 | 12.15 | 6.40 GiB |
| GPU FP8 | 4,096 | 128 | 6,845 | 53.5 | 18.70 | 1.59 GiB |
| Host FP8 | 16,384 | 16 | 2,595 | 162.2 | 6.17 | 10.33 GiB |
| Host FP8 | 16,384 | 64 | 4,217 | 65.9 | 15.18 | 8.41 GiB |
| Host FP8 | 16,384 | 128 | 4,814 | 37.6 | 26.59 | 5.86 GiB |

The host-KV `B = 128` run reserves 2,097,152 positions in total (`5.86 GiB` VRAM free). Both `siphon bench` and `siphon serve` support up to 128 concurrent streams.

### Accuracy and live serving evaluation (vs. reference model)

End-to-end HTTP evaluation on the full **GPQA Diamond** dataset (**198 questions**) served through `siphon serve` on one RTX 5090 (32 GiB VRAM, 128 GB RAM) with Qwen4's official `generation_config.json` thinking sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, default thinking effort):

| Configuration | Questions | Accuracy | Non-truncated accuracy | Truncated | Loops / unparsed | Output tokens (avg / max) | Aggregate decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Published Qwen4-35B-A3B (reference)** | 198 | **86.9%** | — | — | — | — | — |
| **Siphon `B=64`, `--kv nvfp4-host --weights fp8`, batched MTP `K=3`, `max_tokens=65536`** | **198** | **`175/198` (88.38%)** | **`175/193` (90.67%)** | `5/198` (2.5%) | **`0` / `0`** | `1,559,023` (`7,874` / `65,536`) | **`526.6 tok/s`** |
| Baseline `B=8`, `--preset balanced --vision`, plain batch, `max_tokens=16384` | 32 | `25/32` (78.1%) | `23/25` (92.0%) | `7/32` (21.9%) | `0` / `0` | — | `609.2 tok/s` |

Key findings from the 198-question `B=64` run (`--streams 64 --queue 256 --kv nvfp4-host --weights fp8 --default-max-tokens 65536`):

- **Matches and slightly exceeds reference accuracy (`+1.48 pp`):** `88.38%` across all 198 questions with NVFP4 MoE experts, FP8 dense projections, FP16 GDN state, 4-bit host-RAM VMM pooled KV (`nvfp4-host`), and lossless batched MTP (`K=3`, `1.8–3.1` tokens/round).
- **Zero degeneration across 1.56M generated tokens:** `0` repetition loops and `0` unparsed stopped responses across all 198 traces up to 65,536 tokens (`10.63M` pooled token capacity across 64 slots, `~56.1 GiB` peak host RSS, `31.5 / 32.6 GiB` VRAM, zero OOMs).
- **Why 64K default max tokens matters:** At a 16K output cap, 21.9% of GPQA Diamond traces were cut off mid-thought; raising the serving preset default to `65,536` drops truncation to 2.5% while preserving the `>90%` non-truncated accuracy.
- **Prefix caching + batched MTP (`B=8`, `--preset balanced --vision`):** Shared system-prompt batching hits `8/8` host-RAM prefix cache entries (`178/199` text, `178/328` multimodal, `322/353` Turn-2 multimodal with zero vision re-encoding) at **`838.2 tok/s`** aggregate decode (`per_round = 2.21–2.82`). The 64 MiB host vision embedding cache serves repeated images/frames in `0.06 ms`, and batched multi-frame CUDA vision encoding speeds up 16-pair video by `1.68×`.

### HINT4XL: near-FP8 quality in 4.625 bpw (`sm_86`, `sm_89` & `sm_120a`)

Siphon also runs [`OpensourceWTF/Qwen4-35B-A3B-HINT4XL`](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4XL) (`L4G16M8-H256-B256F` 4.625-bpw LUT experts + `HINT8` trunk and bundled MTP) via custom INT8 Tensor Core MMA (`mma.m16n8k32.s32.s8.s8.s32`) prefill and fused-H256 `dp4a` decode kernels (emitted by Laminar, 24 kernels, 0 register spills across `sm_86`, `sm_89`, and `sm_120a`).

**Why INT8 MMA beats FP8 on consumer GeForce GPUs:** On Ampere (`RTX 3090`), there are no native FP8 Tensor Cores (`142 TF/s` FP16 MMA), whereas `INT8 × INT8` with exact INT32 accumulation runs natively at **`284 TOP/s` (2.0× FP16)** — making `HINT4XL` **+36.7% faster than NVFP4 on 4K prefill (`9,370` vs. `6,857 tok/s`)**. On Ada (`RTX 4090`) and consumer Blackwell (`RTX 5090`), NVIDIA throttles `FP8 × FP8` with FP32 accumulation to **half rate** (`330` and `419 TFLOP/s`), whereas `INT8 × INT8` runs at **full rate** (`660` and `838 TOP/s` — **2.0×** FP8-F32). That 2× INT8 headroom absorbs the `prmt.b32` 256-row SMEM LUT decode and H256 Walsh-Hadamard rotation (`303–326 TFLOP/s` isolated prefill and `885 GB/s` — `92.7%` of the empirical `954.5 GB/s` GDDR6X ceiling — in isolated 24-layer cold-DRAM `gate_up_swiglu` decode on RTX 4090), while keeping the entire 35B model 100% resident in 24 GB VRAM (`19.53–20.10 GiB` weights) where 8-bit `FP8-b128` (`~34.1 GiB`) spills over PCIe.

Exact teacher-forcing quality against full-vocabulary F32 BF16 log-probs (2,047 positions per corpus, identical FP8 PLE table, `kv=fp8`, `gdn=fp16`):

| Checkpoint | Pool VRAM | WikiText-2 KL | Code KL | Math KL | **3-Corpus Mean KL** | **Avg Top-1 Agree** |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Reference** | ~71.0 GiB | `0.00000` | `0.00000` | `0.00000` | **`0.00000`** | **`100.00%`** |
| **FP8-b128 (simulated 8-bit)** | ~34.1 GiB *(spills 4090/5090)* | `0.03352` | `0.02562` | `0.03734` | **`0.03216`** | **`95.05%`** |
| **`HINT4XL` (`bf16` dense)** | **21.66 GiB** | **`0.03473`** | **`0.02846`** | `0.04223` | **`0.03514`** | **`94.85%`** |
| **`HINT4XL` (`fp8` dense)** | **19.53 GiB** *(3.35 GiB free on 4090)* | **`0.04461`** | **`0.03447`** | **`0.03543`** | **`0.03817`** | **`93.65%`** |
| `RadixArk NVFP4` (`bf16` dense) | 21.19 GiB | `0.05020` | `0.03624` | `0.04536` | `0.04393` | `93.99%` |
| `RadixArk NVFP4` (`fp8` dense) | 19.07 GiB | `0.06323` | `0.04163` | `0.04997` | `0.05161` | `93.32%` |
| `ours_rco_down8` (`fp8` dense) | 19.94 GiB | `0.05920` | `0.04502` | `0.06192` | `0.05538` | `93.24%` |

End-to-end resident throughput (`--weights fp8 --lm-head fp8 --kv fp8 --gdn-state fp16`):

| GPU & Config | Free VRAM | 4K Prefill | 16K Prefill | `B=1` Plain Decode | Adaptive MTP (`siphon bench` / `serve`) |
|---|---:|---:|---:|---:|---:|
| **RTX 3090 · `HINT4XL` (`nvfp4-all` + INT8 TC)** | `4.26 GiB` | `7,632 tok/s` | — | `220.7 tok/s` | **`485.4 tok/s`** *(bench, `4.33 tok/rd`)* |
| **RTX 3090 · `NVFP4-all` (`nvfp4` head)** | `3.70 GiB` | `6,857 tok/s` *(nvfp4)* | — | **`223.6 tok/s`** (`98.2%` of 4090) | `393.4 tok/s` *(bench, `3.85 tok/rd`)* |
| **RTX 3090 · `HINT4XL` (`fp8` + INT8 TC)** | `3.01 GiB` | **`9,370 tok/s`** *(+36.7%)* | — | `180.7–182.9 tok/s` | `345.7 tok/s` *(bench, `3.74 tok/rd`)* |
| **RTX 4090 · `HINT4XL` (`dp4a`)** | `3.35 GiB` | **`22,373 tok/s`** | **`22,294 tok/s`** | **`228.7 tok/s`** (`66.8%` BW) | **`524.2 tok/s`** *(code bench)* / `345–377+` *(serve, `0` loops)* |
| RTX 4090 · `RadixArk NVFP4` | `3.38 GiB` | — | `22,297 tok/s` | `227.6 tok/s` (`66.0%` BW) | `~350–450 tok/s` |
| **RTX 5090 · `HINT4XL` (`dp4a`)** | `10.60 GiB` | **`39,583 tok/s`** | **`36,447 tok/s`** | **`395.9 tok/s`** (`65.0%` BW) | — |
| RTX 5090 · `RadixArk NVFP4` (`fp8`) | `10.63 GiB` | `45,082 tok/s` | `41,508 tok/s` | `428.1 tok/s` (`69.8%` BW) | `742–2,828 tok/s` *(nvfp4)* |

See [Hardware Recipes — Qwen4-35B-A3B HINT4XL](recipes.md#qwen4-35b-a3b-hint4xl-near-fp8-quality-on-rtx-3090-rtx-4090--rtx-5090) and [Qwen4-35B-A3B on RTX 3090](recipes.md#qwen4-35b-a3b-on-rtx-3090-ampere-sm_86) for ready-to-run `siphon serve` commands (`SIPHON_PLE_DIR` / sibling `NGRAM-HINT4XL`, `SIPHON_HINT4_DECODE=dp4a|w4a16`).

### Run a benchmark

Build the single `siphon` binary as shown in the [installation guide](install.md#qwen4-on-linux). Supply a JSON array (or whitespace/comma-separated list) of Qwen4 token IDs to `--tokens-file`. For example, with 128K prompt tokens in `prompt-128k.json`, this measures NVFP4 TMA Stream-K prefill and plain decode with room for 512 output tokens:

```sh
target/release/siphon bench "$QWEN4_MODEL_DIR" --tokens-file prompt-128k.json --capacity 135168 \
  --weights nvfp4 --kv fp8 --gdn-state fp16 --lm-head nvfp4 --no-mtp --steps 512
```

Use `--weights fp8` in place of `--weights nvfp4` for the FP8 prefill comparison. For token parity, use `--mtp --mtp-adaptive --check-parity` in place of `--no-mtp`. The parity flag checks greedy output and a coupled sampling run with temperature 0.7, top-p 0.95, top-k 20, and seed 42. Use `siphon plan "$QWEN4_MODEL_DIR" --weights nvfp4 --kv fp8-host --streams 128 --context 16384` to preview both GPU VRAM and pinned host RAM before launching.

## Memory planning

GPU-only FP8 stores both K/V and the index on the GPU at 11.25 KiB per token across 10 QSA layers. With `--kv fp8-host`, the split is 10.625 KiB per token in pinned host RAM and 0.625 KiB per token in VRAM. Both modes use about 31.4 MiB of fixed GDN and PLE state per stream with FP16 state. Weights, CUDA scratch memory, and the optional MTP KV layer also need space.

Once sparse selection uses its full 2,048-position budget, one plain decode step reads about 21.25 MiB of K/V and scales over PCIe per stream across the ten QSA layers. That payload stays constant from 64K to 1M filled tokens. The GPU indexer still searches the context, so total decode time can change with context length.

| GPU-only profile on 32 GiB | Reserved positions | GPU KV and index | Fixed state | Measured free VRAM |
| --- | ---: | ---: | ---: | ---: |
| 1 stream × 1,048,576 | 1,048,576 | 11.25 GiB | 31.4 MiB | 0.30 GiB |
| 16 streams × 4,096 | 65,536 | 0.70 GiB | 502 MiB | 9.93 GiB |
| 128 streams × 4,096 | 524,288 | 5.63 GiB | 3.93 GiB | 1.59 GiB |

The GPU-only capacity envelope on this card is roughly 0.9–1.0 million positions at low concurrency. Adding streams reduces the available KV budget because each slot needs its own fixed state.

At startup, `siphon serve --kv fp8-host` sizes allocations from free VRAM and Linux `MemAvailable`. It reserves the larger of 25% of available host RAM or 4 GiB. A 128 GB machine with about 123 GiB available at startup would budget about 92 GiB for pinned KV. The following capacity targets each reserve 8,388,608 positions. The estimates count the ten target QSA layers and per-stream state. Use the startup line to confirm what fits on the machine.

| Streams × positions per stream | Pinned host K/V | GPU index | Fixed GPU state |
| --- | ---: | ---: | ---: |
| 8 × 1,048,576 | 85 GiB | 5 GiB | 251 MiB |
| 16 × 524,288 | 85 GiB | 5 GiB | 502 MiB |
| 32 × 262,144 | 85 GiB | 5 GiB | 1.00 GiB |
| 64 × 131,072 | 85 GiB | 5 GiB | 2.00 GiB |
| 128 × 65,536 | 85 GiB | 5 GiB | 3.93 GiB |

For Qwen4, `--context` requests the same capacity for each stream. Leave room for the output within that context. With `--context` omitted, `serve` caps its automatic target at 131,072 with GPU KV or 524,288 with host KV. The planner can reduce the requested context or stream count when memory is tight. Check the `loaded Qwen4-35B-A3B` log for the admitted values and pinned host KV, and query `/v1/models` for `max_model_len`.

## Deployment presets

Build `siphon` and set `QWEN4_MODEL_DIR` to the local NVFP4 checkpoint directory. Keep `tokenizer-compat/` with the checkpoint so the server can load the tokenizer. The [installation guide](install.md#qwen4-on-linux) includes the download and build commands.

`siphon serve` supports high-level presets via `--preset`:

| Preset | Streams / Queue | Dense weights (`--weights`) | KV (`--kv`) | Default max tokens | Notes |
| --- | --- | --- | --- | ---: | --- |
| `balanced` | `8` / `16` | `auto` (FP8 dense) | `auto` (`nvfp4-host`) | `65,536` | General multi-stream text + `--vision`, batched MTP `K=3`, host prefix cache |
| `throughput` | `32` / `64` | `auto` (FP8 dense) | `auto` (`nvfp4-host`) | `65,536` | High-concurrency RAM-backed KV + batched MTP `K=3` |
| `latency` | `1` / `8` | `auto` (FP8 dense) | `fp8` (GPU VRAM) | `65,536` | Single-stream lowest latency + adaptive MTP `w=32` |
| `low-vram` | `4` / `8` | `nvfp4` (`fp8` with `--vision`) | `auto` (`nvfp4-host`) | `16,384` | Constrained VRAM + `--ple mmap` |

Explicit flags override any preset setting. `siphon serve` also supports `--weights nvfp4|nvfp4-all` (fastest TMA prefill / lowest dense VRAM, defaults `--lm-head nvfp4`), `--weights fp8`, optional `--weights int8` / `--lm-head int8` (per-row symmetric INT8 via native `dp4a` + `mma.m16n8k32.s8`), `--gdn-state fp16|bf16|fp8|f32` (defaults to `fp16`), `--kv fp8|fp8-host|nvfp4-host|bf16`, `--vision` (images, GIFs, and video containers), and up to `--streams 128`. Use `siphon plan` with the same flags to preview VRAM and pinned host RAM before starting.

### Interactive coding agent

Use one GPU-KV stream for an interactive client. A checkpoint with bundled MTP enables adaptive MTP and 3-tier prompt lookup (`w = 32`) by default. Point the client at `http://127.0.0.1:8000` with model ID `qwen4-35b-a3b`. [OpenAI and Anthropic client setup](clients.md).

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 \
  --kv fp8 --gdn-state fp16 --streams 1 --context 131072
```

For a 1M interactive capacity request with bundled MTP, set `--kv fp8-host --context 1048576`.

### 1M all-on-GPU

Request the full 1,048,576-token context in GPU FP8 VRAM (`--weights nvfp4` frees enough VRAM for 1M tokens on a 32 GiB RTX 5090 when the drafter is disabled):

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 \
  --kv fp8 --gdn-state fp16 --streams 1 --context 1048576 --draft off
```

### 16-stream GPU server

Use 4,096 positions per stream for short requests. The worker batches plain decode across active streams.

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 \
  --kv fp8 --gdn-state fp16 --streams 16 --context 4096 --draft off --queue 16
```

### 16-stream 512K host-offload server

Request 524,288 positions per stream. With all 16 slots admitted, budget about 85 GiB of pinned K/V and 5 GiB for the GPU index, plus weights, fixed state, and scratch space.

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 \
  --kv fp8-host --gdn-state fp16 --streams 16 --context 524288 --draft off --queue 16
```

### Max-throughput 128-stream server

`siphon serve` supports up to 128 concurrent Qwen4 streams (`6,845 tok/s` aggregate in GPU-KV benchmarks, `4,814 tok/s` in 16K/stream host-KV benchmarks):

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 \
  --kv fp8 --gdn-state fp16 --streams 128 --context 4096 --draft off --queue 128
```

For 128 concurrent streams with 16K context per stream (2.1M total tokens, ~21.3 GiB pinned host RAM), change `--kv fp8 --context 4096` to `--kv fp8-host --context 16384`. To benchmark 128 streams directly without HTTP overhead:

```sh
target/release/siphon bench "$QWEN4_MODEL_DIR" --batch 128 --capacity 4096 \
  --weights nvfp4 --kv fp8 --gdn-state fp16 --lm-head nvfp4 --no-mtp --steps 512
```

### Check the server

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 2 + 2?"}],"reasoning_effort":"none","max_tokens":32}'
```

## Engineering writeup outline

1. **Fit the model on 32 GiB.** Follow one token through GDN, QSA, PLE, and MoE. Show resident weights, slot state, KV and index bytes, CUDA pool usage, and free VRAM at the 1M allocation.
2. **Keep long-context PCIe reads bounded.** Derive the 21.25 MiB payload from the 2,048 selected positions and ten QSA layers. Plot filled-context decode against GPU KV and show how pinned memory changes aggregate capacity.
3. **Show where Blackwell saves time.** Trace the NVFP4 Tensor Core prefill and decode paths, TMA, and programmatic dependent launch (PDL). Identify which kernels the PDL and register-spill audits cover, then compare FP8 and NVFP4 prefill with the same prompts.
4. **Explain lossless speculation.** Describe MTP, DFlash 2, the 16-row prompt-lookup verify path, and coupled sampling. Publish greedy and sampled token parity with the draft settings, seeds, acceptance, and tokens per round. Include both novel and copy-heavy workloads.
5. **Measure the serving path.** Compare fixed-batch engine steps with continuous HTTP traffic. Record time to first token, per-stream rates, aggregate throughput, and admitted capacity. Record the engine and checkpoint revisions, driver, PCIe link, prompt token counts, and generated token counts with each result.
