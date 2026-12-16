# Hardware Recipes

For Qwen4-35B-A3B, see the [RTX 5090 NVFP4 recipes](#qwen4-35b-a3b-on-rtx-5090), the [RTX 3090 Ampere recipes](#qwen4-35b-a3b-on-rtx-3090-ampere-sm_86), and the [RTX 3090 / 4090 / 5090 HINT4XL near-FP8 recipes](#qwen4-35b-a3b-hint4xl-near-fp8-quality-on-rtx-3090-rtx-4090--rtx-5090).

The Inkling 2 Mini recipes cover each supported GPU. Their speeds are measured on `inkling-2-mini` / [`hxyulin/Inkling-2-Mini-Fast-NVFP4`](https://huggingface.co/hxyulin/Inkling-2-Mini-Fast-NVFP4) with Inco AI's DFlash 2 drafter ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)).

Before launching, you can inspect the exact VRAM breakdown and context ceiling for any machine with:

```sh
target/release/siphon plan <model-dir> --drafter <dflash2-dir> --output-projection mxfp8
```

> **Checkpoints & Drafters:**
> - `<model-dir>` is either the official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) checkpoint or [`hxyulin/Inkling-2-Mini-Fast-NVFP4`](https://huggingface.co/hxyulin/Inkling-2-Mini-Fast-NVFP4) (same weight sizes and formats, ~3.9× shorter reasoning traces).
> - `<dflash2-dir>` is [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2). Omit `--drafter` to use the checkpoint's bundled DSpark draft instead.
> - **Lossless vs. relaxed speculation:** `--spec-beta 1.0 --spec-tree` keeps the target model's exact filtered sampling distribution. Changing `--spec-beta 1.0` to `--spec-beta 0.80` trades a slight distribution relaxation for +10–20% higher sampled decode speed.

---

## RTX 5090

*32 GB GDDR7 · 1.79 TB/s · `sm_120a` (default build)*

### 1. Fastest single-user / coding agent (lossless)

Best all-around recipe for Claude Code, Codex, or interactive coding on a 32 GB card. Uses MXFP8 output projections, NVFP4 LM head and draft weights, FP8/quantized prefill, lossless tree speculation, 4 streams (so background agent calls don't evict the main conversation), and a 12 GiB host prefix cache.

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv fp8 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --spec-beta 1.0 --spec-tree \
  --streams 4 --host-cache 12 --cache-dir /var/cache/siphon \
  --host 0.0.0.0 --port 8000
```

- **Measured speeds:** **885 tok/s** greedy code (`anyhow` 10.7K) · **715 tok/s** sampled `T=0.8` lossless · **616 tok/s** sampled `T=1.0, min_p=0.05` lossless · **384 tok/s** plain decode (ctx 0) · **34,316 tok/s** prefill (4K) / **32,669 tok/s** (16K).
- **Context:** ~655K–729K shared KV pool positions (FP8 KV).

### 2. Maximum sampled speed (relaxed speculation + prose fallback)

Same fast weights/prefill profile, switching to `--spec-beta 0.80` for higher sampled acceptance and `--fallback` so unpredictable prose drops to plain decode automatically.

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv fp8 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --spec-beta 0.80 --spec-tree --fallback \
  --streams 4 --host-cache 12 \
  --host 0.0.0.0 --port 8000
```

- **Measured speeds:** **805 tok/s** sampled code at `T=0.8` (10.7K) / **718 tok/s** at 32K.

### 3. Full 1M context on 32 GB

Switches global KV caches to NVFP4 (9 KiB/pos instead of 16 KiB/pos) with native Blackwell NVFP4 prefill attention, hitting the model's full `1,048,576` token context limit on a single 32 GB card.

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv nvfp4 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp4 \
  --spec-beta 1.0 --spec-tree \
  --streams 2 --host-cache 12 \
  --host 0.0.0.0 --port 8000
```

- **Context:** Full **1,048,576** positions per request.

### 4. Exact-reference baseline (default flags)

Zero extra approximations beyond the default FP8 dense weights and FP8 KV cache, with BF16 output projections and the bundled DSpark draft:

```sh
target/release/siphon serve <model-dir> --host 0.0.0.0 --port 8000
```

- **Measured speeds:** **356 / 303 tok/s** plain decode (ctx 0 / 32K) · **875 tok/s** greedy code (with `--output-projection fp8`) · **16,203 tok/s** BF16 prefill (8K) · **661,504** context.

---

## RTX PRO 6000 Blackwell

*96 GB GDDR7 · 1.79 TB/s · `sm_120a` (default build)*

### 1. Multi-user / agent swarm serving (32 streams, lossless batched DFlash 2)

Full 32-stream continuous batching with batched DFlash 2 speculation, confidence-grouped micro-batches, and a **4.67M-position** shared FP8 KV pool (capped at `1,048,576` per individual request).

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv fp8 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --spec-beta 1.0 --spec-tree --group-by-confidence \
  --streams 32 --host-cache 32 --cache-dir /var/cache/siphon \
  --host 0.0.0.0 --port 8000
```

- **Measured live `siphon serve` throughput (`T=0.8, p=0.95`):** `C=1` **390** · `C=8` **884** · `C=16` **1,134** · `C=32` **1,232 tok/s** (p50 TTFT 1.35 s).
- Swap `--spec-beta 1.0` → `--spec-beta 0.80` for `C=1` **437** (p50 user 509 tok/s) · `C=32` **1,314 tok/s**.
- **Prefill:** **36,053 tok/s** (4K) · **33,975 tok/s** (16K) · **31,929 tok/s** (32K).

### 2. Massive shared KV pool (`8.29M` positions, long-context multi-agent)

Stores global KV caches in NVFP4 with native Blackwell FP4 prefill attention. Tested live serving 8 concurrent 162K-token requests (`1.30M` simultaneous prompt tokens) without swapping.

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv nvfp4 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp4 \
  --spec-beta 1.0 --spec-tree --group-by-confidence \
  --streams 32 --host-cache 32 --cache-dir /var/cache/siphon \
  --host 0.0.0.0 --port 8000
```

- **Context:** **8,292,352** pooled positions (`8,132,608` with prefix cache), up to **1,048,576** per request.
- **Measured batched decode (`B=32, 16K`):** **1,632 tok/s** (`+10.4%` over FP8 KV; **1,663 tok/s** with `--kv nvfp4-all`).

### 3. Fastest single-stream interactive / coding

Minimizes multi-stream overhead while keeping 4 slots for parallel background agent calls and 1M context per request:

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv fp8 --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --spec-beta 1.0 --spec-tree \
  --streams 4 --host-cache 16 --cache-dir /var/cache/siphon \
  --host 0.0.0.0 --port 8000
```

- **Measured speeds:** **883 tok/s** greedy code (`anyhow` 10.7K) · **829 tok/s** `T=0.6` · **706 tok/s** `T=0.8` · **648 tok/s** `T=1.0, min_p=0.05` (lossless tree) · **36,053 tok/s** prefill (4K).

---

## RTX 4090

*24 GB GDDR6X · 1.01 TB/s · `sm_89` (auto-detected on native builds, or pass `SIPHON_CUDA_ARCH=sm_89` when cross-compiling)*

The `sm_89` build uses native Ada FP8 Tensor Cores for prefill attention, dense GEMMs (`--prefill-dense fp8`), and MoE grouped GEMMs (`--expert-activations fp8`, using overflow-proof 660 TFLOP/s `f16`-acc FP8 MMA for NVFP4 layers 0–19 and 330 TFLOP/s `f32`-acc FP8 MMA for MXFP8 layers 20–23). Note that `sm_89` uses `--expert-activations fp8` (not `quantized`).

### 1. Full 1M context + fastest Ultra profile (recommended)

Packs NVFP4 expert scales to 4-bit offsets (`--nvfp4-scales 4bit`), requantizes the 4 MXFP8 expert layers to NVFP4 at load time (`--mxfp8-experts nvfp4`), and stores KV in group-32 NVFP4 (`--kv nvfp4-g32`), unlocking the model's full **1,048,576** context alongside 4 streams, L2 RAM + L3 NVMe prefix caching, and DFlash 2 speculation:

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --nvfp4-scales 4bit --mxfp8-experts nvfp4 --kv nvfp4-g32 \
  --prefill-dense fp8 --expert-activations fp8 --prefill-attention fp8 \
  --spec-beta 1.0 --spec-tree --fallback \
  --streams 4 --host-cache 18 --disk-cache 64 --cache-dir /var/cache/siphon \
  --host 0.0.0.0 --port 8000
```

- **Measured speeds:**
  - **Code (`anyhow` 10.7K / 32K):** **601–606 tok/s** greedy (32K: **519 tok/s**) · **446 tok/s** `T=0.8` lossless.
  - **Plain decode:** **231 tok/s** (ctx 0) · **205 tok/s** (32K) · **168 tok/s** (128K) · **98 tok/s** (512K).
  - **Prefill:** **15,608 tok/s** (4K) · **15,151 tok/s** (16K).
  - **Batched decode (`ctx 0 / 4K`):** `B=8` **673 / 588** · `B=16` **961 / 827** · `B=32` **1,417–1,480 / 1,191 tok/s**.
- **Context:** Full **1,048,576** positions (`22.89 GiB` planned with 4 streams + L1/L2/L3 prefix cache).

### 2. Full FP8 KV fidelity (~248K context, 1 stream)

Keeps FP8 KV and original checkpoint expert precisions:

```sh
target/release/siphon serve <model-dir> \
  --drafter <dflash2-dir> --draft-weights nvfp4 \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --kv fp8 --prefill-dense fp8 --expert-activations fp8 --prefill-attention fp8 \
  --spec-beta 1.0 --spec-tree --fallback \
  --host 0.0.0.0 --port 8000
```

- **Context:** **247,808** positions (1 stream). For coding agents that issue parallel background requests, add `--streams 2 --kv mixed --host-cache 12 --cache-dir /var/cache/siphon` (~371K shared KV pool at near-FP8 quality).

---

## 16 GB & 12 GB GPUs (RTX 5080, RTX 5070 Ti, RTX 5070, RTX 4080)

*`sm_120a` (`SIPHON_CLUSTER16=0`, auto-detected on native builds) or `sm_89` · PCIe 5.0 / 4.0 x16*

`--offload-experts N` offloads `N` layer-equivalents (~0.50 GiB VRAM each) of MoE experts to device-mapped host RAM using a per-layer hot/cold split across non-looped layers and a ~0.15 s startup calibration pass that places the most frequently routed experts in VRAM.

### 1. 16 GB GPU (295K context, `--offload-experts 4`)

```sh
target/release/siphon serve <model-dir> \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --mxfp8-experts nvfp4 --nvfp4-scales 4bit --kv nvfp4-g32 \
  --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --offload-experts 4 --spec-beta 1.0 --spec-tree \
  --host 0.0.0.0 --port 8000
```

*(On Ada `sm_89` 16 GB cards such as RTX 4080 / 4060 Ti 16 GB, replace `--expert-activations quantized` with `--expert-activations fp8`. Add `--drafter <dflash2-dir> --draft-weights nvfp4` for an external DFlash 2 drafter.)*

- **Context (16 GB budget):** **126,976** (`--offload-experts 0`), **294,912** (`--offload-experts 4`), **495,616** (`--offload-experts 8`).
- **Measured PCIe 5.0 x16 reference (RTX 5090, `--memory 16 --offload-experts 4`):** **517 tok/s** greedy code (`spec auto`, 1.93× over `268 tok/s` plain decode), **15,319 tok/s** prefill (4K), `15.46 / 15.50 GiB` used after warmup.

### 2. 12 GB GPU (96K–196K context, `--offload-experts 8` or `10`)

```sh
target/release/siphon serve <model-dir> \
  --weights fp8 --output-projection mxfp8 --lm-head nvfp4 \
  --mxfp8-experts nvfp4 --nvfp4-scales 4bit --kv nvfp4-g32 \
  --prefill-dense fp8 --expert-activations quantized --prefill-attention fp8 \
  --offload-experts 8 --spec-beta 1.0 --spec-tree \
  --host 0.0.0.0 --port 8000
```

- **Context (12 GB budget):** **96,256** (`--offload-experts 8`, `11.43 / 11.48 GiB` used) or **196,608** (`--offload-experts 10`).
- **Measured PCIe 5.0 x16 reference (RTX 5090, `--memory 12 --offload-experts 8`):** **301 tok/s** greedy code (`spec auto`, 1.72× over `175 tok/s` plain decode), **12,152 tok/s** prefill (4K).

## Qwen4-35B-A3B on RTX 5090

Set `QWEN4_MODEL_DIR` to the downloaded NVFP4 checkpoint and build the Linux `siphon` binary. [Download and build commands](install.md#qwen4-on-linux).

### One interactive stream

Start a local server with 128K positions and the checkpoint's bundled MTP + 3-tier prompt lookup (`w=32`). In `siphon bench`, adaptive MTP reaches **929 tok/s** on novel code, **1,025 tok/s** on math, and up to **2,828 tok/s** on copy-heavy edit/proofreading workloads.

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --streams 1 --context 131072
```

### 16 streams with GPU KV

Use 4,096 positions per stream for short prompts (`2,868 tok/s` aggregate, `179 tok/s/stream` in `siphon bench`).

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --streams 16 --context 4096 --draft off --queue 16
```

### 16 streams with 512K host KV each

On a 128 GB machine, this requests 8,388,608 positions in total and about 85 GiB of pinned K/V. Check `siphon plan` or the startup log for the admitted capacity and stream count.

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8-host --gdn-state fp16 --streams 16 --context 524288 --draft off --queue 16
```

### 128 streams max throughput

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --streams 128 --context 4096 --draft off --queue 128
```

The [Qwen4 guide](qwen4.md#deployment-presets) also covers the 1M all-on-GPU preset (`--kv fp8 --context 1048576 --draft off`), 128-stream 16K host-KV serving (`2.1M` total tokens), and `siphon bench` commands.

---

## Qwen4-35B-A3B on RTX 3090 (Ampere `sm_86`)

*24 GB GDDR6X · 936 GB/s · `sm_86` (auto-detected on native builds, or pass `SIPHON_CUDA_ARCH=sm_86` when cross-compiling)*

Native `sm_86` (and A100 `sm_80`) builds run all fused Siphon kernels and Laminar's 71 embedded Qwen4/HINT4 kernels directly on Ampere with zero cuBLAS fallback:

- **Branchless 0-ULP E4M3 decode:** replaces `<cuda_fp8.h>` software emulation with a 4-instruction `prmt.b32` + shift + `__hmul2(256.0h)` sequence, keeping `B=1` NVFP4 decode at **98% of an RTX 4090** (`223.6 tok/s` vs `227.6 tok/s`).
- **Prefill MMA:** NVFP4 prefill splits `m16n8k32` E4M3 MMA into `2×` native `m16n8k16` FP16 MMA (`142 TF/s`), while **HINT4XL** executes routed MoE prefill directly on Ampere's **`284 TOP/s` native INT8 Tensor Cores** (`+36.7%` faster 4K prefill than NVFP4).

### 1. Fastest single-user / coding server on RTX 3090 (`HINT4XL` + `nvfp4-all` + bundled MTP)

Combines `OpensourceWTF/Qwen4-35B-A3B-HINT4XL`'s native INT8 Tensor Core routed experts (`0.99 ms/tok` verify slope on `sm_86`) with `nvfp4-all` dense trunk & `nvfp4` LM head, leaving **`4.26 GiB` free VRAM** at `8K` FP8 KV (`3.76 GiB` with MTP) and hitting **485.4 tok/s** adaptive MTP (`+23.4%` faster MTP than `RadixArk NVFP4-all`):

```sh
SIPHON_PLE_DIR="$QWEN4_NVFP4_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights nvfp4-all --lm-head nvfp4 --kv fp8 --gdn-state fp16 \
  --ple mmap --streams 1 --context 16384 --host 0.0.0.0 --port 8000
```

- **Measured RTX 3090 (`sm_86`) speeds (`siphon bench`):** **485.4 tok/s** adaptive MTP (`2.06 ms/tok`, `80.0%` acceptance, `4.33 tok/round`) · **220.7 tok/s** `B=1` plain decode (`4.53 ms/tok`; `219.1 tok/s` at 4K ctx) · **7,632 tok/s** 4K prefill (`537 ms`).

### 2. Peak plain decode (`RadixArk NVFP4-all` + bundled MTP)

Loads `RadixArk/Qwen4-35B-A3B-NVFP4` 100% resident in 24 GB VRAM (`18.62 GiB` weights, `3.51 GiB` free at `8K` FP8 KV with bundled adaptive MTP, zero expert offload):

```sh
target/release/siphon serve "$QWEN4_MODEL_DIR" \
  --weights nvfp4-all --lm-head nvfp4 --kv fp8 --gdn-state fp16 \
  --ple mmap --streams 1 --context 16384 --host 0.0.0.0 --port 8000
```

- **Measured RTX 3090 (`sm_86`) speeds (`siphon bench`):** **393.4 tok/s** adaptive MTP (`2.54 ms/tok`, `75.2%` acceptance, `3.85 tok/round`; `362.5 tok/s` with `--weights nvfp4`) · **223.6 tok/s** `B=1` plain decode (`nvfp4-all`, `4.47 ms/tok`; `222.4 tok/s` with `--weights nvfp4`, `212.2 tok/s` at 4K ctx; `179.9 tok/s` with `--weights fp8 --lm-head fp8`) · **6,857 tok/s** 4K prefill (`597 ms`).

### 3. Fastest prefill & near-FP8 quality on RTX 3090 (`HINT4XL` + `fp8` or optional `int8` dense trunk)

Uses `OpensourceWTF/Qwen4-35B-A3B-HINT4XL` with full 8-bit dense projections to run routed MoE prefill on Ampere's `284 TOP/s` INT8 Tensor Cores while keeping 100% of weights resident (`20.01 GiB` weights with MTP, `2.07 GiB` free at `8K` FP8 KV):

```sh
SIPHON_PLE_DIR="$QWEN4_NVFP4_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights fp8 --lm-head fp8 --kv fp8 --gdn-state fp16 \
  --ple mmap --streams 1 --context 8192 --host 0.0.0.0 --port 8000
```

- **Measured RTX 3090 (`sm_86`) speeds (`siphon bench`):** **9,370 tok/s** 4K prefill (`437 ms`, **+36.7% faster than NVFP4**) · **345.7 tok/s** adaptive MTP (`2.89 ms/tok`, `66.9%` acceptance, `3.74 tok/round`, `0.87 ms/tok` verify slope) · **180.7–182.9 tok/s** `B=1` plain decode (`dp4a`, `186.6 tok/s` with `--lm-head nvfp4`; `169.7 tok/s` with `SIPHON_HINT4_DECODE=w4a16`).
- **Optional per-row symmetric INT8 (`--weights int8` / `--lm-head int8`):** quantizes dense linear weights and/or `lm_head` to per-row symmetric `int8` using native `dp4a` decode and `mma.m16n8k32.s8` prefill Tensor Cores (zero spills). `--weights fp8 --lm-head int8` matches branchless FP8 `lm_head` (`181.0 tok/s`, `0.00 ms` delta), while `--weights int8 --lm-head int8` runs at `9,077 tok/s` 4K prefill / `150.6 tok/s` plain / `246.9 tok/s` MTP (`--weights fp8` remains faster on `B=1` decode due to 130 fused FP8 trunk kernels).

---

## Qwen4-35B-A3B HINT4XL (Near-FP8 Quality on RTX 3090, RTX 4090 & RTX 5090)

[`OpensourceWTF/Qwen4-35B-A3B-HINT4XL`](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-HINT4XL) stores routed MoE experts in 4.625-bpw lookup-table format (`L4G16M8-H256-B256F`) and the dense trunk + bundled MTP layer in `HINT8` (`I8-H256-B256F`). Siphon runs the experts natively on **INT8 Tensor Core MMA** (`mma.m16n8k32.s32.s8.s8.s32`) for prefill and fused-H256 **`dp4a`** for `B=1` decode, reaching **near-FP8 quality** (`0.0351` mean KL vs `0.0322` for 8-bit `FP8-b128` across WikiText-2, code, and math — **26–31% lower KL** than NVFP4) while fitting 100% resident on a **24 GB RTX 3090 or RTX 4090** (where 34.1 GiB `FP8-b128` spills over PCIe).

Point `SIPHON_PLE_DIR` at an existing Qwen4 FP8 PLE directory (such as `qwen4-35b-a3b-nvfp4`) or place the sibling [`OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL`](https://huggingface.co/OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL) table next to the model directory.

### 1. RTX 4090 (24 GB) — recommended single-user / coding server (with bundled MTP)

Loads `HINT4XL` + FP8 dense trunk + bundled `HINT8` MTP (`20.01 GiB` pool weights, `1.56 GiB` free VRAM with 16K pooled FP8 KV across 2 streams). Check the exact budget first with `siphon plan`:

```sh
SIPHON_PLE_DIR="$QWEN4_NVFP4_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights fp8 --lm-head fp8 --kv fp8 --gdn-state fp16 \
  --streams 2 --context 8192 --host 0.0.0.0 --port 8000
```

- **Measured RTX 4090 (`sm_89`) speeds:** **524.2 tok/s** `siphon bench` adaptive MTP (`code.json`, `79.7%` acceptance, `4.63 tok/round`) · **345–377+ tok/s** live HTTP `siphon serve` adaptive MTP (`0` loops) · **228.7 tok/s** `B=1` plain decode (`dp4a`, **100.5%** of NVFP4's `227.6 tok/s`, `66.8%` end-to-end BW; `885 GB/s` / `92.7%` empirical DRAM ceiling in isolated `gate_up_swiglu`) · **22,373 tok/s** (4K) / **22,294 tok/s** (16K) prefill (matching NVFP4's `22,297 tok/s`).
- **Quality vs exact BF16 reference (3-corpus mean):** **`0.0382` KL** (`93.65%` Top-1 agree, `0` repetition loops across 4,237 live generated tokens).
- *Note:* Use bundled adaptive MTP (the default) rather than external DFlash 2 on `HINT4XL` until a dedicated small-batch (`rows <= 8`) dedup kernel is added.

### 2. RTX 4090 / RTX 5090 — maximum fidelity (`bf16` dense trunk, `0.0351` mean KL)

Keeps the dequantized `HINT8` trunk and `lm_head` in BF16 (`21.66 GiB` weights, `1.17 GiB` free on RTX 4090 or `~9.1 GiB` free on RTX 5090), landing within **`0.003` KL (`0.20 pp` Top-1)** of full 8-bit `FP8-b128`:

```sh
SIPHON_PLE_DIR="$QWEN4_NVFP4_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights bf16 --lm-head bf16 --kv fp8 --gdn-state fp16 \
  --streams 1 --context 8192 --draft off --host 0.0.0.0 --port 8000
```

### 3. RTX 5090 (32 GB) — quality-first interactive server (`10.6 GiB` free)

```sh
SIPHON_PLE_DIR="$QWEN4_NVFP4_DIR" \
target/release/siphon serve "$QWEN4_HINT4XL_DIR" \
  --weights fp8 --lm-head fp8 --kv fp8 --gdn-state fp16 \
  --streams 4 --context 32768 --host 0.0.0.0 --port 8000
```

- **Measured RTX 5090 (`sm_120a`) speeds:** **395.9 tok/s** `B=1` plain decode (`dp4a`, `92.5%` of NVFP4+FP8, `65.0%` of 1,792 GB/s GDDR7) · **39,583 tok/s** (4K) / **36,447 tok/s** (16K) prefill (`88%` of Blackwell native FP4).
- Choose **NVFP4** (`--weights nvfp4 --lm-head nvfp4`) on RTX 5090 for raw peak throughput (`505 tok/s` plain / `46.3K` prefill / `1M` GPU KV); choose **HINT4XL** for **near-FP8 fidelity** on both RTX 4090 and RTX 5090.
