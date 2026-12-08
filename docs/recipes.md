# Hardware Recipes

For Qwen4-35B-A3B NVFP4, see the [RTX 5090 deployment recipes](#qwen4-35b-a3b-on-rtx-5090).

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
