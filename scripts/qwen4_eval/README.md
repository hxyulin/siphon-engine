# Qwen4-35B-A3B Quantization Evaluation & Custom Recipe Suite

Self-contained evaluation harness for comparing `Qwen/Qwen4-35B-A3B` across BF16,
official FP8, `RadixArk/Qwen4-35B-A3B-NVFP4` (BF16-dense and `--fp8-dense`), and
custom 32 GB-VRAM-friendly mixed-precision quantizations in Siphon.

## Files

| Script | Purpose |
|---|---|
| `prepare_corpora.py` | Generates 4 deterministic tokenized corpora (`wikitext2.json`, `code.json`, `math_reasoning.json`, `long_ctx_4k.json`) + `manifest.json` using Qwen 4's exact tokenizer (`tokenizer-compat/tokenizer.json`). |
| `run_quant_suite.py` | Orchestrates `target/release/siphon bench` across BF16 (reference F32 log-probs), official FP8, RadixArk NVFP4, `--fp8-dense`, and optional `--extra-model` quants; cleans up per-corpus temp `.bin` files (<4 GiB peak temp disk); benchmarks plain & MTP (`K=2`) throughput; writes `summary.json` and `summary.md`. |
| `quantize_qwen4_custom.py` | Produces custom 32 GB-friendly W4A16 NVFP4 or mixed FP8+NVFP4 checkpoints from BF16 `Qwen/Qwen4-35B-A3B` via NVIDIA ModelOpt (`>=0.48`) or direct streaming GPU MSE-optimal quantization. |

---

## 1. Prepare Evaluation Corpora

```bash
python3 scripts/qwen4_eval/prepare_corpora.py \
  --model-dir /models/Qwen4-35B-A3B \
  --out-dir /tmp/qwen4_corpora
```

Outputs (each a JSON array of `u32` token IDs compatible with `qwen4 --tokens-file`):
- **`wikitext2.json`** (`2,048` tokens): WikiText-2 test split English prose baseline (fetched via `datasets`, HuggingFace Datasets Server HTTP API, or raw parquet fallback).
- **`code.json`** (`2,048` tokens): Deterministic 50/50 Rust (`crates/siphon/src/*.rs`) + Python (`scripts/`, `reference/`) source code.
- **`math_reasoning.json`** (`2,048` tokens): Multi-step GSM8K/MATH reasoning traces rendered in Qwen 4's exact `<|im_start|>system\nReasoning effort is set to high.<|im_end|>...<think>...</think>...` template (pass `--gsm8k-hf` to prepend live HF GSM8K test problems).
- **`long_ctx_4k.json`** (`4,096` tokens): Non-overlapping WikiText-2 test prose spanning past Qwen 4's `2,048`-token QSA sparse indexer cutoff so positions `2048..4096` measure KL/PPL in the **sparse QSA attention** regime.

---

## 2. Run Quantization Quality & Throughput Suite

Build Siphon's `siphon` binary on the Linux GPU host (`pixi run cargo build --release -p siphon-cli --bin siphon`), then run:

```bash
python3 scripts/qwen4_eval/run_quant_suite.py \
  --siphon-bin target/release/siphon \
  --corpora-dir /tmp/qwen4_corpora \
  --out-dir /tmp/qwen4_eval_results \
  --bf16-dir /models/Qwen4-35B-A3B \
  --fp8-dir /models/Qwen4-35B-A3B-FP8 \
  --nvfp4-dir /models/Qwen4-35B-A3B-NVFP4 \
  --bench-throughput \
  --bench-steps 128 \
  --bench-mtp-steps 2
```

Add any custom quantization via repeatable `--extra-model <label>=<path>[:fp8-dense]`:

```bash
  --extra-model custom_w4a16=/models/Qwen4-35B-A3B-CustomW4A16 \
  --extra-model custom_w4a16_fp8dense=/models/Qwen4-35B-A3B-CustomW4A16:fp8-dense
```

Disk & resume notes:
- Each corpus's reference F32 log-probs `.bin` (`~2.0 GiB` for 2K tokens, `~4.1 GiB` for 4K tokens) is deleted in a `finally:` block as soon as all models finish comparing against that corpus.
- `summary.json` and `summary.md` are updated incrementally after every model run; pass `--resume` to continue an interrupted run without redoing completed entries.

---

## 3. Custom 32 GB-VRAM-Friendly Quantization Recipes

Siphon executes Qwen 4 routed experts as **W4A16** (BF16 activations × dequantized NVFP4 weights), whereas `RadixArk/Qwen4-35B-A3B-NVFP4` was quantized with W4A4 activation quantization enabled. `quantize_qwen4_custom.py` lets us produce W4A16-tuned checkpoints on a 96 GB RTX PRO 6000:

### Siphon Memory Budgets (RTX 5090 = 31.84 GiB usable VRAM)

| Recipe | Routed Experts | Dense + MTP (BF16) | Dense + MTP (`--fp8-dense`) | Pinned Host RAM |
|---|---:|---:|---:|---:|
| `nvfp4_w4a16_experts` (40L NVFP4 W4A16) | 16.88 GiB | **21.43 GiB** | **19.86 GiB** | 20.05 GiB |
| `nvfp4_mixed_fp8_sensitive` (4L FP8: `0,1,38,39` + 36L NVFP4) | 18.19 GiB | **22.74 GiB** | **21.17 GiB** | 20.05 GiB |

### Option A: NVIDIA ModelOpt (`nvidia-modelopt >= 0.48`)

```bash
pip install -U "nvidia-modelopt>=0.48" transformers accelerate datasets safetensors

# Pure W4A16 NVFP4 experts (disables *input_quantizer* -> no W4A4 activation clamping)
python3 scripts/qwen4_eval/quantize_qwen4_custom.py \
  --backend modelopt \
  --recipe nvfp4_w4a16_experts \
  --calib-algo mse \
  --calib-sources nemotron,code,math \
  --calib-samples 512 \
  --model-dir /models/Qwen4-35B-A3B \
  --output-dir /models/Qwen4-35B-A3B-CustomW4A16

# Mixed precision: keep boundary + PLE layers (0, 1, 38, 39) in FP8, rest in NVFP4 W4A16
python3 scripts/qwen4_eval/quantize_qwen4_custom.py \
  --backend modelopt \
  --recipe nvfp4_mixed_fp8_sensitive \
  --fp8-layers 0,1,38,39 \
  --calib-algo awq_lite \
  --model-dir /models/Qwen4-35B-A3B \
  --output-dir /models/Qwen4-35B-A3B-CustomMixedFP8
```

### Option B: Direct Streaming GPU Quantizer (Zero ModelOpt/Transformers Coupling)

Streams `Qwen/Qwen4-35B-A3B` safetensors shards directly on CUDA (`< 10 GiB` peak VRAM), performs per-block MSE grid-searched W4A16 NVFP4 packing matching `qwen4.cu` bit-for-bit, and converts the 128-shard PLE table to FP8 E4M3:

```bash
python3 scripts/qwen4_eval/quantize_qwen4_custom.py \
  --backend direct \
  --recipe nvfp4_w4a16_experts \
  --mse-grid-steps 11 \
  --model-dir /models/Qwen4-35B-A3B \
  --output-dir /models/Qwen4-35B-A3B-DirectW4A16-MSE
```

Inspect any recipe's VRAM/host budget without touching a GPU via `--plan-only`.
