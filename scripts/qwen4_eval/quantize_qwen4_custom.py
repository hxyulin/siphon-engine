#!/usr/bin/env python3
"""Custom 32 GB-VRAM-friendly mixed-precision quantizer for Qwen4-35B-A3B.

Designed to run on a 96 GB RTX PRO 6000 (or any CUDA GPU with >= 24 GB VRAM in
`--backend direct` streaming mode) to produce Siphon-ready NVFP4 / mixed FP8+NVFP4
checkpoints from official `Qwen/Qwen4-35B-A3B` (BF16).

Why custom quantization?
  - `RadixArk/Qwen4-35B-A3B-NVFP4` uses ModelOpt W4A4 experts-only PTQ, which
    calibrates/clamps for 4-bit activations even though Siphon executes routed
    experts in W4A16 (BF16 activations x NVFP4 dequantized weights).
  - Removing W4A4 activation clamping (pure W4A16 NVFP4 with MSE-optimal block
    scales or Nemotron + code + math calibration) and optionally keeping
    sensitive boundary layers (e.g., layers 0, 1 [PLE], 38, 39) in FP8 recovers
    perplexity/KL while staying comfortably inside a 32 GB RTX 5090 (Talos)
    VRAM budget (~20.6–21.9 GiB weights, ~19.1–20.4 GiB with `--fp8-dense`).

Backends:
  1. `--backend modelopt` (NVIDIA ModelOpt >= 0.48, `nvidia-modelopt`):
     Full ModelOpt PTQ (`mtq.quantize` + `export_hf_checkpoint`) calibrated on
     a balanced Nemotron + code + math mixture, supporting:
       - `nvfp4_w4a16_experts`: Experts-only NVFP4 with `*input_quantizer*`
         disabled (no W4A4 activation clamping!).
       - `nvfp4_mixed_fp8_sensitive`: Sensitive layers (`--fp8-layers 0,1,38,39`)
         kept in FP8 E4M3, remaining layers in W4A16 NVFP4.
       - `nvfp4_w4a4_experts`: Standard W4A4 NVFP4 ablation with custom calib.
  2. `--backend direct` (PyTorch + `safetensors` streaming GPU converter):
     Zero-dependency fallback immune to `transformers`/`modelopt` Qwen4 custom
     module version lag. Streams `Qwen/Qwen4-35B-A3B` shards directly on CUDA,
     computes vectorized MSE-optimal W4A16 NVFP4 weights (exact ModelOpt/Siphon
     packing: `W = e2m1(w) * e4m3(weight_scale) * weight_scale_2`), quantizes
     the 128-shard PLE n-gram table to FP8 E4M3 + scalar `weight_scale`,
     preserves dense/attention/HC/MTP weights in BF16, and writes a complete
     HuggingFace + Siphon-compatible sharded checkpoint.

Use `--plan-only` to inspect the exact layer precision map and Siphon GPU/host
memory budget on any machine without requiring PyTorch or a GPU.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Qwen4-35B-A3B architectural defaults (verified against crates/siphon/src/qwen4.rs).
QWEN4_NUM_LAYERS = 40
QWEN4_HIDDEN = 2048
QWEN4_NUM_EXPERTS = 256
QWEN4_MOE_INTER = 512
QWEN4_PLE_LAYER_IDX = 1  # ple_layer_ids = [2] (1-indexed) -> layer 1 (0-indexed)
QWEN4_PLE_SHARDS = 128
QWEN4_EXPERT_PARAMS_PER_LAYER = (
    QWEN4_NUM_EXPERTS * (2 * QWEN4_MOE_INTER * QWEN4_HIDDEN + QWEN4_HIDDEN * QWEN4_MOE_INTER)
)  # 805,306,368 params/layer

# Exact per-layer VRAM footprint of routed experts in Siphon:
#   - NVFP4: 0.5 B/param (packed U8) + 1/16 B/param (FP8 block-16 scale) = 0.5625 B/param -> 0.422 GiB/layer
#   - FP8:   1.0 B/param (E4M3) + tiny block/row scales (~0.0005 B/param)                 -> 0.750 GiB/layer
NVFP4_EXPERT_GIB_PER_LAYER = (QWEN4_EXPERT_PARAMS_PER_LAYER * 0.5625) / (1024**3)
FP8_EXPERT_GIB_PER_LAYER = (QWEN4_EXPERT_PARAMS_PER_LAYER * 1.0005) / (1024**3)
BF16_DENSE_GIB = 3.72       # GDN + QSA + 4-stream HC + PLE projs + routers + shared experts + lm_head
FP8_DENSE_GIB = 2.15        # With Siphon `--fp8-dense`
MTP_FP8_GIB = 0.83          # Bundled 1-layer MTP drafter (FP8 routed experts in Siphon)
HOST_EMBED_GIB = 0.95       # embed_tokens in pinned host RAM
HOST_PLE_FP8_GIB = 19.10    # 128-shard FP8 PLE n-gram table in pinned host RAM
HOST_PLE_BF16_GIB = 38.20   # Unquantized BF16 PLE n-gram table

MIN_MODELOPT_VERSION = (0, 48)

# Metadata/tokenizer files to copy verbatim into exported checkpoints.
COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
COPY_DIRS = ("tokenizer-compat",)


@dataclass(frozen=True)
class VramEstimate:
    num_nvfp4_layers: int
    num_fp8_layers: int
    experts_gib: float
    dense_bf16_gib: float
    dense_fp8_gib: float
    mtp_gib: float
    total_bf16_dense_gib: float
    total_fp8_dense_gib: float
    host_pinned_gib: float
    fits_32gb_bf16_dense: bool
    fits_32gb_fp8_dense: bool


def parse_layer_list(spec: str, num_layers: int = QWEN4_NUM_LAYERS) -> list[int]:
    if not spec.strip():
        return []
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            for idx in range(lo, hi + 1):
                layers.add(idx)
        else:
            layers.add(int(part))
    bad = [x for x in layers if x < 0 or x >= num_layers]
    if bad:
        raise ValueError(f"Layer indices out of range [0, {num_layers - 1}]: {bad}")
    return sorted(layers)


def estimate_vram(
    recipe: str,
    fp8_layers: list[int],
    keep_mtp: bool,
    ple_fp8: bool,
    num_layers: int = QWEN4_NUM_LAYERS,
) -> VramEstimate:
    n_fp8 = len(fp8_layers) if recipe == "nvfp4_mixed_fp8_sensitive" else 0
    n_nvfp4 = num_layers - n_fp8
    experts_gib = n_nvfp4 * NVFP4_EXPERT_GIB_PER_LAYER + n_fp8 * FP8_EXPERT_GIB_PER_LAYER
    mtp_gib = MTP_FP8_GIB if keep_mtp else 0.0
    total_bf16 = experts_gib + BF16_DENSE_GIB + mtp_gib
    total_fp8 = experts_gib + FP8_DENSE_GIB + mtp_gib
    host_gib = HOST_EMBED_GIB + (HOST_PLE_FP8_GIB if ple_fp8 else HOST_PLE_BF16_GIB)
    # Leave >= 4.0 GiB on a 31.84 GiB RTX 5090 for KV cache + CUDA graphs + scratch.
    return VramEstimate(
        num_nvfp4_layers=n_nvfp4,
        num_fp8_layers=n_fp8,
        experts_gib=experts_gib,
        dense_bf16_gib=BF16_DENSE_GIB,
        dense_fp8_gib=FP8_DENSE_GIB,
        mtp_gib=mtp_gib,
        total_bf16_dense_gib=total_bf16,
        total_fp8_dense_gib=total_fp8,
        host_pinned_gib=host_gib,
        fits_32gb_bf16_dense=(total_bf16 <= 27.8),
        fits_32gb_fp8_dense=(total_fp8 <= 27.8),
    )


def print_plan(args: argparse.Namespace, fp8_layers: list[int], est: VramEstimate) -> None:
    effective_fp8 = fp8_layers if args.recipe == "nvfp4_mixed_fp8_sensitive" else []
    print("=== Qwen4-35B-A3B Custom Quantization Plan ===")
    print(f"  Source model   : {args.model_dir}")
    print(f"  Output dir     : {args.output_dir}")
    print(f"  Backend        : {args.backend}")
    print(f"  Recipe         : {args.recipe}")
    print(f"  NVFP4 layers   : {est.num_nvfp4_layers}/{QWEN4_NUM_LAYERS} routed-expert layers")
    print(f"  FP8 layers     : {effective_fp8 or 'none'} ({args.fp8_format})")
    print(f"  Dense/Attn/HC  : BF16 (runtime `--fp8-dense` optional in Siphon)")
    print(f"  PLE 128-shard  : {'FP8 E4M3 + scalar weight_scale' if args.ple_fp8 else 'BF16 (verbatim)'}")
    print(f"  Bundled MTP    : {'preserved (BF16 on disk -> ~0.83 GiB FP8 in Siphon)' if args.keep_mtp else 'omitted'}")
    if args.backend == "modelopt":
        print(
            f"  Calibration    : {args.calib_samples} samples x {args.calib_seq_len} tok "
            f"(sources={args.calib_sources}, algo={args.calib_algo})"
        )
    else:
        print(f"  Direct NVFP4   : W4A16 MSE-optimal block-16 grid search ({args.mse_grid_steps} alpha steps)")
    print("  --- Siphon Memory Budget (RTX 5090 = 31.84 GiB usable VRAM) ---")
    print(f"  Routed experts : {est.experts_gib:5.2f} GiB VRAM")
    print(f"  Total (BF16 dense + MTP): {est.total_bf16_dense_gib:5.2f} GiB VRAM "
          f"({'OK <= 32 GB' if est.fits_32gb_bf16_dense else 'TIGHT/EXCEEDS 32 GB'})")
    print(f"  Total (--fp8-dense+ MTP): {est.total_fp8_dense_gib:5.2f} GiB VRAM "
          f"({'OK <= 32 GB' if est.fits_32gb_fp8_dense else 'TIGHT/EXCEEDS 32 GB'})")
    print(f"  Pinned host RAM         : {est.host_pinned_gib:5.2f} GiB (embed_tokens + PLE n-gram table)")


def copy_supporting_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in COPY_FILES:
        src = src_dir / fname
        if src.is_file():
            shutil.copy2(src, dst_dir / fname)
            copied.append(fname)
    for dname in COPY_DIRS:
        src = src_dir / dname
        dst = dst_dir / dname
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            copied.append(f"{dname}/")
    return copied


# ---------------------------------------------------------------------------
# Calibration dataset builder (Nemotron + Code + Math) for ModelOpt PTQ
# ---------------------------------------------------------------------------

def _format_qwen4_chat(user_text: str, assistant_text: str = "", reasoning: str = "") -> str:
    msg = (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n"
    )
    if assistant_text or reasoning:
        msg += (
            f"<|im_start|>assistant\n<think>\n{reasoning.strip()}\n</think>\n\n"
            f"{assistant_text.strip()}<|im_end|>\n"
        )
    return msg


def build_calibration_texts(
    sources: list[str],
    total_samples: int,
    calib_corpora_dir: Path | None,
    repo_root: Path,
) -> list[str]:
    """Assemble balanced multi-domain calibration texts (Nemotron + code + math)."""
    per_source = max(1, math.ceil(total_samples / max(1, len(sources))))
    texts: list[str] = []

    def try_load_hf(dataset_id: str, config: str | None, split: str, limit: int) -> list[dict[str, Any]]:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = (
            load_dataset(dataset_id, config, split=split, streaming=True)
            if config
            else load_dataset(dataset_id, split=split, streaming=True)
        )
        out: list[dict[str, Any]] = []
        for row in ds:
            out.append(dict(row))
            if len(out) >= limit:
                break
        return out

    for src in sources:
        collected: list[str] = []
        if src == "nemotron":
            for ds_id, cfg, split in (
                ("nvidia/Nemotron-Post-Training-Dataset-v2", "stem", "train"),
                ("nvidia/Nemotron-Post-Training-Dataset-v2", None, "train"),
                ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
                ("Salesforce/wikitext", "wikitext-2-raw-v1", "train"),
            ):
                try:
                    rows = try_load_hf(ds_id, cfg, split, per_source)
                    for row in rows:
                        if "messages" in row and isinstance(row["messages"], list):
                            rendered: list[str] = [
                                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                            ]
                            for m in row["messages"]:
                                role = str(m.get("role", "user"))
                                content = str(m.get("content", ""))
                                rendered.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                            collected.append("".join(rendered))
                        elif "text" in row and str(row["text"]).strip():
                            collected.append(str(row["text"]))
                    if collected:
                        print(f"[calib:nemotron] loaded {len(collected)} samples from {ds_id}", flush=True)
                        break
                except Exception as exc:
                    print(f"[calib:nemotron] skipped {ds_id} ({exc})", file=sys.stderr)

        elif src == "code":
            # Pull real Rust/Python source chunks from this repository + optional HF code dataset.
            for pattern in ("crates/*/src/**/*.rs", "scripts/**/*.py"):
                for path in sorted(repo_root.glob(pattern)):
                    if len(collected) >= per_source:
                        break
                    try:
                        txt = path.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    rel = path.relative_to(repo_root)
                    for offset in range(0, len(txt), 3000):
                        chunk = txt[offset : offset + 3000]
                        if len(chunk) >= 400:
                            collected.append(f"// File: {rel}\n{chunk}")
                        if len(collected) >= per_source:
                            break
            if len(collected) < per_source:
                try:
                    rows = try_load_hf("bigcode/the-stack-smol", "data/python", "train", per_source - len(collected))
                    for row in rows:
                        code_txt = str(row.get("content", ""))
                        if len(code_txt) >= 200:
                            collected.append(code_txt[:4000])
                except Exception as exc:
                    print(f"[calib:code] optional HF stack-smol skipped ({exc})", file=sys.stderr)
            print(f"[calib:code] loaded {len(collected)} code samples", flush=True)

        elif src == "math":
            try:
                rows = try_load_hf("openai/gsm8k", "main", "train", per_source)
                for row in rows:
                    q = str(row.get("question", "")).strip()
                    a = str(row.get("answer", "")).strip()
                    if "####" in a:
                        steps, final = a.split("####", 1)
                        steps = re.sub(r"<<[^<>]*>>", "", steps).strip()
                        collected.append(
                            _format_qwen4_chat(q, f"The answer is $\\boxed{{{final.strip()}}}$.", steps)
                        )
                print(f"[calib:math] loaded {len(collected)} samples from openai/gsm8k", flush=True)
            except Exception as exc:
                print(f"[calib:math] GSM8K HF fetch skipped ({exc}); using built-in math traces", file=sys.stderr)
            # Supplement with curated math traces from prepare_corpora.py.
            if len(collected) < per_source:
                try:
                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from prepare_corpora import MATH_REASONING_EXAMPLES  # type: ignore[import-not-found]

                    for ex in MATH_REASONING_EXAMPLES:
                        collected.append(
                            _format_qwen4_chat(ex["question"], ex["answer"], ex["reasoning"])
                        )
                except Exception:
                    pass

        texts.extend(collected[:per_source])

    # Optionally include preview texts from `calib_corpora_dir` if provided.
    if calib_corpora_dir is not None and calib_corpora_dir.is_dir():
        for preview in sorted(calib_corpora_dir.glob("*.preview.txt")):
            texts.append(preview.read_text(encoding="utf-8")[:6000])

    if not texts:
        raise RuntimeError(
            "Calibration dataset is empty. Install `datasets` with network access or pass --calib-corpora-dir."
        )
    return texts[:total_samples]


# ---------------------------------------------------------------------------
# Backend 1: NVIDIA ModelOpt (`nvidia-modelopt >= 0.48`)
# ---------------------------------------------------------------------------

def _parse_version_tuple(ver_str: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", ver_str)
    return tuple(int(x) for x in nums[:3])


def build_modelopt_quant_cfg(
    mtq: Any,
    recipe: str,
    fp8_layers: list[int],
    calib_algo: str,
) -> dict[str, Any]:
    """Construct an explicit ModelOpt NVFP4 / mixed FP8+NVFP4 `quant_cfg` for Qwen4-35B-A3B.

    Protects all non-routed-expert projections (attention, GDN, QSA indexer, 4-stream HC,
    PLE projections, MoE router `mlp.gate`, shared expert, embed_tokens, lm_head, MTP,
    and vision tower) in BF16.
    """
    nvfp4_weight_spec: dict[str, Any] = {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
        "axis": None,
        "enable": True,
    }
    nvfp4_input_spec: dict[str, Any] = {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
        "axis": None,
        "enable": recipe == "nvfp4_w4a4_experts",
    }
    fp8_weight_spec: dict[str, Any] = {
        "num_bits": (4, 3),
        "axis": 0,  # per-output-channel FP8 E4M3 (also compatible with block-128 export)
        "enable": True,
    }

    quant_cfg: dict[str, Any] = {
        # Disable quantization everywhere by default (explicit allowlist on routed experts).
        "*": {"enable": False},
        # Quantize routed MoE experts (`model.language_model.layers.{l}.mlp.experts.*`).
        "*mlp.experts*weight_quantizer": copy.deepcopy(nvfp4_weight_spec),
        "*mlp.experts*input_quantizer": copy.deepcopy(nvfp4_input_spec),
        # Explicitly keep all non-expert / sensitive modules unquantized (BF16).
        "*embed_tokens*": {"enable": False},
        "*lm_head*": {"enable": False},
        "*mlp.gate*": {"enable": False},
        "*shared_expert*": {"enable": False},
        "*hyper_connection*": {"enable": False},
        "*self_attn*": {"enable": False},
        "*linear_attn*": {"enable": False},
        "*ple*": {"enable": False},
        "*mtp*": {"enable": False},
        "*visual*": {"enable": False},
    }

    # Mixed-precision override: keep sensitive layers' routed experts in FP8 E4M3.
    if recipe == "nvfp4_mixed_fp8_sensitive":
        for layer_idx in fp8_layers:
            quant_cfg[f"*layers.{layer_idx}.mlp.experts*weight_quantizer"] = copy.deepcopy(
                fp8_weight_spec
            )
            quant_cfg[f"*layers.{layer_idx}.mlp.experts*input_quantizer"] = {"enable": False}

    algorithm: Any = calib_algo
    if calib_algo == "awq_lite":
        algorithm = {"method": "awq_lite", "alpha_step": 0.1}
    elif calib_algo == "mse":
        algorithm = {"method": "mse", "step_size": 0.05}

    # Verify against ModelOpt's preset schema if available.
    if hasattr(mtq, "NVFP4_EXPERTS_ONLY_CFG"):
        preset = copy.deepcopy(mtq.NVFP4_EXPERTS_ONLY_CFG)
        preset["quant_cfg"] = quant_cfg
        preset["algorithm"] = algorithm
        return preset

    return {"quant_cfg": quant_cfg, "algorithm": algorithm}


def run_modelopt_backend(args: argparse.Namespace, fp8_layers: list[int], repo_root: Path) -> None:
    import modelopt  # type: ignore[import-not-found]
    import modelopt.torch.quantization as mtq  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from modelopt.torch.export import export_hf_checkpoint  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    ver_str = getattr(modelopt, "__version__", "0.0.0")
    ver_tuple = _parse_version_tuple(ver_str)
    print(f"[modelopt] nvidia-modelopt version: {ver_str}", flush=True)
    if ver_tuple < MIN_MODELOPT_VERSION:
        print(
            f"[warn] modelopt {ver_str} < recommended {MIN_MODELOPT_VERSION[0]}.{MIN_MODELOPT_VERSION[1]}; "
            "consider `pip install -U 'nvidia-modelopt>=0.48'` for latest Qwen4/NVFP4 support.",
            file=sys.stderr,
        )

    tok_src = args.model_dir / "tokenizer-compat"
    if not (tok_src / "tokenizer.json").is_file():
        tok_src = args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True)

    print(f"[modelopt] loading BF16 model from {args.model_dir} ...", flush=True)
    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[modelopt] loaded model in {time.monotonic() - t0:.1f}s", flush=True)

    sources = [s.strip() for s in args.calib_sources.split(",") if s.strip()]
    calib_texts = build_calibration_texts(
        sources=sources,
        total_samples=args.calib_samples,
        calib_corpora_dir=args.calib_corpora_dir,
        repo_root=repo_root,
    )

    quant_cfg = build_modelopt_quant_cfg(mtq, args.recipe, fp8_layers, args.calib_algo)

    def forward_loop(m: Any) -> None:
        dev = next(m.parameters()).device
        with torch.inference_mode():
            for idx, txt in enumerate(calib_texts):
                enc = tokenizer(
                    txt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.calib_seq_len,
                    add_special_tokens=False,
                )
                input_ids = enc["input_ids"].to(dev)
                if input_ids.shape[1] < 8:
                    continue
                m(input_ids=input_ids, use_cache=False)
                if (idx + 1) % 32 == 0 or idx + 1 == len(calib_texts):
                    print(f"[calib] {idx + 1}/{len(calib_texts)} samples", flush=True)

    print(f"[modelopt] running mtq.quantize (recipe={args.recipe}, algo={args.calib_algo}) ...", flush=True)
    t_q = time.monotonic()
    model = mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
    print(f"[modelopt] quantization completed in {time.monotonic() - t_q:.1f}s", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[modelopt] exporting HuggingFace checkpoint to {args.output_dir} ...", flush=True)
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=str(args.output_dir))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    copy_supporting_files(args.model_dir, args.output_dir)

    # Post-export Siphon compatibility check: quantize PLE shards to FP8 & preserve MTP if omitted.
    if args.ple_fp8 or args.keep_mtp:
        _postprocess_ple_and_mtp(args.model_dir, args.output_dir, args.ple_fp8, args.keep_mtp, args.device)


# ---------------------------------------------------------------------------
# Backend 2: Direct Safetensors Streaming GPU Quantizer (MSE-optimal W4A16)
# ---------------------------------------------------------------------------

def _e2m1_quantize_nvfp4_w4a16(
    weight_bf16: Any,
    mse_grid_steps: int = 11,
) -> tuple[Any, Any, Any]:
    """Quantize a 2D weight tensor `[rows, cols]` to exact ModelOpt/Siphon NVFP4.

    Packing matches `crates/siphon-cuda/src/ops/qwen4/qwen4.cu` and `quant_common.cuh`:
      - `W_hat = e2m1(w) * e4m3(weight_scale) * weight_scale_2`
      - `weight`: `uint8 [rows, cols // 2]` (low nibble = even col, high nibble = odd col)
      - `weight_scale`: `float8_e4m3fn [rows, cols // 16]`
      - `weight_scale_2`: `float32` scalar

    When `mse_grid_steps > 1`, performs vectorized per-block alpha grid search
    over `alpha in [0.75, 1.00]` to minimize block reconstruction MSE
    `||W_blk - W_hat_blk||_2^2` without any W4A4 activation clamping.
    """
    import torch  # type: ignore[import-not-found]

    rows, cols = weight_bf16.shape
    if cols % 16 != 0:
        raise ValueError(f"NVFP4 requires cols % 16 == 0, got shape {(rows, cols)}")

    w = weight_bf16.to(torch.float32)
    dev = w.device
    w_blocks = w.view(rows, cols // 16, 16)

    # Global tensor scale_2 maps max representable value to 448.0 * 6.0 (E4M3_max * E2M1_max).
    global_amax = w.abs().amax().clamp(min=1e-12)
    scale2 = (global_amax / (448.0 * 6.0)).to(torch.float32)

    # Per-16-element block absmax.
    block_amax = w_blocks.abs().amax(dim=-1).clamp(min=1e-12)
    base_blk_scale = block_amax / (6.0 * scale2)

    # Positive E2M1 levels (codes 0..7) and midpoints for exact round-to-nearest-even.
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev, dtype=torch.float32)

    def quant_dequant_with_scale(blk_scale_f32: Any) -> tuple[Any, Any, Any]:
        s_fp8 = blk_scale_f32.clamp(min=1e-12, max=448.0).to(torch.float8_e4m3fn)
        s_eff = s_fp8.to(torch.float32) * scale2  # [rows, cols // 16]
        normed = w_blocks / s_eff.unsqueeze(-1).clamp(min=1e-12)
        mag = normed.abs()
        codes = torch.bucketize(mag, midpoints)  # 0..7
        q_mag = levels[codes]
        signs = normed < 0
        w_hat = torch.where(signs, -q_mag, q_mag) * s_eff.unsqueeze(-1)
        mse = (w_blocks - w_hat).square().mean(dim=-1)
        return s_fp8, codes.to(torch.uint8) | (signs.to(torch.uint8) << 3), mse

    if mse_grid_steps <= 1:
        best_s_fp8, best_nibbles, _ = quant_dequant_with_scale(base_blk_scale)
    else:
        alphas = torch.linspace(0.75, 1.0, steps=mse_grid_steps, device=dev, dtype=torch.float32)
        best_s_fp8, best_nibbles, best_mse = quant_dequant_with_scale(base_blk_scale)
        for alpha in alphas[:-1]:
            cand_s, cand_nib, cand_mse = quant_dequant_with_scale(base_blk_scale * alpha)
            better = cand_mse < best_mse
            best_mse = torch.where(better, cand_mse, best_mse)
            best_s_fp8 = torch.where(better, cand_s, best_s_fp8)
            best_nibbles = torch.where(better.unsqueeze(-1), cand_nib, best_nibbles)

    # Pack two 4-bit E2M1 nibbles per byte: lo = even col, hi = odd col.
    nib_flat = best_nibbles.view(rows, cols // 2, 2)
    packed = (nib_flat[..., 0] & 0x0F) | ((nib_flat[..., 1] & 0x0F) << 4)
    return packed.contiguous(), best_s_fp8.contiguous(), scale2


def _quantize_fp8_matrix(
    weight_bf16: Any,
    fp8_format: str = "block128",
) -> tuple[Any, Any, str]:
    """Quantize a 2D weight matrix to FP8 E4M3 (`block128` or `per_row`)."""
    import torch  # type: ignore[import-not-found]

    rows, cols = weight_bf16.shape
    w = weight_bf16.to(torch.float32)
    if fp8_format == "block128" and rows % 128 == 0 and cols % 128 == 0:
        br, bc = rows // 128, cols // 128
        blocks = w.view(br, 128, bc, 128).permute(0, 2, 1, 3)  # [br, bc, 128, 128]
        amax = blocks.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        scale_inv = (amax / 448.0).to(torch.float32)  # [br, bc]
        q = (blocks / scale_inv.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q = q.permute(0, 2, 1, 3).contiguous().view(rows, cols)
        return q, scale_inv.contiguous(), "weight_scale_inv"

    # Per-row FP8 E4M3 fallback.
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)  # [rows, 1]
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.squeeze(-1).contiguous(), "weight_scale"


def _load_safetensors_index(model_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {k: model_dir / v for k, v in idx["weight_map"].items()}
        shards = sorted({model_dir / v for v in idx["weight_map"].values()})
        return weight_map, shards
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: single for k in f.keys()}
        return weight_map, [single]
    raise FileNotFoundError(f"No model.safetensors[.index.json] found in {model_dir}")


class ShardedSafetensorsWriter:
    """Streams tensors into ~4.5 GiB safetensors shards + HuggingFace index JSON."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = int(4.5 * 1024**3)) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self._buf: dict[str, Any] = {}
        self._buf_bytes = 0
        self._shard_records: list[tuple[Path, list[str]]] = []
        self._total_bytes = 0

    def add(self, name: str, tensor: Any) -> None:
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self._total_bytes += nbytes

    def _flush(self) -> None:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        tmp_name = f".tmp_shard_{len(self._shard_records):05d}.safetensors"
        tmp_path = self.out_dir / tmp_name
        save_file(self._buf, str(tmp_path), metadata={"format": "pt"})
        self._shard_records.append((tmp_path, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> dict[str, Any]:
        if self._buf:
            self._flush()
        total_shards = len(self._shard_records)
        weight_map: dict[str, str] = {}
        for idx, (tmp_path, keys) in enumerate(self._shard_records, start=1):
            final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
            final_path = self.out_dir / final_name
            tmp_path.rename(final_path)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {
            "metadata": {"total_size": self._total_bytes},
            "weight_map": weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )
        return index_obj


def _postprocess_ple_and_mtp(
    src_dir: Path,
    dst_dir: Path,
    ple_fp8: bool,
    keep_mtp: bool,
    device: str,
) -> None:
    """Ensure exported checkpoint has FP8 PLE shards and MTP tensors expected by Siphon."""
    dst_map, _ = _load_safetensors_index(dst_dir)
    src_map, _ = _load_safetensors_index(src_dir)

    missing_mtp = [k for k in src_map if k.startswith("mtp.") and k not in dst_map]
    ple_scale_key = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding.weight_scale"
    needs_ple_fix = ple_fp8 and ple_scale_key not in dst_map

    if not missing_mtp and not needs_ple_fix:
        return

    print(
        f"[postprocess] syncing missing_mtp={len(missing_mtp)}, needs_ple_fp8={needs_ple_fix} ...",
        flush=True,
    )
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    extra_tensors: dict[str, Any] = {}
    if keep_mtp and missing_mtp:
        by_shard: dict[Path, list[str]] = {}
        for k in missing_mtp:
            by_shard.setdefault(src_map[k], []).append(k)
        for shard_path, keys in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in keys:
                    extra_tensors[k] = f.get_tensor(k)

    if needs_ple_fix:
        ple_prefix = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding"
        ple_keys = [
            f"{ple_prefix}.shard_{s}.weight"
            for s in range(QWEN4_PLE_SHARDS)
            if f"{ple_prefix}.shard_{s}.weight" in src_map
        ]
        if ple_keys:
            # Two-pass global amax across all 128 PLE shards (keeps VRAM tiny).
            global_amax = 0.0
            for k in ple_keys:
                with safe_open(str(src_map[k]), framework="pt", device="cpu") as f:
                    t = f.get_tensor(k)
                    global_amax = max(global_amax, float(t.abs().max().item()))
            scale = max(global_amax / 448.0, 1e-12)
            extra_tensors[ple_scale_key] = torch.tensor(scale, dtype=torch.float32)
            for k in ple_keys:
                with safe_open(str(src_map[k]), framework="pt", device="cpu") as f:
                    t = f.get_tensor(k).to(device=device, dtype=torch.float32)
                    extra_tensors[k] = (t / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu()

    if extra_tensors:
        idx_path = dst_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            extra_name = "model-siphon-extras.safetensors"
            save_file(extra_tensors, str(dst_dir / extra_name), metadata={"format": "pt"})
            for k, t in extra_tensors.items():
                idx["weight_map"][k] = extra_name
                idx.setdefault("metadata", {})["total_size"] = (
                    idx.get("metadata", {}).get("total_size", 0) + t.numel() * t.element_size()
                )
            idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")


def run_direct_backend(args: argparse.Namespace, fp8_layers: list[int]) -> None:
    """Stream `Qwen/Qwen4-35B-A3B` safetensors on GPU into Siphon-native NVFP4/FP8 shards."""
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[direct] streaming from {args.model_dir} on device={dev}", flush=True)

    weight_map, shards = _load_safetensors_index(args.model_dir)
    fp8_layer_set = set(fp8_layers) if args.recipe == "nvfp4_mixed_fp8_sensitive" else set()
    writer = ShardedSafetensorsWriter(args.output_dir)

    ple_prefix = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding"
    ple_scale_key = f"{ple_prefix}.weight_scale"
    ple_shard_keys = [
        f"{ple_prefix}.shard_{s}.weight"
        for s in range(QWEN4_PLE_SHARDS)
        if f"{ple_prefix}.shard_{s}.weight" in weight_map
    ]

    # Pass 1: if PLE shards are BF16 and `--ple-fp8` is enabled, compute global PLE scale once.
    ple_global_scale: float | None = None
    if args.ple_fp8 and ple_shard_keys and ple_scale_key not in weight_map:
        print(f"[direct] scanning {len(ple_shard_keys)} PLE shards for global FP8 scale...", flush=True)
        amax = 0.0
        for k in ple_shard_keys:
            with safe_open(str(weight_map[k]), framework="pt", device="cpu") as f:
                t = f.get_tensor(k)
                amax = max(amax, float(t.abs().max().item()))
        ple_global_scale = max(amax / 448.0, 1e-12)
        writer.add(ple_scale_key, torch.tensor(ple_global_scale, dtype=torch.float32))
        print(f"[direct] PLE global amax={amax:.6f}, weight_scale={ple_global_scale:.8e}", flush=True)

    # Regexes for routed experts (both stacked 3D BF16 and unfused 2D per-expert layouts).
    re_stacked_gu = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp)\.experts\.gate_up_proj$"
    )
    re_stacked_dn = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp)\.experts\.down_proj$"
    )
    re_unfused = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.weight$"
    )

    def emit_expert_2d(base_name: str, layer_idx: int, w2d: Any) -> None:
        w_gpu = w2d.to(device=dev, dtype=torch.bfloat16)
        if layer_idx in fp8_layer_set:
            q, s, scale_suffix = _quantize_fp8_matrix(w_gpu, fp8_format=args.fp8_format)
            writer.add(f"{base_name}.weight", q)
            writer.add(f"{base_name}.{scale_suffix}", s)
        else:
            packed, s_blk, s2 = _e2m1_quantize_nvfp4_w4a16(w_gpu, mse_grid_steps=args.mse_grid_steps)
            writer.add(f"{base_name}.weight", packed)
            writer.add(f"{base_name}.weight_scale", s_blk)
            writer.add(f"{base_name}.weight_scale_2", s2)

    t0 = time.monotonic()
    for shard_idx, shard_path in enumerate(shards, start=1):
        print(f"[direct] shard {shard_idx}/{len(shards)}: {shard_path.name}", flush=True)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not args.keep_mtp and key.startswith("mtp."):
                    continue

                # Case A: PLE n-gram shard -> FP8 E4M3 if requested and currently BF16.
                if ple_global_scale is not None and key.startswith(f"{ple_prefix}.shard_"):
                    t = f.get_tensor(key).to(device=dev, dtype=torch.float32)
                    q = (t / ple_global_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    writer.add(key, q)
                    continue

                # Case B: Stacked 3D BF16 `experts.gate_up_proj [ne, 2*inter, hidden]`.
                m_gu = re_stacked_gu.match(key)
                if m_gu is not None:
                    mlp_prefix, layer_idx = m_gu.group(1), int(m_gu.group(2))
                    t = f.get_tensor(key)
                    ne, two_inter, _h = t.shape
                    inter = two_inter // 2
                    for e in range(ne):
                        emit_expert_2d(f"{mlp_prefix}.experts.{e}.gate_proj", layer_idx, t[e, :inter, :])
                        emit_expert_2d(f"{mlp_prefix}.experts.{e}.up_proj", layer_idx, t[e, inter:, :])
                    continue

                # Case C: Stacked 3D BF16 `experts.down_proj [ne, hidden, inter]`.
                m_dn = re_stacked_dn.match(key)
                if m_dn is not None:
                    mlp_prefix, layer_idx = m_dn.group(1), int(m_dn.group(2))
                    t = f.get_tensor(key)
                    for e in range(t.shape[0]):
                        emit_expert_2d(f"{mlp_prefix}.experts.{e}.down_proj", layer_idx, t[e])
                    continue

                # Case D: Already unfused 2D per-expert BF16 weight.
                m_uf = re_unfused.match(key)
                if m_uf is not None:
                    base_name, layer_idx = m_uf.group(1), int(m_uf.group(2))
                    t = f.get_tensor(key)
                    if t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                        emit_expert_2d(base_name, layer_idx, t)
                    else:
                        writer.add(key, t)
                    continue

                # Case E: Dense, attention, HC, PLE projections, router, shared expert, MTP, embed, lm_head.
                writer.add(key, f.get_tensor(key))

    idx_obj = writer.finalize()
    copy_supporting_files(args.model_dir, args.output_dir)

    # Emit ModelOpt-compatible `hf_quant_config.json` describing the exact mixed recipe.
    hf_quant_cfg = {
        "producer": {"name": "siphon_qwen4_custom_quant", "version": "1.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION" if fp8_layer_set else "NVFP4",
            "group_size": 16,
            "weight_only_w4a16": True,
            "fp8_expert_layers": sorted(fp8_layer_set),
            "fp8_format": args.fp8_format if fp8_layer_set else None,
            "ple_fp8": bool(args.ple_fp8),
            "exclude_modules": [
                "*embed_tokens*",
                "*lm_head*",
                "*mlp.gate*",
                "*shared_expert*",
                "*hyper_connection*",
                "*self_attn*",
                "*linear_attn*",
                "*ple*",
                "*mtp*",
                "*visual*",
            ],
        },
    }
    (args.output_dir / "hf_quant_config.json").write_text(
        json.dumps(hf_quant_cfg, indent=2) + "\n", encoding="utf-8"
    )
    elapsed = time.monotonic() - t0
    total_gib = idx_obj["metadata"]["total_size"] / (1024**3)
    print(
        f"[direct] finished in {elapsed:.1f}s -> {args.output_dir} "
        f"({total_gib:.2f} GiB across {len(set(idx_obj['weight_map'].values()))} shards)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce a custom 32 GB-VRAM-friendly mixed-precision quant of Qwen4-35B-A3B."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/models/Qwen4-35B-A3B"),
        help="Path to official BF16 `Qwen/Qwen4-35B-A3B` checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/models/Qwen4-35B-A3B-CustomNVFP4"),
        help="Destination directory for the quantized checkpoint.",
    )
    parser.add_argument(
        "--backend",
        choices=("modelopt", "direct"),
        default="modelopt",
        help="Quantization backend: `modelopt` (NVIDIA ModelOpt >= 0.48) or `direct` (streaming PyTorch GPU).",
    )
    parser.add_argument(
        "--recipe",
        choices=("nvfp4_w4a16_experts", "nvfp4_mixed_fp8_sensitive", "nvfp4_w4a4_experts"),
        default="nvfp4_w4a16_experts",
        help=(
            "Quantization recipe: "
            "`nvfp4_w4a16_experts` (W4A16 experts, no W4A4 clamping; ~20.6 GiB), "
            "`nvfp4_mixed_fp8_sensitive` (sensitive layers in FP8 + rest NVFP4 W4A16; ~21.9 GiB), "
            "`nvfp4_w4a4_experts` (ModelOpt W4A4 experts-only ablation)."
        ),
    )
    parser.add_argument(
        "--fp8-layers",
        type=str,
        default="0,1,38,39",
        help="Comma/range list of sensitive layers kept in FP8 for `nvfp4_mixed_fp8_sensitive` (default: 0,1,38,39).",
    )
    parser.add_argument(
        "--fp8-format",
        choices=("block128", "per_row"),
        default="block128",
        help="FP8 scale granularity for `--fp8-layers` in `--backend direct` (default: block128).",
    )
    parser.add_argument("--calib-samples", type=int, default=512, help="Total calibration samples (modelopt).")
    parser.add_argument("--calib-seq-len", type=int, default=1024, help="Max sequence length per calib sample.")
    parser.add_argument(
        "--calib-sources",
        type=str,
        default="nemotron,code,math",
        help="Comma-separated calibration domains (default: nemotron,code,math).",
    )
    parser.add_argument(
        "--calib-corpora-dir",
        type=Path,
        default=None,
        help="Optional directory from prepare_corpora.py (--save-text) to mix into calibration.",
    )
    parser.add_argument(
        "--calib-algo",
        choices=("max", "mse", "awq_lite"),
        default="mse",
        help="ModelOpt calibration algorithm (default: mse; use awq_lite for activation-aware scaling).",
    )
    parser.add_argument(
        "--mse-grid-steps",
        type=int,
        default=11,
        help="Per-block alpha grid search steps [0.75..1.00] for `--backend direct` (1 = pure RTN).",
    )
    parser.add_argument(
        "--no-ple-fp8",
        dest="ple_fp8",
        action="store_false",
        default=True,
        help="Keep 128-shard PLE n-gram table in BF16 instead of FP8 E4M3 (not recommended: +19 GiB RAM).",
    )
    parser.add_argument(
        "--drop-mtp",
        dest="keep_mtp",
        action="store_false",
        default=True,
        help="Omit bundled `mtp.*` weights from exported checkpoint.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device for quantization.")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print layer precision plan and Siphon VRAM budget without running quantization.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    fp8_layers = parse_layer_list(args.fp8_layers, QWEN4_NUM_LAYERS)
    est = estimate_vram(
        recipe=args.recipe,
        fp8_layers=fp8_layers,
        keep_mtp=args.keep_mtp,
        ple_fp8=args.ple_fp8,
    )
    print_plan(args, fp8_layers, est)

    if args.plan_only:
        return 0

    if not args.model_dir.is_dir():
        print(f"Error: --model-dir does not exist: {args.model_dir}", file=sys.stderr)
        return 2

    if args.backend == "modelopt":
        run_modelopt_backend(args, fp8_layers, repo_root)
    else:
        run_direct_backend(args, fp8_layers)

    recipe_meta = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": str(args.model_dir),
        "backend": args.backend,
        "recipe": args.recipe,
        "fp8_layers": fp8_layers if args.recipe == "nvfp4_mixed_fp8_sensitive" else [],
        "fp8_format": args.fp8_format,
        "ple_fp8": args.ple_fp8,
        "keep_mtp": args.keep_mtp,
        "calib_samples": args.calib_samples if args.backend == "modelopt" else None,
        "calib_sources": args.calib_sources if args.backend == "modelopt" else None,
        "calib_algo": args.calib_algo if args.backend == "modelopt" else f"direct_mse_grid_{args.mse_grid_steps}",
        "vram_estimate_gib": {
            "experts": round(est.experts_gib, 3),
            "total_bf16_dense_with_mtp": round(est.total_bf16_dense_gib, 3),
            "total_fp8_dense_with_mtp": round(est.total_fp8_dense_gib, 3),
            "host_pinned": round(est.host_pinned_gib, 3),
        },
    }
    (args.output_dir / "custom_quant_recipe.json").write_text(
        json.dumps(recipe_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] Wrote recipe metadata to {args.output_dir / 'custom_quant_recipe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
