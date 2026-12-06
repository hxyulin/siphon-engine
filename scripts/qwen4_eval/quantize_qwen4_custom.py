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
# `gate_proj + up_proj` = 2/3 of each layer's routed params; `down_proj` = 1/3.
NVFP4_EXPERT_GIB_PER_LAYER = (QWEN4_EXPERT_PARAMS_PER_LAYER * 0.5625) / (1024**3)
FP8_EXPERT_GIB_PER_LAYER = (QWEN4_EXPERT_PARAMS_PER_LAYER * 1.0005) / (1024**3)
NVFP4_GU_GIB_PER_LAYER = NVFP4_EXPERT_GIB_PER_LAYER * (2.0 / 3.0)
NVFP4_DOWN_GIB_PER_LAYER = NVFP4_EXPERT_GIB_PER_LAYER * (1.0 / 3.0)
FP8_GU_GIB_PER_LAYER = FP8_EXPERT_GIB_PER_LAYER * (2.0 / 3.0)
FP8_DOWN_GIB_PER_LAYER = FP8_EXPERT_GIB_PER_LAYER * (1.0 / 3.0)
BF16_DENSE_GIB = 3.72       # GDN + QSA + 4-stream HC + PLE projs + routers + shared experts + lm_head
FP8_DENSE_GIB = 2.15        # With Siphon `--fp8-dense`
MTP_FP8_GIB = 0.83          # Bundled 1-layer MTP drafter (FP8 routed experts in Siphon)
HOST_EMBED_GIB = 0.95       # embed_tokens in pinned host RAM
HOST_PLE_FP8_GIB = 19.10    # 128-shard FP8 PLE n-gram table in pinned host RAM
HOST_PLE_BF16_GIB = 38.20   # Unquantized BF16 PLE n-gram table

# Empirically derived from ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF per-tensor RCO allocations
# (`tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-{IQ2_S,IQ3_XXS,IQ3_S}.rco-allocation.txt`).
# Note: early layers L00-L02 (including PLE layer L01) are the LEAST sensitive routed experts,
# while mid/late layers and `down_proj` are the MOST sensitive.
RCO_PRESETS: dict[str, tuple[list[int], list[int], str]] = {
    "w4a16_all": (
        [],
        [],
        "All 40 layers W4A16 Four-Over-Six+MSE NVFP4 (no W4A4 clamping; ~19.1 GiB w/ --fp8-dense)",
    ),
    "rco_down8": (
        [],
        [3, 15, 19, 20, 30, 33, 35, 39],
        "Top-8 RCO `down_proj` in FP8-b128 + all `gate/up` NVFP4 (~19.9 GiB w/ --fp8-dense; 4090-friendly)",
    ),
    "rco_top3": (
        [20, 33, 39],
        [20, 33, 39],
        "Top-3 RCO full layers (20,33,39) in FP8-b128 + rest NVFP4 (~20.1 GiB w/ --fp8-dense; 4090-friendly)",
    ),
    "rco_down16": (
        [],
        [3, 8, 10, 15, 17, 19, 20, 21, 24, 25, 29, 30, 33, 35, 37, 39],
        "All 16 RCO-hot `down_proj` in FP8-b128 + all `gate/up` NVFP4 (~20.8 GiB w/ --fp8-dense; 4090 w/ nvfp4 head or 5090)",
    ),
    "rco_top7": (
        [16, 20, 32, 33, 36, 38, 39],
        [16, 20, 32, 33, 36, 38, 39],
        "Top-7 RCO full layers (16,20,32,33,36,38,39) in FP8-b128 (~21.4 GiB w/ --fp8-dense; 5090)",
    ),
    "rco_down16_gu7": (
        [16, 20, 32, 33, 36, 38, 39],
        [3, 8, 10, 15, 17, 19, 20, 21, 24, 25, 29, 30, 33, 35, 37, 39],
        "16 RCO-hot `down_proj` + 7 RCO-hot `gate/up` in FP8-b128 (~22.4 GiB w/ --fp8-dense; 5090 max quality)",
    ),
}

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
    num_nvfp4_gu: int
    num_fp8_gu: int
    num_nvfp4_down: int
    num_fp8_down: int
    experts_gib: float
    dense_bf16_gib: float
    dense_fp8_gib: float
    mtp_gib: float
    total_bf16_dense_gib: float
    total_fp8_dense_gib: float
    total_fp8_dense_no_mtp_gib: float
    host_pinned_gib: float
    fits_24gb_fp8_dense: bool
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


def resolve_fp8_layer_sets(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    """Return `(fp8_gate_up_layers, fp8_down_layers)` honoring `--rco-preset` and explicit overrides."""
    if args.rco_preset is not None:
        gu, dn, _desc = RCO_PRESETS[args.rco_preset]
        return list(gu), list(dn)
    if args.fp8_gate_up_layers is not None or args.fp8_down_layers is not None:
        gu = parse_layer_list(args.fp8_gate_up_layers or "", QWEN4_NUM_LAYERS)
        dn = parse_layer_list(args.fp8_down_layers or "", QWEN4_NUM_LAYERS)
        if not set(gu).issubset(set(dn)):
            raise ValueError(
                "Siphon supports full-layer FP8 or asymmetric NVFP4-gate/up + FP8-down; "
                f"every --fp8-gate-up-layers entry must also be in --fp8-down-layers (extra: {sorted(set(gu) - set(dn))})"
            )
        return gu, dn
    if args.recipe == "nvfp4_mixed_fp8_sensitive":
        both = parse_layer_list(args.fp8_layers, QWEN4_NUM_LAYERS)
        return both, both
    return [], []


def estimate_vram(
    fp8_gu_layers: list[int],
    fp8_down_layers: list[int],
    keep_mtp: bool,
    ple_fp8: bool,
    num_layers: int = QWEN4_NUM_LAYERS,
) -> VramEstimate:
    n_fp8_gu = len(fp8_gu_layers)
    n_fp8_dn = len(fp8_down_layers)
    n_nvfp4_gu = num_layers - n_fp8_gu
    n_nvfp4_dn = num_layers - n_fp8_dn
    experts_gib = (
        n_nvfp4_gu * NVFP4_GU_GIB_PER_LAYER
        + n_fp8_gu * FP8_GU_GIB_PER_LAYER
        + n_nvfp4_dn * NVFP4_DOWN_GIB_PER_LAYER
        + n_fp8_dn * FP8_DOWN_GIB_PER_LAYER
    )
    mtp_gib = MTP_FP8_GIB if keep_mtp else 0.0
    total_bf16 = experts_gib + BF16_DENSE_GIB + mtp_gib
    total_fp8 = experts_gib + FP8_DENSE_GIB + mtp_gib
    total_fp8_no_mtp = experts_gib + FP8_DENSE_GIB
    host_gib = HOST_EMBED_GIB + (HOST_PLE_FP8_GIB if ple_fp8 else HOST_PLE_BF16_GIB)
    return VramEstimate(
        num_nvfp4_gu=n_nvfp4_gu,
        num_fp8_gu=n_fp8_gu,
        num_nvfp4_down=n_nvfp4_dn,
        num_fp8_down=n_fp8_dn,
        experts_gib=experts_gib,
        dense_bf16_gib=BF16_DENSE_GIB,
        dense_fp8_gib=FP8_DENSE_GIB,
        mtp_gib=mtp_gib,
        total_bf16_dense_gib=total_bf16,
        total_fp8_dense_gib=total_fp8,
        total_fp8_dense_no_mtp_gib=total_fp8_no_mtp,
        host_pinned_gib=host_gib,
        fits_24gb_fp8_dense=(total_fp8_no_mtp <= 21.0),
        fits_32gb_bf16_dense=(total_bf16 <= 27.8),
        fits_32gb_fp8_dense=(total_fp8 <= 27.8),
    )


def print_plan(
    args: argparse.Namespace,
    fp8_gu_layers: list[int],
    fp8_down_layers: list[int],
    est: VramEstimate,
) -> None:
    print("=== Qwen4-35B-A3B Custom Quantization Plan ===")
    print(f"  Source model   : {args.hf_repo or args.model_dir}")
    print(f"  Output dir     : {args.output_dir}")
    print(f"  Backend        : {args.backend}")
    print(f"  Recipe/Preset  : {args.rco_preset or args.recipe}")
    print(f"  FP8 gate/up    : {fp8_gu_layers or 'none'} ({est.num_fp8_gu}/{QWEN4_NUM_LAYERS}, {args.fp8_format})")
    print(f"  FP8 down_proj  : {fp8_down_layers or 'none'} ({est.num_fp8_down}/{QWEN4_NUM_LAYERS}, {args.fp8_format})")
    print(f"  Dense/Attn/HC  : BF16 (runtime `--fp8-dense` optional in Siphon)")
    if args.reuse_ple_from is not None:
        print(f"  PLE 128-shard  : REUSED FP8 E4M3 from {args.reuse_ple_from}")
    else:
        print(f"  PLE 128-shard  : {'FP8 E4M3 + scalar weight_scale' if args.ple_fp8 else 'BF16 (verbatim)'}")
    print(f"  Bundled MTP    : {'preserved (BF16 on disk -> ~0.83 GiB FP8 in Siphon)' if args.keep_mtp else 'omitted'}")
    if args.backend == "modelopt":
        print(
            f"  Calibration    : {args.calib_samples} samples x {args.calib_seq_len} tok "
            f"(sources={args.calib_sources}, algo={args.calib_algo})"
        )
    else:
        mode = "Four-Over-Six + MSE" if args.four_over_six else "MSE"
        print(
            f"  Direct NVFP4   : W4A16 {mode} block-16 grid search "
            f"({args.mse_grid_steps} clip steps, batch={args.expert_batch})"
        )
    print("  --- Siphon Memory Budget (RTX 4090 = 23.56 GiB, RTX 5090 = 31.84 GiB) ---")
    print(f"  Routed experts          : {est.experts_gib:5.2f} GiB VRAM")
    print(f"  Total (--fp8-dense)     : {est.total_fp8_dense_no_mtp_gib:5.2f} GiB VRAM "
          f"({'OK <= 24 GB 4090' if est.fits_24gb_fp8_dense else 'NEEDS 32 GB 5090'})")
    print(f"  Total (--fp8-dense+ MTP): {est.total_fp8_dense_gib:5.2f} GiB VRAM "
          f"({'OK <= 32 GB' if est.fits_32gb_fp8_dense else 'TIGHT/EXCEEDS 32 GB'})")
    print(f"  Total (BF16 dense + MTP): {est.total_bf16_dense_gib:5.2f} GiB VRAM "
          f"({'OK <= 32 GB' if est.fits_32gb_bf16_dense else 'TIGHT/EXCEEDS 32 GB'})")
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
    fp8_gu_layers: list[int],
    fp8_down_layers: list[int],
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

    # Mixed-precision overrides: keep sensitive layers/projections' routed experts in FP8 E4M3.
    for layer_idx in fp8_gu_layers:
        for proj in ("gate_proj", "up_proj"):
            quant_cfg[f"*layers.{layer_idx}.mlp.experts*{proj}*weight_quantizer"] = copy.deepcopy(
                fp8_weight_spec
            )
            quant_cfg[f"*layers.{layer_idx}.mlp.experts*{proj}*input_quantizer"] = {"enable": False}
    for layer_idx in fp8_down_layers:
        quant_cfg[f"*layers.{layer_idx}.mlp.experts*down_proj*weight_quantizer"] = copy.deepcopy(
            fp8_weight_spec
        )
        quant_cfg[f"*layers.{layer_idx}.mlp.experts*down_proj*input_quantizer"] = {"enable": False}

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


def run_modelopt_backend(
    args: argparse.Namespace,
    fp8_gu_layers: list[int],
    fp8_down_layers: list[int],
    repo_root: Path,
) -> None:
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

    quant_cfg = build_modelopt_quant_cfg(mtq, args.recipe, fp8_gu_layers, fp8_down_layers, args.calib_algo)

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

def _e2m1_quantize_nvfp4_w4a16_batch(
    weights_bf16: Any,
    mse_grid_steps: int = 11,
    four_over_six: bool = True,
) -> tuple[Any, Any, Any]:
    """Quantize a 3D batch `[B, rows, cols]` of BF16 weights to exact ModelOpt/Siphon NVFP4.

    Packing matches `crates/siphon-cuda/src/ops/qwen4/qwen4.cu` and `quant_common.cuh`:
      - `W_hat = e2m1(w) * e4m3(weight_scale) * weight_scale_2`
      - `weight`: `uint8 [B, rows, cols // 2]` (low nibble = even col, high nibble = odd col)
      - `weight_scale`: `float8_e4m3fn [B, rows, cols // 16]`
      - `weight_scale_2`: `float32 [B]`

    Evaluates Four-Over-Six adaptive block scaling (`amax / 4.0` vs `amax / 6.0`, i.e.
    `alpha = 1.5` vs `alpha = 1.0`) plus optional MSE alpha grid search over
    `[0.75..1.00]` (and intermediate `[1.125, 1.25, 1.375, 1.5]` when `four_over_six=True`)
    to minimize per-16-element block reconstruction MSE without W4A4 activation clamping.
    """
    import torch  # type: ignore[import-not-found]

    batch, rows, cols = weights_bf16.shape
    if cols % 16 != 0:
        raise ValueError(f"NVFP4 requires cols % 16 == 0, got shape {(batch, rows, cols)}")

    w = weights_bf16.to(torch.float32)
    dev = w.device
    w_blocks = w.view(batch, rows, cols // 16, 16)

    # Per-expert global tensor scale_2 maps max representable value to 448.0 * 6.0.
    global_amax = w.abs().amax(dim=(-2, -1)).clamp(min=1e-12)  # [B]
    scale2 = (global_amax / (448.0 * 6.0)).to(torch.float32)   # [B]
    scale2_3d = scale2.view(batch, 1, 1)

    # Per-16-element block absmax.
    block_amax = w_blocks.abs().amax(dim=-1).clamp(min=1e-12)  # [B, rows, cols // 16]
    base_blk_scale = block_amax / (6.0 * scale2_3d)

    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev, dtype=torch.float32)

    def quant_dequant_with_scale(blk_scale_f32: Any) -> tuple[Any, Any, Any]:
        s_fp8 = blk_scale_f32.clamp(min=1e-12, max=448.0).to(torch.float8_e4m3fn)
        s_eff = s_fp8.to(torch.float32) * scale2_3d
        normed = w_blocks / s_eff.unsqueeze(-1).clamp(min=1e-12)
        mag = normed.abs()
        codes = torch.bucketize(mag, midpoints)  # 0..7
        q_mag = levels[codes]
        signs = normed < 0
        w_hat = torch.where(signs, -q_mag, q_mag) * s_eff.unsqueeze(-1)
        mse = (w_blocks - w_hat).square().mean(dim=-1)
        return s_fp8, codes.to(torch.uint8) | (signs.to(torch.uint8) << 3), mse

    if mse_grid_steps <= 1:
        alphas: list[float] = [1.0, 1.5] if four_over_six else [1.0]
    else:
        step = (1.0 - 0.75) / max(1, mse_grid_steps - 1)
        alphas = [1.0] + [0.75 + i * step for i in range(mse_grid_steps - 1)]
        if four_over_six:
            alphas.extend([1.125, 1.25, 1.375, 1.5])

    best_s_fp8, best_nibbles, best_mse = quant_dequant_with_scale(base_blk_scale * alphas[0])
    for alpha in alphas[1:]:
        cand_s, cand_nib, cand_mse = quant_dequant_with_scale(base_blk_scale * alpha)
        better = cand_mse < best_mse
        best_mse = torch.where(better, cand_mse, best_mse)
        best_s_fp8 = torch.where(better, cand_s, best_s_fp8)
        best_nibbles = torch.where(better.unsqueeze(-1), cand_nib, best_nibbles)

    nib_flat = best_nibbles.view(batch, rows, cols // 2, 2)
    packed = (nib_flat[..., 0] & 0x0F) | ((nib_flat[..., 1] & 0x0F) << 4)
    return packed.contiguous(), best_s_fp8.contiguous(), scale2.contiguous()


def _e2m1_quantize_nvfp4_w4a16(
    weight_bf16: Any,
    mse_grid_steps: int = 11,
    four_over_six: bool = True,
) -> tuple[Any, Any, Any]:
    packed, s_fp8, s2 = _e2m1_quantize_nvfp4_w4a16_batch(
        weight_bf16.unsqueeze(0),
        mse_grid_steps=mse_grid_steps,
        four_over_six=four_over_six,
    )
    return packed[0], s_fp8[0], s2[0]


def _quantize_fp8_batch(
    weights_bf16: Any,
    fp8_format: str = "block128",
) -> tuple[Any, Any, str]:
    """Quantize a 3D batch `[B, rows, cols]` to FP8 E4M3 (`block128` or `per_row`)."""
    import torch  # type: ignore[import-not-found]

    batch, rows, cols = weights_bf16.shape
    w = weights_bf16.to(torch.float32)
    if fp8_format == "block128" and rows % 128 == 0 and cols % 128 == 0:
        br, bc = rows // 128, cols // 128
        blocks = w.view(batch, br, 128, bc, 128).permute(0, 1, 3, 2, 4)  # [B, br, bc, 128, 128]
        amax = blocks.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        scale_inv = (amax / 448.0).to(torch.float32)  # [B, br, bc]
        q = (blocks / scale_inv.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q = q.permute(0, 1, 3, 2, 4).contiguous().view(batch, rows, cols)
        return q, scale_inv.contiguous(), "weight_scale_inv"

    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.squeeze(-1).contiguous(), "weight_scale"


def _quantize_fp8_matrix(
    weight_bf16: Any,
    fp8_format: str = "block128",
) -> tuple[Any, Any, str]:
    q, s, suffix = _quantize_fp8_batch(weight_bf16.unsqueeze(0), fp8_format=fp8_format)
    return q[0], s[0], suffix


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
        self._linked_shards: list[tuple[str, list[str]]] = []
        self._total_bytes = 0

    def add(self, name: str, tensor: Any) -> None:
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self._total_bytes += nbytes

    def link_external_shard(self, src_path: Path, keys: list[str], link_name: str) -> None:
        """Symlink an immutable external shard (e.g. reused FP8 PLE) with zero disk copy."""
        dst_path = self.out_dir / link_name
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        dst_path.symlink_to(src_path.resolve())
        self._linked_shards.append((link_name, list(keys)))
        self._total_bytes += src_path.stat().st_size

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
        for link_name, keys in self._linked_shards:
            for k in keys:
                weight_map[k] = link_name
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


def _reuse_fp8_ple_from_checkpoint(
    reuse_dir: Path,
    writer: ShardedSafetensorsWriter,
    ple_prefix: str,
) -> set[str]:
    """Reuse 128-shard FP8 PLE n-gram table + `weight_scale` from an existing checkpoint.

    PLE-only shards are symlinked directly (zero disk duplication); any PLE tensors residing
    in a mixed shard are copied into the writer's output stream. Returns the set of PLE keys
    already populated so the BF16 source stream can skip them completely.
    """
    from safetensors import safe_open  # type: ignore[import-not-found]

    src_map, _ = _load_safetensors_index(reuse_dir)
    ple_scale_key = f"{ple_prefix}.weight_scale"
    if ple_scale_key not in src_map:
        raise ValueError(f"--reuse-ple-from {reuse_dir} is missing {ple_scale_key}")

    by_shard: dict[Path, list[str]] = {}
    for k, shard_path in src_map.items():
        by_shard.setdefault(shard_path, []).append(k)

    reused_keys: set[str] = set()
    link_idx = 0
    for shard_path, keys in sorted(by_shard.items()):
        ple_keys = [k for k in keys if k == ple_scale_key or k.startswith(f"{ple_prefix}.shard_")]
        if not ple_keys:
            continue
        if len(ple_keys) == len(keys):
            link_idx += 1
            writer.link_external_shard(shard_path, ple_keys, f"ple-fp8-reuse-{link_idx:03d}.safetensors")
            reused_keys.update(ple_keys)
        else:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in ple_keys:
                    writer.add(k, f.get_tensor(k))
                    reused_keys.add(k)

    print(
        f"[direct] reused {len(reused_keys)} FP8 PLE tensors from {reuse_dir} "
        f"({link_idx} symlinked shards, 0 GiB copied for pure PLE shards)",
        flush=True,
    )
    return reused_keys


def _copy_hf_supporting_files(repo_id: str, dst_dir: Path, cache_dir: Path | None) -> list[str]:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for fname in COPY_FILES:
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                cache_dir=str(cache_dir) if cache_dir else None,
            )
            shutil.copy2(local, dst_dir / fname)
            copied.append(fname)
        except Exception:
            continue
    return copied


def run_direct_backend(
    args: argparse.Namespace,
    fp8_gu_layers: list[int],
    fp8_down_layers: list[int],
) -> None:
    """Stream `Qwen/Qwen4-35B-A3B` safetensors on GPU into Siphon-native NVFP4/FP8 shards."""
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fp8_gu_set = set(fp8_gu_layers)
    fp8_down_set = set(fp8_down_layers)
    writer = ShardedSafetensorsWriter(args.output_dir)

    ple_prefix = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding"
    ple_scale_key = f"{ple_prefix}.weight_scale"

    reused_ple_keys: set[str] = set()
    if args.reuse_ple_from is not None:
        reused_ple_keys = _reuse_fp8_ple_from_checkpoint(args.reuse_ple_from, writer, ple_prefix)

    # Resolve shard list from either local `--model-dir` or streaming `--hf-repo`.
    hf_shard_names: list[str] = []
    local_shards: list[Path] = []
    if args.hf_repo:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        print(f"[direct] streaming from HF repo {args.hf_repo} on device={dev}", flush=True)
        idx_file = hf_hub_download(
            repo_id=args.hf_repo,
            filename="model.safetensors.index.json",
            cache_dir=str(args.hf_cache_dir) if args.hf_cache_dir else None,
        )
        idx_json = json.loads(Path(idx_file).read_text(encoding="utf-8"))
        wm_raw: dict[str, str] = idx_json["weight_map"]
        by_shard_name: dict[str, list[str]] = {}
        for k, sname in wm_raw.items():
            by_shard_name.setdefault(sname, []).append(k)
        for sname, keys in sorted(by_shard_name.items()):
            # Skip pure PLE shards if PLE is already reused, and skip pure MTP shards if dropped.
            needed = [
                k
                for k in keys
                if k not in reused_ple_keys and (args.keep_mtp or not k.startswith("mtp."))
            ]
            if needed:
                hf_shard_names.append(sname)
        print(
            f"[direct] {len(hf_shard_names)}/{len(by_shard_name)} HF shards needed "
            f"(skipped {len(by_shard_name) - len(hf_shard_names)} pure-PLE/omitted shards)",
            flush=True,
        )
        ple_global_scale: float | None = None
        if args.ple_fp8 and not reused_ple_keys and ple_scale_key not in wm_raw:
            raise RuntimeError(
                "Quantizing BF16 PLE shards requires --reuse-ple-from <existing-fp8-ple-dir> "
                "or a local --model-dir so PLE global amax can be scanned in two passes."
            )
    else:
        print(f"[direct] streaming from {args.model_dir} on device={dev}", flush=True)
        weight_map, all_shards = _load_safetensors_index(args.model_dir)
        by_shard_path: dict[Path, list[str]] = {}
        for k, sp in weight_map.items():
            by_shard_path.setdefault(sp, []).append(k)
        for sp in all_shards:
            needed = [
                k
                for k in by_shard_path.get(sp, [])
                if k not in reused_ple_keys and (args.keep_mtp or not k.startswith("mtp."))
            ]
            if needed:
                local_shards.append(sp)
        ple_shard_keys = [
            f"{ple_prefix}.shard_{s}.weight"
            for s in range(QWEN4_PLE_SHARDS)
            if f"{ple_prefix}.shard_{s}.weight" in weight_map
        ]
        ple_global_scale = None
        if args.ple_fp8 and not reused_ple_keys and ple_shard_keys and ple_scale_key not in weight_map:
            print(f"[direct] scanning {len(ple_shard_keys)} PLE shards for global FP8 scale...", flush=True)
            amax = 0.0
            for k in ple_shard_keys:
                with safe_open(str(weight_map[k]), framework="pt", device="cpu") as f:
                    t = f.get_tensor(k)
                    amax = max(amax, float(t.abs().max().item()))
            ple_global_scale = max(amax / 448.0, 1e-12)
            writer.add(ple_scale_key, torch.tensor(ple_global_scale, dtype=torch.float32))
            print(f"[direct] PLE global amax={amax:.6f}, weight_scale={ple_global_scale:.8e}", flush=True)

    re_stacked_gu = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp)\.experts\.gate_up_proj$"
    )
    re_stacked_dn = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp)\.experts\.down_proj$"
    )
    re_unfused = re.compile(
        r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.weight$"
    )

    def emit_expert_batch(
        mlp_prefix: str,
        proj: str,
        layer_idx: int,
        w3d: Any,
        use_fp8: bool,
    ) -> None:
        ne = w3d.shape[0]
        bs = max(1, args.expert_batch)
        for start in range(0, ne, bs):
            end = min(ne, start + bs)
            chunk = w3d[start:end].to(device=dev, dtype=torch.bfloat16)
            if use_fp8:
                q, s, scale_suffix = _quantize_fp8_batch(chunk, fp8_format=args.fp8_format)
                q_cpu, s_cpu = q.cpu(), s.cpu()
                for i in range(end - start):
                    base = f"{mlp_prefix}.experts.{start + i}.{proj}"
                    writer.add(f"{base}.weight", q_cpu[i])
                    writer.add(f"{base}.{scale_suffix}", s_cpu[i])
            else:
                packed, s_blk, s2 = _e2m1_quantize_nvfp4_w4a16_batch(
                    chunk,
                    mse_grid_steps=args.mse_grid_steps,
                    four_over_six=args.four_over_six,
                )
                p_cpu, sb_cpu, s2_cpu = packed.cpu(), s_blk.cpu(), s2.cpu()
                for i in range(end - start):
                    base = f"{mlp_prefix}.experts.{start + i}.{proj}"
                    writer.add(f"{base}.weight", p_cpu[i])
                    writer.add(f"{base}.weight_scale", sb_cpu[i])
                    writer.add(f"{base}.weight_scale_2", s2_cpu[i])

    def emit_expert_2d(base_name: str, proj: str, layer_idx: int, w2d: Any) -> None:
        use_fp8 = layer_idx in (fp8_down_set if proj == "down_proj" else fp8_gu_set)
        w_gpu = w2d.to(device=dev, dtype=torch.bfloat16)
        if use_fp8:
            q, s, scale_suffix = _quantize_fp8_matrix(w_gpu, fp8_format=args.fp8_format)
            writer.add(f"{base_name}.weight", q)
            writer.add(f"{base_name}.{scale_suffix}", s)
        else:
            packed, s_blk, s2 = _e2m1_quantize_nvfp4_w4a16(
                w_gpu,
                mse_grid_steps=args.mse_grid_steps,
                four_over_six=args.four_over_six,
            )
            writer.add(f"{base_name}.weight", packed)
            writer.add(f"{base_name}.weight_scale", s_blk)
            writer.add(f"{base_name}.weight_scale_2", s2)

    def process_shard(shard_path: Path, label: str) -> None:
        print(f"[direct] {label}: {shard_path.name}", flush=True)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in reused_ple_keys:
                    continue
                if not args.keep_mtp and key.startswith("mtp."):
                    continue

                if ple_global_scale is not None and key.startswith(f"{ple_prefix}.shard_"):
                    t = f.get_tensor(key).to(device=dev, dtype=torch.float32)
                    q = (t / ple_global_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    writer.add(key, q)
                    continue

                m_gu = re_stacked_gu.match(key)
                if m_gu is not None:
                    mlp_prefix, layer_idx = m_gu.group(1), int(m_gu.group(2))
                    t = f.get_tensor(key)
                    inter = t.shape[1] // 2
                    use_fp8 = layer_idx in fp8_gu_set
                    emit_expert_batch(mlp_prefix, "gate_proj", layer_idx, t[:, :inter, :], use_fp8)
                    emit_expert_batch(mlp_prefix, "up_proj", layer_idx, t[:, inter:, :], use_fp8)
                    continue

                m_dn = re_stacked_dn.match(key)
                if m_dn is not None:
                    mlp_prefix, layer_idx = m_dn.group(1), int(m_dn.group(2))
                    t = f.get_tensor(key)
                    use_fp8 = layer_idx in fp8_down_set
                    emit_expert_batch(mlp_prefix, "down_proj", layer_idx, t, use_fp8)
                    continue

                m_uf = re_unfused.match(key)
                if m_uf is not None:
                    base_name, layer_idx, proj = m_uf.group(1), int(m_uf.group(2)), m_uf.group(4)
                    t = f.get_tensor(key)
                    if t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                        emit_expert_2d(base_name, proj, layer_idx, t)
                    else:
                        writer.add(key, t)
                    continue

                writer.add(key, f.get_tensor(key))

    t0 = time.monotonic()
    if args.hf_repo:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        for idx, sname in enumerate(hf_shard_names, start=1):
            local_str = hf_hub_download(
                repo_id=args.hf_repo,
                filename=sname,
                cache_dir=str(args.hf_cache_dir) if args.hf_cache_dir else None,
            )
            local_p = Path(local_str)
            process_shard(local_p, f"HF shard {idx}/{len(hf_shard_names)}")
            if args.delete_downloaded_shards:
                real_p = local_p.resolve()
                if local_p.is_symlink():
                    local_p.unlink(missing_ok=True)
                real_p.unlink(missing_ok=True)
    else:
        for idx, sp in enumerate(local_shards, start=1):
            process_shard(sp, f"shard {idx}/{len(local_shards)}")

    idx_obj = writer.finalize()
    if args.hf_repo:
        _copy_hf_supporting_files(args.hf_repo, args.output_dir, args.hf_cache_dir)
        if args.reuse_ple_from is not None and (args.reuse_ple_from / "tokenizer-compat").is_dir():
            dst_tc = args.output_dir / "tokenizer-compat"
            if dst_tc.exists():
                shutil.rmtree(dst_tc)
            shutil.copytree(args.reuse_ple_from / "tokenizer-compat", dst_tc)
    else:
        copy_supporting_files(args.model_dir, args.output_dir)

    has_fp8 = bool(fp8_gu_set or fp8_down_set)
    hf_quant_cfg = {
        "producer": {"name": "siphon_qwen4_custom_quant", "version": "2.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION" if has_fp8 else "NVFP4",
            "group_size": 16,
            "weight_only_w4a16": True,
            "four_over_six": bool(args.four_over_six),
            "mse_grid_steps": int(args.mse_grid_steps),
            "rco_preset": args.rco_preset,
            "fp8_gate_up_layers": sorted(fp8_gu_set),
            "fp8_down_layers": sorted(fp8_down_set),
            "fp8_format": args.fp8_format if has_fp8 else None,
            "ple_fp8": bool(args.ple_fp8 or args.reuse_ple_from is not None),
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
        "--hf-repo",
        type=str,
        default=None,
        help="Stream BF16 shards directly from a HuggingFace repo (e.g. `Qwen/Qwen4-35B-A3B`) in `--backend direct`.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=None,
        help="Optional HuggingFace Hub cache directory when streaming via `--hf-repo`.",
    )
    parser.add_argument(
        "--delete-downloaded-shards",
        action="store_true",
        help="Delete each downloaded HF shard immediately after quantizing it (minimizes disk usage).",
    )
    parser.add_argument(
        "--reuse-ple-from",
        type=Path,
        default=None,
        help="Reuse existing FP8 128-shard PLE n-gram table + scale from a local checkpoint (zero-copy symlinks).",
    )
    parser.add_argument(
        "--rco-preset",
        choices=tuple(RCO_PRESETS.keys()),
        default=None,
        help=(
            "ISTA-DASLab RCO-sensitivity mixed-precision preset: "
            + "; ".join(f"`{k}` ({v[2]})" for k, v in RCO_PRESETS.items())
        ),
    )
    parser.add_argument(
        "--fp8-layers",
        type=str,
        default="20,33,39",
        help="Comma/range list of full layers kept in FP8 for `nvfp4_mixed_fp8_sensitive` (default: RCO top-3 20,33,39).",
    )
    parser.add_argument(
        "--fp8-gate-up-layers",
        type=str,
        default=None,
        help="Explicit layers whose `gate_proj` and `up_proj` stay FP8 (must be a subset of `--fp8-down-layers`).",
    )
    parser.add_argument(
        "--fp8-down-layers",
        type=str,
        default=None,
        help="Explicit layers whose `down_proj` stays FP8 (enables asymmetric NVFP4 gate/up + FP8 down in Siphon).",
    )
    parser.add_argument(
        "--no-four-over-six",
        dest="four_over_six",
        action="store_false",
        default=True,
        help="Disable Four-Over-Six (`amax / 4.0` vs `amax / 6.0`) adaptive block scaling in `--backend direct`.",
    )
    parser.add_argument(
        "--expert-batch",
        type=int,
        default=32,
        help="Number of experts quantized per GPU batch in `--backend direct` (default: 32; <1 GiB VRAM).",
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
    fp8_gu_layers, fp8_down_layers = resolve_fp8_layer_sets(args)
    est = estimate_vram(
        fp8_gu_layers=fp8_gu_layers,
        fp8_down_layers=fp8_down_layers,
        keep_mtp=args.keep_mtp,
        ple_fp8=bool(args.ple_fp8 or args.reuse_ple_from is not None),
    )
    print_plan(args, fp8_gu_layers, fp8_down_layers, est)

    if args.plan_only:
        return 0

    if not args.hf_repo and not args.model_dir.is_dir():
        print(f"Error: --model-dir does not exist: {args.model_dir}", file=sys.stderr)
        return 2

    if args.backend == "modelopt":
        if args.hf_repo:
            print("Error: --hf-repo streaming is only supported with --backend direct", file=sys.stderr)
            return 2
        run_modelopt_backend(args, fp8_gu_layers, fp8_down_layers, repo_root)
    else:
        run_direct_backend(args, fp8_gu_layers, fp8_down_layers)

    recipe_meta = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": str(args.hf_repo or args.model_dir),
        "backend": args.backend,
        "recipe": args.rco_preset or args.recipe,
        "rco_preset": args.rco_preset,
        "fp8_gate_up_layers": fp8_gu_layers,
        "fp8_down_layers": fp8_down_layers,
        "fp8_format": args.fp8_format,
        "four_over_six": bool(args.four_over_six),
        "ple_fp8": bool(args.ple_fp8 or args.reuse_ple_from is not None),
        "reused_ple_from": str(args.reuse_ple_from) if args.reuse_ple_from else None,
        "keep_mtp": args.keep_mtp,
        "calib_samples": args.calib_samples if args.backend == "modelopt" else None,
        "calib_sources": args.calib_sources if args.backend == "modelopt" else None,
        "calib_algo": (
            args.calib_algo
            if args.backend == "modelopt"
            else f"direct_{'4o6_' if args.four_over_six else ''}mse_grid_{args.mse_grid_steps}"
        ),
        "vram_estimate_gib": {
            "experts": round(est.experts_gib, 3),
            "total_fp8_dense": round(est.total_fp8_dense_no_mtp_gib, 3),
            "total_fp8_dense_with_mtp": round(est.total_fp8_dense_gib, 3),
            "total_bf16_dense_with_mtp": round(est.total_bf16_dense_gib, 3),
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
