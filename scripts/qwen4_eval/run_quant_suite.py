#!/usr/bin/env python3
"""Orchestrate Qwen4-35B-A3B quantization quality & throughput benchmarks via Siphon.

Evaluates Siphon's `target/release/siphon bench` subcommand across:
  1. `bf16`            - Qwen/Qwen4-35B-A3B (reference; writes F32 log-probs via --save-ref-logprobs)
  2. `fp8_official`    - Qwen/Qwen4-35B-A3B-FP8 (--compare-ref-logprobs)
  3. `nvfp4_bf16dense` - RadixArk/Qwen4-35B-A3B-NVFP4 (default BF16 dense + W4A16 NVFP4 experts)
  4. `nvfp4_fp8dense`  - RadixArk/Qwen4-35B-A3B-NVFP4 --fp8-dense (32 GB Talos fast mode)
  5. Optional `--extra-model <label>=<path>[:fp8-dense]` for custom quantizations

To cap peak temporary disk usage under ~4 GiB (2,048 tokens * 248,320 vocab * 4 B ≈ 2.03 GiB;
4,096 tokens ≈ 4.07 GiB), evaluation runs corpus-by-corpus and deletes each corpus's temporary
reference `.bin` immediately after all models finish comparing against it.

Optionally runs `--bench-throughput` to measure prefill tok/s, plain decode tok/s, and
bundled MTP (`K=2`) decode tok/s + acceptance rate on every precision variant.

Writes `summary.json` and `summary.md` with:
  PPL, ΔPPL, KL(BF16‖Q), RevKL(Q‖BF16), JSD, Top-1 Agree %, Top-5 Hit %,
  VRAM, Plain tok/s, MTP tok/s, MTP Accept.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CORPORA = ("wikitext2", "code", "math_reasoning", "long_ctx_4k")


@dataclass(frozen=True)
class ModelSpec:
    label: str
    path: Path
    fp8_dense: bool = False
    is_reference: bool = False
    description: str = ""


@dataclass
class EvalMetrics:
    corpus: str
    model: str
    num_tokens: int
    status: str = "ok"
    error: str | None = None
    elapsed_s: float | None = None
    ppl: float | None = None
    nll: float | None = None
    delta_ppl: float | None = None
    delta_ppl_pct: float | None = None
    kl: float | None = None
    rev_kl: float | None = None
    jsd: float | None = None
    top1_agree_pct: float | None = None
    top5_hit_pct: float | None = None
    vram_pool_gib: float | None = None
    vram_used_gib: float | None = None
    vram_total_gib: float | None = None
    prefill_tok_s: float | None = None
    log_file: str | None = None
    command: list[str] = field(default_factory=list)


@dataclass
class BenchMetrics:
    model: str
    status: str = "ok"
    error: str | None = None
    vram_pool_gib: float | None = None
    vram_used_gib: float | None = None
    vram_total_gib: float | None = None
    prefill_tok_s: float | None = None
    plain_tok_s: float | None = None
    plain_ms_tok: float | None = None
    mtp_available: bool | None = None
    mtp_k: int | None = None
    mtp_tok_s: float | None = None
    mtp_ms_tok: float | None = None
    mtp_accept_pct: float | None = None
    mtp_tok_per_round: float | None = None
    mtp_vram_pool_gib: float | None = None
    plain_log_file: str | None = None
    mtp_log_file: str | None = None


# ---------------------------------------------------------------------------
# Output parsing (JSON line first, then flexible key=value & qwen4.rs regexes)
# ---------------------------------------------------------------------------

_FLOAT = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"

# Exact patterns from crates/siphon-cli/src/bench.rs:
_RE_VRAM = re.compile(
    r"VRAM\s+free\s+" + _FLOAT + r"/" + _FLOAT + r"\s+GiB\s+\(pool\s+used\s+" + _FLOAT + r"\s+GiB\)"
)
_RE_PREFILL = re.compile(
    r"prefill\s+(\d+)\s+tokens?\s+in\s+" + _FLOAT + r"\s+ms\s+\(" + _FLOAT + r"\s+tok/s\)"
)
_RE_PLAIN_DECODE = re.compile(
    r"\bdecode\s+(\d+)\s+steps?\s+in\s+" + _FLOAT + r"\s+ms\s+\(" + _FLOAT + r"\s+tok/s,\s*" + _FLOAT + r"\s+ms/tok\)"
)
_RE_MTP_DECODE = re.compile(
    r"MTP\s+decode\s+\(K=(\d+)\):\s*(\d+)\s+toks?\s+in\s+" + _FLOAT + r"\s+ms\s+\("
    + _FLOAT + r"\s+tok/s,\s*" + _FLOAT + r"\s+ms/tok\)\s*\|\s*rounds=(\d+),\s*"
    r"accepted=(\d+)/(\d+)\s*\(" + _FLOAT + r"%\),\s*avg=" + _FLOAT + r"\s+tok/round"
)

# Flexible evaluation metric patterns (covers key=val, table, and colon-separated prose):
_EVAL_REGEXES: dict[str, list[re.Pattern[str]]] = {
    "ppl": [
        re.compile(r"(?:^|[\s,|])(?:ppl|perplexity)\s*[:=]\s*" + _FLOAT, re.IGNORECASE),
    ],
    "nll": [
        re.compile(r"(?:^|[\s,|])(?:mean_nll|avg_nll|nll|loss)\s*[:=]\s*" + _FLOAT, re.IGNORECASE),
    ],
    "rev_kl": [
        re.compile(
            r"(?:rev_kl|reverse_kl|rkl|kl_rev|kl\s*\(\s*(?:q|cur|cand|model|test)\s*\|\|?\s*(?:bf16|ref|p)\s*\))\s*[:=]\s*"
            + _FLOAT,
            re.IGNORECASE,
        ),
    ],
    "kl": [
        re.compile(
            r"(?:forward_kl|fwd_kl|kl_fwd|mean_kl|kl\s*\(\s*(?:bf16|ref|p)\s*\|\|?\s*(?:q|cur|cand|model|test)\s*\)|(?<![a-z_])kl)\s*[:=]\s*"
            + _FLOAT,
            re.IGNORECASE,
        ),
    ],
    "jsd": [
        re.compile(r"(?:^|[\s,|])(?:mean_jsd|js_div(?:ergence)?|jsd)\s*[:=]\s*" + _FLOAT, re.IGNORECASE),
    ],
    "top1": [
        re.compile(
            r"(?:top[-_]?1(?:[_\s]+(?:agree(?:ment)?|match|acc))?(?:_pct)?)\s*[:=]\s*" + _FLOAT + r"\s*(%?)",
            re.IGNORECASE,
        ),
    ],
    "top5": [
        re.compile(
            r"(?:top[-_]?5(?:[_\s]+(?:hit|agree(?:ment)?|match|acc))?(?:_pct)?)\s*[:=]\s*" + _FLOAT + r"\s*(%?)",
            re.IGNORECASE,
        ),
    ],
}

_JSON_KEY_MAP: dict[str, tuple[str, ...]] = {
    "ppl": ("ppl", "perplexity"),
    "nll": ("nll", "mean_nll", "avg_nll", "loss"),
    "kl": ("kl", "forward_kl", "fwd_kl", "kl_fwd", "mean_kl", "kl_ref_cur", "kl_bf16_q"),
    "rev_kl": ("rev_kl", "reverse_kl", "rkl", "kl_rev", "mean_rev_kl", "kl_cur_ref", "kl_q_bf16"),
    "jsd": ("jsd", "mean_jsd", "js_divergence"),
    "top1_agree_pct": ("top1_agree_pct", "top1_pct", "top1_agree", "top1_agreement", "top1_match", "top1"),
    "top5_hit_pct": ("top5_hit_pct", "top5_pct", "top5_hit", "top5_agree", "top5_match", "top5"),
}


def _to_pct(val: float, has_percent_sign: bool, key_name: str = "") -> float:
    """Normalize a ratio (0..1) or percentage (0..100) into percentage [0, 100]."""
    if has_percent_sign or key_name.endswith("_pct"):
        return val
    if 0.0 <= val <= 1.0:
        return val * 100.0
    return val


def _extract_json_metrics(text: str) -> dict[str, float]:
    """Scan stdout/stderr lines for a structured JSON summary line."""
    found: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("eval_json="):
            line = line[len("eval_json=") :].strip()
        elif line.startswith("metrics_json="):
            line = line[len("metrics_json=") :].strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        for dst, aliases in _JSON_KEY_MAP.items():
            for alias in aliases:
                if alias in obj and isinstance(obj[alias], (int, float)):
                    v = float(obj[alias])
                    if dst in ("top1_agree_pct", "top5_hit_pct"):
                        v = _to_pct(v, has_percent_sign=False, key_name=alias)
                    found[dst] = v
                    break
    return found


def parse_qwen4_output(text: str) -> dict[str, Any]:
    """Parse VRAM, timing, MTP, and quality metrics from `qwen4` stdout+stderr."""
    parsed: dict[str, Any] = {}

    # 1. VRAM (prefer the last match, which reflects post-model-state allocation).
    vram_matches = list(_RE_VRAM.finditer(text))
    if vram_matches:
        m = vram_matches[-1]
        free_gib = float(m.group(1))
        total_gib = float(m.group(2))
        pool_gib = float(m.group(3))
        parsed["vram_free_gib"] = free_gib
        parsed["vram_total_gib"] = total_gib
        parsed["vram_used_gib"] = max(0.0, total_gib - free_gib)
        parsed["vram_pool_gib"] = pool_gib

    # 2. Prefill & Decode throughput.
    pre_m = _RE_PREFILL.search(text)
    if pre_m:
        parsed["prefill_tokens"] = int(pre_m.group(1))
        parsed["prefill_ms"] = float(pre_m.group(2))
        parsed["prefill_tok_s"] = float(pre_m.group(3))

    dec_m = _RE_PLAIN_DECODE.search(text)
    if dec_m:
        parsed["plain_steps"] = int(dec_m.group(1))
        parsed["plain_ms"] = float(dec_m.group(2))
        parsed["plain_tok_s"] = float(dec_m.group(3))
        parsed["plain_ms_tok"] = float(dec_m.group(4))

    mtp_m = _RE_MTP_DECODE.search(text)
    if mtp_m:
        parsed["mtp_k"] = int(mtp_m.group(1))
        parsed["mtp_tokens"] = int(mtp_m.group(2))
        parsed["mtp_ms"] = float(mtp_m.group(3))
        parsed["mtp_tok_s"] = float(mtp_m.group(4))
        parsed["mtp_ms_tok"] = float(mtp_m.group(5))
        parsed["mtp_rounds"] = int(mtp_m.group(6))
        parsed["mtp_accepted"] = int(mtp_m.group(7))
        parsed["mtp_drafted"] = int(mtp_m.group(8))
        parsed["mtp_accept_pct"] = float(mtp_m.group(9))
        parsed["mtp_tok_per_round"] = float(mtp_m.group(10))

    # 3. Structured JSON metrics line (takes priority if present).
    parsed.update(_extract_json_metrics(text))

    # 4. Regex fallback for human-readable / key=value eval lines.
    for key, patterns in _EVAL_REGEXES.items():
        dst_key = (
            "top1_agree_pct"
            if key == "top1"
            else "top5_hit_pct"
            if key == "top5"
            else key
        )
        if dst_key in parsed:
            continue
        for pat in patterns:
            matches = list(pat.finditer(text))
            if not matches:
                continue
            m = matches[-1]
            val = float(m.group(1))
            if key in ("top1", "top5"):
                has_pct = bool(m.lastindex and m.lastindex >= 2 and m.group(2) == "%")
                val = _to_pct(val, has_percent_sign=has_pct)
            parsed[dst_key] = val
            break

    # Derive PPL from NLL if only NLL was reported (or vice versa).
    if "ppl" not in parsed and "nll" in parsed:
        parsed["ppl"] = math.exp(parsed["nll"])
    elif "nll" not in parsed and "ppl" in parsed and parsed["ppl"] > 0:
        parsed["nll"] = math.log(parsed["ppl"])

    return parsed


# ---------------------------------------------------------------------------
# Model & Corpus discovery
# ---------------------------------------------------------------------------

def parse_extra_model(spec: str) -> ModelSpec:
    """Parse `--extra-model <label>=<path>[:fp8-dense]`."""
    if "=" not in spec:
        raise ValueError(
            f"Invalid --extra-model {spec!r}; expected format <label>=<path>[:fp8-dense]"
        )
    label, rest = spec.split("=", 1)
    label = label.strip()
    rest = rest.strip()
    if not label or not rest:
        raise ValueError(f"Invalid --extra-model {spec!r}; empty label or path")

    fp8_dense = False
    if rest.endswith(":fp8-dense"):
        fp8_dense = True
        rest = rest[: -len(":fp8-dense")]
    elif rest.endswith(":bf16-dense"):
        fp8_dense = False
        rest = rest[: -len(":bf16-dense")]

    mode_desc = "custom + --fp8-dense" if fp8_dense else "custom"
    return ModelSpec(
        label=label,
        path=Path(rest),
        fp8_dense=fp8_dense,
        is_reference=False,
        description=mode_desc,
    )


def build_model_list(args: argparse.Namespace) -> list[ModelSpec]:
    bf16_dir = args.bf16_dir or (Path(os.environ["QWEN4_BF16_DIR"]) if "QWEN4_BF16_DIR" in os.environ else None)
    fp8_dir = args.fp8_dir or (Path(os.environ["QWEN4_FP8_DIR"]) if "QWEN4_FP8_DIR" in os.environ else None)
    nvfp4_dir = args.nvfp4_dir or (Path(os.environ["QWEN4_NVFP4_DIR"]) if "QWEN4_NVFP4_DIR" in os.environ else None)

    models: list[ModelSpec] = []
    if bf16_dir is not None:
        models.append(
            ModelSpec(
                label="bf16",
                path=bf16_dir,
                fp8_dense=False,
                is_reference=True,
                description="Official BF16 (Qwen/Qwen4-35B-A3B)",
            )
        )
    if fp8_dir is not None:
        models.append(
            ModelSpec(
                label="fp8_official",
                path=fp8_dir,
                fp8_dense=False,
                is_reference=False,
                description="Official FP8 (Qwen/Qwen4-35B-A3B-FP8)",
            )
        )
    if nvfp4_dir is not None:
        models.append(
            ModelSpec(
                label="nvfp4_bf16dense",
                path=nvfp4_dir,
                fp8_dense=False,
                is_reference=False,
                description="RadixArk NVFP4 (BF16 dense + W4A16 experts)",
            )
        )
        models.append(
            ModelSpec(
                label="nvfp4_fp8dense",
                path=nvfp4_dir,
                fp8_dense=True,
                is_reference=False,
                description="RadixArk NVFP4 + --fp8-dense (32 GB Talos mode)",
            )
        )
    for raw in args.extra_model or []:
        models.append(parse_extra_model(raw))

    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        by_label = {m.label: m for m in models}
        missing = [w for w in wanted if w not in by_label]
        if missing:
            raise ValueError(f"--models requested unknown/unconfigured models: {missing}")
        models = [by_label[w] for w in wanted]

    # Validate unique labels.
    seen: set[str] = set()
    for m in models:
        if m.label in seen:
            raise ValueError(f"Duplicate model label: {m.label!r}")
        seen.add(m.label)

    # Mark chosen reference model.
    if args.ref_model:
        updated: list[ModelSpec] = []
        found_ref = False
        for m in models:
            is_ref = m.label == args.ref_model
            found_ref = found_ref or is_ref
            updated.append(
                ModelSpec(
                    label=m.label,
                    path=m.path,
                    fp8_dense=m.fp8_dense,
                    is_reference=is_ref,
                    description=m.description,
                )
            )
        if not found_ref and not args.bench_only:
            raise ValueError(f"--ref-model {args.ref_model!r} is not in the configured model list")
        models = updated

    # Ensure reference model runs first.
    models.sort(key=lambda m: (0 if m.is_reference else 1))
    return models


def load_corpora(corpora_dir: Path, names: list[str]) -> list[tuple[str, Path, int]]:
    out: list[tuple[str, Path, int]] = []
    for name in names:
        path = corpora_dir / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Corpus file not found: {path}. Run scripts/qwen4_eval/prepare_corpora.py first."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError(f"Corpus {path} must be a non-empty JSON array of token IDs")
        out.append((name, path, len(data)))
    return out


def compute_capacity(num_tokens: int, extra_capacity: int) -> int:
    raw = max(4096, num_tokens + extra_capacity)
    # Round up to multiple of 256 for clean KV-cache alignment.
    return ((raw + 255) // 256) * 256


# ---------------------------------------------------------------------------
# Subprocess execution helpers
# ---------------------------------------------------------------------------

def run_qwen4_cmd(
    cmd: list[str],
    log_path: Path,
    dry_run: bool = False,
) -> tuple[int, str, float]:
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    print(f"  $ {cmd_str}", flush=True)
    if dry_run:
        return 0, "", 0.0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    output = proc.stdout or ""
    header = (
        f"# cmd: {cmd_str}\n"
        f"# exit_code: {proc.returncode}\n"
        f"# elapsed_s: {elapsed:.3f}\n"
        f"# timestamp_utc: {datetime.now(timezone.utc).isoformat()}\n\n"
    )
    log_path.write_text(header + output, encoding="utf-8")
    return proc.returncode, output, elapsed


def query_gpu_info() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def query_git_rev(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Report generation (`summary.json` & `summary.md`)
# ---------------------------------------------------------------------------

def _mean(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _fmt_float(val: float | None, fmt: str = ".4f", suffix: str = "", signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    prefix = "+" if signed and val >= 0 else ""
    return f"{prefix}{val:{fmt}}{suffix}"


def _build_aggregate(
    models: list[ModelSpec],
    corpora_names: list[str],
    eval_results: dict[str, dict[str, EvalMetrics]],
    bench_results: dict[str, BenchMetrics],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in models:
        c_metrics = [
            eval_results[c][m.label]
            for c in corpora_names
            if c in eval_results and m.label in eval_results[c] and eval_results[c][m.label].status == "ok"
        ]
        b = bench_results.get(m.label)
        vram_pool = _mean([x.vram_pool_gib for x in c_metrics])
        if vram_pool is None and b is not None:
            vram_pool = b.vram_pool_gib
        vram_used = _mean([x.vram_used_gib for x in c_metrics])
        if vram_used is None and b is not None:
            vram_used = b.vram_used_gib

        rows.append(
            {
                "model": m.label,
                "description": m.description,
                "fp8_dense": m.fp8_dense,
                "is_reference": m.is_reference,
                "corpora_completed": len(c_metrics),
                "mean_ppl": _mean([x.ppl for x in c_metrics]),
                "mean_delta_ppl": _mean([x.delta_ppl for x in c_metrics]),
                "mean_kl": _mean([x.kl for x in c_metrics]),
                "mean_rev_kl": _mean([x.rev_kl for x in c_metrics]),
                "mean_jsd": _mean([x.jsd for x in c_metrics]),
                "mean_top1_agree_pct": _mean([x.top1_agree_pct for x in c_metrics]),
                "mean_top5_hit_pct": _mean([x.top5_hit_pct for x in c_metrics]),
                "vram_pool_gib": vram_pool,
                "vram_used_gib": vram_used,
                "prefill_tok_s": b.prefill_tok_s if b else _mean([x.prefill_tok_s for x in c_metrics]),
                "plain_tok_s": b.plain_tok_s if b else None,
                "mtp_tok_s": b.mtp_tok_s if b else None,
                "mtp_accept_pct": b.mtp_accept_pct if b else None,
                "mtp_tok_per_round": b.mtp_tok_per_round if b else None,
            }
        )
    return rows


def render_markdown(
    metadata: dict[str, Any],
    models: list[ModelSpec],
    corpora_info: list[tuple[str, Path, int]],
    eval_results: dict[str, dict[str, EvalMetrics]],
    bench_results: dict[str, BenchMetrics],
    aggregate: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# Qwen4-35B-A3B Quantization Evaluation Summary")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{metadata['timestamp_utc']}`")
    if metadata.get("git_rev"):
        lines.append(f"- **Siphon Git Rev:** `{metadata['git_rev']}`")
    if metadata.get("gpu"):
        lines.append(f"- **GPU:** `{metadata['gpu']}`")
    lines.append(f"- **Binary:** `{metadata['qwen4_bin']}`")
    if corpora_info:
        corpus_desc = ", ".join(f"`{name}` ({n} tok)" for name, _, n in corpora_info)
        lines.append(f"- **Corpora:** {corpus_desc}")
    lines.append("")

    # 1. Aggregate Overview Table (includes all required columns).
    lines.append("## Aggregate Summary (Mean Across Corpora + Throughput)")
    lines.append("")
    lines.append(
        "| Model | PPL | ΔPPL | KL(BF16‖Q) | RevKL(Q‖BF16) | JSD | Top-1 Agree % | Top-5 Hit % "
        "| VRAM | Plain tok/s | MTP tok/s | MTP Accept |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in aggregate:
        vram_val = row["vram_pool_gib"] if row["vram_pool_gib"] is not None else row["vram_used_gib"]
        lines.append(
            f"| `{row['model']}` "
            f"| {_fmt_float(row['mean_ppl'], '.3f')} "
            f"| {_fmt_float(row['mean_delta_ppl'], '.3f', signed=True)} "
            f"| {_fmt_float(row['mean_kl'], '.5f')} "
            f"| {_fmt_float(row['mean_rev_kl'], '.5f')} "
            f"| {_fmt_float(row['mean_jsd'], '.5f')} "
            f"| {_fmt_float(row['mean_top1_agree_pct'], '.2f', '%')} "
            f"| {_fmt_float(row['mean_top5_hit_pct'], '.2f', '%')} "
            f"| {_fmt_float(vram_val, '.2f', ' GiB')} "
            f"| {_fmt_float(row['plain_tok_s'], '.1f')} "
            f"| {_fmt_float(row['mtp_tok_s'], '.1f')} "
            f"| {_fmt_float(row['mtp_accept_pct'], '.1f', '%')} |"
        )
    lines.append("")

    # 2. Per-Corpus Breakdown Tables.
    for corpus_name, _cpath, n_tokens in corpora_info:
        if corpus_name not in eval_results:
            continue
        extra_note = " *(exercises sparse QSA attention past 2,048-token indexer cutoff)*" if n_tokens > 2048 else ""
        lines.append(f"## Corpus: `{corpus_name}` ({n_tokens} tokens){extra_note}")
        lines.append("")
        lines.append(
            "| Model | PPL | ΔPPL | KL(BF16‖Q) | RevKL(Q‖BF16) | JSD | Top-1 Agree % | Top-5 Hit % | VRAM | Status |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for m in models:
            em = eval_results[corpus_name].get(m.label)
            if em is None:
                continue
            vram_val = em.vram_pool_gib if em.vram_pool_gib is not None else em.vram_used_gib
            status_str = "ok" if em.status == "ok" else f"ERR ({em.error or em.status})"
            lines.append(
                f"| `{m.label}` "
                f"| {_fmt_float(em.ppl, '.3f')} "
                f"| {_fmt_float(em.delta_ppl, '.3f', signed=True)} "
                f"| {_fmt_float(em.kl, '.5f')} "
                f"| {_fmt_float(em.rev_kl, '.5f')} "
                f"| {_fmt_float(em.jsd, '.5f')} "
                f"| {_fmt_float(em.top1_agree_pct, '.2f', '%')} "
                f"| {_fmt_float(em.top5_hit_pct, '.2f', '%')} "
                f"| {_fmt_float(vram_val, '.2f', ' GiB')} "
                f"| {status_str} |"
            )
        lines.append("")

    # 3. Throughput & Speculative Decoding Details (when benchmarked).
    if bench_results:
        lines.append("## Throughput & MTP Speculative Decoding Benchmark")
        lines.append("")
        lines.append(
            "| Model | VRAM (Pool) | Prefill tok/s | Plain tok/s | Plain ms/tok "
            "| MTP (K=2) tok/s | MTP Speedup | MTP Accept | Tok/Round | MTP VRAM |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            b = bench_results.get(m.label)
            if b is None:
                continue
            speedup = (
                b.mtp_tok_s / b.plain_tok_s
                if (b.mtp_tok_s and b.plain_tok_s and b.plain_tok_s > 0)
                else None
            )
            mtp_str = "N/A" if b.mtp_available is False else _fmt_float(b.mtp_tok_s, ".1f")
            acc_str = "N/A" if b.mtp_available is False else _fmt_float(b.mtp_accept_pct, ".1f", "%")
            tpr_str = "N/A" if b.mtp_available is False else _fmt_float(b.mtp_tok_per_round, ".2f")
            lines.append(
                f"| `{m.label}` "
                f"| {_fmt_float(b.vram_pool_gib, '.2f', ' GiB')} "
                f"| {_fmt_float(b.prefill_tok_s, '.1f')} "
                f"| {_fmt_float(b.plain_tok_s, '.1f')} "
                f"| {_fmt_float(b.plain_ms_tok, '.2f')} "
                f"| {mtp_str} "
                f"| {_fmt_float(speedup, '.2f', 'x')} "
                f"| {acc_str} "
                f"| {tpr_str} "
                f"| {_fmt_float(b.mtp_vram_pool_gib, '.2f', ' GiB')} |"
            )
        lines.append("")

    # 4. Model Registry Legend.
    lines.append("## Model Variants")
    lines.append("")
    for m in models:
        flags = " (`--fp8-dense`)" if m.fp8_dense else ""
        ref = " **[reference]**" if m.is_reference else ""
        lines.append(f"- **`{m.label}`**{ref}{flags}: `{m.path}` — {m.description}")
    lines.append("")
    return "\n".join(lines)


def write_reports(
    out_dir: Path,
    metadata: dict[str, Any],
    models: list[ModelSpec],
    corpora_info: list[tuple[str, Path, int]],
    eval_results: dict[str, dict[str, EvalMetrics]],
    bench_results: dict[str, BenchMetrics],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpora_names = [name for name, _, _ in corpora_info]
    aggregate = _build_aggregate(models, corpora_names, eval_results, bench_results)

    summary_obj = {
        "schema_version": 1,
        "metadata": metadata,
        "models": [
            {
                "label": m.label,
                "path": str(m.path),
                "fp8_dense": m.fp8_dense,
                "is_reference": m.is_reference,
                "description": m.description,
            }
            for m in models
        ],
        "corpora": {name: {"path": str(path), "num_tokens": n} for name, path, n in corpora_info},
        "aggregate": aggregate,
        "per_corpus": {
            c: {mlabel: asdict(em) for mlabel, em in cmap.items()}
            for c, cmap in eval_results.items()
        },
        "throughput": {mlabel: asdict(bm) for mlabel, bm in bench_results.items()},
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8"
    )
    md = render_markdown(metadata, models, corpora_info, eval_results, bench_results, aggregate)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Resume helper
# ---------------------------------------------------------------------------

def load_existing_results(
    summary_path: Path,
) -> tuple[dict[str, dict[str, EvalMetrics]], dict[str, BenchMetrics]]:
    eval_results: dict[str, dict[str, EvalMetrics]] = {}
    bench_results: dict[str, BenchMetrics] = {}
    if not summary_path.is_file():
        return eval_results, bench_results
    try:
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return eval_results, bench_results

    for corpus, cmap in raw.get("per_corpus", {}).items():
        eval_results[corpus] = {}
        for mlabel, entry in cmap.items():
            if isinstance(entry, dict) and entry.get("status") == "ok":
                eval_results[corpus][mlabel] = EvalMetrics(**entry)
    for mlabel, entry in raw.get("throughput", {}).items():
        if isinstance(entry, dict) and entry.get("status") == "ok":
            bench_results[mlabel] = BenchMetrics(**entry)
    return eval_results, bench_results


# ---------------------------------------------------------------------------
# Throughput benchmark runner
# ---------------------------------------------------------------------------

def prepare_bench_prompt(
    out_dir: Path,
    corpora_info: list[tuple[str, Path, int]],
    prompt_corpus: str,
    prompt_tokens: int,
) -> tuple[Path, int]:
    """Slice a deterministic prompt token array for throughput benchmarking."""
    chosen_path: Path | None = None
    for name, path, _ in corpora_info:
        if name == prompt_corpus:
            chosen_path = path
            break
    if chosen_path is None and corpora_info:
        chosen_path = corpora_info[0][1]

    if chosen_path is not None:
        ids = json.loads(chosen_path.read_text(encoding="utf-8"))[:prompt_tokens]
    else:
        # Fallback Qwen 4 default prompt from crates/siphon-cli/src/bench.rs.
        ids = [248045, 846, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 248046, 198, 248045, 74455, 198, 248068]

    prompt_path = out_dir / "bench_prompt.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(json.dumps(ids) + "\n", encoding="utf-8")
    return prompt_path, len(ids)


def run_throughput_benchmarks(
    args: argparse.Namespace,
    models: list[ModelSpec],
    corpora_info: list[tuple[str, Path, int]],
    bench_results: dict[str, BenchMetrics],
    out_dir: Path,
    metadata: dict[str, Any],
    eval_results: dict[str, dict[str, EvalMetrics]],
) -> None:
    prompt_path, n_prompt = prepare_bench_prompt(
        out_dir, corpora_info, args.bench_prompt_corpus, args.bench_prompt_tokens
    )
    cap = compute_capacity(n_prompt + args.bench_steps, args.extra_capacity)
    logs_dir = out_dir / "logs"

    print(
        f"\n=== Throughput Benchmark (prompt={n_prompt} tok, steps={args.bench_steps}, "
        f"MTP K={args.bench_mtp_steps}, cap={cap}) ===",
        flush=True,
    )

    for m in models:
        if args.resume and m.label in bench_results and bench_results[m.label].status == "ok":
            print(f"[skip/resume] bench {m.label}", flush=True)
            continue

        bm = BenchMetrics(model=m.label)

        # 1. Plain decode run.
        plain_cmd = [str(args.qwen4_bin), "bench", str(m.path)]
        if m.fp8_dense:
            plain_cmd.append("--fp8-dense")
        plain_cmd.extend(
            [
                "--tokens-file",
                str(prompt_path),
                "--steps",
                str(args.bench_steps),
                "--capacity",
                str(cap),
            ]
        )
        plain_log = logs_dir / f"bench__{m.label}__plain.log"
        bm.plain_log_file = str(plain_log)
        print(f"[bench plain] {m.label}", flush=True)
        rc, out, _ = run_qwen4_cmd(plain_cmd, plain_log, dry_run=args.dry_run)
        if rc != 0:
            bm.status = "failed"
            bm.error = f"plain decode exited with code {rc}"
            bench_results[m.label] = bm
            write_reports(out_dir, metadata, models, corpora_info, eval_results, bench_results)
            continue

        p = parse_qwen4_output(out)
        bm.vram_pool_gib = p.get("vram_pool_gib")
        bm.vram_used_gib = p.get("vram_used_gib")
        bm.vram_total_gib = p.get("vram_total_gib")
        bm.prefill_tok_s = p.get("prefill_tok_s")
        bm.plain_tok_s = p.get("plain_tok_s")
        bm.plain_ms_tok = p.get("plain_ms_tok")

        # 2. MTP speculative decode run (gracefully skips if checkpoint lacks bundled MTP weights).
        mtp_cmd = [str(args.qwen4_bin), "bench", str(m.path)]
        if m.fp8_dense:
            mtp_cmd.append("--fp8-dense")
        mtp_cmd.extend(
            [
                "--mtp",
                "--mtp-steps",
                str(args.bench_mtp_steps),
                "--tokens-file",
                str(prompt_path),
                "--steps",
                str(args.bench_steps),
                "--capacity",
                str(cap),
            ]
        )
        mtp_log = logs_dir / f"bench__{m.label}__mtp_k{args.bench_mtp_steps}.log"
        bm.mtp_log_file = str(mtp_log)
        print(f"[bench MTP K={args.bench_mtp_steps}] {m.label}", flush=True)
        rc_mtp, out_mtp, _ = run_qwen4_cmd(mtp_cmd, mtp_log, dry_run=args.dry_run)
        if rc_mtp == 0:
            pm = parse_qwen4_output(out_mtp)
            bm.mtp_available = True
            bm.mtp_k = pm.get("mtp_k", args.bench_mtp_steps)
            bm.mtp_tok_s = pm.get("mtp_tok_s")
            bm.mtp_ms_tok = pm.get("mtp_ms_tok")
            bm.mtp_accept_pct = pm.get("mtp_accept_pct")
            bm.mtp_tok_per_round = pm.get("mtp_tok_per_round")
            bm.mtp_vram_pool_gib = pm.get("vram_pool_gib")
        elif "does not contain bundled MTP weights" in out_mtp:
            bm.mtp_available = False
            print(f"  [note] {m.label} has no bundled MTP weights; recording N/A.", flush=True)
        else:
            bm.mtp_available = False
            bm.error = f"MTP run exited with code {rc_mtp}"
            print(f"  [warn] MTP run for {m.label} exited with code {rc_mtp} (see {mtp_log}).", flush=True)

        bench_results[m.label] = bm
        if not args.dry_run:
            write_reports(out_dir, metadata, models, corpora_info, eval_results, bench_results)


# ---------------------------------------------------------------------------
# Self-test for offline verification (no GPU required)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    sample_ref = """\
loaded Qwen4-35B-A3B in 6.42s | VRAM free 19.50/95.00 GiB (pool used 71.20 GiB)
allocated model state (cap=4096) | VRAM free 18.10/95.00 GiB (pool used 72.60 GiB)
eval_json={"ppl": 7.842, "nll": 2.0595}
"""
    sample_cand = """\
loaded Qwen4-35B-A3B-NVFP4 in 3.11s | VRAM free 11.24/31.84 GiB (pool used 19.85 GiB)
allocated model state (cap=4096) | VRAM free 9.90/31.84 GiB (pool used 21.19 GiB)
eval: ppl=7.9150, KL(BF16||Q)=0.01420, RevKL(Q||BF16)=0.01510, JSD=0.00365, top1=94.82%, top5=99.41%
"""
    sample_bench_plain = """\
allocated model state (cap=4096) | VRAM free 10.40/31.84 GiB (pool used 20.69 GiB)
prefill 256 tokens in 42.10 ms (6080.8 tok/s) -> first token 198
decode 126 steps in 652.40 ms (193.1 tok/s, 5.18 ms/tok)
"""
    sample_bench_mtp = """\
allocated model state (cap=4096) | VRAM free 9.55/31.84 GiB (pool used 21.54 GiB)
prefill 256 tokens in 43.00 ms (5953.5 tok/s) -> first token 198
MTP decode (K=2): 127 toks in 412.50 ms (307.9 tok/s, 3.25 ms/tok) | rounds=55, accepted=72/110 (65.5%), avg=2.31 tok/round
"""
    p_ref = parse_qwen4_output(sample_ref)
    assert math.isclose(p_ref["ppl"], 7.842, rel_tol=1e-6), p_ref
    assert math.isclose(p_ref["vram_pool_gib"], 72.60, rel_tol=1e-6), p_ref

    p_cand = parse_qwen4_output(sample_cand)
    assert math.isclose(p_cand["ppl"], 7.915, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["kl"], 0.01420, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["rev_kl"], 0.01510, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["jsd"], 0.00365, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["top1_agree_pct"], 94.82, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["top5_hit_pct"], 99.41, rel_tol=1e-6), p_cand
    assert math.isclose(p_cand["vram_pool_gib"], 21.19, rel_tol=1e-6), p_cand

    p_plain = parse_qwen4_output(sample_bench_plain)
    assert math.isclose(p_plain["prefill_tok_s"], 6080.8, rel_tol=1e-6), p_plain
    assert math.isclose(p_plain["plain_tok_s"], 193.1, rel_tol=1e-6), p_plain

    p_mtp = parse_qwen4_output(sample_bench_mtp)
    assert math.isclose(p_mtp["mtp_tok_s"], 307.9, rel_tol=1e-6), p_mtp
    assert math.isclose(p_mtp["mtp_accept_pct"], 65.5, rel_tol=1e-6), p_mtp
    assert math.isclose(p_mtp["mtp_tok_per_round"], 2.31, rel_tol=1e-6), p_mtp

    em = parse_extra_model("custom_w4a16=/models/custom:fp8-dense")
    assert em.label == "custom_w4a16" and em.path == Path("/models/custom") and em.fp8_dense

    print("[self-test] All parser and CLI checks passed!")
    return 0


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Qwen4-35B-A3B quantization quality (PPL/KL/JSD) & throughput suite."
    )
    parser.add_argument(
        "--siphon-bin",
        "--qwen4-bin",
        dest="qwen4_bin",
        type=Path,
        default=Path("target/release/siphon"),
        help="Path to Siphon's compiled `siphon` binary (invoked with `bench`).",
    )
    parser.add_argument(
        "--corpora-dir",
        type=Path,
        default=Path("qwen4_eval_corpora"),
        help="Directory produced by prepare_corpora.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("qwen4_eval_results"),
        help="Directory for summary.json, summary.md, and per-run logs.",
    )
    parser.add_argument("--bf16-dir", type=Path, default=None, help="Path to official Qwen/Qwen4-35B-A3B BF16.")
    parser.add_argument("--fp8-dir", type=Path, default=None, help="Path to official Qwen/Qwen4-35B-A3B-FP8.")
    parser.add_argument("--nvfp4-dir", type=Path, default=None, help="Path to RadixArk/Qwen4-35B-A3B-NVFP4.")
    parser.add_argument(
        "--extra-model",
        action="append",
        default=[],
        metavar="LABEL=PATH[:fp8-dense]",
        help="Add custom quantization variant (repeatable).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated subset of model labels to run.",
    )
    parser.add_argument(
        "--ref-model",
        type=str,
        default="bf16",
        help="Model label used to generate reference F32 log-probs (default: bf16).",
    )
    parser.add_argument(
        "--corpora",
        type=str,
        default=",".join(DEFAULT_CORPORA),
        help="Comma-separated corpora names (default: wikitext2,code,math_reasoning,long_ctx_4k).",
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help="Temporary directory for per-corpus reference .bin files (default: system temp dir).",
    )
    parser.add_argument(
        "--keep-ref-bins",
        action="store_true",
        help="Do not delete temporary reference log-prob .bin files after each corpus.",
    )
    parser.add_argument(
        "--extra-capacity",
        type=int,
        default=256,
        help="Extra KV-cache headroom added above corpus token length (rounded up to 256).",
    )
    parser.add_argument(
        "--extra-eval-arg",
        action="append",
        default=[],
        help="Additional CLI argument forwarded to `qwen4` during eval runs (repeatable).",
    )
    parser.add_argument(
        "--bench-throughput",
        action="store_true",
        help="Also benchmark prefill tok/s, plain decode tok/s, and MTP (K=2) decode tok/s + acceptance.",
    )
    parser.add_argument(
        "--bench-only",
        action="store_true",
        help="Skip perplexity/KL evaluation and run only --bench-throughput.",
    )
    parser.add_argument("--bench-steps", type=int, default=128, help="Decode steps for throughput benchmark.")
    parser.add_argument("--bench-mtp-steps", type=int, default=2, help="MTP draft width K (default: 2).")
    parser.add_argument(
        "--bench-prompt-corpus",
        type=str,
        default="math_reasoning",
        help="Corpus used to slice the throughput benchmark prompt.",
    )
    parser.add_argument(
        "--bench-prompt-tokens",
        type=int,
        default=256,
        help="Number of prompt tokens sliced for throughput benchmark.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (corpus, model) and bench entries already marked status=ok in summary.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without launching `qwen4`.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in parser and CLI unit checks and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    repo_root = Path(__file__).resolve().parents[2]
    out_dir: Path = args.out_dir
    models = build_model_list(args)
    if not models:
        print(
            "No models configured. Supply at least one of --bf16-dir, --fp8-dir, "
            "--nvfp4-dir, or --extra-model (or set QWEN4_BF16_DIR / QWEN4_FP8_DIR / QWEN4_NVFP4_DIR).",
            file=sys.stderr,
        )
        return 2

    if not args.dry_run and not args.qwen4_bin.is_file():
        print(
            f"Siphon binary not found at {args.qwen4_bin}. Build it first with:\n"
            "  pixi run cargo build --release -p siphon-cli --bin siphon",
            file=sys.stderr,
        )
        return 2

    corpora_names = [c.strip() for c in args.corpora.split(",") if c.strip()]
    corpora_info = load_corpora(args.corpora_dir, corpora_names) if (not args.bench_only or args.corpora_dir.is_dir()) else []

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_rev": query_git_rev(repo_root),
        "gpu": query_gpu_info(),
        "qwen4_bin": str(args.qwen4_bin),
        "corpora_dir": str(args.corpora_dir),
        "ref_model": args.ref_model,
        "dry_run": bool(args.dry_run),
    }

    eval_results, bench_results = (
        load_existing_results(out_dir / "summary.json") if args.resume else ({}, {})
    )

    # ------------------------------------------------------------------
    # Phase 1: Per-corpus quality evaluation (BF16 reference -> quants)
    # ------------------------------------------------------------------
    if not args.bench_only:
        ref_models = [m for m in models if m.is_reference]
        cand_models = [m for m in models if not m.is_reference]
        if not ref_models:
            raise RuntimeError(
                f"Reference model {args.ref_model!r} is required to generate reference F32 log-probs."
            )
        ref_model = ref_models[0]

        tmp_root = args.tmp_dir or Path(tempfile.gettempdir()) / "siphon_qwen4_eval_ref"
        tmp_root.mkdir(parents=True, exist_ok=True)
        logs_dir = out_dir / "logs"

        for corpus_name, corpus_path, n_tokens in corpora_info:
            eval_results.setdefault(corpus_name, {})
            cap = compute_capacity(n_tokens, args.extra_capacity)
            ref_bin = tmp_root / f"{corpus_name}.ref_logprobs.f32.bin"

            # Check if every model for this corpus is already cached via --resume.
            if args.resume and all(
                m.label in eval_results[corpus_name] and eval_results[corpus_name][m.label].status == "ok"
                for m in models
            ):
                print(f"[skip/resume] corpus {corpus_name} (all {len(models)} models already ok)", flush=True)
                continue

            est_ref_gb = (n_tokens * 248_320 * 4) / (1024**3)
            print(
                f"\n=== Corpus: {corpus_name} ({n_tokens} tokens, cap={cap}, "
                f"temp ref ~{est_ref_gb:.2f} GiB) ===",
                flush=True,
            )

            try:
                # 1a. Run BF16 reference model to produce exact F32 log-probs.
                ref_cmd = [str(args.qwen4_bin), "bench", str(ref_model.path)]
                if ref_model.fp8_dense:
                    ref_cmd.append("--fp8-dense")
                ref_cmd.extend(
                    [
                        "--tokens-file",
                        str(corpus_path),
                        "--save-ref-logprobs",
                        str(ref_bin),
                        "--capacity",
                        str(cap),
                        *args.extra_eval_arg,
                    ]
                )
                ref_log = logs_dir / f"{corpus_name}__{ref_model.label}.log"
                print(f"[ref] {corpus_name} / {ref_model.label}", flush=True)
                rc, out, elapsed = run_qwen4_cmd(ref_cmd, ref_log, dry_run=args.dry_run)
                parsed_ref = parse_qwen4_output(out)

                ref_em = EvalMetrics(
                    corpus=corpus_name,
                    model=ref_model.label,
                    num_tokens=n_tokens,
                    status="ok" if rc == 0 else "failed",
                    error=None if rc == 0 else f"exit code {rc}",
                    elapsed_s=elapsed,
                    ppl=parsed_ref.get("ppl"),
                    nll=parsed_ref.get("nll"),
                    delta_ppl=0.0 if rc == 0 else None,
                    delta_ppl_pct=0.0 if rc == 0 else None,
                    kl=0.0 if rc == 0 else None,
                    rev_kl=0.0 if rc == 0 else None,
                    jsd=0.0 if rc == 0 else None,
                    top1_agree_pct=100.0 if rc == 0 else None,
                    top5_hit_pct=100.0 if rc == 0 else None,
                    vram_pool_gib=parsed_ref.get("vram_pool_gib"),
                    vram_used_gib=parsed_ref.get("vram_used_gib"),
                    vram_total_gib=parsed_ref.get("vram_total_gib"),
                    prefill_tok_s=parsed_ref.get("prefill_tok_s"),
                    log_file=str(ref_log),
                    command=ref_cmd,
                )
                eval_results[corpus_name][ref_model.label] = ref_em
                if not args.dry_run:
                    write_reports(out_dir, metadata, models, corpora_info, eval_results, bench_results)

                if rc != 0:
                    print(
                        f"  [error] Reference model {ref_model.label} failed on {corpus_name} "
                        f"(see {ref_log}); skipping candidate comparisons for this corpus.",
                        file=sys.stderr,
                    )
                    continue

                ref_ppl = ref_em.ppl

                # 1b. Compare each candidate model against `ref_bin`.
                for m in cand_models:
                    if (
                        args.resume
                        and m.label in eval_results[corpus_name]
                        and eval_results[corpus_name][m.label].status == "ok"
                    ):
                        print(f"[skip/resume] {corpus_name} / {m.label}", flush=True)
                        continue

                    cand_cmd = [str(args.qwen4_bin), "bench", str(m.path)]
                    if m.fp8_dense:
                        cand_cmd.append("--fp8-dense")
                    cand_cmd.extend(
                        [
                            "--tokens-file",
                            str(corpus_path),
                            "--compare-ref-logprobs",
                            str(ref_bin),
                            "--capacity",
                            str(cap),
                            *args.extra_eval_arg,
                        ]
                    )
                    cand_log = logs_dir / f"{corpus_name}__{m.label}.log"
                    print(f"[eval] {corpus_name} / {m.label}", flush=True)
                    rc_c, out_c, elapsed_c = run_qwen4_cmd(cand_cmd, cand_log, dry_run=args.dry_run)
                    pc = parse_qwen4_output(out_c)
                    cand_ppl = pc.get("ppl")
                    delta_ppl = (
                        (cand_ppl - ref_ppl)
                        if (cand_ppl is not None and ref_ppl is not None)
                        else None
                    )
                    delta_ppl_pct = (
                        (100.0 * delta_ppl / ref_ppl)
                        if (delta_ppl is not None and ref_ppl and ref_ppl > 0)
                        else None
                    )

                    cand_em = EvalMetrics(
                        corpus=corpus_name,
                        model=m.label,
                        num_tokens=n_tokens,
                        status="ok" if rc_c == 0 else "failed",
                        error=None if rc_c == 0 else f"exit code {rc_c}",
                        elapsed_s=elapsed_c,
                        ppl=cand_ppl,
                        nll=pc.get("nll"),
                        delta_ppl=delta_ppl,
                        delta_ppl_pct=delta_ppl_pct,
                        kl=pc.get("kl"),
                        rev_kl=pc.get("rev_kl"),
                        jsd=pc.get("jsd"),
                        top1_agree_pct=pc.get("top1_agree_pct"),
                        top5_hit_pct=pc.get("top5_hit_pct"),
                        vram_pool_gib=pc.get("vram_pool_gib"),
                        vram_used_gib=pc.get("vram_used_gib"),
                        vram_total_gib=pc.get("vram_total_gib"),
                        prefill_tok_s=pc.get("prefill_tok_s"),
                        log_file=str(cand_log),
                        command=cand_cmd,
                    )
                    eval_results[corpus_name][m.label] = cand_em
                    if not args.dry_run:
                        write_reports(out_dir, metadata, models, corpora_info, eval_results, bench_results)
            finally:
                # Immediately reclaim 2–4 GiB temporary reference file before starting the next corpus.
                if not args.keep_ref_bins and ref_bin.exists():
                    size_gib = ref_bin.stat().st_size / (1024**3)
                    ref_bin.unlink()
                    print(f"[cleanup] removed {ref_bin} ({size_gib:.2f} GiB freed)", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Optional throughput + MTP benchmark
    # ------------------------------------------------------------------
    if args.bench_throughput or args.bench_only:
        run_throughput_benchmarks(
            args=args,
            models=models,
            corpora_info=corpora_info,
            bench_results=bench_results,
            out_dir=out_dir,
            metadata=metadata,
            eval_results=eval_results,
        )

    if not args.dry_run:
        write_reports(out_dir, metadata, models, corpora_info, eval_results, bench_results)
        print(f"\nWrote reports:\n  - {out_dir / 'summary.json'}\n  - {out_dir / 'summary.md'}")
    else:
        print("\n[dry-run] Completed command plan without executing `qwen4`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
