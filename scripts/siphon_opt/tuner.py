"""Two-tier automated optimizer: VRAM-tier profile autotuner + kernel sweep/evolution loop."""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .codegen import KERNEL_SPECS, emit_kernel
from .jit import deploy_override
from .oracle import evaluate_all, gate_bench, gate_compile_ptxas
from .probe import HardwareProfile, TIERS, TierBudget, resolve_tier, run_shell


@dataclass(frozen=True)
class ProfileCandidate:
    weights: str  # "nvfp4" | "nvfp4-all" | "fp8" | "bf16"
    lm_head: str  # "nvfp4" | "fp8" | "bf16"
    kv: str  # "fp8" | "fp8-host" | "nvfp4-host" | "bf16"
    gdn_state: str  # "fp16" | "fp8" | "bf16"
    indexer: str  # "bf16" | "fp8"
    offload_experts: int = 0
    offload_experts_mode: str = "gpu-uva"  # "gpu-uva" | "cpu-simd" | "cpu-avx512"
    ple: str = "auto"  # "auto" | "pinned" | "mmap"
    mtp: bool = False
    batch: int = 1
    capacity: int = 4096

    def label(self) -> str:
        off = f"off{self.offload_experts}-{self.offload_experts_mode}" if self.offload_experts else "gpu"
        spec = "+mtp" if self.mtp else ""
        return f"w={self.weights},lh={self.lm_head},kv={self.kv},gdn={self.gdn_state},idx={self.indexer},{off},ple={self.ple},b={self.batch}{spec}"

    def bench_cmd(self, siphon_bin: str, model_path: str, steps: int = 32) -> str:
        parts = [
            shlex.quote(siphon_bin), "bench", shlex.quote(model_path),
            "--weights", self.weights, "--lm-head", self.lm_head,
            "--kv", self.kv, "--gdn-state", self.gdn_state,
            "--indexer", self.indexer, "--ple", self.ple,
            "--capacity", str(self.capacity), "--steps", str(steps),
            "--batch", str(self.batch),
        ]
        if self.offload_experts > 0:
            parts += ["--offload-experts", str(self.offload_experts),
                      "--offload-experts-mode", self.offload_experts_mode]
        parts.append("--mtp" if self.mtp else "--no-mtp")
        return " ".join(parts)

    def serve_cmd(self, model_path: str, max_ctx: int) -> str:
        parts = [
            "siphon", "serve", shlex.quote(model_path),
            "--weights", self.weights, "--lm-head", self.lm_head,
            "--kv", self.kv, "--gdn-state", self.gdn_state,
            "--indexer", self.indexer, "--ple", self.ple,
            "--context", str(max_ctx), "--streams", str(self.batch),
        ]
        if self.offload_experts > 0:
            parts += ["--offload-experts", str(self.offload_experts),
                      "--offload-experts-mode", self.offload_experts_mode]
        return " ".join(parts)


def estimate_vram_and_ctx(
    cand: ProfileCandidate,
    tier: TierBudget,
    *,
    num_layers: int = 40,
    routed_gib_total: float = 16.88,
) -> tuple[float, int]:
    """Analytical VRAM & max-context estimator for Qwen4-35B-A3B NVFP4 checkpoints."""
    off = min(cand.offload_experts, num_layers)
    routed_gpu = routed_gib_total * (num_layers - off) / max(num_layers, 1)
    dense_gib = {"bf16": 3.8, "fp8": 1.9, "nvfp4": 1.2, "nvfp4-all": 1.0}.get(cand.weights, 1.9)
    lm_gib = {"bf16": 1.0, "fp8": 0.5, "nvfp4": 0.3}.get(cand.lm_head, 0.5)
    ctx_scratch = 1.75 if cand.mtp else 1.25
    gdn_per_stream = 0.016 if cand.gdn_state == "fp8" else 0.030
    fixed_vram = routed_gpu + dense_gib + lm_gib + ctx_scratch + cand.batch * gdn_per_stream

    # Per-position VRAM across 10 full-attention layers (KiB/pos/stream).
    idx_kib = 0.322 if cand.indexer == "fp8" else 0.625  # 330 B vs 640 B across 10 layers
    if cand.kv in ("fp8-host", "nvfp4-host"):
        kv_kib_per_pos = idx_kib
    elif cand.kv == "fp8":
        kv_kib_per_pos = 10.6 + idx_kib
    else:
        kv_kib_per_pos = 20.6 + idx_kib

    kv_gib_at_cap = (cand.batch * cand.capacity * kv_kib_per_pos) / (1024.0 * 1024.0)
    est_vram = round(fixed_vram + kv_gib_at_cap, 2)
    headroom_kib = max(0.0, (tier.usable_vram_gib - fixed_vram)) * 1024.0 * 1024.0
    max_ctx = int(headroom_kib / max(cand.batch * kv_kib_per_pos, 1e-6))
    max_ctx = max(0, min(max_ctx, 1_048_576))
    return est_vram, (max_ctx // 1024) * 1024


def active_weight_gb_for(cand: ProfileCandidate) -> float:
    base = {"bf16": 2.8, "fp8": 2.15, "nvfp4": 1.85, "nvfp4-all": 1.75}.get(cand.weights, 2.0)
    return base - (0.15 if cand.lm_head == "nvfp4" else 0.0)


def generate_tier_candidates(
    tier: TierBudget,
    hw: HardwareProfile,
    *,
    capacity: int = 4096,
    batch: int = 1,
) -> list[ProfileCandidate]:
    """Generate pruned, hardware-aware candidate configurations for a VRAM tier."""
    has_cpu_simd = hw.cpu_simd in ("avx512bf16", "avx512", "avx2")
    raw: list[ProfileCandidate] = []
    if tier.name == "32gb":
        raw = [
            ProfileCandidate("nvfp4", "nvfp4", "fp8", "fp16", "bf16", 0, "gpu-uva", "auto", False, batch, capacity),
            ProfileCandidate("nvfp4-all", "nvfp4", "fp8", "fp16", "fp8", 0, "gpu-uva", "auto", False, batch, capacity),
            ProfileCandidate("fp8", "fp8", "fp8", "fp16", "bf16", 0, "gpu-uva", "auto", False, batch, capacity),
            ProfileCandidate("nvfp4", "nvfp4", "nvfp4-host", "fp8", "fp8", 0, "gpu-uva", "auto", False, batch, capacity),
            ProfileCandidate("nvfp4", "nvfp4", "fp8", "fp16", "bf16", 0, "gpu-uva", "auto", True, batch, capacity),
        ]
    elif tier.name == "24gb":
        raw = [
            ProfileCandidate("nvfp4-all", "nvfp4", "nvfp4-host", "fp8", "fp8", 0, "gpu-uva", "mmap", False, batch, capacity),
            ProfileCandidate("nvfp4", "nvfp4", "nvfp4-host", "fp8", "fp8", 0, "gpu-uva", "mmap", False, batch, capacity),
            ProfileCandidate("nvfp4-all", "nvfp4", "fp8", "fp8", "fp8", 2, "gpu-uva", "mmap", False, batch, capacity),
            ProfileCandidate("nvfp4-all", "nvfp4", "nvfp4-host", "fp8", "fp8", 4, "gpu-uva", "mmap", False, batch, capacity),
        ]
        if has_cpu_simd:
            raw.append(ProfileCandidate("nvfp4-all", "nvfp4", "nvfp4-host", "fp8", "fp8", 4, "cpu-simd", "mmap", False, batch, capacity))
    else:  # 16gb
        off_layers = (10, 12, 14)
        modes = ("cpu-simd", "gpu-uva") if has_cpu_simd else ("gpu-uva",)
        for off in off_layers:
            for mode in modes:
                raw.append(ProfileCandidate("nvfp4", "nvfp4", "nvfp4-host", "fp8", "fp8", off, mode, "mmap", False, batch, capacity))
        raw.append(ProfileCandidate("nvfp4-all", "nvfp4", "nvfp4-host", "fp8", "fp8", 12, "cpu-simd" if has_cpu_simd else "gpu-uva", "mmap", False, batch, capacity))

    feasible: list[ProfileCandidate] = []
    for c in raw:
        est_vram, _ = estimate_vram_and_ctx(c, tier)
        if est_vram <= tier.usable_vram_gib:
            feasible.append(c)
    return feasible


def pareto_frontier(
    records: list[dict[str, Any]],
    *,
    maximize: tuple[str, ...] = ("tok_s",),
    minimize: tuple[str, ...] = ("vram_used_gib",),
) -> list[dict[str, Any]]:
    """Mark `pareto_optimal` on records and return the non-dominated frontier."""
    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ge_all = (
            all(float(a.get(k, 0.0)) >= float(b.get(k, 0.0)) for k in maximize)
            and all(float(a.get(k, 0.0)) <= float(b.get(k, 0.0)) for k in minimize)
        )
        gt_one = (
            any(float(a.get(k, 0.0)) > float(b.get(k, 0.0)) for k in maximize)
            or any(float(a.get(k, 0.0)) < float(b.get(k, 0.0)) for k in minimize)
        )
        return ge_all and gt_one

    frontier: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        dom = any(i != j and dominates(other, rec) for j, other in enumerate(records))
        rec["pareto_optimal"] = not dom
        rec["pareto_rank"] = 0 if not dom else 1
        if not dom:
            frontier.append(rec)
    return frontier


def default_cache_dir() -> Path:
    return Path(os.environ.get("SIPHON_OPT_CACHE_DIR", Path.home() / ".cache" / "siphon" / "tune"))


def sanitize_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip()).strip("_") or "model"


def cache_path(hw_key: str, model_path: str, tier: str, cache_dir: Path | None = None) -> Path:
    model_name = sanitize_key(Path(model_path).name)
    root = cache_dir or default_cache_dir()
    return root / f"{sanitize_key(hw_key)}_{model_name}_{tier}.json"


def save_profile(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def load_profile(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def list_cached_profiles(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    root = cache_dir or default_cache_dir()
    if not root.is_dir():
        return []
    items = []
    for p in sorted(root.glob("*.json")):
        try:
            data = json.loads(p.read_text())
            data["_path"] = str(p)
            items.append(data)
        except Exception:
            continue
    return items


def append_result(archive: Path, record: dict[str, Any]) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("a") as f:
        f.write(json.dumps(record) + "\n")


def tune_profile(
    *,
    model_path: str,
    hw: HardwareProfile,
    tier_name: str = "auto",
    siphon_bin: str = "./target/release/siphon",
    steps: int = 32,
    capacity: int = 4096,
    batch: int = 1,
    max_candidates: int = 6,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
    cache_dir: Path | None = None,
    archive: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Tier-1 autotuner: prune by VRAM tier, benchmark feasible configs, compute Pareto & cache winner."""
    tier = resolve_tier(hw, tier_name)
    hw_key = hw.fingerprint(tier.name)
    candidates = generate_tier_candidates(tier, hw, capacity=capacity, batch=batch)[:max_candidates]
    trials: list[dict[str, Any]] = []

    for cand in candidates:
        est_vram, est_max_ctx = estimate_vram_and_ctx(cand, tier)
        bcmd = cand.bench_cmd(siphon_bin, model_path, steps=steps)
        rec: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tier": tier.name,
            "hw_key": hw_key,
            "label": cand.label(),
            "config": asdict(cand),
            "est_vram_gib": est_vram,
            "max_ctx": est_max_ctx,
            "bench_cmd": bcmd,
            "serve_cmd": cand.serve_cmd(model_path, max(est_max_ctx, capacity)),
        }
        if dry_run:
            rec.update({"ok": True, "tok_s": 0.0, "vram_used_gib": est_vram, "dry_run": True})
            trials.append(rec)
            continue

        metrics = gate_bench(
            bcmd,
            active_weight_gb=active_weight_gb_for(cand),
            peak_bw_gbs=hw.peak_bw_gbs,
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
        )
        vram_ok = metrics.vram_used_gib == 0.0 or metrics.vram_used_gib <= tier.usable_vram_gib
        # Recompute max_ctx from measured VRAM if available.
        if metrics.vram_used_gib > 0:
            headroom_gib = max(0.0, tier.usable_vram_gib - metrics.vram_used_gib)
            idx_kib = 0.322 if cand.indexer == "fp8" else 0.625
            kv_kib = idx_kib if cand.kv in ("fp8-host", "nvfp4-host") else (10.6 + idx_kib if cand.kv == "fp8" else 20.6 + idx_kib)
            extra_ctx = int((headroom_gib * 1024.0 * 1024.0) / max(cand.batch * kv_kib, 1e-6))
            rec["max_ctx"] = min(1_048_576, ((capacity + extra_ctx) // 1024) * 1024)
            rec["serve_cmd"] = cand.serve_cmd(model_path, max(rec["max_ctx"], capacity))

        rec.update({
            "ok": metrics.ok and vram_ok,
            "tok_s": round(metrics.tok_s, 2),
            "ms_per_tok": round(metrics.ms_per_tok, 3),
            "prefill_tok_s": round(metrics.prefill_tok_s, 2),
            "vram_used_gib": metrics.vram_used_gib,
            "vram_free_gib": metrics.vram_free_gib,
            "peak_rss_gib": metrics.peak_rss_gib,
            "achieved_bw_gbs": metrics.achieved_bw_gbs,
            "pct_hbm_bw": metrics.pct_hbm_bw,
            "rejected_reason": "" if (metrics.ok and vram_ok) else (
                f"exceeded {tier.name} VRAM budget ({metrics.vram_used_gib:.2f} > {tier.usable_vram_gib:.2f} GiB)"
                if metrics.ok and not vram_ok else metrics.error
            ),
        })
        trials.append(rec)
        if archive:
            append_result(archive, rec)

    passing = [t for t in trials if t.get("ok")]
    frontier = pareto_frontier(passing, maximize=("tok_s", "max_ctx"), minimize=("vram_used_gib",)) if passing else []
    winner = max(passing, key=lambda r: (r["tok_s"], -r["vram_used_gib"])) if passing else None

    result = {
        "hw_key": hw_key,
        "tier": tier.name,
        "usable_vram_gib": tier.usable_vram_gib,
        "model": model_path,
        "hardware": hw.to_dict(),
        "winner": winner,
        "pareto_frontier": frontier,
        "trials": trials,
    }
    if winner and not dry_run:
        cpath = cache_path(hw_key, model_path, tier.name, cache_dir=cache_dir)
        save_profile(cpath, result)
        result["cache_path"] = str(cpath)
    return result


def sweep_kernel(
    *,
    spec_name: str = "nvfp4_gemv_decode",
    strategy: str = "coordinate",
    budget: int = 12,
    arch: str = "sm_120a",
    peak_bw_gbs: float = 1792.0,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
    archive: Path | None = None,
    seed: int = 42,
    install_jit: bool = False,
    jit_fn: str | None = None,
    jit_dir: str | Path | None = None,
    jit_mode: str = "nvrtc",
) -> dict[str, Any]:
    """Tier-2 kernel optimizer: emit -> Gate 1 (0-spill) -> Gate 3 (parity) -> Gate 4 (GPU BW)."""
    spec = KERNEL_SPECS[spec_name]
    rng = random.Random(seed)
    seen: set[tuple[tuple[str, Any], ...]] = set()
    trials: list[dict[str, Any]] = []

    def key_of(cfg: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted(cfg.items()))

    def eval_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
        seen.add(key_of(cfg))
        emitted = emit_kernel(spec_name, backend="cuda", overrides=cfg)
        # Write temp .cu on target host, run Gate 1 cubin+ptxas, then compile+run standalone bench.
        remote_cu = f"/tmp/siphon_opt_{spec_name}_{len(trials)}.cu"
        run_shell(f"cat > {shlex.quote(remote_cu)} <<'SIPHON_OPT_EOF'\n{emitted.source}\nSIPHON_OPT_EOF",
                  ssh=ssh, remote_dir=remote_dir, timeout=30, check=True)
        comp = gate_compile_ptxas(remote_cu, arch=arch, include_dir="", ssh=ssh, remote_dir=remote_dir)
        rec: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trial": len(trials),
            "spec": spec_name,
            "arch": arch,
            "config": cfg,
            "max_regs": comp.max_regs,
            "max_smem": comp.max_smem,
            "max_stack": comp.max_stack,
            "spill_stores": comp.total_spill_stores,
            "spill_loads": comp.total_spill_loads,
            "zero_spill": comp.zero_spill,
        }
        if not comp.ok:
            rec.update({"ok": False, "rejected_gate": "compile_ptxas", "reason": comp.error, "gb_s": 0.0})
        else:
            bench_cmd = (
                f"bin=$(mktemp /tmp/siphon_opt_bin_XXXXXX); "
                f"trap 'rm -f \"$bin\" {shlex.quote(remote_cu)}' EXIT; "
                f"nvcc -O3 -std=c++20 -arch={shlex.quote(arch)} -DSIPHON_OPT_STANDALONE=1 "
                f"{shlex.quote(remote_cu)} -o \"$bin\" && \"$bin\""
            )
            bm = gate_bench(bench_cmd, peak_bw_gbs=peak_bw_gbs, ssh=ssh, remote_dir=remote_dir, lock=lock)
            rec.update({
                "ok": bm.ok and (bm.parity_ok is not False),
                "parity_ok": bm.parity_ok,
                "us": round(bm.ms_per_tok * 1000.0, 2),
                "gb_s": round(bm.achieved_bw_gbs, 2),
                "pct_hbm_bw": bm.pct_hbm_bw,
                "rejected_gate": "" if bm.ok else "bench_or_parity",
                "reason": bm.error,
            })
        if not comp.ok:
            run_shell(f"rm -f {shlex.quote(remote_cu)}", ssh=ssh, timeout=15)
        trials.append(rec)
        if archive:
            append_result(archive, rec)
        return rec

    best = eval_cfg(spec.default_config())
    baseline_gbs = float(best.get("gb_s", 0.0))

    if strategy == "grid":
        keys = [ax.name for ax in spec.axes]
        for vals in itertools.product(*(ax.values for ax in spec.axes)):
            if len(trials) >= budget:
                break
            cfg = dict(zip(keys, vals))
            if key_of(cfg) not in seen:
                r = eval_cfg(cfg)
                if r.get("ok") and r.get("gb_s", 0.0) > best.get("gb_s", 0.0):
                    best = r
    elif strategy == "evolve":
        pop = [best]
        while len(trials) < budget:
            parent = rng.choice(sorted(pop, key=lambda x: x.get("gb_s", 0.0), reverse=True)[:3])
            cand = dict(parent["config"])
            ax = rng.choice(spec.axes)
            cand[ax.name] = rng.choice(ax.values)
            if key_of(cand) in seen:
                continue
            r = eval_cfg(cand)
            if r.get("ok"):
                pop.append(r)
                if r.get("gb_s", 0.0) > best.get("gb_s", 0.0):
                    best = r
    else:  # coordinate descent
        for ax in spec.axes:
            if len(trials) >= budget:
                break
            cur_best_val = best["config"][ax.name]
            for val in ax.values:
                if len(trials) >= budget:
                    break
                if val == cur_best_val:
                    continue
                cand = {**best["config"], ax.name: val}
                if key_of(cand) in seen:
                    continue
                r = eval_cfg(cand)
                if r.get("ok") and r.get("gb_s", 0.0) > best.get("gb_s", 0.0):
                    best = r
                    cur_best_val = val

    passing = [t for t in trials if t.get("ok")]
    frontier = pareto_frontier(passing, maximize=("gb_s",), minimize=("max_regs",)) if passing else []
    speedup = round(best.get("gb_s", 0.0) / baseline_gbs, 3) if baseline_gbs > 0 else 0.0
    deployed: dict[str, Any] | None = None
    if install_jit and best.get("ok"):
        target_fn = jit_fn or f"siphon_opt_{spec_name}"
        deployed = deploy_override(
            fn_name=target_fn,
            spec_name=spec_name,
            spec_params=best.get("config"),
            arch=arch,
            mode=jit_mode,
            out_dir=jit_dir,
            ssh=ssh,
            remote_dir=remote_dir,
        )
    return {
        "spec": spec_name,
        "strategy": strategy,
        "arch": arch,
        "trials_run": len(trials),
        "baseline_gb_s": baseline_gbs,
        "winner": best,
        "speedup_vs_baseline": speedup,
        "pareto_frontier": frontier,
        "trials": trials,
        "jit_deploy": deployed,
    }


def eval_candidate(
    *,
    cu_path: str,
    defines: dict[str, Any] | None = None,
    arch: str = "sm_120a",
    cross_check_arch: str | None = None,
    pdl_target: str | None = None,
    parity_cmd: str | None = None,
    bench_cmd: str | None = None,
    active_weight_gb: float = 0.0,
    peak_bw_gbs: float = 0.0,
    nsys: bool = False,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
    archive: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate kernel/patch through all 4 Oracle gates and log to JSONL archive."""
    res = evaluate_all(
        cu_path=cu_path, arch=arch, cross_check_arch=cross_check_arch, defines=defines,
        pdl_target=pdl_target, parity_cmd=parity_cmd, bench_cmd=bench_cmd,
        active_weight_gb=active_weight_gb, peak_bw_gbs=peak_bw_gbs, nsys=nsys,
        ssh=ssh, remote_dir=remote_dir, lock=lock,
    )
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cu_path": cu_path,
        "arch": arch,
        "defines": defines or {},
        "result": res.to_dict(),
    }
    if archive:
        append_result(archive, record)
    return record
