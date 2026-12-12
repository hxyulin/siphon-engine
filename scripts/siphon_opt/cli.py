"""CLI entrypoint for `scripts/siphon-opt`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .codegen import EMITTERS, KERNEL_SPECS, emit_kernel
from .jit import deploy_override, dsl_eval, eval_override
from .oracle import evaluate_all
from .probe import TIERS, probe_hardware, resolve_tier
from .tuner import eval_candidate, list_cached_profiles, sweep_kernel, tune_profile


def _parse_kv(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    return out


def _add_remote_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ssh", help="Remote SSH host (uses `ssh -o BatchMode=yes <host> bash -s`)")
    p.add_argument("--remote-dir", help="Working directory on target host")
    p.add_argument("--lock", default="/tmp/gpu.lock", help="flock file to serialize GPU runs")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="siphon-opt", description="Siphon Seismic-style optimizer & kernel generator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Detect local/remote GPU, CPU SIMD, RAM, and VRAM tier")
    p_probe.add_argument("--ssh", help="Remote SSH host")
    p_probe.add_argument("--tier", default="auto", choices=("auto", "32gb", "24gb", "16gb"))
    p_probe.add_argument("--json", action="store_true", help="Emit JSON output")

    p_oracle = sub.add_parser("oracle", help="Run 4-gate verification oracle (ptxas, PDL, parity, bench)")
    p_oracle.add_argument("--cu", help="Target CUDA `.cu` file")
    p_oracle.add_argument("--arch", default="sm_120a")
    p_oracle.add_argument("--cross-arch", help="Optional secondary arch cross-check (e.g. sm_89)")
    p_oracle.add_argument("--define", action="append", help="Macro override KEY=VAL")
    p_oracle.add_argument("--pdl", help="PDL audit target (`.cu` stem or kernel name)")
    p_oracle.add_argument("--parity-cmd", help="Parity verification command")
    p_oracle.add_argument("--bench-cmd", help="Benchmark command")
    p_oracle.add_argument("--active-weight-gb", type=float, default=0.0)
    p_oracle.add_argument("--peak-bw-gbs", type=float, default=1792.0)
    p_oracle.add_argument("--nsys", action="store_true")
    _add_remote_args(p_oracle)

    p_cg = sub.add_parser("codegen", help="Emit parameterized kernel for cuda, metal, cpu, sycl, or vulkan")
    p_cg.add_argument("--spec", default="nvfp4_gemv_decode", choices=tuple(KERNEL_SPECS))
    p_cg.add_argument("--backend", default="cuda", choices=tuple(EMITTERS))
    p_cg.add_argument("--param", action="append", help="Parameter override KEY=VAL")
    p_cg.add_argument("--out", help="Output file path (prints to stdout if omitted)")

    p_sw = sub.add_parser("sweep-kernel", help="Autotune parametric CUDA kernel via Oracle gates")
    p_sw.add_argument("--spec", default="nvfp4_gemv_decode", choices=tuple(KERNEL_SPECS))
    p_sw.add_argument("--strategy", default="coordinate", choices=("coordinate", "grid", "evolve"))
    p_sw.add_argument("--budget", type=int, default=10)
    p_sw.add_argument("--arch", default="sm_120a")
    p_sw.add_argument("--peak-bw-gbs", type=float, default=0.0)
    p_sw.add_argument("--archive", help="Append-only JSONL results archive")
    p_sw.add_argument("--install-jit", action="store_true", help="Deploy winning kernel to JIT override cache")
    p_sw.add_argument("--jit-fn", help="Target kernel symbol name when using --install-jit")
    p_sw.add_argument("--jit-dir", help="Override directory for --install-jit (default ~/.cache/siphon/kernels/<arch>)")
    p_sw.add_argument("--jit-format", default="nvrtc", choices=("nvrtc", "cu", "cubin", "ptx"))
    _add_remote_args(p_sw)

    p_tp = sub.add_parser("tune-profile", help="Tier-1 VRAM-budget autotuner for 32GB/24GB/16GB GPUs")
    p_tp.add_argument("--model", required=True, help="Checkpoint directory path on target host")
    p_tp.add_argument("--tier", default="auto", choices=("auto", "32gb", "24gb", "16gb", "all"))
    p_tp.add_argument("--siphon-bin", default="./target/release/siphon")
    p_tp.add_argument("--steps", type=int, default=32)
    p_tp.add_argument("--capacity", type=int, default=4096)
    p_tp.add_argument("--batch", type=int, default=1)
    p_tp.add_argument("--max-candidates", type=int, default=6)
    p_tp.add_argument("--cache-dir", help="Override profile cache directory")
    p_tp.add_argument("--archive", help="Append-only JSONL results archive")
    p_tp.add_argument("--dry-run", action="store_true", help="Plan and prune without executing GPU runs")
    _add_remote_args(p_tp)

    p_ec = sub.add_parser("eval-candidate", help="Evaluate a candidate `.cu` patch and log to JSONL")
    p_ec.add_argument("--cu", required=True)
    p_ec.add_argument("--define", action="append")
    p_ec.add_argument("--arch", default="sm_120a")
    p_ec.add_argument("--cross-arch")
    p_ec.add_argument("--pdl")
    p_ec.add_argument("--parity-cmd")
    p_ec.add_argument("--bench-cmd")
    p_ec.add_argument("--archive", default="results.jsonl")
    p_ec.add_argument("--nsys", action="store_true")
    _add_remote_args(p_ec)

    p_sc = sub.add_parser("show-cache", help="List cached winning VRAM-tier profiles")
    p_sc.add_argument("--cache-dir")

    p_do = sub.add_parser(
        "deploy-override",
        aliases=["install-jit"],
        help="Deploy a `.cu` (NVRTC), `.ptx`, or `.cubin` per-function override + manifest.json",
    )
    p_do.add_argument("--fn", required=True, help="Target CUDA kernel symbol name (e.g. qwen4_rms_norm_1p)")
    p_do.add_argument("--cu", help="Path to standalone `.cu` source file")
    p_do.add_argument("--spec", choices=tuple(KERNEL_SPECS), help="Alternatively emit a parametric KernelSpec")
    p_do.add_argument("--param", action="append", help="KernelSpec parameter override KEY=VAL")
    p_do.add_argument("--arch", default="sm_120a")
    p_do.add_argument("--format", default="nvrtc", choices=("nvrtc", "cu", "cubin", "ptx"))
    p_do.add_argument("--out-dir", help="Override output dir (default ~/.cache/siphon/kernels/<arch>)")
    p_do.add_argument("--compile-opt", action="append", help="Extra NVRTC/nvcc flag (repeatable)")
    p_do.add_argument("--include", action="append", help="Extra include directory (repeatable)")
    p_do.add_argument("--max-dynamic-smem", type=int, help="Optional dynamic SMEM attribute override (bytes)")
    p_do.add_argument("--pdl", help="Optional `scripts/pdl_audit.py` target to verify before deploying")
    p_do.add_argument("--allow-spills", action="store_true", help="Allow register spills in cubin mode")
    _add_remote_args(p_do)

    p_eo = sub.add_parser(
        "eval-override",
        help="Verify bit-exact parity and tok/s delta of a JIT override dir via `siphon bench --check-parity`",
    )
    p_eo.add_argument("--jit-dir", help="Path to override directory on target host (sets SIPHON_JIT_DIR)")
    p_eo.add_argument("--jit-cache", action="store_true", help="Use SIPHON_JIT_CACHE=1 instead of --jit-dir")
    p_eo.add_argument("--jit-include", help="Optional SIPHON_JIT_INCLUDE value")
    p_eo.add_argument("--model", required=True, help="Model checkpoint directory on target host")
    p_eo.add_argument("--siphon-bin", default="./target/release/siphon")
    p_eo.add_argument("--steps", type=int, default=200)
    p_eo.add_argument("--parity-steps", type=int, default=64)
    p_eo.add_argument("--weights", default="nvfp4")
    p_eo.add_argument("--lm-head", default="nvfp4")
    p_eo.add_argument("--kv", default="fp8")
    p_eo.add_argument("--gdn-state", default="fp8")
    p_eo.add_argument("--parity-gdn-state", default="fp16")
    p_eo.add_argument("--extra-arg", action="append", help="Extra flag passed to `siphon bench` (default: --no-mtp)")
    p_eo.add_argument("--no-parity", action="store_true", help="Skip --check-parity")
    p_eo.add_argument("--no-baseline", action="store_true", help="Skip baseline comparison run")
    _add_remote_args(p_eo)

    p_de = sub.add_parser(
        "dsl-eval",
        help="Emit a Rust DSL preset, audit with nvcc + pdl_audit.py, deploy to SIPHON_JIT_DIR, and eval live",
    )
    p_de.add_argument("preset", help="DSL preset name or path to a KernelProgram JSON file")
    p_de.add_argument("--arch", default="cuda-sm120a", help="Target arch (cuda-sm120a, sm_120a, cuda-sm89, sm_89)")
    p_de.add_argument("--format", default="nvrtc", choices=("nvrtc", "cu", "cubin", "ptx"))
    p_de.add_argument("--fn", help="Override target kernel symbol name (default: emitted entry_symbol)")
    p_de.add_argument("--jit-dir", help="Target SIPHON_JIT_DIR override directory")
    p_de.add_argument("--model", help="Model checkpoint directory on target host for live parity + tok/s eval")
    p_de.add_argument("--siphon-bin", default="./target/release/siphon")
    p_de.add_argument("--steps", type=int, default=200)
    p_de.add_argument("--parity-steps", type=int, default=64)
    p_de.add_argument("--weights", default="nvfp4")
    p_de.add_argument("--lm-head", default="nvfp4")
    p_de.add_argument("--kv", default="fp8")
    p_de.add_argument("--gdn-state", default="fp8")
    p_de.add_argument("--parity-gdn-state", default="fp16")
    p_de.add_argument("--extra-arg", action="append", help="Extra flag passed to `siphon bench` (default: --no-mtp)")
    p_de.add_argument("--compile-opt", action="append", help="Extra NVRTC/nvcc flag (repeatable)")
    p_de.add_argument("--no-parity", action="store_true", help="Skip --check-parity")
    p_de.add_argument("--no-baseline", action="store_true", help="Skip baseline comparison run")
    p_de.add_argument("--no-pdl", action="store_true", help="Skip scripts/pdl_audit.py check")
    p_de.add_argument("--no-cluster16", action="store_true", help="Compile with -DSIPHON_CLUSTER16=0")
    p_de.add_argument("--allow-spills", action="store_true", help="Allow register spills")
    _add_remote_args(p_de)

    args = ap.parse_args(argv)

    if args.cmd == "probe":
        hw = probe_hardware(ssh=args.ssh)
        tier = resolve_tier(hw, args.tier)
        payload = {**hw.to_dict(), "selected_tier": tier.name, "usable_vram_gib": tier.usable_vram_gib,
                   "fingerprint": hw.fingerprint(tier.name)}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Host:        {hw.host} ({hw.os_name}/{hw.arch})")
            print(f"GPU:         {hw.gpu_name} | {hw.compute_cap} | {hw.sm_count} SMs | {hw.vram_gib:.2f} GiB | {hw.peak_bw_gbs:.1f} GB/s")
            print(f"CPU:         {hw.cpu_model} ({hw.cpu_cores} threads, SIMD={hw.cpu_simd})")
            print(f"RAM:         {hw.ram_avail_gib:.1f} / {hw.ram_total_gib:.1f} GiB free")
            print(f"Tier:        {tier.name} (usable budget {tier.usable_vram_gib:.1f} GiB) | key={hw.fingerprint(tier.name)}")
        return 0

    if args.cmd == "oracle":
        res = evaluate_all(
            cu_path=args.cu, arch=args.arch, cross_check_arch=args.cross_arch,
            defines=_parse_kv(args.define), pdl_target=args.pdl, parity_cmd=args.parity_cmd,
            bench_cmd=args.bench_cmd, active_weight_gb=args.active_weight_gb,
            peak_bw_gbs=args.peak_bw_gbs, nsys=args.nsys,
            ssh=args.ssh, remote_dir=args.remote_dir, lock=args.lock or None,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if args.cmd == "codegen":
        emitted = emit_kernel(args.spec, backend=args.backend, overrides=_parse_kv(args.param))
        if args.out:
            Path(args.out).write_text(emitted.source)
            print(json.dumps({"written": args.out, "backend": emitted.backend,
                              "config": emitted.config, "launch_config": emitted.launch_config}, indent=2))
        else:
            sys.stdout.write(emitted.source)
        return 0

    if args.cmd == "sweep-kernel":
        peak_bw = args.peak_bw_gbs
        if peak_bw <= 0:
            hw = probe_hardware(ssh=args.ssh)
            peak_bw = hw.peak_bw_gbs or 1792.0
        res = sweep_kernel(
            spec_name=args.spec, strategy=args.strategy, budget=args.budget,
            arch=args.arch, peak_bw_gbs=peak_bw, ssh=args.ssh, remote_dir=args.remote_dir,
            lock=args.lock or None, archive=Path(args.archive) if args.archive else None,
            install_jit=args.install_jit, jit_fn=args.jit_fn, jit_dir=args.jit_dir,
            jit_mode=args.jit_format,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["winner"].get("ok") else 1

    if args.cmd == "tune-profile":
        hw = probe_hardware(ssh=args.ssh)
        tier_list = list(TIERS) if args.tier == "all" else [args.tier]
        results = [
            tune_profile(
                model_path=args.model, hw=hw, tier_name=t, siphon_bin=args.siphon_bin,
                steps=args.steps, capacity=args.capacity, batch=args.batch,
                max_candidates=args.max_candidates, ssh=args.ssh, remote_dir=args.remote_dir,
                lock=args.lock or None, cache_dir=Path(args.cache_dir) if args.cache_dir else None,
                archive=Path(args.archive) if args.archive else None, dry_run=args.dry_run,
            )
            for t in tier_list
        ]
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        return 0 if all(r.get("winner") or args.dry_run for r in results) else 1

    if args.cmd == "eval-candidate":
        rec = eval_candidate(
            cu_path=args.cu, defines=_parse_kv(args.define), arch=args.arch,
            cross_check_arch=args.cross_arch, pdl_target=args.pdl, parity_cmd=args.parity_cmd,
            bench_cmd=args.bench_cmd, nsys=args.nsys, ssh=args.ssh, remote_dir=args.remote_dir,
            lock=args.lock or None, archive=Path(args.archive) if args.archive else None,
        )
        print(json.dumps(rec, indent=2))
        return 0 if rec["result"]["ok"] else 1

    if args.cmd == "show-cache":
        items = list_cached_profiles(Path(args.cache_dir) if args.cache_dir else None)
        print(json.dumps(items, indent=2))
        return 0

    if args.cmd in ("deploy-override", "install-jit"):
        res = deploy_override(
            fn_name=args.fn,
            cu_path=args.cu,
            spec_name=args.spec,
            spec_params=_parse_kv(args.param) if args.param else None,
            arch=args.arch,
            mode=args.format,
            out_dir=args.out_dir,
            compile_opts=args.compile_opt,
            include_paths=args.include,
            max_dynamic_smem=args.max_dynamic_smem,
            pdl_target=args.pdl,
            allow_spills=args.allow_spills,
            ssh=args.ssh,
            remote_dir=args.remote_dir,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "eval-override":
        res = eval_override(
            model_path=args.model,
            jit_dir=args.jit_dir,
            use_jit_cache=args.jit_cache,
            siphon_bin=args.siphon_bin,
            steps=args.steps,
            parity_steps=args.parity_steps,
            weights=args.weights,
            lm_head=args.lm_head,
            kv=args.kv,
            gdn_state=args.gdn_state,
            parity_gdn_state=args.parity_gdn_state,
            check_parity=not args.no_parity,
            run_baseline=not args.no_baseline,
            extra_args=args.extra_arg,
            jit_include=args.jit_include,
            ssh=args.ssh,
            remote_dir=args.remote_dir,
            lock=args.lock or None,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "dsl-eval":
        res = dsl_eval(
            preset=args.preset,
            arch=args.arch,
            mode=args.format,
            fn_name=args.fn,
            jit_dir=args.jit_dir,
            model_path=args.model,
            siphon_bin=args.siphon_bin,
            steps=args.steps,
            parity_steps=args.parity_steps,
            weights=args.weights,
            lm_head=args.lm_head,
            kv=args.kv,
            gdn_state=args.gdn_state,
            parity_gdn_state=args.parity_gdn_state,
            check_parity=not args.no_parity,
            run_baseline=not args.no_baseline,
            extra_args=args.extra_arg,
            cluster16=not args.no_cluster16,
            run_pdl_audit=not args.no_pdl,
            allow_spills=args.allow_spills,
            compile_opts=args.compile_opt,
            ssh=args.ssh,
            remote_dir=args.remote_dir,
            lock=args.lock or None,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    return 2
