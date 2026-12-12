"""Deterministic 4-gate verification & scoring oracle (ptxas, PDL, parity, bench+nsys)."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import asdict, dataclass, field
from typing import Any

from .probe import run_shell


@dataclass
class KernelResource:
    name: str
    arch: str
    registers: int = 0
    smem_bytes: int = 0
    stack_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0


@dataclass
class CompileAudit:
    ok: bool
    arch: str
    kernels: list[KernelResource] = field(default_factory=list)
    max_regs: int = 0
    max_smem: int = 0
    max_stack: int = 0
    total_spill_stores: int = 0
    total_spill_loads: int = 0
    zero_spill: bool = True
    error: str = ""


@dataclass
class PdlAudit:
    ok: bool
    checked: int = 0
    failed: int = 0
    failed_kernels: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class BenchMetrics:
    ok: bool
    tok_s: float = 0.0
    tok_s_per_stream: float = 0.0
    ms_per_tok: float = 0.0
    prefill_tok_s: float = 0.0
    vram_used_gib: float = 0.0
    vram_free_gib: float = 0.0
    vram_total_gib: float = 0.0
    pool_used_gib: float = 0.0
    peak_rss_gib: float = 0.0
    achieved_bw_gbs: float = 0.0
    pct_hbm_bw: float = 0.0
    parity_ok: bool | None = None
    nsys_top_kernels: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""


@dataclass
class EvalResult:
    ok: bool
    rejected_gate: str = ""
    reason: str = ""
    compile_audit: CompileAudit | None = None
    cross_compile_audit: CompileAudit | None = None
    pdl_audit: PdlAudit | None = None
    parity_ok: bool | None = None
    bench: BenchMetrics | None = None
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_FUNC_PROP = re.compile(r"Function properties for (\S+)")
_RE_STACK_SPILL = re.compile(
    r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads"
)
_RE_REGS = re.compile(r"Used (\d+) registers")
_RE_SMEM = re.compile(r"(\d+) bytes smem")


def parse_ptxas(output: str, default_arch: str = "sm_120a") -> list[KernelResource]:
    """Parse `nvcc --ptxas-options=-v` stderr into per-kernel resource records."""
    by_name: dict[str, KernelResource] = {}
    order: list[str] = []
    cur: KernelResource | None = None

    def get_rec(name: str, arch: str = default_arch) -> KernelResource:
        if name not in by_name:
            by_name[name] = KernelResource(name=name, arch=arch)
            order.append(name)
        return by_name[name]

    for line in output.splitlines():
        if m := _RE_ENTRY.search(line):
            cur = get_rec(m.group(1), m.group(2))
            cur.arch = m.group(2)
            continue
        if m := _RE_FUNC_PROP.search(line):
            cur = get_rec(m.group(1), default_arch)
            continue
        if cur is None:
            continue
        if m := _RE_STACK_SPILL.search(line):
            cur.stack_bytes = max(cur.stack_bytes, int(m.group(1)))
            cur.spill_stores = max(cur.spill_stores, int(m.group(2)))
            cur.spill_loads = max(cur.spill_loads, int(m.group(3)))
        if m := _RE_REGS.search(line):
            cur.registers = max(cur.registers, int(m.group(1)))
        if m := _RE_SMEM.search(line):
            cur.smem_bytes = max(cur.smem_bytes, int(m.group(1)))
    return [by_name[k] for k in order]


def parse_pdl_audit(output: str, returncode: int) -> PdlAudit:
    checked, failed = 0, 0
    failed_kernels: list[str] = []
    for line in output.splitlines():
        if line.startswith("FAIL "):
            failed_kernels.append(line.split()[1].rstrip(":"))
        if m := re.search(r"(\d+) kernel\(s\) checked,\s*(\d+) kernel\(s\) failed", line):
            checked, failed = int(m.group(1)), int(m.group(2))
    ok = returncode == 0 and failed == 0 and not failed_kernels
    err = "" if ok else (f"PDL audit failed: {', '.join(failed_kernels)}" if failed_kernels else output[-400:])
    return PdlAudit(ok=ok, checked=checked, failed=failed, failed_kernels=failed_kernels, error=err)


def parse_nsys_kernels(output: str, top_n: int = 5) -> list[dict[str, Any]]:
    """Extract top CUDA kernels from `nsys stats --report cuda_gpu_kern_sum` text table."""
    rows: list[dict[str, Any]] = []
    in_table = False
    for line in output.splitlines():
        if "Time (%)" in line and "Total Time" in line and "Name" in line:
            in_table = True
            continue
        if not in_table:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("-"):
            continue
        m = re.match(r"^\s*([\d.]+)\s+([\d,]+)\s+(\d+)\s+([\d,.]+)\s+.*?(\S+)\s*$", line)
        if m:
            rows.append({
                "time_pct": float(m.group(1)),
                "instances": int(m.group(3)),
                "name": m.group(5),
            })
            if len(rows) >= top_n:
                break
    return rows


def parse_bench_output(
    output: str,
    *,
    active_weight_gb: float = 0.0,
    peak_bw_gbs: float = 0.0,
) -> BenchMetrics:
    """Parse `siphon bench` (or standalone microbench `BENCH_JSON=...`) output."""
    m = BenchMetrics(ok=False)

    # Check standalone micro-benchmark JSON line first.
    if jm := re.search(r"BENCH_JSON=(\{[^\n]+\})", output):
        data = json.loads(jm.group(1))
        m.ok = bool(data.get("parity_ok", True))
        m.achieved_bw_gbs = float(data.get("gb_s", 0.0))
        m.ms_per_tok = float(data.get("us", 0.0)) / 1000.0
        m.tok_s = 1e6 / float(data["us"]) if float(data.get("us", 0.0)) > 0 else 0.0
        m.parity_ok = bool(data.get("parity_ok", True))
        if peak_bw_gbs > 0 and m.achieved_bw_gbs > 0:
            m.pct_hbm_bw = round(100.0 * m.achieved_bw_gbs / peak_bw_gbs, 2)
        return m

    # Prefill line
    if pm := re.search(r"(?:batch )?prefill .*?\(([\d.]+) tok/s\)", output):
        m.prefill_tok_s = float(pm.group(1))

    # Decode lines: batch spec, batch decode, DFlash2, MTP, plain decode
    if bm := re.search(
        r"batch (?:spec )?decode .*?\(([\d.]+) tok/s total,\s*([\d.]+) tok/s/stream,\s*([\d.]+) ms/(?:step|round)\)",
        output,
    ):
        m.tok_s = float(bm.group(1))
        m.tok_s_per_stream = float(bm.group(2))
        m.ms_per_tok = 1000.0 / m.tok_s if m.tok_s > 0 else 0.0
    elif dm := re.search(
        r"(?:DFlash2|MTP) decode .*?\(([\d.]+) tok/s,\s*([\d.]+) ms/tok\)",
        output,
    ):
        m.tok_s = float(dm.group(1))
        m.tok_s_per_stream = m.tok_s
        m.ms_per_tok = float(dm.group(2))
    elif dm := re.search(r"decode \d+ steps in [\d.]+ ms \(([\d.]+) tok/s,\s*([\d.]+) ms/tok\)", output):
        m.tok_s = float(dm.group(1))
        m.tok_s_per_stream = m.tok_s
        m.ms_per_tok = float(dm.group(2))

    # VRAM lines — take the LAST occurrence (after KV + batch allocation)
    vram_matches = list(
        re.finditer(
            r"VRAM free ([\d.]+)/([\d.]+) GiB \(pool used ([\d.]+) GiB\)",
            output,
        )
    )
    if vram_matches:
        vm = vram_matches[-1]
        m.vram_free_gib = float(vm.group(1))
        m.vram_total_gib = float(vm.group(2))
        m.pool_used_gib = float(vm.group(3))
        m.vram_used_gib = round(max(0.0, m.vram_total_gib - m.vram_free_gib), 2)

    # Peak RSS from `/usr/bin/time`
    if rm := re.search(r"(?:SIPHON_OPT_RSS_KB=|Maximum resident set size \(kbytes\):\s*)(\d+)", output):
        m.peak_rss_gib = round(int(rm.group(1)) / (1024.0 * 1024.0), 2)

    # Parity markers
    if "PARITY OK" in output or "parity PASS" in output:
        m.parity_ok = True
    elif "mismatch" in output.lower():
        m.parity_ok = False

    if m.tok_s > 0 and active_weight_gb > 0:
        m.achieved_bw_gbs = round(active_weight_gb * m.tok_s, 1)
        if peak_bw_gbs > 0:
            m.pct_hbm_bw = round(100.0 * m.achieved_bw_gbs / peak_bw_gbs, 2)

    m.nsys_top_kernels = parse_nsys_kernels(output)
    m.ok = m.tok_s > 0
    return m


def gate_compile_ptxas(
    cu_path: str,
    *,
    arch: str = "sm_120a",
    defines: dict[str, Any] | None = None,
    include_dir: str = "crates/siphon-cuda/src/ops/include",
    cluster16: bool = True,
    ssh: str | None = None,
    remote_dir: str | None = None,
) -> CompileAudit:
    """Gate 1: Compile `.cu` to cubin with `--ptxas-options=-v`; hard reject on stack/spills."""
    sm89 = 0 if arch == "sm_120a" else 1
    c16 = 0 if sm89 else int(cluster16)
    def_flags = [f"-DSIPHON_SM89={sm89}", f"-DSIPHON_CLUSTER16={c16}"]
    for k, v in (defines or {}).items():
        def_flags.append(f"-D{k}={v}")
    inc_flag = f"-I {shlex.quote(include_dir)}" if include_dir else ""
    cmd = (
        f"tmp=$(mktemp /tmp/siphon_opt_XXXXXX.cubin); "
        f"trap 'rm -f \"$tmp\"' EXIT; "
        f"nvcc -cubin -O3 -std=c++20 -lineinfo -arch={shlex.quote(arch)} "
        f"--ptxas-options=-v {' '.join(shlex.quote(f) for f in def_flags)} "
        f"{inc_flag} -o \"$tmp\" {shlex.quote(cu_path)}"
    )
    res = run_shell(cmd, ssh=ssh, remote_dir=remote_dir, use_pixi=True, timeout=300)
    combined = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        return CompileAudit(ok=False, arch=arch, zero_spill=False, error=combined.strip()[-800:])
    kernels = parse_ptxas(combined, default_arch=arch)
    max_regs = max((k.registers for k in kernels), default=0)
    max_smem = max((k.smem_bytes for k in kernels), default=0)
    max_stack = max((k.stack_bytes for k in kernels), default=0)
    spill_s = sum(k.spill_stores for k in kernels)
    spill_l = sum(k.spill_loads for k in kernels)
    zero_spill = max_stack == 0 and spill_s == 0 and spill_l == 0
    err = "" if zero_spill else f"register spill/stack violation: stack={max_stack}B, spill_stores={spill_s}B, spill_loads={spill_l}B"
    return CompileAudit(
        ok=zero_spill,
        arch=arch,
        kernels=kernels,
        max_regs=max_regs,
        max_smem=max_smem,
        max_stack=max_stack,
        total_spill_stores=spill_s,
        total_spill_loads=spill_l,
        zero_spill=zero_spill,
        error=err,
    )


def gate_pdl_audit(
    target: str,
    *,
    arch: str = "sm_120a",
    cluster16: bool = True,
    ssh: str | None = None,
    remote_dir: str | None = None,
) -> PdlAudit:
    """Gate 2: Static SASS PDL safety audit via `scripts/pdl_audit.py`."""
    c16 = 0 if arch != "sm_120a" else int(cluster16)
    cmd = f"python3 scripts/pdl_audit.py --arch {shlex.quote(arch)} --cluster16 {c16} {shlex.quote(target)}"
    res = run_shell(cmd, ssh=ssh, remote_dir=remote_dir, use_pixi=True, timeout=300)
    return parse_pdl_audit(res.stdout + "\n" + res.stderr, res.returncode)


def gate_parity(
    parity_cmd: str,
    *,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
) -> tuple[bool, str]:
    """Gate 3: Run bit-exact parity or unit correctness command."""
    res = run_shell(parity_cmd, ssh=ssh, remote_dir=remote_dir, lock=lock, use_pixi=True, timeout=600)
    combined = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, combined[-800:]


def gate_bench(
    bench_cmd: str,
    *,
    active_weight_gb: float = 0.0,
    peak_bw_gbs: float = 0.0,
    nsys: bool = False,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
    timeout: int = 600,
) -> BenchMetrics:
    """Gate 4: Run GPU benchmark under `flock` + Peak RSS capture (+ optional nsys)."""
    if nsys:
        inner = (
            f"rep=$(mktemp -u /tmp/siphon_opt_nsys_XXXXXX); "
            f"trap 'rm -f \"$rep\".nsys-rep \"$rep\".sqlite' EXIT; "
            f"nsys profile --stats=true -o \"$rep\" --force-overwrite=true bash -c {shlex.quote(bench_cmd)}"
        )
    else:
        py_rss = (
            "import resource, subprocess, sys; "
            "r = subprocess.run(['bash', '-c', sys.argv[1]]); "
            "print(f'SIPHON_OPT_RSS_KB={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}', file=sys.stderr); "
            "sys.exit(r.returncode)"
        )
        inner = f"python3 -c {shlex.quote(py_rss)} {shlex.quote(bench_cmd)}"
    res = run_shell(inner, ssh=ssh, remote_dir=remote_dir, lock=lock, use_pixi=True, timeout=timeout)
    combined = res.stdout + "\n" + res.stderr
    metrics = parse_bench_output(combined, active_weight_gb=active_weight_gb, peak_bw_gbs=peak_bw_gbs)
    if res.returncode != 0:
        metrics.ok = False
        metrics.error = combined.strip()[-800:]
    return metrics


def evaluate_all(
    *,
    cu_path: str | None = None,
    arch: str = "sm_120a",
    cross_check_arch: str | None = None,
    defines: dict[str, Any] | None = None,
    include_dir: str = "crates/siphon-cuda/src/ops/include",
    cluster16: bool = True,
    pdl_target: str | None = None,
    parity_cmd: str | None = None,
    bench_cmd: str | None = None,
    active_weight_gb: float = 0.0,
    peak_bw_gbs: float = 0.0,
    nsys: bool = False,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
) -> EvalResult:
    """Run all configured Oracle gates sequentially with hard fail-fast rejection."""
    comp = cross = pdl = None
    parity_ok: bool | None = None
    bench: BenchMetrics | None = None

    if cu_path:
        comp = gate_compile_ptxas(
            cu_path, arch=arch, defines=defines, include_dir=include_dir,
            cluster16=cluster16, ssh=ssh, remote_dir=remote_dir,
        )
        if not comp.ok:
            return EvalResult(ok=False, rejected_gate="compile_ptxas", reason=comp.error, compile_audit=comp)
        if cross_check_arch:
            cross = gate_compile_ptxas(
                cu_path, arch=cross_check_arch, defines=defines, include_dir=include_dir,
                cluster16=False, ssh=ssh, remote_dir=remote_dir,
            )
            if not cross.ok:
                return EvalResult(
                    ok=False, rejected_gate=f"compile_ptxas_{cross_check_arch}",
                    reason=cross.error, compile_audit=comp, cross_compile_audit=cross,
                )

    if pdl_target:
        pdl = gate_pdl_audit(pdl_target, arch=arch, cluster16=cluster16, ssh=ssh, remote_dir=remote_dir)
        if not pdl.ok:
            return EvalResult(
                ok=False, rejected_gate="pdl_audit", reason=pdl.error,
                compile_audit=comp, cross_compile_audit=cross, pdl_audit=pdl,
            )

    if parity_cmd:
        parity_ok, perr = gate_parity(parity_cmd, ssh=ssh, remote_dir=remote_dir, lock=lock)
        if not parity_ok:
            return EvalResult(
                ok=False, rejected_gate="parity", reason=perr,
                compile_audit=comp, cross_compile_audit=cross, pdl_audit=pdl, parity_ok=False,
            )

    if bench_cmd:
        bench = gate_bench(
            bench_cmd, active_weight_gb=active_weight_gb, peak_bw_gbs=peak_bw_gbs,
            nsys=nsys, ssh=ssh, remote_dir=remote_dir, lock=lock,
        )
        if not bench.ok:
            return EvalResult(
                ok=False, rejected_gate="bench", reason=bench.error or "benchmark failed",
                compile_audit=comp, cross_compile_audit=cross, pdl_audit=pdl,
                parity_ok=parity_ok, bench=bench,
            )

    score = bench.achieved_bw_gbs if (bench and bench.achieved_bw_gbs > 0) else (bench.tok_s if bench else 1.0)
    return EvalResult(
        ok=True, compile_audit=comp, cross_compile_audit=cross,
        pdl_audit=pdl, parity_ok=parity_ok, bench=bench, score=score,
    )
