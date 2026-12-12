"""Hardware & VRAM-tier profiler (Seismic `mrig`-style fingerprint & remote runner)."""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TierBudget:
    name: str
    nominal_vram_gib: float
    usable_vram_gib: float
    min_ram_gib: float


TIERS: dict[str, TierBudget] = {
    "32gb": TierBudget("32gb", 32.0, 31.0, 32.0),
    "24gb": TierBudget("24gb", 24.0, 23.0, 32.0),
    "16gb": TierBudget("16gb", 16.0, 15.2, 16.0),
}

# Fallback peak theoretical HBM/GDDR bandwidth (GB/s) when driver clock query is unavailable.
GPU_BW_TABLE: tuple[tuple[str, float], ...] = (
    ("RTX PRO 6000", 1792.0),
    ("RTX 5090", 1792.0),
    ("RTX 5080", 960.0),
    ("RTX 5070 Ti", 896.0),
    ("RTX 5070", 672.0),
    ("RTX 4090", 1008.0),
    ("RTX 4080", 716.8),
    ("RTX 4070 Ti SUPER", 672.0),
    ("RTX 3090", 936.2),
    ("H200", 4800.0),
    ("H100", 3350.0),
    ("A100", 2039.0),
    ("L40S", 864.0),
)


@dataclass
class HardwareProfile:
    host: str
    os_name: str
    arch: str
    backend: str  # "cuda" | "metal" | "cpu"
    gpu_name: str
    compute_cap: str  # e.g. "sm_120a", "sm_89", "metal", "cpu"
    sm_count: int
    vram_gib: float
    peak_bw_gbs: float
    cpu_model: str
    cpu_cores: int
    cpu_simd: str  # "avx512bf16" | "avx512" | "avx2" | "neon" | "scalar"
    ram_total_gib: float
    ram_avail_gib: float
    cluster16: bool = False

    def fingerprint(self, tier: str | None = None) -> str:
        t = resolve_tier(self, tier or "auto").name
        cc = self.compute_cap.replace("_", "")
        return f"{cc}_{t}_{self.cpu_simd}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["auto_tier"] = resolve_tier(self, "auto").name
        d["fingerprint"] = self.fingerprint()
        return d


def resolve_tier(hw: HardwareProfile, tier: str = "auto") -> TierBudget:
    key = tier.lower()
    if key != "auto":
        if key not in TIERS:
            raise ValueError(f"unknown VRAM tier {tier!r} (expected auto, 32gb, 24gb, 16gb)")
        return TIERS[key]
    if hw.vram_gib >= 28.0:
        return TIERS["32gb"]
    if hw.vram_gib >= 20.0:
        return TIERS["24gb"]
    return TIERS["16gb"]


def compute_cap_to_arch(cc: str) -> str:
    clean = cc.strip()
    if clean == "12.0":
        return "sm_120a"
    if clean == "9.0":
        return "sm_90a"
    if clean == "8.9":
        return "sm_89"
    if "." in clean:
        return "sm_" + clean.replace(".", "")
    return clean or "cpu"


def estimate_peak_bw(gpu_name: str, bus_bits: int = 0, mem_khz: int = 0) -> float:
    # GDDR7/GDDR6X effective rate differs from base clock reported by cuDeviceGetAttribute;
    # prefer known GPU datasheet numbers when matched, else use driver formula (DDR=2x).
    for needle, gbs in GPU_BW_TABLE:
        if needle.lower() in gpu_name.lower():
            return gbs
    if bus_bits > 0 and mem_khz > 0:
        return round((mem_khz * 1e3 * 2.0 * (bus_bits / 8.0)) / 1e9, 1)
    return 0.0


def run_shell(
    cmd: str,
    *,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = None,
    use_pixi: bool = False,
    timeout: int = 600,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command locally or over `ssh -o BatchMode=yes <host> bash -s`."""
    prefix_lines = ["set -uo pipefail"]
    if ssh:
        prefix_lines.append('export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"')
    if remote_dir:
        cd_expr = '"$HOME/' + remote_dir[2:] + '"' if remote_dir.startswith("~/") else shlex.quote(remote_dir)
        prefix_lines.append(f"cd {cd_expr}")
    body = f"pixi run bash -c {shlex.quote(cmd)}" if use_pixi else cmd
    if lock:
        body = f"flock {shlex.quote(lock)} bash -c {shlex.quote(body)}"
    script = "\n".join(prefix_lines + [body]) + "\n"
    argv = ["ssh", "-o", "BatchMode=yes", ssh, "bash -s"] if ssh else ["bash", "-s"]
    return subprocess.run(
        argv,
        input=script,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=check,
    )


_REMOTE_PROBE_PY = r"""
import ctypes, json, os, platform, re, shutil, subprocess

def cmd_out(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""

os_name = platform.system().lower()
arch = platform.machine()
cpu_cores = os.cpu_count() or 1
cpu_model, cpu_simd = arch, "scalar"
ram_total_gib, ram_avail_gib = 0.0, 0.0

if os_name == "linux":
    try:
        txt = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.+)", txt)
        if m: cpu_model = m.group(1).strip()
        fm = re.search(r"flags\s*:\s*(.+)", txt)
        flags = set(fm.group(1).split()) if fm else set()
        if "avx512_bf16" in flags: cpu_simd = "avx512bf16"
        elif "avx512f" in flags: cpu_simd = "avx512"
        elif "avx2" in flags: cpu_simd = "avx2"
        elif "asimd" in flags or "neon" in flags: cpu_simd = "neon"
    except OSError:
        pass
    try:
        mi = open("/proc/meminfo").read()
        mt = re.search(r"MemTotal:\s+(\d+)", mi)
        ma = re.search(r"MemAvailable:\s+(\d+)", mi)
        if mt: ram_total_gib = round(int(mt.group(1)) / (1024.0 * 1024.0), 2)
        if ma: ram_avail_gib = round(int(ma.group(1)) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
elif os_name == "darwin":
    cpu_model = cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]) or arch
    cpu_simd = "neon" if arch == "arm64" else "avx2"
    mem = cmd_out(["sysctl", "-n", "hw.memsize"])
    if mem.isdigit():
        ram_total_gib = round(int(mem) / (1024.0 ** 3), 2)
        ram_avail_gib = round(ram_total_gib * 0.75, 2)

backend, gpu_name, cc_raw, sm_count, vram_gib, bus_bits, mem_khz = (
    "cpu", "none", "cpu", 0, 0.0, 0, 0
)
if shutil.which("nvidia-smi"):
    line = cmd_out([
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total",
        "--format=csv,noheader,nounits",
    ]).splitlines()
    if line:
        parts = [p.strip() for p in line[0].split(",")]
        if len(parts) >= 3:
            backend, gpu_name, cc_raw = "cuda", parts[0], parts[1]
            vram_gib = round(float(parts[2]) / 1024.0, 2)
            try:
                lib = ctypes.CDLL("libcuda.so.1")
                if lib.cuInit(0) == 0:
                    dev, val = ctypes.c_int(0), ctypes.c_int(0)
                    if lib.cuDeviceGet(ctypes.byref(dev), 0) == 0:
                        if lib.cuDeviceGetAttribute(ctypes.byref(val), 16, dev) == 0:
                            sm_count = val.value
                        if lib.cuDeviceGetAttribute(ctypes.byref(val), 37, dev) == 0:
                            bus_bits = val.value
                        if lib.cuDeviceGetAttribute(ctypes.byref(val), 36, dev) == 0:
                            mem_khz = val.value
            except Exception:
                pass
elif os_name == "darwin" and arch == "arm64":
    backend, gpu_name, cc_raw = "metal", cpu_model + " GPU", "metal"
    vram_gib = round(ram_total_gib * 0.75, 2)

print(json.dumps({
    "os_name": os_name, "arch": arch, "backend": backend, "gpu_name": gpu_name,
    "cc_raw": cc_raw, "sm_count": sm_count, "vram_gib": vram_gib,
    "bus_bits": bus_bits, "mem_khz": mem_khz, "cpu_model": cpu_model,
    "cpu_cores": cpu_cores, "cpu_simd": cpu_simd,
    "ram_total_gib": ram_total_gib, "ram_avail_gib": ram_avail_gib,
}))
"""


def probe_hardware(ssh: str | None = None) -> HardwareProfile:
    cmd = f"python3 -c {shlex.quote(_REMOTE_PROBE_PY)}"
    res = run_shell(cmd, ssh=ssh, timeout=30, check=True)
    raw = json.loads(res.stdout.strip().splitlines()[-1])
    cc = compute_cap_to_arch(raw["cc_raw"]) if raw["backend"] == "cuda" else raw["cc_raw"]
    gpu_name = raw["gpu_name"]
    cluster16 = any(tag in gpu_name for tag in ("RTX 5090", "RTX PRO 6000"))
    bw = estimate_peak_bw(gpu_name, raw.get("bus_bits", 0), raw.get("mem_khz", 0))
    return HardwareProfile(
        host=ssh or platform.node() or "local",
        os_name=raw["os_name"],
        arch=raw["arch"],
        backend=raw["backend"],
        gpu_name=gpu_name,
        compute_cap=cc,
        sm_count=int(raw["sm_count"]),
        vram_gib=float(raw["vram_gib"]),
        peak_bw_gbs=bw,
        cpu_model=raw["cpu_model"],
        cpu_cores=int(raw["cpu_cores"]),
        cpu_simd=raw["cpu_simd"],
        ram_total_gib=float(raw["ram_total_gib"]),
        ram_avail_gib=float(raw["ram_avail_gib"]),
        cluster16=cluster16,
    )
