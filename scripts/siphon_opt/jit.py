"""Deploy and evaluate runtime NVRTC / PTX / CUBIN kernel overrides for `siphon-cuda`."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .codegen import emit_kernel
from .oracle import (
    CompileAudit,
    PdlAudit,
    gate_compile_ptxas,
    gate_pdl_audit,
    parse_bench_output,
    parse_pdl_audit,
    parse_ptxas,
)
from .probe import run_shell

MANIFEST_SCHEMA_VERSION = 1

_RE_JIT_LOG = re.compile(
    r"^\[siphon-jit\]\s+overriding\s+(function|module)\s+(\S+)\s+from\s+(\S+)\s+\((nvrtc|ptx|cubin)\)(\s+\[cache hit\])?\s*$"
)


def default_jit_dir(arch: str = "sm_120a") -> Path:
    """Default per-architecture kernel override cache directory."""
    return Path.home() / ".cache" / "siphon" / "kernels" / arch


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_jit_override_logs(output: str) -> list[dict[str, Any]]:
    """Extract `[siphon-jit] overriding ...` records from stderr/stdout."""
    records: list[dict[str, Any]] = []
    for line in output.splitlines():
        if m := _RE_JIT_LOG.match(line.strip()):
            records.append({
                "kind": m.group(1),
                "name": m.group(2),
                "artifact": m.group(3),
                "mode": m.group(4),
                "cache_hit": bool(m.group(5)),
            })
    return records


def load_manifest_dict(raw_json: str | None, arch: str) -> dict[str, Any]:
    if raw_json and raw_json.strip():
        data = json.loads(raw_json)
        data.setdefault("schema_version", MANIFEST_SCHEMA_VERSION)
        data.setdefault("arch", arch)
        data.setdefault("include_paths", [])
        data.setdefault("functions", {})
        data.setdefault("modules", {})
        return data
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "arch": arch,
        "include_paths": [],
        "functions": {},
        "modules": {},
    }


def upsert_function_manifest(
    manifest: dict[str, Any],
    *,
    fn_name: str,
    artifact: str,
    fmt: str,
    arch: str,
    max_dynamic_smem: int | None = None,
    compile_opts: list[str] | None = None,
    include_paths: list[str] | None = None,
    source_sha256: str | None = None,
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Return updated manifest dict with a per-function override entry."""
    updated = dict(manifest)
    updated["schema_version"] = MANIFEST_SCHEMA_VERSION
    updated["arch"] = arch
    updated.setdefault("include_paths", [])
    updated.setdefault("modules", {})
    funcs = dict(updated.get("functions") or {})
    entry: dict[str, Any] = {
        "artifact": artifact,
        "format": fmt,
        "max_dynamic_smem": max_dynamic_smem,
        "compile_opts": list(compile_opts or []),
    }
    if include_paths:
        entry["include_paths"] = list(include_paths)
    if source_sha256:
        entry["source_sha256"] = source_sha256
    if artifact_sha256:
        entry["artifact_sha256"] = artifact_sha256
    funcs[fn_name] = entry
    updated["functions"] = funcs
    return updated


def _normalize_mode(mode: str) -> tuple[str, str]:
    key = mode.strip().lower()
    if key in ("nvrtc", "cu"):
        return "cu", ".cu"
    if key == "cubin":
        return "cubin", ".cubin"
    if key == "ptx":
        return "ptx", ".ptx"
    raise ValueError(f"unsupported override format/mode {mode!r}; expected nvrtc, cu, cubin, or ptx")


def _resolve_source(
    *,
    cu_path: str | Path | None = None,
    source_text: str | None = None,
    spec_name: str | None = None,
    spec_params: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    if source_text is not None:
        return source_text, None
    if cu_path is not None:
        return Path(cu_path).read_text(), None
    if spec_name is not None:
        emitted = emit_kernel(spec_name, backend="cuda", overrides=spec_params)
        return emitted.source, emitted.config
    raise ValueError("one of cu_path, source_text, or spec_name must be provided")


def _write_remote_file(remote_path: str, content: bytes, *, ssh: str | None, remote_dir: str | None) -> None:
    b64 = base64.b64encode(content).decode("ascii")
    py_script = (
        "import base64, os, pathlib, sys; "
        "p = pathlib.Path(os.path.expanduser(sys.argv[1])); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_bytes(base64.b64decode(sys.stdin.read()))"
    )
    cmd = f"python3 -c {shlex.quote(py_script)} {shlex.quote(remote_path)} <<'SIPHON_B64_EOF'\n{b64}\nSIPHON_B64_EOF"
    run_shell(cmd, ssh=ssh, remote_dir=remote_dir, timeout=60, check=True)


def _read_remote_text(remote_path: str, *, ssh: str | None, remote_dir: str | None) -> str | None:
    py_script = (
        "import os, pathlib, sys; "
        "p = pathlib.Path(os.path.expanduser(sys.argv[1])); "
        "sys.stdout.write(p.read_text()) if p.is_file() else None"
    )
    res = run_shell(
        f"python3 -c {shlex.quote(py_script)} {shlex.quote(remote_path)}",
        ssh=ssh,
        remote_dir=remote_dir,
        timeout=30,
    )
    return res.stdout if res.returncode == 0 and res.stdout.strip() else None


def deploy_override(
    *,
    fn_name: str,
    cu_path: str | Path | None = None,
    source_text: str | None = None,
    spec_name: str | None = None,
    spec_params: dict[str, Any] | None = None,
    arch: str = "sm_120a",
    mode: str = "nvrtc",
    out_dir: str | Path | None = None,
    compile_opts: list[str] | None = None,
    include_paths: list[str] | None = None,
    max_dynamic_smem: int | None = None,
    cluster16: bool = True,
    pdl_target: str | None = None,
    allow_spills: bool = False,
    ssh: str | None = None,
    remote_dir: str | None = None,
) -> dict[str, Any]:
    """Deploy a per-function `.cu` (NVRTC), `.ptx`, or `.cubin` override + `manifest.json`."""
    fmt, ext = _normalize_mode(mode)
    src, emitted_cfg = _resolve_source(
        cu_path=cu_path,
        source_text=source_text,
        spec_name=spec_name,
        spec_params=spec_params,
    )
    src_bytes = src.encode("utf-8")
    source_sha = sha256_bytes(src_bytes)
    artifact_name = f"{fn_name}{ext}"

    if out_dir is None:
        target_dir = f"~/.cache/siphon/kernels/{arch}" if ssh else str(default_jit_dir(arch))
    else:
        target_dir = str(out_dir)

    compile_audit: CompileAudit | None = None
    pdl_audit: PdlAudit | None = None
    artifact_sha: str | None = None

    if fmt == "cu":
        if ssh:
            _write_remote_file(f"{target_dir}/{artifact_name}", src_bytes, ssh=ssh, remote_dir=remote_dir)
            existing = _read_remote_text(f"{target_dir}/manifest.json", ssh=ssh, remote_dir=remote_dir)
        else:
            out_path = Path(target_dir).expanduser()
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / artifact_name).write_bytes(src_bytes)
            mpath = out_path / "manifest.json"
            existing = mpath.read_text() if mpath.is_file() else None
        artifact_sha = source_sha
    else:
        # Compile `.cu` via nvcc to `.cubin` or `.ptx` on target host, enforcing 0 spills for cubin.
        sm89 = 0 if arch == "sm_120a" else 1
        c16 = 0 if sm89 else int(cluster16)
        inc_list = list(include_paths or [])
        if not inc_list:
            inc_list = ["crates/siphon-cuda/src/ops/include"]

        nvcc_flag = "-cubin" if fmt == "cubin" else "-ptx"
        extra_flags = [f"-DSIPHON_SM89={sm89}", f"-DSIPHON_CLUSTER16={c16}"]
        for inc in inc_list:
            extra_flags.append(f"-I{inc}")
        extra_flags.extend(compile_opts or [])

        if ssh:
            tmp_cu = f"/tmp/siphon_jit_deploy_{fn_name}_{source_sha[:12]}.cu"
            _write_remote_file(tmp_cu, src_bytes, ssh=ssh, remote_dir=remote_dir)
            dir_expr = f'"$HOME/{target_dir[2:]}"' if target_dir.startswith("~/") else shlex.quote(target_dir)
            out_art = f"{dir_expr}/{shlex.quote(artifact_name)}"
            cmd = (
                f"mkdir -p {dir_expr} && "
                f"trap 'rm -f {shlex.quote(tmp_cu)}' EXIT; "
                f"nvcc {nvcc_flag} -O3 -std=c++20 -lineinfo -arch={shlex.quote(arch)} "
                f"--ptxas-options=-v {' '.join(shlex.quote(f) for f in extra_flags)} "
                f"-o {out_art} {shlex.quote(tmp_cu)} && "
                f"python3 -c 'import hashlib, pathlib, sys; print(\"SIPHON_ART_SHA256=\" + hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' {out_art}"
            )
            res = run_shell(cmd, ssh=ssh, remote_dir=remote_dir, use_pixi=True, timeout=300)
            existing = _read_remote_text(f"{target_dir}/manifest.json", ssh=ssh, remote_dir=remote_dir)
        else:
            out_path = Path(target_dir).expanduser()
            out_path.mkdir(parents=True, exist_ok=True)
            out_art_path = out_path / artifact_name
            with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as tf:
                tf.write(src)
                tmp_cu_local = Path(tf.name)
            try:
                cmd = (
                    f"nvcc {nvcc_flag} -O3 -std=c++20 -lineinfo -arch={shlex.quote(arch)} "
                    f"--ptxas-options=-v {' '.join(shlex.quote(f) for f in extra_flags)} "
                    f"-o {shlex.quote(str(out_art_path))} {shlex.quote(str(tmp_cu_local))}"
                )
                res = run_shell(cmd, ssh=None, remote_dir=remote_dir, use_pixi=True, timeout=300)
            finally:
                tmp_cu_local.unlink(missing_ok=True)
            if res.returncode == 0 and out_art_path.is_file():
                artifact_sha = sha256_bytes(out_art_path.read_bytes())
            mpath = out_path / "manifest.json"
            existing = mpath.read_text() if mpath.is_file() else None

        combined = res.stdout + "\n" + res.stderr
        if res.returncode != 0:
            return {
                "ok": False,
                "fn_name": fn_name,
                "arch": arch,
                "format": fmt,
                "error": combined.strip()[-800:],
            }
        if m_sha := re.search(r"SIPHON_ART_SHA256=([0-9a-f]{64})", combined):
            artifact_sha = m_sha.group(1)

        kernels = parse_ptxas(combined, default_arch=arch)
        max_regs = max((k.registers for k in kernels), default=0)
        max_smem = max((k.smem_bytes for k in kernels), default=0)
        max_stack = max((k.stack_bytes for k in kernels), default=0)
        spill_s = sum(k.spill_stores for k in kernels)
        spill_l = sum(k.spill_loads for k in kernels)
        zero_spill = max_stack == 0 and spill_s == 0 and spill_l == 0
        ok_compile = zero_spill or allow_spills or fmt == "ptx"
        compile_audit = CompileAudit(
            ok=ok_compile,
            arch=arch,
            kernels=kernels,
            max_regs=max_regs,
            max_smem=max_smem,
            max_stack=max_stack,
            total_spill_stores=spill_s,
            total_spill_loads=spill_l,
            zero_spill=zero_spill,
            error="" if ok_compile else f"register spill/stack violation: stack={max_stack}B, spill_stores={spill_s}B, spill_loads={spill_l}B",
        )
        if not ok_compile:
            return {
                "ok": False,
                "fn_name": fn_name,
                "arch": arch,
                "format": fmt,
                "compile_audit": asdict(compile_audit),
                "error": compile_audit.error,
            }

    if pdl_target:
        pdl_audit = gate_pdl_audit(
            pdl_target,
            arch=arch,
            cluster16=cluster16,
            ssh=ssh,
            remote_dir=remote_dir,
        )
        if not pdl_audit.ok:
            return {
                "ok": False,
                "fn_name": fn_name,
                "arch": arch,
                "format": fmt,
                "compile_audit": asdict(compile_audit) if compile_audit else None,
                "pdl_audit": asdict(pdl_audit),
                "error": pdl_audit.error,
            }

    manifest = load_manifest_dict(existing, arch)
    manifest = upsert_function_manifest(
        manifest,
        fn_name=fn_name,
        artifact=artifact_name,
        fmt=fmt,
        arch=arch,
        max_dynamic_smem=max_dynamic_smem,
        compile_opts=compile_opts if fmt == "cu" else [],
        include_paths=include_paths if fmt == "cu" else [],
        source_sha256=source_sha,
        artifact_sha256=artifact_sha,
    )
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    if ssh:
        _write_remote_file(f"{target_dir}/manifest.json", manifest_bytes, ssh=ssh, remote_dir=remote_dir)
        manifest_path_str = f"{target_dir}/manifest.json"
        artifact_path_str = f"{target_dir}/{artifact_name}"
    else:
        out_path = Path(target_dir).expanduser()
        out_path.mkdir(parents=True, exist_ok=True)
        mpath = out_path / "manifest.json"
        mpath.write_bytes(manifest_bytes)
        manifest_path_str = str(mpath)
        artifact_path_str = str(out_path / artifact_name)

    return {
        "ok": True,
        "fn_name": fn_name,
        "arch": arch,
        "format": fmt,
        "out_dir": target_dir,
        "artifact_path": artifact_path_str,
        "manifest_path": manifest_path_str,
        "source_sha256": source_sha,
        "artifact_sha256": artifact_sha,
        "spec_config": emitted_cfg,
        "compile_audit": asdict(compile_audit) if compile_audit else None,
        "pdl_audit": asdict(pdl_audit) if pdl_audit else None,
    }


def build_siphon_bench_cmd(
    *,
    siphon_bin: str,
    model_path: str,
    steps: int = 200,
    weights: str = "nvfp4",
    lm_head: str = "nvfp4",
    kv: str = "fp8",
    gdn_state: str = "fp8",
    check_parity: bool = True,
    extra_args: list[str] | None = None,
) -> str:
    parts = [
        shlex.quote(siphon_bin),
        "bench",
        shlex.quote(model_path),
        "--steps",
        str(steps),
        "--weights",
        weights,
        "--lm-head",
        lm_head,
        "--kv",
        kv,
        "--gdn-state",
        gdn_state,
    ]
    if check_parity:
        parts.append("--check-parity")
    for tok in extra_args or []:
        parts.append(shlex.quote(tok))
    return " ".join(parts)


def eval_override(
    *,
    model_path: str,
    jit_dir: str | Path | None = None,
    use_jit_cache: bool = False,
    siphon_bin: str = "./target/release/siphon",
    steps: int = 200,
    parity_steps: int = 64,
    weights: str = "nvfp4",
    lm_head: str = "nvfp4",
    kv: str = "fp8",
    gdn_state: str = "fp8",
    parity_gdn_state: str = "fp16",
    check_parity: bool = True,
    run_baseline: bool = True,
    extra_args: list[str] | None = None,
    jit_include: str | None = None,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
    timeout: int = 600,
) -> dict[str, Any]:
    """Evaluate a JIT override directory via `siphon bench --check-parity` + timed decode vs baseline."""
    env_prefix: list[str] = []
    if jit_dir is not None:
        raw_dir = str(jit_dir)
        dir_expr = f'"$HOME/{raw_dir[2:]}"' if raw_dir.startswith("~/") else shlex.quote(raw_dir)
        env_prefix.append(f"SIPHON_JIT_DIR={dir_expr}")
    elif use_jit_cache:
        env_prefix.append("SIPHON_JIT_CACHE=1")
    else:
        raise ValueError("either jit_dir or use_jit_cache=True must be specified")
    if jit_include:
        env_prefix.append(f"SIPHON_JIT_INCLUDE={shlex.quote(jit_include)}")
    env_str = " ".join(env_prefix)

    # 1. Optional bit-exact parity gate (`siphon bench --check-parity` exits after parity check).
    parity_ok: bool | None = None
    parity_error = ""
    parity_overrides: list[dict[str, Any]] = []
    if check_parity:
        parity_cmd = build_siphon_bench_cmd(
            siphon_bin=siphon_bin,
            model_path=model_path,
            steps=parity_steps,
            weights=weights,
            lm_head=lm_head,
            kv=kv,
            gdn_state=parity_gdn_state,
            check_parity=True,
            extra_args=[],
        )
        p_proc = run_shell(
            f"{env_str} {parity_cmd}",
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
            use_pixi=True,
            timeout=timeout,
        )
        p_out = p_proc.stdout + "\n" + p_proc.stderr
        parity_overrides = parse_jit_override_logs(p_out)
        parity_ok = p_proc.returncode == 0 and ("PARITY OK" in p_out or "parity PASS" in p_out)
        if not parity_ok:
            parity_error = p_out.strip()[-800:]

    # 2. Timed decode benchmark (baseline + override).
    bench_cmd = build_siphon_bench_cmd(
        siphon_bin=siphon_bin,
        model_path=model_path,
        steps=steps,
        weights=weights,
        lm_head=lm_head,
        kv=kv,
        gdn_state=gdn_state,
        check_parity=False,
        extra_args=extra_args if extra_args is not None else ["--no-mtp"],
    )

    baseline_res: dict[str, Any] | None = None
    baseline_stdout: str | None = None
    if run_baseline:
        b_proc = run_shell(
            f"env -u SIPHON_JIT_DIR -u SIPHON_JIT_CACHE {bench_cmd}",
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
            use_pixi=True,
            timeout=timeout,
        )
        b_out = b_proc.stdout + "\n" + b_proc.stderr
        baseline_stdout = b_proc.stdout
        b_metrics = parse_bench_output(b_out)
        if b_proc.returncode != 0:
            b_metrics.ok = False
            b_metrics.error = b_out.strip()[-800:]
        baseline_res = asdict(b_metrics)

    ov_proc = run_shell(
        f"{env_str} {bench_cmd}",
        ssh=ssh,
        remote_dir=remote_dir,
        lock=lock,
        use_pixi=True,
        timeout=timeout,
    )
    ov_out = ov_proc.stdout + "\n" + ov_proc.stderr
    ov_metrics = parse_bench_output(ov_out)
    overrides_loaded = parse_jit_override_logs(ov_out) or parity_overrides
    if ov_proc.returncode != 0:
        ov_metrics.ok = False
        ov_metrics.error = ov_out.strip()[-800:]

    output_exact_match: bool | None = None
    if baseline_stdout is not None and ov_proc.returncode == 0:
        # Compare generated text stdout (excluding timing lines, which go to stderr or contain ms).
        base_lines = [l for l in baseline_stdout.splitlines() if "tok/s" not in l and "VRAM free" not in l and "loaded " not in l and "allocated " not in l]
        ov_lines = [l for l in ov_proc.stdout.splitlines() if "tok/s" not in l and "VRAM free" not in l and "loaded " not in l and "allocated " not in l]
        output_exact_match = base_lines == ov_lines

    parity_pass = (parity_ok is True) if check_parity else True
    tok_s_delta = None
    tok_s_pct_delta = None
    if baseline_res and baseline_res.get("tok_s", 0.0) > 0 and ov_metrics.tok_s > 0:
        b_tok = float(baseline_res["tok_s"])
        tok_s_delta = round(ov_metrics.tok_s - b_tok, 2)
        tok_s_pct_delta = round(100.0 * (ov_metrics.tok_s - b_tok) / b_tok, 2)

    ok = (
        ov_metrics.ok
        and parity_pass
        and (output_exact_match is not False)
        and len(overrides_loaded) > 0
    )
    return {
        "ok": ok,
        "jit_dir": str(jit_dir) if jit_dir is not None else None,
        "use_jit_cache": use_jit_cache,
        "overrides_loaded": overrides_loaded,
        "parity_ok": parity_ok,
        "parity_error": parity_error,
        "output_exact_match": output_exact_match,
        "override": asdict(ov_metrics),
        "baseline": baseline_res,
        "tok_s_delta": tok_s_delta,
        "tok_s_pct_delta": tok_s_pct_delta,
    }


def normalize_dsl_arch(arch: str) -> tuple[str, str]:
    """Normalize a CUDA arch string into `(dsl_arch, nvcc_arch)` pair."""
    key = arch.strip().lower()
    if key in ("cuda-sm120a", "cuda-sm120", "sm_120a", "sm120a", "blackwell"):
        return "cuda-sm120a", "sm_120a"
    if key in ("cuda-sm89", "sm_89", "sm89", "ada"):
        return "cuda-sm89", "sm_89"
    raise ValueError(
        f"unsupported CUDA DSL arch {arch!r}; expected cuda-sm120a, sm_120a, cuda-sm89, or sm_89"
    )


def audit_pdl_source(
    source_text: str,
    *,
    fn_name: str,
    arch: str = "sm_120a",
    cluster16: bool = True,
    ssh: str | None = None,
    remote_dir: str | None = None,
) -> PdlAudit:
    """Run `scripts/pdl_audit.py` on a standalone emitted `.cu` source string."""
    src_bytes = source_text.encode("utf-8")
    tag = sha256_bytes(src_bytes)[:12]
    c16 = 0 if arch != "sm_120a" else int(cluster16)
    if ssh:
        tmp_dir = f"/tmp/siphon_dsl_pdl_{fn_name}_{tag}"
        tmp_cu = f"{tmp_dir}/{fn_name}.cu"
        _write_remote_file(tmp_cu, src_bytes, ssh=ssh, remote_dir=remote_dir)
        cmd = (
            f"trap 'rm -rf {shlex.quote(tmp_dir)}' EXIT; "
            f"python3 scripts/pdl_audit.py --kernels {shlex.quote(tmp_dir)} "
            f"--arch {shlex.quote(arch)} --cluster16 {c16} {shlex.quote(fn_name)}"
        )
        res = run_shell(cmd, ssh=ssh, remote_dir=remote_dir, use_pixi=True, timeout=300)
    else:
        with tempfile.TemporaryDirectory(prefix=f"siphon_dsl_pdl_{tag}_") as tmp_dir:
            (Path(tmp_dir) / f"{fn_name}.cu").write_bytes(src_bytes)
            cmd = (
                f"python3 scripts/pdl_audit.py --kernels {shlex.quote(tmp_dir)} "
                f"--arch {shlex.quote(arch)} --cluster16 {c16} {shlex.quote(fn_name)}"
            )
            res = run_shell(cmd, ssh=None, remote_dir=remote_dir, use_pixi=True, timeout=300)
    return parse_pdl_audit(res.stdout + "\n" + res.stderr, res.returncode)


def dsl_eval(
    *,
    preset: str,
    arch: str = "cuda-sm120a",
    mode: str = "nvrtc",
    fn_name: str | None = None,
    jit_dir: str | Path | None = None,
    model_path: str | None = None,
    siphon_bin: str = "./target/release/siphon",
    steps: int = 200,
    parity_steps: int = 64,
    weights: str = "nvfp4",
    lm_head: str = "nvfp4",
    kv: str = "fp8",
    gdn_state: str = "fp8",
    parity_gdn_state: str = "fp16",
    check_parity: bool = True,
    run_baseline: bool = True,
    extra_args: list[str] | None = None,
    cluster16: bool = True,
    run_pdl_audit: bool = True,
    allow_spills: bool = False,
    compile_opts: list[str] | None = None,
    ssh: str | None = None,
    remote_dir: str | None = None,
    lock: str | None = "/tmp/gpu.lock",
) -> dict[str, Any]:
    """Emit a Rust DSL preset, audit with nvcc + pdl_audit.py, deploy to SIPHON_JIT_DIR, and eval live."""
    dsl_arch, nvcc_arch = normalize_dsl_arch(arch)

    # 1. Emit `.cu` + metadata via `siphon dsl emit <preset> --arch <dsl_arch> --adapt --json`.
    emit_cmd = (
        f"{shlex.quote(siphon_bin)} dsl emit {shlex.quote(preset)} "
        f"--arch {shlex.quote(dsl_arch)} --adapt --json"
    )
    emit_proc = run_shell(emit_cmd, ssh=ssh, remote_dir=remote_dir, use_pixi=False, timeout=120)
    if emit_proc.returncode != 0:
        return {
            "ok": False,
            "stage": "emit",
            "preset": preset,
            "arch": nvcc_arch,
            "dsl_arch": dsl_arch,
            "error": (emit_proc.stdout + "\n" + emit_proc.stderr).strip()[-800:],
        }

    emitted = json.loads(emit_proc.stdout)
    source = str(emitted["source"])
    target_fn = fn_name or str(emitted["entry_symbol"])
    dyn_smem = int(emitted.get("dynamic_smem_bytes", 0)) or None
    emit_meta = {
        "program_name": emitted.get("program_name"),
        "entry_symbol": emitted.get("entry_symbol"),
        "launch_grid": emitted.get("launch_grid"),
        "launch_block": emitted.get("launch_block"),
        "dynamic_smem_bytes": emitted.get("dynamic_smem_bytes", 0),
        "pdl_safe": emitted.get("pdl_safe"),
        "source_sha256": sha256_bytes(source.encode("utf-8")),
    }

    # 2. Gate 1: nvcc -cubin --ptxas-options=-v audit (asserting 0 register spills).
    tag = emit_meta["source_sha256"][:12]
    if ssh:
        tmp_cu = f"/tmp/siphon_dsl_audit_{target_fn}_{tag}.cu"
        _write_remote_file(tmp_cu, source.encode("utf-8"), ssh=ssh, remote_dir=remote_dir)
        try:
            comp_audit = gate_compile_ptxas(
                tmp_cu,
                arch=nvcc_arch,
                include_dir="",
                cluster16=cluster16,
                ssh=ssh,
                remote_dir=remote_dir,
            )
        finally:
            run_shell(f"rm -f {shlex.quote(tmp_cu)}", ssh=ssh, remote_dir=remote_dir, timeout=30)
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as tf:
            tf.write(source)
            tmp_cu_local = Path(tf.name)
        try:
            comp_audit = gate_compile_ptxas(
                str(tmp_cu_local),
                arch=nvcc_arch,
                include_dir="",
                cluster16=cluster16,
                ssh=None,
                remote_dir=remote_dir,
            )
        finally:
            tmp_cu_local.unlink(missing_ok=True)

    if not comp_audit.ok and not (allow_spills and not comp_audit.error.startswith("nvcc")):
        return {
            "ok": False,
            "stage": "compile_ptxas",
            "preset": preset,
            "fn_name": target_fn,
            "arch": nvcc_arch,
            "dsl_arch": dsl_arch,
            "format": mode,
            "emit_meta": emit_meta,
            "compile_audit": asdict(comp_audit),
            "error": comp_audit.error,
        }

    # 3. Gate 2: Static SASS PDL safety audit on Blackwell sm_120a.
    pdl_audit: PdlAudit | None = None
    if run_pdl_audit and nvcc_arch == "sm_120a":
        pdl_audit = audit_pdl_source(
            source,
            fn_name=target_fn,
            arch=nvcc_arch,
            cluster16=cluster16,
            ssh=ssh,
            remote_dir=remote_dir,
        )
        if not pdl_audit.ok:
            return {
                "ok": False,
                "stage": "pdl_audit",
                "preset": preset,
                "fn_name": target_fn,
                "arch": nvcc_arch,
                "dsl_arch": dsl_arch,
                "format": mode,
                "emit_meta": emit_meta,
                "compile_audit": asdict(comp_audit),
                "pdl_audit": asdict(pdl_audit),
                "error": pdl_audit.error,
            }

    # 4. Deploy override into SIPHON_JIT_DIR (`nvrtc` `.cu` or `cubin`).
    target_jit_dir = str(jit_dir) if jit_dir is not None else f"/tmp/siphon_dsl_jit_{target_fn}_{nvcc_arch}_{mode}"
    deploy_res = deploy_override(
        fn_name=target_fn,
        source_text=source,
        arch=nvcc_arch,
        mode=mode,
        out_dir=target_jit_dir,
        compile_opts=compile_opts,
        max_dynamic_smem=dyn_smem,
        cluster16=cluster16,
        allow_spills=allow_spills,
        ssh=ssh,
        remote_dir=remote_dir,
    )
    if not deploy_res.get("ok"):
        return {
            "ok": False,
            "stage": "deploy_override",
            "preset": preset,
            "fn_name": target_fn,
            "arch": nvcc_arch,
            "dsl_arch": dsl_arch,
            "format": mode,
            "jit_dir": target_jit_dir,
            "emit_meta": emit_meta,
            "compile_audit": asdict(comp_audit),
            "pdl_audit": asdict(pdl_audit) if pdl_audit else None,
            "deploy": deploy_res,
            "error": deploy_res.get("error", "deploy_override failed"),
        }

    # 5. Optional live GPU parity + timed decode evaluation via `eval_override`.
    eval_res: dict[str, Any] | None = None
    if model_path:
        eval_res = eval_override(
            model_path=model_path,
            jit_dir=target_jit_dir,
            siphon_bin=siphon_bin,
            steps=steps,
            parity_steps=parity_steps,
            weights=weights,
            lm_head=lm_head,
            kv=kv,
            gdn_state=gdn_state,
            parity_gdn_state=parity_gdn_state,
            check_parity=check_parity,
            run_baseline=run_baseline,
            extra_args=extra_args,
            ssh=ssh,
            remote_dir=remote_dir,
            lock=lock,
        )

    ok = (
        (comp_audit.ok or allow_spills)
        and (pdl_audit is None or pdl_audit.ok)
        and bool(deploy_res.get("ok"))
        and (eval_res is None or bool(eval_res.get("ok")))
    )
    return {
        "ok": ok,
        "preset": preset,
        "fn_name": target_fn,
        "arch": nvcc_arch,
        "dsl_arch": dsl_arch,
        "format": mode,
        "jit_dir": target_jit_dir,
        "emit_meta": emit_meta,
        "compile_audit": asdict(comp_audit),
        "pdl_audit": asdict(pdl_audit) if pdl_audit else None,
        "deploy": deploy_res,
        "eval": eval_res,
    }
