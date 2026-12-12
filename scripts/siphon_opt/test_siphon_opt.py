"""Unit tests for `scripts/siphon_opt` (runnable locally on macOS with stdlib unittest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from siphon_opt.codegen import EMITTERS, KERNEL_SPECS, emit_kernel
from siphon_opt.jit import (
    build_siphon_bench_cmd,
    default_jit_dir,
    deploy_override,
    dsl_eval,
    eval_override,
    normalize_dsl_arch,
    parse_jit_override_logs,
    sha256_bytes,
)
from siphon_opt.oracle import (
    parse_bench_output,
    parse_nsys_kernels,
    parse_pdl_audit,
    parse_ptxas,
)
from siphon_opt.probe import HardwareProfile, compute_cap_to_arch, estimate_peak_bw, resolve_tier
from siphon_opt.tuner import (
    ProfileCandidate,
    append_result,
    cache_path,
    estimate_vram_and_ctx,
    generate_tier_candidates,
    list_cached_profiles,
    load_profile,
    pareto_frontier,
    save_profile,
    tune_profile,
)


def _rtx5090() -> HardwareProfile:
    return HardwareProfile(
        host="hxyulin_talos", os_name="linux", arch="x86_64", backend="cuda",
        gpu_name="NVIDIA GeForce RTX 5090", compute_cap="sm_120a", sm_count=170,
        vram_gib=31.84, peak_bw_gbs=1792.0, cpu_model="AMD Ryzen 9 9950X3D",
        cpu_cores=32, cpu_simd="avx512bf16", ram_total_gib=125.0, ram_avail_gib=110.0,
        cluster16=True,
    )


def _rtx4090() -> HardwareProfile:
    return HardwareProfile(
        host="ada-box", os_name="linux", arch="x86_64", backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4090", compute_cap="sm_89", sm_count=128,
        vram_gib=24.0, peak_bw_gbs=1008.0, cpu_model="Intel i9-14900K",
        cpu_cores=24, cpu_simd="avx2", ram_total_gib=64.0, ram_avail_gib=50.0,
        cluster16=False,
    )


class TestProbe(unittest.TestCase):
    def test_fingerprints_and_tiers(self) -> None:
        hw5090 = _rtx5090()
        self.assertEqual(resolve_tier(hw5090, "auto").name, "32gb")
        self.assertEqual(hw5090.fingerprint(), "sm120a_32gb_avx512bf16")
        self.assertEqual(hw5090.fingerprint("16gb"), "sm120a_16gb_avx512bf16")

        hw4090 = _rtx4090()
        self.assertEqual(resolve_tier(hw4090, "auto").name, "24gb")
        self.assertEqual(hw4090.fingerprint(), "sm89_24gb_avx2")
        self.assertEqual(resolve_tier(hw4090, "16gb").usable_vram_gib, 15.2)

    def test_compute_cap_and_bw(self) -> None:
        self.assertEqual(compute_cap_to_arch("12.0"), "sm_120a")
        self.assertEqual(compute_cap_to_arch("8.9"), "sm_89")
        self.assertEqual(compute_cap_to_arch("9.0"), "sm_90a")
        self.assertEqual(estimate_peak_bw("NVIDIA GeForce RTX 5090"), 1792.0)
        self.assertEqual(estimate_peak_bw("NVIDIA GeForce RTX 4090"), 1008.0)
        self.assertGreater(estimate_peak_bw("Unknown GPU", bus_bits=256, mem_khz=10000000), 600.0)


class TestOracleParsers(unittest.TestCase):
    def test_ptxas_zero_spill_and_spill_detection(self) -> None:
        sample = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'siphon_opt_nvfp4_gemv' for 'sm_120a'
ptxas info    : Function properties for siphon_opt_nvfp4_gemv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers, used 1 barriers, 16384 bytes smem
ptxas info    : Compiling entry function 'bad_kernel' for 'sm_120a'
ptxas info    : Function properties for bad_kernel
    64 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 96 registers, used 0 barriers, 4096 bytes smem
"""
        recs = parse_ptxas(sample)
        self.assertEqual(len(recs), 2)
        self.assertEqual((recs[0].name, recs[0].registers, recs[0].smem_bytes, recs[0].stack_bytes),
                         ("siphon_opt_nvfp4_gemv", 42, 16384, 0))
        self.assertEqual((recs[1].name, recs[1].stack_bytes, recs[1].spill_stores, recs[1].spill_loads),
                         ("bad_kernel", 64, 16, 24))

    def test_pdl_audit_parser(self) -> None:
        ok_out = "ok   qwen4.cu:qwen4_hc_mix: 2 loads before the wait\n\n12 kernel(s) checked, 0 kernel(s) failed\n"
        r_ok = parse_pdl_audit(ok_out, 0)
        self.assertTrue(r_ok.ok)
        self.assertEqual((r_ok.checked, r_ok.failed), (12, 0))

        fail_out = "FAIL qwen4.cu:qwen4_bad_k: 1 loads before the wait\n\n12 kernel(s) checked, 1 kernel(s) failed\n"
        r_fail = parse_pdl_audit(fail_out, 1)
        self.assertFalse(r_fail.ok)
        self.assertEqual(r_fail.failed_kernels, ["qwen4.cu:qwen4_bad_k"])

    def test_bench_output_parser(self) -> None:
        siphon_out = """
loaded Qwen4-35B-A3B [nvfp4+nvfp4-dense+lm-head-nvfp4, ple=pinned] in 4.12s | VRAM free 10.20/31.84 GiB (pool used 21.10 GiB)
allocated model state (cap=4096, kv=fp8, gdn=fp16, idx=bf16) | VRAM free 9.84/31.84 GiB (pool used 21.45 GiB)
prefill 17 tokens in 34.00 ms (500.0 tok/s) -> first token 42
GREEDY PARITY OK: 100% bit-exact match across all 32 tokens!
decode 30 steps in 90.91 ms (330.0 tok/s, 3.03 ms/tok)
SIPHON_OPT_RSS_KB=12582912
"""
        m = parse_bench_output(siphon_out, active_weight_gb=1.85, peak_bw_gbs=1792.0)
        self.assertTrue(m.ok)
        self.assertAlmostEqual(m.tok_s, 330.0)
        self.assertAlmostEqual(m.ms_per_tok, 3.03)
        self.assertAlmostEqual(m.prefill_tok_s, 500.0)
        self.assertAlmostEqual(m.vram_used_gib, 22.0, places=2)
        self.assertAlmostEqual(m.peak_rss_gib, 12.0, places=2)
        self.assertTrue(m.parity_ok)
        self.assertGreater(m.pct_hbm_bw, 30.0)

        batch_out = "batch decode B=16: 30 steps (480 toks) in 320.00 ms (1500.0 tok/s total, 93.8 tok/s/stream, 10.67 ms/step)"
        mb = parse_bench_output(batch_out)
        self.assertTrue(mb.ok)
        self.assertAlmostEqual(mb.tok_s, 1500.0)
        self.assertAlmostEqual(mb.tok_s_per_stream, 93.8)

        micro_out = 'BENCH_JSON={"us":95.20,"gb_s":1586.40,"max_err":0.00012,"parity_ok":true}\n'
        mm = parse_bench_output(micro_out, peak_bw_gbs=1792.0)
        self.assertTrue(mm.ok)
        self.assertAlmostEqual(mm.achieved_bw_gbs, 1586.4)
        self.assertAlmostEqual(mm.pct_hbm_bw, 88.53, places=2)

    def test_nsys_parser(self) -> None:
        sample = """
 Time (%)  Total Time (ns)  Instances   Avg (ns)  Name
 --------  ---------------  ---------  ---------  ----
     42.5       12,345,678        120   102880.6  qwen4_experts_gate_up_nvfp4_decode
     21.3        6,123,456        120    51028.8  qwen4_experts_down_combine_nvfp4_decode
"""
        rows = parse_nsys_kernels(sample)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["name"], "qwen4_experts_gate_up_nvfp4_decode")
        self.assertAlmostEqual(rows[0]["time_pct"], 42.5)


class TestCodegen(unittest.TestCase):
    def test_all_backends_emit(self) -> None:
        for backend in EMITTERS:
            em = emit_kernel("nvfp4_gemv_decode", backend=backend, overrides={"BLOCK_SIZE": 256, "UNROLL": 4})
            self.assertEqual(em.backend, backend)
            self.assertIn("siphon_opt_nvfp4_gemv", em.source)
            self.assertTrue(em.file_ext.startswith("."))

        patch = emit_kernel("qwen4_decode_knobs", backend="cuda", overrides={"CTA_COUNT": 170})
        self.assertIn('#include "crates/siphon-cuda/src/ops/qwen4/qwen4.cu"', patch.source)
        self.assertIn("#define SIPHON_OPT_CTA_COUNT 170", patch.source)

    def test_vulkan_glsl_emitter_subgroup_and_coopmat(self) -> None:
        from siphon_opt.cli import main as cli_main

        em_sub = emit_kernel(
            "nvfp4_gemv_decode",
            backend="vulkan",
            overrides={"BLOCK_SIZE": 256, "ROWS_PER_WARP": 2, "SUBGROUP_SIZE": 16},
        )
        self.assertEqual(em_sub.backend, "vulkan")
        self.assertEqual(em_sub.file_ext, ".comp")
        self.assertIn("#version 460", em_sub.source)
        self.assertIn("GL_KHR_shader_subgroup_arithmetic", em_sub.source)
        self.assertIn("subgroupAdd(", em_sub.source)
        self.assertNotIn("GL_KHR_cooperative_matrix", em_sub.source)
        self.assertEqual(em_sub.launch_config["subgroup_size"], 16)
        self.assertFalse(em_sub.launch_config["use_coopmat"])

        em_cm = emit_kernel(
            "nvfp4_gemv_decode",
            backend="vulkan",
            overrides={"BLOCK_SIZE": 256, "SUBGROUP_SIZE": 16, "USE_COOPMAT": 1},
        )
        self.assertIn("GL_KHR_cooperative_matrix", em_cm.source)
        self.assertIn("coopMatMulAdd", em_cm.source)
        self.assertTrue(em_cm.launch_config["use_coopmat"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gemv.comp"
            rc = cli_main([
                "codegen",
                "--spec", "nvfp4_gemv_decode",
                "--backend", "vulkan",
                "--param", "SUBGROUP_SIZE=16",
                "--param", "USE_COOPMAT=1",
                "--out", str(out_path),
            ])
            self.assertEqual(rc, 0)
            written = out_path.read_text()
            self.assertIn("#version 460", written)
            self.assertIn("GL_KHR_cooperative_matrix", written)


class TestTunerAndCache(unittest.TestCase):
    def test_vram_tier_pruning_and_candidates(self) -> None:
        hw = _rtx5090()
        for tier_name in ("32gb", "24gb", "16gb"):
            tier = resolve_tier(hw, tier_name)
            cands = generate_tier_candidates(tier, hw)
            self.assertGreaterEqual(len(cands), 3)
            for c in cands:
                est_vram, max_ctx = estimate_vram_and_ctx(c, tier)
                self.assertLessEqual(est_vram, tier.usable_vram_gib)
                self.assertGreater(max_ctx, 0)
            if tier_name == "16gb":
                self.assertTrue(any(c.offload_experts_mode == "cpu-simd" for c in cands))
                self.assertTrue(all(c.offload_experts >= 10 for c in cands))
        # Verify AVX2 host (e.g. RTX 4090 + Ryzen 9 5950X) also unlocks cpu-simd candidates.
        hw_avx2 = _rtx4090()
        cands_16_avx2 = generate_tier_candidates(resolve_tier(hw_avx2, "16gb"), hw_avx2)
        self.assertTrue(any(c.offload_experts_mode == "cpu-simd" for c in cands_16_avx2))

    def test_pareto_frontier(self) -> None:
        pts = [
            {"id": "a", "tok_s": 300.0, "vram_used_gib": 22.0, "max_ctx": 65536},
            {"id": "b", "tok_s": 280.0, "vram_used_gib": 23.0, "max_ctx": 32768},  # dominated by a
            {"id": "c", "tok_s": 180.0, "vram_used_gib": 14.0, "max_ctx": 131072},  # lower VRAM + higher ctx
        ]
        front = pareto_frontier(pts, maximize=("tok_s", "max_ctx"), minimize=("vram_used_gib",))
        ids = {p["id"] for p in front}
        self.assertEqual(ids, {"a", "c"})
        self.assertEqual(pts[1]["pareto_rank"], 1)

    def test_cache_and_archive_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            cp = cache_path("sm120a_16gb_avx512bf16", "/models/qwen4-35b-a3b-nvfp4", "16gb", cache_dir=cdir)
            save_profile(cp, {"tier": "16gb", "winner": {"tok_s": 120.5}})
            self.assertEqual(load_profile(cp)["winner"]["tok_s"], 120.5)
            self.assertEqual(len(list_cached_profiles(cdir)), 1)

            arch = Path(tmp) / "results.jsonl"
            append_result(arch, {"trial": 0, "ok": True})
            append_result(arch, {"trial": 1, "ok": False})
            lines = [json.loads(x) for x in arch.read_text().splitlines()]
            self.assertEqual(len(lines), 2)

    def test_tune_profile_dry_run(self) -> None:
        hw = _rtx5090()
        res = tune_profile(model_path="/models/qwen4-35b-a3b-nvfp4", hw=hw, tier_name="16gb", dry_run=True)
        self.assertEqual(res["tier"], "16gb")
        self.assertGreater(len(res["trials"]), 0)
        self.assertIn("--offload-experts", res["trials"][0]["serve_cmd"])


class TestJitOverrides(unittest.TestCase):
    def test_deploy_nvrtc_override_local_and_manifest_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_cu = Path(tmp) / "src.cu"
            src_code = 'extern "C" __global__ void qwen4_rms_norm_1p() {}\n'
            src_cu.write_text(src_code)
            out_dir = Path(tmp) / "jit"

            res1 = deploy_override(
                fn_name="qwen4_rms_norm_1p",
                cu_path=src_cu,
                arch="sm_120a",
                mode="nvrtc",
                out_dir=out_dir,
                compile_opts=["--use_fast_math"],
                include_paths=["crates/siphon-cuda/src/ops/include"],
                max_dynamic_smem=32768,
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["format"], "cu")
            self.assertEqual(res1["source_sha256"], sha256_bytes(src_code.encode()))
            self.assertTrue((out_dir / "qwen4_rms_norm_1p.cu").is_file())

            # Deploy a second kernel from a KernelSpec and ensure manifest preserves the first entry.
            res2 = deploy_override(
                fn_name="siphon_opt_nvfp4_gemv",
                spec_name="nvfp4_gemv_decode",
                spec_params={"BLOCK_SIZE": 256},
                arch="sm_120a",
                mode="nvrtc",
                out_dir=out_dir,
            )
            self.assertTrue(res2["ok"])
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["arch"], "sm_120a")
            self.assertIn("qwen4_rms_norm_1p", manifest["functions"])
            self.assertIn("siphon_opt_nvfp4_gemv", manifest["functions"])
            entry = manifest["functions"]["qwen4_rms_norm_1p"]
            self.assertEqual(entry["artifact"], "qwen4_rms_norm_1p.cu")
            self.assertEqual(entry["max_dynamic_smem"], 32768)
            self.assertEqual(entry["compile_opts"], ["--use_fast_math"])
            self.assertEqual(default_jit_dir("sm_120a").parts[-3:], ("siphon", "kernels", "sm_120a"))

    def test_parse_jit_logs_and_eval_override_mocked(self) -> None:
        sample_log = """
[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc)
[siphon-jit] overriding function qwen4_embed_only from qwen4_embed_only.cu (nvrtc) [cache hit]
[siphon-jit] overriding module qwen4 from qwen4.cubin (cubin)
"""
        parsed = parse_jit_override_logs(sample_log)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0], {"kind": "function", "name": "qwen4_rms_norm_1p", "artifact": "qwen4_rms_norm_1p.cu", "mode": "nvrtc", "cache_hit": False})
        self.assertTrue(parsed[1]["cache_hit"])
        self.assertEqual(parsed[2]["kind"], "module")

        cmd = build_siphon_bench_cmd(
            siphon_bin="./target/release/siphon",
            model_path="/models/qwen4",
            steps=200,
            extra_args=["--no-mtp"],
        )
        self.assertIn("--check-parity", cmd)
        self.assertIn("--no-mtp", cmd)

        parity_cp = mock.Mock(
            returncode=0,
            stdout="",
            stderr="[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc)\nGREEDY PARITY OK: 100% bit-exact\n",
        )
        base_cp = mock.Mock(
            returncode=0,
            stdout="Hello world!\ndecode 200 steps in 600.00 ms (333.3 tok/s, 3.00 ms/tok)\n",
            stderr="",
        )
        ov_cp = mock.Mock(
            returncode=0,
            stdout="Hello world!\ndecode 200 steps in 595.00 ms (336.1 tok/s, 2.98 ms/tok)\n",
            stderr="[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc) [cache hit]\n",
        )
        with mock.patch("siphon_opt.jit.run_shell", side_effect=[parity_cp, base_cp, ov_cp]):
            ev = eval_override(model_path="/models/qwen4", jit_dir="/tmp/jit-test", steps=200)
        self.assertTrue(ev["ok"])
        self.assertTrue(ev["parity_ok"])
        self.assertTrue(ev["output_exact_match"])
        self.assertEqual(len(ev["overrides_loaded"]), 1)
        self.assertAlmostEqual(ev["tok_s_delta"], 2.8)
        self.assertGreater(ev["tok_s_pct_delta"], 0.0)

    def test_dsl_eval_mocked_pipeline(self) -> None:
        from siphon_opt.oracle import CompileAudit, KernelResource, PdlAudit

        self.assertEqual(normalize_dsl_arch("cuda-sm120a"), ("cuda-sm120a", "sm_120a"))
        self.assertEqual(normalize_dsl_arch("sm_89"), ("cuda-sm89", "sm_89"))
        with self.assertRaises(ValueError):
            normalize_dsl_arch("metal")

        emitted_json = json.dumps({
            "program_name": "qwen4_experts_gate_up_nvfp4_decode",
            "entry_symbol": "qwen4_experts_gate_up_nvfp4_decode",
            "source": 'extern "C" __global__ void qwen4_experts_gate_up_nvfp4_decode() {}\n',
            "launch_grid": [1024, 1, 1],
            "launch_block": [128, 1, 1],
            "dynamic_smem_bytes": 0,
            "pdl_safe": True,
        })
        emit_cp = mock.Mock(returncode=0, stdout=emitted_json, stderr="")
        fake_comp = CompileAudit(
            ok=True,
            arch="sm_120a",
            kernels=[KernelResource(name="qwen4_experts_gate_up_nvfp4_decode", arch="sm_120a", registers=48)],
            max_regs=48,
            zero_spill=True,
        )
        fake_pdl = PdlAudit(ok=True, checked=1, failed=0)
        fake_eval = {"ok": True, "parity_ok": True, "output_exact_match": True, "tok_s_delta": 1.2}

        with tempfile.TemporaryDirectory() as tmp:
            jit_dir = Path(tmp) / "dsl_jit"
            with (
                mock.patch("siphon_opt.jit.run_shell", return_value=emit_cp),
                mock.patch("siphon_opt.jit.gate_compile_ptxas", return_value=fake_comp),
                mock.patch("siphon_opt.jit.audit_pdl_source", return_value=fake_pdl),
                mock.patch("siphon_opt.jit.eval_override", return_value=fake_eval) as m_eval,
            ):
                res = dsl_eval(
                    preset="qwen4_experts_gate_up_nvfp4_decode",
                    arch="cuda-sm120a",
                    mode="nvrtc",
                    jit_dir=jit_dir,
                    model_path="/models/qwen4-35b-a3b-nvfp4",
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["fn_name"], "qwen4_experts_gate_up_nvfp4_decode")
            self.assertTrue((jit_dir / "qwen4_experts_gate_up_nvfp4_decode.cu").is_file())
            self.assertTrue((jit_dir / "manifest.json").is_file())
            self.assertTrue(res["compile_audit"]["zero_spill"])
            self.assertTrue(res["pdl_audit"]["ok"])
            m_eval.assert_called_once()


class TestDslBench(unittest.TestCase):
    def test_schedules_and_codegen_emitters(self) -> None:
        from siphon_opt.dsl_bench import (
            Nvfp4GemvSchedule,
            default_nvfp4_schedules,
            generate_bf16_mma_bench_cu,
            generate_fused_epilogue_bench_cu,
            generate_nvfp4_gemv_bench_cu,
            generate_nvfp4_gemv_nvrtc_kernel,
        )

        schedules = default_nvfp4_schedules()
        self.assertGreaterEqual(len(schedules), 8)
        self.assertTrue(any(s.mode == "baseline_scalar" for s in schedules))
        self.assertTrue(any(s.split_k > 1 for s in schedules))
        self.assertTrue(any(s.rows_per_warp > 1 for s in schedules))
        self.assertTrue(any(s.lanes_per_row == 16 for s in schedules))

        nvrtc_src = generate_nvfp4_gemv_nvrtc_kernel(
            Nvfp4GemvSchedule(name="win", mode="dsl_prmt_hfma2", block_threads=128, rows_per_warp=2),
            k_dim=4096,
        )
        self.assertNotIn("#include", nvrtc_src)
        self.assertIn("prmt.b32", nvrtc_src)
        self.assertIn("cvt.rn.f16x2.e4m3x2", nvrtc_src)
        self.assertIn("fma.rn.f16x2", nvrtc_src)
        self.assertIn("L2::evict_first", nvrtc_src)

        gemv_cu = generate_nvfp4_gemv_bench_cu(4096, 4096, schedules[:3])
        self.assertIn("e2m1x2_to_f16x2_sm89", gemv_cu)
        self.assertIn("__hfma2", gemv_cu)
        self.assertIn("l2_flush_kernel", gemv_cu)

        epi_cu = generate_fused_epilogue_bench_cu()
        self.assertIn("nvfp4_gemv_add_residual_fused", epi_cu)
        self.assertIn("nvfp4_swiglu_fused", epi_cu)

        mma_cu = generate_bf16_mma_bench_cu()
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", mma_cu)
        self.assertIn("cp.async.cg.shared.global", mma_cu)

    def test_parsers_health_and_winner_selection(self) -> None:
        from siphon_opt.dsl_bench import (
            parse_bench_json_lines,
            parse_nvidia_smi_health,
            parse_ptxas_output,
            select_best_nvfp4_record,
        )

        h_ok = parse_nvidia_smi_health("24117 MiB, 0 %\n", min_free_mib=2048)
        self.assertTrue(h_ok.ok)
        self.assertEqual((h_ok.free_mib, h_ok.util_pct), (24117, 0))

        h_low = parse_nvidia_smi_health("1024 MiB, 99 %\n", min_free_mib=2048)
        self.assertFalse(h_low.ok)
        self.assertEqual(h_low.free_mib, 1024)

        ptx_ok = parse_ptxas_output(
            "ptxas info : Compiling entry function 'k_ok' for 'sm_89'\n"
            "ptxas info : Function properties for k_ok\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info : Used 42 registers, used 0 barriers, 388 bytes cmem[0]\n",
            default_arch="sm_89",
        )
        self.assertTrue(ptx_ok.ok)
        self.assertTrue(ptx_ok.zero_spill)
        self.assertEqual(ptx_ok.max_regs, 42)

        ptx_spill = parse_ptxas_output(
            "ptxas info : Compiling entry function 'k_bad' for 'sm_89'\n"
            "ptxas info : Function properties for k_bad\n"
            "    8 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads\n"
            "ptxas info : Used 64 registers\n",
            default_arch="sm_89",
        )
        self.assertFalse(ptx_spill.ok)
        self.assertEqual((ptx_spill.total_spill_stores, ptx_spill.total_spill_loads), (8, 4))

        stdout = "\n".join([
            'DSL_BENCH_JSON={"schedule":"fast_bad","gb_s":940.0,"parity_ok":false}',
            'DSL_BENCH_JSON={"schedule":"base","gb_s":620.0,"parity_ok":true}',
            'DSL_BENCH_JSON={"schedule":"dsl_win","gb_s":885.5,"parity_ok":true}',
        ])
        recs = parse_bench_json_lines(stdout)
        self.assertEqual(len(recs), 3)
        win = select_best_nvfp4_record(recs)
        self.assertIsNotNone(win)
        assert win is not None
        self.assertEqual(win["schedule"], "dsl_win")

    def test_audit_kernel_file_mocked(self) -> None:
        from siphon_opt.dsl_bench import audit_kernel_file

        with tempfile.TemporaryDirectory() as tmp:
            kfile = Path(tmp) / "emitted.cu"
            kfile.write_text('extern "C" __global__ void emitted_k(float* out) { out[0] = 1.0f; }\n')

            fake_cubin = {"ok": True, "ptxas": {"ok": True, "zero_spill": True}, "records": []}
            fake_nvrtc = {"ok": True, "nvrtc": {"ok": True, "compiler": "libnvrtc", "ptx_bytes": 1024}}
            with (
                mock.patch("siphon_opt.dsl_bench.compile_and_run_cu", return_value=fake_cubin) as m_cubin,
                mock.patch("siphon_opt.dsl_bench.check_nvrtc_compile", return_value=fake_nvrtc) as m_nvrtc,
            ):
                res = audit_kernel_file(kfile, arch="sm_89", ssh="herkules_rtx4090")
            self.assertTrue(res["ok"])
            self.assertFalse(res["has_main"])
            m_cubin.assert_called_once()
            m_nvrtc.assert_called_once()


if __name__ == "__main__":
    unittest.main()
