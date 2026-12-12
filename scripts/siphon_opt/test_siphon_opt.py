"""Unit tests for `scripts/siphon_opt` (runnable locally on macOS with stdlib unittest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from siphon_opt.codegen import EMITTERS, KERNEL_SPECS, emit_kernel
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


if __name__ == "__main__":
    unittest.main()
