#!/usr/bin/env python3
"""Layer-wise streaming GPTQ + Four-Over-Six W4A16 NVFP4 quantizer for Qwen4-35B-A3B.

Produces a drop-in Siphon-native `Qwen4-35B-A3B-NVFP4-4o6` checkpoint (`19.07 GiB` VRAM with
`--fp8-dense`, identical tensor names/shapes/dtypes and runtime speed to data-free `w4a16_all`),
while upgrading routed MoE experts from data-free weight MSE to **activation-calibrated block-16
GPTQ (OBQ Cholesky Hessian error diffusion) + Hessian-weighted Four-Over-Six NVFP4**.

Memory footprint:
  - Peak GPU VRAM: ~2.5 - 3.5 GiB (streams 1 BF16 layer at a time, quantizes experts in small
    batches; runs safely on a 24 GB RTX 4090 even alongside other GPU workloads).
  - Peak Host RAM: ~7 GiB (`[N_seq, seq_len, 4, 2048]` BF16 hidden streams + per-layer Hessians).

Calibration hygiene:
  - Uses ONLY training splits (`Salesforce/wikitext` train, `openai/gsm8k` train, plus synthetic/
    HuggingFace code training data) — strictly disjoint from `scripts/qwen4_eval/prepare_corpora.py`
    evaluation corpora (`wikitext2` test, repo code files, `math_reasoning`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

# Reuse exact Siphon NVFP4 packing, E2M1 table, ShardedSafetensorsWriter, and PLE reuse helpers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantize_qwen4_custom as qqc  # noqa: E402

# ---------------------------------------------------------------------------
# Exact Qwen 4 MoE PyTorch Layer Implementation (matches crates/siphon-cuda)
# ---------------------------------------------------------------------------

QWEN4_EOS_ID = 248_044
QWEN4_PLE_LAYER_IDX = 1  # ple_layer_ids = [2] (1-indexed)
QWEN4_HIDDEN = 2048
QWEN4_HC_COUNT = 4
QWEN4_HC_HIDDEN = QWEN4_HC_COUNT * QWEN4_HIDDEN  # 8192
QWEN4_EPS = 1e-6


def rms_norm_1p(x: torch.Tensor, weight: torch.Tensor, eps: float = QWEN4_EPS) -> torch.Tensor:
    """Gemma-style 1-centered RMSNorm: `bf16(x * rsqrt(mean(x^2) + eps) * (1 + weight))`."""
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + weight.float())).to(torch.bfloat16)


def hc_mix_and_inject(
    hyper: torch.Tensor,  # [B, T, 4, H] bf16
    hc_norm: torch.Tensor,  # [4*H] bf16
    mix_down: torch.Tensor,  # [256, 4*H] bf16
    mix_up: torch.Tensor,  # [4*H, 256] bf16
    block_inject: torch.Tensor | None,  # [4, 4*H] bf16 or None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Runs 4-stream HC mixer -> `(mixed [B, T, H] bf16, inj_w [B, T, 4] f32 | None)`."""
    B, T, S, H = hyper.shape
    w_norm = hc_norm.view(1, 1, S, H)
    hn = rms_norm_1p(hyper, w_norm)  # [B, T, 4, H] bf16
    hn_flat = hn.reshape(B * T, S * H)

    down = F.linear(hn_flat, mix_down)  # [BT, 256] bf16
    down = F.silu(down.float() * 0.25).to(torch.bfloat16)
    up = F.linear(down, mix_up).view(B, T, S, H)  # [B, T, 4, H] bf16
    mixed = (torch.sigmoid(up.float()) * hn.float()).mean(dim=2).to(torch.bfloat16)

    inj_w: torch.Tensor | None = None
    if block_inject is not None:
        inj_raw = F.linear(hn_flat, block_inject).view(B, T, S)  # bf16
        inj_w = 2.0 * torch.sigmoid(inj_raw.float() * 0.25)
    return mixed, inj_w


def apply_partial_rope_64(x: torch.Tensor, rope_theta: float = 10_000_000.0) -> torch.Tensor:
    """Partial RoPE on first 64 dims of head_dim=256: pairs `(i, i + 32)` for `i in 0..32`."""
    # x: [B, H, T, 256]
    B, H, T, D = x.shape
    device = x.device
    i = torch.arange(32, device=device, dtype=torch.float64)
    inv_freq = rope_theta ** (-2.0 * i / 64.0)
    pos = torch.arange(T, device=device, dtype=torch.float64)
    angles = pos[:, None] * inv_freq[None, :]  # [T, 32]
    cos = torch.cos(angles).float()[None, None, :, :]
    sin = torch.sin(angles).float()[None, None, :, :]

    xf = x.float()
    x0 = xf[..., :32]
    x1 = xf[..., 32:64]
    r0 = x0 * cos - x1 * sin
    r1 = x1 * cos + x0 * sin
    out = torch.cat([r0, r1, xf[..., 64:]], dim=-1)
    return out.to(torch.bfloat16)


def gdn_chunkwise_wy(
    qkv: torch.Tensor,  # [B, T, 8192] bf16 (post conv1d+silu)
    b_proj: torch.Tensor,  # [B, T, 32] bf16
    a_proj: torch.Tensor,  # [B, T, 32] bf16
    a_log: torch.Tensor,  # [32] f32
    dt_bias: torch.Tensor,  # [32] f32
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise WY Gated DeltaNet recurrence -> `[B, T, 32, 128]` bf16."""
    B, T, _ = qkv.shape
    nk, nv, d = 16, 32, 128
    q_raw = qkv[:, :, : nk * d].view(B, T, nk, d).float()
    k_raw = qkv[:, :, nk * d : 2 * nk * d].view(B, T, nk, d).float()
    v_raw = qkv[:, :, 2 * nk * d :].view(B, T, nv, d).float()

    # L2 normalize q and k (with q scaled by 1/sqrt(d)), repeat-interleave 16 -> 32 heads.
    q = q_raw * torch.rsqrt(q_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (d**-0.5)
    k = k_raw * torch.rsqrt(k_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    # GQA mapping: v-head h maps to k-head h // 2 (verify: nk=16, nv=32).
    q = q.repeat_interleave(nv // nk, dim=2)  # [B, T, 32, 128]
    k = k.repeat_interleave(nv // nk, dim=2)

    beta = torch.sigmoid(b_proj.float())  # [B, T, 32]
    g = -torch.exp(a_log.float())[None, None, :] * F.softplus(
        a_proj.float() + dt_bias.float()[None, None, :]
    )  # [B, T, 32]

    # Transpose to [B, H, T, D] / [B, H, T]
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v_raw.transpose(1, 2).contiguous()
    beta = beta.transpose(1, 2).contiguous()
    g = g.transpose(1, 2).contiguous()

    # Pad T to multiple of chunk_size if needed.
    pad_t = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_t > 0:
        q = F.pad(q, (0, 0, 0, pad_t))
        k = F.pad(k, (0, 0, 0, pad_t))
        v = F.pad(v, (0, 0, 0, pad_t))
        beta = F.pad(beta, (0, pad_t))
        g = F.pad(g, (0, pad_t))

    T_pad = q.shape[2]
    n_chunks = T_pad // chunk_size
    C = chunk_size
    device = q.device

    q_c = q.view(B, nv, n_chunks, C, d)
    k_c = k.view(B, nv, n_chunks, C, d)
    v_c = v.view(B, nv, n_chunks, C, d)
    b_c = beta.view(B, nv, n_chunks, C)
    g_c = g.view(B, nv, n_chunks, C)

    eye = torch.eye(C, device=device, dtype=torch.float32)
    strict_lower = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
    causal_mask = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)

    S = torch.zeros(B, nv, d, d, device=device, dtype=torch.float32)
    outs = []
    for ci in range(n_chunks):
        qc = q_c[:, :, ci]  # [B, H, C, d]
        kc = k_c[:, :, ci]
        vc = v_c[:, :, ci]
        bc = b_c[:, :, ci]  # [B, H, C]
        gc = g_c[:, :, ci]
        g_cum = torch.cumsum(gc, dim=-1)  # [B, H, C]

        # Clamp decay diff to <= 0 on causal entries so exp never overflows on masked entries.
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
        decay_mat = torch.exp(g_diff)

        kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, C, C]
        A = torch.where(strict_lower, bc.unsqueeze(-1) * decay_mat * kk, torch.zeros_like(kk))
        L = eye + A  # unit lower triangular [B, H, C, C]

        rhs_u = bc.unsqueeze(-1) * vc  # [B, H, C, d]
        rhs_w = (bc * torch.exp(g_cum)).unsqueeze(-1) * kc  # [B, H, C, d]
        uw = torch.linalg.solve_triangular(L, torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True)
        u, w = uw[..., :d], uw[..., d:]

        v_new = u - torch.matmul(w, S)  # [B, H, C, d]
        qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat
        qk = torch.where(causal_mask, qk, torch.zeros_like(qk))
        o_intra = torch.matmul(qk, v_new)
        o_inter = torch.matmul(qc * torch.exp(g_cum).unsqueeze(-1), S)
        outs.append((o_intra + o_inter).to(torch.bfloat16))

        g_last = g_cum[:, :, -1:]  # [B, H, 1]
        k_scaled = kc * torch.exp((g_last - g_cum).clamp(max=0.0)).unsqueeze(-1)
        S = S * torch.exp(g_last).unsqueeze(-1) + torch.matmul(k_scaled.transpose(-1, -2), v_new)

    out = torch.cat(outs, dim=2)[:, :, :T, :]  # [B, nv, T, d]
    return out.transpose(1, 2).contiguous()  # [B, T, nv, d]


def verify_gdn_chunkwise(device: torch.device) -> None:
    """Unit test: verify chunkwise WY GDN matches sequential step-by-step recurrence."""
    torch.manual_seed(777)
    B, T = 2, 130
    qkv = torch.randn(B, T, 8192, device=device, dtype=torch.bfloat16) * 0.4
    b_p = torch.randn(B, T, 32, device=device, dtype=torch.bfloat16)
    a_p = torch.randn(B, T, 32, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(32, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(32, device=device, dtype=torch.float32) * 0.5 + 0.5

    out_chunk = gdn_chunkwise_wy(qkv, b_p, a_p, a_log, dt_bias, chunk_size=64)

    # Sequential reference on batch 0, head 0 & head 1 (verifying GQA k-head mapping too)
    nk, nv, d = 16, 32, 128
    max_diff = 0.0
    for h in (0, 1, 7):
        kh = h // 2
        S = torch.zeros(d, d, device=device, dtype=torch.float32)
        for t in range(T):
            qr = qkv[0, t, kh * d : (kh + 1) * d].float()
            kr = qkv[0, t, (nk + kh) * d : (nk + kh + 1) * d].float()
            vr = qkv[0, t, (2 * nk + h) * d : (2 * nk + h + 1) * d].float()
            qt = qr * torch.rsqrt(qr.pow(2).sum() + 1e-6) * (d**-0.5)
            kt = kr * torch.rsqrt(kr.pow(2).sum() + 1e-6)
            bt = torch.sigmoid(b_p[0, t, h].float())
            dec = torch.exp(-torch.exp(a_log[h]) * F.softplus(a_p[0, t, h].float() + dt_bias[h]))
            S = S * dec
            kv_mem = torch.matmul(kt, S)
            S = S + torch.outer(kt, (vr - kv_mem) * bt)
            ot = torch.matmul(qt, S)
            diff = (out_chunk[0, t, h].float() - ot).abs().max().item()
            max_diff = max(max_diff, diff)
    print(f"[verify-gdn] chunkwise WY vs sequential max_abs_diff = {max_diff:.6f}", flush=True)
    if max_diff > 5e-2:
        raise RuntimeError(f"GDN chunkwise mismatch: {max_diff}")


def run_ple_gather_cpu(
    token_ids: torch.Tensor,  # [N_seq, T] int64
    ple_reuse_dir: Path,
    layer_multipliers: torch.Tensor,  # [3] int64
    head_vocab_sizes: torch.Tensor,  # [16] int64
    head_offsets: torch.Tensor,  # [16] int64
) -> torch.Tensor:
    """Computes exact PLE n-gram FP8 gathers on CPU for all calibration tokens -> `[N, T, 2048]` bf16.

    Streams the 128 PLE shards one-by-one from disk so peak host RAM stays tiny (~2 GiB).
    """
    N_seq, T = token_ids.shape
    t0 = token_ids.to(torch.int64)
    eos = torch.full((N_seq, 1), QWEN4_EOS_ID, dtype=torch.int64)
    t1 = torch.cat([eos, t0[:, :-1]], dim=1)
    t2_raw = torch.cat([eos, eos, t0[:, :-2]], dim=1)
    t2 = torch.where(t1 == QWEN4_EOS_ID, eos, t2_raw)

    m0, m1, m2 = [int(x) for x in layer_multipliers.tolist()]
    bigram = (t0 * m0) ^ (t1 * m1)
    trigram = bigram ^ (t2 * m2)

    # Compute global row IDs [N_seq, T, 16]
    row_ids = torch.empty((N_seq, T, 16), dtype=torch.int64)
    for h in range(16):
        mixed = bigram if h < 8 else trigram
        mod = int(head_vocab_sizes[h].item())
        off = int(head_offsets[h].item())
        # Python/PyTorch `%` on positive `mod` already returns floored remainder in `[0, mod - 1]`.
        row_ids[:, :, h] = torch.remainder(mixed, mod) + off

    flat_rows = row_ids.reshape(-1)  # [N_seq * T * 16]
    out_flat = torch.empty((flat_rows.numel(), 128), dtype=torch.bfloat16)

    ple_prefix = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding"
    src_map, _ = qqc._load_safetensors_index(ple_reuse_dir)
    scale_key = f"{ple_prefix}.weight_scale"
    with safe_open(str(src_map[scale_key]), framework="pt", device="cpu") as f:
        ple_scale = float(f.get_tensor(scale_key).float().item())

    # Group shard keys by safetensors file to minimize file opens.
    row_cursor = 0
    for s in range(128):
        key = f"{ple_prefix}.shard_{s}.weight"
        with safe_open(str(src_map[key]), framework="pt", device="cpu") as f:
            shard = f.get_tensor(key)  # [shard_rows, 128] float8_e4m3fn
        n_rows = shard.shape[0]
        mask = (flat_rows >= row_cursor) & (flat_rows < row_cursor + n_rows)
        if mask.any():
            local_idx = flat_rows[mask] - row_cursor
            vals = shard[local_idx].float() * ple_scale
            out_flat[mask] = vals.to(torch.bfloat16)
        row_cursor += n_rows

    return out_flat.view(N_seq, T, 16 * 128)


# ---------------------------------------------------------------------------
# Group-16 Block GPTQ + Hessian-Weighted Four-Over-Six NVFP4 Quantizer
# ---------------------------------------------------------------------------

E2M1_TABLE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quantize_e2m1_given_scale(w_blk: torch.Tensor, eff_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `w_blk [N, 16]` with effective scale `eff_scale [N, 1]` -> `(dequant, nibbles_u8)`."""
    table = torch.tensor(E2M1_TABLE_VALUES, device=w_blk.device, dtype=torch.float32)
    inv_s = 1.0 / eff_scale.clamp(min=1e-30)
    w_scaled = (w_blk * inv_s).clamp(-6.0, 6.0)
    sign = (w_scaled < 0).to(torch.uint8)
    mag = w_scaled.abs()
    dist = (mag.unsqueeze(-1) - table).abs()
    idx = dist.argmin(dim=-1)
    q_mag = table[idx]
    q_val = torch.where(sign.bool(), -q_mag, q_mag) * eff_scale
    nib = (sign << 3) | idx.to(torch.uint8)
    return q_val, nib


def quantize_nvfp4_gptq_4o6(
    w_bf16: torch.Tensor,  # [N, K] bf16 on GPU
    H_inv_u: torch.Tensor,  # [K, K] f32 upper-triangular Cholesky of H^{-1} on GPU
    *,
    four_over_six: bool = True,
    alpha_steps: int = 7,
    s2_per_row: torch.Tensor | None = None,  # Optional [N, 1] f32 per-row outer scale (for stacked gate+up)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-16 GPTQ (OBQ error diffusion) + Hessian-weighted Four-Over-Six NVFP4.

    Returns `(packed_u8 [N, K//2], scales_e4m3 [N, K//16], s2_f32 [1], dequant_bf16 [N, K])`.
    100% format-compatible with Siphon's `NVFP4` expert loader and kernels.
    """
    device = w_bf16.device
    N, K = w_bf16.shape
    assert K % 16 == 0
    n_groups = K // 16

    W = w_bf16.float().clone()
    if s2_per_row is None:
        global_amax = float(W.abs().max().item())
        s2_val = max(global_amax / (6.0 * 448.0), 1e-12)
        s2_col = torch.full((N, 1), s2_val, device=device, dtype=torch.float32)
        s2_tensor = torch.tensor(s2_val, dtype=torch.float32)
    else:
        s2_col = s2_per_row.to(device=device, dtype=torch.float32).view(N, 1)
        s2_tensor = s2_col[0, 0].cpu()
    inv_s2_col = 1.0 / s2_col  # [N, 1]

    # Candidate scale multipliers relative to `amax / 6.0` (vectorized across A dimension):
    alphas_list = [1.0]
    if alpha_steps > 1:
        alphas_list = torch.linspace(0.80, 1.0, alpha_steps).tolist()
    if four_over_six:
        alphas_list.extend([1.15, 1.32, 1.5])
    alphas_t = torch.tensor(alphas_list, device=device, dtype=torch.float32).view(-1, 1, 1)  # [A, 1, 1]
    table = torch.tensor(E2M1_TABLE_VALUES, device=device, dtype=torch.float32)  # [8]

    packed_all = torch.empty((N, K // 2), device=device, dtype=torch.uint8)
    scales_all = torch.empty((N, n_groups), device=device, dtype=torch.float8_e4m3fn)
    dequant_all = torch.empty((N, K), device=device, dtype=torch.bfloat16)

    E_blk = torch.empty((N, 16), device=device, dtype=torch.float32)
    Q_blk = torch.empty((N, 16), device=device, dtype=torch.float32)
    N_blk = torch.empty((N, 16), device=device, dtype=torch.uint8)
    row_arange = torch.arange(N, device=device)

    for g in range(n_groups):
        c0 = g * 16
        c1 = c0 + 16
        W_blk = W[:, c0:c1]  # [N, 16] (already error-compensated from prior blocks)
        U_blk = H_inv_u[c0:c1, c0:c1]  # [16, 16] upper triangular
        u_diag = U_blk.diagonal().clamp(min=1e-12)  # [16]
        inv_u_diag = 1.0 / u_diag  # [16]
        col_w = (inv_u_diag * inv_u_diag).view(1, 1, 16)  # [1, 1, 16]

        # 1. Vectorized Four-Over-Six + alpha search across all A candidates at once -> [A, N, 16].
        blk_amax = W_blk.abs().amax(dim=-1, keepdim=True)  # [N, 1]
        raw_s = (blk_amax.unsqueeze(0) / 6.0) * alphas_t  # [A, N, 1]
        s_e4m3 = (raw_s * inv_s2_col.unsqueeze(0)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)  # [A, N, 1]
        eff_s = (s_e4m3.float() * s2_col.unsqueeze(0)).clamp(min=1e-30)  # [A, N, 1]

        w_sc = (W_blk.unsqueeze(0) / eff_s).clamp(-6.0, 6.0)  # [A, N, 16]
        sign = w_sc < 0
        idx = (w_sc.abs().unsqueeze(-1) - table).abs().argmin(dim=-1)  # [A, N, 16]
        q_cand = torch.where(sign, -table[idx], table[idx]) * eff_s
        errs = ((W_blk.unsqueeze(0) - q_cand).pow(2) * col_w).sum(dim=-1)  # [A, N]
        best_a = errs.argmin(dim=0)  # [N]
        best_s_e4m3 = s_e4m3[best_a, row_arange, 0]  # [N]
        best_eff_s = eff_s[best_a, row_arange, 0]  # [N]

        # 2. Exact column-by-column OBQ error diffusion inside the 16-col block using winning scale.
        inv_eff_s = 1.0 / best_eff_s.clamp(min=1e-30)  # [N]
        W_work = W_blk.clone()
        for j in range(16):
            w_col = W_work[:, j]
            w_c_sc = (w_col * inv_eff_s).clamp(-6.0, 6.0)
            s_j = (w_c_sc < 0).to(torch.uint8)
            idx_j = (w_c_sc.abs().unsqueeze(-1) - table).abs().argmin(dim=-1)
            q_col = torch.where(s_j.bool(), -table[idx_j], table[idx_j]) * best_eff_s
            Q_blk[:, j] = q_col
            N_blk[:, j] = (s_j << 3) | idx_j.to(torch.uint8)
            err_j = (w_col - q_col) * inv_u_diag[j]
            E_blk[:, j] = err_j
            if j < 15:
                W_work[:, j + 1 :] -= err_j.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)

        # 3. Diffuse 16-column block error to all remaining columns via one GEMM.
        if c1 < K:
            W[:, c1:] -= torch.matmul(E_blk, H_inv_u[c0:c1, c1:])

        packed_all[:, g * 8 : (g + 1) * 8] = (N_blk[:, 0::2] & 0x0F) | ((N_blk[:, 1::2] & 0x0F) << 4)
        scales_all[:, g] = best_s_e4m3
        dequant_all[:, c0:c1] = Q_blk.to(torch.bfloat16)

    return packed_all, scales_all, s2_tensor, dequant_all


def compute_h_inv_upper(H: torch.Tensor, damp_frac: float = 0.01) -> torch.Tensor | None:
    """Computes upper-triangular Cholesky factor `U` of `(H + damp*I)^{-1}` on GPU."""
    K = H.shape[0]
    H_f = H.float()
    diag = H_f.diagonal()
    dead = diag == 0
    if dead.all():
        return None
    H_f = H_f.clone()
    H_f[dead, dead] = 1.0
    mean_diag = float(H_f.diagonal().mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 0.0:
        return None
    damp = max(damp_frac * mean_diag, 1e-6)
    idx = torch.arange(K, device=H_f.device)
    for mult in (1.0, 5.0, 25.0, 100.0):
        H_try = H_f.clone()
        H_try[idx, idx] += damp * mult
        try:
            L = torch.linalg.cholesky(H_try)
            H_inv = torch.cholesky_inverse(L)
            # Symmetrize for numerical stability before upper Cholesky.
            H_inv = 0.5 * (H_inv + H_inv.T)
            U = torch.linalg.cholesky(H_inv, upper=True)
            if torch.isfinite(U).all():
                return U
        except RuntimeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Disjoint Training-Split Calibration Corpus Builder
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "siphon-gptq-calib/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_calibration_tokens(
    tokenizer_path: Path,
    num_seqs: int,
    seq_len: int,
    cache_path: Path,
) -> torch.Tensor:
    """Builds `[num_seqs, seq_len]` int64 calibration token IDs from strictly TRAIN splits."""
    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if saved.shape == (num_seqs, seq_len):
            print(f"[calib] loaded cached calibration tokens {tuple(saved.shape)} from {cache_path}", flush=True)
            return saved

    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    tok = Tokenizer.from_file(str(tokenizer_path))
    target_total = num_seqs * seq_len

    # 1. WikiText-2 TRAIN split (~50% of calibration tokens; eval uses TEST split).
    wiki_texts: list[str] = []
    for offset in range(0, 6000, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=train&offset={offset}&length=100"
        )
        try:
            data = _http_get_json(url)
        except Exception as e:
            print(f"[calib] wikitext train fetch stopped at offset={offset}: {e}", flush=True)
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            txt = r.get("row", {}).get("text", "")
            if txt and txt.strip():
                wiki_texts.append(txt)
        if sum(len(t) for t in wiki_texts) > target_total * 3:
            break

    # 2. GSM8K TRAIN split formatted in Qwen 4 chat+think style (~25% of calibration tokens; eval uses TEST).
    gsm_texts: list[str] = []
    for offset in range(0, 1200, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai%2Fgsm8k&config=main&split=train&offset={offset}&length=100"
        )
        try:
            data = _http_get_json(url)
        except Exception as e:
            print(f"[calib] gsm8k train fetch stopped at offset={offset}: {e}", flush=True)
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            q = row.get("question", "").strip()
            a = row.get("answer", "").strip()
            if q and a:
                parts = a.split("####")
                reasoning = parts[0].strip()
                final = parts[1].strip() if len(parts) > 1 else ""
                gsm_texts.append(
                    f"<|im_start|>user\n{q}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n"
                    f"The answer is {final}.<|im_end|>\n"
                )
        if sum(len(t) for t in gsm_texts) > target_total * 2:
            break

    # 3. Code training examples from `iamtarun/python_code_instructions_18k_alpaca` train split (~25%).
    code_texts: list[str] = []
    for offset in range(0, 1000, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=iamtarun%2Fpython_code_instructions_18k_alpaca&config=default&split=train&offset={offset}&length=100"
        )
        try:
            data = _http_get_json(url)
        except Exception as e:
            print(f"[calib] code train fetch stopped at offset={offset}: {e}", flush=True)
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            inst = row.get("instruction", "").strip()
            out = row.get("output", "").strip()
            if inst and out:
                code_texts.append(
                    f"<|im_start|>user\n{inst}<|im_end|>\n"
                    f"<|im_start|>assistant\n```python\n{out}\n```<|im_end|>\n"
                )
        if sum(len(t) for t in code_texts) > target_total * 2:
            break

    def pack_ids(texts: list[str], n_seqs_want: int) -> list[list[int]]:
        if not texts or n_seqs_want <= 0:
            return []
        joined = "\n".join(texts)
        ids = tok.encode(joined, add_special_tokens=False).ids
        seqs = []
        for s in range(n_seqs_want):
            start = s * seq_len
            if start + seq_len <= len(ids):
                seqs.append(ids[start : start + seq_len])
        return seqs

    n_wiki = num_seqs // 2
    n_gsm = num_seqs // 4
    n_code = num_seqs - n_wiki - n_gsm

    seqs_wiki = pack_ids(wiki_texts, n_wiki)
    seqs_gsm = pack_ids(gsm_texts, n_gsm)
    seqs_code = pack_ids(code_texts, n_code)

    # Top up from wiki if any source had fewer tokens than requested.
    all_seqs = seqs_wiki + seqs_gsm + seqs_code
    if len(all_seqs) < num_seqs:
        extra = pack_ids(wiki_texts, num_seqs - len(all_seqs) + len(seqs_wiki))[len(seqs_wiki) :]
        all_seqs.extend(extra[: num_seqs - len(all_seqs)])
    if len(all_seqs) < num_seqs:
        raise RuntimeError(f"Only assembled {len(all_seqs)}/{num_seqs} calibration sequences")

    tensor = torch.tensor(all_seqs[:num_seqs], dtype=torch.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, cache_path)
    print(
        f"[calib] built {num_seqs}x{seq_len} ({num_seqs * seq_len} tokens): "
        f"wiki_train={len(seqs_wiki)}, gsm8k_train={len(seqs_gsm)}, code_train={len(seqs_code)} -> {cache_path}",
        flush=True,
    )
    return tensor


# ---------------------------------------------------------------------------
# BF16 Shard Loader Helper (reads directly from HF cache directory)
# ---------------------------------------------------------------------------

class HfBf16Index:
    """Lazy tensor reader backed by cached `Qwen/Qwen4-35B-A3B` HF safetensors shards."""

    def __init__(self, hf_repo: str, cache_dir: Path) -> None:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        self.hf_repo = hf_repo
        self.cache_dir = cache_dir
        idx_path = Path(
            hf_hub_download(repo_id=hf_repo, filename="model.safetensors.index.json", cache_dir=str(cache_dir))
        )
        idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx_json["weight_map"]
        self._shard_paths: dict[str, Path] = {}

    def shard_path(self, shard_name: str) -> Path:
        if shard_name not in self._shard_paths:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

            self._shard_paths[shard_name] = Path(
                hf_hub_download(repo_id=self.hf_repo, filename=shard_name, cache_dir=str(self.cache_dir))
            )
        return self._shard_paths[shard_name]

    def load_keys(self, keys: list[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = {}
        for k in keys:
            by_shard.setdefault(self.weight_map[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for sname, skeys in by_shard.items():
            with safe_open(str(self.shard_path(sname)), framework="pt", device="cpu") as f:
                for k in skeys:
                    out[k] = f.get_tensor(k)
        return out

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]


# ---------------------------------------------------------------------------
# Single-Layer Forward Helper (Attention + PLE + HC + MoE)
# ---------------------------------------------------------------------------

def run_layer_attn_and_router(
    layer_idx: int,
    layer_type: str,
    hyper_cpu: torch.Tensor,  # [N_seq, T, 4, H] bf16 (modified IN-PLACE with attn residual!)
    ple_embeds_cpu: torch.Tensor | None,  # [N_seq, T, 2048] bf16 (only for layer 1)
    lw: dict[str, torch.Tensor],  # BF16 dense weights for layer `layer_idx` (CPU)
    device: torch.device,
    micro_batch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs PLE (if layer 1) + Attention + MLP HC + Router + Shared Expert across all sequences.

    Returns:
      - `mlp_in_cpu`: `[N_seq, T, H]` bf16
      - `mlp_inj_cpu`: `[N_seq, T, 4]` f32
      - `shared_out_cpu`: `[N_seq, T, H]` bf16
      - `topk_ids_cpu`: `[N_seq * T, 8]` int32
      - `topk_w_cpu`: `[N_seq * T, 8]` f32
      - `H_in_cpu`: `[256, 2048, 2048]` f32 (accumulated `X_e^T X_e` per expert!)
      - `counts_cpu`: `[256]` int64 (token count per expert)
    """
    p = f"model.language_model.layers.{layer_idx}"
    N_seq, T, S, H = hyper_cpu.shape
    N_tok = N_seq * T

    def g(suffix: str) -> torch.Tensor:
        return lw[f"{p}.{suffix}"].to(device, non_blocking=True)

    # Upload layer dense weights (~95 MiB total) to GPU once.
    attn_hc_norm = g("attn_hyper_connection.hc_norm.weight")
    attn_hc_down = g("attn_hyper_connection.input_mix_weight_down.weight")
    attn_hc_up = g("attn_hyper_connection.input_mix_weight_up.weight")
    attn_hc_inj = g("attn_hyper_connection.block_inject_weight.weight")

    mlp_hc_norm = g("mlp_hyper_connection.hc_norm.weight")
    mlp_hc_down = g("mlp_hyper_connection.input_mix_weight_down.weight")
    mlp_hc_up = g("mlp_hyper_connection.input_mix_weight_up.weight")
    mlp_hc_inj = g("mlp_hyper_connection.block_inject_weight.weight")

    router_w = g("mlp.gate.weight")  # [256, 2048]
    sh_gate_w = g("mlp.shared_expert.gate_proj.weight")
    sh_up_w = g("mlp.shared_expert.up_proj.weight")
    sh_down_w = g("mlp.shared_expert.down_proj.weight")
    sh_exp_gate_w = g("mlp.shared_expert_gate.weight")

    if layer_idx == QWEN4_PLE_LAYER_IDX:
        ple_k_w = g("ple.key_proj.weight")
        ple_v_w = g("ple.value_proj.weight")
        ple_nk = g("ple.norm_key.weight").view(1, 1, S, H)
        ple_nq = g("ple.norm_query.weight").view(1, 1, S, H)
        ple_nc = g("ple.norm_conv.weight").view(1, 1, S, H)
        ple_conv_w = g("ple.conv1d.weight")  # [8192, 1, 4]

    if layer_type == "linear_attention":
        gdn_qkv_w = g("linear_attn.in_proj_qkv.weight")
        gdn_z_w = g("linear_attn.in_proj_z.weight")
        gdn_b_w = g("linear_attn.in_proj_b.weight")
        gdn_a_w = g("linear_attn.in_proj_a.weight")
        gdn_conv_w = g("linear_attn.conv1d.weight")  # [8192, 1, 4]
        gdn_alog = g("linear_attn.A_log").float()
        gdn_dt = g("linear_attn.dt_bias").float()
        gdn_norm_w = g("linear_attn.norm.weight")  # [128]
        gdn_out_w = g("linear_attn.out_proj.weight")
    else:
        qsa_q_w = g("self_attn.q_proj.weight")
        qsa_k_w = g("self_attn.k_proj.weight")
        qsa_v_w = g("self_attn.v_proj.weight")
        qsa_o_w = g("self_attn.o_proj.weight")
        qsa_qn = g("self_attn.q_norm.weight")
        qsa_kn = g("self_attn.k_norm.weight")

    mlp_in_cpu = torch.empty((N_seq, T, H), dtype=torch.bfloat16)
    mlp_inj_cpu = torch.empty((N_seq, T, S), dtype=torch.float32)
    shared_out_cpu = torch.empty((N_seq, T, H), dtype=torch.bfloat16)
    topk_ids_cpu = torch.empty((N_tok, 8), dtype=torch.int32)
    topk_w_cpu = torch.empty((N_tok, 8), dtype=torch.float32)

    H_in_cpu = torch.zeros((256, H, H), dtype=torch.float32)
    counts_cpu = torch.zeros(256, dtype=torch.int64)

    for b0 in range(0, N_seq, micro_batch):
        b1 = min(N_seq, b0 + micro_batch)
        B = b1 - b0
        hyp = hyper_cpu[b0:b1].to(device, non_blocking=True)  # [B, T, 4, H]

        # 1. Optional PLE on layer 1
        if layer_idx == QWEN4_PLE_LAYER_IDX:
            assert ple_embeds_cpu is not None
            pe = ple_embeds_cpu[b0:b1].to(device, non_blocking=True)  # [B, T, 2048]
            pk = F.linear(pe, ple_k_w).view(B, T, S, H)
            pv = F.linear(pe, ple_v_w)  # [B, T, H]
            pk_n = rms_norm_1p(pk, ple_nk)
            pq_n = rms_norm_1p(hyp, ple_nq)
            g_raw = (pk_n.float() * pq_n.float()).sum(dim=-1, keepdim=True) * (H**-0.5)
            g_mag = torch.sqrt(g_raw.abs().clamp(min=1e-6))
            g_signed = torch.where(g_raw > 0, g_mag, torch.where(g_raw < 0, -g_mag, torch.zeros_like(g_raw)))
            gv = (torch.sigmoid(g_signed) * pv.float().unsqueeze(2)).to(torch.bfloat16)  # [B, T, 4, H]
            gv_n = rms_norm_1p(gv, ple_nc).reshape(B, T, S * H).transpose(1, 2)  # [B, 8192, T]
            # Causal dilated depthwise conv1d: k=4, dilation=3 => left pad 9
            gv_pad = F.pad(gv_n, (9, 0))
            conv_out = F.silu(F.conv1d(gv_pad, ple_conv_w, groups=S * H, dilation=3).float())
            conv_out = conv_out.transpose(1, 2).view(B, T, S, H)
            hyp = (hyp.float() + gv.float() + conv_out).to(torch.bfloat16)

        # 2. Attention HC mixer
        attn_in, attn_inj = hc_mix_and_inject(hyp, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj)
        assert attn_inj is not None

        # 3. Attention block
        if layer_type == "linear_attention":
            qkv = F.linear(attn_in, gdn_qkv_w)  # [B, T, 8192]
            z = F.linear(attn_in, gdn_z_w).view(B, T, 32, 128)
            b_p = F.linear(attn_in, gdn_b_w)
            a_p = F.linear(attn_in, gdn_a_w)
            # Causal depthwise conv1d k=4 + SiLU
            qkv_c = F.pad(qkv.transpose(1, 2), (3, 0))
            qkv_c = F.silu(F.conv1d(qkv_c, gdn_conv_w, groups=8192).float()).transpose(1, 2).to(torch.bfloat16)
            rec = gdn_chunkwise_wy(qkv_c, b_p, a_p, gdn_alog, gdn_dt, chunk_size=64)  # [B, T, 32, 128]
            # Gated RMSNorm (weight is 1-initialized, NOT +1; gate activation is sigmoid!)
            rf = rec.float()
            inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + QWEN4_EPS)
            normed = (rf * inv_rms).to(torch.bfloat16).float()
            scaled = (gdn_norm_w.float() * normed).to(torch.bfloat16).float()
            gated = (scaled * torch.sigmoid(z.float())).to(torch.bfloat16).reshape(B, T, 4096)
            attn_out = F.linear(gated, gdn_out_w)  # [B, T, 2048]
        else:
            q_full = F.linear(attn_in, qsa_q_w).view(B, T, 16, 512)
            q = q_full[..., :256]
            gate = q_full[..., 256:]  # [B, T, 16, 256]
            k = F.linear(attn_in, qsa_k_w).view(B, T, 2, 256)
            v = F.linear(attn_in, qsa_v_w).view(B, T, 2, 256)
            q = rms_norm_1p(q, qsa_qn)
            k = rms_norm_1p(k, qsa_kn)
            q = apply_partial_rope_64(q.transpose(1, 2))  # [B, 16, T, 256]
            k = apply_partial_rope_64(k.transpose(1, 2))  # [B, 2, T, 256]
            v = v.transpose(1, 2)  # [B, 2, T, 256]
            # GQA 16Q / 2KV, T <= 2048 -> exact dense causal attention
            k_rep = k.repeat_interleave(8, dim=1)
            v_rep = v.repeat_interleave(8, dim=1)
            ao = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)  # [B, 16, T, 256]
            ao = (ao.transpose(1, 2).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
            attn_out = F.linear(ao.reshape(B, T, 4096), qsa_o_w)

        # Inject attention residual
        hyp = (hyp.float() + attn_inj.unsqueeze(-1) * attn_out.float().unsqueeze(2)).to(torch.bfloat16)
        hyper_cpu[b0:b1] = hyp.cpu()

        # 4. MLP HC mixer + router + shared expert
        mlp_in, mlp_inj = hc_mix_and_inject(hyp, mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inj)
        assert mlp_inj is not None

        x_flat = mlp_in.reshape(B * T, H)
        r_logits = F.linear(x_flat, router_w).float()
        r_probs = F.softmax(r_logits, dim=-1)
        tw, ti = torch.topk(r_probs, k=8, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)

        sh_g = F.linear(x_flat, sh_gate_w)
        sh_u = F.linear(x_flat, sh_up_w)
        sh_act = (F.silu(sh_g.float()) * sh_u.float()).to(torch.bfloat16)
        sh_d = F.linear(sh_act, sh_down_w)
        sh_gate = torch.sigmoid(F.linear(x_flat, sh_exp_gate_w).float())
        sh_out = (sh_gate * sh_d.float()).to(torch.bfloat16).view(B, T, H)

        mlp_in_cpu[b0:b1] = mlp_in.cpu()
        mlp_inj_cpu[b0:b1] = mlp_inj.cpu()
        shared_out_cpu[b0:b1] = sh_out.cpu()
        t_start = b0 * T
        t_end = b1 * T
        topk_ids_cpu[t_start:t_end] = ti.to(torch.int32).cpu()
        topk_w_cpu[t_start:t_end] = tw.cpu()

        # Accumulate per-expert H_in on GPU for this micro-batch, then add to CPU H_in_cpu.
        # Sort by expert to avoid scatter overhead.
        ti_flat = ti.reshape(-1)  # [BT*8]
        tok_idx = torch.arange(B * T, device=device).repeat_interleave(8)
        order = torch.argsort(ti_flat)
        e_sorted = ti_flat[order]
        tok_sorted = tok_idx[order]
        uniq_e, cnts = torch.unique_consecutive(e_sorted, return_counts=True)
        offsets = torch.cumsum(cnts, dim=0)
        prev = 0
        for e_id_t, end_t in zip(uniq_e.tolist(), offsets.tolist(), strict=True):
            xe = x_flat[tok_sorted[prev:end_t]].float()  # [n_e, 2048]
            H_in_cpu[e_id_t] += torch.matmul(xe.T, xe).cpu()
            counts_cpu[e_id_t] += end_t - prev
            prev = end_t

    return mlp_in_cpu, mlp_inj_cpu, shared_out_cpu, topk_ids_cpu, topk_w_cpu, H_in_cpu, counts_cpu


# ---------------------------------------------------------------------------
# End-to-End BF16 Forward Verification (1-prompt sanity test)
# ---------------------------------------------------------------------------

def verify_bf16_prompt(
    bf16_idx: HfBf16Index,
    ple_reuse_dir: Path,
    tokenizer_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
) -> None:
    """Streams all 40 BF16 layers on a short prompt and checks top-5 next tokens."""
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    tok = Tokenizer.from_file(str(tokenizer_path))
    prompt = "The capital of France is"
    ids = tok.encode(prompt, add_special_tokens=False).ids
    print(f"[verify-bf16] prompt={prompt!r} -> ids={ids}", flush=True)
    tok_t = torch.tensor([ids], dtype=torch.int64)  # [1, T]

    emb_w = bf16_idx.load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    emb = emb_w[tok_t]  # [1, T, 2048]
    del emb_w
    hyper = emb.unsqueeze(2).repeat(1, 1, 4, 1).contiguous()  # [1, T, 4, 2048]

    # PLE gather for layer 1
    ple_meta_keys = [
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.layer_multipliers",
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_heads_vocab_sizes",
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_heads_offsets",
    ]
    ple_meta = bf16_idx.load_keys(ple_meta_keys)
    ple_embeds = run_ple_gather_cpu(
        tok_t,
        ple_reuse_dir,
        ple_meta[ple_meta_keys[0]],
        ple_meta[ple_meta_keys[1]],
        ple_meta[ple_meta_keys[2]],
    )

    layer_types = cfg["text_config"]["layer_types"]
    t0 = time.time()
    for l in range(40):
        prefix = f"model.language_model.layers.{l}."
        keys = [k for k in bf16_idx.keys_with_prefix(prefix) if ".ngram_embedding.shard_" not in k]
        lw = bf16_idx.load_keys(keys)
        mlp_in, mlp_inj, sh_out, ti, tw, _, _ = run_layer_attn_and_router(
            l, layer_types[l], hyper, ple_embeds if l == QWEN4_PLE_LAYER_IDX else None, lw, device, micro_batch=1
        )
        # Routed BF16 experts on GPU
        gu_all = lw[f"{prefix}mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
        dn_all = lw[f"{prefix}mlp.experts.down_proj"]  # [256, 2048, 512]
        T_len = len(ids)
        routed = torch.zeros((T_len, QWEN4_HIDDEN), device=device, dtype=torch.float32)
        x_g = mlp_in.view(T_len, QWEN4_HIDDEN).to(device)
        for pos in range(T_len):
            xp = x_g[pos : pos + 1]
            for slot in range(8):
                e = int(ti[pos, slot].item())
                w_e = float(tw[pos, slot].item())
                gu_e = gu_all[e].to(device)
                dn_e = dn_all[e].to(device)
                g_out = F.linear(xp, gu_e[:512])
                u_out = F.linear(xp, gu_e[512:])
                mid = (F.silu(g_out.float()) * u_out.float()).to(torch.bfloat16)
                routed[pos] += w_e * F.linear(mid, dn_e).float().squeeze(0)
        block_out = (sh_out.to(device).float() + routed.view(1, T_len, QWEN4_HIDDEN)).to(torch.bfloat16)
        hyper = (hyper.float() + mlp_inj.unsqueeze(-1) * block_out.cpu().float().unsqueeze(2)).to(torch.bfloat16)
        del lw, gu_all, dn_all
        if (l + 1) % 10 == 0:
            print(f"[verify-bf16] completed layer {l + 1}/40 ({time.time() - t0:.1f}s)", flush=True)

    # Final HC + lm_head
    fin_keys = [
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head.weight",
    ]
    fw = bf16_idx.load_keys(fin_keys)
    final_h, _ = hc_mix_and_inject(
        hyper.to(device),
        fw[fin_keys[0]].to(device),
        fw[fin_keys[1]].to(device),
        fw[fin_keys[2]].to(device),
        None,
    )
    logits = F.linear(final_h[0, -1:].float(), fw["lm_head.weight"].to(device).float()).squeeze(0)
    probs = F.softmax(logits, dim=-1)
    top_p, top_i = torch.topk(probs, k=5)
    print("[verify-bf16] Top-5 next-token predictions:", flush=True)
    for p_val, idx_val in zip(top_p.tolist(), top_i.tolist(), strict=True):
        print(f"  id={idx_val:7d}  prob={p_val:.4f}  text={tok.decode([idx_val])!r}", flush=True)


# ---------------------------------------------------------------------------
# Full 40-Layer Streaming GPTQ + Four-Over-Six NVFP4 Quantization
# ---------------------------------------------------------------------------

def run_gptq_quantization(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    bf16_idx = HfBf16Index(args.hf_repo, args.hf_cache_dir)
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    cfg_path = Path(
        hf_hub_download(repo_id=args.hf_repo, filename="config.json", cache_dir=str(args.hf_cache_dir))
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    layer_types: list[str] = cfg["text_config"]["layer_types"]

    tokenizer_path = args.reuse_ple_from / "tokenizer-compat" / "tokenizer.json"

    if args.verify_gdn:
        verify_gdn_chunkwise(device)
    if args.verify_bf16_prompt:
        verify_bf16_prompt(bf16_idx, args.reuse_ple_from, tokenizer_path, cfg, device)
        return

    # 1. Build/load strictly-train calibration token tensor [num_seqs, seq_len].
    calib_tokens = build_calibration_tokens(
        tokenizer_path=tokenizer_path,
        num_seqs=args.calib_seqs,
        seq_len=args.calib_seq_len,
        cache_path=args.calib_cache,
    )
    N_seq, T = calib_tokens.shape
    N_tok = N_seq * T

    # 2. Initialize ShardedSafetensorsWriter and reuse FP8 PLE shards (hardlink / symlink).
    args.output_dir.mkdir(parents=True, exist_ok=True)
    writer = qqc.ShardedSafetensorsWriter(args.output_dir)
    ple_prefix = f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_embedding"
    reused_ple_keys = qqc._reuse_fp8_ple_from_checkpoint(args.reuse_ple_from, writer, ple_prefix)

    # 3. Embed calibration tokens -> hyper_cpu [N_seq, T, 4, 2048] bf16, and write embed_tokens.
    print("[gptq] loading embed_tokens and initializing 4-stream hyper states...", flush=True)
    emb_w = bf16_idx.load_keys(["model.language_model.embed_tokens.weight"])["model.language_model.embed_tokens.weight"]
    writer.add("model.language_model.embed_tokens.weight", emb_w)
    hyper_cpu = emb_w[calib_tokens].unsqueeze(2).repeat(1, 1, 4, 1).contiguous()
    del emb_w
    gc.collect()

    # 4. Precompute PLE gathers on CPU for layer 1.
    ple_meta_keys = [
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.layer_multipliers",
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_heads_vocab_sizes",
        f"model.language_model.layers.{QWEN4_PLE_LAYER_IDX}.ple.ple_embedding.ngram_heads_offsets",
    ]
    ple_meta = bf16_idx.load_keys(ple_meta_keys)
    print("[gptq] gathering FP8 PLE n-gram embeddings for calibration tokens...", flush=True)
    ple_embeds_cpu = run_ple_gather_cpu(
        calib_tokens,
        args.reuse_ple_from,
        ple_meta[ple_meta_keys[0]],
        ple_meta[ple_meta_keys[1]],
        ple_meta[ple_meta_keys[2]],
    )
    del ple_meta
    gc.collect()

    # 5. Stream layers 0..39: calibrate -> GPTQ gate/up -> compute post-quant SwiGLU -> GPTQ down -> propagate.
    total_gptq_experts = 0
    total_fallback_experts = 0
    for l in range(40):
        tl = time.time()
        prefix = f"model.language_model.layers.{l}."
        layer_keys = [k for k in bf16_idx.keys_with_prefix(prefix) if k not in reused_ple_keys]
        lw = bf16_idx.load_keys(layer_keys)

        # Write all non-routed-expert tensors for this layer verbatim in BF16.
        gu_key = f"{prefix}mlp.experts.gate_up_proj"
        dn_key = f"{prefix}mlp.experts.down_proj"
        for k, tensor in lw.items():
            if k not in (gu_key, dn_key):
                writer.add(k, tensor)

        # Pass 1: Attention + Router + H_in[256, 2048, 2048]
        mlp_in_cpu, mlp_inj_cpu, sh_out_cpu, ti_cpu, tw_cpu, H_in_cpu, counts_cpu = run_layer_attn_and_router(
            layer_idx=l,
            layer_type=layer_types[l],
            hyper_cpu=hyper_cpu,
            ple_embeds_cpu=ple_embeds_cpu if l == QWEN4_PLE_LAYER_IDX else None,
            lw=lw,
            device=device,
            micro_batch=args.micro_batch,
        )
        if l == QWEN4_PLE_LAYER_IDX:
            del ple_embeds_cpu  # no longer needed after layer 1!

        # Pre-index tokens per expert for fast Pass 2 SwiGLU + propagation.
        ti_flat = ti_cpu.reshape(-1)
        tw_flat = tw_cpu.reshape(-1)
        tok_idx_flat = torch.arange(N_tok, dtype=torch.int64).repeat_interleave(8)
        order = torch.argsort(ti_flat, stable=True)
        e_sorted = ti_flat[order]
        tok_sorted = tok_idx_flat[order]
        w_sorted = tw_flat[order]
        # Compute start/end slice for each expert 0..255
        e_counts = torch.bincount(e_sorted.to(torch.int64), minlength=256)
        e_ends = torch.cumsum(e_counts, dim=0)
        e_starts = e_ends - e_counts

        gu_all = lw.pop(gu_key)  # [256, 1024, 2048] bf16
        dn_all = lw.pop(dn_key)  # [256, 2048, 512] bf16
        del lw

        mlp_in_flat = mlp_in_cpu.view(N_tok, QWEN4_HIDDEN)
        routed_out_flat = torch.zeros((N_tok, QWEN4_HIDDEN), dtype=torch.float32)

        layer_gptq = 0
        layer_fb = 0
        for e in range(256):
            cnt = int(counts_cpu[e].item())
            w_gate = gu_all[e, :512].to(device)  # [512, 2048]
            w_up = gu_all[e, 512:].to(device)  # [512, 2048]
            w_down = dn_all[e].to(device)  # [2048, 512]

            U_in = None
            if cnt >= args.min_expert_tokens:
                H_e = (H_in_cpu[e] / float(cnt)).to(device)
                U_in = compute_h_inv_upper(H_e, damp_frac=args.damp)
                del H_e

            if U_in is not None:
                gs2_val = max(float(w_gate.abs().max().item()) / (6.0 * 448.0), 1e-12)
                us2_val = max(float(w_up.abs().max().item()) / (6.0 * 448.0), 1e-12)
                s2_gu = torch.empty((1024, 1), device=device, dtype=torch.float32)
                s2_gu[:512] = gs2_val
                s2_gu[512:] = us2_val
                gu_w_p, gu_s_p, _, w_gu_q = quantize_nvfp4_gptq_4o6(
                    torch.cat([w_gate, w_up], dim=0),
                    U_in,
                    four_over_six=True,
                    alpha_steps=args.alpha_steps,
                    s2_per_row=s2_gu,
                )
                gw_p, uw_p = gu_w_p[:512].contiguous(), gu_w_p[512:].contiguous()
                gs_p, us_p = gu_s_p[:512].contiguous(), gu_s_p[512:].contiguous()
                gs2_p = torch.tensor(gs2_val, dtype=torch.float32)
                us2_p = torch.tensor(us2_val, dtype=torch.float32)
                w_gate_q, w_up_q = w_gu_q[:512], w_gu_q[512:]
                del U_in, gu_w_p, gu_s_p, w_gu_q
                layer_gptq += 1
            else:
                # Data-free Four-Over-Six + MSE fallback for ultra-rare experts.
                gw_p, gs_p, gs2_p = qqc._e2m1_quantize_nvfp4_w4a16_batch(
                    w_gate.unsqueeze(0), mse_grid_steps=11, four_over_six=True
                )
                uw_p, us_p, us2_p = qqc._e2m1_quantize_nvfp4_w4a16_batch(
                    w_up.unsqueeze(0), mse_grid_steps=11, four_over_six=True
                )
                gw_p, gs_p, gs2_p = gw_p[0], gs_p[0], gs2_p[0]
                uw_p, us_p, us2_p = uw_p[0], us_p[0], us2_p[0]
                w_gate_q = w_gate
                w_up_q = w_up
                layer_fb += 1

            # Pass 2 for expert e: compute post-quantized SwiGLU activations M_e & H_mid_e!
            s0 = int(e_starts[e].item())
            s1 = int(e_ends[e].item())
            n_e = s1 - s0
            U_mid = None
            M_e = None
            toks_e = None
            ws_e = None
            if n_e > 0:
                toks_e = tok_sorted[s0:s1]
                ws_e = w_sorted[s0:s1].to(device)
                X_e = mlp_in_flat[toks_e].to(device)  # [n_e, 2048] bf16
                g_act = F.linear(X_e, w_gate_q)
                u_act = F.linear(X_e, w_up_q)
                M_e = (F.silu(g_act.float()) * u_act.float()).to(torch.bfloat16)  # [n_e, 512]
                del X_e, g_act, u_act
                if n_e >= args.min_expert_tokens:
                    Mf = M_e.float()
                    H_mid = torch.matmul(Mf.T, Mf) / float(n_e)  # [512, 512]
                    U_mid = compute_h_inv_upper(H_mid, damp_frac=args.damp)
                    del Mf, H_mid

            if U_mid is not None:
                dw_p, ds_p, ds2_p, w_down_q = quantize_nvfp4_gptq_4o6(
                    w_down, U_mid, four_over_six=True, alpha_steps=args.alpha_steps
                )
                del U_mid
            else:
                dw_p, ds_p, ds2_p = qqc._e2m1_quantize_nvfp4_w4a16_batch(
                    w_down.unsqueeze(0), mse_grid_steps=11, four_over_six=True
                )
                dw_p, ds_p, ds2_p = dw_p[0], ds_p[0], ds2_p[0]
                w_down_q = w_down

            # Propagate quantized expert output into routed_out_flat for layer l+1 calibration!
            if M_e is not None and toks_e is not None and ws_e is not None:
                Y_e = F.linear(M_e, w_down_q).float() * ws_e.unsqueeze(-1)  # [n_e, 2048]
                routed_out_flat.index_add_(0, toks_e, Y_e.cpu())
                del M_e, Y_e

            # Emit Siphon-native NVFP4 tensors for expert e.
            ep = f"{prefix}mlp.experts.{e}"
            writer.add(f"{ep}.gate_proj.weight", gw_p.cpu())
            writer.add(f"{ep}.gate_proj.weight_scale", gs_p.cpu())
            writer.add(f"{ep}.gate_proj.weight_scale_2", gs2_p.cpu())
            writer.add(f"{ep}.up_proj.weight", uw_p.cpu())
            writer.add(f"{ep}.up_proj.weight_scale", us_p.cpu())
            writer.add(f"{ep}.up_proj.weight_scale_2", us2_p.cpu())
            writer.add(f"{ep}.down_proj.weight", dw_p.cpu())
            writer.add(f"{ep}.down_proj.weight_scale", ds_p.cpu())
            writer.add(f"{ep}.down_proj.weight_scale_2", ds2_p.cpu())

        # Propagate MLP residual into hyper_cpu for layer l + 1!
        block_out = (sh_out_cpu.float() + routed_out_flat.view(N_seq, T, QWEN4_HIDDEN)).to(torch.bfloat16)
        hyper_cpu = (hyper_cpu.float() + mlp_inj_cpu.unsqueeze(-1) * block_out.float().unsqueeze(2)).to(
            torch.bfloat16
        )

        total_gptq_experts += layer_gptq
        total_fallback_experts += layer_fb
        min_c = int(counts_cpu.min().item())
        med_c = int(counts_cpu.median().item())
        print(
            f"[gptq] layer {l:02d}/39 ({layer_types[l][:6]}) done in {time.time() - tl:.1f}s | "
            f"gptq={layer_gptq}/256 fb={layer_fb} | tokens/expert min={min_c} med={med_c} | "
            f"elapsed={time.time() - t_start:.1f}s",
            flush=True,
        )
        del gu_all, dn_all, H_in_cpu, mlp_in_cpu, mlp_inj_cpu, sh_out_cpu, routed_out_flat, block_out
        gc.collect()
        torch.cuda.empty_cache()

    # 6. Write remaining non-layer weights (final_hc, lm_head, mtp.*, vision if any excluded? keep all non-layer!)
    print("[gptq] writing remaining non-layer weights (final_hc, lm_head, mtp, etc.)...", flush=True)
    remaining_keys = [
        k
        for k in bf16_idx.weight_map
        if not k.startswith("model.language_model.layers.")
        and k != "model.language_model.embed_tokens.weight"
        and k not in reused_ple_keys
        and (args.keep_mtp or not k.startswith("mtp."))
    ]
    by_shard: dict[str, list[str]] = {}
    for k in remaining_keys:
        by_shard.setdefault(bf16_idx.weight_map[k], []).append(k)
    for sname, skeys in sorted(by_shard.items()):
        with safe_open(str(bf16_idx.shard_path(sname)), framework="pt", device="cpu") as f:
            for k in skeys:
                writer.add(k, f.get_tensor(k))

    n_shards, total_bytes = writer.finalize()

    # 7. Copy full standard Qwen 4 HF metadata + tokenizer-compat + hardlink PLE shards.
    extra_hf_files = [
        "LICENSE",
        "README-tokenizer.md",
        "config.json",
        "configuration.json",
        "encoding_qwen4.py",
        "generation_config.json",
        "preprocessor_config.json",
        "processing_qwen4.py",
        "processor_config.json",
        "qwen4_detector.py",
        "tiktoken.model",
        "tokenization_qwen4.py",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
    ]
    for fname in extra_hf_files:
        try:
            src = hf_hub_download(repo_id=args.hf_repo, filename=fname, cache_dir=str(args.hf_cache_dir))
            shutil.copy2(src, args.output_dir / fname)
        except Exception:
            continue
    tok_compat_src = args.reuse_ple_from / "tokenizer-compat"
    if tok_compat_src.is_dir():
        shutil.copytree(tok_compat_src, args.output_dir / "tokenizer-compat", dirs_exist_ok=True)
    # Convert PLE symlinks to hard links (0 extra disk space, regular files for HF upload).
    for p in sorted(args.output_dir.glob("ple-fp8-reuse-*.safetensors")):
        if p.is_symlink():
            target = p.resolve()
            p.unlink()
            os.link(target, p)
    for p in sorted(args.output_dir.glob("model-*.safetensors")):
        p.chmod(0o644)

    hf_quant_cfg = {
        "producer": {"name": "siphon-gptq-4o6", "version": "2.0"},
        "quantization": {
            "quant_algo": "NVFP4_W4A16_GPTQ_4O6",
            "group_size": 16,
            "four_over_six": True,
            "gptq_damp": args.damp,
            "calib_tokens": N_tok,
        },
    }
    (args.output_dir / "hf_quant_config.json").write_text(
        json.dumps(hf_quant_cfg, indent=2) + "\n", encoding="utf-8"
    )
    recipe_meta = {
        "schema_version": 3,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": args.hf_repo,
        "backend": "gptq_4o6_streaming",
        "calib_seqs": N_seq,
        "calib_seq_len": T,
        "calib_tokens": N_tok,
        "gptq_damp": args.damp,
        "alpha_steps": args.alpha_steps,
        "gptq_experts": total_gptq_experts,
        "fallback_experts": total_fallback_experts,
        "reused_ple_from": str(args.reuse_ple_from),
        "keep_mtp": args.keep_mtp,
    }
    (args.output_dir / "custom_quant_recipe.json").write_text(
        json.dumps(recipe_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[done] GPTQ+4o6 finished in {time.time() - t_start:.1f}s -> {args.output_dir} "
        f"({total_bytes / (1024**3):.2f} GiB across {n_shards} shards; "
        f"gptq={total_gptq_experts}, fallback={total_fallback_experts})",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Streaming GPTQ + Four-Over-Six NVFP4 quantizer for Qwen4-35B-A3B.")
    p.add_argument("--hf-repo", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--hf-cache-dir", type=Path, required=True)
    p.add_argument("--reuse-ple-from", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--calib-seqs", type=int, default=192)
    p.add_argument("--calib-seq-len", type=int, default=512)
    p.add_argument("--calib-cache", type=Path, default=Path("/home/agent/eval_corpora/gptq_calib_train_192x512.pt"))
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--alpha-steps", type=int, default=7)
    p.add_argument("--min-expert-tokens", type=int, default=32)
    p.add_argument("--drop-mtp", dest="keep_mtp", action="store_false", default=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--verify-gdn", action="store_true", help="Run chunkwise WY GDN unit test.")
    p.add_argument(
        "--verify-bf16-prompt",
        action="store_true",
        help="Verify 40-layer BF16 forward pass on 'The capital of France is' and exit.",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    run_gptq_quantization(parse_args())
