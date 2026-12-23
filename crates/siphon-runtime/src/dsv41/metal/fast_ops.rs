//! High-throughput Apple Silicon Metal compute kernels for DeepSeek-V4.1 hot paths:
//!
//! 1. `dsv41_moe_router_topk_csr_f32`: 256-thread parallel SIMD router scoring + top-K selection
//!    with fused `T == 1` bit-exact CSR emission (eliminates serial `tid==0` 384x6 scan and
//!    skips the separate CSR dispatch + barrier at `T == 1`).
//! 2. `dsv41_moe_csr_group_u32`: 256-thread parallel prefix-sum CSR grouping (`T > 1`, `E <= 512`),
//!    plus `dsv41_moe_csr_group_budget_u32` for `MoE-Spec` verification-time expert budgeting
//!    and compact CSR grouping (`2 <= T <= 12`, `E <= 512`, zero CPU sync).
//! 3. `dsv41_mhc_pre_rmsnorm_bf16`: 1024-thread single-pass register-cached vectorized `bfloat4`
//!    mHC pre-collapse + RMSNorm (`hc == 4`, `dim <= 8192`).
//! 4. `dsv41_indexer_score_hd128_bf16`: zero-barrier 4-SG vectorized `bfloat4` indexer scorer
//!    (`head_dim == 128`, 1 KV row per SG with `k` cached in registers across all 32 Q heads).
//! 5. `dsv41_topk_f32_i32_fast`: zero-bitonic-sort fast path when `len <= top_k` + parallel
//!    descending prefix-sum 3-pass radix top-K when `len > top_k`.
//! 6. `dsv41_sparse_kv_attn_4q_nvfp4_hd512`: 4-Q-head TG-shared NVFP4 direct attention (`hd == 512`,
//!    4x KV load & dequant reuse via `threadgroup half s_kv[4][512]` + `E2M1_PAIR_H2` LUT).

use anyhow::Result;
use siphon_kernels::LaminarSparseKvAttnNvfp4M4Params;

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const FAST_OPS_MSL: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline uint fast_float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ---------------------------------------------------------------------------
// 1. Parallel SIMD MoE Router Top-K (+ fused bit-exact T==1 CSR emission)
// ---------------------------------------------------------------------------
struct FastRouterTopkCsrParams {
    uint n_tokens;
    uint num_experts;
    uint top_k;
    uint scoring_mode;
    uint has_bias;
    uint renorm;
    float routed_scaling_factor;
    uint emit_csr_t1;
};

kernel void dsv41_moe_router_topk_csr_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    device uint* unique_expert_ids [[buffer(4)]],
    device uint* csr_offsets [[buffer(5)]],
    device uint* sorted_tok_slot [[buffer(6)]],
    device uint* num_unique_out [[buffer(7)]],
    constant FastRouterTopkCsrParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tok = tgid;
    if (tok >= p.n_tokens) return;
    constexpr float NEG_INF = -3.4028234663852886e38f;
    threadgroup float s_sg_v[8];
    threadgroup uint s_sg_e[8];
    threadgroup uint s_best_e;
    threadgroup float s_best_w;
    threadgroup uint s_picked_e[32];
    threadgroup float s_picked_w[32];

    ulong row_base = ulong(tok) * ulong(p.num_experts);
    uint e0 = tid;
    uint e1 = tid + 256u;
    bool ok0 = (e0 < p.num_experts);
    bool ok1 = (e1 < p.num_experts);

    float l0 = ok0 ? logits[row_base + ulong(e0)] : NEG_INF;
    float l1 = ok1 ? logits[row_base + ulong(e1)] : NEG_INF;
    float sc0 = 0.0f;
    float sc1 = 0.0f;

    if (p.scoring_mode == 0u) {
        float lmax = max(l0, l1);
        float sg_m = simd_max(lmax);
        if (lane == 0u) s_sg_v[sg] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_sg_v[lane] : NEG_INF;
            m = simd_max(m);
            if (lane == 0u) s_sg_v[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_sg_v[0];
        sc0 = ok0 ? exp(l0 - row_max) : 0.0f;
        sc1 = ok1 ? exp(l1 - row_max) : 0.0f;
        float sg_s = simd_sum(sc0 + sc1);
        if (lane == 0u) s_sg_v[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < 8u) ? s_sg_v[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) s_sg_v[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = 1.0f / (s_sg_v[0] + 9.999999682655225e-21f);
        sc0 *= inv_s;
        sc1 *= inv_s;
    } else if (p.scoring_mode == 1u) {
        sc0 = ok0 ? fast_sigmoid_f32(l0) : 0.0f;
        sc1 = ok1 ? fast_sigmoid_f32(l1) : 0.0f;
    } else {
        float sp0 = (l0 > 20.0f) ? l0 : log(1.0f + exp(l0));
        float sp1 = (l1 > 20.0f) ? l1 : log(1.0f + exp(l1));
        sc0 = ok0 ? sqrt(max(sp0, 0.0f)) : 0.0f;
        sc1 = ok1 ? sqrt(max(sp1, 0.0f)) : 0.0f;
    }

    float sel0 = ok0 ? (sc0 + ((p.has_bias != 0u) ? bias[ulong(e0)] : 0.0f)) : NEG_INF;
    float sel1 = ok1 ? (sc1 + ((p.has_bias != 0u) ? bias[ulong(e1)] : 0.0f)) : NEG_INF;

    for (uint k = 0u; k < p.top_k; ++k) {
        bool pick0 = (sel0 >= sel1);
        float lv = pick0 ? sel0 : sel1;
        uint le = pick0 ? e0 : e1;
        float sg_max = simd_max(lv);
        uint sg_e = simd_min((lv == sg_max) ? le : 0xffffffffu);
        if (lane == 0u) {
            s_sg_v[sg] = sg_max;
            s_sg_e[sg] = sg_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? s_sg_v[lane] : NEG_INF;
            uint ge = (lane < 8u) ? s_sg_e[lane] : 0xffffffffu;
            float best_v = simd_max(gv);
            uint best_e = simd_min((gv == best_v) ? ge : 0xffffffffu);
            if (lane == 0u) {
                s_best_e = best_e;
                s_picked_e[k] = best_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint be = s_best_e;
        if (ok0 && e0 == be) {
            s_best_w = sc0;
            sel0 = NEG_INF;
        } else if (ok1 && e1 == be) {
            s_best_w = sc1;
            sel1 = NEG_INF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            s_picked_w[k] = s_best_w;
        }
    }

    // Normalize and store topk_ids / topk_weights (+ bit-exact sorted CSR when T == 1).
    if (sg == 0u) {
        float w = (lane < p.top_k) ? s_picked_w[lane] : 0.0f;
        float w_sum = simd_sum(w);
        float scale = (p.renorm != 0u)
            ? (p.routed_scaling_factor / (w_sum + 9.999999682655225e-21f))
            : p.routed_scaling_factor;
        ulong out_base = ulong(tok) * ulong(p.top_k);
        if (lane < p.top_k) {
            topk_ids[out_base + ulong(lane)] = s_picked_e[lane];
            topk_weights[out_base + ulong(lane)] = w * scale;
        }
        if (p.emit_csr_t1 != 0u && tok == 0u) {
            // Sort (expert_id, slot) ascending by expert_id so CSR is 100% bit-exact with csr_group!
            if (lane == 0u) {
                uint se[32];
                uint ss[32];
                for (uint i = 0u; i < p.top_k; ++i) {
                    uint ke = s_picked_e[i];
                    uint ks = i;
                    uint j = i;
                    while (j > 0u && se[j - 1u] > ke) {
                        se[j] = se[j - 1u];
                        ss[j] = ss[j - 1u];
                        j -= 1u;
                    }
                    se[j] = ke;
                    ss[j] = ks;
                }
                for (uint i = 0u; i < p.top_k; ++i) {
                    unique_expert_ids[i] = se[i];
                    csr_offsets[i] = i;
                    sorted_tok_slot[i] = ss[i];
                }
                csr_offsets[p.top_k] = p.top_k;
                num_unique_out[0] = p.top_k;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Parallel Prefix-Sum CSR Grouping (T > 1, num_experts <= 512)
// ---------------------------------------------------------------------------
struct FastCsrGroupParams {
    uint total_slots;
    uint num_experts;
};

kernel void dsv41_moe_csr_group_u32(
    device const uint* topk_ids [[buffer(0)]],
    device uint* unique_expert_ids [[buffer(1)]],
    device uint* csr_offsets [[buffer(2)]],
    device uint* sorted_tok_slot [[buffer(3)]],
    device uint* num_unique_out [[buffer(4)]],
    constant FastCsrGroupParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint s_counts[512];
    threadgroup atomic_uint s_offsets[512];
    threadgroup uint s_sg_u[8];
    threadgroup uint s_sg_o[8];
    threadgroup uint s_num_u;

    uint n_exp = min(p.num_experts, 512u);
    atomic_store_explicit(&s_counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s_counts[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&s_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel exclusive prefix sum over experts 0..512 (2 consecutive experts per thread).
    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint c0 = (e0 < n_exp) ? atomic_load_explicit(&s_counts[e0], memory_order_relaxed) : 0u;
    uint c1 = (e1 < n_exp) ? atomic_load_explicit(&s_counts[e1], memory_order_relaxed) : 0u;
    uint u0 = (c0 > 0u) ? 1u : 0u;
    uint u1 = (c1 > 0u) ? 1u : 0u;
    uint u_sum = u0 + u1;
    uint o_sum = c0 + c1;

    uint u_pref = simd_prefix_exclusive_sum(u_sum);
    uint o_pref = simd_prefix_exclusive_sum(o_sum);
    if (lane == 31u) {
        s_sg_u[sg] = u_pref + u_sum;
        s_sg_o[sg] = o_pref + o_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint su = (lane < 8u) ? s_sg_u[lane] : 0u;
        uint so = (lane < 8u) ? s_sg_o[lane] : 0u;
        uint su_p = simd_prefix_exclusive_sum(su);
        uint so_p = simd_prefix_exclusive_sum(so);
        if (lane < 8u) {
            s_sg_u[lane] = su_p;
            s_sg_o[lane] = so_p;
        }
        if (lane == 7u) {
            uint tot_u = su_p + su;
            uint tot_o = so_p + so;
            csr_offsets[tot_u] = tot_o;
            num_unique_out[0] = tot_u;
            s_num_u = tot_u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint u_base = s_sg_u[sg] + u_pref;
    uint o_base = s_sg_o[sg] + o_pref;
    if (c0 > 0u) {
        unique_expert_ids[u_base] = e0;
        csr_offsets[u_base] = o_base;
        atomic_store_explicit(&s_offsets[e0], o_base, memory_order_relaxed);
    }
    if (c1 > 0u) {
        unique_expert_ids[u_base + u0] = e1;
        csr_offsets[u_base + u0] = o_base + c0;
        atomic_store_explicit(&s_offsets[e1], o_base + c0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel scatter + per-expert sort for 100% determinism across any total_slots!
    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) {
            uint pos = atomic_fetch_add_explicit(&s_offsets[e], 1u, memory_order_relaxed);
            sorted_tok_slot[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint nu = s_num_u;
    for (uint u = tid; u < nu; u += 256u) {
        uint lo = csr_offsets[u];
        uint hi = csr_offsets[u + 1u];
        for (uint a = lo + 1u; a < hi; ++a) {
            uint key = sorted_tok_slot[a];
            uint b = a;
            while (b > lo && sorted_tok_slot[b - 1u] > key) {
                sorted_tok_slot[b] = sorted_tok_slot[b - 1u];
                b -= 1u;
            }
            sorted_tok_slot[b] = key;
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. MoE-Spec Verification-Time Expert Budgeting + Compact CSR Grouping
//     (2 <= seq_len <= 12, num_experts <= 512, seq_len * top_k <= 512; ZERO CPU sync)
// ---------------------------------------------------------------------------
struct FastCsrGroupBudgetParams {
    uint seq_len;
    uint top_k;
    uint num_experts;
    uint budget;
    uint renorm;
};

kernel void dsv41_moe_csr_group_budget_u32(
    device const uint* topk_ids [[buffer(0)]],
    device float* topk_weights [[buffer(1)]],
    device uint* unique_expert_ids [[buffer(2)]],
    device uint* csr_offsets [[buffer(3)]],
    device uint* sorted_tok_slot [[buffer(4)]],
    device uint* num_unique_out [[buffer(5)]],
    constant FastCsrGroupBudgetParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint s_counts[512];
    threadgroup atomic_uint s_offsets[512];
    threadgroup uint s_ids[512];
    threadgroup float s_wts[512];
    threadgroup uchar s_pinned[512];
    threadgroup uchar s_keep[512];
    threadgroup uint s_sg_u[8];
    threadgroup uint s_sg_o[8];
    threadgroup float s_sg_max_w[8];
    threadgroup uint s_sg_max_e[8];
    threadgroup uint s_num_u;
    threadgroup uint s_n_pinned;
    threadgroup uint s_need_prune;
    threadgroup uint s_winner;
    threadgroup uint s_tot_o;

    uint n_exp = min(p.num_experts, 512u);
    uint total_slots = min(p.seq_len * p.top_k, 512u);
    uint eff_budget = max(p.budget, p.top_k);

    atomic_store_explicit(&s_counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s_counts[tid + 256u], 0u, memory_order_relaxed);
    s_pinned[tid] = 0u;
    s_pinned[tid + 256u] = 0u;
    s_keep[tid] = 0u;
    s_keep[tid + 256u] = 0u;
    for (uint i = tid; i < total_slots; i += 256u) {
        s_ids[i] = topk_ids[i];
        s_wts[i] = topk_weights[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Count slots per expert and unconditionally pin 100% of anchor token 0's experts.
    for (uint i = tid; i < total_slots; i += 256u) {
        uint e = s_ids[i];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&s_counts[e], 1u, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        uint lim = min(p.top_k, total_slots);
        for (uint s = 0u; s < lim; ++s) {
            uint e = s_ids[s];
            if (e < n_exp) {
                s_pinned[e] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Count total unique experts and pinned experts.
    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint c0 = (e0 < n_exp) ? atomic_load_explicit(&s_counts[e0], memory_order_relaxed) : 0u;
    uint c1 = (e1 < n_exp) ? atomic_load_explicit(&s_counts[e1], memory_order_relaxed) : 0u;
    uint p0 = (e0 < n_exp) ? uint(s_pinned[e0]) : 0u;
    uint p1 = (e1 < n_exp) ? uint(s_pinned[e1]) : 0u;
    uint u_local = ((c0 > 0u) ? 1u : 0u) + ((c1 > 0u) ? 1u : 0u);
    uint p_local = p0 + p1;

    uint sg_u = simd_sum(u_local);
    uint sg_p = simd_sum(p_local);
    if (lane == 0u) {
        s_sg_u[sg] = sg_u;
        s_sg_o[sg] = sg_p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint vu = (lane < 8u) ? s_sg_u[lane] : 0u;
        uint vp = (lane < 8u) ? s_sg_o[lane] : 0u;
        uint tot_u = simd_sum(vu);
        uint tot_p = simd_sum(vp);
        if (lane == 0u) {
            s_num_u = tot_u;
            s_n_pinned = tot_p;
            s_need_prune = (tot_u > eff_budget) ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. When over budget, aggregate routing weights per non-pinned expert and greedily pick the
    //    top `(eff_budget - n_pinned)` experts (deterministic tie-break: smaller expert ID).
    uint need_prune = s_need_prune;
    if (need_prune != 0u) {
        if (e0 < n_exp && p0 != 0u) {
            s_keep[e0] = 1u;
        }
        if (e1 < n_exp && p1 != 0u) {
            s_keep[e1] = 1u;
        }
        bool cand0 = (c0 > 0u && p0 == 0u);
        bool cand1 = (c1 > 0u && p1 == 0u);
        float agg0 = 0.0f;
        float agg1 = 0.0f;
        if (cand0) {
            for (uint i = 0u; i < total_slots; ++i) {
                if (s_ids[i] == e0) {
                    agg0 += s_wts[i];
                }
            }
        }
        if (cand1) {
            for (uint i = 0u; i < total_slots; ++i) {
                if (s_ids[i] == e1) {
                    agg1 += s_wts[i];
                }
            }
        }

        uint extra_keep = (eff_budget > s_n_pinned) ? (eff_budget - s_n_pinned) : 0u;
        for (uint k = 0u; k < extra_keep; ++k) {
            float best_w = 0.0f;
            uint best_e = 0xFFFFFFFFu;
            if (cand0) {
                best_w = agg0;
                best_e = e0;
            }
            if (cand1) {
                if (best_e == 0xFFFFFFFFu || agg1 > best_w || (agg1 == best_w && e1 < best_e)) {
                    best_w = agg1;
                    best_e = e1;
                }
            }
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                float ow = simd_shuffle_down(best_w, delta);
                uint oe = simd_shuffle_down(best_e, delta);
                if (oe != 0xFFFFFFFFu && (best_e == 0xFFFFFFFFu || ow > best_w || (ow == best_w && oe < best_e))) {
                    best_w = ow;
                    best_e = oe;
                }
            }
            if (lane == 0u) {
                s_sg_max_w[sg] = best_w;
                s_sg_max_e[sg] = best_e;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float gw = (lane < 8u) ? s_sg_max_w[lane] : 0.0f;
                uint ge = (lane < 8u) ? s_sg_max_e[lane] : 0xFFFFFFFFu;
                for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
                    float ow = simd_shuffle_down(gw, delta);
                    uint oe = simd_shuffle_down(ge, delta);
                    if (oe != 0xFFFFFFFFu && (ge == 0xFFFFFFFFu || ow > gw || (ow == gw && oe < ge))) {
                        gw = ow;
                        ge = oe;
                    }
                }
                if (lane == 0u) {
                    s_winner = ge;
                    if (ge < n_exp) {
                        s_keep[ge] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint winner = s_winner;
            if (winner == 0xFFFFFFFFu) {
                break;
            }
            if (winner == e0) {
                cand0 = false;
            }
            if (winner == e1) {
                cand1 = false;
            }
        }
        // Ensure all pinned/selected `s_keep` writes are visible even when `extra_keep == 0`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Zero pruned draft slots in `topk_weights` and optionally renormalize surviving weights
        //    per draft token (`tok in 1..seq_len`). Anchor token 0 (`tok == 0`) is NEVER modified.
        if (tid >= 1u && tid < p.seq_len) {
            uint base = tid * p.top_k;
            float orig_sum = 0.0f;
            float kept_sum = 0.0f;
            bool tok_pruned = false;
            for (uint s = 0u; s < p.top_k; ++s) {
                uint ts = base + s;
                float w = s_wts[ts];
                orig_sum += w;
                uint e = s_ids[ts];
                if (e < n_exp && s_keep[e] != 0u) {
                    kept_sum += w;
                } else {
                    topk_weights[ts] = 0.0f;
                    tok_pruned = true;
                }
            }
            if (tok_pruned && p.renorm != 0u && kept_sum > 0.0f && kept_sum < orig_sum) {
                float scale = orig_sum / kept_sum;
                for (uint s = 0u; s < p.top_k; ++s) {
                    uint ts = base + s;
                    uint e = s_ids[ts];
                    if (e < n_exp && s_keep[e] != 0u) {
                        topk_weights[ts] = s_wts[ts] * scale;
                    }
                }
            }
        }
        if (e0 < n_exp && s_keep[e0] == 0u) {
            c0 = 0u;
        }
        if (e1 < n_exp && s_keep[e1] == 0u) {
            c1 = 0u;
        }
    }

    // 5. Parallel exclusive prefix sum over kept experts 0..512 (2 consecutive experts per thread).
    uint u0 = (c0 > 0u) ? 1u : 0u;
    uint u1 = (c1 > 0u) ? 1u : 0u;
    uint u_sum = u0 + u1;
    uint o_sum = c0 + c1;

    uint u_pref = simd_prefix_exclusive_sum(u_sum);
    uint o_pref = simd_prefix_exclusive_sum(o_sum);
    if (lane == 31u) {
        s_sg_u[sg] = u_pref + u_sum;
        s_sg_o[sg] = o_pref + o_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint su = (lane < 8u) ? s_sg_u[lane] : 0u;
        uint so = (lane < 8u) ? s_sg_o[lane] : 0u;
        uint su_p = simd_prefix_exclusive_sum(su);
        uint so_p = simd_prefix_exclusive_sum(so);
        if (lane < 8u) {
            s_sg_u[lane] = su_p;
            s_sg_o[lane] = so_p;
        }
        if (lane == 7u) {
            uint tot_u = su_p + su;
            uint tot_o = so_p + so;
            csr_offsets[tot_u] = tot_o;
            num_unique_out[0] = tot_u;
            s_num_u = tot_u;
            s_tot_o = tot_o;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint u_base = s_sg_u[sg] + u_pref;
    uint o_base = s_sg_o[sg] + o_pref;
    if (c0 > 0u) {
        unique_expert_ids[u_base] = e0;
        csr_offsets[u_base] = o_base;
        atomic_store_explicit(&s_offsets[e0], o_base, memory_order_relaxed);
    }
    if (c1 > 0u) {
        unique_expert_ids[u_base + u0] = e1;
        csr_offsets[u_base + u0] = o_base + c0;
        atomic_store_explicit(&s_offsets[e1], o_base + c0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Parallel scatter of surviving slots + tail zero-init + deterministic per-expert sort.
    for (uint i = tid; i < total_slots; i += 256u) {
        uint e = s_ids[i];
        if (e < n_exp && (need_prune == 0u || s_keep[e] != 0u)) {
            uint pos = atomic_fetch_add_explicit(&s_offsets[e], 1u, memory_order_relaxed);
            sorted_tok_slot[pos] = i;
        }
    }
    for (uint i = s_tot_o + tid; i < total_slots; i += 256u) {
        sorted_tok_slot[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint nu = s_num_u;
    for (uint u = tid; u < nu; u += 256u) {
        uint lo = csr_offsets[u];
        uint hi = csr_offsets[u + 1u];
        for (uint a = lo + 1u; a < hi; ++a) {
            uint key = sorted_tok_slot[a];
            uint b = a;
            while (b > lo && sorted_tok_slot[b - 1u] > key) {
                sorted_tok_slot[b] = sorted_tok_slot[b - 1u];
                b -= 1u;
            }
            sorted_tok_slot[b] = key;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Vectorized bfloat4 1024-Thread mHC Pre-Collapse + RMSNorm
//    Requires hc == 4, (dim & 3) == 0, dim <= 8192.
// ---------------------------------------------------------------------------
struct FastMhcPreRmsParams {
    uint rows;
    uint hc;
    uint dim;
    float eps;
};

kernel void dsv41_mhc_pre_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float* pre [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant FastMhcPreRmsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[32];
    uint r = tgid;
    if (r >= p.rows) return;
    ulong dim64 = ulong(p.dim);
    ulong pre_base = ulong(r) * 4ul;
    float p0 = pre[pre_base + 0ul];
    float p1 = pre[pre_base + 1ul];
    float p2 = pre[pre_base + 2ul];
    float p3 = pre[pre_base + 3ul];

    ulong x0 = (pre_base + 0ul) * dim64;
    ulong x1 = (pre_base + 1ul) * dim64;
    ulong x2 = (pre_base + 2ul) * dim64;
    ulong x3 = (pre_base + 3ul) * dim64;

    uint c0 = tid * 4u;
    uint c1 = (tid + 1024u) * 4u;
    float4 v0 = float4(0.0f);
    float4 v1 = float4(0.0f);
    float ss = 0.0f;

    if (c0 < p.dim) {
        float4 a0 = float4(*(device const bfloat4*)(x + x0 + ulong(c0)));
        float4 a1 = float4(*(device const bfloat4*)(x + x1 + ulong(c0)));
        float4 a2 = float4(*(device const bfloat4*)(x + x2 + ulong(c0)));
        float4 a3 = float4(*(device const bfloat4*)(x + x3 + ulong(c0)));
        float4 acc = fma(float4(p3), a3, fma(float4(p2), a2, fma(float4(p1), a1, float4(p0) * a0)));
        v0 = float4(bfloat4(acc));
        ss += dot(v0, v0);
    }
    if (c1 < p.dim) {
        float4 a0 = float4(*(device const bfloat4*)(x + x0 + ulong(c1)));
        float4 a1 = float4(*(device const bfloat4*)(x + x1 + ulong(c1)));
        float4 a2 = float4(*(device const bfloat4*)(x + x2 + ulong(c1)));
        float4 a3 = float4(*(device const bfloat4*)(x + x3 + ulong(c1)));
        float4 acc = fma(float4(p3), a3, fma(float4(p2), a2, fma(float4(p1), a1, float4(p0) * a0)));
        v1 = float4(bfloat4(acc));
        ss += dot(v1, v1);
    }

    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(s_red[lane]);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    ulong y_base = ulong(r) * dim64;
    if (c0 < p.dim) {
        float4 w0 = float4(*(device const bfloat4*)(w + ulong(c0)));
        *(device bfloat4*)(y + y_base + ulong(c0)) = bfloat4((v0 * inv) * w0);
    }
    if (c1 < p.dim) {
        float4 w1 = float4(*(device const bfloat4*)(w + ulong(c1)));
        *(device bfloat4*)(y + y_base + ulong(c1)) = bfloat4((v1 * inv) * w1);
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-Barrier 4-SG Vectorized Indexer Scorer (head_dim == 128)
//    Each SG owns 1 KV row, caches k in registers across all n_heads!
// ---------------------------------------------------------------------------
struct FastIndexerScoreParams {
    uint n_tokens;
    uint n_heads;
    uint head_dim;
    uint kv_len;
};

kernel void dsv41_indexer_score_hd128_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant FastIndexerScoreParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (s >= p.kv_len || t >= p.n_tokens) return;

    float4 kv = float4(*(device const bfloat4*)(k + ulong(s) * 128ul + ulong(lane) * 4ul));
    ulong w_base = ulong(t) * ulong(p.n_heads);
    ulong q_tok = w_base * 128ul + ulong(lane) * 4ul;

    float total = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        float4 qv = float4(*(device const bfloat4*)(q + q_tok + ulong(h) * 128ul));
        float d = simd_sum(dot(qv, kv));
        if (lane == 0u) {
            total = fma(max(d, 0.0f), weights[w_base + ulong(h)], total);
        }
    }
    if (lane == 0u) {
        scores_out[ulong(t) * ulong(p.kv_len) + ulong(s)] = total;
    }
}

struct FastQuantIndexKParams {
    uint n_rows;
    uint src_row_offset;
    uint dst_row_offset;
};

kernel void dsv41_quant_index_k_bf16_to_i8(
    device const bfloat* src [[buffer(0)]],
    device char* dst_q [[buffer(1)]],
    device half* dst_s [[buffer(2)]],
    constant FastQuantIndexKParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid * 4u + sg;
    if (r >= p.n_rows) return;
    ulong s_row = ulong(p.src_row_offset + r);
    ulong d_row = ulong(p.dst_row_offset + r);
    float4 v = float4(*(device const bfloat4*)(src + s_row * 128ul + ulong(lane) * 4ul));
    float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    half sc_h = (amax > 1e-7f) ? half(amax / 127.0f) : half(0.0f);
    float sc_f = float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    char4 q = char4(clamp(rint(v * inv_sc), -127.0f, 127.0f));
    *(device char4*)(dst_q + d_row * 128ul + ulong(lane) * 4ul) = q;
    if (lane == 0u) {
        dst_s[d_row] = sc_h;
    }
}

kernel void dsv41_indexer_score_hd128_i8(
    device const bfloat* q [[buffer(0)]],
    device const char* k_i8 [[buffer(1)]],
    device const half* k_s [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* scores_out [[buffer(4)]],
    constant FastIndexerScoreParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (s >= p.kv_len || t >= p.n_tokens) return;

    float4 kv = float4(*(device const char4*)(k_i8 + ulong(s) * 128ul + ulong(lane) * 4ul));
    float ks = float(k_s[s]);
    ulong w_base = ulong(t) * ulong(p.n_heads);
    ulong q_tok = w_base * 128ul + ulong(lane) * 4ul;

    float total = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        float4 qv = float4(*(device const bfloat4*)(q + q_tok + ulong(h) * 128ul));
        float d = simd_sum(dot(qv, kv));
        if (lane == 0u) {
            total = fma(max(d, 0.0f), weights[w_base + ulong(h)], total);
        }
    }
    if (lane == 0u) {
        scores_out[ulong(t) * ulong(p.kv_len) + ulong(s)] = total * ks;
    }
}

// ---------------------------------------------------------------------------
// 5. Fast Top-K (f32 -> sorted ascending i32, top_k <= 512)
//    - Fast path when len <= top_k: 0 radix passes, 0 bitonic sort!
//    - General path (len > top_k): parallel descending prefix-sum on 11/11/10
//      radix histograms (0 serial 2048-iter tid==0 loops!)
// ---------------------------------------------------------------------------
struct FastTopkParams {
    uint n_rows;
    uint len;
    uint score_stride;
    uint top_k;
    int index_offset;
};

static inline uint fast_desc_bucket_select_2048(
    threadgroup atomic_uint* s_hist,
    threadgroup uint* s_sg_tot,
    threadgroup uint* s_res,
    uint tid,
    uint sg,
    uint lane,
    uint n_buckets,
    uint base_cum,
    uint k_cap
) {
    // Process buckets from high (n_buckets-1) down to 0: thread `t` handles 8 consecutive buckets
    // in descending order (n_buckets <= 2048, 256 threads => 8 buckets/thread).
    uint stride = n_buckets >> 8u; // 8 for 2048, 4 for 1024
    uint b_hi = n_buckets - 1u - tid * stride;
    uint local_sum = 0u;
    for (uint i = 0u; i < stride; ++i) {
        local_sum += atomic_load_explicit(&s_hist[b_hi - i], memory_order_relaxed);
    }
    uint sg_pref = simd_prefix_exclusive_sum(local_sum);
    if (lane == 31u) s_sg_tot[sg] = sg_pref + local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cum_before = base_cum + s_sg_tot[sg] + sg_pref;
    uint cum_after = cum_before + local_sum;
    if (cum_before < k_cap && cum_after >= k_cap) {
        uint c = cum_before;
        for (uint i = 0u; i < stride; ++i) {
            uint b = b_hi - i;
            uint cnt = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
            if (c + cnt >= k_cap) {
                s_res[0] = b;
                s_res[1] = c;
                break;
            }
            c += cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_res[0];
}

kernel void dsv41_topk_f32_i32_fast(
    device const float* scores [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant FastTopkParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n_rows || p.top_k == 0u) return;
    device const float* row_scores = scores + ulong(row) * ulong(p.score_stride);
    device int* row_out = out_ids + ulong(row) * ulong(p.top_k);
    uint k_cap = min(p.top_k, 512u);

    threadgroup uint s_sg_tot[8];
    threadgroup uint s_total_valid;

    // Fast path: len <= k_cap (<= 512)! Every finite index is selected in ascending order!
    if (p.len <= k_cap) {
        uint i0 = tid * 2u;
        uint i1 = i0 + 1u;
        uint v0 = (i0 < p.len && isfinite(row_scores[i0])) ? 1u : 0u;
        uint v1 = (i1 < p.len && isfinite(row_scores[i1])) ? 1u : 0u;
        uint s = v0 + v1;
        uint pref = simd_prefix_exclusive_sum(s);
        if (lane == 31u) s_sg_tot[sg] = pref + s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
            uint vp = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_sg_tot[lane] = vp;
            if (lane == 7u) s_total_valid = vp + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = s_sg_tot[sg] + pref;
        if (v0 != 0u) row_out[base] = int(i0) + p.index_offset;
        if (v1 != 0u) row_out[base + v0] = int(i1) + p.index_offset;
        uint tot = s_total_valid;
        for (uint j = tid; j < p.top_k; j += 256u) {
            if (j >= tot) row_out[j] = -1;
        }
        return;
    }

    // General path (len > k_cap): parallel 3-pass radix selection + ascending compact!
    threadgroup atomic_uint s_hist[2048];
    threadgroup uint s_cand_id[512];
    threadgroup uint s_tie_cnt[256];
    threadgroup uint s_res[2];
    threadgroup atomic_uint s_pos;

    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&s_pos, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_valid = 0u;
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            local_valid += 1u;
            uint key = fast_float_to_ordered_u32(v);
            atomic_fetch_add_explicit(&s_hist[key >> 21u], 1u, memory_order_relaxed);
        }
    }
    uint lv_sg = simd_sum(local_valid);
    if (lane == 0u) s_sg_tot[sg] = lv_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint tv = simd_sum((lane < 8u) ? s_sg_tot[lane] : 0u);
        if (lane == 0u) s_res[0] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint valid_count = s_res[0];
    if (valid_count == 0u) {
        for (uint j = tid; j < p.top_k; j += 256u) row_out[j] = -1;
        return;
    }
    if (valid_count <= k_cap) {
        // Every finite element fits: parallel chunked ascending compact!
        uint chunk = (p.len + 255u) >> 8u;
        uint lo = tid * chunk;
        uint hi = min(p.len, lo + chunk);
        uint lc = 0u;
        for (uint i = lo; i < hi; ++i) {
            if (isfinite(row_scores[i])) lc += 1u;
        }
        uint lp = simd_prefix_exclusive_sum(lc);
        if (lane == 31u) s_sg_tot[sg] = lp + lc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
            uint vp = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_sg_tot[lane] = vp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint out_p = s_sg_tot[sg] + lp;
        for (uint i = lo; i < hi; ++i) {
            if (isfinite(row_scores[i])) {
                row_out[out_p++] = int(i) + p.index_offset;
            }
        }
        for (uint j = tid; j < p.top_k; j += 256u) {
            if (j >= valid_count) row_out[j] = -1;
        }
        return;
    }

    // Pass 1 (bits 31..21)
    uint b1 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 2048u, 0u, k_cap);
    uint cum1 = s_res[1];
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2 (bits 20..10)
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if ((key >> 21u) == b1) {
                atomic_fetch_add_explicit(&s_hist[(key >> 10u) & 2047u], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b2 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 2048u, cum1, k_cap);
    uint p2 = (b1 << 11u) | b2;
    uint cum2 = s_res[1];
    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3 (bits 9..0)
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if ((key >> 10u) == p2) {
                atomic_fetch_add_explicit(&s_hist[key & 1023u], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b3 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 1024u, cum2, k_cap);
    uint kth_key = (p2 << 10u) | b3;
    uint strict_above = s_res[1];
    uint tie_need = k_cap - strict_above;

    // Chunked ascending gather: strict_above AND ties are BOTH emitted in ascending index order!
    // Wait: if we count strict_above + ties per chunk in parallel prefix-sum, we still need
    // ascending index order across the union => compact directly in ascending order in 1 pass!
    uint chunk = (p.len + 255u) >> 8u;
    uint lo = tid * chunk;
    uint hi = min(p.len, lo + chunk);
    uint l_above = 0u;
    uint l_ties = 0u;
    for (uint i = lo; i < hi; ++i) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if (key > kth_key) l_above += 1u;
            else if (key == kth_key) l_ties += 1u;
        }
    }
    uint p_ties = simd_prefix_exclusive_sum(l_ties);
    if (lane == 31u) s_sg_tot[sg] = p_ties + l_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie_before = s_sg_tot[sg] + p_ties;
    uint take_ties = (tie_before < tie_need) ? min(l_ties, tie_need - tie_before) : 0u;
    uint l_keep = l_above + take_ties;

    uint p_keep = simd_prefix_exclusive_sum(l_keep);
    if (lane == 31u) s_sg_tot[sg] = p_keep + l_keep;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_p = s_sg_tot[sg] + p_keep;
    uint ties_left = take_ties;
    for (uint i = lo; i < hi; ++i) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if (key > kth_key) {
                row_out[out_p++] = int(i) + p.index_offset;
            } else if (key == kth_key && ties_left > 0u) {
                row_out[out_p++] = int(i) + p.index_offset;
                ties_left -= 1u;
            }
        }
    }
    for (uint j = tid; j < p.top_k; j += 256u) {
        if (j >= k_cap) row_out[j] = -1;
    }
    (void)s_cand_id;
    (void)s_tie_cnt;
    (void)s_pos;
}

";

#[repr(C)]
#[derive(Clone, Copy)]
struct FastRouterTopkCsrParams {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    scoring_mode: u32,
    has_bias: u32,
    renorm: u32,
    routed_scaling_factor: f32,
    emit_csr_t1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastCsrGroupParams {
    total_slots: u32,
    num_experts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastCsrGroupBudgetParams {
    seq_len: u32,
    top_k: u32,
    num_experts: u32,
    budget: u32,
    renorm: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastMhcPreRmsParams {
    rows: u32,
    hc: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastQuantIndexKParams {
    n_rows: u32,
    src_row_offset: u32,
    dst_row_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastIndexerScoreParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastTopkParams {
    n_rows: u32,
    len: u32,
    score_stride: u32,
    top_k: u32,
    index_offset: i32,
}

pub(super) struct Dsv41MetalFastOps {
    _lib: MetalLibrary,
    moe_router_topk_csr_f32: MetalPipeline,
    moe_csr_group_u32: MetalPipeline,
    moe_csr_group_budget_u32: MetalPipeline,
    mhc_pre_rmsnorm_bf16: MetalPipeline,
    indexer_score_hd128_bf16: MetalPipeline,
    quant_index_k_bf16_to_i8: MetalPipeline,
    indexer_score_hd128_i8: MetalPipeline,
    topk_f32_i32_fast: MetalPipeline,
    sparse_kv_attn_2q_lut_nvfp4_hd512: MetalPipeline,
    sparse_kv_attn_1q_lut_nvfp4_hd512: MetalPipeline,
    sparse_kv_attn_32q_m4_nvfp4_hd512: Option<MetalPipeline>,
}

impl Dsv41MetalFastOps {
    pub(super) fn compile(dev: &MetalDevice, canonical_lib: &MetalLibrary) -> Result<Self> {
        // Sparse KV attn: bufs 0..=8 + 10..=13 immutable (buf 9 `out` mutable).
        const SPARSE_KV_IMM: u32 = 0x3DFF;
        let lib = dev.compile_source(FAST_OPS_MSL)?;
        let sparse_kv_attn_32q_m4_nvfp4_hd512 = if canonical_lib.is_metal4() {
            Some(dev.create_pipeline_with_opts(
                canonical_lib,
                "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
                true,
                256,
                SPARSE_KV_IMM,
                &[],
            )?)
        } else {
            None
        };
        Ok(Self {
            moe_router_topk_csr_f32: dev.create_pipeline(&lib, "dsv41_moe_router_topk_csr_f32")?,
            moe_csr_group_u32: dev.create_pipeline(&lib, "dsv41_moe_csr_group_u32")?,
            moe_csr_group_budget_u32: dev
                .create_pipeline(&lib, "dsv41_moe_csr_group_budget_u32")?,
            mhc_pre_rmsnorm_bf16: dev.create_pipeline(&lib, "dsv41_mhc_pre_rmsnorm_bf16")?,
            indexer_score_hd128_bf16: dev
                .create_pipeline(&lib, "dsv41_indexer_score_hd128_bf16")?,
            quant_index_k_bf16_to_i8: dev
                .create_pipeline(&lib, "dsv41_quant_index_k_bf16_to_i8")?,
            indexer_score_hd128_i8: dev.create_pipeline(&lib, "dsv41_indexer_score_hd128_i8")?,
            topk_f32_i32_fast: dev.create_pipeline(&lib, "dsv41_topk_f32_i32_fast")?,
            sparse_kv_attn_2q_lut_nvfp4_hd512: dev.create_pipeline_with_opts(
                canonical_lib,
                "laminar_sparse_kv_attn_2q_lut_nvfp4_hd512",
                true,
                128,
                SPARSE_KV_IMM,
                &[],
            )?,
            sparse_kv_attn_1q_lut_nvfp4_hd512: dev.create_pipeline_with_opts(
                canonical_lib,
                "laminar_sparse_kv_attn_1q_lut_nvfp4_hd512",
                true,
                256,
                SPARSE_KV_IMM,
                &[],
            )?,
            sparse_kv_attn_32q_m4_nvfp4_hd512,
            _lib: lib,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn moe_router_topk_csr_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        logits: (&MetalBuffer, u64),
        bias: (&MetalBuffer, u64),
        topk_ids: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        n_tokens: usize,
        num_experts: usize,
        top_k: usize,
        scoring_mode: u32,
        renorm: bool,
        routed_scaling_factor: f32,
        emit_csr_t1: bool,
    ) {
        if n_tokens == 0 || top_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.moe_router_topk_csr_f32,
            (n_tokens as u32, 1, 1),
            (256, 1, 1),
            &[
                logits,
                bias,
                topk_ids,
                topk_weights,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
            ],
            Some(&FastRouterTopkCsrParams {
                n_tokens: n_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                scoring_mode,
                has_bias: 1,
                renorm: u32::from(renorm),
                routed_scaling_factor,
                emit_csr_t1: u32::from(emit_csr_t1),
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn moe_csr_group_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_ids: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        total_slots: usize,
        num_experts: usize,
    ) {
        cmd.dispatch(
            &self.moe_csr_group_u32,
            (1, 1, 1),
            (256, 1, 1),
            &[
                topk_ids,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
            ],
            Some(&FastCsrGroupParams {
                total_slots: total_slots as u32,
                num_experts: num_experts as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn moe_csr_group_budget_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_ids: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        seq_len: usize,
        top_k: usize,
        num_experts: usize,
        budget: usize,
        renorm: bool,
    ) {
        cmd.dispatch(
            &self.moe_csr_group_budget_u32,
            (1, 1, 1),
            (256, 1, 1),
            &[
                topk_ids,
                topk_weights,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
            ],
            Some(&FastCsrGroupBudgetParams {
                seq_len: seq_len as u32,
                top_k: top_k as u32,
                num_experts: num_experts as u32,
                budget: budget as u32,
                renorm: u32::from(renorm),
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn mhc_pre_rmsnorm_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        pre: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
    ) {
        if n_tokens == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_pre_rmsnorm_bf16,
            (n_tokens as u32, 1, 1),
            (1024, 1, 1),
            &[x, pre, norm_w, y],
            Some(&FastMhcPreRmsParams {
                rows: n_tokens as u32,
                hc: num_streams as u32,
                dim: dim as u32,
                eps,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn indexer_score_hd128_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        k: (&MetalBuffer, u64),
        weights: (&MetalBuffer, u64),
        scores_out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        kv_len: usize,
    ) {
        if n_tokens == 0 || kv_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.indexer_score_hd128_bf16,
            ((kv_len as u32).div_ceil(4), n_tokens as u32, 1),
            (128, 1, 1),
            &[q, k, weights, scores_out],
            Some(&FastIndexerScoreParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: 128,
                kv_len: kv_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn quant_index_k_bf16_to_i8(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst_q: (&MetalBuffer, u64),
        dst_s: (&MetalBuffer, u64),
        n_rows: usize,
        src_row_offset: usize,
        dst_row_offset: usize,
    ) {
        if n_rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.quant_index_k_bf16_to_i8,
            ((n_rows as u32).div_ceil(4), 1, 1),
            (128, 1, 1),
            &[src, dst_q, dst_s],
            Some(&FastQuantIndexKParams {
                n_rows: n_rows as u32,
                src_row_offset: src_row_offset as u32,
                dst_row_offset: dst_row_offset as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn indexer_score_hd128_i8(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        k_i8: (&MetalBuffer, u64),
        k_s: (&MetalBuffer, u64),
        weights: (&MetalBuffer, u64),
        scores_out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        kv_len: usize,
    ) {
        if n_tokens == 0 || kv_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.indexer_score_hd128_i8,
            ((kv_len as u32).div_ceil(4), n_tokens as u32, 1),
            (128, 1, 1),
            &[q, k_i8, k_s, weights, scores_out],
            Some(&FastIndexerScoreParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: 128,
                kv_len: kv_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn topk_f32_i32_fast(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        topk_out: (&MetalBuffer, u64),
        n_rows: usize,
        len: usize,
        score_stride: usize,
        top_k: usize,
        index_offset: i32,
    ) {
        if n_rows == 0 || top_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.topk_f32_i32_fast,
            (n_rows as u32, 1, 1),
            (256, 1, 1),
            &[scores, topk_out],
            Some(&FastTopkParams {
                n_rows: n_rows as u32,
                len: len as u32,
                score_stride: score_stride as u32,
                top_k: top_k as u32,
                index_offset,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn sparse_kv_attn_direct_nvfp4_hd512_rope(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        swa_q: (&MetalBuffer, u64),
        swa_s: (&MetalBuffer, u64),
        new_q: (&MetalBuffer, u64),
        new_s: (&MetalBuffer, u64),
        comp_q: (&MetalBuffer, u64),
        comp_s: (&MetalBuffer, u64),
        active_topk: (&MetalBuffer, u64),
        attn_sink: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        start_pos: usize,
        win: usize,
        n_comp_slots: usize,
        comp_len: usize,
        wrapped: bool,
        softmax_scale: f32,
        inv_rope_dim: usize,
        batch_hint: usize,
    ) {
        if n_tokens == 0 || n_heads == 0 {
            return;
        }
        let params = LaminarSparseKvAttnNvfp4M4Params {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            n_comp_slots: n_comp_slots as u32,
            comp_len: comp_len as u32,
            wrapped: u32::from(wrapped),
            softmax_scale,
            inv_rope_dim: inv_rope_dim as u32,
        };
        let bufs = [
            q,
            swa_q,
            swa_s,
            new_q,
            new_s,
            comp_q,
            comp_s,
            active_topk,
            attn_sink,
            out,
            cos_tbl,
            sin_tbl,
            pos_ids,
        ];
        // Metal 4 Neural Accelerator 32Q shared-KV FlashAttention (16x KV reuse) for prefill/batch
        // (`eff_tokens >= 16`); 2-Q-head scalar (`eff_tokens >= 2`); 1-Q-head scalar (`T == 1`).
        let eff_tokens = n_tokens.max(batch_hint);
        if (n_tokens >= 16 || batch_hint >= 32)
            && n_heads >= 32
            && n_heads.is_multiple_of(32)
            && let Some(ref pso) = self.sparse_kv_attn_32q_m4_nvfp4_hd512
        {
            cmd.dispatch(
                pso,
                ((n_heads as u32) / 32, n_tokens as u32, 1),
                (256, 1, 1),
                &bufs,
                Some(&params),
            );
        } else if eff_tokens >= 2 && n_heads.is_multiple_of(2) {
            cmd.dispatch(
                &self.sparse_kv_attn_2q_lut_nvfp4_hd512,
                ((n_heads as u32) / 2, n_tokens as u32, 1),
                (128, 1, 1),
                &bufs,
                Some(&params),
            );
        } else {
            let tg_x: u32 = if start_pos + n_tokens >= 128 {
                256
            } else {
                128
            };
            cmd.dispatch(
                &self.sparse_kv_attn_1q_lut_nvfp4_hd512,
                (n_heads as u32, n_tokens as u32, 1),
                (tg_x, 1, 1),
                &bufs,
                Some(&params),
            );
        }
    }
}
