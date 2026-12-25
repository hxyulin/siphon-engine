use std::collections::HashSet;

use half::bf16;
use siphon_kernels::CanonicalBundleSpec;

use super::super::hy41_cpu::{
    apply_interleaved_rope_f32_token, compressed_indexer_group_score_f32_cpu,
    select_compressed_topk_indices,
};
use crate::{
    dosa_indexer::{
        DosaIndexerConfig, DosaIndexerMode, make_zipf_peaked_indexer_fixture,
        metal::{MetalDosaIndexerKernels, MetalDosaScratch},
        topk_recall,
    },
    metal::device::MetalDevice,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct QRopeParams {
    n_queries: u32,
    n_heads: u32,
    head_dim: u32,
    rope_offset: u32,
    rope_dim: u32,
    pos0: u32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupScoreParams {
    n_queries: u32,
    n_groups: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SelectTopkParams {
    n_queries: u32,
    n_groups: u32,
    pos0: u32,
    kpool: u32,
    index_topk: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpandGroupsParams {
    n_queries: u32,
    n_sel_groups: u32,
    pos0: u32,
    kpool: u32,
    index_topk: u32,
}

fn alloc_with_bytes(dev: &MetalDevice, data: &[u8]) -> crate::metal::device::MetalBuffer {
    let mut buf = dev.alloc_buffer(data.len().max(16)).expect("alloc buf");
    buf.as_bytes_mut()[..data.len()].copy_from_slice(data);
    buf
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn bytes_to_i32_vec(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "comprehensive GPU vs CPU parity test across edge cases and ctx=4096"
)]
fn hy41_gpu_exact_compressed_indexer_matches_cpu_bit_for_bit() {
    let dev = MetalDevice::system_default().expect("macOS Metal device");
    let spec = CanonicalBundleSpec {
        include_frontier_ops: true,
        ..CanonicalBundleSpec::default()
    };
    let src =
        siphon_kernels::emit_canonical_decoder_metal_source(&spec).expect("emit canonical MSL");
    let lib = dev.compile_source(&src).expect("compile canonical MSL");
    let p_q_rope = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_q_rope_f32")
        .expect("q_rope pipeline");
    let p_score = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_group_score_f32")
        .expect("group_score pipeline");
    let p_select = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_select_topk_i32")
        .expect("select_topk pipeline");

    // 1. Edge cases for `laminar_compressed_indexer_select_topk_i32`:
    //    - avail <= budget (pos0=18, kpool=4, index_topk=24 -> prior_group_budget=5, avail=4..=5)
    //    - avail > budget with explicit boundary tie cluster & -0.0 / +0.0
    //    - full Hy4.1 ctx=4096, kpool=4, index_topk=2048 (n_groups=1024, prior_group_budget=511)
    let mut s_le = vec![0.0_f32; 4 * 16];
    for (i, v) in s_le.iter_mut().enumerate() {
        *v = ((i as f32) * 0.37).sin() * 3.0;
    }
    s_le[0] = 2.5;
    s_le[1] = 2.5;

    let mut s_ties = vec![0.0_f32; 4 * 128];
    for (i, v) in s_ties.iter_mut().enumerate() {
        *v = ((i as f32) * 0.19).cos() * 4.0;
    }
    for g in [2usize, 5, 9, 14, 19, 24, 31, 40] {
        s_ties[128 + g] = 3.75_f32;
    }
    for g in 0..128 {
        s_ties[2 * 128 + g] = if g % 2 == 0 { 0.0_f32 } else { -0.0_f32 };
    }
    for g in 0..128 {
        s_ties[3 * 128 + g] = 1.0_f32;
    }

    let mut s_4096 = vec![0.0_f32; 4 * 1024];
    for (i, v) in s_4096.iter_mut().enumerate() {
        *v = ((i as f32) * 0.0131).sin() * 10.0 + ((i % 17) as f32) * 0.25;
    }
    // Inject boundary ties at ctx=4096
    for g in (100..130).step_by(3) {
        s_4096[1024 + g] = 7.5_f32;
    }

    for (label, nq, ng, pos0, kpool, topk, scores) in [
        (
            "avail_le_budget",
            4usize,
            16usize,
            18usize,
            4usize,
            24usize,
            &s_le,
        ),
        ("avail_gt_budget_ties", 4, 128, 320, 4, 24, &s_ties),
        ("hy41_ctx4096_topk2048", 4, 1024, 4092, 4, 2048, &s_4096),
    ] {
        let d_scores = alloc_with_bytes(&dev, &f32_slice_to_bytes(scores));
        let d_out = dev.alloc_buffer(nq * topk * 4).expect("out buf");
        let params = SelectTopkParams {
            n_queries: nq as u32,
            n_groups: ng as u32,
            pos0: pos0 as u32,
            kpool: kpool as u32,
            index_topk: topk as u32,
        };
        let mut cmd = dev.begin_cmd().expect("begin cmd");
        cmd.dispatch(
            &p_select,
            (nq as u32, 1, 1),
            (256, 1, 1),
            &[(&d_scores, 0), (&d_out, 0)],
            Some(&params),
        );
        cmd.commit_and_wait().expect("commit");
        let gpu_idx = bytes_to_i32_vec(&d_out.as_bytes()[..nq * topk * 4]);

        let mut cpu_idx = vec![-1i32; nq * topk];
        for q in 0..nq {
            select_compressed_topk_indices(
                &scores[q * ng..(q + 1) * ng],
                pos0 + q,
                kpool,
                topk,
                &mut cpu_idx[q * topk..(q + 1) * topk],
            );
        }
        assert_eq!(
            gpu_idx, cpu_idx,
            "GPU select_topk_i32 must match CPU select_compressed_topk_indices bit-for-bit ({label})"
        );
    }

    // 2. End-to-end GPU pipeline (`q_rope -> group_score -> select_topk`) vs CPU at ctx=4096.
    let (nq, ng, ih, id, kpool, topk, pos0) = (
        4usize, 1024usize, 16usize, 128usize, 4usize, 2048usize, 4092usize,
    );
    let (rope_off, rope_dim, theta) = (64usize, 64usize, 1_000_000.0_f64);
    let scale = (ih as f32).powf(-0.5) * (id as f32).powf(-0.5);

    let mut q_bf16_bytes = Vec::with_capacity(nq * ih * id * 2);
    for i in 0..(nq * ih * id) {
        let v = ((i as f32) * 0.0173).sin() * 1.5;
        q_bf16_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    let mut w_bf16_bytes = Vec::with_capacity(nq * ih * 2);
    for i in 0..(nq * ih) {
        let v = 0.2 + ((i as f32) * 0.29).cos().abs();
        w_bf16_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    let k_grp: Vec<f32> = (0..(ng * id))
        .map(|i| ((i as f32) * 0.0117).cos() * 1.2)
        .collect();
    let k_grp_bytes = f32_slice_to_bytes(&k_grp);

    let d_q_in = alloc_with_bytes(&dev, &q_bf16_bytes);
    let d_w_in = alloc_with_bytes(&dev, &w_bf16_bytes);
    let d_k_grp = alloc_with_bytes(&dev, &k_grp_bytes);
    let d_q_f32 = dev.alloc_buffer(nq * ih * id * 4).expect("q_f32");
    let d_w_f32 = dev.alloc_buffer(nq * ih * 4).expect("w_f32");
    let d_scores = dev.alloc_buffer(nq * ng * 4).expect("scores");
    let d_topk = dev.alloc_buffer(nq * topk * 4).expect("topk");

    let qr_p = QRopeParams {
        n_queries: nq as u32,
        n_heads: ih as u32,
        head_dim: id as u32,
        rope_offset: rope_off as u32,
        rope_dim: rope_dim as u32,
        pos0: pos0 as u32,
        rope_theta: theta as f32,
    };
    let sc_p = GroupScoreParams {
        n_queries: nq as u32,
        n_groups: ng as u32,
        n_heads: ih as u32,
        head_dim: id as u32,
        scale,
    };
    let tk_p = SelectTopkParams {
        n_queries: nq as u32,
        n_groups: ng as u32,
        pos0: pos0 as u32,
        kpool: kpool as u32,
        index_topk: topk as u32,
    };

    let mut cmd = dev.begin_cmd().expect("cmd");
    cmd.dispatch(
        &p_q_rope,
        (ih as u32, nq as u32, 1),
        (128, 1, 1),
        &[(&d_q_in, 0), (&d_w_in, 0), (&d_q_f32, 0), (&d_w_f32, 0)],
        Some(&qr_p),
    );
    cmd.memory_barrier();
    cmd.dispatch(
        &p_score,
        (ng as u32, nq as u32, 1),
        (128, 1, 1),
        &[(&d_q_f32, 0), (&d_k_grp, 0), (&d_w_f32, 0), (&d_scores, 0)],
        Some(&sc_p),
    );
    cmd.memory_barrier();
    cmd.dispatch(
        &p_select,
        (nq as u32, 1, 1),
        (256, 1, 1),
        &[(&d_scores, 0), (&d_topk, 0)],
        Some(&tk_p),
    );
    cmd.commit_and_wait().expect("commit");

    let gpu_q_bytes = &d_q_f32.as_bytes()[..nq * ih * id * 4];
    let gpu_w_bytes = &d_w_f32.as_bytes()[..nq * ih * 4];
    let gpu_scores_bytes = &d_scores.as_bytes()[..nq * ng * 4];
    let gpu_topk_bytes = &d_topk.as_bytes()[..nq * topk * 4];

    let mut cpu_q_bytes = vec![0u8; nq * ih * id * 4];
    let mut cpu_w_bytes = vec![0u8; nq * ih * 4];
    for r in 0..nq {
        for j in 0..(ih * id) {
            let idx = r * ih * id + j;
            let v =
                bf16::from_le_bytes([q_bf16_bytes[idx * 2], q_bf16_bytes[idx * 2 + 1]]).to_f32();
            cpu_q_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        apply_interleaved_rope_f32_token(
            &mut cpu_q_bytes[r * ih * id * 4..(r + 1) * ih * id * 4],
            ih,
            id,
            rope_off,
            rope_dim,
            theta,
            pos0 + r,
        );
        for h in 0..ih {
            let idx = r * ih + h;
            let v =
                bf16::from_le_bytes([w_bf16_bytes[idx * 2], w_bf16_bytes[idx * 2 + 1]]).to_f32();
            cpu_w_bytes[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    assert_eq!(gpu_w_bytes, cpu_w_bytes, "w_f32 must match CPU bit-for-bit");
    let max_q_err = bytes_to_f32_vec(gpu_q_bytes)
        .iter()
        .zip(bytes_to_f32_vec(&cpu_q_bytes))
        .map(|(&a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_q_err < 5e-4, "q_rope max_abs_err={max_q_err}");

    let mut cpu_scores_bytes = vec![0u8; nq * ng * 4];
    compressed_indexer_group_score_f32_cpu(
        &cpu_q_bytes,
        &k_grp_bytes,
        &cpu_w_bytes,
        &mut cpu_scores_bytes,
        nq,
        ng,
        ih,
        id,
        scale,
    );
    let max_sc_err = bytes_to_f32_vec(gpu_scores_bytes)
        .iter()
        .zip(bytes_to_f32_vec(&cpu_scores_bytes))
        .map(|(&a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_sc_err < 5e-3, "group_score max_abs_err={max_sc_err}");

    let gpu_topk = bytes_to_i32_vec(gpu_topk_bytes);
    let cpu_scores = bytes_to_f32_vec(&cpu_scores_bytes);
    let mut cpu_topk = vec![-1i32; nq * topk];
    for r in 0..nq {
        select_compressed_topk_indices(
            &cpu_scores[r * ng..(r + 1) * ng],
            pos0 + r,
            kpool,
            topk,
            &mut cpu_topk[r * topk..(r + 1) * topk],
        );
    }
    let rec = topk_recall(&cpu_topk, &gpu_topk, nq, topk);
    assert!(
        rec >= 0.995,
        "end-to-end GPU exact indexer recall vs CPU {rec:.5} must be >= 0.995"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Metal GPU DoSA++ recall & causality test at ctx=16k and ctx=32k"
)]
fn hy41_gpu_dosa_compressed_4x_16head_recall_exceeds_98_pct() {
    let dev = MetalDevice::system_default().expect("macOS Metal device");
    let spec = CanonicalBundleSpec {
        include_frontier_ops: true,
        ..CanonicalBundleSpec::default()
    };
    let src =
        siphon_kernels::emit_canonical_decoder_metal_source(&spec).expect("emit canonical MSL");
    let lib = dev.compile_source(&src).expect("compile canonical MSL");
    let p_score = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_group_score_f32")
        .expect("group_score");
    let p_select = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_select_topk_i32")
        .expect("select_topk");
    let p_expand = dev
        .create_pipeline(&lib, "laminar_compressed_indexer_expand_groups_i32")
        .expect("expand_groups");

    let dosa_kernels = MetalDosaIndexerKernels::compile(&dev).expect("compile DoSA++ MSL");
    let mut dosa_scratch = MetalDosaScratch::empty(&dev).expect("empty scratch");

    // Hy4.1 4x compressed 16-head shapes:
    //   - ctx = 16384 -> n_groups = 4096 (2x shortlist compression with M_cand = 2048)
    //   - ctx = 32768 -> n_groups = 8192 (4x shortlist compression with M_cand = 2048)
    let (seq_len, n_heads, head_dim, kpool, index_topk) =
        (64usize, 16usize, 128usize, 4usize, 2048usize);
    let prior_budget = index_topk - kpool;
    let prior_group_budget = prior_budget / kpool;
    let scale = (n_heads as f32).powf(-0.5) * (head_dim as f32).powf(-0.5);

    for (label, n_groups, seed) in [
        ("ctx16k_prod_4x", 4096usize, 4104u64),
        ("ctx32k_prod_4x", 8192usize, 4108u64),
    ] {
        let ctx_len = n_groups * kpool;
        let start_pos = ctx_len - seq_len;

        let (q, k_grp, weights) =
            make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, n_groups, seed);

        let d_q = alloc_with_bytes(&dev, &f32_slice_to_bytes(&q));
        let d_k = alloc_with_bytes(&dev, &f32_slice_to_bytes(&k_grp));
        let d_w = alloc_with_bytes(&dev, &f32_slice_to_bytes(&weights));
        let d_exact_scores = dev.alloc_buffer(seq_len * n_groups * 4).expect("scores");
        let d_exact_topk = dev
            .alloc_buffer(seq_len * index_topk * 4)
            .expect("exact_topk");
        let d_dosa_grps = dev
            .alloc_buffer(seq_len * prior_group_budget * 4)
            .expect("dosa_grps");
        let d_dosa_topk = dev
            .alloc_buffer(seq_len * index_topk * 4)
            .expect("dosa_topk");

        // Run exact GPU compressed indexer as ground truth.
        let sc_p = GroupScoreParams {
            n_queries: seq_len as u32,
            n_groups: n_groups as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let sel_p = SelectTopkParams {
            n_queries: seq_len as u32,
            n_groups: n_groups as u32,
            pos0: start_pos as u32,
            kpool: kpool as u32,
            index_topk: index_topk as u32,
        };
        let mut cmd = dev.begin_cmd().expect("cmd");
        cmd.dispatch(
            &p_score,
            (n_groups as u32, seq_len as u32, 1),
            (128, 1, 1),
            &[(&d_q, 0), (&d_k, 0), (&d_w, 0), (&d_exact_scores, 0)],
            Some(&sc_p),
        );
        cmd.memory_barrier();
        cmd.dispatch(
            &p_select,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            &[(&d_exact_scores, 0), (&d_exact_topk, 0)],
            Some(&sel_p),
        );
        cmd.commit_and_wait().expect("commit exact");

        let exact_topk = bytes_to_i32_vec(&d_exact_topk.as_bytes()[..seq_len * index_topk * 4]);

        // Run GPU DoSA++ with production default cand_mult = 4 (M_cand = 2048).
        let cfg = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            cand_mult: 4,
            tile_g: 32,
            min_candidates: 2048,
            ..DosaIndexerConfig::default()
        };
        assert!(cfg.should_use(seq_len, n_groups, prior_group_budget));
        dosa_scratch
            .ensure(&dev, seq_len, head_dim, n_groups, prior_group_budget, &cfg)
            .expect("scratch ensure");

        let ex_p = ExpandGroupsParams {
            n_queries: seq_len as u32,
            n_sel_groups: prior_group_budget as u32,
            pos0: start_pos as u32,
            kpool: kpool as u32,
            index_topk: index_topk as u32,
        };
        let mut cmd = dev.begin_cmd().expect("cmd");
        dosa_kernels.dispatch_compressed_f32(
            &mut cmd,
            &dosa_scratch,
            (&d_q, 0),
            (&d_k, 0),
            (&d_w, 0),
            (&d_dosa_grps, 0),
            seq_len,
            n_heads,
            head_dim,
            n_groups,
            start_pos,
            kpool,
            prior_group_budget,
            scale,
            &cfg,
        );
        cmd.memory_barrier();
        cmd.dispatch(
            &p_expand,
            (seq_len as u32, 1, 1),
            (128, 1, 1),
            &[(&d_dosa_grps, 0), (&d_dosa_topk, 0)],
            Some(&ex_p),
        );
        cmd.commit_and_wait().expect("commit dosa");

        let dosa_topk = bytes_to_i32_vec(&d_dosa_topk.as_bytes()[..seq_len * index_topk * 4]);

        let recall = topk_recall(&exact_topk, &dosa_topk, seq_len, index_topk);
        assert!(
            recall > 0.98,
            "Hy4.1 GPU DoSA++ ({label}) recall {recall:.4} must exceed 0.98"
        );

        // Verify strict causality, zero duplicates, and exact own-group causal tail.
        for t in 0..seq_len {
            let pos = i32::try_from(start_pos + t).expect("pos fits i32");
            let row = &dosa_topk[t * index_topk..(t + 1) * index_topk];
            let ref_row = &exact_topk[t * index_topk..(t + 1) * index_topk];
            assert_eq!(
                &row[prior_budget..],
                &ref_row[prior_budget..],
                "own-group causal tail mismatch at t={t} ({label})"
            );
            let mut seen = HashSet::with_capacity(index_topk);
            for &tok in row {
                if tok >= 0 {
                    assert!(
                        tok <= pos,
                        "causality violation tok={tok} > pos={pos} at t={t}"
                    );
                    assert!(seen.insert(tok), "duplicate token {tok} at t={t} ({label})");
                }
            }
        }
        eprintln!(
            "[hy41-dosa-metal-test] {label}: ctx={ctx_len} groups={n_groups} h={n_heads} recall={recall:.5}"
        );
    }
}
