use serde_json::Value;

use super::*;
use siphon_runtime::engram::EngramDiskStore;

fn write_test_shard(path: &Path, tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>) -> Vec<String> {
    crate::streaming_io::write_test_shard_owned(path, tensors).1
}

#[expect(
    clippy::too_many_lines,
    reason = "builds synthetic multi-shard DeepSeek-V4.1 checkpoint fixture for packer tests"
)]
fn create_synthetic_dsv41_checkpoint(dir: &Path) {
    let (hidden, moe_inter, vocab, n_layers, n_experts) = (256, 256, 32, 4, 2);
    let mut weight_map = BTreeMap::new();
    let mut add_shard = |fname: &str, tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>| {
        for n in write_test_shard(&dir.join(fname), tensors) {
            weight_map.insert(n, fname.to_owned());
        }
    };

    let t = |n: String, dt: &'static str, sh: Vec<usize>, b: Vec<u8>| (n, dt, sh, b);
    add_shard(
        "model-00001-of-00009.safetensors",
        vec![t(
            "vision.norm.weight".into(),
            "BF16",
            vec![64],
            vec![0x80; 128],
        )],
    );
    add_shard(
        "model-00002-of-00009.safetensors",
        vec![
            t(
                "embed.weight".into(),
                "BF16",
                vec![vocab, hidden],
                vec![0x3F; vocab * hidden * 2],
            ),
            t(
                "image_start".into(),
                "BF16",
                vec![hidden],
                vec![0x00; hidden * 2],
            ),
        ],
    );
    for l in 0..n_layers {
        let mut ts = vec![
            t(
                format!("layers.{l}.attn_norm.weight"),
                "BF16",
                vec![hidden],
                vec![0x80; hidden * 2],
            ),
            t(
                format!("layers.{l}.attn.wq_a.weight"),
                "F8_E4M3",
                vec![64, hidden],
                vec![0x38; 64 * hidden],
            ),
            t(
                format!("layers.{l}.attn.wq_a.scale"),
                "F8_E8M0",
                vec![2, hidden / 32],
                vec![127; 2 * (hidden / 32)],
            ),
            t(
                format!("layers.{l}.hc_attn_base"),
                "F32",
                vec![24],
                vec![0; 24 * 4],
            ),
            t(
                format!("layers.{l}.ffn.gate.weight"),
                "BF16",
                vec![n_experts, hidden],
                vec![0x3C; n_experts * hidden * 2],
            ),
            t(
                format!("layers.{l}.ffn.shared_experts.w1.weight"),
                "F8_E4M3",
                vec![moe_inter, hidden],
                vec![0x38; moe_inter * hidden],
            ),
            t(
                format!("layers.{l}.ffn.shared_experts.w1.scale"),
                "F8_E8M0",
                vec![moe_inter / 32, hidden / 32],
                vec![127; (moe_inter / 32) * (hidden / 32)],
            ),
        ];
        for e in 0..n_experts {
            let gs2 = (0.5f32 + 0.25 * (e as f32)).to_le_bytes().to_vec();
            for (proj, rows, cols) in [
                ("w1", moe_inter, hidden),
                ("w3", moe_inter, hidden),
                ("w2", hidden, moe_inter),
            ] {
                let pfx = format!("layers.{l}.ffn.experts.{e}.{proj}");
                let q_val = ((l * 17 + e * 5 + 3) & 0x77) as u8;
                ts.push(t(
                    format!("{pfx}.weight"),
                    "U8",
                    vec![rows, cols / 2],
                    vec![q_val; rows * (cols / 2)],
                ));
                ts.push(t(
                    format!("{pfx}.weight_scale"),
                    "F8_E4M3",
                    vec![rows, cols / 16],
                    vec![0x38; rows * (cols / 16)],
                ));
                ts.push(t(
                    format!("{pfx}.weight_scale_2"),
                    "F32",
                    vec![],
                    gs2.clone(),
                ));
                ts.push(t(
                    format!("{pfx}.input_scale"),
                    "F32",
                    vec![],
                    1.0f32.to_le_bytes().to_vec(),
                ));
            }
        }
        add_shard(&format!("model-{:05}-of-00009.safetensors", l + 3), ts);
    }
    add_shard(
        "model-00007-of-00009.safetensors",
        vec![
            t(
                "norm.weight".into(),
                "BF16",
                vec![hidden],
                vec![0x80; hidden * 2],
            ),
            t(
                "head.weight".into(),
                "BF16",
                vec![vocab, hidden],
                vec![0x3F; vocab * hidden * 2],
            ),
        ],
    );
    add_shard(
        "model-00008-of-00009.safetensors",
        vec![
            t(
                "mtp.0.attn_norm.weight".into(),
                "BF16",
                vec![hidden],
                vec![0x80; hidden * 2],
            ),
            t(
                "mtp.0.main_proj.weight".into(),
                "F8_E4M3",
                vec![hidden, hidden],
                vec![0x38; hidden * hidden],
            ),
        ],
    );
    add_shard(
        "model-00009-of-00009.safetensors",
        vec![
            t(
                "layers.1.engram.embed.weight".into(),
                "U8",
                vec![16, 32],
                vec![0x22; 16 * 32],
            ),
            t(
                "layers.1.engram.embed.scale".into(),
                "F8_E8M0",
                vec![16, 2],
                vec![127; 16 * 2],
            ),
            t(
                "layers.1.engram.q_weight".into(),
                "BF16",
                vec![4, hidden],
                vec![0x80; 4 * hidden * 2],
            ),
        ],
    );

    let index = serde_json::json!({ "metadata": { "total_size": 0 }, "weight_map": weight_map });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"num_hidden_layers":4,"hidden_size":256}}"#,
    )
    .unwrap();
    fs::write(dir.join("tokenizer.json"), r#"{"model":{"vocab":{"a":0}}}"#).unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full pack (Spark2x3Bpw), stage-0/stage-1 split (Spark2x29Bpw), lossless NVFP4 repack, EngramDiskStore symlink, and manifest round-trip"
)]
fn pack_dsv41_full_and_stage_split_and_manifest_roundtrip() {
    let src_tmp = tempfile::tempdir().unwrap();
    create_synthetic_dsv41_checkpoint(src_tmp.path());

    // 1. Full pack with Spark2x3Bpw (all AbsVq4d256 g256)
    let full_tmp = tempfile::tempdir().unwrap();
    let full_sum = pack_dsv41_checkpoint(
        src_tmp.path(),
        full_tmp.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2x3Bpw),
    )
    .unwrap();
    assert_eq!(full_sum.recipe, Dsv41PackRecipe::Spark2x3Bpw);
    assert_eq!(full_sum.stage, None);
    assert_eq!(full_sum.num_engram_shards, 1);
    assert!(full_tmp.path().join("config.json").is_file());
    assert!(full_tmp.path().join("tokenizer.json").is_file());

    let full_manifest = Dsv41QuantManifest::load(full_tmp.path()).unwrap();
    assert_eq!(full_manifest.format, DSV41_MANIFEST_FORMAT);
    assert_eq!(full_manifest.recipe, Dsv41PackRecipe::Spark2x3Bpw.as_str());
    assert_eq!(full_manifest.moe_group_shift, 8);
    assert!(full_manifest.contiguous_moe_slabs);
    assert_eq!(full_manifest.layers.len(), 4);
    assert_eq!(full_manifest.layers[&0].w1, MoeMatrixFormat::AbsVq4d256);
    assert_eq!(full_manifest.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);
    assert!(full_manifest.engram_shards.contains_key(&1));

    // Verify untouched FP8/UE8M0, MTP, and contiguous AbsVq4d256 slab shapes in index
    let full_idx = StreamingSourceIndex::open(full_tmp.path()).unwrap();
    assert_eq!(
        full_idx.tensors["layers.0.attn.wq_a.weight"].dtype,
        "F8_E4M3"
    );
    assert_eq!(
        full_idx.tensors["layers.0.attn.wq_a.scale"].dtype,
        "F8_E8M0"
    );
    assert!(
        full_idx.tensors.contains_key("mtp.0.main_proj.weight")
            && full_idx.tensors.contains_key("embed.weight")
            && full_idx.tensors.contains_key("head.weight")
    );
    assert_eq!(
        full_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
        vec![2, 256, 96]
    );
    assert_eq!(
        full_idx.tensors["layers.0.ffn.experts.w1.scale"].shape,
        vec![2, 256, 1]
    );

    // Verify EngramDiskStore can open directly from the packed directory via symlink!
    let engram_store = EngramDiskStore::open_from_dir(full_tmp.path(), &[1], 64 * 1024).unwrap();
    let row0 = engram_store.fetch_rows_bf16_vec(0, &[0]).unwrap();
    assert!((row0[0].to_f32() - 1.0).abs() < 1e-3);

    // 2. Stage-split pack with Spark2x29Bpw: Stage 0 = [0, 2), Stage 1 = [2, 4)
    let (s0_tmp, s1_tmp) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let s0_sum = pack_dsv41_checkpoint(
        src_tmp.path(),
        s0_tmp.path(),
        &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 0, 2),
    )
    .unwrap();
    let s1_sum = pack_dsv41_checkpoint(
        src_tmp.path(),
        s1_tmp.path(),
        &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 2, 4),
    )
    .unwrap();
    assert_eq!((s0_sum.num_engram_shards, s1_sum.num_engram_shards), (1, 0));

    let (m0, m1) = (
        Dsv41QuantManifest::load(s0_tmp.path()).unwrap(),
        Dsv41QuantManifest::load(s1_tmp.path()).unwrap(),
    );
    assert_eq!((m0.stage, m1.stage), (Some((0, 2)), Some((2, 4))));
    assert_eq!(m0.layers.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(m1.layers.keys().copied().collect::<Vec<_>>(), vec![2, 3]);
    assert_eq!(
        (m0.layers[&0].w1, m0.layers[&0].w3, m0.layers[&0].w2),
        (
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq4d256
        )
    );

    let idx0 = StreamingSourceIndex::open(s0_tmp.path()).unwrap();
    for k in [
        "embed.weight",
        "vision.norm.weight",
        "layers.1.engram.embed.weight",
    ] {
        assert!(idx0.tensors.contains_key(k));
    }
    for k in [
        "head.weight",
        "mtp.0.attn_norm.weight",
        "layers.2.attn_norm.weight",
    ] {
        assert!(!idx0.tensors.contains_key(k));
    }
    assert_eq!(
        idx0.tensors["layers.0.ffn.experts.w1.weight"].shape,
        vec![2, 256, 80]
    );
    assert_eq!(
        idx0.tensors["layers.0.ffn.experts.w3.weight"].shape,
        vec![2, 256, 80]
    );
    assert_eq!(
        idx0.tensors["layers.0.ffn.experts.w2.weight"].shape,
        vec![2, 256, 96]
    );

    let idx1 = StreamingSourceIndex::open(s1_tmp.path()).unwrap();
    for k in [
        "embed.weight",
        "head.weight",
        "norm.weight",
        "mtp.0.attn_norm.weight",
        "layers.2.attn_norm.weight",
    ] {
        assert!(idx1.tensors.contains_key(k));
    }
    for k in [
        "vision.norm.weight",
        "layers.0.attn_norm.weight",
        "layers.1.engram.embed.weight",
    ] {
        assert!(!idx1.tensors.contains_key(k));
    }

    // 3. Lossless contiguous NVFP4 repack, 4. Spark2xW2Nvfp4, 5. Spark2xBackHeavy
    for (recipe, exp_gs, shapes) in [
        (
            Dsv41PackRecipe::Nvfp4,
            4u32,
            vec![
                ("layers.0.ffn.experts.w1.weight", vec![2, 256, 128]),
                ("layers.0.ffn.experts.w1.weight_scale", vec![2, 256, 16]),
                ("layers.0.ffn.experts.w1.weight_scale_2", vec![2]),
            ],
        ),
        (
            Dsv41PackRecipe::Spark2xW2Nvfp4,
            8,
            vec![
                ("layers.0.ffn.experts.w1.weight", vec![2, 256, 80]),
                ("layers.0.ffn.experts.w2.weight", vec![2, 256, 128]),
                ("layers.0.ffn.experts.w2.weight_scale", vec![2, 256, 16]),
                ("layers.0.ffn.experts.w2.weight_scale_2", vec![2]),
            ],
        ),
        (
            Dsv41PackRecipe::Spark2xBackHeavy,
            8,
            vec![
                ("layers.1.ffn.experts.w1.weight", vec![2, 256, 80]),
                ("layers.1.ffn.experts.w2.weight", vec![2, 256, 96]),
                ("layers.2.ffn.experts.w1.weight", vec![2, 256, 96]),
                ("layers.2.ffn.experts.w2.weight", vec![2, 256, 128]),
            ],
        ),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(src_tmp.path(), tmp.path(), &Dsv41PackOptions::full(recipe)).unwrap();
        let m = Dsv41QuantManifest::load(tmp.path()).unwrap();
        assert_eq!(
            (m.recipe.as_str(), m.moe_group_shift),
            (recipe.as_str(), exp_gs)
        );
        for l in 0..4 {
            assert_eq!(
                (m.layers[&l].w1, m.layers[&l].w3, m.layers[&l].w2),
                recipe.layer_formats_for_layer(l, 4)
            );
        }
        let idx = StreamingSourceIndex::open(tmp.path()).unwrap();
        for (k, sh) in shapes {
            assert_eq!(
                idx.tensors[k].shape, sh,
                "shape mismatch for {recipe:?} {k}"
            );
        }
    }
}

#[test]
fn recipe_parse_aliases_roundtrip() {
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-2.7bpw").unwrap(),
        Dsv41PackRecipe::Spark2x29Bpw
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-w2-nvfp4").unwrap(),
        Dsv41PackRecipe::Spark2xW2Nvfp4
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-backheavy").unwrap(),
        Dsv41PackRecipe::Spark2xBackHeavy
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GPU vs CPU AbsVQ SQNR parity test"
)]
fn gpu_absvq_packer_matches_cpu_sqnr() {
    use siphon_runtime::{
        absvq::dequant_nvfp4_row, host_sampling::splitmix64_f32, nvfp4_host::fp8_e4m3_to_f32,
    };

    const E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let (n_experts, out_dim, in_dim) = (4usize, 32usize, 512usize);
    let (n_rows, q_stride, s_stride) = (n_experts * out_dim, in_dim / 2, in_dim / 16);
    let (mut rng, gs2) = (0x51a0_c0de_1234_5678u64, vec![0.4f32, 0.85, 1.25, 0.6]);
    let (mut nvfp4_q, mut nvfp4_s) = (vec![0u8; n_rows * q_stride], vec![0u8; n_rows * s_stride]);
    let mut next_gauss = || -> f32 { (0..12).map(|_| splitmix64_f32(&mut rng)).sum::<f32>() - 6.0 };
    let nearest_e2m1 = |v: f32| -> u8 {
        E2M1_LUT
            .iter()
            .enumerate()
            .min_by(|a, b| (v - *a.1).abs().total_cmp(&(v - *b.1).abs()))
            .map_or(0, |(i, _)| i as u8)
    };
    for r in 0..n_rows {
        let exp_gs = gs2[r / out_dim];
        for b in 0..s_stride {
            let blk: [f32; 16] = std::array::from_fn(|_| next_gauss() * exp_gs);
            let target =
                (blk.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / (6.0 * exp_gs)).max(1e-4);
            let best_sb = (1u8..0x7Fu8)
                .min_by(|&a, &b| {
                    (fp8_e4m3_to_f32(a) - target)
                        .abs()
                        .total_cmp(&(fp8_e4m3_to_f32(b) - target).abs())
                })
                .unwrap_or(0x38);
            nvfp4_s[r * s_stride + b] = best_sb;
            let inv_sc = 1.0 / (fp8_e4m3_to_f32(best_sb) * exp_gs).max(1e-12);
            for j in 0..8 {
                nvfp4_q[r * q_stride + b * 8 + j] = nearest_e2m1(blk[j * 2] * inv_sc)
                    | (nearest_e2m1(blk[j * 2 + 1] * inv_sc) << 4);
            }
        }
    }
    let mut orig = vec![0.0f32; n_rows * in_dim];
    for r in 0..n_rows {
        dequant_nvfp4_row(
            &nvfp4_q[r * q_stride..(r + 1) * q_stride],
            &nvfp4_s[r * s_stride..(r + 1) * s_stride],
            gs2[r / out_dim],
            &mut orig[r * in_dim..(r + 1) * in_dim],
        );
    }
    let compute_sqnr = |recon: &[f32]| -> f64 {
        let (sig, err) = orig
            .iter()
            .zip(recon)
            .fold((0.0f64, 0.0f64), |(s, e), (&o, &r)| {
                let (ov, dv) = (f64::from(o), f64::from(o) - f64::from(r));
                (s + ov * ov, e + dv * dv)
            });
        10.0 * (sig / err.max(1e-18)).log10()
    };

    let packer = GpuAbsVqPacker::new(0).expect("GpuAbsVqPacker init");
    for group_shift in [8u32, 7u32] {
        let n_chunks = in_dim / 256;
        let min_4d = if group_shift <= 7 { 16.0 } else { 15.8 };
        for (fmt, label, chunk_b, min_sqnr, tol) in [
            (MoeMatrixFormat::AbsVq4d256, "4D-256", 96usize, min_4d, 0.05),
            (MoeMatrixFormat::AbsVq4096, "8D-4096", 80, 13.0, 0.25),
            (MoeMatrixFormat::AbsVq8d256, "8D-256", 64, 9.5, 0.25),
            (MoeMatrixFormat::AbsVq8d16, "8D-16", 48, 6.5, 0.15),
        ] {
            let (host_c, host_s) =
                quantize_nvfp4_slab_cpu(fmt, &nvfp4_q, &nvfp4_s, &gs2, n_rows, in_dim, group_shift);
            let (dev_c, dev_s) = packer
                .quantize_slab(
                    fmt,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .unwrap_or_else(|e| panic!("GPU {label} quant: {e}"));
            assert_eq!(
                (dev_c.len(), dev_s.len()),
                (n_rows * n_chunks * chunk_b, host_s.len())
            );
            assert_eq!(dev_c.len(), host_c.len());
            let deq_all = |q: Vec<u8>, s: &[u8]| -> Vec<f32> {
                let s_u16: Vec<u16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let ew = build_quant_expert_weight(
                    fmt,
                    q,
                    s_u16,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                );
                let mut out = vec![0.0f32; n_rows * in_dim];
                for r in 0..n_rows {
                    crate::dsv41_ldlq::dequant_expert_weight_row(
                        &ew,
                        r / out_dim,
                        r % out_dim,
                        &mut out[r * in_dim..(r + 1) * in_dim],
                    );
                }
                out
            };
            let (host_sqnr, dev_sqnr) = (
                compute_sqnr(&deq_all(host_c, &host_s)),
                compute_sqnr(&deq_all(dev_c, &dev_s)),
            );
            assert!(
                dev_sqnr > min_sqnr && (dev_sqnr - host_sqnr).abs() < tol,
                "{label}: gpu={dev_sqnr:.2} cpu={host_sqnr:.2}"
            );
        }
    }
}

fn make_gaussian_bf16_bytes(rng: &mut u64, n: usize, std_dev: f32) -> Vec<u8> {
    use half::bf16;
    use siphon_runtime::host_sampling::splitmix64_f32;

    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let mut sum = 0.0_f32;
        for _ in 0..12 {
            sum += splitmix64_f32(rng);
        }
        let val = (sum - 6.0_f32) * std_dev;
        out.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "synthesizes a complete DFly-2 checkpoint fixture with large BF16 dense linears, small norms/gates, and MXFP4 experts"
)]
fn create_synthetic_dfly2_dir(dir: &Path) {
    let mut rng = 0xdf12_2026_cafe_babe_u64;

    // Large 2D BF16 linear weights (>= 1_048_576 elements, cols % 32 == 0) matching real
    // DFly-2 tensor names (`eh_proj`, `wq_b`, `wo_a`, `wo_b`, `hidden_correction.*`).
    let eh_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.04);
    let q_up_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.03);
    let attn_out_first = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.05);
    let attn_out_second = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.025);
    let up_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.035);
    let gate_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.035);

    // Small BF16 / F32 tensors (< 1_048_576 elements) that must be copied verbatim.
    let norm_w = make_gaussian_bf16_bytes(&mut rng, 1024, 0.1);
    let q_down_proj = make_gaussian_bf16_bytes(&mut rng, 256 * 1024, 0.04); // 262,144 < 1,048,576
    let router_gate = make_gaussian_bf16_bytes(&mut rng, 128 * 1024, 0.05);
    let gate_bias: Vec<u8> = (0..128u32)
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();

    // MXFP4 routed experts (`2` experts, `out_dim = 256`, `in_dim = 512`, `packed_k = 256`).
    let exp_out = 256usize;
    let exp_in = 512usize;
    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.mtp_fusion.enorm.weight".to_owned(),
            "BF16",
            vec![1024],
            norm_w.clone(),
        ),
        (
            "model.mtp_fusion.eh_proj.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            eh_proj,
        ),
        (
            "model.layers.0.attn_norm.weight".to_owned(),
            "BF16",
            vec![1024],
            norm_w.clone(),
        ),
        (
            "model.layers.0.attn.wq_a.weight".to_owned(),
            "BF16",
            vec![256, 1024],
            q_down_proj,
        ),
        (
            "model.layers.0.attn.wq_b.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            q_up_proj,
        ),
        (
            "model.layers.0.attn.wo_a.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            attn_out_first,
        ),
        (
            "model.layers.0.attn.wo_b.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            attn_out_second,
        ),
        (
            "model.layers.0.ffn.gate.weight".to_owned(),
            "BF16",
            vec![128, 1024],
            router_gate,
        ),
        (
            "model.layers.0.ffn.gate.bias".to_owned(),
            "F32",
            vec![128],
            gate_bias,
        ),
        (
            "model.hidden_correction.up_proj.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            up_proj,
        ),
        (
            "model.hidden_correction.gate_proj.weight".to_owned(),
            "BF16",
            vec![1024, 1024],
            gate_proj,
        ),
        (
            "model.final_norm.weight".to_owned(),
            "BF16",
            vec![1024],
            norm_w,
        ),
    ];

    for e in 0..2usize {
        for (proj, rows, cols) in [
            ("w1", exp_out, exp_in),
            ("w3", exp_out, exp_in),
            ("w2", exp_in, exp_out * 2),
        ] {
            let q_val = ((e * 19 + rows + 7) & 0x77) as u8;
            tensors.push((
                format!("model.layers.0.ffn.experts.{e}.{proj}.weight"),
                "U8",
                vec![rows, cols / 2],
                vec![q_val; rows * (cols / 2)],
            ));
            tensors.push((
                format!("model.layers.0.ffn.experts.{e}.{proj}.scale"),
                "F8_E8M0",
                vec![rows, cols / 32],
                vec![125u8; rows * (cols / 32)],
            ));
        }
    }

    write_test_shard(&dir.join("model.safetensors"), tensors);
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"dfly2","dfly_config":{"block_size":6,"target_kv_layers":[28],"target_index_layers":[28]},"text_config":{"hidden_size":1024}}"#,
    )
    .unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies dense FP8-B32 UE8M0 roundtrip, >28 dB SQNR, ~2x size reduction, native SafetensorsShardIndex::load_linear parity, and optional AbsVq4d256 expert packing"
)]
fn pack_dfly2_dir_dense_fp8_b32_and_optional_absvq_roundtrip() {
    use siphon_runtime::dsv41::weights::{Dsv41LinearWeight, SafetensorsShardIndex};

    let src_tmp = tempfile::tempdir().unwrap();
    create_synthetic_dfly2_dir(src_tmp.path());

    // 1. Dense FP8-B32 UE8M0 only (`quantize_experts_absvq = false`).
    let dst_fp8 = tempfile::tempdir().unwrap();
    let sum = pack_dfly2_dir(src_tmp.path(), dst_fp8.path(), false).unwrap();

    assert_eq!(sum.num_quantized_dense, 6);
    assert_eq!(sum.num_absvq_expert_slabs, 0);
    let dense_ratio = (sum.dense_bf16_bytes_before as f64) / (sum.dense_fp8_bytes_after as f64);
    eprintln!(
        "[pack_dfly2_dir dense FP8-B32] before={} B, after={} B ({dense_ratio:.3}x), \
         mean_sqnr={:.2} dB, min_sqnr={:.2} dB",
        sum.dense_bf16_bytes_before,
        sum.dense_fp8_bytes_after,
        sum.mean_dense_sqnr_db,
        sum.min_dense_sqnr_db
    );
    assert!(
        dense_ratio > 1.95 && dense_ratio <= 2.01,
        "expected ~2.0x dense byte reduction, got {dense_ratio:.4}x"
    );
    assert!(
        sum.min_dense_sqnr_db > 28.0,
        "expected DFly-2 FP8-B32 min SQNR > 28 dB, got {:.2} dB",
        sum.min_dense_sqnr_db
    );
    assert!(
        sum.mean_dense_sqnr_db > 30.0,
        "expected DFly-2 FP8-B32 mean SQNR > 30 dB, got {:.2} dB",
        sum.mean_dense_sqnr_db
    );

    // Verify metadata files & manifest round-trip.
    assert!(dst_fp8.path().join("config.json").is_file());
    assert!(
        dst_fp8
            .path()
            .join("model.safetensors.index.json")
            .is_file()
    );
    let manifest = Dfly2QuantManifest::load(dst_fp8.path()).unwrap();
    assert_eq!(manifest.format, DFLY2_MANIFEST_FORMAT);
    assert_eq!(manifest.dense_format, "fp8_e4m3_b32_ue8m0");
    assert_eq!(manifest.dense_scale_suffix, "scale");
    assert_eq!(manifest.dense_block_size, [32, 32]);
    assert_eq!(manifest.experts_format, "mxfp4");
    assert!(!manifest.contiguous_moe_slabs);
    assert_eq!(manifest.num_quantized_dense, 6);

    // Verify exact tensor shapes & dtypes in packed index.
    let dst_idx = StreamingSourceIndex::open(dst_fp8.path()).unwrap();
    for prefix in [
        "model.mtp_fusion.eh_proj",
        "model.layers.0.attn.wq_b",
        "model.layers.0.attn.wo_a",
        "model.layers.0.attn.wo_b",
        "model.hidden_correction.up_proj",
        "model.hidden_correction.gate_proj",
    ] {
        let w = &dst_idx.tensors[&format!("{prefix}.weight")];
        let s = &dst_idx.tensors[&format!("{prefix}.scale")];
        assert_eq!(w.dtype, "F8_E4M3");
        assert_eq!(w.shape, vec![1024, 1024]);
        assert_eq!(s.dtype, "F8_E8M0");
        assert_eq!(s.shape, vec![32, 32]);
    }
    // Small BF16 linears, norms, biases, and MXFP4 experts remain verbatim.
    assert_eq!(
        dst_idx.tensors["model.layers.0.attn.wq_a.weight"].dtype,
        "BF16"
    );
    assert!(
        !dst_idx
            .tensors
            .contains_key("model.layers.0.attn.wq_a.scale")
    );
    assert_eq!(
        dst_idx.tensors["model.layers.0.ffn.gate.weight"].dtype,
        "BF16"
    );
    assert_eq!(dst_idx.tensors["model.layers.0.ffn.gate.bias"].dtype, "F32");
    assert_eq!(
        dst_idx.tensors["model.layers.0.ffn.experts.0.w1.weight"].dtype,
        "U8"
    );
    assert_eq!(
        dst_idx.tensors["model.layers.0.ffn.experts.0.w1.scale"].dtype,
        "F8_E8M0"
    );

    // Verify native `SafetensorsShardIndex::load_linear` loads FP8-B32 UE8M0 directly and
    // matches BF16 `matvec` with > 30 dB SQNR!
    let mut src_reader = SafetensorsShardIndex::open(src_tmp.path()).unwrap();
    let mut dst_reader = SafetensorsShardIndex::open(dst_fp8.path()).unwrap();
    let orig_lin = src_reader.load_linear("model.mtp_fusion.eh_proj").unwrap();
    let quant_lin = dst_reader.load_linear("model.mtp_fusion.eh_proj").unwrap();
    assert!(matches!(quant_lin, Dsv41LinearWeight::Fp8B32Ue8m0 { .. }));
    let x: Vec<f32> = (0..1024).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let y_ref = orig_lin.matvec_vec(&x);
    let y_q = quant_lin.matvec_vec(&x);
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for (&a, &b) in y_ref.iter().zip(&y_q) {
        let af = f64::from(a);
        let df = af - f64::from(b);
        sig += af * af;
        err += df * df;
    }
    let matvec_sqnr = 10.0 * (sig / err.max(1e-24)).log10();
    eprintln!("[pack_dfly2_dir matvec parity] eh_proj matvec SQNR={matvec_sqnr:.2} dB");
    assert!(
        matvec_sqnr > 30.0,
        "expected native Fp8B32Ue8m0 matvec SQNR > 30 dB, got {matvec_sqnr:.2} dB"
    );

    // 2. Dense FP8-B32 + optional `AbsVq4d256` experts (`quantize_experts_absvq = true`).
    let dst_absvq = tempfile::tempdir().unwrap();
    let sum_absvq = pack_dfly2_dir(src_tmp.path(), dst_absvq.path(), true).unwrap();
    assert_eq!(sum_absvq.num_quantized_dense, 6);
    assert_eq!(sum_absvq.num_absvq_expert_slabs, 3);
    let absvq_manifest = Dfly2QuantManifest::load(dst_absvq.path()).unwrap();
    assert_eq!(absvq_manifest.experts_format, "absvq4d256");
    assert_eq!(absvq_manifest.absvq_group_shift, Some(8));
    assert!(absvq_manifest.contiguous_moe_slabs);
    let exp_shrink = 1.0
        - (absvq_manifest.expert_bytes_after as f64) / (absvq_manifest.expert_bytes_before as f64);
    eprintln!(
        "[pack_dfly2_dir AbsVQ experts] before={} B, after={} B ({:.1}% smaller)",
        absvq_manifest.expert_bytes_before,
        absvq_manifest.expert_bytes_after,
        exp_shrink * 100.0
    );
    assert!(
        exp_shrink > 0.24,
        "expected AbsVq4d256 experts > 24% smaller than MXFP4, got {:.1}%",
        exp_shrink * 100.0
    );
    let absvq_idx = StreamingSourceIndex::open(dst_absvq.path()).unwrap();
    assert_eq!(
        absvq_idx.tensors["model.layers.0.ffn.experts.w1.weight"].shape,
        vec![2, 256, 192]
    );
    assert_eq!(
        absvq_idx.tensors["model.layers.0.ffn.experts.w1.scale"].shape,
        vec![2, 256, 2]
    );
    assert_eq!(
        absvq_idx.tensors["model.layers.0.ffn.experts.w1.scale"].dtype,
        "F16"
    );
}

#[test]
fn quantize_bf16_to_fp8_b32_ue8m0_handles_non_multiple_rows_and_zero_tiles() {
    let mut rng = 0x1234_5678_9abc_def0_u64;
    let rows = 50usize; // not a multiple of 32 -> ceil(50/32) = 2 scale rows
    let cols = 64usize; // 2 scale cols
    let mut bf16 = make_gaussian_bf16_bytes(&mut rng, rows * cols, 0.2);
    // Zero out the entire bottom-right tile (rows 32..50, cols 32..64).
    for r in 32..rows {
        for c in 32..cols {
            let off = (r * cols + c) * 2;
            bf16[off] = 0;
            bf16[off + 1] = 0;
        }
    }
    let (q, s, sqnr_db) = quantize_bf16_to_fp8_b32_ue8m0(&bf16, rows, cols).unwrap();
    assert_eq!(q.len(), rows * cols);
    assert_eq!(s.len(), 2 * 2);
    assert!(sqnr_db > 30.0, "expected SQNR > 30 dB, got {sqnr_db:.2} dB");

    let recon = dequantize_fp8_b32_ue8m0_to_f32(&q, &s, rows, cols).unwrap();
    assert!(recon.iter().all(|v| v.is_finite()));
    for r in 32..rows {
        for c in 32..cols {
            assert_eq!(recon[r * cols + c].to_bits(), 0.0_f32.to_bits());
        }
    }
}

#[test]
fn heavy_and_dense_nvfp4_recipes_parse_and_layer_formats() {
    use Dsv41PackRecipe as R;
    use MoeMatrixFormat as F;
    for (s, exp, dense_nv, fmts0, fmts20) in [
        (
            "spark-2x-heavy-2.6bpw",
            R::Spark2xHeavy26Bpw,
            false,
            (F::AbsVq4096, F::AbsVq4096, F::AbsVq4d256),
            (F::AbsVq4096, F::AbsVq4096, F::Nvfp4),
        ),
        (
            "spark-2x-dense-nvfp4",
            R::Spark2xDenseNvfp4,
            true,
            (F::AbsVq4096, F::AbsVq4096, F::AbsVq4d256),
            (F::AbsVq4d256, F::AbsVq4d256, F::Nvfp4),
        ),
        (
            "spark-2x-2.4bpw-asym",
            R::Spark2x24BpwAsym,
            false,
            (F::AbsVq8d256, F::AbsVq8d256, F::AbsVq4d256),
            (F::AbsVq8d256, F::AbsVq8d256, F::AbsVq4d256),
        ),
        (
            "spark-1x-2bpw",
            R::Spark1x2Bpw,
            true,
            (F::AbsVq8d256, F::AbsVq8d256, F::AbsVq8d256),
            (F::AbsVq8d256, F::AbsVq8d256, F::AbsVq8d256),
        ),
        (
            "spark-1x-extreme",
            R::Spark1xExtreme,
            true,
            (F::AbsVq8d16, F::AbsVq8d16, F::AbsVq8d256),
            (F::AbsVq8d16, F::AbsVq8d16, F::AbsVq8d256),
        ),
    ] {
        assert_eq!(R::parse(s).unwrap(), exp);
        assert_eq!(exp.quantizes_dense_nvfp4(), dense_nv);
        assert_eq!(exp.layer_formats_for_layer(0, 40), fmts0);
        assert_eq!(exp.layer_formats_for_layer(20, 40), fmts20);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end delta W2 upgrade test verifying shard reuse, manifest, index, and NVFP4 reload"
)]
fn pack_dsv41_delta_w2_upgrade_writes_only_changed_shards_and_loads_nvfp4() {
    use siphon_runtime::dsv41::weights::{Dsv41ExpertWeight, SafetensorsShardIndex};

    let src_tmp = tempfile::tempdir().unwrap();
    create_synthetic_dsv41_checkpoint(src_tmp.path());

    // Step 1: Pack Stage 1 [2..4) with `spark-2x-3bpw` (all w1/w3/w2 = AbsVq4d256).
    let base_tmp = tempfile::tempdir().unwrap();
    let base_sum = pack_dsv41_checkpoint(
        src_tmp.path(),
        base_tmp.path(),
        &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x3Bpw, 2, 4),
    )
    .unwrap();
    assert_eq!(base_sum.num_reused_shards, 0);

    // Step 2: Delta-only upgrade Stage 1 [2..4) -> `spark-2x-backheavy`
    // (on layers 2..4, w1/w3 stay AbsVq4d256 and ONLY w2 changes to native NVFP4!).
    let delta_tmp = tempfile::tempdir().unwrap();
    let delta_opts = Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2xBackHeavy, 2, 4)
        .with_delta_from(base_tmp.path());
    let delta_sum = pack_dsv41_checkpoint(src_tmp.path(), delta_tmp.path(), &delta_opts).unwrap();

    assert_eq!(delta_sum.recipe, Dsv41PackRecipe::Spark2xBackHeavy);
    assert_eq!(delta_sum.stage, Some((2, 4)));
    // Exactly 2 new delta shards (L2.w2 and L3.w2) written; all base shards reused!
    assert_eq!(delta_sum.num_shards, 2);
    assert!(delta_sum.num_reused_shards >= 3);
    assert!(
        delta_sum.total_written_bytes < base_sum.total_written_bytes,
        "delta written bytes ({}) should be strictly less than full stage ({})",
        delta_sum.total_written_bytes,
        base_sum.total_written_bytes
    );

    // Verify the exact delta shard files exist and no w1/w3 delta shards were written.
    assert!(
        delta_tmp
            .path()
            .join("siphon-delta-w2-layer-02.safetensors")
            .is_file()
    );
    assert!(
        delta_tmp
            .path()
            .join("siphon-delta-w2-layer-03.safetensors")
            .is_file()
    );
    assert!(
        !delta_tmp
            .path()
            .join("siphon-delta-w1-layer-02.safetensors")
            .exists()
    );

    let m = Dsv41QuantManifest::load(delta_tmp.path()).unwrap();
    assert_eq!(m.recipe, Dsv41PackRecipe::Spark2xBackHeavy.as_str());
    for l in 2..4 {
        assert_eq!(
            (m.layers[&l].w1, m.layers[&l].w3, m.layers[&l].w2),
            (
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::Nvfp4
            )
        );
    }
    let idx_val: Value = serde_json::from_str(
        &fs::read_to_string(delta_tmp.path().join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    let wm = idx_val["weight_map"].as_object().unwrap();
    assert_eq!(
        wm["layers.2.ffn.experts.w2.weight"].as_str(),
        Some("siphon-delta-w2-layer-02.safetensors")
    );
    assert_eq!(
        wm["layers.3.ffn.experts.w2.weight_scale_2"].as_str(),
        Some("siphon-delta-w2-layer-03.safetensors")
    );
    assert!(
        !wm.contains_key("layers.2.ffn.experts.w2.scale")
            && wm["layers.2.ffn.experts.w1.weight"]
                .as_str()
                .unwrap()
                .starts_with("model-")
    );

    let mut reader = SafetensorsShardIndex::open(delta_tmp.path()).unwrap();
    let w2_l2 = reader
        .load_packed_slab_experts(
            "layers.2.ffn",
            "w2",
            m.layers[&2].w2,
            m.layers[&2].group_shift,
            256,
            256,
            2,
        )
        .unwrap();
    match w2_l2 {
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            num_experts,
            out_dim,
            in_dim,
        } => {
            assert_eq!(
                (
                    num_experts,
                    out_dim,
                    in_dim,
                    weight.len(),
                    weight_scale.len()
                ),
                (2, 256, 256, 2 * 256 * 128, 2 * 256 * 16)
            );
            assert!(
                (weight_scale_2[0] - 0.5).abs() < 1e-6 && (weight_scale_2[1] - 0.75).abs() < 1e-6
            );
        }
        other => panic!("expected Nvfp4 for delta-upgraded L2.w2, got {other:?}"),
    }
}

/// Extends `create_synthetic_dsv41_checkpoint` with routed experts on `mtp.0` (in either
/// ModelOpt NVFP4 or MXFP4 format) so both full `--mtp-t16` packing and fast
/// `--repack-mtp-only` repacking can be verified end-to-end.
fn create_synthetic_dsv41_checkpoint_with_mtp_experts(dir: &Path, mtp_use_mxfp4: bool) {
    create_synthetic_dsv41_checkpoint(dir);
    let hidden = 256usize;
    let moe_inter = 256usize;
    let n_experts = 2usize;

    let index_path = dir.join("model.safetensors.index.json");
    let mut idx_val: Value =
        serde_json::from_str(&fs::read_to_string(&index_path).unwrap()).unwrap();
    let wm = idx_val["weight_map"].as_object_mut().unwrap();

    let mut mtp_ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "mtp.0.attn_norm.weight".to_owned(),
            "BF16",
            vec![hidden],
            vec![0x80u8; hidden * 2],
        ),
        (
            "mtp.0.main_proj.weight".to_owned(),
            "F8_E4M3",
            vec![hidden, hidden],
            vec![0x38u8; hidden * hidden],
        ),
    ];
    for e in 0..n_experts {
        for (proj, rows, cols) in [
            ("w1", moe_inter, hidden),
            ("w3", moe_inter, hidden),
            ("w2", hidden, moe_inter),
        ] {
            let q_val = ((e * 11 + 5) & 0x77) as u8;
            mtp_ts.push((
                format!("mtp.0.ffn.experts.{e}.{proj}.weight"),
                "U8",
                vec![rows, cols / 2],
                vec![q_val; rows * (cols / 2)],
            ));
            if mtp_use_mxfp4 {
                mtp_ts.push((
                    format!("mtp.0.ffn.experts.{e}.{proj}.scale"),
                    "F8_E8M0",
                    vec![rows, cols / 32],
                    vec![127u8; rows * (cols / 32)],
                ));
            } else {
                mtp_ts.push((
                    format!("mtp.0.ffn.experts.{e}.{proj}.weight_scale"),
                    "F8_E4M3",
                    vec![rows, cols / 16],
                    vec![0x38u8; rows * (cols / 16)],
                ));
                let gs2 = 0.5f32 + 0.25 * (e as f32);
                mtp_ts.push((
                    format!("mtp.0.ffn.experts.{e}.{proj}.weight_scale_2"),
                    "F32",
                    vec![],
                    gs2.to_le_bytes().to_vec(),
                ));
            }
        }
    }
    let mtp_fname = "model-00008-of-00009.safetensors";
    for name in write_test_shard(&dir.join(mtp_fname), mtp_ts) {
        wm.insert(name, Value::String(mtp_fname.to_owned()));
    }
    fs::write(&index_path, serde_json::to_string_pretty(&idx_val).unwrap()).unwrap();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full --mtp-t16 pack and fast --repack-mtp-only for both NVFP4 and MXFP4 MTP sources plus MoE family detection"
)]
fn pack_dsv41_mtp_t16_full_and_repack_only_nvfp4_and_mxfp4() {
    use siphon_runtime::dsv41::Dsv41ExpertWeight;
    use siphon_runtime::dsv41::weights::SafetensorsShardIndex;

    for mtp_use_mxfp4 in [false, true] {
        let src_tmp = tempfile::tempdir().unwrap();
        create_synthetic_dsv41_checkpoint_with_mtp_experts(src_tmp.path(), mtp_use_mxfp4);

        // 1. Full pack with backbone NVFP4 + MTP T16 K=4 (verifies detect_dsv41_moe_families
        //    detects T16 solely from `mtp_layers` even when backbone has no T16!).
        let full_tmp = tempfile::tempdir().unwrap();
        let full_opts = Dsv41PackOptions::full(Dsv41PackRecipe::Nvfp4).with_mtp_t16_k(4);
        let full_sum = pack_dsv41_checkpoint(src_tmp.path(), full_tmp.path(), &full_opts)
            .expect("full pack with mtp-t16");
        assert_eq!(full_sum.num_reused_shards, 0);

        let full_m = Dsv41QuantManifest::load(full_tmp.path()).unwrap();
        assert_eq!(
            (
                full_m.t16_state_bits,
                full_m.t16_mul.as_deref(),
                full_m.mtp_layers.len(),
                full_m.mtp_layers[&0].w1,
                full_m.mtp_layers[&0].w3,
                full_m.mtp_layers[&0].w2,
                full_m.mtp_layers[&0].group_shift,
            ),
            (
                Some(10),
                Some("0x9597"),
                1,
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
                8,
            )
        );
        let mut full_reader = SafetensorsShardIndex::open(full_tmp.path()).unwrap();
        assert!(
            full_reader.contains("mtp.0.attn_norm.weight")
                && full_reader.contains("mtp.0.main_proj.weight")
                && full_reader.contains("mtp.0.ffn.experts.w1.weight")
                && full_reader.contains("mtp.0.ffn.experts.w1.scale")
                && !full_reader.contains("mtp.0.ffn.experts.0.w1.weight")
        );
        assert_eq!(
            full_reader
                .tensor_loc("mtp.0.ffn.experts.w1.weight")
                .unwrap()
                .shape,
            vec![2, 256, 64]
        );
        assert_eq!(
            full_reader
                .tensor_loc("mtp.0.ffn.experts.w1.scale")
                .unwrap()
                .shape,
            vec![2, 256, 1]
        );

        let mut det_cfg = Dsv41Config::synthetic_small();
        (
            det_cfg.num_hidden_layers,
            det_cfg.num_nextn_predict_layers,
            det_cfg.dspark_block_size,
        ) = (4, 1, 4);
        assert_eq!(
            full_reader.detect_dsv41_moe_families(0, 4, &det_cfg, Some(&full_m)),
            (false, true, false, true)
        );
        let mtp_w1 = full_reader
            .load_packed_slab_experts("mtp.0.ffn", "w1", MoeMatrixFormat::T16K4, 8, 256, 256, 2)
            .unwrap();
        assert!(matches!(mtp_w1, Dsv41ExpertWeight::T16K4 { .. }));

        // 2. Two-step fast repack: backbone T16 K=4 then `--repack-mtp-only --mtp-t16 3`.
        let base_tmp = tempfile::tempdir().unwrap();
        let _ = pack_dsv41_checkpoint(
            src_tmp.path(),
            base_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw),
        )
        .expect("base pack without mtp-t16");
        let base_idx: Value = serde_json::from_str(
            &fs::read_to_string(base_tmp.path().join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let base_total_size = base_idx["metadata"]["total_size"].as_u64().unwrap();
        let old_mtp_shard = base_idx["weight_map"]["mtp.0.main_proj.weight"]
            .as_str()
            .unwrap()
            .to_owned();

        let repack_tmp = tempfile::tempdir().unwrap();
        let repack_opts = Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw)
            .with_mtp_t16_k(3)
            .with_repack_mtp_only(true);
        let repack_sum = pack_dsv41_checkpoint(base_tmp.path(), repack_tmp.path(), &repack_opts)
            .expect("fast repack-mtp-only");
        assert!(
            repack_sum.num_shards == 1
                && repack_sum.num_reused_shards >= 6
                && repack_tmp
                    .path()
                    .join("siphon-mtp-00.safetensors")
                    .is_file()
                && !repack_tmp.path().join(&old_mtp_shard).exists()
        );
        let repack_m = Dsv41QuantManifest::load(repack_tmp.path()).unwrap();
        assert_eq!(
            (
                repack_m.layers.len(),
                repack_m.mtp_layers.len(),
                repack_m.mtp_layers[&0].w1,
                repack_m.mtp_layers[&0].w3,
                repack_m.mtp_layers[&0].w2,
                repack_m.mtp_layers[&0].group_shift,
            ),
            (
                4,
                1,
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
                8,
            )
        );
        let repack_idx: Value = serde_json::from_str(
            &fs::read_to_string(repack_tmp.path().join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        assert!(repack_idx["metadata"]["total_size"].as_u64().unwrap() < base_total_size);
        let mut repack_reader = SafetensorsShardIndex::open(repack_tmp.path()).unwrap();
        assert_eq!(
            repack_reader
                .tensor_loc("mtp.0.ffn.experts.w2.weight")
                .unwrap()
                .shape,
            vec![2, 256, 48]
        );
        assert!(repack_reader.contains("mtp.0.main_proj.weight"));
        let mtp_w2 = repack_reader
            .load_packed_slab_experts("mtp.0.ffn", "w2", MoeMatrixFormat::T16K3, 8, 256, 256, 2)
            .unwrap();
        assert!(matches!(mtp_w2, Dsv41ExpertWeight::T16K3 { .. }));
    }
}
