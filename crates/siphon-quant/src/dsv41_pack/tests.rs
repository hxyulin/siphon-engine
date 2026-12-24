use super::*;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use siphon_runtime::absvq::{ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB};
use siphon_runtime::engram::EngramDiskStore;

fn write_test_shard(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        hdr.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut f = File::create(path).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&hdr_bytes).unwrap();
    for (_, _, _, data) in tensors {
        f.write_all(data).unwrap();
    }
    f.flush().unwrap();
}

/// Synthesizes a tiny 4-layer, 2-expert DeepSeek-V4.1 checkpoint (hidden=256, moe_inter=256,
/// engram on layer 1, MTP on mtp.0, vision stub, FP8-32x32-UE8M0 dense + ModelOpt NVFP4 experts).
#[expect(
    clippy::too_many_lines,
    reason = "builds a complete multi-shard synthetic DeepSeek-V4.1 fixture covering vision, embed, 4 layers, head, MTP, and Engram"
)]
fn create_synthetic_dsv41_checkpoint(dir: &Path) {
    let hidden = 256usize;
    let moe_inter = 256usize;
    let vocab = 32usize;
    let n_layers = 4usize;
    let n_experts = 2usize;

    let mut weight_map = BTreeMap::new();
    let mut add_shard = |fname: &str, tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>| {
        let owned_names: Vec<String> = tensors.iter().map(|t| t.0.to_owned()).collect();
        write_test_shard(&dir.join(fname), &tensors);
        for n in owned_names {
            weight_map.insert(n, fname.to_owned());
        }
    };

    // Shard 1: vision
    add_shard(
        "model-00001-of-00009.safetensors",
        vec![("vision.norm.weight", "BF16", vec![64], vec![0x80u8; 128])],
    );
    // Shard 2: embed
    add_shard(
        "model-00002-of-00009.safetensors",
        vec![
            (
                "embed.weight",
                "BF16",
                vec![vocab, hidden],
                vec![0x3Fu8; vocab * hidden * 2],
            ),
            (
                "image_start",
                "BF16",
                vec![hidden],
                vec![0x00u8; hidden * 2],
            ),
        ],
    );

    // Shards 3..6: layers 0..4
    for l in 0..n_layers {
        let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        // Untouched FP8 + UE8M0 dense attention & shared experts + BF16 norm + F32 mHC
        ts.push((
            format!("layers.{l}.attn_norm.weight"),
            "BF16",
            vec![hidden],
            vec![0x80u8; hidden * 2],
        ));
        ts.push((
            format!("layers.{l}.attn.wq_a.weight"),
            "F8_E4M3",
            vec![64, hidden],
            vec![0x38u8; 64 * hidden],
        ));
        ts.push((
            format!("layers.{l}.attn.wq_a.scale"),
            "F8_E8M0",
            vec![2, hidden / 32],
            vec![127u8; 2 * (hidden / 32)],
        ));
        ts.push((
            format!("layers.{l}.hc_attn_base"),
            "F32",
            vec![24],
            vec![0u8; 24 * 4],
        ));
        ts.push((
            format!("layers.{l}.ffn.gate.weight"),
            "BF16",
            vec![n_experts, hidden],
            vec![0x3Cu8; n_experts * hidden * 2],
        ));
        ts.push((
            format!("layers.{l}.ffn.shared_experts.w1.weight"),
            "F8_E4M3",
            vec![moe_inter, hidden],
            vec![0x38u8; moe_inter * hidden],
        ));
        ts.push((
            format!("layers.{l}.ffn.shared_experts.w1.scale"),
            "F8_E8M0",
            vec![moe_inter / 32, hidden / 32],
            vec![127u8; (moe_inter / 32) * (hidden / 32)],
        ));

        // Routed NVFP4 experts
        for e in 0..n_experts {
            for (proj, rows, cols) in [
                ("w1", moe_inter, hidden),
                ("w3", moe_inter, hidden),
                ("w2", hidden, moe_inter),
            ] {
                let q_val = ((l * 17 + e * 5 + 3) & 0x77) as u8;
                ts.push((
                    format!("layers.{l}.ffn.experts.{e}.{proj}.weight"),
                    "U8",
                    vec![rows, cols / 2],
                    vec![q_val; rows * (cols / 2)],
                ));
                ts.push((
                    format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale"),
                    "F8_E4M3",
                    vec![rows, cols / 16],
                    vec![0x38u8; rows * (cols / 16)],
                ));
                let gs2 = 0.5f32 + 0.25 * (e as f32);
                ts.push((
                    format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale_2"),
                    "F32",
                    vec![],
                    gs2.to_le_bytes().to_vec(),
                ));
                ts.push((
                    format!("layers.{l}.ffn.experts.{e}.{proj}.input_scale"),
                    "F32",
                    vec![],
                    1.0f32.to_le_bytes().to_vec(),
                ));
            }
        }

        let fname = format!("model-{:05}-of-00009.safetensors", l + 3);
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        add_shard(&fname, refs);
    }

    // Shard 7: head + norm
    add_shard(
        "model-00007-of-00009.safetensors",
        vec![
            (
                "norm.weight",
                "BF16",
                vec![hidden],
                vec![0x80u8; hidden * 2],
            ),
            (
                "head.weight",
                "BF16",
                vec![vocab, hidden],
                vec![0x3Fu8; vocab * hidden * 2],
            ),
        ],
    );
    // Shard 8: MTP/DSpark
    add_shard(
        "model-00008-of-00009.safetensors",
        vec![
            (
                "mtp.0.attn_norm.weight",
                "BF16",
                vec![hidden],
                vec![0x80u8; hidden * 2],
            ),
            (
                "mtp.0.main_proj.weight",
                "F8_E4M3",
                vec![hidden, hidden],
                vec![0x38u8; hidden * hidden],
            ),
        ],
    );
    // Shard 9: Engram layer 1 (MXFP4)
    add_shard(
        "model-00009-of-00009.safetensors",
        vec![
            (
                "layers.1.engram.embed.weight",
                "U8",
                vec![16, 32],
                vec![0x22u8; 16 * 32],
            ),
            (
                "layers.1.engram.embed.scale",
                "F8_E8M0",
                vec![16, 2],
                vec![127u8; 16 * 2],
            ),
            (
                "layers.1.engram.q_weight",
                "BF16",
                vec![4, hidden],
                vec![0x80u8; 4 * hidden * 2],
            ),
        ],
    );

    let index = serde_json::json!({
        "metadata": { "total_size": 0 },
        "weight_map": weight_map,
    });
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
    assert!(full_idx.tensors.contains_key("mtp.0.main_proj.weight"));
    assert!(full_idx.tensors.contains_key("embed.weight"));
    assert!(full_idx.tensors.contains_key("head.weight"));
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
    let s0_tmp = tempfile::tempdir().unwrap();
    let s1_tmp = tempfile::tempdir().unwrap();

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
    assert_eq!(s0_sum.num_engram_shards, 1);
    assert_eq!(s1_sum.num_engram_shards, 0);

    let m0 = Dsv41QuantManifest::load(s0_tmp.path()).unwrap();
    let m1 = Dsv41QuantManifest::load(s1_tmp.path()).unwrap();
    assert_eq!(m0.stage, Some((0, 2)));
    assert_eq!(m1.stage, Some((2, 4)));
    assert_eq!(m0.layers.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(m1.layers.keys().copied().collect::<Vec<_>>(), vec![2, 3]);
    assert_eq!(m0.layers[&0].w1, MoeMatrixFormat::AbsVq4096);
    assert_eq!(m0.layers[&0].w3, MoeMatrixFormat::AbsVq4096);
    assert_eq!(m0.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);

    let idx0 = StreamingSourceIndex::open(s0_tmp.path()).unwrap();
    assert!(idx0.tensors.contains_key("embed.weight"));
    assert!(idx0.tensors.contains_key("vision.norm.weight"));
    assert!(idx0.tensors.contains_key("layers.1.engram.embed.weight"));
    assert!(!idx0.tensors.contains_key("head.weight"));
    assert!(!idx0.tensors.contains_key("mtp.0.attn_norm.weight"));
    assert!(!idx0.tensors.contains_key("layers.2.attn_norm.weight"));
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
    assert!(idx1.tensors.contains_key("embed.weight"));
    assert!(idx1.tensors.contains_key("head.weight"));
    assert!(idx1.tensors.contains_key("norm.weight"));
    assert!(idx1.tensors.contains_key("mtp.0.attn_norm.weight"));
    assert!(idx1.tensors.contains_key("layers.2.attn_norm.weight"));
    assert!(!idx1.tensors.contains_key("vision.norm.weight"));
    assert!(!idx1.tensors.contains_key("layers.0.attn_norm.weight"));
    assert!(!idx1.tensors.contains_key("layers.1.engram.embed.weight"));

    // 3. Lossless contiguous NVFP4 repack
    let nv_tmp = tempfile::tempdir().unwrap();
    pack_dsv41_checkpoint(
        src_tmp.path(),
        nv_tmp.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::Nvfp4),
    )
    .unwrap();
    let nv_m = Dsv41QuantManifest::load(nv_tmp.path()).unwrap();
    assert_eq!(nv_m.recipe, Dsv41PackRecipe::Nvfp4.as_str());
    assert_eq!(nv_m.moe_group_shift, 4);
    let nv_idx = StreamingSourceIndex::open(nv_tmp.path()).unwrap();
    assert_eq!(
        nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
        vec![2, 256, 128]
    );
    assert_eq!(
        nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale"].shape,
        vec![2, 256, 16]
    );
    assert_eq!(
        nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale_2"].shape,
        vec![2]
    );

    // 4. Spark2xW2Nvfp4: w1/w3 = AbsVq4096, w2 = untouched native NVFP4
    let w2nv_tmp = tempfile::tempdir().unwrap();
    pack_dsv41_checkpoint(
        src_tmp.path(),
        w2nv_tmp.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xW2Nvfp4),
    )
    .unwrap();
    let w2nv_m = Dsv41QuantManifest::load(w2nv_tmp.path()).unwrap();
    assert_eq!(w2nv_m.recipe, Dsv41PackRecipe::Spark2xW2Nvfp4.as_str());
    assert_eq!(w2nv_m.moe_group_shift, 8);
    for l in 0..4 {
        assert_eq!(w2nv_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
        assert_eq!(w2nv_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
        assert_eq!(w2nv_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
    }
    let w2nv_idx = StreamingSourceIndex::open(w2nv_tmp.path()).unwrap();
    assert_eq!(
        w2nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
        vec![2, 256, 80]
    );
    assert_eq!(
        w2nv_idx.tensors["layers.0.ffn.experts.w2.weight"].shape,
        vec![2, 256, 128]
    );
    assert_eq!(
        w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale"].shape,
        vec![2, 256, 16]
    );
    assert_eq!(
        w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale_2"].shape,
        vec![2]
    );

    // 5. Spark2xBackHeavy: front half [0..2) w1/w3=AbsVq4096 w2=AbsVq4d256;
    //    back half [2..4) w1/w3=AbsVq4d256 w2=Nvfp4
    let bh_tmp = tempfile::tempdir().unwrap();
    pack_dsv41_checkpoint(
        src_tmp.path(),
        bh_tmp.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xBackHeavy),
    )
    .unwrap();
    let bh_m = Dsv41QuantManifest::load(bh_tmp.path()).unwrap();
    assert_eq!(bh_m.recipe, Dsv41PackRecipe::Spark2xBackHeavy.as_str());
    for l in 0..2 {
        assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
        assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
        assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::AbsVq4d256);
    }
    for l in 2..4 {
        assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
    }
    let bh_idx = StreamingSourceIndex::open(bh_tmp.path()).unwrap();
    assert_eq!(
        bh_idx.tensors["layers.1.ffn.experts.w1.weight"].shape,
        vec![2, 256, 80]
    );
    assert_eq!(
        bh_idx.tensors["layers.1.ffn.experts.w2.weight"].shape,
        vec![2, 256, 96]
    );
    assert_eq!(
        bh_idx.tensors["layers.2.ffn.experts.w1.weight"].shape,
        vec![2, 256, 96]
    );
    assert_eq!(
        bh_idx.tensors["layers.2.ffn.experts.w2.weight"].shape,
        vec![2, 256, 128]
    );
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
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GPU vs CPU SQNR parity check across 4D-256, 8D-4096, 8D-256, 8D-16, and group_shift=7,8"
)]
#[test]
fn gpu_absvq_packer_matches_cpu_sqnr() {
    use half::f16;
    use siphon_runtime::{
        absvq::{
            dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256,
            dequant_row_absvq4096,
        },
        host_sampling::splitmix64_f32,
        nvfp4_host::fp8_e4m3_to_f32,
    };

    const E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    let n_experts = 4usize;
    let out_dim = 32usize;
    let in_dim = 512usize;
    let n_rows = n_experts * out_dim;
    let q_stride = in_dim / 2;
    let s_stride = in_dim / 16;

    // Synthesize realistic Gaussian NVFP4 weights across 4 experts with distinct gs2 scales.
    let mut rng = 0x51a0_c0de_1234_5678u64;
    let mut nvfp4_q = vec![0u8; n_rows * q_stride];
    let mut nvfp4_s = vec![0u8; n_rows * s_stride];
    let gs2 = vec![0.4f32, 0.85, 1.25, 0.6];
    let mut next_gauss = || -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..12 {
            sum += splitmix64_f32(&mut rng);
        }
        sum - 6.0
    };
    let nearest_e2m1 = |v: f32| -> u8 {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &c) in E2M1_LUT.iter().enumerate() {
            let d = (v - c).abs();
            if d < best_d {
                best_d = d;
                best = u8::try_from(i).unwrap_or(0);
            }
        }
        best
    };
    for r in 0..n_rows {
        let exp_gs = gs2[r / out_dim];
        for b in 0..s_stride {
            let mut blk = [0.0f32; 16];
            let mut amax = 0.0f32;
            for v in &mut blk {
                *v = next_gauss() * exp_gs;
                amax = amax.max(v.abs());
            }
            let target = (amax / (6.0 * exp_gs)).max(1e-4);
            let mut best_sb = 0x38u8;
            let mut best_diff = f32::INFINITY;
            for sb in 1u8..0x7Fu8 {
                let diff = (fp8_e4m3_to_f32(sb) - target).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_sb = sb;
                }
            }
            nvfp4_s[r * s_stride + b] = best_sb;
            let inv_sc = 1.0 / (fp8_e4m3_to_f32(best_sb) * exp_gs).max(1e-12);
            for j in 0..8 {
                let lo = nearest_e2m1(blk[j * 2] * inv_sc);
                let hi = nearest_e2m1(blk[j * 2 + 1] * inv_sc);
                nvfp4_q[r * q_stride + b * 8 + j] = lo | (hi << 4);
            }
        }
    }

    // Exact reference NVFP4 dequantized signal.
    let mut orig = vec![0.0f32; n_rows * in_dim];
    for r in 0..n_rows {
        let e = r / out_dim;
        dequant_nvfp4_row(
            &nvfp4_q[r * q_stride..(r + 1) * q_stride],
            &nvfp4_s[r * s_stride..(r + 1) * s_stride],
            gs2[e],
            &mut orig[r * in_dim..(r + 1) * in_dim],
        );
    }

    let compute_sqnr = |recon: &[f32]| -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&o, &r) in orig.iter().zip(recon) {
            let ov = f64::from(o);
            let dv = ov - f64::from(r);
            sig += ov * ov;
            err += dv * dv;
        }
        10.0 * (sig / err.max(1e-18)).log10()
    };

    let packer = GpuAbsVqPacker::new(0).expect("GpuAbsVqPacker init");
    for group_shift in [8u32, 7u32] {
        let n_chunks = in_dim / 256;
        let row_scales = in_dim >> group_shift;

        // 1. AbsVQ-4D-256
        let (host_codes_4d, host_scales_4d) = quantize_nvfp4_slab_to_absvq4d256(
            &nvfp4_q,
            &nvfp4_s,
            &gs2,
            n_rows,
            in_dim,
            group_shift,
        );
        let (dev_codes_4d, dev_scales_4d) = packer
            .quantize_slab(
                MoeMatrixFormat::AbsVq4d256,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            )
            .expect("GPU AbsVQ-4D-256 quant");
        assert_eq!(dev_codes_4d.len(), host_codes_4d.len());
        assert_eq!(dev_scales_4d.len(), host_scales_4d.len());
        let deq_4d = |q: &[u8], s: &[u8]| -> Vec<f32> {
            let s_f16: Vec<f16> = s
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                .collect();
            let mut out = Vec::with_capacity(n_rows * in_dim);
            for r in 0..n_rows {
                out.extend_from_slice(&dequant_row_absvq4d256(
                    &q[r * n_chunks * 96..(r + 1) * n_chunks * 96],
                    &s_f16[r * row_scales..(r + 1) * row_scales],
                    ABSVQ_4D256_CB,
                    group_shift,
                ));
            }
            out
        };
        let host_sqnr_4d = compute_sqnr(&deq_4d(&host_codes_4d, &host_scales_4d));
        let dev_sqnr_4d = compute_sqnr(&deq_4d(&dev_codes_4d, &dev_scales_4d));
        eprintln!(
            "[gpu_absvq_packer] 4D-256 (g{}): cpu_sqnr={host_sqnr_4d:.2} dB, gpu_sqnr={dev_sqnr_4d:.2} dB",
            1usize << group_shift
        );
        let min_4d_sqnr = if group_shift <= 7 { 16.0 } else { 15.8 };
        assert!(
            dev_sqnr_4d > min_4d_sqnr,
            "GPU AbsVQ-4D-256 SQNR {dev_sqnr_4d:.2} dB <= {min_4d_sqnr:.1} dB"
        );
        assert!(
            (dev_sqnr_4d - host_sqnr_4d).abs() < 0.05,
            "GPU vs CPU AbsVQ-4D-256 SQNR mismatch: gpu={dev_sqnr_4d:.2} cpu={host_sqnr_4d:.2}"
        );

        // 2. AbsVQ-8D-4096
        let (host_codes_8d, host_scales_8d) =
            quantize_nvfp4_slab_to_absvq4096(&nvfp4_q, &nvfp4_s, &gs2, n_rows, in_dim, group_shift);
        let (dev_codes_8d, dev_scales_8d) = packer
            .quantize_slab(
                MoeMatrixFormat::AbsVq4096,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            )
            .expect("GPU AbsVQ-8D-4096 quant");
        assert_eq!(dev_codes_8d.len(), host_codes_8d.len());
        assert_eq!(dev_scales_8d.len(), host_scales_8d.len());
        let deq_4096 = |q: &[u8], s: &[u8]| -> Vec<f32> {
            let s_f16: Vec<f16> = s
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                .collect();
            let mut out = Vec::with_capacity(n_rows * in_dim);
            for r in 0..n_rows {
                out.extend_from_slice(&dequant_row_absvq4096(
                    &q[r * n_chunks * 80..(r + 1) * n_chunks * 80],
                    &s_f16[r * row_scales..(r + 1) * row_scales],
                    ABSVQ_4096_CB,
                    group_shift,
                ));
            }
            out
        };
        let host_sqnr_8d = compute_sqnr(&deq_4096(&host_codes_8d, &host_scales_8d));
        let dev_sqnr_8d = compute_sqnr(&deq_4096(&dev_codes_8d, &dev_scales_8d));
        eprintln!(
            "[gpu_absvq_packer] 8D-4096 (g{}): cpu_sqnr={host_sqnr_8d:.2} dB, gpu_sqnr={dev_sqnr_8d:.2} dB",
            1usize << group_shift
        );
        assert!(
            dev_sqnr_8d > 13.0,
            "GPU AbsVQ-8D-4096 SQNR {dev_sqnr_8d:.2} dB <= 13.0 dB"
        );
        assert!(
            (dev_sqnr_8d - host_sqnr_8d).abs() < 0.25,
            "GPU vs CPU AbsVQ-8D-4096 SQNR mismatch: gpu={dev_sqnr_8d:.2} cpu={host_sqnr_8d:.2}"
        );

        // 3. AbsVQ-8D-256 (64 B/chunk: 32 x [idx: u8, sgn: u8])
        let (host_codes_8d256, host_scales_8d256) = quantize_nvfp4_slab_to_absvq8d256(
            &nvfp4_q,
            &nvfp4_s,
            &gs2,
            n_rows,
            in_dim,
            group_shift,
        );
        let (dev_codes_8d256, dev_scales_8d256) = packer
            .quantize_slab(
                MoeMatrixFormat::AbsVq8d256,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            )
            .expect("GPU AbsVQ-8D-256 quant");
        assert_eq!(dev_codes_8d256.len(), n_rows * n_chunks * 64);
        assert_eq!(dev_codes_8d256.len(), host_codes_8d256.len());
        assert_eq!(dev_scales_8d256.len(), host_scales_8d256.len());
        let deq_8d256 = |q: &[u8], s: &[u8]| -> Vec<f32> {
            let s_f16: Vec<f16> = s
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                .collect();
            let q_u16: Vec<u16> = q
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let row_u16 = n_chunks * 32;
            let mut out = Vec::with_capacity(n_rows * in_dim);
            for r in 0..n_rows {
                out.extend_from_slice(&dequant_row_absvq256(
                    &q_u16[r * row_u16..(r + 1) * row_u16],
                    &s_f16[r * row_scales..(r + 1) * row_scales],
                    ABSVQ_8D256_CB,
                    group_shift,
                ));
            }
            out
        };
        let host_sqnr_8d256 = compute_sqnr(&deq_8d256(&host_codes_8d256, &host_scales_8d256));
        let dev_sqnr_8d256 = compute_sqnr(&deq_8d256(&dev_codes_8d256, &dev_scales_8d256));
        eprintln!(
            "[gpu_absvq_packer] 8D-256 (g{}): cpu_sqnr={host_sqnr_8d256:.2} dB, gpu_sqnr={dev_sqnr_8d256:.2} dB",
            1usize << group_shift
        );
        assert!(
            dev_sqnr_8d256 > 9.5,
            "GPU AbsVQ-8D-256 SQNR {dev_sqnr_8d256:.2} dB <= 9.5 dB"
        );
        assert!(
            (dev_sqnr_8d256 - host_sqnr_8d256).abs() < 0.25,
            "GPU vs CPU AbsVQ-8D-256 SQNR mismatch: gpu={dev_sqnr_8d256:.2} cpu={host_sqnr_8d256:.2}"
        );

        // 4. AbsVQ-8D-16 (48 B/chunk: 16 B nibbles + 32 B signs)
        let (host_codes_8d16, host_scales_8d16) =
            quantize_nvfp4_slab_to_absvq8d16(&nvfp4_q, &nvfp4_s, &gs2, n_rows, in_dim, group_shift);
        let (dev_codes_8d16, dev_scales_8d16) = packer
            .quantize_slab(
                MoeMatrixFormat::AbsVq8d16,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            )
            .expect("GPU AbsVQ-8D-16 quant");
        assert_eq!(dev_codes_8d16.len(), n_rows * n_chunks * 48);
        assert_eq!(dev_codes_8d16.len(), host_codes_8d16.len());
        assert_eq!(dev_scales_8d16.len(), host_scales_8d16.len());
        let unpack_8d16 = |q: &[u8], s: &[u8]| -> Vec<f32> {
            let s_f16: Vec<f16> = s
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                .collect();
            let mut out = Vec::with_capacity(n_rows * in_dim);
            for r in 0..n_rows {
                out.extend_from_slice(&dequant_row_absvq8d16(
                    &q[r * n_chunks * 48..(r + 1) * n_chunks * 48],
                    &s_f16[r * row_scales..(r + 1) * row_scales],
                    ABSVQ_8D16_CB,
                    group_shift,
                ));
            }
            out
        };
        let host_sqnr_8d16 = compute_sqnr(&unpack_8d16(&host_codes_8d16, &host_scales_8d16));
        let dev_sqnr_8d16 = compute_sqnr(&unpack_8d16(&dev_codes_8d16, &dev_scales_8d16));
        eprintln!(
            "[gpu_absvq_packer] 8D-16  (g{}): cpu_sqnr={host_sqnr_8d16:.2} dB, gpu_sqnr={dev_sqnr_8d16:.2} dB",
            1usize << group_shift
        );
        assert!(
            dev_sqnr_8d16 > 6.5,
            "GPU AbsVQ-8D-16 SQNR {dev_sqnr_8d16:.2} dB <= 6.5 dB"
        );
        assert!(
            (dev_sqnr_8d16 - host_sqnr_8d16).abs() < 0.15,
            "GPU vs CPU AbsVQ-8D-16 SQNR mismatch: gpu={dev_sqnr_8d16:.2} cpu={host_sqnr_8d16:.2}"
        );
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

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_test_shard(&dir.join("model.safetensors"), &refs);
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
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-heavy-2.6bpw").unwrap(),
        Dsv41PackRecipe::Spark2xHeavy26Bpw
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-dense-nvfp4").unwrap(),
        Dsv41PackRecipe::Spark2xDenseNvfp4
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-2x-2.4bpw-asym").unwrap(),
        Dsv41PackRecipe::Spark2x24BpwAsym
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-1x-2bpw").unwrap(),
        Dsv41PackRecipe::Spark1x2Bpw
    );
    assert_eq!(
        Dsv41PackRecipe::parse("spark-1x-extreme").unwrap(),
        Dsv41PackRecipe::Spark1xExtreme
    );

    assert!(!Dsv41PackRecipe::Spark2xHeavy26Bpw.quantizes_dense_nvfp4());
    assert!(!Dsv41PackRecipe::Spark2x24BpwAsym.quantizes_dense_nvfp4());
    assert!(Dsv41PackRecipe::Spark2xDenseNvfp4.quantizes_dense_nvfp4());
    assert!(Dsv41PackRecipe::Spark1x2Bpw.quantizes_dense_nvfp4());
    assert!(Dsv41PackRecipe::Spark1xExtreme.quantizes_dense_nvfp4());

    assert_eq!(
        Dsv41PackRecipe::Spark2x24BpwAsym.layer_formats_for_layer(0, 40),
        (
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq4d256
        )
    );
    assert_eq!(
        Dsv41PackRecipe::Spark2x24BpwAsym.layer_formats_for_layer(39, 40),
        (
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq4d256
        )
    );

    // spark-2x-heavy-2.6bpw: w1/w3=AbsVq4096 everywhere, w2=AbsVq4d256 (0..20) & Nvfp4 (20..40)
    assert_eq!(
        Dsv41PackRecipe::Spark2xHeavy26Bpw.layer_formats_for_layer(0, 40),
        (
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq4d256
        )
    );
    assert_eq!(
        Dsv41PackRecipe::Spark2xHeavy26Bpw.layer_formats_for_layer(20, 40),
        (
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::Nvfp4
        )
    );
    assert_eq!(
        Dsv41PackRecipe::Spark1x2Bpw.layer_formats_for_layer(0, 40),
        (
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d256
        )
    );
    assert_eq!(
        Dsv41PackRecipe::Spark1xExtreme.layer_formats_for_layer(0, 40),
        (
            MoeMatrixFormat::AbsVq8d16,
            MoeMatrixFormat::AbsVq8d16,
            MoeMatrixFormat::AbsVq8d256
        )
    );
}

#[test]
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

    // Verify merged manifest & index JSON.
    let m = Dsv41QuantManifest::load(delta_tmp.path()).unwrap();
    assert_eq!(m.recipe, Dsv41PackRecipe::Spark2xBackHeavy.as_str());
    for l in 2..4 {
        assert_eq!(m.layers[&l].w1, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(m.layers[&l].w3, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
    }

    let idx_text =
        fs::read_to_string(delta_tmp.path().join("model.safetensors.index.json")).unwrap();
    let idx_val: Value = serde_json::from_str(&idx_text).unwrap();
    let wm = idx_val["weight_map"].as_object().unwrap();
    assert_eq!(
        wm["layers.2.ffn.experts.w2.weight"].as_str(),
        Some("siphon-delta-w2-layer-02.safetensors")
    );
    assert_eq!(
        wm["layers.3.ffn.experts.w2.weight_scale_2"].as_str(),
        Some("siphon-delta-w2-layer-03.safetensors")
    );
    assert!(!wm.contains_key("layers.2.ffn.experts.w2.scale"));
    assert!(
        wm["layers.2.ffn.experts.w1.weight"]
            .as_str()
            .unwrap()
            .starts_with("model-")
    );

    // Verify native `SafetensorsShardIndex::open` resolves upgraded NVFP4 `w2` (not old AbsVQ)!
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
            assert_eq!((num_experts, out_dim, in_dim), (2, 256, 256));
            assert_eq!(weight.len(), 2 * 256 * 128);
            assert_eq!(weight_scale.len(), 2 * 256 * 16);
            assert!((weight_scale_2[0] - 0.5).abs() < 1e-6);
            assert!((weight_scale_2[1] - 0.75).abs() < 1e-6);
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
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mtp_ts
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_test_shard(&dir.join(mtp_fname), &refs);
    for (name, _, _, _) in &mtp_ts {
        wm.insert(name.clone(), Value::String(mtp_fname.to_owned()));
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
        assert_eq!(full_m.t16_state_bits, Some(10));
        assert_eq!(full_m.t16_mul.as_deref(), Some("0x9597"));
        assert_eq!(full_m.mtp_layers.len(), 1);
        assert_eq!(full_m.mtp_layers[&0].w1, MoeMatrixFormat::T16K4);
        assert_eq!(full_m.mtp_layers[&0].w3, MoeMatrixFormat::T16K4);
        assert_eq!(full_m.mtp_layers[&0].w2, MoeMatrixFormat::T16K4);
        assert_eq!(full_m.mtp_layers[&0].group_shift, 8);

        let mut full_reader = SafetensorsShardIndex::open(full_tmp.path()).unwrap();
        assert!(full_reader.contains("mtp.0.attn_norm.weight"));
        assert!(full_reader.contains("mtp.0.main_proj.weight"));
        assert!(full_reader.contains("mtp.0.ffn.experts.w1.weight"));
        assert!(full_reader.contains("mtp.0.ffn.experts.w1.scale"));
        assert!(!full_reader.contains("mtp.0.ffn.experts.0.w1.weight"));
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
        det_cfg.num_hidden_layers = 4;
        det_cfg.num_nextn_predict_layers = 1;
        det_cfg.dspark_block_size = 4;
        let (has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe) =
            full_reader.detect_dsv41_moe_families(0, 4, &det_cfg, Some(&full_m));
        assert!(!has_bf16);
        assert!(
            has_absvq,
            "detect_dsv41_moe_families must detect T16 in mtp_layers"
        );
        assert!(!has_mxfp4);
        assert!(has_nvfp4_pe);

        let mtp_w1 = full_reader
            .load_packed_slab_experts("mtp.0.ffn", "w1", MoeMatrixFormat::T16K4, 8, 256, 256, 2)
            .unwrap();
        assert!(matches!(mtp_w1, Dsv41ExpertWeight::T16K4 { .. }));

        // 2. Two-step fast repack: first pack backbone to T16 K=4 WITHOUT --mtp-t16, then
        //    run fast `--repack-mtp-only --mtp-t16 3` into a new directory.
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
        assert_eq!(repack_sum.num_shards, 1);
        assert!(repack_sum.num_reused_shards >= 6);
        assert!(
            repack_tmp
                .path()
                .join("siphon-mtp-00.safetensors")
                .is_file()
        );
        assert!(
            !repack_tmp.path().join(&old_mtp_shard).exists(),
            "old raw MTP shard `{old_mtp_shard}` must NOT be hardlinked into repack dst"
        );

        let repack_m = Dsv41QuantManifest::load(repack_tmp.path()).unwrap();
        assert_eq!(repack_m.layers.len(), 4);
        assert_eq!(repack_m.mtp_layers.len(), 1);
        assert_eq!(repack_m.mtp_layers[&0].w1, MoeMatrixFormat::T16K3);
        assert_eq!(repack_m.mtp_layers[&0].w3, MoeMatrixFormat::T16K3);
        assert_eq!(repack_m.mtp_layers[&0].w2, MoeMatrixFormat::T16K3);
        assert_eq!(repack_m.mtp_layers[&0].group_shift, 8);

        let repack_idx: Value = serde_json::from_str(
            &fs::read_to_string(repack_tmp.path().join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let repack_total_size = repack_idx["metadata"]["total_size"].as_u64().unwrap();
        assert!(
            repack_total_size < base_total_size,
            "repacked T16-K3 MTP checkpoint ({repack_total_size}) must be smaller than raw MTP ({base_total_size})"
        );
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
