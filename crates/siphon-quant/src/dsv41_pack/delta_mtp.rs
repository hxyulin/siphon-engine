//! Delta-only checkpoint upgrade and fast MTP-only T16 repack routines for DeepSeek-V4.1.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};

use super::{
    DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec, Dsv41PackOptions,
    Dsv41PackRecipe, Dsv41PackSummary, Dsv41QuantManifest, ExpertKeyMap, GpuAbsVqPacker, IndexFile,
    IndexMetadata, PartitionedMtpKeys, ShardReaderPool, StreamingShardWriter, StreamingSourceIndex,
    copy_metadata_assets, hardlink_or_symlink_shard, pack_layer_expert_proj,
    pack_layer_expert_proj_to_weight, parse_expert_subpath, parse_layer_index, partition_mtp_keys,
    push_expert_weight_to_writer, read_config_layer_count, resolve_mtp_t16_ldlq_cfg,
    resolve_pack_ldlq_tokens, t16_format_from_k, write_pending_to_shard_path,
};
use crate::{
    dsv41_eval::Dsv41CalibStreamer,
    dsv41_ldlq::{Dsv41LdlqConfig, LayerLdlqFactors, OutputGainMode},
};
use serde_json::Value;
use siphon_runtime::absvq::MoeMatrixFormat;

/// Delta-only checkpoint/stage upgrade: re-packs ONLY changed routed-expert projections from
/// `src_dir` into `siphon-delta-{proj}-layer-{l:02}.safetensors` shards (whose prefix `'s' > 'm'`
/// ensures `SafetensorsShardIndex::open` deterministically overrides superseded tensors inside
/// unchanged `model-*.safetensors` shards), hardlinks unchanged shards from `base_dir` to
/// `dst_dir`, and writes updated `model.safetensors.index.json` + `dsv41_quant.json`.
#[expect(
    clippy::too_many_lines,
    reason = "diffs base manifest against target recipe, packs only changed (layer, proj) slabs into delta shards, hardlinks unchanged shards, and merges index/manifest"
)]
pub(super) fn pack_dsv41_delta(
    src_dir: &Path,
    base_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    let t0 = Instant::now();
    if let Some(ref m) = opts.only_matrix {
        ensure!(
            matches!(m.as_str(), "w1" | "w2" | "w3"),
            "invalid only_matrix `{m}`; expected one of: w1, w2, w3"
        );
    }

    let base_manifest = Dsv41QuantManifest::load(base_dir)
        .with_context(|| format!("loading base manifest from {}", base_dir.display()))?;
    let base_index_path = base_dir.join("model.safetensors.index.json");
    let base_index_text = fs::read_to_string(&base_index_path)
        .with_context(|| format!("reading {}", base_index_path.display()))?;
    let base_index_root: Value = serde_json::from_str(&base_index_text)
        .with_context(|| format!("parsing {}", base_index_path.display()))?;
    let mut merged_weight_map: BTreeMap<String, String> = base_index_root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", base_index_path.display()))?
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
        .collect();

    let src_index = StreamingSourceIndex::open(src_dir)?;
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, String, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in src_index.tensors.keys() {
        if let Some((l, sub)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
            if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                layer_experts
                    .entry(l)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            }
        }
    }

    let num_hidden_layers = read_config_layer_count(src_dir, max_layer)?;
    ensure!(
        base_manifest.num_hidden_layers == num_hidden_layers,
        "base manifest num_hidden_layers ({}) != source ({num_hidden_layers})",
        base_manifest.num_hidden_layers
    );
    let effective_stage = opts.stage.or(base_manifest.stage);
    let (stage_start, stage_end) = match effective_stage {
        None => (0, num_hidden_layers),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            (s, e)
        }
    };

    fs::create_dir_all(dst_dir)
        .with_context(|| format!("creating delta output directory {}", dst_dir.display()))?;

    let target_gs = opts.recipe.group_shift();
    let mut manifest_layers = base_manifest.layers.clone();
    let mut delta_shard_names: BTreeSet<String> = BTreeSet::new();
    let mut total_delta_written_bytes = 0u64;

    // Identify changed (layer, proj) pairs before initializing CUDA packer.
    let mut work_items: Vec<(usize, &'static str, MoeMatrixFormat)> = Vec::new();
    for l in stage_start..stage_end {
        let (w1_t, w3_t, w2_t) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let base_spec = manifest_layers.get(&l).cloned();
        for (proj, target_fmt) in [("w1", w1_t), ("w3", w3_t), ("w2", w2_t)] {
            if let Some(ref only) = opts.only_matrix
                && only != proj
            {
                continue;
            }
            let changed = match &base_spec {
                None => true,
                Some(spec) => {
                    let cur_fmt = match proj {
                        "w1" => spec.w1,
                        "w3" => spec.w3,
                        "w2" => spec.w2,
                        _ => unreachable!(),
                    };
                    cur_fmt != target_fmt
                        || (target_fmt != MoeMatrixFormat::Nvfp4 && spec.group_shift != target_gs)
                }
            };
            if changed {
                work_items.push((l, proj, target_fmt));
            }
        }
    }

    let needs_absvq = work_items
        .iter()
        .any(|&(_, _, fmt)| fmt.rotated_chunk_bytes().is_some());
    let mut cal_streamer = if opts.ldlq.enabled && needs_absvq {
        let cal_tokens = resolve_pack_ldlq_tokens(src_dir, opts)?;
        Some(Dsv41CalibStreamer::open(
            src_dir,
            &cal_tokens,
            64 * 1024 * 1024,
        )?)
    } else {
        None
    };
    let gpu_packer: Option<GpuAbsVqPacker> = if needs_absvq {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack-delta] using CUDA GPU canonical AbsVQ quantizer (laminar_quant_nvfp4_to_absvq* + laminar_ldlq_*)"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack-delta] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    } else {
        None
    };

    let mut cached_ldlq: Option<(usize, LayerLdlqFactors)> = None;
    let mut tmp_writer = StreamingShardWriter::new(dst_dir)?;
    for (idx, &(l, proj, target_fmt)) in work_items.iter().enumerate() {
        let item_t0 = Instant::now();
        let exp_map = layer_experts
            .get(&l)
            .ok_or_else(|| anyhow::anyhow!("delta pack: missing routed experts for layer {l}"))?;
        let n_experts = exp_map
            .keys()
            .map(|(e, _, _)| *e)
            .max()
            .map_or(0, |m| m + 1);
        ensure!(n_experts > 0, "layer {l}: no routed experts found");

        if let Some(ref mut streamer) = cal_streamer
            && cached_ldlq.as_ref().is_none_or(|(cl, _)| *cl != l)
        {
            let lf = streamer.collect_layer_factors(l, &opts.ldlq)?;
            cached_ldlq = Some((l, lf));
        }

        let mut pool = ShardReaderPool::new();
        pack_layer_expert_proj(
            l,
            proj,
            n_experts,
            target_fmt,
            target_gs,
            exp_map,
            &src_index,
            &mut pool,
            &mut tmp_writer,
            gpu_packer.as_ref(),
            cached_ldlq.as_ref().map(|(_, lf)| lf),
            &opts.ldlq,
            opts.t16_codebook,
            opts.t16_ue4m4_scales,
        )?;

        // Prefix `siphon-delta-...` sorts lexicographically AFTER `model-...` so
        // `SafetensorsShardIndex::open` always resolves upgraded keys to the delta shard.
        let delta_fname = format!("siphon-delta-{proj}-layer-{l:02}.safetensors");
        let delta_path = dst_dir.join(&delta_fname);
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&delta_path, &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;

        // Remove superseded tensor keys for this (layer, proj) before inserting new keys.
        for suf in ["weight", "scale", "weight_scale", "weight_scale_2"] {
            merged_weight_map.remove(&format!("layers.{l}.ffn.experts.{proj}.{suf}"));
        }
        for name in written_names {
            merged_weight_map.insert(name, delta_fname.clone());
        }
        delta_shard_names.insert(delta_fname);
        total_delta_written_bytes += shard_bytes;

        let entry = manifest_layers.entry(l).or_insert(Dsv41LayerQuantSpec {
            w1: target_fmt,
            w3: target_fmt,
            w2: target_fmt,
            group_shift: target_gs,
            t16_codebook: None,
        });
        match proj {
            "w1" => entry.w1 = target_fmt,
            "w3" => entry.w3 = target_fmt,
            "w2" => entry.w2 = target_fmt,
            _ => unreachable!(),
        }
        if target_fmt != MoeMatrixFormat::Nvfp4 {
            entry.group_shift = target_gs;
        }

        eprintln!(
            "[pack-delta] {}/{} L{l}.{proj} -> {target_fmt:?} ({:.2} GiB in {:.1}s)",
            idx + 1,
            work_items.len(),
            shard_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            item_t0.elapsed().as_secs_f64()
        );
    }

    // Hardlink (or re-symlink) unchanged base shards still referenced by `merged_weight_map`.
    let same_dir = fs::canonicalize(base_dir).ok() == fs::canonicalize(dst_dir).ok();
    let mut reused_shards: BTreeSet<String> = BTreeSet::new();
    for fname in merged_weight_map.values() {
        if delta_shard_names.contains(fname) {
            continue;
        }
        reused_shards.insert(fname.clone());
    }
    if !same_dir {
        for fname in &reused_shards {
            let p = Path::new(fname);
            if p.is_absolute() {
                continue;
            }
            let src_shard = base_dir.join(fname);
            let dst_shard = dst_dir.join(fname);
            if src_shard.exists() || src_shard.symlink_metadata().is_ok() {
                hardlink_or_symlink_shard(&src_shard, &dst_shard)?;
            }
        }
    }

    // Compute total_size across all referenced shards in dst_dir.
    let mut total_index_size = 0u64;
    let unique_shards: BTreeSet<&String> = merged_weight_map.values().collect();
    for fname in unique_shards {
        let p = Path::new(fname);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            dst_dir.join(fname)
        };
        if let Ok(meta) = fs::metadata(&full) {
            total_index_size += meta.len();
        }
    }

    let index = IndexFile {
        metadata: IndexMetadata {
            total_size: total_index_size,
        },
        weight_map: merged_weight_map,
    };
    let num_tensors = index.weight_map.len();
    fs::write(
        dst_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index)?,
    )?;

    let has_t16 = manifest_layers
        .values()
        .chain(base_manifest.mtp_layers.values())
        .any(|s| s.w1.is_t16() || s.w3.is_t16() || s.w2.is_t16());
    let output_gain_correction = if opts.ldlq.output_gain == OutputGainMode::Off {
        base_manifest.output_gain_correction.clone()
    } else {
        Some(opts.ldlq.output_gain.as_str().to_owned())
    };
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: opts.recipe.as_str().to_owned(),
        moe_group_shift: target_gs,
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: effective_stage,
        layers: manifest_layers,
        mtp_layers: base_manifest.mtp_layers.clone(),
        engram_shards: base_manifest.engram_shards.clone(),
        t16_state_bits: has_t16.then_some(opts.t16_codebook.state_bits()),
        t16_mul: has_t16.then(|| "0x9597".to_owned()),
        t16_codebook: has_t16.then_some(opts.t16_codebook),
        output_gain_correction,
    };
    fs::write(
        dst_dir.join(DSV41_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    if !same_dir {
        copy_metadata_assets(base_dir, dst_dir)?;
    }

    Ok(Dsv41PackSummary {
        recipe: opts.recipe,
        stage: effective_stage,
        num_shards: delta_shard_names.len(),
        num_reused_shards: reused_shards.len(),
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes: total_delta_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Fast MTP-only repack for an already-packed DeepSeek-V4.1 checkpoint: hardlinks/reuses all
/// unchanged backbone/embed/head/engram shards from `src_dir` and rewrites ONLY `mtp.*` into
/// dedicated `siphon-mtp-{m:02}.safetensors` shards with `T16` (`K=2..=8`, `g256`,
/// `data-free-var`) routed experts.
#[expect(
    clippy::too_many_lines,
    reason = "repacks only mtp.* shards from an existing checkpoint, omits obsolete raw MTP shards, hardlinks unchanged shards, and updates index + manifest"
)]
pub(super) fn pack_dsv41_repack_mtp_only(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    let t0 = Instant::now();
    let mtp_k = opts
        .mtp_t16_k
        .ok_or_else(|| anyhow::anyhow!("--repack-mtp-only requires --mtp-t16 <K> (K in 2..=8)"))?;
    let mtp_fmt = t16_format_from_k(mtp_k)?;

    let base_manifest = Dsv41QuantManifest::load_optional(src_dir)?;
    let src_index = StreamingSourceIndex::open(src_dir)?;

    let mut merged_weight_map: BTreeMap<String, String> = {
        let index_path = src_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            root.get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", index_path.display()))?
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                .collect()
        } else {
            src_index
                .tensors
                .iter()
                .map(|(k, loc)| {
                    let fname = loc
                        .shard_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map_or_else(
                            || loc.shard_path.to_string_lossy().into_owned(),
                            ToOwned::to_owned,
                        );
                    (k.clone(), fname)
                })
                .collect()
        }
    };

    let mut mtp_keys: Vec<String> = Vec::new();
    let mut max_layer: Option<usize> = None;
    for name in src_index.tensors.keys() {
        if name.starts_with("mtp.") {
            mtp_keys.push(name.clone());
        } else if let Some((l, _)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
        }
    }
    let PartitionedMtpKeys {
        non_expert: mtp_non_expert,
        experts: mtp_experts,
        other: mtp_other,
    } = partition_mtp_keys(&mtp_keys);
    ensure!(
        !mtp_experts.is_empty(),
        "repack_mtp_only: no raw per-expert mtp.{{m}}.ffn.experts.{{e}}.* tensors found in {}",
        src_dir.display()
    );

    let num_hidden_layers = match &base_manifest {
        Some(m) => m.num_hidden_layers,
        None => read_config_layer_count(src_dir, max_layer)?,
    };

    fs::create_dir_all(dst_dir)
        .with_context(|| format!("creating MTP repack output directory {}", dst_dir.display()))?;

    let gpu_packer: Option<GpuAbsVqPacker> = {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack-mtp] using CUDA GPU canonical T16 quantizer for mtp.* experts"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack-mtp] CUDA GPU quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    };

    // Remove all old `mtp.*` entries so obsolete raw-MTP-only shards are not carried over.
    merged_weight_map.retain(|k, _| !k.starts_with("mtp."));

    let mtp_ldlq_cfg = resolve_mtp_t16_ldlq_cfg(&opts.ldlq);
    let mut tmp_writer = StreamingShardWriter::new(dst_dir)?;
    let mut new_mtp_shards: BTreeSet<String> = BTreeSet::new();
    let mut manifest_mtp_layers = BTreeMap::new();
    let mut total_mtp_written_bytes = 0u64;

    let mtp_indices: BTreeSet<usize> = mtp_non_expert
        .keys()
        .chain(mtp_experts.keys())
        .copied()
        .collect();
    for m in mtp_indices {
        let m_t0 = Instant::now();
        let packed = pack_mtp_layer_into_writer(
            m,
            mtp_fmt,
            mtp_non_expert.get(&m).map_or(&[], Vec::as_slice),
            mtp_experts.get(&m),
            &src_index,
            &mut tmp_writer,
            gpu_packer.as_ref(),
            &mtp_ldlq_cfg,
            opts.t16_codebook,
            opts.t16_ue4m4_scales,
            false,
        )?;
        let shard_fname = format!("siphon-mtp-{m:02}.safetensors");
        let shard_path = dst_dir.join(&shard_fname);
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&shard_path, &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;

        for name in written_names {
            merged_weight_map.insert(name, shard_fname.clone());
        }
        new_mtp_shards.insert(shard_fname);
        total_mtp_written_bytes += shard_bytes;
        if packed {
            manifest_mtp_layers.insert(
                m,
                Dsv41LayerQuantSpec {
                    w1: mtp_fmt,
                    w3: mtp_fmt,
                    w2: mtp_fmt,
                    group_shift: 8,
                    t16_codebook: Some(opts.t16_codebook),
                },
            );
        }
        eprintln!(
            "[pack-mtp] mtp.{m} -> {mtp_fmt:?} ({:.2} GiB in {:.1}s)",
            shard_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            m_t0.elapsed().as_secs_f64()
        );
    }

    if !mtp_other.is_empty() {
        let mut pool = ShardReaderPool::new();
        for name in &mtp_other {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            tmp_writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
        }
        let shard_fname = "siphon-mtp-misc.safetensors".to_owned();
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&dst_dir.join(&shard_fname), &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;
        for name in written_names {
            merged_weight_map.insert(name, shard_fname.clone());
        }
        new_mtp_shards.insert(shard_fname);
        total_mtp_written_bytes += shard_bytes;
    }

    // Hardlink (or re-symlink) ONLY the unchanged non-MTP shards still referenced by weight_map.
    let same_dir = fs::canonicalize(src_dir).ok() == fs::canonicalize(dst_dir).ok();
    let mut reused_shards: BTreeSet<String> = BTreeSet::new();
    for fname in merged_weight_map.values() {
        if new_mtp_shards.contains(fname) {
            continue;
        }
        reused_shards.insert(fname.clone());
    }
    if !same_dir {
        for fname in &reused_shards {
            let p = Path::new(fname);
            if p.is_absolute() {
                continue;
            }
            let src_shard = src_dir.join(fname);
            let dst_shard = dst_dir.join(fname);
            if src_shard.exists() || src_shard.symlink_metadata().is_ok() {
                hardlink_or_symlink_shard(&src_shard, &dst_shard)?;
            }
        }
    }

    let mut total_index_size = 0u64;
    let unique_shards: BTreeSet<&String> = merged_weight_map.values().collect();
    for fname in unique_shards {
        let p = Path::new(fname);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            dst_dir.join(fname)
        };
        if let Ok(meta) = fs::metadata(&full) {
            total_index_size += meta.len();
        }
    }

    let index = IndexFile {
        metadata: IndexMetadata {
            total_size: total_index_size,
        },
        weight_map: merged_weight_map,
    };
    let num_tensors = index.weight_map.len();
    fs::write(
        dst_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index)?,
    )?;

    let (recipe_str, moe_group_shift, contiguous_moe_slabs, stage, layers, engram_shards, gain_str) =
        match base_manifest {
            Some(bm) => (
                bm.recipe,
                bm.moe_group_shift,
                bm.contiguous_moe_slabs,
                bm.stage,
                bm.layers,
                bm.engram_shards,
                bm.output_gain_correction
                    .or_else(|| Some(mtp_ldlq_cfg.output_gain.as_str().to_owned())),
            ),
            None => (
                opts.recipe.as_str().to_owned(),
                8,
                true,
                opts.stage,
                BTreeMap::new(),
                BTreeMap::new(),
                Some(mtp_ldlq_cfg.output_gain.as_str().to_owned()),
            ),
        };
    let recipe = Dsv41PackRecipe::parse(&recipe_str).unwrap_or(opts.recipe);
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: recipe_str,
        moe_group_shift,
        contiguous_moe_slabs,
        num_hidden_layers,
        stage,
        layers,
        mtp_layers: manifest_mtp_layers,
        engram_shards,
        t16_state_bits: Some(opts.t16_codebook.state_bits()),
        t16_mul: Some("0x9597".to_owned()),
        t16_codebook: Some(opts.t16_codebook),
        output_gain_correction: gain_str,
    };
    fs::write(
        dst_dir.join(DSV41_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    if !same_dir {
        copy_metadata_assets(src_dir, dst_dir)?;
    }

    Ok(Dsv41PackSummary {
        recipe,
        stage,
        num_shards: new_mtp_shards.len(),
        num_reused_shards: reused_shards.len(),
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes: total_mtp_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "copies/quantizes non-expert mtp.{m}.* and quantizes mtp.{m}.ffn.experts.* to T16 slabs into StreamingShardWriter"
)]
pub(super) fn pack_mtp_layer_into_writer(
    mtp_idx: usize,
    mtp_fmt: MoeMatrixFormat,
    non_expert_keys: &[String],
    experts_map: Option<&ExpertKeyMap>,
    src_index: &StreamingSourceIndex,
    writer: &mut StreamingShardWriter,
    gpu_packer: Option<&GpuAbsVqPacker>,
    mtp_ldlq_cfg: &Dsv41LdlqConfig,
    t16_codebook: super::T16Codebook,
    t16_ue4m4_scales: bool,
    quant_dense_nvfp4: bool,
) -> Result<bool> {
    let mut pool = ShardReaderPool::new();
    let mut skipped_scales: BTreeSet<String> = BTreeSet::new();
    let is_mtp_nvfp4_target = |weight_key: &str| -> bool {
        weight_key.ends_with(".attn.wq_b.weight")
            || weight_key.ends_with(".attn.wo_a.weight")
            || weight_key.ends_with(".attn.wo_b.weight")
            || weight_key.ends_with(".ffn.shared_experts.w1.weight")
            || weight_key.ends_with(".ffn.shared_experts.w2.weight")
            || weight_key.ends_with(".ffn.shared_experts.w3.weight")
            || weight_key.ends_with(".main_proj.weight")
    };
    if quant_dense_nvfp4 {
        for name in non_expert_keys {
            if !is_mtp_nvfp4_target(name) {
                continue;
            }
            let prefix = name.trim_end_matches(".weight");
            let scale_key = format!("{prefix}.scale");
            let w_loc = &src_index.tensors[name];
            if w_loc.shape.len() != 2 || !w_loc.shape[1].is_multiple_of(16) {
                continue;
            }
            let out_dim = w_loc.shape[0];
            let in_dim = w_loc.shape[1];
            let w_bytes = pool.read_tensor_bytes(w_loc)?;
            let lin = match w_loc.dtype.as_str() {
                "F8_E4M3" | "U8" if src_index.tensors.contains_key(&scale_key) => {
                    let s_bytes = pool.read_tensor_bytes(&src_index.tensors[&scale_key])?;
                    skipped_scales.insert(scale_key);
                    siphon_runtime::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
                        weight: w_bytes,
                        scale: s_bytes,
                        out_dim,
                        in_dim,
                    }
                }
                "BF16" => siphon_runtime::dsv41::Dsv41LinearWeight::Bf16 {
                    data: w_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect(),
                    out_dim,
                    in_dim,
                },
                _ => continue,
            };
            if let siphon_runtime::dsv41::Dsv41LinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim,
            } = crate::dsv41_eval::quantize_linear_to_nvfp4(&lin)?
            {
                skipped_scales.insert(name.clone());
                writer.push(
                    format!("{prefix}.weight"),
                    "U8".to_owned(),
                    vec![out_dim, in_dim / 2],
                    weight,
                );
                writer.push(
                    format!("{prefix}.weight_scale"),
                    "F8_E4M3".to_owned(),
                    vec![out_dim, in_dim / 16],
                    scale,
                );
                writer.push(
                    format!("{prefix}.weight_scale_2"),
                    "F32".to_owned(),
                    vec![1],
                    gs2.to_le_bytes().to_vec(),
                );
            }
        }
    }
    for name in non_expert_keys {
        if skipped_scales.contains(name) {
            continue;
        }
        let loc = &src_index.tensors[name];
        let data = pool.read_tensor_bytes(loc)?;
        writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
    }
    let Some(exp_map) = experts_map else {
        return Ok(false);
    };
    let n_experts = exp_map
        .keys()
        .map(|(e, _, _)| *e)
        .max()
        .map_or(0, |m| m + 1);
    ensure!(n_experts > 0, "mtp.{mtp_idx}: no routed experts found");
    let ffn_prefix = format!("mtp.{mtp_idx}.ffn");
    for proj in ["w1", "w3", "w2"] {
        let ew = pack_layer_expert_proj_to_weight(
            mtp_idx,
            proj,
            n_experts,
            mtp_fmt,
            8,
            exp_map,
            src_index,
            &mut pool,
            gpu_packer,
            None,
            mtp_ldlq_cfg,
            t16_codebook,
        )?;
        push_expert_weight_to_writer(&ffn_prefix, proj, ew, t16_ue4m4_scales, writer)?;
    }
    Ok(true)
}
