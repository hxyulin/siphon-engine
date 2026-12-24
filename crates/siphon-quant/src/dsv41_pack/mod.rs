//! Streaming sharded checkpoint packer for DeepSeek-V4.1-Flash producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `dsv41_quant.json`),
//! supporting stage-split output and delta-only upgrades with `< 16 GB` peak host RAM.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::Value;

use crate::{
    dsv41_eval::Dsv41CalibStreamer,
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, OutputGainMode,
        quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
    },
};
use siphon_runtime::{
    absvq::{
        MoeMatrixFormat, quantize_nvfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq8d16,
        quantize_nvfp4_slab_to_absvq8d256, quantize_nvfp4_slab_to_absvq4096,
    },
    dsv41::Dsv41Config,
};

mod delta_mtp;
mod dfly2;
mod gpu_quantizer;
mod recipes;
pub(crate) use crate::streaming_io;
#[cfg(test)]
mod tests;

use delta_mtp::{
    open_gpu_packer_logged, pack_dsv41_delta, pack_dsv41_repack_mtp_only,
    pack_mtp_layer_into_writer,
};
pub use dfly2::{
    DFLY2_DEFAULT_FP8_MIN_NUMEL, DFLY2_MANIFEST_FILENAME, DFLY2_MANIFEST_FORMAT, Dfly2PackSummary,
    Dfly2QuantConfig, Dfly2QuantManifest, dequantize_fp8_b32_ue8m0_to_f32, pack_dfly2_dir,
    pack_dfly2_dir_with_config, quantize_bf16_to_fp8_b32_ue8m0,
};
pub(crate) use gpu_quantizer::AutoAbsVqQuantizer;
use gpu_quantizer::GpuAbsVqPacker;
use recipes::MAX_MISC_SHARD_BYTES;
pub use recipes::{
    DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec, Dsv41PackOptions,
    Dsv41PackRecipe, Dsv41PackSummary, Dsv41QuantManifest, T16Codebook,
};
use streaming_io::{
    IndexFile, IndexMetadata, PendingTensor, ShardReaderPool, StreamingShardWriter,
    StreamingSourceIndex,
};
// ---------------------------------------------------------------------------
// Tensor classification & layer packing helpers
// ---------------------------------------------------------------------------

fn parse_prefixed_index<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let (idx_s, rest) = name.strip_prefix(prefix)?.split_once('.')?;
    Some((idx_s.parse().ok()?, rest))
}

pub(super) fn parse_layer_index(name: &str) -> Option<(usize, &str)> {
    parse_prefixed_index(name, "layers.")
}

pub(super) fn parse_mtp_index(name: &str) -> Option<(usize, &str)> {
    parse_prefixed_index(name, "mtp.")
}

pub(super) fn t16_format_from_k(k_bits: u32) -> Result<MoeMatrixFormat> {
    crate::t16_pack::t16_format_for_k(k_bits)
}

pub(super) fn resolve_mtp_t16_ldlq_cfg(base: &Dsv41LdlqConfig) -> Dsv41LdlqConfig {
    let gain = match base.output_gain {
        OutputGainMode::Off | OutputGainMode::HessianVar => OutputGainMode::DataFreeVar,
        OutputGainMode::Hessian => OutputGainMode::DataFree,
        other => other,
    };
    Dsv41LdlqConfig::disabled().with_output_gain(gain)
}

pub(super) type ExpertKeyMap = BTreeMap<(usize, String, String), String>;

pub(super) struct PartitionedMtpKeys {
    non_expert: BTreeMap<usize, Vec<String>>,
    experts: BTreeMap<usize, ExpertKeyMap>,
    other: Vec<String>,
}

pub(super) fn partition_mtp_keys(mtp_keys: &[String]) -> PartitionedMtpKeys {
    let mut non_expert: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut experts: BTreeMap<usize, ExpertKeyMap> = BTreeMap::new();
    let mut other: Vec<String> = Vec::new();
    for name in mtp_keys {
        if let Some((m, sub)) = parse_mtp_index(name) {
            if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                experts
                    .entry(m)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            } else {
                non_expert.entry(m).or_default().push(name.clone());
            }
        } else {
            other.push(name.clone());
        }
    }
    PartitionedMtpKeys {
        non_expert,
        experts,
        other,
    }
}

/// Parses `ffn.experts.<E>.w{1,2,3}.<suffix>` returning `(expert_idx, proj, suffix)`.
pub(super) fn parse_expert_subpath(subpath: &str) -> Option<(usize, &str, &str)> {
    let rest = subpath.strip_prefix("ffn.experts.")?;
    let dot1 = rest.find('.')?;
    let expert_idx: usize = rest[..dot1].parse().ok()?;
    let after_e = &rest[dot1 + 1..];
    let dot2 = after_e.find('.')?;
    let proj = &after_e[..dot2];
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    Some((expert_idx, proj, &after_e[dot2 + 1..]))
}

pub(crate) fn read_config_layer_count(
    src_dir: &Path,
    discovered_max_layer: Option<usize>,
) -> Result<usize> {
    let cfg_path = src_dir.join("config.json");
    if cfg_path.is_file() {
        let text = fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let inner = root.get("text_config").unwrap_or(&root);
        if let Some(n) = inner
            .get("num_hidden_layers")
            .or_else(|| root.get("num_hidden_layers"))
            .and_then(Value::as_u64)
        {
            return Ok(usize::try_from(n)?);
        }
    }
    discovered_max_layer.map(|m| m + 1).ok_or_else(|| {
        anyhow::anyhow!(
            "cannot determine num_hidden_layers from {}",
            src_dir.display()
        )
    })
}

pub(crate) fn copy_metadata_assets(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    const FILES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "vocab.json",
        "merges.txt",
        "engram_token_map.bin",
    ];
    for fname in FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(fname))
                .with_context(|| format!("copying {} to {}", src.display(), dst_dir.display()))?;
        }
    }
    Ok(())
}

fn link_engram_shard(src_shard: &Path, dst_dir: &Path, layer_id: usize) -> String {
    let canonical = fs::canonicalize(src_shard).unwrap_or_else(|_| src_shard.to_path_buf());
    let link_name = format!("engram-layer-{layer_id}.safetensors");
    let link_path = dst_dir.join(&link_name);
    if link_path.exists() || link_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&link_path);
    }
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(&canonical, &link_path).is_ok() {
            return link_name;
        }
    }
    canonical.to_string_lossy().into_owned()
}

fn write_pending_to_shard_path(
    path: &Path,
    pending: &[PendingTensor],
) -> Result<(Vec<String>, u64)> {
    let (bytes, names) = crate::streaming_io::write_pending_to_shard_path(path, pending)?;
    Ok((names, bytes))
}

pub(super) fn hardlink_or_symlink_shard(src_path: &Path, dst_path: &Path) -> Result<()> {
    if dst_path.exists() || dst_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(dst_path);
    }
    // Preserve symlinked Engram shards as symlinks rather than dereferencing.
    if let Ok(meta) = fs::symlink_metadata(src_path)
        && meta.file_type().is_symlink()
    {
        let target = fs::read_link(src_path)?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, dst_path).with_context(|| {
                format!("symlinking {} -> {}", dst_path.display(), target.display())
            })?;
            return Ok(());
        }
    }
    if fs::hard_link(src_path, dst_path).is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let canonical = fs::canonicalize(src_path).unwrap_or_else(|_| src_path.to_path_buf());
        if std::os::unix::fs::symlink(&canonical, dst_path).is_ok() {
            return Ok(());
        }
    }
    fs::copy(src_path, dst_path)
        .with_context(|| format!("copying {} -> {}", src_path.display(), dst_path.display()))?;
    Ok(())
}

/// Packs a DeepSeek-V4.1-Flash ModelOpt NVFP4 checkpoint into an AbsVQ (`3.0625` / `2.9` bpw)
/// or contiguous NVFP4 directory, optionally split into a pipeline stage `Some((start, end))`.
///
/// When `opts.delta_from` is set, runs in **delta-only upgrade mode**: only expert matrices whose
/// quantization format changed relative to `opts.delta_from` are re-packed from `src_dir` into
/// standalone `siphon-delta-{proj}-layer-{l:02}.safetensors` shards, while unchanged shards are
/// hardlinked with zero extra disk writes.
///
/// Streams one decoder layer at a time so peak host RAM stays well below `16 GB` even on the
/// full 40-layer, 384-expert checkpoint, while preserving all dense FP8-32×32-UE8M0, BF16,
/// mHC, compressor/indexer, shared expert, and MTP/DSpark weights 100% untouched.
pub(super) fn resolve_pack_ldlq_tokens(
    src_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Vec<u32>> {
    let cap = opts.ldlq.cal_tokens.max(2);
    if let Some(ref toks) = opts.ldlq_tokens
        && !toks.is_empty()
    {
        let mut out = toks.clone();
        out.truncate(cap);
        return Ok(out);
    }
    let vocab = Dsv41Config::from_dir(src_dir)?.vocab_size.max(4);
    let mut state = 0x51a0_ca1b_u64;
    let mut out = Vec::with_capacity(cap);
    for _ in 0..cap {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((state >> 32) as usize % vocab) as u32);
    }
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "streams embed/vision, per-layer MoE quantization, head/MTP, engram symlinks, and manifest generation"
)]
pub fn pack_dsv41_checkpoint(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    if opts.repack_mtp_only {
        ensure!(
            opts.delta_from.is_none(),
            "--repack-mtp-only cannot be combined with --delta-from"
        );
        return pack_dsv41_repack_mtp_only(src_dir, dst_dir, opts);
    }
    if let Some(ref base_dir) = opts.delta_from {
        return pack_dsv41_delta(src_dir, base_dir, dst_dir, opts);
    }
    let mtp_t16_fmt = opts.mtp_t16_k.map(t16_format_from_k).transpose()?;
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;

    // Classify every source tensor without reading any tensor payload bytes.
    let mut embed_keys: Vec<String> = Vec::new();
    let mut vision_keys: Vec<String> = Vec::new();
    let mut head_keys: Vec<String> = Vec::new();
    let mut mtp_keys: Vec<String> = Vec::new();
    let mut engram_keys_by_layer: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_non_expert: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, String, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;

    let target = crate::t16_pack::Dsv41PackTarget::new();
    for name in src_index.tensors.keys() {
        match crate::t16_pack::QuantPackTarget::classify_tensor(&target, name) {
            crate::t16_pack::TensorRole::Embed | crate::t16_pack::TensorRole::Other => {
                embed_keys.push(name.clone());
            }
            crate::t16_pack::TensorRole::Vision => {
                vision_keys.push(name.clone());
            }
            crate::t16_pack::TensorRole::Head => {
                head_keys.push(name.clone());
            }
            crate::t16_pack::TensorRole::AuxLayer { .. } => {
                mtp_keys.push(name.clone());
            }
            crate::t16_pack::TensorRole::LayerSidecar { layer_idx, .. } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                engram_keys_by_layer
                    .entry(layer_idx)
                    .or_default()
                    .push(name.clone());
            }
            crate::t16_pack::TensorRole::LayerRoutedExpert {
                layer_idx,
                expert_idx,
                proj,
                suffix,
            } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                layer_experts.entry(layer_idx).or_default().insert(
                    (
                        expert_idx,
                        crate::t16_pack::QuantPackTarget::proj_tensor_name(&target, proj)
                            .to_owned(),
                        suffix,
                    ),
                    name.clone(),
                );
            }
            crate::t16_pack::TensorRole::LayerDense { layer_idx, .. } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                layer_non_expert
                    .entry(layer_idx)
                    .or_default()
                    .push(name.clone());
            }
        }
    }

    let num_hidden_layers = read_config_layer_count(src_dir, max_layer)?;
    let (stage_start, stage_end) = match opts.stage {
        None => (0, num_hidden_layers),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            (s, e)
        }
    };
    let is_first_stage = stage_start == 0;
    let is_last_stage = stage_end == num_hidden_layers;

    let mut writer = StreamingShardWriter::new(dst_dir)?;

    // Helper to copy a group of untouched tensors (optionally quantizing `embed.weight` -> INT8
    // or `head.weight` -> NVFP4 when requested) and flush.
    let copy_group_with_opts = |keys: &[String],
                                writer: &mut StreamingShardWriter,
                                quant_embed_int8: bool,
                                quant_head_nvfp4: bool|
     -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut pool = ShardReaderPool::new();
        let mut skip_keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for name in keys {
            if skip_keys.contains(name) {
                continue;
            }
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            if quant_embed_int8
                && name == "embed.weight"
                && loc.dtype == "BF16"
                && loc.shape.len() == 2
            {
                let (rows, cols) = (loc.shape[0], loc.shape[1]);
                let (q_bytes, sc_bytes) =
                    crate::t16_pack::quantize_bf16_embed_to_int8(&data, rows, cols)?;
                writer.push_with_limit(
                    "embed.weight".to_owned(),
                    "I8".to_owned(),
                    vec![rows, cols],
                    q_bytes,
                    MAX_MISC_SHARD_BYTES,
                )?;
                writer.push_with_limit(
                    "embed.scale".to_owned(),
                    "F32".to_owned(),
                    vec![rows],
                    sc_bytes,
                    MAX_MISC_SHARD_BYTES,
                )?;
                continue;
            }
            if quant_head_nvfp4
                && name == "head.weight"
                && crate::t16_pack::try_push_dense_nvfp4(
                    name,
                    &src_index,
                    &mut pool,
                    writer,
                    Some(MAX_MISC_SHARD_BYTES),
                    &mut skip_keys,
                )?
            {
                continue;
            }
            writer.push_with_limit(
                name.clone(),
                loc.dtype.clone(),
                loc.shape.clone(),
                data,
                MAX_MISC_SHARD_BYTES,
            )?;
        }
        writer.flush_shard()?;
        Ok(())
    };
    let copy_group = |keys: &[String], writer: &mut StreamingShardWriter| -> Result<()> {
        copy_group_with_opts(keys, writer, false, false)
    };
    let is_mac_v23 = matches!(
        opts.recipe,
        Dsv41PackRecipe::T16Knapsack102GMacV2
            | Dsv41PackRecipe::T16Knapsack102GMacV3
            | Dsv41PackRecipe::T16Knapsack102GMacS12V2
    );

    // 1. Embed (included on first stage AND last stage so Stage 1 DSpark/DFly-2 has local embed!)
    if is_first_stage {
        copy_group_with_opts(&embed_keys, &mut writer, opts.int8_embed, false)?;
        if opts.include_vision {
            copy_group(&vision_keys, &mut writer)?;
        }
    } else if is_last_stage {
        let embed_only: Vec<String> = embed_keys
            .iter()
            .filter(|k| k.as_str() == "embed.weight")
            .cloned()
            .collect();
        copy_group_with_opts(&embed_only, &mut writer, opts.int8_embed, false)?;
    }

    // 2. Stream each selected backbone layer one shard at a time.
    let group_shift = opts.recipe.group_shift();
    let mut cal_streamer = if opts.ldlq.enabled && opts.recipe != Dsv41PackRecipe::Nvfp4 {
        let cal_tokens = resolve_pack_ldlq_tokens(src_dir, opts)?;
        eprintln!(
            "[pack] Hybrid LDLQ calibration enabled (damp={:.2}, cal_tokens={}, min_expert_tokens={})",
            opts.ldlq.damp,
            cal_tokens.len(),
            opts.ldlq.min_expert_tokens
        );
        Some(Dsv41CalibStreamer::open(
            src_dir,
            &cal_tokens,
            64 * 1024 * 1024,
        )?)
    } else {
        None
    };
    let gpu_packer: Option<GpuAbsVqPacker> =
        if opts.recipe == Dsv41PackRecipe::Nvfp4 && mtp_t16_fmt.is_none() {
            None
        } else {
            open_gpu_packer_logged("pack")
        };
    let mut manifest_layers = BTreeMap::new();
    let total_stage_layers = stage_end - stage_start;
    let layer_loop_t0 = Instant::now();

    for (done_idx, l) in (stage_start..stage_end).enumerate() {
        let layer_t0 = Instant::now();
        let (w1_fmt, w3_fmt, w2_fmt) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let ldlq_factors = if let Some(ref mut streamer) = cal_streamer {
            Some(streamer.collect_layer_factors(l, &opts.ldlq)?)
        } else {
            None
        };
        let mut pool = ShardReaderPool::new();

        // 2a. Copy all dense BF16 norms, mHC, gate, compressor/indexer untouched, and optionally
        //     pack eligible dense projections (`wq_b`, `wo_a`, `wo_b`, `shared_experts.{w1,w2,w3}`)
        //     to native ModelOpt NVFP4 (`4.50 bpw`) when `opts.recipe.quantizes_dense_nvfp4()`.
        if let Some(non_exp) = layer_non_expert.get(&l) {
            let plan =
                crate::t16_pack::QuantPackRecipe::layer_plan(&opts.recipe, l, num_hidden_layers);
            let quant_dense_nvfp4 = plan.quantize_dense_nvfp4;
            let mut skipped_scales: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();
            let is_dense_nvfp4_target = |weight_key: &str| -> bool {
                crate::t16_pack::QuantPackTarget::is_dense_nvfp4_target(&target, weight_key)
            };
            if quant_dense_nvfp4 {
                for name in non_exp {
                    if is_dense_nvfp4_target(name) {
                        crate::t16_pack::try_push_dense_nvfp4(
                            name,
                            &src_index,
                            &mut pool,
                            &mut writer,
                            None,
                            &mut skipped_scales,
                        )?;
                    }
                }
            }
            for name in non_exp {
                if skipped_scales.contains(name) {
                    continue;
                }
                let loc = &src_index.tensors[name];
                let data = pool.read_tensor_bytes(loc)?;
                writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
            }
        }

        // 2b. Quantize or repack routed NVFP4 experts into contiguous per-layer slabs.
        if let Some(exp_map) = layer_experts.get(&l) {
            let n_experts = exp_map
                .keys()
                .map(|(e, _, _)| *e)
                .max()
                .map_or(0, |m| m + 1);
            ensure!(n_experts > 0, "layer {l}: no routed experts found");

            for (proj, target_fmt) in [("w1", w1_fmt), ("w3", w3_fmt), ("w2", w2_fmt)] {
                pack_layer_expert_proj(
                    l,
                    proj,
                    n_experts,
                    target_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    &mut writer,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                    opts.t16_codebook,
                    opts.t16_ue4m4_scales,
                )?;
            }

            manifest_layers.insert(
                l,
                Dsv41LayerQuantSpec {
                    w1: w1_fmt,
                    w3: w3_fmt,
                    w2: w2_fmt,
                    group_shift,
                    t16_codebook: (w1_fmt.is_t16() || w3_fmt.is_t16() || w2_fmt.is_t16())
                        .then_some(opts.t16_codebook)
                        .filter(|&cb| cb != T16Codebook::BatesS10),
                },
            );
        }

        // Flush ONE output shard per decoder layer and immediately release RAM + file handles.
        writer.flush_shard()?;

        let layer_dt = layer_t0.elapsed().as_secs_f64();
        let completed = done_idx + 1;
        let rem_layers = total_stage_layers - completed;
        let avg_per_layer = layer_loop_t0.elapsed().as_secs_f64() / (completed as f64);
        let est_rem_min = (avg_per_layer * (rem_layers as f64)) / 60.0;
        eprintln!(
            "[pack] layer {completed}/{total_stage_layers} (L{l}) done in {layer_dt:.1}s (est remaining {est_rem_min:.1}m)"
        );
    }

    // 3. Head + final norm + MTP/DSpark (included on last stage / full pack; optionally quantizes
    //    `mtp.{m}.ffn.experts.*` to T16 K=2..=8 while preserving all non-expert MTP weights).
    let mut manifest_mtp_layers = BTreeMap::new();
    if is_last_stage {
        copy_group_with_opts(&head_keys, &mut writer, false, is_mac_v23)?;
        if let Some(mtp_fmt) = mtp_t16_fmt
            && !mtp_keys.is_empty()
        {
            let PartitionedMtpKeys {
                non_expert: mtp_non_expert,
                experts: mtp_experts,
                other: mtp_other,
            } = partition_mtp_keys(&mtp_keys);
            copy_group(&mtp_other, &mut writer)?;
            let mtp_ldlq_cfg = resolve_mtp_t16_ldlq_cfg(&opts.ldlq);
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
                    &mut writer,
                    gpu_packer.as_ref(),
                    &mtp_ldlq_cfg,
                    opts.t16_codebook,
                    opts.t16_ue4m4_scales,
                    is_mac_v23,
                )?;
                if packed {
                    manifest_mtp_layers.insert(
                        m,
                        Dsv41LayerQuantSpec {
                            w1: mtp_fmt,
                            w3: mtp_fmt,
                            w2: mtp_fmt,
                            group_shift: 8,
                            t16_codebook: (opts.t16_codebook != T16Codebook::BatesS10)
                                .then_some(opts.t16_codebook),
                        },
                    );
                }
                writer.flush_shard()?;
                eprintln!(
                    "[pack] mtp.{m} -> {mtp_fmt:?} done in {:.1}s",
                    m_t0.elapsed().as_secs_f64()
                );
            }
        } else {
            copy_group(&mtp_keys, &mut writer)?;
        }
    }

    // 4. Engram shards (0-byte symlink/reference for every Engram layer within stage_start..stage_end).
    let mut engram_shards = BTreeMap::new();
    for (&l, keys) in &engram_keys_by_layer {
        if l < stage_start || l >= stage_end {
            continue;
        }
        let first_loc = &src_index.tensors[&keys[0]];
        let all_same_shard = keys
            .iter()
            .all(|k| src_index.tensors[k].shard_path == first_loc.shard_path);
        ensure!(
            all_same_shard,
            "layer {l} engram tensors span multiple source shards; expected one dedicated shard"
        );
        let shard_ref = link_engram_shard(&first_loc.shard_path, dst_dir, l);
        for k in keys {
            writer.register_external(k.clone(), shard_ref.clone());
        }
        engram_shards.insert(l, shard_ref);
    }

    let (num_shards, num_tensors, total_written_bytes) = writer.finish()?;

    // 5. Write `dsv41_quant.json` manifest and copy `config.json` / `tokenizer*`.
    let has_t16 = manifest_layers
        .values()
        .chain(manifest_mtp_layers.values())
        .any(|s| s.w1.is_t16() || s.w3.is_t16() || s.w2.is_t16());
    let output_gain_correction = (opts.ldlq.output_gain != OutputGainMode::Off)
        .then(|| opts.ldlq.output_gain.as_str().to_owned());
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: opts.recipe.as_str().to_owned(),
        moe_group_shift: group_shift,
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: opts.stage,
        layers: manifest_layers,
        mtp_layers: manifest_mtp_layers,
        engram_shards,
        t16_state_bits: has_t16.then_some(opts.t16_codebook.state_bits()),
        t16_mul: has_t16.then(|| "0x9597".to_owned()),
        t16_codebook: has_t16
            .then_some(opts.t16_codebook)
            .filter(|&cb| cb != T16Codebook::BatesS10),
        output_gain_correction,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(dst_dir.join(DSV41_MANIFEST_FILENAME), manifest_json)?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Dsv41PackSummary {
        recipe: opts.recipe,
        stage: opts.stage,
        num_shards,
        num_reused_shards: 0,
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "wrapper pushing packed expert slab directly to StreamingShardWriter"
)]
fn pack_layer_expert_proj(
    layer_id: usize,
    proj: &str,
    n_experts: usize,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    exp_map: &BTreeMap<(usize, String, String), String>,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    writer: &mut StreamingShardWriter,
    gpu_packer: Option<&GpuAbsVqPacker>,
    ldlq_factors: Option<&LayerLdlqFactors>,
    ldlq_cfg: &Dsv41LdlqConfig,
    t16_codebook: T16Codebook,
    t16_ue4m4_scales: bool,
) -> Result<()> {
    let ew = pack_layer_expert_proj_to_weight(
        layer_id,
        proj,
        n_experts,
        target_fmt,
        group_shift,
        exp_map,
        src_index,
        pool,
        gpu_packer,
        ldlq_factors,
        ldlq_cfg,
        t16_codebook,
    )?;
    push_expert_weight_to_writer(
        &format!("layers.{layer_id}.ffn"),
        proj,
        ew,
        t16_ue4m4_scales,
        writer,
    )
}

pub(super) fn quantize_nvfp4_slab_cpu(
    target_fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_rows: usize,
    in_dim: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    match target_fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            quantize_nvfp4_slab_to_absvq4d256(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
        }
        MoeMatrixFormat::AbsVq4096 => {
            quantize_nvfp4_slab_to_absvq4096(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
        }
        MoeMatrixFormat::AbsVq8d256 => {
            quantize_nvfp4_slab_to_absvq8d256(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
        }
        MoeMatrixFormat::AbsVq8d16 => {
            quantize_nvfp4_slab_to_absvq8d16(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
        }
        fmt if fmt.is_qtip_v2() => siphon_runtime::qtip::quantize_nvfp4_slab_to_qtip_v2(
            fmt.qtip_v2_k_bits().expect("qtip k_bits"),
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_rows,
            in_dim,
            group_shift,
        ),
        fmt if fmt.is_t16() => siphon_runtime::t16::quantize_nvfp4_slab_to_t16(
            fmt.t16_k_bits().expect("t16 k_bits"),
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_rows,
            in_dim,
            group_shift,
        ),
        _ => unreachable!(),
    }
}

pub(crate) fn build_quant_expert_weight(
    fmt: MoeMatrixFormat,
    codes: Vec<u8>,
    scales: Vec<u16>,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
) -> siphon_runtime::dsv41::Dsv41ExpertWeight {
    use siphon_runtime::dsv41::Dsv41ExpertWeight as Ew;
    macro_rules! mk {
        ($($var:ident),+ $(,)?) => {
            match fmt {
                $(MoeMatrixFormat::$var => Ew::$var { codes, scales, num_experts, out_dim, in_dim, group_shift },)+
                _ => unreachable!(),
            }
        };
    }
    mk!(
        AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, QtipV2K3, QtipV2K4, QtipV2K5, QtipV2K6,
        QtipV2K7, T16K2, T16K3, T16K4, T16K5, T16K6, T16K7, T16K8,
    )
}

pub(crate) const fn expert_weight_format_and_gs(
    w: &siphon_runtime::dsv41::Dsv41ExpertWeight,
) -> Option<(MoeMatrixFormat, Option<u32>)> {
    use siphon_runtime::dsv41::Dsv41ExpertWeight as Ew;
    macro_rules! fmt_gs {
        ($($var:ident),+ $(,)?) => {
            match w {
                Ew::Nvfp4 { .. } => Some((MoeMatrixFormat::Nvfp4, None)),
                Ew::Mxfp4 { .. } => Some((MoeMatrixFormat::Mxfp4, None)),
                $(Ew::$var { group_shift, .. } => Some((MoeMatrixFormat::$var, Some(*group_shift))),)+
                Ew::Bf16 { .. } => None,
            }
        };
    }
    fmt_gs!(
        AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, QtipV2K3, QtipV2K4, QtipV2K5, QtipV2K6,
        QtipV2K7, T16K2, T16K3, T16K4, T16K5, T16K6, T16K7, T16K8,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "packs one (layer, proj) NVFP4 routed-expert slab into Dsv41ExpertWeight with optional Hybrid LDLQ and post-processing"
)]
fn pack_layer_expert_proj_to_weight(
    layer_id: usize,
    proj: &str,
    n_experts: usize,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    exp_map: &BTreeMap<(usize, String, String), String>,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    gpu_packer: Option<&GpuAbsVqPacker>,
    ldlq_factors: Option<&LayerLdlqFactors>,
    ldlq_cfg: &Dsv41LdlqConfig,
    t16_codebook: T16Codebook,
) -> Result<siphon_runtime::dsv41::Dsv41ExpertWeight> {
    let first_weight_key = exp_map
        .get(&(0, proj.to_owned(), "weight".to_owned()))
        .ok_or_else(|| anyhow::anyhow!("layer {layer_id}: missing expert 0 `{proj}.weight`"))?;
    let first_weight_loc = &src_index.tensors[first_weight_key];
    ensure!(
        first_weight_loc.shape.len() == 2,
        "layer {layer_id}: `{first_weight_key}` must be 2D (got {:?})",
        first_weight_loc.shape
    );
    let out_dim = first_weight_loc.shape[0];
    let packed_k = first_weight_loc.shape[1];
    let in_dim = packed_k * 2;
    let s_cols = in_dim / 16;

    let mut nvfp4_q = vec![0u8; n_experts * out_dim * packed_k];
    let mut nvfp4_s = vec![0u8; n_experts * out_dim * s_cols];
    let mut gs2 = vec![1.0f32; n_experts];

    let is_nvfp4_src = exp_map.contains_key(&(0, proj.to_owned(), "weight_scale".to_owned()));
    let (q_stride, s_stride) = (out_dim * packed_k, out_dim * s_cols);
    let get_loc = |e: usize,
                   suf: &str,
                   expect_shape: Option<[usize; 2]>|
     -> Result<&crate::streaming_io::SrcTensorLoc> {
        let key = exp_map
            .get(&(e, proj.to_owned(), suf.to_owned()))
            .ok_or_else(|| {
                anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.{suf}`")
            })?;
        let loc = &src_index.tensors[key];
        if let Some(sh) = expect_shape {
            ensure!(
                loc.shape == sh,
                "layer {layer_id} expert {e} `{proj}.{suf}` shape {:?} != {sh:?}",
                loc.shape
            );
        }
        Ok(loc)
    };
    if is_nvfp4_src {
        for e in 0..n_experts {
            let w_loc = get_loc(e, "weight", Some([out_dim, packed_k]))?;
            let s_loc = get_loc(e, "weight_scale", Some([out_dim, s_cols]))?;
            let g2_loc = get_loc(e, "weight_scale_2", None)?;
            ensure!(
                g2_loc.byte_len == 4,
                "layer {layer_id} expert {e} `{proj}.weight_scale_2` must be 4-byte F32"
            );
            pool.read_tensor_into(w_loc, &mut nvfp4_q[e * q_stride..(e + 1) * q_stride])?;
            pool.read_tensor_into(s_loc, &mut nvfp4_s[e * s_stride..(e + 1) * s_stride])?;
            let mut g2_buf = [0u8; 4];
            pool.read_tensor_into(g2_loc, &mut g2_buf)?;
            gs2[e] = f32::from_le_bytes(g2_buf);
        }
    } else {
        ensure!(
            in_dim.is_multiple_of(32),
            "layer {layer_id} `{proj}` MXFP4 in_dim ({in_dim}) must be a multiple of 32"
        );
        let mx_s_cols = in_dim / 32;
        let (mut exp_q, mut exp_s) = (vec![0u8; q_stride], vec![0u8; out_dim * mx_s_cols]);
        for e in 0..n_experts {
            let w_loc = get_loc(e, "weight", Some([out_dim, packed_k]))?;
            let s_loc = get_loc(e, "scale", Some([out_dim, mx_s_cols]))?;
            pool.read_tensor_into(w_loc, &mut exp_q)?;
            pool.read_tensor_into(s_loc, &mut exp_s)?;
            let (q_e, s_e, g_e) =
                siphon_runtime::absvq::repack_mxfp4_to_nvfp4(&exp_q, &exp_s, out_dim, in_dim);
            nvfp4_q[e * q_stride..(e + 1) * q_stride].copy_from_slice(&q_e);
            nvfp4_s[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s_e);
            gs2[e] = g_e;
        }
    }

    let n_rows = n_experts * out_dim;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = (gpu_packer, t16_codebook);
    match target_fmt {
        MoeMatrixFormat::Nvfp4 => Ok(siphon_runtime::dsv41::Dsv41ExpertWeight::Nvfp4 {
            weight: nvfp4_q,
            weight_scale: nvfp4_s,
            weight_scale_2: gs2,
            num_experts: n_experts,
            out_dim,
            in_dim,
        }),
        MoeMatrixFormat::Mxfp4 => {
            bail!("unsupported target MoE format Mxfp4 in DeepSeek-V4.1 packer")
        }
        _ => {
            ensure!(
                in_dim.is_multiple_of(256),
                "layer {layer_id} `{proj}` in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
            );
            let ldlq_proj = match proj {
                "w2" => LdlqExpertProj::W2,
                "w3" => LdlqExpertProj::W3,
                _ => LdlqExpertProj::W1,
            };
            let want_refit = ldlq_factors.is_some()
                && ldlq_cfg.joint_scale_refit
                && matches!(ldlq_proj, LdlqExpertProj::W1 | LdlqExpertProj::W3);
            let gpu_gain = if want_refit {
                OutputGainMode::Off
            } else {
                ldlq_cfg.output_gain
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let _ = gpu_gain;

            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let gpu_res = if let Some(gpu) = gpu_packer {
                if let Some(lf) = ldlq_factors {
                    Some(gpu.quantize_slab_hybrid_ldlq_with_gain_cb(
                        target_fmt,
                        ldlq_proj,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        lf,
                        None,
                        gpu_gain,
                        t16_codebook,
                    )?)
                } else if !target_fmt.is_qtip_v2() && !target_fmt.is_t16() {
                    let (c, s) = gpu.quantize_slab(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    )?;
                    Some((c, s, false))
                } else if group_shift == 8 {
                    Some(gpu.quantize_slab_unweighted_with_gain(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        gpu_gain,
                        t16_codebook,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let gpu_res: Option<(Vec<u8>, Vec<u8>, bool)> = None;

            let (q_bytes, mut s_bytes, gain_applied_on_gpu) = if let Some(res) = gpu_res {
                res
            } else if let Some(lf) = ldlq_factors {
                let (c, s) = if ldlq_proj == LdlqExpertProj::W2 {
                    quantize_nvfp4_slab_block256_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        lf,
                        None,
                    )?
                } else {
                    quantize_nvfp4_slab_full_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        &lf.w13,
                        None,
                    )?
                };
                (c, s, false)
            } else {
                let (c, s) = quantize_nvfp4_slab_cpu(
                    target_fmt,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_rows,
                    in_dim,
                    group_shift,
                );
                (c, s, false)
            };
            if want_refit || (ldlq_cfg.output_gain != OutputGainMode::Off && !gain_applied_on_gpu) {
                crate::dsv41_ldlq_post::postprocess_nvfp4_quantized_slab(
                    target_fmt,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                    &q_bytes,
                    &mut s_bytes,
                    None,
                    ldlq_factors.map(|lf| (ldlq_proj, lf)),
                    ldlq_cfg,
                )?;
            }
            let scales: Vec<u16> = s_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(build_quant_expert_weight(
                target_fmt,
                q_bytes,
                scales,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
            ))
        }
    }
}

fn push_expert_weight_to_writer(
    ffn_prefix: &str,
    proj: &str,
    ew: siphon_runtime::dsv41::Dsv41ExpertWeight,
    t16_ue4m4_scales: bool,
    writer: &mut StreamingShardWriter,
) -> Result<()> {
    use siphon_runtime::dsv41::Dsv41ExpertWeight as Ew;
    macro_rules! unpack_rotated {
        ($($var:ident),+ $(,)?) => {
            match ew {
                Ew::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts,
                    out_dim,
                    in_dim,
                } => {
                    let gs2_bytes: Vec<u8> = weight_scale_2
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    writer.push(
                        format!("{ffn_prefix}.experts.{proj}.weight"),
                        "U8".to_owned(),
                        vec![num_experts, out_dim, in_dim / 2],
                        weight,
                    );
                    writer.push(
                        format!("{ffn_prefix}.experts.{proj}.weight_scale"),
                        "F8_E4M3".to_owned(),
                        vec![num_experts, out_dim, in_dim / 16],
                        weight_scale,
                    );
                    writer.push(
                        format!("{ffn_prefix}.experts.{proj}.weight_scale_2"),
                        "F32".to_owned(),
                        vec![num_experts],
                        gs2_bytes,
                    );
                    return Ok(());
                }
                $(Ew::$var { codes, scales, num_experts, out_dim, in_dim, group_shift } => {
                    (codes, scales, num_experts, out_dim, in_dim, group_shift)
                })+
                Ew::Bf16 { .. } | Ew::Mxfp4 { .. } => {
                    bail!("unsupported expert weight variant in DeepSeek-V4.1 packer")
                }
            }
        };
    }
    let (codes, scales, num_experts, out_dim, in_dim, group_shift) = unpack_rotated!(
        AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16, QtipV2K3, QtipV2K4, QtipV2K5, QtipV2K6,
        QtipV2K7, T16K2, T16K3, T16K4, T16K5, T16K6, T16K7, T16K8,
    );
    let row_code_bytes = codes.len() / (num_experts * out_dim).max(1);
    let gshift = group_shift & 0x1FFF_FFFF;
    writer.push(
        format!("{ffn_prefix}.experts.{proj}.weight"),
        "U8".to_owned(),
        vec![num_experts, out_dim, row_code_bytes],
        codes,
    );
    let f16_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (scale_dtype, s_bytes) = if t16_ue4m4_scales {
        (
            "U8",
            crate::t16_pack::convert_f16_scales_to_ue4m4(&f16_bytes),
        )
    } else {
        ("F16", f16_bytes)
    };
    writer.push(
        format!("{ffn_prefix}.experts.{proj}.scale"),
        scale_dtype.to_owned(),
        vec![num_experts, out_dim, in_dim >> gshift],
        s_bytes,
    );
    Ok(())
}
