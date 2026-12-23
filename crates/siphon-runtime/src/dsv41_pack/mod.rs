//! Streaming sharded checkpoint packer for DeepSeek-V4.1-Flash producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `dsv41_quant.json`).
//!
//! Supported recipes ([`Dsv41PackRecipe`]):
//! - **`spark-2x-3bpw`** (`Spark2x3Bpw`): Uniform max-quality — all 40 layers
//!   `w1/w3/w2 = AbsVq4d256` (`3.0625 bpw` g256, `GRID=9, CD=2`) -> `~193.8 GiB` MoE +
//!   `~9.3 GiB` untouched FP8/BF16 dense = `~203 GiB` across 2× DGX Sparks.
//! - **`spark-2x-2.9bpw`** / **`spark-2x-2.7bpw`** (`Spark2x29Bpw`): Extra headroom — protects
//!   sensitive `w2` (`3.8–4.5×` more sensitive than `w1/w3` on SwiGLU) with `w2 = AbsVq4d256`
//!   (`3.0625 bpw`) and `w1/w3 = AbsVq4096` (`2.5625 bpw`) -> `2.73 bpw`, `~173 GiB` MoE.
//! - **`spark-2x-w2-nvfp4`** (`Spark2xW2Nvfp4`): Zero quant loss on `w2` — `w2` kept 100%
//!   untouched native ModelOpt NVFP4 (`4.50 bpw`) + `w1/w3 = AbsVq4096` (`2.5625 bpw`) ->
//!   `3.21 bpw` avg, `~203 GiB` MoE.
//! - **`spark-2x-backheavy`** (`Spark2xBackHeavy`): Matches layer + `w2` sensitivity curve —
//!   front half (`0..N/2`) uses `w2 = AbsVq4d256` + `w1/w3 = AbsVq4096`, back half (`N/2..N`)
//!   uses `w2 = native NVFP4` + `w1/w3 = AbsVq4d256` -> `~3.14 bpw` avg, `~199 GiB` MoE.
//! - **`nvfp4`** (`Nvfp4`): Lossless contiguous-slab repack keeping ModelOpt NVFP4 intact
//!   (for 4× Sparks / multi-GPU nodes).
//!
//! Supports **stage-split output** (`stage: Option<(usize, usize)>`, e.g., `Some((0, 20))` for
//! Spark A + Engram shard symlinks, `Some((20, 40))` for Spark B + MTP + head + embed) and
//! streams one layer shard at a time so peak host RAM stays `< 16 GB`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write as _},
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::Value;

use crate::{
    absvq::{
        MoeMatrixFormat, quantize_nvfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq8d16,
        quantize_nvfp4_slab_to_absvq8d256, quantize_nvfp4_slab_to_absvq4096,
    },
    dsv41::Dsv41Config,
    dsv41_eval::Dsv41CalibStreamer,
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, OutputGainMode,
        quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
    },
};

mod delta_mtp;
mod dfly2;
mod gpu_quantizer;
mod recipes;
mod streaming_io;
#[cfg(test)]
mod tests;

use delta_mtp::{pack_dsv41_delta, pack_dsv41_repack_mtp_only, pack_mtp_layer_into_writer};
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
    HeaderEntry, IndexFile, IndexMetadata, PendingTensor, ShardReaderPool, StreamingShardWriter,
    StreamingSourceIndex,
};
// ---------------------------------------------------------------------------
// Tensor classification & layer packing helpers
// ---------------------------------------------------------------------------

pub(super) fn parse_layer_index(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

pub(super) fn parse_mtp_index(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("mtp.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

pub(super) fn t16_format_from_k(k_bits: u32) -> Result<MoeMatrixFormat> {
    match k_bits {
        2 => Ok(MoeMatrixFormat::T16K2),
        3 => Ok(MoeMatrixFormat::T16K3),
        4 => Ok(MoeMatrixFormat::T16K4),
        5 => Ok(MoeMatrixFormat::T16K5),
        6 => Ok(MoeMatrixFormat::T16K6),
        7 => Ok(MoeMatrixFormat::T16K7),
        8 => Ok(MoeMatrixFormat::T16K8),
        other => bail!("invalid --mtp-t16 K={other} (expected 2..=8)"),
    }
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

pub(super) fn read_config_layer_count(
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

pub(super) fn copy_metadata_assets(src_dir: &Path, dst_dir: &Path) -> Result<()> {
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
    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_owned(), Value::String("pt".to_owned()));
    header_map.insert("__metadata__".to_owned(), Value::Object(meta));

    let mut offset = 0usize;
    let mut names = Vec::with_capacity(pending.len());
    for t in pending {
        let end = offset + t.data.len();
        let entry = HeaderEntry {
            dtype: &t.dtype,
            shape: &t.shape,
            data_offsets: [offset, end],
        };
        header_map.insert(t.name.clone(), serde_json::to_value(entry)?);
        names.push(t.name.clone());
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let file = File::create(path).with_context(|| format!("creating shard {}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let hlen = u64::try_from(header_bytes.len())?;
    w.write_all(&hlen.to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for t in pending {
        w.write_all(&t.data)?;
    }
    w.flush()?;

    Ok((names, u64::try_from(offset)?))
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

    for name in src_index.tensors.keys() {
        if name == "embed.weight"
            || name == "image_start"
            || name == "image_end"
            || name == "image_newline"
        {
            embed_keys.push(name.clone());
        } else if name.starts_with("vision.") || name.starts_with("aligner.") {
            vision_keys.push(name.clone());
        } else if name == "head.weight" || name == "norm.weight" {
            head_keys.push(name.clone());
        } else if name.starts_with("mtp.") {
            mtp_keys.push(name.clone());
        } else if let Some((l, sub)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
            if sub.starts_with("engram.") {
                engram_keys_by_layer
                    .entry(l)
                    .or_default()
                    .push(name.clone());
            } else if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                layer_experts
                    .entry(l)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            } else {
                layer_non_expert.entry(l).or_default().push(name.clone());
            }
        } else {
            // Preserve unknown top-level metadata/tensors verbatim in stage 0 / full pack.
            embed_keys.push(name.clone());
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
                let rows = loc.shape[0];
                let cols = loc.shape[1];
                let mut q_bytes = vec![0u8; rows * cols];
                let mut sc_bytes = Vec::with_capacity(rows * 4);
                for r in 0..rows {
                    let base = r * cols * 2;
                    let mut max_abs = 0.0f32;
                    for c in 0..cols {
                        let bits = u16::from_le_bytes([data[base + c * 2], data[base + c * 2 + 1]]);
                        max_abs = max_abs.max(half::bf16::from_bits(bits).to_f32().abs());
                    }
                    let sc = if max_abs > 1e-12 {
                        max_abs / 127.0
                    } else {
                        1.0
                    };
                    let inv = if max_abs > 1e-12 {
                        127.0 / max_abs
                    } else {
                        0.0
                    };
                    sc_bytes.extend_from_slice(&sc.to_le_bytes());
                    let q_base = r * cols;
                    for c in 0..cols {
                        let bits = u16::from_le_bytes([data[base + c * 2], data[base + c * 2 + 1]]);
                        let v = half::bf16::from_bits(bits).to_f32();
                        q_bytes[q_base + c] =
                            ((v * inv).round().clamp(-127.0, 127.0) as i8).cast_unsigned();
                    }
                }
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
                && loc.shape.len() == 2
                && loc.shape[1].is_multiple_of(16)
            {
                let out_dim = loc.shape[0];
                let in_dim = loc.shape[1];
                let lin_opt = match loc.dtype.as_str() {
                    "F8_E4M3" | "U8" if src_index.tensors.contains_key("head.scale") => {
                        let s_bytes = pool.read_tensor_bytes(&src_index.tensors["head.scale"])?;
                        skip_keys.insert("head.scale".to_owned());
                        Some(crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
                            weight: data,
                            scale: s_bytes,
                            out_dim,
                            in_dim,
                        })
                    }
                    "BF16" => Some(crate::dsv41::Dsv41LinearWeight::Bf16 {
                        data: data
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| u16::from_le_bytes(*c))
                            .collect(),
                        out_dim,
                        in_dim,
                    }),
                    _ => None,
                };
                if let Some(lin) = lin_opt
                    && let crate::dsv41::Dsv41LinearWeight::Nvfp4 {
                        weight,
                        scale,
                        gs2,
                        out_dim,
                        in_dim,
                    } = crate::dsv41_eval::quantize_linear_to_nvfp4(&lin)?
                {
                    writer.push_with_limit(
                        "head.weight".to_owned(),
                        "U8".to_owned(),
                        vec![out_dim, in_dim / 2],
                        weight,
                        MAX_MISC_SHARD_BYTES,
                    )?;
                    writer.push_with_limit(
                        "head.weight_scale".to_owned(),
                        "F8_E4M3".to_owned(),
                        vec![out_dim, in_dim / 16],
                        scale,
                        MAX_MISC_SHARD_BYTES,
                    )?;
                    writer.push_with_limit(
                        "head.weight_scale_2".to_owned(),
                        "F32".to_owned(),
                        vec![1],
                        gs2.to_le_bytes().to_vec(),
                        MAX_MISC_SHARD_BYTES,
                    )?;
                    continue;
                }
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
    let want_distill = opts.ldlq.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off;
    let mut cal_streamer = if (opts.ldlq.enabled || want_distill)
        && opts.recipe != Dsv41PackRecipe::Nvfp4
    {
        let cal_tokens = resolve_pack_ldlq_tokens(src_dir, opts)?;
        eprintln!(
            "[pack] Calibration streamer enabled (ldlq={}, scale_distill={}, damp={:.2}, cal_tokens={}, min_expert_tokens={})",
            opts.ldlq.enabled,
            opts.ldlq.scale_distill.as_str(),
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
    let gpu_packer: Option<GpuAbsVqPacker> = if opts.recipe == Dsv41PackRecipe::Nvfp4
        && mtp_t16_fmt.is_none()
    {
        None
    } else {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack] using CUDA GPU canonical AbsVQ quantizer (laminar_quant_nvfp4_to_absvq* + laminar_ldlq_*)"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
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
    let mut manifest_layers = BTreeMap::new();
    let total_stage_layers = stage_end - stage_start;
    let layer_loop_t0 = Instant::now();

    for (done_idx, l) in (stage_start..stage_end).enumerate() {
        let layer_t0 = Instant::now();
        let (w1_fmt, w3_fmt, w2_fmt) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let (ldlq_factors, distill_ctx) = if let Some(ref mut streamer) = cal_streamer {
            streamer.collect_layer_with_distill(l, &opts.ldlq, want_distill)?
        } else {
            (None, None)
        };
        let mut pool = ShardReaderPool::new();

        // 2a. Copy all dense BF16 norms, mHC, gate, compressor/indexer untouched, and optionally
        //     pack eligible dense projections (`wq_b`, `wo_a`, `wo_b`, `shared_experts.{w1,w2,w3}`)
        //     to native ModelOpt NVFP4 (`4.50 bpw`) when `opts.recipe.quantizes_dense_nvfp4()`.
        if let Some(non_exp) = layer_non_expert.get(&l) {
            let quant_dense_nvfp4 = opts.recipe.quantizes_dense_nvfp4()
                && !(is_mac_v23 && (l == 0 || l == 1 || l + 1 == num_hidden_layers));
            let mut skipped_scales: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();
            let is_dense_nvfp4_target = |weight_key: &str| -> bool {
                weight_key.ends_with(".attn.wq_b.weight")
                    || weight_key.ends_with(".attn.wo_a.weight")
                    || weight_key.ends_with(".attn.wo_b.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w1.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w2.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w3.weight")
            };
            if quant_dense_nvfp4 {
                for name in non_exp {
                    if !is_dense_nvfp4_target(name) {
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
                            crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
                                weight: w_bytes,
                                scale: s_bytes,
                                out_dim,
                                in_dim,
                            }
                        }
                        "BF16" => crate::dsv41::Dsv41LinearWeight::Bf16 {
                            data: w_bytes
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|c| u16::from_le_bytes(*c))
                                .collect(),
                            out_dim,
                            in_dim,
                        },
                        "F32" => crate::dsv41::Dsv41LinearWeight::Fp32 {
                            data: w_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect(),
                            out_dim,
                            in_dim,
                        },
                        _ => continue,
                    };
                    let packed = crate::dsv41_eval::quantize_linear_to_nvfp4(&lin)?;
                    if let crate::dsv41::Dsv41LinearWeight::Nvfp4 {
                        weight,
                        scale,
                        gs2,
                        out_dim,
                        in_dim,
                    } = packed
                    {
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
                        skipped_scales.insert(name.clone());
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

            if let Some(dctx) = distill_ctx {
                let mut q1 = pack_layer_expert_proj_to_weight(
                    l,
                    "w1",
                    n_experts,
                    w1_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                    opts.t16_codebook,
                )?;
                let mut q3 = pack_layer_expert_proj_to_weight(
                    l,
                    "w3",
                    n_experts,
                    w3_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                    opts.t16_codebook,
                )?;
                let mut q2 = pack_layer_expert_proj_to_weight(
                    l,
                    "w2",
                    n_experts,
                    w2_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                    opts.t16_codebook,
                )?;
                let _ = crate::dsv41_scale_distill::distill_layer_moe_scales(
                    &dctx.cfg,
                    l,
                    &dctx.raw_ffn,
                    &mut q1,
                    &mut q3,
                    &mut q2,
                    &dctx.x_in,
                    dctx.seq_len,
                    opts.ldlq.scale_distill,
                    None,
                )?;
                for (proj, ew) in [("w1", q1), ("w3", q3), ("w2", q2)] {
                    push_expert_weight_to_writer(
                        &format!("layers.{l}.ffn"),
                        proj,
                        ew,
                        opts.t16_ue4m4_scales,
                        &mut writer,
                    )?;
                }
            } else {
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
        recipe: opts.recipe,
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
) -> Result<crate::dsv41::Dsv41ExpertWeight> {
    use crate::dsv41::Dsv41ExpertWeight as Ew;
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
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * s_cols;
    if is_nvfp4_src {
        for e in 0..n_experts {
            let wk = exp_map
                .get(&(e, proj.to_owned(), "weight".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight`")
                })?;
            let sk = exp_map
                .get(&(e, proj.to_owned(), "weight_scale".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale`")
                })?;
            let g2k = exp_map
                .get(&(e, proj.to_owned(), "weight_scale_2".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale_2`")
                })?;

            let w_loc = &src_index.tensors[wk];
            let s_loc = &src_index.tensors[sk];
            let g2_loc = &src_index.tensors[g2k];
            ensure!(
                w_loc.shape == [out_dim, packed_k],
                "layer {layer_id} expert {e} `{proj}.weight` shape {:?} != [{out_dim}, {packed_k}]",
                w_loc.shape
            );
            ensure!(
                s_loc.shape == [out_dim, s_cols],
                "layer {layer_id} expert {e} `{proj}.weight_scale` shape {:?} != [{out_dim}, {s_cols}]",
                s_loc.shape
            );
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
        // Source is per-expert MXFP4 (`weight` + `scale` block-32 UE8M0, e.g. built-in DSpark
        // `mtp.0..2` experts). Losslessly repack each expert into NVFP4 (`repack_mxfp4_to_nvfp4`,
        // 132.8 dB SQNR) so BOTH GPU and CPU T16/AbsVQ quantizers run identically.
        ensure!(
            in_dim.is_multiple_of(32),
            "layer {layer_id} `{proj}` MXFP4 in_dim ({in_dim}) must be a multiple of 32"
        );
        let mx_s_cols = in_dim / 32;
        let mut exp_q = vec![0u8; q_stride];
        let mut exp_s = vec![0u8; out_dim * mx_s_cols];
        for e in 0..n_experts {
            let wk = exp_map
                .get(&(e, proj.to_owned(), "weight".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight`")
                })?;
            let sk = exp_map
                .get(&(e, proj.to_owned(), "scale".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.scale`")
                })?;
            let w_loc = &src_index.tensors[wk];
            let s_loc = &src_index.tensors[sk];
            ensure!(
                w_loc.shape == [out_dim, packed_k],
                "layer {layer_id} expert {e} `{proj}.weight` shape {:?} != [{out_dim}, {packed_k}]",
                w_loc.shape
            );
            ensure!(
                s_loc.shape == [out_dim, mx_s_cols],
                "layer {layer_id} expert {e} `{proj}.scale` shape {:?} != [{out_dim}, {mx_s_cols}]",
                s_loc.shape
            );
            pool.read_tensor_into(w_loc, &mut exp_q)?;
            pool.read_tensor_into(s_loc, &mut exp_s)?;
            let (q_e, s_e, g_e) =
                crate::absvq::repack_mxfp4_to_nvfp4(&exp_q, &exp_s, out_dim, in_dim);
            nvfp4_q[e * q_stride..(e + 1) * q_stride].copy_from_slice(&q_e);
            nvfp4_s[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s_e);
            gs2[e] = g_e;
        }
    }

    let n_rows = n_experts * out_dim;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = (gpu_packer, t16_codebook);
    match target_fmt {
        MoeMatrixFormat::AbsVq4d256
        | MoeMatrixFormat::AbsVq4096
        | MoeMatrixFormat::AbsVq8d256
        | MoeMatrixFormat::AbsVq8d16
        | MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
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
            let (q_bytes, mut s_bytes, gain_applied_on_gpu) = if let Some(lf) = ldlq_factors {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                if let Some(gpu) = gpu_packer {
                    gpu.quantize_slab_hybrid_ldlq_with_gain_cb(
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
                    )?
                } else if ldlq_proj == LdlqExpertProj::W2 {
                    let (c, s) = quantize_nvfp4_slab_block256_ldlq(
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
                    )?;
                    (c, s, false)
                } else {
                    let (c, s) = quantize_nvfp4_slab_full_ldlq(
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
                    )?;
                    (c, s, false)
                }
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                if ldlq_proj == LdlqExpertProj::W2 {
                    let (c, s) = quantize_nvfp4_slab_block256_ldlq(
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
                    )?;
                    (c, s, false)
                } else {
                    let (c, s) = quantize_nvfp4_slab_full_ldlq(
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
                    )?;
                    (c, s, false)
                }
            } else {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                if let Some(gpu) = gpu_packer {
                    if !target_fmt.is_qtip_v2() && !target_fmt.is_t16() {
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
                        (c, s, false)
                    } else if group_shift == 8 {
                        gpu.quantize_slab_unweighted_with_gain(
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
                        )?
                    } else if let Some(k_bits) = target_fmt.qtip_v2_k_bits() {
                        let (c, s) = crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                            k_bits,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        );
                        (c, s, false)
                    } else {
                        let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                        let (c, s) = crate::t16::quantize_nvfp4_slab_to_t16(
                            k_bits,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        );
                        (c, s, false)
                    }
                } else {
                    let (c, s) = match target_fmt {
                        MoeMatrixFormat::AbsVq4d256 => quantize_nvfp4_slab_to_absvq4d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq4096 => quantize_nvfp4_slab_to_absvq4096(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d256 => quantize_nvfp4_slab_to_absvq8d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d16 => quantize_nvfp4_slab_to_absvq8d16(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::QtipV2K3
                        | MoeMatrixFormat::QtipV2K4
                        | MoeMatrixFormat::QtipV2K5
                        | MoeMatrixFormat::QtipV2K6
                        | MoeMatrixFormat::QtipV2K7 => {
                            let k_bits = target_fmt.qtip_v2_k_bits().expect("qtip k_bits");
                            crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        MoeMatrixFormat::T16K2
                        | MoeMatrixFormat::T16K3
                        | MoeMatrixFormat::T16K4
                        | MoeMatrixFormat::T16K5
                        | MoeMatrixFormat::T16K6
                        | MoeMatrixFormat::T16K7
                        | MoeMatrixFormat::T16K8 => {
                            let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                            crate::t16::quantize_nvfp4_slab_to_t16(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        _ => unreachable!(),
                    };
                    (c, s, false)
                }
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                {
                    let (c, s) = match target_fmt {
                        MoeMatrixFormat::AbsVq4d256 => quantize_nvfp4_slab_to_absvq4d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq4096 => quantize_nvfp4_slab_to_absvq4096(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d256 => quantize_nvfp4_slab_to_absvq8d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d16 => quantize_nvfp4_slab_to_absvq8d16(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::QtipV2K3
                        | MoeMatrixFormat::QtipV2K4
                        | MoeMatrixFormat::QtipV2K5
                        | MoeMatrixFormat::QtipV2K6
                        | MoeMatrixFormat::QtipV2K7 => {
                            let k_bits = target_fmt.qtip_v2_k_bits().expect("qtip k_bits");
                            crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        MoeMatrixFormat::T16K2
                        | MoeMatrixFormat::T16K3
                        | MoeMatrixFormat::T16K4
                        | MoeMatrixFormat::T16K5
                        | MoeMatrixFormat::T16K6
                        | MoeMatrixFormat::T16K7
                        | MoeMatrixFormat::T16K8 => {
                            let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                            crate::t16::quantize_nvfp4_slab_to_t16(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        _ => unreachable!(),
                    };
                    (c, s, false)
                }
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
            let ew = match target_fmt {
                MoeMatrixFormat::AbsVq4d256 => Ew::AbsVq4d256 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq4096 => Ew::AbsVq4096 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq8d256 => Ew::AbsVq8d256 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq8d16 => Ew::AbsVq8d16 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K3 => Ew::QtipV2K3 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K4 => Ew::QtipV2K4 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K5 => Ew::QtipV2K5 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K6 => Ew::QtipV2K6 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K7 => Ew::QtipV2K7 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K2 => Ew::T16K2 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K3 => Ew::T16K3 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K4 => Ew::T16K4 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K5 => Ew::T16K5 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K6 => Ew::T16K6 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K7 => Ew::T16K7 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K8 => Ew::T16K8 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                _ => unreachable!(),
            };
            Ok(ew)
        }
        MoeMatrixFormat::Nvfp4 => Ok(crate::dsv41::Dsv41ExpertWeight::Nvfp4 {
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
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes all Dsv41ExpertWeight variants into StreamingShardWriter tensors"
)]
fn push_expert_weight_to_writer(
    ffn_prefix: &str,
    proj: &str,
    ew: crate::dsv41::Dsv41ExpertWeight,
    t16_ue4m4_scales: bool,
    writer: &mut StreamingShardWriter,
) -> Result<()> {
    use crate::dsv41::Dsv41ExpertWeight as Ew;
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
        }
        Ew::AbsVq4d256 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq4096 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq8d256 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq8d16 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K2 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K8 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => {
            let row_code_bytes = codes.len() / (num_experts * out_dim).max(1);
            let gshift = group_shift & 0x1FFF_FFFF;
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![num_experts, out_dim, row_code_bytes],
                codes,
            );
            if t16_ue4m4_scales {
                let s_bytes: Vec<u8> = scales
                    .iter()
                    .map(|&v| siphon_kernels::t16_f32_to_ue4m4(half::f16::from_bits(v).to_f32()))
                    .collect();
                writer.push(
                    format!("{ffn_prefix}.experts.{proj}.scale"),
                    "U8".to_owned(),
                    vec![num_experts, out_dim, in_dim >> gshift],
                    s_bytes,
                );
            } else {
                let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.push(
                    format!("{ffn_prefix}.experts.{proj}.scale"),
                    "F16".to_owned(),
                    vec![num_experts, out_dim, in_dim >> gshift],
                    s_bytes,
                );
            }
        }
        Ew::Bf16 { .. } | Ew::Mxfp4 { .. } => {
            bail!("unsupported expert weight variant in DeepSeek-V4.1 packer")
        }
    }
    Ok(())
}
