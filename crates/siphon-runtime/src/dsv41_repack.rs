//! Fast zero-recompute DeepSeek-V4.1 checkpoint repacker for `t16-102g-mac-v2`.
//!
//! Combines already-packed `T16` routed expert slabs (preserving every `T16` byte verbatim, with
//! selected layers upgraded from a higher-bit donor pack such as `t16-124g`) with native ModelOpt
//! `NVFP4` (`4.5 bpw`) on `L2..38` `top6` dense projections (`wq_b`, `wo_a`, `wo_b`,
//! `shared_experts.{w1,w2,w3}`), `head.weight` (`lm_head`), and `DSpark` (`mtp.{0,1,2}`) dense
//! projections — keeping `L0, L1, L39` dense in FP8 and writing 64-byte-aligned `.safetensors`
//! shards for 100% zero-copy `mmap_nocopy` Apple Silicon Metal loading.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use half::{bf16, f16};
use serde_json::{Map, Value, json};
use siphon_kernels::t16_f32_to_ue4m4;

use crate::dsv41::Dsv41LinearWeight;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41_eval::quantize_linear_to_nvfp4;
use crate::dsv41_pack::{DSV41_MANIFEST_FILENAME, Dsv41PackRecipe, Dsv41QuantManifest};

/// Specification for repacking a packed `T16` DeepSeek-V4.1 checkpoint into `t16-102g-mac-v2` / `v3`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "repack spec flags represent 4 orthogonal quantization transforms"
)]
pub struct Dsv41MacV2RepackSpec<'a> {
    pub base_dir: &'a Path,
    pub donor_dir: &'a Path,
    pub dst_dir: &'a Path,
    /// Layer IDs whose routed MoE + dense weights are sourced from `donor_dir` instead of `base_dir`.
    pub upgrade_layers: &'a [usize],
    /// Layer IDs whose dense projections remain in FP8 (`[0, 1, 39]` for `t16-102g-mac-v2`).
    pub keep_fp8_dense_layers: &'a [usize],
    /// Quantize `head.weight` (`lm_head`) to native ModelOpt `NVFP4`.
    pub nvfp4_lm_head: bool,
    /// Quantize `mtp.{0,1,2}` dense projections (`wq_b`, `wo_a`, `wo_b`, `shared_*`, `main_proj`)
    /// to native ModelOpt `NVFP4`.
    pub nvfp4_dspark_dense: bool,
    /// Convert `T16` routed expert `F16` chunk scales (`*.experts.{w1,w2,w3}.scale`) to 1-byte
    /// `U8` `UE4M4` scales (`-1.98 GiB`, `-0.003 dB` at `K=3`).
    pub ue4m4_t16_scales: bool,
    /// Quantize `embed.weight` from `BF16` to per-row symmetric `I8` + `F32` `embed.scale`
    /// (`-0.61 GiB` disk/download/page-cache, `39.99 dB` lossless).
    pub int8_embed: bool,
    /// Manifest recipe identifier to record (`T16Knapsack102GMacV2` or `T16Knapsack102GMacV3`).
    pub target_recipe: Dsv41PackRecipe,
}

fn convert_f16_scales_to_ue4m4(raw_f16: &[u8]) -> Vec<u8> {
    raw_f16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| t16_f32_to_ue4m4(f16::from_bits(u16::from_le_bytes(*c)).to_f32()))
        .collect()
}

fn quantize_bf16_embed_to_int8(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<OwnedTensor>> {
    ensure!(
        raw_bf16.len() == rows * cols * 2,
        "embed.weight byte len {} != {}*{}*2",
        raw_bf16.len(),
        rows,
        cols
    );
    let mut q_bytes = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for (r, sc_slot) in scales.iter_mut().enumerate().take(rows) {
        let base = r * cols * 2;
        let mut amax = 0.0f32;
        for c in 0..cols {
            let bits = u16::from_le_bytes([raw_bf16[base + c * 2], raw_bf16[base + c * 2 + 1]]);
            let v = bf16::from_bits(bits).to_f32().abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *sc_slot = sc;
        let q_base = r * cols;
        for c in 0..cols {
            let bits = u16::from_le_bytes([raw_bf16[base + c * 2], raw_bf16[base + c * 2 + 1]]);
            let v = bf16::from_bits(bits).to_f32();
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            q_bytes[q_base + c] = q.cast_unsigned();
        }
    }
    let mut sc_bytes = Vec::with_capacity(rows * 4);
    for s in scales {
        sc_bytes.extend_from_slice(&s.to_le_bytes());
    }
    Ok(vec![
        OwnedTensor {
            name: "embed.weight".to_owned(),
            dtype: "I8".to_owned(),
            shape: vec![rows, cols],
            bytes: q_bytes,
        },
        OwnedTensor {
            name: "embed.scale".to_owned(),
            dtype: "F32".to_owned(),
            shape: vec![rows],
            bytes: sc_bytes,
        },
    ])
}

fn is_t16_expert_scale_key(k: &str) -> bool {
    (k.starts_with("layers.") || k.starts_with("mtp."))
        && (k.ends_with(".experts.w1.scale")
            || k.ends_with(".experts.w2.scale")
            || k.ends_with(".experts.w3.scale"))
}

struct OwnedTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_aligned_safetensors(path: &Path, tensors: &[OwnedTensor]) -> Result<()> {
    // Place larger matrices first and 4-byte scalars (e.g. `weight_scale_2`) last so every matrix
    // starts at a 16-byte aligned offset once `8 + header_len` is padded to a multiple of 64.
    let mut ordered: Vec<&OwnedTensor> = tensors.iter().collect();
    ordered.sort_by_key(|t| (t.bytes.len() < 16, t.name.as_str()));

    let mut header = Map::new();
    let mut offset = 0usize;
    for t in &ordered {
        let end = offset + t.bytes.len();
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    // Pad header with spaces so `8 + header_bytes.len()` is a multiple of 64 bytes for Metal
    // zero-copy `mmap_nocopy` alignment.
    let rem = (8 + header_bytes.len()) % 64;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (64 - rem), b' ');
    }
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for t in &ordered {
        w.write_all(&t.bytes)?;
    }
    w.flush()?;
    Ok(())
}

fn nvfp4_tensors_for_prefix(
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<Vec<OwnedTensor>> {
    let host = reader.load_linear(prefix)?;
    let packed = quantize_linear_to_nvfp4(&host)?;
    let Dsv41LinearWeight::Nvfp4 {
        weight,
        scale,
        gs2,
        out_dim,
        in_dim,
    } = packed
    else {
        unreachable!("quantize_linear_to_nvfp4 always returns Nvfp4");
    };
    Ok(vec![
        OwnedTensor {
            name: format!("{prefix}.weight"),
            dtype: "U8".to_owned(),
            shape: vec![out_dim, in_dim / 2],
            bytes: weight,
        },
        OwnedTensor {
            name: format!("{prefix}.weight_scale"),
            dtype: "F8_E4M3".to_owned(),
            shape: vec![out_dim, in_dim / 16],
            bytes: scale,
        },
        OwnedTensor {
            name: format!("{prefix}.weight_scale_2"),
            dtype: "F32".to_owned(),
            shape: vec![1],
            bytes: gs2.to_le_bytes().to_vec(),
        },
    ])
}

fn should_quantize_prefix(
    prefix: &str,
    keep_fp8_layers: &BTreeSet<usize>,
    nvfp4_lm_head: bool,
    nvfp4_dspark_dense: bool,
) -> bool {
    if nvfp4_lm_head && prefix == "head" {
        return true;
    }
    if let Some(rest) = prefix.strip_prefix("layers.") {
        let Some((lid_s, tail)) = rest.split_once('.') else {
            return false;
        };
        let Ok(lid) = lid_s.parse::<usize>() else {
            return false;
        };
        if keep_fp8_layers.contains(&lid) {
            return false;
        }
        return matches!(
            tail,
            "attn.wq_b"
                | "attn.wo_a"
                | "attn.wo_b"
                | "ffn.shared_experts.w1"
                | "ffn.shared_experts.w2"
                | "ffn.shared_experts.w3"
        );
    }
    if nvfp4_dspark_dense && let Some(rest) = prefix.strip_prefix("mtp.") {
        let Some((_, tail)) = rest.split_once('.') else {
            return false;
        };
        return matches!(
            tail,
            "attn.wq_b"
                | "attn.wo_a"
                | "attn.wo_b"
                | "ffn.shared_experts.w1"
                | "ffn.shared_experts.w2"
                | "ffn.shared_experts.w3"
                | "main_proj"
        );
    }
    false
}

/// Repacks `spec.base_dir` (merging upgraded `K=3` layers from `spec.donor_dir`) into a
/// standalone, 64-byte-aligned Hugging Face checkpoint directory at `spec.dst_dir`.
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end shard-by-shard checkpoint repacker writing aligned safetensors + index + manifest"
)]
pub fn repack_dsv41_mac_v2(spec: &Dsv41MacV2RepackSpec<'_>) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(spec.dst_dir)
        .with_context(|| format!("creating {}", spec.dst_dir.display()))?;

    for meta_fn in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        let src = spec.base_dir.join(meta_fn);
        if src.exists() {
            fs::copy(&src, spec.dst_dir.join(meta_fn))
                .with_context(|| format!("copying {meta_fn}"))?;
        }
    }

    let base_idx_val: Value = serde_json::from_slice(
        &fs::read(spec.base_dir.join("model.safetensors.index.json"))
            .context("reading base model.safetensors.index.json")?,
    )?;
    let donor_idx_val: Value = serde_json::from_slice(
        &fs::read(spec.donor_dir.join("model.safetensors.index.json"))
            .context("reading donor model.safetensors.index.json")?,
    )?;
    let base_wm = base_idx_val["weight_map"]
        .as_object()
        .context("base index missing weight_map")?;
    let donor_wm = donor_idx_val["weight_map"]
        .as_object()
        .context("donor index missing weight_map")?;

    let mut base_reader = SafetensorsShardIndex::open(spec.base_dir)?;
    let mut donor_reader = SafetensorsShardIndex::open(spec.donor_dir)?;
    let mut manifest = Dsv41QuantManifest::load_optional(spec.base_dir)?
        .context("base_dir missing dsv41_quant.json")?;
    let donor_manifest = Dsv41QuantManifest::load_optional(spec.donor_dir)?
        .context("donor_dir missing dsv41_quant.json")?;

    let upgrade_set: BTreeSet<usize> = spec.upgrade_layers.iter().copied().collect();
    let keep_fp8_set: BTreeSet<usize> = spec.keep_fp8_dense_layers.iter().copied().collect();

    // Group base weight_map keys by shard filename (ignoring missing optional Engram shards).
    let mut shard_keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, v) in base_wm {
        let shard = v.as_str().context("non-string shard in weight_map")?;
        if !spec.base_dir.join(shard).exists() {
            continue;
        }
        shard_keys
            .entry(shard.to_owned())
            .or_default()
            .push(k.clone());
    }

    let mut new_wm: BTreeMap<String, String> = BTreeMap::new();
    let mut total_bytes = 0u64;

    for (shard_idx, (shard_name, keys)) in shard_keys.iter().enumerate() {
        // Detect if this shard exclusively holds a single upgraded layer `L`.
        let mut layer_ids: BTreeSet<usize> = BTreeSet::new();
        for k in keys {
            if let Some(rest) = k.strip_prefix("layers.")
                && let Some((lid_s, _)) = rest.split_once('.')
                && let Ok(lid) = lid_s.parse::<usize>()
            {
                layer_ids.insert(lid);
            }
        }
        let upgraded_lid = if layer_ids.len() == 1 {
            let lid = *layer_ids.iter().next().unwrap();
            upgrade_set.contains(&lid).then_some(lid)
        } else {
            None
        };

        // Determine prefixes to quantize in this shard.
        let src_keys: Vec<String> = if let Some(lid) = upgraded_lid {
            let pref = format!("layers.{lid}.");
            donor_wm
                .keys()
                .filter(|k| k.starts_with(&pref))
                .cloned()
                .collect()
        } else {
            keys.clone()
        };

        let mut quant_prefixes: BTreeSet<String> = BTreeSet::new();
        let src_reader_ref: &SafetensorsShardIndex = if upgraded_lid.is_some() {
            &donor_reader
        } else {
            &base_reader
        };
        for k in &src_keys {
            if let Some(pref) = k.strip_suffix(".weight")
                && should_quantize_prefix(
                    pref,
                    &keep_fp8_set,
                    spec.nvfp4_lm_head,
                    spec.nvfp4_dspark_dense,
                )
            {
                // Preserve already-NVFP4 matrices verbatim (avoids double-quantization when
                // repacking v3 from a v2 base checkpoint).
                let already_nvfp4 = src_reader_ref
                    .tensor_loc(k)
                    .is_ok_and(|loc| loc.dtype == "U8")
                    && src_reader_ref.contains(&format!("{pref}.weight_scale_2"));
                if !already_nvfp4 {
                    quant_prefixes.insert(pref.to_owned());
                }
            }
        }

        let has_ue4m4_scales =
            spec.ue4m4_t16_scales && src_keys.iter().any(|k| is_t16_expert_scale_key(k));
        let has_int8_embed = spec.int8_embed && src_keys.iter().any(|k| k == "embed.weight");

        let dst_path = spec.dst_dir.join(shard_name);
        if upgraded_lid.is_none()
            && quant_prefixes.is_empty()
            && !has_ue4m4_scales
            && !has_int8_embed
        {
            // Untouched shard (e.g. vision) -> direct byte-exact file copy.
            fs::copy(spec.base_dir.join(shard_name), &dst_path)
                .with_context(|| format!("copying untouched shard {shard_name}"))?;
            for k in &src_keys {
                new_wm.insert(k.clone(), shard_name.clone());
            }
            let sz = fs::metadata(&dst_path)?.len();
            total_bytes += sz;
            eprintln!(
                "[repack] ({:2}/{}) {shard_name}: copied untouched ({:.2} GiB)",
                shard_idx + 1,
                shard_keys.len(),
                sz as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            continue;
        }

        let reader = if upgraded_lid.is_some() {
            &mut donor_reader
        } else {
            &mut base_reader
        };

        let mut skip_keys: BTreeSet<String> = BTreeSet::new();
        for pref in &quant_prefixes {
            for suf in [
                ".weight",
                ".scale",
                ".weight_scale",
                ".weight_scale_inv",
                ".weight_scale_2",
            ] {
                skip_keys.insert(format!("{pref}{suf}"));
            }
        }
        if has_int8_embed {
            skip_keys.insert("embed.weight".to_owned());
            skip_keys.insert("embed.scale".to_owned());
        }

        let mut out_tensors: Vec<OwnedTensor> = Vec::with_capacity(src_keys.len() + 16);
        let mut ue4m4_converted = 0usize;
        for k in &src_keys {
            if skip_keys.contains(k) {
                continue;
            }
            let loc = reader.tensor_loc(k)?;
            let (_, raw) = reader.read_bytes(k)?;
            if spec.ue4m4_t16_scales && is_t16_expert_scale_key(k) && loc.dtype == "F16" {
                out_tensors.push(OwnedTensor {
                    name: k.clone(),
                    dtype: "U8".to_owned(),
                    shape: loc.shape,
                    bytes: convert_f16_scales_to_ue4m4(&raw),
                });
                ue4m4_converted += 1;
            } else {
                out_tensors.push(OwnedTensor {
                    name: k.clone(),
                    dtype: loc.dtype,
                    shape: loc.shape,
                    bytes: raw,
                });
            }
        }
        if has_int8_embed {
            let loc = reader.tensor_loc("embed.weight")?;
            let (_, raw) = reader.read_bytes("embed.weight")?;
            if loc.dtype == "BF16" {
                ensure!(loc.shape.len() == 2, "expected 2D embed.weight");
                out_tensors.extend(quantize_bf16_embed_to_int8(
                    &raw,
                    loc.shape[0],
                    loc.shape[1],
                )?);
            } else {
                out_tensors.push(OwnedTensor {
                    name: "embed.weight".to_owned(),
                    dtype: loc.dtype,
                    shape: loc.shape,
                    bytes: raw,
                });
                if reader.contains("embed.scale") {
                    let sloc = reader.tensor_loc("embed.scale")?;
                    let (_, sraw) = reader.read_bytes("embed.scale")?;
                    out_tensors.push(OwnedTensor {
                        name: "embed.scale".to_owned(),
                        dtype: sloc.dtype,
                        shape: sloc.shape,
                        bytes: sraw,
                    });
                }
            }
        }
        for pref in &quant_prefixes {
            out_tensors.extend(nvfp4_tensors_for_prefix(reader, pref)?);
        }

        write_aligned_safetensors(&dst_path, &out_tensors)?;
        for t in &out_tensors {
            new_wm.insert(t.name.clone(), shard_name.clone());
        }
        let sz = fs::metadata(&dst_path)?.len();
        total_bytes += sz;
        eprintln!(
            "[repack] ({:2}/{}) {shard_name}: {} nvfp4={} ue4m4={} i8_emb={} -> {:.2} GiB",
            shard_idx + 1,
            shard_keys.len(),
            if let Some(l) = upgraded_lid {
                format!("UPGRADED L{l} (K3)")
            } else {
                "repacked".to_owned()
            },
            quant_prefixes.len(),
            ue4m4_converted,
            usize::from(has_int8_embed),
            sz as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    // Update manifest (`recipe` + upgraded layers' specs from donor).
    manifest.recipe = spec.target_recipe;
    for &lid in &upgrade_set {
        if let Some(d_spec) = donor_manifest.layers.get(&lid) {
            manifest.layers.insert(lid, d_spec.clone());
        }
    }
    ensure!(
        !new_wm.is_empty(),
        "repack produced empty model.safetensors.index.json"
    );
    let idx_out = json!({
        "metadata": { "total_size": total_bytes },
        "weight_map": new_wm,
    });
    fs::write(
        spec.dst_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&idx_out)?,
    )?;
    fs::write(
        spec.dst_dir.join(DSV41_MANIFEST_FILENAME),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    eprintln!(
        "[repack-v2] DONE in {:.1}s -> {} ({:.2} GiB total disk)",
        t0.elapsed().as_secs_f64(),
        spec.dst_dir.display(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "packs local ~/models/deepseek-v41-flash-t16-102g-mac-v2 on Axiom"]
    fn pack_local_t16_102g_mac_v2() {
        let home = std::env::var("HOME").expect("HOME env");
        let base_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-102g-mac");
        let donor_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-124g");
        let dst_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-102g-mac-v2");
        repack_dsv41_mac_v2(&Dsv41MacV2RepackSpec {
            base_dir: &base_dir,
            donor_dir: &donor_dir,
            dst_dir: &dst_dir,
            upgrade_layers: &[4, 15, 19, 20, 21, 23],
            keep_fp8_dense_layers: &[0, 1, 39],
            nvfp4_lm_head: true,
            nvfp4_dspark_dense: true,
            ue4m4_t16_scales: false,
            int8_embed: false,
            target_recipe: Dsv41PackRecipe::T16Knapsack102GMacV2,
        })
        .expect("repack t16-102g-mac-v2");
    }

    #[test]
    #[ignore = "packs local ~/models/deepseek-v41-flash-t16-102g-mac-v3 (40/40 K3 + UE4M4 + INT8 embed) on Axiom"]
    fn pack_local_t16_102g_mac_v3() {
        let home = std::env::var("HOME").expect("HOME env");
        // Base on v2 (already has NVFP4 dense on L2..38, NVFP4 lm_head, NVFP4 DSpark dense)
        // and upgrade all 8 remaining K2 layers (L28..34, L37) from t16-124g -> 40/40 full K3!
        let base_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-102g-mac-v2");
        let donor_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-124g");
        let dst_dir = Path::new(&home).join("models/deepseek-v41-flash-t16-102g-mac-v3");
        repack_dsv41_mac_v2(&Dsv41MacV2RepackSpec {
            base_dir: &base_dir,
            donor_dir: &donor_dir,
            dst_dir: &dst_dir,
            upgrade_layers: &[28, 29, 30, 31, 32, 33, 34, 37],
            keep_fp8_dense_layers: &[0, 1, 39],
            nvfp4_lm_head: true,
            nvfp4_dspark_dense: true,
            ue4m4_t16_scales: true,
            int8_embed: true,
            target_recipe: Dsv41PackRecipe::T16Knapsack102GMacV3,
        })
        .expect("repack t16-102g-mac-v3");
    }
}
