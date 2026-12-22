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
use serde_json::{Map, Value, json};

use crate::dsv41::Dsv41LinearWeight;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41_eval::quantize_linear_to_nvfp4;
use crate::dsv41_pack::{DSV41_MANIFEST_FILENAME, Dsv41PackRecipe, Dsv41QuantManifest};

/// Specification for repacking a packed `T16` DeepSeek-V4.1 checkpoint into `t16-102g-mac-v2`.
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
        for k in &src_keys {
            if let Some(pref) = k.strip_suffix(".weight")
                && should_quantize_prefix(
                    pref,
                    &keep_fp8_set,
                    spec.nvfp4_lm_head,
                    spec.nvfp4_dspark_dense,
                )
            {
                quant_prefixes.insert(pref.to_owned());
            }
        }

        let dst_path = spec.dst_dir.join(shard_name);
        if upgraded_lid.is_none() && quant_prefixes.is_empty() {
            // Untouched shard (e.g. embed, vision, L0, L1, L39) -> direct byte-exact file copy.
            fs::copy(spec.base_dir.join(shard_name), &dst_path)
                .with_context(|| format!("copying untouched shard {shard_name}"))?;
            for k in &src_keys {
                new_wm.insert(k.clone(), shard_name.clone());
            }
            let sz = fs::metadata(&dst_path)?.len();
            total_bytes += sz;
            eprintln!(
                "[repack-v2] ({:2}/{}) {shard_name}: copied untouched ({:.2} GiB)",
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

        let mut out_tensors: Vec<OwnedTensor> = Vec::with_capacity(src_keys.len() + 16);
        for k in &src_keys {
            if skip_keys.contains(k) {
                continue;
            }
            let loc = reader.tensor_loc(k)?;
            let (_, raw) = reader.read_bytes(k)?;
            out_tensors.push(OwnedTensor {
                name: k.clone(),
                dtype: loc.dtype,
                shape: loc.shape,
                bytes: raw,
            });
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
            "[repack-v2] ({:2}/{}) {shard_name}: {} quant={} -> {:.2} GiB",
            shard_idx + 1,
            shard_keys.len(),
            if let Some(l) = upgraded_lid {
                format!("UPGRADED L{l} (K3)")
            } else {
                "repacked".to_owned()
            },
            quant_prefixes.len(),
            sz as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    // Update manifest (`recipe = t16-102g-mac-v2` + upgraded layers' specs from donor).
    manifest.recipe = Dsv41PackRecipe::T16Knapsack102GMacV2;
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
        })
        .expect("repack t16-102g-mac-v2");
    }
}
