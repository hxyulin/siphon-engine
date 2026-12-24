//! Header-only streaming safetensors index, bounded-FD shard reader pool, and streaming shard
//! writer for `< 16 GB` peak host RAM packing of large checkpoints.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{BufWriter, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Serialize;
use serde_json::Value;

use siphon_runtime::engram::read_safetensors_header_json;

// ---------------------------------------------------------------------------
// Header-only streaming source checkpoint index (0 mmap, 0 data pre-loaded)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct SrcTensorLoc {
    pub(crate) shard_path: PathBuf,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    abs_offset: u64,
    pub(crate) byte_len: usize,
}

pub(crate) struct StreamingSourceIndex {
    pub(crate) tensors: BTreeMap<String, SrcTensorLoc>,
}

impl StreamingSourceIndex {
    pub(crate) fn open(src_dir: &Path) -> Result<Self> {
        let mut shard_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let index_path = src_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
                for val in wm.values() {
                    if let Some(fname) = val.as_str() {
                        let p = Path::new(fname);
                        shard_paths.insert(if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            src_dir.join(fname)
                        });
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            for entry in
                fs::read_dir(src_dir).with_context(|| format!("listing {}", src_dir.display()))?
            {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "safetensors") {
                    shard_paths.insert(path);
                }
            }
        }
        ensure!(
            !shard_paths.is_empty(),
            "no .safetensors files found in {}",
            src_dir.display()
        );

        let mut tensors = BTreeMap::new();
        for path in shard_paths {
            let (header, data_base) = read_safetensors_header_json(&path)?;
            for (name, val) in header {
                if name == "__metadata__" {
                    continue;
                }
                let obj = val.as_object().ok_or_else(|| {
                    anyhow::anyhow!("invalid header entry `{name}` in {}", path.display())
                })?;
                let dtype = obj
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for `{name}`"))?
                    .to_owned();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| anyhow::anyhow!("invalid shape dim for `{name}`"))
                    })
                    .collect::<Result<_>>()?;
                let offsets = obj
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for `{name}`"))?;
                let start = offsets[0]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid start offset for `{name}`"))?;
                let end = offsets[1]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid end offset for `{name}`"))?;
                ensure!(end >= start, "invalid offsets for `{name}`");
                let loc = SrcTensorLoc {
                    shard_path: path.clone(),
                    dtype,
                    shape,
                    abs_offset: data_base + start,
                    byte_len: usize::try_from(end - start)?,
                };
                if tensors.insert(name.clone(), loc).is_some() {
                    bail!("duplicate tensor `{name}` across source shards");
                }
            }
        }
        Ok(Self { tensors })
    }
}

/// Short-lived handle cache opened per layer / per group and dropped immediately after flushing.
pub(crate) struct ShardReaderPool {
    files: HashMap<PathBuf, File>,
}

impl ShardReaderPool {
    pub(crate) fn new() -> Self {
        Self {
            files: HashMap::new(),
        }
    }

    pub(crate) fn read_tensor_bytes(&mut self, loc: &SrcTensorLoc) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; loc.byte_len];
        self.read_tensor_into(loc, &mut buf)?;
        Ok(buf)
    }

    pub(crate) fn read_tensor_into(&mut self, loc: &SrcTensorLoc, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == loc.byte_len);
        let file = match self.files.entry(loc.shard_path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let f = File::open(&loc.shard_path)
                    .with_context(|| format!("opening {}", loc.shard_path.display()))?;
                e.insert(f)
            }
        };
        file.seek(SeekFrom::Start(loc.abs_offset))?;
        file.read_exact(dst)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Output Safetensors Shard Writer
// ---------------------------------------------------------------------------

pub(crate) struct PendingTensor {
    pub(crate) name: String,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Vec<u8>,
}

#[derive(Serialize)]
pub(crate) struct HeaderEntry<'a> {
    pub(crate) dtype: &'a str,
    pub(crate) shape: &'a [usize],
    pub(crate) data_offsets: [usize; 2],
}

#[derive(Serialize)]
pub(crate) struct IndexFile {
    pub(crate) metadata: IndexMetadata,
    pub(crate) weight_map: BTreeMap<String, String>,
}

#[derive(Serialize)]
pub(crate) struct IndexMetadata {
    pub(crate) total_size: u64,
}

/// Writes `pending` tensors directly into a single `.safetensors` file at `shard_path`, returning
/// `(written_bytes, tensor_names)`.
pub(crate) fn write_pending_to_shard_path(
    shard_path: &Path,
    pending: &[PendingTensor],
) -> Result<(u64, Vec<String>)> {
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

    let file = File::create(shard_path)
        .with_context(|| format!("creating shard {}", shard_path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let hlen = u64::try_from(header_bytes.len())?;
    w.write_all(&hlen.to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for t in pending {
        w.write_all(&t.data)?;
    }
    w.flush()?;
    Ok((u64::try_from(offset)?, names))
}

#[cfg(test)]
pub(crate) fn write_test_shard_owned(
    path: &Path,
    tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>,
) -> (u64, Vec<String>) {
    let pending: Vec<PendingTensor> = tensors
        .into_iter()
        .map(|(name, dtype, shape, data)| PendingTensor {
            name,
            dtype: dtype.to_owned(),
            shape,
            data,
        })
        .collect();
    write_pending_to_shard_path(path, &pending).expect("write test shard")
}

pub(crate) struct StreamingShardWriter {
    dst_dir: PathBuf,
    pub(crate) pending: Vec<PendingTensor>,
    pub(crate) pending_bytes: usize,
    written_shards: Vec<(String, Vec<String>)>,
    external_weight_map: BTreeMap<String, String>,
    total_written_bytes: u64,
    total_tensors: usize,
}

impl StreamingShardWriter {
    pub(crate) fn new(dst_dir: &Path) -> Result<Self> {
        fs::create_dir_all(dst_dir)
            .with_context(|| format!("creating output directory {}", dst_dir.display()))?;
        Ok(Self {
            dst_dir: dst_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            written_shards: Vec::new(),
            external_weight_map: BTreeMap::new(),
            total_written_bytes: 0,
            total_tensors: 0,
        })
    }

    pub(crate) fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) {
        self.pending_bytes += data.len();
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            data,
        });
    }

    pub(crate) fn push_with_limit(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        data: Vec<u8>,
        max_bytes: usize,
    ) -> Result<()> {
        if !self.pending.is_empty() && self.pending_bytes + data.len() > max_bytes {
            self.flush_shard()?;
        }
        self.push(name, dtype, shape, data);
        Ok(())
    }

    pub(crate) fn register_external(&mut self, tensor_name: String, shard_filename: String) {
        self.external_weight_map.insert(tensor_name, shard_filename);
        self.total_tensors += 1;
    }

    pub(crate) fn flush_shard(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let shard_idx = self.written_shards.len() + 1;
        let tmp_name = format!("shard-{shard_idx:05}.tmp.safetensors");
        let tmp_path = self.dst_dir.join(&tmp_name);
        let (written, names) = write_pending_to_shard_path(&tmp_path, &self.pending)?;
        self.total_written_bytes += written;
        self.total_tensors += self.pending.len();
        self.written_shards.push((tmp_name, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(usize, usize, u64)> {
        self.flush_shard()?;
        let n = self.written_shards.len();
        let mut weight_map = self.external_weight_map;
        for (i, (tmp_name, names)) in self.written_shards.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            fs::rename(self.dst_dir.join(&tmp_name), self.dst_dir.join(&final_name))?;
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
        }
        let index = IndexFile {
            metadata: IndexMetadata {
                total_size: self.total_written_bytes,
            },
            weight_map,
        };
        let index_json = serde_json::to_string_pretty(&index)?;
        fs::write(
            self.dst_dir.join("model.safetensors.index.json"),
            index_json,
        )?;
        Ok((n, self.total_tensors, self.total_written_bytes))
    }
}
