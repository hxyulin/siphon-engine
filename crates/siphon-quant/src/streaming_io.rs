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

/// Maximum uncompressed tensor bytes per output `.safetensors` shard (~4.2 GiB < 5 GB HF limit).
pub(crate) const MAX_SHARD_BYTES: usize = 4_500_000_000;

/// Standard Hugging Face metadata assets copied alongside packed checkpoints.
pub(crate) const STANDARD_METADATA_FILES: &[&str] = &[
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

/// Copies whichever files in `files` exist under `src_dir` into `dst_dir`.
pub(crate) fn copy_matching_assets(src_dir: &Path, dst_dir: &Path, files: &[&str]) -> Result<()> {
    for fname in files {
        let src = src_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(fname))
                .with_context(|| format!("copying {} to {}", src.display(), dst_dir.display()))?;
        }
    }
    Ok(())
}

pub(crate) fn copy_metadata_assets(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    copy_matching_assets(src_dir, dst_dir, STANDARD_METADATA_FILES)
}

pub(crate) fn write_json_pretty<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    fs::write(path, serde_json::to_string_pretty(val)?)
        .with_context(|| format!("writing {}", path.display()))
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

pub(crate) fn resolve_stage_range(
    stage: Option<(usize, usize)>,
    num_hidden_layers: usize,
) -> Result<(usize, usize)> {
    match stage {
        None => Ok((0, num_hidden_layers)),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            Ok((s, e))
        }
    }
}

pub(crate) fn read_index_weight_map(dir: &Path) -> Result<BTreeMap<String, String>> {
    let path = dir.join("model.safetensors.index.json");
    let text = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let root: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    Ok(root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", path.display()))?
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
        .collect())
}

pub(crate) fn hardlink_or_symlink_shard(src_path: &Path, dst_path: &Path) -> Result<()> {
    if dst_path.exists() || dst_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(dst_path);
    }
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

// ---------------------------------------------------------------------------
// Shared Parallel Row Helpers, PRNG, and SQNR
// ---------------------------------------------------------------------------

pub(crate) fn cpu_threads(n_items: usize, cap: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(cap)
        .min(n_items.max(1))
}

/// Splits `buf` (`n_rows * stride` elements) across CPU threads and invokes
/// `f(start_row, take_rows, slice)`.
pub(crate) fn par_chunks_mut<T: Send, F>(buf: &mut [T], n_rows: usize, stride: usize, f: F)
where
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if n_rows == 0 || stride == 0 {
        return;
    }
    let n_threads = cpu_threads(n_rows, usize::MAX);
    if n_threads <= 1 {
        f(0, n_rows, buf);
        return;
    }
    let rows_per_t = n_rows.div_ceil(n_threads);
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (ti, chunk) in buf.chunks_mut(rows_per_t * stride).enumerate() {
            let start = ti * rows_per_t;
            let take = chunk.len() / stride;
            scope.spawn(move || f_ref(start, take, chunk));
        }
    });
}

/// Splits two row-aligned buffers (`a`: `n_rows * stride_a`, `b`: `n_rows * stride_b`) in lockstep
/// across CPU threads and invokes `f(start_row, take_rows, slice_a, slice_b)`.
pub(crate) fn par_zip_chunks_mut<A: Send, B: Send, F>(
    a: &mut [A],
    stride_a: usize,
    b: &mut [B],
    stride_b: usize,
    n_rows: usize,
    f: F,
) where
    F: Fn(usize, usize, &mut [A], &mut [B]) + Sync,
{
    if n_rows == 0 || stride_a == 0 || stride_b == 0 {
        return;
    }
    let n_threads = cpu_threads(n_rows, usize::MAX);
    if n_threads <= 1 {
        f(0, n_rows, a, b);
        return;
    }
    let rows_per_t = n_rows.div_ceil(n_threads);
    let f_ref = &f;
    std::thread::scope(|scope| {
        for (ti, (ac, bc)) in a
            .chunks_mut(rows_per_t * stride_a)
            .zip(b.chunks_mut(rows_per_t * stride_b))
            .enumerate()
        {
            let start = ti * rows_per_t;
            let take = bc.len() / stride_b;
            scope.spawn(move || f_ref(start, take, ac, bc));
        }
    });
}

/// Deterministic SplitMix64 PRNG shared across EoRA, prefetch MLP, and unit tests.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f32_centered(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }

    pub(crate) fn next_normal_f64(&mut self) -> f64 {
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[cfg(test)]
    pub(crate) fn next_normal_f32(&mut self) -> f32 {
        self.next_normal_f64() as f32
    }
}

/// Computes SQNR in dB (`10 * log10(sig_sq / err_sq)`), capping near-zero error at `120.0 dB`.
pub(crate) fn sqnr_db(sig_sq: f64, err_sq: f64) -> f64 {
    if sig_sq <= 0.0 {
        0.0
    } else if err_sq <= 1e-30 * sig_sq {
        120.0
    } else {
        10.0 * (sig_sq / err_sq).log10()
    }
}

#[cfg(test)]
pub(crate) fn dequant_absvq_slab_f32(
    fmt: siphon_runtime::absvq::MoeMatrixFormat,
    codes: &[u8],
    scales_bytes: &[u8],
    n_rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    let scales_u16: Vec<u16> = scales_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let ew = crate::dsv41_pack::build_quant_expert_weight(
        fmt,
        codes.to_vec(),
        scales_u16,
        1,
        n_rows,
        in_dim,
        8,
    );
    let mut out = vec![0.0_f32; n_rows * in_dim];
    for r in 0..n_rows {
        crate::dsv41_ldlq::dequant_expert_weight_row(
            &ew,
            0,
            r,
            &mut out[r * in_dim..(r + 1) * in_dim],
        );
    }
    out
}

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

    pub(crate) fn flush_named_shard(
        &mut self,
        shard_fname: String,
        merged_weight_map: &mut BTreeMap<String, String>,
        new_shards: &mut BTreeSet<String>,
        total_written_bytes: &mut u64,
    ) -> Result<u64> {
        let (shard_bytes, written_names) =
            write_pending_to_shard_path(&self.dst_dir.join(&shard_fname), &self.pending)?;
        self.pending.clear();
        self.pending_bytes = 0;
        for name in written_names {
            merged_weight_map.insert(name, shard_fname.clone());
        }
        new_shards.insert(shard_fname);
        *total_written_bytes += shard_bytes;
        Ok(shard_bytes)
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
        write_json_pretty(&self.dst_dir.join("model.safetensors.index.json"), &index)?;
        Ok((n, self.total_tensors, self.total_written_bytes))
    }
}

/// Loaded contiguous NVFP4 routed-expert slab `(out_dim, in_dim, nvfp4_q, nvfp4_s, gs2)`.
pub(crate) struct ContiguousNvfp4Slab {
    pub(crate) out_dim: usize,
    pub(crate) in_dim: usize,
    pub(crate) weight: Vec<u8>,
    pub(crate) scale: Vec<u8>,
    pub(crate) gs2: Vec<f32>,
}

/// Loads `n_experts` per-expert NVFP4 or MXFP4 tensors (repacking MXFP4 -> NVFP4 on the fly)
/// into a contiguous [`ContiguousNvfp4Slab`].
pub(crate) fn load_nvfp4_or_mxfp4_expert_slab<'a>(
    label: &str,
    n_experts: usize,
    src_index: &'a StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    key_for: impl Fn(usize, &str) -> Option<&'a str>,
) -> Result<ContiguousNvfp4Slab> {
    let get_loc =
        |e: usize, suf: &str, expect_shape: Option<[usize; 2]>| -> Result<&'a SrcTensorLoc> {
            let key = key_for(e, suf)
                .ok_or_else(|| anyhow::anyhow!("{label}: missing expert {e} `.{suf}`"))?;
            let loc = &src_index.tensors[key];
            if let Some(sh) = expect_shape {
                ensure!(
                    loc.shape == sh,
                    "{label} expert {e} `.{suf}` shape {:?} != {sh:?}",
                    loc.shape
                );
            }
            Ok(loc)
        };
    let e0_loc = get_loc(0, "weight", None)?;
    ensure!(
        e0_loc.shape.len() == 2,
        "{label}: expert 0 weight must be 2D (got {:?})",
        e0_loc.shape
    );
    let (out_dim, packed_k) = (e0_loc.shape[0], e0_loc.shape[1]);
    let in_dim = packed_k * 2;
    let s_cols = in_dim / 16;
    let (q_stride, s_stride) = (out_dim * packed_k, out_dim * s_cols);

    let mut weight = vec![0u8; n_experts * q_stride];
    let mut scale = vec![0u8; n_experts * s_stride];
    let mut gs2 = vec![1.0_f32; n_experts];

    if key_for(0, "weight_scale").is_some() {
        for (e, g_slot) in gs2.iter_mut().enumerate() {
            let w_loc = get_loc(e, "weight", Some([out_dim, packed_k]))?;
            let s_loc = get_loc(e, "weight_scale", Some([out_dim, s_cols]))?;
            pool.read_tensor_into(w_loc, &mut weight[e * q_stride..(e + 1) * q_stride])?;
            pool.read_tensor_into(s_loc, &mut scale[e * s_stride..(e + 1) * s_stride])?;
            if let Some(g2_key) = key_for(e, "weight_scale_2") {
                let g2_loc = &src_index.tensors[g2_key];
                ensure!(
                    g2_loc.byte_len == 4,
                    "{label} expert {e} `.weight_scale_2` must be 4-byte F32"
                );
                let mut g2_buf = [0u8; 4];
                pool.read_tensor_into(g2_loc, &mut g2_buf)?;
                *g_slot = f32::from_le_bytes(g2_buf);
            }
        }
    } else {
        ensure!(
            in_dim.is_multiple_of(32),
            "{label}: MXFP4 in_dim ({in_dim}) must be a multiple of 32"
        );
        let mx_s_cols = in_dim / 32;
        let (mut exp_q, mut exp_s) = (vec![0u8; q_stride], vec![0u8; out_dim * mx_s_cols]);
        for (e, g_slot) in gs2.iter_mut().enumerate() {
            let w_loc = get_loc(e, "weight", Some([out_dim, packed_k]))?;
            let s_loc = get_loc(e, "scale", Some([out_dim, mx_s_cols]))?;
            pool.read_tensor_into(w_loc, &mut exp_q)?;
            pool.read_tensor_into(s_loc, &mut exp_s)?;
            let (q_e, s_e, g_e) =
                siphon_runtime::absvq::repack_mxfp4_to_nvfp4(&exp_q, &exp_s, out_dim, in_dim);
            weight[e * q_stride..(e + 1) * q_stride].copy_from_slice(&q_e);
            scale[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s_e);
            *g_slot = g_e;
        }
    }

    Ok(ContiguousNvfp4Slab {
        out_dim,
        in_dim,
        weight,
        scale,
        gs2,
    })
}

/// Pushes a contiguous `[n_experts, out_dim, ...]` packed MoE weight+scale pair into `writer`.
#[expect(
    clippy::too_many_arguments,
    reason = "contiguous MoE slab tensor metadata + payload buffers + optional shard byte limit"
)]
pub(crate) fn push_packed_moe_slab(
    writer: &mut StreamingShardWriter,
    base_prefix: &str,
    n_experts: usize,
    out_dim: usize,
    q_cols: usize,
    codes: Vec<u8>,
    scale_dtype: &str,
    s_cols: usize,
    scales: Vec<u8>,
    shard_limit: Option<usize>,
) -> Result<()> {
    for (name, dtype, shape, data) in [
        (
            format!("{base_prefix}.weight"),
            "U8",
            vec![n_experts, out_dim, q_cols],
            codes,
        ),
        (
            format!("{base_prefix}.scale"),
            scale_dtype,
            vec![n_experts, out_dim, s_cols],
            scales,
        ),
    ] {
        if let Some(limit) = shard_limit {
            writer.push_with_limit(name, dtype.to_owned(), shape, data, limit)?;
        } else {
            writer.push(name, dtype.to_owned(), shape, data);
        }
    }
    Ok(())
}

/// Pushes a contiguous `[n_experts, out_dim, in_dim]` ModelOpt NVFP4 expert slab into `writer`.
#[expect(
    clippy::too_many_arguments,
    reason = "contiguous NVFP4 slab tensor metadata + payload buffers"
)]
pub(crate) fn push_nvfp4_moe_slab(
    writer: &mut StreamingShardWriter,
    base_prefix: &str,
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    weight: Vec<u8>,
    weight_scale: Vec<u8>,
    weight_scale_2: &[f32],
) {
    let gs2_bytes: Vec<u8> = weight_scale_2
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer.push(
        format!("{base_prefix}.weight"),
        "U8".to_owned(),
        vec![n_experts, out_dim, in_dim / 2],
        weight,
    );
    writer.push(
        format!("{base_prefix}.weight_scale"),
        "F8_E4M3".to_owned(),
        vec![n_experts, out_dim, in_dim / 16],
        weight_scale,
    );
    writer.push(
        format!("{base_prefix}.weight_scale_2"),
        "F32".to_owned(),
        vec![n_experts],
        gs2_bytes,
    );
}
