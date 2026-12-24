use std::{
    collections::BTreeMap,
    fs::File,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context as _, bail};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

/// Every tensor in a directory of `.safetensors` files, memory-mapped.
///
/// All files in the directory are read, including ones the index omits,
/// such as the draft model's `mtp.safetensors`.
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<(PathBuf, Arc<Mmap>)>,
    tensors: BTreeMap<String, TensorEntry>,
}

/// Shared read-only view into one memory-mapped tensor slice in a `.safetensors` file.
///
/// Keeps only the underlying `Mmap` alive without pinning host RAM, so the OS page cache
/// retains hot pages automatically and evicts cold pages back to storage under memory pressure.
#[derive(Debug, Clone)]
pub struct MmapSlice {
    mmap: Arc<Mmap>,
    range: Range<usize>,
}

impl MmapSlice {
    /// Memory-maps a byte range `[offset..offset + len)` directly from a local file on disk.
    pub fn from_file_range(path: &Path, offset: u64, len: usize) -> anyhow::Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let start = usize::try_from(offset)
            .with_context(|| format!("mmap offset {offset} overflows usize"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("mmap range overflow for {}", path.display()))?;
        // SAFETY: Read-only mmap of an immutable checkpoint shard.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("memory-mapping {}", path.display()))?;
        if end > mmap.len() {
            bail!(
                "mmap slice {}..{} exceeds file length {} for {}",
                start,
                end,
                mmap.len(),
                path.display()
            );
        }
        Ok(Self {
            mmap: Arc::new(mmap),
            range: start..end,
        })
    }

    /// Borrows the memory-mapped bytes of this tensor slice without copying or pinning.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap[self.range.clone()]
    }

    /// Length of this tensor slice in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether this tensor slice is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Hints to the OS that accesses into this tensor slice are random (disabling large
    /// sequential readahead on cold NVMe/SSD page faults).
    pub fn advise_random(&self) {
        #[cfg(unix)]
        {
            let _ =
                self.mmap
                    .advise_range(memmap2::Advice::Random, self.range.start, self.range.len());
        }
    }
}

/// Location and layout of one stored tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    /// Element type recorded in the safetensors header.
    pub dtype: Dtype,
    /// Tensor dimension lengths in storage order.
    pub shape: Vec<usize>,
    file: usize,
    bytes: Range<usize>,
}

impl TensorEntry {
    /// Constructs a [`TensorEntry`] for a remote HTTP-streamed safetensors shard.
    #[must_use]
    pub const fn new_remote(
        dtype: Dtype,
        shape: Vec<usize>,
        file: usize,
        bytes: Range<usize>,
    ) -> Self {
        Self {
            dtype,
            shape,
            file,
            bytes,
        }
    }

    /// Stored size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Owning shard index within the checkpoint.
    #[inline]
    #[must_use]
    pub const fn file_index(&self) -> usize {
        self.file
    }

    /// Absolute byte range within the owning shard file.
    #[inline]
    #[must_use]
    pub fn byte_range(&self) -> Range<usize> {
        self.bytes.clone()
    }
}

impl Checkpoint {
    /// Directory containing this checkpoint's safetensors files, if any were mapped.
    #[must_use]
    pub fn dir(&self) -> Option<&Path> {
        self.files.first().and_then(|(p, _)| p.parent())
    }

    /// Maps every `*.safetensors` file in `dir` and indexes its tensors.
    ///
    /// The mapped files must remain unchanged until the checkpoint is dropped.
    ///
    /// # Errors
    ///
    /// Returns an error if no safetensors files are found, a directory entry or file
    /// cannot be read or mapped, a header is invalid, or a tensor name appears twice.
    pub fn open(dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let dir = dir.as_ref();
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("listing {}", dir.display()))?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<Result<_, _>>()?;
        paths.retain(|p| p.extension().is_some_and(|ext| ext == "safetensors"));
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors files in {}", dir.display());
        }

        let mut files = Vec::with_capacity(paths.len());
        let mut tensors = BTreeMap::new();
        for (file_index, path) in paths.into_iter().enumerate() {
            let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: checkpoint files are treated as read-only for the life of the process.
            // Another process truncating one while it is mapped would be a bug outside our control.
            let map = unsafe { Mmap::map(&file) }
                .with_context(|| format!("mapping {}", path.display()))?;
            let (header_len, metadata) = SafeTensors::read_metadata(&map)
                .with_context(|| format!("reading header of {}", path.display()))?;
            let data_start = 8 + header_len;
            for (name, info) in metadata.tensors() {
                let (start, end) = info.data_offsets;
                let entry = TensorEntry {
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    file: file_index,
                    bytes: data_start + start..data_start + end,
                };
                if tensors.insert(name.clone(), entry).is_some() {
                    bail!("tensor {name} appears in more than one file");
                }
            }
            files.push((path, Arc::new(map)));
        }
        Ok(Self { files, tensors })
    }

    /// All tensors, sorted by name.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorEntry)> {
        self.tensors
            .iter()
            .map(|(name, entry)| (name.as_str(), entry))
    }

    /// Looks up the tensor with the exact stored name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    /// Borrows the stored bytes of an entry obtained from this checkpoint.
    ///
    /// # Panics
    ///
    /// May panic if the entry came from a different checkpoint.
    #[must_use]
    pub fn bytes(&self, entry: &TensorEntry) -> &[u8] {
        &self.files[entry.file].1[entry.bytes.clone()]
    }

    /// Returns a cloned shared memory-mapped view of an entry obtained from this checkpoint.
    ///
    /// Unlike copying into pinned RAM, this retains zero locked host memory and relies on the
    /// OS page cache backed directly by the `.safetensors` file on disk.
    ///
    /// # Panics
    ///
    /// May panic if the entry came from a different checkpoint.
    #[must_use]
    pub fn mmap_slice(&self, entry: &TensorEntry) -> MmapSlice {
        MmapSlice {
            mmap: Arc::clone(&self.files[entry.file].1),
            range: entry.bytes.clone(),
        }
    }

    /// Iterates over the underlying memory-mapped `.safetensors` shard mappings.
    pub fn shard_mmaps(&self) -> impl Iterator<Item = &Arc<Mmap>> {
        self.files.iter().map(|(_, mmap)| mmap)
    }

    /// Returns the path that backs an entry obtained from this checkpoint.
    ///
    /// # Panics
    ///
    /// May panic if the entry came from a different checkpoint.
    #[must_use]
    pub fn file_path(&self, entry: &TensorEntry) -> &Path {
        &self.files[entry.file].0
    }
}
