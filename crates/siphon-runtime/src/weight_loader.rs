//! Backend-generic safetensors checkpoint loader parameterized over [`DeviceAllocator`].
//!
//! Eliminates per-backend and per-model safetensors parsing boilerplate across NVIDIA CUDA
//! (`CudaStream`), Apple Silicon Metal (`MetalDevice`), and CPU tests (`HostAllocator`).
//! Automatically detects `NVFP4`, `MXFP8`, `FP8`, `INT8`, and `BF16` linear weight layouts
//! from safetensors tensor suffixes and loads complete decoder layers driven by
//! [`siphon::DecoderArchSpec`] and [`siphon::WeightNameScheme`].

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::Dtype;
pub use siphon::WeightNameScheme;
pub use siphon::arch_spec::TpShard;
use siphon::{
    Checkpoint, DecoderArchSpec, FfnSpec, Mistral5Config, MixerSpec, MuseGlimmerDflashConfig,
    NormKind, NormSpec, QkNormSpec, SparseAttnKind, TensorEntry, http_client::RemoteHttpClient,
    mistral5::canonicalize_weight_name,
};

use crate::{
    linear_weights::{
        DeviceBuffer, Dflash2BaseWeights, DflashConvWeights, DflashLayerWeights, DflashLinear,
        GenericAttnWeights, GenericDenseFfnWeights, GenericDsaIndexerWeights, GenericDsaWeights,
        GenericFfnWeights, GenericGdpWeights, GenericLayerWeights, GenericMamba2Weights,
        GenericMixerWeights, GenericMoeWeights, LinearQuantFormat, LinearWeight, Nvfp4Linear,
        StackedExpertWeights, WideConnLogits,
    },
    nvfp4_host::{HostNvfp4Table, bf16_bits_to_f32, parse_nvfp4_slices},
};

mod dyn_quant;

pub(crate) use dyn_quant::{DenseProjRole, load_weight_matrix_sharded_with_target};
pub use dyn_quant::{
    DenseQuantStats, DenseWeightQuant, load_weight_matrix_quantized,
    load_weight_matrix_sharded_quantized,
};

/// Tensor-parallel sharding axis for a 2D linear weight matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShardAxis {
    /// Keep the full weight matrix replicated on every tensor-parallel rank.
    Replicated,
    /// Shard output rows (`out_dim`) evenly across ranks (`[r0..r1, 0..in_dim]`).
    Row,
    /// Shard input columns (`in_dim`) evenly across ranks (`[0..out_dim, c0..c1]`).
    Col,
}

/// Backend-agnostic device memory allocator implemented for CUDA streams, Metal devices,
/// and host memory ([`HostAllocator`]).
pub trait DeviceAllocator {
    /// Device buffer handle produced by this allocator.
    type Buf: DeviceBuffer;

    /// Allocates a device buffer and uploads `bytes` into it.
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf>;

    /// Allocates a zero-initialized device buffer of `bytes` bytes.
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf>;

    /// Optional available device VRAM budget in bytes, used to decide whether large 3D MoE expert
    /// slabs should stay host-mmap-offloaded behind a shared GPU SLRU cache instead of uploading
    /// every layer's full expert slab to VRAM.
    #[inline]
    fn device_vram_budget_bytes(&self) -> Option<usize> {
        None
    }
}

impl<A: DeviceAllocator + ?Sized> DeviceAllocator for &A {
    type Buf = A::Buf;

    #[inline]
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        (**self).upload_bytes(bytes)
    }

    #[inline]
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        (**self).alloc_zeros(bytes)
    }

    #[inline]
    fn device_vram_budget_bytes(&self) -> Option<usize> {
        (**self).device_vram_budget_bytes()
    }
}

/// CPU host-memory [`DeviceAllocator`] backed by `Vec<u8>`, used for unit tests and host staging.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostAllocator;

impl DeviceAllocator for HostAllocator {
    type Buf = Vec<u8>;

    #[inline]
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        Ok(bytes.to_vec())
    }

    #[inline]
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        Ok(vec![0u8; bytes])
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl DeviceAllocator for std::sync::Arc<cudarc::driver::CudaStream> {
    type Buf = cudarc::driver::CudaSlice<u8>;

    #[inline]
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        Ok(cudarc::driver::CudaStream::clone_htod(self, bytes)?)
    }

    #[inline]
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        Ok(cudarc::driver::CudaStream::alloc_zeros::<u8>(self, bytes)?)
    }

    #[inline]
    fn device_vram_budget_bytes(&self) -> Option<usize> {
        cudarc::driver::result::mem_get_info()
            .ok()
            .map(|(free, _total)| free)
    }
}

#[cfg(target_os = "macos")]
impl DeviceAllocator for crate::metal::device::MetalDevice {
    type Buf = crate::metal::device::MetalBuffer;

    #[inline]
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        self.buffer_from_bytes(bytes)
    }

    #[inline]
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.alloc_buffer(bytes)
    }
}

#[cfg(feature = "vulkan")]
impl DeviceAllocator for laminar_runtime::vulkan::VulkanRuntime {
    type Buf = laminar_runtime::vulkan::VulkanBuffer;

    #[inline]
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        self.alloc_device_local_bytes(bytes)
    }

    #[inline]
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.alloc_device_local_buffer(bytes)
    }
}

#[derive(Debug)]
enum ShardBackend {
    Local(Checkpoint),
    Remote {
        client: RemoteHttpClient,
        /// `(shard_filename, data_base_offset_in_file)` indexed by `TensorEntry::file_index()`.
        shards: Vec<(String, u64)>,
        tensors: BTreeMap<String, TensorEntry>,
    },
}

fn parse_safetensors_dtype(raw: &str) -> Result<Dtype> {
    match raw {
        "BOOL" => Ok(Dtype::BOOL),
        "U8" => Ok(Dtype::U8),
        "I8" => Ok(Dtype::I8),
        "F8_E5M2" => Ok(Dtype::F8_E5M2),
        "F8_E4M3" => Ok(Dtype::F8_E4M3),
        "I16" => Ok(Dtype::I16),
        "U16" => Ok(Dtype::U16),
        "F16" => Ok(Dtype::F16),
        "BF16" => Ok(Dtype::BF16),
        "I32" => Ok(Dtype::I32),
        "U32" => Ok(Dtype::U32),
        "F32" => Ok(Dtype::F32),
        "F64" => Ok(Dtype::F64),
        "I64" => Ok(Dtype::I64),
        "U64" => Ok(Dtype::U64),
        other => bail!("unsupported remote safetensors dtype `{other}`"),
    }
}

/// Unified safetensors shard index supporting both zero-copy local memory-mapped [`Checkpoint`]s
/// and zero-SSD-wear remote HTTP/1.1 `Range` streaming (`http://host:port/...`) with automatic
/// prefix, canonical alias, and quantization-format detection.
#[derive(Debug)]
pub struct ShardIndex {
    backend: ShardBackend,
    aliases: HashMap<String, String>,
}

impl ShardIndex {
    /// Opens every `*.safetensors` shard in local `dir` (zero-copy mmap) or indexes remote shards
    /// from an `http://host:port/...` URL via parallel HTTP `Range` header reads.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        if let Some(client) = RemoteHttpClient::from_path(dir) {
            return Self::open_remote(client);
        }
        Ok(Self {
            backend: ShardBackend::Local(Checkpoint::open(dir)?),
            aliases: HashMap::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parallel remote safetensors header discovery and index construction"
    )]
    fn open_remote(client: RemoteHttpClient) -> Result<Self> {
        type ParsedRemoteTensor = (String, Dtype, Vec<usize>, usize, usize);
        type ParsedRemoteShard = (String, u64, Vec<ParsedRemoteTensor>);
        let t0 = Instant::now();
        let shard_names: Vec<String> =
            if let Some(idx_bytes) = client.get_optional("model.safetensors.index.json")? {
                let root: serde_json::Value = serde_json::from_slice(&idx_bytes)
                    .context("parsing remote model.safetensors.index.json")?;
                let wmap = root
                    .get("weight_map")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(|| {
                        anyhow::anyhow!("remote model.safetensors.index.json missing weight_map")
                    })?;
                let uniq: BTreeSet<String> = wmap
                    .values()
                    .filter_map(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
                uniq.into_iter().collect()
            } else {
                vec!["model.safetensors".to_owned()]
            };

        let n_workers = shard_names.len().clamp(1, 8);
        let parsed: Vec<ParsedRemoteShard> = std::thread::scope(|s| -> Result<_> {
            let chunk_sz = shard_names.len().div_ceil(n_workers);
            let mut handles = Vec::new();
            for chunk in shard_names.chunks(chunk_sz) {
                let c = client.clone();
                handles.push(s.spawn(move || -> Result<Vec<_>> {
                    let mut out = Vec::with_capacity(chunk.len());
                    for name in chunk {
                        let Some((hdr, base_off)) = c.read_safetensors_header(name)? else {
                            continue;
                        };
                        let mut entries = Vec::with_capacity(hdr.len());
                        for (tname, val) in hdr {
                            if tname == "__metadata__" {
                                continue;
                            }
                            let obj = val.as_object().ok_or_else(|| {
                                anyhow::anyhow!("invalid tensor header for `{tname}` in {name}")
                            })?;
                            let dtype = parse_safetensors_dtype(
                                obj.get("dtype")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or(""),
                            )?;
                            let shape: Vec<usize> = obj
                                .get("shape")
                                .and_then(serde_json::Value::as_array)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("missing shape for `{tname}` in {name}")
                                })?
                                .iter()
                                .map(|v| {
                                    v.as_u64().and_then(|u| usize::try_from(u).ok()).ok_or_else(
                                        || anyhow::anyhow!("invalid shape dim in `{tname}`"),
                                    )
                                })
                                .collect::<Result<_>>()?;
                            let offs = obj
                                .get("data_offsets")
                                .and_then(serde_json::Value::as_array)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("missing data_offsets for `{tname}` in {name}")
                                })?;
                            ensure!(offs.len() == 2, "bad data_offsets in `{tname}`");
                            let o0 = usize::try_from(offs[0].as_u64().unwrap_or(0))?;
                            let o1 = usize::try_from(offs[1].as_u64().unwrap_or(0))?;
                            entries.push((tname, dtype, shape, o0, o1));
                        }
                        out.push((name.clone(), base_off, entries));
                    }
                    Ok(out)
                }));
            }
            let mut all = Vec::with_capacity(shard_names.len());
            for h in handles {
                all.extend(h.join().expect("remote header worker panicked")?);
            }
            Ok(all)
        })?;

        let mut shards = Vec::with_capacity(parsed.len());
        let mut tensors = BTreeMap::new();
        for (name, base_off, entries) in parsed {
            let shard_idx = shards.len();
            shards.push((name, base_off));
            for (tname, dtype, shape, o0, o1) in entries {
                tensors.insert(
                    tname,
                    TensorEntry::new_remote(dtype, shape, shard_idx, o0..o1),
                );
            }
        }
        eprintln!(
            "[http-shards] indexed {} tensors across {} remote shards from {} in {:.2}s",
            tensors.len(),
            shards.len(),
            client.url_for(""),
            t0.elapsed().as_secs_f64(),
        );
        Ok(Self {
            backend: ShardBackend::Remote {
                client,
                shards,
                tensors,
            },
            aliases: HashMap::new(),
        })
    }

    /// Wraps an already-opened [`Checkpoint`].
    #[must_use]
    pub fn from_checkpoint(ckpt: Checkpoint) -> Self {
        Self {
            backend: ShardBackend::Local(ckpt),
            aliases: HashMap::new(),
        }
    }

    /// Registers canonical Mistral 5 (`blocks.{b}.*`, `embed_tokens.*`, `lm_head.*`) aliases
    /// for consolidated `params.json` checkpoints using [`canonicalize_weight_name`].
    pub fn register_mistral5_aliases(&mut self, model_dir: &Path) -> Result<()> {
        if !Mistral5Config::is_mistral5_dir(model_dir) {
            return Ok(());
        }
        let cfg = Mistral5Config::load(model_dir)?;
        let sublayer_blocks = cfg.sublayer_blocks()?;
        let pairs: Vec<(String, String)> = self
            .tensors()
            .filter_map(|(raw, _)| {
                canonicalize_weight_name(raw, &sublayer_blocks).map(|canon| (canon, raw.to_owned()))
            })
            .collect();
        for (canon, raw) in pairs {
            self.aliases.entry(canon).or_insert(raw);
        }
        Ok(())
    }

    /// Resolves a canonical tensor name (or projection base name) to its raw checkpoint name.
    #[inline]
    #[must_use]
    pub fn resolve_name<'a>(&'a self, name: &'a str) -> &'a str {
        let direct = match &self.backend {
            ShardBackend::Local(ckpt) => ckpt.get(name).is_some(),
            ShardBackend::Remote { tensors, .. } => tensors.contains_key(name),
        };
        if direct {
            name
        } else {
            self.aliases.get(name).map_or(name, String::as_str)
        }
    }

    /// Resolves a projection base name (without `.weight`) to the raw checkpoint base name.
    #[must_use]
    pub fn resolve_base<'a>(&'a self, base: &'a str) -> Cow<'a, str> {
        let w = format!("{base}.weight");
        let resolved = self.resolve_name(&w);
        if resolved == w {
            Cow::Borrowed(base)
        } else if let Some(raw_base) = resolved.strip_suffix(".weight") {
            Cow::Owned(raw_base.to_owned())
        } else {
            Cow::Borrowed(base)
        }
    }

    /// Returns the underlying local [`Checkpoint`] if this index is memory-mapped locally, or
    /// `None` when backed by remote HTTP streaming.
    #[inline]
    #[must_use]
    pub const fn local_checkpoint(&self) -> Option<&Checkpoint> {
        match &self.backend {
            ShardBackend::Local(ckpt) => Some(ckpt),
            ShardBackend::Remote { .. } => None,
        }
    }

    /// Borrows the underlying local [`Checkpoint`].
    ///
    /// # Panics
    ///
    /// Panics if called on a remote HTTP-streamed [`ShardIndex`]; use [`Self::local_checkpoint`]
    /// or [`Self::bytes`] for transport-agnostic access.
    #[inline]
    #[must_use]
    pub fn checkpoint(&self) -> &Checkpoint {
        self.local_checkpoint()
            .expect("ShardIndex::checkpoint() called on remote HTTP-streamed checkpoint")
    }

    /// Returns `(client, shard_filename, absolute_byte_offset)` for `entry` when this index is
    /// backed by remote HTTP streaming, enabling zero-copy `Range` reads for giant tables (e.g.
    /// `Hy4.1` Engram embeddings).
    #[must_use]
    pub fn remote_tensor_location(
        &self,
        entry: &TensorEntry,
    ) -> Option<(&RemoteHttpClient, &str, u64)> {
        match &self.backend {
            ShardBackend::Local(_) => None,
            ShardBackend::Remote { client, shards, .. } => {
                let (shard_name, base_off) = &shards[entry.file_index()];
                let abs_off = base_off.saturating_add(entry.byte_range().start as u64);
                Some((client, shard_name.as_str(), abs_off))
            }
        }
    }

    /// Looks up exact tensor metadata by name (checking canonical aliases if present).
    #[inline]
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        let resolved = self.resolve_name(name);
        match &self.backend {
            ShardBackend::Local(ckpt) => ckpt.get(resolved),
            ShardBackend::Remote { tensors, .. } => tensors.get(resolved),
        }
    }

    /// Returns `true` if tensor `name` (or its canonical alias) exists in any shard.
    #[inline]
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Reads the raw bytes of `entry`: zero-copy borrowed slice for local mmap checkpoints, or
    /// streamed via HTTP/1.1 Keep-Alive `Range` for remote checkpoints.
    #[must_use]
    pub fn bytes(&self, entry: &TensorEntry) -> Cow<'_, [u8]> {
        match &self.backend {
            ShardBackend::Local(ckpt) => Cow::Borrowed(ckpt.bytes(entry)),
            ShardBackend::Remote { client, shards, .. } => {
                let (shard_name, base_off) = &shards[entry.file_index()];
                let range = entry.byte_range();
                let mut buf = vec![0u8; range.len()];
                let abs_off = base_off.saturating_add(range.start as u64);
                client
                    .get_range_into(shard_name, abs_off, &mut buf)
                    .unwrap_or_else(|e| {
                        panic!("HTTP Range fetch failed for {shard_name}@{abs_off}: {e:#}")
                    });
                Cow::Owned(buf)
            }
        }
    }

    /// Iterates over all indexed tensor `(name, entry)` pairs in sorted order.
    pub fn tensors(&self) -> Box<dyn Iterator<Item = (&str, &TensorEntry)> + '_> {
        match &self.backend {
            ShardBackend::Local(ckpt) => Box::new(ckpt.tensors()),
            ShardBackend::Remote { tensors, .. } => {
                Box::new(tensors.iter().map(|(k, v)| (k.as_str(), v)))
            }
        }
    }

    /// Detects the leading text-model prefix (`"model.language_model."`,
    /// `"language_model.model."`, `"model."`, `"backbone."`, or `""`) from the indexed tensor names.
    #[must_use]
    pub fn detect_weight_prefix(&self) -> &'static str {
        if self.contains("model.language_model.embed_tokens.weight")
            || self.contains("model.language_model.layers.0.input_layernorm.weight")
        {
            "model.language_model."
        } else if self.contains("language_model.model.embed_tokens.weight")
            || self.contains("language_model.model.layers.0.input_layernorm.weight")
        {
            "language_model.model."
        } else if self.contains("model.embed_tokens.weight")
            || self.contains("model.layers.0.input_layernorm.weight")
        {
            "model."
        } else if self.contains("backbone.embeddings.weight")
            || self.contains("backbone.layers.0.norm.weight")
        {
            "backbone."
        } else {
            ""
        }
    }

    /// Detects the stored [`LinearQuantFormat`] for projection `base_name` (without `.weight`)
    /// by inspecting the tensor dtype and accompanying scale suffixes.
    #[must_use]
    pub fn detect_quant_format(&self, base_name: &str) -> Option<LinearQuantFormat> {
        // compressed-tensors symmetric packed INT4 group-128 (`weight_packed` + `weight_scale`).
        if let Some(p_entry) = self.get(&format!("{base_name}.weight_packed"))
            && matches!(p_entry.dtype, Dtype::U32 | Dtype::I32)
            && self.contains(&format!("{base_name}.weight_scale"))
        {
            return Some(LinearQuantFormat::Int4G128);
        }

        let w_name = format!("{base_name}.weight");
        let entry = self.get(&w_name)?;

        // ModelOpt NVFP4: U8 packed nibbles + weight_scale + weight_scale_2.
        if entry.dtype == Dtype::U8
            && self.contains(&format!("{base_name}.weight_scale"))
            && self.contains(&format!("{base_name}.weight_scale_2"))
        {
            return Some(LinearQuantFormat::Nvfp4);
        }

        // FP8 / FP8-B128 / MXFP8: F8_E4M3 payload with scale suffix.
        if entry.dtype == Dtype::F8_E4M3 {
            let scale_entry = self
                .get(&format!("{base_name}.weight_scale_inv"))
                .or_else(|| self.get(&format!("{base_name}.weight_scale")))
                .or_else(|| self.get(&format!("{base_name}.qscale_weight")))
                .or_else(|| self.get(&format!("{base_name}.scale")));
            if let Some(sc) = scale_entry {
                if sc.dtype == Dtype::U8 {
                    return Some(LinearQuantFormat::Mxfp8);
                }
                if entry.shape.len() == 2
                    && sc.shape.len() == 2
                    && sc.shape[0] == entry.shape[0].div_ceil(128)
                    && sc.shape[1] == entry.shape[1].div_ceil(128)
                {
                    return Some(LinearQuantFormat::Fp8B128);
                }
                return Some(LinearQuantFormat::Fp8);
            }
            return Some(LinearQuantFormat::Fp8);
        }

        // INT8: I8 payload with scale suffix.
        if entry.dtype == Dtype::I8
            && (self.contains(&format!("{base_name}.weight_scale"))
                || self.contains(&format!("{base_name}.scale")))
        {
            return Some(LinearQuantFormat::Int8);
        }

        // Dense floating point (BF16, F16, or F32 converted to BF16 on load).
        if matches!(entry.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
            return Some(LinearQuantFormat::Bf16);
        }

        None
    }
}

/// Ergonomic loader pairing a [`ShardIndex`] with a backend [`DeviceAllocator`].
pub struct WeightLoader<'a, A: DeviceAllocator> {
    index: &'a ShardIndex,
    alloc: &'a A,
}

impl<'a, A: DeviceAllocator> WeightLoader<'a, A> {
    /// Creates a new [`WeightLoader`] over `index` and `alloc`.
    #[must_use]
    pub const fn new(index: &'a ShardIndex, alloc: &'a A) -> Self {
        Self { index, alloc }
    }

    /// Borrows the shard index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> &'a ShardIndex {
        self.index
    }

    /// Borrows the device allocator.
    #[inline]
    #[must_use]
    pub const fn alloc(&self) -> &'a A {
        self.alloc
    }

    /// Loads a 1D `BF16` vector of `expected_len` elements onto the device (converting `F16`/`F32`
    /// to `BF16` transparently if needed).
    pub fn load_bf16_vec(&self, name: &str, expected_len: usize) -> Result<A::Buf> {
        load_bf16_vec(self.index, self.alloc, name, expected_len)
    }

    /// Loads a `BF16` tensor with exact `expected_shape` onto the device.
    pub fn load_bf16_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<A::Buf> {
        load_bf16_tensor(self.index, self.alloc, name, expected_shape)
    }

    /// Loads a ModelOpt `NVFP4` linear projection `[out_dim, in_dim]`.
    pub fn load_nvfp4_linear(
        &self,
        base_name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Nvfp4Linear<A::Buf>> {
        load_nvfp4_linear(self.index, self.alloc, base_name, out_dim, in_dim)
    }

    /// Loads a linear projection `[out_dim, in_dim]`, auto-detecting `NVFP4`, `MXFP8`, `FP8`,
    /// `INT8`, or `BF16` from safetensors metadata.
    pub fn load_weight_matrix(
        &self,
        base_name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<LinearWeight<A::Buf>> {
        load_weight_matrix(self.index, self.alloc, base_name, out_dim, in_dim)
    }

    /// Loads a linear projection `[out_dim, in_dim]` sharded along `axis` for tensor-parallel
    /// rank `tp`, auto-detecting `NVFP4`, `MXFP8`, `FP8`, `INT8`, or `BF16`.
    pub fn load_weight_matrix_sharded(
        &self,
        base_name: &str,
        out_dim: usize,
        in_dim: usize,
        tp: TpShard,
        axis: ShardAxis,
    ) -> Result<LinearWeight<A::Buf>> {
        load_weight_matrix_sharded(self.index, self.alloc, base_name, out_dim, in_dim, tp, axis)
    }

    /// Loads one generic dense decoder layer driven by `spec` and `scheme`.
    pub fn load_target_layer_weights(
        &self,
        spec: &DecoderArchSpec,
        scheme: &WeightNameScheme,
        layer_idx: usize,
    ) -> Result<GenericLayerWeights<A::Buf>> {
        load_target_layer_weights(self.index, self.alloc, spec, scheme, layer_idx)
    }

    /// Loads one generic decoder layer sharded for tensor-parallel rank `tp`.
    ///
    /// `full_spec` must be the **unsharded** [`DecoderArchSpec`] so checkpoint tensor dimensions
    /// match before row/column slicing.
    pub fn load_target_layer_weights_sharded(
        &self,
        full_spec: &DecoderArchSpec,
        scheme: &WeightNameScheme,
        layer_idx: usize,
        tp: TpShard,
    ) -> Result<GenericLayerWeights<A::Buf>> {
        load_target_layer_weights_sharded(self.index, self.alloc, full_spec, scheme, layer_idx, tp)
    }
}

/// Converts a raw tensor entry (`BF16`, `F16`, or `F32`) into packed little-endian `BF16` bytes,
/// optionally adding `add_offset` (e.g. `1.0` when folding `(1 + w)` RMSNorm into a standard kernel).
pub fn read_tensor_as_bf16_bytes(
    index: &ShardIndex,
    name: &str,
    expected_shape: &[usize],
    add_offset: f32,
) -> Result<Vec<u8>> {
    let entry = index
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.shape == expected_shape,
        "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
        entry.shape
    );
    let raw = index.bytes(entry);
    match entry.dtype {
        Dtype::BF16 => {
            if add_offset == 0.0 {
                Ok(raw.to_vec())
            } else {
                let mut out = Vec::with_capacity(raw.len());
                for chunk in raw.as_chunks::<2>().0 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(*chunk)) + add_offset;
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                Ok(out)
            }
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(*chunk).to_f32() + add_offset;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*chunk) + add_offset;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("unsupported floating dtype {other:?} for BF16 tensor `{name}`"),
    }
}

/// Loads a 1D `BF16` vector of `expected_len` elements from `index` onto `alloc`
/// (converting `F16`/`F32` transparently when necessary).
pub fn load_bf16_vec<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    name: &str,
    expected_len: usize,
) -> Result<A::Buf> {
    let entry = index
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.shape == [expected_len],
        "shape mismatch for `{name}`: got {:?}, expected [{expected_len}]",
        entry.shape
    );
    if entry.dtype == Dtype::BF16 {
        return alloc.upload_bytes(&index.bytes(entry));
    }
    let converted = read_tensor_as_bf16_bytes(index, name, &[expected_len], 0.0)?;
    alloc.upload_bytes(&converted)
}

/// Loads a strict `BF16` tensor with `expected_shape` from `index` onto `alloc` with zero host copy.
pub fn load_bf16_tensor<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    name: &str,
    expected_shape: &[usize],
) -> Result<A::Buf> {
    let entry = index
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    if entry.dtype == Dtype::BF16 {
        ensure!(
            entry.shape == expected_shape,
            "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
            entry.shape
        );
        return alloc.upload_bytes(&index.bytes(entry));
    }
    let converted = read_tensor_as_bf16_bytes(index, name, expected_shape, 0.0)?;
    alloc.upload_bytes(&converted)
}

/// Loads a ModelOpt `W4A16_NVFP4` linear projection `[out_dim, in_dim]` onto `alloc`.
pub fn load_nvfp4_linear<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base_name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Linear<A::Buf>> {
    let raw_base = index.resolve_base(base_name);
    let raw = parse_nvfp4_slices(index.checkpoint(), &raw_base, out_dim, in_dim)?;
    Ok(Nvfp4Linear {
        w_u8: alloc.upload_bytes(raw.weight)?,
        sc_u8: alloc.upload_bytes(raw.scale)?,
        gs2: raw.gs2,
        out_dim,
        in_dim,
    })
}

/// Loads a `DFlash-2` linear projection (either `NVFP4` or `BF16`) onto `alloc`.
pub fn load_dflash_linear<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base_name: &str,
    out_dim: usize,
    in_dim: usize,
    is_nvfp4: bool,
) -> Result<DflashLinear<A::Buf>> {
    if is_nvfp4 {
        Ok(DflashLinear::Nvfp4(load_nvfp4_linear(
            index, alloc, base_name, out_dim, in_dim,
        )?))
    } else {
        let w = load_bf16_tensor(
            index,
            alloc,
            &format!("{base_name}.weight"),
            &[out_dim, in_dim],
        )?;
        Ok(DflashLinear::Bf16 { w, out_dim, in_dim })
    }
}

/// Loads a linear projection `[out_dim, in_dim]` onto `alloc`, auto-detecting `NVFP4`,
/// `MXFP8`, `FP8`, `INT8`, or `BF16` from safetensors metadata.
pub fn load_weight_matrix<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base_name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearWeight<A::Buf>> {
    let fmt = index
        .detect_quant_format(base_name)
        .with_context(|| format!("could not detect tensor format for `{base_name}.weight`"))?;
    let w_name = format!("{base_name}.weight");
    match fmt {
        LinearQuantFormat::Nvfp4 => Ok(LinearWeight::Nvfp4(load_nvfp4_linear(
            index, alloc, base_name, out_dim, in_dim,
        )?)),
        LinearQuantFormat::Mxfp8 => {
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "MXFP8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name = find_existing_scale(
                index,
                base_name,
                &["weight_scale_inv", "weight_scale", "scale"],
            )?;
            let s_entry = index.get(&s_name).expect("scale found");
            Ok(LinearWeight::Mxfp8 {
                q: alloc.upload_bytes(&index.bytes(w_entry))?,
                s: alloc.upload_bytes(&index.bytes(s_entry))?,
                out_dim,
                in_dim,
            })
        }
        LinearQuantFormat::Fp8 => {
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "FP8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name = find_existing_scale(
                index,
                base_name,
                &["weight_scale_inv", "weight_scale", "qscale_weight", "scale"],
            )?;
            let s_entry = index.get(&s_name).expect("scale found");
            Ok(LinearWeight::Fp8 {
                q: alloc.upload_bytes(&index.bytes(w_entry))?,
                s: alloc.upload_bytes(&index.bytes(s_entry))?,
                out_dim,
                in_dim,
            })
        }
        LinearQuantFormat::Fp8B128 => crate::weight_loader_hy41::load_fp8_b128_linear(
            index, alloc, base_name, out_dim, in_dim,
        ),
        LinearQuantFormat::Int4G128 => crate::weight_loader_hy41::load_int4_g128_linear(
            index, alloc, base_name, out_dim, in_dim,
        ),
        LinearQuantFormat::Int8 => {
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "INT8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name = find_existing_scale(index, base_name, &["weight_scale", "scale"])?;
            let s_entry = index.get(&s_name).expect("scale found");
            Ok(LinearWeight::Int8 {
                q: alloc.upload_bytes(&index.bytes(w_entry))?,
                s: alloc.upload_bytes(&index.bytes(s_entry))?,
                out_dim,
                in_dim,
            })
        }
        LinearQuantFormat::Bf16 => {
            let w = load_bf16_tensor(index, alloc, &w_name, &[out_dim, in_dim])?;
            Ok(LinearWeight::Bf16 { w, out_dim, in_dim })
        }
    }
}

fn find_existing_scale(index: &ShardIndex, base_name: &str, suffixes: &[&str]) -> Result<String> {
    for suffix in suffixes {
        let cand = format!("{base_name}.{suffix}");
        if index.contains(&cand) {
            return Ok(cand);
        }
    }
    bail!("missing scale tensor for quantized weight `{base_name}.weight` (tried {suffixes:?})")
}

fn dtype_byte_size(dtype: Dtype, tensor_name: &str) -> Result<usize> {
    let bits = dtype.bitsize();
    ensure!(
        bits > 0 && bits.is_multiple_of(8),
        "tensor `{tensor_name}` dtype {dtype:?} is not byte-aligned ({bits} bits)"
    );
    Ok(bits / 8)
}

/// Extracts sub-matrix `[r0..r1, col_byte_start..col_byte_end]` from a row-major byte buffer of
/// shape `[rows, row_bytes]`, borrowing zero-copy when taking full rows.
fn slice_2d_bytes(
    raw: &[u8],
    row_bytes: usize,
    r0: usize,
    r1: usize,
    col_byte_start: usize,
    col_byte_end: usize,
) -> Cow<'_, [u8]> {
    if col_byte_start == 0 && col_byte_end == row_bytes {
        Cow::Borrowed(&raw[r0 * row_bytes..r1 * row_bytes])
    } else {
        let sub_row = col_byte_end - col_byte_start;
        let mut out = Vec::with_capacity((r1 - r0) * sub_row);
        for r in r0..r1 {
            let base = r * row_bytes;
            out.extend_from_slice(&raw[base + col_byte_start..base + col_byte_end]);
        }
        Cow::Owned(out)
    }
}

/// Reads a `[r0..r1, c0..c1]` sub-matrix of a floating-point 2D tensor (`BF16`, `F16`, or `F32`)
/// into packed little-endian `BF16` bytes.
fn read_bf16_2d_slice<'a>(
    index: &'a ShardIndex,
    name: &str,
    full_shape: (usize, usize),
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> Result<Cow<'a, [u8]>> {
    let (out_dim, in_dim) = full_shape;
    let (r0, r1) = (rows.start, rows.end);
    let (c0, c1) = (cols.start, cols.end);
    let entry = index
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.shape == [out_dim, in_dim],
        "shape mismatch for `{name}`: got {:?}, expected [{out_dim}, {in_dim}]",
        entry.shape
    );
    let raw = index.bytes(entry);
    match entry.dtype {
        Dtype::BF16 => Ok(Cow::Owned(
            slice_2d_bytes(&raw, in_dim * 2, r0, r1, c0 * 2, c1 * 2).into_owned(),
        )),
        Dtype::F16 => {
            let mut out = Vec::with_capacity((r1 - r0) * (c1 - c0) * 2);
            let row_bytes = in_dim * 2;
            for r in r0..r1 {
                let row = &raw[r * row_bytes + c0 * 2..r * row_bytes + c1 * 2];
                for chunk in row.as_chunks::<2>().0 {
                    let v = f16::from_le_bytes(*chunk).to_f32();
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            Ok(Cow::Owned(out))
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity((r1 - r0) * (c1 - c0) * 2);
            let row_bytes = in_dim * 4;
            for r in r0..r1 {
                let row = &raw[r * row_bytes + c0 * 4..r * row_bytes + c1 * 4];
                for chunk in row.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*chunk);
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            Ok(Cow::Owned(out))
        }
        other => bail!("unsupported floating dtype {other:?} for BF16 tensor `{name}`"),
    }
}

/// Computes `(r0, r1, c0, c1)` bounds for sharding a `[out_dim, in_dim]` matrix along `axis`.
fn resolve_shard_bounds(
    out_dim: usize,
    in_dim: usize,
    tp: TpShard,
    axis: ShardAxis,
) -> Result<(usize, usize, usize, usize)> {
    match axis {
        ShardAxis::Replicated => Ok((0, out_dim, 0, in_dim)),
        ShardAxis::Row => {
            let (r0, r1) = tp.shard_range(out_dim)?;
            Ok((r0, r1, 0, in_dim))
        }
        ShardAxis::Col => {
            let (c0, c1) = tp.shard_range(in_dim)?;
            Ok((0, out_dim, c0, c1))
        }
    }
}

/// Loads a linear projection `[out_dim, in_dim]` onto `alloc`, sharded along `axis` for
/// tensor-parallel rank `tp`.
///
/// `out_dim` and `in_dim` are the **full (unsharded)** checkpoint dimensions. When
/// `!tp.is_sharded()` or `axis == ShardAxis::Replicated`, fast-paths directly to
/// [`load_weight_matrix`].
///
/// Supports row and column sharding across `BF16` (including `F16`/`F32` promotion), `NVFP4`
/// (requiring 16-element alignment on column shards), `FP8` (block-128×128 requiring 128-element
/// alignment, per-row, or per-tensor scales), `MXFP8` (requiring 32-element alignment on column
/// shards), and `INT8` (per-row or per-tensor scales).
#[expect(
    clippy::too_many_lines,
    reason = "handles sharded slicing and alignment validation for BF16, NVFP4, FP8, MXFP8, and INT8"
)]
pub fn load_weight_matrix_sharded<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    out_dim: usize,
    in_dim: usize,
    tp: TpShard,
    axis: ShardAxis,
) -> Result<LinearWeight<A::Buf>> {
    tp.validate()?;
    if !tp.is_sharded() || axis == ShardAxis::Replicated {
        return load_weight_matrix(index, alloc, base, out_dim, in_dim);
    }

    let (r0, r1, c0, c1) = resolve_shard_bounds(out_dim, in_dim, tp, axis)?;
    let local_out = r1 - r0;
    let local_in = c1 - c0;

    let fmt = index
        .detect_quant_format(base)
        .with_context(|| format!("could not detect tensor format for `{base}.weight`"))?;
    let w_name = format!("{base}.weight");

    match fmt {
        LinearQuantFormat::Bf16 => {
            let bytes = read_bf16_2d_slice(index, &w_name, (out_dim, in_dim), r0..r1, c0..c1)?;
            Ok(LinearWeight::Bf16 {
                w: alloc.upload_bytes(&bytes)?,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
        LinearQuantFormat::Nvfp4 => {
            if axis == ShardAxis::Col {
                ensure!(
                    c0.is_multiple_of(16) && local_in.is_multiple_of(16),
                    "NVFP4 Col shard `{base}` requires 16-element alignment (got c0={c0}, local_in={local_in})"
                );
            }
            let raw_base = index.resolve_base(base);
            let raw = parse_nvfp4_slices(index.checkpoint(), &raw_base, out_dim, in_dim)?;
            let w_bytes = slice_2d_bytes(raw.weight, in_dim / 2, r0, r1, c0 / 2, c1 / 2);
            let s_bytes = slice_2d_bytes(raw.scale, in_dim / 16, r0, r1, c0 / 16, c1 / 16);
            Ok(LinearWeight::Nvfp4(Nvfp4Linear {
                w_u8: alloc.upload_bytes(&w_bytes)?,
                sc_u8: alloc.upload_bytes(&s_bytes)?,
                gs2: raw.gs2,
                out_dim: local_out,
                in_dim: local_in,
            }))
        }
        LinearQuantFormat::Fp8 | LinearQuantFormat::Fp8B128 => {
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "FP8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name = find_existing_scale(
                index,
                base,
                &["weight_scale_inv", "weight_scale", "qscale_weight", "scale"],
            )?;
            let s_entry = index.get(&s_name).expect("scale found");
            let s_elem = if fmt == LinearQuantFormat::Fp8B128 {
                4
            } else {
                dtype_byte_size(s_entry.dtype, &s_name)?
            };
            let sb_out = out_dim.div_ceil(128);
            let sb_in = in_dim.div_ceil(128);
            let s_raw_cow: Cow<'_, [u8]> = if fmt == LinearQuantFormat::Fp8B128 {
                Cow::Owned(read_tensor_as_f32_bytes(
                    index,
                    &s_name,
                    &[&[sb_out, sb_in]],
                    |v| v,
                )?)
            } else {
                index.bytes(s_entry)
            };
            let s_raw: &[u8] = &s_raw_cow;

            let s_bytes: Cow<'_, [u8]> = if s_entry.shape.is_empty()
                || s_entry.shape == [1]
                || s_entry.shape == [1, 1]
            {
                Cow::Borrowed(s_raw)
            } else if s_entry.shape == [out_dim] || s_entry.shape == [out_dim, 1] {
                match axis {
                    ShardAxis::Row => Cow::Borrowed(&s_raw[r0 * s_elem..r1 * s_elem]),
                    ShardAxis::Col => Cow::Borrowed(s_raw),
                    ShardAxis::Replicated => unreachable!(),
                }
            } else if s_entry.shape == [sb_out, sb_in] {
                match axis {
                    ShardAxis::Row => {
                        ensure!(
                            r0.is_multiple_of(128) && local_out.is_multiple_of(128),
                            "FP8 block-128 Row shard `{base}` requires 128-row alignment (got r0={r0}, local_out={local_out})"
                        );
                        slice_2d_bytes(s_raw, sb_in * s_elem, r0 / 128, r1 / 128, 0, sb_in * s_elem)
                    }
                    ShardAxis::Col => {
                        ensure!(
                            c0.is_multiple_of(128) && local_in.is_multiple_of(128),
                            "FP8 block-128 Col shard `{base}` requires 128-col alignment (got c0={c0}, local_in={local_in})"
                        );
                        slice_2d_bytes(
                            s_raw,
                            sb_in * s_elem,
                            0,
                            sb_out,
                            (c0 / 128) * s_elem,
                            (c1 / 128) * s_elem,
                        )
                    }
                    ShardAxis::Replicated => unreachable!(),
                }
            } else {
                bail!(
                    "unsupported FP8 scale shape {:?} for sharded `{s_name}` (expected [{sb_out}, {sb_in}], [{out_dim}], or scalar)",
                    s_entry.shape
                );
            };

            let w_raw = index.bytes(w_entry);
            let w_bytes = slice_2d_bytes(&w_raw, in_dim, r0, r1, c0, c1);
            let q = alloc.upload_bytes(&w_bytes)?;
            let s = alloc.upload_bytes(&s_bytes)?;
            if fmt == LinearQuantFormat::Fp8B128 {
                Ok(LinearWeight::Fp8B128 {
                    q,
                    s,
                    out_dim: local_out,
                    in_dim: local_in,
                })
            } else {
                Ok(LinearWeight::Fp8 {
                    q,
                    s,
                    out_dim: local_out,
                    in_dim: local_in,
                })
            }
        }
        LinearQuantFormat::Mxfp8 => {
            ensure!(
                in_dim.is_multiple_of(32),
                "MXFP8 `{base}` in_dim ({in_dim}) must be a multiple of 32"
            );
            if axis == ShardAxis::Col {
                ensure!(
                    c0.is_multiple_of(32) && local_in.is_multiple_of(32),
                    "MXFP8 Col shard `{base}` requires 32-element alignment (got c0={c0}, local_in={local_in})"
                );
            }
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "MXFP8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name =
                find_existing_scale(index, base, &["weight_scale_inv", "weight_scale", "scale"])?;
            let s_entry = index.get(&s_name).expect("scale found");
            ensure!(
                s_entry.shape == [out_dim, in_dim / 32],
                "MXFP8 scale `{s_name}` shape {:?} != [{out_dim}, {}]",
                s_entry.shape,
                in_dim / 32
            );
            let w_raw = index.bytes(w_entry);
            let s_raw = index.bytes(s_entry);
            let w_bytes = slice_2d_bytes(&w_raw, in_dim, r0, r1, c0, c1);
            let s_bytes = slice_2d_bytes(&s_raw, in_dim / 32, r0, r1, c0 / 32, c1 / 32);
            Ok(LinearWeight::Mxfp8 {
                q: alloc.upload_bytes(&w_bytes)?,
                s: alloc.upload_bytes(&s_bytes)?,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
        LinearQuantFormat::Int4G128 => {
            bail!("TP sharding is not yet supported for INT4-G128 weight `{base}`")
        }
        LinearQuantFormat::Int8 => {
            let w_entry = index
                .get(&w_name)
                .with_context(|| format!("missing `{w_name}`"))?;
            ensure!(
                w_entry.shape == [out_dim, in_dim],
                "INT8 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
                w_entry.shape
            );
            let s_name = find_existing_scale(index, base, &["weight_scale", "scale"])?;
            let s_entry = index.get(&s_name).expect("scale found");
            let s_elem = dtype_byte_size(s_entry.dtype, &s_name)?;
            let s_raw_cow = index.bytes(s_entry);
            let s_raw: &[u8] = &s_raw_cow;
            let s_bytes: Cow<'_, [u8]> = if s_entry.shape == [out_dim]
                || s_entry.shape == [out_dim, 1]
            {
                match axis {
                    ShardAxis::Row => Cow::Borrowed(&s_raw[r0 * s_elem..r1 * s_elem]),
                    ShardAxis::Col => Cow::Borrowed(s_raw),
                    ShardAxis::Replicated => unreachable!(),
                }
            } else if s_entry.shape.is_empty() || s_entry.shape == [1] || s_entry.shape == [1, 1] {
                Cow::Borrowed(s_raw)
            } else {
                bail!(
                    "unsupported INT8 scale shape {:?} for sharded `{s_name}` (expected [{out_dim}] or scalar)",
                    s_entry.shape
                );
            };
            let w_raw_int8 = index.bytes(w_entry);
            let w_bytes = slice_2d_bytes(&w_raw_int8, in_dim, r0, r1, c0, c1);
            Ok(LinearWeight::Int8 {
                q: alloc.upload_bytes(&w_bytes)?,
                s: alloc.upload_bytes(&s_bytes)?,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
    }
}

/// Reads a floating-point tensor (`F32`, `BF16`, or `F16`) into packed little-endian `F32` bytes,
/// validating its element count against `expected_elems` (and accepting any shape in
/// `accepted_shapes`) and applying `transform` to each scalar element.
pub fn read_tensor_as_f32_bytes(
    index: &ShardIndex,
    name: &str,
    accepted_shapes: &[&[usize]],
    mut transform: impl FnMut(f32) -> f32,
) -> Result<Vec<u8>> {
    let entry = index
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        accepted_shapes.iter().any(|s| entry.shape == *s),
        "shape mismatch for `{name}`: got {:?}, expected one of {accepted_shapes:?}",
        entry.shape
    );
    let raw = index.bytes(entry);
    match entry.dtype {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.as_chunks::<4>().0 {
                let v = transform(f32::from_le_bytes(*chunk));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for chunk in raw.as_chunks::<2>().0 {
                let v = transform(bf16_bits_to_f32(u16::from_le_bytes(*chunk)));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for chunk in raw.as_chunks::<2>().0 {
                let v = transform(f16::from_le_bytes(*chunk).to_f32());
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("unsupported floating dtype {other:?} for F32 tensor `{name}`"),
    }
}

/// Stacks `num_experts` individual per-expert linear projections (`{expert_prefix}.{proj_suffix}`)
/// into one contiguous [`StackedExpertWeights`] slab (`[num_experts, out_dim, in_dim]`) on `alloc`.
#[expect(
    clippy::too_many_arguments,
    reason = "stacks per-expert safetensors tensors into one contiguous slab buffer"
)]
pub fn load_stacked_expert_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    scheme: &WeightNameScheme,
    layer_idx: usize,
    num_experts: usize,
    proj_suffix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<StackedExpertWeights<A::Buf>> {
    load_stacked_expert_weights_sharded(
        index,
        alloc,
        scheme,
        layer_idx,
        num_experts,
        proj_suffix,
        out_dim,
        in_dim,
        TpShard::NONE,
        ShardAxis::Replicated,
    )
}

/// Stacks `num_experts` individual per-expert linear projections into one contiguous
/// [`StackedExpertWeights`] slab sharded along `axis` for tensor-parallel rank `tp`.
///
/// `out_dim` and `in_dim` are the **full (unsharded)** per-expert checkpoint dimensions.
#[expect(
    clippy::too_many_arguments,
    reason = "stacks and shards per-expert safetensors tensors into one contiguous slab buffer"
)]
pub fn load_stacked_expert_weights_sharded<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    scheme: &WeightNameScheme,
    layer_idx: usize,
    num_experts: usize,
    proj_suffix: &str,
    out_dim: usize,
    in_dim: usize,
    tp: TpShard,
    axis: ShardAxis,
) -> Result<StackedExpertWeights<A::Buf>> {
    tp.validate()?;
    ensure!(num_experts > 0, "num_experts must be positive");
    let effective_axis = if tp.is_sharded() {
        axis
    } else {
        ShardAxis::Replicated
    };
    let (r0, r1, c0, c1) = resolve_shard_bounds(out_dim, in_dim, tp, effective_axis)?;
    let local_out = r1 - r0;
    let local_in = c1 - c0;

    let first_prefix = scheme
        .expert_prefix(layer_idx, 0)
        .context("MoE layer requires WeightNameScheme.experts")?;
    let first_base = format!("{first_prefix}.{proj_suffix}");
    let fmt = index
        .detect_quant_format(&first_base)
        .with_context(|| format!("could not detect format for `{first_base}.weight`"))?;

    match fmt {
        LinearQuantFormat::Bf16 => {
            let expert_bytes = local_out * local_in * 2;
            let mut slab = Vec::with_capacity(num_experts * expert_bytes);
            for e in 0..num_experts {
                let ep = scheme
                    .expert_prefix(layer_idx, e)
                    .context("MoE expert prefix")?;
                let w_name = format!("{ep}.{proj_suffix}.weight");
                let bytes = read_bf16_2d_slice(index, &w_name, (out_dim, in_dim), r0..r1, c0..c1)?;
                slab.extend_from_slice(&bytes);
            }
            Ok(StackedExpertWeights::Bf16 {
                w: alloc.upload_bytes(&slab)?,
                num_experts,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
        LinearQuantFormat::Nvfp4 => {
            if effective_axis == ShardAxis::Col {
                ensure!(
                    c0.is_multiple_of(16) && local_in.is_multiple_of(16),
                    "NVFP4 stacked expert Col shard `{first_base}` requires 16-element alignment (got c0={c0}, local_in={local_in})"
                );
            }
            let q_bytes = local_out * (local_in / 2);
            let s_bytes = local_out * (local_in / 16);
            let mut w_slab = Vec::with_capacity(num_experts * q_bytes);
            let mut s_slab = Vec::with_capacity(num_experts * s_bytes);
            let mut shared_gs2: Option<f32> = None;
            for e in 0..num_experts {
                let ep = scheme
                    .expert_prefix(layer_idx, e)
                    .context("MoE expert prefix")?;
                let base = format!("{ep}.{proj_suffix}");
                let raw_base = index.resolve_base(&base);
                let raw = parse_nvfp4_slices(index.checkpoint(), &raw_base, out_dim, in_dim)?;
                if let Some(prev) = shared_gs2 {
                    ensure!(
                        (raw.gs2 - prev).abs() <= 1e-6 * prev.abs().max(1.0),
                        "NVFP4 stacked experts require matching weight_scale_2 across experts \
                         (expert 0 gs2={prev}, expert {e} gs2={})",
                        raw.gs2
                    );
                } else {
                    shared_gs2 = Some(raw.gs2);
                }
                let wb = slice_2d_bytes(raw.weight, in_dim / 2, r0, r1, c0 / 2, c1 / 2);
                let sb = slice_2d_bytes(raw.scale, in_dim / 16, r0, r1, c0 / 16, c1 / 16);
                w_slab.extend_from_slice(&wb);
                s_slab.extend_from_slice(&sb);
            }
            Ok(StackedExpertWeights::Nvfp4 {
                w_u8: alloc.upload_bytes(&w_slab)?,
                sc_u8: alloc.upload_bytes(&s_slab)?,
                gs2: shared_gs2.unwrap_or(1.0),
                num_experts,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
        other => bail!(
            "load_stacked_expert_weights_sharded supports BF16 and NVFP4 experts, got {other:?} for `{first_base}`"
        ),
    }
}

/// Loads one generic decoder layer's weights onto `alloc`, driven declaratively by `spec` and
/// `scheme` (supporting `None` / `GqaAttn` / `Mamba2` mixers paired with `None` / `DenseSwiGlu` /
/// `DenseRelu2` / `Moe` FFNs across Llama, Qwen 2/3, Gemma 2/3, Mistral, Muse Glimmer, and
/// Nemotron-H).
pub fn load_target_layer_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    layer_idx: usize,
) -> Result<GenericLayerWeights<A::Buf>> {
    load_target_layer_weights_sharded(index, alloc, spec, scheme, layer_idx, TpShard::NONE)
}

/// Loads one generic decoder layer's weights onto `alloc`, sharded for tensor-parallel rank `tp`.
///
/// **Important**: `full_spec` MUST be the **unsharded** [`DecoderArchSpec`] (before calling
/// [`DecoderArchSpec::shard_for_tp`]) so that `out_dim` / `in_dim` match the checkpoint tensor
/// shapes prior to row/column slicing.
///
/// Sharding layout per projection when `tp.is_sharded()`:
/// - `q_proj`, `attn_gate_proj`: [`ShardAxis::Row`]
/// - `k_proj`, `v_proj`: [`ShardAxis::Row`] when `n_kv >= tp.world_size`, else
///   [`ShardAxis::Replicated`]
/// - `o_proj`: [`ShardAxis::Col`]
/// - `gate_proj`, `up_proj`, stacked MoE `expert_up_slab`, `shared_up`: [`ShardAxis::Row`]
/// - `down_proj`, stacked MoE `expert_down_slab`, `shared_down`: [`ShardAxis::Col`]
/// - All norms, `router_w`, `router_bias`: [`ShardAxis::Replicated`]
pub fn load_target_layer_weights_sharded<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    full_spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    layer_idx: usize,
    tp: TpShard,
) -> Result<GenericLayerWeights<A::Buf>> {
    load_target_layer_weights_sharded_quantized(
        index,
        alloc,
        full_spec,
        scheme,
        layer_idx,
        tp,
        DenseWeightQuant::Native,
        None,
    )
}

/// Loads one generic decoder layer's weights onto `alloc`, sharded for tensor-parallel rank `tp`,
/// applying optional load-time dynamic dense quantization (`dense_quant`) and accumulating
/// quantization statistics into `stats`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "loads all generic norms, GqaAttn/Mla/Mamba2/Gdp/Dsa mixers, and Dense/MoE FFN weights with TP sharding and dynamic dense quantization"
)]
pub fn load_target_layer_weights_sharded_quantized<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    full_spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    layer_idx: usize,
    tp: TpShard,
    dense_quant: DenseWeightQuant,
    mut stats: Option<&mut DenseQuantStats>,
) -> Result<GenericLayerWeights<A::Buf>> {
    let trunk_target = dense_quant.resolve_target(DenseProjRole::Trunk);
    let sensitive_target = dense_quant.resolve_target(DenseProjRole::Sensitive);
    tp.validate()?;
    let layer = full_spec.layers.get(layer_idx).with_context(|| {
        format!(
            "layer index {layer_idx} out of bounds ({})",
            full_spec.layers.len()
        )
    })?;
    let h = full_spec.hidden;

    let input_norm = if layer.pre_mixer_norm.is_some() {
        Some(load_bf16_vec(
            index,
            alloc,
            &scheme.input_norm_name(layer_idx),
            h,
        )?)
    } else {
        None
    };

    let has_separate_pre_ffn = scheme
        .pre_ffn_norm_name(layer_idx)
        .as_deref()
        .is_some_and(|n| index.contains(n));
    let post_attn_norm = if layer.post_mixer_norm.is_some()
        || (layer.pre_ffn_norm.is_some() && !has_separate_pre_ffn)
    {
        let primary = scheme.post_attn_norm_name(layer_idx);
        let attn_post_proj = format!(
            "{}layers.{layer_idx}.self_attn.post_proj_norm.weight",
            scheme.prefix
        );
        let name = if index.contains(&primary) || !index.contains(&attn_post_proj) {
            primary
        } else {
            attn_post_proj
        };
        Some(load_bf16_vec(index, alloc, &name, h)?)
    } else {
        None
    };
    let pre_ffn_norm = if layer.pre_ffn_norm.is_some() {
        match scheme.pre_ffn_norm_name(layer_idx) {
            Some(name) if index.contains(&name) => Some(load_bf16_vec(index, alloc, &name, h)?),
            _ => None,
        }
    } else {
        None
    };
    let post_ffn_norm = if layer.post_ffn_norm.is_some() {
        let moe_norm = format!(
            "{}layers.{layer_idx}.mlp.post_experts_norm.weight",
            scheme.prefix
        );
        let combine_norm = format!(
            "{}layers.{layer_idx}.mlp.combine_output_norm.weight",
            scheme.prefix
        );
        let fc2_norm = format!(
            "{}layers.{layer_idx}.mlp.post_fc2_norm.weight",
            scheme.prefix
        );
        match scheme.post_ffn_norm_name(layer_idx) {
            Some(name) if index.contains(&name) => Some(load_bf16_vec(index, alloc, &name, h)?),
            _ if index.contains(&moe_norm) => Some(load_bf16_vec(index, alloc, &moe_norm, h)?),
            _ if index.contains(&combine_norm) => {
                Some(load_bf16_vec(index, alloc, &combine_norm, h)?)
            }
            _ if index.contains(&fc2_norm) => Some(load_bf16_vec(index, alloc, &fc2_norm, h)?),
            _ => None,
        }
    } else {
        None
    };

    let mixer = match &layer.mixer {
        MixerSpec::None => GenericMixerWeights::None,
        MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            qk_norm: qk_norm_spec,
            output_gate,
            ..
        } => {
            let q_w = n_q * head_dim;
            let kv_w = n_kv * head_dim;
            let kv_axis = if *n_kv >= tp.world_size {
                ShardAxis::Row
            } else {
                ShardAxis::Replicated
            };
            let (q_norm, k_norm) = match *qk_norm_spec {
                QkNormSpec::RmsNorm { norm_kind, .. } => {
                    let offset = if norm_kind == NormKind::OnePlusW {
                        1.0_f32
                    } else {
                        0.0_f32
                    };
                    let qn_name = scheme
                        .q_norm_name(layer_idx)
                        .context("QkNormSpec::RmsNorm requires WeightNameScheme.q_norm")?;
                    let kn_name = scheme
                        .k_norm_name(layer_idx)
                        .context("QkNormSpec::RmsNorm requires WeightNameScheme.k_norm")?;
                    let qn_bytes =
                        read_tensor_as_bf16_bytes(index, &qn_name, &[*head_dim], offset)?;
                    let kn_bytes =
                        read_tensor_as_bf16_bytes(index, &kn_name, &[*head_dim], offset)?;
                    (
                        Some(alloc.upload_bytes(&qn_bytes)?),
                        Some(alloc.upload_bytes(&kn_bytes)?),
                    )
                }
                _ => (None, None),
            };
            let q_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.q_proj_name(layer_idx),
                q_w,
                h,
                tp,
                ShardAxis::Row,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let k_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.k_proj_name(layer_idx),
                kv_w,
                h,
                tp,
                kv_axis,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let v_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.v_proj_name(layer_idx),
                kv_w,
                h,
                tp,
                kv_axis,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let attn_gate_proj = if *output_gate {
                let g_name = scheme
                    .attn_gate_proj_name(layer_idx)
                    .context("output_gate=true requires WeightNameScheme.attn_gate_proj")?;
                Some(load_weight_matrix_sharded_with_target(
                    index,
                    alloc,
                    &g_name,
                    q_w,
                    h,
                    tp,
                    ShardAxis::Row,
                    trunk_target,
                    stats.as_deref_mut(),
                )?)
            } else {
                None
            };
            let o_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.o_proj_name(layer_idx),
                h,
                q_w,
                tp,
                ShardAxis::Col,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            GenericMixerWeights::GqaAttn(GenericAttnWeights {
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                attn_gate_proj,
                o_proj,
            })
        }
        MixerSpec::Mla {
            n_q,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            output_gate,
            learnable_sink,
            indexer,
            ..
        } => {
            ensure!(
                !tp.is_sharded(),
                "load_target_layer_weights_sharded: tensor parallelism (world_size={}) is not supported for MixerSpec::Mla at layer {layer_idx}",
                tp.world_size
            );
            let mla = crate::weight_loader_hy41::load_mla_layer_weights(
                index,
                alloc,
                scheme,
                layer_idx,
                h,
                *n_q,
                *q_lora_rank,
                *kv_lora_rank,
                *qk_nope_head_dim,
                *qk_rope_head_dim,
                *v_head_dim,
                *output_gate,
                *learnable_sink,
                *indexer,
                dense_quant,
                stats.as_deref_mut(),
            )?;
            GenericMixerWeights::Mla(mla)
        }
        MixerSpec::Mamba2 {
            num_heads,
            head_dim,
            ssm_state_size,
            n_groups,
            conv_kernel,
            use_conv_bias,
            ..
        } => {
            ensure!(
                !tp.is_sharded(),
                "load_target_layer_weights_sharded: tensor parallelism (world_size={}) is not supported for MixerSpec::Mamba2 at layer {layer_idx}",
                tp.world_size
            );
            let d_inner = num_heads * head_dim;
            let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
            let proj_dim = d_inner + conv_dim + num_heads;
            let in_proj_name = scheme
                .mamba_in_proj_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let out_proj_name = scheme
                .mamba_out_proj_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let conv_base = scheme
                .mamba_conv1d_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let dt_bias_name = scheme
                .mamba_dt_bias_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let a_log_name = scheme
                .mamba_a_log_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let d_name = scheme
                .mamba_d_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;
            let norm_name = scheme
                .mamba_norm_name(layer_idx)
                .context("Mamba2 requires WeightNameScheme.mamba_mixer")?;

            let in_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &in_proj_name,
                proj_dim,
                h,
                TpShard::NONE,
                ShardAxis::Replicated,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let out_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &out_proj_name,
                h,
                d_inner,
                TpShard::NONE,
                ShardAxis::Replicated,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let conv1d_w_bytes = read_tensor_as_f32_bytes(
                index,
                &format!("{conv_base}.weight"),
                &[&[conv_dim, 1, *conv_kernel], &[conv_dim, *conv_kernel]],
                |v| v,
            )?;
            let conv_b_name = format!("{conv_base}.bias");
            let has_conv_bias = *use_conv_bias && index.contains(&conv_b_name);
            let conv1d_b = if has_conv_bias {
                let bytes = read_tensor_as_f32_bytes(index, &conv_b_name, &[&[conv_dim]], |v| v)?;
                alloc.upload_bytes(&bytes)?
            } else {
                alloc.alloc_zeros(4)?
            };
            let dt_bias_bytes =
                read_tensor_as_f32_bytes(index, &dt_bias_name, &[&[*num_heads]], |v| v)?;
            let a_neg_bytes =
                read_tensor_as_f32_bytes(index, &a_log_name, &[&[*num_heads]], |v| -v.exp())?;
            let d_skip_bytes = read_tensor_as_f32_bytes(index, &d_name, &[&[*num_heads]], |v| v)?;
            let norm_w_bytes = read_tensor_as_f32_bytes(index, &norm_name, &[&[d_inner]], |v| v)?;

            GenericMixerWeights::Mamba2(GenericMamba2Weights {
                in_proj,
                out_proj,
                conv1d_w: alloc.upload_bytes(&conv1d_w_bytes)?,
                conv1d_b,
                has_conv_bias,
                dt_bias: alloc.upload_bytes(&dt_bias_bytes)?,
                a_neg: alloc.upload_bytes(&a_neg_bytes)?,
                d_skip: alloc.upload_bytes(&d_skip_bytes)?,
                norm_w: alloc.upload_bytes(&norm_w_bytes)?,
            })
        }
        MixerSpec::Gdp {
            n_qk_heads,
            n_v_heads,
            qk_head_dim,
            v_head_dim,
            conv_kernel_size,
            num_householder,
        } => {
            ensure!(
                !tp.is_sharded(),
                "load_target_layer_weights_sharded: tensor parallelism (world_size={}) is not supported for MixerSpec::Gdp at layer {layer_idx}",
                tp.world_size
            );
            let q_dim = n_qk_heads * qk_head_dim;
            let k_dim = n_qk_heads * num_householder * qk_head_dim;
            let v_dim = n_v_heads * num_householder * v_head_dim;
            let conv_dim = q_dim + k_dim + v_dim;
            let out_dim = n_v_heads * v_head_dim;
            let db_dim = n_v_heads * (1 + num_householder);
            let bp = scheme.hc_prefix.as_deref().map_or_else(
                || format!("blocks.{layer_idx}"),
                |t| {
                    t.replace("{prefix}", &scheme.prefix)
                        .replace("{layer}", &layer_idx.to_string())
                },
            );
            let wqkv_gate = load_concat_bf16_linear(
                index,
                alloc,
                &[
                    (&format!("{bp}.self_attn.wq.weight"), q_dim),
                    (&format!("{bp}.self_attn.wk.weight"), k_dim),
                    (&format!("{bp}.self_attn.wv.weight"), v_dim),
                    (&format!("{bp}.self_attn.wo_gate.weight"), out_dim),
                ],
                h,
            )?;
            let w_decay_beta = load_concat_bf16_linear(
                index,
                alloc,
                &[
                    (&format!("{bp}.self_attn.w_decay.weight"), *n_v_heads),
                    (
                        &format!("{bp}.self_attn.w_beta.weight"),
                        n_v_heads * num_householder,
                    ),
                ],
                h,
            )?;
            let mut conv_bytes = Vec::with_capacity(conv_dim * conv_kernel_size * 2);
            for (cname, cdim) in [
                (format!("{bp}.self_attn.q_conv1d.weight"), q_dim),
                (format!("{bp}.self_attn.k_conv1d.weight"), k_dim),
                (format!("{bp}.self_attn.v_conv1d.weight"), v_dim),
            ] {
                let entry = index
                    .get(&cname)
                    .with_context(|| format!("missing GDP conv1d tensor `{cname}`"))?;
                let raw = if entry.shape == [cdim, 1, *conv_kernel_size] {
                    read_tensor_as_bf16_bytes(index, &cname, &[cdim, 1, *conv_kernel_size], 0.0)?
                } else {
                    read_tensor_as_bf16_bytes(index, &cname, &[cdim, *conv_kernel_size], 0.0)?
                };
                conv_bytes.extend_from_slice(&raw);
            }
            let a_log_bytes = read_tensor_as_f32_bytes(
                index,
                &format!("{bp}.self_attn.A_log"),
                &[&[*n_v_heads]],
                |v| v,
            )?;
            let dt_bias_bytes = read_tensor_as_f32_bytes(
                index,
                &format!("{bp}.self_attn.dt_bias"),
                &[&[*n_v_heads]],
                |v| v,
            )?;
            let o_norm_w = load_bf16_vec(
                index,
                alloc,
                &format!("{bp}.self_attn.o_norm.weight"),
                out_dim,
            )?;
            let o_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &format!("{bp}.self_attn.o_proj"),
                h,
                out_dim,
                TpShard::NONE,
                ShardAxis::Replicated,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let _ = db_dim;
            GenericMixerWeights::Gdp(GenericGdpWeights {
                wqkv_gate,
                w_decay_beta,
                conv_w: alloc.upload_bytes(&conv_bytes)?,
                a_log: alloc.upload_bytes(&a_log_bytes)?,
                dt_bias: alloc.upload_bytes(&dt_bias_bytes)?,
                o_norm_w,
                o_proj,
            })
        }
        MixerSpec::SparseAttn {
            kind: SparseAttnKind::Dsa,
            n_q,
            n_kv,
            head_dim,
            indexer_heads,
            indexer_head_dim,
            has_indexer,
            ..
        } => {
            ensure!(
                !tp.is_sharded(),
                "load_target_layer_weights_sharded: tensor parallelism (world_size={}) is not supported for MixerSpec::SparseAttn(Dsa) at layer {layer_idx}",
                tp.world_size
            );
            let q_w = n_q * head_dim;
            let kv_w = n_kv * head_dim;
            let bp = scheme.hc_prefix.as_deref().map_or_else(
                || format!("blocks.{layer_idx}"),
                |t| {
                    t.replace("{prefix}", &scheme.prefix)
                        .replace("{layer}", &layer_idx.to_string())
                },
            );
            let wqkv = load_concat_bf16_linear(
                index,
                alloc,
                &[
                    (&format!("{bp}.self_attn.wq.weight"), q_w),
                    (&format!("{bp}.self_attn.wk.weight"), kv_w),
                    (&format!("{bp}.self_attn.wv.weight"), kv_w),
                ],
                h,
            )?;
            let o_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &format!("{bp}.self_attn.o_proj"),
                h,
                q_w,
                TpShard::NONE,
                ShardAxis::Replicated,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let indexer = if *has_indexer {
                let ip = format!("{bp}.self_attn.indexer");
                let q_input_norm_w =
                    load_bf16_vec(index, alloc, &format!("{ip}.q_input_norm.weight"), h)?;
                let q_input_norm_b =
                    load_bf16_vec(index, alloc, &format!("{ip}.q_input_norm.bias"), h)?;
                let wq_b = load_weight_matrix(
                    index,
                    alloc,
                    &format!("{ip}.wq_b"),
                    indexer_heads * indexer_head_dim,
                    h,
                )?;
                let wk_weights_proj = load_concat_bf16_linear(
                    index,
                    alloc,
                    &[
                        (&format!("{ip}.wk.weight"), *indexer_head_dim),
                        (&format!("{ip}.weights_proj.weight"), *indexer_heads),
                    ],
                    h,
                )?;
                let k_norm_w = load_bf16_vec(
                    index,
                    alloc,
                    &format!("{ip}.k_norm.weight"),
                    *indexer_head_dim,
                )?;
                let k_norm_b = load_bf16_vec(
                    index,
                    alloc,
                    &format!("{ip}.k_norm.bias"),
                    *indexer_head_dim,
                )?;
                Some(GenericDsaIndexerWeights {
                    q_input_norm_w,
                    q_input_norm_b,
                    wq_b,
                    wk_weights_proj,
                    k_norm_w,
                    k_norm_b,
                })
            } else {
                None
            };
            GenericMixerWeights::SparseDsa(GenericDsaWeights {
                wqkv,
                o_proj,
                indexer,
            })
        }
        other => {
            bail!(
                "load_target_layer_weights_sharded does not support mixer {other:?} at layer {layer_idx}"
            )
        }
    };

    let ffn = match &layer.ffn {
        None => None,
        Some(FfnSpec::DenseSwiGlu { intermediate_size }) => {
            let gate = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.gate_proj_name(layer_idx),
                *intermediate_size,
                h,
                tp,
                ShardAxis::Row,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let up = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.up_proj_name(layer_idx),
                *intermediate_size,
                h,
                tp,
                ShardAxis::Row,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let down = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.down_proj_name(layer_idx),
                h,
                *intermediate_size,
                tp,
                ShardAxis::Col,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            Some(GenericFfnWeights::Dense(GenericDenseFfnWeights {
                gate: Some(gate),
                up,
                down,
            }))
        }
        Some(FfnSpec::DenseRelu2 {
            intermediate_size, ..
        }) => {
            let up_name = scheme.up_proj_name(layer_idx);
            let base = if index.contains(&format!("{up_name}.weight")) {
                up_name
            } else {
                scheme.gate_proj_name(layer_idx)
            };
            let up = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &base,
                *intermediate_size,
                h,
                tp,
                ShardAxis::Row,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            let down = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &scheme.down_proj_name(layer_idx),
                h,
                *intermediate_size,
                tp,
                ShardAxis::Col,
                trunk_target,
                stats.as_deref_mut(),
            )?;
            Some(GenericFfnWeights::Dense(GenericDenseFfnWeights {
                gate: None,
                up,
                down,
            }))
        }
        Some(FfnSpec::Moe {
            num_experts,
            expert_intermediate_size,
            shared_experts,
            shared_intermediate_size,
            latent_dim,
            ..
        }) => {
            let bp = scheme.hc_prefix.as_deref().map_or_else(
                || format!("blocks.{layer_idx}"),
                |t| {
                    t.replace("{prefix}", &scheme.prefix)
                        .replace("{layer}", &layer_idx.to_string())
                },
            );
            let router_base = scheme
                .router_name(layer_idx)
                .context("MoE layer requires WeightNameScheme.router")?;
            let router_w = load_weight_matrix_sharded(
                index,
                alloc,
                &router_base,
                *num_experts,
                h,
                tp,
                ShardAxis::Replicated,
            )?;
            let bias_name_hf = format!("{router_base}.e_score_correction_bias");
            let bias_name_m5 = format!("{bp}.mlp.router_biases");
            let router_bias = if index.contains(&bias_name_hf) {
                let bytes =
                    read_tensor_as_f32_bytes(index, &bias_name_hf, &[&[*num_experts]], |v| v)?;
                alloc.upload_bytes(&bytes)?
            } else if index.contains(&bias_name_m5) {
                let bytes =
                    read_tensor_as_f32_bytes(index, &bias_name_m5, &[&[*num_experts]], |v| v)?;
                alloc.upload_bytes(&bytes)?
            } else {
                alloc.alloc_zeros(*num_experts * 4)?
            };

            let (shortcut_read, shortcut_norm_w) =
                if matches!(full_spec.residual, siphon::ResidualSpec::Wide { .. }) {
                    let sr = load_logit4(
                        index,
                        &format!("{bp}.mlp.shortcut_wide_residual.read_logit"),
                        full_spec.residual_streams,
                    )?;
                    let sn =
                        load_bf16_vec(index, alloc, &format!("{bp}.mlp.shortcut_norm.weight"), h)?;
                    (Some(sr), Some(sn))
                } else {
                    (None, None)
                };

            let (latent_down, latent_norm_w, latent_up, expert_in_dim) =
                if let Some(ld) = *latent_dim {
                    ensure!(
                        !tp.is_sharded(),
                        "latent MoE at layer {layer_idx} does not yet support TP sharding"
                    );
                    let hy_pre = format!("{bp}.mlp.pre_expert_proj");
                    if index.contains(&format!("{hy_pre}.weight"))
                        || index.contains(&format!("{hy_pre}.weight_packed"))
                    {
                        let down = load_weight_matrix_sharded_with_target(
                            index,
                            alloc,
                            &hy_pre,
                            ld,
                            h,
                            TpShard::NONE,
                            ShardAxis::Replicated,
                            sensitive_target,
                            stats.as_deref_mut(),
                        )?;
                        let up = load_weight_matrix_sharded_with_target(
                            index,
                            alloc,
                            &format!("{bp}.mlp.post_expert_proj"),
                            h,
                            ld,
                            TpShard::NONE,
                            ShardAxis::Replicated,
                            sensitive_target,
                            stats.as_deref_mut(),
                        )?;
                        (Some(down), None, Some(up), ld)
                    } else {
                        let down = load_weight_matrix_sharded_with_target(
                            index,
                            alloc,
                            &format!("{bp}.mlp.routed_expert_down_proj"),
                            ld,
                            h,
                            TpShard::NONE,
                            ShardAxis::Replicated,
                            sensitive_target,
                            stats.as_deref_mut(),
                        )?;
                        let lnorm_name = format!("{bp}.mlp.routed_expert_norm.weight");
                        let lnorm = if index.contains(&lnorm_name) {
                            Some(load_bf16_vec(index, alloc, &lnorm_name, ld)?)
                        } else {
                            None
                        };
                        let up = load_weight_matrix_sharded_with_target(
                            index,
                            alloc,
                            &format!("{bp}.mlp.routed_expert_up_proj"),
                            h,
                            ld,
                            TpShard::NONE,
                            ShardAxis::Replicated,
                            sensitive_target,
                            stats.as_deref_mut(),
                        )?;
                        (Some(down), lnorm, Some(up), ld)
                    }
                } else {
                    (None, None, None, h)
                };

            let first_exp = scheme
                .expert_prefix(layer_idx, 0)
                .context("MoE layer requires WeightNameScheme.experts")?;
            let stacked_gu_base = format!("{first_exp}.gate_up_proj");
            let has_stacked_3d = index.contains(&format!("{stacked_gu_base}_packed"))
                || index.contains(&format!("{stacked_gu_base}.weight_packed"))
                || index.contains(&stacked_gu_base)
                || index.contains(&format!("{stacked_gu_base}.weight"));
            let (expert_up_slab, expert_down_slab) = if has_stacked_3d {
                ensure!(
                    !tp.is_sharded(),
                    "stacked 3D MoE experts at layer {layer_idx} do not yet support TP sharding"
                );
                let num_moe_layers = full_spec
                    .layers
                    .iter()
                    .filter(|l| matches!(l.ffn, Some(FfnSpec::Moe { .. })))
                    .count()
                    .max(1);
                let est_layer_bytes = (*num_experts)
                    .saturating_mul(2 * *expert_intermediate_size)
                    .saturating_mul(expert_in_dim.div_ceil(8) * 4 + expert_in_dim.div_ceil(128) * 2)
                    .saturating_add((*num_experts).saturating_mul(expert_in_dim).saturating_mul(
                        (*expert_intermediate_size).div_ceil(8) * 4
                            + (*expert_intermediate_size).div_ceil(128) * 2,
                    ));
                let est_total_bytes = est_layer_bytes.saturating_mul(num_moe_layers);
                let force_offload =
                    std::env::var("SIPHON_MOE_OFFLOAD").ok().as_deref() == Some("1");
                let offload_to_host = force_offload
                    || alloc
                        .device_vram_budget_bytes()
                        .is_some_and(|free| est_total_bytes > (free / 10).saturating_mul(6));
                let gu = crate::weight_loader_hy41::load_stacked_3d_experts(
                    index,
                    alloc,
                    &stacked_gu_base,
                    *num_experts,
                    2 * *expert_intermediate_size,
                    expert_in_dim,
                    offload_to_host,
                )?;
                let dn = crate::weight_loader_hy41::load_stacked_3d_experts(
                    index,
                    alloc,
                    &format!("{first_exp}.down_proj"),
                    *num_experts,
                    expert_in_dim,
                    *expert_intermediate_size,
                    offload_to_host,
                )?;
                (gu, dn)
            } else {
                let (up_suf, down_suf) = if index.contains(&format!("{first_exp}.w1.weight")) {
                    ("w1", "w2")
                } else {
                    ("up_proj", "down_proj")
                };
                let up = load_stacked_expert_weights_sharded(
                    index,
                    alloc,
                    scheme,
                    layer_idx,
                    *num_experts,
                    up_suf,
                    *expert_intermediate_size,
                    expert_in_dim,
                    tp,
                    ShardAxis::Row,
                )?;
                let dn = load_stacked_expert_weights_sharded(
                    index,
                    alloc,
                    scheme,
                    layer_idx,
                    *num_experts,
                    down_suf,
                    expert_in_dim,
                    *expert_intermediate_size,
                    tp,
                    ShardAxis::Col,
                )?;
                (up, dn)
            };
            let (shared_gate, shared_up, shared_down) =
                if *shared_experts > 0 && *shared_intermediate_size > 0 {
                    let sp = scheme.shared_expert_prefix(layer_idx).context(
                        "MoE shared_experts > 0 requires WeightNameScheme.shared_experts",
                    )?;
                    let sg_base = format!("{sp}.gate_proj");
                    let sg = if index.contains(&format!("{sg_base}.weight"))
                        || index.contains(&format!("{sg_base}.weight_packed"))
                    {
                        Some(load_weight_matrix_sharded_with_target(
                            index,
                            alloc,
                            &sg_base,
                            *shared_intermediate_size,
                            h,
                            tp,
                            ShardAxis::Row,
                            trunk_target,
                            stats.as_deref_mut(),
                        )?)
                    } else {
                        None
                    };
                    let (sh_up_suf, sh_down_suf) = if index.contains(&format!("{sp}.w1.weight")) {
                        ("w1", "w2")
                    } else {
                        ("up_proj", "down_proj")
                    };
                    let su = load_weight_matrix_sharded_with_target(
                        index,
                        alloc,
                        &format!("{sp}.{sh_up_suf}"),
                        *shared_intermediate_size,
                        h,
                        tp,
                        ShardAxis::Row,
                        trunk_target,
                        stats.as_deref_mut(),
                    )?;
                    let sd = load_weight_matrix_sharded_with_target(
                        index,
                        alloc,
                        &format!("{sp}.{sh_down_suf}"),
                        h,
                        *shared_intermediate_size,
                        tp,
                        ShardAxis::Col,
                        trunk_target,
                        stats,
                    )?;
                    (sg, Some(su), Some(sd))
                } else {
                    (None, None, None)
                };
            Some(GenericFfnWeights::Moe(GenericMoeWeights {
                shortcut_read,
                shortcut_norm_w,
                router_w,
                router_bias,
                latent_down,
                latent_norm_w,
                latent_up,
                expert_up_slab,
                expert_down_slab,
                shared_gate,
                shared_up,
                shared_down,
            }))
        }
    };

    let (attn_wide, ffn_wide) = if matches!(full_spec.residual, siphon::ResidualSpec::Wide { .. }) {
        let bp = scheme.hc_prefix.as_deref().map_or_else(
            || format!("blocks.{layer_idx}"),
            |t| {
                t.replace("{prefix}", &scheme.prefix)
                    .replace("{layer}", &layer_idx.to_string())
            },
        );
        let aw = WideConnLogits {
            read: load_logit4(
                index,
                &format!("{bp}.attention_wide_residual.read_logit"),
                full_spec.residual_streams,
            )?,
            write: load_logit4(
                index,
                &format!("{bp}.attention_wide_residual.write_logit"),
                full_spec.residual_streams,
            )?,
            retention: load_logit4(
                index,
                &format!("{bp}.attention_wide_residual.retention_logit"),
                full_spec.residual_streams,
            )?,
        };
        let fw = if layer.ffn.is_some() {
            Some(WideConnLogits {
                read: load_logit4(
                    index,
                    &format!("{bp}.ffn_wide_residual.read_logit"),
                    full_spec.residual_streams,
                )?,
                write: load_logit4(
                    index,
                    &format!("{bp}.ffn_wide_residual.write_logit"),
                    full_spec.residual_streams,
                )?,
                retention: load_logit4(
                    index,
                    &format!("{bp}.ffn_wide_residual.retention_logit"),
                    full_spec.residual_streams,
                )?,
            })
        } else {
            None
        };
        (Some(aw), fw)
    } else {
        (None, None)
    };

    let (attn_ihc, ffn_ihc) = if let siphon::ResidualSpec::Ihc { streams, .. } = full_spec.residual
    {
        let bp = scheme.hc_prefix.as_deref().map_or_else(
            || format!("{}layers.{layer_idx}", scheme.prefix),
            |t| {
                t.replace("{prefix}", &scheme.prefix)
                    .replace("{layer}", &layer_idx.to_string())
            },
        );
        let attn_hc_pfx = if index.contains(&format!("{bp}.hc_attn_layer.hc_pre.hc_fn")) {
            format!("{bp}.hc_attn_layer.hc_pre")
        } else {
            format!("{bp}.attn_hc")
        };
        let a_hc =
            crate::weight_loader_hy41::load_ihc_weights(index, alloc, &attn_hc_pfx, streams, h)?;
        let f_hc = if layer.ffn.is_some() {
            let ffn_hc_pfx = if index.contains(&format!("{bp}.hc_mlp_layer.hc_pre.hc_fn")) {
                format!("{bp}.hc_mlp_layer.hc_pre")
            } else {
                format!("{bp}.ffn_hc")
            };
            Some(crate::weight_loader_hy41::load_ihc_weights(
                index,
                alloc,
                &ffn_hc_pfx,
                streams,
                h,
            )?)
        } else {
            None
        };
        (Some(a_hc), f_hc)
    } else {
        (None, None)
    };

    Ok(GenericLayerWeights {
        input_norm,
        post_attn_norm,
        pre_ffn_norm,
        post_ffn_norm,
        attn_wide,
        ffn_wide,
        attn_ihc,
        ffn_ihc,
        mixer,
        ffn,
    })
}

/// Loads all `DFlash-2` drafter decoder layers onto `alloc` (shared by CUDA & Metal).
#[expect(
    clippy::too_many_lines,
    reason = "loads all DFlash-2 layer norms, dynamic convs, and attention/MLP projections"
)]
pub fn load_dflash2_layers<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &MuseGlimmerDflashConfig,
) -> Result<(Vec<DflashLayerWeights<A::Buf>>, usize)> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_w = cfg.num_attention_heads * cfg.head_dim;
    let kv_w = cfg.num_key_value_heads * cfg.head_dim;
    let num_groups = h / cfg.conv_group_size;
    let conv_coeffs = 2 * cfg.conv_kernel_size * num_groups;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut w_bytes = 0usize;
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("layers.{l}.");
        let load_conv = |name: &str| -> Result<DflashConvWeights<A::Buf>> {
            Ok(DflashConvWeights {
                base_kernel: load_bf16_tensor(
                    index,
                    alloc,
                    &format!("{lp}{name}.base_kernel"),
                    &[2, cfg.conv_kernel_size, h],
                )?,
                kernel_projection: load_bf16_tensor(
                    index,
                    alloc,
                    &format!("{lp}{name}.kernel_projection.weight"),
                    &[conv_coeffs, h],
                )?,
                proj_out_dim: conv_coeffs,
            })
        };
        let layer = DflashLayerWeights {
            input_norm: load_bf16_vec(index, alloc, &format!("{lp}input_layernorm.weight"), h)?,
            post_attn_norm: load_bf16_vec(
                index,
                alloc,
                &format!("{lp}post_attention_layernorm.weight"),
                h,
            )?,
            q_norm: load_bf16_vec(
                index,
                alloc,
                &format!("{lp}self_attn.q_norm.weight"),
                cfg.head_dim,
            )?,
            k_norm: load_bf16_vec(
                index,
                alloc,
                &format!("{lp}self_attn.k_norm.weight"),
                cfg.head_dim,
            )?,
            q_proj: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}self_attn.q_proj"),
                q_w,
                h,
                cfg.is_nvfp4,
            )?,
            k_proj: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}self_attn.k_proj"),
                kv_w,
                h,
                cfg.is_nvfp4,
            )?,
            v_proj: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}self_attn.v_proj"),
                kv_w,
                h,
                cfg.is_nvfp4,
            )?,
            o_proj: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}self_attn.o_proj"),
                h,
                q_w,
                cfg.is_nvfp4,
            )?,
            mlp_gate: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}mlp.gate_proj"),
                inter,
                h,
                cfg.is_nvfp4,
            )?,
            mlp_up: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}mlp.up_proj"),
                inter,
                h,
                cfg.is_nvfp4,
            )?,
            mlp_down: load_dflash_linear(
                index,
                alloc,
                &format!("{lp}mlp.down_proj"),
                h,
                inter,
                cfg.is_nvfp4,
            )?,
            attn_conv: load_conv("attention_conv")?,
            mlp_conv: load_conv("mlp_conv")?,
        };
        w_bytes += layer.input_norm.byte_len()
            + layer.post_attn_norm.byte_len()
            + layer.q_norm.byte_len()
            + layer.k_norm.byte_len()
            + layer.q_proj.byte_len()
            + layer.k_proj.byte_len()
            + layer.v_proj.byte_len()
            + layer.o_proj.byte_len()
            + layer.mlp_gate.byte_len()
            + layer.mlp_up.byte_len()
            + layer.mlp_down.byte_len()
            + layer.attn_conv.base_kernel.byte_len()
            + layer.attn_conv.kernel_projection.byte_len()
            + layer.mlp_conv.base_kernel.byte_len()
            + layer.mlp_conv.kernel_projection.byte_len();
        layers.push(layer);
    }
    Ok((layers, w_bytes))
}

/// Loads the shared device-resident `DFlash-2` drafter weights (`fc`, `hidden_norm`,
/// `final_norm`, `layers`, and `candidate_selector.hidden_projection.weight`) onto `alloc`.
pub fn load_dflash2_base_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &MuseGlimmerDflashConfig,
) -> Result<Dflash2BaseWeights<A::Buf>> {
    let h = cfg.hidden_size;
    let fc = load_dflash_linear(index, alloc, "fc", h, 5 * h, cfg.is_nvfp4)?;
    let hidden_norm = load_bf16_tensor(index, alloc, "hidden_norm.weight", &[h])?;
    let final_norm = load_bf16_tensor(index, alloc, "norm.weight", &[h])?;
    let (layers, layers_bytes) = load_dflash2_layers(index, alloc, cfg)?;
    let sel_hidden_proj = load_bf16_tensor(
        index,
        alloc,
        "candidate_selector.hidden_projection.weight",
        &[cfg.selector_rank, h],
    )?;
    let total_bytes = fc.byte_len()
        + hidden_norm.byte_len()
        + final_norm.byte_len()
        + layers_bytes
        + sel_hidden_proj.byte_len();
    Ok(Dflash2BaseWeights {
        fc,
        hidden_norm,
        final_norm,
        layers,
        sel_hidden_proj,
        total_bytes,
    })
}

/// Loads a 1D wide-residual logit vector (`[streams]`) padded to `[f32; 4]`.
pub fn load_logit4(index: &ShardIndex, name: &str, streams: usize) -> Result<[f32; 4]> {
    ensure!(
        (1..=4).contains(&streams),
        "wide-residual streams must be in 1..=4 (got {streams})"
    );
    let raw = read_tensor_as_f32_bytes(
        index,
        name,
        &[&[streams], &[streams, 1], &[1, streams]],
        |v| v,
    )?;
    let mut out = [0.0f32; 4];
    for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate().take(streams) {
        out[i] = f32::from_le_bytes(*chunk);
    }
    Ok(out)
}

/// Concatenates one or more `[rows_i, in_dim]` tensors into a single BF16 [`LinearWeight`].
fn load_concat_bf16_linear<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    parts: &[(&str, usize)],
    in_dim: usize,
) -> Result<LinearWeight<A::Buf>> {
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    let mut buf = Vec::with_capacity(total_rows * in_dim * 2);
    for &(name, rows) in parts {
        let bytes = read_tensor_as_bf16_bytes(index, name, &[rows, in_dim], 0.0)?;
        buf.extend_from_slice(&bytes);
    }
    Ok(LinearWeight::Bf16 {
        w: alloc.upload_bytes(&buf)?,
        out_dim: total_rows,
        in_dim,
    })
}

/// Host-resident embedding table supporting both `NVFP4` and `BF16` checkpoints (`0 B` GPU VRAM).
pub enum HostEmbedTable {
    /// ModelOpt `NVFP4` embedding table dequantized per requested token row.
    Nvfp4(HostNvfp4Table),
    /// Row-major `BF16` embedding table (`[vocab_size, hidden_size]`).
    Bf16 {
        /// Packed little-endian `BF16` bytes (`vocab_size * hidden_size * 2`).
        data: Vec<u8>,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding hidden dimension.
        hidden_size: usize,
    },
}

impl HostEmbedTable {
    /// Auto-detects and loads `base_name` (`NVFP4` or `BF16`/`F16`/`F32`) into host RAM.
    pub fn load(
        index: &ShardIndex,
        base_name: &str,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        match index.detect_quant_format(base_name) {
            Some(LinearQuantFormat::Nvfp4) => {
                let raw_base = index.resolve_base(base_name);
                Ok(Self::Nvfp4(HostNvfp4Table::load(
                    index.checkpoint(),
                    &raw_base,
                    vocab_size,
                    hidden_size,
                )?))
            }
            Some(LinearQuantFormat::Bf16) => {
                let data = read_tensor_as_bf16_bytes(
                    index,
                    &format!("{base_name}.weight"),
                    &[vocab_size, hidden_size],
                    0.0,
                )?;
                Ok(Self::Bf16 {
                    data,
                    vocab_size,
                    hidden_size,
                })
            }
            other => bail!(
                "unsupported embedding format {other:?} for `{base_name}` (expected NVFP4 or BF16/F16/F32)"
            ),
        }
    }

    /// Total host RAM footprint in bytes.
    #[must_use]
    pub const fn host_byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(t) => t.host_byte_len(),
            Self::Bf16 { data, .. } => data.len(),
        }
    }

    /// Looks up `tokens` into packed little-endian `BF16` bytes (`tokens.len() * hidden * 2`),
    /// applying optional weightless embedding RMSNorm (`embed_norm`) and/or scalar multiplier
    /// (`embed_scale`, e.g. Gemma `sqrt(hidden)`).
    pub fn gather_rows_to_bf16_bytes(
        &self,
        tokens: &[u32],
        embed_norm: Option<NormSpec>,
        embed_scale: Option<f32>,
        out_bytes: &mut [u8],
    ) -> Result<()> {
        let apply_norm = matches!(
            embed_norm,
            Some(NormSpec {
                kind: NormKind::Weightless,
                ..
            })
        );
        let norm_eps = embed_norm.map_or(1e-5, |n| n.eps);
        let scale = embed_scale.unwrap_or(1.0);
        let apply_scale = (scale - 1.0).abs() > 1e-7;

        match self {
            Self::Nvfp4(tbl) => {
                tbl.dequant_rows_to_bf16_bytes(tokens, apply_norm, norm_eps, out_bytes)?;
                if apply_scale {
                    let n_bytes = out_bytes.len();
                    for chunk in out_bytes[..n_bytes].as_chunks_mut::<2>().0 {
                        let v = bf16_bits_to_f32(u16::from_le_bytes(*chunk)) * scale;
                        *chunk = bf16::from_f32(v).to_le_bytes();
                    }
                }
                Ok(())
            }
            Self::Bf16 {
                data,
                vocab_size,
                hidden_size,
            } => {
                let row_bytes = hidden_size * 2;
                ensure!(
                    out_bytes.len() >= tokens.len() * row_bytes,
                    "embed staging buffer too small ({} < {})",
                    out_bytes.len(),
                    tokens.len() * row_bytes
                );
                for (row_idx, &tok) in tokens.iter().enumerate() {
                    let tok_usize = tok as usize;
                    ensure!(
                        tok_usize < *vocab_size,
                        "token id {tok} out of range for vocab_size {vocab_size}"
                    );
                    let src = &data[tok_usize * row_bytes..(tok_usize + 1) * row_bytes];
                    let dst = &mut out_bytes[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    if !apply_norm && !apply_scale {
                        dst.copy_from_slice(src);
                    } else {
                        let mut ss = 0.0_f32;
                        if apply_norm {
                            for chunk in src.as_chunks::<2>().0 {
                                let v = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
                                ss = v.mul_add(v, ss);
                            }
                        }
                        let inv = if apply_norm {
                            scale / (ss / *hidden_size as f32 + norm_eps).sqrt()
                        } else {
                            scale
                        };
                        for (s_ch, d_ch) in src
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(dst.as_chunks_mut::<2>().0)
                        {
                            let v = bf16_bits_to_f32(u16::from_le_bytes(*s_ch)) * inv;
                            *d_ch = bf16::from_f32(v).to_le_bytes();
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use safetensors::tensor::TensorView;

    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn write_test_safetensors(
        dir: &Path,
        filename: &str,
        tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)],
    ) {
        fs::create_dir_all(dir).unwrap();
        let mut map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, dtype, shape, data) in tensors {
            map.insert(
                (*name).to_owned(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            );
        }
        let serialized = safetensors::serialize(&map, None).unwrap();
        fs::write(dir.join(filename), serialized).unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic multi-format safetensors fixture covering BF16, NVFP4, FP8, MXFP8, and INT8"
    )]
    fn host_allocator_loads_bf16_and_nvfp4_weights_via_weight_name_scheme() {
        let tmp =
            std::env::temp_dir().join(format!("siphon-weight-loader-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let h = 32usize;
        let q_w = 32usize;
        let kv_w = 16usize;
        let inter = 64usize;
        let head_dim = 16usize;

        // Build a synthetic Qwen 3 config (2 layers, Standard QK-norm) with mixed BF16 + NVFP4 weights.
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 8,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap();
        let scheme = WeightNameScheme::for_arch(&spec);

        let tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
            // BF16 embed_tokens
            (
                "model.embed_tokens.weight",
                Dtype::BF16,
                vec![8, h],
                bf16_bytes(&vec![1.5; 8 * h]),
            ),
            // Norms
            (
                "model.layers.0.input_layernorm.weight",
                Dtype::BF16,
                vec![h],
                bf16_bytes(&vec![1.0; h]),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                Dtype::BF16,
                vec![h],
                bf16_bytes(&vec![1.0; h]),
            ),
            (
                "model.layers.0.self_attn.q_norm.weight",
                Dtype::BF16,
                vec![head_dim],
                bf16_bytes(&vec![2.0; head_dim]),
            ),
            (
                "model.layers.0.self_attn.k_norm.weight",
                Dtype::BF16,
                vec![head_dim],
                bf16_bytes(&vec![2.0; head_dim]),
            ),
            // q_proj as NVFP4 (auto-detected!)
            (
                "model.layers.0.self_attn.q_proj.weight",
                Dtype::U8,
                vec![q_w, h / 2],
                vec![0x22u8; q_w * (h / 2)],
            ),
            (
                "model.layers.0.self_attn.q_proj.weight_scale",
                Dtype::F8_E4M3,
                vec![q_w, h / 16],
                vec![0x38u8; q_w * (h / 16)],
            ),
            (
                "model.layers.0.self_attn.q_proj.weight_scale_2",
                Dtype::F32,
                vec![1],
                2.5_f32.to_le_bytes().to_vec(),
            ),
            // k_proj, v_proj, o_proj, mlp_* as BF16 (auto-detected!)
            (
                "model.layers.0.self_attn.k_proj.weight",
                Dtype::BF16,
                vec![kv_w, h],
                bf16_bytes(&vec![0.25; kv_w * h]),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                Dtype::BF16,
                vec![kv_w, h],
                bf16_bytes(&vec![0.25; kv_w * h]),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                Dtype::BF16,
                vec![h, q_w],
                bf16_bytes(&vec![0.25; h * q_w]),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                Dtype::BF16,
                vec![inter, h],
                bf16_bytes(&vec![0.5; inter * h]),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                Dtype::BF16,
                vec![inter, h],
                bf16_bytes(&vec![0.5; inter * h]),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                Dtype::BF16,
                vec![h, inter],
                bf16_bytes(&vec![0.5; h * inter]),
            ),
            // Also test FP8, MXFP8, and INT8 format detection on extra tensors.
            (
                "extra.fp8.weight",
                Dtype::F8_E4M3,
                vec![16, 16],
                vec![0x38u8; 256],
            ),
            (
                "extra.fp8.weight_scale_inv",
                Dtype::F32,
                vec![16],
                vec![0u8; 64],
            ),
            (
                "extra.mxfp8.weight",
                Dtype::F8_E4M3,
                vec![16, 32],
                vec![0x38u8; 512],
            ),
            (
                "extra.mxfp8.weight_scale",
                Dtype::U8,
                vec![16, 1],
                vec![127u8; 16],
            ),
            ("extra.int8.weight", Dtype::I8, vec![16, 16], vec![1u8; 256]),
            (
                "extra.int8.weight_scale",
                Dtype::F32,
                vec![16],
                vec![0u8; 64],
            ),
        ];

        write_test_safetensors(&tmp, "model.safetensors", &tensors);

        let index = ShardIndex::open(&tmp).unwrap();
        assert_eq!(index.detect_weight_prefix(), "model.");
        assert_eq!(
            index.detect_quant_format("model.layers.0.self_attn.q_proj"),
            Some(LinearQuantFormat::Nvfp4)
        );
        assert_eq!(
            index.detect_quant_format("model.layers.0.self_attn.k_proj"),
            Some(LinearQuantFormat::Bf16)
        );
        assert_eq!(
            index.detect_quant_format("extra.fp8"),
            Some(LinearQuantFormat::Fp8)
        );
        assert_eq!(
            index.detect_quant_format("extra.mxfp8"),
            Some(LinearQuantFormat::Mxfp8)
        );
        assert_eq!(
            index.detect_quant_format("extra.int8"),
            Some(LinearQuantFormat::Int8)
        );

        let loader = WeightLoader::new(&index, &HostAllocator);
        let layer = loader.load_target_layer_weights(&spec, &scheme, 0).unwrap();
        let GenericMixerWeights::GqaAttn(ref attn) = layer.mixer else {
            panic!("expected GqaAttn mixer");
        };
        assert_eq!(attn.q_proj.format(), LinearQuantFormat::Nvfp4);
        assert_eq!(attn.q_proj.dims(), (q_w, h));
        assert_eq!(attn.k_proj.format(), LinearQuantFormat::Bf16);
        assert_eq!(attn.k_proj.dims(), (kv_w, h));
        assert!(attn.q_norm.is_some());
        assert!(attn.k_norm.is_some());
        assert!(attn.attn_gate_proj.is_none());
        assert!(layer.byte_len() > 0);

        let fp8 = loader.load_weight_matrix("extra.fp8", 16, 16).unwrap();
        assert_eq!(fp8.format(), LinearQuantFormat::Fp8);
        let mxfp8 = loader.load_weight_matrix("extra.mxfp8", 16, 32).unwrap();
        assert_eq!(mxfp8.format(), LinearQuantFormat::Mxfp8);
        let int8 = loader.load_weight_matrix("extra.int8", 16, 16).unwrap();
        assert_eq!(int8.format(), LinearQuantFormat::Int8);

        let embed = HostEmbedTable::load(&index, &scheme.embed_name(), 8, h).unwrap();
        let mut out = vec![0u8; 2 * h * 2];
        embed
            .gather_rows_to_bf16_bytes(&[0, 3], None, Some(2.0), &mut out)
            .unwrap();
        let first_val = bf16_bits_to_f32(u16::from_le_bytes([out[0], out[1]]));
        assert!((first_val - 3.0).abs() < 1e-3);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn shard_index_detects_backbone_prefix_for_nemotron_h() {
        let tmp = std::env::temp_dir().join(format!(
            "siphon-weight-loader-backbone-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp);

        let tensors = vec![
            (
                "backbone.embeddings.weight",
                Dtype::BF16,
                vec![4, 8],
                bf16_bytes(&[0.5; 32]),
            ),
            (
                "backbone.layers.0.norm.weight",
                Dtype::BF16,
                vec![8],
                bf16_bytes(&[1.0; 8]),
            ),
            (
                "backbone.norm_f.weight",
                Dtype::BF16,
                vec![8],
                bf16_bytes(&[1.0; 8]),
            ),
        ];
        write_test_safetensors(&tmp, "model.safetensors", &tensors);

        let index = ShardIndex::open(&tmp).unwrap();
        assert_eq!(index.detect_weight_prefix(), "backbone.");

        let _ = fs::remove_dir_all(&tmp);
    }

    fn host_matvec_f32(w: &LinearWeight<Vec<u8>>, x: &[f32]) -> Vec<f32> {
        use crate::nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32};
        match w {
            LinearWeight::Bf16 { w, out_dim, in_dim } => {
                assert_eq!(x.len(), *in_dim);
                let mut y = vec![0.0_f32; *out_dim];
                for r in 0..*out_dim {
                    let row = &w[r * in_dim * 2..(r + 1) * in_dim * 2];
                    let mut acc = 0.0_f32;
                    for (c, chunk) in row.as_chunks::<2>().0.iter().enumerate() {
                        acc += bf16_bits_to_f32(u16::from_le_bytes(*chunk)) * x[c];
                    }
                    y[r] = acc;
                }
                y
            }
            LinearWeight::Nvfp4(nv) => {
                assert_eq!(x.len(), nv.in_dim);
                let half_k = nv.in_dim / 2;
                let n_blk = nv.in_dim / 16;
                let mut y = vec![0.0_f32; nv.out_dim];
                for r in 0..nv.out_dim {
                    let w_row = &nv.w_u8[r * half_k..(r + 1) * half_k];
                    let s_row = &nv.sc_u8[r * n_blk..(r + 1) * n_blk];
                    let mut acc = 0.0_f32;
                    for (blk, &sc_byte) in s_row.iter().enumerate() {
                        let sc = fp8_e4m3_to_f32(sc_byte) * nv.gs2;
                        for j in 0..8 {
                            let byte = w_row[blk * 8 + j];
                            let v0 = E2M1_LUT[usize::from(byte & 0xF)] * sc;
                            let v1 = E2M1_LUT[usize::from((byte >> 4) & 0xF)] * sc;
                            let base = blk * 16 + j * 2;
                            acc += v0 * x[base];
                            acc += v1 * x[base + 1];
                        }
                    }
                    y[r] = acc;
                }
                y
            }
            other => panic!(
                "host_matvec_f32 called with unsupported format {:?}",
                other.format()
            ),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies bit-for-bit Row and Col TP sharded matmuls for BF16 and NVFP4"
    )]
    fn sharded_bf16_and_nvfp4_matmuls_match_unsharded_bit_for_bit() {
        let tmp = std::env::temp_dir().join(format!(
            "siphon-weight-loader-tp-matmul-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let out_dim = 32usize;
        let in_dim = 64usize;

        // Exact dyadic BF16 values (multiples of 0.25) so FP32 sums are associative & bit-exact.
        let mut bf16_vals = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let mag = (((r * 7 + c * 3) % 9) as f32 - 4.0) * 0.25;
                bf16_vals.push(mag);
            }
        }

        // Varied NVFP4 nibbles + power-of-2 E4M3 scales (0x30=0.5, 0x38=1.0, 0x40=2.0) + gs2=0.5.
        let scale_palette = [0x30u8, 0x38u8, 0x40u8];
        let mut nv_w = Vec::with_capacity(out_dim * (in_dim / 2));
        let mut nv_s = Vec::with_capacity(out_dim * (in_dim / 16));
        for r in 0..out_dim {
            for b in 0..(in_dim / 2) {
                let lo = ((r * 5 + b * 3) % 16) as u8;
                let hi = ((r * 11 + b * 7 + 1) % 16) as u8;
                nv_w.push(lo | (hi << 4));
            }
            for blk in 0..(in_dim / 16) {
                nv_s.push(scale_palette[(r + blk) % scale_palette.len()]);
            }
        }
        let nv_gs2 = 0.5_f32;

        let tensors = vec![
            (
                "w_bf16.weight",
                Dtype::BF16,
                vec![out_dim, in_dim],
                bf16_bytes(&bf16_vals),
            ),
            ("w_nvfp4.weight", Dtype::U8, vec![out_dim, in_dim / 2], nv_w),
            (
                "w_nvfp4.weight_scale",
                Dtype::F8_E4M3,
                vec![out_dim, in_dim / 16],
                nv_s,
            ),
            (
                "w_nvfp4.weight_scale_2",
                Dtype::F32,
                vec![1],
                nv_gs2.to_le_bytes().to_vec(),
            ),
        ];
        write_test_safetensors(&tmp, "model.safetensors", &tensors);

        let index = ShardIndex::open(&tmp).unwrap();
        let loader = WeightLoader::new(&index, &HostAllocator);

        // Input vector with exact dyadic BF16 values.
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.5)
            .collect();

        for base in ["w_bf16", "w_nvfp4"] {
            let full_w = loader.load_weight_matrix(base, out_dim, in_dim).unwrap();
            let full_y = host_matvec_f32(&full_w, &x);

            for world_size in [2usize, 4usize] {
                // Row-sharded: concatenate per-rank outputs.
                let mut row_concat = Vec::with_capacity(out_dim);
                for rank in 0..world_size {
                    let tp = TpShard { rank, world_size };
                    let w_shard = loader
                        .load_weight_matrix_sharded(base, out_dim, in_dim, tp, ShardAxis::Row)
                        .unwrap();
                    assert_eq!(w_shard.dims(), (out_dim / world_size, in_dim));
                    row_concat.extend_from_slice(&host_matvec_f32(&w_shard, &x));
                }
                assert_eq!(row_concat.len(), full_y.len());
                for (i, (&got, &exp)) in row_concat.iter().zip(&full_y).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        exp.to_bits(),
                        "{base} Row TP={world_size} mismatch at {i}: got {got}, expected {exp}"
                    );
                }

                // Col-sharded: sum per-rank partial outputs across ranks.
                let mut col_sum = vec![0.0_f32; out_dim];
                let chunk = in_dim / world_size;
                for rank in 0..world_size {
                    let tp = TpShard { rank, world_size };
                    let w_shard = loader
                        .load_weight_matrix_sharded(base, out_dim, in_dim, tp, ShardAxis::Col)
                        .unwrap();
                    assert_eq!(w_shard.dims(), (out_dim, chunk));
                    let x_slice = &x[rank * chunk..(rank + 1) * chunk];
                    let partial = host_matvec_f32(&w_shard, x_slice);
                    for (acc, &p) in col_sum.iter_mut().zip(&partial) {
                        *acc += p;
                    }
                }
                for (i, (&got, &exp)) in col_sum.iter().zip(&full_y).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        exp.to_bits(),
                        "{base} Col TP={world_size} mismatch at {i}: got {got}, expected {exp}"
                    );
                }
            }
        }

        // Verify NVFP4 Col alignment rejection (in_dim=64, world_size=8 => local_in=8 not % 16).
        let err_nv = loader
            .load_weight_matrix_sharded(
                "w_nvfp4",
                out_dim,
                in_dim,
                TpShard {
                    rank: 0,
                    world_size: 8,
                },
                ShardAxis::Col,
            )
            .err()
            .expect("NVFP4 Col shard with local_in=8 should fail");
        assert!(err_nv.to_string().contains("16-element alignment"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies FP8 block-128, MXFP8, INT8, and full layer/MoE sharded loading"
    )]
    fn sharded_fp8_mxfp8_int8_and_target_layer_weights() {
        let tmp = std::env::temp_dir().join(format!(
            "siphon-weight-loader-tp-formats-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        // 1. FP8 block-128x128 [256, 256], MXFP8 [16, 64], INT8 [16, 32]
        let fp8_weights: Vec<u8> = (0usize..(256 * 256)).map(|i| (i % 127) as u8).collect();
        let fp8_scales: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mxfp8_weights: Vec<u8> = (0usize..(16 * 64)).map(|i| (i % 127) as u8).collect();
        let mxfp8_scales: Vec<u8> = (0usize..(16 * 2)).map(|i| 120u8 + (i % 16) as u8).collect();
        let int8_weights: Vec<u8> = (0usize..(16 * 32)).map(|i| (i % 120) as u8).collect();
        let int8_scales: Vec<u8> = (0usize..16)
            .flat_map(|r| (r as f32 + 1.0).to_le_bytes())
            .collect();

        // 2. Full GQA + Dense layer (n_q=4, n_kv=2, head_dim=16, h=32, inter=64)
        //    At TP=4: n_q=4 -> 1 (Row), n_kv=2 < 4 -> replicated!, o_proj -> Col, MLP -> Row/Col.
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 16,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap();
        let scheme = WeightNameScheme::for_arch(&spec);

        let tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
            ("fp8.weight", Dtype::F8_E4M3, vec![256, 256], fp8_weights),
            ("fp8.weight_scale_inv", Dtype::F32, vec![2, 2], fp8_scales),
            ("mxfp8.weight", Dtype::F8_E4M3, vec![16, 64], mxfp8_weights),
            ("mxfp8.weight_scale", Dtype::U8, vec![16, 2], mxfp8_scales),
            ("int8.weight", Dtype::I8, vec![16, 32], int8_weights),
            ("int8.weight_scale", Dtype::F32, vec![16], int8_scales),
            (
                "model.layers.0.input_layernorm.weight",
                Dtype::BF16,
                vec![32],
                bf16_bytes(&[1.0; 32]),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                Dtype::BF16,
                vec![32],
                bf16_bytes(&[1.0; 32]),
            ),
            (
                "model.layers.0.self_attn.q_norm.weight",
                Dtype::BF16,
                vec![16],
                bf16_bytes(&[1.0; 16]),
            ),
            (
                "model.layers.0.self_attn.k_norm.weight",
                Dtype::BF16,
                vec![16],
                bf16_bytes(&[1.0; 16]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                Dtype::BF16,
                vec![64, 32],
                bf16_bytes(&vec![0.5; 64 * 32]),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                Dtype::BF16,
                vec![32, 32],
                bf16_bytes(&vec![0.5; 32 * 32]),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                Dtype::BF16,
                vec![32, 32],
                bf16_bytes(&vec![0.5; 32 * 32]),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                Dtype::BF16,
                vec![32, 64],
                bf16_bytes(&vec![0.5; 32 * 64]),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                Dtype::BF16,
                vec![64, 32],
                bf16_bytes(&vec![0.5; 64 * 32]),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                Dtype::BF16,
                vec![64, 32],
                bf16_bytes(&vec![0.5; 64 * 32]),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                Dtype::BF16,
                vec![32, 64],
                bf16_bytes(&vec![0.5; 32 * 64]),
            ),
        ];
        write_test_safetensors(&tmp, "model.safetensors", &tensors);

        let index = ShardIndex::open(&tmp).unwrap();
        let loader = WeightLoader::new(&index, &HostAllocator);

        let tp2_r1 = TpShard {
            rank: 1,
            world_size: 2,
        };
        // FP8 block-128 Row & Col
        let LinearWeight::Fp8B128 {
            q: fp8_row_q,
            s: fp8_row_scales,
            out_dim: r_out,
            in_dim: r_in,
        } = loader
            .load_weight_matrix_sharded("fp8", 256, 256, tp2_r1, ShardAxis::Row)
            .unwrap()
        else {
            panic!("expected Fp8B128");
        };
        assert_eq!((r_out, r_in), (128, 256));
        assert_eq!(fp8_row_q.len(), 128 * 256);
        assert_eq!(fp8_row_scales.len(), 2 * 4);
        let rs_vals: Vec<f32> = fp8_row_scales
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(rs_vals, vec![3.0, 4.0]);

        let LinearWeight::Fp8B128 {
            s: fp8_col_scales,
            out_dim: c_out,
            in_dim: c_in,
            ..
        } = loader
            .load_weight_matrix_sharded("fp8", 256, 256, tp2_r1, ShardAxis::Col)
            .unwrap()
        else {
            panic!("expected Fp8B128");
        };
        assert_eq!((c_out, c_in), (256, 128));
        let cs_vals: Vec<f32> = fp8_col_scales
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(cs_vals, vec![2.0, 4.0]);

        // FP8 misaligned block-128 rejected (world_size=4 => local=64 not % 128)
        assert!(
            loader
                .load_weight_matrix_sharded(
                    "fp8",
                    256,
                    256,
                    TpShard {
                        rank: 0,
                        world_size: 4
                    },
                    ShardAxis::Row
                )
                .is_err()
        );

        // MXFP8 Row & Col + alignment error
        let LinearWeight::Mxfp8 {
            q: mx_col_payload,
            s: mx_col_scales,
            out_dim: mx_out,
            in_dim: mx_in,
        } = loader
            .load_weight_matrix_sharded("mxfp8", 16, 64, tp2_r1, ShardAxis::Col)
            .unwrap()
        else {
            panic!("expected Mxfp8");
        };
        assert_eq!((mx_out, mx_in), (16, 32));
        assert_eq!(mx_col_payload.len(), 16 * 32);
        assert_eq!(mx_col_scales.len(), 16);
        assert!(
            loader
                .load_weight_matrix_sharded(
                    "mxfp8",
                    16,
                    64,
                    TpShard {
                        rank: 0,
                        world_size: 4
                    },
                    ShardAxis::Col
                )
                .is_err()
        );

        // INT8 Row (scales sliced) & Col (scales replicated)
        let LinearWeight::Int8 {
            s: int8_row_scales,
            out_dim: int8_row_out,
            in_dim: int8_row_in,
            ..
        } = loader
            .load_weight_matrix_sharded("int8", 16, 32, tp2_r1, ShardAxis::Row)
            .unwrap()
        else {
            panic!("expected Int8");
        };
        assert_eq!((int8_row_out, int8_row_in), (8, 32));
        assert_eq!(int8_row_scales.len(), 8 * 4);
        let LinearWeight::Int8 {
            s: int8_col_scales,
            out_dim: int8_col_out,
            in_dim: int8_col_in,
            ..
        } = loader
            .load_weight_matrix_sharded("int8", 16, 32, tp2_r1, ShardAxis::Col)
            .unwrap()
        else {
            panic!("expected Int8");
        };
        assert_eq!((int8_col_out, int8_col_in), (16, 16));
        assert_eq!(int8_col_scales.len(), 16 * 4);

        // Layer sharding: TP=2 shards KV (n_kv=2 >= 2), TP=4 replicates KV (n_kv=2 < 4)
        let layer_tp2 = loader
            .load_target_layer_weights_sharded(&spec, &scheme, 0, tp2_r1)
            .unwrap();
        let GenericMixerWeights::GqaAttn(ref a2) = layer_tp2.mixer else {
            panic!("expected GqaAttn");
        };
        assert_eq!(a2.q_proj.dims(), (32, 32));
        assert_eq!(a2.k_proj.dims(), (16, 32));
        assert_eq!(a2.v_proj.dims(), (16, 32));
        assert_eq!(a2.o_proj.dims(), (32, 32));
        let Some(GenericFfnWeights::Dense(ref f2)) = layer_tp2.ffn else {
            panic!("expected Dense FFN");
        };
        assert_eq!(f2.gate.as_ref().unwrap().dims(), (32, 32));
        assert_eq!(f2.up.dims(), (32, 32));
        assert_eq!(f2.down.dims(), (32, 32));

        let layer_tp4 = loader
            .load_target_layer_weights_sharded(
                &spec,
                &scheme,
                0,
                TpShard {
                    rank: 3,
                    world_size: 4,
                },
            )
            .unwrap();
        let GenericMixerWeights::GqaAttn(ref a4) = layer_tp4.mixer else {
            panic!("expected GqaAttn");
        };
        assert_eq!(a4.q_proj.dims(), (16, 32));
        // KV replicated because n_kv (2) < world_size (4)
        assert_eq!(a4.k_proj.dims(), (32, 32));
        assert_eq!(a4.v_proj.dims(), (32, 32));
        assert_eq!(a4.o_proj.dims(), (32, 16));
        let Some(GenericFfnWeights::Dense(ref f4)) = layer_tp4.ffn else {
            panic!("expected Dense FFN");
        };
        assert_eq!(f4.up.dims(), (16, 32));
        assert_eq!(f4.down.dims(), (32, 16));

        let _ = fs::remove_dir_all(&tmp);
    }
}
