//! Backend-generic safetensors checkpoint loader parameterized over [`DeviceAllocator`].
//!
//! Eliminates per-backend and per-model safetensors parsing boilerplate across NVIDIA CUDA
//! (`CudaStream`), Apple Silicon Metal (`MetalDevice`), and CPU tests (`HostAllocator`).
//! Automatically detects `NVFP4`, `MXFP8`, `FP8`, `INT8`, and `BF16` linear weight layouts
//! from safetensors tensor suffixes and loads complete decoder layers driven by
//! [`siphon::DecoderArchSpec`] and [`siphon::WeightNameScheme`].

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::Dtype;
pub use siphon::WeightNameScheme;
use siphon::{
    Checkpoint, DecoderArchSpec, FfnSpec, MixerSpec, MuseGlimmerConfig, MuseGlimmerDflashConfig,
    NormKind, NormSpec, QkNormSpec, TensorEntry,
};

use crate::{
    absvq::{ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, ABSVQ_4096_CB},
    linear_weights::{
        DeviceBuffer, DflashConvWeights, DflashLayerWeights, DflashLinear, GenericLayerWeights,
        LinearQuantFormat, LinearWeight, Nvfp4Linear, TargetLayerWeights,
    },
    mistral5_types::AbsVqCodebooks,
    nvfp4_host::{HostNvfp4Table, bf16_bits_to_f32, parse_bf16_bytes, parse_nvfp4_slices},
};

/// Backend-agnostic device memory allocator implemented for CUDA streams, Metal devices,
/// and host memory ([`HostAllocator`]).
pub trait DeviceAllocator {
    /// Device buffer handle produced by this allocator.
    type Buf: DeviceBuffer;

    /// Allocates a device buffer and uploads `bytes` into it.
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf>;

    /// Allocates a zero-initialized device buffer of `bytes` bytes.
    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf>;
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

/// Unified safetensors shard index wrapping [`Checkpoint`] with automatic prefix and
/// quantization-format detection.
#[derive(Debug)]
pub struct ShardIndex {
    ckpt: Checkpoint,
}

impl ShardIndex {
    /// Opens and memory-maps every `*.safetensors` shard in `dir`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            ckpt: Checkpoint::open(dir.as_ref())?,
        })
    }

    /// Wraps an already-opened [`Checkpoint`].
    #[must_use]
    pub const fn from_checkpoint(ckpt: Checkpoint) -> Self {
        Self { ckpt }
    }

    /// Borrows the underlying [`Checkpoint`].
    #[inline]
    #[must_use]
    pub const fn checkpoint(&self) -> &Checkpoint {
        &self.ckpt
    }

    /// Looks up exact tensor metadata by name.
    #[inline]
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.ckpt.get(name)
    }

    /// Returns `true` if tensor `name` exists in any shard.
    #[inline]
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.ckpt.get(name).is_some()
    }

    /// Borrows the raw mapped bytes of `entry`.
    #[inline]
    #[must_use]
    pub fn bytes(&self, entry: &TensorEntry) -> &[u8] {
        self.ckpt.bytes(entry)
    }

    /// Iterates over all indexed tensor `(name, entry)` pairs in sorted order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorEntry)> {
        self.ckpt.tensors()
    }

    /// Detects the leading text-model prefix (`"model.language_model."`,
    /// `"language_model.model."`, `"model."`, or `""`) from the indexed tensor names.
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
        } else {
            ""
        }
    }

    /// Detects the stored [`LinearQuantFormat`] for projection `base_name` (without `.weight`)
    /// by inspecting the tensor dtype and accompanying scale suffixes.
    #[must_use]
    pub fn detect_quant_format(&self, base_name: &str) -> Option<LinearQuantFormat> {
        let w_name = format!("{base_name}.weight");
        let entry = self.get(&w_name)?;

        // ModelOpt NVFP4: U8 packed nibbles + weight_scale + weight_scale_2.
        if entry.dtype == Dtype::U8
            && self.contains(&format!("{base_name}.weight_scale"))
            && self.contains(&format!("{base_name}.weight_scale_2"))
        {
            return Some(LinearQuantFormat::Nvfp4);
        }

        // FP8 / MXFP8: F8_E4M3 payload with scale suffix.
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

    /// Loads one generic dense decoder layer driven by `spec` and `scheme`.
    pub fn load_target_layer_weights(
        &self,
        spec: &DecoderArchSpec,
        scheme: &WeightNameScheme,
        layer_idx: usize,
    ) -> Result<GenericLayerWeights<A::Buf>> {
        load_target_layer_weights(self.index, self.alloc, spec, scheme, layer_idx)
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
        return alloc.upload_bytes(index.bytes(entry));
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
        let bytes = parse_bf16_bytes(index.checkpoint(), name, expected_shape)?;
        return alloc.upload_bytes(bytes);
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
    let raw = parse_nvfp4_slices(index.checkpoint(), base_name, out_dim, in_dim)?;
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
                q: alloc.upload_bytes(index.bytes(w_entry))?,
                s: alloc.upload_bytes(index.bytes(s_entry))?,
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
                q: alloc.upload_bytes(index.bytes(w_entry))?,
                s: alloc.upload_bytes(index.bytes(s_entry))?,
                out_dim,
                in_dim,
            })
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
            let s_name = find_existing_scale(index, base_name, &["weight_scale", "scale"])?;
            let s_entry = index.get(&s_name).expect("scale found");
            Ok(LinearWeight::Int8 {
                q: alloc.upload_bytes(index.bytes(w_entry))?,
                s: alloc.upload_bytes(index.bytes(s_entry))?,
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

/// Loads one dense decoder layer's weights onto `alloc`, driven declaratively by `spec` and
/// `scheme` (supporting Llama, Qwen 2/3, Gemma 2/3, Mistral, and Muse Glimmer in NVFP4/BF16/etc.).
#[expect(
    clippy::too_many_lines,
    reason = "loads all norms, optional QK-norms, attention projections, and SwiGLU/Relu2 FFN weights"
)]
pub fn load_target_layer_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    spec: &DecoderArchSpec,
    scheme: &WeightNameScheme,
    layer_idx: usize,
) -> Result<GenericLayerWeights<A::Buf>> {
    let layer = spec.layers.get(layer_idx).with_context(|| {
        format!(
            "layer index {layer_idx} out of bounds ({})",
            spec.layers.len()
        )
    })?;
    let h = spec.hidden;

    let (n_q, n_kv, head_dim, qk_norm_spec, output_gate) = match &layer.mixer {
        MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            qk_norm,
            output_gate,
            ..
        } => (*n_q, *n_kv, *head_dim, *qk_norm, *output_gate),
        other => bail!(
            "load_target_layer_weights only supports GqaAttn layers, layer {layer_idx} is {other:?}"
        ),
    };
    let (inter, is_swiglu) = match &layer.ffn {
        Some(FfnSpec::DenseSwiGlu { intermediate_size }) => (*intermediate_size, true),
        Some(FfnSpec::DenseRelu2 {
            intermediate_size, ..
        }) => (*intermediate_size, false),
        other => bail!(
            "load_target_layer_weights only supports DenseSwiGlu and DenseRelu2 FFNs, layer {layer_idx} is {other:?}"
        ),
    };

    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;

    let input_norm = load_bf16_vec(index, alloc, &scheme.input_norm_name(layer_idx), h)?;
    let post_attn_norm = load_bf16_vec(index, alloc, &scheme.post_attn_norm_name(layer_idx), h)?;
    let pre_ffn_norm = match scheme.pre_ffn_norm_name(layer_idx) {
        Some(name) if index.contains(&name) => Some(load_bf16_vec(index, alloc, &name, h)?),
        _ => None,
    };
    let post_ffn_norm = match scheme.post_ffn_norm_name(layer_idx) {
        Some(name) if index.contains(&name) => Some(load_bf16_vec(index, alloc, &name, h)?),
        _ => None,
    };

    let (q_norm, k_norm) = match qk_norm_spec {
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
            let qn_bytes = read_tensor_as_bf16_bytes(index, &qn_name, &[head_dim], offset)?;
            let kn_bytes = read_tensor_as_bf16_bytes(index, &kn_name, &[head_dim], offset)?;
            (
                Some(alloc.upload_bytes(&qn_bytes)?),
                Some(alloc.upload_bytes(&kn_bytes)?),
            )
        }
        _ => (None, None),
    };

    let q_proj = load_weight_matrix(index, alloc, &scheme.q_proj_name(layer_idx), q_w, h)?;
    let k_proj = load_weight_matrix(index, alloc, &scheme.k_proj_name(layer_idx), kv_w, h)?;
    let v_proj = load_weight_matrix(index, alloc, &scheme.v_proj_name(layer_idx), kv_w, h)?;
    let attn_gate_proj = if output_gate {
        let g_name = scheme
            .attn_gate_proj_name(layer_idx)
            .context("output_gate=true requires WeightNameScheme.attn_gate_proj")?;
        Some(load_weight_matrix(index, alloc, &g_name, q_w, h)?)
    } else {
        None
    };
    let o_proj = load_weight_matrix(index, alloc, &scheme.o_proj_name(layer_idx), h, q_w)?;
    let (mlp_gate, mlp_up) = if is_swiglu {
        (
            Some(load_weight_matrix(
                index,
                alloc,
                &scheme.gate_proj_name(layer_idx),
                inter,
                h,
            )?),
            load_weight_matrix(index, alloc, &scheme.up_proj_name(layer_idx), inter, h)?,
        )
    } else {
        let up_name = scheme.up_proj_name(layer_idx);
        let base = if index.contains(&format!("{up_name}.weight")) {
            up_name
        } else {
            scheme.gate_proj_name(layer_idx)
        };
        (None, load_weight_matrix(index, alloc, &base, inter, h)?)
    };
    let mlp_down = load_weight_matrix(index, alloc, &scheme.down_proj_name(layer_idx), h, inter)?;

    Ok(GenericLayerWeights {
        input_norm,
        post_attn_norm,
        pre_ffn_norm,
        post_ffn_norm,
        q_norm,
        k_norm,
        q_proj,
        k_proj,
        v_proj,
        attn_gate_proj,
        o_proj,
        mlp_gate,
        mlp_up,
        mlp_down,
    })
}

/// Loads all 52 Muse Glimmer 1.5 target decoder layers onto `alloc` (shared by CUDA & Metal).
pub fn load_muse_glimmer_target_layers<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &MuseGlimmerConfig,
) -> Result<Vec<TargetLayerWeights<A::Buf>>> {
    let scheme = WeightNameScheme::muse_glimmer().with_prefix(cfg.weight_prefix());
    let h = cfg.hidden_size;
    let q_w = cfg.num_attention_heads * cfg.head_dim;
    let kv_w = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let pre_ffn_name = scheme
            .pre_ffn_norm_name(l)
            .expect("muse_glimmer scheme sets pre_ffn_norm");
        let post_ffn_name = scheme
            .post_ffn_norm_name(l)
            .expect("muse_glimmer scheme sets post_ffn_norm");
        let gate_name = scheme
            .attn_gate_proj_name(l)
            .expect("muse_glimmer scheme sets attn_gate_proj");
        layers.push(TargetLayerWeights {
            input_norm: load_bf16_vec(index, alloc, &scheme.input_norm_name(l), h)?,
            post_attn_norm: load_bf16_vec(index, alloc, &scheme.post_attn_norm_name(l), h)?,
            pre_ffn_norm: load_bf16_vec(index, alloc, &pre_ffn_name, h)?,
            post_ffn_norm: load_bf16_vec(index, alloc, &post_ffn_name, h)?,
            q_proj: load_nvfp4_linear(index, alloc, &scheme.q_proj_name(l), q_w, h)?,
            k_proj: load_nvfp4_linear(index, alloc, &scheme.k_proj_name(l), kv_w, h)?,
            v_proj: load_nvfp4_linear(index, alloc, &scheme.v_proj_name(l), kv_w, h)?,
            gate_proj: load_nvfp4_linear(index, alloc, &gate_name, q_w, h)?,
            o_proj: load_nvfp4_linear(index, alloc, &scheme.o_proj_name(l), h, q_w)?,
            mlp_gate: load_nvfp4_linear(index, alloc, &scheme.gate_proj_name(l), inter, h)?,
            mlp_up: load_nvfp4_linear(index, alloc, &scheme.up_proj_name(l), inter, h)?,
            mlp_down: load_nvfp4_linear(index, alloc, &scheme.down_proj_name(l), h, inter)?,
        });
    }
    Ok(layers)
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

/// Uploads the four static AbsVQ codebooks onto `alloc` (shared by Mistral 5 CUDA & Metal).
pub(crate) fn load_absvq_codebooks<A: DeviceAllocator>(
    alloc: &A,
) -> Result<AbsVqCodebooks<A::Buf>> {
    Ok(AbsVqCodebooks {
        k4d_256: alloc.upload_bytes(ABSVQ_4D256_CB)?,
        k8d_256: alloc.upload_bytes(ABSVQ_256_CB)?,
        k8d_16: alloc.upload_bytes(ABSVQ_8D16_CB)?,
        k8d_4096: alloc.upload_bytes(ABSVQ_4096_CB)?,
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
            Some(LinearQuantFormat::Nvfp4) => Ok(Self::Nvfp4(HostNvfp4Table::load(
                index.checkpoint(),
                base_name,
                vocab_size,
                hidden_size,
            )?)),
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
        assert_eq!(layer.q_proj.format(), LinearQuantFormat::Nvfp4);
        assert_eq!(layer.q_proj.dims(), (q_w, h));
        assert_eq!(layer.k_proj.format(), LinearQuantFormat::Bf16);
        assert_eq!(layer.k_proj.dims(), (kv_w, h));
        assert!(layer.q_norm.is_some());
        assert!(layer.k_norm.is_some());
        assert!(layer.attn_gate_proj.is_none());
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
}
