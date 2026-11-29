//! Device copies of the checkpoint's text-model weights.
//!
//! Tensor names are the checkpoint's own (`model.llm.*`). The conversions mirror
//! MLX-LM's `sanitize` in `models/inkling2/checkpoint.py`:
//! - the router weight and the dynamic convolutions' static weights are widened from
//!   BF16 to F32. The message gates' forget and gain weights stay BF16: MLX widens them
//!   too, but the kernel widens each weight exactly as it reads it, which halves the bytes;
//! - the NVFP4 global scale of each expert is `amax * 6 * 448 / denominator`;
//! - the loop-message queries are reordered to query, key, value, MLP per looped layer.
//!
//! The depthwise convolution weights need no transpose: the checkpoint's `[dims, 1, 4]`
//! and MLX's `[dims, 4, 1]` have the same bytes.
//!
//! [`Weights::quantize_fp8`] adds FP8 copies of the large matrices decode reads, and of the
//! message gates, for [`WeightFormat::Fp8`]; the BF16 originals stay for prefill, except
//! the LM head's, which moves to mapped host memory.
//!
//! The embedding table lives in mapped host memory ([`HostMapped`]): kernels gather only
//! the rows of the tokens they embed, over PCIe, so it takes no device memory.

use std::sync::Arc;

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr};
use half::bf16;
use safetensors::Dtype;
use siphon::{Checkpoint, TextConfig};

use crate::{
    Gpu,
    gpu::{HostMapped, ScratchPool, ScratchSlice, copy_uva_async},
    ops::{
        experts::Experts,
        linear::Prefetch,
        linear_fp8::{Fp8Matrix, LinearFp8, Mxfp8Matrix},
        linear_nvfp4::{LinearNvfp4, Nvfp4Matrix},
    },
};

pub mod dflash;
pub mod dflash2;
pub mod draft;

/// Largest E2M1 value, from MLX-LM's `sanitize`.
const NVFP4_E2M1_MAX: f32 = 6.0;
/// Largest E4M3 value, from MLX-LM's `sanitize`.
const NVFP4_E4M3_MAX: f32 = 448.0;

/// The loaded Inkling 2 Mini text-model tensors used by the CUDA runner.
#[derive(Debug)]
pub struct Weights {
    /// `[vocab, hidden]`, in mapped host memory.
    pub embed: HostMapped<bf16>,
    /// BF16 RMS-normalization weights applied to the token embedding.
    pub embed_norm: CudaSlice<bf16>,
    /// One set of tensors per checkpoint layer, in layer order.
    pub layers: Vec<LayerWeights>,
    /// Query of the final depth attention, F32 `[hidden]`.
    pub final_query: CudaSlice<f32>,
    /// BF16 RMS-normalization weights applied before the language-model head.
    pub norm: CudaSlice<bf16>,
    /// `[vocab, hidden]`: on the device, or after [`Weights::quantize_fp8`] in mapped host
    /// memory, where only the bundled draft's load and its shortlist read it.
    pub lm_head: Table,
    /// Per looped layer, F32 `[4, hidden]`: the query, key, value and MLP message queries.
    pub message_queries: Vec<CudaSlice<f32>>,
    /// FP8 copy of `lm_head`, after [`Weights::quantize_fp8`] or [`Weights::quantize_lm_head`],
    /// which every LM-head product then reads (unless `lm_head_nvfp4` is set).
    pub lm_head_fp8: Option<Fp8Matrix>,
    /// NVFP4 copy of `lm_head` (opt-in `--lm-head nvfp4`, ~261 MB vs 463 MB FP8).
    pub lm_head_nvfp4: Option<Nvfp4Matrix>,
    /// Optional override for the LM head's format (`None` follows [`WeightFormat`]).
    pub lm_head_format: Option<LmHeadFormat>,
    /// The output projection's format in [`Weights::quantize_fp8`].
    pub output: OutputProjection,
}

/// A BF16 tensor in device memory or in mapped host memory.
#[derive(Debug)]
pub enum Table {
    /// A tensor allocated on the CUDA device.
    Device(CudaSlice<bf16>),
    /// A tensor in page-locked, device-mapped host memory.
    Host(HostMapped<bf16>),
}

impl Table {
    /// The tensor as a device slice: its device memory or its mapped host address.
    #[must_use]
    pub fn slice(&self) -> &CudaSlice<bf16> {
        match self {
            Self::Device(t) => t,
            Self::Host(t) => t.slice(),
        }
    }

    /// Whether kernels read it over PCIe.
    #[must_use]
    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host(_))
    }
}

pub use siphon::{
    LmHeadFormat, Mxfp8ExpertFormat, Nvfp4ScaleFormat, OutputProjection, WeightFormat,
};

/// Options for [`Weights::load_with_options`]: streaming layer-by-layer quantization that
/// drops unused BF16 weights as each layer is quantized and loads quantized LM heads
/// directly from mapped host memory to avoid startup VRAM spikes.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadOptions {
    /// Format of the main model's dense decode weights.
    pub weights: WeightFormat,
    /// Format of the attention output projections when loading FP8 weights.
    pub output: OutputProjection,
    /// Override for the language-model head. `None` follows the main model's weight format.
    pub lm_head: Option<LmHeadFormat>,
    /// When true under [`WeightFormat::Fp8`], every path reads the FP8 attention input
    /// projections and message-gate `down` projections (and `W_o` when its quantized copy
    /// covers prefill too), so their BF16 originals are dropped per layer right after
    /// quantization.
    pub prefill_dense_fp8: bool,
    /// Storage format of NVFP4 expert block scales (`8bit` E4M3 or `4bit` per-row offsets).
    pub nvfp4_scales: Nvfp4ScaleFormat,
    /// Storage format of MXFP8 expert layers (`mxfp8`, `mxfp6`, or load-time `nvfp4`).
    pub mxfp8_experts: Mxfp8ExpertFormat,
    /// Number of decoder layers whose routed MoE expert weights and scales are offloaded to
    /// device-mapped host RAM (`0` = all experts on GPU). Selection order follows
    /// [`siphon::memory::offload_expert_layer_order`].
    pub offload_experts: usize,
}

/// All device tensors used by one checkpoint decoder layer.
#[derive(Debug)]
pub struct LayerWeights {
    /// Depth-attention queries for the attention input, F32 `[1 or 3, hidden]`.
    /// Layer 0 has none.
    pub attention_query: Option<CudaSlice<f32>>,
    /// Depth-attention query for the MLP input, F32 `[hidden]`.
    pub mlp_query: CudaSlice<f32>,
    /// Normalization weights for the attention inputs.
    pub input_norms: InputNorms,
    /// Attention projections and auxiliary tensors.
    pub attention: AttentionWeights,
    /// Depthwise conv weights `[hidden, 4]`.
    pub post_attention_conv: CudaSlice<bf16>,
    /// Depthwise convolution weights applied after the experts, `[hidden, kernel]`.
    pub post_mlp_conv: CudaSlice<bf16>,
    /// RMS-normalization weights for the MLP input, `[hidden]`.
    pub mlp_norm: CudaSlice<bf16>,
    /// F32 `[experts, hidden]`.
    pub router: CudaSlice<f32>,
    /// F32 `[experts]`.
    pub router_bias: CudaSlice<f32>,
    /// Packed expert parameters and their quantization scales.
    pub experts: ExpertWeights,
    /// Query, key, value and MLP gates, present on looped layers.
    pub message_gates: Option<[MessageGateWeights; 4]>,
    /// FP8 copies of the attention projections for decode, after
    /// [`Weights::quantize_fp8`].
    pub fp8: Option<Fp8Projections>,
    /// MXFP8 block-32 copy of `attention.o` (`W_o`), allocated lazily when opt-in
    /// `--prefill-dense fp8` is enabled.
    pub mxfp8_o: Option<Mxfp8Matrix>,
}

/// FP8 copies of one layer's attention projections.
#[derive(Debug)]
pub struct Fp8Projections {
    /// The input projections, in the order of [`AttentionWeights::input_projections`].
    pub inputs: Vec<Fp8Matrix>,
    /// The output projection with [`OutputProjection::Fp8`]; decode reads the BF16 weights
    /// otherwise.
    pub o: Option<Fp8Matrix>,
}

/// The RMS-normalization weights for a layer's query, key, and value inputs.
#[derive(Debug)]
pub enum InputNorms {
    /// Sliding layers normalize one input for queries, keys and values.
    Shared(CudaSlice<bf16>),
    /// Global layers normalize three separate inputs.
    Separate {
        /// Weights for query inputs.
        q: CudaSlice<bf16>,
        /// Weights for key inputs.
        k: CudaSlice<bf16>,
        /// Weights for value inputs.
        v: CudaSlice<bf16>,
    },
}

/// BF16 attention projections and parameters for one layer.
///
/// Optional BF16 projections can be released after quantized copies cover all passes.
#[derive(Debug)]
pub struct AttentionWeights {
    /// Query projection.
    pub q: Option<CudaSlice<bf16>>,
    /// Key projection.
    pub k: Option<CudaSlice<bf16>>,
    /// Value projection.
    pub v: Option<CudaSlice<bf16>>,
    /// Relative-feature projection `[heads * d_rel, hidden]`.
    pub r: Option<CudaSlice<bf16>>,
    /// Output projection from query-head space back to the hidden width.
    pub o: Option<CudaSlice<bf16>>,
    /// Projection for the elementwise attention output gate.
    pub gate: Option<CudaSlice<bf16>>,
    /// Projection for the per-head sink logits.
    pub sink: Option<CudaSlice<bf16>>,
    /// `[heads, head_dim]`.
    pub q_clip_scale: CudaSlice<bf16>,
    /// `[heads, d_rel]`.
    pub rel_clip_scale: CudaSlice<bf16>,
    /// `[d_rel, rel_extent]`.
    pub rel_table: CudaSlice<bf16>,
    /// Transposed `[rel_extent, d_rel]` copy of [`Self::rel_table`] for fused prefill bias.
    pub rel_table_t: CudaSlice<bf16>,
    /// Convolution weights for keys and values before they are cached.
    pub kv_conv: KvConv,
}

/// Short-convolution weights used to process keys and values before caching.
#[derive(Debug)]
pub enum KvConv {
    /// Sliding layers: depthwise conv weights `[kv_dims, 4]` for keys and values.
    Static {
        /// Static BF16 kernel for keys.
        k: CudaSlice<bf16>,
        /// Static BF16 kernel for values.
        v: CudaSlice<bf16>,
    },
    /// Global layers: F32 static weights `[4, kv_dims]` plus a BF16 projection
    /// `[kv_heads * 4, hidden]` to per-token weights, for keys and values (dropped when
    /// FP8 copies cover every path).
    Dynamic {
        /// Static F32 component of the key convolution.
        k_static: CudaSlice<f32>,
        /// BF16 projection for token-dependent key weights, when retained.
        k_proj: Option<CudaSlice<bf16>>,
        /// Static F32 component of the value convolution.
        v_static: CudaSlice<f32>,
        /// BF16 projection for token-dependent value weights, when retained.
        v_proj: Option<CudaSlice<bf16>>,
    },
}

/// A raw byte tensor stored in GPU device memory, device-mapped host RAM, or split across both.
#[derive(Debug)]
pub enum ExpertBuf {
    /// All experts allocated in GPU device memory.
    Device(CudaSlice<u8>),
    /// All experts allocated in page-locked, device-mapped host memory (read over PCIe).
    Host(HostMapped<u8>),
    /// Hot experts `0..gpu_experts` in GPU device memory and cold experts `gpu_experts..128`
    /// in page-locked, device-mapped host memory.
    Split {
        /// Hot experts resident on GPU.
        device: CudaSlice<u8>,
        /// Cold experts in mapped host RAM.
        host: HostMapped<u8>,
    },
}

impl ExpertBuf {
    /// Device slice when all experts live in a single buffer (`Device` or `Host`).
    ///
    /// # Panics
    ///
    /// Panics if called on a [`Self::Split`] buffer; use [`Self::device_slice`] and
    /// [`Self::host_slice`] on split buffers.
    #[must_use]
    pub fn slice(&self) -> &CudaSlice<u8> {
        match self {
            Self::Device(buf) => buf,
            Self::Host(buf) => buf.slice(),
            Self::Split { .. } => panic!("ExpertBuf::slice called on a split buffer"),
        }
    }

    /// GPU-resident part (`Some` for `Device` and `Split`, `None` for `Host`).
    #[must_use]
    pub fn device_slice(&self) -> Option<&CudaSlice<u8>> {
        match self {
            Self::Device(buf) | Self::Split { device: buf, .. } => Some(buf),
            Self::Host(_) => None,
        }
    }

    /// Host-mapped part (`Some` for `Host` and `Split`, `None` for `Device`).
    #[must_use]
    pub fn host_slice(&self) -> Option<&CudaSlice<u8>> {
        match self {
            Self::Device(_) => None,
            Self::Host(buf) | Self::Split { host: buf, .. } => Some(buf.slice()),
        }
    }

    /// Total length of the tensor in bytes across device and host buffers.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Device(buf) => buf.len(),
            Self::Host(buf) => buf.slice().len(),
            Self::Split { device, host } => device.len() + host.slice().len(),
        }
    }

    /// Whether the tensor has zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether any experts in this tensor live in mapped host RAM (read over PCIe).
    #[must_use]
    pub fn is_host(&self) -> bool {
        matches!(self, Self::Host(_) | Self::Split { .. })
    }
}

/// One layer's 128 experts as raw checkpoint bytes (in device memory, mapped host RAM, or split).
#[derive(Debug)]
pub struct ExpertWeights {
    /// Encoding of the packed weights and their block scales.
    pub format: ExpertFormat,
    /// Number of hot experts `0..gpu_experts` resident in GPU VRAM (`128` = all GPU,
    /// `0` = all HostMapped, `1..127` = hot/cold split).
    pub gpu_experts: usize,
    /// Gate and up rows interleaved, `[experts, 2 * width, hidden]` in the packed format.
    pub w13: ExpertBuf,
    /// Encoded block scales for the interleaved gate and up projections.
    pub w13_scale: ExpertBuf,
    /// `[experts, hidden, width]` in the packed format.
    pub w2: ExpertBuf,
    /// Encoded block scales for the down projection.
    pub w2_scale: ExpertBuf,
}

impl ExpertWeights {
    /// Whether any of this layer's routed experts are offloaded to device-mapped host RAM.
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.w13.is_host()
    }

    /// Whether this layer is partially split between GPU-resident hot experts and host-mapped
    /// cold experts (`0 < gpu_experts < total_experts`).
    #[must_use]
    pub fn is_split(&self) -> bool {
        matches!(self.w13, ExpertBuf::Split { .. })
    }
}

/// The checkpoint's expert weight encoding and any NVFP4 scaling metadata.
#[derive(Debug)]
pub enum ExpertFormat {
    /// E2M1 pairs per byte, E4M3 scales per 16 values (or packed 4-bit offsets from per-row
    /// `*_scale_base`), and an F32 global scale per expert.
    Nvfp4 {
        /// F32 per-expert global scales for the gate and up projections.
        w13_global_scale: CudaSlice<f32>,
        /// F32 per-expert global scales for the down projection.
        w2_global_scale: CudaSlice<f32>,
        /// Row bases for offset-encoded gate and up block scales, when packed.
        w13_scale_base: Option<CudaSlice<u8>>,
        /// Row bases for offset-encoded down-projection block scales, when packed.
        w2_scale_base: Option<CudaSlice<u8>>,
    },
    /// E4M3 values with E8M0 scales per 32 values.
    Mxfp8,
    /// Two-plane MXFP6 E2M3: `w13` / `w2` hold `lo4` (`k/2`), `w13_hi2` / `w2_hi2` hold
    /// packed 2-bit exponents (`k/4`), and `w13_scale` / `w2_scale` hold UE8M0 scales (`k/32`).
    Mxfp6 {
        /// Packed 2-bit exponent plane for `w13` (`[experts, 2 * width, hidden / 4]`).
        w13_hi2: ExpertBuf,
        /// Packed 2-bit exponent plane for `w2` (`[experts, hidden, width / 4]`).
        w2_hi2: ExpertBuf,
    },
}

/// Projections for one of the repeated core's recurrent message gates.
#[derive(Debug)]
pub struct MessageGateWeights {
    /// `[rank, 2 * hidden]`, dropped when FP8 copies cover every path.
    pub down: Option<CudaSlice<bf16>>,
    /// `[hidden, rank]`, multiplied with an F32 input.
    pub forget: CudaSlice<bf16>,
    /// `[hidden, rank]`, multiplied with an F32 input.
    pub gain: CudaSlice<bf16>,
    /// FP8 copies of `down`, `forget` and `gain` for decode, after
    /// [`Weights::quantize_fp8`].
    pub fp8: Option<[Fp8Matrix; 3]>,
}

/// Reads tensors from the checkpoint and uploads them.
struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    stream: &'a Arc<CudaStream>,
}

impl Loader<'_> {
    fn entry(&self, name: &str, shape: &[usize]) -> anyhow::Result<(Dtype, &[u8])> {
        let entry = self
            .checkpoint
            .get(name)
            .with_context(|| format!("{name} missing from the checkpoint"))?;
        ensure!(
            entry.shape == shape,
            "{name} has shape {:?}, expected {shape:?}",
            entry.shape
        );
        Ok((entry.dtype, self.checkpoint.bytes(entry)))
    }

    fn upload<T: DeviceRepr>(&self, name: &str, values: &[T]) -> anyhow::Result<CudaSlice<T>> {
        self.stream
            .clone_htod(values)
            .with_context(|| format!("uploading {name}"))
    }

    fn bf16(&self, name: &str, shape: &[usize]) -> anyhow::Result<CudaSlice<bf16>> {
        let values = self.bf16_host(name, shape)?;
        self.upload(name, &values)
    }

    fn bf16_scratch<'p>(
        &self,
        scratch: &'p ScratchPool,
        name: &str,
        shape: &[usize],
    ) -> anyhow::Result<ScratchSlice<'p, bf16>> {
        let values = self.bf16_host(name, shape)?;
        scratch
            .clone_htod(&values)
            .with_context(|| format!("uploading {name} to scratch pool"))
    }

    fn bf16_host(&self, name: &str, shape: &[usize]) -> anyhow::Result<Vec<bf16>> {
        let (dtype, bytes) = self.entry(name, shape)?;
        ensure!(dtype == Dtype::BF16, "{name} is {dtype:?}, expected BF16");
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b))
            .collect())
    }

    /// A BF16 tensor in mapped host memory.
    fn bf16_mapped(&self, name: &str, shape: &[usize]) -> anyhow::Result<HostMapped<bf16>> {
        let values = self.bf16_host(name, shape)?;
        HostMapped::new(self.stream, &values).with_context(|| format!("mapping {name}"))
    }

    /// Loads an F32 tensor, widening it first if the checkpoint stores BF16.
    fn f32(&self, name: &str, shape: &[usize]) -> anyhow::Result<CudaSlice<f32>> {
        let values = self.f32_host(name, shape)?;
        self.upload(name, &values)
    }

    fn f32_host(&self, name: &str, shape: &[usize]) -> anyhow::Result<Vec<f32>> {
        let (dtype, bytes) = self.entry(name, shape)?;
        Ok(match dtype {
            Dtype::F32 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::BF16 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect(),
            other => bail!("{name} is {other:?}, expected F32 or BF16"),
        })
    }

    fn raw(&self, name: &str, dtype: Dtype, shape: &[usize]) -> anyhow::Result<CudaSlice<u8>> {
        let (found, bytes) = self.entry(name, shape)?;
        ensure!(found == dtype, "{name} is {found:?}, expected {dtype:?}");
        self.upload(name, bytes)
    }

    fn raw_scratch<'p>(
        &self,
        scratch: &'p ScratchPool,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
    ) -> anyhow::Result<ScratchSlice<'p, u8>> {
        let (found, bytes) = self.entry(name, shape)?;
        ensure!(found == dtype, "{name} is {found:?}, expected {dtype:?}");
        scratch
            .clone_htod(bytes)
            .with_context(|| format!("uploading {name} to scratch pool"))
    }
}

/// Streaming load-time quantization context that routes temporary source buffers through
/// [`ScratchPool`] so permanent tensors pack densely in the default CUDA memory pool.
struct StreamingContext<'a> {
    scratch: &'a ScratchPool,
    options: LoadOptions,
    linear_fp8: Option<&'a LinearFp8>,
    experts: Option<&'a Experts>,
    release_inputs: bool,
    release_o: bool,
    need_mxfp8_o: bool,
}

impl Weights {
    /// Uploads every text-model weight but the embedding table, which goes to mapped host
    /// memory. Takes about 18 GB of device memory.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or incompatible checkpoint tensors, or if
    /// CUDA cannot allocate or upload a buffer.
    pub fn load(
        checkpoint: &Checkpoint,
        config: &TextConfig,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<Self> {
        let loader = Loader { checkpoint, stream };
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let layers = (0..config.num_hidden_layers)
            .map(|layer| {
                LayerWeights::load(&loader, config, layer, None)
                    .with_context(|| format!("loading layer {layer}"))
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            embed: loader.bf16_mapped("model.llm.embed.weight", &[vocab, hidden])?,
            embed_norm: loader.bf16("model.llm.embed_norm.weight", &[hidden])?,
            layers,
            final_query: loader.f32("model.llm.attn_res.output_query", &[hidden])?,
            norm: loader.bf16("model.llm.norm.weight", &[hidden])?,
            lm_head: Table::Device(loader.bf16("model.llm.unembed.weight", &[vocab, hidden])?),
            message_queries: load_message_queries(&loader, config)?,
            lm_head_fp8: None,
            lm_head_nvfp4: None,
            lm_head_format: None,
            output: OutputProjection::default(),
        })
    }

    /// Loads the checkpoint with streaming per-layer quantization according to `options`:
    ///
    /// - Under [`WeightFormat::Fp8`], quantizes each layer's attention projections and
    ///   message gates right after uploading that layer; when `options.prefill_dense_fp8`
    ///   is also set, immediately drops the BF16 attention input projections, message-gate
    ///   `down` projections, and (when its quantized copy covers prefill too) `attention.o`
    ///   before moving to the next layer so peak VRAM stays near the final footprint.
    /// - Whenever the effective LM head format is `Fp8` or `Nvfp4`, loads
    ///   `model.llm.unembed.weight` directly into mapped host memory and quantizes from
    ///   there, avoiding the 885 MiB BF16 LM-head device peak.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or incompatible checkpoint tensors, or if CUDA
    /// cannot load a kernel, allocate memory, upload weights, or quantize them.
    pub fn load_with_options(
        checkpoint: &Checkpoint,
        config: &TextConfig,
        gpu: &Gpu,
        options: LoadOptions,
    ) -> anyhow::Result<Self> {
        let stream = gpu.stream();
        let loader = Loader { checkpoint, stream };
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let effective_lm_head = options.lm_head.unwrap_or(match options.weights {
            WeightFormat::Bf16 => LmHeadFormat::Bf16,
            WeightFormat::Fp8 => LmHeadFormat::Fp8,
        });
        let linear_fp8 = (options.weights == WeightFormat::Fp8
            || effective_lm_head == LmHeadFormat::Fp8)
            .then(|| LinearFp8::load(gpu.context()))
            .transpose()?;
        let linear_nvfp4 = (effective_lm_head == LmHeadFormat::Nvfp4)
            .then(|| LinearNvfp4::load(gpu.context()))
            .transpose()?;
        let experts_ops = (options.nvfp4_scales == Nvfp4ScaleFormat::Offset4
            || options.mxfp8_experts != Mxfp8ExpertFormat::Mxfp8)
            .then(|| Experts::load(gpu.context()))
            .transpose()?;
        let release_inputs = options.weights == WeightFormat::Fp8 && options.prefill_dense_fp8;
        let release_o = release_inputs
            && matches!(
                options.output,
                OutputProjection::Fp8 | OutputProjection::Mxfp8
            );
        let need_mxfp8_o = options.weights == WeightFormat::Fp8
            && (options.output == OutputProjection::Mxfp8 || options.prefill_dense_fp8);

        // Route all short-lived BF16/MXFP8/8-bit-scale source buffers through an ephemeral
        // CUDA memory pool so permanent tensors pack densely in the default pool without
        // leaving freed holes inside 32 MiB slabs. Destroy the scratch pool right after
        // the layer loop so 100% of its slabs return to the driver before LM-head/KV allocs.
        let layers = {
            let scratch = ScratchPool::new(stream)?;
            let streaming = StreamingContext {
                scratch: &scratch,
                options,
                linear_fp8: (options.weights == WeightFormat::Fp8)
                    .then_some(linear_fp8.as_ref())
                    .flatten(),
                experts: experts_ops.as_ref(),
                release_inputs,
                release_o,
                need_mxfp8_o,
            };
            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for layer_idx in 0..config.num_hidden_layers {
                let layer = LayerWeights::load(&loader, config, layer_idx, Some(&streaming))
                    .with_context(|| format!("loading layer {layer_idx}"))?;
                layers.push(layer);
            }
            layers
        };

        let (lm_head, lm_head_fp8, lm_head_nvfp4) = match effective_lm_head {
            LmHeadFormat::Bf16 => (
                Table::Device(loader.bf16("model.llm.unembed.weight", &[vocab, hidden])?),
                None,
                None,
            ),
            LmHeadFormat::Fp8 => {
                let mapped = loader.bf16_mapped("model.llm.unembed.weight", &[vocab, hidden])?;
                let linear = linear_fp8.as_ref().context("LinearFp8 missing")?;
                let fp8 = linear.quantize(stream, mapped.slice(), vocab, hidden)?;
                (Table::Host(mapped), Some(fp8), None)
            }
            LmHeadFormat::Nvfp4 => {
                let mapped = loader.bf16_mapped("model.llm.unembed.weight", &[vocab, hidden])?;
                let linear = linear_nvfp4.as_ref().context("LinearNvfp4 missing")?;
                let nvfp4 = linear.quantize(stream, mapped.slice(), vocab, hidden)?;
                (Table::Host(mapped), None, Some(nvfp4))
            }
        };

        let weights = Self {
            embed: loader.bf16_mapped("model.llm.embed.weight", &[vocab, hidden])?,
            embed_norm: loader.bf16("model.llm.embed_norm.weight", &[hidden])?,
            layers,
            final_query: loader.f32("model.llm.attn_res.output_query", &[hidden])?,
            norm: loader.bf16("model.llm.norm.weight", &[hidden])?,
            lm_head,
            message_queries: load_message_queries(&loader, config)?,
            lm_head_fp8,
            lm_head_nvfp4,
            lm_head_format: options.lm_head,
            output: options.output,
        };
        stream.synchronize()?;
        if release_inputs
            || effective_lm_head != LmHeadFormat::Bf16
            || options.nvfp4_scales == Nvfp4ScaleFormat::Offset4
            || options.mxfp8_experts != Mxfp8ExpertFormat::Mxfp8
        {
            gpu.trim_mem_pool()?;
        }
        Ok(weights)
    }

    /// Whether every layer still retains its BF16 attention input projections and
    /// message-gate `down` projections.
    #[must_use]
    pub fn has_bf16_inputs(&self) -> bool {
        self.layers.iter().all(|l| {
            l.attention.has_bf16_inputs()
                && l.message_gates.iter().flatten().all(|g| g.down.is_some())
        })
    }

    /// Whether every layer still retains its BF16 attention output projection `W_o`.
    #[must_use]
    pub fn has_bf16_output(&self) -> bool {
        self.layers.iter().all(|l| l.attention.o.is_some())
    }

    /// Whether any decoder layer has its routed MoE experts offloaded to mapped host RAM.
    #[must_use]
    pub fn has_offloaded_experts(&self) -> bool {
        self.layers.iter().any(|l| l.experts.is_host())
    }

    /// Whether any decoder layer has a partial hot/cold expert split (`0 < gpu_experts < 128`).
    #[must_use]
    pub fn has_split_offloaded_experts(&self) -> bool {
        self.layers.iter().any(|l| l.experts.is_split())
    }

    /// Rebalances every partially-offloaded (`Split`) layer in place so the top `gpu_experts`
    /// experts by `counts[layer]` reside in GPU VRAM and the coldest experts reside in mapped
    /// host RAM, keeping router weights, router bias, global scales, and 4-bit scale bases
    /// aligned. Returns the total number of experts promoted from host to GPU.
    ///
    /// Because all swaps occur in place inside existing allocations, VRAM footprint does not
    /// grow and any already-captured CUDA graph pointers remain valid.
    ///
    /// # Errors
    ///
    /// Returns an error if a CUDA allocation or UVA copy fails.
    #[expect(
        clippy::too_many_lines,
        reason = "swaps expert payloads, scales, and router metadata in place across all formats"
    )]
    pub fn rebalance_offloaded_experts(
        &mut self,
        stream: &Arc<CudaStream>,
        counts: &[[u32; 128]],
    ) -> anyhow::Result<usize> {
        let mut max_elem_bytes = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if !layer.experts.is_split() {
                continue;
            }
            if counts
                .get(layer_idx)
                .is_none_or(|c| c.iter().all(|&v| v == 0))
            {
                continue;
            }
            max_elem_bytes = max_elem_bytes
                .max(layer.experts.w13.len() / 128)
                .max(layer.experts.w2.len() / 128);
        }
        if max_elem_bytes == 0 {
            return Ok(0);
        }

        let scratch = ScratchPool::new(stream)?;
        let mut tmp_u8 = scratch.alloc_zeros::<u8>(max_elem_bytes)?;
        let hidden = self.embed_norm.len();
        let mut tmp_f32 = scratch.alloc_zeros::<f32>(hidden)?;
        let mut promoted_total = 0usize;

        let swap_buf = |stream: &Arc<CudaStream>,
                        buf: &mut ExpertBuf,
                        tmp: &mut ScratchSlice<'_, u8>,
                        gpu_e: usize,
                        h: usize,
                        c: usize|
         -> anyhow::Result<()> {
            let ExpertBuf::Split { device, host } = buf else {
                bail!("expected Split expert buffer during rebalance");
            };
            let per_e = device.len() / gpu_e;
            let host_idx = c - gpu_e;
            let mut t = tmp.slice_mut(..per_e);
            copy_uva_async(stream, &device.slice(h * per_e..(h + 1) * per_e), &mut t)?;
            copy_uva_async(
                stream,
                &host.slice().slice(host_idx * per_e..(host_idx + 1) * per_e),
                &mut device.slice_mut(h * per_e..(h + 1) * per_e),
            )?;
            copy_uva_async(
                stream,
                &t,
                &mut host
                    .slice_mut()
                    .slice_mut(host_idx * per_e..(host_idx + 1) * per_e),
            )?;
            Ok(())
        };

        let swap_gpu_chunks = |stream: &Arc<CudaStream>,
                               buf: &mut CudaSlice<u8>,
                               tmp: &mut ScratchSlice<'_, u8>,
                               per_e: usize,
                               h: usize,
                               c: usize|
         -> anyhow::Result<()> {
            let mut t = tmp.slice_mut(..per_e);
            copy_uva_async(stream, &buf.slice(h * per_e..(h + 1) * per_e), &mut t)?;
            let mut tmp2 = scratch.alloc_zeros::<u8>(per_e)?;
            copy_uva_async(stream, &buf.slice(c * per_e..(c + 1) * per_e), &mut tmp2)?;
            copy_uva_async(
                stream,
                &tmp2,
                &mut buf.slice_mut(h * per_e..(h + 1) * per_e),
            )?;
            copy_uva_async(stream, &t, &mut buf.slice_mut(c * per_e..(c + 1) * per_e))?;
            Ok(())
        };

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let g = layer.experts.gpu_experts;
            if !layer.experts.is_split() || g == 0 || g >= 128 {
                continue;
            }
            let Some(layer_counts) = counts.get(layer_idx) else {
                continue;
            };
            if layer_counts.iter().all(|&v| v == 0) {
                continue;
            }
            let mut order: [usize; 128] = std::array::from_fn(|i| i);
            // Sort by activation count descending; tie-break by keeping already-GPU experts first
            // so equal-count experts never swap unnecessarily.
            order.sort_by(|&a, &b| {
                layer_counts[b]
                    .cmp(&layer_counts[a])
                    .then_with(|| (a >= g).cmp(&(b >= g)))
                    .then_with(|| a.cmp(&b))
            });
            let mut is_hot = [false; 128];
            for &e in &order[..g] {
                is_hot[e] = true;
            }
            let evict: Vec<usize> = (0..g).filter(|&e| !is_hot[e]).collect();
            let promote: Vec<usize> = (g..128).filter(|&e| is_hot[e]).collect();
            ensure!(
                evict.len() == promote.len(),
                "rebalance swap count mismatch"
            );
            if evict.is_empty() {
                continue;
            }
            // Swap small F32 host-copied metadata (`router_bias`, `global_scale`) in one batch
            // and swap larger GPU/Host expert tensors via async UVA copies.
            let mut bias_host = stream.clone_dtoh(&layer.router_bias)?;
            let mut g13_g2_host = match &layer.experts.format {
                ExpertFormat::Nvfp4 {
                    w13_global_scale,
                    w2_global_scale,
                    ..
                } => Some((
                    stream.clone_dtoh(w13_global_scale)?,
                    stream.clone_dtoh(w2_global_scale)?,
                )),
                ExpertFormat::Mxfp8 | ExpertFormat::Mxfp6 { .. } => None,
            };
            let mut tmp_router_c = scratch.alloc_zeros::<f32>(hidden)?;
            for (&h, &c) in evict.iter().zip(&promote) {
                swap_buf(stream, &mut layer.experts.w13, &mut tmp_u8, g, h, c)?;
                swap_buf(stream, &mut layer.experts.w13_scale, &mut tmp_u8, g, h, c)?;
                swap_buf(stream, &mut layer.experts.w2, &mut tmp_u8, g, h, c)?;
                swap_buf(stream, &mut layer.experts.w2_scale, &mut tmp_u8, g, h, c)?;
                match &mut layer.experts.format {
                    ExpertFormat::Mxfp6 { w13_hi2, w2_hi2 } => {
                        swap_buf(stream, w13_hi2, &mut tmp_u8, g, h, c)?;
                        swap_buf(stream, w2_hi2, &mut tmp_u8, g, h, c)?;
                    }
                    ExpertFormat::Nvfp4 {
                        w13_scale_base,
                        w2_scale_base,
                        ..
                    } => {
                        if let Some(b13) = w13_scale_base.as_mut() {
                            let per_e = b13.len() / 128;
                            swap_gpu_chunks(stream, b13, &mut tmp_u8, per_e, h, c)?;
                        }
                        if let Some(b2) = w2_scale_base.as_mut() {
                            let per_e = b2.len() / 128;
                            swap_gpu_chunks(stream, b2, &mut tmp_u8, per_e, h, c)?;
                        }
                    }
                    ExpertFormat::Mxfp8 => {}
                }
                // Swap `router` rows `h` and `c` (`[128, hidden]` F32).
                copy_uva_async(
                    stream,
                    &layer.router.slice(h * hidden..(h + 1) * hidden),
                    &mut tmp_f32,
                )?;
                copy_uva_async(
                    stream,
                    &layer.router.slice(c * hidden..(c + 1) * hidden),
                    &mut tmp_router_c,
                )?;
                copy_uva_async(
                    stream,
                    &tmp_router_c,
                    &mut layer.router.slice_mut(h * hidden..(h + 1) * hidden),
                )?;
                copy_uva_async(
                    stream,
                    &tmp_f32,
                    &mut layer.router.slice_mut(c * hidden..(c + 1) * hidden),
                )?;
                bias_host.swap(h, c);
                if let Some((g13, g2)) = g13_g2_host.as_mut() {
                    g13.swap(h, c);
                    g2.swap(h, c);
                }
            }
            stream.memcpy_htod(&bias_host, &mut layer.router_bias)?;
            if let (
                Some((g13, g2)),
                ExpertFormat::Nvfp4 {
                    w13_global_scale,
                    w2_global_scale,
                    ..
                },
            ) = (g13_g2_host, &mut layer.experts.format)
            {
                stream.memcpy_htod(&g13, w13_global_scale)?;
                stream.memcpy_htod(&g2, w2_global_scale)?;
            }
            promoted_total += evict.len();
        }
        stream.synchronize()?;
        Ok(promoted_total)
    }

    /// Maximum `(weight_bytes, scale_bytes, hi2_bytes)` across all projections (`w13`, `w2`)
    /// of offloaded expert layers, for sizing prefill's reusable staging buffer. Returns
    /// `(0, 0, 0)` when no expert layers are offloaded.
    #[must_use]
    pub fn max_offloaded_proj_bytes(&self) -> (usize, usize, usize) {
        let mut max_w = 0usize;
        let mut max_s = 0usize;
        let mut max_hi2 = 0usize;
        for layer in &self.layers {
            let e = &layer.experts;
            if !e.is_host() {
                continue;
            }
            max_w = max_w.max(e.w13.len()).max(e.w2.len());
            max_s = max_s.max(e.w13_scale.len()).max(e.w2_scale.len());
            if let ExpertFormat::Mxfp6 { w13_hi2, w2_hi2 } = &e.format {
                max_hi2 = max_hi2.max(w13_hi2.len()).max(w2_hi2.len());
            }
        }
        (max_w, max_s, max_hi2)
    }

    /// Quantizes every layer's attention input projections, its message gates and (unless
    /// [`Self::lm_head_format`] overrides it) the LM head to FP8 copies, and its output
    /// projection too with [`OutputProjection::Fp8`], which decode then reads, and moves
    /// the BF16 LM head to mapped host memory when quantized. Returns the bytes the copies
    /// take.
    ///
    /// # Errors
    ///
    /// Returns an error if the projections are already quantized, a required BF16
    /// tensor is missing, or CUDA cannot complete the conversion.
    pub fn quantize_fp8(
        &mut self,
        linear: &LinearFp8,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<usize> {
        let hidden = self.embed_norm.len();
        let mut bytes = 0;
        ensure!(
            self.layers.first().is_none_or(|l| l.fp8.is_none()),
            "the weights are quantized already"
        );
        let q_dims = self
            .layers
            .first()
            .and_then(|l| l.attention.o.as_ref().map(|o| o.len() / hidden))
            .context("BF16 attention output projection missing")?;
        let need_mxfp8_o = self.output == OutputProjection::Mxfp8;
        for layer in &mut self.layers {
            bytes += quantize_layer_fp8(
                layer,
                linear,
                stream,
                hidden,
                q_dims,
                self.output,
                need_mxfp8_o,
            )?;
        }
        if self.lm_head_format.is_none_or(|f| f == LmHeadFormat::Fp8)
            && self.lm_head_fp8.is_none()
            && self.lm_head_nvfp4.is_none()
        {
            let rows = self.lm_head.slice().len() / hidden;
            ensure!(
                self.lm_head.slice().len() == rows * hidden,
                "lm_head is not [rows, {hidden}]"
            );
            let lm_head = linear.quantize(stream, self.lm_head.slice(), rows, hidden)?;
            bytes += lm_head.bytes();
            self.lm_head_fp8 = Some(lm_head);
            self.move_lm_head_to_host(stream)?;
        }
        stream.synchronize()?;
        Ok(bytes)
    }

    /// Quantizes `lm_head` to `format` (if not already quantized) and moves the BF16 original
    /// to mapped host memory. Returns the bytes of any newly allocated quantized copy.
    ///
    /// # Errors
    ///
    /// Returns an error for an incompatible tensor shape or a CUDA conversion,
    /// allocation, or synchronization failure.
    pub fn quantize_lm_head(
        &mut self,
        linear_fp8: &LinearFp8,
        linear_nvfp4: &LinearNvfp4,
        stream: &Arc<CudaStream>,
        format: LmHeadFormat,
    ) -> anyhow::Result<usize> {
        let hidden = self.embed_norm.len();
        let rows = self.lm_head.slice().len() / hidden;
        ensure!(
            self.lm_head.slice().len() == rows * hidden,
            "lm_head is not [rows, {hidden}]"
        );
        let bytes = match format {
            LmHeadFormat::Bf16 => 0,
            LmHeadFormat::Fp8 => {
                if self.lm_head_fp8.is_some() {
                    return Ok(0);
                }
                let q = linear_fp8.quantize(stream, self.lm_head.slice(), rows, hidden)?;
                let b = q.bytes();
                self.lm_head_fp8 = Some(q);
                self.move_lm_head_to_host(stream)?;
                b
            }
            LmHeadFormat::Nvfp4 => {
                if self.lm_head_nvfp4.is_some() {
                    return Ok(0);
                }
                let q = linear_nvfp4.quantize(stream, self.lm_head.slice(), rows, hidden)?;
                let b = q.bytes();
                self.lm_head_nvfp4 = Some(q);
                self.move_lm_head_to_host(stream)?;
                b
            }
        };
        if bytes > 0 {
            stream.synchronize()?;
        }
        Ok(bytes)
    }

    fn move_lm_head_to_host(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        if let Table::Device(head) = &self.lm_head {
            let host = stream.clone_dtoh(head)?;
            self.lm_head = Table::Host(HostMapped::new(stream, &host)?);
        }
        Ok(())
    }
}

/// Quantizes one layer's attention input projections, output projection (according to
/// `output` and `need_mxfp8_o`), and message gates to FP8 / MXFP8.
fn quantize_layer_fp8(
    layer: &mut LayerWeights,
    linear: &LinearFp8,
    stream: &Arc<CudaStream>,
    hidden: usize,
    q_dims: usize,
    output: OutputProjection,
    need_mxfp8_o: bool,
) -> anyhow::Result<usize> {
    let quantize = |w: &CudaSlice<bf16>, k: usize| {
        ensure!(w.len().is_multiple_of(k), "weight is not [rows, {k}]");
        linear.quantize(stream, w, w.len() / k, k)
    };
    let a = &layer.attention;
    let inputs = a
        .input_projections()?
        .into_iter()
        .map(|w| quantize(w, hidden))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let o_bf16 =
        a.o.as_ref()
            .context("BF16 attention output projection was released")?;
    let o = match output {
        OutputProjection::Fp8 => Some(quantize(o_bf16, q_dims)?),
        OutputProjection::Bf16 | OutputProjection::Mxfp8 => None,
    };
    let mut bytes = 0;
    if need_mxfp8_o && layer.mxfp8_o.is_none() {
        let mxfp8 = linear.quantize_mxfp8(stream, o_bf16, hidden, q_dims)?;
        bytes += mxfp8.bytes();
        layer.mxfp8_o = Some(mxfp8);
    }
    bytes +=
        inputs.iter().map(Fp8Matrix::bytes).sum::<usize>() + o.as_ref().map_or(0, Fp8Matrix::bytes);
    layer.fp8 = Some(Fp8Projections { inputs, o });
    for gate in layer.message_gates.iter_mut().flatten() {
        let quantize_gate =
            |w: &CudaSlice<bf16>, k: usize| linear.quantize_any(stream, w, w.len() / k, k);
        let rank = gate.forget.len() / hidden;
        let down = gate
            .down
            .as_ref()
            .context("BF16 message gate down projection was released")?;
        let copies = [
            quantize_gate(down, 2 * hidden)?,
            quantize_gate(&gate.forget, rank)?,
            quantize_gate(&gate.gain, rank)?,
        ];
        bytes += copies.iter().map(Fp8Matrix::bytes).sum::<usize>();
        gate.fp8 = Some(copies);
    }
    Ok(bytes)
}

/// The checkpoint stores `[query, mlp]` and `[key, value]` rows per looped layer; MLX-LM
/// and the runner use `[query, key, value, mlp]`.
fn load_message_queries(
    loader: &Loader<'_>,
    config: &TextConfig,
) -> anyhow::Result<Vec<CudaSlice<f32>>> {
    let hidden = config.hidden_size;
    let looped = config.loop_config.core_end - config.loop_config.core_start;
    let shape = [2 * looped, hidden];
    let q = loader.f32_host("model.llm.middle_cycle_cross_pass_queries", &shape)?;
    let kv = loader.f32_host("model.llm.middle_cycle_cross_pass_kv_queries", &shape)?;
    let row = |rows: &[f32], layer: usize, i: usize| {
        let start = (2 * layer + i) * hidden;
        rows[start..start + hidden].to_vec()
    };
    (0..looped)
        .map(|layer| {
            let ordered = [
                row(&q, layer, 0),
                row(&kv, layer, 0),
                row(&kv, layer, 1),
                row(&q, layer, 1),
            ]
            .concat();
            loader.upload("message queries", &ordered)
        })
        .collect()
}

impl LayerWeights {
    fn load(
        loader: &Loader<'_>,
        config: &TextConfig,
        layer: usize,
        streaming: Option<&StreamingContext<'_>>,
    ) -> anyhow::Result<Self> {
        let hidden = config.hidden_size;
        let sliding = config.is_sliding(layer);
        let p = format!("model.llm.layers.{layer}");
        let conv_k = config.sconv_kernel_size;

        // Layer 0 has no attention input, so query i belongs to layer i + 1.
        let attention_query = if layer == 0 {
            None
        } else {
            let name = format!("model.llm.attn_res.attn_queries.{}", layer - 1);
            let shape: &[usize] = if sliding { &[hidden] } else { &[3, hidden] };
            Some(loader.f32(&name, shape)?)
        };
        let input_norms = if sliding {
            InputNorms::Shared(loader.bf16(&format!("{p}.attn_norm.weight"), &[hidden])?)
        } else {
            InputNorms::Separate {
                q: loader.bf16(&format!("{p}.q_input_norm.weight"), &[hidden])?,
                k: loader.bf16(&format!("{p}.k_input_norm.weight"), &[hidden])?,
                v: loader.bf16(&format!("{p}.v_input_norm.weight"), &[hidden])?,
            }
        };
        let looped = (config.loop_config.core_start..config.loop_config.core_end).contains(&layer);
        let message_gates = if looped {
            let gate = |name: &str| {
                MessageGateWeights::load(
                    loader,
                    config,
                    &format!("{p}.controllers.{name}"),
                    streaming,
                )
            };
            Some([gate("attn")?, gate("k")?, gate("v")?, gate("mlp")?])
        } else {
            None
        };
        let (attention, fp8, mxfp8_o) =
            AttentionWeights::load(loader, config, &p, sliding, streaming)?;

        let cold = streaming.map_or(0, |s| {
            siphon::memory::offload_layer_cold_experts(config, layer, s.options.offload_experts)
        });
        let gpu_experts = config.n_routed_experts.saturating_sub(cold);
        let experts_n = config.n_routed_experts;
        let mut router_host =
            loader.f32_host(&format!("{p}.mlp.gate.weight"), &[experts_n, hidden])?;
        let mut bias_host = loader.f32_host(&format!("{p}.mlp.gate.bias"), &[experts_n])?;
        let perm = if gpu_experts > 0 && gpu_experts < experts_n {
            // Initial ordering before calibration: sort by router_bias descending (highest-bias
            // experts first into GPU VRAM; preserves deterministic order on ties).
            let mut order: Vec<usize> = (0..experts_n).collect();
            order.sort_by(|&a, &b| {
                bias_host[b]
                    .total_cmp(&bias_host[a])
                    .then_with(|| a.cmp(&b))
            });
            let mut new_router = vec![0.0f32; router_host.len()];
            let mut new_bias = vec![0.0f32; bias_host.len()];
            for (new_idx, &old_idx) in order.iter().enumerate() {
                new_router[new_idx * hidden..(new_idx + 1) * hidden]
                    .copy_from_slice(&router_host[old_idx * hidden..(old_idx + 1) * hidden]);
                new_bias[new_idx] = bias_host[old_idx];
            }
            router_host = new_router;
            bias_host = new_bias;
            Some(order)
        } else {
            None
        };
        let router = loader.upload(&format!("{p}.mlp.gate.weight"), &router_host)?;
        let router_bias = loader.upload(&format!("{p}.mlp.gate.bias"), &bias_host)?;

        Ok(Self {
            attention_query,
            mlp_query: loader.f32(
                &format!("model.llm.attn_res.mlp_queries.{layer}"),
                &[hidden],
            )?,
            input_norms,
            attention,
            post_attention_conv: loader
                .bf16(&format!("{p}.attn_sconv.weight"), &[hidden, 1, conv_k])?,
            post_mlp_conv: loader.bf16(&format!("{p}.mlp_sconv.weight"), &[hidden, 1, conv_k])?,
            mlp_norm: loader.bf16(&format!("{p}.mlp_norm.weight"), &[hidden])?,
            router,
            router_bias,
            experts: ExpertWeights::load(
                loader,
                config,
                gpu_experts,
                perm.as_deref(),
                &format!("{p}.mlp.experts"),
                streaming,
            )?,
            message_gates,
            fp8,
            mxfp8_o,
        })
    }
}

impl AttentionWeights {
    /// Whether every BF16 attention input projection is still present on device.
    #[must_use]
    pub fn has_bf16_inputs(&self) -> bool {
        self.q.is_some()
            && self.r.is_some()
            && self.gate.is_some()
            && self.sink.is_some()
            && self.k.is_some()
            && self.v.is_some()
            && match &self.kv_conv {
                KvConv::Static { .. } => true,
                KvConv::Dynamic { k_proj, v_proj, .. } => k_proj.is_some() && v_proj.is_some(),
            }
    }

    /// Drops the BF16 attention input projections (`q, r, gate, sink, k, v` and dynamic
    /// `k_proj, v_proj`) once their FP8 copies cover every code path.
    pub fn release_input_bf16(&mut self) {
        self.q = None;
        self.k = None;
        self.v = None;
        self.r = None;
        self.gate = None;
        self.sink = None;
        if let KvConv::Dynamic { k_proj, v_proj, .. } = &mut self.kv_conv {
            *k_proj = None;
            *v_proj = None;
        }
    }

    /// Borrows the BF16 projections in launch order: query, relative feature, gate,
    /// sink, key, then value. Dynamic convolutions append their key and value projections.
    ///
    /// # Errors
    ///
    /// Returns an error if any of these BF16 tensors was released.
    pub fn input_projections(&self) -> anyhow::Result<Vec<&CudaSlice<bf16>>> {
        let missing = "BF16 attention input projections were released for FP8 copies";
        let mut weights = vec![
            self.q.as_ref().context(missing)?,
            self.r.as_ref().context(missing)?,
            self.gate.as_ref().context(missing)?,
            self.sink.as_ref().context(missing)?,
            self.k.as_ref().context(missing)?,
            self.v.as_ref().context(missing)?,
        ];
        if let KvConv::Dynamic { k_proj, v_proj, .. } = &self.kv_conv {
            weights.extend([
                k_proj.as_ref().context(missing)?,
                v_proj.as_ref().context(missing)?,
            ]);
        }
        Ok(weights)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "streams attention projections and optional FP8/MXFP8 quantization in launch order"
    )]
    fn load(
        loader: &Loader<'_>,
        config: &TextConfig,
        prefix: &str,
        sliding: bool,
        streaming: Option<&StreamingContext<'_>>,
    ) -> anyhow::Result<(Self, Option<Fp8Projections>, Option<Mxfp8Matrix>)> {
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let conv_k = config.sconv_kernel_size;
        let attn = format!("{prefix}.attn");

        let linear_fp8 = streaming.and_then(|s| s.linear_fp8);
        let mut fp8_inputs = linear_fp8.map(|_| Vec::with_capacity(if sliding { 6 } else { 8 }));
        let mut load_input_proj =
            |name: &str, rows: usize| -> anyhow::Result<Option<CudaSlice<bf16>>> {
                let shape = [rows, hidden];
                if let (Some(ctx), Some(linear)) = (streaming, linear_fp8)
                    && ctx.release_inputs
                {
                    let tmp = loader.bf16_scratch(ctx.scratch, name, &shape)?;
                    if let Some(inputs) = fp8_inputs.as_mut() {
                        inputs.push(linear.quantize(loader.stream, &tmp, rows, hidden)?);
                    }
                    return Ok(None);
                }
                let weight = loader.bf16(name, &shape)?;
                if let (Some(linear), Some(inputs)) = (linear_fp8, fp8_inputs.as_mut()) {
                    inputs.push(linear.quantize(loader.stream, &weight, rows, hidden)?);
                }
                Ok(Some(weight))
            };

        // Load input projections in `input_projections()` launch order so `fp8_inputs` matches:
        // query, relative feature, gate, sink, key, value, then dynamic conv k/v projections.
        let q_proj = load_input_proj(&format!("{attn}.wq_du.weight"), q_dim)?;
        let r_proj = load_input_proj(&format!("{attn}.wr_du.weight"), heads * config.d_rel)?;
        let gate = load_input_proj(&format!("{attn}.gate_attn.weight"), q_dim)?;
        let sink = load_input_proj(&format!("{attn}.attn_sink_proj.weight"), heads)?;
        let k_proj_w = load_input_proj(&format!("{attn}.wk_dv.weight"), kv_dim)?;
        let v_proj_w = load_input_proj(&format!("{attn}.wv_dv.weight"), kv_dim)?;
        let kv_conv = if sliding {
            KvConv::Static {
                k: loader.bf16(&format!("{attn}.k_sconv.weight"), &[kv_dim, 1, conv_k])?,
                v: loader.bf16(&format!("{attn}.v_sconv.weight"), &[kv_dim, 1, conv_k])?,
            }
        } else {
            let k_static = loader.f32(&format!("{attn}.k_sconv.static_w"), &[conv_k, kv_dim])?;
            let k_proj =
                load_input_proj(&format!("{attn}.k_sconv.weight_proj"), kv_heads * conv_k)?;
            let v_static = loader.f32(&format!("{attn}.v_sconv.static_w"), &[conv_k, kv_dim])?;
            let v_proj =
                load_input_proj(&format!("{attn}.v_sconv.weight_proj"), kv_heads * conv_k)?;
            KvConv::Dynamic {
                k_static,
                k_proj,
                v_static,
                v_proj,
            }
        };

        let mut fp8_o = None;
        let mut mxfp8_o = None;
        let o_proj = if let (Some(ctx), Some(linear)) = (streaming, linear_fp8)
            && ctx.release_o
        {
            let tmp = loader.bf16_scratch(
                ctx.scratch,
                &format!("{attn}.wo_ud.weight"),
                &[hidden, q_dim],
            )?;
            if ctx.options.output == OutputProjection::Fp8 {
                fp8_o = Some(linear.quantize(loader.stream, &tmp, hidden, q_dim)?);
            }
            if ctx.need_mxfp8_o {
                mxfp8_o = Some(linear.quantize_mxfp8(loader.stream, &tmp, hidden, q_dim)?);
            }
            None
        } else {
            let weight = loader.bf16(&format!("{attn}.wo_ud.weight"), &[hidden, q_dim])?;
            if let (Some(ctx), Some(linear)) = (streaming, linear_fp8) {
                if ctx.options.output == OutputProjection::Fp8 {
                    fp8_o = Some(linear.quantize(loader.stream, &weight, hidden, q_dim)?);
                }
                if ctx.need_mxfp8_o {
                    mxfp8_o = Some(linear.quantize_mxfp8(loader.stream, &weight, hidden, q_dim)?);
                }
            }
            Some(weight)
        };

        let rel_host = loader.bf16_host(
            &format!("{attn}.rel_logits_proj.proj"),
            &[config.d_rel, config.rel_extent],
        )?;
        let mut rel_t_host = vec![bf16::ZERO; rel_host.len()];
        for k_idx in 0..config.d_rel {
            for col in 0..config.rel_extent {
                rel_t_host[col * config.d_rel + k_idx] = rel_host[k_idx * config.rel_extent + col];
            }
        }
        let rel_table = loader.stream.clone_htod(&rel_host)?;
        let rel_table_t = loader.stream.clone_htod(&rel_t_host)?;
        let fp8 = fp8_inputs.map(|inputs| Fp8Projections { inputs, o: fp8_o });
        Ok((
            Self {
                q: q_proj,
                k: k_proj_w,
                v: v_proj_w,
                r: r_proj,
                o: o_proj,
                gate,
                sink,
                q_clip_scale: loader
                    .bf16(&format!("{attn}.q_l2_clip.scale"), &[heads, head_dim])?,
                rel_clip_scale: loader
                    .bf16(&format!("{attn}.rel_l2_clip.scale"), &[heads, config.d_rel])?,
                rel_table,
                rel_table_t,
                kv_conv,
            },
            fp8,
            mxfp8_o,
        ))
    }
}

/// Reorders `experts` equal-sized contiguous slices in `raw` so output slot `i` holds input
/// slot `perm[i]`.
fn permute_expert_bytes(raw: &[u8], experts: usize, perm: &[usize]) -> Vec<u8> {
    let per_e = raw.len() / experts;
    let mut out = vec![0u8; raw.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        out[new_idx * per_e..(new_idx + 1) * per_e]
            .copy_from_slice(&raw[old_idx * per_e..(old_idx + 1) * per_e]);
    }
    out
}

/// Splits a packed scratch-pool tensor into permanent device memory (`0..gpu_experts`) and/or
/// device-mapped host RAM (`gpu_experts..experts`) without touching the default pool for
/// temporary allocations.
fn split_from_scratch(
    stream: &Arc<CudaStream>,
    src: &ScratchSlice<'_, u8>,
    gpu_experts: usize,
    experts: usize,
) -> anyhow::Result<ExpertBuf> {
    if gpu_experts == 0 {
        return Ok(ExpertBuf::Host(HostMapped::from_device(stream, src)?));
    }
    if gpu_experts >= experts {
        let mut dev = stream.alloc_zeros::<u8>(src.len())?;
        copy_uva_async(stream, src, &mut dev)?;
        return Ok(ExpertBuf::Device(dev));
    }
    let split = (src.len() / experts) * gpu_experts;
    let mut device = stream.alloc_zeros::<u8>(split)?;
    copy_uva_async(stream, &src.slice(..split), &mut device)?;
    let host = HostMapped::from_device(stream, &src.slice(split..))?;
    Ok(ExpertBuf::Split { device, host })
}

impl ExpertWeights {
    #[expect(
        clippy::too_many_lines,
        reason = "handles NVFP4, MXFP8, MXFP6, 4-bit scale streaming conversions, and split host offload"
    )]
    fn load<'s>(
        loader: &Loader<'_>,
        config: &TextConfig,
        gpu_experts: usize,
        perm: Option<&[usize]>,
        p: &str,
        streaming: Option<&StreamingContext<'s>>,
    ) -> anyhow::Result<Self> {
        let experts = config.n_routed_experts;
        let hidden = config.hidden_size;
        let width = config.intermediate_size;
        let offloaded = gpu_experts < experts;

        let load_direct =
            |tname: &str, dtype: Dtype, shape: &[usize]| -> anyhow::Result<ExpertBuf> {
                let (found, raw) = loader.entry(tname, shape)?;
                ensure!(found == dtype, "{tname} is {found:?}, expected {dtype:?}");
                let owned;
                let bytes = if let Some(order) = perm {
                    owned = permute_expert_bytes(raw, experts, order);
                    owned.as_slice()
                } else {
                    raw
                };
                if gpu_experts == 0 {
                    Ok(ExpertBuf::Host(
                        HostMapped::new(loader.stream, bytes)
                            .with_context(|| format!("mapping {tname}"))?,
                    ))
                } else if gpu_experts >= experts {
                    Ok(ExpertBuf::Device(loader.upload(tname, bytes)?))
                } else {
                    let split = (bytes.len() / experts) * gpu_experts;
                    let device = loader.upload(tname, &bytes[..split])?;
                    let host = HostMapped::new(loader.stream, &bytes[split..])
                        .with_context(|| format!("mapping {tname}"))?;
                    Ok(ExpertBuf::Split { device, host })
                }
            };

        let load_scratch = |scratch: &'s ScratchPool,
                            tname: &str,
                            dtype: Dtype,
                            shape: &[usize]|
         -> anyhow::Result<ScratchSlice<'s, u8>> {
            let (found, raw) = loader.entry(tname, shape)?;
            ensure!(found == dtype, "{tname} is {found:?}, expected {dtype:?}");
            if let Some(order) = perm {
                let permuted = permute_expert_bytes(raw, experts, order);
                scratch
                    .clone_htod(&permuted)
                    .with_context(|| format!("uploading {tname} to scratch pool"))
            } else {
                scratch
                    .clone_htod(raw)
                    .with_context(|| format!("uploading {tname} to scratch pool"))
            }
        };

        let name = format!("{p}.w13_weight");
        let entry = loader
            .checkpoint
            .get(&name)
            .with_context(|| format!("{name} missing from the checkpoint"))?;
        match entry.dtype {
            Dtype::U8 => {
                // Two E2M1 values per byte and one E4M3 scale per 16 values.
                let global_scale = |w: &str| -> anyhow::Result<CudaSlice<f32>> {
                    let amax = loader.f32_host(&format!("{p}.{w}_weight_amax"), &[experts])?;
                    let denominator = loader
                        .f32_host(&format!("{p}.{w}_weight_outer_scale_denominator"), &[1])?[0];
                    let scale = NVFP4_E2M1_MAX * NVFP4_E4M3_MAX / denominator;
                    let values: Vec<f32> = if let Some(order) = perm {
                        order.iter().map(|&i| amax[i] * scale).collect()
                    } else {
                        amax.iter().map(|a| a * scale).collect()
                    };
                    loader.upload("global scale", &values)
                };
                let w13_global_scale = global_scale("w13")?;
                let w2_global_scale = global_scale("w2")?;
                let pack_4bit =
                    streaming.is_some_and(|s| s.options.nvfp4_scales == Nvfp4ScaleFormat::Offset4);
                let (w13, w13_scale, w13_scale_base, w2, w2_scale, w2_scale_base) = if pack_4bit {
                    let ctx = streaming.context("streaming context missing")?;
                    let ops = ctx.experts.context("Experts ops missing")?;
                    if offloaded {
                        let pack_offload = |w_name: &str,
                                            s_name: &str,
                                            rows: usize,
                                            k: usize|
                         -> anyhow::Result<(
                            ExpertBuf,
                            ExpertBuf,
                            CudaSlice<u8>,
                        )> {
                            let mut w_tmp = load_scratch(
                                ctx.scratch,
                                w_name,
                                Dtype::U8,
                                &[experts, rows, k / 2],
                            )?;
                            let s_raw = load_scratch(
                                ctx.scratch,
                                s_name,
                                Dtype::F8_E4M3,
                                &[experts, rows, k / 16],
                            )?;
                            let mut s_packed =
                                ctx.scratch.alloc_zeros::<u8>(experts * rows * (k / 32))?;
                            let base = ops.pack_nvfp4_scales_4bit_into(
                                loader.stream,
                                &mut w_tmp,
                                &s_raw,
                                &mut s_packed,
                                experts * rows,
                                k / 16,
                            )?;
                            let w_buf =
                                split_from_scratch(loader.stream, &w_tmp, gpu_experts, experts)?;
                            let s_buf =
                                split_from_scratch(loader.stream, &s_packed, gpu_experts, experts)?;
                            Ok((w_buf, s_buf, base))
                        };
                        let (w13, s13, b13) = pack_offload(
                            &name,
                            &format!("{p}.w13_weight_scale"),
                            2 * width,
                            hidden,
                        )?;
                        let (w2, s2, b2) = pack_offload(
                            &format!("{p}.w2_weight"),
                            &format!("{p}.w2_weight_scale"),
                            hidden,
                            width,
                        )?;
                        (w13, s13, Some(b13), w2, s2, Some(b2))
                    } else {
                        let mut w13 =
                            loader.raw(&name, Dtype::U8, &[experts, 2 * width, hidden / 2])?;
                        let mut w2 = loader.raw(
                            &format!("{p}.w2_weight"),
                            Dtype::U8,
                            &[experts, hidden, width / 2],
                        )?;
                        let (s13, b13) = {
                            let raw = loader.raw_scratch(
                                ctx.scratch,
                                &format!("{p}.w13_weight_scale"),
                                Dtype::F8_E4M3,
                                &[experts, 2 * width, hidden / 16],
                            )?;
                            ops.pack_nvfp4_scales_4bit(
                                loader.stream,
                                &mut w13,
                                &raw,
                                experts * 2 * width,
                                hidden / 16,
                            )?
                        };
                        let (s2, b2) = {
                            let raw = loader.raw_scratch(
                                ctx.scratch,
                                &format!("{p}.w2_weight_scale"),
                                Dtype::F8_E4M3,
                                &[experts, hidden, width / 16],
                            )?;
                            ops.pack_nvfp4_scales_4bit(
                                loader.stream,
                                &mut w2,
                                &raw,
                                experts * hidden,
                                width / 16,
                            )?
                        };
                        (
                            ExpertBuf::Device(w13),
                            ExpertBuf::Device(s13),
                            Some(b13),
                            ExpertBuf::Device(w2),
                            ExpertBuf::Device(s2),
                            Some(b2),
                        )
                    }
                } else {
                    (
                        load_direct(&name, Dtype::U8, &[experts, 2 * width, hidden / 2])?,
                        load_direct(
                            &format!("{p}.w13_weight_scale"),
                            Dtype::F8_E4M3,
                            &[experts, 2 * width, hidden / 16],
                        )?,
                        None,
                        load_direct(
                            &format!("{p}.w2_weight"),
                            Dtype::U8,
                            &[experts, hidden, width / 2],
                        )?,
                        load_direct(
                            &format!("{p}.w2_weight_scale"),
                            Dtype::F8_E4M3,
                            &[experts, hidden, width / 16],
                        )?,
                        None,
                    )
                };
                Ok(Self {
                    format: ExpertFormat::Nvfp4 {
                        w13_global_scale,
                        w2_global_scale,
                        w13_scale_base,
                        w2_scale_base,
                    },
                    gpu_experts,
                    w13,
                    w13_scale,
                    w2,
                    w2_scale,
                })
            }
            Dtype::F8_E4M3 => {
                // One E8M0 scale per 32 values.
                let target =
                    streaming.map_or(Mxfp8ExpertFormat::Mxfp8, |s| s.options.mxfp8_experts);
                match target {
                    Mxfp8ExpertFormat::Mxfp8 => Ok(Self {
                        format: ExpertFormat::Mxfp8,
                        gpu_experts,
                        w13: load_direct(&name, Dtype::F8_E4M3, &[experts, 2 * width, hidden])?,
                        w13_scale: load_direct(
                            &format!("{p}.w13_weight_scale"),
                            Dtype::U8,
                            &[experts, 2 * width, hidden / 32],
                        )?,
                        w2: load_direct(
                            &format!("{p}.w2_weight"),
                            Dtype::F8_E4M3,
                            &[experts, hidden, width],
                        )?,
                        w2_scale: load_direct(
                            &format!("{p}.w2_weight_scale"),
                            Dtype::U8,
                            &[experts, hidden, width / 32],
                        )?,
                    }),
                    Mxfp8ExpertFormat::Mxfp6 => {
                        let ctx = streaming.context("streaming context missing")?;
                        let ops = ctx.experts.context("Experts ops missing")?;
                        let pack_one = |w_name: &str,
                                        s_name: &str,
                                        rows: usize,
                                        k: usize|
                         -> anyhow::Result<(ExpertBuf, ExpertBuf, ExpertBuf)> {
                            let w_raw = load_scratch(
                                ctx.scratch,
                                w_name,
                                Dtype::F8_E4M3,
                                &[experts, rows, k],
                            )?;
                            let s_raw = load_scratch(
                                ctx.scratch,
                                s_name,
                                Dtype::U8,
                                &[experts, rows, k / 32],
                            )?;
                            if offloaded {
                                let total_blocks = w_raw.len() / 32;
                                let mut lo4 = ctx.scratch.alloc_zeros::<u8>(total_blocks * 16)?;
                                let mut hi2 = ctx.scratch.alloc_zeros::<u8>(total_blocks * 8)?;
                                let mut s_out = ctx.scratch.alloc_zeros::<u8>(total_blocks)?;
                                ops.pack_mxfp8_to_mxfp6_into(
                                    loader.stream,
                                    &w_raw,
                                    &s_raw,
                                    &mut lo4,
                                    &mut hi2,
                                    &mut s_out,
                                )?;
                                drop(w_raw);
                                drop(s_raw);
                                Ok((
                                    split_from_scratch(loader.stream, &lo4, gpu_experts, experts)?,
                                    split_from_scratch(loader.stream, &hi2, gpu_experts, experts)?,
                                    split_from_scratch(
                                        loader.stream,
                                        &s_out,
                                        gpu_experts,
                                        experts,
                                    )?,
                                ))
                            } else {
                                let (lo4, hi2, s_out) =
                                    ops.pack_mxfp8_to_mxfp6(loader.stream, &w_raw, &s_raw)?;
                                Ok((
                                    ExpertBuf::Device(lo4),
                                    ExpertBuf::Device(hi2),
                                    ExpertBuf::Device(s_out),
                                ))
                            }
                        };
                        let (w13, w13_hi2, w13_scale) =
                            pack_one(&name, &format!("{p}.w13_weight_scale"), 2 * width, hidden)?;
                        let (w2, w2_hi2, w2_scale) = pack_one(
                            &format!("{p}.w2_weight"),
                            &format!("{p}.w2_weight_scale"),
                            hidden,
                            width,
                        )?;
                        Ok(Self {
                            format: ExpertFormat::Mxfp6 { w13_hi2, w2_hi2 },
                            gpu_experts,
                            w13,
                            w13_scale,
                            w2,
                            w2_scale,
                        })
                    }
                    Mxfp8ExpertFormat::Nvfp4 => {
                        struct PackedNvfp4 {
                            weight: ExpertBuf,
                            scales: ExpertBuf,
                            global_scale: CudaSlice<f32>,
                            scale_base: Option<CudaSlice<u8>>,
                        }
                        let ctx = streaming.context("streaming context missing")?;
                        let ops = ctx.experts.context("Experts ops missing")?;
                        let pack_4bit = ctx.options.nvfp4_scales == Nvfp4ScaleFormat::Offset4;
                        let pack_one = |w_name: &str,
                                        s_name: &str,
                                        rows: usize,
                                        k: usize|
                         -> anyhow::Result<PackedNvfp4> {
                            let w_raw = load_scratch(
                                ctx.scratch,
                                w_name,
                                Dtype::F8_E4M3,
                                &[experts, rows, k],
                            )?;
                            let s_raw = load_scratch(
                                ctx.scratch,
                                s_name,
                                Dtype::U8,
                                &[experts, rows, k / 32],
                            )?;
                            let total_blocks = w_raw.len() / 32;
                            if offloaded {
                                let mut w_out = ctx.scratch.alloc_zeros::<u8>(total_blocks * 16)?;
                                let mut s_8bit = ctx.scratch.alloc_zeros::<u8>(total_blocks * 2)?;
                                let global_scale = ops.pack_mxfp8_to_nvfp4_into(
                                    loader.stream,
                                    &w_raw,
                                    &s_raw,
                                    experts,
                                    &mut w_out,
                                    &mut s_8bit,
                                )?;
                                drop(w_raw);
                                drop(s_raw);
                                if pack_4bit {
                                    let mut s_packed =
                                        ctx.scratch.alloc_zeros::<u8>(experts * rows * (k / 32))?;
                                    let base = ops.pack_nvfp4_scales_4bit_into(
                                        loader.stream,
                                        &mut w_out,
                                        &s_8bit,
                                        &mut s_packed,
                                        experts * rows,
                                        k / 16,
                                    )?;
                                    drop(s_8bit);
                                    Ok(PackedNvfp4 {
                                        weight: split_from_scratch(
                                            loader.stream,
                                            &w_out,
                                            gpu_experts,
                                            experts,
                                        )?,
                                        scales: split_from_scratch(
                                            loader.stream,
                                            &s_packed,
                                            gpu_experts,
                                            experts,
                                        )?,
                                        global_scale,
                                        scale_base: Some(base),
                                    })
                                } else {
                                    Ok(PackedNvfp4 {
                                        weight: split_from_scratch(
                                            loader.stream,
                                            &w_out,
                                            gpu_experts,
                                            experts,
                                        )?,
                                        scales: split_from_scratch(
                                            loader.stream,
                                            &s_8bit,
                                            gpu_experts,
                                            experts,
                                        )?,
                                        global_scale,
                                        scale_base: None,
                                    })
                                }
                            } else if pack_4bit {
                                let mut s_8bit = ctx.scratch.alloc_zeros::<u8>(total_blocks * 2)?;
                                let (mut w_out, global_scale) = ops
                                    .pack_mxfp8_to_nvfp4_into_scales(
                                        loader.stream,
                                        &w_raw,
                                        &s_raw,
                                        experts,
                                        &mut s_8bit,
                                    )?;
                                drop(w_raw);
                                drop(s_raw);
                                let (s_packed, base) = ops.pack_nvfp4_scales_4bit(
                                    loader.stream,
                                    &mut w_out,
                                    &s_8bit,
                                    experts * rows,
                                    k / 16,
                                )?;
                                Ok(PackedNvfp4 {
                                    weight: ExpertBuf::Device(w_out),
                                    scales: ExpertBuf::Device(s_packed),
                                    global_scale,
                                    scale_base: Some(base),
                                })
                            } else {
                                let (w_out, s_out, global_scale) = ops.pack_mxfp8_to_nvfp4(
                                    loader.stream,
                                    &w_raw,
                                    &s_raw,
                                    experts,
                                )?;
                                Ok(PackedNvfp4 {
                                    weight: ExpertBuf::Device(w_out),
                                    scales: ExpertBuf::Device(s_out),
                                    global_scale,
                                    scale_base: None,
                                })
                            }
                        };
                        let p13 =
                            pack_one(&name, &format!("{p}.w13_weight_scale"), 2 * width, hidden)?;
                        let p2 = pack_one(
                            &format!("{p}.w2_weight"),
                            &format!("{p}.w2_weight_scale"),
                            hidden,
                            width,
                        )?;
                        Ok(Self {
                            format: ExpertFormat::Nvfp4 {
                                w13_global_scale: p13.global_scale,
                                w2_global_scale: p2.global_scale,
                                w13_scale_base: p13.scale_base,
                                w2_scale_base: p2.scale_base,
                            },
                            gpu_experts,
                            w13: p13.weight,
                            w13_scale: p13.scales,
                            w2: p2.weight,
                            w2_scale: p2.scales,
                        })
                    }
                }
            }
            other => bail!("{name} is {other:?}; expected NVFP4 (U8) or MXFP8 (F8_E4M3)"),
        }
    }
}

impl MessageGateWeights {
    /// The down, forget and gain weights, in the order the gate reads them.
    ///
    /// # Errors
    ///
    /// Returns an error if the BF16 down projection was released.
    pub fn matrices(&self) -> anyhow::Result<[&CudaSlice<bf16>; 3]> {
        let down = self
            .down
            .as_ref()
            .context("BF16 message gate down projection was released")?;
        Ok([down, &self.forget, &self.gain])
    }

    /// The matrices decode reads, in the order the gate reads them: the FP8 copies if
    /// there are any.
    #[must_use]
    pub fn decode_matrices(&self) -> Vec<&dyn Prefetch> {
        if let Some([down, forget, gain]) = &self.fp8 {
            vec![down, forget, gain]
        } else {
            let mut v: Vec<&dyn Prefetch> = Vec::with_capacity(3);
            if let Some(down) = &self.down {
                v.push(down);
            }
            v.push(&self.forget);
            v.push(&self.gain);
            v
        }
    }

    /// The matrices a verify pass reads, in the order the gate reads them: the FP8 copy of
    /// the down projection if there is one, and the BF16 forget and gain weights.
    #[must_use]
    pub fn rows_matrices(&self) -> Vec<&dyn Prefetch> {
        if let Some([down, ..]) = &self.fp8 {
            vec![down, &self.forget, &self.gain]
        } else {
            let mut v: Vec<&dyn Prefetch> = Vec::with_capacity(3);
            if let Some(down) = &self.down {
                v.push(down);
            }
            v.push(&self.forget);
            v.push(&self.gain);
            v
        }
    }

    fn load(
        loader: &Loader<'_>,
        config: &TextConfig,
        p: &str,
        streaming: Option<&StreamingContext<'_>>,
    ) -> anyhow::Result<Self> {
        let hidden = config.hidden_size;
        let rank = config.loop_config.gate_rank;
        let forget = loader.bf16(&format!("{p}.forget_weight"), &[hidden, rank])?;
        let gain = loader.bf16(&format!("{p}.gain_weight"), &[hidden, rank])?;
        if let Some(ctx) = streaming
            && let Some(linear) = ctx.linear_fp8
        {
            let quantize_gate = |w: &CudaSlice<bf16>, k: usize| {
                linear.quantize_any(loader.stream, w, w.len() / k, k)
            };
            let (down, down_fp8) = if ctx.release_inputs {
                let tmp = loader.bf16_scratch(
                    ctx.scratch,
                    &format!("{p}.down_weight"),
                    &[rank, 2 * hidden],
                )?;
                let q = quantize_gate(&tmp, 2 * hidden)?;
                (None, q)
            } else {
                let w = loader.bf16(&format!("{p}.down_weight"), &[rank, 2 * hidden])?;
                let q = quantize_gate(&w, 2 * hidden)?;
                (Some(w), q)
            };
            let fp8 = Some([
                down_fp8,
                quantize_gate(&forget, rank)?,
                quantize_gate(&gain, rank)?,
            ]);
            return Ok(Self {
                down,
                forget,
                gain,
                fp8,
            });
        }
        Ok(Self {
            down: Some(loader.bf16(&format!("{p}.down_weight"), &[rank, 2 * hidden])?),
            forget,
            gain,
            fp8: None,
        })
    }
}
