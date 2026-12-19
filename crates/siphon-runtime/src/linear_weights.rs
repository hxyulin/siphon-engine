//! Backend-generic device buffer trait and parameterized linear/layer/KV weight containers.
//!
//! Monomorphized over `CudaSlice<u8>` on Linux/Windows and `MetalBuffer` on macOS so both
//! backends share identical weight and KV cache types with zero runtime dispatch overhead.

/// Raw byte-addressed GPU buffer whose byte footprint can be queried on the host.
pub trait DeviceBuffer {
    /// Allocation size in bytes.
    fn byte_len(&self) -> usize;
}

impl DeviceBuffer for Vec<u8> {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl DeviceBuffer for cudarc::driver::CudaSlice<u8> {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

#[cfg(target_os = "macos")]
impl DeviceBuffer for crate::metal::device::MetalBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

#[cfg(feature = "vulkan")]
impl DeviceBuffer for laminar_runtime::vulkan::VulkanBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        laminar_runtime::vulkan::VulkanBuffer::byte_len(self)
    }
}

/// Dense linear weight matrix supporting `BF16`, `OCP MXFP8` (block-32 UE8M0), or per-row `INT8`.
pub enum WeightMatrix<B> {
    /// Native `BF16` row-major weight matrix.
    Bf16(B),
    /// OCP `MXFP8` (`e4m3fn` + block-32 `ue8m0` scales).
    Mxfp8 {
        /// Packed FP8 payloads.
        q: B,
        /// Per-32-element UE8M0 scales.
        s: B,
    },
    /// Per-row symmetric `INT8` (`i8` + `f32` row scale).
    Int8 {
        /// Signed 8-bit quantized weights.
        q: B,
        /// Per-row FP32 scales.
        s: B,
    },
}

impl<B: DeviceBuffer> WeightMatrix<B> {
    /// Total device bytes occupied by this weight matrix.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(b) => b.byte_len(),
            Self::Mxfp8 { q, s } | Self::Int8 { q, s } => q.byte_len() + s.byte_len(),
        }
    }
}

/// ModelOpt `W4A16_NVFP4` linear weight matrix (`[out_dim, in_dim]`) parameterized over buffer type.
pub struct Nvfp4Linear<B> {
    /// Packed E2M1 nibble payload (`[out_dim, in_dim / 2]` bytes).
    pub w_u8: B,
    /// Per-16-element FP8 E4M3 block scales (`[out_dim, in_dim / 16]` bytes).
    pub sc_u8: B,
    /// Tensor-level second-level scale (`weight_scale_2`).
    pub gs2: f32,
    /// Output feature dimension (`N`).
    pub out_dim: usize,
    /// Input feature dimension (`K`).
    pub in_dim: usize,
}

impl<B: DeviceBuffer> Nvfp4Linear<B> {
    /// Total device bytes occupied by packed weights and block scales.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.w_u8.byte_len() + self.sc_u8.byte_len()
    }
}

/// Linear weight for `DFlash-2` drafter layers (supports both `W4A16_NVFP4` and `BF16`).
pub enum DflashLinear<B> {
    /// Native ModelOpt `NVFP4` linear projection.
    Nvfp4(Nvfp4Linear<B>),
    /// Unquantized `BF16` linear projection.
    Bf16 {
        /// Row-major `BF16` weight matrix (`[out_dim, in_dim]`).
        w: B,
        /// Output feature dimension (`N`).
        out_dim: usize,
        /// Input feature dimension (`K`).
        in_dim: usize,
    },
}

impl<B: DeviceBuffer> DflashLinear<B> {
    /// Total device bytes occupied by this linear projection.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Bf16 { w, .. } => w.byte_len(),
        }
    }
}

/// Quantization format detected or requested for a linear weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearQuantFormat {
    /// ModelOpt `W4A16_NVFP4` (E2M1 nibbles + block-16 FP8 E4M3 scales + FP32 `weight_scale_2`).
    Nvfp4,
    /// OCP `MXFP8` (FP8 E4M3 payloads + block-32 UE8M0 scales).
    Mxfp8,
    /// Per-tensor, per-row, or block-128 FP8 E4M3 (`weight_scale_inv` / `weight_scale` / `qscale_weight`).
    Fp8,
    /// Per-row symmetric INT8 (`i8` + `f32` scales).
    Int8,
    /// Unquantized `BF16` row-major weights.
    Bf16,
}

/// Auto-detected linear projection weight matrix supporting `NVFP4`, `MXFP8`, `FP8`, `INT8`,
/// and `BF16`, parameterized over device buffer type `B`.
pub enum LinearWeight<B> {
    /// Native ModelOpt `NVFP4` linear weight.
    Nvfp4(Nvfp4Linear<B>),
    /// OCP `MXFP8` (`e4m3fn` + block-32 `ue8m0` scales).
    Mxfp8 {
        /// Packed FP8 payloads.
        q: B,
        /// Per-32-element UE8M0 scales.
        s: B,
        /// Output feature dimension (`N`).
        out_dim: usize,
        /// Input feature dimension (`K`).
        in_dim: usize,
    },
    /// FP8 E4M3 linear weight with FP32 scale(s) (`weight_scale_inv` / `weight_scale`).
    Fp8 {
        /// Packed FP8 payloads.
        q: B,
        /// FP32 inverse scales.
        s: B,
        /// Output feature dimension (`N`).
        out_dim: usize,
        /// Input feature dimension (`K`).
        in_dim: usize,
    },
    /// Per-row symmetric `INT8` linear weight (`i8` + `f32` row scale).
    Int8 {
        /// Signed 8-bit weights.
        q: B,
        /// Per-row FP32 scales.
        s: B,
        /// Output feature dimension (`N`).
        out_dim: usize,
        /// Input feature dimension (`K`).
        in_dim: usize,
    },
    /// Native `BF16` row-major linear weight (`[out_dim, in_dim]`).
    Bf16 {
        /// Row-major `BF16` weight buffer.
        w: B,
        /// Output feature dimension (`N`).
        out_dim: usize,
        /// Input feature dimension (`K`).
        in_dim: usize,
    },
}

impl<B: DeviceBuffer> LinearWeight<B> {
    /// Quantization format of this linear weight.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> LinearQuantFormat {
        match self {
            Self::Nvfp4(_) => LinearQuantFormat::Nvfp4,
            Self::Mxfp8 { .. } => LinearQuantFormat::Mxfp8,
            Self::Fp8 { .. } => LinearQuantFormat::Fp8,
            Self::Int8 { .. } => LinearQuantFormat::Int8,
            Self::Bf16 { .. } => LinearQuantFormat::Bf16,
        }
    }

    /// `(out_dim, in_dim)` logical matrix shape.
    #[inline]
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        match self {
            Self::Nvfp4(l) => (l.out_dim, l.in_dim),
            Self::Mxfp8 {
                out_dim, in_dim, ..
            }
            | Self::Fp8 {
                out_dim, in_dim, ..
            }
            | Self::Int8 {
                out_dim, in_dim, ..
            }
            | Self::Bf16 {
                out_dim, in_dim, ..
            } => (*out_dim, *in_dim),
        }
    }

    /// Total device bytes occupied by this linear weight matrix.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Mxfp8 { q, s, .. } | Self::Fp8 { q, s, .. } | Self::Int8 { q, s, .. } => {
                q.byte_len() + s.byte_len()
            }
            Self::Bf16 { w, .. } => w.byte_len(),
        }
    }
}

/// Architecture-generic dense decoder layer weights loaded according to a
/// [`siphon::DecoderArchSpec`] and [`siphon::WeightNameScheme`].
pub struct GenericLayerWeights<B> {
    /// Pre-attention `RMSNorm` weight (`[H]` BF16).
    pub input_norm: B,
    /// Post-attention `RMSNorm` weight (`[H]` BF16).
    ///
    /// For 2-norm architectures (Llama / Qwen 3 / Mistral) this is the pre-FFN norm;
    /// for 4-norm architectures (Gemma 2/3 / Muse Glimmer) this is the post-attention norm
    /// and `pre_ffn_norm` holds the pre-FFN norm.
    pub post_attn_norm: B,
    /// Optional separate pre-FFN `RMSNorm` weight (`[H]` BF16, Gemma 2/3 & Muse Glimmer).
    pub pre_ffn_norm: Option<B>,
    /// Optional post-FFN `RMSNorm` weight (`[H]` BF16, Gemma 2/3 & Muse Glimmer).
    pub post_ffn_norm: Option<B>,
    /// Optional per-head query `RMSNorm` weight (`[head_dim]` BF16, Qwen 3 & Gemma 3).
    pub q_norm: Option<B>,
    /// Optional per-head key `RMSNorm` weight (`[head_dim]` BF16, Qwen 3 & Gemma 3).
    pub k_norm: Option<B>,
    /// Query projection (`[n_q * D, H]`).
    pub q_proj: LinearWeight<B>,
    /// Key projection (`[n_kv * D, H]`).
    pub k_proj: LinearWeight<B>,
    /// Value projection (`[n_kv * D, H]`).
    pub v_proj: LinearWeight<B>,
    /// Optional attention output sigmoid gate projection (`[n_q * D, H]`, Muse Glimmer).
    pub attn_gate_proj: Option<LinearWeight<B>>,
    /// Attention output projection (`[H, n_q * D]`).
    pub o_proj: LinearWeight<B>,
    /// SwiGLU gate projection (`[inter, H]`); `None` for single-gate FFNs such as `DenseRelu2`.
    pub mlp_gate: Option<LinearWeight<B>>,
    /// SwiGLU up projection (`[inter, H]`).
    pub mlp_up: LinearWeight<B>,
    /// SwiGLU down projection (`[H, inter]`).
    pub mlp_down: LinearWeight<B>,
}

impl<B: DeviceBuffer> GenericLayerWeights<B> {
    /// Total device bytes occupied by all weights in this decoder layer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.input_norm.byte_len()
            + self.post_attn_norm.byte_len()
            + self.pre_ffn_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self
                .post_ffn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.q_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self
                .attn_gate_proj
                .as_ref()
                .map_or(0, LinearWeight::byte_len)
            + self.o_proj.byte_len()
            + self.mlp_gate.as_ref().map_or(0, LinearWeight::byte_len)
            + self.mlp_up.byte_len()
            + self.mlp_down.byte_len()
    }
}

/// Single decoder layer weights for dense `W4A16_NVFP4` gated-attention architectures
/// (Muse Glimmer 1.5).
pub struct TargetLayerWeights<B> {
    /// Pre-attention `RMSNorm` weight (`[H]` BF16).
    pub input_norm: B,
    /// Post-attention `RMSNorm` weight (`[H]` BF16).
    pub post_attn_norm: B,
    /// Pre-FFN `RMSNorm` weight (`[H]` BF16).
    pub pre_ffn_norm: B,
    /// Post-FFN `RMSNorm` weight (`[H]` BF16).
    pub post_ffn_norm: B,
    /// Query projection (`[n_q * D, H]`).
    pub q_proj: Nvfp4Linear<B>,
    /// Key projection (`[n_kv * D, H]`).
    pub k_proj: Nvfp4Linear<B>,
    /// Value projection (`[n_kv * D, H]`).
    pub v_proj: Nvfp4Linear<B>,
    /// Output sigmoid gate projection (`[n_q * D, H]`).
    pub gate_proj: Nvfp4Linear<B>,
    /// Attention output projection (`[H, n_q * D]`).
    pub o_proj: Nvfp4Linear<B>,
    /// SwiGLU gate projection (`[inter, H]`).
    pub mlp_gate: Nvfp4Linear<B>,
    /// SwiGLU up projection (`[inter, H]`).
    pub mlp_up: Nvfp4Linear<B>,
    /// SwiGLU down projection (`[H, inter]`).
    pub mlp_down: Nvfp4Linear<B>,
}

impl<B: DeviceBuffer> TargetLayerWeights<B> {
    /// Total device bytes occupied by all weights in this decoder layer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.input_norm.byte_len()
            + self.post_attn_norm.byte_len()
            + self.pre_ffn_norm.byte_len()
            + self.post_ffn_norm.byte_len()
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_down.byte_len()
    }
}

/// Dynamic depthwise convolution weights inside a `DFlash-2` drafter block.
pub struct DflashConvWeights<B> {
    /// Static base depthwise kernel (`[H, K]` BF16).
    pub base_kernel: B,
    /// Token-conditioned delta kernel projection (`[proj_out_dim, H]` BF16).
    pub kernel_projection: B,
    /// Output dimension of `kernel_projection`.
    pub proj_out_dim: usize,
}

/// Single `DFlash-2` drafter layer weights parameterized over device buffer type.
pub struct DflashLayerWeights<B> {
    /// Pre-attention `RMSNorm` weight.
    pub input_norm: B,
    /// Post-attention `RMSNorm` weight.
    pub post_attn_norm: B,
    /// Query head `RMSNorm` weight.
    pub q_norm: B,
    /// Key head `RMSNorm` weight.
    pub k_norm: B,
    /// Query projection.
    pub q_proj: DflashLinear<B>,
    /// Key projection.
    pub k_proj: DflashLinear<B>,
    /// Value projection.
    pub v_proj: DflashLinear<B>,
    /// Output projection.
    pub o_proj: DflashLinear<B>,
    /// MLP gate projection.
    pub mlp_gate: DflashLinear<B>,
    /// MLP up projection.
    pub mlp_up: DflashLinear<B>,
    /// MLP down projection.
    pub mlp_down: DflashLinear<B>,
    /// Attention-branch dynamic depthwise convolution weights.
    pub attn_conv: DflashConvWeights<B>,
    /// MLP-branch dynamic depthwise convolution weights.
    pub mlp_conv: DflashConvWeights<B>,
}

/// Per-layer KV cache storage for hybrid SWA + global NoPE models parameterized over buffer type.
pub enum LayerKvCache<B> {
    /// Sliding-window `BF16` ring KV cache (`[max_batch, ring_len, n_kv, head_dim]`).
    SwaBf16 {
        /// Key ring buffer.
        k: B,
        /// Value ring buffer.
        v: B,
    },
    /// Shared global linear `BF16` KV cache (`[capacity, n_kv, head_dim]`).
    GlobalBf16 {
        /// Key slab buffer.
        k: B,
        /// Value slab buffer.
        v: B,
    },
    /// Shared global linear unit-scale `NVFP4` KV cache (`[capacity, n_kv, head_dim / 2]` + scales).
    GlobalNvfp4 {
        /// Packed E2M1 key nibbles.
        k_u8: B,
        /// Per-16 FP8 E4M3 key scales.
        k_sc: B,
        /// Packed E2M1 value nibbles.
        v_u8: B,
        /// Per-16 FP8 E4M3 value scales.
        v_sc: B,
    },
}

impl<B: DeviceBuffer> LayerKvCache<B> {
    /// Total device bytes occupied by this layer's KV cache buffers.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::SwaBf16 { k, v } | Self::GlobalBf16 { k, v } => k.byte_len() + v.byte_len(),
            Self::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => k_u8.byte_len() + k_sc.byte_len() + v_u8.byte_len() + v_sc.byte_len(),
        }
    }
}
