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
    /// Block-128×128 FP8 E4M3 (`weight` `[N, K]` + `weight_scale_inv`/`weight_scale` `[ceil(N/128), ceil(K/128)]` FP32).
    Fp8B128,
    /// Per-tensor or per-row FP8 E4M3 (`weight_scale_inv` / `weight_scale` / `qscale_weight`).
    Fp8,
    /// `compressed-tensors` symmetric packed INT4 group-128 (`weight_packed` `[N, K/8]` `u32` + `weight_scale` `[N, K/128]` `bf16`, zero-point `8`).
    Int4G128,
    /// Per-row symmetric INT8 (`i8` + `f32` scales).
    Int8,
    /// Unquantized `BF16` row-major weights.
    Bf16,
}

/// Auto-detected linear projection weight matrix supporting `NVFP4`, `MXFP8`, `FP8-B128`, `FP8`,
/// `INT4-G128`, `INT8`, and `BF16`, parameterized over device buffer type `B`.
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
    /// Block-128×128 FP8 E4M3 linear weight with FP32 block scales (`[ceil(N/128), ceil(K/128)]`).
    Fp8B128 {
        /// Packed FP8 E4M3fn payloads (`[out_dim, in_dim]`).
        q: B,
        /// Block-128×128 FP32 scales (`[ceil(out_dim/128), ceil(in_dim/128)]`).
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
    /// Symmetric packed INT4 group-128 (`compressed-tensors` `pack-quantized`, zero-point `8`).
    Int4G128 {
        /// Packed 8×4-bit nibbles per `u32` (`[out_dim, ceil(in_dim / 8)]`).
        w_packed: B,
        /// Per-128-element BF16 scales (`[out_dim, ceil(in_dim / 128)]`).
        scales: B,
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
            Self::Fp8B128 { .. } => LinearQuantFormat::Fp8B128,
            Self::Fp8 { .. } => LinearQuantFormat::Fp8,
            Self::Int4G128 { .. } => LinearQuantFormat::Int4G128,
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
            | Self::Fp8B128 {
                out_dim, in_dim, ..
            }
            | Self::Fp8 {
                out_dim, in_dim, ..
            }
            | Self::Int4G128 {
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
            Self::Mxfp8 { q, s, .. }
            | Self::Fp8B128 { q, s, .. }
            | Self::Fp8 { q, s, .. }
            | Self::Int8 { q, s, .. } => q.byte_len() + s.byte_len(),
            Self::Int4G128 {
                w_packed, scales, ..
            } => w_packed.byte_len() + scales.byte_len(),
            Self::Bf16 { w, .. } => w.byte_len(),
        }
    }
}

/// GQA/MHA attention mixer weights for a [`siphon::MixerSpec::GqaAttn`] layer.
pub struct GenericAttnWeights<B> {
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
}

impl<B: DeviceBuffer> GenericAttnWeights<B> {
    /// Total device bytes occupied by all attention mixer weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.q_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self
                .attn_gate_proj
                .as_ref()
                .map_or(0, LinearWeight::byte_len)
            + self.o_proj.byte_len()
    }
}

/// Mamba-2 SSM mixer weights for a [`siphon::MixerSpec::Mamba2`] layer.
pub struct GenericMamba2Weights<B> {
    /// Combined input projection (`[d_inner + conv_dim + num_heads, H]`): `[z, x, B, C, dt]`.
    pub in_proj: LinearWeight<B>,
    /// Output projection (`[H, d_inner]`).
    pub out_proj: LinearWeight<B>,
    /// Depthwise causal conv1d weights in F32 (`[conv_dim, conv_kernel]`).
    pub conv1d_w: B,
    /// Depthwise causal conv1d bias in F32 (`[conv_dim]`; dummy 4-byte zero buffer when unused).
    pub conv1d_b: B,
    /// Whether `conv1d_b` is active (`has_bias` scalar flag).
    pub has_conv_bias: bool,
    /// Discretization time-step bias in F32 (`[num_heads]`).
    pub dt_bias: B,
    /// Precomputed `-exp(A_log)` SSM decay rates in F32 (`[num_heads]`).
    pub a_neg: B,
    /// Skip connection parameter `D` in F32 (`[num_heads]`).
    pub d_skip: B,
    /// Gated RMSNorm weights in F32 (`[d_inner]`).
    pub norm_w: B,
}

impl<B: DeviceBuffer> GenericMamba2Weights<B> {
    /// Total device bytes occupied by all Mamba-2 mixer weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.in_proj.byte_len()
            + self.out_proj.byte_len()
            + self.conv1d_w.byte_len()
            + self.conv1d_b.byte_len()
            + self.dt_bias.byte_len()
            + self.a_neg.byte_len()
            + self.d_skip.byte_len()
            + self.norm_w.byte_len()
    }
}

/// Up-to-4-stream wide residual connection logits for one sub-block (`ResidualSpec::Wide`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WideConnLogits {
    /// Per-stream read logits (`sigmoid(read[s])`).
    pub read: [f32; 4],
    /// Per-stream write logits (`2.0 * sigmoid(write[s])`).
    pub write: [f32; 4],
    /// Per-stream retention logits (`1.0 - max_forget * sigmoid(-retention[s])`).
    pub retention: [f32; 4],
}

/// Gated Delta Product (GDP) recurrent mixer weights for a [`siphon::MixerSpec::Gdp`] layer.
pub struct GenericGdpWeights<B> {
    /// Concatenated `[wq; wk; wv; wo_gate]` projection (`[conv_dim + out_dim, H]`).
    pub wqkv_gate: LinearWeight<B>,
    /// Concatenated `[w_decay; w_beta]` projection (`[n_v_heads * (1 + num_householder), H]`).
    pub w_decay_beta: LinearWeight<B>,
    /// Concatenated `[q_conv1d; k_conv1d; v_conv1d]` depthwise causal conv weights (`[conv_dim, K]` BF16).
    pub conv_w: B,
    /// Log-decay rates `A_log` in F32 (`[n_v_heads]`).
    pub a_log: B,
    /// Discretization bias `dt_bias` in F32 (`[n_v_heads]`).
    pub dt_bias: B,
    /// Mamba-2 gated RMSNorm weights `o_norm` in BF16 (`[n_v_heads * v_head_dim]`).
    pub o_norm_w: B,
    /// Output projection (`[H, n_v_heads * v_head_dim]`).
    pub o_proj: LinearWeight<B>,
}

impl<B: DeviceBuffer> GenericGdpWeights<B> {
    /// Total device bytes occupied by all GDP mixer weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.wqkv_gate.byte_len()
            + self.w_decay_beta.byte_len()
            + self.conv_w.byte_len()
            + self.a_log.byte_len()
            + self.dt_bias.byte_len()
            + self.o_norm_w.byte_len()
            + self.o_proj.byte_len()
    }
}

/// Lightning indexer weights for a DeepSeek Sparse Attention (`DSA`) layer.
pub struct GenericDsaIndexerWeights<B> {
    /// Pre-indexer query LayerNorm weight (`[H]` BF16).
    pub q_input_norm_w: B,
    /// Pre-indexer query LayerNorm bias (`[H]` BF16).
    pub q_input_norm_b: B,
    /// Indexer query projection (`[idx_heads * idx_dim, H]`).
    pub wq_b: LinearWeight<B>,
    /// Concatenated `[wk; weights_proj]` projection (`[idx_dim + idx_heads, H]`).
    pub wk_weights_proj: LinearWeight<B>,
    /// Indexer key LayerNorm weight (`[idx_dim]` BF16).
    pub k_norm_w: B,
    /// Indexer key LayerNorm bias (`[idx_dim]` BF16).
    pub k_norm_b: B,
}

impl<B: DeviceBuffer> GenericDsaIndexerWeights<B> {
    /// Total device bytes occupied by all DSA indexer weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.q_input_norm_w.byte_len()
            + self.q_input_norm_b.byte_len()
            + self.wq_b.byte_len()
            + self.wk_weights_proj.byte_len()
            + self.k_norm_w.byte_len()
            + self.k_norm_b.byte_len()
    }
}

/// DeepSeek Sparse Attention (`DSA`) MQA mixer weights for [`siphon::MixerSpec::SparseAttn`].
pub struct GenericDsaWeights<B> {
    /// Concatenated `[wq; wk; wv]` projection (`[(n_q + 2 * n_kv) * head_dim, H]`).
    pub wqkv: LinearWeight<B>,
    /// Output projection (`[H, n_q * head_dim]`).
    pub o_proj: LinearWeight<B>,
    /// Optional lightning indexer weights (present when `has_indexer == true`).
    pub indexer: Option<GenericDsaIndexerWeights<B>>,
}

impl<B: DeviceBuffer> GenericDsaWeights<B> {
    /// Total device bytes occupied by all DSA mixer weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.wqkv.byte_len()
            + self.o_proj.byte_len()
            + self
                .indexer
                .as_ref()
                .map_or(0, GenericDsaIndexerWeights::byte_len)
    }
}

/// Independent Hyper-Connection (`ResidualSpec::Ihc`) FP32 weights for one sub-block or
/// final stream collapse head (`[2*S, S*H]`, `[2*S]`, `[2]`).
pub struct GenericIhcWeights<B> {
    /// Mixing projection weights (`[2 * streams, streams * hidden]` FP32).
    pub fn_w: B,
    /// Per-stream additive bias (`[2 * streams]` FP32; `[0..S]` = pre, `[S..2S]` = post).
    pub base: B,
    /// `[pre_scale, post_scale]` scalar pair (`[2]` FP32).
    pub scale: B,
}

impl<B: DeviceBuffer> GenericIhcWeights<B> {
    /// Total device bytes occupied by this iHC weight set.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.fn_w.byte_len() + self.base.byte_len() + self.scale.byte_len()
    }
}

/// Compressed gated lightning-indexer weights for `MixerSpec::Mla` (e.g. Hy4.1-flash 4× pooler).
pub struct GenericCompressedIndexerWeights<B> {
    /// Query projection from `q_resid` (`[index_n_heads * index_head_dim, q_lora_rank]`).
    pub wq_b: LinearWeight<B>,
    /// Token key projection (`[index_head_dim, hidden_size]`).
    pub wk: LinearWeight<B>,
    /// Token key RMSNorm weight (`[index_head_dim]` BF16).
    pub k_norm_w: B,
    /// Head weighting projection (`[index_n_heads, hidden_size]`).
    pub weights_proj: LinearWeight<B>,
    /// FP32 key-compressor value projection (`[index_head_dim, index_head_dim]` FP32).
    pub pool_v_w: B,
    /// FP32 key-compressor gate projection (`[index_head_dim, index_head_dim]` FP32).
    pub pool_g_w: B,
    /// FP32 key-compressor position bias (`[kpool, index_head_dim]` FP32).
    pub pool_pos_bias: B,
    /// FP32 key-compressor output RMSNorm weight (`[index_head_dim]` FP32).
    pub pool_norm_w: B,
}

impl<B: DeviceBuffer> GenericCompressedIndexerWeights<B> {
    /// Total device bytes occupied by this compressed indexer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.wq_b.byte_len()
            + self.wk.byte_len()
            + self.k_norm_w.byte_len()
            + self.weights_proj.byte_len()
            + self.pool_v_w.byte_len()
            + self.pool_g_w.byte_len()
            + self.pool_pos_bias.byte_len()
            + self.pool_norm_w.byte_len()
    }
}

/// Multi-Head Latent Attention (`MixerSpec::Mla`) weights supporting absorbed compressed KV,
/// optional output sigmoid gate, per-head learnable sinks, and optional compressed indexer.
pub struct GenericMlaWeights<B> {
    /// Query LoRA down-projection (`[q_lora_rank, hidden_size]`), if `q_lora_rank` is set.
    pub q_a_proj: Option<LinearWeight<B>>,
    /// Query LoRA RMSNorm weight (`[q_lora_rank]` BF16), if `q_lora_rank` is set.
    pub q_a_norm: Option<B>,
    /// Query LoRA up-projection (`[n_q * (qk_nope + qk_rope), q_lora_rank]`), or direct `q_proj`.
    pub q_b_proj: LinearWeight<B>,
    /// Joint compressed KV + shared RoPE key down-projection (`[kv_lora_rank + qk_rope, hidden_size]`).
    pub kv_a_proj_with_mqa: LinearWeight<B>,
    /// Compressed KV latent RMSNorm weight (`[kv_lora_rank]` BF16).
    pub kv_a_norm: B,
    /// Stacked absorbed key projection matrices `W_kc^T` (`[n_q, kv_lora_rank, qk_nope]` BF16).
    pub w_kc_t: B,
    /// Stacked absorbed value projection matrices `W_vc` (`[n_q, v_head_dim, kv_lora_rank]` BF16).
    pub w_vc: B,
    /// Optional attention output sigmoid gate (`[n_q * v_head_dim, hidden_size]`).
    pub gate_proj: Option<LinearWeight<B>>,
    /// Attention output projection (`[hidden_size, n_q * v_head_dim]`).
    pub o_proj: LinearWeight<B>,
    /// Per-head learnable attention sinks (`[n_q]` FP32; `-1e30` dummy when disabled).
    pub sinks: B,
    /// Optional compressed gated sparse indexer (`indexed_attention` layers).
    pub indexer: Option<GenericCompressedIndexerWeights<B>>,
}

impl<B: DeviceBuffer> GenericMlaWeights<B> {
    /// Total device bytes occupied by this MLA mixer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.q_a_proj.as_ref().map_or(0, LinearWeight::byte_len)
            + self.q_a_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.q_b_proj.byte_len()
            + self.kv_a_proj_with_mqa.byte_len()
            + self.kv_a_norm.byte_len()
            + self.w_kc_t.byte_len()
            + self.w_vc.byte_len()
            + self.gate_proj.as_ref().map_or(0, LinearWeight::byte_len)
            + self.o_proj.byte_len()
            + self.sinks.byte_len()
            + self
                .indexer
                .as_ref()
                .map_or(0, GenericCompressedIndexerWeights::byte_len)
    }
}

/// Sequence-mixing operator weights for one generic decoder layer.
pub enum GenericMixerWeights<B> {
    /// No sequence mixer (pure FFN / MoE block, e.g. Nemotron-H `E` / `-` layers).
    None,
    /// Grouped-Query Attention mixer weights.
    GqaAttn(GenericAttnWeights<B>),
    /// Multi-Head Latent Attention (Gated SWA / Sparse Indexed MLA) weights.
    Mla(GenericMlaWeights<B>),
    /// Mamba-2 State Space Model mixer weights.
    Mamba2(GenericMamba2Weights<B>),
    /// Gated Delta Product (GDP) linear-attention mixer weights (Mistral 5).
    Gdp(GenericGdpWeights<B>),
    /// DeepSeek Sparse Attention (DSA) MQA + optional lightning indexer weights (Mistral 5).
    SparseDsa(GenericDsaWeights<B>),
}

impl<B: DeviceBuffer> GenericMixerWeights<B> {
    /// Total device bytes occupied by this mixer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::GqaAttn(a) => a.byte_len(),
            Self::Mla(m) => m.byte_len(),
            Self::Mamba2(m) => m.byte_len(),
            Self::Gdp(g) => g.byte_len(),
            Self::SparseDsa(d) => d.byte_len(),
        }
    }
}

/// Dense FFN weights (`DenseSwiGlu` or `DenseRelu2`).
pub struct GenericDenseFfnWeights<B> {
    /// SwiGLU gate projection (`[inter, H]`); `None` for single-gate FFNs such as `DenseRelu2`.
    pub gate: Option<LinearWeight<B>>,
    /// Up projection (`[inter, H]`).
    pub up: LinearWeight<B>,
    /// Down projection (`[H, inter]`).
    pub down: LinearWeight<B>,
}

impl<B: DeviceBuffer> GenericDenseFfnWeights<B> {
    /// Total device bytes occupied by this dense FFN.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.gate.as_ref().map_or(0, LinearWeight::byte_len)
            + self.up.byte_len()
            + self.down.byte_len()
    }
}

/// Host-resident byte slab backing an offloaded 3D MoE expert tensor (zero-copy `MmapSlice`
/// when stored natively in the checkpoint, or owned `Vec<u8>` when dtype-converted on load).
#[derive(Debug, Clone)]
pub enum HostSlabBytes {
    /// Zero-copy read-only memory-mapped slice into a `.safetensors` shard.
    Mmap(siphon::MmapSlice),
    /// Owned host-RAM byte buffer (used when scales are promoted from F16/F32 to BF16).
    Owned(Vec<u8>),
}

impl HostSlabBytes {
    /// Borrows the raw byte slice.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }

    /// Length in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Mmap(m) => m.len(),
            Self::Owned(v) => v.len(),
        }
    }

    /// Whether empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Contiguous stacked routed-expert weight slab (`[num_experts, out_dim, in_dim]`).
pub enum StackedExpertWeights<B> {
    /// Contiguous row-major BF16 slab (`num_experts * out_dim * in_dim * 2` bytes).
    Bf16 {
        /// Packed BF16 expert slab.
        w: B,
        /// Number of experts (`E`).
        num_experts: usize,
        /// Per-expert output dimension (`out_dim`).
        out_dim: usize,
        /// Per-expert input dimension (`in_dim`).
        in_dim: usize,
    },
    /// Contiguous ModelOpt NVFP4 slab (`[E * out_dim, in_dim / 2]` + `[E * out_dim, in_dim / 16]`).
    Nvfp4 {
        /// Packed E2M1 nibble slab.
        w_u8: B,
        /// Packed FP8 E4M3 block-16 scale slab.
        sc_u8: B,
        /// Shared second-level global scale (`weight_scale_2`).
        gs2: f32,
        /// Number of experts (`E`).
        num_experts: usize,
        /// Per-expert output dimension (`out_dim`).
        out_dim: usize,
        /// Per-expert input dimension (`in_dim`).
        in_dim: usize,
    },
    /// Contiguous `compressed-tensors` symmetric packed INT4 group-128 3D slab
    /// (`[E, out_dim, ceil(in_dim / 8)]` `u32` + `[E, out_dim, ceil(in_dim / 128)]` `bf16`).
    Int4G128 {
        /// Packed 8×4-bit nibbles per `u32` slab.
        w_packed: B,
        /// Per-128-element BF16 scale slab.
        scales: B,
        /// Number of experts (`E`).
        num_experts: usize,
        /// Per-expert output dimension (`2 * inter_dim` for `gate_up`, `hidden_dim` for `down`).
        out_dim: usize,
        /// Per-expert input dimension (`hidden_dim` for `gate_up`, `inter_dim` for `down`).
        in_dim: usize,
    },
    /// Zero-copy host-mmap-backed `compressed-tensors` symmetric packed INT4 group-128 3D slab
    /// streamed on demand into a shared GPU SLRU expert cache when full slabs exceed VRAM.
    Int4G128HostOffloaded {
        /// Zero-copy memory-mapped packed nibble slab.
        w_packed: siphon::MmapSlice,
        /// Host-resident BF16 scale slab (zero-copy mmap when checkpoint stores BF16).
        scales: HostSlabBytes,
        /// Number of experts (`E`).
        num_experts: usize,
        /// Per-expert output dimension (`2 * inter_dim` for `gate_up`, `hidden_dim` for `down`).
        out_dim: usize,
        /// Per-expert input dimension (`hidden_dim` for `gate_up`, `inter_dim` for `down`).
        in_dim: usize,
    },
}

impl<B: DeviceBuffer> StackedExpertWeights<B> {
    /// Total device bytes occupied by this stacked expert slab (`0` for host-offloaded slabs).
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.byte_len(),
            Self::Nvfp4 { w_u8, sc_u8, .. } => w_u8.byte_len() + sc_u8.byte_len(),
            Self::Int4G128 {
                w_packed, scales, ..
            } => w_packed.byte_len() + scales.byte_len(),
            Self::Int4G128HostOffloaded { .. } => 0,
        }
    }
}

/// Sparse Mixture-of-Experts FFN weights with contiguous stacked routed-expert slabs.
pub struct GenericMoeWeights<B> {
    /// Optional pre-mixer shortcut read logits for wide-residual MoE (Mistral 5).
    pub shortcut_read: Option<[f32; 4]>,
    /// Optional pre-mixer shortcut RMSNorm weight (`[H]` BF16, Mistral 5).
    pub shortcut_norm_w: Option<B>,
    /// Router projection (`[num_experts, H]`).
    pub router_w: LinearWeight<B>,
    /// Sigmoid score correction bias in F32 (`[num_experts]`).
    pub router_bias: B,
    /// Optional latent bottleneck down-projection (`[latent_dim, H]`, Mistral 5).
    pub latent_down: Option<LinearWeight<B>>,
    /// Optional post-expert latent RMSNorm weight (`[latent_dim]` BF16, Mistral 5).
    pub latent_norm_w: Option<B>,
    /// Optional latent bottleneck up-projection (`[H, latent_dim]`, Mistral 5).
    pub latent_up: Option<LinearWeight<B>>,
    /// Stacked routed-expert up/w1 projection (`[num_experts, expert_inter, expert_in]`).
    pub expert_up_slab: StackedExpertWeights<B>,
    /// Stacked routed-expert down/w2 projection (`[num_experts, expert_in, expert_inter]`).
    pub expert_down_slab: StackedExpertWeights<B>,
    /// Optional shared-expert SwiGLU gate projection (`[shared_inter, H]`).
    pub shared_gate: Option<LinearWeight<B>>,
    /// Optional shared-expert up projection (`[shared_inter, H]`).
    pub shared_up: Option<LinearWeight<B>>,
    /// Optional shared-expert down projection (`[H, shared_inter]`).
    pub shared_down: Option<LinearWeight<B>>,
}

impl<B: DeviceBuffer> GenericMoeWeights<B> {
    /// Total device bytes occupied by all MoE router, routed-expert, and shared-expert weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.shortcut_norm_w
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
            + self.router_w.byte_len()
            + self.router_bias.byte_len()
            + self.latent_down.as_ref().map_or(0, LinearWeight::byte_len)
            + self
                .latent_norm_w
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.latent_up.as_ref().map_or(0, LinearWeight::byte_len)
            + self.expert_up_slab.byte_len()
            + self.expert_down_slab.byte_len()
            + self.shared_gate.as_ref().map_or(0, LinearWeight::byte_len)
            + self.shared_up.as_ref().map_or(0, LinearWeight::byte_len)
            + self.shared_down.as_ref().map_or(0, LinearWeight::byte_len)
    }
}

/// Feed-forward operator weights for one generic decoder layer.
#[expect(
    clippy::large_enum_variant,
    reason = "stored once per layer in a small Vec; Moe carries stacked expert descriptors inline without extra heap indirection"
)]
pub enum GenericFfnWeights<B> {
    /// Dense SwiGLU or ReLU² FFN weights.
    Dense(GenericDenseFfnWeights<B>),
    /// Sparse Mixture-of-Experts FFN weights.
    Moe(GenericMoeWeights<B>),
}

impl<B: DeviceBuffer> GenericFfnWeights<B> {
    /// Total device bytes occupied by this FFN.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Dense(d) => d.byte_len(),
            Self::Moe(m) => m.byte_len(),
        }
    }
}

/// Architecture-generic decoder layer weights loaded according to a
/// [`siphon::DecoderArchSpec`] and [`siphon::WeightNameScheme`].
pub struct GenericLayerWeights<B> {
    /// Pre-mixer `RMSNorm` weight (`[H]` BF16), present when `layer.pre_mixer_norm.is_some()`.
    pub input_norm: Option<B>,
    /// Post-mixer (or 2-norm shared pre-FFN) `RMSNorm` weight (`[H]` BF16).
    pub post_attn_norm: Option<B>,
    /// Optional separate pre-FFN `RMSNorm` weight (`[H]` BF16, Gemma 2/3, Muse Glimmer, Nemotron-H).
    pub pre_ffn_norm: Option<B>,
    /// Optional post-FFN `RMSNorm` weight (`[H]` BF16, Gemma 2/3 & Muse Glimmer).
    pub post_ffn_norm: Option<B>,
    /// Optional wide-residual connection logits for the mixer sub-block (`ResidualSpec::Wide`).
    pub attn_wide: Option<WideConnLogits>,
    /// Optional wide-residual connection logits for the FFN sub-block (`ResidualSpec::Wide`).
    pub ffn_wide: Option<WideConnLogits>,
    /// Optional iHC 4-stream hyper-connection weights for the mixer sub-block (`ResidualSpec::Ihc`).
    pub attn_ihc: Option<GenericIhcWeights<B>>,
    /// Optional iHC 4-stream hyper-connection weights for the FFN sub-block (`ResidualSpec::Ihc`).
    pub ffn_ihc: Option<GenericIhcWeights<B>>,
    /// Sequence mixer weights (`None`, `GqaAttn`, `Mla`, `Mamba2`, `Gdp`, or `SparseDsa`).
    pub mixer: GenericMixerWeights<B>,
    /// Optional feed-forward weights (`Dense` or `Moe`).
    pub ffn: Option<GenericFfnWeights<B>>,
}

impl<B: DeviceBuffer> GenericLayerWeights<B> {
    /// Total device bytes occupied by all weights in this decoder layer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.input_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self
                .post_attn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.pre_ffn_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self
                .post_ffn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self
                .attn_ihc
                .as_ref()
                .map_or(0, GenericIhcWeights::byte_len)
            + self.ffn_ihc.as_ref().map_or(0, GenericIhcWeights::byte_len)
            + self.mixer.byte_len()
            + self.ffn.as_ref().map_or(0, GenericFfnWeights::byte_len)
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

/// Shared device-resident `DFlash-2` drafter weights (`fc`, norms, layers, and selector hidden
/// projection), excluding backend-specific selector codebook residency.
pub struct Dflash2BaseWeights<B> {
    /// Target hidden-tap fusion projection (`[H, 5 * H]`).
    pub fc: DflashLinear<B>,
    /// Post-fusion context `RMSNorm` weight (`[H]` BF16).
    pub hidden_norm: B,
    /// Final drafter `RMSNorm` weight (`[H]` BF16).
    pub final_norm: B,
    /// Drafter transformer layers.
    pub layers: Vec<DflashLayerWeights<B>>,
    /// Candidate selector hidden projection (`[selector_rank, H]` BF16).
    pub sel_hidden_proj: B,
    /// Total device bytes occupied by all fields in this container.
    pub total_bytes: usize,
}

/// Per-layer KV / recurrent state storage for hybrid SWA, global attention, and Mamba-2 models
/// parameterized over device buffer type.
pub enum LayerKvCache<B> {
    /// Stateless layer (e.g. `MixerSpec::None` pure FFN/MoE block).
    None,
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
    /// Per-slot Mamba-2 recurrent depthwise conv1d + SSD state (`F32`).
    Mamba2State {
        /// Per-slot conv1d rolling history (`[max_batch, conv_dim, conv_kernel - 1]` F32).
        conv: B,
        /// Per-slot SSM recurrent state (`[max_batch, num_heads, head_dim, ssm_state_size]` F32).
        ssm: B,
        /// Byte size of one batch slot in `conv`.
        conv_slot_bytes: usize,
        /// Byte size of one batch slot in `ssm`.
        ssm_slot_bytes: usize,
    },
    /// Per-slot Gated Delta Product (GDP) recurrent depthwise conv1d + DeltaRule state (`F32`).
    GdpState {
        /// Per-slot conv1d rolling history (`[max_batch, conv_dim, conv_kernel - 1]` F32).
        conv: B,
        /// Per-slot DeltaRule recurrent state (`[max_batch, n_v_heads, v_head_dim, qk_head_dim]` F32).
        ssm: B,
        /// Byte size of one batch slot in `conv`.
        conv_slot_bytes: usize,
        /// Byte size of one batch slot in `ssm`.
        ssm_slot_bytes: usize,
    },
    /// Shared global linear `BF16` KV cache + optional lightning indexer key cache (`DSA`).
    DsaBf16 {
        /// Key slab buffer (`[capacity, n_kv, head_dim]` BF16).
        k: B,
        /// Value slab buffer (`[capacity, n_kv, head_dim]` BF16).
        v: B,
        /// Optional lightning indexer key cache (`[capacity, idx_dim]` BF16).
        idx_k: Option<B>,
    },
    /// Shared global linear compressed `BF16` MLA latent cache (`[capacity, kv_lora + qk_rope]`)
    /// plus optional compressed-indexer token-key & group-key FP32 caches (`[capacity, idx_dim]`).
    MlaBf16 {
        /// Compressed KV latent + RoPE key slab (`[capacity, kv_lora + qk_rope]` BF16).
        kv: B,
        /// Optional per-token indexer key slab (`[capacity, idx_head_dim]` FP32).
        idx_tok_k: Option<B>,
        /// Optional compressed group key slab (`[capacity, idx_head_dim]` FP32, indexed by `global_base + group_idx`).
        idx_grp_k: Option<B>,
        /// Latest per-slot sparse top-K context indices (`[max_batch][topk]`) shared with `DFly2.1`.
        last_topk: Vec<Vec<i32>>,
        /// Flattened sparse top-K context indices (`[n_toks * topk_width]`) from the most recent
        /// chunk on each slot so `commit_dfly2_anchor(slot, accepted_row)` selects the exact
        /// accepted row's indices when `n_commit < block_size`.
        last_chunk_topk: Vec<Vec<i32>>,
        /// Per-slot `topk_width` corresponding to `last_chunk_topk[slot]`.
        last_chunk_topk_width: Vec<usize>,
        /// Optional device-resident per-slot copy of the most recent chunk's `dsa_topk`
        /// (`[n_toks, topk_width]` i32) so `DFly2.1` builds draft attention indices on GPU with
        /// ZERO mid-forward host synchronization at `ctx > index_topk`.
        last_chunk_topk_gpu: Vec<Option<B>>,
        /// Per-slot selected accepted row inside `last_chunk_topk_gpu[slot]`.
        last_chunk_topk_gpu_row: Vec<usize>,
        /// Per-slot flag indicating `ctx <= index_topk` (identity `0..ctx_len` indices on GPU).
        last_chunk_topk_gpu_identity: Vec<bool>,
    },
}

impl<B: DeviceBuffer> LayerKvCache<B> {
    /// Total device bytes occupied by this layer's KV / recurrent state buffers.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::SwaBf16 { k, v } | Self::GlobalBf16 { k, v } => k.byte_len() + v.byte_len(),
            Self::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => k_u8.byte_len() + k_sc.byte_len() + v_u8.byte_len() + v_sc.byte_len(),
            Self::Mamba2State { conv, ssm, .. } | Self::GdpState { conv, ssm, .. } => {
                conv.byte_len() + ssm.byte_len()
            }
            Self::DsaBf16 { k, v, idx_k } => {
                k.byte_len() + v.byte_len() + idx_k.as_ref().map_or(0, DeviceBuffer::byte_len)
            }
            Self::MlaBf16 {
                kv,
                idx_tok_k,
                idx_grp_k,
                ..
            } => {
                kv.byte_len()
                    + idx_tok_k.as_ref().map_or(0, DeviceBuffer::byte_len)
                    + idx_grp_k.as_ref().map_or(0, DeviceBuffer::byte_len)
            }
        }
    }
}
