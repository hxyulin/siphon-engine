//! Architecture-agnostic, statically-monomorphized dense decoder runtime
//! ([`GenericDecoderEngine<B: DecoderBackend>`]).
//!
//! Driven directly by [`siphon::DecoderArchSpec`] (auto-parsed from Hugging Face `config.json`),
//! supporting standard dense GQA/MHA models (`Llama 3`, `Qwen 2/3`, `Mistral`) as well as
//! hybrid SWA+Global models (`Gemma 2/3`, `Muse Glimmer 1.5`) with:
//! - Zero dynamic dispatch (`dyn` vtables) in hot token/layer loops,
//! - Shared dynamic global KV pooling ([`SharedKvSpanPool`]) and LRU SWA prefix snapshots,
//! - Chunked prefill, plain decode, batched continuous decoding (`BatchModel`), and sampling,
//! - Live GPU backends for both NVIDIA CUDA (`CudaDecoderBackend`) and Apple Silicon Metal
//!   (`MetalDecoderBackend`).

mod common;
mod cpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda_kernels;
mod decode_graph;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
mod dflash_common;
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod dflash_overlap_tests;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
mod dflash_slots;
mod dflash_unified;
mod dfly2_cpu;
mod dfly2_unified;
mod driver;
mod dsv41_bridge;
mod gqa_host;
mod host_cache;
mod hy41_cpu;
mod hy41_cpu_moe;
mod hy41_engram;
mod hy41_expert_cache;
mod hy41_ops;
mod layer_plan;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod metal_dense_moe;
mod mistral5_cpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod mistral5_cuda;
#[cfg(target_os = "macos")]
mod mistral5_metal;
pub mod pipeline;
pub mod pp_local_dma;
pub mod rdma;
#[cfg(target_os = "linux")]
mod rocm;
mod spec_adapter;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod tp_cuda;
pub mod transport;
mod unified;
mod unified_ffn;
mod unified_layers;
#[cfg(feature = "vulkan")]
mod vulkan;

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, DecoderArchSpec, DecoderKvMode, Dflash2StepResult,
    MixerSpec, NormKind, PosEncSpec, QkNormSpec, SamplingParams, SpecStepOutput,
    vision::PreparedImage,
};

use self::host_cache::HostCache;
pub use self::host_cache::HostCacheConfig;
use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2Stats, Dflash2VerifyOutcome, verify_dflash2_greedy,
        verify_dflash2_stochastic,
    },
    host_sampling::{argmax_f32, sample_logits_host},
    kv_pool::{PrefixReusePlan, SharedKvSpanPool, SwaPrefixSnapshot, plan_snapshot_cuts},
    nvfp4_host::bf16_bits_to_f32,
};

pub use self::cpu::{CpuDecoderBackend, GenericCpuDecoderModel};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use self::cuda::{CudaDecoderBackend, GenericCudaDecoderModel};
pub use self::dfly2_cpu::Dfly2DraftOutput;
pub use self::dsv41_bridge::{Dsv41GenericBackend, GenericDsv41DecoderModel, HybridDecoderBackend};
#[cfg(target_os = "macos")]
pub use self::metal::{GenericMetalDecoderModel, MetalDecoderBackend};
pub use self::pipeline::{PipelineDecoderBackend, PipelineDecoderEngine};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use self::pp_local_dma::CudaPinnedStageLink;
pub use self::pp_local_dma::{
    DEFAULT_STAGE_DMA_SLOTS, LocalCudaStageLink, STAGE_DMA_ALIGN_BYTES, StageDmaGeometry,
    StageDmaRing, StageDmaTicket, StageLinkMode,
};
pub use self::rdma::{
    DEFAULT_RDMA_SLAB_BYTES, IbvApi, RdmaAllReduce, RdmaDeviceInfo, RdmaLink, RdmaQpInfo,
    RdmaStageTransport, RdmaTransport, probe_rdma_devices, serve_rdma_stage_worker,
    serve_rdma_stage_worker_forever,
};
#[cfg(target_os = "linux")]
pub use self::rocm::{GenericRocmDecoderModel, RocmDecoderBackend};
pub use self::spec_adapter::{Dflash2EngineDrafter, Dfly2EngineDrafter};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use self::tp_cuda::{GenericTpCudaDecoderModel, TpCudaDecoderBackend};
pub use self::transport::{
    ActivationWireFormat, LocalChannelTransport, OwnedKvAddressing, PendingStageForward,
    StageForwardInput, StageForwardOutput, StageHandshake, StageTransport, TcpStageTransport,
    serve_tcp_stage_worker, serve_tcp_stage_worker_forever,
};
#[cfg(feature = "vulkan")]
pub use self::vulkan::{GenericVulkanDecoderModel, VulkanDecoderBackend};

/// Contiguous layer range `[start_layer, end_layer)` assigned to one pipeline stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageRange {
    /// Inclusive first global layer index owned by this stage.
    pub start_layer: usize,
    /// Exclusive end global layer index owned by this stage.
    pub end_layer: usize,
    /// Total number of decoder layers in the full model.
    pub total_layers: usize,
    /// Whether this stage owns the token embedding table (stage 0 in a pipeline).
    pub has_embed: bool,
    /// Whether this stage owns `final_norm` and `lm_head` (the tail stage in a pipeline).
    pub has_lm_head: bool,
}

impl StageRange {
    /// Returns a full-model stage covering all `0..total_layers` with both embeddings and LM head.
    #[inline]
    #[must_use]
    pub const fn full(total_layers: usize) -> Self {
        Self {
            start_layer: 0,
            end_layer: total_layers,
            total_layers,
            has_embed: true,
            has_lm_head: true,
        }
    }

    /// Number of decoder layers owned by this stage.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end_layer.saturating_sub(self.start_layer)
    }

    /// Returns `true` if this stage owns zero layers.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start_layer >= self.end_layer
    }

    /// Returns `true` when this stage covers the entire model (all layers, embeddings, and LM head).
    #[inline]
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.start_layer == 0
            && self.end_layer == self.total_layers
            && self.has_embed
            && self.has_lm_head
    }

    /// Validates that this stage covers a non-empty subrange within `0..total_layers`.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.total_layers > 0, "StageRange total_layers must be > 0");
        ensure!(
            self.start_layer < self.end_layer,
            "StageRange must be non-empty (got {}..{})",
            self.start_layer,
            self.end_layer
        );
        ensure!(
            self.end_layer <= self.total_layers,
            "StageRange end_layer {} exceeds total_layers {}",
            self.end_layer,
            self.total_layers
        );
        Ok(())
    }

    /// Splits `total_layers` as evenly as possible across `num_stages` contiguous stages.
    pub fn split_even(total_layers: usize, num_stages: usize) -> Result<Vec<Self>> {
        ensure!(total_layers > 0, "total_layers must be > 0");
        ensure!(num_stages > 0, "num_stages must be > 0");
        ensure!(
            num_stages <= total_layers,
            "num_stages ({num_stages}) cannot exceed total_layers ({total_layers})"
        );
        let base = total_layers / num_stages;
        let rem = total_layers % num_stages;
        let counts: Vec<usize> = (0..num_stages)
            .map(|i| base + usize::from(i < rem))
            .collect();
        Self::split_by_counts(&counts)
    }

    /// Splits a model into contiguous stages whose layer counts match `counts`
    /// (e.g. `&[20, 32]` for a heterogeneous 52-layer split).
    pub fn split_by_counts(counts: &[usize]) -> Result<Vec<Self>> {
        ensure!(!counts.is_empty(), "stage layer counts must be non-empty");
        for (i, &c) in counts.iter().enumerate() {
            ensure!(c > 0, "stage {i} must own at least one layer (got 0)");
        }
        let total_layers: usize = counts.iter().sum();
        let last_idx = counts.len() - 1;
        let mut stages = Vec::with_capacity(counts.len());
        let mut cursor = 0usize;
        for (i, &c) in counts.iter().enumerate() {
            let end = cursor + c;
            stages.push(Self {
                start_layer: cursor,
                end_layer: end,
                total_layers,
                has_embed: i == 0,
                has_lm_head: i == last_idx,
            });
            cursor = end;
        }
        Ok(stages)
    }
}

/// Input fed into a single pipeline stage's forward pass.
#[derive(Debug, Clone, Copy)]
pub enum StageInput<'a> {
    /// Input token IDs (`tokens.len() == n_toks`), valid only when `stage.has_embed == true`.
    Tokens(&'a [u32]),
    /// Packed row-major BF16 hidden activations (`n_toks * hidden * 2` bytes).
    HiddenBf16(&'a [u8]),
}

/// Default prefill chunk size for [`GenericDecoderEngine`].
pub const DEFAULT_DECODER_PREFILL_CHUNK: usize = 256;

/// Maximum logit rows buffered concurrently by [`GenericDecoderEngine`].
pub const MAX_DECODER_LOGIT_ROWS: usize = 16;

pub use crate::weight_loader::DenseWeightQuant;

/// Load-time configuration for [`GenericDecoderEngine`] backends.
#[derive(Debug, Clone, Copy)]
pub struct DecoderLoadOptions<'a> {
    /// Aggregate shared global KV token capacity across all request slots.
    pub capacity: usize,
    /// Maximum concurrent request slots (`1..=backend_limit`).
    pub max_batch: usize,
    /// Global KV cache precision mode (hybrid NVFP4 global KV activates automatically on
    /// compatible `head_dim=128` weightless-QK NoPE global layers when set to `Nvfp4`).
    pub kv_mode: DecoderKvMode,
    /// Optional external `DFlash-2` speculative drafter checkpoint directory.
    pub dflash_dir: Option<&'a Path>,
    /// Target device ordinal (e.g. CUDA GPU index `0`, `1`, ...). Defaults to `0`.
    pub device_ordinal: usize,
    /// Optional pipeline stage range (`None` loads the full model).
    pub stage: Option<StageRange>,
    /// Optional HuggingFace PEFT LoRA adapter directory or `.safetensors` path.
    pub lora_dir: Option<&'a Path>,
    /// User scale multiplier applied on top of PEFT `lora_alpha / r` (default `1.0`).
    pub lora_scale: f32,
    /// Load-time dynamic quantization policy for eligible dense linear projections.
    pub dense_quant: DenseWeightQuant,
    /// Optional explicit precision override for `lm_head` (`None` inherits from `dense_quant`).
    pub lm_head_quant: Option<DenseWeightQuant>,
    /// Optional diagnostic cap truncating the decoder to the first `N` layers on load.
    pub max_layers: Option<usize>,
}

impl Default for DecoderLoadOptions<'_> {
    fn default() -> Self {
        Self::bf16(4096, 1)
    }
}

impl<'a> DecoderLoadOptions<'a> {
    /// Standard BF16-KV load options without an external speculative drafter.
    #[must_use]
    pub const fn bf16(capacity: usize, max_batch: usize) -> Self {
        Self {
            capacity,
            max_batch,
            kv_mode: DecoderKvMode::Bf16,
            dflash_dir: None,
            device_ordinal: 0,
            stage: None,
            lora_dir: None,
            lora_scale: 1.0,
            dense_quant: DenseWeightQuant::Native,
            lm_head_quant: None,
            max_layers: None,
        }
    }

    /// Sets the target device ordinal (e.g. CUDA GPU index).
    #[must_use]
    pub const fn with_device(mut self, device_ordinal: usize) -> Self {
        self.device_ordinal = device_ordinal;
        self
    }

    /// Restricts loading and execution to the specified contiguous [`StageRange`].
    #[must_use]
    pub const fn with_stage(mut self, stage: StageRange) -> Self {
        self.stage = Some(stage);
        self
    }

    /// Sets the global KV cache precision mode.
    #[must_use]
    pub const fn with_kv_mode(mut self, kv_mode: DecoderKvMode) -> Self {
        self.kv_mode = kv_mode;
        self
    }

    /// Sets an optional external `DFlash-2` speculative drafter directory.
    #[must_use]
    pub const fn with_dflash(mut self, dflash_dir: Option<&'a Path>) -> Self {
        self.dflash_dir = dflash_dir;
        self
    }

    /// Sets an optional HuggingFace PEFT LoRA adapter path and user scale multiplier.
    #[must_use]
    pub const fn with_lora(mut self, lora_dir: Option<&'a Path>, lora_scale: f32) -> Self {
        self.lora_dir = lora_dir;
        self.lora_scale = lora_scale;
        self
    }

    /// Sets the load-time dynamic dense quantization policy.
    #[must_use]
    pub const fn with_dense_quant(mut self, dense_quant: DenseWeightQuant) -> Self {
        self.dense_quant = dense_quant;
        self
    }

    /// Sets an optional explicit quantization override for `lm_head`.
    #[must_use]
    pub const fn with_lm_head_quant(mut self, lm_head_quant: Option<DenseWeightQuant>) -> Self {
        self.lm_head_quant = lm_head_quant;
        self
    }

    /// Truncates the loaded decoder to the first `max_layers` layers (diagnostic/bisect mode).
    #[must_use]
    pub const fn with_max_layers(mut self, max_layers: Option<usize>) -> Self {
        self.max_layers = max_layers;
        self
    }
}

/// Addressing mode for one target forward chunk inside [`DecoderBackend::forward_chunk`].
#[derive(Debug, Clone, Copy)]
pub enum DecoderKvAddressing<'a> {
    /// Single-slot prefill or single-token decode.
    SingleSlot {
        /// Slot index (`0..max_batch`).
        slot: usize,
        /// Starting logical token position inside `slot`.
        pos0: usize,
        /// Starting token offset of `slot` inside the shared global KV slab.
        global_base: usize,
        /// Reserved global KV token limit for `slot`.
        global_limit: usize,
    },
    /// Multi-slot continuous-batching decode (`1` token per active slot).
    BatchedSlots {
        /// Active slot indices.
        slots: &'a [usize],
        /// Current logical token position for each slot in `slots`.
        positions: &'a [usize],
        /// Starting global KV offset for each slot in `slots`.
        global_bases: &'a [usize],
        /// Reserved global KV limit for each slot in `slots`.
        global_limits: &'a [usize],
    },
}

/// One chunk submitted to [`DecoderBackend::forward_prefill_chunks`].
#[derive(Debug, Clone, Copy)]
pub struct DecoderPrefillChunk<'a> {
    /// Input token IDs for this chunk.
    pub tokens: &'a [u32],
    /// KV addressing for this chunk.
    pub kv_mode: DecoderKvAddressing<'a>,
    /// Whether to compute final-norm and `lm_head` logits/argmax for this chunk.
    pub compute_logits: bool,
    /// Whether to compute logits/argmax for every token row (`false` computes only the last row).
    pub all_rows_logits: bool,
    /// Whether to return compact argmax token IDs instead of full FP32 logits.
    pub run_argmax: bool,
}

/// Encoded multimodal vision spans produced before a prefill pass.
pub struct EncodedVisionBatch<V> {
    /// `(prompt_offset, device_embedding_buffer, num_merged_tokens)` tuples.
    pub spans: Vec<(usize, V, usize)>,
    /// Wall-clock seconds spent encoding uncached images.
    pub vision_seconds: f64,
    /// Number of images skipped because they fell inside the cached prefix.
    pub vision_cached: usize,
}

impl<V> Default for EncodedVisionBatch<V> {
    fn default() -> Self {
        Self {
            spans: Vec::new(),
            vision_seconds: 0.0,
            vision_cached: 0,
        }
    }
}

/// Static-dispatch GPU/CPU execution primitives implemented by each generic decoder backend.
pub trait DecoderBackend {
    /// Device-resident encoded vision embedding buffer type (`()` when vision is unsupported).
    type VisionSpan;

    /// Backend identifier reported by [`BatchModel::name`].
    fn backend_name(&self) -> &'static str;

    /// Device / GPU marketing name.
    fn device_name(&self) -> String;

    /// Parsed architecture specification driving this backend.
    fn arch_spec(&self) -> &DecoderArchSpec;

    /// Total weight bytes loaded onto the device.
    fn total_weight_bytes(&self) -> usize;

    /// Maximum concurrent batch size supported by this backend.
    fn max_batch_limit(&self) -> usize;

    /// Effective global KV cache precision mode.
    fn kv_mode(&self) -> DecoderKvMode {
        DecoderKvMode::Bf16
    }

    /// Contiguous pipeline layer range owned by this backend (defaults to the full model).
    fn stage_range(&self) -> StageRange {
        StageRange::full(self.arch_spec().layers.len())
    }

    /// Attached `DFlash-2` speculative drafter geometry, if any.
    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        None
    }

    /// Sliding-window size of an attached `DFlash-2` drafter, if known.
    fn dflash_sliding_window(&self) -> Option<usize> {
        None
    }

    /// Attached `DFly2.1` KV-share / Index-share speculative drafter spec, if any.
    fn dfly2_spec(&self) -> Option<&siphon::Dfly2Spec> {
        None
    }

    /// Runs one `DFly2.1` parallel block draft round for `slot` anchored at `(pos_anchor, anchor_tok)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "DFly2.1 draft round takes slot addressing, anchor token, sampling params, RNG, and logits toggle"
    )]
    fn draft_dfly2_block(
        &mut self,
        _slot: usize,
        _pos_anchor: usize,
        _global_base: usize,
        _anchor_tok: u32,
        _sampling: &SamplingParams,
        _rng: &mut u64,
        _need_logits: bool,
    ) -> Result<Dfly2DraftOutput> {
        bail!("draft_dfly2_block called on backend without an attached DFly2.1 drafter")
    }

    /// Commits row `accepted_row` from the most recent forward chunk as `slot`'s `DFly2.1` anchor
    /// hidden state (used after speculative verify/rollback so the next draft round reads the
    /// exact post-final-norm hidden state of the last accepted token).
    fn commit_dfly2_anchor(&mut self, _slot: usize, _accepted_row: usize) {}

    /// Whether a runtime LoRA adapter is attached to this backend.
    fn has_lora(&self) -> bool {
        false
    }

    /// Sets or clears an optional per-token FuseSpec LoRA active mask for subsequent forward
    /// chunks.
    ///
    /// When `Some(mask)`, token row `t` receives LoRA deltas iff `mask.get(t)` is `Some(&true)`;
    /// masked-off rows (`false`) produce unmodified base-model activations. Pass `None` to apply
    /// LoRA uniformly to every token.
    fn set_lora_token_mask(&mut self, _mask: Option<&[bool]>) {}

    /// Updates `slot`'s `DFlash-2` context KV length (on reset, rewind, or snapshot restore).
    fn set_dflash_ctx_len(&mut self, _slot: usize, _ctx_len: usize) {}

    /// Commits `n_toks` verified target hidden taps starting at `pos0` into `slot`'s `DFlash-2`
    /// context KV.
    fn commit_dflash_context(&mut self, _slot: usize, _pos0: usize, _n_toks: usize) -> Result<()> {
        Ok(())
    }

    /// Keeps the hidden taps of the batched step that just ran (row `i` is `slots[i]`'s token at
    /// `positions[i]`), so each slot's `DFlash-2` context stays complete.
    fn stash_dflash_taps(&mut self, _slots: &[usize], _positions: &[usize]) -> Result<()> {
        Ok(())
    }

    /// Runs one `DFlash-2` draft block pass + candidate selector walk for `slot` anchored at
    /// `anchor`.
    fn draft_dflash_block(
        &mut self,
        _slot: usize,
        _anchor: u32,
        _temp: f32,
        _rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        bail!("draft_dflash_block called on backend without an attached DFlash-2 drafter")
    }

    /// Reads the `n_slots * selector_top_k` candidate IDs produced by the last `draft_dflash_block`.
    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }

    /// Runs lossless stochastic coupled rejection sampling for a verified `DFlash-2` block.
    fn verify_dflash_stochastic(
        &mut self,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let spec = self
            .dflash_spec()
            .ok_or_else(|| anyhow::anyhow!("verify_dflash_stochastic called without drafter"))?;
        let logits = self.read_logits(spec.block_size)?;
        let cand_ids = self.read_dflash_cand_ids()?;
        Ok(verify_dflash2_stochastic(
            &logits,
            &cand_ids,
            &draft.draft_tokens,
            &draft.proposal_q_rows,
            self.arch_spec().vocab,
            spec.selector_top_k,
            sampling,
            rng,
        ))
    }

    /// Encodes any images overlapping `[cached_tokens..)` into device buffers.
    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        _cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        ensure!(
            images.is_empty(),
            "multimodal inputs are not yet supported by the {} backend",
            self.backend_name()
        );
        Ok(EncodedVisionBatch::default())
    }

    /// Waits until the device has finished everything submitted so far.
    fn wait_idle(&mut self) -> Result<()> {
        Ok(())
    }

    /// Optional hook invoked after a multimodal prefill finishes and encoded image buffers drop.
    fn after_vision_prefill(&mut self) {}

    /// Runs the full decoder forward pass for `tokens` into KV caches and logits/argmax scratch.
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()>;

    /// Runs a sequence of prefill chunks in order.
    ///
    /// Defaults to sequential [`Self::forward_chunk`] calls. Pipeline-parallel backends override
    /// this hook to stream chunks concurrently across stages while preserving strict per-stage KV
    /// write order and tail-chunk logits/argmax outputs.
    fn forward_prefill_chunks(&mut self, chunks: &[DecoderPrefillChunk<'_>]) -> Result<()> {
        for chunk in chunks {
            self.forward_chunk(
                chunk.tokens,
                chunk.kv_mode,
                chunk.compute_logits,
                chunk.all_rows_logits,
                chunk.run_argmax,
            )?;
        }
        Ok(())
    }

    /// Runs the full decoder forward pass for `tokens`, splicing any encoded vision embedding
    /// spans overlapping the current chunk into the residual stream before layer 0.
    fn forward_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &Self::VisionSpan, usize)],
    ) -> Result<()> {
        ensure!(
            vision_spans.is_empty(),
            "multimodal vision splicing is not yet supported by the {} backend",
            self.backend_name()
        );
        self.forward_chunk(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
    }

    /// Runs one stage forward pass accepting either input token IDs or packed BF16 hidden
    /// activations (`[n_toks, hidden]`).
    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        match input {
            StageInput::Tokens(tokens) => {
                ensure!(
                    tokens.len() == n_toks,
                    "StageInput::Tokens length {} != n_toks {n_toks}",
                    tokens.len()
                );
                self.forward_chunk(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
            StageInput::HiddenBf16(_) => {
                bail!(
                    "forward_hidden_chunk(HiddenBf16) is not supported by the {} backend",
                    self.backend_name()
                )
            }
        }
    }

    /// Copies the last forward chunk's output hidden activations (`n_toks * hidden * 2` BF16 bytes)
    /// into `dst` for inter-stage pipeline transport.
    fn read_hidden_bf16(&self, _n_toks: usize, _dst: &mut [u8]) -> Result<()> {
        bail!(
            "read_hidden_bf16 is not supported by the {} backend",
            self.backend_name()
        )
    }

    /// Copies `rows` FP32 logit rows (`rows * vocab`) to host memory.
    fn read_logits(&self, rows: usize) -> Result<Vec<f32>>;

    /// Copies `rows` argmax token IDs to host memory.
    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>>;

    /// Copies 1 argmax token ID to host memory (zero heap allocation on hot decode).
    fn read_argmax_one(&self) -> Result<u32> {
        let ids = self.read_argmax(1)?;
        Ok(ids[0])
    }

    /// Returns `(num_swa_layers, swa_slot_bytes)` for host-RAM SWA prefix snapshots.
    /// Global-only architectures return `(0, 0)`.
    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        (0, 0)
    }

    /// Returns per-Mamba-2-layer `(conv_slot_bytes, ssm_slot_bytes)` for host-RAM prefix snapshots.
    fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
        Vec::new()
    }

    /// Returns per-drafter-layer KV ring byte sizes to save in host-RAM prefix snapshots (empty
    /// without a `DFlash-2` drafter).
    fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Returns `true` when prefix snapshots are stored remotely on pipeline stage workers even
    /// though local `swa_snapshot_layout` / `mamba_snapshot_layout` are empty.
    fn has_remote_snapshots(&self) -> bool {
        false
    }

    /// Hook invoked when `slot` is reset or invalidated (e.g. to drop remote worker snapshots).
    fn on_slot_reset(&mut self, _slot: usize) {}

    /// Hook invoked when a cached snapshot with remote handle `snap_id` is evicted from LRU.
    fn on_snapshot_evicted(&mut self, _slot: usize, _snap_id: u64) {}

    /// Copies `slot`'s SWA (+ optional DFlash-2) KV ring buffers from device into `snap`.
    fn copy_swa_snapshot_to_host(
        &mut self,
        _slot: usize,
        _snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        Ok(())
    }

    /// Restores `slot`'s SWA (+ optional DFlash-2) KV ring buffers from `snap` onto device.
    fn restore_swa_snapshot_from_host(
        &mut self,
        _slot: usize,
        _snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        Ok(())
    }

    /// Bytes per token position of every global KV plane, or `None` if the backend cannot copy a
    /// slot's whole state to host memory and back. A backend that returns `Some` keeps no per-slot
    /// state besides these planes and what [`SwaPrefixSnapshot`] holds.
    fn global_kv_row_bytes(&mut self) -> Option<Vec<usize>> {
        None
    }

    /// Copies global KV rows `first..first + rows` of every plane into `dst`, plane after plane.
    fn copy_global_kv_to_host(
        &mut self,
        _first: usize,
        _rows: usize,
        _dst: &mut [u8],
    ) -> Result<()> {
        bail!("the {} backend has no host cache", self.backend_name())
    }

    /// Copies the first `rows` of the `stored` rows in `src`, as [`Self::copy_global_kv_to_host`]
    /// wrote them, to global KV rows `first..first + rows`.
    fn restore_global_kv_from_host(
        &mut self,
        _first: usize,
        _rows: usize,
        _stored: usize,
        _src: &[u8],
    ) -> Result<()> {
        bail!("the {} backend has no host cache", self.backend_name())
    }

    /// Optional hint to prefetch external Engram / n-gram lookup embeddings for upcoming `tokens`.
    fn prefetch_engram_tokens(&mut self, _tokens: &[u32]) {}

    /// Optional hook to roll back `slot`'s internal device state (SWA rings, Mamba-2, Engram)
    /// to logical position `to_pos`. Global-KV-only backends need no extra device work and may
    /// rely on [`GenericDecoderEngine::rollback_slot`].
    fn rollback_slot(&mut self, _slot: usize, _to_pos: usize) -> Result<()> {
        bail!(
            "rollback_slot is not supported by the {} backend",
            self.backend_name()
        )
    }

    /// Optional unified MoE expert cache telemetry (`None` when all weights are fully resident).
    fn moe_cache_stats(&self) -> Option<crate::moe_cache::MoeCacheStats> {
        None
    }
}

/// A prompt whose first `slots[slot].pos` tokens are in the KV cache.
struct UnfinishedPrefill<V> {
    tokens: Vec<u32>,
    cache_key: Vec<u32>,
    /// Positions after which to save a prefix snapshot.
    snap_cuts: Vec<usize>,
    vision: EncodedVisionBatch<V>,
    cached_tokens: usize,
    sampling: SamplingParams,
}

/// Statically-monomorphized generic decoder engine driven by [`DecoderArchSpec`].
pub struct GenericDecoderEngine<B: DecoderBackend> {
    backend: B,
    spec: DecoderArchSpec,
    capacity: usize,
    max_batch: usize,
    max_chunk: usize,
    swa_window: usize,
    has_mamba2: bool,
    slots: SharedKvSpanPool,
    prefills: Vec<Option<UnfinishedPrefill<B::VisionSpan>>>,
    dflash_stats: Dflash2Stats,
    host_cache: Option<HostCache>,
}

impl<B: DecoderBackend> GenericDecoderEngine<B> {
    /// Wraps a constructed [`DecoderBackend`] with unified KV span pooling, prefix caching,
    /// chunked prefill, plain/batched decode, and `BatchModel` continuous batching.
    pub fn from_backend(
        backend: B,
        capacity: usize,
        max_batch: usize,
        max_chunk: usize,
    ) -> Result<Self> {
        let spec = backend.arch_spec().clone();
        spec.validate()?;
        let min_window = spec
            .layers
            .iter()
            .filter_map(|l| match l.mixer {
                MixerSpec::GqaAttn { window, .. } => window,
                _ => None,
            })
            .min();
        let swa_window = min_window.unwrap_or(usize::MAX);
        let has_mamba2 = spec.has_mamba2()
            || spec
                .layers
                .iter()
                .any(|l| matches!(l.mixer, MixerSpec::Gdp { .. }))
            || Dsv41GenericBackend::is_deepseek_v41(&spec);
        let cap = capacity.max(min_window.unwrap_or(1));
        let max_batch = max_batch.clamp(1, backend.max_batch_limit().min(MAX_DECODER_LOGIT_ROWS));
        let slots = SharedKvSpanPool::new(max_batch, cap);
        let swa_chunk_cap = if min_window.is_some() {
            swa_window.min(siphon::SWA_RING_EXTRA + 1)
        } else {
            usize::MAX
        };
        Ok(Self {
            backend,
            spec,
            capacity: cap,
            max_batch,
            // Never exceed the SWA ring's safe bulk-append slack (`window - 1 + chunk <= ring_cap`)
            // so later tokens in a chunk cannot overwrite still-visible history for earlier tokens.
            max_chunk: max_chunk.min(swa_chunk_cap).max(1),
            swa_window,
            has_mamba2,
            slots,
            prefills: (0..max_batch).map(|_| None).collect(),
            dflash_stats: Dflash2Stats::default(),
            host_cache: None,
        })
    }

    /// Shared reference to the underlying backend.
    #[inline]
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable reference to the underlying backend.
    #[inline]
    #[must_use]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Architecture specification driving this engine.
    #[inline]
    #[must_use]
    pub const fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    /// Device / GPU marketing name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.backend.device_name()
    }

    /// Total device weight bytes.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.backend.total_weight_bytes()
    }

    /// Effective global KV cache precision mode.
    #[inline]
    #[must_use]
    pub fn kv_mode(&self) -> DecoderKvMode {
        self.backend.kv_mode()
    }

    /// Whether a `DFlash-2` speculative drafter is attached.
    #[inline]
    #[must_use]
    pub fn has_dflash(&self) -> bool {
        self.backend.dflash_spec().is_some()
    }

    /// Whether a `DFly2.1` KV-share / Index-share speculative drafter is attached.
    #[inline]
    #[must_use]
    pub fn has_dfly2(&self) -> bool {
        self.backend.dfly2_spec().is_some()
    }

    /// Whether a runtime LoRA adapter is attached.
    #[inline]
    #[must_use]
    pub fn has_lora(&self) -> bool {
        self.backend.has_lora()
    }

    /// Sets or clears a per-token FuseSpec LoRA active mask on the underlying backend.
    pub fn set_lora_token_mask(&mut self, mask: Option<&[bool]>) {
        self.backend.set_lora_token_mask(mask);
    }

    /// Cumulative `DFlash-2` speculative decoding statistics.
    #[inline]
    #[must_use]
    pub const fn dflash_stats(&self) -> &Dflash2Stats {
        &self.dflash_stats
    }

    /// Maximum concurrent request slots.
    #[inline]
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Aggregate shared global KV token capacity.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current sequence position of slot 0.
    #[inline]
    #[must_use]
    pub fn position(&self) -> usize {
        self.slots[0].pos
    }

    /// Current sequence position of `slot`.
    #[inline]
    #[must_use]
    pub fn slot_position(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.pos)
    }

    /// Resets KV state for slot 0.
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    /// Resets KV position and live token tracking for `slot`.
    pub fn reset_slot(&mut self, slot: usize) {
        self.slots[slot].invalidate();
        self.backend.set_dflash_ctx_len(slot, 0);
        self.backend.on_slot_reset(slot);
    }

    /// Empties `slots` if their forward pass failed: it may have overwritten part of their state,
    /// so neither the next prompt nor the host cache may reuse it.
    fn drop_failed<T>(&mut self, slots: &[usize], result: Result<T>) -> Result<T> {
        if result.is_err() {
            for &slot in slots {
                self.reset_slot(slot);
            }
        }
        result
    }

    /// Rolls back `slot` to logical token position `to_pos` (`<= current pos`).
    ///
    /// For global-KV-only architectures (or SWA architectures where `pos <= swa_window`),
    /// rewinds slot position and `DFlash-2` context length cleanly in place; otherwise delegates
    /// to [`DecoderBackend::rollback_slot`].
    pub fn rollback_slot(&mut self, slot: usize, to_pos: usize) -> Result<()> {
        ensure!(
            slot < self.max_batch,
            "rollback_slot: slot {slot} >= max_batch {}",
            self.max_batch
        );
        let cur_pos = self.slots[slot].pos;
        ensure!(
            to_pos <= cur_pos,
            "rollback_slot: target pos {to_pos} > current pos {cur_pos}"
        );
        if to_pos == cur_pos {
            return Ok(());
        }
        if cur_pos <= self.rewind_window() {
            self.slots[slot].truncate(to_pos);
            self.backend.set_dflash_ctx_len(slot, to_pos);
            Ok(())
        } else {
            self.backend.rollback_slot(slot, to_pos)?;
            self.slots[slot].truncate(to_pos);
            self.backend.set_dflash_ctx_len(slot, to_pos);
            Ok(())
        }
    }

    /// Optional unified MoE expert cache telemetry reported by the underlying backend.
    #[inline]
    #[must_use]
    pub fn moe_cache_stats(&self) -> Option<crate::moe_cache::MoeCacheStats> {
        self.backend.moe_cache_stats()
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` without evicting active slots.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        self.slots.can_admit_slot(slot, need_tokens)
    }

    /// How many live tokens a slot may hold and still be rewound in place.
    fn rewind_window(&self) -> usize {
        if self.has_mamba2 {
            return 0;
        }
        let mut w = self.swa_window;
        if self.has_dflash() {
            w = w.min(self.backend.dflash_sliding_window().unwrap_or(0));
        }
        w
    }

    fn capture_swa_snapshot_for_slot(&mut self, slot: usize) -> Result<()> {
        let (swa_layers, swa_slot_bytes) = self.backend.swa_snapshot_layout(slot);
        let mamba_bytes = self.backend.mamba_snapshot_layout(slot);
        let df_bytes = self.backend.dflash_snapshot_layer_bytes();
        if (swa_layers == 0 || swa_slot_bytes == 0)
            && mamba_bytes.is_empty()
            && df_bytes.is_empty()
            && !self.backend.has_remote_snapshots()
        {
            return Ok(());
        }
        let mut snap = self.slots[slot].acquire_snapshot_buffer(
            swa_layers,
            swa_slot_bytes,
            &mamba_bytes,
            &df_bytes,
        );
        if snap.remote_snap_id != 0 {
            let old_id = snap.remote_snap_id;
            snap.remote_snap_id = 0;
            self.backend.on_snapshot_evicted(slot, old_id);
        }
        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.slots[slot].live_tokens);
        self.backend.copy_swa_snapshot_to_host(slot, &mut snap)?;
        self.slots[slot].swa_snaps.insert(snap);
        Ok(())
    }

    fn restore_swa_snapshot_for_slot(&mut self, slot: usize, idx: usize) -> Result<usize> {
        self.slots[slot].swa_snaps.touch(idx);
        let snap_len = {
            let snap = self.slots[slot].swa_snaps.get(idx);
            let res = self.backend.restore_swa_snapshot_from_host(slot, snap);
            let len = snap.tokens.len();
            self.drop_failed(&[slot], res)?;
            len
        };
        self.backend.set_dflash_ctx_len(slot, snap_len);
        self.slots[slot].truncate(snap_len);
        Ok(snap_len)
    }

    /// Prefills `tokens` in chunks on slot 0 and returns the last token's FP32 logits (`[vocab]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.grow_slot(0, tokens.len())?;
        self.slots[0].active = true;
        let chunks = tokens.len().div_ceil(self.max_chunk);
        if chunks > 1 && !self.has_dflash() {
            self.append_chunks_pipelined(0, tokens, tokens, true)?;
            return self.backend.read_logits(1);
        }
        for (i, chunk) in tokens.chunks(self.max_chunk).enumerate() {
            self.append_chunk(0, chunk, chunk, &[], i + 1 == chunks)?;
        }
        self.backend.read_logits(1)
    }

    /// Prefills `tokens` with exact in-place prefix caching on slot 0 and returns
    /// `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_cached_with_images(tokens, tokens, &[])
    }

    /// Prefills `tokens` with optional multimodal images (`(prompt_offset, &PreparedImage)`) and
    /// exact prefix caching on slot 0 keyed by `cache_key`. Returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached_with_images(
        &mut self,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
    ) -> Result<(Vec<f32>, usize)> {
        let (logits, cached, _, _) =
            self.prefill_slot_cached_internal(0, tokens, cache_key, images, &[])?;
        Ok((logits, cached))
    }

    /// Prefills `tokens` on slot 0 and returns FP32 logits for every position
    /// (`[tokens.len() * vocab]`).
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.grow_slot(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.spec.vocab;
        let logit_chunk = self.max_chunk.min(MAX_DECODER_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + logit_chunk).min(tokens.len())];
            let pos0 = self.slots[0].pos;
            let global_base = self.slots[0].global_base;
            let global_limit = self.slots[0].global_limit();
            self.backend.forward_chunk(
                chunk,
                DecoderKvAddressing::SingleSlot {
                    slot: 0,
                    pos0,
                    global_base,
                    global_limit,
                },
                true,
                true,
                false,
            )?;
            self.slots[0].pos += chunk.len();
            self.slots[0].live_tokens.extend_from_slice(chunk);
            let host = self.backend.read_logits(chunk.len())?;
            all.extend_from_slice(&host);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Prefills `tokens` on slot 0 with an explicit per-token FuseSpec LoRA active mask
    /// (`mask.len() == tokens.len()`) and returns FP32 logits for every position
    /// (`[tokens.len() * vocab]`).
    ///
    /// Token `t` receives LoRA deltas iff `mask[t]` is `true`; the mask is always cleared before
    /// returning.
    pub fn prefill_all_logits_with_lora_mask(
        &mut self,
        tokens: &[u32],
        mask: &[bool],
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            mask.len() == tokens.len(),
            "LoRA token mask length {} != tokens length {}",
            mask.len(),
            tokens.len()
        );
        self.grow_slot(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.spec.vocab;
        let logit_chunk = self.max_chunk.min(MAX_DECODER_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        let result = (|| -> Result<()> {
            while offset < tokens.len() {
                let end = (offset + logit_chunk).min(tokens.len());
                let chunk = &tokens[offset..end];
                let mask_chunk = &mask[offset..end];
                let pos0 = self.slots[0].pos;
                let global_base = self.slots[0].global_base;
                let global_limit = self.slots[0].global_limit();
                self.backend.set_lora_token_mask(Some(mask_chunk));
                self.backend.forward_chunk(
                    chunk,
                    DecoderKvAddressing::SingleSlot {
                        slot: 0,
                        pos0,
                        global_base,
                        global_limit,
                    },
                    true,
                    true,
                    false,
                )?;
                self.slots[0].pos += chunk.len();
                self.slots[0].live_tokens.extend_from_slice(chunk);
                let host = self.backend.read_logits(chunk.len())?;
                all.extend_from_slice(&host);
                offset = end;
            }
            Ok(())
        })();
        self.backend.set_lora_token_mask(None);
        result?;
        Ok(all)
    }

    /// Runs a single decode step on slot 0 and returns FP32 logits (`[vocab]`).
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.grow_slot(0, 1)?;
        let pos0 = self.slots[0].pos;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        self.backend.forward_chunk(
            &[token],
            DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            false,
        )?;
        if self.has_dflash() {
            self.backend.commit_dflash_context(0, pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        self.backend.read_logits(1)
    }

    /// Runs a single greedy decode step on slot 0 returning the argmax token ID.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.grow_slot(0, 1)?;
        let pos0 = self.slots[0].pos;
        let global_base = self.slots[0].global_base;
        let global_limit = self.slots[0].global_limit();
        self.backend.forward_chunk(
            &[token],
            DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            true,
        )?;
        if self.has_dflash() {
            self.backend.commit_dflash_context(0, pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        self.backend.read_argmax_one()
    }

    /// Runs one `DFlash-2` speculative draft + target verify round anchored at `anchor_tok`
    /// on slot 0.
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        self.step_dflash2_slot(0, anchor_tok, sampling, rng)
    }

    /// Runs one `DFly2.1` KV-share / Index-share greedy draft + target verify + lossless rollback
    /// round anchored at `anchor_tok` on slot 0, returning `(Dflash2StepResult, Dfly2DraftOutput)`.
    pub fn step_dfly2_greedy(
        &mut self,
        anchor_tok: u32,
    ) -> Result<(Dflash2StepResult, Dfly2DraftOutput)> {
        self.step_dfly2_greedy_slot(0, anchor_tok)
    }

    /// Runs one `DFly2.1` greedy draft + verify + lossless rollback round on `slot`.
    pub fn step_dfly2_greedy_slot(
        &mut self,
        slot: usize,
        anchor_tok: u32,
    ) -> Result<(Dflash2StepResult, Dfly2DraftOutput)> {
        let mut rng = 0u64;
        self.step_dfly2_slot(slot, anchor_tok, &SamplingParams::GREEDY, &mut rng)
    }

    /// Runs one `DFly2.1` KV-share / Index-share speculative draft + lossless verify + rollback
    /// round on slot 0 (exact greedy when `sampling.temperature <= 0.0`, lossless coupled
    /// full-vocabulary rejection sampling when `sampling.temperature > 0.0`).
    pub fn step_dfly2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<(Dflash2StepResult, Dfly2DraftOutput)> {
        self.step_dfly2_slot(0, anchor_tok, sampling, rng)
    }

    /// Runs one `DFly2.1` speculative draft + lossless verify + rollback round on `slot`.
    pub fn step_dfly2_slot(
        &mut self,
        slot: usize,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<(Dflash2StepResult, Dfly2DraftOutput)> {
        let blk_size = self
            .backend
            .dfly2_spec()
            .ok_or_else(|| {
                anyhow::anyhow!("step_dfly2_slot called without an attached DFly2.1 drafter")
            })?
            .block_size;
        let pos0 = self.slots[slot].pos;
        ensure!(
            pos0 > 0,
            "step_dfly2_slot requires a prefilled context (pos0 > 0)"
        );
        self.grow_slot(slot, blk_size)?;
        let global_base = self.slots[slot].global_base;
        let global_limit = self.slots[slot].global_limit();
        let greedy = sampling.temperature <= 0.0;

        let draft = self.backend.draft_dfly2_block(
            slot,
            pos0 - 1,
            global_base,
            anchor_tok,
            sampling,
            rng,
            !greedy,
        )?;
        let mut verify_toks = Vec::with_capacity(1 + draft.draft_tokens.len());
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft.draft_tokens);
        let verify_len = verify_toks.len();

        let done = self.backend.forward_chunk(
            &verify_toks,
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            greedy,
        );
        self.drop_failed(&[slot], done)?;
        let outcome = if greedy {
            let target_argmax = self.backend.read_argmax(verify_len)?;
            verify_dflash2_greedy(&draft.draft_tokens, &target_argmax)
        } else {
            let target_logits = self.backend.read_logits(verify_len)?;
            let vocab = self.spec.vocab;
            let k = draft.draft_tokens.len();
            let draft_rows: Option<Vec<Vec<f32>>> = if draft.draft_logits.len() >= k * vocab {
                Some(
                    (0..k)
                        .map(|i| draft.draft_logits[i * vocab..(i + 1) * vocab].to_vec())
                        .collect(),
                )
            } else {
                None
            };
            crate::spec_session::verify_full_vocab_coupled(
                &target_logits,
                vocab,
                &draft.draft_tokens,
                draft_rows.as_deref(),
                sampling,
                rng,
            )
        };
        let n_commit = outcome.committed_tokens;
        self.backend.commit_dfly2_anchor(slot, n_commit - 1);
        self.slots[slot].pos = pos0 + n_commit;
        self.slots[slot]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);
        Ok((
            Dflash2StepResult {
                emitted: outcome.emitted,
                accepted_drafts: outcome.accepted_drafts,
                proposed_drafts: draft.draft_tokens.len(),
            },
            draft,
        ))
    }

    /// Runs one `DFlash-2` speculative draft + target verify round anchored at `anchor_tok`
    /// on `slot`.
    fn step_dflash2_slot(
        &mut self,
        slot: usize,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(spec) = self.backend.dflash_spec() else {
            bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = spec.block_size;

        if self.grow_slot(slot, blk_size).is_err() {
            self.slots[slot].rng_state = *rng;
            let emitted = self.step_batch_tokens(&[slot], &[anchor_tok], &[*sampling])?;
            *rng = self.slots[slot].rng_state;
            return Ok(Dflash2StepResult {
                emitted,
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        let draft = self
            .backend
            .draft_dflash_block(slot, anchor_tok, sampling.temperature, rng)?;
        let verify_toks = draft.build_verify_block();
        let pos0 = self.slots[slot].pos;
        let global_base = self.slots[slot].global_base;
        let global_limit = self.slots[slot].global_limit();
        let greedy = sampling.temperature <= 0.0;
        let done = self.backend.forward_chunk(
            &verify_toks,
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            },
            true,
            true,
            greedy,
        );
        self.drop_failed(&[slot], done)?;

        let outcome_res = if greedy {
            self.backend
                .read_argmax(blk_size)
                .map(|gpu_argmax| verify_dflash2_greedy(&draft.draft_tokens, &gpu_argmax))
        } else {
            self.backend.verify_dflash_stochastic(&draft, sampling, rng)
        };
        let outcome = self.drop_failed(&[slot], outcome_res)?;

        let n_commit = outcome.committed_tokens;
        let committed = self.backend.commit_dflash_context(slot, pos0, n_commit);
        self.drop_failed(&[slot], committed)?;
        self.slots[slot].pos += n_commit;
        self.slots[slot]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);
        self.dflash_stats.record(&outcome);

        Ok(outcome.into_step_result())
    }

    /// Runs a single decode step on slot 0 and samples one token using `sampling`.
    pub fn step_sample(
        &mut self,
        token: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<u32> {
        if sampling.is_greedy() {
            return self.step_greedy(token);
        }
        let logits = self.step(token)?;
        Ok(sample_logits_host(&logits, sampling, rng))
    }

    /// Runs one batched decode step across `slots` (`1..=max_batch`), returning one next token ID
    /// per active slot.
    pub fn step_batch_tokens(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let batch_lim = self.backend.max_batch_limit().min(MAX_DECODER_LOGIT_ROWS);
        ensure!(
            !slots.is_empty() && slots.len() == tokens.len() && slots.len() == samplings.len(),
            "step_batch_tokens requires equal non-empty slots/tokens/samplings lengths"
        );
        ensure!(
            slots.len() <= batch_lim,
            "batch size {} exceeds backend batch limit ({batch_lim})",
            slots.len()
        );
        for &s in slots {
            ensure!(
                s < self.max_batch,
                "slot {s} out of bounds (max_batch={})",
                self.max_batch
            );
            self.grow_slot(s, 1)?;
        }

        let b = slots.len();
        let mut positions = [0usize; MAX_DECODER_LOGIT_ROWS];
        let mut global_bases = [0usize; MAX_DECODER_LOGIT_ROWS];
        let mut global_limits = [0usize; MAX_DECODER_LOGIT_ROWS];
        for (i, &s) in slots.iter().enumerate() {
            positions[i] = self.slots[s].pos;
            global_bases[i] = self.slots[s].global_base;
            global_limits[i] = self.slots[s].global_limit();
        }

        let all_greedy = samplings.iter().all(|s| s.is_greedy());
        let done = self.backend.forward_chunk(
            tokens,
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions: &positions[..b],
                global_bases: &global_bases[..b],
                global_limits: &global_limits[..b],
            },
            true,
            true,
            all_greedy,
        );
        self.drop_failed(slots, done)?;
        let stashed = self.backend.stash_dflash_taps(slots, &positions[..b]);
        self.drop_failed(slots, stashed)?;

        for (&s, &tok) in slots.iter().zip(tokens.iter()) {
            self.slots[s].pos += 1;
            self.slots[s].live_tokens.push(tok);
        }

        if all_greedy {
            self.backend.read_argmax(b)
        } else {
            let v = self.spec.vocab;
            let host = self.backend.read_logits(b)?;
            let mut out = Vec::with_capacity(b);
            for (bi, (&s, samp)) in slots.iter().zip(samplings.iter()).enumerate() {
                let row = &host[bi * v..(bi + 1) * v];
                out.push(sample_logits_host(row, samp, &mut self.slots[s].rng_state));
            }
            Ok(out)
        }
    }

    fn prefill_slot_cached_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
        save_points: &[usize],
    ) -> Result<(Vec<f32>, usize, f64, usize)> {
        let mut prefill = self.begin_prefill(
            slot,
            tokens,
            cache_key,
            images,
            save_points,
            SamplingParams::GREEDY,
        )?;
        let logits = (|| -> Result<Vec<f32>> {
            let total = prefill.tokens.len();
            loop {
                let pos0 = self.slots[slot].pos;
                if prefill.vision.spans.is_empty() && !self.has_dflash() {
                    if self.needs_snapshots()
                        && pos0 > 0
                        && pos0 == total - 1
                        && !self.slots[slot]
                            .swa_snaps
                            .contains_key(&self.slots[slot].live_tokens)
                    {
                        self.capture_swa_snapshot_for_slot(slot)?;
                    }
                    let next_cut = prefill.snap_cuts.iter().copied().find(|&cut| cut > pos0);
                    let mut stop = next_cut.unwrap_or(total);
                    // Preserve the exact `pos0 == total - 1` snapshot cut for stateful models.
                    if self.needs_snapshots()
                        && next_cut.is_none()
                        && stop == total
                        && stop > pos0
                        && (stop - pos0) % self.max_chunk == 1
                        && stop - pos0 > 1
                    {
                        stop = total - 1;
                    }
                    if stop.saturating_sub(pos0) > self.max_chunk {
                        let is_last = stop == total;
                        self.append_chunks_pipelined(
                            slot,
                            &prefill.tokens[pos0..stop],
                            &prefill.cache_key[pos0..stop],
                            is_last,
                        )?;
                        if next_cut == Some(stop) {
                            self.capture_swa_snapshot_for_slot(slot)?;
                        }
                        if is_last {
                            return self.backend.read_logits(1);
                        }
                        continue;
                    }
                }
                if let Some(logits) = self.prefill_chunk(slot, &prefill)? {
                    return Ok(logits);
                }
            }
        })();
        self.drop_vision(&mut prefill);
        Ok((
            logits?,
            prefill.cached_tokens,
            prefill.vision.vision_seconds,
            prefill.vision.vision_cached,
        ))
    }

    /// Reserves KV for `tokens` in `slot`, restores the longest cached prefix, and encodes the
    /// images. [`Self::prefill_chunk`] runs the rest.
    fn begin_prefill(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
        save_points: &[usize],
        sampling: SamplingParams,
    ) -> Result<UnfinishedPrefill<B::VisionSpan>> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            cache_key.len() == tokens.len(),
            "cache_key length {} != tokens length {}",
            cache_key.len(),
            tokens.len()
        );
        ensure!(
            tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );

        let window = self.rewind_window();
        let mut plan = self.slots.plan_prefix_reuse(slot, cache_key, window);
        let saved = self.take_saved(cache_key, plan.len());
        if saved.is_some() {
            plan = PrefixReusePlan::Reset;
        }
        let held_prompt = self.slots[slot].held_prompt_len();
        let reserved = self
            .slots
            .reserve_slot_global_span(slot, tokens.len(), plan.len());
        let preserved = match reserved {
            Ok(preserved) => preserved,
            Err(e) => {
                self.put_back(saved);
                return Err(e);
            }
        };
        if preserved && self.worth_saving(held_prompt.saturating_sub(plan.len())) {
            self.slots.evict_past(slot, plan.len(), held_prompt);
            plan = self.slots.plan_prefix_reuse(slot, cache_key, window);
        }
        self.save_evicted(saved.as_ref());
        let cached_tokens = match plan {
            PrefixReusePlan::Live(live_usable) if preserved => {
                self.slots[slot].truncate(live_usable);
                self.backend.set_dflash_ctx_len(slot, live_usable);
                live_usable
            }
            PrefixReusePlan::RestoreSnapshot { idx, .. } if preserved => {
                self.restore_swa_snapshot_for_slot(slot, idx)?
            }
            _ => {
                self.backend.set_dflash_ctx_len(slot, 0);
                self.backend.on_slot_reset(slot);
                // The slot's own conversation may be among the saved ones, if it had to move.
                saved
                    .or_else(|| self.take_saved(cache_key, 0))
                    .map_or(0, |saved| self.restore_saved(slot, saved))
            }
        };

        let vision = self.backend.encode_vision_images(images, cached_tokens)?;
        let snap_cuts = if self.needs_snapshots() {
            plan_snapshot_cuts(save_points, cached_tokens, tokens.len())
        } else {
            Vec::new()
        };
        Ok(UnfinishedPrefill {
            tokens: tokens.to_vec(),
            cache_key: cache_key.to_vec(),
            snap_cuts,
            vision,
            cached_tokens,
            sampling,
        })
    }

    /// Whether a prefix can only be reused through a snapshot once the slot has moved past it.
    fn needs_snapshots(&self) -> bool {
        self.swa_window < usize::MAX || self.has_mamba2 || self.has_dflash()
    }

    /// Prefills the next chunk of `prefill`. Returns the logits after the last token once it is done.
    fn prefill_chunk(
        &mut self,
        slot: usize,
        prefill: &UnfinishedPrefill<B::VisionSpan>,
    ) -> Result<Option<Vec<f32>>> {
        let total = prefill.tokens.len();
        let pos0 = self.slots[slot].pos;
        if self.needs_snapshots()
            && pos0 > 0
            && pos0 == total - 1
            && !self.slots[slot]
                .swa_snaps
                .contains_key(&self.slots[slot].live_tokens)
        {
            self.capture_swa_snapshot_for_slot(slot)?;
        }
        let next_cut = prefill.snap_cuts.iter().copied().find(|&cut| cut > pos0);
        let end = (pos0 + self.max_chunk).min(next_cut.unwrap_or(total));
        let is_last = end == total;
        let vision_spans: Vec<(usize, &B::VisionSpan, usize)> = prefill
            .vision
            .spans
            .iter()
            .map(|(off, buf, n)| (*off, buf, *n))
            .collect();
        self.append_chunk(
            slot,
            &prefill.tokens[pos0..end],
            &prefill.cache_key[pos0..end],
            &vision_spans,
            is_last,
        )?;
        if next_cut == Some(end) {
            self.capture_swa_snapshot_for_slot(slot)?;
        }
        is_last.then(|| self.backend.read_logits(1)).transpose()
    }

    /// Runs `> 1` contiguous prompt chunks starting at `self.slots[slot].pos` via
    /// [`DecoderBackend::forward_prefill_chunks`], advancing slot position and live token history.
    fn append_chunks_pipelined(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        compute_last_logits: bool,
    ) -> Result<()> {
        let n_chunks = tokens.len().div_ceil(self.max_chunk);
        let pos0 = self.slots[slot].pos;
        let global_base = self.slots[slot].global_base;
        let global_limit = self.slots[slot].global_limit();
        let mut specs = Vec::with_capacity(n_chunks);
        let mut cur_pos = pos0;
        for (i, chunk) in tokens.chunks(self.max_chunk).enumerate() {
            specs.push(DecoderPrefillChunk {
                tokens: chunk,
                kv_mode: DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0: cur_pos,
                    global_base,
                    global_limit,
                },
                compute_logits: compute_last_logits && (i + 1 == n_chunks),
                all_rows_logits: false,
                run_argmax: false,
            });
            cur_pos += chunk.len();
        }
        self.backend.forward_prefill_chunks(&specs)?;
        self.slots[slot].pos = cur_pos;
        self.slots[slot].live_tokens.extend_from_slice(cache_key);
        Ok(())
    }

    /// Runs one chunk of at most `max_chunk` prompt tokens after what `slot` holds.
    fn append_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        vision_spans: &[(usize, &B::VisionSpan, usize)],
        compute_logits: bool,
    ) -> Result<()> {
        let pos0 = self.slots[slot].pos;
        let global_base = self.slots[slot].global_base;
        let global_limit = self.slots[slot].global_limit();
        let done = self.backend.forward_chunk_with_vision(
            tokens,
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            },
            compute_logits,
            false,
            false,
            vision_spans,
        );
        self.drop_failed(&[slot], done)?;
        if self.has_dflash() {
            let committed = self.backend.commit_dflash_context(slot, pos0, tokens.len());
            self.drop_failed(&[slot], committed)?;
        }
        self.slots[slot].pos += tokens.len();
        self.slots[slot].live_tokens.extend_from_slice(cache_key);
        Ok(())
    }

    /// Frees the encoded images of `prefill`.
    fn drop_vision(&mut self, prefill: &mut UnfinishedPrefill<B::VisionSpan>) {
        if !prefill.vision.spans.is_empty() {
            prefill.vision.spans.clear();
            self.backend.after_vision_prefill();
        }
    }
}

impl<B: DecoderBackend> BatchModel for GenericDecoderEngine<B> {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        self.backend.backend_name()
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.has_dflash() || self.has_dfly2()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> Result<(u32, f64, usize)> {
        let key_owned = (!media.is_empty()).then(|| multimodal_cache_key(prompt, media));
        let key = key_owned.as_deref().unwrap_or(prompt);
        let res = self.prefill_slot_cached(slot, prompt, key, media, &[], sampling)?;
        Ok((res.first_token, res.vision_seconds, res.vision_cached))
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        self.slots[slot].rng_state = sampling.seed;
        let images: Vec<(usize, &PreparedImage)> =
            media.iter().map(|m| (m.offset, m.image)).collect();
        let (logits, cached_tokens, vision_seconds, vision_cached) =
            self.prefill_slot_cached_internal(slot, prompt, key, &images, save_points)?;
        let first_token = sample_logits_host(&logits, &sampling, &mut self.slots[slot].rng_state);
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds,
            vision_cached,
        })
    }

    fn start_prefill(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<Option<BatchPrefillResult>> {
        let images: Vec<(usize, &PreparedImage)> =
            media.iter().map(|m| (m.offset, m.image)).collect();
        let prefill = self.begin_prefill(slot, prompt, key, &images, save_points, sampling)?;
        self.slots[slot].rng_state = sampling.seed;
        self.prefills[slot] = Some(prefill);
        Ok(None)
    }

    fn resume_prefill(&mut self, slot: usize) -> Result<Option<BatchPrefillResult>> {
        let mut prefill = self
            .prefills
            .get_mut(slot)
            .and_then(Option::take)
            .with_context(|| format!("slot {slot} has no unfinished prefill"))?;
        let logits = match self.prefill_chunk(slot, &prefill) {
            Ok(None) => {
                self.prefills[slot] = Some(prefill);
                return Ok(None);
            }
            done => {
                self.drop_vision(&mut prefill);
                self.drop_failed(&[slot], done)?.unwrap_or_default()
            }
        };
        let first_token =
            sample_logits_host(&logits, &prefill.sampling, &mut self.slots[slot].rng_state);
        Ok(Some(BatchPrefillResult {
            first_token,
            cached_tokens: prefill.cached_tokens,
            vision_seconds: prefill.vision.vision_seconds,
            vision_cached: prefill.vision.vision_cached,
        }))
    }

    fn wait_idle(&mut self) -> Result<()> {
        self.backend.wait_idle()
    }

    fn slot_position(&self, slot: usize) -> usize {
        Self::slot_position(self, slot)
    }

    fn solo_spec_any_slot(&self) -> bool {
        self.has_dflash() || self.has_dfly2()
    }

    fn spec_step_solo(
        &mut self,
        slot: usize,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        if max_remaining <= 1 || (!self.has_dflash() && !self.has_dfly2()) {
            let toks = self.step_batch_tokens(&[slot], &[token], &[sampling])?;
            return Ok(SpecStepOutput {
                tokens: toks,
                drafted: 0,
            });
        }
        let mut rng = self.slots[slot].rng_state;
        let round = if self.has_dfly2() {
            let blk = self.backend.dfly2_spec().map_or(2, |s| s.block_size);
            if self.slots[slot].pos == 0 || self.grow_slot(slot, blk).is_err() {
                let toks = self.step_batch_tokens(&[slot], &[token], &[sampling])?;
                return Ok(SpecStepOutput {
                    tokens: toks,
                    drafted: 0,
                });
            }
            self.step_dfly2_slot(slot, token, &sampling, &mut rng)?.0
        } else {
            self.step_dflash2_slot(slot, token, &sampling, &mut rng)?
        };
        self.slots[slot].rng_state = rng;
        Ok(SpecStepOutput {
            tokens: round.emitted,
            drafted: round.proposed_drafts,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        self.step_batch_tokens(slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn pick_slot(&self, free: &[usize], key: &[u32]) -> usize {
        self.pick_slot_for(free, key)
    }

    fn release_slot(&mut self, slot: usize) {
        if let Some(mut prefill) = self.prefills.get_mut(slot).and_then(Option::take) {
            self.drop_vision(&mut prefill);
        }
        self.slots.release(slot);
    }
}

/// Builds an image-aware prefix cache key for `prefill_slot_multimodal` by replacing each image's
/// placeholder positions with high-bit-tagged words derived from its SHA-256 content hash.
pub(super) fn multimodal_cache_key(prompt: &[u32], media: &[BatchMedia<'_>]) -> Vec<u32> {
    const KEY_BASE: u32 = 1 << 31;
    let mut key = prompt.to_vec();
    for item in media {
        let words: [u32; 8] = std::array::from_fn(|i| {
            u32::from_le_bytes(item.image.hash[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let fold = words.iter().fold(0u32, |acc, &w| acc.rotate_left(5) ^ w);
        let end = item
            .offset
            .saturating_add(item.image.tokens())
            .min(key.len());
        if item.offset < end {
            for (k, id) in key[item.offset..end].iter_mut().enumerate() {
                let w = words[k % words.len()] ^ fold.rotate_left((k & 31) as u32);
                *id = KEY_BASE | (w & !KEY_BASE);
            }
        }
    }
    key
}

/// Applies exact QK-norm (None / Weightless / learned RMSNorm) + half-split RoPE (with
/// optional `partial_rotary_factor`) and writes K/V rows into a linear or ring BF16 KV cache.
///
/// Used by `CudaDecoderBackend` and `MetalDecoderBackend` for architectures without weightless
/// QK-norm (`QkNormSpec::None`, e.g. Llama 3 / Mistral) or non-128 `head_dim`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "exact host QK-norm + RoPE + KV cache append shared across CUDA and Metal backends"
)]
pub(crate) fn apply_rope_and_kv_append_host(
    q_bytes: &mut [u8],
    k_bytes: &mut [u8],
    v_bytes: &[u8],
    kv_k_bytes: &mut [u8],
    kv_v_bytes: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    qk_norm: QkNormSpec,
    q_norm_w: Option<&[u8]>,
    k_norm_w: Option<&[u8]>,
    pos_enc: &PosEncSpec,
    kv_cap: usize,
    is_ring: bool,
) {
    let apply_head_norm = |vec_bytes: &mut [u8], w_bytes: Option<&[u8]>| match qk_norm {
        QkNormSpec::None | QkNormSpec::L2Clip { .. } => {}
        QkNormSpec::Weightless { eps, .. } => {
            let mut ss = 0.0_f32;
            for ch in vec_bytes.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            for ch in vec_bytes.as_chunks_mut::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * inv;
                *ch = bf16::from_f32(v).to_le_bytes();
            }
        }
        QkNormSpec::RmsNorm { eps, .. } => {
            let mut ss = 0.0_f32;
            for ch in vec_bytes.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            if let Some(wb) = w_bytes {
                for (ch, wch) in vec_bytes
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(wb.as_chunks::<2>().0)
                {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * inv;
                    let w = bf16_bits_to_f32(u16::from_le_bytes(*wch));
                    *ch = bf16::from_f32(v * w).to_le_bytes();
                }
            }
        }
    };

    let (use_rope, theta, rot_dim, scaling) = match *pos_enc {
        PosEncSpec::Rope {
            theta,
            partial_rotary_factor,
        }
        | PosEncSpec::MRope {
            theta,
            partial_rotary_factor,
            ..
        } => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "head_dim and clamped partial_rotary_factor are non-negative"
            )]
            let rd = (((head_dim as f64) * partial_rotary_factor.max(0.0)).round() as usize)
                .min(head_dim)
                & !1usize;
            (rd > 0, theta, rd, None)
        }
        PosEncSpec::ScaledRope {
            theta,
            partial_rotary_factor,
            scaling,
        } => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "head_dim and clamped partial_rotary_factor are non-negative"
            )]
            let rd = (((head_dim as f64) * partial_rotary_factor.max(0.0)).round() as usize)
                .min(head_dim)
                & !1usize;
            (rd > 0, theta, rd, Some(scaling))
        }
        PosEncSpec::None | PosEncSpec::RelativeBias { .. } => (false, 1.0, 0, None),
    };
    let half_rot = rot_dim / 2;
    let head_bytes = head_dim * 2;
    let kv_row_bytes = n_kv * head_bytes;

    for t in 0..n_toks {
        let pos = (pos0 + t) as f64;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_bytes;
            let slice = &mut q_bytes[off..off + head_bytes];
            apply_head_norm(slice, q_norm_w);
            if use_rope {
                cpu::apply_rope_head_bf16_scaled(
                    slice,
                    pos,
                    theta,
                    half_rot,
                    cpu::RopeLayout::HalfSplit,
                    scaling,
                );
            }
        }
        let kv_slot = if is_ring {
            (pos0 + t) % kv_cap
        } else {
            pos0 + t
        };
        let dst_row_off = kv_slot * kv_row_bytes;
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_bytes;
            let slice = &mut k_bytes[off..off + head_bytes];
            apply_head_norm(slice, k_norm_w);
            if use_rope {
                cpu::apply_rope_head_bf16_scaled(
                    slice,
                    pos,
                    theta,
                    half_rot,
                    cpu::RopeLayout::HalfSplit,
                    scaling,
                );
            }
            let dst_off = dst_row_off + h * head_bytes;
            kv_k_bytes[dst_off..dst_off + head_bytes].copy_from_slice(slice);
            kv_v_bytes[dst_off..dst_off + head_bytes]
                .copy_from_slice(&v_bytes[off..off + head_bytes]);
        }
    }
}

/// Exact causal GQA softmax attention over BF16 KV cache (linear or sliding-window ring) with
/// optional sigmoid output gate. Used as fallback for `head_dim != 128` or `n_q / n_kv > 16`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "exact host GQA attention fallback shared by CUDA and Metal generic decoder backends"
)]
pub(crate) fn run_gqa_attn_host(
    q_bytes: &[u8],
    kv_k_bytes: &[u8],
    kv_v_bytes: &[u8],
    gate_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
) {
    let gqa = n_q / n_kv;
    let head_bytes = head_dim * 2;
    let mut scores = Vec::new();
    let mut acc = vec![0.0_f32; head_dim];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let k_start = if window > 0 {
            q_pos.saturating_add(1).saturating_sub(window)
        } else {
            0
        };
        let k_len = q_pos + 1 - k_start;
        scores.resize(k_len, 0.0);

        for h in 0..n_q {
            let kv_h = h / gqa;
            let q_off = (t * n_q + h) * head_bytes;
            let q_slice = &q_bytes[q_off..q_off + head_bytes];

            let mut max_s = f32::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate() {
                let p = k_start + ki;
                let slot = if is_ring { p % kv_cap } else { p };
                let k_off = (slot * n_kv + kv_h) * head_bytes;
                let k_slice = &kv_k_bytes[k_off..k_off + head_bytes];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    let qv =
                        bf16_bits_to_f32(u16::from_le_bytes([q_slice[d * 2], q_slice[d * 2 + 1]]));
                    let kv =
                        bf16_bits_to_f32(u16::from_le_bytes([k_slice[d * 2], k_slice[d * 2 + 1]]));
                    dot = qv.mul_add(kv, dot);
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                let w = (*s - max_s).exp();
                *s = w;
                sum_exp += w;
            }
            let inv_sum = 1.0_f32 / sum_exp.max(1e-30);
            acc.fill(0.0);
            for (ki, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_sum;
                let p = k_start + ki;
                let slot = if is_ring { p % kv_cap } else { p };
                let v_off = (slot * n_kv + kv_h) * head_bytes;
                let v_slice = &kv_v_bytes[v_off..v_off + head_bytes];
                for (d, a) in acc.iter_mut().enumerate() {
                    let vv =
                        bf16_bits_to_f32(u16::from_le_bytes([v_slice[d * 2], v_slice[d * 2 + 1]]));
                    *a = w.mul_add(vv, *a);
                }
            }

            let o_slice = &mut out_bytes[q_off..q_off + head_bytes];
            if let Some(gb) = gate_bytes {
                let g_slice = &gb[q_off..q_off + head_bytes];
                for (d, &v) in acc.iter().enumerate() {
                    let gv =
                        bf16_bits_to_f32(u16::from_le_bytes([g_slice[d * 2], g_slice[d * 2 + 1]]));
                    let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                    o_slice[d * 2..d * 2 + 2]
                        .copy_from_slice(&bf16::from_f32(v * sig).to_le_bytes());
                }
            } else {
                for (d, &v) in acc.iter().enumerate() {
                    o_slice[d * 2..d * 2 + 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
}

/// Converts BF16 `[rows, vocab]` logits into FP32 applying `output_multiplier` and optional
/// `logit_softcap`, and optionally computes per-row argmax IDs.
pub(crate) fn bf16_logits_to_f32_host(
    bf16_bytes: &[u8],
    rows: usize,
    vocab: usize,
    output_multiplier: f32,
    logit_softcap: Option<f32>,
    out_f32: &mut [f32],
    out_argmax: Option<&mut [u32]>,
) {
    let softcap = logit_softcap.filter(|&c| c > 0.0);
    for (i, ch) in bf16_bytes[..rows * vocab * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
    {
        let mut v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * output_multiplier;
        if let Some(cap) = softcap {
            v = cap * (v / cap).tanh();
        }
        out_f32[i] = v;
    }
    if let Some(am) = out_argmax {
        for r in 0..rows {
            am[r] = argmax_f32(&out_f32[r * vocab..(r + 1) * vocab]);
        }
    }
}

/// Helper returning `true` for `OnePlusW` / `Centered` RMSNorm (`(1 + w)` gamma).
#[inline]
#[must_use]
pub(crate) const fn is_plus_one_norm(kind: NormKind) -> bool {
    matches!(kind, NormKind::OnePlusW | NormKind::Centered)
}

/// Helper returning `1` for `OnePlusW` / `Centered` RMSNorm and `0` for `Standard`.
#[inline]
#[must_use]
pub(crate) const fn norm_plus_one_flag(kind: NormKind) -> u32 {
    if is_plus_one_norm(kind) { 1 } else { 0 }
}

/// Scans loaded generic decoder layers and `lm_head` to determine the exact weight precision
/// families (`(has_nvfp4, has_bf16, has_fp8_b128)`) needed when compiling a minimal canonical
/// Laminar bundle.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "inspects every mixer, FFN, and shared-expert linear weight variant for precision families"
)]
pub(crate) fn detect_loaded_weight_precisions<B>(
    layers: &[crate::linear_weights::GenericLayerWeights<B>],
    lm_head: Option<&crate::linear_weights::LinearWeight<B>>,
) -> (bool, bool, bool) {
    use crate::linear_weights::{
        GenericFfnWeights, GenericMixerWeights, LinearWeight, StackedExpertWeights,
    };
    let mut has_nvfp4 = false;
    let mut has_bf16 = false;
    let mut has_fp8_b128 = false;
    let inspect = |w: &LinearWeight<B>, nv: &mut bool, bf: &mut bool, fp8: &mut bool| match w {
        LinearWeight::Nvfp4(_) => *nv = true,
        LinearWeight::Bf16 { .. } => *bf = true,
        LinearWeight::Fp8B128 { .. } => *fp8 = true,
        _ => {}
    };
    let inspect_slab = |s: &StackedExpertWeights<B>, nv: &mut bool, bf: &mut bool| match s {
        StackedExpertWeights::Nvfp4 { .. } => *nv = true,
        StackedExpertWeights::Bf16 { .. } => *bf = true,
        StackedExpertWeights::Int4G128 { .. }
        | StackedExpertWeights::Int4G128HostOffloaded { .. } => {}
    };
    for lw in layers {
        match &lw.mixer {
            GenericMixerWeights::None => {}
            GenericMixerWeights::Mla(m) => {
                if let Some(ref qa) = m.q_a_proj {
                    inspect(qa, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                inspect(
                    &m.q_b_proj,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
                inspect(
                    &m.kv_a_proj_with_mqa,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
                has_bf16 = true;
                if let Some(ref gp) = m.gate_proj {
                    inspect(gp, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                inspect(&m.o_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                if let Some(ref ix) = m.indexer {
                    inspect(&ix.wq_b, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                    inspect(&ix.wk, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                    inspect(
                        &ix.weights_proj,
                        &mut has_nvfp4,
                        &mut has_bf16,
                        &mut has_fp8_b128,
                    );
                }
            }
            GenericMixerWeights::GqaAttn(a) => {
                inspect(&a.q_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                inspect(&a.k_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                inspect(&a.v_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                if let Some(ref gp) = a.attn_gate_proj {
                    inspect(gp, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                inspect(&a.o_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
            }
            GenericMixerWeights::Mamba2(m) => {
                inspect(&m.in_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                inspect(
                    &m.out_proj,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
            }
            GenericMixerWeights::Gdp(g) => {
                inspect(
                    &g.wqkv_gate,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
                inspect(
                    &g.w_decay_beta,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
                inspect(&g.o_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
            }
            GenericMixerWeights::SparseDsa(d) => {
                inspect(&d.wqkv, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                inspect(&d.o_proj, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                if let Some(ref idx) = d.indexer {
                    inspect(&idx.wq_b, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                    inspect(
                        &idx.wk_weights_proj,
                        &mut has_nvfp4,
                        &mut has_bf16,
                        &mut has_fp8_b128,
                    );
                }
            }
        }
        match &lw.ffn {
            None => {}
            Some(GenericFfnWeights::Dense(d)) => {
                if let Some(ref mg) = d.gate {
                    inspect(mg, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                inspect(&d.up, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                inspect(&d.down, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
            }
            Some(GenericFfnWeights::Moe(m)) => {
                inspect(
                    &m.router_w,
                    &mut has_nvfp4,
                    &mut has_bf16,
                    &mut has_fp8_b128,
                );
                if let Some(ref ld) = m.latent_down {
                    inspect(ld, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                if let Some(ref lu) = m.latent_up {
                    inspect(lu, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                inspect_slab(&m.expert_up_slab, &mut has_nvfp4, &mut has_bf16);
                inspect_slab(&m.expert_down_slab, &mut has_nvfp4, &mut has_bf16);
                if let Some(ref sg) = m.shared_gate {
                    inspect(sg, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                if let Some(ref su) = m.shared_up {
                    inspect(su, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
                if let Some(ref sd) = m.shared_down {
                    inspect(sd, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
                }
            }
        }
    }
    if let Some(lm) = lm_head {
        inspect(lm, &mut has_nvfp4, &mut has_bf16, &mut has_fp8_b128);
    }
    (has_nvfp4, has_bf16, has_fp8_b128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::MAX_SWA_SNAPSHOTS;

    /// Deterministic CPU-only mock [`DecoderBackend`] driven by any [`DecoderArchSpec`].
    pub(super) struct MockDecoderBackend {
        spec: DecoderArchSpec,
        max_batch: usize,
        has_swa: bool,
        pub(super) slot_swa_state: Vec<Vec<u8>>,
        dflash: Option<Dflash2Spec>,
        pub(super) dflash_ctx_len: Vec<usize>,
        dflash_state: Vec<[u8; 16]>,
        scripted_drafts: Vec<u32>,
        forward_chunks: Vec<usize>,
        logits: Vec<f32>,
        argmax_ids: Vec<u32>,
        /// Token written to each global KV row.
        pub(super) global: Vec<u32>,
        /// Makes copies to or from host memory fail.
        pub(super) fail_copies: bool,
        /// Makes forward passes fail.
        pub(super) fail_forward: bool,
    }

    impl MockDecoderBackend {
        fn new(spec: DecoderArchSpec, max_batch: usize) -> Self {
            Self::with_dflash(spec, max_batch, None)
        }

        pub(super) fn with_dflash(
            spec: DecoderArchSpec,
            max_batch: usize,
            dflash: Option<Dflash2Spec>,
        ) -> Self {
            let has_swa = spec.layers.iter().any(|l| {
                matches!(
                    l.mixer,
                    MixerSpec::GqaAttn {
                        window: Some(_),
                        ..
                    }
                )
            });
            Self {
                spec,
                max_batch,
                has_swa,
                slot_swa_state: vec![vec![0u8; 16]; max_batch],
                dflash,
                dflash_ctx_len: vec![0; max_batch],
                dflash_state: vec![[0u8; 16]; max_batch],
                scripted_drafts: Vec::new(),
                forward_chunks: Vec::new(),
                logits: Vec::new(),
                argmax_ids: Vec::new(),
                global: Vec::new(),
                fail_copies: false,
                fail_forward: false,
            }
        }

        fn predict_next(&self, tok: u32, pos: usize) -> u32 {
            // Mix architecture depth & norm kind so each architecture has a deterministic signature.
            let salt = self.spec.layers.len()
                + usize::from(self.spec.final_norm.kind == NormKind::OnePlusW);
            ((tok as usize + pos + salt) % self.spec.vocab) as u32
        }
    }

    impl DecoderBackend for MockDecoderBackend {
        type VisionSpan = ();

        fn backend_name(&self) -> &'static str {
            "generic_decoder_mock"
        }

        fn device_name(&self) -> String {
            format!("Mock CPU ({})", self.spec.arch_name)
        }

        fn arch_spec(&self) -> &DecoderArchSpec {
            &self.spec
        }

        fn total_weight_bytes(&self) -> usize {
            self.spec.layers.len() * 1024
        }

        fn max_batch_limit(&self) -> usize {
            self.max_batch
        }

        fn dflash_spec(&self) -> Option<Dflash2Spec> {
            self.dflash
        }

        fn dflash_sliding_window(&self) -> Option<usize> {
            self.dflash.map(|_| {
                self.spec
                    .layers
                    .iter()
                    .filter_map(|l| match l.mixer {
                        MixerSpec::GqaAttn { window, .. } => window,
                        _ => None,
                    })
                    .min()
                    .unwrap_or(2048)
            })
        }

        fn set_dflash_ctx_len(&mut self, slot: usize, ctx_len: usize) {
            self.dflash_ctx_len[slot] = ctx_len;
        }

        fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
            ensure!(
                self.dflash_ctx_len[slot] == pos0,
                "slot {slot} drafter context has a gap: {} != {pos0}",
                self.dflash_ctx_len[slot]
            );
            let end = pos0 + n_toks;
            self.dflash_ctx_len[slot] = end;
            self.dflash_state[slot][0..8].copy_from_slice(&(end as u64).to_le_bytes());
            Ok(())
        }

        fn stash_dflash_taps(&mut self, slots: &[usize], positions: &[usize]) -> Result<()> {
            if self.dflash.is_some() {
                for (&slot, &pos) in slots.iter().zip(positions) {
                    self.commit_dflash_context(slot, pos, 1)?;
                }
            }
            Ok(())
        }

        fn draft_dflash_block(
            &mut self,
            _slot: usize,
            anchor: u32,
            _temp: f32,
            _rng: &mut u64,
        ) -> Result<Dflash2DraftStep> {
            let spec = self.dflash.expect("dflash attached");
            let n = spec.num_draft_tokens;
            let mut toks = Vec::with_capacity(n);
            let mut q_rows = Vec::with_capacity(n);
            for i in 0..n {
                let t = self
                    .scripted_drafts
                    .get(i)
                    .copied()
                    .unwrap_or((anchor + i as u32 + 1) % self.spec.vocab as u32);
                toks.push(t);
                let mut q = [0.0_f32; 16];
                q[0] = 1.0;
                q_rows.push(q);
            }
            Ok(Dflash2DraftStep {
                anchor_tok: anchor,
                draft_tokens: toks,
                proposal_q_rows: q_rows,
            })
        }

        fn forward_chunk(
            &mut self,
            tokens: &[u32],
            kv_mode: DecoderKvAddressing<'_>,
            compute_logits: bool,
            all_rows_logits: bool,
            _run_argmax: bool,
        ) -> Result<()> {
            ensure!(!self.fail_forward, "device lost");
            self.forward_chunks.push(tokens.len());
            let mut row_targets = Vec::with_capacity(tokens.len());
            match kv_mode {
                DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    ..
                } => {
                    let first = global_base + pos0;
                    let end = first + tokens.len();
                    self.global.resize(self.global.len().max(end), 0);
                    self.global[first..end].copy_from_slice(tokens);
                    for (i, &tok) in tokens.iter().enumerate() {
                        let p = pos0 + i;
                        self.slot_swa_state[slot][0..8].copy_from_slice(&(p as u64).to_le_bytes());
                        self.slot_swa_state[slot][8..12].copy_from_slice(&tok.to_le_bytes());
                        row_targets.push(self.predict_next(tok, p));
                    }
                }
                DecoderKvAddressing::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    ..
                } => {
                    for (((&slot, &pos), &tok), &base) in
                        slots.iter().zip(positions).zip(tokens).zip(global_bases)
                    {
                        self.global.resize(self.global.len().max(base + pos + 1), 0);
                        self.global[base + pos] = tok;
                        self.slot_swa_state[slot][0..8]
                            .copy_from_slice(&(pos as u64).to_le_bytes());
                        self.slot_swa_state[slot][8..12].copy_from_slice(&tok.to_le_bytes());
                        row_targets.push(self.predict_next(tok, pos));
                    }
                }
            }
            if compute_logits {
                let rows = if all_rows_logits {
                    &row_targets[..]
                } else {
                    &row_targets[row_targets.len() - 1..]
                };
                self.logits.clear();
                self.logits.resize(rows.len() * self.spec.vocab, -8.0);
                self.argmax_ids.clear();
                let cap = self.spec.lm_head.logit_softcap;
                for (r, &target_tok) in rows.iter().enumerate() {
                    let mut hi = 8.0_f32;
                    if let Some(c) = cap {
                        hi = c * (hi / c).tanh();
                    }
                    self.logits[r * self.spec.vocab + target_tok as usize] = hi;
                    self.argmax_ids.push(target_tok);
                }
            }
            Ok(())
        }

        fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
            Ok(self.logits[..rows * self.spec.vocab].to_vec())
        }

        fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
            Ok(self.argmax_ids[..rows].to_vec())
        }

        fn global_kv_row_bytes(&mut self) -> Option<Vec<usize>> {
            Some(vec![4])
        }

        fn copy_global_kv_to_host(
            &mut self,
            first: usize,
            rows: usize,
            dst: &mut [u8],
        ) -> Result<()> {
            ensure!(!self.fail_copies, "device lost");
            let (dst, _) = dst.as_chunks_mut();
            for (dst, token) in dst.iter_mut().zip(&self.global[first..first + rows]) {
                *dst = token.to_le_bytes();
            }
            Ok(())
        }

        fn restore_global_kv_from_host(
            &mut self,
            first: usize,
            rows: usize,
            _stored: usize,
            src: &[u8],
        ) -> Result<()> {
            let end = first + rows;
            self.global.resize(self.global.len().max(end), 0);
            let (src, _) = src.as_chunks();
            for (token, src) in self.global[first..end].iter_mut().zip(src) {
                *token = u32::from_le_bytes(*src);
            }
            ensure!(!self.fail_copies, "device lost");
            Ok(())
        }

        fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
            if self.has_swa { (1, 16) } else { (0, 0) }
        }

        fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
            if self.dflash.is_some() {
                vec![16]
            } else {
                Vec::new()
            }
        }

        fn copy_swa_snapshot_to_host(
            &mut self,
            slot: usize,
            snap: &mut SwaPrefixSnapshot,
        ) -> Result<()> {
            if self.has_swa {
                snap.swa_k[0].copy_from_slice(&self.slot_swa_state[slot]);
                snap.swa_v[0].copy_from_slice(&self.slot_swa_state[slot]);
            }
            if self.dflash.is_some() {
                snap.dflash_k[0].copy_from_slice(&self.dflash_state[slot]);
                snap.dflash_v[0].copy_from_slice(&self.dflash_state[slot]);
            }
            Ok(())
        }

        fn restore_swa_snapshot_from_host(
            &mut self,
            slot: usize,
            snap: &SwaPrefixSnapshot,
        ) -> Result<()> {
            if self.has_swa {
                self.slot_swa_state[slot].copy_from_slice(&snap.swa_k[0]);
            }
            if self.dflash.is_some() {
                self.dflash_state[slot].copy_from_slice(&snap.dflash_k[0]);
            }
            Ok(())
        }
    }

    pub(super) fn greedy() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        }
    }

    #[test]
    fn generic_engine_runs_llama3_dense_with_live_prefix_reuse() {
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 64,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0
            }"#,
        )
        .unwrap();
        let mut engine =
            GenericDecoderEngine::from_backend(MockDecoderBackend::new(spec, 4), 128, 4, 4)
                .unwrap();

        let p1: Vec<u32> = (1..11).collect();
        let (logits, cached) = engine.prefill_cached(&p1).unwrap();
        assert_eq!(cached, 0);
        assert_eq!(logits.len(), 64);
        assert_eq!(engine.position(), 10);
        assert_eq!(engine.backend().forward_chunks, vec![4, 4, 2]);

        // Global-only Llama 3 can fork ANY prefix directly in-place without SWA snapshots!
        let mut p2 = p1[..6].to_vec();
        p2.extend([20, 21]);
        let (_, cached2) = engine.prefill_cached(&p2).unwrap();
        assert_eq!(cached2, 6);
        assert_eq!(engine.position(), 8);

        let next = engine.step_greedy(21).unwrap();
        assert_eq!(engine.position(), 9);
        assert_eq!(next, 21 + 8 + 4);
    }

    #[test]
    fn generic_engine_runs_gemma3_swa_global_hybrid_with_snapshots_and_softcap() {
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "gemma3_text",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 64,
                "sliding_window": 8,
                "sliding_window_pattern": 6,
                "final_logit_softcapping": 30.0
            }"#,
        )
        .unwrap();
        assert_eq!(spec.final_norm.kind, NormKind::OnePlusW);
        assert_eq!(spec.lm_head.logit_softcap, Some(30.0));
        let mut engine =
            GenericDecoderEngine::from_backend(MockDecoderBackend::new(spec, 2), 128, 2, 8)
                .unwrap();

        let p1: Vec<u32> = (1..13).collect(); // 12 tokens > swa_window(8)
        let r1 = engine
            .prefill_slot_cached(0, &p1, &p1, &[], &[6], greedy())
            .unwrap();
        assert_eq!(r1.cached_tokens, 0);

        // Fork at savepoint 6 after SWA wrap -> restores host-RAM SWA snapshot!
        let mut p2 = p1[..6].to_vec();
        p2.extend([40, 41]);
        let r2 = engine
            .prefill_slot_cached(0, &p2, &p2, &[], &[], greedy())
            .unwrap();
        assert_eq!(r2.cached_tokens, 6);
        assert_eq!(engine.slot_position(0), 8);

        // Verify LRU snapshot bound holds under repeated prefix forks.
        for k in 0..(MAX_SWA_SNAPSHOTS + 2) {
            let mut pk = p1[..6].to_vec();
            pk.extend([50 + k as u32, 51 + k as u32]);
            let _ = engine
                .prefill_slot_cached(0, &pk, &pk, &[], &[], greedy())
                .unwrap();
            assert!(engine.slots[0].swa_snaps.len() <= MAX_SWA_SNAPSHOTS);
        }
    }

    #[test]
    fn generic_engine_runs_qwen3_qknorm_continuous_batching_and_muse_glimmer_52l() {
        // 1. Qwen 3 with QK-norm through BatchModel continuous batching
        let q3_spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 64
            }"#,
        )
        .unwrap();
        let mut q3 =
            GenericDecoderEngine::from_backend(MockDecoderBackend::new(q3_spec, 4), 128, 4, 8)
                .unwrap();
        assert!(q3.can_admit(0, 8));
        let t0 = q3.prefill_slot(0, &[1, 2, 3, 4], greedy()).unwrap();
        let t1 = q3.prefill_slot(1, &[10, 11, 12], greedy()).unwrap();
        let next = q3
            .step_batch(&[0, 1], &[t0, t1], &[greedy(), greedy()])
            .unwrap();
        assert_eq!(next.len(), 2);
        assert_eq!(q3.slot_position(0), 5);
        assert_eq!(q3.slot_position(1), 4);
        q3.release_slot(1);

        // 2. Muse Glimmer 52L SWA+NoPE via DecoderArchSpec::from_hf_config_str
        let mut mg_spec =
            DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        mg_spec.vocab = 64;
        assert_eq!(mg_spec.layers.len(), 52);
        let mut mg =
            GenericDecoderEngine::from_backend(MockDecoderBackend::new(mg_spec, 2), 4096, 2, 16)
                .unwrap();
        let first = mg.prefill_slot(0, &[2, 3, 4, 5], greedy()).unwrap();
        let step1 = mg.step_greedy(first).unwrap();
        assert_eq!(mg.position(), 5);
        assert_eq!(step1, ((first as usize + 4 + 52) % 64) as u32);
    }

    #[test]
    fn generic_engine_dflash2_spec_step_stats_and_snapshot_restore() {
        let mut mg_spec =
            DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        mg_spec.vocab = 64;
        let backend = MockDecoderBackend::with_dflash(mg_spec, 2, Some(Dflash2Spec::new(4, 4)));
        let mut engine = GenericDecoderEngine::from_backend(backend, 4096, 2, 16).unwrap();
        assert!(engine.has_dflash());
        assert!(engine.has_spec());

        // Prefill with savepoint at 6, verify DFlash context committed.
        let prompt: Vec<u32> = (1..11).collect();
        let r1 = engine
            .prefill_slot_cached(0, &prompt, &prompt, &[], &[6], greedy())
            .unwrap();
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(engine.backend().dflash_ctx_len[0], 10);

        // Script first two draft tokens to match exact target predictions, third to mismatch.
        let d0 = engine.backend().predict_next(r1.first_token, 10);
        let d1 = engine.backend().predict_next(d0, 11);
        let d2_bad = (engine.backend().predict_next(d1, 12) + 5) % 64;
        let corr = engine.backend().predict_next(d1, 12);
        engine.backend_mut().scripted_drafts = vec![d0, d1, d2_bad];

        let out = engine
            .spec_step_solo(0, r1.first_token, 16, greedy())
            .unwrap();
        assert_eq!(out.drafted, 3);
        assert_eq!(out.tokens, vec![d0, d1, corr]);
        assert_eq!(engine.position(), 13);
        assert_eq!(engine.backend().dflash_ctx_len[0], 13);
        assert_eq!(engine.dflash_stats().rounds, 1);
        assert_eq!(engine.dflash_stats().accepted, 2);
        assert_eq!(engine.dflash_stats().proposed, 3);

        // Fork at savepoint 6 -> live prefix reuse rewinds DFlash ctx_len to 6 then commits 2 new tokens -> 8.
        let mut fork = prompt[..6].to_vec();
        fork.extend([30, 31]);
        let r2 = engine
            .prefill_slot_cached(0, &fork, &fork, &[], &[], greedy())
            .unwrap();
        assert_eq!(r2.cached_tokens, 6);
        assert_eq!(engine.backend().dflash_ctx_len[0], 8);
    }

    #[test]
    fn dflash2_context_has_no_gap_after_batched_steps_in_any_slot() {
        let mut mg_spec =
            DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        mg_spec.vocab = 64;
        let backend = MockDecoderBackend::with_dflash(mg_spec, 2, Some(Dflash2Spec::new(4, 4)));
        let mut engine = GenericDecoderEngine::from_backend(backend, 4096, 2, 16).unwrap();
        assert!(engine.solo_spec_any_slot());

        let mut next = vec![
            engine.prefill_slot(0, &[1, 2, 3, 4], greedy()).unwrap(),
            engine
                .prefill_slot(1, &[10, 11, 12, 13, 14], greedy())
                .unwrap(),
        ];
        // Overlap, a solo round in each slot, another overlap. The mock backend fails on a gap.
        for solo in [0, 1] {
            for _ in 0..3 {
                next = engine
                    .step_batch(&[0, 1], &next, &[greedy(), greedy()])
                    .unwrap();
            }
            let round = engine
                .spec_step_solo(solo, next[solo], 16, greedy())
                .unwrap();
            assert_eq!(round.drafted, 3);
            next[solo] = *round.tokens.last().unwrap();
            // The last token of a request takes a plain step, which must not leave a gap either.
            next[solo] = engine
                .spec_step_solo(solo, next[solo], 1, greedy())
                .unwrap()
                .tokens[0];
        }
        for slot in [0, 1] {
            assert_eq!(
                engine.backend().dflash_ctx_len[slot],
                engine.slot_position(slot)
            );
        }
    }

    #[test]
    fn generic_decoder_engine_unified_spec_session_lookup_and_dflash2() {
        use crate::spec_session::{LookupDrafter, SpecSession};

        let mut mg_spec =
            DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        mg_spec.vocab = 64;

        // 1. Plain baseline vs unified SpecSession<GenericDecoderEngine, LookupDrafter>
        let prompt = vec![1u32, 2, 3, 4, 5, 6, 1, 2, 3, 4];
        let mut plain_eng = GenericDecoderEngine::from_backend(
            MockDecoderBackend::new(mg_spec.clone(), 1),
            4096,
            1,
            16,
        )
        .unwrap();
        let mut plain_toks = Vec::with_capacity(12);
        let mut tok = plain_eng.prefill_slot(0, &prompt, greedy()).unwrap();
        plain_toks.push(tok);
        for _ in 1..12 {
            tok = plain_eng.step_greedy(tok).unwrap();
            plain_toks.push(tok);
        }

        let lk_eng = GenericDecoderEngine::from_backend(
            MockDecoderBackend::new(mg_spec.clone(), 1),
            4096,
            1,
            16,
        )
        .unwrap();
        let mut lk_sess = SpecSession::new(lk_eng, LookupDrafter::standalone());
        let lk_toks = lk_sess.generate(&prompt, 12).unwrap();
        assert_eq!(lk_toks, plain_toks);

        // 2. Unified SpecSession<GenericDecoderEngine, Dflash2EngineDrafter>
        let df_eng = GenericDecoderEngine::from_backend(
            MockDecoderBackend::with_dflash(mg_spec, 1, Some(Dflash2Spec::new(4, 4))),
            4096,
            1,
            16,
        )
        .unwrap();
        let mut df_sess = SpecSession::new(df_eng, Dflash2EngineDrafter);
        let df_toks = df_sess.generate(&prompt, 12).unwrap();
        assert_eq!(df_toks, plain_toks);
        assert!(df_sess.stats().dflash2_stats.rounds > 0);
    }
}
