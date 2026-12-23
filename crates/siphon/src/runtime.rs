//! Shared, backend-agnostic inference runtime contracts.
//!
//! Execution backends (`siphon-runtime` and future Laminar-backed backends) implement [`BatchModel`]
//! so the HTTP server and continuous-batching scheduler in `siphon-cli` do not need
//! per-architecture or per-backend event loops.

/// Hardware execution backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// NVIDIA CUDA on Linux/Windows (`siphon-runtime`).
    Cuda,
    /// AMD ROCm / HIP on Linux (`siphon-runtime::decoder_engine::RocmDecoderBackend`).
    Rocm,
    /// Apple Silicon Metal on macOS (`siphon-runtime::metal`).
    Metal,
    /// Cross-platform Vulkan 1.3 compute (`siphon-runtime::decoder_engine::VulkanDecoderBackend`).
    Vulkan,
    /// Portable multi-threaded CPU backend (`siphon-runtime::decoder_engine::CpuDecoderBackend`).
    Cpu,
}

impl BackendKind {
    /// Human-readable backend name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Rocm => "ROCm",
            Self::Metal => "Metal",
            Self::Vulkan => "Vulkan",
            Self::Cpu => "CPU",
        }
    }
}

/// Request-level sampling parameters shared across backends.
///
/// `temperature == 0.0` selects greedy decoding. Otherwise filters apply in the order
/// temperature, top-k, top-p, min-p, seeded deterministically by `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` for greedy argmax).
    pub temperature: f32,
    /// Keep at most this many highest-probability tokens (`0` disables top-k).
    pub top_k: u32,
    /// Nucleus cumulative probability threshold in `(0, 1]`.
    pub top_p: f32,
    /// Minimum probability relative to the top token in `[0, 1]`.
    pub min_p: f32,
    /// Per-request RNG seed for deterministic sampling across batching/speculation.
    pub seed: u64,
}

impl SamplingParams {
    /// Greedy decoding (`temperature = 0`).
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 0,
    };

    /// Whether these parameters select greedy argmax decoding.
    #[must_use]
    pub fn is_greedy(self) -> bool {
        self.temperature <= 0.0
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::GREEDY
    }
}

/// Result of one speculative decode round from a [`BatchModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecStepOutput {
    /// Target-verified tokens emitted this round (always at least one).
    pub tokens: Vec<u32>,
    /// Number of candidate tokens drafted before verification.
    pub drafted: usize,
}

/// One preprocessed image or video temporal frame attached to a prompt for [`BatchModel`].
#[derive(Debug, Clone, Copy)]
pub struct BatchMedia<'a> {
    /// Prompt token index of the first visual placeholder token (`<|image_pad|>` / `<|video_pad|>`).
    pub offset: usize,
    /// Preprocessed patch payload and `[frames, grid_h, grid_w]` dimensions.
    pub image: &'a crate::vision::PreparedImage,
}

/// Output of a prefix-cache-aware multimodal prefill into one [`BatchModel`] slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchPrefillResult {
    /// First generated token ID sampled from the final prompt position.
    pub first_token: u32,
    /// Number of leading prompt tokens restored from prefix cache (`0` on miss).
    pub cached_tokens: usize,
    /// Wall time spent encoding uncached images/video frames on the GPU, in seconds.
    pub vision_seconds: f64,
    /// Number of media items satisfied from prefix cache or vision embedding cache.
    pub vision_cached: usize,
}

/// Architecture- and backend-agnostic continuous-batching + solo-speculation model interface.
///
/// Any loaded model (Qwen 4 MoE, future Llama / Qwen 3 / DeepSeek CUDA or Metal models, or
/// mock backends in unit tests) can implement this trait and plug directly into Siphon's
/// continuous batching scheduler, solo speculative decoding, graceful drain, and cancellation.
pub trait BatchModel {
    /// Backend-specific compiled sampling parameters for one request.
    type Sampling: Copy;

    /// Short label used in logs and shutdown reports (e.g. `"qwen4"`, `"llama"`).
    fn name(&self) -> &'static str;

    /// Maximum number of concurrent request slots allocated on the device.
    fn max_batch(&self) -> usize;

    /// Per-slot context length capacity in tokens.
    fn capacity(&self) -> usize;

    /// Whether slot 0 has an attached speculative drafter (MTP, DFlash 2, etc.).
    fn has_spec(&self) -> bool;

    /// Returns `true` when the drafter state of every slot stays complete through
    /// [`Self::step_batch`], so [`Self::spec_step_solo`] works on any slot that runs alone.
    /// Otherwise only slot 0 can speculate, and only until its first [`Self::step_batch`].
    fn solo_spec_any_slot(&self) -> bool {
        false
    }

    /// Validates and converts request-level [`SamplingParams`] into backend parameters.
    fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling>;

    /// Prefills `prompt` into `slot` and returns its first generated token ID.
    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> anyhow::Result<u32>;

    /// Prefills a multimodal `prompt` with `media` spans into `slot`, returning
    /// `(first_token, vision_encode_seconds, vision_cache_hits)`.
    ///
    /// Default implementation delegates to [`Self::prefill_slot`] when `media` is empty and
    /// returns an error otherwise.
    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> anyhow::Result<(u32, f64, usize)> {
        if media.is_empty() {
            return Ok((self.prefill_slot(slot, prompt, sampling)?, 0.0, 0));
        }
        anyhow::bail!(
            "multimodal inputs are not supported by the {} backend (restart with --vision if supported)",
            self.name()
        )
    }

    /// Prefills `prompt` into `slot` using an optional prefix cache keyed by `key` (which
    /// embeds image/video content hashes for multimodal prompts) and saves prefix snapshots at
    /// `save_points`.
    ///
    /// Default implementation delegates to [`Self::prefill_slot_multimodal`] with zero cached tokens.
    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        _key: &[u32],
        media: &[BatchMedia<'_>],
        _save_points: &[usize],
        sampling: Self::Sampling,
    ) -> anyhow::Result<BatchPrefillResult> {
        let (first_token, vision_seconds, vision_cached) =
            self.prefill_slot_multimodal(slot, prompt, media, sampling)?;
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens: 0,
            vision_seconds,
            vision_cached,
        })
    }

    /// Starts the prefill that [`Self::prefill_slot_cached`] runs, so that the caller can run decode
    /// steps for other slots before it is done. `None` means that [`Self::resume_prefill`] has to
    /// finish it. [`Self::release_slot`] drops an unfinished one.
    ///
    /// The default implementation runs the whole prefill.
    fn start_prefill(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> anyhow::Result<Option<BatchPrefillResult>> {
        self.prefill_slot_cached(slot, prompt, key, media, save_points, sampling)
            .map(Some)
    }

    /// Runs the next chunk of the prefill that [`Self::start_prefill`] left unfinished in `slot`, and
    /// returns its result after the last one.
    fn resume_prefill(&mut self, slot: usize) -> anyhow::Result<Option<BatchPrefillResult>> {
        anyhow::bail!("slot {slot} has no unfinished prefill")
    }

    /// Waits until the device has finished everything submitted so far. Backends whose prefill
    /// chunks return earlier must implement it, or their chunks pile up in front of decode steps.
    fn wait_idle(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Current sequence length (in tokens) stored in `slot`.
    fn slot_position(&self, slot: usize) -> usize;

    /// Maximum draft tokens per stream supported by [`Self::step_batch_spec`] (`0` if batched
    /// speculation is unavailable or unreserved).
    fn max_batch_spec_draft(&self) -> usize {
        0
    }

    /// Maximum total verification rows `batch * (k_draft + 1)` reserved for [`Self::step_batch_spec`].
    fn max_batch_spec_verify_rows(&self) -> usize {
        0
    }

    /// Runs one speculative decode step on `slot` when running solo with a synced drafter.
    /// `slot` is always 0 unless [`Self::solo_spec_any_slot`] returns `true`.
    fn spec_step_solo(
        &mut self,
        slot: usize,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> anyhow::Result<SpecStepOutput>;

    /// Returns `true` when [`Self::spec_step_solo`] uses a separate solo drafter (e.g. DFlash 2)
    /// that does not advance the multi-stream [`Self::step_batch_spec`] drafter (e.g. MTP).
    fn solo_spec_desyncs_batch_spec(&self) -> bool {
        false
    }

    /// Runs one batched speculative decode round across `slots` drafting `k_draft` tokens per
    /// stream, returning one [`SpecStepOutput`] per slot.
    fn step_batch_spec(
        &mut self,
        _slots: &[usize],
        _tokens: &[u32],
        _k_draft: usize,
        _samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<SpecStepOutput>> {
        anyhow::bail!(
            "batched speculative decoding is not supported by the {} backend",
            self.name()
        )
    }

    /// Runs one batched plain decode step across `slots` (aligned 1-to-1 with `tokens` and
    /// `samplings`), returning one next token ID per slot.
    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>>;

    /// Returns `true` if `slot` can currently be admitted with `prompt_tokens` tokens given
    /// shared KV pool occupancy. Backends with static per-slot caches always return `true`.
    fn can_admit(&self, _slot: usize, _prompt_tokens: usize) -> bool {
        true
    }

    /// Picks the slot of `free` (never empty) that should take a prompt with prefix cache key `key`.
    /// Backends that keep a finished request's cache in its slot return the slot whose cache the
    /// prompt continues, or the one whose cache is cheapest to lose.
    fn pick_slot(&self, free: &[usize], _key: &[u32]) -> usize {
        free[0]
    }

    /// Releases any dynamically pooled KV/indexer pages held by `slot` after its request ends.
    fn release_slot(&mut self, _slot: usize) {}
}
