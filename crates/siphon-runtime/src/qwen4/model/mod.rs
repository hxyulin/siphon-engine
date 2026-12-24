//! Single-stream prefill, CUDA-graph decode, and bundled MTP speculative decoding runner
//! for Qwen 4 MoE (`qwen4_moe`).

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    DevicePtrMut as _, DeviceRepr, ValidAsZeroBits,
};
use half::bf16;
use siphon::{BatchMedia, BatchPrefillResult, Qwen4Config, compute_mrope_positions};

use crate::{
    DeviceIn, DeviceOut, Gpu,
    gpu::{
        Cubins, GraphCache, HostMapped, PinnedBuf, capture_graph, copy_uva_bytes_async, sync_event,
    },
    ops::{
        cublaslt::CublasLt,
        linear::{Gemm, Gemv, Linear, Pace, Prefetch, Start},
        linear_fp8::{Fp8RawGemm, Fp8RawGemmQuantized, Fp8Rows, LinearFp8},
        linear_nvfp4::{LinearNvfp4, Nvfp4Rows},
        linear_rows::{LinearRows, RowsProduct, RowsWeight},
        qwen4::{
            GdnChunkScratch, MropeChunk, QsaHostStage, QsaSplitScratch, Qwen4ExpertGroupScratch,
            Qwen4Ops,
        },
        sample::{Sample, SampleBuffers, Sampling},
    },
    qwen4::{
        cpu_moe::CpuMoeRuntime,
        dflash2::{
            DEFAULT_QWEN4_DFLASH2_DRAFT, DFLASH2_BLOCK, Dflash2FeatureSource,
            MAX_QWEN4_DFLASH2_DRAFT, Qwen4Dflash2Runtime, Qwen4Dflash2Weights,
        },
        flashhead::MtpFlashHead,
        lora::{Qwen4Lora, Qwen4LoraPair, Qwen4LoraScratch},
        mtp_adaptive::{MAX_SAMPLED_ADAPTIVE_DRAFT, MtpAdaptiveController},
        prefix_cache::{PrefixSlab, Qwen4PrefixCache, Qwen4PrefixSnapshot, SlabRegion},
        vision::Qwen4VisionTower,
        weights::{
            HyperConnectionWeights, PleNgramTable, Qwen4Abliteration, Qwen4AttnWeights,
            Qwen4DenseMatrix, Qwen4MtpRoutedExperts, Qwen4MtpWeights, Qwen4RoutedExperts,
            Qwen4Weights,
        },
    },
    vmm::{PagePool, Pooled},
};

pub use crate::prompt_lookup::PromptLookupStats;
use crate::prompt_lookup::{MAX_LOOKUP_DRAFT as MAX_QWEN4_LOOKUP_DRAFT, PromptLookup};
pub use crate::qwen4::mtp_adaptive::{DEFAULT_QWEN4_DRAFT, MAX_QWEN4_DRAFT, MtpAdaptiveStats};

/// Binary file header magic for streamed F32 full-vocabulary reference log-probs.
const LOGPROBS_MAGIC: [u8; 8] = *b"Q4LOGP01";

/// Default chunk size for teacher-forcing perplexity / KL evaluation (`<= 32` stays on
/// `LinearRows` Tensor Core path for both BF16 and FP8 dense weights).
const EVAL_CHUNK: usize = 32;

/// Minimum query rows tiled per indexer score/top-k launch in low-VRAM headroom (< 1 GiB free,
/// e.g. 1M all-on-GPU FP8 KV), saving 48 MiB (`16 MiB` vs `64 MiB`) at 1M context.
const IDX_SCORE_LOW_TILE: usize = 16;
const IDX_SCORE_TILE: usize = 64;
const IDX_SCORE_MAX_FLOATS: usize = 1 << 20;
/// Larger indexer score budget (16 MiB) when ample VRAM headroom (>= 4 GiB) is available so
/// 32K–128K prefill runs 4x fewer `score_tc` tiles and fills all SMs during `topk`.
const IDX_SCORE_HIGH_MAX_FLOATS: usize = 4 << 20;

/// Low-headroom prefill chunk size (512 saves 113 MiB scratch vs 1024 so 1M all-on-GPU FP8 KV
/// fits cleanly on 32 GiB GPUs without host offloading).
const LOW_HEADROOM_QWEN4_CHUNK: usize = 512;

/// Default chunk size for Qwen 4 prompt prefill (1024 amortizes all 256 experts in 1 load).
pub const DEFAULT_QWEN4_CHUNK: usize = 1024;

/// High-headroom prefill chunk size (2048 fills `kTileT = 64` per NVFP4 expert tile on 24–32 GiB GPUs).
const HIGH_HEADROOM_QWEN4_CHUNK: usize = 2048;

/// Ultra-headroom prefill chunk size (4096 halves MoE NVFP4 expert weight reloads across long
/// prompts while `hc_up+hc_mix` and GDN sub-chunk at 2048 to stay inside Blackwell's 96 MiB L2).
const ULTRA_HEADROOM_QWEN4_CHUNK: usize = 4096;

/// Minimum free VRAM (after KV cache allocation) required to keep [`DEFAULT_QWEN4_CHUNK`].
const LOW_HEADROOM_MIN_FREE_BYTES: usize = 1024 * 1024 * 1024;

/// Minimum free VRAM (after KV cache allocation) required to auto-select [`HIGH_HEADROOM_QWEN4_CHUNK`].
const HIGH_HEADROOM_MIN_FREE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Minimum free VRAM (after KV cache allocation) required to auto-select [`ULTRA_HEADROOM_QWEN4_CHUNK`].
const ULTRA_HEADROOM_MIN_FREE_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Maximum target tokens verified in one speculative round (`MAX_QWEN4_LOOKUP_DRAFT + 1 = 32`,
/// covering bundled MTP up to `K = 7`, 7-step DFlash 2, and prompt-lookup streaks up to `K = 31`).
pub const MAX_QWEN4_VERIFY: usize = MAX_QWEN4_LOOKUP_DRAFT + 1;

const _: () = assert!(MAX_QWEN4_DRAFT < MAX_QWEN4_VERIFY);
const _: () = assert!(MAX_QWEN4_DFLASH2_DRAFT < MAX_QWEN4_VERIFY);

/// Maximum concurrent sequences supported by batched decoding (`step_batch`).
pub const MAX_QWEN4_BATCH: usize = 256;

/// Maximum total target verification rows (`B * (k + 1)`) in one batched speculative round
/// (`step_batch_spec`), supporting e.g. `B = 64 x w = 4` or `B = 32 x w = 8`.
pub const MAX_QWEN4_BATCH_VERIFY: usize = 256;

/// Cap per-cache captured batched CUDA graphs so fluctuating batch sizes (`1..=64`) keep
/// driver graph memory strictly bounded.
const MAX_BATCH_GRAPHS: usize = 16;

/// Result of one speculative MTP decode round.
#[derive(Debug, Clone)]
pub struct SpecStepResult {
    /// Newly emitted tokens (`1..=drafted + 1`): `accepted` draft tokens followed by 1 target
    /// correction/bonus token (which becomes the next round's `root_token`).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed by MTP in this round.
    pub drafted: usize,
    /// Number of proposed draft tokens accepted by the target model (`0..=drafted`).
    pub accepted: usize,
}

/// Options for teacher-forcing perplexity and KL-divergence evaluation
/// ([`Qwen4Model::eval_sequence`]).
#[derive(Debug, Default, Clone)]
pub struct EvalOptions<'a> {
    /// Optional output path to stream exact F32 full-vocabulary log-probs (`[T-1, vocab]`).
    pub save_ref_logprobs: Option<&'a Path>,
    /// Optional input path to a saved reference F32 log-probs file for exact full-vocab
    /// KL / reverse-KL / JSD / agreement comparison.
    pub compare_ref_logprobs: Option<&'a Path>,
}

/// Exact full-vocabulary divergence metrics comparing a test checkpoint against a reference.
#[derive(Debug, Clone)]
pub struct LogprobComparison {
    /// Reference model mean NLL (`-mean_t log P_ref(target_t)`).
    pub ref_mean_nll: f64,
    /// Reference model perplexity (`exp(ref_mean_nll)`).
    pub ref_ppl: f64,
    /// `test_ppl - ref_ppl`.
    pub delta_ppl: f64,
    /// `test_mean_nll - ref_mean_nll`.
    pub delta_nll: f64,
    /// Reference model mean Shannon entropy (nats).
    pub ref_mean_entropy: f64,
    /// Exact full-vocab forward KL divergence `mean_t KL(P_ref || P_test)` (nats).
    pub kl_fwd: f64,
    /// Exact full-vocab reverse KL divergence `mean_t KL(P_test || P_ref)` (nats).
    pub kl_rev: f64,
    /// Exact full-vocab Jensen-Shannon divergence `mean_t JSD(P_ref || P_test)` (nats).
    pub jsd: f64,
    /// Fraction of positions where `argmax(P_test) == argmax(P_ref)`.
    pub top1_agree: f64,
    /// Fraction of positions where `argmax(P_ref)` lies in top-5 of `P_test`.
    pub top5_hit: f64,
    /// Mean `|log P_ref(target) - log P_test(target)|`.
    pub mean_abs_nll_diff: f64,
    /// 95th-percentile `|log P_ref(target) - log P_test(target)|`.
    pub p95_abs_nll_diff: f64,
    /// Maximum `|log P_ref(target) - log P_test(target)|`.
    pub max_abs_nll_diff: f64,
}

/// Per-sequence teacher-forcing perplexity, entropy, and optional KL comparison results.
#[derive(Debug, Clone)]
pub struct SequenceEval {
    /// Number of evaluated next-token predictions (`tokens.len() - 1`).
    pub num_positions: usize,
    /// Mean negative log-likelihood (`-mean_t log P(target_t)`).
    pub mean_nll: f64,
    /// Perplexity (`exp(mean_nll)`).
    pub ppl: f64,
    /// Mean Shannon entropy (`mean_t H(P_t)`) over the full vocabulary, in nats.
    pub mean_entropy: f64,
    /// Fraction of positions where `argmax(P_t) == target_t`.
    pub top1_acc: f64,
    /// Optional full-vocabulary comparison against a saved reference log-probs file.
    pub comparison: Option<LogprobComparison>,
}

mod batch;
mod dense;
mod forward;
mod kv_state;
mod mtp_eval;
mod runtime_state;
mod spec_step;

pub(crate) use dense::{Bf16Proj, DenseLinear, DenseProj};
use dense::{
    PleStage, choose_dmtp_verify_width, prefetch_dense_list, prefetch_dense_list_with_extra,
    prefetch_final_hc_and_lm_head, read_f32_le_slice, run_mtp_routed_experts, run_ple_gather,
    run_ple_gather_readonly, run_routed_experts, write_f32_le_slice,
};
use kv_state::{GdnRecurrentBuf, GdnState, KCompCache, LayerState, PleState, QsaKvCache, QsaState};
pub use kv_state::{Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode, Qwen4KvPools};
use runtime_state::{
    BatchRuntime, BatchSpecRuntime, ExtraMtpSlot, ExtraSlotState, LayerBatchPtrs, MtpHeadMode,
    MtpRuntime, PendingMtpT1, PrefixRegionKind, QsaBatchPtrs, QsaKvBatchPtrs, Scratch,
    VerifyRuntime, draft_race_words,
};

/// Single-stream Qwen 4 MoE inference model on CUDA (with optional bundled MTP or external
/// DFlash 2 speculative drafter).
pub struct Qwen4Model {
    stream: Arc<CudaStream>,
    aux_stream: Arc<CudaStream>,
    fork_event: CudaEvent,
    join_event: CudaEvent,
    config: Qwen4Config,
    /// Persistent CPU AVX-512 MoE worker pool for host-offloaded NVFP4 layers.
    /// Declared BEFORE `weights` so worker threads are always joined before any `HostMapped`
    /// expert buffer is freed.
    cpu_moe: Option<CpuMoeRuntime>,
    weights: Qwen4Weights,
    /// Optional VRAM-resident copy of `weights.embed` (~1 GiB) allocated when >= 4 GiB
    /// VRAM headroom remains after KV/scratch, eliminating PCIe embedding gather stalls in prefill.
    embed_vram: Option<CudaSlice<bf16>>,
    linear: DenseLinear,
    ops: Qwen4Ops,
    fp8_scratch: Fp8Rows,
    sample: Sample,
    sample_bufs: SampleBuffers,
    layers: Vec<LayerState>,
    ple_states: Vec<Option<PleState>>,
    ple_hist_host: [i64; 2],
    ple_stage: Option<PleStage>,
    /// Secondary pinned PLE staging buffer for zero-stall double-buffered multi-chunk prefill.
    /// Decode/verify/batch CUDA graphs always read slot 0 (`ple_stage`).
    ple_stage_alt: Option<PleStage>,
    ple_stage_done: [CudaEvent; 2],
    ple_stage_slot: usize,
    scratch: Scratch,
    verify: Option<VerifyRuntime>,
    mtp: Option<MtpRuntime>,
    dflash2: Option<Qwen4Dflash2Runtime>,
    /// True when `dflash2`'s sliding KV rings match slot 0's current position (invalidated by
    /// multi-stream `step_batch` / `step_batch_spec` stepping slot 0 without DFlash 2).
    dflash2_slot0_valid: bool,
    vision: Option<Qwen4VisionTower>,
    abliteration: Option<Qwen4Abliteration>,
    lora: Option<Qwen4Lora>,
    kv_mode: Qwen4KvMode,
    kv_pools: Option<Qwen4KvPools>,
    gdn_state_mode: Qwen4GdnStateMode,
    indexer_mode: Qwen4IndexerMode,
    capacity: usize,
    pos: usize,
    rope_delta: i32,
    /// True while a request currently owns slot 0 (`false` after `release_slot(0)`).
    slot0_active: bool,
    /// Prefix key whose append-only Full-Attention (and optionally MTP) KV currently sits live
    /// in slot 0's mapped buffers across `release_slot(0)` for zero-copy warm restores.
    live_kv_key: Vec<u32>,
    live_kv_rope_delta: i32,
    live_kv_mtp_pos: usize,
    decode_graphs: GraphCache<(bool, bool)>,
    batch: Option<BatchRuntime>,
    prefix_cache: Option<Qwen4PrefixCache>,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("capacity", &self.capacity)
            .field("pos", &self.pos)
            .field("has_mtp", &self.mtp.is_some())
            .field("has_dflash2", &self.dflash2.is_some())
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens
    /// with default BF16 GPU KV caches.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device allocations fail.
    pub fn new(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        Self::new_with_kv(gpu, config, weights, capacity, Qwen4KvMode::Bf16)
    }

    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens
    /// using the selected [`Qwen4KvMode`] and default FP32 GDN recurrent state.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device/host allocations fail.
    pub fn new_with_kv(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
    ) -> anyhow::Result<Self> {
        Self::new_with_options(
            gpu,
            config,
            weights,
            capacity,
            kv_mode,
            Qwen4GdnStateMode::default(),
        )
    }

    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens
    /// using the selected [`Qwen4KvMode`] and [`Qwen4GdnStateMode`].
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device/host allocations fail.
    pub fn new_with_options(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
        gdn_state_mode: Qwen4GdnStateMode,
    ) -> anyhow::Result<Self> {
        Self::new_with_pools(
            gpu,
            config,
            weights,
            capacity,
            kv_mode,
            gdn_state_mode,
            None,
        )
    }

    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens per
    /// slot, optionally backing QSA KV caches and compressed indexer keys with shared CUDA VMM
    /// [`Qwen4KvPools`] so many concurrent slots dynamically share total GPU/host KV memory.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device/host allocations fail.
    pub fn new_with_pools(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
        gdn_state_mode: Qwen4GdnStateMode,
        kv_pools: Option<Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        Self::new_with_pools_and_indexer(
            gpu,
            config,
            weights,
            capacity,
            kv_mode,
            gdn_state_mode,
            Qwen4IndexerMode::default(),
            kv_pools,
        )
    }

    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens per
    /// slot using the selected [`Qwen4KvMode`], [`Qwen4GdnStateMode`], [`Qwen4IndexerMode`],
    /// and optional shared CUDA VMM [`Qwen4KvPools`].
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device/host allocations fail.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "initializes CUDA streams, ops, layer caches, scratch buffers, and optional MTP runtime"
    )]
    pub fn new_with_pools_and_indexer(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
        gdn_state_mode: Qwen4GdnStateMode,
        indexer_mode: Qwen4IndexerMode,
        kv_pools: Option<Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        ensure!(capacity > 0, "capacity must be positive");
        let stream = Arc::clone(gpu.stream());
        let aux_stream = gpu.context().new_stream()?;
        let fork_event = sync_event(&stream)?;
        let join_event = sync_event(&aux_stream)?;
        let expert_kind = match weights.expert_format() {
            crate::qwen4::Qwen4ExpertFormat::Nvfp4 => siphon_kernels::Qwen4ExpertKind::Nvfp4,
            crate::qwen4::Qwen4ExpertFormat::Hint4L | crate::qwen4::Qwen4ExpertFormat::Hint4XL => {
                siphon_kernels::Qwen4ExpertKind::Hint4Xl
            }
            crate::qwen4::Qwen4ExpertFormat::Bf16
            | crate::qwen4::Qwen4ExpertFormat::Fp8Block128 => siphon_kernels::Qwen4ExpertKind::Fp8,
            crate::qwen4::Qwen4ExpertFormat::Mixed => siphon_kernels::Qwen4ExpertKind::All,
        };
        let cubins = Cubins::for_profile(&siphon_kernels::ModelKernelProfile::Qwen4(
            siphon_kernels::Qwen4Profile {
                hidden_size: config.hidden_size,
                intermediate_size: config.moe_intermediate_size,
                num_experts: config.num_experts,
                top_k: config.num_experts_per_tok,
                head_dim: config.head_dim,
                num_q_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                rms_norm_eps: config.rms_norm_eps,
                has_vision: false,
                expert_kind,
            },
        ))?;
        let linear = DenseLinear::load_with(gpu.context(), &stream, &cubins)?;
        let ops = Qwen4Ops::load_with(gpu.context(), &cubins)?;
        let sample = Sample::load_with(gpu.context(), &cubins)?;
        let sample_bufs = SampleBuffers::new(&stream, MAX_QWEN4_BATCH_VERIFY)?;

        let max_groups = capacity.div_ceil(config.indexer_compress_ratio);
        let conv_dim = config.linear_conv_dim();
        let nv = config.linear_num_value_heads;
        let hc_h = config.hc_hidden_size();
        let eos = i64::from(config.primary_eos_id());

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(config.num_hidden_layers);
        for lw in &weights.layers {
            let state = match &lw.attn {
                Qwen4AttnWeights::Linear(_) => LayerState::Linear(GdnState {
                    conv: stream.alloc_zeros::<bf16>(3 * conv_dim)?,
                    recurrent: GdnRecurrentBuf::alloc(&stream, nv * 128 * 128, gdn_state_mode)?,
                }),
                Qwen4AttnWeights::Full(_) => LayerState::Full(QsaState::alloc(
                    &stream,
                    capacity,
                    &config,
                    kv_mode,
                    indexer_mode,
                    kv_pools.as_ref(),
                )?),
            };
            layers.push(state);

            let ple = if lw.ple.is_some() {
                let hist = stream.clone_htod(&[eos, eos])?;
                let conv = stream.alloc_zeros::<bf16>(9 * hc_h)?;
                Some(PleState {
                    token_hist: hist,
                    conv,
                })
            } else {
                None
            };
            ple_states.push(ple);
        }

        // `Scratch::idx_scores` is tiled to `IDX_SCORE_TILE` (64) rows regardless of `max_chunk`,
        // so scratch scales linearly (~190 MiB per 1024 tokens). When VRAM headroom permits
        // (>= 2 GiB free after KV cache allocation, e.g., RTX 5090 32 GiB even at 512K), raise
        // prefill chunk size to 2048 so grouped NVFP4 experts hit full `kTileT = 64` tiles
        // (`2048 * 8 / 256 = 64` tokens/expert) and halve MoE/dense weight reloads across long prompts.
        // Subtract any uncreated lazy GPU VMM pool pages so scratch sizing respects the pool budget.
        let planned_uncreated_gpu = kv_pools.as_ref().map_or(0, |p| {
            p.gpu
                .total_pages()
                .saturating_sub(p.gpu.created_pages())
                .saturating_mul(p.gpu.page_bytes())
        });
        let free_after_kv = gpu
            .memory()
            .map_or(0, |m| m.free.saturating_sub(planned_uncreated_gpu));
        let high_headroom = free_after_kv >= ULTRA_HEADROOM_MIN_FREE_BYTES;
        let low_headroom = free_after_kv > 0 && free_after_kv < LOW_HEADROOM_MIN_FREE_BYTES;
        let default_chunk = if high_headroom {
            ULTRA_HEADROOM_QWEN4_CHUNK
        } else if free_after_kv >= HIGH_HEADROOM_MIN_FREE_BYTES {
            HIGH_HEADROOM_QWEN4_CHUNK
        } else if low_headroom {
            LOW_HEADROOM_QWEN4_CHUNK
        } else {
            DEFAULT_QWEN4_CHUNK
        };
        let requested_chunk = std::env::var("SIPHON_QWEN4_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= MAX_QWEN4_VERIFY)
            .unwrap_or(default_chunk);
        let max_chunk = requested_chunk.min(capacity).max(MAX_QWEN4_BATCH);
        let max_out_elems =
            (max_chunk * conv_dim.max(hc_h)).max(MAX_QWEN4_VERIFY * config.vocab_size);
        linear.reserve_cublaslt_scratch(&stream, max_chunk, hc_h, max_out_elems)?;
        let need_nvfp4_tc = weights.lm_head.is_nvfp4()
            || weights.layers.iter().any(|lw| {
                lw.attn_hc.input_mix_down.is_nvfp4()
                    || lw.mlp_hc.input_mix_down.is_nvfp4()
                    || match &lw.attn {
                        Qwen4AttnWeights::Linear(g) => {
                            g.in_proj_qkv.is_nvfp4() || g.out_proj.is_nvfp4()
                        }
                        Qwen4AttnWeights::Full(q) => q.q_proj.is_nvfp4() || q.o_proj.is_nvfp4(),
                    }
            });
        if need_nvfp4_tc {
            let max_nvfp4_k = if weights.layers.iter().any(|lw| {
                lw.attn_hc.input_mix_down.is_nvfp4() || lw.mlp_hc.input_mix_down.is_nvfp4()
            }) {
                hc_h
            } else if weights.layers.iter().any(|lw| match &lw.attn {
                Qwen4AttnWeights::Linear(g) => g.out_proj.is_nvfp4(),
                Qwen4AttnWeights::Full(q) => q.o_proj.is_nvfp4(),
            }) {
                config
                    .linear_value_dim()
                    .max(config.num_attention_heads * config.head_dim)
            } else {
                config.hidden_size
            };
            linear.reserve_nvfp4_scratch(
                &stream,
                max_chunk.max(MAX_QWEN4_BATCH),
                max_chunk.max(MAX_QWEN4_BATCH) * max_nvfp4_k,
            )?;
        }
        if weights.has_int8_dense() || weights.lm_head.is_int8() {
            let max_int8_k = hc_h
                .max(config.linear_value_dim())
                .max(config.num_attention_heads * config.head_dim)
                .max(config.hidden_size);
            linear.reserve_int8_scratch(
                &stream,
                max_chunk.max(MAX_QWEN4_BATCH),
                max_chunk.max(MAX_QWEN4_BATCH) * max_int8_k,
            )?;
        }
        let fp8_scratch_vals = if weights.has_fp8_dense() || weights.lm_head.is_fp8() {
            max_chunk * config.hidden_size * 5
        } else {
            1
        };
        let fp8_scratch = Fp8Rows::new(&stream, fp8_scratch_vals)?;
        let scratch = Scratch::new(
            &stream,
            &config,
            max_chunk,
            max_groups,
            kv_mode,
            weights.mtp.is_some(),
            high_headroom,
            low_headroom,
        )?;
        let (verify, mtp) = if weights.mtp.is_some() {
            (
                Some(VerifyRuntime::new(&stream, &config)?),
                Some(MtpRuntime::new(
                    &stream,
                    &linear,
                    &ops,
                    &weights.lm_head,
                    &config,
                    capacity,
                    max_chunk,
                    kv_mode,
                    indexer_mode,
                    kv_pools.as_ref(),
                )?),
            )
        } else {
            (None, None)
        };

        let ple_stage_rows = max_chunk.max(MAX_QWEN4_BATCH).max(MAX_QWEN4_BATCH_VERIFY);
        let ple_stage = PleStage::for_weights(&stream, &weights, ple_stage_rows, config.ple_dim())?;
        let ple_stage_alt = if ple_stage.is_some() {
            PleStage::for_weights(&stream, &weights, max_chunk, config.ple_dim())?
        } else {
            None
        };
        let ple_stage_done = [sync_event(&stream)?, sync_event(&stream)?];

        let cpu_moe =
            if weights.offload_mode.uses_cpu_moe() && weights.offloaded_expert_layers() > 0 {
                CpuMoeRuntime::new(&stream, &config, &weights)?
            } else {
                None
            };

        let embed_bytes = weights.embed.slice().len() * std::mem::size_of::<bf16>();
        let free_after_scratch = gpu
            .memory()
            .map_or(0, |m| m.free.saturating_sub(planned_uncreated_gpu));
        let embed_vram = if free_after_scratch >= embed_bytes + (4usize << 30) {
            // SAFETY: immediately initialized via `memcpy_dtod` below before any read.
            let mut dst = unsafe { stream.alloc::<bf16>(weights.embed.slice().len()) }?;
            stream.memcpy_dtod(weights.embed.slice(), &mut dst)?;
            Some(dst)
        } else {
            None
        };

        Ok(Self {
            stream,
            aux_stream,
            fork_event,
            join_event,
            config,
            cpu_moe,
            weights,
            embed_vram,
            linear,
            ops,
            fp8_scratch,
            sample,
            sample_bufs,
            layers,
            ple_states,
            ple_hist_host: [eos, eos],
            ple_stage,
            ple_stage_alt,
            ple_stage_done,
            ple_stage_slot: 0,
            scratch,
            verify,
            mtp,
            dflash2: None,
            dflash2_slot0_valid: false,
            vision: None,
            abliteration: None,
            lora: None,
            kv_mode,
            kv_pools,
            gdn_state_mode,
            indexer_mode,
            capacity,
            pos: 0,
            rope_delta: 0,
            slot0_active: false,
            live_kv_key: Vec::new(),
            live_kv_rope_delta: 0,
            live_kv_mtp_pos: 0,
            decode_graphs: GraphCache::default(),
            batch: None,
            prefix_cache: None,
        })
    }

    /// Returns `(num_threads, cpu_slots)` if the CPU SIMD offloaded-expert pool is active.
    #[must_use]
    pub fn cpu_offload_info(&self) -> Option<(usize, usize)> {
        self.cpu_moe
            .as_ref()
            .map(|c| (c.num_threads(), c.cpu_slots()))
    }

    /// Returns the active CPU SIMD ISA label (`"avx512-bf16"` or `"avx2-fma"`) when the
    /// CPU offloaded-expert pool is active.
    #[must_use]
    pub fn cpu_offload_isa(&self) -> Option<&'static str> {
        self.cpu_moe.as_ref().map(CpuMoeRuntime::isa)
    }

    /// Returns the number of offloaded layers dispatched through the host CPU SIMD / dual-bus pool.
    #[must_use]
    pub fn cpu_offload_layers(&self) -> usize {
        self.cpu_moe
            .as_ref()
            .map_or(0, CpuMoeRuntime::enabled_layers)
    }

    /// Enables or disables the host-RAM LRU prefix cache (0 bytes GPU VRAM).
    ///
    /// Pass `max_entries == 0` to disable and free any cached prefix snapshots.
    pub fn enable_prefix_cache(&mut self, max_entries: usize, max_bytes: usize, ttl: Duration) {
        if max_entries == 0 || max_bytes == 0 {
            self.prefix_cache = None;
        } else {
            self.prefix_cache = Some(Qwen4PrefixCache::new(max_entries, max_bytes, ttl));
        }
    }

    /// Clears all cached prefix snapshots without disabling the prefix cache.
    pub fn clear_prefix_cache(&mut self) {
        if let Some(cache) = &mut self.prefix_cache {
            cache.clear();
        }
    }

    /// Attaches Qwen 4's 27-layer CUDA vision tower to enable multimodal (`--vision`) prefill.
    pub fn attach_vision(&mut self, vision: Qwen4VisionTower) {
        self.vision = Some(vision);
    }

    /// Returns true if a vision tower is attached to this model.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Attaches an external DFlash 2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) to this model.
    ///
    /// Lazily allocates shared speculative-verify rollback buffers if not already present (so
    /// DFlash 2 works without loading bundled MTP) and clears cached decode/verify CUDA graphs
    /// so target hidden-state tapping at `target_layer_ids` is captured cleanly.
    ///
    /// # Errors
    ///
    /// Returns an error if the drafter dimensions mismatch or CUDA allocation fails.
    pub fn attach_dflash2(
        &mut self,
        gpu: &Gpu,
        weights: Qwen4Dflash2Weights,
        causal_block: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            weights.hidden_size == self.config.hidden_size
                && weights.vocab_size == self.config.vocab_size,
            "DFlash 2 weights (hidden={}, vocab={}) do not match target (hidden={}, vocab={})",
            weights.hidden_size,
            weights.vocab_size,
            self.config.hidden_size,
            self.config.vocab_size
        );
        ensure!(
            !weights.is_dmtp() || self.mtp.is_some(),
            "DMTP drafter requires bundled native MTP weights to be loaded in the target model"
        );
        if self.verify.is_none() {
            self.verify = Some(VerifyRuntime::new(&self.stream, &self.config)?);
        }
        if self.kv_mode == Qwen4KvMode::Fp8
            && self
                .scratch
                .qsa_split
                .as_ref()
                .is_none_or(|s| s.max_rows() < MAX_QWEN4_VERIFY)
        {
            self.scratch.qsa_split = Some(QsaSplitScratch::new(
                &self.stream,
                MAX_QWEN4_VERIFY,
                self.config.num_attention_heads,
                self.config.head_dim,
            )?);
        }
        let argmax_need = MAX_QWEN4_VERIFY * self.config.vocab_size.div_ceil(16);
        if self.scratch.argmax_vals.len() < argmax_need {
            self.scratch.argmax_vals = self.stream.alloc_zeros::<f32>(argmax_need)?;
            self.scratch.argmax_idxs = self.stream.alloc_zeros::<i32>(argmax_need)?;
        }
        let need_fp8_vals = self.scratch.max_chunk * self.config.hidden_size * 5;
        if weights.has_fp8_dense() && self.fp8_scratch.values().len() < need_fp8_vals {
            self.fp8_scratch = Fp8Rows::new(&self.stream, need_fp8_vals)?;
        }
        let runtime = Qwen4Dflash2Runtime::new(
            gpu,
            weights,
            &self.weights.lm_head,
            self.capacity,
            self.scratch.max_chunk,
            causal_block,
        )?;
        self.dflash2 = Some(runtime);
        self.dflash2_slot0_valid = true;
        self.decode_graphs.clear();
        if let Some(mtp) = &mut self.mtp {
            mtp.draft_graphs.clear();
            mtp.fused_graphs.clear();
            mtp.pending_t1 = None;
        }
        if let Some(verify) = &mut self.verify {
            verify.verify_graphs.clear();
        }
        if let Some(batch) = &mut self.batch {
            batch.graphs.clear();
        }
        Ok(())
    }

    /// Attaches or clears a runtime output-space directional ablation (`edit.safetensors`).
    ///
    /// Clears cached decode and verify CUDA graphs so the projection kernels are captured
    /// cleanly on the next step.
    ///
    /// # Errors
    ///
    /// Returns an error if the edit's dimensions do not match this model.
    pub fn attach_abliteration(&mut self, edit: Option<Qwen4Abliteration>) -> anyhow::Result<()> {
        if let Some(ref e) = edit {
            ensure!(
                e.hidden_size == self.config.hidden_size
                    && e.layers.len() == self.config.num_hidden_layers,
                "abliteration edit (layers={}, hidden={}) does not match model (layers={}, hidden={})",
                e.layers.len(),
                e.hidden_size,
                self.config.num_hidden_layers,
                self.config.hidden_size
            );
        }
        self.abliteration = edit;
        self.decode_graphs.clear();
        if let Some(verify) = &mut self.verify {
            verify.verify_graphs.clear();
        }
        if let Some(batch) = &mut self.batch {
            batch.graphs.clear();
            if let Some(spec) = &mut batch.spec {
                spec.verify_graphs.clear();
                spec.mtp_step_graphs.clear();
            }
        }
        self.clear_prefix_cache();
        Ok(())
    }

    /// Whether a runtime abliteration edit is currently attached.
    #[must_use]
    pub const fn has_abliteration(&self) -> bool {
        self.abliteration.is_some()
    }

    /// Attaches or clears a runtime HuggingFace PEFT LoRA adapter.
    ///
    /// Clears cached decode, verify, and batch CUDA graphs as well as the prefix cache so LoRA
    /// delta launches are cleanly captured on the next step.
    ///
    /// # Errors
    ///
    /// Returns an error if the adapter's dimensions do not match this model.
    pub fn attach_lora(&mut self, lora: Option<Qwen4Lora>) -> anyhow::Result<()> {
        if let Some(ref l) = lora {
            ensure!(
                l.hidden_size == self.config.hidden_size
                    && l.layers.len() == self.config.num_hidden_layers,
                "LoRA adapter (layers={}, hidden={}) does not match model (layers={}, hidden={})",
                l.layers.len(),
                l.hidden_size,
                self.config.num_hidden_layers,
                self.config.hidden_size
            );
        }
        self.lora = lora;
        self.decode_graphs.clear();
        if let Some(verify) = &mut self.verify {
            verify.verify_graphs.clear();
        }
        if let Some(batch) = &mut self.batch {
            batch.graphs.clear();
            if let Some(spec) = &mut batch.spec {
                spec.verify_graphs.clear();
                spec.mtp_step_graphs.clear();
            }
        }
        self.clear_prefix_cache();
        Ok(())
    }

    /// Whether a runtime LoRA adapter is currently attached.
    #[must_use]
    pub const fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    /// Applies a single zero-padded BF16 [`Qwen4LoraPair`] delta in place onto `dst`:
    /// `dst[0..rows, :] += (x[0..rows, :] @ A^T) @ B_scaled^T`.
    ///
    /// Uses pre-allocated [`Qwen4LoraScratch`] in chunks of `scratch.max_rows` (256), ensuring
    /// zero per-step allocations and full CUDA graph compatibility.
    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint Qwen4Model fields avoid borrow conflicts inside layer forward loops"
    )]
    pub(super) fn apply_lora_pair(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        scratch: &mut Qwen4LoraScratch,
        pair: &Qwen4LoraPair,
        x: &CudaSlice<bf16>,
        dst: &mut CudaSlice<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 || pair.scale == 0.0 {
            return Ok(());
        }
        let in_dim = pair.in_features;
        let out_dim = pair.out_features;
        let p_rank = pair.padded_rank;
        let chunk = scratch.max_rows;
        for r0 in (0..rows).step_by(chunk) {
            let sub = (rows - r0).min(chunk);
            let x_range = r0 * in_dim..(r0 + sub) * in_dim;
            let y_range = r0 * out_dim..(r0 + sub) * out_dim;
            {
                let x_sub = x.slice(x_range);
                let mut mid_sub = scratch.mid.slice_mut(..sub * p_rank);
                linear.gemm_bf16(
                    stream,
                    &mut [Bf16Proj::new(&pair.a, &x_sub, &mut mid_sub)],
                    sub,
                )?;
            }
            {
                let mid_sub = scratch.mid.slice(..sub * p_rank);
                let mut delta_sub = scratch.delta.slice_mut(..sub * out_dim);
                linear.gemm_bf16(
                    stream,
                    &mut [Bf16Proj::new(&pair.b_scaled, &mid_sub, &mut delta_sub)],
                    sub,
                )?;
            }
            {
                let dst_ro = dst.slice(y_range.clone());
                let mut copy_sub = scratch.copy.slice_mut(..sub * out_dim);
                stream.memcpy_dtod(&dst_ro, &mut copy_sub)?;
            }
            let copy_sub = scratch.copy.slice(..sub * out_dim);
            let delta_sub = scratch.delta.slice(..sub * out_dim);
            let mut dst_sub = dst.slice_mut(y_range);
            ops.mtp_fuse_add(stream, &copy_sub, &delta_sub, &mut dst_sub, sub, out_dim, 1)?;
        }
        Ok(())
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Current sequence position (number of tokens processed).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the bundled 1-layer MTP drafter is loaded and ready for speculative decode.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Whether greedy MTP draft steps populate `mtp.pending_t1_conf` via the fused NVFP4
    /// 1-row LM-head argmax+confidence kernel (true for BF16/FP8 with draft NVFP4 head as well
    /// as direct NVFP4 target `lm_head`).
    #[must_use]
    fn has_mtp_conf(&self) -> bool {
        let Some(mtp) = &self.mtp else {
            return false;
        };
        mtp.nvfp4_lm_head.is_some()
            || matches!(&self.weights.lm_head, Qwen4DenseMatrix::Nvfp4(nv) if nv.k == 2048)
    }

    /// Enables or disables online confidence-gated dynamic-K early stopping for bundled MTP
    /// greedy speculative decoding (enabled by default).
    pub fn set_mtp_adaptive(&mut self, enabled: bool) {
        if let Some(mtp) = &mut self.mtp {
            mtp.adaptive_enabled = enabled;
        }
    }

    /// Whether online confidence-gated dynamic-K early stopping is enabled for bundled MTP.
    #[must_use]
    pub fn mtp_adaptive(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.adaptive_enabled)
    }

    /// Returns online adaptive MTP diagnostics (draft-depth histogram and learned GPU timing model).
    #[must_use]
    pub fn mtp_adaptive_stats(&self) -> Option<MtpAdaptiveStats> {
        self.mtp.as_ref().map(|m| m.adaptive.stats())
    }

    /// Returns prompt/history lookup speculation statistics for the current sequence.
    #[must_use]
    pub fn prompt_lookup_stats(&self) -> Option<PromptLookupStats> {
        self.mtp.as_ref().map(|m| m.prompt_lookup.stats())
    }

    /// Returns `(branched_rounds, leaf_wins)` for 1-leaf 2-branch tree verification.
    #[must_use]
    pub fn mtp_tree_stats(&self) -> Option<(usize, usize)> {
        self.verify
            .as_ref()
            .map(|v| (v.tree_branched_rounds, v.tree_leaf_wins))
    }

    /// Pre-captures CUDA graphs needed for bundled MTP speculative decoding up to `max_draft`
    /// tokens in the current dense/sparse context regime without executing any kernels or
    /// mutating model state. Eliminates mid-decode graph-capture stalls when adaptive-K
    /// switches between verify widths `W = 2..=max_draft + 1`.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA stream synchronization or graph capture fails.
    #[expect(
        clippy::too_many_lines,
        reason = "pre-captures draft, verify, plain-decode, commit, and fused MTP graphs together"
    )]
    pub fn warmup_mtp_graphs(
        &mut self,
        max_draft: usize,
        sampling: Sampling,
    ) -> anyhow::Result<()> {
        if self.mtp.is_none() || self.verify.is_none() {
            return Ok(());
        }
        let k_max = max_draft
            .min(MAX_QWEN4_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k_max == 0 {
            return Ok(());
        }
        self.wait_aux_commit()?;
        self.stream.synchronize()?;

        let fused_argmax = sampling.is_greedy();
        let vocab = self.config.vocab_size;
        let use_fused_sampled = !fused_argmax && self.has_mtp_conf();
        let head_mode = if fused_argmax {
            MtpHeadMode::Greedy
        } else if use_fused_sampled {
            MtpHeadMode::FusedSampled
        } else {
            MtpHeadMode::FullLogits
        };
        if use_fused_sampled && let Some(mtp) = &mut self.mtp {
            let words = draft_race_words(sampling);
            self.stream.memcpy_htod(&words, &mut mtp.draft_race_dev)?;
            mtp.last_draft_race = Some(sampling);
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.sample_pos_dev)?;
        }
        let use_adaptive_greedy =
            fused_argmax && k_max >= 2 && self.mtp_adaptive() && self.has_mtp_conf();
        let use_adaptive_sampled = !fused_argmax && k_max >= 2 && self.mtp_adaptive();
        let shortlist = if fused_argmax || use_fused_sampled {
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab)
        } else {
            None
        };
        let use_shortlist = shortlist.is_some();

        // 1. 1-token MTP draft graph(s): pre-capture step-0 and step >= 1 draft graphs.
        let mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
        let sparse_mtp_draft = (mtp_pos + 1) > self.config.indexer_budget;
        let has_fh = self
            .mtp
            .as_ref()
            .expect("checked is_some")
            .flashhead
            .is_some();
        let fh_variants: &[bool] =
            if self.dflash2.is_none() && head_mode == MtpHeadMode::Greedy && has_fh {
                &[false, true]
            } else {
                &[false]
            };
        for &prefer_fh in fh_variants {
            let dkey = (sparse_mtp_draft, head_mode, use_shortlist, prefer_fh);
            if !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .contains_key(&dkey)
            {
                let label = format!(
                    "qwen4_mtp_draft_s{}_m{}_v{}_f{}",
                    usize::from(dkey.0),
                    dkey.1.tag(),
                    usize::from(dkey.2),
                    usize::from(dkey.3)
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        1, true, dkey.0, true, dkey.1, shortlist, true, dkey.3, false,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("checked is_some")
                    .draft_graphs
                    .insert(dkey, graph);
            }
        }

        // 2. Target verify graphs (`w = 2..=k_max + 1` in greedy adaptive mode or when hybrid
        // prompt-lookup is enabled, `w = 2..=k_max.min(MAX_SAMPLED_ADAPTIVE_DRAFT) + 1` in
        // sampled adaptive mode without lookup, else `w = k_max + 1`).
        let lookup_enabled = self
            .mtp
            .as_ref()
            .is_some_and(|m| m.prompt_lookup.is_enabled());
        let (w_lo, w_hi) = if use_adaptive_greedy {
            (2, k_max + 1)
        } else if use_adaptive_sampled {
            let hi = if lookup_enabled {
                k_max + 1
            } else {
                k_max.min(MAX_SAMPLED_ADAPTIVE_DRAFT) + 1
            };
            (2, hi)
        } else if lookup_enabled {
            (k_max.min(3) + 1, k_max + 1)
        } else {
            (k_max + 1, k_max + 1)
        };
        for w in w_lo..=w_hi {
            let sparse_verify = (self.pos + w) > self.config.indexer_budget;
            let vkey = (w, sparse_verify, fused_argmax);
            if !self
                .verify
                .as_ref()
                .expect("checked is_some")
                .verify_graphs
                .contains_key(&vkey)
            {
                let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_verify(w, sparse_verify, fused_argmax)
                })
                .with_context(|| format!("capturing {label}"))?;
                self.verify
                    .as_mut()
                    .expect("checked is_some")
                    .verify_graphs
                    .insert(vkey, graph);
            }
        }

        // 3. Plain 1-token decode graph (for adaptive `k = 0` ultra-low-confidence skip).
        if use_adaptive_greedy && self.dflash2.is_none() {
            let sparse_dec = (self.pos + 1) > self.config.indexer_budget;
            let gkey = (sparse_dec, fused_argmax);
            if !self.decode_graphs.contains_key(&gkey) {
                let label = format!(
                    "qwen4_decode_s{}_a{}",
                    usize::from(sparse_dec),
                    usize::from(fused_argmax)
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_chunk(1, true, sparse_dec, fused_argmax)
                })
                .with_context(|| format!("capturing {label}"))?;
                self.decode_graphs.insert(gkey, graph);
            }
        }

        // 4. Commit graphs (`slot = 0..=w_hi - 1` + device-slot commit) and fused post-verify
        //    MTP graphs (`keep = 1..=w_hi`).
        let can_fuse = (fused_argmax || use_fused_sampled) && self.dflash2.is_none();
        let overlap_aux = can_fuse && self.linear.cublaslt.is_none();
        let _ = self.ensure_commit_devslot_graph(overlap_aux)?;
        for slot in 0..w_hi {
            let _ = self.ensure_commit_graph(slot, overlap_aux)?;
        }
        if can_fuse {
            for keep in 1..=w_hi {
                let sparse_fused = (mtp_pos + 1 + keep) > self.config.indexer_budget;
                let fkey = (keep, sparse_fused, head_mode, use_shortlist);
                if !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .fused_graphs
                    .contains_key(&fkey)
                {
                    let label = format!(
                        "qwen4_mtp_fused_r{keep}_s{}_m{}_v{}",
                        usize::from(sparse_fused),
                        head_mode.tag(),
                        usize::from(use_shortlist)
                    );
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            keep,
                            true,
                            sparse_fused,
                            true,
                            head_mode,
                            shortlist,
                            false,
                            false,
                            true,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .fused_graphs
                        .insert(fkey, graph);
                }
            }
        }
        Ok(())
    }

    /// Pre-captures verify and all commit CUDA graphs (`slot = 0..=k`, `keep = 1..=k + 1`) for
    /// DFlash 2 speculative decode so variable acceptance counts never trigger live CUDA graph
    /// capture stalls inside the timed decode loop.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA graph capture fails.
    pub fn warmup_dflash2_graphs(
        &mut self,
        max_draft: usize,
        sampling: Sampling,
    ) -> anyhow::Result<()> {
        if self.dflash2.is_none() || self.verify.is_none() {
            return Ok(());
        }
        let k = max_draft
            .min(MAX_QWEN4_DFLASH2_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 {
            return Ok(());
        }
        let w = k + 1;
        self.stream.synchronize()?;

        let fused_argmax = sampling.is_greedy();
        let sparse_verify = (self.pos + w) > self.config.indexer_budget;
        let vkey = (w, sparse_verify, fused_argmax);
        if !self
            .verify
            .as_ref()
            .expect("checked is_some")
            .verify_graphs
            .contains_key(&vkey)
        {
            let label = format!(
                "qwen4_verify_r{w}_s{}_a{}",
                usize::from(sparse_verify),
                usize::from(fused_argmax)
            );
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("checked is_some")
                .verify_graphs
                .insert(vkey, graph);
        }

        for slot in 0..=k {
            let _ = self.ensure_commit_graph(slot, true)?;
        }
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.warmup_commit_graphs(&self.stream, &self.linear, &self.ops, w, false)?;
        }
        Ok(())
    }

    /// Whether an external DFlash 2 or DMTP drafter is attached and ready for speculative decode.
    #[must_use]
    pub const fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Whether the attached external drafter is a DMTP (MTP + DFlash2) drafter.
    #[must_use]
    pub fn has_dmtp(&self) -> bool {
        self.dflash2.as_ref().is_some_and(|d| d.weights.is_dmtp())
    }

    /// Whether the attached DFlash 2 drafter uses causal attention within its 8-token block.
    #[must_use]
    pub fn dflash2_causal_block(&self) -> bool {
        self.dflash2.as_ref().is_some_and(|d| d.causal_block)
    }

    /// Updates whether the attached DFlash 2 drafter uses causal block attention.
    pub fn set_dflash2_causal_block(&mut self, causal_block: bool) {
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.causal_block = causal_block;
        }
    }

    /// Checkpoint weight format label (`"BF16"`, `"FP8-b128"`, or `"NVFP4"`).
    #[must_use]
    pub fn format_label(&self) -> &'static str {
        self.weights.format_label()
    }

    /// Whether dense decode projections and `lm_head` are quantized to per-row FP8.
    #[must_use]
    pub const fn has_fp8_dense(&self) -> bool {
        self.weights.has_fp8_dense()
    }

    /// Returns `true` when the model's PLE n-gram table is SSD-backed (`mmap`) rather than
    /// pinned in `HostMapped` RAM.
    #[must_use]
    pub const fn has_mmap_ple(&self) -> bool {
        self.ple_stage.is_some()
    }

    fn stage_ple_single_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        hist: [i64; 2],
        branch_parent: Option<usize>,
    ) -> anyhow::Result<()> {
        let stage = if slot == 0 {
            &mut self.ple_stage
        } else {
            &mut self.ple_stage_alt
        };
        let Some(stage) = stage else {
            return Ok(());
        };
        let Some(ple_w) = self.weights.layers.iter().find_map(|lw| lw.ple.as_ref()) else {
            return Ok(());
        };
        let dst = stage.as_bytes_mut()?;
        ple_w.gather_mmap_single_into(
            tokens,
            hist,
            branch_parent,
            self.config.heads_per_ngram,
            i64::from(self.config.primary_eos_id()),
            dst,
        );
        Ok(())
    }

    fn stage_ple_single(
        &mut self,
        tokens: &[u32],
        branch_parent: Option<usize>,
    ) -> anyhow::Result<()> {
        let hist = self.ple_hist_host;
        self.stage_ple_single_slot(0, tokens, hist, branch_parent)
    }

    fn stage_ple_single_from_dev(
        &mut self,
        rows: usize,
        branch_parent: Option<usize>,
    ) -> anyhow::Result<()> {
        if self.ple_stage.is_none() {
            return Ok(());
        }
        let mut toks = [0u32; MAX_QWEN4_VERIFY];
        self.stream
            .memcpy_dtoh(&self.scratch.token_ids.slice(..rows), &mut toks[..rows])?;
        self.stream.synchronize()?;
        self.stage_ple_single(&toks[..rows], branch_parent)
    }

    fn stage_ple_batch(&mut self, tokens: &[u32], slot_hists: &[[i64; 2]]) -> anyhow::Result<()> {
        let Some(stage) = &mut self.ple_stage else {
            return Ok(());
        };
        let Some(ple_w) = self.weights.layers.iter().find_map(|lw| lw.ple.as_ref()) else {
            return Ok(());
        };
        let dst = stage.as_bytes_mut()?;
        ple_w.gather_mmap_batch_into(
            tokens,
            slot_hists,
            self.config.heads_per_ngram,
            i64::from(self.config.primary_eos_id()),
            dst,
        );
        Ok(())
    }

    fn stage_ple_batch_verify(
        &mut self,
        tokens: &[u32],
        slot_hists: &[[i64; 2]],
        w: usize,
    ) -> anyhow::Result<()> {
        let Some(stage) = &mut self.ple_stage else {
            return Ok(());
        };
        let Some(ple_w) = self.weights.layers.iter().find_map(|lw| lw.ple.as_ref()) else {
            return Ok(());
        };
        let dst = stage.as_bytes_mut()?;
        ple_w.gather_mmap_batch_verify_into(
            tokens,
            slot_hists,
            w,
            self.config.heads_per_ngram,
            i64::from(self.config.primary_eos_id()),
            dst,
        );
        Ok(())
    }

    fn stage_ple_batch_verify_from_dev(
        &mut self,
        slot_hists: &[[i64; 2]],
        w: usize,
    ) -> anyhow::Result<()> {
        if self.ple_stage.is_none() {
            return Ok(());
        }
        let rows = slot_hists.len() * w;
        let mut toks = vec![0u32; rows];
        self.stream
            .memcpy_dtoh(&self.scratch.token_ids.slice(..rows), &mut toks)?;
        self.stream.synchronize()?;
        self.stage_ple_batch_verify(&toks, slot_hists, w)
    }

    /// Active QSA KV cache format and residency mode.
    #[must_use]
    pub const fn kv_mode(&self) -> Qwen4KvMode {
        self.kv_mode
    }

    /// Resets all recurrent, conv, PLE, KV, and MTP states back to position 0.
    ///
    /// # Errors
    ///
    /// Returns an error if any CUDA memset or copy fails.
    fn wait_aux_commit(&mut self) -> anyhow::Result<()> {
        if let Some(verify) = self.verify.as_mut()
            && verify.aux_commit_pending
        {
            self.stream.wait(&verify.commit_done_event)?;
            verify.aux_commit_pending = false;
        }
        Ok(())
    }

    fn wait_batch_spec_commit_only(&mut self) -> anyhow::Result<()> {
        if let Some(batch_rt) = self.batch.as_mut()
            && let Some(spec) = batch_rt.spec.as_mut()
            && spec.commit_pending
        {
            self.stream.wait(&spec.commit_done)?;
            spec.commit_pending = false;
        }
        Ok(())
    }

    fn wait_batch_spec_commit(&mut self) -> anyhow::Result<()> {
        self.wait_batch_spec_commit_only()?;
        self.wait_aux_commit()
    }

    pub fn reset(&mut self) -> anyhow::Result<()> {
        self.wait_batch_spec_commit()?;
        let eos = i64::from(self.config.primary_eos_id());
        self.stream.memset_zeros(&mut self.scratch.pos_dev)?;
        for state in &mut self.layers {
            match state {
                LayerState::Linear(g) => {
                    self.stream.memset_zeros(&mut g.conv)?;
                    g.recurrent.memset_zeros(&self.stream)?;
                }
                LayerState::Full(q) => {
                    self.stream.memset_zeros(&mut q.idx_tail)?;
                }
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            self.stream.memcpy_htod(&[eos, eos], &mut ple.token_hist)?;
            self.stream.memset_zeros(&mut ple.conv)?;
        }
        self.ple_hist_host = [eos, eos];
        if let Some(mtp) = &mut self.mtp {
            mtp.reset(&self.stream)?;
        }
        if let Some(verify) = &mut self.verify {
            verify.tree_branched_rounds = 0;
            verify.tree_leaf_wins = 0;
            verify.ev_phc_valid = false;
        }
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.reset(&self.stream, &self.weights.lm_head)?;
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.live_kv_key.clear();
        self.live_kv_rope_delta = 0;
        self.live_kv_mtp_pos = 0;
        Ok(())
    }

    /// Returns the shared CUDA VMM KV/indexer page pools if this model was constructed in pooled
    /// mode via [`Self::new_with_pools`].
    #[must_use]
    pub fn kv_pools(&self) -> Option<&Qwen4KvPools> {
        self.kv_pools.as_ref()
    }

    fn layers_needed_pages(
        layers: &[LayerState],
        mtp: Option<&QsaState>,
        positions: usize,
        cfg: &Qwen4Config,
    ) -> (usize, usize) {
        let mut gpu = 0usize;
        let mut host = 0usize;
        for state in layers {
            if let LayerState::Full(q) = state {
                let (g, h) = q.needed_pages(positions, cfg);
                gpu += g;
                host += h;
            }
        }
        if let Some(m) = mtp {
            let (g, h) = m.needed_pages(positions, cfg);
            gpu += g;
            host += h;
        }
        (gpu, host)
    }

    fn layers_ensure_mapped(
        layers: &mut [LayerState],
        mtp: Option<&mut QsaState>,
        positions: usize,
        cfg: &Qwen4Config,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        for state in layers {
            if let LayerState::Full(q) = state {
                q.ensure_mapped(positions, cfg, stream)?;
            }
        }
        if let Some(m) = mtp {
            m.ensure_mapped(positions, cfg, stream)?;
        }
        Ok(())
    }

    fn layers_mapped_pages(layers: &[LayerState], mtp: Option<&QsaState>) -> (usize, usize) {
        let mut gpu = 0usize;
        let mut host = 0usize;
        for state in layers {
            if let LayerState::Full(q) = state {
                let (g, h) = q.mapped_pages();
                gpu += g;
                host += h;
            }
        }
        if let Some(m) = mtp {
            let (g, h) = m.mapped_pages();
            gpu += g;
            host += h;
        }
        (gpu, host)
    }

    fn layers_unmap_all(
        layers: &mut [LayerState],
        mtp: Option<&mut QsaState>,
    ) -> anyhow::Result<()> {
        for state in layers {
            if let LayerState::Full(q) = state {
                q.unmap_all()?;
            }
        }
        if let Some(m) = mtp {
            m.unmap_all()?;
        }
        Ok(())
    }

    /// Reclaims lazily retained VMM pages from idle (`!slot_active`) slots whenever the pool
    /// does not currently have `(need_gpu, need_host)` free pages. Never evicts `protect_slot`.
    fn reclaim_idle_slots_if_needed(
        &mut self,
        need_gpu: usize,
        need_host: usize,
        protect_slot: Option<usize>,
    ) -> anyhow::Result<()> {
        let Some(pools) = self.kv_pools.clone() else {
            return Ok(());
        };
        let satisfied = || {
            need_gpu <= pools.gpu.free_pages()
                && pools
                    .host
                    .as_ref()
                    .is_none_or(|hp| need_host <= hp.free_pages())
        };
        if satisfied() {
            return Ok(());
        }
        let mut synced = false;
        let mut ensure_synced = |stream: &Arc<CudaStream>| -> anyhow::Result<()> {
            if !synced {
                stream.synchronize()?;
                synced = true;
            }
            Ok(())
        };
        if protect_slot != Some(0) && !self.slot0_active {
            let (g, h) =
                Self::layers_mapped_pages(&self.layers, self.mtp.as_ref().map(|m| &m.state));
            if g > 0 || h > 0 {
                ensure_synced(&self.stream)?;
                Self::layers_unmap_all(&mut self.layers, self.mtp.as_mut().map(|m| &mut m.state))?;
                self.live_kv_key.clear();
                self.live_kv_mtp_pos = 0;
                if satisfied() {
                    return Ok(());
                }
            }
        }
        if let Some(batch_rt) = self.batch.as_mut() {
            let extra_len = batch_rt.extra_slots.len();
            for i in 0..extra_len {
                let s = i + 1;
                if protect_slot == Some(s) || batch_rt.extra_slots[i].slot_active {
                    continue;
                }
                let em_ref = batch_rt
                    .spec
                    .as_ref()
                    .and_then(|sp| sp.extra_mtp.get(i))
                    .map(|m| &m.state);
                let (g, h) = Self::layers_mapped_pages(&batch_rt.extra_slots[i].layers, em_ref);
                if g > 0 || h > 0 {
                    ensure_synced(&self.stream)?;
                    let em = batch_rt
                        .spec
                        .as_mut()
                        .and_then(|sp| sp.extra_mtp.get_mut(i))
                        .map(|m| &mut m.state);
                    Self::layers_unmap_all(&mut batch_rt.extra_slots[i].layers, em)?;
                    batch_rt.extra_slots[i].live_kv_key.clear();
                    batch_rt.extra_slots[i].live_kv_mtp_pos = 0;
                    if satisfied() {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn ensure_active_mapped(&mut self, target_positions: usize) -> anyhow::Result<()> {
        let Some(pools) = self.kv_pools.clone() else {
            return Ok(());
        };
        let target = target_positions.min(self.capacity);
        let (need_gpu, need_host) = Self::layers_needed_pages(
            &self.layers,
            self.mtp.as_ref().map(|m| &m.state),
            target,
            &self.config,
        );
        if need_gpu == 0 && need_host == 0 {
            return Ok(());
        }
        self.reclaim_idle_slots_if_needed(need_gpu, need_host, Some(0))?;
        let free_gpu = pools.gpu.free_pages();
        ensure!(
            need_gpu <= free_gpu,
            "Qwen4 GPU KV pool exhausted: need {need_gpu} pages for {target} tokens, {free_gpu} free of {}",
            pools.gpu.total_pages()
        );
        if let Some(hp) = &pools.host {
            let free_host = hp.free_pages();
            ensure!(
                need_host <= free_host,
                "Qwen4 host KV pool exhausted: need {need_host} pages for {target} tokens, {free_host} free of {}",
                hp.total_pages()
            );
        }
        Self::layers_ensure_mapped(
            &mut self.layers,
            self.mtp.as_mut().map(|m| &mut m.state),
            target,
            &self.config,
            &self.stream,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates and maps pooled KV pages across slot 0 and extra batch slots"
    )]
    fn ensure_batch_slots_mapped(
        pools: Option<&Qwen4KvPools>,
        cfg: &Qwen4Config,
        stream: &CudaStream,
        capacity: usize,
        slot0_layers: &mut [LayerState],
        slot0_pos: usize,
        slot0_active: bool,
        slot0_live_key: &mut Vec<u32>,
        slot0_live_mtp_pos: &mut usize,
        mut slot0_mtp: Option<&mut QsaState>,
        extra_slots: &mut [ExtraSlotState],
        mut extra_mtp: Option<&mut [ExtraMtpSlot]>,
        slots: &[usize],
        extra_tokens: usize,
    ) -> anyhow::Result<()> {
        let Some(pools) = pools else {
            return Ok(());
        };
        let mut need_gpu = 0usize;
        let mut need_host = 0usize;
        for &s in slots {
            let (g, h) = if s == 0 {
                let target = (slot0_pos + extra_tokens).min(capacity);
                Self::layers_needed_pages(slot0_layers, slot0_mtp.as_deref(), target, cfg)
            } else {
                let extra = &extra_slots[s - 1];
                let target = (extra.pos + extra_tokens).min(capacity);
                let em = extra_mtp.as_deref().map(|v| &v[s - 1].state);
                Self::layers_needed_pages(&extra.layers, em, target, cfg)
            };
            need_gpu += g;
            need_host += h;
        }
        if need_gpu == 0 && need_host == 0 {
            return Ok(());
        }
        let satisfied = || {
            need_gpu <= pools.gpu.free_pages()
                && pools
                    .host
                    .as_ref()
                    .is_none_or(|hp| need_host <= hp.free_pages())
        };
        if !satisfied() {
            let mut synced = false;
            if !slot0_active && !slots.contains(&0) {
                let (g, h) = Self::layers_mapped_pages(slot0_layers, slot0_mtp.as_deref());
                if g > 0 || h > 0 {
                    stream.synchronize()?;
                    synced = true;
                    Self::layers_unmap_all(slot0_layers, slot0_mtp.as_deref_mut())?;
                    slot0_live_key.clear();
                    *slot0_live_mtp_pos = 0;
                }
            }
            if !satisfied() {
                for (i, extra) in extra_slots.iter_mut().enumerate() {
                    let s = i + 1;
                    if extra.slot_active || slots.contains(&s) {
                        continue;
                    }
                    let em_ref = extra_mtp.as_deref().map(|v| &v[i].state);
                    let (g, h) = Self::layers_mapped_pages(&extra.layers, em_ref);
                    if g > 0 || h > 0 {
                        if !synced {
                            stream.synchronize()?;
                            synced = true;
                        }
                        let em = extra_mtp.as_deref_mut().map(|v| &mut v[i].state);
                        Self::layers_unmap_all(&mut extra.layers, em)?;
                        extra.live_kv_key.clear();
                        extra.live_kv_mtp_pos = 0;
                        if satisfied() {
                            break;
                        }
                    }
                }
            }
        }
        let free_gpu = pools.gpu.free_pages();
        ensure!(
            need_gpu <= free_gpu,
            "Qwen4 GPU KV pool exhausted in batch step: need {need_gpu} pages, {free_gpu} free of {}",
            pools.gpu.total_pages()
        );
        if let Some(hp) = &pools.host {
            let free_host = hp.free_pages();
            ensure!(
                need_host <= free_host,
                "Qwen4 host KV pool exhausted in batch step: need {need_host} pages, {free_host} free of {}",
                hp.total_pages()
            );
        }
        for &s in slots {
            if s == 0 {
                let target = (slot0_pos + extra_tokens).min(capacity);
                Self::layers_ensure_mapped(
                    slot0_layers,
                    slot0_mtp.as_deref_mut(),
                    target,
                    cfg,
                    stream,
                )?;
            } else {
                let extra = &mut extra_slots[s - 1];
                let target = (extra.pos + extra_tokens).min(capacity);
                let em = extra_mtp.as_deref_mut().map(|v| &mut v[s - 1].state);
                Self::layers_ensure_mapped(&mut extra.layers, em, target, cfg, stream)?;
            }
        }
        Ok(())
    }

    /// Returns `true` when `slot` has enough free (plus idle-reclaimable) pooled GPU and host
    /// pages to hold `target_positions` tokens.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, target_positions: usize) -> bool {
        if target_positions > self.capacity {
            return false;
        }
        let Some(pools) = &self.kv_pools else {
            return true;
        };
        let (need_gpu, need_host) = if slot == 0 {
            Self::layers_needed_pages(
                &self.layers,
                self.mtp.as_ref().map(|m| &m.state),
                target_positions,
                &self.config,
            )
        } else {
            let Some(batch_rt) = &self.batch else {
                return false;
            };
            let Some(extra) = batch_rt.extra_slots.get(slot - 1) else {
                return false;
            };
            let em = batch_rt
                .spec
                .as_ref()
                .and_then(|sp| sp.extra_mtp.get(slot - 1))
                .map(|m| &m.state);
            Self::layers_needed_pages(&extra.layers, em, target_positions, &self.config)
        };
        let mut reclaim_gpu = 0usize;
        let mut reclaim_host = 0usize;
        if slot != 0 && !self.slot0_active {
            let (g, h) =
                Self::layers_mapped_pages(&self.layers, self.mtp.as_ref().map(|m| &m.state));
            reclaim_gpu += g;
            reclaim_host += h;
        }
        if let Some(batch_rt) = &self.batch {
            for (i, extra) in batch_rt.extra_slots.iter().enumerate() {
                if i + 1 == slot || extra.slot_active {
                    continue;
                }
                let em = batch_rt
                    .spec
                    .as_ref()
                    .and_then(|sp| sp.extra_mtp.get(i))
                    .map(|m| &m.state);
                let (g, h) = Self::layers_mapped_pages(&extra.layers, em);
                reclaim_gpu += g;
                reclaim_host += h;
            }
        }
        if need_gpu > pools.gpu.free_pages().saturating_add(reclaim_gpu) {
            return false;
        }
        pools
            .host
            .as_ref()
            .is_none_or(|hp| need_host <= hp.free_pages().saturating_add(reclaim_host))
    }

    /// Marks `slot` idle while lazily retaining its mapped VMM pages and live KV prefix metadata
    /// so back-to-back multi-turn requests hitting the same prefix avoid `cuMemUnmap`/`cuMemMap`
    /// syscalls and skip copying append-only KV caches. Retained pages are automatically reclaimed
    /// on demand whenever another slot needs pool capacity.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot` is out of range or CUDA synchronization fails.
    pub fn release_slot(&mut self, slot: usize) -> anyhow::Result<()> {
        if self.kv_pools.is_none() {
            if slot == 0 {
                self.slot0_active = false;
            } else if let Some(batch_rt) = self.batch.as_mut()
                && let Some(extra) = batch_rt.extra_slots.get_mut(slot - 1)
            {
                extra.slot_active = false;
            }
            return Ok(());
        }
        self.wait_batch_spec_commit()?;
        self.stream.synchronize()?;
        if slot == 0 {
            self.pos = 0;
            self.rope_delta = 0;
            self.slot0_active = false;
            if let Some(mtp) = &mut self.mtp {
                mtp.pos = 0;
                mtp.pending_t1 = None;
            }
            return Ok(());
        }
        let batch_rt = self.batch.as_mut().context("batch runtime not reserved")?;
        let extra = batch_rt
            .extra_slots
            .get_mut(slot - 1)
            .with_context(|| format!("slot {slot} out of range"))?;
        extra.pos = 0;
        extra.rope_delta = 0;
        extra.slot_active = false;
        if let Some(m) = batch_rt
            .spec
            .as_mut()
            .and_then(|sp| sp.extra_mtp.get_mut(slot - 1))
        {
            m.pos = 0;
        }
        Ok(())
    }

    /// Unconditionally synchronizes and unmaps VMM pages held by every slot (`0..max_batch`).
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA synchronization or unmapping fails.
    pub fn release_all_slots(&mut self) -> anyhow::Result<()> {
        if self.kv_pools.is_none() {
            return Ok(());
        }
        self.wait_batch_spec_commit()?;
        self.stream.synchronize()?;
        self.pos = 0;
        self.rope_delta = 0;
        self.slot0_active = false;
        self.live_kv_key.clear();
        self.live_kv_mtp_pos = 0;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos = 0;
            mtp.pending_t1 = None;
        }
        Self::layers_unmap_all(&mut self.layers, self.mtp.as_mut().map(|m| &mut m.state))?;
        if let Some(batch_rt) = self.batch.as_mut() {
            for (i, extra) in batch_rt.extra_slots.iter_mut().enumerate() {
                extra.pos = 0;
                extra.rope_delta = 0;
                extra.slot_active = false;
                extra.live_kv_key.clear();
                extra.live_kv_mtp_pos = 0;
                let em = batch_rt
                    .spec
                    .as_mut()
                    .and_then(|sp| sp.extra_mtp.get_mut(i))
                    .map(|m| {
                        m.pos = 0;
                        &mut m.state
                    });
                Self::layers_unmap_all(&mut extra.layers, em)?;
            }
        }
        Ok(())
    }

    /// Prefills `tokens` in chunks (and synchronizes MTP KV cache if loaded) and returns the
    /// greedy next token ID for the last position.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty, exceeds capacity, or any CUDA kernel fails.
    pub fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<u32> {
        self.wait_aux_commit()?;
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            self.pos + tokens.len(),
            self.capacity
        );
        self.ensure_active_mapped(self.pos + tokens.len())?;

        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.note_tokens(&self.stream, &self.weights.lm_head, tokens)?;
        }
        let chunk = self.scratch.max_chunk;
        let total_chunks = tokens.len().div_ceil(chunk);
        let initial_pos = self.pos;

        let double_buf_ple = total_chunks > 1 && self.ple_stage_alt.is_some();
        if double_buf_ple {
            let first_end = chunk.min(tokens.len());
            let hist0 = self.ple_hist_host;
            self.stage_ple_single_slot(0, &tokens[..first_end], hist0, None)?;
        }

        for (ci, slice) in tokens.chunks(chunk).enumerate() {
            let is_last = ci + 1 == total_chunks;
            let slot = if double_buf_ple { ci & 1 } else { 0 };
            if !double_buf_ple {
                if ci > 0 && self.has_mmap_ple() {
                    self.stream.synchronize()?;
                }
                self.stage_ple_single(slice, None)?;
            }
            let mut tok_view = self.scratch.token_ids.slice_mut(..slice.len());
            self.stream.memcpy_htod(slice, &mut tok_view)?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + slice.len()) > self.config.indexer_budget;
            self.ple_stage_slot = slot;
            let res = self.forward_chunk(slice.len(), is_last, run_select, false);
            self.ple_stage_slot = 0;
            res?;

            // Keep host mirror of PLE's 2-token history updated.
            for &t in slice {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }

            if self.mtp.is_some() {
                self.sync_mtp_prefill_chunk(slice, ci > 0 || initial_pos > 0)?;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prompt_lookup.observe_slice(slice);
                }
            }

            // Commit target taps into DFlash 2 / DMTP KV caches. Sliding-only drafters skip
            // prompt prefix positions that no future window can reach; full-attention layers
            // (DMTP layer 4) need every prompt position committed.
            if let Some(dflash2) = &mut self.dflash2 {
                let final_pos = initial_pos + tokens.len();
                let commit_min = if dflash2.weights.has_full_attention() {
                    0
                } else {
                    final_pos.saturating_sub(dflash2.weights.sliding_window.saturating_sub(1))
                };
                let skip = commit_min.saturating_sub(self.pos).min(slice.len());
                if skip < slice.len() {
                    dflash2.commit_prefill_taps(
                        &self.stream,
                        &self.linear,
                        &self.ops,
                        &mut self.fp8_scratch,
                        skip,
                        slice.len() - skip,
                        self.pos + skip,
                    )?;
                }
            }

            self.pos += slice.len();

            // Overlap next chunk's parallel `pread` PLE gather with the GPU executing chunk `ci`.
            if double_buf_ple && ci + 1 < total_chunks {
                let next_slot = 1 - slot;
                if ci >= 1 {
                    self.ple_stage_done[next_slot].synchronize()?;
                }
                let next_start = (ci + 1) * chunk;
                let next_end = (next_start + chunk).min(tokens.len());
                let next_hist = self.ple_hist_host;
                self.stage_ple_single_slot(
                    next_slot,
                    &tokens[next_start..next_end],
                    next_hist,
                    None,
                )?;
            }
        }
        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        Ok(out[0])
    }

    /// Synchronizes bundled MTP's KV cache with `(H_i, x_{i+1})` pairs from a prefill chunk.
    fn sync_mtp_prefill_chunk(&mut self, slice: &[u32], need_bridge: bool) -> anyhow::Result<()> {
        let hc_h = self.config.hc_hidden_size();
        let last_off = (slice.len() - 1) * hc_h;
        if need_bridge {
            if slice.len() > 1
                && let Some(mtp) = &mut self.mtp
            {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(..last_off),
                    &mut mtp.hyper_in.slice_mut(hc_h..slice.len() * hc_h),
                )?;
            }
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(last_off..last_off + hc_h),
                    &mut mtp.hyper_out,
                )?;
            }
            self.mtp_sync_one_from_last_hyper(slice[0])?;
            if slice.len() > 1 {
                let mtp_rows = slice.len() - 1;
                if let Some(mtp) = &mut self.mtp {
                    self.stream.memcpy_dtod(
                        &mtp.hyper_in.slice(hc_h..slice.len() * hc_h),
                        &mut mtp.hyper_proj.slice_mut(..mtp_rows * hc_h),
                    )?;
                    self.stream.memcpy_dtod(
                        &mtp.hyper_proj.slice(..mtp_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                    )?;
                }
                self.mtp_sync_from_hyper_in(&slice[1..])?;
            }
            if let Some(mtp) = &mut self.mtp {
                self.stream
                    .memcpy_dtod(&mtp.hyper_out, &mut mtp.last_target_hyper)?;
            }
        } else {
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(last_off..last_off + hc_h),
                    &mut mtp.last_target_hyper,
                )?;
            }
            if slice.len() > 1 {
                let mtp_rows = slice.len() - 1;
                if let Some(mtp) = &mut self.mtp {
                    self.stream.memcpy_dtod(
                        &self.scratch.hyper.slice(..mtp_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                    )?;
                }
                self.mtp_sync_from_hyper_in(&slice[1..])?;
            }
        }
        Ok(())
    }

    /// Prefills `tokens` in chunks and draws the first next token using `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty, exceeds capacity, or any CUDA kernel fails.
    pub fn prefill_sampled(&mut self, tokens: &[u32], sampling: Sampling) -> anyhow::Result<u32> {
        let greedy = self.prefill(tokens)?;
        if sampling.is_greedy() {
            return Ok(greedy);
        }
        self.draw_from_logits(sampling, self.pos.saturating_sub(1))
    }

    /// Prefills a multimodal prompt (`tokens` with visual `media` spans), encoding all images /
    /// video temporal frames with the attached [`Qwen4VisionTower`], scattering their BF16
    /// embeddings into Qwen 4's 4-stream hyper-connection residual (and MTP's `embed_in`), and
    /// applying interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`).
    ///
    /// Returns `(first_token, vision_encode_seconds, vision_cache_hits)`.
    ///
    /// # Errors
    ///
    /// Returns an error if no vision tower is attached, any visual span is out of bounds,
    /// `tokens` exceeds capacity, or any CUDA kernel fails.
    #[expect(
        clippy::too_many_lines,
        reason = "encodes media spans, computes 3D M-RoPE coordinates, and runs chunked multimodal prefill + MTP sync"
    )]
    pub fn prefill_sampled_multimodal(
        &mut self,
        tokens: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Sampling,
    ) -> anyhow::Result<(u32, f64, usize)> {
        if media.is_empty() {
            return Ok((self.prefill_sampled(tokens, sampling)?, 0.0, 0));
        }
        self.wait_aux_commit()?;
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            self.pos + tokens.len(),
            self.capacity
        );
        self.ensure_active_mapped(self.pos + tokens.len())?;

        // 1. Encode all visual items on the GPU (using host LRU cache + batched GPU passes)
        //    and collect `(offset, grid, embeds)`.
        let encode_t0 = Instant::now();
        for item in media {
            let tok_count = item.image.tokens();
            ensure!(
                item.offset + tok_count <= tokens.len(),
                "visual span {}..{} exceeds prompt len {}",
                item.offset,
                item.offset + tok_count,
                tokens.len()
            );
        }
        let img_refs: Vec<&siphon::vision::PreparedImage> = media.iter().map(|m| m.image).collect();
        let (embeds, vision_cached) = {
            let tower = self
                .vision
                .as_mut()
                .context("Qwen 4 vision tower not attached; pass --vision")?;
            tower.encode_many_cached(&img_refs)?
        };
        let encoded: Vec<(usize, [usize; 3], CudaSlice<bf16>)> = media
            .iter()
            .zip(embeds)
            .map(|(item, emb)| (item.offset, item.image.grid, emb))
            .collect();
        self.stream.synchronize()?;
        let encode_s = encode_t0.elapsed().as_secs_f64();

        // 2. Compute interleaved 3D M-RoPE coordinates and post-prefill `rope_delta`.
        let spans: Vec<(usize, [usize; 3])> = encoded.iter().map(|&(o, g, _)| (o, g)).collect();
        let (mut pos_t, mut pos_h, mut pos_w, turn_rope_delta) =
            compute_mrope_positions(tokens.len(), &spans);
        let initial_pos = self.pos;
        let prev_rope_delta = self.rope_delta;
        let rope_base = i32::try_from(initial_pos)? + prev_rope_delta;
        if rope_base != 0 {
            for p in &mut pos_t {
                *p += rope_base;
            }
            for p in &mut pos_h {
                *p += rope_base;
            }
            for p in &mut pos_w {
                *p += rope_base;
            }
        }
        let mrope_time_dev = self.stream.clone_htod(&pos_t)?;
        let mrope_height_dev = self.stream.clone_htod(&pos_h)?;
        let mrope_width_dev = self.stream.clone_htod(&pos_w)?;

        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.note_tokens(&self.stream, &self.weights.lm_head, tokens)?;
        }

        let h = self.config.hidden_size;
        let chunk = self.scratch.max_chunk;
        let total_chunks = tokens.len().div_ceil(chunk);

        let double_buf_ple = total_chunks > 1 && self.ple_stage_alt.is_some();
        if double_buf_ple {
            let first_end = chunk.min(tokens.len());
            let hist0 = self.ple_hist_host;
            self.stage_ple_single_slot(0, &tokens[..first_end], hist0, None)?;
        }

        for (ci, slice) in tokens.chunks(chunk).enumerate() {
            let chunk_off = ci * chunk;
            let chunk_end = chunk_off + slice.len();
            let is_last = ci + 1 == total_chunks;
            let slot = if double_buf_ple { ci & 1 } else { 0 };
            if !double_buf_ple {
                if ci > 0 && self.has_mmap_ple() {
                    self.stream.synchronize()?;
                }
                self.stage_ple_single(slice, None)?;
            }
            let mut tok_view = self.scratch.token_ids.slice_mut(..slice.len());
            self.stream.memcpy_htod(slice, &mut tok_view)?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, prev_rope_delta], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + slice.len()) > self.config.indexer_budget;

            let mrope = MropeChunk {
                full_t: &mrope_time_dev,
                full_h: &mrope_height_dev,
                full_w: &mrope_width_dev,
                chunk_off,
                base_pos: initial_pos,
            };
            let chunk_visuals: Vec<(usize, CudaView<'_, bf16>, usize)> = encoded
                .iter()
                .filter_map(|(off, grid, emb)| {
                    let span_len = (grid[0] * grid[1] * grid[2]) / 4;
                    let lo = (*off).max(chunk_off);
                    let hi = (*off + span_len).min(chunk_end);
                    if lo < hi {
                        let src_row = lo - *off;
                        let count = hi - lo;
                        Some((
                            lo - chunk_off,
                            emb.slice(src_row * h..(src_row + count) * h),
                            count,
                        ))
                    } else {
                        None
                    }
                })
                .collect();

            self.ple_stage_slot = slot;
            let res = self.forward_chunk_mm(
                slice.len(),
                is_last,
                run_select,
                false,
                &chunk_visuals,
                Some(mrope),
            );
            self.ple_stage_slot = 0;
            res?;

            for &t in slice {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }

            if self.mtp.is_some() {
                self.sync_mtp_prefill_chunk_mm(
                    slice,
                    ci > 0 || initial_pos > 0,
                    chunk_off,
                    initial_pos,
                    &encoded,
                    &mrope_time_dev,
                    &mrope_height_dev,
                    &mrope_width_dev,
                )?;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prompt_lookup.observe_slice(slice);
                }
            }

            if let Some(dflash2) = &mut self.dflash2 {
                let final_pos = initial_pos + tokens.len();
                let commit_min = if dflash2.weights.has_full_attention() {
                    0
                } else {
                    final_pos.saturating_sub(dflash2.weights.sliding_window.saturating_sub(1))
                };
                let skip = commit_min.saturating_sub(self.pos).min(slice.len());
                if skip < slice.len() {
                    dflash2.commit_prefill_taps(
                        &self.stream,
                        &self.linear,
                        &self.ops,
                        &mut self.fp8_scratch,
                        skip,
                        slice.len() - skip,
                        self.pos + skip,
                    )?;
                }
            }

            self.pos += slice.len();

            if double_buf_ple && ci + 1 < total_chunks {
                let next_slot = 1 - slot;
                if ci >= 1 {
                    self.ple_stage_done[next_slot].synchronize()?;
                }
                let next_start = (ci + 1) * chunk;
                let next_end = (next_start + chunk).min(tokens.len());
                let next_hist = self.ple_hist_host;
                self.stage_ple_single_slot(
                    next_slot,
                    &tokens[next_start..next_end],
                    next_hist,
                    None,
                )?;
            }
        }

        self.rope_delta = prev_rope_delta + turn_rope_delta;
        let final_pos_i32 = i32::try_from(self.pos)?;
        self.stream
            .memcpy_htod(&[final_pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
        if let Some(mtp) = &mut self.mtp {
            let mtp_pos_i32 = i32::try_from(mtp.pos)?;
            self.stream
                .memcpy_htod(&[mtp_pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
            self.stream
                .memcpy_htod(&[final_pos_i32, self.rope_delta], &mut mtp.sample_pos_dev)?;
        }

        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        let tok = if sampling.is_greedy() {
            out[0]
        } else {
            self.draw_from_logits(sampling, self.pos.saturating_sub(1))?
        };
        Ok((tok, encode_s, vision_cached))
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "threads chunk visual embeddings and 3D M-RoPE into MTP prefill sync"
    )]
    fn sync_mtp_prefill_chunk_mm(
        &mut self,
        slice: &[u32],
        need_bridge: bool,
        chunk_off: usize,
        initial_pos: usize,
        encoded: &[(usize, [usize; 3], CudaSlice<bf16>)],
        mrope_time_dev: &CudaSlice<i32>,
        mrope_height_dev: &CudaSlice<i32>,
        mrope_width_dev: &CudaSlice<i32>,
    ) -> anyhow::Result<()> {
        let hc_h = self.config.hc_hidden_size();
        let h = self.config.hidden_size;
        let last_off = (slice.len() - 1) * hc_h;
        let collect_visuals =
            |tok_start: usize, count: usize| -> Vec<(usize, CudaView<'_, bf16>, usize)> {
                let tok_end = tok_start + count;
                encoded
                    .iter()
                    .filter_map(|(off, grid, emb)| {
                        let span_len = (grid[0] * grid[1] * grid[2]) / 4;
                        let lo = (*off).max(tok_start);
                        let hi = (*off + span_len).min(tok_end);
                        if lo < hi {
                            let src_row = lo - *off;
                            let n = hi - lo;
                            Some((lo - tok_start, emb.slice(src_row * h..(src_row + n) * h), n))
                        } else {
                            None
                        }
                    })
                    .collect()
            };
        if need_bridge {
            if slice.len() > 1
                && let Some(mtp) = &mut self.mtp
            {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(..last_off),
                    &mut mtp.hyper_in.slice_mut(hc_h..slice.len() * hc_h),
                )?;
            }
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(last_off..last_off + hc_h),
                    &mut mtp.hyper_out,
                )?;
            }
            // Bridge row: `(H_{chunk_off-1}, x_{chunk_off})` at MTP position `self.pos - 1`.
            if let Some(mtp) = &mut self.mtp {
                self.stream
                    .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
            }
            let bridge_vis = collect_visuals(chunk_off, 1);
            let bridge_mrope = if chunk_off > 0 {
                Some(MropeChunk {
                    full_t: mrope_time_dev,
                    full_h: mrope_height_dev,
                    full_w: mrope_width_dev,
                    chunk_off: chunk_off - 1,
                    base_pos: initial_pos,
                })
            } else {
                None
            };
            self.mtp_sync_from_hyper_in_mm(&slice[..1], &bridge_vis, bridge_mrope)?;

            if slice.len() > 1 {
                let mtp_rows = slice.len() - 1;
                if let Some(mtp) = &mut self.mtp {
                    self.stream.memcpy_dtod(
                        &mtp.hyper_in.slice(hc_h..slice.len() * hc_h),
                        &mut mtp.hyper_proj.slice_mut(..mtp_rows * hc_h),
                    )?;
                    self.stream.memcpy_dtod(
                        &mtp.hyper_proj.slice(..mtp_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                    )?;
                }
                let vis = collect_visuals(chunk_off + 1, mtp_rows);
                let mrope = MropeChunk {
                    full_t: mrope_time_dev,
                    full_h: mrope_height_dev,
                    full_w: mrope_width_dev,
                    chunk_off,
                    base_pos: initial_pos,
                };
                self.mtp_sync_from_hyper_in_mm(&slice[1..], &vis, Some(mrope))?;
            }
            if let Some(mtp) = &mut self.mtp {
                self.stream
                    .memcpy_dtod(&mtp.hyper_out, &mut mtp.last_target_hyper)?;
            }
        } else {
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(last_off..last_off + hc_h),
                    &mut mtp.last_target_hyper,
                )?;
            }
            if slice.len() > 1 {
                let mtp_rows = slice.len() - 1;
                if let Some(mtp) = &mut self.mtp {
                    self.stream.memcpy_dtod(
                        &self.scratch.hyper.slice(..mtp_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                    )?;
                }
                let vis = collect_visuals(chunk_off + 1, mtp_rows);
                let mrope = MropeChunk {
                    full_t: mrope_time_dev,
                    full_h: mrope_height_dev,
                    full_w: mrope_width_dev,
                    chunk_off,
                    base_pos: initial_pos,
                };
                self.mtp_sync_from_hyper_in_mm(&slice[1..], &vis, Some(mrope))?;
            }
        }
        Ok(())
    }

    /// Runs one single-token decode step (using a captured CUDA graph) and draws the next
    /// token using `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel fails.
    pub fn step_sampled(&mut self, token: u32, sampling: Sampling) -> anyhow::Result<u32> {
        self.wait_batch_spec_commit()?;
        if sampling.is_greedy() {
            return self.step(token);
        }
        let _ = self.step_internal(token, false)?;
        self.draw_from_logits(sampling, self.pos.saturating_sub(1))
    }

    fn draw_from_logits(&mut self, sampling: Sampling, position: usize) -> anyhow::Result<u32> {
        self.sample_bufs
            .upload(&self.stream, &[(sampling, position)])?;
        self.sample.run_bf16(
            &self.stream,
            &self.scratch.logits,
            self.config.vocab_size,
            self.config.vocab_size,
            0.0,
            &mut self.sample_bufs,
            &mut self.scratch.sample_out,
        )?;
        let mut out = [0i32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.sample_out, &mut out)?;
        self.stream.synchronize()?;
        Ok(u32::try_from(out[0])?)
    }

    /// Runs one single-token decode step (using a captured CUDA graph) and returns the greedy
    /// next token ID.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or graph capture/launch fails.
    pub fn step(&mut self, token: u32) -> anyhow::Result<u32> {
        self.step_internal(token, true)
    }

    fn step_internal(&mut self, token: u32, fused_argmax: bool) -> anyhow::Result<u32> {
        self.wait_aux_commit()?;
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );
        self.ensure_active_mapped(self.pos + 1)?;
        let sparse = (self.pos + 1) > self.config.indexer_budget;

        self.stage_ple_single(&[token], None)?;
        let mut tok_view = self.scratch.token_ids.slice_mut(..1);
        self.stream.memcpy_htod(&[token], &mut tok_view)?;
        let pos_i32 = i32::try_from(self.pos)?;
        self.stream
            .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;

        let gkey = (sparse, fused_argmax);
        if !self.decode_graphs.contains_key(&gkey) {
            let label = format!(
                "qwen4_decode_s{}_a{}",
                usize::from(sparse),
                usize::from(fused_argmax)
            );
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_chunk(1, true, sparse, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.decode_graphs.insert(gkey, graph);
        }
        self.decode_graphs.launch(&gkey)?;

        self.ple_hist_host = [self.ple_hist_host[1], i64::from(token)];
        if self.mtp.is_some() {
            let hc_h = self.config.hc_hidden_size();
            let already_synced = self.mtp.as_mut().is_some_and(|mtp| {
                mtp.pending_t1
                    .take()
                    .is_some_and(|p| p.pos == self.pos && p.root_token == token)
            });
            let need_sync = self.pos > 0 && !already_synced;
            if let Some(mtp) = &mut self.mtp {
                if need_sync {
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                }
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(..hc_h),
                    &mut mtp.last_target_hyper,
                )?;
            }
            if need_sync {
                self.mtp_sync_from_hyper_in(&[token])?;
            }
        }

        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.commit_prefill_taps(
                &self.stream,
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                0,
                1,
                self.pos,
            )?;
        }

        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_one(token);
        }
        self.pos += 1;
        if !fused_argmax {
            return Ok(0);
        }
        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        Ok(out[0])
    }
}

impl siphon::BatchModel for Qwen4Model {
    type Sampling = Sampling;

    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn max_batch(&self) -> usize {
        Self::max_batch(self)
    }

    fn capacity(&self) -> usize {
        Self::capacity(self)
    }

    fn has_spec(&self) -> bool {
        self.has_dflash2() || self.has_mtp()
    }

    fn make_sampling(&self, sampling: siphon::SamplingParams) -> anyhow::Result<Self::Sampling> {
        Sampling::new(
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            sampling.seed,
        )
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> anyhow::Result<u32> {
        Self::prefill_slot(self, slot, prompt, sampling)
    }

    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[siphon::BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> anyhow::Result<(u32, f64, usize)> {
        Self::prefill_slot_multimodal(self, slot, prompt, media, sampling)
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[siphon::BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> anyhow::Result<BatchPrefillResult> {
        Self::prefill_slot_cached(self, slot, prompt, key, media, save_points, sampling)
    }

    fn slot_position(&self, slot: usize) -> usize {
        Self::slot_position(self, slot)
    }

    fn max_batch_spec_draft(&self) -> usize {
        Self::max_batch_spec_draft(self)
    }

    fn max_batch_spec_verify_rows(&self) -> usize {
        Self::max_batch_spec_verify_rows(self)
    }

    fn spec_step_solo(
        &mut self,
        _slot: usize,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> anyhow::Result<siphon::SpecStepOutput> {
        let res = if self.has_dflash2() && self.dflash2_slot0_valid {
            let draft_k = DEFAULT_QWEN4_DFLASH2_DRAFT.min(max_remaining.saturating_sub(1));
            self.spec_step_dflash2(token, draft_k, sampling)?
        } else {
            let draft_k = DEFAULT_QWEN4_DRAFT.min(max_remaining.saturating_sub(1));
            self.spec_step(token, draft_k, sampling)?
        };
        Ok(siphon::SpecStepOutput {
            tokens: res.tokens,
            drafted: res.drafted,
        })
    }

    fn solo_spec_desyncs_batch_spec(&self) -> bool {
        self.has_dflash2() && self.dflash2_slot0_valid
    }

    fn step_batch_spec(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        k_draft: usize,
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<siphon::SpecStepOutput>> {
        if slots.contains(&0) {
            self.dflash2_slot0_valid = false;
        }
        let out = Self::step_batch_spec(self, slots, tokens, k_draft, samplings)?;
        Ok(out
            .into_iter()
            .map(|r| siphon::SpecStepOutput {
                tokens: r.tokens,
                drafted: r.drafted,
            })
            .collect())
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        if slots.contains(&0) {
            self.dflash2_slot0_valid = false;
        }
        Self::step_batch(self, slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn release_slot(&mut self, slot: usize) {
        let _ = Self::release_slot(self, slot);
    }
}
